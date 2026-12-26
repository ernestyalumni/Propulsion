//! Golden vectors from the C++ twin (story 16), emitted by
//! `tools/emit_descent_guidance_golden.cpp`. Every row holds all its inputs.
//! Never regenerate a table to make a comparison pass.
//!
//! # Tolerances
//!
//! Both languages perform the same operations in the same order. On the machine
//! that made the tables (macOS, Apple silicon), without fused multiplications,
//! four of the eight agree to the bit, and the worst difference in the others
//! is 1.4e-16 (landing_site), 3e-17 (belly_flop), 2.2e-14 (entry) and 1.6e-13
//! (prediction, 200 steps), from the last digit of library functions.
//!
//! To see what another compiler or library may do, the tables were emitted once
//! more with fused multiplications (-ffp-contract=fast), as a GPU has them. The
//! worst differences were then 4e-16 (landing_site), 7e-14 (corridor), 5e-13
//! (burn), 2.4e-12 (belly_flop), 7e-12 (reach), 6e-13 (prediction) and 5e-13
//! (entry). For landing they were 7.4e-9: a height of 0.1 m is the difference
//! of two positions of some thousand kilometres. The tolerances leave a factor
//! of four or more.

use super::belly_flop::{
  belly_flop_guidance, straight_fall_miss, terminal_speed, tilt_displacement,
  BellyFlopGuidance, BellyFlopMemory};
use super::crossflow_drag::CrossflowDrag;
use super::divert_reach::{divert_reach, horizontal_authority};
use super::entry_corridor::{
  ballistic_entry_speed, equilibrium_glide_density, glide_lift_fraction,
  heat_flux_coefficient, stagnation_point_heat_flux, EntryLimits,
  EquilibriumGlide};
use super::entry_guidance::{entry_guidance, EntryGuidance, EntryMemory};
use super::entry_prediction::{
  entry_motion, planet_relative_energy, predict_entry, EntryBounds, EntryEnd,
  EntryProtection, EntryVehicle};
use super::landing_burn::{
  landing_ignition, predict_landing_burn, LandingBurn};
use super::landing_guidance::{
  landing_guidance, natural_displacement, LandingGuidance, LandingMemory};
use super::landing_site::{relative_state, LandingSite};
use super::lift_and_drag::LiftAndDrag;
use crate::guidance::engine_capability::EngineCapability;
use crate::guidance::navigation_state::NavigationState;
use cosmos_atmosphere::earth::us_standard_atmosphere_1976;
use cosmos_atmosphere::mars::reference_atmosphere;
use cosmos_atmosphere::planet::{GeodeticPosition, Planet};
use cosmos_atmosphere::planetary_atmosphere::PlanetaryAtmosphere;
use cosmos_numerical::interpolation::fixed_table::FixedTable;
use cosmos_numerical::linear_algebra::fixed_size::{dot, norm, Vector3};

macro_rules! table
{
  ($name:literal) => {
    include_str!(concat!("../../../../golden/descent_guidance_", $name, ".tsv"))
  };
}

struct World
{
  planet: Planet<f64>,
  atmosphere: PlanetaryAtmosphere<f64>,
}

/// The numbers of one row, read from left to right, and what they are compared
/// with.
struct Cells
{
  numbers: Vec<f64>,
  next: usize,
  /// The greatest difference allowed, over the size of the quantity.
  tolerance: f64,
}

impl Cells
{
  fn number(&mut self) -> f64
  {
    self.next += 1;
    self.numbers[self.next - 1]
  }

  fn numbers<const N: usize>(&mut self) -> [f64; N]
  {
    core::array::from_fn(|_| self.number())
  }

  fn flag(&mut self) -> bool
  {
    self.number() == 1.0
  }

  fn world(&mut self) -> World
  {
    if self.number() == 0.0
    {
      World {
        planet: Planet::earth(),
        atmosphere: us_standard_atmosphere_1976(),
      }
    }
    else
    {
      World {
        planet: Planet::mars().with_level_flattening(),
        atmosphere: reference_atmosphere(),
      }
    }
  }

  fn engines(&mut self) -> EngineCapability<f64>
  {
    let [thrust, exit_area, mass_flow, least, greatest] = self.numbers();
    EngineCapability::new(thrust, exit_area, mass_flow, least, greatest)
      .unwrap()
  }

  fn burn(&mut self) -> LandingBurn<f64>
  {
    let (first, second) = (self.engines(), self.engines());
    let [switch_speed, first_throttle, second_throttle, turn_time,
      turn_throttle, broadside, axial, drag_area, touchdown_speed] =
      self.numbers();
    LandingBurn::new(
      first, second, switch_speed, first_throttle, second_throttle, turn_time,
      turn_throttle, CrossflowDrag::new(broadside, axial).unwrap(), drag_area,
      touchdown_speed).unwrap()
  }

  fn site(&mut self) -> LandingSite<f64>
  {
    LandingSite { position: self.numbers(), up: self.numbers() }
  }

  fn navigation(&mut self) -> NavigationState<f64>
  {
    NavigationState {
      time: self.number(),
      position: self.numbers(),
      velocity: self.numbers(),
      air_relative_velocity: self.numbers(),
      quaternion: self.numbers(),
      angular_velocity: [0.0; 3],
      mass: self.number(),
      altitude: self.number(),
      ambient_pressure: self.number(),
      dynamic_pressure: self.number(),
      mach: self.number(),
    }
  }

  fn law(&mut self) -> LandingGuidance<f64>
  {
    let [greatest, touchdown, rate, least_time, alignment] = self.numbers();
    LandingGuidance::new(greatest, touchdown, rate, least_time, alignment)
      .unwrap()
  }

  fn memory(&mut self) -> LandingMemory<f64>
  {
    LandingMemory {
      turned: self.flag(),
      second_engines: self.flag(),
      toward_gate: self.flag(),
      tracking: self.flag(),
      deceleration: self.number(),
      aim_offset: self.numbers(),
      cut_off: self.flag(),
    }
  }

  fn knots(&mut self) -> [f64; 4]
  {
    self.numbers()
  }

  fn vehicle(&mut self) -> EntryVehicle<f64, 4>
  {
    let (mach, lift, drag) = (self.knots(), self.knots(), self.knots());
    let [nose_radius, coefficient] = self.numbers();
    EntryVehicle::new(
      LiftAndDrag::new(&mach, &lift, &drag).unwrap(), nose_radius,
      coefficient).unwrap()
  }

  /// Compare a number with the next cell; `size` is what the quantity is
  /// measured by when it is itself small.
  fn check(&mut self, name: &str, found: f64, size: f64)
  {
    let expected = self.number();
    let difference = if found == expected { 0.0 }
      else { (found - expected).abs() / expected.abs().max(size) };
    assert!(difference <= self.tolerance,
      "{name}: {found} {expected}, {difference:.1e}, column {}", self.next);
  }

  /// Compare a vector with the next cells, by its length.
  fn check_vector<const N: usize>(
    &mut self, name: &str, found: &[f64; N], size: f64)
  {
    let expected: [f64; N] =
      core::array::from_fn(|i| self.numbers[self.next + i]);
    let length = expected.iter().map(|x| x * x).sum::<f64>().sqrt();
    for value in found
    {
      self.check(name, *value, length.max(size));
    }
  }

  fn check_flag(&mut self, name: &str, found: bool)
  {
    let expected = self.flag();
    assert_eq!(found, expected, "{name}");
  }
}

/// Runs over the rows of a table, with a tolerance for every number.
fn compare(text: &str, rows: usize, tolerance: f64, row: fn(&mut Cells))
{
  let mut count = 0;
  for line in text.lines()
  {
    let numbers =
      line.split('\t').map(|cell| cell.parse().unwrap()).collect();
    let mut cells = Cells { numbers, next: 0, tolerance };
    row(&mut cells);
    assert_eq!(cells.next, cells.numbers.len());
    count += 1;
  }
  assert_eq!(count, rows);
}

#[test]
fn landing_site()
{
  compare(table!("landing_site"), 60, 2e-15, |cells| {
    let World { planet, .. } = cells.world();
    let [latitude, longitude, altitude] = cells.numbers();
    let site = LandingSite::new(
      &planet, &GeodeticPosition { latitude, longitude, altitude });
    let mut navigation = super::test_flight::navigation_at(
      cells.number(), cells.numbers(), cells.numbers());
    navigation.mass = 0.0;
    let found = relative_state(&planet, &site, &navigation);
    let distance = norm(&navigation.position);
    cells.check_vector("position", &found.position, distance);
    cells.check_vector("velocity", &found.velocity, norm(&navigation.velocity));
    cells.check_vector("up", &found.up, 1.0);
    cells.check_vector("gravity", &found.gravity, 0.1);
    cells.check("height", found.height, distance);
  });
}

#[test]
fn corridor()
{
  compare(table!("corridor"), 60, 5e-13, |cells| {
    let [transfer, nose_radius, density, speed, radius, gravity, lift, drag,
      last, scale_height, angle, pressure, load, flux, mass, area, tilt, time] =
      cells.numbers();
    let coefficient = heat_flux_coefficient(transfer);
    cells.check("coefficient", coefficient, 0.0);
    cells.check("heat flux", stagnation_point_heat_flux(
      coefficient, nose_radius, density, speed), 0.0);
    let limits =
      EntryLimits::new(pressure, load, flux, nose_radius, coefficient).unwrap();
    cells.check(
      "greatest density", limits.greatest_density(speed, lift, drag), 0.0);
    cells.check("fraction", glide_lift_fraction(
      density, speed, radius, gravity, lift), 0.0);
    cells.check("glide density", equilibrium_glide_density(
      speed, radius, gravity, lift), 0.0);
    let glide =
      EquilibriumGlide { radius, gravity, vertical_lift: lift, drag };
    cells.check("circular speed", glide.circular_speed(), 0.0);
    cells.check("range", glide.range(speed, last), 0.0);
    cells.check("duration", glide.duration(speed, last), 0.0);
    cells.check(
      "heat load", glide.heat_load(speed, last, coefficient, nose_radius), 0.0);
    cells.check(
      "path angle", glide.flight_path_angle(speed, scale_height), 0.0);
    cells.check("ballistic speed", ballistic_entry_speed(
      speed, angle, density, scale_height, drag), 1.0);
    cells.check(
      "terminal speed", terminal_speed(mass, gravity, density, area), 0.0);
    let descent_speed = last / 100.0;
    // Displacement of a tilt: small differences of a time and an exponential.
    cells.check("displacement", tilt_displacement(
      tilt, descent_speed, gravity, time), gravity * tilt * time * time / 2.0);
  });
}

#[test]
fn burn()
{
  compare(table!("burn"), 80, 5e-12, |cells| {
    let World { planet, atmosphere } = cells.world();
    let (burn, site, navigation) =
      (cells.burn(), cells.site(), cells.navigation());
    let relative = relative_state(&planet, &site, &navigation);
    cells.check(
      "descent speed", -dot(&relative.velocity, &relative.up),
      norm(&relative.velocity));
    let margin = cells.number();
    let found =
      predict_landing_burn(&burn, &planet, &atmosphere, &site, &navigation);
    cells.check_flag("stops", found.stops);
    if found.stops
    {
      let length = norm(&found.displacement);
      cells.check("stop height", found.stop_height, length);
      cells.check_vector("displacement", &found.displacement, length);
      cells.check("duration", found.duration, 0.0);
      cells.check("propellant", found.propellant, 0.0);
    }
    else
    {
      cells.next += 6;
    }
    let descent_speed = -dot(&relative.velocity, &relative.up);
    cells.check_flag(
      "ignition", landing_ignition(&found, descent_speed, margin));
  });
}

#[test]
fn belly_flop()
{
  compare(table!("belly_flop"), 60, 2e-11, |cells| {
    let World { planet, atmosphere } = cells.world();
    let (burn, site, navigation) =
      (cells.burn(), cells.site(), cells.navigation());
    let [greatest_tilt, response_time, threshold] = cells.numbers();
    let guidance =
      BellyFlopGuidance::new(greatest_tilt, response_time, threshold).unwrap();
    let memory = BellyFlopMemory { heading: cells.numbers() };
    let relative = relative_state(&planet, &site, &navigation);
    let miss =
      straight_fall_miss(&burn, &planet, &atmosphere, &site, &navigation);
    cells.check_vector("miss", &miss, norm(&relative.position));
    let (command, next) =
      belly_flop_guidance(&guidance, &relative, &navigation, &miss, &memory);
    cells.check_vector("quaternion", &command.quaternion, 1.0);
    cells.check("angle of attack", command.angle_of_attack, 1.0);
    cells.check_vector("acceleration", &command.acceleration, 1.0);
    cells.check_flag("at greatest tilt", command.at_greatest_tilt);
    cells.check_vector("heading", &next.heading, 1.0);
  });
}

#[test]
fn landing()
{
  compare(table!("landing"), 240, 5e-8, |cells| {
    let World { planet, .. } = cells.world();
    let (burn, site, navigation) =
      (cells.burn(), cells.site(), cells.navigation());
    let (law, memory) = (cells.law(), cells.memory());
    let relative = relative_state(&planet, &site, &navigation);
    let far = norm(&relative.position);
    cells.check_vector(
      "natural displacement",
      &natural_displacement(&burn, &relative, &navigation), far);
    let (command, next) =
      landing_guidance(&law, &burn, &relative, &navigation, &memory);
    cells.check_vector("quaternion", &command.quaternion, 1.0);
    cells.check_vector("direction", &command.thrust_direction, 1.0);
    cells.check("throttle", command.throttle, 1.0);
    cells.check_flag("engines", command.second_engines);
    cells.check("time to touchdown", command.time_to_touchdown, 0.0);
    cells.check("demand", command.demand, 1.0);
    cells.check_vector("aim offset", &command.aim_offset, far);
    cells.check_flag("below", command.below_least_thrust);
    cells.check_flag("above", command.above_greatest_thrust);
    cells.check_flag("tilt", command.beyond_tilt);
    cells.check_flag("turned", next.turned);
    cells.check_flag("second", next.second_engines);
    cells.check_flag("gate", next.toward_gate);
    cells.check_flag("tracking", next.tracking);
    cells.check("deceleration", next.deceleration, 1.0);
    cells.check_vector("next offset", &next.aim_offset, far);
    cells.check_flag("cut off", next.cut_off);
  });
}

#[test]
fn reach()
{
  compare(table!("reach"), 120, 5e-11, |cells| {
    let World { planet, .. } = cells.world();
    let (burn, site, navigation) =
      (cells.burn(), cells.site(), cells.navigation());
    let law = cells.law();
    let direction: Vector3<f64> = cells.numbers();
    let tilt = cells.number();
    let thrust: Vector3<f64> = cells.numbers();
    let relative = relative_state(&planet, &site, &navigation);
    cells.check("authority", horizontal_authority(
      &thrust, &relative.up, &direction, 28.0, tilt), 1.0);
    let found =
      divert_reach(&law, &burn, &relative, &navigation, &direction);
    let size = norm(&relative.velocity) * 10.0;
    cells.check("within limits", found.within_limits, size);
    cells.check("greatest", found.greatest, size);
  });
}

#[test]
fn prediction()
{
  compare(table!("prediction"), 60, 5e-12, |cells| {
    let World { planet, atmosphere } = cells.world();
    let vehicle = cells.vehicle();
    let [pressure, load, flux, floor, limit_time, greatest, end_speed,
      ceiling] = cells.numbers();
    let limits = EntryLimits::new(
      pressure, load, flux, vehicle.nose_radius, vehicle.heat_flux_coefficient)
      .unwrap();
    let protection = EntryProtection {
      limits, floor_altitude: floor, limit_time,
      greatest_lift_fraction: greatest };
    let bounds = EntryBounds::new(end_speed, floor, ceiling).unwrap();
    let (position, velocity) = (cells.numbers(), cells.numbers());
    let [fraction, cosine, sine] = cells.numbers();
    let motion = entry_motion(
      &planet, &atmosphere, &vehicle, &position, &velocity, cosine, sine);
    cells.check_vector("acceleration", &motion.acceleration, 0.0);
    let found = predict_entry(
      &planet, &atmosphere, &vehicle, &bounds, &protection, &position,
      &velocity, fraction);
    let end = match found.end
    {
      EntryEnd::SpeedReached => 0.0,
      EntryEnd::FellShort => 1.0,
      EntryEnd::SkippedOut => 2.0,
      EntryEnd::StepsUsedUp => 3.0,
    };
    cells.check("end", end, 1.0);
    cells.check("duration", found.duration, 1.0);
    cells.check_vector("place", &found.position, 0.0);
    cells.check_vector("speed", &found.velocity, 0.0);
    cells.check("heat load", found.heat_load, 1.0);
    cells.check("heat flux", found.peak_heat_flux, 1.0);
    cells.check("dynamic pressure", found.peak_dynamic_pressure, 1.0);
    cells.check("load factor", found.peak_load_factor, 1e-3);
    cells.check("energy", planet_relative_energy(
      &planet, &found.position, &found.velocity), 0.0);
  });
}

#[test]
fn entry()
{
  compare(table!("entry"), 60, 5e-12, |cells| {
    let World { planet, atmosphere } = cells.world();
    let vehicle = cells.vehicle();
    let (speeds, angles, corridor) =
      (cells.knots(), cells.knots(), cells.knots());
    let [least, greatest, end_speed, floor, ceiling, pressure, load, flux,
      limit_time, final_range, period] = cells.numbers();
    let guidance = EntryGuidance::new(
      FixedTable::new(&speeds, &angles).unwrap(),
      FixedTable::new(&speeds, &corridor).unwrap(), least, greatest,
      EntryBounds::new(end_speed, floor, ceiling).unwrap(),
      EntryLimits::new(
        pressure, load, flux, vehicle.nose_radius,
        vehicle.heat_flux_coefficient).unwrap(),
      limit_time, final_range, period).unwrap();
    let (site, navigation) = (cells.site(), cells.navigation());
    let [lift_fraction, range_slope, bank_sign, next_update] = cells.numbers();
    let memory =
      EntryMemory { lift_fraction, range_slope, bank_sign, next_update };
    let (command, next) = entry_guidance(
      &guidance, &planet, &atmosphere, &vehicle, &site, &navigation, &memory);
    cells.check_vector("quaternion", &command.quaternion, 1.0);
    cells.check("angle of attack", command.angle_of_attack, 1.0);
    cells.check("bank angle", command.bank_angle, 1.0);
    cells.check("cross range", command.cross_range, 1.0e5);
    cells.check_flag("held", command.held_by_limits);
    cells.check_flag("ended", command.ended);
    cells.check("lift fraction", next.lift_fraction, 1.0);
    cells.check("range slope", next.range_slope, 1.0);
    cells.check("bank sign", next.bank_sign, 1.0);
    cells.check("next update", next.next_update, 1.0);
  });
}
