//! The vehicles against public numbers, against models that share no code with
//! them, and in flight.

use std::sync::OnceLock;

use cosmos_aerodynamics::environment::AerodynamicEnvironment;
use cosmos_aerodynamics::strip::strips_along_profile;
use cosmos_atmosphere::earth::us_standard_atmosphere_1976;
use cosmos_atmosphere::planet::Planet;
use cosmos_dynamics::attitude_control::{AttitudeCommand, ENGINE_CAPACITY};
use cosmos_dynamics::flexible_body::{
  BeamSection, FlexibleState, ShapeIntegrals};
use cosmos_dynamics::propellant_slosh::{
  LateralSlosh, LiquidState, RingBaffle, TankGeometry};
use cosmos_dynamics::structural_modes::{
  BeamModel, BendingModes, StructuralModesError};
use cosmos_propulsion::liquid_engine::flight_engine::engine_output;

use super::aerodynamic_shape::{
  pitching_moment, rigid_load, ship_aerodynamics, stable_trim_angles,
  stack_aerodynamics};
use super::annular_slosh::AnnularSlosh;
use super::data::{
  ControlData, SEA_LEVEL_PRESSURE, STANDARD_GRAVITY, TONNE_FORCE};
use super::linear_stability::{
  attitude_controller, highest_angular_frequency, AirStream, ControlDesign,
  Loading, PitchLoop, PitchPlane, StabilityMargins};
use super::mass_model::{
  header_propellant_mass_model, payload_mass_model, ship_outline, Part};
use super::structure::{beam_model, vehicle_beam, MainPropellant};
use super::StarshipError;
use super::vehicle::{
  Configuration, ShapedVehicle, Starship, STACK_COORDINATES, STAGE_COORDINATES};
use crate::simulation::vehicle::InstalledEngine;
use crate::simulation::{
  fly_phase, EffectorSettings, FeedSelection, FlightCommand, FlightDispersions,
  FlightEnvironment, FlightSummary, FlightVehicle, NoRecorder, PhaseSettings,
  PhaseStatus, TankKnot, VehicleShapes, VehicleState, SURFACE_CAPACITY};

const HERTZ: f64 = 2.0 * core::f64::consts::PI;

/// Between two commands of the autopilot, s.
const PERIOD: f64 = 0.02;

fn starship() -> &'static Starship<f64>
{
  static DATA: OnceLock<Starship<f64>> = OnceLock::new();
  DATA.get_or_init(|| Starship::version_3().unwrap())
}

fn stack() -> &'static ShapedVehicle<f64, STACK_COORDINATES>
{
  static VEHICLE: OnceLock<ShapedVehicle<f64, STACK_COORDINATES>> =
    OnceLock::new();
  VEHICLE.get_or_init(|| starship().full_stack().unwrap())
}

fn booster() -> &'static ShapedVehicle<f64, STAGE_COORDINATES>
{
  static VEHICLE: OnceLock<ShapedVehicle<f64, STAGE_COORDINATES>> =
    OnceLock::new();
  VEHICLE.get_or_init(|| starship().booster_alone().unwrap())
}

fn ship() -> &'static ShapedVehicle<f64, STAGE_COORDINATES>
{
  static VEHICLE: OnceLock<ShapedVehicle<f64, STAGE_COORDINATES>> =
    OnceLock::new();
  VEHICLE.get_or_init(|| starship().ship_alone(true).unwrap())
}

fn close(found: f64, expected: f64, tolerance: f64)
{
  assert!((found / expected - 1.0).abs() < tolerance,
    "{found} instead of {expected}");
}

/// The booster's tanks filled to a share, the ship's full.
fn booster_filled_to(share: f64) -> MainPropellant<f64>
{
  let full = starship().full_propellant();
  MainPropellant
  {
    booster_oxygen: share * full.booster_oxygen,
    booster_methane: share * full.booster_methane,
    ..full
  }
}

/// The stack's tanks at a loading, all engines of the booster at a thrust in N.
fn stack_loading(propellant: &MainPropellant<f64>, thrust: f64) -> Loading<f64>
{
  let tube = propellant.booster_methane.min(starship().booster_tanks.tube_mass);
  Loading
  {
    tank_masses: vec![
      propellant.booster_oxygen,
      (propellant.booster_methane - tube).max(1.0e3), tube,
      propellant.ship_oxygen, propellant.ship_methane],
    thrust,
    gimballed_thrust: thrust * 13.0 / 33.0,
    drag: 0.0,
  }
}

/// 5250 t of propellant and 545 t of structure and payload, wherever one asks
/// for them: in the beam, in the vehicle, in the data.
#[test]
fn the_stack_weighs_what_its_parts_weigh()
{
  let expected = 3.65e6 + 1.6e6 + 319.0e3 + 126.0e3 + 100.0e3;
  let full = starship().full_propellant();
  let beam = starship().beam(Configuration::FullStack, &full).unwrap();
  // The tip of the beam is a millimetre wide.
  close(beam.total_mass(), expected, 1.0e-6);
  let vehicle = &stack().vehicle;
  let liquid: f64 = vehicle.full_tanks().iter().sum();
  close(vehicle.structure_integrals.mass + liquid, expected, 1.0e-12);
  let ship = &ship().vehicle;
  let liquid: f64 = ship.full_tanks().iter().sum();
  close(ship.structure_integrals.mass + liquid, 1.826e6, 1.0e-12);
  let booster = &booster().vehicle;
  let liquid: f64 = booster.full_tanks().iter().sum();
  close(booster.structure_integrals.mass + liquid, 3.969e6, 1.0e-12);
}

/// The webcasts of Flights 12 to 16 give 5740 to 5850 t at lift-off with 34 to
/// 38 t of payload instead of 100 (research, `v3.liftoff_mass`).
#[test]
fn lift_off_mass_and_thrust_to_weight()
{
  let vehicle = &stack().vehicle;
  let mass = vehicle.structure_integrals.mass
    + vehicle.full_tanks().iter().sum::<f64>();
  assert!((5.70e6..5.85e6).contains(&(mass - 100.0e3 + 36.0e3)));
  let thrust: f64 = vehicle.engines.iter().map(|installed| {
    engine_output(&installed.engine, installed.engine.design_chamber_pressure,
      SEA_LEVEL_PRESSURE).thrust
  }).sum();
  // Official: 8240 tf for all; 33 times the official 250 tf is 8250.
  close(thrust, 8240.0 * TONNE_FORCE, 2.0e-3);
  // DLR gives 1.4 for version 1.
  let ratio = thrust / (mass * STANDARD_GRAVITY);
  assert!((1.40..1.45).contains(&ratio), "{ratio}");
}

/// Full thrust empties the tanks sooner than the webcasts show, by the throttle
/// that they show: 0.95 to 1.0 on average on the booster until T+138 to 142 s.
/// The ship burned for 344 to 348 s.
#[test]
fn burn_times()
{
  let data = starship();
  let flow = |engine: &Starship<f64>, vacuum: bool| {
    let engine = if vacuum { &engine.vacuum_engine }
      else { &engine.sea_level_engine };
    engine_output(engine, engine.design_chamber_pressure, 0.0).mass_flow
  };
  let ascent = data.booster.propellant_mass
    - data.return_propellant().iter().sum::<f64>();
  let booster = ascent / (33.0 * flow(data, false));
  let throttle = [booster / 142.0, booster / 138.0];
  assert!(throttle[0] > 0.90 && throttle[1] < 1.0, "{booster} s");
  let full = data.full_propellant();
  let usable = full.ship_oxygen + full.ship_methane - 14.0e3;
  let ship = usable / (3.0 * (flow(data, false) + flow(data, true)));
  assert!((344.0..355.0).contains(&ship), "{ship} s");
  // The upper methane tank runs dry some seconds before cut-off; the tube
  // holds what is left.
  let below = data.booster_tanks.tube_mass - data.return_propellant()[1];
  let methane_flow = 33.0 * flow(data, false) / 4.6;
  assert!((7.0..11.0).contains(&(below / methane_flow)));
}

/// Ideal velocity against what the webcasts show plus the losses that the
/// research integrated from them, all relative to the ground: cut-off at 1586
/// to 1667 m/s after losses of 1049 to 1071 (gravity) and 19 to 20 m/s (drag).
#[test]
fn ideal_velocities()
{
  let data = starship();
  // The payload of those flights. A mean over the climb of the specific
  // impulse, 331.8 s at sea level and 350 s in vacuum: the pressure falls by e
  // in the first half of the burn.
  let payload = 36.0e3;
  let start = 5.795e6 - 100.0e3 + payload;
  let kept = data.return_propellant().iter().sum::<f64>();
  let end = start - (data.booster.propellant_mass - kept);
  let first = 345.0 * STANDARD_GRAVITY * (start / end).ln();
  let seen = [1586.0 + 1049.0 + 19.0, 1667.0 + 1071.0 + 20.0];
  // More than was seen, because the booster kept 350 to 480 t in fact.
  assert!(first > seen[0] && first < 1.10 * seen[1], "{first} m/s");

  // Thrust-weighted: 3 x 263.7 tf at 350 s and 3 x 275 tf at 375 s.
  let impulse = (263.71 + 275.0) / (263.71 / 350.0 + 275.0 / 375.0);
  let full = |payload: f64| {
    data.ship.dry_mass + payload + data.ship.propellant_mass
  };
  let ideal = |payload: f64, end: f64| {
    impulse * STANDARD_GRAVITY * (full(payload) / end).ln()
  };
  // From staging at 1600 to 1687 m/s to cut-off at 7316 to 7366 m/s with 295 to
  // 325 t left: the rest was lost to gravity and steering.
  let gained = 7340.0 - 1640.0;
  let losses = ideal(payload, 310.0e3) - gained;
  assert!((300.0..700.0).contains(&losses), "{losses} m/s");
  // With the residuals of the data 100 t less than that are left. The engines
  // stop earlier: FAA-EA2024 p. 13 has 70 t in the main tanks at landing, after
  // the ship has vented most of what was there. Section 9.3.
  let empty = |payload: f64| {
    data.ship.dry_mass + payload + 14.0e3 + data.ship.header_propellant_mass
  };
  assert!((80.0e3..120.0e3).contains(&(310.0e3 - empty(payload))));
  let without = empty(payload) - 14.0e3;
  for seen in [295.0e3, 325.0e3]
  {
    assert!((70.0e3..2.0 * 70.0e3).contains(&(seen - without)));
  }
  // With the design payload of 100 t and empty tanks the two stages exceed what
  // those flights needed, with 92 m/s to reach orbit.
  let start = 5.795e6;
  let end = start - (data.booster.propellant_mass - kept);
  let both = 345.0 * STANDARD_GRAVITY * (start / end).ln()
    + ideal(100.0e3, empty(100.0e3));
  let needed = 7340.0 + 92.0 + 1060.0 + 20.0 + losses;
  assert!(both > needed && both < 1.1 * needed, "{both} m/s, {needed} m/s");
}

/// The thrust of each ring of engines passes through the axis, but for the
/// centre trio of the booster, whose spacing is 108, 144 and 108 degrees.
#[test]
fn engines_are_arranged_around_the_axis()
{
  let offset = |vehicle: &[InstalledEngine<f64>]| {
    let sum = vehicle.iter().fold([0.0; 2], |sum, engine| {
      [sum[0] + engine.lateral_position[0], sum[1] + engine.lateral_position[1]]
    });
    sum.map(|x| x / vehicle.len() as f64)
  };
  let [y, z] = offset(&ship().vehicle.engines);
  assert!(y.abs() < 1.0e-15 && z.abs() < 1.0e-15);
  let [y, z] = offset(&stack().vehicle.engines);
  assert!(y.abs() < 1.0e-15);
  close(z, 1.1 * (1.0 + 2.0 * (108.0_f64).to_radians().cos()) / 33.0, 1.0e-12);
  let gimballed = |vehicle: &[InstalledEngine<f64>]| {
    vehicle.iter().filter(|engine| engine.actuator.is_some()).count()
  };
  // From the gimbal to the exit: a centre engine of the booster reaches 0.5 m
  // below the outer ring.
  let below = |vehicle: &[InstalledEngine<f64>], index: usize| {
    vehicle[index].exit_distance
  };
  close(below(&booster().vehicle.engines, 0), 2.3108 + 0.5, 1.0e-4);
  close(below(&booster().vehicle.engines, 12), 2.3108 + 0.2, 1.0e-4);
  close(below(&booster().vehicle.engines, 32), 2.3108, 1.0e-4);
  close(below(&ship().vehicle.engines, 5), 2.58, 1.0e-12);
  assert_eq!(gimballed(&stack().vehicle.engines), 13);
  assert_eq!(gimballed(&ship().vehicle.engines), 3);
}

/// Bending is the same in both planes, the axial mode has no lateral part, and
/// the two halves of the vehicle meet where the ship stands on the truss.
#[test]
fn shapes_are_alike_in_both_planes()
{
  let shapes = &stack().shapes;
  for station in [-1.4, 0.0, 0.39, 30.0, 69.99, 70.0, 100.0, 122.08]
  {
    let section = shapes.section(station).unwrap();
    for (y, z) in [(0, 1), (2, 3)]
    {
      assert_eq!(section.lateral_y[y], section.lateral_z[z]);
      assert_eq!(section.slope_y[y], section.slope_z[z]);
      assert_eq!(section.lateral_y[z], 0.0);
      assert_eq!(section.lateral_z[y], 0.0);
    }
    assert_eq!(section.lateral_y[4], 0.0);
    assert!(section.axial[4] != 0.0);
  }
  assert!(shapes.section(123.0).is_none());
}

/// A payload bay may be empty: the stack is lighter by the payload and bends
/// faster.
#[test]
fn the_stack_flies_without_payload()
{
  let mut data = starship().clone();
  data.ship.payload_mass = 0.0;
  let empty = data.full_stack().unwrap().vehicle;
  let loaded = &stack().vehicle;
  assert!((loaded.structure_integrals.mass - empty.structure_integrals.mass
    - 100.0e3).abs() < 1.0e-5);
  let loading = stack_loading(&data.full_propellant(), 8.0e7);
  let [with, without] = [loaded, &empty].map(|vehicle| {
    PitchPlane::new(vehicle, &loading, None).unwrap()
      .free_angular_frequencies().unwrap()[2]
  });
  assert!((1.02..1.1).contains(&(without / with)), "{}", without / with);
  let alone = data.ship_alone(true).unwrap().vehicle.structure_integrals;
  close(alone.mass, data.ship.dry_mass, 1.0e-12);
}

/// Behind the thrust plate the shape goes on along its tangent.
#[test]
fn the_engines_hang_on_a_rigid_extension()
{
  let shapes = &stack().shapes;
  let (at, behind) =
    (shapes.section(0.389).unwrap(), shapes.section(-1.0).unwrap());
  for mode in [1, 3]
  {
    assert_eq!(at.slope_z[mode], behind.slope_z[mode]);
    close(behind.lateral_z[mode] - at.lateral_z[mode],
      -1.389 * at.slope_z[mode], 1.0e-9);
  }
}

/// `S(x)` against a sum over the slope of the displaced axis, on both sides of
/// O. That slope is not the rotation of the sections: shear lies between them.
#[test]
fn slope_products_are_integrals_of_slopes()
{
  let shapes = &stack().shapes;
  let modes = [1, 3];
  for end in [-1.0, 0.2, 40.0, 95.0]
  {
    let count = 2000;
    let step = end / count as f64;
    let mut sum = [[0.0; 2]; 2];
    let at = |i: usize| {
      let section = shapes.section(step * i as f64).unwrap();
      modes.map(|mode| section.lateral_z[mode])
    };
    let mut last = at(0);
    for i in 1..=count
    {
      let next = at(i);
      let slope = [0, 1].map(|k| (next[k] - last[k]) / step);
      for (row, a) in sum.iter_mut().zip(slope)
      {
        for (entry, b) in row.iter_mut().zip(slope)
        {
          *entry += a * b * step;
        }
      }
      last = next;
    }
    let found = shapes.slope_products(end).unwrap();
    for (row, &i) in modes.iter().enumerate()
    {
      for (column, &j) in modes.iter().enumerate()
      {
        close(found[i][j], sum[row][column], 1.0e-4);
      }
    }
    assert_eq!(found[0][1], 0.0);
    assert_eq!(found[0][0], found[1][1]);
  }
}

/// Centre of mass and pitch inertia of the flight vehicle against the line
/// masses of the beam. The liquid of the vehicle has less inertia: near its
/// ends it does not turn with the tank.
#[test]
fn centre_of_mass_and_inertia_agree_with_the_beam()
{
  let full = starship().full_propellant();
  let beam = starship().beam(Configuration::FullStack, &full).unwrap();
  let mut sums = [0.0; 3];
  let mut add = |mass: f64, x: f64| {
    for (sum, term) in sums.iter_mut().zip([mass, mass * x, mass * x * x])
    {
      *sum += term;
    }
  };
  for pair in beam.stations().windows(2)
  {
    let length = pair[1].station - pair[0].station;
    for i in 0..100
    {
      let share = (i as f64 + 0.5) / 100.0;
      let line = pair[0].section.mass_per_length * (1.0 - share)
        + pair[1].section.mass_per_length * share;
      add(line * length / 100.0, pair[0].station + share * length);
    }
  }
  for point in beam.point_masses()
  {
    add(point.mass, point.station);
  }
  for column in beam.liquid_columns()
  {
    for i in 0..500
    {
      let share = (i as f64 + 0.5) / 500.0;
      add(column.mass() / 500.0, column.bottom_station + share * column.height);
    }
  }
  let center = sums[1] / sums[0];
  let plane = PitchPlane::new(
    &stack().vehicle, &stack_loading(&full, 8.0e7), None).unwrap();
  assert!((plane.center_of_mass() - center).abs() < 0.05);
  let ratio = plane.inertia() / (sums[2] - sums[0] * center * center);
  assert!((0.985..1.0).contains(&ratio), "{ratio}");
}

/// The dry ship as a beam turns like the ship as particles: line masses with
/// their rotary inertia, and lumped parts with the inertia they lost. Without
/// the rotary inertia 0.9 % would be missing.
#[test]
fn the_dry_beam_turns_like_the_particles()
{
  let data = starship();
  let model = data.structure(Configuration::Ship { with_payload: true });
  let particles = ShapeIntegrals::<f64, 0>::from_particles(
    &model.particles(|x| Some(BeamSection::undeformed(x))).unwrap());
  let beam = vehicle_beam(&model, &data.materials, 1.0, vec![]).unwrap();
  let [mut moment, mut across, mut rotary] = [0.0; 3];
  for pair in beam.stations().windows(2)
  {
    let length = pair[1].station - pair[0].station;
    for i in 0..200
    {
      let share = (i as f64 + 0.5) / 200.0;
      let blend = |a: f64, b: f64| (a + share * (b - a)) * length / 200.0;
      let (aft, fore) = (&pair[0].section, &pair[1].section);
      let mass = blend(aft.mass_per_length, fore.mass_per_length);
      let x = pair[0].station + share * length;
      moment += mass * x;
      across += mass * x * x;
      rotary +=
        blend(aft.rotary_inertia_per_length, fore.rotary_inertia_per_length);
    }
  }
  for point in beam.point_masses()
  {
    moment += point.mass * point.station;
    across += point.mass * point.station * point.station;
    rotary += point.transverse_inertia;
  }
  // The tip of the beam is 1 mm wide.
  close(beam.total_mass(), particles.mass, 1.0e-5);
  close(moment, particles.first_moment[0], 1.0e-5);
  assert!(rotary > 0.008 * across);
  // About both transverse axes: the shield and the flaps make them differ.
  let mean = 0.5 * (particles.inertia[1][1] + particles.inertia[2][2]);
  close(across + rotary, mean, 2.0e-4);
}

/// Two neighbours become one mass at their centre with the inertia of the
/// pair; a third part 3 m away stays alone, and one behind the wall goes to its
/// edge with the inertia of its distance.
#[test]
fn neighbours_become_one_mass()
{
  let data = starship();
  let part = |mass: f64, x: f64, y: f64, ring_radius: f64| Part
  {
    mass, position: [x, y, 0.0], ring_radius,
  };
  let mut model = data.structure(Configuration::Booster);
  let edge = model.walls[0].aft_station;
  model.parts = vec![
    part(300.0, 21.5, 0.0, 2.0), part(100.0, 20.0, 3.0, 0.0),
    part(50.0, 24.5, 0.0, 0.0), part(10.0, edge - 1.5, 0.0, 0.0)];
  let beam = vehicle_beam(&model, &data.materials, 1.0, vec![]).unwrap();
  let points = beam.point_masses();
  assert_eq!(points.len(), 3);
  assert_eq!((points[0].station, points[0].mass), (edge, 10.0));
  close(points[0].transverse_inertia, 10.0 * 1.5 * 1.5, 1.0e-12);
  close(points[1].station, 21.125, 1.0e-14);
  assert_eq!(points[1].mass, 400.0);
  // Reduced mass 75 kg at a distance of 1.5 m, half of 300 kg on a ring of 2 m
  // and half of 100 kg 3 m off the axis.
  close(points[1].transverse_inertia, 75.0 * 2.25 + 600.0 + 450.0, 1.0e-12);
  close(points[1].axial_inertia, 1200.0 + 900.0, 1.0e-12);
  assert_eq!((points[2].station, points[2].mass), (24.5, 50.0));
}

/// The skin is a thin tube times the stiffness factor, all four stiffnesses
/// alike; the mass does not follow the factor.
#[test]
fn the_beam_has_the_stiffness_of_its_skin()
{
  let data = starship();
  let model = data.structure(Configuration::Booster);
  let beam = |factor: f64| {
    vehicle_beam(&model, &data.materials, factor, vec![]).unwrap()
      .stations()[0].section
  };
  let (bare, stiffened) = (beam(1.0), beam(1.3));
  let (radius, thickness, modulus) = (4.5_f64, 3.97e-3, 214.1e9);
  let area = 2.0 * core::f64::consts::PI * radius * thickness;
  close(bare.axial_stiffness, modulus * area, 1.0e-12);
  close(bare.bending_stiffness, modulus * area * radius * radius / 2.0,
    1.0e-12);
  for (one, other) in [
    (bare.bending_stiffness, stiffened.bending_stiffness),
    (bare.shear_stiffness, stiffened.shear_stiffness),
    (bare.axial_stiffness, stiffened.axial_stiffness),
    (bare.torsional_stiffness, stiffened.torsional_stiffness)]
  {
    close(other, 1.3 * one, 1.0e-14);
  }
  assert_eq!(bare.mass_per_length, stiffened.mass_per_length);
}

/// Work done on the oxygen around the tube, equation (8.2): pressure makes
/// room by squeezing the liquid of the ring and by widening the whole hull, and
/// stretching the hull takes room away over its whole section.
#[test]
fn the_ring_of_oxygen_gives_way_like_ring_and_hull()
{
  let data = starship();
  let full = data.full_propellant();
  let columns = data.columns(Configuration::Booster, &full).unwrap();
  let ring = columns[0].as_ref().unwrap();
  let (hull, tube) = (4.5_f64, 1.5_f64);
  let pi = core::f64::consts::PI;
  let area = pi * (hull * hull - tube * tube);
  close(ring.area, area, 1.0e-14);
  close(ring.mass(), data.booster_tanks.oxygen_mass, 1.0e-12);
  let pressure = 1.0e5;
  // Plane strain: hoop strain (1 - nu^2) p R / (E t).
  let hoop = 0.91 * pressure * hull / (214.1e9 * 3.97e-3);
  let room = area * pressure / 1.412e9
    + pi * hull * hull * ((1.0 + hoop) * (1.0 + hoop) - 1.0);
  close(pressure / ring.effective_bulk_modulus, room / area, 1.0e-3);
  // A stretch e narrows the hull by nu e.
  let stretch = 1.0e-6_f64;
  let lost = pi * hull * hull * (1.0 - (1.0 - 0.3 * stretch).powi(2));
  close(2.0 * ring.wall_poisson_ratio * stretch, lost / area, 1.0e-5);
  // The tube is not part of the hull.
  let methane = columns[2].as_ref().unwrap();
  assert_eq!(methane.wall_poisson_ratio, 0.0);
  close(methane.area, pi * tube * tube, 1.0e-14);
}

/// First bending of the stack against exact modes of the same beam, from
/// lift-off to burnout: shapes of one loading serve all.
///
/// Saturn V, 10 m wide and 110 m long but half as heavy, had about 1 Hz (NASA
/// CR-1539, volume I).
#[test]
fn one_set_of_shapes_serves_the_whole_burn()
{
  let mut last = 0.0;
  for (share, least, greatest) in
    [(1.0, 0.6, 0.8), (0.55, 0.7, 1.0), (0.1, 0.9, 1.2)]
  {
    let propellant = booster_filled_to(share);
    let beam =
      starship().beam(Configuration::FullStack, &propellant).unwrap();
    let exact = BendingModes::new(&beam, &beam_model(), 2).unwrap();
    let exact = exact.angular_frequencies();
    let plane = PitchPlane::new(
      &stack().vehicle, &stack_loading(&propellant, 8.0e7), None).unwrap();
    let found = plane.free_angular_frequencies().unwrap();
    assert_eq!(found.len(), 4);
    assert!(found[1] < 1.0e-3 * found[2], "rigid motion: {found:?}");
    // The liquid of the vehicle is lighter to turn, which the beam ignores:
    // up to 3 % of frequency.
    assert!((1.0..1.035).contains(&(found[2] / exact[0])),
      "{share}: {found:?} {exact:?}");
    assert!((0.99..1.05).contains(&(found[3] / exact[1])),
      "{share}: {found:?} {exact:?}");
    let hertz = found[2] / HERTZ;
    assert!((least..greatest).contains(&hertz), "{share}: {hertz} Hz");
    assert!(hertz > last, "a lighter vehicle vibrates faster");
    last = hertz;
  }
}

/// The stages alone are short and stiff: several hertz.
#[test]
fn stages_alone_are_stiff()
{
  let data = starship();
  let [oxygen, methane] = data.return_propellant();
  let plane = PitchPlane::new(&booster().vehicle, &Loading
  {
    tank_masses: vec![oxygen, 1.0e3, methane], thrust: 7.35e6,
    gimballed_thrust: 7.35e6, drag: 0.0,
  }, None).unwrap();
  let found = plane.free_angular_frequencies().unwrap()[2] / HERTZ;
  assert!((3.5..4.5).contains(&found), "{found} Hz");
  let headers =
    [&data.ship_tanks.oxygen_header, &data.ship_tanks.methane_header];
  for (masses, least, greatest) in [
    ([1.229e6, 3.4e5], 4.0, 5.5), ([10.0e3, 4.0e3], 6.5, 9.0)]
  {
    let plane = PitchPlane::new(&ship().vehicle, &Loading
    {
      tank_masses: vec![masses[0], masses[1], headers[0].propellant_mass,
        headers[1].propellant_mass],
      thrust: 1.0e7, gimballed_thrust: 7.0e6, drag: 0.0,
    }, None).unwrap();
    let found = plane.free_angular_frequencies().unwrap()[2] / HERTZ;
    assert!((least..greatest).contains(&found), "{found} Hz");
  }
}

/// The highest frequency of each vehicle, drained: it sets the step. The two
/// planes by themselves give bending, two masses on a spring the axial mode.
#[test]
fn the_highest_frequency_sets_the_step()
{
  let data = starship();
  let stack = &stack().vehicle;
  let full = stack_loading(&data.full_propellant(), 8.0e7);
  let plane = PitchPlane::new(stack, &full, None).unwrap()
    .free_angular_frequencies().unwrap();
  let highest = highest_angular_frequency(stack, &full.tank_masses).unwrap();
  // Alone on the axis: K / (M - S^2 / m).
  let mut integrals = stack.structure_integrals;
  for tank in &stack.tanks
  {
    integrals = integrals.add(&tank.knots[tank.knots.len() - 1].integrals);
  }
  let moved = integrals.translation_coupling[4][0];
  let axial = (stack.structural_model.stiffness[4][4]
    / (integrals.modal_mass[4][4] - moved * moved / integrals.mass)).sqrt();
  close(highest, axial.max(plane[3]), 1.0e-3);

  // One step of 0.02 s is enough for the stack and the booster, but not for the
  // ship.
  let dry = |masses: [f64; 6], count: usize| masses[..count].to_vec();
  for (highest, steps) in [
    (highest_angular_frequency(stack, &dry(stack.dry_tanks(), 5)).unwrap(), 1),
    (highest_angular_frequency(
      &booster().vehicle, &dry(booster().vehicle.dry_tanks(), 3)).unwrap(), 1),
    (highest_angular_frequency(
      &ship().vehicle, &dry(ship().vehicle.dry_tanks(), 4)).unwrap(), 2)]
  {
    let needed = (highest * PERIOD / 2.8).ceil() as usize;
    assert_eq!(needed, steps, "{highest} rad/s");
  }
}

/// Twenty metres and a fifth of it give the same modes.
#[test]
fn elements_are_short_enough()
{
  let data = starship();
  let beam = data.beam(
    Configuration::Booster, &data.reference_propellant(Configuration::Booster))
    .unwrap();
  let [coarse, fine] = [beam_model(), BeamModel::in_flight(5.0)]
    .map(|model| BendingModes::new(&beam, &model, 2).unwrap());
  for (a, b) in
    coarse.angular_frequencies().iter().zip(fine.angular_frequencies())
  {
    close(*a, *b, 3.0e-3);
  }
}

/// Slosh in the vehicle: the ring formula in the booster's oxygen, half a hertz
/// or less in all tanks at lift-off (0.35 Hz in a paper on a launcher like SLS,
/// NTRS 20170005394), and no more mass than there is liquid.
#[test]
fn slosh_frequencies()
{
  let data = starship();
  let ring = AnnularSlosh::<f64>::new(1.5, 4.5).unwrap();
  let acceleration = 13.96;
  for (index, tank) in stack().vehicle.tanks.iter().enumerate()
  {
    if tank.slosh.is_none() { continue; }
    let knot = &tank.knots[6];
    let square =
      knot.slosh_stiffness_per_acceleration / knot.slosh_mass * acceleration;
    let hertz = square.sqrt() / HERTZ;
    assert!((0.3..0.5).contains(&hertz), "tank {index}: {hertz} Hz");
    assert!(knot.slosh_mass < 0.4 * knot.mass);
    // The damping of the baffles is 1 % of critical.
    let critical = 2.0 * knot.slosh_mass * square.sqrt();
    close(knot.baffle_damping * acceleration.sqrt() / critical, 0.01, 1.0e-12);
    // That of viscosity in deep liquid is 4.98 / (2 pi) of the root of
    // nu / sqrt(a R^3), Mikishev and Dorozhkin: note PS, equation (53). These
    // tanks are not quite deep, which adds up to 4 %.
    let radius: f64 = if index == 0 { 18.0_f64.sqrt() } else { 4.5 };
    let is_oxygen = index == 0 || index == 3;
    let viscosity = if is_oxygen { 3.02e-7_f64 } else { 4.03e-7 };
    close(
      knot.viscous_damping * acceleration.powf(0.25) / critical,
      4.98 / HERTZ
        * (viscosity / (acceleration * radius.powi(3)).sqrt()).sqrt(), 5.0e-2);
    if index == 0
    {
      let depth = knot.mass / 1237.8
        / (core::f64::consts::PI * (4.5 * 4.5 - 1.5 * 1.5));
      close(square,
        acceleration * ring.frequency_squared_per_acceleration(depth), 1.0e-12);
      // The mass is that of the cylinder of the same area: 4 % off.
      close(knot.slosh_mass, 1237.8 * ring.volume(depth), 0.05);
    }
  }
  assert_eq!(data.ship_tanks.oxygen.geometry.radius, 4.5);
}

/// The estimate of 1 % stands for a ring of a quarter of a metre at every weld
/// of the hull, 1.83 m apart, when the liquid climbs a tenth of the radius: the
/// mean over the levels between two rings (Miles's formula).
#[test]
fn slosh_damping_is_that_of_narrow_rings()
{
  let tank = TankGeometry::<f64>::upright_cylinder(4.5, 40.0).unwrap();
  let mean = |width: f64| {
    let rings: Vec<_> = (1..22).map(|i| {
      RingBaffle::new(&tank, 1.83 * i as f64, width).unwrap()
    }).collect();
    (0..12).map(|k| {
      let depth = 20.0 + 1.83 * k as f64 / 12.0;
      let mass = 1237.8 * core::f64::consts::PI * 4.5 * 4.5 * depth;
      let liquid =
        LiquidState::with_mass(&tank, 1237.8, 3.0e-7, 0.0184, mass).unwrap();
      LateralSlosh::<f64, 1>::evaluate(&tank, &liquid)
        .ring_baffle_damping(&rings, 0.45).damping_ratio
    }).sum::<f64>() / 12.0
  };
  let estimate = starship().unpublished.slosh_damping_ratio;
  assert!(mean(0.2) < estimate && estimate < mean(0.3));
}

/// 38.9 kPa at Mach 1.57, near the greatest dynamic pressure that the webcasts
/// give: 38 to 40 kPa, Mach 1.3 to 1.6.
fn dense_air() -> AirStream<f64>
{
  let speed = 462.0;
  let air = us_standard_atmosphere_1976::<f64>().state_at_altitude(11_000.0);
  AirStream
  {
    speed, environment: AerodynamicEnvironment::with_insulated_wall(air, speed),
  }
}

fn stack_margins(
  share: f64,
  thrust_per_engine: f64,
  air: Option<&AirStream<f64>>,
  data: &ControlData<f64>) -> StabilityMargins<f64>
{
  let loading = stack_loading(
    &booster_filled_to(share), 33.0 * thrust_per_engine * TONNE_FORCE);
  let plane = PitchPlane::new(&stack().vehicle, &loading, air).unwrap();
  let control =
    ControlDesign::new(data, &starship().unpublished, PERIOD).unwrap();
  PitchLoop { plane, control }.margins()
}

/// NASA SP-8036 begins designs with 6 dB and 40 degrees: twice the gain, half
/// of it where the air makes a lower limit, and the phase, at all three times.
#[test]
fn the_attitude_loop_has_margins_in_the_ascent()
{
  let air = dense_air();
  for (name, margins) in [
    ("lift-off",
      stack_margins(1.0, 250.0, None, &ControlData::stack_at_lift_off())),
    ("greatest dynamic pressure",
      stack_margins(0.557, 260.6, Some(&air),
        &ControlData::stack_at_greatest_dynamic_pressure())),
    ("burnout",
      stack_margins(0.1, 263.7, None, &ControlData::stack_at_burnout()))]
  {
    assert_eq!(margins.unstable_poles, 0, "{name}");
    let phase = margins.phase_margin().unwrap().to_degrees();
    assert!(phase > 40.0, "{name}: {phase} degrees");
    let (up, down) = margins.gain_margins();
    let up = 20.0 * up.unwrap().log10();
    assert!(up > 6.0, "{name}: {up} dB");
    // Only the air sets a least gain.
    assert_eq!(down.is_some(), name.starts_with("greatest"), "{name}");
    if let Some(down) = down
    {
      assert!(20.0 * down.log10() > 6.0, "{name}: {down}");
    }
  }
}

/// Alone, either stage keeps 6 dB and 42 degrees, the ship over its whole burn
/// with and without payload. Between 60 and 95 % of its propellant the empty
/// ship comes closest: the two liquids slosh with one frequency.
#[test]
fn the_attitude_loop_has_margins_after_separation()
{
  let data = starship();
  let full = data.full_propellant();
  let headers = [data.ship_tanks.oxygen_header.propellant_mass,
    data.ship_tanks.methane_header.propellant_mass];
  let check = |plane: PitchPlane<f64>, gains: &ControlData<f64>, name: &str| {
    let control =
      ControlDesign::new(gains, &data.unpublished, PERIOD).unwrap();
    let margins = PitchLoop { plane, control }.margins();
    let phase = margins.phase_margin().unwrap().to_degrees();
    let up = margins.gain_margins().0.unwrap();
    assert_eq!(margins.unstable_poles, 0, "{name}");
    assert!(phase > 42.0 && up > 2.0, "{name}: {phase} degrees, {up}");
  };
  let empty = data.ship_alone(false).unwrap().vehicle;
  for vehicle in [&ship().vehicle, &empty]
  {
    for share in [1.0, 0.9, 0.8, 0.7, 0.5, 0.3, 0.13, 0.05, 0.01]
    {
      check(PitchPlane::new(vehicle, &Loading
      {
        tank_masses: vec![share * full.ship_oxygen, share * full.ship_methane,
          headers[0], headers[1]],
        thrust: 1616.0 * TONNE_FORCE, gimballed_thrust: 791.0 * TONNE_FORCE,
        drag: 0.0,
      }, None).unwrap(), &ControlData::ship_in_ascent(), &format!("{share}"));
    }
  }
  for (engines, share) in [(3.0, 1.0), (2.0, 0.6), (1.0, 0.3)]
  {
    let thrust = engines * 263.7 * TONNE_FORCE;
    check(PitchPlane::new(&empty, &Loading
    {
      tank_masses:
        vec![10.0e3, 4.0e3, share * headers[0], share * headers[1]],
      thrust, gimballed_thrust: thrust, drag: 0.0,
    }, None).unwrap(), &ControlData::ship_at_landing(), "landing");
  }
  let kept = data.return_propellant();
  for (share, engines) in [(1.0, 13.0), (0.5, 13.0), (0.3, 3.0), (0.17, 3.0)]
  {
    let thrust = engines * 263.7 * TONNE_FORCE;
    check(PitchPlane::new(&booster().vehicle, &Loading
    {
      tank_masses: vec![share * kept[0], 1.0e3, share * kept[1]],
      thrust, gimballed_thrust: thrust, drag: 0.0,
    }, None).unwrap(), &ControlData::booster_alone(), "booster");
  }
}

/// Both of the ship's main tanks are as wide as the hull and deep, so their
/// waves have one frequency whatever the liquid. Gains that are safe with
/// either wave alone are not with the pair.
#[test]
fn the_two_waves_of_the_ship_have_one_frequency()
{
  let data = starship();
  let full = data.full_propellant();
  let share = 0.8;
  let masses = [share * full.ship_oxygen, share * full.ship_methane,
    data.ship_tanks.oxygen_header.propellant_mass,
    data.ship_tanks.methane_header.propellant_mass];
  let vehicle = data.ship_alone(false).unwrap().vehicle;
  let [oxygen, methane] = [0, 1].map(|i| {
    let tank = &vehicle.tanks[i];
    let (index, fraction) = tank.locate(masses[i]);
    let blend = |f: fn(&TankKnot<f64, STAGE_COORDINATES>) -> f64| {
      let (a, b) = (f(&tank.knots[index]), f(&tank.knots[index + 1]));
      a + fraction * (b - a)
    };
    blend(|knot| knot.slosh_stiffness_per_acceleration)
      / blend(|knot| knot.slosh_mass)
  });
  close(oxygen, methane, 0.01);

  let fast =
    ControlData { natural_frequency: 1.0, ..ControlData::ship_in_ascent() };
  let unstable_poles = |vehicle: &FlightVehicle<f64, STAGE_COORDINATES>| {
    let plane = PitchPlane::new(vehicle, &Loading
    {
      tank_masses: masses.to_vec(), thrust: 1616.0 * TONNE_FORCE,
      gimballed_thrust: 791.0 * TONNE_FORCE, drag: 0.0,
    }, None).unwrap();
    let control =
      ControlDesign::new(&fast, &data.unpublished, PERIOD).unwrap();
    PitchLoop { plane, control }.margins().unstable_poles
  };
  assert_eq!(unstable_poles(&vehicle), 2);
  for frozen in [0, 1]
  {
    // A spring a thousand times stiffer holds the liquid still.
    let mut one_wave = vehicle.clone();
    for knot in &mut one_wave.tanks[frozen].knots
    {
      knot.slosh_stiffness_per_acceleration *= 1.0e3;
    }
    assert_eq!(unstable_poles(&one_wave), 0);
  }
}

/// The stack is statically unstable: the centre of pressure of small angles
/// lies ahead of the centre of mass. The gimbals hold it: a degree of angle of
/// attack takes less than a degree of deflection.
#[test]
fn the_air_turns_the_stack_over()
{
  let loading =
    stack_loading(&booster_filled_to(0.557), 33.0 * 260.6 * TONNE_FORCE);
  let plane =
    PitchPlane::new(&stack().vehicle, &loading, Some(&dense_air())).unwrap();
  let (_, pressure) = plane.normal_force_slope();
  assert!(pressure > plane.center_of_mass() + 30.0 && pressure < 100.0);
  let instability = plane.aerodynamic_instability();
  assert!(instability > 0.0);
  assert!(instability < 0.6 * plane.control_effectiveness());
}

/// The slopes against the whole load of a rigid stack at two small angles.
#[test]
fn normal_force_is_that_of_the_rigid_vehicle()
{
  let data = starship();
  let parts =
    stack_aerodynamics(&data.booster, &data.ship, &data.unpublished).unwrap();
  let air = dense_air();
  let load = |angle: f64| rigid_load(
    &parts, &[air.speed * angle.cos(), 0.0, air.speed * angle.sin()],
    &[0.0; 7], &air.environment);
  let (plus, minus) = (load(1.0e-3), load(-1.0e-3));
  let loading =
    stack_loading(&booster_filled_to(0.557), 33.0 * 260.6 * TONNE_FORCE);
  let plane =
    PitchPlane::new(&stack().vehicle, &loading, Some(&air)).unwrap();
  let (force, station) = plane.normal_force_slope();
  close(force, (minus.force[2] - plus.force[2]) / 2.0e-3, 1.0e-9);
  close(station * force, (plus.moment[1] - minus.moment[1]) / 2.0e-3, 1.0e-9);
}

/// The ship as it enters: residuals in the main tanks, full header tanks, no
/// payload. Mass and centre of mass.
fn entering_ship() -> (f64, [f64; 3])
{
  let data = starship();
  let mut model = data.ship_structure.clone();
  model.parts.extend(header_propellant_mass_model(&data.ship_tanks).parts);
  let sums = ShapeIntegrals::<f64, 0>::from_particles(
    &model.particles(|x| Some(BeamSection::undeformed(x))).unwrap());
  let mut mass = sums.mass;
  let mut moment = sums.first_moment;
  for (tank, residual) in [(&data.ship_tanks.oxygen, 10.0e3),
    (&data.ship_tanks.methane, 4.0e3)]
  {
    mass += residual;
    moment[0] += residual * (tank.bottom_station + 0.7);
  }
  (mass, moment.map(|x| x / mass))
}

/// Behind the nose by 27 m of 52: DLR assumes 25 m, and a study of its flaps
/// finds trim for 43 to 59 % of the length.
#[test]
fn centre_of_mass_at_entry()
{
  let (mass, center) = entering_ship();
  close(mass, 170.65e3, 1.0e-9);
  let behind_nose = 52.1 - 2.58 - center[0];
  assert!((25.0..28.5).contains(&behind_nose), "{behind_nose} m");
  assert!((0.43..0.59).contains(&(behind_nose / 52.1)));
  assert!(center[1].abs() < 1.0e-12 && center[2] > 0.0 && center[2] < 0.3);
}

/// At entry speed, with flaps in the order forward, forward, aft, aft.
fn trim_angles(forward: f64, aft: f64) -> Vec<f64>
{
  let data = starship();
  let parts = ship_aerodynamics(&data.ship, &data.unpublished).unwrap();
  let (_, center) = entering_ship();
  let air = us_standard_atmosphere_1976::<f64>().state_at_altitude(65_000.0);
  let environment = AerodynamicEnvironment::new(air, 1200.0).unwrap();
  let deflections = [forward, forward, aft, aft].map(f64::to_radians);
  stable_trim_angles(
    |angle| pitching_moment(
      &parts, &center, angle, 6000.0, &deflections, &environment),
    0.0, core::f64::consts::PI)
    .into_iter().map(f64::to_degrees).collect()
}

/// With all flaps in the middle of their range the ship rests at 36 degrees,
/// below the 55 to 70 at which it flies. The flaps reach these: fold the
/// aft pair and extend the forward one.
#[test]
fn the_ship_trims_within_the_range_of_its_flaps()
{
  let middle = trim_angles(40.0, 40.0);
  assert_eq!(middle.len(), 1);
  assert!((31.0..41.0).contains(&middle[0]), "{middle:?}");
  let folded_aft = trim_angles(0.0, 80.0);
  let folded_forward = trim_angles(80.0, 0.0);
  assert!(folded_aft[0] > 80.0, "{folded_aft:?}");
  assert!(folded_forward[0] < 25.0, "{folded_forward:?}");
  let between = trim_angles(20.0, 60.0);
  assert!((55.0..70.0).contains(&between[0]), "{between:?}");
}

/// At 70 degrees with flaps in the middle the centre of pressure is behind the
/// centre of mass: the air lowers the nose.
#[test]
fn centre_of_pressure_of_the_entering_ship()
{
  let data = starship();
  let parts = ship_aerodynamics(&data.ship, &data.unpublished).unwrap();
  let (_, center) = entering_ship();
  let air = us_standard_atmosphere_1976::<f64>().state_at_altitude(65_000.0);
  let environment = AerodynamicEnvironment::new(air, 1200.0).unwrap();
  let angle = 70.0_f64.to_radians();
  let velocity = [6000.0 * angle.cos(), 0.0, 6000.0 * angle.sin()];
  let middle = [40.0_f64.to_radians(); 4];
  let load = rigid_load(&parts, &velocity, &middle, &environment);
  let pressure = -load.moment[1] / load.force[2];
  assert!((1.0..5.0).contains(&(center[0] - pressure)), "{pressure} m");
  // A symmetric ship in a symmetric stream.
  let scale = load.force[2].abs();
  assert!(load.force[1].abs() < 1.0e-12 * scale);
  assert!(load.moment[0].abs() < 1.0e-10 * scale);
  assert!(load.moment[2].abs() < 1.0e-10 * scale);
  // Lift with the windward side down.
  assert!(load.force[2] < 0.0);
}

/// The air pushes the falling ship aft, so what is loose in its tanks runs
/// forward, not to their bottoms. Note, section 7.4: with it there the flaps
/// still find 60 degrees, but the same setting trims elsewhere.
#[test]
fn loose_propellant_runs_forward_and_moves_the_trim()
{
  let data = starship();
  let parts = ship_aerodynamics(&data.ship, &data.unpublished).unwrap();
  let air = us_standard_atmosphere_1976::<f64>().state_at_altitude(65_000.0);
  let environment = AerodynamicEnvironment::new(air, 1200.0).unwrap();
  let flaps =
    |forward: f64, aft: f64| [forward, forward, aft, aft].map(f64::to_radians);
  for angle in [30.0_f64, 45.0, 60.0, 75.0, 90.0]
  {
    let (sine, cosine) = angle.to_radians().sin_cos();
    let load = rigid_load(
      &parts, &[6000.0 * cosine, 0.0, 6000.0 * sine], &flaps(20.0, 60.0),
      &environment);
    assert!(load.force[0] < 0.0, "{angle} degrees: {:?}", load.force);
  }
  let (mass, at_bottoms) = entering_ship();
  let loose = [10.0e3, 4.0e3];
  let tanks = &data.ship_tanks;
  let shift = (loose[0]
    * (tanks.common_dome_station - 1.0 - tanks.oxygen.bottom_station - 0.7)
    + loose[1] * (data.ship.station(data.ship.forward_dome_height) + 0.5
      - tanks.methane.bottom_station - 0.7)) / mass;
  assert!((1.1..1.4).contains(&shift), "{shift} m");
  let ahead = [at_bottoms[0] + shift, 0.0, at_bottoms[2]];
  let trim = |center: &[f64; 3], forward: f64, aft: f64| {
    stable_trim_angles(
      |angle| pitching_moment(
        &parts, center, angle, 6000.0, &flaps(forward, aft), &environment),
      0.0, core::f64::consts::PI)[0].to_degrees()
  };
  let moved = trim(&at_bottoms, 20.0, 60.0) - trim(&ahead, 20.0, 60.0);
  assert!((12.0..20.0).contains(&moved), "{moved} degrees");
  assert!(trim(&ahead, 0.0, 80.0) > 59.0);
}

/// Every flap folds away from the stream, on both sides, and its centroid is
/// where the outline puts it.
#[test]
fn flaps_fold_to_leeward()
{
  use super::aerodynamic_shape::flap_surface;
  let ship = &starship().ship;
  for flap in [&ship.forward_flaps, &ship.aft_flaps]
  {
    let [right, left] =
      [1.0, -1.0].map(|side| flap_surface(ship, flap, side, 0.0).unwrap());
    for surface in [&right, &left]
    {
      let centroid = |deflection: f64| {
        let (chord, _) = surface.axes(deflection);
        core::array::from_fn::<f64, 3, _>(|i| {
          surface.hinge_position[i] + surface.centroid_distance * chord[i]
        })
      };
      let (extended, folded) = (centroid(0.0), centroid(1.0));
      assert!(folded[2] < extended[2] - 0.5, "{extended:?} {folded:?}");
      assert!(folded[1].abs() < extended[1].abs());
      close(extended[0], ship.station(flap.centroid[0]), 0.01);
    }
    for i in [0, 2]
    {
      assert_eq!(right.hinge_position[i], left.hinge_position[i]);
    }
    assert_eq!(right.hinge_position[1], -left.hinge_position[1]);
    assert!(right.hinge_position[1] < 0.0);
  }
}

/// The strips cover the outline from the skirt to the tip, and halving them
/// moves the load by less than a percent, at entry and in the ascent.
#[test]
fn strips_are_short_enough()
{
  let data = starship();
  let parts = ship_aerodynamics(&data.ship, &data.unpublished).unwrap();
  let length: f64 = parts.strips.iter().map(|strip| strip.length).sum();
  close(length, 52.1, 1.0e-12);
  let (stations, radii) = ship_outline(&data.ship, 32).unwrap();
  let mut fine = (Vec::new(), Vec::new());
  for i in 0..40
  {
    fine.0.push(stations[0] + (stations[1] - stations[0]) * i as f64 / 40.0);
    fine.1.push(radii[0]);
  }
  fine.0.extend(&stations[1..]);
  fine.1.extend(&radii[1..]);
  let mut refined = parts.clone();
  refined.strips = strips_along_profile(&fine.0, &fine.1).unwrap();
  let atmosphere = us_standard_atmosphere_1976::<f64>();
  for (altitude, speed, angle) in
    [(65_000.0, 6000.0, 1.2), (11_000.0, 460.0, 0.1), (3_000.0, 90.0, 1.5)]
  {
    let environment = AerodynamicEnvironment::new(
      atmosphere.state_at_altitude(altitude), 400.0).unwrap();
    let velocity =
      [speed * f64::cos(angle), 0.0, speed * f64::sin(angle)];
    let [a, b] = [&parts, &refined]
      .map(|parts| rigid_load(parts, &velocity, &[0.0; 4], &environment));
    close(a.force[2], b.force[2], 0.01);
    close(a.moment[1], b.moment[1], 0.01);
  }
}

/// The payload sits in the bay between the methane tank and the nose cone.
#[test]
fn the_payload_is_ahead_of_the_tanks()
{
  let data = starship();
  let parts = payload_mass_model(&data.ship).parts;
  for part in parts
  {
    assert!(part.position[0] > data.ship.station(data.ship.payload_bay_height));
    assert!(part.position[0] < data.ship_tanks.methane_header.station);
  }
}

/// So large that its surface is flat and its gravity uniform, 9.8 m/s^2.
fn flat_ground() -> (FlightEnvironment<f64>, f64)
{
  let (radius, gravity) = (1.0e9, 9.8);
  let planet = Planet::new(
    gravity * radius * radius, radius, 0.0, 0.0, 0.0, gravity).unwrap();
  (FlightEnvironment::calm(planet, us_standard_atmosphere_1976()), radius)
}

/// Flies with one attitude and constant throttles. The angle in degrees that is
/// left between the vehicle and that attitude, and the summary.
fn hold<const N: usize>(
  vehicle: &FlightVehicle<f64, N>,
  state: &mut VehicleState<f64, N>,
  attitude: [f64; 4],
  settings: &PhaseSettings<f64>,
  dispersions: &FlightDispersions<f64>,
  throttle: [f64; ENGINE_CAPACITY]) -> (f64, FlightSummary<f64>)
{
  let command =
    FlightCommand { attitude: AttitudeCommand::hold(attitude), throttle };
  let mut summary = FlightSummary::new();
  let status = fly_phase(
    vehicle, &flat_ground().0, settings, dispersions, state,
    |_, _, _: &mut ()| command, |_, _, _| false, &mut (), &mut NoRecorder,
    &mut summary, usize::MAX);
  assert_eq!(status, PhaseStatus::TimeLimit);
  let cosine: f64 = state.motion.quaternion.iter().zip(&attitude)
    .map(|(a, b)| a * b).sum();
  (2.0 * cosine.abs().min(1.0).acos().to_degrees(), summary)
}

fn settings(
  gains: &ControlData<f64>,
  duration: f64,
  neutral: [f64; SURFACE_CAPACITY],
  uses_engines: bool) -> PhaseSettings<f64>
{
  PhaseSettings
  {
    control_period: PERIOD,
    steps_per_period: 3,
    controller:
      attitude_controller(gains, PERIOD, [1.0; 3], [1.0; 3]).unwrap(),
    effectors: EffectorSettings
    {
      uses_engines, uses_surfaces: !uses_engines, uses_jets: false,
      neutral_deflection: neutral,
      compensates_aerodynamic_torque: !uses_engines,
    },
    feed: FeedSelection::Main,
    // Half a period early, so that rounding of the time does not matter.
    latest_time: duration - 0.5 * PERIOD,
  }
}

/// A flight of the stack over flat ground without air, engines burning, nose
/// up but for a degree. Attitude error in degrees and speed upward, m/s, after
/// `duration` s, and the summary.
fn climb(gains: &ControlData<f64>, duration: f64)
  -> (f64, f64, FlightSummary<f64>)
{
  let vehicle = &stack().vehicle;
  let tilt = 0.5 * 1.0_f64.to_radians();
  let motion = FlexibleState::rigid(
    [flat_ground().1 + 100.0, 0.0, 0.0], [0.0; 3],
    [tilt.cos(), 0.0, tilt.sin(), 0.0], [0.0; 3]);
  let mut state = VehicleState::new(0.0, motion, vehicle.full_tanks());
  for (pressure, engine) in
    state.chamber_pressure.iter_mut().zip(&vehicle.engines)
  {
    *pressure = engine.engine.design_chamber_pressure;
  }
  let vacuum =
    FlightDispersions { density: 0.0, ..FlightDispersions::none() };
  let (error, summary) = hold(
    vehicle, &mut state, [1.0, 0.0, 0.0, 0.0],
    &settings(gains, duration, [0.0; SURFACE_CAPACITY], true), &vacuum,
    [1.0; ENGINE_CAPACITY]);
  (error, state.motion.velocity[0], summary)
}

/// In the simulation, which shares no equation with the linear analysis, the
/// gains of lift-off settle and the speed is the integral of T/m - g. Without
/// air the engines give their thrust in vacuum.
#[test]
fn the_stack_climbs_and_settles()
{
  let duration = 30.0;
  let (error, speed, summary) =
    climb(&ControlData::stack_at_lift_off(), duration);
  assert!(error < 0.2, "{error} degrees");
  let (flow, thrust) = (33.0 * 753.47, 33.0 * 263.71 * TONNE_FORCE);
  let expected = thrust / flow * (5.795e6 / (5.795e6 - flow * duration)).ln()
    - 9.8 * duration;
  close(speed, expected, 2.0e-3);
  close(summary.propellant_used, flow * duration, 2.0e-3);
}

/// The linear analysis says that these gains, far above what the first bending
/// mode tolerates, are unstable. The simulation agrees.
#[test]
fn the_simulation_agrees_about_an_unstable_loop()
{
  let gains = ControlData
  {
    natural_frequency: 1.2, damping_ratio: 0.8, low_pass_frequency: 40.0,
    low_pass_damping: 0.7,
  };
  let margins = stack_margins(1.0, 263.71, None, &gains);
  assert!(margins.unstable_poles > 0);
  let good = climb(&ControlData::stack_at_lift_off(), 12.0).2;
  let bad = climb(&gains, 12.0).2;
  assert!(bad.bending_moment.value > 3.0 * good.bending_moment.value,
    "{} {}", bad.bending_moment.value, good.bending_moment.value);
}

/// The ship at 65 km and 6 km/s with 60 degrees of angle of attack: its flaps
/// alone turn it back from three degrees off, and the air brakes it with the
/// drag of the rigid ship.
#[test]
fn flaps_hold_the_entering_ship()
{
  let data = starship();
  // No payload: with 100 t of it the centre of mass is too far forward.
  let vehicle = &data.ship_alone(false).unwrap().vehicle;
  let half = |degrees: f64| 0.5 * degrees.to_radians();
  // A half turn about the axis between the velocity and the nose puts the
  // windward side down.
  let attitude = |angle: f64| [0.0, half(angle).cos(), 0.0, half(angle).sin()];
  let motion = FlexibleState::rigid(
    [0.0, 0.0, flat_ground().1 + 65.0e3], [6000.0, 0.0, 0.0], attitude(63.0),
    [0.0; 3]);
  let mut state = VehicleState::new(0.0, motion, vehicle.dry_tanks());
  state.propellant[2] = data.ship_tanks.oxygen_header.propellant_mass;
  state.propellant[3] = data.ship_tanks.methane_header.propellant_mass;
  let mut neutral = [0.0; SURFACE_CAPACITY];
  neutral[..4].copy_from_slice(
    &[20.0_f64, 20.0, 60.0, 60.0].map(f64::to_radians));
  state.deflection = neutral;
  let gains = ControlData
  {
    natural_frequency: 0.5, damping_ratio: 0.8, low_pass_frequency: 12.0,
    low_pass_damping: 0.8,
  };
  let (error, summary) = hold(
    vehicle, &mut state, attitude(60.0),
    &settings(&gains, 15.0, neutral, false), &FlightDispersions::none(),
    [0.0; ENGINE_CAPACITY]);
  assert!(error < 0.5, "{error} degrees");
  let slowed = 6000.0 - state.motion.velocity[0];
  // Drag area near 500 m^2, 170.65 t, density 1.6e-4 kg/m^3.
  let air = us_standard_atmosphere_1976::<f64>().state_at_altitude(65.0e3);
  let expected = 0.5 * air.density * 3.6e7 * 500.0 / 170.65e3 * 15.0;
  assert!((0.7..1.3).contains(&(slowed / expected)), "{slowed} {expected}");
  assert!(summary.lateral_specific_force.value > 2.0);
}

/// The booster on its three centre engines above the ground, drawing methane
/// from the tube: it brakes, holds its attitude and leaves the upper tank
/// alone.
#[test]
fn the_booster_brakes_on_three_engines()
{
  let vehicle = &booster().vehicle;
  let tilt = 0.5 * 2.0_f64.to_radians();
  let motion = FlexibleState::rigid(
    [flat_ground().1 + 1500.0, 0.0, 0.0], [-200.0, 0.0, 0.0],
    [tilt.cos(), 0.0, tilt.sin(), 0.0], [0.0; 3]);
  let mut state = VehicleState::new(0.0, motion, vehicle.dry_tanks());
  state.propellant[0] = 70.0e3;
  state.propellant[2] = 28.0e3;
  let mut throttle = [0.0; ENGINE_CAPACITY];
  throttle[..3].fill(1.0);
  let mut settings = settings(
    &ControlData::booster_alone(), 10.0, [0.0; SURFACE_CAPACITY], true);
  settings.feed = FeedSelection::Landing;
  let (error, summary) = hold(
    vehicle, &mut state, [1.0, 0.0, 0.0, 0.0], &settings,
    &FlightDispersions::none(), throttle);
  assert!(error < 0.5, "{error} degrees");
  assert!(state.motion.velocity[0] > -120.0 && state.motion.velocity[0] < 0.0,
    "{}", state.motion.velocity[0]);
  assert_eq!(state.propellant[1], vehicle.dry_tanks()[1]);
  let used = 70.0e3 + 28.0e3 - state.propellant[0] - state.propellant[2];
  close(used, summary.propellant_used, 1.0e-9);
  close((70.0e3 - state.propellant[0]) / used, 3.6 / 4.6, 1.0e-9);
}

/// Single precision gives data, masses and engines to its rounding. The modes
/// need more digits than it has, and `structural_modes` says so instead of
/// returning wrong ones: vehicles are built in double precision.
#[test]
fn single_precision_is_enough_for_the_data_but_not_for_the_modes()
{
  let (single, double) = (Starship::<f32>::version_3().unwrap(), starship());
  close(f64::from(single.ship_structure.mass()),
    double.ship_structure.mass(), 1.0e-5);
  close(f64::from(single.booster_structure.mass()),
    double.booster_structure.mass(), 1.0e-5);
  close(f64::from(single.booster_tanks.common_dome_station),
    double.booster_tanks.common_dome_station, 1.0e-5);
  close(f64::from(single.sea_level_engine.throat_area),
    double.sea_level_engine.throat_area, 1.0e-5);
  assert_eq!(single.booster_alone().err(),
    Some(StarshipError::Structure(StructuralModesError::LostToRoundOff)));
}

/// Loadings that no vehicle can have are refused, and so are data that
/// contradict each other.
#[test]
fn impossible_vehicles_and_loadings_are_refused()
{
  let vehicle = &booster().vehicle;
  let good = Loading
  {
    tank_masses: vec![1.0e5, 1.0e3, 3.0e4], thrust: 1.0e7,
    gimballed_thrust: 1.0e7, drag: 0.0,
  };
  assert!(PitchPlane::new(vehicle, &good, None).is_ok());
  for bad in [
    Loading { tank_masses: vec![1.0e5], ..good.clone() },
    Loading { gimballed_thrust: 2.0e7, ..good.clone() },
    Loading { gimballed_thrust: f64::NAN, ..good.clone() },
    Loading { drag: 3.0e7, ..good.clone() }]
  {
    assert_eq!(PitchPlane::new(vehicle, &bad, None).unwrap_err(),
      StarshipError::InvalidLoading);
  }
  let mut air = dense_air();
  for speed in [0.0, -100.0, f64::NAN, f64::INFINITY]
  {
    air.speed = speed;
    assert_eq!(PitchPlane::new(vehicle, &good, Some(&air)).unwrap_err(),
      StarshipError::InvalidLoading);
  }
  let gains = ControlData::<f64>::booster_alone();
  for gains in [
    ControlData { natural_frequency: f64::NAN, ..gains },
    ControlData { natural_frequency: 0.0, ..gains },
    ControlData { damping_ratio: f64::NAN, ..gains },
    ControlData { low_pass_frequency: 0.0, ..gains }]
  {
    let design = ControlDesign::new(&gains, &starship().unpublished, 0.02);
    assert!(matches!(design, Err(StarshipError::Control(_))));
  }
  let build = |change: fn(&mut Starship<f64>)| {
    let mut data = starship().clone();
    change(&mut data);
    Starship::new(data.ship, data.booster, data.materials, data.unpublished)
      .and_then(|data| data.booster_alone()).err()
  };
  // Tonnes for kilograms.
  assert_eq!(build(|data| data.booster.dry_mass = 319.0),
    Some(StarshipError::PartsHeavierThanStage));
  assert_eq!(build(|data| data.booster.propellant_mass = 4.0e6),
    Some(StarshipError::PropellantDoesNotFit));
  assert!(build(|data| data.unpublished.stiffness_factor = 0.0).is_some());
  assert!(build(|data| data.unpublished.gimbal_rate_limit = -1.0).is_some());
  assert!(build(|data| data.materials.wall_thickness = f64::NAN).is_some());
}
