//! Golden vectors from the C++ twin (story 16), emitted by
//! `tools/emit_starship_golden.cpp`. Both languages hold the data themselves:
//! the table `data` compares them number by number. A row of the other tables
//! begins with the factors that change some data. Never regenerate a table to
//! make a comparison pass.
//!
//! # Tolerances
//!
//! A difference is taken relative to the largest component of its quantity, or
//! to a size named at the comparison where the quantity can vanish.
//!
//! Without the beam only rounding differs: 2e-16 was the worst seen, and the
//! tolerances are a few units in the last place times the number of terms.
//!
//! The beam multiplies rounding. An entry of its stiffness is wrong by
//! epsilon EI / d^3 for a shortest element of d, against EI / l^3 of the whole
//! (golden test of `structural_modes`). Here (l / d)^3 epsilon is 1.2e-8 for
//! the stack, 1e-9 for the ship and 6e-11 for the booster. Changing the wall
//! thickness in its last digit moves the first frequency of the stack by as
//! much as 1.3e-8 and the slope at the engines by 2.6e-8. The tolerances are
//! about 30 times these. Worst seen: 5.7e-9 (beams), 8.2e-9 (stack), 1.5e-10
//! (stages alone) and 6e-8 (loops, where a resonance multiplies the error of
//! its frequency by up to 1 / (2 zeta) = 100).

use cosmos_aerodynamics::environment::AerodynamicEnvironment;
use cosmos_atmosphere::earth::us_standard_atmosphere_1976;
use cosmos_dynamics::flexible_body::{BeamSection, ShapeIntegrals};
use cosmos_dynamics::structural_modes::BendingModes;
use cosmos_propulsion::liquid_engine::flight_engine::engine_output;

use super::aerodynamic_shape::*;
use super::annular_slosh::AnnularSlosh;
use super::data::*;
use super::linear_stability::*;
use super::mass_model::dome_area;
use super::outline::TangentOgive;
use super::raptor::{raptor_flight_engine, RaptorClosure};
use super::structure::beam_model;
use super::vehicle::{Configuration, ShapedVehicle, Starship};
use crate::simulation::{AerodynamicParts, VehicleShapes};

macro_rules! table
{
  ($name:literal) => {
    Table::read(
      $name,
      include_str!(concat!("../../../golden/starship_", $name, ".tsv")))
  };
}

/// The rows of a table, read from left to right, and the largest difference
/// found so far in units of the size of the compared quantity.
struct Table
{
  name: &'static str,
  columns: Vec<&'static str>,
  rows: Vec<Vec<f64>>,
  row: usize,
  next: usize,
  worst: f64,
  worst_column: String,
}

impl Table
{
  fn read(name: &'static str, text: &'static str) -> Self
  {
    let mut lines = text.lines().skip(1);
    let columns = lines.next().unwrap().split('\t').collect();
    let rows = lines
      .map(|line| line.split('\t').map(|x| x.parse().unwrap()).collect())
      .collect();
    Self
    {
      name, columns, rows, row: 0, next: 0, worst: 0.0,
      worst_column: String::new(),
    }
  }

  fn number(&mut self) -> f64
  {
    self.next += 1;
    self.rows[self.row][self.next - 1]
  }

  fn numbers<const K: usize>(&mut self) -> [f64; K]
  {
    core::array::from_fn(|_| self.number())
  }

  /// Every column must have been used.
  fn end_row(&mut self)
  {
    assert_eq!(self.next, self.rows[self.row].len(), "{}", self.name);
    self.next = 0;
    self.row += 1;
  }

  /// Compares with the next cells as one quantity whose size is the largest of
  /// them, but at least `size`.
  fn compare(&mut self, computed: &[f64], size: f64)
  {
    let start = self.next;
    self.next += computed.len();
    let expected = &self.rows[self.row][start..self.next];
    let size = expected.iter().fold(size, |m, x| m.max(x.abs()));
    for (i, (a, b)) in computed.iter().zip(expected).enumerate()
    {
      let difference = if a == b { 0.0 } else { (a - b).abs() / size };
      assert!(difference.is_finite(), "{} {}", self.name, self.columns[start]);
      if difference > self.worst
      {
        self.worst = difference;
        self.worst_column =
          format!("row {} {}", self.row, self.columns[start + i]);
      }
    }
  }

  /// Each number by itself.
  fn each(&mut self, computed: &[f64])
  {
    for &number in computed
    {
      self.compare(&[number], 0.0);
    }
  }

  fn finish(&self, rows: usize, tolerance: f64)
  {
    println!(
      "{}: {} rows, worst {:e} in {}", self.name, self.row, self.worst,
      self.worst_column);
    assert_eq!((self.row, self.rows.len()), (rows, rows), "{}", self.name);
    assert!(
      self.worst <= tolerance, "{}: {:e} in {}", self.name, self.worst,
      self.worst_column);
  }

  /// `length` is a size of the vehicle, m, against which moments of mass and
  /// inertia are small.
  fn integrals<const N: usize>(
    &mut self,
    integrals: &ShapeIntegrals<f64, N>,
    length: f64)
  {
    let mass = integrals.mass;
    self.compare(&[mass], 0.0);
    self.compare(&integrals.first_moment, mass * length);
    let flat = |m: &[[f64; 3]]| m.concat();
    self.compare(&flat(&integrals.inertia), 0.0);
    self.compare(&flat(&integrals.translation_coupling), 0.0);
    self.compare(&flat(&integrals.rotation_coupling), 0.0);
    self.compare(&integrals.modal_mass.concat(), 0.0);
  }

  /// Translations and slopes have one size each: the largest of any coordinate.
  fn section<const N: usize>(&mut self, section: &BeamSection<f64, N>)
  {
    self.compare(&[section.station], 1.0);
    self.compare(&[
      &section.axial[..], &section.lateral_y, &section.lateral_z].concat(),
      0.0);
    self.compare(&[&section.slope_y[..], &section.slope_z].concat(), 0.0);
  }
}

fn varied(f: &[f64; 11]) -> Starship<f64>
{
  let mut ship = ShipData::version_3();
  let mut booster = BoosterData::version_3();
  let mut materials = MaterialData::published();
  let mut unpublished = UnpublishedData::estimates();
  ship.dome_depth *= f[0];
  booster.common_dome_depth *= f[0];
  ship.header_propellant_mass *= f[1];
  ship.ullage_fraction *= f[2];
  ship.dry_mass *= f[3];
  booster.dry_mass *= f[3];
  ship.nose_length *= f[4];
  booster.transfer_tube_radius *= f[5];
  materials.wall_thickness *= f[6];
  materials.oxygen_density *= f[7];
  materials.methane_density *= f[8];
  unpublished.stiffness_factor *= f[9];
  ship.forward_flaps.plane_azimuth *= f[10];
  Starship::new(ship, booster, materials, unpublished).unwrap()
}

fn places<const K: usize>(places: &[EnginePlace<f64>; K]) -> Vec<f64>
{
  places.iter().flat_map(|place| [
    place.exit_height, place.radius, place.azimuth,
    f64::from(u8::from(place.gimballed))]).collect()
}

/// Every number of the data, in the order of the declarations.
fn all_data() -> Vec<f64>
{
  let mut all = Vec::new();
  for d in [RaptorData::<f64>::sea_level(), RaptorData::vacuum()]
  {
    all.extend([
      d.vacuum_thrust, d.vacuum_specific_impulse, d.exit_diameter,
      d.chamber_pressure, d.mixture_ratio, d.ideal_characteristic_velocity,
      d.characteristic_velocity_efficiency, d.ideal_vacuum_thrust_coefficient,
      d.minimum_throttle, d.installed_mass, d.mount_height,
      d.center_of_mass_height]);
  }
  let ship = ShipData::<f64>::version_3();
  all.extend([
    ship.radius, ship.length, ship.nose_length, ship.gimbal_plane_height,
    ship.forward_dome_height, ship.payload_bay_height, ship.dome_depth,
    ship.propellant_mass, ship.header_propellant_mass,
    ship.oxygen_header_volume, ship.methane_header_volume,
    ship.residual_masses[0], ship.residual_masses[1], ship.ullage_fraction,
    ship.dry_mass, ship.payload_mass, ship.heat_shield_mass,
    ship.heat_shield_half_angle]);
  all.extend(places(&ship.sea_level_engines));
  all.extend(places(&ship.vacuum_engines));
  for flap in [&ship.forward_flaps, &ship.aft_flaps]
  {
    all.extend([
      flap.area, flap.reach, flap.hinge_aft[0], flap.hinge_aft[1],
      flap.hinge_forward[0], flap.hinge_forward[1], flap.hinge_azimuth,
      flap.plane_azimuth, flap.centroid[0], flap.centroid[1],
      flap.largest_deflection, flap.mass]);
  }
  let booster = BoosterData::<f64>::version_3();
  all.extend([
    booster.radius, booster.skirt_height, booster.thrust_plate_height,
    booster.gimbal_plane_height, booster.wall_top_height,
    booster.truss_top_height, booster.common_dome_depth,
    booster.forward_dome_depth, booster.transfer_tube_radius,
    booster.propellant_mass, booster.residual_masses[0],
    booster.residual_masses[1], booster.return_propellant_mass,
    booster.dry_mass, booster.truss_mass]);
  all.extend(places(&booster.engines));
  for fin in &booster.grid_fins
  {
    all.extend([
      fin.area, fin.height, fin.radius, fin.azimuth, fin.largest_deflection,
      fin.mass]);
  }
  let m = MaterialData::<f64>::published();
  all.extend([
    m.wall_thickness, m.steel_density, m.cold_youngs_modulus,
    m.warm_youngs_modulus, m.poisson_ratio, m.oxygen_density,
    m.methane_density, m.oxygen_bulk_modulus, m.methane_bulk_modulus,
    m.oxygen_kinematic_viscosity, m.methane_kinematic_viscosity,
    m.oxygen_surface_tension, m.methane_surface_tension]);
  let u = UnpublishedData::<f64>::estimates();
  all.extend([
    u.stiffness_factor, u.structural_damping_ratio, u.ship_sensor_height,
    u.booster_sensor_height, u.slosh_damping_ratio, u.throttle_time_constant,
    u.gimbal_natural_frequency, u.gimbal_damping_ratio, u.gimbal_angle_limit,
    u.gimbal_rate_limit, u.surface_time_constant, u.surface_rate_limit,
    u.maximum_wall_temperature]);
  for c in [
    ControlData::<f64>::stack_at_lift_off(),
    ControlData::stack_at_greatest_dynamic_pressure(),
    ControlData::stack_at_burnout(), ControlData::booster_alone(),
    ControlData::ship_in_ascent(), ControlData::ship_at_landing()]
  {
    all.extend([
      c.natural_frequency, c.damping_ratio, c.low_pass_frequency,
      c.low_pass_damping]);
  }
  all
}

/// The two languages copy 305 numbers each: a slip in one is found here.
#[test]
fn data()
{
  let mut table = table!("data");
  let all = all_data();
  for (i, &value) in all.iter().enumerate()
  {
    assert_eq!(table.number(), i as f64);
    table.compare(&[value], 0.0);
    table.end_row();
  }
  table.finish(305, 4.0e-16);
}

#[test]
fn engines()
{
  let mut table = table!("engines");
  for _ in 0..8
  {
    let mut data = if table.number() == 0.0
    {
      RaptorData::sea_level()
    }
    else
    {
      RaptorData::vacuum()
    };
    let f: [f64; 5] = table.numbers();
    data.vacuum_thrust *= f[0];
    data.vacuum_specific_impulse *= f[1];
    data.exit_diameter *= f[2];
    data.chamber_pressure *= f[3];
    data.ideal_characteristic_velocity *= f[4];
    let closure = RaptorClosure::new(&data).unwrap();
    let engine = raptor_flight_engine(&data, 0.25).unwrap();
    let output = engine_output(&engine, 0.8 * data.chamber_pressure, 5.0e4);
    table.each(&[
      closure.mass_flow, closure.characteristic_velocity, closure.throat_area,
      closure.exit_area, closure.thrust_coefficient_efficiency,
      closure.heat_capacity_ratio, engine.exit_mach_number,
      engine.separation_onset_pressure_ratio, output.thrust,
      output.mass_flow]);
    table.end_row();
  }
  table.finish(8, 1.0e-14);
}

#[test]
fn outline()
{
  let mut table = table!("outline");
  for _ in 0..32
  {
    let [base, length, distance, sphere]: [f64; 4] = table.numbers();
    let nose = TangentOgive::new(base, length).unwrap();
    table.compare(&[nose.arc_radius()], 0.0);
    // Near the tip the radius is the difference of two radii of the arc.
    table.compare(&[nose.radius(distance)], nose.arc_radius());
    table.compare(&[nose.lateral_area()], 0.0);
    table.compare(
      &[nose.distance_of_inscribed_sphere(sphere).unwrap()],
      nose.arc_radius());
    table.compare(&[dome_area(base, sphere)], 0.0);
    table.end_row();
  }
  table.finish(32, 1.0e-14);
}

#[test]
fn slosh()
{
  let mut table = table!("slosh");
  for _ in 0..20
  {
    let [inner, outer, depth]: [f64; 3] = table.numbers();
    let ring = AnnularSlosh::new(inner, outer).unwrap();
    table.each(&[
      ring.wave_number, ring.deep_volume,
      ring.frequency_squared_per_acceleration(depth), ring.volume(depth)]);
    table.compare(&[ring.height(depth)], depth);
    table.end_row();
  }
  table.finish(20, 1.0e-13);
}

/// A shape that is no mode, for the integrals of the structures.
fn bent(station: f64) -> Option<BeamSection<f64, 1>>
{
  let mut section = BeamSection::undeformed(station);
  section.axial[0] = 0.3;
  section.lateral_y[0] = 1.0e-4 * station * station;
  section.lateral_z[0] = 0.02 * station - 0.4;
  section.slope_y[0] = 2.0e-4 * station;
  section.slope_z[0] = 0.02;
  Some(section)
}

#[test]
fn stages()
{
  let mut table = table!("stages");
  for _ in 0..3
  {
    let data = varied(&table.numbers());
    let (ship, booster) = (&data.ship_tanks, &data.booster_tanks);
    table.compare(&[ship.aft_dome_station, ship.common_dome_station], 0.0);
    for tank in [&ship.oxygen, &ship.methane, &booster.methane]
    {
      table.compare(&[tank.bottom_station], 1.0);
      table.each(&[
        tank.geometry.lower_dome_height, tank.geometry.barrel_length,
        tank.geometry.upper_dome_height, tank.propellant_mass]);
    }
    for tank in [&ship.oxygen_header, &ship.methane_header]
    {
      table.each(&[tank.station, tank.radius, tank.propellant_mass]);
    }
    table.each(&[
      booster.bottom_station, booster.common_dome_station,
      booster.oxygen_height, booster.oxygen_mass, booster.tube_length,
      booster.tube_mass, booster.ullage_fraction]);
    for (structure, length) in
      [(&data.ship_structure, 52.0), (&data.booster_structure, 72.0)]
    {
      let particles = structure.particles(bent).unwrap();
      table.integrals(&ShapeIntegrals::from_particles(&particles), length);
    }
    table.end_row();
  }
  table.finish(3, 1.0e-14);
}

const CONFIGURATIONS: [Configuration; 4] = [
  Configuration::FullStack, Configuration::Booster,
  Configuration::Ship { with_payload: false },
  Configuration::Ship { with_payload: true }];

#[test]
fn beams()
{
  let mut table = table!("beams");
  for _ in 0..24
  {
    let data = varied(&table.numbers());
    let (k, share) = (table.number() as usize, table.number());
    let mut propellant = data.full_propellant();
    propellant.booster_oxygen *= share;
    propellant.booster_methane *= share;
    if k != 0
    {
      propellant.ship_oxygen *= share;
      propellant.ship_methane *= share;
    }
    let beam = data.beam(CONFIGURATIONS[k], &propellant).unwrap();
    let modes = BendingModes::new(&beam, &beam_model(), 3).unwrap();
    table.each(&[beam.total_mass(), beam.aft_station(), beam.fore_station()]);
    table.each(modes.angular_frequencies());
    table.end_row();
  }
  table.finish(24, 4.0e-7);
}

fn compare_vehicle<const N: usize>(
  table: &mut Table,
  shaped: &ShapedVehicle<f64, N>,
  length: f64)
{
  let vehicle = &shaped.vehicle;
  table.integrals(&vehicle.structure_integrals, length);
  table.compare(&vehicle.structure_geometric_stiffness.concat(), 0.0);
  table.compare(&vehicle.structural_model.stiffness.concat(), 0.0);
  table.compare(&vehicle.structural_model.damping.concat(), 0.0);
  table.section(&vehicle.sensor_section);
  table.section(&vehicle.engine_sections[0].section);
  table.compare(&vehicle.engine_sections[0].slope_products.concat(), 0.0);
  for tank in &vehicle.tanks
  {
    for i in [0, 7, tank.knots.len() - 1]
    {
      let knot = &tank.knots[i];
      table.integrals(&knot.integrals, length);
      table.compare(&knot.geometric_stiffness.concat(), 0.0);
      table.each(&[
        knot.slosh_mass, knot.slosh_stiffness_per_acceleration,
        knot.holding_stiffness_per_acceleration, knot.viscous_damping,
        knot.baffle_damping]);
    }
  }
}

#[test]
fn stack()
{
  let mut table = table!("stack");
  for _ in 0..2
  {
    let data = varied(&table.numbers());
    compare_vehicle(&mut table, &data.full_stack().unwrap(), 124.0);
    table.end_row();
  }
  table.finish(2, 8.0e-7);
}

#[test]
fn booster()
{
  let mut table = table!("booster");
  for _ in 0..2
  {
    let data = varied(&table.numbers());
    compare_vehicle(&mut table, &data.booster_alone().unwrap(), 72.0);
    table.end_row();
  }
  table.finish(2, 1.0e-8);
}

#[test]
fn ship()
{
  let mut table = table!("ship");
  for _ in 0..4
  {
    let data = varied(&table.numbers());
    let with_payload = table.number() != 0.0;
    compare_vehicle(&mut table, &data.ship_alone(with_payload).unwrap(), 52.0);
    table.end_row();
  }
  table.finish(4, 8.0e-8);
}

fn air_at(altitude: f64) -> AerodynamicEnvironment<f64>
{
  AerodynamicEnvironment::new(
    us_standard_atmosphere_1976().state_at_altitude(altitude), 900.0).unwrap()
}

#[test]
fn aerodynamics()
{
  let mut table = table!("aerodynamics");
  let deflections = [0.1, -0.2, 0.3, 0.5, 0.7, 1.1, 0.9];
  let mut last: Option<([f64; 11], [AerodynamicParts<f64>; 3])> = None;
  for _ in 0..30
  {
    let factors: [f64; 11] = table.numbers();
    if last.as_ref().is_none_or(|(of, _)| *of != factors)
    {
      let data = varied(&factors);
      let unpublished = &data.unpublished;
      last = Some((factors, [
        stack_aerodynamics(&data.booster, &data.ship, unpublished).unwrap(),
        booster_aerodynamics(&data.booster, unpublished).unwrap(),
        ship_aerodynamics(&data.ship, unpublished).unwrap()]));
    }
    let shapes = &last.as_ref().unwrap().1;
    let k = table.number() as usize;
    let environment = air_at(table.number());
    let velocity: [f64; 3] = table.numbers();
    let speed = table.number();
    let load = rigid_load(&shapes[k], &velocity, &deflections, &environment);
    table.compare(&load.force, 0.0);
    // Stage moments are differences of forces over the length.
    let force = load.force.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    table.compare(&load.moment, force * 50.0);
    table.compare(&[shapes[k].strips.len() as f64], 0.0);
    let trims = if k == 2
    {
      stable_trim_angles(
        |angle| pitching_moment(
          &shapes[2], &[22.5, 0.0, 0.1], angle, speed, &deflections[3..],
          &environment),
        0.0, core::f64::consts::PI)
    }
    else
    {
      Vec::new()
    };
    table.compare(&[trims.len() as f64], 0.0);
    table.compare(&[trims.first().copied().unwrap_or(0.0)], 1.0);
    table.end_row();
  }
  table.finish(30, 1.0e-13);
}

fn compare_loop<const N: usize>(
  table: &mut Table,
  data: &Starship<f64>,
  shaped: &ShapedVehicle<f64, N>)
{
  let vehicle = &shaped.vehicle;
  let [fullness, thrust, speed, altitude]: [f64; 4] = table.numbers();
  let [natural_frequency, damping_ratio, low_pass_frequency, low_pass_damping]:
    [f64; 4] = table.numbers();
  let gains = ControlData
  {
    natural_frequency, damping_ratio, low_pass_frequency, low_pass_damping,
  };
  let loading = Loading
  {
    tank_masses: vehicle.tanks.iter().map(|tank| {
      let (dry, full) = (tank.least_mass(), tank.greatest_mass());
      dry + fullness * (full - dry)
    }).collect(),
    thrust,
    gimballed_thrust: 0.4 * thrust,
    drag: 0.05 * thrust,
  };
  let air = (speed > 0.0)
    .then(|| AirStream { speed, environment: air_at(altitude) });
  let pitch = PitchLoop
  {
    plane: PitchPlane::new(vehicle, &loading, air.as_ref()).unwrap(),
    control: ControlDesign::new(&gains, &data.unpublished, 0.02).unwrap(),
  };
  let plane = &pitch.plane;
  let (side_force, pressure_center) = plane.normal_force_slope();
  table.each(&[
    plane.axial_acceleration(), plane.center_of_mass(), plane.inertia(),
    side_force, if air.is_some() { pressure_center } else { 0.0 }]);
  table.compare(&[plane.aerodynamic_instability()], 0.1);
  let free = plane.free_angular_frequencies().unwrap();
  table.each(&[
    plane.control_effectiveness(), free[2], free[3],
    highest_angular_frequency(vehicle, &loading.tank_masses).unwrap()]);
  for w in [0.1, 1.0, 2.2, 5.0, 20.0]
  {
    let gain = pitch.loop_gain(w);
    table.compare(&[gain.real, gain.imaginary], 0.0);
  }
  let margins = pitch.margins();
  let (up, down) = margins.gain_margins();
  table.compare(&[margins.phase_margin().unwrap()], 1.0);
  table.each(&[
    up.unwrap_or(0.0), down.unwrap_or(0.0), margins.unstable_poles as f64]);
  table.end_row();
}

#[test]
fn stability()
{
  let mut table = table!("stability");
  let data = Starship::version_3().unwrap();
  let stack = data.full_stack().unwrap();
  let booster = data.booster_alone().unwrap();
  let ships = [false, true].map(|payload| data.ship_alone(payload).unwrap());
  // Engines 20 m ahead of O, where the axis has shortened when it bends.
  let mut displaced = data.full_stack().unwrap();
  for engines in &mut displaced.vehicle.engine_sections
  {
    engines.section = displaced.shapes.section(20.0).unwrap();
    engines.slope_products = displaced.shapes.slope_products(20.0).unwrap();
  }
  for _ in 0..7
  {
    match table.number() as usize
    {
      0 => compare_loop(&mut table, &data, &stack),
      1 => compare_loop(&mut table, &data, &booster),
      4 => compare_loop(&mut table, &data, &displaced),
      k => compare_loop(&mut table, &data, &ships[k - 2]),
    }
  }
  table.finish(7, 4.0e-6);
}
