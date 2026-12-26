//! Golden vectors from the C++ twin (story 16), emitted by
//! `tools/emit_simulation_golden.cpp`. Both languages build the vehicle of
//! [`super::synthetic::complete_vehicle`] on their own; apart from that every
//! row holds all its inputs. Never regenerate a table to make a comparison
//! pass.
//!
//! # Tolerances
//!
//! A difference is taken relative to the largest component of its quantity, or
//! to a size named at the comparison where the quantity can vanish. Rounding
//! is all that may differ: the two languages find Gauss points with different
//! stopping rules, add some sums in another order, and may use another library
//! for sines and exponentials. On the machine that made the tables (macOS,
//! Apple silicon) the worst differences were 5e-15 (structure), 5e-16 (tanks),
//! 1.3e-15 (mass), 0 (effectors), 4e-14 (loads), 1.2e-12 (control), 3.5e-15
//! (steps) and 4.5e-14 (flights of 200 steps). The control table is the worst
//! because the allocation to surfaces divides by a damping of 0.03^2 = 1e-3 of
//! the effectiveness. The tolerances leave a factor of about 100.

use super::synthetic::*;
use crate::simulation::bending_moment::{bending_moments, LoadsBetweenStations};
use crate::simulation::control::{
  control, navigation_state, ControlInputs,
};
use crate::simulation::effectors::{
  advance_effectors, effectors_now, EffectorCommand,
};
use crate::simulation::loads::{
  center_of_mass, vehicle_loads, StepConditions,
};
use crate::simulation::mass_properties::{internal_flow, SloshParameters};
use crate::simulation::step::flight_step;
use crate::simulation::*;
use cosmos_atmosphere::wind::{
  DrydenParameters, DrydenState, OneMinusCosineGust, WindProfile,
};
use cosmos_dynamics::attitude_control::{
  AttitudeCommand, SecondOrderFilter, ENGINE_CAPACITY,
};
use cosmos_dynamics::flexible_body::{
  accelerations, FlexibleState, InternalFlow, ShapeIntegrals,
};
use cosmos_dynamics::gimbal::{GimbalAngles, GimbalState};
use cosmos_numerical::linear_algebra::fixed_size::{
  norm, rotation_matrix, transpose_vector_product, Vector3,
};
use cosmos_numerical::random::RandomStream;

const ENGINES: usize = 3;
const TANKS: usize = 2;
const SURFACES: usize = 2;
const STATIONS: usize = 21;

macro_rules! table
{
  ($name:literal) => {
    Table::read(
      $name,
      include_str!(concat!("../../../../golden/simulation_", $name, ".tsv")))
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

  fn flag(&mut self, computed: bool)
  {
    let expected = self.number() != 0.0;
    assert_eq!(
      computed, expected, "{} row {} {}", self.name, self.row,
      self.columns[self.next - 1]);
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

  fn integrals(&mut self, integrals: &ShapeIntegrals<f64, FULL>)
  {
    let mass = integrals.mass;
    self.compare(&[mass], 0.0);
    self.compare(&integrals.first_moment, mass);
    self.compare(&integrals.inertia.concat(), mass);
    for i in 0..FULL
    {
      self.compare(&integrals.translation_coupling[i], mass);
      self.compare(&integrals.rotation_coupling[i], mass);
    }
    self.compare(&integrals.modal_mass.concat(), 0.0);
  }

  fn state(&mut self) -> VehicleState<f64, FULL>
  {
    let time = self.number();
    let mut motion = FlexibleState::rigid(
      self.numbers(), self.numbers(), self.numbers(), self.numbers());
    motion.generalized_displacement = self.numbers();
    motion.generalized_velocity = self.numbers();
    let mut propellant = [0.0; TANK_CAPACITY];
    propellant[..TANKS].copy_from_slice(&self.numbers::<TANKS>());
    let mut state = VehicleState::new(time, motion, propellant);
    state.chamber_pressure[..ENGINES]
      .copy_from_slice(&self.numbers::<ENGINES>());
    for i in 0..ENGINES
    {
      let [pitch, yaw, pitch_rate, yaw_rate] = self.numbers();
      state.gimbal[i] = GimbalState { pitch, yaw, pitch_rate, yaw_rate };
    }
    state.deflection[..SURFACES].copy_from_slice(&self.numbers::<SURFACES>());
    state.turbulence =
      DrydenState { first: self.numbers(), second: self.numbers() };
    state.turbulence_draws = 1;
    state
  }

  fn compare_state(&mut self, state: &VehicleState<f64, FULL>)
  {
    let motion = &state.motion;
    self.compare(&[state.time], 1.0);
    self.compare(&motion.position, 0.0);
    self.compare(&motion.velocity, 0.0);
    self.compare(&motion.quaternion, 1.0);
    self.compare(&motion.angular_velocity, 0.1);
    self.compare(&motion.generalized_displacement[..4], 0.1);
    self.compare(&motion.generalized_displacement[4..], 0.01);
    self.compare(&motion.generalized_velocity[..4], 0.1);
    self.compare(&motion.generalized_velocity[4..], 0.1);
    self.compare(&state.propellant[..TANKS], 0.0);
    self.compare(&state.chamber_pressure[..ENGINES], 1.0e6);
    for gimbal in &state.gimbal[..ENGINES]
    {
      self.compare(
        &[gimbal.pitch, gimbal.yaw, gimbal.pitch_rate, gimbal.yaw_rate], 0.1);
    }
    self.compare(&state.deflection[..SURFACES], 0.1);
    self.compare(&state.turbulence.first, 1.0);
    self.compare(&state.turbulence.second, 1.0);
  }

  fn dispersions(&mut self) -> FlightDispersions<f64>
  {
    FlightDispersions
    {
      density: self.number(),
      wind: self.number(),
      thrust: self.number(),
      specific_impulse: self.number(),
      dry_mass: self.number(),
      aerodynamic_force: self.number(),
      crossflow_drag: self.number(),
      ..FlightDispersions::none()
    }
  }

  fn command(&mut self) -> EffectorCommand<f64>
  {
    let mut command = EffectorCommand::none();
    command.throttle[..ENGINES].copy_from_slice(&self.numbers::<ENGINES>());
    for i in 0..ENGINES
    {
      command.gimbal[i] =
        GimbalAngles { pitch: self.number(), yaw: self.number() };
    }
    command.deflection[..SURFACES]
      .copy_from_slice(&self.numbers::<SURFACES>());
    command.jet_couple = self.numbers();
    command
  }
}

fn windy_earth() -> FlightEnvironment<f64>
{
  FlightEnvironment
  {
    wind: Some(WindProfile::new(
      &[0.0, 1.0e4, 5.0e4], &[5.0, 40.0, 10.0], &[1.0, 1.5, 2.0]).unwrap()),
    gust: Some(AltitudeGust
    {
      gust: OneMinusCosineGust::new(9.0, 8.0e3, 300.0, 500.0).unwrap(),
      direction: 0.7,
    }),
    turbulence: Some(TurbulenceModel::Uniform(DrydenParameters::new(
      &[2.0, 2.0, 1.0], &[500.0, 400.0, 200.0]).unwrap())),
    ..earth()
  }
}

#[test]
fn the_structure_as_built()
{
  let mut table = table!("structure");
  let vehicle = complete_vehicle();
  table.integrals(&vehicle.structure_integrals);
  table.compare(&vehicle.structure_geometric_stiffness.concat(), 0.0);
  table.compare(&vehicle.engine_sections[0].slope_products.concat(), 1.0);
  for station in &vehicle.load_stations
  {
    table.compare(&[station.structure_mass], DRY_MASS / 20.0);
    table.compare(&[station.structure_rotary_inertia], DRY_MASS / 20.0);
    table.compare(&[station.structure_axial_inertia], DRY_MASS / 20.0);
  }
  for strip in &vehicle.aerodynamics.as_ref().unwrap().strips
  {
    table.compare(&strip.curvature_y, 0.01);
    table.compare(&strip.curvature_z, 0.01);
    table.compare(&[strip.compressed_length], 1.0);
  }
  table.end_row();
  table.finish(1, 5.0e-13);
}

#[test]
fn the_tanks_as_built()
{
  let mut table = table!("tanks");
  let vehicle = complete_vehicle();
  while table.row < 12
  {
    let (tank, knot) = (table.number() as usize, table.number() as usize);
    let knot = &vehicle.tanks[tank].knots[knot];
    let mass = knot.mass;
    table.compare(&[mass], 0.0);
    table.integrals(&knot.integrals);
    table.compare(&knot.geometric_stiffness.concat(), 0.0);
    table.compare(&[knot.slosh_mass], 0.0);
    table.compare(&[knot.slosh_moment], 0.0);
    table.compare(&[knot.slosh_stiffness_per_acceleration], 0.0);
    table.compare(&[knot.holding_stiffness_per_acceleration], 0.0);
    table.compare(&[knot.viscous_damping], 0.0);
    table.compare(&[knot.baffle_damping], 0.0);
    table.compare(&[knot.minimum_axial_acceleration], 0.0);
    table.flag(knot.bulkhead_near_surface);
    table.compare(&knot.load_station_mass[..STATIONS], 0.0);
    for particle in &knot.particles
    {
      table.compare(&[particle.mass], 0.0);
      table.compare(&particle.position, 1.0);
    }
    table.end_row();
  }
  table.finish(12, 1.0e-13);
}

#[test]
fn mass_properties_and_internal_flow()
{
  let mut table = table!("mass");
  let vehicle = complete_vehicle();
  while table.row < 24
  {
    let factor = table.number();
    let mut propellant = [0.0; TANK_CAPACITY];
    propellant[..TANKS].copy_from_slice(&table.numbers::<TANKS>());
    let mut engine_flow = [0.0; ENGINE_CAPACITY];
    engine_flow[..ENGINES].copy_from_slice(&table.numbers::<ENGINES>());
    let mut tank_flow = [0.0; TANK_CAPACITY];
    for (flow, engine) in engine_flow.iter().zip(&vehicle.engines)
    {
      let fuel = flow / (1.0 + engine.engine.mixture_ratio);
      tank_flow[0] += flow - fuel;
      tank_flow[1] += fuel;
    }
    let mass = mass_properties(&vehicle, factor, &propellant);
    let flow =
      internal_flow(&vehicle, &propellant, &tank_flow, &engine_flow).unwrap();
    table.integrals(&mass.integrals);
    table.compare(&mass.geometric_stiffness.concat(), 0.0);
    for slosh in mass.slosh.iter().flatten()
    {
      let SloshParameters
      {
        mass, station, stiffness_per_acceleration,
        holding_stiffness_per_acceleration, viscous_damping, baffle_damping,
        minimum_axial_acceleration, bulkhead_near_surface, ..
      } = *slosh;
      for value in [
        mass, station, stiffness_per_acceleration,
        holding_stiffness_per_acceleration, viscous_damping, baffle_damping,
        minimum_axial_acceleration]
      {
        table.compare(&[value], 0.0);
      }
      table.flag(bulkhead_near_surface);
    }
    let size: f64 = engine_flow.iter().sum();
    table.compare(&[flow.net_mass_rate], size);
    table.compare(&flow.relative_momentum, size);
    table.compare(&flow.inertia_rate.concat(), size);
    table.end_row();
  }
  table.finish(24, 1.0e-13);
}

#[test]
fn effectors_over_one_step()
{
  let mut table = table!("effectors");
  let vehicle = complete_vehicle();
  let mut dry_rows = 0;
  while table.row < 36
  {
    let state = table.state();
    let command = table.command();
    let dispersions = table.dispersions();
    let [ambient_pressure, step] = table.numbers();
    let result = advance_effectors(
      &vehicle, &state, &command, FeedSelection::Main, &dispersions,
      ambient_pressure, step);
    for node in &result.nodes
    {
      table.compare(&node.chamber_pressure[..ENGINES], 1.0e6);
      table.compare(&node.deflection[..SURFACES], 0.1);
      for direction in &node.thrust_direction[..ENGINES]
      {
        table.compare(direction, 1.0);
      }
    }
    table.compare(&result.propellant_middle[..TANKS], 0.0);
    table.compare(&result.propellant_end[..TANKS], 0.0);
    table.compare(&result.engine_flow[..ENGINES], 1.0);
    table.compare(&result.tank_flow[..TANKS], 1.0);
    table.flag(result.tank_is_dry[0]);
    table.flag(result.tank_is_dry[1]);
    dry_rows += usize::from(result.tank_is_dry.contains(&true));
    table.end_row();
  }
  assert!(dry_rows >= 3, "{dry_rows}");
  table.finish(36, 1.0e-14);
}

#[test]
fn loads_accelerations_and_bending_moments()
{
  let mut table = table!("loads");
  let vehicle = complete_vehicle();
  let environment = windy_earth();
  while table.row < 60
  {
    let state = table.state();
    let dispersions = table.dispersions();
    let jet_couple = table.numbers();
    let is_turbulent = table.number() != 0.0;
    let mass =
      mass_properties(&vehicle, dispersions.dry_mass, &state.propellant);
    let conditions = StepConditions
    {
      vehicle: &vehicle,
      environment: &environment,
      dispersions: &dispersions,
      mass: &mass,
      internal_flow: InternalFlow::zero(),
      jet_couple,
      turbulence: is_turbulent.then_some(state.turbulence),
    };
    let mut items = LoadsBetweenStations::new(&vehicle.load_stations);
    let loads = vehicle_loads(
      &conditions, &effectors_now(&vehicle, &state), &state.motion, None,
      &mut items);
    let acceleration =
      accelerations(&mass.integrals, &state.motion, &loads.total).unwrap();
    let moments = bending_moments(
      &vehicle, dispersions.dry_mass, &state.propellant, &state.motion,
      &acceleration, &loads.gravity, &items);
    let weight = mass.integrals.mass * norm(&loads.gravity);
    table.compare(&loads.total.force, weight);
    table.compare(&loads.total.torque, weight);
    table.compare(&loads.total.generalized, 0.0);
    table.compare(&loads.external_force, weight);
    table.compare(&loads.thrust, weight);
    table.compare(&loads.air_velocity, 0.0);
    table.compare(&loads.gravity, 0.0);
    table.compare(&[loads.condition.altitude], 1.0e4);
    table.compare(&[loads.condition.dynamic_pressure], 0.0);
    table.compare(&[loads.condition.mach], 0.0);
    table.compare(&[loads.condition.atmosphere.mean_free_path], 0.0);
    table.flag(loads.slosh_is_held[0]);
    table.flag(loads.slosh_is_held[1]);
    table.compare(&acceleration.linear, 1.0);
    table.compare(&acceleration.angular, 0.1);
    table.compare(&acceleration.generalized, 1.0);
    table.compare(&moments[..STATIONS], 0.0);
    table.end_row();
  }
  table.finish(60, 5.0e-12);
}

fn filtered_controller(period: f64) -> AttitudeController<f64>
{
  let mut controller = feedback(0.6);
  for axis in 0..3
  {
    controller.filters[axis][0] =
      Some(SecondOrderFilter::notch(9.0, 0.05, 0.5, period).unwrap());
    controller.filters[axis][1] =
      Some(SecondOrderFilter::low_pass(12.0, 0.7, period).unwrap());
  }
  controller
}

/// Bits 0 to 3 of `choice`: engines, surfaces, jets, compensation.
fn settings_of(choice: usize) -> EffectorSettings<f64>
{
  let mut settings = no_effectors();
  settings.uses_engines = choice & 1 != 0;
  settings.uses_surfaces = choice & 2 != 0;
  settings.uses_jets = choice & 4 != 0;
  settings.compensates_aerodynamic_torque = choice & 8 != 0;
  settings.neutral_deflection[..SURFACES].copy_from_slice(&[0.3; SURFACES]);
  settings
}

#[test]
fn commands_of_the_attitude_loop()
{
  let mut table = table!("control");
  let vehicle = complete_vehicle();
  let environment = windy_earth();
  let controller = filtered_controller(0.05);
  while table.row < 48
  {
    let mut state = table.state();
    let dispersions = table.dispersions();
    let settings = settings_of(table.number() as usize);
    let mut command = FlightCommand::coast(AttitudeCommand
    {
      quaternion: table.numbers(),
      angular_velocity: table.numbers(),
      angular_acceleration: table.numbers(),
    });
    command.throttle[..ENGINES].copy_from_slice(&table.numbers::<ENGINES>());

    let mass =
      mass_properties(&vehicle, dispersions.dry_mass, &state.propellant);
    let rotation = rotation_matrix(&state.motion.quaternion);
    let center = center_of_mass(&mass, &state.motion, &rotation);
    let condition = environment.condition_at(
      &dispersions, None, &center.position, &center.velocity);
    let mut navigation = navigation_state(
      &vehicle, &state, mass.integrals.mass, &center, &condition,
      &NavigationErrors::none());
    let air_velocity: Vector3<f64> =
      transpose_vector_product(&rotation, &condition.air_relative_velocity);
    let call = |navigation: &_, state: &mut _| {
      control(
        &ControlInputs
        {
          vehicle: &vehicle,
          controller: &controller,
          settings: &settings,
          feed: FeedSelection::Main,
          control_period: 0.05,
          mass: &mass,
          navigation,
          air_velocity,
          condition: &condition,
        },
        &command, state)
    };
    call(&navigation, &mut state);
    navigation.angular_velocity[1] += 0.01;
    let result = call(&navigation, &mut state);
    for angles in &result.gimbal[..ENGINES]
    {
      table.compare(&[angles.pitch, angles.yaw], 0.1);
    }
    table.compare(&result.deflection[..SURFACES], 0.1);
    table.compare(&result.jet_couple, 1.0e4);
    for memory in state.filter_memory.iter().flatten()
    {
      table.compare(&[memory.band_memory, memory.low_memory], 0.01);
    }
    table.end_row();
  }
  table.finish(48, 1.0e-10);
}

#[test]
fn one_step()
{
  let mut table = table!("steps");
  let vehicle = complete_vehicle();
  let environment = windy_earth();
  while table.row < 40
  {
    let mut state = table.state();
    let command = table.command();
    let mut dispersions = table.dispersions();
    let is_turbulent = table.number() != 0.0;
    dispersions.turbulence = is_turbulent.then_some(RandomStream
      { seed: 1505, trajectory: table.row as u32, channel: 7 });
    let [ambient_pressure, step] = table.numbers();
    let report = flight_step(
      &vehicle, &environment, &dispersions, &command, FeedSelection::Main,
      ambient_pressure, step, &mut state).unwrap();
    assert_eq!(table.number(), 0.0);
    table.compare(&[report.propellant_used], 1.0);
    table.flag(report.slosh_was_held);
    table.compare_state(&state);
    table.end_row();
  }
  table.finish(40, 5.0e-13);
}

#[test]
fn whole_phases()
{
  let mut table = table!("flights");
  let vehicle = complete_vehicle();
  let environment = windy_earth();
  while table.row < 4
  {
    let mut state = table.state();
    state.turbulence_draws = 0;
    let mut dispersions = table.dispersions();
    dispersions.turbulence =
      Some(RandomStream { seed: 1506, trajectory: 3, channel: 7 });
    dispersions.engine_failures[2] =
      Some(EngineFailure { engine: 1, time: state.time + 1.0 });
    dispersions.navigation_errors = NavigationErrors
    {
      position: table.numbers(),
      velocity: table.numbers(),
      attitude: table.numbers(),
      angular_velocity: table.numbers(),
    };
    let choice = table.number() as usize;
    let throttle = table.number();
    let period = 0.05;
    let settings = PhaseSettings
    {
      control_period: period,
      steps_per_period: 5,
      controller: filtered_controller(period),
      effectors: settings_of(choice),
      feed: FeedSelection::Main,
      latest_time: state.time + 2.0 - 0.5 * period,
    };
    let mut command = hold(state.motion.quaternion, 0.0);
    command.throttle[..ENGINES].copy_from_slice(&[throttle; ENGINES]);
    let mut summary = FlightSummary::new();
    let mut factor = 1.0;
    let status = fly_phase(
      &vehicle, &environment, &settings, &dispersions, &mut state,
      |_, _, factor: &mut f64| {
        let mut now = command;
        for throttle in &mut now.throttle
        {
          *throttle *= *factor;
        }
        *factor *= 0.99;
        now
      },
      |_, _, _| false, &mut factor, &mut NoRecorder, &mut summary, 1000);
    assert_eq!(status, PhaseStatus::TimeLimit);
    assert_eq!(table.number(), 1.0);
    assert_eq!(table.number(), state.control_periods as f64);
    table.compare_state(&state);
    for peak in [
      summary.dynamic_pressure, summary.mach, summary.axial_specific_force,
      summary.lateral_specific_force, summary.heat_flux,
      summary.bending_moment, summary.altitude]
    {
      table.compare(&[peak.value], 0.0);
      table.compare(&[peak.time], 1.0);
    }
    table.compare(&[summary.bending_moment_station], 1.0);
    table.compare(&summary.bending_moment_envelope[..STATIONS], 0.0);
    table.compare(&[summary.heat_load], 0.0);
    table.compare(&[summary.propellant_used], 1.0);
    table.compare(&[summary.jet_impulse], 1.0);
    table.compare(&[summary.slosh_held_time], 1.0);
    table.compare(&[summary.extrapolated_atmosphere_time], 1.0);
    table.end_row();
  }
  table.finish(4, 5.0e-12);
}
