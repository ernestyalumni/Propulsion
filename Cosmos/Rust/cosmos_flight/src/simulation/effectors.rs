//! Engines, gimbals and surfaces during one step, under commands that are held,
//! and the propellant they use. Note, section 5.
//!
//! C++ twin: `Flight/Simulation/Effectors.h`.

use cosmos_dynamics::attitude_control::ENGINE_CAPACITY;
use cosmos_dynamics::gimbal::{thrust_direction, GimbalAngles, GimbalState};
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{zero_vector, Vector3};
use cosmos_propulsion::liquid_engine::flight_engine::{
  commanded_chamber_pressure, engine_output,
};

use super::dispersions::FlightDispersions;
use super::state::{FeedSelection, VehicleState};
use super::vehicle::{
  FlightVehicle, InstalledEngine, SURFACE_CAPACITY, TANK_CAPACITY,
};

/// An engine without throttle ends when its chamber pressure is below this
/// fraction of the design value. A choice.
pub const EXTINCTION_FRACTION: f64 = 1.0e-3;

/// What every effector is asked for during a control period.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EffectorCommand<T: RealField>
{
  /// Of the design chamber pressure; zero for off.
  pub throttle: [T; ENGINE_CAPACITY],
  /// Ignored for an engine that does not turn.
  pub gimbal: [GimbalAngles<T>; ENGINE_CAPACITY],
  /// rad.
  pub deflection: [T; SURFACE_CAPACITY],
  /// The couple of the jets, N m, body components.
  pub jet_couple: Vector3<T>,
}

impl<T: RealField> EffectorCommand<T>
{
  /// Engines off, everything straight.
  pub fn none() -> Self
  {
    Self
    {
      throttle: [T::zero(); ENGINE_CAPACITY],
      gimbal: [GimbalAngles::zero(); ENGINE_CAPACITY],
      deflection: [T::zero(); SURFACE_CAPACITY],
      jet_couple: zero_vector(),
    }
  }
}

/// The effectors at one instant, as the loads need them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EffectorNode<T>
{
  /// Pa.
  pub chamber_pressure: [T; ENGINE_CAPACITY],
  /// Unit vectors in the axes of the section that carries the engine.
  pub thrust_direction: [Vector3<T>; ENGINE_CAPACITY],
  /// rad.
  pub deflection: [T; SURFACE_CAPACITY],
}

/// The effectors and the propellant over one step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EffectorStep<T: RealField>
{
  /// At the start, the middle and the end.
  pub nodes: [EffectorNode<T>; 3],
  /// At the end.
  pub gimbal: [GimbalState<T>; ENGINE_CAPACITY],
  /// kg at the middle and at the end, equation (5.2) of the note.
  pub propellant_middle: [T; TANK_CAPACITY],
  pub propellant_end: [T; TANK_CAPACITY],
  /// kg/s at the middle.
  pub engine_flow: [T; ENGINE_CAPACITY],
  pub tank_flow: [T; TANK_CAPACITY],
  pub tank_is_dry: [bool; TANK_CAPACITY],
}

/// `P_c + (P - P_c) exp(-t / tau)`, equation (5.1) of the note, Pa.
pub fn chamber_pressure_after<T: RealField>(
  chamber_pressure: T,
  commanded: T,
  time_constant: T,
  duration: T) -> T
{
  commanded
    + (chamber_pressure - commanded) * (-duration / time_constant).exponential()
}

/// The direction of the thrust of an engine in the axes of its section.
fn direction_of<T: RealField>(
  engine: &InstalledEngine<T>,
  gimbal: &GimbalState<T>) -> Vector3<T>
{
  thrust_direction(&match &engine.actuator
  {
    Some(actuator) => actuator.angles(gimbal),
    None => engine.fixed_angles,
  })
}

/// The effectors as they stand.
pub fn effectors_now<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  state: &VehicleState<T, N>) -> EffectorNode<T>
{
  let mut node = EffectorNode
  {
    chamber_pressure: state.chamber_pressure,
    thrust_direction: [zero_vector(); ENGINE_CAPACITY],
    deflection: state.deflection,
  };
  for (i, engine) in vehicle.engines.iter().enumerate()
  {
    node.thrust_direction[i] = direction_of(engine, &state.gimbal[i]);
  }
  node
}

/// Mass flow of an engine in a dispersed flight, kg/s, at a chamber pressure
/// and an ambient pressure in Pa.
fn dispersed_flow<T: RealField>(
  engine: &InstalledEngine<T>,
  dispersions: &FlightDispersions<T>,
  chamber_pressure: T,
  ambient_pressure: T) -> T
{
  engine_output(
    &engine.engine, dispersions.thrust * chamber_pressure, ambient_pressure)
    .mass_flow / dispersions.specific_impulse
}

/// Advances engines, gimbals and surfaces by `step` seconds under a held
/// command. `ambient_pressure` in Pa matters for the flow only while a throat
/// is not choked. Tanks that would end the step below their first knot are dry
/// from its start, and their engines off.
pub fn advance_effectors<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  state: &VehicleState<T, N>,
  command: &EffectorCommand<T>,
  feed: FeedSelection,
  dispersions: &FlightDispersions<T>,
  ambient_pressure: T,
  step: T) -> EffectorStep<T>
{
  let zero = T::zero();
  let half = T::from_f64(0.5);
  let times = [zero, half * step, step];
  let mut result = EffectorStep
  {
    nodes: [effectors_now(vehicle, state); 3],
    gimbal: state.gimbal,
    propellant_middle: state.propellant,
    propellant_end: state.propellant,
    engine_flow: [zero; ENGINE_CAPACITY],
    tank_flow: [zero; TANK_CAPACITY],
    tank_is_dry: state.tank_is_dry,
  };
  for (i, engine) in vehicle.engines.iter().enumerate()
  {
    if let Some(actuator) = &engine.actuator
    {
      for node in 1..3
      {
        result.gimbal[i] =
          actuator.step(&result.gimbal[i], &command.gimbal[i], half * step);
        result.nodes[node].thrust_direction[i] =
          direction_of(engine, &result.gimbal[i]);
      }
    }
  }
  if let Some(aerodynamics) = &vehicle.aerodynamics
  {
    for (j, surface) in aerodynamics.surfaces.iter().enumerate()
    {
      for node in 1..3
      {
        result.nodes[node].deflection[j] = surface.actuator.after(
          state.deflection[j], command.deflection[j], times[node]);
      }
    }
  }

  // Each pass can find one more tank dry, which stops engines and may leave
  // enough in the others.
  let mut trial = *state;
  for _ in 0..=vehicle.tanks.len()
  {
    trial.tank_is_dry = result.tank_is_dry;
    let mut flows = [[zero; TANK_CAPACITY]; 3];
    for (i, engine) in vehicle.engines.iter().enumerate()
    {
      let runs = trial.engine_can_run(vehicle, feed, i);
      let commanded = if runs
      {
        commanded_chamber_pressure(&engine.engine, command.throttle[i])
      }
      else
      {
        zero
      };
      let start = if runs { state.chamber_pressure[i] } else { zero };
      let tanks = feed.of(engine);
      let ratio = engine.engine.mixture_ratio;
      for node in 0..3
      {
        let pressure = chamber_pressure_after(
          start, commanded, engine.engine.throttle_time_constant, times[node]);
        let flow =
          dispersed_flow(engine, dispersions, pressure, ambient_pressure);
        result.nodes[node].chamber_pressure[i] = pressure;
        let fuel = flow / (T::one() + ratio);
        flows[node][tanks.oxidizer_tank] =
          flows[node][tanks.oxidizer_tank] + (flow - fuel);
        flows[node][tanks.fuel_tank] = flows[node][tanks.fuel_tank] + fuel;
        if node == 1
        {
          result.engine_flow[i] = flow;
        }
      }
    }
    result.tank_flow = flows[1];
    let mut found_dry_tank = false;
    for (k, tank) in vehicle.tanks.iter().enumerate()
    {
      let [first, middle, last] = [flows[0][k], flows[1][k], flows[2][k]];
      result.propellant_middle[k] = state.propellant[k]
        - step / T::from_f64(24.0)
          * (T::from_f64(5.0) * first + T::from_f64(8.0) * middle - last);
      result.propellant_end[k] = state.propellant[k]
        - step / T::from_f64(6.0) * (first + T::from_f64(4.0) * middle + last);
      let is_used = first > zero || middle > zero || last > zero;
      if is_used && !(result.propellant_end[k] >= tank.least_mass())
      {
        result.tank_is_dry[k] = true;
        found_dry_tank = true;
      }
    }
    if !found_dry_tank
    {
      break;
    }
  }
  result
}

/// What happens to the engines between two control periods: failures whose time
/// has come, and the end of engines without throttle.
pub fn update_engines<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  state: &mut VehicleState<T, N>,
  dispersions: &FlightDispersions<T>)
{
  for failure in dispersions.engine_failures.iter().flatten()
  {
    if failure.time <= state.time
    {
      state.engine_is_lost[failure.engine] = true;
    }
  }
  for i in 0..vehicle.engines.len()
  {
    if state.engine_is_lost[i]
    {
      state.chamber_pressure[i] = T::zero();
    }
  }
}

/// Sets engines without throttle to zero once almost nothing burns in them.
pub fn extinguish_engines<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  state: &mut VehicleState<T, N>,
  throttle: &[T; ENGINE_CAPACITY])
{
  for (i, engine) in vehicle.engines.iter().enumerate()
  {
    let least =
      T::from_f64(EXTINCTION_FRACTION) * engine.engine.design_chamber_pressure;
    if !(throttle[i] > T::zero()) && state.chamber_pressure[i] < least
    {
      state.chamber_pressure[i] = T::zero();
    }
  }
}
