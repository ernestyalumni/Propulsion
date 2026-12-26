//! One integration step. Note, section 7.
//!
//! C++ twin: `Flight/Simulation/FlightStep.h`.

use core::cell::Cell;

use cosmos_atmosphere::wind::turbulence_normals;
use cosmos_dynamics::flexible_body::{accelerations, runge_kutta_4_step};
use cosmos_numerical::field::RealField;

use super::dispersions::FlightDispersions;
use super::effectors::{advance_effectors, EffectorCommand};
use super::environment::FlightEnvironment;
use super::loads::{vehicle_loads, NoLoadItems, StepConditions};
use super::mass_properties::{internal_flow, mass_properties};
use super::state::{FeedSelection, VehicleState};
use super::vehicle::{FlightVehicle, TANK_CAPACITY};

/// Why a step has no result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepFailure
{
  /// The equations of motion have no solution for the acceleration.
  SingularMassMatrix,
  /// A load or the new state is not a finite number.
  StateNotFinite,
}

/// What a step reports besides the new state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepReport<T>
{
  /// kg that left the tanks.
  pub propellant_used: T,
  /// Some slosh mass was held because the model did not describe its liquid.
  pub slosh_was_held: bool,
}

/// What the first stage tells the other three.
#[derive(Clone, Copy)]
struct FirstStage<T>
{
  slosh_is_held: [bool; TANK_CAPACITY],
  airspeed: T,
  altitude: T,
}

/// Advances `state` by `duration` seconds under a held command: section 7 of
/// the note. `ambient_pressure` in Pa is that of
/// [`super::effectors::advance_effectors`]. The state stays as it was if the
/// step fails.
pub fn flight_step<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  environment: &FlightEnvironment<T>,
  dispersions: &FlightDispersions<T>,
  command: &EffectorCommand<T>,
  feed: FeedSelection,
  ambient_pressure: T,
  duration: T,
  state: &mut VehicleState<T, N>) -> Result<StepReport<T>, StepFailure>
{
  let zero = T::zero();
  let quarter = T::from_f64(0.25);
  let effectors = advance_effectors(
    vehicle, state, command, feed, dispersions, ambient_pressure, duration);
  let mass = mass_properties(
    vehicle, dispersions.dry_mass, &effectors.propellant_middle);
  let turbulence = dispersions.turbulence.as_ref()
    .filter(|_| environment.turbulence.is_some());
  let conditions = StepConditions
  {
    vehicle,
    environment,
    dispersions,
    mass: &mass,
    internal_flow: internal_flow(
      vehicle, &effectors.propellant_middle, &effectors.tank_flow,
      &effectors.engine_flow).map_err(|_| StepFailure::StateNotFinite)?,
    jet_couple: command.jet_couple,
    turbulence: turbulence.map(|_| state.turbulence),
  };

  let first_stage = Cell::new(None::<FirstStage<T>>);
  let is_singular = Cell::new(false);
  let acceleration_at = |time: T, motion: &_| {
    // The stages are at 0, one half and one times the duration.
    let node = if !(time > quarter * duration) { 0 }
      else if !(time > (T::one() - quarter) * duration) { 1 }
      else { 2 };
    let first = first_stage.get();
    let loads = vehicle_loads(
      &conditions, &effectors.nodes[node], motion,
      first.as_ref().map(|first| &first.slosh_is_held), &mut NoLoadItems);
    if first.is_none()
    {
      first_stage.set(Some(FirstStage
      {
        slosh_is_held: loads.slosh_is_held,
        airspeed: loads.condition.airspeed,
        altitude: loads.condition.altitude,
      }));
    }
    let result = accelerations(&mass.integrals, motion, &loads.total);
    if result.is_none()
    {
      let total = &loads.total;
      is_singular.set(total.force.iter().chain(&total.torque)
        .chain(&total.generalized).all(|x| x.is_finite()));
    }
    result
  };
  let Some(motion) =
    runge_kutta_4_step(&acceleration_at, zero, &state.motion, duration)
  else
  {
    return Err(if is_singular.get() { StepFailure::SingularMassMatrix }
      else { StepFailure::StateNotFinite });
  };
  let first = first_stage.get().ok_or(StepFailure::StateNotFinite)?;

  let mut propellant_used = zero;
  for k in 0..vehicle.tanks.len()
  {
    propellant_used = propellant_used
      + (state.propellant[k] - effectors.propellant_end[k]);
  }
  state.motion = motion;
  state.propellant = effectors.propellant_end;
  state.tank_is_dry = effectors.tank_is_dry;
  state.chamber_pressure = effectors.nodes[2].chamber_pressure;
  state.gimbal = effectors.gimbal;
  state.deflection = effectors.nodes[2].deflection;
  if let (Some(stream), Some(parameters)) =
    (turbulence, environment.turbulence_parameters(first.altitude))
  {
    state.turbulence = state.turbulence.advanced(
      first.airspeed * duration, &parameters.scale_lengths,
      &turbulence_normals(stream, state.turbulence_draws));
    state.turbulence_draws += 1;
  }
  state.time = state.time + duration;
  Ok(StepReport
  {
    propellant_used,
    slosh_was_held: first.slosh_is_held.iter().any(|&held| held),
  })
}
