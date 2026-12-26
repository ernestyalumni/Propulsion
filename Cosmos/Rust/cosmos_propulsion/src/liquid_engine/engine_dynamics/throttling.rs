//! How fast an engine follows its valves, and how deep they can throttle it.
//!
//! Derivation: `documents/derivations/EngineTransients.md` sections 11 and 12.
//! C++ twin: `EngineDynamics/Throttling.h`.

use cosmos_numerical::field::RealField;

use super::network::EngineModel;
use super::simulation::{Controls, Simulation};
use super::slow_modes::{
  central_jacobian, lag_time_constant, slowest_modes, Mode};
use super::valve::ValveSchedule;
use super::DynamicsError;

/// The two slowest modes of a small deviation from the state of `simulation`,
/// which has to be steady. The directions are in units of
/// [`EngineModel::scales`].
pub fn engine_modes<T: RealField>(simulation: &Simulation<T>)
  -> Result<[Mode<T>; 2], DynamicsError<T>>
{
  let model = simulation.model();
  let rate = |state: &[T]| model
    .rates(simulation.flags(), simulation.openings(), state)
    .unwrap_or_else(|_| vec![T::from_f64(f64::NAN); model.state_count()]);
  slowest_modes(&central_jacobian(&rate, simulation.state(), &model.scales()))
}

/// `J omega^2 / P` of each shaft, s: the natural unit of its answer. `P` is
/// the power of its pumps at the design point.
pub fn shaft_times<T: RealField>(model: &EngineModel<T>) -> Vec<T>
{
  model.shafts.iter().enumerate().map(|(k, shaft)|
  {
    let torque = model.pumps.iter().filter(|unit| unit.shaft == k)
      .fold(T::zero(), |sum, unit|
        sum + unit.pump.design_torque(unit.density));
    shaft.rotor.moment_of_inertia() * shaft.design_speed / torque
  }).collect()
}

/// What an engine settles at after a step of its valves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThrottlePoint<T>
{
  /// Over the design value.
  pub chamber_pressure_ratio: T,
  /// Oxidizer over fuel in the pumps.
  pub mixture_ratio: T,
  /// Of the chamber pressure, s: `FlightEngine::throttle_time_constant`.
  pub time_constant: T,
  /// The least pressure drop of a liquid injector of a burning volume over the
  /// pressure behind it.
  pub least_stiffness: T,
  /// See [`Simulation::chug_margin`]. Negative: a burner chugs.
  pub chug_margin: T,
}

/// Moves the valves of the lines from open to `positions` within one step of
/// the design point and follows the engine for `duration`, s, in steps of
/// `step`, s. The caller sees to it that the engine has settled by then:
/// twice the duration must give the same time constant. `combustion_lag` in s.
/// `NoConvergence` if a burner goes out.
pub fn throttle_step<T: RealField>(
  model: &EngineModel<T>, positions: &[T], duration: T, step: T,
  combustion_lag: T) -> Result<ThrottlePoint<T>, DynamicsError<T>>
{
  let mut controls = Controls::steady(model)?;
  let infinite = T::one() / T::zero();
  controls.line_valves = positions.iter()
    .map(|&position| ValveSchedule::new(
      vec![T::zero(), T::machine_epsilon() * step],
      vec![T::one(), position], infinite))
    .collect::<Result<Vec<_>, _>>()?;
  let mut simulation = Simulation::at_design(model.clone(), controls)?;
  let mut times = vec![simulation.time()];
  let mut pressures = vec![simulation.chamber_pressure_ratio()];
  simulation.run(duration, step, |now|
  {
    times.push(now.time());
    pressures.push(now.chamber_pressure_ratio());
    Ok(())
  })?;
  let least_stiffness = simulation.injector_stiffness()?.into_iter().flatten()
    .fold(infinite, |least, stiffness| least.minimum(stiffness));
  let chug_margin = simulation.chug_margin(combustion_lag)?;
  let went_out = simulation.watch().flameouts.iter().any(|&count| count > 0);
  match chug_margin
  {
    Some(chug_margin) if !went_out => Ok(ThrottlePoint {
      chamber_pressure_ratio: simulation.chamber_pressure_ratio(),
      mixture_ratio: simulation.mixture_ratio(),
      time_constant: lag_time_constant(&times, &pressures)?,
      least_stiffness,
      chug_margin,
    }),
    _ => Err(DynamicsError::NoConvergence),
  }
}
