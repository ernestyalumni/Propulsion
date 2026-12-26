//! Start, throttle and shutdown transients of a pump-fed engine.
//!
//! The engine is a network of stirred gas volumes, liquid domes, lines with
//! inertia, turbopump shafts and a cooling jacket. Mass, energy and angular
//! momentum balances give one stiff system of ordinary differential equations
//! whose steady state is the balance of [`cycle`](super::cycle).
//!
//! - [`stiff`]: the L-stable two-stage Rosenbrock method that integrates it.
//! - [`slow_modes`]: the slowest eigenvalues, and a time constant from a
//!   record.
//! - [`valve`]: opening schedules with a limited rate.
//! - [`gas`]: the content of a gas volume, its temperature and pressure.
//! - [`network`]: the equations of an engine.
//! - [`from_cycle`]: an engine model frozen from a balanced cycle.
//! - [`simulation`]: ignition, priming, limits and ledgers along a run.
//! - [`throttling`]: the slowest modes of an engine, the time constant of a
//!   small change of its valves, and how far it is from chug when throttled.
//! - [`demonstration`]: two engines with invented parts, for tests and the
//!   example `engine_transient`.
//!
//! Derivation: `documents/derivations/EngineTransients.md`. C++ twin:
//! `Cosmos/Source/Propulsion/LiquidRocketEngine/EngineDynamics/`.
//!
//! SI units, absolute pressures, enthalpies with heats of formation.

use cosmos_numerical::field::RealField;

use super::combustion_stability::CombustionStabilityError;
use super::cycle::CycleError;
use super::turbopump::TurbopumpError;

pub mod demonstration;
pub mod from_cycle;
pub mod gas;
pub mod network;
pub mod simulation;
pub mod slow_modes;
pub mod stiff;
pub mod throttling;
pub mod valve;

#[cfg(test)]
mod engine_tests;

/// Why there is no answer. Times in s.
#[derive(Clone, Debug, PartialEq)]
pub enum DynamicsError<T: RealField>
{
  /// An input is NaN, infinite or outside its physical domain.
  InvalidInput { name: &'static str, value: T },
  Cycle(CycleError<T>),
  Turbopump(TurbopumpError),
  CombustionStability(CombustionStabilityError),
  /// The matrix of a step or of an eigenvalue iteration cannot be solved.
  SingularJacobian,
  /// The gas of a volume has a composition that its table does not reach.
  GasOutsideModel { volume: usize, time: T, oxidizer_fraction: T },
  /// No step down to the smallest allowed one ends in a physical state.
  StepFailed { time: T },
  /// The model is written for full flow and for the gas generator.
  NotForThisCycle,
  /// An iteration or a record did not settle.
  NoConvergence,
}

impl<T: RealField> From<CycleError<T>> for DynamicsError<T>
{
  fn from(error: CycleError<T>) -> Self { Self::Cycle(error) }
}

impl<T: RealField> From<TurbopumpError> for DynamicsError<T>
{
  fn from(error: TurbopumpError) -> Self { Self::Turbopump(error) }
}

impl<T: RealField> From<CombustionStabilityError> for DynamicsError<T>
{
  fn from(error: CombustionStabilityError) -> Self
  {
    Self::CombustionStability(error)
  }
}

/// `value` if it is positive and finite.
fn positive<T: RealField>(name: &'static str, value: T)
  -> Result<T, DynamicsError<T>>
{
  if !(value > T::zero()) || !value.is_finite()
  {
    return Err(DynamicsError::InvalidInput { name, value });
  }
  Ok(value)
}

/// `value` if it is finite and not negative.
fn not_negative<T: RealField>(name: &'static str, value: T)
  -> Result<T, DynamicsError<T>>
{
  if !(value >= T::zero()) || !value.is_finite()
  {
    return Err(DynamicsError::InvalidInput { name, value });
  }
  Ok(value)
}

/// `value` if it lies in (0, 1].
fn fraction<T: RealField>(name: &'static str, value: T)
  -> Result<T, DynamicsError<T>>
{
  if !(value > T::zero()) || !(value <= T::one())
  {
    return Err(DynamicsError::InvalidInput { name, value });
  }
  Ok(value)
}
