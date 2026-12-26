//! Pumps, turbines and the shaft that joins them.
//!
//! Derivation: `documents/derivations/Turbopumps.md`. C++ twin:
//! `Cosmos/Source/Propulsion/LiquidRocketEngine/Turbopump/`.
//!
//! A pump has a head and a torque, and a turbine a flow and a torque, at every
//! speed including rest. Nothing is defined by dividing by speed, by flow or
//! by the enthalpy drop, so an engine start needs no special case. Efficiency
//! is an output.
//!
//! The overall pump efficiency, the blade angles, the loss coefficients, the
//! moment of inertia and the drag torque are inputs: no source gives them for
//! a general design.

use cosmos_numerical::field::RealField;

pub mod impeller;
pub mod pump;
pub mod rotor;
pub mod similarity;
pub mod suction;
pub mod turbine;
pub mod turbine_stage;

#[cfg(test)]
mod golden_tests;

/// A parameter outside its physical domain, or a shaft with no steady speed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TurbopumpError
{
  NonPositiveHead,
  /// More stages than an integer holds.
  StageCountOutOfRange,
  HubToTipRatioOutOfRange,
  NonPositiveCavitationCoefficient,
  NonPositiveBladeCount,
  BladeAngleOutOfRange,
  DiameterRatioOutOfRange,
  SlipFactorOutOfRange,
  SpecificSpeedOutOfRange,
  NonPositiveDimension,
  /// The head or torque curve has the wrong shape: see
  /// `PumpCharacteristic::new`.
  CharacteristicOutOfRange,
  /// At some flow the pump would give the liquid more than the shaft gives it.
  PumpCreatesEnergy,
  NonPositiveDesignPoint,
  EfficiencyOutOfRange,
  ReactionOutOfRange,
  VelocityCoefficientOutOfRange,
  VelocityRatioOutOfRange,
  NonPositiveMassFlow,
  /// The outlet pressure of a turbine is not below its inlet pressure.
  NoPressureRatio,
  NonPositiveGasConstant,
  HeatCapacityRatioNotAboveOne,
  NonPositiveStageCount,
  /// The stated efficiency is above what the velocity triangles allow.
  ShaftWorkFractionOutOfRange,
  /// The gas does not hold the power asked for at any pressure ratio.
  PowerBeyondTheGas,
  NonPositiveMomentOfInertia,
  NegativeDragTorque,
  NonPositiveSpeedRatio,
  /// The net torque at rest is not positive.
  DoesNotStart,
  /// The net torque stays positive up to the largest speed tried, or it is not
  /// a number.
  NoSteadySpeed,
}

/// Doublings of an upper bound before a bracket is given up. Chosen: 2^64
/// covers any first bound that has a physical meaning.
pub const MAXIMUM_DOUBLINGS: usize = 64;

/// Bisection steps. Chosen: more than the significant bits of `f64`.
pub const MAXIMUM_BISECTIONS: usize = 200;

/// The sign change of a continuous `function` that is positive at zero, by
/// doubling and bisection down to two neighboring numbers. `None` when the
/// function is still positive after `MAXIMUM_DOUBLINGS`, and when a value of it
/// is not a number, which has no sign.
///
/// A function that changes sign several times gives one of the places where it
/// turns negative, not always the first.
fn find_sign_change<T, F>(function: F, first_upper_bound: T) -> Option<T>
where
  T: RealField,
  F: Fn(T) -> T,
{
  let zero = T::zero();
  let two = T::from_f64(2.0);
  let mut lower = zero;
  let mut upper = first_upper_bound;
  let mut value = function(upper);
  let mut doublings = 0;
  while doublings < MAXIMUM_DOUBLINGS && value > zero
  {
    lower = upper;
    upper = two * upper;
    value = function(upper);
    doublings += 1;
  }
  if !(value <= zero)
  {
    return None;
  }
  for _ in 0..MAXIMUM_BISECTIONS
  {
    let middle = (lower + upper) / two;
    if middle == lower || middle == upper
    {
      break;
    }
    value = function(middle);
    if value > zero
    {
      lower = middle;
    }
    else if value <= zero
    {
      upper = middle;
    }
    else
    {
      return None;
    }
  }
  Some((lower + upper) / two)
}

fn is_positive<T: RealField>(value: T) -> bool
{
  value > T::zero() && value.is_finite()
}

#[cfg(test)]
mod tests
{
  use super::*;

  #[test]
  fn sign_change_is_found_to_the_last_place()
  {
    let root = find_sign_change(|x: f64| 2.0 - x * x, 1.0e-3).unwrap();
    assert!((root - 2.0_f64.sqrt()).abs() <= 2.0 * f64::EPSILON);
    let jump = find_sign_change(|x: f64| if x < 0.3 { 1.0 } else { -1.0 }, 1.0);
    assert!((jump.unwrap() - 0.3).abs() < 1.0e-15);
  }

  #[test]
  fn a_function_without_a_sign_change_has_no_root()
  {
    assert_eq!(find_sign_change(|_: f64| 1.0, 1.0), None);
  }

  /// Counted as "not positive", a value that is not a number would be
  /// bracketed like a root.
  #[test]
  fn what_is_not_a_number_has_no_sign_change()
  {
    assert_eq!(find_sign_change(|_: f64| f64::NAN, 1.0), None);
    let hole = |x: f64| if x > 2.9 && x < 3.1 { f64::NAN } else { 5.0 - x };
    assert_eq!(find_sign_change(hole, 6.0), None);
    let beyond = |x: f64| if x > 2.0 { f64::NAN } else { 1.0 };
    assert_eq!(find_sign_change(beyond, 1.0), None);
  }
}
