//! Steering from the pad to orbit, and turns from one attitude to another.
//!
//! ```text
//!   launch_azimuths     site, inclination  ->  azimuth and plane of the orbit
//!   atmospheric_ascent  vertical rise, pitch-over, gravity turn or pitch table
//!   limited_throttle    dynamic pressure and axial acceleration
//!   orbit_insertion     linear tangent law by prediction and correction
//!   EigenaxisSlew       one attitude to another about one axis
//! ```
//!
//! A law says where the thrust axis `+x` of the body should point; the attitude
//! controller of `cosmos_dynamics::attitude_control` turns the body. Every law
//! is a pure function of what the vehicle knows and of a small memory that goes
//! in and comes out. The laws do not fail; the constructors of their settings
//! check the input. Navigation has to be finite, and the caller checks it: with
//! a number that is not, a command can be finite and wrong.
//!
//! The return of a booster to its launch site is not part of this library.
//!
//! Derivation note: `documents/derivations/AscentGuidance.md`; the equation
//! numbers in this module are its own. C++ twin:
//! `Cosmos/Source/Flight/Guidance/Ascent/`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{norm, scale, Vector3};

mod atmospheric_ascent;
mod eigenaxis_slew;
mod launch_azimuth;
mod orbit_insertion;
mod steering;
mod throttle_limits;
mod thrust_profile;

#[cfg(test)]
mod golden_tests;
#[cfg(test)]
mod tests;

pub use atmospheric_ascent::{
  atmospheric_ascent, AscentCommand, AscentMemory, AscentPhase, AscentProgram,
  PitchProgram, ARRIVAL_TOLERANCE_IN_EPSILONS, PITCH_TABLE_CAPACITY,
};
pub use eigenaxis_slew::{
  EigenaxisSlew, EQUAL_ATTITUDE_TOLERANCE_IN_EPSILONS,
};
pub use launch_azimuth::{
  launch_azimuths, LaunchAzimuth, LaunchAzimuths, AZIMUTH_TOLERANCE_IN_EPSILONS,
};
pub use orbit_insertion::{
  orbit_insertion, predicted_cutoff, InsertionCommand, InsertionMemory,
  InsertionPhase, InsertionSettings, InsertionTarget, CUTOFF_NEWTON_STEPS,
  LEAST_DOWNRANGE_SHARE, STEPS_PER_ARC,
};
pub use steering::{attitude_along, LinearTangent};
pub use throttle_limits::{
  limited_throttle, smooth_minimum, LoadLimits, ThrottleCommand,
};
pub use thrust_profile::{
  ThrustIntegrals, ThrustProfile, LARGEST_VELOCITY_OVER_EXHAUST_VELOCITY,
  SERIES_BOUND, SERIES_TERMS, THRUST_ARCS,
};

/// A setting outside its domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AscentGuidanceError
{
  /// The input must be finite and positive. Names it.
  NotPositive(&'static str),
  /// The input must be finite and lie in the range its documentation gives.
  /// Names it.
  OutOfRange(&'static str),
  /// The vector must be finite and not zero. Names it.
  NoDirection(&'static str),
}

fn positive<T: RealField>(
  value: T,
  name: &'static str) -> Result<T, AscentGuidanceError>
{
  if value > T::zero() && value.is_finite()
  {
    Ok(value)
  }
  else
  {
    Err(AscentGuidanceError::NotPositive(name))
  }
}

fn unit_vector<T: RealField>(
  vector: &Vector3<T>,
  name: &'static str) -> Result<Vector3<T>, AscentGuidanceError>
{
  let size = norm(vector);
  if size > T::zero() && size.is_finite()
  {
    Ok(scale(vector, T::one() / size))
  }
  else
  {
    Err(AscentGuidanceError::NoDirection(name))
  }
}
