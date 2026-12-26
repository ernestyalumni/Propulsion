//! Entry at high angle of attack, belly-flop descent and powered landing, on
//! a rotating planet with an atmosphere.
//!
//! `documents/derivations/EntryAndLandingGuidance.md` derives every law. C++
//! twin, host and device: `Cosmos/Source/Flight/Guidance/Descent`.
//!
//! - [`entry_corridor`]: closed forms for limits, equilibrium glide, heating;
//! - [`entry_prediction`]: the motion with lift and drag down to a speed, and
//!   how it keeps within its limits;
//! - [`entry_guidance`]: angle of attack, size and sign of the bank angle;
//! - [`belly_flop`]: the fall at 90 degrees and how a tilt steers it;
//! - [`landing_burn`]: the last moment at which the engines can stop the fall;
//! - [`landing_guidance`]: thrust direction and throttle down to the ground;
//! - [`divert_reach`]: how far from the predicted point the site may lie.
//!
//! Every law is a pure function. What it has to remember goes in and comes out
//! as a small plain state. An inertial position on Earth has a resolution of
//! half a metre in 32 bits, so the laws that land need 64.

pub mod belly_flop;
pub mod crossflow_drag;
pub mod divert_reach;
pub mod entry_corridor;
pub mod entry_guidance;
pub mod entry_prediction;
pub mod landing_burn;
pub mod landing_guidance;
pub mod landing_site;
pub mod lift_and_drag;

#[cfg(test)]
mod any_state_tests;
#[cfg(test)]
mod entry_flight_tests;
#[cfg(test)]
mod flight_tests;
#[cfg(test)]
mod golden_tests;
#[cfg(test)]
mod precision_tests;
#[cfg(test)]
mod test_flight;

use super::GuidanceError;
use cosmos_numerical::field::RealField;
use cosmos_numerical::interpolation::knots::TableError;

/// Why a set of parameters cannot be used.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DescentError<T>
{
  /// A check that all guidance laws share.
  Guidance(GuidanceError),
  /// The numbers do not make a table.
  Table(TableError<T>),
  /// The number lies outside the range that its name allows. Names it.
  OutOfRange(&'static str),
}

impl<T> From<GuidanceError> for DescentError<T>
{
  fn from(error: GuidanceError) -> Self
  {
    DescentError::Guidance(error)
  }
}

impl<T> From<TableError<T>> for DescentError<T>
{
  fn from(error: TableError<T>) -> Self
  {
    DescentError::Table(error)
  }
}

/// The value, when it is finite and above zero.
fn positive<T: RealField>(
  value: T,
  name: &'static str) -> Result<T, GuidanceError>
{
  if value > T::zero() && value.is_finite()
  {
    Ok(value)
  }
  else
  {
    Err(GuidanceError::NotPositive(name))
  }
}

/// The value, when it is finite and not below zero.
fn not_negative<T: RealField>(
  value: T,
  name: &'static str) -> Result<T, GuidanceError>
{
  if value >= T::zero() && value.is_finite()
  {
    Ok(value)
  }
  else
  {
    Err(GuidanceError::Negative(name))
  }
}

/// The value, when `low <= value <= high`.
fn within<T: RealField>(
  value: T,
  low: T,
  high: T,
  name: &'static str) -> Result<T, DescentError<T>>
{
  if value >= low && value <= high
  {
    Ok(value)
  }
  else
  {
    Err(DescentError::OutOfRange(name))
  }
}
