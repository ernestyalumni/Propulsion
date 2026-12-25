//! Thrust-vector-control actuators and the wrench of a gimbaled engine.
//!
//! An engine turns by a pitch deflection about the body `+y` axis and then by
//! a yaw deflection about `+z`. Each deflection follows its command as a
//! second-order system inside an angle limit and a rate limit, and the limits
//! hold exactly at every stage of a Runge-Kutta step.
//!
//! Everything here is flight code: fixed-size data, no allocation, no failure
//! after construction.
//!
//! Derivation note: `documents/derivations/ThrustVectorControl.md`, sections 2
//! and 3. C++ twin: `Cosmos/Source/Dynamics/Gimbal/`.

mod actuator;
mod thrust_wrench;

pub use actuator::{GimbalActuator, GimbalState};
pub use thrust_wrench::{
  thrust_direction, thrust_wrench, GimbalAngles, ThrustWrench,
};

/// An actuator parameter outside its domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GimbalError
{
  /// The natural frequency is not positive and finite.
  InvalidNaturalFrequency,
  /// The damping ratio is not positive and finite.
  InvalidDampingRatio,
  /// The angle limit is not inside `(0, pi/2)`.
  AngleLimitOutOfRange,
  /// The rate limit is not positive and finite.
  InvalidRateLimit,
}

impl core::fmt::Display for GimbalError
{
  fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result
  {
    write!(formatter, "{self:?}")
  }
}

impl std::error::Error for GimbalError {}
