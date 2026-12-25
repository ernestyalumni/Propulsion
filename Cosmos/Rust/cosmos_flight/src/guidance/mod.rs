//! Steering: from what the vehicle knows to an attitude and a throttle.
//!
//! Every law is a pure function over plain data, with any memory it needs in a
//! small state passed in and returned, so a CUDA kernel can run the C++ twin in
//! `Cosmos/Source/Flight/Guidance`. A law steers the centre of mass; the
//! attitude controller of `cosmos_dynamics::attitude_control` turns the body.

pub mod ascent;
pub mod attitude_reference;
pub mod descent;
pub mod engine_capability;
pub mod navigation_state;

#[cfg(test)]
mod golden_tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuidanceError
{
  /// The input must be finite and positive. Names it.
  NotPositive(&'static str),
  /// The input must be finite and not negative. Names it.
  Negative(&'static str),
  /// The least throttle exceeds the greatest.
  ThrottleRange,
}
