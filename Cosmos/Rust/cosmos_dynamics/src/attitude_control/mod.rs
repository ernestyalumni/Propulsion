//! Attitude error, feedback, bending filters and control allocation.
//!
//! # The loop, once per sample time
//!
//! ```text
//!   attitude_error          q, omega, command  ->  error the short way round
//!   QuaternionFeedback      error              ->  angular acceleration
//!   SecondOrderFilter       one axis at a time ->  bending and slosh removed
//!   feed forward, clamp                        ->  within the limits
//!   torque_from_angular_acceleration           ->  J alpha + omega x J omega
//!   EngineCluster::allocate                    ->  gimbal commands
//!   or PulsedJets::average_torque              ->  torque of the jets
//! ```
//!
//! The commands are held until the next sample while the actuators of
//! [`crate::gimbal`] follow them. [`QuaternionFeedback::commanded_torque`] is
//! the same loop without filters.
//!
//! For the unfiltered law on a rigid body there is a Lyapunov function, also
//! with the limits on angular velocity and angular acceleration active. For
//! everything else (filters, actuators, slosh, bending, sampling) there is the
//! linear model of [`PlanarVehicle`].
//!
//! `transfer_function` and `planar_vehicle` are analysis, for the host only.
//! The rest is flight code: fixed-size data, no allocation, no failure after
//! construction.
//!
//! Derivation note: `documents/derivations/ThrustVectorControl.md`, sections 4
//! to 10. C++ twin: `Cosmos/Source/Dynamics/AttitudeControl/`.

mod allocation;
mod attitude_error;
mod planar_vehicle;
mod quaternion_feedback;
mod reaction_control;
mod second_order_filter;
mod transfer_function;

#[cfg(test)]
mod golden_tests;
#[cfg(test)]
pub(crate) mod random_numbers;
#[cfg(test)]
mod tests;

pub use allocation::{
  Allocation, EngineCluster, EngineMount, CORRECTION_SWEEPS, ENGINE_CAPACITY,
};
pub use attitude_error::{
  attitude_error, feed_forward_angular_acceleration,
  quaternion_from_scalar_last, rotation_vector, scalar_last_from_quaternion,
  short_way_quaternion, AttitudeCommand, AttitudeError,
};
pub use planar_vehicle::{BendingMode, PlanarVehicle, SloshMass};
pub use quaternion_feedback::{
  clamp_components, torque_from_angular_acceleration, QuaternionFeedback,
};
pub use reaction_control::{JetFiring, PulsedJets, SchmittTrigger};
pub use second_order_filter::{
  FilterUpdate, SecondOrderFilter, SecondOrderFilterState,
};
pub use transfer_function::{
  gain_crossings, phase_crossings, Complex, GainCrossing, PhaseCrossing,
  Polynomial, TransferFunction, CROSSING_BISECTIONS,
};

/// A parameter outside its domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttitudeControlError
{
  /// A natural frequency is not positive and finite.
  InvalidNaturalFrequency,
  /// A damping ratio is not finite, or has the wrong sign.
  InvalidDampingRatio,
  /// A limit on angular velocity is not positive and finite.
  InvalidAngularVelocityLimit,
  /// A limit on angular acceleration is not positive and finite.
  InvalidAngularAccelerationLimit,
  /// The sample time is not positive and finite.
  InvalidSampleTime,
  /// A filter frequency is not inside `(0, pi / sample_time)`.
  FilterFrequencyOutOfRange,
  /// A cluster without engines.
  NoEngines,
  /// More engines than `ENGINE_CAPACITY`, or an index past the last engine.
  EngineIndexOutOfRange,
  /// A gimbal point is not finite.
  InvalidGimbalPoint,
  /// A gimbal limit is not in `[0, pi/2)`, or a fixed angle not in
  /// `(-pi/2, pi/2)`.
  GimbalAngleOutOfRange,
  /// The torque of the jets is not positive and finite.
  InvalidJetTorque,
  /// The minimum pulse is not in `[0, control_period]`, or the period is not
  /// positive and finite.
  InvalidPulse,
  /// Not `0 <= off <= on` with `on > 0`.
  InvalidSwitchingThreshold,
  /// A mass, inertia, thrust or length of the planar vehicle is out of range.
  InvalidVehicleParameter,
  /// The inertia is too small for the slosh mass where it is, or the
  /// generalized mass too small for its coupling to the slosh mass.
  MassMatrixNotPositiveDefinite,
}

impl core::fmt::Display for AttitudeControlError
{
  fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result
  {
    write!(formatter, "{self:?}")
  }
}

impl std::error::Error for AttitudeControlError {}
