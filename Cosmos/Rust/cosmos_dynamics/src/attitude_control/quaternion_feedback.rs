//! Quaternion feedback with rate damping and gyroscopic decoupling, inside
//! limits on angular velocity and angular acceleration.
//!
//! The law is Wie (7.74) with its own gains on each axis. The error energy
//! [`QuaternionFeedback::lyapunov_function`] never increases on a rigid body,
//! whatever the gains and limits, and also while the limits act.
//!
//! Derivation note, section 5.
//! C++ twin: `Dynamics/AttitudeControl/QuaternionFeedback.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, cross, matrix_vector_product, norm, Matrix3, Quaternion, Vector3,
};

use super::attitude_error::{
  attitude_error, feed_forward_angular_acceleration, AttitudeCommand,
  AttitudeError,
};
use super::AttitudeControlError;

/// `value` with each component moved into `[-limit, limit]` of that component.
pub fn clamp_components<T: RealField>(
  value: &Vector3<T>,
  limit: &Vector3<T>) -> Vector3<T>
{
  core::array::from_fn(|i| value[i].maximum(-limit[i]).minimum(limit[i]))
}

/// The torque `J alpha + omega x J omega` (N m) that gives a rigid body with
/// `inertia` J (kg m^2, about its centre of mass) the angular acceleration
/// `alpha` (rad/s^2) at the angular velocity `omega` (rad/s): Euler's equation,
/// Wie (7.65). All in body components.
pub fn torque_from_angular_acceleration<T: RealField>(
  inertia: &Matrix3<T>,
  angular_velocity: &Vector3<T>,
  angular_acceleration: &Vector3<T>) -> Vector3<T>
{
  add(
    &matrix_vector_product(inertia, angular_acceleration),
    &cross(
      angular_velocity,
      &matrix_vector_product(inertia, angular_velocity)))
}

/// The gains and limits of the attitude feedback, per body axis (roll, pitch,
/// yaw).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuaternionFeedback<T: RealField>
{
  proportional_gain: Vector3<T>,
  rate_gain: Vector3<T>,
  maximum_angular_acceleration: Vector3<T>,
  error_saturation: T,
}

impl<T: RealField> QuaternionFeedback<T>
{
  /// A small error on axis i decays like a second-order system with
  /// `natural_frequency[i]` (rad/s) and `damping_ratio[i]`.
  ///
  /// `maximum_angular_velocity` (rad/s) bounds the angular velocity relative
  /// to the commanded frame, `maximum_angular_acceleration` (rad/s^2) the
  /// commanded angular acceleration. Choose the second from the torque that is
  /// available on the axis over the inertia.
  pub fn new(
    natural_frequency: Vector3<T>,
    damping_ratio: Vector3<T>,
    maximum_angular_velocity: Vector3<T>,
    maximum_angular_acceleration: Vector3<T>)
    -> Result<Self, AttitudeControlError>
  {
    let two = T::one() + T::one();
    for (values, error) in [
      (&natural_frequency, AttitudeControlError::InvalidNaturalFrequency),
      (&damping_ratio, AttitudeControlError::InvalidDampingRatio),
      (
        &maximum_angular_velocity,
        AttitudeControlError::InvalidAngularVelocityLimit,
      ),
      (
        &maximum_angular_acceleration,
        AttitudeControlError::InvalidAngularAccelerationLimit,
      ),
    ]
    {
      if values.iter().any(|&x| !(x > T::zero()) || !x.is_finite())
      {
        return Err(error);
      }
    }
    // (5.3): k = 2 omega_n^2, c = 2 zeta omega_n.
    let proportional_gain: Vector3<T> = core::array::from_fn(|i| {
      two * natural_frequency[i] * natural_frequency[i]
    });
    let rate_gain: Vector3<T> = core::array::from_fn(|i| {
      two * damping_ratio[i] * natural_frequency[i]
    });
    // (5.4): neither the slew rate nor the acceleration limit can be exceeded
    // by the error term alone.
    let mut error_saturation = T::one();
    for i in 0..3
    {
      let largest_error_term = (rate_gain[i] * maximum_angular_velocity[i])
        .minimum(maximum_angular_acceleration[i]);
      error_saturation =
        error_saturation.minimum(largest_error_term / proportional_gain[i]);
    }
    Ok(Self
    {
      proportional_gain,
      rate_gain,
      maximum_angular_acceleration,
      error_saturation,
    })
  }

  /// `2 omega_n^2` per axis, 1/s^2.
  pub fn proportional_gain(&self) -> &Vector3<T> { &self.proportional_gain }
  /// `2 zeta omega_n` per axis, 1/s.
  pub fn rate_gain(&self) -> &Vector3<T> { &self.rate_gain }
  /// rad/s^2 per axis.
  pub fn maximum_angular_acceleration(&self) -> &Vector3<T>
  {
    &self.maximum_angular_acceleration
  }
  /// The length to which the vector part of the error quaternion is limited,
  /// in `(0, 1]`. Beyond it a turn runs at constant rate.
  pub fn error_saturation(&self) -> T { self.error_saturation }

  /// The feedback `-k kappa e - c omega_e` (rad/s^2), (5.2) of the note, before
  /// the acceleration limit. This is the signal the bending filters act on.
  pub fn feedback_angular_acceleration(
    &self,
    error: &AttitudeError<T>) -> Vector3<T>
  {
    let vector_part =
      [error.quaternion[1], error.quaternion[2], error.quaternion[3]];
    let length = norm(&vector_part);
    let shortening = if length > self.error_saturation
    {
      self.error_saturation / length
    }
    else
    {
      T::one()
    };
    core::array::from_fn(|i| {
      -self.proportional_gain[i] * shortening * vector_part[i]
        - self.rate_gain[i] * error.angular_velocity[i]
    })
  }

  /// `angular_acceleration` inside the limit of each axis, rad/s^2.
  pub fn limited_angular_acceleration(
    &self,
    angular_acceleration: &Vector3<T>) -> Vector3<T>
  {
    clamp_components(angular_acceleration, &self.maximum_angular_acceleration)
  }

  /// The error energy (5.6) of the note, without unit: zero only at the
  /// commanded state, and never increasing under
  /// [`Self::commanded_torque`] with a fixed command.
  pub fn lyapunov_function(&self, error: &AttitudeError<T>) -> T
  {
    let one = T::one();
    let two = one + one;
    let vector_part =
      [error.quaternion[1], error.quaternion[2], error.quaternion[3]];
    let sine = norm(&vector_part);
    // 2 (1 - cos(theta/2)) without the cancellation at small angles.
    let below_saturation =
      |sine: T, cosine: T| two * sine * sine / (one + cosine);
    let potential = if sine <= self.error_saturation
    {
      below_saturation(sine, error.quaternion[0])
    }
    else
    {
      let saturation = self.error_saturation;
      let cosine = (one - saturation * saturation).square_root();
      let angle = two * sine.arctangent_2(error.quaternion[0]);
      below_saturation(saturation, cosine)
        + saturation * (angle - two * saturation.arcsine())
    };
    let mut kinetic = T::zero();
    for i in 0..3
    {
      kinetic = kinetic
        + error.angular_velocity[i] * error.angular_velocity[i]
          / (two * self.proportional_gain[i]);
    }
    kinetic + potential
  }

  /// The torque (N m, body components, about the centre of mass) that drives a
  /// rigid body with `inertia` (kg m^2) to `command`: feedback, feed-forward,
  /// acceleration limit and gyroscopic decoupling, without filters.
  ///
  /// `quaternion` is the attitude (unit, body to inertial), and
  /// `angular_velocity` is in rad/s in body components.
  pub fn commanded_torque(
    &self,
    inertia: &Matrix3<T>,
    command: &AttitudeCommand<T>,
    quaternion: &Quaternion<T>,
    angular_velocity: &Vector3<T>) -> Vector3<T>
  {
    let error = attitude_error(command, quaternion, angular_velocity);
    let angular_acceleration = self.limited_angular_acceleration(&add(
      &self.feedback_angular_acceleration(&error),
      &feed_forward_angular_acceleration(command, &error)));
    torque_from_angular_acceleration(
      inertia, angular_velocity, &angular_acceleration)
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  #[test]
  fn gains_follow_from_frequency_and_damping()
  {
    let feedback = QuaternionFeedback::new(
      [0.5_f64, 0.2, 0.3], [0.7, 0.8, 1.0], [10.0; 3], [10.0; 3]).unwrap();
    for (found, expected) in feedback.proportional_gain().iter()
      .zip([0.5, 0.08, 0.18])
      .chain(feedback.rate_gain().iter().zip([0.7, 0.32, 0.6]))
    {
      assert!((found - expected).abs() < 1.0e-15);
    }
    // No limit is within reach.
    assert_eq!(feedback.error_saturation(), 1.0);
  }

  /// (5.4): the error term alone reaches neither the slew-rate limit nor the
  /// acceleration limit of any axis.
  #[test]
  fn error_saturation_respects_both_limits()
  {
    let make = |rate: [f64; 3], acceleration: [f64; 3]| QuaternionFeedback::new(
      [0.5, 0.2, 0.3], [0.7, 0.8, 1.0], rate, acceleration).unwrap();
    // Pitch: c Omega / k = 0.32 * 0.05 / 0.08.
    let slow = make([1.0, 0.05, 1.0], [10.0; 3]);
    assert!((slow.error_saturation() - 0.2).abs() < 1.0e-15);
    // Yaw: A / k = 0.009 / 0.18.
    let weak = make([1.0; 3], [1.0, 1.0, 0.009]);
    assert!((weak.error_saturation() - 0.05).abs() < 1.0e-15);
  }

  /// The potential in closed form is the integral of `min(sin(s/2), q_s)`,
  /// below and beyond the saturation and up to 180 degrees.
  #[test]
  fn potential_is_the_integral_of_the_limited_error()
  {
    for acceleration in [0.02, 0.1, 10.0]
    {
      let feedback = QuaternionFeedback::new(
        [0.5_f64; 3], [0.7; 3], [10.0; 3], [acceleration; 3]).unwrap();
      let saturation = feedback.error_saturation();
      for angle in [1.0e-7, 0.05, 0.1, 0.5, 1.5, 3.0, std::f64::consts::PI]
      {
        let half = 0.5 * angle;
        let error = AttitudeError
        {
          quaternion:
            [half.cos(), 0.6 * half.sin(), 0.0, -0.8 * half.sin()],
          angular_velocity: [0.0; 3],
        };
        // The midpoint rule.
        let panels = 20_000;
        let width = angle / panels as f64;
        let integral: f64 = (0..panels)
          .map(|i| {
            width * (0.5 * (i as f64 + 0.5) * width).sin().min(saturation)
          })
          .sum();
        let found = feedback.lyapunov_function(&error);
        assert!(
          (found / integral - 1.0).abs() < 1.0e-7,
          "angle {angle}, saturation {saturation}: {found} against {integral}");
      }
    }
  }

  #[test]
  fn clamp_is_exact_and_per_component()
  {
    assert_eq!(
      clamp_components(&[3.0, -0.5, -9.0], &[1.0, 2.0, 4.0]),
      [1.0, -0.5, -4.0]);
  }

  #[test]
  fn rejects_parameters_outside_their_domain()
  {
    let good = [1.0_f64; 3];
    for bad in [[0.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, f64::NAN],
      [f64::INFINITY, 1.0, 1.0]]
    {
      assert_eq!(
        QuaternionFeedback::new(bad, good, good, good),
        Err(AttitudeControlError::InvalidNaturalFrequency));
      assert_eq!(
        QuaternionFeedback::new(good, bad, good, good),
        Err(AttitudeControlError::InvalidDampingRatio));
      assert_eq!(
        QuaternionFeedback::new(good, good, bad, good),
        Err(AttitudeControlError::InvalidAngularVelocityLimit));
      assert_eq!(
        QuaternionFeedback::new(good, good, good, bad),
        Err(AttitudeControlError::InvalidAngularAccelerationLimit));
    }
  }
}
