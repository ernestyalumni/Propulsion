//! The attitude error on SO(3), taken the short way round.
//!
//! Derivation note, section 4. The error quaternion is Wie (7.69) in the
//! library's scalar-first order, and the choice of its sign makes every
//! quantity built from it the same for `q` and `-q`.
//! C++ twin: `Dynamics/AttitudeControl/AttitudeError.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  conjugate, cross, hamilton_product, norm, rotation_matrix, scale, subtract,
  transpose_vector_product, zero_vector, Quaternion, Vector3,
};

/// The attitude to hold or to follow.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttitudeCommand<T: RealField>
{
  /// Commanded frame to inertial frame, a unit quaternion.
  pub quaternion: Quaternion<T>,
  /// rad/s, of the commanded frame relative to the inertial frame, in
  /// commanded-frame components.
  pub angular_velocity: Vector3<T>,
  /// rad/s^2, the time derivative of those components.
  pub angular_acceleration: Vector3<T>,
}

impl<T: RealField> AttitudeCommand<T>
{
  /// A fixed attitude.
  pub fn hold(quaternion: Quaternion<T>) -> Self
  {
    Self
    {
      quaternion,
      angular_velocity: zero_vector(),
      angular_acceleration: zero_vector(),
    }
  }
}

/// The attitude and angular velocity of the body relative to the commanded
/// frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttitudeError<T: RealField>
{
  /// Body to commanded frame, with the sign that turns through at most 180
  /// degrees: `(cos(theta/2), axis sin(theta/2))`, `theta` in `[0, pi]`.
  pub quaternion: Quaternion<T>,
  /// rad/s, body components.
  pub angular_velocity: Vector3<T>,
}

/// Of `q` and `-q`, which are the same rotation, the one whose first nonzero
/// component is positive.
///
/// It turns through at most 180 degrees. At exactly 180 degrees, where both
/// ways are equally short, one of them is still picked, and it is the same one
/// for `q` and `-q`.
pub fn short_way_quaternion<T: RealField>(q: &Quaternion<T>) -> Quaternion<T>
{
  for component in q
  {
    if *component > T::zero()
    {
      return *q;
    }
    if *component < T::zero()
    {
      return [-q[0], -q[1], -q[2], -q[3]];
    }
  }
  *q
}

/// The error of a body with attitude `quaternion` (unit, body to inertial) and
/// `angular_velocity` (rad/s, body components) against `command`.
pub fn attitude_error<T: RealField>(
  command: &AttitudeCommand<T>,
  quaternion: &Quaternion<T>,
  angular_velocity: &Vector3<T>) -> AttitudeError<T>
{
  let error =
    hamilton_product(&conjugate(&command.quaternion), quaternion);
  let quaternion = short_way_quaternion(&error);
  let commanded_angular_velocity = transpose_vector_product(
    &rotation_matrix(&quaternion), &command.angular_velocity);
  AttitudeError
  {
    quaternion,
    angular_velocity:
      subtract(angular_velocity, &commanded_angular_velocity),
  }
}

/// The rotation of `q` as axis times angle in rad, the short way round: the
/// logarithm of its rotation matrix. Its length is at most pi.
pub fn rotation_vector<T: RealField>(q: &Quaternion<T>) -> Vector3<T>
{
  let two = T::one() + T::one();
  let [w, x, y, z] = short_way_quaternion(q);
  let vector = [x, y, z];
  let sine = norm(&vector);
  if !(sine > T::zero())
  {
    // The limit of 2 atan2(s, w) / s for s -> 0 with w = 1.
    return scale(&vector, two);
  }
  scale(&vector, two * sine.arctangent_2(w) / sine)
}

/// The angular acceleration (rad/s^2, body components) that a body must have
/// to keep its error constant while the command moves: (5.7) of the note.
pub fn feed_forward_angular_acceleration<T: RealField>(
  command: &AttitudeCommand<T>,
  error: &AttitudeError<T>) -> Vector3<T>
{
  let rotation = rotation_matrix(&error.quaternion);
  let commanded_angular_velocity =
    transpose_vector_product(&rotation, &command.angular_velocity);
  subtract(
    &transpose_vector_product(&rotation, &command.angular_acceleration),
    &cross(&error.angular_velocity, &commanded_angular_velocity))
}

/// A quaternion written scalar-last, `(q1, q2, q3, q4)` as in Wie (5.33), in
/// the library's scalar-first order. The numbers do not change: Wie's matrix
/// takes inertial to body components and is the transpose of ours for the same
/// axis and angle.
pub fn quaternion_from_scalar_last<T: RealField>(
  q: &[T; 4]) -> Quaternion<T>
{
  [q[3], q[0], q[1], q[2]]
}

/// The inverse of [`quaternion_from_scalar_last`].
pub fn scalar_last_from_quaternion<T: RealField>(
  q: &Quaternion<T>) -> [T; 4]
{
  [q[1], q[2], q[3], q[0]]
}

#[cfg(test)]
mod tests
{
  use super::*;
  use cosmos_numerical::linear_algebra::fixed_size::{
    add_scaled, matrix_product, normalized_quaternion, quaternion_derivative,
    quaternion_from_axis_angle, quaternion_norm, transpose,
  };

  fn attitudes() -> Vec<Quaternion<f64>>
  {
    let mut all = vec![
      [1.0, 0.0, 0.0, 0.0],
      // Half turns: the scalar part is exactly zero.
      [0.0, 1.0, 0.0, 0.0],
      [0.0, 0.0, -1.0, 0.0],
      [0.0, 0.6, 0.0, -0.8],
      [0.0, 0.0, 0.6, 0.8],
    ];
    for raw in [
      [0.9, 0.1, -0.3, 0.2],
      [-0.2, 0.5, 0.5, -0.6],
      [1.0e-9, -1.0, 2.0, 0.5],
      [-0.5, 0.5, 0.5, 0.5],
    ]
    {
      all.push(normalized_quaternion(&raw));
    }
    all
  }

  fn negated(q: &Quaternion<f64>) -> Quaternion<f64>
  {
    [-q[0], -q[1], -q[2], -q[3]]
  }

  /// Both members of a pair of antipodal quaternions give the same numbers,
  /// not only close ones, for the attitude and for the command.
  #[test]
  fn double_cover_does_not_change_the_error()
  {
    let rate = [0.02, -0.3, 0.11];
    for q in attitudes()
    {
      for q_c in attitudes()
      {
        let command = |quaternion| AttitudeCommand
        {
          quaternion,
          angular_velocity: [0.1, 0.05, -0.2],
          angular_acceleration: [0.01, 0.0, 0.03],
        };
        let reference = attitude_error(&command(q_c), &q, &rate);
        assert!(reference.quaternion[0] >= 0.0);
        for (a, b) in [
          (q_c, negated(&q)), (negated(&q_c), q), (negated(&q_c), negated(&q)),
        ]
        {
          let error = attitude_error(&command(a), &b, &rate);
          assert_eq!(error, reference);
          assert_eq!(
            feed_forward_angular_acceleration(&command(a), &error),
            feed_forward_angular_acceleration(&command(q_c), &reference));
          assert_eq!(rotation_vector(&error.quaternion),
            rotation_vector(&reference.quaternion));
        }
      }
    }
  }

  /// At 180 degrees the error is not zero; with `sgn(0) = 0` (Wie 7.78) it
  /// would be.
  #[test]
  fn half_turn_still_has_a_direction()
  {
    for q in [[0.0, 0.6, 0.0, -0.8], [-0.0, -0.6, 0.0, 0.8]]
    {
      let short = short_way_quaternion(&q);
      assert_eq!(short, [0.0, 0.6, 0.0, -0.8]);
      let turn = norm(&rotation_vector(&q));
      assert!((turn - std::f64::consts::PI).abs() < 1.0e-15);
    }
    assert_eq!(short_way_quaternion(&[0.0_f64; 4]), [0.0; 4]);
  }

  /// `R_e = R_c^T R`.
  #[test]
  fn error_is_the_rotation_from_body_to_commanded_frame()
  {
    for q in attitudes()
    {
      for q_c in attitudes()
      {
        let error =
          attitude_error(&AttitudeCommand::hold(q_c), &q, &[0.0; 3]);
        let expected = matrix_product(
          &transpose(&rotation_matrix(&q_c)), &rotation_matrix(&q));
        let found = rotation_matrix(&error.quaternion);
        for i in 0..3
        {
          for j in 0..3
          {
            assert!((found[i][j] - expected[i][j]).abs() < 4.0e-15);
          }
        }
      }
    }
  }

  /// Wie (7.69), written out in his scalar-last order, through the adapters.
  #[test]
  fn error_is_wies_error_quaternion()
  {
    for q in attitudes()
    {
      for q_c in attitudes()
      {
        let [q1, q2, q3, q4] = scalar_last_from_quaternion(&q);
        let [c1, c2, c3, c4] = scalar_last_from_quaternion(&q_c);
        let wie = [
          c4 * q1 + c3 * q2 - c2 * q3 - c1 * q4,
          -c3 * q1 + c4 * q2 + c1 * q3 - c2 * q4,
          c2 * q1 - c1 * q2 + c4 * q3 - c3 * q4,
          c1 * q1 + c2 * q2 + c3 * q3 + c4 * q4,
        ];
        let product = hamilton_product(&conjugate(&q_c), &q);
        let converted = quaternion_from_scalar_last(&wie);
        for i in 0..4
        {
          assert!((product[i] - converted[i]).abs() < 1.0e-15);
        }
        assert_eq!(
          quaternion_from_scalar_last(&scalar_last_from_quaternion(&q)), q);
      }
    }
  }

  /// The rotation vector inverts the exponential map up to a half turn, and
  /// stays accurate for tiny angles.
  #[test]
  fn rotation_vector_inverts_the_axis_angle_map()
  {
    let axis = [0.48, -0.6, 0.64];
    for angle in [0.0_f64, 1.0e-170, 1.0e-9, 0.3, 1.5, 3.0, 3.1]
    {
      let found = rotation_vector(&quaternion_from_axis_angle(&axis, angle));
      for i in 0..3
      {
        assert!((found[i] - angle * axis[i]).abs() <= 1.0e-14 * angle);
      }
    }
    // 200 degrees one way is 160 degrees the other way.
    let found = rotation_vector(
      &quaternion_from_axis_angle(&axis, 200.0_f64.to_radians()));
    for i in 0..3
    {
      assert!((found[i] + 160.0_f64.to_radians() * axis[i]).abs() < 1.0e-14);
    }
  }

  /// Along a motion with a moving command, the error quaternion obeys
  /// `q_e' = q_e (0, omega_e) / 2` and the error velocity changes at the rate
  /// `alpha - alpha_ff`. Checked by central differences on closed-form
  /// motions: both frames spin about fixed axes at growing rates.
  #[test]
  fn error_kinematics_and_feed_forward_hold_for_a_moving_command()
  {
    let axis_body = [0.6, 0.0, 0.8];
    let axis_command = [0.0, -0.8, 0.6];
    // angle, rate and acceleration of each frame at time t
    let body = |t: f64| (0.4 + 0.3 * t + 0.1 * t * t, 0.3 + 0.2 * t, 0.2);
    let commanded =
      |t: f64| (-0.2 + 0.5 * t - 0.05 * t * t, 0.5 - 0.1 * t, -0.1);
    let start = normalized_quaternion(&[0.7, 0.3, -0.4, 0.2]);
    let at = |t: f64| {
      let (angle, rate, _) = body(t);
      let (angle_c, rate_c, acceleration_c) = commanded(t);
      let quaternion = hamilton_product(
        &start, &quaternion_from_axis_angle(&axis_body, angle));
      let command = AttitudeCommand
      {
        quaternion: quaternion_from_axis_angle(&axis_command, angle_c),
        angular_velocity: scale(&axis_command, rate_c),
        angular_acceleration: scale(&axis_command, acceleration_c),
      };
      let error =
        attitude_error(&command, &quaternion, &scale(&axis_body, rate));
      (command, error)
    };
    let step = 1.0e-4;
    for t in [0.0, 0.7, 1.9]
    {
      let (command, error) = at(t);
      let (before, after) = (at(t - step).1, at(t + step).1);
      let rate = quaternion_derivative(
        &error.quaternion, &error.angular_velocity);
      for i in 0..4
      {
        let difference =
          (after.quaternion[i] - before.quaternion[i]) / (2.0 * step);
        assert!((difference - rate[i]).abs() < 1.0e-8);
      }
      let expected = add_scaled(
        &scale(&axis_body, body(t).2),
        -1.0,
        &feed_forward_angular_acceleration(&command, &error));
      for i in 0..3
      {
        let difference = (after.angular_velocity[i]
          - before.angular_velocity[i]) / (2.0 * step);
        assert!((difference - expected[i]).abs() < 1.0e-8);
      }
      assert!((quaternion_norm(&error.quaternion) - 1.0).abs() < 1.0e-14);
    }
  }
}
