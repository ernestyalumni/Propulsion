//! The direction of a gimbaled thrust, and its force and torque.
//!
//! Derivation note, section 2. The direction is the contract's; Zipfel p. 426
//! has the same one with his eta for pitch and zeta for yaw.
//! C++ twin: `Dynamics/Gimbal/ThrustWrench.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  cross, scale, subtract, Vector3,
};

/// The deflection of an engine from the body `+x` axis: a right-handed turn by
/// `pitch` about `+y`, then by `yaw` about `+z`, both in rad.
///
/// Also the commanded deflection of an actuator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GimbalAngles<T: RealField>
{
  /// rad, about body `+y`.
  pub pitch: T,
  /// rad, about body `+z`, applied after the pitch.
  pub yaw: T,
}

impl<T: RealField> GimbalAngles<T>
{
  /// The engine along the body axis.
  pub fn zero() -> Self
  {
    Self { pitch: T::zero(), yaw: T::zero() }
  }
}

/// A force and its torque about a stated point, both in body components.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThrustWrench<T: RealField>
{
  /// N.
  pub force: Vector3<T>,
  /// N m.
  pub torque: Vector3<T>,
}

/// The unit vector of the thrust in body components,
/// `(cos p cos y, cos p sin y, -sin p)`.
pub fn thrust_direction<T: RealField>(angles: &GimbalAngles<T>) -> Vector3<T>
{
  let cosine_pitch = angles.pitch.cosine();
  [
    cosine_pitch * angles.yaw.cosine(),
    cosine_pitch * angles.yaw.sine(),
    -angles.pitch.sine(),
  ]
}

/// The force of an engine with `thrust` (N) at `gimbal_point`, and its torque
/// about `reference` (N m). Both points are body positions in m from the same
/// origin.
pub fn thrust_wrench<T: RealField>(
  thrust: T,
  angles: &GimbalAngles<T>,
  gimbal_point: &Vector3<T>,
  reference: &Vector3<T>) -> ThrustWrench<T>
{
  let force = scale(&thrust_direction(angles), thrust);
  let torque = cross(&subtract(gimbal_point, reference), &force);
  ThrustWrench { force, torque }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use cosmos_numerical::linear_algebra::fixed_size::{
    hamilton_product, matrix_vector_product, norm, quaternion_from_axis_angle,
    rotation_matrix,
  };

  /// The deflections are a rotation about `+y` followed by one about `+z`, so
  /// the direction is `R(q_z q_y) x`.
  #[test]
  fn direction_is_the_rotation_about_y_then_z()
  {
    for (pitch, yaw) in
      [(0.0, 0.0), (0.2, -0.1), (-0.7, 1.2), (1.5, -3.0), (0.0, 0.18)]
    {
      let about_y = quaternion_from_axis_angle(&[0.0_f64, 1.0, 0.0], pitch);
      let about_z = quaternion_from_axis_angle(&[0.0, 0.0, 1.0], yaw);
      let rotation = rotation_matrix(&hamilton_product(&about_z, &about_y));
      let expected = matrix_vector_product(&rotation, &[1.0, 0.0, 0.0]);
      let direction = thrust_direction(&GimbalAngles { pitch, yaw });
      for i in 0..3
      {
        assert!((direction[i] - expected[i]).abs() < 1.0e-15);
      }
      assert!((norm(&direction) - 1.0).abs() < 1.0e-15);
    }
  }

  /// Zipfel p. 426: a nozzle on the axis a distance `x` behind the centre of
  /// mass has the moment `T x (0, -sin eta, -cos eta sin zeta)`.
  #[test]
  fn torque_of_a_tail_engine_is_zipfels_moment()
  {
    let (thrust, arm) = (2.3e6_f64, 31.0);
    let angles = GimbalAngles { pitch: 0.12, yaw: -0.07 };
    let center_of_mass = [arm, 0.0, 0.0];
    let wrench =
      thrust_wrench(thrust, &angles, &[0.0; 3], &center_of_mass);
    let expected = [
      0.0,
      -thrust * arm * 0.12_f64.sin(),
      -thrust * arm * 0.12_f64.cos() * (-0.07_f64).sin(),
    ];
    for i in 0..3
    {
      assert!(
        (wrench.torque[i] - expected[i]).abs() < 1.0e-14 * thrust * arm);
    }
    assert!((norm(&wrench.force) - thrust).abs() < 1.0e-15 * thrust * 4.0);
  }

  /// The small-angle torque (2.1) of the note is wrong only at second order:
  /// halving the angles divides its error by four.
  #[test]
  fn small_angle_torque_has_a_second_order_error()
  {
    let thrust = 2.0e6_f64;
    let arm = [-30.0, 1.5, -2.5];
    let error = |size: f64| {
      let (p, y) = (0.8 * size, -0.6 * size);
      let exact = thrust_wrench(
        thrust, &GimbalAngles { pitch: p, yaw: y }, &arm, &[0.0; 3]);
      let linear = [
        thrust * (-arm[1] * p - arm[2] * y),
        thrust * (arm[2] + arm[0] * p),
        thrust * (arm[0] * y - arm[1]),
      ];
      norm(&subtract(&exact.torque, &linear))
    };
    let order = (error(0.02) / error(0.01)).log2();
    assert!((order - 2.0).abs() < 0.02, "observed order {order}");
  }
}
