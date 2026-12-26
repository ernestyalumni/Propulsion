//! From a direction of thrust to an attitude command.
//! Derivation note, sections 4 and 8. C++ twin: `Steering.h`.

use crate::guidance::attitude_reference::attitude_from_nose;
use cosmos_dynamics::attitude_control::AttitudeCommand;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add_scaled, cross, dot, norm, rotation_matrix, scale, transpose, zero_vector,
  Vector3,
};

/// The attitude with the nose along `direction` and the plane of symmetry in the
/// plane of flight, Eq. (4.1): the heat shield faces downrange on the pad and
/// the ground in horizontal flight.
///
/// `direction` is a unit vector, `direction_rate` its time derivative in 1/s,
/// both in inertial components. `plane_normal` is the unit vector up x
/// downrange, for an orbit the direction of the angular momentum. It counts as
/// fixed, so the angular velocity is that of Eqs. (4.2) and (4.3). The angular
/// acceleration of the command is zero.
pub fn attitude_along<T: RealField>(
  direction: &Vector3<T>,
  direction_rate: &Vector3<T>,
  plane_normal: &Vector3<T>) -> AttitudeCommand<T>
{
  let quaternion =
    attitude_from_nose(direction, &cross(plane_normal, direction));
  let [x, y, z] = transpose(&rotation_matrix(&quaternion));
  let pitch = -dot(direction_rate, &z);
  let yaw = dot(direction_rate, &y);
  // y is -n for a direction in the plane, and perpendicular to n for one along
  // n, where the plane no longer tells the roll angle.
  let along = dot(&y, plane_normal);
  let roll = if along * along > T::machine_epsilon()
  {
    pitch * dot(&x, plane_normal) / along
  }
  else
  {
    T::zero()
  };
  AttitudeCommand
  {
    quaternion,
    angular_velocity: [roll, pitch, yaw],
    angular_acceleration: zero_vector(),
  }
}

/// The unit vector along `vector` and its time derivative in 1/s.
pub(super) fn direction_and_rate<T: RealField>(
  vector: &Vector3<T>,
  vector_rate: &Vector3<T>) -> (Vector3<T>, Vector3<T>)
{
  let inverse = T::one() / norm(vector);
  let direction = scale(vector, inverse);
  let along = dot(vector_rate, &direction);
  let rate = scale(&add_scaled(vector_rate, -along, &direction), inverse);
  (direction, rate)
}

/// A direction of thrust along `vector + slope (t - reference_time)`, Eq. (8.2).
///
/// The tangent of its angle above a fixed horizontal is a linear function of
/// time when the slope has no component along that horizontal. That is the best
/// direction in vacuum and uniform gravity when the place of the cut-off along
/// the orbit is free.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearTangent<T: RealField>
{
  /// The direction at the reference time, a unit vector, inertial components.
  pub vector: Vector3<T>,
  /// 1/s
  pub slope: Vector3<T>,
  /// s
  pub reference_time: T,
}

impl<T: RealField> LinearTangent<T>
{
  fn at(&self, time: T) -> Vector3<T>
  {
    add_scaled(&self.vector, time - self.reference_time, &self.slope)
  }

  /// The unit vector along which to thrust at a time in s.
  pub fn direction(&self, time: T) -> Vector3<T>
  {
    let vector = self.at(time);
    scale(&vector, T::one() / norm(&vector))
  }

  /// The same with its time derivative in 1/s.
  pub fn direction_and_rate(&self, time: T) -> (Vector3<T>, Vector3<T>)
  {
    direction_and_rate(&self.at(time), &self.slope)
  }

  /// The same directions, described from another reference time in s, Eq. (9.8).
  pub fn referred_to(&self, time: T) -> Self
  {
    let vector = self.at(time);
    let inverse = T::one() / norm(&vector);
    Self
    {
      vector: scale(&vector, inverse),
      slope: scale(&self.slope, inverse),
      reference_time: time,
    }
  }
}
