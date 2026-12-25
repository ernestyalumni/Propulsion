//! The state of the vehicle, and the vector-space operation RK4 needs.

use super::particle::is_finite_vector;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add_scaled,
  normalized_quaternion,
  rotation_matrix,
  transpose_vector_product,
  Quaternion,
  Vector3,
};
use cosmos_numerical::ode::runge_kutta::state_vector::StateVector;

/// Position, attitude, shape and their rates. The time derivative of a state
/// has the same six fields, each divided by a second.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlexibleState<T, const N: usize>
{
  /// Position of O, inertial components, m.
  pub position: Vector3<T>,
  /// Velocity of O, inertial components, m/s.
  pub velocity: Vector3<T>,
  /// Attitude, body to inertial, unit norm.
  pub quaternion: Quaternion<T>,
  /// Angular velocity of B relative to I, body components, rad/s.
  pub angular_velocity: Vector3<T>,
  /// `eta`, `[eta_i]`.
  pub generalized_displacement: [T; N],
  /// `eta'`, `[eta_i]/s`.
  pub generalized_velocity: [T; N],
}

impl<T: RealField, const N: usize> FlexibleState<T, N>
{
  /// The undeformed vehicle in rigid motion: `eta = eta' = 0`.
  pub fn rigid(
    position: Vector3<T>,
    velocity: Vector3<T>,
    quaternion: Quaternion<T>,
    angular_velocity: Vector3<T>) -> Self
  {
    Self
    {
      position,
      velocity,
      quaternion,
      angular_velocity,
      generalized_displacement: [T::zero(); N],
      generalized_velocity: [T::zero(); N],
    }
  }

  /// Velocity of O in body components, `V = R^T x_O'`, m/s.
  pub fn velocity_body(&self) -> Vector3<T>
  {
    transpose_vector_product(
      &rotation_matrix(&self.quaternion),
      &self.velocity)
  }

  /// The same state with the quaternion back on the unit sphere (note §9). A
  /// quaternion that is zero or not finite has no direction to keep and becomes
  /// the identity, so check [`Self::is_finite`] first.
  pub fn with_unit_quaternion(&self) -> Self
  {
    Self { quaternion: normalized_quaternion(&self.quaternion), ..*self }
  }

  /// No component is a NaN or an infinity.
  pub fn is_finite(&self) -> bool
  {
    is_finite_vector(&self.position)
      && is_finite_vector(&self.velocity)
      && is_finite_vector(&self.angular_velocity)
      && self.quaternion.iter()
        .chain(&self.generalized_displacement)
        .chain(&self.generalized_velocity)
        .all(|component| component.is_finite())
  }
}

impl<T: RealField, const N: usize> StateVector<T> for FlexibleState<T, N>
{
  fn add_scaled(&self, factor: T, direction: &Self) -> Self
  {
    Self
    {
      position: add_scaled(&self.position, factor, &direction.position),
      velocity: add_scaled(&self.velocity, factor, &direction.velocity),
      quaternion: StateVector::add_scaled(
        &self.quaternion, factor, &direction.quaternion),
      angular_velocity: add_scaled(
        &self.angular_velocity, factor, &direction.angular_velocity),
      generalized_displacement: StateVector::add_scaled(
        &self.generalized_displacement,
        factor,
        &direction.generalized_displacement),
      generalized_velocity: StateVector::add_scaled(
        &self.generalized_velocity,
        factor,
        &direction.generalized_velocity),
    }
  }
}
