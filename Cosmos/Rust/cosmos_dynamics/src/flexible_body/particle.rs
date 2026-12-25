//! Points of the structure, with and without mass (note §1, §2).

use super::state::FlexibleState;
use super::FlexibleBodyError;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add,
  add_scaled,
  cross,
  matrix_vector_product,
  rotation_matrix,
  Vector3,
};

/// `sum_i amplitudes[i] vectors[i]`.
pub(super) fn combination<T: RealField, const N: usize>(
  vectors: &[Vector3<T>; N],
  amplitudes: &[T; N]) -> Vector3<T>
{
  let mut sum = [T::zero(); 3];
  for i in 0..N
  {
    sum = add_scaled(&sum, amplitudes[i], &vectors[i]);
  }
  sum
}

pub(super) fn is_finite_vector<T: RealField>(vector: &Vector3<T>) -> bool
{
  vector.iter().all(|component| component.is_finite())
}

/// A point of the structure: where it stands in the undeformed vehicle, and
/// where each shape moves it. Loads, engines, sensors and feed lines attach to
/// body points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyPoint<T, const N: usize>
{
  /// Undeformed position `rho` from O, m.
  pub position: Vector3<T>,
  /// Displacement per unit of generalized displacement `i`, `m/[eta_i]`.
  pub mode_shapes: [Vector3<T>; N],
}

impl<T: RealField, const N: usize> BodyPoint<T, N>
{
  pub fn new(
    position: Vector3<T>,
    mode_shapes: [Vector3<T>; N]) -> Result<Self, FlexibleBodyError>
  {
    if !is_finite_vector(&position)
      || !mode_shapes.iter().all(is_finite_vector)
    {
      return Err(FlexibleBodyError::NonFiniteInput);
    }
    Ok(Self { position, mode_shapes })
  }

  /// Present position `p = rho + Phi eta` from O, m: equation (1).
  pub fn displaced_position(
    &self,
    generalized_displacement: &[T; N]) -> Vector3<T>
  {
    add(
      &self.position,
      &combination(&self.mode_shapes, generalized_displacement))
  }

  /// `omega x p + Phi eta'`, m/s: the velocity (2) without that of O.
  pub fn relative_velocity(&self, state: &FlexibleState<T, N>) -> Vector3<T>
  {
    let position = self.displaced_position(&state.generalized_displacement);
    add(
      &cross(&state.angular_velocity, &position),
      &combination(&self.mode_shapes, &state.generalized_velocity))
  }

  /// `x_O + R p`, m, inertial components.
  pub fn inertial_position(&self, state: &FlexibleState<T, N>) -> Vector3<T>
  {
    let position = self.displaced_position(&state.generalized_displacement);
    add(
      &state.position,
      &matrix_vector_product(&rotation_matrix(&state.quaternion), &position))
  }

  /// Velocity relative to I, m/s, inertial components.
  pub fn inertial_velocity(&self, state: &FlexibleState<T, N>) -> Vector3<T>
  {
    add(
      &state.velocity,
      &matrix_vector_product(
        &rotation_matrix(&state.quaternion),
        &self.relative_velocity(state)))
  }
}

/// A point mass that follows the body frame and the shapes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MassParticle<T, const N: usize>
{
  /// kg.
  pub mass: T,
  /// Undeformed position `rho` from O, m.
  pub position: Vector3<T>,
  /// Displacement per unit of generalized displacement `i`, `m/[eta_i]`.
  pub mode_shapes: [Vector3<T>; N],
}

impl<T: RealField, const N: usize> MassParticle<T, N>
{
  /// Zero mass is allowed: an empty tank keeps its particles.
  pub fn new(
    mass: T,
    point: &BodyPoint<T, N>) -> Result<Self, FlexibleBodyError>
  {
    let BodyPoint { position, mode_shapes } =
      BodyPoint::new(point.position, point.mode_shapes)?;
    if !mass.is_finite()
    {
      return Err(FlexibleBodyError::NonFiniteInput);
    }
    if mass < T::zero()
    {
      return Err(FlexibleBodyError::NegativeMass);
    }
    Ok(Self { mass, position, mode_shapes })
  }

  /// The point of the structure the mass is attached to.
  pub fn point(&self) -> BodyPoint<T, N>
  {
    BodyPoint { position: self.position, mode_shapes: self.mode_shapes }
  }
}
