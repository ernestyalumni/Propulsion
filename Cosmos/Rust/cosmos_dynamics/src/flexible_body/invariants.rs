//! Momentum, angular momentum and energy (note §5). Without loads, damping and
//! mass flow all three stay constant at any amplitude.

use super::particle::combination;
use super::shape_integrals::ShapeIntegrals;
use super::state::FlexibleState;
use super::structural_model::quadratic_form;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add,
  cross,
  dot,
  matrix_vector_product,
  rotation_matrix,
  scale,
  Vector3,
};

/// `omega x s + S eta'`, kg m/s: the momentum relative to O, body components.
fn relative_momentum<T: RealField, const N: usize>(
  integrals: &ShapeIntegrals<T, N>,
  state: &FlexibleState<T, N>) -> Vector3<T>
{
  add(
    &cross(
      &state.angular_velocity,
      &integrals.first_moment_at(&state.generalized_displacement)),
    &combination(
      &integrals.translation_coupling,
      &state.generalized_velocity))
}

/// `P`, equation (12), kg m/s, inertial components.
pub fn linear_momentum<T: RealField, const N: usize>(
  integrals: &ShapeIntegrals<T, N>,
  state: &FlexibleState<T, N>) -> Vector3<T>
{
  add(
    &scale(&state.velocity, integrals.mass),
    &matrix_vector_product(
      &rotation_matrix(&state.quaternion),
      &relative_momentum(integrals, state)))
}

/// `L` about the origin of the inertial frame, equation (13), kg m^2/s,
/// inertial components.
pub fn angular_momentum<T: RealField, const N: usize>(
  integrals: &ShapeIntegrals<T, N>,
  state: &FlexibleState<T, N>) -> Vector3<T>
{
  let deformed = integrals.at(&state.generalized_displacement);
  let about_origin = add(
    &cross(&deformed.first_moment, &state.velocity_body()),
    &add(
      &matrix_vector_product(&deformed.inertia, &state.angular_velocity),
      &combination(&deformed.rotation_coupling, &state.generalized_velocity)));
  add(
    &cross(&state.position, &linear_momentum(integrals, state)),
    &matrix_vector_product(
      &rotation_matrix(&state.quaternion),
      &about_origin))
}

/// Kinetic energy relative to I, equation (9), J.
pub fn kinetic_energy<T: RealField, const N: usize>(
  integrals: &ShapeIntegrals<T, N>,
  state: &FlexibleState<T, N>) -> T
{
  let half = T::one() / (T::one() + T::one());
  let deformed = integrals.at(&state.generalized_displacement);
  let velocity = state.velocity_body();
  let omega = &state.angular_velocity;
  let rates = &state.generalized_velocity;

  let translation = half * integrals.mass * dot(&velocity, &velocity)
    + dot(&velocity, &relative_momentum(integrals, state));
  let rotation =
    half * dot(omega, &matrix_vector_product(&deformed.inertia, omega))
      + dot(omega, &combination(&deformed.rotation_coupling, rates));
  translation + rotation + half * quadratic_form(&integrals.modal_mass, rates)
}

/// `-m g . x_O - (R^T g) . s`, J: the energy in a uniform field, zero when the
/// centre of mass is at the origin of the inertial frame.
pub fn gravitational_energy<T: RealField, const N: usize>(
  integrals: &ShapeIntegrals<T, N>,
  state: &FlexibleState<T, N>,
  gravity_inertial: &Vector3<T>) -> T
{
  let first_moment = add(
    &scale(&state.position, integrals.mass),
    &matrix_vector_product(
      &rotation_matrix(&state.quaternion),
      &integrals.first_moment_at(&state.generalized_displacement)));
  -dot(gravity_inertial, &first_moment)
}
