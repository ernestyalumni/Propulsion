//! Loads on the vehicle: a force, a torque about O and one generalized force
//! per coordinate (note §6).

use super::particle::BodyPoint;
use super::shape_integrals::ShapeIntegrals;
use super::state::FlexibleState;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add,
  cross,
  dot,
  rotation_matrix,
  scale,
  transpose_vector_product,
  zero_vector,
  Vector3,
};

/// The load `(F, T, Q)` whose power on the motion `(V, omega, eta')` is
/// `F . V + T . omega + Q . eta'`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeneralizedForce<T, const N: usize>
{
  /// Body components, N.
  pub force: Vector3<T>,
  /// About O, body components, N m.
  pub torque: Vector3<T>,
  /// `Q_i`, `J/[eta_i]`.
  pub generalized: [T; N],
}

impl<T: RealField, const N: usize> GeneralizedForce<T, N>
{
  pub fn zero() -> Self
  {
    Self
    {
      force: zero_vector(),
      torque: zero_vector(),
      generalized: [T::zero(); N],
    }
  }

  /// Both loads together.
  pub fn add(&self, other: &Self) -> Self
  {
    Self
    {
      force: add(&self.force, &other.force),
      torque: add(&self.torque, &other.torque),
      generalized: core::array::from_fn(|i| {
        self.generalized[i] + other.generalized[i]
      }),
    }
  }

  /// A force `f` (body components, N) at a point of the structure:
  /// `(f, p x f, Phi_i . f)` with `p` the present position, equation (15).
  ///
  /// `f` is the force in its present direction. A thrust turns with the
  /// structure it is mounted on, so its direction must already contain the
  /// local rotation of the structure and the gimbal rotation.
  pub fn point_force(
    force: &Vector3<T>,
    point: &BodyPoint<T, N>,
    state: &FlexibleState<T, N>) -> Self
  {
    let position = point.displaced_position(&state.generalized_displacement);
    Self
    {
      force: *force,
      torque: cross(&position, force),
      generalized: core::array::from_fn(|i| dot(&point.mode_shapes[i], force)),
    }
  }

  /// The weight in a uniform field: `(m g, s x g, S_i . g)`, note §6.2.
  /// `gravity_inertial` is the acceleration in inertial components, m/s^2.
  pub fn uniform_gravity(
    integrals: &ShapeIntegrals<T, N>,
    state: &FlexibleState<T, N>,
    gravity_inertial: &Vector3<T>) -> Self
  {
    let gravity = transpose_vector_product(
      &rotation_matrix(&state.quaternion),
      gravity_inertial);
    let first_moment =
      integrals.first_moment_at(&state.generalized_displacement);
    Self
    {
      force: scale(&gravity, integrals.mass),
      torque: cross(&first_moment, &gravity),
      generalized: core::array::from_fn(|i| {
        dot(&integrals.translation_coupling[i], &gravity)
      }),
    }
  }

  /// `F . V + T . omega + Q . eta'`, W: the rate (14) at which this load does
  /// work.
  pub fn power(&self, state: &FlexibleState<T, N>) -> T
  {
    let mut power = dot(&self.force, &state.velocity_body())
      + dot(&self.torque, &state.angular_velocity);
    for i in 0..N
    {
      power = power + self.generalized[i] * state.generalized_velocity[i];
    }
    power
  }
}
