//! The equations of motion (8), their solution, and one step in time
//! (note §3, §8, §9).

use super::generalized_force::GeneralizedForce;
use super::particle::{combination, is_finite_vector};
use super::shape_integrals::{DeformedIntegrals, ShapeIntegrals};
use super::state::FlexibleState;
use core::cell::Cell;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::cholesky::CholeskyFactorization;
use cosmos_numerical::linear_algebra::fixed_size::{
  add,
  add_scaled,
  cross,
  dot,
  hat,
  matrix_vector_product,
  quaternion_derivative,
  rotation_matrix,
  scale,
  zero_vector,
  Vector3,
};
use cosmos_numerical::ode::runge_kutta::state_vector::runge_kutta_4_step_state;

/// Margin over the rounding error in the two tests for a singular mass matrix,
/// (29) and (29a) of the note. Not physics: a pivot, or an energy, below
/// `ROUNDING_SAFETY_FACTOR (N + 6) epsilon` of what it is made of cannot be
/// told from zero.
pub const ROUNDING_SAFETY_FACTOR: f64 = 16.0;

/// Translation and rotation, three components each.
const RIGID: usize = 6;

/// The unknowns of the equations of motion, in body components.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlexibleAcceleration<T, const N: usize>
{
  /// `a_O`, the inertial acceleration of O, m/s^2. It includes gravity.
  pub linear: Vector3<T>,
  /// `omega'`, rad/s^2.
  pub angular: Vector3<T>,
  /// `eta''`, `[eta_i]/s^2`.
  pub generalized: [T; N],
}

impl<T: RealField, const N: usize> FlexibleAcceleration<T, N>
{
  pub fn is_finite(&self) -> bool
  {
    is_finite_vector(&self.linear)
      && is_finite_vector(&self.angular)
      && self.generalized.iter().all(|value| value.is_finite())
  }
}

/// The mass matrix of (8), factored as in (27): the modes are eliminated
/// first, and what is left is the 6 x 6 inertia of the rigid motion with every
/// mode free to give way.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MassMatrixFactorization<T: RealField, const N: usize>
{
  /// `M = L L^T`.
  modal: CholeskyFactorization<T, N>,
  /// `Y^T = B L^-T`: row `a` belongs to rigid direction `a`.
  coupling: [[T; N]; RIGID],
  /// The Schur complement `A - Y^T Y`.
  reduced: CholeskyFactorization<T, RIGID>,
  /// Size of the terms behind the diagonal of `A`: `m` three times, kg, then
  /// `J0_aa + J_aa`, kg m^2.
  rigid_magnitude: [T; RIGID],
  /// Diagonal of `M`, `kg m^2/[eta_i]^2`.
  modal_diagonal: [T; N],
}

/// The fraction of a sum that rounding can produce: `16 (N + 6) epsilon`.
fn rounding_tolerance<T: RealField, const N: usize>() -> T
{
  T::from_f64(ROUNDING_SAFETY_FACTOR * (N + RIGID) as f64)
    * T::machine_epsilon()
}

/// `[m 1, -hat(s); hat(s), J]`.
fn rigid_block<T: RealField, const N: usize>(
  deformed: &DeformedIntegrals<T, N>) -> [[T; RIGID]; RIGID]
{
  let moment = hat(&deformed.first_moment);
  core::array::from_fn(|a| {
    core::array::from_fn(|b| {
      match (a < 3, b < 3)
      {
        (true, true) => if a == b { deformed.mass } else { T::zero() },
        (true, false) => -moment[a][b - 3],
        (false, true) => moment[a - 3][b],
        (false, false) => deformed.inertia[a - 3][b - 3],
      }
    })
  })
}

/// Every pivot stands clear of the rounding error of its diagonal entry, whose
/// terms have the size `magnitude`. A NaN pivot fails the comparison.
fn pivots_are_resolved<T: RealField, const M: usize>(
  factorization: &CholeskyFactorization<T, M>,
  magnitude: &[T; M],
  tolerance: T) -> bool
{
  (0..M).all(|j| {
    let root = factorization.lower()[j][j];
    root * root > tolerance * magnitude[j]
  })
}

impl<T: RealField, const N: usize> MassMatrixFactorization<T, N>
{
  /// `None` when a pivot cannot be told from zero, (29): a shape repeats a
  /// rigid motion, a coordinate moves no mass, or all mass lies on one line
  /// (note §8). [`Self::solve`] catches the few singular matrices that pass.
  pub fn factorize(
    integrals: &ShapeIntegrals<T, N>,
    deformed: &DeformedIntegrals<T, N>) -> Option<Self>
  {
    let tolerance = rounding_tolerance::<T, N>();
    let modal_diagonal: [T; N] =
      core::array::from_fn(|j| integrals.modal_mass[j][j]);

    let modal =
      CholeskyFactorization::factorize(&integrals.modal_mass).ok()?;
    if !pivots_are_resolved(&modal, &modal_diagonal, tolerance)
    {
      return None;
    }

    let coupling: [[T; N]; RIGID] = core::array::from_fn(|a| {
      modal.solve_lower(&core::array::from_fn(|i| {
        if a < 3
        {
          integrals.translation_coupling[i][a]
        }
        else
        {
          deformed.rotation_coupling[i][a - 3]
        }
      }))
    });

    let rigid = rigid_block(deformed);
    // The shape can cancel an inertia that was there without it, but not the
    // rounding of its terms.
    let rigid_magnitude: [T; RIGID] = core::array::from_fn(|a| {
      if a < 3
      {
        rigid[a][a]
      }
      else
      {
        rigid[a][a] + integrals.inertia[a - 3][a - 3]
      }
    });
    let mut schur_complement = rigid;
    for a in 0..RIGID
    {
      for b in 0..RIGID
      {
        for i in 0..N
        {
          schur_complement[a][b] =
            schur_complement[a][b] - coupling[a][i] * coupling[b][i];
        }
      }
    }
    let reduced = CholeskyFactorization::factorize(&schur_complement).ok()?;
    if !pivots_are_resolved(&reduced, &rigid_magnitude, tolerance)
    {
      return None;
    }

    Some(Self { modal, coupling, reduced, rigid_magnitude, modal_diagonal })
  }

  /// The motion `(a_O, omega', eta'')` that a right side of (8) produces:
  /// equation (28). The same map takes an impulse to a jump in velocity.
  ///
  /// `None` when the answer is not finite, and when it consists of components
  /// that cancel to within rounding, (29a): then a motion that moves no mass
  /// dominates it, and the matrix was singular after all.
  pub fn solve(
    &self,
    right_side: &GeneralizedForce<T, N>) -> Option<FlexibleAcceleration<T, N>>
  {
    let modal_part = self.modal.solve_lower(&right_side.generalized);
    let rigid_side: [T; RIGID] = core::array::from_fn(|a| {
      let mut side =
        if a < 3 { right_side.force[a] } else { right_side.torque[a - 3] };
      for i in 0..N
      {
        side = side - self.coupling[a][i] * modal_part[i];
      }
      side
    });
    let rigid = self.reduced.solve(&rigid_side);
    let generalized = self.modal.solve_upper(&core::array::from_fn(|i| {
      let mut side = modal_part[i];
      for a in 0..RIGID
      {
        side = side - self.coupling[a][i] * rigid[a];
      }
      side
    }));
    let motion = FlexibleAcceleration
    {
      linear: [rigid[0], rigid[1], rigid[2]],
      angular: [rigid[3], rigid[4], rigid[5]],
      generalized,
    };
    (motion.is_finite() && self.is_resolved(&motion, right_side))
      .then_some(motion)
  }

  /// `u . r >= 16 (N + 6) epsilon sum_a D_a u_a^2` for the solution `u` of the
  /// right side `r` and the size `D` of the terms on the diagonal of the mass
  /// matrix. The left side is `u^T (mass matrix) u`, twice the energy of the
  /// motion `u`; the sum is about what its components would have one by one.
  fn is_resolved(
    &self,
    motion: &FlexibleAcceleration<T, N>,
    right_side: &GeneralizedForce<T, N>) -> bool
  {
    let mut together = dot(&motion.linear, &right_side.force)
      + dot(&motion.angular, &right_side.torque);
    let mut one_by_one = T::zero();
    for a in 0..3
    {
      one_by_one = one_by_one
        + self.rigid_magnitude[a] * motion.linear[a] * motion.linear[a]
        + self.rigid_magnitude[a + 3] * motion.angular[a] * motion.angular[a];
    }
    for i in 0..N
    {
      let rate = motion.generalized[i];
      together = together + rate * right_side.generalized[i];
      one_by_one = one_by_one + self.modal_diagonal[i] * rate * rate;
    }
    together >= rounding_tolerance::<T, N>() * one_by_one
  }
}

/// The centrifugal and Coriolis terms on the right side of (8), for the shape
/// and the rates in `state`.
pub fn inertial_force<T: RealField, const N: usize>(
  integrals: &ShapeIntegrals<T, N>,
  deformed: &DeformedIntegrals<T, N>,
  state: &FlexibleState<T, N>) -> GeneralizedForce<T, N>
{
  let two = T::one() + T::one();
  let half = T::one() / two;
  let omega = &state.angular_velocity;
  let rates = &state.generalized_velocity;

  // omega x (omega x s) + 2 omega x (S eta').
  let centripetal = cross(omega, &deformed.first_moment);
  let relative = combination(&integrals.translation_coupling, rates);
  let force = scale(
    &cross(omega, &add_scaled(&centripetal, two, &relative)), -T::one());

  // (dJ/d eta_i) omega, which both remaining rows need.
  let derivative_products: [Vector3<T>; N] = core::array::from_fn(|i| {
    matrix_vector_product(&deformed.inertia_derivative[i], omega)
  });

  // omega x (J omega + H eta') + (sum_i eta_i' dJ/d eta_i) omega.
  let angular_momentum = add(
    &matrix_vector_product(&deformed.inertia, omega),
    &combination(&deformed.rotation_coupling, rates));
  let torque = scale(
    &add(
      &cross(omega, &angular_momentum),
      &combination(&derivative_products, rates)),
    -T::one());

  // omega^T (dJ/d eta_i) omega / 2 - 2 omega . sum_j G_ji eta_j'.
  let generalized = core::array::from_fn(|i| {
    let mut gyroscopic = zero_vector();
    for j in 0..N
    {
      gyroscopic = add_scaled(
        &gyroscopic, rates[j], &integrals.gyroscopic_coupling[j][i]);
    }
    half * dot(omega, &derivative_products[i]) - two * dot(omega, &gyroscopic)
  });

  GeneralizedForce { force, torque, generalized }
}

/// Solve (8) for the motion under `applied`, the sum of every load: external
/// forces, structure, slosh springs and internal flow.
///
/// `None` when the mass matrix is singular, see
/// [`MassMatrixFactorization::factorize`] and
/// [`MassMatrixFactorization::solve`], or when an input is not finite. The
/// result never holds a NaN.
pub fn accelerations<T: RealField, const N: usize>(
  integrals: &ShapeIntegrals<T, N>,
  state: &FlexibleState<T, N>,
  applied: &GeneralizedForce<T, N>) -> Option<FlexibleAcceleration<T, N>>
{
  let deformed = integrals.at(&state.generalized_displacement);
  let mass_matrix = MassMatrixFactorization::factorize(integrals, &deformed)?;
  let right_side = applied.add(&inertial_force(integrals, &deformed, state));
  mass_matrix.solve(&right_side)
}

/// The time derivative of the state (note §9), as a state.
pub fn state_derivative<T: RealField, const N: usize>(
  state: &FlexibleState<T, N>,
  acceleration: &FlexibleAcceleration<T, N>) -> FlexibleState<T, N>
{
  FlexibleState
  {
    position: state.velocity,
    velocity: matrix_vector_product(
      &rotation_matrix(&state.quaternion),
      &acceleration.linear),
    quaternion: quaternion_derivative(
      &state.quaternion, &state.angular_velocity),
    angular_velocity: acceleration.angular,
    generalized_displacement: state.generalized_velocity,
    generalized_velocity: acceleration.generalized,
  }
}

/// One step of classical RK4 from `time` to `time + step`, then the projection
/// of the quaternion on the unit sphere.
///
/// `acceleration_at(t, state)` forms the loads and calls [`accelerations`].
/// `None` if any of the four stages has no acceleration, or if the new state is
/// not finite.
///
/// Stable while `step` times the highest free frequency stays below `2 sqrt 2`.
pub fn runge_kutta_4_step<T, F, const N: usize>(
  acceleration_at: &F,
  time: T,
  state: &FlexibleState<T, N>,
  step: T) -> Option<FlexibleState<T, N>>
where
  T: RealField,
  F: Fn(T, &FlexibleState<T, N>) -> Option<FlexibleAcceleration<T, N>>,
{
  let every_stage_succeeded = Cell::new(true);
  let derivative = |t: T, y: &FlexibleState<T, N>| {
    let acceleration = acceleration_at(t, y).unwrap_or_else(|| {
      every_stage_succeeded.set(false);
      FlexibleAcceleration
      {
        linear: zero_vector(),
        angular: zero_vector(),
        generalized: [T::zero(); N],
      }
    });
    state_derivative(y, &acceleration)
  };
  let next = runge_kutta_4_step_state(&derivative, time, state, step);
  (every_stage_succeeded.get() && next.is_finite())
    .then(|| next.with_unit_quaternion())
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::flexible_body::{kinetic_energy, MassParticle};

  /// `u^T A u` is twice the kinetic energy of the rigid motion
  /// `u = (V, omega)`. The factorization reads the lower triangle only, so
  /// nothing but this test sees the entries above the diagonal.
  #[test]
  fn rigid_block_is_symmetric_and_holds_the_kinetic_energy()
  {
    let particle = |mass, position| {
      MassParticle::<f64, 1> { mass, position, mode_shapes: [[0.0; 3]] }
    };
    let integrals = ShapeIntegrals::from_particles(&[
      particle(2.0, [1.0, -0.5, 0.25]),
      particle(3.0, [-0.75, 0.5, 2.0]),
      particle(1.5, [0.5, 1.25, -1.0]),
    ]);
    let block = rigid_block(&integrals.at(&[0.0]));
    for a in 0..RIGID
    {
      for b in 0..RIGID
      {
        assert_eq!(block[a][b], block[b][a], "entry ({a}, {b})");
      }
    }

    // Row by row, so that each triangle is used by itself.
    let u = [0.5, -1.0, 2.0, 0.75, 0.25, -1.5];
    let state = FlexibleState::<f64, 1>::rigid(
      [0.0; 3], [u[0], u[1], u[2]], [1.0, 0.0, 0.0, 0.0], [u[3], u[4], u[5]]);
    let twice_energy = 2.0 * kinetic_energy(&integrals, &state);
    for upper in [true, false]
    {
      let mut sum = 0.0;
      for a in 0..RIGID
      {
        sum += block[a][a] * u[a] * u[a];
        for b in 0..a
        {
          let entry = if upper { block[b][a] } else { block[a][b] };
          sum += 2.0 * entry * u[a] * u[b];
        }
      }
      assert!((sum - twice_energy).abs() < 1.0e-13, "{sum} {twice_energy}");
    }
  }
}
