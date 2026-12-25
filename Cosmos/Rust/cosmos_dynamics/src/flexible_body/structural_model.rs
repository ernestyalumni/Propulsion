//! Linear elasticity and viscous damping in the generalized coordinates
//! (note §6.3).

use super::generalized_force::GeneralizedForce;
use super::state::FlexibleState;
use super::FlexibleBodyError;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::zero_vector;

/// How far `matrix[i][j]` and `matrix[j][i]` may differ, in machine epsilons of
/// `sqrt(|matrix[i][i] matrix[j][j]|)`. Room for the rounding of a stiffness
/// formed by quadrature, not a physical tolerance.
pub const SYMMETRY_TOLERANCE_IN_EPSILONS: f64 = 64.0;

fn is_finite_matrix<T: RealField, const N: usize>(matrix: &[[T; N]; N]) -> bool
{
  matrix.iter().flatten().all(|entry| entry.is_finite())
}

fn is_symmetric<T: RealField, const N: usize>(matrix: &[[T; N]; N]) -> bool
{
  let tolerance =
    T::from_f64(SYMMETRY_TOLERANCE_IN_EPSILONS) * T::machine_epsilon();
  (0..N).all(|i| {
    (0..i).all(|j| {
      let scale =
        (matrix[i][i] * matrix[j][j]).absolute_value().square_root();
      (matrix[i][j] - matrix[j][i]).absolute_value() <= tolerance * scale
    })
  })
}

/// `strain energy = eta^T K eta / 2` and `damping force = -C eta'`.
///
/// The shapes are a fixed basis, so `K` stays when propellant drains. It is an
/// ordinary field: a caller who wants the softening of the vehicle under axial
/// load adds the geometric stiffness (34) of the note to it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StructuralModel<T, const N: usize>
{
  /// `K_ij`, `J/([eta_i][eta_j])`. Zero for a slosh coordinate, whose spring is
  /// [`super::SloshSpring`].
  pub stiffness: [[T; N]; N],
  /// `C_ij`, `J s/([eta_i][eta_j])`.
  pub damping: [[T; N]; N],
}

impl<T: RealField, const N: usize> StructuralModel<T, N>
{
  /// Rejects matrices that are not finite or not symmetric, and a negative
  /// diagonal in the damping. A negative stiffness is allowed: an axially
  /// loaded structure can have one.
  pub fn new(
    stiffness: [[T; N]; N],
    damping: [[T; N]; N]) -> Result<Self, FlexibleBodyError>
  {
    if !is_finite_matrix(&stiffness) || !is_finite_matrix(&damping)
    {
      return Err(FlexibleBodyError::NonFiniteInput);
    }
    if !is_symmetric(&stiffness) || !is_symmetric(&damping)
    {
      return Err(FlexibleBodyError::AsymmetricMatrix);
    }
    if (0..N).any(|i| damping[i][i] < T::zero())
    {
      return Err(FlexibleBodyError::NegativeDamping);
    }
    Ok(Self { stiffness, damping })
  }

  /// Diagonal matrices from orthogonal modes: `K_ii = M_ii Omega_i^2` and
  /// `C_ii = 2 zeta_i M_ii Omega_i`, with `modal_mass` in `kg m^2/[eta_i]^2`,
  /// `frequency` in rad/s and `damping_ratio` relative to critical.
  pub fn from_modes(
    modal_mass: &[T; N],
    frequency: &[T; N],
    damping_ratio: &[T; N]) -> Result<Self, FlexibleBodyError>
  {
    let two = T::one() + T::one();
    let mut stiffness = [[T::zero(); N]; N];
    let mut damping = [[T::zero(); N]; N];
    for i in 0..N
    {
      if modal_mass[i] < T::zero()
      {
        return Err(FlexibleBodyError::NegativeMass);
      }
      if frequency[i] < T::zero()
      {
        return Err(FlexibleBodyError::NegativeFrequency);
      }
      if damping_ratio[i] < T::zero()
      {
        return Err(FlexibleBodyError::NegativeDamping);
      }
      stiffness[i][i] = modal_mass[i] * frequency[i] * frequency[i];
      damping[i][i] = two * damping_ratio[i] * modal_mass[i] * frequency[i];
    }
    Self::new(stiffness, damping)
  }

  /// `Q = -K eta - C eta'`. Internal, so it has no force and no torque.
  pub fn generalized_force(
    &self,
    state: &FlexibleState<T, N>) -> GeneralizedForce<T, N>
  {
    let mut generalized = [T::zero(); N];
    for i in 0..N
    {
      for j in 0..N
      {
        generalized[i] = generalized[i]
          - self.stiffness[i][j] * state.generalized_displacement[j]
          - self.damping[i][j] * state.generalized_velocity[j];
      }
    }
    GeneralizedForce
    {
      force: zero_vector(),
      torque: zero_vector(),
      generalized,
    }
  }

  /// `eta^T K eta / 2`, J.
  pub fn strain_energy(&self, state: &FlexibleState<T, N>) -> T
  {
    quadratic_form(&self.stiffness, &state.generalized_displacement)
      / (T::one() + T::one())
  }

  /// `eta'^T C eta'`, W: what damping takes out of the motion.
  pub fn dissipated_power(&self, state: &FlexibleState<T, N>) -> T
  {
    quadratic_form(&self.damping, &state.generalized_velocity)
  }
}

/// `x^T matrix x`.
pub(super) fn quadratic_form<T: RealField, const N: usize>(
  matrix: &[[T; N]; N],
  x: &[T; N]) -> T
{
  let mut sum = T::zero();
  for i in 0..N
  {
    for j in 0..N
    {
      sum = sum + x[i] * matrix[i][j] * x[j];
    }
  }
  sum
}
