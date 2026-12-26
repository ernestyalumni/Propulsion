//! The eigenproblem without its rigid motions (note, section 6).

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::dense_matrix::DenseMatrix;
use cosmos_numerical::linear_algebra::symmetric_eigen::{
  generalized_symmetric_eigen_decomposition, SymmetricEigenDecomposition,
  SymmetricEigenError,
};

use super::StructuralModesError;

/// Largest relative error of a squared frequency or of a load factor that
/// rounding may leave, by the estimate (49).
const LARGEST_ROUND_OFF: f64 = 1.0e-3;

/// A motion without strain, and one value that is zero only when it is absent.
pub(super) struct RigidMotion<T: RealField>
{
  pub values: Vec<T>,
  pub suppressed: usize,
}

/// The lowest elastic modes, ascending.
pub(super) struct ElasticModes<T: RealField>
{
  /// rad/s.
  pub angular_frequencies: Vec<T>,
  /// All nodal and internal values of each mode, at unit modal mass.
  pub shapes: Vec<Vec<T>>,
}

fn dot<T: RealField>(a: &[T], b: &[T]) -> T
{
  a.iter().zip(b).fold(T::zero(), |sum, (&x, &y)| sum + x * y)
}

fn add_multiple<T: RealField>(target: &mut [T], factor: T, source: &[T])
{
  for (entry, &x) in target.iter_mut().zip(source)
  {
    *entry = *entry + factor * x;
  }
}

/// `work q = mu stiffness q` in the values that stay, equations (38) and (44).
struct ReducedProblem<T: RealField>
{
  /// Places of the values that stay.
  kept: Vec<usize>,
  stiffness: DenseMatrix<T>,
  /// Sum of the magnitudes of what was added up to form `work`.
  work_magnitude: DenseMatrix<T>,
  decomposition: SymmetricEigenDecomposition<T>,
}

impl<T: RealField> ReducedProblem<T>
{
  /// `work = matrix - sum_k weight_k vector_k vector_k^T`. The eigenvalues
  /// ascend. The reduced stiffness must be positive definite.
  fn solve(
    stiffness: &DenseMatrix<T>,
    matrix: &DenseMatrix<T>,
    subtracted: &[(T, &[T])],
    kept: Vec<usize>) -> Result<Self, StructuralModesError>
  {
    let size = kept.len();
    let mut reduced_stiffness = DenseMatrix::zeros(size, size);
    let mut work = DenseMatrix::zeros(size, size);
    let mut work_magnitude = DenseMatrix::zeros(size, size);
    for (row, &i) in kept.iter().enumerate()
    {
      for (column, &j) in kept.iter().enumerate()
      {
        reduced_stiffness.set(row, column, stiffness.get(i, j));
        work.set(row, column, matrix.get(i, j));
        work_magnitude.set(row, column, matrix.get(i, j).absolute_value());
        for &(weight, vector) in subtracted
        {
          let term = weight * (vector[i] * vector[j]);
          work.add_to(row, column, -term);
          work_magnitude.add_to(row, column, term.absolute_value());
        }
      }
    }
    let decomposition =
      generalized_symmetric_eigen_decomposition(&work, &reduced_stiffness)
        .map_err(|error| match error
        {
          SymmetricEigenError::MassNotPositiveDefinite(_) =>
            StructuralModesError::StiffnessNotPositiveDefinite,
          _ => StructuralModesError::EigenvaluesNotFound,
        })?;
    Ok(Self
    {
      kept,
      stiffness: reduced_stiffness,
      work_magnitude,
      decomposition,
    })
  }

  /// The eigenvalue in place `order` from the largest one, if it is positive.
  /// Below `size epsilon` times the largest it is the solver's rounding error.
  fn positive_eigenvalue(&self, order: usize) -> Option<T>
  {
    let values = &self.decomposition.values;
    let zero = T::from_f64(values.len() as f64) * T::machine_epsilon()
      * self.largest_magnitude();
    let value = values[values.len() - 1 - order];
    if value > zero { Some(value) } else { None }
  }

  fn largest_magnitude(&self) -> T
  {
    self.decomposition.values.iter()
      .fold(T::zero(), |largest, x| largest.maximum(x.absolute_value()))
  }

  /// Refuses the eigenvector in place `order` if rounding of the two matrices
  /// may have changed its eigenvalue by more than [`LARGEST_ROUND_OFF`] of
  /// itself, equation (49).
  fn check_round_off(&self, order: usize) -> Result<(), StructuralModesError>
  {
    let column = self.kept.len() - 1 - order;
    let eigenvalue = self.decomposition.values[column];
    let mut squares = T::zero();
    for i in 0..self.kept.len()
    {
      let x = self.decomposition.vectors.get(i, column);
      for j in 0..self.kept.len()
      {
        let product = x * self.decomposition.vectors.get(j, column);
        let strain = product * self.stiffness.get(i, j);
        let work = product * self.work_magnitude.get(i, j) / eigenvalue;
        squares = squares + strain * strain + work * work;
      }
    }
    let round_off = T::machine_epsilon() * squares.square_root();
    if round_off <= T::from_f64(LARGEST_ROUND_OFF)
    {
      Ok(())
    }
    else
    {
      Err(StructuralModesError::LostToRoundOff)
    }
  }

  /// All values of the eigenvector in place `order`, the others zero.
  fn vector(&self, order: usize, size: usize) -> Vec<T>
  {
    let mut vector = vec![T::zero(); size];
    for (row, &i) in self.kept.iter().enumerate()
    {
      vector[i] =
        self.decomposition.vectors.get(row, self.kept.len() - 1 - order);
    }
    vector
  }
}

/// The `count` lowest modes of `stiffness q = lambda mass q` that are not
/// rigid, equations (36) to (38). Values in `supported` are zero. Nothing is
/// solved when no mode is wanted.
pub(super) fn lowest_elastic_modes<T: RealField>(
  stiffness: &DenseMatrix<T>,
  mass: &DenseMatrix<T>,
  supported: &[usize],
  rigid_motions: Vec<RigidMotion<T>>,
  count: usize) -> Result<ElasticModes<T>, StructuralModesError>
{
  let mut angular_frequencies = Vec::with_capacity(count);
  let mut shapes = Vec::with_capacity(count);
  if count == 0
  {
    return Ok(ElasticModes { angular_frequencies, shapes });
  }
  let size = stiffness.rows();
  let kept: Vec<usize> = (0..size)
    .filter(|i| !supported.contains(i)
      && rigid_motions.iter().all(|motion| motion.suppressed != *i))
    .collect();
  if count > kept.len()
  {
    return Err(StructuralModesError::TooManyModes);
  }

  // Orthonormal rigid motions and their momenta M r, by Gram-Schmidt twice.
  let mut motions: Vec<Vec<T>> = Vec::new();
  let mut momenta: Vec<Vec<T>> = Vec::new();
  for motion in rigid_motions
  {
    let mut values = motion.values;
    for _ in 0..2
    {
      for (other, momentum) in motions.iter().zip(&momenta)
      {
        let component = dot(momentum, &values);
        add_multiple(&mut values, -component, other);
      }
      let norm = dot(&values, &mass.multiply_vector(&values)).square_root();
      if !(norm > T::zero())
      {
        // Nothing has inertia in this motion, for example a shaft of J = 0.
        return Err(StructuralModesError::TooManyModes);
      }
      values.iter_mut().for_each(|x| *x = *x / norm);
    }
    momenta.push(mass.multiply_vector(&values));
    motions.push(values);
  }

  let subtracted: Vec<(T, &[T])> = momenta.iter()
    .map(|momentum| (T::one(), momentum.as_slice()))
    .collect();
  let problem = ReducedProblem::solve(stiffness, mass, &subtracted, kept)?;
  for mode in 0..count
  {
    let inverse_eigenvalue = problem.positive_eigenvalue(mode)
      .ok_or(StructuralModesError::TooManyModes)?;
    problem.check_round_off(mode)?;
    let mut shape = problem.vector(mode, size);
    for _ in 0..2
    {
      for (motion, momentum) in motions.iter().zip(&momenta)
      {
        let component = dot(momentum, &shape);
        add_multiple(&mut shape, -component, motion);
      }
    }
    let norm = dot(&shape, &mass.multiply_vector(&shape)).square_root();
    let factor = sign_from_aft_end(&shape) / norm;
    shape.iter_mut().for_each(|x| *x = *x * factor);
    angular_frequencies.push(T::one() / inverse_eigenvalue.square_root());
    shapes.push(shape);
  }
  Ok(ElasticModes { angular_frequencies, shapes })
}

/// The sign that makes the first value from the aft end positive, among those
/// that are not rounding error.
fn sign_from_aft_end<T: RealField>(shape: &[T]) -> T
{
  let largest = shape.iter()
    .fold(T::zero(), |largest, x| largest.maximum(x.absolute_value()));
  let significant = T::machine_epsilon().square_root() * largest;
  match shape.iter().find(|x| x.absolute_value() > significant)
  {
    Some(&x) if x < T::zero() => -T::one(),
    _ => T::one(),
  }
}

/// The smallest positive `f` with `stiffness q = f load q` for a `q` that is
/// not rigid, equation (44); `None` if there is none.
///
/// `translation` is the value to suppress because a uniform displacement
/// strains nothing and does no work; `rotation` is the rigid rotation, if the
/// supports allow it.
pub(super) fn smallest_load_factor<T: RealField>(
  stiffness: &DenseMatrix<T>,
  load: &DenseMatrix<T>,
  supported: &[usize],
  translation: Option<usize>,
  rotation: Option<RigidMotion<T>>) -> Result<Option<T>, StructuralModesError>
{
  if !(load.maximum_absolute_entry() > T::zero())
  {
    return Ok(None);
  }
  let size = stiffness.rows();
  let kept: Vec<usize> = (0..size)
    .filter(|i| !supported.contains(i) && translation != Some(*i)
      && rotation.as_ref().is_none_or(|motion| motion.suppressed != *i))
    .collect();
  let moment: Vec<T>;
  let mut subtracted: Vec<(T, &[T])> = Vec::new();
  if let Some(motion) = &rotation
  {
    moment = load.multiply_vector(&motion.values);
    let product = dot(&motion.values, &moment);
    let scale = motion.values.iter().zip(&moment)
      .fold(T::zero(), |sum, (&x, &y)| sum + (x * y).absolute_value());
    let tolerance =
      T::from_f64(size as f64) * T::machine_epsilon() * scale;
    if !(product.absolute_value() > tolerance)
    {
      return Err(StructuralModesError::LoadWithoutNetCompression);
    }
    subtracted.push((T::one() / product, &moment));
  }
  let problem = ReducedProblem::solve(stiffness, load, &subtracted, kept)?;
  match problem.positive_eigenvalue(0)
  {
    None => Ok(None),
    Some(eigenvalue) => match problem.check_round_off(0)
    {
      Ok(()) => Ok(Some(T::one() / eigenvalue)),
      // Rounding, in a beam that is pulled: note, section 9.3.
      Err(_) if eigenvalue < T::machine_epsilon().square_root()
        * problem.largest_magnitude() => Ok(None),
      Err(error) => Err(error),
    },
  }
}
