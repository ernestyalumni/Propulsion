//! The eigenproblem without its rigid motions (note, section 6).

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::dense_matrix::DenseMatrix;
use cosmos_numerical::linear_algebra::symmetric_eigen::{
  generalized_symmetric_eigen_decomposition, SymmetricEigenDecomposition,
  SymmetricEigenError,
};

use super::StructuralModesError;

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

/// `matrix - sum_j vectors_j vectors_j^T`, rows and columns `kept` only.
fn reduced<T: RealField>(
  matrix: &DenseMatrix<T>,
  vectors: &[Vec<T>],
  kept: &[usize]) -> DenseMatrix<T>
{
  let mut result = DenseMatrix::zeros(kept.len(), kept.len());
  for (row, &i) in kept.iter().enumerate()
  {
    for (column, &j) in kept.iter().enumerate()
    {
      let entry = vectors.iter()
        .fold(matrix.get(i, j), |entry, vector| entry - vector[i] * vector[j]);
      result.set(row, column, entry);
    }
  }
  result
}

/// Solves `W q = mu K q` for all `mu`, `K` positive definite.
fn inverse_eigenproblem<T: RealField>(
  work: &DenseMatrix<T>,
  stiffness: &DenseMatrix<T>)
  -> Result<SymmetricEigenDecomposition<T>, StructuralModesError>
{
  generalized_symmetric_eigen_decomposition(work, stiffness)
    .map_err(|error| match error
    {
      SymmetricEigenError::MassNotPositiveDefinite(_) =>
        StructuralModesError::StiffnessNotPositiveDefinite,
      _ => StructuralModesError::EigenvaluesNotFound,
    })
}

/// Below this an eigenvalue is the rounding error of the largest one.
fn round_off<T: RealField>(values: &[T]) -> T
{
  let largest = values.iter()
    .fold(T::zero(), |largest, x| largest.maximum(x.absolute_value()));
  T::from_f64(values.len() as f64) * T::machine_epsilon() * largest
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
  let size = stiffness.rows();
  let kept: Vec<usize> = (0..size)
    .filter(|i| !supported.contains(i)
      && rigid_motions.iter().all(|motion| motion.suppressed != *i))
    .collect();
  if count == 0
  {
    return Ok(ElasticModes
    {
      angular_frequencies: Vec::new(),
      shapes: Vec::new(),
    });
  }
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

  let decomposition = inverse_eigenproblem(
    &reduced(mass, &momenta, &kept), &reduced(stiffness, &[], &kept))?;
  let smallest = round_off(&decomposition.values);
  let mut angular_frequencies = Vec::with_capacity(count);
  let mut shapes = Vec::with_capacity(count);
  for mode in 0..count
  {
    let column = kept.len() - 1 - mode;
    let inverse_eigenvalue = decomposition.values[column];
    if !(inverse_eigenvalue > smallest)
    {
      return Err(StructuralModesError::TooManyModes);
    }
    let mut shape = vec![T::zero(); size];
    for (row, &i) in kept.iter().enumerate()
    {
      shape[i] = decomposition.vectors.get(row, column);
    }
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
  let mut work = reduced(load, &[], &kept);
  if let Some(motion) = &rotation
  {
    let moment = load.multiply_vector(&motion.values);
    let product = dot(&motion.values, &moment);
    let scale = motion.values.iter().zip(&moment)
      .fold(T::zero(), |sum, (&x, &y)| sum + (x * y).absolute_value());
    let tolerance =
      T::from_f64(size as f64) * T::machine_epsilon() * scale;
    if !(product.absolute_value() > tolerance)
    {
      return Err(StructuralModesError::LoadWithoutNetCompression);
    }
    for (row, &i) in kept.iter().enumerate()
    {
      for (column, &j) in kept.iter().enumerate()
      {
        work.add_to(row, column, -(moment[i] * moment[j]) / product);
      }
    }
  }
  let decomposition =
    inverse_eigenproblem(&work, &reduced(stiffness, &[], &kept))?;
  let largest = decomposition.values[kept.len() - 1];
  if !(largest > round_off(&decomposition.values))
  {
    return Ok(None);
  }
  Ok(Some(T::one() / largest))
}
