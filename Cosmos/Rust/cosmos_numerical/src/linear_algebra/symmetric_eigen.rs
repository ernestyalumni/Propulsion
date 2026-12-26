//! Eigenvalues and eigenvectors of symmetric matrices, by Jacobi rotations.
//!
//! Two physical problems have this form. The principal axes of a body solve
//! `J e = lambda e` (Wie 6.31). The free vibration of a structure solves
//! `K phi = lambda M phi` with `lambda = omega^2` (Wie 1.221), and a free
//! vehicle has rigid-body modes with `lambda = 0`.
//!
//! Derivation, convergence and accuracy:
//! `documents/derivations/NumericalFoundations.md` section 4.
//! C++ twin: `Cosmos/Source/Numerical/LinearAlgebra/SymmetricEigen.h`.
//!
//! # What a caller has to know
//!
//! - **Sign.** The first component of a vector whose magnitude exceeds
//!   `sqrt(epsilon)` times the largest is positive.
//! - **Repeated eigenvalues** determine a subspace, not the vectors in it.
//! - **A rigid-body eigenvalue is not exactly zero.** It comes back with
//!   either sign and a size of order `epsilon * lambda_max`. Set it to zero
//!   before taking a square root.
//! - **Handedness.** The determinant of the matrix of vectors may be -1. Negate
//!   one column before using principal axes as a rotation.

use super::cholesky::NotPositiveDefinite;
use super::dense_matrix::DenseMatrix;
use crate::field::RealField;

/// Sweeps allowed before the method reports a failure: a guard, not a tuning
/// constant. Always rotating the largest entry would finish within
/// `2 ln(n / epsilon)` sweeps, which is below 100 for `n <= 1e6` in double
/// precision (note 4.4). The cyclic order used here took 17 sweeps for a beam
/// with 202 coordinates.
pub const MAXIMUM_SWEEPS: usize = 100;

/// Why an eigenproblem was not solved.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SymmetricEigenError<T>
{
  /// The matrix has no entries.
  Empty,
  /// The matrix is `rows x columns`.
  NotSquare { rows: usize, columns: usize },
  /// The stiffness and the mass matrix have different sizes.
  SizeMismatch { stiffness: usize, mass: usize },
  /// The entry `(row, column)` is NaN or infinite, or became so when the
  /// generalized problem was reduced.
  NotFinite { row: usize, column: usize },
  /// Entries `(row, column)` and `(column, row)` differ by more than
  /// round-off can explain. For the generalized problem a stiffness matrix is
  /// judged after its reduction, where all entries have one unit.
  NotSymmetric { row: usize, column: usize },
  /// The mass matrix has a direction without kinetic energy. A massless
  /// coordinate must be eliminated statically before the modes are sought.
  MassNotPositiveDefinite(NotPositiveDefinite<T>),
  /// `MAXIMUM_SWEEPS` sweeps were not enough, or an eigenvalue exceeds the
  /// largest number of this precision.
  DidNotConverge,
}

/// Eigenvalues in ascending order and the vectors that belong to them.
#[derive(Clone, Debug, PartialEq)]
pub struct SymmetricEigenDecomposition<T: RealField>
{
  /// The eigenvalues, ascending, in the unit of the matrix. For a vibration
  /// problem they are squared angular frequencies in rad^2/s^2.
  pub values: Vec<T>,
  /// Column `j` belongs to `values[j]`. The columns are orthonormal, for the
  /// generalized problem with respect to the mass matrix; there a displacement
  /// component is in 1/sqrt(kg).
  pub vectors: DenseMatrix<T>,
  /// Sweeps over all pairs, including the last one, which rotated nothing.
  pub sweeps: usize,
}

/// Solve `A v = lambda v` for a symmetric matrix `A` in one unit.
///
/// The error of an eigenvalue is a slowly growing function of the size times
/// `epsilon * max |lambda|` (note 4.7), so small eigenvalues are absolutely
/// and not relatively accurate.
pub fn symmetric_eigen_decomposition<T: RealField>(a: &DenseMatrix<T>)
  -> Result<SymmetricEigenDecomposition<T>, SymmetricEigenError<T>>
{
  let mut decomposition = diagonalize(symmetrized(a)?)?;
  fix_signs(&mut decomposition.vectors);
  Ok(decomposition)
}

/// Solve `K phi = lambda M phi` for symmetric `K` and symmetric positive
/// definite `M`, with `phi^T M phi = 1`.
///
/// `K` in N/m and `M` in kg give `lambda = omega^2` in rad^2/s^2.
/// Displacements and rotations may be mixed: the thresholds of the method are
/// applied where all entries have the unit of `lambda`. `K` may be
/// semidefinite, as for a free structure, or indefinite, as for a buckled one.
pub fn generalized_symmetric_eigen_decomposition<T: RealField>(
  stiffness: &DenseMatrix<T>,
  mass: &DenseMatrix<T>)
  -> Result<SymmetricEigenDecomposition<T>, SymmetricEigenError<T>>
{
  let size = check_square_and_finite(stiffness)?;
  if check_square_and_finite(mass)? != size
  {
    return Err(SymmetricEigenError::SizeMismatch {
      stiffness: size, mass: mass.rows() });
  }
  let lower = cholesky_factor_of_mass(mass)?;

  // C = L^-1 K L^-T: solve L W = K by columns, then L C^T = W^T.
  let mut reduced = stiffness.clone();
  for j in 0..size
  {
    let column = solve_lower(&lower, stiffness.column(j));
    for i in 0..size
    {
      reduced.set(i, j, column[i]);
    }
  }
  for i in 0..size
  {
    let row = solve_lower(&lower, reduced.row(i).to_vec());
    for j in 0..size
    {
      reduced.set(i, j, row[j]);
    }
  }

  let mut decomposition = diagonalize(symmetrized(&reduced)?)?;
  // phi = L^-T y.
  for j in 0..size
  {
    let shape = solve_lower_transposed(&lower, decomposition.vectors.column(j));
    for i in 0..size
    {
      decomposition.vectors.set(i, j, shape[i]);
    }
  }
  fix_signs(&mut decomposition.vectors);
  Ok(decomposition)
}

/// The size of a square, non-empty matrix of finite entries.
fn check_square_and_finite<T: RealField>(a: &DenseMatrix<T>)
  -> Result<usize, SymmetricEigenError<T>>
{
  if !a.is_square()
  {
    return Err(SymmetricEigenError::NotSquare {
      rows: a.rows(), columns: a.columns() });
  }
  if a.rows() == 0
  {
    return Err(SymmetricEigenError::Empty);
  }
  match a.first_not_finite()
  {
    Some((row, column)) => Err(SymmetricEigenError::NotFinite { row, column }),
    None => Ok(a.rows()),
  }
}

/// `(A + A^T) / 2`, provided that `A` is symmetric up to
/// `sqrt(epsilon) * max |A|`: round-off is far below that and a mistake far
/// above.
fn symmetrized<T: RealField>(a: &DenseMatrix<T>)
  -> Result<DenseMatrix<T>, SymmetricEigenError<T>>
{
  let size = check_square_and_finite(a)?;
  let half = T::from_f64(0.5);
  let allowed = T::machine_epsilon().square_root() * a.maximum_absolute_entry();
  let mut symmetric = a.clone();
  for row in 0..size
  {
    for column in (row + 1)..size
    {
      let (upper, lower) = (a.get(row, column), a.get(column, row));
      if !((upper - lower).absolute_value() <= allowed)
      {
        return Err(SymmetricEigenError::NotSymmetric { row, column });
      }
      let mean = half * upper + half * lower;
      symmetric.set(row, column, mean);
      symmetric.set(column, row, mean);
    }
  }
  Ok(symmetric)
}

/// Cyclic Jacobi sweeps on an exactly symmetric matrix (note 4.3 and 4.4).
/// The values are sorted; the signs of the vectors are not yet fixed.
fn diagonalize<T: RealField>(mut a: DenseMatrix<T>)
  -> Result<SymmetricEigenDecomposition<T>, SymmetricEigenError<T>>
{
  let size = a.rows();
  let one = T::one();
  let half = T::from_f64(0.5);
  let negligible = T::machine_epsilon() * a.maximum_absolute_entry();
  let mut vectors = DenseMatrix::<T>::identity(size);

  for sweep in 1..=MAXIMUM_SWEEPS
  {
    let mut rotated = false;
    for p in 0..size
    {
      for q in (p + 1)..size
      {
        let coupling = a.get(p, q);
        if coupling.absolute_value() <= negligible
        {
          continue;
        }
        rotated = true;

        // The rotation of at most 45 degrees that removes the coupling. The
        // threshold keeps |theta| below n / epsilon, so its square is safe.
        let theta = (half * a.get(q, q) - half * a.get(p, p)) / coupling;
        let root = theta.absolute_value() + (theta * theta + one).square_root();
        let tangent = if theta < T::zero() { -one / root } else { one / root };
        let cosine = one / (tangent * tangent + one).square_root();
        let sine = tangent * cosine;
        let half_tangent = sine / (one + cosine);
        let rotate = |x: T, y: T| (
          x - sine * (y + half_tangent * x),
          y + sine * (x - half_tangent * y));

        a.set(p, p, a.get(p, p) - tangent * coupling);
        a.set(q, q, a.get(q, q) + tangent * coupling);
        a.set(p, q, T::zero());
        a.set(q, p, T::zero());
        for r in 0..size
        {
          if r != p && r != q
          {
            let (x, y) = rotate(a.get(r, p), a.get(r, q));
            a.set(r, p, x);
            a.set(p, r, x);
            a.set(r, q, y);
            a.set(q, r, y);
          }
          let (x, y) = rotate(vectors.get(r, p), vectors.get(r, q));
          vectors.set(r, p, x);
          vectors.set(r, q, y);
        }
      }
    }
    if !rotated
    {
      let representable = (0..size).all(|i| a.get(i, i).is_finite());
      return if representable
      {
        Ok(sorted(&a, &vectors, sweep))
      }
      else
      {
        Err(SymmetricEigenError::DidNotConverge)
      };
    }
  }
  Err(SymmetricEigenError::DidNotConverge)
}

/// The diagonal in ascending order, with the columns in the same order. Equal
/// values keep their order, so the result depends on nothing but the input.
fn sorted<T: RealField>(
  diagonal: &DenseMatrix<T>,
  vectors: &DenseMatrix<T>,
  sweeps: usize)
  -> SymmetricEigenDecomposition<T>
{
  let size = diagonal.rows();
  let mut order: Vec<usize> = (0..size).collect();
  order.sort_by(|&i, &j|
    diagonal.get(i, i).partial_cmp(&diagonal.get(j, j))
      .expect("finite numbers are ordered"));
  let mut permuted = DenseMatrix::zeros(size, size);
  for (j, &source) in order.iter().enumerate()
  {
    for i in 0..size
    {
      permuted.set(i, j, vectors.get(i, source));
    }
  }
  SymmetricEigenDecomposition {
    values: order.iter().map(|&i| diagonal.get(i, i)).collect(),
    vectors: permuted,
    sweeps,
  }
}

/// Make the first significant component of every column positive (note 4.6).
fn fix_signs<T: RealField>(vectors: &mut DenseMatrix<T>)
{
  for j in 0..vectors.columns()
  {
    let column = vectors.column(j);
    let largest = column.iter()
      .fold(T::zero(), |largest, x| largest.maximum(x.absolute_value()));
    let significant = T::machine_epsilon().square_root() * largest;
    let first = column.iter().find(|x| x.absolute_value() > significant);
    if first.is_some_and(|&x| x < T::zero())
    {
      for (i, &x) in column.iter().enumerate()
      {
        vectors.set(i, j, -x);
      }
    }
  }
}

/// The lower factor of `M = L L^T`, by the recurrence of
/// `CholeskyFactorization.md` section 3. That recurrence reads one triangle,
/// so the symmetry of `M` is checked here, in the units of each entry.
fn cholesky_factor_of_mass<T: RealField>(mass: &DenseMatrix<T>)
  -> Result<DenseMatrix<T>, SymmetricEigenError<T>>
{
  let size = mass.rows();
  let tolerance = T::machine_epsilon().square_root();
  for row in 0..size
  {
    for column in (row + 1)..size
    {
      let scale = mass.get(row, row).absolute_value().square_root()
        * mass.get(column, column).absolute_value().square_root();
      let difference = mass.get(row, column) - mass.get(column, row);
      if !(difference.absolute_value() <= tolerance * scale)
      {
        return Err(SymmetricEigenError::NotSymmetric { row, column });
      }
    }
  }

  let mut lower = DenseMatrix::zeros(size, size);
  for j in 0..size
  {
    let mut diagonal = mass.get(j, j);
    for k in 0..j
    {
      diagonal = diagonal - lower.get(j, k) * lower.get(j, k);
    }
    if !(diagonal > T::zero()) || !diagonal.is_finite()
    {
      return Err(SymmetricEigenError::MassNotPositiveDefinite(
        NotPositiveDefinite { pivot_index: j, pivot_value: diagonal }));
    }
    let pivot = diagonal.square_root();
    lower.set(j, j, pivot);
    for i in (j + 1)..size
    {
      let mut entry = mass.get(i, j);
      for k in 0..j
      {
        entry = entry - lower.get(i, k) * lower.get(j, k);
      }
      lower.set(i, j, entry / pivot);
    }
  }
  Ok(lower)
}

/// Forward substitution for `L x = b`.
fn solve_lower<T: RealField>(lower: &DenseMatrix<T>, mut b: Vec<T>) -> Vec<T>
{
  for i in 0..b.len()
  {
    for k in 0..i
    {
      b[i] = b[i] - lower.get(i, k) * b[k];
    }
    b[i] = b[i] / lower.get(i, i);
  }
  b
}

/// Back substitution for `L^T x = b`.
fn solve_lower_transposed<T: RealField>(lower: &DenseMatrix<T>, mut b: Vec<T>)
  -> Vec<T>
{
  for i in (0..b.len()).rev()
  {
    for k in (i + 1)..b.len()
    {
      b[i] = b[i] - lower.get(k, i) * b[k];
    }
    b[i] = b[i] / lower.get(i, i);
  }
  b
}

#[cfg(test)]
mod tests
{
  use super::*;

  const EPSILON: f64 = f64::EPSILON;

  /// Knuth's MMIX linear congruential generator, so the tests repeat bit for
  /// bit without a crate.
  struct Lcg(u64);

  impl Lcg
  {
    fn signed_unit(&mut self) -> f64
    {
      self.0 = self.0
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
      2.0 * ((self.0 >> 11) as f64 / (1u64 << 53) as f64) - 1.0
    }

    /// An orthogonal matrix: a product of reflections `1 - 2 w w^T / w^T w`.
    fn orthogonal(&mut self, size: usize) -> DenseMatrix<f64>
    {
      let mut product = DenseMatrix::identity(size);
      for _ in 0..size
      {
        let w: Vec<f64> = (0..size).map(|_| self.signed_unit()).collect();
        let norm_squared: f64 = w.iter().map(|x| x * x).sum();
        let mut reflection = DenseMatrix::identity(size);
        for i in 0..size
        {
          for j in 0..size
          {
            reflection.add_to(i, j, -2.0 * w[i] * w[j] / norm_squared);
          }
        }
        product = product.multiply(&reflection);
      }
      product
    }
  }

  fn matrix<const N: usize>(rows: [[f64; N]; N]) -> DenseMatrix<f64>
  {
    DenseMatrix::from_rows(&rows).unwrap()
  }

  fn scaled(factor: f64, a: &DenseMatrix<f64>) -> DenseMatrix<f64>
  {
    let mut result = a.clone();
    for i in 0..a.rows()
    {
      for j in 0..a.columns()
      {
        result.set(i, j, factor * a.get(i, j));
      }
    }
    result
  }

  fn largest_difference(a: &DenseMatrix<f64>, b: &DenseMatrix<f64>) -> f64
  {
    let mut largest = 0.0_f64;
    for i in 0..a.rows()
    {
      for j in 0..a.columns()
      {
        largest = largest.max((a.get(i, j) - b.get(i, j)).abs());
      }
    }
    largest
  }

  /// `sum of phi_i phi_i^T` over the given columns: what a repeated
  /// eigenvalue does determine.
  fn projector(vectors: &DenseMatrix<f64>, columns: core::ops::Range<usize>)
    -> DenseMatrix<f64>
  {
    let size = vectors.rows();
    let mut sum = DenseMatrix::zeros(size, size);
    for column in columns
    {
      for i in 0..size
      {
        for j in 0..size
        {
          sum.add_to(i, j, vectors.get(i, column) * vectors.get(j, column));
        }
      }
    }
    sum
  }

  /// Largest entries of `Phi^T M Phi - 1` and of `K Phi - M Phi Lambda`.
  fn defects(
    stiffness: &DenseMatrix<f64>,
    mass: &DenseMatrix<f64>,
    solution: &SymmetricEigenDecomposition<f64>)
    -> (f64, f64)
  {
    let phi = &solution.vectors;
    let mass_phi = mass.multiply(phi);
    let gram = phi.transpose().multiply(&mass_phi);
    let mut weighted = mass_phi.clone();
    for i in 0..phi.rows()
    {
      for j in 0..phi.columns()
      {
        weighted.set(i, j, mass_phi.get(i, j) * solution.values[j]);
      }
    }
    (
      largest_difference(&gram, &DenseMatrix::identity(phi.rows())),
      largest_difference(&stiffness.multiply(phi), &weighted),
    )
  }

  /// A free-free bar of unit length, density, area and modulus: stiffness,
  /// consistent mass and lumped mass of `elements` equal two-node elements.
  fn free_bar(elements: usize) -> [DenseMatrix<f64>; 3]
  {
    let length = 1.0 / elements as f64;
    let nodes = elements + 1;
    let mut stiffness = DenseMatrix::zeros(nodes, nodes);
    let mut consistent = DenseMatrix::zeros(nodes, nodes);
    let mut lumped = DenseMatrix::zeros(nodes, nodes);
    for element in 0..elements
    {
      for i in 0..2
      {
        for j in 0..2
        {
          let (row, column) = (element + i, element + j);
          let same = i == j;
          stiffness.add_to(
            row, column, if same { 1.0 } else { -1.0 } / length);
          consistent.add_to(
            row, column, length * if same { 2.0 } else { 1.0 } / 6.0);
          lumped.add_to(row, column, if same { length / 2.0 } else { 0.0 });
        }
      }
    }
    [stiffness, consistent, lumped]
  }

  /// A free-free Euler-Bernoulli beam of unit length, mass and bending
  /// stiffness: `elements` elements with cubic shapes, coordinates
  /// `(v, v')` at each node. For one element these are the matrices of
  /// Wie (8.45), printed p. 502, in another order of the coordinates.
  fn free_beam(elements: usize) -> [DenseMatrix<f64>; 2]
  {
    let h = 1.0 / elements as f64;
    let size = 2 * (elements + 1);
    let element_stiffness = [
      [12.0, 6.0 * h, -12.0, 6.0 * h],
      [6.0 * h, 4.0 * h * h, -6.0 * h, 2.0 * h * h],
      [-12.0, -6.0 * h, 12.0, -6.0 * h],
      [6.0 * h, 2.0 * h * h, -6.0 * h, 4.0 * h * h],
    ];
    let element_mass = [
      [156.0, 22.0 * h, 54.0, -13.0 * h],
      [22.0 * h, 4.0 * h * h, 13.0 * h, -3.0 * h * h],
      [54.0, 13.0 * h, 156.0, -22.0 * h],
      [-13.0 * h, -3.0 * h * h, -22.0 * h, 4.0 * h * h],
    ];
    let mut stiffness = DenseMatrix::zeros(size, size);
    let mut mass = DenseMatrix::zeros(size, size);
    for element in 0..elements
    {
      for i in 0..4
      {
        for j in 0..4
        {
          let (row, column) = (2 * element + i, 2 * element + j);
          stiffness.add_to(row, column, element_stiffness[i][j] / (h * h * h));
          mass.add_to(row, column, element_mass[i][j] * h / 420.0);
        }
      }
    }
    [stiffness, mass]
  }

  #[test]
  fn the_second_difference_matrix_has_its_analytic_spectrum()
  {
    // Rows (-1, 2, -1): lambda_k = 2 - 2 cos(k pi / (n + 1)), vectors
    // sqrt(2 / (n + 1)) sin(j k pi / (n + 1)), whose first component is
    // positive for every k.
    for size in [1, 2, 3, 7, 16, 40]
    {
      let mut a = DenseMatrix::<f64>::zeros(size, size);
      for i in 0..size
      {
        a.set(i, i, 2.0);
        if i + 1 < size
        {
          a.set(i, i + 1, -1.0);
          a.set(i + 1, i, -1.0);
        }
      }
      let solution = symmetric_eigen_decomposition(&a).unwrap();
      let angle = core::f64::consts::PI / (size + 1) as f64;
      let exact = |k: usize| 2.0 - 2.0 * (k as f64 * angle).cos();
      // The spectrum lies in (0, 4).
      let round_off = 4.0 * size as f64 * EPSILON;
      for k in 1..=size
      {
        let error = (solution.values[k - 1] - exact(k)).abs();
        assert!(error <= round_off, "n = {size}, k = {k}: {error:e}");
        let gap = (exact(k + 1) - exact(k)).min(exact(k) - exact(k - 1));
        for j in 1..=size
        {
          let expected = (2.0 / (size + 1) as f64).sqrt()
            * ((j * k) as f64 * angle).sin();
          let error = (solution.vectors.get(j - 1, k - 1) - expected).abs();
          assert!(
            error <= 2.0 * round_off / gap,
            "n = {size}, ({j}, {k}): {error:e}");
        }
      }
      assert!(solution.sweeps <= 12, "{} sweeps", solution.sweeps);
    }
  }

  #[test]
  fn a_prescribed_spectrum_comes_back()
  {
    // Clusters, signs, a zero and eleven decades of magnitude.
    let spectrum = [-3.0e5, -2.0, -1.0e-6, 0.0, 1.0, 1.0, 1.0, 1.5, 7.0, 4.0e5];
    let size = spectrum.len();
    let mut lcg = Lcg(20261225);
    for _ in 0..10
    {
      let q = lcg.orthogonal(size);
      let mut weighted = q.clone();
      for i in 0..size
      {
        for j in 0..size
        {
          weighted.set(i, j, q.get(i, j) * spectrum[j]);
        }
      }
      let a = weighted.multiply(&q.transpose());
      let solution = symmetric_eigen_decomposition(&a).unwrap();
      let round_off = 4.0 * size as f64 * EPSILON * 4.0e5;
      for (actual, expected) in solution.values.iter().zip(spectrum)
      {
        assert!((actual - expected).abs() <= round_off, "{actual} {expected}");
      }
      // The triple eigenvalue 1 determines its three-dimensional subspace.
      let difference = largest_difference(
        &projector(&solution.vectors, 4..7), &projector(&q, 4..7));
      assert!(difference <= round_off / 0.5, "{difference:e}");
    }
  }

  #[test]
  fn vectors_are_orthonormal_and_invariants_are_kept()
  {
    let mut lcg = Lcg(5);
    for size in [2, 3, 6, 15, 30]
    {
      let mut a = DenseMatrix::zeros(size, size);
      for i in 0..size
      {
        for j in i..size
        {
          let entry = lcg.signed_unit();
          a.set(i, j, entry);
          a.set(j, i, entry);
        }
      }
      let solution = symmetric_eigen_decomposition(&a).unwrap();
      let identity = DenseMatrix::identity(size);
      let (orthonormality, residual) = defects(&a, &identity, &solution);
      let round_off = 4.0 * size as f64 * EPSILON;
      assert!(orthonormality <= round_off, "{orthonormality:e}");
      assert!(residual <= round_off * size as f64, "{residual:e}");
      // Trace and determinant: Zipfel, App. A.3, printed p. 516.
      let trace: f64 = (0..size).map(|i| a.get(i, i)).sum();
      let sum: f64 = solution.values.iter().sum();
      assert!((trace - sum).abs() <= round_off * size as f64);
      let determinant = super::super::lu::LuFactorization::factorize(&a)
        .unwrap().determinant();
      let product: f64 = solution.values.iter().product();
      assert!(
        (determinant - product).abs() <= 1.0e-11 * determinant.abs(),
        "n = {size}: {determinant:e} {product:e}");
      assert!(solution.values.windows(2).all(|pair| pair[0] <= pair[1]));
    }
  }

  #[test]
  fn principal_axes_follow_the_sign_rule_and_not_the_right_hand()
  {
    // Wie, example of section 6.3, printed p. 358: kg m^2.
    let inertia = matrix(
      [[1500.0, 0.0, -1000.0], [0.0, 2700.0, 0.0], [-1000.0, 0.0, 3000.0]]);
    let solution = symmetric_eigen_decomposition(&inertia).unwrap();
    let moments = [1000.0, 2700.0, 3500.0];
    for (actual, expected) in solution.values.iter().zip(moments)
    {
      assert!((actual - expected).abs() <= 1.0e-12 * 3500.0, "{actual}");
    }
    let fifth = 1.0 / 5.0_f64.sqrt();
    let expected = matrix([
      [2.0 * fifth, 0.0, fifth], [0.0, 1.0, 0.0], [fifth, 0.0, -2.0 * fifth]]);
    assert!(largest_difference(&solution.vectors, &expected) <= 1.0e-15);
    // Wie prints the third axis as (-1, 0, 2)/sqrt(5). With this sign rule
    // the three axes are left-handed.
    let determinant = super::super::lu::LuFactorization::factorize(
      &solution.vectors).unwrap().determinant();
    assert!((determinant + 1.0).abs() <= 1.0e-15);
  }

  #[test]
  fn a_node_at_the_first_coordinate_does_not_decide_the_sign()
  {
    // The chain (-1, 2, -1) of nine masses with the middle one listed first.
    // Every second mode has a node there, and its computed value is round-off
    // of either sign. The next coordinate, the left end, has to decide.
    let position = [5_usize, 1, 2, 3, 4, 6, 7, 8, 9];
    let size = position.len();
    let mut a = DenseMatrix::<f64>::zeros(size, size);
    for i in 0..size
    {
      for j in 0..size
      {
        let entry = match position[i].abs_diff(position[j])
        {
          0 => 2.0,
          1 => -1.0,
          _ => 0.0,
        };
        a.set(i, j, entry);
      }
    }
    let solution = symmetric_eigen_decomposition(&a).unwrap();
    // The smallest gap between eigenvalues is 0.28.
    let allowed = 2.0 * 4.0 * size as f64 * EPSILON / 0.28;
    for k in 1..=size
    {
      // The middle moves by sin(k pi / 2): 1, 0, -1, 0, ...
      let sign = if k % 4 == 3 { -1.0 } else { 1.0 };
      for i in 0..size
      {
        let angle = (position[i] * k) as f64 * core::f64::consts::PI / 10.0;
        let expected = sign * 0.2_f64.sqrt() * angle.sin();
        let actual = solution.vectors.get(i, k - 1);
        assert!(
          (actual - expected).abs() <= allowed,
          "mode {k}, mass {}: {actual} {expected}", position[i]);
      }
    }
    // The rotations give the vector (0, 1, 1) of the value 3 as round-off and
    // two negative numbers.
    let turned = symmetric_eigen_decomposition(
      &matrix([[0.0, -1.0, 1.0], [-1.0, 0.0, 3.0], [1.0, 3.0, 0.0]])).unwrap();
    assert!((turned.values[2] - 3.0).abs() <= 12.0 * 3.0 * EPSILON);
    for i in [1, 2]
    {
      let component = turned.vectors.get(i, 2);
      assert!((component - 0.5_f64.sqrt()).abs() <= 16.0 * EPSILON);
    }
  }

  #[test]
  fn a_repeated_eigenvalue_determines_a_plane()
  {
    // Zipfel, problem A.6, printed p. 516: eigenvalues 2, 2 and 6, the last
    // one along (0, 1, -sqrt(3))/2.
    let root = 3.0_f64.sqrt();
    let a = matrix([[2.0, 0.0, 0.0], [0.0, 3.0, -root], [0.0, -root, 5.0]]);
    let solution = symmetric_eigen_decomposition(&a).unwrap();
    for (actual, expected) in solution.values.iter().zip([2.0, 2.0, 6.0])
    {
      assert!((actual - expected).abs() <= 8.0 * EPSILON * 6.0, "{actual}");
    }
    let plane = matrix(
      [[1.0, 0.0, 0.0], [0.0, 0.75, root / 4.0], [0.0, root / 4.0, 0.25]]);
    let difference =
      largest_difference(&projector(&solution.vectors, 0..2), &plane);
    assert!(difference <= 8.0 * EPSILON, "{difference:e}");
    assert!((solution.vectors.get(1, 2) - 0.5).abs() <= 4.0 * EPSILON);
    assert!((solution.vectors.get(2, 2) + root / 2.0).abs() <= 4.0 * EPSILON);
  }

  #[test]
  fn three_equal_masses_on_two_springs()
  {
    // Wie (1.232)-(1.235), printed p. 113-114: omega = 0, 1, sqrt(3). The
    // columns are those of note 11, item 6, not the printed matrix.
    let stiffness =
      matrix([[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]]);
    let solution = generalized_symmetric_eigen_decomposition(
      &stiffness, &DenseMatrix::identity(3)).unwrap();
    let (third, half, sixth) =
      (1.0 / 3.0_f64.sqrt(), 1.0 / 2.0_f64.sqrt(), 1.0 / 6.0_f64.sqrt());
    for (actual, expected) in solution.values.iter().zip([0.0, 1.0, 3.0])
    {
      assert!((actual - expected).abs() <= 8.0 * EPSILON * 3.0, "{actual}");
    }
    let expected = matrix([
      [third, half, sixth], [third, 0.0, -2.0 * sixth], [third, -half, sixth]]);
    assert!(largest_difference(&solution.vectors, &expected) <= 8.0 * EPSILON);
    // The rigid-body response to a force on the first mass is 1/(3 s^2):
    // Wie (1.234) near s = 0.
    let response = solution.vectors.get(0, 0) * solution.vectors.get(0, 0);
    assert!((response - 1.0 / 3.0).abs() <= 8.0 * EPSILON);
  }

  #[test]
  fn a_free_bar_has_its_closed_form_modes()
  {
    // Note section 10, test 7. For two elements this is Wie (8.21), with
    // lambda = 0, 12, 48, and (8.19), with 0, 8, 16.
    for elements in [1, 2, 5, 12, 40]
    {
      let [stiffness, consistent, lumped] = free_bar(elements);
      let n = elements as f64;
      let consistent_value = |cosine: f64|
        6.0 * n * n * (1.0 - cosine) / (2.0 + cosine);
      let lumped_value = |cosine: f64| 2.0 * n * n * (1.0 - cosine);
      let cases: [(&DenseMatrix<f64>, &dyn Fn(f64) -> f64); 2] =
        [(&consistent, &consistent_value), (&lumped, &lumped_value)];
      for (mass, value) in cases
      {
        let solution =
          generalized_symmetric_eigen_decomposition(&stiffness, mass).unwrap();
        let largest = value(-1.0);
        let round_off = 4.0 * (n + 1.0) * EPSILON;
        for k in 0..=elements
        {
          let cosine = (k as f64 * core::f64::consts::PI / n).cos();
          let error = (solution.values[k] - value(cosine)).abs();
          assert!(
            error <= round_off * largest,
            "{elements} elements, k = {k}: {error:e} of {largest}");
        }
        // The rigid-body mode moves every node alike, and unit total mass
        // makes the displacement 1.
        for i in 0..=elements
        {
          assert!(
            (solution.vectors.get(i, 0) - 1.0).abs() <= 1.0e-10,
            "{elements} elements, node {i}: {}", solution.vectors.get(i, 0));
        }
        let (orthonormality, _) = defects(&stiffness, mass, &solution);
        assert!(orthonormality <= 2.0 * round_off, "{orthonormality:e}");
      }
    }
  }

  #[test]
  fn one_beam_element_has_two_rigid_and_two_flexible_modes()
  {
    // lambda = 0, 0, 720, 8400: the roots of the pencil of Wie (8.45).
    let [stiffness, mass] = free_beam(1);
    let solution =
      generalized_symmetric_eigen_decomposition(&stiffness, &mass).unwrap();
    let roots = [0.0, 0.0, 720.0, 8400.0];
    for (actual, expected) in solution.values.iter().zip(roots)
    {
      assert!((actual - expected).abs() <= 32.0 * EPSILON * 8400.0, "{actual}");
    }
  }

  #[test]
  fn a_free_beam_approaches_the_continuum()
  {
    // cos(beta) cosh(beta) = 1: the first bending mode of a free-free beam.
    let beta = crate::root_finding::bracketed::brent_root(
      |x: f64| x.cos() * x.cosh() - 1.0, 4.0, 5.0, 0.0, 100).unwrap();
    let exact = beta.powi(4);
    let mut errors = Vec::new();
    for elements in [8, 16, 32]
    {
      let [stiffness, mass] = free_beam(elements);
      let solution =
        generalized_symmetric_eigen_decomposition(&stiffness, &mass).unwrap();
      let largest = *solution.values.last().unwrap();
      let (orthonormality, _) = defects(&stiffness, &mass, &solution);
      assert!(orthonormality <= 1.0e-12, "{orthonormality:e}");
      // Two rigid-body values, of either sign, at the level of round-off.
      for value in &solution.values[..2]
      {
        assert!(value.abs() <= EPSILON * largest, "{value:e} of {largest:e}");
      }
      // An assumed shape can only be stiffer than the true one (Rayleigh).
      let error = solution.values[2] / exact - 1.0;
      assert!(error > 0.0, "{error:e}");
      errors.push(error);
      // The end of every flexible mode moves by 2: note 10, test 8, and Wie
      // (8.36d), printed p. 500.
      let end = solution.vectors.get(0, 2);
      assert!((end - 2.0).abs() <= 4.0 * error, "{end}");

      // A unit force at one end moves that end with acceleration 4 and the
      // other with -2: unit mass, moment of inertia 1/12. The rigid subspace
      // is known to 8 epsilon lambda_max / lambda_3 (note 4.7).
      let rigid = projector(&solution.vectors, 0..2);
      let allowed = 8.0 * EPSILON * largest / solution.values[2];
      let (near, far) = (rigid.get(0, 0), rigid.get(0, 2 * elements));
      assert!((near - 4.0).abs() <= allowed, "{near} to {allowed:e}");
      assert!((far + 2.0).abs() <= allowed, "{far} to {allowed:e}");
    }
    // Fourth order in the element length.
    for pair in errors.windows(2)
    {
      let order = (pair[0] / pair[1]).log2();
      assert!((order - 4.0).abs() <= 0.1, "order {order}");
    }
  }

  #[test]
  fn a_change_of_units_changes_the_shapes_and_not_the_frequencies()
  {
    // K -> D K D, M -> D M D with powers of two over 24 orders of magnitude,
    // as when metres become micrometres in some coordinates.
    let [stiffness, mass] = free_beam(3);
    let size = stiffness.rows();
    let factor = |i: usize| 2.0_f64.powi([0, 40, -40][i % 3]);
    let convert = |a: &DenseMatrix<f64>|
    {
      let mut converted = a.clone();
      for i in 0..size
      {
        for j in 0..size
        {
          converted.set(i, j, factor(i) * a.get(i, j) * factor(j));
        }
      }
      converted
    };
    let original =
      generalized_symmetric_eigen_decomposition(&stiffness, &mass).unwrap();
    let converted = generalized_symmetric_eigen_decomposition(
      &convert(&stiffness), &convert(&mass)).unwrap();
    // The reduced matrix is the same number for number.
    assert_eq!(converted.values, original.values);
    for i in 0..size
    {
      for j in 0..size
      {
        let ratio = converted.vectors.get(i, j).abs() * factor(i);
        assert_eq!(ratio, original.vectors.get(i, j).abs());
      }
    }
  }

  #[test]
  fn the_unit_of_mass_changes_neither_frequencies_nor_signs()
  {
    // K -> s K, M -> s M leaves lambda alone and divides phi by sqrt(s). With
    // s = 4^k that is exact, however small the shapes become.
    let [stiffness, mass] = free_beam(3);
    let original =
      generalized_symmetric_eigen_decomposition(&stiffness, &mass).unwrap();
    for k in [-80, 80]
    {
      let factor = 4.0_f64.powi(k);
      let other = generalized_symmetric_eigen_decomposition(
        &scaled(factor, &stiffness), &scaled(factor, &mass)).unwrap();
      assert_eq!(other.values, original.values);
      assert_eq!(
        scaled(2.0_f64.powi(k), &other.vectors), original.vectors);
    }
  }

  #[test]
  fn only_the_symmetric_part_counts()
  {
    // An antisymmetric part of relative size 1e-9, such as round-off in a
    // rotation leaves behind, changes no digit. The entries are multiples of
    // 2^-10 and the part is 2^-30, so that the mean is exact.
    let mut lcg = Lcg(45);
    let size = 6;
    let mut symmetric = DenseMatrix::<f64>::zeros(size, size);
    let mut disturbed = DenseMatrix::<f64>::zeros(size, size);
    for i in 0..size
    {
      for j in 0..=i
      {
        let entry = (1024.0 * lcg.signed_unit()).round() / 1024.0;
        let part = if i == j { 0.0 } else { 2.0_f64.powi(-30) };
        symmetric.set(i, j, entry);
        symmetric.set(j, i, entry);
        disturbed.set(i, j, entry + part);
        disturbed.set(j, i, entry - part);
      }
    }
    assert_ne!(disturbed, disturbed.transpose());
    assert_eq!(
      symmetric_eigen_decomposition(&disturbed).unwrap(),
      symmetric_eigen_decomposition(&symmetric).unwrap());
  }

  #[test]
  fn a_mass_matrix_is_judged_in_its_own_units()
  {
    // The unit of entry (i, j) is that of sqrt(m_ii m_jj), from grams beside
    // kilotonnes to grams alone. An asymmetry of 1e-9 of it is round-off, and
    // one of 1e-6 a mistake.
    for [first, second] in [[1.0e3, 0.03], [0.03, 0.03], [1.0e3, 1.0e3]]
    {
      let pair = |corner: f64, side: f64| matrix([
        [corner * first * first, (1.0 + side) * first * second],
        [first * second, corner * second * second]]);
      let stiffness = pair(3.0, 0.0);
      let solution = generalized_symmetric_eigen_decomposition(
        &stiffness, &pair(2.0, 1.0e-9)).unwrap();
      // (3 - 2 x)^2 = (1 - x)^2 has the solutions 4/3 and 2.
      assert!((solution.values[0] - 4.0 / 3.0).abs() <= 1.0e-8);
      assert!((solution.values[1] - 2.0).abs() <= 1.0e-8);
      assert_eq!(
        generalized_symmetric_eigen_decomposition(
          &stiffness, &pair(2.0, 1.0e-6)),
        Err(SymmetricEigenError::NotSymmetric { row: 0, column: 1 }));
    }
  }

  #[test]
  fn a_buckled_structure_has_a_negative_eigenvalue()
  {
    // Two unit masses, a grounded spring of -1 and a coupling of 1:
    // K = [[0, -1], [-1, 1]], lambda = (1 -+ sqrt(5))/2.
    let stiffness = matrix([[0.0, -1.0], [-1.0, 1.0]]);
    let solution = generalized_symmetric_eigen_decomposition(
      &stiffness, &DenseMatrix::identity(2)).unwrap();
    let root = 5.0_f64.sqrt();
    assert!((solution.values[0] - (1.0 - root) / 2.0).abs() <= 4.0 * EPSILON);
    assert!((solution.values[1] - (1.0 + root) / 2.0).abs() <= 4.0 * EPSILON);
  }

  #[test]
  fn extreme_scales_neither_overflow_nor_underflow()
  {
    let a = matrix([[2.0, 1.0], [1.0, 2.0]]);
    for scale in [1.0e-300, 1.0e-160, 1.0e160, 1.0e300, 5.0e307]
    {
      let solution = symmetric_eigen_decomposition(&scaled(scale, &a)).unwrap();
      assert!((solution.values[0] / scale - 1.0).abs() <= 8.0 * EPSILON);
      assert!((solution.values[1] / scale - 3.0).abs() <= 8.0 * EPSILON);
      let half = 0.5_f64.sqrt();
      assert!((solution.vectors.get(0, 0) - half).abs() <= 4.0 * EPSILON);
      assert!((solution.vectors.get(1, 0) + half).abs() <= 4.0 * EPSILON);
    }
    // The diagonal entries differ by 2e308, which is not a number of this
    // precision, but the eigenvalues +-1e308 sqrt(1.01) are.
    let wide = symmetric_eigen_decomposition(
      &matrix([[-1.0e308, 1.0e307], [1.0e307, 1.0e308]])).unwrap();
    let exact = 1.0e308 * 1.01_f64.sqrt();
    assert!((wide.values[0] / exact + 1.0).abs() <= 8.0 * EPSILON);
    assert!((wide.values[1] / exact - 1.0).abs() <= 8.0 * EPSILON);
    // The larger eigenvalue, 2.4e308, is not a number of this precision.
    assert_eq!(
      symmetric_eigen_decomposition(&matrix([[1.2e308; 2]; 2])),
      Err(SymmetricEigenError::DidNotConverge));
    let zero =
      symmetric_eigen_decomposition(&DenseMatrix::<f64>::zeros(3, 3)).unwrap();
    assert_eq!(zero.values, vec![0.0; 3]);
    assert_eq!(zero.vectors, DenseMatrix::identity(3));
  }

  #[test]
  fn what_is_not_an_eigenproblem_is_reported()
  {
    let good = matrix([[2.0, 1.0], [1.0, 2.0]]);
    let skewed = matrix([[2.0, 1.0], [1.001, 2.0]]);
    let not_symmetric = SymmetricEigenError::NotSymmetric { row: 0, column: 1 };
    assert_eq!(symmetric_eigen_decomposition(&skewed), Err(not_symmetric));
    assert_eq!(
      generalized_symmetric_eigen_decomposition(&skewed, &good),
      Err(not_symmetric));
    assert_eq!(
      generalized_symmetric_eigen_decomposition(&good, &skewed),
      Err(not_symmetric));
    // Round-off in a rotated inertia matrix is not a mistake, and the mean of
    // the two entries counts: 2 + (1 + d/2).
    let d = 1.0e-9;
    let rounded = symmetric_eigen_decomposition(
      &matrix([[2.0, 1.0], [1.0 + d, 2.0]])).unwrap();
    assert!((rounded.values[1] - (3.0 + 0.5 * d)).abs() <= 24.0 * EPSILON);

    // A massless coordinate, then a negative mass.
    for corner in [0.0, -1.0]
    {
      let mass = matrix([[1.0, 0.0], [0.0, corner]]);
      assert_eq!(
        generalized_symmetric_eigen_decomposition(&good, &mass),
        Err(SymmetricEigenError::MassNotPositiveDefinite(
          NotPositiveDefinite { pivot_index: 1, pivot_value: corner })));
    }
    assert_eq!(
      generalized_symmetric_eigen_decomposition(
        &good, &matrix([[-1.0, 0.0], [0.0, 1.0]])),
      Err(SymmetricEigenError::MassNotPositiveDefinite(
        NotPositiveDefinite { pivot_index: 0, pivot_value: -1.0 })));
    assert_eq!(
      generalized_symmetric_eigen_decomposition(
        &good, &DenseMatrix::identity(3)),
      Err(SymmetricEigenError::SizeMismatch { stiffness: 2, mass: 3 }));
    assert_eq!(
      symmetric_eigen_decomposition(&DenseMatrix::<f64>::zeros(2, 3)),
      Err(SymmetricEigenError::NotSquare { rows: 2, columns: 3 }));
    assert_eq!(
      symmetric_eigen_decomposition(&DenseMatrix::<f64>::zeros(0, 0)),
      Err(SymmetricEigenError::Empty));
    assert_eq!(
      symmetric_eigen_decomposition(&matrix([[1.0, f64::NAN], [0.0, 1.0]])),
      Err(SymmetricEigenError::NotFinite { row: 0, column: 1 }));
  }

  #[test]
  fn single_precision_converges_to_its_own_round_off()
  {
    let size = 12;
    let mut a = DenseMatrix::<f32>::zeros(size, size);
    for i in 0..size
    {
      a.set(i, i, 2.0);
      if i + 1 < size
      {
        a.set(i, i + 1, -1.0);
        a.set(i + 1, i, -1.0);
      }
    }
    let solution = symmetric_eigen_decomposition(&a).unwrap();
    for (k, value) in solution.values.iter().enumerate()
    {
      let angle = (k + 1) as f64 * core::f64::consts::PI / (size + 1) as f64;
      let error = (*value as f64 - (2.0 - 2.0 * angle.cos())).abs();
      assert!(error <= 4.0 * size as f64 * f32::EPSILON as f64, "{error:e}");
    }
  }
}
