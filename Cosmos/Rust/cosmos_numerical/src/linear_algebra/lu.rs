//! LU factorization `P A = L U` of a general square matrix.
//!
//! Derivation, algorithm and error bound:
//! `documents/derivations/NumericalFoundations.md` section 3.
//! C++ twin: `Cosmos/Source/Numerical/LinearAlgebra/LuFactorization.h`.
//!
//! Partial pivoting compares entries of one column, which belong to different
//! rows. Rows in different units have to be scaled by the caller first.

use super::dense_matrix::DenseMatrix;
use crate::field::RealField;

/// Why a matrix has no LU factorization here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LuError
{
  /// The matrix has no entries.
  Empty,
  /// The matrix is `rows x columns`.
  NotSquare { rows: usize, columns: usize },
  /// The entry `(row, column)` is NaN or infinite.
  NotFinite { row: usize, column: usize },
  /// Elimination left no usable pivot in column `pivot_index`: every
  /// candidate is zero, or an entry has overflowed.
  Singular { pivot_index: usize },
}

/// The factors of `P A = L U`: `L` unit lower triangular, `U` upper
/// triangular, `P` a permutation of rows.
#[derive(Clone, Debug, PartialEq)]
pub struct LuFactorization<T: RealField>
{
  /// `L` below the diagonal, without its unit diagonal; `U` on and above it.
  factors: DenseMatrix<T>,
  /// Row `i` of `P A` is row `permutation[i]` of `A`.
  permutation: Vec<usize>,
  /// Whether `P` is a product of an odd number of exchanges, `det P = -1`.
  odd_permutation: bool,
}

impl<T: RealField> LuFactorization<T>
{
  /// Factor `a` by elimination with partial pivoting.
  ///
  /// Success does not prove that `a` is well conditioned: a matrix that is
  /// singular in exact arithmetic usually is not after rounding.
  pub fn factorize(a: &DenseMatrix<T>) -> Result<Self, LuError>
  {
    if !a.is_square()
    {
      return Err(LuError::NotSquare { rows: a.rows(), columns: a.columns() });
    }
    let size = a.rows();
    if size == 0
    {
      return Err(LuError::Empty);
    }
    if let Some((row, column)) = a.first_not_finite()
    {
      return Err(LuError::NotFinite { row, column });
    }

    let mut factors = a.clone();
    let mut permutation: Vec<usize> = (0..size).collect();
    let mut odd_permutation = false;
    for k in 0..size
    {
      let mut pivot_row = k;
      let mut largest = factors.get(k, k).absolute_value();
      for i in (k + 1)..size
      {
        let candidate = factors.get(i, k).absolute_value();
        if candidate > largest
        {
          pivot_row = i;
          largest = candidate;
        }
      }
      if !(largest > T::zero()) || !largest.is_finite()
      {
        return Err(LuError::Singular { pivot_index: k });
      }
      if pivot_row != k
      {
        factors.exchange_rows(k, pivot_row);
        permutation.swap(k, pivot_row);
        odd_permutation = !odd_permutation;
      }

      let pivot = factors.get(k, k);
      for i in (k + 1)..size
      {
        let multiplier = factors.get(i, k) / pivot;
        factors.set(i, k, multiplier);
        for j in (k + 1)..size
        {
          let reduced = factors.get(i, j) - multiplier * factors.get(k, j);
          factors.set(i, j, reduced);
        }
      }
    }
    Ok(Self { factors, permutation, odd_permutation })
  }

  /// The number of rows and columns.
  pub fn size(&self) -> usize
  {
    self.permutation.len()
  }

  /// `permutation[i]` is the row of `A` that became row `i` of `P A`.
  pub fn permutation(&self) -> &[usize]
  {
    &self.permutation
  }

  /// The factor `L`, dimensionless, with ones on the diagonal.
  pub fn lower(&self) -> DenseMatrix<T>
  {
    let mut lower = DenseMatrix::identity(self.size());
    for i in 0..self.size()
    {
      for j in 0..i
      {
        lower.set(i, j, self.factors.get(i, j));
      }
    }
    lower
  }

  /// The factor `U`, in the unit of `A`.
  pub fn upper(&self) -> DenseMatrix<T>
  {
    let mut upper = DenseMatrix::zeros(self.size(), self.size());
    for i in 0..self.size()
    {
      for j in i..self.size()
      {
        upper.set(i, j, self.factors.get(i, j));
      }
    }
    upper
  }

  /// The solution `x` of `A x = b`: `L y = P b`, then `U x = y`.
  pub fn solve(&self, b: &[T]) -> Vec<T>
  {
    let size = self.size();
    assert_eq!(b.len(), size, "the right-hand side must match the matrix");
    let mut x: Vec<T> = self.permutation.iter().map(|&row| b[row]).collect();
    for i in 0..size
    {
      for k in 0..i
      {
        x[i] = x[i] - self.factors.get(i, k) * x[k];
      }
    }
    for i in (0..size).rev()
    {
      for k in (i + 1)..size
      {
        x[i] = x[i] - self.factors.get(i, k) * x[k];
      }
      x[i] = x[i] / self.factors.get(i, i);
    }
    x
  }

  /// `det A = det P * product of u_kk`. It overflows or underflows easily for
  /// large matrices, and its size says nothing about conditioning.
  pub fn determinant(&self) -> T
  {
    let mut determinant =
      if self.odd_permutation { -T::one() } else { T::one() };
    for k in 0..self.size()
    {
      determinant = determinant * self.factors.get(k, k);
    }
    determinant
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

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

    fn matrix(&mut self, size: usize) -> DenseMatrix<f64>
    {
      let mut matrix = DenseMatrix::zeros(size, size);
      for i in 0..size
      {
        for j in 0..size
        {
          matrix.set(i, j, self.signed_unit());
        }
      }
      matrix
    }
  }

  #[test]
  fn the_factors_reproduce_the_permuted_matrix_to_round_off()
  {
    let mut lcg = Lcg(20261225);
    for size in [1, 2, 3, 5, 8, 13, 21, 34]
    {
      for _ in 0..10
      {
        let a = lcg.matrix(size);
        let lu = LuFactorization::factorize(&a).unwrap();
        let (lower, upper) = (lu.lower(), lu.upper());
        let product = lower.multiply(&upper);
        for i in 0..size
        {
          for j in 0..size
          {
            // Note 3.3: |P A - L U| <= n epsilon |L||U|, entry by entry.
            let bound: f64 = (0..size)
              .map(|k| (lower.get(i, k) * upper.get(k, j)).abs()).sum();
            let error =
              (product.get(i, j) - a.get(lu.permutation()[i], j)).abs();
            assert!(
              error <= size as f64 * f64::EPSILON * bound,
              "n = {size}, ({i}, {j}): {error:e} against {bound:e}");
            assert!(lower.get(i, j).abs() <= 1.0);
          }
        }
      }
    }
  }

  #[test]
  fn a_known_solution_comes_back()
  {
    let mut lcg = Lcg(3);
    for size in [1, 4, 12, 40]
    {
      let a = lcg.matrix(size);
      let expected: Vec<f64> = (0..size).map(|_| lcg.signed_unit()).collect();
      let x = LuFactorization::factorize(&a).unwrap()
        .solve(&a.multiply_vector(&expected));
      for (actual, expected) in x.iter().zip(&expected)
      {
        assert!((actual - expected).abs() <= 1.0e-11, "{actual} {expected}");
      }
    }
  }

  #[test]
  fn a_zero_in_the_first_place_needs_an_exchange()
  {
    // x2 = 2, x1 + x2 = 3: elimination without pivoting divides by zero.
    let a = DenseMatrix::from_rows(&[[0.0, 1.0], [1.0, 1.0]]).unwrap();
    let lu = LuFactorization::factorize(&a).unwrap();
    assert_eq!(lu.permutation(), &[1, 0]);
    assert_eq!(lu.solve(&[2.0, 3.0]), vec![1.0, 2.0]);
    assert_eq!(lu.determinant(), -1.0);
  }

  #[test]
  fn a_tiny_pivot_does_not_spoil_the_solution()
  {
    // The solution tends to (1, 1). With 1e-20 as pivot, the second equation
    // would be lost to round-off and x1 would come out as 0.
    let a =
      DenseMatrix::<f64>::from_rows(&[[1.0e-20, 1.0], [1.0, 1.0]]).unwrap();
    let x = LuFactorization::factorize(&a).unwrap().solve(&[1.0, 2.0]);
    assert!((x[0] - 1.0).abs() <= f64::EPSILON);
    assert!((x[1] - 1.0).abs() <= f64::EPSILON);
  }

  #[test]
  fn the_determinant_is_multiplicative()
  {
    // Triangular: the product of the diagonal. Permutation: its sign.
    let triangular = DenseMatrix::from_rows(
      &[[2.0, 7.0, -1.0], [0.0, 3.0, 5.0], [0.0, 0.0, -4.0]]).unwrap();
    let cyclic = DenseMatrix::from_rows(
      &[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]).unwrap();
    let determinant = |matrix: &DenseMatrix<f64>|
      LuFactorization::factorize(matrix).unwrap().determinant();
    assert_eq!(determinant(&triangular), -24.0);
    assert_eq!(determinant(&cyclic), 1.0);

    let mut lcg = Lcg(17);
    let (a, b) = (lcg.matrix(6), lcg.matrix(6));
    let product = determinant(&a) * determinant(&b);
    let difference = (determinant(&a.multiply(&b)) - product).abs();
    assert!(difference <= 1.0e-13 * product.abs(), "{difference:e}");
    assert!(
      (determinant(&a.transpose()) - determinant(&a)).abs()
        <= 1.0e-13 * determinant(&a).abs());
  }

  #[test]
  fn what_cannot_be_factored_is_reported()
  {
    // The second row is twice the first, exactly.
    let singular = DenseMatrix::from_rows(&[[1.0, 2.0], [2.0, 4.0]]).unwrap();
    assert_eq!(
      LuFactorization::factorize(&singular),
      Err(LuError::Singular { pivot_index: 1 }));
    assert_eq!(
      LuFactorization::factorize(&DenseMatrix::<f64>::zeros(2, 2)),
      Err(LuError::Singular { pivot_index: 0 }));
    assert_eq!(
      LuFactorization::factorize(&DenseMatrix::<f64>::zeros(2, 3)),
      Err(LuError::NotSquare { rows: 2, columns: 3 }));
    assert_eq!(
      LuFactorization::factorize(&DenseMatrix::<f64>::zeros(0, 0)),
      Err(LuError::Empty));
    let mut hole = DenseMatrix::<f64>::identity(3);
    hole.set(2, 1, f64::NAN);
    assert_eq!(
      LuFactorization::factorize(&hole),
      Err(LuError::NotFinite { row: 2, column: 1 }));
    // Elimination doubles 1.5e308 and overflows.
    let huge =
      DenseMatrix::from_rows(&[[1.0, 1.5e308], [-1.0, 1.5e308]]).unwrap();
    assert_eq!(
      LuFactorization::factorize(&huge),
      Err(LuError::Singular { pivot_index: 1 }));
  }

  #[test]
  fn single_precision_solves_to_its_own_round_off()
  {
    let a = DenseMatrix::<f32>::from_rows(
      &[[4.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 4.0]]).unwrap();
    let x = LuFactorization::factorize(&a).unwrap().solve(&[11.0, -16.0, 17.0]);
    for (actual, expected) in x.iter().zip([1.0_f32, -2.0, 3.0])
    {
      assert!((actual - expected).abs() <= 8.0 * f32::EPSILON, "{actual}");
    }
  }
}
