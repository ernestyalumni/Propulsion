//! A dense matrix whose shape is data, stored row by row.
//!
//! The size of a finite-element model or of an engine balance is known only at
//! run time. For small matrices of fixed size use `fixed_size` instead.
//!
//! Entry `(i, j)` is at `i * columns + j`. Entries carry whatever unit the
//! caller gives them; nothing here compares entries except
//! `maximum_absolute_entry`, which needs them to share one.
//!
//! Matrix product and conformability: Zipfel, App. A.2, printed p. 514-515.
//! Derivations that use this type:
//! `documents/derivations/NumericalFoundations.md`.
//! C++ twin: `Cosmos/Source/Numerical/LinearAlgebra/DenseMatrix.h`.

use crate::field::RealField;

/// Why a list of rows is not a matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseMatrixError
{
  /// There are no rows, or the first row has no entries.
  Empty,
  /// Row `row` has `length` entries where the first row has `expected`.
  RaggedRow { row: usize, length: usize, expected: usize },
}

/// A `rows x columns` matrix in row-major order.
///
/// An index out of range or a product of shapes that do not fit is a mistake
/// in the program, not in its data, so it panics.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseMatrix<T: RealField>
{
  rows: usize,
  columns: usize,
  entries: Vec<T>,
}

impl<T: RealField> DenseMatrix<T>
{
  /// The zero matrix of the given shape.
  pub fn zeros(rows: usize, columns: usize) -> Self
  {
    let size = rows.checked_mul(columns).expect("the matrix is too large");
    Self { rows, columns, entries: vec![T::zero(); size] }
  }

  /// The identity matrix of the given size.
  pub fn identity(size: usize) -> Self
  {
    let mut identity = Self::zeros(size, size);
    for i in 0..size
    {
      identity.set(i, i, T::one());
    }
    identity
  }

  /// A matrix from its rows, which may be arrays or vectors.
  pub fn from_rows<Row: AsRef<[T]>>(rows: &[Row])
    -> Result<Self, DenseMatrixError>
  {
    let columns = rows.first().map_or(0, |row| row.as_ref().len());
    if columns == 0
    {
      return Err(DenseMatrixError::Empty);
    }
    let mut entries = Vec::with_capacity(rows.len() * columns);
    for (row, values) in rows.iter().enumerate()
    {
      let values = values.as_ref();
      if values.len() != columns
      {
        return Err(DenseMatrixError::RaggedRow {
          row, length: values.len(), expected: columns });
      }
      entries.extend_from_slice(values);
    }
    Ok(Self { rows: rows.len(), columns, entries })
  }

  /// The number of rows.
  pub fn rows(&self) -> usize
  {
    self.rows
  }

  /// The number of columns.
  pub fn columns(&self) -> usize
  {
    self.columns
  }

  /// Whether there are as many rows as columns.
  pub fn is_square(&self) -> bool
  {
    self.rows == self.columns
  }

  /// The position of entry `(row, column)`. Without the check a column index
  /// that is too large would silently reach into the next row.
  fn index(&self, row: usize, column: usize) -> usize
  {
    assert!(
      row < self.rows && column < self.columns,
      "entry ({row}, {column}) of a {} x {} matrix", self.rows, self.columns);
    row * self.columns + column
  }

  /// Entry `(row, column)`.
  pub fn get(&self, row: usize, column: usize) -> T
  {
    self.entries[self.index(row, column)]
  }

  /// Replace entry `(row, column)`.
  pub fn set(&mut self, row: usize, column: usize, value: T)
  {
    let index = self.index(row, column);
    self.entries[index] = value;
  }

  /// Add to entry `(row, column)`, which is how element matrices are
  /// assembled.
  pub fn add_to(&mut self, row: usize, column: usize, value: T)
  {
    let index = self.index(row, column);
    self.entries[index] = self.entries[index] + value;
  }

  /// Row `row` as a slice.
  pub fn row(&self, row: usize) -> &[T]
  {
    assert!(row < self.rows, "row {row} of {}", self.rows);
    &self.entries[row * self.columns..(row + 1) * self.columns]
  }

  /// A copy of column `column`.
  pub fn column(&self, column: usize) -> Vec<T>
  {
    (0..self.rows).map(|row| self.get(row, column)).collect()
  }

  /// The transpose.
  pub fn transpose(&self) -> Self
  {
    let mut transpose = Self::zeros(self.columns, self.rows);
    for i in 0..self.rows
    {
      for j in 0..self.columns
      {
        transpose.set(j, i, self.get(i, j));
      }
    }
    transpose
  }

  /// The product `self * right`; `self.columns` must equal `right.rows`.
  pub fn multiply(&self, right: &Self) -> Self
  {
    assert_eq!(self.columns, right.rows, "the inner sizes of a product");
    let mut product = Self::zeros(self.rows, right.columns);
    for i in 0..self.rows
    {
      for j in 0..right.columns
      {
        let mut sum = T::zero();
        for k in 0..self.columns
        {
          sum = sum + self.get(i, k) * right.get(k, j);
        }
        product.set(i, j, sum);
      }
    }
    product
  }

  /// The product `self * vector`; `vector` must have `columns` entries.
  pub fn multiply_vector(&self, vector: &[T]) -> Vec<T>
  {
    assert_eq!(self.columns, vector.len(), "the inner sizes of a product");
    (0..self.rows).map(|i|
    {
      let mut sum = T::zero();
      for (&entry, &component) in self.row(i).iter().zip(vector)
      {
        sum = sum + entry * component;
      }
      sum
    }).collect()
  }

  /// `max |a_ij|`, or the magnitude of the first entry that is not finite.
  pub fn maximum_absolute_entry(&self) -> T
  {
    let mut largest = T::zero();
    for &entry in &self.entries
    {
      let magnitude = entry.absolute_value();
      if !magnitude.is_finite()
      {
        return magnitude;
      }
      largest = largest.maximum(magnitude);
    }
    largest
  }

  /// The position of the first entry that is NaN or infinite.
  pub(crate) fn first_not_finite(&self) -> Option<(usize, usize)>
  {
    self.entries.iter().position(|entry| !entry.is_finite())
      .map(|index| (index / self.columns, index % self.columns))
  }

  /// Exchange two complete rows.
  pub(crate) fn exchange_rows(&mut self, first: usize, second: usize)
  {
    for j in 0..self.columns
    {
      let (upper, lower) = (self.index(first, j), self.index(second, j));
      self.entries.swap(upper, lower);
    }
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  fn example() -> DenseMatrix<f64>
  {
    DenseMatrix::from_rows(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).unwrap()
  }

  #[test]
  fn entries_are_where_the_rows_put_them()
  {
    let matrix = example();
    assert_eq!((matrix.rows(), matrix.columns()), (2, 3));
    assert!(!matrix.is_square());
    assert_eq!(matrix.get(0, 2), 3.0);
    assert_eq!(matrix.get(1, 0), 4.0);
    assert_eq!(matrix.row(1), &[4.0, 5.0, 6.0]);
    assert_eq!(matrix.column(1), vec![2.0, 5.0]);
    let from_vectors =
      DenseMatrix::from_rows(&[vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]);
    assert_eq!(from_vectors.unwrap(), matrix);
  }

  #[test]
  fn rows_that_do_not_form_a_matrix_are_rejected()
  {
    let none: [[f64; 2]; 0] = [];
    assert_eq!(DenseMatrix::from_rows(&none), Err(DenseMatrixError::Empty));
    let hollow: [[f64; 0]; 2] = [[], []];
    assert_eq!(DenseMatrix::from_rows(&hollow), Err(DenseMatrixError::Empty));
    assert_eq!(
      DenseMatrix::from_rows(&[vec![1.0, 2.0], vec![3.0]]),
      Err(DenseMatrixError::RaggedRow { row: 1, length: 1, expected: 2 }));
  }

  #[test]
  fn assembly_adds_to_what_is_there()
  {
    // Two unit springs in a row: each element adds [[1, -1], [-1, 1]].
    let mut stiffness = DenseMatrix::<f64>::zeros(3, 3);
    for element in 0..2
    {
      stiffness.add_to(element, element, 1.0);
      stiffness.add_to(element, element + 1, -1.0);
      stiffness.add_to(element + 1, element, -1.0);
      stiffness.add_to(element + 1, element + 1, 1.0);
    }
    let expected = DenseMatrix::from_rows(
      &[[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]]).unwrap();
    assert_eq!(stiffness, expected);
    // A rigid displacement stretches no spring.
    assert_eq!(stiffness.multiply_vector(&[1.0; 3]), vec![0.0; 3]);
  }

  #[test]
  fn the_product_obeys_the_rules_of_matrix_algebra()
  {
    // Worked by hand.
    let a = DenseMatrix::from_rows(&[
      [1.0, 1.0, 1.0, 1.0], [2.0, -1.0, 0.0, 1.0], [-1.0, 0.0, 2.0, 2.0]])
      .unwrap();
    let b = DenseMatrix::from_rows(&[
      [1.0, 2.0], [3.0, -1.0], [0.0, 0.0], [4.0, 0.5]]).unwrap();
    let product = DenseMatrix::from_rows(
      &[[8.0, 1.5], [3.0, 5.5], [7.0, -1.0]]).unwrap();
    assert_eq!(a.multiply(&b), product);
    // (A B)^T = B^T A^T, and the identity changes nothing.
    assert_eq!(b.transpose().multiply(&a.transpose()), product.transpose());
    assert_eq!(a.multiply(&DenseMatrix::identity(4)), a);
    assert_eq!(DenseMatrix::identity(3).multiply(&a), a);
    // (A B) x = A (B x).
    let x = [2.0, -4.0];
    assert_eq!(
      product.multiply_vector(&x), a.multiply_vector(&b.multiply_vector(&x)));
  }

  #[test]
  fn the_largest_entry_does_not_hide_a_nan()
  {
    let mut matrix = example();
    matrix.set(0, 1, -9.0);
    assert_eq!(matrix.maximum_absolute_entry(), 9.0);
    assert_eq!(matrix.first_not_finite(), None);
    matrix.set(1, 0, f64::NAN);
    assert!(matrix.maximum_absolute_entry().is_nan());
    assert_eq!(matrix.first_not_finite(), Some((1, 0)));
  }

  #[test]
  #[should_panic(expected = "entry (0, 3) of a 2 x 3 matrix")]
  fn a_column_out_of_range_does_not_reach_into_the_next_row()
  {
    example().get(0, 3);
  }

  #[test]
  #[should_panic(expected = "the inner sizes of a product")]
  fn shapes_that_do_not_fit_have_no_product()
  {
    example().multiply(&example());
  }
}
