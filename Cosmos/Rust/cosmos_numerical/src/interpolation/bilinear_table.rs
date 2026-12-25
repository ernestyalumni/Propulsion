//! A map over two variables, such as a coefficient over Mach number and angle
//! of attack.
//!
//! Exact for `a + b x + c y + d x y` and continuous across the cells:
//! `documents/derivations/NumericalFoundations.md` section 7.2. C++ twin:
//! `Cosmos/Source/Numerical/Interpolation/BilinearTable.h`.

use super::knots::{
  between, check_abscissae, check_values, locate, TableError};
use crate::field::RealField;
use crate::linear_algebra::dense_matrix::DenseMatrix;

/// Values on a rectangular grid, bilinear inside its cells. Beyond an edge the
/// value of the nearest point of the edge is held.
#[derive(Clone, Debug, PartialEq)]
pub struct BilinearTable<T: RealField>
{
  first: Vec<T>,
  second: Vec<T>,
  values: DenseMatrix<T>,
}

impl<T: RealField> BilinearTable<T>
{
  /// `values` has a row for each knot of the first variable and a column for
  /// each knot of the second. Both sets of knots increase strictly and have at
  /// least one member; everything is finite, in any unit.
  pub fn new(first: Vec<T>, second: Vec<T>, values: DenseMatrix<T>)
    -> Result<Self, TableError<T>>
  {
    check_abscissae(&first, 1)?;
    check_abscissae(&second, 1)?;
    let (rows, columns) = (values.rows(), values.columns());
    if rows != first.len() || columns != second.len()
    {
      return Err(TableError::ShapeMismatch {
        rows, columns, first: first.len(), second: second.len() });
    }
    check_values((0..rows).flat_map(|i| values.row(i).iter().copied()))?;
    Ok(Self { first, second, values })
  }

  /// The value at `(first, second)`, in the unit of the values; NaN if either
  /// argument is NaN.
  pub fn value(&self, first: T, second: T) -> T
  {
    let row = locate(&self.first, first);
    let column = locate(&self.second, second);
    let along = |i: usize| between(
      self.values.get(i, column.lower), self.values.get(i, column.upper),
      column.fraction);
    between(along(row.lower), along(row.upper), row.fraction)
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  fn tabulate<F: Fn(f64, f64) -> f64>(f: F, first: &[f64], second: &[f64])
    -> BilinearTable<f64>
  {
    let rows: Vec<Vec<f64>> = first.iter()
      .map(|&x| second.iter().map(|&y| f(x, y)).collect()).collect();
    BilinearTable::new(
      first.to_vec(), second.to_vec(), DenseMatrix::from_rows(&rows).unwrap())
      .unwrap()
  }

  #[test]
  fn a_bilinear_function_is_reproduced()
  {
    let f = |x: f64, y: f64| 2.0 - 3.0 * x + 0.5 * y + 4.0 * x * y;
    let table = tabulate(f, &[0.0, 0.3, 2.0], &[-1.0, 0.5, 0.75, 4.0]);
    for i in 0..=40
    {
      for j in 0..=50
      {
        let (x, y) = (0.05 * i as f64, -1.0 + 0.1 * j as f64);
        // The values reach 40.
        let difference = (table.value(x, y) - f(x, y)).abs();
        assert!(difference <= 40.0 * 4.0 * f64::EPSILON, "{difference:e}");
      }
    }
  }

  #[test]
  fn knots_are_exact_and_the_edges_are_held()
  {
    let f = |x: f64, y: f64| (3.0 * x).sin() + y * y * y;
    let (first, second) = ([0.1, 0.4, 0.9], [-0.7, 0.2]);
    let table = tabulate(f, &first, &second);
    for x in first
    {
      for y in second
      {
        assert_eq!(table.value(x, y), f(x, y));
      }
    }
    assert_eq!(table.value(-5.0, 9.0), f(0.1, 0.2));
    assert_eq!(table.value(f64::INFINITY, -0.7), f(0.9, -0.7));
    // Beyond one edge only, the other variable still counts.
    assert_eq!(table.value(7.0, 0.0), table.value(0.9, 0.0));
    assert!(table.value(f64::NAN, 0.0).is_nan());
    assert!(table.value(0.3, f64::NAN).is_nan());
    assert!(table.value(-1.0, f64::NAN).is_nan());
  }

  #[test]
  fn the_two_variables_are_treated_alike()
  {
    let f = |x: f64, y: f64| (x - 0.2 * y).exp();
    let (first, second) = ([0.0, 0.7, 1.0], [0.0, 1.0, 5.0, 6.0]);
    let table = tabulate(f, &first, &second);
    let transposed = tabulate(|y, x| f(x, y), &second, &first);
    for i in 0..=20
    {
      for j in 0..=20
      {
        let (x, y) = (0.05 * i as f64, 0.3 * j as f64);
        let difference = (table.value(x, y) - transposed.value(y, x)).abs();
        assert!(difference <= 3.0 * 4.0 * f64::EPSILON, "{difference:e}");
      }
    }
  }

  #[test]
  fn there_is_no_jump_between_cells()
  {
    let table = tabulate(
      |x: f64, y: f64| (x * y).cos(), &[0.0, 1.0, 2.0], &[0.0, 1.0, 3.0]);
    let below = 1.0 - f64::EPSILON;
    for i in 0..=30
    {
      let t = 0.1 * i as f64;
      assert!((table.value(below, t) - table.value(1.0, t)).abs() <= 1.0e-15);
      assert!((table.value(t, below) - table.value(t, 1.0)).abs() <= 1.0e-15);
    }
  }

  #[test]
  fn a_single_row_is_a_table_of_one_variable()
  {
    let table = tabulate(|_, y| 2.0 * y, &[0.5], &[0.0, 1.0]);
    assert_eq!(table.value(-3.0, 0.25), 0.5);
    assert_eq!(table.value(3.0, 0.25), 0.5);
  }

  #[test]
  fn a_grid_and_values_that_do_not_fit_are_reported()
  {
    let square = DenseMatrix::<f64>::identity(2);
    let new = BilinearTable::<f64>::new;
    assert_eq!(
      new(vec![0.0, 1.0], vec![0.0, 1.0, 2.0], square.clone()),
      Err(TableError::ShapeMismatch {
        rows: 2, columns: 2, first: 2, second: 3 }));
    // As many values as knots, but the variables are exchanged.
    assert_eq!(
      new(vec![0.0, 1.0, 2.0], vec![0.0, 1.0], DenseMatrix::zeros(2, 3)),
      Err(TableError::ShapeMismatch {
        rows: 2, columns: 3, first: 3, second: 2 }));
    assert_eq!(
      new(vec![], vec![0.0], square.clone()),
      Err(TableError::TooFewKnots { found: 0, required: 1 }));
    assert_eq!(
      new(vec![0.0, 1.0], vec![1.0, 0.0], square.clone()),
      Err(TableError::NotIncreasing { index: 1, previous: 1.0, value: 0.0 }));
    let mut hole = square;
    hole.set(1, 0, f64::NAN);
    assert_eq!(
      new(vec![0.0, 1.0], vec![0.0, 1.0], hole.clone()),
      Err(TableError::ValueNotFinite { index: 2 }));
    // Between the rows the values differ by more than the largest number.
    hole.set(1, 0, 1.7e308);
    hole.set(0, 0, -1.7e308);
    assert_eq!(
      new(vec![0.0, 1.0], vec![0.0, 1.0], hole),
      Err(TableError::SpanTooLarge));
  }
}
