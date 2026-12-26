//! Cross-language golden vectors (story 16). The C++ twin writes
//! `golden/numerics_{interpolation,bilinear}.tsv` with
//! `tools/emit_numerics_golden.cpp`.
//!
//! Both languages do the same operations in the same order, so the values agree
//! in every bit; only the sine in the two-dimensional map comes from a library.
//! The tolerances allow for another order: `8 eps` of the largest value, and
//! for slopes `32 eps` of the steepest secant, because the terms of the cubic's
//! slope add up to several secants. SciPy 1.18.1 (`interp`, Hermite spline,
//! `RegularGridInterpolator`), which evaluates other forms of the same
//! functions, stays within 2 and 4 of these units.

use crate::linear_algebra::dense_matrix::DenseMatrix;
use crate::linear_algebra::golden_tests::{number, rows, Worst};

use super::bilinear_table::BilinearTable;
use super::fixed_table::FixedTable;
use super::monotone_cubic::MonotoneCubic;
use super::piecewise_linear::PiecewiseLinear;

const INTERPOLATION: &str =
  include_str!("../../../golden/numerics_interpolation.tsv");
const BILINEAR: &str = include_str!("../../../golden/numerics_bilinear.tsv");

fn largest(values: impl Iterator<Item = f64>) -> f64
{
  values.fold(0.0, |largest, value| value.abs().max(largest))
}

#[test]
fn tables_of_one_variable_agree_with_the_cpp()
{
  // Slopes that differ by a factor of 8000, and data where no limit acts.
  let data = [
    (
      "steps",
      vec![0.0, 1.0, 1.1, 3.0, 3.5, 9.0],
      vec![0.0, 0.1, 5.1, 5.2, 80.0, 80.1],
    ),
    (
      "gentle",
      vec![-0.5, 1.0, 2.5, 4.5, 8.0],
      vec![1.0, 2.0, 2.5, 1.5, -3.0],
    ),
  ];
  let mut worst = Worst::default();
  let mut count = 0;
  for (name, knots, values) in data
  {
    let of_a_value = 8.0 * f64::EPSILON * largest(values.iter().copied());
    let steepest = largest(
      knots.windows(2).zip(values.windows(2))
        .map(|(x, y)| (y[1] - y[0]) / (x[1] - x[0])));
    let of_a_slope = 32.0 * f64::EPSILON * steepest;
    let fixed: FixedTable<f64, 8> = FixedTable::new(&knots, &values).unwrap();
    let linear = PiecewiseLinear::new(knots.clone(), values.clone()).unwrap();
    let cubic = MonotoneCubic::new(knots, values).unwrap();

    for row in rows(INTERPOLATION).filter(|row| row[0] == name)
    {
      let x = number(row[1]);
      for (k, computed, allowed) in [
        (2, linear.value(x), of_a_value),
        (3, linear.derivative(x), of_a_slope),
        (4, fixed.value(x), of_a_value),
        (5, cubic.value(x), of_a_value),
        (6, cubic.derivative(x), of_a_slope)]
      {
        worst.check(
          computed, number(row[k]), allowed,
          &format!("{name}, column {k} at {x}"));
      }
      count += 1;
    }
  }
  assert_eq!((count, rows(INTERPOLATION).count()), (237, 237));
  println!("interpolation: 237 rows, {} of the tolerance used", worst.0);
}

#[test]
fn the_table_of_two_variables_agrees_with_the_cpp()
{
  let first = vec![0.1, 0.4, 0.9];
  let second = vec![-0.7, 0.2, 1.0];
  let values: Vec<Vec<f64>> = first.iter()
    .map(|x: &f64| second.iter()
      .map(|y| (3.0 * x).sin() + y * y * y).collect())
    .collect();
  let allowed =
    8.0 * f64::EPSILON * largest(values.iter().flatten().copied());
  let table = BilinearTable::new(
    first, second, DenseMatrix::from_rows(&values).unwrap()).unwrap();

  let mut worst = Worst::default();
  for row in rows(BILINEAR)
  {
    let (x, y) = (number(row[0]), number(row[1]));
    worst.check(
      table.value(x, y), number(row[2]), allowed, &format!("({x}, {y})"));
  }
  assert_eq!(rows(BILINEAR).count(), 130);
  println!("bilinear: 130 rows, {} of the tolerance used", worst.0);
}
