//! Straight lines between the knots of a table.
//!
//! The error on a smooth function is at most `h^2 max|f''| / 8` for knots a
//! distance `h` apart: `documents/derivations/NumericalFoundations.md`
//! section 7.1. C++ twin:
//! `Cosmos/Source/Numerical/Interpolation/PiecewiseLinear.h`.

use super::knots::{between, check_knots, is_nan, locate, TableError};
use crate::field::RealField;

/// A function given at knots, linear between them and constant beyond them.
///
/// Holding the end values is an extrapolation with zero slope. Whether that
/// is physics or a mistake depends on the quantity, so the caller must know
/// the range of its table.
#[derive(Clone, Debug, PartialEq)]
pub struct PiecewiseLinear<T>
{
  abscissae: Vec<T>,
  ordinates: Vec<T>,
}

impl<T: RealField> PiecewiseLinear<T>
{
  /// A table from strictly increasing abscissae and as many ordinates, all
  /// finite, each in any unit. One knot makes a constant.
  pub fn new(abscissae: Vec<T>, ordinates: Vec<T>)
    -> Result<Self, TableError<T>>
  {
    check_knots(&abscissae, &ordinates, 1)?;
    Ok(Self { abscissae, ordinates })
  }

  /// The knots, in the unit of the argument.
  pub fn abscissae(&self) -> &[T]
  {
    &self.abscissae
  }

  /// The tabulated values.
  pub fn ordinates(&self) -> &[T]
  {
    &self.ordinates
  }

  /// The value at `x`, in the unit of the ordinates; NaN for NaN.
  pub fn value(&self, x: T) -> T
  {
    let at = locate(&self.abscissae, x);
    between(self.ordinates[at.lower], self.ordinates[at.upper], at.fraction)
  }

  /// The slope at `x`, in the unit of ordinate over abscissa. At a knot it is
  /// the slope to the right, at the last knot the slope to the left, and
  /// outside the table zero.
  pub fn derivative(&self, x: T) -> T
  {
    let (knots, values) = (&self.abscissae, &self.ordinates);
    let last = knots.len() - 1;
    if is_nan(x)
    {
      return x;
    }
    if last == 0 || x < knots[0] || x > knots[last]
    {
      return T::zero();
    }
    let i = locate(knots, x).lower.min(last - 1);
    (values[i + 1] - values[i]) / (knots[i + 1] - knots[i])
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  /// `count` knots at equal distances over `[lower, upper]`.
  fn tabulate<F: Fn(f64) -> f64>(f: F, lower: f64, upper: f64, count: usize)
    -> PiecewiseLinear<f64>
  {
    let knots: Vec<f64> = (0..count)
      .map(|i| lower + (upper - lower) * i as f64 / (count - 1) as f64)
      .collect();
    let values = knots.iter().map(|&x| f(x)).collect();
    PiecewiseLinear::new(knots, values).unwrap()
  }

  #[test]
  fn knots_are_exact_and_the_ends_are_held()
  {
    let knots: Vec<f64> = vec![0.1, 0.3, 0.7, 1.9];
    let values: Vec<f64> = vec![5.3, -0.1, 0.2, 7.7];
    let table = PiecewiseLinear::new(knots.clone(), values.clone()).unwrap();
    for (&x, &y) in knots.iter().zip(&values)
    {
      assert_eq!(table.value(x), y);
    }
    // Also at the end, where 1e16 + (1 - 1e16) is not 1.
    let falling =
      PiecewiseLinear::new(vec![0.0, 1.0], vec![1.0e16, 1.0]).unwrap();
    assert_eq!(falling.value(1.0), 1.0);
    assert!((table.value(0.5) - 0.05).abs() <= 1.0e-16);
    for x in [0.0, -1.0e300, f64::NEG_INFINITY]
    {
      assert_eq!((table.value(x), table.derivative(x)), (5.3, 0.0));
    }
    for x in [2.0, 1.0e300, f64::INFINITY]
    {
      assert_eq!((table.value(x), table.derivative(x)), (7.7, 0.0));
    }
    assert!(table.value(f64::NAN).is_nan());
    assert!(table.derivative(f64::NAN).is_nan());
    assert_eq!(table.abscissae(), &knots[..]);
    assert_eq!(table.ordinates(), &values[..]);
  }

  #[test]
  fn the_derivative_is_the_slope_of_the_interval()
  {
    let table =
      PiecewiseLinear::new(vec![0.0, 1.0, 3.0], vec![0.0, 2.0, 1.0]).unwrap();
    for (x, slope) in [(0.0, 2.0), (0.9, 2.0), (1.0, -0.5), (3.0, -0.5)]
    {
      assert_eq!(table.derivative(x), slope, "at {x}");
    }
  }

  #[test]
  fn one_knot_is_a_constant()
  {
    let table = PiecewiseLinear::new(vec![2.0], vec![9.0]).unwrap();
    for x in [-1.0, 2.0, 5.0]
    {
      assert_eq!((table.value(x), table.derivative(x)), (9.0, 0.0));
    }
    assert!(table.value(f64::NAN).is_nan());
  }

  #[test]
  fn the_error_is_second_order_and_within_its_bound()
  {
    // |f - p| <= h^2 max|f''| / 8 with f = sin, max|f''| = 1.
    let mut errors = Vec::new();
    for intervals in [10, 20, 40, 80]
    {
      let table = tabulate(f64::sin, 0.0, 3.0, intervals + 1);
      let h = 3.0 / intervals as f64;
      let mut largest = 0.0_f64;
      for i in 0..=3000
      {
        let x = 0.001 * i as f64;
        largest = largest.max((table.value(x) - x.sin()).abs());
      }
      assert!(largest <= h * h / 8.0, "{largest:e} with h = {h}");
      errors.push(largest);
    }
    for pair in errors.windows(2)
    {
      let order = (pair[0] / pair[1]).log2();
      assert!((order - 2.0).abs() <= 0.05, "order {order}");
    }
  }

  #[test]
  fn what_is_not_a_table_is_reported()
  {
    let new = PiecewiseLinear::<f64>::new;
    assert_eq!(
      new(vec![], vec![]),
      Err(TableError::TooFewKnots { found: 0, required: 1 }));
    assert_eq!(
      new(vec![1.0, 2.0], vec![1.0]),
      Err(TableError::LengthMismatch { abscissae: 2, ordinates: 1 }));
    assert_eq!(
      new(vec![1.0, 1.0], vec![0.0, 0.0]),
      Err(TableError::NotIncreasing { index: 1, previous: 1.0, value: 1.0 }));
    assert_eq!(
      new(vec![0.0, 2.0, 1.0], vec![0.0; 3]),
      Err(TableError::NotIncreasing { index: 2, previous: 2.0, value: 1.0 }));
    assert_eq!(
      new(vec![0.0, f64::INFINITY], vec![0.0; 2]),
      Err(TableError::AbscissaNotFinite { index: 1 }));
    assert_eq!(
      new(vec![0.0, 1.0], vec![f64::NAN, 0.0]),
      Err(TableError::ValueNotFinite { index: 0 }));
  }

  #[test]
  fn a_span_that_overflows_is_refused_and_a_wide_one_is_read_correctly()
  {
    // 3.4e308 is not a number of this precision. The fraction would be
    // 1.7e308 / infinity = 0 and the value in the middle 0 instead of 1/2.
    let new = PiecewiseLinear::<f64>::new;
    let wide = vec![-1.7e308, 1.7e308];
    assert_eq!(
      new(wide.clone(), vec![0.0, 1.0]), Err(TableError::SpanTooLarge));
    assert_eq!(new(vec![0.0, 1.0], wide), Err(TableError::SpanTooLarge));
    let widest = vec![-4.0e307, 4.0e307];
    assert_eq!(new(widest.clone(), vec![0.0, 1.0]).unwrap().value(0.0), 0.5);
    let table = new(vec![0.0, 1.0], widest).unwrap();
    assert_eq!((table.value(0.0), table.value(0.5)), (-4.0e307, 0.0));
  }
}
