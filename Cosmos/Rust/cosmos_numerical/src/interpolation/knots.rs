//! What every table shares: valid knots, and the interval that holds a point.
//!
//! `documents/derivations/NumericalFoundations.md` section 7.

use crate::field::RealField;

/// Why a set of numbers is not a table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TableError<T>
{
  /// There are `found` knots; the interpolant needs `required` or more.
  TooFewKnots { found: usize, required: usize },
  /// There are more knots than a table of fixed capacity can hold.
  TooManyKnots { found: usize, capacity: usize },
  /// Every abscissa needs exactly one ordinate.
  LengthMismatch { abscissae: usize, ordinates: usize },
  /// A `rows x columns` matrix of values for `first x second` knots.
  ShapeMismatch
  {
    rows: usize, columns: usize, first: usize, second: usize,
  },
  /// The abscissa with this index is NaN or infinite.
  AbscissaNotFinite { index: usize },
  /// The value with this index, counted row by row, is NaN or infinite.
  ValueNotFinite { index: usize },
  /// The abscissa with this index is not above the one before it.
  NotIncreasing { index: usize, previous: T, value: T },
  /// The abscissae, or the values, spread over more than half the largest
  /// number. A difference between them could overflow, and the interpolant
  /// would then be wrong without a sign of it.
  SpanTooLarge,
  /// Between this knot and the next the slope exceeds the largest number.
  TooSteep { index: usize },
}

/// Check that there are at least `required` knots, one or more, all finite, in
/// strictly increasing order, and that no distance between them can overflow.
pub(super) fn check_abscissae<T: RealField>(abscissae: &[T], required: usize)
  -> Result<(), TableError<T>>
{
  if abscissae.len() < required
  {
    return Err(TableError::TooFewKnots { found: abscissae.len(), required });
  }
  if let Some(index) = abscissae.iter().position(|x| !x.is_finite())
  {
    return Err(TableError::AbscissaNotFinite { index });
  }
  for (index, pair) in abscissae.windows(2).enumerate()
  {
    if !(pair[0] < pair[1])
    {
      return Err(TableError::NotIncreasing {
        index: index + 1, previous: pair[0], value: pair[1] });
    }
  }
  check_span(abscissae[0], abscissae[abscissae.len() - 1])
}

/// Check that every value is finite and that no change between two of them can
/// overflow.
pub(super) fn check_values<T: RealField>(values: impl Iterator<Item = T>)
  -> Result<(), TableError<T>>
{
  let mut range = None;
  for (index, value) in values.enumerate()
  {
    if !value.is_finite()
    {
      return Err(TableError::ValueNotFinite { index });
    }
    let (lowest, highest) = range.unwrap_or((value, value));
    range = Some((lowest.minimum(value), highest.maximum(value)));
  }
  range.map_or(Ok(()), |(lowest, highest)| check_span(lowest, highest))
}

/// Twice the span has to be a number, because the slope at the end of a
/// monotone cubic adds up to two widths and another one (note 7.4).
fn check_span<T: RealField>(lowest: T, highest: T) -> Result<(), TableError<T>>
{
  let span = highest - lowest;
  if (span + span).is_finite() { Ok(()) } else { Err(TableError::SpanTooLarge) }
}

/// Check the knots of a function of one variable.
pub(super) fn check_knots<T: RealField>(
  abscissae: &[T], ordinates: &[T], required: usize)
  -> Result<(), TableError<T>>
{
  if abscissae.len() != ordinates.len()
  {
    return Err(TableError::LengthMismatch {
      abscissae: abscissae.len(), ordinates: ordinates.len() });
  }
  check_abscissae(abscissae, required)?;
  check_values(ordinates.iter().copied())
}

/// Where a point lies among the knots.
///
/// Between two knots `lower` and `upper` are neighbours and `fraction` runs
/// from 0 to 1. At or beyond an end both are the end knot and the fraction is
/// 0, so that `y[lower] + fraction * (y[upper] - y[lower])` returns its value
/// exactly. The fraction of a NaN is NaN.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Location<T>
{
  pub lower: usize,
  pub upper: usize,
  pub fraction: T,
}

/// Locate `x` among at least one, strictly increasing abscissae.
pub(super) fn locate<T: RealField>(abscissae: &[T], x: T) -> Location<T>
{
  let last = abscissae.len() - 1;
  if x <= abscissae[0]
  {
    return Location { lower: 0, upper: 0, fraction: T::zero() };
  }
  if x >= abscissae[last]
  {
    return Location { lower: last, upper: last, fraction: T::zero() };
  }
  if is_nan(x)
  {
    return Location { lower: 0, upper: 0, fraction: x };
  }
  let mut lower = 0;
  let mut upper = last;
  while upper - lower > 1
  {
    let middle = lower + (upper - lower) / 2;
    if abscissae[middle] <= x
    {
      lower = middle;
    }
    else
    {
      upper = middle;
    }
  }
  let fraction =
    (x - abscissae[lower]) / (abscissae[upper] - abscissae[lower]);
  Location { lower, upper, fraction }
}

/// Whether `x` is NaN, the one value without an order.
pub(super) fn is_nan<T: RealField>(x: T) -> bool
{
  x.partial_cmp(&x).is_none()
}

/// The value on the straight line between two knots.
pub(super) fn between<T: RealField>(lower: T, upper: T, fraction: T) -> T
{
  lower + fraction * (upper - lower)
}

#[cfg(test)]
mod tests
{
  use super::*;

  #[test]
  fn every_point_is_in_the_interval_to_its_right()
  {
    let knots = [-1.0, 0.0, 0.5, 2.0, 8.0, 9.0];
    for i in 0..knots.len() - 1
    {
      assert_eq!(
        locate(&knots, knots[i]).fraction, 0.0, "a knot is its own location");
      assert_eq!(locate(&knots, knots[i]).lower, i);
      let middle = locate(&knots, 0.5 * (knots[i] + knots[i + 1]));
      assert_eq!((middle.lower, middle.upper), (i, i + 1));
      assert_eq!(middle.fraction, 0.5);
    }
  }

  #[test]
  fn beyond_an_end_both_neighbours_are_the_end()
  {
    let knots = [1.0, 2.0, 4.0];
    for x in [-3.0, 1.0, f64::NEG_INFINITY]
    {
      let expected = Location { lower: 0, upper: 0, fraction: 0.0 };
      assert_eq!(locate(&knots, x), expected);
    }
    for x in [4.0, 100.0, f64::INFINITY]
    {
      let expected = Location { lower: 2, upper: 2, fraction: 0.0 };
      assert_eq!(locate(&knots, x), expected);
    }
    assert!(locate(&knots, f64::NAN).fraction.is_nan());
    assert!(locate(&[1.0], f64::NAN).fraction.is_nan());
  }
}
