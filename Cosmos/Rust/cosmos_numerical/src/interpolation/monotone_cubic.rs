//! A smooth curve through a table that never overshoots its data.
//!
//! A cubic on each interval with slopes limited after Fritsch and Carlson:
//! where the data rise the curve rises, and it turns only at a knot. So a
//! table that can be inverted stays invertible. The proof and the choice of
//! slopes are in `documents/derivations/NumericalFoundations.md` section 7.4.
//! C++ twin: `Cosmos/Source/Numerical/Interpolation/MonotoneCubic.h`.

use super::knots::{between, check_knots, is_nan, locate, TableError};
use crate::field::RealField;

/// A continuously differentiable function given at knots, monotone wherever
/// the data are, and constant beyond the ends.
#[derive(Clone, Debug, PartialEq)]
pub struct MonotoneCubic<T>
{
  abscissae: Vec<T>,
  ordinates: Vec<T>,
  slopes: Vec<T>,
}

impl<T: RealField> MonotoneCubic<T>
{
  /// A curve through at least two knots with strictly increasing abscissae,
  /// all finite, each in any unit.
  pub fn new(abscissae: Vec<T>, ordinates: Vec<T>)
    -> Result<Self, TableError<T>>
  {
    check_knots(&abscissae, &ordinates, 2)?;
    let widths: Vec<T> =
      abscissae.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let secants: Vec<T> = ordinates.windows(2).zip(&widths)
      .map(|(pair, &width)| (pair[1] - pair[0]) / width).collect();
    let mut slopes = three_point_slopes(&widths, &secants);
    limit(&mut slopes, &secants);
    let curve = Self { abscissae, ordinates, slopes };
    let too_steep = |&interval: &usize|
    {
      let (first, second, third) = curve.coefficients(interval);
      !(first.is_finite() && second.is_finite() && third.is_finite())
    };
    match (0..secants.len()).find(too_steep)
    {
      Some(index) => Err(TableError::TooSteep { index }),
      None => Ok(curve),
    }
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

  /// The slope of the curve at each knot, in the unit of ordinate over
  /// abscissa.
  pub fn slopes(&self) -> &[T]
  {
    &self.slopes
  }

  /// The value at `x`, in the unit of the ordinates; NaN for NaN.
  pub fn value(&self, x: T) -> T
  {
    let at = locate(&self.abscissae, x);
    let (left, right) = (self.ordinates[at.lower], self.ordinates[at.upper]);
    if at.lower == at.upper
    {
      return between(left, right, at.fraction);
    }
    let (first, second, third) = self.coefficients(at.lower);
    let t = at.fraction;
    left + (x - self.abscissae[at.lower]) * (first + t * (second + t * third))
  }

  /// The slope at `x`, in the unit of ordinate over abscissa. At the two ends
  /// it is the slope from inside, and beyond them zero.
  pub fn derivative(&self, x: T) -> T
  {
    let last = self.abscissae.len() - 1;
    if is_nan(x)
    {
      return x;
    }
    if x < self.abscissae[0] || x > self.abscissae[last]
    {
      return T::zero();
    }
    let at = locate(&self.abscissae, x);
    if at.lower == last
    {
      return self.slopes[last];
    }
    let (first, second, third) = self.coefficients(at.lower);
    let (two, three) = (T::from_f64(2.0), T::from_f64(3.0));
    let t = at.fraction;
    first + t * (two * second + t * three * third)
  }

  /// On interval `i`, with `t` from 0 to 1 across it, the curve is
  /// `y_i + (x - x_i) (first + second t + third t^2)`.
  fn coefficients(&self, i: usize) -> (T, T, T)
  {
    let secant = (self.ordinates[i + 1] - self.ordinates[i])
      / (self.abscissae[i + 1] - self.abscissae[i]);
    let (left, right) = (self.slopes[i], self.slopes[i + 1]);
    let (two, three) = (T::from_f64(2.0), T::from_f64(3.0));
    (
      left,
      three * secant - two * left - right,
      left + right - two * secant,
    )
  }
}

/// Whether two numbers are both positive or both negative.
fn same_strict_sign<T: RealField>(a: T, b: T) -> bool
{
  let zero = T::zero();
  (a > zero && b > zero) || (a < zero && b < zero)
}

/// The slope at each knot of the parabola through it and its neighbours, or
/// zero where the data turn or stand still.
fn three_point_slopes<T: RealField>(widths: &[T], secants: &[T]) -> Vec<T>
{
  let last = secants.len();
  let mut slopes = vec![T::zero(); last + 1];
  if last == 1
  {
    return vec![secants[0]; 2];
  }
  for k in 1..last
  {
    if same_strict_sign(secants[k - 1], secants[k])
    {
      slopes[k] = (widths[k] * secants[k - 1] + widths[k - 1] * secants[k])
        / (widths[k - 1] + widths[k]);
    }
  }
  let end = |width: T, next_width: T, secant: T, next_secant: T|
  {
    let two = T::from_f64(2.0);
    let slope =
      ((two * width + next_width) * secant - width * next_secant)
        / (width + next_width);
    if same_strict_sign(slope, secant) { slope } else { T::zero() }
  };
  slopes[0] = end(widths[0], widths[1], secants[0], secants[1]);
  slopes[last] = end(
    widths[last - 1], widths[last - 2], secants[last - 1], secants[last - 2]);
  slopes
}

/// Shorten slopes until, on every interval, the pair of slopes over the secant
/// lies in the disc of radius 3.
fn limit<T: RealField>(slopes: &mut [T], secants: &[T])
{
  let radius = T::from_f64(3.0);
  let factors: Vec<T> = secants.iter().enumerate().map(|(i, &secant)|
  {
    if secant == T::zero()
    {
      // Both slopes are zero already.
      return T::one();
    }
    let (left, right) = (slopes[i] / secant, slopes[i + 1] / secant);
    let distance = (left * left + right * right).square_root();
    if distance > radius { radius / distance } else { T::one() }
  }).collect();
  let last = secants.len();
  for (k, slope) in slopes.iter_mut().enumerate()
  {
    let before = factors[k.max(1) - 1];
    let after = factors[k.min(last - 1)];
    *slope = *slope * before.minimum(after);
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
    fn uniform(&mut self) -> f64
    {
      self.0 = self.0
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
      (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
  }

  /// The largest fall between neighbours of a fine sample.
  fn largest_fall(curve: &MonotoneCubic<f64>, points: usize) -> f64
  {
    let knots = curve.abscissae();
    let mut largest = 0.0_f64;
    for pair in knots.windows(2)
    {
      let mut previous = curve.value(pair[0]);
      for i in 1..=points
      {
        let x = pair[0] + (pair[1] - pair[0]) * i as f64 / points as f64;
        let value = curve.value(x.min(pair[1]));
        largest = largest.max(previous - value);
        previous = value;
      }
    }
    largest
  }

  #[test]
  fn monotone_data_give_a_monotone_curve()
  {
    let mut lcg = Lcg(1980);
    for _ in 0..200
    {
      // Steps between zero and one and, one time in four, no step at all or
      // a step a thousand times as large.
      let (mut x, mut y) = (0.0, 0.0);
      let (mut knots, mut values) = (vec![x], vec![y]);
      for _ in 0..12
      {
        x += 0.01 + lcg.uniform().powi(3);
        y += match (8.0 * lcg.uniform()) as usize
        {
          0 => 0.0,
          1 => 1.0e3 * lcg.uniform(),
          _ => lcg.uniform(),
        };
        knots.push(x);
        values.push(y);
      }
      let rising = MonotoneCubic::new(knots.clone(), values.clone()).unwrap();
      let fall = largest_fall(&rising, 100);
      assert!(fall <= 4.0 * f64::EPSILON * y, "fall {fall:e} of {y}");
      assert!(rising.slopes().iter().all(|&slope| slope >= 0.0));
      // No value leaves the range of its interval.
      for i in 0..12
      {
        for j in 0..=20
        {
          let x = knots[i] + (knots[i + 1] - knots[i]) * j as f64 / 20.0;
          let value = rising.value(x);
          assert!(value >= values[i] - 4.0 * f64::EPSILON * y);
          assert!(value <= values[i + 1] + 4.0 * f64::EPSILON * y);
        }
      }
    }
  }

  #[test]
  fn the_limiter_is_what_prevents_the_overshoot()
  {
    // A shoulder: a gentle slope next to a steep one. The parabola through
    // the first three knots gives the second a slope of 45.9, over nine times
    // the secant 0.1 of the interval before it.
    let knots = vec![0.0, 1.0, 1.1, 3.0];
    let values = vec![0.0, 0.1, 5.1, 5.2];
    let curve = MonotoneCubic::new(knots.clone(), values.clone()).unwrap();
    assert!(largest_fall(&curve, 1000) <= 4.0 * f64::EPSILON * 5.2);

    let widths = [1.0, 0.1, 1.9];
    let secants: Vec<f64> =
      (0..3).map(|i| (values[i + 1] - values[i]) / widths[i]).collect();
    let unlimited = MonotoneCubic {
      abscissae: knots, ordinates: values,
      slopes: three_point_slopes(&widths, &secants) };
    assert!(largest_fall(&unlimited, 1000) >= 1.0e-3);
  }

  #[test]
  fn the_condition_for_monotonicity_is_met_on_every_interval()
  {
    // Note 7.4: slope over secant within the disc of radius 3.
    for (knots, values) in [
      (
        vec![0.0, 1.0, 1.1, 3.0, 3.5, 9.0],
        vec![0.0, 0.1, 5.1, 5.2, 80.0, 80.1],
      ),
      // The secants 1, 100, 1.
      (vec![0.0, 1.0, 2.0, 3.0], vec![0.0, 1.0, 101.0, 102.0])]
    {
      let curve = MonotoneCubic::new(knots.clone(), values.clone()).unwrap();
      for i in 0..knots.len() - 1
      {
        let secant = (values[i + 1] - values[i]) / (knots[i + 1] - knots[i]);
        let (a, b) =
          (curve.slopes()[i] / secant, curve.slopes()[i + 1] / secant);
        assert!(a >= 0.0 && b >= 0.0);
        assert!(a * a + b * b <= 9.0 * (1.0 + 4.0 * f64::EPSILON), "{a} {b}");
      }
    }
  }

  #[test]
  fn a_falling_table_is_the_negative_of_a_rising_one()
  {
    // Steps of every kind, plateaus and turns among them. To change the sign
    // of all ordinates is exact, so no digit may differ.
    let mut lcg = Lcg(74);
    for _ in 0..100
    {
      let (mut x, mut y) = (0.0, 0.0);
      let (mut knots, mut values) = (vec![x], vec![y]);
      for _ in 0..10
      {
        x += [0.5, 1.0, 4.0][(3.0 * lcg.uniform()) as usize];
        y += [0.0, 0.0, 1.0, 2.5, 100.0, -3.0][(6.0 * lcg.uniform()) as usize];
        knots.push(x);
        values.push(y);
      }
      let curve = MonotoneCubic::new(knots.clone(), values.clone()).unwrap();
      let negative = MonotoneCubic::new(
        knots.clone(), values.iter().map(|y| -y).collect()).unwrap();
      for i in 0..=100
      {
        let at = 0.01 * i as f64 * x;
        assert_eq!(negative.value(at), -curve.value(at));
        assert_eq!(negative.derivative(at), -curve.derivative(at));
      }
      for i in 0..10
      {
        if values[i] == values[i + 1]
        {
          assert_eq!(curve.slopes()[i..i + 2], [0.0, 0.0]);
          assert_eq!(negative.slopes()[i..i + 2], [0.0, 0.0]);
        }
      }
    }
  }

  #[test]
  fn a_turn_in_the_data_is_a_turn_of_the_curve_at_that_knot()
  {
    let curve = MonotoneCubic::new(
      vec![0.0, 1.0, 2.0, 4.0], vec![0.0, 3.0, 2.0, 2.0]).unwrap();
    assert_eq!(curve.slopes()[1], 0.0);
    for i in 0..=400
    {
      let value = curve.value(0.01 * i as f64);
      assert!((0.0..=3.0 + 4.0 * f64::EPSILON).contains(&value), "{value}");
    }
    // Equal neighbours are joined by a horizontal line.
    assert_eq!(curve.value(3.1), 2.0);
    assert_eq!(curve.derivative(3.1), 0.0);
  }

  #[test]
  fn knots_are_exact_the_ends_are_held_and_the_slope_is_continuous()
  {
    let knots = vec![0.0, 0.5, 2.0, 2.25, 5.0];
    let values = vec![1.0, 1.5, 4.0, 9.0, 9.5];
    let curve = MonotoneCubic::new(knots.clone(), values.clone()).unwrap();
    for (k, &x) in knots.iter().enumerate()
    {
      assert_eq!(curve.value(x), values[k]);
      assert_eq!(curve.derivative(x), curve.slopes()[k]);
      if k > 0
      {
        let just_below = x * (1.0 - f64::EPSILON);
        assert!((curve.value(just_below) - values[k]).abs() <= 1.0e-13);
        let jump = curve.derivative(just_below) - curve.slopes()[k];
        assert!(jump.abs() <= 1.0e-12, "{jump:e} at {x}");
      }
    }
    for (x, value) in [(-1.0, 1.0), (f64::NEG_INFINITY, 1.0), (6.0, 9.5)]
    {
      assert_eq!((curve.value(x), curve.derivative(x)), (value, 0.0));
    }
    assert!(curve.value(f64::NAN).is_nan());
    assert!(curve.derivative(f64::NAN).is_nan());
  }

  #[test]
  fn the_derivative_is_the_derivative_of_the_value()
  {
    let curve = MonotoneCubic::<f64>::new(
      vec![0.0, 0.5, 2.0, 2.25, 5.0], vec![1.0, 1.5, 4.0, 9.0, 9.5]).unwrap();
    let h = 1.0e-5;
    for x in [0.1, 0.4, 1.0, 1.9, 2.1, 3.0, 4.9]
    {
      let difference = (curve.value(x + h) - curve.value(x - h)) / (2.0 * h);
      assert!((difference - curve.derivative(x)).abs() <= 1.0e-6, "at {x}");
    }
  }

  #[test]
  fn smooth_data_are_followed_to_third_order()
  {
    let error = |intervals: usize|
    {
      let knots: Vec<f64> =
        (0..=intervals).map(|i| i as f64 / intervals as f64).collect();
      let values = knots.iter().map(|x| x.exp()).collect();
      let curve = MonotoneCubic::new(knots, values).unwrap();
      (0..=2000).map(|i| i as f64 / 2000.0)
        .map(|x| (curve.value(x) - x.exp()).abs())
        .fold(0.0_f64, f64::max)
    };
    let errors = [error(10), error(20), error(40), error(80)];
    for pair in errors.windows(2)
    {
      let order = (pair[0] / pair[1]).log2();
      assert!((2.8..=3.2).contains(&order), "order {order} of {errors:?}");
    }
  }

  #[test]
  fn a_parabola_is_reproduced_on_unequal_intervals()
  {
    // The slope at every knot, the ends included, is that of the parabola
    // through three knots. For x^2 it is 2x, and the cubic is x^2 itself, also
    // next to the vertex, where one slope is twice the secant and the other 0.
    let knots = vec![0.0, 1.0, 1.5, 3.0, 3.25, 5.0, 5.125];
    let values = knots.iter().map(|x| x * x).collect();
    let curve = MonotoneCubic::<f64>::new(knots.clone(), values).unwrap();
    for (&x, &slope) in knots.iter().zip(curve.slopes())
    {
      assert!((slope - 2.0 * x).abs() <= 16.0 * f64::EPSILON * slope);
    }
    for i in 0..=100
    {
      let x = 0.05125 * i as f64;
      let error = (curve.value(x) - x * x).abs();
      assert!(error <= 16.0 * f64::EPSILON * x * x, "{error:e} at {x}");
    }
    assert_eq!(curve.derivative(5.125), curve.slopes()[6]);
  }

  #[test]
  fn the_mirrored_table_gives_the_mirrored_curve()
  {
    // Powers of two and small integers, so that mirroring is exact.
    let knots: Vec<f64> = vec![0.0, 1.0, 1.25, 3.0, 4.0];
    let values: Vec<f64> = vec![0.0, 0.25, 5.0, 5.5, 80.0];
    let curve = MonotoneCubic::new(knots.clone(), values.clone()).unwrap();
    let mirrored = MonotoneCubic::new(
      knots.iter().rev().map(|x| -x).collect(),
      values.iter().rev().map(|y| -y).collect()).unwrap();
    let backwards = mirrored.slopes().iter().rev();
    for (slope, other) in curve.slopes().iter().zip(backwards)
    {
      assert!((slope - other).abs() <= 4.0 * f64::EPSILON * slope.abs());
    }
  }

  #[test]
  fn two_knots_make_a_straight_line_and_one_is_too_few()
  {
    let line = MonotoneCubic::new(vec![1.0, 3.0], vec![2.0, 6.0]).unwrap();
    assert_eq!(line.value(1.5), 3.0);
    assert_eq!(line.derivative(2.0), 2.0);
    assert_eq!(
      MonotoneCubic::new(vec![1.0], vec![2.0]),
      Err(TableError::TooFewKnots { found: 1, required: 2 }));
    assert_eq!(
      MonotoneCubic::new(vec![1.0, 0.5], vec![2.0, 3.0]),
      Err(TableError::NotIncreasing { index: 1, previous: 1.0, value: 0.5 }));
  }

  #[test]
  fn extreme_steps_stay_finite()
  {
    // Neighbouring secants 300 orders of magnitude apart, and knots so close
    // that the square of their distance underflows.
    let curve = MonotoneCubic::new(
      vec![0.0, 1.0, 1.0 + 1.0e-10, 2.0], vec![0.0, 1.0e-200, 1.0e100, 2.0e100])
      .unwrap();
    assert!(largest_fall(&curve, 50) <= 4.0 * f64::EPSILON * 2.0e100);
    let close = MonotoneCubic::<f64>::new(
      vec![0.0, 1.0e-200, 2.0e-200], vec![0.0, 1.0, 4.0]).unwrap();
    assert!((close.value(1.5e-200) - 2.25).abs() <= 0.1);
    // The sum of the two widths would overflow and the slope between them
    // vanish.
    assert_eq!(
      MonotoneCubic::new(vec![-1.0e308, 0.0, 1.0e308], vec![0.0, 1.0, 2.0]),
      Err(TableError::SpanTooLarge));
    // This span is a number and twice the span is not.
    assert_eq!(
      MonotoneCubic::new(vec![-0.5e308, 0.0, 0.5e308], vec![0.0, 1.0, 2.0]),
      Err(TableError::SpanTooLarge));
    // A slope of 1e400 is not a number of this precision. One of 8e307 is, but
    // three times that, a coefficient between two plateaus, is not.
    for (width, step) in [(1.0e-10, 1.0e300), (1.0, 8.0e307)]
    {
      assert_eq!(
        MonotoneCubic::new(
          vec![0.0, 1.0, 1.0 + width, 3.0], vec![0.0, 0.0, step, step]),
        Err(TableError::TooSteep { index: 1 }));
    }
  }
}
