//! The error function, which the free-molecular traction needs and Rust's
//! standard library does not have. Note, section 15.
//!
//! C++ twin: `std::erf`.

use cosmos_numerical::field::RealField;

/// Below this magnitude the series is summed, above it the continued fraction.
const SERIES_LIMIT: f64 = 3.0;
/// From this magnitude on, `1 - erf` is below 2.2e-17.
const SATURATION: f64 = 6.0;
/// More terms than the series needs at `SERIES_LIMIT` in double precision (51).
const SERIES_TERMS: usize = 80;
/// Depth of the continued fraction: at `SERIES_LIMIT` its error is below 1e-17.
const FRACTION_DEPTH: usize = 40;

/// `erf x = (2/sqrt(pi)) int_0^x exp(-t^2) dt`, dimensionless, to a few units of
/// rounding.
pub fn error_function<T: RealField>(x: T) -> T
{
  let magnitude = x.absolute_value();
  let value = if magnitude >= T::from_f64(SATURATION)
  {
    T::one()
  }
  else if magnitude < T::from_f64(SERIES_LIMIT)
  {
    positive_series(magnitude)
  }
  else
  {
    T::one() - complement_by_continued_fraction(magnitude)
  };
  if x < T::zero()
  {
    -value
  }
  else
  {
    value
  }
}

/// `(2/sqrt(pi)) exp(-x^2) sum 2^n x^(2n+1) / (2n+1)!!` for `x >= 0`. No term is
/// negative, so nothing cancels.
fn positive_series<T: RealField>(x: T) -> T
{
  let two = T::from_f64(2.0);
  let doubled_square = two * x * x;
  let mut term = x;
  let mut sum = x;
  let mut odd = T::one();
  for _ in 0..SERIES_TERMS
  {
    odd = odd + two;
    term = term * doubled_square / odd;
    let next = sum + term;
    if next == sum
    {
      break;
    }
    sum = next;
  }
  two / T::pi().square_root() * (-x * x).exponential() * sum
}

/// `erfc x = exp(-x^2)/sqrt(pi) / (x + (1/2)/(x + (2/2)/(x + (3/2)/(x + ...))))`.
fn complement_by_continued_fraction<T: RealField>(x: T) -> T
{
  let half = T::from_f64(0.5);
  let mut denominator = x;
  for k in (1..=FRACTION_DEPTH).rev()
  {
    denominator = x + T::from_f64(k as f64) * half / denominator;
  }
  (-x * x).exponential() / (T::pi().square_root() * denominator)
}

#[cfg(test)]
mod tests
{
  use super::*;

  /// SciPy 1.18.1, `scipy.special.erf`.
  const VALUES: [(f64, f64); 9] = [
    (1.0e-9, 1.1283791670955127e-9),
    (0.1, 0.1124629160182849),
    (0.5, 0.5204998778130465),
    (1.0, 0.8427007929497148),
    (2.0, 0.9953222650189527),
    (2.999999, 0.999977909363748),
    (3.0, 0.9999779095030014),
    (4.0, 0.9999999845827421),
    (5.5, 0.9999999999999927),
  ];

  #[test]
  fn values_agree_with_an_independent_library()
  {
    for (x, expected) in VALUES
    {
      let value = error_function(x);
      assert!((value - expected).abs() <= 1.0e-15 * expected, "{x}: {value}");
      assert_eq!(error_function(-x), -value, "odd");
    }
    assert_eq!(error_function(0.0_f64), 0.0);
    assert_eq!(error_function(40.0_f64), 1.0);
    assert!(error_function(f64::NAN).is_nan());
  }

  /// The derivative is known, so the integral of it is a check that does not
  /// use another implementation: a fourth-order rule on both sides of the
  /// change of method.
  #[test]
  fn differences_integrate_the_gaussian()
  {
    let gaussian = |t: f64| 2.0 / core::f64::consts::PI.sqrt() * (-t * t).exp();
    let h = 0.01;
    let mut x = -4.0;
    while x < 6.5
    {
      let simpson =
        h / 6.0 * (gaussian(x) + 4.0 * gaussian(x + 0.5 * h) + gaussian(x + h));
      let difference = error_function(x + h) - error_function(x);
      assert!((difference - simpson).abs() < 5.0e-12, "x = {x}");
      x += h;
    }
  }

  #[test]
  fn single_precision_is_accurate_to_its_rounding()
  {
    for (x, expected) in VALUES
    {
      let value = error_function(x as f32) as f64;
      assert!((value - expected).abs() <= 3.0e-7 * expected, "{x}: {value}");
    }
  }
}
