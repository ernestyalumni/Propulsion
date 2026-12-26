//! Bessel functions J_m of integer order and the roots of J_m', which fix the
//! transverse modes of a round chamber (note, §2.2 and §2.3).
//!
//! J_m comes from Bessel's integral by the trapezoidal rule. The integrand is
//! periodic and analytic, so the error of N points is J_{N-m}(x) and smaller
//! terms of the same kind: below 1e-19 with the N used here. Tables to compare
//! with: SciPy, see the tests. C++ twin: `CombustionStability/Bessel.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::root_finding::bracketed::brent_root;

use super::CombustionStabilityError;

/// The highest order m, and the highest index of a root, that is accepted. An
/// estimate whose only purpose is to catch a wrong argument.
pub const MAXIMUM_ORDER: usize = 100;

/// Beyond this |x| the functions return NaN, because the number of points grows
/// with x. No accepted mode needs it: the last root is 461. An estimate.
pub const MAXIMUM_ARGUMENT: f64 = 1.0e6;

/// Points beyond m + 1.5 x (note, §2.2).
const ADDITIONAL_POINTS: usize = 30;

const MAXIMUM_ROOT_ITERATIONS: usize = 100;

/// The mean over one turn of f(theta, m theta - x sin theta).
fn trapezoidal_mean<T: RealField, F: Fn(T, T) -> T>(
  order: usize,
  x: T,
  f: F) -> T
{
  if !(x.absolute_value() <= T::from_f64(MAXIMUM_ARGUMENT))
  {
    return T::from_f64(f64::NAN);
  }
  let magnitude = (T::from_f64(1.5) * x.absolute_value()).to_f64().ceil();
  let points = order + magnitude as usize + ADDITIONAL_POINTS;
  let step = T::from_f64(2.0) * T::pi() / T::from_f64(points as f64);
  let mut sum = T::zero();
  for j in 0..points
  {
    let sine = (T::from_f64(j as f64) * step).sine();
    let turns = T::from_f64(((order * j) % points) as f64) * step;
    sum = sum + f(sine, turns - x * sine);
  }
  sum / T::from_f64(points as f64)
}

/// J_m(x) for x of either sign up to [`MAXIMUM_ARGUMENT`]; the error is a few
/// machine epsilons, absolute. The work grows as m + 1.5 |x|.
pub fn bessel_j<T: RealField>(order: usize, x: T) -> T
{
  trapezoidal_mean(order, x, |_, angle| angle.cosine())
}

/// d J_m / d x.
pub fn bessel_j_derivative<T: RealField>(order: usize, x: T) -> T
{
  trapezoidal_mean(order, x, |sine, angle| sine * angle.sine())
}

/// The root of J_m' that belongs to `nodal_circles` rings of zero pressure:
/// alpha_{m,n} (note, §2.1). For m = 0 and no nodal circle it is 0, the uniform
/// pressure; otherwise it is positive.
pub fn stationary_point<T: RealField>(
  order: usize,
  nodal_circles: usize) -> Result<T, CombustionStabilityError>
{
  if order > MAXIMUM_ORDER || nodal_circles > MAXIMUM_ORDER
  {
    return Err(CombustionStabilityError::ModeOrderTooHigh);
  }
  if order == 0 && nodal_circles == 0
  {
    return Ok(T::zero());
  }
  // For m = 0 the first positive root already has one nodal circle.
  let mut roots_to_pass =
    if order == 0 { nodal_circles - 1 } else { nodal_circles };
  // No root lies below the start, and two roots are more than 2.69 apart, so a
  // step of 1 never contains two.
  let mut lower = T::from_f64(order.max(1) as f64);
  let mut derivative_at_lower = bessel_j_derivative(order, lower);
  loop
  {
    let upper = lower + T::one();
    let derivative_at_upper = bessel_j_derivative(order, upper);
    if (derivative_at_lower > T::zero()) != (derivative_at_upper > T::zero())
    {
      if roots_to_pass == 0
      {
        return brent_root(
          |x| bessel_j_derivative(order, x),
          lower,
          upper,
          T::zero(),
          MAXIMUM_ROOT_ITERATIONS,
        ).map_err(|_| CombustionStabilityError::ModeOrderTooHigh);
      }
      roots_to_pass -= 1;
    }
    lower = upper;
    derivative_at_lower = derivative_at_upper;
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  #[test]
  fn values_agree_with_scipy()
  {
    // scipy.special.jv and jvp, SciPy 1.18.1.
    let table: [(usize, f64, f64, f64); 5] = [
      (0, 1.0, 0.76519768655796661, -0.44005058574493355),
      (3, 7.5, -0.25806091319346036, -0.12704904524840618),
      (10, 3.0, 1.2928351645715883e-05, 4.1300515823372176e-05),
      (25, 40.0, -0.026360341175918338, -0.10905435213925455),
      (0, 100.0, 0.019985850304223118, 0.077145352014112142),
    ];
    for (order, x, value, derivative) in table
    {
      assert!((bessel_j(order, x) - value).abs() < 1.0e-15, "{order} {x}");
      let found = bessel_j_derivative(order, x);
      assert!((found - derivative).abs() < 1.0e-15, "{order} {x}");
    }
  }

  #[test]
  fn bessels_equation_and_both_recurrences_hold()
  {
    for order in [1_usize, 2, 5, 17]
    {
      let m = order as f64;
      for x in [0.4, 1.7, 6.3, 19.0, 44.0]
      {
        let below = bessel_j(order - 1, x);
        let here = bessel_j(order, x);
        let above = bessel_j(order + 1, x);
        let slope = bessel_j_derivative(order, x);
        assert!((below + above - 2.0 * m / x * here).abs() < 1.0e-13);
        assert!((below - above - 2.0 * slope).abs() < 2.0e-15);
        let second =
          (bessel_j_derivative(order - 1, x)
            - bessel_j_derivative(order + 1, x)) / 2.0;
        let residual =
          x * x * second + x * slope + (x * x - m * m) * here;
        assert!(residual.abs() < 1.0e-14 * (x * x + m * m), "{order} {x}");
      }
    }
  }

  #[test]
  fn the_function_is_even_or_odd_and_starts_right()
  {
    assert_eq!(bessel_j(0, 0.0_f64), 1.0);
    assert!(bessel_j(3, 0.0_f64).abs() < 1.0e-16);
    for (order, sign) in [(0, 1.0), (1, -1.0), (4, 1.0), (7, -1.0)]
    {
      let difference = bessel_j(order, -2.3) - sign * bessel_j(order, 2.3_f64);
      assert!(difference.abs() < 1.0e-15);
    }
  }

  #[test]
  fn roots_agree_with_scipy()
  {
    // scipy.special.jnp_zeros, SciPy 1.18.1.
    let table: [(usize, usize, f64); 14] = [
      (0, 1, 3.83170597020751), (0, 2, 7.01558666981562),
      (0, 4, 13.3236919363142), (1, 0, 1.84118378134066),
      (1, 1, 5.33144277352503), (1, 3, 11.7060049025921),
      (2, 0, 3.05423692822714), (2, 1, 6.70613319415846),
      (3, 0, 4.20118894121053), (4, 0, 5.31755312608399),
      (5, 0, 6.41561637570024), (5, 3, 17.3128424878846),
      (20, 2, 31.9737152196982), (100, 1, 112.386671446023),
    ];
    for (order, circles, root) in table
    {
      let found: f64 = stationary_point(order, circles).unwrap();
      // The table has 15 digits.
      assert!((found / root - 1.0).abs() < 6.0e-15, "{order} {circles}");
      assert!(bessel_j_derivative(order, found).abs() < 1.0e-15);
    }
    assert_eq!(stationary_point::<f64>(0, 0), Ok(0.0));
  }

  #[test]
  fn no_root_is_missed()
  {
    // Between two roots of J_m' lies exactly one zero of J_m, so the sign of
    // J_m alternates from root to root. Spacing stays above the bound 2.69 of
    // the note.
    for order in [0_usize, 1, 2, 9, 40]
    {
      let first = if order == 0 { 1 } else { 0 };
      let mut previous: f64 = stationary_point(order, first).unwrap();
      let mut sign = if order == 0 { -1.0 } else { 1.0 };
      assert!(previous > order as f64);
      assert!(bessel_j(order, previous) * sign > 0.0);
      for circles in first + 1..first + 12
      {
        let root: f64 = stationary_point(order, circles).unwrap();
        sign = -sign;
        assert!(root - previous > 2.69);
        assert!(bessel_j(order, root) * sign > 0.0, "{order} {circles}");
        previous = root;
      }
    }
  }

  #[test]
  fn high_orders_are_refused_and_the_highest_is_not()
  {
    let error = CombustionStabilityError::ModeOrderTooHigh;
    assert_eq!(stationary_point::<f64>(MAXIMUM_ORDER + 1, 0), Err(error));
    assert_eq!(stationary_point::<f64>(0, MAXIMUM_ORDER + 1), Err(error));
    // scipy.special.jnp_zeros(100, 1), SciPy 1.18.1.
    let highest: f64 = stationary_point(MAXIMUM_ORDER, 0).unwrap();
    assert!((highest / 103.768377682542 - 1.0).abs() < 3.0e-15);
  }

  #[test]
  fn single_precision_works()
  {
    let root: f32 = stationary_point(1, 0).unwrap();
    assert!((root - 1.841_183_8).abs() < 1.0e-6);
  }
}
