//! The root of one equation between two points where the sign differs.
//!
//! Brent's method: inverse interpolation for speed, bisection for safety. It
//! needs no derivative and cannot leave the bracket.
//!
//! Derivation of the interpolation steps, the safeguards and the stopping
//! rule: `documents/derivations/NumericalFoundations.md` section 5.
//! C++ twin: `Cosmos/Source/Numerical/RootFinding/BracketedRoot.h`.

use crate::field::RealField;

/// Why no root was returned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BracketedRootError<T>
{
  /// The limits are not finite, or `lower` is not below `upper`.
  InvalidInterval { lower: T, upper: T },
  /// The tolerance is negative, NaN or infinite.
  InvalidTolerance(T),
  /// The function has the same sign at both ends.
  NotBracketed { value_at_lower: T, value_at_upper: T },
  /// The function returned NaN at this abscissa.
  NotANumber { abscissa: T },
  /// The iterations ran out; `estimate` has the smallest value so far.
  DidNotConverge { estimate: T },
}

/// The root of `f` in `[lower, upper]`, to within
/// `tolerance + 4 epsilon |root|`.
///
/// `tolerance` is absolute and has the unit of the abscissa. Zero asks for
/// full precision; give a positive value if the root may be zero. An end of
/// the interval where `f` is exactly zero is returned.
///
/// `f` is called twice and then at most `maximum_iterations` times. Bisection
/// alone would need `log2((upper - lower) / tolerance)` calls. At a simple
/// root this method needs far fewer, at a multiple root up to three times as
/// many (note 5.2). A function that can fail may return NaN, which ends the
/// search with `NotANumber`.
///
/// A sign change through a pole is indistinguishable from a root, so where `f`
/// can be infinite inside the interval the caller has to look at the residual.
pub fn brent_root<T: RealField, F: FnMut(T) -> T>(
  mut f: F,
  lower: T,
  upper: T,
  tolerance: T,
  maximum_iterations: usize)
  -> Result<T, BracketedRootError<T>>
{
  if !lower.is_finite() || !upper.is_finite() || !(lower < upper)
  {
    return Err(BracketedRootError::InvalidInterval { lower, upper });
  }
  if !tolerance.is_finite() || !(tolerance >= T::zero())
  {
    return Err(BracketedRootError::InvalidTolerance(tolerance));
  }
  let zero = T::zero();
  let one = T::one();
  let two = T::from_f64(2.0);
  let three = T::from_f64(3.0);
  let half = T::from_f64(0.5);
  let mut evaluate = |abscissa: T|
  {
    let value = f(abscissa);
    // NaN is the one value that is not equal to itself.
    if value.partial_cmp(&value).is_none()
    {
      Err(BracketedRootError::NotANumber { abscissa })
    }
    else
    {
      Ok(value)
    }
  };

  // b is the best point, a the one before it, and the root lies between b
  // and c.
  let (mut a, mut b) = (lower, upper);
  let mut f_a = evaluate(a)?;
  let mut f_b = evaluate(b)?;
  if f_a == zero
  {
    return Ok(a);
  }
  if f_b == zero
  {
    return Ok(b);
  }
  if (f_a > zero) == (f_b > zero)
  {
    return Err(BracketedRootError::NotBracketed {
      value_at_lower: f_a, value_at_upper: f_b });
  }
  let (mut c, mut f_c) = (a, f_a);
  // The last step and the one before it.
  let mut step = b - a;
  let mut step_before = step;

  let mut iterations = 0;
  loop
  {
    if f_c.absolute_value() < f_b.absolute_value()
    {
      (a, b, c) = (b, c, b);
      (f_a, f_b, f_c) = (f_b, f_c, f_b);
    }
    let delta =
      two * T::machine_epsilon() * b.absolute_value() + half * tolerance;
    let to_middle = half * c - half * b;
    if to_middle.absolute_value() <= delta || f_b == zero
    {
      return Ok(b);
    }
    if iterations == maximum_iterations
    {
      return Err(BracketedRootError::DidNotConverge { estimate: b });
    }
    iterations += 1;

    let mut interpolated = false;
    if step_before.absolute_value() >= delta
      && f_a.absolute_value() > f_b.absolute_value()
    {
      let s = f_b / f_a;
      let (mut p, mut q) = if a == c
      {
        (two * to_middle * s, one - s)
      }
      else
      {
        let u = f_a / f_c;
        let r = f_b / f_c;
        (
          s * (two * to_middle * u * (u - r) - (b - a) * (r - one)),
          (u - one) * (r - one) * (s - one),
        )
      };
      if p > zero
      {
        q = -q;
      }
      else
      {
        p = -p;
      }
      let inside =
        three * to_middle * q - (delta * q).absolute_value();
      let shrinking = (step_before * q).absolute_value();
      if two * p < inside.minimum(shrinking)
      {
        step_before = step;
        step = p / q;
        interpolated = true;
      }
    }
    if !interpolated
    {
      step = to_middle;
      step_before = to_middle;
    }

    a = b;
    f_a = f_b;
    b = if step.absolute_value() > delta
    {
      b + step
    }
    else if to_middle > zero
    {
      b + delta
    }
    else
    {
      b - delta
    };
    f_b = evaluate(b)?;
    if (f_b > zero) == (f_c > zero)
    {
      c = a;
      f_c = f_a;
      step = b - a;
      step_before = step;
    }
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::interpolation::piecewise_linear::PiecewiseLinear;

  /// The root and the number of evaluations.
  fn counted<F: Fn(f64) -> f64>(
    f: F, lower: f64, upper: f64, tolerance: f64)
    -> (f64, usize)
  {
    let mut evaluations = 0;
    let root = brent_root(
      |x| { evaluations += 1; f(x) }, lower, upper, tolerance, 1000).unwrap();
    (root, evaluations)
  }

  /// The number of halvings that shrink the interval to the tolerance.
  fn bisections(lower: f64, upper: f64, tolerance: f64) -> usize
  {
    ((upper - lower) / tolerance).log2().ceil() as usize
  }

  /// The distance to the root that false position still has after the given
  /// number of evaluations: the secant through both ends of the bracket.
  fn false_position<F: Fn(f64) -> f64>(
    f: F, mut lower: f64, mut upper: f64, evaluations: usize, root: f64)
    -> f64
  {
    let (mut f_lower, mut f_upper) = (f(lower), f(upper));
    let mut x = lower;
    for _ in 2..evaluations
    {
      x = upper - f_upper * (upper - lower) / (f_upper - f_lower);
      let value = f(x);
      if (value > 0.0) == (f_upper > 0.0)
      {
        (upper, f_upper) = (x, value);
      }
      else
      {
        (lower, f_lower) = (x, value);
      }
    }
    (x - root).abs()
  }

  #[test]
  fn simple_roots_are_found_to_the_promised_tolerance()
  {
    let tolerance = 1.0e-9;
    let cube_root = 2.0_f64.powf(1.0 / 3.0);
    let cases: [(fn(f64) -> f64, f64, f64, f64); 5] = [
      (|x| x * x * x - 2.0, 0.0, 2.0, cube_root),
      (|x| 2.0 - x * x * x, 0.0, 2.0, cube_root),
      (|x| x.cos(), 0.0, 3.0, core::f64::consts::FRAC_PI_2),
      (|x| (x - 1.0).exp() - 1.0, -4.0, 1.5, 1.0),
      // (x + 3)(x - 1)^2, the example of the Wikipedia article on the method.
      (|x| (x + 3.0) * (x - 1.0) * (x - 1.0), -4.0, 4.0 / 3.0, -3.0),
    ];
    for (f, lower, upper, exact) in cases
    {
      let (root, evaluations) = counted(f, lower, upper, tolerance);
      let allowed = tolerance + 4.0 * f64::EPSILON * exact.abs();
      assert!((root - exact).abs() <= allowed, "{root} {exact}");
      // Superlinear: far fewer evaluations than bisection.
      assert!(
        2 * evaluations <= bisections(lower, upper, tolerance),
        "{evaluations} evaluations for {exact}");
    }
  }

  #[test]
  fn zero_tolerance_gives_full_precision()
  {
    let (root, _) = counted(|x| x * x - 2.0, 1.0, 2.0, 0.0);
    let exact = 2.0_f64.sqrt();
    assert!((root - exact).abs() <= 4.0 * f64::EPSILON * exact, "{root}");
    let (root, _) = counted(|x| x * x - 2.0, -2.0, -1.0, 0.0);
    assert!((root + exact).abs() <= 4.0 * f64::EPSILON * exact, "{root}");
  }

  #[test]
  fn the_next_point_is_on_the_inverse_parabola_or_in_the_middle()
  {
    // The function has the values -1 at c, v at a, and w at the zero b of the
    // secant, which is asked for next. Lagrange's formula for x as a parabola
    // in the value, taken at the value 0 (note 5.1), gives the point after it.
    // It is refused if it lies more than 3/4 of the way from b to c, or
    // further from b than half the step before last, here a - c (note 5.2).
    let (c, a) = (2.0, 5.0);
    let (mut followed, mut too_near_to_c, mut too_long) = (0, 0, 0);
    for v in [0.1, 0.3, 0.55, 0.7, 0.85, 0.95]
    {
      for k in 1..100
      {
        let w = v * k as f64 / 100.0;
        let b = a - v * (a - c) / (v + 1.0);
        let term = |x: f64, value: f64, y: f64, z: f64|
          x * y * z / ((value - y) * (value - z));
        let parabola =
          term(a, v, w, -1.0) + term(b, w, v, -1.0) + term(c, -1.0, v, w);
        let step = b - parabola;
        let inside = step < 0.75 * (b - c);
        let shrinking = step < 0.5 * (a - c);
        // Beyond c, or between a half and 3/4: other bounds would show there.
        followed += (inside && shrinking && step > 0.5 * (b - c)) as usize;
        too_near_to_c += (!inside && step < b - c) as usize;
        too_long += (inside && !shrinking) as usize;
        let expected =
          if inside && shrinking { parabola } else { 0.5 * (b + c) };

        // Only the ratios of the values count.
        for unit in [3.0, -0.2]
        {
          let mut calls = Vec::new();
          let values = [-unit, unit * v, unit * w, 0.0];
          let scripted = |x| { calls.push(x); values[calls.len() - 1] };
          let last = brent_root(scripted, c, a, 0.0, 9).unwrap();
          assert_eq!((calls.len(), last), (4, calls[3]));
          assert!((calls[2] - b).abs() <= 1.0e-14, "{} {b}", calls[2]);
          assert!(
            (calls[3] - expected).abs() <= 1.0e-13,
            "v = {v}, w = {w}: {} and not {expected}", calls[3]);
        }
      }
    }
    assert!(followed > 5 && too_near_to_c > 5 && too_long > 5);
  }

  #[test]
  fn functions_that_defeat_the_secant_step_are_still_solved()
  {
    // A ninefold root, a jump from -0.1 to 1.9 of width 1e-6, and a root
    // where every derivative vanishes.
    let tolerance = 1.0e-8;
    let jump = |x: f64| ((x - 0.3) * 1.0e6).tanh() + 0.9;
    let in_the_jump = 0.3 - 0.5e-6 * 19.0_f64.ln(); // artanh 0.9 = ln(19)/2
    let flat = |x: f64| if x == 0.0 { 0.0 } else { x * (-1.0 / (x * x)).exp() };
    let cases: [(&dyn Fn(f64) -> f64, f64, f64, f64); 3] = [
      (&|x| x.powi(9), -1.0, 4.0, 0.0),
      (&jump, -1.0, 4.0, in_the_jump),
      (&flat, -1.0, 4.0, 0.0),
    ];
    for (index, (f, lower, upper, exact)) in cases.into_iter().enumerate()
    {
      let (root, evaluations) = counted(f, lower, upper, tolerance);
      let halvings = bisections(lower, upper, tolerance);
      if index < 2
      {
        assert!(
          (root - exact).abs() <= 2.0 * tolerance, "case {index}: {root}");
      }
      else
      {
        // The value underflows to zero for |x| below 0.0367, so any point
        // there is a root in this arithmetic.
        assert!(f(root) == 0.0 && root.abs() < 0.037, "{root}");
      }
      assert!(
        evaluations <= 3 * halvings,
        "case {index}: {evaluations} evaluations, {halvings} halvings");
      let remaining = false_position(f, lower, upper, evaluations, exact);
      assert!(
        remaining >= 1.0e5 * tolerance,
        "case {index}: false position is within {remaining:e}");
    }
  }

  #[test]
  fn no_step_leaves_the_bracket()
  {
    // Every call of an increasing function tells on which side of it the root
    // lies, so the next call has to fall between the nearest ones so far.
    let watched = |f: &dyn Fn(f64) -> f64, sign: f64, exact: f64|
    {
      let (mut below, mut above) = (0.0, 1.0);
      let root = brent_root(|x: f64|
      {
        assert!(below <= x && x <= above, "{x} not in [{below}, {above}]");
        let value = f(x);
        if value > 0.0 { above = x } else { below = x }
        sign * value
      }, 0.0, 1.0, 1.0e-10, 1000).unwrap();
      assert!((root - exact).abs() <= 1.1e-10, "{root} {exact}");
    };

    // A table with a sharp bend next to the root. If a step were allowed to
    // go three times as far as rule 1 of note 5.2 permits, it would leave the
    // bracket here.
    let table = PiecewiseLinear::new(
      vec![0.0, 0.41, 0.6, 1.0], vec![-0.86, -0.36, 0.0015, 0.032]).unwrap();
    watched(&|x| table.value(x), 1.0, 0.41 + 0.19 * 0.36 / 0.3615);

    // Knuth's MMIX linear congruential generator.
    let mut state = 14_u64;
    let mut uniform = ||
    {
      state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
      (state >> 11) as f64 / (1u64 << 53) as f64
    };
    for _ in 0..2000
    {
      // An exponential that grows up to e^8-fold, plus a term whose slope is
      // 1 + cos >= 0.
      let (exact, bend, wave) =
        (uniform(), 16.0 * uniform() - 8.0, 20.0 * uniform());
      let f = |x: f64|
      {
        let distance = x - exact;
        (bend * distance).exp_m1() / bend
          + distance + (wave * distance).sin() / wave
      };
      watched(&f, if uniform() < 0.5 { -1.0 } else { 1.0 }, exact);
    }
  }

  #[test]
  fn the_flame_temperature_of_the_available_heat_method()
  {
    // Humble, section 4.4, printed p. 168-171: 5 H2 + O2 -> 2 H2O + 3 H2
    // releases 439.29 kJ, which heats the products from 298 K. Table 4.4,
    // printed p. 170, kJ/mol. The book interpolates 2635 K.
    let temperature = vec![2400.0, 2500.0, 2600.0, 2700.0, 2800.0];
    let hydrogen = PiecewiseLinear::new(
      temperature.clone(), vec![66.871, 70.438, 74.021, 77.617, 81.250])
      .unwrap();
    let water = PiecewiseLinear::new(
      temperature, vec![93.959, 99.346, 104.780, 110.251, 115.768]).unwrap();
    let (flame, _) = counted(
      |t| 3.0 * hydrogen.value(t) + 2.0 * water.value(t) - 439.29,
      2400.0, 2800.0, 1.0e-6);
    // By hand, between 2600 K (431.623 kJ) and 2700 K (453.353 kJ).
    let by_hand = 2600.0 + 100.0 * (439.29 - 431.623) / (453.353 - 431.623);
    assert!((flame - by_hand).abs() <= 1.0e-6, "{flame} {by_hand}");
    assert_eq!(flame.round(), 2635.0);
  }

  #[test]
  fn the_area_ratio_of_a_nozzle_gives_back_its_mach_number()
  {
    // A/A* = (1/M) [ (2/(g+1)) (1 + (g-1)/2 M^2) ]^((g+1)/(2(g-1))). For
    // g = 1.4 and M = 2 the bracket is 1.5, so A/A* = 1.5^3 / 2 = 1.6875.
    let area_ratio = |mach: f64|
      ((1.0 + 0.2 * mach * mach) / 1.2).powi(3) / mach;
    let (supersonic, _) =
      counted(|mach| area_ratio(mach) - 1.6875, 1.0, 10.0, 0.0);
    assert!((supersonic - 2.0).abs() <= 1.0e-14, "{supersonic}");
    let (subsonic, _) =
      counted(|mach| area_ratio(mach) - 1.6875, 0.01, 1.0, 0.0);
    assert!((area_ratio(subsonic) - 1.6875).abs() <= 1.0e-13, "{subsonic}");
    assert!(subsonic < 1.0);
  }

  #[test]
  fn a_root_at_an_end_is_returned_at_once()
  {
    assert_eq!(counted(|x| x, 0.0, 1.0, 0.0), (0.0, 2));
    assert_eq!(counted(|x| x - 1.0, 0.0, 1.0, 0.0), (1.0, 2));
  }

  #[test]
  fn an_infinite_value_still_has_a_sign()
  {
    // ln 0 = -infinity.
    let (root, _) = counted(|x| x.ln(), 0.0, 5.0, 1.0e-12);
    assert!((root - 1.0).abs() <= 1.0e-12 + 4.0 * f64::EPSILON, "{root}");
  }

  #[test]
  fn a_pole_looks_like_a_root()
  {
    // The documented limit of the method: the caller must see the residual.
    let (point, _) = counted(|x| 1.0 / x, -1.0, 1.5, 1.0e-9);
    assert!(point.abs() <= 1.0e-9);
    assert!((1.0 / point).abs() >= 1.0e9);
  }

  #[test]
  fn what_has_no_bracketed_root_is_reported()
  {
    let square = |x: f64| x * x + 1.0;
    assert_eq!(
      brent_root(square, -1.0, 2.0, 0.0, 50),
      Err(BracketedRootError::NotBracketed {
        value_at_lower: 2.0, value_at_upper: 5.0 }));
    assert_eq!(
      brent_root(square, 2.0, -1.0, 0.0, 50),
      Err(BracketedRootError::InvalidInterval { lower: 2.0, upper: -1.0 }));
    assert!(matches!(
      brent_root(square, f64::NAN, 1.0, 0.0, 50),
      Err(BracketedRootError::InvalidInterval { .. })));
    for (lower, upper) in
      [(f64::NEG_INFINITY, 2.0), (-1.0, f64::INFINITY), (0.0, 0.0)]
    {
      assert_eq!(
        brent_root(|x: f64| x, lower, upper, 0.0, 50),
        Err(BracketedRootError::InvalidInterval { lower, upper }));
    }
    assert_eq!(
      brent_root(|x: f64| x, -1.0, 2.0, -1.0, 50),
      Err(BracketedRootError::InvalidTolerance(-1.0)));
    // sqrt(x) - 1 with an end outside its domain.
    assert_eq!(
      brent_root(|x: f64| x.sqrt() - 1.0, -1.0, 2.0, 0.0, 50),
      Err(BracketedRootError::NotANumber { abscissa: -1.0 }));
    // Too few iterations: the best point so far comes with the error.
    match brent_root(|x: f64| x * x * x - 2.0, 0.0, 2.0, 0.0, 3)
    {
      Err(BracketedRootError::DidNotConverge { estimate }) =>
        assert!((estimate - 1.26).abs() <= 0.3, "{estimate}"),
      other => panic!("{other:?}"),
    }
  }

  #[test]
  fn the_evaluation_that_finds_the_root_counts()
  {
    // A straight line: the first secant step is exact, so one iteration is
    // enough and none is not.
    let line = |x: f64| 2.0 * x - 1.0;
    assert_eq!(brent_root(line, 0.0, 2.0, 0.0, 1), Ok(0.5));
    assert!(brent_root(line, 0.0, 2.0, 0.0, 0).is_err());
  }

  #[test]
  fn single_precision_and_extreme_magnitudes()
  {
    let root = brent_root(|x: f32| x * x - 2.0, 1.0, 2.0, 0.0, 60).unwrap();
    assert!((root - 2.0_f32.sqrt()).abs() <= 8.0 * f32::EPSILON, "{root}");
    // The whole range of the number type as a bracket: neither the width nor
    // the middle overflows.
    let root =
      brent_root(|x: f64| x - 1.0e300, -1.7e308, 1.7e308, 0.0, 200).unwrap();
    assert!((root / 1.0e300 - 1.0).abs() <= 1.0e-15, "{root:e}");
  }
}
