//! Gauss-Legendre quadrature: `n` evaluations that integrate every polynomial
//! of degree up to `2n - 1` exactly.
//!
//! The nodes are the zeros of the Legendre polynomial `P_n`, found by Newton's
//! method; the weights follow from the derivative there. Derivation, starting
//! points and accuracy: `documents/derivations/NumericalFoundations.md`
//! section 8. C++ twin: `Cosmos/Source/Numerical/Quadrature/GaussLegendre.h`.

use crate::field::RealField;

/// Newton steps allowed for one node: a guard, not a tuning constant. The
/// starting angle is within 2.1 per cent of that of the zero and the error is
/// squared in every step, so four are enough (note 8.3).
pub const MAXIMUM_NEWTON_STEPS: usize = 10;

/// Why there is no rule, or no integral.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GaussLegendreError<T>
{
  /// A rule needs at least one node.
  NoNodes,
  /// The limits of integration are not both finite.
  LimitsNotFinite { lower: T, upper: T },
  /// Newton's method did not settle on this zero, counted from the largest, or
  /// settled on 1 or on the zero before it. This precision has no such rule.
  DidNotConverge { zero: usize },
}

/// Nodes in ascending order and weights for the interval `[-1, 1]`.
#[derive(Clone, Debug, PartialEq)]
pub struct GaussLegendreRule<T>
{
  nodes: Vec<T>,
  weights: Vec<T>,
}

impl<T: RealField> GaussLegendreRule<T>
{
  /// The rule with `count` nodes. Building it costs of the order of
  /// `count^2` operations, so keep it when it is used repeatedly.
  pub fn new(count: usize) -> Result<Self, GaussLegendreError<T>>
  {
    if count == 0
    {
      return Err(GaussLegendreError::NoNodes);
    }
    let (zero, one, two) = (T::zero(), T::one(), T::from_f64(2.0));
    let settled = T::machine_epsilon().square_root();
    let mut nodes = vec![zero; count];
    let mut weights = vec![zero; count];
    // The k-th largest zero, for the positive half.
    for k in 1..=count / 2
    {
      let angle = (T::from_f64(k as f64) - T::from_f64(0.25))
        / (T::from_f64(count as f64) + T::from_f64(0.5));
      let mut x = (T::pi() * angle).cosine();
      let mut converged = false;
      for _ in 0..MAXIMUM_NEWTON_STEPS
      {
        let (value, slope) = legendre(count, x);
        // 1 - x^2 without cancellation.
        let distance = (one - x) * (one + x);
        let step = value * distance / slope;
        x = x - step;
        // The next error is step^2 / distance, or the step is already as
        // small as the rounding of the node itself.
        let enough =
          (settled * distance).maximum(T::machine_epsilon());
        if step.absolute_value() <= enough
        {
          let before = if k == 1 { one } else { nodes[count - k + 1] };
          converged = zero < x && x < before;
          break;
        }
      }
      if !converged
      {
        return Err(GaussLegendreError::DidNotConverge { zero: k });
      }
      let (_, slope) = legendre(count, x);
      let weight = two * (one - x) * (one + x) / (slope * slope);
      nodes[count - k] = x;
      nodes[k - 1] = -x;
      weights[count - k] = weight;
      weights[k - 1] = weight;
    }
    if count % 2 == 1
    {
      let (_, slope) = legendre(count, zero);
      weights[count / 2] = two / (slope * slope);
    }
    Ok(Self { nodes, weights })
  }

  /// The nodes on `[-1, 1]`, ascending and symmetric about zero.
  pub fn nodes(&self) -> &[T]
  {
    &self.nodes
  }

  /// The weights, positive, with the sum 2.
  pub fn weights(&self) -> &[T]
  {
    &self.weights
  }

  /// The integral of `f` from `lower` to `upper`, in the unit of `f` times
  /// that of its argument. Exchanged limits change the sign. Limits that are
  /// not finite give NaN.
  pub fn integrate<F: FnMut(T) -> T>(&self, mut f: F, lower: T, upper: T) -> T
  {
    if !lower.is_finite() || !upper.is_finite()
    {
      return T::from_f64(f64::NAN);
    }
    let half = T::from_f64(0.5);
    let middle = half * lower + half * upper;
    let half_length = half * upper - half * lower;
    let mut sum = T::zero();
    for (&node, &weight) in self.nodes.iter().zip(&self.weights)
    {
      sum = sum + weight * f(middle + half_length * node);
    }
    half_length * sum
  }
}

/// The integral of `f` from `lower` to `upper` with `count` nodes.
///
/// For a function with `2 count` bounded derivatives the error is
/// `(h/2)^(2 count + 1) gamma f^(2 count) / (2 count)!`, `h` the length of the
/// interval and `gamma` the constant of DLMF 3.5.21. A kink or a jump inside
/// the interval spoils that: split the interval there.
pub fn integrate<T: RealField, F: FnMut(T) -> T>(
  f: F, lower: T, upper: T, count: usize)
  -> Result<T, GaussLegendreError<T>>
{
  if !lower.is_finite() || !upper.is_finite()
  {
    return Err(GaussLegendreError::LimitsNotFinite { lower, upper });
  }
  Ok(GaussLegendreRule::new(count)?.integrate(f, lower, upper))
}

/// `P_n(x)` and `(1 - x^2) P_n'(x) = n (P_{n-1}(x) - x P_n(x))` for `n >= 1`.
fn legendre<T: RealField>(n: usize, x: T) -> (T, T)
{
  let mut previous = T::one();
  let mut value = x;
  for j in 1..n
  {
    let j = T::from_f64(j as f64);
    let next =
      ((j + j + T::one()) * x * value - j * previous) / (j + T::one());
    previous = value;
    value = next;
  }
  (value, T::from_f64(n as f64) * (previous - x * value))
}

#[cfg(test)]
mod tests
{
  use super::*;

  const EPSILON: f64 = f64::EPSILON;

  fn rule(count: usize) -> GaussLegendreRule<f64>
  {
    GaussLegendreRule::new(count).unwrap()
  }

  /// `2^(2n+1) (n!)^4 / ((2n+1) ((2n)!)^2)`, DLMF 3.5.21, as a product that
  /// does not overflow: from n - 1 to n the constant changes by the factor
  /// `4 n^4 (2n-1) / ((2n+1) (2n)^2 (2n-1)^2)`.
  fn error_constant(count: usize) -> f64
  {
    (1..=count).fold(2.0, |constant, n|
    {
      let n = n as f64;
      constant * n * n / ((2.0 * n + 1.0) * (2.0 * n - 1.0))
    })
  }

  #[test]
  fn small_rules_have_their_closed_forms()
  {
    let close = |actual: &[f64], expected: &[f64]|
    {
      assert_eq!(actual.len(), expected.len());
      for (actual, expected) in actual.iter().zip(expected)
      {
        assert!(
          (actual - expected).abs() <= 2.0 * EPSILON, "{actual} {expected}");
      }
    };
    close(rule(1).nodes(), &[0.0]);
    close(rule(1).weights(), &[2.0]);
    let node = 1.0 / 3.0_f64.sqrt();
    close(rule(2).nodes(), &[-node, node]);
    close(rule(2).weights(), &[1.0, 1.0]);
    let node = 0.6_f64.sqrt();
    close(rule(3).nodes(), &[-node, 0.0, node]);
    close(rule(3).weights(), &[5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0]);
    // The zeros of P_5 = (63 x^5 - 70 x^3 + 15 x) / 8 solve a quadratic in
    // x^2: 9 x^2 = 5 -+ 2 sqrt(10/7).
    let root = 2.0 * (10.0_f64 / 7.0).sqrt();
    let (inner, outer) = ((5.0 - root).sqrt() / 3.0, (5.0 + root).sqrt() / 3.0);
    close(rule(5).nodes(), &[-outer, -inner, 0.0, inner, outer]);
    let share = 13.0 * 70.0_f64.sqrt();
    let (heavy, light) = ((322.0 + share) / 900.0, (322.0 - share) / 900.0);
    close(rule(5).weights(), &[light, heavy, 128.0 / 225.0, heavy, light]);
  }

  #[test]
  fn polynomials_are_exact_through_degree_two_n_minus_one_and_no_further()
  {
    for count in 1..=24
    {
      let rule = rule(count);
      for degree in 0..2 * count
      {
        // Over [-1, 1] the odd powers vanish by symmetry, which proves
        // nothing, so integrate over [0, 1] as well.
        let whole = rule.integrate(|x| x.powi(degree as i32), -1.0, 1.0);
        let exact =
          if degree % 2 == 0 { 2.0 / (degree + 1) as f64 } else { 0.0 };
        assert!((whole - exact).abs() <= 8.0 * EPSILON, "n {count}: {degree}");
        let half = rule.integrate(|x| x.powi(degree as i32), 0.0, 1.0);
        let exact = 1.0 / (degree + 1) as f64;
        assert!((half - exact).abs() <= 8.0 * EPSILON, "n {count}: {degree}");
      }
      // The monomial x^(2n) misses by the error constant.
      let degree = 2 * count;
      let sum = rule.integrate(|x| x.powi(degree as i32), -1.0, 1.0);
      let error = 2.0 / (degree + 1) as f64 - sum;
      let predicted = error_constant(count);
      assert!(
        (error - predicted).abs() <= 1.0e-10 * predicted + 8.0 * EPSILON,
        "n = {count}: {error:e} against {predicted:e}");
    }
  }

  #[test]
  fn a_cubic_heat_capacity_needs_two_nodes()
  {
    // Humble (4.53) with the cubic (4.54), printed p. 168-169: an enthalpy
    // difference in J/mol. The coefficients only illustrate the degree.
    let (a, b, c, d) = (30.0, 12.0, -3.0, 0.5);
    let heat_capacity = |t: f64|
    {
      let u = t / 1000.0;
      a + u * (b + u * (c + u * d))
    };
    let antiderivative = |t: f64|
    {
      let u = t / 1000.0;
      1000.0 * u * (a + u * (b / 2.0 + u * (c / 3.0 + u * d / 4.0)))
    };
    let exact = antiderivative(3500.0) - antiderivative(298.0);
    let integral = integrate(heat_capacity, 298.0, 3500.0, 2).unwrap();
    assert!((integral / exact - 1.0).abs() <= 8.0 * EPSILON, "{integral}");
  }

  #[test]
  fn the_weights_are_positive_and_add_up_to_two()
  {
    for count in [1, 2, 7, 16, 33, 64, 101, 200]
    {
      let rule = rule(count);
      assert!(rule.weights().iter().all(|&weight| weight > 0.0));
      let sum: f64 = rule.weights().iter().sum();
      assert!((sum - 2.0).abs() <= 16.0 * EPSILON, "n = {count}: {sum}");
      for k in 0..count
      {
        assert_eq!(rule.nodes()[k], -rule.nodes()[count - 1 - k]);
        assert_eq!(rule.weights()[k], rule.weights()[count - 1 - k]);
      }
    }
  }

  #[test]
  fn no_zero_is_missing_or_found_twice()
  {
    // Between two zeros of P_{n+1} lies exactly one zero of P_n.
    let mut previous = rule(1);
    for count in 2..=100
    {
      let present = rule(count);
      for k in 0..count - 1
      {
        assert!(present.nodes()[k] < previous.nodes()[k]);
        assert!(previous.nodes()[k] < present.nodes()[k + 1]);
      }
      // DLMF 18.16.2 with alpha = beta = 0, for the k-th zero from the right.
      for k in 1..=count
      {
        let angle = present.nodes()[count - k].acos()
          * (count as f64 + 0.5) / core::f64::consts::PI;
        let k = k as f64;
        assert!(angle >= k - 0.5 && angle <= k, "{angle} for {k}");
      }
      previous = present;
    }
  }

  #[test]
  fn an_analytic_function_converges_faster_than_any_power()
  {
    // The error of e^x over [0, 1] stays below its bound, which is
    // (1/2)^(2n+1) gamma_n e / (2n)!.
    let exact = 1.0_f64.exp() - 1.0;
    let mut factorial = 1.0;
    for count in 1..=6
    {
      factorial *= (2 * count * (2 * count - 1)) as f64;
      let integral = integrate(f64::exp, 0.0, 1.0, count).unwrap();
      let bound = 0.5_f64.powi(2 * count as i32 + 1) * error_constant(count)
        * 1.0_f64.exp() / factorial;
      let error = (integral - exact).abs();
      assert!(
        error <= bound + 4.0 * EPSILON, "n = {count}: {error:e} {bound:e}");
    }
  }

  #[test]
  fn exchanged_limits_change_the_sign()
  {
    let rule = rule(8);
    let forward = rule.integrate(f64::cos, 0.2, 1.7);
    assert_eq!(rule.integrate(f64::cos, 1.7, 0.2), -forward);
    assert_eq!(rule.integrate(f64::cos, 0.4, 0.4), 0.0);
    assert!((forward - (1.7_f64.sin() - 0.2_f64.sin())).abs() <= 4.0 * EPSILON);
  }

  #[test]
  fn what_cannot_be_integrated_is_reported()
  {
    assert_eq!(
      GaussLegendreRule::<f64>::new(0), Err(GaussLegendreError::NoNodes));
    assert_eq!(
      integrate(f64::cos, 0.0, 1.0, 0), Err(GaussLegendreError::NoNodes));
    assert_eq!(
      integrate(f64::cos, 0.0, f64::INFINITY, 4),
      Err(GaussLegendreError::LimitsNotFinite {
        lower: 0.0, upper: f64::INFINITY }));
    assert!(rule(4).integrate(f64::cos, 0.0, f64::NAN).is_nan());
    assert!(rule(4).integrate(|_| 1.0, 0.0, f64::INFINITY).is_nan());
  }

  #[test]
  fn single_precision_is_exact_to_its_own_round_off()
  {
    for count in [2, 5, 20, 64, 1000]
    {
      let rule = GaussLegendreRule::<f32>::new(count).unwrap();
      let sum: f64 = rule.weights().iter().map(|&weight| weight as f64).sum();
      let round_off = f32::EPSILON as f64;
      assert!((sum - 2.0).abs() <= 8.0 * round_off, "n = {count}: {sum}");
      assert!(rule.nodes().windows(2).all(|pair| pair[0] < pair[1]));
      let integral = rule.integrate(|x| 3.0 * x * x, -1.0, 2.0);
      assert!((integral - 9.0).abs() <= 64.0 * f32::EPSILON, "{integral}");
    }
  }

  #[test]
  fn a_rule_that_single_precision_cannot_hold_is_refused()
  {
    // The largest zero of P_n is about 1 - 2.9 / n^2 and the largest number
    // below 1 is 1 - 6e-8, so for n above 7000 the search ends on 1 itself,
    // where the weight is 0/0, or puts two zeros on one number.
    let mut refused = 0;
    for count in [3000, 7000, 7254, 7550, 8000, 9000, 9141, 9500, 10_000]
    {
      match GaussLegendreRule::<f32>::new(count)
      {
        Ok(rule) =>
        {
          assert!(rule.nodes()[count - 1] < 1.0, "n = {count}");
          assert!(rule.nodes().windows(2).all(|pair| pair[0] < pair[1]));
          assert!(rule.weights().iter().all(|&weight| weight > 0.0));
        }
        Err(GaussLegendreError::DidNotConverge { .. }) => refused += 1,
        Err(other) => panic!("n = {count}: {other:?}"),
      }
    }
    assert!((1..=7).contains(&refused), "{refused} refused");
  }
}
