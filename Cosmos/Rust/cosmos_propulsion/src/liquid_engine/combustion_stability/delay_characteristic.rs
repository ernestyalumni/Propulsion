//! Characteristic functions of linear delay equations,
//! F(s) = P_0(s) + sum_j P_j(s) e^{-s tau_j} with deg P_j < deg P_0 (note, §8).
//!
//! The number of roots to the right of a vertical line comes from the argument
//! principle, with a step along the line that cannot lose a turn. Bisection with
//! that count brackets the root of largest real part, Newton's method refines
//! it, and a last count proves that nothing lies to its right.
//! C++ twin: `CombustionStability/DelayCharacteristic.h`.

use cosmos_numerical::field::RealField;

use super::complex_number::ComplexNumber;
use super::{not_negative, CombustionStabilityError};

/// |F| below this many machine epsilons of the sum of its terms counts as zero.
pub const ROOT_TOLERANCE_IN_EPSILONS: f64 = 64.0;

/// Steps along one line before the count gives up.
pub const MAXIMUM_STEPS: usize = 1_000_000;

/// Share of the root radius by which an accepted dominant root may be beaten.
/// In single precision 1e3 epsilon is used where that is larger.
pub const DOMINANCE_MARGIN: f64 = 1.0e-9;

const MAXIMUM_BISECTIONS: usize = 200;
const MAXIMUM_NEWTON_STEPS: usize = 60;

/// P(s) e^{-s delay}, with the coefficients of P in ascending powers.
#[derive(Clone, Debug, PartialEq)]
pub struct DelayTerm<T: RealField>
{
  /// s.
  pub delay: T,
  pub coefficients: Vec<T>,
}

/// F(s) with real coefficients. The unit of s is 1/s, so the coefficient of s^k
/// has the unit s^k times that of F.
#[derive(Clone, Debug, PartialEq)]
pub struct DelayCharacteristic<T: RealField>
{
  /// The undelayed polynomial, then the delayed ones.
  terms: Vec<DelayTerm<T>>,
}

/// What a walk along the line Re s = `real_part` found.
#[derive(Clone, Copy, Debug, PartialEq)]
struct LineCount<T: RealField>
{
  roots: usize,
  /// The point of the line with the least lower bound for the distance to a
  /// root.
  nearest: ComplexNumber<T>,
}

fn polynomial<T: RealField>(
  coefficients: &[T],
  s: ComplexNumber<T>) -> ComplexNumber<T>
{
  coefficients.iter().rev().fold(
    ComplexNumber::zero(),
    |value, &coefficient| value * s + ComplexNumber::from_real(coefficient))
}

fn polynomial_derivative<T: RealField>(
  coefficients: &[T],
  s: ComplexNumber<T>) -> ComplexNumber<T>
{
  let mut value = ComplexNumber::zero();
  for (power, &coefficient) in coefficients.iter().enumerate().skip(1).rev()
  {
    value = value * s
      + ComplexNumber::from_real(coefficient * T::from_f64(power as f64));
  }
  value
}

/// The coefficients of P(shift + z) in powers of z, by repeated Horner steps.
fn taylor_shift<T: RealField>(coefficients: &[T], shift: T) -> Vec<T>
{
  let mut shifted = coefficients.to_vec();
  let count = shifted.len();
  for lowest in 0..count
  {
    for power in (lowest..count - 1).rev()
    {
      shifted[power] = shifted[power] + shift * shifted[power + 1];
    }
  }
  shifted
}

fn trimmed<T: RealField>(mut coefficients: Vec<T>) -> Vec<T>
{
  while coefficients.last() == Some(&T::zero())
  {
    coefficients.pop();
  }
  coefficients
}

impl<T: RealField> DelayCharacteristic<T>
{
  /// The undelayed polynomial in ascending powers of s, and the delayed terms.
  /// Zeros at the top are dropped. What remains of the undelayed polynomial must
  /// have at least degree one and exceed every delayed one.
  pub fn new(
    undelayed: Vec<T>,
    delayed: Vec<DelayTerm<T>>) -> Result<Self, CombustionStabilityError>
  {
    let undelayed = trimmed(undelayed);
    if undelayed.len() < 2 || undelayed.iter().any(|c| !c.is_finite())
    {
      return Err(CombustionStabilityError::DegenerateCharacteristic);
    }
    let degree = undelayed.len() - 1;
    let mut terms =
      vec![DelayTerm { delay: T::zero(), coefficients: undelayed }];
    for term in delayed
    {
      not_negative(term.delay, CombustionStabilityError::NegativeLag)?;
      let coefficients = trimmed(term.coefficients);
      if coefficients.len() > degree
        || coefficients.iter().any(|c| !c.is_finite())
      {
        return Err(CombustionStabilityError::NotRetarded);
      }
      if !coefficients.is_empty()
      {
        terms.push(DelayTerm { delay: term.delay, coefficients });
      }
    }
    Ok(Self { terms })
  }

  /// deg P_0.
  pub fn degree(&self) -> usize { self.terms[0].coefficients.len() - 1 }

  /// F(s).
  pub fn value(&self, s: ComplexNumber<T>) -> ComplexNumber<T>
  {
    self.terms.iter().fold(
      ComplexNumber::zero(),
      |sum, term| sum
        + polynomial(&term.coefficients, s) * s.scaled(-term.delay).exponential())
  }

  /// dF/ds.
  pub fn derivative(&self, s: ComplexNumber<T>) -> ComplexNumber<T>
  {
    self.terms.iter().fold(
      ComplexNumber::zero(),
      |sum, term| sum
        + (polynomial_derivative(&term.coefficients, s)
          - polynomial(&term.coefficients, s).scaled(term.delay))
          * s.scaled(-term.delay).exponential())
  }

  /// F(real_part + z) as a function of z.
  fn moved(&self, real_part: T) -> Self
  {
    let terms = self.terms.iter().map(|term|
    {
      let factor = (-(real_part * term.delay)).exponential();
      let coefficients = taylor_shift(&term.coefficients, real_part)
        .into_iter()
        .map(|c| c * factor)
        .collect();
      DelayTerm { delay: term.delay, coefficients }
    }).collect();
    Self { terms }
  }

  /// A radius that holds all roots with Re s >= 0, 1/s (note, §8.1).
  pub fn root_radius(&self) -> T
  {
    let degree = self.degree();
    let leading = self.terms[0].coefficients[degree].absolute_value();
    let mut radius = T::zero();
    for power in 0..degree
    {
      let sum = self.terms.iter().fold(T::zero(), |sum, term|
        sum + term.coefficients.get(power).copied()
          .unwrap_or(T::zero()).absolute_value());
      let root = (sum / leading)
        .power(T::one() / T::from_f64((degree - power) as f64));
      radius = radius.maximum(root);
    }
    T::from_f64(2.0) * radius
  }

  /// Upper bounds, at i omega, for |F| and for |dF/ds| on the whole segment from
  /// 0 to i omega.
  fn bounds_on_axis(&self, omega: T) -> (T, T)
  {
    let mut value = T::zero();
    let mut slope = T::zero();
    for term in &self.terms
    {
      let mut magnitude = T::zero();
      let mut derivative = T::zero();
      for (power, coefficient) in term.coefficients.iter().enumerate().rev()
      {
        let size = coefficient.absolute_value();
        magnitude = magnitude * omega + size;
        if power > 0
        {
          derivative =
            derivative * omega + size * T::from_f64(power as f64);
        }
      }
      value = value + magnitude;
      slope = slope + derivative + term.delay * magnitude;
    }
    (value, slope)
  }

  /// Roots with a positive real part, by the argument principle.
  fn count_right_of_axis(
    &self) -> Result<LineCount<T>, CombustionStabilityError>
  {
    let half = T::from_f64(0.5);
    let tolerance =
      T::from_f64(ROOT_TOLERANCE_IN_EPSILONS) * T::machine_epsilon();
    let radius = self.root_radius();
    if !radius.is_finite()
    {
      return Err(CombustionStabilityError::CountDidNotFinish);
    }
    let at = |omega: T| ComplexNumber::new(T::zero(), omega);
    let mut omega = T::zero();
    let mut value = self.value(at(omega));
    let mut turned = T::zero();
    let mut nearest = at(omega);
    let mut least_distance: Option<T> = None;
    let mut finished = false;
    for _ in 0..MAXIMUM_STEPS
    {
      let size = value.modulus();
      let (scale, slope) = self.bounds_on_axis(omega);
      if !(size > tolerance * scale)
      {
        return Err(CombustionStabilityError::RootOnLine);
      }
      // The slope is positive: the degree is at least one.
      let distance = size / slope;
      if least_distance.map_or(true, |least| distance < least)
      {
        least_distance = Some(distance);
        nearest = at(omega);
      }
      if omega >= radius
      {
        finished = true;
        break;
      }
      let remaining = radius - omega;
      let trial = remaining.minimum(half * distance);
      let trial = remaining.minimum(
        half * size / self.bounds_on_axis(omega + trial).1);
      let next =
        if trial >= remaining { radius } else { omega + trial };
      if !(next > omega)
      {
        return Err(CombustionStabilityError::RootOnLine);
      }
      let next_value = self.value(at(next));
      turned = turned + (next_value * value.conjugate()).argument();
      omega = next;
      value = next_value;
    }
    if !finished
    {
      return Err(CombustionStabilityError::CountDidNotFinish);
    }
    // F over its leading term at the end of the arc; i^N by quarter turns.
    let degree = self.degree();
    let leading = self.terms[0].coefficients[degree];
    let mut relative = value;
    for _ in 0..degree
    {
      relative = relative
        * ComplexNumber::new(T::zero(), -T::one() / radius.maximum(omega));
    }
    let closing = relative.scaled(T::one() / leading).argument();
    let count = T::from_f64(degree as f64) * half
      + (closing - turned) / T::pi();
    let rounded = (count + half).floor();
    if !((count - rounded).absolute_value() < T::from_f64(0.1)
      && rounded >= T::zero())
    {
      return Err(CombustionStabilityError::CountDidNotFinish);
    }
    Ok(LineCount { roots: rounded.to_f64() as usize, nearest })
  }

  fn count_and_nearest(
    &self,
    real_part: T) -> Result<LineCount<T>, CombustionStabilityError>
  {
    let count = self.moved(real_part).count_right_of_axis()?;
    let nearest = count.nearest + ComplexNumber::from_real(real_part);
    Ok(LineCount { nearest, ..count })
  }

  /// The number of roots with Re s > `real_part`, 1/s, multiple roots counted
  /// as often as they occur. A complex pair counts twice.
  pub fn roots_right_of(
    &self,
    real_part: T) -> Result<usize, CombustionStabilityError>
  {
    self.count_and_nearest(real_part).map(|count| count.roots)
  }

  /// Newton's method from `start`; `None` if it does not settle.
  pub fn root_near(&self, start: ComplexNumber<T>) -> Option<ComplexNumber<T>>
  {
    let mut s = start;
    let mut previous_step: Option<T> = None;
    for _ in 0..MAXIMUM_NEWTON_STEPS
    {
      let step = self.value(s) / self.derivative(s);
      if !step.is_finite()
      {
        // Exactly on a root of a multiple kind, or lost.
        return None;
      }
      s = s - step;
      let size = step.modulus();
      let small = T::from_f64(1.0e4) * T::machine_epsilon() * s.modulus();
      // Quadratic convergence ends when rounding stops the steps from
      // shrinking.
      if size <= small && previous_step.map_or(false, |last| size >= last)
        || size == T::zero()
      {
        return Some(s);
      }
      previous_step = Some(size);
    }
    None
  }

  /// The root with the largest real part: growth rate in 1/s and angular
  /// frequency >= 0 in rad/s of the disturbance that wins in the end (note,
  /// §8.2). Of a complex pair the upper one is returned.
  pub fn dominant_root(
    &self) -> Result<ComplexNumber<T>, CombustionStabilityError>
  {
    let zero = T::zero();
    let half = T::from_f64(0.5);
    let radius = self.root_radius();
    if !(radius > zero)
    {
      // F is a multiple of s^N: every root is zero.
      return Ok(ComplexNumber::zero());
    }
    let margin = radius
      * T::from_f64(DOMINANCE_MARGIN)
        .maximum(T::from_f64(1.0e3) * T::machine_epsilon());
    let mut upper = radius;
    let mut lower = zero;
    let mut distance = radius * T::from_f64(1.0e-3);
    loop
    {
      match self.count_and_nearest(lower)
      {
        Ok(count) if count.roots > 0 => break,
        // A root on the line: it is right of any line further left.
        Ok(_) => { upper = lower; }
        Err(CombustionStabilityError::RootOnLine) => {}
        Err(error) => return Err(error),
      }
      lower = zero - distance;
      distance = distance + distance;
      if !lower.is_finite()
      {
        return Err(CombustionStabilityError::DominantRootNotFound);
      }
    }
    for _ in 0..MAXIMUM_BISECTIONS
    {
      let start = match self.count_and_nearest(upper)
      {
        Ok(count) => Some(count.nearest),
        Err(CombustionStabilityError::RootOnLine) => None,
        Err(error) => return Err(error),
      };
      if let Some(root) = start.and_then(|start| self.root_near(start))
      {
        let inside = root.real > lower - margin && root.real < upper + margin;
        if inside && self.roots_right_of(root.real + margin) == Ok(0)
        {
          return Ok(
            ComplexNumber::new(root.real, root.imaginary.absolute_value()));
        }
      }
      let mut middle = half * (lower + upper);
      let mut outcome = self.roots_right_of(middle);
      if outcome == Err(CombustionStabilityError::RootOnLine)
      {
        middle = lower + T::from_f64(0.6180339887498949) * (upper - lower);
        outcome = self.roots_right_of(middle);
      }
      match outcome
      {
        Ok(0) => upper = middle,
        Ok(_) => lower = middle,
        Err(error) => return Err(error),
      }
      if !(upper - lower > margin * T::from_f64(0.01))
      {
        break;
      }
    }
    Err(CombustionStabilityError::DominantRootNotFound)
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use core::f64::consts::PI;

  type Complex = ComplexNumber<f64>;

  fn plain(coefficients: &[f64]) -> DelayCharacteristic<f64>
  {
    DelayCharacteristic::new(coefficients.to_vec(), vec![]).unwrap()
  }

  /// 1 + s + gain e^{-s delay}.
  fn hutchinson(gain: f64, delay: f64) -> DelayCharacteristic<f64>
  {
    DelayCharacteristic::new(
      vec![1.0, 1.0],
      vec![DelayTerm { delay, coefficients: vec![gain] }]).unwrap()
  }

  /// The product of (s - root) over the roots, ascending powers.
  fn from_real_roots(roots: &[f64]) -> Vec<f64>
  {
    let mut coefficients = vec![1.0];
    for root in roots
    {
      let mut next = vec![0.0; coefficients.len() + 1];
      for (power, c) in coefficients.iter().enumerate()
      {
        next[power + 1] += c;
        next[power] -= root * c;
      }
      coefficients = next;
    }
    coefficients
  }

  #[test]
  fn a_polynomial_with_known_roots_is_counted_right_from_every_line()
  {
    let roots = [-5.0, -1.0, 0.5, 2.0, 2.0, 7.0];
    let function = plain(&from_real_roots(&roots));
    for line in [-9.0, -3.0, -0.2, 0.0, 1.0, 3.0, 8.0]
    {
      let expected = roots.iter().filter(|&&root| root > line).count();
      assert_eq!(function.roots_right_of(line), Ok(expected), "{line}");
    }
    let dominant = function.dominant_root().unwrap();
    assert!((dominant - Complex::from_real(7.0)).modulus() < 1.0e-12);
    // The sign of the function does not matter.
    let negative: Vec<f64> =
      from_real_roots(&roots).iter().map(|c| -c).collect();
    assert_eq!(plain(&negative).roots_right_of(1.0), Ok(3));
  }

  #[test]
  fn a_damped_oscillator_has_its_closed_form_root()
  {
    for (damping, frequency) in [(0.1, 3.0), (-0.4, 3.0), (30.0, 12000.0)]
    {
      let function =
        plain(&[frequency * frequency, 2.0 * damping, 1.0]);
      let root = function.dominant_root().unwrap();
      let omega = (frequency * frequency - damping * damping).sqrt();
      assert!((root.real + damping).abs() < 1.0e-13 * frequency);
      assert!((root.imaginary / omega - 1.0).abs() < 1.0e-14);
      let unstable = if damping < 0.0 { 2 } else { 0 };
      assert_eq!(function.roots_right_of(0.0), Ok(unstable));
    }
  }

  #[test]
  fn the_scalar_delay_equation_crosses_where_theory_says()
  {
    // 1 + s + k e^{-s tau}: stable for every delay if k <= 1; for k > 1 a pair
    // crosses at tau_c + 2 pi j / omega_c.
    for delay in [0.0, 0.5, 5.0, 60.0]
    {
      assert_eq!(hutchinson(0.99, delay).roots_right_of(0.0), Ok(0));
    }
    let gain = 2.5_f64;
    let omega = (gain * gain - 1.0).sqrt();
    let critical = (PI - omega.atan()) / omega;
    for crossings in 0..6
    {
      let delay = critical + crossings as f64 * 2.0 * PI / omega;
      for (shift, count) in
        [(-1.0e-6, 2 * crossings), (1.0e-6, 2 * crossings + 2)]
      {
        let function = hutchinson(gain, delay + shift);
        assert_eq!(function.roots_right_of(0.0), Ok(count), "{crossings}");
      }
    }
    let neutral = hutchinson(gain, critical).dominant_root().unwrap();
    assert!(neutral.real.abs() < 1.0e-14);
    assert!((neutral.imaginary - omega).abs() < 1.0e-14);
  }

  #[test]
  fn the_dominant_root_is_a_root_and_nothing_lies_to_its_right()
  {
    for (gain, delay) in
      [(0.3, 1.0), (1.5, 0.2), (2.5, 3.0), (20.0, 0.4), (-0.5, 2.0),
       (-3.0, 1.0), (1.0e-6, 1.0), (4.0, 50.0)]
    {
      let function = hutchinson(gain, delay);
      let root = function.dominant_root().unwrap();
      let residual = function.value(root).modulus();
      assert!(residual < 1.0e-12 * (1.0 + gain.abs()), "{gain} {residual}");
      assert_eq!(function.roots_right_of(root.real + 1.0e-6), Ok(0));
      let pair = if root.imaginary > 0.0 { 2 } else { 1 };
      assert_eq!(function.roots_right_of(root.real - 1.0e-6), Ok(pair));
    }
  }

  #[test]
  fn a_real_dominant_root_satisfies_lamberts_equation()
  {
    // s + 1 - 0.5 e^{-2 s} = 0 has one real root, found here by bisection.
    let function = hutchinson(-0.5, 2.0);
    let real = |s: f64| s + 1.0 - 0.5 * (-2.0 * s).exp();
    let (mut low, mut high) = (-1.0, 0.0);
    for _ in 0..60
    {
      let middle = (low + high) / 2.0;
      if real(middle) > 0.0 { high = middle } else { low = middle }
    }
    let root = function.dominant_root().unwrap();
    assert!((root.real - low).abs() < 1.0e-14);
    assert_eq!(root.imaginary, 0.0);
  }

  #[test]
  fn time_can_be_measured_in_any_unit()
  {
    // t = scale * t': the roots change by the factor 1 / scale.
    let reference = hutchinson(3.0, 0.9).dominant_root().unwrap();
    for scale in [1.0e-6, 1.0e-3, 1.0e4]
    {
      let function = DelayCharacteristic::new(
        vec![1.0, scale],
        vec![DelayTerm { delay: 0.9 * scale, coefficients: vec![3.0] }])
        .unwrap();
      let root = function.dominant_root().unwrap().scaled(scale);
      assert!((root - reference).modulus() < 1.0e-13);
    }
  }

  #[test]
  fn the_derivative_agrees_with_a_difference()
  {
    let function = DelayCharacteristic::new(
      vec![2.0, -1.0, 0.5, 1.5],
      vec![
        DelayTerm { delay: 0.7, coefficients: vec![1.0, 2.0, -0.4] },
        DelayTerm { delay: 1.9, coefficients: vec![-3.0] }]).unwrap();
    let s = Complex::new(0.3, 1.7);
    for direction in [Complex::from_real(1.0e-5), Complex::new(0.0, 1.0e-5)]
    {
      let difference = (function.value(s + direction)
        - function.value(s - direction)) / direction.scaled(2.0);
      let error = (difference - function.derivative(s)).modulus();
      assert!(error < 1.0e-9, "{error}");
    }
    // A shift of the variable changes the coefficients, not the function.
    let moved = function.moved(0.8);
    let same = function.value(s + Complex::from_real(0.8));
    assert!((moved.value(s) - same).modulus() < 1.0e-13);
  }

  #[test]
  fn a_root_on_the_line_is_reported()
  {
    let error = Err(CombustionStabilityError::RootOnLine);
    assert_eq!(plain(&[4.0, 0.0, 1.0]).roots_right_of(0.0), error);
    assert_eq!(plain(&[0.0, 1.0, 1.0]).roots_right_of(0.0), error);
    let neutral = plain(&[4.0, 0.0, 1.0]).dominant_root().unwrap();
    assert!((neutral - Complex::new(0.0, 2.0)).modulus() < 1.0e-14);
    let resting = plain(&[0.0, 1.0, 1.0]).dominant_root().unwrap();
    assert!(resting.modulus() < 1.0e-14);
    assert_eq!(plain(&[0.0, 0.0, 3.0]).dominant_root(), Ok(Complex::zero()));
  }

  #[test]
  fn functions_of_the_wrong_kind_are_refused()
  {
    use CombustionStabilityError::*;
    let new = DelayCharacteristic::<f64>::new;
    let term = |delay, coefficients| DelayTerm { delay, coefficients };
    assert_eq!(new(vec![], vec![]), Err(DegenerateCharacteristic));
    assert_eq!(new(vec![1.0, 0.0], vec![]), Err(DegenerateCharacteristic));
    assert_eq!(
      new(vec![1.0, f64::NAN], vec![]), Err(DegenerateCharacteristic));
    assert_eq!(
      new(vec![1.0, 1.0], vec![term(1.0, vec![0.0, 1.0])]), Err(NotRetarded));
    assert_eq!(
      new(vec![1.0, 1.0], vec![term(1.0, vec![f64::NAN])]), Err(NotRetarded));
    assert_eq!(
      new(vec![1.0, 1.0], vec![term(-1.0, vec![1.0])]), Err(NegativeLag));
    // Zeros at the top do not raise a degree.
    let kept = new(vec![1.0, 1.0, 0.0], vec![term(1.0, vec![2.0, 0.0])]);
    assert_eq!(kept.unwrap().degree(), 1);
  }
}
