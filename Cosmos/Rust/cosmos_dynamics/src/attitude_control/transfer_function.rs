//! Polynomials, transfer functions and loop margins for the linear analysis of
//! a control loop. Host only.
//!
//! Derivation note, section 9.3. C++ twin:
//! `Dynamics/AttitudeControl/TransferFunction.h`.

use cosmos_numerical::field::RealField;

/// Halvings of a bracket around a crossing. 60 of them shrink any bracket by
/// `2^60`, below the spacing of double-precision numbers.
pub const CROSSING_BISECTIONS: usize = 60;

/// A complex number.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Complex<T: RealField>
{
  pub real: T,
  pub imaginary: T,
}

impl<T: RealField> Complex<T>
{
  /// `j w`, the point of the imaginary axis for a frequency in rad/s.
  pub fn from_angular_frequency(angular_frequency: T) -> Self
  {
    Self { real: T::zero(), imaginary: angular_frequency }
  }

  pub fn magnitude(&self) -> T
  {
    (self.real * self.real + self.imaginary * self.imaginary).square_root()
  }

  /// rad, in `(-pi, pi]`.
  pub fn argument(&self) -> T
  {
    self.imaginary.arctangent_2(self.real)
  }
}

impl<T: RealField> core::ops::Add for Complex<T>
{
  type Output = Self;
  fn add(self, other: Self) -> Self
  {
    Self
    {
      real: self.real + other.real,
      imaginary: self.imaginary + other.imaginary,
    }
  }
}

impl<T: RealField> core::ops::Sub for Complex<T>
{
  type Output = Self;
  fn sub(self, other: Self) -> Self
  {
    Self
    {
      real: self.real - other.real,
      imaginary: self.imaginary - other.imaginary,
    }
  }
}

impl<T: RealField> core::ops::Mul for Complex<T>
{
  type Output = Self;
  fn mul(self, other: Self) -> Self
  {
    Self
    {
      real: self.real * other.real - self.imaginary * other.imaginary,
      imaginary: self.real * other.imaginary + self.imaginary * other.real,
    }
  }
}

impl<T: RealField> core::ops::Div for Complex<T>
{
  type Output = Self;
  fn div(self, other: Self) -> Self
  {
    let size =
      other.real * other.real + other.imaginary * other.imaginary;
    Self
    {
      real: (self.real * other.real + self.imaginary * other.imaginary)
        / size,
      imaginary: (self.imaginary * other.real - self.real * other.imaginary)
        / size,
    }
  }
}

/// A real polynomial, the coefficient of `s^i` at index `i`. The highest
/// coefficient is not zero, except in the zero polynomial, which has none.
#[derive(Clone, Debug, PartialEq)]
pub struct Polynomial<T: RealField>
{
  coefficients: Vec<T>,
}

impl<T: RealField> Polynomial<T>
{
  /// From coefficients in ascending powers. Zeros at the top are dropped.
  pub fn new(coefficients: &[T]) -> Self
  {
    let mut coefficients = coefficients.to_vec();
    while coefficients.last().is_some_and(|&c| c == T::zero())
    {
      coefficients.pop();
    }
    Self { coefficients }
  }

  /// In ascending powers.
  pub fn coefficients(&self) -> &[T] { &self.coefficients }

  /// `None` for the zero polynomial.
  pub fn degree(&self) -> Option<usize>
  {
    self.coefficients.len().checked_sub(1)
  }

  pub fn sum(&self, other: &Self) -> Self
  {
    let length = self.coefficients.len().max(other.coefficients.len());
    let at = |p: &Self, i: usize| {
      p.coefficients.get(i).copied().unwrap_or(T::zero())
    };
    let sum: Vec<T> = (0..length).map(|i| at(self, i) + at(other, i)).collect();
    Self::new(&sum)
  }

  pub fn scaled(&self, factor: T) -> Self
  {
    let scaled: Vec<T> =
      self.coefficients.iter().map(|&c| factor * c).collect();
    Self::new(&scaled)
  }

  pub fn product(&self, other: &Self) -> Self
  {
    if self.coefficients.is_empty() || other.coefficients.is_empty()
    {
      return Self::new(&[]);
    }
    let mut product = vec![
      T::zero(); self.coefficients.len() + other.coefficients.len() - 1];
    for (i, &a) in self.coefficients.iter().enumerate()
    {
      for (j, &b) in other.coefficients.iter().enumerate()
      {
        product[i + j] = product[i + j] + a * b;
      }
    }
    Self::new(&product)
  }

  /// The value at a complex `s`, by Horner's rule.
  pub fn value(&self, s: Complex<T>) -> Complex<T>
  {
    let zero = Complex { real: T::zero(), imaginary: T::zero() };
    self.coefficients.iter().rev().fold(zero, |sum, &c| {
      sum * s + Complex { real: c, imaginary: T::zero() }
    })
  }

  /// Whether every root has a negative real part, from the signs of the first
  /// column of the Routh array.
  ///
  /// A zero in that column means a root on the imaginary axis or in the right
  /// half plane, so the answer is `false`. A nonzero constant has no roots and
  /// is Hurwitz; the zero polynomial is not.
  pub fn is_hurwitz(&self) -> bool
  {
    let Some(degree) = self.degree() else { return false };
    let leading = self.coefficients[degree];
    if !leading.is_finite()
    {
      return false;
    }
    // Normalizing makes every entry of the first column positive for a Hurwitz
    // polynomial.
    let row = |first: usize| -> Vec<T> {
      (0..=first).rev().step_by(2)
        .map(|power| self.coefficients[power] / leading)
        .collect()
    };
    let mut upper = row(degree);
    if degree == 0
    {
      return true;
    }
    let mut lower = row(degree - 1);
    for _ in 0..degree
    {
      let pivot = lower[0];
      if !(pivot > T::zero())
      {
        return false;
      }
      let at = |row: &[T], i: usize| row.get(i).copied().unwrap_or(T::zero());
      let next: Vec<T> = (1..upper.len())
        .map(|i| upper[i] - upper[0] * at(&lower, i) / pivot)
        .collect();
      upper = lower;
      lower = next;
      if lower.is_empty()
      {
        break;
      }
    }
    true
  }
}

/// A ratio of real polynomials in the Laplace variable (rad/s).
#[derive(Clone, Debug, PartialEq)]
pub struct TransferFunction<T: RealField>
{
  pub numerator: Polynomial<T>,
  pub denominator: Polynomial<T>,
}

impl<T: RealField> TransferFunction<T>
{
  /// The value at a complex `s`.
  pub fn value(&self, s: Complex<T>) -> Complex<T>
  {
    self.numerator.value(s) / self.denominator.value(s)
  }

  /// The response to a sine of `angular_frequency` (rad/s).
  pub fn frequency_response(&self, angular_frequency: T) -> Complex<T>
  {
    self.value(Complex::from_angular_frequency(angular_frequency))
  }

  /// This block followed by `next`.
  pub fn in_series_with(&self, next: &Self) -> Self
  {
    Self
    {
      numerator: self.numerator.product(&next.numerator),
      denominator: self.denominator.product(&next.denominator),
    }
  }

  /// The characteristic polynomial `denominator + numerator` of the loop closed
  /// with negative feedback around this block, (9.5) of the note. No common
  /// factor is cancelled, so a hidden unstable mode stays visible.
  pub fn closed_loop_polynomial(&self) -> Polynomial<T>
  {
    self.denominator.sum(&self.numerator)
  }
}

/// Where the magnitude of a loop gain passes through one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GainCrossing<T: RealField>
{
  /// rad/s.
  pub angular_frequency: T,
  /// `pi` plus the argument of the loop gain, in `(-pi, pi]`, rad. For negative
  /// feedback this is the phase the loop may lose (if positive) or gain (if
  /// negative) before it reaches -1.
  pub phase_margin: T,
}

/// Where a loop gain is real and negative.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhaseCrossing<T: RealField>
{
  /// rad/s.
  pub angular_frequency: T,
  /// The magnitude of the loop gain there. Its reciprocal is the gain margin.
  pub magnitude: T,
}

/// The gain crossings of `loop_gain` (a function of rad/s) between `lowest` and
/// `highest`, found as sign changes on `samples` logarithmically spaced points
/// and refined by bisection.
///
/// Two crossings between neighbouring samples are missed: a mode with damping
/// ratio zeta is resolved by a spacing well below `zeta` relative.
pub fn gain_crossings<T: RealField>(
  loop_gain: impl Fn(T) -> Complex<T>,
  lowest: T,
  highest: T,
  samples: usize) -> Vec<GainCrossing<T>>
{
  let excess = |w: T| loop_gain(w).magnitude() - T::one();
  sign_changes(&excess, lowest, highest, samples).into_iter()
    .map(|angular_frequency| {
      let gain = loop_gain(angular_frequency);
      // The argument of -L: pi away from that of L, already in (-pi, pi].
      let phase_margin =
        Complex { real: -gain.real, imaginary: -gain.imaginary }.argument();
      GainCrossing { angular_frequency, phase_margin }
    })
    .collect()
}

/// The phase crossings of `loop_gain` in the same sense: its imaginary part
/// changes sign while its real part is negative.
pub fn phase_crossings<T: RealField>(
  loop_gain: impl Fn(T) -> Complex<T>,
  lowest: T,
  highest: T,
  samples: usize) -> Vec<PhaseCrossing<T>>
{
  let imaginary = |w: T| loop_gain(w).imaginary;
  sign_changes(&imaginary, lowest, highest, samples).into_iter()
    .filter(|&w| loop_gain(w).real < T::zero())
    .map(|angular_frequency| PhaseCrossing
    {
      angular_frequency,
      magnitude: loop_gain(angular_frequency).magnitude(),
    })
    .collect()
}

fn sign_changes<T: RealField>(
  function: &impl Fn(T) -> T,
  lowest: T,
  highest: T,
  samples: usize) -> Vec<T>
{
  let two = T::one() + T::one();
  let ratio = highest / lowest;
  let at = |i: usize| {
    lowest * ratio.power(T::from_f64(i as f64 / samples as f64))
  };
  let mut found = Vec::new();
  let mut left = lowest;
  let mut left_is_positive = function(left) > T::zero();
  for i in 1..=samples
  {
    let right = at(i);
    let right_is_positive = function(right) > T::zero();
    if right_is_positive != left_is_positive
    {
      let (mut a, mut b) = (left, right);
      for _ in 0..CROSSING_BISECTIONS
      {
        let middle = (a + b) / two;
        if (function(middle) > T::zero()) == left_is_positive
        {
          a = middle;
        }
        else
        {
          b = middle;
        }
      }
      found.push((a + b) / two);
    }
    left = right;
    left_is_positive = right_is_positive;
  }
  found
}

#[cfg(test)]
mod tests
{
  use super::*;

  fn from_roots(real: &[f64], pairs: &[(f64, f64)]) -> Polynomial<f64>
  {
    let mut product = Polynomial::new(&[1.0]);
    for &root in real
    {
      product = product.product(&Polynomial::new(&[-root, 1.0]));
    }
    for &(re, im) in pairs
    {
      product =
        product.product(&Polynomial::new(&[re * re + im * im, -2.0 * re, 1.0]));
    }
    product
  }

  /// Routh's test against polynomials whose roots are known.
  #[test]
  fn routh_decides_by_the_known_roots()
  {
    let stable: [(&[f64], &[(f64, f64)]); 5] = [
      (&[-1.0], &[]),
      (&[-0.1, -5.0], &[]),
      (&[], &[(-0.01, 20.0)]),
      (&[-2.0], &[(-0.3, 1.0), (-0.001, 15.0)]),
      (&[-1.0, -2.0, -3.0, -4.0], &[(-0.5, 0.2)]),
    ];
    for (real, pairs) in stable
    {
      assert!(from_roots(real, pairs).is_hurwitz());
      assert!(from_roots(real, pairs).scaled(-3.0).is_hurwitz());
    }
    let unstable: [(&[f64], &[(f64, f64)]); 7] = [
      (&[1.0], &[]),
      (&[0.0, -1.0], &[]),
      (&[-0.1, 5.0], &[]),
      // All coefficients of the next two are positive; only the array sees it.
      (&[-2.0], &[(0.1, 5.0)]),
      (&[-2.0, -3.0], &[(-1.0, 0.5), (0.001, 15.0)]),
      // On the imaginary axis.
      (&[-1.0], &[(0.0, 2.0)]),
      (&[], &[(0.0, 2.0)]),
    ];
    for (real, pairs) in unstable
    {
      assert!(!from_roots(real, pairs).is_hurwitz(), "{real:?} {pairs:?}");
    }
    assert!(Polynomial::new(&[2.0]).is_hurwitz());
    assert!(!Polynomial::<f64>::new(&[]).is_hurwitz());
    assert!(!Polynomial::new(&[1.0, f64::NAN]).is_hurwitz());
    assert!(!Polynomial::new(&[f64::NAN, 1.0]).is_hurwitz());
  }

  #[test]
  fn polynomial_algebra()
  {
    let a = Polynomial::new(&[1.0, 2.0, 0.0]);
    assert_eq!(a.degree(), Some(1));
    let b = Polynomial::new(&[-3.0, 0.0, 4.0]);
    assert_eq!(a.product(&b).coefficients(), &[-3.0, -6.0, 4.0, 8.0]);
    assert_eq!(a.sum(&b).coefficients(), &[-2.0, 2.0, 4.0]);
    assert_eq!(b.sum(&b.scaled(-1.0)).degree(), None);
    assert_eq!(a.product(&Polynomial::new(&[])).degree(), None);
    let value = b.value(Complex { real: 1.0, imaginary: 2.0 });
    // -3 + 4 (1 + 2j)^2 = -15 + 16 j
    assert_eq!(value, Complex { real: -15.0, imaginary: 16.0 });
  }

  #[test]
  fn complex_division_inverts_multiplication()
  {
    let a = Complex { real: 0.3, imaginary: -1.7 };
    let b = Complex { real: -2.0, imaginary: 0.4 };
    let c = a * b / b;
    assert!((c - a).magnitude() < 1.0e-15);
  }

  /// `k / (s (s + 1) (s + 2))`: the phase is -180 degrees at sqrt(2), where the
  /// gain is k/6.
  #[test]
  fn margins_of_a_textbook_loop()
  {
    let open_loop = TransferFunction
    {
      numerator: Polynomial::new(&[2.0_f64]),
      denominator: from_roots(&[0.0, -1.0, -2.0], &[]),
    };
    let crossings =
      phase_crossings(|w| open_loop.frequency_response(w), 0.01, 100.0, 400);
    assert_eq!(crossings.len(), 1);
    assert!(
      (crossings[0].angular_frequency - 2.0_f64.sqrt()).abs() < 1.0e-14);
    assert!((crossings[0].magnitude - 1.0 / 3.0).abs() < 1.0e-14);
    let gain =
      gain_crossings(|w| open_loop.frequency_response(w), 0.01, 100.0, 400);
    assert_eq!(gain.len(), 1);
    let w = gain[0].angular_frequency;
    let expected = std::f64::consts::FRAC_PI_2 - w.atan() - (w / 2.0).atan();
    assert!((gain[0].phase_margin - expected).abs() < 1.0e-13);
    // Three times the gain puts the crossing on -1: the limit of stability.
    let closed = |factor: f64| TransferFunction
    {
      numerator: open_loop.numerator.scaled(factor),
      denominator: open_loop.denominator.clone(),
    }.closed_loop_polynomial();
    assert!(closed(2.99).is_hurwitz());
    assert!(!closed(3.01).is_hurwitz());
  }
}
