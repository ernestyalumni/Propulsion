//! Real polynomials, and how many of their roots lie in the right half plane.
//!
//! Derivation: `documents/derivations/PropellantFeedSystem.md` section 8.4.
//! C++ twin: `FeedSystem/Polynomial.h`.

use cosmos_numerical::field::RealField;

/// A complex number as real and imaginary part.
pub type Complex<T> = (T, T);

/// Bound of the relative error of a term of the polynomial, in units of the
/// machine epsilon and of the degree. Chosen: a coefficient is a sum of
/// products of the constants of a model with an operation or two per power, and
/// Horner's rule adds two.
const TERM_ERROR: f64 = 4.0;

/// How far the number of roots may be from an integer. The error of the sum of
/// angles is far below it; more would be a fault.
const INTEGER_TOLERANCE: f64 = 0.01;

/// Coefficients in ascending order: entry `k` belongs to the power `k`. The
/// last one is not zero, except in the zero polynomial, which has none.
#[derive(Clone, Debug, PartialEq)]
pub struct Polynomial<T>
{
  coefficients: Vec<T>,
}

impl<T: RealField> Polynomial<T>
{
  /// Leading coefficients that are exactly zero are dropped.
  pub fn new(mut coefficients: Vec<T>) -> Self
  {
    while coefficients.last() == Some(&T::zero())
    {
      coefficients.pop();
    }
    Self { coefficients }
  }

  pub fn zero() -> Self { Self { coefficients: Vec::new() } }

  pub fn constant(value: T) -> Self { Self::new(vec![value]) }

  /// In ascending order.
  pub fn coefficients(&self) -> &[T] { &self.coefficients }

  /// `None` for the zero polynomial.
  pub fn degree(&self) -> Option<usize>
  {
    self.coefficients.len().checked_sub(1)
  }

  pub fn plus(&self, other: &Self) -> Self
  {
    let length = self.coefficients.len().max(other.coefficients.len());
    let at = |terms: &[T], power: usize|
      terms.get(power).copied().unwrap_or(T::zero());
    Self::new((0..length)
      .map(|power|
        at(&self.coefficients, power) + at(&other.coefficients, power))
      .collect())
  }

  pub fn scaled(&self, factor: T) -> Self
  {
    Self::new(
      self.coefficients.iter().map(|&value| factor * value).collect())
  }

  pub fn minus(&self, other: &Self) -> Self
  {
    self.plus(&other.scaled(-T::one()))
  }

  pub fn times(&self, other: &Self) -> Self
  {
    if self.coefficients.is_empty() || other.coefficients.is_empty()
    {
      return Self::zero();
    }
    let length = self.coefficients.len() + other.coefficients.len() - 1;
    let mut product = vec![T::zero(); length];
    for (i, &left) in self.coefficients.iter().enumerate()
    {
      for (j, &right) in other.coefficients.iter().enumerate()
      {
        product[i + j] = product[i + j] + left * right;
      }
    }
    Self::new(product)
  }

  pub fn derivative(&self) -> Self
  {
    Self::new(self.coefficients.iter().enumerate().skip(1)
      .map(|(power, &value)| T::from_f64(power as f64) * value)
      .collect())
  }

  /// Horner's rule.
  pub fn evaluate(&self, at: Complex<T>) -> Complex<T>
  {
    self.coefficients.iter().rev().fold(
      (T::zero(), T::zero()),
      |sum, &coefficient|
      {
        let product = multiply(sum, at);
        (product.0 + coefficient, product.1)
      })
  }

  /// The sum of the magnitudes of the terms at a distance from the origin: the
  /// scale of the round-off in `evaluate`.
  pub fn magnitude(&self, distance: T) -> T
  {
    self.coefficients.iter().rev().fold(
      T::zero(),
      |sum, &coefficient| sum * distance + coefficient.absolute_value())
  }

  /// The coefficients of the powers of `z - at`, from the same number of
  /// synthetic divisions.
  fn taylor_coefficients(&self, at: Complex<T>) -> Vec<Complex<T>>
  {
    let mut terms: Vec<Complex<T>> =
      self.coefficients.iter().map(|&value| (value, T::zero())).collect();
    for lowest in 0..terms.len()
    {
      for index in (lowest..terms.len() - 1).rev()
      {
        let product = multiply(terms[index + 1], at);
        terms[index] =
          (terms[index].0 + product.0, terms[index].1 + product.1);
      }
    }
    terms
  }

  /// Turn of the value, rad, while the argument goes from 0 to i. `None` if
  /// the value is nowhere told from zero on the way.
  fn turn_to_i(&self) -> Option<T>
  {
    let two = T::from_f64(2.0);
    let resolution = T::from_f64(TERM_ERROR * self.coefficients.len() as f64)
      * T::machine_epsilon();
    let size = |z: Complex<T>| (z.0 * z.0 + z.1 * z.1).square_root();
    let mut turn = T::zero();
    let mut here = T::zero();
    loop
    {
      let terms = self.taylor_coefficients((T::zero(), here));
      let value = size(terms[0]);
      // written so that NaN is caught
      if !(value > resolution * self.magnitude(here))
      {
        return None;
      }
      if !(here < T::one())
      {
        return Some(turn);
      }
      // term k is then at most 2^-(k + 1) of the value, and all together half
      // of it: the value turns by less than 30 degrees
      let mut step = T::one() - here;
      for (power, &term) in terms.iter().enumerate().skip(1)
      {
        let term = size(term);
        if term > T::zero()
        {
          step = step.minimum((value / (two * term))
            .power(T::one() / T::from_f64(power as f64)) / two);
        }
      }
      let next = here + step;
      if !(next > here)
      {
        return None;
      }
      let end = self.evaluate((T::zero(), next));
      let ratio = multiply(end, (terms[0].0, -terms[0].1));
      turn = turn + ratio.1.arctangent_2(ratio.0);
      here = next;
    }
  }

  /// The number of roots with a positive real part, from the turn of the value
  /// along the imaginary axis (the argument principle, note 8.4). `None` if
  /// the value somewhere on the axis cannot be told from zero: a root lies on
  /// the axis to round-off. `None` for the zero polynomial too.
  pub fn right_half_plane_roots(&self) -> Option<usize>
  {
    let degree = self.degree()?;
    let mut reversed = self.coefficients.clone();
    reversed.reverse();
    if self.coefficients[0] == T::zero()
    {
      return None;
    }
    let turn = self.turn_to_i()? + Self::new(reversed).turn_to_i()?;
    let quarter_turns = turn.to_f64() * core::f64::consts::FRAC_2_PI;
    let count = (degree as f64 - quarter_turns) / 2.0;
    if !((count - count.round()).abs() < INTEGER_TOLERANCE)
    {
      return None;
    }
    Some(count.round() as usize)
  }
}

pub(super) fn multiply<T: RealField>(a: Complex<T>, b: Complex<T>)
  -> Complex<T>
{
  (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

#[cfg(test)]
mod tests
{
  use super::*;

  fn of(coefficients: &[f64]) -> Polynomial<f64>
  {
    Polynomial::new(coefficients.to_vec())
  }

  /// The product of `(s - root)` and of `(s - a)^2 + b^2`.
  fn with_roots(real: &[f64], pairs: &[(f64, f64)]) -> Polynomial<f64>
  {
    let mut product = of(&[1.0]);
    for &root in real
    {
      product = product.times(&of(&[-root, 1.0]));
    }
    for &(a, b) in pairs
    {
      product = product.times(&of(&[a * a + b * b, -2.0 * a, 1.0]));
    }
    product
  }

  #[test]
  fn arithmetic()
  {
    let p = of(&[1.0, 2.0, 0.0, 3.0]);
    let q = of(&[-1.0, 0.0, 4.0]);
    assert_eq!(p.plus(&q), of(&[0.0, 2.0, 4.0, 3.0]));
    assert_eq!(p.minus(&p), Polynomial::zero());
    assert_eq!(p.times(&q), of(&[-1.0, -2.0, 4.0, 5.0, 0.0, 12.0]));
    assert_eq!(p.times(&Polynomial::zero()).degree(), None);
    assert_eq!(p.derivative(), of(&[2.0, 0.0, 9.0]));
    assert_eq!(of(&[1.0, 0.0, 0.0]).degree(), Some(0));
    // 1 + 2 (1+i) + 3 (1+i)^3 = 1 + 2 + 2i - 6 + 6i
    assert_eq!(p.evaluate((1.0, 1.0)), (-3.0, 8.0));
    assert_eq!(of(&[1.0, -2.0]).magnitude(3.0), 7.0);
  }

  #[test]
  fn roots_on_the_right_are_counted()
  {
    for (real, pairs, expected) in [
      (vec![-1.0], vec![], 0),
      (vec![2.0], vec![], 1),
      (vec![-1.0, -2.0, -3.0], vec![], 0),
      (vec![-1.0, 2.0, 3.0], vec![], 2),
      (vec![-0.3], vec![(-0.01, 1.0), (-0.02, 3.0)], 0),
      (vec![-0.3], vec![(0.01, 1.0), (-0.02, 3.0)], 2),
      (vec![0.3], vec![(0.01, 1.0), (0.02, 3.0)], 5),
      (vec![], vec![
        (1.0e-6, 1.0), (-0.1, 2.0), (-0.1, 5.0), (-0.3, 9.0), (-0.1, 20.0)],
        2),
      (vec![], vec![
        (-1.0e-6, 1.0), (-0.1, 2.0), (-0.1, 5.0), (-0.3, 9.0),
        (-0.1, 20.0)], 0),
      // far apart
      (vec![-1.0e-5, 3.0e4], vec![(1.0e-3, 0.02), (-0.5, 1.0e3)], 3),
      // Routh's array in f64 loses this one
      (vec![-1.0], (1..=14)
        .map(|k| (if k % 3 == 0 { 0.01 } else { -0.01 }, f64::from(k)))
        .collect(), 8),
    ]
    {
      let polynomial = with_roots(&real, &pairs);
      assert_eq!(polynomial.right_half_plane_roots(), Some(expected));
      // the sign of the polynomial does not matter
      assert_eq!(
        polynomial.scaled(-7.0).right_half_plane_roots(), Some(expected));
    }
  }

  #[test]
  fn roots_on_the_axis_are_refused()
  {
    assert_eq!(with_roots(&[], &[(0.0, 1.0)]).right_half_plane_roots(), None);
    let more = with_roots(&[-1.0, -0.2], &[(0.0, 3.0), (-0.5, 1.0)]);
    assert_eq!(more.right_half_plane_roots(), None);
    assert_eq!(with_roots(&[0.0, -1.0], &[]).right_half_plane_roots(), None);
    assert_eq!(Polynomial::<f64>::zero().right_half_plane_roots(), None);
    assert_eq!(of(&[3.0]).right_half_plane_roots(), Some(0));
    assert_eq!(of(&[f64::NAN, 1.0]).right_half_plane_roots(), None);
  }
}
