//! Complex numbers over a real field, for admittances and for the complex
//! frequency s. The C++ twin uses `std::complex`.

use core::ops::{Add, Div, Mul, Neg, Sub};

use cosmos_numerical::field::RealField;

/// real + i imaginary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComplexNumber<T>
{
  pub real: T,
  pub imaginary: T,
}

impl<T: RealField> ComplexNumber<T>
{
  pub fn new(real: T, imaginary: T) -> Self { Self { real, imaginary } }

  pub fn from_real(real: T) -> Self { Self { real, imaginary: T::zero() } }

  pub fn zero() -> Self { Self::from_real(T::zero()) }

  pub fn one() -> Self { Self::from_real(T::one()) }

  pub fn conjugate(self) -> Self { Self::new(self.real, -self.imaginary) }

  /// The number times a real factor.
  pub fn scaled(self, factor: T) -> Self
  {
    Self::new(self.real * factor, self.imaginary * factor)
  }

  /// |z|, without overflow of the squares.
  pub fn modulus(self) -> T
  {
    let x = self.real.absolute_value();
    let y = self.imaginary.absolute_value();
    let (large, small) = if x > y { (x, y) } else { (y, x) };
    if !(large > T::zero())
    {
      return large;
    }
    let ratio = small / large;
    large * (T::one() + ratio * ratio).square_root()
  }

  /// In (-pi, pi].
  pub fn argument(self) -> T { self.imaginary.arctangent_2(self.real) }

  /// e^z.
  pub fn exponential(self) -> Self
  {
    let modulus = self.real.exponential();
    Self::new(
      modulus * self.imaginary.cosine(),
      modulus * self.imaginary.sine(),
    )
  }

  pub fn is_finite(self) -> bool
  {
    self.real.is_finite() && self.imaginary.is_finite()
  }
}

impl<T: RealField> Add for ComplexNumber<T>
{
  type Output = Self;

  fn add(self, other: Self) -> Self
  {
    Self::new(self.real + other.real, self.imaginary + other.imaginary)
  }
}

impl<T: RealField> Sub for ComplexNumber<T>
{
  type Output = Self;

  fn sub(self, other: Self) -> Self
  {
    Self::new(self.real - other.real, self.imaginary - other.imaginary)
  }
}

impl<T: RealField> Neg for ComplexNumber<T>
{
  type Output = Self;

  fn neg(self) -> Self { Self::new(-self.real, -self.imaginary) }
}

impl<T: RealField> Mul for ComplexNumber<T>
{
  type Output = Self;

  fn mul(self, other: Self) -> Self
  {
    Self::new(
      self.real * other.real - self.imaginary * other.imaginary,
      self.real * other.imaginary + self.imaginary * other.real,
    )
  }
}

impl<T: RealField> Div for ComplexNumber<T>
{
  type Output = Self;

  /// Divides by the larger part of the denominator first, so that its square
  /// neither overflows nor vanishes.
  fn div(self, other: Self) -> Self
  {
    if other.real.absolute_value() >= other.imaginary.absolute_value()
    {
      let ratio = other.imaginary / other.real;
      let denominator = other.real + other.imaginary * ratio;
      Self::new(
        (self.real + self.imaginary * ratio) / denominator,
        (self.imaginary - self.real * ratio) / denominator,
      )
    }
    else
    {
      let ratio = other.real / other.imaginary;
      let denominator = other.real * ratio + other.imaginary;
      Self::new(
        (self.real * ratio + self.imaginary) / denominator,
        (self.imaginary * ratio - self.real) / denominator,
      )
    }
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  type Complex = ComplexNumber<f64>;

  fn distance(a: Complex, b: Complex) -> f64 { (a - b).modulus() }

  #[test]
  fn the_field_axioms_hold()
  {
    let a = Complex::new(1.25, -0.5);
    let b = Complex::new(-3.0, 0.75);
    let c = Complex::new(0.2, 4.0);
    assert!(distance(a * (b + c), a * b + a * c) < 1.0e-14);
    for z in [a, b, c]
    {
      assert!(distance(z / z, Complex::one()) < 1.0e-15);
      assert!(distance((a * z) / z, a) < 1.0e-15);
      assert_eq!(z + (-z), Complex::zero());
      let square = z * z.conjugate();
      assert!((square.real - z.modulus() * z.modulus()).abs() < 1.0e-14);
      assert!(square.imaginary.abs() < 1.0e-15);
    }
  }

  #[test]
  fn the_exponential_turns_sums_into_products_and_has_the_right_modulus()
  {
    let a = Complex::new(0.3, 1.1);
    let b = Complex::new(-0.7, 2.4);
    let product = a.exponential() * b.exponential();
    assert!(distance((a + b).exponential(), product) < 1.0e-15);
    assert!((a.exponential().modulus() - 0.3_f64.exp()).abs() < 1.0e-15);
    assert!((a.exponential().argument() - 1.1).abs() < 1.0e-15);
    let half_turn = Complex::new(0.0, core::f64::consts::PI).exponential();
    assert!(distance(half_turn, Complex::from_real(-1.0)) < 1.0e-15);
  }

  #[test]
  fn large_and_small_numbers_do_not_overflow()
  {
    let large = Complex::new(3.0e200, 4.0e200);
    assert!((large.modulus() / 5.0e200 - 1.0).abs() < 1.0e-15);
    assert!(distance(large / large, Complex::one()) < 1.0e-15);
    let small = Complex::new(3.0e-200, -4.0e-200);
    assert!((small.modulus() / 5.0e-200 - 1.0).abs() < 1.0e-15);
    assert!(distance(small / small, Complex::one()) < 1.0e-15);
    assert_eq!(Complex::zero().modulus(), 0.0);
    assert!(!Complex::new(f64::NAN, 0.0).is_finite());
  }
}
