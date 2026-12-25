//! The scalar field the numerics are generic over.
//!
//! `wildrider::algebra::fields::FieldOperations` is the algebraic spine shared
//! with the rest of the repository: a type with `+ - * /` and negation. Numerical
//! methods additionally need an order, square roots, logarithms, exponentials, powers,
//! circular and hyperbolic functions, and a machine epsilon, which is what
//! `RealField` adds. Only `f64` and `f32` implement it today.

use wildrider::algebra::fields::FieldOperations;

pub trait RealField: FieldOperations + PartialOrd + core::fmt::Debug
{
  fn zero() -> Self;
  fn one() -> Self;
  fn from_f64(value: f64) -> Self;
  fn to_f64(self) -> f64;
  fn square_root(self) -> Self;
  fn natural_logarithm(self) -> Self;
  fn exponential(self) -> Self;
  fn power(self, exponent: Self) -> Self;
  fn absolute_value(self) -> Self;
  fn sine(self) -> Self;
  fn cosine(self) -> Self;
  fn tangent(self) -> Self;
  /// The principal value in `[-pi/2, pi/2]`; NaN outside `[-1, 1]`.
  fn arcsine(self) -> Self;
  /// The principal value in `[0, pi]`; NaN outside `[-1, 1]`.
  fn arccosine(self) -> Self;
  fn arctangent(self) -> Self;
  /// The angle of the point `(x, self)` from the positive x axis, in
  /// `(-pi, pi]`: `self` is the ordinate y of `atan2(y, x)`.
  fn arctangent_2(self, x: Self) -> Self;
  fn hyperbolic_sine(self) -> Self;
  fn hyperbolic_cosine(self) -> Self;
  fn hyperbolic_tangent(self) -> Self;
  /// The largest integer not above `self`.
  fn floor(self) -> Self;
  fn pi() -> Self;
  fn machine_epsilon() -> Self;
  fn is_finite(self) -> bool;

  fn maximum(self, other: Self) -> Self
  {
    if other > self { other } else { self }
  }

  fn minimum(self, other: Self) -> Self
  {
    if other < self { other } else { self }
  }
}

macro_rules! implement_real_field
{
  ($t:ty, $pi:expr) =>
  {
    impl RealField for $t
    {
      fn zero() -> Self { 0.0 }
      fn one() -> Self { 1.0 }
      fn from_f64(value: f64) -> Self { value as $t }
      fn to_f64(self) -> f64 { self as f64 }
      fn square_root(self) -> Self { self.sqrt() }
      fn natural_logarithm(self) -> Self { self.ln() }
      fn exponential(self) -> Self { self.exp() }
      fn power(self, exponent: Self) -> Self { self.powf(exponent) }
      fn absolute_value(self) -> Self { self.abs() }
      fn sine(self) -> Self { self.sin() }
      fn cosine(self) -> Self { self.cos() }
      fn tangent(self) -> Self { self.tan() }
      fn arcsine(self) -> Self { self.asin() }
      fn arccosine(self) -> Self { self.acos() }
      fn arctangent(self) -> Self { self.atan() }
      fn arctangent_2(self, x: Self) -> Self { self.atan2(x) }
      fn hyperbolic_sine(self) -> Self { self.sinh() }
      fn hyperbolic_cosine(self) -> Self { self.cosh() }
      fn hyperbolic_tangent(self) -> Self { self.tanh() }
      fn floor(self) -> Self { <$t>::floor(self) }
      fn pi() -> Self { $pi }
      fn machine_epsilon() -> Self { <$t>::EPSILON }
      fn is_finite(self) -> bool { <$t>::is_finite(self) }
    }
  };
}

implement_real_field!(f64, core::f64::consts::PI);
implement_real_field!(f32, core::f32::consts::PI);
