//! Hypersonic continuum: modified Newtonian pressure on a strip, integrated
//! around the circumference in closed form. Note, section 3.
//!
//! C++ twin: `Aerodynamics/Newtonian.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::Vector3;

use crate::strip::AerodynamicStrip;

/// `I_0` and `I_1` of eqs. (8) and (9), m^2/s^2: the square of the normal
/// velocity over the lit arc, plain and weighted with the cosine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CircumferenceIntegrals<T>
{
  pub plain: T,
  /// Divided by the crossflow speed, so that it can multiply the crossflow
  /// velocity: `I_1 / b`, m/s.
  pub cosine_per_crossflow: T,
}

/// Integrals of `(c + b cos theta)^2` over the part of the circle where
/// `c + b cos theta > 0`, for the axial part `c` and the crossflow speed
/// `b >= 0`, both in m/s.
pub fn circumference_integrals<T: RealField>(c: T, b: T)
  -> CircumferenceIntegrals<T>
{
  let two = T::from_f64(2.0);
  if c >= b
  {
    // lit all around
    return CircumferenceIntegrals {
      plain: T::pi() * (two * c * c + b * b),
      cosine_per_crossflow: two * T::pi() * c,
    };
  }
  if c <= -b
  {
    return CircumferenceIntegrals {
      plain: T::zero(),
      cosine_per_crossflow: T::zero(),
    };
  }
  // here b > |c|, so the divisions are safe
  let shadow = (-c / b).arccosine();
  let sine = ((b - c) * (b + c)).square_root() / b;
  let three = T::from_f64(3.0);
  CircumferenceIntegrals {
    plain: (two * c * c + b * b) * shadow + three * b * c * sine,
    cosine_per_crossflow: two * c * shadow
      + two / three * sine * (two * b * b + c * c) / b,
  }
}

/// Force on a strip, eq. (10), N in body components. It acts at the pressure
/// arm of the strip. Velocity in m/s, density in kg/m^3.
pub fn newtonian_strip_force<T: RealField>(
  strip: &AerodynamicStrip<T>,
  velocity: &Vector3<T>,
  density: T,
  stagnation_pressure_coefficient: T,
) -> Vector3<T>
{
  let [u, v, w] = *velocity;
  let crossflow = (v * v + w * w).square_root();
  let integrals =
    circumference_integrals(-u * strip.radius_slope, crossflow);
  let scale = T::from_f64(0.5) * density * stagnation_pressure_coefficient
    * strip.radius * strip.length / strip.slant_squared();
  let lateral = -scale * integrals.cosine_per_crossflow;
  [
    scale * strip.radius_slope * integrals.plain,
    lateral * v,
    lateral * w,
  ]
}

#[cfg(test)]
mod tests
{
  use super::*;
  use core::f64::consts::PI;
  use cosmos_numerical::quadrature::gauss_legendre::GaussLegendreRule;

  /// The integrals by quadrature over the lit arc.
  fn by_quadrature(c: f64, b: f64) -> (f64, f64)
  {
    let edge = if c >= b { PI } else if c <= -b { 0.0 } else { (-c / b).acos() };
    let rule = GaussLegendreRule::new(40).unwrap();
    let square = |t: f64| (c + b * t.cos()).powi(2);
    (
      2.0 * rule.integrate(square, 0.0, edge),
      2.0 * rule.integrate(|t| square(t) * t.cos(), 0.0, edge),
    )
  }

  #[test]
  fn the_closed_forms_are_the_integrals()
  {
    for i in -30..=30
    {
      for b in [0.0, 1.0e-3, 0.4, 1.0, 7.0]
      {
        let c = 0.07 * i as f64;
        let (plain, cosine) = by_quadrature(c, b);
        let integrals = circumference_integrals(c, b);
        let size = c * c + b * b;
        assert!((integrals.plain - plain).abs() <= 3.0e-14 * size, "{c} {b}");
        assert!(
          (integrals.cosine_per_crossflow * b - cosine).abs() <= 3.0e-14 * size,
          "{c} {b}");
      }
    }
  }

  #[test]
  fn the_three_cases_join_smoothly()
  {
    let h = 1.0e-7;
    for joint in [1.0, -1.0]
    {
      let slope = |c: f64|
      {
        let (left, right) = (
          circumference_integrals(c - h, 1.0), circumference_integrals(c, 1.0));
        ((right.plain - left.plain) / h,
          (right.cosine_per_crossflow - left.cosine_per_crossflow) / h)
      };
      let (before, after) = (slope(joint), slope(joint + h));
      assert!((before.0 - after.0).abs() < 2.0e-5, "{joint}");
      assert!((before.1 - after.1).abs() < 2.0e-5, "{joint}");
    }
  }

  #[test]
  fn a_cone_at_zero_angle_of_attack()
  {
    // C_A = C_s sin^2(theta) on the base
    for half_angle in [3.0_f64, 15.0, 45.0, 80.0]
    {
      let (sine, cosine) = half_angle.to_radians().sin_cos();
      let cone =
        AerodynamicStrip::between(0.0, 2.0 * sine / cosine, 2.0, 0.0).unwrap();
      let force =
        newtonian_strip_force(&cone, &[3000.0, 0.0, 0.0], 0.01, 1.8);
      let base = PI * 4.0 * (sine / cosine).powi(2);
      let coefficient = -force[0] / (0.5 * 0.01 * 9.0e6 * base);
      assert!((coefficient - 1.8 * sine * sine).abs() < 1.0e-14);
      assert_eq!((force[1], force[2]), (0.0, 0.0));
    }
  }

  #[test]
  fn a_cylinder_broadside()
  {
    // drag (2/3) C_s on the diameter, along the crossflow
    let cylinder = AerodynamicStrip::new(5.0_f64, 2.0, 1.5, 0.0).unwrap();
    let force = newtonian_strip_force(&cylinder, &[0.0, 30.0, 40.0], 2.0, 1.7);
    let expected = 2.0 / 3.0 * 1.7 * 0.5 * 2.0 * 2500.0 * (3.0 * 2.0);
    assert!((force[1] + 0.6 * expected).abs() < 1.0e-11);
    assert!((force[2] + 0.8 * expected).abs() < 1.0e-11);
    assert_eq!(force[0], 0.0);
  }
}
