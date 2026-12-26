//! The outside of the ship's nose: a tangent ogive. Note, section 2.
//!
//! C++ twin: `Flight/Starship/Outline.h`.

use cosmos_numerical::field::RealField;

use super::StarshipError;

/// An arc of a circle turned about the axis, tangent to the cylinder at the
/// base and pointed at the tip.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TangentOgive<T>
{
  base_radius: T,
  length: T,
  arc_radius: T,
}

impl<T: RealField> TangentOgive<T>
{
  /// From the radius of the cylinder and the length of the nose, m. The nose
  /// may not be shorter than the radius: equation (2.1) would then not
  /// describe a pointed nose.
  pub fn new(base_radius: T, length: T) -> Result<Self, StarshipError>
  {
    if !(base_radius > T::zero()) || !(length >= base_radius)
      || !length.is_finite()
    {
      return Err(StarshipError::InvalidOutline);
    }
    Ok(Self
    {
      base_radius,
      length,
      arc_radius: (base_radius * base_radius + length * length)
        / (T::from_f64(2.0) * base_radius),
    })
  }

  /// m.
  pub fn length(&self) -> T { self.length }

  /// Of the generating circle, m, equation (2.1).
  pub fn arc_radius(&self) -> T { self.arc_radius }

  /// At a distance ahead of the base, m, equation (2.2): that of the base
  /// behind it and zero beyond the tip. Written as a quotient, it is positive
  /// and accurate up to the tip.
  pub fn radius(&self, distance: T) -> T
  {
    if distance <= T::zero()
    {
      return self.base_radius;
    }
    if distance >= self.length
    {
      return T::zero();
    }
    let height = ((self.arc_radius - distance) * (self.arc_radius + distance))
      .square_root();
    (self.length - distance) * (self.length + distance)
      / (height + (self.arc_radius - self.base_radius))
  }

  /// Of the side, m^2, equation (2.3).
  pub fn lateral_area(&self) -> T
  {
    let sine = self.length / self.arc_radius;
    T::from_f64(2.0) * T::pi() * self.arc_radius
      * (self.length - (self.arc_radius - self.base_radius) * sine.arcsine())
  }

  /// How far ahead of the base a sphere of `radius` m touches the wall all
  /// around, m, equation (2.4). It is the place farthest forward for it.
  ///
  /// The squares are factored: a fused multiply-add would otherwise leave a
  /// negative number under the root for a sphere as wide as the cylinder.
  pub fn distance_of_inscribed_sphere(&self, radius: T)
    -> Result<T, StarshipError>
  {
    if !(radius > T::zero()) || !(radius <= self.base_radius)
    {
      return Err(StarshipError::InvalidOutline);
    }
    let reach = self.arc_radius - radius;
    Ok(((self.base_radius - radius)
      * (reach + (self.arc_radius - self.base_radius))).square_root())
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use core::f64::consts::PI;
  use cosmos_numerical::quadrature::gauss_legendre::integrate;

  fn nose() -> TangentOgive<f64>
  {
    TangentOgive::new(4.5, 13.7).unwrap()
  }

  /// The radii that the structural note measured on the same data.
  #[test]
  fn the_ogive_is_tangent_and_pointed()
  {
    let nose = nose();
    assert!((nose.arc_radius() - 23.104).abs() < 1.0e-3);
    for (distance, radius) in [
      (0.0, 4.5), (3.425, 4.245), (6.85, 3.461), (10.275, 2.090), (13.0, 0.496)]
    {
      assert!((nose.radius(distance) - radius).abs() < 6.0e-4, "{distance}");
    }
    assert!(nose.radius(13.7 - 1.0e-9) < 1.0e-8);
    assert_eq!((nose.radius(-1.0), nose.radius(14.0)), (4.5, 0.0));
    // Near the tip the wall is a cone of slope L / (rho - R), and the radius
    // keeps its digits.
    let slope = 13.7 / (nose.arc_radius() - 4.5);
    let ahead = 13.7_f64 - 1.0e-9;
    let gap = 13.7 - ahead;
    assert!((nose.radius(ahead) / (slope * gap) - 1.0).abs() < 1.0e-9);
    // tangent: the radius falls with the square of the distance
    assert!((4.5 - nose.radius(1.0e-3)) < 3.0e-8);
  }

  #[test]
  fn the_area_is_the_integral_of_the_circumference()
  {
    let nose = nose();
    let step = 1.0e-6;
    let circumference = |x: f64| {
      let slope = (nose.radius(x + step) - nose.radius(x - step)) / 2.0 / step;
      2.0 * PI * nose.radius(x) * (1.0 + slope * slope).sqrt()
    };
    let area: f64 = integrate(circumference, 1.0e-5, 13.7 - 1.0e-5, 40)
      .unwrap();
    assert!((nose.lateral_area() / area - 1.0).abs() < 1.0e-5, "{area}");
  }

  /// The least distance from the centre to the wall is the radius.
  #[test]
  fn the_sphere_touches_the_wall_and_does_not_cross_it()
  {
    let nose = nose();
    for radius in [0.5, 1.655, 3.0]
    {
      let center = nose.distance_of_inscribed_sphere(radius).unwrap();
      let least = (0..=137_000).map(|i| {
        let x = i as f64 * 1.0e-4;
        nose.radius(x).hypot(x - center)
      }).fold(f64::INFINITY, f64::min);
      assert!((least - radius).abs() < 1.0e-6, "{radius} {least}");
    }
  }

  #[test]
  fn impossible_noses_are_refused()
  {
    for (radius, length) in [
      (0.0, 1.0), (-4.5, 13.7), (4.5, 4.4), (4.5, f64::INFINITY),
      (f64::NAN, 13.7)]
    {
      assert_eq!(
        TangentOgive::new(radius, length), Err(StarshipError::InvalidOutline));
    }
    assert!(nose().distance_of_inscribed_sphere(4.6).is_err());
    assert!(nose().distance_of_inscribed_sphere(0.0).is_err());
  }
}
