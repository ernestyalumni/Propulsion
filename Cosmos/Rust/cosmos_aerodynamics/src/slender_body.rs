//! Subsonic to supersonic lateral force: the momentum of the air that a slender
//! body displaces, and the drag of its cross-sections in the crossflow. Note,
//! section 4.
//!
//! C++ twin: `Aerodynamics/SlenderBody.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{scale, Vector3};

use crate::strip::{AerodynamicStrip, LocalFlow};

/// `cos(alpha/2)` from the axial speed and the speed in m/s, eq. (13): Ward's
/// tilt of the potential force. One at rest.
pub fn ward_factor<T: RealField>(axial_speed: T, speed: T) -> T
{
  if speed == T::zero()
  {
    return T::one();
  }
  let half = T::from_f64(0.5);
  (half + half * axial_speed.absolute_value() / speed).square_root()
}

/// Force of attached potential flow on a strip, eq. (12), N in body components.
/// Density in kg/m^3.
///
/// It is the difference of the momentum per length `rho S W` between the two
/// ends, times the axial speed, so over a body it adds up to the momentum left
/// in the wake whatever the number of strips.
pub fn potential_strip_force<T: RealField>(
  strip: &AerodynamicStrip<T>,
  flow: &LocalFlow<T>,
  density: T,
  ward_factor: T,
) -> Vector3<T>
{
  let half_change =
    T::from_f64(0.5) * strip.radius_slope * strip.length;
  // S_2 - S_1, m^2, and L (S_2 + S_1) / 2, m^3
  let area_change =
    T::from_f64(4.0) * T::pi() * strip.radius * half_change;
  let volume = T::pi() * strip.length
    * (strip.radius * strip.radius + half_change * half_change);
  let mass_flux = density * flow.velocity[0] * ward_factor;
  let lateral = |i: usize| mass_flux
    * (area_change * flow.velocity[i] + volume * flow.velocity_gradient[i]);
  [T::zero(), lateral(1), lateral(2)]
}

/// Lateral force at a blunt end that leads, eq. (14), N: the wake section it
/// makes at once. Area in m^2, velocity in m/s, density in kg/m^3.
pub fn leading_end_force<T: RealField>(
  area: T,
  velocity: &Vector3<T>,
  density: T,
  ward_factor: T,
) -> Vector3<T>
{
  let factor =
    -density * velocity[0].absolute_value() * ward_factor * area;
  scale(&[T::zero(), velocity[1], velocity[2]], factor)
}

/// Force of the separated crossflow on a strip, eq. (15), N, from the drag
/// coefficient of its section, `eta C_dn`. Velocity in m/s, density in kg/m^3.
pub fn crossflow_strip_force<T: RealField>(
  strip: &AerodynamicStrip<T>,
  velocity: &Vector3<T>,
  density: T,
  section_drag_coefficient: T,
) -> Vector3<T>
{
  let [_, v, w] = *velocity;
  let crossflow = (v * v + w * w).square_root();
  let factor = -section_drag_coefficient * strip.radius * strip.length
    * density * crossflow;
  [T::zero(), factor * v, factor * w]
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::strip::{rigid_body_flow, strips_along_profile, AerodynamicLoad};
  use core::f64::consts::PI;

  /// A parabolic nose of length 20 on a cylinder of radius 1, base at x = 0.
  fn body(count: usize) -> Vec<AerodynamicStrip<f64>>
  {
    let stations: Vec<f64> =
      (0..=count).map(|i| 30.0 * i as f64 / count as f64).collect();
    let radii: Vec<f64> = stations.iter()
      .map(|x| 1.0 - ((x - 10.0).max(0.0) / 20.0).powi(2)).collect();
    strips_along_profile(&stations, &radii).unwrap()
  }

  #[test]
  fn the_lift_slope_is_two_on_the_base_for_any_number_of_strips()
  {
    let alpha = 1.0e-6_f64;
    let velocity = [200.0 * alpha.cos(), 0.0, 200.0 * alpha.sin()];
    for count in [1, 2, 7, 100]
    {
      let mut force = 0.0;
      for strip in body(count)
      {
        force += potential_strip_force(
          &strip, &LocalFlow::uniform(velocity), 1.2, 1.0)[2];
      }
      let coefficient = -force / (0.5 * 1.2 * 200.0 * 200.0 * PI);
      assert!((coefficient / alpha - 2.0).abs() < 1.0e-9, "{count} strips");
    }
  }

  #[test]
  fn a_body_that_closes_has_no_potential_force_but_a_moment()
  {
    // Munk: the moment on a slender closed body is rho u w times its volume
    let count = 400;
    let stations: Vec<f64> =
      (0..=count).map(|i| 20.0 * i as f64 / count as f64).collect();
    let radii: Vec<f64> =
      stations.iter().map(|x| 0.1 * (x * (20.0 - x)).sqrt() / 10.0).collect();
    let (mut total, mut volume) = (AerodynamicLoad::<f64>::zero(), 0.0);
    for strip in strips_along_profile(&stations, &radii).unwrap()
    {
      let flow = LocalFlow::uniform([50.0, 0.0, 3.0]);
      let force = potential_strip_force(&strip, &flow, 1.1, 1.0);
      total =
        total.add(&strip.pressure_load(&force).about_origin(strip.station));
      volume += PI * strip.mean_radius_squared() * strip.length;
    }
    assert!(total.force[2].abs() < 1.0e-12);
    let munk = 1.1 * 50.0 * 3.0 * volume;
    // the lever r r' of the axial push takes away a part of order (r/l)^2
    assert!((total.moment[1] / munk - 1.0).abs() < 2.0e-4, "{}",
      total.moment[1] / munk);
  }

  /// Eq. (12) with the crossflow of a rotating body against the integral of
  /// `d(S W)/dx`, which is known at the ends.
  #[test]
  fn rotation_enters_through_the_ends_only()
  {
    let (rate, density) = (0.02_f64, 0.9);
    let mut force = 0.0;
    for strip in body(11)
    {
      let flow = rigid_body_flow(&[300.0, 0.0, 5.0], &[0.0, rate, 0.0],
        strip.station);
      force += potential_strip_force(&strip, &flow, density, 1.0)[2];
    }
    // the base is at x = 0, where the crossflow is 5 m/s
    let expected = -density * 300.0 * PI * 5.0;
    assert!((force - expected).abs() < 1.0e-11 * expected.abs(), "{force}");
  }

  #[test]
  fn the_factor_of_ward_is_the_cosine_of_half_the_angle()
  {
    for degrees in [0.0_f64, 30.0, 90.0]
    {
      let alpha = degrees.to_radians();
      let factor = ward_factor(70.0 * alpha.cos(), 70.0);
      assert!((factor - (0.5 * alpha).cos()).abs() < 1.0e-15);
      assert_eq!(factor, ward_factor(-70.0 * alpha.cos(), 70.0));
    }
    assert_eq!(ward_factor(0.0_f64, 0.0), 1.0);
  }

  #[test]
  fn crossflow_drag_is_that_of_the_projected_area()
  {
    let strip = AerodynamicStrip::between(0.0_f64, 2.0, 3.0, 1.0).unwrap();
    let force = crossflow_strip_force(&strip, &[10.0, -3.0, 4.0], 1.5, 1.2);
    // projected area 3 (4 + 2) / 2 = 9 m^2
    let drag = 1.2 * 0.5 * 1.5 * 25.0 * 9.0;
    assert!((force[1] - 0.6 * drag).abs() < 1.0e-12);
    assert!((force[2] + 0.8 * drag).abs() < 1.0e-12);
  }

  #[test]
  fn a_blunt_end_makes_its_wake_at_once()
  {
    // a cylinder with a flat face lifts as its base does
    let area = PI * 4.0;
    for u in [80.0, -80.0]
    {
      let force = leading_end_force(area, &[u, 0.0, 2.0], 1.2, 1.0);
      assert!((force[2] + 1.2 * 80.0 * 2.0 * area).abs() < 1.0e-10);
    }
  }
}
