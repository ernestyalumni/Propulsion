//! The geometry of a shear-coaxial injection element: a round post inside an
//! annulus, and the ratio of the momentum fluxes of the two streams (note,
//! §7.1).
//!
//! Flow and speed of each stream come from `orifice`. Which ratio atomizes well
//! is an empirical question this module does not answer.
//! C++ twin: `Propulsion/LiquidRocketEngine/ThrustChamber/CoaxialElement.h`.

use cosmos_numerical::field::RealField;

use super::{positive, ThrustChamberError};

/// A post of inner and outer radius a < b, and the annular gap around it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoaxialElement<T: RealField>
{
  post_inner_radius: T,
  post_outer_radius: T,
  annulus_gap: T,
}

impl<T: RealField> CoaxialElement<T>
{
  /// Radii of the post and radial width of the gap, m.
  pub fn new(
    post_inner_radius: T,
    post_outer_radius: T,
    annulus_gap: T) -> Result<Self, ThrustChamberError>
  {
    positive(post_inner_radius, ThrustChamberError::NonPositiveLength)?;
    positive(post_outer_radius, ThrustChamberError::NonPositiveLength)?;
    positive(annulus_gap, ThrustChamberError::NonPositiveLength)?;
    if !(post_outer_radius > post_inner_radius)
    {
      return Err(ThrustChamberError::NonPositiveLength);
    }
    Ok(Self { post_inner_radius, post_outer_radius, annulus_gap })
  }

  /// The element with the given flow areas, m^2, and post wall, m.
  pub fn from_areas(
    post_area: T,
    post_wall_thickness: T,
    annulus_area: T) -> Result<Self, ThrustChamberError>
  {
    positive(post_area, ThrustChamberError::NonPositiveArea)?;
    positive(post_wall_thickness, ThrustChamberError::NonPositiveLength)?;
    positive(annulus_area, ThrustChamberError::NonPositiveArea)?;
    let inner = (post_area / T::pi()).square_root();
    let outer = inner + post_wall_thickness;
    // c^2 - b^2 = A / pi, divided by c + b so that a thin gap keeps its digits.
    let square_difference = annulus_area / T::pi();
    let gap = square_difference
      / ((outer * outer + square_difference).square_root() + outer);
    Self::new(inner, outer, gap)
  }

  /// m.
  pub fn post_inner_radius(&self) -> T { self.post_inner_radius }
  /// m.
  pub fn post_outer_radius(&self) -> T { self.post_outer_radius }
  /// Radial width of the annulus, m.
  pub fn annulus_gap(&self) -> T { self.annulus_gap }

  /// Flow area inside the post, m^2.
  pub fn post_area(&self) -> T
  {
    T::pi() * self.post_inner_radius * self.post_inner_radius
  }

  /// Flow area of the annulus, m^2.
  pub fn annulus_area(&self) -> T
  {
    T::pi() * self.annulus_gap
      * (T::from_f64(2.0) * self.post_outer_radius + self.annulus_gap)
  }
}

/// J = (rho v^2)_annulus / (rho v^2)_post, from densities in kg/m^3 and speeds
/// in m/s.
pub fn momentum_flux_ratio<T: RealField>(
  annulus_density: T,
  annulus_velocity: T,
  post_density: T,
  post_velocity: T) -> T
{
  annulus_density * annulus_velocity * annulus_velocity
    / (post_density * post_velocity * post_velocity)
}

#[cfg(test)]
mod tests
{
  use super::super::orifice::{IncompressibleLiquid, InjectedFluid};
  use super::super::test_support::{assert_close, simpson};
  use super::*;

  #[test]
  fn areas_round_trip_and_match_an_integration_over_the_gap()
  {
    for annulus_area in [1.0e-12, 3.0e-6, 4.0e-3]
    {
      let element =
        CoaxialElement::from_areas(2.0e-5, 4.0e-4, annulus_area).unwrap();
      assert_close(element.post_area(), 2.0e-5, 1.0e-15);
      assert_close(element.annulus_area(), annulus_area, 1.0e-14);
      let inner = element.post_outer_radius();
      // r = inner + s, so that a thin gap is resolved.
      let area = simpson(
        |s| 2.0 * core::f64::consts::PI * (inner + s),
        0.0,
        element.annulus_gap(),
        4,
      );
      assert_close(area, annulus_area, 1.0e-13);
    }
  }

  /// For two liquids into the same chamber the densities cancel:
  /// J = (C_d^2 drop)_annulus / (C_d^2 drop)_post.
  #[test]
  fn the_momentum_flux_ratio_of_liquids_depends_on_the_drops_only()
  {
    let face = 5.0e6;
    for (annulus_density, post_density) in [(424.0, 1141.0), (810.0, 71.0)]
    {
      let speed = |density: f64, coefficient: f64, drop: f64|
        InjectedFluid::Liquid(IncompressibleLiquid::new(density).unwrap())
          .jet_velocity(coefficient, face + drop, face)
          .unwrap();
      let ratio = momentum_flux_ratio(
        annulus_density,
        speed(annulus_density, 0.7, 1.5e6),
        post_density,
        speed(post_density, 0.9, 1.0e6),
      );
      assert_close(ratio, 0.49 * 1.5 / 0.81, 1.0e-13);
    }
  }

  #[test]
  fn refuses_an_element_that_does_not_nest()
  {
    use ThrustChamberError::*;
    let make = CoaxialElement::<f64>::new;
    assert_eq!(make(2.0e-3, 2.0e-3, 1.0e-4), Err(NonPositiveLength));
    assert_eq!(make(2.0e-3, 2.5e-3, 0.0), Err(NonPositiveLength));
    assert_eq!(make(-2.0e-3, 2.5e-3, 1.0e-4), Err(NonPositiveLength));
    assert_eq!(make(2.0e-3, f64::INFINITY, 1.0e-4), Err(NonPositiveLength));
    let from_areas = CoaxialElement::<f64>::from_areas;
    assert_eq!(from_areas(0.0, 1.0e-4, 1.0e-6), Err(NonPositiveArea));
    assert_eq!(from_areas(1.0e-6, 0.0, 1.0e-6), Err(NonPositiveLength));
    assert_eq!(from_areas(1.0e-6, 1.0e-4, f64::NAN), Err(NonPositiveArea));
  }
}
