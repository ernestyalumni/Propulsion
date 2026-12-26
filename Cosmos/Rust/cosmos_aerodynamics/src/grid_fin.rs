//! A grid fin: a lattice of thin walls whose cells turn the flow. Note,
//! section 9.
//!
//! C++ twin: `Aerodynamics/GridFin.h`.

// `!(x > 0)` also refuses a value that is not a number.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add_scaled, cross, dot, scale, Vector3};

use crate::flap::perpendicular_units;
use crate::AerodynamicsError;

/// A lattice fin that turns about its span, in body axes. At zero deflection
/// its cells are open along the axis of the body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridFin<T>
{
  /// Area seen along the cells, m^2. The published coefficients belong to 0.9
  /// of width times height.
  pub frontal_area: T,
  /// Where the force acts, m.
  pub position: Vector3<T>,
  /// Unit vector along the span, from the body outward. A positive deflection
  /// is right-handed about it.
  pub span_axis: Vector3<T>,
}

impl<T: RealField> GridFin<T>
{
  /// From the frontal area in m^2, the point of the force in m, and the span
  /// axis, which must be perpendicular to x and may have any length.
  pub fn new(frontal_area: T, position: Vector3<T>, span_axis: Vector3<T>)
    -> Result<Self, AerodynamicsError>
  {
    if !(frontal_area > T::zero() && frontal_area.is_finite())
    {
      return Err(AerodynamicsError::NonPositiveArea);
    }
    if !position.iter().all(|x| x.is_finite())
    {
      return Err(AerodynamicsError::PositionNotFinite);
    }
    let (_, span_axis) =
      perpendicular_units(&[T::one(), T::zero(), T::zero()], &span_axis)?;
    Ok(Self { frontal_area, position, span_axis })
  }

  /// Unit vectors along the cells and across them at a deflection in rad,
  /// eq. (36).
  pub fn axes(&self, deflection: T) -> (Vector3<T>, Vector3<T>)
  {
    let forward = [T::one(), T::zero(), T::zero()];
    let across = cross(&self.span_axis, &forward);
    let cells = add_scaled(
      &scale(&forward, deflection.cosine()), deflection.sine(), &across);
    (cells, cross(&self.span_axis, &cells))
  }

  /// Force, eq. (37), N in body components, from the velocity of the fin
  /// relative to the air in m/s, the density in kg/m^3 and the two coefficients
  /// on the frontal area: slope of the normal force per rad, and axial force.
  pub fn force(
    &self,
    deflection: T,
    velocity: &Vector3<T>,
    density: T,
    normal_slope: T,
    axial_coefficient: T,
  ) -> Vector3<T>
  {
    let (cells, across) = self.axes(deflection);
    let through = dot(velocity, &cells);
    let factor = -T::from_f64(0.5) * density * self.frontal_area
      * through.absolute_value();
    add_scaled(
      &scale(&cells, factor * axial_coefficient * through),
      factor * normal_slope * dot(velocity, &across), &across)
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  #[test]
  fn a_small_angle_gives_the_measured_slope_and_axial_force()
  {
    let fin = GridFin::new(8.0, [60.0, 0.0, 6.0], [0.0, 0.0, 2.0]).unwrap();
    let alpha = 1.0e-5_f64;
    // span along z, so sideslip loads it
    let velocity = [300.0 * alpha.cos(), 300.0 * alpha.sin(), 0.0];
    let force = fin.force(0.0, &velocity, 1.1, 2.4, 0.5);
    let scale = 0.5 * 1.1 * 9.0e4 * 8.0;
    assert!((force[0] / scale + 0.5).abs() < 1.0e-9);
    assert!((force[1] / scale + 2.4 * alpha).abs() < 1.0e-13);
    assert_eq!(force[2], 0.0);
  }

  #[test]
  fn a_deflection_acts_as_an_angle_of_attack()
  {
    let fin = GridFin::new(8.0, [60.0, 0.0, 6.0], [0.0, 0.0, 1.0]).unwrap();
    let deflection = 0.2_f64;
    // about +z the cells turn from x to y; the flow then comes from -y of them
    let force = fin.force(deflection, &[300.0, 0.0, 0.0], 1.1, 2.4, 0.0);
    assert!(force[1] > 0.0 && force[0] < 0.0);
    // the same relative flow from a turned vehicle
    let turned = fin.force(
      0.0, &[300.0 * deflection.cos(), -300.0 * deflection.sin(), 0.0],
      1.1, 2.4, 0.0);
    assert!((force[1] - turned[1] * deflection.cos()).abs() < 1.0e-9);
  }

  #[test]
  fn cells_closed_to_the_flow_carry_nothing()
  {
    let fin = GridFin::new(8.0, [0.0; 3], [0.0, 1.0, 0.0]).unwrap();
    assert_eq!(fin.force(0.0, &[0.0, 0.0, 50.0], 1.0, 2.4, 0.5), [0.0; 3]);
    // tail first the axial force pushes the other way
    let force = fin.force(0.0, &[-100.0, 0.0, 0.0], 1.0, 2.4, 0.5);
    assert!(force[0] > 0.0);
  }

  #[test]
  fn a_fin_needs_an_area_and_a_span_across_the_body()
  {
    use AerodynamicsError::*;
    let y = [0.0, 1.0, 0.0];
    assert_eq!(GridFin::new(-1.0, [0.0; 3], y), Err(NonPositiveArea));
    assert_eq!(
      GridFin::new(1.0, [0.0, f64::NAN, 0.0], y), Err(PositionNotFinite));
    assert_eq!(
      GridFin::new(1.0, [0.0; 3], [1.0, 1.0, 0.0]), Err(AxesNotPerpendicular));
  }
}
