//! The force of the air on a slender body at any angle to the wind.

use super::not_negative;
use crate::guidance::GuidanceError;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add_scaled, dot, norm, scale, Vector3};

/// The drag areas `C S` of a body of revolution across and along its axis.
///
/// Each component of the wind makes a force against itself and proportional to
/// its own square, section 6.1 of the note. The part across the axis is the
/// crossflow term of Jorgensen, NASA TR R-474, equation (2.9); the potential
/// flow term beside it is left out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossflowDrag<T: RealField>
{
  /// m^2, with the wind at right angles to the axis.
  pub broadside_area: T,
  /// m^2, with the wind along the axis.
  pub axial_area: T,
}

impl<T: RealField> CrossflowDrag<T>
{
  /// Areas in m^2, zero or more.
  pub fn new(
    broadside_area: T,
    axial_area: T) -> Result<Self, GuidanceError>
  {
    Ok(Self {
      broadside_area: not_negative(broadside_area, "broadside_area")?,
      axial_area: not_negative(axial_area, "axial_area")?,
    })
  }

  /// N. `density` in kg/m^3, `axis` the unit vector of the body axis,
  /// `air_relative_velocity` in m/s; all vectors in the same axes.
  pub fn force(
    &self,
    density: T,
    axis: &Vector3<T>,
    air_relative_velocity: &Vector3<T>) -> Vector3<T>
  {
    let along = scale(axis, dot(air_relative_velocity, axis));
    let across = add_scaled(air_relative_velocity, -T::one(), &along);
    let factor = -density / T::from_f64(2.0);
    add_scaled(
      &scale(&across, factor * self.broadside_area * norm(&across)),
      factor * self.axial_area * norm(&along),
      &along)
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  const BODY: CrossflowDrag<f64> =
    CrossflowDrag { broadside_area: 600.0, axial_area: 50.0 };

  #[test]
  fn the_force_has_the_normal_and_axial_parts_of_the_angle_of_attack()
  {
    let (density, speed) = (0.9, 80.0);
    let pressure = 0.5 * density * speed * speed;
    for degrees in [0.0_f64, 20.0, 75.0, 90.0, 130.0, 180.0]
    {
      let (sine, cosine) = degrees.to_radians().sin_cos();
      // Body axis x, wind on the shield: velocity = V (cos, 0, sin).
      let force = BODY.force(
        density, &[1.0, 0.0, 0.0], &[speed * cosine, 0.0, speed * sine]);
      let normal = pressure * 600.0 * sine * sine;
      let axial = pressure * 50.0 * cosine * cosine.abs();
      assert!((force[2] + normal).abs() < 1.0e-9 * pressure * 600.0);
      assert!((force[0] + axial).abs() < 1.0e-9 * pressure * 600.0);
      assert_eq!(force[1], 0.0);
    }
  }

  #[test]
  fn the_air_never_adds_energy_and_still_air_makes_no_force()
  {
    let axis = [0.6, 0.0, 0.8];
    for velocity in [[1.0, 2.0, -3.0], [-50.0, 4.0, 0.0], [0.0, 0.0, 9.0]]
    {
      assert!(dot(&BODY.force(1.2, &axis, &velocity), &velocity) < 0.0);
    }
    assert_eq!(BODY.force(1.2, &axis, &[0.0; 3]), [0.0; 3]);
  }

  #[test]
  fn negative_areas_are_refused()
  {
    assert_eq!(
      CrossflowDrag::new(-1.0, 1.0),
      Err(GuidanceError::Negative("broadside_area")));
    assert_eq!(
      CrossflowDrag::new(1.0, f64::NAN),
      Err(GuidanceError::Negative("axial_area")));
  }
}
