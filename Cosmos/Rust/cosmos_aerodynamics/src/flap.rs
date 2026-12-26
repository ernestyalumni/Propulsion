//! A flap: a flat plate that turns about a hinge, at any angle to the stream.
//! Note, section 8.
//!
//! C++ twin: `Aerodynamics/Flap.h`.

// `!(x > 0)` also refuses a value that is not a number.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add_scaled, cross, dot, norm, scale, Vector3};

use crate::compressible_flow::{
  stagnation_pressure_coefficient, vacuum_pressure_coefficient};
use crate::strip::AerodynamicLoad;
use crate::AerodynamicsError;

/// How fast the shape of the plate law turns from free-streamline to Newtonian
/// flow with Mach number, eq. (32): `((4 + pi) 1.839371 / 16)^2`, from the
/// slope `4 / M` of linear theory. Not fitted.
pub const PLATE_COMPRESSIBILITY: f64 = 0.67404;

/// Largest cosine of the angle between two axes that count as perpendicular.
const PERPENDICULAR_TOLERANCE: f64 = 1.0e-3;

/// `h` and `d_0`: the first axis as a unit vector, and the unit vector nearest
/// to the second that is perpendicular to it.
pub(crate) fn perpendicular_units<T: RealField>(
  axis: &Vector3<T>,
  other: &Vector3<T>,
) -> Result<(Vector3<T>, Vector3<T>), AerodynamicsError>
{
  let (axis_length, other_length) = (norm(axis), norm(other));
  let positive = |x: T| x > T::zero() && x.is_finite();
  if !(positive(axis_length) && positive(other_length))
  {
    return Err(AerodynamicsError::AxesNotPerpendicular);
  }
  let axis = scale(axis, T::one() / axis_length);
  let other = scale(other, T::one() / other_length);
  let overlap = dot(&axis, &other);
  if overlap.absolute_value() > T::from_f64(PERPENDICULAR_TOLERANCE)
  {
    return Err(AerodynamicsError::AxesNotPerpendicular);
  }
  let rest = add_scaled(&other, -overlap, &axis);
  Ok((axis, scale(&rest, T::one() / norm(&rest))))
}

/// A thin plate on a hinge, in body axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlapSurface<T>
{
  /// Of one side, m^2.
  pub area: T,
  /// Extent away from the hinge, m.
  pub chord: T,
  /// Extent along the hinge, m.
  pub span: T,
  /// From the hinge line to the centroid of the area, m.
  pub centroid_distance: T,
  /// A point of the hinge line abreast of the centroid, m.
  pub hinge_position: Vector3<T>,
  /// Unit vector along the hinge; a positive deflection is right-handed about
  /// it.
  pub hinge_axis: Vector3<T>,
  /// Unit vector from the hinge to the free edge at zero deflection.
  pub chord_direction: Vector3<T>,
}

impl<T: RealField> FlapSurface<T>
{
  /// From the area in m^2, chord, span and centroid distance in m, a point of
  /// the hinge abreast of the centroid in m, the axis of the hinge, and the
  /// direction to the free edge at zero deflection. The two directions may have
  /// any length and must be perpendicular within 0.06 degrees.
  pub fn new(
    area: T,
    chord: T,
    span: T,
    centroid_distance: T,
    hinge_position: Vector3<T>,
    hinge_axis: Vector3<T>,
    chord_direction: Vector3<T>,
  ) -> Result<Self, AerodynamicsError>
  {
    let positive = |x: T| x > T::zero() && x.is_finite();
    if !positive(area)
    {
      return Err(AerodynamicsError::NonPositiveArea);
    }
    if !(positive(chord) && positive(span))
    {
      return Err(AerodynamicsError::NonPositiveLength);
    }
    if !(centroid_distance.is_finite()
      && hinge_position.iter().all(|x| x.is_finite()))
    {
      return Err(AerodynamicsError::PositionNotFinite);
    }
    let (hinge_axis, chord_direction) =
      perpendicular_units(&hinge_axis, &chord_direction)?;
    Ok(Self {
      area, chord, span, centroid_distance, hinge_position, hinge_axis,
      chord_direction,
    })
  }

  /// Unit vectors along the chord and normal to the plate at a deflection in
  /// rad, eq. (30).
  pub fn axes(&self, deflection: T) -> (Vector3<T>, Vector3<T>)
  {
    let upright = cross(&self.hinge_axis, &self.chord_direction);
    let chord = add_scaled(
      &scale(&self.chord_direction, deflection.cosine()), deflection.sine(),
      &upright);
    (chord, cross(&self.hinge_axis, &chord))
  }

  /// The centroid at a deflection in rad, m in body axes. The velocity of this
  /// point is the one the load needs.
  pub fn centroid(&self, deflection: T) -> Vector3<T>
  {
    let (chord, _) = self.axes(deflection);
    add_scaled(&self.hinge_position, self.centroid_distance, &chord)
  }

  /// From the hinge position to the point where the continuum force acts, m,
  /// eq. (33): ahead of the centroid, toward the edge that leads. `velocity` is
  /// that of the centroid in m/s; at rest there is no force and the centroid
  /// is returned.
  pub fn center_of_pressure(&self, deflection: T, velocity: &Vector3<T>)
    -> Vector3<T>
  {
    let (chord, normal) = self.axes(deflection);
    let speed = norm(velocity);
    if speed == T::zero()
    {
      return scale(&chord, self.centroid_distance);
    }
    let sine = (dot(velocity, &normal) / speed).absolute_value();
    let shift = T::from_f64(0.75)
      / (T::from_f64(4.0) + T::pi() * sine) / speed;
    let along_chord = self.centroid_distance
      + shift * self.chord * dot(velocity, &chord);
    let along_hinge = shift * self.span * dot(velocity, &self.hinge_axis);
    add_scaled(
      &scale(&chord, along_chord), along_hinge, &self.hinge_axis)
  }
}

/// The load on a flap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlapLoad<T>
{
  /// Force, and moment about the hinge position.
  pub load: AerodynamicLoad<T>,
  /// Moment of the air about the hinge axis, N m, eq. (35). An actuator holds
  /// the opposite.
  pub hinge_moment: T,
}

/// Normal-force coefficient of a plate on the area of one side, eq. (32), from
/// the Mach number, the sine of the angle between stream and plate, the level
/// `F` of a plate broadside, and `c_p / c_v`.
pub fn plate_normal_force_coefficient<T: RealField>(
  mach: T,
  sine: T,
  level: T,
  heat_capacity_ratio: T,
) -> T
{
  let one = T::one();
  let four = T::from_f64(4.0);
  let mach_squared = mach * mach;
  let compressibility = T::from_f64(PLATE_COMPRESSIBILITY)
    * mach_squared * mach_squared / (one + mach_squared);
  let subsonic_share = one / (one + compressibility).square_root();
  let free_streamline = (four + T::pi()) * sine / (four + T::pi() * sine);
  let shape = subsonic_share * free_streamline
    + (one - subsonic_share) * sine * sine;
  let stagnation = stagnation_pressure_coefficient(mach, heat_capacity_ratio);
  let bound =
    stagnation + vacuum_pressure_coefficient(mach, heat_capacity_ratio);
  (level * stagnation * shape).minimum(bound)
}

#[cfg(test)]
mod tests
{
  use super::*;
  use core::f64::consts::{FRAC_PI_2, PI};
  use cosmos_numerical::quadrature::gauss_legendre::GaussLegendreRule;

  fn flap() -> FlapSurface<f64>
  {
    FlapSurface::new(
      20.0, 4.0, 5.0, 2.0, [40.0, 4.5, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0])
      .unwrap()
  }

  /// Kirchhoff's integrals of section 8, by quadrature in `t = sin(phi)`.
  fn free_streamline(alpha: f64) -> (f64, f64)
  {
    let rule = GaussLegendreRule::new(24).unwrap();
    let cosine = alpha.cos();
    let (mut chord, mut force, mut moment) = (0.0, 0.0, 0.0);
    // position along the plate as a running integral over small steps
    let count = 60;
    for i in 0..count
    {
      let step = PI / count as f64;
      let from = -FRAC_PI_2 + step * i as f64;
      let length = |phi: f64| (1.0 + phi.cos())
        / (1.0 - phi.sin() * cosine).powi(3) * phi.cos();
      let push = |phi: f64| 2.0 * phi.cos()
        / (1.0 - phi.sin() * cosine).powi(3) * phi.cos();
      let position = |phi: f64| chord + rule.integrate(length, from, phi);
      moment += rule.integrate(
        |phi| push(phi) * position(phi), from, from + step);
      force += rule.integrate(push, from, from + step);
      chord += rule.integrate(length, from, from + step);
    }
    // coefficient, and distance of the force ahead of the centre in chords. The
    // stream runs toward t = 1, so the leading edge is at t = -1.
    (force / chord, 0.5 - moment / force / chord)
  }

  #[test]
  fn low_speed_is_kirchhoffs_flow()
  {
    for degrees in [10.0_f64, 30.0, 50.0, 90.0]
    {
      let alpha = degrees.to_radians();
      let (coefficient, ahead) = free_streamline(alpha);
      let sine = alpha.sin();
      let closed = 2.0 * PI * sine / (4.0 + PI * sine);
      assert!((coefficient - closed).abs() < 1.0e-9, "{degrees}");
      // the level of 90 degrees is free, the shape is not
      let value = plate_normal_force_coefficient(0.0, sine, 1.0, 1.4)
        / plate_normal_force_coefficient(0.0, 1.0, 1.0, 1.4);
      assert!((value - closed * (4.0 + PI) / (2.0 * PI)).abs() < 1.0e-14);
      // a plate in the x-y plane, moving forward and down
      let plate = FlapSurface::new(1.0, 1.0, 1.0, 0.0, [0.0; 3],
        [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]).unwrap();
      let point = plate.center_of_pressure(0.0, &[alpha.cos(), 0.0, sine]);
      assert!((point[0] - ahead).abs() < 1.0e-9, "{degrees}: {ahead}");
      assert!(point[1].abs() < 1.0e-16 && point[2].abs() < 1.0e-16);
    }
  }

  #[test]
  fn high_speed_has_the_slope_of_linear_theory_and_a_newtonian_shape()
  {
    let mach = 1.0e3;
    let c = |sine: f64| plate_normal_force_coefficient(mach, sine, 1.0, 1.4);
    assert!((c(1.0e-7) / 1.0e-7 * mach - 4.0).abs() < 2.0e-3);
    assert!((c(0.5) / c(1.0) - 0.25).abs() < 1.0e-3);
  }

  #[test]
  fn no_plate_beats_stagnation_pressure_against_a_vacuum()
  {
    for i in 1..200
    {
      let mach = 0.1 * i as f64;
      let c = plate_normal_force_coefficient(mach, 1.0, 1.5, 1.4);
      let bound = stagnation_pressure_coefficient(mach, 1.4)
        + 2.0 / (1.4 * mach * mach);
      assert!(c <= bound);
    }
  }

  #[test]
  fn a_deflection_turns_the_plate_about_its_hinge()
  {
    let flap = flap();
    assert_eq!(flap.hinge_axis, [1.0, 0.0, 0.0]);
    let (chord, normal) = flap.axes(0.0);
    assert_eq!(chord, [0.0, 1.0, 0.0]);
    assert_eq!(normal, [0.0, 0.0, 1.0]);
    let (chord, normal) = flap.axes(FRAC_PI_2);
    assert!((chord[2] - 1.0).abs() < 1.0e-15);
    assert!((normal[1] + 1.0).abs() < 1.0e-15);
    let centroid = flap.centroid(FRAC_PI_2);
    assert!((centroid[1] - 4.5).abs() < 1.0e-15 && centroid[2] == 2.0);
  }

  #[test]
  fn a_flap_needs_a_shape_and_two_axes()
  {
    let make = |area, chord, axis, direction|
      FlapSurface::<f64>::new(area, chord, 1.0, 0.5, [0.0; 3], axis, direction);
    let (x, y) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
    use AerodynamicsError::*;
    assert_eq!(make(0.0, 1.0, x, y), Err(NonPositiveArea));
    assert_eq!(make(1.0, f64::NAN, x, y), Err(NonPositiveLength));
    assert_eq!(make(1.0, 1.0, x, x), Err(AxesNotPerpendicular));
    assert_eq!(make(1.0, 1.0, [0.0; 3], y), Err(AxesNotPerpendicular));
    assert_eq!(make(1.0, 1.0, x, [0.01, 1.0, 0.0]), Err(AxesNotPerpendicular));
    // a small slip of the pen is taken out
    let nearly = make(1.0, 1.0, x, [5.0e-4, 1.0, 0.0]).unwrap();
    assert!(nearly.chord_direction[0].abs() < 1.0e-18);
    assert_eq!(
      FlapSurface::new(1.0, 1.0, 1.0, 0.5, [f64::NAN, 0.0, 0.0], x, y),
      Err(PositionNotFinite));
  }
}
