//! The gas-side wall of the cooled part of a thrust chamber, as points along
//! the axis (note, section 11).
//!
//! C++ twin: `Propulsion/LiquidRocketEngine/Cooling/WallProfile.h`.

use cosmos_numerical::field::RealField;

use super::{positive, CoolingError};
use crate::liquid_engine::nozzle::contour::BellContour;
use crate::liquid_engine::thrust_chamber::chamber_geometry::ChamberGeometry;

/// Relative difference allowed between the throat radii, and between the
/// angles, of a chamber and a nozzle that are joined.
const JOINT_TOLERANCE: f64 = 1.0e-9;

/// Points of the wall in the direction of the gas.
#[derive(Clone, Debug, PartialEq)]
pub struct WallProfile<T: RealField>
{
  /// m, increasing, zero at the throat.
  axial_positions: Vec<T>,
  /// m.
  radii: Vec<T>,
  /// Along the wall from the first point, m.
  arc_lengths: Vec<T>,
}

impl<T: RealField> WallProfile<T>
{
  /// At least two points of axial position, zero at the throat and increasing
  /// downstream, and radius, in m. Corners of the wall have to be points:
  /// between points the march is accurate to second order only where the wall
  /// is smooth. The throat should be a point too: a march reports nothing
  /// between points, and the hottest wall is there.
  pub fn new(points: &[[T; 2]]) -> Result<Self, CoolingError<T>>
  {
    if points.len() < 2
    {
      return Err(CoolingError::InvalidInput {
        name: "number of wall points",
        value: T::from_f64(points.len() as f64) });
    }
    let mut profile = Self
    {
      axial_positions: Vec::with_capacity(points.len()),
      radii: Vec::with_capacity(points.len()),
      arc_lengths: Vec::with_capacity(points.len()),
    };
    let mut arc_length = T::zero();
    for (i, [axial_position, radius]) in points.iter().copied().enumerate()
    {
      positive("wall radius", radius)?;
      if !axial_position.is_finite()
      {
        return Err(CoolingError::InvalidInput {
          name: "axial position", value: axial_position });
      }
      if i > 0
      {
        let step = positive(
          "axial step", axial_position - profile.axial_positions[i - 1])?;
        let rise = radius - profile.radii[i - 1];
        arc_length = arc_length + (step * step + rise * rise).square_root();
      }
      profile.axial_positions.push(axial_position);
      profile.radii.push(radius);
      profile.arc_lengths.push(arc_length);
    }
    Ok(profile)
  }

  /// Cylinder and cone of a chamber, the two arcs of a bell nozzle, and its
  /// parabola as far as `end`, m downstream of the throat, with `panels` equal
  /// steps each.
  ///
  /// The arc before the throat replaces the sharp throat of the chamber: the
  /// cone starts where the arc ends and keeps its angle, so the injector moves
  /// upstream while the cylinder keeps its length.
  pub fn from_chamber(
    chamber: &ChamberGeometry<T>,
    nozzle: &BellContour<T>,
    end: T,
    panels: usize) -> Result<Self, CoolingError<T>>
  {
    let throat_radius = nozzle.throat_radius();
    let arc = nozzle.upstream_arc();
    let tolerance = T::from_f64(JOINT_TOLERANCE);
    let agree = |name, found: T, expected: T|
      if (found - expected).absolute_value() <= tolerance * expected
      {
        Ok(())
      }
      else
      {
        Err(CoolingError::InvalidInput { name, value: found })
      };
    agree(
      "throat radius of the chamber", chamber.throat_radius(), throat_radius)?;
    agree(
      "convergent angle of the chamber",
      chamber.convergent_half_angle(), arc.angle())?;
    let cone_rise = positive(
      "rise of the cone", chamber.chamber_radius() - arc.end_radius())?;
    let count = T::from_f64(panels as f64);
    positive("number of panels", count)?;
    let downstream_arc_end = nozzle.downstream_arc().axial_extent();
    if !(end > downstream_arc_end && end <= nozzle.length())
    {
      return Err(CoolingError::InvalidInput {
        name: "end of the cooled nozzle", value: end });
    }

    let arc_start = -arc.axial_extent();
    let slope = arc.angle().tangent();
    let cone_start = arc_start - cone_rise / slope;
    let mut starts = vec![cone_start, arc_start, T::zero(), downstream_arc_end];
    if chamber.cylinder_length() > T::zero()
    {
      starts.insert(0, cone_start - chamber.cylinder_length());
    }
    let radius_at = |axial_position: T|
      if axial_position <= cone_start
      {
        Some(chamber.chamber_radius())
      }
      else if axial_position < arc_start
      {
        Some(arc.end_radius() + (arc_start - axial_position) * slope)
      }
      else
      {
        nozzle.wall_point(axial_position).map(|point| point.radius)
      };
    let mut points = Vec::with_capacity(starts.len() * panels + 1);
    let mut add = |axial_position: T|
    {
      let radius = radius_at(axial_position).ok_or(
        CoolingError::InvalidInput {
          name: "axial position", value: axial_position })?;
      points.push([axial_position, radius]);
      Ok::<(), CoolingError<T>>(())
    };
    for (i, start) in starts.iter().copied().enumerate()
    {
      let stop = starts.get(i + 1).copied().unwrap_or(end);
      for panel in 0..panels
      {
        let share = T::from_f64(panel as f64) / count;
        add(start + (stop - start) * share)?;
      }
    }
    add(end)?;
    Self::new(&points)
  }

  /// Number of points; all lists have this length.
  pub fn len(&self) -> usize { self.radii.len() }
  /// Never: a profile has two points at least.
  pub fn is_empty(&self) -> bool { false }
  /// m from the throat, negative before it.
  pub fn axial_positions(&self) -> &[T] { &self.axial_positions }
  /// m.
  pub fn radii(&self) -> &[T] { &self.radii }
  /// Along the wall from the first point, sums of chords, m.
  pub fn arc_lengths(&self) -> &[T] { &self.arc_lengths }

  /// Surface of revolution by the trapezoidal rule over the arc length, m^2.
  /// For straight parts this is the exact area of a cone.
  pub fn surface_area(&self) -> T
  {
    (1..self.len()).fold(T::zero(), |sum, i| sum + T::pi()
      * (self.radii[i - 1] + self.radii[i])
      * (self.arc_lengths[i] - self.arc_lengths[i - 1]))
  }

  /// An error unless a list has one entry per point.
  pub(super) fn check_count(&self, found: usize) -> Result<(), CoolingError<T>>
  {
    if found != self.len()
    {
      return Err(CoolingError::StationCountMismatch {
        expected: self.len(), found });
    }
    Ok(())
  }
}

#[cfg(test)]
mod tests
{
  use super::super::test_support::{assert_close, chamber_and_nozzle, refused};
  use super::*;

  #[test]
  fn arc_length_and_area_of_a_cone()
  {
    let profile = WallProfile::new(&[[-0.4, 0.4], [-0.1, 0.1]]).unwrap();
    assert_close(profile.arc_lengths()[1], 0.3 * f64::sqrt(2.0), 1.0e-15);
    // pi (r1 + r2) times the slant.
    assert_close(
      profile.surface_area(),
      std::f64::consts::PI * 0.5 * 0.3 * f64::sqrt(2.0), 1.0e-15);
  }

  /// Length and area of the joined contour come out as the sum of what the two
  /// modules say about their parts, with an error that falls as the square of
  /// the step.
  #[test]
  fn joins_chamber_and_nozzle()
  {
    let (chamber, nozzle) = chamber_and_nozzle(0.05);
    let arc = nozzle.upstream_arc();
    let slant =
      (chamber.chamber_radius() - arc.end_radius()) / arc.angle().sin();
    let length = 0.1 + slant + arc.length() + nozzle.wall_length();
    let area = 2.0 * std::f64::consts::PI * chamber.chamber_radius() * 0.1
      + std::f64::consts::PI * (chamber.chamber_radius() + arc.end_radius())
        * slant
      + arc.surface_area() + nozzle.surface_area();
    let errors = |panels: usize|
    {
      let profile = WallProfile::from_chamber(
        &chamber, &nozzle, nozzle.length(), panels).unwrap();
      assert_eq!(profile.len(), 5 * panels + 1);
      [
        length - profile.arc_lengths()[5 * panels],
        area - profile.surface_area(),
      ]
    };
    let (coarse, fine) = (errors(20), errors(40));
    for (coarse, fine) in coarse.into_iter().zip(fine)
    {
      assert!(coarse.abs() < 1.0e-3);
      assert!((coarse / fine - 4.0).abs() < 0.1, "{}", coarse / fine);
    }
  }

  #[test]
  fn corners_are_points_and_the_throat_is_the_narrowest()
  {
    let (chamber, nozzle) = chamber_and_nozzle(0.05);
    let profile =
      WallProfile::from_chamber(&chamber, &nozzle, 0.1, 7).unwrap();
    let positions = profile.axial_positions();
    let radii = profile.radii();
    assert_eq!(positions[21], 0.0);
    assert_close(radii[21], 0.05, 1.0e-14);
    assert!(radii.iter().all(|radius| *radius >= radii[21]));
    assert_eq!(radii[0], chamber.chamber_radius());
    assert_close(radii[7], chamber.chamber_radius(), 1.0e-15);
    assert_close(positions[7] - positions[0], 0.1, 1.0e-14);
    assert_close(positions[14], -0.075 * 0.5, 1.0e-14);
    assert_close(positions[28], 0.0191 * 0.5, 1.0e-14);
    assert_eq!(positions[35], 0.1);
    assert_close(
      radii[35], nozzle.wall_point(0.1).unwrap().radius, 1.0e-15);
    // Slope of the cone.
    assert_close(
      (radii[7] - radii[14]) / (positions[14] - positions[7]),
      f64::to_radians(30.0).tan(), 1.0e-12);

    let bare = ChamberGeometry::new(
      chamber.throat_area(), 2.5, chamber.convergent_half_angle(), 0.0)
      .unwrap();
    assert_eq!(
      WallProfile::from_chamber(&bare, &nozzle, 0.1, 7).unwrap().len(), 29);
  }

  #[test]
  fn refuses_what_does_not_join()
  {
    let points = |list: &[[f64; 2]]| WallProfile::new(list);
    assert!(refused(points(&[[0.0, 1.0]]), "number of wall points"));
    assert!(refused(points(&[[0.0, 1.0], [0.0, 1.0]]), "axial step"));
    assert!(refused(points(&[[0.0, 1.0], [1.0, 0.0]]), "wall radius"));
    assert!(refused(
      points(&[[f64::NAN, 1.0], [1.0, 1.0]]), "axial position"));

    let (chamber, nozzle) = chamber_and_nozzle(0.05);
    let (other, _) = chamber_and_nozzle(0.051);
    let join = |chamber: &ChamberGeometry<f64>, end: f64, panels: usize|
      WallProfile::from_chamber(chamber, &nozzle, end, panels);
    assert!(refused(join(&other, 0.1, 5), "throat radius of the chamber"));
    let steep = ChamberGeometry::new(
      chamber.throat_area(), 2.5, 0.6, 0.1).unwrap();
    assert!(refused(join(&steep, 0.1, 5), "convergent angle of the chamber"));
    // The arc alone rises to an area ratio of 1.44.
    let narrow = ChamberGeometry::new(
      chamber.throat_area(), 1.4, chamber.convergent_half_angle(), 0.1)
      .unwrap();
    assert!(refused(join(&narrow, 0.1, 5), "rise of the cone"));
    assert!(refused(join(&chamber, 0.001, 5), "end of the cooled nozzle"));
    assert!(refused(join(&chamber, 9.0, 5), "end of the cooled nozzle"));
    assert!(refused(join(&chamber, 0.1, 0), "number of panels"));
  }
}
