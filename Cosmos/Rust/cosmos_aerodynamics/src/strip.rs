//! The pieces of a body of revolution, the velocity each one sees, and the
//! load it returns. Note, sections 1 and 2.
//!
//! Body axes: x forward to the nose, z to the windward side, `y = z x x`. A
//! station is a value of x, measured from the gimbal plane.
//! C++ twin: `Aerodynamics/Strip.h`.

// `!(x > 0)` also refuses a value that is not a number.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, cross, scale, zero_vector, Vector3};

use crate::AerodynamicsError;

/// A conical frustum: a piece of a body of revolution between two stations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AerodynamicStrip<T>
{
  /// Station of the middle, m.
  pub station: T,
  /// Extent along x, m.
  pub length: T,
  /// Radius at the middle, m.
  pub radius: T,
  /// dr/dx, dimensionless. Negative on a nose.
  pub radius_slope: T,
}

impl<T: RealField> AerodynamicStrip<T>
{
  /// From the station of the middle in m, the length in m, the radius at the
  /// middle in m and the slope dr/dx. No end may have a negative radius.
  pub fn new(station: T, length: T, radius: T, radius_slope: T)
    -> Result<Self, AerodynamicsError>
  {
    if !station.is_finite()
    {
      return Err(AerodynamicsError::PositionNotFinite);
    }
    if !(length > T::zero() && length.is_finite())
    {
      return Err(AerodynamicsError::NonPositiveLength);
    }
    let half_change = radius_slope.absolute_value() * length / T::from_f64(2.0);
    let rounding = T::from_f64(8.0) * T::machine_epsilon() * radius;
    if !(radius > T::zero() && radius.is_finite()
      && half_change <= radius + rounding)
    {
      return Err(AerodynamicsError::RadiusOutOfRange);
    }
    Ok(Self { station, length, radius, radius_slope })
  }

  /// From the station and radius of the aft end and of the forward end, m. One
  /// of the radii may be zero.
  pub fn between(
    aft_station: T,
    aft_radius: T,
    forward_station: T,
    forward_radius: T,
  ) -> Result<Self, AerodynamicsError>
  {
    if !(aft_station.is_finite() && forward_station.is_finite())
    {
      return Err(AerodynamicsError::PositionNotFinite);
    }
    let half = T::from_f64(0.5);
    let length = forward_station - aft_station;
    if !(length > T::zero())
    {
      return Err(AerodynamicsError::NonPositiveLength);
    }
    if !(aft_radius >= T::zero() && forward_radius >= T::zero())
    {
      return Err(AerodynamicsError::RadiusOutOfRange);
    }
    Self::new(
      aft_station + half * length,
      length,
      half * (aft_radius + forward_radius),
      (forward_radius - aft_radius) / length)
  }

  /// `1 + r'^2`, the square of slant length over axial length.
  pub fn slant_squared(&self) -> T
  {
    T::one() + self.radius_slope * self.radius_slope
  }

  /// Mean of the radius squared along the strip, m^2.
  pub fn mean_radius_squared(&self) -> T
  {
    let change = self.radius_slope * self.length;
    self.radius * self.radius + change * change / T::from_f64(12.0)
  }

  /// How far ahead of the middle the lateral force of a pressure acts that
  /// varies around the strip but not along it, m. Eq. (3).
  pub fn pressure_arm(&self) -> T
  {
    let length_term = self.slant_squared() * self.length * self.length
      / (T::from_f64(12.0) * self.radius);
    self.radius_slope * (self.radius + length_term)
  }

  /// The load of such a pressure from its force in N.
  pub fn pressure_load(&self, force: &Vector3<T>) -> AerodynamicLoad<T>
  {
    let arm = self.pressure_arm();
    AerodynamicLoad {
      force: *force,
      moment: [T::zero(), -arm * force[2], arm * force[1]],
    }
  }
}

/// Strips between successive points of a profile, given from the engines to the
/// nose as stations and radii in m. Allocates; for the host.
pub fn strips_along_profile<T: RealField>(stations: &[T], radii: &[T])
  -> Result<Vec<AerodynamicStrip<T>>, AerodynamicsError>
{
  check_profile(stations, radii)?;
  (1..stations.len())
    .map(|i| AerodynamicStrip::between(
      stations[i - 1], radii[i - 1], stations[i], radii[i]))
    .collect()
}

pub(crate) fn check_profile<T: RealField>(stations: &[T], radii: &[T])
  -> Result<(), AerodynamicsError>
{
  if stations.len() < 2 || stations.len() != radii.len()
    || stations.windows(2).any(|pair| !(pair[1] > pair[0]))
  {
    return Err(AerodynamicsError::ProfileOutOfOrder);
  }
  Ok(())
}

/// Which way the outward normal of a flat end points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Facing
{
  /// Along +x, to the nose.
  Forward,
  /// Along -x, to the engines.
  Aft,
}

/// A flat end of the body, normal to the axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EndFace<T>
{
  /// Station of the plane, m.
  pub station: T,
  /// m.
  pub radius: T,
  pub facing: Facing,
}

impl<T: RealField> EndFace<T>
{
  /// From the station in m, the radius in m and the direction it faces.
  pub fn new(station: T, radius: T, facing: Facing)
    -> Result<Self, AerodynamicsError>
  {
    if !station.is_finite()
    {
      return Err(AerodynamicsError::PositionNotFinite);
    }
    if !(radius > T::zero() && radius.is_finite())
    {
      return Err(AerodynamicsError::RadiusOutOfRange);
    }
    Ok(Self { station, radius, facing })
  }

  /// m^2.
  pub fn area(&self) -> T
  {
    T::pi() * self.radius * self.radius
  }

  /// The x component of the outward normal, 1 or -1.
  pub fn outward(&self) -> T
  {
    match self.facing
    {
      Facing::Forward => T::one(),
      Facing::Aft => -T::one(),
    }
  }
}

/// How a point of the axis moves through the air, in body components.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalFlow<T>
{
  /// Velocity of the point relative to the air, m/s. The wind comes from
  /// where it points.
  pub velocity: Vector3<T>,
  /// Its derivative along the axis, d/dx, 1/s. Only y and z are used.
  pub velocity_gradient: Vector3<T>,
}

impl<T: RealField> LocalFlow<T>
{
  /// The same velocity everywhere, m/s.
  pub fn uniform(velocity: Vector3<T>) -> Self
  {
    Self { velocity, velocity_gradient: zero_vector() }
  }
}

/// The flow at `station` m of a rigid vehicle, eq. (1), from the velocity of the
/// origin of the body axes relative to the air in m/s and the angular velocity
/// in rad/s, both in body components.
pub fn rigid_body_flow<T: RealField>(
  velocity: &Vector3<T>,
  angular_velocity: &Vector3<T>,
  station: T,
) -> LocalFlow<T>
{
  let axis = [T::one(), T::zero(), T::zero()];
  let velocity_gradient = cross(angular_velocity, &axis);
  LocalFlow {
    velocity: add(velocity, &scale(&velocity_gradient, station)),
    velocity_gradient,
  }
}

/// A force and its moment about a stated point, in body components.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AerodynamicLoad<T>
{
  /// N.
  pub force: Vector3<T>,
  /// N m.
  pub moment: Vector3<T>,
}

impl<T: RealField> AerodynamicLoad<T>
{
  /// No load.
  pub fn zero() -> Self
  {
    Self { force: zero_vector(), moment: zero_vector() }
  }

  /// The sum of two loads about the same point.
  pub fn add(&self, other: &Self) -> Self
  {
    Self {
      force: add(&self.force, &other.force),
      moment: add(&self.moment, &other.moment),
    }
  }

  /// The same load about another point. `displacement` leads from that point to
  /// the present one, m.
  pub fn about(&self, displacement: &Vector3<T>) -> Self
  {
    Self {
      force: self.force,
      moment: add(&self.moment, &cross(displacement, &self.force)),
    }
  }

  /// A load about the point of the axis at `station` m, about the origin O.
  pub fn about_origin(&self, station: T) -> Self
  {
    self.about(&[station, T::zero(), T::zero()])
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  #[test]
  fn a_whole_cone_in_one_strip_has_the_centre_of_pressure_of_a_cone()
  {
    // two thirds of the length over cos^2 of the half-angle, from the apex
    for half_angle in [5.0_f64, 20.0, 45.0, 70.0]
    {
      let tangent = half_angle.to_radians().tan();
      let length = 3.0;
      let cone = AerodynamicStrip::between(1.0, length * tangent, 4.0, 0.0)
        .unwrap();
      let from_apex = 4.0 - (cone.station + cone.pressure_arm());
      let expected =
        2.0 / 3.0 * length / half_angle.to_radians().cos().powi(2);
      assert!((from_apex - expected).abs() < 1.0e-13 * expected);
    }
  }

  /// The arm of one strip against the sum of many thin rings, each with its
  /// force at the lever `x + r r'`.
  #[test]
  fn the_arm_does_not_depend_on_how_a_frustum_is_cut()
  {
    let whole = AerodynamicStrip::between(-1.0_f64, 2.0, 2.0, 0.5).unwrap();
    let count = 60;
    let (mut force, mut moment) = (0.0, 0.0);
    for i in 0..count
    {
      let at = |k: usize| -1.0 + 3.0 * k as f64 / count as f64;
      let radius = |x: f64| 2.0 - 0.5 * (x + 1.0);
      let part = AerodynamicStrip::between(
        at(i), radius(at(i)), at(i + 1), radius(at(i + 1))).unwrap();
      let load = part.pressure_load(&[0.0, 0.0, -part.radius * part.length])
        .about_origin(part.station);
      force += load.force[2];
      moment += load.moment[1];
    }
    let load = whole.pressure_load(&[0.0, 0.0, -whole.radius * whole.length])
      .about_origin(whole.station);
    assert!((force - load.force[2]).abs() < 1.0e-13);
    assert!((moment - load.moment[1]).abs() < 1.0e-13 * moment.abs());
  }

  #[test]
  fn moments_follow_the_right_hand_rule()
  {
    // a force along +y at +x turns the nose toward +y: about +z
    let load = AerodynamicLoad { force: [0.0, 2.0, 0.0], moment: [0.0; 3] }
      .about_origin(3.0_f64);
    assert_eq!(load.moment, [0.0, 0.0, 6.0]);
    let load = AerodynamicLoad { force: [0.0, 0.0, 2.0], moment: [0.0; 3] }
      .about_origin(3.0_f64);
    assert_eq!(load.moment, [0.0, -6.0, 0.0]);
  }

  #[test]
  fn rotation_moves_the_nose()
  {
    // about +y the nose goes to -z, about +z to +y
    let flow = rigid_body_flow(&[100.0_f64, 1.0, 2.0], &[0.3, 0.1, 0.2], 10.0);
    assert_eq!(flow.velocity, [100.0, 3.0, 1.0]);
    assert_eq!(flow.velocity_gradient, [0.0, 0.2, -0.1]);
  }

  #[test]
  fn impossible_shapes_are_refused()
  {
    use AerodynamicsError::*;
    let new = AerodynamicStrip::<f64>::new;
    assert_eq!(new(0.0, 0.0, 1.0, 0.0), Err(NonPositiveLength));
    assert_eq!(new(0.0, f64::NAN, 1.0, 0.0), Err(NonPositiveLength));
    assert_eq!(new(0.0, 1.0, 0.0, 0.0), Err(RadiusOutOfRange));
    assert_eq!(new(0.0, 1.0, 1.0, 2.1), Err(RadiusOutOfRange));
    assert_eq!(new(0.0, 1.0, 1.0, f64::NAN), Err(RadiusOutOfRange));
    assert_eq!(new(f64::INFINITY, 1.0, 1.0, 0.0), Err(PositionNotFinite));
    assert!(new(0.0, 1.0, 1.0, -2.0).is_ok(), "a pointed end");
    let between = AerodynamicStrip::<f64>::between;
    assert_eq!(between(1.0, 1.0, 1.0, 1.0), Err(NonPositiveLength));
    assert_eq!(between(0.0, 0.0, 1.0, 0.0), Err(RadiusOutOfRange));
    assert_eq!(between(0.0, -1.0, 1.0, 3.0), Err(RadiusOutOfRange));
    assert_eq!(between(f64::NAN, 1.0, 1.0, 1.0), Err(PositionNotFinite));
    // a pointed end survives rounding in either precision
    for i in 1..200
    {
      let radius = 0.37 * i as f64;
      assert!(between(0.1, radius, 0.1 + 0.7 * radius, 0.0).is_ok());
      assert!(AerodynamicStrip::<f32>::between(
        0.1, radius as f32, 0.1 + 0.7 * radius as f32, 0.0).is_ok());
    }
    assert_eq!(
      strips_along_profile(&[0.0, 1.0, 1.0], &[1.0, 1.0, 0.0]),
      Err(ProfileOutOfOrder));
    assert_eq!(strips_along_profile(&[0.0], &[1.0]), Err(ProfileOutOfOrder));
    assert_eq!(
      strips_along_profile(&[0.0, 1.0], &[1.0]), Err(ProfileOutOfOrder));
    assert_eq!(
      EndFace::new(0.0, -1.0, Facing::Aft), Err(RadiusOutOfRange));
    assert_eq!(
      EndFace::new(f64::NAN, 1.0, Facing::Aft), Err(PositionNotFinite));
  }
}
