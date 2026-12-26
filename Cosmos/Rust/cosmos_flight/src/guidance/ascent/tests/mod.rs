//! Tests of section 13 of the derivation note.
//!
//! Masses, thrusts and staging states are round numbers chosen for the tests,
//! near public readings of Starship flights. They are not data of the vehicle.

mod atmospheric_ascent;
mod eigenaxis_slew;
mod extremes;
mod launch_azimuth;
mod orbit_insertion;
mod pad_to_orbit;
mod point_mass;
mod steering;
mod throttle_limits;
mod thrust_profile;

use cosmos_atmosphere::planet::{
  position_from_geodetic, GeodeticPosition, Planet,
};
use cosmos_numerical::linear_algebra::fixed_size::{
  matrix_vector_product, norm, subtract, Matrix3, Vector3,
};

pub const DEGREE: f64 = std::f64::consts::PI / 180.0;

pub fn assert_near(found: f64, expected: f64, tolerance: f64, what: &str)
{
  assert!((found - expected).abs() <= tolerance,
    "{what}: {found} is not {expected} within {tolerance}");
}

pub fn assert_vector(
  found: &Vector3<f64>,
  expected: &Vector3<f64>,
  tolerance: f64,
  what: &str)
{
  assert!(norm(&subtract(found, expected)) <= tolerance,
    "{what}: {found:?} is not {expected:?} within {tolerance}");
}

/// rad, between two directions of any length, accurate at every angle.
pub fn angle_between(a: &Vector3<f64>, b: &Vector3<f64>) -> f64
{
  use cosmos_numerical::linear_algebra::fixed_size::{cross, dot};
  norm(&cross(a, b)).atan2(dot(a, b))
}

/// A site at a geodetic latitude and longitude in degrees.
pub fn site(planet: &Planet<f64>, latitude: f64, longitude: f64)
  -> Vector3<f64>
{
  position_from_geodetic(planet, &GeodeticPosition
  {
    latitude: latitude * DEGREE,
    longitude: longitude * DEGREE,
    altitude: 0.0,
  })
}

/// The rotation about a unit axis, for turning a whole problem.
pub fn rotation_about(axis: &Vector3<f64>, angle: f64) -> Matrix3<f64>
{
  use cosmos_numerical::linear_algebra::fixed_size::{
    quaternion_from_axis_angle, rotation_matrix,
  };
  rotation_matrix(&quaternion_from_axis_angle(axis, angle))
}

pub fn turned(rotation: &Matrix3<f64>, vector: &Vector3<f64>) -> Vector3<f64>
{
  matrix_vector_product(rotation, vector)
}
