//! A rotating oblate planet: gravity, geodesy and the velocity of its surface
//! frame.
//!
//! Derivation: `documents/derivations/PlanetaryAtmospheres.md`, section 2.
//! Gravity is the gradient of one potential, `gravitational_potential`. The
//! geodetic inverse is the nearest point of the ellipsoid, the root of a
//! decreasing convex function, so no latitude is singular.
//! C++ twin: `Atmosphere/Planet.h`.

// `!(x > 0)` also refuses a value that is not a number.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  norm_squared, Matrix3, Vector3};

/// GM of the Earth with its atmosphere, m^3/s^2. EGM96, file header at ICGEM;
/// the value `cosmos_astrodynamics` uses.
pub const EARTH_GRAVITATIONAL_PARAMETER: f64 = 3.986004415e14;
/// Semi-major axis of the WGS 84 ellipsoid, m.
pub const EARTH_EQUATORIAL_RADIUS: f64 = 6_378_137.0;
/// a / (a - b) of the WGS 84 ellipsoid.
pub const EARTH_INVERSE_FLATTENING: f64 = 298.257223563;
/// Radius to which the EGM96 coefficients refer, m.
pub const EARTH_EGM96_REFERENCE_RADIUS: f64 = 6_378_136.3;
/// Fully normalized C20 of EGM96, tide free.
pub const EARTH_EGM96_NORMALIZED_C20: f64 = -4.84165371736e-4;
/// 2 pi 1.00273781191135448 / 86400 s, the rate of the Earth rotation angle,
/// rad/s. The same number as `cosmos_astrodynamics::EARTH_ROTATION_RATE_IERS`.
pub const EARTH_ROTATION_RATE: f64 = 7.292115146706979e-5;
/// Standard gravity, m/s^2. U.S. Standard Atmosphere 1976, p. 3.
pub const EARTH_STANDARD_GRAVITY: f64 = 9.80665;

/// GM of Mars, m^3/s^2. Goddard Mars Model 3, header of `gmm3_120_sha.tab`,
/// printed there as 4.2828372854187757e4 km^3/s^2.
#[allow(clippy::excessive_precision)]
pub const MARS_GRAVITATIONAL_PARAMETER: f64 = 4.2828372854187757e13;
/// Radius to which the GMM-3 coefficients refer, m.
pub const MARS_GMM3_REFERENCE_RADIUS: f64 = 3_396_000.0;
/// Fully normalized C20 of GMM-3, with the digits of its file.
#[allow(clippy::excessive_precision)]
pub const MARS_GMM3_NORMALIZED_C20: f64 = -8.7502113235452894e-4;
/// Equatorial radius of Mars, m. IAU working group report for 2015.
pub const MARS_EQUATORIAL_RADIUS: f64 = 3_396_190.0;
/// Polar radius of Mars, m. IAU working group report for 2015.
pub const MARS_POLAR_RADIUS: f64 = 3_376_200.0;
/// Rotation of Mars, degrees per day of 86400 s. IAU report for 2015.
pub const MARS_ROTATION_DEGREES_PER_DAY: f64 = 350.891982443297;
/// Volumetric mean radius of Mars, m. NASA Mars fact sheet.
pub const MARS_MEAN_RADIUS: f64 = 3_389_500.0;
/// Standard gravity of Mars, m/s^2: gravity with rotation at latitude 45
/// degrees on the level surface of the field above. Mars has no conventional
/// value; this one is made as the U.S. Standard Atmosphere made the Earth's.
/// Derivation, section 2.6.
pub const MARS_STANDARD_GRAVITY: f64 = 3.7187;
/// The radius r0 = -2 g / (dg/dz) at the same place, m, the partner of
/// `MARS_STANDARD_GRAVITY` in a geopotential altitude. Not a geometric radius.
pub const MARS_EFFECTIVE_RADIUS: f64 = 3_380_500.0;

const SECONDS_PER_DAY: f64 = 86_400.0;

/// Bound on the Newton steps of `geodetic_position`. Seven suffice for the
/// Earth and Mars away from the centre. In double precision no point needs more
/// than 45 and a few, so the bound is not reached.
pub const MAXIMUM_GEODETIC_STEPS: usize = 64;

/// Newton steps of `Planet::level_flattening`, which converges quadratically
/// from an error of the order of the flattening squared.
const LEVEL_SURFACE_STEPS: usize = 8;

/// A planetary constant outside its domain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PlanetError
{
  NonPositiveGravitationalParameter,
  NonPositiveEquatorialRadius,
  /// The flattening must lie in [0, 1): a sphere or an oblate spheroid.
  FlatteningOutOfRange,
  NonPositiveStandardGravity,
  NonFiniteParameter,
}

/// A planet that is a rotating oblate spheroid with a J2 gravity field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Planet<T: RealField>
{
  /// GM, m^3/s^2.
  pub gravitational_parameter: T,
  /// Semi-major axis a of the reference ellipsoid, m. The zonal harmonic is
  /// referred to the same radius.
  pub equatorial_radius: T,
  /// (a - b) / a, dimensionless.
  pub flattening: T,
  /// J2, dimensionless, unnormalized, positive when oblate.
  pub second_zonal_harmonic: T,
  /// Rotation relative to the inertial frame about +Z, rad/s.
  pub rotation_rate: T,
  /// The g0 that defines geopotential altitude, m/s^2.
  pub standard_gravity: T,
}

/// Geodetic coordinates: the foot of the point on the ellipsoid and its
/// distance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeodeticPosition<T: RealField>
{
  /// Angle of the ellipsoid's normal above the equatorial plane, rad.
  pub latitude: T,
  /// Angle about +Z from the x axis of the frame of the given components, rad,
  /// in [-pi, pi]; 0 on the axis.
  pub longitude: T,
  /// Distance to the ellipsoid, m, negative inside it.
  pub altitude: T,
}

/// J2 referred to `equatorial_radius`, from a fully normalized C20 referred to
/// `reference_radius`: -sqrt(5) C20 (R / a)^2, since only J2 a^2 is physical.
fn zonal_harmonic_at_radius(
  normalized_c20: f64,
  reference_radius: f64,
  equatorial_radius: f64) -> f64
{
  let ratio = reference_radius / equatorial_radius;
  -5.0_f64.sqrt() * normalized_c20 * ratio * ratio
}

impl<T: RealField> Planet<T>
{
  /// Checks the constants. The zonal harmonic and the rotation rate may have
  /// either sign.
  pub fn new(
    gravitational_parameter: T,
    equatorial_radius: T,
    flattening: T,
    second_zonal_harmonic: T,
    rotation_rate: T,
    standard_gravity: T) -> Result<Self, PlanetError>
  {
    if !(gravitational_parameter > T::zero())
    {
      return Err(PlanetError::NonPositiveGravitationalParameter);
    }
    if !(equatorial_radius > T::zero())
    {
      return Err(PlanetError::NonPositiveEquatorialRadius);
    }
    if !(flattening >= T::zero() && flattening < T::one())
    {
      return Err(PlanetError::FlatteningOutOfRange);
    }
    if !(standard_gravity > T::zero())
    {
      return Err(PlanetError::NonPositiveStandardGravity);
    }
    if !(gravitational_parameter.is_finite()
      && equatorial_radius.is_finite()
      && second_zonal_harmonic.is_finite()
      && rotation_rate.is_finite()
      && standard_gravity.is_finite())
    {
      return Err(PlanetError::NonFiniteParameter);
    }
    Ok(Self {
      gravitational_parameter,
      equatorial_radius,
      flattening,
      second_zonal_harmonic,
      rotation_rate,
      standard_gravity,
    })
  }

  /// The Earth: WGS 84 ellipsoid, EGM96 GM and J2, IERS rotation.
  pub fn earth() -> Self
  {
    let second_zonal_harmonic = zonal_harmonic_at_radius(
      EARTH_EGM96_NORMALIZED_C20,
      EARTH_EGM96_REFERENCE_RADIUS,
      EARTH_EQUATORIAL_RADIUS);
    Self {
      gravitational_parameter: T::from_f64(EARTH_GRAVITATIONAL_PARAMETER),
      equatorial_radius: T::from_f64(EARTH_EQUATORIAL_RADIUS),
      flattening: T::from_f64(1.0 / EARTH_INVERSE_FLATTENING),
      second_zonal_harmonic: T::from_f64(second_zonal_harmonic),
      rotation_rate: T::from_f64(EARTH_ROTATION_RATE),
      standard_gravity: T::from_f64(EARTH_STANDARD_GRAVITY),
    }
  }

  /// Mars: IAU 2015 spheroid and rotation, GMM-3 GM and J2.
  ///
  /// The IAU spheroid follows the topography. The level surface on which an
  /// atmosphere rests is 1.1 km above it at 45 degrees and 2.2 km above it at
  /// the poles. Use `Planet::mars().with_level_flattening()` when altitude
  /// feeds an atmosphere.
  ///
  /// The effective radius that belongs to its standard gravity is
  /// `MARS_EFFECTIVE_RADIUS`.
  pub fn mars() -> Self
  {
    let flattening =
      (MARS_EQUATORIAL_RADIUS - MARS_POLAR_RADIUS) / MARS_EQUATORIAL_RADIUS;
    let second_zonal_harmonic = zonal_harmonic_at_radius(
      MARS_GMM3_NORMALIZED_C20,
      MARS_GMM3_REFERENCE_RADIUS,
      MARS_EQUATORIAL_RADIUS);
    let rotation_rate = MARS_ROTATION_DEGREES_PER_DAY
      * core::f64::consts::PI
      / (180.0 * SECONDS_PER_DAY);
    Self {
      gravitational_parameter: T::from_f64(MARS_GRAVITATIONAL_PARAMETER),
      equatorial_radius: T::from_f64(MARS_EQUATORIAL_RADIUS),
      flattening: T::from_f64(flattening),
      second_zonal_harmonic: T::from_f64(second_zonal_harmonic),
      rotation_rate: T::from_f64(rotation_rate),
      standard_gravity: T::from_f64(MARS_STANDARD_GRAVITY),
    }
  }

  /// Semi-minor axis b = a (1 - f), m.
  pub fn polar_radius(&self) -> T
  {
    self.equatorial_radius * (T::one() - self.flattening)
  }

  /// e^2 = f (2 - f), dimensionless.
  pub fn first_eccentricity_squared(&self) -> T
  {
    self.flattening * (T::from_f64(2.0) - self.flattening)
  }

  /// Flattening of the level surface of gravity plus rotation that passes
  /// through the equator, dimensionless. The root of
  /// u - J2 u^3 = 1 + (J2 + m) / 2 with u = a / c and m = Omega^2 a^3 / GM.
  pub fn level_flattening(&self) -> T
  {
    let one = T::one();
    let half = T::from_f64(0.5);
    let three = T::from_f64(3.0);
    let a = self.equatorial_radius;
    let j2 = self.second_zonal_harmonic;
    let rotation = self.rotation_rate * self.rotation_rate * a * a * a
      / self.gravitational_parameter;
    let level = one + half * (j2 + rotation);
    let mut u = one + half * (three * j2 + rotation);
    for _ in 0..LEVEL_SURFACE_STEPS
    {
      u = u - (u - j2 * u * u * u - level) / (one - three * j2 * u * u);
    }
    one - one / u
  }

  /// The same planet with the level surface as its reference ellipsoid.
  pub fn with_level_flattening(&self) -> Self
  {
    Self { flattening: self.level_flattening(), ..*self }
  }
}

/// U = (GM / r) [1 - J2 (a / r)^2 (3 z^2 / r^2 - 1) / 2], J/kg, for a position
/// in m from the centre with Z along the spin axis. Wie Eq. (3.122) through J2.
pub fn gravitational_potential<T: RealField>(
  planet: &Planet<T>,
  position: &Vector3<T>) -> T
{
  let one = T::one();
  let half = T::from_f64(0.5);
  let three = T::from_f64(3.0);
  let r_squared = norm_squared(position);
  let a = planet.equatorial_radius;
  let sine_squared = position[2] * position[2] / r_squared;
  let oblateness = half * planet.second_zonal_harmonic * (a * a / r_squared)
    * (three * sine_squared - one);
  planet.gravitational_parameter / r_squared.square_root() * (one - oblateness)
}

/// The gradient of `gravitational_potential`, m/s^2: central plus J2. Not a
/// number at the centre, where the exterior field has no value.
pub fn gravitational_acceleration<T: RealField>(
  planet: &Planet<T>,
  position: &Vector3<T>) -> Vector3<T>
{
  let one = T::one();
  let three = T::from_f64(3.0);
  let five = T::from_f64(5.0);
  let r_squared = norm_squared(position);
  let a = planet.equatorial_radius;
  let central =
    -planet.gravitational_parameter / (r_squared * r_squared.square_root());
  let oblateness = T::from_f64(1.5) * planet.second_zonal_harmonic
    * (a * a / r_squared);
  let sine_squared = position[2] * position[2] / r_squared;
  let equatorial =
    central * (one + oblateness * (one - five * sine_squared));
  let axial = central * (one + oblateness * (three - five * sine_squared));
  [equatorial * position[0], equatorial * position[1], axial * position[2]]
}

/// Latitude, longitude and altitude of a position in m from the centre, for
/// any position, the poles and the interior included.
///
/// Solves (P / (s + e^2))^2 + (B Z / s)^2 = 1 for s by Newton's method from the
/// left, with P, Z the cylindrical coordinates over a and B = 1 - f. The steps
/// only increase s, so the first one that does not ends the loop.
pub fn geodetic_position<T: RealField>(
  planet: &Planet<T>,
  position: &Vector3<T>) -> GeodeticPosition<T>
{
  let zero = T::zero();
  let one = T::one();
  let two = T::from_f64(2.0);
  let a = planet.equatorial_radius;
  let axis_ratio = one - planet.flattening;
  let e_squared = planet.first_eccentricity_squared();
  let equatorial = (position[0] * position[0] + position[1] * position[1])
    .square_root() / a;
  let axial = position[2] / a;
  let scaled_axial = axis_ratio * axial;

  let reduced_radius =
    (equatorial * equatorial + scaled_axial * scaled_axial).square_root();
  let mut s =
    (reduced_radius - e_squared).maximum(scaled_axial.absolute_value());
  let normal_equatorial;
  let normal_axial;
  if s <= zero
  {
    // On the equatorial plane within a e^2 of the axis two points are equally
    // near. Take the northern one.
    s = zero;
    normal_equatorial = if e_squared > zero
    {
      equatorial / e_squared
    }
    else
    {
      equatorial
    };
    normal_axial = (one - normal_equatorial * normal_equatorial)
      .maximum(zero).square_root() / axis_ratio;
  }
  else
  {
    // A position that is not a number comes here too and stays so.
    for _ in 0..MAXIMUM_GEODETIC_STEPS
    {
      let cosine = equatorial / (s + e_squared);
      let sine = scaled_axial / s;
      let slope =
        two * (cosine * cosine / (s + e_squared) + sine * sine / s);
      let next = s + (cosine * cosine + sine * sine - one) / slope;
      if !(next > s)
      {
        break;
      }
      s = next;
    }
    normal_equatorial = equatorial / (s + e_squared);
    normal_axial = axial / s;
  }

  let normal_length = (normal_equatorial * normal_equatorial
    + normal_axial * normal_axial).square_root();
  // The axis has no longitude. Zeros carry a sign, and atan2(0, -0) is pi.
  let longitude = if equatorial == zero
  {
    zero
  }
  else
  {
    position[1].arctangent_2(position[0])
  };
  GeodeticPosition {
    latitude: normal_axial.arctangent_2(normal_equatorial),
    longitude,
    altitude: a * (s - axis_ratio * axis_ratio) * normal_length,
  }
}

/// The position, m from the centre, of a point given by latitude and longitude
/// in rad and altitude in m.
pub fn position_from_geodetic<T: RealField>(
  planet: &Planet<T>,
  geodetic: &GeodeticPosition<T>) -> Vector3<T>
{
  let one = T::one();
  let e_squared = planet.first_eccentricity_squared();
  let sine = geodetic.latitude.sine();
  let cosine = geodetic.latitude.cosine();
  // Radius of curvature of the ellipsoid in the prime vertical.
  let normal_radius = planet.equatorial_radius
    / (one - e_squared * sine * sine).square_root();
  let equatorial = (normal_radius + geodetic.altitude) * cosine;
  [
    equatorial * geodetic.longitude.cosine(),
    equatorial * geodetic.longitude.sine(),
    (normal_radius * (one - e_squared) + geodetic.altitude) * sine,
  ]
}

/// Rows are the unit vectors east, north and up, so that the matrix takes
/// components in the frame of the position to local components.
pub fn east_north_up<T: RealField>(
  geodetic: &GeodeticPosition<T>) -> Matrix3<T>
{
  let sine = geodetic.latitude.sine();
  let cosine = geodetic.latitude.cosine();
  let longitude_sine = geodetic.longitude.sine();
  let longitude_cosine = geodetic.longitude.cosine();
  [
    [-longitude_sine, longitude_cosine, T::zero()],
    [-sine * longitude_cosine, -sine * longitude_sine, cosine],
    [cosine * longitude_cosine, cosine * longitude_sine, sine],
  ]
}

/// Omega x r, m/s: the inertial velocity of ground, or of still air, at a
/// position in m. Zipfel Eqs. (8.3), (10.45).
pub fn surface_frame_velocity<T: RealField>(
  planet: &Planet<T>,
  position: &Vector3<T>) -> Vector3<T>
{
  [
    -planet.rotation_rate * position[1],
    planet.rotation_rate * position[0],
    T::zero(),
  ]
}

#[cfg(test)]
mod tests
{
  use super::*;
  use cosmos_numerical::linear_algebra::fixed_size::{
    add, cross, dot, matrix_product, norm, scale, subtract, transpose};
  use core::f64::consts::{FRAC_PI_2, PI};

  /// WGS 84 normal gravity at the equator and at the pole, m/s^2: USGS
  /// Open-File Report 2006-1204, `Gravity/computations.pdf`.
  const WGS84_EQUATORIAL_GRAVITY: f64 = 9.7803253359;
  const WGS84_POLAR_GRAVITY: f64 = 9.8321849378;

  /// The Mars Geodetic Reference System, a level ellipsoid fitted to the
  /// areoid: a, b, GM, rotation rate, J2 and normal gravity at the equator and
  /// the pole, as tabulated with the gravity model MGM2011.
  const MGRS_EQUATORIAL_RADIUS: f64 = 3_395_428.0;
  const MGRS_POLAR_RADIUS: f64 = 3_377_678.0;
  const MGRS_GRAVITATIONAL_PARAMETER: f64 = 4.2828372e13;
  const MGRS_ROTATION_RATE: f64 = 7.0882181e-5;
  const MGRS_SECOND_ZONAL_HARMONIC: f64 = 1.955484200411e-3;
  const MGRS_EQUATORIAL_GRAVITY: f64 = 3.708754657884;
  const MGRS_POLAR_GRAVITY: f64 = 3.731907392737;

  fn mars_geodetic_reference_system() -> Planet<f64>
  {
    Planet::new(
      MGRS_GRAVITATIONAL_PARAMETER,
      MGRS_EQUATORIAL_RADIUS,
      (MGRS_EQUATORIAL_RADIUS - MGRS_POLAR_RADIUS) / MGRS_EQUATORIAL_RADIUS,
      MGRS_SECOND_ZONAL_HARMONIC,
      MGRS_ROTATION_RATE,
      3.71).unwrap()
  }

  fn sphere() -> Planet<f64>
  {
    Planet { flattening: 0.0, second_zonal_harmonic: 0.0, ..Planet::earth() }
  }

  fn half_flat() -> Planet<f64>
  {
    Planet { flattening: 0.5, ..Planet::earth() }
  }

  fn at(planet: &Planet<f64>, latitude: f64, longitude: f64, altitude: f64)
    -> Vector3<f64>
  {
    position_from_geodetic(
      planet, &GeodeticPosition { latitude, longitude, altitude })
  }

  fn degrees(value: f64) -> f64 { value * PI / 180.0 }

  /// Gravity plus the centrifugal acceleration of the turning frame.
  fn apparent_gravity(planet: &Planet<f64>, position: &Vector3<f64>)
    -> Vector3<f64>
  {
    let rate = planet.rotation_rate;
    add(
      &gravitational_acceleration(planet, position),
      &[rate * rate * position[0], rate * rate * position[1], 0.0])
  }

  fn difference_gradient(planet: &Planet<f64>, r: &Vector3<f64>, step: f64)
    -> Vector3<f64>
  {
    core::array::from_fn(|i| {
      let mut ahead = *r;
      let mut behind = *r;
      ahead[i] += step;
      behind[i] -= step;
      (gravitational_potential(planet, &ahead)
        - gravitational_potential(planet, &behind)) / (2.0 * step)
    })
  }

  fn test_positions(planet: &Planet<f64>) -> Vec<Vector3<f64>>
  {
    let mut positions = Vec::new();
    for latitude in [-90.0, -61.0, -20.0, 0.0, 5.0, 45.0, 83.0, 90.0]
    {
      for altitude in [0.0, 4.0e5, 1.0e7]
      {
        positions.push(at(planet, degrees(latitude), 0.7, altitude));
      }
    }
    positions
  }

  #[test]
  fn gravity_is_the_gradient_of_the_potential()
  {
    for planet in [Planet::earth(), Planet::mars()]
    {
      for r in test_positions(&planet)
      {
        let gravity = gravitational_acceleration(&planet, &r);
        let size = norm(&gravity);
        let error = |step: f64| {
          norm(&subtract(&difference_gradient(&planet, &r, step), &gravity))
            / size
        };
        let (coarse, fine) = (error(8.0e4), error(4.0e4));
        assert!(fine < 5.0e-4, "relative error {fine:e} at {r:?}");
        // Second order: halving the step divides the error by four.
        assert!(
          (coarse / fine - 4.0).abs() < 0.05,
          "ratio {} at {r:?}", coarse / fine);
      }
    }
  }

  #[test]
  fn gravity_field_is_harmonic_and_irrotational()
  {
    let planet = Planet::<f64>::earth();
    let step = 200.0;
    for r in test_positions(&planet)
    {
      // jacobian[i][j] = d g_j / d x_i
      let jacobian: [Vector3<f64>; 3] = core::array::from_fn(|i| {
        let mut ahead = r;
        let mut behind = r;
        ahead[i] += step;
        behind[i] -= step;
        scale(
          &subtract(
            &gravitational_acceleration(&planet, &ahead),
            &gravitational_acceleration(&planet, &behind)),
          0.5 / step)
      });
      let size = norm(&gravitational_acceleration(&planet, &r)) / norm(&r);
      let divergence = jacobian[0][0] + jacobian[1][1] + jacobian[2][2];
      assert!((divergence / size).abs() < 1.0e-7, "{:e}", divergence / size);
      for (i, j) in [(0, 1), (1, 2), (2, 0)]
      {
        let curl = jacobian[i][j] - jacobian[j][i];
        assert!((curl / size).abs() < 1.0e-7, "{:e}", curl / size);
      }
    }
  }

  /// The bulge pulls toward the equator. Zipfel's Eq. (10.41) prints the
  /// opposite sign for the north component.
  #[test]
  fn oblateness_pulls_toward_the_equator()
  {
    let planet = Planet::<f64>::earth();
    let central = Planet { second_zonal_harmonic: 0.0, ..planet };
    for latitude in [-60.0, -30.0, 30.0, 60.0_f64]
    {
      let angle = degrees(latitude);
      let r = scale(&[angle.cos(), 0.0, angle.sin()], 7.0e6);
      let north = [-angle.sin(), 0.0, angle.cos()];
      let pull = dot(
        &subtract(
          &gravitational_acceleration(&planet, &r),
          &gravitational_acceleration(&central, &r)),
        &north);
      let a = planet.equatorial_radius;
      let expected = -3.0 * planet.gravitational_parameter
        * planet.second_zonal_harmonic * a * a / 7.0e6_f64.powi(4)
        * angle.sin() * angle.cos();
      assert!((pull / expected - 1.0).abs() < 1.0e-12);
      assert!(pull * latitude < 0.0);
    }
  }

  #[test]
  fn gravity_with_rotation_matches_published_normal_gravity()
  {
    let cases = [
      (Planet::earth(), WGS84_EQUATORIAL_GRAVITY, WGS84_POLAR_GRAVITY),
      (mars_geodetic_reference_system(),
        MGRS_EQUATORIAL_GRAVITY, MGRS_POLAR_GRAVITY),
    ];
    for (planet, equatorial, polar) in cases
    {
      let on_equator =
        norm(&apparent_gravity(&planet, &at(&planet, 0.0, 0.3, 0.0)));
      let on_pole =
        norm(&apparent_gravity(&planet, &at(&planet, FRAC_PI_2, 0.0, 0.0)));
      // The published fields hold every even harmonic; J2 alone leaves J4,
      // which is of the order of the flattening squared.
      let bound = 5.0 * planet.flattening * planet.flattening;
      assert!((on_equator / equatorial - 1.0).abs() < bound);
      assert!((on_pole / polar - 1.0).abs() < bound);
      assert!(bound < 1.4e-4);
    }
  }

  /// Gravity with rotation along the normal, and -2 g / (dg/dz), at a latitude
  /// on the reference ellipsoid of a planet.
  fn standard_gravity_and_effective_radius(
    planet: &Planet<f64>, latitude: f64) -> (f64, f64)
  {
    let up = east_north_up(
      &GeodeticPosition { latitude, longitude: 0.0, altitude: 0.0 })[2];
    let gravity = |altitude: f64| {
      -dot(&apparent_gravity(planet, &at(planet, latitude, 0.0, altitude)),
        &up)
    };
    let gradient = (gravity(100.0) - gravity(-100.0)) / 200.0;
    (gravity(0.0), -2.0 * gravity(0.0) / gradient)
  }

  /// The standard atmosphere takes g0 and its effective radius at 45.5425
  /// degrees north. This planet has them there.
  #[test]
  fn standard_gravity_and_effective_radius_belong_to_45_5_degrees()
  {
    let planet = Planet::<f64>::earth();
    let (gravity, effective_radius) =
      standard_gravity_and_effective_radius(&planet, degrees(45.5425));
    assert!((gravity / planet.standard_gravity - 1.0).abs() < 1.0e-5);
    assert!((effective_radius / 6_356_766.0 - 1.0).abs() < 1.0e-4);
  }

  /// Those of Mars are made in the same way at 45 degrees. Leaving the rotation
  /// out, as GM / R^2 does, makes the first 0.25 % too great and the air 1 %
  /// too thin at 40 km.
  #[test]
  fn standard_gravity_of_mars_contains_the_rotation()
  {
    let level = Planet::<f64>::mars().with_level_flattening();
    let (gravity, effective_radius) =
      standard_gravity_and_effective_radius(&level, degrees(45.0));
    // The constants are rounded to five digits.
    assert!((gravity / level.standard_gravity - 1.0).abs() < 2.0e-6);
    assert!((effective_radius - MARS_EFFECTIVE_RADIUS).abs() < 10.0);

    let still = Planet { rotation_rate: 0.0, ..level };
    let (attraction, _) =
      standard_gravity_and_effective_radius(&still, degrees(45.0));
    assert!((attraction / level.standard_gravity - 1.0023).abs() < 1.0e-4);

    // Gravity of the Mars Geodetic Reference System at 45 degrees by
    // Somigliana's formula, taken to the greater height of this surface with
    // the gradient -2 g / r0.
    let reference = mars_geodetic_reference_system();
    let (a, b) = (reference.equatorial_radius, reference.polar_radius());
    let normal_gravity = (a * MGRS_EQUATORIAL_GRAVITY
      + b * MGRS_POLAR_GRAVITY) / (2.0 * (a * a + b * b)).sqrt();
    let height = 0.5 * (level.equatorial_radius - a + level.polar_radius() - b);
    let expected =
      normal_gravity * (1.0 - 2.0 * height / MARS_EFFECTIVE_RADIUS);
    assert!((expected / level.standard_gravity - 1.0).abs() < 2.0e-5);
  }

  #[test]
  fn geodetic_coordinates_round_trip()
  {
    let planets =
      [Planet::earth(), Planet::mars(), sphere(), half_flat()];
    for planet in planets
    {
      for i in -90_i32..=90
      {
        for longitude in [-3.1, -1.0, 0.0, 2.4]
        {
          for altitude in
            [-1.0e4, -1.0, 0.0, 1.0e-3, 5.0e3, 1.2e5, 4.0e5, 1.0e7, 1.0e9]
          {
            let latitude = degrees(i as f64);
            let r = at(&planet, latitude, longitude, altitude);
            let back = geodetic_position(&planet, &r);
            let tolerance = 8.0 * f64::EPSILON * norm(&r);
            assert!(
              (back.altitude - altitude).abs() <= tolerance,
              "altitude {altitude} at {i} degrees: error {:e}",
              back.altitude - altitude);
            assert!(
              (back.latitude - latitude).abs() < 4.0e-15 / 0.25,
              "latitude {i}: error {:e}", back.latitude - latitude);
            if i.abs() < 90
            {
              assert!((back.longitude - longitude).abs() < 1.0e-15);
            }
          }
        }
      }
    }
  }

  #[test]
  fn poles_and_equator_are_exact()
  {
    let planet = Planet::<f64>::earth();
    for sign in [-1.0, 1.0]
    {
      let r = [0.0, 0.0, sign * (planet.polar_radius() + 250.0)];
      let pole = geodetic_position(&planet, &r);
      assert_eq!(pole.latitude, sign * FRAC_PI_2);
      assert!((pole.altitude - 250.0).abs() < 2.0e-9);
      // Whatever the signs of the zeros.
      for (x, y) in [(0.0, 0.0), (-0.0, 0.0), (0.0, -0.0), (-0.0, -0.0)]
      {
        assert_eq!(geodetic_position(&planet, &[x, y, r[2]]).longitude, 0.0);
      }
    }
    let r = [0.0, -(planet.equatorial_radius - 40.0), 0.0];
    let equator = geodetic_position(&planet, &r);
    assert_eq!(equator.latitude, 0.0);
    assert_eq!(equator.longitude, -FRAC_PI_2);
    assert!((equator.altitude + 40.0).abs() < 2.0e-9);
  }

  /// Brute force: no point of the ellipse is nearer than |altitude|.
  #[test]
  fn altitude_is_the_least_distance_to_the_ellipsoid()
  {
    const SAMPLES: usize = 200_000;
    for planet in [Planet::earth(), half_flat()]
    {
      let (a, b) = (planet.equatorial_radius, planet.polar_radius());
      for (x, z) in [
        (0.9, 0.7), (1.4, -0.1), (0.2, 0.93), (0.3, 0.2), (0.1, 0.0),
        (0.004, 0.0), (0.02, 1.0e-3), (0.0, 0.1), (0.7, 1.0e-9)]
      {
        let point = [x * a, 0.0, z * a];
        let altitude = geodetic_position(&planet, &point).altitude;
        let mut least = f64::INFINITY;
        for i in 0..=SAMPLES
        {
          let angle = -FRAC_PI_2 + PI * i as f64 / SAMPLES as f64;
          let distance =
            (point[0] - a * angle.cos()).hypot(point[2] - b * angle.sin());
          least = least.min(distance);
        }
        // The nearest sample is at most half a spacing from the foot, which
        // changes the distance to second order.
        let spacing = PI * a / SAMPLES as f64;
        assert!(
          (altitude.abs() - least).abs() < spacing,
          "altitude {altitude} against {least} at ({x}, {z})");
        assert!(altitude.abs() <= least + 1.0e-6);
        let inside = x * x + (z * a / b) * (z * a / b) < 1.0;
        assert_eq!(altitude < 0.0, inside);
      }
    }
  }

  #[test]
  fn interior_points_have_finite_coordinates()
  {
    for planet in [Planet::earth(), Planet::mars(), sphere(), half_flat()]
    {
      let centre = geodetic_position(&planet, &[0.0, 0.0, 0.0]);
      assert_eq!(centre.latitude, FRAC_PI_2);
      assert!((centre.altitude + planet.polar_radius()).abs() < 1.0e-8);
      let scale_length = planet.equatorial_radius
        * planet.first_eccentricity_squared().max(1.0e-3);
      for x in [0.0, 1.0e-6, 0.5, 0.999999999, 1.0, 1.000000001, 3.0]
      {
        for z in [0.0, 1.0e-20, -1.0e-9, 1.0e-3, 1.0]
        {
          let point = [x * scale_length, 0.0, z * scale_length];
          let found = geodetic_position(&planet, &point);
          assert!(found.latitude.is_finite() && found.altitude.is_finite());
          // The coordinates name the point they came from.
          let back = position_from_geodetic(&planet, &found);
          let miss = norm(&subtract(&back, &point));
          assert!(miss < 1.0e-6, "missed by {miss} m at ({x}, {z})");
        }
      }
    }
  }

  #[test]
  fn up_is_the_gradient_of_altitude()
  {
    let planet = Planet::<f64>::mars();
    let step = 50.0;
    for latitude in [-88.0, -45.0, 0.0, 30.0, 71.0]
    {
      let r = at(&planet, degrees(latitude), -2.0, 3.0e4);
      let gradient: Vector3<f64> = core::array::from_fn(|i| {
        let mut ahead = r;
        let mut behind = r;
        ahead[i] += step;
        behind[i] -= step;
        (geodetic_position(&planet, &ahead).altitude
          - geodetic_position(&planet, &behind).altitude) / (2.0 * step)
      });
      let axes = east_north_up(&geodetic_position(&planet, &r));
      assert!(norm(&subtract(&gradient, &axes[2])) < 1.0e-9);
    }
  }

  #[test]
  fn east_north_up_is_a_rotation()
  {
    for latitude in [-FRAC_PI_2, -0.4, 0.0, 1.1, FRAC_PI_2]
    {
      for longitude in [-3.0, 0.0, 0.5]
      {
        let axes = east_north_up(
          &GeodeticPosition { latitude, longitude, altitude: 0.0 });
        let product = matrix_product(&axes, &transpose(&axes));
        for i in 0..3
        {
          for j in 0..3
          {
            let expected = if i == j { 1.0_f64 } else { 0.0 };
            assert!((product[i][j] - expected).abs() < 1.0e-15);
          }
        }
        let up = cross(&axes[0], &axes[1]);
        assert!(norm(&subtract(&up, &axes[2])) < 1.0e-15);
      }
    }
  }

  #[test]
  fn surface_frame_velocity_is_the_rate_of_a_turning_point()
  {
    let planet = Planet::<f64>::earth();
    let r = at(&planet, 0.6, 1.3, 2.0e4);
    let turned = |time: f64| -> Vector3<f64> {
      let angle = planet.rotation_rate * time;
      [
        r[0] * angle.cos() - r[1] * angle.sin(),
        r[0] * angle.sin() + r[1] * angle.cos(),
        r[2],
      ]
    };
    let rate = scale(&subtract(&turned(1.0), &turned(-1.0)), 0.5);
    let velocity = surface_frame_velocity(&planet, &r);
    assert!(norm(&subtract(&rate, &velocity)) < 1.0e-6);
    let equator = surface_frame_velocity(&planet, &at(&planet, 0.0, 0.0, 0.0));
    assert!((equator[1] - 465.1011).abs() < 1.0e-3);
    let mars = Planet::<f64>::mars();
    let equator = surface_frame_velocity(&mars, &at(&mars, 0.0, 0.0, 0.0));
    assert!((equator[1] - 240.7294).abs() < 1.0e-3);
  }

  /// Gravity plus rotation has one potential on the level ellipsoid's axes.
  #[test]
  fn level_flattening_joins_the_equator_and_the_pole_at_one_potential()
  {
    let planets = [
      Planet::earth(), Planet::mars(), mars_geodetic_reference_system(),
      // Saturn-like: J2 = 0.0163, m = 0.155.
      Planet { second_zonal_harmonic: 0.0163, rotation_rate: 4.88e-4,
        ..Planet::earth() },
    ];
    for planet in planets
    {
      let level = planet.with_level_flattening();
      let a = level.equatorial_radius;
      let at_equator = gravitational_potential(&level, &[a, 0.0, 0.0])
        + 0.5 * level.rotation_rate * level.rotation_rate * a * a;
      let at_pole =
        gravitational_potential(&level, &[0.0, 0.0, level.polar_radius()]);
      assert!((at_equator / at_pole - 1.0).abs() < 1.0e-15);
    }
  }

  #[test]
  fn level_surface_is_the_ellipsoid_of_earth_and_not_that_of_mars()
  {
    let earth = Planet::<f64>::earth();
    let gap = earth.with_level_flattening().polar_radius()
      - earth.polar_radius();
    assert!((gap + 9.59).abs() < 0.01, "Earth {gap}");

    let mars = Planet::<f64>::mars();
    let gap = mars.with_level_flattening().polar_radius()
      - mars.polar_radius();
    assert!((gap - 2208.39).abs() < 0.01, "Mars {gap}");

    // An independent fit to the areoid.
    let fitted = Planet {
      equatorial_radius: MGRS_EQUATORIAL_RADIUS,
      second_zonal_harmonic: mars.second_zonal_harmonic
        * (mars.equatorial_radius / MGRS_EQUATORIAL_RADIUS).powi(2),
      ..mars
    };
    let miss =
      fitted.with_level_flattening().polar_radius() - MGRS_POLAR_RADIUS;
    assert!(miss.abs() < 30.0, "areoid {miss}");
  }

  #[test]
  fn constants_agree_with_their_sources()
  {
    let earth = Planet::<f64>::earth();
    // The physical quantity GM J2 a^2 is that of EGM96.
    let egm96 = 4.84165371736e-4 * 5.0_f64.sqrt() * 6_378_136.3_f64.powi(2);
    let here = earth.second_zonal_harmonic * earth.equatorial_radius.powi(2);
    assert!((here / egm96 - 1.0).abs() < 1.0e-15);
    assert!((earth.second_zonal_harmonic - 1.0826264459e-3).abs() < 1.0e-13);
    // b of WGS 84, m.
    assert!((earth.polar_radius() - 6356752.3142).abs() < 1.0e-4);

    let mars = Planet::<f64>::mars();
    assert!((mars.polar_radius() - 3_376_200.0).abs() < 1.0e-8);
    assert!((1.0 / mars.flattening - 169.89444).abs() < 1.0e-5);
    assert!((mars.second_zonal_harmonic - 1.9563878149e-3).abs() < 1.0e-13);
    assert!((mars.rotation_rate - 7.088218070e-5).abs() < 1.0e-14);
    // The mean radius belongs to a sphere of the volume of the spheroid.
    let volumetric =
      (mars.equatorial_radius.powi(2) * mars.polar_radius()).cbrt();
    assert!((volumetric - MARS_MEAN_RADIUS).abs() < 50.0);
  }

  #[test]
  fn constants_outside_their_domain_are_rejected()
  {
    let build = |mu, a, f, j2, rate, g|
      Planet::<f64>::new(mu, a, f, j2, rate, g);
    let nan = f64::NAN;
    assert!(build(4.0e14, 6.4e6, 0.0, 0.0, 0.0, 9.8).is_ok());
    assert!(build(4.0e14, 6.4e6, 0.003, -1.0e-3, -7.0e-5, 9.8).is_ok());
    // In kilometres, or as small as an asteroid.
    assert!(build(1.0e-9, 1.0e-4, 0.2, 0.0, 0.0, 1.0e-6).is_ok());
    for mu in [0.0, -1.0, nan]
    {
      assert_eq!(
        build(mu, 6.4e6, 0.0, 0.0, 0.0, 9.8),
        Err(PlanetError::NonPositiveGravitationalParameter));
    }
    assert_eq!(
      build(4.0e14, 0.0, 0.0, 0.0, 0.0, 9.8),
      Err(PlanetError::NonPositiveEquatorialRadius));
    // 298.257 is an inverse flattening.
    for f in [-0.1, 1.0, 298.257, nan]
    {
      assert_eq!(
        build(4.0e14, 6.4e6, f, 0.0, 0.0, 9.8),
        Err(PlanetError::FlatteningOutOfRange));
    }
    assert_eq!(
      build(4.0e14, 6.4e6, 0.0, 0.0, 0.0, 0.0),
      Err(PlanetError::NonPositiveStandardGravity));
    for (mu, j2, rate) in
      [(f64::INFINITY, 0.0, 0.0), (4.0e14, nan, 0.0), (4.0e14, 0.0, nan)]
    {
      assert_eq!(
        build(mu, 6.4e6, 0.0, j2, rate, 9.8),
        Err(PlanetError::NonFiniteParameter));
    }
  }

  #[test]
  fn undefined_positions_do_not_panic()
  {
    let planet = Planet::<f64>::earth();
    assert!(gravitational_acceleration(&planet, &[0.0; 3])[0].is_nan());
    // A corrupt component never yields a finite altitude, not even for a point
    // of the equatorial plane or one close to the axis.
    for others in [0.0, 1.0, 7.0e6]
    {
      for corrupt in 0..3
      {
        for value in [f64::NAN, f64::INFINITY]
        {
          let mut position = [others; 3];
          position[corrupt] = value;
          let lost = geodetic_position(&planet, &position);
          assert!(
            lost.altitude.is_nan() && lost.latitude.is_nan(),
            "{position:?} became {lost:?}");
        }
      }
    }
    let far = geodetic_position(&planet, &[0.0, 1.0e150, 0.0]);
    assert!((far.altitude / 1.0e150 - 1.0).abs() < 1.0e-15);
  }

  #[test]
  fn single_precision_is_good_to_metres()
  {
    let planet = Planet::<f32>::earth();
    for i in -18..=18
    {
      for altitude in [-100.0_f32, 0.0, 3.0e4, 4.0e5]
      {
        let geodetic = GeodeticPosition {
          latitude: i as f32 * 5.0 * core::f32::consts::PI / 180.0,
          longitude: 0.3,
          altitude,
        };
        let r = position_from_geodetic(&planet, &geodetic);
        let back = geodetic_position(&planet, &r);
        assert!(
          (back.altitude - altitude).abs() < 3.0,
          "{} against {altitude}", back.altitude);
      }
    }
  }
}
