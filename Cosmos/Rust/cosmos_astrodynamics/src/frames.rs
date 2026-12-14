//! Earth-fixed and inertial frames.
//!
//! Rotations follow Vallado: a product applies the right-hand matrix first.
//! Precession is IAU 1976 and nutation is the 106-term IAU 1980 series.
//! Greenwich sidereal time calls the existing polynomial. The equation of
//! the equinoxes is only Δψ cos ε, with ε the true obliquity.
//! Source attribution: IAU 1976/1980 as arranged for the later Earth model.

use crate::greenwich_mean_sidereal_time;
use crate::Vector3;

/// EGM96 equatorial radius, meters.
pub const EGM96_EQUATORIAL_RADIUS_METERS: f64 = 6378136.3;

/// EGM96 flattening, 1/298.257.
pub const EGM96_FLATTENING: f64 = 1.0 / 298.257;

/// Terms in the IAU 1980 nutation series.
pub const IAU1980_TERM_COUNT: usize = 106;

/// Short nutation series. The full series remains available.
pub const IAU1980_FOUR_TERM_COUNT: usize = 4;

const RADIANS_PER_DEGREE: f64 = std::f64::consts::PI / 180.0;
const RADIANS_PER_ARCSECOND: f64 = RADIANS_PER_DEGREE / 3600.0;
const RADIANS_PER_TEN_THOUSANDTH_ARCSECOND: f64 =
  RADIANS_PER_ARCSECOND / 10000.0;
const SECONDS_PER_DAY: f64 = 86400.0;

const NUTATION_TERM_ERROR: &str = "nutation term count is outside 0..=106";
const ELLIPSOID_ERROR: &str = "ellipsoid radius or flattening";
const GEODETIC_POLE_ERROR: &str = "geodetic pole is singular";
const GEODETIC_FINITE_ERROR: &str = "geodetic position is not finite";

/// IAU 1976 precession angles, radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrecessionAngles {
  pub zeta: f64,
  pub theta: f64,
  pub z: f64,
}

/// IAU 1980 nutation angles, radians.
///
/// `obliquity` is the true obliquity, mean obliquity plus Δε.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NutationAngles {
  pub delta_psi: f64,
  pub delta_epsilon: f64,
  pub mean_obliquity: f64,
  pub obliquity: f64,
  pub equation_of_equinoxes: f64,
}

/// Position and velocity in one frame. Length units are the caller's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CartesianState {
  pub position: Vector3,
  pub velocity: Vector3,
}

/// Geodetic latitude, longitude, and height. Angles are radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeodeticPosition {
  pub latitude: f64,
  pub longitude: f64,
  pub height: f64,
}

/// Epoch angles and rates for an Earth-fixed conversion.
///
/// Precession and nutation use Julian centuries of TT. Sidereal time uses
/// Julian centuries of UT1. `nominal_rotation_rate` defaults to the IERS
/// constant; pass `crate::EARTH_ROTATION_RATE_IAU_1980` for the older rate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EarthOrientation {
  pub julian_centuries_tt: f64,
  pub julian_centuries_ut1: f64,
  pub length_of_day_seconds: f64,
  pub polar_motion_x: f64,
  pub polar_motion_y: f64,
  pub nutation_terms: usize,
  pub delta_psi_correction: f64,
  pub delta_epsilon_correction: f64,
  pub nominal_rotation_rate: f64,
}

impl Default for EarthOrientation {
  fn default() -> Self {
    Self {
      julian_centuries_tt: 0.0,
      julian_centuries_ut1: 0.0,
      length_of_day_seconds: 0.0,
      polar_motion_x: 0.0,
      polar_motion_y: 0.0,
      nutation_terms: IAU1980_TERM_COUNT,
      delta_psi_correction: 0.0,
      delta_epsilon_correction: 0.0,
      nominal_rotation_rate: crate::EARTH_ROTATION_RATE_IERS,
    }
  }
}

/// R1(angle), the Vallado rotation about x.
pub fn rotate_x(vector: Vector3, angle: f64) -> Vector3 {
  let cosine = angle.cos();
  let sine = angle.sin();
  Vector3::new(
    vector.x,
    cosine * vector.y + sine * vector.z,
    -sine * vector.y + cosine * vector.z,
  )
}

/// R2(angle), the Vallado rotation about y.
pub fn rotate_y(vector: Vector3, angle: f64) -> Vector3 {
  let cosine = angle.cos();
  let sine = angle.sin();
  Vector3::new(
    cosine * vector.x - sine * vector.z,
    vector.y,
    sine * vector.x + cosine * vector.z,
  )
}

/// R3(angle), the Vallado rotation about z.
pub fn rotate_z(vector: Vector3, angle: f64) -> Vector3 {
  let cosine = angle.cos();
  let sine = angle.sin();
  Vector3::new(
    cosine * vector.x + sine * vector.y,
    -sine * vector.x + cosine * vector.y,
    vector.z,
  )
}

/// IAU 1976 precession angles ζ, θ, z at `julian_centuries` of TT.
pub fn precession_angles(julian_centuries: f64) -> PrecessionAngles {
  let t = julian_centuries;
  let t2 = t * t;
  let t3 = t2 * t;
  PrecessionAngles {
    zeta: (2306.2181 * t + 0.30188 * t2 + 0.017998 * t3)
      * RADIANS_PER_ARCSECOND,
    theta: (2004.3109 * t - 0.42665 * t2 - 0.041833 * t3)
      * RADIANS_PER_ARCSECOND,
    z: (2306.2181 * t + 1.09468 * t2 + 0.018203 * t3) * RADIANS_PER_ARCSECOND,
  }
}

/// Mean equator of date from the mean equator of J2000.
pub fn apply_precession(vector: Vector3, angles: PrecessionAngles) -> Vector3 {
  rotate_z(
    rotate_y(rotate_z(vector, -angles.zeta), angles.theta),
    -angles.z,
  )
}

/// Inverse of [`apply_precession`].
pub fn inverse_precession(
  vector: Vector3,
  angles: PrecessionAngles,
) -> Vector3 {
  rotate_z(
    rotate_y(rotate_z(vector, angles.z), -angles.theta),
    angles.zeta,
  )
}

/// Multipliers of (l, l', F, D, Ω) and (A, B, C, D) in 0.0001 arcseconds.
const IAU1980: [(i32, i32, i32, i32, i32, f64, f64, f64, f64);
  IAU1980_TERM_COUNT] = [
  (0, 0, 0, 0, 1, -171996.0, -174.2, 92025.0, 8.9),
  (0, 0, 2, -2, 2, -13187.0, -1.6, 5736.0, -3.1),
  (0, 0, 2, 0, 2, -2274.0, -0.2, 977.0, -0.5),
  (0, 0, 0, 0, 2, 2062.0, 0.2, -895.0, 0.5),
  (0, 1, 0, 0, 0, 1426.0, -3.4, 54.0, -0.1),
  (1, 0, 0, 0, 0, 712.0, 0.1, -7.0, 0.0),
  (0, 1, 2, -2, 2, -517.0, 1.2, 224.0, -0.6),
  (0, 0, 2, 0, 1, -386.0, -0.4, 200.0, 0.0),
  (1, 0, 2, 0, 2, -301.0, 0.0, 129.0, -0.1),
  (0, -1, 2, -2, 2, 217.0, -0.5, -95.0, 0.3),
  (1, 0, 0, -2, 0, -158.0, 0.0, -1.0, 0.0),
  (0, 0, 2, -2, 1, 129.0, 0.1, -70.0, 0.0),
  (-1, 0, 2, 0, 2, 123.0, 0.0, -53.0, 0.0),
  (1, 0, 0, 0, 1, 63.0, 0.1, -33.0, 0.0),
  (0, 0, 0, 2, 0, 63.0, 0.0, -2.0, 0.0),
  (-1, 0, 2, 2, 2, -59.0, 0.0, 26.0, 0.0),
  (-1, 0, 0, 0, 1, -58.0, -0.1, 32.0, 0.0),
  (1, 0, 2, 0, 1, -51.0, 0.0, 27.0, 0.0),
  (2, 0, 0, -2, 0, 48.0, 0.0, 1.0, 0.0),
  (-2, 0, 2, 0, 1, 46.0, 0.0, -24.0, 0.0),
  (0, 0, 2, 2, 2, -38.0, 0.0, 16.0, 0.0),
  (2, 0, 2, 0, 2, -31.0, 0.0, 13.0, 0.0),
  (2, 0, 0, 0, 0, 29.0, 0.0, -1.0, 0.0),
  (1, 0, 2, -2, 2, 29.0, 0.0, -12.0, 0.0),
  (0, 0, 2, 0, 0, 26.0, 0.0, -1.0, 0.0),
  (0, 0, 2, -2, 0, -22.0, 0.0, 0.0, 0.0),
  (-1, 0, 2, 0, 1, 21.0, 0.0, -10.0, 0.0),
  (0, 2, 0, 0, 0, 17.0, -0.1, 0.0, 0.0),
  (0, 2, 2, -2, 2, -16.0, 0.1, 7.0, 0.0),
  (-1, 0, 0, 2, 1, 16.0, 0.0, -8.0, 0.0),
  (0, 1, 0, 0, 1, -15.0, 0.0, 9.0, 0.0),
  (1, 0, 0, -2, 1, -13.0, 0.0, 7.0, 0.0),
  (0, -1, 0, 0, 1, -12.0, 0.0, 6.0, 0.0),
  (2, 0, -2, 0, 0, 11.0, 0.0, 0.0, 0.0),
  (-1, 0, 2, 2, 1, -10.0, 0.0, 5.0, 0.0),
  (1, 0, 2, 2, 2, -8.0, 0.0, 3.0, 0.0),
  (0, -1, 2, 0, 2, -7.0, 0.0, 3.0, 0.0),
  (0, 0, 2, 2, 1, -7.0, 0.0, 3.0, 0.0),
  (1, 1, 0, -2, 0, -7.0, 0.0, 0.0, 0.0),
  (0, 1, 2, 0, 2, 7.0, 0.0, -3.0, 0.0),
  (-2, 0, 0, 2, 1, -6.0, 0.0, 3.0, 0.0),
  (0, 0, 0, 2, 1, -6.0, 0.0, 3.0, 0.0),
  (2, 0, 2, -2, 2, 6.0, 0.0, -3.0, 0.0),
  (1, 0, 0, 2, 0, 6.0, 0.0, 0.0, 0.0),
  (1, 0, 2, -2, 1, 6.0, 0.0, -3.0, 0.0),
  (0, 0, 0, -2, 1, -5.0, 0.0, 3.0, 0.0),
  (0, -1, 2, -2, 1, -5.0, 0.0, 3.0, 0.0),
  (2, 0, 2, 0, 1, -5.0, 0.0, 3.0, 0.0),
  (1, -1, 0, 0, 0, 5.0, 0.0, 0.0, 0.0),
  (1, 0, 0, -1, 0, -4.0, 0.0, 0.0, 0.0),
  (0, 0, 0, 1, 0, -4.0, 0.0, 0.0, 0.0),
  (0, 1, 0, -2, 0, -4.0, 0.0, 0.0, 0.0),
  (1, 0, -2, 0, 0, 4.0, 0.0, 0.0, 0.0),
  (2, 0, 0, -2, 1, 4.0, 0.0, -2.0, 0.0),
  (0, 1, 2, -2, 1, 4.0, 0.0, -2.0, 0.0),
  (1, 1, 0, 0, 0, -3.0, 0.0, 0.0, 0.0),
  (1, -1, 0, -1, 0, -3.0, 0.0, 0.0, 0.0),
  (-1, -1, 2, 2, 2, -3.0, 0.0, 1.0, 0.0),
  (0, -1, 2, 2, 2, -3.0, 0.0, 1.0, 0.0),
  (1, -1, 2, 0, 2, -3.0, 0.0, 1.0, 0.0),
  (3, 0, 2, 0, 2, -3.0, 0.0, 1.0, 0.0),
  (-2, 0, 2, 0, 2, -3.0, 0.0, 1.0, 0.0),
  (1, 0, 2, 0, 0, 3.0, 0.0, 0.0, 0.0),
  (-1, 0, 2, 4, 2, -2.0, 0.0, 1.0, 0.0),
  (1, 0, 0, 0, 2, -2.0, 0.0, 1.0, 0.0),
  (-1, 0, 2, -2, 1, -2.0, 0.0, 1.0, 0.0),
  (0, -2, 2, -2, 1, -2.0, 0.0, 1.0, 0.0),
  (-2, 0, 0, 0, 1, -2.0, 0.0, 1.0, 0.0),
  (2, 0, 0, 0, 1, 2.0, 0.0, -1.0, 0.0),
  (3, 0, 0, 0, 0, 2.0, 0.0, 0.0, 0.0),
  (1, 1, 2, 0, 2, 2.0, 0.0, -1.0, 0.0),
  (0, 0, 2, 1, 2, 2.0, 0.0, -1.0, 0.0),
  (1, 0, 0, 2, 1, -1.0, 0.0, 0.0, 0.0),
  (1, 0, 2, 2, 1, -1.0, 0.0, 1.0, 0.0),
  (1, 1, 0, -2, 1, -1.0, 0.0, 0.0, 0.0),
  (0, 1, 0, 2, 0, -1.0, 0.0, 0.0, 0.0),
  (0, 1, 2, -2, 0, -1.0, 0.0, 0.0, 0.0),
  (0, 1, -2, 2, 0, -1.0, 0.0, 0.0, 0.0),
  (1, 0, -2, 2, 0, -1.0, 0.0, 0.0, 0.0),
  (1, 0, -2, -2, 0, -1.0, 0.0, 0.0, 0.0),
  (1, 0, 2, -2, 0, -1.0, 0.0, 0.0, 0.0),
  (1, 0, 0, -4, 0, -1.0, 0.0, 0.0, 0.0),
  (2, 0, 0, -4, 0, -1.0, 0.0, 0.0, 0.0),
  (0, 0, 2, 4, 2, -1.0, 0.0, 0.0, 0.0),
  (0, 0, 2, -1, 2, -1.0, 0.0, 0.0, 0.0),
  (-2, 0, 2, 4, 2, -1.0, 0.0, 1.0, 0.0),
  (2, 0, 2, 2, 2, -1.0, 0.0, 0.0, 0.0),
  (0, -1, 2, 0, 1, -1.0, 0.0, 0.0, 0.0),
  (0, 0, -2, 0, 1, -1.0, 0.0, 0.0, 0.0),
  (0, 0, 4, -2, 2, 1.0, 0.0, 0.0, 0.0),
  (0, 1, 0, 0, 2, 1.0, 0.0, 0.0, 0.0),
  (1, 1, 2, -2, 2, 1.0, 0.0, -1.0, 0.0),
  (3, 0, 2, -2, 2, 1.0, 0.0, 0.0, 0.0),
  (-2, 0, 2, 2, 2, 1.0, 0.0, -1.0, 0.0),
  (-1, 0, 0, 0, 2, 1.0, 0.0, -1.0, 0.0),
  (0, 0, -2, 2, 1, 1.0, 0.0, 0.0, 0.0),
  (0, 1, 2, 0, 1, 1.0, 0.0, 0.0, 0.0),
  (-1, 0, 4, 0, 2, 1.0, 0.0, 0.0, 0.0),
  (2, 1, 0, -2, 0, 1.0, 0.0, 0.0, 0.0),
  (2, 0, 0, 2, 0, 1.0, 0.0, 0.0, 0.0),
  (2, 0, 2, -2, 1, 1.0, 0.0, -1.0, 0.0),
  (2, 0, -2, 0, 1, 1.0, 0.0, 0.0, 0.0),
  (1, -1, 0, -2, 0, 1.0, 0.0, 0.0, 0.0),
  (-1, 0, 0, 1, 1, 1.0, 0.0, 0.0, 0.0),
  (-1, -1, 0, 2, 1, 1.0, 0.0, 0.0, 0.0),
  (0, 1, 0, 1, 0, 1.0, 0.0, 0.0, 0.0),
];

struct FundamentalArguments {
  moon_anomaly: f64,
  sun_anomaly: f64,
  moon_latitude: f64,
  sun_elongation: f64,
  moon_node: f64,
}

fn julian_polynomial(
  t: f64,
  constant: f64,
  linear: f64,
  quadratic: f64,
  cubic: f64,
) -> f64 {
  let t2 = t * t;
  constant + linear * t + quadratic * t2 + cubic * t2 * t
}

fn degrees_to_radians(degrees: f64) -> f64 {
  degrees.rem_euclid(360.0) * RADIANS_PER_DEGREE
}

fn fundamental_arguments(julian_centuries: f64) -> FundamentalArguments {
  let t = julian_centuries;
  FundamentalArguments {
    moon_anomaly: degrees_to_radians(julian_polynomial(
      t,
      134.96298139,
      1325.0 * 360.0 + 198.8673981,
      0.0086972,
      1.78e-5,
    )),
    sun_anomaly: degrees_to_radians(julian_polynomial(
      t,
      357.52772333,
      99.0 * 360.0 + 359.0503400,
      -0.0001603,
      -3.3e-6,
    )),
    moon_latitude: degrees_to_radians(julian_polynomial(
      t,
      93.27191028,
      1342.0 * 360.0 + 82.0175381,
      -0.0036825,
      3.1e-6,
    )),
    sun_elongation: degrees_to_radians(julian_polynomial(
      t,
      297.85036306,
      1236.0 * 360.0 + 307.1114800,
      -0.0019142,
      5.3e-6,
    )),
    moon_node: degrees_to_radians(julian_polynomial(
      t,
      125.04452222,
      -(5.0 * 360.0 + 134.1362608),
      0.0020708,
      2.2e-6,
    )),
  }
}

fn mean_obliquity(julian_centuries: f64) -> f64 {
  julian_polynomial(julian_centuries, 23.439291, -0.0130042, -1.64e-7, 5.04e-7)
    * RADIANS_PER_DEGREE
}

/// Nutation for the first `terms` of the IAU 1980 series.
///
/// `terms` must lie in 0..=106. Corrections are radians added after the sum.
/// The equation of the equinoxes is Δψ cos ε and omits the 0.00264 arcsecond
/// terms in the lunar node.
pub fn nutation_angles(
  julian_centuries: f64,
  terms: usize,
  delta_psi_correction: f64,
  delta_epsilon_correction: f64,
) -> Result<NutationAngles, &'static str> {
  if terms > IAU1980_TERM_COUNT {
    return Err(NUTATION_TERM_ERROR);
  }
  let arguments = fundamental_arguments(julian_centuries);
  let mut delta_psi = 0.0;
  let mut delta_epsilon = 0.0;
  for term in IAU1980.iter().take(terms) {
    let argument = term.0 as f64 * arguments.moon_anomaly
      + term.1 as f64 * arguments.sun_anomaly
      + term.2 as f64 * arguments.moon_latitude
      + term.3 as f64 * arguments.sun_elongation
      + term.4 as f64 * arguments.moon_node;
    delta_psi += (term.5 + term.6 * julian_centuries) * argument.sin();
    delta_epsilon += (term.7 + term.8 * julian_centuries) * argument.cos();
  }
  delta_psi =
    delta_psi * RADIANS_PER_TEN_THOUSANDTH_ARCSECOND + delta_psi_correction;
  delta_epsilon = delta_epsilon * RADIANS_PER_TEN_THOUSANDTH_ARCSECOND
    + delta_epsilon_correction;
  let mean = mean_obliquity(julian_centuries);
  let obliquity = mean + delta_epsilon;
  Ok(NutationAngles {
    delta_psi,
    delta_epsilon,
    mean_obliquity: mean,
    obliquity,
    equation_of_equinoxes: delta_psi * obliquity.cos(),
  })
}

/// True equator of date from the mean equator of date.
///
/// Uses `mean_obliquity`, `delta_psi`, and `obliquity` as given.
pub fn apply_nutation(vector: Vector3, angles: NutationAngles) -> Vector3 {
  rotate_x(
    rotate_z(rotate_x(vector, angles.mean_obliquity), -angles.delta_psi),
    -angles.obliquity,
  )
}

/// Inverse of [`apply_nutation`].
pub fn inverse_nutation(vector: Vector3, angles: NutationAngles) -> Vector3 {
  rotate_x(
    rotate_z(rotate_x(vector, angles.obliquity), angles.delta_psi),
    -angles.mean_obliquity,
  )
}

/// Greenwich mean sidereal angle, radians. Delegates to the existing series.
pub fn greenwich_mean_sidereal_angle(julian_centuries_ut1: f64) -> f64 {
  greenwich_mean_sidereal_time(julian_centuries_ut1)
}

/// GMST plus the equation of the equinoxes.
pub fn apparent_sidereal_angle(
  julian_centuries_ut1: f64,
  equation_of_equinoxes: f64,
) -> f64 {
  greenwich_mean_sidereal_time(julian_centuries_ut1) + equation_of_equinoxes
}

/// ω⊕ (1 − LOD/86400). `nominal_rate` selects the IERS or older IAU value.
pub fn earth_rotation_rate(
  length_of_day_seconds: f64,
  nominal_rate: f64,
) -> f64 {
  nominal_rate * (1.0 - length_of_day_seconds / SECONDS_PER_DAY)
}

/// R2(−x_p) R1(−y_p). The s' locator is omitted.
pub fn apply_polar_motion(
  vector: Vector3,
  polar_x: f64,
  polar_y: f64,
) -> Vector3 {
  rotate_y(rotate_x(vector, -polar_y), -polar_x)
}

/// Inverse of [`apply_polar_motion`].
pub fn inverse_polar_motion(
  vector: Vector3,
  polar_x: f64,
  polar_y: f64,
) -> Vector3 {
  rotate_x(rotate_y(vector, polar_x), polar_y)
}

/// Pseudo-Earth-fixed state from the true equator of date.
///
/// v_P = R3(θ) v_T − ω ẑ × r_P.
pub fn tod_to_pseudo_earth_fixed(
  state: CartesianState,
  sidereal_angle: f64,
  rotation_rate: f64,
) -> CartesianState {
  let position = rotate_z(state.position, sidereal_angle);
  let rotated_velocity = rotate_z(state.velocity, sidereal_angle);
  let omega = Vector3::new(0.0, 0.0, rotation_rate);
  CartesianState {
    position,
    velocity: rotated_velocity.sub(omega.cross(position)),
  }
}

/// True equator of date from the pseudo-Earth-fixed state.
pub fn pseudo_earth_fixed_to_tod(
  state: CartesianState,
  sidereal_angle: f64,
  rotation_rate: f64,
) -> CartesianState {
  let omega = Vector3::new(0.0, 0.0, rotation_rate);
  let inertial_in_rotating = state.velocity.add(omega.cross(state.position));
  CartesianState {
    position: rotate_z(state.position, -sidereal_angle),
    velocity: rotate_z(inertial_in_rotating, -sidereal_angle),
  }
}

fn oriented_nutation(
  orientation: EarthOrientation,
) -> Result<(PrecessionAngles, NutationAngles, f64, f64), &'static str> {
  let precession = precession_angles(orientation.julian_centuries_tt);
  let nutation = nutation_angles(
    orientation.julian_centuries_tt,
    orientation.nutation_terms,
    orientation.delta_psi_correction,
    orientation.delta_epsilon_correction,
  )?;
  let sidereal = apparent_sidereal_angle(
    orientation.julian_centuries_ut1,
    nutation.equation_of_equinoxes,
  );
  let rate = earth_rotation_rate(
    orientation.length_of_day_seconds,
    orientation.nominal_rotation_rate,
  );
  Ok((precession, nutation, sidereal, rate))
}

fn to_true_of_date(
  state: CartesianState,
  precession: PrecessionAngles,
  nutation: NutationAngles,
) -> CartesianState {
  CartesianState {
    position: apply_nutation(
      apply_precession(state.position, precession),
      nutation,
    ),
    velocity: apply_nutation(
      apply_precession(state.velocity, precession),
      nutation,
    ),
  }
}

fn from_true_of_date(
  state: CartesianState,
  precession: PrecessionAngles,
  nutation: NutationAngles,
) -> CartesianState {
  CartesianState {
    position: inverse_precession(
      inverse_nutation(state.position, nutation),
      precession,
    ),
    velocity: inverse_precession(
      inverse_nutation(state.velocity, nutation),
      precession,
    ),
  }
}

/// J2000 to the pseudo-Earth-fixed frame, before polar motion.
pub fn j2000_to_pseudo_earth_fixed(
  state: CartesianState,
  orientation: EarthOrientation,
) -> Result<CartesianState, &'static str> {
  let (precession, nutation, sidereal, rate) = oriented_nutation(orientation)?;
  let tod = to_true_of_date(state, precession, nutation);
  Ok(tod_to_pseudo_earth_fixed(tod, sidereal, rate))
}

/// Pseudo-Earth-fixed frame back to J2000.
pub fn pseudo_earth_fixed_to_j2000(
  state: CartesianState,
  orientation: EarthOrientation,
) -> Result<CartesianState, &'static str> {
  let (precession, nutation, sidereal, rate) = oriented_nutation(orientation)?;
  let tod = pseudo_earth_fixed_to_tod(state, sidereal, rate);
  Ok(from_true_of_date(tod, precession, nutation))
}

/// J2000 to ITRF. Polar motion rotates the pseudo-Earth-fixed state.
pub fn j2000_to_itrf(
  state: CartesianState,
  orientation: EarthOrientation,
) -> Result<CartesianState, &'static str> {
  let pef = j2000_to_pseudo_earth_fixed(state, orientation)?;
  Ok(CartesianState {
    position: apply_polar_motion(
      pef.position,
      orientation.polar_motion_x,
      orientation.polar_motion_y,
    ),
    velocity: apply_polar_motion(
      pef.velocity,
      orientation.polar_motion_x,
      orientation.polar_motion_y,
    ),
  })
}

/// ITRF back to J2000.
pub fn itrf_to_j2000(
  state: CartesianState,
  orientation: EarthOrientation,
) -> Result<CartesianState, &'static str> {
  let pef = CartesianState {
    position: inverse_polar_motion(
      state.position,
      orientation.polar_motion_x,
      orientation.polar_motion_y,
    ),
    velocity: inverse_polar_motion(
      state.velocity,
      orientation.polar_motion_x,
      orientation.polar_motion_y,
    ),
  };
  pseudo_earth_fixed_to_j2000(pef, orientation)
}

/// J2000 to TEME. Both frames are treated as inertial, so velocity is rotated
/// and the transport term is not applied.
pub fn j2000_to_teme(
  state: CartesianState,
  orientation: EarthOrientation,
) -> Result<CartesianState, &'static str> {
  let (precession, nutation, _, _) = oriented_nutation(orientation)?;
  let tod = to_true_of_date(state, precession, nutation);
  let equinox = nutation.equation_of_equinoxes;
  Ok(CartesianState {
    position: rotate_z(tod.position, equinox),
    velocity: rotate_z(tod.velocity, equinox),
  })
}

/// TEME back to J2000.
pub fn teme_to_j2000(
  state: CartesianState,
  orientation: EarthOrientation,
) -> Result<CartesianState, &'static str> {
  let (precession, nutation, _, _) = oriented_nutation(orientation)?;
  let equinox = nutation.equation_of_equinoxes;
  let tod = CartesianState {
    position: rotate_z(state.position, -equinox),
    velocity: rotate_z(state.velocity, -equinox),
  };
  Ok(from_true_of_date(tod, precession, nutation))
}

fn gcrf_map(
  vector: Vector3,
  precession: PrecessionAngles,
  series: NutationAngles,
  corrected: NutationAngles,
) -> Vector3 {
  let mean = apply_precession(vector, precession);
  let tod = apply_nutation(mean, series);
  let corrected_mean = inverse_nutation(tod, corrected);
  inverse_precession(corrected_mean, precession)
}

fn gcrf_inverse_map(
  vector: Vector3,
  precession: PrecessionAngles,
  series: NutationAngles,
  corrected: NutationAngles,
) -> Vector3 {
  let mean = apply_precession(vector, precession);
  let tod = apply_nutation(mean, corrected);
  let series_mean = inverse_nutation(tod, series);
  inverse_precession(series_mean, precession)
}

/// J2000 to the nutation-corrected frame called GCRF by the later library.
///
/// This applies Earth-orientation corrections on top of IAU 1980. It is not
/// the IAU 2000/2006 frame bias. Zero corrections leave the state unchanged.
pub fn j2000_to_gcrf(
  state: CartesianState,
  orientation: EarthOrientation,
) -> Result<CartesianState, &'static str> {
  let precession = precession_angles(orientation.julian_centuries_tt);
  let series = nutation_angles(
    orientation.julian_centuries_tt,
    orientation.nutation_terms,
    0.0,
    0.0,
  )?;
  let corrected = nutation_angles(
    orientation.julian_centuries_tt,
    orientation.nutation_terms,
    orientation.delta_psi_correction,
    orientation.delta_epsilon_correction,
  )?;
  Ok(CartesianState {
    position: gcrf_map(state.position, precession, series, corrected),
    velocity: gcrf_map(state.velocity, precession, series, corrected),
  })
}

/// Inverse of [`j2000_to_gcrf`].
pub fn gcrf_to_j2000(
  state: CartesianState,
  orientation: EarthOrientation,
) -> Result<CartesianState, &'static str> {
  let precession = precession_angles(orientation.julian_centuries_tt);
  let series = nutation_angles(
    orientation.julian_centuries_tt,
    orientation.nutation_terms,
    0.0,
    0.0,
  )?;
  let corrected = nutation_angles(
    orientation.julian_centuries_tt,
    orientation.nutation_terms,
    orientation.delta_psi_correction,
    orientation.delta_epsilon_correction,
  )?;
  Ok(CartesianState {
    position: gcrf_inverse_map(state.position, precession, series, corrected),
    velocity: gcrf_inverse_map(state.velocity, precession, series, corrected),
  })
}

fn ellipsoid_eccentricity_squared(
  equatorial_radius: f64,
  flattening: f64,
) -> Result<f64, &'static str> {
  if !(equatorial_radius > 0.0) || !(flattening >= 0.0) || !(flattening < 1.0) {
    return Err(ELLIPSOID_ERROR);
  }
  Ok(flattening * (2.0 - flattening))
}

/// Rectangular coordinates from geodetic latitude, longitude, and height.
///
/// `equatorial_radius` and `height` share a length unit. The forward map uses
/// the prime vertical radius.
pub fn geodetic_to_rectangular(
  geodetic: GeodeticPosition,
  equatorial_radius: f64,
  flattening: f64,
) -> Result<Vector3, &'static str> {
  let eccentricity_squared =
    ellipsoid_eccentricity_squared(equatorial_radius, flattening)?;
  if !geodetic.latitude.is_finite()
    || !geodetic.longitude.is_finite()
    || !geodetic.height.is_finite()
  {
    return Err(GEODETIC_FINITE_ERROR);
  }
  let sine = geodetic.latitude.sin();
  let cosine = geodetic.latitude.cos();
  let prime_vertical =
    equatorial_radius / (1.0 - eccentricity_squared * sine * sine).sqrt();
  let radial = prime_vertical + geodetic.height;
  Ok(Vector3::new(
    radial * cosine * geodetic.longitude.cos(),
    radial * cosine * geodetic.longitude.sin(),
    (prime_vertical * (1.0 - eccentricity_squared) + geodetic.height) * sine,
  ))
}

/// Geodetic latitude, longitude, and height from rectangular coordinates.
///
/// The latitude iteration is singular where the cylindrical radius is zero.
pub fn rectangular_to_geodetic(
  position: Vector3,
  equatorial_radius: f64,
  flattening: f64,
) -> Result<GeodeticPosition, &'static str> {
  let eccentricity_squared =
    ellipsoid_eccentricity_squared(equatorial_radius, flattening)?;
  if !position.x.is_finite()
    || !position.y.is_finite()
    || !position.z.is_finite()
  {
    return Err(GEODETIC_FINITE_ERROR);
  }
  let cylindrical = (position.x * position.x + position.y * position.y).sqrt();
  if cylindrical == 0.0 {
    return Err(GEODETIC_POLE_ERROR);
  }
  let longitude = position.y.atan2(position.x);
  let mut latitude = position.z.atan2(cylindrical);
  for _ in 0..30 {
    let sine = latitude.sin();
    let prime_vertical =
      equatorial_radius / (1.0 - eccentricity_squared * sine * sine).sqrt();
    let next = (position.z + prime_vertical * eccentricity_squared * sine)
      .atan2(cylindrical);
    let change = (next - latitude).abs();
    latitude = next;
    if change < 1.0e-15 {
      break;
    }
  }
  let sine = latitude.sin();
  let cosine = latitude.cos();
  let prime_vertical =
    equatorial_radius / (1.0 - eccentricity_squared * sine * sine).sqrt();
  let height = if cosine.abs() >= sine.abs() {
    cylindrical / cosine - prime_vertical
  } else {
    position.z / sine - prime_vertical * (1.0 - eccentricity_squared)
  };
  Ok(GeodeticPosition {
    latitude,
    longitude,
    height,
  })
}

#[cfg(test)]
mod tests {
  use super::*;
  use std::f64::consts::PI;

  fn assert_close(actual: Vector3, expected: Vector3, tolerance: f64) {
    let error = actual.sub(expected).norm();
    assert!(
      error <= tolerance,
      "vector error {error} exceeds {tolerance}: {actual:?} vs {expected:?}"
    );
  }

  fn sample_state() -> CartesianState {
    CartesianState {
      position: Vector3::new(7_000_000.0, -1_400_000.0, 2_200_000.0),
      velocity: Vector3::new(-100.0, 7_500.0, 200.0),
    }
  }

  fn quarter_century() -> EarthOrientation {
    let mut orientation = EarthOrientation::default();
    orientation.julian_centuries_tt = 0.2;
    orientation.julian_centuries_ut1 = 0.0;
    orientation.length_of_day_seconds = 0.0015;
    orientation.polar_motion_x = 1.2e-6;
    orientation.polar_motion_y = -0.8e-6;
    orientation
  }

  #[test]
  fn rotation3_round_trip_is_identity() {
    let vector = Vector3::new(0.3, -0.8, 0.5);
    let angle = 1.2;
    let restored = rotate_z(rotate_z(vector, angle), -angle);
    assert_close(restored, vector, 1e-15);
  }

  #[test]
  fn greenwich_sidereal_time_at_epoch_matches_the_existing_function() {
    let from_frames = greenwich_mean_sidereal_angle(0.0);
    let from_crate = greenwich_mean_sidereal_time(0.0);
    let epoch_constant = 67310.54841 / 86400.0 * 2.0 * PI;
    assert!((from_frames - from_crate).abs() < 1e-15);
    assert!((from_crate - epoch_constant).abs() < 1e-12);
    assert!(
      (greenwich_mean_sidereal_angle(0.2) - greenwich_mean_sidereal_time(0.2))
        .abs()
        < 1e-15
    );
  }

  #[test]
  fn geodetic_round_trip_at_mid_latitude() {
    let geodetic = GeodeticPosition {
      latitude: 0.6,
      longitude: -1.2,
      height: 500e3,
    };
    let rectangular = geodetic_to_rectangular(
      geodetic,
      EGM96_EQUATORIAL_RADIUS_METERS,
      EGM96_FLATTENING,
    )
    .unwrap();
    assert_close(
      rectangular,
      Vector3::new(
        2_059_060.7902958547,
        -5_296_216.551816182,
        3_863_402.5703975027,
      ),
      1e-6,
    );
    let recovered = rectangular_to_geodetic(
      rectangular,
      EGM96_EQUATORIAL_RADIUS_METERS,
      EGM96_FLATTENING,
    )
    .unwrap();
    assert!((recovered.latitude - 0.6).abs() < 1e-12);
    assert!((recovered.longitude - (-1.2)).abs() < 1e-12);
    assert!((recovered.height - 500e3).abs() < 1e-6);
  }

  #[test]
  fn zero_nutation_leaves_precession_alone() {
    let centuries = 0.4;
    let precession = precession_angles(centuries);
    let zero = nutation_angles(centuries, 0, 0.0, 0.0).unwrap();
    assert_eq!(zero.delta_psi, 0.0);
    assert_eq!(zero.delta_epsilon, 0.0);
    assert!((zero.obliquity - zero.mean_obliquity).abs() < 1e-18);
    let sample = Vector3::new(1.0e6, -2.0e6, 3.5e6);
    let precessed = apply_precession(sample, precession);
    let with_zero_nutation = apply_nutation(precessed, zero);
    assert_close(with_zero_nutation, precessed, 1e-9);
  }

  #[test]
  fn single_term_nutation_matches_an_independent_matrix() {
    let node = 125.04452222_f64.to_radians();
    let scale = PI / (180.0 * 3600.0 * 10000.0);
    let delta_psi = -171996.0 * node.sin() * scale;
    let delta_epsilon = 92025.0 * node.cos() * scale;
    let mean = 23.439291_f64.to_radians();
    let angles = nutation_angles(0.0, 1, 0.0, 0.0).unwrap();
    assert!((angles.delta_psi - delta_psi).abs() < 1e-18);
    assert!((angles.delta_epsilon - delta_epsilon).abs() < 1e-18);
    assert!((angles.mean_obliquity - mean).abs() < 1e-15);
    assert!((angles.obliquity - (mean + delta_epsilon)).abs() < 1e-18);
    assert!(
      (angles.equation_of_equinoxes - delta_psi * angles.obliquity.cos()).abs()
        < 1e-18
    );

    let later = nutation_angles(0.2, 1, 0.0, 0.0).unwrap();
    let vector = Vector3::new(6.0e6, -2.0e6, 3.0e6);
    let expected = nutation_matrix(later).apply(vector);
    assert_close(apply_nutation(vector, later), expected, 1e-8);
  }

  #[test]
  fn polar_motion_of_zero_angles_leaves_a_vector_unchanged() {
    let around_z = Vector3::new(0.2, -0.5, 0.8);
    assert_close(apply_polar_motion(around_z, 0.0, 0.0), around_z, 1e-15);
    assert_close(
      apply_polar_motion(Vector3::new(0.0, 0.0, 1.0), 0.0, 0.0),
      Vector3::new(0.0, 0.0, 1.0),
      1e-15,
    );
  }

  #[test]
  fn fixed_particle_has_inertial_velocity_omega_cross_r() {
    let theta = 0.7;
    let omega = crate::EARTH_ROTATION_RATE_IERS;
    let inertial_position = Vector3::new(7.0e6, -1.2e6, 3.4e6);
    let inertial_velocity = Vector3::new(
      -omega * inertial_position.y,
      omega * inertial_position.x,
      0.0,
    );
    let fixed = tod_to_pseudo_earth_fixed(
      CartesianState {
        position: inertial_position,
        velocity: inertial_velocity,
      },
      theta,
      omega,
    );
    assert!(fixed.velocity.norm() < 1e-7);
    let rotating_position = rotate_z(inertial_position, theta);
    let transported = rotate_z(inertial_velocity, theta)
      .sub(Vector3::new(0.0, 0.0, omega).cross(rotating_position));
    assert_close(fixed.velocity, transported, 1e-7);
    let recovered = pseudo_earth_fixed_to_tod(
      CartesianState {
        position: rotating_position,
        velocity: Vector3::zero(),
      },
      theta,
      omega,
    );
    assert_close(recovered.velocity, inertial_velocity, 1e-7);
    assert_close(recovered.position, inertial_position, 1e-6);
  }

  #[test]
  fn four_and_full_nutation_series_are_available() {
    let four = nutation_angles(0.0, IAU1980_FOUR_TERM_COUNT, 0.0, 0.0).unwrap();
    let full = nutation_angles(0.0, IAU1980_TERM_COUNT, 0.0, 0.0).unwrap();
    assert!((four.delta_psi - (-6.799710358613798e-5)).abs() < 1e-16);
    assert!((four.delta_epsilon - (-2.7958578302496743e-5)).abs() < 1e-16);
    assert!((full.delta_psi - (-6.750247617818146e-5)).abs() < 1e-16);
    assert!((full.delta_epsilon - (-2.7992212382481992e-5)).abs() < 1e-16);
    assert!((four.delta_psi - full.delta_psi).abs() > 1e-8);
    let quarter = precession_angles(0.25);
    assert!((quarter.zeta - 0.0027953080518643577).abs() < 1e-15);
    assert!((quarter.theta - 0.002429160916255089).abs() < 1e-15);
    assert!((quarter.z - 0.0027955482925725353).abs() < 1e-15);
  }

  #[test]
  fn nutation_term_count_outside_the_series_is_rejected() {
    assert_eq!(
      nutation_angles(0.0, 107, 0.0, 0.0),
      Err(NUTATION_TERM_ERROR)
    );
  }

  #[test]
  fn geodetic_pole_is_rejected() {
    let pole = Vector3::new(0.0, 0.0, EGM96_EQUATORIAL_RADIUS_METERS);
    assert_eq!(
      rectangular_to_geodetic(
        pole,
        EGM96_EQUATORIAL_RADIUS_METERS,
        EGM96_FLATTENING
      ),
      Err(GEODETIC_POLE_ERROR)
    );
  }

  #[test]
  fn gcrf_matches_j2000_when_corrections_vanish() {
    let mut orientation = quarter_century();
    orientation.nutation_terms = IAU1980_TERM_COUNT;
    orientation.delta_psi_correction = 0.0;
    orientation.delta_epsilon_correction = 0.0;
    let state = sample_state();
    let gcrf = j2000_to_gcrf(state, orientation).unwrap();
    assert_close(gcrf.position, state.position, 1e-6);
    assert_close(gcrf.velocity, state.velocity, 1e-9);
    orientation.delta_psi_correction = 1.5e-8;
    orientation.delta_epsilon_correction = -2.0e-8;
    let corrected = j2000_to_gcrf(state, orientation).unwrap();
    assert_close(
      corrected.position,
      Vector3::new(
        6_999_999.993610682,
        -1_400_000.1406044813,
        2_199_999.930854061,
      ),
      1e-4,
    );
    assert_close(
      corrected.velocity,
      Vector3::new(-99.99989531889975, 7_499.999997380128, 200.00015058561735),
      1e-7,
    );
    let back = gcrf_to_j2000(corrected, orientation).unwrap();
    assert_close(back.position, state.position, 1e-5);
    assert_close(back.velocity, state.velocity, 1e-8);
  }

  #[test]
  fn earth_fixed_chain_matches_an_independent_reduction() {
    let orientation = quarter_century();
    let state = sample_state();
    let itrf = j2000_to_itrf(state, orientation).unwrap();
    assert_close(
      itrf.position,
      Vector3::new(
        2_617_200.4074061518,
        6_637_106.89684252,
        2_213_385.205371746,
      ),
      1e-4,
    );
    assert_close(
      itrf.velocity,
      Vector3::new(-6_915.166561825506, 1_039.0540516172082, 199.7229987972804),
      1e-6,
    );
    let back = itrf_to_j2000(itrf, orientation).unwrap();
    assert_close(back.position, state.position, 1e-4);
    assert_close(back.velocity, state.velocity, 1e-7);
  }

  #[test]
  fn teme_rotates_velocity_without_the_transport_term() {
    let mut orientation = EarthOrientation::default();
    orientation.julian_centuries_tt = 0.2;
    orientation.nutation_terms = IAU1980_FOUR_TERM_COUNT;
    let state = sample_state();
    let teme = j2000_to_teme(state, orientation).unwrap();
    assert_close(
      teme.position,
      Vector3::new(
        7_001_973.6567586325,
        -1_368_669.4485664705,
        2_213_393.0628378936,
      ),
      1e-4,
    );
    assert_close(
      teme.velocity,
      Vector3::new(-133.92558976836887, 7_499.478472799723, 199.71622973288095),
      1e-6,
    );
    assert!((teme.velocity.norm() - state.velocity.norm()).abs() < 1e-7);
    let back = teme_to_j2000(teme, orientation).unwrap();
    assert_close(back.position, state.position, 1e-4);
    assert_close(back.velocity, state.velocity, 1e-7);
  }

  #[test]
  fn older_iau_rotation_rate_remains_available() {
    let iau = earth_rotation_rate(0.0, crate::EARTH_ROTATION_RATE_IAU_1980);
    let iers = earth_rotation_rate(0.0, crate::EARTH_ROTATION_RATE_IERS);
    assert!((iau - crate::EARTH_ROTATION_RATE_IAU_1980).abs() < 1e-20);
    assert!((iers - iau).abs() > 1e-12);
    let slowed = earth_rotation_rate(864.0, crate::EARTH_ROTATION_RATE_IERS);
    assert!((slowed - crate::EARTH_ROTATION_RATE_IERS * 0.99).abs() < 1e-16);
  }

  struct Matrix {
    rows: [[f64; 3]; 3],
  }

  impl Matrix {
    fn apply(self, vector: Vector3) -> Vector3 {
      let row = |index: usize| {
        self.rows[index][0] * vector.x
          + self.rows[index][1] * vector.y
          + self.rows[index][2] * vector.z
      };
      Vector3::new(row(0), row(1), row(2))
    }

    fn mul(self, right: Self) -> Self {
      let mut rows = [[0.0; 3]; 3];
      for i in 0..3 {
        for j in 0..3 {
          rows[i][j] = self.rows[i][0] * right.rows[0][j]
            + self.rows[i][1] * right.rows[1][j]
            + self.rows[i][2] * right.rows[2][j];
        }
      }
      Self { rows }
    }
  }

  fn rotation_x(angle: f64) -> Matrix {
    let cosine = angle.cos();
    let sine = angle.sin();
    Matrix {
      rows: [[1.0, 0.0, 0.0], [0.0, cosine, sine], [0.0, -sine, cosine]],
    }
  }

  fn rotation_z(angle: f64) -> Matrix {
    let cosine = angle.cos();
    let sine = angle.sin();
    Matrix {
      rows: [[cosine, sine, 0.0], [-sine, cosine, 0.0], [0.0, 0.0, 1.0]],
    }
  }

  fn nutation_matrix(angles: NutationAngles) -> Matrix {
    rotation_x(-angles.obliquity)
      .mul(rotation_z(-angles.delta_psi))
      .mul(rotation_x(angles.mean_obliquity))
  }
}
