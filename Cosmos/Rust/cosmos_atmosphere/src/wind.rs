//! Mean wind, discrete gusts and continuous turbulence.
//!
//! Derivation: `documents/derivations/WindAndFlightCondition.md`, sections 3 to
//! 5. Local axes are east, north, up. A wind is named by the direction it comes
//! from, clockwise from north. Random numbers are arguments, so a trajectory is
//! a function of its inputs.
//! C++ twin, host and device: `Atmosphere/Wind.h`.

// `!(x > 0)` also refuses a value that is not a number.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use crate::planet::{east_north_up, GeodeticPosition};
use cosmos_numerical::field::RealField;
use cosmos_numerical::interpolation::fixed_table::FixedTable;
use cosmos_numerical::interpolation::knots::TableError;
use cosmos_numerical::linear_algebra::fixed_size::{
  matrix_vector_product, norm, transpose_vector_product, Matrix3, Vector3};
use cosmos_numerical::random::RandomStream;

/// Capacity of a table over altitude.
pub const MAXIMUM_WIND_ALTITUDES: usize = 32;
/// Von Karman's constant. NASA/TM-2008-215633 Eqs. (2.8), (2.119).
pub const VON_KARMAN_CONSTANT: f64 = 0.4;
/// Height of NASA's reference wind, 60 ft, m. NASA/TM-2008-215633 Eq. (2.1).
pub const REFERENCE_WIND_HEIGHT: f64 = 18.3;
/// The least peak wind at the reference height for which both of NASA's laws
/// for the ground wind at Kennedy Space Center hold, m/s. NASA/TM-2008-215633,
/// p. 2-23, for the gust factor; p. 2-6 lets the peak wind go down to 2 m/s.
pub const LEAST_KENNEDY_PEAK_WIND: f64 = 4.0;
/// Peak wind at the reference height for launch at Kennedy Space Center, m/s:
/// the 99th percentile in the windiest hour of the windiest month.
/// SLS-SPEC-159 revision I, p. 60.
pub const KENNEDY_LAUNCH_PEAK_WIND: f64 = 17.7;
/// Height up to which the law of the surface layer holds, m.
/// NASA/TM-2008-215633, p. 2-138, for Florida; an estimate elsewhere.
pub const SURFACE_LAYER_TOP: f64 = 150.0;
/// Height up to which the wind then stays the same, m. Source as above.
pub const CONSTANT_WIND_TOP: f64 = 300.0;
/// A normal number exceeds this many standard deviations, in either sense, once
/// in a hundred times.
pub const ONE_PERCENT_RISK_QUANTILE: f64 = 2.5758293035489004;
/// Height below which turbulence feels the ground, 1000 ft, m.
/// NASA/TM-2008-215633, p. 2-109.
pub const BOUNDARY_LAYER_TOP: f64 = 304.8;

const METRES_PER_KILOMETRE: f64 = 1000.0;

/// Altitude in km and the wind speeds in m/s at Kennedy Space Center that are
/// not exceeded 50, 75, 90, 95 and 99 percent of the time in the windiest
/// month. NASA/TM-2008-215633, Table 2-72, p. 2-123.
const KENNEDY_WIND_ENVELOPE: [(f64, [f64; 5]); 13] = [
  (1.0, [8.0, 13.0, 16.0, 19.0, 24.0]),
  (6.0, [23.0, 31.0, 39.0, 44.0, 52.0]),
  (11.0, [43.0, 55.0, 66.0, 73.0, 88.0]),
  (12.0, [45.0, 57.0, 68.0, 75.0, 92.0]),
  (13.0, [43.0, 56.0, 67.0, 74.0, 86.0]),
  (20.0, [7.0, 12.0, 17.0, 20.0, 25.0]),
  (23.0, [7.0, 12.0, 17.0, 20.0, 25.0]),
  (40.0, [43.0, 57.0, 70.0, 78.0, 88.0]),
  (50.0, [75.0, 83.0, 91.0, 95.0, 104.0]),
  (58.0, [85.0, 96.0, 106.0, 112.0, 123.0]),
  (60.0, [85.0, 96.0, 106.0, 112.0, 123.0]),
  (75.0, [15.0, 22.0, 28.0, 30.0, 37.0]),
  (80.0, [15.0, 22.0, 28.0, 30.0, 37.0]),
];

/// Altitude above the MOLA areoid in km, eastward and northward wind in m/s, of
/// the reference run of Mars-GRAM 2010. NASA/TM-2014-217499, Appendix C,
/// pp. 39-46.
const MARS_GRAM_2010_WIND: [(f64, f64, f64); 19] = [
  (0.0, 2.8, -7.9),
  (5.0, 2.5, 3.0),
  (10.0, -16.4, 9.5),
  (15.0, -19.7, 10.8),
  (20.0, -30.6, 8.2),
  (25.0, -42.1, 9.5),
  (30.0, -60.3, -4.5),
  (35.0, -84.4, -14.5),
  (40.0, -89.0, -9.0),
  (45.0, -86.7, -12.8),
  (50.0, -86.4, 12.2),
  (55.0, -68.2, -1.9),
  (60.0, -45.7, -12.5),
  (65.0, -29.4, -23.0),
  (70.0, -48.9, -39.0),
  (75.0, -47.9, -19.0),
  (80.0, -10.7, -10.3),
  (85.0, 7.9, -7.9),
  (90.0, 8.6, -12.5),
];

/// Altitude in km; horizontal and vertical standard deviation in m/s of light,
/// moderate and severe turbulence; horizontal and vertical scale length in km.
///
/// NASA TM-4168, pp. 26, 27, and for light turbulence NASA/TM-2008-215633,
/// Table 2-71, p. 2-117, whose altitudes from 16 to 90 km are misprinted. At 1
/// and 2 km that table has 5.70, 4.67 and 5.80, 4.75 m/s for severe turbulence.
/// The values here are those of TM-4168, which the gusts of SLS-SPEC-159
/// confirm.
#[allow(clippy::type_complexity)]
const TURBULENCE_ALOFT: [(f64, [[f64; 2]; 3], [f64; 2]); 31] = [
  (1.0, [[0.17, 0.14], [1.65, 1.36], [3.90, 3.21]], [0.832, 0.624]),
  (2.0, [[0.17, 0.14], [1.65, 1.43], [4.35, 3.78]], [0.902, 0.831]),
  (4.0, [[0.20, 0.17], [2.04, 1.68], [6.24, 5.13]], [1.04, 0.972]),
  (6.0, [[0.21, 0.17], [2.13, 1.69], [7.16, 5.69]], [1.04, 1.01]),
  (8.0, [[0.22, 0.17], [2.15, 1.69], [7.59, 5.98]], [1.04, 0.98]),
  (10.0, [[0.22, 0.17], [2.23, 1.73], [7.72, 6.00]], [1.23, 1.10]),
  (12.0, [[0.25, 0.18], [2.47, 1.79], [7.89, 5.71]], [1.80, 1.54]),
  (14.0, [[0.26, 0.19], [2.62, 1.91], [6.93, 5.05]], [2.82, 2.12]),
  (16.0, [[0.24, 0.21], [2.44, 2.10], [5.00, 4.31]], [3.40, 2.60]),
  (18.0, [[0.22, 0.21], [2.21, 2.07], [4.07, 3.81]], [5.00, 3.34]),
  (20.0, [[0.23, 0.20], [2.26, 1.99], [3.85, 3.38]], [8.64, 4.41]),
  (25.0, [[0.27, 0.21], [2.71, 2.09], [4.34, 3.34]], [12.0, 6.56]),
  (30.0, [[0.37, 0.24], [3.73, 2.39], [5.60, 3.59]], [28.6, 8.88]),
  (35.0, [[0.46, 0.26], [4.59, 2.58], [6.89, 3.87]], [35.4, 8.33]),
  (40.0, [[0.53, 0.29], [5.26, 2.87], [7.89, 4.30]], [42.6, 6.20]),
  (45.0, [[0.62, 0.33], [6.22, 3.25], [9.33, 4.88]], [50.1, 5.20]),
  (50.0, [[0.73, 0.42], [7.27, 4.21], [10.90, 6.31]], [57.9, 5.30]),
  (55.0, [[0.87, 0.44], [8.70, 4.40], [13.06, 6.60]], [66.0, 6.00]),
  (60.0, [[1.01, 0.44], [10.1, 4.42], [15.1, 6.63]], [74.4, 6.80]),
  (65.0, [[1.13, 0.41], [11.3, 4.05], [16.9, 6.00]], [83.2, 7.50]),
  (70.0, [[1.59, 0.50], [15.9, 5.04], [23.8, 7.50]], [92.3, 8.20]),
  (75.0, [[1.92, 0.63], [19.2, 6.30], [28.7, 9.50]], [102.0, 9.00]),
  (80.0, [[2.26, 0.83], [22.6, 8.30], [33.8, 12.4]], [111.0, 9.70]),
  (85.0, [[2.73, 1.03], [27.3, 10.3], [40.9, 15.4]], [121.0, 10.4]),
  (90.0, [[3.32, 1.18], [33.2, 11.8], [49.8, 17.7]], [132.0, 11.2]),
  (100.0, [[3.56, 1.14], [35.6, 11.4], [53.3, 17.1]], [153.0, 12.7]),
  (120.0, [[4.23, 1.07], [42.3, 10.7], [63.4, 16.0]], [200.0, 15.8]),
  (140.0, [[4.43, 1.08], [44.3, 10.8], [66.4, 16.1]], [232.0, 17.6]),
  (160.0, [[4.82, 1.17], [48.2, 11.7], [72.2, 17.6]], [270.0, 20.0]),
  (180.0, [[4.89, 1.18], [48.9, 11.8], [73.3, 17.8]], [300.0, 22.2]),
  (200.0, [[4.95, 1.20], [49.5, 12.0], [74.2, 18.1]], [300.0, 24.3]),
];
const _: () = assert!(TURBULENCE_ALOFT.len() < MAXIMUM_WIND_ALTITUDES);

/// Standard deviations at 18.3 m along the mean wind, across it and up, over
/// the friction velocity. NASA/TM-2008-215633 Eqs. (2.116) to (2.118).
const SURFACE_DEVIATION_RATIOS: [f64; 3] = [2.5, 1.91, 1.41];
/// Scale lengths at 18.3 m on the same axes, m. Ibid., Eq. (2.115).
const SURFACE_SCALE_LENGTHS: [f64; 3] = [31.5, 18.4, 10.0];
/// Scale length at 304.8 m on every axis, m. Ibid., p. 2-111.
const BOUNDARY_LAYER_TOP_SCALE_LENGTH: f64 = 190.0;
/// Standard deviation at 304.8 m on every axis in light, moderate and severe
/// turbulence, m/s.
///
/// Severe: NASA/TM-2008-215633, Table 2-70, p. 2-116. Moderate: linear between
/// 1.25 m/s at the ground and 1.65 m/s at 1 km, NASA TM-4168, p. 26. Light is
/// an estimate, a tenth of moderate, the ratio at every altitude of the table.
const BOUNDARY_LAYER_TOP_DEVIATIONS: [f64; 3] = [0.137, 1.37, 3.95];

/// Terms after the first in the series of `lower_incomplete_gammas`. The next
/// one is 2e-18 of the sum.
const GAMMA_SERIES_TERMS: usize = 16;

/// A wind, a gust or turbulence that cannot be built.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WindError
{
  /// None, more than `MAXIMUM_WIND_ALTITUDES`, or not as many values as
  /// altitudes.
  AltitudeCountOutOfRange,
  /// Altitudes are not finite or do not increase.
  AltitudesNotIncreasing,
  /// A speed is negative, or a speed or velocity is not finite.
  SpeedOutOfRange,
  /// Not within one turn either way. A larger number is in degrees.
  DirectionOutOfRange,
  /// Not in (0, reference height), or the reference height is not finite.
  RoughnessLengthOutOfRange,
  /// The peak wind is below `LEAST_KENNEDY_PEAK_WIND`, or not finite.
  PeakWindOutOfRange,
  /// The ground is not finite, or its height of `CONSTANT_WIND_TOP` is not
  /// below the first altitude of the table.
  GroundAltitudeOutOfRange,
  /// The start is not finite, the edge not positive or the plateau negative.
  GustLengthOutOfRange,
  /// Negative or not finite.
  StandardDeviationOutOfRange,
  /// Not positive or not finite.
  ScaleLengthOutOfRange,
  /// Not positive or not finite.
  FrictionVelocityOutOfRange,
}

fn is_a_speed<T: RealField>(speed: T) -> bool
{
  speed >= T::zero() && speed.is_finite()
}

fn is_a_length<T: RealField>(length: T) -> bool
{
  length > T::zero() && length.is_finite()
}

fn metres<T: RealField>(kilometres: f64) -> T
{
  T::from_f64(kilometres * METRES_PER_KILOMETRE)
}

fn table<T: RealField>(altitudes: &[T], values: &[T])
  -> Result<FixedTable<T, MAXIMUM_WIND_ALTITUDES>, WindError>
{
  FixedTable::new(altitudes, values).map_err(|error| match error
  {
    TableError::TooFewKnots { .. } | TableError::TooManyKnots { .. }
      | TableError::LengthMismatch { .. } => WindError::AltitudeCountOutOfRange,
    _ => WindError::AltitudesNotIncreasing,
  })
}

// ---------------------------------------------------------------------------
// The mean wind.
// ---------------------------------------------------------------------------

/// The mean wind at one place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HorizontalWind<T: RealField>
{
  /// m/s.
  pub speed: T,
  /// Where the wind comes from, rad, clockwise from north: 3 pi / 2 for a west
  /// wind.
  pub direction: T,
}

impl<T: RealField> HorizontalWind<T>
{
  /// From the velocity of the air toward the east and toward the north, m/s.
  /// The direction lies in [-pi, pi]. In a calm it is 0.
  pub fn from_velocity(east: T, north: T) -> Self
  {
    let zero = T::zero();
    let speed = (east * east + north * north).square_root();
    let direction =
      if speed == zero { zero } else { (-east).arctangent_2(-north) };
    Self { speed, direction }
  }

  /// The velocity of the air over the turning planet, m/s: east, north, up.
  /// Zipfel p. 466, in other axes.
  pub fn velocity(&self) -> Vector3<T>
  {
    [
      -self.speed * self.direction.sine(),
      -self.speed * self.direction.cosine(),
      T::zero(),
    ]
  }
}

/// Components in the frame of the position from those in local axes, east,
/// north, up. For a position in inertial components they are inertial.
pub fn local_to_inertial<T: RealField>(
  geodetic: &GeodeticPosition<T>,
  local: &Vector3<T>) -> Vector3<T>
{
  transpose_vector_product(&east_north_up(geodetic), local)
}

/// Rows are unit vectors in local axes: the way the wind blows, horizontally
/// across it, and up. A right-handed set.
pub fn wind_axes<T: RealField>(direction: T) -> Matrix3<T>
{
  let zero = T::zero();
  let sine = direction.sine();
  let cosine = direction.cosine();
  [
    [-sine, -cosine, zero],
    [cosine, -sine, zero],
    [zero, zero, T::one()],
  ]
}

/// The mean wind near flat ground of uniform roughness in a strong wind: a
/// logarithm of height. NASA/TM-2008-215633 Eq. (2.119) is this law at 18.3 m.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogarithmicSurfaceLayer<T: RealField>
{
  /// Friction velocity over von Karman's constant, m/s.
  velocity_scale: T,
  /// m.
  roughness_length: T,
}

impl<T: RealField> LogarithmicSurfaceLayer<T>
{
  /// From a mean speed in m/s at a height in m, and the roughness length in m:
  /// 1e-4 to 1e-3 for sand, 1e-3 to 1e-2 for mown grass, 0.1 to 0.3 for
  /// palmetto (NASA/TM-2008-215633, Table 2-21, p. 2-19); 0.01 on Mars
  /// (NASA/TM-2014-217499, p. 6).
  pub fn new(
    reference_speed: T,
    reference_height: T,
    roughness_length: T) -> Result<Self, WindError>
  {
    if !is_a_speed(reference_speed)
    {
      return Err(WindError::SpeedOutOfRange);
    }
    if !(roughness_length > T::zero() && roughness_length < reference_height
      && reference_height.is_finite())
    {
      return Err(WindError::RoughnessLengthOutOfRange);
    }
    Ok(Self {
      velocity_scale: reference_speed
        / (reference_height / roughness_length).natural_logarithm(),
      roughness_length,
    })
  }

  /// m/s at a height in m; zero at the roughness length and below it.
  pub fn mean_speed(&self, height: T) -> T
  {
    if height <= self.roughness_length
    {
      return T::zero();
    }
    self.velocity_scale * (height / self.roughness_length).natural_logarithm()
  }

  /// The square root of the stress at the ground over the density, m/s.
  pub fn friction_velocity(&self) -> T
  {
    T::from_f64(VON_KARMAN_CONSTANT) * self.velocity_scale
  }
}

/// The ground wind at Kennedy Space Center as powers of height, from 10 to
/// 270 m. NASA/TM-2008-215633 Eqs. (2.1), (2.2), (2.16) to (2.18);
/// SLS-SPEC-159 revision I, pp. 56, 57.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KennedySurfaceWind<T: RealField>
{
  /// At 18.3 m, m/s.
  reference_peak_speed: T,
  peak_power: T,
  gust_power: T,
  gust_divisor: T,
}

impl<T: RealField> KennedySurfaceWind<T>
{
  /// From the hourly peak wind at 18.3 m, m/s. The peak grows with height as
  /// strongly as in the mean of the observations plus three deviations.
  pub fn new(reference_peak_speed: T) -> Result<Self, WindError>
  {
    if !(reference_peak_speed >= T::from_f64(LEAST_KENNEDY_PEAK_WIND)
      && reference_peak_speed.is_finite())
    {
      return Err(WindError::PeakWindOutOfRange);
    }
    let decay = (T::from_f64(-0.2) * reference_peak_speed).exponential();
    Ok(Self {
      reference_peak_speed,
      peak_power: T::from_f64(1.6)
        * reference_peak_speed.power(T::from_f64(-0.75)),
      gust_power: T::from_f64(0.283) - T::from_f64(0.435) * decay,
      gust_divisor: T::from_f64(1.98) - T::from_f64(1.887) * decay,
    })
  }

  /// Hourly peak wind in m/s at a height in m; zero at the ground and below.
  pub fn peak_speed(&self, height: T) -> T
  {
    if height <= T::zero()
    {
      return T::zero();
    }
    self.reference_peak_speed
      * (height / T::from_f64(REFERENCE_WIND_HEIGHT)).power(self.peak_power)
  }

  /// Peak wind over the mean of ten minutes, at a height above zero in m.
  pub fn gust_factor(&self, height: T) -> T
  {
    T::one()
      + (T::from_f64(REFERENCE_WIND_HEIGHT) / height).power(self.gust_power)
        / self.gust_divisor
  }

  /// Mean wind over ten minutes in m/s at a height in m. Turbulence adds to
  /// this one: the peak wind has it already.
  pub fn mean_speed(&self, height: T) -> T
  {
    if height <= T::zero()
    {
      return T::zero();
    }
    self.peak_speed(height) / self.gust_factor(height)
  }
}

/// How the mean wind grows with height above the ground.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SurfaceLayer<T: RealField>
{
  Logarithmic(LogarithmicSurfaceLayer<T>),
  Kennedy(KennedySurfaceWind<T>),
}

impl<T: RealField> SurfaceLayer<T>
{
  /// m/s at a height in m.
  pub fn mean_speed(&self, height: T) -> T
  {
    match self
    {
      Self::Logarithmic(layer) => layer.mean_speed(height),
      Self::Kennedy(wind) => wind.mean_speed(height),
    }
  }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Ground<T: RealField>
{
  altitude: T,
  layer: SurfaceLayer<T>,
}

/// The mean wind over altitude: speed and direction, linear between the
/// altitudes of a table and constant beyond them, with or without a surface
/// layer below. Plain data of fixed size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindProfile<T: RealField>
{
  speed: FixedTable<T, MAXIMUM_WIND_ALTITUDES>,
  /// Goes on past a full turn where that is the short way.
  direction: FixedTable<T, MAXIMUM_WIND_ALTITUDES>,
  ground: Option<Ground<T>>,
}

impl<T: RealField> WindProfile<T>
{
  /// Speeds in m/s and directions in rad, clockwise from north, that the wind
  /// comes from, at increasing altitudes in m. Between two altitudes the wind
  /// turns the short way.
  pub fn new(
    altitudes: &[T],
    speeds: &[T],
    directions: &[T]) -> Result<Self, WindError>
  {
    let turn = T::from_f64(2.0) * T::pi();
    if !speeds.iter().all(|speed| is_a_speed(*speed))
    {
      return Err(WindError::SpeedOutOfRange);
    }
    if !directions.iter()
      .all(|direction| direction.absolute_value() <= turn)
    {
      return Err(WindError::DirectionOutOfRange);
    }
    let speed = table(altitudes, speeds)?;
    // Refuses a wrong count before the copy below needs a right one.
    table(altitudes, directions)?;
    let mut continued = [T::zero(); MAXIMUM_WIND_ALTITUDES];
    let continued = &mut continued[..directions.len()];
    continued.copy_from_slice(directions);
    for i in 1..directions.len()
    {
      let change = directions[i] - directions[i - 1];
      let turns = (change / turn + T::from_f64(0.5)).floor();
      continued[i] = continued[i - 1] + (change - turn * turns);
    }
    let direction = table(altitudes, continued)?;
    Ok(Self { speed, direction, ground: None })
  }

  /// From the velocity of the air toward the east and toward the north, m/s, at
  /// increasing altitudes in m.
  pub fn from_velocities(
    altitudes: &[T],
    east: &[T],
    north: &[T]) -> Result<Self, WindError>
  {
    let count = altitudes.len();
    if count > MAXIMUM_WIND_ALTITUDES || east.len() != count
      || north.len() != count
    {
      return Err(WindError::AltitudeCountOutOfRange);
    }
    let mut speeds = [T::zero(); MAXIMUM_WIND_ALTITUDES];
    let mut directions = [T::zero(); MAXIMUM_WIND_ALTITUDES];
    for i in 0..count
    {
      let wind = HorizontalWind::from_velocity(east[i], north[i]);
      speeds[i] = wind.speed;
      directions[i] = wind.direction;
    }
    Self::new(altitudes, &speeds[..count], &directions[..count])
  }

  /// The same profile over ground at an altitude in m.
  ///
  /// Up to 150 m above the ground the surface layer gives the speed. It stays
  /// the same up to 300 m and then goes linearly to the first entry of the
  /// table, whose direction holds from there down. NASA/TM-2008-215633,
  /// p. 2-138.
  pub fn with_surface_layer(
    &self,
    ground_altitude: T,
    layer: SurfaceLayer<T>) -> Result<Self, WindError>
  {
    let height_of_table = self.speed.abscissae()[0] - ground_altitude;
    if !(height_of_table > T::from_f64(CONSTANT_WIND_TOP)
      && height_of_table.is_finite())
    {
      return Err(WindError::GroundAltitudeOutOfRange);
    }
    Ok(Self {
      ground: Some(Ground { altitude: ground_altitude, layer }), ..*self })
  }

  /// The last altitude of the table, m. The wind above it is a guess.
  pub fn last_altitude(&self) -> T
  {
    self.speed.abscissae()[self.speed.count() - 1]
  }

  /// The mean wind at an altitude in m, for every altitude.
  pub fn wind_at(&self, altitude: T) -> HorizontalWind<T>
  {
    let table = HorizontalWind {
      speed: self.speed.value(altitude),
      direction: self.direction.value(altitude),
    };
    let first_altitude = self.speed.abscissae()[0];
    match self.ground
    {
      Some(ground) if !(altitude >= first_altitude) =>
      {
        let height = altitude - ground.altitude;
        let near_ground = ground.layer
          .mean_speed(height.minimum(T::from_f64(SURFACE_LAYER_TOP)));
        let blend_start = T::from_f64(CONSTANT_WIND_TOP);
        let fraction = ((height - blend_start)
          / (first_altitude - ground.altitude - blend_start))
          .maximum(T::zero());
        HorizontalWind {
          speed: near_ground + fraction * (table.speed - near_ground),
          direction: table.direction,
        }
      }
      _ => table,
    }
  }
}

/// How much of the time the wind at one altitude is not above an envelope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindPercentile
{
  Fifty,
  SeventyFive,
  Ninety,
  NinetyFive,
  NinetyNine,
}

/// NASA's envelope of wind speeds over Kennedy Space Center from 1 to 80 km,
/// with one direction in rad for all of it.
///
/// Each speed belongs to the windiest month at its altitude, so no day has the
/// whole profile. The source gives no direction. Strong winds there are mostly
/// westerly (NASA TM-4511, p. 2-47).
pub fn kennedy_wind_envelope<T: RealField>(
  percentile: WindPercentile,
  direction: T) -> Result<WindProfile<T>, WindError>
{
  WindProfile::new(
    &KENNEDY_WIND_ENVELOPE.map(|(altitude, _)| metres(altitude)),
    &KENNEDY_WIND_ENVELOPE
      .map(|(_, speeds)| T::from_f64(speeds[percentile as usize])),
    &[direction; KENNEDY_WIND_ENVELOPE.len()])
}

/// The envelope aloft, joined to the mean wind near the ground at an altitude
/// in m that goes with the greatest peak wind allowed for launch.
pub fn kennedy_launch_wind<T: RealField>(
  percentile: WindPercentile,
  direction: T,
  ground_altitude: T) -> Result<WindProfile<T>, WindError>
{
  let surface_wind =
    KennedySurfaceWind::new(T::from_f64(KENNEDY_LAUNCH_PEAK_WIND))?;
  kennedy_wind_envelope(percentile, direction)?
    .with_surface_layer(ground_altitude, SurfaceLayer::Kennedy(surface_wind))
}

/// The mean wind that Mars-GRAM 2010 computes near the site of Viking 1, 0 to
/// 90 km above the areoid, at solar longitude 97 degrees in the late afternoon.
///
/// One output of a model, not a percentile: an example of the size of the wind,
/// not a design case. `mars::insight_design_wind` has bounds.
pub fn mars_gram_2010_wind<T: RealField>() -> WindProfile<T>
{
  WindProfile::from_velocities(
    &MARS_GRAM_2010_WIND.map(|(altitude, _, _)| metres(altitude)),
    &MARS_GRAM_2010_WIND.map(|(_, east, _)| T::from_f64(east)),
    &MARS_GRAM_2010_WIND.map(|(_, _, north)| T::from_f64(north)))
    .expect("the published winds form a profile")
}

// ---------------------------------------------------------------------------
// The discrete gust.
// ---------------------------------------------------------------------------

/// A gust that rises and falls as half a cosine wave, with a plateau between.
/// NASA/TM-2008-215633 Eqs. (2.73), (2.77).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OneMinusCosineGust<T: RealField>
{
  /// m/s.
  amplitude: T,
  /// m, as are the two lengths.
  start: T,
  edge_length: T,
  plateau_length: T,
}

impl<T: RealField> OneMinusCosineGust<T>
{
  /// Speed of the plateau in m/s; where the gust starts, the length of each
  /// edge and that of the plateau in m, all along the path. For a vehicle that
  /// climbs steeply they may be altitudes. Without a plateau the edge is the
  /// half-width of the pure one-minus-cosine gust.
  pub fn new(
    amplitude: T,
    start: T,
    edge_length: T,
    plateau_length: T) -> Result<Self, WindError>
  {
    if !is_a_speed(amplitude)
    {
      return Err(WindError::SpeedOutOfRange);
    }
    if !(start.is_finite() && is_a_length(edge_length)
      && plateau_length >= T::zero() && plateau_length.is_finite())
    {
      return Err(WindError::GustLengthOutOfRange);
    }
    Ok(Self { amplitude, start, edge_length, plateau_length })
  }

  /// Where the gust ends, m.
  pub fn end(&self) -> T
  {
    self.start + self.length()
  }

  fn length(&self) -> T
  {
    T::from_f64(2.0) * self.edge_length + self.plateau_length
  }

  /// m/s at a position in m. Its direction is the caller's.
  pub fn speed(&self, position: T) -> T
  {
    let distance = position - self.start;
    let from_nearer_end = distance.minimum(self.length() - distance);
    if from_nearer_end <= T::zero()
    {
      return T::zero();
    }
    if from_nearer_end >= self.edge_length
    {
      return self.amplitude;
    }
    let phase = T::pi() * from_nearer_end / self.edge_length;
    T::from_f64(0.5) * self.amplitude * (T::one() - phase.cosine())
  }
}

/// Speed in m/s of NASA's design gust with one percent risk, for a gust whose
/// base is at a height in m.
///
/// It goes with edges of 30 m and a total length of 60 to 300 m. Together with
/// a design wind shear it is multiplied by 0.85. NASA/TM-2008-215633 Eq.
/// (2.74), pp. 2-77, 2-138.
pub fn design_gust_speed<T: RealField>(height: T) -> T
{
  let low = T::from_f64(6.0);
  let high = T::from_f64(9.0);
  let low_top = T::from_f64(300.0);
  let high_base = T::from_f64(1000.0);
  let fraction = ((height - low_top) / (high_base - low_top))
    .maximum(T::zero()).minimum(T::one());
  low + fraction * (high - low)
}

/// Speed in m/s of the one-minus-cosine gust of a given half-width in m that
/// turbulence exceeds as rarely as a normal number exceeds `quantile`.
///
/// `standard_deviation` in m/s and `scale_length` in m are those of the
/// component along the path. Leahy, "Discrete Gust Model for Launch Vehicle
/// Assessments", 2008.
pub fn gust_speed_in_turbulence<T: RealField>(
  standard_deviation: T,
  scale_length: T,
  half_width: T,
  quantile: T) -> T
{
  // 1 - exp(-2 x) without cancellation.
  let tangent = (half_width / scale_length).hyperbolic_tangent();
  let unexplained = T::from_f64(2.0) * tangent / (T::one() + tangent);
  quantile * standard_deviation * unexplained.square_root()
}

// ---------------------------------------------------------------------------
// Continuous turbulence.
// ---------------------------------------------------------------------------

/// The lower incomplete gamma functions of orders 1, 2 and 3, the integrals of
/// t^(n - 1) exp(-t) from 0 to x, for x > 0 without cancellation.
fn lower_incomplete_gammas<T: RealField>(x: T) -> [T; 3]
{
  let two = T::from_f64(2.0);
  let decay = (-x).exponential();
  // In this order a huge x gives zero, not infinity times zero.
  let linear = x * decay;
  let quadratic = x * linear;
  let third = if x > T::one()
  {
    two - (quadratic + two * linear + two * decay)
  }
  else
  {
    let mut term = T::one() / T::from_f64(3.0);
    let mut sum = term;
    for k in 1..=GAMMA_SERIES_TERMS
    {
      term = term * x / T::from_f64((3 + k) as f64);
      sum = sum + term;
    }
    x * quadratic * sum
  };
  let second = T::from_f64(0.5) * (third + quadratic);
  [second + linear, second, third]
}

/// One axis over a path of `a` scale lengths. The states change by
/// [[decay, 0], [coupling, decay]] and by [[l11, 0], [l21, l22]] times two
/// normal numbers.
struct AxisStep<T: RealField>
{
  decay: T,
  coupling: T,
  l11: T,
  l21: T,
  l22: T,
}

impl<T: RealField> AxisStep<T>
{
  fn new(a: T) -> Self
  {
    let zero = T::zero();
    if a == zero
    {
      return Self {
        decay: T::one(), coupling: zero, l11: zero, l21: zero, l22: zero };
    }
    let [first, second, third] = lower_incomplete_gammas(T::from_f64(2.0) * a);
    let l11 = first.square_root();
    let l21 = T::from_f64(0.5) * second / l11;
    // Where the cube of a underflows, rounding could leave less than nothing.
    let rest = (T::from_f64(0.25) * third - l21 * l21).maximum(zero);
    let decay = (-a).exponential();
    Self { decay, coupling: a * decay, l11, l21, l22: rest.square_root() }
  }
}

/// Dryden turbulence of unit deviation on three fixed axes, as a Markov
/// process along the path. Section 5.4 of the note.
///
/// Its velocity has the spectra of NASA/TM-2008-215633 Eqs. (2.105), (2.106),
/// p. 2-107, for flight in any direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrydenState<T: RealField>
{
  /// z1: what the turbulence is on each axis for flight along it.
  pub first: Vector3<T>,
  /// z2: `first` smoothed over a scale length.
  pub second: Vector3<T>,
}

impl<T: RealField> DrydenState<T>
{
  /// The state at the start of a flight, from six independent standard normal
  /// numbers, two for each axis in turn.
  pub fn stationary(normals: &[T; 6]) -> Self
  {
    let half = T::from_f64(0.5);
    Self {
      first: [normals[0], normals[2], normals[4]],
      second: [
        half * (normals[0] + normals[1]),
        half * (normals[2] + normals[3]),
        half * (normals[4] + normals[5]),
      ],
    }
  }

  /// The state after a path in m relative to the mean air, not negative, given
  /// the scale length of each axis in m and six fresh normal numbers.
  ///
  /// Exact for every length of path whose ratio to the scale lengths is finite.
  /// A path of zero changes nothing.
  pub fn advanced(
    &self,
    path_length: T,
    scale_lengths: &Vector3<T>,
    normals: &[T; 6]) -> Self
  {
    let mut next = *self;
    for axis in 0..3
    {
      let step = AxisStep::new(path_length / scale_lengths[axis]);
      let [n1, n2] = [normals[2 * axis], normals[2 * axis + 1]];
      next.first[axis] = step.decay * self.first[axis] + step.l11 * n1;
      next.second[axis] = step.coupling * self.first[axis]
        + step.decay * self.second[axis] + step.l21 * n1 + step.l22 * n2;
    }
    next
  }

  /// The velocity of the turbulence on the axes of the state, m/s, given the
  /// standard deviation on each in m/s and the velocity of the vehicle relative
  /// to the mean air, of which only the direction counts.
  ///
  /// The three components are uncorrelated and have the given deviations,
  /// whatever the direction. Section 5.7 of the note.
  pub fn velocity(
    &self,
    relative_velocity: &Vector3<T>,
    standard_deviations: &Vector3<T>) -> Vector3<T>
  {
    let zero = T::zero();
    let root_2 = T::from_f64(2.0).square_root();
    let root_3 = T::from_f64(3.0).square_root();
    let of_first = root_3 / root_2;
    let of_second = (T::one() - root_3) / root_2;
    let speed = norm(relative_velocity);
    let mut across = [zero; 3];
    let mut path_direction = [zero; 3];
    let mut excess_along_path = zero;
    for axis in 0..3
    {
      across[axis] =
        of_first * self.first[axis] + of_second * self.second[axis];
      if speed != zero
      {
        path_direction[axis] = relative_velocity[axis] / speed;
      }
      excess_along_path = excess_along_path
        + path_direction[axis] * (self.first[axis] - across[axis]);
    }
    core::array::from_fn(|axis| standard_deviations[axis]
      * (across[axis] + path_direction[axis] * excess_along_path))
  }
}

/// The six normal numbers of one step of turbulence. A flight takes one step of
/// the stream for its start and one for each path it advances by.
pub fn turbulence_normals<T: RealField>(
  stream: &RandomStream,
  step: u32) -> [T; 6]
{
  let [n0, n1, n2, n3] = stream.standard_normals(step, 0);
  let [n4, n5, _, _] = stream.standard_normals(step, 1);
  [n0, n1, n2, n3, n4, n5]
}

/// How strong and how large the turbulence is, along the mean wind,
/// horizontally across it, and up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrydenParameters<T: RealField>
{
  /// m/s.
  pub standard_deviations: Vector3<T>,
  /// m.
  pub scale_lengths: Vector3<T>,
}

impl<T: RealField> DrydenParameters<T>
{
  /// Deviations in m/s and scale lengths in m. For Mars no measured values were
  /// found, so whoever flies there has to justify them.
  pub fn new(
    standard_deviations: &Vector3<T>,
    scale_lengths: &Vector3<T>) -> Result<Self, WindError>
  {
    if !standard_deviations.iter().all(|deviation| is_a_speed(*deviation))
    {
      return Err(WindError::StandardDeviationOutOfRange);
    }
    if !scale_lengths.iter().all(|length| is_a_length(*length))
    {
      return Err(WindError::ScaleLengthOutOfRange);
    }
    Ok(Self {
      standard_deviations: *standard_deviations,
      scale_lengths: *scale_lengths,
    })
  }
}

/// The velocity of the turbulence in local axes, east, north, up, in m/s.
///
/// `relative_velocity` is that of the vehicle relative to the mean air, in the
/// same axes. The states belong to the axes of `wind_axes`.
pub fn turbulence_velocity<T: RealField>(
  mean_wind: &HorizontalWind<T>,
  parameters: &DrydenParameters<T>,
  state: &DrydenState<T>,
  relative_velocity: &Vector3<T>) -> Vector3<T>
{
  let axes = wind_axes(mean_wind.direction);
  let along_axes = matrix_vector_product(&axes, relative_velocity);
  transpose_vector_product(
    &axes, &state.velocity(&along_axes, &parameters.standard_deviations))
}

/// NASA's classes of turbulence. Each has the mean intensity of the turbulent
/// patches of its class. The calm between them is left out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TurbulenceSeverity
{
  Light,
  Moderate,
  Severe,
}

/// Turbulence in the air of the Earth from the ground to 200 km, over flat
/// country near sea level. Section 5.9 of the note.
///
/// Below 304.8 m the ground rules: powers of height, held below 18.3 m, after
/// NASA/TM-2008-215633, section 2.3.13.2. From 1 km up it is a table of NASA
/// TM-4168, constant beyond 200 km. The library joins the two linearly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EarthTurbulence<T: RealField>
{
  /// At 18.3 m, m/s.
  surface_deviations: Vector3<T>,
  deviation_powers: Vector3<T>,
  scale_length_powers: Vector3<T>,
  /// Horizontal and vertical, m/s over m, from 304.8 m up.
  deviations_aloft: [FixedTable<T, MAXIMUM_WIND_ALTITUDES>; 2],
  /// Horizontal and vertical, m over m, from 304.8 m up.
  scale_lengths_aloft: [FixedTable<T, MAXIMUM_WIND_ALTITUDES>; 2],
}

impl<T: RealField> EarthTurbulence<T>
{
  /// The friction velocity in m/s is that of the mean wind at the ground, see
  /// `LogarithmicSurfaceLayer::friction_velocity`. It must be positive.
  pub fn new(
    severity: TurbulenceSeverity,
    friction_velocity: T) -> Result<Self, WindError>
  {
    if !(friction_velocity > T::zero() && friction_velocity.is_finite())
    {
      return Err(WindError::FrictionVelocityOutOfRange);
    }
    let class = severity as usize;
    let top = T::from_f64(BOUNDARY_LAYER_TOP);
    let top_deviation = T::from_f64(BOUNDARY_LAYER_TOP_DEVIATIONS[class]);
    let top_length = T::from_f64(BOUNDARY_LAYER_TOP_SCALE_LENGTH);
    let height_logarithm =
      (top / T::from_f64(REFERENCE_WIND_HEIGHT)).natural_logarithm();
    let power_between = |low: T, high: T|
      (high / low).natural_logarithm() / height_logarithm;
    let surface_deviations = SURFACE_DEVIATION_RATIOS
      .map(|ratio| T::from_f64(ratio) * friction_velocity);

    let mut heights = [top; MAXIMUM_WIND_ALTITUDES];
    let mut deviations = [[top_deviation; MAXIMUM_WIND_ALTITUDES]; 2];
    let mut lengths = [[top_length; MAXIMUM_WIND_ALTITUDES]; 2];
    let mut count = 1;
    for (altitude, class_deviations, scale_lengths) in TURBULENCE_ALOFT
    {
      heights[count] = metres(altitude);
      for axis in 0..2
      {
        deviations[axis][count] = T::from_f64(class_deviations[class][axis]);
        lengths[axis][count] = metres(scale_lengths[axis]);
      }
      count += 1;
    }
    let aloft = |values: &[T; MAXIMUM_WIND_ALTITUDES]|
      table(&heights[..count], &values[..count]);
    Ok(Self {
      surface_deviations,
      deviation_powers:
        surface_deviations.map(|low| power_between(low, top_deviation)),
      scale_length_powers: SURFACE_SCALE_LENGTHS
        .map(|low| power_between(T::from_f64(low), top_length)),
      deviations_aloft: [aloft(&deviations[0])?, aloft(&deviations[1])?],
      scale_lengths_aloft: [aloft(&lengths[0])?, aloft(&lengths[1])?],
    })
  }

  /// Deviations and scale lengths at a height above the ground in m, for every
  /// height. Height stands for altitude in the tables.
  pub fn parameters_at(&self, height: T) -> DrydenParameters<T>
  {
    if height > T::from_f64(BOUNDARY_LAYER_TOP)
    {
      let on_axes = |tables: &[FixedTable<T, MAXIMUM_WIND_ALTITUDES>; 2]|
      {
        let horizontal = tables[0].value(height);
        [horizontal, horizontal, tables[1].value(height)]
      };
      return DrydenParameters {
        standard_deviations: on_axes(&self.deviations_aloft),
        scale_lengths: on_axes(&self.scale_lengths_aloft),
      };
    }
    let reference = T::from_f64(REFERENCE_WIND_HEIGHT);
    let ratio = height.maximum(reference) / reference;
    DrydenParameters {
      standard_deviations: core::array::from_fn(|axis|
        self.surface_deviations[axis]
          * ratio.power(self.deviation_powers[axis])),
      scale_lengths: core::array::from_fn(|axis|
        T::from_f64(SURFACE_SCALE_LENGTHS[axis])
          * ratio.power(self.scale_length_powers[axis])),
    }
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use core::f64::consts::PI;
  use cosmos_numerical::quadrature::gauss_legendre::GaussLegendreRule;

  const DEGREE: f64 = PI / 180.0;

  /// How many standard errors a sampled statistic may be off. A right filter
  /// exceeds it once in 15 787 checks, and the seed is fixed.
  const STANDARD_ERRORS: f64 = 4.0;

  /// Directions of flight: along the axes, oblique, and close to vertical.
  const DIRECTIONS: [[f64; 3]; 8] = [
    [1.0, 0.0, 0.0],
    [0.0, -3.0, 0.0],
    [0.0, 0.0, 2000.0],
    [30.0, -20.0, 150.0],
    [-1.0, 1.0, 1.0],
    [0.6, 0.8, 0.0],
    [1.0e-9, 0.0, 1.0],
    [-1.0e-9, 0.0, 1.0],
  ];

  #[track_caller]
  fn assert_close(found: f64, expected: f64, tolerance: f64)
  {
    assert!((found - expected).abs() <= tolerance, "{found} not {expected}");
  }

  #[track_caller]
  fn assert_all_close(found: &[f64], expected: &[f64], tolerance: f64)
  {
    assert_eq!(found.len(), expected.len());
    for (a, b) in found.iter().zip(expected)
    {
      assert!((a - b).abs() <= tolerance, "{found:?} not {expected:?}");
    }
  }

  // The mean wind.

  #[test]
  fn a_wind_blows_away_from_where_it_comes()
  {
    let blowing = |speed, degrees: f64|
      HorizontalWind { speed, direction: degrees * DEGREE }.velocity();
    assert_eq!(blowing(4.0, 0.0), [0.0, -4.0, 0.0]);
    assert_all_close(&blowing(10.0, 270.0), &[10.0, 0.0, 0.0], 1.0e-14);
    assert_all_close(&blowing(2.0_f64.sqrt(), 225.0), &[1.0, 1.0, 0.0], 1e-15);
  }

  #[test]
  fn speed_and_direction_return_from_the_velocity()
  {
    for i in 0..72
    {
      let direction = 5.0 * DEGREE * f64::from(i);
      let velocity = HorizontalWind { speed: 7.0, direction }.velocity();
      let wind = HorizontalWind::from_velocity(velocity[0], velocity[1]);
      assert_close(wind.speed, 7.0, 1.0e-14);
      let turns = (wind.direction - direction) / (2.0 * PI);
      assert_close(turns, turns.round(), 1.0e-15);
    }
    for (east, north) in [(0.0, 0.0), (-0.0, 0.0), (0.0, -0.0), (-0.0, -0.0)]
    {
      let calm = HorizontalWind::<f64>::from_velocity(east, north);
      assert_eq!((calm.speed, calm.direction), (0.0, 0.0));
    }
  }

  #[test]
  fn local_components_become_inertial_ones()
  {
    // On the equator at 90 degrees longitude up is +y, east -x, north +z.
    let place = GeodeticPosition {
      latitude: 0.0, longitude: 0.5 * PI, altitude: 0.0 };
    let inertial = |local| local_to_inertial(&place, &local);
    assert_all_close(&inertial([1.0, 0.0, 0.0]), &[-1.0, 0.0, 0.0], 1.0e-16);
    assert_all_close(&inertial([0.0, 1.0, 0.0]), &[0.0, 0.0, 1.0], 1.0e-16);
    assert_all_close(&inertial([0.0, 0.0, 1.0]), &[0.0, 1.0, 0.0], 1.0e-16);
  }

  #[test]
  fn the_axes_of_the_wind_are_downwind_across_and_up()
  {
    for direction in [0.0, 1.0, -2.5, 6.0]
    {
      let [along, across, up] = wind_axes::<f64>(direction);
      let wind = HorizontalWind { speed: 3.0, direction }.velocity();
      assert_all_close(&along.map(|x| 3.0 * x), &wind, 1.0e-15);
      assert_eq!(up, [0.0, 0.0, 1.0]);
      // up x along = across.
      assert_eq!(across, [-along[1], along[0], 0.0]);
    }
  }

  #[test]
  fn the_wind_turns_the_short_way()
  {
    for (from, to, middle) in [(350.0, 10.0, 0.0), (10.0, 350.0, 0.0),
      (-10.0, 10.0, 0.0), (170.0, -170.0, 180.0), (30.0, 80.0, 55.0),
      (-350.0, 350.0, 0.0), (90.0, 270.1, 0.05)]
    {
      let profile = WindProfile::new(
        &[0.0, 1000.0], &[5.0, 5.0], &[from * DEGREE, to * DEGREE]).unwrap();
      let expected = |degrees: f64|
        HorizontalWind { speed: 5.0, direction: degrees * DEGREE }.velocity();
      for (altitude, degrees) in [(0.0, from), (500.0, middle), (1000.0, to)]
      {
        assert_all_close(
          &profile.wind_at(altitude).velocity(), &expected(degrees), 1.0e-13);
      }
    }
  }

  #[test]
  fn the_direction_never_jumps()
  {
    let degrees: [f64; 9] =
      [0.0, 200.0, 20.0, -160.0, 359.0, -359.0, 180.0, 0.0, 360.0];
    let altitudes: [f64; 9] = core::array::from_fn(|i| 100.0 * i as f64);
    let profile = WindProfile::new(
      &altitudes, &[1.0; 9], &degrees.map(|x| x * DEGREE)).unwrap();
    for i in -10..8100
    {
      let altitude = 0.1 * f64::from(i);
      let change = profile.wind_at(altitude + 0.1).direction
        - profile.wind_at(altitude).direction;
      assert!(change.abs() <= PI * 0.1 / 100.0 + 1.0e-12, "{altitude}");
    }
  }

  #[test]
  fn the_wind_is_linear_in_the_table_and_constant_beyond_it()
  {
    let profile = WindProfile::new(
      &[1000.0, 3000.0], &[10.0, 20.0], &[1.0, 2.0]).unwrap();
    for (altitude, speed, direction) in [(-1.0e9, 10.0, 1.0),
      (1000.0, 10.0, 1.0), (1500.0, 12.5, 1.25), (3000.0, 20.0, 2.0),
      (1.0e9, 20.0, 2.0)]
    {
      let wind = profile.wind_at(altitude);
      assert_close(wind.speed, speed, 1.0e-14);
      assert_close(wind.direction, direction, 1.0e-15);
    }
    assert_eq!(profile.last_altitude(), 3000.0);
    assert!(profile.wind_at(f64::NAN).speed.is_nan());
  }

  #[test]
  fn a_profile_refuses_what_is_not_a_wind()
  {
    let build = |altitudes: &[f64], speeds: &[f64], directions: &[f64]|
      WindProfile::new(altitudes, speeds, directions).unwrap_err();
    let count = WindError::AltitudeCountOutOfRange;
    assert_eq!(build(&[], &[], &[]), count);
    assert_eq!(build(&[0.0, 1.0], &[1.0], &[0.0, 0.0]), count);
    assert_eq!(build(&[0.0, 1.0], &[1.0, 1.0], &[0.0]), count);
    let many: [f64; 33] = core::array::from_fn(|i| i as f64);
    assert_eq!(build(&many, &[1.0; 33], &[0.0; 33]), count);
    assert!(WindProfile::new(&many[..32], &[1.0; 32], &[0.0; 32]).is_ok());
    for altitudes in [[1.0, 1.0], [1.0, 0.0], [0.0, f64::NAN]]
    {
      assert_eq!(build(&altitudes, &[1.0; 2], &[0.0; 2]),
        WindError::AltitudesNotIncreasing);
    }
    for speed in [-1.0, f64::NAN, f64::INFINITY]
    {
      assert_eq!(build(&[0.0], &[speed], &[0.0]), WindError::SpeedOutOfRange);
      assert_eq!(WindProfile::from_velocities(&[0.0], &[speed / 0.0], &[0.0])
        .unwrap_err(), WindError::SpeedOutOfRange);
    }
    // 270 is an angle in degrees.
    for direction in [270.0, -6.3, f64::NAN]
    {
      assert_eq!(
        build(&[0.0], &[1.0], &[direction]), WindError::DirectionOutOfRange);
    }
    assert_eq!(WindProfile::from_velocities(&many, &many, &many).unwrap_err(),
      count);
    assert_eq!(WindProfile::from_velocities(&[0.0], &[1.0], &[0.0, 1.0])
      .unwrap_err(), count);
  }

  // The surface layer.

  #[test]
  fn the_logarithmic_law_has_a_constant_stress()
  {
    let (speed, height, roughness): (f64, f64, f64) = (8.0, 10.0, 0.03);
    let layer = LogarithmicSurfaceLayer::new(speed, height, roughness).unwrap();
    assert_close(layer.mean_speed(height), speed, 1.0e-14);
    // Between the ground and the roughness length the logarithm is negative.
    for z in [roughness, 0.5 * roughness, 0.0, -5.0]
    {
      assert_eq!(layer.mean_speed(z), 0.0);
    }
    assert!(layer.mean_speed(roughness * 1.000001) > 0.0);
    // z dU/dz = u* / kappa at every height.
    for z in [0.1, 1.0, 30.0, 140.0]
    {
      let step = 1.0e-5 * z;
      let slope =
        (layer.mean_speed(z + step) - layer.mean_speed(z - step))
          / (2.0 * step);
      assert_close(0.4 * z * slope, layer.friction_velocity(), 1.0e-9);
    }
    // 0.4 * 8 / ln(10 / 0.03).
    assert_close(layer.friction_velocity(), 0.550856, 1.0e-6);
  }

  #[test]
  fn the_logarithmic_law_refuses_impossible_ground()
  {
    let build = |speed, height, roughness|
      LogarithmicSurfaceLayer::<f64>::new(speed, height, roughness);
    for (height, roughness) in [(10.0, 0.0), (10.0, -0.1), (10.0, 10.0),
      (1.0, 3.0), (f64::NAN, 0.1), (10.0, f64::NAN), (f64::INFINITY, 0.1)]
    {
      assert_eq!(build(5.0, height, roughness),
        Err(WindError::RoughnessLengthOutOfRange));
    }
    for speed in [-1.0, f64::NAN, f64::INFINITY]
    {
      assert_eq!(build(speed, 10.0, 0.1), Err(WindError::SpeedOutOfRange));
    }
    assert_eq!(build(0.0, 10.0, 0.1).unwrap().mean_speed(100.0), 0.0);
  }

  #[test]
  fn the_ground_wind_at_kennedy_is_that_of_nasa()
  {
    // SLS-SPEC-159 revision I: Tables 3.2.1-1 and 3.2.1-2 for launch, 3.1.3-1
    // and 3.1.3-2 for the fuelled vehicle on the pad. Height, peak and
    // ten-minute mean. The reference speeds are rounded to 0.05 m/s.
    let launch = [
      (10.0, 15.8, 9.8), (18.3, 17.7, 11.7), (30.0, 19.4, 13.3),
      (60.0, 22.1, 16.0), (90.0, 23.8, 17.8), (120.0, 25.1, 19.1),
      (150.0, 26.1, 20.2), (180.0, 27.0, 21.1), (210.0, 27.8, 21.9),
      (240.0, 28.5, 22.6), (270.0, 29.1, 23.3)];
    let pad = [
      (10.0, 22.1, 13.8), (18.3, 24.2, 16.0), (30.0, 26.0, 18.0),
      (60.0, 28.8, 21.1), (90.0, 30.6, 23.0), (120.0, 31.8, 24.5),
      (150.0, 32.9, 25.7)];
    let check = |reference: f64, rows: &[(f64, f64, f64)]|
    {
      let wind = KennedySurfaceWind::new(reference).unwrap();
      for (height, peak, mean) in rows
      {
        assert_close(wind.peak_speed(*height), *peak, 0.09);
        assert_close(wind.mean_speed(*height), *mean, 0.09);
      }
    };
    check(KENNEDY_LAUNCH_PEAK_WIND, &launch);
    check(24.2, &pad);
  }

  #[test]
  fn the_gust_factor_is_that_of_nasa_down_to_weak_winds()
  {
    // NASA/TM-2008-215633, Table 2-25, p. 2-23: for hourly peak winds of 9, 18
    // and 25 knots at 18.3 m. The terms in exp(-0.2 u) fade above that, so a
    // launch wind does not test them. The speeds are printed to 0.01 m/s.
    let heights = [10.0, 18.3, 30.5, 61.0, 91.4, 121.9, 152.4];
    for (reference, factors) in [
      (4.63, [1.868, 1.812, 1.767, 1.710, 1.679, 1.658, 1.642]),
      (9.27, [1.676, 1.594, 1.532, 1.459, 1.421, 1.395, 1.377]),
      (12.90, [1.634, 1.545, 1.480, 1.403, 1.365, 1.339, 1.321])]
    {
      let wind = KennedySurfaceWind::new(reference).unwrap();
      for (height, factor) in heights.iter().zip(factors)
      {
        assert_close(wind.gust_factor(*height), factor, 1.5e-3);
      }
    }
  }

  #[test]
  fn the_ground_wind_at_kennedy_grows_from_zero_at_the_ground()
  {
    for reference in [LEAST_KENNEDY_PEAK_WIND, 5.0, 17.7, 60.0]
    {
      let wind = KennedySurfaceWind::new(reference).unwrap();
      assert_close(wind.peak_speed(REFERENCE_WIND_HEIGHT), reference, 1.0e-13);
      for z in [0.0, -1.0, -0.0]
      {
        assert_eq!((wind.peak_speed(z), wind.mean_speed(z)), (0.0, 0.0));
      }
      let mut below = 0.0;
      for i in -60..60
      {
        let z = 1.2_f64.powi(i);
        let mean = wind.mean_speed(z);
        assert!(mean > below && mean < wind.peak_speed(z), "{reference} {z}");
        below = mean;
      }
    }
    for reference in [3.999, 2.0, 0.0, -17.7, f64::NAN, f64::INFINITY]
    {
      assert_eq!(KennedySurfaceWind::new(reference),
        Err(WindError::PeakWindOutOfRange));
    }
  }

  #[test]
  fn the_surface_layer_joins_the_table_without_a_jump()
  {
    let ground = -29.0;
    let direction = 270.0 * DEGREE;
    let profile = kennedy_launch_wind(
      WindPercentile::NinetyFive, direction, ground).unwrap();
    let law = KennedySurfaceWind::new(KENNEDY_LAUNCH_PEAK_WIND).unwrap();
    let speed = |height: f64| profile.wind_at(ground + height).speed;
    assert_eq!(speed(-10.0), 0.0);
    assert_close(speed(100.0), law.mean_speed(100.0), 1.0e-12);
    assert_close(speed(200.0), law.mean_speed(150.0), 1.0e-12);
    // The table starts at 1 km with 19 m/s, 1029 m above this ground.
    let middle = 0.5 * (300.0 + 1029.0);
    assert_close(
      speed(middle), 0.5 * (law.mean_speed(150.0) + 19.0), 1.0e-12);
    assert_eq!(profile.wind_at(1000.0).speed, 19.0);
    assert_close(profile.wind_at(3500.0).speed, 31.5, 1.0e-12);
    for joint in [ground, ground + 150.0, ground + 300.0, 1000.0]
    {
      let above = profile.wind_at(joint + 1.0e-9);
      let below = profile.wind_at(joint - 1.0e-9);
      assert_close(above.speed, below.speed, 0.02);
      assert_eq!((above.direction, below.direction), (direction, direction));
    }
    for joint in [ground + 150.0, ground + 300.0, 1000.0]
    {
      assert_close(profile.wind_at(joint + 1.0e-9).speed,
        profile.wind_at(joint - 1.0e-9).speed, 1.0e-9);
    }
    assert!(profile.wind_at(f64::NAN).speed.is_nan());
  }

  #[test]
  fn a_surface_layer_needs_room_under_the_table()
  {
    let table = kennedy_wind_envelope(WindPercentile::Fifty, 0.0).unwrap();
    let layer = SurfaceLayer::Logarithmic(
      LogarithmicSurfaceLayer::new(8.0, 10.0, 0.01).unwrap());
    for ground in [700.0, 5000.0, f64::NAN, f64::NEG_INFINITY]
    {
      assert_eq!(table.with_surface_layer(ground, layer),
        Err(WindError::GroundAltitudeOutOfRange));
    }
    let profile = table.with_surface_layer(699.0, layer).unwrap();
    assert_close(profile.wind_at(709.0).speed, 8.0, 1.0e-12);
    assert_eq!(profile.wind_at(1000.0).speed, 8.0);
  }

  #[test]
  fn the_sourced_profiles_have_the_published_values()
  {
    let percentiles = [WindPercentile::Fifty, WindPercentile::SeventyFive,
      WindPercentile::Ninety, WindPercentile::NinetyFive,
      WindPercentile::NinetyNine];
    // NASA/TM-2008-215633, Table 2-72, rows at 12, 23 and 60 km.
    for (altitude, speeds) in [
      (12_000.0, [45.0, 57.0, 68.0, 75.0, 92.0]),
      (23_000.0, [7.0, 12.0, 17.0, 20.0, 25.0]),
      (60_000.0, [85.0, 96.0, 106.0, 112.0, 123.0])]
    {
      for (percentile, speed) in percentiles.iter().zip(speeds)
      {
        let wind = kennedy_wind_envelope(*percentile, 4.7).unwrap()
          .wind_at(altitude);
        assert_eq!((wind.speed, wind.direction), (speed, 4.7));
      }
    }
    assert_eq!(kennedy_wind_envelope(WindPercentile::Fifty, 270.0),
      Err(WindError::DirectionOutOfRange));
    let mars = mars_gram_2010_wind::<f64>();
    // NASA/TM-2014-217499, Appendix C, pp. 40-46. The golden vectors have the
    // rest.
    for (kilometres, east, north) in [(0.0, 2.8, -7.9), (40.0, -89.0, -9.0),
      (45.0, -86.7, -12.8), (50.0, -86.4, 12.2), (90.0, 8.6, -12.5)]
    {
      assert_all_close(&mars.wind_at(1000.0 * kilometres).velocity(),
        &[east, north, 0.0], 1.0e-12);
    }
    assert_eq!(mars.last_altitude(), 90_000.0);
  }

  // The discrete gust.

  #[test]
  fn a_gust_starts_and_ends_smoothly()
  {
    let (amplitude, start, edge, plateau) = (9.0, 1000.0, 30.0, 240.0);
    let gust =
      OneMinusCosineGust::new(amplitude, start, edge, plateau).unwrap();
    assert_eq!(gust.end(), 1300.0);
    for outside in [-1.0e9, 999.999, start, 1300.0, 1300.001, 1.0e9]
    {
      assert_eq!(gust.speed(outside), 0.0);
    }
    assert_eq!(gust.speed(1150.0), amplitude);
    assert_close(gust.speed(1015.0), 0.5 * amplitude, 1.0e-14);
    assert_close(gust.speed(1285.0), 0.5 * amplitude, 1.0e-14);
    // The greatest slope is pi A / (2 delta). At the ends of the edges it
    // vanishes: one side is flat, the other leaves it as pi^2 A d^2 /
    // (4 delta^2), so the quotient over 2 d falls with the step d.
    let slope = |x: f64, step: f64|
      (gust.speed(x + step) - gust.speed(x - step)) / (2.0 * step);
    assert_close(slope(1015.0, 1.0e-4), PI * amplitude / (2.0 * edge), 1.0e-6);
    assert_close(slope(1285.0, 1.0e-4), -PI * amplitude / (2.0 * edge), 1.0e-6);
    let falling = PI * PI * amplitude / (8.0 * edge * edge);
    for end in [1000.0, 1030.0, 1270.0, 1300.0]
    {
      for step in [1.0, 1.0e-2]
      {
        let ratio = slope(end, step).abs() / step;
        assert_close(ratio, falling, 0.001 * falling);
      }
    }
    assert!(gust.speed(f64::NAN).is_nan());
  }

  #[test]
  fn a_gust_is_symmetric_and_has_the_area_of_its_plateau_and_one_edge()
  {
    for plateau in [0.0, 100.0]
    {
      let gust = OneMinusCosineGust::new(8.0, -20.0, 50.0, plateau).unwrap();
      let middle = -20.0 + 50.0 + 0.5 * plateau;
      assert_eq!(gust.speed(middle), 8.0);
      for x in [1.0, 20.0, 49.0, 70.0, 99.0, 120.0]
      {
        assert_close(
          gust.speed(middle - x), gust.speed(middle + x), 1.0e-13);
      }
      let cells = 20_000;
      let width = (gust.end() + 20.0) / f64::from(cells);
      let area: f64 = (0..cells)
        .map(|i| width * gust.speed(-20.0 + width * (f64::from(i) + 0.5)))
        .sum();
      assert_close(area, 8.0 * (50.0 + plateau), 1.0e-5);
    }
  }

  #[test]
  fn a_gust_refuses_impossible_shapes()
  {
    let build = OneMinusCosineGust::<f64>::new;
    for amplitude in [-1.0, f64::NAN, f64::INFINITY]
    {
      assert_eq!(build(amplitude, 0.0, 1.0, 0.0),
        Err(WindError::SpeedOutOfRange));
    }
    for (start, edge, plateau) in [(f64::NAN, 1.0, 0.0), (0.0, 0.0, 1.0),
      (0.0, -1.0, 5.0), (0.0, 1.0, -0.1), (0.0, f64::INFINITY, 0.0),
      (0.0, 1.0, f64::NAN)]
    {
      assert_eq!(build(1.0, start, edge, plateau),
        Err(WindError::GustLengthOutOfRange));
    }
  }

  #[test]
  fn the_design_gust_grows_from_6_to_9_metres_per_second()
  {
    for (height, speed) in [(-10.0, 6.0), (0.0, 6.0), (300.0, 6.0),
      (650.0, 7.5), (1000.0, 9.0), (1.0e5, 9.0)]
    {
      assert_close(design_gust_speed(height), speed, 1.0e-14);
    }
    assert!(design_gust_speed(f64::NAN).is_nan());
  }

  #[test]
  fn one_percent_of_the_normal_law_lies_beyond_the_quantile()
  {
    let rule = GaussLegendreRule::<f64>::new(24).unwrap();
    let density = |x: f64| (-0.5 * x * x).exp() / (2.0 * PI).sqrt();
    let inside = 2.0 * rule.integrate(density, 0.0, ONE_PERCENT_RISK_QUANTILE);
    assert_close(inside, 0.99, 1.0e-14);
  }

  #[test]
  fn nasa_design_gusts_follow_from_the_table_of_turbulence()
  {
    // SLS-SPEC-159 revision I, Table 3.2.5-3, pp. 65, 66: severe gusts in m/s
    // for half-widths of 30, 60, ..., 300 m. Altitudes in km.
    let published = [
      (1.0, [2.65, 3.68, 4.43, 5.03, 5.53, 5.95, 6.32, 6.65, 6.94, 7.20]),
      (2.0, [2.84, 3.95, 4.77, 5.42, 5.96, 6.43, 6.84, 7.20, 7.52, 7.81]),
      (4.0, [3.81, 5.31, 6.41, 7.30, 8.05, 8.69, 9.26, 9.77, 10.23, 10.64]),
      (10.0,
        [4.34, 6.06, 7.34, 8.37, 9.25, 10.02, 10.70, 11.30, 11.85, 12.36]),
      (16.0, [1.70, 2.40, 2.92, 3.36, 3.74, 4.08, 4.39, 4.67, 4.94, 5.18]),
      (60.0, [1.10, 1.56, 1.91, 2.21, 2.47, 2.70, 2.92, 3.12, 3.31, 3.49]),
      (90.0, [2.73, 3.87, 4.74, 5.47, 6.11, 6.69, 7.23, 7.73, 8.20, 8.64]),
    ];
    let turbulence =
      EarthTurbulence::new(TurbulenceSeverity::Severe, 1.0).unwrap();
    for (altitude, gusts) in published
    {
      let parameters = turbulence.parameters_at(1000.0 * altitude);
      for (i, gust) in gusts.iter().enumerate()
      {
        let found = gust_speed_in_turbulence(
          parameters.standard_deviations[0], parameters.scale_lengths[0],
          30.0 * (i + 1) as f64, ONE_PERCENT_RISK_QUANTILE);
        assert_close(found, *gust, 0.0051);
      }
    }
  }

  #[test]
  fn the_gust_in_turbulence_has_its_limits()
  {
    // A short gust: z sigma sqrt(2 d / L). A long one: z sigma.
    let short = gust_speed_in_turbulence::<f64>(3.0, 1.0e3, 1.0e-9, 2.0);
    assert_close(short / (6.0 * (2.0e-12_f64).sqrt()), 1.0, 1.0e-11);
    for length in [1.0e5, 1.0e30]
    {
      assert_eq!(gust_speed_in_turbulence::<f64>(3.0, 1.0, length, 2.0), 6.0);
      assert_eq!(gust_speed_in_turbulence::<f32>(3.0, 1.0, 1.0e5, 2.0), 6.0);
    }
    assert_eq!(gust_speed_in_turbulence::<f64>(3.0, 1.0, 0.0, 2.0), 0.0);
  }

  // Continuous turbulence.

  type Matrix2 = [[f64; 2]; 2];

  /// Covariance of the two states of an axis.
  const STATIONARY: Matrix2 = [[1.0, 0.5], [0.5, 0.5]];

  fn product(a: &Matrix2, b: &Matrix2) -> Matrix2
  {
    core::array::from_fn(|i|
      core::array::from_fn(|j| a[i][0] * b[0][j] + a[i][1] * b[1][j]))
  }

  fn transposed(a: &Matrix2) -> Matrix2
  {
    [[a[0][0], a[1][0]], [a[0][1], a[1][1]]]
  }

  /// F P F^T + K K^T.
  fn propagated(p: &Matrix2, step: &(Matrix2, Matrix2)) -> Matrix2
  {
    let (f, k) = step;
    let kept = product(&product(f, p), &transposed(f));
    let gained = product(k, &transposed(k));
    core::array::from_fn(|i|
      core::array::from_fn(|j| kept[i][j] + gained[i][j]))
  }

  /// The transition F and the noise factor K of a path of `a` scale lengths,
  /// read off the public step on one of its axes.
  fn step_matrices(a: f64, axis: usize) -> (Matrix2, Matrix2)
  {
    let mut f = [[0.0; 2]; 2];
    let mut k = [[0.0; 2]; 2];
    let nothing = DrydenState { first: [0.0; 3], second: [0.0; 3] };
    let lengths = [7.0; 3];
    for column in 0..2
    {
      let mut start = nothing;
      let states = [&mut start.first, &mut start.second];
      states[column][axis] = 1.0;
      let kept = start.advanced(7.0 * a, &lengths, &[0.0; 6]);
      let mut normals = [0.0; 6];
      normals[2 * axis + column] = 1.0;
      let gained = nothing.advanced(7.0 * a, &lengths, &normals);
      for (matrix, state) in [(&mut f, kept), (&mut k, gained)]
      {
        matrix[0][column] = state.first[axis];
        matrix[1][column] = state.second[axis];
      }
    }
    (f, k)
  }

  /// Row i, column k: E[u_i(s) u_k(s + path)] of a stationary flight.
  fn lagged_covariance(
    direction: &[f64; 3],
    deviations: &[f64; 3],
    lengths: &[f64; 3],
    path: f64) -> [[f64; 3]; 3]
  {
    let mut covariance = [[0.0; 3]; 3];
    // Two independent unit causes on each axis make a stationary state.
    for cause in 0..6
    {
      let mut normals = [0.0; 6];
      normals[cause] = 1.0;
      let start = DrydenState::stationary(&normals);
      let now = start.velocity(direction, deviations);
      let later = start.advanced(path, lengths, &[0.0; 6])
        .velocity(direction, deviations);
      for i in 0..3
      {
        for k in 0..3
        {
          covariance[i][k] += now[i] * later[k];
        }
      }
    }
    covariance
  }

  /// Dryden's correlations along and across the separation, over scale lengths.
  fn longitudinal(a: f64) -> f64 { (-a).exp() }
  fn transverse(a: f64) -> f64 { (1.0 - 0.5 * a) * (-a).exp() }

  fn unit(v: &[f64; 3]) -> [f64; 3]
  {
    let length = norm(v);
    v.map(|x| x / length)
  }

  #[test]
  fn a_step_of_any_length_keeps_the_stationary_covariance()
  {
    for exponent in -48..=12
    {
      let a = 10.0_f64.powf(0.25 * f64::from(exponent));
      for axis in 0..3
      {
        let after = propagated(&STATIONARY, &step_matrices(a, axis));
        for i in 0..2
        {
          assert_all_close(&after[i], &STATIONARY[i], 1.0e-15);
        }
      }
    }
  }

  #[test]
  fn the_start_is_stationary_and_a_long_path_forgets_everything()
  {
    let normals = [0.3, -1.2, 2.0, 0.1, -0.4, 0.9];
    let start = DrydenState::stationary(&normals);
    // The square of the start's factor [[1, 0], [1/2, 1/2]] is P.
    let k = [[1.0, 0.0], [0.5, 0.5]];
    assert_eq!(product(&k, &transposed(&k)), STATIONARY);
    let far = DrydenState { first: [5.0, -3.0, 8.0], second: [1.0, 9.0, -2.0] };
    for path in [1.0e3, 1.0e300]
    {
      let end = far.advanced(path, &[1.0, 2.0, 3.0], &normals);
      assert_all_close(&end.first, &start.first, 1.0e-15);
      assert_all_close(&end.second, &start.second, 1.0e-15);
    }
  }

  #[test]
  fn the_noise_has_the_covariance_of_the_integral()
  {
    // Q_ij = 2 int_0^a exp(-2 s) s^(i + j) ds, i, j = 0, 1, by quadrature on
    // cells no longer than 1/2.
    let rule = GaussLegendreRule::<f64>::new(16).unwrap();
    for a in [1.0e-12, 1.0e-6, 1.0e-3, 0.1, 0.4999, 0.5001, 1.0, 3.0, 20.0]
    {
      let (_, k) = step_matrices(a, 1);
      let found = product(&k, &transposed(&k));
      let cells = (2.0 * a).ceil();
      let integral = |power: i32| (0..cells as i32).map(|cell|
        {
          let from = a * f64::from(cell) / cells;
          rule.integrate(|s| 2.0 * (-2.0 * s).exp() * s.powi(power),
            from, from + a / cells)
        }).sum::<f64>();
      for (value, power) in
        [(found[0][0], 0), (found[0][1], 1), (found[1][1], 2)]
      {
        assert_close(value / integral(power), 1.0, 2.0e-14);
      }
      assert_eq!(k[0][1], 0.0);
      // The part of the second noise that the first does not explain.
      let rest = integral(2) - integral(1) * integral(1) / integral(0);
      assert_close(k[1][1] * k[1][1] / rest, 1.0, 1.0e-13);
    }
    // For a short path that part is a^3 / 6.
    let (_, k) = step_matrices(1.0e-9, 0);
    assert_close(k[1][1] / (1.0e-27_f64 / 6.0).sqrt(), 1.0, 1.0e-8);
  }

  #[test]
  fn two_paths_make_one()
  {
    for (a, b) in [(0.01, 0.02), (0.3, 1.1), (2.0, 0.001), (4.0, 7.0)]
    {
      let first = step_matrices(a, 2);
      let second = step_matrices(b, 2);
      let both = step_matrices(a + b, 2);
      let transition = product(&second.0, &first.0);
      let nothing = [[0.0; 2]; 2];
      let noise = propagated(&propagated(&nothing, &first), &second);
      let expected = propagated(&nothing, &both);
      for i in 0..2
      {
        assert_all_close(&transition[i], &both.0[i], 1.0e-15);
        assert_all_close(&noise[i], &expected[i], 1.0e-15);
      }
    }
  }

  #[test]
  fn at_one_instant_the_components_are_uncorrelated_for_every_direction()
  {
    let deviations = [2.5, 1.9, 1.4];
    for direction in DIRECTIONS
    {
      let covariance =
        lagged_covariance(&direction, &deviations, &[31.5, 18.4, 10.0], 0.0);
      for i in 0..3
      {
        let mut expected = [0.0; 3];
        expected[i] = deviations[i] * deviations[i];
        assert_all_close(&covariance[i], &expected, 1.0e-14);
      }
    }
  }

  #[test]
  fn along_a_straight_path_the_turbulence_is_isotropic_dryden()
  {
    let (sigma, length) = (3.0, 500.0);
    for direction in DIRECTIONS
    {
      let n = unit(&direction);
      for a in [0.0, 1.0e-3, 0.3, 2.0, 5.0]
      {
        let covariance = lagged_covariance(
          &direction, &[sigma; 3], &[length; 3], a * length);
        for i in 0..3
        {
          let expected: [f64; 3] = core::array::from_fn(|k|
            sigma * sigma * (f64::from(u8::from(i == k)) * transverse(a)
              + (longitudinal(a) - transverse(a)) * n[i] * n[k]));
          assert_all_close(&covariance[i], &expected, 1.0e-13);
        }
      }
    }
  }

  #[test]
  fn with_unequal_scales_level_and_vertical_flight_have_the_textbook_filters()
  {
    let lengths = [1230.0, 1230.0, 1100.0];
    let path = 700.0;
    let [horizontal, _, vertical] = lengths.map(|length| path / length);
    let level = [0.6, 0.8, 0.0];
    let covariance = lagged_covariance(&level, &[1.0; 3], &lengths, path);
    let along = |a: [f64; 3], b: [f64; 3]| -> f64
    {
      (0..3).map(|i| (0..3).map(|k| a[i] * covariance[i][k] * b[k])
        .sum::<f64>()).sum()
    };
    let lateral = [-0.8, 0.6, 0.0];
    assert_close(along(level, level), longitudinal(horizontal), 1.0e-15);
    assert_close(along(lateral, lateral), transverse(horizontal), 1.0e-15);
    assert_close(covariance[2][2], transverse(vertical), 1.0e-15);
    assert_close(along(level, lateral), 0.0, 1.0e-15);
    let climb =
      lagged_covariance(&[0.0, 0.0, 1.0], &[1.0; 3], &lengths, path);
    let expected = [transverse(horizontal), transverse(horizontal),
      longitudinal(vertical)];
    for i in 0..3
    {
      assert_close(climb[i][i], expected[i], 1.0e-15);
    }
  }

  #[test]
  fn the_filter_has_the_folded_spectrum_of_dryden()
  {
    // Sampling every a scale lengths folds the density: at the angle theta per
    // sample it is the sum over m of S((theta + 2 pi m) / a) / a. Two-sided.
    let continuous = |nu: f64, along: bool|
    {
      let one = 1.0 + nu * nu;
      if along { 1.0 / (PI * one) }
      else { (1.0 + 3.0 * nu * nu) / (2.0 * PI * one * one) }
    };
    for a in [0.02, 0.3, 1.7]
    {
      for (along, direction) in
        [(true, [1.0, 0.0, 0.0]), (false, [0.0, 1.0, 0.0])]
      {
        // What each of the two noises of the first axis does ever after.
        let responses = [0, 1].map(|cause|
        {
          let mut normals = [0.0; 6];
          normals[cause] = 1.0;
          let mut state = DrydenState { first: [0.0; 3], second: [0.0; 3] }
            .advanced(a, &[1.0; 3], &normals);
          (0..(45.0 / a) as usize).map(|_|
          {
            let output = state.velocity(&direction, &[1.0; 3])[0];
            state = state.advanced(a, &[1.0; 3], &[0.0; 6]);
            output
          }).collect::<Vec<f64>>()
        });
        for theta in [0.0, 0.01, 0.2, 1.0, 2.5, PI]
        {
          let found = responses.iter().map(|response|
          {
            let part = |wave: fn(f64) -> f64| response.iter().enumerate()
              .map(|(k, h)| h * wave(theta * k as f64)).sum::<f64>();
            part(f64::cos).powi(2) + part(f64::sin).powi(2)
          }).sum::<f64>() / (2.0 * PI);
          let folds = 2000;
          let sum: f64 = (-folds..=folds).map(|m| continuous(
            (theta + 2.0 * PI * f64::from(m)) / a, along) / a).sum();
          let beyond = if along { 2.0 } else { 3.0 } * a
            / (4.0 * PI.powi(3) * (f64::from(folds) + 0.5));
          assert_close(found / (sum + beyond), 1.0, 1.0e-9);
          // Well sampled, it is the continuous spectrum itself.
          if a < 0.05 && theta <= 0.01
          {
            assert_close(found * a / continuous(theta / a, along), 1.0, 2.0e-4);
          }
        }
      }
    }
  }

  #[test]
  fn sampled_turbulence_has_the_moments_of_the_theory()
  {
    // Moderate turbulence at 10 km in level flight and in a climb, over
    // independent trajectories. There are 54 checks, so a right filter passes
    // them all with a probability of 99.7 percent for a seed taken at random.
    let trajectories = 20_000_u32;
    let n = f64::from(trajectories);
    let parameters = EarthTurbulence::new(TurbulenceSeverity::Moderate, 0.6)
      .unwrap().parameters_at(10_000.0);
    let deviations = parameters.standard_deviations;
    let path = 400.0;
    let a = parameters.scale_lengths.map(|length| path / length);
    for (direction, correlations) in [
      ([250.0, 0.0, 0.0],
        [longitudinal(a[0]), transverse(a[1]), transverse(a[2])]),
      ([0.0, 0.0, 400.0],
        [transverse(a[0]), transverse(a[1]), longitudinal(a[2])])]
    {
      let samples: Vec<[[f64; 3]; 2]> = (0..trajectories).map(|trajectory|
      {
        let stream = RandomStream { seed: 20_261_225, trajectory, channel: 1 };
        let start = DrydenState::stationary(&turbulence_normals(&stream, 0));
        let next = start.advanced(
          path, &parameters.scale_lengths, &turbulence_normals(&stream, 1));
        [start, next].map(|state| state.velocity(&direction, &deviations))
      }).collect();
      let mean = |of: &dyn Fn(&[[f64; 3]; 2]) -> f64|
        samples.iter().map(of).sum::<f64>() / n;
      for i in 0..3
      {
        let mut variances = [0.0; 2];
        for time in 0..2
        {
          let first = mean(&|u| u[time][i]) / deviations[i];
          assert_close(first, 0.0, STANDARD_ERRORS / n.sqrt());
          variances[time] =
            mean(&|u| u[time][i] * u[time][i]) / deviations[i].powi(2);
          assert_close(
            variances[time], 1.0, STANDARD_ERRORS * (2.0 / n).sqrt());
          for k in i + 1..3
          {
            let cross = mean(&|u| u[time][i] * u[time][k])
              / (deviations[i] * deviations[k]);
            assert_close(cross, 0.0, STANDARD_ERRORS / n.sqrt());
          }
        }
        let lagged = mean(&|u| u[0][i] * u[1][i]) / deviations[i].powi(2)
          / (variances[0] * variances[1]).sqrt();
        let rho = correlations[i];
        assert_close(
          lagged, rho, STANDARD_ERRORS * (1.0 - rho * rho) / n.sqrt());
        for k in 0..3
        {
          if k != i
          {
            let cross = mean(&|u| u[0][i] * u[1][k])
              / (deviations[i] * deviations[k]);
            assert_close(cross, 0.0, STANDARD_ERRORS / n.sqrt());
          }
        }
      }
    }
  }

  #[test]
  fn in_a_climb_the_variance_is_that_of_the_altitude()
  {
    // The covariance of the states, carried through steps whose scale lengths
    // change all the way, gives sigma^2 of the last altitude.
    let turbulence =
      EarthTurbulence::new(TurbulenceSeverity::Severe, 1.0).unwrap();
    let mut covariances = [STATIONARY; 3];
    let mut height = 1.0;
    while height < 9.0e4
    {
      let path = 0.07 * height;
      let parameters = turbulence.parameters_at(height);
      for axis in 0..3
      {
        let step =
          step_matrices(path / parameters.scale_lengths[axis], axis);
        covariances[axis] = propagated(&covariances[axis], &step);
        for i in 0..2
        {
          assert_all_close(&covariances[axis][i], &STATIONARY[i], 1.0e-13);
        }
      }
      height += path;
    }
  }

  #[test]
  fn without_motion_through_the_air_nothing_changes()
  {
    let state = DrydenState {
      first: [0.3, -0.7, 1.9], second: [-1.1, 0.4, 0.8] };
    assert_eq!(state.advanced(0.0, &[31.5, 18.4, 10.0], &[1.0; 6]), state);
    assert_eq!(state.advanced(-0.0, &[31.5, 18.4, 10.0], &[1.0; 6]), state);
    let still = state.velocity(&[0.0; 3], &[1.0; 3]);
    for axis in 0..3
    {
      let expected = 1.5_f64.sqrt() * state.first[axis]
        + (1.0 - 3.0_f64.sqrt()) / 2.0_f64.sqrt() * state.second[axis];
      assert_close(still[axis], expected, 1.0e-15);
    }
  }

  #[test]
  fn turning_changes_the_turbulence_by_little_and_turning_back_by_nothing()
  {
    // A turn by the angle t changes a component by at most
    // sqrt(2 - 2 cos 15 degrees) sin t of its deviation, root mean square.
    let limit = (2.0 - 2.0 * (15.0 * DEGREE).cos()).sqrt();
    assert_close(limit, 0.2611, 1.0e-4);
    let mut greatest = 0.0_f64;
    for one in DIRECTIONS
    {
      for other in DIRECTIONS
      {
        let [n, m] = [unit(&one), unit(&other)];
        let cosine: f64 = (0..3).map(|i| n[i] * m[i]).sum();
        let sine = (1.0 - cosine * cosine).max(0.0).sqrt();
        let mut squares = [0.0; 3];
        for cause in 0..6
        {
          let mut normals = [0.0; 6];
          normals[cause] = 1.0;
          let state = DrydenState::stationary(&normals);
          let before = state.velocity(&one, &[1.0; 3]);
          let after = state.velocity(&other, &[1.0; 3]);
          for i in 0..3
          {
            squares[i] += (after[i] - before[i]).powi(2);
          }
          assert_eq!(state.velocity(&one.map(|x| -x), &[1.0; 3]), before);
        }
        for square in squares
        {
          assert!(square.sqrt() <= limit * sine + 1.0e-7);
          greatest = greatest.max(square.sqrt());
        }
      }
    }
    assert_close(greatest, limit, 1.0e-12);
  }

  #[test]
  fn one_step_agrees_with_a_separate_implementation()
  {
    // Python 3, NumPy and SciPy: the transition by `scipy.linalg.expm`, the
    // noise from P - F P F^T by `numpy.linalg.cholesky`. Section 11 of the
    // note.
    let stream = RandomStream {
      seed: 0x0123_4567_89AB_CDEF, trajectory: 7, channel: 3 };
    let normals = turbulence_normals::<f64>(&stream, 11);
    assert_all_close(&normals, &[
      0.12541678011823182, 0.10309538902802731, 0.17843304623299722,
      1.193318452754647, -0.35243660562027307, 0.22578600982671787], 1.0e-14);
    let state = DrydenState {
      first: [0.3, -0.7, 1.9], second: [-1.1, 0.4, 0.8] }
      .advanced(95.0, &[832.0, 832.0, 624.0], &normals);
    assert_all_close(&state.first,
      &[0.32429780482653, -0.54384186561124, 1.45111070731095], 1.0e-12);
    assert_all_close(&state.second,
      &[-0.94610015143301, 0.30771241076337, 0.92745958371495], 1.0e-12);
    assert_all_close(&state.velocity(&[30.0, -20.0, 150.0], &[3.9, 3.9, 3.21]),
      &[3.46186192696630, -3.22078680598482, 4.17569244116791], 1.0e-12);
  }

  #[test]
  fn turbulence_in_local_axes_follows_the_mean_wind()
  {
    // Only the axis along the wind is turbulent. From the west, that is east.
    let parameters =
      DrydenParameters::new(&[2.0, 0.0, 0.0], &[100.0; 3]).unwrap();
    let state = DrydenState::stationary(&[1.0, 0.0, 0.7, 0.1, -0.2, 0.5]);
    let wind = HorizontalWind { speed: 5.0, direction: 270.0 * DEGREE };
    // Flight to the east: along the path the turbulence is the first state.
    let along = turbulence_velocity(
      &wind, &parameters, &state, &[80.0, 0.0, 0.0]);
    assert_all_close(&along, &[2.0, 0.0, 0.0], 1.0e-14);
    // Three deviations and an oblique path: the same as on the axes.
    let parameters =
      DrydenParameters::new(&[2.0, 1.5, 1.0], &[100.0; 3]).unwrap();
    let direction = 0.4;
    let wind = HorizontalWind { speed: 5.0, direction };
    let axes = wind_axes(direction);
    let relative = [10.0, 70.0, 30.0];
    let local = turbulence_velocity(&wind, &parameters, &state, &relative);
    let on_axes = state.velocity(
      &matrix_vector_product(&axes, &relative),
      &parameters.standard_deviations);
    assert_all_close(
      &matrix_vector_product(&axes, &local), &on_axes, 1.0e-14);
  }

  #[test]
  fn parameters_refuse_what_is_not_turbulence()
  {
    let good = [1.0; 3];
    for bad in [-1.0, f64::NAN, f64::INFINITY]
    {
      assert_eq!(DrydenParameters::new(&[1.0, 1.0, bad], &good),
        Err(WindError::StandardDeviationOutOfRange));
      assert_eq!(DrydenParameters::new(&good, &[1.0, bad, 1.0]),
        Err(WindError::ScaleLengthOutOfRange));
      assert_eq!(EarthTurbulence::new(TurbulenceSeverity::Light, bad),
        Err(WindError::FrictionVelocityOutOfRange));
    }
    assert_eq!(DrydenParameters::new(&good, &[0.0, 1.0, 1.0]),
      Err(WindError::ScaleLengthOutOfRange));
    assert!(DrydenParameters::new(&[0.0; 3], &good).is_ok());
    assert_eq!(EarthTurbulence::new(TurbulenceSeverity::Light, 0.0),
      Err(WindError::FrictionVelocityOutOfRange));
  }

  #[test]
  fn severe_turbulence_near_the_ground_is_that_of_nasa()
  {
    // NASA/TM-2008-215633, Table 2-70, p. 2-116. Height in m; deviations in
    // m/s and scale lengths in m along the wind, across it and up. Its friction
    // velocity is not printed. 1.0107 m/s fits all deviations best.
    let published = [
      (20.0, [2.58, 1.98, 1.46], [33.0, 19.0, 11.0]),
      (30.0, [2.75, 2.20, 1.71], [43.0, 28.0, 17.0]),
      (50.0, [2.98, 2.49, 2.05], [61.0, 42.0, 29.0]),
      (70.0, [3.15, 2.71, 2.32], [75.0, 56.0, 41.0]),
      (100.0, [3.33, 2.97, 2.64], [95.0, 75.0, 59.0]),
      (200.0, [3.72, 3.53, 3.38], [149.0, 134.0, 123.0]),
      (304.8, [3.95, 3.95, 3.95], [196.0, 190.0, 192.0]),
    ];
    let turbulence =
      EarthTurbulence::new(TurbulenceSeverity::Severe, 1.0107).unwrap();
    for (height, deviations, lengths) in published
    {
      let found = turbulence.parameters_at(height);
      for axis in 0..3
      {
        assert_close(
          found.standard_deviations[axis] / deviations[axis], 1.0, 0.01);
        assert_close(found.scale_lengths[axis] / lengths[axis], 1.0, 0.045);
      }
    }
  }

  #[test]
  fn the_turbulence_model_is_continuous_in_height()
  {
    for (severity, deviations_at_top) in [(TurbulenceSeverity::Light, 0.137),
      (TurbulenceSeverity::Moderate, 1.37), (TurbulenceSeverity::Severe, 3.95)]
    {
      let turbulence = EarthTurbulence::<f64>::new(severity, 0.7).unwrap();
      for joint in [18.3, 304.8, 1000.0, 2000.0, 200_000.0]
      {
        let below = turbulence.parameters_at(joint * (1.0 - 1.0e-12));
        let above = turbulence.parameters_at(joint * (1.0 + 1.0e-12));
        for axis in 0..3
        {
          assert_close(below.standard_deviations[axis],
            above.standard_deviations[axis], 1.0e-9);
          assert_close(
            below.scale_lengths[axis], above.scale_lengths[axis], 1.0e-6);
        }
      }
      let top = turbulence.parameters_at(BOUNDARY_LAYER_TOP);
      assert_all_close(
        &top.standard_deviations, &[deviations_at_top; 3], 1.0e-14);
      assert_all_close(&top.scale_lengths, &[190.0; 3], 1.0e-12);
      let ground = turbulence.parameters_at(18.3);
      assert_all_close(&ground.standard_deviations,
        &[2.5 * 0.7, 1.91 * 0.7, 1.41 * 0.7], 1.0e-15);
      assert_eq!(ground.scale_lengths, [31.5, 18.4, 10.0]);
      assert_eq!(turbulence.parameters_at(0.0), ground);
      assert_eq!(turbulence.parameters_at(-100.0), ground);
      assert_eq!(turbulence.parameters_at(1.0e9),
        turbulence.parameters_at(200_000.0));
      assert!(turbulence.parameters_at(f64::NAN).scale_lengths[0].is_nan());
    }
  }

  #[test]
  fn turbulence_aloft_has_the_published_values()
  {
    // NASA/TM-2008-215633, Table 2-71, p. 2-117, rows that the misprint of its
    // altitudes moves, at the altitudes of NASA TM-4168: deviations in m/s,
    // scale lengths in km.
    for (severity, altitude, horizontal, vertical) in [
      (TurbulenceSeverity::Light, 16.0, 0.24, 0.21),
      (TurbulenceSeverity::Moderate, 16.0, 2.44, 2.10),
      (TurbulenceSeverity::Severe, 16.0, 5.00, 4.31),
      (TurbulenceSeverity::Severe, 90.0, 49.8, 17.7),
      (TurbulenceSeverity::Severe, 1.0, 3.90, 3.21)]
    {
      let found = EarthTurbulence::new(severity, 1.0).unwrap()
        .parameters_at(1000.0 * altitude);
      assert_eq!(
        found.standard_deviations, [horizontal, horizontal, vertical]);
    }
    let turbulence =
      EarthTurbulence::<f64>::new(TurbulenceSeverity::Moderate, 1.0).unwrap();
    assert_all_close(&turbulence.parameters_at(16_000.0).scale_lengths,
      &[3400.0, 3400.0, 2600.0], 1.0e-9);
    // Halfway between 304.8 m and 1 km.
    let middle = turbulence.parameters_at(652.4);
    assert_all_close(&middle.standard_deviations,
      &[0.5 * (1.37 + 1.65), 0.5 * (1.37 + 1.65), 0.5 * (1.37 + 1.36)],
      1.0e-14);
    assert_all_close(
      &middle.scale_lengths, &[511.0, 511.0, 407.0], 1.0e-12);
  }

  #[test]
  fn incompressible_air_gives_the_axes_one_ratio_at_every_height_near_ground()
  {
    // sigma^2 / L is the same on the three axes, NASA/TM-2008-215633 Eq.
    // (2.121). The published constants are rounded.
    for friction_velocity in [0.1_f64, 1.0, 3.0]
    {
      let turbulence =
        EarthTurbulence::new(TurbulenceSeverity::Severe, friction_velocity)
          .unwrap();
      for height in [0.0, 18.3, 40.0, 100.0, 250.0, 304.8]
      {
        let found = turbulence.parameters_at(height);
        let ratios: [f64; 3] = core::array::from_fn(|axis|
          found.standard_deviations[axis].powi(2) / found.scale_lengths[axis]);
        assert_close(ratios[1] / ratios[0], 1.0, 0.003);
        assert_close(ratios[2] / ratios[0], 1.0, 0.003);
      }
    }
  }

  // Single precision.

  #[test]
  fn single_precision_keeps_the_noise_of_short_steps()
  {
    for exponent in -28..=8
    {
      let a = 10.0_f64.powf(0.25 * f64::from(exponent));
      let double = AxisStep::<f64>::new(a);
      let single = AxisStep::<f32>::new(a as f32);
      for (x, y) in [(double.l11, single.l11), (double.l21, single.l21),
        (double.l22, single.l22)]
      {
        assert_close(f64::from(y) / x, 1.0, 3.0e-6);
      }
    }
  }

  #[test]
  fn no_step_makes_a_number_that_is_not_one()
  {
    let normals = [6.7_f32, -6.7, 6.7, 6.7, -6.7, -6.7];
    let state = DrydenState::stationary(&normals);
    for path in [1.0e-45_f32, 1.0e-38, 1.0e-20, 1.0e-13, 1.0, 1.0e10, 1.0e37]
    {
      let next = state.advanced(path, &[1.0, 1.0e3, 0.1], &normals);
      assert!(next.first.iter().chain(&next.second)
        .all(|x| x.is_finite() && x.abs() < 100.0), "{path} {next:?}");
    }
    let next = DrydenState { first: [6.7_f64; 3], second: [6.7; 3] }
      .advanced(5.0e-324, &[1.0; 3], &[6.7; 6]);
    assert!(next.first.iter().chain(&next.second).all(|x| x.is_finite()));
  }

  #[test]
  fn single_precision_gives_the_same_wind()
  {
    let double = kennedy_launch_wind::<f64>(
      WindPercentile::NinetyNine, 4.5, -29.0).unwrap();
    let single = kennedy_launch_wind::<f32>(
      WindPercentile::NinetyNine, 4.5, -29.0).unwrap();
    let mars = mars_gram_2010_wind::<f64>();
    let single_mars = mars_gram_2010_wind::<f32>();
    let turbulence =
      EarthTurbulence::<f64>::new(TurbulenceSeverity::Severe, 1.1).unwrap();
    let single_turbulence =
      EarthTurbulence::<f32>::new(TurbulenceSeverity::Severe, 1.1).unwrap();
    for i in 0..400
    {
      let altitude = 1.03_f64.powi(i) - 28.0;
      let low = altitude as f32;
      for (x, y) in [
        (double.wind_at(altitude), single.wind_at(low)),
        (mars.wind_at(altitude), single_mars.wind_at(low))]
      {
        assert_close(f64::from(y.speed), x.speed, 1.0e-3);
        assert_close(f64::from(y.direction), x.direction, 1.0e-4);
      }
      let x = turbulence.parameters_at(altitude);
      let y = single_turbulence.parameters_at(low);
      for axis in 0..3
      {
        assert_close(f64::from(y.standard_deviations[axis])
          / x.standard_deviations[axis], 1.0, 1.0e-5);
        assert_close(f64::from(y.scale_lengths[axis])
          / x.scale_lengths[axis], 1.0, 1.0e-5);
      }
    }
  }
}

#[cfg(test)]
mod golden_tests;
