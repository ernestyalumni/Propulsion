//! Golden vectors for random numbers, wind, turbulence and the flight condition
//! (story 16).
//!
//! `tools/emit_wind_golden.cpp` writes `golden/wind_*.tsv` from the C++
//! headers, and these tests recompute every row. The two were written
//! separately from the derivation, so a difference beyond round-off is an error
//! in one of them. The tables of the profiles and of the turbulence meet every
//! number taken from a source, which each language types out for itself.

use super::{
  design_gust_speed, gust_speed_in_turbulence, kennedy_launch_wind,
  kennedy_wind_envelope, local_to_inertial, mars_gram_2010_wind,
  turbulence_normals, turbulence_velocity, DrydenParameters, DrydenState,
  EarthTurbulence, HorizontalWind, KennedySurfaceWind,
  LogarithmicSurfaceLayer, OneMinusCosineGust, TurbulenceSeverity,
  WindPercentile, WindProfile};
use crate::earth::us_standard_atmosphere_1976;
use crate::flight_condition::{
  aerodynamic_angles, body_velocity, flight_condition};
use crate::planet::{GeodeticPosition, Planet};
use cosmos_numerical::linear_algebra::fixed_size::{norm, Quaternion};
use cosmos_numerical::random::RandomStream;

const RANDOM: &str = include_str!("../../../golden/wind_random.tsv");
const PROFILES: &str = include_str!("../../../golden/wind_profiles.tsv");
const SURFACE: &str = include_str!("../../../golden/wind_surface.tsv");
const GUST: &str = include_str!("../../../golden/wind_gust.tsv");
const TURBULENCE: &str = include_str!("../../../golden/wind_turbulence.tsv");
const DRYDEN: &str = include_str!("../../../golden/wind_dryden.tsv");
const FLIGHT: &str = include_str!("../../../golden/wind_flight.tsv");

/// Both languages do the same operations in the same order, and neither fuses a
/// product with a sum. What is left is the last digit of a logarithm, a power,
/// a sine or an arctangent from another library. No number here holds more than
/// four of them with a weight of one.
const ROUND_OFF: f64 = 2.0e-15;
/// The state of the turbulence after a step has the exponential of the path
/// four times and the square root of a sum of gamma functions, each of which
/// has it again. The errors of earlier steps decay.
const STEP: f64 = 1.0e-14;
/// A position on the ellipsoid holds four sines and cosines, and the speed in
/// it is a difference of numbers as large as the surface's.
const POSITION: f64 = 4.0e-15;

/// Names and numbers of a row. The header says what they are.
fn rows(table: &str) -> Vec<(&str, Vec<f64>)>
{
  table.lines()
    .filter(|line| !line.starts_with('#'))
    .skip(1)
    .map(|line| {
      let (name, numbers) = line.split_once('\t').expect("golden row");
      (name, numbers.split('\t')
        .map(|field| field.parse().expect("golden number"))
        .collect())
    })
    .collect()
}

/// Every number within `tolerance` times `scale`.
fn assert_all_close(
  actual: &[f64],
  expected: &[f64],
  tolerance: f64,
  scale: f64,
  context: &str)
{
  assert_eq!(actual.len(), expected.len());
  for (i, (a, e)) in actual.iter().zip(expected).enumerate()
  {
    assert!((a - e).abs() <= tolerance * scale,
      "{context}, number {i}: rust {a:e} and c++ {e:e} differ by {:e} of \
      {scale:e}", (a - e).abs() / scale);
  }
}

#[test]
fn random_numbers_agree_with_the_cpp_twin()
{
  let mut count = 0;
  for line in RANDOM.lines().skip(2)
  {
    let fields: Vec<&str> = line.split('\t').collect();
    let integers: Vec<u32> =
      fields[1..9].iter().map(|field| field.parse().unwrap()).collect();
    let [trajectory, channel, step, block] = [0, 1, 2, 3].map(|i| integers[i]);
    // The seed has more digits than an f64.
    let stream =
      RandomStream { seed: fields[0].parse().unwrap(), trajectory, channel };
    assert_eq!(stream.words(step, block), integers[4..], "{line}");
    let expected: Vec<f64> =
      fields[9..].iter().map(|field| field.parse().unwrap()).collect();
    // A pair comes from one radius, which is at most 6.77.
    assert_all_close(&stream.standard_normals(step, block), &expected,
      ROUND_OFF, 6.77, line);
    count += 1;
  }
  assert_eq!(count, 35);
}

fn profile(name: &str) -> WindProfile<f64>
{
  let west = 270.0_f64.to_radians();
  let envelope = |percentile| kennedy_wind_envelope(percentile, west).unwrap();
  match name
  {
    "kennedy_50" => envelope(WindPercentile::Fifty),
    "kennedy_75" => envelope(WindPercentile::SeventyFive),
    "kennedy_90" => envelope(WindPercentile::Ninety),
    "kennedy_95" => envelope(WindPercentile::NinetyFive),
    "kennedy_99" => envelope(WindPercentile::NinetyNine),
    "launch" =>
      kennedy_launch_wind(WindPercentile::NinetyNine, west, 3.0).unwrap(),
    "mars" => mars_gram_2010_wind(),
    "invented" => WindProfile::new(
      &[-400.0, 1000.0, 2500.0, 4000.0, 7000.0, 9000.0],
      &[4.0, 9.0, 0.0, 30.0, 25.0, 8.0],
      &[6.1, 0.2, -3.0, 3.2, -6.2, 6.28]).unwrap(),
    other => panic!("unknown profile {other}"),
  }
}

#[test]
fn wind_profiles_agree_with_the_cpp_twin()
{
  let table = rows(PROFILES);
  assert_eq!(table.len(), 464);
  for (name, x) in table
  {
    let wind = profile(name).wind_at(x[0]);
    let context = format!("{name} at {} m", x[0]);
    assert_all_close(&[wind.speed], &x[1..2], ROUND_OFF, x[1], &context);
    assert_all_close(&[wind.direction], &x[2..3], ROUND_OFF, 6.3, &context);
    let [east, north, up] = wind.velocity();
    // The angle of a full turn has the last digit of 6.3.
    assert_all_close(&[east, north], &x[3..], ROUND_OFF, 6.3 * x[1], &context);
    assert_eq!(up, 0.0);
  }
}

#[test]
fn the_wind_near_the_ground_agrees_with_the_cpp_twin()
{
  let table = rows(SURFACE);
  assert_eq!(table.len(), 54);
  for (law, x) in table
  {
    let height = x[3];
    let actual = match law
    {
      "kennedy" =>
      {
        let wind = KennedySurfaceWind::new(x[0]).unwrap();
        [wind.mean_speed(height), wind.peak_speed(height),
          wind.gust_factor(height), 0.0]
      }
      "logarithmic" =>
      {
        let wind = LogarithmicSurfaceLayer::new(x[0], x[1], x[2]).unwrap();
        [wind.mean_speed(height), 0.0, 0.0, wind.friction_velocity()]
      }
      other => panic!("unknown law {other}"),
    };
    let context = format!("{law} {:?}", &x[..4]);
    for i in 0..4
    {
      // The power of a small number multiplies the error of its exponent by
      // the logarithm, at most 8.5 here.
      assert_all_close(&actual[i..=i], &x[4 + i..=4 + i], 2.0 * ROUND_OFF,
        x[4 + i], &context);
    }
  }
}

#[test]
fn gusts_agree_with_the_cpp_twin()
{
  let table = rows(GUST);
  assert_eq!(table.len(), 116);
  for (kind, x) in table
  {
    let (position, expected) = (x[4], x[5]);
    let (actual, scale) = match kind
    {
      "shape" => (
        OneMinusCosineGust::new(x[0], x[1], x[2], x[3]).unwrap()
          .speed(position), x[0]),
      "design" => (design_gust_speed(position), 9.0),
      "turbulence" =>
        (gust_speed_in_turbulence(x[0], x[1], position, x[2]), expected),
      other => panic!("unknown kind {other}"),
    };
    assert_all_close(&[actual], &[expected], ROUND_OFF, scale,
      &format!("{kind} {x:?}"));
  }
}

#[test]
fn turbulence_against_altitude_agrees_with_the_cpp_twin()
{
  let table = rows(TURBULENCE);
  assert_eq!(table.len(), 132);
  for (name, x) in table
  {
    let severity = match name
    {
      "light" => TurbulenceSeverity::Light,
      "moderate" => TurbulenceSeverity::Moderate,
      "severe" => TurbulenceSeverity::Severe,
      other => panic!("unknown severity {other}"),
    };
    let DrydenParameters { standard_deviations, scale_lengths } =
      EarthTurbulence::new(severity, x[0]).unwrap().parameters_at(x[1]);
    let context = format!("{name} at {} m", x[1]);
    for i in 0..3
    {
      assert_all_close(&standard_deviations[i..=i], &x[2 + i..=2 + i],
        ROUND_OFF, x[2 + i], &context);
      assert_all_close(&scale_lengths[i..=i], &x[5 + i..=5 + i], ROUND_OFF,
        x[5 + i], &context);
    }
  }
}

#[test]
fn paths_through_turbulence_agree_with_the_cpp_twin()
{
  let table = rows(DRYDEN);
  assert_eq!(table.len(), 70);
  let mut state = DrydenState::stationary(&[0.0; 6]);
  for (trajectory, x) in table
  {
    let step = x[0] as u32;
    let stream = RandomStream {
      seed: 2026, trajectory: trajectory.parse().unwrap(), channel: 4 };
    let normals = turbulence_normals(&stream, step);
    let parameters =
      DrydenParameters::new(&[x[5], x[6], x[7]], &[x[2], x[3], x[4]]).unwrap();
    // The state of one row is the start of the next.
    state = if step == 0 { DrydenState::stationary(&normals) }
      else { state.advanced(x[1], &parameters.scale_lengths, &normals) };
    let context = format!("trajectory {trajectory}, step {step}");
    let velocity = turbulence_velocity(
      &HorizontalWind { speed: 12.0, direction: x[8] }, &parameters, &state,
      &[x[9], x[10], x[11]]);
    // A state is a normal number, and a velocity one times sigma.
    assert_all_close(&state.first, &x[12..15], STEP, 1.0, &context);
    assert_all_close(&state.second, &x[15..18], STEP, 1.0, &context);
    assert_all_close(&velocity, &x[18..21], STEP, 3.9, &context);
  }
}

#[test]
fn flight_conditions_agree_with_the_cpp_twin()
{
  let atmosphere = us_standard_atmosphere_1976::<f64>();
  let table = rows(FLIGHT);
  assert_eq!(table.len(), 90);
  for (name, x) in table
  {
    let planet = match name
    {
      "earth" => Planet::earth(),
      "mars_level" => Planet::mars().with_level_flattening(),
      other => panic!("unknown planet {other}"),
    };
    let place =
      GeodeticPosition { latitude: x[0], longitude: x[1], altitude: x[2] };
    let wind = local_to_inertial(&place, &[x[3], x[4], x[5]]);
    let velocity = [x[6], x[7], x[8]];
    let attitude: Quaternion<f64> = [x[9], x[10], x[11], x[12]];
    let position = [x[13], x[14], x[15]];
    let condition =
      flight_condition(&planet, &atmosphere, &wind, &position, &velocity);
    let context = format!("{name} {place:?} {velocity:?}");

    let radius = norm(&position);
    assert_all_close(
      &[condition.altitude], &x[16..17], POSITION, radius, &context);
    // The altitude is a small difference of large lengths, and the air of
    // sea level thins out over 6 km at the least.
    let air = POSITION * (1.0 + radius / 6.0e3);
    let speed = x[20].max(norm(&velocity) + 1.0);
    assert_all_close(&condition.air_relative_velocity, &x[17..20], POSITION,
      speed, &context);
    assert_all_close(&[condition.airspeed], &x[20..21], POSITION, speed,
      &context);
    let actual = [condition.dynamic_pressure, condition.mach,
      condition.reynolds_number(9.0), condition.knudsen_number(9.0)];
    for (i, a) in actual.iter().enumerate()
    {
      assert_all_close(&[*a], &x[21 + i..=21 + i], air, x[21 + i], &context);
    }
    let body = condition.body_air_relative_velocity(&attitude);
    let angles = aerodynamic_angles(&body);
    // An angle of attack is as uncertain as the ratio of the airspeed to the
    // part of it in the symmetry plane.
    assert_all_close(&[angles.angle_of_attack], &x[25..26],
      POSITION / x[26].cos(), 6.3 * speed / x[20], &context);
    assert_all_close(&[angles.sideslip], &x[26..27], POSITION, speed / x[20],
      &context);
    assert_all_close(&body_velocity(condition.airspeed, &angles), &x[27..30],
      POSITION, 6.3 * speed, &context);
    assert_all_close(&body, &x[27..30], POSITION, 6.3 * speed, &context);
  }
}
