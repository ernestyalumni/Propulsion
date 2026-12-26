//! Golden vectors for the Martian atmosphere (story 16).
//!
//! `tools/emit_mars_golden.cpp` writes `golden/mars_*.tsv` from the C++ header,
//! and these tests recompute every row. The two were written separately from
//! the derivation, and each types out every table for itself. The vectors meet
//! every row of every table, at the row and between it and the next.

use super::{
  altitude_above_level_ellipsoid, dispersed_state, insight_design_wind,
  kennedy_density_uncertainty, mars_density_uncertainty, reference_atmosphere,
  DensityDispersion, DensityUncertainty, MarsDensityBase, MarsSeason,
  PressureStation};
use cosmos_numerical::random::RandomStream;

const AIR: &str = include_str!("../../../golden/mars_air.tsv");
const PRESSURE: &str = include_str!("../../../golden/mars_pressure.tsv");
const WIND: &str = include_str!("../../../golden/mars_wind.tsv");
const UNCERTAINTY: &str = include_str!("../../../golden/mars_uncertainty.tsv");
const DISPERSION: &str = include_str!("../../../golden/mars_dispersion.tsv");

/// Sums and products of a few numbers, and one elementary function whose
/// library may round it the other way.
const ELEMENTARY: f64 = 2.0e-15;
/// A pressure is an exponential whose argument, summed over the layers, reaches
/// 13, and a unit in each logarithm makes 13 units. A season divides two such
/// pressures and multiplies by a third.
const EXPONENTIAL: f64 = 3.0e-14;
/// A knot of the short part adds up normal numbers with weights 0.73^m, whose
/// sum is 3.7. A normal number, at most 6.8, is a product of three elementary
/// functions, and the angle under the cosine reaches 2 pi: ten units in all.
const RANDOM: f64 = 3.0e-14;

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

/// Within `tolerance` times `scale`.
fn assert_close(
  actual: f64,
  expected: f64,
  tolerance: f64,
  scale: f64,
  context: &str)
{
  assert!((actual - expected).abs() <= tolerance * scale,
    "{context}: rust {actual:e} and c++ {expected:e} differ by {:e} of {scale:e}",
    (actual - expected).abs() / scale);
}

#[test]
fn air_agrees_with_the_cpp_twin()
{
  let table = rows(AIR);
  assert_eq!(table.len(), 525);
  for (column, row) in table
  {
    let (solar_longitude, dust, altitude) = (row[0], row[1], row[2]);
    let atmosphere = match column
    {
      "reference" => reference_atmosphere(),
      "season" => MarsSeason::new(solar_longitude, dust).unwrap().atmosphere(),
      other => panic!("unknown column {other}"),
    };
    let state =
      atmosphere.state_at_altitude(altitude_above_level_ellipsoid(altitude));
    let actual = [
      (state.temperature, ELEMENTARY),
      (state.pressure, EXPONENTIAL),
      (state.density, EXPONENTIAL),
      (state.molar_mass, ELEMENTARY),
      (state.heat_capacity_ratio, ELEMENTARY),
      (state.speed_of_sound, ELEMENTARY),
      (state.dynamic_viscosity, ELEMENTARY),
      (state.mean_free_path, EXPONENTIAL)];
    for (i, ((value, tolerance), expected)) in
      actual.into_iter().zip(&row[3..]).enumerate()
    {
      assert_close(value, *expected, tolerance, *expected,
        &format!("{column} {solar_longitude} {dust} {altitude} {i}"));
    }
  }
}

#[test]
fn barometers_agree_with_the_cpp_twin()
{
  let table = rows(PRESSURE);
  assert_eq!(table.len(), 75);
  for (name, row) in table
  {
    let station = match name
    {
      "viking_1" => PressureStation::Viking1,
      "viking_2" => PressureStation::Viking2,
      "insight" => PressureStation::InSight,
      other => panic!("unknown station {other}"),
    };
    assert_eq!(station.altitude_above_areoid::<f64>(), row[1]);
    assert_close(
      station.pressure(row[0]), row[2], ELEMENTARY, row[2], name);
  }
}

#[test]
fn design_wind_agrees_with_the_cpp_twin()
{
  let table = rows(WIND);
  assert_eq!(table.len(), 265);
  for (_, row) in table
  {
    let wind = insight_design_wind(row[0], row[1]).unwrap()
      .wind_at(altitude_above_level_ellipsoid(row[2]));
    let velocity = wind.velocity();
    let context = format!("{} {} {}", row[0], row[1], row[2]);
    // Continued over several rows a direction is a sum of a few terms near pi.
    let turn = 2.0 * core::f64::consts::PI;
    assert_close(wind.speed, row[3], ELEMENTARY, row[3], &context);
    assert_close(wind.direction, row[4], ELEMENTARY, turn, &context);
    // The angle has the round-off of a turn, so the components have it of the
    // speed.
    assert_close(
      velocity[0], row[5], ELEMENTARY * turn, row[3], &context);
    assert_close(
      velocity[1], row[6], ELEMENTARY * turn, row[3], &context);
  }
}

fn uncertainty(name: &str) -> DensityUncertainty<f64>
{
  match name
  {
    "mars_reference" => mars_density_uncertainty(MarsDensityBase::Reference),
    "mars_season" => mars_density_uncertainty(MarsDensityBase::Season),
    "kennedy" => kennedy_density_uncertainty(),
    other => panic!("unknown table {other}"),
  }
}

#[test]
fn deviations_agree_with_the_cpp_twin()
{
  let table = rows(UNCERTAINTY);
  assert_eq!(table.len(), 2 * 63 + 35);
  for (name, row) in table
  {
    let uncertainty = uncertainty(name);
    let context = format!("{name} {}", row[0]);
    // Over Kennedy a deviation is a difference of logarithms of numbers near
    // 1, so its round-off is that of 1 and not its own.
    assert_close(
      uncertainty.long_deviation(row[0]), row[1], ELEMENTARY, 1.0, &context);
    assert_close(
      uncertainty.short_deviation(row[0]), row[2], ELEMENTARY, 1.0, &context);
  }
}

#[test]
fn dispersions_agree_with_the_cpp_twin()
{
  let table = rows(DISPERSION);
  assert_eq!(table.len(), 3 * 131);
  let atmosphere = reference_atmosphere();
  for (name, row) in table
  {
    let stream = RandomStream {
      seed: ((row[0] as u64) << 32) | row[1] as u64,
      trajectory: row[2] as u32,
      channel: row[3] as u32,
    };
    let altitude = row[4];
    let uncertainty = uncertainty(name);
    let dispersion = DensityDispersion::sample(&stream);
    let factor = dispersion.density_factor(&uncertainty, altitude);
    let state =
      dispersed_state(&atmosphere.state_at_altitude(altitude), factor);
    let context = format!("{name} {} {altitude}", stream.trajectory);
    assert_close(dispersion.long_part(), row[5], RANDOM, 1.0, &context);
    assert_close(
      dispersion.short_part(altitude), row[6], RANDOM, 1.0, &context);
    assert_close(
      dispersion.logarithm(&uncertainty, altitude), row[7], RANDOM, 1.0,
      &context);
    assert_close(factor, row[8], RANDOM, row[8], &context);
    for (value, expected) in
      [(state.pressure, row[9]), (state.density, row[10]),
        (state.mean_free_path, row[11])]
    {
      assert_close(
        value, expected, EXPONENTIAL + RANDOM, expected, &context);
    }
  }
}
