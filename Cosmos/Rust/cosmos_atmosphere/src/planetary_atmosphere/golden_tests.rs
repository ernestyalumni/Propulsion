//! Golden vectors for planets, gases, layers and atmospheres (story 16).
//!
//! `tools/emit_planet_atmosphere_golden.cpp` writes
//! `golden/planet_atmosphere_*.tsv` from the C++ headers, and these tests
//! recompute every row. The two were written separately from the derivation, so
//! a difference beyond round-off is an error in one of them. The table of the
//! Earth meets every node and every point of molar mass, which each language
//! types out for itself.

use super::{
  AtmosphereState, MolarMassPoint, PlanetaryAtmosphere, UpperAtmosphereNode};
use crate::earth::us_standard_atmosphere_1976;
use crate::gas::{
  MixtureComponent, PerfectGas, SutherlandViscosity, VibrationalMode,
  AVOGADRO_CONSTANT, MOLAR_GAS_CONSTANT};
use crate::hydrostatic_layers::{
  geometric_altitude, geopotential_altitude, HydrostaticLayers, Layer,
  TemperaturePoint};
use crate::planet::{
  east_north_up, geodetic_position, gravitational_acceleration,
  gravitational_potential, position_from_geodetic, surface_frame_velocity,
  GeodeticPosition, Planet};

const PLANETS: &str =
  include_str!("../../../golden/planet_atmosphere_planets.tsv");
const GRAVITY: &str =
  include_str!("../../../golden/planet_atmosphere_gravity.tsv");
const GEODETIC: &str =
  include_str!("../../../golden/planet_atmosphere_geodetic.tsv");
const POSITION: &str =
  include_str!("../../../golden/planet_atmosphere_position.tsv");
const GAS: &str = include_str!("../../../golden/planet_atmosphere_gas.tsv");
const LAYERS: &str =
  include_str!("../../../golden/planet_atmosphere_layers.tsv");
const EARTH: &str = include_str!("../../../golden/planet_atmosphere_earth.tsv");
const INVENTED: &str =
  include_str!("../../../golden/planet_atmosphere_invented.tsv");

/// Both languages do the same operations in the same order, and neither fuses a
/// product with a sum. So whatever needs only the four operations and square
/// roots has the same bits. The bound, four units of round-off, leaves room for
/// another order.
const ARITHMETIC: f64 = 1.0e-15;
/// A sine, an arctangent or a hyperbolic sine from another library may differ
/// in the last digit. No result here holds more than two of them.
const ELEMENTARY: f64 = 2.0e-15;
/// The pressure is an exponential whose argument, summed over the layers,
/// reaches 13. One unit in each logarithm makes 13 units, and each layer adds
/// one for its exponential.
const EXPONENTIAL: f64 = 1.0e-14;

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

/// Within `tolerance` times `scale`, or the same infinity.
fn assert_close(
  actual: f64,
  expected: f64,
  tolerance: f64,
  scale: f64,
  context: &str)
{
  assert!(
    actual == expected || (actual - expected).abs() <= tolerance * scale,
    "{context}: rust {actual:e} and c++ {expected:e} differ by {:e} of {scale:e}",
    (actual - expected).abs() / scale);
}

fn planet(name: &str) -> Planet<f64>
{
  match name
  {
    "earth" => Planet::earth(),
    "mars" => Planet::mars(),
    "mars_level" => Planet::mars().with_level_flattening(),
    "flat" => Planet::new(1.0e14, 6.0e6, 0.3, 0.05, 3.0e-4, 2.5).unwrap(),
    other => panic!("unknown planet {other}"),
  }
}

#[test]
fn planets_have_the_constants_of_the_cpp_twin()
{
  let table = rows(PLANETS);
  assert_eq!(table.len(), 4);
  for (name, expected) in table
  {
    let planet = planet(name);
    let actual = [
      planet.gravitational_parameter,
      planet.equatorial_radius,
      planet.flattening,
      planet.second_zonal_harmonic,
      planet.rotation_rate,
      planet.standard_gravity,
      planet.polar_radius(),
      planet.first_eccentricity_squared(),
      planet.level_flattening(),
    ];
    for (i, (a, e)) in actual.iter().zip(&expected).enumerate()
    {
      // The level flattening is 1 less a number close to 1.
      let scale = if i == 8 { 1.0 } else { e.abs() };
      assert_close(*a, *e, ARITHMETIC, scale, &format!("{name} {i}"));
    }
  }
}

#[test]
fn gravity_agrees_with_the_cpp_twin()
{
  let table = rows(GRAVITY);
  assert_eq!(table.len(), 220);
  for (name, x) in table
  {
    let planet = planet(name);
    let position = [x[0], x[1], x[2]];
    let context = format!("{name} {position:?}");
    let potential = gravitational_potential(&planet, &position);
    assert_close(potential, x[3], ARITHMETIC, x[3].abs(), &context);
    let gravity = gravitational_acceleration(&planet, &position);
    let velocity = surface_frame_velocity(&planet, &position);
    let magnitude = (x[4] * x[4] + x[5] * x[5] + x[6] * x[6]).sqrt();
    for i in 0..3
    {
      assert_close(gravity[i], x[4 + i], ARITHMETIC, magnitude, &context);
    }
    for i in 0..2
    {
      assert_close(velocity[i], x[7 + i], ARITHMETIC, x[7 + i].abs(), &context);
    }
    assert_eq!(velocity[2], 0.0);
  }
}

#[test]
fn geodetic_coordinates_agree_with_the_cpp_twin()
{
  let table = rows(GEODETIC);
  assert_eq!(table.len(), 224);
  for (name, x) in table
  {
    let planet = planet(name);
    let position = [x[0], x[1], x[2]];
    let found = geodetic_position(&planet, &position);
    let context = format!("{name} {position:?}");
    assert_close(found.latitude, x[3], ELEMENTARY, 1.0, &context);
    assert_close(found.longitude, x[4], ELEMENTARY, 1.0, &context);
    let scale = planet.equatorial_radius.max(x[5]);
    assert_close(found.altitude, x[5], ARITHMETIC, scale, &context);
  }
}

#[test]
fn positions_and_local_axes_agree_with_the_cpp_twin()
{
  let table = rows(POSITION);
  assert_eq!(table.len(), 112);
  for (name, x) in table
  {
    let geodetic =
      GeodeticPosition { latitude: x[0], longitude: x[1], altitude: x[2] };
    let context = format!("{name} {geodetic:?}");
    let position = position_from_geodetic(&planet(name), &geodetic);
    let radius = (x[3] * x[3] + x[4] * x[4] + x[5] * x[5]).sqrt();
    let axes = east_north_up(&geodetic);
    for i in 0..3
    {
      assert_close(position[i], x[3 + i], ELEMENTARY, radius, &context);
      for j in 0..3
      {
        assert_close(axes[i][j], x[6 + 3 * i + j], ELEMENTARY, 1.0, &context);
      }
    }
  }
}

/// Carbon dioxide with its vibrations, as in the emitter.
fn carbon_dioxide() -> PerfectGas<f64>
{
  PerfectGas::new(
    MOLAR_GAS_CONSTANT,
    AVOGADRO_CONSTANT,
    0.0440095,
    1.4,
    SutherlandViscosity::from_reference(1.37e-5, 273.15, 222.0).unwrap(),
    4.6e-10).unwrap()
    .with_vibrational_modes(&[
      VibrationalMode { temperature: 960.2, weight: 2.0 },
      VibrationalMode { temperature: 1918.0, weight: 1.0 },
      VibrationalMode { temperature: 3380.0, weight: 1.0 },
    ]).unwrap()
}

/// The invented mixture of the emitter. Not a model of Mars.
fn invented_mixture() -> PerfectGas<f64>
{
  let component = |mole_fraction, molar_mass, heat_capacity_ratio|
    MixtureComponent { mole_fraction, molar_mass, heat_capacity_ratio };
  PerfectGas::from_composition(
    MOLAR_GAS_CONSTANT,
    AVOGADRO_CONSTANT,
    &[
      component(0.9505, 0.0440095, 1.4),
      component(0.0295, 0.0280134, 1.4),
      component(0.0196, 0.039948, 5.0 / 3.0),
    ],
    SutherlandViscosity::new(1.6e-6, 222.0).unwrap(),
    4.5e-10).unwrap()
    .with_vibrational_modes(&[
      VibrationalMode { temperature: 960.2, weight: 1.901 },
      VibrationalMode { temperature: 1918.0, weight: 0.9505 },
    ]).unwrap()
}

#[test]
fn gases_agree_with_the_cpp_twin()
{
  let table = rows(GAS);
  assert_eq!(table.len(), 54);
  let standard_air = *us_standard_atmosphere_1976::<f64>().gas();
  for (name, x) in table
  {
    let gas = match name
    {
      "standard_air" => standard_air,
      "carbon_dioxide" => carbon_dioxide(),
      "invented_mixture" => invented_mixture(),
      other => panic!("unknown gas {other}"),
    };
    let (temperature, pressure, molar_mass) = (x[0], x[1], x[2]);
    let actual = [
      gas.molar_mass(),
      gas.heat_capacity_ratio(temperature),
      gas.density(temperature, pressure, molar_mass),
      gas.speed_of_sound(temperature, molar_mass),
      gas.dynamic_viscosity(temperature),
      gas.mean_free_path(temperature, pressure),
    ];
    for (i, (a, e)) in actual.iter().zip(&x[3..]).enumerate()
    {
      let context = format!("{name} {i} at {temperature} K, {pressure} Pa");
      assert_close(*a, *e, ELEMENTARY, e.abs(), &context);
    }
  }
}

const INVENTED_GRAVITY: f64 = 3.7187;
const INVENTED_RADIUS: f64 = 3_380_500.0;

fn invented_layers() -> HydrostaticLayers<f64>
{
  let points = [
    (-8000.0, 238.0), (2000.0, 214.0), (28_000.0, 171.0), (28_500.0, 171.0),
    (55_000.0, 146.0)]
    .map(|(altitude, temperature)| TemperaturePoint { altitude, temperature });
  HydrostaticLayers::through_temperatures(
    &invented_mixture(), INVENTED_GRAVITY, INVENTED_RADIUS, &points, 1.0)
    .unwrap()
    .with_pressure_at(geopotential_altitude(INVENTED_RADIUS, -2500.0), 790.0)
    .unwrap()
}

#[test]
fn layers_agree_with_the_cpp_twin()
{
  let table = rows(LAYERS);
  assert_eq!(table.len(), 122);
  let sounding = invented_layers();
  for (kind, x) in table
  {
    let (lapse_rate, base_temperature, altitude) = (x[0], x[1], x[2]);
    let context = format!("{kind} {:?}", &x[..3]);
    let column = match kind
    {
      "layer" => HydrostaticLayers::new(
        &invented_mixture(), INVENTED_GRAVITY, INVENTED_RADIUS,
        &[Layer { base_altitude: -1000.0, lapse_rate }],
        base_temperature, 700.0).unwrap(),
      "sounding" => sounding,
      "altitude" =>
      {
        let geopotential = geopotential_altitude(INVENTED_RADIUS, altitude);
        let back = geometric_altitude(INVENTED_RADIUS, geopotential);
        assert_close(geopotential, x[3], ARITHMETIC, x[3].abs(), &context);
        assert_close(back, x[4], ARITHMETIC, x[4].abs(), &context);
        continue;
      }
      other => panic!("unknown kind {other}"),
    };
    let state = column.state(altitude);
    assert_close(
      state.molecular_scale_temperature, x[3], ARITHMETIC, x[3], &context);
    assert_close(state.pressure, x[4], EXPONENTIAL, x[4], &context);
  }
}

/// Rows of density multiplier, altitude and the eight fields of the state.
fn assert_same_air(atmosphere: &PlanetaryAtmosphere<f64>, table: &str)
{
  for (multiplier, x) in rows(table)
  {
    let AtmosphereState {
      temperature, pressure, density, molar_mass, heat_capacity_ratio,
      speed_of_sound, dynamic_viscosity, mean_free_path,
    } = atmosphere
      .with_density_multiplier(multiplier.parse().unwrap()).unwrap()
      .state_at_altitude(x[0]);
    let actual = [
      temperature, pressure, density, molar_mass, heat_capacity_ratio,
      speed_of_sound, dynamic_viscosity, mean_free_path];
    for (i, (a, e)) in actual.iter().zip(&x[1..]).enumerate()
    {
      let tolerance = match i { 1 | 2 | 7 => EXPONENTIAL, _ => ELEMENTARY };
      let context = format!("field {i} at {} m times {multiplier}", x[0]);
      assert_close(*a, *e, tolerance, e.abs(), &context);
    }
  }
}

#[test]
fn standard_atmosphere_agrees_with_the_cpp_twin()
{
  assert_eq!(rows(EARTH).len(), 193);
  assert_same_air(&us_standard_atmosphere_1976(), EARTH);
}

#[test]
fn invented_atmosphere_agrees_with_the_cpp_twin()
{
  assert_eq!(rows(INVENTED).len(), 64);
  let molar_masses = [
    (60_000.0, 0.0434), (72_000.0, 0.0433), (85_000.0, 0.0431)]
    .map(|(altitude, molar_mass)| MolarMassPoint { altitude, molar_mass });
  let nodes = [
    (110_000.0, 138.0, 0.0428, 2.1e-8),
    (140_000.0, 175.0, 0.0405, 6.5e-10),
    (200_000.0, 205.0, 0.0310, 1.4e-11)]
    .map(|(altitude, temperature, molar_mass, density)|
      UpperAtmosphereNode { altitude, temperature, molar_mass, density });
  let atmosphere = PlanetaryAtmosphere::new(
    &invented_layers(), &molar_masses, 80_000.0, &nodes).unwrap();
  assert_same_air(&atmosphere, INVENTED);
}
