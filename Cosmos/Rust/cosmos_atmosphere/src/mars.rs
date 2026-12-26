//! The Martian atmosphere: a reference column, its season and dust, a design
//! wind, and the scatter of density from flight to flight.
//!
//! Derivation, tables and comparisons:
//! `documents/derivations/MarsAtmosphere.md`. Mars gives data to
//! `PlanetaryAtmosphere` and `WindProfile` and adds no atmosphere of its own.
//!
//! Every function takes the altitude above the level ellipsoid,
//! `Planet::mars().with_level_flattening()`. The tables here are in altitude
//! above the areoid, as their sources print them, and
//! `altitude_above_level_ellipsoid` goes from one to the other.
//! C++ twin: `Atmosphere/Mars.h`.

// `!(x > 0)` also refuses a value that is not a number.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use crate::gas::{
  MixtureComponent, PerfectGas, SutherlandViscosity, VibrationalMode,
  AVOGADRO_CONSTANT, MOLAR_GAS_CONSTANT};
use crate::hydrostatic_layers::{
  geopotential_altitude, HydrostaticLayers, TemperaturePoint};
use crate::planet::{MARS_EFFECTIVE_RADIUS, MARS_STANDARD_GRAVITY};
use crate::planetary_atmosphere::{
  AtmosphereState, PlanetaryAtmosphere, UpperAtmosphereNode};
use crate::wind::{WindError, WindProfile};
use cosmos_numerical::field::RealField;
use cosmos_numerical::interpolation::fixed_table::FixedTable;
use cosmos_numerical::random::RandomStream;

/// Height of the level ellipsoid with the equatorial radius of the IAU above
/// the areoid of the MOLA altimeter, m: 3 396 190 m less the mean equatorial
/// radius of the areoid, 3 396 000 m. Section 2 of the note.
pub const LEVEL_ELLIPSOID_ABOVE_AREOID: f64 = 190.0;
/// beta of Sutherland's law, kg/(s m K^(1/2)): a fit from 120 to 300 K to the
/// viscosity of the mixture, within 2.8 %. Section 3.1.
pub const SUTHERLAND_COEFFICIENT: f64 = 1.3153e-6;
/// S of Sutherland's law, K, of the same fit.
pub const SUTHERLAND_TEMPERATURE: f64 = 158.1;
/// Diameter in m of the hard sphere that has the viscosity of the air at 139 K,
/// where the air is rare enough for a mean free path to matter. Section 3.1.
pub const COLLISION_DIAMETER: f64 = 5.33e-10;
/// Pressure of the reference 8 km below the areoid, Pa. An estimate: the least
/// squares fit to 22 published densities of section 3.3.
pub const REFERENCE_BASE_PRESSURE: f64 = 1076.5;
/// The most dust that `MarsSeason` accepts: the expected state of a global
/// storm. Section 5.2.
pub const MAXIMUM_DUST: f64 = 2.0;
/// Length over which the short part of a dispersion forgets, m.
/// NASA TM 108509, p. B-12, for altitudes to 100 km.
pub const SHORT_CORRELATION_LENGTH: f64 = 8_000.0;
/// Capacity of `DensityUncertainty`.
pub const MAXIMUM_DISPERSION_ALTITUDES: usize = 32;
/// Number of equal steps between the knots of the short part.
pub const DISPERSION_INTERVALS: usize = 64;
/// Altitude of the first knot, m.
pub const DISPERSION_BOTTOM: f64 = -10_000.0;
/// Distance between knots, m. The last one is at 150 km.
pub const DISPERSION_SPACING: f64 = 2_500.0;

const METRES_PER_KILOMETRE: f64 = 1000.0;
/// g/mol to kg/mol.
const KILOGRAMS_PER_GRAM: f64 = 1.0e-3;

/// Mole fraction, molar mass in g/mol and rigid heat-capacity ratio of CO2, N2,
/// Ar, O2 and CO. Annual means at Gale crater: Trainer and others 2019,
/// abstract. They add to 0.99849.
const COMPOSITION: [(f64, f64, f64); 5] = [
  (0.951, 44.0095, 7.0 / 5.0),
  (0.0259, 28.0134, 7.0 / 5.0),
  (0.0194, 39.948, 5.0 / 3.0),
  (0.00161, 31.9988, 7.0 / 5.0),
  (0.00058, 28.0101, 7.0 / 5.0),
];
/// Fundamentals of CO2 in 1/cm and their degeneracies. NIST CCCBDB.
const CARBON_DIOXIDE_FUNDAMENTALS: [(f64, f64); 3] =
  [(667.0, 2.0), (1333.0, 1.0), (2349.0, 1.0)];
/// Second radiation constant h c / k, cm K. NIST CODATA, exact.
const SECOND_RADIATION_CONSTANT: f64 = 1.438776877;

/// Altitude above the areoid in m, temperature in K, and how much warmer the
/// air is in a regional dust storm, K.
///
/// Temperatures: the COSPAR northern-hemisphere mean, NTRS 20070032693, Table
/// 5.1.1, whose altitudes are 2.08 km greater. The values at 2.92 km and at the
/// bottom are estimates, section 3.2. Warming: NASA/TM-2001-210935, Fig. 3-15,
/// p. 3-20; above 68 km an estimate, section 5.2. It is 0 at the joint.
const LOWER_ATMOSPHERE: [(f64, f64, f64); 12] = [
  (-8_000.0, 214.0, 10.0),
  (-2_080.0, 214.0, 10.0),
  (2_920.0, 213.0, 10.0),
  (7_920.0, 205.0, 13.0),
  (17_920.0, 188.3, 14.0),
  (27_920.0, 175.0, 13.0),
  (37_920.0, 162.4, 15.0),
  (47_920.0, 152.2, 19.0),
  (57_920.0, 144.2, 18.0),
  (67_920.0, 139.5, 14.0),
  (77_920.0, 139.0, 10.0),
  (100_000.0, 139.0, 0.0),
];

/// Altitude above the areoid in km, temperature in K, molar mass in g/mol,
/// density in kg/m^3: an estimate, from diffusive equilibrium between the joint
/// at 100 km and densities measured by MAVEN from 180 to 275 km on the day
/// side. Section 4. Above 275 km it is extrapolated.
const UPPER_ATMOSPHERE: [(f64, f64, f64, f64); 40] = [
  (105.0, 139.0, 43.43, 6.3720e-8),
  (110.0, 139.0, 43.38, 3.3024e-8),
  (115.0, 149.4, 43.33, 1.6349e-8),
  (120.0, 158.8, 43.28, 8.5424e-9),
  (125.0, 167.3, 43.23, 4.6612e-9),
  (130.0, 175.0, 43.17, 2.6353e-9),
  (135.0, 181.9, 43.10, 1.5337e-9),
  (140.0, 188.2, 42.91, 9.1351e-10),
  (145.0, 193.9, 42.70, 5.5619e-10),
  (150.0, 199.1, 42.44, 3.4517e-10),
  (155.0, 203.7, 42.14, 2.1785e-10),
  (160.0, 208.0, 41.79, 1.3958e-10),
  (165.0, 211.8, 41.38, 9.0664e-11),
  (170.0, 215.3, 40.91, 5.9630e-11),
  (175.0, 218.4, 40.36, 3.9678e-11),
  (180.0, 221.3, 39.74, 2.6693e-11),
  (185.0, 223.9, 39.03, 1.8147e-11),
  (190.0, 226.2, 38.24, 1.2462e-11),
  (195.0, 228.4, 37.35, 8.6446e-12),
  (200.0, 230.3, 36.37, 6.0560e-12),
  (210.0, 233.6, 34.18, 3.0625e-12),
  (220.0, 236.4, 31.73, 1.6135e-12),
  (230.0, 238.7, 29.16, 8.8723e-13),
  (240.0, 240.6, 26.62, 5.0990e-13),
  (250.0, 242.2, 24.24, 3.0641e-13),
  (260.0, 243.5, 22.12, 1.9232e-13),
  (270.0, 244.5, 20.28, 1.2573e-13),
  (280.0, 245.4, 18.71, 8.5269e-14),
  (290.0, 246.2, 17.38, 5.9715e-14),
  (300.0, 246.8, 16.22, 4.2978e-14),
  (310.0, 247.3, 15.21, 3.1652e-14),
  (320.0, 247.8, 14.30, 2.3766e-14),
  (330.0, 248.1, 13.46, 1.8140e-14),
  (340.0, 248.4, 12.67, 1.4043e-14),
  (350.0, 248.7, 11.93, 1.1007e-14),
  (360.0, 248.9, 11.23, 8.7257e-15),
  (370.0, 249.1, 10.55, 6.9896e-15),
  (380.0, 249.2, 9.91, 5.6545e-15),
  (390.0, 249.3, 9.31, 4.6182e-15),
  (400.0, 249.4, 8.74, 3.8073e-15),
];

/// Altitude above the areoid in km; velocity of the air toward the east, and
/// toward the north, in m/s: 3 sigma below the mean, the mean, 3 sigma above.
///
/// The set that InSight was designed for, 4.5 N, solar longitude 296 degrees,
/// early afternoon. NTRS 20200003204, Fig. 7, read by pixel. Constant above.
#[allow(clippy::type_complexity)]
const INSIGHT_DESIGN_WIND: [(f64, [f64; 3], [f64; 3]); 26] = [
  (-2.0, [-21.1, 0.0, 21.6], [-28.7, -2.2, 20.9]),
  (0.0, [-24.5, -1.6, 21.4], [-27.5, -3.2, 21.0]),
  (2.0, [-37.7, -6.4, 22.0], [-20.9, -2.6, 14.9]),
  (4.0, [-45.0, -10.9, 23.6], [-22.0, -2.9, 16.7]),
  (6.0, [-49.3, -11.4, 26.1], [-26.4, 0.4, 25.3]),
  (8.0, [-51.8, -12.7, 25.0], [-23.8, 6.7, 38.0]),
  (10.0, [-53.0, -14.3, 23.2], [-15.0, 10.9, 35.5]),
  (12.0, [-54.8, -17.3, 20.0], [-5.7, 11.0, 29.3]),
  (14.0, [-58.0, -17.5, 27.3], [-12.0, 7.1, 25.5]),
  (16.0, [-60.0, -16.1, 29.8], [-20.7, 2.3, 27.9]),
  (18.0, [-60.2, -13.6, 30.0], [-24.5, -3.4, 19.4]),
  (20.0, [-57.5, -10.7, 31.1], [-26.0, -6.4, 13.8]),
  (22.0, [-48.9, -10.7, 27.7], [-28.0, -5.8, 15.2]),
  (24.0, [-51.4, -13.6, 30.0], [-23.3, -3.2, 15.5]),
  (26.0, [-63.6, -16.4, 31.1], [-17.9, -1.3, 15.5]),
  (28.0, [-78.0, -20.5, 34.5], [-17.0, -0.6, 16.2]),
  (30.0, [-92.0, -26.8, 33.0], [-17.5, 0.6, 18.9]),
  (32.0, [-106.4, -37.7, 30.5], [-18.4, 3.1, 24.4]),
  (34.0, [-120.7, -48.9, 23.0], [-18.4, 5.5, 29.7]),
  (36.0, [-141.0, -61.4, 15.7], [-17.7, 8.7, 33.1]),
  (38.0, [-157.0, -70.5, 21.1], [-13.7, 12.0, 38.3]),
  (40.0, [-172.0, -75.5, 24.3], [-16.1, 14.2, 44.1]),
  (42.0, [-192.5, -79.5, 37.5], [-19.1, 14.8, 49.7]),
  (44.0, [-203.6, -81.6, 40.5], [-24.6, 14.5, 54.7]),
  (46.0, [-195.0, -80.2, 32.0], [-28.1, 13.9, 55.5]),
  (48.0, [-186.6, -78.4, 30.2], [-28.1, 13.4, 54.8]),
];

/// Altitude above the areoid in km and standard deviations of ln(density): the
/// short part, the total without season, the total with it.
///
/// Short part: Mars-GRAM 2010, NASA/TM-2014-217499, app. C, held above 180 km.
/// Totals: estimates, smooth curves through the scatter of eight measured entry
/// profiles, and above 125 km an allowance. Section 8.2.
const DENSITY_DEVIATIONS: [(f64, f64, f64, f64); 31] = [
  (0.0, 0.020, 0.12, 0.07),
  (5.0, 0.020, 0.12, 0.07),
  (10.0, 0.023, 0.12, 0.07),
  (15.0, 0.026, 0.12, 0.07),
  (20.0, 0.031, 0.12, 0.06),
  (25.0, 0.035, 0.12, 0.07),
  (30.0, 0.041, 0.14, 0.09),
  (35.0, 0.047, 0.18, 0.14),
  (40.0, 0.054, 0.22, 0.17),
  (45.0, 0.062, 0.25, 0.21),
  (50.0, 0.072, 0.26, 0.22),
  (55.0, 0.083, 0.27, 0.24),
  (60.0, 0.096, 0.31, 0.28),
  (65.0, 0.111, 0.39, 0.36),
  (70.0, 0.127, 0.40, 0.36),
  (75.0, 0.147, 0.41, 0.36),
  (80.0, 0.170, 0.49, 0.43),
  (85.0, 0.195, 0.64, 0.58),
  (90.0, 0.226, 0.65, 0.58),
  (95.0, 0.260, 0.66, 0.58),
  (100.0, 0.300, 0.68, 0.61),
  (105.0, 0.325, 0.77, 0.70),
  (110.0, 0.350, 0.84, 0.76),
  (115.0, 0.375, 0.86, 0.79),
  (120.0, 0.400, 0.88, 0.82),
  (125.0, 0.425, 0.90, 0.85),
  (130.0, 0.451, 0.91, 0.86),
  (150.0, 0.450, 0.95, 0.92),
  (180.0, 0.450, 1.00, 1.00),
  (200.0, 0.450, 1.06, 1.06),
  (250.0, 0.450, 1.20, 1.20),
];

/// Altitude in km, and the greatest and the least density over Kennedy Space
/// Center as departures in percent from the Patrick Reference Atmosphere of
/// 1963, close to 3 standard deviations. NASA/TM-2008-215633, Table 3-14,
/// p. 3-16. The 4.5 printed at 20 km is a misprint for 7.5: section 8.3.
const KENNEDY_DENSITY_EXTREMES: [(f64, f64, f64); 17] = [
  (0.0, 12.0, -3.6),
  (2.0, 6.1, -3.0),
  (4.0, 3.7, -2.1),
  (6.0, 3.2, -2.2),
  (8.0, 3.1, -4.0),
  (10.0, 3.0, -6.8),
  (15.0, 7.0, -9.7),
  (20.0, 7.5, -6.1),
  (25.0, 5.9, -6.1),
  (30.0, 7.8, -7.3),
  (35.0, 10.3, -10.6),
  (40.0, 12.5, -14.8),
  (50.0, 16.3, -21.3),
  (60.0, 19.4, -25.4),
  (70.0, 23.6, -25.1),
  (80.0, 19.0, -18.9),
  (90.0, 10.9, -11.8),
];
/// Altitudes in km at which the density over Kennedy changes least. A cold
/// column is dense below the first and above the second, thin between them.
/// Ibid., pp. 3-17, 3-20.
const KENNEDY_ISOPYCNIC_LEVELS: [f64; 2] = [8.0, 86.0];

const _: () = assert!(
  DENSITY_DEVIATIONS.len() <= MAXIMUM_DISPERSION_ALTITUDES
    && KENNEDY_DENSITY_EXTREMES.len() <= MAXIMUM_DISPERSION_ALTITUDES);

/// An argument outside what the Martian models cover.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarsError
{
  /// Not in [0, 2 pi] rad. A larger number is in degrees.
  SolarLongitudeOutOfRange,
  /// Not in [0, 2].
  DustOutOfRange,
  /// No altitude, more than `MAXIMUM_DISPERSION_ALTITUDES`, a count that
  /// differs from that of the deviations, or altitudes that are not finite and
  /// increasing.
  AltitudesNotIncreasing,
  /// A short deviation is negative, or a deviation of ln(density) is beyond 3
  /// or not a number. A large number is in percent.
  DeviationOutOfRange,
}

/// Bound on a deviation of ln(density): a factor of 20.
const DEVIATION_BOUND: f64 = 3.0;

// ---------------------------------------------------------------------------
// The column of air.
// ---------------------------------------------------------------------------

/// The altitude above the level ellipsoid from that above the areoid, m.
/// Section 2.
pub fn altitude_above_level_ellipsoid<T: RealField>(
  altitude_above_areoid: T) -> T
{
  altitude_above_areoid - T::from_f64(LEVEL_ELLIPSOID_ABOVE_AREOID)
}

/// The same from km above the areoid.
fn level_altitude_of_kilometres<T: RealField>(kilometres: f64) -> T
{
  altitude_above_level_ellipsoid(
    T::from_f64(kilometres * METRES_PER_KILOMETRE))
}

/// The geopotential altitude in m that belongs to m above the areoid.
fn geopotential_of_areoid_altitude<T: RealField>(altitude: f64) -> T
{
  geopotential_altitude(
    T::from_f64(MARS_EFFECTIVE_RADIUS),
    altitude_above_level_ellipsoid(T::from_f64(altitude)))
}

/// The air of Mars below the homopause. Section 3.1.
///
/// Its viscosity holds from 120 to 300 K. A hot boundary layer needs another
/// fit, which the note gives.
pub fn mars_air<T: RealField>() -> PerfectGas<T>
{
  build_air().expect("the published composition forms a gas")
}

fn build_air<T: RealField>() -> Option<PerfectGas<T>>
{
  let number = T::from_f64;
  let components = COMPOSITION.map(|(fraction, molar_mass, ratio)|
    MixtureComponent {
      mole_fraction: number(fraction),
      molar_mass: number(molar_mass * KILOGRAMS_PER_GRAM),
      heat_capacity_ratio: number(ratio),
    });
  let total: f64 = COMPOSITION.iter().map(|(fraction, _, _)| fraction).sum();
  let carbon_dioxide = COMPOSITION[0].0 / total;
  let modes = CARBON_DIOXIDE_FUNDAMENTALS.map(|(wavenumber, degeneracy)|
    VibrationalMode {
      temperature: number(SECOND_RADIATION_CONSTANT * wavenumber),
      weight: number(carbon_dioxide * degeneracy),
    });
  // The fractions miss one by 1.5e-3, more than a composition may.
  let components = components.map(|component| MixtureComponent {
    mole_fraction: component.mole_fraction / number(total), ..component });
  PerfectGas::from_composition(
    number(MOLAR_GAS_CONSTANT),
    number(AVOGADRO_CONSTANT),
    &components,
    SutherlandViscosity::new(
      number(SUTHERLAND_COEFFICIENT), number(SUTHERLAND_TEMPERATURE)).ok()?,
    number(COLLISION_DIAMETER)).ok()?
    .with_vibrational_modes(&modes).ok()
}

/// The layers up to the joint for an amount of dust and a pressure in Pa at the
/// lowest point.
fn lower_layers<T: RealField>(
  dust: T,
  base_pressure: T) -> Option<HydrostaticLayers<T>>
{
  let points = LOWER_ATMOSPHERE.map(|(altitude, temperature, warming)|
    TemperaturePoint {
      altitude: geopotential_of_areoid_altitude(altitude),
      temperature: T::from_f64(temperature) + dust * T::from_f64(warming),
    });
  HydrostaticLayers::through_temperatures(
    &build_air()?,
    T::from_f64(MARS_STANDARD_GRAVITY),
    T::from_f64(MARS_EFFECTIVE_RADIUS),
    &points,
    base_pressure).ok()
}

/// The layers joined to the table above them, whose densities are multiplied by
/// a factor.
fn joined<T: RealField>(
  layers: &HydrostaticLayers<T>,
  density_factor: T) -> Option<PlanetaryAtmosphere<T>>
{
  let nodes = UPPER_ATMOSPHERE.map(
    |(altitude, temperature, molar_mass, density)| UpperAtmosphereNode {
      altitude: level_altitude_of_kilometres(altitude),
      temperature: T::from_f64(temperature),
      molar_mass: T::from_f64(molar_mass * KILOGRAMS_PER_GRAM),
      density: density_factor * T::from_f64(density),
    });
  let joint = LOWER_ATMOSPHERE[LOWER_ATMOSPHERE.len() - 1].0;
  PlanetaryAtmosphere::new(
    layers,
    &[],
    altitude_above_level_ellipsoid(T::from_f64(joint)),
    &nodes).ok()
}

/// The reference: the mean of the northern hemisphere in its summer to 100 km,
/// and the day side for a mean Sun from there to 400 km.
///
/// Altitude is above the level ellipsoid, -8.19 to 399.81 km. The density at a
/// given place and time differs by the deviations of
/// `mars_density_uncertainty`.
pub fn reference_atmosphere<T: RealField>() -> PlanetaryAtmosphere<T>
{
  lower_layers(T::zero(), T::from_f64(REFERENCE_BASE_PRESSURE))
    .and_then(|layers| joined(&layers, T::one()))
    .expect("the published values form an atmosphere")
}

/// A place where a barometer recorded a whole year.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PressureStation
{
  /// 22.3 N, 1977 to 1980. The mean of two years without a great dust storm.
  Viking1,
  /// 47.7 N, 1977 to 1978.
  Viking2,
  /// 4.5 N, from 2018.
  InSight,
}

/// Altitude above the areoid in m, the mean pressure in Pa, and the factors in
/// Pa of cos(k Ls) and sin(k Ls) for k = 1 to 6.
struct AnnualPressureCycle
{
  altitude: f64,
  mean: f64,
  harmonics: [(f64, f64); 6],
}

/// Tillman and others 1993, Tables 1 and 2, rewritten in solar longitude.
/// Section 5.1.
const VIKING_1_CYCLE: AnnualPressureCycle = AnnualPressureCycle {
  altitude: -3_624.0,
  mean: 796.91,
  harmonics: [
    (44.835, -53.77), (-39.28, 39.595), (-0.01205, 3.0175),
    (2.107, -3.6795), (0.8837, -0.7837), (0.0, 0.0)],
};
const VIKING_2_CYCLE: AnnualPressureCycle = AnnualPressureCycle {
  altitude: -4_481.0,
  mean: 870.04,
  harmonics: [
    (53.10, -65.82), (-42.13, 42.61), (1.044, 1.941),
    (-0.6747, -4.710), (0.4269, 0.006949), (0.0, 0.0)],
};
/// Mars Climate Database v6.1, Detailed Design Document, Fig. 12, p. 30.
const INSIGHT_CYCLE: AnnualPressureCycle = AnnualPressureCycle {
  altitude: -2_613.0,
  mean: 721.50,
  harmonics: [
    (36.99, -33.99), (-34.57, 36.77), (-0.6312, -0.6382),
    (-0.3281, -3.655), (0.1213, 0.6656), (0.6940, 0.8195)],
};

impl PressureStation
{
  pub const ALL: [Self; 3] = [Self::Viking1, Self::Viking2, Self::InSight];

  fn cycle(self) -> &'static AnnualPressureCycle
  {
    match self
    {
      Self::Viking1 => &VIKING_1_CYCLE,
      Self::Viking2 => &VIKING_2_CYCLE,
      Self::InSight => &INSIGHT_CYCLE,
    }
  }

  /// m.
  pub fn altitude_above_areoid<T: RealField>(self) -> T
  {
    T::from_f64(self.cycle().altitude)
  }

  /// Mean pressure of a sol in Pa at a solar longitude in rad: a harmonic fit
  /// to a whole year.
  pub fn pressure<T: RealField>(self, solar_longitude: T) -> T
  {
    let cycle = self.cycle();
    let mut pressure = T::from_f64(cycle.mean);
    for (i, (cosine, sine)) in cycle.harmonics.iter().enumerate()
    {
      let angle = T::from_f64((i + 1) as f64) * solar_longitude;
      pressure = pressure + T::from_f64(*cosine) * angle.cosine()
        + T::from_f64(*sine) * angle.sine();
    }
    pressure
  }
}

/// The time of year on Mars and how dusty the air is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarsSeason<T: RealField>
{
  solar_longitude: T,
  dust: T,
}

impl<T: RealField> MarsSeason<T>
{
  /// From the solar longitude in rad, in [0, 2 pi], 0 at the northern spring
  /// equinox, and the dust, in [0, 2].
  ///
  /// Dust 0 is clear air. Dust 1 is the regional storm of November 1997, which
  /// was measured, and which also describes the entry of Spirit in January
  /// 2004. Dust 2 is an extrapolation to the nearly isothermal 200 K that NASA
  /// expects of a global storm. Section 5.2.
  pub fn new(solar_longitude: T, dust: T) -> Result<Self, MarsError>
  {
    let zero = T::zero();
    if !(solar_longitude >= zero
      && solar_longitude <= T::from_f64(2.0) * T::pi())
    {
      return Err(MarsError::SolarLongitudeOutOfRange);
    }
    if !(dust >= zero && dust <= T::from_f64(MAXIMUM_DUST))
    {
      return Err(MarsError::DustOutOfRange);
    }
    Ok(Self { solar_longitude, dust })
  }

  /// rad.
  pub fn solar_longitude(&self) -> T { self.solar_longitude }

  /// 0 for clear air, 1 for a regional storm.
  pub fn dust(&self) -> T { self.dust }

  /// The air in this season: the temperature of the reference warmed by the
  /// dust, at the pressure that three barometers on the ground ask for on
  /// average. In hydrostatic balance like the reference.
  pub fn atmosphere(&self) -> PlanetaryAtmosphere<T>
  {
    self.build().expect("a season in range forms an atmosphere")
  }

  fn build(&self) -> Option<PlanetaryAtmosphere<T>>
  {
    let one = T::one();
    let unit_column = lower_layers(self.dust, one)?;
    let mut base_pressure = T::zero();
    for station in PressureStation::ALL
    {
      let altitude = geopotential_of_areoid_altitude(station.cycle().altitude);
      base_pressure = base_pressure + station.pressure(self.solar_longitude)
        / unit_column.state(altitude).pressure;
    }
    base_pressure =
      base_pressure / T::from_f64(PressureStation::ALL.len() as f64);
    let layers = lower_layers(self.dust, base_pressure)?;
    // Dust leaves the temperature at the joint alone, so density and pressure
    // there change by one factor.
    let joint = geopotential_of_areoid_altitude(
      LOWER_ATMOSPHERE[LOWER_ATMOSPHERE.len() - 1].0);
    let reference =
      lower_layers(T::zero(), T::from_f64(REFERENCE_BASE_PRESSURE))?;
    joined(
      &layers, layers.state(joint).pressure / reference.state(joint).pressure)
  }
}

// ---------------------------------------------------------------------------
// The design wind.
// ---------------------------------------------------------------------------

/// The wind that InSight was designed for, from 2 km below to 48 km above the
/// areoid and constant beyond. Section 6.
///
/// Each argument is a number of standard deviations from the mean, of the
/// velocity of the air toward the east and toward the north: 0 gives the mean,
/// 3 and -3 the design bounds, a standard normal number one flight of many. One
/// number holds at all altitudes, which is an assumption. One site, one season.
pub fn insight_design_wind<T: RealField>(
  east_deviations: T,
  north_deviations: T) -> Result<WindProfile<T>, WindError>
{
  let component = |[lower, mean, upper]: [f64; 3], deviations: T|
  {
    let sigma = if deviations >= T::zero() { upper - mean }
      else { mean - lower } / 3.0;
    T::from_f64(mean) + deviations * T::from_f64(sigma)
  };
  WindProfile::from_velocities(
    &INSIGHT_DESIGN_WIND
      .map(|(altitude, _, _)| level_altitude_of_kilometres(altitude)),
    &INSIGHT_DESIGN_WIND.map(|(_, east, _)| component(east, east_deviations)),
    &INSIGHT_DESIGN_WIND
      .map(|(_, _, north)| component(north, north_deviations)))
}

// ---------------------------------------------------------------------------
// Dispersions of density.
// ---------------------------------------------------------------------------

/// How far ln(density) scatters about an atmosphere, over altitude: a long part
/// in which the whole profile moves together, and a short part that comes and
/// goes over `SHORT_CORRELATION_LENGTH`. Linear between the altitudes of a
/// table and constant beyond them.
///
/// One for all flights of a campaign; plain data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DensityUncertainty<T: RealField>
{
  long: FixedTable<T, MAXIMUM_DISPERSION_ALTITUDES>,
  short: FixedTable<T, MAXIMUM_DISPERSION_ALTITUDES>,
}

impl<T: RealField> DensityUncertainty<T>
{
  /// Standard deviations of ln(density) at increasing altitudes in m. Those of
  /// the long part have a sign: where it changes, air that is too dense below
  /// is too thin above.
  pub fn new(
    altitudes: &[T],
    long_deviations: &[T],
    short_deviations: &[T]) -> Result<Self, MarsError>
  {
    let bound = T::from_f64(DEVIATION_BOUND);
    let in_range = |deviation: &T| deviation.absolute_value() <= bound;
    if !(long_deviations.iter().all(in_range)
      && short_deviations.iter().all(in_range)
      && short_deviations.iter().all(|deviation| *deviation >= T::zero()))
    {
      return Err(MarsError::DeviationOutOfRange);
    }
    let table = |deviations| FixedTable::new(altitudes, deviations)
      .map_err(|_| MarsError::AltitudesNotIncreasing);
    Ok(Self { long: table(long_deviations)?, short: table(short_deviations)? })
  }

  /// The deviation, with its sign, of the long part at an altitude in m.
  pub fn long_deviation(&self, altitude: T) -> T { self.long.value(altitude) }

  /// The deviation of the short part at an altitude in m.
  pub fn short_deviation(&self, altitude: T) -> T
  {
    self.short.value(altitude)
  }
}

/// The atmosphere that a Martian density scatters about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarsDensityBase
{
  /// `reference_atmosphere`, whatever the season of the flight.
  Reference,
  /// `MarsSeason::atmosphere` at the season of the flight.
  Season,
}

/// The scatter of density on Mars about one of the two atmospheres. Altitude is
/// above the level ellipsoid. Section 8.2: the short part is published, the
/// total is an estimate from the entries of eight landers, none of them in the
/// polar winter or in a global storm.
pub fn mars_density_uncertainty<T: RealField>(
  base: MarsDensityBase) -> DensityUncertainty<T>
{
  let long = |(_, short, without_season, with_season): (f64, f64, f64, f64)|
  {
    let total = match base
    {
      MarsDensityBase::Reference => without_season,
      MarsDensityBase::Season => with_season,
    };
    T::from_f64((total * total - short * short).square_root())
  };
  DensityUncertainty::new(
    &DENSITY_DEVIATIONS.map(|row| level_altitude_of_kilometres(row.0)),
    &DENSITY_DEVIATIONS.map(long),
    &DENSITY_DEVIATIONS.map(|row| T::from_f64(row.1)))
    .expect("the tabulated deviations are in range")
}

/// The scatter of density over Kennedy Space Center, 0 to 90 km, for the
/// dispersion of an atmosphere of the Earth. A positive draw is a cold day:
/// dense air near the ground and thin air from 8 to 86 km.
///
/// There is no short part, because the source gives no correlation over
/// altitude. Above 30 km the source calls its data somewhat speculative.
/// Section 8.3.
pub fn kennedy_density_uncertainty<T: RealField>() -> DensityUncertainty<T>
{
  let long = |(altitude, greatest, least): (f64, f64, f64)|
  {
    let logarithm = |percent: f64| (1.0 + percent / 100.0).natural_logarithm();
    let deviation = (logarithm(greatest) - logarithm(least)) / 6.0;
    let [lower, upper] = KENNEDY_ISOPYCNIC_LEVELS;
    let is_between = altitude >= lower && altitude <= upper;
    T::from_f64(if is_between { -deviation } else { deviation })
  };
  DensityUncertainty::new(
    &KENNEDY_DENSITY_EXTREMES
      .map(|row| T::from_f64(row.0 * METRES_PER_KILOMETRE)),
    &KENNEDY_DENSITY_EXTREMES.map(long),
    &[T::zero(); KENNEDY_DENSITY_EXTREMES.len()])
    .expect("the tabulated deviations are in range")
}

/// The density error of one flight, in units of its standard deviations, as a
/// function of altitude. Plain data; a function of the random stream alone.
/// Section 8.1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DensityDispersion<T: RealField>
{
  long: T,
  short: [T; DISPERSION_INTERVALS + 1],
}

/// Correlation of the short part between neighbouring knots.
fn knot_correlation<T: RealField>() -> T
{
  T::from_f64(-DISPERSION_SPACING / SHORT_CORRELATION_LENGTH).exponential()
}

impl<T: RealField> DensityDispersion<T>
{
  /// A flight without error.
  pub fn none() -> Self
  {
    Self { long: T::zero(), short: [T::zero(); DISPERSION_INTERVALS + 1] }
  }

  /// The flight that a random stream stands for. It uses steps 0 to 16 of
  /// block 0, so the stream needs a channel of its own.
  pub fn sample(stream: &RandomStream) -> Self
  {
    let correlation = knot_correlation::<T>();
    let innovation = (T::one() - correlation * correlation).square_root();
    let mut dispersion = Self::none();
    let mut normals = [T::zero(); 4];
    for knot in 0..=DISPERSION_INTERVALS
    {
      // Normal number 0 is that of the long part.
      let number = knot + 1;
      if knot == 0
      {
        normals = stream.standard_normals(0, 0);
        dispersion.long = normals[0];
      }
      else if number % 4 == 0
      {
        normals = stream.standard_normals((number / 4) as u32, 0);
      }
      let normal = normals[number % 4];
      dispersion.short[knot] =
        if knot == 0 { normal }
        else
        {
          correlation * dispersion.short[knot - 1] + innovation * normal
        };
    }
    dispersion
  }

  /// n: the error of the whole profile, a standard normal number.
  pub fn long_part(&self) -> T { self.long }

  /// u(z): a process of unit variance over altitude, at an altitude in m.
  /// Constant beyond the first and the last knot. Between two knots, 2.5 km
  /// apart, it is smoother than the process on the knots.
  pub fn short_part(&self, altitude: T) -> T
  {
    let zero = T::zero();
    let one = T::one();
    let last = T::from_f64(DISPERSION_INTERVALS as f64);
    let position = (altitude - T::from_f64(DISPERSION_BOTTOM))
      / T::from_f64(DISPERSION_SPACING);
    if position <= zero
    {
      return self.short[0];
    }
    if position >= last
    {
      return self.short[DISPERSION_INTERVALS];
    }
    let lower = position.floor();
    // Not a number where the altitude is not one, and knot 0 then.
    let fraction = position - lower;
    let knot = lower.to_f64() as usize;
    let mean = (one - fraction) * self.short[knot]
      + fraction * self.short[knot + 1];
    let variance = one - T::from_f64(2.0) * fraction * (one - fraction)
      * (one - knot_correlation());
    mean / variance.square_root()
  }

  /// ln of the density of this flight over that of the undispersed atmosphere,
  /// at an altitude in m. Not a number where the altitude is not one.
  pub fn logarithm(&self, uncertainty: &DensityUncertainty<T>, altitude: T)
    -> T
  {
    uncertainty.long_deviation(altitude) * self.long
      + uncertainty.short_deviation(altitude) * self.short_part(altitude)
  }

  /// The factor on density at an altitude in m. Dynamic pressure takes the same
  /// factor.
  pub fn density_factor(
    &self,
    uncertainty: &DensityUncertainty<T>,
    altitude: T) -> T
  {
    self.logarithm(uncertainty, altitude).exponential()
  }
}

/// The air with its density and pressure times a positive factor, at the same
/// temperature, speed of sound and viscosity. The mean free path is divided by
/// it.
pub fn dispersed_state<T: RealField>(
  state: &AtmosphereState<T>,
  density_factor: T) -> AtmosphereState<T>
{
  AtmosphereState {
    pressure: state.pressure * density_factor,
    density: state.density * density_factor,
    mean_free_path: state.mean_free_path / density_factor,
    ..*state
  }
}

#[cfg(test)]
mod golden_tests;

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::planet::{
    gravitational_acceleration, gravitational_potential,
    position_from_geodetic, surface_frame_velocity, GeodeticPosition, Planet,
    MARS_GRAVITATIONAL_PARAMETER, MARS_MEAN_RADIUS};
  use crate::earth::us_standard_atmosphere_1976;
  use cosmos_numerical::ode::runge_kutta::classical_4::runge_kutta_4_step;
  use core::f64::consts::{FRAC_PI_4, PI};

  const CO2_GAS_CONSTANT: f64 = 191.1942;

  fn assert_relative(value: f64, expected: f64, tolerance: f64)
  {
    assert!((value / expected - 1.0).abs() <= tolerance,
      "{value:e} against {expected:e}: {:e}", value / expected - 1.0);
  }

  fn season(degrees: f64, dust: f64) -> MarsSeason<f64>
  {
    MarsSeason::new(degrees.to_radians(), dust).unwrap()
  }

  /// The state at an altitude in m above the areoid.
  fn above_areoid(
    atmosphere: &PlanetaryAtmosphere<f64>,
    altitude: f64) -> AtmosphereState<f64>
  {
    atmosphere.state_at_altitude(altitude_above_level_ellipsoid(altitude))
  }

  fn assorted_atmospheres() -> Vec<PlanetaryAtmosphere<f64>>
  {
    let mut all = vec![reference_atmosphere()];
    for (degrees, dust) in
      [(0.0, 0.0), (97.0, 0.3), (150.0, 1.0), (259.0, 2.0), (360.0, 0.0)]
    {
      all.push(season(degrees, dust).atmosphere());
    }
    all
  }

  // -- The column -----------------------------------------------------------

  /// Rotation included, along the vertical at a latitude of the ellipsoid.
  fn effective_gravity(latitude: f64, altitude: f64) -> f64
  {
    let planet = Planet::mars().with_level_flattening();
    let position = position_from_geodetic(
      &planet, &GeodeticPosition { latitude, longitude: 0.0, altitude });
    let attraction = gravitational_acceleration(&planet, &position);
    let spin = surface_frame_velocity(&planet, &position)[1] / position[0]
      .max(1.0);
    let x = attraction[0] + spin * spin * position[0];
    -(x * latitude.cos() + attraction[2] * latitude.sin())
  }

  /// Test 1. Neither geopotential altitude nor the closed form is used, except
  /// for the temperature.
  #[test]
  fn pressure_is_the_integral_of_the_weight_of_the_air()
  {
    for (atmosphere, dust) in [
      (reference_atmosphere::<f64>(), 0.0),
      (season(259.0, 2.0).atmosphere(), 2.0),
      (season(150.0, 1.0).atmosphere(), 1.0)]
    {
      let bottom = altitude_above_level_ellipsoid(-8_000.0);
      let top = atmosphere.joint_altitude();
      let steps = 4_000;
      let step = (top - bottom) / steps as f64;
      let temperature = |altitude: f64|
        atmosphere.state_at_altitude(altitude).temperature;
      let rate = |altitude: f64, pressure: &[f64; 1]| [
        -effective_gravity(FRAC_PI_4, altitude) * pressure[0]
          / (CO2_GAS_CONSTANT * temperature(altitude))];
      let mut pressure =
        atmosphere.state_at_altitude(bottom).pressure;
      for i in 0..steps
      {
        pressure = runge_kutta_4_step(
          &rate, bottom + i as f64 * step, &[pressure], step)[0];
      }
      let closed = atmosphere.state_at_altitude(top).pressure;
      assert!((pressure / closed - 1.0).abs() < 1.0e-4,
        "dust {dust}: {:e}", pressure / closed - 1.0);
    }
  }

  /// Test 2. Over slabs of 10 km the table between its nodes is a model that is
  /// hydrostatic to 1 %.
  #[test]
  fn the_upper_table_carries_its_own_weight()
  {
    for atmosphere in [
      reference_atmosphere::<f64>(), season(259.0, 1.5).atmosphere()]
    {
      let mut low = 100_000.0;
      while low + 10_000.0 <= 400_000.0
      {
        let pieces = 400;
        let step = 10_000.0 / pieces as f64;
        let weight: f64 = (0..pieces).map(|i|
        {
          let altitude = low + (i as f64 + 0.5) * step;
          let level = altitude_above_level_ellipsoid(altitude);
          effective_gravity(FRAC_PI_4, level)
            * above_areoid(&atmosphere, altitude).density * step
        }).sum();
        let difference = above_areoid(&atmosphere, low).pressure
          - above_areoid(&atmosphere, low + 10_000.0).pressure;
        assert!((weight / difference - 1.0).abs() < 0.01,
          "{low}: {}", weight / difference - 1.0);
        low += 5_000.0;
      }
    }
  }

  /// Test 3.
  #[test]
  fn every_field_is_continuous_at_every_joint()
  {
    let nudge = 1.0e-3;
    for atmosphere in assorted_atmospheres()
    {
      let lower = LOWER_ATMOSPHERE.iter().map(|row| row.0);
      let upper = UPPER_ATMOSPHERE.iter().map(|row| row.0 * 1_000.0);
      for altitude in lower.chain(upper)
      {
        let below = above_areoid(&atmosphere, altitude - nudge);
        let above = above_areoid(&atmosphere, altitude + nudge);
        for (b, a) in [
          (below.temperature, above.temperature),
          (below.pressure, above.pressure),
          (below.density, above.density),
          (below.molar_mass, above.molar_mass),
          (below.heat_capacity_ratio, above.heat_capacity_ratio),
          (below.speed_of_sound, above.speed_of_sound),
          (below.dynamic_viscosity, above.dynamic_viscosity),
          (below.mean_free_path, above.mean_free_path)]
        {
          assert!((b / a - 1.0).abs() < 3.0e-6, "{altitude}: {b} {a}");
        }
      }
    }
  }

  /// COSPAR northern-hemisphere mean: m above the areoid, kg/m^3. NTRS
  /// 20070032693, Table 5.1.1, and between its rows the departures of
  /// NASA/TM-2014-217499, app. C.
  const COSPAR_DENSITIES: [(f64, f64); 22] = [
    (-7080.0, 2.4500e-2), (-2080.0, 1.5500e-2), (2920.0, 9.8996e-3),
    (7920.0, 6.4700e-3), (12920.0, 4.1709e-3), (17920.0, 2.6300e-3),
    (22920.0, 1.6193e-3), (27920.0, 9.8000e-4), (32920.0, 5.8202e-4),
    (37920.0, 3.4000e-4), (42920.0, 1.9395e-4), (47920.0, 1.0800e-4),
    (52920.0, 5.9199e-5), (57920.0, 3.1800e-5), (62920.0, 1.6805e-5),
    (67920.0, 8.7300e-6), (72920.0, 4.4680e-6), (77920.0, 2.2900e-6),
    (82920.0, 1.1707e-6), (87920.0, 6.0100e-7), (92920.0, 3.0900e-7),
    (97920.0, 1.5900e-7),
  ];

  fn rms(values: &[f64]) -> f64
  {
    (values.iter().map(|v| v * v).sum::<f64>() / values.len() as f64).sqrt()
  }

  /// Test 4.
  #[test]
  fn reference_against_the_published_densities()
  {
    let atmosphere = reference_atmosphere::<f64>();
    let residuals = COSPAR_DENSITIES.map(|(altitude, density)|
      above_areoid(&atmosphere, altitude).density / density - 1.0);
    let worst = residuals.iter().fold(0.0_f64, |m, r| m.max(r.abs()));
    assert!((rms(&residuals) - 0.0111).abs() < 2.0e-4, "{}", rms(&residuals));
    assert!((worst - 0.0205).abs() < 2.0e-4, "{worst}");
    // The fit leaves no mean.
    let mean: f64 = residuals.iter().map(|r| (1.0 + r).ln()).sum::<f64>()
      / 22.0;
    assert!(mean.abs() < 1.0e-4, "{mean:e}");
  }

  /// Test 4: the residual is the centrifugal acceleration. In the attraction
  /// alone the same temperatures give the published densities five times
  /// better.
  #[test]
  fn published_densities_balance_without_rotation()
  {
    let attraction =
      MARS_GRAVITATIONAL_PARAMETER / (MARS_MEAN_RADIUS * MARS_MEAN_RADIUS);
    let geopotential = |altitude: f64| geopotential_altitude(
      MARS_MEAN_RADIUS, altitude_above_level_ellipsoid(altitude));
    let points = LOWER_ATMOSPHERE.map(|(altitude, temperature, _)|
      TemperaturePoint { altitude: geopotential(altitude), temperature });
    let layers = HydrostaticLayers::through_temperatures(
      &mars_air(), attraction, MARS_MEAN_RADIUS, &points, 1.0).unwrap();
    let logarithms = COSPAR_DENSITIES.map(|(altitude, density)|
    {
      let state = layers.state(geopotential(altitude));
      (state.pressure / (CO2_GAS_CONSTANT * state.molecular_scale_temperature)
        / density).ln()
    });
    let mean = logarithms.iter().sum::<f64>() / 22.0;
    let residuals = logarithms.map(|value| value - mean);
    let rms = rms(&residuals);
    assert!((rms - 0.0024).abs() < 1.0e-4, "{rms}");
  }

  /// Test 5.
  #[test]
  fn the_areoid_lies_190_metres_below_the_level_ellipsoid()
  {
    let planet = Planet::mars().with_level_flattening();
    let potential = |position: [f64; 3]|
    {
      let velocity = surface_frame_velocity(&planet, &position);
      gravitational_potential(&planet, &position).abs()
        + 0.5 * (velocity[0] * velocity[0] + velocity[1] * velocity[1])
    };
    let areoid = potential([3_396_000.0, 0.0, 0.0]);
    let (mut low, mut high) = (3.37e6, 3.38e6);
    for _ in 0..60
    {
      let middle = 0.5 * (low + high);
      if potential([0.0, 0.0, middle]) > areoid { low = middle; }
      else { high = middle; }
    }
    let at_pole = planet.polar_radius() - low;
    assert!((at_pole - 189.0).abs() < 1.0, "{at_pole}");
    assert_eq!(altitude_above_level_ellipsoid(1_000.0), 810.0);
  }

  /// MAVEN at the mean distance of the Sun and F10.7 = 100, NTRS 20220005224,
  /// Table 1: km above the areoid, mass density in kg/m^3 of CO2, N2, O and,
  /// below 200 km, argon. Last, the share of these gases in the density of the
  /// model behind the table (separate script).
  const MAVEN_DENSITIES: [(f64, f64, f64); 13] = [
    (182.5, 2.027e-11, 0.964), (187.5, 1.416e-11, 0.960),
    (192.5, 9.968e-12, 0.955), (197.5, 7.016e-12, 0.950),
    (202.5, 4.935e-12, 0.920), (207.5, 3.534e-12, 0.915),
    (212.5, 2.585e-12, 0.910), (217.5, 1.833e-12, 0.905),
    (222.5, 1.315e-12, 0.900), (227.5, 9.386e-13, 0.896),
    (232.5, 6.732e-13, 0.892), (237.5, 4.922e-13, 0.888),
    (242.5, 3.647e-13, 0.885)];

  #[test]
  fn the_upper_table_passes_through_the_measured_densities()
  {
    let atmosphere = reference_atmosphere::<f64>();
    for (kilometres, density, share) in MAVEN_DENSITIES
    {
      let ratio = share
        * above_areoid(&atmosphere, kilometres * 1.0e3).density / density;
      assert!((ratio - 1.0).abs() < 0.09, "{kilometres}: {ratio}");
    }
  }

  // -- The season -----------------------------------------------------------

  /// Test 6.
  #[test]
  fn a_season_scales_the_whole_column()
  {
    for dust in [0.0, 0.7, 2.0]
    {
      let one = season(150.0, dust).atmosphere();
      let other = season(259.0, dust).atmosphere();
      let factor = above_areoid(&other, 0.0).density
        / above_areoid(&one, 0.0).density;
      assert!(factor > 1.2);
      for i in 0..200
      {
        let altitude = -8_000.0 + 2_100.0 * i as f64;
        let a = above_areoid(&one, altitude);
        let b = above_areoid(&other, altitude);
        assert_relative(b.density / a.density, factor, 1.0e-12);
        assert_relative(b.pressure / a.pressure, factor, 1.0e-12);
        assert_relative(b.temperature, a.temperature, 1.0e-15);
      }
    }
  }

  /// Test 7.
  #[test]
  fn the_column_meets_the_barometers()
  {
    for dust in [0.0, 1.0, 2.0]
    {
      for degrees in 0..=360
      {
        let season = season(degrees as f64, dust);
        let atmosphere = season.atmosphere();
        let quotients = PressureStation::ALL.map(|station|
          station.pressure(season.solar_longitude())
            / above_areoid(&atmosphere, station.altitude_above_areoid())
              .pressure);
        let mean = quotients.iter().sum::<f64>() / 3.0;
        assert_relative(mean, 1.0, 1.0e-13);
        for quotient in quotients
        {
          assert!((quotient - 1.0).abs() < 0.036, "{degrees}: {quotient}");
        }
      }
    }
  }

  /// Greatest and least value over the year and their solar longitudes in
  /// degrees, and the mean over the solar longitude.
  fn extremes(curve: impl Fn(f64) -> f64) -> ((f64, f64), (f64, f64), f64)
  {
    let mut greatest = (0.0, f64::NEG_INFINITY);
    let mut least = (0.0, f64::INFINITY);
    let mut sum = 0.0;
    for i in 0..3_600
    {
      let degrees = 0.1 * i as f64;
      let value = curve(degrees.to_radians());
      sum += value;
      if value > greatest.1 { greatest = (degrees, value); }
      if value < least.1 { least = (degrees, value); }
    }
    (greatest, least, sum / 3_600.0)
  }

  /// Test 8. Tillman and others 1993, Table 1, in Pa: the mean of the two years
  /// at Viking 1, and Viking 2. InSight against the report's evaluation of its
  /// printed series.
  #[test]
  fn the_annual_cycle_has_its_published_extremes()
  {
    let cases = [
      (PressureStation::Viking1, (899.9 + 897.5) / 2.0,
        (681.3 + 683.9) / 2.0, 261.6, 148.2, 796.91),
      (PressureStation::Viking2, 980.8, 740.3, 259.8, 149.1, 870.04),
      (PressureStation::InSight, 795.7, 625.7, 255.0, 152.0, 721.50)];
    for (station, high, low, high_degrees, low_degrees, mean) in cases
    {
      let (greatest, least, average) =
        extremes(|longitude| station.pressure(longitude));
      assert_relative(greatest.1, high, 0.004);
      assert_relative(least.1, low, 0.002);
      assert!((greatest.0 - high_degrees).abs() < 2.0, "{greatest:?}");
      assert!((least.0 - low_degrees).abs() < 2.0, "{least:?}");
      assert_relative(average, mean, 1.0e-12);
    }
  }

  /// Test 9.
  #[test]
  fn the_seasonal_factor_on_the_reference()
  {
    let reference = above_areoid(&reference_atmosphere::<f64>(), 0.0).density;
    let factor = |longitude: f64|
      above_areoid(&MarsSeason::new(longitude, 0.0).unwrap().atmosphere(), 0.0)
        .density / reference;
    let (greatest, least, mean) = extremes(factor);
    assert_relative(greatest.1, 1.2372, 1.0e-4);
    assert_relative(least.1, 0.9477, 1.0e-4);
    assert_relative(mean, 1.1043, 1.0e-4);
    assert!((greatest.0 - 259.0).abs() < 1.0, "{greatest:?}");
    assert!((least.0 - 150.0).abs() < 1.0, "{least:?}");
    // The reference is the air of northern summer.
    assert!(factor(115.0_f64.to_radians()) > 1.0 - 2.0e-3);
    assert!(factor(116.0_f64.to_radians()) < 1.0 + 2.0e-3);
  }

  /// The year closes.
  #[test]
  fn the_year_is_periodic()
  {
    let start = season(0.0, 0.0).atmosphere();
    let end = season(360.0, 0.0).atmosphere();
    assert_relative(
      above_areoid(&end, 0.0).density, above_areoid(&start, 0.0).density,
      1.0e-13);
  }

  // -- Entries and dust ------------------------------------------------------

  const ENTRY_ALTITUDES: [f64; 9] =
    [10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0];

  /// Solar longitude in degrees and density in kg/m^3 at `ENTRY_ALTITUDES`,
  /// from NASA's Planetary Data System (sources in the citations file). None
  /// was used for the reference, the season or the dust.
  const ENTRIES: [(&str, f64, [f64; 9]); 6] = [
    ("Pathfinder", 142.7, [4.7846e-3, 2.9533e-3, 1.8420e-3, 6.9689e-4,
      2.3822e-4, 8.1540e-5, 2.6555e-5, 1.1871e-6, 4.4381e-8]),
    ("Spirit", 327.7, [5.9858e-3, 3.8153e-3, 2.3881e-3, 9.8958e-4,
      3.9883e-4, 1.4882e-4, 4.9791e-5, 4.2608e-6, 3.6097e-7]),
    ("Opportunity", 339.1, [5.0300e-3, 3.3319e-3, 2.2794e-3, 9.4369e-4,
      3.4396e-4, 1.1529e-4, 3.4255e-5, 3.0355e-6, 1.7887e-7]),
    ("Phoenix", 76.7, [6.1606e-3, 3.9047e-3, 2.3671e-3, 7.9762e-4,
      2.3377e-4, 6.9507e-5, 1.9008e-5, 1.6376e-6, 1.5297e-7]),
    ("Curiosity", 150.7, [4.4338e-3, 3.3891e-3, 2.1396e-3, 7.5608e-4,
      2.4971e-4, 7.8313e-5, 2.6236e-5, 1.3820e-6, 6.3452e-8]),
    ("InSight", 295.7, [6.2373e-3, 3.9761e-3, 2.5580e-3, 1.0122e-3,
      3.6513e-4, 1.1692e-4, 3.7465e-5, 3.8644e-6, 2.3783e-7]),
  ];

  /// ln(measured / model) at each altitude of an entry.
  fn entry_logarithms(name: &str, dust: f64) -> [f64; 9]
  {
    let (_, degrees, densities) =
      *ENTRIES.iter().find(|entry| entry.0 == name).unwrap();
    let atmosphere = season(degrees, dust).atmosphere();
    core::array::from_fn(|i| (densities[i] / above_areoid(
      &atmosphere, ENTRY_ALTITUDES[i] * 1.0e3).density).ln())
  }

  /// Test 10. In the seasonal column where vehicles decelerate, and Curiosity
  /// up to 50 km.
  #[test]
  fn entries_agree_with_the_seasonal_column()
  {
    for (name, _, _) in ENTRIES
    {
      let logarithms = entry_logarithms(name, 0.0);
      for (i, logarithm) in logarithms.iter().enumerate()
      {
        if ENTRY_ALTITUDES[i] <= 30.0
        {
          assert!(logarithm.abs() < 0.17,
            "{name} at {}: {logarithm}", ENTRY_ALTITUDES[i]);
        }
      }
    }
    let curiosity = entry_logarithms("Curiosity", 0.0);
    assert!(curiosity[1..6].iter().all(|value| value.abs() < 0.07),
      "{curiosity:?}");
  }

  /// Test 10: the entries of the dusty season.
  #[test]
  fn dust_explains_the_entries_of_the_dusty_season()
  {
    let aloft = |name: &str, dust: f64|
      rms(&entry_logarithms(name, dust)[2..]);
    // At 20, 30, 40, 50, 60, 80 and 100 km. The note has every 5 km.
    assert!(aloft("Spirit", 0.0) > 0.55, "{}", aloft("Spirit", 0.0));
    assert!(aloft("Spirit", 1.0) < 0.10, "{}", aloft("Spirit", 1.0));
    assert!(aloft("InSight", 0.0) > 0.32, "{}", aloft("InSight", 0.0));
    assert!(aloft("InSight", 1.0) < 0.18, "{}", aloft("InSight", 1.0));
    for value in entry_logarithms("Spirit", 1.0)
    {
      assert!(value.abs() < 0.16, "{value}");
    }
    // Temperature of Spirit at 20, 30 ... 70 km, K.
    let measured = [208.9, 200.2, 183.2, 165.0, 154.4, 145.8];
    let atmosphere = season(327.7, 1.0).atmosphere();
    let mean = measured.iter().enumerate().map(|(i, temperature)|
      temperature - above_areoid(&atmosphere, 2.0e4 + 1.0e4 * i as f64)
        .temperature).sum::<f64>() / 6.0;
    assert!(mean.abs() < 3.0, "{mean}");
  }

  /// Test 11: NASA/TM-2001-210935, Fig. 3-16, density ratio over four days in
  /// the storm of November 1997, read by pixel.
  #[test]
  fn warming_accounts_for_the_growth_of_density_in_a_storm()
  {
    let figure = [
      (2.5, 1.25), (5.0, 1.258), (10.0, 1.261), (15.0, 1.304), (20.0, 1.345),
      (25.0, 1.407), (30.0, 1.454), (35.0, 1.501), (40.0, 1.553),
      (45.0, 1.61), (50.0, 1.695), (55.0, 1.819), (60.0, 1.975),
      (65.0, 2.135), (68.75, 2.261)];
    let clear = season(204.0, 0.0).atmosphere();
    let dusty = season(204.0, 1.0).atmosphere();
    let quotients = figure.map(|(kilometres, ratio)| ratio
      * above_areoid(&clear, kilometres * 1.0e3).density
      / above_areoid(&dusty, kilometres * 1.0e3).density);
    for quotient in quotients
    {
      assert_relative(quotient, 1.267, 0.015);
    }
  }

  /// Test 12.
  #[test]
  fn a_global_storm_is_nearly_isothermal()
  {
    let storm = season(250.0, 2.0).atmosphere();
    for kilometres in 18..=58
    {
      let temperature =
        above_areoid(&storm, kilometres as f64 * 1.0e3).temperature;
      assert!(temperature > 179.0 && temperature < 217.0,
        "{kilometres}: {temperature}");
    }
    let clear = season(250.0, 0.0).atmosphere();
    let storm_joint = above_areoid(&storm, 1.0e5);
    let clear_joint = above_areoid(&clear, 1.0e5);
    assert_relative(storm_joint.density / clear_joint.density, 5.03, 0.002);
    assert_relative(storm_joint.temperature, clear_joint.temperature, 1e-14);
  }

  /// Dust lifts air aloft and leaves the mass of the column alone.
  #[test]
  fn dust_moves_the_air_up()
  {
    let clear = season(200.0, 0.0).atmosphere();
    let mut last = above_areoid(&clear, 60.0e3).density;
    for tenth in 1..=20
    {
      let dusty = season(200.0, 0.1 * tenth as f64).atmosphere();
      let aloft = above_areoid(&dusty, 60.0e3).density;
      assert!(aloft > last);
      last = aloft;
      let ground = above_areoid(&dusty, -3_624.0);
      let clear_ground = above_areoid(&clear, -3_624.0);
      assert!(ground.density < clear_ground.density);
      assert_relative(ground.pressure, clear_ground.pressure, 0.003);
    }
  }

  // -- The gas and the sanity of the numbers --------------------------------

  /// Test 13. CoolProp 8.1.0 in a separate script: heat capacities of the ideal
  /// gases weighted by mole fraction.
  #[test]
  fn the_gas_is_cold_carbon_dioxide()
  {
    let gas = mars_air::<f64>();
    assert_relative(gas.molar_mass(), 0.0434870020591, 1.0e-11);
    let points = [
      (139.0, 1.38874, 192.112), (160.0, 1.37694, 205.237),
      (180.0, 1.36390, 216.653), (200.0, 1.35032, 227.233),
      (214.0, 1.34096, 234.236), (240.0, 1.32456, 246.535),
      (300.0, 1.29313, 272.345)];
    for (temperature, ratio, speed) in points
    {
      assert_relative(gas.heat_capacity_ratio(temperature), ratio, 1.5e-4);
      assert_relative(
        gas.speed_of_sound(temperature, gas.molar_mass()), speed, 1.0e-4);
    }
  }

  /// Test 13: viscosity of the mixture in Pa s, by Wilke's rule over the
  /// dilute-gas correlation of Laesecke and Muzny 2017 for CO2 and CoolProp
  /// 8.1.0 for the other gases.
  #[test]
  fn viscosity_and_free_path()
  {
    let gas = mars_air::<f64>();
    let table = [
      (120.0, 6.3977e-6), (140.0, 7.3543e-6), (160.0, 8.3210e-6),
      (180.0, 9.2970e-6), (200.0, 1.0279e-5), (220.0, 1.1265e-5),
      (240.0, 1.2249e-5), (260.0, 1.3229e-5), (300.0, 1.5168e-5)];
    for (temperature, viscosity) in table
    {
      assert_relative(gas.dynamic_viscosity(temperature), viscosity, 0.0283);
      if (140.0..=260.0).contains(&temperature)
      {
        assert_relative(gas.dynamic_viscosity(temperature), viscosity, 0.012);
      }
    }
    // Chapman and Enskog: d^2 = 5/16 sqrt(m k T / pi) / mu, at 139 K.
    let boltzmann = MOLAR_GAS_CONSTANT / AVOGADRO_CONSTANT;
    let mass = gas.molar_mass() / AVOGADRO_CONSTANT;
    let diameter = (5.0 / 16.0
      * (mass * boltzmann * 139.0 / PI).sqrt() / 7.306e-6).sqrt();
    assert_relative(diameter, COLLISION_DIAMETER, 0.005);
    let rare = above_areoid(&reference_atmosphere(), 1.0e5);
    assert_relative(rare.mean_free_path, boltzmann * 139.0
      / (2.0_f64.sqrt() * PI * COLLISION_DIAMETER.powi(2) * rare.pressure),
      1.0e-12);
    assert_relative(rare.mean_free_path, 0.46, 0.02);
  }

  /// Section 9.4.
  #[test]
  fn mars_beside_the_earth()
  {
    let earth = us_standard_atmosphere_1976::<f64>().state_at_altitude(0.0);
    let (mut least, mut greatest) = (f64::INFINITY, 0.0_f64);
    for degrees in 0..360
    {
      let ground =
        above_areoid(&season(degrees as f64, 0.0).atmosphere(), -3_624.0);
      least = least.min(ground.density);
      greatest = greatest.max(ground.density);
      assert!((ground.speed_of_sound - 234.0).abs() < 1.0);
    }
    assert!((least - 0.0167).abs() < 1.0e-4, "{least}");
    assert!((greatest - 0.0218).abs() < 1.0e-4, "{greatest}");
    let ratio = earth.density / (0.5 * (least + greatest));
    assert!(ratio > 60.0 && ratio < 70.0, "{ratio}");
    let scale_height = |state: &AtmosphereState<f64>, gravity: f64|
      state.pressure / (state.density * gravity);
    let mars = above_areoid(&reference_atmosphere(), 0.0);
    assert_relative(scale_height(&mars, 3.7187), 10_981.0, 1.0e-3);
    assert_relative(scale_height(&earth, 9.80665), 8_434.0, 1.0e-3);
  }

  /// Section 9.2: Seiff and Kirk 1977, Table 3, against the column.
  #[test]
  fn the_vikings_on_the_ground()
  {
    let cases = [(97.0, -3_624.0, 762.0), (117.6, -4_481.0, 782.0)];
    for (degrees, altitude, pressure) in cases
    {
      let state = above_areoid(&season(degrees, 0.0).atmosphere(), altitude);
      assert_relative(state.pressure, pressure, 0.01);
    }
  }

  /// Test 18: https://www.grc.nasa.gov/www/k-12/airplane/atmosmrm.html, with
  /// 0.699 kPa.
  #[test]
  fn the_classroom_equations_leave_the_atmosphere()
  {
    let glenn = |altitude: f64|
    {
      let celsius = if altitude < 7_000.0 { -31.0 - 0.000998 * altitude }
        else { -23.4 - 0.00222 * altitude };
      let temperature = celsius + 273.1;
      let pressure = 0.699 * (-0.00009 * altitude).exp();
      (temperature, pressure / (0.1921 * temperature))
    };
    let reference = reference_atmosphere::<f64>();
    let expected = [
      (0.0, 242.1, 1.182), (10.0, 227.5, 1.221), (20.0, 205.3, 1.374),
      (30.0, 183.1, 1.700), (50.0, 138.7, 3.459), (80.0, 72.1, 21.47),
      (100.0, 27.7, 131.5)];
    for (kilometres, temperature, ratio) in expected
    {
      let altitude = kilometres * 1.0e3;
      let (glenn_temperature, glenn_density) = glenn(altitude);
      assert!((glenn_temperature - temperature).abs() < 0.06);
      assert_relative(
        glenn_density / above_areoid(&reference, altitude).density, ratio,
        1.0e-3);
    }
  }

  // -- Wind -----------------------------------------------------------------

  /// Test 14.
  #[test]
  fn the_design_wind_returns_its_mean_and_its_bounds()
  {
    let profiles = [-3.0, 0.0, 3.0].map(|deviations|
      insight_design_wind(deviations, -deviations).unwrap());
    for (kilometres, east, north) in INSIGHT_DESIGN_WIND
    {
      let altitude = altitude_above_level_ellipsoid(kilometres * 1.0e3);
      for (i, profile) in profiles.iter().enumerate()
      {
        let velocity = profile.wind_at(altitude).velocity();
        assert!((velocity[0] - east[i]).abs() < 1.0e-9, "{velocity:?}");
        assert!((velocity[1] - north[2 - i]).abs() < 1.0e-9, "{velocity:?}");
        assert_eq!(velocity[2], 0.0);
      }
    }
    // Linear in the deviation on each side, and independent components.
    let altitude = altitude_above_level_ellipsoid(40_000.0);
    let at = |east: f64, north: f64| insight_design_wind(east, north).unwrap()
      .wind_at(altitude).velocity();
    assert!((at(1.5, 0.0)[0] - (-75.5 + 99.8 / 2.0)).abs() < 1.0e-9);
    assert!((at(-1.0, 0.0)[0] - (-75.5 - 96.5 / 3.0)).abs() < 1.0e-9);
    assert!((at(-1.0, 2.0)[1] - (14.2 + 2.0 * 29.9 / 3.0)).abs() < 1.0e-9);
  }

  #[test]
  fn the_design_wind_is_constant_beyond_its_table_and_refuses_nonsense()
  {
    let wind = insight_design_wind(0.0, 0.0).unwrap();
    assert_eq!(wind.wind_at(1.0e5), wind.wind_at(47_810.0));
    assert_eq!(wind.wind_at(-1.0e4), wind.wind_at(-2_190.0));
    for bad in [f64::NAN, f64::INFINITY]
    {
      assert!(insight_design_wind(bad, 0.0).is_err());
      assert!(insight_design_wind(0.0, bad).is_err());
    }
  }

  // -- Dispersions ----------------------------------------------------------

  fn stream(trajectory: u32) -> RandomStream
  {
    RandomStream { seed: 0x0123_4567_89AB_CDEF, trajectory, channel: 3 }
  }

  /// A separate script writes Philox-4x32-10 and the Gauss-Markov recursion
  /// from the note (Python 3, `math` alone; stream of seed 0x0123456789ABCDEF,
  /// trajectory 7, channel 3).
  #[test]
  fn a_dispersion_is_the_published_function_of_its_stream()
  {
    let dispersion = DensityDispersion::<f64>::sample(&stream(7));
    assert_relative(dispersion.long_part(), 0.4944544266451398, 1.0e-12);
    let short = [
      (-9_000.0, -0.030124073725995702), (0.0, 1.8637384100741077),
      (30_000.0, -1.439958238099917), (61_234.5, 1.359665218257761),
      (100_000.0, -0.7224996010934319), (160_000.0, 1.9404103141044589)];
    let logarithms = [
      0.032566529818106565, 0.07044377949410863, -0.018779108556316204,
      0.27758355310658545, 0.046853161469880444, 1.2851669458928578];
    let uncertainty = mars_density_uncertainty(MarsDensityBase::Season);
    for ((altitude, value), logarithm) in short.into_iter().zip(logarithms)
    {
      assert!((dispersion.short_part(altitude) - value).abs() < 1.0e-12);
      let found = dispersion.logarithm(&uncertainty, altitude);
      assert!((found - logarithm).abs() < 1.0e-12, "{altitude}: {found}");
      assert_relative(
        dispersion.density_factor(&uncertainty, altitude), logarithm.exp(),
        1.0e-12);
    }
  }

  /// Test 15. 40 000 flights: means to 4 standard errors, second moments to
  /// 4 sqrt(2/N) = 0.028.
  #[test]
  fn dispersions_have_the_stated_covariance()
  {
    const FLIGHTS: u32 = 40_000;
    let altitudes = [-1.0e4, 0.0, 1_250.0, 8_000.0, 33_100.0, 70_000.0,
      1.5e5, 3.0e5];
    let uncertainties = [
      mars_density_uncertainty::<f64>(MarsDensityBase::Season),
      mars_density_uncertainty::<f64>(MarsDensityBase::Reference),
      kennedy_density_uncertainty::<f64>()];
    let mut sums = [[0.0_f64; 8]; 3];
    let mut products = [[[0.0_f64; 8]; 8]; 3];
    for trajectory in 0..FLIGHTS
    {
      let dispersion = DensityDispersion::sample(&stream(trajectory));
      for (k, uncertainty) in uncertainties.iter().enumerate()
      {
        let x = altitudes.map(|z| dispersion.logarithm(uncertainty, z));
        for i in 0..8
        {
          sums[k][i] += x[i];
          for j in 0..8 { products[k][i][j] += x[i] * x[j]; }
        }
      }
    }
    let n = FLIGHTS as f64;
    for (k, uncertainty) in uncertainties.iter().enumerate()
    {
      let deviation = |z: f64| uncertainty.long_deviation(z)
        .hypot(uncertainty.short_deviation(z));
      for i in 0..8
      {
        let (zi, si) = (altitudes[i], deviation(altitudes[i]));
        let mean = sums[k][i] / n;
        assert!(mean.abs() < 4.0 * si / n.sqrt(), "mean {k} {zi}: {mean}");
        for j in 0..8
        {
          let (zj, sj) = (altitudes[j], deviation(altitudes[j]));
          // Constant beyond the last knot at 150 km.
          let distance = (zi.min(1.5e5) - zj.min(1.5e5)).abs();
          let expected = uncertainty.long_deviation(zi)
            * uncertainty.long_deviation(zj)
            + uncertainty.short_deviation(zi) * uncertainty.short_deviation(zj)
              * (-distance / SHORT_CORRELATION_LENGTH).exp();
          let found = products[k][i][j] / n;
          assert!((found - expected).abs() < 0.03 * si * sj,
            "covariance {k} {zi} {zj}: {found} against {expected}");
        }
      }
    }
  }

  /// Unit variance halfway between knots is exact: the interpolation weights
  /// and the correlation leave no gap. Checked at the middle of a step.
  #[test]
  fn the_variance_is_one_between_the_knots()
  {
    let correlation = knot_correlation::<f64>();
    assert_relative(correlation, 0.7316156289466418, 1.0e-15);
    for fraction in [0.0, 0.1, 0.5, 0.73, 1.0]
    {
      let variance = 1.0
        - 2.0 * fraction * (1.0 - fraction) * (1.0 - correlation);
      let bracket = (1.0_f64 - fraction).powi(2) + fraction * fraction
        + 2.0 * fraction * (1.0 - fraction) * correlation;
      assert_relative(bracket / variance, 1.0, 1.0e-14);
    }
  }

  #[test]
  fn dispersions_are_continuous_and_bounded_by_their_table()
  {
    let dispersion = DensityDispersion::<f64>::sample(&stream(1));
    for knot in 0..=DISPERSION_INTERVALS
    {
      let altitude = DISPERSION_BOTTOM + DISPERSION_SPACING * knot as f64;
      let below = dispersion.short_part(altitude - 1.0e-4);
      let above = dispersion.short_part(altitude + 1.0e-4);
      assert!((below - above).abs() < 1.0e-6, "{altitude}");
    }
    let end = dispersion.short_part(1.5e5);
    assert_eq!(dispersion.short_part(4.0e5), end);
    assert_eq!(dispersion.short_part(f64::INFINITY), end);
    assert_eq!(dispersion.short_part(-1.0e4),
      dispersion.short_part(f64::NEG_INFINITY));
    // A bad altitude gives a bad density, not a panic.
    let uncertainty = mars_density_uncertainty(MarsDensityBase::Season);
    assert!(dispersion.density_factor(&uncertainty, f64::NAN).is_nan());
    assert!(dispersion.short_part(f64::NAN).is_nan());
  }

  /// Test 16.
  #[test]
  fn a_dispersed_state_keeps_the_gas_law()
  {
    let atmosphere = reference_atmosphere::<f64>();
    for altitude in [-5.0e3, 2.0e4, 1.5e5, 3.0e5]
    {
      let state = atmosphere.state_at_altitude(altitude);
      for factor in [0.3, 1.0, 2.5]
      {
        let dispersed = dispersed_state(&state, factor);
        assert_relative(dispersed.density, factor * state.density, 1.0e-15);
        assert_relative(dispersed.pressure, factor * state.pressure, 1.0e-15);
        assert_relative(
          dispersed.mean_free_path, state.mean_free_path / factor, 1.0e-15);
        assert_eq!(dispersed.temperature, state.temperature);
        assert_eq!(dispersed.molar_mass, state.molar_mass);
        assert_eq!(dispersed.speed_of_sound, state.speed_of_sound);
        assert_eq!(dispersed.dynamic_viscosity, state.dynamic_viscosity);
        assert_eq!(dispersed.heat_capacity_ratio, state.heat_capacity_ratio);
      }
    }
    let none = DensityDispersion::<f64>::none();
    for base in [MarsDensityBase::Reference, MarsDensityBase::Season]
    {
      assert_eq!(none.density_factor(&mars_density_uncertainty(base), 5.0e4),
        1.0);
    }
  }

  /// Tests 15 and 17: the tables as printed.
  #[test]
  fn deviations_are_those_of_the_tables()
  {
    let season = mars_density_uncertainty::<f64>(MarsDensityBase::Season);
    let reference =
      mars_density_uncertainty::<f64>(MarsDensityBase::Reference);
    for (kilometres, short, without, with) in DENSITY_DEVIATIONS
    {
      let altitude = altitude_above_level_ellipsoid(kilometres * 1.0e3);
      let total = |table: &DensityUncertainty<f64>|
        table.long_deviation(altitude).hypot(table.short_deviation(altitude));
      assert_relative(season.short_deviation(altitude), short, 1.0e-12);
      assert_relative(total(&season), with, 1.0e-12);
      assert_relative(total(&reference), without, 1.0e-12);
      assert!(with <= without);
    }
    let kennedy = kennedy_density_uncertainty::<f64>();
    let expected = [
      (0.0, 0.02500), (2.0, 0.01494), (4.0, 0.00959), (6.0, 0.00896),
      (8.0, -0.01189), (10.0, -0.01666), (15.0, -0.02828), (20.0, -0.02254),
      (25.0, -0.02004), (30.0, -0.02515), (35.0, -0.03501),
      (40.0, -0.04633), (50.0, -0.06509), (60.0, -0.07839),
      (70.0, -0.08348), (80.0, -0.06391), (90.0, 0.03817)];
    for (kilometres, long) in expected
    {
      let altitude = kilometres * 1.0e3;
      assert!((kennedy.long_deviation(altitude) - long).abs() < 6.0e-6);
      assert_eq!(kennedy.short_deviation(altitude), 0.0);
    }
    // Earth-GRAM 2023 at 40 km near 22 N: 4.72 % in all, NTRS 20230014404.
    assert_relative(-kennedy.long_deviation(4.0e4), 0.0472, 0.02);
  }

  // -- Refusals and extremes ------------------------------------------------

  /// Test 19.
  #[test]
  fn what_is_not_a_season_is_refused()
  {
    let longitude = Err(MarsError::SolarLongitudeOutOfRange);
    let dust = Err(MarsError::DustOutOfRange);
    for bad in [97.0, -1.0e-9, 2.0 * PI + 1.0e-9, f64::NAN, f64::INFINITY]
    {
      assert_eq!(MarsSeason::new(bad, 0.0), longitude, "{bad}");
    }
    for bad in [-0.01, 2.0_f64.next_up(), f64::NAN, f64::INFINITY]
    {
      assert_eq!(MarsSeason::new(1.0, bad), dust, "{bad}");
    }
    let season = MarsSeason::new(2.0 * PI, 2.0).unwrap();
    assert_eq!((season.solar_longitude(), season.dust()), (2.0 * PI, 2.0));
  }

  #[test]
  fn deviations_out_of_range_are_refused()
  {
    let new = DensityUncertainty::<f64>::new;
    let deviation = Err(MarsError::DeviationOutOfRange);
    let altitudes = Err(MarsError::AltitudesNotIncreasing);
    assert!(new(&[0.0, 1.0], &[-0.1, 0.1], &[0.0, 0.1]).is_ok());
    assert!(new(&[0.0], &[-3.0], &[3.0]).is_ok());
    assert_eq!(new(&[0.0], &[-3.001], &[0.1]), deviation);
    assert_eq!(new(&[0.0], &[0.1], &[3.001]), deviation);
    assert_eq!(new(&[0.0], &[f64::NAN], &[0.1]), deviation);
    assert_eq!(new(&[0.0], &[0.1], &[-0.1]), deviation);
    assert_eq!(new(&[1.0, 0.0], &[0.1, 0.1], &[0.1, 0.1]), altitudes);
    assert_eq!(new(&[0.0, 1.0], &[0.1], &[0.1, 0.1]), altitudes);
    assert_eq!(new(&[], &[], &[]), altitudes);
    let many: Vec<f64> = (0..33).map(f64::from).collect();
    assert_eq!(new(&many, &[0.0; 33], &[0.0; 33]), altitudes);
  }

  #[test]
  fn extreme_altitudes_give_air_or_nothing_but_never_a_panic()
  {
    for atmosphere in assorted_atmospheres()
    {
      for altitude in [-3.0e4, -8_190.0, 0.0, 99_810.0, 399_810.0, 1.0e6]
      {
        let state = atmosphere.state_at_altitude(altitude);
        assert!(state.density > 0.0 && state.density.is_finite());
        assert!(state.pressure > 0.0 && state.temperature > 100.0);
        assert!(state.mean_free_path > 0.0);
        assert!(state.speed_of_sound > 180.0);
      }
      assert_eq!(atmosphere.state_at_altitude(f64::INFINITY).density, 0.0);
      assert!(atmosphere.state_at_altitude(f64::NAN).density.is_nan());
      assert_relative(atmosphere.last_node_altitude(), 399_810.0, 1.0e-15);
    }
  }

  #[test]
  fn single_precision_agrees()
  {
    let double = MarsSeason::<f64>::new(4.0, 0.5).unwrap().atmosphere();
    let single = MarsSeason::<f32>::new(4.0, 0.5).unwrap().atmosphere();
    for i in 0..80
    {
      let altitude = -8_000.0 + 5_000.0 * i as f64;
      let a = double.state_at_altitude(altitude);
      let b = single.state_at_altitude(altitude as f32);
      assert_relative(f64::from(b.density), a.density, 5.0e-5);
      assert_relative(f64::from(b.temperature), a.temperature, 1.0e-6);
      assert_relative(f64::from(b.speed_of_sound), a.speed_of_sound, 1.0e-5);
    }
    let double = DensityDispersion::<f64>::sample(&stream(5));
    let single = DensityDispersion::<f32>::sample(&stream(5));
    let uncertainty = mars_density_uncertainty(MarsDensityBase::Season);
    let narrow = mars_density_uncertainty(MarsDensityBase::Season);
    for i in 0..60
    {
      let altitude = -9_000.0 + 2_777.0 * i as f64;
      let a = double.logarithm(&uncertainty, altitude);
      let b = single.logarithm(&narrow, altitude as f32);
      assert!((a - f64::from(b)).abs() < 1.0e-4, "{altitude}: {a} {b}");
    }
  }
}
