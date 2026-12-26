//! The Earth's atmosphere: the U.S. Standard Atmosphere, 1976.
//!
//! Tables, derivation and comparisons:
//! `documents/derivations/PlanetaryAtmospheres.md`, sections 6 and 7. Source:
//! NOAA-S/T 76-1562 (NTRS 19770009539), cited here by printed page. The
//! constants are the standard's own, the gas constant included, so that its
//! tables are reproduced.
//! C++ twin: `Atmosphere/Earth.h`.

use crate::gas::{PerfectGas, SutherlandViscosity};
use crate::hydrostatic_layers::{HydrostaticLayers, Layer};
use crate::planet::EARTH_STANDARD_GRAVITY;
use crate::planetary_atmosphere::{
  MolarMassPoint, PlanetaryAtmosphere, UpperAtmosphereNode};
use cosmos_numerical::field::RealField;

/// Molar gas constant of the standard, J/(mol K). Page 3, as 8.31432e3
/// N m/(kmol K). It is 1.7e-5 below today's value, relatively.
pub const STANDARD_MOLAR_GAS_CONSTANT: f64 = 8.31432;
/// Avogadro constant of the standard, 1/mol. Page 2, as 6.022169e26 1/kmol.
pub const STANDARD_AVOGADRO_CONSTANT: f64 = 6.022169e23;
/// Molar mass of well-mixed dry air, kg/mol. Page 9, as 28.9644 kg/kmol.
pub const SEA_LEVEL_MOLAR_MASS: f64 = 0.0289644;
/// Radius r0 of the geopotential altitude, m. Page 4, as 6356.766 km. It fits
/// gravity at latitude 45.5425 degrees and is not a radius of the ellipsoid.
pub const EFFECTIVE_EARTH_RADIUS: f64 = 6_356_766.0;
/// K, page 4.
pub const SEA_LEVEL_TEMPERATURE: f64 = 288.15;
/// Pa, page 3.
pub const SEA_LEVEL_PRESSURE: f64 = 101_325.0;
/// c_p / c_v, pages 4 and 18.
pub const HEAT_CAPACITY_RATIO: f64 = 1.40;
/// beta of Sutherland's law, kg/(s m K^(1/2)), page 19.
pub const SUTHERLAND_COEFFICIENT: f64 = 1.458e-6;
/// S of Sutherland's law, K, page 19. Pages 2 and 4 round it to 110, with which
/// the standard's viscosity table cannot be reproduced.
pub const SUTHERLAND_TEMPERATURE: f64 = 110.4;
/// Effective collision diameter, m, page 4.
pub const COLLISION_DIAMETER: f64 = 3.65e-10;
/// Geometric altitude where the closed form ends and the table begins, m.
pub const JOINT_ALTITUDE: f64 = 86_000.0;

/// Table 4, page 3: base in geopotential m and lapse rate in K/m, printed in
/// km and K/km.
const TEMPERATURE_LAYERS: [(f64, f64); 7] = [
  (0.0, -6.5e-3),
  (11_000.0, 0.0),
  (20_000.0, 1.0e-3),
  (32_000.0, 2.8e-3),
  (47_000.0, 0.0),
  (51_000.0, -2.8e-3),
  (71_000.0, -2.0e-3),
];

/// Table 8, page 9: geometric altitude in m and M / M0. Pressure, density and
/// speed of sound do not depend on it. The standard's main tables leave it out
/// below 86 km and say so.
const MOLAR_MASS_RATIOS: [(f64, f64); 13] = [
  (80_000.0, 1.000000),
  (80_500.0, 0.999996),
  (81_000.0, 0.999989),
  (81_500.0, 0.999971),
  (82_000.0, 0.999941),
  (82_500.0, 0.999909),
  (83_000.0, 0.999870),
  (83_500.0, 0.999829),
  (84_000.0, 0.999786),
  (84_500.0, 0.999741),
  (85_000.0, 0.999694),
  (85_500.0, 0.999641),
  (86_000.0, 0.999579),
];

/// Tables I and II, pages 68-73 and 92-97: geometric altitude in m, kinetic
/// temperature in K, molecular weight in kg/kmol as printed, density in
/// kg/m^3. The rows are chosen so that interpolation stays within 1 % of the
/// rows between them.
const UPPER_ATMOSPHERE: [(f64, f64, f64, f64); 44] = [
  (91_000.0, 186.87, 28.89, 2.860e-6),
  (94_000.0, 187.74, 28.78, 1.670e-6),
  (97_000.0, 190.40, 28.62, 9.685e-7),
  (100_000.0, 195.08, 28.40, 5.604e-7),
  (103_000.0, 202.23, 28.10, 3.300e-7),
  (106_000.0, 212.89, 27.77, 1.954e-7),
  (108_000.0, 223.29, 27.52, 1.381e-7),
  (110_000.0, 240.00, 27.27, 9.708e-8),
  (112_000.0, 264.00, 27.02, 6.838e-8),
  (114_000.0, 288.00, 26.79, 4.975e-8),
  (117_000.0, 324.00, 26.48, 3.246e-8),
  (120_000.0, 360.00, 26.20, 2.222e-8),
  (124_000.0, 406.22, 25.88, 1.428e-8),
  (128_000.0, 449.04, 25.58, 9.717e-9),
  (133_000.0, 498.20, 25.22, 6.374e-9),
  (138_000.0, 542.90, 24.88, 4.396e-9),
  (144_000.0, 591.24, 24.49, 2.958e-9),
  (150_000.0, 634.39, 24.10, 2.076e-9),
  (157_000.0, 678.93, 23.67, 1.431e-9),
  (165_000.0, 723.13, 23.19, 9.750e-10),
  (175_000.0, 769.81, 22.62, 6.339e-10),
  (185_000.0, 808.51, 22.07, 4.295e-10),
  (200_000.0, 854.56, 21.30, 2.541e-10),
  (215_000.0, 889.39, 20.60, 1.585e-10),
  (230_000.0, 915.78, 19.95, 1.029e-10),
  (250_000.0, 941.33, 19.19, 6.073e-11),
  (275_000.0, 962.54, 18.38, 3.329e-11),
  (300_000.0, 976.01, 17.73, 1.916e-11),
  (330_000.0, 985.88, 17.09, 1.035e-11),
  (360_000.0, 991.65, 16.57, 5.805e-12),
  (400_000.0, 995.83, 15.98, 2.803e-12),
  (450_000.0, 998.22, 15.25, 1.184e-12),
  (500_000.0, 999.24, 14.33, 5.215e-13),
  (540_000.0, 999.61, 13.37, 2.780e-13),
  (580_000.0, 999.80, 12.18, 1.520e-13),
  (620_000.0, 999.89, 10.80, 8.571e-14),
  (660_000.0, 999.94, 9.36, 5.015e-14),
  (700_000.0, 999.97, 8.00, 3.070e-14),
  (740_000.0, 999.98, 6.83, 1.979e-14),
  (780_000.0, 999.99, 5.91, 1.348e-14),
  (820_000.0, 1000.00, 5.23, 9.697e-15),
  (870_000.0, 1000.00, 4.65, 6.873e-15),
  (930_000.0, 1000.00, 4.22, 4.912e-15),
  (1_000_000.0, 1000.00, 3.94, 3.561e-15),
];

/// kg/kmol to kg/mol.
const MOLES_PER_KILOMOLE: f64 = 1.0e-3;

/// The U.S. Standard Atmosphere, 1976: mean air at 45 degrees north for
/// moderate solar activity.
///
/// In closed form from 5 km below sea level to 86 km, interpolated in the
/// standard's own table to 1000 km within 1 %.
///
/// Above 86 km the standard prints no speed of sound and no viscosity: what is
/// returned there continues the formulas with c_p / c_v = 1.4. Above 1000 km
/// the density is an extrapolation with a scale height of 218 km, an estimate
/// that is good to a factor of 2 to 1500 km and no farther.
pub fn us_standard_atmosphere_1976<T: RealField>() -> PlanetaryAtmosphere<T>
{
  build().expect("the published constants form an atmosphere")
}

fn build<T: RealField>() -> Option<PlanetaryAtmosphere<T>>
{
  let number = T::from_f64;
  let gas = PerfectGas::new(
    number(STANDARD_MOLAR_GAS_CONSTANT),
    number(STANDARD_AVOGADRO_CONSTANT),
    number(SEA_LEVEL_MOLAR_MASS),
    number(HEAT_CAPACITY_RATIO),
    SutherlandViscosity::new(
      number(SUTHERLAND_COEFFICIENT), number(SUTHERLAND_TEMPERATURE)).ok()?,
    number(COLLISION_DIAMETER)).ok()?;
  let layers = HydrostaticLayers::new(
    &gas,
    number(EARTH_STANDARD_GRAVITY),
    number(EFFECTIVE_EARTH_RADIUS),
    &TEMPERATURE_LAYERS.map(|(base_altitude, lapse_rate)| Layer {
      base_altitude: number(base_altitude), lapse_rate: number(lapse_rate) }),
    number(SEA_LEVEL_TEMPERATURE),
    number(SEA_LEVEL_PRESSURE)).ok()?;
  let molar_masses = MOLAR_MASS_RATIOS.map(|(altitude, ratio)| MolarMassPoint {
    altitude: number(altitude),
    molar_mass: number(ratio * SEA_LEVEL_MOLAR_MASS),
  });
  let nodes = UPPER_ATMOSPHERE.map(
    |(altitude, temperature, molecular_weight, density)| UpperAtmosphereNode {
      altitude: number(altitude),
      temperature: number(temperature),
      molar_mass: number(molecular_weight * MOLES_PER_KILOMOLE),
      density: number(density),
    });
  PlanetaryAtmosphere::new(
    &layers, &molar_masses, number(JOINT_ALTITUDE), &nodes).ok()
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::hydrostatic_layers::geometric_altitude;

  /// Table I, pages 51-67: geometric altitude in m, temperature in K, pressure
  /// in Pa (printed in mb), density in kg/m^3.
  const PUBLISHED: [(f64, f64, f64, f64); 27] = [
    (-5_000.0, 320.676, 1.7776e5, 1.9311),
    (-1_000.0, 294.651, 1.1393e5, 1.3470),
    (0.0, 288.150, 1.01325e5, 1.2250),
    (1_000.0, 281.651, 8.9876e4, 1.1117),
    (2_000.0, 275.154, 7.9501e4, 1.0066),
    (3_000.0, 268.659, 7.0121e4, 9.0925e-1),
    (7_000.0, 242.700, 4.1105e4, 5.9002e-1),
    (8_000.0, 236.215, 3.5651e4, 5.2579e-1),
    (9_000.0, 229.733, 3.0800e4, 4.6706e-1),
    (10_000.0, 223.252, 2.6499e4, 4.1351e-1),
    (11_000.0, 216.774, 2.2699e4, 3.6480e-1),
    (12_000.0, 216.650, 1.9399e4, 3.1194e-1),
    (15_000.0, 216.650, 1.2111e4, 1.9476e-1),
    (20_000.0, 216.650, 5.5293e3, 8.8910e-2),
    (25_000.0, 221.552, 2.5492e3, 4.0084e-2),
    (30_000.0, 226.509, 1.1970e3, 1.8410e-2),
    (32_000.0, 228.490, 8.8906e2, 1.3555e-2),
    (38_000.0, 244.818, 3.7713e2, 5.3666e-3),
    (40_000.0, 250.350, 2.8714e2, 3.9957e-3),
    (45_000.0, 264.164, 1.4910e2, 1.9663e-3),
    (50_000.0, 270.650, 7.9779e1, 1.0269e-3),
    (55_000.0, 260.771, 4.2525e1, 5.6810e-4),
    (60_000.0, 247.021, 2.1958e1, 3.0968e-4),
    (65_000.0, 233.292, 1.0929e1, 1.6321e-4),
    (70_000.0, 219.585, 5.2209, 8.2829e-5),
    (75_000.0, 208.399, 2.3881, 3.9921e-5),
    (80_000.0, 198.639, 1.0524, 1.8458e-5),
  ];

  /// Pressure in mb printed beside each row of `UPPER_ATMOSPHERE`.
  const UPPER_PRESSURES: [f64; 44] = [
    1.5381e-3, 9.0560e-4, 5.3571e-4, 3.2011e-4, 1.9742e-4, 1.2454e-4,
    9.3188e-5, 7.1042e-5, 5.5547e-5, 4.4473e-5, 3.3022e-5, 2.5382e-5,
    1.8635e-5, 1.4183e-5, 1.0468e-5, 7.9739e-6, 5.9380e-6, 4.5422e-6,
    3.4116e-6, 2.5278e-6, 1.7936e-6, 1.3081e-6, 8.4736e-7, 5.6900e-7,
    3.9276e-7, 2.4767e-7, 1.4492e-7, 8.7704e-8, 4.9630e-8, 2.8878e-8,
    1.4518e-8, 6.4468e-9, 3.0236e-9, 1.7281e-9, 1.0378e-9, 6.5969e-10,
    4.4549e-10, 3.1908e-10, 2.4077e-10, 1.8957e-10, 1.5417e-10, 1.2299e-10,
    9.6777e-11, 7.5138e-11,
  ];
  const PASCALS_PER_MILLIBAR: f64 = 100.0;

  /// Rows of the same tables that are not nodes: altitude, temperature,
  /// molecular weight, density, and pressure in mb.
  const BETWEEN: [(f64, f64, f64, f64, f64); 36] = [
    (88_000.0, 186.87, 28.94, 4.875e-6, 2.6173e-3),
    (90_000.0, 186.87, 28.91, 3.416e-6, 1.8359e-3),
    (95_000.0, 188.42, 28.73, 1.393e-6, 7.5966e-4),
    (98_000.0, 191.72, 28.55, 8.071e-7, 4.5057e-4),
    (105_000.0, 208.84, 27.88, 2.325e-7, 1.4477e-4),
    (109_000.0, 230.33, 27.39, 1.161e-7, 8.1142e-5),
    (115_000.0, 300.00, 26.68, 4.289e-8, 4.0096e-5),
    (122_000.0, 383.55, 26.04, 1.767e-8, 2.1635e-5),
    (130_000.0, 469.27, 25.44, 8.152e-9, 1.2505e-5),
    (140_000.0, 559.63, 24.75, 3.831e-9, 7.2028e-6),
    (147_000.0, 613.43, 24.29, 2.466e-9, 5.1781e-6),
    (160_000.0, 696.29, 23.49, 1.233e-9, 3.0395e-6),
    (170_000.0, 747.57, 22.90, 7.815e-10, 2.1210e-6),
    (180_000.0, 790.07, 22.34, 5.194e-10, 1.5271e-6),
    (192_000.0, 831.61, 21.71, 3.336e-10, 1.0627e-6),
    (207_000.0, 872.02, 20.97, 2.027e-10, 7.0092e-7),
    (222_000.0, 902.62, 20.29, 1.290e-10, 4.7717e-7),
    (240_000.0, 929.73, 19.56, 7.858e-11, 3.1059e-7),
    (262_000.0, 952.72, 18.78, 4.519e-11, 1.9056e-7),
    (287_000.0, 969.77, 18.05, 2.540e-11, 1.1346e-7),
    (314_000.0, 981.28, 17.41, 1.429e-11, 6.6975e-8),
    (344_000.0, 988.96, 16.84, 7.869e-12, 3.8430e-8),
    (380_000.0, 994.10, 16.27, 4.013e-12, 2.0384e-8),
    (424_000.0, 997.24, 15.64, 1.843e-12, 9.7692e-9),
    (474_000.0, 998.82, 14.84, 7.952e-13, 4.4498e-9),
    (520_000.0, 999.45, 13.88, 3.796e-13, 2.2729e-9),
    (560_000.0, 999.72, 12.80, 2.049e-13, 1.3303e-9),
    (600_000.0, 999.85, 11.51, 1.137e-13, 8.2130e-10),
    (640_000.0, 999.92, 10.08, 6.523e-14, 5.3801e-10),
    (680_000.0, 999.96, 8.66, 3.900e-14, 3.7438e-10),
    (720_000.0, 999.98, 7.39, 2.448e-14, 2.7553e-10),
    (760_000.0, 999.99, 6.34, 1.622e-14, 2.1265e-10),
    (800_000.0, 999.99, 5.54, 1.136e-14, 1.7036e-10),
    (845_000.0, 1000.00, 4.91, 8.094e-15, 1.3719e-10),
    (900_000.0, 1000.00, 4.40, 5.759e-15, 1.0873e-10),
    (965_000.0, 1000.00, 4.06, 4.152e-15, 8.5039e-11),
  ];

  // The table below is copied from pious-squid, under the MIT licence:
  //
  // Copyright (c) 2018 David RC Dayton
  //
  // Permission is hereby granted, free of charge, to any person obtaining a
  // copy of this software and associated documentation files (the "Software"),
  // to deal in the Software without restriction, including without limitation
  // the rights to use, copy, modify, merge, publish, distribute, sublicense,
  // and/or sell copies of the Software, and to permit persons to whom the
  // Software is furnished to do so, subject to the following conditions:
  //
  // The above copyright notice and this permission notice shall be included in
  // all copies or substantial portions of the Software.
  //
  // THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  // IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  // FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  // AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  // LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
  // FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
  // DEALINGS IN THE SOFTWARE.

  /// `EXPONENTIAL_ATMOSPHERE` of pious-squid: base altitude in km, density in
  /// kg/m^3 and scale height in km.
  const EXPONENTIAL_TABLE: [(f64, f64, f64); 28] = [
    (0.0, 1.225, 7.249),
    (25.0, 3.899e-2, 6.349),
    (30.0, 1.774e-2, 6.682),
    (40.0, 3.972e-3, 7.554),
    (50.0, 1.057e-3, 8.382),
    (60.0, 3.206e-4, 7.714),
    (70.0, 8.77e-5, 6.549),
    (80.0, 1.905e-5, 5.799),
    (90.0, 3.396e-6, 5.382),
    (100.0, 5.297e-7, 5.877),
    (110.0, 9.661e-8, 7.263),
    (120.0, 2.438e-8, 9.473),
    (130.0, 8.484e-9, 12.636),
    (140.0, 3.845e-9, 16.149),
    (150.0, 2.07e-9, 22.523),
    (180.0, 5.464e-10, 29.74),
    (200.0, 2.789e-10, 37.105),
    (250.0, 7.248e-11, 45.546),
    (300.0, 2.418e-11, 53.628),
    (350.0, 9.518e-12, 53.298),
    (400.0, 3.725e-12, 58.515),
    (450.0, 1.585e-12, 60.828),
    (500.0, 6.967e-13, 63.822),
    (600.0, 1.454e-13, 71.835),
    (700.0, 3.614e-14, 88.667),
    (800.0, 1.17e-14, 124.64),
    (900.0, 5.245e-15, 181.05),
    (1000.0, 3.019e-15, 268.0),
  ];

  fn standard() -> PlanetaryAtmosphere<f64> { us_standard_atmosphere_1976() }

  fn relative(value: f64, reference: f64) -> f64
  {
    (value / reference - 1.0).abs()
  }

  /// How far a value lies above a printed one, in units of its fifth digit.
  fn units_above(value: f64, printed: f64) -> f64
  {
    (value - printed) / 10.0_f64.powf(printed.log10().floor() - 4.0)
  }

  #[test]
  fn published_values_are_reproduced_below_80_km()
  {
    let air = standard();
    for (altitude, temperature, pressure, density) in PUBLISHED
    {
      let state = air.state_at_altitude(altitude);
      assert!(
        (state.temperature - temperature).abs() < 5.0e-4,
        "T {} at {altitude}", state.temperature);
      assert!(
        units_above(state.density, density).abs() < 0.5,
        "rho {} at {altitude}", state.density);
      // The standard truncates its pressures in millibars. At 70 km its own
      // arithmetic carried it 7e-7 over the next digit.
      let units = units_above(state.pressure, pressure);
      assert!(
        units > -0.04 && units < 1.0, "p {} at {altitude}", state.pressure);
      assert_eq!(state.molar_mass, SEA_LEVEL_MOLAR_MASS);
    }
  }

  #[test]
  fn published_speed_of_sound_viscosity_and_mean_free_path_are_reproduced()
  {
    let air = standard();
    // Table III, pages 99-115: altitude in m, m/s, Pa s.
    for (altitude, speed, viscosity) in [
      (-5_000.0, 358.99, 1.9422e-5),
      (0.0, 340.294, 1.7894e-5),
      (3_000.0, 328.58, 1.6938e-5),
      (11_000.0, 295.15, 1.4223e-5),
      (27_000.0, 299.72, 1.4592e-5),
      (47_000.0, 329.21, 1.6989e-5),
      (65_000.0, 306.19, 1.5116e-5),
      (80_000.0, 282.54, 1.3208e-5),
    ]
    {
      let state = air.state_at_altitude(altitude);
      assert!((state.speed_of_sound - speed).abs() < 5.1e-3);
      assert!(relative(state.dynamic_viscosity, viscosity) < 5.0e-5);
      assert_eq!(state.heat_capacity_ratio, 1.4);
    }
    // Table II, pages 77 and 91: altitude in m, m.
    for (altitude, path) in [
      (0.0, 6.6332e-8), (60_000.0, 2.6239e-4), (70_000.0, 9.8102e-4),
      (80_000.0, 4.4022e-3)]
    {
      let state = air.state_at_altitude(altitude);
      assert!(relative(state.mean_free_path, path) < 2.5e-5);
    }
    // Pages 92-97, printed with two or three digits.
    for (altitude, path, tolerance) in [
      (100_000.0, 1.42e-1, 4.0e-3), (120_000.0, 3.31, 2.0e-3),
      (300_000.0, 2.6e3, 0.02), (1_000_000.0, 3.1e6, 0.02)]
    {
      let state = air.state_at_altitude(altitude);
      assert!(
        relative(state.mean_free_path, path) < tolerance,
        "{} at {altitude}", state.mean_free_path);
    }
  }

  /// The base states listed in section 6 of the derivation.
  #[test]
  fn layer_bases_have_the_states_of_the_note()
  {
    let air = standard();
    for (base, temperature, pressure) in [
      (0.0, 288.15, 101_325.0),
      (11_000.0, 216.65, 22_632.064),
      (20_000.0, 216.65, 5474.8887),
      (32_000.0, 228.65, 868.01868),
      (47_000.0, 270.65, 110.90631),
      (51_000.0, 270.65, 66.938873),
      (71_000.0, 214.65, 3.9564204),
    ]
    {
      let state = air.state_at_altitude(
        geometric_altitude(EFFECTIVE_EARTH_RADIUS, base));
      assert!((state.temperature - temperature).abs() < 1.0e-9);
      // Eight digits are given.
      assert!(relative(state.pressure, pressure) < 5.0e-8);
    }
  }

  #[test]
  fn molar_mass_falls_between_80_and_86_km()
  {
    let air = standard();
    // Pages 66 and 67 print the molecular-scale temperature 188.893 K and
    // 186.95 K; the kinetic one is M / M0 times that. Page 68 gives 186.87 K.
    let state = air.state_at_altitude(85_000.0);
    assert!((state.temperature - 188.893 * 0.999694).abs() < 6.0e-4);
    assert!((0.0..1.0).contains(&units_above(state.pressure, 4.4568e-1)));
    // From 84 to 85.5 km the printed densities are 0.8e-5 to 1.6e-5 above the
    // closed form, up to two and a half roundings: the arithmetic of 1976.
    assert!(relative(state.density, 8.2196e-6) < 1.6e-5);
    assert!((state.speed_of_sound - 275.52).abs() < 5.1e-3);
    assert!(relative(state.mean_free_path, 9.8858e-3 * 0.999694) < 2.5e-5);

    let joint = air.state_at_altitude(JOINT_ALTITUDE);
    assert!((joint.temperature - 186.8673).abs() < 1.0e-3);
    assert!((joint.molar_mass - 28.9522e-3).abs() < 5.0e-8);
    assert!(relative(joint.pressure, 3.7338e-1) < 1.0e-5);
    assert!(relative(joint.density, 6.958e-6) < 7.2e-5);
  }

  /// Oxygen dissociates ever faster with height, so M / M0 falls and is
  /// concave. A misread digit would break one or the other.
  #[test]
  fn molar_mass_ratios_fall_and_are_concave()
  {
    for rows in MOLAR_MASS_RATIOS.windows(3)
    {
      let (first, second) = (rows[1].1 - rows[0].1, rows[2].1 - rows[1].1);
      assert!(first < 0.0 && second < 0.0);
      let bend = second - first;
      assert!(bend < 0.5e-6 && bend > -1.25e-5, "{bend:e} at {}", rows[1].0);
      assert_eq!(rows[2].0 - rows[1].0, 500.0);
    }
  }

  /// The printed columns satisfy the gas law, so no digit of a node was
  /// misread by more than the rounding of the molecular weight.
  #[test]
  fn nodes_satisfy_the_gas_law_with_the_printed_pressure()
  {
    let air = standard();
    for (row, pressure) in UPPER_ATMOSPHERE.iter().zip(UPPER_PRESSURES)
    {
      let state = air.state_at_altitude(row.0);
      assert_eq!(state.density, row.3);
      assert_eq!(state.temperature, row.1);
      let rounding = 0.5e-2 / row.2 + 0.5e-3 + 5.0e-5;
      assert!(
        relative(state.pressure, pressure * PASCALS_PER_MILLIBAR) < rounding,
        "at {}", row.0);
    }
  }

  /// The standard's temperature formulas above 86 km, Eqs. (25)-(31), which
  /// the module does not use.
  #[test]
  fn node_temperatures_follow_the_defining_formulas()
  {
    let formula = |z: f64| -> f64 {
      let z = z * 1.0e-3;
      let radius = 6356.766;
      if z <= 91.0
      {
        186.8673
      }
      else if z <= 110.0
      {
        263.1905 - 76.3232 * (1.0 - ((z - 91.0) / 19.9429).powi(2)).sqrt()
      }
      else if z <= 120.0
      {
        240.0 + 12.0 * (z - 110.0)
      }
      else
      {
        let reduced = (z - 120.0) * (radius + 120.0) / (radius + z);
        1000.0 - 640.0 * (-0.01875 * reduced).exp()
      }
    };
    for (altitude, temperature, _, _) in UPPER_ATMOSPHERE
    {
      let expected = formula(altitude);
      assert!(
        (temperature - expected).abs() < 6.0e-3,
        "{temperature} against {expected} at {altitude}");
    }
  }

  #[test]
  fn interpolation_stays_within_one_per_cent_of_the_rows_between()
  {
    let air = standard();
    let mut worst = [0.0_f64; 4];
    for (altitude, temperature, molecular_weight, density, pressure) in BETWEEN
    {
      let state = air.state_at_altitude(altitude);
      let errors = [
        relative(state.temperature, temperature),
        relative(state.molar_mass, molecular_weight * 1.0e-3),
        relative(state.density, density),
        relative(state.pressure, pressure * PASCALS_PER_MILLIBAR),
      ];
      for (worst, error) in worst.iter_mut().zip(errors)
      {
        *worst = worst.max(error);
      }
    }
    assert!(worst.iter().all(|error| *error < 0.01), "{worst:?}");
  }

  /// Above the joint pressure is not integrated, so its balance with the
  /// weight of the air overhead is a test of the table.
  #[test]
  fn upper_atmosphere_is_in_hydrostatic_balance()
  {
    let air = standard();
    let weight_density = |z: f64| {
      let ratio = EFFECTIVE_EARTH_RADIUS / (EFFECTIVE_EARTH_RADIUS + z);
      air.state_at_altitude(z).density * EARTH_STANDARD_GRAVITY * ratio * ratio
    };
    let top = 1.0e6;
    let mut pressure = air.state_at_altitude(top).pressure;
    let step = 100.0;
    // Midpoint rule downward from 1000 km.
    for i in 0..9140
    {
      let z = top - i as f64 * step;
      pressure += step * weight_density(z - 0.5 * step);
      let here = air.state_at_altitude(z - step).pressure;
      assert!(relative(pressure, here) < 0.006, "at {}", z - step);
    }
    assert!(relative(pressure, 3.7338e-1) < 3.0e-4);
  }

  #[test]
  fn density_and_pressure_fall_with_altitude()
  {
    let air = standard();
    let mut below = air.state_at_altitude(-5_000.0);
    for i in -49..30_000
    {
      let state = air.state_at_altitude(i as f64 * 100.0);
      assert!(state.density < below.density && state.pressure < below.pressure);
      below = state;
    }
  }

  /// Section 7.1 of the derivation.
  #[test]
  fn exponential_table_compared_with_the_standard()
  {
    let air = standard();
    let ratio = |altitude: f64| {
      let shell = EXPONENTIAL_TABLE.iter()
        .rposition(|(base, _, _)| *base <= altitude).unwrap();
      let (base, density, scale_height) = EXPONENTIAL_TABLE[shell];
      density * (-(altitude - base) / scale_height).exp()
        / air.state_at_altitude(altitude * 1.0e3).density
    };
    for (altitude, expected) in [
      (0.0, 1.000), (11.0, 0.736), (25.0, 0.973), (50.0, 1.029), (80.0, 1.032),
      (100.0, 0.945), (120.0, 1.097), (150.0, 0.997), (200.0, 1.098),
      (300.0, 1.262), (400.0, 1.329), (500.0, 1.336), (600.0, 1.274),
      (700.0, 1.177), (800.0, 1.023), (900.0, 0.903), (1000.0, 0.848)]
    {
      let ratio = ratio(altitude);
      assert!(
        (ratio - expected).abs() < 5.1e-4, "{ratio} at {altitude} km");
    }
    let ratios: Vec<f64> =
      (0..=1800).map(|i| ratio(100.0 + 0.5 * i as f64)).collect();
    let least = ratios.iter().copied().fold(f64::INFINITY, f64::min);
    let greatest = ratios.iter().copied().fold(0.0, f64::max);
    let mean = ratios.iter().sum::<f64>() / ratios.len() as f64;
    assert!((least - 0.848).abs() < 5.1e-4, "least {least}");
    assert!((greatest - 1.359).abs() < 5.1e-4, "greatest {greatest}");
    assert!((mean - 1.17).abs() < 5.1e-3, "mean {mean}");
  }

  /// Section 7.2 of the derivation: what two textbook models lose.
  #[test]
  fn textbook_models_compared_with_the_standard()
  {
    let air = standard();
    let at_geopotential = |altitude: f64| air.state_at_altitude(
      geometric_altitude(EFFECTIVE_EARTH_RADIUS, altitude));
    // Zipfel, pp. 265-266: isothermal at 216 K above 11 km.
    for (altitude, pressure_ratio, density_ratio) in
      [(25_000.0, 0.991, 1.017), (50_000.0, 0.636, 0.797),
        (80_000.0, 0.481, 0.437)]
    {
      let pressure = 22_630.0 * (-1.5769e-4 * (altitude - 11_000.0_f64)).exp();
      let density = pressure / (287.053 * 216.0);
      let state = at_geopotential(altitude);
      assert!((pressure / state.pressure - pressure_ratio).abs() < 5.1e-4);
      assert!((density / state.density - density_ratio).abs() < 5.1e-4);
    }
    // Humble, Eq. (3.134), p. 117: one exponential of 7010.4 m.
    let error = |altitude: f64| SEA_LEVEL_PRESSURE * (-altitude / 7010.4).exp()
      - air.state_at_altitude(altitude).pressure;
    let least = (0..86_000).map(|z| error(z as f64)).fold(0.0, f64::min);
    assert!((least + 4426.0).abs() < 1.0, "{least}");
  }

  /// The tail above 1000 km against the mean densities of Humble's Table 2.5,
  /// p. 46, at 1250, 1500 and 2000 km.
  #[test]
  fn tail_is_an_estimate()
  {
    let air = standard();
    for (altitude, mean_density, ratio) in [
      (1.25e6, 5.70e-16, 1.98), (1.5e6, 2.79e-16, 1.28),
      (2.0e6, 9.09e-17, 0.395)]
    {
      let density = air.state_at_altitude(altitude).density;
      assert!((density / mean_density - ratio).abs() < 0.01 * ratio);
    }
  }

  #[test]
  fn single_precision_atmosphere_is_the_same_air()
  {
    let single = us_standard_atmosphere_1976::<f32>();
    let double = standard();
    for i in -50..12_000
    {
      let altitude = i as f64 * 100.0;
      let one = single.state_at_altitude(altitude as f32);
      let other = double.state_at_altitude(altitude);
      assert!(relative(f64::from(one.density), other.density) < 1.0e-5);
      assert!(relative(f64::from(one.pressure), other.pressure) < 1.0e-5);
      assert!(relative(f64::from(one.temperature), other.temperature) < 1.0e-6);
    }
  }
}
