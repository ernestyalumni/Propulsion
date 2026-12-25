//------------------------------------------------------------------------------
/// \file Earth.h
/// \brief The U.S. Standard Atmosphere, 1976, from -5 to 1000 km.
///
/// Derivation: documents/derivations/PlanetaryAtmospheres.md, section 6.
/// Source: U.S. Standard Atmosphere, 1976, NOAA-S/T 76-1562, NTRS 19770009539.
/// 0 to 86 km in closed form, with the standard's fall of the molar mass from
/// 80 to 86 km applied; its own tables leave that correction to the reader
/// (p. 9). 86 to 1000 km through 44 rows of its Tables I and II, at most 1
/// percent off between them. Above 1000 km the last scale height continues,
/// which is an extrapolation and not data.
///
/// The constants are the standard's own. Its gas constant is not today's, and
/// only the old one reproduces its tables.
///
/// Rust twin: cosmos_atmosphere::earth.
//------------------------------------------------------------------------------
#ifndef ATMOSPHERE_EARTH_H
#define ATMOSPHERE_EARTH_H

#include "Atmosphere/Gas.h"
#include "Atmosphere/HydrostaticLayers.h"
#include "Atmosphere/Planet.h"
#include "Atmosphere/PlanetaryAtmosphere.h"

#include <concepts>
#include <cstddef>
#include <iterator>
#include <span>

namespace Atmosphere
{
namespace Earth
{

/// Printed as 8.31432e3 N m/(kmol K), p. 3; J/(mol K).
inline constexpr double standard_molar_gas_constant {8.31432};
/// Printed as 6.022169e26 1/kmol, p. 2; 1/mol.
inline constexpr double standard_avogadro_constant {6.022169e23};
/// Printed as 28.9644 kg/kmol, p. 9; kg/mol.
inline constexpr double sea_level_molar_mass {0.0289644};
/// r0 of the geopotential altitude, printed as 6356.766 km, p. 4; m. It
/// belongs to latitude 45.5425 degrees and is not a radius of the Earth.
inline constexpr double effective_earth_radius {6356766.0};
/// p. 4, K.
inline constexpr double sea_level_temperature {288.15};
/// p. 3, Pa.
inline constexpr double sea_level_pressure {101325.0};
/// pp. 4 and 18.
inline constexpr double heat_capacity_ratio {1.40};
/// beta, p. 19, kg/(s m K^(1/2)).
inline constexpr double sutherland_coefficient {1.458e-6};
/// S, p. 19, K.
inline constexpr double sutherland_temperature {110.4};
/// sigma, p. 4, m.
inline constexpr double collision_diameter {3.65e-10};

/// The closed form answers below this geometric altitude, m.
inline constexpr double joint_altitude {86000.0};

/// Table 4, p. 3: geopotential base, m, and dT_M/dH, K/m.
inline constexpr Layer<double> standard_layers[] {
  {0.0, -6.5e-3},
  {11000.0, 0.0},
  {20000.0, 1.0e-3},
  {32000.0, 2.8e-3},
  {47000.0, 0.0},
  {51000.0, -2.8e-3},
  {71000.0, -2.0e-3}};

/// Geometric altitude, m, and M / M0.
struct MolarMassRatio
{
  double altitude;
  double ratio;
};

/// Table 8, p. 9.
inline constexpr MolarMassRatio molar_mass_ratios[] {
  {80.0e3, 1.0},
  {80.5e3, 0.999996},
  {81.0e3, 0.999989},
  {81.5e3, 0.999971},
  {82.0e3, 0.999941},
  {82.5e3, 0.999909},
  {83.0e3, 0.999870},
  {83.5e3, 0.999829},
  {84.0e3, 0.999786},
  {84.5e3, 0.999741},
  {85.0e3, 0.999694},
  {85.5e3, 0.999641},
  {86.0e3, 0.999579}};

/// Tables I and II, pp. 68-73 and 92-97: geometric altitude, m, kinetic
/// temperature, K, molar mass, kg/mol (printed in g/mol), density, kg/m^3.
inline constexpr UpperAtmosphereNode<double> upper_nodes[] {
  {91.0e3, 186.87, 28.89e-3, 2.860e-6},
  {94.0e3, 187.74, 28.78e-3, 1.670e-6},
  {97.0e3, 190.40, 28.62e-3, 9.685e-7},
  {100.0e3, 195.08, 28.40e-3, 5.604e-7},
  {103.0e3, 202.23, 28.10e-3, 3.300e-7},
  {106.0e3, 212.89, 27.77e-3, 1.954e-7},
  {108.0e3, 223.29, 27.52e-3, 1.381e-7},
  {110.0e3, 240.00, 27.27e-3, 9.708e-8},
  {112.0e3, 264.00, 27.02e-3, 6.838e-8},
  {114.0e3, 288.00, 26.79e-3, 4.975e-8},
  {117.0e3, 324.00, 26.48e-3, 3.246e-8},
  {120.0e3, 360.00, 26.20e-3, 2.222e-8},
  {124.0e3, 406.22, 25.88e-3, 1.428e-8},
  {128.0e3, 449.04, 25.58e-3, 9.717e-9},
  {133.0e3, 498.20, 25.22e-3, 6.374e-9},
  {138.0e3, 542.90, 24.88e-3, 4.396e-9},
  {144.0e3, 591.24, 24.49e-3, 2.958e-9},
  {150.0e3, 634.39, 24.10e-3, 2.076e-9},
  {157.0e3, 678.93, 23.67e-3, 1.431e-9},
  {165.0e3, 723.13, 23.19e-3, 9.750e-10},
  {175.0e3, 769.81, 22.62e-3, 6.339e-10},
  {185.0e3, 808.51, 22.07e-3, 4.295e-10},
  {200.0e3, 854.56, 21.30e-3, 2.541e-10},
  {215.0e3, 889.39, 20.60e-3, 1.585e-10},
  {230.0e3, 915.78, 19.95e-3, 1.029e-10},
  {250.0e3, 941.33, 19.19e-3, 6.073e-11},
  {275.0e3, 962.54, 18.38e-3, 3.329e-11},
  {300.0e3, 976.01, 17.73e-3, 1.916e-11},
  {330.0e3, 985.88, 17.09e-3, 1.035e-11},
  {360.0e3, 991.65, 16.57e-3, 5.805e-12},
  {400.0e3, 995.83, 15.98e-3, 2.803e-12},
  {450.0e3, 998.22, 15.25e-3, 1.184e-12},
  {500.0e3, 999.24, 14.33e-3, 5.215e-13},
  {540.0e3, 999.61, 13.37e-3, 2.780e-13},
  {580.0e3, 999.80, 12.18e-3, 1.520e-13},
  {620.0e3, 999.89, 10.80e-3, 8.571e-14},
  {660.0e3, 999.94, 9.36e-3, 5.015e-14},
  {700.0e3, 999.97, 8.00e-3, 3.070e-14},
  {740.0e3, 999.98, 6.83e-3, 1.979e-14},
  {780.0e3, 999.99, 5.91e-3, 1.348e-14},
  {820.0e3, 1000.00, 5.23e-3, 9.697e-15},
  {870.0e3, 1000.00, 4.65e-3, 6.873e-15},
  {930.0e3, 1000.00, 4.22e-3, 4.912e-15},
  {1000.0e3, 1000.00, 3.94e-3, 3.561e-15}};

/// Above 86 km the standard prints no speed of sound and no viscosity, since
/// both lose their meaning as the gas thins. The formulas are continued there
/// with gamma = 1.40 and should not be used as physics.
template <std::floating_point Field = double>
PlanetaryAtmosphere<Field> us_standard_atmosphere_1976()
{
  const PerfectGas<Field> gas {PerfectGas<Field>::create(
    static_cast<Field>(standard_molar_gas_constant),
    static_cast<Field>(standard_avogadro_constant),
    static_cast<Field>(sea_level_molar_mass),
    static_cast<Field>(heat_capacity_ratio),
    SutherlandViscosity<Field>::create(
      static_cast<Field>(sutherland_coefficient),
      static_cast<Field>(sutherland_temperature)),
    static_cast<Field>(collision_diameter))};

  constexpr std::size_t layer_count {std::size(standard_layers)};
  Layer<Field> layers[layer_count] {};
  for (std::size_t i {0}; i < layer_count; ++i)
  {
    layers[i] = Layer<Field> {
      static_cast<Field>(standard_layers[i].base_altitude),
      static_cast<Field>(standard_layers[i].lapse_rate)};
  }

  constexpr std::size_t point_count {std::size(molar_mass_ratios)};
  MolarMassPoint<Field> points[point_count] {};
  for (std::size_t i {0}; i < point_count; ++i)
  {
    points[i] = MolarMassPoint<Field> {
      static_cast<Field>(molar_mass_ratios[i].altitude),
      static_cast<Field>(molar_mass_ratios[i].ratio * sea_level_molar_mass)};
  }

  constexpr std::size_t node_count {std::size(upper_nodes)};
  UpperAtmosphereNode<Field> nodes[node_count] {};
  for (std::size_t i {0}; i < node_count; ++i)
  {
    nodes[i] = UpperAtmosphereNode<Field> {
      static_cast<Field>(upper_nodes[i].altitude),
      static_cast<Field>(upper_nodes[i].temperature),
      static_cast<Field>(upper_nodes[i].molar_mass),
      static_cast<Field>(upper_nodes[i].density)};
  }

  return PlanetaryAtmosphere<Field>::create(
    HydrostaticLayers<Field>::create(
      gas,
      static_cast<Field>(earth_standard_gravity),
      static_cast<Field>(effective_earth_radius),
      layers,
      static_cast<Field>(sea_level_temperature),
      static_cast<Field>(sea_level_pressure)),
    points,
    static_cast<Field>(joint_altitude),
    nodes);
}

} // namespace Earth
} // namespace Atmosphere

#endif // ATMOSPHERE_EARTH_H
