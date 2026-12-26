//------------------------------------------------------------------------------
/// \file Mars.h
/// \brief The atmosphere of Mars from -8 to 400 km: a reference column, its
///   season and its dust, the winds one lander was designed for, and the
///   scatter of density for Monte Carlo flights.
///
/// Derivation: documents/derivations/MarsAtmosphere.md, whose sections the
/// comments name. Every source is listed in its section 0.
///
/// Altitudes that a function takes are above the level ellipsoid of
/// Planet::mars().with_level_flattening(). A name with above_areoid counts from
/// the areoid of the MOLA altimeter, which lies 190 m lower. The tables here do
/// the same, because their sources do.
///
/// Atmospheres and uncertainties are built on the host, once. A kernel reads
/// them, samples a DensityDispersion for each flight and applies its factor.
///
/// Rust twin: cosmos_atmosphere::mars.
//------------------------------------------------------------------------------
#ifndef ATMOSPHERE_MARS_H
#define ATMOSPHERE_MARS_H

#include "Atmosphere/Gas.h"
#include "Atmosphere/HydrostaticLayers.h"
#include "Atmosphere/Planet.h"
#include "Atmosphere/PlanetaryAtmosphere.h"
#include "Atmosphere/Wind.h"
#include "Numerical/Interpolation/FixedTable.h"
#include "Numerical/Random/Philox.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

namespace Atmosphere
{
namespace Mars
{

//------------------------------------------------------------------------------
// Constants.
//------------------------------------------------------------------------------

/// The level ellipsoid has the equatorial radius of the IAU, 3396190 m, and the
/// areoid a mean of 3396000 m; m. Section 2.
inline constexpr double level_ellipsoid_above_areoid {190.0};

/// beta, kg/(s m K^(1/2)), and S, K: a fit from 120 to 300 K to the viscosity
/// of the mixture, within 2.8 percent (estimate). Section 3.1.
inline constexpr double sutherland_coefficient {1.3153e-6};
inline constexpr double sutherland_temperature {158.1};
/// The hard sphere that has the viscosity of the mixture at 139 K, m
/// (estimate). Section 3.1.
inline constexpr double collision_diameter {5.33e-10};

/// Pressure 8000 m below the areoid, Pa: a least-squares fit to 22 published
/// densities (estimate). Section 3.3.
inline constexpr double reference_base_pressure {1076.5};

/// Twice the storm that was measured, the expected state of a global storm.
/// Section 5.2.
inline constexpr double maximum_dust {2.0};

/// Lz of the short part of a dispersion, m. NASA TM 108509, Eq. (16).
inline constexpr double short_correlation_length {8000.0};
/// The most altitudes a DensityUncertainty holds.
inline constexpr int maximum_dispersion_altitudes {32};
/// The short part has 64 intervals, hence 65 knots, from -10 to 150 km, m.
inline constexpr int dispersion_intervals {64};
inline constexpr double dispersion_bottom {-10000.0};
inline constexpr double dispersion_spacing {2500.0};
/// A standard deviation of ln(density) beyond this is a percentage.
inline constexpr double maximum_density_deviation {3.0};

/// z = z_a - 190 m.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field altitude_above_level_ellipsoid(
  const Field altitude_above_areoid)
{
  return altitude_above_areoid -
    static_cast<Field>(level_ellipsoid_above_areoid);
}

//------------------------------------------------------------------------------
// Data. Altitudes are above the areoid, m.
//------------------------------------------------------------------------------

/// Annual means of Curiosity at Gale crater, by volume, with rigid ratios of
/// heat capacities; kg/mol. They add up to 0.99849.
inline constexpr MixtureComponent<double> composition[] {
  {0.951, 44.0095e-3, 7.0 / 5.0},     // CO2
  {0.0259, 28.0134e-3, 7.0 / 5.0},    // N2
  {0.0194, 39.948e-3, 5.0 / 3.0},     // Ar
  {0.00161, 31.9988e-3, 7.0 / 5.0},   // O2
  {0.00058, 28.0101e-3, 7.0 / 5.0}};  // CO

/// h c / k, cm K: takes a wavenumber to a temperature.
inline constexpr double second_radiation_constant {1.438776877};

/// The vibrations of CO2: wavenumber, 1/cm, and degeneracy.
struct Vibration
{
  double wavenumber;
  double degeneracy;
};

inline constexpr Vibration carbon_dioxide_vibrations[] {
  {667.0, 2.0},
  {1333.0, 1.0},
  {2349.0, 1.0}};

/// Temperature without dust, and what dust = 1 adds to it, K. Section 3.2.
struct TemperatureNode
{
  double altitude;
  double temperature;
  double warming;
};

inline constexpr TemperatureNode temperature_nodes[] {
  {-8000.0, 214.0, 10.0},
  {-2080.0, 214.0, 10.0},
  {2920.0, 213.0, 10.0},
  {7920.0, 205.0, 13.0},
  {17920.0, 188.3, 14.0},
  {27920.0, 175.0, 13.0},
  {37920.0, 162.4, 15.0},
  {47920.0, 152.2, 19.0},
  {57920.0, 144.2, 18.0},
  {67920.0, 139.5, 14.0},
  {77920.0, 139.0, 10.0},
  {100000.0, 139.0, 0.0}};

/// The layers answer below this altitude above the areoid, m.
inline constexpr double joint_above_areoid {100000.0};

/// Altitude, temperature, K, molar mass, kg/mol, density, kg/m^3: a diffusive
/// model fitted to MAVEN, day side, mean Sun (estimate). Section 4.2.
inline constexpr UpperAtmosphereNode<double> upper_nodes[] {
  {105e3, 139.0, 43.43e-3, 6.3720e-8},
  {110e3, 139.0, 43.38e-3, 3.3024e-8},
  {115e3, 149.4, 43.33e-3, 1.6349e-8},
  {120e3, 158.8, 43.28e-3, 8.5424e-9},
  {125e3, 167.3, 43.23e-3, 4.6612e-9},
  {130e3, 175.0, 43.17e-3, 2.6353e-9},
  {135e3, 181.9, 43.10e-3, 1.5337e-9},
  {140e3, 188.2, 42.91e-3, 9.1351e-10},
  {145e3, 193.9, 42.70e-3, 5.5619e-10},
  {150e3, 199.1, 42.44e-3, 3.4517e-10},
  {155e3, 203.7, 42.14e-3, 2.1785e-10},
  {160e3, 208.0, 41.79e-3, 1.3958e-10},
  {165e3, 211.8, 41.38e-3, 9.0664e-11},
  {170e3, 215.3, 40.91e-3, 5.9630e-11},
  {175e3, 218.4, 40.36e-3, 3.9678e-11},
  {180e3, 221.3, 39.74e-3, 2.6693e-11},
  {185e3, 223.9, 39.03e-3, 1.8147e-11},
  {190e3, 226.2, 38.24e-3, 1.2462e-11},
  {195e3, 228.4, 37.35e-3, 8.6446e-12},
  {200e3, 230.3, 36.37e-3, 6.0560e-12},
  {210e3, 233.6, 34.18e-3, 3.0625e-12},
  {220e3, 236.4, 31.73e-3, 1.6135e-12},
  {230e3, 238.7, 29.16e-3, 8.8723e-13},
  {240e3, 240.6, 26.62e-3, 5.0990e-13},
  {250e3, 242.2, 24.24e-3, 3.0641e-13},
  {260e3, 243.5, 22.12e-3, 1.9232e-13},
  {270e3, 244.5, 20.28e-3, 1.2573e-13},
  {280e3, 245.4, 18.71e-3, 8.5269e-14},
  {290e3, 246.2, 17.38e-3, 5.9715e-14},
  {300e3, 246.8, 16.22e-3, 4.2978e-14},
  {310e3, 247.3, 15.21e-3, 3.1652e-14},
  {320e3, 247.8, 14.30e-3, 2.3766e-14},
  {330e3, 248.1, 13.46e-3, 1.8140e-14},
  {340e3, 248.4, 12.67e-3, 1.4043e-14},
  {350e3, 248.7, 11.93e-3, 1.1007e-14},
  {360e3, 248.9, 11.23e-3, 8.7257e-15},
  {370e3, 249.1, 10.55e-3, 6.9896e-15},
  {380e3, 249.2, 9.91e-3, 5.6545e-15},
  {390e3, 249.3, 9.31e-3, 4.6182e-15},
  {400e3, 249.4, 8.74e-3, 3.8073e-15}};

/// One standard deviation of ln(density): the short part A, the whole D of the
/// reference and the whole E of a column with the right season (estimates).
/// Section 8.2.
struct DeviationRow
{
  double altitude;
  double short_part;
  double reference;
  double season;
};

inline constexpr DeviationRow density_deviations[] {
  {0.0e3, 0.020, 0.12, 0.07},
  {5.0e3, 0.020, 0.12, 0.07},
  {10.0e3, 0.023, 0.12, 0.07},
  {15.0e3, 0.026, 0.12, 0.07},
  {20.0e3, 0.031, 0.12, 0.06},
  {25.0e3, 0.035, 0.12, 0.07},
  {30.0e3, 0.041, 0.14, 0.09},
  {35.0e3, 0.047, 0.18, 0.14},
  {40.0e3, 0.054, 0.22, 0.17},
  {45.0e3, 0.062, 0.25, 0.21},
  {50.0e3, 0.072, 0.26, 0.22},
  {55.0e3, 0.083, 0.27, 0.24},
  {60.0e3, 0.096, 0.31, 0.28},
  {65.0e3, 0.111, 0.39, 0.36},
  {70.0e3, 0.127, 0.40, 0.36},
  {75.0e3, 0.147, 0.41, 0.36},
  {80.0e3, 0.170, 0.49, 0.43},
  {85.0e3, 0.195, 0.64, 0.58},
  {90.0e3, 0.226, 0.65, 0.58},
  {95.0e3, 0.260, 0.66, 0.58},
  {100.0e3, 0.300, 0.68, 0.61},
  {105.0e3, 0.325, 0.77, 0.70},
  {110.0e3, 0.350, 0.84, 0.76},
  {115.0e3, 0.375, 0.86, 0.79},
  {120.0e3, 0.400, 0.88, 0.82},
  {125.0e3, 0.425, 0.90, 0.85},
  {130.0e3, 0.451, 0.91, 0.86},
  {150.0e3, 0.450, 0.95, 0.92},
  {180.0e3, 0.450, 1.00, 1.00},
  {200.0e3, 0.450, 1.06, 1.06},
  {250.0e3, 0.450, 1.20, 1.20}};

/// Greatest and least density over Kennedy Space Center, percent from the
/// Patrick Reference Atmosphere of 1963, three standard deviations. The sign is
/// that of the anomaly that goes with dense air at the ground. Altitude above
/// the sea. NASA/TM-2008-215633, Table 3-14 and pp. 3-17, 3-20; section 8.3.
/// The 4.5 it prints at 20 km is a misprint for 7.5.
struct KennedyDensityRow
{
  double altitude;
  double greatest;
  double least;
  double sign;
};

inline constexpr KennedyDensityRow kennedy_densities[] {
  {0.0e3, 12.0, -3.6, 1.0},
  {2.0e3, 6.1, -3.0, 1.0},
  {4.0e3, 3.7, -2.1, 1.0},
  {6.0e3, 3.2, -2.2, 1.0},
  {8.0e3, 3.1, -4.0, -1.0},
  {10.0e3, 3.0, -6.8, -1.0},
  {15.0e3, 7.0, -9.7, -1.0},
  {20.0e3, 7.5, -6.1, -1.0},
  {25.0e3, 5.9, -6.1, -1.0},
  {30.0e3, 7.8, -7.3, -1.0},
  {35.0e3, 10.3, -10.6, -1.0},
  {40.0e3, 12.5, -14.8, -1.0},
  {50.0e3, 16.3, -21.3, -1.0},
  {60.0e3, 19.4, -25.4, -1.0},
  {70.0e3, 23.6, -25.1, -1.0},
  {80.0e3, 19.0, -18.9, -1.0},
  {90.0e3, 10.9, -11.8, 1.0}};

/// The winds InSight was designed for: lower bound, mean and upper bound toward
/// the east, then toward the north, m/s; three standard deviations. Section 6.
struct DesignWindRow
{
  double altitude;
  double east[3];
  double north[3];
};

inline constexpr DesignWindRow design_winds[] {
  {-2.0e3, {-21.1, 0.0, 21.6}, {-28.7, -2.2, 20.9}},
  {0.0e3, {-24.5, -1.6, 21.4}, {-27.5, -3.2, 21.0}},
  {2.0e3, {-37.7, -6.4, 22.0}, {-20.9, -2.6, 14.9}},
  {4.0e3, {-45.0, -10.9, 23.6}, {-22.0, -2.9, 16.7}},
  {6.0e3, {-49.3, -11.4, 26.1}, {-26.4, 0.4, 25.3}},
  {8.0e3, {-51.8, -12.7, 25.0}, {-23.8, 6.7, 38.0}},
  {10.0e3, {-53.0, -14.3, 23.2}, {-15.0, 10.9, 35.5}},
  {12.0e3, {-54.8, -17.3, 20.0}, {-5.7, 11.0, 29.3}},
  {14.0e3, {-58.0, -17.5, 27.3}, {-12.0, 7.1, 25.5}},
  {16.0e3, {-60.0, -16.1, 29.8}, {-20.7, 2.3, 27.9}},
  {18.0e3, {-60.2, -13.6, 30.0}, {-24.5, -3.4, 19.4}},
  {20.0e3, {-57.5, -10.7, 31.1}, {-26.0, -6.4, 13.8}},
  {22.0e3, {-48.9, -10.7, 27.7}, {-28.0, -5.8, 15.2}},
  {24.0e3, {-51.4, -13.6, 30.0}, {-23.3, -3.2, 15.5}},
  {26.0e3, {-63.6, -16.4, 31.1}, {-17.9, -1.3, 15.5}},
  {28.0e3, {-78.0, -20.5, 34.5}, {-17.0, -0.6, 16.2}},
  {30.0e3, {-92.0, -26.8, 33.0}, {-17.5, 0.6, 18.9}},
  {32.0e3, {-106.4, -37.7, 30.5}, {-18.4, 3.1, 24.4}},
  {34.0e3, {-120.7, -48.9, 23.0}, {-18.4, 5.5, 29.7}},
  {36.0e3, {-141.0, -61.4, 15.7}, {-17.7, 8.7, 33.1}},
  {38.0e3, {-157.0, -70.5, 21.1}, {-13.7, 12.0, 38.3}},
  {40.0e3, {-172.0, -75.5, 24.3}, {-16.1, 14.2, 44.1}},
  {42.0e3, {-192.5, -79.5, 37.5}, {-19.1, 14.8, 49.7}},
  {44.0e3, {-203.6, -81.6, 40.5}, {-24.6, 14.5, 54.7}},
  {46.0e3, {-195.0, -80.2, 32.0}, {-28.1, 13.9, 55.5}},
  {48.0e3, {-186.6, -78.4, 30.2}, {-28.1, 13.4, 54.8}}};

//------------------------------------------------------------------------------
// The gas and the reference column, sections 3 and 4.
//------------------------------------------------------------------------------

/// Mostly carbon dioxide, with the vibrations of that molecule.
template <std::floating_point Field = double>
PerfectGas<Field> mars_air()
{
  // from_composition wants fractions that add up to 1.
  double total {0.0};
  for (const MixtureComponent<double>& component : composition)
  {
    total += component.mole_fraction;
  }
  constexpr std::size_t component_count {std::size(composition)};
  MixtureComponent<Field> components[component_count] {};
  for (std::size_t i {0}; i < component_count; ++i)
  {
    components[i] = MixtureComponent<Field> {
      static_cast<Field>(composition[i].mole_fraction / total),
      static_cast<Field>(composition[i].molar_mass),
      static_cast<Field>(composition[i].heat_capacity_ratio)};
  }
  const double carbon_dioxide {composition[0].mole_fraction / total};
  constexpr std::size_t mode_count {std::size(carbon_dioxide_vibrations)};
  VibrationalMode<Field> modes[mode_count] {};
  for (std::size_t i {0}; i < mode_count; ++i)
  {
    const Vibration& vibration {carbon_dioxide_vibrations[i]};
    modes[i] = VibrationalMode<Field> {
      static_cast<Field>(second_radiation_constant * vibration.wavenumber),
      static_cast<Field>(carbon_dioxide * vibration.degeneracy)};
  }
  return PerfectGas<Field>::from_composition(
    static_cast<Field>(molar_gas_constant),
    static_cast<Field>(avogadro_constant),
    components,
    SutherlandViscosity<Field>::create(
      static_cast<Field>(sutherland_coefficient),
      static_cast<Field>(sutherland_temperature)),
    static_cast<Field>(collision_diameter)).with_vibrational_modes(modes);
}

namespace Details
{

/// The geopotential altitude of an altitude above the areoid, both in m.
template <std::floating_point Field>
Field geopotential_of_areoid_altitude(const double above_areoid)
{
  return geopotential_altitude(
    static_cast<Field>(mars_effective_radius),
    altitude_above_level_ellipsoid(static_cast<Field>(above_areoid)));
}

/// The layers up to the joint, for dust and for a pressure at the lowest point,
/// Pa.
template <std::floating_point Field>
HydrostaticLayers<Field> lower_layers(
  const Field dust,
  const Field base_pressure)
{
  constexpr std::size_t count {std::size(temperature_nodes)};
  TemperaturePoint<Field> points[count] {};
  for (std::size_t i {0}; i < count; ++i)
  {
    const TemperatureNode& node {temperature_nodes[i]};
    points[i] = TemperaturePoint<Field> {
      geopotential_of_areoid_altitude<Field>(node.altitude),
      static_cast<Field>(node.temperature) +
        dust * static_cast<Field>(node.warming)};
  }
  return HydrostaticLayers<Field>::through_temperatures(
    mars_air<Field>(),
    static_cast<Field>(mars_standard_gravity),
    static_cast<Field>(mars_effective_radius),
    points,
    base_pressure);
}

/// The layers and the table above them, its densities times a factor.
template <std::floating_point Field>
PlanetaryAtmosphere<Field> joined(
  const HydrostaticLayers<Field>& layers,
  const Field density_factor)
{
  constexpr std::size_t count {std::size(upper_nodes)};
  UpperAtmosphereNode<Field> nodes[count] {};
  for (std::size_t i {0}; i < count; ++i)
  {
    const UpperAtmosphereNode<double>& node {upper_nodes[i]};
    nodes[i] = UpperAtmosphereNode<Field> {
      altitude_above_level_ellipsoid(static_cast<Field>(node.altitude)),
      static_cast<Field>(node.temperature),
      static_cast<Field>(node.molar_mass),
      density_factor * static_cast<Field>(node.density)};
  }
  return PlanetaryAtmosphere<Field>::create(
    layers,
    {},
    altitude_above_level_ellipsoid(static_cast<Field>(joint_above_areoid)),
    nodes);
}

} // namespace Details

/// The mean of the northern hemisphere in its summer to 100 km, and the day
/// side under a mean Sun from there to 400 km. mars_density_uncertainty says
/// how far a given place and time is from it.
template <std::floating_point Field = double>
PlanetaryAtmosphere<Field> reference_atmosphere()
{
  return Details::joined(
    Details::lower_layers(
      static_cast<Field>(0), static_cast<Field>(reference_base_pressure)),
    static_cast<Field>(1));
}

//------------------------------------------------------------------------------
// Season and dust, section 5.
//------------------------------------------------------------------------------

/// A place where a barometer recorded a whole year.
enum class PressureStation : std::int32_t
{
  Viking1,  // 22.3 N, 1977 to 1980, two years without a great dust storm
  Viking2,  // 47.7 N, 1977 to 1978
  InSight   // 4.5 N, from 2018
};

inline constexpr PressureStation pressure_stations[] {
  PressureStation::Viking1,
  PressureStation::Viking2,
  PressureStation::InSight};

/// P = mean + sum_k [ a_k cos(k Ls) + b_k sin(k Ls) ], k = 1 to 6, Pa.
struct AnnualPressureCycle
{
  double altitude;         // above the areoid, m
  double mean;             // Pa
  double harmonics[6][2];  // a_k, b_k, Pa
};

/// Tillman and others 1993, Tables 1 and 2, rewritten in solar longitude
/// (estimate, within 0.2 percent of theirs). The first is the mean of 2 years.
inline constexpr AnnualPressureCycle viking_1_cycle {
  -3624.0,
  796.91,
  {{44.835, -53.77}, {-39.28, 39.595}, {-0.01205, 3.0175}, {2.107, -3.6795},
    {0.8837, -0.7837}, {0.0, 0.0}}};
inline constexpr AnnualPressureCycle viking_2_cycle {
  -4481.0,
  870.04,
  {{53.10, -65.82}, {-42.13, 42.61}, {1.044, 1.941}, {-0.6747, -4.710},
    {0.4269, 0.006949}, {0.0, 0.0}}};
/// Mars Climate Database v6.1, Detailed Design Document, Fig. 12, p. 30.
inline constexpr AnnualPressureCycle insight_cycle {
  -2613.0,
  721.50,
  {{36.99, -33.99}, {-34.57, 36.77}, {-0.6312, -0.6382}, {-0.3281, -3.655},
    {0.1213, 0.6656}, {0.6940, 0.8195}}};

inline const AnnualPressureCycle& annual_pressure_cycle(
  const PressureStation station)
{
  switch (station)
  {
    case PressureStation::Viking1:
      return viking_1_cycle;
    case PressureStation::Viking2:
      return viking_2_cycle;
    case PressureStation::InSight:
      return insight_cycle;
  }
  throw std::invalid_argument("not a pressure station");
}

/// m.
template <std::floating_point Field = double>
Field altitude_above_areoid(const PressureStation station)
{
  return static_cast<Field>(annual_pressure_cycle(station).altitude);
}

/// The mean pressure of a sol at a solar longitude in rad, Pa.
template <std::floating_point Field>
Field pressure(const PressureStation station, const Field solar_longitude)
{
  const AnnualPressureCycle& cycle {annual_pressure_cycle(station)};
  Field sum {static_cast<Field>(cycle.mean)};
  for (int k {1}; k <= 6; ++k)
  {
    const Field angle {static_cast<Field>(k) * solar_longitude};
    const Field a {static_cast<Field>(cycle.harmonics[k - 1][0])};
    const Field b {static_cast<Field>(cycle.harmonics[k - 1][1])};
    sum = sum + a * std::cos(angle) + b * std::sin(angle);
  }
  return sum;
}

/// The time of year on Mars and how dusty the air is.
template <std::floating_point Field = double>
struct MarsSeason
{
  Field solar_longitude_;  // rad
  Field dust_;

  /// \param solar_longitude rad, in [0, 2 pi], 0 at the northern spring
  ///   equinox.
  /// \param dust 0 for clear air; 1 for the regional storm of November 1997,
  ///   which was measured; 2 extrapolates it to the 200 K that NASA expects of
  ///   a global storm.
  /// \throws std::invalid_argument outside these ranges.
  static MarsSeason create(const Field solar_longitude, const Field dust)
  {
    const Field zero {static_cast<Field>(0)};
    const Field turn {static_cast<Field>(2) * std::numbers::pi_v<Field>};
    if (!(solar_longitude >= zero && solar_longitude <= turn))
    {
      throw std::invalid_argument("solar longitude not in [0, 2 pi] rad");
    }
    if (!(dust >= zero && dust <= static_cast<Field>(maximum_dust)))
    {
      throw std::invalid_argument("dust not in [0, 2]");
    }
    return MarsSeason {solar_longitude, dust};
  }

  COSMOS_HOST_DEVICE Field solar_longitude() const
  {
    return solar_longitude_;
  }

  COSMOS_HOST_DEVICE Field dust() const
  {
    return dust_;
  }

  /// The temperature of the reference warmed by the dust, at the base pressure
  /// that the three barometers ask for in the mean. Balance is linear in p, so
  /// that pressure is read off a column whose base has 1 Pa. Host only.
  PlanetaryAtmosphere<Field> atmosphere() const
  {
    const Field one {static_cast<Field>(1)};
    const HydrostaticLayers<Field> unit_column {
      Details::lower_layers(dust_, one)};
    Field base_pressure {static_cast<Field>(0)};
    for (const PressureStation station : pressure_stations)
    {
      const Field altitude {Details::geopotential_of_areoid_altitude<Field>(
        annual_pressure_cycle(station).altitude)};
      base_pressure = base_pressure + pressure(station, solar_longitude_) /
        unit_column.state(altitude).pressure;
    }
    base_pressure =
      base_pressure / static_cast<Field>(std::size(pressure_stations));
    const HydrostaticLayers<Field> layers {
      Details::lower_layers(dust_, base_pressure)};
    // Dust adds nothing to the temperature of the joint, so pressure and
    // density change there by one factor, and the table above follows it.
    const HydrostaticLayers<Field> reference {Details::lower_layers(
      static_cast<Field>(0), static_cast<Field>(reference_base_pressure))};
    const Field joint {
      Details::geopotential_of_areoid_altitude<Field>(joint_above_areoid)};
    return Details::joined(
      layers, layers.state(joint).pressure / reference.state(joint).pressure);
  }
};

//------------------------------------------------------------------------------
// The design wind, section 6.
//------------------------------------------------------------------------------

/// The wind InSight was designed for: 4.5 N, solar longitude 296 degrees, early
/// afternoon, from 2 km below to 48 km above the areoid and constant beyond.
///
/// \param east_deviations standard deviations from the mean of the velocity
///   toward the east, one number for all altitudes (an assumption): 0 is the
///   mean, 3 and -3 are the design bounds.
/// \param north_deviations the same toward the north.
/// \throws std::invalid_argument for a number that is not finite.
template <std::floating_point Field = double>
WindProfile<Field> insight_design_wind(
  const Field east_deviations,
  const Field north_deviations)
{
  const auto component = [](const double (&bounds)[3], const Field deviations)
  {
    const double sigma {(deviations >= static_cast<Field>(0) ?
      bounds[2] - bounds[1] : bounds[1] - bounds[0]) / 3.0};
    return static_cast<Field>(bounds[1]) +
      deviations * static_cast<Field>(sigma);
  };
  constexpr std::size_t count {std::size(design_winds)};
  Field altitudes[count] {};
  Field east[count] {};
  Field north[count] {};
  for (std::size_t i {0}; i < count; ++i)
  {
    const DesignWindRow& row {design_winds[i]};
    altitudes[i] =
      altitude_above_level_ellipsoid(static_cast<Field>(row.altitude));
    east[i] = component(row.east, east_deviations);
    north[i] = component(row.north, north_deviations);
  }
  return WindProfile<Field>::from_velocities(altitudes, east, north);
}

//------------------------------------------------------------------------------
// Dispersions of density, section 8.
//------------------------------------------------------------------------------

/// How far ln(density) scatters about an atmosphere: a long part, in which a
/// whole profile moves together, and a short part that comes and goes over
/// 8 km. Linear between the altitudes of a table and constant beyond them. Not
/// a property of Mars; one for all the flights of a campaign.
template <std::floating_point Field = double>
struct DensityUncertainty
{
  using Table = Numerical::Interpolation::
    FixedTable<Field, maximum_dispersion_altitudes>;

  Table long_;
  Table short_;

  /// \param altitudes increasing, m, 1 to 32 of them.
  /// \param long_deviations of ln(density). They have a sign: where it changes,
  ///   air too dense below goes with air too thin above.
  /// \param short_deviations of ln(density), not negative.
  /// \throws std::invalid_argument for anything else, and for a deviation
  ///   beyond 3, which is a percentage.
  static DensityUncertainty create(
    const std::span<const Field> altitudes,
    const std::span<const Field> long_deviations,
    const std::span<const Field> short_deviations)
  {
    const Field bound {static_cast<Field>(maximum_density_deviation)};
    for (const Field deviation : long_deviations)
    {
      if (!(std::abs(deviation) <= bound))
      {
        throw std::invalid_argument("long deviation of ln(density) beyond 3");
      }
    }
    for (const Field deviation : short_deviations)
    {
      if (!(deviation >= static_cast<Field>(0) && deviation <= bound))
      {
        throw std::invalid_argument("short deviation not in [0, 3]");
      }
    }
    // The tables refuse a wrong number of altitudes and a wrong order.
    const std::vector<Field> knots {altitudes.begin(), altitudes.end()};
    return DensityUncertainty {
      Table::from_knots(
        knots,
        std::vector<Field> {long_deviations.begin(), long_deviations.end()}),
      Table::from_knots(
        knots,
        std::vector<Field> {short_deviations.begin(), short_deviations.end()})};
  }

  /// With its sign. \param altitude m.
  COSMOS_HOST_DEVICE Field long_deviation(const Field altitude) const
  {
    return long_.value(altitude);
  }

  /// \param altitude m.
  COSMOS_HOST_DEVICE Field short_deviation(const Field altitude) const
  {
    return short_.value(altitude);
  }
};

/// The atmosphere that a Martian density scatters about: reference_atmosphere
/// whatever the season of the flight, or MarsSeason::atmosphere at its season.
enum class MarsDensityBase : std::int32_t
{
  Reference,
  Season
};

/// Section 8.2. The short part is published. The whole is an estimate from the
/// entries of eight landers, none in polar winter or in a global storm.
template <std::floating_point Field = double>
DensityUncertainty<Field> mars_density_uncertainty(const MarsDensityBase base)
{
  constexpr std::size_t count {std::size(density_deviations)};
  static_assert(count <= maximum_dispersion_altitudes);
  Field altitudes[count] {};
  Field long_deviations[count] {};
  Field short_deviations[count] {};
  for (std::size_t i {0}; i < count; ++i)
  {
    const DeviationRow& row {density_deviations[i]};
    const double total {
      base == MarsDensityBase::Reference ? row.reference : row.season};
    altitudes[i] =
      altitude_above_level_ellipsoid(static_cast<Field>(row.altitude));
    // Independent parts add their variances.
    long_deviations[i] = static_cast<Field>(
      std::sqrt(total * total - row.short_part * row.short_part));
    short_deviations[i] = static_cast<Field>(row.short_part);
  }
  return DensityUncertainty<Field>::create(
    altitudes, long_deviations, short_deviations);
}

/// The scatter over Kennedy Space Center, 0 to 90 km, for an atmosphere of the
/// Earth. A positive draw is a cold day: dense air near the ground, thin air
/// from 8 to 86 km. No short part, because the source gives no correlation.
/// Section 8.3.
template <std::floating_point Field = double>
DensityUncertainty<Field> kennedy_density_uncertainty()
{
  constexpr std::size_t count {std::size(kennedy_densities)};
  static_assert(count <= maximum_dispersion_altitudes);
  Field altitudes[count] {};
  Field long_deviations[count] {};
  Field short_deviations[count] {};
  for (std::size_t i {0}; i < count; ++i)
  {
    const KennedyDensityRow& row {kennedy_densities[i]};
    // From three deviations below to three above.
    const double deviation {
      (std::log(1.0 + row.greatest / 100.0) -
        std::log(1.0 + row.least / 100.0)) / 6.0};
    altitudes[i] = static_cast<Field>(row.altitude);
    long_deviations[i] = static_cast<Field>(row.sign * deviation);
  }
  return DensityUncertainty<Field>::create(
    altitudes, long_deviations, short_deviations);
}

/// The density error of one flight in standard deviations, over altitude: a
/// function of its random stream and of nothing else. Section 8.1.
template <std::floating_point Field = double>
struct DensityDispersion
{
  Field long_;
  Field short_[dispersion_intervals + 1];

  /// A flight without error.
  COSMOS_HOST_DEVICE static DensityDispersion none()
  {
    return DensityDispersion {};
  }

  /// A Gaussian Markov process on the knots: u_0 = n_0 and
  /// u_{k+1} = a u_k + sqrt(1 - a^2) n_{k+1}. It takes steps 0 to 16 of block
  /// 0, so the stream needs a channel of its own.
  COSMOS_HOST_DEVICE static DensityDispersion sample(
    const Numerical::Random::RandomStream& stream)
  {
    const Field a {knot_correlation()};
    const Field innovation {std::sqrt(static_cast<Field>(1) - a * a)};
    DensityDispersion dispersion {};
    Numerical::Random::RandomNumbers<Field, 4> normals {
      stream.template standard_normals<Field>(0, 0)};
    dispersion.long_ = normals[0];
    dispersion.short_[0] = normals[1];
    for (int knot {1}; knot <= dispersion_intervals; ++knot)
    {
      // Number 0 of the stream is the long part.
      const int number {knot + 1};
      if (number % 4 == 0)
      {
        normals = stream.template standard_normals<Field>(
          static_cast<std::uint32_t>(number / 4), 0);
      }
      dispersion.short_[knot] =
        a * dispersion.short_[knot - 1] + innovation * normals[number % 4];
    }
    return dispersion;
  }

  /// n, one standard normal number for the whole profile.
  COSMOS_HOST_DEVICE Field long_part() const
  {
    return long_;
  }

  /// u(z), of unit variance at every altitude, m. Constant beyond the knots.
  COSMOS_HOST_DEVICE Field short_part(const Field altitude) const
  {
    const Field one {static_cast<Field>(1)};
    const Field position {
      (altitude - static_cast<Field>(dispersion_bottom)) /
        static_cast<Field>(dispersion_spacing)};
    if (std::isnan(position))
    {
      return position;
    }
    if (position <= static_cast<Field>(0))
    {
      return short_[0];
    }
    if (position >= static_cast<Field>(dispersion_intervals))
    {
      return short_[dispersion_intervals];
    }
    const Field lower {std::floor(position)};
    const Field fraction {position - lower};
    const int knot {static_cast<int>(lower)};
    // Between two knots a plain mean has less than unit variance.
    const Field mean {
      (one - fraction) * short_[knot] + fraction * short_[knot + 1]};
    const Field variance {
      one - static_cast<Field>(2) * fraction * (one - fraction) *
        (one - knot_correlation())};
    return mean / std::sqrt(variance);
  }

  /// ln of the density of this flight over the undispersed one.
  /// \param altitude m. One that is not a number gives a result that is not.
  COSMOS_HOST_DEVICE Field logarithm(
    const DensityUncertainty<Field>& uncertainty,
    const Field altitude) const
  {
    return uncertainty.long_deviation(altitude) * long_ +
      uncertainty.short_deviation(altitude) * short_part(altitude);
  }

  /// The factor on density, on pressure and on dynamic pressure.
  /// \param altitude m.
  COSMOS_HOST_DEVICE Field density_factor(
    const DensityUncertainty<Field>& uncertainty,
    const Field altitude) const
  {
    return std::exp(logarithm(uncertainty, altitude));
  }

  /// exp(-h / Lz), between neighbouring knots.
  COSMOS_HOST_DEVICE static Field knot_correlation()
  {
    return std::exp(
      static_cast<Field>(-dispersion_spacing / short_correlation_length));
  }
};

/// The air with density and pressure times a positive factor and the mean free
/// path divided by it. Temperature, speed of sound and viscosity stay.
template <std::floating_point Field>
COSMOS_HOST_DEVICE AtmosphereState<Field> dispersed_state(
  const AtmosphereState<Field>& state,
  const Field density_factor)
{
  AtmosphereState<Field> dispersed {state};
  dispersed.pressure = state.pressure * density_factor;
  dispersed.density = state.density * density_factor;
  dispersed.mean_free_path = state.mean_free_path / density_factor;
  return dispersed;
}

} // namespace Mars
} // namespace Atmosphere

#endif // ATMOSPHERE_MARS_H
