//------------------------------------------------------------------------------
// The atmosphere of Mars. The mathematics and the sources are in
// documents/derivations/MarsAtmosphere.md. The Rust module has its own tests;
// these reach the same truths by other routes: the weight of the air instead of
// its closed form, the diffusive model instead of its table, Kepler's equation
// instead of the rewritten harmonics, and data that neither module holds.
//------------------------------------------------------------------------------
#include "Atmosphere/Mars.h"

#include "Atmosphere/Earth.h"
#include "Atmosphere/FlightCondition.h"
#include "Atmosphere/Planet.h"
#include "Atmosphere/PlanetaryAtmosphere.h"
#include "Numerical/Random/Philox.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

using Algebra::FixedSize::Vector3;
using Atmosphere::AtmosphereState;
using Atmosphere::avogadro_constant;
using Atmosphere::FlightCondition;
using Atmosphere::geodetic_position;
using Atmosphere::GeodeticPosition;
using Atmosphere::geopotential_altitude;
using Atmosphere::gravitational_acceleration;
using Atmosphere::gravitational_potential;
using Atmosphere::HorizontalWind;
using Atmosphere::mars_effective_radius;
using Atmosphere::mars_standard_gravity;
using Atmosphere::molar_gas_constant;
using Atmosphere::PerfectGas;
using Atmosphere::Planet;
using Atmosphere::PlanetaryAtmosphere;
using Atmosphere::position_from_geodetic;
using Atmosphere::WindProfile;
using Atmosphere::Mars::altitude_above_areoid;
using Atmosphere::Mars::altitude_above_level_ellipsoid;
using Atmosphere::Mars::DensityDispersion;
using Atmosphere::Mars::DensityUncertainty;
using Atmosphere::Mars::dispersed_state;
using Atmosphere::Mars::dispersion_bottom;
using Atmosphere::Mars::dispersion_intervals;
using Atmosphere::Mars::dispersion_spacing;
using Atmosphere::Mars::insight_design_wind;
using Atmosphere::Mars::kennedy_density_uncertainty;
using Atmosphere::Mars::mars_air;
using Atmosphere::Mars::mars_density_uncertainty;
using Atmosphere::Mars::MarsDensityBase;
using Atmosphere::Mars::MarsSeason;
using Atmosphere::Mars::pressure;
using Atmosphere::Mars::pressure_stations;
using Atmosphere::Mars::PressureStation;
using Atmosphere::Mars::reference_atmosphere;
using Atmosphere::Mars::reference_base_pressure;
using Atmosphere::Mars::short_correlation_length;
using Atmosphere::Mars::upper_nodes;
using Numerical::Random::RandomNumbers;
using Numerical::Random::RandomStream;

// A kernel takes these by value or by pointer.
static_assert(std::is_trivially_copyable_v<MarsSeason<double>>);
static_assert(std::is_trivially_copyable_v<MarsSeason<float>>);
static_assert(std::is_trivially_copyable_v<DensityUncertainty<double>>);
static_assert(std::is_trivially_copyable_v<DensityUncertainty<float>>);
static_assert(std::is_trivially_copyable_v<DensityDispersion<double>>);
static_assert(std::is_trivially_copyable_v<DensityDispersion<float>>);
static_assert(std::is_aggregate_v<MarsSeason<double>>);
static_assert(std::is_aggregate_v<DensityUncertainty<double>>);
static_assert(std::is_aggregate_v<DensityDispersion<double>>);
// One of these belongs to every flight of a batch.
static_assert(sizeof(DensityDispersion<double>) == 66 * sizeof(double));
static_assert(sizeof(DensityUncertainty<double>) <= 1088);

namespace
{

constexpr double degree {std::numbers::pi / 180.0};

/// The state at an altitude above the areoid, m.
AtmosphereState<double> above_areoid(
  const PlanetaryAtmosphere<double>& atmosphere,
  const double altitude)
{
  return atmosphere.state_at_altitude(altitude_above_level_ellipsoid(altitude));
}

PlanetaryAtmosphere<double> season(const double degrees, const double dust)
{
  return MarsSeason<double>::create(degrees * degree, dust).atmosphere();
}

/// Attraction with J2 and the turning of the planet, down along the vertical at
/// 45 degrees of the level ellipsoid, m/s^2.
double weight_per_mass(const double altitude)
{
  const Planet<double> planet {Planet<double>::mars().with_level_flattening()};
  const double latitude {45.0 * degree};
  const Vector3<double> position {position_from_geodetic(
    planet, GeodeticPosition<double> {latitude, 0.0, altitude})};
  const Vector3<double> attraction {
    gravitational_acceleration(planet, position)};
  const double outward {
    planet.rotation_rate * planet.rotation_rate * position[0]};
  return -((attraction[0] + outward) * std::cos(latitude) +
    attraction[2] * std::sin(latitude));
}

/// Simpson's rule with an even number of intervals.
template <typename Function>
double integral(
  const Function& f,
  const double from,
  const double to,
  const int intervals)
{
  const double step {(to - from) / intervals};
  double sum {f(from) + f(to)};
  for (int i {1}; i < intervals; ++i)
  {
    sum += (i % 2 == 1 ? 4.0 : 2.0) * f(from + i * step);
  }
  return sum * step / 3.0;
}

/// Pa: the weight of all the air above an altitude above the areoid, from the
/// density alone, interval by interval between the kinks of the column.
double weight_of_the_air_above(
  const PlanetaryAtmosphere<double>& atmosphere,
  const double altitude)
{
  std::vector<double> kinks {altitude};
  for (const auto& node : Atmosphere::Mars::temperature_nodes)
  {
    if (node.altitude > altitude)
    {
      kinks.push_back(node.altitude);
    }
  }
  for (const auto& node : upper_nodes)
  {
    kinks.push_back(node.altitude);
  }
  // The tail beyond the table falls by e every 52 km.
  kinks.push_back(1.0e6);
  double weight {0.0};
  for (std::size_t i {0}; i + 1 < kinks.size(); ++i)
  {
    weight += integral(
      [&atmosphere](const double z)
      {
        return weight_per_mass(altitude_above_level_ellipsoid(z)) *
          above_areoid(atmosphere, z).density;
      },
      kinks[i],
      // The upper end belongs to this interval, not to the next.
      kinks[i + 1],
      64);
  }
  return weight;
}

} // namespace

//------------------------------------------------------------------------------
// The gas.
//------------------------------------------------------------------------------

// Chapman and Enskog give one hard sphere its viscosity and its mean free path:
// mu = (5 pi / 32) rho c lambda, with the mean speed c = sqrt(8 R T / (pi M)).
// The diameter is chosen at 139 K. Near the ground the sphere is too large.
TEST(MarsTests, FreePathAndViscosityBelongToOneSphereWhereTheAirIsRare)
{
  const PlanetaryAtmosphere<double> atmosphere {reference_atmosphere<double>()};
  const auto quotient = [&atmosphere](const double altitude)
  {
    const AtmosphereState<double> air {above_areoid(atmosphere, altitude)};
    const double mean_speed {std::sqrt(
      8.0 * molar_gas_constant * air.temperature /
        (std::numbers::pi * air.molar_mass))};
    const double from_viscosity {
      32.0 * air.dynamic_viscosity /
        (5.0 * std::numbers::pi * air.density * mean_speed)};
    return air.mean_free_path / from_viscosity;
  };
  EXPECT_NEAR(quotient(90.0e3), 1.0, 0.01);
  EXPECT_NEAR(quotient(-4.0e3), 0.82, 0.01);
}

// c_p - c_v = R whatever the vibrations, and the vibrations of carbon dioxide
// hold what the tables of its ideal-gas heat capacity have above the 7/2 R of a
// rigid line. NIST-JANAF table C-095, https://janaf.nist.gov/tables/C-095.html:
// c_p = 32.359 J/(mol K) at 200 K and 37.221 at 300 K. The four other gases are
// 4.9 percent and rigid here.
TEST(MarsTests, HeatCapacityIsThatOfCarbonDioxideAndFourRigidGases)
{
  const PerfectGas<double> gas {mars_air<double>()};
  const double total {0.951 + 0.0259 + 0.0194 + 0.00161 + 0.00058};
  const double molecules {(0.0259 + 0.00161 + 0.00058) / total};
  const auto expected = [&](const double carbon_dioxide)
  {
    const double heat_capacity {
      0.951 / total * carbon_dioxide +
        molar_gas_constant * (3.5 * molecules + 2.5 * 0.0194 / total)};
    return heat_capacity / (heat_capacity - molar_gas_constant);
  };
  EXPECT_NEAR(gas.heat_capacity_ratio(200.0), expected(32.359), 2.0e-4);
  EXPECT_NEAR(gas.heat_capacity_ratio(300.0), expected(37.221), 2.0e-4);
  // Molecules per mole times the mass of one.
  EXPECT_NEAR(gas.molar_mass() / avogadro_constant, 7.2212e-26, 1.0e-30);
}

//------------------------------------------------------------------------------
// The column.
//------------------------------------------------------------------------------

// Pressure is weight. The density alone, from the ground to 1000 km, gives the
// pressure at the bottom, across all layers, the joint and the table.
TEST(MarsTests, PressureOnTheGroundIsTheWeightOfAllTheAirAboveIt)
{
  for (const PlanetaryAtmosphere<double>& atmosphere : {
    reference_atmosphere<double>(), season(150.0, 0.6), season(259.0, 2.0)})
  {
    for (const double altitude : {-8000.0, -2613.0, 21900.0})
    {
      EXPECT_NEAR(
        weight_of_the_air_above(atmosphere, altitude) /
          above_areoid(atmosphere, altitude).pressure,
        1.0,
        1.0e-4) << altitude;
    }
  }
  EXPECT_NEAR(
    weight_of_the_air_above(reference_atmosphere<double>(), -8000.0),
    reference_base_pressure,
    0.1);
}

// The same in its differential form, d(ln p)/dz = -M g / (R T), by differences.
TEST(MarsTests, PressureFallsByTheLocalScaleHeight)
{
  for (const PlanetaryAtmosphere<double>& atmosphere : {
    reference_atmosphere<double>(), season(300.0, 1.3)})
  {
    for (double altitude {-7500.0}; altitude < 99.0e3; altitude += 5000.0)
    {
      const double step {5.0};
      const double slope {std::log(
        above_areoid(atmosphere, altitude + step).pressure /
          above_areoid(atmosphere, altitude - step).pressure) / (2.0 * step)};
      const AtmosphereState<double> air {above_areoid(atmosphere, altitude)};
      const double expected {
        -air.molar_mass *
          weight_per_mass(altitude_above_level_ellipsoid(altitude)) /
            (molar_gas_constant * air.temperature)};
      EXPECT_NEAR(slope / expected, 1.0, 1.0e-4) << altitude;
    }
  }
}

// The table of COSPAR prints a density scale height beside the temperature and
// the density. Nothing here was fitted to that column. NTRS 20070032693, Table
// 5.1.1, at 10, 20 ... 90 km above its own zero, 2080 m below the areoid.
TEST(MarsTests, DensityScaleHeightIsThatOfTheCosparTable)
{
  const PlanetaryAtmosphere<double> atmosphere {reference_atmosphere<double>()};
  constexpr double kilometres[] {
    11.73, 10.68, 9.77, 9.06, 8.42, 7.93, 7.53, 7.47, 7.51};
  for (int i {0}; i < 9; ++i)
  {
    const double altitude {10.0e3 * (i + 1) - 2080.0};
    const double step {100.0};
    const double scale_height {2.0 * step / std::log(
      above_areoid(atmosphere, altitude - step).density /
        above_areoid(atmosphere, altitude + step).density)};
    EXPECT_NEAR(scale_height / (1.0e3 * kilometres[i]), 1.0, 0.015) << altitude;
  }
}

// Section 4.1 again, integrated here: below 134 km a mixture whose molar mass
// goes linearly to that of the homopause, above it one balance for each gas,
// under the temperature of Bates and the gravity of section 3.2. All forty rows
// of the table come out of eight numbers and the state at the joint, to the
// digits that are printed.
TEST(MarsTests, UpperTableIsTheDiffusiveModelOfTheNote)
{
  struct Species
  {
    double mole_fraction;
    double molar_mass;
  };
  // N2, Ar, O2, CO, He, O at the homopause; CO2 is the rest.
  Species gases[] {
    {0.0259, 28.0134e-3}, {0.0194, 39.948e-3}, {0.0016, 31.9988e-3},
    {0.0120, 28.0101e-3}, {5.4e-5, 4.0026e-3}, {0.0061, 15.9994e-3},
    {1.0, 44.0095e-3}};
  double homopause_molar_mass {0.0};
  for (int i {0}; i < 7; ++i)
  {
    if (i < 6)
    {
      gases[6].mole_fraction -= gases[i].mole_fraction;
    }
    homopause_molar_mass += gases[i].mole_fraction * gases[i].molar_mass;
  }
  constexpr double joint {100.0e3};
  constexpr double turbopause {134.0e3};
  const AtmosphereState<double> start {
    above_areoid(reference_atmosphere<double>(), joint)};

  const auto geopotential = [](const double above)
  {
    return geopotential_altitude(
      mars_effective_radius, altitude_above_level_ellipsoid(above));
  };
  const auto temperature = [&](const double z)
  {
    constexpr double exosphere {250.0};
    return z <= 110.0e3 ? start.temperature :
      exosphere - (exosphere - start.temperature) *
        std::exp(-0.0210e-3 * (geopotential(z) - geopotential(110.0e3)));
  };
  const auto mixed_molar_mass = [&](const double z)
  {
    return start.molar_mass + (homopause_molar_mass - start.molar_mass) *
      (z - joint) / (turbopause - joint);
  };
  // g / (R T), without and with the molar mass.
  const auto per_molar_mass = [&](const double z)
  {
    const double radii {mars_effective_radius /
      (mars_effective_radius + altitude_above_level_ellipsoid(z))};
    return mars_standard_gravity * radii * radii /
      (molar_gas_constant * temperature(z));
  };
  const auto mixed = [&](const double z)
  {
    return mixed_molar_mass(z) * per_molar_mass(z);
  };

  double altitude {joint};
  double mixed_exponent {0.0};
  double diffusive_exponent {0.0};
  for (const auto& node : upper_nodes)
  {
    // Steps of 1 km meet the kinks at 110 and 134 km.
    for (; altitude < node.altitude - 0.5; altitude += 1.0e3)
    {
      (altitude < turbopause ? mixed_exponent : diffusive_exponent) +=
        altitude < turbopause ?
          integral(mixed, altitude, altitude + 1.0e3, 4) :
          integral(per_molar_mass, altitude, altitude + 1.0e3, 4);
    }
    const double at_homopause {start.pressure * std::exp(-mixed_exponent)};
    double total {at_homopause};
    double molar_mass {mixed_molar_mass(node.altitude)};
    if (node.altitude > turbopause)
    {
      total = 0.0;
      double mass {0.0};
      for (const Species& gas : gases)
      {
        const double partial {gas.mole_fraction * at_homopause *
          std::exp(-gas.molar_mass * diffusive_exponent)};
        total += partial;
        mass += partial * gas.molar_mass;
      }
      molar_mass = mass / total;
    }
    const double density {total * molar_mass /
      (molar_gas_constant * temperature(node.altitude))};
    EXPECT_NEAR(node.temperature, temperature(node.altitude), 0.051);
    EXPECT_NEAR(node.molar_mass, molar_mass, 5.01e-6) << node.altitude;
    EXPECT_NEAR(node.density / density, 1.0, 6.0e-5) << node.altitude;
  }
}

// The areoid lies 190 m under the level ellipsoid at the equator, 189 m at the
// poles and less in between, because a level surface is not exactly an
// ellipsoid. What reads the air at z_a - 190 m is off by 31 m at most, 0.3
// percent of density.
TEST(MarsTests, AreoidLiesBelowTheLevelEllipsoidAtEveryLatitude)
{
  const Planet<double> planet {Planet<double>::mars().with_level_flattening()};
  const auto potential = [&planet](const Vector3<double>& position)
  {
    const double axis_distance_squared {
      position[0] * position[0] + position[1] * position[1]};
    return gravitational_potential(planet, position) + 0.5 *
      planet.rotation_rate * planet.rotation_rate * axis_distance_squared;
  };
  const double areoid {potential(Vector3<double> {{3396000.0, 0.0, 0.0}})};
  for (double latitude {-90.0}; latitude <= 90.0; latitude += 15.0)
  {
    double low {-1000.0};
    double high {1000.0};
    for (int i {0}; i < 60; ++i)
    {
      const double middle {0.5 * (low + high)};
      const Vector3<double> position {position_from_geodetic(
        planet, GeodeticPosition<double> {latitude * degree, 0.4, middle})};
      (potential(position) > areoid ? low : high) = middle;
    }
    const double error {altitude_above_level_ellipsoid(0.0) - low};
    EXPECT_LT(error, 1.0) << latitude;
    EXPECT_GT(error, -32.0) << latitude;
    if (latitude == 0.0)
    {
      EXPECT_NEAR(low, -190.0, 1.0e-3);
    }
  }
}

//------------------------------------------------------------------------------
// The season.
//------------------------------------------------------------------------------

namespace
{

/// Years from perihelion at a solar longitude in degrees, in [-1/2, 1/2], by
/// Kepler's equation. Eccentricity 0.0934 and perihelion at 251 degrees are
/// those of the series of Allison and McEwen 2000 on NASA's Mars24 page,
/// https://www.giss.nasa.gov/tools/mars24/help/algorithm.html.
double years_from_perihelion(const double solar_longitude)
{
  constexpr double eccentricity {0.0934};
  double anomaly {(solar_longitude - 251.0) * degree};
  anomaly = std::atan2(std::sin(anomaly), std::cos(anomaly));
  const double eccentric {2.0 * std::atan(
    std::sqrt((1.0 - eccentricity) / (1.0 + eccentricity)) *
      std::tan(0.5 * anomaly))};
  return (eccentric - eccentricity * std::sin(eccentric)) /
    (2.0 * std::numbers::pi);
}

/// A year at a Viking lander as Tillman and others 1993 print it, Tables 1 and
/// 2: a sine series in time. Amplitudes in mbar, phases in degrees.
struct SineSeries
{
  double mean;
  double amplitudes[5];
  double phases[5];
  // Where the fundamental passes through zero, from the same table; degrees.
  double zero_longitude;

  /// Pa.
  double pressure(const double solar_longitude) const
  {
    const double years {years_from_perihelion(solar_longitude) -
      years_from_perihelion(zero_longitude)};
    double sum {mean};
    for (int k {1}; k <= 5; ++k)
    {
      // Time counts from the start of the record, where the fundamental has its
      // printed phase.
      const double start {phases[0] * k};
      sum += amplitudes[k - 1] * std::sin(
        2.0 * std::numbers::pi * k * years + (phases[k - 1] - start) * degree);
    }
    return 100.0 * sum;
  }
};

constexpr SineSeries viking_1_first_year {
  7.936,
  {0.661, 0.574, 0.113, 0.065, 0.014},
  {91.96, -129.23, -66.20, -4.04, 25.60},
  223.2};
constexpr SineSeries viking_1_second_year {
  7.942,
  {0.658, 0.557, 0.096, 0.056, 0.015},
  {91.37, -131.80, -75.58, -8.78, 24.22},
  223.9};
constexpr SineSeries viking_2_year {
  8.663,
  {0.798, 0.613, 0.114, 0.063, 0.018},
  {93.59, -131.37, -67.50, 17.19, 98.84},
  221.3};

} // namespace

// The harmonics in solar longitude were fitted to the published series in time.
// Kepler's equation leads from one to the other without a fit.
TEST(MarsTests, VikingBarometersFollowThePublishedSeriesInTime)
{
  for (double degrees {0.0}; degrees < 360.0; degrees += 5.0)
  {
    const double first {0.5 * (viking_1_first_year.pressure(degrees) +
      viking_1_second_year.pressure(degrees))};
    EXPECT_NEAR(
      pressure(PressureStation::Viking1, degrees * degree) / first,
      1.0,
      1.5e-3) << degrees;
    EXPECT_NEAR(
      pressure(PressureStation::Viking2, degrees * degree) /
        viking_2_year.pressure(degrees),
      1.0,
      1.5e-3) << degrees;
  }
}

// The base pressure of a season is the mean of what three barometers ask for.
// Weighing the air above them, dusty or not, must give that mean back.
TEST(MarsTests, ThreeBarometersCarryTheAirOfEverySeason)
{
  for (const double dust : {0.0, 1.0, 2.0})
  {
    for (const double degrees : {20.0, 150.0, 259.0})
    {
      const PlanetaryAtmosphere<double> atmosphere {season(degrees, dust)};
      double sum {0.0};
      for (const PressureStation station : pressure_stations)
      {
        sum += pressure(station, degrees * degree) / weight_of_the_air_above(
          atmosphere, altitude_above_areoid<double>(station));
      }
      EXPECT_NEAR(sum / 3.0, 1.0, 1.0e-4) << degrees << " " << dust;
    }
  }
}

// Without dust a season is the reference with every density times one factor,
// which is what with_density_multiplier makes.
TEST(MarsTests, ClearSeasonIsAMultipleOfTheReference)
{
  const PlanetaryAtmosphere<double> reference {reference_atmosphere<double>()};
  for (const double degrees : {0.0, 77.0, 150.0, 259.0})
  {
    const PlanetaryAtmosphere<double> atmosphere {season(degrees, 0.0)};
    const double factor {above_areoid(atmosphere, -8000.0).pressure /
      reference_base_pressure};
    EXPECT_GT(factor, 0.947);
    EXPECT_LT(factor, 1.238);
    const PlanetaryAtmosphere<double> multiple {
      reference.with_density_multiplier(factor)};
    for (double altitude {-9.0e3}; altitude < 450.0e3; altitude += 7.0e3)
    {
      const AtmosphereState<double> one {above_areoid(atmosphere, altitude)};
      const AtmosphereState<double> other {above_areoid(multiple, altitude)};
      EXPECT_NEAR(one.density / other.density, 1.0, 1.0e-13);
      EXPECT_NEAR(one.pressure / other.pressure, 1.0, 1.0e-13);
      EXPECT_NEAR(one.temperature / other.temperature, 1.0, 1.0e-15);
    }
  }
}

// Section 5.2: ln(p' / p) = kappa times the integral of 1/T - 1/T' over the
// geopotential altitude, from any level to any other.
TEST(MarsTests, DustLiftsTheAirByTheIntegralOfItsWarming)
{
  const PlanetaryAtmosphere<double> clear {season(200.0, 0.0)};
  const PlanetaryAtmosphere<double> dusty {season(200.0, 1.0)};
  const auto logarithm = [&](const double altitude)
  {
    return std::log(above_areoid(dusty, altitude).pressure /
      above_areoid(clear, altitude).pressure);
  };
  constexpr auto& nodes = Atmosphere::Mars::temperature_nodes;
  double sum {logarithm(nodes[0].altitude)};
  for (std::size_t i {0}; i + 1 < std::size(nodes); ++i)
  {
    sum += integral(
      [&](const double z)
      {
        const double difference {
          1.0 / above_areoid(clear, z).temperature -
            1.0 / above_areoid(dusty, z).temperature};
        return clear.gas().molar_mass() / molar_gas_constant * difference *
          weight_per_mass(altitude_above_level_ellipsoid(z));
      },
      nodes[i].altitude,
      nodes[i + 1].altitude,
      32);
    EXPECT_NEAR(logarithm(nodes[i + 1].altitude), sum, 2.0e-5);
  }
  // 2.40 times the density at the joint, and the temperature of clear air.
  EXPECT_NEAR(std::exp(sum), 2.396, 2.0e-3);
  EXPECT_EQ(above_areoid(dusty, 100.0e3).temperature, 139.0);
}

// The two Vikings, which the Rust tests leave out. Density in kg/m^3 at 0, 10,
// 20 ... 60, 80 and 100 km above the areoid, Viking 2 from 30 km: Seiff and
// Kirk 1977, from the archive of NASA's Planetary Data System, moved to the
// areoid. The deviations of the note are one standard deviation of 8 entries.
TEST(MarsTests, VikingEntriesLieWithinTheStatedScatter)
{
  constexpr double altitudes[] {0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 80.0,
    100.0};
  constexpr double first[] {1.2999e-2, 5.8074e-3, 2.3054e-3, 9.2824e-4,
    3.2948e-4, 9.5079e-5, 2.4295e-5, 1.9764e-6, 1.3407e-7};
  constexpr double second[] {0.0, 0.0, 0.0, 7.9163e-4, 2.4699e-4, 8.2217e-5,
    2.4217e-5, 1.4936e-6, 1.1695e-7};
  const PlanetaryAtmosphere<double> july {season(97.0, 0.0)};
  const PlanetaryAtmosphere<double> september {season(117.6, 0.0)};
  const DensityUncertainty<double> uncertainty {
    mars_density_uncertainty<double>(MarsDensityBase::Season)};
  double sum {0.0};
  int count {0};
  const auto compare = [&](
    const PlanetaryAtmosphere<double>& atmosphere,
    const double kilometres,
    const double density)
  {
    const double altitude {
      altitude_above_level_ellipsoid(1.0e3 * kilometres)};
    const double deviations {
      std::log(density / atmosphere.state_at_altitude(altitude).density) /
        std::hypot(uncertainty.long_deviation(altitude),
          uncertainty.short_deviation(altitude))};
    EXPECT_LT(std::abs(deviations), 1.5) << kilometres;
    sum += deviations * deviations;
    ++count;
  };
  for (std::size_t i {0}; i < std::size(altitudes); ++i)
  {
    compare(july, altitudes[i], first[i]);
    if (second[i] > 0.0)
    {
      compare(september, altitudes[i], second[i]);
    }
  }
  EXPECT_LT(std::sqrt(sum / count), 1.0);
}

TEST(MarsTests, MarsIsAThinColdEarth)
{
  const AtmosphereState<double> mars {
    above_areoid(season(97.0, 0.0), altitude_above_areoid<double>(
      PressureStation::Viking1))};
  const AtmosphereState<double> earth {
    Atmosphere::Earth::us_standard_atmosphere_1976<double>()
      .state_at_altitude(0.0)};
  EXPECT_GT(mars.density, 0.015);
  EXPECT_LT(mars.density, 0.020);
  EXPECT_NEAR(mars.speed_of_sound, 240.0, 10.0);
  EXPECT_NEAR(mars.pressure / (mars.density * 3.72), 11.0e3, 200.0);
  EXPECT_GT(earth.density / mars.density, 60.0);
  // The free path goes with T / (sigma^2 p).
  EXPECT_NEAR(
    mars.mean_free_path / earth.mean_free_path,
    214.0 / 288.15 * std::pow(3.65 / 5.33, 2) * 101325.0 / mars.pressure,
    0.1);
}

//------------------------------------------------------------------------------
// The design wind.
//------------------------------------------------------------------------------

// Three deviations are the bounds of the figure, whose fastest corner is at 44
// km, and each side of the mean is a straight line in the deviations.
TEST(MarsTests, DesignWindHasItsBoundsAtThreeDeviations)
{
  // At 44 km, m/s toward the east: -203.6, -81.6, 40.5; north: -24.6, 14.5,
  // 54.7. The fastest corner of the whole set is 211 m/s, here.
  const double altitude {altitude_above_level_ellipsoid(44.0e3)};
  const double corner {
    insight_design_wind(-3.0, 3.0).wind_at(altitude).speed};
  EXPECT_NEAR(corner, std::hypot(203.6, 54.7), 1.0e-9);
  double fastest {0.0};
  for (const double east : {-3.0, 3.0})
  {
    for (const double north : {-3.0, 3.0})
    {
      const WindProfile<double> profile {insight_design_wind(east, north)};
      for (double z {-5.0e3}; z <= 80.0e3; z += 250.0)
      {
        fastest = std::max(fastest, profile.wind_at(z).speed);
      }
    }
  }
  // The steps of the scan pass 60 m from the row at 44 km.
  EXPECT_LE(fastest, corner);
  EXPECT_NEAR(fastest, corner, 0.5);

  // In the mean the air moves west and a little north: a wind from the east.
  const HorizontalWind<double> mean {
    insight_design_wind(0.0, 0.0).wind_at(altitude)};
  EXPECT_NEAR(mean.direction / degree, 100.1, 0.1);

  // Opposite deviations are apart by both sides together.
  for (const double k : {0.5, 1.0, 2.5})
  {
    const Vector3<double> above {
      insight_design_wind(k, k).wind_at(altitude).velocity()};
    const Vector3<double> below {
      insight_design_wind(-k, -k).wind_at(altitude).velocity()};
    EXPECT_NEAR(above[0] - below[0], k * (40.5 + 203.6) / 3.0, 1.0e-9);
    EXPECT_NEAR(above[1] - below[1], k * (54.7 + 24.6) / 3.0, 1.0e-9);
    EXPECT_NEAR(above[0] + 81.6, k * (40.5 + 81.6) / 3.0, 1.0e-9);
  }
}

//------------------------------------------------------------------------------
// Dispersions.
//------------------------------------------------------------------------------

// The short part is (high - average) / average in the sample of Mars-GRAM 2010.
// Average and high density in kg/m^3: NASA/TM-2014-217499, appendix C.
TEST(MarsTests, ShortDeviationIsThatOfMarsGram)
{
  constexpr double sample[][3] {
    {0.0, 1.320e-2, 1.346e-2}, {5.0, 8.969e-3, 9.148e-3},
    {10.0, 5.753e-3, 5.885e-3}, {15.0, 3.587e-3, 3.682e-3},
    {20.0, 2.190e-3, 2.257e-3}, {25.0, 1.310e-3, 1.356e-3},
    {30.0, 7.719e-4, 8.032e-4}, {35.0, 4.371e-4, 4.576e-4},
    {40.0, 2.477e-4, 2.610e-4}, {45.0, 1.346e-4, 1.430e-4},
    {50.0, 6.903e-5, 7.399e-5}, {55.0, 3.475e-5, 3.764e-5},
    {60.0, 1.943e-5, 2.129e-5}, {65.0, 1.299e-5, 1.443e-5},
    {70.0, 7.922e-6, 8.931e-6}, {75.0, 4.334e-6, 4.971e-6},
    {80.0, 2.155e-6, 2.521e-6}, {85.0, 1.022e-6, 1.221e-6},
    {90.0, 4.613e-7, 5.654e-7}, {95.0, 2.061e-7, 2.597e-7},
    {100.0, 9.243e-8, 1.202e-7}, {105.0, 4.235e-8, 5.612e-8},
    {110.0, 1.970e-8, 2.660e-8}, {115.0, 9.156e-9, 1.259e-8},
    {120.0, 4.309e-9, 6.033e-9}, {125.0, 2.091e-9, 2.980e-9},
    {130.0, 1.052e-9, 1.526e-9}, {150.0, 1.033e-10, 1.498e-10},
    {180.0, 5.858e-12, 8.495e-12}};
  for (const MarsDensityBase base :
    {MarsDensityBase::Reference, MarsDensityBase::Season})
  {
    const DensityUncertainty<double> uncertainty {
      mars_density_uncertainty<double>(base)};
    for (const auto& [kilometres, average, high] : sample)
    {
      EXPECT_NEAR(
        uncertainty.short_deviation(
          altitude_above_level_ellipsoid(1.0e3 * kilometres)),
        high / average - 1.0,
        6.5e-4) << kilometres;
    }
  }
}

// The total is a smooth curve through the scatter of ln(measured / model) over
// eight entries at 10, 20 ... 100 km, known to a quarter of itself. The scatter
// was computed in a separate script from the profiles of the Planetary Data
// System against this column, with the season and against the reference.
TEST(MarsTests, TotalDeviationFollowsTheScatterOfTheEntries)
{
  constexpr double with_season[] {
    0.077, 0.049, 0.082, 0.172, 0.220, 0.280, 0.355, 0.424, 0.551, 0.604};
  constexpr double without_season[] {
    0.137, 0.105, 0.138, 0.218, 0.257, 0.304, 0.396, 0.491, 0.626, 0.677};
  const auto total = [](
    const DensityUncertainty<double>& uncertainty,
    const double altitude)
  {
    return std::hypot(uncertainty.long_deviation(altitude),
      uncertainty.short_deviation(altitude));
  };
  const DensityUncertainty<double> season_table {
    mars_density_uncertainty<double>(MarsDensityBase::Season)};
  const DensityUncertainty<double> reference_table {
    mars_density_uncertainty<double>(MarsDensityBase::Reference)};
  for (int i {0}; i < 10; ++i)
  {
    const double altitude {altitude_above_level_ellipsoid(10.0e3 * (i + 1))};
    EXPECT_NEAR(total(season_table, altitude) / with_season[i], 1.0, 0.25);
    EXPECT_NEAR(
      total(reference_table, altitude) / without_season[i], 1.0, 0.25);
  }
}

// NASA/TM-2008-215633 prints the same scatter over Kennedy three more times,
// and the module uses none of them: the extreme densities themselves in kg/m^3
// of Table 3-14, the coefficient of variation of Table 3-15, and a whole cold
// and a whole hot profile, Tables 3-18a and b, which settle the sign.
TEST(MarsTests, KennedyDeviationsAgreeWithTheOtherTablesOfTheirSource)
{
  const DensityUncertainty<double> uncertainty {
    kennedy_density_uncertainty<double>()};
  // The row at 2 km is left out. Its densities do not fit its percentages, and
  // its least, 0.9947, is above the density of the hot day further down.
  constexpr double extremes[][3] {
    {0.0, 1.326, 1.141}, {4.0, 8.287e-1, 7.824e-1},
    {6.0, 6.706e-1, 6.355e-1}, {8.0, 5.428e-1, 5.055e-1},
    {10.0, 4.352e-1, 3.938e-1}, {15.0, 2.345e-1, 1.979e-1},
    {20.0, 1.002e-1, 8.751e-2}, {25.0, 4.274e-2, 3.790e-2},
    {30.0, 1.976e-2, 1.700e-2}, {35.0, 9.427e-3, 7.640e-3},
    {40.0, 4.637e-3, 3.512e-3}, {50.0, 1.275e-3, 8.630e-4},
    {60.0, 3.946e-4, 2.465e-4}, {70.0, 1.100e-4, 6.666e-5},
    {80.0, 2.342e-5, 1.596e-5}, {90.0, 3.684e-6, 2.930e-6}};
  for (const auto& [kilometres, greatest, least] : extremes)
  {
    EXPECT_NEAR(
      std::abs(uncertainty.long_deviation(1.0e3 * kilometres)),
      std::log(greatest / least) / 6.0,
      1.5e-4) << kilometres;
  }
  // Percent, over the whole year.
  constexpr double variation[][2] {
    {0.0, 1.80}, {2.0, 1.50}, {4.0, 0.97}, {6.0, 0.74}, {10.0, 1.63},
    {15.0, 2.78}, {20.0, 2.27}, {25.0, 2.00}, {30.0, 2.52}, {35.0, 3.48},
    {40.0, 4.55}};
  for (const auto& [kilometres, percent] : variation)
  {
    EXPECT_NEAR(
      std::abs(uncertainty.long_deviation(1.0e3 * kilometres)),
      0.01 * percent,
      0.0075) << kilometres;
  }
  // kg/m^3 on the cold and on the hot day, six deviations apart.
  constexpr double days[][3] {
    {0.0, 1.30099, 1.13537}, {2.0, 1.04820, 9.47571e-1},
    {4.0, 8.37528e-1, 7.84181e-1}, {10.0, 4.00022e-1, 4.18724e-1},
    {14.0, 2.28093e-1, 2.60682e-1}, {20.0, 8.82292e-2, 9.73585e-2},
    {30.0, 1.69107e-2, 1.84051e-2}, {36.0, 6.57245e-3, 7.52274e-3}};
  for (const auto& [kilometres, cold, hot] : days)
  {
    const double signed_deviation {std::log(cold / hot) / 6.0};
    const double found {uncertainty.long_deviation(1.0e3 * kilometres)};
    EXPECT_GT(found * signed_deviation, 0.0) << kilometres;
    EXPECT_NEAR(found, signed_deviation, 0.016) << kilometres;
  }
}

// A cold day and a hot day have nearly the same pressure at the ground, so what
// is added below the level of 8 km is taken away above it. With one sign for
// all altitudes the sum would be 1 and not nearly 0.
TEST(MarsTests, ColdDayOverKennedyMovesAirAndAddsLittle)
{
  const DensityUncertainty<double> uncertainty {
    kennedy_density_uncertainty<double>()};
  const PlanetaryAtmosphere<double> earth {
    Atmosphere::Earth::us_standard_atmosphere_1976<double>()};
  double moved {0.0};
  double added {0.0};
  for (double altitude {25.0}; altitude < 90.0e3; altitude += 50.0)
  {
    const double anomaly {uncertainty.long_deviation(altitude) *
      earth.state_at_altitude(altitude).density};
    added += anomaly;
    moved += std::abs(anomaly);
  }
  EXPECT_LT(std::abs(added / moved), 0.15);
}

// A dispersion adds up the normal numbers of its stream:
// u_k = a^k n_0 + sqrt(1 - a^2) (a^(k-1) n_1 + ... + n_k).
TEST(MarsTests, KnotsAreWeightedSumsOfTheNumbersOfTheStream)
{
  for (const std::uint32_t trajectory : {0u, 7u, 4123456789u})
  {
    const RandomStream stream {0x0123456789ABCDEFull, trajectory, 3u};
    std::vector<double> normals;
    for (std::uint32_t step {0}; step < 17; ++step)
    {
      const RandomNumbers<double, 4> four {
        stream.standard_normals<double>(step, 0)};
      normals.insert(normals.end(), four.entries, four.entries + 4);
    }
    const DensityDispersion<double> dispersion {
      DensityDispersion<double>::sample(stream)};
    EXPECT_EQ(dispersion.long_part(), normals[0]);
    const double h {dispersion_spacing / short_correlation_length};
    const double innovation {std::sqrt(-std::expm1(-2.0 * h))};
    for (int k {0}; k <= dispersion_intervals; ++k)
    {
      double sum {std::exp(-k * h) * normals[1]};
      for (int j {1}; j <= k; ++j)
      {
        sum += innovation * std::exp(-(k - j) * h) *
          normals[static_cast<std::size_t>(j) + 1];
      }
      EXPECT_NEAR(
        dispersion.short_part(dispersion_bottom + k * dispersion_spacing),
        sum,
        1.0e-14) << k;
    }
  }
}

// The covariance without a sample. The short part is linear in its knots, so
// unit knots give its weights, and the knots have the correlation a^|i - j|.
TEST(MarsTests, CovarianceOfTheShortPartIsExactOnKnotsAndSmootherBetween)
{
  constexpr int knots {dispersion_intervals + 1};
  const auto weights = [](const double altitude)
  {
    std::vector<double> result;
    for (int i {0}; i < knots; ++i)
    {
      DensityDispersion<double> unit {DensityDispersion<double>::none()};
      unit.short_[i] = 1.0;
      result.push_back(unit.short_part(altitude));
    }
    return result;
  };
  const auto covariance = [&weights](const double one, const double other)
  {
    const std::vector<double> first {weights(one)};
    const std::vector<double> second {weights(other)};
    double sum {0.0};
    for (int i {0}; i < knots; ++i)
    {
      for (int j {0}; j < knots; ++j)
      {
        const std::size_t row {static_cast<std::size_t>(i)};
        const std::size_t column {static_cast<std::size_t>(j)};
        if (first[row] != 0.0 && second[column] != 0.0)
        {
          sum += first[row] * second[column] * std::exp(
            -dispersion_spacing * std::abs(i - j) / short_correlation_length);
        }
      }
    }
    return sum;
  };
  const auto process = [](const double one, const double other)
  {
    return std::exp(-std::abs(one - other) / short_correlation_length);
  };
  // Unit variance everywhere, also beyond the last knots.
  for (double altitude {-20.0e3}; altitude < 170.0e3; altitude += 311.0)
  {
    EXPECT_NEAR(covariance(altitude, altitude), 1.0, 1.0e-14);
  }
  // On knots the process itself.
  for (const double altitude : {-10.0e3, 0.0, 32.5e3, 150.0e3})
  {
    for (const double other : {-10.0e3, 2.5e3, 35.0e3, 150.0e3})
    {
      EXPECT_NEAR(covariance(altitude, other), process(altitude, other), 1e-14);
    }
  }
  // Between them too smooth, never too rough, and by 0.137 at most.
  double greatest {0.0};
  for (double altitude {20.0e3}; altitude <= 22.5e3; altitude += 125.0)
  {
    for (double distance {0.0}; distance <= 40.0e3; distance += 125.0)
    {
      const double excess {covariance(altitude, altitude + distance) -
        process(altitude, altitude + distance)};
      EXPECT_GT(excess, -1.0e-14);
      greatest = std::max(greatest, excess);
    }
  }
  EXPECT_NEAR(greatest, 0.137, 1.0e-3);
}

// Section 8.1 tells a flight to fly the undispersed air and to put the factor
// on density, pressure and dynamic pressure afterwards. The same comes out of
// air that has the factor in it.
TEST(MarsTests, FactorAfterTheFlightConditionIsAirWithTheFactorInIt)
{
  const Planet<double> planet {Planet<double>::mars().with_level_flattening()};
  const PlanetaryAtmosphere<double> atmosphere {season(259.0, 0.4)};
  const DensityUncertainty<double> uncertainty {
    mars_density_uncertainty<double>(MarsDensityBase::Season)};
  const DensityDispersion<double> dispersion {
    DensityDispersion<double>::sample(RandomStream {99u, 12u, 4u})};
  const Vector3<double> still {{0.0, 0.0, 0.0}};
  const Vector3<double> velocity {{-900.0, 2300.0, 150.0}};
  for (const double altitude : {-2.0e3, 14.3e3, 61.0e3, 128.0e3})
  {
    const Vector3<double> position {position_from_geodetic(
      planet, GeodeticPosition<double> {-0.6, 1.9, altitude})};
    const FlightCondition<double> flight {
      flight_condition(planet, atmosphere, still, position, velocity)};
    const double factor {
      dispersion.density_factor(uncertainty, flight.altitude)};
    EXPECT_NE(factor, 1.0);
    EXPECT_NEAR(
      std::log(factor),
      dispersion.logarithm(uncertainty, altitude),
      1.0e-8);
    const FlightCondition<double> dispersed {flight_condition(
      planet, atmosphere.with_density_multiplier(factor), still, position,
      velocity)};
    const AtmosphereState<double> air {
      dispersed_state(flight.atmosphere, factor)};
    EXPECT_NEAR(
      factor * flight.dynamic_pressure / dispersed.dynamic_pressure, 1.0,
      1.0e-14);
    EXPECT_NEAR(air.density / dispersed.atmosphere.density, 1.0, 1.0e-14);
    EXPECT_NEAR(air.pressure / dispersed.atmosphere.pressure, 1.0, 1.0e-14);
    EXPECT_NEAR(
      air.mean_free_path / dispersed.atmosphere.mean_free_path, 1.0, 1.0e-14);
    EXPECT_EQ(flight.mach, dispersed.mach);
    EXPECT_EQ(air.dynamic_viscosity, dispersed.atmosphere.dynamic_viscosity);
  }
}

// ln(rho) is normal: its mean and variance over flights, and the factor by
// which the mean density passes the median, exp(sigma^2 / 2), 20 percent at 100
// km.
TEST(MarsTests, DensityOfManyFlightsIsLogarithmicallyNormal)
{
  constexpr std::uint32_t flights {40000};
  const DensityUncertainty<double> uncertainty {
    mars_density_uncertainty<double>(MarsDensityBase::Season)};
  // 0.61 there.
  const double altitude {altitude_above_level_ellipsoid(100.0e3)};
  double sum {0.0};
  double squares {0.0};
  double factors {0.0};
  int beyond {0};
  for (std::uint32_t flight {0}; flight < flights; ++flight)
  {
    const DensityDispersion<double> dispersion {
      DensityDispersion<double>::sample(RandomStream {2026u, flight, 1u})};
    const double x {dispersion.logarithm(uncertainty, altitude)};
    sum += x;
    squares += x * x;
    factors += dispersion.density_factor(uncertainty, altitude);
    beyond += x > 0.61 ? 1 : 0;
  }
  // Four standard errors.
  EXPECT_NEAR(sum / flights, 0.0, 4.0 * 0.61 / 200.0);
  EXPECT_NEAR(squares / flights / (0.61 * 0.61), 1.0, 4.0 * 0.00708);
  EXPECT_NEAR(factors / flights, std::exp(0.5 * 0.61 * 0.61), 0.016);
  EXPECT_NEAR(beyond / static_cast<double>(flights), 0.15866, 0.0074);
}

//------------------------------------------------------------------------------
// Edges.
//------------------------------------------------------------------------------

TEST(MarsTests, RefusesWhatIsOutOfRange)
{
  const double not_a_number {std::numeric_limits<double>::quiet_NaN()};
  const double infinity {std::numeric_limits<double>::infinity()};
  const double turn {2.0 * std::numbers::pi};
  EXPECT_NO_THROW(MarsSeason<double>::create(turn, 2.0));
  EXPECT_NO_THROW(MarsSeason<float>::create(
    2.0f * std::numbers::pi_v<float>, 2.0f).atmosphere());
  for (const double bad : {std::nextafter(turn, 7.0), -1.0e-300, 97.0,
    not_a_number, infinity})
  {
    EXPECT_THROW(
      MarsSeason<double>::create(bad, 0.0), std::invalid_argument) << bad;
  }
  for (const double bad : {std::nextafter(2.0, 3.0), -1.0e-300, not_a_number})
  {
    EXPECT_THROW(
      MarsSeason<double>::create(1.0, bad), std::invalid_argument) << bad;
  }
  EXPECT_THROW(insight_design_wind(not_a_number, 0.0), std::invalid_argument);
  EXPECT_THROW(insight_design_wind(0.0, -infinity), std::invalid_argument);

  const auto create = [](
    const std::vector<double>& altitudes,
    const std::vector<double>& long_deviations,
    const std::vector<double>& short_deviations)
  {
    return DensityUncertainty<double>::create(
      altitudes, long_deviations, short_deviations);
  };
  EXPECT_NO_THROW(create({0.0, 1.0}, {-3.0, 3.0}, {0.0, 3.0}));
  EXPECT_THROW(create({0.0}, {3.001}, {0.0}), std::invalid_argument);
  EXPECT_THROW(create({0.0}, {-3.001}, {0.0}), std::invalid_argument);
  EXPECT_THROW(create({0.0}, {0.0}, {3.001}), std::invalid_argument);
  EXPECT_THROW(create({0.0}, {0.0}, {-1.0e-9}), std::invalid_argument);
  EXPECT_THROW(create({0.0}, {not_a_number}, {0.0}), std::invalid_argument);
  EXPECT_THROW(create({0.0}, {0.0}, {not_a_number}), std::invalid_argument);
  EXPECT_THROW(create({}, {}, {}), std::invalid_argument);
  EXPECT_THROW(create({0.0, 1.0}, {0.0}, {0.0, 0.0}), std::invalid_argument);
  EXPECT_THROW(create({0.0, 1.0}, {0.0, 0.0}, {0.0}), std::invalid_argument);
  EXPECT_THROW(
    create({1.0, 1.0}, {0.0, 0.0}, {0.0, 0.0}), std::invalid_argument);
  std::vector<double> many;
  for (int i {0}; i < 33; ++i)
  {
    many.push_back(i);
  }
  EXPECT_THROW(create(many, std::vector<double>(33), std::vector<double>(33)),
    std::invalid_argument);
}

TEST(MarsTests, BadAltitudeGivesBadAirAndNoCrash)
{
  const double not_a_number {std::numeric_limits<double>::quiet_NaN()};
  const double infinity {std::numeric_limits<double>::infinity()};
  const DensityDispersion<double> dispersion {
    DensityDispersion<double>::sample(RandomStream {1u, 2u, 3u})};
  const DensityUncertainty<double> uncertainty {
    mars_density_uncertainty<double>(MarsDensityBase::Reference)};
  EXPECT_TRUE(std::isnan(dispersion.short_part(not_a_number)));
  EXPECT_TRUE(std::isnan(dispersion.density_factor(uncertainty, not_a_number)));
  EXPECT_EQ(dispersion.short_part(infinity), dispersion.short_part(150.0e3));
  EXPECT_EQ(dispersion.short_part(-infinity), dispersion.short_part(-10.0e3));
  EXPECT_TRUE(std::isnan(
    reference_atmosphere<double>().state_at_altitude(not_a_number).density));
  // No error, no change, at any altitude and for any table.
  const DensityDispersion<double> none {DensityDispersion<double>::none()};
  for (const double altitude : {-1.0e5, 3.0e4, 1.0e6})
  {
    EXPECT_EQ(none.density_factor(uncertainty, altitude), 1.0);
    EXPECT_EQ(
      none.density_factor(kennedy_density_uncertainty<double>(), altitude),
      1.0);
  }
}

// A kernel may run in single precision.
TEST(MarsTests, SinglePrecisionDescribesTheSameAir)
{
  const PlanetaryAtmosphere<double> atmosphere {season(259.0, 1.0)};
  const PlanetaryAtmosphere<float> narrow {MarsSeason<float>::create(
    static_cast<float>(259.0 * degree), 1.0f).atmosphere()};
  const RandomStream stream {5u, 6u, 7u};
  const DensityDispersion<double> dispersion {
    DensityDispersion<double>::sample(stream)};
  const DensityDispersion<float> narrow_dispersion {
    DensityDispersion<float>::sample(stream)};
  const DensityUncertainty<double> uncertainty {
    mars_density_uncertainty<double>(MarsDensityBase::Season)};
  const DensityUncertainty<float> narrow_uncertainty {
    mars_density_uncertainty<float>(MarsDensityBase::Season)};
  for (double altitude {-8.0e3}; altitude < 400.0e3; altitude += 3.0e3)
  {
    const float z {static_cast<float>(altitude)};
    EXPECT_NEAR(
      narrow.state_at_altitude(z).density /
        atmosphere.state_at_altitude(altitude).density,
      1.0,
      5.0e-5) << altitude;
    EXPECT_NEAR(
      narrow_dispersion.density_factor(narrow_uncertainty, z) /
        dispersion.density_factor(uncertainty, altitude),
      1.0,
      1.0e-4) << altitude;
  }
}
