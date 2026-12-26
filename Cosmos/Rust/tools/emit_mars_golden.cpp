//------------------------------------------------------------------------------
/// \file emit_mars_golden.cpp
/// \brief Emit golden vectors for the Martian atmosphere from the C++ header
///   Cosmos/Source/Atmosphere/Mars.h, for the Rust twin
///   (cosmos_atmosphere::mars) to check against.
///
/// From the repository root:
///   Cosmos/Rust/tools/emit_vehicle_golden.sh mars [--check]
///
/// A row holds its inputs. The tables meet every row of data in the header, at
/// the row and between it and the next: a digit that differs between the two
/// languages shows here.
///
/// Never regenerate these to make a failing Rust comparison pass (story 16).
//------------------------------------------------------------------------------
#include "Atmosphere/Mars.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <numbers>
#include <vector>

using namespace Atmosphere;
using namespace Atmosphere::Mars;
using Numerical::Random::RandomStream;

namespace
{

constexpr double degree {std::numbers::pi / 180.0};

void print_row(const char* const name, const std::vector<double>& values)
{
  std::printf("%s", name);
  for (const double value : values)
  {
    std::printf("\t%.17g", value);
  }
  std::printf("\n");
}

/// Every altitude, a point between it and the next, and one beyond each end.
std::vector<double> between(const std::vector<double>& altitudes)
{
  std::vector<double> result {altitudes.front() - 3000.0};
  for (std::size_t i {0}; i < altitudes.size(); ++i)
  {
    result.push_back(altitudes[i]);
    if (i + 1 < altitudes.size())
    {
      result.push_back(
        altitudes[i] + 0.375 * (altitudes[i + 1] - altitudes[i]));
    }
  }
  result.push_back(altitudes.back() + 40000.0);
  return result;
}

/// Air, for the reference and for seasons with and without dust. The altitude
/// is above the areoid.
void emit_air()
{
  std::printf("# source: Cosmos/Source/Atmosphere/Mars.h\n");
  std::printf(
    "column\tsolar_longitude\tdust\taltitude_above_areoid\ttemperature\t"
    "pressure\tdensity\tmolar_mass\theat_capacity_ratio\tspeed_of_sound\t"
    "dynamic_viscosity\tmean_free_path\n");
  std::vector<double> altitudes;
  for (const TemperatureNode& node : temperature_nodes)
  {
    altitudes.push_back(node.altitude);
  }
  for (const UpperAtmosphereNode<double>& node : upper_nodes)
  {
    altitudes.push_back(node.altitude);
  }
  altitudes = between(altitudes);
  const auto emit = [&altitudes](
    const char* const name,
    const double solar_longitude,
    const double dust,
    const PlanetaryAtmosphere<double>& atmosphere)
  {
    for (const double altitude : altitudes)
    {
      const AtmosphereState<double> state {atmosphere.state_at_altitude(
        altitude_above_level_ellipsoid(altitude))};
      print_row(name, {
        solar_longitude,
        dust,
        altitude,
        state.temperature,
        state.pressure,
        state.density,
        state.molar_mass,
        state.heat_capacity_ratio,
        state.speed_of_sound,
        state.dynamic_viscosity,
        state.mean_free_path});
    }
  };
  emit("reference", 0.0, 0.0, reference_atmosphere<double>());
  struct Case
  {
    double degrees;
    double dust;
  };
  constexpr Case cases[] {{0.0, 0.0}, {97.0, 0.35}, {259.0, 1.0}, {300.0, 2.0}};
  for (const Case& one : cases)
  {
    const double solar_longitude {one.degrees * degree};
    emit("season", solar_longitude, one.dust,
      MarsSeason<double>::create(solar_longitude, one.dust).atmosphere());
  }
}

/// Every 15 degrees: 25 values determine the 13 coefficients of a station.
void emit_pressure()
{
  std::printf("# source: Cosmos/Source/Atmosphere/Mars.h\n");
  std::printf(
    "station\tsolar_longitude\taltitude_above_areoid\tpressure\n");
  constexpr const char* names[] {"viking_1", "viking_2", "insight"};
  for (std::size_t i {0}; i < std::size(pressure_stations); ++i)
  {
    const PressureStation station {pressure_stations[i]};
    for (int step {0}; step <= 24; ++step)
    {
      const double solar_longitude {15.0 * step * degree};
      print_row(names[i], {
        solar_longitude,
        altitude_above_areoid<double>(station),
        pressure(station, solar_longitude)});
    }
  }
}

/// The mean, both bounds and two between. The altitude is above the areoid.
void emit_wind()
{
  std::printf("# source: Cosmos/Source/Atmosphere/Mars.h\n");
  std::printf(
    "profile\teast_deviations\tnorth_deviations\taltitude_above_areoid\t"
    "speed\tdirection\teast\tnorth\n");
  std::vector<double> altitudes;
  for (const DesignWindRow& row : design_winds)
  {
    altitudes.push_back(row.altitude);
  }
  altitudes = between(altitudes);
  constexpr double deviations[][2] {
    {0.0, 0.0}, {3.0, 3.0}, {-3.0, -3.0}, {1.25, -2.5}, {-0.4, 0.7}};
  for (const auto& [east, north] : deviations)
  {
    const WindProfile<double> profile {insight_design_wind(east, north)};
    for (const double altitude : altitudes)
    {
      const HorizontalWind<double> wind {
        profile.wind_at(altitude_above_level_ellipsoid(altitude))};
      const Algebra::FixedSize::Vector3<double> velocity {wind.velocity()};
      print_row("insight", {
        east, north, altitude, wind.speed, wind.direction, velocity[0],
        velocity[1]});
    }
  }
}

struct NamedUncertainty
{
  const char* name;
  DensityUncertainty<double> uncertainty;
};

std::vector<NamedUncertainty> uncertainties()
{
  return {
    {"mars_reference",
      mars_density_uncertainty<double>(MarsDensityBase::Reference)},
    {"mars_season", mars_density_uncertainty<double>(MarsDensityBase::Season)},
    {"kennedy", kennedy_density_uncertainty<double>()}};
}

/// The altitude is the argument of the functions.
void emit_uncertainty()
{
  std::printf("# source: Cosmos/Source/Atmosphere/Mars.h\n");
  std::printf("table\taltitude\tlong_deviation\tshort_deviation\n");
  for (const auto& [name, uncertainty] : uncertainties())
  {
    const std::vector<double> rows {
      uncertainty.long_.abscissae,
      uncertainty.long_.abscissae + uncertainty.long_.count};
    for (const double altitude : between(rows))
    {
      print_row(name, {
        altitude,
        uncertainty.long_deviation(altitude),
        uncertainty.short_deviation(altitude)});
    }
  }
}

/// Every knot, a point between it and the next, and the air of a flight. The
/// altitude is the argument of the functions.
void emit_dispersion()
{
  std::printf("# source: Cosmos/Source/Atmosphere/Mars.h\n");
  std::printf(
    "table\tseed_high\tseed_low\ttrajectory\tchannel\taltitude\tlong_part\t"
    "short_part\tlogarithm\tdensity_factor\tpressure\tdensity\t"
    "mean_free_path\n");
  const PlanetaryAtmosphere<double> atmosphere {reference_atmosphere<double>()};
  constexpr RandomStream streams[] {
    {0x0123456789ABCDEFull, 7u, 3u},
    {0xFEDCBA9800000001ull, 4000000000u, 0u},
    {0ull, 0u, 0u}};
  std::vector<double> knots;
  for (int i {0}; i <= dispersion_intervals; ++i)
  {
    knots.push_back(dispersion_bottom + i * dispersion_spacing);
  }
  const std::vector<NamedUncertainty> tables {uncertainties()};
  for (std::size_t i {0}; i < std::size(streams); ++i)
  {
    const RandomStream& stream {streams[i]};
    const auto& [name, uncertainty] = tables[i];
    const DensityDispersion<double> dispersion {
      DensityDispersion<double>::sample(stream)};
    for (const double altitude : between(knots))
    {
      const double factor {dispersion.density_factor(uncertainty, altitude)};
      const AtmosphereState<double> state {
        dispersed_state(atmosphere.state_at_altitude(altitude), factor)};
      print_row(name, {
        static_cast<double>(stream.seed >> 32),
        static_cast<double>(stream.seed & 0xFFFFFFFFull),
        static_cast<double>(stream.trajectory),
        static_cast<double>(stream.channel),
        altitude,
        dispersion.long_part(),
        dispersion.short_part(altitude),
        dispersion.logarithm(uncertainty, altitude),
        factor,
        state.pressure,
        state.density,
        state.mean_free_path});
    }
  }
}

struct Table
{
  const char* name;
  void (*emit)();
};

constexpr Table tables[] {
  {"air", emit_air},
  {"pressure", emit_pressure},
  {"wind", emit_wind},
  {"uncertainty", emit_uncertainty},
  {"dispersion", emit_dispersion}};

} // namespace

int main(int argc, char** argv)
{
  const char* const request {argc == 2 ? argv[1] : ""};
  if (std::strcmp(request, "list") == 0)
  {
    for (const Table& table : tables)
    {
      std::printf("%s\n", table.name);
    }
    return 0;
  }
  for (const Table& table : tables)
  {
    if (std::strcmp(request, table.name) == 0)
    {
      table.emit();
      return 0;
    }
  }
  std::fprintf(stderr, "usage: %s list | <table>\n", argv[0]);
  return 1;
}
