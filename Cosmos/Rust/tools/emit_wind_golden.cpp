//------------------------------------------------------------------------------
/// \file emit_wind_golden.cpp
/// \brief Emit golden vectors for random numbers, wind, turbulence and the
///   flight condition from the C++ headers, for the Rust twins
///   (cosmos_numerical::random, cosmos_atmosphere::{wind, flight_condition}) to
///   check against.
///
/// From the repository root:
///   Cosmos/Rust/tools/emit_vehicle_golden.sh wind [--check]
///
/// A row holds its inputs. The tables of the profiles and of the turbulence
/// meet every number of the sources, which each language types out for itself.
///
/// Never regenerate these to make a failing Rust comparison pass (story 16).
//------------------------------------------------------------------------------
#include "Atmosphere/Earth.h"
#include "Atmosphere/FlightCondition.h"
#include "Atmosphere/Planet.h"
#include "Atmosphere/PlanetaryAtmosphere.h"
#include "Atmosphere/Wind.h"
#include "Numerical/Random/Philox.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <numbers>
#include <vector>

using namespace Atmosphere;
using Algebra::FixedSize::Quaternion;
using Algebra::FixedSize::Vector3;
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

void emit_random()
{
  std::printf("# source: Cosmos/Source/Numerical/Random/Philox.h\n");
  std::printf(
    "seed\ttrajectory\tchannel\tstep\tblock\tword_0\tword_1\tword_2\tword_3\t"
    "normal_0\tnormal_1\tnormal_2\tnormal_3\n");
  const std::uint64_t seeds[] {
    0u, 1u, 0x0123456789ABCDEFu, 0xFFFFFFFFFFFFFFFFu, 0x1'0000'0000u};
  const std::uint32_t others[][4] {
    {0u, 0u, 0u, 0u}, {1u, 0u, 0u, 0u}, {0u, 1u, 0u, 0u}, {0u, 0u, 1u, 0u},
    {0u, 0u, 0u, 1u}, {7u, 3u, 11u, 1u},
    {0xFFFFFFFFu, 0xFFFFFFFEu, 0xFFFFFFFDu, 0xFFFFFFFCu}};
  for (const std::uint64_t seed : seeds)
  {
    for (const auto& [trajectory, channel, step, block] : others)
    {
      const RandomStream stream {seed, trajectory, channel};
      const auto words {stream.words(step, block)};
      const auto normals {stream.standard_normals<double>(step, block)};
      // The seed has more digits than a double.
      std::printf("%llu", static_cast<unsigned long long>(seed));
      for (const std::uint32_t integer : {trajectory, channel, step, block,
        words[0], words[1], words[2], words[3]})
      {
        std::printf("\t%lu", static_cast<unsigned long>(integer));
      }
      print_row("", {normals[0], normals[1], normals[2], normals[3]});
    }
  }
}

struct NamedProfile
{
  const char* name;
  WindProfile<double> profile;
};

std::vector<NamedProfile> profiles()
{
  const double west {270.0 * degree};
  return {
    {"kennedy_50", kennedy_wind_envelope(WindPercentile::Fifty, west)},
    {"kennedy_75", kennedy_wind_envelope(WindPercentile::SeventyFive, west)},
    {"kennedy_90", kennedy_wind_envelope(WindPercentile::Ninety, west)},
    {"kennedy_95", kennedy_wind_envelope(WindPercentile::NinetyFive, west)},
    {"kennedy_99", kennedy_wind_envelope(WindPercentile::NinetyNine, west)},
    {"launch", kennedy_launch_wind(WindPercentile::NinetyNine, west, 3.0)},
    {"mars", mars_gram_2010_wind()},
    // Directions named in every way that is allowed, and no wind at one knot.
    {"invented", WindProfile<double>::create(
      std::vector<double> {-400.0, 1000.0, 2500.0, 4000.0, 7000.0, 9000.0},
      std::vector<double> {4.0, 9.0, 0.0, 30.0, 25.0, 8.0},
      std::vector<double> {6.1, 0.2, -3.0, 3.2, -6.2, 6.25})}};
}

void emit_profiles()
{
  std::printf("# source: Cosmos/Source/Atmosphere/Wind.h\n");
  std::printf("profile\taltitude\tspeed\tdirection\teast\tnorth\n");
  // Every altitude of the sources, near the ground, and between.
  std::vector<double> altitudes {
    -500.0, 3.0, 4.0, 13.0, 21.3, 63.0, 153.0, 200.0, 303.0, 304.0, 650.0};
  for (int i {0}; i <= 38; ++i)
  {
    altitudes.push_back(2500.0 * i);
  }
  for (const double kilometres : {1.0, 6.0, 11.0, 12.0, 13.0, 23.0, 58.0, 75.0})
  {
    altitudes.push_back(1000.0 * kilometres);
  }
  for (const auto& [name, profile] : profiles())
  {
    for (const double altitude : altitudes)
    {
      const HorizontalWind<double> wind {profile.wind_at(altitude)};
      const Vector3<double> velocity {wind.velocity()};
      print_row(name, {
        altitude, wind.speed, wind.direction, velocity[0], velocity[1]});
    }
  }
}

void emit_surface()
{
  std::printf("# source: Cosmos/Source/Atmosphere/Wind.h\n");
  std::printf(
    "law\treference_speed\treference_height\troughness_length\theight\t"
    "mean_speed\tpeak_speed\tgust_factor\tfriction_velocity\n");
  for (const double height :
    {0.004, 0.05, 1.0, 10.0, 18.3, 30.0, 60.0, 150.0, 270.0})
  {
    for (const double speed : {4.0, 17.7, 38.3})
    {
      const auto wind {KennedySurfaceWind<double>::create(speed)};
      print_row("kennedy", {
        speed, reference_wind_height, 0.0, height, wind.mean_speed(height),
        wind.peak_speed(height), wind.gust_factor(height), 0.0});
    }
    for (const double roughness : {1.0e-4, 0.01, 0.3})
    {
      const auto wind {
        LogarithmicSurfaceLayer<double>::create(8.0, 5.0, roughness)};
      print_row("logarithmic", {
        8.0, 5.0, roughness, height, wind.mean_speed(height), 0.0, 0.0,
        wind.friction_velocity()});
    }
  }
}

void emit_gust()
{
  std::printf("# source: Cosmos/Source/Atmosphere/Wind.h\n");
  std::printf(
    "kind\tfirst\tsecond\tthird\tfourth\tposition\tspeed\n");
  for (const double plateau : {0.0, 240.0})
  {
    const auto gust {
      OneMinusCosineGust<double>::create(9.0, 1000.0, 30.0, plateau)};
    for (int i {-1}; i <= 45; ++i)
    {
      const double position {1000.0 + 7.0 * i};
      print_row("shape", {
        9.0, 1000.0, 30.0, plateau, position, gust.speed(position)});
    }
  }
  for (const double height : {-1.0, 300.0, 301.0, 650.0, 999.0, 1000.0, 5.0e4})
  {
    print_row("design", {
      0.0, 0.0, 0.0, 0.0, height, design_gust_speed(height)});
  }
  for (const double scale_length : {30.0, 832.0, 1.32e5})
  {
    for (const double half_width : {0.0, 1.0e-3, 30.0, 300.0, 9000.0})
    {
      print_row("turbulence", {
        3.9, scale_length, one_percent_risk_quantile, 0.0, half_width,
        gust_speed_in_turbulence(
          3.9, scale_length, half_width, one_percent_risk_quantile)});
    }
  }
}

const char* name_of(const TurbulenceSeverity severity)
{
  return severity == TurbulenceSeverity::Light ? "light" :
    severity == TurbulenceSeverity::Moderate ? "moderate" : "severe";
}

void emit_turbulence()
{
  std::printf("# source: Cosmos/Source/Atmosphere/Wind.h\n");
  std::printf(
    "severity\tfriction_velocity\theight\tsigma_along\tsigma_across\tsigma_up\t"
    "scale_along\tscale_across\tscale_up\n");
  const double kilometres[] {
    1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 25.0, 30.0,
    35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0,
    100.0, 120.0, 140.0, 160.0, 180.0, 200.0};
  std::vector<double> heights {
    -20.0, 0.0, 10.0, 18.3, 25.0, 100.0, 304.8, 305.0, 700.0, 11.0e3, 52.5e3,
    130.0e3, 5.0e5};
  for (const double altitude : kilometres)
  {
    heights.push_back(1000.0 * altitude);
  }
  for (const TurbulenceSeverity severity : {TurbulenceSeverity::Light,
    TurbulenceSeverity::Moderate, TurbulenceSeverity::Severe})
  {
    const auto turbulence {EarthTurbulence<double>::create(severity, 1.03)};
    for (const double height : heights)
    {
      const auto at {turbulence.parameters_at(height)};
      print_row(name_of(severity), {
        1.03, height, at.standard_deviations[0], at.standard_deviations[1],
        at.standard_deviations[2], at.scale_lengths[0], at.scale_lengths[1],
        at.scale_lengths[2]});
    }
  }
}

/// One path for each direction of flight. The state of a row is the start of
/// the next, so an error in a step stays.
void emit_dryden()
{
  std::printf("# source: Cosmos/Source/Atmosphere/Wind.h\n");
  std::printf(
    "trajectory\tstep\tpath_length\tscale_along\tscale_across\tscale_up\t"
    "sigma_along\tsigma_across\tsigma_up\twind_direction\tvelocity_east\t"
    "velocity_north\tvelocity_up\tfirst_along\tfirst_across\tfirst_up\t"
    "second_along\tsecond_across\tsecond_up\teast\tnorth\tup\n");
  const Vector3<double> velocities[] {
    {{0.0, 0.0, 0.0}}, {{0.0, 0.0, 300.0}}, {{-40.0, 0.0, 0.0}},
    {{120.0, -75.0, -2.5}}, {{1.0e-9, 2.0e-9, 5.0e-9}}};
  const double paths[] {
    0.0, 1.0e-9, 1.0e-3, 0.7, 3.0, 40.0, 299.0, 301.0, 415.0, 417.0, 2.0e3,
    3.0e4, 1.0e9};
  const auto parameters {DrydenParameters<double>::create(
    {{3.9, 3.8, 3.21}}, {{832.0, 830.0, 600.0}})};
  for (std::size_t flight {0}; flight < std::size(velocities); ++flight)
  {
    const auto trajectory {static_cast<std::uint32_t>(flight)};
    const RandomStream stream {2026u, trajectory, 4u};
    const HorizontalWind<double> wind {
      12.0, (75.0 * static_cast<double>(flight) - 160.0) * degree};
    auto state {
      DrydenState<double>::stationary(turbulence_normals<double>(stream, 0u))};
    std::uint32_t step {0u};
    const auto print = [&](const double path)
    {
      const auto& v {velocities[flight]};
      const auto& s {parameters.standard_deviations};
      const auto& l {parameters.scale_lengths};
      const Vector3<double> u {turbulence_velocity(wind, parameters, state, v)};
      std::printf("%lu", static_cast<unsigned long>(trajectory));
      print_row("", {
        static_cast<double>(step), path, l[0], l[1], l[2], s[0], s[1], s[2],
        wind.direction, v[0], v[1], v[2], state.first[0], state.first[1],
        state.first[2], state.second[0], state.second[1], state.second[2], u[0],
        u[1], u[2]});
    };
    print(0.0);
    for (const double path : paths)
    {
      ++step;
      state = state.advanced(path, parameters.scale_lengths,
        turbulence_normals<double>(stream, step));
      print(path);
    }
  }
}

void emit_flight()
{
  std::printf("# source: Cosmos/Source/Atmosphere/FlightCondition.h\n");
  std::printf(
    "planet\tlatitude\tlongitude\taltitude\twind_east\twind_north\twind_up\t"
    "velocity_x\tvelocity_y\tvelocity_z\tattitude_w\tattitude_x\tattitude_y\t"
    "attitude_z\tposition_x\tposition_y\tposition_z\tfound_altitude\t"
    "relative_x\trelative_y\trelative_z\tairspeed\tdynamic_pressure\tmach\t"
    "reynolds_number\tknudsen_number\tangle_of_attack\tsideslip\tbody_x\t"
    "body_y\tbody_z\n");
  // The air of the Earth on both planets: the state of the air has its own
  // golden vectors.
  const auto air {Earth::us_standard_atmosphere_1976<double>()};
  const Quaternion<double> attitudes[] {
    {{1.0, 0.0, 0.0, 0.0}}, {{0.5, 0.5, -0.5, 0.5}}, {{0.1, -0.7, 0.5, 0.5}},
    {{-0.8, 0.0, 0.0, 0.6}}};
  const Vector3<double> velocities[] {
    {{0.0, 0.0, 0.0}}, {{250.0, -900.0, 31.0}}, {{-4100.0, 2300.0, 5600.0}}};
  int row {0};
  for (const bool on_earth : {true, false})
  {
    const Planet<double> planet {on_earth ?
      Planet<double>::earth() : Planet<double>::mars().with_level_flattening()};
    for (const double latitude : {-90.0, -31.0, 0.0, 26.0, 80.0})
    {
      for (const double altitude : {0.0, 9.0e3, 61.0e3})
      {
        for (const Vector3<double>& velocity : velocities)
        {
          const GeodeticPosition<double> place {
            latitude * degree, 0.4 * row, altitude};
          const Vector3<double> local {{7.0, -12.0, 0.3 * (row % 3)}};
          const Vector3<double> position {
            position_from_geodetic(planet, place)};
          const Quaternion<double>& q {attitudes[row % 4]};
          const auto condition {flight_condition(
            planet, air, local_to_inertial(place, local), position, velocity)};
          const auto& v {condition.air_relative_velocity};
          const auto angles {
            aerodynamic_angles(condition.body_air_relative_velocity(q))};
          const Vector3<double> body {
            body_velocity(condition.airspeed, angles)};
          print_row(on_earth ? "earth" : "mars_level", {
            place.latitude, place.longitude, altitude, local[0], local[1],
            local[2], velocity[0], velocity[1], velocity[2], q[0], q[1], q[2],
            q[3], position[0], position[1], position[2], condition.altitude,
            v[0], v[1], v[2], condition.airspeed, condition.dynamic_pressure,
            condition.mach, condition.reynolds_number(9.0),
            condition.knudsen_number(9.0), angles.angle_of_attack,
            angles.sideslip, body[0], body[1], body[2]});
          ++row;
        }
      }
    }
  }
}

struct Table
{
  const char* name;
  void (*emit)();
};

constexpr Table tables[] {
  {"random", emit_random},
  {"profiles", emit_profiles},
  {"surface", emit_surface},
  {"gust", emit_gust},
  {"turbulence", emit_turbulence},
  {"dryden", emit_dryden},
  {"flight", emit_flight}};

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
