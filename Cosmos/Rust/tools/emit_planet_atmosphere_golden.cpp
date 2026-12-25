//------------------------------------------------------------------------------
/// \file emit_planet_atmosphere_golden.cpp
/// \brief Emit golden vectors for planets and atmospheres from the C++ headers
///   Cosmos/Source/Atmosphere, for the Rust twin (cosmos_atmosphere) to check
///   against.
///
/// From the repository root:
///   Cosmos/Rust/tools/emit_vehicle_golden.sh planet_atmosphere [--check]
///
/// A row holds its inputs. Only the data of the invented planet, gases and
/// sounding stand here and once more in the Rust test.
///
/// Never regenerate these to make a failing Rust comparison pass (story 16).
//------------------------------------------------------------------------------
#include "Atmosphere/Earth.h"
#include "Atmosphere/Gas.h"
#include "Atmosphere/HydrostaticLayers.h"
#include "Atmosphere/Planet.h"
#include "Atmosphere/PlanetaryAtmosphere.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <numbers>
#include <vector>

using namespace Atmosphere;
using Algebra::FixedSize::Matrix3;
using Algebra::FixedSize::Vector3;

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

struct NamedPlanet
{
  const char* name;
  Planet<double> planet;
};

/// Two planets, the level ellipsoid of one, and an invented one that is far
/// from a sphere.
std::vector<NamedPlanet> planets()
{
  return {
    {"earth", Planet<double>::earth()},
    {"mars", Planet<double>::mars()},
    {"mars_level", Planet<double>::mars().with_level_flattening()},
    {"flat", Planet<double>::create(1.0e14, 6.0e6, 0.3, 0.05, 3.0e-4, 2.5)}};
}

void emit_planets()
{
  std::printf("# source: Cosmos/Source/Atmosphere/Planet.h\n");
  std::printf(
    "planet\tgravitational_parameter\tequatorial_radius\tflattening\t"
    "second_zonal_harmonic\trotation_rate\tstandard_gravity\tpolar_radius\t"
    "first_eccentricity_squared\tlevel_flattening\n");
  for (const auto& [name, planet] : planets())
  {
    print_row(name, {
      planet.gravitational_parameter,
      planet.equatorial_radius,
      planet.flattening,
      planet.second_zonal_harmonic,
      planet.rotation_rate,
      planet.standard_gravity,
      planet.polar_radius(),
      planet.first_eccentricity_squared(),
      planet.level_flattening()});
  }
}

/// Points on, below and above the surface, near and on the axis, at the centre
/// and on the disc Z = 0, p < a e^2 where the nearest point is not unique.
std::vector<Vector3<double>> positions(const Planet<double>& planet)
{
  const double a {planet.equatorial_radius};
  std::vector<Vector3<double>> result;
  for (const double radius : {0.2, 0.9, 0.9991, 1.0, 1.03, 1.6, 8.0})
  {
    for (const double latitude : {-90.0, -89.9999, -47.0, -0.01, 0.0, 33.0, 71.0})
    {
      const double longitude {(37.0 * latitude + 100.0 * radius) * degree};
      result.push_back(Vector3<double> {{
        radius * a * std::cos(latitude * degree) * std::cos(longitude),
        radius * a * std::cos(latitude * degree) * std::sin(longitude),
        radius * a * std::sin(latitude * degree)}});
    }
  }
  const double focal {a * planet.first_eccentricity_squared()};
  const double b {planet.polar_radius()};
  result.push_back(Vector3<double> {{0.0, 0.0, b + 1.0e5}});
  result.push_back(Vector3<double> {{-0.0, 0.0, -b}});
  result.push_back(Vector3<double> {{-0.0, -0.0, 0.4 * b}});
  result.push_back(Vector3<double> {{0.5 * focal, 0.0, 0.0}});
  result.push_back(Vector3<double> {{0.0, -0.999 * focal, 0.0}});
  result.push_back(Vector3<double> {{focal, 0.0, 1.0}});
  return result;
}

void emit_gravity()
{
  std::printf("# source: Cosmos/Source/Atmosphere/Planet.h\n");
  std::printf(
    "planet\tx\ty\tz\tpotential\tgravity_x\tgravity_y\tgravity_z\t"
    "surface_velocity_x\tsurface_velocity_y\n");
  for (const auto& [name, planet] : planets())
  {
    for (const Vector3<double>& r : positions(planet))
    {
      const Vector3<double> gravity {gravitational_acceleration(planet, r)};
      const Vector3<double> velocity {surface_frame_velocity(planet, r)};
      print_row(name, {
        r[0], r[1], r[2],
        gravitational_potential(planet, r),
        gravity[0], gravity[1], gravity[2],
        velocity[0], velocity[1]});
    }
  }
}

void emit_geodetic()
{
  std::printf("# source: Cosmos/Source/Atmosphere/Planet.h\n");
  std::printf("planet\tx\ty\tz\tlatitude\tlongitude\taltitude\n");
  for (const auto& [name, planet] : planets())
  {
    for (const Vector3<double>& r : positions(planet))
    {
      const GeodeticPosition<double> found {geodetic_position(planet, r)};
      print_row(name, {
        r[0], r[1], r[2], found.latitude, found.longitude, found.altitude});
    }
    // The centre, where only the altitude and the convention are defined.
    const Vector3<double> centre {{0.0, 0.0, 0.0}};
    const GeodeticPosition<double> found {geodetic_position(planet, centre)};
    print_row(name, {
      0.0, 0.0, 0.0, found.latitude, found.longitude, found.altitude});
  }
}

void emit_position()
{
  std::printf("# source: Cosmos/Source/Atmosphere/Planet.h\n");
  std::printf(
    "planet\tlatitude\tlongitude\taltitude\tx\ty\tz\teast_x\teast_y\teast_z\t"
    "north_x\tnorth_y\tnorth_z\tup_x\tup_y\tup_z\n");
  for (const auto& [name, planet] : planets())
  {
    for (const double latitude : {-90.0, -61.0, -12.0, 0.0, 25.9971, 45.0, 90.0})
    {
      for (const double altitude : {-7.0e3, 0.0, 65.0e3, 1.0e7})
      {
        const GeodeticPosition<double> geodetic {
          latitude * degree, (3.0 * latitude + 1.0e-3 * altitude) * degree,
          altitude};
        const Vector3<double> r {position_from_geodetic(planet, geodetic)};
        const Matrix3<double> axes {east_north_up(geodetic)};
        print_row(name, {
          geodetic.latitude, geodetic.longitude, geodetic.altitude,
          r[0], r[1], r[2],
          axes[0][0], axes[0][1], axes[0][2],
          axes[1][0], axes[1][1], axes[1][2],
          axes[2][0], axes[2][1], axes[2][2]});
      }
    }
  }
}

/// Carbon dioxide with its vibrations, wavenumbers 667.4, 1333 and 2349 per cm.
PerfectGas<double> carbon_dioxide()
{
  const VibrationalMode<double> modes[] {
    {960.2, 2.0}, {1918.0, 1.0}, {3380.0, 1.0}};
  return PerfectGas<double>::create(
    molar_gas_constant,
    avogadro_constant,
    0.0440095,
    1.4,
    SutherlandViscosity<double>::from_reference(1.37e-5, 273.15, 222.0),
    4.6e-10).with_vibrational_modes(modes);
}

/// Invented numbers of the size of those of Mars. Not a model of Mars.
PerfectGas<double> invented_mixture()
{
  const MixtureComponent<double> components[] {
    {0.9505, 0.0440095, 1.4},
    {0.0295, 0.0280134, 1.4},
    {0.0196, 0.039948, 5.0 / 3.0}};
  const VibrationalMode<double> modes[] {{960.2, 1.901}, {1918.0, 0.9505}};
  return PerfectGas<double>::from_composition(
    molar_gas_constant,
    avogadro_constant,
    components,
    SutherlandViscosity<double>::create(1.6e-6, 222.0),
    4.5e-10).with_vibrational_modes(modes);
}

void emit_gas()
{
  std::printf("# source: Cosmos/Source/Atmosphere/Gas.h\n");
  std::printf(
    "gas\ttemperature\tpressure\tlocal_molar_mass\twell_mixed_molar_mass\t"
    "heat_capacity_ratio\tdensity\tspeed_of_sound\tdynamic_viscosity\t"
    "mean_free_path\n");
  const PlanetaryAtmosphere<double> earth {
    Earth::us_standard_atmosphere_1976<double>()};
  const struct
  {
    const char* name;
    PerfectGas<double> gas;
  } gases[] {
    {"standard_air", earth.gas()},
    {"carbon_dioxide", carbon_dioxide()},
    {"invented_mixture", invented_mixture()}};
  for (const auto& [name, gas] : gases)
  {
    for (const double temperature : {20.0, 140.0, 210.0, 288.15, 900.0, 6000.0})
    {
      for (const double pressure : {1.0e-6, 610.0, 101325.0})
      {
        const double molar_mass {
          pressure < 1.0 ? 0.6 * gas.molar_mass() : gas.molar_mass()};
        print_row(name, {
          temperature, pressure, molar_mass,
          gas.molar_mass(),
          gas.heat_capacity_ratio(temperature),
          gas.density(temperature, pressure, molar_mass),
          gas.speed_of_sound(temperature, molar_mass),
          gas.dynamic_viscosity(temperature),
          gas.mean_free_path(temperature, pressure)});
      }
    }
  }
}

constexpr double invented_gravity {3.7187};
constexpr double invented_radius {3380500.0};

HydrostaticLayers<double> invented_layers()
{
  const TemperaturePoint<double> points[] {
    {-8000.0, 238.0}, {2000.0, 214.0}, {28.0e3, 171.0}, {28.5e3, 171.0},
    {55.0e3, 146.0}};
  return HydrostaticLayers<double>::through_temperatures(
    invented_mixture(), invented_gravity, invented_radius, points, 1.0)
    .with_pressure_at(geopotential_altitude(invented_radius, -2500.0), 790.0);
}

/// Three kinds of rows: `layer` is one layer from H = -1000 m at 700 Pa, with
/// inputs lapse rate, base temperature and H. `sounding` is the invented column
/// at H. Both give T_M and p. `altitude` gives H of z and then z of that H.
void emit_layers()
{
  std::printf("# source: Cosmos/Source/Atmosphere/HydrostaticLayers.h\n");
  std::printf(
    "kind\tlapse_rate\tbase_temperature\taltitude\tfirst\tsecond\n");
  for (const double lapse_rate :
    {-9.0e-3, -2.0e-3, -1.0e-9, -1.0e-18, 0.0, 1.0e-14, 1.0e-6, 3.0e-3})
  {
    for (const double base_temperature : {130.0, 288.15})
    {
      const Layer<double> layer[] {{-1000.0, lapse_rate}};
      const HydrostaticLayers<double> column {HydrostaticLayers<double>::create(
        invented_mixture(), invented_gravity, invented_radius, layer,
        base_temperature, 700.0)};
      for (const double altitude : {-6000.0, -1000.0, 40.0, 11.0e3})
      {
        const HydrostaticState<double> state {column.state(altitude)};
        print_row("layer", {
          lapse_rate, base_temperature, altitude,
          state.molecular_scale_temperature, state.pressure});
      }
    }
  }
  const HydrostaticLayers<double> column {invented_layers()};
  for (int i {-6}; i <= 45; ++i)
  {
    const double altitude {2000.0 * i};
    const HydrostaticState<double> state {column.state(altitude)};
    print_row("sounding", {
      0.0, 0.0, altitude, state.molecular_scale_temperature, state.pressure});
  }
  for (const double altitude : {-8.0e3, 0.0, 1.0, 11.0e3, 86.0e3, 1.0e6})
  {
    const double geopotential {
      geopotential_altitude(invented_radius, altitude)};
    print_row("altitude", {
      0.0, 0.0, altitude, geopotential,
      geometric_altitude(invented_radius, geopotential)});
  }
}

void print_air(
  const PlanetaryAtmosphere<double>& air,
  const double multiplier,
  const double altitude)
{
  const AtmosphereState<double> state {
    air.with_density_multiplier(multiplier).state_at_altitude(altitude)};
  std::printf("%.17g", multiplier);
  print_row("", {
    altitude, state.temperature, state.pressure, state.density,
    state.molar_mass, state.heat_capacity_ratio, state.speed_of_sound,
    state.dynamic_viscosity, state.mean_free_path});
}

void print_air_header(const char* const file)
{
  std::printf("# source: Cosmos/Source/Atmosphere/%s\n", file);
  std::printf(
    "density_multiplier\taltitude\ttemperature\tpressure\tdensity\tmolar_mass\t"
    "heat_capacity_ratio\tspeed_of_sound\tdynamic_viscosity\t"
    "mean_free_path\n");
}

/// Every point of molar mass and every node is met, with the middles between
/// them.
void emit_earth()
{
  print_air_header("Earth.h");
  const PlanetaryAtmosphere<double> air {
    Earth::us_standard_atmosphere_1976<double>()};
  for (int i {-4}; i < 64; ++i)
  {
    print_air(air, 1.0, 1250.0 * i);
  }
  for (int i {0}; i < 24; ++i)
  {
    print_air(air, 1.0, 80.0e3 + 250.0 * i);
  }
  double below {Earth::joint_altitude};
  for (const UpperAtmosphereNode<double>& node : Earth::upper_nodes)
  {
    print_air(air, 1.0, below);
    print_air(air, 1.0, 0.5 * (below + node.altitude));
    below = node.altitude;
  }
  for (const double altitude : {1.0e6, 1.2e6, 3.0e6})
  {
    print_air(air, 1.0, altitude);
  }
  for (const double altitude : {0.0, 50.0e3, 86.0e3, 400.0e3, 2.0e6})
  {
    print_air(air, 0.0, altitude);
    print_air(air, 1.15, altitude);
  }
}

void emit_invented()
{
  print_air_header("PlanetaryAtmosphere.h");
  const MolarMassPoint<double> points[] {
    {60.0e3, 0.0434}, {72.0e3, 0.0433}, {85.0e3, 0.0431}};
  const UpperAtmosphereNode<double> nodes[] {
    {110.0e3, 138.0, 0.0428, 2.1e-8},
    {140.0e3, 175.0, 0.0405, 6.5e-10},
    {200.0e3, 205.0, 0.0310, 1.4e-11}};
  const PlanetaryAtmosphere<double> air {PlanetaryAtmosphere<double>::create(
    invented_layers(), points, 80.0e3, nodes)};
  for (int i {-3}; i <= 60; ++i)
  {
    print_air(air, i % 2 == 0 ? 1.0 : 0.85, 4000.0 * i);
  }
}

struct Table
{
  const char* name;
  void (*emit)();
};

constexpr Table tables[] {
  {"planets", emit_planets},
  {"gravity", emit_gravity},
  {"geodetic", emit_geodetic},
  {"position", emit_position},
  {"gas", emit_gas},
  {"layers", emit_layers},
  {"earth", emit_earth},
  {"invented", emit_invented}};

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
