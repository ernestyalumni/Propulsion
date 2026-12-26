//------------------------------------------------------------------------------
/// \file emit_aerodynamics_golden.cpp
/// \brief Golden vectors of the aerodynamic loads, from
///   Cosmos/Source/Aerodynamics, for the Rust twin cosmos_aerodynamics.
///
/// Tables:
///   coefficients  every table of the published set, between and beyond knots
///   functions     the free functions of one law each, one per row
///   strips        loads on strips from rest to orbital speed, dense to rare
///   faces         loads on flat ends, with and without engines
///   flaps         loads and hinge moments of flaps at any attitude
///   grid_fins     forces on grid fins
///   panels        Newtonian loads on triangulated bodies and plates
///   heating       stagnation heat flux and radiative equilibrium
///
/// Every row holds all its inputs, so a table says by itself what it claims.
/// The inputs come from a fixed sequence of pseudo-random numbers.
///
/// Build and run: Cosmos/Rust/tools/emit_vehicle_golden.sh aerodynamics
//------------------------------------------------------------------------------
#include "Aerodynamics/BodyLoads.h"
#include "Aerodynamics/NewtonianPanels.h"
#include "Aerodynamics/StagnationHeating.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <numbers>
#include <span>
#include <string>
#include <vector>

using namespace Aerodynamics;
using Air = Atmosphere::AtmosphereState<double>;
using Vector = Algebra::FixedSize::Vector3<double>;

namespace
{

/// splitmix64 (Steele, Lea and Flood, OOPSLA 2014), one stream per table.
class Draws
{
public:

  explicit Draws(const std::uint64_t seed):
    state_ {seed}
  {}

  /// Uniform in [low, high).
  double between(const double low, const double high)
  {
    state_ += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z {state_};
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return low + (high - low) * static_cast<double>(z >> 11) * 0x1.0p-53;
  }

  /// Uniform in the logarithm.
  double decades(const double low, const double high)
  {
    return std::exp(between(std::log(low), std::log(high)));
  }

  /// A direction, uniform on the sphere, times a length.
  Vector direction(const double length)
  {
    const double x {between(-1.0, 1.0)};
    const double angle {between(0.0, 2.0 * std::numbers::pi)};
    const double r {std::sqrt(1.0 - x * x)};
    return Vector {{
      length * x,
      length * r * std::cos(angle),
      length * r * std::sin(angle)}};
  }

private:

  std::uint64_t state_;
};

void print(const std::initializer_list<double> values)
{
  for (const double value : values)
  {
    std::printf("\t%.17g", value);
  }
}

void print(const Vector& v)
{
  print({v[0], v[1], v[2]});
}

/// The first number of a row has no tab before it.
void print_first(const double value)
{
  std::printf("%.17g", value);
}

/// Dry or Martian air at a density from the ground to orbit. The mean free path
/// follows the density of a gas of rigid spheres; the wall is any temperature.
struct Surroundings
{
  Air air;
  double wall_temperature;
};

Surroundings draw_surroundings(Draws& draws, const bool rarefied)
{
  const bool martian {draws.between(0.0, 1.0) < 0.3};
  const double molar_mass {martian ? 0.04334 : 0.0289644};
  const double gamma {martian ? draws.between(1.25, 1.35) : 1.4};
  const double temperature {draws.between(150.0, 320.0)};
  const double density {rarefied ? draws.decades(1.0e-12, 1.0e-6) :
    draws.decades(1.0e-4, 1.3)};
  const double gas_constant {8.31446261815324 / molar_mass};
  const double viscosity {1.458e-6 * temperature * std::sqrt(temperature) /
    (temperature + 110.4)};
  return Surroundings {
    Air {
      temperature,
      density * gas_constant * temperature,
      density,
      molar_mass,
      gamma,
      std::sqrt(gamma * gas_constant * temperature),
      viscosity,
      8.1e-8 / density},
    draws.between(200.0, 1500.0)};
}

void print(const Surroundings& s)
{
  print({
    s.air.temperature,
    s.air.pressure,
    s.air.density,
    s.air.molar_mass,
    s.air.heat_capacity_ratio,
    s.air.speed_of_sound,
    s.air.dynamic_viscosity,
    s.air.mean_free_path,
    s.wall_temperature});
}

constexpr const char* air_columns {
  "\ttemperature\tpressure\tdensity\tmolar_mass\tgamma\tsound\tviscosity"
  "\tmean_free_path\twall"};

AerodynamicEnvironment<double> environment_of(const Surroundings& s)
{
  return AerodynamicEnvironment<double>::create(s.air, s.wall_temperature);
}

/// Speeds over the whole range of the laws, or at the blends of Mach number.
double draw_speed(Draws& draws, const Air& air, const int i)
{
  switch (i % 4)
  {
    case 0: return air.speed_of_sound * draws.between(0.0, 1.0);
    case 1: return air.speed_of_sound * draws.between(0.8, 2.0);
    case 2: return air.speed_of_sound * draws.between(2.0, 6.0);
    default: return air.speed_of_sound * draws.between(5.0, 30.0);
  }
}

void emit_coefficients()
{
  std::printf("# source: Cosmos/Source/Aerodynamics/Coefficients.h, "
    "AerodynamicCoefficients::published\n");
  std::printf("x\tsubcritical\tsupercritical\tend_factor_at_x_diameters"
    "\tend_share\tcrossflow_axial\tbase_suction\tengine_ratio\tface_share"
    "\tplate_level\tgrid_fin_axial\tcrossflow_drag\tend_factor\tslope\n");
  const auto c = AerodynamicCoefficients<double>::published();
  for (int i {0}; i <= 220; ++i)
  {
    // On knots and between them to 3, then beyond the last one.
    const double x {i <= 120 ? 0.025 * i : 3.0 + 0.45 * (i - 120)};
    print_first(x);
    print({
      c.subcritical_crossflow_drag.value(x),
      c.supercritical_crossflow_drag.value(x),
      c.low_speed_end_factor.value(std::log(x)),
      c.end_effect_share.value(x),
      c.crossflow_axial_pressure.value(x),
      c.base_suction.value(x),
      c.engine_on_base_ratio.value(x),
      c.retained_face_share.value(x),
      c.plate_level.value(x),
      c.grid_fin_axial.value(x),
      c.crossflow_drag(x, 2.0e5 * std::exp(x)),
      c.end_factor(x, 0.62),
      c.grid_fin_normal_slope});
    std::printf("\n");
  }
}

void row(
  const char* const name,
  const std::initializer_list<double> inputs,
  const std::initializer_list<double> outputs)
{
  std::printf("%s\t%zu", name, inputs.size());
  print(inputs);
  print(outputs);
  std::printf("\n");
}

void emit_functions()
{
  std::printf("# source: the free functions of Cosmos/Source/Aerodynamics\n");
  std::printf("function\tinputs\tnumbers: the inputs, then the outputs\n");
  Draws draws {2026122601};
  for (int i {0}; i < 20; ++i)
  {
    const double x {draws.between(-1.0, 7.0)};
    row("smooth_step", {x, 3.0, 5.0}, {smooth_step(x, 3.0, 5.0)});
    const double k {draws.decades(1.0e-7, 1.0e-2)};
    row("logarithmic_smooth_step", {k, 1.0e-5, 1.0e-4},
      {logarithmic_smooth_step(k, 1.0e-5, 1.0e-4)});
  }
  for (int i {0}; i < 48; ++i)
  {
    const double gamma {draws.between(1.1, 1.67)};
    const double mach {i % 3 == 0 ? draws.between(0.0, 0.2) :
      (i % 3 == 1 ? draws.between(0.2, 2.0) : draws.decades(2.0, 300.0))};
    row("stagnation_pressure_coefficient", {mach, gamma},
      {stagnation_pressure_coefficient(mach, gamma)});
    row("vacuum_pressure_coefficient", {mach, gamma},
      {vacuum_pressure_coefficient(mach, gamma)});
    const double sine {draws.between(0.0, 1.0)};
    row("windward_slope_pressure_coefficient", {mach, sine, gamma},
      {windward_slope_pressure_coefficient(mach, sine, gamma)});
    row("leading_face_pressure_coefficient", {mach, sine, gamma},
      {leading_face_pressure_coefficient(mach, sine, gamma)});
    const double level {draws.between(1.0, 1.4)};
    row("plate_normal_force_coefficient", {mach, sine, level, gamma},
      {plate_normal_force_coefficient(mach, sine, level, gamma)});
    const double reynolds {draws.decades(1.0, 1.0e10)};
    const double wall {draws.between(0.5, 8.0)};
    const double temperature {draws.between(100.0, 400.0)};
    row("skin_friction_coefficient", {mach, reynolds, wall, temperature},
      {skin_friction_coefficient(mach, reynolds, wall, temperature)});
    const double axial {draws.between(-1000.0, 1000.0)};
    const double speed {std::abs(axial) + draws.decades(1.0e-3, 1.0e3)};
    row("ward_factor", {axial, speed}, {ward_factor(axial, speed)});
    const double c {draws.between(-1500.0, 1500.0)};
    const double b {draws.between(0.0, 1500.0)};
    const auto integrals = circumference_integrals(c, b);
    row("circumference_integrals", {c, b},
      {integrals.plain, integrals.cosine_per_crossflow});
    const double knudsen {draws.decades(1.0e-6, 1.0e3)};
    const auto weights = bridging_weights(knudsen);
    row("bridging_weights", {knudsen}, {weights.axial, weights.normal});
    const double s {draws.between(-7.0, 7.0)};
    row("error_function", {s}, {std::erf(s)});
  }
}

void emit_strips()
{
  std::printf("# source: Cosmos/Source/Aerodynamics/BodyLoads.h, "
    "BodyAerodynamics::strip_load; SI, about the axis at the station\n");
  std::printf("diameter\tlength\taft_station\taft_radius\tforward_station"
    "\tforward_radius\tu\tv\tw\tgradient_y\tgradient_z%s"
    "\tforce_x\tforce_y\tforce_z\tmoment_x\tmoment_y\tmoment_z\n",
    air_columns);
  Draws draws {2026122602};
  const auto coefficients = AerodynamicCoefficients<double>::published();
  for (int i {0}; i < 240; ++i)
  {
    const double diameter {draws.between(1.0, 10.0)};
    const double body_length {diameter * draws.decades(0.8, 60.0)};
    const double aft {draws.between(-20.0, 60.0)};
    const double forward {aft + diameter * draws.decades(0.02, 2.0)};
    // One strip in eight ends in a point, one in eight is a cylinder.
    double aft_radius {0.5 * diameter * draws.between(0.05, 1.0)};
    double forward_radius {0.5 * diameter * draws.between(0.05, 1.0)};
    if (i % 8 == 3)
    {
      (i % 16 == 3 ? forward_radius : aft_radius) = 0.0;
    }
    if (i % 8 == 5)
    {
      forward_radius = aft_radius;
    }
    const Surroundings around {draw_surroundings(draws, i % 3 == 2)};
    const Vector velocity {
      draws.direction(draw_speed(draws, around.air, i / 3))};
    const Vector rate {draws.direction(draws.between(0.0, 1.0))};
    const LocalFlow<double> flow {velocity, Vector {{0.0, rate[1], rate[2]}}};
    const auto body = BodyAerodynamics<double>::create(
      diameter, body_length, coefficients);
    const auto strip = AerodynamicStrip<double>::between(
      aft, aft_radius, forward, forward_radius);
    const auto load = body.strip_load(strip, flow, environment_of(around));
    print_first(diameter);
    print({body_length, aft, aft_radius, forward, forward_radius});
    print(velocity);
    print({flow.velocity_gradient[1], flow.velocity_gradient[2]});
    print(around);
    print(load.force);
    print(load.moment);
    std::printf("\n");
  }
}

void emit_faces()
{
  std::printf("# source: Cosmos/Source/Aerodynamics/BodyLoads.h, "
    "BodyAerodynamics::end_face_load; SI, about the centre of the face\n");
  std::printf("diameter\tlength\tradius\toutward\tthrust\texit_area\tu\tv\tw%s"
    "\tforce_x\tforce_y\tforce_z\n", air_columns);
  Draws draws {2026122603};
  const auto coefficients = AerodynamicCoefficients<double>::published();
  for (int i {0}; i < 180; ++i)
  {
    const double diameter {draws.between(1.0, 10.0)};
    const double body_length {diameter * draws.decades(0.8, 60.0)};
    const double radius {0.5 * diameter * draws.between(0.05, 1.0)};
    const Facing facing {i % 2 == 0 ? Facing::Forward : Facing::Aft};
    const auto face = EndFace<double>::create(0.0, radius, facing);
    const Surroundings around {draw_surroundings(draws, i % 6 == 5)};
    const Vector velocity {
      draws.direction(draw_speed(draws, around.air, i / 3))};
    const double pressure {0.5 * around.air.density *
      Algebra::FixedSize::norm_squared(velocity)};
    // Off, throttled to a part of the drag, and far above it.
    const double thrust {i % 3 == 0 ? 0.0 :
      pressure * face.area() * draws.decades(0.05, 50.0)};
    const auto exhaust = EngineExhaust<double>::create(
      thrust,
      i % 3 == 0 ? 0.0 : face.area() * draws.between(0.0, 1.1));
    const auto body = BodyAerodynamics<double>::create(
      diameter, body_length, coefficients);
    const auto load = body.end_face_load(
      face, velocity, exhaust, environment_of(around));
    print_first(diameter);
    print({body_length, radius, face.outward(), exhaust.thrust,
      exhaust.exit_area});
    print(velocity);
    print(around);
    print(load.force);
    std::printf("\n");
  }
}

void emit_flaps()
{
  std::printf("# source: Cosmos/Source/Aerodynamics/BodyLoads.h, "
    "BodyAerodynamics::flap_load; SI, about the hinge position\n");
  std::printf("diameter\tarea\tchord\tspan\tcentroid\thinge_x\thinge_y"
    "\thinge_z\taxis_x\taxis_y\taxis_z\tedge_x\tedge_y\tedge_z\tdeflection"
    "\tu\tv\tw%s\tforce_x\tforce_y\tforce_z\tmoment_x\tmoment_y\tmoment_z"
    "\thinge_moment\n", air_columns);
  Draws draws {2026122604};
  const auto coefficients = AerodynamicCoefficients<double>::published();
  for (int i {0}; i < 180; ++i)
  {
    const double diameter {draws.between(1.0, 10.0)};
    const double chord {draws.between(0.5, 6.0)};
    const double span {draws.between(0.5, 12.0)};
    const double area {chord * span * draws.between(0.5, 1.0)};
    const double centroid {chord * draws.between(0.3, 0.6)};
    const Vector hinge {{
      draws.between(0.0, 50.0),
      draws.between(-5.0, 5.0),
      draws.between(-5.0, 5.0)}};
    const Vector axis {draws.direction(draws.decades(0.1, 10.0))};
    const Vector edge {Algebra::FixedSize::cross(axis, draws.direction(1.0))};
    const double deflection {draws.between(-3.0, 3.0)};
    const Surroundings around {draw_surroundings(draws, i % 3 == 2)};
    const Vector velocity {
      draws.direction(draw_speed(draws, around.air, i / 3))};
    const auto flap = FlapSurface<double>::create(
      area, chord, span, centroid, hinge, axis, edge);
    const auto body = BodyAerodynamics<double>::create(
      diameter, 5.0 * diameter, coefficients);
    const auto result = body.flap_load(
      flap, deflection, velocity, environment_of(around));
    print_first(diameter);
    print({area, chord, span, centroid});
    print(hinge);
    print(axis);
    print(edge);
    print({deflection});
    print(velocity);
    print(around);
    print(result.load.force);
    print(result.load.moment);
    print({result.hinge_moment});
    std::printf("\n");
  }
}

void emit_grid_fins()
{
  std::printf("# source: Cosmos/Source/Aerodynamics/BodyLoads.h, "
    "BodyAerodynamics::grid_fin_force; SI\n");
  std::printf("area\tspan_y\tspan_z\tdeflection\tu\tv\tw%s"
    "\tforce_x\tforce_y\tforce_z\n", air_columns);
  Draws draws {2026122605};
  const auto body = BodyAerodynamics<double>::create(
    9.0, 70.0, AerodynamicCoefficients<double>::published());
  for (int i {0}; i < 120; ++i)
  {
    const double area {draws.between(1.0, 20.0)};
    const double angle {draws.between(0.0, 2.0 * std::numbers::pi)};
    const Vector span {{0.0, std::cos(angle), std::sin(angle)}};
    const double deflection {draws.between(-3.0, 3.0)};
    const Surroundings around {draw_surroundings(draws, false)};
    const Vector velocity {draws.direction(draw_speed(draws, around.air, i))};
    const auto fin = GridFin<double>::create(
      area, Vector {{60.0, 0.0, 0.0}}, span);
    const Vector force {body.grid_fin_force(
      fin, deflection, velocity, environment_of(around))};
    print_first(area);
    print({span[1], span[2], deflection});
    print(velocity);
    print(around);
    print(force);
    std::printf("\n");
  }
}

void emit_panels()
{
  std::printf("# source: Cosmos/Source/Aerodynamics/NewtonianPanels.h, "
    "newtonian_surface_load over each surface; SI, about the origin\n");
  std::printf("# kind 0: body of revolution x1 r1 x2 r2 x3 r3 sides; "
    "kind 1: plate corner, edges, counts\n");
  std::printf("kind\tn1\tn2\ta\tb\tc\td\te\tf\tg\th\ti\tu\tv\tw\tdensity\tcs"
    "\ttriangles\tforce_x\tforce_y\tforce_z\tmoment_x\tmoment_y\tmoment_z\n");
  Draws draws {2026122606};
  for (int i {0}; i < 48; ++i)
  {
    const bool plate {i % 3 == 2};
    std::array<double, 9> shape {};
    for (double& value : shape)
    {
      value = draws.between(0.2, 3.0);
    }
    const int first {3 + static_cast<int>(draws.between(0.0, 30.0))};
    const int second {1 + static_cast<int>(draws.between(0.0, 6.0))};
    std::vector<Triangle<double>> triangles {};
    if (plate)
    {
      triangles = triangulate_plate(
        Vector {{shape[0], shape[1], shape[2]}},
        Vector {{shape[3], shape[4], -shape[5]}},
        Vector {{-shape[6], shape[7], shape[8]}},
        first,
        second);
    }
    else
    {
      shape[2] += shape[0];
      shape[4] += shape[2];
      if (i % 3 == 1)
      {
        shape[5] = 0.0;
      }
      shape[6] = shape[7] = shape[8] = 0.0;
      const std::array<double, 3> stations {shape[0], shape[2], shape[4]};
      const std::array<double, 3> radii {shape[1], shape[3], shape[5]};
      triangles = triangulate_body_of_revolution<double>(
        stations, radii, first);
    }
    const Vector velocity {draws.direction(draws.between(100.0, 7000.0))};
    const double density {draws.decades(1.0e-6, 1.0)};
    const double coefficient {draws.between(1.0, 2.0)};
    const auto load = newtonian_surface_load(
      triangles.data(),
      static_cast<int>(triangles.size()),
      velocity,
      density,
      coefficient);
    print_first(plate ? 1.0 : 0.0);
    print({static_cast<double>(first), static_cast<double>(second)});
    for (const double value : shape)
    {
      print({value});
    }
    print(velocity);
    print({density, coefficient, static_cast<double>(triangles.size())});
    print(load.force);
    print(load.moment);
    std::printf("\n");
  }
}

void emit_heating()
{
  std::printf("# source: Cosmos/Source/Aerodynamics/StagnationHeating.h, "
    "StagnationPoint; SI, K in kg/(s m^1.5 atm^0.5)\n");
  std::printf("coefficient\tnose_radius\temissivity\tairspeed%s"
    "\theat_flux_at_wall\tequilibrium_wall\n", air_columns);
  Draws draws {2026122607};
  for (int i {0}; i < 120; ++i)
  {
    const double coefficient {i % 3 == 0 ? air_heating_coefficient :
      (i % 3 == 1 ? carbon_dioxide_heating_coefficient :
      nitrogen_heating_coefficient)};
    const double radius {draws.between(0.1, 6.0)};
    const double emissivity {draws.between(0.3, 1.0)};
    const Surroundings around {draw_surroundings(draws, i % 4 == 3)};
    const double airspeed {i % 20 == 0 ? 0.0 : draws.between(50.0, 11000.0)};
    const auto nose = StagnationPoint<double>::create(
      coefficient, radius, emissivity);
    print_first(coefficient);
    print({radius, emissivity, airspeed});
    print(around);
    print({
      nose.heat_flux(around.air, airspeed, around.wall_temperature),
      nose.equilibrium_wall_temperature(around.air, airspeed)});
    std::printf("\n");
  }
}

struct Table
{
  const char* name;
  void (*emit)();
};

constexpr Table tables[] {
  {"coefficients", emit_coefficients},
  {"functions", emit_functions},
  {"strips", emit_strips},
  {"faces", emit_faces},
  {"flaps", emit_flaps},
  {"grid_fins", emit_grid_fins},
  {"panels", emit_panels},
  {"heating", emit_heating}};

} // namespace

int main(const int argument_count, const char* const* const arguments)
{
  const std::string name {argument_count > 1 ? arguments[1] : ""};
  for (const Table& table : tables)
  {
    if (name == "list")
    {
      std::printf("%s\n", table.name);
    }
    else if (name == table.name)
    {
      table.emit();
      return 0;
    }
  }
  if (name != "list")
  {
    std::fprintf(stderr, "usage: emit list | emit <table>\n");
    return 1;
  }
  return 0;
}
