//------------------------------------------------------------------------------
/// \file emit_nozzle_golden.cpp
/// \brief Golden vectors of the nozzle and the flight engine from the C++
///   reference (Cosmos/Source/Propulsion/LiquidRocketEngine), for the Rust twin
///   (cosmos_propulsion::liquid_engine::{nozzle, flight_engine}).
///
///   Cosmos/Rust/tools/emit_vehicle_golden.sh nozzle          write the tables
///   Cosmos/Rust/tools/emit_vehicle_golden.sh nozzle --check  compare them
///
/// performance, separation  function, up to four arguments, value
/// contour                  parameters of a bell, then its measures and three
///                          wall points
/// engine                   parameters of an engine, then its derived fields
/// flight_engine            row of the engine table, p_c, p_a, then the output
///
/// Never regenerate these to make a failing Rust comparison pass (story 16).
//------------------------------------------------------------------------------
#include "Propulsion/LiquidRocketEngine/FlightEngine.h"
#include "Propulsion/LiquidRocketEngine/Nozzle/Contour.h"
#include "Propulsion/LiquidRocketEngine/Nozzle/Divergence.h"
#include "Propulsion/LiquidRocketEngine/Nozzle/Performance.h"
#include "Propulsion/LiquidRocketEngine/Nozzle/Separation.h"

#include <cstdio>
#include <functional>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

using namespace Propulsion::LiquidRocketEngine;
using namespace Propulsion::LiquidRocketEngine::Nozzle;

using Propulsion::SolidRocketMotor::critical_pressure_ratio;

namespace
{

constexpr std::size_t argument_columns {4};
constexpr double degree {std::numbers::pi / 180.0};

const std::vector<double> heat_capacity_ratios {
  1.02, 1.1, 1.135, 1.2, 1.3, 1.4, 5.0 / 3.0};

/// Stark, Summerfield, Humble's rule of thumb, and one with both numbers.
const std::vector<SeparationCriterion<double>> laws {
  SeparationCriterion<double>::stark(),
  SeparationCriterion<double>::summerfield(),
  SeparationCriterion<double>::constant_pressure_ratio(1.0 / 2.75),
  make_separation_criterion(0.7, 0.5)};

void print_row(const std::initializer_list<double> values)
{
  const char* separator {""};
  for (const double value : values)
  {
    std::printf("%s%.17g", separator, value);
    separator = "\t";
  }
  std::printf("\n");
}

void function_header()
{
  std::printf("# source: Cosmos/Source/Propulsion/LiquidRocketEngine/Nozzle\n");
  std::printf("function\tx0\tx1\tx2\tx3\tvalue\n");
}

void function_row(
  const char* const name,
  std::vector<double> arguments,
  const double value)
{
  arguments.resize(argument_columns, 0.0);
  std::printf("%s", name);
  for (const double argument : arguments)
  {
    std::printf("\t%.17g", argument);
  }
  std::printf("\t%.17g\n", value);
}

void emit_performance()
{
  function_header();
  for (const double gamma : heat_capacity_ratios)
  {
    const double critical {critical_pressure_ratio(gamma)};
    for (const double ratio : {critical, 0.3, 0.05, 1.0 / 300.0, 1.0e-5})
    {
      function_row(
        "mach_number_at_pressure_ratio",
        {ratio, gamma},
        mach_number_at_pressure_ratio(ratio, gamma));
      const NozzleExpansion<double> matched {
        NozzleExpansion<double>::matched_to_ambient(ratio, gamma)};
      function_row(
        "matched_expansion_ratio",
        {ratio, gamma},
        matched.expansion_ratio());
      function_row(
        "matched_thrust_coefficient",
        {ratio, gamma},
        matched.thrust_coefficient(1.0, ratio));
    }
    for (const double mach : {1.0, 1.5, 3.0, 5.0})
    {
      function_row(
        "momentum_thrust_coefficient",
        {mach, gamma},
        momentum_thrust_coefficient(mach, gamma));
      function_row(
        "vacuum_thrust_coefficient",
        {mach, gamma},
        vacuum_thrust_coefficient(mach, gamma));
    }
    for (const double ratio : {critical, 0.7, 0.9, 0.999, 1.0})
    {
      function_row(
        "unchoked_mass_flow_fraction",
        {ratio, gamma},
        unchoked_mass_flow_fraction(ratio, gamma));
      function_row(
        "unchoked_thrust_coefficient",
        {ratio, gamma},
        unchoked_thrust_coefficient(ratio, gamma));
    }
    function_row(
      "characteristic_velocity",
      {375.0, 3700.0, gamma},
      characteristic_velocity(375.0, 3700.0, gamma));
    for (const double expansion_ratio : {1.0, 1.01, 3.0, 34.34, 80.0, 400.0})
    {
      const NozzleExpansion<double> nozzle {expansion_ratio, gamma};
      function_row(
        "exit_mach_number",
        {expansion_ratio, gamma},
        nozzle.exit_mach_number());
      function_row(
        "exit_pressure_ratio",
        {expansion_ratio, gamma},
        nozzle.exit_pressure_ratio());
      function_row(
        "thrust_coefficient",
        {expansion_ratio, gamma, 0.97, 1.0 / 300.0},
        nozzle.thrust_coefficient(0.97, 1.0 / 300.0));
      function_row(
        "efficiency_from_momentum_factor",
        {expansion_ratio, gamma, 0.97},
        nozzle.efficiency_from_momentum_factor(0.97));
      function_row(
        "momentum_factor_from_efficiency",
        {expansion_ratio, gamma, 0.95},
        nozzle.momentum_factor_from_efficiency(0.95));
    }
  }
  function_row(
    "specific_impulse",
    {1.87, 1825.6},
    specific_impulse(1.87, 1825.6));
  for (const double angle : {0.0, 0.1, 15.0 * degree, 0.5})
  {
    function_row(
      "conical_divergence_factor",
      {angle},
      conical_divergence_factor(angle));
    function_row(
      "contoured_divergence_factor",
      {angle, 0.12},
      contoured_divergence_factor(angle, 0.12));
  }
}

void emit_separation()
{
  function_header();
  for (const double mach : {1.1, 2.0, 3.7, 6.0})
  {
    function_row(
      "schmucker_pressure_ratio",
      {mach},
      schmucker_pressure_ratio(mach));
  }
  for (const double gamma : heat_capacity_ratios)
  {
    for (const double mach : {1.0, 2.0, 4.5})
    {
      function_row(
        "normal_shock_pressure_ratio",
        {mach, gamma},
        normal_shock_pressure_ratio(mach, gamma));
    }
    const double critical {critical_pressure_ratio(gamma)};
    const NozzleExpansion<double> nozzle {80.0, gamma};
    for (const SeparationCriterion<double>& law : laws)
    {
      const double coefficient {law.coefficient};
      const double exponent {law.mach_exponent};
      function_row(
        "separation_pressure_ratio",
        {coefficient, exponent, 3.3},
        separation_pressure_ratio(law, 3.3));
      function_row(
        "separation_onset_pressure_ratio",
        {coefficient, exponent, nozzle.exit_mach_number(), gamma},
        separation_onset_pressure_ratio(
          law,
          nozzle.exit_mach_number(),
          gamma));
      for (const double ratio : {critical, 0.3, 0.05, 1.0 / 300.0, 1.0e-6})
      {
        const double mach {separation_mach_number(law, ratio, gamma)};
        function_row(
          "separation_mach_number",
          {coefficient, exponent, ratio, gamma},
          mach);
        function_row(
          "separated_thrust_coefficient",
          {mach, 0.97, ratio, gamma},
          separated_thrust_coefficient(mach, 0.97, ratio, gamma));
      }
    }
    for (const double ratio : {0.1, 0.14, 0.18, 0.22, 0.24, 0.27, 0.3, 1.0})
    {
      function_row(
        "admitted_by_normal_shock",
        {ratio, 0.0, gamma},
        admitted_by_normal_shock(
          SeparationCriterion<double>::constant_pressure_ratio(ratio),
          gamma) ? 1.0 : 0.0);
    }
  }
}

/// The three wall points: in the upstream arc, in the downstream arc and on the
/// parabola.
void emit_contour()
{
  std::printf(
    "# source: Cosmos/Source/Propulsion/LiquidRocketEngine/Nozzle/Contour.h\n");
  std::printf(
    "throat_radius\texpansion_ratio\tlength_fraction\tinflection_angle\t"
    "exit_angle\tconvergence_angle\tupstream_arc_ratio\tdownstream_arc_ratio\t"
    "inflection_x\tinflection_y\tcontrol_x\tcontrol_y\tlength\texit_radius\t"
    "wall_length\tsurface_area\tvolume\tinscribed_cone_half_angle\t"
    "divergence_factor\tupstream_length\tupstream_area\tupstream_volume\t"
    "x_1\tradius_1\tslope_1\tx_2\tradius_2\tslope_2\tx_3\tradius_3\tslope_3\n");
  const double raptor_throat {4.362 * 0.0254};
  for (const BellContourParameters<double>& p :
    std::vector<BellContourParameters<double>> {
      {1.0, 25.0, 0.8, 30.0 * degree, 8.0 * degree, 0.8, 1.5, 0.382},
      {1.0, 10.0, 0.8, 25.0 * degree, 10.0 * degree, 0.6, 1.5, 0.4},
      {1.0, 50.0, 0.6, 39.0 * degree, 18.0 * degree, 0.5, 1.5, 0.4},
      {0.13, 77.5, 0.8, 37.0 * degree, 5.4 * degree, 0.44, 1.0, 0.392},
      {raptor_throat, 34.34, 0.7591, 32.0 * degree, 6.0 * degree, 0.6, 1.5,
        0.3},
      {raptor_throat, 80.0, 0.8, 33.0 * degree, 7.0 * degree, 0.6, 1.5, 0.3},
      {0.02, 3.0, 1.0, 20.0 * degree, 12.0 * degree, 0.0, 0.7, 0.382},
      {1.0, 100.0, 0.8, 34.0 * degree, 0.0, 1.5, 1.5, 0.4}})
  {
    const BellContour<double> contour {p};
    const ThroatArc<double>& upstream {contour.upstream_arc()};
    const double x_1 {-0.6 * upstream.axial_extent()};
    const double x_2 {0.6 * contour.inflection_point()[0]};
    const double x_3 {0.6 * contour.length()};
    const WallPoint<double> first {contour.wall_point(x_1).value()};
    const WallPoint<double> second {contour.wall_point(x_2).value()};
    const WallPoint<double> third {contour.wall_point(x_3).value()};
    print_row({
      p.throat_radius,
      p.expansion_ratio,
      p.length_fraction,
      p.inflection_angle,
      p.exit_angle,
      p.convergence_angle,
      p.upstream_arc_ratio,
      p.downstream_arc_ratio,
      contour.inflection_point()[0],
      contour.inflection_point()[1],
      contour.control_point()[0],
      contour.control_point()[1],
      contour.length(),
      contour.exit_radius(),
      contour.wall_length(),
      contour.surface_area(),
      contour.volume(),
      contour.inscribed_cone_half_angle(),
      contour.divergence_factor(),
      upstream.length(),
      upstream.surface_area(),
      upstream.volume(),
      x_1, first.radius, first.slope,
      x_2, second.radius, second.slope,
      x_3, third.radius, third.slope});
  }
}

/// A throat of 0.0385 m^2 throughout. The first two are the estimate of section
/// 6.6 of the note, the others are chosen to cover the regimes.
std::vector<FlightEngineParameters<double>> engines()
{
  const auto engine = [](
    const double expansion_ratio,
    const double gamma,
    const double efficiency,
    const SeparationCriterion<double> law)
  {
    return FlightEngineParameters<double> {
      3.0e7, 0.0385, 0.0385 * expansion_ratio, 1825.6, gamma, efficiency, 3.6,
      0.4, 1.1, 0.08, law};
  };
  return {
    engine(34.34, 1.135, 0.9662, laws[0]),
    engine(80.0, 1.135, 0.9662, laws[0]),
    engine(34.34, 1.2, 1.0, laws[1]),
    engine(1.0, 1.25, 0.9, laws[2]),
    engine(1.4, 1.4, 0.95, laws[3]),
    engine(300.0, 5.0 / 3.0, 0.9, laws[0]),
    engine(20.0, 1.02, 0.97, laws[3])};
}

void emit_engine()
{
  std::printf(
    "# source: Cosmos/Source/Propulsion/LiquidRocketEngine/FlightEngine.h\n");
  std::printf(
    "design_chamber_pressure\tthroat_area\texit_area\t"
    "characteristic_velocity\theat_capacity_ratio\t"
    "thrust_coefficient_efficiency\tmixture_ratio\tminimum_throttle\t"
    "maximum_throttle\tthrottle_time_constant\tcoefficient\tmach_exponent\t"
    "expansion_ratio\texit_mach_number\texit_pressure_ratio\t"
    "vacuum_thrust_coefficient\tmomentum_factor\tcritical_pressure_ratio\t"
    "separation_onset_pressure_ratio\n");
  for (const FlightEngineParameters<double>& parameters : engines())
  {
    const FlightEngine<double> e {make_flight_engine(parameters)};
    print_row({
      e.design_chamber_pressure,
      e.throat_area,
      e.exit_area,
      e.characteristic_velocity,
      e.heat_capacity_ratio,
      e.thrust_coefficient_efficiency,
      e.mixture_ratio,
      e.minimum_throttle,
      e.maximum_throttle,
      e.throttle_time_constant,
      e.separation_criterion.coefficient,
      e.separation_criterion.mach_exponent,
      e.expansion_ratio,
      e.exit_mach_number,
      e.exit_pressure_ratio,
      e.vacuum_thrust_coefficient,
      e.momentum_factor,
      e.critical_pressure_ratio,
      e.separation_onset_pressure_ratio});
  }
}

void emit_flight_engine()
{
  std::printf(
    "# source: Cosmos/Source/Propulsion/LiquidRocketEngine/FlightEngine.h\n");
  std::printf(
    "engine\tchamber_pressure\tambient_pressure\tthrust\tmass_flow\t"
    "exit_pressure\tseparated\tcommand_at_that_throttle\t"
    "rate_toward_that_command\n");
  const std::vector<FlightEngineParameters<double>> parameters {engines()};
  for (std::size_t i {0}; i < parameters.size(); ++i)
  {
    const FlightEngine<double> engine {make_flight_engine(parameters[i])};
    for (const auto& [chamber_pressure, ambient_pressure] :
      std::vector<std::pair<double, double>> {
        {0.0, 0.0}, {0.0, 101325.0}, {101325.0, 101325.0},
        {1.0e4, 0.0}, {3.0e7, 0.0}, {3.3e7, 26436.0}, {3.0e7, 101325.0},
        {1.9e7, 101325.0}, {8.0e6, 101325.0}, {2.0e6, 101325.0},
        {4.0e5, 101325.0}, {1.95e5, 101325.0}, {1.85e5, 101325.0},
        {1.7e5, 101325.0}, {1.2e5, 101325.0}, {101425.0, 101325.0},
        {2.0e4, 600.0}, {1.0e3, 600.0}, {3.0e7, 9.2e6}})
    {
      const EngineOutput<double> output {
        engine_output(engine, chamber_pressure, ambient_pressure)};
      const double command {commanded_chamber_pressure(
        engine,
        chamber_pressure / engine.design_chamber_pressure)};
      print_row({
        static_cast<double>(i),
        chamber_pressure,
        ambient_pressure,
        output.thrust,
        output.mass_flow,
        output.exit_pressure,
        output.separated ? 1.0 : 0.0,
        command,
        chamber_pressure_rate(engine, chamber_pressure, command)});
    }
  }
}

const std::vector<std::pair<std::string, std::function<void()>>> tables {
  {"performance", emit_performance},
  {"separation", emit_separation},
  {"contour", emit_contour},
  {"engine", emit_engine},
  {"flight_engine", emit_flight_engine}};

} // namespace

int main(int argument_count, char** arguments)
{
  const std::string name {argument_count == 2 ? arguments[1] : ""};
  for (const auto& [table, emit] : tables)
  {
    if (name == "list")
    {
      std::printf("%s\n", table.c_str());
    }
    else if (name == table)
    {
      emit();
      return 0;
    }
  }
  if (name != "list")
  {
    std::fprintf(stderr, "usage: %s list | <table>\n", arguments[0]);
    return 1;
  }
  return 0;
}
