//------------------------------------------------------------------------------
/// \file emit_cooling_golden.cpp
/// \brief Golden vectors of the cooling of a thrust chamber from the C++
///   reference (Cosmos/Source/Propulsion/LiquidRocketEngine/Cooling), for the
///   Rust twin (cosmos_propulsion::liquid_engine::cooling).
///
///   Cosmos/Rust/tools/emit_vehicle_golden.sh cooling          write the tables
///   Cosmos/Rust/tools/emit_vehicle_golden.sh cooling --check  compare them
///
/// functions  function, up to eight arguments, value
/// transport  temperature and 26 mole fractions, then the properties
/// bartz      gas and nozzle, place and wall, then correction and coefficient
/// channel    coolant and channel, then the flow and the coefficient
/// case       one march per row, its inputs and its totals
/// march      every station of those marches
///
/// All marches are in the chamber of chamber_of and bell_of below, cooled from
/// the injector to 0.2 m behind the throat of 0.05 m radius, scaled with it,
/// with 160 channels 1 mm wide, 1 mm + 0.03 r deep, under 1 mm of metal, sand
/// roughness 5 um. The gas is burnt_gas. A film leaves a slot at the second
/// corner of the contour; radiation is that of 40 % steam and 10 % carbon
/// dioxide.
///
/// Never regenerate these to make a failing Rust comparison pass (story 16).
//------------------------------------------------------------------------------
#include "Propulsion/LiquidRocketEngine/Cooling/AdiabaticWall.h"
#include "Propulsion/LiquidRocketEngine/Cooling/Bartz.h"
#include "Propulsion/LiquidRocketEngine/Cooling/ChannelFlow.h"
#include "Propulsion/LiquidRocketEngine/Cooling/CoolingJacket.h"
#include "Propulsion/LiquidRocketEngine/Cooling/FilmCooling.h"
#include "Propulsion/LiquidRocketEngine/Cooling/Fin.h"
#include "Propulsion/LiquidRocketEngine/Cooling/GasRadiation.h"
#include "Propulsion/LiquidRocketEngine/Cooling/GasSide.h"
#include "Propulsion/LiquidRocketEngine/Cooling/GasTransport.h"
#include "Propulsion/LiquidRocketEngine/Cooling/GasTransportData.h"
#include "Propulsion/LiquidRocketEngine/Cooling/RadiationCooling.h"
#include "Propulsion/LiquidRocketEngine/Cooling/WallConduction.h"
#include "Propulsion/LiquidRocketEngine/Cooling/WallProfile.h"
#include "Propulsion/LiquidRocketEngine/Propellants/Substances.h"

#include <cstddef>
#include <cstdio>
#include <functional>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

using namespace Propulsion::LiquidRocketEngine;
using namespace Propulsion::LiquidRocketEngine::Cooling;

using Thermochemistry::Species;
using Thermochemistry::SPECIES_COUNT;

namespace
{

constexpr std::size_t argument_columns {8};
constexpr double degree {std::numbers::pi / 180.0};
constexpr const char* source {
  "# source: Cosmos/Source/Propulsion/LiquidRocketEngine/Cooling\n"};

using Correlation = CoolantCorrelation<double>;

/// Named in the tables by their numbers here.
const std::vector<Correlation> correlations {
  Correlation::dittus_boelter(),
  Correlation::taylor(),
  Correlation::bishop(),
  Correlation::prescribed(8.0e4)};

void print_row(const std::vector<double>& values)
{
  const char* separator {""};
  for (const double value : values)
  {
    std::printf("%s%.17g", separator, value);
    separator = "\t";
  }
  std::printf("\n");
}

void function_row(
  const char* const name,
  std::vector<double> arguments,
  const double value)
{
  arguments.resize(argument_columns, 0.0);
  arguments.push_back(value);
  std::printf("%s\t", name);
  print_row(arguments);
}

NozzleGas<double> burnt_gas()
{
  return {3600.0, 1.0e7, 1800.0, 1.15, 1.05e-4, 2300.0, 0.63, 0.66};
}

void emit_functions()
{
  std::printf("%s", source);
  std::printf("function\tx0\tx1\tx2\tx3\tx4\tx5\tx6\tx7\tvalue\n");
  for (const double prandtl_number : {0.4, 0.63, 1.0})
  {
    function_row(
      "recovery_factor", {prandtl_number}, recovery_factor(prandtl_number));
  }
  for (const double gamma : {1.05, 1.15, 1.4})
  {
    for (const double mach : {0.0, 0.3, 1.0, 4.0})
    {
      function_row(
        "adiabatic_wall_temperature",
        {3600.0, gamma, mach, 0.87},
        adiabatic_wall_temperature(3600.0, gamma, mach, 0.87));
    }
  }
  for (const double coefficient : {1.0e-9, 1.0e4, 9.0e4, 2.0e6})
  {
    function_row(
      "fin_efficiency",
      {coefficient, 300.0, 1.0e-3, 4.0e-3},
      fin_efficiency(coefficient, 300.0, 1.0e-3, 4.0e-3));
  }
  for (const double temperature : {900.0, 2200.0, 3500.0})
  {
    for (const double steam : {0.0, 3.0e4, 4.0e6})
    {
      function_row(
        "gas_radiative_heat_flux",
        {temperature, steam, 1.0e6, 0.08},
        gas_radiative_heat_flux(temperature, steam, 1.0e6, 0.08));
    }
  }
  for (const double reynolds_number : {300.0, 2300.0, 4000.0, 1.0e5, 3.0e7})
  {
    for (const double roughness : {0.0, 1.0e-3, 0.05})
    {
      function_row(
        "churchill_friction_factor",
        {reynolds_number, roughness},
        churchill_friction_factor(reynolds_number, roughness));
    }
    function_row(
      "roughness_factor",
      {2.3, reynolds_number, 1.7},
      roughness_factor(2.3, reynolds_number, 1.7));
    function_row(
      "curvature_factor",
      {reynolds_number, 2.0e-3, 0.03},
      curvature_factor(reynolds_number, 2.0e-3, 0.03));
  }
  const WallConductivity<double> copper {grcop_84()};
  for (const double temperature : {60.0, 90.0, 123.4, 500.0, 1171.5, 1300.0})
  {
    function_row("grcop_84_at", {temperature}, copper.at(temperature));
    function_row(
      "grcop_84_conducted",
      {temperature, 700.0},
      copper.conducted(temperature, 700.0));
    function_row(
      "grcop_84_hot_side_temperature",
      {temperature, 7.0e4},
      copper.hot_side_temperature(temperature, 7.0e4));
  }
  for (const double gas_velocity : {30.0, 100.0, 260.0})
  {
    for (const double integral : {0.0, 1.0e3, 4.0e3, 2.0e4})
    {
      const FilmSlot<double> slot {
        8.0, 2.0e-3, 500.0, 3500.0, 40.0, 1.0e-6, gas_velocity};
      function_row(
        "film_adiabatic_wall_temperature",
        {8.0, 2.0e-3, 500.0, 3500.0, 40.0, 1.0e-6, gas_velocity, integral},
        slot.adiabatic_wall_temperature(3400.0, integral));
    }
  }
  for (const double coefficient : {5.0, 300.0, 4000.0})
  {
    for (const double surroundings : {0.0, 293.0, 1500.0})
    {
      function_row(
        "radiation_equilibrium_temperature",
        {coefficient, 2600.0, 0.85, 0.9, surroundings},
        radiation_equilibrium_temperature(
          [=](const double wall) { return coefficient * (2600.0 - wall); },
          2600.0,
          RadiatingWall<double> {0.85, 0.9, surroundings}));
    }
  }
}

void emit_transport()
{
  std::printf("%stemperature", source);
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    std::printf("\tx%d", j);
  }
  std::printf("\tdynamic_viscosity\tfrozen_thermal_conductivity\t"
    "covered_mole_fraction\n");
  using Mixture = std::vector<std::pair<Species, double>>;
  std::vector<Mixture> mixtures {
    // Burnt oxygen and methane, rounded.
    {{Species::Hydrogen, 0.11}, {Species::HydrogenAtom, 0.03},
      {Species::Oxygen, 0.03}, {Species::OxygenAtom, 0.02},
      {Species::Hydroxyl, 0.08}, {Species::Water, 0.49},
      {Species::CarbonMonoxide, 0.14}, {Species::CarbonDioxide, 0.0995},
      {Species::Hydroperoxyl, 0.0005}},
    // Rich.
    {{Species::Methane, 0.6}, {Species::Water, 0.2},
      {Species::Hydrogen, 0.15}, {Species::CarbonMonoxide, 0.05}},
    // Not normalized.
    {{Species::Nitrogen, 0.5}, {Species::Ammonia, 0.1}}};
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    if (TRANSPORT_FITS[j])
    {
      mixtures.push_back({{static_cast<Species>(j), 1.0}});
    }
  }
  for (const Mixture& mixture : mixtures)
  {
    double x[SPECIES_COUNT] {};
    for (const auto& [species, fraction] : mixture)
    {
      x[Thermochemistry::index(species)] = fraction;
    }
    for (const double temperature : {500.0, 999.0, 1000.0, 2400.0, 5000.0})
    {
      const GasTransport<double> found {
        gas_transport_properties(temperature, x)};
      std::vector<double> row {temperature};
      row.insert(row.end(), std::begin(x), std::end(x));
      row.insert(row.end(), {
        found.dynamic_viscosity,
        found.frozen_thermal_conductivity,
        found.covered_mole_fraction});
      print_row(row);
    }
  }
}

void emit_bartz()
{
  std::printf("%s", source);
  std::printf(
    "stagnation_temperature\tstagnation_pressure\tcharacteristic_velocity\t"
    "heat_capacity_ratio\tdynamic_viscosity\tfrozen_heat_capacity\t"
    "prandtl_number\tviscosity_exponent\tthroat_radius\t"
    "throat_curvature_radius\tmultiplier\tmach_number\tarea_ratio\t"
    "wall_temperature\tproperty_correction\tcoefficient\n");
  const std::vector<NozzleGas<double>> gases {
    burnt_gas(),
    {3300.0, 3.0e7, 2300.0, 1.2, 9.0e-5, 3900.0, 0.5, 0.0},
    {1000.0, 6.0e5, 1100.0, 1.4, 4.0e-5, 1100.0, 0.72, 0.7}};
  for (const NozzleGas<double>& gas : gases)
  {
    const BartzCorrelation<double> correlation {gas, 0.11, 0.08, 0.8};
    for (const auto& [mach, area_ratio] : {
      std::pair {0.2, 3.0}, {1.0, 1.0}, {3.1, 9.0}})
    {
      for (const double wall : {300.0, 800.0, 3000.0})
      {
        print_row({
          gas.stagnation_temperature, gas.stagnation_pressure,
          gas.characteristic_velocity, gas.heat_capacity_ratio,
          gas.dynamic_viscosity, gas.frozen_heat_capacity, gas.prandtl_number,
          gas.viscosity_exponent, 0.11, 0.08, 0.8, mach, area_ratio, wall,
          correlation.property_correction(mach, wall),
          correlation.coefficient(mach, area_ratio, wall)});
      }
    }
  }
}

/// Calls `visit` with the fluid of this name.
template <typename Visit>
void with_fluid(const std::string& name, Visit&& visit)
{
  if (name == "methane")
  {
    visit(Propellants::methane<double>());
  }
  else if (name == "parahydrogen")
  {
    visit(Propellants::parahydrogen<double>());
  }
  else
  {
    visit(Propellants::rocket_propellant_1<double>());
  }
}

void emit_channel()
{
  std::printf("%s", source);
  std::printf(
    "fluid\ttemperature\tpressure\tmass_flux\thydraulic_diameter\troughness\t"
    "correlation\twall_temperature\treynolds_number\tprandtl_number\t"
    "friction_factor\troughness_factor\tcoefficient\twall_may_boil\n");
  struct Point
  {
    const char* fluid;
    double temperature;
    double pressure;
    double wall_temperature;
  };
  const std::vector<Point> points {
    {"methane", 120.0, 2.5e7, 600.0}, {"methane", 150.0, 3.0e6, 170.0},
    {"methane", 150.0, 3.0e6, 185.0}, {"methane", 210.0, 7.0e6, 700.0},
    {"parahydrogen", 40.0, 2.0e7, 400.0},
    {"parahydrogen", 25.0, 5.0e5, 60.0},
    {"rocket_propellant_1", 300.0, 1.0e7, 450.0}};
  for (const Point& point : points)
  {
    with_fluid(point.fluid, [&](const auto& fluid)
    {
      const auto bulk = fluid.state(point.temperature, point.pressure);
      const ChannelFlow<double> flow {fluid, bulk, 2.0e4, 1.7e-3, 8.0e-6};
      for (std::size_t j {0}; j < correlations.size(); ++j)
      {
        std::printf("%s\t", point.fluid);
        print_row({
          point.temperature, point.pressure, 2.0e4, 1.7e-3, 8.0e-6,
          static_cast<double>(j), point.wall_temperature,
          flow.reynolds_number, flow.prandtl_number, flow.friction_factor,
          flow.roughness_factor,
          flow.coefficient(fluid, correlations[j], point.wall_temperature),
          wall_may_boil(fluid, bulk, point.wall_temperature) ? 1.0 : 0.0});
      }
    });
  }
}

struct Case
{
  const char* fluid;
  std::size_t correlation;
  FlowDirection direction;
  double throat_radius;
  std::size_t panels;
  /// W/(m K) of a metal without limits, or zero for GRCop-84.
  double conductivity;
  bool has_film;
  bool has_radiation;
  CoolantSupply<double> supply;
};

const std::vector<Case> cases {
  {"methane", 1, FlowDirection::Counterflow, 0.05, 4, 0.0, false, false,
    {9.5, 120.0, 2.5e7}},
  {"methane", 2, FlowDirection::CoFlow, 0.05, 4, 300.0, true, true,
    {7.0, 115.0, 1.2e7}},
  {"methane", 0, FlowDirection::Counterflow, 0.08, 3, 0.0, true, false,
    {24.0, 130.0, 4.0e7}},
  {"parahydrogen", 1, FlowDirection::Counterflow, 0.05, 4, 300.0, false, true,
    {3.0, 40.0, 2.5e7}},
  {"rocket_propellant_1", 3, FlowDirection::CoFlow, 0.05, 3, 350.0, false,
    false, {25.0, 298.0, 2.0e7}}};

ThrustChamber::ChamberGeometry<double> chamber_of(const double throat_radius)
{
  return {
    std::numbers::pi * throat_radius * throat_radius, 2.5, 30.0 * degree,
    2.0 * throat_radius};
}

Nozzle::BellContour<double> bell_of(const double throat_radius)
{
  return Nozzle::BellContour<double> {{
    throat_radius, 20.0, 0.8, 30.0 * degree, 9.0 * degree, 30.0 * degree, 1.5,
    0.382}};
}

JacketSolution<double> solve(const Case& march)
{
  const WallProfile<double> profile {WallProfile<double>::from_chamber(
    chamber_of(march.throat_radius),
    bell_of(march.throat_radius),
    4.0 * march.throat_radius,
    march.panels)};
  BartzGasSide<double> gas {
    profile,
    BartzCorrelation<double> {
      burnt_gas(), march.throat_radius, march.throat_radius, 1.0}};
  if (march.has_radiation)
  {
    gas = gas.with_radiation(profile, 0.4, 0.1);
  }
  if (march.has_film)
  {
    gas = gas.with_film(
      profile,
      {8.0, 2.0e-3, 500.0, 3500.0, 40.0, 1.0e-6, 250.0},
      march.panels);
  }
  std::vector<ChannelSection<double>> sections {};
  for (const double radius : profile.radii())
  {
    sections.push_back({1.0e-3, 0.03 * radius + 1.0e-3, 1.0e-3, 1.0});
  }
  const CoolingJacket<double> jacket {
    profile, sections, 160, 5.0e-6,
    march.conductivity == 0.0 ?
      grcop_84() :
      WallConductivity<double> {{
        {1.0, march.conductivity}, {4000.0, march.conductivity}}},
    correlations[march.correlation]};
  JacketSolution<double> solution {};
  with_fluid(march.fluid, [&](const auto& fluid)
  {
    solution = jacket.solve(gas, fluid, march.supply, march.direction);
  });
  return solution;
}

void emit_case()
{
  std::printf("%s", source);
  std::printf(
    "fluid\tcorrelation\tis_counterflow\tthroat_radius\tpanels\tconductivity\t"
    "has_film\thas_radiation\tmass_flow\ttemperature\tpressure\theat_load\t"
    "pressure_drop\n");
  for (const Case& march : cases)
  {
    const JacketSolution<double> solution {solve(march)};
    std::printf("%s\t", march.fluid);
    print_row({
      static_cast<double>(march.correlation),
      march.direction == FlowDirection::Counterflow ? 1.0 : 0.0,
      march.throat_radius,
      static_cast<double>(march.panels),
      march.conductivity,
      march.has_film ? 1.0 : 0.0,
      march.has_radiation ? 1.0 : 0.0,
      march.supply.mass_flow,
      march.supply.temperature,
      march.supply.pressure,
      solution.heat_load,
      solution.pressure_drop()});
  }
}

void emit_march()
{
  std::printf("%s", source);
  std::printf(
    "case\tstation\taxial_position\tradius\theat_flux\tgas_side_coefficient\t"
    "adiabatic_wall_temperature\tgas_pressure\tgas_side_wall_temperature\t"
    "coolant_side_wall_temperature\tbulk_temperature\tbulk_pressure\tdensity\t"
    "friction_factor\tcoolant_side_coefficient\tfin_efficiency\t"
    "total_enthalpy\theat_per_length\twall_may_boil\n");
  for (std::size_t i {0}; i < cases.size(); ++i)
  {
    const JacketSolution<double> solution {solve(cases[i])};
    for (std::size_t j {0}; j < solution.stations.size(); ++j)
    {
      const JacketStation<double>& station {solution.stations[j]};
      print_row({
        static_cast<double>(i), static_cast<double>(j),
        station.axial_position, station.radius, station.heat_flux,
        station.gas_side_coefficient, station.adiabatic_wall_temperature,
        station.gas_pressure, station.gas_side_wall_temperature,
        station.coolant_side_wall_temperature,
        station.coolant.bulk.temperature, station.coolant.bulk.pressure,
        station.coolant.bulk.density, station.coolant.friction_factor,
        station.coolant_side_coefficient, station.fin_efficiency,
        station.total_enthalpy, station.heat_per_length,
        station.wall_may_boil ? 1.0 : 0.0});
    }
  }
}

} // namespace

int main(const int argument_count, const char* const arguments[])
{
  const std::vector<std::pair<std::string, std::function<void()>>> tables {
    {"functions", emit_functions},
    {"transport", emit_transport},
    {"bartz", emit_bartz},
    {"channel", emit_channel},
    {"case", emit_case},
    {"march", emit_march}};
  const std::string wanted {argument_count > 1 ? arguments[1] : ""};
  if (wanted == "list")
  {
    for (const auto& table : tables)
    {
      std::printf("%s\n", table.first.c_str());
    }
    return 0;
  }
  for (const auto& [name, emit] : tables)
  {
    if (name == wanted)
    {
      emit();
      return 0;
    }
  }
  std::fprintf(stderr, "usage: emit list | <table>\n");
  return 1;
}
