//------------------------------------------------------------------------------
/// \file emit_cycle_golden.cpp
/// \brief Golden vectors of the engine cycles from the C++ reference
///   (Cosmos/Source/Propulsion/LiquidRocketEngine/Cycle), for the Rust twin
///   (cosmos_propulsion::liquid_engine::cycle).
///
///   Cosmos/Rust/tools/emit_vehicle_golden.sh cycle          write the tables
///   Cosmos/Rust/tools/emit_vehicle_golden.sh cycle --check  compare them
///
/// shaft       exponent, relief and loading, then the closed form
/// pump        propellant and duty, then what the pump does to a kilogram
/// turbine     burner and expansion, then both ends
/// balance     cycle and chamber pressure, then the balanced engine
/// limit       cycle and allowed discharge, then the highest chamber pressure
/// corner      full-flow engine, then its limit in and around a corner
/// influence   cycle and parameter, then the coefficients
/// raptor      engine and chemistry, then balance, size and flight engine
///
/// The engines are those of test_support.rs. A column that a cycle does not
/// have is 0.
///
/// Never regenerate these to make a failing Rust comparison pass (story 16).
//------------------------------------------------------------------------------
#include "Propulsion/LiquidRocketEngine/Cycle/Components.h"
#include "Propulsion/LiquidRocketEngine/Cycle/DesignBalance.h"
#include "Propulsion/LiquidRocketEngine/Cycle/Engine.h"
#include "Propulsion/LiquidRocketEngine/Cycle/FixedHardware.h"
#include "Propulsion/LiquidRocketEngine/Cycle/Flight.h"
#include "Propulsion/LiquidRocketEngine/Cycle/HighestPressure.h"
#include "Propulsion/LiquidRocketEngine/Cycle/PropellantFeed.h"
#include "Propulsion/LiquidRocketEngine/Cycle/RaptorClass.h"
#include "Propulsion/LiquidRocketEngine/Cycle/ShaftLimit.h"
#include "Propulsion/LiquidRocketEngine/Cycle/TurbineGas.h"
#include "Propulsion/LiquidRocketEngine/Propellants/Substances.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Species.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/Pump.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/TurbineStage.h"

#include <cstddef>
#include <cstdio>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace Propulsion::LiquidRocketEngine;
using namespace Propulsion::LiquidRocketEngine::Cycle;

using Thermochemistry::Species;

namespace
{

constexpr const char* source {
  "# source: Cosmos/Source/Propulsion/LiquidRocketEngine/Cycle\n"};

/// Far above any pump that was built, so that the limit of a cycle is seen and
/// not the end of the data.
constexpr double declared_pressure {4.0e8};

/// Named in the tables by their numbers here.
const std::vector<EngineCycle<double>> cycles {
  GasGenerator<double> {900.0, 15.0, 0.8, 4.0, 0.95},
  Expander<double> {900.0, 0.1},
  OxidizerRichStaged<double> {750.0},
  FuelRichStaged<double> {850.0},
  FullFlow<double> {750.0, 850.0}};

constexpr std::size_t expander_index {1};
constexpr std::size_t fuel_rich_index {3};

const Thermochemistry::ThermodynamicTable<double> table {
  Thermochemistry::ThermodynamicTable<double>::with_all_species()};
const auto oxygen = Propellants::oxygen<double>();
const auto methane = Propellants::methane<double>();
const auto hydrogen = Propellants::parahydrogen<double>();
const auto kerosene = Propellants::rocket_propellant_1<double>();

GasModel<double> gas_of(const Propellants::ReferenceFluid<double>& fluid)
{
  return GasModel<double> {
    EquilibriumBurner {},
    MainComponent<double> {fluid.residual(), declared_pressure}};
}

/// Oxygen and methane at their boiling points under 4 bar.
EngineSpecification<double> methane_engine(const EngineCycle<double>& cycle)
{
  using Loss = PressureLoss<double>;
  return EngineSpecification<double> {
    &table,
    PropellantFeed<double>::of_species(
      PropellantReference<double> {oxygen},
      Species::Oxygen,
      90.0,
      4.0e5).continued_to(declared_pressure),
    PropellantFeed<double>::of_species(
      PropellantReference<double> {methane},
      Species::Methane,
      111.0,
      4.0e5).continued_to(declared_pressure),
    3.6,
    cycle,
    Efficiencies<double> {0.78, 0.76, 0.6, 0.8, 0.79},
    PressureLosses<double> {
      Loss {0.02, 5.0e4},
      Loss::proportional(0.12),
      Loss::proportional(0.12),
      Loss::proportional(0.2),
      Loss::proportional(0.1),
      1.0},
    JacketHeat<double> {
      std::holds_alternative<Expander<double>>(cycle) ? 2.6e5 : 6.0e4,
      3.0e7},
    gas_of(oxygen),
    gas_of(methane),
    MainNozzle<double> {40.0, 0.98, 0.98}};
}

EngineSpecification<double> kerosene_engine(const EngineCycle<double>& cycle)
{
  EngineSpecification<double> engine {methane_engine(cycle)};
  engine.fuel = PropellantFeed<double> {
    PropellantReference<double> {kerosene},
    Thermochemistry::PropellantStream<double>::rp_1(),
    std::nullopt,
    293.15,
    4.0e5}.continued_to(declared_pressure);
  engine.mixture_ratio = 2.6;
  engine.jacket_heat = JacketHeat<double>::none();
  engine.fuel_rich_gas.main_component = std::nullopt;
  return engine;
}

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

void emit_shaft()
{
  std::printf("%s", source);
  std::printf(
    "exponent\trelief\tshare_of_largest_loading\tlargest_loading\t"
    "pressure_ratio_at_limit\tpressure_ratio\tsurplus_at_2\n");
  for (const double exponent : {0.1, 0.2, 0.25, 0.4})
  {
    for (const double relief : {-0.05, 0.0, 0.01, 0.15})
    {
      const ClosedShaft<double> shaft {exponent, relief};
      for (const double share : {0.3, 0.9, 0.9999})
      {
        const double loading {share * shaft.largest_loading()};
        print_row({
          exponent, relief, share, shaft.largest_loading(),
          shaft.pressure_ratio_at_limit(),
          shaft.pressure_ratio(loading).value(),
          shaft.surplus(loading, 2.0)});
      }
    }
  }
}

/// 0 oxygen, 1 methane, 2 hydrogen, 3 kerosene, each continued to 400 MPa.
void emit_pump()
{
  std::printf("%s", source);
  std::printf(
    "propellant\ttank_temperature\ttank_pressure\toutlet_pressure\t"
    "efficiency\ttank_enthalpy\ttank_density\tisentropic_work\tspecific_work\t"
    "mean_density\tsecond_pump_work\n");
  const auto feed_of =
    [](const std::size_t propellant, const double t, const double p)
    {
      using Feed = PropellantFeed<double>;
      using Reference = PropellantReference<double>;
      const Feed feeds[] {
        propellant == 0 ?
          Feed::of_species(Reference {oxygen}, Species::Oxygen, t, p) :
        propellant == 1 ?
          Feed::of_species(Reference {methane}, Species::Methane, t, p) :
        propellant == 2 ?
          Feed::of_species(Reference {hydrogen}, Species::Hydrogen, t, p) :
          Feed {
            Reference {kerosene},
            Thermochemistry::PropellantStream<double>::rp_1(),
            std::nullopt,
            t,
            p}};
      return feeds[0].continued_to(declared_pressure);
    };
  const std::vector<std::vector<double>> tanks {
    {0.0, 70.0, 4.0e5}, {0.0, 90.0, 4.0e5},
    {1.0, 95.0, 4.0e5}, {1.0, 111.0, 4.0e5},
    {2.0, 21.0, 3.0e5}, {3.0, 293.15, 4.0e5}};
  for (const std::vector<double>& tank : tanks)
  {
    const std::size_t propellant {static_cast<std::size_t>(tank[0])};
    const PropellantFeed<double> feed {feed_of(propellant, tank[1], tank[2])};
    for (const double outlet : {1.0e7, 4.0e7, 7.9e7, 1.1e8, 1.6e8})
    {
      const PumpDuty<double> pump {feed.pump(2.0, outlet, 0.7)};
      // Behind the first pump at 100 bar, where the data still hold.
      const PumpDuty<double> second {feed.second_pump(
        feed.tank_enthalpy() + feed.pump(2.0, 1.0e7, 0.7).specific_work,
        1.0e7,
        0.1,
        outlet + 5.0e6,
        0.6)};
      print_row({
        tank[0], tank[1], tank[2], outlet, 0.7, feed.tank_enthalpy(),
        feed.tank().density, pump.isentropic_work, pump.specific_work,
        pump.mean_density(), second.specific_work});
    }
  }
}

/// Oxygen and methane as gases at 298.15 K less 500 and 800 kJ/kg, about what
/// the cold liquids have. Main component: 0 none, 1 oxygen, 2 methane. A core
/// mixture ratio of 0 stands for equilibrium.
void emit_turbine()
{
  std::printf("%s", source);
  std::printf(
    "main_component\tcore_mixture_ratio\tmixture_ratio\tpressure\t"
    "outlet_pressure\tefficiency\ttemperature\tdensity\tspecific_enthalpy\t"
    "specific_entropy\tisentropic_exponent\toutlet_temperature\t"
    "outlet_density\toutlet_enthalpy\n");
  const EngineSpecification<double> engine {methane_engine(cycles.back())};
  const auto oxidizer = engine.oxidizer.datum().with_added_enthalpy(-5.0e5);
  const auto fuel = engine.fuel.datum().with_added_enthalpy(-8.0e5);
  struct Burner
  {
    double main_component;
    double core_mixture_ratio;
    double mixture_ratio;
  };
  for (const Burner& burner : {
    Burner {0.0, 0.0, 50.0}, Burner {1.0, 0.0, 50.0},
    Burner {1.0, 0.0, 35.0}, Burner {0.0, 0.0, 0.3},
    Burner {2.0, 0.0, 0.2}, Burner {2.0, 0.0, 0.3},
    Burner {2.0, 1.9, 0.4}})
  {
    GasModel<double> model {EquilibriumBurner {}, std::nullopt};
    if (burner.core_mixture_ratio > 0.0)
    {
      model.chemistry = DilutedCoreBurner<double> {burner.core_mixture_ratio};
    }
    if (burner.main_component > 0.0)
    {
      model.main_component = MainComponent<double> {
        (burner.main_component == 1.0 ? oxygen : methane).residual(),
        declared_pressure};
    }
    for (const double pressure : {5.0e6, 3.0e7, 9.0e7})
    {
      const BurnerGas<double> burnt {burn(
        table,
        model,
        oxidizer,
        fuel,
        std::optional<Species> {Species::Methane},
        burner.mixture_ratio,
        pressure,
        "burner")};
      const double outlet_pressure {0.5 * pressure};
      const GasPoint<double> outlet {
        burnt.gas.expand(burnt.state, outlet_pressure, 0.8)};
      print_row({
        burner.main_component, burner.core_mixture_ratio, burner.mixture_ratio,
        pressure, outlet_pressure, 0.8, burnt.state.temperature,
        burnt.state.density, burnt.state.specific_enthalpy,
        burnt.state.specific_entropy, burnt.state.isentropic_exponent,
        outlet.temperature, outlet.density, outlet.specific_enthalpy});
    }
  }
}

/// Mixture ratio, both pressures and both temperatures of a turbine, and its
/// power.
void append(
  std::vector<double>& row,
  const std::optional<TurbineDuty<double>>& turbine)
{
  if (!turbine)
  {
    row.insert(row.end(), 6, 0.0);
    return;
  }
  for (const double value : {
    turbine->mixture_ratio, turbine->inlet.pressure, turbine->outlet.pressure,
    turbine->inlet.temperature, turbine->outlet.temperature, turbine->power()})
  {
    row.push_back(value);
  }
}

constexpr const char* turbine_columns {
  "oxidizer_rich_ratio\toxidizer_rich_inlet\toxidizer_rich_outlet\t"
  "oxidizer_rich_temperature\toxidizer_rich_outlet_temperature\t"
  "oxidizer_rich_power\tfuel_rich_ratio\tfuel_rich_inlet\tfuel_rich_outlet\t"
  "fuel_rich_temperature\tfuel_rich_outlet_temperature\tfuel_rich_power\t"};

/// Fuel: 0 methane, 1 kerosene.
void emit_balance()
{
  std::printf("%s", source);
  std::printf(
    "fuel\tcycle\tchamber_pressure\toxidizer_discharge\tfuel_discharge\t"
    "kick_discharge\tgenerator_fraction\t%spump_power\tchamber_enthalpy\t"
    "chamber_temperature\tcharacteristic_velocity\tthroat_area\t"
    "vacuum_thrust\n",
    turbine_columns);
  struct Case
  {
    double fuel;
    std::size_t cycle;
    double chamber_pressure;
  };
  std::vector<Case> cases {};
  for (std::size_t cycle {0}; cycle < cycles.size(); ++cycle)
  {
    for (const double pressure : {3.0e6, 8.0e6, 1.6e7, 2.5e7, 3.4e7})
    {
      // With these parts an expander ends below 100 bar and the fuel-rich
      // staged engine at 275 bar.
      if ((cycle != expander_index || pressure < 1.0e7) &&
        (cycle != fuel_rich_index || pressure < 2.7e7))
      {
        cases.push_back({0.0, cycle, pressure});
      }
    }
  }
  for (const double pressure : {1.0e7, 2.5e7})
  {
    cases.push_back({1.0, 0, 0.4 * pressure});
    cases.push_back({1.0, 2, pressure});
  }
  for (const Case& wanted : cases)
  {
    const EngineCycle<double>& cycle {cycles[wanted.cycle]};
    const Engine<double> engine {
      wanted.fuel > 0.0 ? kerosene_engine(cycle) : methane_engine(cycle)};
    const EngineState<double> state {
      design_balance(engine, wanted.chamber_pressure)};
    const Performance<double> performance {engine.performance(state)};
    std::vector<double> row {
      wanted.fuel, static_cast<double>(wanted.cycle), wanted.chamber_pressure,
      state.point.oxidizer_discharge_pressure,
      state.point.fuel_discharge_pressure, state.point.kick_discharge_pressure,
      state.point.generator_fraction};
    append(row, state.oxidizer_rich);
    append(row, state.fuel_rich);
    for (const double value : {
      state.pump_power(), state.chamber.specific_enthalpy,
      performance.chamber_temperature, performance.characteristic_velocity,
      performance.throat_area, performance.vacuum_thrust})
    {
      row.push_back(value);
    }
    print_row(row);
  }
}

/// The allowed discharge pressure 0 stands for no limit. Drive: 0 none, that
/// is, a pump at its bound, 1 oxidizer-rich, 2 fuel-rich, 3 heated fuel.
void emit_limit()
{
  std::printf("%s", source);
  std::printf(
    "cycle\tallowed_discharge\tchamber_pressure\tdrive\toxidizer_discharge\t"
    "fuel_discharge\tkick_discharge\n");
  for (std::size_t cycle {expander_index}; cycle < cycles.size(); ++cycle)
  {
    const Engine<double> engine {methane_engine(cycles[cycle])};
    for (const double allowed : {0.0, 8.0e6, 3.0e7, 8.0e7})
    {
      const ChamberPressureLimit<double> limit {highest_chamber_pressure(
        engine,
        allowed > 0.0 ? std::optional<double> {allowed} : std::nullopt)};
      const double drive {
        limit.bound == Bound::PumpDischarge ? 0.0 :
        limit.drive == Drive::OxidizerRich ? 1.0 :
        limit.drive == Drive::FuelRich ? 2.0 : 3.0};
      print_row({
        static_cast<double>(cycle), allowed, limit.chamber_pressure, drive,
        limit.state.point.oxidizer_discharge_pressure,
        limit.state.point.fuel_discharge_pressure,
        limit.state.point.kick_discharge_pressure});
    }
  }
}

/// The engines on which the search for the limit stumbled once: with a maximum
/// where both burners have the same pressure, on both sides of that range, and
/// with corners that are no maximum. All five efficiencies are equal. Drive as
/// in the table limit.
void emit_corner()
{
  std::printf("%s", source);
  std::printf(
    "oxidizer_rich_temperature\tfuel_rich_temperature\tefficiency\t"
    "mixture_ratio\tchamber_pressure\tdrive\toxidizer_rich_inlet\t"
    "fuel_rich_inlet\n");
  const std::vector<std::vector<double>> engines {
    {699.0, 850.0, 0.5, 2.0}, {700.0, 850.0, 0.5, 2.0},
    {701.25, 850.0, 0.5, 2.0}, {704.0, 850.0, 0.5, 2.0},
    {450.0, 600.0, 0.5, 3.6}, {650.0, 850.0, 0.3, 3.6},
    {570.0, 600.0, 0.3, 3.6}, {817.0, 1000.0, 0.5, 3.6},
    {818.0, 1000.0, 0.5, 3.6}, {830.0, 1000.0, 0.4, 3.6}};
  for (const std::vector<double>& wanted : engines)
  {
    EngineSpecification<double> given {
      methane_engine(FullFlow<double> {wanted[0], wanted[1]})};
    const double e {wanted[2]};
    given.efficiencies = Efficiencies<double> {e, e, e, e, e};
    given.mixture_ratio = wanted[3];
    const ChamberPressureLimit<double> limit {
      highest_chamber_pressure(Engine<double> {given})};
    print_row({
      wanted[0], wanted[1], e, wanted[3], limit.chamber_pressure,
      limit.drive == Drive::OxidizerRich ? 1.0 : 2.0,
      limit.state.oxidizer_rich->inlet.pressure,
      limit.state.fuel_rich->inlet.pressure});
  }
}

/// All at a chamber pressure of 8 MPa, with one turbine stage of half reaction
/// and the generic centrifugal pump. The parameters have the numbers of the
/// enumeration.
void emit_influence()
{
  std::printf("%s", source);
  std::printf(
    "cycle\tparameter\tvacuum_thrust\tvacuum_specific_impulse\t"
    "chamber_pressure\tmixture_ratio\toxidizer_rich_temperature\t"
    "fuel_rich_temperature\n");
  const HardwareModel<double> model {
    Turbopump::TurbineStage<double>::half_reaction(0.35, 0.6, 0.95, 0.9),
    1,
    Turbopump::PumpCharacteristic<double>::generic_centrifugal()};
  for (std::size_t cycle {0}; cycle < cycles.size(); ++cycle)
  {
    const Engine<double> engine {methane_engine(cycles[cycle])};
    const FixedHardware<double> hardware {
      engine,
      design_balance(engine, 8.0e6),
      model};
    for (const Influence<double>& found : hardware.influence_coefficients())
    {
      print_row({
        static_cast<double>(cycle), static_cast<double>(found.parameter),
        found.vacuum_thrust, found.vacuum_specific_impulse,
        found.chamber_pressure, found.mixture_ratio,
        found.oxidizer_rich_temperature.value_or(0.0),
        found.fuel_rich_temperature.value_or(0.0)});
    }
  }
}

/// Engine: 0 RAPTOR_3, 1 RAPTOR_3_VACUUM, 2 RAPTOR_2. Core mixture ratio 0:
/// equilibrium in the fuel-rich burner.
void emit_raptor()
{
  std::printf("%s", source);
  std::printf(
    "engine\tcore_mixture_ratio\tmass_flow\toxidizer_discharge\t"
    "fuel_discharge\t%sthrust_coefficient_efficiency\tthroat_area\texit_area\t"
    "vacuum_thrust\tflight_characteristic_velocity\t"
    "flight_heat_capacity_ratio\tflight_thrust_coefficient_efficiency\t"
    "throttle_at_lowest_thrust\n",
    turbine_columns);
  const MethaneAndOxygen<double> materials {};
  const PublicEngine engines[] {RAPTOR_3, RAPTOR_3_VACUUM, RAPTOR_2};
  for (std::size_t k {0}; k < 3; ++k)
  {
    for (const double core : {0.0, 1.9})
    {
      const BurnerChemistry<double> chemistry {core > 0.0 ?
        BurnerChemistry<double> {DilutedCoreBurner<double> {core}} :
        BurnerChemistry<double> {EquilibriumBurner {}}};
      const BalancedEngine<double> engine {materials.balance(
        engines[k],
        Assumptions<double>::sourced(chemistry))};
      const Performance<double>& performance {engine.performance};
      const double throttle {performance.throttle_at_thrust_fraction(
        LOWEST_THRUST_FRACTION,
        engines[k].ambient_pressure)};
      const FlightEngine<double> flight {flight_engine(
        engine.state,
        performance,
        ThrottleBehavior<double> {
          throttle,
          1.0,
          0.2,
          Nozzle::SeparationCriterion<double>::stark()})};
      std::vector<double> row {
        static_cast<double>(k), core, performance.mass_flow,
        engine.state.point.oxidizer_discharge_pressure,
        engine.state.point.fuel_discharge_pressure};
      append(row, engine.state.oxidizer_rich);
      append(row, engine.state.fuel_rich);
      for (const double value : {
        engine.thrust_coefficient_efficiency, performance.throat_area,
        performance.exit_area, performance.vacuum_thrust,
        flight.characteristic_velocity, flight.heat_capacity_ratio,
        flight.thrust_coefficient_efficiency, throttle})
      {
        row.push_back(value);
      }
      print_row(row);
    }
  }
}

} // namespace

int main(const int argument_count, const char* const arguments[])
{
  const std::vector<std::pair<std::string, std::function<void()>>> tables {
    {"shaft", emit_shaft},
    {"pump", emit_pump},
    {"turbine", emit_turbine},
    {"balance", emit_balance},
    {"limit", emit_limit},
    {"corner", emit_corner},
    {"influence", emit_influence},
    {"raptor", emit_raptor}};
  const std::string wanted {argument_count > 1 ? arguments[1] : ""};
  if (wanted == "list")
  {
    for (const auto& known : tables)
    {
      std::printf("%s\n", known.first.c_str());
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
