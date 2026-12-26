//------------------------------------------------------------------------------
/// \file emit_thermochemistry_golden.cpp
/// \brief Golden vectors of chemical equilibrium and rocket performance from
///   the C++ reference (Cosmos/Source/Propulsion/LiquidRocketEngine/
///   Thermochemistry), for the Rust twin
///   (cosmos_propulsion::liquid_engine::thermochemistry).
///
///   Cosmos/Rust/tools/emit_vehicle_golden.sh thermochemistry          write
///   Cosmos/Rust/tools/emit_vehicle_golden.sh thermochemistry --check  compare
///
/// species      T, j, cp/R, h/RT, s/R; j = 26 is graphite, and j = 27 is liquid
///              water with mu/RT alone
/// equilibrium  how the state is assigned (0 T, 1 h, 2 s), its value, p, the
///              phase (0 gas, 1 graphite allowed), the b_i; then the state
/// performance  fuel (0 CH4, 1 H2, 2 RP-1), O/F, p_c, the exit (0 area ratio,
///              1 pressure) and its value, chemistry, phase; then the point,
///              the throat pressure, exit temperature and Mach number
/// preburner    description (0 complete combustion, 1 diluted core), fuel, O/F,
///              core O/F, p, added enthalpy; then the state
///
/// Never regenerate these to make a failing Rust comparison pass (story 16).
//------------------------------------------------------------------------------
#include "Propulsion/LiquidRocketEngine/Thermochemistry/PerformanceMap.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Preburner.h"

#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>

using namespace Propulsion::LiquidRocketEngine::Thermochemistry;

namespace
{

using Assigned = AssignedState<double>;
using Stream = PropellantStream<double>;

constexpr int GRAPHITE {SPECIES_COUNT};
constexpr int LIQUID_WATER {SPECIES_COUNT + 1};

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

void print_source()
{
  std::printf("# source: Cosmos/Source/Propulsion/LiquidRocketEngine/"
    "Thermochemistry\n");
}

double number(const SolutionStatus status)
{
  return static_cast<double>(static_cast<int>(status));
}

Stream fuel_of(const int fuel)
{
  return fuel == 0 ? Stream::liquid_methane() :
    fuel == 1 ? Stream::liquid_hydrogen() : Stream::rp_1();
}

void emit_species(const ThermodynamicTable<double>& table)
{
  print_source();
  std::printf("temperature\tspecies\theat_capacity\tenthalpy\tentropy\n");
  // Both sides of every boundary: 373.15, 600, 1000 and 2000 K.
  for (const double temperature : {300.0, 373.15, 373.16, 600.0, 600.1, 1000.0,
    1000.1, 2000.0, 2000.1, 3500.0, 6000.0})
  {
    const TemperatureBasis<double> basis {
      TemperatureBasis<double>::at(temperature)};
    for (int j {0}; j <= GRAPHITE; ++j)
    {
      const StandardState<double> state {
        j == GRAPHITE ? table.graphite(basis) : table.standard_state(j, basis)};
      print_row({temperature, static_cast<double>(j), state.heat_capacity,
        state.enthalpy, state.entropy});
    }
    if (temperature <= 600.0)
    {
      print_row({temperature, static_cast<double>(LIQUID_WATER), 0.0,
        table.liquid_water_potential(basis), 0.0});
    }
  }
}

void emit_state(const GasState<double>& state)
{
  std::vector<double> row {number(state.status), state.temperature,
    state.molar_mass, state.specific_enthalpy, state.specific_entropy,
    state.frozen_heat_capacity, state.heat_capacity, state.thermal_expansion,
    state.compressibility, state.isentropic_exponent, state.speed_of_sound,
    state.density, state.composition.graphite_amount, state.graphite_activity,
    state.liquid_water_activity};
  row.insert(row.end(), state.element_potentials,
    state.element_potentials + ELEMENT_COUNT);
  row.insert(row.end(), state.composition.mole_fractions,
    state.composition.mole_fractions + SPECIES_COUNT);
  const char* separator {"\t"};
  for (const double value : row)
  {
    std::printf("%s%.17g", separator, value);
  }
  std::printf("\n");
}

void print_state_header()
{
  std::printf("status\ttemperature\tmolar_mass\tspecific_enthalpy\t"
    "specific_entropy\tfrozen_heat_capacity\theat_capacity\t"
    "thermal_expansion\tcompressibility\tisentropic_exponent\t"
    "speed_of_sound\tdensity\tgraphite_amount\tgraphite_activity\t"
    "liquid_water_activity");
  for (int i {0}; i < ELEMENT_COUNT; ++i)
  {
    std::printf("\tpi%d", i);
  }
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    std::printf("\tx%d", j);
  }
  std::printf("\n");
}

void equilibrium_row(
  const ThermodynamicTable<double>& table,
  const double (&amounts)[ELEMENT_COUNT],
  const Assigned& assigned,
  const double pressure,
  const CarbonPhase phase)
{
  std::printf("%d\t%.17g\t%.17g\t%d", static_cast<int>(assigned.quantity),
    assigned.value, pressure, phase == CarbonPhase::GasOnly ? 0 : 1);
  for (const double amount : amounts)
  {
    std::printf("\t%.17g", amount);
  }
  emit_state(equilibrium(table, amounts, assigned, pressure, phase,
    StartingPoint<double>::cold()));
}

void emit_equilibrium(const ThermodynamicTable<double>& table)
{
  print_source();
  std::printf(
    "assigned\tvalue\tpressure\tgraphite_allowed\tcarbon\thydrogen\toxygen\t"
    "nitrogen\t");
  print_state_header();
  const Stream nitrogen {Stream::from_formula({0.0, 0.0, 0.0, 2.0}, 0.0)};
  for (const int fuel : {0, 1, 2})
  {
    // Rich, a preburner's, exact stoichiometry for methane, lean.
    for (const double ratio : {0.1, 0.4, 3.0, 3.9892634920080843, 60.0})
    {
      const Stream burnt {
        Stream::mixed(Stream::liquid_oxygen(), fuel_of(fuel), ratio)};
      const Stream mixture {
        fuel == 1 ? Stream::mixed(nitrogen, burnt, 0.02) : burnt};
      int point {0};
      for (const double temperature : {310.0, 900.0, 2300.0, 4200.0})
      {
        const double pressure {++point % 2 == 0 ? 2.0e7 : 5.0e4};
        const CarbonPhase phase {fuel == 1 ? CarbonPhase::GasOnly :
          CarbonPhase::GraphiteAllowed};
        equilibrium_row(table, mixture.element_amounts,
          Assigned::temperature(temperature), pressure, phase);
        const GasState<double> state {equilibrium(table,
          mixture.element_amounts, Assigned::temperature(temperature), pressure,
          phase, StartingPoint<double>::cold())};
        equilibrium_row(table, mixture.element_amounts, point % 2 == 0 ?
          Assigned::specific_entropy(state.specific_entropy) :
          Assigned::specific_enthalpy(state.specific_enthalpy), pressure,
          phase);
      }
    }
  }
  // Supersaturated gas, a trace of nitrogen in hydrogen, and each refusal.
  const Stream rich {
    Stream::mixed(Stream::liquid_oxygen(), Stream::liquid_methane(), 0.4)};
  equilibrium_row(table, rich.element_amounts, Assigned::temperature(900.0),
    1.0e7, CarbonPhase::GasOnly);
  const double traces[ELEMENT_COUNT] {0.00012124233978239184,
    992.10129238972331, 2.1827523179915453e-05, 0.0014006094267411473};
  equilibrium_row(table, traces, Assigned::specific_entropy(203050.02150392634),
    1624.611191772552, CarbonPhase::GasOnly);
  equilibrium_row(table, rich.element_amounts, Assigned::temperature(250.0),
    1.0e7, CarbonPhase::GasOnly);
  equilibrium_row(table, rich.element_amounts,
    Assigned::specific_enthalpy(1.0e8), 1.0e7, CarbonPhase::GasOnly);
  equilibrium_row(table, rich.element_amounts,
    Assigned::temperature(900.0), -1.0e7, CarbonPhase::GasOnly);
  // Far more carbon than oxygen, a kilogram in all: no gas can hold it.
  const double soot[ELEMENT_COUNT] {80.0, 0.0,
    (1.0 - 80.0 * ATOMIC_MASSES[CARBON]) / ATOMIC_MASSES[OXYGEN], 0.0};
  equilibrium_row(table, soot, Assigned::temperature(900.0), 1.0e7,
    CarbonPhase::GasOnly);
}

void emit_performance(const ThermodynamicTable<double>& table)
{
  print_source();
  std::printf("fuel\tmixture_ratio\tchamber_pressure\texit_kind\texit_value\t"
    "chemistry\tgraphite_allowed\tstatus\tchamber_temperature\t"
    "chamber_molar_mass\tcharacteristic_velocity\tvacuum_exhaust_velocity\t"
    "area_ratio\texit_pressure\teffective_heat_capacity_ratio\t"
    "throat_pressure\texit_temperature\texit_mach\n");
  const auto row = [&table](const int fuel, const double ratio,
    const double pressure, const int kind, const double value,
    const int chemistry, const int graphite)
  {
    const EngineConcept<double> engine {
      Stream::liquid_oxygen(),
      fuel_of(fuel),
      kind == 0 ? NozzleExit<double>::area_ratio(value) :
        NozzleExit<double>::pressure(value),
      chemistry == 0 ? ExpansionChemistry::Shifting :
        chemistry == 1 ? ExpansionChemistry::FrozenFromChamber :
        ExpansionChemistry::FrozenFromThroat,
      graphite == 0 ? CarbonPhase::GasOnly : CarbonPhase::GraphiteAllowed};
    const PerformancePoint<double> point {
      performance_point(table, engine, ratio, pressure)};
    const RocketPerformance<double> flow {rocket_performance(table,
      Stream::blended(engine.oxidizer, engine.fuel, ratio), pressure,
      engine.nozzle_exit, engine.chemistry, engine.carbon_phase)};
    print_row({static_cast<double>(fuel), ratio, pressure,
      static_cast<double>(kind), value, static_cast<double>(chemistry),
      static_cast<double>(graphite), number(point.status),
      point.chamber_temperature, point.chamber_molar_mass,
      point.characteristic_velocity, point.vacuum_exhaust_velocity,
      point.area_ratio, point.exit_pressure,
      point.effective_heat_capacity_ratio, flow.throat.state.pressure,
      flow.exit.state.temperature, flow.exit.mach});
  };
  for (const int chemistry : {0, 1, 2})
  {
    for (const double pressure : {1.0e6, 1.0e7, 3.0e7})
    {
      for (const double ratio : {2.8, 3.6, 4.4})
      {
        row(0, ratio, pressure, 0, 40.0, chemistry, 0);
      }
      row(1, 6.0, pressure, 0, 69.0, chemistry, 0);
      row(2, 2.4, pressure, 0, 12.0, chemistry, 0);
      row(0, 3.4, pressure, 1, 0.01 * pressure, chemistry, 0);
    }
  }
  row(0, 3.6, 3.0e7, 0, 1.0, 0, 0);
  row(0, 3.6, 3.0e7, 0, 1.01, 0, 0);
  // The throat at the edge of the soot (note, section 6.2).
  row(0, 1.0145, 1.0e7, 0, 10.0, 0, 1);
  row(0, 0.5, 1.0e7, 0, 5.0, 0, 1);
  // A nozzle of no constant gamma, and each refusal.
  row(0, 3.6, 3.0e7, 0, 1.5, 0, 0);
  row(0, 0.3, 3.0e7, 0, 200.0, 0, 0);
  row(0, 3.6, 3.0e7, 0, 0.5, 0, 0);
  row(0, 3.6, 3.0e7, 1, 2.9e7, 0, 0);
  row(0, -1.0, 3.0e7, 0, 40.0, 0, 0);
}

void emit_preburner(const ThermodynamicTable<double>& table)
{
  print_source();
  std::printf("description\tfuel\tmixture_ratio\tcore_mixture_ratio\tpressure\t"
    "added_enthalpy\t");
  print_state_header();
  const auto row = [&table](const int description, const int fuel,
    const double ratio, const double core, const double pressure,
    const double added)
  {
    std::printf("%d\t%d\t%.17g\t%.17g\t%.17g\t%.17g", description, fuel, ratio,
      core, pressure, added);
    const Stream oxygen {Stream::liquid_oxygen()};
    const Stream supply {fuel_of(fuel).with_added_enthalpy(added)};
    const Species species {fuel == 1 ? Species::Hydrogen : Species::Methane};
    emit_state(description == 0 ?
      complete_combustion(
        table, Stream::mixed(oxygen, supply, ratio), species, pressure) :
      diluted_core(table, oxygen, supply, species, ratio, core, pressure));
  };
  for (const int description : {0, 1})
  {
    for (const double added : {0.0, 6.0e5})
    {
      for (const double ratio : {0.15, 0.3, 0.45})
      {
        row(description, 0, ratio, METHANE_CORE_MIXTURE_RATIO, 5.0e7, added);
      }
      row(description, 1, 0.8, 5.0, 4.0e7, added);
    }
    // Oxygen-rich; the core is then richer than the whole.
    row(description, 0, 55.0, METHANE_CORE_MIXTURE_RATIO, 5.0e7, 0.0);
    row(description, 2, 0.3, METHANE_CORE_MIXTURE_RATIO, 1.0e7, 0.0);
  }
  row(1, 0, 0.3, 1.0, 1.0e7, 0.0);
  row(0, 0, 0.01, 1.9, 1.0e7, 0.0);
}

} // namespace

int main(const int argument_count, const char* const* const arguments)
{
  const std::string table_name {argument_count > 1 ? arguments[1] : "list"};
  const ThermodynamicTable<double> table {
    ThermodynamicTable<double>::with_all_species()};
  if (table_name == "species")
  {
    emit_species(table);
  }
  else if (table_name == "equilibrium")
  {
    emit_equilibrium(table);
  }
  else if (table_name == "performance")
  {
    emit_performance(table);
  }
  else if (table_name == "preburner")
  {
    emit_preburner(table);
  }
  else if (table_name == "list")
  {
    std::printf("species\nequilibrium\nperformance\npreburner\n");
  }
  else
  {
    std::fprintf(stderr, "no table called %s\n", table_name.c_str());
    return 1;
  }
  return 0;
}
