//------------------------------------------------------------------------------
/// \file emit_propellants_golden.cpp
/// \brief Golden vectors of the propellant properties from the C++ reference
///   (Cosmos/Source/Propulsion/LiquidRocketEngine/Propellants), for the Rust
///   twin (cosmos_propulsion::liquid_engine::propellants).
///
///   Cosmos/Rust/tools/emit_vehicle_golden.sh propellants          write
///   Cosmos/Rust/tools/emit_vehicle_golden.sh propellants --check  compare
///
/// potentials  the residual function and its derivatives at T and density, the
///             ideal gas and the melting line
/// states      T, p, then the outcome and every property
/// saturation  T, then both phases, and the boiling point found from p
/// inversions  h or s, and p, then the outcome and the state
/// processes   an inlet, a pressure rise with losses, and heating after it
///
/// An outcome is the phase, `two_phase`, or the name of the error. After an
/// error the numbers are zero.
///
/// Never regenerate these to make a failing Rust comparison pass (story 16).
//------------------------------------------------------------------------------
#include "Propulsion/LiquidRocketEngine/Propellants/Process.h"
#include "Propulsion/LiquidRocketEngine/Propellants/Substances.h"

#include <cstddef>
#include <cstdio>
#include <initializer_list>
#include <optional>
#include <string>
#include <vector>

using namespace Propulsion::LiquidRocketEngine::Propellants;

namespace
{

using Error = PropellantError<double>;

const char* outcome_of(const Phase phase)
{
  switch (phase)
  {
    case Phase::Liquid:
      return "liquid";
    case Phase::Vapor:
      return "vapor";
    case Phase::Supercritical:
      return "supercritical";
  }
  return "";
}

/// Runs a calculation and names the error that it ends with, if any.
template <typename Calculation>
std::string outcome_of(const Calculation& calculation)
{
  try
  {
    return calculation();
  }
  catch (const Error::InvalidArgument&)
  {
    return "InvalidArgument";
  }
  catch (const Error::TemperatureOutOfRange&)
  {
    return "TemperatureOutOfRange";
  }
  catch (const Error::PressureOutOfRange&)
  {
    return "PressureOutOfRange";
  }
  catch (const Error::Solid&)
  {
    return "Solid";
  }
  catch (const Error::NearCriticalPoint&)
  {
    return "NearCriticalPoint";
  }
  catch (const Error::BelowVaporPressure&)
  {
    return "BelowVaporPressure";
  }
  catch (const Error::OutOfReach&)
  {
    return "OutOfReach";
  }
}

void print_numbers(const std::initializer_list<double> values)
{
  for (const double value : values)
  {
    std::printf("\t%.17g", value);
  }
}

void header(const char* const columns)
{
  std::printf(
    "# source: Cosmos/Source/Propulsion/LiquidRocketEngine/Propellants\n%s\n",
    columns);
}

/// Calls a function with the name of every fluid that has a vapor, and the
/// fluid.
template <typename Function>
void for_each_fluid(const Function& function)
{
  function("oxygen", oxygen());
  function("methane", methane());
  function("parahydrogen", parahydrogen());
  function("cubic_oxygen", cubic_oxygen());
  function("cubic_methane", cubic_methane());
  function("cubic_parahydrogen", cubic_parahydrogen());
}

void emit_potentials()
{
  header(
    "fluid\ttemperature\tmolar_density\tvalue\tdensity\tdensity_density\t"
    "temperature_slope\ttemperature_temperature\tdensity_temperature\t"
    "pressure\tideal_heat_capacity\tideal_enthalpy\tideal_entropy\t"
    "melting_pressure");
  for_each_fluid([](const char* const name, const auto& fluid)
  {
    const auto& residual {fluid.residual()};
    const double critical {residual.critical_temperature()};
    const double densest {residual.saturated_molar_densities(
      0.6 * critical).first};
    for (const double t : {0.45, 0.8, 1.0, 1.3, 3.0, 5.1})
    {
      for (const double d : {0.0, 0.02, 0.3, 0.7, 1.1})
      {
        const double temperature {t * critical};
        const double density {d * densest};
        const ResidualProducts<double> products {
          residual.products(temperature, density)};
        std::printf("%s", name);
        print_numbers({
          temperature,
          density,
          products.value,
          products.density,
          products.density_density,
          products.temperature,
          products.temperature_temperature,
          products.density_temperature,
          residual.pressure(temperature, density),
          fluid.ideal_gas().heat_capacity(temperature),
          fluid.ideal_gas().enthalpy(temperature),
          fluid.ideal_gas().entropy(temperature),
          fluid.melting_pressure(temperature)});
        std::printf("\n");
      }
    }
  });
}

template <typename Fluid>
void state_row(
  const char* const name,
  const Fluid& fluid,
  const double temperature,
  const double pressure)
{
  FluidState<double> state {};
  TransportProperties<double> transport {};
  const std::string outcome {outcome_of([&]
  {
    state = fluid.state(temperature, pressure);
    transport = fluid.transport_properties(state);
    return std::string {outcome_of(state.phase)};
  })};
  std::printf("%s\t%.17g\t%.17g\t%s", name, temperature, pressure,
    outcome.c_str());
  print_numbers({
    state.density,
    state.specific_internal_energy,
    state.specific_enthalpy,
    state.specific_entropy,
    state.isochoric_heat_capacity,
    state.isobaric_heat_capacity,
    state.speed_of_sound,
    state.pressure_density_derivative,
    state.pressure_temperature_derivative,
    transport.dynamic_viscosity,
    transport.thermal_conductivity});
  std::printf("\n");
}

void emit_states()
{
  header(
    "fluid\ttemperature\tpressure\toutcome\tdensity\tinternal_energy\t"
    "enthalpy\tentropy\tisochoric_heat_capacity\tisobaric_heat_capacity\t"
    "speed_of_sound\tpressure_density\tpressure_temperature\tviscosity\t"
    "conductivity");
  for_each_fluid([](const char* const name, const auto& fluid)
  {
    const double critical_temperature {
      fluid.residual().critical_temperature()};
    const double critical_pressure {fluid.residual().critical_pressure()};
    for (const double t :
      {0.35, 0.5, 0.7, 0.9, 0.99, 0.99995, 1.0, 1.02, 1.3, 2.0, 5.2})
    {
      for (const double p : {0.001, 0.2, 0.9, 1.0, 1.1, 4.0, 15.0})
      {
        state_row(name, fluid, t * critical_temperature, p * critical_pressure);
      }
    }
  });
  const CompressedLiquid<double> kerosene {rocket_propellant_1()};
  for (const double temperature : {240.0, 250.0, 298.15, 370.0, 440.0, 490.0})
  {
    for (const double pressure : {1.0e2, 3.0e4, 8.3e4, 5.0e6, 3.0e7, 1.0e8})
    {
      state_row("rocket_propellant_1", kerosene, temperature, pressure);
    }
  }
}

void emit_saturation()
{
  header(
    "fluid\ttemperature\tpressure\tliquid_density\tvapor_density\t"
    "liquid_enthalpy\tvapor_enthalpy\tliquid_entropy\tvapor_entropy\t"
    "temperature_from_pressure");
  for_each_fluid([](const char* const name, const auto& fluid)
  {
    const double lowest {fluid.limits().lowest_temperature};
    const double critical {fluid.residual().critical_temperature()};
    // 1 is the triple point, 0 the critical point
    for (const double share :
      {1.0, 0.9, 0.7, 0.5, 0.3, 0.1, 0.03, 0.01, 0.003, 0.0003})
    {
      const double temperature {
        share == 1.0 ? lowest : critical - share * (critical - lowest)};
      const Saturation<double> found {
        fluid.saturation_at_temperature(temperature)};
      std::printf("%s", name);
      print_numbers({
        temperature,
        found.pressure,
        found.liquid.density,
        found.vapor.density,
        found.liquid.specific_enthalpy,
        found.vapor.specific_enthalpy,
        found.liquid.specific_entropy,
        found.vapor.specific_entropy,
        // At the triple point the pressure itself is the lowest one.
        share == 1.0 ?
          temperature :
          fluid.saturation_at_pressure(found.pressure).temperature});
      std::printf("\n");
    }
  });
}

/// The state with an enthalpy or an entropy. The last column is the enthalpy at
/// the entropy without a look at the melting line.
template <typename Fluid>
void inversion_row(
  const char* const name,
  const Fluid& fluid,
  const bool from_enthalpy,
  const double target,
  const double pressure)
{
  std::optional<EquilibriumState<double>> state {};
  const std::string outcome {outcome_of([&]
  {
    state = from_enthalpy ?
      fluid.state_at_enthalpy(target, pressure) :
      fluid.state_at_entropy(target, pressure);
    return std::string {
      state->is_two_phase() ?
        "two_phase" :
        outcome_of(state->single_phase().phase)};
  })};
  double continued {0.0};
  if (!from_enthalpy)
  {
    outcome_of([&]
    {
      continued = fluid.isentropic_enthalpy(target, pressure);
      return std::string {};
    });
  }
  std::printf("%s\t%s\t%.17g\t%.17g\t%s", name,
    from_enthalpy ? "enthalpy" : "entropy", target, pressure, outcome.c_str());
  print_numbers({
    state ? state->temperature() : 0.0,
    state ? state->density() : 0.0,
    state ? state->specific_enthalpy() : 0.0,
    state ? state->specific_entropy() : 0.0,
    state ? state->vapor_quality().value_or(-1.0) : 0.0,
    continued});
  std::printf("\n");
}

void emit_inversions()
{
  header(
    "fluid\tproperty\ttarget\tpressure\toutcome\ttemperature\tdensity\t"
    "enthalpy\tentropy\tvapor_quality\tcontinued_enthalpy");
  for_each_fluid([](const char* const name, const auto& fluid)
  {
    const double critical {fluid.residual().critical_pressure()};
    const double lowest {fluid.limits().lowest_temperature};
    const FluidState<double> liquid {
      fluid.saturation_at_temperature(lowest).liquid};
    const FluidState<double> gas {fluid.state(
      fluid.limits().highest_temperature,
      0.1 * critical)};
    for (const double p : {1.0e-3, 0.03, 0.5, 0.95, 1.0, 1.2, 5.0, 15.0})
    {
      for (const double share :
        {-0.01, 0.002, 0.01, 0.05, 0.11, 0.17, 0.4, 0.9})
      {
        const auto between = [share](const double low, const double high)
        {
          return low + share * (high - low);
        };
        inversion_row(
          name,
          fluid,
          true,
          between(liquid.specific_enthalpy, gas.specific_enthalpy),
          p * critical);
        inversion_row(
          name,
          fluid,
          false,
          between(liquid.specific_entropy, gas.specific_entropy),
          p * critical);
      }
    }
  });
  const CompressedLiquid<double> kerosene {rocket_propellant_1()};
  for (const double pressure : {3.0e4, 8.3e4, 2.0e7, 1.0e8})
  {
    for (const double enthalpy : {-2.0e5, -5.0e4, 0.0, 1.5e5, 4.0e5, 7.0e5})
    {
      inversion_row(
        "rocket_propellant_1",
        kerosene,
        true,
        enthalpy,
        pressure);
      inversion_row(
        "rocket_propellant_1",
        kerosene,
        false,
        enthalpy / 350.0,
        pressure);
    }
  }
}

template <typename Fluid>
void process_row(
  const char* const name,
  const Fluid& fluid,
  const double temperature,
  const double inlet_pressure,
  const double outlet_pressure,
  const double efficiency,
  const double heat_taken_up)
{
  std::optional<Compression<double>> pump {};
  std::optional<EquilibriumState<double>> heated {};
  const std::string outcome {outcome_of([&]
  {
    pump = compress(
      fluid,
      fluid.state(temperature, inlet_pressure),
      outlet_pressure,
      efficiency);
    // a tenth of the pressure is lost in the channel
    heated = heat(
      fluid,
      pump->outlet,
      heat_taken_up,
      0.9 * outlet_pressure);
    return std::string {heated->is_two_phase() ? "two_phase" : "one_phase"};
  })};
  std::printf("%s", name);
  print_numbers({
    temperature,
    inlet_pressure,
    outlet_pressure,
    efficiency,
    heat_taken_up});
  std::printf("\t%s", outcome.c_str());
  print_numbers({
    pump ? pump->outlet.temperature() : 0.0,
    pump ? pump->enthalpy_rise : 0.0,
    pump ? pump->isentropic_enthalpy_rise : 0.0,
    heated ? heated->temperature() : 0.0,
    heated ? heated->density() : 0.0,
    heated ? heated->vapor_quality().value_or(-1.0) : 0.0});
  std::printf("\n");
}

void emit_processes()
{
  header(
    "fluid\ttemperature\tinlet_pressure\toutlet_pressure\tefficiency\theat\t"
    "outcome\toutlet_temperature\tenthalpy_rise\tisentropic_enthalpy_rise\t"
    "heated_temperature\theated_density\theated_vapor_quality");
  const auto pump = [](
    const char* const name,
    const auto& fluid,
    const double temperature,
    const double inlet_pressure,
    const double heat_taken_up)
  {
    for (const double outlet_pressure : {2.0e6, 2.0e7, 7.0e7})
    {
      for (const double efficiency : {1.0, 0.75, 0.4, 1.1})
      {
        process_row(
          name,
          fluid,
          temperature,
          inlet_pressure,
          outlet_pressure,
          efficiency,
          heat_taken_up);
      }
    }
  };
  pump("oxygen", oxygen(), 92.0, 4.0e5, 1.5e5);
  pump("methane", methane(), 112.0, 4.0e5, 1.2e6);
  pump("methane", methane(), 95.0, 6.0e5, 2.0e5);
  pump("parahydrogen", parahydrogen(), 21.0, 3.0e5, 3.0e6);
  pump("parahydrogen", parahydrogen(), 90.0, 3.0e5, 0.0);
  pump("cubic_oxygen", cubic_oxygen(), 92.0, 4.0e5, 1.5e5);
  pump("cubic_methane", cubic_methane(), 112.0, 4.0e5, 1.2e6);
  pump("cubic_parahydrogen", cubic_parahydrogen(), 21.0, 3.0e5, 3.0e6);
  pump("rocket_propellant_1", rocket_propellant_1(), 290.0, 3.0e5, 2.0e5);
}

struct Table
{
  const char* name;
  void (*emit)();
};

constexpr Table tables[] {
  {"potentials", emit_potentials},
  {"states", emit_states},
  {"saturation", emit_saturation},
  {"inversions", emit_inversions},
  {"processes", emit_processes}};

} // namespace

int main(const int count, const char* const* const arguments)
{
  const std::string wanted {count > 1 ? arguments[1] : ""};
  for (const Table& table : tables)
  {
    if (wanted == "list")
    {
      std::printf("%s\n", table.name);
    }
    else if (wanted == table.name)
    {
      table.emit();
      return 0;
    }
  }
  if (wanted == "list")
  {
    return 0;
  }
  std::fprintf(stderr, "usage: %s list | <table>\n", arguments[0]);
  return 1;
}
