//------------------------------------------------------------------------------
/// \file emit_feed_system_golden.cpp
/// \brief Golden vectors of tanks, pressurization, feed lines and pogo from the
///   C++ side (Cosmos/Source/Propulsion/LiquidRocketEngine/FeedSystem), for the
///   Rust twin (cosmos_propulsion::liquid_engine::feed_system).
///
///   Cosmos/Rust/tools/emit_vehicle_golden.sh feed_system          write
///   Cosmos/Rust/tools/emit_vehicle_golden.sh feed_system --check  compare
///
/// tank       function, the four measures of a tank, an argument, value
/// gas        gas, door to the state, its two arguments, the eight properties
/// ullage     one moment: heat transfer, state and streams, then what crosses
///            the surface and all rates
/// expulsion  run, time, then the state of tank and bottle
/// line       function, up to five arguments, value
/// transient  case, step, point, pressure, mass flow
/// pogo       the constants of a loop, then roots and boundaries
///
/// All coefficients, losses and pogo constants are invented to exercise the
/// equations. Never regenerate these to make a failing Rust comparison pass
/// (story 16).
//------------------------------------------------------------------------------
#include "Propulsion/LiquidRocketEngine/FeedSystem/Expulsion.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/FeedLine.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/LineDynamics.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/Pogo.h"
#include "Propulsion/LiquidRocketEngine/Propellants/Substances.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace Propulsion::LiquidRocketEngine::FeedSystem;

using Propulsion::LiquidRocketEngine::Propellants::ReferenceFluid;
using Propulsion::LiquidRocketEngine::Propellants::methane;
using Propulsion::LiquidRocketEngine::Propellants::oxygen;

namespace
{

using Fluid = ReferenceFluid<double>;
using Vapor = FluidVapor<double, Fluid>;
using Gas = CovolumeGas<double>;

constexpr double not_available {std::numeric_limits<double>::quiet_NaN()};

void source()
{
  std::printf(
    "# source: Cosmos/Source/Propulsion/LiquidRocketEngine/FeedSystem\n");
}

void numbers(const std::vector<double>& values)
{
  for (const double value : values)
  {
    std::printf("\t%.17g", value);
  }
  std::printf("\n");
}

void row(
  const char* const name,
  std::vector<double> arguments,
  const std::size_t columns,
  const double value)
{
  arguments.resize(columns, 0.0);
  arguments.push_back(value);
  std::printf("%s", name);
  numbers(arguments);
}

/// Repeats itself in every run.
class Uniform
{
  public:

    double between(const double low, const double high)
    {
      state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
      return low + (high - low) *
        (static_cast<double>(state_ >> 11) / 9007199254740992.0);
    }

    double decades(const double low, const double high)
    {
      return std::pow(10.0, between(low, high));
    }

  private:

    std::uint64_t state_ {31415926535ULL};
};

void emit_tank()
{
  source();
  std::printf("function\tradius\tlower\tbarrel\tupper\targument\tvalue\n");
  const std::vector<TankShape<double>> tanks {
    {4.5, 2.25, 20.0, 2.25},
    {4.5, -2.25, 14.0, 2.25},
    {4.5, 2.25, 14.0, -2.25},
    {4.5, -2.0, 4.5, -2.5},
    {1.0, 1.0, 0.0, 1.0},
    {1.0, 3.0, 0.5, 0.2},
    {0.8, 0.0, 1.0, 0.0},
    {2.0, 1.999, 1.0, 2.001}};
  for (const TankShape<double>& tank : tanks)
  {
    const auto tank_row = [&tank](
      const char* const name, const double argument, const double value)
    {
      row(
        name,
        {tank.radius(), tank.lower_dome_height(), tank.barrel_length(),
          tank.upper_dome_height(), argument},
        5,
        value);
    };
    tank_row("capacity", 0.0, tank.capacity());
    tank_row("wall_area", 0.0, tank.wall_area());
    tank_row("height", 0.0, tank.height());
    tank_row(
      "barrel_for_capacity",
      1.1 * tank.capacity(),
      TankShape<double>::with_capacity(
        1.1 * tank.capacity(),
        tank.radius(),
        tank.lower_dome_height(),
        tank.upper_dome_height()).barrel_length());
    for (const double share : {1.0e-6, 0.02, 0.1, 0.35, 0.6, 0.93, 0.999, 1.0})
    {
      const double level {share * tank.height()};
      const double volume {share * tank.capacity()};
      tank_row("volume_below", level, tank.volume_below(level));
      tank_row("free_surface_area", level, tank.free_surface_area(level));
      tank_row("wetted_wall_area", level, tank.wetted_wall_area(level));
      tank_row("level_at_volume", volume, tank.level_at_volume(volume));
      tank_row("level_under_gas", volume, tank.level_under_gas(volume));
    }
  }
}

template <typename AnyGas>
void emit_states(
  const char* const name,
  const AnyGas& gas,
  const std::vector<std::pair<double, double>>& states)
{
  for (const auto& [temperature, density] : states)
  {
    const auto state_row = [name](
      const char* const door,
      const double x0,
      const double x1,
      const GasState<double>& s)
    {
      std::printf("%s\t%s", name, door);
      numbers({x0, x1, s.temperature, s.density, s.pressure,
        s.specific_internal_energy, s.specific_enthalpy,
        s.isochoric_heat_capacity, s.thermal_pressure_coefficient,
        s.pressure_density_derivative});
    };
    const GasState<double> s {gas.state_at_density(temperature, density)};
    state_row("density", temperature, density, s);
    state_row(
      "pressure",
      temperature,
      s.pressure,
      gas.state_at_pressure(temperature, s.pressure));
    state_row(
      "enthalpy",
      s.specific_enthalpy,
      s.pressure,
      gas.state_at_enthalpy(s.specific_enthalpy, s.pressure));
  }
}

void emit_gas()
{
  source();
  std::printf("gas\tdoor\tx0\tx1\ttemperature\tdensity\tpressure\tenergy\t"
    "enthalpy\theat_capacity\tthermal\tpressure_slope\n");
  emit_states(
    "helium", Gas::helium(), {{80.0, 2.0}, {150.0, 40.0}, {300.0, 30.0}});
  const Fluid liquid_oxygen {oxygen<double>()};
  emit_states(
    "oxygen",
    Vapor {liquid_oxygen},
    {{110.0, 15.0}, {150.0, 13.0}, {300.0, 6.4}, {500.0, 80.0}});
  const Fluid liquid_methane {methane<double>()};
  emit_states(
    "methane",
    Vapor {liquid_methane},
    {{140.0, 8.0}, {200.0, 5.0}, {320.0, 3.0}});
}

void emit_ullage()
{
  source();
  std::printf("gas_to_wall\tgas_to_surface\tsurface_to_liquid\twall_capacity\t"
    "liquid_mass\tgas_temperature\tpressure\tvapor_pressure\twall_energy\t"
    "liquid_outflow\tvent_outflow\tspecies\tinflow\tinflow_enthalpy\t"
    "pressurant_mass\tvapor_mass\tliquid_level\tdry_wall\twall_temperature\t"
    "surface_temperature\theat_to_wall\theat_to_surface\theat_to_liquid\t"
    "condensation\trate_temperature\trate_pressurant\trate_vapor\trate_liquid\t"
    "rate_wall\trate_pressure\tflow_for_steady_pressure\tenergy\n");
  Uniform random {};
  const Fluid liquid_oxygen {oxygen<double>()};
  const Vapor vapor {liquid_oxygen};
  const Gas helium {Gas::helium()};
  for (int i {0}; i < 24; ++i)
  {
    const UllageHeatTransfer<double> transfer {
      i % 6 == 0 ? 0.0 : random.between(1.0, 60.0),
      i % 6 == 1 ? 0.0 : random.decades(-1.0, 2.0),
      i % 6 == 2 ? 0.0 : random.decades(1.0, 4.0),
      random.between(5.0e3, 5.0e4)};
    const PressurizedTank<double, Gas, Vapor> tank {
      TankShape<double> {4.5, i % 2 == 0 ? 2.0 : -2.0, 12.0, 2.5},
      StoredLiquid<double>::of(liquid_oxygen, 88.0, 6.0e5),
      transfer,
      helium,
      vapor};
    const double pressure {random.between(2.0e5, 6.0e5)};
    const double liquid_mass {random.between(1.0e4, 6.5e5)};
    const double temperature {random.between(125.0, 320.0)};
    const double vapor_pressure {
      i % 4 == 0 ? pressure : pressure * random.between(0.2, 0.9)};
    TankState<double> state {tank.initial_state(
      liquid_mass, temperature, pressure, vapor_pressure)};
    state.wall_excess_energy = random.between(0.0, 1.0e8);
    const bool foreign {i % 3 == 0};
    const TankFlows<double> flows {
      random.between(0.0, 3000.0),
      i % 5 == 0 ? random.between(0.0, 5.0) : 0.0,
      {foreign ? PressurantSpecies::Foreign :
          PressurantSpecies::PropellantVapor,
        random.between(0.0, 20.0),
        random.between(1.0e5, 3.0e5)}};
    const TankCondition<double> condition {tank.condition(state)};
    const UllageExchange<double> exchange {tank.exchange(state, condition)};
    const TankRates<double> rates {
      tank.rates(state, condition, exchange, flows)};
    std::printf("%.17g", transfer.gas_to_wall());
    numbers({transfer.gas_to_surface(), transfer.surface_to_liquid(),
      transfer.wall_heat_capacity(), liquid_mass, temperature, pressure,
      vapor_pressure, state.wall_excess_energy, flows.liquid_outflow,
      flows.vent_outflow, foreign ? 0.0 : 1.0, flows.pressurant.mass_flow,
      flows.pressurant.specific_enthalpy, state.pressurant_mass,
      state.vapor_mass, condition.liquid_level, condition.dry_wall_area,
      condition.wall_temperature, exchange.surface_temperature,
      exchange.heat_to_wall, exchange.heat_to_surface, exchange.heat_to_liquid,
      exchange.condensation, rates.state.gas_temperature,
      rates.state.pressurant_mass, rates.state.vapor_mass,
      rates.state.liquid_mass, rates.state.wall_excess_energy,
      rates.pressure_rate,
      tank.pressurant_flow_for(state, condition, exchange, flows, 0.0),
      tank.energy(state, condition)});
  }
}

template <typename AnyVapor>
void emit_run(
  const char* const name,
  const Expulsion<double, Gas, AnyVapor>& expulsion,
  const ExpulsionState<double>& start,
  const double outflow,
  const double vent)
{
  const double time_step {0.25};
  ExpulsionState<double> state {start};
  for (int i {0}; i <= 240; ++i)
  {
    if (i % 40 == 0)
    {
      std::printf("%s", name);
      numbers({i * time_step, state.tank.gas_temperature,
        state.tank.pressurant_mass, state.tank.vapor_mass,
        state.tank.liquid_mass, state.tank.wall_excess_energy,
        state.tank.liquid_excess_energy, state.bottle.mass,
        state.bottle.temperature, state.pressurant_supplied,
        state.ideal_pressurant, expulsion.tank().condition(state.tank).pressure
      });
    }
    state = expulsion.step(state, outflow, vent, time_step);
  }
}

void emit_expulsion()
{
  source();
  std::printf("run\ttime\tgas_temperature\tpressurant_mass\tvapor_mass\t"
    "liquid_mass\twall_energy\tliquid_energy\tbottle_mass\tbottle_temperature\t"
    "supplied\tideal\tpressure\n");
  using Supply = PressurantSupply<double>;
  const Gas helium {Gas::helium()};
  const TankShape<double> shape {2.0, 1.2, 6.0, 1.2};
  const Fluid liquid_oxygen {oxygen<double>()};
  const Vapor oxygen_vapor {liquid_oxygen};
  const Fluid liquid_methane {methane<double>()};
  const Vapor methane_vapor {liquid_methane};
  {
    const PressurizedTank<double, Gas, Vapor> tank {
      shape,
      StoredLiquid<double>::of(liquid_oxygen, 90.0, 5.0e5),
      {20.0, 5.0, 2000.0, 2.0e4},
      helium,
      oxygen_vapor};
    const Expulsion<double, Gas, Vapor> autogenous {
      tank,
      Supply::Autogenous {
        oxygen_vapor.state_at_pressure(300.0, 5.0e5).specific_enthalpy,
        {5.0e5, 0.5, 0.0}}};
    emit_run(
      "autogenous_oxygen",
      autogenous,
      autogenous.start(
        tank.initial_state(1.0e5, 150.0, 4.8e5, 4.8e5), std::nullopt),
      1200.0,
      0.0);
    const GasBottle<double> bottle {3.0, 80.0, 300.0};
    const Expulsion<double, Gas, Vapor> stored {
      tank, Supply::Stored {bottle, {5.0e5, 0.5, 5.0e5}}};
    emit_run(
      "helium_over_oxygen",
      stored,
      stored.start(
        tank.initial_state(1.0e5, 150.0, 5.0e5, 3.0e5),
        bottle.filled(helium, 300.0, 2.5e7)),
      1200.0,
      0.02);
  }
  {
    const PressurizedTank<double, Gas, Vapor> tank {
      shape,
      StoredLiquid<double>::of(liquid_methane, 112.0, 5.0e5),
      {15.0, 3.0, 1000.0, 2.0e4},
      helium,
      methane_vapor};
    const Expulsion<double, Gas, Vapor> autogenous {
      tank,
      Supply::Autogenous {
        methane_vapor.state_at_pressure(320.0, 4.0e5).specific_enthalpy,
        {4.0e5, 0.5, 0.0}}};
    emit_run(
      "autogenous_methane",
      autogenous,
      autogenous.start(
        tank.initial_state(3.6e4, 180.0, 4.0e5, 4.0e5), std::nullopt),
      400.0,
      0.0);
  }
  {
    const NoVapor<double> none {};
    const PressurizedTank<double, Gas, NoVapor<double>> tank {
      shape,
      {290.0, 810.0, 0.0},
      {10.0, 4.0, 700.0, 2.0e4},
      helium,
      none};
    const Expulsion<double, Gas, NoVapor<double>> blowdown {
      tank, Supply::None {}};
    emit_run(
      "blowdown",
      blowdown,
      blowdown.start(
        tank.initial_state(5.0e4, 300.0, 2.0e6, 0.0), std::nullopt),
      500.0,
      0.01);
  }
}

void emit_line()
{
  source();
  std::printf("function\tx0\tx1\tx2\tx3\tx4\tvalue\n");
  const auto line_row = [](
    const char* const name, std::vector<double> arguments, const double value)
  {
    row(name, std::move(arguments), 5, value);
  };
  for (const double roughness : {0.0, 1.0e-5, 1.0e-3, 0.04})
  {
    for (const double reynolds :
      {0.5, 100.0, 2000.0, 2800.0, 5000.0, 1.0e5, 3.0e7})
    {
      line_row(
        "friction",
        {reynolds, roughness},
        darcy_friction_factor(reynolds, roughness));
    }
  }
  const FeedLine<double> pipe {0.6, 25.0, 2.0e-5, 1.7, 22.0};
  const LineLiquid<double> liquid {1141.0, 1.95e-4, 9.94e4};
  for (const double flow : {-900.0, 0.0, 0.3, 700.0, 3000.0})
  {
    for (const double acceleration : {0.0, 9.80665, 35.0})
    {
      const LineFlow<double> moving {14.0, acceleration, flow, 250.0};
      const std::vector<double> arguments {14.0, acceleration, flow, 250.0};
      const PumpInletCondition<double> inlet {
        pipe.pump_inlet(liquid, 3.5e5, moving)};
      line_row("total_pressure", arguments, inlet.total_pressure);
      line_row("static_pressure", arguments, inlet.static_pressure);
      line_row("velocity", arguments, inlet.velocity);
      line_row("suction_head", arguments, inlet.net_positive_suction_head);
      line_row(
        "ullage_pressure",
        arguments,
        pipe.required_ullage_pressure(liquid, 6.0e5, moving));
    }
  }
  for (const double nu : {0.0, 0.3})
  {
    const PipeWall<double> wall {
      3.0e-3, 2.0e11, PipeRestraint<double>::Anchored {nu}};
    line_row("wave_speed", {3.0e-3, 2.0e11, nu, 0.6},
      wall.wave_speed(905.0, 1141.0, 0.6));
  }
  const LiquidLine<double> waves {25.0, 0.28, 1141.0, 700.0};
  line_row(
    "sudden_closure", {800.0}, waves.sudden_closure_pressure_rise(800.0));
  for (const double time : {0.0, 0.05, 0.0714, 0.0715, 0.3})
  {
    line_row("linear_closure", {800.0, time},
      waves.linear_closure_pressure_rise(800.0, time));
  }
  for (const double compliance : {0.0, 1.0e-7, 1.0e-5, 1.0e-3})
  {
    for (const std::size_t mode : {1U, 2U, 5U})
    {
      line_row("natural_frequency", {static_cast<double>(mode), compliance},
        waves.natural_frequency(mode, compliance));
    }
  }
  for (const double exponent : {1.0, 5.0 / 3.0})
  {
    line_row("stored_gas_volume", {3.0e7, 1.2e6, 5.0e5, 80.0, exponent},
      stored_gas_volume(3.0e7, 1.2e6, 5.0e5, 80.0, exponent));
  }
}

/// A valve that shuts linearly in 30 steps, then an orifice that opens.
void emit_transient()
{
  source();
  std::printf("case\tstep\tpoint\tpressure\tmass_flow\n");
  using Outlet = LineOutlet<double>;
  const FeedLine<double> pipe {0.4, 18.0, 3.0e-5, 2.0, 15.0};
  const LineLiquid<double> liquid {1141.0, 1.95e-4, 9.94e4};
  for (const bool orifice : {false, true})
  {
    LineTransient<double> line {LineTransient<double>::steady(
      pipe, liquid, 700.0, 6, 9.0e5, 20.0, 300.0)};
    for (int step {0}; step <= 90; ++step)
    {
      if (step % 15 == 0)
      {
        for (std::size_t i {0}; i < line.pressure().size(); ++i)
        {
          std::printf("%s\t%d\t%zu", orifice ? "orifice" : "valve", step, i);
          numbers({line.pressure()[i], line.mass_flow()[i]});
        }
      }
      const double inlet {9.0e5 + 200.0 * step};
      const double acceleration {20.0 + 0.05 * step};
      if (orifice)
      {
        line.step(inlet, acceleration, Outlet::Orifice {6.0e-3, 1.0e5});
      }
      else
      {
        line.step(inlet, acceleration, Outlet::MassFlow {
          std::max(150.0, 300.0 - 5.0 * step)});
      }
    }
  }
}

void emit_pogo()
{
  source();
  std::printf("frequency\tdamping\tmass\ttank_displacement\tpump_displacement\t"
    "thrust_displacement\tpressure_gain\tlength\tarea\tdensity\twave_speed\t"
    "resistance\tsegments\tcompliance\tflow_gain\taccumulator_compliance\t"
    "accumulator_inertance\taccumulator_resistance\tpump_gain\t"
    "engine_resistance\tinertance\tchamber_gain\tchamber_time\tthrust_gain\t"
    "unstable_roots\tgrowth_rate\troot_frequency\tneutral_damping\t"
    "neutral_frequency\tthrust_factor\n");
  Uniform random {};
  for (int i {0}; i < 40; ++i)
  {
    const StructuralMode<double> mode {
      random.between(20.0, 120.0), random.between(0.002, 0.05),
      random.between(3.0e5, 9.0e5), random.between(-1.5, 1.5),
      random.between(-1.5, 1.5), random.between(-1.5, 1.5),
      random.between(-2.0e4, 2.0e4)};
    const OscillatingLine<double> line {
      LiquidLine<double> {random.between(5.0, 30.0), random.between(0.1, 0.4),
        random.between(420.0, 1200.0), random.between(600.0, 1300.0)},
      random.between(0.0, 200.0),
      static_cast<std::size_t>(i % 5)};
    const CavitationDynamics<double> inlet {
      random.decades(-7.0, -5.0),
      // The largest makes the pump surge.
      i % 10 == 6 ? 0.05 : i % 3 == 0 ? random.decades(-6.0, -4.0) : 0.0};
    std::optional<Accumulator<double>> accumulator {};
    if (i % 2 == 1)
    {
      accumulator = Accumulator<double> {
        random.decades(-6.0, -4.0),
        random.between(0.0, 20.0),
        random.between(0.0, 500.0)};
    }
    const EngineResponse<double> engine {
      random.between(1.0, 2.0), random.between(2.0e3, 1.0e4),
      random.between(0.0, 80.0), random.between(1.0e3, 1.0e4),
      random.between(0.0, 4.0e-3),
      // Every fourth loop has more thrust than its structure can bear.
      random.between(0.2, 3.0) * (i % 4 == 2 ? 100.0 : 1.0)};
    std::vector<double> values {
      mode.damping_ratio, mode.modal_mass, mode.tank_outlet_displacement,
      mode.pump_displacement, mode.thrust_displacement, mode.tank_pressure_gain,
      line.line.length(), line.line.area(), line.line.density(),
      line.line.wave_speed(), line.resistance,
      static_cast<double>(line.segments), inlet.compliance,
      inlet.mass_flow_gain_factor,
      accumulator ? accumulator->compliance : 0.0,
      accumulator ? accumulator->inertance : 0.0,
      accumulator ? accumulator->resistance : 0.0,
      engine.pump_gain, engine.resistance, engine.discharge_inertance,
      engine.chamber_pressure_per_flow, engine.chamber_time_constant,
      engine.thrust_per_chamber_pressure};
    const PogoLoop<double> loop {mode, line, inlet, accumulator, engine};
    const std::optional<std::size_t> count {loop.unstable_root_count()};
    values.push_back(count ? static_cast<double>(*count) : not_available);
    const ClosedLoopMode<double> root {loop.structural_root()};
    values.push_back(root.growth_rate);
    values.push_back(root.angular_frequency);
    try
    {
      const NeutralDamping<double> neutral {loop.neutral_damping()};
      values.push_back(neutral.damping_ratio);
      values.push_back(neutral.angular_frequency);
    }
    catch (const FeedSystemError<double>::FeedSystemUnstable&)
    {
      values.push_back(not_available);
      values.push_back(not_available);
    }
    const std::optional<double> factor {loop.critical_thrust_factor()};
    values.push_back(factor ? *factor : not_available);
    std::printf("%.17g", mode.angular_frequency);
    numbers(values);
  }
}

const std::vector<std::pair<std::string, std::function<void()>>> tables {
  {"tank", emit_tank},
  {"gas", emit_gas},
  {"ullage", emit_ullage},
  {"expulsion", emit_expulsion},
  {"line", emit_line},
  {"transient", emit_transient},
  {"pogo", emit_pogo}};

} // namespace

int main(const int argument_count, char** arguments)
{
  const std::string wanted {argument_count > 1 ? arguments[1] : ""};
  for (const auto& [name, emit] : tables)
  {
    if (wanted == "list")
    {
      std::printf("%s\n", name.c_str());
    }
    else if (wanted == name)
    {
      emit();
      return 0;
    }
  }
  return wanted == "list" ? 0 : 1;
}
