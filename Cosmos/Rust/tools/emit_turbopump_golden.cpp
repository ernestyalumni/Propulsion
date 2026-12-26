//------------------------------------------------------------------------------
/// \file emit_turbopump_golden.cpp
/// \brief Golden vectors of the turbopump from the C++ reference
///   (Cosmos/Source/Propulsion/LiquidRocketEngine/Turbopump), for the Rust twin
///   (cosmos_propulsion::liquid_engine::turbopump).
///
///   Cosmos/Rust/tools/emit_vehicle_golden.sh turbopump          write tables
///   Cosmos/Rust/tools/emit_vehicle_golden.sh turbopump --check  compare them
///
/// functions  function, up to six arguments, value
/// impeller   impeller, operating point, exit flow
/// pump       shape, design point, operating point, state, line, its flow
/// stage      stage, velocity ratio, torque and ledger, runaway and best ratio
/// turbine    gas, stage, turbine, supply, speed, state
/// shaft      turbine, two pumps, rotor, supply, lines, speed, state, steady
///            speed
///
/// The inputs of the last five tables are drawn at random over the whole legal
/// domain, from a fixed seed, and are printed with the outputs.
///
/// Never regenerate these to make a failing Rust comparison pass (story 16).
//------------------------------------------------------------------------------
#include "Propulsion/LiquidRocketEngine/Turbopump/Impeller.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/Pump.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/Rotor.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/Similarity.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/Suction.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/Turbine.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/TurbineStage.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <numbers>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace Propulsion::LiquidRocketEngine::Turbopump;

namespace
{

constexpr std::size_t argument_columns {6};
constexpr double degree {std::numbers::pi / 180.0};

/// Uniform numbers. The engine is fixed by the C++ standard, and no
/// distribution of the library is used, so the inputs are the same everywhere.
class RandomNumbers
{
  public:

    explicit RandomNumbers(const std::uint64_t seed):
      engine_{seed}
    {}

    double between(const double lower, const double upper)
    {
      return lower + (upper - lower) *
        std::ldexp(static_cast<double>(engine_() >> 11), -53);
    }

  private:

    std::mt19937_64 engine_;
};

void header(const char* const columns)
{
  std::printf(
    "# source: Cosmos/Source/Propulsion/LiquidRocketEngine/Turbopump\n");
  std::printf("%s\n", columns);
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

void emit_similarity_functions()
{
  for (const auto& [rise, density] : std::vector<std::array<double, 2>>{
    {4657958.0, 71.0}, {2.76e7, 1141.0}, {6.0e7, 422.0}, {-3.0e5, 820.0}})
  {
    const double head {head_from_pressure_rise(rise, density)};
    function_row("head_from_pressure_rise", {rise, density}, head);
    function_row(
      "pressure_rise_from_head",
      {head, density},
      pressure_rise_from_head(head, density));
  }
  for (const auto& [speed, flow, head] : std::vector<std::array<double, 3>>{
    {3298.0, 0.0402, 5138.0}, {1319.2, 0.0126, 369.4}, {600.0, 1.6, 950.0}})
  {
    const double number {specific_speed(speed, flow, head)};
    function_row("specific_speed", {speed, flow, head}, number);
    function_row(
      "us_customary_specific_speed",
      {number},
      us_customary_specific_speed(number));
    const double tip_speed {impeller_tip_speed(head, 0.55)};
    function_row("impeller_tip_speed", {head, 0.55}, tip_speed);
    function_row(
      "head_coefficient", {head, 300.0}, head_coefficient(head, 300.0));
    function_row(
      "impeller_diameter",
      {tip_speed, speed},
      impeller_diameter(tip_speed, speed));
  }
  for (const auto& [head, limit] : std::vector<std::array<double, 2>>{
    {1.0, 5000.0}, {0.3, 0.1}, {0.3 * (1.0 + 1.0e-8), 0.1}, {2.1, 0.7},
    {23144.0, 7714.7}, {1.0e9, 1.0}, {1.0e9 + 1.0, 1.0}})
  {
    function_row(
      "stage_count",
      {head, limit},
      static_cast<double>(stage_count(head, limit)));
  }
}

void emit_suction_functions()
{
  for (const auto& [pressure, vapor_pressure, density] :
    std::vector<std::array<double, 3>>{
      {4.0e5, 9.9e4, 1141.0}, {2.5e5, 1.2e5, 70.8}, {1.0e5, 1.1e5, 422.0}})
  {
    const double head {
      net_positive_suction_head(pressure, vapor_pressure, density)};
    function_row(
      "net_positive_suction_head", {pressure, vapor_pressure, density}, head);
    for (const double capability : {9.4, 16.2, 23.5})
    {
      const double speed {cavitation_limited_speed(head, 0.35, capability)};
      function_row(
        "cavitation_limited_speed", {head, 0.35, capability}, speed);
      if (speed > 0.0)
      {
        function_row(
          "suction_specific_speed",
          {speed, 0.35, head},
          suction_specific_speed(speed, 0.35, head));
      }
      function_row(
        "required_net_positive_suction_head",
        {1450.0, 0.35, capability},
        required_net_positive_suction_head(1450.0, 0.35, capability));
    }
  }
  for (const double hub_ratio : {0.0, 0.3, 0.6})
  {
    for (const double coefficient : {0.006, 0.02, 0.3})
    {
      const Inducer<double> inducer {hub_ratio, coefficient};
      function_row(
        "best_flow_coefficient",
        {hub_ratio, coefficient},
        inducer.best_flow_coefficient());
      for (const double phi : {0.05, 0.1, 0.4})
      {
        function_row(
          "inducer_suction_specific_speed",
          {hub_ratio, coefficient, phi},
          inducer.suction_specific_speed(phi));
        function_row(
          "inlet_tip_diameter",
          {hub_ratio, coefficient, 0.35, 1450.0, phi},
          inducer.inlet_tip_diameter(0.35, 1450.0, phi));
      }
    }
  }
}

void emit_efficiency_functions()
{
  for (const std::size_t blades : {6u, 12u, 24u})
  {
    for (const double angle : {25.0 * degree, 1.0, std::numbers::pi / 2.0})
    {
      for (const double ratio : {0.0, 0.5, 0.72, 0.9, 0.99})
      {
        function_row(
          "slip_factor",
          {static_cast<double>(blades), angle, ratio},
          slip_factor(blades, angle, ratio));
      }
    }
  }
  for (const double number : {0.1, 0.27, 0.5, 0.799, 0.8, 1.83, 3.5})
  {
    function_row(
      "rotor_hydraulic_efficiency",
      {number},
      rotor_hydraulic_efficiency(number));
  }
}

void emit_power_functions()
{
  const PumpCharacteristic<double> generic {
    PumpCharacteristic<double>::generic_centrifugal()};
  function_row(
    "generic_shutoff_head_ratio", {}, generic.shutoff_head_ratio());
  function_row("generic_head_slope", {}, generic.head_slope());
  function_row(
    "generic_shutoff_torque_ratio", {}, generic.shutoff_torque_ratio());
  function_row(
    "pump_shaft_power",
    {3.6, 4657958.0, 71.0, 0.8},
    pump_shaft_power(3.6, 4657958.0, 71.0, 0.8));
  for (const double efficiency : {0.6, 0.85, 1.0})
  {
    const PumpedLiquid<double> methane {417.7, 3503.0, 3.571e-3, 115.0};
    function_row(
      "pump_temperature_rise",
      {2.0e7, efficiency, methane.density, methane.specific_heat,
        methane.thermal_expansion, methane.temperature},
      pump_temperature_rise(2.0e7, efficiency, methane));
  }
  for (const auto& [constant, gamma] : std::vector<std::array<double, 2>>{
    {4124.2, 1.4}, {504.0, 1.27}, {260.0, 1.08}})
  {
    const WorkingGas<double> gas {constant, gamma};
    function_row("specific_heat", {constant, gamma}, gas.specific_heat());
    for (const double ratio : {0.5, 1.0, 1.01, 1.4, 3.0, 20.0, 1.0e4})
    {
      function_row(
        "isentropic_enthalpy_drop",
        {constant, gamma, 900.0, ratio},
        gas.isentropic_enthalpy_drop(900.0, ratio));
      function_row(
        "spouting_velocity",
        {constant, gamma, 900.0, ratio},
        gas.spouting_velocity(900.0, ratio));
      const double power {turbine_power(gas, 12.0, 900.0, ratio, 0.7)};
      function_row(
        "turbine_power", {constant, gamma, 12.0, 900.0, ratio, 0.7}, power);
      function_row(
        "turbine_pressure_ratio",
        {constant, gamma, 12.0, 900.0, power, 0.7},
        turbine_pressure_ratio(gas, 12.0, 900.0, power, 0.7));
    }
  }
}

void emit_shaft_functions()
{
  function_row(
    "critical_speed", {2.0e8, 5.0}, critical_speed(2.0e8, 5.0));
  for (const double share : {0.5, 0.79, 0.81, 1.0, 1.19, 1.21})
  {
    function_row(
      "is_clear_of_critical_speed",
      {share * 5000.0, 5000.0},
      is_clear_of_critical_speed(share * 5000.0, 5000.0) ? 1.0 : 0.0);
  }
  for (const double absorbed : {0.0, 9.0e6, 1.1e7})
  {
    function_row(
      "power_balance_error",
      {1.0e7, absorbed},
      power_balance_error(1.0e7, absorbed).value());
  }
}

void emit_functions()
{
  header("function\tx0\tx1\tx2\tx3\tx4\tx5\tvalue");
  emit_similarity_functions();
  emit_suction_functions();
  emit_efficiency_functions();
  emit_power_functions();
  emit_shaft_functions();
}

void emit_impeller()
{
  header(
    "exit_radius\texit_flow_area\texit_blade_angle\tslip_factor\tspeed\t"
    "volumetric_flow\tinlet_swirl\tdensity\ttip_speed\tmeridional_velocity\t"
    "tangential_velocity\teuler_head\ttorque");
  RandomNumbers random {101};
  for (int i {0}; i < 60; ++i)
  {
    const double radius {random.between(0.02, 0.3)};
    const double area {random.between(1.0e-3, 2.0e-2)};
    const double angle {random.between(15.0, 90.0) * degree};
    const double slip {random.between(0.6, 1.0)};
    const double speed {random.between(0.0, 5000.0)};
    const double volumetric_flow {random.between(0.0, 0.5)};
    const double swirl {random.between(-2.0, 2.0)};
    const double density {random.between(60.0, 1500.0)};
    const ImpellerFlow<double> flow {
      Impeller<double>{radius, area, angle, slip}
        .flow(speed, volumetric_flow, swirl, density)};
    print_row({radius, area, angle, slip, speed, volumetric_flow, swirl,
      density, flow.tip_speed, flow.meridional_velocity,
      flow.tangential_velocity, flow.euler_head, flow.torque});
  }
}

/// A shape that dissipates at every flow for this efficiency.
std::array<double, 3> random_shape(
  RandomNumbers& random,
  const double efficiency)
{
  while (true)
  {
    const double shutoff_head {random.between(0.5, 2.0)};
    const double slope {random.between(-3.0, 0.95 - shutoff_head)};
    const double shutoff_torque {random.between(0.0, 2.0)};
    const PumpCharacteristic<double> shape {
      shutoff_head, slope, shutoff_torque};
    if (shape.minimum_dissipation(efficiency) >= 0.0)
    {
      return {shutoff_head, slope, shutoff_torque};
    }
  }
}

struct RandomPump
{
  std::array<double, 3> shape;
  PumpDesignPoint<double> design_point;
  double density;

  Pump<double> pump() const
  {
    return Pump<double>{
      design_point,
      PumpCharacteristic<double>{shape[0], shape[1], shape[2]}};
  }

  /// A line that asks for a share of the design rise at no flow and for the
  /// whole of it at the design flow.
  DischargeLine<double> line(const double static_share) const
  {
    const double rise {pressure_rise_from_head(design_point.head, density)};
    return DischargeLine<double>{
      density,
      static_share * rise,
      (1.0 - static_share) * rise /
        (design_point.volumetric_flow * design_point.volumetric_flow)};
  }
};

RandomPump random_pump(RandomNumbers& random)
{
  const double efficiency {random.between(0.3, 1.0)};
  return RandomPump{
    random_shape(random, efficiency),
    PumpDesignPoint<double>{
      random.between(500.0, 5000.0),
      random.between(0.01, 1.0),
      random.between(300.0, 2.0e4),
      efficiency},
    random.between(70.0, 1450.0)};
}

void emit_pump()
{
  header(
    "shutoff_head_ratio\thead_slope\tshutoff_torque_ratio\tdesign_speed\t"
    "design_flow\tdesign_head\tdesign_efficiency\tdensity\tspeed\t"
    "volumetric_flow\thead\tpressure_rise\ttorque\thydraulic_power\t"
    "shaft_power\tefficiency\tstatic_pressure_rise\tresistance\t"
    "flow_through\tpeak_head_flow_ratio\tminimum_dissipation\tdesign_torque");
  RandomNumbers random {202};
  for (int i {0}; i < 120; ++i)
  {
    const RandomPump at {random_pump(random)};
    const Pump<double> pump {at.pump()};
    const PumpDesignPoint<double>& design {at.design_point};
    // Every sixth pump stands still; a fourth of the flows is reversed.
    const double speed {
      i % 6 == 0 ? 0.0 : random.between(0.05, 1.5) * design.speed};
    const double flow {random.between(-0.5, 1.5) * design.volumetric_flow};
    const PumpState<double> state {pump.state(speed, flow, at.density)};
    const DischargeLine<double> line {at.line(random.between(-0.6, 0.9))};
    print_row({at.shape[0], at.shape[1], at.shape[2], design.speed,
      design.volumetric_flow, design.head, design.efficiency, at.density,
      speed, flow, state.head, state.pressure_rise, state.torque,
      state.hydraulic_power, state.shaft_power,
      state.efficiency().value_or(0.0), line.static_pressure_rise,
      line.resistance, pump.flow_through(speed, line),
      pump.characteristic().peak_head_flow_ratio(),
      pump.characteristic().minimum_dissipation(design.efficiency),
      pump.design_torque(at.density)});
  }
}

/// The six arguments of the constructor of a stage.
std::array<double, 6> random_stage(RandomNumbers& random)
{
  return {
    random.between(8.0, 40.0) * degree,
    random.between(10.0, 135.0) * degree,
    random.between(8.0, 60.0) * degree,
    random.between(0.0, 1.0) < 0.4 ? 0.0 : random.between(0.05, 0.8),
    random.between(0.8, 1.0),
    random.between(0.7, 1.0)};
}

TurbineStage<double> stage_of(const std::array<double, 6>& x)
{
  return TurbineStage<double>{x[0], x[1], x[2], x[3], x[4], x[5]};
}

void emit_stage()
{
  header(
    "nozzle_angle\tblade_inlet_angle\tblade_exit_angle\tdegree_of_reaction\t"
    "nozzle_velocity_coefficient\tblade_velocity_coefficient\t"
    "velocity_ratio\ttorque_coefficient\tdiagram_efficiency\tnozzle_loss\t"
    "incidence_loss\tblade_loss\tleaving_energy\trunaway_velocity_ratio\t"
    "best_velocity_ratio");
  RandomNumbers random {303};
  for (int i {0}; i < 120; ++i)
  {
    // A third of the stages comes from each constructor.
    std::array<double, 6> x {random_stage(random)};
    if (i % 3 != 0)
    {
      const TurbineStage<double> made {i % 3 == 1 ?
        TurbineStage<double>::impulse(
          x[0], random.between(0.2, 0.5), x[4], x[5]) :
        TurbineStage<double>::half_reaction(
          x[0], random.between(0.3, 0.9), x[4], x[5])};
      x = {x[0], made.blade_inlet_angle(), made.blade_exit_angle(),
        made.degree_of_reaction(), x[4], x[5]};
    }
    const TurbineStage<double> stage {stage_of(x)};
    const double velocity_ratio {
      random.between(0.0, 1.5) * stage.runaway_velocity_ratio()};
    const StageEnergy<double> energy {stage.energy(velocity_ratio)};
    print_row({x[0], x[1], x[2], x[3], x[4], x[5], velocity_ratio,
      stage.torque_coefficient(velocity_ratio), energy.work,
      energy.nozzle_loss, energy.incidence_loss, energy.blade_loss,
      energy.leaving_energy, stage.runaway_velocity_ratio(),
      stage.best_velocity_ratio()});
  }
}

void emit_turbine()
{
  header(
    "specific_gas_constant\theat_capacity_ratio\tnozzle_angle\t"
    "blade_inlet_angle\tblade_exit_angle\tdegree_of_reaction\t"
    "nozzle_velocity_coefficient\tblade_velocity_coefficient\tstage_count\t"
    "mean_radius\teffective_nozzle_area\tshaft_work_fraction\t"
    "inlet_pressure\tinlet_temperature\toutlet_pressure\tspeed\tmass_flow\t"
    "spouting_velocity\ttorque\tpower\texit_temperature\tefficiency\tchoked\t"
    "runaway_speed\tnozzle_area_for_the_flow");
  RandomNumbers random {404};
  for (int i {0}; i < 120; ++i)
  {
    const double constant {random.between(250.0, 4200.0)};
    const double gamma {random.between(1.05, 1.66)};
    const std::array<double, 6> x {random_stage(random)};
    const std::size_t stages {
      1 + static_cast<std::size_t>(random.between(0.0, 3.0))};
    const double radius {random.between(0.03, 0.4)};
    const double area {random.between(1.0e-4, 1.0e-2)};
    const double fraction {random.between(0.5, 1.0)};
    // From a pressure ratio of hardly one to a vacuum.
    const double inlet_pressure {random.between(1.0e6, 5.0e7)};
    const double part {random.between(0.0, 1.0)};
    const TurbineSupply<double> supply {
      inlet_pressure,
      random.between(200.0, 1100.0),
      i % 20 == 0 ? 0.0 : (1.0 - part * part) * inlet_pressure};
    const WorkingGas<double> gas {constant, gamma};
    const Turbine<double> turbine {
      gas, stage_of(x), stages, radius, area, fraction};
    const double runaway {turbine.runaway_speed(supply)};
    const double speed {
      i % 6 == 1 ? 0.0 : random.between(0.0, 1.3) * runaway};
    const TurbineState<double> state {turbine.state(speed, supply)};
    print_row({constant, gamma, x[0], x[1], x[2], x[3], x[4], x[5],
      static_cast<double>(stages), radius, area, fraction,
      supply.inlet_pressure, supply.inlet_temperature, supply.outlet_pressure,
      speed, state.mass_flow, state.spouting_velocity, state.torque,
      state.power, state.exit_temperature, state.efficiency,
      state.choked ? 1.0 : 0.0, runaway,
      turbine_nozzle_area(gas, stage_of(x), stages, state.mass_flow, supply)});
  }
}

void emit_shaft()
{
  header(
    "specific_gas_constant\theat_capacity_ratio\tnozzle_angle\t"
    "design_velocity_ratio\tnozzle_velocity_coefficient\t"
    "blade_velocity_coefficient\tstage_count\tmean_radius\t"
    "effective_nozzle_area\tshaft_work_fraction\t"
    "a1\ts1\tat1\tspeed1\tflow1\thead1\tefficiency1\tspeed_ratio1\t"
    "a2\ts2\tat2\tspeed2\tflow2\thead2\tefficiency2\tspeed_ratio2\t"
    "moment_of_inertia\tdrag_torque\t"
    "inlet_pressure\tinlet_temperature\toutlet_pressure\t"
    "density1\tstatic_pressure_rise1\tresistance1\t"
    "density2\tstatic_pressure_rise2\tresistance2\tspeed\t"
    "turbine_torque\tflow_1\tflow_2\tload_torque\tnet_torque\t"
    "angular_acceleration\tsteady_speed");
  RandomNumbers random {505};
  int rows {0};
  while (rows < 80)
  {
    const WorkingGas<double> gas {
      random.between(250.0, 4200.0), random.between(1.1, 1.45)};
    const double alpha {random.between(14.0, 25.0) * degree};
    const double design_ratio {random.between(0.3, 0.5)};
    const double phi_n {random.between(0.94, 0.99)};
    const double phi_b {random.between(0.8, 0.95)};
    const TurbineStage<double> stage {
      TurbineStage<double>::impulse(alpha, design_ratio, phi_n, phi_b)};
    const std::size_t stages {
      1 + static_cast<std::size_t>(random.between(0.0, 2.0))};
    const double fraction {random.between(0.8, 1.0)};
    const double inlet_pressure {random.between(2.0e6, 4.0e7)};
    const TurbineSupply<double> supply {
      inlet_pressure,
      random.between(200.0, 1000.0),
      inlet_pressure / random.between(1.2, 15.0)};

    // Two pumps, and a turbine that turns both at their design speeds.
    const std::array<RandomPump, 2> pumps {
      random_pump(random), random_pump(random)};
    const double design_speed {pumps[0].design_point.speed};
    const std::array<double, 2> gears {
      1.0, pumps[1].design_point.speed / design_speed};
    const std::array<DischargeLine<double>, 2> lines {
      pumps[0].line(random.between(-0.1, 0.8)),
      pumps[1].line(random.between(-0.1, 0.8))};
    double load {0.0};
    for (std::size_t i {0}; i < 2; ++i)
    {
      load += gears[i] * pumps[i].pump().design_torque(pumps[i].density);
    }
    const double radius {design_ratio / std::sqrt(static_cast<double>(stages)) *
      gas.spouting_velocity(
        supply.inlet_temperature, supply.pressure_ratio()) / design_speed};
    const Turbine<double> with_unit_area {
      gas, stage, stages, radius, 1.0, fraction};
    const double area {
      load / with_unit_area.state(design_speed, supply).torque};
    const double drag {random.between(0.0, 0.03) * load};
    const double inertia {random.between(0.05, 0.5) * load / design_speed};
    const Turbopump<double, 2> machine {
      Turbine<double>{gas, stage, stages, radius, area, fraction},
      {ShaftPump<double>{pumps[0].pump(), gears[0]},
        ShaftPump<double>{pumps[1].pump(), gears[1]}},
      Rotor<double>{inertia, drag}};
    if (!(machine.state(0.0, supply, lines).net_torque > 0.0))
    {
      continue;
    }
    const double speed {random.between(0.0, 1.3) * design_speed};
    const TurbopumpState<double, 2> state {
      machine.state(speed, supply, lines)};
    std::vector<double> row {gas.specific_gas_constant(),
      gas.heat_capacity_ratio(), alpha, design_ratio, phi_n, phi_b,
      static_cast<double>(stages), radius, area, fraction};
    for (std::size_t i {0}; i < 2; ++i)
    {
      const PumpDesignPoint<double>& design {pumps[i].design_point};
      row.insert(row.end(), {pumps[i].shape[0], pumps[i].shape[1],
        pumps[i].shape[2], design.speed, design.volumetric_flow, design.head,
        design.efficiency, gears[i]});
    }
    row.insert(row.end(), {inertia, drag, supply.inlet_pressure,
      supply.inlet_temperature, supply.outlet_pressure});
    for (const DischargeLine<double>& line : lines)
    {
      row.insert(row.end(),
        {line.density, line.static_pressure_rise, line.resistance});
    }
    row.insert(row.end(), {speed, state.turbine.torque,
      state.pumps[0].volumetric_flow, state.pumps[1].volumetric_flow,
      state.load_torque, state.net_torque, state.angular_acceleration,
      machine.steady_speed(supply, lines)});
    print_row(row);
    ++rows;
  }
}

} // namespace

int main(const int argument_count, char* arguments[])
{
  const std::vector<std::pair<std::string, std::function<void()>>> tables {
    {"functions", emit_functions},
    {"impeller", emit_impeller},
    {"pump", emit_pump},
    {"stage", emit_stage},
    {"turbine", emit_turbine},
    {"shaft", emit_shaft}};
  const std::string wanted {argument_count == 2 ? arguments[1] : ""};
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
  if (wanted != "list")
  {
    std::fprintf(stderr, "usage: emit_turbopump_golden list | <table>\n");
    return 1;
  }
  return 0;
}
