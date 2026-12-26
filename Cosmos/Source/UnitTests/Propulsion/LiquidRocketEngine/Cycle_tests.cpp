//------------------------------------------------------------------------------
/// \file Cycle_tests.cpp
/// \brief Engine cycles against the physics they stand for.
///
/// Derivation: documents/derivations/EngineCycles.md; an equation number in
/// parentheses is one of that note. The Rust twin tests the balance by its
/// residuals, its limits and an independent program. The questions here are
/// others. The pressures behind the pumps are written down again from the table
/// of section 6 and the balance is found by eliminating one unknown after the
/// other, without Newton's method. The highest chamber pressure is where the
/// largest surplus of a turbine changes its sign. Pumps and turbines are taken
/// apart into many small ones, and their work is integrated from v dp.
//------------------------------------------------------------------------------
#include "Numerical/RootFinding/BracketedRoot.h"
#include "Propulsion/LiquidRocketEngine/Cycle/Components.h"
#include "Propulsion/LiquidRocketEngine/Cycle/CycleError.h"
#include "Propulsion/LiquidRocketEngine/Cycle/DesignBalance.h"
#include "Propulsion/LiquidRocketEngine/Cycle/Engine.h"
#include "Propulsion/LiquidRocketEngine/Cycle/FixedHardware.h"
#include "Propulsion/LiquidRocketEngine/Cycle/Flight.h"
#include "Propulsion/LiquidRocketEngine/Cycle/HighestPressure.h"
#include "Propulsion/LiquidRocketEngine/Cycle/Network.h"
#include "Propulsion/LiquidRocketEngine/Cycle/PropellantFeed.h"
#include "Propulsion/LiquidRocketEngine/Cycle/RaptorClass.h"
#include "Propulsion/LiquidRocketEngine/Cycle/ShaftLimit.h"
#include "Propulsion/LiquidRocketEngine/Cycle/TurbineGas.h"
#include "Propulsion/LiquidRocketEngine/FlightEngine.h"
#include "Propulsion/LiquidRocketEngine/Propellants/Substances.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Species.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <gtest/gtest.h>
#include <limits>
#include <numbers>
#include <optional>
#include <vector>

using namespace Propulsion::LiquidRocketEngine;
using namespace Propulsion::LiquidRocketEngine::Cycle;

using Thermochemistry::Species;
using Error = CycleError<double>;

namespace
{

constexpr double declared_pressure {4.0e8};
constexpr double chamber_pressures[] {3.0e6, 1.2e7, 2.2e7};

void expect_near_relative(
  const double found,
  const double expected,
  const double tolerance)
{
  EXPECT_NEAR(found / expected, 1.0, tolerance) << found << " " << expected;
}

/// The single root of a function between two pressures or mixture ratios.
double root(
  const std::function<double(double)>& function,
  const double low,
  const double high)
{
  return Numerical::RootFinding::brent_root(
    function,
    low,
    high,
    1.0e-13 * high,
    200);
}

/// The place of the largest value of a function with one maximum.
double place_of_maximum(
  const std::function<double(double)>& function,
  double low,
  double high)
{
  for (int k {0}; k < 60; ++k)
  {
    const double third {(high - low) / 3.0};
    if (function(low + third) < function(high - third))
    {
      low += third;
    }
    else
    {
      high -= third;
    }
  }
  return 0.5 * (low + high);
}

const OxidizerRichStaged<double> oxidizer_rich {760.0};
const FuelRichStaged<double> fuel_rich {880.0};
const FullFlow<double> full_flow {760.0, 880.0};
const Expander<double> expander {900.0, 0.15};
const GasGenerator<double> gas_generator {950.0, 12.0, 0.9, 5.0, 0.93};

/// Oxygen, methane and hydrogen with a table of gases. The engines made from it
/// refer to it.
class EngineCycles : public ::testing::Test
{
  protected:

    using Specification = EngineSpecification<double>;

    static GasModel<double> gas_of(
      const Propellants::ReferenceFluid<double>& fluid)
    {
      return GasModel<double> {
        EquilibriumBurner {},
        MainComponent<double> {fluid.residual(), declared_pressure}};
    }

    PropellantFeed<double> oxygen_feed() const
    {
      return PropellantFeed<double>::of_species(
        PropellantReference<double> {oxygen},
        Species::Oxygen,
        80.0,
        3.0e5).continued_to(declared_pressure);
    }

    PropellantFeed<double> methane_feed() const
    {
      return PropellantFeed<double>::of_species(
        PropellantReference<double> {methane},
        Species::Methane,
        100.0,
        5.0e5).continued_to(declared_pressure);
    }

    /// Every loss has another value, so that none can stand for another.
    Specification methane_engine(const EngineCycle<double>& cycle) const
    {
      using Loss = PressureLoss<double>;
      const bool is_expander {std::holds_alternative<Expander<double>>(cycle)};
      return Specification {
        &table,
        oxygen_feed(),
        methane_feed(),
        3.4,
        cycle,
        Efficiencies<double> {0.75, 0.70, 0.55, 0.80, 0.77},
        PressureLosses<double> {
          Loss {0.01, 8.0e4},
          Loss {0.13, 2.0e5},
          Loss::proportional(0.17),
          Loss::proportional(0.22),
          Loss {0.11, 3.0e4},
          0.99},
        JacketHeat<double> {is_expander ? 2.8e5 : 7.0e4, 2.0e7},
        gas_of(oxygen),
        gas_of(methane),
        MainNozzle<double> {35.0, 0.97, 0.98}};
    }

    std::vector<EngineCycle<double>> pumped_cycles() const
    {
      return {gas_generator, expander, oxidizer_rich, fuel_rich, full_flow};
    }

    const Thermochemistry::ThermodynamicTable<double> table {
      Thermochemistry::ThermodynamicTable<double>::with_all_species()};
    const Propellants::ReferenceFluid<double> oxygen {
      Propellants::oxygen<double>()};
    const Propellants::ReferenceFluid<double> methane {
      Propellants::methane<double>()};
};

/// Section 6 of the note by elimination: the mixture ratio of a burner from its
/// temperature at given pressures, then the pressure from the shaft.
class Elimination
{
  public:

    Elimination(
      const Engine<double>& engine,
      const double chamber_pressure
      ):
      engine_{engine},
      losses_{engine.specification().pressure_losses},
      chamber_pressure_{chamber_pressure},
      face_{losses_.face_pressure_ratio * chamber_pressure},
      turbine_outlet_{before(losses_.gas_injector, face_)}
    {}

    double turbine_outlet() const
    {
      return turbine_outlet_;
    }

    /// The staged engine whose burner has the pressure `p`, at its temperature.
    EngineState<double> staged(const double p) const
    {
      const bool is_oxidizer_rich {
        engine_.has<OxidizerRichStaged<double>>()};
      const double to_burner {before(
        losses_.line,
        before(losses_.preburner_injector, p))};
      const double through_jacket {before(
        losses_.line,
        before(losses_.jacket, before(losses_.preburner_injector, p)))};
      const double liquid {before(losses_.liquid_injector, face_)};
      OperatingPoint<double> point {start()};
      point.kick_discharge_pressure = to_burner;
      point.oxidizer_discharge_pressure =
        is_oxidizer_rich ? to_burner : before(losses_.line, liquid);
      point.fuel_discharge_pressure = is_oxidizer_rich ?
        before(losses_.line, before(losses_.jacket, liquid)) :
        through_jacket;
      std::optional<TurbinePoint<double>>& turbine {
        is_oxidizer_rich ? point.oxidizer_rich : point.fuel_rich};
      const double limit {is_oxidizer_rich ?
        oxidizer_rich.gas_temperature : fuel_rich.gas_temperature};
      const double ratio {root(
        [&](const double r)
        {
          turbine = TurbinePoint<double> {r, p, turbine_outlet_};
          return engine_.evaluate(point).turbines()[0].inlet.temperature -
            limit;
        },
        is_oxidizer_rich ? 30.0 : 0.1,
        is_oxidizer_rich ? 80.0 : 0.6)};
      turbine = TurbinePoint<double> {ratio, p, turbine_outlet_};
      return engine_.evaluate(point);
    }

    /// The full-flow engine, one shaft and one burner after the other until
    /// nothing changes.
    EngineState<double> full_flow_balance() const
    {
      double rich {60.0};
      double lean {0.25};
      double p_rich {1.2 * turbine_outlet_};
      double p_lean {1.2 * turbine_outlet_};
      for (int k {0}; k < 60; ++k)
      {
        const double before_rich {p_rich};
        const double before_lean {p_lean};
        rich = root(
          [&](const double r)
          {
            return full(r, lean, p_rich, p_lean)
              .oxidizer_rich->inlet.temperature / 760.0 - 1.0;
          },
          30.0,
          80.0);
        lean = root(
          [&](const double r)
          {
            return full(rich, r, p_rich, p_lean)
              .fuel_rich->inlet.temperature / 880.0 - 1.0;
          },
          0.1,
          0.6);
        p_rich = root(
          [&](const double p)
          {
            return full(rich, lean, p, p_lean).oxidizer_rich->surplus();
          },
          1.0001 * turbine_outlet_,
          1.9 * turbine_outlet_);
        p_lean = root(
          [&](const double p)
          {
            return full(rich, lean, p_rich, p).fuel_rich->surplus();
          },
          1.0001 * turbine_outlet_,
          1.9 * turbine_outlet_);
        if (std::abs(p_rich / before_rich - 1.0) < 1.0e-12 &&
          std::abs(p_lean / before_lean - 1.0) < 1.0e-12)
        {
          break;
        }
      }
      return full(rich, lean, p_rich, p_lean);
    }

  private:

    static double before(const PressureLoss<double>& loss, const double behind)
    {
      return behind * (1.0 + loss.fraction) + loss.constant;
    }

    OperatingPoint<double> start() const
    {
      return OperatingPoint<double> {
        1.0,
        chamber_pressure_,
        engine_.specification().mixture_ratio,
        std::nullopt,
        std::nullopt,
        0.0,
        0.0,
        0.0,
        0.0};
    }

    EngineState<double> full(
      const double rich,
      const double lean,
      const double p_rich,
      const double p_lean) const
    {
      const auto injector = [this](const double p)
      {
        return before(losses_.preburner_injector, p);
      };
      OperatingPoint<double> point {start()};
      point.oxidizer_rich = TurbinePoint<double> {rich, p_rich,
        turbine_outlet_};
      point.fuel_rich = TurbinePoint<double> {lean, p_lean, turbine_outlet_};
      point.oxidizer_discharge_pressure =
        before(losses_.line, injector(std::max(p_rich, p_lean)));
      point.fuel_discharge_pressure = before(losses_.line, std::max(
        injector(p_rich),
        before(losses_.jacket, injector(p_lean))));
      return engine_.evaluate(point);
    }

    const Engine<double>& engine_;
    PressureLosses<double> losses_;
    double chamber_pressure_;
    double face_;
    double turbine_outlet_;
};

} // namespace

//------------------------------------------------------------------------------
// Closed shaft
//------------------------------------------------------------------------------

TEST(ClosedShaft, LargestLoadingIsTheLargestTheGasCanPayFor)
{
  // Solved for the loading, (7.1) is A(pi) = (1 + b - pi^-kappa) / pi.
  for (const double exponent : {0.08, 0.21, 0.29, 0.4})
  {
    for (const double relief : {-0.4, -0.1, 0.0, 0.05})
    {
      const ClosedShaft<double> shaft {exponent, relief};
      const auto affordable = [&](const double x)
      {
        return (1.0 + relief - std::exp(-exponent * x)) * std::exp(-x);
      };
      const double x {place_of_maximum(affordable, 0.0, 12.0)};
      expect_near_relative(shaft.largest_loading(), affordable(x), 1.0e-13);
      expect_near_relative(
        shaft.pressure_ratio_at_limit(),
        std::exp(x),
        1.0e-6);
    }
  }
}

TEST(ClosedShaft, PressureRatioComesBackFromItsLoading)
{
  const ClosedShaft<double> shaft {0.24, -0.02};
  const double limit {shaft.pressure_ratio_at_limit()};
  for (const double share : {0.02, 0.3, 0.7, 0.95})
  {
    const double ratio {1.0 + share * (limit - 1.0)};
    const double loading {(0.98 - std::pow(ratio, -0.24)) / ratio};
    if (loading > 0.0)
    {
      expect_near_relative(
        shaft.pressure_ratio(loading).value(),
        ratio,
        1.0e-10);
    }
  }
  EXPECT_FALSE(shaft.pressure_ratio(1.0001 * shaft.largest_loading()));
}

TEST(ClosedShaft, GasThatHelpsNothingSetsItsLimitAtTheInletPressure)
{
  // For b >= kappa the largest loading is b, at a pressure ratio of one.
  for (const double relief : {0.25, 0.3, 0.9})
  {
    const ClosedShaft<double> shaft {0.25, relief};
    EXPECT_DOUBLE_EQ(shaft.largest_loading(), relief);
    EXPECT_DOUBLE_EQ(shaft.pressure_ratio_at_limit(), 1.0);
  }
}

//------------------------------------------------------------------------------
// Pumps
//------------------------------------------------------------------------------

TEST_F(EngineCycles, IdealPumpWorkIsTheIntegralOfVolumeOverPressure)
{
  const PropellantFeed<double> feeds[] {oxygen_feed(), methane_feed()};
  for (const PropellantFeed<double>& feed : feeds)
  {
    const double low {feed.tank().pressure};
    const double entropy {feed.tank().specific_entropy};
    const auto volume = [&](const double p)
    {
      const double h {feed.fluid().isentropic_enthalpy(entropy, p)};
      return 1.0 / feed.fluid().state_at_enthalpy(h, p).single_phase().density;
    };
    for (const double high : {5.0e6, 3.0e7, 7.5e7})
    {
      constexpr int intervals {40};
      const double step {(high - low) / intervals};
      double sum {volume(low) + volume(high)};
      for (int k {1}; k < intervals; ++k)
      {
        sum += (k % 2 == 1 ? 4.0 : 2.0) * volume(low + k * step);
      }
      const PumpDuty<double> pump {feed.pump(3.0, high, 0.6)};
      expect_near_relative(pump.isentropic_work, sum * step / 3.0, 1.0e-8);
      expect_near_relative(
        pump.power(),
        3.0 * sum * step / 3.0 / 0.6,
        1.0e-8);
      expect_near_relative(
        pump.mean_density(),
        (high - low) / (sum * step / 3.0),
        1.0e-8);
    }
  }
}

TEST_F(EngineCycles, ManySmallIdealPumpsAreOne)
{
  // Without losses the liquid stays on its isentrope.
  const PropellantFeed<double> feed {methane_feed()};
  double enthalpy {feed.tank_enthalpy()};
  double pressure {feed.tank().pressure};
  for (int k {1}; k <= 8; ++k)
  {
    const double next {5.0e5 + k * 7.0e6};
    enthalpy +=
      feed.second_pump(enthalpy, pressure, 1.0, next, 1.0).specific_work;
    pressure = next;
  }
  expect_near_relative(
    enthalpy - feed.tank_enthalpy(),
    feed.pump(1.0, pressure, 1.0).specific_work,
    1.0e-9);
}

TEST_F(EngineCycles, CompressionBeyondTheDataHasAStiffeningBulkModulus)
{
  // (3.2): K = -v dp/dv is linear in p. Volumes are slopes of the enthalpy.
  const PropellantFeed<double> feed {oxygen_feed()};
  const auto work = [&](const double p)
  {
    return feed.pump(1.0, p, 1.0).specific_work;
  };
  const auto volume = [&](const double p)
  {
    return (work(p + 2.0e5) - work(p - 2.0e5)) / 4.0e5;
  };
  // Meets the data without a step in the volume, and with a small one in K.
  expect_near_relative(volume(8.0e7 + 3.0e5), volume(8.0e7 - 3.0e5), 1.0e-3);
  const auto modulus = [&](const double p)
  {
    return -volume(p) * 4.0e6 / (volume(p + 2.0e6) - volume(p - 2.0e6));
  };
  const double low {modulus(9.0e7)};
  const double middle {modulus(1.3e8)};
  const double high {modulus(1.7e8)};
  EXPECT_GT(high, middle);
  expect_near_relative(high - middle, middle - low, 2.0e-2);
  expect_near_relative(modulus(8.3e7), modulus(7.7e7), 6.0e-2);
}

//------------------------------------------------------------------------------
// Turbine gas
//------------------------------------------------------------------------------

TEST_F(EngineCycles, ManySmallTurbinesReheatTheGas)
{
  const Specification given {methane_engine(full_flow)};
  const BurnerGas<double> burnt {burn(
    table,
    given.fuel_rich_gas,
    given.oxidizer.stream_at(given.oxidizer.tank_enthalpy() + 8.0e4),
    given.fuel.stream_at(given.fuel.tank_enthalpy() + 5.0e5),
    given.fuel.species(),
    0.24,
    6.0e7,
    "burner")};
  constexpr double outlet {3.0e7};
  const auto work_of = [&](const int stages, const double efficiency)
  {
    GasPoint<double> state {burnt.state};
    for (int k {1}; k <= stages; ++k)
    {
      state = burnt.gas.expand(
        state,
        6.0e7 * std::pow(0.5, static_cast<double>(k) / stages),
        efficiency);
    }
    EXPECT_DOUBLE_EQ(state.pressure, outlet);
    return burnt.state.specific_enthalpy - state.specific_enthalpy;
  };
  const double ideal {work_of(1, 1.0)};
  expect_near_relative(work_of(10, 1.0), ideal, 1.0e-10);
  expect_near_relative(work_of(1, 0.8), 0.8 * ideal, 1.0e-10);
  // The loss of a stage warms the gas of the next one: more than 0.8 of the
  // whole, and less than an ideal turbine.
  EXPECT_GT(work_of(10, 0.8), 1.005 * 0.8 * ideal);
  EXPECT_LT(work_of(10, 0.8), 0.85 * ideal);
}

TEST_F(EngineCycles, IdealTurbineWorkIsTheIntegralOfVolumeOverPressure)
{
  const Specification given {methane_engine(full_flow)};
  const BurnerGas<double> burnt {burn(
    table,
    given.oxidizer_rich_gas,
    given.oxidizer.stream_at(given.oxidizer.tank_enthalpy() + 8.0e4),
    given.fuel.stream_at(given.fuel.tank_enthalpy() + 2.0e5),
    given.fuel.species(),
    55.0,
    5.0e7,
    "burner")};
  // Simpson in ln p of p v, and the exponent as the slope of ln p over ln rho.
  constexpr int intervals {16};
  const double step {std::log(5.0e7 / 2.5e7) / intervals};
  double sum {0.0};
  for (int k {0}; k <= intervals; ++k)
  {
    const double p {2.5e7 * std::exp(k * step)};
    const double weight {
      k == 0 || k == intervals ? 1.0 : k % 2 == 1 ? 4.0 : 2.0};
    sum += weight * p /
      burnt.gas.at_entropy(burnt.state.specific_entropy, p).density;
  }
  const GasPoint<double> outlet {burnt.gas.expand(burnt.state, 2.5e7, 1.0)};
  expect_near_relative(
    burnt.state.specific_enthalpy - outlet.specific_enthalpy,
    sum * step / 3.0,
    1.0e-7);
  const auto density = [&](const double p)
  {
    return burnt.gas.at_entropy(burnt.state.specific_entropy, p).density;
  };
  expect_near_relative(
    burnt.state.isentropic_exponent,
    std::log(5.005e7 / 4.995e7) / std::log(density(5.005e7) / density(4.995e7)),
    1.0e-6);
}

//------------------------------------------------------------------------------
// Balance
//------------------------------------------------------------------------------

TEST_F(EngineCycles, StagedBalanceIsTheOneFoundByElimination)
{
  for (const EngineCycle<double>& cycle :
    {EngineCycle<double> {oxidizer_rich}, EngineCycle<double> {fuel_rich}})
  {
    const Engine<double> engine {methane_engine(cycle)};
    for (const double p : chamber_pressures)
    {
      const Elimination by_hand {engine, p};
      const auto surplus = [&](const double burner)
      {
        return by_hand.staged(burner).turbines()[0].surplus();
      };
      // The lower of two roots lies before the largest surplus.
      double high {1.0001 * by_hand.turbine_outlet()};
      const double low {high};
      while (surplus(high) < 0.0)
      {
        high *= 1.1;
        ASSERT_LT(high, 4.0 * low);
      }
      const EngineState<double> expected {
        by_hand.staged(root(surplus, low, high))};
      const EngineState<double> found {design_balance(engine, p)};
      expect_near_relative(
        found.turbines()[0].inlet.pressure,
        expected.turbines()[0].inlet.pressure,
        1.0e-8);
      expect_near_relative(
        found.turbines()[0].mixture_ratio,
        expected.turbines()[0].mixture_ratio,
        1.0e-8);
      expect_near_relative(
        found.pump_power(),
        expected.pump_power(),
        1.0e-8);
      expect_near_relative(
        found.point.fuel_discharge_pressure,
        expected.point.fuel_discharge_pressure,
        1.0e-8);
      expect_near_relative(
        found.point.oxidizer_discharge_pressure,
        expected.point.oxidizer_discharge_pressure,
        1.0e-8);
    }
  }
}

TEST_F(EngineCycles, FullFlowBalanceIsTheOneFoundByElimination)
{
  // Poorer oxygen parts or poorer methane parts decide which burner has the
  // higher pressure and sets the demand on the pumps.
  for (const auto& [oxidizer_pump, fuel_pump] :
    {std::pair {0.75, 0.70}, std::pair {0.55, 0.80}, std::pair {0.80, 0.50}})
  {
    Specification given {methane_engine(full_flow)};
    given.efficiencies.oxidizer_pump = oxidizer_pump;
    given.efficiencies.fuel_pump = fuel_pump;
    const Engine<double> engine {given};
    const EngineState<double> expected {
      Elimination {engine, 1.0e7}.full_flow_balance()};
    const EngineState<double> found {design_balance(engine, 1.0e7)};
    ASSERT_EQ(found.turbines().size(), 2u);
    for (std::size_t k {0}; k < 2; ++k)
    {
      const TurbineDuty<double> mine {found.turbines()[k]};
      const TurbineDuty<double> theirs {expected.turbines()[k]};
      expect_near_relative(mine.mixture_ratio, theirs.mixture_ratio, 1.0e-8);
      expect_near_relative(mine.inlet.pressure, theirs.inlet.pressure, 1.0e-8);
      expect_near_relative(mine.power(), theirs.power(), 1.0e-8);
    }
  }
}

TEST_F(EngineCycles, WholeEngineOnlyExchangesEnergyWithTanksAndNozzles)
{
  for (const EngineCycle<double>& cycle : pumped_cycles())
  {
    const Engine<double> engine {methane_engine(cycle)};
    const EngineState<double> state {design_balance(engine, 7.0e6)};
    const double r {3.4};
    const double tanks {
      (r * engine.specification().oxidizer.tank_enthalpy() +
        engine.specification().fuel.tank_enthalpy()) / (1.0 + r)};
    double nozzles {
      state.chamber.mass_flow * state.chamber.specific_enthalpy};
    double oxidizer {state.chamber.mass_flow *
      state.chamber.mixture_ratio / (1.0 + state.chamber.mixture_ratio)};
    double mass {state.chamber.mass_flow};
    if (engine.has<GasGenerator<double>>())
    {
      const TurbineDuty<double>& gas {*state.fuel_rich};
      nozzles += gas.mass_flow * gas.outlet.specific_enthalpy;
      mass += gas.mass_flow;
      oxidizer +=
        gas.mass_flow * gas.mixture_ratio / (1.0 + gas.mixture_ratio);
    }
    // Pump power is about 1e4 W here.
    EXPECT_NEAR(nozzles, tanks, 1.0e-5);
    EXPECT_NEAR(mass, 1.0, 1.0e-14);
    EXPECT_NEAR(oxidizer, r / (1.0 + r), 1.0e-14);
  }
}

TEST_F(EngineCycles, EveryComponentOfTheNetworkKeepsMassOxidizerAndEnergy)
{
  for (const EngineCycle<double>& cycle : pumped_cycles())
  {
    const Engine<double> engine {methane_engine(cycle)};
    const EngineState<double> state {design_balance(engine, 7.0e6)};
    const Network<double> whole {network(engine, state)};
    double shafts {0.0};
    double walls {0.0};
    for (const Component<double>& component : whole.components)
    {
      const Station<double>* const outlet {whole.station(component.outlet)};
      ASSERT_NE(outlet, nullptr);
      double mass {0.0};
      double oxidizer {0.0};
      double energy {component.shaft_power + component.heat_flow};
      for (const Inflow<double>& inflow : component.inflows)
      {
        const Station<double>* const from {whole.station(inflow.from)};
        ASSERT_NE(from, nullptr);
        mass += inflow.mass_flow;
        oxidizer += inflow.mass_flow * from->oxidizer_fraction;
        energy += inflow.mass_flow * from->specific_enthalpy;
      }
      EXPECT_NEAR(mass, outlet->mass_flow, 1.0e-14);
      EXPECT_NEAR(
        oxidizer,
        outlet->mass_flow * outlet->oxidizer_fraction,
        1.0e-14);
      EXPECT_NEAR(energy, outlet->mass_flow * outlet->specific_enthalpy, 1e-5);
      shafts += component.shaft_power;
      walls += component.heat_flow;
    }
    EXPECT_NEAR(shafts, 0.0, 1.0e-5);
    EXPECT_NEAR(walls, 0.0, 1.0e-9);
  }
}

TEST_F(EngineCycles, HeatInTheJacketMovesPressuresAndNotTheChamber)
{
  // The nozzle of a closed cycle does not know of the jacket, (5.2).
  Specification given {methane_engine(full_flow)};
  std::vector<double> velocities {};
  std::vector<double> discharges {};
  for (const double heat : {0.0, 7.0e4, 1.4e5})
  {
    given.jacket_heat.per_propellant = heat;
    const Engine<double> engine {given};
    const EngineState<double> state {design_balance(engine, 1.5e7)};
    velocities.push_back(
      engine.performance(state).chamber_vacuum_exhaust_velocity);
    discharges.push_back(state.point.fuel_discharge_pressure);
  }
  expect_near_relative(velocities[1], velocities[0], 1.0e-10);
  expect_near_relative(velocities[2], velocities[0], 1.0e-10);
  EXPECT_GT(std::abs(discharges[2] / discharges[0] - 1.0), 1.0e-3);
}

//------------------------------------------------------------------------------
// Highest chamber pressure
//------------------------------------------------------------------------------

TEST_F(EngineCycles, AtTheLimitTheLargestSurplusOfTheTurbineIsZero)
{
  for (const EngineCycle<double>& cycle :
    {EngineCycle<double> {oxidizer_rich}, EngineCycle<double> {fuel_rich}})
  {
    const Engine<double> engine {methane_engine(cycle)};
    const ChamberPressureLimit<double> limit {
      highest_chamber_pressure(engine)};
    EXPECT_EQ(limit.bound, Bound::TurbinePower);
    const auto largest_surplus = [&](const double p)
    {
      const Elimination by_hand {engine, p};
      const auto surplus = [&](const double x)
      {
        return by_hand.staged(
          by_hand.turbine_outlet() * std::exp(x)).turbines()[0].surplus();
      };
      return surplus(place_of_maximum(surplus, 0.3, 1.7));
    };
    EXPECT_GT(largest_surplus(limit.chamber_pressure * (1.0 - 1.0e-5)), 0.0);
    EXPECT_LT(largest_surplus(limit.chamber_pressure * (1.0 + 1.0e-5)), 0.0);
    EXPECT_NO_THROW(
      design_balance(engine, limit.chamber_pressure * (1.0 - 1.0e-4)));
    EXPECT_THROW(
      design_balance(engine, limit.chamber_pressure * (1.0 + 1.0e-4)),
      Error::PowerLimit);
  }
}

TEST_F(EngineCycles, FullFlowGoesHigherThanAFuelRichEngineOfTheSameParts)
{
  const Engine<double> full {methane_engine(full_flow)};
  const Engine<double> single {methane_engine(fuel_rich)};
  constexpr double allowed {7.0e7};
  const ChamberPressureLimit<double> of_full {
    highest_chamber_pressure(full, std::optional<double> {allowed})};
  const ChamberPressureLimit<double> of_single {
    highest_chamber_pressure(single, std::optional<double> {allowed})};
  EXPECT_GT(of_full.chamber_pressure, 1.1 * of_single.chamber_pressure);
  // At a bound of the pumps the balance there is that of the design problem.
  const EngineState<double> again {
    design_balance(full, of_full.chamber_pressure)};
  EXPECT_EQ(of_full.bound, Bound::PumpDischarge);
  expect_near_relative(
    std::max(
      again.point.oxidizer_discharge_pressure,
      again.point.fuel_discharge_pressure),
    allowed,
    1.0e-7);
}

TEST_F(EngineCycles, FullFlowLimitSeparatesBalanceFromNone)
{
  // The turbine that gives out changes with the temperature of its gas.
  Specification given {methane_engine(FullFlow<double> {700.0, 850.0})};
  given.efficiencies = Efficiencies<double> {0.5, 0.5, 0.5, 0.5, 0.5};
  given.mixture_ratio = 2.0;
  for (const double temperature : {580.0, 680.0, 800.0})
  {
    given.cycle = FullFlow<double> {temperature, 850.0};
    const Engine<double> engine {given};
    const ChamberPressureLimit<double> limit {
      highest_chamber_pressure(engine)};
    ASSERT_TRUE(limit.drive);
    if (temperature != 680.0)
    {
      EXPECT_EQ(
        *limit.drive,
        temperature < 680.0 ? Drive::OxidizerRich : Drive::FuelRich);
    }
    const double below {limit.chamber_pressure * (1.0 - 1.0e-3)};
    const EngineState<double> state {design_balance(engine, below)};
    for (const TurbineDuty<double>& turbine : state.turbines())
    {
      EXPECT_NEAR(turbine.surplus(), 0.0, 1.0e-8);
    }
    EXPECT_THROW(
      design_balance(engine, limit.chamber_pressure * (1.0 + 1.0e-3)),
      Error::PowerLimit);
  }
}

TEST_F(EngineCycles, WeaklyCoupledShaftsShareOneLimitAcrossACorner)
{
  // The oxidizer-rich turbine alone limits these engines. Whether its burner
  // or the other one sets the pressure behind the fuel pump changes the load
  // of the other shaft only, so its corner must not show in the highest
  // chamber pressure: second differences over a kelvin stay small.
  Specification given {methane_engine(FullFlow<double> {816.0, 1000.0})};
  given.efficiencies = Efficiencies<double> {0.5, 0.5, 0.5, 0.5, 0.5};
  given.mixture_ratio = 3.6;
  using Loss = PressureLoss<double>;
  given.pressure_losses = PressureLosses<double> {
    Loss {0.02, 5.0e4}, Loss::proportional(0.12), Loss::proportional(0.12),
    Loss::proportional(0.2), Loss::proportional(0.1), 1.0};
  given.jacket_heat = JacketHeat<double> {6.0e4, 3.0e7};
  std::vector<double> highest {};
  std::vector<double> ratio {};
  for (const double temperature : {815.0, 816.0, 817.0, 818.0, 819.0})
  {
    given.cycle = FullFlow<double> {temperature, 1000.0};
    const ChamberPressureLimit<double> limit {
      highest_chamber_pressure(Engine<double> {given})};
    ASSERT_TRUE(limit.drive);
    EXPECT_EQ(*limit.drive, Drive::OxidizerRich);
    highest.push_back(limit.chamber_pressure);
    ratio.push_back(limit.state.oxidizer_rich->inlet.pressure /
      limit.state.fuel_rich->inlet.pressure);
  }
  // Losses of 12 % in the jacket: the corner is close to a ratio of 1.12.
  EXPECT_GT(ratio.front(), 1.121);
  EXPECT_LT(ratio.back(), 1.10);
  const double slope {(highest.back() - highest.front()) / 4.0};
  for (std::size_t k {1}; k + 1 < highest.size(); ++k)
  {
    const double second {highest[k + 1] - 2.0 * highest[k] + highest[k - 1]};
    EXPECT_LT(std::abs(second), 0.1 * slope) << k;
  }
}

TEST_F(EngineCycles, HighestPressureIsMonotonicInTheBoundOnThePumps)
{
  // p_c(p_d) and its inverse: an engine balanced at the bounded chamber
  // pressure needs just the pump pressure that was allowed. No bound is
  // exceeded, however close it is to what the free maximum needs.
  Specification given {methane_engine(FullFlow<double> {699.0, 850.0})};
  given.efficiencies = Efficiencies<double> {0.5, 0.5, 0.5, 0.5, 0.5};
  given.mixture_ratio = 2.0;
  const Engine<double> engine {given};
  const auto needed = [](const EngineState<double>& state)
  {
    return std::max(
      state.point.oxidizer_discharge_pressure,
      state.point.fuel_discharge_pressure);
  };
  const ChamberPressureLimit<double> free {highest_chamber_pressure(engine)};
  double last {0.0};
  for (const double share : {0.8, 0.9, 0.97, 0.99, 0.998})
  {
    const double allowed {share * needed(free.state)};
    const ChamberPressureLimit<double> limit {
      highest_chamber_pressure(engine, std::optional<double> {allowed})};
    EXPECT_EQ(limit.bound, Bound::PumpDischarge) << share;
    EXPECT_GT(limit.chamber_pressure, last) << share;
    EXPECT_LT(limit.chamber_pressure, free.chamber_pressure) << share;
    const EngineState<double> balanced {
      design_balance(engine, limit.chamber_pressure)};
    EXPECT_NEAR(needed(balanced) / allowed, 1.0, 1.0e-6) << share;
    last = limit.chamber_pressure;
  }
}

TEST_F(EngineCycles, CyclesWithoutALimitSaySo)
{
  EXPECT_THROW(
    highest_chamber_pressure(Engine<double> {methane_engine(gas_generator)}),
    Error::NotForThisCycle);
  EXPECT_THROW(
    highest_chamber_pressure(Engine<double> {methane_engine(PressureFed {})}),
    Error::NotForThisCycle);
}

//------------------------------------------------------------------------------
// Gas generator
//------------------------------------------------------------------------------

TEST_F(EngineCycles, ChamberGetsWhatTheGasGeneratorLeaves)
{
  // Sutton 9e, Problem 10-5: 40 200 lbf at 210.2 s and a ratio of 3.25 in the
  // chamber; 630 hp from 180 Btu/lbm at 58 % and a ratio of 0.39 in the gas
  // generator. The mixture ratio of the engine is printed as 3.07.
  constexpr double chamber {40200.0 / 210.2}; // lbm/s
  constexpr double gas {630.0 * 550.0 / (778.169 * 180.0 * 0.58)}; // lbm/s
  constexpr double ratio {
    (chamber * 3.25 / 4.25 + gas * 0.39 / 1.39) /
      (chamber / 4.25 + gas / 1.39)};
  EXPECT_NEAR(ratio, 3.07, 0.005);
  Specification given {methane_engine(gas_generator)};
  given.mixture_ratio = ratio;
  const Engine<double> engine {given};
  const EngineState<double> state {engine.evaluate(OperatingPoint<double> {
    chamber + gas,
    5.0e6,
    ratio,
    std::nullopt,
    TurbinePoint<double> {0.39, 4.0e6, 4.0e5},
    gas / (chamber + gas),
    8.0e6,
    8.0e6,
    0.0})};
  EXPECT_NEAR(state.chamber.mixture_ratio, 3.25, 1.0e-12);
  EXPECT_NEAR(state.chamber.mass_flow, chamber, 1.0e-12);
}

TEST_F(EngineCycles, GasGeneratorEngineIsTwoRocketsSideBySide)
{
  // Eq. (5.3), with the exhaust as the nozzle of a perfect gas written here.
  const Engine<double> engine {methane_engine(gas_generator)};
  double loss_before {0.0};
  for (const double p : chamber_pressures)
  {
    const EngineState<double> state {design_balance(engine, p)};
    const Performance<double> performance {engine.performance(state)};
    const GasPoint<double>& gas {state.fuel_rich->outlet};
    const double n {gas.isentropic_exponent};
    const double rt {gas.pressure / gas.density};
    const double critical {std::sqrt(n) *
      std::pow(2.0 / (n + 1.0), 0.5 * (n + 1.0) / (n - 1.0))};
    const double mach {root(
      [n](const double m)
      {
        return std::pow(
          2.0 / (n + 1.0) * (1.0 + 0.5 * (n - 1.0) * m * m),
          0.5 * (n + 1.0) / (n - 1.0)) / m - 5.0;
      },
      1.01,
      10.0)};
    const double warmth {1.0 + 0.5 * (n - 1.0) * mach * mach};
    const double velocity {mach * std::sqrt(n * rt / warmth)};
    const double pressure_term {
      5.0 * std::pow(warmth, -n / (n - 1.0)) * std::sqrt(rt) / critical};
    const double exhaust {0.93 * (velocity + pressure_term)};
    ASSERT_TRUE(performance.turbine_exhaust);
    expect_near_relative(
      performance.turbine_exhaust->vacuum_exhaust_velocity,
      exhaust,
      1.0e-10);
    const double phi {state.point.generator_fraction};
    const double main {performance.chamber_vacuum_exhaust_velocity};
    expect_near_relative(
      performance.vacuum_thrust,
      (1.0 - phi) * main + phi * exhaust,
      1.0e-12);
    const double loss {
      1.0 - performance.specific_impulse(0.0) /
        performance.chamber_vacuum_specific_impulse()};
    EXPECT_NEAR(loss, phi * (1.0 - exhaust / main), 1.0e-12);
    EXPECT_GT(loss, loss_before);
    loss_before = loss;
  }
}

TEST_F(EngineCycles, KeroseneGasGeneratorHasABalance)
{
  const auto kerosene = Propellants::rocket_propellant_1<double>();
  Specification given {methane_engine(gas_generator)};
  given.fuel = PropellantFeed<double> {
    PropellantReference<double> {kerosene},
    Thermochemistry::PropellantStream<double>::rp_1(),
    std::nullopt,
    290.0,
    4.0e5};
  given.fuel_rich_gas.main_component = std::nullopt;
  given.mixture_ratio = 2.4;
  const EngineState<double> state {
    design_balance(Engine<double> {given}, 7.0e6)};
  expect_near_relative(state.fuel_rich->inlet.temperature, 950.0, 1.0e-9);
  EXPECT_NEAR(state.fuel_rich->surplus(), 0.0, 1.0e-9);
  // Sutton 9e, section 10.6, has 0.33 as typical of a fuel-rich preburner.
  EXPECT_GT(state.fuel_rich->mixture_ratio, 0.3);
  EXPECT_LT(state.fuel_rich->mixture_ratio, 0.45);
}

//------------------------------------------------------------------------------
// Fixed hardware
//------------------------------------------------------------------------------

TEST_F(EngineCycles, InfluenceCoefficientsPredictTheSameHardware)
{
  const HardwareModel<double> model {
    Turbopump::TurbineStage<double>::half_reaction(0.35, 0.6, 0.95, 0.9),
    1,
    Turbopump::PumpCharacteristic<double>::generic_centrifugal()};
  for (const EngineCycle<double>& cycle : pumped_cycles())
  {
    const Engine<double> engine {methane_engine(cycle)};
    const FixedHardware<double> hardware {
      engine,
      design_balance(engine, 7.0e6),
      model};
    const Response<double>& built {hardware.design()};
    for (const Influence<double>& influence :
      hardware.influence_coefficients())
    {
      // Both sides of the design, so that the curvature drops out.
      const auto change = [&](const auto& result)
      {
        return std::log(
          result(hardware.respond(influence.parameter, 1.004)) /
            result(hardware.respond(influence.parameter, 0.996))) /
          std::log(1.004 / 0.996);
      };
      EXPECT_NEAR(
        influence.vacuum_thrust,
        change([](const Response<double>& found)
        {
          return found.performance.vacuum_thrust;
        }),
        2.0e-4);
      EXPECT_NEAR(
        influence.chamber_pressure,
        change([](const Response<double>& found)
        {
          return found.state.point.chamber_pressure;
        }),
        2.0e-4);
      EXPECT_NEAR(
        influence.mixture_ratio,
        change([](const Response<double>& found)
        {
          return found.state.point.mixture_ratio;
        }),
        2.0e-4);
    }
    // The throat is the same piece of metal.
    const Response<double> better {
      hardware.respond(Parameter::OxidizerPumpEfficiency, 1.02)};
    expect_near_relative(
      better.performance.throat_area,
      built.performance.throat_area,
      1.0e-8);
    EXPECT_GT(
      better.state.point.chamber_pressure,
      built.state.point.chamber_pressure);
  }
}

//------------------------------------------------------------------------------
// Raptor class and flight
//------------------------------------------------------------------------------

TEST(RaptorClass, PublicEngineComesBackAsAFlightEngine)
{
  const MethaneAndOxygen<double> materials {};
  for (const PublicEngine& known : {RAPTOR_3, RAPTOR_3_VACUUM, RAPTOR_2})
  {
    const BalancedEngine<double> engine {materials.balance(
      known,
      Assumptions<double>::sourced(DilutedCoreBurner<double> {1.9}))};
    const FlightEngine<double> flight {flight_engine(
      engine.state,
      engine.performance,
      ThrottleBehavior<double> {
        0.4,
        1.0,
        0.2,
        Nozzle::SeparationCriterion<double>::stark()})};
    const EngineOutput<double> output {engine_output(
      flight,
      known.chamber_pressure,
      known.ambient_pressure)};
    EXPECT_FALSE(output.separated);
    expect_near_relative(output.thrust, known.thrust, 1.0e-9);
    // Vacuum thrust = sea-level thrust + ambient pressure times exit area.
    const double exit_area {
      0.25 * std::numbers::pi * known.exit_diameter * known.exit_diameter};
    const double vacuum_thrust {
      known.thrust + known.ambient_pressure * exit_area};
    expect_near_relative(
      output.mass_flow,
      vacuum_thrust / (known.vacuum_specific_impulse * 9.80665),
      2.0e-3);
    expect_near_relative(engine.performance.exit_area, exit_area, 3.0e-2);
  }
}

TEST(RaptorClass, IndependentProgramFindsTheSameBalance)
{
  // CoolProp 8.1.0, Cantera 3.2.0 and SciPy's fsolve with the inputs of
  // Assumptions::sourced at 326.5 bar and a mixture ratio of 3.6: pump outlets
  // in bar, oxygen then methane.
  const MethaneAndOxygen<double> materials {};
  struct Case
  {
    BurnerChemistry<double> chemistry;
    double oxygen;
    double methane;
  };
  for (const Case& expected : {
    Case {EquilibriumBurner {}, 815.51941, 937.77232},
    Case {DilutedCoreBurner<double> {1.9}, 695.89578, 784.14317}})
  {
    const EngineState<double> state {design_balance(
      Engine<double> {materials.specification(
        RAPTOR_3,
        Assumptions<double>::sourced(expected.chemistry))},
      3.265e7)};
    expect_near_relative(
      state.point.oxidizer_discharge_pressure,
      1.0e5 * expected.oxygen,
      4.0e-4);
    expect_near_relative(
      state.point.fuel_discharge_pressure,
      1.0e5 * expected.methane,
      4.0e-4);
  }
}

//------------------------------------------------------------------------------
// Refusals
//------------------------------------------------------------------------------

TEST_F(EngineCycles, WhatCannotWorkIsNamed)
{
  const double nan {std::numeric_limits<double>::quiet_NaN()};
  Specification given {methane_engine(full_flow)};
  given.mixture_ratio = nan;
  EXPECT_THROW(Engine<double> {given}, Error::InvalidInput);
  given = methane_engine(full_flow);
  given.efficiencies.fuel_pump = 1.01;
  EXPECT_THROW(Engine<double> {given}, Error::InvalidInput);
  given = methane_engine(full_flow);
  given.pressure_losses.jacket.fraction = -0.1;
  EXPECT_THROW(Engine<double> {given}, Error::InvalidInput);

  const Engine<double> engine {methane_engine(full_flow)};
  for (const double p : {0.0, -1.0e6, nan})
  {
    EXPECT_THROW(design_balance(engine, p), Error::InvalidInput);
  }
  EXPECT_THROW(design_balance(engine, 9.0e7), std::runtime_error);

  // A fuel-rich engine as rich as its own burner.
  given = methane_engine(full_flow);
  given.mixture_ratio = 0.15;
  EXPECT_THROW(
    design_balance(Engine<double> {given}, 5.0e6),
    Error::MixtureRatioNotBetweenBurners);

  EXPECT_THROW(
    design_balance(Engine<double> {methane_engine(PressureFed {})}, 1.0e6),
    Error::InvalidInput);
  EXPECT_NO_THROW(
    design_balance(Engine<double> {methane_engine(PressureFed {})}, 1.0e5));

  // Without the declaration a pump ends with the data.
  const PropellantFeed<double> feed {PropellantFeed<double>::of_species(
    PropellantReference<double> {oxygen},
    Species::Oxygen,
    80.0,
    3.0e5)};
  EXPECT_NO_THROW(feed.pump(1.0, 7.9e7, 0.7));
  EXPECT_THROW(feed.pump(1.0, 8.1e7, 0.7), Error::Propellant);
}
