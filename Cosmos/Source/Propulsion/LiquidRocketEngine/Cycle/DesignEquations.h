//------------------------------------------------------------------------------
/// \file DesignEquations.h
/// \brief The equations of an engine whose turbine temperatures are given.
///
/// The unknowns are the logarithms of the mixture ratio and the inlet pressure
/// of each turbine's gas: four for full flow, two for one preburner, one for an
/// expander. For a gas generator they are the mixture ratio and the share of
/// the propellant it burns. The equations are the turbine temperatures and the
/// powers of the shafts. All other pressures follow from the losses, all flows
/// from mass balances.
///
/// Derivation: documents/derivations/EngineCycles.md, section 6; an equation
/// number in parentheses is one of that note.
/// Rust twin: cosmos_propulsion::liquid_engine::cycle::design_balance, the part
/// that is private there.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_DESIGN_EQUATIONS_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_DESIGN_EQUATIONS_H

#include "Numerical/RootFinding/NewtonSystem.h"
#include "Propulsion/LiquidRocketEngine/Cycle/Components.h"
#include "Propulsion/LiquidRocketEngine/Cycle/CycleError.h"
#include "Propulsion/LiquidRocketEngine/Cycle/Engine.h"
#include "Propulsion/LiquidRocketEngine/Cycle/PropellantFeed.h"
#include "Propulsion/LiquidRocketEngine/Cycle/ShaftLimit.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Species.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cycle
{

/// Which burner of a full-flow engine sets the pressure behind each pump. Both
/// pumps cannot be set by the burner of the other one: the fuel pump also feeds
/// the jacket.
enum class Loads
{
  Own, ///< each pump is set by the burner whose gas drives it
  ByFuelRich, ///< both by the fuel-rich burner
  ByOxidizerRich ///< both by the oxidizer-rich burner
};

/// A solution of the equations with the engine there.
template <std::floating_point Field = double>
struct BalancedPoint
{
  Numerical::RootFinding::NewtonSolution<Field> solution;
  EngineState<Field> state;
};

/// The unknowns of the balance with the chamber pressure they belong to, Pa.
template <std::floating_point Field = double>
struct DesignPoint
{
  Field chamber_pressure;
  std::vector<Field> unknowns;
};

/// The equations of one engine at an assigned chamber pressure, or with the
/// chamber pressure among the unknowns. Refers to the engine.
template <std::floating_point Field = double>
class DesignEquations
{
  public:

    using Vector = std::vector<Field>;

    explicit DesignEquations(const Engine<Field>& engine):
      engine_{engine}
    {}

    explicit DesignEquations(const Engine<Field>&& engine) = delete;

    const Engine<Field>& engine() const
    {
      return engine_;
    }

    /// How many unknowns there are beside the chamber pressure.
    std::size_t unknown_count() const
    {
      return std::visit(
        Details::Overloaded {
          [](const PressureFed&) -> std::size_t { return 0; },
          [](const Expander<Field>&) -> std::size_t { return 1; },
          [](const FullFlow<Field>&) -> std::size_t { return 4; },
          [](const auto&) -> std::size_t { return 2; }},
        given().cycle);
    }

    /// The places of the logarithms of the turbine inlet pressures among the
    /// unknowns.
    std::vector<std::size_t> pressure_unknowns() const
    {
      using Places = std::vector<std::size_t>;
      return std::visit(
        Details::Overloaded {
          [](const PressureFed&) { return Places {}; },
          [](const GasGenerator<Field>&) { return Places {}; },
          [](const Expander<Field>&) { return Places {0}; },
          [](const OxidizerRichStaged<Field>&) { return Places {1}; },
          [](const FuelRichStaged<Field>&) { return Places {1}; },
          [](const FullFlow<Field>&) { return Places {2, 3}; }},
        given().cycle);
    }

    /// Inlet pressure of the oxidizer-rich turbine at which the two burners of
    /// a full-flow engine ask the pump of `drive` for the same pressure, Pa.
    Field equal_demand(const Drive drive, const Field fuel_rich) const
    {
      const PressureLosses<Field>& losses {given().pressure_losses};
      return drive == Drive::OxidizerRich ?
        fuel_rich :
        losses.preburner_injector.outlet_pressure(
          losses.jacket.inlet_pressure(
            losses.preburner_injector.inlet_pressure(fuel_rich)));
    }

    /// Behind the turbines of a closed cycle, Pa.
    Field turbine_outlet_pressure(const Field chamber_pressure) const
    {
      return given().pressure_losses.gas_injector_inlet(chamber_pressure);
    }

    /// The burners that set the pressures behind the pumps at these unknowns,
    /// or nothing for a cycle where that is no question.
    std::optional<Loads> loads(const Vector& unknowns) const
    {
      if (!engine_.template has<FullFlow<Field>>())
      {
        return std::nullopt;
      }
      const Field oxidizer_rich {std::exp(unknowns[2])};
      const Field fuel_rich {std::exp(unknowns[3])};
      if (oxidizer_rich < fuel_rich)
      {
        return Loads::ByFuelRich;
      }
      return oxidizer_rich > equal_demand(Drive::FuelRich, fuel_rich) ?
        Loads::ByOxidizerRich :
        Loads::Own;
    }

    /// The operating point of one kilogram per second.
    OperatingPoint<Field> point(
      const Field chamber_pressure,
      const Vector& unknowns) const
    {
      return point_with(loads(unknowns), chamber_pressure, unknowns);
    }

    /// The same with given `loads`, whether or not they are the larger ones:
    /// the table of pump discharge pressures of section 6.
    OperatingPoint<Field> point_with(
      const std::optional<Loads> loads,
      const Field chamber_pressure,
      const Vector& unknowns) const
    {
      const PressureLosses<Field>& losses {given().pressure_losses};
      const Field zero {static_cast<Field>(0)};
      const Field outlet_pressure {turbine_outlet_pressure(chamber_pressure)};
      const Field to_liquid_injector {
        losses.liquid_injector_inlet(chamber_pressure)};
      const auto turbine =
        [outlet_pressure](const Field mixture_ratio, const Field inlet_pressure)
        {
          return TurbinePoint<Field> {
            mixture_ratio,
            inlet_pressure,
            outlet_pressure};
        };
      const auto to_burner_through_jacket = [&losses](const Field pressure)
      {
        return losses.discharge_through_jacket(
          losses.preburner_injector.inlet_pressure(pressure));
      };
      OperatingPoint<Field> point {
        static_cast<Field>(1),
        chamber_pressure,
        given().mixture_ratio,
        std::nullopt,
        std::nullopt,
        zero,
        losses.line.inlet_pressure(to_liquid_injector),
        losses.discharge_through_jacket(to_liquid_injector),
        zero};
      std::visit(
        Details::Overloaded {
          [](const PressureFed&) {},
          [&](const GasGenerator<Field>& cycle)
          {
            const Field pressure {
              cycle.generator_pressure_ratio * chamber_pressure};
            point.fuel_rich = TurbinePoint<Field> {
              std::exp(unknowns[0]),
              pressure,
              pressure / cycle.turbine_pressure_ratio};
            point.generator_fraction = std::exp(unknowns[1]);
            const Field to_generator {losses.discharge_to_burner(pressure)};
            point.oxidizer_discharge_pressure =
              std::max(point.oxidizer_discharge_pressure, to_generator);
            point.fuel_discharge_pressure =
              std::max(point.fuel_discharge_pressure, to_generator);
          },
          [&](const Expander<Field>&)
          {
            const Field pressure {std::exp(unknowns[0])};
            point.fuel_rich = turbine(zero, pressure);
            point.fuel_discharge_pressure =
              losses.discharge_through_jacket(pressure);
          },
          [&](const OxidizerRichStaged<Field>&)
          {
            const Field pressure {std::exp(unknowns[1])};
            point.oxidizer_rich = turbine(std::exp(unknowns[0]), pressure);
            point.oxidizer_discharge_pressure =
              losses.discharge_to_burner(pressure);
            point.kick_discharge_pressure =
              losses.discharge_to_burner(pressure);
          },
          [&](const FuelRichStaged<Field>&)
          {
            const Field pressure {std::exp(unknowns[1])};
            point.fuel_rich = turbine(std::exp(unknowns[0]), pressure);
            point.fuel_discharge_pressure = to_burner_through_jacket(pressure);
            point.kick_discharge_pressure =
              losses.discharge_to_burner(pressure);
          },
          [&](const FullFlow<Field>&)
          {
            const Field oxidizer_rich {std::exp(unknowns[2])};
            const Field fuel_rich {std::exp(unknowns[3])};
            point.oxidizer_rich = turbine(std::exp(unknowns[0]), oxidizer_rich);
            point.fuel_rich = turbine(std::exp(unknowns[1]), fuel_rich);
            // Each pump feeds both burners and meets the larger demand.
            point.oxidizer_discharge_pressure = losses.discharge_to_burner(
              loads == Loads::ByFuelRich ? fuel_rich : oxidizer_rich);
            point.fuel_discharge_pressure =
              loads == Loads::ByOxidizerRich ?
                losses.discharge_to_burner(oxidizer_rich) :
                to_burner_through_jacket(fuel_rich);
          }},
        given().cycle);
      return point;
    }

    /// Relative errors of turbine temperatures and shaft powers, the
    /// oxidizer-rich ones first.
    Vector residuals(const EngineState<Field>& state) const
    {
      const auto error =
        [](const std::optional<TurbineDuty<Field>>& turbine, const Field limit)
        {
          return turbine ?
            turbine->inlet.temperature / limit - static_cast<Field>(1) :
            std::numeric_limits<Field>::quiet_NaN();
        };
      Vector residuals {std::visit(
        Details::Overloaded {
          [](const PressureFed&) { return Vector {}; },
          [](const Expander<Field>&) { return Vector {}; },
          [&](const GasGenerator<Field>& cycle)
          {
            return Vector {error(state.fuel_rich, cycle.gas_temperature)};
          },
          [&](const FuelRichStaged<Field>& cycle)
          {
            return Vector {error(state.fuel_rich, cycle.gas_temperature)};
          },
          [&](const OxidizerRichStaged<Field>& cycle)
          {
            return Vector {error(state.oxidizer_rich, cycle.gas_temperature)};
          },
          [&](const FullFlow<Field>& cycle)
          {
            return Vector {
              error(state.oxidizer_rich, cycle.oxidizer_rich_temperature),
              error(state.fuel_rich, cycle.fuel_rich_temperature)};
          }},
        given().cycle)};
      for (const TurbineDuty<Field>& turbine : state.turbines())
      {
        residuals.push_back(turbine.surplus());
      }
      return residuals;
    }

    /// The balance from `start`.
    ///
    /// The larger of two demands gives the equations corners, on which Newton's
    /// method can get stuck. So the burners that set the demands are chosen
    /// first, as they are at the start, which leaves smooth equations. If the
    /// solution says that it is other ones, the balance is solved with those.
    /// \param design Makes a DesignPoint from the unknowns of the iteration.
    /// \param more Appends further residuals to those of the engine.
    /// \throws CycleError<Field>, NoConsistentDemand among them.
    template <typename Design, typename More>
    BalancedPoint<Field> solve(
      const Vector& start,
      const Design& design,
      const More& more) const
    {
      std::optional<Loads> chosen {loads(design(start).unknowns)};
      if (!chosen)
      {
        return solve_with(std::nullopt, start, design, more);
      }
      const auto is_enough = [](const Field found, const Field larger)
      {
        return found >= larger *
          (static_cast<Field>(1) - static_cast<Field>(demand_tolerance));
      };
      std::vector<Loads> tried {};
      while (true)
      {
        const BalancedPoint<Field> found {
          solve_with(chosen, start, design, more)};
        const DesignPoint<Field> at {design(found.solution.unknowns)};
        const OperatingPoint<Field> larger {
          point(at.chamber_pressure, at.unknowns)};
        if (is_enough(
            found.state.point.oxidizer_discharge_pressure,
            larger.oxidizer_discharge_pressure) &&
          is_enough(
            found.state.point.fuel_discharge_pressure,
            larger.fuel_discharge_pressure))
        {
          return found;
        }
        tried.push_back(*chosen);
        chosen = loads(at.unknowns);
        if (std::find(tried.begin(), tried.end(), *chosen) != tried.end())
        {
          throw typename Error::NoConsistentDemand {};
        }
      }
    }

    /// Newton's method from `start` with given loads. A state that a part
    /// refuses is a point the iteration may not enter; the last refusal is
    /// reported if it fails.
    template <typename Design, typename More>
    BalancedPoint<Field> solve_with(
      const std::optional<Loads> loads,
      const Vector& start,
      const Design& design,
      const More& more) const
    {
      using namespace Numerical::RootFinding;
      const auto state_at = [this, loads, &design](const Vector& values)
      {
        const DesignPoint<Field> at {design(values)};
        return engine_.evaluate(
          point_with(loads, at.chamber_pressure, at.unknowns));
      };
      std::exception_ptr refusal {};
      const std::size_t count {start.size()};
      const Vector ones(count, static_cast<Field>(1));
      const auto solution = attempt([&]()
      {
        return solve_system(
          [&](const Vector& values)
          {
            const auto state = attempt([&]()
            {
              return state_at(values);
            });
            if (!state.value)
            {
              refusal = state.failure;
              return Vector(count, std::numeric_limits<Field>::quiet_NaN());
            }
            Vector all {residuals(*state.value)};
            more(values, all);
            return all;
          },
          start,
          NewtonScales<Field> {ones, ones},
          NewtonSettings<Field> {
            static_cast<Field>(residual_tolerance),
            static_cast<Field>(step_tolerance),
            maximum_iterations});
      });
      if (!solution.value)
      {
        if (refusal)
        {
          std::rethrow_exception(refusal);
        }
        throw typename Error::Newton {solution.failure};
      }
      return BalancedPoint<Field> {
        *solution.value,
        state_at(solution.value->unknowns)};
    }

    /// The balance at a chamber pressure, Pa, from `start`.
    BalancedPoint<Field> solve_at(
      const Field chamber_pressure,
      const Vector& start) const
    {
      return solve(
        start,
        [chamber_pressure](const Vector& unknowns)
        {
          return DesignPoint<Field> {chamber_pressure, unknowns};
        },
        [](const Vector&, Vector&) {});
    }

    /// The hand calculation, with more oxygen in the fuel-rich burner while its
    /// gas is colder than the data. That happens with kerosene: it breaks up
    /// when it is heated, which takes far more heat than the estimate counts.
    Vector start(const Field chamber_pressure) const
    {
      const Vector first {estimate(chamber_pressure)};
      const bool is_full_flow {engine_.template has<FullFlow<Field>>()};
      if (!is_full_flow && !engine_.template has<GasGenerator<Field>>() &&
        !engine_.template has<FuelRichStaged<Field>>())
      {
        return first;
      }
      const std::size_t place {is_full_flow ? 1u : 0u};
      const Field highest {std::log(given().mixture_ratio)};
      Vector start {first};
      while (start[place] < highest)
      {
        if (!is_too_cold(point(chamber_pressure, start)))
        {
          return start;
        }
        start[place] += std::log(static_cast<Field>(enrichment_step));
      }
      return first;
    }

  private:

    using Error = CycleError<Field>;

    /// Whether a burner gives a gas that is colder than the data.
    bool is_too_cold(const OperatingPoint<Field>& point) const
    {
      try
      {
        engine_.evaluate(point);
      }
      catch (const typename Error::Thermochemistry& error)
      {
        return error.status ==
          Thermochemistry::SolutionStatus::TemperatureBelowRange;
      }
      catch (const typename Error::TurbineGasTemperature& error)
      {
        return error.temperature <= error.lowest;
      }
      catch (const std::invalid_argument&)
      {}
      catch (const std::runtime_error&)
      {}
      return false;
    }

    /// A start that can be calculated by hand: heat balances of the burners,
    /// Eqs. (6.1), and the closed form of each shaft, Eq. (7.1).
    Vector estimate(const Field chamber_pressure) const
    {
      const EngineSpecification<Field>& given {this->given()};
      const PressureLosses<Field>& losses {given.pressure_losses};
      const Efficiencies<Field>& efficiencies {given.efficiencies};
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const Field ratio {given.mixture_ratio};
      const Field oxidizer {ratio / (one + ratio)};
      const Field fuel {one / (one + ratio)};
      const Field outlet {turbine_outlet_pressure(chamber_pressure)};
      const Field heat {given.jacket_heat.at(chamber_pressure) / fuel};
      const auto oxidizer_work = [&](const Field pressure)
      {
        return pump_work(given.oxidizer, pressure, efficiencies.oxidizer_pump);
      };
      const auto fuel_work = [&](const Field pressure)
      {
        return pump_work(given.fuel, pressure, efficiencies.fuel_pump);
      };
      const auto burner = [&](const Field pressure_ratio)
      {
        return losses.discharge_to_burner(pressure_ratio * outlet);
      };
      const auto through_jacket = [&](const Field pressure_ratio)
      {
        return losses.discharge_through_jacket(
          losses.preburner_injector.inlet_pressure(pressure_ratio * outlet));
      };
      // The main injector is fed by a pump whose pressure is fixed.
      const OperatingPoint<Field> ground {
        point(chamber_pressure, Vector(4, one))};
      return std::visit(
        Details::Overloaded {
          [](const PressureFed&) { return Vector {}; },
          [&](const OxidizerRichStaged<Field>& cycle)
          {
            const Field gas_ratio {oxidizer_rich_ratio(cycle.gas_temperature)};
            const Field flow {oxidizer * (one + one / gas_ratio)};
            const Field fixed {
              fuel * fuel_work(ground.fuel_discharge_pressure)};
            const Field pressure {inlet_pressure(
              outlet,
              gas_estimate(
                Thermochemistry::Species::Oxygen,
                cycle.gas_temperature),
              efficiencies.oxidizer_rich_turbine,
              [&](const Field pi)
              {
                return (oxidizer * oxidizer_work(burner(pi)) + fixed) / flow;
              })};
            return Vector {std::log(gas_ratio), std::log(pressure)};
          },
          [&](const FuelRichStaged<Field>& cycle)
          {
            const Field gas_ratio {
              fuel_rich_ratio(cycle.gas_temperature, heat)};
            const Field flow {fuel * (one + gas_ratio)};
            const Field fixed {
              oxidizer * oxidizer_work(ground.oxidizer_discharge_pressure)};
            const Field pressure {inlet_pressure(
              outlet,
              gas_estimate(fuel_gas(), cycle.gas_temperature),
              efficiencies.fuel_rich_turbine,
              [&](const Field pi)
              {
                return (fuel * fuel_work(through_jacket(pi)) + fixed) / flow;
              })};
            return Vector {std::log(gas_ratio), std::log(pressure)};
          },
          [&](const FullFlow<Field>& cycle)
          {
            const Field rich {
              oxidizer_rich_ratio(cycle.oxidizer_rich_temperature)};
            const Field lean {
              fuel_rich_ratio(cycle.fuel_rich_temperature, heat)};
            const Field oxidizer_rich {inlet_pressure(
              outlet,
              gas_estimate(
                Thermochemistry::Species::Oxygen,
                cycle.oxidizer_rich_temperature),
              efficiencies.oxidizer_rich_turbine,
              [&](const Field pi)
              {
                return oxidizer_work(burner(pi));
              })};
            const Field fuel_rich {inlet_pressure(
              outlet,
              gas_estimate(fuel_gas(), cycle.fuel_rich_temperature),
              efficiencies.fuel_rich_turbine,
              [&](const Field pi)
              {
                return fuel_work(through_jacket(pi)) / (one + lean);
              })};
            return Vector {
              std::log(rich),
              std::log(lean),
              std::log(oxidizer_rich),
              std::log(fuel_rich)};
          },
          [&](const Expander<Field>&)
          {
            const Field first {static_cast<Field>(first_pressure_ratio)};
            const auto discharge = [&](const Field pressure_ratio)
            {
              return losses.discharge_through_jacket(pressure_ratio * outlet);
            };
            const Field enthalpy {given.fuel.tank().specific_enthalpy +
              fuel_work(discharge(first)) + heat};
            const Propellants::FluidState<Field> state {
              Details::at_place<Field>(
                "turbine of the heated fuel",
                [&]()
                {
                  return given.fuel.fluid().state_at_enthalpy(
                    enthalpy,
                    first * outlet).single_phase();
                })};
            const Field fixed {
              oxidizer * oxidizer_work(ground.oxidizer_discharge_pressure)};
            const Field pressure {inlet_pressure(
              outlet,
              GasEstimate {
                state.isobaric_heat_capacity * state.temperature,
                state.pressure / (state.density * state.temperature *
                  state.isobaric_heat_capacity)},
              efficiencies.fuel_rich_turbine,
              [&](const Field pi)
              {
                return (fuel * fuel_work(discharge(pi)) + fixed) / fuel;
              })};
            return Vector {std::log(pressure)};
          },
          [&](const GasGenerator<Field>& cycle)
          {
            // Names the reason if a pump cannot do what the pressures ask for.
            given.oxidizer.pump(one, ground.oxidizer_discharge_pressure, one);
            given.fuel.pump(one, ground.fuel_discharge_pressure, one);
            const Field gas_ratio {
              fuel_rich_ratio(cycle.gas_temperature, zero)};
            const GasEstimate gas {
              gas_estimate(fuel_gas(), cycle.gas_temperature)};
            const Field work {
              efficiencies.fuel_rich_turbine * gas.thermal_enthalpy *
                (one - std::pow(cycle.turbine_pressure_ratio, -gas.exponent))};
            const Field share {
              (oxidizer * oxidizer_work(ground.oxidizer_discharge_pressure) +
                fuel * fuel_work(ground.fuel_discharge_pressure)) / work};
            return Vector {std::log(gas_ratio), std::log(share)};
          }},
        given.cycle);
    }

    /// Largest relative error of a temperature or a shaft power that ends the
    /// iteration. Chosen: a hundred times what the inner solvers leave.
    static constexpr double residual_tolerance {1.0e-10};

    /// Newton step in the logarithm of an unknown that ends the iteration; its
    /// square is the error left.
    static constexpr double step_tolerance {1.0e-7};

    static constexpr int maximum_iterations {30};

    /// A demand on a pump may be smaller than the other one by this share and
    /// still count as the larger: the error that the residual tolerance leaves
    /// in a pressure.
    static constexpr double demand_tolerance {1.0e-8};

    /// Turbine inlet over outlet pressure that the estimate for the heated fuel
    /// starts from. Chosen, inside Humble's 1.5 to 2.0 (p. 213).
    static constexpr double first_pressure_ratio {1.6};

    /// Factor by which an estimated mixture ratio of fuel-rich gas grows while
    /// that gas is colder than the data. Chosen: small enough not to pass the
    /// warm gas.
    static constexpr double enrichment_step {1.25};

    /// What a gas gives per kilogram, for the estimates.
    struct GasEstimate
    {
      Field thermal_enthalpy; ///< c_p T, J/kg
      Field exponent; ///< R / c_p
    };

    /// Of one kilogram of fuel.
    struct CompleteCombustion
    {
      Field heat; ///< released at the datum, J
      Field oxygen; ///< taken, kg
      Field product_rise; ///< to warm the products from the datum, J
    };

    const EngineSpecification<Field>& given() const
    {
      return engine_.specification();
    }

    /// The enthalpy of a kilogram of gas at `temperature` less that at the
    /// datum, J/kg.
    static Field gas_enthalpy_rise(
      const Thermochemistry::Species species,
      const Field temperature)
    {
      return Details::ideal_gas(species, temperature).specific_enthalpy -
        Details::ideal_gas(
          species,
          static_cast<Field>(DATUM_TEMPERATURE)).specific_enthalpy;
    }

    GasEstimate gas_estimate(
      const Thermochemistry::Species species,
      const Field temperature) const
    {
      const Field one {static_cast<Field>(1)};
      const Field heat_capacity {
        (gas_enthalpy_rise(species, temperature + one) -
          gas_enthalpy_rise(species, temperature - one)) /
        static_cast<Field>(2)};
      const Field constant {
        static_cast<Field>(Thermochemistry::UNIVERSAL_GAS_CONSTANT) /
          given().table->molar_mass(Thermochemistry::index(species))};
      return GasEstimate {
        heat_capacity * temperature,
        constant / heat_capacity};
    }

    /// Complete combustion of a kilogram of fuel, with products that leave at
    /// `temperature`.
    CompleteCombustion complete_combustion(const Field temperature) const
    {
      using Thermochemistry::Species;
      const Field two {static_cast<Field>(2)};
      const auto& atoms = given().fuel.datum().element_amounts;
      const Field carbon {atoms[Thermochemistry::CARBON]};
      const Field water {atoms[Thermochemistry::HYDROGEN] / two};
      Field heat {given().fuel.datum().specific_enthalpy};
      Field product_rise {static_cast<Field>(0)};
      const std::pair<Species, Field> products[] {
        {Species::CarbonDioxide, carbon},
        {Species::Water, water}};
      for (const auto& [species, moles] : products)
      {
        const Field mass {
          moles * given().table->molar_mass(Thermochemistry::index(species))};
        heat -= mass * Details::ideal_gas(
          species,
          static_cast<Field>(DATUM_TEMPERATURE)).specific_enthalpy;
        product_rise += mass * gas_enthalpy_rise(species, temperature);
      }
      const Field oxygen {(two * carbon + water) * static_cast<Field>(
        Thermochemistry::ATOMIC_MASSES[Thermochemistry::OXYGEN])};
      return CompleteCombustion {heat, oxygen, product_rise};
    }

    /// Mixture ratio at which the products of all fuel and the excess oxygen
    /// leave at `temperature`, the first of Eqs. (6.1).
    Field oxidizer_rich_ratio(const Field temperature) const
    {
      const CompleteCombustion burnt {complete_combustion(temperature)};
      const Field rise {
        gas_enthalpy_rise(Thermochemistry::Species::Oxygen, temperature)};
      return Details::positive(
        "estimated oxidizer-rich mixture ratio",
        (burnt.heat + given().fuel.tank().specific_enthalpy -
          burnt.product_rise + burnt.oxygen * rise) /
          (rise - given().oxidizer.tank().specific_enthalpy));
    }

    /// The gas that stands for unburnt fuel in the estimates: methane for a
    /// fuel that is not in the table.
    Thermochemistry::Species fuel_gas() const
    {
      return given().fuel.species().value_or(Thermochemistry::Species::Methane);
    }

    /// Mixture ratio at which the products of all oxygen and the excess fuel,
    /// which has taken up `added` J/kg before, leave at `temperature`: the
    /// second of Eqs. (6.1).
    Field fuel_rich_ratio(const Field temperature, const Field added) const
    {
      const CompleteCombustion burnt {complete_combustion(temperature)};
      const Field rise {gas_enthalpy_rise(fuel_gas(), temperature)};
      return Details::positive(
        "estimated fuel-rich mixture ratio",
        (rise - given().fuel.tank().specific_enthalpy - added) /
          ((burnt.heat - burnt.product_rise + rise) / burnt.oxygen +
            given().oxidizer.tank().specific_enthalpy));
    }

    /// Power of an incompressible pump over its mass flow, J/kg.
    static Field pump_work(
      const PropellantFeed<Field>& feed,
      const Field pressure,
      const Field efficiency)
    {
      return (pressure - feed.tank().pressure) /
        (feed.tank().density * efficiency);
    }

    /// Turbine inlet pressure from the closed form for constant properties.
    /// \param work Of the pumps per kilogram of turbine gas, J/kg, as a
    ///   function of the pressure ratio. It is linear.
    template <typename Work>
    static Field inlet_pressure(
      const Field outlet_pressure,
      const GasEstimate& gas,
      const Field efficiency,
      const Work& work)
    {
      const Field at_one {work(static_cast<Field>(1))};
      const Field at_two {work(static_cast<Field>(2))};
      const Field slope {at_two - at_one};
      const Field offset {slope - at_one};
      const Field largest {gas.thermal_enthalpy * efficiency};
      const ClosedShaft<Field> shaft {gas.exponent, offset / largest};
      return outlet_pressure *
        shaft.pressure_ratio(slope / largest).value_or(
          shaft.pressure_ratio_at_limit());
    }

    const Engine<Field>& engine_;
};

} // namespace Cycle
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_DESIGN_EQUATIONS_H
