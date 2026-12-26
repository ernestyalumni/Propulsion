//------------------------------------------------------------------------------
/// \file Engine.h
/// \brief An engine and its state at one operating point.
///
/// Engine::evaluate goes once through the parts, from the tanks to the thrust
/// chamber, and needs no iteration between them: the operating point holds
/// every pressure and the mixture ratio of every burner. What is left open is
/// whether the turbines drive their pumps, TurbineDuty::surplus.
///
/// Derivation: documents/derivations/EngineCycles.md, sections 3 to 6; an
/// equation number in parentheses is one of that note.
/// Rust twin: cosmos_propulsion::liquid_engine::cycle::engine.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_ENGINE_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_ENGINE_H

#include "Propulsion/LiquidRocketEngine/Cycle/Components.h"
#include "Propulsion/LiquidRocketEngine/Cycle/CycleError.h"
#include "Propulsion/LiquidRocketEngine/Cycle/PropellantFeed.h"
#include "Propulsion/LiquidRocketEngine/Cycle/TurbineGas.h"
#include "Propulsion/LiquidRocketEngine/Nozzle/Performance.h"
#include "Propulsion/LiquidRocketEngine/Propellants/FluidState.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Equilibrium.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Reactants.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/RocketPerformance.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Species.h"

#include <cmath>
#include <concepts>
#include <optional>
#include <variant>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cycle
{

// Which way the propellants take. Temperatures are those at the turbine inlet,
// in K.

/// No pumps: the tanks are under pressure.
struct PressureFed
{};

/// Fuel-rich gas drives both pumps and leaves through its own nozzle.
template <std::floating_point Field = double>
struct GasGenerator
{
  Field gas_temperature;
  /// Inlet over outlet pressure of the turbine, above 1.
  Field turbine_pressure_ratio;
  Field generator_pressure_ratio; ///< generator over chamber pressure
  Field exhaust_area_ratio; ///< exit over throat area of the exhaust nozzle
  /// Delivered over ideal exhaust velocity of that nozzle.
  Field exhaust_efficiency;
};

/// All fuel is heated in the jacket and drives both pumps.
template <std::floating_point Field = double>
struct Expander
{
  Field highest_temperature;
  Field bypass_fraction; ///< share of the fuel that goes around the turbine
};

/// All oxidizer and little fuel burn before the turbine; one shaft.
template <std::floating_point Field = double>
struct OxidizerRichStaged
{
  Field gas_temperature;
};

/// All fuel and little oxidizer burn before the turbine; one shaft.
template <std::floating_point Field = double>
struct FuelRichStaged
{
  Field gas_temperature;
};

/// Oxidizer-rich gas drives the oxidizer pump and fuel-rich gas the fuel pump.
/// All propellant passes a turbine.
template <std::floating_point Field = double>
struct FullFlow
{
  Field oxidizer_rich_temperature;
  Field fuel_rich_temperature;
};

/// One of them. The Rust name is Cycle, which is the namespace here.
template <std::floating_point Field = double>
using EngineCycle = std::variant<
  PressureFed,
  GasGenerator<Field>,
  Expander<Field>,
  OxidizerRichStaged<Field>,
  FuelRichStaged<Field>,
  FullFlow<Field>>;

/// The main nozzle and what it loses against ideal shifting expansion.
template <std::floating_point Field = double>
struct MainNozzle
{
  Field area_ratio; ///< exit over throat area, at least 1
  /// Delivered over ideal characteristic velocity, (0, 1].
  Field characteristic_velocity_efficiency;
  /// Delivered over ideal vacuum thrust coefficient, (0, 1].
  Field thrust_coefficient_efficiency;
};

/// Everything that defines an engine but its size and its chamber pressure. It
/// refers to the table, which has to outlive it.
template <std::floating_point Field = double>
struct EngineSpecification
{
  const Thermochemistry::ThermodynamicTable<Field>* table;
  PropellantFeed<Field> oxidizer;
  PropellantFeed<Field> fuel;
  Field mixture_ratio; ///< of the whole engine, oxidizer over fuel by mass
  EngineCycle<Field> cycle;
  Efficiencies<Field> efficiencies;
  PressureLosses<Field> pressure_losses;
  JacketHeat<Field> jacket_heat;
  GasModel<Field> oxidizer_rich_gas;
  GasModel<Field> fuel_rich_gas;
  MainNozzle<Field> nozzle;
};

/// The gas of one turbine at an operating point.
template <std::floating_point Field = double>
struct TurbinePoint
{
  Field mixture_ratio; ///< of the gas, oxidizer over fuel; 0 for heated fuel
  Field inlet_pressure; ///< of the burner and of the turbine inlet, Pa
  Field outlet_pressure; ///< Pa
};

/// All that has to be known to go through the engine once.
template <std::floating_point Field = double>
struct OperatingPoint
{
  Field mass_flow; ///< of the whole engine, kg/s
  Field chamber_pressure; ///< Pa
  Field mixture_ratio; ///< of the whole engine
  std::optional<TurbinePoint<Field>> oxidizer_rich;
  /// Of the fuel-rich preburner, the gas generator or the heated fuel.
  std::optional<TurbinePoint<Field>> fuel_rich;
  /// Flow of the gas generator over that of the engine; 0 without one.
  Field generator_fraction;
  Field oxidizer_discharge_pressure; ///< behind the oxidizer pump, Pa
  Field fuel_discharge_pressure; ///< behind the fuel pump, Pa
  /// Behind the kick pump of a staged combustion engine, Pa.
  Field kick_discharge_pressure;
};

/// Where the propellants go, kg/s.
template <std::floating_point Field = double>
struct Flows
{
  Field oxidizer;
  Field fuel;
  Field oxidizer_to_oxidizer_rich;
  Field oxidizer_to_fuel_rich;
  Field oxidizer_to_chamber;
  Field fuel_to_oxidizer_rich;
  Field fuel_to_fuel_rich;
  Field fuel_to_chamber;
  Field jacket; ///< the part of the fuel that cools the chamber first
};

/// A turbine and its gas.
template <std::floating_point Field = double>
struct TurbineDuty
{
  Drive drive;
  Field mixture_ratio; ///< of the gas
  Field mass_flow; ///< through the turbine, kg/s
  GasPoint<Field> inlet;
  GasPoint<Field> outlet;
  Field pump_power; ///< what the pumps on its shaft take, W

  /// Shaft work per mass of gas, J/kg.
  Field specific_work() const
  {
    return inlet.specific_enthalpy - outlet.specific_enthalpy;
  }

  /// W.
  Field power() const
  {
    return mass_flow * specific_work();
  }

  /// Turbine over pump power, less one: zero in a steady state.
  Field surplus() const
  {
    return power() / pump_power - static_cast<Field>(1);
  }

  /// Inlet over outlet pressure.
  Field pressure_ratio() const
  {
    return inlet.pressure / outlet.pressure;
  }
};

/// What enters the thrust chamber.
template <std::floating_point Field = double>
struct ChamberInflow
{
  Field mass_flow; ///< kg/s
  Field mixture_ratio; ///< oxidizer over fuel, by mass
  /// J/kg after the walls have taken their heat, heats of formation included:
  /// the stagnation enthalpy in the nozzle.
  Field specific_enthalpy;
};

/// An engine at one operating point.
template <std::floating_point Field = double>
struct EngineState
{
  OperatingPoint<Field> point;
  Flows<Field> flows;
  PumpDuty<Field> oxidizer_pump;
  PumpDuty<Field> fuel_pump;
  /// Of the fuel in the oxidizer-rich and of the oxidizer in the fuel-rich
  /// cycle.
  std::optional<PumpDuty<Field>> kick_pump;
  Field jacket_heat_flow; ///< heat flow through the walls, W
  Field jacket_outlet_enthalpy; ///< of the fuel behind the jacket, J/kg
  std::optional<TurbineDuty<Field>> oxidizer_rich;
  std::optional<TurbineDuty<Field>> fuel_rich;
  ChamberInflow<Field> chamber;

  /// The turbines the engine has, the oxidizer-rich one first.
  std::vector<TurbineDuty<Field>> turbines() const
  {
    std::vector<TurbineDuty<Field>> all {};
    for (const auto& turbine : {oxidizer_rich, fuel_rich})
    {
      if (turbine)
      {
        all.push_back(*turbine);
      }
    }
    return all;
  }

  /// Taken by all pumps, W.
  Field pump_power() const
  {
    return oxidizer_pump.power() + fuel_pump.power() +
      (kick_pump ? kick_pump->power() : static_cast<Field>(0));
  }
};

/// The nozzle behind the turbine of a gas generator engine.
template <std::floating_point Field = double>
struct TurbineExhaust
{
  Field mass_flow; ///< kg/s
  Field vacuum_exhaust_velocity; ///< delivered thrust over mass flow, m/s
  Field throat_area; ///< m^2
  Field exit_area; ///< m^2
};

/// Thrust, flow and size.
template <std::floating_point Field = double>
struct Performance
{
  Field mass_flow; ///< of the whole engine, kg/s
  Field chamber_temperature; ///< nozzle stagnation temperature, K
  Field characteristic_velocity; ///< delivered, m/s
  Field ideal_vacuum_thrust_coefficient; ///< shifting
  /// Delivered vacuum thrust of the main nozzle over its mass flow, m/s.
  Field chamber_vacuum_exhaust_velocity;
  Field throat_area; ///< m^2
  Field exit_area; ///< m^2
  std::optional<TurbineExhaust<Field>> turbine_exhaust;
  Field vacuum_thrust; ///< of both nozzles, N

  /// Of both nozzles, m^2.
  Field whole_exit_area() const
  {
    return exit_area +
      (turbine_exhaust ? turbine_exhaust->exit_area : static_cast<Field>(0));
  }

  /// Against `ambient_pressure`, Pa, both nozzles flowing full, N.
  Field thrust(const Field ambient_pressure) const
  {
    return vacuum_thrust - ambient_pressure * whole_exit_area();
  }

  /// Of the whole engine, s.
  Field specific_impulse(const Field ambient_pressure) const
  {
    return thrust(ambient_pressure) /
      (mass_flow * static_cast<Field>(Thermochemistry::STANDARD_GRAVITY));
  }

  /// Of the main thrust chamber alone in vacuum, s.
  Field chamber_vacuum_specific_impulse() const
  {
    return chamber_vacuum_exhaust_velocity /
      static_cast<Field>(Thermochemistry::STANDARD_GRAVITY);
  }

  /// The chamber pressure over that of the balance at which the thrust against
  /// `ambient_pressure`, Pa, is `thrust_fraction` of the full one, Eq. (10.2).
  /// A throttle range quoted in thrust at sea level is a narrower one in
  /// chamber pressure, because the ambient term does not shrink.
  Field throttle_at_thrust_fraction(
    const Field thrust_fraction,
    const Field ambient_pressure) const
  {
    return (thrust_fraction * thrust(ambient_pressure) +
      ambient_pressure * whole_exit_area()) / vacuum_thrust;
  }
};

/// A validated engine.
template <std::floating_point Field = double>
class Engine
{
  public:

    /// \throws CycleError<Field>::InvalidInput
    explicit Engine(const EngineSpecification<Field>& specification):
      specification_{specification}
    {
      using Details::above_one;
      using Details::fraction;
      using Details::positive;
      const Field one {static_cast<Field>(1)};
      const char* const temperature {"turbine inlet temperature"};
      positive("mixture ratio", specification.mixture_ratio);
      specification.efficiencies.check();
      specification.pressure_losses.check();
      specification.jacket_heat.check();
      const MainNozzle<Field>& nozzle {specification.nozzle};
      if (!(nozzle.area_ratio >= one) || !std::isfinite(nozzle.area_ratio))
      {
        throw typename Error::InvalidInput {
          "nozzle area ratio",
          nozzle.area_ratio};
      }
      fraction(
        "characteristic velocity efficiency",
        nozzle.characteristic_velocity_efficiency);
      fraction(
        "thrust coefficient efficiency",
        nozzle.thrust_coefficient_efficiency);
      std::visit(
        Details::Overloaded {
          [](const PressureFed&) {},
          [temperature](const GasGenerator<Field>& given)
          {
            positive(temperature, given.gas_temperature);
            above_one("turbine pressure ratio", given.turbine_pressure_ratio);
            positive(
              "generator pressure ratio",
              given.generator_pressure_ratio);
            above_one("exhaust nozzle area ratio", given.exhaust_area_ratio);
            fraction("exhaust nozzle efficiency", given.exhaust_efficiency);
          },
          [temperature, one](const Expander<Field>& given)
          {
            positive(temperature, given.highest_temperature);
            Details::not_negative("bypass fraction", given.bypass_fraction);
            fraction(
              "share of the fuel in the turbine",
              one - given.bypass_fraction);
          },
          [temperature](const OxidizerRichStaged<Field>& given)
          {
            positive(temperature, given.gas_temperature);
          },
          [temperature](const FuelRichStaged<Field>& given)
          {
            positive(temperature, given.gas_temperature);
          },
          [temperature](const FullFlow<Field>& given)
          {
            positive(temperature, given.oxidizer_rich_temperature);
            positive(temperature, given.fuel_rich_temperature);
          }},
        specification.cycle);
    }

    /// Without the checks, for a small change of a valid engine: a difference
    /// quotient may take an efficiency of 1 slightly above 1.
    static Engine unchecked(const EngineSpecification<Field>& specification)
    {
      return Engine {specification, Unchecked {}};
    }

    const EngineSpecification<Field>& specification() const
    {
      return specification_;
    }

    /// Whether the engine has this cycle.
    template <typename Kind>
    bool has() const
    {
      return std::holds_alternative<Kind>(specification_.cycle);
    }

    /// Mass balances of the burners (note, section 5).
    Flows<Field> flows(const OperatingPoint<Field>& point) const
    {
      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const Field ratio {point.mixture_ratio};
      const Field oxidizer {point.mass_flow * ratio / (one + ratio)};
      const Field fuel {point.mass_flow / (one + ratio)};
      Flows<Field> flows {
        oxidizer, fuel, zero, zero, oxidizer, zero, zero, fuel, fuel};
      const auto ratio_of =
        [zero](const char* const name, const auto& turbine)
        {
          if (!turbine)
          {
            throw typename Error::InvalidInput {name, zero};
          }
          return turbine->mixture_ratio;
        };
      const auto of_oxidizer_rich = [&point, &ratio_of]()
      {
        return ratio_of("oxidizer-rich turbine", point.oxidizer_rich);
      };
      const auto of_fuel_rich = [&point, &ratio_of]()
      {
        return ratio_of("fuel-rich turbine", point.fuel_rich);
      };
      std::visit(
        Details::Overloaded {
          [](const PressureFed&) {},
          [&](const GasGenerator<Field>&)
          {
            const Field gas_ratio {of_fuel_rich()};
            const Field gas {point.generator_fraction * point.mass_flow};
            flows.oxidizer_to_fuel_rich = gas * gas_ratio / (one + gas_ratio);
            flows.fuel_to_fuel_rich = gas / (one + gas_ratio);
            flows.oxidizer_to_chamber = oxidizer - flows.oxidizer_to_fuel_rich;
            flows.fuel_to_chamber = fuel - flows.fuel_to_fuel_rich;
            flows.jacket = flows.fuel_to_chamber;
          },
          [&](const Expander<Field>&)
          {
            flows.fuel_to_fuel_rich = fuel;
            flows.fuel_to_chamber = zero;
          },
          [&](const OxidizerRichStaged<Field>&)
          {
            flows.oxidizer_to_oxidizer_rich = oxidizer;
            flows.oxidizer_to_chamber = zero;
            flows.fuel_to_oxidizer_rich = oxidizer / of_oxidizer_rich();
            flows.fuel_to_chamber = fuel - flows.fuel_to_oxidizer_rich;
            flows.jacket = flows.fuel_to_chamber;
          },
          [&](const FuelRichStaged<Field>&)
          {
            flows.oxidizer_to_fuel_rich = fuel * of_fuel_rich();
            flows.oxidizer_to_chamber = oxidizer - flows.oxidizer_to_fuel_rich;
            flows.fuel_to_fuel_rich = fuel;
            flows.fuel_to_chamber = zero;
          },
          [&](const FullFlow<Field>&)
          {
            const Field rich {of_oxidizer_rich()};
            const Field lean {of_fuel_rich()};
            if (!(lean < ratio) || !(ratio < rich))
            {
              throw typename Error::MixtureRatioNotBetweenBurners {
                lean,
                ratio,
                rich};
            }
            // Eq. (5.1).
            flows.fuel_to_oxidizer_rich =
              (oxidizer - lean * fuel) / (rich - lean);
            flows.fuel_to_fuel_rich = fuel - flows.fuel_to_oxidizer_rich;
            flows.oxidizer_to_oxidizer_rich =
              rich * flows.fuel_to_oxidizer_rich;
            flows.oxidizer_to_fuel_rich = lean * flows.fuel_to_fuel_rich;
            flows.oxidizer_to_chamber = zero;
            flows.fuel_to_chamber = zero;
            flows.jacket = flows.fuel_to_fuel_rich;
          }},
        specification_.cycle);
      if (!(flows.oxidizer_to_chamber >= zero) ||
        !(flows.fuel_to_chamber >= zero))
      {
        throw typename Error::BurnerTakesTooMuch {
          flows.oxidizer_to_chamber / point.mass_flow,
          flows.fuel_to_chamber / point.mass_flow};
      }
      return flows;
    }

    /// The state of every part at an operating point.
    /// \throws CycleError<Field> for a state that a part refuses.
    EngineState<Field> evaluate(const OperatingPoint<Field>& point) const
    {
      const EngineSpecification<Field>& given {specification_};
      const Efficiencies<Field>& efficiencies {given.efficiencies};
      const Field zero {static_cast<Field>(0)};
      Details::positive("mass flow", point.mass_flow);
      Details::positive("chamber pressure", point.chamber_pressure);
      Details::positive("mixture ratio", point.mixture_ratio);
      const Flows<Field> flows {this->flows(point)};

      const bool pumped {!has<PressureFed>()};
      const PumpDuty<Field> oxidizer_pump {given.oxidizer.pump(
        flows.oxidizer,
        pumped ?
          point.oxidizer_discharge_pressure : given.oxidizer.tank().pressure,
        efficiencies.oxidizer_pump)};
      const PumpDuty<Field> fuel_pump {given.fuel.pump(
        flows.fuel,
        pumped ? point.fuel_discharge_pressure : given.fuel.tank().pressure,
        efficiencies.fuel_pump)};
      const Field oxidizer_enthalpy {
        given.oxidizer.tank_enthalpy() + oxidizer_pump.specific_work};
      const Field fuel_enthalpy {
        given.fuel.tank_enthalpy() + fuel_pump.specific_work};

      std::optional<PumpDuty<Field>> kick_pump {};
      if (has<OxidizerRichStaged<Field>>())
      {
        kick_pump = given.fuel.second_pump(
          fuel_enthalpy,
          fuel_pump.outlet_pressure,
          flows.fuel_to_oxidizer_rich,
          point.kick_discharge_pressure,
          efficiencies.kick_pump);
      }
      else if (has<FuelRichStaged<Field>>())
      {
        kick_pump = given.oxidizer.second_pump(
          oxidizer_enthalpy,
          oxidizer_pump.outlet_pressure,
          flows.oxidizer_to_fuel_rich,
          point.kick_discharge_pressure,
          efficiencies.kick_pump);
      }
      const Field kick_work {kick_pump ? kick_pump->specific_work : zero};

      const Field jacket_heat_flow {
        given.jacket_heat.at(point.chamber_pressure) * point.mass_flow};
      const Field jacket_outlet_enthalpy {
        fuel_enthalpy + jacket_heat_flow / flows.jacket};

      const Field all_pumps {oxidizer_pump.power() + fuel_pump.power() +
        (kick_pump ? kick_pump->power() : zero)};
      const bool is_full_flow {has<FullFlow<Field>>()};
      std::optional<TurbineDuty<Field>> oxidizer_rich {};
      if (point.oxidizer_rich)
      {
        oxidizer_rich = burner_turbine(
          Drive::OxidizerRich,
          *point.oxidizer_rich,
          given.oxidizer_rich_gas,
          given.oxidizer.stream_at(oxidizer_enthalpy),
          given.fuel.stream_at(fuel_enthalpy + kick_work),
          flows.oxidizer_to_oxidizer_rich + flows.fuel_to_oxidizer_rich,
          is_full_flow ? oxidizer_pump.power() : all_pumps);
      }
      std::optional<TurbineDuty<Field>> fuel_rich {};
      if (point.fuel_rich)
      {
        const Field gas_flow {
          flows.oxidizer_to_fuel_rich + flows.fuel_to_fuel_rich};
        if (const auto* const expander =
          std::get_if<Expander<Field>>(&given.cycle))
        {
          fuel_rich = heated_fuel_turbine(
            *point.fuel_rich,
            jacket_outlet_enthalpy,
            expander->highest_temperature,
            flows.fuel * (static_cast<Field>(1) - expander->bypass_fraction),
            all_pumps);
        }
        else if (has<GasGenerator<Field>>())
        {
          // The generator is fed from behind the pumps, before the jacket.
          fuel_rich = burner_turbine(
            Drive::GasGenerator,
            *point.fuel_rich,
            given.fuel_rich_gas,
            given.oxidizer.stream_at(oxidizer_enthalpy),
            given.fuel.stream_at(fuel_enthalpy),
            gas_flow,
            all_pumps);
        }
        else
        {
          fuel_rich = burner_turbine(
            Drive::FuelRich,
            *point.fuel_rich,
            given.fuel_rich_gas,
            given.oxidizer.stream_at(oxidizer_enthalpy + kick_work),
            given.fuel.stream_at(jacket_outlet_enthalpy),
            gas_flow,
            is_full_flow ? fuel_pump.power() : all_pumps);
        }
      }

      return EngineState<Field> {
        point,
        flows,
        oxidizer_pump,
        fuel_pump,
        kick_pump,
        jacket_heat_flow,
        jacket_outlet_enthalpy,
        oxidizer_rich,
        fuel_rich,
        chamber_inflow(
          flows,
          oxidizer_enthalpy,
          jacket_outlet_enthalpy,
          jacket_heat_flow,
          oxidizer_rich,
          fuel_rich)};
    }

    /// One kilogram of what enters the thrust chamber.
    Thermochemistry::PropellantStream<Field> chamber_stream(
      const EngineState<Field>& state) const
    {
      Details::positive("chamber mixture ratio", state.chamber.mixture_ratio);
      const auto mixture = Thermochemistry::PropellantStream<Field>::mixed(
        specification_.oxidizer.datum(),
        specification_.fuel.datum(),
        state.chamber.mixture_ratio);
      return mixture.with_added_enthalpy(
        state.chamber.specific_enthalpy - mixture.specific_enthalpy);
    }

    /// Thrust and nozzle areas: ideal shifting expansion times the two
    /// efficiencies, and the exhaust nozzle of a gas generator engine.
    Performance<Field> performance(const EngineState<Field>& state) const
    {
      const MainNozzle<Field>& nozzle {specification_.nozzle};
      const auto ideal = Thermochemistry::rocket_performance(
        *specification_.table,
        chamber_stream(state),
        state.point.chamber_pressure,
        Thermochemistry::NozzleExit<Field>::area_ratio(nozzle.area_ratio),
        Thermochemistry::ExpansionChemistry::Shifting,
        Thermochemistry::CarbonPhase::GasOnly);
      if (!ideal.chamber.is_converged() || !ideal.exit.state.is_converged())
      {
        throw typename Error::Thermochemistry {"thrust chamber", ideal.status};
      }
      const Field delivered {ideal.characteristic_velocity *
        nozzle.characteristic_velocity_efficiency};
      const Field coefficient {ideal.vacuum_thrust_coefficient()};
      const Field chamber_velocity {
        delivered * coefficient * nozzle.thrust_coefficient_efficiency};
      const Field throat_area {
        state.chamber.mass_flow * delivered / state.point.chamber_pressure};
      const std::optional<TurbineExhaust<Field>> exhaust {
        turbine_exhaust(state)};
      Field vacuum_thrust {state.chamber.mass_flow * chamber_velocity};
      if (exhaust)
      {
        vacuum_thrust += exhaust->mass_flow * exhaust->vacuum_exhaust_velocity;
      }
      return Performance<Field> {
        state.point.mass_flow,
        ideal.chamber.temperature,
        delivered,
        coefficient,
        chamber_velocity,
        throat_area,
        nozzle.area_ratio * throat_area,
        exhaust,
        vacuum_thrust};
    }

  private:

    using Error = CycleError<Field>;

    struct Unchecked
    {};

    Engine(const EngineSpecification<Field>& specification, const Unchecked):
      specification_{specification}
    {}

    static void check_expansion(
      const Drive drive,
      const TurbinePoint<Field>& turbine)
    {
      Details::positive("turbine outlet pressure", turbine.outlet_pressure);
      if (!(turbine.inlet_pressure > turbine.outlet_pressure))
      {
        throw typename Error::NoExpansion {
          drive,
          turbine.inlet_pressure,
          turbine.outlet_pressure};
      }
    }

    Field turbine_efficiency(const Drive drive) const
    {
      return drive == Drive::OxidizerRich ?
        specification_.efficiencies.oxidizer_rich_turbine :
        specification_.efficiencies.fuel_rich_turbine;
    }

    TurbineDuty<Field> burner_turbine(
      const Drive drive,
      const TurbinePoint<Field>& turbine,
      const GasModel<Field>& model,
      const Thermochemistry::PropellantStream<Field>& oxidizer,
      const Thermochemistry::PropellantStream<Field>& fuel,
      const Field mass_flow,
      const Field pump_power) const
    {
      check_expansion(drive, turbine);
      const char* const place {
        drive == Drive::OxidizerRich ? "oxidizer-rich preburner" :
          drive == Drive::GasGenerator ? "gas generator" :
          "fuel-rich preburner"};
      const BurnerGas<Field> burnt {burn(
        *specification_.table,
        model,
        oxidizer,
        fuel,
        specification_.fuel.species(),
        turbine.mixture_ratio,
        turbine.inlet_pressure,
        place)};
      return TurbineDuty<Field> {
        drive,
        turbine.mixture_ratio,
        mass_flow,
        burnt.state,
        burnt.gas.expand(
          burnt.state,
          turbine.outlet_pressure,
          turbine_efficiency(drive)),
        pump_power};
    }

    TurbineDuty<Field> heated_fuel_turbine(
      const TurbinePoint<Field>& turbine,
      const Field specific_enthalpy,
      const Field highest_temperature,
      const Field mass_flow,
      const Field pump_power) const
    {
      const Drive drive {Drive::HeatedFuel};
      const char* const place {"turbine of the heated fuel"};
      check_expansion(drive, turbine);
      const PropellantReference<Field>& fluid {specification_.fuel.fluid()};
      const Field formation {specification_.fuel.datum().specific_enthalpy};
      const auto state_at = [&fluid, place](const Field h, const Field p)
      {
        return Details::at_place<Field>(
          place,
          [&fluid, h, p]()
          {
            return fluid.state_at_enthalpy(h, p).single_phase();
          });
      };
      const Propellants::FluidState<Field> inlet {
        state_at(specific_enthalpy - formation, turbine.inlet_pressure)};
      if (inlet.temperature > highest_temperature)
      {
        throw typename Error::TurbineTemperatureLimit {
          inlet.temperature,
          highest_temperature};
      }
      const Field end {Details::at_place<Field>(
        place,
        [&fluid, &inlet, &turbine]()
        {
          return fluid.isentropic_enthalpy(
            inlet.specific_entropy,
            turbine.outlet_pressure);
        })};
      const Field work {
        turbine_efficiency(drive) * (inlet.specific_enthalpy - end)};
      const Propellants::FluidState<Field> outlet {
        state_at(inlet.specific_enthalpy - work, turbine.outlet_pressure)};
      return TurbineDuty<Field> {
        drive,
        static_cast<Field>(0),
        mass_flow,
        GasPoint<Field>::of_fluid(inlet, formation),
        GasPoint<Field>::of_fluid(outlet, formation),
        pump_power};
    }

    /// Everything that reaches the injector, less what the walls take.
    ChamberInflow<Field> chamber_inflow(
      const Flows<Field>& flows,
      const Field oxidizer_enthalpy,
      const Field jacket_outlet_enthalpy,
      const Field jacket_heat_flow,
      const std::optional<TurbineDuty<Field>>& oxidizer_rich,
      const std::optional<TurbineDuty<Field>>& fuel_rich) const
    {
      Field enthalpy_flow {flows.oxidizer_to_chamber * oxidizer_enthalpy +
        flows.fuel_to_chamber * jacket_outlet_enthalpy - jacket_heat_flow};
      Field oxidizer {flows.oxidizer_to_chamber};
      Field fuel {flows.fuel_to_chamber};
      if (!has<GasGenerator<Field>>())
      {
        oxidizer +=
          flows.oxidizer_to_oxidizer_rich + flows.oxidizer_to_fuel_rich;
        fuel += flows.fuel_to_oxidizer_rich + flows.fuel_to_fuel_rich;
        for (const auto& turbine : {oxidizer_rich, fuel_rich})
        {
          if (turbine)
          {
            enthalpy_flow +=
              turbine->mass_flow * turbine->outlet.specific_enthalpy;
          }
        }
        if (const auto* const expander =
          std::get_if<Expander<Field>>(&specification_.cycle))
        {
          enthalpy_flow +=
            flows.fuel * expander->bypass_fraction * jacket_outlet_enthalpy;
        }
      }
      const Field mass_flow {oxidizer + fuel};
      return ChamberInflow<Field> {
        mass_flow,
        oxidizer / fuel,
        enthalpy_flow / mass_flow};
    }

    /// The gas behind the turbine of a gas generator, expanded as a perfect gas
    /// with the properties it has there.
    std::optional<TurbineExhaust<Field>> turbine_exhaust(
      const EngineState<Field>& state) const
    {
      const auto* const generator =
        std::get_if<GasGenerator<Field>>(&specification_.cycle);
      if (!generator || !state.fuel_rich)
      {
        return std::nullopt;
      }
      const GasPoint<Field>& gas {state.fuel_rich->outlet};
      const Field gamma {gas.isentropic_exponent};
      const Field velocity {Nozzle::characteristic_velocity(
        gas.pressure / (gas.density * gas.temperature),
        gas.temperature,
        gamma)};
      if (!(gamma > static_cast<Field>(1)))
      {
        throw typename Error::InvalidInput {
          "isentropic exponent of the turbine exhaust",
          gamma};
      }
      const Nozzle::NozzleExpansion<Field> expansion {
        generator->exhaust_area_ratio,
        gamma};
      const Field throat_area {
        state.fuel_rich->mass_flow * velocity / gas.pressure};
      return TurbineExhaust<Field> {
        state.fuel_rich->mass_flow,
        generator->exhaust_efficiency * velocity *
          expansion.vacuum_thrust_coefficient(),
        throat_area,
        generator->exhaust_area_ratio * throat_area};
    }

    EngineSpecification<Field> specification_;
};

} // namespace Cycle
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_ENGINE_H
