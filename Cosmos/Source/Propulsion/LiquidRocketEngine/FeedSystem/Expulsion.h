//------------------------------------------------------------------------------
/// \file Expulsion.h
/// \brief A tank that empties while a regulator holds its pressure with gas
///   from the engines or from a bottle, or while nothing does.
///
/// Derivation: documents/derivations/PropellantFeedSystem.md, sections 3.4, 6
/// and 10.5.
/// Rust twin: cosmos_propulsion::liquid_engine::feed_system::expulsion.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_EXPULSION_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_EXPULSION_H

#include "Numerical/ODE/StateVector.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/FeedSystemError.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/PressurizedTank.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/StoredGas.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/UllageGas.h"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <optional>
#include <variant>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace FeedSystem
{

/// Lets gas in so that the pressure goes to its set value within a time
/// constant. It cannot let gas out.
template <std::floating_point Field = double>
class Regulator
{
  public:

    /// \param set_pressure Of the ullage, Pa.
    /// \param time_constant s.
    /// \param pressure_drop By which the supply has to be above the ullage, Pa.
    /// \throws FeedSystemError<Field>::InvalidArgument.
    Regulator(
      const Field set_pressure,
      const Field time_constant,
      const Field pressure_drop
      ):
      set_pressure_{Details::positive("set pressure", set_pressure)},
      time_constant_{
        Details::positive("regulator time constant", time_constant)},
      pressure_drop_{
        Details::not_negative("regulator pressure drop", pressure_drop)}
    {}

    Field set_pressure() const
    {
      return set_pressure_;
    }

    Field time_constant() const
    {
      return time_constant_;
    }

    Field pressure_drop() const
    {
      return pressure_drop_;
    }

  private:

    Field set_pressure_;
    Field time_constant_;
    Field pressure_drop_;
};

template <std::floating_point Field = double>
struct PressurantSupply
{
  /// Blowdown.
  struct None
  {};

  /// Vapor of the propellant, warmed by the engines.
  struct Autogenous
  {
    Field specific_enthalpy; ///< Where it enters the tank, J/kg.
    Regulator<Field> regulator;
  };

  /// The foreign gas of the tank, from a bottle.
  struct Stored
  {
    GasBottle<Field> bottle;
    Regulator<Field> regulator;
  };

  using Any = std::variant<None, Autogenous, Stored>;
};

template <std::floating_point Field = double>
struct ExpulsionState
{
  TankState<Field> tank;
  std::optional<BottleState<Field>> bottle;
  Field pressurant_supplied; ///< Since the start, kg.
  /// What an adiabatic tank without mass transfer would have taken, kg.
  Field ideal_pressurant;

  /// (3.15). NaN before any liquid has left.
  Field collapse_factor() const
  {
    return pressurant_supplied / ideal_pressurant;
  }

  ExpulsionState add_scaled(
    const Field factor,
    const ExpulsionState& other) const
  {
    return ExpulsionState {
      tank.add_scaled(factor, other.tank),
      bottle && other.bottle ?
        std::optional<BottleState<Field>> {
          bottle->add_scaled(factor, *other.bottle)} :
        bottle,
      pressurant_supplied + factor * other.pressurant_supplied,
      ideal_pressurant + factor * other.ideal_pressurant};
  }
};

template <std::floating_point Field = double>
struct ExpulsionResult
{
  ExpulsionState<Field> end;
  /// Of the ullage at the ends of the steps, the start included, Pa.
  Field lowest_pressure;
  Field highest_pressure;
};

template <
  std::floating_point Field,
  UllageGas<Field> Pressurant,
  PropellantVapor<Field> Vapor>
class Expulsion
{
  public:

    using Tank = PressurizedTank<Field, Pressurant, Vapor>;
    using Supply = PressurantSupply<Field>;
    using State = ExpulsionState<Field>;

    /// \throws FeedSystemError<Field>::InvalidArgument for an enthalpy that is
    ///   not finite.
    Expulsion(const Tank& tank, const typename Supply::Any& supply):
      tank_{tank},
      supply_{supply}
    {
      if (const auto* const gas {
        std::get_if<typename Supply::Autogenous>(&supply_)})
      {
        Details::finite("pressurant enthalpy", gas->specific_enthalpy);
      }
    }

    const Tank& tank() const
    {
      return tank_;
    }

    const typename Supply::Any& supply() const
    {
      return supply_;
    }

    /// \param bottle_state Needed if the gas is stored, forbidden if not.
    /// \throws FeedSystemError<Field>::InvalidArgument.
    State start(
      const TankState<Field>& tank_state,
      const std::optional<BottleState<Field>>& bottle_state) const
    {
      const Field zero {static_cast<Field>(0)};
      const bool stored {
        std::holds_alternative<typename Supply::Stored>(supply_)};
      if (stored != bottle_state.has_value())
      {
        throw typename FeedSystemError<Field>::InvalidArgument {
          "bottle state",
          bottle_state ? bottle_state->mass : zero};
      }
      return State {tank_state, bottle_state, zero, zero};
    }

    /// \param liquid_outflow kg/s.
    /// \param vent_outflow Of the mixed gas, kg/s.
    /// \throws FeedSystemError<Field>::StoredGasExhausted and what the tank
    ///   throws.
    State rates(
      const State& state,
      const Field liquid_outflow,
      const Field vent_outflow) const
    {
      const Field zero {static_cast<Field>(0)};
      const TankCondition<Field> condition {tank_.condition(state.tank)};
      const UllageExchange<Field> exchange {
        tank_.exchange(state.tank, condition)};
      TankFlows<Field> flows {
        liquid_outflow,
        vent_outflow,
        PressurantFlow<Field> {PressurantSpecies::Foreign, zero, zero}};
      State rate {{}, std::nullopt, zero, zero};

      if (const auto* const engine {
        std::get_if<typename Supply::Autogenous>(&supply_)})
      {
        flows.pressurant.species = PressurantSpecies::PropellantVapor;
        flows.pressurant.specific_enthalpy = engine->specific_enthalpy;
        flows.pressurant.mass_flow = regulated_flow(
          state,
          condition,
          exchange,
          flows,
          engine->regulator);
        rate.ideal_pressurant = ideal_flow(
          tank_.vapor(),
          flows,
          condition.pressure);
      }
      else if (const auto* const store {
        std::get_if<typename Supply::Stored>(&supply_)})
      {
        const GasState<Field> gas {
          store->bottle.gas_state(tank_.pressurant(), *state.bottle)};
        flows.pressurant.specific_enthalpy = gas.specific_enthalpy;
        flows.pressurant.mass_flow = regulated_flow(
          state,
          condition,
          exchange,
          flows,
          store->regulator);
        if (flows.pressurant.mass_flow > zero && !(gas.pressure >
          condition.pressure + store->regulator.pressure_drop()))
        {
          throw typename FeedSystemError<Field>::StoredGasExhausted {
            gas.pressure};
        }
        rate.bottle = store->bottle.rates(
          *state.bottle,
          gas,
          flows.pressurant.mass_flow);
        rate.ideal_pressurant = ideal_flow(
          tank_.pressurant(),
          flows,
          condition.pressure);
      }
      rate.tank = tank_.rates(state.tank, condition, exchange, flows).state;
      rate.pressurant_supplied = flows.pressurant.mass_flow;
      return rate;
    }

    /// One step of classical RK4 with constant outflows.
    /// \param time_step s, at most two time constants of a regulator.
    /// \throws FeedSystemError<Field>::InvalidArgument and what rates throws.
    State step(
      const State& state,
      const Field liquid_outflow,
      const Field vent_outflow,
      const Field time_step) const
    {
      Details::not_negative("liquid outflow", liquid_outflow);
      Details::not_negative("vent outflow", vent_outflow);
      Details::positive("time step", time_step);
      const Regulator<Field>* const regulator {this->regulator()};
      if (regulator && time_step >
        static_cast<Field>(longest_step) * regulator->time_constant())
      {
        throw typename FeedSystemError<Field>::InvalidArgument {
          "time step",
          time_step};
      }
      return Numerical::ODE::runge_kutta_4_step_state(
        [this, liquid_outflow, vent_outflow](const Field, const State& y)
        {
          return rates(y, liquid_outflow, vent_outflow);
        },
        static_cast<Field>(0),
        state,
        time_step);
    }

    /// Steps of equal length with a constant outflow and nothing vented.
    /// \param liquid_outflow kg/s.
    /// \param duration s.
    /// \throws as step.
    ExpulsionResult<Field> drain(
      const State& start,
      const Field liquid_outflow,
      const Field duration,
      const std::size_t steps) const
    {
      Details::positive("duration", duration);
      if (steps == 0)
      {
        throw typename FeedSystemError<Field>::InvalidArgument {
          "number of steps",
          static_cast<Field>(0)};
      }
      const Field time_step {duration / static_cast<Field>(steps)};
      const Field first {tank_.condition(start.tank).pressure};
      ExpulsionResult<Field> result {start, first, first};
      for (std::size_t i {0}; i < steps; ++i)
      {
        result.end = step(
          result.end,
          liquid_outflow,
          static_cast<Field>(0),
          time_step);
        const Field pressure {tank_.condition(result.end.tank).pressure};
        result.lowest_pressure = std::min(result.lowest_pressure, pressure);
        result.highest_pressure = std::max(result.highest_pressure, pressure);
      }
      return result;
    }

  private:

    /// In time constants of the regulator. RK4 is stable to 2.785 of them.
    static constexpr double longest_step {2.0};

    const Regulator<Field>* regulator() const
    {
      if (const auto* const engine {
        std::get_if<typename Supply::Autogenous>(&supply_)})
      {
        return &engine->regulator;
      }
      if (const auto* const store {
        std::get_if<typename Supply::Stored>(&supply_)})
      {
        return &store->regulator;
      }
      return nullptr;
    }

    Field regulated_flow(
      const State& state,
      const TankCondition<Field>& condition,
      const UllageExchange<Field>& exchange,
      const TankFlows<Field>& flows,
      const Regulator<Field>& regulator) const
    {
      return tank_.pressurant_flow_for(
        state.tank,
        condition,
        exchange,
        flows,
        (regulator.set_pressure() - condition.pressure) /
          regulator.time_constant());
    }

    /// The integrand of the ideal mass, (3.15).
    template <UllageGas<Field> Gas>
    Field ideal_flow(
      const Gas& gas,
      const TankFlows<Field>& flows,
      const Field pressure) const
    {
      return gas.state_at_enthalpy(
        flows.pressurant.specific_enthalpy,
        pressure).density * flows.liquid_outflow / tank_.liquid().density();
    }

    Tank tank_;
    typename Supply::Any supply_;
};

} // namespace FeedSystem
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_EXPULSION_H
