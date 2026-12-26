//------------------------------------------------------------------------------
/// \file DesignBalance.h
/// \brief The balance of an engine whose turbine temperatures are given.
///
/// Derivation: documents/derivations/EngineCycles.md, section 6. The equations
/// are in DesignEquations.h.
/// Rust twin: cosmos_propulsion::liquid_engine::cycle::design_balance.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_DESIGN_BALANCE_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_DESIGN_BALANCE_H

#include "Propulsion/LiquidRocketEngine/Cycle/CycleError.h"
#include "Propulsion/LiquidRocketEngine/Cycle/DesignEquations.h"
#include "Propulsion/LiquidRocketEngine/Cycle/Engine.h"
#include "Propulsion/LiquidRocketEngine/Cycle/HighestPressure.h"

#include <concepts>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cycle
{

template <std::floating_point Field = double>
struct TankPressures
{
  Field oxidizer; ///< Pa
  Field fuel; ///< Pa
};

/// The pressures that the tanks of a pressure-fed engine need (Humble Eq. 5.24,
/// without the head of the liquid and the dynamic pressure in the line).
template <std::floating_point Field>
TankPressures<Field> required_tank_pressures(
  const Engine<Field>& engine,
  const Field chamber_pressure)
{
  const std::vector<Field> unused(4, static_cast<Field>(1));
  const DesignEquations<Field> equations {engine};
  const OperatingPoint<Field> point {
    equations.point(chamber_pressure, unused)};
  return TankPressures<Field> {
    point.oxidizer_discharge_pressure,
    point.fuel_discharge_pressure};
}

/// The balanced engine at a chamber pressure in Pa, for a total mass flow of 1
/// kg/s. All flows and powers are proportional to the mass flow, see
/// sized_for_thrust.
///
/// Of the two solutions of a closed cycle it is the one with the lower turbine
/// pressure ratios.
/// \throws CycleError<Field>::PowerLimit if there is none, or what a part
///   refuses. Use double: with float the equations do not close to the
///   tolerance and the answer is Newton.
template <std::floating_point Field>
EngineState<Field> design_balance(
  const Engine<Field>& engine,
  const Field chamber_pressure)
{
  Details::positive("chamber pressure", chamber_pressure);
  const DesignEquations<Field> equations {engine};
  if (equations.unknown_count() == 0)
  {
    const EngineState<Field> state {
      engine.evaluate(equations.point(chamber_pressure, {}))};
    const TankPressures<Field> needed {
      required_tank_pressures(engine, chamber_pressure)};
    const auto require =
      [](const char* const name, const Field pressure, const auto& feed)
      {
        if (pressure > feed.tank().pressure)
        {
          throw typename CycleError<Field>::InvalidInput {
            name,
            feed.tank().pressure};
        }
      };
    const EngineSpecification<Field>& given {engine.specification()};
    require("pressure in the oxidizer tank", needed.oxidizer, given.oxidizer);
    require("pressure in the fuel tank", needed.fuel, given.fuel);
    return state;
  }
  const auto direct = attempt([&equations, chamber_pressure]()
  {
    return equations.solve_at(
      chamber_pressure,
      equations.start(chamber_pressure));
  });
  if (equations.pressure_unknowns().empty())
  {
    if (!direct.value)
    {
      std::rethrow_exception(direct.failure);
    }
    return direct.value->state;
  }
  const Details::SolutionPath<Field> path {equations};
  // Newton may have landed on the other solution, where a higher pressure ratio
  // goes with a lower chamber pressure.
  if (direct.value && path.chamber_pressure_slope(
    chamber_pressure,
    direct.value->solution.unknowns) > static_cast<Field>(0))
  {
    return direct.value->state;
  }
  return path.follow_to(chamber_pressure);
}

/// An engine of a given size.
template <std::floating_point Field = double>
struct SizedEngine
{
  EngineState<Field> state;
  Performance<Field> performance;
};

/// The engine and its nozzles for a `thrust` in N against `ambient_pressure` in
/// Pa, from a balance at any mass flow.
template <std::floating_point Field>
SizedEngine<Field> sized_for_thrust(
  const Engine<Field>& engine,
  const EngineState<Field>& state,
  const Field thrust,
  const Field ambient_pressure)
{
  Details::positive("thrust", thrust);
  const Field factor {
    thrust / engine.performance(state).thrust(ambient_pressure)};
  Details::positive("thrust against the ambient pressure", factor);
  OperatingPoint<Field> point {state.point};
  point.mass_flow *= factor;
  const EngineState<Field> sized {engine.evaluate(point)};
  return SizedEngine<Field> {sized, engine.performance(sized)};
}

} // namespace Cycle
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_DESIGN_BALANCE_H
