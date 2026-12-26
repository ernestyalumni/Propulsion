//------------------------------------------------------------------------------
/// \file Flight.h
/// \brief A balanced engine as a flight simulation needs it.
///
/// The flight engine has one gas of constant properties. Its characteristic
/// velocity is the delivered one, and its heat capacity ratio is the one that
/// gives the vacuum thrust coefficient of the shifting expansion, so thrust and
/// mass flow in vacuum are those of the balance.
///
/// Derivation: documents/derivations/EngineCycles.md, section 10.
/// Rust twin: cosmos_propulsion::liquid_engine::cycle::flight.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_FLIGHT_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_FLIGHT_H

#include "Propulsion/LiquidRocketEngine/Cycle/CycleError.h"
#include "Propulsion/LiquidRocketEngine/Cycle/Engine.h"
#include "Propulsion/LiquidRocketEngine/FlightEngine.h"
#include "Propulsion/LiquidRocketEngine/Nozzle/Separation.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/EffectiveGamma.h"

#include <cmath>
#include <concepts>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cycle
{

/// What a steady balance cannot tell.
template <std::floating_point Field = double>
struct ThrottleBehavior
{
  /// Smallest and largest chamber pressure over that of the balance. A range
  /// quoted in thrust at sea level is another one:
  /// Performance::throttle_at_thrust_fraction.
  Field minimum_throttle;
  Field maximum_throttle;
  Field time_constant; ///< first-order lag of the chamber pressure, s
  Nozzle::SeparationCriterion<Field> separation_criterion;
};

/// The flight engine of a balance, sized as `performance` is, Eq. (10.1).
///
/// A gas generator engine is given its whole flow and whole vacuum thrust; the
/// back pressure on the small exhaust nozzle is left out, so its thrust at sea
/// level is p_a A_exhaust too large.
///
/// \throws CycleError<Field>::NoConstantHeatCapacityRatio if no constant ratio
///   gives the thrust; the main nozzle needs an area ratio of 2 or more.
///   std::invalid_argument from make_flight_engine for a throttle behavior that
///   it refuses.
template <std::floating_point Field>
FlightEngine<Field> flight_engine(
  const EngineState<Field>& state,
  const Performance<Field>& performance,
  const ThrottleBehavior<Field>& throttle)
{
  const Field area_ratio {performance.exit_area / performance.throat_area};
  const Field coefficient {performance.ideal_vacuum_thrust_coefficient};
  const Field gamma {Thermochemistry::heat_capacity_ratio_for_thrust(
    coefficient,
    area_ratio)};
  if (!std::isfinite(gamma))
  {
    throw typename CycleError<Field>::NoConstantHeatCapacityRatio {
      coefficient,
      area_ratio};
  }
  const Field chamber_pressure {state.point.chamber_pressure};
  const Field force {chamber_pressure * performance.throat_area};
  const Field efficiency {performance.vacuum_thrust / force /
    Thermochemistry::constant_gamma_vacuum_thrust_coefficient(
      gamma,
      area_ratio)};
  return make_flight_engine(FlightEngineParameters<Field> {
    chamber_pressure,
    performance.throat_area,
    performance.exit_area,
    force / performance.mass_flow,
    gamma,
    efficiency,
    state.point.mixture_ratio,
    throttle.minimum_throttle,
    throttle.maximum_throttle,
    throttle.time_constant,
    throttle.separation_criterion});
}

} // namespace Cycle
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_FLIGHT_H
