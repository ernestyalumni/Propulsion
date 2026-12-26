//------------------------------------------------------------------------------
/// \file Raptor.h
/// \brief Raptor as a flight engine: from thrust, specific impulse, chamber
///   pressure and exit diameter to the throat, the efficiency and one heat
///   capacity ratio.
///
/// Derivation: documents/derivations/StarshipConfiguration.md, section 3.
/// Rust twin: cosmos_flight::starship::raptor.
//------------------------------------------------------------------------------
#ifndef FLIGHT_STARSHIP_RAPTOR_H
#define FLIGHT_STARSHIP_RAPTOR_H

#include "Flight/Starship/Data.h"
#include "Flight/Starship/StarshipError.h"
#include "Propulsion/LiquidRocketEngine/FlightEngine.h"
#include "Propulsion/LiquidRocketEngine/Nozzle/Separation.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/EffectiveGamma.h"

#include <cmath>
#include <concepts>
#include <numbers>

namespace Flight
{
namespace Starship
{

/// What the published numbers of an engine imply together.
template <std::floating_point Field = double>
struct RaptorClosure
{
  /// At full throttle, kg/s.
  Field mass_flow;
  /// Delivered, m/s.
  Field characteristic_velocity;
  /// m^2.
  Field throat_area;
  /// m^2.
  Field exit_area;
  /// Delivered over ideal thrust coefficient in vacuum, equation (3.4).
  Field thrust_coefficient_efficiency;
  /// Of the calorically perfect gas with the ideal thrust coefficient of the
  /// reacting one.
  Field heat_capacity_ratio;

  /// Equations (3.1) to (3.5).
  /// \throws StarshipException when a number is not positive, when the exit is
  ///   smaller than twice the throat, or when the engine would be better than
  ///   ideal.
  static RaptorClosure make(const RaptorData<Field>& data)
  {
    for (const Field number :
      {data.vacuum_thrust, data.vacuum_specific_impulse, data.exit_diameter,
        data.chamber_pressure, data.ideal_characteristic_velocity,
        data.characteristic_velocity_efficiency,
        data.ideal_vacuum_thrust_coefficient})
    {
      if (!(number > static_cast<Field>(0)) || !std::isfinite(number))
      {
        throw StarshipException {StarshipError::NonPositiveEngineData};
      }
    }
    RaptorClosure closure {};
    closure.mass_flow = data.vacuum_thrust /
      (static_cast<Field>(STANDARD_GRAVITY) * data.vacuum_specific_impulse);
    closure.characteristic_velocity = data.characteristic_velocity_efficiency *
      data.ideal_characteristic_velocity;
    closure.throat_area = closure.mass_flow * closure.characteristic_velocity /
      data.chamber_pressure;
    closure.exit_area = static_cast<Field>(0.25) * std::numbers::pi_v<Field> *
      data.exit_diameter * data.exit_diameter;
    closure.thrust_coefficient_efficiency = data.vacuum_thrust /
      (data.chamber_pressure * closure.throat_area *
        data.ideal_vacuum_thrust_coefficient);
    if (data.characteristic_velocity_efficiency > static_cast<Field>(1) ||
      closure.thrust_coefficient_efficiency > static_cast<Field>(1))
    {
      throw StarshipException {StarshipError::EngineBetterThanIdeal};
    }
    closure.heat_capacity_ratio = Propulsion::LiquidRocketEngine::
      Thermochemistry::heat_capacity_ratio_for_thrust(
        data.ideal_vacuum_thrust_coefficient,
        closure.exit_area / closure.throat_area);
    if (!std::isfinite(closure.heat_capacity_ratio))
    {
      throw StarshipException {StarshipError::NoHeatCapacityRatio};
    }
    return closure;
  }
};

/// The engine for flight. `throttle_time_constant` in s; the separation law is
/// Stark's, made for thrust-optimized and truncated ideal nozzles like these.
/// \throws std::invalid_argument.
template <std::floating_point Field>
Propulsion::LiquidRocketEngine::FlightEngine<Field> raptor_flight_engine(
  const RaptorData<Field>& data,
  const Field throttle_time_constant)
{
  using namespace Propulsion::LiquidRocketEngine;
  const RaptorClosure<Field> closure {RaptorClosure<Field>::make(data)};
  FlightEngineParameters<Field> parameters {};
  parameters.design_chamber_pressure = data.chamber_pressure;
  parameters.throat_area = closure.throat_area;
  parameters.exit_area = closure.exit_area;
  parameters.characteristic_velocity = closure.characteristic_velocity;
  parameters.heat_capacity_ratio = closure.heat_capacity_ratio;
  parameters.thrust_coefficient_efficiency =
    closure.thrust_coefficient_efficiency;
  parameters.mixture_ratio = data.mixture_ratio;
  parameters.minimum_throttle = data.minimum_throttle;
  parameters.maximum_throttle = static_cast<Field>(1);
  parameters.throttle_time_constant = throttle_time_constant;
  parameters.separation_criterion = Nozzle::SeparationCriterion<Field>::stark();
  return make_flight_engine(parameters);
}

} // namespace Starship
} // namespace Flight

#endif // FLIGHT_STARSHIP_RAPTOR_H
