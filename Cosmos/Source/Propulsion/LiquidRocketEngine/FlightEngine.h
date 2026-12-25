//------------------------------------------------------------------------------
/// \file FlightEngine.h
/// \brief The rocket engine a flight simulation flies: thrust and mass flow
///   from chamber pressure and ambient pressure, from sea level to vacuum,
///   throttled, over-expanded or shut down.
///
/// Derivation: documents/derivations/NozzlePerformance.md, section 6; an
/// equation number in parentheses is one of that note. Thrust: Sutton 9e
/// Eqs. 3-29 to 3-33 (pp. 61-64); separated nozzle: Humble p. 115.
/// Rust twin: cosmos_propulsion::liquid_engine::flight_engine.
///
/// make_flight_engine solves the expensive roots once, on the host. The other
/// functions run inside a CUDA kernel: they do not throw, allocate or iterate
/// to a tolerance.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_FLIGHT_ENGINE_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_FLIGHT_ENGINE_H

#include "Propulsion/LiquidRocketEngine/Nozzle/Performance.h"
#include "Propulsion/LiquidRocketEngine/Nozzle/Separation.h"
#include "Propulsion/SolidRocketMotor/CombustionProducts.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <stdexcept>
#include <type_traits>

namespace Propulsion
{
namespace LiquidRocketEngine
{

/// Least lambda an engine may have. Above it the separated thrust is positive
/// for every law a normal shock admits (section 4.5).
inline constexpr double minimum_momentum_factor {0.5};

/// What defines an engine: the fields of the contract and a separation law. The
/// law has no default, because the sources disagree by a factor of two.
template <std::floating_point Field = double>
struct FlightEngineParameters
{
  Field design_chamber_pressure; ///< Pa, stagnation, at the nozzle entrance
  Field throat_area; ///< m^2
  Field exit_area; ///< m^2
  Field characteristic_velocity; ///< m/s, delivered
  Field heat_capacity_ratio; ///< effective, for the expansion
  /// Delivered over ideal thrust coefficient in vacuum.
  Field thrust_coefficient_efficiency;
  Field mixture_ratio; ///< oxidizer over fuel by mass
  /// Least and greatest chamber pressure over the design chamber pressure.
  Field minimum_throttle;
  Field maximum_throttle;
  Field throttle_time_constant; ///< s, first-order lag of the chamber pressure
  Nozzle::SeparationCriterion<Field> separation_criterion;
};

/// A validated engine. Build it with make_flight_engine: the fields after
/// separation_criterion are derived from the others.
template <std::floating_point Field = double>
struct FlightEngine
{
  Field design_chamber_pressure; ///< Pa, stagnation, at the nozzle entrance
  Field throat_area; ///< m^2
  Field exit_area; ///< m^2
  Field characteristic_velocity; ///< m/s, delivered
  Field heat_capacity_ratio; ///< effective, for the expansion
  /// Delivered over ideal thrust coefficient in vacuum.
  Field thrust_coefficient_efficiency;
  Field mixture_ratio; ///< oxidizer over fuel by mass
  /// Least and greatest chamber pressure over the design chamber pressure.
  Field minimum_throttle;
  Field maximum_throttle;
  Field throttle_time_constant; ///< s, first-order lag of the chamber pressure
  Nozzle::SeparationCriterion<Field> separation_criterion;

  Field expansion_ratio; ///< A_e / A_t
  Field exit_mach_number; ///< M_e
  Field exit_pressure_ratio; ///< pi_e = p_e / p_c, flowing full
  Field vacuum_thrust_coefficient; ///< eta C_v, delivered
  Field momentum_factor; ///< lambda, Eq. (6.1)
  Field critical_pressure_ratio; ///< pi*
  /// The nozzle flows full up to this p_a / p_c, Eq. (4.3).
  Field separation_onset_pressure_ratio;
};

template <std::floating_point Field = double>
struct EngineOutput
{
  Field thrust; ///< N
  Field mass_flow; ///< kg/s
  /// Pa, where the stream leaves the nozzle; ambient when it does not fill it.
  Field exit_pressure;
  /// True when the stream leaves the wall before the exit.
  bool separated;
};

/// The validated constructor. Host only. Throws std::invalid_argument; section
/// 6.5 lists the conditions, each written so that a NaN fails.
template <std::floating_point Field>
FlightEngine<Field> make_flight_engine(
  const FlightEngineParameters<Field>& parameters)
{
  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  const auto require = [](const bool condition, const char* const message)
  {
    if (!condition)
    {
      throw std::invalid_argument(message);
    }
  };
  const auto positive = [zero](const Field value)
  {
    return value > zero && std::isfinite(value);
  };

  require(
    positive(parameters.design_chamber_pressure),
    "the design chamber pressure must be positive and finite");
  require(
    positive(parameters.throat_area),
    "the throat area must be positive and finite");
  require(
    parameters.exit_area >= parameters.throat_area &&
      std::isfinite(parameters.exit_area),
    "the exit area must be finite and no less than the throat area");
  require(
    positive(parameters.characteristic_velocity),
    "the characteristic velocity must be positive and finite");
  require(
    parameters.heat_capacity_ratio > one &&
      std::isfinite(parameters.heat_capacity_ratio),
    "the ratio of specific heats must be finite and above one");
  require(
    parameters.thrust_coefficient_efficiency > zero &&
      parameters.thrust_coefficient_efficiency <= one,
    "the thrust coefficient efficiency must lie in (0, 1]");
  require(
    parameters.mixture_ratio >= zero &&
      std::isfinite(parameters.mixture_ratio),
    "the mixture ratio must be finite and not negative");
  require(
    parameters.minimum_throttle >= zero &&
      parameters.minimum_throttle <= parameters.maximum_throttle &&
      positive(parameters.maximum_throttle),
    "throttle limits need 0 <= minimum <= maximum, 0 < maximum < infinity");
  require(
    positive(parameters.throttle_time_constant),
    "the throttle time constant must be positive and finite");
  require(
    Nozzle::is_valid(parameters.separation_criterion),
    "a separation law needs 0 < coefficient <= 1 and 0 <= exponent <= 1");

  const Nozzle::NozzleExpansion<Field> expansion {
    parameters.exit_area / parameters.throat_area,
    parameters.heat_capacity_ratio};
  const Field momentum_factor {expansion.momentum_factor_from_efficiency(
    parameters.thrust_coefficient_efficiency)};
  require(
    momentum_factor >= static_cast<Field>(minimum_momentum_factor),
    "the thrust coefficient efficiency leaves less than half the momentum");

  const Field critical {SolidRocketMotor::critical_pressure_ratio(
    parameters.heat_capacity_ratio)};
  require(
    Nozzle::admitted_by_normal_shock(
      parameters.separation_criterion,
      parameters.heat_capacity_ratio),
    "the separation law asks for more than a normal shock gives");
  require(
    Nozzle::separated_thrust_coefficient(
      Nozzle::separation_mach_number(
        parameters.separation_criterion,
        critical,
        parameters.heat_capacity_ratio),
      momentum_factor,
      critical,
      parameters.heat_capacity_ratio) > zero,
    "the separation law gives a negative thrust");

  return FlightEngine<Field> {
    parameters.design_chamber_pressure,
    parameters.throat_area,
    parameters.exit_area,
    parameters.characteristic_velocity,
    parameters.heat_capacity_ratio,
    parameters.thrust_coefficient_efficiency,
    parameters.mixture_ratio,
    parameters.minimum_throttle,
    parameters.maximum_throttle,
    parameters.throttle_time_constant,
    parameters.separation_criterion,
    expansion.expansion_ratio(),
    expansion.exit_mach_number(),
    expansion.exit_pressure_ratio(),
    parameters.thrust_coefficient_efficiency *
      expansion.vacuum_thrust_coefficient(),
    momentum_factor,
    critical,
    Nozzle::separation_onset_pressure_ratio(
      parameters.separation_criterion,
      expansion.exit_mach_number(),
      parameters.heat_capacity_ratio)};
}

/// Thrust and flow at a chamber pressure and an ambient pressure p_a >= 0, both
/// in Pa and absolute (section 6.3). A chamber at or below ambient gives
/// exactly zero thrust and flow. A NaN pressure gives a NaN thrust, because it
/// fails every comparison; only a chamber at zero is off whatever surrounds it.
template <std::floating_point Field>
COSMOS_HOST_DEVICE EngineOutput<Field> engine_output(
  const FlightEngine<Field>& engine,
  const Field chamber_pressure,
  const Field ambient_pressure)
{
  const Field zero {static_cast<Field>(0)};
  if (chamber_pressure <= zero || chamber_pressure <= ambient_pressure)
  {
    return EngineOutput<Field> {zero, zero, ambient_pressure, false};
  }
  const Field ambient_pressure_ratio {ambient_pressure / chamber_pressure};
  // p_c A_t in N, and the choked flow p_c A_t / c* in kg/s.
  const Field thrust_scale {chamber_pressure * engine.throat_area};
  const Field choked_mass_flow {thrust_scale / engine.characteristic_velocity};
  if (ambient_pressure_ratio <= engine.separation_onset_pressure_ratio)
  {
    // Full.
    return EngineOutput<Field> {
      engine.vacuum_thrust_coefficient * thrust_scale -
        ambient_pressure * engine.exit_area,
      choked_mass_flow,
      engine.exit_pressure_ratio * chamber_pressure,
      false};
  }
  if (ambient_pressure_ratio > engine.critical_pressure_ratio)
  {
    // Not choked: the jet leaves the wall at the throat.
    return EngineOutput<Field> {
      engine.momentum_factor * Nozzle::unchoked_thrust_coefficient(
          ambient_pressure_ratio,
          engine.heat_capacity_ratio) *
        thrust_scale,
      choked_mass_flow * Nozzle::unchoked_mass_flow_fraction(
        ambient_pressure_ratio,
        engine.heat_capacity_ratio),
      ambient_pressure,
      engine.expansion_ratio > static_cast<Field>(1)};
  }
  // Separated.
  return EngineOutput<Field> {
    thrust_scale * Nozzle::separated_thrust_coefficient(
      Nozzle::separation_mach_number(
        engine.separation_criterion,
        ambient_pressure_ratio,
        engine.heat_capacity_ratio),
      engine.momentum_factor,
      ambient_pressure_ratio,
      engine.heat_capacity_ratio),
    choked_mass_flow,
    ambient_pressure,
    true};
}

/// Pa: off for a throttle at or below zero, otherwise the throttle held to
/// [minimum, maximum] times the design chamber pressure. An engine is off or
/// above its minimum.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field commanded_chamber_pressure(
  const FlightEngine<Field>& engine,
  const Field throttle)
{
  if (throttle <= static_cast<Field>(0))
  {
    return static_cast<Field>(0);
  }
  Field held {throttle};
  if (held < engine.minimum_throttle)
  {
    held = engine.minimum_throttle;
  }
  if (held > engine.maximum_throttle)
  {
    held = engine.maximum_throttle;
  }
  return held * engine.design_chamber_pressure;
}

/// dp_c / dt = (p_command - p_c) / tau_c in Pa/s, the first-order lag of
/// section 6.4.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field chamber_pressure_rate(
  const FlightEngine<Field>& engine,
  const Field chamber_pressure,
  const Field commanded_chamber_pressure)
{
  return (commanded_chamber_pressure - chamber_pressure) /
    engine.throttle_time_constant;
}

// A kernel takes these by value.
static_assert(std::is_trivially_copyable_v<FlightEngine<double>>);
static_assert(std::is_trivially_copyable_v<FlightEngine<float>>);
static_assert(std::is_trivially_copyable_v<EngineOutput<double>>);
static_assert(std::is_trivially_copyable_v<EngineOutput<float>>);

} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_FLIGHT_ENGINE_H
