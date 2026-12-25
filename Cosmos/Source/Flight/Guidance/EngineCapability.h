//------------------------------------------------------------------------------
/// \file EngineCapability.h
/// \brief What the engines in use can do together, in the form guidance needs.
///
/// A nozzle that flows full gives F = throttle F_vacuum - p_a A_e, with throttle
/// the chamber pressure over the design chamber pressure: the thrust equation
/// with the momentum and exit-pressure terms, both proportional to chamber
/// pressure, collected in F_vacuum. A separated nozzle does better than this
/// line; guidance then errs on the side of asking for more throttle.
///
/// Rust twin: cosmos_flight::guidance::engine_capability.
//------------------------------------------------------------------------------
#ifndef FLIGHT_GUIDANCE_ENGINE_CAPABILITY_H
#define FLIGHT_GUIDANCE_ENGINE_CAPABILITY_H

#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <stdexcept>

namespace Flight
{
namespace Guidance
{

template <std::floating_point Field = double>
struct EngineCapability
{
  Field vacuum_thrust; ///< N, at the design chamber pressure
  Field exit_area; ///< m^2, exit areas added up
  Field mass_flow; ///< kg/s, at the design chamber pressure
  /// Least and greatest chamber pressure over the design chamber pressure.
  Field minimum_throttle;
  Field maximum_throttle;

  /// N, at a throttle setting and an ambient pressure in Pa.
  COSMOS_HOST_DEVICE Field thrust(
    const Field throttle,
    const Field ambient_pressure) const
  {
    return throttle * vacuum_thrust - ambient_pressure * exit_area;
  }

  /// The throttle that gives a thrust in N, held inside the throttle range. The
  /// engines cannot give less than the least throttle without shutting down, so
  /// a small demand returns more thrust than asked for.
  COSMOS_HOST_DEVICE Field throttle_for_thrust(
    const Field demanded_thrust,
    const Field ambient_pressure) const
  {
    const Field throttle {
      (demanded_thrust + ambient_pressure * exit_area) / vacuum_thrust};
    const Field raised {
      throttle > minimum_throttle ? throttle : minimum_throttle};
    return raised < maximum_throttle ? raised : maximum_throttle;
  }

  /// m/s, vacuum thrust over mass flow. It does not depend on the throttle.
  COSMOS_HOST_DEVICE Field vacuum_exhaust_velocity() const
  {
    return vacuum_thrust / mass_flow;
  }
};

/// The validated constructor. Host only.
template <std::floating_point Field>
EngineCapability<Field> make_engine_capability(
  const Field vacuum_thrust,
  const Field exit_area,
  const Field mass_flow,
  const Field minimum_throttle,
  const Field maximum_throttle)
{
  const auto positive = [](const Field value, const char* const name)
  {
    if (!(value > static_cast<Field>(0)) || !std::isfinite(value))
    {
      throw std::invalid_argument(name);
    }
  };
  if (!(exit_area >= static_cast<Field>(0)) || !std::isfinite(exit_area))
  {
    throw std::invalid_argument("exit_area");
  }
  positive(vacuum_thrust, "vacuum_thrust");
  positive(mass_flow, "mass_flow");
  positive(minimum_throttle, "minimum_throttle");
  positive(maximum_throttle, "maximum_throttle");
  if (minimum_throttle > maximum_throttle)
  {
    throw std::invalid_argument("throttle range");
  }
  return EngineCapability<Field> {
    vacuum_thrust,
    exit_area,
    mass_flow,
    minimum_throttle,
    maximum_throttle};
}

} // namespace Guidance
} // namespace Flight

#endif // FLIGHT_GUIDANCE_ENGINE_CAPABILITY_H
