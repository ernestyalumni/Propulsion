//------------------------------------------------------------------------------
/// \file SurfaceActuator.h
/// \brief The actuator of an aerodynamic surface: a first-order lag behind the
///   command, a limit on the rate, and two stops. Its motion under a held
///   command is known in closed form.
///
/// Derivation: documents/derivations/SixDegreeOfFreedomFlight.md, section 5.3.
/// Rust twin: cosmos_flight::simulation::surface_actuator.
//------------------------------------------------------------------------------
#ifndef FLIGHT_SIMULATION_SURFACE_ACTUATOR_H
#define FLIGHT_SIMULATION_SURFACE_ACTUATOR_H

#include "Aerodynamics/Blending.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <stdexcept>
#include <type_traits>

namespace Flight
{
namespace Simulation
{

/// How the deflection of a flap or a fin follows its command.
template <std::floating_point Field = double>
struct SurfaceActuator
{
  Field time_constant_; // s
  Field rate_limit_; // rad/s
  Field lower_stop_; // rad
  Field upper_stop_; // rad

  /// `time_constant` in s, `rate_limit` in rad/s, the stops in rad. Host only.
  /// Throws std::invalid_argument for a lag or a rate that is not positive and
  /// finite, and for stops that leave no room.
  static SurfaceActuator make(
    const Field time_constant,
    const Field rate_limit,
    const Field lower_stop,
    const Field upper_stop)
  {
    const Field zero {static_cast<Field>(0)};
    if (!(time_constant > zero) || !std::isfinite(time_constant) ||
      !(rate_limit > zero) || !std::isfinite(rate_limit))
    {
      throw std::invalid_argument(
        "a surface actuator needs a positive lag and rate limit");
    }
    if (!std::isfinite(lower_stop) || !std::isfinite(upper_stop) ||
      !(lower_stop < upper_stop))
    {
      throw std::invalid_argument(
        "the stops of a surface actuator must be finite and in order");
    }
    return SurfaceActuator {time_constant, rate_limit, lower_stop, upper_stop};
  }

  COSMOS_HOST_DEVICE Field time_constant() const { return time_constant_; }
  COSMOS_HOST_DEVICE Field rate_limit() const { return rate_limit_; }
  COSMOS_HOST_DEVICE Field lower_stop() const { return lower_stop_; }
  COSMOS_HOST_DEVICE Field upper_stop() const { return upper_stop_; }

  /// `deflection` moved between the stops. NaN stays NaN.
  COSMOS_HOST_DEVICE Field within_stops(const Field deflection) const
  {
    return Aerodynamics::minimum(
      Aerodynamics::maximum(deflection, lower_stop_), upper_stop_);
  }

  /// The deflection (rad) `duration` seconds after `deflection`, with the
  /// command held: equation (5.4) of the note. Exact, so two calls over half
  /// the time are one call over the whole.
  COSMOS_HOST_DEVICE Field after(
    const Field deflection,
    const Field command,
    const Field duration) const
  {
    const Field zero {static_cast<Field>(0)};
    const Field one {static_cast<Field>(1)};
    const Field target {within_stops(command)};
    const Field distance {target - deflection};
    // Within this distance the lag alone asks for less than the rate limit.
    const Field near {rate_limit_ * time_constant_};
    const Field far {std::abs(distance) - near};
    if (!(far > zero))
    {
      return target - distance * std::exp(-duration / time_constant_);
    }
    const Field direction {distance > zero ? one : -one};
    const Field slewing {far / rate_limit_};
    if (duration <= slewing)
    {
      return deflection + direction * rate_limit_ * duration;
    }
    return target - direction * near *
      std::exp(-(duration - slewing) / time_constant_);
  }
};

static_assert(std::is_trivially_copyable_v<SurfaceActuator<double>>);
static_assert(std::is_aggregate_v<SurfaceActuator<double>>);

} // namespace Simulation
} // namespace Flight

#endif // FLIGHT_SIMULATION_SURFACE_ACTUATOR_H
