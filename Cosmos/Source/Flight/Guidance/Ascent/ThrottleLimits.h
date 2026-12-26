//------------------------------------------------------------------------------
/// \file ThrottleLimits.h
/// \brief Throttle that keeps dynamic pressure and acceleration within limits.
///
/// Derivation: documents/derivations/AscentGuidance.md, section 6. The throttle
/// falls along a cubic from its greatest to its least value while the dynamic
/// pressure passes through a band below its limit; another throttle gives the
/// largest thrust over mass; a smooth minimum joins the two.
///
/// Rust twin: cosmos_flight::guidance::ascent, throttle_limits.rs.
//------------------------------------------------------------------------------
#ifndef FLIGHT_GUIDANCE_ASCENT_THROTTLE_LIMITS_H
#define FLIGHT_GUIDANCE_ASCENT_THROTTLE_LIMITS_H

#include "Flight/Guidance/Ascent/Common.h"
#include "Flight/Guidance/EngineCapability.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <stdexcept>
#include <type_traits>

namespace Flight
{
namespace Guidance
{
namespace Ascent
{

/// What the structure stands, and how softly the throttle approaches it.
template <std::floating_point Field = double>
struct LoadLimits
{
  /// Pa. At this dynamic pressure the engines run at their least throttle.
  Field largest_dynamic_pressure;
  /// Pa. The throttle starts to fall this far below the largest dynamic
  /// pressure. Eq. (6.3) gives the speed of the loop, which the lag of the
  /// engines bounds.
  Field dynamic_pressure_fade;
  /// m/s^2, of thrust over mass. The structure feels a little less, by the
  /// drag.
  Field largest_acceleration;
  /// The width in throttle over which one limit takes over from the other,
  /// Eq. (6.5).
  Field throttle_fade;

  /// Host only. A limit that does not matter is a large number.
  /// \throws std::invalid_argument unless all are positive and finite and the
  ///   fade of the dynamic pressure is at most its largest value.
  static LoadLimits create(
    const Field largest_dynamic_pressure,
    const Field dynamic_pressure_fade,
    const Field largest_acceleration,
    const Field throttle_fade)
  {
    const LoadLimits limits {
      Details::checked_positive(
        largest_dynamic_pressure, "largest_dynamic_pressure"),
      Details::checked_positive(dynamic_pressure_fade, "dynamic_pressure_fade"),
      Details::checked_positive(largest_acceleration, "largest_acceleration"),
      Details::checked_positive(throttle_fade, "throttle_fade")};
    if (dynamic_pressure_fade > largest_dynamic_pressure)
    {
      throw std::invalid_argument("dynamic_pressure_fade");
    }
    return limits;
  }
};

/// The throttle, and whether it is enough.
template <std::floating_point Field = double>
struct ThrottleCommand
{
  Field throttle; ///< between the least and the greatest of the engines
  /// False when thrust over mass exceeds its limit even at the least throttle.
  /// Engines then have to be shut down.
  bool acceleration_limit_holds;
};

/// A minimum of two numbers with a continuous slope, Eq. (6.5): never above the
/// lesser one, equal to it once they differ by `width`, and below it by at most
/// a quarter of `width`.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field smooth_minimum(
  const Field a,
  const Field b,
  const Field width)
{
  const Field overlap {
    Details::larger(width - std::abs(a - b), static_cast<Field>(0))};
  return Details::smaller(a, b) -
    overlap * overlap / (static_cast<Field>(4) * width);
}

/// The greatest throttle that respects both limits, Eqs. (6.1), (6.4) and
/// (6.6). `mass` in kg, `ambient_pressure` and `dynamic_pressure` in Pa.
template <std::floating_point Field>
COSMOS_HOST_DEVICE ThrottleCommand<Field> limited_throttle(
  const LoadLimits<Field>& limits,
  const EngineCapability<Field>& engines,
  const Field mass,
  const Field ambient_pressure,
  const Field dynamic_pressure)
{
  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  const Field two {static_cast<Field>(2)};
  const Field three {static_cast<Field>(3)};
  const Field range {engines.maximum_throttle - engines.minimum_throttle};
  const Field fade {Details::smaller(
    Details::larger(
      one + (dynamic_pressure - limits.largest_dynamic_pressure) /
        limits.dynamic_pressure_fade,
      zero),
    one)};
  const Field step {fade * fade * (three - two * fade)};
  const Field for_dynamic_pressure {engines.maximum_throttle - range * step};

  // Not throttle_for_thrust, which is held inside the range: cut off at the
  // greatest throttle, it would meet the other limit there and lower the
  // throttle all the way up.
  const Field for_acceleration {
    (mass * limits.largest_acceleration +
      ambient_pressure * engines.exit_area) / engines.vacuum_thrust};

  return ThrottleCommand<Field> {
    Details::larger(
      smooth_minimum(
        for_dynamic_pressure, for_acceleration, limits.throttle_fade),
      engines.minimum_throttle),
    for_acceleration >= engines.minimum_throttle};
}

static_assert(std::is_trivially_copyable_v<LoadLimits<double>>);
static_assert(std::is_trivially_copyable_v<ThrottleCommand<double>>);

} // namespace Ascent
} // namespace Guidance
} // namespace Flight

#endif // FLIGHT_GUIDANCE_ASCENT_THROTTLE_LIMITS_H
