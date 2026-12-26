//------------------------------------------------------------------------------
/// \file ThrustProfile.h
/// \brief Thrust in vacuum from now to the cut-off, with a limit on the
///   acceleration.
///
/// Derivation: documents/derivations/AscentGuidance.md, section 7. Three arcs:
/// full throttle, a = c / (T - s); the throttle that holds the limit; the least
/// throttle, a = c / (T - s) again. With x = s / T and
/// R = -ln(1 - x) - x - x^2 / 2, the moments of an arc of constant thrust are
///
///   c (x + x^2 / 2 + R),  c T (x^2 / 2 + R),  c T^2 R.
///
/// Rust twin: cosmos_flight::guidance::ascent, thrust_profile.rs.
//------------------------------------------------------------------------------
#ifndef FLIGHT_GUIDANCE_ASCENT_THRUST_PROFILE_H
#define FLIGHT_GUIDANCE_ASCENT_THRUST_PROFILE_H

#include "Flight/Guidance/Ascent/Common.h"
#include "Flight/Guidance/EngineCapability.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <type_traits>

namespace Flight
{
namespace Guidance
{
namespace Ascent
{

/// Full throttle, held acceleration, least throttle.
inline constexpr int THRUST_ARCS {3};
/// The largest velocity change, in exhaust velocities, for which a duration is
/// given: a mass ratio of e^5 = 148, more than any stage has. It keeps a burn
/// away from the instant at which no mass is left.
inline constexpr double LARGEST_VELOCITY_OVER_EXHAUST_VELOCITY {5.0};
/// Below this fraction of the depletion time the moments of the thrust come
/// from a series, Eq. (7.4), because the closed forms lose their leading
/// digits.
inline constexpr double SERIES_BOUND {0.1};
/// Terms of that series. The first one left out is less than 0.1^16 of the
/// first one.
inline constexpr int SERIES_TERMS {16};

/// Moments of the acceleration a(s) over a burn from s = 0.
template <std::floating_point Field = double>
struct ThrustIntegrals
{
  Field velocity_change; ///< m/s, the integral of a
  Field first_moment; ///< m, the integral of a s
  Field second_moment; ///< m s, the integral of a s^2

  /// s, the mean time of the thrust, Eq. (9.2).
  COSMOS_HOST_DEVICE Field mean_time() const
  {
    return first_moment / velocity_change;
  }

  /// m s, the second moment about the mean time, H of Eq. (9.3).
  COSMOS_HOST_DEVICE Field spread() const
  {
    return second_moment - first_moment * mean_time();
  }
};

namespace Details
{

/// -ln(1 - x) - x - x^2 / 2 for 0 <= x < 1, Eq. (7.4).
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field logarithm_beyond_second_order(const Field x)
{
  const Field one {static_cast<Field>(1)};
  if (x < static_cast<Field>(SERIES_BOUND))
  {
    Field sum {static_cast<Field>(0)};
    for (int k {SERIES_TERMS - 1}; k >= 0; --k)
    {
      sum = sum * x + one / static_cast<Field>(k + 3);
    }
    return sum * x * x * x;
  }
  return -std::log(one - x) - x - static_cast<Field>(0.5) * x * x;
}

} // namespace Details

/// The acceleration that thrust will give, as a function of time only.
///
/// Full throttle until thrust over mass reaches the limit, then the throttle
/// that holds the limit, then the least throttle, with which the acceleration
/// grows again. Arcs may have no duration.
template <std::floating_point Field = double>
struct ThrustProfile
{
  Field mass; ///< kg, now
  Field exhaust_velocity; ///< m/s, the same at every throttle
  Field largest_acceleration; ///< m/s^2, held in the second arc
  /// s from now, when each arc starts. The third one has no end.
  Field start[THRUST_ARCS];
  /// s, mass over mass flow at the start of the first arc.
  Field full_throttle_depletion_time;
  /// s, mass over mass flow at the start of the third arc.
  Field least_throttle_depletion_time;

  /// For a mass in kg now and the largest thrust over mass in m/s^2. A large
  /// number means no limit.
  COSMOS_HOST_DEVICE static ThrustProfile create(
    const EngineCapability<Field>& engines,
    const Field mass,
    const Field largest_acceleration)
  {
    const Field zero {static_cast<Field>(0)};
    const Field exhaust_velocity {engines.vacuum_exhaust_velocity()};
    const Field full_flow {engines.maximum_throttle * engines.mass_flow};
    const Field least_flow {engines.minimum_throttle * engines.mass_flow};
    // kg, at which full thrust and the least thrust give the limit.
    const Field full_mass {
      engines.maximum_throttle * engines.vacuum_thrust / largest_acceleration};
    const Field least_mass {
      engines.minimum_throttle * engines.vacuum_thrust / largest_acceleration};

    const Field first {Details::larger(mass - full_mass, zero) / full_flow};
    const Field second {
      exhaust_velocity / largest_acceleration *
        Details::larger(
          std::log(Details::smaller(mass, full_mass) / least_mass), zero)};
    return ThrustProfile {
      mass,
      exhaust_velocity,
      largest_acceleration,
      {zero, first, first + second},
      mass / full_flow,
      Details::smaller(mass, least_mass) / least_flow};
  }

  /// s, how much of an arc lies in a burn of a duration in s.
  COSMOS_HOST_DEVICE Field arc_duration(
    const int arc,
    const Field duration) const
  {
    const Field end {
      arc + 1 < THRUST_ARCS ?
        Details::smaller(duration, start[arc + 1]) : duration};
    return Details::larger(end - start[arc], static_cast<Field>(0));
  }

  /// m/s^2, at a time in s into an arc.
  COSMOS_HOST_DEVICE Field arc_acceleration(
    const int arc,
    const Field elapsed) const
  {
    return arc == 1 ?
      largest_acceleration :
      exhaust_velocity / (depletion_time(arc) - elapsed);
  }

  /// m/s^2, at a time in s from now.
  COSMOS_HOST_DEVICE Field acceleration(const Field time) const
  {
    const int arc {time < start[1] ? 0 : (time < start[2] ? 1 : 2)};
    return arc_acceleration(arc, time - start[arc]);
  }

  /// Over a burn of a duration in s, Eqs. (7.1) to (7.3).
  COSMOS_HOST_DEVICE ThrustIntegrals<Field> integrals(
    const Field duration) const
  {
    const Field zero {static_cast<Field>(0)};
    const Field half {static_cast<Field>(0.5)};
    const Field two {static_cast<Field>(2)};
    const Field three {static_cast<Field>(3)};
    const Field c {exhaust_velocity};
    ThrustIntegrals<Field> total {zero, zero, zero};
    for (int arc {0}; arc < THRUST_ARCS; ++arc)
    {
      const Field s {arc_duration(arc, duration)};
      if (!(s > zero))
      {
        continue;
      }
      ThrustIntegrals<Field> own {zero, zero, zero};
      if (arc == 1)
      {
        const Field a {largest_acceleration};
        own = ThrustIntegrals<Field> {
          a * s, half * a * s * s, a * s * s * s / three};
      }
      else
      {
        const Field depletion {depletion_time(arc)};
        const Field x {s / depletion};
        const Field third_order {Details::logarithm_beyond_second_order(x)};
        const Field second_order {half * x * x + third_order};
        own = ThrustIntegrals<Field> {
          c * (x + second_order),
          c * depletion * second_order,
          c * depletion * depletion * third_order};
      }
      const Field begin {start[arc]};
      total.velocity_change = total.velocity_change + own.velocity_change;
      total.first_moment =
        total.first_moment + own.first_moment + begin * own.velocity_change;
      total.second_moment =
        total.second_moment + own.second_moment +
        two * begin * own.first_moment +
        begin * begin * own.velocity_change;
    }
    return total;
  }

  /// s, the longest burn that is considered.
  COSMOS_HOST_DEVICE Field longest_duration() const
  {
    return duration_for(
      static_cast<Field>(LARGEST_VELOCITY_OVER_EXHAUST_VELOCITY) *
        exhaust_velocity);
  }

  /// s, the duration of the burn that gives a velocity change in m/s. A change
  /// above LARGEST_VELOCITY_OVER_EXHAUST_VELOCITY counts as that one.
  COSMOS_HOST_DEVICE Field duration_for(const Field velocity_change) const
  {
    const Field one {static_cast<Field>(1)};
    const Field c {exhaust_velocity};
    Field left {Details::smaller(
      velocity_change,
      static_cast<Field>(LARGEST_VELOCITY_OVER_EXHAUST_VELOCITY) * c)};
    const Field full {full_throttle_depletion_time};
    if (start[1] > static_cast<Field>(0))
    {
      const Field gain {c * std::log(full / (full - start[1]))};
      if (left <= gain)
      {
        return full * (one - std::exp(-left / c));
      }
      left = left - gain;
    }
    const Field held {start[2] - start[1]};
    const Field gain {largest_acceleration * held};
    if (left <= gain)
    {
      return start[1] + left / largest_acceleration;
    }
    left = left - gain;
    return start[2] +
      least_throttle_depletion_time * (one - std::exp(-left / c));
  }

  /// kg, after a burn of a duration in s.
  COSMOS_HOST_DEVICE Field mass_after(const Field duration) const
  {
    const Field change {integrals(duration).velocity_change};
    return mass * std::exp(-change / exhaust_velocity);
  }

  /// s, mass over mass flow at the start of an arc of constant thrust.
  COSMOS_HOST_DEVICE Field depletion_time(const int arc) const
  {
    return arc == 0 ?
      full_throttle_depletion_time : least_throttle_depletion_time;
  }
};

static_assert(std::is_trivially_copyable_v<ThrustIntegrals<double>>);
static_assert(std::is_trivially_copyable_v<ThrustProfile<double>>);

} // namespace Ascent
} // namespace Guidance
} // namespace Flight

#endif // FLIGHT_GUIDANCE_ASCENT_THRUST_PROFILE_H
