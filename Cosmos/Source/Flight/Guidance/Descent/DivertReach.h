//------------------------------------------------------------------------------
/// \file DivertReach.h
/// \brief How far from the predicted point the site may lie.
///
/// With p the horizontal part of the thrust P_n that a landing at the natural
/// point asks for now, T the time to the present target and D the distance from
/// that point along the unit vector d, the law aims at the site itself while
///
///   |P_n + (12 D / T^2) d| is within thrust and tilt,
///   |0.4 u T + D d| <= A T^2 / 4,
///   |-p + (48 D / T^2) d| <= tilt rate |P_n| T.                         (9.3)
///
/// Derivation: documents/derivations/EntryAndLandingGuidance.md, section 9.
/// Rust twin: cosmos_flight::guidance::descent::divert_reach.
//------------------------------------------------------------------------------
#ifndef FLIGHT_GUIDANCE_DESCENT_DIVERT_REACH_H
#define FLIGHT_GUIDANCE_DESCENT_DIVERT_REACH_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Flight/Guidance/Descent/Common.h"
#include "Flight/Guidance/Descent/LandingBurn.h"
#include "Flight/Guidance/Descent/LandingGuidance.h"
#include "Flight/Guidance/Descent/LandingSite.h"
#include "Flight/Guidance/EngineCapability.h"
#include "Flight/Guidance/NavigationState.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <cstddef>

namespace Flight
{
namespace Guidance
{
namespace Descent
{

/// Halvings of the interval for the moment at which the farthest flight begins
/// to brake.
inline constexpr std::size_t REACH_BISECTIONS {50};

/// Horizontal distances from the point where the burn comes down when it does
/// not divert.
template <std::floating_point Field = double>
struct DivertReach
{
  /// m, up to which the landing law aims at the site from the beginning and has
  /// the thrust and the tilt for it: equation (9.3).
  Field within_limits;
  /// m, beyond which no law reaches the site in the time of the burn: equation
  /// (9.5). Zero when no flight within the limits comes to rest.
  Field greatest;
};

namespace Details
{

/// The positive root of A^2 + 2 A along = room, zero without room.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field room_along(const Field along, const Field room)
{
  return room > static_cast<Field>(0) ?
    std::sqrt(along * along + room) - along : static_cast<Field>(0);
}

/// A place in m and a speed in m/s.
template <std::floating_point Field>
struct Flown
{
  Field place;
  Field speed;
};

/// The outcome of DivertLine::greatest_displacement.
template <std::floating_point Field>
struct FarthestFlight
{
  bool exists; ///< a motion within the limits comes to rest in the time
  Field displacement; ///< m
};

/// The motions along one line that start with an acceleration, stay within a
/// greatest one and a greatest rate, and end at rest with no acceleration.
template <std::floating_point Field>
struct DivertLine
{
  Field start; ///< m/s^2, now, no larger than the greatest one
  Field speed; ///< m/s, now
  Field greatest; ///< m/s^2, either way
  Field rate; ///< m/s^3, either way, above zero
  Field time; ///< s

  /// Where the profile ends that rises to its peak, passes through zero at
  /// `crossing` s, falls to its trough and comes back to zero.
  COSMOS_HOST_DEVICE Flown<Field> flown(const Field crossing) const
  {
    constexpr std::size_t KNOTS {6};
    const Field zero {static_cast<Field>(0)};
    const Field two {static_cast<Field>(2)};
    const Field six {static_cast<Field>(6)};
    const Field peak {smaller((start + rate * crossing) / two, greatest)};
    const Field trough {smaller(rate * (time - crossing) / two, greatest)};
    const Field accelerations[KNOTS] {
      start, peak, peak, -trough, -trough, zero};
    const Field times[KNOTS] {
      zero, (peak - start) / rate, crossing - peak / rate,
      crossing + trough / rate, time - trough / rate, time};
    Flown<Field> now {zero, speed};
    for (std::size_t i {1}; i < KNOTS; ++i)
    {
      const Field before {accelerations[i - 1]};
      const Field after {accelerations[i]};
      const Field step {times[i] - times[i - 1]};
      now.place = now.place +
        step * (now.speed + step * (two * before + after) / six);
      now.speed = now.speed + step * (before + after) / two;
    }
    return now;
  }

  /// Equation (9.4).
  COSMOS_HOST_DEVICE FarthestFlight<Field> greatest_displacement() const
  {
    const Field zero {static_cast<Field>(0)};
    // The speed at the end grows with the time of the crossing.
    Field early {start / rate};
    Field late {time};
    if (!(early <= late && flown(early).speed <= zero &&
      flown(late).speed >= zero))
    {
      return FarthestFlight<Field> {false, zero};
    }
    for (std::size_t i {0}; i < REACH_BISECTIONS; ++i)
    {
      const Field middle {early + (late - early) / static_cast<Field>(2)};
      if (flown(middle).speed > zero)
      {
        late = middle;
      }
      else
      {
        early = middle;
      }
    }
    return FarthestFlight<Field> {true, flown(early).place};
  }
};

/// m/s^2, the greatest horizontal thrust per mass next to a vertical one
/// `level`, for a greatest thrust per mass in m/s^2 and a tilt in rad.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field sideways_authority(
  const Field level,
  const Field greatest,
  const Field tilt)
{
  return smaller(
    level * std::tan(tilt),
    std::sqrt(larger(
      greatest * greatest - level * level, static_cast<Field>(0))));
}

} // namespace Details

/// m/s^2, the greatest horizontal acceleration that can be added to a thrust:
/// equation (9.2). `thrust` per mass in m/s^2 and `direction`, a horizontal
/// unit vector, in the same axes as the unit vertical `up`; `greatest_thrust`
/// per mass in m/s^2, `greatest_tilt` from the vertical in rad, below a right
/// angle. Zero when `thrust` is itself beyond a limit.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field horizontal_authority(
  const Algebra::FixedSize::Vector3<Field>& thrust,
  const Algebra::FixedSize::Vector3<Field>& up,
  const Algebra::FixedSize::Vector3<Field>& direction,
  const Field greatest_thrust,
  const Field greatest_tilt)
{
  using namespace Algebra::FixedSize;

  const Field zero {static_cast<Field>(0)};
  const Field along {dot(thrust, direction)};
  const Field upward {dot(thrust, up)};
  const Field square {norm_squared(thrust)};
  const Field sideways {upward * std::tan(greatest_tilt)};
  if (!(upward > zero))
  {
    return zero;
  }
  return Details::smaller(
    Details::room_along(along, greatest_thrust * greatest_thrust - square),
    Details::room_along(
      along, sideways * sideways - (square - upward * upward)));
}

/// How far from the point of natural_displacement in the horizontal unit vector
/// `direction` the site may lie when the burn begins here, the turn before it
/// not counted: section 9. The drag is left out, and the engines give per mass
/// what they give now, so a flight that burns much of its mass goes further.
/// Zero for a vehicle that is on the ground or cannot stop.
template <std::floating_point Field>
COSMOS_HOST_DEVICE DivertReach<Field> divert_reach(
  const LandingGuidance<Field>& guidance,
  const LandingBurn<Field>& burn,
  const RelativeState<Field>& relative,
  const NavigationState<Field>& navigation,
  const Algebra::FixedSize::Vector3<Field>& direction)
{
  using namespace Algebra::FixedSize;
  using Details::room_along;
  using Details::sideways_authority;
  using Details::smaller;
  using Details::thrust_per_mass;

  const Field zero {static_cast<Field>(0)};
  const Vector3<Field>& up {relative.up};
  const Field descent_speed {-dot(relative.velocity, up)};
  const Vector3<Field> velocity {
    add_scaled(relative.velocity, descent_speed, up)};
  const Details::Target<Field> target {
    Details::first_target(burn, relative, navigation)};
  const VerticalStop<Field> stop {vertical_stop(
    relative.height - target.height, descent_speed, target.descent_speed)};
  const Field time {stop.time};
  const Field level {stop.deceleration - dot(relative.gravity, up)};
  const EngineCapability<Field>& first {burn.first_engines};
  const EngineCapability<Field>& second {burn.second_engines};
  const Field greatest {
    thrust_per_mass(first, first.maximum_throttle, navigation)};
  if (!(time > zero && level > zero && level < greatest))
  {
    return DivertReach<Field> {zero, zero};
  }
  const Field whole_time {time + target.time_after};

  // The thrust of a landing at the natural point, now.
  const Vector3<Field> braking {
    scale(velocity, -static_cast<Field>(NATURAL_START) / time)};
  const Vector3<Field> thrust {add_scaled(braking, level, up)};
  const Field size {norm(thrust)};

  // Equation (9.3).
  const Field square {time * time};
  const Field now {horizontal_authority(
    thrust, up, direction, greatest, guidance.tilt_limit(whole_time))};
  const Vector3<Field> natural {
    scale(velocity, static_cast<Field>(NATURAL_RANGE) * time)};
  const Field farthest {guidance.farthest_aim(level, greatest, time)};
  const Field later {room_along(
    dot(natural, direction), farthest * farthest - norm_squared(natural))};
  const Field turning {guidance.tilt_rate * size * time};
  const Field turned {room_along(
    -dot(braking, direction), turning * turning - norm_squared(braking))};
  const Field within {smaller(
    smaller(now * square / static_cast<Field>(12), later),
    turned * square / static_cast<Field>(48))};

  // Equations (9.4), (9.5), with the better of the two sets of engines.
  Field most {
    sideways_authority(level, greatest, guidance.tilt_limit(whole_time))};
  Field steepest {size};
  if (target.time_after > zero)
  {
    const Field second_level {
      thrust_per_mass(second, burn.second_throttle, navigation)};
    most = Details::larger(most, sideways_authority(
      second_level,
      thrust_per_mass(second, second.maximum_throttle, navigation),
      guidance.tilt_limit(target.time_after)));
    steepest = Details::larger(steepest, second_level);
  }
  const Details::DivertLine<Field> line {
    dot(braking, direction), dot(velocity, direction), most,
    guidance.tilt_rate * steepest, whole_time};
  Field reach {zero};
  if (norm(braking) <= most && line.rate > zero)
  {
    const Details::FarthestFlight<Field> found {line.greatest_displacement()};
    if (found.exists)
    {
      reach = Details::larger(
        found.displacement -
          static_cast<Field>(NATURAL_RANGE) * line.speed * time,
        zero);
    }
  }
  return DivertReach<Field> {smaller(within, reach), reach};
}

} // namespace Descent
} // namespace Guidance
} // namespace Flight

#endif // FLIGHT_GUIDANCE_DESCENT_DIVERT_REACH_H
