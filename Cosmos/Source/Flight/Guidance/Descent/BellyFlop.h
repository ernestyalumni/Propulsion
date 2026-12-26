//------------------------------------------------------------------------------
/// \file BellyFlop.h
/// \brief The fall with the belly to the wind, and how a tilt of the body
///   steers it.
///
/// The force of the air on a slender body is normal to its axis, so a body that
/// lowers its nose by theta accelerates toward the nose with g tan(theta). In a
/// wind V_h from the side the lift has to give, besides the acceleration A that
/// is wanted, what the wind pushes, and it can only point along the heading h:
///
///   A + (g / w) V_h = g delta h,   delta = 90 degrees - alpha.       (6.4b)
///
/// Derivation: documents/derivations/EntryAndLandingGuidance.md, section 6.
/// Rust twin: cosmos_flight::guidance::descent::belly_flop.
//------------------------------------------------------------------------------
#ifndef FLIGHT_GUIDANCE_DESCENT_BELLY_FLOP_H
#define FLIGHT_GUIDANCE_DESCENT_BELLY_FLOP_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Atmosphere/Planet.h"
#include "Atmosphere/PlanetaryAtmosphere.h"
#include "Flight/Guidance/AttitudeReference.h"
#include "Flight/Guidance/Descent/Common.h"
#include "Flight/Guidance/Descent/LandingBurn.h"
#include "Flight/Guidance/Descent/LandingSite.h"
#include "Flight/Guidance/NavigationState.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <numbers>
#include <stdexcept>

namespace Flight
{
namespace Guidance
{
namespace Descent
{

/// m/s, at which the drag of the broadside carries the weight: equation (6.2).
/// `mass` in kg, `gravity` in m/s^2, `density` in kg/m^3, `broadside_area` the
/// drag area C S at 90 degrees in m^2.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field terminal_speed(
  const Field mass,
  const Field gravity,
  const Field density,
  const Field broadside_area)
{
  return std::sqrt(
    static_cast<Field>(2) * mass * gravity / (density * broadside_area));
}

/// m, covered toward the nose in `time` s from vertical fall when the angle of
/// attack is held at 90 degrees less a small `tilt` in rad: equation (6.5).
/// `descent_speed` in m/s, `gravity` in m/s^2.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field tilt_displacement(
  const Field tilt,
  const Field descent_speed,
  const Field gravity,
  const Field time)
{
  const Field lag {descent_speed / gravity};
  return descent_speed * tilt *
    (time - lag * (static_cast<Field>(1) - std::exp(-time / lag)));
}

/// The parameters of the law that removes the miss during the fall.
template <std::floating_point Field = double>
struct BellyFlopGuidance
{
  /// rad, the greatest departure of the angle of attack from 90 degrees
  Field greatest_tilt;
  /// s, the time constant of the horizontal speed, tau_c of (6.6), (6.7). The
  /// position follows with a double pole at -1 / (2 tau_c).
  Field response_time;
  Field heading_threshold; ///< rad, the tilt below which the heading is kept

  /// Angles in rad between zero and a right angle, the greatest tilt above
  /// zero; time in s, above zero. Host only.
  /// \throws std::invalid_argument for other numbers.
  static BellyFlopGuidance create(
    const Field greatest_tilt,
    const Field response_time,
    const Field heading_threshold)
  {
    const Field right_angle {
      std::numbers::pi_v<Field> / static_cast<Field>(2)};
    if (!(greatest_tilt < right_angle))
    {
      throw std::invalid_argument("greatest_tilt");
    }
    return BellyFlopGuidance {
      Details::checked_positive(greatest_tilt, "greatest_tilt"),
      Details::checked_positive(response_time, "response_time"),
      Details::checked_within(
        heading_threshold, static_cast<Field>(0), right_angle,
        "heading_threshold")};
  }
};

/// What the law remembers between calls.
template <std::floating_point Field = double>
struct BellyFlopMemory
{
  /// The heading asked for last: a horizontal unit vector, inertial components.
  Algebra::FixedSize::Vector3<Field> heading;

  /// Before the first call: the heading that the vehicle has.
  COSMOS_HOST_DEVICE static BellyFlopMemory start(
    const NavigationState<Field>& navigation,
    const Algebra::FixedSize::Vector3<Field>& up)
  {
    return BellyFlopMemory {
      closest_perpendicular(up, Details::nose_of(navigation.quaternion))};
  }
};

/// What the law asks for.
template <std::floating_point Field = double>
struct BellyFlopCommand
{
  Algebra::FixedSize::Quaternion<Field> quaternion; ///< body to inertial
  /// rad, of the attitude asked for, once the body has turned to its heading
  Field angle_of_attack;
  /// m/s^2, the horizontal acceleration that would remove the miss
  Algebra::FixedSize::Vector3<Field> acceleration;
  bool at_greatest_tilt; ///< the tilt relative to the wind is at its greatest
};

/// What a call returns. The memory goes into the next call.
template <std::floating_point Field = double>
struct BellyFlopUpdate
{
  BellyFlopCommand<Field> command;
  BellyFlopMemory<Field> memory;
};

/// m, horizontal, inertial components: from the point where the vehicle would
/// come down if it fell straight from here, turn and landing burn included, to
/// the site: equation (6.9). Its sideways speed is left out of the prediction,
/// because the law below removes it. Where the engines cannot stop the vehicle
/// yet, the point below it is taken.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> straight_fall_miss(
  const LandingBurn<Field>& burn,
  const Atmosphere::Planet<Field>& planet,
  const Atmosphere::PlanetaryAtmosphere<Field>& atmosphere,
  const LandingSite<Field>& site,
  const NavigationState<Field>& navigation)
{
  using namespace Algebra::FixedSize;

  const RelativeState<Field> relative {
    relative_state(planet, site, navigation)};
  const Vector3<Field>& up {relative.up};
  NavigationState<Field> straight {navigation};
  straight.velocity = subtract(
    navigation.velocity, Details::horizontal_part(relative.velocity, up));
  const BurnPrediction<Field> prediction {
    predict_landing_burn(burn, planet, atmosphere, site, straight)};
  const Vector3<Field> end {prediction.stops ?
    add(relative.position, prediction.displacement) : relative.position};
  return scale(Details::horizontal_part(end, up), -static_cast<Field>(1));
}

/// The attitude that brings the vehicle down on the site. `miss` in m is that
/// of straight_fall_miss; only its horizontal part counts.
template <std::floating_point Field>
COSMOS_HOST_DEVICE BellyFlopUpdate<Field> belly_flop_guidance(
  const BellyFlopGuidance<Field>& guidance,
  const RelativeState<Field>& relative,
  const NavigationState<Field>& navigation,
  const Algebra::FixedSize::Vector3<Field>& miss,
  const BellyFlopMemory<Field>& memory)
{
  using namespace Algebra::FixedSize;
  using Details::horizontal_part;

  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  const Vector3<Field>& up {relative.up};
  const Field gravity {-dot(relative.gravity, up)};
  const Field descent_speed {
    Details::larger(-dot(relative.velocity, up), zero)};

  // Equations (6.6), (6.7).
  const Field time {guidance.response_time};
  const Field greatest_speed {
    descent_speed * std::tan(guidance.greatest_tilt)};
  const Vector3<Field> wanted {Details::no_longer(
    scale(horizontal_part(miss, up), one / (static_cast<Field>(4) * time)),
    greatest_speed)};
  const Vector3<Field> acceleration {scale(
    subtract(wanted, horizontal_part(relative.velocity, up)), one / time)};

  // Equation (6.4b): what the lift has to give besides carrying the weight, the
  // push of a wind from the side included. It can only point along the axis, so
  // the body turns until this vector lies in its plane.
  const Vector3<Field>& air {navigation.air_relative_velocity};
  const Field falling {-dot(air, up)};
  const Vector3<Field> lift {falling > zero ?
    add_scaled(acceleration, gravity / falling, horizontal_part(air, up)) :
    acceleration};
  const Vector3<Field> heading_now {
    closest_perpendicular(up, Details::nose_of(navigation.quaternion))};
  const Field size {norm(lift)};
  const bool turns {size > gravity * std::tan(guidance.heading_threshold)};
  const Field sign {dot(lift, heading_now) < zero ? -one : one};
  const Vector3<Field> heading {closest_perpendicular(
    up, turns ? scale(lift, sign / size) : memory.heading)};

  // Equation (6.8), with the heading that the body has.
  const Field along {dot(acceleration, heading_now)};
  const Field wind_tilt {
    falling > zero ? std::atan2(dot(air, heading_now), falling) : zero};
  const Field tilt {std::atan(along / gravity) + wind_tilt};
  const Field held {Details::smaller(
    Details::larger(tilt, -guidance.greatest_tilt), guidance.greatest_tilt)};
  const Field lowered {held - wind_tilt};
  const Vector3<Field> nose {
    add_scaled(scale(heading, std::cos(lowered)), -std::sin(lowered), up)};
  const Vector3<Field> shield {norm(air) > zero ? air : scale(up, -one)};
  return BellyFlopUpdate<Field> {
    BellyFlopCommand<Field> {
      attitude_from_nose(nose, shield),
      std::numbers::pi_v<Field> / static_cast<Field>(2) - held,
      acceleration,
      held != tilt},
    BellyFlopMemory<Field> {heading}};
}

} // namespace Descent
} // namespace Guidance
} // namespace Flight

#endif // FLIGHT_GUIDANCE_DESCENT_BELLY_FLOP_H
