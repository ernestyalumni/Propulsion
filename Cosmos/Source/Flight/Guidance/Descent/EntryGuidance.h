//------------------------------------------------------------------------------
/// \file EntryGuidance.h
/// \brief Entry guidance: an angle of attack from a table, a bank angle whose
///   size sets the range and whose sign sets the cross-range.
///
/// The size comes from a predictor-corrector on the range, with cos(bank) as
/// its unknown because the range is nearly proportional to it, (4.7). The sign
/// keeps until the site leaves a corridor around the ground track, (5.6).
///
/// Derivation: documents/derivations/EntryAndLandingGuidance.md, section 5.
/// Rust twin: cosmos_flight::guidance::descent::entry_guidance.
//------------------------------------------------------------------------------
#ifndef FLIGHT_GUIDANCE_DESCENT_ENTRY_GUIDANCE_H
#define FLIGHT_GUIDANCE_DESCENT_ENTRY_GUIDANCE_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Atmosphere/Planet.h"
#include "Atmosphere/PlanetaryAtmosphere.h"
#include "Flight/Guidance/AttitudeReference.h"
#include "Flight/Guidance/Descent/Common.h"
#include "Flight/Guidance/Descent/EntryCorridor.h"
#include "Flight/Guidance/Descent/EntryPrediction.h"
#include "Flight/Guidance/Descent/LandingSite.h"
#include "Flight/Guidance/NavigationState.h"
#include "Numerical/Interpolation/FixedTable.h"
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

/// The number of predictions at every update of the bank angle.
inline constexpr int CORRECTIONS {3};
/// The first change of cos(bank) while the slope of the range is unknown.
inline constexpr double FIRST_CORRECTION {0.1};
/// The least distance in cos(bank) between a prediction and the next one of the
/// same update. A shorter one would leave the slope unmeasured, and the slope
/// falls by a hundred during an entry.
inline constexpr double LEAST_CORRECTION {0.02};
/// rad from the vertical, below which a path has no ground track.
inline constexpr double LEAST_TRACK_ANGLE {1.0e-6};

/// The parameters of the law, for tables of up to CAPACITY speeds.
template <std::floating_point Field, int CAPACITY>
struct EntryGuidance
{
  using Table = Numerical::Interpolation::FixedTable<Field, CAPACITY>;

  /// rad against the speed relative to the air in m/s
  Table angle_of_attack;
  /// m, half of its width, against the speed relative to the air in m/s
  Table cross_range_corridor;
  Field least_bank_angle; ///< rad, between zero (lift up) and pi (lift down)
  Field greatest_bank_angle; ///< rad, between the least bank angle and pi
  /// Where the entry ends, and the floor above which the law stays.
  EntryBounds<Field> bounds;
  EntryLimits<Field> limits;
  /// s, with which the altitude may approach the one where a limit or the floor
  /// is reached: EntryProtection::limit_time
  Field limit_time;
  /// m, the distance before the site at which the entry is to end. Negative for
  /// an end beyond the site.
  Field final_range;
  Field update_period; ///< s, between two updates of the size of the bank angle

  /// In the units of the fields. Host only.
  /// \throws std::invalid_argument for angles outside [0, pi], a corridor
  ///   without width, and times that are not above zero (the update period may
  ///   be zero).
  static EntryGuidance create(
    const Table& angle_of_attack,
    const Table& cross_range_corridor,
    const Field least_bank_angle,
    const Field greatest_bank_angle,
    const EntryBounds<Field>& bounds,
    const EntryLimits<Field>& limits,
    const Field limit_time,
    const Field final_range,
    const Field update_period)
  {
    const Field zero {static_cast<Field>(0)};
    const Field pi {std::numbers::pi_v<Field>};
    for (int i {0}; i < angle_of_attack.count; ++i)
    {
      Details::checked_within(
        angle_of_attack.ordinates[i], zero, pi, "angle_of_attack");
    }
    for (int i {0}; i < cross_range_corridor.count; ++i)
    {
      Details::checked_positive(
        cross_range_corridor.ordinates[i], "cross_range_corridor");
    }
    Details::checked_within(
      greatest_bank_angle, zero, pi, "greatest_bank_angle");
    Details::checked_within(
      least_bank_angle, zero, greatest_bank_angle, "least_bank_angle");
    if (!std::isfinite(final_range))
    {
      throw std::invalid_argument("final_range");
    }
    return EntryGuidance {
      angle_of_attack,
      cross_range_corridor,
      least_bank_angle,
      greatest_bank_angle,
      bounds,
      limits,
      Details::checked_positive(limit_time, "limit_time"),
      final_range,
      Details::checked_not_negative(update_period, "update_period")};
  }
};

/// What the law remembers between calls.
template <std::floating_point Field = double>
struct EntryMemory
{
  Field lift_fraction; ///< the solution cos(bank) of the last update
  Field range_slope; ///< rad of range per unit of cos(bank), zero while unknown
  /// 1 for a bank to the right, -1 to the left, 0 before the first call
  Field bank_sign;
  Field next_update; ///< s, when the size of the bank angle is computed next

  /// Before the first call, with a first guess of the size of the bank angle in
  /// rad and the time of the first call in s.
  COSMOS_HOST_DEVICE static EntryMemory start(
    const Field bank_angle,
    const Field time)
  {
    const Field zero {static_cast<Field>(0)};
    return EntryMemory {std::cos(bank_angle), zero, zero, time};
  }
};

/// What the law asks for.
template <std::floating_point Field = double>
struct EntryCommand
{
  Algebra::FixedSize::Quaternion<Field> quaternion; ///< body to inertial
  Field angle_of_attack; ///< rad
  Field bank_angle; ///< rad, positive to the right
  /// m, positive when the site lies to the right of the ground track
  Field cross_range;
  /// The limits ask for more upward lift than the range does.
  bool held_by_limits;
  /// The speed is at or below the end speed: the next phase begins.
  bool ended;
};

/// What a call returns. The memory goes into the next call.
template <std::floating_point Field = double>
struct EntryUpdate
{
  EntryCommand<Field> command;
  EntryMemory<Field> memory;
};

/// m, how far the site lies to the right of the great circle along which the
/// vehicle moves: equation (5.5). Zero for motion within LEAST_TRACK_ANGLE of
/// the vertical. Inertial components, positions in m, the velocity relative to
/// the planet in m/s.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field cross_range(
  const Algebra::FixedSize::Vector3<Field>& position,
  const Algebra::FixedSize::Vector3<Field>& planet_relative_velocity,
  const Algebra::FixedSize::Vector3<Field>& site_position)
{
  using namespace Algebra::FixedSize;

  const Vector3<Field> to_the_right {
    cross(planet_relative_velocity, position)};
  const Field size {norm(to_the_right)};
  const Field least {static_cast<Field>(LEAST_TRACK_ANGLE) *
    norm(planet_relative_velocity) * norm(position)};
  if (!(size > least))
  {
    return static_cast<Field>(0);
  }
  const Field radius {norm(site_position)};
  const Field one {static_cast<Field>(1)};
  const Field sine {Details::smaller(
    Details::larger(
      dot(site_position, to_the_right) / (radius * size), -one),
    one)};
  return radius * std::asin(sine);
}

/// The outcome of range_error.
template <std::floating_point Field = double>
struct RangeError
{
  /// False when the flight has no end, which counts as too long.
  bool exists;
  Field value; ///< rad; zero when there is none
};

namespace Details
{

/// rad between two directions, exact for small and large angles.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field angle_between(
  const Algebra::FixedSize::Vector3<Field>& a,
  const Algebra::FixedSize::Vector3<Field>& b)
{
  using namespace Algebra::FixedSize;
  return std::atan2(norm(cross(a, b)), dot(a, b));
}

} // namespace Details

/// rad, by how much the ground covered by a prediction exceeds the ground to
/// cover: equation (5.2). `position` is where the vehicle is now,
/// `site_position` where the site is now, both inertial in m; `final_range` in
/// m.
template <std::floating_point Field>
COSMOS_HOST_DEVICE RangeError<Field> range_error(
  const Atmosphere::Planet<Field>& planet,
  const Algebra::FixedSize::Vector3<Field>& position,
  const Algebra::FixedSize::Vector3<Field>& site_position,
  const Field final_range,
  const EntryPrediction<Field>& prediction)
{
  using namespace Algebra::FixedSize;

  if (prediction.end == EntryEnd::SkippedOut ||
    prediction.end == EntryEnd::StepsUsedUp)
  {
    return RangeError<Field> {false, static_cast<Field>(0)};
  }
  const Vector3<Field> carried {turned_about_spin_axis(
    position, planet.rotation_rate * prediction.duration)};
  const Field covered {Details::angle_between(carried, prediction.position)};
  const Field to_cover {Details::angle_between(position, site_position) -
    final_range / norm(site_position)};
  return RangeError<Field> {true, covered - to_cover};
}

namespace Details
{

/// cos(bank) and the slope of the range after an update.
template <std::floating_point Field>
struct Correction
{
  Field lift_fraction;
  Field range_slope;
};

/// cos(bank) and the slope of the range after CORRECTIONS predictions: section
/// 5.3. `error` returns the RangeError of a cos(bank).
template <std::floating_point Field, typename Error>
COSMOS_HOST_DEVICE Correction<Field> corrected_lift_fraction(
  const Error& error,
  const Field least,
  const Field greatest,
  const Field start,
  const Field range_slope)
{
  const Field zero {static_cast<Field>(0)};
  const Field half {static_cast<Field>(0.5)};
  const Field shortest {static_cast<Field>(LEAST_CORRECTION)};
  Field lower {least};
  Field upper {greatest};
  // Whether the upper end is a flight without a range.
  bool skips {false};
  Field x {smaller(larger(start, least), greatest)};
  Field slope {range_slope};
  bool has_previous {false};
  Field previous {zero};
  Field previous_value {zero};
  for (int i {0}; i < CORRECTIONS; ++i)
  {
    const RangeError<Field> found {error(x)};
    Field wanted {zero};
    if (found.exists)
    {
      const Field value {found.value};
      if (value > zero)
      {
        upper = x;
        skips = false;
      }
      else
      {
        lower = x;
      }
      if (has_previous)
      {
        const Field base {x - previous};
        if (std::abs(base) + std::abs(base) > shortest)
        {
          const Field measured {(value - previous_value) / base};
          slope = measured > zero ? measured : slope;
        }
      }
      has_previous = true;
      previous = x;
      previous_value = value;
      Field size {slope > zero ? std::abs(value) / slope :
        static_cast<Field>(FIRST_CORRECTION)};
      if (i + 1 < CORRECTIONS)
      {
        size = larger(size, shortest);
      }
      wanted = value > zero ? x - size : x + size;
    }
    else
    {
      upper = x;
      skips = true;
      wanted = half * (lower + upper);
    }
    if (wanted <= lower)
    {
      x = lower;
    }
    else if (wanted < upper)
    {
      x = wanted;
    }
    else
    {
      x = skips ? half * (lower + upper) : upper;
    }
  }
  return Correction<Field> {x, slope};
}

/// The RangeError of a cos(bank), by one prediction from the present state.
template <std::floating_point Field, int CAPACITY>
struct PredictedRangeError
{
  const EntryGuidance<Field, CAPACITY>& guidance;
  const Atmosphere::Planet<Field>& planet;
  const Atmosphere::PlanetaryAtmosphere<Field>& atmosphere;
  const EntryVehicle<Field, CAPACITY>& vehicle;
  const EntryProtection<Field>& protection;
  const NavigationState<Field>& navigation;
  const Algebra::FixedSize::Vector3<Field>& site_position;

  COSMOS_HOST_DEVICE RangeError<Field> operator()(
    const Field lift_fraction) const
  {
    return range_error(
      planet, navigation.position, site_position, guidance.final_range,
      predict_entry(
        planet, atmosphere, vehicle, guidance.bounds, protection,
        navigation.position, navigation.velocity, lift_fraction));
  }
};

} // namespace Details

/// The attitude for the entry and the memory for the next call. `site` is where
/// the flight is to end up; `vehicle` is the vehicle at its present mass.
template <std::floating_point Field, int CAPACITY>
COSMOS_HOST_DEVICE EntryUpdate<Field> entry_guidance(
  const EntryGuidance<Field, CAPACITY>& guidance,
  const Atmosphere::Planet<Field>& planet,
  const Atmosphere::PlanetaryAtmosphere<Field>& atmosphere,
  const EntryVehicle<Field, CAPACITY>& vehicle,
  const LandingSite<Field>& site,
  const NavigationState<Field>& navigation,
  const EntryMemory<Field>& last)
{
  using namespace Algebra::FixedSize;

  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  EntryMemory<Field> memory {last};
  const Vector3<Field>& position {navigation.position};
  const Field speed {norm(navigation.air_relative_velocity)};
  const Vector3<Field> site_position {
    site_motion(planet, site, navigation.time).position};
  const Field least {std::cos(guidance.greatest_bank_angle)};
  const Field greatest {std::cos(guidance.least_bank_angle)};
  const Field aside {cross_range(
    position, navigation.air_relative_velocity, site_position)};

  const EntryProtection<Field> protection {
    guidance.limits,
    guidance.bounds.floor_altitude,
    guidance.limit_time,
    greatest};

  const bool ended {!(speed > guidance.bounds.end_speed)};
  if (!ended)
  {
    if (navigation.time >= memory.next_update)
    {
      const Details::PredictedRangeError<Field, CAPACITY> error {
        guidance, planet, atmosphere, vehicle, protection, navigation,
        site_position};
      const Details::Correction<Field> corrected {
        Details::corrected_lift_fraction(
          error, least, greatest, memory.lift_fraction, memory.range_slope)};
      memory.lift_fraction = corrected.lift_fraction;
      memory.range_slope = corrected.range_slope;
      memory.next_update = navigation.time + guidance.update_period;
    }
    const Field width {guidance.cross_range_corridor.value(speed)};
    if (aside > width)
    {
      memory.bank_sign = one;
    }
    else if (aside < -width)
    {
      memory.bank_sign = -one;
    }
  }
  if (memory.bank_sign == zero)
  {
    memory.bank_sign = aside < zero ? -one : one;
  }

  Field lift_fraction {Details::smaller(
    Details::larger(memory.lift_fraction, least), greatest)};
  bool held_by_limits {false};
  const Field angle_of_attack {guidance.angle_of_attack.value(speed)};
  const Field lift {vehicle.lift_and_drag.lift(navigation.mach)};
  const Field pressure {navigation.dynamic_pressure};
  if (!ended && lift * pressure > zero)
  {
    const Field bound {protection.least_lift_fraction(
      planet, position, navigation.velocity, navigation.altitude, speed,
      navigation.ambient_pressure, pressure, lift,
      vehicle.lift_and_drag.drag(navigation.mach))};
    if (bound > lift_fraction)
    {
      held_by_limits = true;
      lift_fraction = bound;
    }
  }

  const Field bank_angle {memory.bank_sign * std::acos(lift_fraction)};
  const Quaternion<Field> quaternion {speed > zero ?
    attitude_from_wind_angles(
      navigation.air_relative_velocity, position, angle_of_attack,
      bank_angle) :
    navigation.quaternion};
  return EntryUpdate<Field> {
    EntryCommand<Field> {
      quaternion,
      angle_of_attack,
      bank_angle,
      aside,
      held_by_limits,
      ended},
    memory};
}

} // namespace Descent
} // namespace Guidance
} // namespace Flight

#endif // FLIGHT_GUIDANCE_DESCENT_ENTRY_GUIDANCE_H
