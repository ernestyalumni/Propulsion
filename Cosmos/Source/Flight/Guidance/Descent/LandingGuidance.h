//------------------------------------------------------------------------------
/// \file LandingGuidance.h
/// \brief The landing law: thrust direction and throttle from ignition to the
///   ground.
///
/// With x the horizontal vector to the point aimed at, u the horizontal
/// velocity, h the height above the target and w, w_f the descent speeds now
/// and there, the thrust per mass is
///
///   T = 2 h / (w + w_f),   P . e = g + (w^2 - w_f^2) / (2 h),        (8.5)
///   P_h = 12 x / T^2 - 6 u / T.                                      (8.6)
///
/// The vertical thrust is constant and stops the vehicle at its target; the
/// horizontal thrust brings it over the target with a path of fourth degree and
/// vanishes there, so that the vehicle stands upright.
///
/// Derivation: documents/derivations/EntryAndLandingGuidance.md, section 8.
/// Rust twin: cosmos_flight::guidance::descent::landing_guidance.
//------------------------------------------------------------------------------
#ifndef FLIGHT_GUIDANCE_DESCENT_LANDING_GUIDANCE_H
#define FLIGHT_GUIDANCE_DESCENT_LANDING_GUIDANCE_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Flight/Guidance/Descent/Common.h"
#include "Flight/Guidance/Descent/LandingBurn.h"
#include "Flight/Guidance/Descent/LandingSite.h"
#include "Flight/Guidance/EngineCapability.h"
#include "Flight/Guidance/NavigationState.h"
#include "Utilities/HostDevice.h"
#include "Utilities/MachineEpsilon.h"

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

/// The argument below which the drag share is computed from its series.
inline constexpr double SERIES_LIMIT {1.0e-2};
/// Where a vehicle comes down that brakes its horizontal speed evenly, over
/// that speed times the time to go: equation (8.8).
inline constexpr double NATURAL_RANGE {0.4};
/// The horizontal deceleration on the way there, over the mean one: now, and at
/// its greatest a quarter of the burn later.
inline constexpr double NATURAL_START {1.2};
inline constexpr double NATURAL_PEAK {1.35};
/// The greatest braking on the way to an aim point that the vehicle would reach
/// or not quite reach by itself, over the distance to it divided by the square
/// of the time to go, is never more than this: equation (8.10).
inline constexpr double AIM_PEAK {4.0};

/// A stop on the vertical at constant deceleration.
template <std::floating_point Field = double>
struct VerticalStop
{
  Field time; ///< s, until the final speed is reached
  /// m/s^2, upward; negative when the vehicle has to become faster
  Field deceleration;
};

/// Equation (8.5): from a descent speed to a final one, both in m/s downward,
/// over a distance in m. A vehicle that rises counts as one at rest.
template <std::floating_point Field>
COSMOS_HOST_DEVICE VerticalStop<Field> vertical_stop(
  const Field distance,
  const Field descent_speed,
  const Field final_speed)
{
  const Field zero {static_cast<Field>(0)};
  const Field two {static_cast<Field>(2)};
  const Field speed {Details::larger(descent_speed, zero)};
  if (!(distance > zero))
  {
    return VerticalStop<Field> {zero, zero};
  }
  return VerticalStop<Field> {
    two * distance / (speed + final_speed),
    (speed * speed - final_speed * final_speed) / (two * distance)};
}

/// m/s^2, the horizontal thrust per mass now that brings the vehicle over a
/// point `to_aim` m away, at rest and with no horizontal thrust, in
/// `time_to_go` s: equation (8.6). `velocity` in m/s. Horizontal vectors.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> sideways_demand(
  const Algebra::FixedSize::Vector3<Field>& to_aim,
  const Algebra::FixedSize::Vector3<Field>& velocity,
  const Field time_to_go)
{
  const Field rate {static_cast<Field>(1) / time_to_go};
  return Algebra::FixedSize::add_scaled(
    Algebra::FixedSize::scale(to_aim, static_cast<Field>(12) * rate * rate),
    -static_cast<Field>(6) * rate,
    velocity);
}

/// Whether engines that give `thrust` m/s^2 per mass can bring the vehicle from
/// here to rest on the ground, wherever it comes down: equation (8.18). A
/// vehicle slower than the touchdown speed is let go, which takes no thrust.
/// `height` in m, speeds in m/s, `weight` the gravity in m/s^2.
template <std::floating_point Field>
COSMOS_HOST_DEVICE bool can_finish(
  const Field height,
  const Field descent_speed,
  const Field sideways_speed,
  const Field touchdown_speed,
  const Field weight,
  const Field thrust)
{
  const VerticalStop<Field> stop {
    vertical_stop(height, descent_speed, touchdown_speed)};
  const Field upward {
    Details::larger(weight + stop.deceleration, static_cast<Field>(0))};
  const Field sideways {
    static_cast<Field>(NATURAL_PEAK) * sideways_speed / stop.time};
  return upward * upward + sideways * sideways <= thrust * thrust;
}

/// The share of the present drag that the thrust may leave out so that it stays
/// constant to the end: equation (8.15). `argument` is density area distance /
/// mass, zero or more.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field drag_share(const Field argument)
{
  const Field one {static_cast<Field>(1)};
  if (argument < static_cast<Field>(SERIES_LIMIT))
  {
    const Field cube {argument * argument * argument};
    return static_cast<Field>(0.5) - argument / static_cast<Field>(12) +
      cube / static_cast<Field>(720);
  }
  return one / argument - one / (std::exp(argument) - one);
}

/// The attitude that turns the nose from where `quaternion` has it to `nose`, a
/// unit vector in inertial components, by the shortest way: equation (8.26).
/// Half a turn is made about the pitch axis of the body.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Quaternion<Field>
  attitude_by_shortest_turn(
    const Algebra::FixedSize::Quaternion<Field>& quaternion,
    const Algebra::FixedSize::Vector3<Field>& nose)
{
  using namespace Algebra::FixedSize;

  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  const Vector3<Field> now {Details::nose_of(quaternion)};
  const Field scalar {one + dot(now, nose)};
  Quaternion<Field> turn {};
  if (scalar > std::sqrt(Utilities::MACHINE_EPSILON<Field>))
  {
    const Vector3<Field> axis {cross(now, nose)};
    turn = Quaternion<Field> {{scalar, axis[0], axis[1], axis[2]}};
  }
  else
  {
    const Vector3<Field> pitch_axis {matrix_vector_product(
      rotation_matrix(quaternion), Vector3<Field> {{zero, one, zero}})};
    turn = Quaternion<Field> {
      {zero, pitch_axis[0], pitch_axis[1], pitch_axis[2]}};
  }
  return normalized_quaternion(
    hamilton_product(normalized_quaternion(turn), quaternion));
}

/// What the law remembers between calls.
template <std::floating_point Field = double>
struct LandingMemory
{
  bool turned; ///< the nose has come round to the thrust that is asked for
  bool second_engines; ///< the switch to the second engines has been made
  bool toward_gate; ///< the present target is the gate, not the ground
  /// The last seconds of section 8.8 have begun for the present target.
  bool tracking;
  Field deceleration; ///< m/s^2, the deceleration kept for them
  /// m, horizontal, from the site to the point that the law aims at
  Algebra::FixedSize::Vector3<Field> aim_offset;
  bool cut_off; ///< the engines are off for good

  /// At ignition.
  COSMOS_HOST_DEVICE static LandingMemory start()
  {
    return LandingMemory {
      false, false, false, false, static_cast<Field>(0),
      Algebra::FixedSize::zero_vector<Field>(), false};
  }
};

/// What the law asks for.
template <std::floating_point Field = double>
struct LandingCommand
{
  /// Body to inertial; the nose along `thrust_direction`.
  Algebra::FixedSize::Quaternion<Field> quaternion;
  /// Unit vector, inertial components.
  Algebra::FixedSize::Vector3<Field> thrust_direction;
  Field throttle; ///< of the engines in use; zero when they are off
  bool second_engines; ///< the second engines are the ones in use
  Field time_to_touchdown; ///< s, to the ground
  /// m/s^2, the thrust per mass that the law would like, before the limits
  Field demand;
  /// m, horizontal, from the site to the point aimed at: zero when the site is
  /// within reach, otherwise by how much the landing will miss it
  Algebra::FixedSize::Vector3<Field> aim_offset;
  /// The demand is below the least thrust of the engines in use.
  bool below_least_thrust;
  /// The demand is above the greatest thrust of the engines in use.
  bool above_greatest_thrust;
  bool beyond_tilt; ///< the demand leans further than the tilt allows
};

/// What a call returns. The memory goes into the next call.
template <std::floating_point Field = double>
struct LandingUpdate
{
  LandingCommand<Field> command;
  LandingMemory<Field> memory;
};

/// The parameters of the landing law that do not concern the engines.
template <std::floating_point Field = double>
struct LandingGuidance
{
  /// rad, the greatest angle between thrust and vertical at any time
  Field greatest_tilt;
  Field touchdown_tilt; ///< rad, the greatest such angle at touchdown
  /// rad/s, at which the allowed tilt grows with the time to touchdown
  Field tilt_rate;
  /// s, T_m of section 8.8: the gains stop growing when the time to go falls to
  /// this. The attitude loop must follow sqrt(12) / T_m rad/s.
  Field least_time_to_go;
  /// rad, the angle between nose and demanded thrust at which the turn at the
  /// beginning of the burn is over
  Field alignment_angle;

  /// In the units of the fields. Tilts below a right angle. Host only.
  /// \throws std::invalid_argument for other numbers.
  static LandingGuidance create(
    const Field greatest_tilt,
    const Field touchdown_tilt,
    const Field tilt_rate,
    const Field least_time_to_go,
    const Field alignment_angle)
  {
    const Field zero {static_cast<Field>(0)};
    const Field pi {std::numbers::pi_v<Field>};
    if (!(greatest_tilt < pi / static_cast<Field>(2)))
    {
      throw std::invalid_argument("greatest_tilt");
    }
    return LandingGuidance {
      Details::checked_positive(greatest_tilt, "greatest_tilt"),
      Details::checked_within(
        touchdown_tilt, zero, greatest_tilt, "touchdown_tilt"),
      Details::checked_not_negative(tilt_rate, "tilt_rate"),
      Details::checked_positive(least_time_to_go, "least_time_to_go"),
      Details::checked_within(
        Details::checked_positive(alignment_angle, "alignment_angle"), zero,
        pi, "alignment_angle")};
  }

  /// rad, the angle that the thrust may make with the vertical `time` s before
  /// touchdown: equation (8.23).
  COSMOS_HOST_DEVICE Field tilt_limit(const Field time) const
  {
    return Details::smaller(touchdown_tilt + tilt_rate * time, greatest_tilt);
  }

  /// m, the point at which the law aims, seen from the vehicle: the site, or
  /// the point on the way to it that the vehicle can reach standing upright.
  /// Equations (8.9), (8.10). `to_site` in m and `velocity` in m/s are
  /// horizontal, `vertical_thrust` is the vertical thrust per mass and
  /// `greatest` the greatest one in m/s^2, `time_to_go` in s.
  COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> reachable_aim(
    const Algebra::FixedSize::Vector3<Field>& to_site,
    const Algebra::FixedSize::Vector3<Field>& velocity,
    const Field vertical_thrust,
    const Field greatest,
    const Field time_to_go) const
  {
    using namespace Algebra::FixedSize;

    const Field square {time_to_go * time_to_go};
    const Field level {Details::smaller(
      Details::larger(vertical_thrust, static_cast<Field>(0)), greatest)};
    // The thrust that is asked for may turn no faster than the tilt rate.
    const Field braking {
      static_cast<Field>(NATURAL_START) * norm(velocity) / time_to_go};
    const Field size {std::sqrt(level * level + braking * braking)};
    const Vector3<Field> steady {
      scale(velocity, static_cast<Field>(0.375) * time_to_go)};
    const Field turning {
      tilt_rate * size * square * time_to_go / static_cast<Field>(48)};
    const Vector3<Field> apart {subtract(to_site, steady)};
    const Field distance {norm(apart)};
    const Vector3<Field> aim {distance > turning ?
      add_scaled(steady, turning / distance, apart) : to_site};
    return Details::no_longer(aim, farthest_aim(level, greatest, time_to_go));
  }

  /// m, equation (8.10): on the way to a point no further than this the
  /// horizontal braking stays within the thrust and the tilt limit at half the
  /// time to go. `level` between zero and `greatest`, m/s^2; time in s.
  COSMOS_HOST_DEVICE Field farthest_aim(
    const Field level,
    const Field greatest,
    const Field time_to_go) const
  {
    const Field tilt {tilt_limit(time_to_go / static_cast<Field>(2))};
    // With a fused multiplication the difference of two equal squares can come
    // out below zero.
    const Field authority {Details::smaller(
      level * std::tan(tilt),
      std::sqrt(Details::larger(
        greatest * greatest - level * level, static_cast<Field>(0))))};
    return authority * time_to_go * time_to_go / static_cast<Field>(AIM_PEAK);
  }
};

namespace Details
{

/// A point on the vertical of the site, and how to arrive there.
template <std::floating_point Field>
struct Target
{
  Field height; ///< m above the site
  Field descent_speed; ///< m/s downward
  Field time_after; ///< s, from there to the ground
};

/// The site, on the ground.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Target<Field> ground(const LandingBurn<Field>& burn)
{
  const Field zero {static_cast<Field>(0)};
  return Target<Field> {zero, burn.touchdown_speed, zero};
}

/// The outcome of gate.
template <std::floating_point Field>
struct Gate
{
  bool exists;
  Target<Field> target;
};

/// Equation (8.17): where the second engines take over at their reference
/// throttle. None without a change of engines, or when the second ones cannot
/// slow the vehicle down. `weight` is the gravity in m/s^2.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Gate<Field> gate(
  const LandingBurn<Field>& burn,
  const NavigationState<Field>& navigation,
  const Field weight)
{
  const Field thrust {burn.second_engines.thrust(
    burn.second_throttle, navigation.ambient_pressure)};
  const Field deceleration {thrust / navigation.mass - weight};
  if (!burn.has_switch() || !(deceleration > static_cast<Field>(0)))
  {
    return Gate<Field> {false, ground(burn)};
  }
  const Field two {static_cast<Field>(2)};
  const Field first {burn.switch_speed};
  const Field last {burn.touchdown_speed};
  const Field height {(first * first - last * last) / (two * deceleration)};
  return Gate<Field> {
    true, Target<Field> {height, first, two * height / (first + last)}};
}

/// What the law steers for when the burn begins here: the gate while the
/// vehicle is above it, otherwise the ground.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Target<Field> first_target(
  const LandingBurn<Field>& burn,
  const RelativeState<Field>& relative,
  const NavigationState<Field>& navigation)
{
  const Field weight {-Algebra::FixedSize::dot(relative.gravity, relative.up)};
  const Gate<Field> found {gate(burn, navigation, weight)};
  return found.exists && relative.height > found.target.height ?
    found.target : ground(burn);
}

/// What thrust should do for one target.
template <std::floating_point Field>
struct PlannedDemand
{
  /// m/s^2, thrust per mass, the share of the drag already left out
  Algebra::FixedSize::Vector3<Field> demand;
  Field time_to_touchdown; ///< s, to the ground
};

/// Sections 8.2 to 8.6 and 8.8. `greatest` is the thrust per mass in m/s^2 at
/// the greatest throttle. The memory takes up the point aimed at and the
/// beginning of the last seconds.
template <std::floating_point Field>
COSMOS_HOST_DEVICE PlannedDemand<Field> planned_demand(
  const LandingGuidance<Field>& guidance,
  const LandingBurn<Field>& burn,
  const RelativeState<Field>& relative,
  const NavigationState<Field>& navigation,
  const Target<Field>& target,
  const Field greatest,
  LandingMemory<Field>& memory)
{
  using namespace Algebra::FixedSize;

  const Field zero {static_cast<Field>(0)};
  const Field two {static_cast<Field>(2)};
  const Vector3<Field>& up {relative.up};
  const Vector3<Field>& velocity {relative.velocity};
  const Vector3<Field> to_site {
    scale(horizontal_part(relative.position, up), -static_cast<Field>(1))};
  const Field descent_speed {-dot(velocity, up)};
  const Field above {larger(relative.height - target.height, zero)};
  const VerticalStop<Field> stop {
    vertical_stop(above, descent_speed, target.descent_speed)};

  if (!memory.tracking)
  {
    memory.aim_offset = stop.time > zero ?
      subtract(
        guidance.reachable_aim(
          to_site, horizontal_part(velocity, up),
          stop.deceleration - dot(relative.gravity, up), greatest, stop.time),
        to_site) :
      zero_vector<Field>();
    if (!(stop.time > guidance.least_time_to_go))
    {
      memory.tracking = true;
      memory.deceleration = larger(stop.deceleration, zero);
    }
  }
  const Vector3<Field> to_aim {
    add(to_site, horizontal_part(memory.aim_offset, up))};
  Field climb {stop.deceleration};
  Field time {stop.time};
  if (memory.tracking)
  {
    // Equations (8.19), (8.20).
    time = guidance.least_time_to_go;
    const Field reference {std::sqrt(
      target.descent_speed * target.descent_speed +
      two * memory.deceleration * above)};
    climb = memory.deceleration +
      static_cast<Field>(3) * (descent_speed - reference) / time;
  }
  Vector3<Field> demand {add_scaled(
    sideways_demand(to_aim, horizontal_part(velocity, up), time), climb, up)};
  demand = subtract(demand, relative.gravity);

  // Equation (8.16).
  const Vector3<Field>& air {navigation.air_relative_velocity};
  const Field air_speed {norm(air)};
  if (air_speed > zero)
  {
    const Field drag {navigation.dynamic_pressure * burn.burning_drag_area /
      navigation.mass};
    const Field to_go {norm(add_scaled(to_aim, -above, up))};
    const Field argument {two * drag * to_go / (air_speed * air_speed)};
    demand = add_scaled(demand, drag * drag_share(argument) / air_speed, air);
  }
  return PlannedDemand<Field> {demand, stop.time + target.time_after};
}

/// m/s^2, the demand within the limits of tilt and thrust, the vertical part
/// first: equation (8.24). `least` and `greatest` thrust per mass in m/s^2,
/// `tilt` in rad.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> limited_thrust(
  const Algebra::FixedSize::Vector3<Field>& demand,
  const Algebra::FixedSize::Vector3<Field>& up,
  const Field least,
  const Field greatest,
  const Field tilt)
{
  using namespace Algebra::FixedSize;

  const Field zero {static_cast<Field>(0)};
  const Field vertical {dot(demand, up)};
  const Vector3<Field> sideways {add_scaled(demand, -vertical, up)};
  const Field size {norm(sideways)};
  Field upward {smaller(larger(vertical, least * std::cos(tilt)), greatest)};
  const Field room {smaller(
    upward * std::tan(tilt),
    std::sqrt(larger(greatest * greatest - upward * upward, zero)))};
  const Field kept {smaller(size, room)};
  if (upward * upward + kept * kept < least * least)
  {
    upward = std::sqrt(least * least - kept * kept);
  }
  const Field part {size > zero ? kept / size : zero};
  return add_scaled(scale(up, upward), part, sideways);
}

/// m/s^2, the thrust per mass at a throttle, not below zero.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field thrust_per_mass(
  const EngineCapability<Field>& engines,
  const Field throttle,
  const NavigationState<Field>& navigation)
{
  return larger(
    engines.thrust(throttle, navigation.ambient_pressure) / navigation.mass,
    static_cast<Field>(0));
}

/// Upright, engines off.
template <std::floating_point Field>
COSMOS_HOST_DEVICE LandingCommand<Field> engines_off(
  const NavigationState<Field>& navigation,
  const Algebra::FixedSize::Vector3<Field>& up,
  const LandingMemory<Field>& memory)
{
  const Field zero {static_cast<Field>(0)};
  return LandingCommand<Field> {
    attitude_by_shortest_turn(navigation.quaternion, up),
    up,
    zero,
    memory.second_engines,
    zero,
    zero,
    memory.aim_offset,
    false,
    false,
    false};
}

} // namespace Details

/// m, horizontal, inertial components: from the vehicle to where the law comes
/// down with the least sideways thrust when the burn begins here, equation
/// (8.8). The flight before the burn should bring the site there; section 9
/// says how far from there it may lie. Zero for a vehicle that has landed.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> natural_displacement(
  const LandingBurn<Field>& burn,
  const RelativeState<Field>& relative,
  const NavigationState<Field>& navigation)
{
  using namespace Algebra::FixedSize;

  const Vector3<Field>& up {relative.up};
  const Field descent_speed {-dot(relative.velocity, up)};
  const Details::Target<Field> target {
    Details::first_target(burn, relative, navigation)};
  const Field time {vertical_stop(
    relative.height - target.height, descent_speed, target.descent_speed)
      .time};
  return scale(
    add_scaled(relative.velocity, descent_speed, up),
    static_cast<Field>(NATURAL_RANGE) * time);
}

/// The attitude and the throttle for the landing burn, and the memory for the
/// next call. Call it from ignition until touchdown.
template <std::floating_point Field>
COSMOS_HOST_DEVICE LandingUpdate<Field> landing_guidance(
  const LandingGuidance<Field>& guidance,
  const LandingBurn<Field>& burn,
  const RelativeState<Field>& relative,
  const NavigationState<Field>& navigation,
  const LandingMemory<Field>& last)
{
  using namespace Algebra::FixedSize;
  using Details::thrust_per_mass;

  const Field zero {static_cast<Field>(0)};
  LandingMemory<Field> memory {last};
  const Vector3<Field>& up {relative.up};
  const Field height {relative.height};
  const Field descent_speed {-dot(relative.velocity, up)};
  const Field weight {-dot(relative.gravity, up)};

  if (memory.cut_off || !(height > zero))
  {
    memory.cut_off = true;
    return LandingUpdate<Field> {
      Details::engines_off(navigation, up, memory), memory};
  }

  // Which engines, and where they take the vehicle: section 8.7.
  Details::Target<Field> target {Details::ground(burn)};
  bool toward_gate {false};
  if (!memory.second_engines)
  {
    const Details::Gate<Field> gate {Details::gate(burn, navigation, weight)};
    if (gate.exists)
    {
      const Field sideways_speed {
        norm(add_scaled(relative.velocity, descent_speed, up))};
      const bool above {height > gate.target.height};
      const bool finishes {
        can_finish(
          height, descent_speed, sideways_speed, burn.touchdown_speed, weight,
          thrust_per_mass(
            burn.second_engines, burn.second_throttle, navigation)) ||
        (!above && can_finish(
          height, descent_speed, sideways_speed, burn.touchdown_speed, weight,
          thrust_per_mass(
            burn.second_engines, burn.second_engines.maximum_throttle,
            navigation)))};
      // A vehicle that is still turning falls on. What it could do now says
      // nothing about what it can do when it stands.
      if (memory.turned && finishes)
      {
        memory.second_engines = true;
        memory.tracking = false;
      }
      else if (above)
      {
        toward_gate = true;
        target = gate.target;
      }
    }
  }
  if (toward_gate != memory.toward_gate)
  {
    memory.toward_gate = toward_gate;
    memory.tracking = false;
  }

  const EngineCapability<Field>& engines {
    memory.second_engines ? burn.second_engines : burn.first_engines};
  const Field least {
    thrust_per_mass(engines, engines.minimum_throttle, navigation)};
  const Field greatest {
    thrust_per_mass(engines, engines.maximum_throttle, navigation)};
  const Details::PlannedDemand<Field> plan {Details::planned_demand(
    guidance, burn, relative, navigation, target, greatest, memory)};

  // Section 8.9.
  const Field size {norm(plan.demand)};
  const bool below_least_thrust {size < least};
  if (memory.turned && below_least_thrust && least > weight &&
    !(descent_speed > zero))
  {
    memory.cut_off = true;
    return LandingUpdate<Field> {
      Details::engines_off(navigation, up, memory), memory};
  }
  const Field tilt {guidance.tilt_limit(plan.time_to_touchdown)};
  const Field vertical {dot(plan.demand, up)};
  const Field sideways {norm(add_scaled(plan.demand, -vertical, up))};
  const Vector3<Field> thrust {
    Details::limited_thrust(plan.demand, up, least, greatest, tilt)};
  const Field magnitude {norm(thrust)};
  const Vector3<Field> thrust_direction {magnitude > zero ?
    scale(thrust, static_cast<Field>(1) / magnitude) : up};

  // Section 8.10.
  const Vector3<Field> nose {Details::nose_of(navigation.quaternion)};
  memory.turned = memory.turned ||
    dot(nose, thrust_direction) >= std::cos(guidance.alignment_angle);
  const Field throttle {memory.turned ?
    engines.throttle_for_thrust(
      navigation.mass * magnitude, navigation.ambient_pressure) :
    burn.turn_throttle};
  return LandingUpdate<Field> {
    LandingCommand<Field> {
      attitude_by_shortest_turn(navigation.quaternion, thrust_direction),
      thrust_direction,
      throttle,
      memory.second_engines,
      plan.time_to_touchdown,
      size,
      memory.aim_offset,
      below_least_thrust,
      size > greatest,
      !(sideways <= vertical * std::tan(tilt))},
    memory};
}

} // namespace Descent
} // namespace Guidance
} // namespace Flight

#endif // FLIGHT_GUIDANCE_DESCENT_LANDING_GUIDANCE_H
