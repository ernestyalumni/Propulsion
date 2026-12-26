//------------------------------------------------------------------------------
/// \file OrbitInsertion.h
/// \brief The burn in vacuum that ends in a given orbit.
///
/// Derivation: documents/derivations/AscentGuidance.md, sections 8 and 9. The
/// thrust points along w = lambda + lambda' (t - t_lambda), which the calculus
/// of variations gives for uniform gravity and a free place of the cut-off.
/// Each call integrates the rest of the burn and corrects lambda, lambda' and
/// the time to go by what the end misses,
///
///   v_go <- L lambda - miss_v,
///   change of lambda' <- (miss_r - (T - mean time) miss_v) / spread.
///
/// In the last seconds only the time of the cut-off follows, from the orbital
/// energy.
///
/// Rust twin: cosmos_flight::guidance::ascent, orbit_insertion.rs.
//------------------------------------------------------------------------------
#ifndef FLIGHT_GUIDANCE_ASCENT_ORBIT_INSERTION_H
#define FLIGHT_GUIDANCE_ASCENT_ORBIT_INSERTION_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Atmosphere/Planet.h"
#include "Dynamics/AttitudeControl/AttitudeError.h"
#include "Flight/Guidance/Ascent/Common.h"
#include "Flight/Guidance/Ascent/Steering.h"
#include "Flight/Guidance/Ascent/ThrustProfile.h"
#include "Flight/Guidance/AttitudeReference.h"
#include "Flight/Guidance/EngineCapability.h"
#include "Flight/Guidance/NavigationState.h"
#include "Numerical/ODE/StateVector.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <numbers>
#include <stdexcept>
#include <type_traits>

namespace Flight
{
namespace Guidance
{
namespace Ascent
{

/// Runge-Kutta steps of the prediction in each arc of the thrust profile. Their
/// error falls with the duration of the burn and is gone at its end.
inline constexpr int STEPS_PER_ARC {16};
/// The least square of the downrange component of the thrust direction in the
/// gain of Eq. (9.7), that of a thrust 60 degrees above the horizontal. A bound
/// on the step of an iteration; it does not change where the iteration ends.
inline constexpr double LEAST_DOWNRANGE_SHARE {0.25};
/// Newton steps for the cut-off time once the direction is frozen, Eq. (9.9).
inline constexpr int CUTOFF_NEWTON_STEPS {2};

/// Where the burn ends. The place along the orbit stays free.
template <std::floating_point Field = double>
struct InsertionTarget
{
  Field radius; ///< m, from the centre of the planet
  Field speed; ///< m/s, inertial
  Field flight_path_angle; ///< rad, inertial velocity above the horizontal
  /// The direction of the angular momentum, a unit vector, inertial components.
  /// LaunchAzimuth::orbit_normal gives it.
  Algebra::FixedSize::Vector3<Field> plane_normal;

  /// Host only. The normal may have any length but zero.
  /// \throws std::invalid_argument unless radius and speed are positive, the
  ///   flight-path angle lies between minus and plus a right angle, both
  ///   excluded, and the normal has a direction.
  static InsertionTarget create(
    const Field radius,
    const Field speed,
    const Field flight_path_angle,
    const Algebra::FixedSize::Vector3<Field>& plane_normal)
  {
    const Field right_angle {
      static_cast<Field>(0.5) * std::numbers::pi_v<Field>};
    if (!(std::abs(flight_path_angle) < right_angle))
    {
      throw std::invalid_argument("flight_path_angle");
    }
    return InsertionTarget {
      Details::checked_positive(radius, "radius"),
      Details::checked_positive(speed, "speed"),
      flight_path_angle,
      Details::checked_direction(plane_normal, "plane_normal")};
  }

  /// One apsis of an orbit, with the radius of the other one, both in m, Eq.
  /// (9.1). Two equal radii make a circle. Host only.
  /// \throws std::invalid_argument as create.
  static InsertionTarget at_apsis(
    const Atmosphere::Planet<Field>& planet,
    const Field radius,
    const Field opposite_radius,
    const Algebra::FixedSize::Vector3<Field>& plane_normal)
  {
    Details::checked_positive(opposite_radius, "opposite_radius");
    Details::checked_positive(radius, "radius");
    const Field two {static_cast<Field>(2)};
    const Field speed {std::sqrt(
      two * planet.gravitational_parameter * opposite_radius /
        (radius * (radius + opposite_radius)))};
    return create(radius, speed, static_cast<Field>(0), plane_normal);
  }

  /// The local vertical in the plane of the orbit at a position, a unit vector.
  COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> vertical_at(
    const Algebra::FixedSize::Vector3<Field>& position) const
  {
    return closest_perpendicular(plane_normal, position);
  }

  /// m/s, the velocity wanted where the vertical is the given one.
  COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> velocity_at(
    const Algebra::FixedSize::Vector3<Field>& vertical) const
  {
    using namespace Algebra::FixedSize;
    const Vector3<Field> downrange {cross(plane_normal, vertical)};
    return add_scaled(
      scale(vertical, speed * std::sin(flight_path_angle)),
      speed * std::cos(flight_path_angle),
      downrange);
  }
};

/// How the insertion is flown.
template <std::floating_point Field = double>
struct InsertionSettings
{
  /// m/s^2, of thrust over mass. A large number means no limit.
  Field largest_acceleration;
  Field largest_turn_rate; ///< rad/s, the bound on the slope of the steering
  /// s before the cut-off after which only the time of the cut-off is updated.
  Field freeze_time;
  /// Passes of the correction in the first call, which has no solution to start
  /// from. 24 were enough from every state the tests start from.
  int first_iterations;
  int iterations; ///< passes in every later call

  /// Host only.
  /// \throws std::invalid_argument unless all are positive and finite.
  static InsertionSettings create(
    const Field largest_acceleration,
    const Field largest_turn_rate,
    const Field freeze_time,
    const int first_iterations,
    const int iterations)
  {
    if (first_iterations < 1)
    {
      throw std::invalid_argument("first_iterations");
    }
    if (iterations < 1)
    {
      throw std::invalid_argument("iterations");
    }
    return InsertionSettings {
      Details::checked_positive(largest_acceleration, "largest_acceleration"),
      Details::checked_positive(largest_turn_rate, "largest_turn_rate"),
      Details::checked_positive(freeze_time, "freeze_time"),
      first_iterations,
      iterations};
  }
};

/// Where the insertion is.
enum class InsertionPhase : int
{
  /// No solution yet.
  Start,
  /// Direction and time of the cut-off are updated.
  Steering,
  /// Only the time of the cut-off is updated. If thrust is lost and the time to
  /// go grows beyond the freeze time again, the next call steers again.
  Frozen,
  /// The engines are off, and stay off.
  Finished
};

/// What the law remembers from call to call.
template <std::floating_point Field = double>
struct InsertionMemory
{
  InsertionPhase phase;
  LinearTangent<Field> steering; ///< in mission time
  Field cutoff_time; ///< s, mission time

  /// Before the first call.
  COSMOS_HOST_DEVICE static InsertionMemory start()
  {
    const Field zero {static_cast<Field>(0)};
    return InsertionMemory {
      InsertionPhase::Start,
      LinearTangent<Field> {
        Algebra::FixedSize::Vector3<Field> {{
          zero, zero, static_cast<Field>(1)}},
        Algebra::FixedSize::zero_vector<Field>(),
        zero},
      zero};
  }
};

/// What the insertion asks for.
template <std::floating_point Field = double>
struct InsertionCommand
{
  Dynamics::AttitudeControl::AttitudeCommand<Field> attitude;
  /// Where the thrust axis points, a unit vector, inertial components.
  Algebra::FixedSize::Vector3<Field> direction;
  /// 1/s, its time derivative. Between two calls the direction may be carried
  /// on with it.
  Algebra::FixedSize::Vector3<Field> direction_rate;
  Field throttle;
  bool engine_on;
  /// s, until the cut-off. The engines have to stop at that instant: at the
  /// next call, up to one period later, the speed would be off by the
  /// acceleration times the delay.
  Field time_to_go;
  /// kg, predicted at the cut-off. Below the mass without propellant, the orbit
  /// is out of reach.
  Field cutoff_mass;
  /// m and m/s, how far the last prediction ended from the target. They fall to
  /// zero when the iteration converges.
  Field position_miss;
  Field velocity_miss;
};

/// What a call returns. The memory goes into the next call.
template <std::floating_point Field = double>
struct InsertionUpdate
{
  InsertionCommand<Field> command;
  InsertionMemory<Field> memory;
};

/// Position in m and velocity in m/s, inertial components. Its own derivative
/// has the same shape, velocity and acceleration.
template <std::floating_point Field = double>
struct PointMassState
{
  Algebra::FixedSize::Vector3<Field> position;
  Algebra::FixedSize::Vector3<Field> velocity;

  COSMOS_HOST_DEVICE PointMassState add_scaled(
    const Field factor,
    const PointMassState& direction) const
  {
    return PointMassState {
      Algebra::FixedSize::add_scaled(position, factor, direction.position),
      Algebra::FixedSize::add_scaled(velocity, factor, direction.velocity)};
  }
};

namespace Details
{

/// The equation of motion in one arc of the thrust profile. A named type and
/// not a lambda, so that host and device compile the same thing.
template <std::floating_point Field>
struct PoweredFlight
{
  const Atmosphere::Planet<Field>& planet;
  const ThrustProfile<Field>& profile;
  const LinearTangent<Field>& steering;
  int arc;
  Field start; ///< s, mission time at which the arc begins

  COSMOS_HOST_DEVICE PointMassState<Field> operator()(
    const Field elapsed,
    const PointMassState<Field>& state) const
  {
    return PointMassState<Field> {
      state.velocity,
      Algebra::FixedSize::add_scaled(
        Atmosphere::gravitational_acceleration(planet, state.position),
        profile.arc_acceleration(arc, elapsed),
        steering.direction(start + elapsed))};
  }
};

} // namespace Details

/// Position and velocity at the end of a burn of a duration in s that starts at
/// a mission time in s, thrusting along `steering` with the acceleration of
/// `profile`, in the full gravity of the planet.
template <std::floating_point Field>
COSMOS_HOST_DEVICE PointMassState<Field> predicted_cutoff(
  const Atmosphere::Planet<Field>& planet,
  const ThrustProfile<Field>& profile,
  const LinearTangent<Field>& steering,
  const Field time,
  const Algebra::FixedSize::Vector3<Field>& position,
  const Algebra::FixedSize::Vector3<Field>& velocity,
  const Field duration)
{
  PointMassState<Field> state {position, velocity};
  // The acceleration has a kink where two arcs meet; steps end there.
  for (int arc {0}; arc < THRUST_ARCS; ++arc)
  {
    const Field length {profile.arc_duration(arc, duration)};
    if (!(length > static_cast<Field>(0)))
    {
      continue;
    }
    const Details::PoweredFlight<Field> flight {
      planet, profile, steering, arc, time + profile.start[arc]};
    const Field step {length / static_cast<Field>(STEPS_PER_ARC)};
    for (int n {0}; n < STEPS_PER_ARC; ++n)
    {
      state = Numerical::ODE::runge_kutta_4_step_state(
        flight, static_cast<Field>(n) * step, state, step);
    }
  }
  return state;
}

namespace Details
{

/// What a prediction misses the target by, and the vertical where it ends.
template <std::floating_point Field>
struct Miss
{
  Algebra::FixedSize::Vector3<Field> vertical;
  Algebra::FixedSize::Vector3<Field> position;
  Algebra::FixedSize::Vector3<Field> velocity;
};

/// Eq. (9.4).
template <std::floating_point Field>
COSMOS_HOST_DEVICE Miss<Field> miss_of(
  const InsertionTarget<Field>& target,
  const PointMassState<Field>& end)
{
  using namespace Algebra::FixedSize;
  const Vector3<Field> vertical {target.vertical_at(end.position)};
  return Miss<Field> {
    vertical,
    add_scaled(end.position, -target.radius, vertical),
    subtract(end.velocity, target.velocity_at(vertical))};
}

/// Points `steering` along the velocity to be gained and returns the duration
/// of the burn that gives its size, Eq. (9.5).
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field to_be_gained(
  const ThrustProfile<Field>& profile,
  const Algebra::FixedSize::Vector3<Field>& gain,
  LinearTangent<Field>& steering)
{
  const Field size {Algebra::FixedSize::norm(gain)};
  if (size > static_cast<Field>(0))
  {
    steering.vector =
      Algebra::FixedSize::scale(gain, static_cast<Field>(1) / size);
  }
  return profile.duration_for(size);
}

/// One correction of the steering, Eqs. (9.5) to (9.7). Returns the new
/// duration in s.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field correct(
  const InsertionTarget<Field>& target,
  const InsertionSettings<Field>& settings,
  const ThrustProfile<Field>& profile,
  const Field now,
  const Miss<Field>& left,
  const Field old_duration,
  LinearTangent<Field>& steering)
{
  using namespace Algebra::FixedSize;

  const Field one {static_cast<Field>(1)};
  const Vector3<Field> gain {add_scaled(
    scale(steering.vector, profile.integrals(old_duration).velocity_change),
    -one,
    left.velocity)};
  const Field duration {smaller(
    larger(to_be_gained(profile, gain, steering), settings.freeze_time),
    profile.longest_duration())};

  const ThrustIntegrals<Field> integrals {profile.integrals(duration)};
  const Field mean_time {integrals.mean_time()};
  const Vector3<Field> wanted {scale(
    add_scaled(left.position, mean_time - duration, left.velocity),
    one / integrals.spread())};

  // Components along the vertical, the normal and the downrange direction.
  const Vector3<Field>& vertical {left.vertical};
  const Vector3<Field>& normal {target.plane_normal};
  const Vector3<Field> downrange {cross(normal, vertical)};
  const Field up {dot(steering.vector, vertical)};
  const Field across {dot(steering.vector, normal)};
  const Field along {dot(steering.vector, downrange)};
  const Field share {
    larger(along * along, static_cast<Field>(LEAST_DOWNRANGE_SHARE))};
  const Field wanted_up {dot(wanted, vertical)};
  const Field wanted_across {dot(wanted, normal)};
  const Field change_up {
    ((one - across * across) * wanted_up + up * across * wanted_across) /
      share};
  const Field change_across {
    (up * across * wanted_up + (one - up * up) * wanted_across) / share};
  // No component downrange: the place of the cut-off is free, Eq. (8.3).
  const Vector3<Field> slope {add_scaled(
    scale(vertical, dot(steering.slope, vertical) + change_up),
    dot(steering.slope, normal) + change_across,
    normal)};
  steering.slope = shortened(slope, settings.largest_turn_rate);
  steering.reference_time = now + mean_time;
  return duration;
}

/// s, how much longer to burn for the orbital energy of the target, Eq. (9.9),
/// when thrust feeds the energy at the rate `power` in m^2/s^3. Zero if it does
/// not feed it.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field energy_time(
  const InsertionTarget<Field>& target,
  const Atmosphere::Planet<Field>& planet,
  const PointMassState<Field>& end,
  const Field power)
{
  const Field half {static_cast<Field>(0.5)};
  const Field mu {planet.gravitational_parameter};
  const Field energy {
    half * Algebra::FixedSize::norm_squared(end.velocity) -
      mu / Algebra::FixedSize::norm(end.position)};
  const Field wanted {half * target.speed * target.speed - mu / target.radius};
  return power > static_cast<Field>(0) ?
    (wanted - energy) / power : static_cast<Field>(0);
}

} // namespace Details

/// The direction of thrust, the throttle and the cut-off of an insertion, once
/// per guidance period.
///
/// Uses the time, position, velocity, mass and ambient pressure of
/// `navigation`, which have to be finite. Each call predicts the end of the
/// burn and corrects the steering direction, its slope and the time to go,
/// starting from the solution of the last call. A changed thrust, for instance
/// after the loss of an engine, enters through `engines` at the next call. In
/// the last seconds only the time of the cut-off follows, from the orbital
/// energy. The burn is over when the mission time reaches `cutoff_time` of the
/// returned memory; the engines are not lit again.
template <std::floating_point Field>
COSMOS_HOST_DEVICE InsertionUpdate<Field> orbit_insertion(
  const InsertionTarget<Field>& target,
  const InsertionSettings<Field>& settings,
  const EngineCapability<Field>& engines,
  const Atmosphere::Planet<Field>& planet,
  const NavigationState<Field>& navigation,
  const InsertionMemory<Field>& memory)
{
  using namespace Algebra::FixedSize;

  const Field zero {static_cast<Field>(0)};
  const Field now {navigation.time};
  const Vector3<Field>& position {navigation.position};
  const Vector3<Field>& velocity {navigation.velocity};
  const ThrustProfile<Field> profile {ThrustProfile<Field>::create(
    engines, navigation.mass, settings.largest_acceleration)};

  const bool first {memory.phase == InsertionPhase::Start};
  LinearTangent<Field> steering {memory.steering};
  int iterations {settings.iterations};
  Field duration {zero};
  if (first)
  {
    const Vector3<Field> wanted {
      target.velocity_at(target.vertical_at(position))};
    steering = LinearTangent<Field> {
      scale(wanted, static_cast<Field>(1) / target.speed),
      zero_vector<Field>(),
      now};
    iterations = settings.first_iterations;
    duration =
      Details::to_be_gained(profile, subtract(wanted, velocity), steering);
  }
  else
  {
    duration = Details::smaller(
      Details::larger(memory.cutoff_time - now, zero),
      profile.longest_duration());
  }

  const bool over {
    memory.phase == InsertionPhase::Finished || !(duration > zero)};
  Details::Miss<Field> left {
    zero_vector<Field>(), zero_vector<Field>(), zero_vector<Field>()};
  InsertionPhase phase {InsertionPhase::Finished};
  if (over)
  {
    duration = zero;
  }
  else if (duration > settings.freeze_time)
  {
    const Field mean_time {profile.integrals(duration).mean_time()};
    steering = steering.referred_to(now + mean_time);
    for (int pass {0}; pass < iterations; ++pass)
    {
      left = Details::miss_of(
        target,
        predicted_cutoff(
          planet, profile, steering, now, position, velocity, duration));
      duration = Details::correct(
        target, settings, profile, now, left, duration, steering);
    }
    phase = InsertionPhase::Steering;
  }
  else
  {
    for (int step {0}; step < CUTOFF_NEWTON_STEPS; ++step)
    {
      const PointMassState<Field> end {predicted_cutoff(
        planet, profile, steering, now, position, velocity, duration)};
      left = Details::miss_of(target, end);
      const Field change {Details::energy_time(
        target,
        planet,
        end,
        profile.acceleration(duration) *
          dot(steering.direction(now + duration), end.velocity))};
      duration = Details::smaller(
        Details::larger(
          duration + Details::smaller(change, settings.freeze_time), zero),
        profile.longest_duration());
    }
    phase = duration > zero ? InsertionPhase::Frozen : InsertionPhase::Finished;
  }

  const Field cutoff_time {
    over && !first ? memory.cutoff_time : now + duration};
  const bool engine_on {phase != InsertionPhase::Finished};
  const DirectionAndRate<Field> thrust {
    engine_on ?
      steering.direction_and_rate(now) :
      DirectionAndRate<Field> {
        steering.direction(cutoff_time), zero_vector<Field>()}};
  return InsertionUpdate<Field> {
    InsertionCommand<Field> {
      attitude_along(thrust.direction, thrust.rate, target.plane_normal),
      thrust.direction,
      thrust.rate,
      engines.throttle_for_thrust(
        navigation.mass * settings.largest_acceleration,
        navigation.ambient_pressure),
      engine_on,
      duration,
      profile.mass_after(duration),
      norm(left.position),
      norm(left.velocity)},
    InsertionMemory<Field> {phase, steering, cutoff_time}};
}

static_assert(std::is_trivially_copyable_v<InsertionTarget<double>>);
static_assert(std::is_trivially_copyable_v<InsertionSettings<double>>);
static_assert(std::is_trivially_copyable_v<InsertionMemory<double>>);
static_assert(std::is_trivially_copyable_v<InsertionCommand<double>>);
static_assert(std::is_trivially_copyable_v<InsertionUpdate<double>>);
static_assert(std::is_trivially_copyable_v<PointMassState<double>>);

} // namespace Ascent
} // namespace Guidance
} // namespace Flight

#endif // FLIGHT_GUIDANCE_ASCENT_ORBIT_INSERTION_H
