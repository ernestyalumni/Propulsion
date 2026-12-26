//------------------------------------------------------------------------------
/// \file LandingBurn.h
/// \brief The landing burn predicted, and the last moment to begin it.
///
/// A turn to the direction against the motion, then thrust against the motion
/// with the speed as the independent variable, with one change to a smaller set
/// of engines. With u the velocity in axes fixed in the planet, G gravitation
/// plus centrifugal acceleration, A_b the drag area and q the dynamic pressure,
///
///   a_d = -d|u|/dt = (F + q A_b) / m - G . u / |u|,                   (7.2)
///   d(rho, u, m, t) / d(|u_0| - |u|) = (u, u', -mdot, 1) / a_d.       (7.3)
///
/// Derivation: documents/derivations/EntryAndLandingGuidance.md, section 7.
/// Rust twin: cosmos_flight::guidance::descent::landing_burn.
//------------------------------------------------------------------------------
#ifndef FLIGHT_GUIDANCE_DESCENT_LANDING_BURN_H
#define FLIGHT_GUIDANCE_DESCENT_LANDING_BURN_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Atmosphere/Planet.h"
#include "Atmosphere/PlanetaryAtmosphere.h"
#include "Flight/Guidance/AttitudeReference.h"
#include "Flight/Guidance/Descent/Common.h"
#include "Flight/Guidance/Descent/CrossflowDrag.h"
#include "Flight/Guidance/Descent/LandingSite.h"
#include "Flight/Guidance/EngineCapability.h"
#include "Flight/Guidance/NavigationState.h"
#include "Numerical/Interpolation/FixedTable.h"
#include "Numerical/ODE/StateVector.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>

namespace Flight
{
namespace Guidance
{
namespace Descent
{

/// Integration steps of the turn.
inline constexpr int TURN_STEPS {16};
/// Integration steps for each set of engines.
inline constexpr int BURN_STEPS {16};

/// What the vehicle does between the decision to land and the ground.
template <std::floating_point Field = double>
struct LandingBurn
{
  /// The engines from ignition down to the switch speed.
  EngineCapability<Field> first_engines;
  /// The engines from there to the ground.
  EngineCapability<Field> second_engines;
  /// m/s. At or below the touchdown speed there is no switch, and the first
  /// engines do it all.
  Field switch_speed;
  /// The throttle that the prediction assumes for the first engines. Below the
  /// greatest one by the reserve that the guidance is to have.
  Field first_throttle;
  Field second_throttle; ///< the same for the second engines
  Field turn_time; ///< s, from the decision until the thrust opposes the motion
  /// Of the first engines while the body turns; zero for engines that are lit
  /// after the turn.
  Field turn_throttle;
  CrossflowDrag<Field> falling_drag; ///< the body before and during the turn
  /// m^2, the drag area C S against the motion while the engines burn. Zero
  /// leaves the drag out, which lights the engines earlier.
  Field burning_drag_area;
  Field touchdown_speed; ///< m/s downward

  /// In the units of the fields. The reference throttles lie in the ranges of
  /// their engines, the turn throttle is zero or lies in that of the first.
  /// Host only.
  /// \throws std::invalid_argument for other numbers.
  static LandingBurn create(
    const EngineCapability<Field>& first_engines,
    const EngineCapability<Field>& second_engines,
    const Field switch_speed,
    const Field first_throttle,
    const Field second_throttle,
    const Field turn_time,
    const Field turn_throttle,
    const CrossflowDrag<Field>& falling_drag,
    const Field burning_drag_area,
    const Field touchdown_speed)
  {
    Details::checked_within(
      first_throttle, first_engines.minimum_throttle,
      first_engines.maximum_throttle, "first_throttle");
    Details::checked_within(
      second_throttle, second_engines.minimum_throttle,
      second_engines.maximum_throttle, "second_throttle");
    if (turn_throttle != static_cast<Field>(0))
    {
      Details::checked_within(
        turn_throttle, first_engines.minimum_throttle,
        first_engines.maximum_throttle, "turn_throttle");
    }
    return LandingBurn {
      first_engines,
      second_engines,
      Details::checked_not_negative(switch_speed, "switch_speed"),
      first_throttle,
      second_throttle,
      Details::checked_not_negative(turn_time, "turn_time"),
      turn_throttle,
      falling_drag,
      Details::checked_not_negative(burning_drag_area, "burning_drag_area"),
      Details::checked_positive(touchdown_speed, "touchdown_speed")};
  }

  /// Whether the burn changes to the second engines on the way.
  COSMOS_HOST_DEVICE bool has_switch() const
  {
    return switch_speed > touchdown_speed;
  }
};

/// A predicted landing burn, turn included.
template <std::floating_point Field = double>
struct BurnPrediction
{
  /// False when the engines cannot slow the vehicle down at some speed on the
  /// way, or the tanks would burn more than the vehicle weighs; the other
  /// fields then mean nothing.
  bool stops;
  /// m above the site, where the speed has fallen to the touchdown speed
  Field stop_height;
  /// m, from where the vehicle is now to where that happens, in axes that turn
  /// with the planet and coincide with the inertial axes now
  Algebra::FixedSize::Vector3<Field> displacement;
  Field duration; ///< s, from now until then, turn included
  /// kg, burned until then. Whether the tanks hold as much is for the caller to
  /// check.
  Field propellant;
};

namespace Details
{

/// What a burn prediction integrates, and its rate of change.
template <std::floating_point Field>
struct BurnState
{
  Algebra::FixedSize::Vector3<Field> position; ///< m, from the site
  /// m/s, relative to the planet
  Algebra::FixedSize::Vector3<Field> velocity;
  Field mass; ///< kg
  Field time; ///< s

  COSMOS_HOST_DEVICE BurnState add_scaled(
    const Field factor,
    const BurnState& direction) const
  {
    return BurnState {
      Algebra::FixedSize::add_scaled(position, factor, direction.position),
      Algebra::FixedSize::add_scaled(velocity, factor, direction.velocity),
      mass + factor * direction.mass,
      time + factor * direction.time};
  }
};

/// The surroundings of the burn, in axes fixed in the planet that coincide with
/// the inertial axes now. Lives for one call.
template <std::floating_point Field>
struct Surroundings
{
  const Atmosphere::Planet<Field>& planet;
  const Atmosphere::PlanetaryAtmosphere<Field>& atmosphere;
  Algebra::FixedSize::Vector3<Field> site_position;
  Field site_radius;
  Algebra::FixedSize::Vector3<Field> up;
  /// m, altitude in the atmosphere less the height above the site
  Field altitude_of_site;

  COSMOS_HOST_DEVICE Field height(
    const Algebra::FixedSize::Vector3<Field>& position) const
  {
    return height_above_site(position, up, site_radius);
  }

  COSMOS_HOST_DEVICE Atmosphere::AtmosphereState<Field> air(
    const Algebra::FixedSize::Vector3<Field>& position) const
  {
    return atmosphere.state_at_altitude(altitude_of_site + height(position));
  }

  /// m/s^2, gravitation and centrifugal acceleration.
  COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> gravity(
    const Algebra::FixedSize::Vector3<Field>& position) const
  {
    using namespace Algebra::FixedSize;
    const Vector3<Field> from_centre {add(site_position, position)};
    const Vector3<Field> carried {
      Atmosphere::surface_frame_velocity(planet, from_centre)};
    return subtract(
      Atmosphere::gravitational_acceleration(planet, from_centre),
      Atmosphere::surface_frame_velocity(planet, carried));
  }

  /// m/s^2, minus twice the rotation rate times the velocity.
  COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> coriolis(
    const Algebra::FixedSize::Vector3<Field>& velocity) const
  {
    return Algebra::FixedSize::scale(
      Atmosphere::surface_frame_velocity(planet, velocity),
      -static_cast<Field>(2));
  }
};

/// The rate of change in time while the nose goes from `nose` toward `last`
/// through `angle`.
template <std::floating_point Field>
struct TurnDerivative
{
  const LandingBurn<Field>& burn;
  const Surroundings<Field>& surroundings;
  Algebra::FixedSize::Vector3<Field> nose;
  /// Unit vector, perpendicular to the nose, in the plane of the turn.
  Algebra::FixedSize::Vector3<Field> toward_last;
  Field angle; ///< rad

  COSMOS_HOST_DEVICE BurnState<Field> operator()(
    const Field time,
    const BurnState<Field>& state) const
  {
    using namespace Algebra::FixedSize;

    const Field one {static_cast<Field>(1)};
    const Atmosphere::AtmosphereState<Field> air {
      surroundings.air(state.position)};
    // Equation (7.1).
    const Field part {time / burn.turn_time};
    const Field turned {angle * part * part *
      (static_cast<Field>(3) - static_cast<Field>(2) * part)};
    const Vector3<Field> axis {add_scaled(
      scale(nose, std::cos(turned)), std::sin(turned), toward_last)};
    Vector3<Field> force {
      burn.falling_drag.force(air.density, axis, state.velocity)};
    if (burn.turn_throttle > static_cast<Field>(0))
    {
      force = add_scaled(
        force,
        burn.first_engines.thrust(burn.turn_throttle, air.pressure),
        axis);
    }
    return BurnState<Field> {
      state.velocity,
      add_scaled(
        add(
          surroundings.gravity(state.position),
          surroundings.coriolis(state.velocity)),
        one / state.mass,
        force),
      -burn.turn_throttle * burn.first_engines.mass_flow,
      one};
  }
};

/// The rate of change per speed that is lost, equation (7.3), with one set of
/// engines at one throttle.
template <std::floating_point Field>
struct BrakingDerivative
{
  const EngineCapability<Field>& engines;
  Field throttle;
  Field drag_area; ///< m^2
  const Surroundings<Field>& surroundings;

  COSMOS_HOST_DEVICE BurnState<Field> operator()(
    const Field,
    const BurnState<Field>& state) const
  {
    using namespace Algebra::FixedSize;

    const Field zero {static_cast<Field>(0)};
    const Field one {static_cast<Field>(1)};
    const Atmosphere::AtmosphereState<Field> air {
      surroundings.air(state.position)};
    const Field speed {norm(state.velocity)};
    const Field drag {
      air.density * speed * speed / static_cast<Field>(2) * drag_area};
    const Field retarding {
      (engines.thrust(throttle, air.pressure) + drag) / state.mass};
    const Vector3<Field> gravity {surroundings.gravity(state.position)};
    const Vector3<Field> acceleration {add_scaled(
      add(gravity, surroundings.coriolis(state.velocity)),
      -retarding / speed,
      state.velocity)};
    // Equation (7.2). Not a number marks a burn that does not brake; it goes
    // through every later operation to the end.
    const Field deceleration {
      retarding - dot(state.velocity, gravity) / speed};
    const Field time_per_speed {deceleration > zero ? one / deceleration :
      Numerical::Interpolation::Details::not_a_number<Field>};
    return BurnState<Field> {
      scale(state.velocity, time_per_speed),
      scale(acceleration, time_per_speed),
      -throttle * engines.mass_flow * time_per_speed,
      time_per_speed};
  }
};

/// The state after the engines have brought the speed down to `end_speed`, in
/// `steps` steps. No change when the vehicle is not faster than that.
template <std::floating_point Field>
COSMOS_HOST_DEVICE BurnState<Field> braked(
  const BrakingDerivative<Field>& derivative,
  const Field end_speed,
  const int steps,
  const BurnState<Field>& start)
{
  BurnState<Field> state {start};
  const Field speed {Algebra::FixedSize::norm(state.velocity)};
  if (speed > end_speed)
  {
    const Field step {(speed - end_speed) / static_cast<Field>(steps)};
    for (int i {0}; i < steps; ++i)
    {
      state = Numerical::ODE::runge_kutta_4_step_state(
        derivative, static_cast<Field>(0), state, step);
    }
  }
  return state;
}

/// The prediction with every step divided by `refinement`.
template <std::floating_point Field>
COSMOS_HOST_DEVICE BurnPrediction<Field> predict_landing_burn_refined(
  const LandingBurn<Field>& burn,
  const Atmosphere::Planet<Field>& planet,
  const Atmosphere::PlanetaryAtmosphere<Field>& atmosphere,
  const LandingSite<Field>& site,
  const NavigationState<Field>& navigation,
  const int refinement)
{
  using namespace Algebra::FixedSize;

  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  const SiteMotion<Field> motion {site_motion(planet, site, navigation.time)};
  const Vector3<Field> start {subtract(navigation.position, motion.position)};
  const Field site_radius {norm(motion.position)};
  const Surroundings<Field> surroundings {
    planet,
    atmosphere,
    motion.position,
    site_radius,
    motion.up,
    navigation.altitude - height_above_site(start, motion.up, site_radius)};
  BurnState<Field> state {
    start,
    subtract(
      navigation.velocity,
      Atmosphere::surface_frame_velocity(planet, navigation.position)),
    navigation.mass,
    zero};

  const Field speed_now {norm(state.velocity)};
  if (burn.turn_time > zero && speed_now > zero)
  {
    const Vector3<Field> nose {nose_of(navigation.quaternion)};
    const Vector3<Field> last {scale(state.velocity, -one / speed_now)};
    const TurnDerivative<Field> turning {
      burn,
      surroundings,
      nose,
      closest_perpendicular(nose, last),
      std::atan2(norm(cross(nose, last)), dot(nose, last))};
    const int steps {TURN_STEPS * refinement};
    const Field step {burn.turn_time / static_cast<Field>(steps)};
    for (int i {0}; i < steps; ++i)
    {
      state = Numerical::ODE::runge_kutta_4_step_state(
        turning, static_cast<Field>(i) * step, state, step);
    }
  }

  const int steps {BURN_STEPS * refinement};
  state = braked(
    BrakingDerivative<Field> {
      burn.first_engines, burn.first_throttle, burn.burning_drag_area,
      surroundings},
    larger(burn.switch_speed, burn.touchdown_speed), steps, state);
  state = braked(
    BrakingDerivative<Field> {
      burn.second_engines, burn.second_throttle, burn.burning_drag_area,
      surroundings},
    burn.touchdown_speed, steps, state);

  const Field stop_height {surroundings.height(state.position)};
  return BurnPrediction<Field> {
    // A burn that does not brake has no time, a turn that the steps are too
    // long for has no height.
    std::isfinite(state.time) && std::isfinite(stop_height) &&
      state.mass > zero,
    stop_height,
    subtract(state.position, start),
    state.time,
    navigation.mass - state.mass};
}

} // namespace Details

/// The burn that would begin now: section 7. The nose is where the navigation
/// state has it; the air is taken at rest relative to the planet.
template <std::floating_point Field>
COSMOS_HOST_DEVICE BurnPrediction<Field> predict_landing_burn(
  const LandingBurn<Field>& burn,
  const Atmosphere::Planet<Field>& planet,
  const Atmosphere::PlanetaryAtmosphere<Field>& atmosphere,
  const LandingSite<Field>& site,
  const NavigationState<Field>& navigation)
{
  return Details::predict_landing_burn_refined(
    burn, planet, atmosphere, site, navigation, 1);
}

/// Whether to begin the landing burn now: equation (7.4). `altitude_margin` in
/// m is the height above the site at which the predicted burn is to end; it
/// covers the control period and an uncertain turn. A vehicle that does not
/// descend waits.
template <std::floating_point Field>
COSMOS_HOST_DEVICE bool landing_ignition(
  const BurnPrediction<Field>& prediction,
  const Field descent_speed,
  const Field altitude_margin)
{
  return descent_speed > static_cast<Field>(0) &&
    !(prediction.stops && prediction.stop_height > altitude_margin);
}

} // namespace Descent
} // namespace Guidance
} // namespace Flight

#endif // FLIGHT_GUIDANCE_DESCENT_LANDING_BURN_H
