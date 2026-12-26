//------------------------------------------------------------------------------
/// \file EntryPrediction.h
/// \brief The motion of an entry vehicle as a point mass with lift and drag,
///   how it keeps within its limits, and its integration down to a speed.
///
/// With V the velocity relative to air that turns with the planet, n the unit
/// vector perpendicular to V closest to the vertical and s = V / |V| x n,
///
///   r'' = g(r) + (rho V^2 / 2) [-d V / |V| + l (cos(bank) n + sin(bank) s)].
///                                                                       (3.1)
///
/// Derivation: documents/derivations/EntryAndLandingGuidance.md, sections 3,
/// 5.1 and 5.4. Rust twin: cosmos_flight::guidance::descent::entry_prediction.
//------------------------------------------------------------------------------
#ifndef FLIGHT_GUIDANCE_DESCENT_ENTRY_PREDICTION_H
#define FLIGHT_GUIDANCE_DESCENT_ENTRY_PREDICTION_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Atmosphere/Planet.h"
#include "Atmosphere/PlanetaryAtmosphere.h"
#include "Flight/Guidance/AttitudeReference.h"
#include "Flight/Guidance/Descent/Common.h"
#include "Flight/Guidance/Descent/EntryCorridor.h"
#include "Flight/Guidance/Descent/LiftAndDrag.h"
#include "Numerical/ODE/StateVector.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <stdexcept>

namespace Flight
{
namespace Guidance
{
namespace Descent
{

/// The greatest number of integration steps of a prediction.
inline constexpr int PREDICTION_STEPS {200};
/// The number of steps in which drag alone would bring the speed down to the
/// end speed, N_V of equation (5.1). The other steps are for the coast.
inline constexpr int SPEED_STEPS {120};
/// s, the longest step, taken where the air is too thin to slow the vehicle.
inline constexpr double LONGEST_STEP {10.0};
/// m, the greatest change of altitude in a step: a fraction of the height in
/// which the density changes by a factor of e. It counts in steep entries.
inline constexpr double GREATEST_CLIMB {2000.0};

/// The vehicle as the prediction needs it.
template <std::floating_point Field, int CAPACITY>
struct EntryVehicle
{
  /// Along the angle-of-attack schedule that the vehicle flies.
  LiftAndDrag<Field, CAPACITY> lift_and_drag;
  Field nose_radius; ///< m, of the point whose heating is counted
  Field heat_flux_coefficient; ///< kg^(1/2)/m, from the function of that name

  /// Radius in m and coefficient in kg^(1/2)/m, both above zero. Host only.
  /// \throws std::invalid_argument for other numbers.
  static EntryVehicle create(
    const LiftAndDrag<Field, CAPACITY>& lift_and_drag,
    const Field nose_radius,
    const Field heat_flux_coefficient)
  {
    return EntryVehicle {
      lift_and_drag,
      Details::checked_positive(nose_radius, "nose_radius"),
      Details::checked_positive(
        heat_flux_coefficient, "heat_flux_coefficient")};
  }
};

/// What acts on the vehicle at one state.
template <std::floating_point Field = double>
struct EntryMotion
{
  /// m/s^2, gravitation, lift and drag, inertial components
  Algebra::FixedSize::Vector3<Field> acceleration;
  Field air_speed; ///< m/s, relative to air that turns with the planet
  Field altitude; ///< m, above the ellipsoid of the planet that was passed in
  Field density; ///< kg/m^3
  Field ambient_pressure; ///< Pa
  Field dynamic_pressure; ///< Pa
  Field lift; ///< m/s^2, of the lift, whatever its direction
  Field drag; ///< m/s^2, of the drag
};

/// Equation (3.1): the acceleration at an inertial position in m and velocity
/// in m/s, with the lift turned from the vertical plane by a bank angle given
/// by its cosine and sine. A cosine alone, with a sine of zero, is the vertical
/// part of a lift whose sign alternates. In still air there is no lift or drag.
template <std::floating_point Field, int CAPACITY>
COSMOS_HOST_DEVICE EntryMotion<Field> entry_motion(
  const Atmosphere::Planet<Field>& planet,
  const Atmosphere::PlanetaryAtmosphere<Field>& atmosphere,
  const EntryVehicle<Field, CAPACITY>& vehicle,
  const Algebra::FixedSize::Vector3<Field>& position,
  const Algebra::FixedSize::Vector3<Field>& velocity,
  const Field bank_cosine,
  const Field bank_sine)
{
  using namespace Algebra::FixedSize;

  const Field altitude {
    Atmosphere::geodetic_position(planet, position).altitude};
  const Atmosphere::AtmosphereState<Field> air {
    atmosphere.state_at_altitude(altitude)};
  const Vector3<Field> air_velocity {subtract(
    velocity, Atmosphere::surface_frame_velocity(planet, position))};
  const Field air_speed {norm(air_velocity)};
  const Field dynamic_pressure {
    air.density * air_speed * air_speed / static_cast<Field>(2)};
  const Field mach {air_speed / air.speed_of_sound};
  const Field lift {dynamic_pressure * vehicle.lift_and_drag.lift(mach)};
  const Field drag {dynamic_pressure * vehicle.lift_and_drag.drag(mach)};

  Vector3<Field> acceleration {
    Atmosphere::gravitational_acceleration(planet, position)};
  if (air_speed > static_cast<Field>(0))
  {
    const Vector3<Field> forward {
      scale(air_velocity, static_cast<Field>(1) / air_speed)};
    const Vector3<Field> upward {closest_perpendicular(forward, position)};
    const Vector3<Field> right {cross(forward, upward)};
    acceleration = add_scaled(acceleration, -drag, forward);
    acceleration = add_scaled(acceleration, lift * bank_cosine, upward);
    acceleration = add_scaled(acceleration, lift * bank_sine, right);
  }
  return EntryMotion<Field> {
    acceleration,
    air_speed,
    altitude,
    air.density,
    air.pressure,
    dynamic_pressure,
    lift,
    drag};
}

/// Where a prediction ends.
template <std::floating_point Field = double>
struct EntryBounds
{
  Field end_speed; ///< m/s relative to the air, at which the entry is over
  Field floor_altitude; ///< m, below which a flight counts as fallen short
  /// m, above which a climbing vehicle counts as skipped out
  Field ceiling_altitude;

  /// Speed in m/s, above zero; altitudes in m, the ceiling above the floor.
  /// Host only.
  /// \throws std::invalid_argument for other numbers.
  static EntryBounds create(
    const Field end_speed,
    const Field floor_altitude,
    const Field ceiling_altitude)
  {
    if (!(std::isfinite(floor_altitude) && std::isfinite(ceiling_altitude) &&
      ceiling_altitude > floor_altitude))
    {
      throw std::invalid_argument("ceiling_altitude");
    }
    return EntryBounds {
      Details::checked_positive(end_speed, "end_speed"),
      floor_altitude,
      ceiling_altitude};
  }
};

/// How the vehicle keeps above the altitudes that its limits and the floor
/// forbid, whatever the range asks for: section 5.4. The law flies by it, and
/// the prediction knows it.
template <std::floating_point Field = double>
struct EntryProtection
{
  EntryLimits<Field> limits;
  Field floor_altitude; ///< m
  /// s, the time constant with which the altitude may approach the lowest one
  /// that is allowed. About as long as the body needs to turn its lift upward,
  /// and longer than the sink speed over e times the acceleration that the lift
  /// gives.
  Field limit_time;
  Field greatest_lift_fraction; ///< greatest cos(bank) the vehicle may fly

  /// The least cos(bank) with which the altitude approaches the lowest one
  /// allowed like a critically damped oscillator, or slower: equation (5.3). No
  /// more than the greatest one, and negative while there is nothing to fear.
  /// Inertial position in m and velocity in m/s, the altitude in m, the speed
  /// relative to the air in m/s, the ambient pressure and the dynamic pressure
  /// in Pa, all three above zero, lift and drag per dynamic pressure and mass
  /// in m^2/kg, the lift above zero.
  COSMOS_HOST_DEVICE Field least_lift_fraction(
    const Atmosphere::Planet<Field>& planet,
    const Algebra::FixedSize::Vector3<Field>& position,
    const Algebra::FixedSize::Vector3<Field>& velocity,
    const Field altitude,
    const Field air_speed,
    const Field ambient_pressure,
    const Field dynamic_pressure,
    const Field lift,
    const Field drag) const
  {
    using namespace Algebra::FixedSize;

    const Field two {static_cast<Field>(2)};
    const Field density {two * dynamic_pressure / (air_speed * air_speed)};
    const Field gravity {
      norm(Atmosphere::gravitational_acceleration(planet, position))};
    // The altitude grows along the normal of the ellipsoid, to which the
    // velocity of the ground is perpendicular.
    const Vector3<Field> vertical {Atmosphere::east_north_up(
      Atmosphere::geodetic_position(planet, position))[2]};
    const Field climb {dot(vertical, velocity)};
    const Field relief {
      (norm_squared(velocity) - climb * climb) / norm(position)};
    const Field time {limit_time};
    // The limits move down while the vehicle slows down: equation (5.4).
    const Field deceleration {
      drag * dynamic_pressure + gravity * climb / air_speed};
    const Field slowed {
      air_speed * std::exp(-two * time * deceleration / air_speed)};
    const Field scale_height {ambient_pressure / (density * gravity)};
    const Field above_limits {scale_height *
      std::log(limits.greatest_density(slowed, lift, drag) / density)};
    const Field above {
      Details::smaller(above_limits, altitude - floor_altitude)};
    // The upward part of the drag is not counted on.
    const Field bound {
      (gravity - relief - (two * climb + above / time) / time) /
        (lift * dynamic_pressure)};
    return Details::smaller(bound, greatest_lift_fraction);
  }
};

/// How a predicted entry ends.
enum class EntryEnd
{
  SpeedReached, ///< at the end speed
  FellShort, ///< at the floor, faster than the end speed
  SkippedOut, ///< climbing through the ceiling
  StepsUsedUp ///< still flying after the last step
};

/// A predicted entry.
template <std::floating_point Field = double>
struct EntryPrediction
{
  EntryEnd end;
  Field duration; ///< s, from now to the end
  Algebra::FixedSize::Vector3<Field> position; ///< m, inertial, at the end
  Algebra::FixedSize::Vector3<Field> velocity; ///< m/s, inertial, at the end
  /// J/m^2 at the stagnation point, convective, cold wall
  Field heat_load;
  Field peak_heat_flux; ///< W/m^2, greatest value at a step
  Field peak_dynamic_pressure; ///< Pa, greatest value at a step
  /// Greatest aerodynamic force at a step over mass times 9.80665 m/s^2.
  Field peak_load_factor;
};

namespace Details
{

/// What a prediction integrates, and its rate of change.
template <std::floating_point Field>
struct EntryState
{
  Algebra::FixedSize::Vector3<Field> position; ///< m, inertial
  Algebra::FixedSize::Vector3<Field> velocity; ///< m/s, inertial
  Field heat_load; ///< J/m^2

  COSMOS_HOST_DEVICE EntryState add_scaled(
    const Field factor,
    const EntryState& direction) const
  {
    return EntryState {
      Algebra::FixedSize::add_scaled(position, factor, direction.position),
      Algebra::FixedSize::add_scaled(velocity, factor, direction.velocity),
      heat_load + factor * direction.heat_load};
  }
};

/// The surroundings and the vehicle of a prediction. Lives for one call.
template <std::floating_point Field, int CAPACITY>
struct EntryFlight
{
  const Atmosphere::Planet<Field>& planet;
  const Atmosphere::PlanetaryAtmosphere<Field>& atmosphere;
  const EntryVehicle<Field, CAPACITY>& vehicle;

  /// Without the lateral part of the lift.
  COSMOS_HOST_DEVICE EntryMotion<Field> motion(
    const EntryState<Field>& state,
    const Field lift_fraction) const
  {
    return entry_motion(
      planet, atmosphere, vehicle, state.position, state.velocity,
      lift_fraction, static_cast<Field>(0));
  }

  COSMOS_HOST_DEVICE Field heat_flux(const EntryMotion<Field>& motion) const
  {
    return stagnation_point_heat_flux(
      vehicle.heat_flux_coefficient, vehicle.nose_radius, motion.density,
      motion.air_speed);
  }
};

/// The rate of change of an EntryState with one cos(bank).
template <std::floating_point Field, int CAPACITY>
struct EntryDerivative
{
  const EntryFlight<Field, CAPACITY>& flight;
  Field lift_fraction;

  COSMOS_HOST_DEVICE EntryState<Field> operator()(
    const Field,
    const EntryState<Field>& state) const
  {
    const EntryMotion<Field> motion {flight.motion(state, lift_fraction)};
    return EntryState<Field> {
      state.velocity, motion.acceleration, flight.heat_flux(motion)};
  }
};

/// The prediction with every step divided by `refinement`.
template <std::floating_point Field, int CAPACITY>
COSMOS_HOST_DEVICE EntryPrediction<Field> predict_entry_refined(
  const Atmosphere::Planet<Field>& planet,
  const Atmosphere::PlanetaryAtmosphere<Field>& atmosphere,
  const EntryVehicle<Field, CAPACITY>& vehicle,
  const EntryBounds<Field>& bounds,
  const EntryProtection<Field>& protection,
  const Algebra::FixedSize::Vector3<Field>& position,
  const Algebra::FixedSize::Vector3<Field>& velocity,
  const Field lift_fraction,
  const int refinement)
{
  using Algebra::FixedSize::dot;
  using Algebra::FixedSize::norm;

  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  const EntryFlight<Field, CAPACITY> flight {planet, atmosphere, vehicle};
  EntryState<Field> state {position, velocity, zero};
  EntryMotion<Field> now {flight.motion(state, lift_fraction)};
  EntryPrediction<Field> prediction {
    EntryEnd::StepsUsedUp, zero, position, velocity, zero, zero, zero, zero};
  if (now.air_speed <= bounds.end_speed)
  {
    prediction.end = EntryEnd::SpeedReached;
    return prediction;
  }

  const Field parts {static_cast<Field>(refinement)};
  const Field longest_step {static_cast<Field>(LONGEST_STEP) / parts};
  const Field greatest_climb {static_cast<Field>(GREATEST_CLIMB) / parts};
  const Field relative_loss {std::log(now.air_speed / bounds.end_speed) /
    (static_cast<Field>(SPEED_STEPS) * parts)};
  for (int i {0}; i < PREDICTION_STEPS * refinement; ++i)
  {
    const Field load {
      std::sqrt(now.lift * now.lift + now.drag * now.drag) /
        static_cast<Field>(Atmosphere::earth_standard_gravity)};
    prediction.peak_load_factor = larger(prediction.peak_load_factor, load);
    prediction.peak_heat_flux =
      larger(prediction.peak_heat_flux, flight.heat_flux(now));
    prediction.peak_dynamic_pressure =
      larger(prediction.peak_dynamic_pressure, now.dynamic_pressure);

    Field flown {lift_fraction};
    if (now.lift > zero)
    {
      const Field pressure {now.dynamic_pressure};
      flown = larger(flown, protection.least_lift_fraction(
        planet, state.position, state.velocity, now.altitude, now.air_speed,
        now.ambient_pressure, pressure, now.lift / pressure,
        now.drag / pressure));
    }
    const EntryDerivative<Field, CAPACITY> derivative {flight, flown};

    // Equation (5.1).
    const Field climb {
      std::abs(dot(state.position, state.velocity) / norm(state.position))};
    const Field longest {climb * longest_step > greatest_climb ?
      greatest_climb / climb : longest_step};
    const Field loss {relative_loss * now.air_speed};
    const Field step {now.drag * longest > loss ? loss / now.drag : longest};
    const EntryState<Field> next {
      Numerical::ODE::runge_kutta_4_step_state(derivative, zero, state, step)};
    const EntryMotion<Field> after {flight.motion(next, lift_fraction)};

    // The part of the step before the first of the two ends inside it.
    Field part {one};
    if (after.air_speed <= bounds.end_speed)
    {
      part = (now.air_speed - bounds.end_speed) /
        (now.air_speed - after.air_speed);
      prediction.end = EntryEnd::SpeedReached;
    }
    if (after.altitude < bounds.floor_altitude)
    {
      const Field to_floor {now.altitude > bounds.floor_altitude ?
        (now.altitude - bounds.floor_altitude) /
          (now.altitude - after.altitude) :
        zero};
      if (prediction.end != EntryEnd::SpeedReached || to_floor < part)
      {
        part = to_floor;
        prediction.end = EntryEnd::FellShort;
      }
    }
    if (part < one)
    {
      const EntryState<Field> change {next.add_scaled(-one, state)};
      state = state.add_scaled(part, change);
    }
    else
    {
      state = next;
    }
    prediction.duration = prediction.duration + part * step;
    if (prediction.end == EntryEnd::StepsUsedUp &&
      after.altitude > bounds.ceiling_altitude &&
      dot(state.position, state.velocity) > zero)
    {
      prediction.end = EntryEnd::SkippedOut;
    }
    if (prediction.end != EntryEnd::StepsUsedUp)
    {
      break;
    }
    now = after;
  }
  prediction.position = state.position;
  prediction.velocity = state.velocity;
  prediction.heat_load = state.heat_load;
  return prediction;
}

} // namespace Details

/// Fly on from an inertial position in m and velocity in m/s with the vertical
/// part `lift_fraction` = cos(bank) of the lift, or more in the steps at whose
/// beginning the protection asks for it, and no lateral part, until one of the
/// bounds is met: section 5.1.
template <std::floating_point Field, int CAPACITY>
COSMOS_HOST_DEVICE EntryPrediction<Field> predict_entry(
  const Atmosphere::Planet<Field>& planet,
  const Atmosphere::PlanetaryAtmosphere<Field>& atmosphere,
  const EntryVehicle<Field, CAPACITY>& vehicle,
  const EntryBounds<Field>& bounds,
  const EntryProtection<Field>& protection,
  const Algebra::FixedSize::Vector3<Field>& position,
  const Algebra::FixedSize::Vector3<Field>& velocity,
  const Field lift_fraction)
{
  return Details::predict_entry_refined(
    planet, atmosphere, vehicle, bounds, protection, position, velocity,
    lift_fraction, 1);
}

/// J/kg, kinetic energy relative to the planet less the potentials whose
/// gradients are gravitation and the centrifugal acceleration: E of equation
/// (3.3). Only drag changes it. Inertial position in m and velocity in m/s.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field planet_relative_energy(
  const Atmosphere::Planet<Field>& planet,
  const Algebra::FixedSize::Vector3<Field>& position,
  const Algebra::FixedSize::Vector3<Field>& velocity)
{
  using namespace Algebra::FixedSize;

  const Vector3<Field> carried {
    Atmosphere::surface_frame_velocity(planet, position)};
  const Vector3<Field> relative {subtract(velocity, carried)};
  return (norm_squared(relative) - norm_squared(carried)) /
    static_cast<Field>(2) -
    Atmosphere::gravitational_potential(planet, position);
}

} // namespace Descent
} // namespace Guidance
} // namespace Flight

#endif // FLIGHT_GUIDANCE_DESCENT_ENTRY_PREDICTION_H
