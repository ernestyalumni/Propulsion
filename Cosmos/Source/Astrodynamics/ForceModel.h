#ifndef ASTRODYNAMICS_FORCE_MODEL_H
#define ASTRODYNAMICS_FORCE_MODEL_H

#include "Astrodynamics/Ephemeris.h"
#include "Astrodynamics/RelativeMotion.h"
#include "Astrodynamics/SatelliteModels.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace Astrodynamics
{
namespace ForceModel
{

template <std::floating_point Field = double>
using Vector3 = Algebra::Modules::Vectors::Vector3<Field>;

/// Cannonball drag. Density is kg/m^3. The state is kilometers and km/s.
/// `angular_velocity` is the inertial spin of the atmosphere, rad/s.
/// Zero density, coefficient, or area contributes nothing.
template <std::floating_point Field>
struct DragForce
{
  Field density_kg_m3 {0};
  Field coefficient {0};
  Field area_m2 {0};
  Field mass_kg {1};
  Vector3<Field> angular_velocity {};
};

/// Solar radiation. Zero reflectivity or area contributes nothing.
/// `sun_position_km` is geocentric. Eclipse uses the spherical lighting
/// fraction already in SatelliteModels.
template <std::floating_point Field>
struct RadiationForce
{
  Field reflectivity {0};
  Field area_m2 {0};
  Field mass_kg {1};
  Vector3<Field> sun_position_km {};
  Field earth_radius_km {Ephemeris::earth_equatorial_radius_km<Field>()};
  Field sun_radius_km {Ephemeris::sun_radius_km<Field>()};
  bool eclipse {true};
};

/// A third body. Zero gravitational parameter contributes nothing.
template <std::floating_point Field>
struct ThirdBody
{
  Field gravitational_parameter {0};
  Vector3<Field> position_km {};
};

/// Finite RIC burn. `delta_v_km_s` is radial, in-track, cross-track.
/// Duration is the burn length in seconds. A nonpositive duration contributes
/// no acceleration; the impulsive jump is `apply_impulsive_thrust`.
template <std::floating_point Field>
struct RicThrust
{
  Vector3<Field> delta_v_km_s {};
  Field duration_s {0};
};

template <std::floating_point Field>
Vector3<Field> cross(const Vector3<Field>& a, const Vector3<Field>& b)
{
  return Vector3<Field>{
    a.y() * b.z() - a.z() * b.y(),
    a.z() * b.x() - a.x() * b.z(),
    a.x() * b.y() - a.y() * b.x()};
}

template <std::floating_point Field>
Vector3<Field> point_mass_acceleration(
  const Vector3<Field>& position_km,
  const Field gravitational_parameter)
{
  if (!(gravitational_parameter > static_cast<Field>(0)))
  {
    throw std::invalid_argument("central gravitational parameter");
  }
  const Field radius {position_km.norm()};
  if (!(radius > static_cast<Field>(0)))
  {
    throw std::invalid_argument("satellite position is singular");
  }
  const Field scale {
    -gravitational_parameter / (radius * radius * radius)};
  return position_km * scale;
}

template <std::floating_point Field>
Vector3<Field> drag_acceleration(
  const Vector3<Field>& position_km,
  const Vector3<Field>& velocity_km_s,
  const DragForce<Field>& drag)
{
  if (!(drag.density_kg_m3 >= static_cast<Field>(0))
      || !(drag.coefficient >= static_cast<Field>(0))
      || !(drag.area_m2 >= static_cast<Field>(0)))
  {
    throw std::invalid_argument("drag coefficients");
  }
  if (!(drag.density_kg_m3 > static_cast<Field>(0))
      || !(drag.coefficient > static_cast<Field>(0))
      || !(drag.area_m2 > static_cast<Field>(0)))
  {
    return Vector3<Field>{};
  }
  if (!(drag.mass_kg > static_cast<Field>(0)))
  {
    throw std::invalid_argument("drag mass");
  }
  const Vector3<Field> relative_km_s {
    SatelliteModels::atmosphere_relative_velocity(
      position_km, velocity_km_s, drag.angular_velocity)};
  const Vector3<Field> relative_m_s {relative_km_s * static_cast<Field>(1000)};
  const Field speed {relative_m_s.norm()};
  if (!(speed > static_cast<Field>(0)))
  {
    return Vector3<Field>{};
  }
  // speed is m/s. relative_km_s is that same vector in km/s, so the
  // m/s^2 result divided by 1000 is this product with no further factor.
  const Field scale {-static_cast<Field>(0.5) * drag.density_kg_m3
    * drag.coefficient * drag.area_m2 / drag.mass_kg * speed};
  return relative_km_s * scale;
}

template <std::floating_point Field>
Vector3<Field> radiation_acceleration(
  const Vector3<Field>& position_km,
  const RadiationForce<Field>& radiation)
{
  if (!(radiation.reflectivity >= static_cast<Field>(0))
      || !(radiation.area_m2 >= static_cast<Field>(0)))
  {
    throw std::invalid_argument("radiation coefficients");
  }
  if (!(radiation.reflectivity > static_cast<Field>(0))
      || !(radiation.area_m2 > static_cast<Field>(0)))
  {
    return Vector3<Field>{};
  }
  if (!(radiation.mass_kg > static_cast<Field>(0)))
  {
    throw std::invalid_argument("radiation mass");
  }
  const Vector3<Field> toward_sun {radiation.sun_position_km - position_km};
  const Field distance {toward_sun.norm()};
  if (!(distance > static_cast<Field>(0)))
  {
    throw std::invalid_argument("solar direction is singular");
  }
  Field lighting {static_cast<Field>(1)};
  if (radiation.eclipse)
  {
    const Field radius {position_km.norm()};
    if (!(radius > radiation.earth_radius_km)
        || !(radiation.sun_radius_km > static_cast<Field>(0))
        || !(radiation.earth_radius_km >= static_cast<Field>(0)))
    {
      return Vector3<Field>{};
    }
    const Field earth_angle {std::asin(radiation.earth_radius_km / radius)};
    const Field sun_angle {std::asin(std::min(
      static_cast<Field>(1), radiation.sun_radius_km / distance))};
    const Vector3<Field> night {position_km * static_cast<Field>(-1)};
    const Field cosine {toward_sun.dot(night) / (distance * radius)};
    const Field clamped {std::max(
      static_cast<Field>(-1), std::min(static_cast<Field>(1), cosine))};
    const Field separation {std::acos(clamped)};
    lighting = SatelliteModels::solar_lighting_fraction(
      separation, earth_angle, sun_angle);
  }
  const Field pressure {SatelliteModels::inverse_square_pressure(
    Ephemeris::solar_pressure_at_one_au_n_m2<Field>(),
    Ephemeris::astronomical_unit_km<Field>(),
    distance,
    lighting)};
  const Vector3<Field> meters_per_second_squared {
    SatelliteModels::solar_radiation_acceleration(
      toward_sun, pressure, radiation.reflectivity, radiation.area_m2,
      radiation.mass_kg)};
  return meters_per_second_squared / static_cast<Field>(1000);
}

template <std::floating_point Field>
Vector3<Field> thrust_acceleration(
  const Vector3<Field>& position_km,
  const Vector3<Field>& velocity_km_s,
  const RicThrust<Field>& thrust)
{
  if (!std::isfinite(thrust.duration_s) || !(thrust.duration_s >= static_cast<Field>(0)))
  {
    throw std::invalid_argument("thrust duration");
  }
  if (!(thrust.duration_s > static_cast<Field>(0))
      || !(thrust.delta_v_km_s.norm() > static_cast<Field>(0)))
  {
    return Vector3<Field>{};
  }
  const RelativeMotion::RicBasis<Field> basis {
    RelativeMotion::ric_basis(position_km, velocity_km_s)};
  return RelativeMotion::ric_to_inertial(
    basis, thrust.delta_v_km_s / thrust.duration_s);
}

/// Add the RIC delta-v to the inertial velocity. The burn is instantaneous.
template <std::floating_point Field>
Vector3<Field> apply_impulsive_thrust(
  const Vector3<Field>& position_km,
  const Vector3<Field>& velocity_km_s,
  const Vector3<Field>& delta_v_km_s)
{
  const RelativeMotion::RicBasis<Field> basis {
    RelativeMotion::ric_basis(position_km, velocity_km_s)};
  return velocity_km_s + RelativeMotion::ric_to_inertial(basis, delta_v_km_s);
}

/// Sum of point-mass gravity, drag, radiation, two third bodies, and thrust.
/// The result is km/s^2 in the same frame as the state.
template <std::floating_point Field>
Vector3<Field> cowell_acceleration(
  const Vector3<Field>& position_km,
  const Vector3<Field>& velocity_km_s,
  const Field central_gravitational_parameter,
  const DragForce<Field>& drag = {},
  const RadiationForce<Field>& radiation = {},
  const ThirdBody<Field>& sun = {},
  const ThirdBody<Field>& moon = {},
  const RicThrust<Field>& thrust = {})
{
  Vector3<Field> acceleration {point_mass_acceleration(
    position_km, central_gravitational_parameter)};
  acceleration = acceleration + drag_acceleration(position_km, velocity_km_s, drag);
  acceleration = acceleration + radiation_acceleration(position_km, radiation);
  if (sun.gravitational_parameter > static_cast<Field>(0))
  {
    acceleration = acceleration + SatelliteModels::third_body_acceleration(
      position_km, sun.position_km, sun.gravitational_parameter);
  }
  else if (!(sun.gravitational_parameter == static_cast<Field>(0)))
  {
    throw std::invalid_argument("solar gravitational parameter");
  }
  if (moon.gravitational_parameter > static_cast<Field>(0))
  {
    acceleration = acceleration + SatelliteModels::third_body_acceleration(
      position_km, moon.position_km, moon.gravitational_parameter);
  }
  else if (!(moon.gravitational_parameter == static_cast<Field>(0)))
  {
    throw std::invalid_argument("lunar gravitational parameter");
  }
  acceleration = acceleration + thrust_acceleration(position_km, velocity_km_s, thrust);
  return acceleration;
}

} // namespace ForceModel
} // namespace Astrodynamics

#endif
