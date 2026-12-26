//------------------------------------------------------------------------------
/// \file FlightCondition.h
/// \brief The air as a vehicle meets it: velocity relative to air that turns
///   with the planet and blows, dynamic pressure, Mach number, and the angles
///   of incidence.
///
/// Derivation: documents/derivations/WindAndFlightCondition.md, section 6.
///
/// On Mars the planet handed in is Planet::mars().with_level_flattening(),
/// because an atmosphere is layered on level surfaces.
///
/// Rust twin: cosmos_atmosphere::flight_condition.
//------------------------------------------------------------------------------
#ifndef ATMOSPHERE_FLIGHT_CONDITION_H
#define ATMOSPHERE_FLIGHT_CONDITION_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Atmosphere/Planet.h"
#include "Atmosphere/PlanetaryAtmosphere.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>

namespace Atmosphere
{

template <std::floating_point Field = double>
struct FlightCondition
{
  Field altitude;  // above the ellipsoid of the planet, m
  // Vehicle minus air, inertial components, m/s.
  Algebra::FixedSize::Vector3<Field> air_relative_velocity;
  Field airspeed;          // m/s
  Field dynamic_pressure;  // rho V^2 / 2, Pa
  Field mach;
  AtmosphereState<Field> atmosphere;

  /// rho V D / mu for a reference length D, m.
  COSMOS_HOST_DEVICE Field reynolds_number(const Field reference_length) const
  {
    return atmosphere.density * airspeed * reference_length /
      atmosphere.dynamic_viscosity;
  }

  /// The mean free path over a reference length, m.
  COSMOS_HOST_DEVICE Field knudsen_number(const Field reference_length) const
  {
    return atmosphere.mean_free_path / reference_length;
  }

  /// The same velocity in body components.
  /// \param attitude unit quaternion, body to inertial.
  COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field>
    body_air_relative_velocity(
      const Algebra::FixedSize::Quaternion<Field>& attitude) const
  {
    return Algebra::FixedSize::transpose_vector_product(
      Algebra::FixedSize::rotation_matrix(attitude), air_relative_velocity);
  }
};

/// v - Omega x r - w, m/s, inertial components.
/// \param wind_inertial of the air relative to the turning planet: mean wind,
///   gust and turbulence together.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> air_relative_velocity(
  const Planet<Field>& planet,
  const Algebra::FixedSize::Vector3<Field>& wind_inertial,
  const Algebra::FixedSize::Vector3<Field>& position,
  const Algebra::FixedSize::Vector3<Field>& velocity)
{
  return Algebra::FixedSize::subtract(
    Algebra::FixedSize::subtract(
      velocity, surface_frame_velocity(planet, position)),
    wind_inertial);
}

/// For a caller that has the geodetic altitude, m, already.
template <std::floating_point Field>
COSMOS_HOST_DEVICE FlightCondition<Field> flight_condition_at_altitude(
  const Planet<Field>& planet,
  const PlanetaryAtmosphere<Field>& atmosphere,
  const Field altitude,
  const Algebra::FixedSize::Vector3<Field>& wind_inertial,
  const Algebra::FixedSize::Vector3<Field>& position,
  const Algebra::FixedSize::Vector3<Field>& velocity)
{
  const AtmosphereState<Field> air {atmosphere.state_at_altitude(altitude)};
  const Algebra::FixedSize::Vector3<Field> relative {
    air_relative_velocity(planet, wind_inertial, position, velocity)};
  const Field airspeed {Algebra::FixedSize::norm(relative)};
  return FlightCondition<Field> {
    altitude,
    relative,
    airspeed,
    static_cast<Field>(0.5) * air.density * airspeed * airspeed,
    airspeed / air.speed_of_sound,
    air};
}

template <std::floating_point Field>
COSMOS_HOST_DEVICE FlightCondition<Field> flight_condition(
  const Planet<Field>& planet,
  const PlanetaryAtmosphere<Field>& atmosphere,
  const Algebra::FixedSize::Vector3<Field>& wind_inertial,
  const Algebra::FixedSize::Vector3<Field>& position,
  const Algebra::FixedSize::Vector3<Field>& velocity)
{
  return flight_condition_at_altitude(
    planet,
    atmosphere,
    geodetic_position(planet, position).altitude,
    wind_inertial,
    position,
    velocity);
}

/// The direction of the velocity relative to the air in body axes, rad.
template <std::floating_point Field = double>
struct AerodynamicAngles
{
  Field angle_of_attack;  // in [-pi, pi], positive with the wind on +z
  Field sideslip;         // in [-pi/2, pi/2], positive with the wind on +y
};

/// alpha = atan2(w, u) and beta = asin(v / V), the latter as
/// atan2(v, sqrt(u^2 + w^2)), which has a value at zero airspeed. Both are 0
/// there, whatever the signs of the zeros.
template <std::floating_point Field>
COSMOS_HOST_DEVICE AerodynamicAngles<Field> aerodynamic_angles(
  const Algebra::FixedSize::Vector3<Field>& body_velocity)
{
  const Field zero {static_cast<Field>(0)};
  const Field u {body_velocity[0]};
  const Field v {body_velocity[1]};
  const Field w {body_velocity[2]};
  const Field in_symmetry_plane {std::sqrt(u * u + w * w)};
  return AerodynamicAngles<Field> {
    // atan2(0, -0) is pi.
    in_symmetry_plane == zero ? zero : std::atan2(w, u),
    // The second argument is never -0, so this is 0 when both are.
    std::atan2(v, in_symmetry_plane)};
}

/// The inverse: V (cos alpha cos beta, sin beta, sin alpha cos beta).
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> body_velocity(
  const Field airspeed,
  const AerodynamicAngles<Field>& angles)
{
  const Field in_symmetry_plane {airspeed * std::cos(angles.sideslip)};
  return Algebra::FixedSize::Vector3<Field> {{
    in_symmetry_plane * std::cos(angles.angle_of_attack),
    airspeed * std::sin(angles.sideslip),
    in_symmetry_plane * std::sin(angles.angle_of_attack)}};
}

} // namespace Atmosphere

#endif // ATMOSPHERE_FLIGHT_CONDITION_H
