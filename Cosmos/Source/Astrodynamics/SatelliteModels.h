#ifndef ASTRODYNAMICS_SATELLITE_MODELS_H
#define ASTRODYNAMICS_SATELLITE_MODELS_H

#include "Algebra/Modules/Vectors/Vector3.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace Astrodynamics
{
namespace SatelliteModels
{

template <std::floating_point Field = double>
using Vector3 = Algebra::Modules::Vectors::Vector3<Field>;

template <std::floating_point Field>
Vector3<Field> cross(const Vector3<Field>& a, const Vector3<Field>& b)
{
  return Vector3<Field>{
    a.y() * b.z() - a.z() * b.y(),
    a.z() * b.x() - a.x() * b.z(),
    a.x() * b.y() - a.y() * b.x()};
}

/// Nominal Earth rotation about the celestial intermediate pole, rad/s,
/// before the length-of-day correction. IERS Conventions value.
template <std::floating_point Field = double>
inline constexpr Field earth_rotation_rate_iers()
{
  return static_cast<Field>(7.292115146706979e-5);
}

/// Older IAU nominal Earth rotation, rad/s.
template <std::floating_point Field = double>
inline constexpr Field earth_rotation_rate_iau_1980()
{
  return static_cast<Field>(7.2921158553e-5);
}

template <std::floating_point Field = double>
inline constexpr Field terrestrial_minus_atomic_seconds()
{
  return static_cast<Field>(32.184);
}

/// Periodic part of TDB minus TT, seconds. M is the mean anomaly of the
/// Earth's orbit, in radians.
template <std::floating_point Field>
Field tdb_minus_tt_seconds(const Field mean_anomaly)
{
  return static_cast<Field>(0.001658) * std::sin(mean_anomaly)
    + static_cast<Field>(0.00001385) * std::sin(
        static_cast<Field>(2) * mean_anomaly);
}

/// Greenwich mean sidereal time, radians, from Julian centuries of UT1.
/// The cubic term carries the IAU sign.
template <std::floating_point Field>
Field greenwich_mean_sidereal_time(const Field julian_centuries_ut1)
{
  const Field T {julian_centuries_ut1};
  const Field T2 {T * T};
  const Field seconds {
    static_cast<Field>(67310.54841)
    + (static_cast<Field>(876600.0 * 3600.0) + static_cast<Field>(8640184.812866)) * T
    + static_cast<Field>(0.093104) * T2
    - static_cast<Field>(6.2e-6) * T2 * T};
  const Field day {static_cast<Field>(86400)};
  Field wrapped {std::fmod(seconds, day)};
  if (wrapped < static_cast<Field>(0))
  {
    wrapped += day;
  }
  return wrapped / day * static_cast<Field>(2) * std::numbers::pi_v<Field>;
}

/// Acceleration of a satellite relative to the central body, from a
/// point-mass third body. Positions are relative to the central body.
template <std::floating_point Field>
Vector3<Field> third_body_acceleration(
  const Vector3<Field>& position,
  const Vector3<Field>& body_position,
  const Field gravitational_parameter)
{
  if (!(gravitational_parameter > static_cast<Field>(0)))
  {
    throw std::invalid_argument("third body gravitational parameter");
  }
  const Vector3<Field> separation {body_position - position};
  const Field separation_norm {separation.norm()};
  const Field body_norm {body_position.norm()};
  if (!(separation_norm > static_cast<Field>(0)) || !(body_norm > static_cast<Field>(0)))
  {
    throw std::invalid_argument("third body position is singular");
  }
  const Field separation_cube {
    separation_norm * separation_norm * separation_norm};
  const Field body_cube {body_norm * body_norm * body_norm};
  return separation * (gravitational_parameter / separation_cube)
    - body_position * (gravitational_parameter / body_cube);
}

struct HohmannBurn
{
  double departure_delta_v;
  double arrival_delta_v;
  double time_of_flight;
};

/// Two-impulse transfer between circular, coplanar orbits.
inline HohmannBurn hohmann_transfer(
  const double gravitational_parameter,
  const double inner_radius,
  const double outer_radius)
{
  if (!(gravitational_parameter > 0.0) || !(inner_radius > 0.0)
      || !(outer_radius > 0.0))
  {
    throw std::invalid_argument("Hohmann radii and mu must be positive");
  }
  const double inner_speed {std::sqrt(gravitational_parameter / inner_radius)};
  const double outer_speed {std::sqrt(gravitational_parameter / outer_radius)};
  const double sum {inner_radius + outer_radius};
  const HohmannBurn burn {
    inner_speed * (std::sqrt(2.0 * outer_radius / sum) - 1.0),
    outer_speed * (1.0 - std::sqrt(2.0 * inner_radius / sum)),
    std::numbers::pi * std::sqrt(sum * sum * sum / (8.0 * gravitational_parameter))};
  return burn;
}

struct ClassicalElements
{
  double semimajor_axis;
  double eccentricity;
  double inclination;
  double right_ascension;
  double argument_of_periapsis;
  double mean_anomaly;
  double gravitational_parameter;
};

struct EquinoctialElements
{
  double a_f;
  double a_g;
  double mean_longitude;
  double mean_motion;
  double chi;
  double psi;
  int direct_factor;
  double gravitational_parameter;
};

inline int direct_factor_for(const double inclination)
{
  const double half_pi {std::numbers::pi / 2.0};
  return inclination <= half_pi ? 1 : -1;
}

inline EquinoctialElements equinoctial_from_classical(const ClassicalElements& orbit)
{
  if (!(orbit.gravitational_parameter > 0.0) || !(orbit.semimajor_axis > 0.0)
      || !(orbit.eccentricity >= 0.0) || !(orbit.eccentricity < 1.0))
  {
    throw std::invalid_argument("equinoctial elements need an ellipse");
  }
  const int direct {direct_factor_for(orbit.inclination)};
  const double half_inclination {0.5 * orbit.inclination};
  const double tangent {std::tan(half_inclination)};
  if (!(tangent > 0.0) && direct < 0)
  {
    throw std::invalid_argument("retrograde equinoctial angle is singular");
  }
  const double latitude_factor {
    direct > 0 ? tangent : 1.0 / tangent};
  const double periapsis_node {
    orbit.argument_of_periapsis
    + static_cast<double>(direct) * orbit.right_ascension};
  const double a3 {orbit.semimajor_axis * orbit.semimajor_axis * orbit.semimajor_axis};
  EquinoctialElements elements {};
  elements.a_f = orbit.eccentricity * std::cos(periapsis_node);
  elements.a_g = orbit.eccentricity * std::sin(periapsis_node);
  elements.mean_longitude = periapsis_node + orbit.mean_anomaly;
  elements.mean_motion = std::sqrt(orbit.gravitational_parameter / a3);
  elements.chi = latitude_factor * std::sin(orbit.right_ascension);
  elements.psi = latitude_factor * std::cos(orbit.right_ascension);
  elements.direct_factor = direct;
  elements.gravitational_parameter = orbit.gravitational_parameter;
  return elements;
}

inline ClassicalElements classical_from_equinoctial(const EquinoctialElements& elements)
{
  if (!(elements.gravitational_parameter > 0.0)
      || !(elements.mean_motion > 0.0)
      || (elements.direct_factor != 1 && elements.direct_factor != -1))
  {
    throw std::invalid_argument("equinoctial state is not an ellipse");
  }
  const double direct {static_cast<double>(elements.direct_factor)};
  const double n2 {elements.mean_motion * elements.mean_motion};
  const double semimajor {
    std::cbrt(elements.gravitational_parameter / n2)};
  const double eccentricity {
    std::sqrt(elements.a_f * elements.a_f + elements.a_g * elements.a_g)};
  const double node_magnitude {
    std::sqrt(elements.chi * elements.chi + elements.psi * elements.psi)};
  const double inclination {
    std::numbers::pi * (1.0 - direct) * 0.5
    + 2.0 * direct * std::atan(node_magnitude)};
  const double right_ascension {std::atan2(elements.chi, elements.psi)};
  const double argument {
    std::atan2(elements.a_g, elements.a_f) - direct * right_ascension};
  const double mean_anomaly {
    elements.mean_longitude - direct * right_ascension - argument};
  return ClassicalElements{
    semimajor,
    eccentricity,
    inclination,
    right_ascension,
    argument,
    mean_anomaly,
    elements.gravitational_parameter};
}

/// Velocity relative to an atmosphere rotating at constant angular velocity.
template <std::floating_point Field>
Vector3<Field> atmosphere_relative_velocity(
  const Vector3<Field>& position,
  const Vector3<Field>& velocity,
  const Vector3<Field>& angular_velocity)
{
  return velocity - cross(angular_velocity, position);
}

template <std::floating_point Field>
Field exponential_density(
  const Field altitude,
  const Field base_altitude,
  const Field base_density,
  const Field scale_height)
{
  if (!(base_density >= static_cast<Field>(0)) || !(scale_height > static_cast<Field>(0)))
  {
    throw std::invalid_argument("exponential atmosphere");
  }
  return base_density * std::exp(-(altitude - base_altitude) / scale_height);
}

/// Harris–Priester density between a night value and a day value.
/// cos_bulge is the cosine of the angle from the apex of the diurnal bulge.
template <std::floating_point Field>
Field harris_priester_density(
  const Field night_density,
  const Field day_density,
  const Field cos_bulge,
  const int cosine_exponent)
{
  if (!(night_density >= static_cast<Field>(0)) || !(day_density >= static_cast<Field>(0))
      || cosine_exponent < 0)
  {
    throw std::invalid_argument("Harris-Priester density");
  }
  const Field cos_half_squared {
    static_cast<Field>(0.5) * (static_cast<Field>(1) + cos_bulge)};
  if (!(cos_half_squared > static_cast<Field>(0)))
  {
    return night_density;
  }
  const Field cos_half {std::sqrt(cos_half_squared)};
  const Field weight {
    cos_half_squared * std::pow(cos_half, static_cast<Field>(cosine_exponent - 2))};
  return night_density + (day_density - night_density) * weight;
}

/// Cannonball acceleration away from the Sun. sun_direction points from the
/// satellite toward the Sun. pressure is N/m^2, area m^2, mass kg.
template <std::floating_point Field>
Vector3<Field> solar_radiation_acceleration(
  const Vector3<Field>& sun_direction,
  const Field pressure,
  const Field reflectivity,
  const Field area,
  const Field mass)
{
  if (!(mass > static_cast<Field>(0)) || !(pressure >= static_cast<Field>(0)))
  {
    throw std::invalid_argument("solar radiation pressure");
  }
  const Field distance {sun_direction.norm()};
  if (!(distance > static_cast<Field>(0)))
  {
    throw std::invalid_argument("solar direction is singular");
  }
  const Field magnitude {pressure * reflectivity * area / mass};
  return sun_direction * (-magnitude / distance);
}

template <std::floating_point Field>
Field inverse_square_pressure(
  const Field pressure_at_reference,
  const Field reference_distance,
  const Field sun_distance,
  const Field lighting_fraction)
{
  if (!(reference_distance > static_cast<Field>(0)) || !(sun_distance > static_cast<Field>(0)))
  {
    throw std::invalid_argument("solar distance");
  }
  const Field ratio {reference_distance / sun_distance};
  return pressure_at_reference * ratio * ratio * lighting_fraction;
}

/// Fraction of the solar disk not covered by a spherical Earth.
/// Angles are the apparent angular separation and the two apparent radii.
template <std::floating_point Field>
Field solar_lighting_fraction(
  const Field separation,
  const Field earth_radius,
  const Field sun_radius)
{
  if (!(earth_radius >= static_cast<Field>(0)) || !(sun_radius > static_cast<Field>(0))
      || !(separation >= static_cast<Field>(0)))
  {
    throw std::invalid_argument("eclipse angles");
  }
  if (separation - earth_radius + sun_radius <= static_cast<Field>(0))
  {
    return static_cast<Field>(0);
  }
  if (!(separation - earth_radius - sun_radius < static_cast<Field>(0)))
  {
    return static_cast<Field>(1);
  }
  const Field separation_squared {separation * separation};
  const Field earth_squared {earth_radius * earth_radius};
  const Field sun_squared {sun_radius * sun_radius};
  const Field inverse_twice {static_cast<Field>(1) / (static_cast<Field>(2) * separation)};
  const Field sun_to_chord {
    (separation_squared + sun_squared - earth_squared) * inverse_twice};
  const Field earth_to_chord {
    (separation_squared + earth_squared - sun_squared) * inverse_twice};
  const Field sun_segment {
    sun_squared * std::acos(sun_to_chord / sun_radius)
    - sun_to_chord * std::sqrt(sun_squared - sun_to_chord * sun_to_chord)};
  const Field earth_segment {
    earth_squared * std::acos(earth_to_chord / earth_radius)
    - earth_to_chord * std::sqrt(earth_squared - earth_to_chord * earth_to_chord)};
  const Field covered {
    (sun_segment + earth_segment) / (std::numbers::pi_v<Field> * sun_squared)};
  return static_cast<Field>(1) - covered;
}

/// Gibbs velocity at the middle of three coplanar position vectors.
template <std::floating_point Field>
Vector3<Field> gibbs_velocity(
  const Vector3<Field>& first,
  const Vector3<Field>& middle,
  const Vector3<Field>& third,
  const Field gravitational_parameter)
{
  if (!(gravitational_parameter > static_cast<Field>(0)))
  {
    throw std::invalid_argument("Gibbs gravitational parameter");
  }
  const Field first_norm {first.norm()};
  const Field middle_norm {middle.norm()};
  const Field third_norm {third.norm()};
  if (!(first_norm > static_cast<Field>(0)) || !(middle_norm > static_cast<Field>(0))
      || !(third_norm > static_cast<Field>(0)))
  {
    throw std::invalid_argument("Gibbs position is singular");
  }
  const Vector3<Field> first_hat {first / first_norm};
  const Vector3<Field> middle_hat {middle / middle_norm};
  const Vector3<Field> third_hat {third / third_norm};
  const Field triple {first_hat.dot(cross(middle_hat, third_hat))};
  const Field clamped {std::max(
    static_cast<Field>(-1), std::min(static_cast<Field>(1), triple))};
  const Field out_of_plane {
    std::abs(std::numbers::pi_v<Field> / static_cast<Field>(2) - std::acos(clamped))};
  const Field limit {
    static_cast<Field>(5.0) * std::numbers::pi_v<Field> / static_cast<Field>(180)};
  if (out_of_plane > limit)
  {
    throw std::invalid_argument("Gibbs positions are not coplanar");
  }
  const Vector3<Field> d_vector {
    cross(first, middle) + cross(middle, third) + cross(third, first)};
  const Vector3<Field> n_vector {
    cross(middle, third) * first_norm
    + cross(third, first) * middle_norm
    + cross(first, middle) * third_norm};
  const Vector3<Field> s_vector {
    first * (middle_norm - third_norm)
    + middle * (third_norm - first_norm)
    + third * (first_norm - middle_norm)};
  const Field scale {std::sqrt(
    gravitational_parameter / (n_vector.norm() * d_vector.norm()))};
  return cross(d_vector, middle) * (scale / middle_norm) + s_vector * scale;
}

} // namespace SatelliteModels
} // namespace Astrodynamics

#endif
