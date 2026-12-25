#ifndef ASTRODYNAMICS_EPHEMERIS_H
#define ASTRODYNAMICS_EPHEMERIS_H

#include "Astrodynamics/Frames.h"

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace Astrodynamics
{
namespace Ephemeris
{

template <std::floating_point Field = double>
using Vector3 = Algebra::Modules::Vectors::Vector3<Field>;

/// Low-precision solar and lunar positions, kilometers, from Julian centuries
/// of terrestrial time. The series is the one in pious_squid. The Sun is
/// rotated from the ecliptic of date into the J2000 mean equator by the
/// existing IAU 1976 precession. The Moon is rotated only by the obliquity
/// of date, which is the Dart function, and is left in that equator.

template <std::floating_point Field = double>
inline constexpr Field astronomical_unit_km()
{
  return static_cast<Field>(149597870.0);
}

template <std::floating_point Field = double>
inline constexpr Field sun_gravitational_parameter_km3_s2()
{
  return static_cast<Field>(1.32712428e11);
}

template <std::floating_point Field = double>
inline constexpr Field sun_radius_km()
{
  return static_cast<Field>(695500.0);
}

template <std::floating_point Field = double>
inline constexpr Field moon_gravitational_parameter_km3_s2()
{
  return static_cast<Field>(4902.799);
}

template <std::floating_point Field = double>
inline constexpr Field moon_radius_km()
{
  return static_cast<Field>(1738.0);
}

template <std::floating_point Field = double>
inline constexpr Field earth_equatorial_radius_km()
{
  return static_cast<Field>(6378.137);
}

/// Solar radiation pressure at one astronomical unit, N/m^2.
template <std::floating_point Field = double>
inline constexpr Field solar_pressure_at_one_au_n_m2()
{
  return static_cast<Field>(4.56e-6);
}

namespace detail
{

template <std::floating_point Field>
Field degrees(const Field value)
{
  return value * std::numbers::pi_v<Field> / static_cast<Field>(180);
}

template <std::floating_point Field>
void require_centuries(const Field julian_centuries_tt)
{
  if (!std::isfinite(julian_centuries_tt))
  {
    throw std::invalid_argument("Julian centuries of TT");
  }
}

} // namespace detail

template <std::floating_point Field>
Vector3<Field> sun_position_km(const Field julian_centuries_tt)
{
  detail::require_centuries(julian_centuries_tt);
  const Field t {julian_centuries_tt};
  const Field mean_longitude {detail::degrees(
    static_cast<Field>(280.460) + static_cast<Field>(36000.771) * t)};
  const Field mean_anomaly {detail::degrees(
    static_cast<Field>(357.5291092) + static_cast<Field>(35999.05034) * t)};
  const Field ecliptic_longitude {mean_longitude
    + detail::degrees(static_cast<Field>(1.914666471)) * std::sin(mean_anomaly)
    + detail::degrees(static_cast<Field>(0.019994643)) * std::sin(
      static_cast<Field>(2) * mean_anomaly)};
  const Field distance_au {static_cast<Field>(1.000140612)
    - static_cast<Field>(0.016708617) * std::cos(mean_anomaly)
    - static_cast<Field>(0.000139589) * std::cos(static_cast<Field>(2) * mean_anomaly)};
  const Field obliquity {detail::degrees(
    static_cast<Field>(23.439291) - static_cast<Field>(0.0130042) * t)};
  const Field scale {distance_au * astronomical_unit_km<Field>()};
  const Vector3<Field> ecliptic {
    scale * std::cos(ecliptic_longitude),
    scale * std::cos(obliquity) * std::sin(ecliptic_longitude),
    scale * std::sin(obliquity) * std::sin(ecliptic_longitude)};
  return Frames::inverse_precession(
    ecliptic, Frames::precession_angles(julian_centuries_tt));
}

template <std::floating_point Field>
Vector3<Field> moon_position_km(const Field julian_centuries_tt)
{
  detail::require_centuries(julian_centuries_tt);
  const Field t {julian_centuries_tt};
  const Field longitude {detail::degrees(
    static_cast<Field>(218.32) + static_cast<Field>(481267.8813) * t
    + static_cast<Field>(6.29) * std::sin(detail::degrees(
      static_cast<Field>(134.9) + static_cast<Field>(477198.85) * t))
    - static_cast<Field>(1.27) * std::sin(detail::degrees(
      static_cast<Field>(259.2) - static_cast<Field>(413335.38) * t))
    + static_cast<Field>(0.66) * std::sin(detail::degrees(
      static_cast<Field>(235.7) + static_cast<Field>(890534.23) * t))
    + static_cast<Field>(0.21) * std::sin(detail::degrees(
      static_cast<Field>(269.9) + static_cast<Field>(954397.70) * t))
    - static_cast<Field>(0.19) * std::sin(detail::degrees(
      static_cast<Field>(357.5) + static_cast<Field>(35999.05) * t))
    - static_cast<Field>(0.11) * std::sin(detail::degrees(
      static_cast<Field>(186.6) + static_cast<Field>(966404.05) * t)))};
  const Field latitude {detail::degrees(
    static_cast<Field>(5.13) * std::sin(detail::degrees(
      static_cast<Field>(93.3) + static_cast<Field>(483202.03) * t))
    + static_cast<Field>(0.28) * std::sin(detail::degrees(
      static_cast<Field>(228.2) + static_cast<Field>(960400.87) * t))
    - static_cast<Field>(0.28) * std::sin(detail::degrees(
      static_cast<Field>(318.3) + static_cast<Field>(6003.18) * t))
    - static_cast<Field>(0.17) * std::sin(detail::degrees(
      static_cast<Field>(217.6) - static_cast<Field>(407332.20) * t)))};
  const Field parallax {detail::degrees(
    static_cast<Field>(0.9508)
    + static_cast<Field>(0.0518) * std::cos(detail::degrees(
      static_cast<Field>(134.9) + static_cast<Field>(477198.85) * t))
    + static_cast<Field>(0.0095) * std::cos(detail::degrees(
      static_cast<Field>(259.2) - static_cast<Field>(413335.38) * t))
    + static_cast<Field>(0.0078) * std::cos(detail::degrees(
      static_cast<Field>(235.7) + static_cast<Field>(890534.23) * t))
    + static_cast<Field>(0.0028) * std::cos(detail::degrees(
      static_cast<Field>(269.9) + static_cast<Field>(954397.7) * t)))};
  const Field sine_parallax {std::sin(parallax)};
  if (!(sine_parallax > static_cast<Field>(0)))
  {
    throw std::invalid_argument("lunar parallax");
  }
  const Field radius {static_cast<Field>(1) / sine_parallax};
  const Field obliquity {detail::degrees(
    static_cast<Field>(23.439291) - static_cast<Field>(0.0130042) * t)};
  const Field scale {radius * earth_equatorial_radius_km<Field>()};
  const Field cosine_latitude {std::cos(latitude)};
  const Field sine_longitude {std::sin(longitude)};
  return Vector3<Field>{
    scale * cosine_latitude * std::cos(longitude),
    scale * (std::cos(obliquity) * cosine_latitude * sine_longitude
      - std::sin(obliquity) * std::sin(latitude)),
    scale * (std::sin(obliquity) * cosine_latitude * sine_longitude
      + std::cos(obliquity) * std::sin(latitude))};
}

} // namespace Ephemeris
} // namespace Astrodynamics

#endif
