//------------------------------------------------------------------------------
/// \file Planet.h
/// \brief A rotating oblate planet: gravity with J2, geodetic coordinates, the
///   local east-north-up axes, and the velocity of the co-rotating frame.
///
/// Derivation: documents/derivations/PlanetaryAtmospheres.md, section 2.
/// Gravity is the gradient of one potential, so it is conservative by
/// construction (Wie 2e Eqs. 3.122, 3.123). The geodetic inverse is the nearest
/// point of the ellipse, found by Newton's method on a decreasing convex
/// function: it has no singular latitude and needs no tolerance.
///
/// Positions are inertial or planet-fixed components with Z along the spin
/// axis. Longitude is measured in whichever of the two is passed in.
///
/// Rust twin: cosmos_atmosphere::planet.
//------------------------------------------------------------------------------
#ifndef ATMOSPHERE_PLANET_H
#define ATMOSPHERE_PLANET_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <numbers>
#include <stdexcept>

namespace Atmosphere
{

/// GM of the Earth with its atmosphere, m^3/s^2. EGM96, ICGEM file header.
inline constexpr double earth_gravitational_parameter {3.986004415e14};
/// Semi-major axis of the WGS 84 ellipsoid, m.
inline constexpr double earth_equatorial_radius {6378137.0};
/// 1 / f of the WGS 84 ellipsoid.
inline constexpr double earth_inverse_flattening {298.257223563};
/// The radius EGM96 refers its coefficients to, m.
inline constexpr double earth_egm96_reference_radius {6378136.3};
/// Fully normalized C20 of EGM96, tide free.
inline constexpr double earth_egm96_normalized_c20 {-4.84165371736e-4};
/// 2 pi 1.00273781191135448 / 86400 s, the rate of the Earth rotation angle,
/// rad/s. Astrodynamics::earth_rotation_rate_iers holds the same number.
inline constexpr double earth_rotation_rate {7.292115146706979e-5};
/// U.S. Standard Atmosphere 1976, p. 3, m/s^2.
inline constexpr double earth_standard_gravity {9.80665};

/// GM of Mars, m^3/s^2. GMM-3, PDS file header: 42828.372854187757 km^3/s^2.
inline constexpr double mars_gravitational_parameter {4.2828372854187757e13};
/// IAU 2015, NAIF pck00011.tpc, m.
inline constexpr double mars_equatorial_radius {3396190.0};
/// IAU 2015, NAIF pck00011.tpc, m.
inline constexpr double mars_polar_radius {3376200.0};
/// The radius GMM-3 refers its coefficients to, m.
inline constexpr double mars_gmm3_reference_radius {3396000.0};
/// Fully normalized C20 of GMM-3.
inline constexpr double mars_gmm3_normalized_c20 {-8.7502113235452894e-4};
/// IAU 2015, NAIF pck00011.tpc, degrees per day.
inline constexpr double mars_rotation_degrees_per_day {350.891982443297};
/// Volumetric mean radius, m. NASA Mars fact sheet.
inline constexpr double mars_mean_radius {3389500.0};
/// Gravity with rotation at latitude 45 degrees on the level surface of the
/// field above, m/s^2. Mars has no conventional value; this one is made the way
/// the U.S. Standard Atmosphere made the Earth's. Note, section 2.6.
inline constexpr double mars_standard_gravity {3.7187};
/// The radius r0 = -2 g / (dg/dz) at the same place, m: the partner of
/// mars_standard_gravity in a geopotential altitude. Not a geometric radius.
inline constexpr double mars_effective_radius {3380500.0};

/// Newton steps that geodetic_position allows itself. The slowest start in
/// double precision needs 47 (note, section 2.4), so the cap is not reached.
inline constexpr int maximum_geodetic_steps {64};
/// Newton steps of level_flattening. Earth and Mars are stationary after 4.
inline constexpr int level_flattening_steps {8};

/// J2 = -sqrt(5) Cbar20 (R_ref / a)^2: undo the full normalization of degree 2,
/// order 0, and refer the harmonic to the equatorial radius a. Only J2 a^2
/// enters the potential, so this is exact.
inline double zonal_harmonic_at_radius(
  const double normalized_c20,
  const double reference_radius,
  const double equatorial_radius)
{
  const double ratio {reference_radius / equatorial_radius};
  return -std::sqrt(5.0) * normalized_c20 * ratio * ratio;
}

/// A planet that is symmetric about its spin axis.
template <std::floating_point Field = double>
struct Planet
{
  Field gravitational_parameter;  // m^3/s^2
  Field equatorial_radius;        // m
  Field flattening;               // (a - b) / a
  Field second_zonal_harmonic;    // J2, unnormalized, positive when oblate
  Field rotation_rate;            // rad/s about +Z
  Field standard_gravity;         // m/s^2, the g0 of geopotential altitude

  /// \throws std::invalid_argument unless GM, a and g0 are positive, f lies in
  ///   [0, 1) and everything is finite.
  static Planet create(
    const Field gravitational_parameter,
    const Field equatorial_radius,
    const Field flattening,
    const Field second_zonal_harmonic,
    const Field rotation_rate,
    const Field standard_gravity)
  {
    const Field zero {static_cast<Field>(0)};
    if (!(gravitational_parameter > zero) ||
      !std::isfinite(gravitational_parameter))
    {
      throw std::invalid_argument("gravitational parameter not positive");
    }
    if (!(equatorial_radius > zero) || !std::isfinite(equatorial_radius))
    {
      throw std::invalid_argument("equatorial radius not positive");
    }
    if (!(flattening >= zero && flattening < static_cast<Field>(1)))
    {
      throw std::invalid_argument("flattening outside [0, 1)");
    }
    if (!std::isfinite(second_zonal_harmonic))
    {
      throw std::invalid_argument("second zonal harmonic not finite");
    }
    if (!std::isfinite(rotation_rate))
    {
      throw std::invalid_argument("rotation rate not finite");
    }
    if (!(standard_gravity > zero) || !std::isfinite(standard_gravity))
    {
      throw std::invalid_argument("standard gravity not positive");
    }
    return Planet {
      gravitational_parameter,
      equatorial_radius,
      flattening,
      second_zonal_harmonic,
      rotation_rate,
      standard_gravity};
  }

  /// WGS 84 ellipsoid with the EGM96 field.
  static Planet earth()
  {
    return create(
      static_cast<Field>(earth_gravitational_parameter),
      static_cast<Field>(earth_equatorial_radius),
      static_cast<Field>(1.0 / earth_inverse_flattening),
      static_cast<Field>(zonal_harmonic_at_radius(
        earth_egm96_normalized_c20,
        earth_egm96_reference_radius,
        earth_equatorial_radius)),
      static_cast<Field>(earth_rotation_rate),
      static_cast<Field>(earth_standard_gravity));
  }

  /// IAU 2015 ellipsoid with the GMM-3 field. That ellipsoid is not a level
  /// surface: whatever reads an atmosphere takes its altitude from
  /// mars().with_level_flattening() (Cosmos/VEHICLE_LIBRARY.md).
  static Planet mars()
  {
    constexpr double seconds_per_day {86400.0};
    return create(
      static_cast<Field>(mars_gravitational_parameter),
      static_cast<Field>(mars_equatorial_radius),
      static_cast<Field>(
        (mars_equatorial_radius - mars_polar_radius) / mars_equatorial_radius),
      static_cast<Field>(zonal_harmonic_at_radius(
        mars_gmm3_normalized_c20,
        mars_gmm3_reference_radius,
        mars_equatorial_radius)),
      static_cast<Field>(
        mars_rotation_degrees_per_day * std::numbers::pi /
          (180.0 * seconds_per_day)),
      static_cast<Field>(mars_standard_gravity));
  }

  /// b = a (1 - f), m.
  COSMOS_HOST_DEVICE Field polar_radius() const
  {
    return equatorial_radius * (static_cast<Field>(1) - flattening);
  }

  /// e^2 = f (2 - f).
  COSMOS_HOST_DEVICE Field first_eccentricity_squared() const
  {
    return flattening * (static_cast<Field>(2) - flattening);
  }

  /// The flattening of the ellipsoid whose equator and poles lie on one level
  /// surface of gravity plus rotation, W = U + Omega^2 (x^2 + y^2) / 2.
  ///
  /// With u = a / c for the polar radius c of that surface and
  /// m = Omega^2 a^3 / GM, W(0, 0, c) = W(a, 0, 0) reads
  /// u - J2 u^3 = 1 + (J2 + m) / 2, and f_level = 1 - 1 / u.
  COSMOS_HOST_DEVICE Field level_flattening() const
  {
    const Field one {static_cast<Field>(1)};
    const Field two {static_cast<Field>(2)};
    const Field three {static_cast<Field>(3)};
    const Field harmonic {second_zonal_harmonic};
    const Field centrifugal_ratio {
      rotation_rate * rotation_rate * equatorial_radius * equatorial_radius *
        equatorial_radius / gravitational_parameter};
    const Field right_hand_side {one + (harmonic + centrifugal_ratio) / two};
    // First order: Clairaut's relation, f = (3 J2 + m) / 2.
    Field u {one + (three * harmonic + centrifugal_ratio) / two};
    for (int step {0}; step < level_flattening_steps; ++step)
    {
      const Field residual {u - harmonic * u * u * u - right_hand_side};
      u = u - residual / (one - three * harmonic * u * u);
    }
    return one - one / u;
  }

  /// The same planet on its level ellipsoid, for altitudes that feed an
  /// atmosphere.
  COSMOS_HOST_DEVICE Planet with_level_flattening() const
  {
    Planet level {*this};
    level.flattening = level_flattening();
    return level;
  }
};

/// U = (GM / r) [1 - J2 (a / r)^2 (3 z^2 / r^2 - 1) / 2], J/kg, zero at
/// infinity. Has no value at the centre.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field gravitational_potential(
  const Planet<Field>& planet,
  const Algebra::FixedSize::Vector3<Field>& position)
{
  const Field one {static_cast<Field>(1)};
  const Field two {static_cast<Field>(2)};
  const Field three {static_cast<Field>(3)};
  const Field r_squared {Algebra::FixedSize::norm_squared(position)};
  const Field radius_ratio_squared {
    planet.equatorial_radius * planet.equatorial_radius / r_squared};
  const Field sine_squared {position[2] * position[2] / r_squared};
  return planet.gravitational_parameter / std::sqrt(r_squared) *
    (one - planet.second_zonal_harmonic * radius_ratio_squared *
      (three * sine_squared - one) / two);
}

/// g = grad U, m/s^2: the attraction alone, central and J2, with no centrifugal
/// part. An inertial equation of motion needs exactly this. Not a number at the
/// centre.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field>
  gravitational_acceleration(
    const Planet<Field>& planet,
    const Algebra::FixedSize::Vector3<Field>& position)
{
  const Field one {static_cast<Field>(1)};
  const Field three {static_cast<Field>(3)};
  const Field five {static_cast<Field>(5)};
  const Field three_halves {static_cast<Field>(1.5)};
  const Field r_squared {Algebra::FixedSize::norm_squared(position)};
  const Field r {std::sqrt(r_squared)};
  const Field central {-planet.gravitational_parameter / (r_squared * r)};
  const Field oblateness {
    three_halves * planet.second_zonal_harmonic *
      (planet.equatorial_radius * planet.equatorial_radius / r_squared)};
  const Field sine_squared {position[2] * position[2] / r_squared};
  const Field equatorial {
    central * (one + oblateness * (one - five * sine_squared))};
  const Field axial {
    central * (one + oblateness * (three - five * sine_squared))};
  return Algebra::FixedSize::Vector3<Field> {{
    equatorial * position[0],
    equatorial * position[1],
    axial * position[2]}};
}

/// Geodetic latitude and longitude, rad, and height above the ellipsoid, m.
template <std::floating_point Field = double>
struct GeodeticPosition
{
  Field latitude;
  Field longitude;
  Field altitude;
};

/// The signed distance to the ellipsoid and the direction of its normal.
///
/// In units of a, with P the distance from the axis, Z the height above the
/// equator, B = 1 - f and the shifted multiplier s, the nearest point of the
/// ellipse is the root of
///   F(s) = (P / (s + e^2))^2 + (B Z / s)^2 - 1,  s > 0,
/// which is decreasing and convex. Newton's method from the left climbs to it
/// and never passes it, so the first step that does not increase s is round-off
/// and ends the loop.
///
/// On the disc Z = 0, P <= e^2 the nearest points are two; the northern one is
/// returned. A position that is not finite gives an altitude that is not a
/// number.
template <std::floating_point Field>
COSMOS_HOST_DEVICE GeodeticPosition<Field> geodetic_position(
  const Planet<Field>& planet,
  const Algebra::FixedSize::Vector3<Field>& position)
{
  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  const Field two {static_cast<Field>(2)};
  const Field axis_ratio {one - planet.flattening};
  const Field eccentricity_squared {planet.first_eccentricity_squared()};
  const Field axis_distance {
    std::sqrt(position[0] * position[0] + position[1] * position[1])};
  const Field p {axis_distance / planet.equatorial_radius};
  const Field z {position[2] / planet.equatorial_radius};
  const Field scaled_z {axis_ratio * z};

  const Field from_both {
    std::sqrt(p * p + scaled_z * scaled_z) - eccentricity_squared};
  const Field from_axial {std::abs(scaled_z)};
  Field s {from_axial > from_both ? from_axial : from_both};

  // The outward normal is proportional to (cosine, sine).
  Field cosine {zero};
  Field sine {zero};
  // Written so that a position that is not a number goes to the iteration,
  // which passes it on, and not to the degenerate disc.
  if (s <= zero)
  {
    s = zero;
    // At most 1, because s <= 0 says p <= e^2.
    cosine = eccentricity_squared > zero ? p / eccentricity_squared : zero;
    sine = std::sqrt(one - cosine * cosine) / axis_ratio;
  }
  else
  {
    for (int step {0}; step < maximum_geodetic_steps; ++step)
    {
      const Field shifted {s + eccentricity_squared};
      const Field c {p / shifted};
      const Field q {scaled_z / s};
      const Field next {
        s + (c * c + q * q - one) /
          (two * (c * c / shifted + q * q / s))};
      if (!(next > s))
      {
        break;
      }
      s = next;
    }
    cosine = p / (s + eccentricity_squared);
    sine = z / s;
  }

  return GeodeticPosition<Field> {
    std::atan2(sine, cosine),
    // The axis has no longitude; report 0 whatever the signs of the zeros.
    axis_distance == zero ? zero : std::atan2(position[1], position[0]),
    planet.equatorial_radius * (s - axis_ratio * axis_ratio) *
      std::sqrt(cosine * cosine + sine * sine)};
}

/// The point at an altitude along the outward normal of the ellipsoid.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> position_from_geodetic(
  const Planet<Field>& planet,
  const GeodeticPosition<Field>& geodetic)
{
  const Field one {static_cast<Field>(1)};
  const Field eccentricity_squared {planet.first_eccentricity_squared()};
  const Field sine {std::sin(geodetic.latitude)};
  const Field cosine {std::cos(geodetic.latitude)};
  // The radius of curvature in the prime vertical.
  const Field prime_vertical {
    planet.equatorial_radius /
      std::sqrt(one - eccentricity_squared * sine * sine)};
  const Field axis_distance {(prime_vertical + geodetic.altitude) * cosine};
  return Algebra::FixedSize::Vector3<Field> {{
    axis_distance * std::cos(geodetic.longitude),
    axis_distance * std::sin(geodetic.longitude),
    (prime_vertical * (one - eccentricity_squared) + geodetic.altitude) *
      sine}};
}

/// Rows are the unit vectors east, north and up, so the matrix takes components
/// in the frame of the position to local ones.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Matrix3<Field> east_north_up(
  const GeodeticPosition<Field>& geodetic)
{
  using Algebra::FixedSize::Vector3;
  const Field sine_latitude {std::sin(geodetic.latitude)};
  const Field cosine_latitude {std::cos(geodetic.latitude)};
  const Field sine_longitude {std::sin(geodetic.longitude)};
  const Field cosine_longitude {std::cos(geodetic.longitude)};
  return Algebra::FixedSize::Matrix3<Field> {{
    Vector3<Field> {{
      -sine_longitude,
      cosine_longitude,
      static_cast<Field>(0)}},
    Vector3<Field> {{
      -sine_latitude * cosine_longitude,
      -sine_latitude * sine_longitude,
      cosine_latitude}},
    Vector3<Field> {{
      cosine_latitude * cosine_longitude,
      cosine_latitude * sine_longitude,
      sine_latitude}}}};
}

/// Omega x r, m/s: the inertial velocity of air that is at rest relative to the
/// planet.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> surface_frame_velocity(
  const Planet<Field>& planet,
  const Algebra::FixedSize::Vector3<Field>& position)
{
  return Algebra::FixedSize::Vector3<Field> {{
    -planet.rotation_rate * position[1],
    planet.rotation_rate * position[0],
    static_cast<Field>(0)}};
}

} // namespace Atmosphere

#endif // ATMOSPHERE_PLANET_H
