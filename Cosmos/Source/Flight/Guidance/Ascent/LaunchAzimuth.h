//------------------------------------------------------------------------------
/// \file LaunchAzimuth.h
/// \brief From an inclination to the direction of the launch.
///
/// Derivation: documents/derivations/AscentGuidance.md, section 3. An orbit
/// plane contains the centre of the planet, so
///
///   cos(inclination) = sin(azimuth) cos(geocentric latitude),
///
/// which has two solutions, one, or none. The velocity to add is the one in
/// orbit less the one the ground already gives.
///
/// Rust twin: cosmos_flight::guidance::ascent, launch_azimuth.rs.
//------------------------------------------------------------------------------
#ifndef FLIGHT_GUIDANCE_ASCENT_LAUNCH_AZIMUTH_H
#define FLIGHT_GUIDANCE_ASCENT_LAUNCH_AZIMUTH_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Atmosphere/Planet.h"
#include "Flight/Guidance/Ascent/Common.h"
#include "Utilities/HostDevice.h"
#include "Utilities/MachineEpsilon.h"

#include <cmath>
#include <concepts>
#include <numbers>
#include <type_traits>

namespace Flight
{
namespace Guidance
{
namespace Ascent
{

/// How far the sine of an azimuth may be from one, in machine epsilons, to
/// count as due east or due west. Chosen, not physics: two azimuths that close
/// to 90 degrees differ by less than 2e-7 rad in double precision.
inline constexpr double AZIMUTH_TOLERANCE_IN_EPSILONS {16.0};

/// One way to launch into an orbit of a given inclination.
template <std::floating_point Field = double>
struct LaunchAzimuth
{
  /// rad, clockwise from north, 0 to 2 pi: the direction of the inertial
  /// velocity in orbit, Eq. (3.2). Humble Eq. (2.41b), with the geocentric
  /// latitude.
  Field inertial_azimuth;
  /// rad, clockwise from north, 0 to 2 pi: the direction of the velocity to add
  /// to that of the ground, Eq. (3.4). The azimuth of the pitch-over.
  Field relative_azimuth;
  Field relative_speed; ///< m/s, the size of the velocity to add, Eq. (3.5)
  /// The normal of the orbit, a unit vector along its angular momentum, in the
  /// components of the position, Eq. (3.1).
  Algebra::FixedSize::Vector3<Field> orbit_normal;
};

/// All ways to launch into the orbit.
template <std::floating_point Field = double>
struct LaunchAzimuths
{
  /// How many entries of `solutions` hold: none when the inclination is below
  /// the geocentric latitude (or above 180 degrees minus it) and on the axis of
  /// the planet, one when they are equal, else two.
  int count;
  /// The northward launch first, then the southward one. Zeros where there is
  /// no solution.
  LaunchAzimuth<Field> solutions[2];
};

namespace Details
{

/// rad, 0 to 2 pi, clockwise from north.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field compass_angle(const Field east, const Field north)
{
  const Field angle {std::atan2(east, north)};
  return angle < static_cast<Field>(0) ?
    angle + static_cast<Field>(2) * std::numbers::pi_v<Field> : angle;
}

} // namespace Details

/// The azimuths that lead from a site into an orbit of the inclination in rad,
/// 0 to pi, whose plane contains the site at the instant of launch.
///
/// `position` is the site, or any position to depart from, in m from the centre
/// of the planet, inertial components. `orbital_speed` is the inertial speed in
/// orbit in m/s; it enters the direction relative to the ground only.
template <std::floating_point Field>
COSMOS_HOST_DEVICE LaunchAzimuths<Field> launch_azimuths(
  const Atmosphere::Planet<Field>& planet,
  const Algebra::FixedSize::Vector3<Field>& position,
  const Field orbital_speed,
  const Field inclination)
{
  using namespace Algebra::FixedSize;

  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  const LaunchAzimuth<Field> none {zero, zero, zero, zero_vector<Field>()};
  LaunchAzimuths<Field> azimuths {0, {none, none}};

  const Vector3<Field> up {scale(position, one / norm(position))};
  const Field cosine_latitude {std::sqrt(up[0] * up[0] + up[1] * up[1])};
  if (!(cosine_latitude > zero))
  {
    return azimuths;
  }
  const Vector3<Field> east {{
    -up[1] / cosine_latitude, up[0] / cosine_latitude, zero}};
  const Vector3<Field> north {cross(up, east)};

  const Field unbounded_sine {std::cos(inclination) / cosine_latitude};
  const Field excess {std::abs(unbounded_sine) - one};
  const Field tolerance {
    static_cast<Field>(AZIMUTH_TOLERANCE_IN_EPSILONS) *
      Utilities::MACHINE_EPSILON<Field>};
  if (excess > tolerance)
  {
    return azimuths;
  }
  const Field sine {
    Details::smaller(Details::larger(unbounded_sine, -one), one)};
  const Field northward {
    excess >= -tolerance ? zero : std::sqrt((one - sine) * (one + sine))};

  const Vector3<Field> ground {
    Atmosphere::surface_frame_velocity(planet, position)};
  azimuths.count = northward > zero ? 2 : 1;
  for (int k {0}; k < azimuths.count; ++k)
  {
    const Field cosine {k == 0 ? northward : -northward};
    const Vector3<Field> direction {
      add_scaled(scale(north, cosine), sine, east)};
    const Vector3<Field> relative {
      subtract(scale(direction, orbital_speed), ground)};
    azimuths.solutions[k] = LaunchAzimuth<Field> {
      Details::compass_angle(sine, cosine),
      Details::compass_angle(dot(relative, east), dot(relative, north)),
      norm(relative),
      add_scaled(scale(north, sine), -cosine, east)};
  }
  return azimuths;
}

static_assert(std::is_trivially_copyable_v<LaunchAzimuth<double>>);
static_assert(std::is_trivially_copyable_v<LaunchAzimuths<double>>);

} // namespace Ascent
} // namespace Guidance
} // namespace Flight

#endif // FLIGHT_GUIDANCE_ASCENT_LAUNCH_AZIMUTH_H
