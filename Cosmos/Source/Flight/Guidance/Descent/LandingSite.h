//------------------------------------------------------------------------------
/// \file LandingSite.h
/// \brief Where the vehicle is, seen from a landing site that turns with its
///   planet.
///
/// Derivation: documents/derivations/EntryAndLandingGuidance.md, section 2.
/// Rust twin: cosmos_flight::guidance::descent::landing_site.
//------------------------------------------------------------------------------
#ifndef FLIGHT_GUIDANCE_DESCENT_LANDING_SITE_H
#define FLIGHT_GUIDANCE_DESCENT_LANDING_SITE_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Atmosphere/Planet.h"
#include "Flight/Guidance/Descent/Common.h"
#include "Flight/Guidance/NavigationState.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>

namespace Flight
{
namespace Guidance
{
namespace Descent
{

/// A place on the ground, in planet-fixed components. The planet-fixed frame
/// coincides with the inertial frame at time zero.
template <std::floating_point Field = double>
struct LandingSite
{
  /// m, from the centre of the planet
  Algebra::FixedSize::Vector3<Field> position;
  /// The outward unit normal of the ellipsoid.
  Algebra::FixedSize::Vector3<Field> up;

  /// From geodetic latitude and longitude in rad and altitude in m, on the
  /// ellipsoid of `planet`.
  COSMOS_HOST_DEVICE static LandingSite create(
    const Atmosphere::Planet<Field>& planet,
    const Atmosphere::GeodeticPosition<Field>& geodetic)
  {
    return LandingSite {
      Atmosphere::position_from_geodetic(planet, geodetic),
      Atmosphere::east_north_up(geodetic)[2]};
  }
};

/// A landing site at one instant, inertial components.
template <std::floating_point Field = double>
struct SiteMotion
{
  Algebra::FixedSize::Vector3<Field> position; ///< m
  Algebra::FixedSize::Vector3<Field> velocity; ///< m/s
  /// m/s^2, toward the spin axis
  Algebra::FixedSize::Vector3<Field> acceleration;
  Algebra::FixedSize::Vector3<Field> up; ///< unit vector
};

/// A vector turned about the spin axis by an angle in rad.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> turned_about_spin_axis(
  const Algebra::FixedSize::Vector3<Field>& vector,
  const Field angle)
{
  const Field sine {std::sin(angle)};
  const Field cosine {std::cos(angle)};
  return Algebra::FixedSize::Vector3<Field> {{
    cosine * vector[0] - sine * vector[1],
    sine * vector[0] + cosine * vector[1],
    vector[2]}};
}

/// The site `time` seconds after the start of the mission.
template <std::floating_point Field>
COSMOS_HOST_DEVICE SiteMotion<Field> site_motion(
  const Atmosphere::Planet<Field>& planet,
  const LandingSite<Field>& site,
  const Field time)
{
  using namespace Algebra::FixedSize;

  const Field angle {planet.rotation_rate * time};
  const Vector3<Field> position {turned_about_spin_axis(site.position, angle)};
  const Vector3<Field> velocity {
    Atmosphere::surface_frame_velocity(planet, position)};
  return SiteMotion<Field> {
    position,
    velocity,
    // Omega x (Omega x r), the same operation applied twice.
    Atmosphere::surface_frame_velocity(planet, velocity),
    turned_about_spin_axis(site.up, angle)};
}

/// The vehicle seen from the site, in axes that move with it and do not rotate:
/// section 2.1 of the note.
template <std::floating_point Field = double>
struct RelativeState
{
  /// m, from the site to the vehicle, inertial components
  Algebra::FixedSize::Vector3<Field> position;
  /// m/s, over the ground under the vehicle, inertial components: equation
  /// (2.3). Its vertical part is the rate of the height.
  Algebra::FixedSize::Vector3<Field> velocity;
  /// The vertical of the site, a unit vector.
  Algebra::FixedSize::Vector3<Field> up;
  /// m/s^2, what an unpowered vehicle does without air: gravitation less the
  /// acceleration of the site, equation (2.2)
  Algebra::FixedSize::Vector3<Field> gravity;
  Field height; ///< m above the site, equation (2.4)
};

/// m above the sphere that touches the horizontal plane of a site: equation
/// (2.4). `position` is relative to the site in m, `up` its unit normal and
/// `radius` its distance from the centre of the planet in m.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field height_above_site(
  const Algebra::FixedSize::Vector3<Field>& position,
  const Algebra::FixedSize::Vector3<Field>& up,
  const Field radius)
{
  using namespace Algebra::FixedSize;

  const Field two {static_cast<Field>(2)};
  const Field vertical {dot(position, up)};
  const Field square {norm_squared(position)};
  const Field sideways_square {Details::larger(
    square - vertical * vertical, static_cast<Field>(0))};
  const Field above {radius + vertical};
  return (two * radius * vertical + square) /
    (std::sqrt(above * above + sideways_square) + radius);
}

/// The vehicle relative to a site at the time of the navigation state.
template <std::floating_point Field>
COSMOS_HOST_DEVICE RelativeState<Field> relative_state(
  const Atmosphere::Planet<Field>& planet,
  const LandingSite<Field>& site,
  const NavigationState<Field>& navigation)
{
  using namespace Algebra::FixedSize;

  const SiteMotion<Field> motion {site_motion(planet, site, navigation.time)};
  const Vector3<Field> position {
    subtract(navigation.position, motion.position)};
  return RelativeState<Field> {
    position,
    subtract(
      navigation.velocity,
      Atmosphere::surface_frame_velocity(planet, navigation.position)),
    motion.up,
    subtract(
      Atmosphere::gravitational_acceleration(
        planet, add(motion.position, position)),
      motion.acceleration),
    height_above_site(position, motion.up, norm(motion.position))};
}

} // namespace Descent
} // namespace Guidance
} // namespace Flight

#endif // FLIGHT_GUIDANCE_DESCENT_LANDING_SITE_H
