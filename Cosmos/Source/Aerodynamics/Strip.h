//------------------------------------------------------------------------------
/// \file Strip.h
/// \brief Pieces of a body of revolution, the flow at each, and the load on it.
///   Note, section 2.
///
/// Body axes: x forward to the nose, z to the windward side. A station is a
/// value of x, so a nose cone has a negative slope dr/dx. "Velocity" is that of
/// the vehicle relative to the air.
///
/// Derivation: documents/derivations/StripAerodynamics.md. Equation numbers are
/// the note's. Rust twin: cosmos_aerodynamics::strip.
//------------------------------------------------------------------------------
#ifndef AERODYNAMICS_STRIP_H
#define AERODYNAMICS_STRIP_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Utilities/HostDevice.h"
#include "Utilities/MachineEpsilon.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace Aerodynamics
{

using Algebra::FixedSize::Vector3;

/// Roundings of the mean radius by which the radius at a pointed end may come
/// out below zero.
inline constexpr double pointed_end_roundings {8.0};

/// A force and its moment about a point that the function returning it names.
template <std::floating_point Field = double>
struct AerodynamicLoad
{
  Vector3<Field> force;   // N, body components
  Vector3<Field> moment;  // N m, body components

  COSMOS_HOST_DEVICE static AerodynamicLoad zero()
  {
    return AerodynamicLoad {
      Algebra::FixedSize::zero_vector<Field>(),
      Algebra::FixedSize::zero_vector<Field>()};
  }

  /// Of two loads about the same point.
  COSMOS_HOST_DEVICE AerodynamicLoad add(const AerodynamicLoad& other) const
  {
    return AerodynamicLoad {
      Algebra::FixedSize::add(force, other.force),
      Algebra::FixedSize::add(moment, other.moment)};
  }

  /// The same load about the point from which its own point is displaced by
  /// displacement, m.
  COSMOS_HOST_DEVICE AerodynamicLoad about(
    const Vector3<Field>& displacement) const
  {
    return AerodynamicLoad {
      force,
      Algebra::FixedSize::add(
        moment,
        Algebra::FixedSize::cross(displacement, force))};
  }

  /// A load about the axis at station, taken about the origin of the body axes.
  COSMOS_HOST_DEVICE AerodynamicLoad about_origin(const Field station) const
  {
    const Field zero {static_cast<Field>(0)};
    return about(Vector3<Field> {{station, zero, zero}});
  }
};

/// The velocity of a piece of the axis relative to the air, and its change
/// along the axis.
template <std::floating_point Field = double>
struct LocalFlow
{
  Vector3<Field> velocity;           // m/s, in the middle of the strip
  Vector3<Field> velocity_gradient;  // d/dx, 1/s

  /// No rotation and no bending rate.
  COSMOS_HOST_DEVICE static LocalFlow uniform(const Vector3<Field>& velocity)
  {
    return LocalFlow {velocity, Algebra::FixedSize::zero_vector<Field>()};
  }
};

/// Eq. (1): V_O + omega x (x e_x) at a station of a rigid vehicle.
template <std::floating_point Field>
COSMOS_HOST_DEVICE LocalFlow<Field> rigid_body_flow(
  const Vector3<Field>& velocity_of_origin,
  const Vector3<Field>& angular_velocity,
  const Field station)
{
  const Vector3<Field> gradient {{
    static_cast<Field>(0),
    angular_velocity[2],
    -angular_velocity[1]}};
  return LocalFlow<Field> {
    Algebra::FixedSize::add_scaled(velocity_of_origin, station, gradient),
    gradient};
}

/// A conical frustum of a body of revolution.
template <std::floating_point Field = double>
struct AerodynamicStrip
{
  Field station;       // x of the middle, m
  Field length;        // along the axis, m
  Field radius;        // at the middle, m
  Field radius_slope;  // dr/dx, negative on a nose

  /// Host only.
  /// \throws std::invalid_argument unless the length and the radius are
  ///   positive and no end has a negative radius.
  static AerodynamicStrip create(
    const Field station,
    const Field length,
    const Field radius,
    const Field radius_slope)
  {
    const Field zero {static_cast<Field>(0)};
    if (!std::isfinite(station))
    {
      throw std::invalid_argument("AerodynamicStrip: station not finite");
    }
    if (!(length > zero) || !std::isfinite(length))
    {
      throw std::invalid_argument("AerodynamicStrip: length not positive");
    }
    const Field slack {static_cast<Field>(pointed_end_roundings) *
      Utilities::MACHINE_EPSILON<Field> * radius};
    if (!(radius > zero) || !std::isfinite(radius) ||
      !(std::abs(radius_slope) * length / static_cast<Field>(2) <=
        radius + slack))
    {
      throw std::invalid_argument("AerodynamicStrip: radius out of range");
    }
    return AerodynamicStrip {station, length, radius, radius_slope};
  }

  /// Host only. Between two stations, the aft one first. One radius may be
  /// zero.
  /// \throws std::invalid_argument for stations out of order, a negative
  ///   radius, or two that are zero.
  static AerodynamicStrip between(
    const Field aft_station,
    const Field aft_radius,
    const Field forward_station,
    const Field forward_radius)
  {
    const Field zero {static_cast<Field>(0)};
    const Field half {static_cast<Field>(0.5)};
    if (!std::isfinite(aft_station) || !std::isfinite(forward_station))
    {
      throw std::invalid_argument("AerodynamicStrip: station not finite");
    }
    if (!(aft_radius >= zero) || !(forward_radius >= zero))
    {
      throw std::invalid_argument("AerodynamicStrip: radius out of range");
    }
    const Field length {forward_station - aft_station};
    if (!(length > zero))
    {
      throw std::invalid_argument("AerodynamicStrip: length not positive");
    }
    return create(
      half * (aft_station + forward_station),
      length,
      half * (aft_radius + forward_radius),
      (forward_radius - aft_radius) / length);
  }

  /// tau^2 = 1 + r'^2: the square of the wall area per unit of r dphi dx.
  COSMOS_HOST_DEVICE Field slant_squared() const
  {
    return static_cast<Field>(1) + radius_slope * radius_slope;
  }

  /// Mean of r^2 along the strip, r_m^2 + r'^2 L^2 / 12, m^2.
  COSMOS_HOST_DEVICE Field mean_radius_squared() const
  {
    const Field change {radius_slope * length};
    return radius * radius + change * change / static_cast<Field>(12);
  }

  /// delta of eq. (3), m: how far in front of the middle the lateral force of a
  /// pressure that does not vary along the strip acts.
  COSMOS_HOST_DEVICE Field pressure_arm() const
  {
    return radius_slope * (radius + slant_squared() * length * length /
      (static_cast<Field>(12) * radius));
  }

  /// The load of a pressure on the wall about the axis at station, from its
  /// force. The axial part has no moment, eq. (3).
  COSMOS_HOST_DEVICE AerodynamicLoad<Field> pressure_load(
    const Vector3<Field>& force) const
  {
    const Field arm {pressure_arm()};
    return AerodynamicLoad<Field> {
      force,
      Vector3<Field> {{
        static_cast<Field>(0),
        -arm * force[2],
        arm * force[1]}}};
  }
};

/// Host only. The strips between the knots of a profile r(x), engines to nose.
/// \throws std::invalid_argument for fewer than two stations, for stations that
///   do not increase, and for radii AerodynamicStrip::between() refuses.
template <std::floating_point Field>
std::vector<AerodynamicStrip<Field>> strips_along_profile(
  const std::span<const Field> stations,
  const std::span<const Field> radii)
{
  if (stations.size() < 2 || stations.size() != radii.size())
  {
    throw std::invalid_argument("strips_along_profile: profile out of order");
  }
  std::vector<AerodynamicStrip<Field>> strips {};
  strips.reserve(stations.size() - 1);
  for (std::size_t i {1}; i < stations.size(); ++i)
  {
    if (!(stations[i] > stations[i - 1]))
    {
      throw std::invalid_argument("strips_along_profile: profile out of order");
    }
    strips.push_back(AerodynamicStrip<Field>::between(
      stations[i - 1],
      radii[i - 1],
      stations[i],
      radii[i]));
  }
  return strips;
}

/// The way an end of the body looks: Forward along +x, Aft along -x.
enum class Facing
{
  Forward,
  Aft
};

/// A flat end of the body.
template <std::floating_point Field = double>
struct EndFace
{
  Field station;  // m
  Field radius;   // m
  Facing facing;

  /// Host only.
  /// \throws std::invalid_argument unless the station is finite and the radius
  ///   positive and finite.
  static EndFace create(
    const Field station,
    const Field radius,
    const Facing facing)
  {
    if (!std::isfinite(station))
    {
      throw std::invalid_argument("EndFace: station not finite");
    }
    if (!(radius > static_cast<Field>(0)) || !std::isfinite(radius))
    {
      throw std::invalid_argument("EndFace: radius out of range");
    }
    return EndFace {station, radius, facing};
  }

  /// m^2.
  COSMOS_HOST_DEVICE Field area() const
  {
    return std::numbers::pi_v<Field> * radius * radius;
  }

  /// The x component of the outward normal, +1 or -1.
  COSMOS_HOST_DEVICE Field outward() const
  {
    return facing == Facing::Forward ?
      static_cast<Field>(1) : static_cast<Field>(-1);
  }
};

static_assert(std::is_trivially_copyable_v<AerodynamicLoad<double>>);
static_assert(std::is_trivially_copyable_v<LocalFlow<double>>);
static_assert(std::is_trivially_copyable_v<AerodynamicStrip<double>>);
static_assert(std::is_trivially_copyable_v<EndFace<double>>);

} // namespace Aerodynamics

#endif // AERODYNAMICS_STRIP_H
