//------------------------------------------------------------------------------
/// \file Flap.h
/// \brief A hinged plate at any angle to the stream. Note, section 8.
///
/// Derivation: documents/derivations/StripAerodynamics.md. Equation numbers are
/// the note's. Rust twin: cosmos_aerodynamics::flap.
//------------------------------------------------------------------------------
#ifndef AERODYNAMICS_FLAP_H
#define AERODYNAMICS_FLAP_H

#include "Aerodynamics/Blending.h"
#include "Aerodynamics/CompressibleFlow.h"
#include "Aerodynamics/Strip.h"
#include "Algebra/FixedSize/FixedSize.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <numbers>
#include <stdexcept>
#include <type_traits>

namespace Aerodynamics
{

/// Two axes whose cosine is larger than this are not perpendicular.
inline constexpr double perpendicular_tolerance {1.0e-3};

/// kappa_p of eq. (32), ((4 + pi) 1.839371 / 16)^2: the slope of the normal
/// force at a small angle is then 4 / M at high Mach number, as in linear
/// theory.
inline constexpr double plate_compressibility {0.67404};

/// Two perpendicular unit vectors of a surface at a deflection.
template <std::floating_point Field = double>
struct SurfaceAxes
{
  /// From the hinge to the free edge of a flap; along the cells of a grid fin.
  Vector3<Field> along;
  /// Hinge axis cross along: the normal of a flap; across the cells of a fin.
  Vector3<Field> normal;
};

/// The unit vector of axis and the unit vector of direction without its part
/// along axis. Host only.
/// \throws std::invalid_argument if one of them has no direction or their
///   cosine is larger than perpendicular_tolerance.
template <std::floating_point Field>
SurfaceAxes<Field> perpendicular_units(
  const Vector3<Field>& axis,
  const Vector3<Field>& direction)
{
  using namespace Algebra::FixedSize;
  const Field zero {static_cast<Field>(0)};
  const Field axis_length {norm(axis)};
  const Field direction_length {norm(direction)};
  if (!(axis_length > zero) || !std::isfinite(axis_length) ||
    !(direction_length > zero) || !std::isfinite(direction_length))
  {
    throw std::invalid_argument("surface: an axis has no direction");
  }
  const Vector3<Field> unit_axis {
    scale(axis, static_cast<Field>(1) / axis_length)};
  const Vector3<Field> unit_direction {
    scale(direction, static_cast<Field>(1) / direction_length)};
  const Field cosine {dot(unit_axis, unit_direction)};
  if (!(std::abs(cosine) <= static_cast<Field>(perpendicular_tolerance)))
  {
    throw std::invalid_argument("surface: axes not perpendicular");
  }
  const Vector3<Field> remainder {
    add_scaled(unit_direction, -cosine, unit_axis)};
  return SurfaceAxes<Field> {
    unit_axis,
    scale(remainder, static_cast<Field>(1) / norm(remainder))};
}

/// Normal-force coefficient of eq. (32), from sine = |V . n| / V and the level
/// F at 90 degrees over the stagnation-pressure coefficient.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field plate_normal_force_coefficient(
  const Field mach,
  const Field sine,
  const Field level,
  const Field heat_capacity_ratio)
{
  const Field one {static_cast<Field>(1)};
  const Field four {static_cast<Field>(4)};
  const Field pi {std::numbers::pi_v<Field>};
  const Field mach_squared {mach * mach};
  // 1 - w, the share of the subsonic shape.
  const Field subsonic {one / std::sqrt(
    one + static_cast<Field>(plate_compressibility) * mach_squared *
      mach_squared / (one + mach_squared))};
  const Field kirchhoff {(four + pi) * sine / (four + pi * sine)};
  const Field shape {
    subsonic * kirchhoff + (one - subsonic) * sine * sine};
  const Field stagnation {
    stagnation_pressure_coefficient(mach, heat_capacity_ratio)};
  return minimum(
    level * stagnation * shape,
    stagnation + vacuum_pressure_coefficient(mach, heat_capacity_ratio));
}

/// The load on a flap about its hinge position, and the part of the moment that
/// its actuator feels.
template <std::floating_point Field = double>
struct FlapLoad
{
  AerodynamicLoad<Field> load;
  /// Moment of the air about the hinge axis, right-handed, N m.
  Field hinge_moment;
};

/// A flat plate that turns about a hinge fixed in the body.
template <std::floating_point Field = double>
struct FlapSurface
{
  Field area;                       // m^2
  Field chord;                      // across the hinge, m
  Field span;                       // along the hinge, m
  Field centroid_distance;          // e, from the hinge line, m
  Vector3<Field> hinge_position;    // r_h, body components, m
  Vector3<Field> hinge_axis;        // h, unit
  Vector3<Field> chord_direction;   // d_0, unit, from the hinge outward

  /// Host only. The two directions need not have unit length.
  /// \throws std::invalid_argument for an area or a length that is not
  ///   positive, a position that is not finite, and axes that are not
  ///   perpendicular.
  static FlapSurface create(
    const Field area,
    const Field chord,
    const Field span,
    const Field centroid_distance,
    const Vector3<Field>& hinge_position,
    const Vector3<Field>& hinge_axis,
    const Vector3<Field>& chord_direction)
  {
    const Field zero {static_cast<Field>(0)};
    if (!(area > zero) || !std::isfinite(area))
    {
      throw std::invalid_argument("FlapSurface: area not positive");
    }
    if (!(chord > zero) || !std::isfinite(chord) ||
      !(span > zero) || !std::isfinite(span))
    {
      throw std::invalid_argument("FlapSurface: length not positive");
    }
    if (!std::isfinite(centroid_distance) ||
      !std::isfinite(hinge_position[0]) || !std::isfinite(hinge_position[1]) ||
      !std::isfinite(hinge_position[2]))
    {
      throw std::invalid_argument("FlapSurface: position not finite");
    }
    const SurfaceAxes<Field> axes {
      perpendicular_units(hinge_axis, chord_direction)};
    return FlapSurface {
      area,
      chord,
      span,
      centroid_distance,
      hinge_position,
      axes.along,
      axes.normal};
  }

  /// d and n of eq. (30) at a deflection in rad, right-handed about the hinge.
  COSMOS_HOST_DEVICE SurfaceAxes<Field> axes(const Field deflection) const
  {
    using namespace Algebra::FixedSize;
    const Vector3<Field> along {add_scaled(
      scale(chord_direction, std::cos(deflection)),
      std::sin(deflection),
      cross(hinge_axis, chord_direction))};
    return SurfaceAxes<Field> {along, cross(hinge_axis, along)};
  }

  /// Body components, m.
  COSMOS_HOST_DEVICE Vector3<Field> centroid(const Field deflection) const
  {
    return Algebra::FixedSize::add_scaled(
      hinge_position,
      centroid_distance,
      axes(deflection).along);
  }

  /// r_p - r_h of eq. (33), m: where the normal force acts, from the hinge
  /// position. At rest it is the centroid.
  COSMOS_HOST_DEVICE Vector3<Field> center_of_pressure(
    const Field deflection,
    const Vector3<Field>& velocity) const
  {
    using namespace Algebra::FixedSize;
    const SurfaceAxes<Field> at {axes(deflection)};
    const Vector3<Field> to_centroid {scale(at.along, centroid_distance)};
    const Field speed {norm(velocity)};
    if (speed == static_cast<Field>(0))
    {
      return to_centroid;
    }
    const Field sine {std::abs(dot(velocity, at.normal)) / speed};
    const Field shift {static_cast<Field>(0.75) /
      (static_cast<Field>(4) + std::numbers::pi_v<Field> * sine) / speed};
    return add_scaled(
      add_scaled(
        to_centroid,
        shift * chord * dot(velocity, at.along),
        at.along),
      shift * span * dot(velocity, hinge_axis),
      hinge_axis);
  }
};

static_assert(std::is_trivially_copyable_v<SurfaceAxes<double>>);
static_assert(std::is_trivially_copyable_v<FlapSurface<double>>);
static_assert(std::is_trivially_copyable_v<FlapLoad<double>>);

} // namespace Aerodynamics

#endif // AERODYNAMICS_FLAP_H
