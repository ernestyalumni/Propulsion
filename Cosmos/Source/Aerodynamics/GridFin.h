//------------------------------------------------------------------------------
/// \file GridFin.h
/// \brief A lattice of thin walls that turns the air passing through it. Note,
///   section 9.
///
/// Derivation: documents/derivations/StripAerodynamics.md. Equation numbers are
/// the note's. Rust twin: cosmos_aerodynamics::grid_fin.
//------------------------------------------------------------------------------
#ifndef AERODYNAMICS_GRID_FIN_H
#define AERODYNAMICS_GRID_FIN_H

#include "Aerodynamics/Flap.h"
#include "Aerodynamics/Strip.h"
#include "Algebra/FixedSize/FixedSize.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <stdexcept>
#include <type_traits>

namespace Aerodynamics
{

/// A grid fin that turns about its span axis. At zero deflection its cells lie
/// along the axis of the body.
template <std::floating_point Field = double>
struct GridFin
{
  Field frontal_area;         // height times width, m^2
  Vector3<Field> position;    // body components, m
  Vector3<Field> span_axis;   // e_s, unit, normal to the axis of the body

  /// Host only. The span axis need not have unit length.
  /// \throws std::invalid_argument for an area that is not positive, a position
  ///   that is not finite, and a span axis that is not perpendicular to x.
  static GridFin create(
    const Field frontal_area,
    const Vector3<Field>& position,
    const Vector3<Field>& span_axis)
  {
    const Field zero {static_cast<Field>(0)};
    if (!(frontal_area > zero) || !std::isfinite(frontal_area))
    {
      throw std::invalid_argument("GridFin: area not positive");
    }
    if (!std::isfinite(position[0]) || !std::isfinite(position[1]) ||
      !std::isfinite(position[2]))
    {
      throw std::invalid_argument("GridFin: position not finite");
    }
    const Vector3<Field> forward {{static_cast<Field>(1), zero, zero}};
    return GridFin {
      frontal_area,
      position,
      perpendicular_units(forward, span_axis).normal};
  }

  /// g and k of eq. (36) at a deflection in rad, right-handed about the span
  /// axis.
  COSMOS_HOST_DEVICE SurfaceAxes<Field> axes(const Field deflection) const
  {
    using namespace Algebra::FixedSize;
    const Field zero {static_cast<Field>(0)};
    const Vector3<Field> forward {{static_cast<Field>(1), zero, zero}};
    const Vector3<Field> cells {add_scaled(
      scale(forward, std::cos(deflection)),
      std::sin(deflection),
      cross(span_axis, forward))};
    return SurfaceAxes<Field> {cells, cross(span_axis, cells)};
  }

  /// Eq. (37), N, at the position of the fin.
  COSMOS_HOST_DEVICE Vector3<Field> force(
    const Field deflection,
    const Vector3<Field>& velocity,
    const Field density,
    const Field normal_slope,
    const Field axial_coefficient) const
  {
    using namespace Algebra::FixedSize;
    const SurfaceAxes<Field> at {axes(deflection)};
    const Field through {dot(velocity, at.along)};
    const Field across {dot(velocity, at.normal)};
    const Field factor {static_cast<Field>(-0.5) * density * frontal_area *
      std::abs(through)};
    return add_scaled(
      scale(at.normal, factor * normal_slope * across),
      factor * axial_coefficient * through,
      at.along);
  }
};

static_assert(std::is_trivially_copyable_v<GridFin<double>>);

} // namespace Aerodynamics

#endif // AERODYNAMICS_GRID_FIN_H
