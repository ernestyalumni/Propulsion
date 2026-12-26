//------------------------------------------------------------------------------
/// \file CrossflowDrag.h
/// \brief The force of the air on a slender body at any angle to the wind.
///
/// With V_a the part of the air-relative velocity along the axis and V_n the
/// part across it,
///
///   F = -(rho / 2) (A_n |V_n| V_n + A_a |V_a| V_a).                   (6.1)
///
/// The part across is the crossflow term of Jorgensen, NASA TR R-474, equation
/// (2.9); the potential-flow term beside it is left out.
///
/// Derivation: documents/derivations/EntryAndLandingGuidance.md, section 6.1.
/// Rust twin: cosmos_flight::guidance::descent::crossflow_drag.
//------------------------------------------------------------------------------
#ifndef FLIGHT_GUIDANCE_DESCENT_CROSSFLOW_DRAG_H
#define FLIGHT_GUIDANCE_DESCENT_CROSSFLOW_DRAG_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Flight/Guidance/Descent/Common.h"
#include "Utilities/HostDevice.h"

#include <concepts>

namespace Flight
{
namespace Guidance
{
namespace Descent
{

/// The drag areas C S of a body of revolution across and along its axis.
template <std::floating_point Field = double>
struct CrossflowDrag
{
  Field broadside_area; ///< m^2, with the wind at right angles to the axis
  Field axial_area; ///< m^2, with the wind along the axis

  /// Areas in m^2, zero or more. Host only.
  /// \throws std::invalid_argument for other numbers.
  static CrossflowDrag create(
    const Field broadside_area,
    const Field axial_area)
  {
    return CrossflowDrag {
      Details::checked_not_negative(broadside_area, "broadside_area"),
      Details::checked_not_negative(axial_area, "axial_area")};
  }

  /// N. `density` in kg/m^3, `axis` the unit vector of the body axis,
  /// `air_relative_velocity` in m/s; all vectors in the same axes.
  COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> force(
    const Field density,
    const Algebra::FixedSize::Vector3<Field>& axis,
    const Algebra::FixedSize::Vector3<Field>& air_relative_velocity) const
  {
    using namespace Algebra::FixedSize;

    const Vector3<Field> along {
      scale(axis, dot(air_relative_velocity, axis))};
    const Vector3<Field> across {
      add_scaled(air_relative_velocity, -static_cast<Field>(1), along)};
    const Field factor {-density / static_cast<Field>(2)};
    return add_scaled(
      scale(across, factor * broadside_area * norm(across)),
      factor * axial_area * norm(along),
      along);
  }
};

} // namespace Descent
} // namespace Guidance
} // namespace Flight

#endif // FLIGHT_GUIDANCE_DESCENT_CROSSFLOW_DRAG_H
