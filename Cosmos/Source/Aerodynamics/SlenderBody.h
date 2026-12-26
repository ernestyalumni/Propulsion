//------------------------------------------------------------------------------
/// \file SlenderBody.h
/// \brief Subsonic to supersonic lateral force: the apparent mass of the
///   crossflow and its separation. Note, section 4.
///
/// Derivation: documents/derivations/StripAerodynamics.md. Equation numbers are
/// the note's. Rust twin: cosmos_aerodynamics::slender_body.
//------------------------------------------------------------------------------
#ifndef AERODYNAMICS_SLENDER_BODY_H
#define AERODYNAMICS_SLENDER_BODY_H

#include "Aerodynamics/Strip.h"
#include "Algebra/FixedSize/FixedSize.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <numbers>

namespace Aerodynamics
{

/// kappa = cos(alpha / 2) of eq. (13), from |u| and V in m/s. One at rest.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field ward_factor(const Field axial_speed, const Field speed)
{
  const Field one {static_cast<Field>(1)};
  if (!(speed > static_cast<Field>(0)))
  {
    return one;
  }
  return std::sqrt(
    static_cast<Field>(0.5) * (one + std::abs(axial_speed) / speed));
}

/// Eq. (12), N: rho u kappa [S_2 W_2 - S_1 W_1] between the ends of the strip.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Vector3<Field> potential_strip_force(
  const AerodynamicStrip<Field>& strip,
  const LocalFlow<Field>& flow,
  const Field density,
  const Field ward_factor)
{
  const Field pi {std::numbers::pi_v<Field>};
  const Field two {static_cast<Field>(2)};
  // S_2 - S_1 and L (S_1 + S_2) / 2.
  const Field area_change {
    two * pi * strip.radius * strip.radius_slope * strip.length};
  const Field half_change {strip.radius_slope * strip.length / two};
  const Field mean_area_length {
    pi * (strip.radius * strip.radius + half_change * half_change) *
      strip.length};
  const Field flux {density * flow.velocity[0] * ward_factor};
  return Vector3<Field> {{
    static_cast<Field>(0),
    flux * (area_change * flow.velocity[1] +
      mean_area_length * flow.velocity_gradient[1]),
    flux * (area_change * flow.velocity[2] +
      mean_area_length * flow.velocity_gradient[2])}};
}

/// Eq. (14), N: the crossflow momentum that a blunt end of the given area in
/// m^2 gives to the air it meets first.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Vector3<Field> leading_end_force(
  const Field area,
  const Vector3<Field>& velocity,
  const Field density,
  const Field ward_factor)
{
  const Field flux {-density * std::abs(velocity[0]) * ward_factor * area};
  return Vector3<Field> {{
    static_cast<Field>(0),
    flux * velocity[1],
    flux * velocity[2]}};
}

/// Eq. (15), N: a section as a piece of a long cylinder in the stream W, with
/// section_drag_coefficient = eta C_dn on the diameter.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Vector3<Field> crossflow_strip_force(
  const AerodynamicStrip<Field>& strip,
  const Vector3<Field>& velocity,
  const Field density,
  const Field section_drag_coefficient)
{
  const Field crossflow {
    std::sqrt(velocity[1] * velocity[1] + velocity[2] * velocity[2])};
  const Field factor {-section_drag_coefficient * strip.radius * strip.length *
    density * crossflow};
  return Vector3<Field> {{
    static_cast<Field>(0),
    factor * velocity[1],
    factor * velocity[2]}};
}

} // namespace Aerodynamics

#endif // AERODYNAMICS_SLENDER_BODY_H
