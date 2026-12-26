//------------------------------------------------------------------------------
/// \file Newtonian.h
/// \brief Hypersonic continuum: modified Newtonian pressure on a strip, in
///   closed form. Note, section 3.
///
/// Derivation: documents/derivations/StripAerodynamics.md. Equation numbers are
/// the note's. Rust twin: cosmos_aerodynamics::newtonian.
//------------------------------------------------------------------------------
#ifndef AERODYNAMICS_NEWTONIAN_H
#define AERODYNAMICS_NEWTONIAN_H

#include "Aerodynamics/Strip.h"
#include "Algebra/FixedSize/FixedSize.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <numbers>
#include <type_traits>

namespace Aerodynamics
{

/// Integrals of (c + b cos theta)^2 over the lit part of the circle, for the
/// normal velocity (c + b cos theta) / tau of eq. (6).
template <std::floating_point Field = double>
struct CircumferenceIntegrals
{
  /// I_0, m^2/s^2.
  Field plain;
  /// I_1 / b, m/s: the integral with the weight cos theta over the crossflow
  /// speed, so that no direction is needed at rest.
  Field cosine_per_crossflow;
};

/// Eqs. (7) to (9), for c = -u r' of either sign and b >= 0.
template <std::floating_point Field>
COSMOS_HOST_DEVICE CircumferenceIntegrals<Field> circumference_integrals(
  const Field c,
  const Field b)
{
  const Field zero {static_cast<Field>(0)};
  const Field two {static_cast<Field>(2)};
  const Field pi {std::numbers::pi_v<Field>};
  if (c >= b)
  {
    return CircumferenceIntegrals<Field> {
      pi * (two * c * c + b * b),
      two * pi * c};
  }
  if (c <= -b)
  {
    return CircumferenceIntegrals<Field> {zero, zero};
  }
  const Field shadow_angle {std::acos(-c / b)};
  // b sin(theta_0), without the cancellation of 1 - (c / b)^2.
  const Field edge {std::sqrt((b - c) * (b + c))};
  const Field sine {edge / b};
  return CircumferenceIntegrals<Field> {
    (two * c * c + b * b) * shadow_angle + static_cast<Field>(3) * c * edge,
    two * c * shadow_angle +
      two / static_cast<Field>(3) * sine * (two * b + c * (c / b))};
}

/// Eq. (10), N: the force on the strip at stagnation_coefficient C_s.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Vector3<Field> newtonian_strip_force(
  const AerodynamicStrip<Field>& strip,
  const Vector3<Field>& velocity,
  const Field density,
  const Field stagnation_coefficient)
{
  const Field crossflow {
    std::sqrt(velocity[1] * velocity[1] + velocity[2] * velocity[2])};
  const CircumferenceIntegrals<Field> integrals {
    circumference_integrals(-velocity[0] * strip.radius_slope, crossflow)};
  const Field scale {
    static_cast<Field>(0.5) * density * stagnation_coefficient * strip.radius *
      strip.length / strip.slant_squared()};
  const Field lateral {-scale * integrals.cosine_per_crossflow};
  return Vector3<Field> {{
    scale * strip.radius_slope * integrals.plain,
    lateral * velocity[1],
    lateral * velocity[2]}};
}

static_assert(std::is_trivially_copyable_v<CircumferenceIntegrals<double>>);

} // namespace Aerodynamics

#endif // AERODYNAMICS_NEWTONIAN_H
