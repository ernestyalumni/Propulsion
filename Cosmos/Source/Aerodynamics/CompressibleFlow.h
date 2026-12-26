//------------------------------------------------------------------------------
/// \file CompressibleFlow.h
/// \brief Pressure at a stagnation point and in a vacuum. Note, section 3.
///
/// Derivation: documents/derivations/StripAerodynamics.md. Equation numbers are
/// the note's. Rust twin: cosmos_aerodynamics::compressible_flow.
//------------------------------------------------------------------------------
#ifndef AERODYNAMICS_COMPRESSIBLE_FLOW_H
#define AERODYNAMICS_COMPRESSIBLE_FLOW_H

#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>

namespace Aerodynamics
{

/// Below this Mach number C_s is summed as a series: the closed form would
/// subtract two nearly equal pressures.
inline constexpr double series_mach {0.1};

/// Pressure coefficient C_s = (p_s - p) / q where the flow comes to rest,
/// eq. (5), for a perfect gas of the given c_p / c_v.
///
/// Isentropic below Mach 1. Above it the flow crosses a normal shock first:
/// Rayleigh's pitot formula, NACA TR 1135, eq. (100).
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field stagnation_pressure_coefficient(
  const Field mach,
  const Field heat_capacity_ratio)
{
  const Field one {static_cast<Field>(1)};
  const Field two {static_cast<Field>(2)};
  const Field gamma {heat_capacity_ratio};
  const Field mach_squared {mach * mach};
  if (mach < static_cast<Field>(series_mach))
  {
    const Field quadratic {(two - gamma) / static_cast<Field>(24)};
    const Field cubic {
      (two - gamma) * (static_cast<Field>(3) - two * gamma) /
        static_cast<Field>(192)};
    return one + mach_squared * (static_cast<Field>(0.25) +
      mach_squared * (quadratic + mach_squared * cubic));
  }
  Field pressure_ratio {};
  if (mach < one)
  {
    pressure_ratio = std::pow(
      one + (gamma - one) / two * mach_squared,
      gamma / (gamma - one));
  }
  else
  {
    // The base of the power stays between (gamma + 1) / 2 and
    // (gamma + 1)^2 / (4 gamma), so nothing overflows in single precision.
    const Field strength {(gamma + one) / two * mach_squared};
    const Field base {strength * (gamma + one) /
      (two * gamma * mach_squared - gamma + one)};
    pressure_ratio = strength * std::pow(base, one / (gamma - one));
  }
  return (pressure_ratio - one) * two / (gamma * mach_squared);
}

/// 2 / (gamma M^2), how far below ambient a perfect vacuum is, in units of the
/// dynamic pressure. Infinite at rest.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field vacuum_pressure_coefficient(
  const Field mach,
  const Field heat_capacity_ratio)
{
  return static_cast<Field>(2) / (heat_capacity_ratio * mach * mach);
}

} // namespace Aerodynamics

#endif // AERODYNAMICS_COMPRESSIBLE_FLOW_H
