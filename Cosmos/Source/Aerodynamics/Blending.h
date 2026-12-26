//------------------------------------------------------------------------------
/// \file Blending.h
/// \brief The smooth change from one law to another. Note, section 1.
///
/// Every blend of the module is named here, with the reason for its limits.
///
/// Derivation: documents/derivations/StripAerodynamics.md. Equation numbers are
/// the note's. Rust twin: cosmos_aerodynamics::blending.
//------------------------------------------------------------------------------
#ifndef AERODYNAMICS_BLENDING_H
#define AERODYNAMICS_BLENDING_H

#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>

namespace Aerodynamics
{

/// Mach numbers between which slender-body flow gives way to Newtonian flow,
/// eq. (23).
///
/// ESTIMATE: chosen where the drag of a cylinder broadside agrees between the
/// two, 1.17 against 1.32 at Mach 3 and 1.21 against 1.27 at Mach 5.
inline constexpr double newtonian_blend_start_mach {3.0};
inline constexpr double newtonian_blend_end_mach {5.0};

/// Axial Mach numbers between which the pressure drag of a slope appears,
/// eq. (18).
///
/// ESTIMATE after the drag rise of cones in NACA RM L54A27, Fig. 6 (p. 13).
inline constexpr double wave_drag_start_mach {0.8};
inline constexpr double wave_drag_end_mach {1.2};

/// Crossflow Reynolds numbers between which a cylinder loses its laminar
/// separation, eq. (16): the last at which the body of NASA TM X-3128 still has
/// the subcritical drag, and the first at which Fig. 3 of NASA TR R-474 has
/// supercritical values for every Mach number.
///
/// ESTIMATE for the path between them.
inline constexpr double subcritical_reynolds_number {5.5e5};
inline constexpr double supercritical_reynolds_number {1.0e7};

/// Knudsen numbers on the diameter between which the bridge to free-molecular
/// flow is switched on, eq. (29). Below the first the flow is a continuum and
/// the quadrature over molecules is not evaluated.
inline constexpr double continuum_knudsen_number {1.0e-5};
inline constexpr double bridged_knudsen_number {1.0e-4};

/// The larger of two numbers, and a if b is not a number. std::max is a host
/// function; std::fmax leaves open which zero it returns.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field maximum(const Field a, const Field b)
{
  return b > a ? b : a;
}

/// The smaller of two numbers, and a if b is not a number.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field minimum(const Field a, const Field b)
{
  return b < a ? b : a;
}

/// Zero up to lower, one from upper, and the cubic s^2 (3 - 2 s) between them,
/// with a continuous slope of at most 1.5 / (upper - lower). Needs
/// lower < upper.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field smooth_step(
  const Field x,
  const Field lower,
  const Field upper)
{
  const Field s {minimum(
    maximum((x - lower) / (upper - lower), static_cast<Field>(0)),
    static_cast<Field>(1))};
  return s * s * (static_cast<Field>(3) - static_cast<Field>(2) * s);
}

/// smooth_step in the logarithm of a positive quantity and its limits. Zero
/// belongs to the lower side and infinity to the upper.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field logarithmic_smooth_step(
  const Field x,
  const Field lower,
  const Field upper)
{
  if (x <= lower)
  {
    return static_cast<Field>(0);
  }
  if (x >= upper)
  {
    return static_cast<Field>(1);
  }
  return smooth_step(std::log(x), std::log(lower), std::log(upper));
}

} // namespace Aerodynamics

#endif // AERODYNAMICS_BLENDING_H
