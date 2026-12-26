//------------------------------------------------------------------------------
/// \file Cylinder.h
/// \brief Potential flow in an upright cylinder with a flat bottom: the exact
///   parameters of each lateral mode, and the inertia of the enclosed liquid.
///
/// Derivation: documents/derivations/PropellantSlosh.md, section 6. Equation
/// numbers are the note's. The functions take a root xi of J1'(xi) = 0, so they
/// hold for every mode, not only for the tabulated ones.
///
/// Rust twin: cosmos_dynamics::propellant_slosh::cylinder.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_PROPELLANT_SLOSH_CYLINDER_H
#define DYNAMICS_PROPELLANT_SLOSH_CYLINDER_H

#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <numbers>

namespace Dynamics
{
namespace PropellantSlosh
{

/// Number of tabulated modes, the most a model can keep.
inline constexpr int lateral_mode_count {8};

/// Sum over the untabulated roots of 1 / (xi^3 (xi^2 - 1)), from 2000 roots and
/// the integral remainder in mpmath 1.3.0.
inline constexpr double inertia_tail_deep {1.7515019827478424e-7};

/// Sum over the untabulated roots of 1 / (xi^2 (xi^2 - 1)): 1/8 minus the
/// tabulated terms, eq. (33).
inline constexpr double inertia_tail_shallow {6.0741629272738787e-6};

/// The first positive roots of J1'(xi) = 0, from mpmath 1.3.0 at 40 digits;
/// `mode` counts from zero. NASA SP-106, Table 2.2 (p. 31), has them to three
/// decimals.
template <std::floating_point Field = double>
COSMOS_HOST_DEVICE Field lateral_mode_root(const int mode)
{
  constexpr double roots[lateral_mode_count] {
    1.841183781340659,
    5.331442773525033,
    8.536316366346286,
    11.706004902592064,
    14.863588633909033,
    18.015527862681804,
    21.16436985918879,
    24.311326857210776};
  return static_cast<Field>(roots[mode]);
}

/// lambda = omega^2 / a, 1/m, eq. (29): the natural frequency squared per unit
/// axial acceleration for liquid of the given depth, m.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field frequency_squared_per_acceleration(
  const Field root,
  const Field radius,
  const Field depth)
{
  return root / radius * std::tanh(root * depth / radius);
}

/// Slosh mass over liquid density, m^3, eq. (32), from the mode's lambda.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field slosh_volume(
  const Field root,
  const Field radius,
  const Field frequency_squared_per_acceleration)
{
  const Field root_squared {root * root};
  const Field radius_squared {radius * radius};
  return static_cast<Field>(2) * std::numbers::pi_v<Field>
    * radius_squared * radius_squared * frequency_squared_per_acceleration
    / (root_squared * (root_squared - static_cast<Field>(1)));
}

/// Depth of the slosh mass below the free surface, m, eq. (35).
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field slosh_mass_submergence(
  const Field root,
  const Field radius,
  const Field depth)
{
  const Field two {static_cast<Field>(2)};
  return two * radius / root * std::tanh(root * depth / (two * radius));
}

/// Wave height at the wall per unit displacement of the slosh mass, eq. (37),
/// from the mode's lambda.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field wave_height_per_displacement(
  const Field root,
  const Field radius,
  const Field frequency_squared_per_acceleration)
{
  return static_cast<Field>(2) * radius * frequency_squared_per_acceleration
    / (root * root - static_cast<Field>(1));
}

/// Transverse inertia per unit mass, m^2, about its own centre, of inviscid
/// liquid that fills a closed cylinder of the given depth, eqs. (36), (57). A
/// rigid cylinder has h^2/12 + R^2/4; the liquid has less because part of it
/// does not turn with the tank. The relative error of the truncated series is
/// at most 5.0e-6.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field contained_liquid_inertia(
  const Field radius,
  const Field depth)
{
  const Field one {static_cast<Field>(1)};
  const Field relative_half_depth {depth / (static_cast<Field>(2) * radius)};
  const Field tail {static_cast<Field>(inertia_tail_deep)};
  Field sum {
    tail * std::tanh(
      relative_half_depth * static_cast<Field>(inertia_tail_shallow) / tail)};
  for (int n {lateral_mode_count - 1}; n >= 0; --n)
  {
    const Field root {lateral_mode_root<Field>(n)};
    const Field root_squared {root * root};
    sum += std::tanh(root * relative_half_depth)
      / (root * root_squared * (root_squared - one));
  }
  const Field radius_squared {radius * radius};
  return depth * depth / static_cast<Field>(12)
    - static_cast<Field>(0.75) * radius_squared
    + static_cast<Field>(16) * radius_squared * (radius / depth) * sum;
}

/// Factor on lambda for a surface that an upper dome has narrowed, eq. (50).
///
/// `area_ratio` is the area of the surface over that of the barrel. At 1 the
/// factor is 1. At 0 the surface is a small opening in a rigid lid, for which
/// lambda r = (n - 1/8) pi. Both ends are derived; **the interpolation between
/// them, linear in the area, is an estimate**, supported by the comparison in
/// the note, section 11.4. `mode` counts from zero.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field constriction_factor(
  const int mode,
  const Field area_ratio)
{
  const Field one {static_cast<Field>(1)};
  const Field small_opening {
    static_cast<Field>(static_cast<double>(mode) + 0.875)
      * std::numbers::pi_v<Field>};
  return one
    + (small_opening / lateral_mode_root<Field>(mode) - one)
      * (one - area_ratio);
}

} // namespace PropellantSlosh
} // namespace Dynamics

#endif // DYNAMICS_PROPELLANT_SLOSH_CYLINDER_H
