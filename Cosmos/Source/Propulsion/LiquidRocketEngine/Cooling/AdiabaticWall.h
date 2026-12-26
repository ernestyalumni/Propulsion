//------------------------------------------------------------------------------
/// \file AdiabaticWall.h
/// \brief The temperature of a wall that takes no heat.
///
/// Derivation: documents/derivations/RegenerativeCooling.md, section 3. Humble
/// Eqs. 3.178 and 3.179 (pp. 131-132); r = Pr^(1/3) for a turbulent boundary
/// layer after Bartz, NASA CR-62615.
/// Rust twin: cosmos_propulsion::liquid_engine::cooling::adiabatic_wall.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_ADIABATIC_WALL_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_ADIABATIC_WALL_H

#include <cmath>
#include <concepts>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cooling
{

/// r = Pr^(1/3): the share of its kinetic energy that a turbulent boundary
/// layer returns to the wall as heat. One for a Prandtl number of one.
template <std::floating_point Field>
Field recovery_factor(const Field prandtl_number)
{
  return std::pow(
    prandtl_number,
    static_cast<Field>(1) / static_cast<Field>(3));
}

/// Theta = T_0 / T = 1 + (gamma - 1) M^2 / 2.
template <std::floating_point Field>
Field temperature_ratio_to_stagnation(
  const Field heat_capacity_ratio,
  const Field mach_number)
{
  const Field one {static_cast<Field>(1)};
  return one + (heat_capacity_ratio - one) / static_cast<Field>(2) *
    mach_number * mach_number;
}

/// T_aw = T_0 (r + (1 - r) / Theta), Eq. (3.2), K, from the stagnation
/// temperature in K. It lies between the static and the stagnation temperature
/// for r in [0, 1].
template <std::floating_point Field>
Field adiabatic_wall_temperature(
  const Field stagnation_temperature,
  const Field heat_capacity_ratio,
  const Field mach_number,
  const Field recovery_factor)
{
  const Field theta {
    temperature_ratio_to_stagnation(heat_capacity_ratio, mach_number)};
  return stagnation_temperature *
    (recovery_factor + (static_cast<Field>(1) - recovery_factor) / theta);
}

} // namespace Cooling
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_ADIABATIC_WALL_H
