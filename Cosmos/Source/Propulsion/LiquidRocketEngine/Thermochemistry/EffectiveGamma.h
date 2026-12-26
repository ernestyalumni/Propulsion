//------------------------------------------------------------------------------
/// \file EffectiveGamma.h
/// \brief One heat capacity ratio for a whole expansion of a reacting gas.
///
/// Derivation: documents/derivations/ChemicalEquilibrium.md, section 7; an
/// equation number in parentheses is one of that note. FlightEngine treats the
/// gas as calorically perfect. A reacting gas has no such constant, so one
/// match reproduces the thrust, against every ambient pressure at once, and the
/// other the exit pressure. The first is the one for FlightEngine.
/// Rust twin:
/// cosmos_propulsion::liquid_engine::thermochemistry::effective_gamma.
///
/// Every function here runs inside a CUDA kernel.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_EFFECTIVE_GAMMA_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_EFFECTIVE_GAMMA_H

#include "Propulsion/LiquidRocketEngine/Thermochemistry/SolutionStatus.h"
#include "Propulsion/SolidRocketMotor/CompressibleFlow.h"
#include "Utilities/HostDevice.h"
#include "Utilities/MachineEpsilon.h"

#include <cmath>
#include <concepts>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Thermochemistry
{

/// Range searched. Kinetic theory allows no more than 5/3, the monatomic gas;
/// the exhaust of a hot reacting gas stays above 1.05.
inline constexpr double MINIMUM_HEAT_CAPACITY_RATIO {1.01};
inline constexpr double MAXIMUM_HEAT_CAPACITY_RATIO {5.0 / 3.0};

/// Below this area ratio the vacuum thrust coefficient does not fall with gamma
/// over the whole range, so it does not determine gamma.
inline constexpr double MINIMUM_AREA_RATIO {2.0};

/// pi_e = p_e / p_c of a calorically perfect gas, Eq. (7.1).
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field constant_gamma_pressure_ratio(
  const Field heat_capacity_ratio,
  const Field area_ratio)
{
  return SolidRocketMotor::static_to_stagnation_pressure_ratio(
    SolidRocketMotor::supersonic_exit_mach(area_ratio, heat_capacity_ratio),
    heat_capacity_ratio);
}

/// C_v = F_vac / (p_c A_t) = (1 + gamma M_e^2) pi_e epsilon, Eq. (7.1).
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field constant_gamma_vacuum_thrust_coefficient(
  const Field heat_capacity_ratio,
  const Field area_ratio)
{
  const Field mach {
    SolidRocketMotor::supersonic_exit_mach(area_ratio, heat_capacity_ratio)};
  return SolidRocketMotor::static_to_stagnation_pressure_ratio(
      mach, heat_capacity_ratio) *
    area_ratio *
    (static_cast<Field>(1) + heat_capacity_ratio * mach * mach);
}

namespace Detail
{

enum class MatchedQuantity
{
  VacuumThrustCoefficient,
  PressureRatio
};

/// The gamma at which one of the two functions above, which fall with gamma,
/// takes the value `target`. False position with the Illinois rule: the value
/// at an end that is kept twice in a row is halved. NaN without a bracket.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field matching_heat_capacity_ratio(
  const MatchedQuantity quantity,
  const Field target,
  const Field area_ratio)
{
  constexpr int maximum_iterations {100};
  const Field zero {static_cast<Field>(0)};
  const Field two {static_cast<Field>(2)};
  const Field tolerance {
    static_cast<Field>(64) * Utilities::MACHINE_EPSILON<Field>};
  const auto excess_at = [quantity, target, area_ratio](const Field gamma)
  {
    return (quantity == MatchedQuantity::PressureRatio ?
      constant_gamma_pressure_ratio(gamma, area_ratio) :
      constant_gamma_vacuum_thrust_coefficient(gamma, area_ratio)) - target;
  };
  Field lower {static_cast<Field>(MINIMUM_HEAT_CAPACITY_RATIO)};
  Field upper {static_cast<Field>(MAXIMUM_HEAT_CAPACITY_RATIO)};
  Field above {excess_at(lower)};
  Field below {excess_at(upper)};
  if (!(above >= zero && below <= zero))
  {
    return NOT_A_NUMBER<Field>;
  }
  bool lower_was_kept {false};
  bool upper_was_kept {false};
  for (int iteration {0}; iteration < maximum_iterations; ++iteration)
  {
    Field middle {lower + (upper - lower) * above / (above - below)};
    if (!(middle > lower && middle < upper))
    {
      middle = (lower + upper) / two;
    }
    const Field excess {excess_at(middle)};
    if (std::fabs(excess) <= tolerance * target || upper - lower <= tolerance)
    {
      return middle;
    }
    if (excess > zero)
    {
      lower = middle;
      above = excess;
      if (upper_was_kept)
      {
        below /= two;
      }
      upper_was_kept = true;
      lower_was_kept = false;
    }
    else
    {
      upper = middle;
      below = excess;
      if (lower_was_kept)
      {
        above /= two;
      }
      lower_was_kept = true;
      upper_was_kept = false;
    }
  }
  return (lower + upper) / two;
}

} // namespace Detail

/// The gamma that gives this F_vac / (p_c A_t) at this area ratio. NaN if the
/// area ratio is below 2 or no gamma from 1.01 to 5/3 gives it.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field heat_capacity_ratio_for_thrust(
  const Field vacuum_thrust_coefficient,
  const Field area_ratio)
{
  if (!(area_ratio >= static_cast<Field>(MINIMUM_AREA_RATIO)))
  {
    return NOT_A_NUMBER<Field>;
  }
  return Detail::matching_heat_capacity_ratio(
    Detail::MatchedQuantity::VacuumThrustCoefficient,
    vacuum_thrust_coefficient,
    area_ratio);
}

/// The gamma that gives this p_e / p_c at this area ratio. NaN if the area
/// ratio is not above 1 or no gamma from 1.01 to 5/3 gives it.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field heat_capacity_ratio_for_exit_pressure(
  const Field pressure_ratio,
  const Field area_ratio)
{
  if (!(area_ratio > static_cast<Field>(1)))
  {
    return NOT_A_NUMBER<Field>;
  }
  return Detail::matching_heat_capacity_ratio(
    Detail::MatchedQuantity::PressureRatio,
    pressure_ratio,
    area_ratio);
}

} // namespace Thermochemistry
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_EFFECTIVE_GAMMA_H
