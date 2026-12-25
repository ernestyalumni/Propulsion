//------------------------------------------------------------------------------
/// \file Separation.h
/// \brief Where an over-expanded stream leaves the wall, and the thrust that is
///   left.
///
/// Derivation: documents/derivations/NozzlePerformance.md, section 4; an
/// equation number in parentheses is one of that note, a letter in brackets one
/// of its web sources (section 9). Separated thrust: Sutton 9e p. 69, Humble
/// p. 115. Laws: Summerfield [A, Eq. 7], Schmucker [A, Eq. 11], Stark [B,
/// Eq. 5.1].
/// Rust twin: cosmos_propulsion::liquid_engine::nozzle::separation.
///
/// What `engine_output` calls is host/device; the checks a constructor runs are
/// host only.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_NOZZLE_SEPARATION_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_NOZZLE_SEPARATION_H

#include "Propulsion/LiquidRocketEngine/Nozzle/Performance.h"
#include "Propulsion/SolidRocketMotor/CombustionProducts.h"
#include "Propulsion/SolidRocketMotor/CompressibleFlow.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <limits>
#include <stdexcept>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Nozzle
{

/// p_s / p_a of Summerfield's law [A, Eq. 7, p. 37].
inline constexpr double summerfield_pressure_ratio {0.4};

/// Schmucker's law p_s / p_a = (1.88 M - 1)^-0.64 [A, Eq. 11, p. 38].
inline constexpr double schmucker_mach_coefficient {1.88};
inline constexpr double schmucker_exponent {0.64};

/// Newton steps on Eq. (4.2). A fixed count needs no tolerance and gives every
/// lane of a kernel the same work; the table of section 4.2 shows it converged.
inline constexpr int separation_newton_steps {8};

/// The law p_s / p_a = kappa M_s^-m of Eq. (4.1), with 0 < kappa <= 1 and
/// 0 <= m <= 1. Plain data, so that a kernel can hold it.
template <std::floating_point Field = double>
struct SeparationCriterion
{
  Field coefficient; ///< kappa
  Field mach_exponent; ///< m

  /// A constant p_s / p_a. Throws unless it lies in (0, 1].
  static SeparationCriterion constant_pressure_ratio(
    const Field pressure_ratio);

  /// p_s / p_a = 0.4.
  static SeparationCriterion summerfield()
  {
    return SeparationCriterion {
      static_cast<Field>(summerfield_pressure_ratio),
      static_cast<Field>(0)};
  }

  /// p_s / p_a = 1 / M_s [B, Eq. 5.1, p. 111], measured for turbulent
  /// separation in bells above a wall Mach number of about 2.5. Below that it
  /// is an extrapolation, and it fails for cones wider than 10 degrees.
  static SeparationCriterion stark()
  {
    return SeparationCriterion {static_cast<Field>(1), static_cast<Field>(1)};
  }
};

/// True when a law lies in the domain of Eq. (4.1). A NaN fails.
template <std::floating_point Field>
bool is_valid(const SeparationCriterion<Field>& criterion)
{
  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  return criterion.coefficient > zero && criterion.coefficient <= one &&
    criterion.mach_exponent >= zero && criterion.mach_exponent <= one;
}

/// The validated constructor. Host only.
template <std::floating_point Field>
SeparationCriterion<Field> make_separation_criterion(
  const Field coefficient,
  const Field mach_exponent)
{
  const SeparationCriterion<Field> criterion {coefficient, mach_exponent};
  if (!is_valid(criterion))
  {
    throw std::invalid_argument(
      "a separation law needs 0 < coefficient <= 1 and 0 <= exponent <= 1");
  }
  return criterion;
}

template <std::floating_point Field>
SeparationCriterion<Field>
  SeparationCriterion<Field>::constant_pressure_ratio(
    const Field pressure_ratio)
{
  return make_separation_criterion(pressure_ratio, static_cast<Field>(0));
}

/// p_s / p_a at a separation station of this Mach number, Eq. (4.1).
template <std::floating_point Field>
Field separation_pressure_ratio(
  const SeparationCriterion<Field>& criterion,
  const Field mach_number)
{
  return criterion.coefficient *
    std::pow(mach_number, -criterion.mach_exponent);
}

/// Schmucker's p_s / p_a, for Mach numbers from 2.9 to 4.7. It exceeds one
/// below M = 2 / 1.88, so it is no law for a flight engine.
template <std::floating_point Field>
Field schmucker_pressure_ratio(const Field mach_number)
{
  return std::pow(
    static_cast<Field>(schmucker_mach_coefficient) * mach_number -
      static_cast<Field>(1),
    -static_cast<Field>(schmucker_exponent));
}

/// Psi = p_2 / p_1 across a normal shock at Mach number M_1, Eq. (4.6).
template <std::floating_point Field>
Field normal_shock_pressure_ratio(
  const Field mach_number,
  const Field heat_capacity_ratio)
{
  const Field one {static_cast<Field>(1)};
  const Field two {static_cast<Field>(2)};
  return one + two * heat_capacity_ratio / (heat_capacity_ratio + one) *
    (mach_number * mach_number - one);
}

/// The Mach number M_s >= 1 at which the pressure in the stream has fallen to
/// the separation pressure, for r = p_a / p_c with 0 < kappa r <= pi*.
///
/// Newton's method on f(x) of Eq. (4.2), x = ln M. f is concave and decreasing
/// and the start lies left of the root, so the first step lands right of it and
/// the others come back to it without a bracket.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field separation_mach_number(
  const SeparationCriterion<Field>& criterion,
  const Field ambient_pressure_ratio,
  const Field heat_capacity_ratio)
{
  const Field one {static_cast<Field>(1)};
  const Field two {static_cast<Field>(2)};
  const Field half_gamma_minus_one {(heat_capacity_ratio - one) / two};
  const Field pressure_exponent {
    heat_capacity_ratio / (heat_capacity_ratio - one)};
  const Field scaled_pressure_ratio {
    criterion.coefficient * ambient_pressure_ratio};
  const Field logarithm {std::log(scaled_pressure_ratio)};
  Field x {std::log(mach_number_at_pressure_ratio(
    scaled_pressure_ratio,
    heat_capacity_ratio))};
  for (int step {0}; step < separation_newton_steps; ++step)
  {
    const Field mach_squared {std::exp(two * x)};
    // T_0 / T.
    const Field temperature_ratio {one + half_gamma_minus_one * mach_squared};
    const Field value {
      criterion.mach_exponent * x -
        pressure_exponent * std::log(temperature_ratio) - logarithm};
    const Field slope {
      criterion.mach_exponent -
        heat_capacity_ratio * mach_squared / temperature_ratio};
    x -= value / slope;
  }
  return std::exp(x);
}

/// r_on = min(pi*, pi_e M_e^m / kappa), Eq. (4.3): the nozzle flows full up to
/// this p_a / p_c.
template <std::floating_point Field>
Field separation_onset_pressure_ratio(
  const SeparationCriterion<Field>& criterion,
  const Field exit_mach_number,
  const Field heat_capacity_ratio)
{
  const Field critical {
    SolidRocketMotor::critical_pressure_ratio(heat_capacity_ratio)};
  const Field onset {
    SolidRocketMotor::static_to_stagnation_pressure_ratio(
      exit_mach_number,
      heat_capacity_ratio) /
      separation_pressure_ratio(criterion, exit_mach_number)};
  return onset < critical ? onset : critical;
}

/// C_F = epsilon_s [pi_s (1 + lambda gamma M_s^2) - r], Eq. (4.4): a nozzle cut
/// at the separation station, with ambient pressure on the wall beyond it.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field separated_thrust_coefficient(
  const Field separation_mach_number,
  const Field momentum_factor,
  const Field ambient_pressure_ratio,
  const Field heat_capacity_ratio)
{
  const Field pressure_ratio {
    SolidRocketMotor::static_to_stagnation_pressure_ratio(
      separation_mach_number,
      heat_capacity_ratio)};
  const Field area_ratio {SolidRocketMotor::area_ratio_at_mach(
    separation_mach_number,
    heat_capacity_ratio)};
  return area_ratio *
    (pressure_ratio *
        (static_cast<Field>(1) +
          momentum_factor * heat_capacity_ratio * separation_mach_number *
            separation_mach_number) -
      ambient_pressure_ratio);
}

/// Condition (4.7): at every station the law can produce, the pressure rise
/// p_a / p_s it asks for is no more than a normal shock gives. The hardest
/// station is the one at r = pi*, so one check covers all. Stark's law meets
/// the condition with equality at Mach 1, hence the allowance for rounding. The
/// root is no less than one, but near gamma = 1 rounding can put it below.
template <std::floating_point Field>
bool admitted_by_normal_shock(
  const SeparationCriterion<Field>& criterion,
  const Field heat_capacity_ratio)
{
  const Field one {static_cast<Field>(1)};
  const Field root {separation_mach_number(
    criterion,
    SolidRocketMotor::critical_pressure_ratio(heat_capacity_ratio),
    heat_capacity_ratio)};
  const Field mach_number {root > one ? root : one};
  return separation_pressure_ratio(criterion, mach_number) *
      normal_shock_pressure_ratio(mach_number, heat_capacity_ratio) >=
    one - std::sqrt(std::numeric_limits<Field>::epsilon());
}

} // namespace Nozzle
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_NOZZLE_SEPARATION_H
