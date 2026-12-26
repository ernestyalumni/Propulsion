//------------------------------------------------------------------------------
/// \file Similarity.h
/// \brief Head, specific speed and the size that a head asks of an impeller.
///
/// Derivation: documents/derivations/Turbopumps.md, section 2. Specific speed:
/// Sutton 9e Eq. 10-9. Head coefficient and tip speed: Humble Eq. 5.62
/// (p. 256), psi = g_0 H / u^2; Sutton Eq. 10-11 uses another psi.
/// Rust twin: cosmos_propulsion::liquid_engine::turbopump::similarity.
///
/// Speeds are in rad/s and specific speed is dimensionless. The functions do
/// not check their arguments, except stage_count.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_SIMILARITY_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_SIMILARITY_H

#include "Propulsion/LiquidRocketEngine/Turbopump/Requirements.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Turbopump
{

/// g_0 in m/s^2, by definition. It only turns heads into energies.
inline constexpr double standard_gravity {9.80665};

/// 1 ft in m, by definition.
inline constexpr double foot {0.3048};

/// 1 US gallon (231 cubic inches) per minute in m^3/s, by definition.
inline constexpr double gallon_per_minute {3.785411784e-3 / 60.0};

/// 1 rpm in rad/s.
inline constexpr double revolution_per_minute {std::numbers::pi / 30.0};

/// Chosen: how far a head may exceed a whole number of stages, in stages, and
/// still be given that number. Where four units of round-off of the count are
/// more than this, as in single precision, they are the slack.
inline constexpr double stage_count_slack {1.0e-9};

/// 2^31. A stage count is below it, so that it fits a 32-bit integer.
inline constexpr double stage_count_limit {2147483648.0};

/// H = Delta p / (rho g_0), m. The density is the mean across the pump.
template <std::floating_point Field>
Field head_from_pressure_rise(const Field pressure_rise, const Field density)
{
  return pressure_rise / (density * static_cast<Field>(standard_gravity));
}

/// Delta p = rho g_0 H, Pa.
template <std::floating_point Field>
Field pressure_rise_from_head(const Field head, const Field density)
{
  return density * static_cast<Field>(standard_gravity) * head;
}

/// Omega_s = omega sqrt(Q) / (g_0 H)^(3/4), Sutton Eq. 10-9, for the head of
/// one stage at its best-efficiency point.
template <std::floating_point Field>
Field specific_speed(
  const Field speed,
  const Field volumetric_flow,
  const Field head)
{
  return speed * std::sqrt(volumetric_flow) / std::pow(
    static_cast<Field>(standard_gravity) * head,
    static_cast<Field>(0.75));
}

/// N_s = N sqrt(Q) / H^(3/4) in rpm, gal/min and ft: 2733.0 times Omega_s.
template <std::floating_point Field>
Field us_customary_specific_speed(const Field specific_speed)
{
  const double units {std::pow(foot * standard_gravity, 0.75) /
    (revolution_per_minute * std::sqrt(gallon_per_minute))};
  return specific_speed * static_cast<Field>(units);
}

/// psi = g_0 H / u^2.
template <std::floating_point Field>
Field head_coefficient(const Field head, const Field tip_speed)
{
  return static_cast<Field>(standard_gravity) * head / (tip_speed * tip_speed);
}

/// u_2 = sqrt(g_0 H / psi), m/s, for the head of one stage.
template <std::floating_point Field>
Field impeller_tip_speed(const Field head, const Field head_coefficient)
{
  return std::sqrt(
    static_cast<Field>(standard_gravity) * head / head_coefficient);
}

/// D_2 = 2 u_2 / omega, m.
template <std::floating_point Field>
Field impeller_diameter(const Field tip_speed, const Field speed)
{
  return static_cast<Field>(2) * tip_speed / speed;
}

/// The least number of equal stages of which none exceeds maximum_stage_head.
/// Throws std::invalid_argument unless both heads are positive and the count
/// fits in 32 bits.
template <std::floating_point Field>
std::size_t stage_count(const Field head, const Field maximum_stage_head)
{
  require(
    is_positive_and_finite(head),
    "the head must be positive and finite");
  require(
    is_positive_and_finite(maximum_stage_head),
    "the maximum stage head must be positive and finite");
  const Field ratio {head / maximum_stage_head};
  const Field slack {std::max(
    static_cast<Field>(stage_count_slack),
    static_cast<Field>(4) * std::numeric_limits<Field>::epsilon() * ratio)};
  const Field count {std::ceil(ratio - slack)};
  require(
    count < static_cast<Field>(stage_count_limit),
    "the stage count does not fit in 32 bits");
  return static_cast<std::size_t>(std::max(static_cast<Field>(1), count));
}

} // namespace Turbopump
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_SIMILARITY_H
