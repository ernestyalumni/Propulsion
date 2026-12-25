//------------------------------------------------------------------------------
/// \file Divergence.h
/// \brief The axial momentum lost because the exhaust leaves at an angle.
///
/// Derivation: documents/derivations/NozzlePerformance.md, section 3; an
/// equation number in parentheses is one of that note. Cone: Sutton 9e Eq. 3-34
/// (p. 75), Humble Eq. 3.151 (p. 119). Contoured nozzle: NASA SP-8039 Eq. 31
/// (p. 32).
/// Rust twin: cosmos_propulsion::liquid_engine::nozzle::divergence.
///
/// The factor multiplies the momentum term of the thrust and nothing else. The
/// pressure term acts on the plane exit area, whatever the angle.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_NOZZLE_DIVERGENCE_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_NOZZLE_DIVERGENCE_H

#include <cmath>
#include <concepts>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Nozzle
{

/// lambda = (1 + cos alpha) / 2 of a cone of half-angle alpha in rad,
/// Eq. (3.1): exact for flow from a point source at the apex.
template <std::floating_point Field>
Field conical_divergence_factor(const Field half_angle)
{
  return (static_cast<Field>(1) + std::cos(half_angle)) / static_cast<Field>(2);
}

/// lambda of a bell, Eq. (3.5): that of a cone at the mean of two angles in
/// rad, the half-angle of the cone from throat edge to lip and the wall angle
/// at the lip. Empirical; within 0.001 of Sutton's Table 3-3 for bells of 80 %
/// length and only within 0.012 at 60 %.
template <std::floating_point Field>
Field contoured_divergence_factor(
  const Field inscribed_cone_half_angle,
  const Field exit_angle)
{
  return conical_divergence_factor(
    (inscribed_cone_half_angle + exit_angle) / static_cast<Field>(2));
}

} // namespace Nozzle
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_NOZZLE_DIVERGENCE_H
