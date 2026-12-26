//------------------------------------------------------------------------------
/// \file Fin.h
/// \brief Ribs between coolant channels as fins.
///
/// Derivation: documents/derivations/RegenerativeCooling.md, section 7.
/// Rust twin: cosmos_propulsion::liquid_engine::cooling::fin.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_FIN_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_FIN_H

#include <cmath>
#include <concepts>
#include <limits>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cooling
{

/// tanh(m H) / (m H) with m = (2 h / (k delta))^(1/2), Eq. (7.2): the heat that
/// a rib of depth H takes from the wall, over what it would take if all of it
/// had the temperature of its root. Both sides are wetted, the tip is
/// insulated. Coefficient in W/(m^2 K), conductivity in W/(m K), thickness and
/// depth in m. One for a rib without depth.
template <std::floating_point Field>
Field fin_efficiency(
  const Field coolant_coefficient,
  const Field conductivity,
  const Field thickness,
  const Field depth)
{
  const Field fin_number {depth * std::sqrt(
    static_cast<Field>(2) * coolant_coefficient / (conductivity * thickness))};
  // Below this 1 - x^2 / 3 is one to rounding, and x may be zero.
  if (fin_number * fin_number < std::numeric_limits<Field>::epsilon())
  {
    return static_cast<Field>(1);
  }
  return std::tanh(fin_number) / fin_number;
}

} // namespace Cooling
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_FIN_H
