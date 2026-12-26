//------------------------------------------------------------------------------
/// \file SignChange.h
/// \brief Where a continuous function that is positive at zero turns negative.
///
/// Derivation: documents/derivations/Turbopumps.md, section 12. The runaway
/// ratio, the best velocity ratio and the steady speed are such points. Only
/// continuity is used, so a kink, as where a check valve opens, does no harm.
/// The iterates are the same in every language.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_SIGN_CHANGE_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_SIGN_CHANGE_H

#include <cmath>
#include <concepts>
#include <optional>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Turbopump
{

/// Chosen: 2^64 times any reasonable first bound covers every speed.
inline constexpr int maximum_doublings {64};

/// Chosen: more halvings than a double has bits, so the loop ends when the
/// interval holds no further number.
inline constexpr int maximum_bisections {200};

/// Doubles the upper bound until the function is no longer positive there, then
/// bisects. Empty when the function stays positive through every doubling, and
/// when a value of it is not a number, which has no sign. A function that
/// changes sign several times gives one of the places where it turns negative,
/// not always the first.
template <std::floating_point Field, typename Function>
std::optional<Field> sign_change(
  const Function& function,
  const Field first_upper_bound)
{
  const Field zero {static_cast<Field>(0)};
  const Field two {static_cast<Field>(2)};
  Field lower {zero};
  Field upper {first_upper_bound};
  Field value {function(upper)};
  for (int doubling {0};
    doubling < maximum_doublings && value > zero;
    ++doubling)
  {
    lower = upper;
    upper = two * upper;
    value = function(upper);
  }
  if (!(value <= zero))
  {
    return std::nullopt;
  }

  for (int bisection {0}; bisection < maximum_bisections; ++bisection)
  {
    const Field middle {(lower + upper) / two};
    if (middle == lower || middle == upper)
    {
      break;
    }
    value = function(middle);
    if (std::isnan(value))
    {
      return std::nullopt;
    }
    if (value > zero)
    {
      lower = middle;
    }
    else
    {
      upper = middle;
    }
  }
  return (lower + upper) / two;
}

} // namespace Turbopump
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_SIGN_CHANGE_H
