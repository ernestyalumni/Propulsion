//------------------------------------------------------------------------------
/// \file Bisection.h
/// \brief Bisection down to neighbouring floating-point numbers.
///
/// Derivation: documents/derivations/ThrustChamberAndInjector.md, section 9.
/// Rust twin: cosmos_propulsion::liquid_engine::thrust_chamber::bisection.
///
/// It relies on a monotone function and a proven bracket and on nothing else.
/// The iterates are the same in both languages.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_BISECTION_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_BISECTION_H

#include <concepts>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace ThrustChamber
{

/// A bound that is never reached: halving a bracket in double precision ends
/// after about 60 steps, or after about 1080 only if the root is near zero.
inline constexpr int maximum_bisections {200};

/// The root in [lower, upper]. `is_below_root(x)` tells whether x lies below
/// it. Stops when no number lies between the ends of the bracket.
template <std::floating_point Field, typename Predicate>
Field bisect(Field lower, Field upper, const Predicate& is_below_root)
{
  const Field two {static_cast<Field>(2)};
  for (int iteration {0}; iteration < maximum_bisections; ++iteration)
  {
    const Field middle {(lower + upper) / two};
    if (!(lower < middle && middle < upper))
    {
      break;
    }
    if (is_below_root(middle))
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

} // namespace ThrustChamber
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_BISECTION_H
