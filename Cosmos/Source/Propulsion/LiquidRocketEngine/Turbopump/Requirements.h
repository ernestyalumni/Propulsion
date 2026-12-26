//------------------------------------------------------------------------------
/// \file Requirements.h
/// \brief What the constructors of the turbopump module ask of a number.
///
/// Every condition is written so that a NaN fails it.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_REQUIREMENTS_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_REQUIREMENTS_H

#include <cmath>
#include <concepts>
#include <stdexcept>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Turbopump
{

inline void require(const bool condition, const char* const message)
{
  if (!condition)
  {
    throw std::invalid_argument(message);
  }
}

template <std::floating_point Field>
bool is_positive_and_finite(const Field value)
{
  return value > static_cast<Field>(0) && std::isfinite(value);
}

/// True in (0, 1], where efficiencies and velocity coefficients lie.
template <std::floating_point Field>
bool is_positive_fraction(const Field value)
{
  return value > static_cast<Field>(0) && value <= static_cast<Field>(1);
}

} // namespace Turbopump
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_REQUIREMENTS_H
