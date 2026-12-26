//------------------------------------------------------------------------------
/// \file Validation.h
/// \brief The checks that the constructors of the thrust chamber share. They
///   throw std::invalid_argument, and a NaN fails every one of them.
///
/// Contract: documents/derivations/ThrustChamberAndInjector.md, section 10.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_VALIDATION_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_VALIDATION_H

#include <cmath>
#include <concepts>
#include <numbers>
#include <stdexcept>
#include <string>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace ThrustChamber
{

inline void require(const bool condition, const char* const message)
{
  if (!condition)
  {
    throw std::invalid_argument(message);
  }
}

/// Positive and finite.
template <std::floating_point Field>
Field require_positive(const Field value, const char* const name)
{
  if (!(value > static_cast<Field>(0)) || !std::isfinite(value))
  {
    throw std::invalid_argument(
      std::string{name} + " must be positive and finite");
  }
  return value;
}

/// The inclination of a jet to the chamber axis, in [0, pi/2) rad.
template <std::floating_point Field>
Field require_inclination(const Field inclination)
{
  require(
    inclination >= static_cast<Field>(0) &&
      inclination < std::numbers::pi_v<Field> / static_cast<Field>(2),
    "the inclination of a jet must lie in [0, pi/2) rad");
  return inclination;
}

} // namespace ThrustChamber
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_VALIDATION_H
