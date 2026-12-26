//------------------------------------------------------------------------------
/// \file FeedSystemError.h
/// \brief Why a part of the feed system cannot be built or a question about it
///   has no answer.
///
/// Input that is not a possible value derives from std::invalid_argument, a
/// situation that the model cannot describe from std::runtime_error. Every
/// class carries its numbers. An error of the propellant is passed on as the
/// PropellantError that it is.
///
/// Derivation: documents/derivations/PropellantFeedSystem.md, section 10.1.
/// Rust twin: cosmos_propulsion::liquid_engine::feed_system::FeedSystemError.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_FEED_SYSTEM_ERROR_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_FEED_SYSTEM_ERROR_H

#include <cmath>
#include <concepts>
#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <string>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace FeedSystem
{

template <std::floating_point Field = double>
struct FeedSystemError
{
  /// A number as text, in the shortest usual form.
  static std::string text(const Field value)
  {
    std::ostringstream stream {};
    stream << value;
    return stream.str();
  }

  /// An argument is NaN, infinite or outside its domain.
  struct InvalidArgument : public std::invalid_argument
  {
    InvalidArgument(const std::string& argument, const Field x):
      std::invalid_argument{"feed system: " + argument + " is " + text(x)},
      name{argument},
      value{x}
    {}

    std::string name;
    Field value;
  };

  /// Domes that bulge into the tank meet each other.
  struct DomesDoNotFit : public std::invalid_argument
  {
    DomesDoNotFit(const Field length, const Field needed):
      std::invalid_argument{
        "feed system: domes need a barrel of " + text(needed) + " m, not " +
        text(length) + " m"},
      barrel_length{length},
      needed_length{needed}
    {}

    Field barrel_length;
    Field needed_length;
  };

  /// The gas in the ullage is denser than saturated vapor: fog would form.
  struct VaporCondenses : public std::runtime_error
  {
    VaporCondenses(const Field t, const Field rho):
      std::runtime_error{
        "feed system: propellant vapor condenses at " + text(t) + " K and " +
        text(rho) + " kg/m^3"},
      temperature{t},
      density{rho}
    {}

    Field temperature;
    Field density;
  };

  /// Propellant vapor is asked for, and the propellant has none.
  struct NoVapor : public std::runtime_error
  {
    NoVapor():
      std::runtime_error{"feed system: this propellant has no vapor"}
    {}
  };

  /// The liquid fills the tank, or there is no gas above it.
  struct NoUllage : public std::runtime_error
  {
    NoUllage():
      std::runtime_error{"feed system: the tank has no ullage"}
    {}
  };

  struct TankEmpty : public std::runtime_error
  {
    TankEmpty():
      std::runtime_error{"feed system: the tank is empty"}
    {}
  };

  /// The bottle is too close to tank pressure to feed the regulator.
  struct StoredGasExhausted : public std::runtime_error
  {
    explicit StoredGasExhausted(const Field p):
      std::runtime_error{
        "feed system: the stored gas is down to " + text(p) + " Pa"},
      pressure{p}
    {}

    Field pressure;
  };

  /// The pressure at a point of the line fell to the vapor pressure.
  struct ColumnSeparation : public std::runtime_error
  {
    ColumnSeparation(const std::size_t index, const Field p):
      std::runtime_error{
        "feed system: the liquid column tears at point " +
        std::to_string(index) + ", " + text(p) + " Pa"},
      point{index},
      pressure{p}
    {}

    std::size_t point;
    Field pressure;
  };

  /// The feed system oscillates even in a vehicle that stands still.
  struct FeedSystemUnstable : public std::runtime_error
  {
    FeedSystemUnstable():
      std::runtime_error{"feed system: unstable without the structure"}
    {}
  };

  struct DidNotConverge : public std::runtime_error
  {
    DidNotConverge():
      std::runtime_error{"feed system: no convergence"}
    {}
  };
};

namespace Details
{

/// \return value, if it is above zero and finite.
/// \throws FeedSystemError<Field>::InvalidArgument.
template <std::floating_point Field>
Field positive(const char* const name, const Field value)
{
  if (!(value > static_cast<Field>(0)) || !std::isfinite(value))
  {
    throw typename FeedSystemError<Field>::InvalidArgument {name, value};
  }
  return value;
}

/// \return value, if it is zero or above and finite.
/// \throws FeedSystemError<Field>::InvalidArgument.
template <std::floating_point Field>
Field not_negative(const char* const name, const Field value)
{
  if (!(value >= static_cast<Field>(0)) || !std::isfinite(value))
  {
    throw typename FeedSystemError<Field>::InvalidArgument {name, value};
  }
  return value;
}

/// \return value, if it is finite.
/// \throws FeedSystemError<Field>::InvalidArgument.
template <std::floating_point Field>
Field finite(const char* const name, const Field value)
{
  if (!std::isfinite(value))
  {
    throw typename FeedSystemError<Field>::InvalidArgument {name, value};
  }
  return value;
}

} // namespace Details

} // namespace FeedSystem
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_FEED_SYSTEM_ERROR_H
