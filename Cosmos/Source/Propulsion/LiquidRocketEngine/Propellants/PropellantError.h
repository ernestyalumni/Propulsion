//------------------------------------------------------------------------------
/// \file PropellantError.h
/// \brief Why a propellant cannot be built or a state cannot be given.
///
/// Input that is not a possible value derives from std::invalid_argument. A
/// state that the fluid does not have, although the question makes sense,
/// derives from std::runtime_error. Every class carries its numbers.
///
/// Derivation: documents/derivations/CryogenicPropellantProperties.md, sections
/// 7 to 9 and 15.
/// Rust twin: cosmos_propulsion::liquid_engine::propellants::PropellantError.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_PROPELLANT_ERROR_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_PROPELLANT_ERROR_H

#include <concepts>
#include <sstream>
#include <stdexcept>
#include <string>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Propellants
{

/// The three cases of note section 7.
enum class Phase
{
  /// Below the critical temperature and at or above the vapor pressure, also
  /// when the pressure is above the critical one.
  Liquid,
  /// Below the critical temperature and below the vapor pressure.
  Vapor,
  /// At or above the critical temperature, whatever the pressure.
  Supercritical
};

inline const char* name_of(const Phase phase)
{
  switch (phase)
  {
    case Phase::Liquid:
      return "liquid";
    case Phase::Vapor:
      return "vapor";
    case Phase::Supercritical:
      return "supercritical fluid";
  }
  return "unknown phase";
}

template <std::floating_point Field = double>
struct PropellantError
{
  /// A number as text, in the shortest usual form.
  static std::string text(const Field value)
  {
    std::ostringstream stream {};
    stream << value;
    return stream.str();
  }

  /// A constant given to a constructor is outside its domain.
  struct InvalidConstant : public std::invalid_argument
  {
    InvalidConstant(const std::string& constant, const Field x):
      std::invalid_argument{"propellant: " + constant + " is " + text(x)},
      name{constant},
      value{x}
    {}

    std::string name;
    Field value;
  };

  /// An argument is NaN, infinite or outside its domain.
  struct InvalidArgument : public std::invalid_argument
  {
    InvalidArgument(const std::string& argument, const Field x):
      std::invalid_argument{"propellant: " + argument + " is " + text(x)},
      name{argument},
      value{x}
    {}

    std::string name;
    Field value;
  };

  struct TemperatureOutOfRange : public std::invalid_argument
  {
    TemperatureOutOfRange(const Field t, const Field low, const Field high):
      std::invalid_argument{
        "propellant: " + text(t) + " K is not in " + text(low) + " to " +
        text(high) + " K"},
      temperature{t},
      lowest{low},
      highest{high}
    {}

    Field temperature;
    Field lowest;
    Field highest;
  };

  struct PressureOutOfRange : public std::invalid_argument
  {
    PressureOutOfRange(const Field p, const Field high):
      std::invalid_argument{
        "propellant: " + text(p) + " Pa is above " + text(high) + " Pa"},
      pressure{p},
      highest{high}
    {}

    Field pressure;
    Field highest;
  };

  /// The pressure is above the melting pressure at this temperature.
  struct Solid : public std::runtime_error
  {
    Solid(const Field t, const Field p, const Field melting):
      std::runtime_error{
        "propellant: solid at " + text(t) + " K and " + text(p) +
        " Pa, it melts at " + text(melting) + " Pa"},
      temperature{t},
      pressure{p},
      melting_pressure{melting}
    {}

    Field temperature;
    Field pressure;
    Field melting_pressure;
  };

  /// Below the critical pressure and so close to the critical temperature that
  /// the two phases cannot be told apart.
  struct NearCriticalPoint : public std::runtime_error
  {
    NearCriticalPoint(const Field t, const Field p):
      std::runtime_error{
        "propellant: too close to the critical point at " + text(t) +
        " K and " + text(p) + " Pa"},
      temperature{t},
      pressure{p}
    {}

    Field temperature;
    Field pressure;
  };

  /// RP-1 is modeled as a liquid only, and this state would boil.
  struct BelowVaporPressure : public std::runtime_error
  {
    BelowVaporPressure(const Field p, const Field boiling):
      std::runtime_error{
        "propellant: " + text(p) + " Pa is below the vapor pressure " +
        text(boiling) + " Pa"},
      pressure{p},
      vapor_pressure{boiling}
    {}

    Field pressure;
    Field vapor_pressure;
  };

  /// No state at this pressure has the enthalpy, in J/kg, or the entropy, in
  /// J/(kg K), that was asked for. lowest and highest can be reached.
  struct OutOfReach : public std::runtime_error
  {
    OutOfReach(const Field asked, const Field low, const Field high):
      std::runtime_error{
        "propellant: " + text(asked) + " is not in " + text(low) + " to " +
        text(high) + " at this pressure"},
      target{asked},
      lowest{low},
      highest{high}
    {}

    Field target;
    Field lowest;
    Field highest;
  };

  struct WrongPhase : public std::runtime_error
  {
    WrongPhase(const Phase wanted, const Phase actual):
      std::runtime_error{
        std::string {"propellant: expected a "} + name_of(wanted) +
        ", found a " + name_of(actual)},
      expected{wanted},
      found{actual}
    {}

    Phase expected;
    Phase found;
  };

  /// One phase was asked for and there are two.
  struct TwoPhase : public std::runtime_error
  {
    explicit TwoPhase(const Field quality):
      std::runtime_error{
        "propellant: two phases with vapor quality " + text(quality)},
      vapor_quality{quality}
    {}

    Field vapor_quality;
  };

  struct DidNotConverge : public std::runtime_error
  {
    explicit DidNotConverge(const std::string& what):
      std::runtime_error{"propellant: no convergence: " + what}
    {}
  };
};

} // namespace Propellants
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_PROPELLANT_ERROR_H
