//------------------------------------------------------------------------------
/// \file CoolingError.h
/// \brief Why there is no answer, and the checks that the constructors share.
///
/// An input outside its domain derives from std::invalid_argument, an answer
/// that does not exist from std::runtime_error. Every class carries its
/// numbers, in SI units. What a propellant refuses passes through as its own
/// Propellants::PropellantError.
///
/// Derivation: documents/derivations/RegenerativeCooling.md, sections 9 and 10.
/// Rust twin: cosmos_propulsion::liquid_engine::cooling::CoolingError.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_COOLING_ERROR_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_COOLING_ERROR_H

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
namespace Cooling
{

template <std::floating_point Field = double>
struct CoolingError
{
  /// A number as text, in the shortest usual form.
  static std::string text(const Field value)
  {
    std::ostringstream stream {};
    stream << value;
    return stream.str();
  }

  /// An input is NaN, infinite or outside its domain.
  struct InvalidInput : public std::invalid_argument
  {
    InvalidInput(const std::string& input, const Field x):
      std::invalid_argument{"cooling: " + input + " is " + text(x)},
      name{input},
      value{x}
    {}

    std::string name;
    Field value;
  };

  /// Two lists that have one entry per station differ in length.
  struct StationCountMismatch : public std::invalid_argument
  {
    StationCountMismatch(const std::size_t wanted, const std::size_t given):
      std::invalid_argument{
        "cooling: " + std::to_string(given) + " instead of " +
        std::to_string(wanted) + " stations"},
      expected{wanted},
      found{given}
    {}

    std::size_t expected;
    std::size_t found;
  };

  /// Species without transport data make up more than
  /// LARGEST_UNCOVERED_MOLE_FRACTION.
  struct UncoveredSpecies : public std::runtime_error
  {
    explicit UncoveredSpecies(const Field share):
      std::runtime_error{
        "cooling: no transport data for a mole fraction of " + text(share)},
      mole_fraction{share}
    {}

    Field mole_fraction;
  };

  /// The combustion calculation did not converge.
  struct GasStateNotConverged : public std::runtime_error
  {
    GasStateNotConverged():
      std::runtime_error{"cooling: the state of the gas did not converge"}
    {}
  };

  /// The adiabatic wall temperature is not above that of the coolant, so the
  /// wall is not heated.
  struct WallNotHeated : public std::runtime_error
  {
    WallNotHeated(const Field adiabatic, const Field bulk):
      std::runtime_error{
        "cooling: the wall is not heated, adiabatic wall " + text(adiabatic) +
        " K, coolant " + text(bulk) + " K"},
      adiabatic_wall_temperature{adiabatic},
      bulk_temperature{bulk}
    {}

    Field adiabatic_wall_temperature;
    Field bulk_temperature;
  };

  /// The conductivity of the wall is not known at its own temperature, for
  /// example because the wall would melt.
  struct WallTemperatureOutsideData : public std::runtime_error
  {
    WallTemperatureOutsideData(
      const Field wall,
      const Field low,
      const Field high
      ):
      std::runtime_error{
        "cooling: wall at " + text(wall) + " K, its data go from " +
        text(low) + " to " + text(high) + " K"},
      temperature{wall},
      lowest{low},
      highest{high}
    {}

    Field temperature;
    Field lowest;
    Field highest;
  };

  /// No wall temperature balances the heat fluxes: the coolant takes less than
  /// the gas gives just below this one and more just above it. This is the
  /// boiling point, where the properties of the coolant at the wall jump.
  struct HeatFluxJumps : public std::runtime_error
  {
    explicit HeatFluxJumps(const Field wall):
      std::runtime_error{
        "cooling: the heat flux into the coolant jumps at a wall of " +
        text(wall) + " K"},
      wall_temperature{wall}
    {}

    Field wall_temperature;
  };

  /// Below LOWEST_TURBULENT_REYNOLDS_NUMBER.
  struct CoolantNotTurbulent : public std::runtime_error
  {
    explicit CoolantNotTurbulent(const Field reynolds):
      std::runtime_error{
        "cooling: not turbulent at a Reynolds number of " + text(reynolds)},
      reynolds_number{reynolds}
    {}

    Field reynolds_number;
  };

  /// Friction and acceleration have used up the pressure.
  struct PressureExhausted : public std::runtime_error
  {
    explicit PressureExhausted(const Field rest):
      std::runtime_error{
        "cooling: the coolant would need a pressure of " + text(rest) + " Pa"},
      pressure{rest}
    {}

    Field pressure;
  };

  /// The coolant reached the speed of sound.
  struct CoolantChoked : public std::runtime_error
  {
    explicit CoolantChoked(const Field mach):
      std::runtime_error{"cooling: coolant at a Mach number of " + text(mach)},
      mach_number{mach}
    {}

    Field mach_number;
  };

  /// The iterations ran out. In a march this means steps so long that the
  /// temperature of the coolant swings: more stations help.
  struct DidNotConverge : public std::runtime_error
  {
    DidNotConverge():
      std::runtime_error{"cooling: no convergence"}
    {}
  };
};

/// value if it is positive and finite.
template <std::floating_point Field>
Field positive(const char* const name, const Field value)
{
  if (!(value > static_cast<Field>(0)) || !std::isfinite(value))
  {
    throw typename CoolingError<Field>::InvalidInput {name, value};
  }
  return value;
}

/// value if it is zero or positive, and finite.
template <std::floating_point Field>
Field not_negative(const char* const name, const Field value)
{
  if (!(value >= static_cast<Field>(0)) || !std::isfinite(value))
  {
    throw typename CoolingError<Field>::InvalidInput {name, value};
  }
  return value;
}

/// value if it lies in [0, 1].
template <std::floating_point Field>
Field fraction(const char* const name, const Field value)
{
  if (!(value >= static_cast<Field>(0)) || !(value <= static_cast<Field>(1)))
  {
    throw typename CoolingError<Field>::InvalidInput {name, value};
  }
  return value;
}

} // namespace Cooling
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_COOLING_ERROR_H
