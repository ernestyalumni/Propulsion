//------------------------------------------------------------------------------
/// \file CycleError.h
/// \brief Why an engine cycle gives no answer, and what drives a turbine.
///
/// A state that a part of the engine refuses is an exception that names the
/// part; it is never replaced by a number. Pressures in Pa, temperatures in K.
///
/// Derivation: documents/derivations/EngineCycles.md, section 12.
/// Rust twin: cosmos_propulsion::liquid_engine::cycle::CycleError.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_CYCLE_ERROR_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_CYCLE_ERROR_H

#include "Propulsion/LiquidRocketEngine/Thermochemistry/SolutionStatus.h"

#include <cmath>
#include <concepts>
#include <exception>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cycle
{

/// What drives a turbine.
enum class Drive
{
  OxidizerRich, ///< gas of a preburner with excess oxidizer
  FuelRich, ///< gas of a preburner with excess fuel
  GasGenerator, ///< gas that leaves the engine past the thrust chamber
  HeatedFuel ///< fuel heated in the cooling jacket
};

inline const char* name_of(const Drive drive)
{
  switch (drive)
  {
    case Drive::OxidizerRich:
      return "oxidizer-rich gas";
    case Drive::FuelRich:
      return "fuel-rich gas";
    case Drive::GasGenerator:
      return "gas of the gas generator";
    case Drive::HeatedFuel:
      return "heated fuel";
  }
  return "unknown drive";
}

template <std::floating_point Field = double>
struct CycleError
{
  /// A number as text, in the shortest usual form.
  static std::string text(const Field value)
  {
    std::ostringstream stream {};
    stream << value;
    return stream.str();
  }

  /// What an exception says.
  static std::string text(const std::exception_ptr& error)
  {
    try
    {
      if (error)
      {
        std::rethrow_exception(error);
      }
    }
    catch (const std::exception& known)
    {
      return known.what();
    }
    return "no reason";
  }

  /// An input is NaN, infinite or outside its physical domain.
  struct InvalidInput : public std::invalid_argument
  {
    InvalidInput(const std::string& input, const Field x):
      std::invalid_argument{"cycle: " + input + " is " + text(x)},
      name{input},
      value{x}
    {}

    std::string name;
    Field value;
  };

  /// A propellant has no such state: solid, two-phase, or outside its data.
  struct Propellant : public std::runtime_error
  {
    Propellant(const std::string& where, std::exception_ptr reason):
      std::runtime_error{"cycle: " + where + ": " + text(reason)},
      place{where},
      error{std::move(reason)}
    {}

    std::string place;
    std::exception_ptr error; ///< a PropellantError
  };

  /// The combustion gas has no such state.
  struct Thermochemistry : public std::runtime_error
  {
    Thermochemistry(
      const std::string& where,
      const LiquidRocketEngine::Thermochemistry::SolutionStatus found
      ):
      std::runtime_error{
        "cycle: " + where + ": no state of the gas, status " +
        std::to_string(static_cast<int>(found))},
      place{where},
      status{found}
    {}

    std::string place;
    LiquidRocketEngine::Thermochemistry::SolutionStatus status;
  };

  /// The turbine gas is outside the range it is calculated in.
  struct TurbineGasTemperature : public std::runtime_error
  {
    TurbineGasTemperature(const Field t, const Field low, const Field high):
      std::runtime_error{
        "cycle: the turbine gas passes " + text(t) + " K, the end of " +
        text(low) + " to " + text(high) + " K"},
      temperature{t},
      lowest{low},
      highest{high}
    {}

    Field temperature;
    Field lowest;
    Field highest;
  };

  /// The turbine gas is above the pressure its real-gas data are used to.
  struct TurbineGasPressure : public std::runtime_error
  {
    TurbineGasPressure(const Field p, const Field high):
      std::runtime_error{
        "cycle: turbine gas at " + text(p) + " Pa, above " + text(high) +
        " Pa"},
      pressure{p},
      highest{high}
    {}

    Field pressure;
    Field highest;
  };

  /// The inlet pressure of a turbine is not above its outlet pressure.
  struct NoExpansion : public std::runtime_error
  {
    NoExpansion(const Drive which, const Field inlet, const Field outlet):
      std::runtime_error{
        std::string {"cycle: no expansion of the "} + name_of(which) +
        " from " + text(inlet) + " to " + text(outlet) + " Pa"},
      drive{which},
      inlet_pressure{inlet},
      outlet_pressure{outlet}
    {}

    Drive drive;
    Field inlet_pressure;
    Field outlet_pressure;
  };

  /// The mixture ratio of the engine must lie between those of the burners.
  struct MixtureRatioNotBetweenBurners : public std::runtime_error
  {
    MixtureRatioNotBetweenBurners(
      const Field lean,
      const Field whole,
      const Field rich
      ):
      std::runtime_error{
        "cycle: the mixture ratio " + text(whole) +
        " is not between those of the burners, " + text(lean) + " and " +
        text(rich)},
      fuel_rich{lean},
      engine{whole},
      oxidizer_rich{rich}
    {}

    Field fuel_rich;
    Field engine;
    Field oxidizer_rich;
  };

  /// The burner takes more of a propellant than the engine has. What is left
  /// for the thrust chamber, over the flow of the engine.
  struct BurnerTakesTooMuch : public std::runtime_error
  {
    BurnerTakesTooMuch(const Field oxidizer, const Field fuel):
      std::runtime_error{
        "cycle: the burner leaves shares of " + text(oxidizer) +
        " oxidizer and " + text(fuel) + " fuel"},
      oxidizer_left{oxidizer},
      fuel_left{fuel}
    {}

    Field oxidizer_left;
    Field fuel_left;
  };

  /// No pressure ratio of the turbines lets them drive the pumps at this
  /// chamber pressure. `drive` is the shaft that gives out.
  struct PowerLimit : public std::runtime_error
  {
    PowerLimit(const Field wanted, const Field limit, const Drive which):
      std::runtime_error{
        "cycle: no balance at " + text(wanted) + " Pa, the turbine in " +
        name_of(which) + " gives out at " + text(limit) + " Pa"},
      chamber_pressure{wanted},
      highest{limit},
      drive{which}
    {}

    Field chamber_pressure;
    Field highest;
    Drive drive;
  };

  /// Full flow: whichever burner is taken to set the pressures behind the
  /// pumps, the balance then says that it is another one. There is no balance.
  struct NoConsistentDemand : public std::runtime_error
  {
    NoConsistentDemand():
      std::runtime_error{"cycle: no burner sets the pressures of the pumps"}
    {}
  };

  /// The heated fuel would be above the limit of the turbine.
  struct TurbineTemperatureLimit : public std::runtime_error
  {
    TurbineTemperatureLimit(const Field t, const Field allowed):
      std::runtime_error{
        "cycle: heated fuel at " + text(t) + " K, above " + text(allowed) +
        " K"},
      temperature{t},
      limit{allowed}
    {}

    Field temperature;
    Field limit;
  };

  /// Data end at `chamber_pressure`, below the power limit of the cycle.
  struct DataEndBelowLimit : public std::runtime_error
  {
    DataEndBelowLimit(const Field reached, std::exception_ptr reason):
      std::runtime_error{
        "cycle: the search ends at " + text(reached) + " Pa: " + text(reason)},
      chamber_pressure{reached},
      cause{std::move(reason)}
    {}

    Field chamber_pressure;
    std::exception_ptr cause;
  };

  /// The operation has no meaning for this cycle.
  struct NotForThisCycle : public std::runtime_error
  {
    explicit NotForThisCycle(const std::string& what):
      std::runtime_error{"cycle: not for this cycle: " + what},
      operation{what}
    {}

    std::string operation;
  };

  /// No constant heat capacity ratio gives the thrust of the real expansion.
  struct NoConstantHeatCapacityRatio : public std::runtime_error
  {
    NoConstantHeatCapacityRatio(const Field coefficient, const Field ratio):
      std::runtime_error{
        "cycle: no constant heat capacity ratio gives a vacuum thrust "
        "coefficient of " + text(coefficient) + " at an area ratio of " +
        text(ratio)},
      vacuum_thrust_coefficient{coefficient},
      area_ratio{ratio}
    {}

    Field vacuum_thrust_coefficient;
    Field area_ratio;
  };

  /// The iteration for a balance failed, and no part refused a state.
  struct Newton : public std::runtime_error
  {
    explicit Newton(std::exception_ptr reason):
      std::runtime_error{"cycle: " + text(reason)},
      error{std::move(reason)}
    {}

    std::exception_ptr error;
  };
};

/// What a calculation gave, or why it gave nothing.
template <typename Value>
struct Attempt
{
  std::optional<Value> value;
  std::exception_ptr failure;
};

/// Runs a calculation that a part of the engine may refuse. Every refusal is a
/// std::invalid_argument or a std::runtime_error; anything else passes.
template <typename Calculation>
auto attempt(Calculation&& calculation)
  -> Attempt<std::invoke_result_t<Calculation&>>
{
  try
  {
    return {calculation(), nullptr};
  }
  catch (const std::invalid_argument&)
  {
    return {std::nullopt, std::current_exception()};
  }
  catch (const std::runtime_error&)
  {
    return {std::nullopt, std::current_exception()};
  }
}

namespace Details
{

/// Several function objects as one, for std::visit.
template <typename... Functions>
struct Overloaded : Functions...
{
  using Functions::operator()...;
};

/// `value` if it is positive and finite.
template <std::floating_point Field>
Field positive(const char* const name, const Field value)
{
  if (!(value > static_cast<Field>(0)) || !std::isfinite(value))
  {
    throw typename CycleError<Field>::InvalidInput {name, value};
  }
  return value;
}

/// `value` if it is finite and not negative.
template <std::floating_point Field>
Field not_negative(const char* const name, const Field value)
{
  if (!(value >= static_cast<Field>(0)) || !std::isfinite(value))
  {
    throw typename CycleError<Field>::InvalidInput {name, value};
  }
  return value;
}

/// `value` if it lies in (0, 1].
template <std::floating_point Field>
Field fraction(const char* const name, const Field value)
{
  if (!(value > static_cast<Field>(0)) || !(value <= static_cast<Field>(1)))
  {
    throw typename CycleError<Field>::InvalidInput {name, value};
  }
  return value;
}

/// `value` if it is finite and above one.
template <std::floating_point Field>
Field above_one(const char* const name, const Field value)
{
  if (!(value > static_cast<Field>(1)) || !std::isfinite(value))
  {
    throw typename CycleError<Field>::InvalidInput {name, value};
  }
  return value;
}

} // namespace Details
} // namespace Cycle
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_CYCLE_ERROR_H
