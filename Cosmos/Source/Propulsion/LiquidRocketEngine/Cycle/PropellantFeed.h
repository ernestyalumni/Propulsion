//------------------------------------------------------------------------------
/// \file PropellantFeed.h
/// \brief A propellant from the tank to the pump outlet.
///
/// Derivation: documents/derivations/EngineCycles.md, section 3; an equation
/// number in parentheses is one of that note.
/// Rust twin: cosmos_propulsion::liquid_engine::cycle::propellant_feed.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_PROPELLANT_FEED_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_PROPELLANT_FEED_H

#include "Propulsion/LiquidRocketEngine/Cycle/CycleError.h"
#include "Propulsion/LiquidRocketEngine/Propellants/FluidState.h"
#include "Propulsion/LiquidRocketEngine/Propellants/Propellant.h"
#include "Propulsion/LiquidRocketEngine/Propellants/PropellantError.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Reactants.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/SolutionStatus.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Species.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <optional>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cycle
{

/// The temperature at which the enthalpy of a propellant is zero and its heat
/// of formation is quoted, K.
inline constexpr double DATUM_TEMPERATURE {298.15};

/// A propellant whatever equation is behind it. It refers to the fluid, which
/// has to outlive it.
template <std::floating_point Field = double>
class PropellantReference
{
  public:

    template <Propellants::Propellant<Field> Fluid>
    explicit PropellantReference(const Fluid& fluid):
      fluid_{&fluid},
      state_{[](const void* const f, const Field t, const Field p)
        {
          return static_cast<const Fluid*>(f)->state(t, p);
        }},
      state_at_enthalpy_{[](const void* const f, const Field h, const Field p)
        {
          return static_cast<const Fluid*>(f)->state_at_enthalpy(h, p);
        }},
      isentropic_enthalpy_{[](const void* const f, const Field s, const Field p)
        {
          return static_cast<const Fluid*>(f)->isentropic_enthalpy(s, p);
        }}
    {}

    template <Propellants::Propellant<Field> Fluid>
    explicit PropellantReference(const Fluid&& fluid) = delete;

    Propellants::FluidState<Field> state(
      const Field temperature,
      const Field pressure) const
    {
      return state_(fluid_, temperature, pressure);
    }

    Propellants::EquilibriumState<Field> state_at_enthalpy(
      const Field specific_enthalpy,
      const Field pressure) const
    {
      return state_at_enthalpy_(fluid_, specific_enthalpy, pressure);
    }

    Field isentropic_enthalpy(
      const Field specific_entropy,
      const Field pressure) const
    {
      return isentropic_enthalpy_(fluid_, specific_entropy, pressure);
    }

  private:

    const void* fluid_;
    Propellants::FluidState<Field> (*state_)(const void*, Field, Field);
    Propellants::EquilibriumState<Field> (*state_at_enthalpy_)(
      const void*,
      Field,
      Field);
    Field (*isentropic_enthalpy_)(const void*, Field, Field);
};

/// A pump and what it does to a kilogram.
template <std::floating_point Field = double>
struct PumpDuty
{
  Field mass_flow; ///< kg/s
  Field inlet_pressure; ///< Pa
  Field outlet_pressure; ///< Pa
  Field isentropic_work; ///< work per mass without losses, J/kg
  Field specific_work; ///< shaft work per mass, J/kg

  /// No pump: the liquid passes at `pressure`, Pa.
  static PumpDuty idle(const Field mass_flow, const Field pressure)
  {
    const Field zero {static_cast<Field>(0)};
    return PumpDuty {mass_flow, pressure, pressure, zero, zero};
  }

  /// Taken from the shaft, W.
  Field power() const
  {
    return mass_flow * specific_work;
  }

  /// Pressure rise over the isentropic work, kg/m^3: the density that makes
  /// dp / rho the exact work. Zero without a rise.
  Field mean_density() const
  {
    const Field zero {static_cast<Field>(0)};
    return isentropic_work > zero ?
      (outlet_pressure - inlet_pressure) / isentropic_work :
      zero;
  }
};

namespace Details
{

/// Distance of the points from which a compression is continued past the end
/// of the data, as a share of the last pressure (note, section 13).
inline constexpr double continuation_spacing {0.1};

/// The enthalpy of an isentrope at a `pressure` above `end`, where the data
/// stop: the bulk modulus is continued linearly, Eq. (3.2). Volume, modulus and
/// its slope come from the cubic through the last four points of `enthalpy`,
/// because dh / dp = v on an isentrope.
template <std::floating_point Field, typename Enthalpy>
Field continued_enthalpy(
  const Enthalpy& enthalpy,
  const Field end,
  const Field pressure)
{
  const Field one {static_cast<Field>(1)};
  const Field two {static_cast<Field>(2)};
  const Field three {static_cast<Field>(3)};
  const Field step {end * static_cast<Field>(continuation_spacing)};
  const Field h0 {enthalpy(end)};
  const Field h1 {enthalpy(end - step)};
  const Field h2 {enthalpy(end - two * step)};
  const Field h3 {enthalpy(end - three * step)};
  // Backward differences of order one to three.
  const Field first {h0 - h1};
  const Field second {h0 - two * h1 + h2};
  const Field third {h0 - three * (h1 - h2) - h3};
  // dh / dp, d^2 h / dp^2 and d^3 h / dp^3 at the end.
  const Field volume {(first + second / two + third / three) / step};
  const Field slope {(second + third) / (step * step)};
  const Field curvature {third / (step * step * step)};
  const Field modulus {-volume / slope};
  const Field modulus_slope {volume * curvature / (slope * slope) - one};
  const Field stiffening {one + modulus_slope * (pressure - end) / modulus};
  return h0 + volume * modulus / (modulus_slope - one) *
    (std::pow(stiffening, one - one / modulus_slope) - one);
}

/// One kilogram of a pure ideal gas at a temperature in K. A table of this
/// species alone covers 298.15 K, where the full one has not begun.
template <std::floating_point Field>
Thermochemistry::PropellantStream<Field> ideal_gas(
  const Thermochemistry::Species species,
  const Field temperature)
{
  const Thermochemistry::Species only[] {species};
  const auto stream = Thermochemistry::PropellantStream<Field>::gas(
    Thermochemistry::ThermodynamicTable<Field>::with_species(only),
    species,
    temperature);
  if (!stream)
  {
    throw typename CycleError<Field>::Thermochemistry {
      "pure gas",
      Thermochemistry::SolutionStatus::TemperatureBelowRange};
  }
  return *stream;
}

/// The value of `calculation`, with the place added to what a propellant
/// refuses.
template <std::floating_point Field, typename Calculation>
auto at_place(const char* const place, Calculation&& calculation)
{
  auto result = attempt(calculation);
  if (!result.value)
  {
    throw typename CycleError<Field>::Propellant {place, result.failure};
  }
  return *result.value;
}

} // namespace Details

/// A propellant at rest in its tank.
template <std::floating_point Field = double>
class PropellantFeed
{
  public:

    using Stream = Thermochemistry::PropellantStream<Field>;

    /// \param datum The propellant where the enthalpy of `fluid` is zero, with
    ///   its heat of formation.
    /// \param species Names it in the table of gases if it is there.
    /// \param temperature K, in the tank.
    /// \param pressure Pa, in the tank.
    /// \throws CycleError<Field>::Propellant if the tank has no such state.
    PropellantFeed(
      const PropellantReference<Field>& fluid,
      const Stream& datum,
      const std::optional<Thermochemistry::Species> species,
      const Field temperature,
      const Field pressure
      ):
      fluid_{fluid},
      datum_{datum},
      species_{species},
      tank_{Details::at_place<Field>(
        "tank",
        [&fluid, temperature, pressure]()
        {
          return fluid.state(temperature, pressure);
        })},
      highest_pressure_{static_cast<Field>(0)}
    {}

    /// Oxygen, methane or hydrogen: the ideal gas at 298.15 K is the datum.
    static PropellantFeed of_species(
      const PropellantReference<Field>& fluid,
      const Thermochemistry::Species species,
      const Field temperature,
      const Field pressure)
    {
      return PropellantFeed {
        fluid,
        Details::ideal_gas(species, static_cast<Field>(DATUM_TEMPERATURE)),
        species,
        temperature,
        pressure};
    }

    /// Lets a pump go up to `highest_pressure`, Pa, where the data of the
    /// propellant end earlier. The compression is then continued with a bulk
    /// modulus that is linear in pressure.
    PropellantFeed continued_to(const Field highest_pressure) const
    {
      PropellantFeed longer {*this};
      longer.highest_pressure_ =
        Details::positive("highest pressure", highest_pressure);
      return longer;
    }

    const PropellantReference<Field>& fluid() const
    {
      return fluid_;
    }

    std::optional<Thermochemistry::Species> species() const
    {
      return species_;
    }

    /// The state in the tank.
    const Propellants::FluidState<Field>& tank() const
    {
      return tank_;
    }

    /// One kilogram at the datum.
    const Stream& datum() const
    {
      return datum_;
    }

    /// J/kg, heat of formation included.
    Field tank_enthalpy() const
    {
      return datum_.specific_enthalpy + tank_.specific_enthalpy;
    }

    /// One kilogram with the enthalpy `specific_enthalpy`, J/kg, heat of
    /// formation included.
    Stream stream_at(const Field specific_enthalpy) const
    {
      return datum_.with_added_enthalpy(
        specific_enthalpy - datum_.specific_enthalpy);
    }

    /// A pump from the tank to `outlet_pressure`, Pa.
    PumpDuty<Field> pump(
      const Field mass_flow,
      const Field outlet_pressure,
      const Field efficiency) const
    {
      return pump_from(tank_, mass_flow, outlet_pressure, efficiency);
    }

    /// A pump behind another, from the liquid that has `specific_enthalpy`,
    /// J/kg with the heat of formation, at `inlet_pressure`, Pa. It is idle if
    /// that pressure is enough already. The inlet must lie inside the data of
    /// the propellant; only the outlet may lie above them.
    PumpDuty<Field> second_pump(
      const Field specific_enthalpy,
      const Field inlet_pressure,
      const Field mass_flow,
      const Field outlet_pressure,
      const Field efficiency) const
    {
      if (!(outlet_pressure > inlet_pressure))
      {
        return PumpDuty<Field>::idle(mass_flow, inlet_pressure);
      }
      const Propellants::FluidState<Field> inlet {Details::at_place<Field>(
        "kick pump inlet",
        [this, specific_enthalpy, inlet_pressure]()
        {
          return fluid_.state_at_enthalpy(
            specific_enthalpy - datum_.specific_enthalpy,
            inlet_pressure).single_phase();
        })};
      return pump_from(inlet, mass_flow, outlet_pressure, efficiency);
    }

  private:

    /// Eq. (3.1).
    PumpDuty<Field> pump_from(
      const Propellants::FluidState<Field>& inlet,
      const Field mass_flow,
      const Field outlet_pressure,
      const Field efficiency) const
    {
      if (!(outlet_pressure >= inlet.pressure))
      {
        throw typename CycleError<Field>::InvalidInput {
          "pump outlet pressure",
          outlet_pressure};
      }
      if (outlet_pressure == inlet.pressure)
      {
        return PumpDuty<Field>::idle(mass_flow, outlet_pressure);
      }
      const Field isentropic_work {
        Details::at_place<Field>(
          "pump outlet",
          [this, &inlet, outlet_pressure]()
          {
            return isentropic_enthalpy(inlet.specific_entropy, outlet_pressure);
          }) -
        inlet.specific_enthalpy};
      return PumpDuty<Field> {
        mass_flow,
        inlet.pressure,
        outlet_pressure,
        isentropic_work,
        isentropic_work / efficiency};
    }

    /// The enthalpy at the end of an isentrope, J/kg on the scale of the fluid,
    /// continued past the data where that was asked for.
    Field isentropic_enthalpy(
      const Field specific_entropy,
      const Field pressure) const
    {
      using OutOfRange =
        typename Propellants::PropellantError<Field>::PressureOutOfRange;
      Field end {};
      try
      {
        return fluid_.isentropic_enthalpy(specific_entropy, pressure);
      }
      catch (const OutOfRange& error)
      {
        if (!(pressure <= highest_pressure_))
        {
          throw OutOfRange {
            pressure,
            std::max(error.highest, highest_pressure_)};
        }
        end = error.highest;
      }
      return Details::continued_enthalpy(
        [this, specific_entropy](const Field p)
        {
          return fluid_.isentropic_enthalpy(specific_entropy, p);
        },
        end,
        pressure);
    }

    PropellantReference<Field> fluid_;
    Stream datum_;
    std::optional<Thermochemistry::Species> species_;
    Propellants::FluidState<Field> tank_;
    Field highest_pressure_;
};

} // namespace Cycle
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_PROPELLANT_FEED_H
