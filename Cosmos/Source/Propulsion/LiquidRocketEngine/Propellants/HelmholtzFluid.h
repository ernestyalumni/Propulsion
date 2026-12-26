//------------------------------------------------------------------------------
/// \file HelmholtzFluid.h
/// \brief A pure fluid: every state from one Helmholtz function, with the phase
///   that is stable.
///
/// a(T, rho) = a_ideal(T, rho) + R T A(T, rho). Pressure, energy, entropy, heat
/// capacities and the speed of sound are its derivatives, so they are
/// consistent with each other whatever equation of state supplies A.
///
/// Derivation: documents/derivations/CryogenicPropellantProperties.md, sections
/// 2 and 6 to 9. Rust twin:
/// cosmos_propulsion::liquid_engine::propellants::helmholtz_fluid.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_HELMHOLTZ_FLUID_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_HELMHOLTZ_FLUID_H

#include "Numerical/RootFinding/BracketedRoot.h"
#include "Propulsion/LiquidRocketEngine/Propellants/FluidState.h"
#include "Propulsion/LiquidRocketEngine/Propellants/IdealGas.h"
#include "Propulsion/LiquidRocketEngine/Propellants/MeltingLine.h"
#include "Propulsion/LiquidRocketEngine/Propellants/PropellantError.h"
#include "Propulsion/LiquidRocketEngine/Propellants/ResidualHelmholtz.h"
#include "Propulsion/LiquidRocketEngine/Propellants/Transport.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Propellants
{

template <std::floating_point Field, ResidualHelmholtz<Field> Residual>
class HelmholtzFluid
{
  public:

    /// \param molar_mass kg/mol.
    /// \param limits The lowest temperature is the triple point.
    /// \throws PropellantError<Field>::InvalidConstant, ::DidNotConverge if the
    ///   equation of state has no saturation line at the ends of the range.
    HelmholtzFluid(
      Residual residual,
      IdealGas<Field> ideal_gas,
      MeltingLine<Field> melting_line,
      const TransportCorrelation transport,
      const Field molar_mass,
      const FluidLimits<Field> limits
      ):
      residual_{std::move(residual)},
      ideal_gas_{std::move(ideal_gas)},
      melting_line_{std::move(melting_line)},
      transport_{transport},
      molar_mass_{molar_mass},
      limits_{limits},
      triple_pressure_{},
      warmest_{}
    {
      using Invalid = typename PropellantError<Field>::InvalidConstant;
      const Field zero {static_cast<Field>(0)};
      if (!(molar_mass > zero) || !std::isfinite(molar_mass))
      {
        throw Invalid {"molar mass", molar_mass};
      }
      const Field critical {residual_.critical_temperature()};
      const Field warmest {critical * saturation_limit<Field>()};
      if (!(limits.lowest_temperature > zero) ||
        !(limits.lowest_temperature < warmest))
      {
        throw Invalid {"lowest temperature", limits.lowest_temperature};
      }
      if (!(limits.highest_temperature > critical) ||
        !std::isfinite(limits.highest_temperature))
      {
        throw Invalid {"highest temperature", limits.highest_temperature};
      }
      if (!(limits.highest_pressure > zero) ||
        !std::isfinite(limits.highest_pressure))
      {
        throw Invalid {"highest pressure", limits.highest_pressure};
      }
      triple_pressure_ = saturated(limits.lowest_temperature).pressure;
      warmest_ = saturated(warmest);
    }

    const Residual& residual() const
    {
      return residual_;
    }

    const IdealGas<Field>& ideal_gas() const
    {
      return ideal_gas_;
    }

    /// kg/mol.
    Field molar_mass() const
    {
      return molar_mass_;
    }

    FluidLimits<Field> limits() const
    {
      return limits_;
    }

    /// Pa.
    Field melting_pressure(const Field temperature) const
    {
      return melting_line_.pressure(temperature);
    }

    /// The stable state at a temperature and a pressure (note 7).
    /// \throws PropellantError<Field>: InvalidArgument, TemperatureOutOfRange,
    ///   PressureOutOfRange, Solid, NearCriticalPoint.
    FluidState<Field> state(const Field temperature, const Field pressure) const
    {
      check_temperature(temperature, limits_.highest_temperature);
      check_pressure(pressure);
      check_liquid(temperature, pressure);
      const Field critical {residual_.critical_temperature()};
      if (temperature >= critical)
      {
        return state_in_phase(temperature, pressure, Phase::Supercritical);
      }
      if (pressure >= residual_.critical_pressure())
      {
        return state_in_phase(temperature, pressure, Phase::Liquid);
      }
      if (temperature > warmest_.temperature)
      {
        if (pressure > warmest_.pressure)
        {
          throw typename Error::NearCriticalPoint {temperature, pressure};
        }
        return state_in_phase(temperature, pressure, Phase::Vapor);
      }
      const SaturatedDensities line {saturated(temperature)};
      return pressure >= line.pressure ?
        state_at_density(
          Phase::Liquid,
          temperature,
          pressure,
          liquid_density(temperature, pressure, line.liquid)) :
        state_at_density(
          Phase::Vapor,
          temperature,
          pressure,
          vapor_density(temperature, pressure, line.vapor));
    }

    /// Liquid and vapor in equilibrium.
    /// \param temperature From the triple point to saturation_limit() times the
    ///   critical temperature.
    Saturation<Field> saturation_at_temperature(const Field temperature) const
    {
      check_temperature(temperature, warmest_.temperature);
      return saturation(saturated(temperature));
    }

    /// Liquid and vapor in equilibrium.
    /// \throws PropellantError<Field>::InvalidArgument below the triple point
    ///   or from the critical pressure upward, ::NearCriticalPoint just below
    ///   that.
    Saturation<Field> saturation_at_pressure(const Field pressure) const
    {
      if (!(pressure >= triple_pressure_) ||
        !(pressure < residual_.critical_pressure()))
      {
        throw typename Error::InvalidArgument {"saturation pressure", pressure};
      }
      if (pressure > warmest_.pressure)
      {
        throw typename Error::NearCriticalPoint {
          warmest_.temperature,
          pressure};
      }
      return saturation(saturated(boiling_temperature(pressure)));
    }

    /// The state at an enthalpy in J/kg and a pressure (note 9).
    EquilibriumState<Field> state_at_enthalpy(
      const Field specific_enthalpy,
      const Field pressure) const
    {
      return checked(find(
        specific_enthalpy,
        pressure,
        &FluidState<Field>::specific_enthalpy));
    }

    /// The state at an entropy in J/(kg K) and a pressure (note 9).
    EquilibriumState<Field> state_at_entropy(
      const Field specific_entropy,
      const Field pressure) const
    {
      return checked(find(
        specific_entropy,
        pressure,
        &FluidState<Field>::specific_entropy));
    }

    /// h(s, p) in J/kg, for the end point of an ideal compression. The liquid
    /// is continued below its melting line, because this point is a number in a
    /// formula and not a state that anything passes through (notes 8 and 10).
    Field isentropic_enthalpy(
      const Field specific_entropy,
      const Field pressure) const
    {
      return find(
        specific_entropy,
        pressure,
        &FluidState<Field>::specific_entropy).specific_enthalpy();
    }

    /// The pressure at which liquid of this temperature boils, Pa.
    Field vapor_pressure(const Field temperature) const
    {
      check_temperature(temperature, warmest_.temperature);
      return saturated(temperature).pressure;
    }

    /// Viscosity and conductivity of a state of this fluid (note 12).
    TransportProperties<Field> transport_properties(
      const FluidState<Field>& state) const
    {
      return Propellants::transport_properties(
        transport_,
        residual_,
        ideal_gas_,
        molar_mass_,
        state);
    }

  private:

    using Error = PropellantError<Field>;

    /// Factor by which a bracket of the density grows in a gas and in a liquid.
    static constexpr double gas_bracket_factor {1.25};
    static constexpr double liquid_bracket_factor {1.1};
    static constexpr int bracket_steps {400};
    static constexpr int root_iterations {400};

    /// Tolerance of a temperature over the highest one.
    static constexpr double temperature_tolerance {1.0e-12};

    /// How far the enthalpy of a state that was found may be from the one asked
    /// for, over R T, and the entropy over R: the first number, or the second
    /// times the machine epsilon. Rounding stays below it even where c_p is
    /// 1e4 R. Only a jump between two phases exceeds it (note 9).
    static constexpr double inversion_tolerance {1.0e-4};
    static constexpr double inversion_rounding {1.0e4};

    /// A point of the saturation line: K, Pa, mol/m^3.
    struct SaturatedDensities
    {
      Field temperature;
      Field pressure;
      Field liquid;
      Field vapor;
    };

    SaturatedDensities saturated(const Field temperature) const
    {
      const auto [liquid, vapor] =
        residual_.saturated_molar_densities(temperature);
      // From the vapor: in a cold liquid 1 + D A is 1e-6 and its rounding error
      // would take six digits.
      return SaturatedDensities {
        temperature,
        residual_.pressure(temperature, vapor),
        liquid,
        vapor};
    }

    Saturation<Field> saturation(const SaturatedDensities& line) const
    {
      return Saturation<Field> {
        line.temperature,
        line.pressure,
        state_at_density(
          Phase::Liquid,
          line.temperature,
          line.pressure,
          line.liquid),
        state_at_density(
          Phase::Vapor,
          line.temperature,
          line.pressure,
          line.vapor)};
    }

    /// T_sat(p) for a pressure between those of the triple point and of the
    /// warmest saturation.
    Field boiling_temperature(const Field pressure) const
    {
      if (pressure == warmest_.pressure)
      {
        return warmest_.temperature;
      }
      return solve(
        [this, pressure](const Field temperature)
        {
          return std::log(saturated(temperature).pressure / pressure);
        },
        limits_.lowest_temperature,
        warmest_.temperature,
        highest_error());
    }

    Field highest_error() const
    {
      return static_cast<Field>(temperature_tolerance) *
        limits_.highest_temperature;
    }

    template <typename Function>
    static Field solve(
      Function&& function,
      const Field lower,
      const Field upper,
      const Field tolerance)
    {
      try
      {
        return Numerical::RootFinding::brent_root<Field>(
          function,
          lower,
          upper,
          tolerance,
          root_iterations);
      }
      catch (const typename Numerical::RootFinding::BracketedRootError<Field>
        ::NotBracketed& error)
      {
        throw typename Error::DidNotConverge {error.what()};
      }
      catch (const typename Numerical::RootFinding::BracketedRootError<Field>
        ::NotANumber& error)
      {
        throw typename Error::DidNotConverge {error.what()};
      }
      catch (const typename Numerical::RootFinding::BracketedRootError<Field>
        ::DidNotConverge& error)
      {
        throw typename Error::DidNotConverge {error.what()};
      }
    }

    void check_temperature(const Field temperature, const Field highest) const
    {
      if (!(temperature >= limits_.lowest_temperature) ||
        !(temperature <= highest))
      {
        throw typename Error::TemperatureOutOfRange {
          temperature,
          limits_.lowest_temperature,
          highest};
      }
    }

    void check_pressure(const Field pressure) const
    {
      if (!(pressure > static_cast<Field>(0)))
      {
        throw typename Error::InvalidArgument {"pressure", pressure};
      }
      if (pressure > limits_.highest_pressure)
      {
        throw typename Error::PressureOutOfRange {
          pressure,
          limits_.highest_pressure};
      }
    }

    /// \throws PropellantError<Field>::Solid above the melting line.
    void check_liquid(const Field temperature, const Field pressure) const
    {
      const Field melting {melting_line_.pressure(temperature)};
      if (pressure > melting)
      {
        throw typename Error::Solid {temperature, pressure, melting};
      }
    }

    EquilibriumState<Field> checked(const EquilibriumState<Field>& state) const
    {
      check_liquid(state.temperature(), state.pressure());
      return state;
    }

    /// All properties at a density (note 2). The pressure is that asked for.
    FluidState<Field> state_at_density(
      const Phase phase,
      const Field temperature,
      const Field pressure,
      const Field molar_density) const
    {
      const Field one {static_cast<Field>(1)};
      const ResidualProducts<Field> a {
        residual_.products(temperature, molar_density)};
      const Field gas_constant {residual_.gas_constant() / molar_mass_};
      const Field thermal {gas_constant * temperature};
      const Field density {molar_density * molar_mass_};
      const Field density_slope {thermal * a.pressure_density_slope()};
      if (!(density_slope > static_cast<Field>(0)))
      {
        throw typename Error::NearCriticalPoint {temperature, pressure};
      }
      const Field temperature_slope {
        density * gas_constant * a.pressure_temperature_slope()};
      const Field ideal_enthalpy {
        gas_constant * ideal_gas_.enthalpy(temperature)};
      const Field isochoric {
        gas_constant * (ideal_gas_.heat_capacity(temperature) - one -
          a.temperature_temperature)};
      const Field isobaric {
        isochoric + temperature * temperature_slope * temperature_slope /
          (density * density * density_slope)};
      const Field entropy {
        gas_constant * (ideal_gas_.entropy(temperature) -
          std::log(
            molar_density * residual_.gas_constant() * temperature /
              static_cast<Field>(datum_pressure)) +
          a.temperature - a.value)};
      return FluidState<Field> {
        phase,
        temperature,
        pressure,
        density,
        ideal_enthalpy + thermal * (a.temperature - one),
        ideal_enthalpy + thermal * (a.temperature + a.density),
        entropy,
        isochoric,
        isobaric,
        std::sqrt(isobaric / isochoric * density_slope),
        density_slope,
        temperature_slope};
    }

    /// The state in a phase that is prescribed, so that rounding at the
    /// saturation temperature cannot flip it.
    FluidState<Field> state_in_phase(
      const Field temperature,
      const Field pressure,
      const Phase phase) const
    {
      Field density {};
      switch (phase)
      {
        case Phase::Supercritical:
          density = supercritical_density(temperature, pressure);
          break;
        case Phase::Liquid:
          density = liquid_density(
            temperature,
            pressure,
            pressure >= residual_.critical_pressure() ?
              residual_.dense_side_molar_density(temperature) :
              saturated(temperature).liquid);
          break;
        case Phase::Vapor:
          density = vapor_density(
            temperature,
            pressure,
            temperature > warmest_.temperature ?
              warmest_.vapor :
              saturated(temperature).vapor);
          break;
      }
      return state_at_density(phase, temperature, pressure, density);
    }

    /// A larger density, short of the one where the pressure is infinite.
    Field raised(const Field density, const double factor) const
    {
      const Field two {static_cast<Field>(2)};
      return std::min(
        static_cast<Field>(factor) * density,
        (density + residual_.highest_molar_density()) / two);
    }

    [[noreturn]] static void no_bracket()
    {
      throw typename Error::DidNotConverge {"no bracket of the density"};
    }

    Field density_between(
      const Field temperature,
      const Field pressure,
      const Field lower,
      const Field upper) const
    {
      return solve(
        [this, temperature, pressure](const Field density)
        {
          return residual_.pressure(temperature, density) - pressure;
        },
        lower,
        upper,
        static_cast<Field>(0));
    }

    Field supercritical_density(
      const Field temperature,
      const Field pressure) const
    {
      const Field start {std::min(
        pressure / (residual_.gas_constant() * temperature),
        residual_.dense_side_molar_density(residual_.critical_temperature()))};
      Field lower {start};
      Field upper {start};
      if (residual_.pressure(temperature, start) > pressure)
      {
        for (int i {0}; residual_.pressure(temperature, lower) > pressure; ++i)
        {
          if (i >= bracket_steps)
          {
            no_bracket();
          }
          upper = lower;
          lower /= static_cast<Field>(gas_bracket_factor);
        }
      }
      else
      {
        for (int i {0}; residual_.pressure(temperature, upper) < pressure; ++i)
        {
          if (i >= bracket_steps)
          {
            no_bracket();
          }
          lower = upper;
          upper = raised(upper, gas_bracket_factor);
        }
      }
      return lower == upper ?
        lower :
        density_between(temperature, pressure, lower, upper);
    }

    /// \param lowest A density where the pressure is not above that asked for.
    Field liquid_density(
      const Field temperature,
      const Field pressure,
      const Field lowest) const
    {
      // At saturation rounding may put the pressure on the other side.
      if (!(residual_.pressure(temperature, lowest) < pressure))
      {
        return lowest;
      }
      Field lower {lowest};
      Field upper {raised(lowest, liquid_bracket_factor)};
      for (int i {0}; residual_.pressure(temperature, upper) < pressure; ++i)
      {
        if (i >= bracket_steps)
        {
          no_bracket();
        }
        lower = upper;
        upper = raised(upper, liquid_bracket_factor);
      }
      return density_between(temperature, pressure, lower, upper);
    }

    /// \param highest A density where the pressure is not below that asked for.
    Field vapor_density(
      const Field temperature,
      const Field pressure,
      const Field highest) const
    {
      if (!(residual_.pressure(temperature, highest) > pressure))
      {
        return highest;
      }
      Field lower {std::min(
        pressure / (residual_.gas_constant() * temperature),
        highest)};
      Field upper {highest};
      for (int i {0}; residual_.pressure(temperature, lower) > pressure; ++i)
      {
        if (i >= bracket_steps)
        {
          no_bracket();
        }
        upper = lower;
        lower /= static_cast<Field>(gas_bracket_factor);
      }
      return density_between(temperature, pressure, lower, upper);
    }

    /// The state in which a property that grows with temperature at constant
    /// pressure, the enthalpy or the entropy, has a value (note 9).
    EquilibriumState<Field> find(
      const Field target,
      const Field pressure,
      Field FluidState<Field>::* const property) const
    {
      check_pressure(pressure);
      const Field critical_temperature {residual_.critical_temperature()};
      const Field critical_pressure {residual_.critical_pressure()};
      const Field coldest {limits_.lowest_temperature};
      const Field hottest {limits_.highest_temperature};
      const Phase cold {
        pressure > triple_pressure_ ? Phase::Liquid : Phase::Vapor};

      const auto at = [this, pressure, property](
        const Field temperature,
        const Phase phase)
      {
        return state_in_phase(temperature, pressure, phase).*property;
      };
      const Field lowest {at(coldest, cold)};
      const Field highest {at(hottest, Phase::Supercritical)};
      if (!(target >= lowest) || !(target <= highest))
      {
        throw typename Error::OutOfReach {target, lowest, highest};
      }

      // below: the phase under the critical temperature.
      const auto search = [&](
        const Field from,
        const Field to,
        const Phase below)
      {
        const auto phase_at = [critical_temperature, below](const Field t)
        {
          return t >= critical_temperature ? Phase::Supercritical : below;
        };
        const Field temperature {solve(
          [&](const Field t)
          {
            return at(t, phase_at(t)) - target;
          },
          from,
          to,
          highest_error())};
        const FluidState<Field> state {
          state_in_phase(temperature, pressure, phase_at(temperature))};
        // Between the published critical point and the one of the equation the
        // isobar still jumps, and the search ends at the jump.
        const Field gas_constant {residual_.gas_constant() / molar_mass_};
        const Field unit {
          property == &FluidState<Field>::specific_enthalpy ?
            gas_constant * temperature :
            gas_constant};
        const Field tolerance {std::max(
          static_cast<Field>(inversion_tolerance),
          static_cast<Field>(inversion_rounding) *
            std::numeric_limits<Field>::epsilon())};
        if (!(std::abs(state.*property - target) <= tolerance * unit))
        {
          throw typename Error::NearCriticalPoint {temperature, pressure};
        }
        return EquilibriumState<Field> {state};
      };

      if (pressure >= critical_pressure || pressure <= triple_pressure_)
      {
        return search(coldest, hottest, cold);
      }
      if (pressure > warmest_.pressure)
      {
        const Field limit {warmest_.temperature};
        if (target <= at(limit, Phase::Liquid))
        {
          return search(coldest, limit, Phase::Liquid);
        }
        if (target >= at(critical_temperature, Phase::Supercritical))
        {
          return search(critical_temperature, hottest, Phase::Supercritical);
        }
        throw typename Error::NearCriticalPoint {
          critical_temperature,
          pressure};
      }
      const Saturation<Field> boiling {
        saturation(saturated(boiling_temperature(pressure)))};
      const Field liquid {boiling.liquid.*property};
      const Field vapor {boiling.vapor.*property};
      if (target < liquid)
      {
        return search(coldest, boiling.temperature, Phase::Liquid);
      }
      if (target > vapor)
      {
        return search(boiling.temperature, hottest, Phase::Vapor);
      }
      return EquilibriumState<Field> {
        boiling,
        (target - liquid) / (vapor - liquid)};
    }

    Residual residual_;
    IdealGas<Field> ideal_gas_;
    MeltingLine<Field> melting_line_;
    TransportCorrelation transport_;
    Field molar_mass_;
    FluidLimits<Field> limits_;
    /// Pa, at the lowest temperature.
    Field triple_pressure_;
    /// The end of the saturation line, at saturation_limit() times T_c.
    SaturatedDensities warmest_;
};

} // namespace Propellants
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_HELMHOLTZ_FLUID_H
