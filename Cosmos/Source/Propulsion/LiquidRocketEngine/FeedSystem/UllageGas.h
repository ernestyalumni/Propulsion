//------------------------------------------------------------------------------
/// \file UllageGas.h
/// \brief The gases above the liquid: a gas whose molecules take up room, and
///   the vapor of the propellant from its reference equation of state.
///
/// Derivation: documents/derivations/PropellantFeedSystem.md, sections 3.1 and
/// 10.3.
/// Rust twin: cosmos_propulsion::liquid_engine::feed_system::ullage_gas.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_ULLAGE_GAS_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_ULLAGE_GAS_H

#include "Propulsion/LiquidRocketEngine/FeedSystem/FeedSystemError.h"
#include "Propulsion/LiquidRocketEngine/Propellants/FluidState.h"

#include <cmath>
#include <concepts>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace FeedSystem
{

/// What the balances of an ullage or a bottle need to know of a gas.
template <std::floating_point Field = double>
struct GasState
{
  Field temperature; ///< K
  Field density; ///< kg/m^3
  Field pressure; ///< Pa
  Field specific_internal_energy; ///< J/kg
  Field specific_enthalpy; ///< J/kg
  Field isochoric_heat_capacity; ///< J/(kg K)
  /// Slope of the pressure with temperature at constant density, over the
  /// density: J/(kg K). The gas constant for a perfect gas, also at density
  /// zero.
  Field thermal_pressure_coefficient;
  /// Slope of the pressure with density at constant temperature, m^2/s^2.
  Field pressure_density_derivative;
};

template <typename Gas, typename Field>
concept UllageGas = std::floating_point<Field> &&
  requires(const Gas& gas, const Field x)
{
  /// Temperature, density.
  { gas.state_at_density(x, x) } -> std::same_as<GasState<Field>>;
  /// Temperature, pressure.
  { gas.state_at_pressure(x, x) } -> std::same_as<GasState<Field>>;
  /// Specific enthalpy, pressure.
  { gas.state_at_enthalpy(x, x) } -> std::same_as<GasState<Field>>;
};

/// A gas that can condense on its own liquid.
template <typename Vapor, typename Field>
concept PropellantVapor = UllageGas<Vapor, Field> &&
  requires(const Vapor& vapor, const Field x)
{
  /// Vapor pressure.
  { vapor.saturation(x) } -> std::same_as<Propellants::Saturation<Field>>;
};

/// p (1 / rho - beta) = R T with a constant heat capacity, (3.2).
template <std::floating_point Field = double>
class CovolumeGas
{
  public:

    /// \param gas_constant J/(kg K).
    /// \param isochoric_heat_capacity J/(kg K).
    /// \param covolume m^3/kg, zero for a perfect gas.
    /// \throws FeedSystemError<Field>::InvalidArgument.
    CovolumeGas(
      const Field gas_constant,
      const Field isochoric_heat_capacity,
      const Field covolume
      ):
      gas_constant_{Details::positive("gas constant", gas_constant)},
      isochoric_heat_capacity_{
        Details::positive("isochoric heat capacity", isochoric_heat_capacity)},
      covolume_{Details::not_negative("covolume", covolume)}
    {}

    /// The covolume is the second virial coefficient at 293.15 K, 11.865
    /// cm^3/mol (CoolProp 8.1.0). Against CoolProp the compressibility factor
    /// at 20 MPa is 0.2 percent high there and 0.2 percent low at 150 K.
    static CovolumeGas helium()
    {
      const Field molar_mass {static_cast<Field>(4.002602e-3)};
      const Field gas_constant {
        static_cast<Field>(8.31446261815324) / molar_mass};
      return CovolumeGas {
        gas_constant,
        static_cast<Field>(3.0 / 2.0) * gas_constant,
        static_cast<Field>(11.865e-6) / molar_mass};
    }

    Field gas_constant() const
    {
      return gas_constant_;
    }

    Field isochoric_heat_capacity() const
    {
      return isochoric_heat_capacity_;
    }

    Field covolume() const
    {
      return covolume_;
    }

    /// 1 + R / c_v.
    Field heat_capacity_ratio() const
    {
      return static_cast<Field>(1) + gas_constant_ / isochoric_heat_capacity_;
    }

    /// \param density From zero to below 1 / covolume.
    /// \throws FeedSystemError<Field>::InvalidArgument.
    GasState<Field> state_at_density(
      const Field temperature,
      const Field density) const
    {
      Details::positive("gas temperature", temperature);
      Details::not_negative("gas density", density);
      const Field free_volume {static_cast<Field>(1) - covolume_ * density};
      if (!(free_volume > static_cast<Field>(0)))
      {
        throw typename FeedSystemError<Field>::InvalidArgument {
          "gas density",
          density};
      }
      const Field thermal {gas_constant_ / free_volume};
      const Field pressure {density * thermal * temperature};
      const Field energy {isochoric_heat_capacity_ * temperature};
      return GasState<Field> {
        temperature,
        density,
        pressure,
        energy,
        energy + gas_constant_ * temperature + covolume_ * pressure,
        isochoric_heat_capacity_,
        thermal,
        thermal * temperature / free_volume};
    }

    /// \throws FeedSystemError<Field>::InvalidArgument.
    GasState<Field> state_at_pressure(
      const Field temperature,
      const Field pressure) const
    {
      Details::positive("gas temperature", temperature);
      Details::not_negative("gas pressure", pressure);
      return state_at_density(
        temperature,
        pressure / (gas_constant_ * temperature + covolume_ * pressure));
    }

    /// \throws FeedSystemError<Field>::InvalidArgument.
    GasState<Field> state_at_enthalpy(
      const Field specific_enthalpy,
      const Field pressure) const
    {
      Details::finite("gas enthalpy", specific_enthalpy);
      Details::not_negative("gas pressure", pressure);
      return state_at_pressure(
        (specific_enthalpy - covolume_ * pressure) /
          (isochoric_heat_capacity_ + gas_constant_),
        pressure);
    }

  private:

    Field gas_constant_;
    Field isochoric_heat_capacity_;
    Field covolume_;
};

/// How far a density may be from the one asked for, and how far above that of
/// saturated vapor, over the density. Chosen: above the errors with which the
/// fluid finds a density and its saturation line, below any error that matters.
inline constexpr double saturation_tolerance {1.0e-6};

/// The gas side of a propellant's reference equation of state. The fluid is
/// held by reference and has to outlive this object. In Rust the fluid itself
/// implements the traits.
template <std::floating_point Field, typename Fluid>
class FluidVapor
{
  public:

    explicit FluidVapor(const Fluid& fluid):
      fluid_{fluid}
    {}

    const Fluid& fluid() const
    {
      return fluid_;
    }

    /// Gas at a temperature and a density, at most that of saturated vapor.
    /// \throws FeedSystemError<Field>::InvalidArgument, ::VaporCondenses, and
    ///   what the fluid throws.
    GasState<Field> state_at_density(
      const Field temperature,
      const Field density) const
    {
      Details::positive("vapor temperature", temperature);
      Details::positive("vapor density", density);
      const Field tolerance {static_cast<Field>(saturation_tolerance)};
      const Field pressure {fluid_.residual().pressure(
        temperature,
        density / fluid_.molar_mass())};
      if (pressure > static_cast<Field>(0) && std::isfinite(pressure))
      {
        const Propellants::FluidState<Field> state {
          fluid_.state(temperature, pressure)};
        if (state.phase != Propellants::Phase::Liquid &&
          std::abs(state.density - density) <= tolerance * density)
        {
          return gas_state(state);
        }
      }
      if (temperature < fluid_.residual().critical_temperature())
      {
        const Propellants::FluidState<Field> saturated {
          fluid_.saturation_at_temperature(temperature).vapor};
        if (density <=
          saturated.density * (static_cast<Field>(1) + tolerance))
        {
          return gas_state(saturated);
        }
      }
      throw typename FeedSystemError<Field>::VaporCondenses {
        temperature,
        density};
    }

    GasState<Field> state_at_pressure(
      const Field temperature,
      const Field pressure) const
    {
      return gas_state(not_liquid(fluid_.state(temperature, pressure)));
    }

    GasState<Field> state_at_enthalpy(
      const Field specific_enthalpy,
      const Field pressure) const
    {
      return gas_state(not_liquid(fluid_.state_at_enthalpy(
        specific_enthalpy,
        pressure).single_phase()));
    }

    Propellants::Saturation<Field> saturation(const Field vapor_pressure) const
    {
      return fluid_.saturation_at_pressure(vapor_pressure);
    }

  private:

    static Propellants::FluidState<Field> not_liquid(
      const Propellants::FluidState<Field>& state)
    {
      if (state.phase == Propellants::Phase::Liquid)
      {
        throw typename FeedSystemError<Field>::VaporCondenses {
          state.temperature,
          state.density};
      }
      return state;
    }

    static GasState<Field> gas_state(const Propellants::FluidState<Field>& s)
    {
      return GasState<Field> {
        s.temperature,
        s.density,
        s.pressure,
        s.specific_internal_energy,
        s.specific_enthalpy,
        s.isochoric_heat_capacity,
        s.pressure_temperature_derivative / s.density,
        s.pressure_density_derivative};
    }

    const Fluid& fluid_;
};

/// The vapor of a propellant that has none, such as RP-1 below its boiling
/// point.
template <std::floating_point Field = double>
struct NoVapor
{
  using Error = typename FeedSystemError<Field>::NoVapor;

  GasState<Field> state_at_density(const Field, const Field) const
  {
    throw Error {};
  }

  GasState<Field> state_at_pressure(const Field, const Field) const
  {
    throw Error {};
  }

  GasState<Field> state_at_enthalpy(const Field, const Field) const
  {
    throw Error {};
  }

  Propellants::Saturation<Field> saturation(const Field) const
  {
    throw Error {};
  }
};

} // namespace FeedSystem
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_ULLAGE_GAS_H
