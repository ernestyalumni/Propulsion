//------------------------------------------------------------------------------
/// \file PressurizedTank.h
/// \brief Mass and energy of the gas above a liquid that leaves the tank, with
///   heat to wall and liquid and vapor that condenses.
///
/// One mixed ullage of up to two gases, a foreign pressurant and the vapor of
/// the propellant, each as if it were alone in the volume. The liquid's surface
/// is in equilibrium with its vapor, and what crosses it is what its heat
/// balance requires.
///
/// Derivation: documents/derivations/PropellantFeedSystem.md, sections 3 and
/// 10.4; an equation number in parentheses is one of that note.
/// Rust twin: cosmos_propulsion::liquid_engine::feed_system::pressurized_tank.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_PRESSURIZED_TANK_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_PRESSURIZED_TANK_H

#include "Numerical/RootFinding/BracketedRoot.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/FeedSystemError.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/TankShape.h"
#include "Propulsion/LiquidRocketEngine/FeedSystem/UllageGas.h"
#include "Propulsion/LiquidRocketEngine/Propellants/FluidState.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <limits>
#include <optional>
#include <stdexcept>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace FeedSystem
{

/// Coefficients of the mixed-ullage model. They have to come from tests or from
/// a reduction of tests with such a model.
template <std::floating_point Field = double>
class UllageHeatTransfer
{
  public:

    /// \param gas_to_wall W/(m^2 K).
    /// \param gas_to_surface W/(m^2 K), without mass transfer.
    /// \param surface_to_liquid W/(m^2 K).
    /// \param wall_heat_capacity Per area, J/(m^2 K).
    /// \throws FeedSystemError<Field>::InvalidArgument.
    UllageHeatTransfer(
      const Field gas_to_wall,
      const Field gas_to_surface,
      const Field surface_to_liquid,
      const Field wall_heat_capacity
      ):
      gas_to_wall_{
        Details::not_negative("gas to wall coefficient", gas_to_wall)},
      gas_to_surface_{
        Details::not_negative("gas to surface coefficient", gas_to_surface)},
      surface_to_liquid_{
        Details::not_negative(
          "surface to liquid coefficient",
          surface_to_liquid)},
      wall_heat_capacity_{
        Details::positive("wall heat capacity", wall_heat_capacity)}
    {}

    /// The adiabatic tank.
    static UllageHeatTransfer none()
    {
      const Field zero {static_cast<Field>(0)};
      return UllageHeatTransfer {zero, zero, zero, static_cast<Field>(1)};
    }

    Field gas_to_wall() const
    {
      return gas_to_wall_;
    }

    Field gas_to_surface() const
    {
      return gas_to_surface_;
    }

    Field surface_to_liquid() const
    {
      return surface_to_liquid_;
    }

    Field wall_heat_capacity() const
    {
      return wall_heat_capacity_;
    }

  private:

    Field gas_to_wall_;
    Field gas_to_surface_;
    Field surface_to_liquid_;
    Field wall_heat_capacity_;
};

/// The bulk of the liquid, whose temperature and density stay.
template <std::floating_point Field = double>
class StoredLiquid
{
  public:

    /// \param temperature K.
    /// \param density kg/m^3.
    /// \param specific_enthalpy J/kg.
    /// \throws FeedSystemError<Field>::InvalidArgument.
    StoredLiquid(
      const Field temperature,
      const Field density,
      const Field specific_enthalpy
      ):
      temperature_{Details::positive("liquid temperature", temperature)},
      density_{Details::positive("liquid density", density)},
      specific_enthalpy_{
        Details::finite("liquid enthalpy", specific_enthalpy)}
    {}

    /// \param propellant A HelmholtzFluid or a CompressedLiquid.
    /// \throws What the propellant throws, WrongPhase if it is not liquid.
    template <typename Fluid>
    static StoredLiquid of(
      const Fluid& propellant,
      const Field temperature,
      const Field pressure)
    {
      const Propellants::FluidState<Field> state {
        propellant.state(temperature, pressure).require(
          Propellants::Phase::Liquid)};
      return StoredLiquid {
        state.temperature,
        state.density,
        state.specific_enthalpy};
    }

    Field temperature() const
    {
      return temperature_;
    }

    Field density() const
    {
      return density_;
    }

    Field specific_enthalpy() const
    {
      return specific_enthalpy_;
    }

  private:

    Field temperature_;
    Field density_;
    Field specific_enthalpy_;
};

/// What changes with time. The rates of these have the same form.
template <std::floating_point Field = double>
struct TankState
{
  Field gas_temperature; ///< K
  Field pressurant_mass; ///< Foreign gas, kg.
  Field vapor_mass; ///< Propellant in the ullage, kg.
  Field liquid_mass; ///< kg
  /// Heat in the dry wall above that at the temperature of the liquid, J.
  Field wall_excess_energy;
  /// Heat that the liquid took up, J.
  Field liquid_excess_energy;

  TankState add_scaled(const Field factor, const TankState& other) const
  {
    return TankState {
      gas_temperature + factor * other.gas_temperature,
      pressurant_mass + factor * other.pressurant_mass,
      vapor_mass + factor * other.vapor_mass,
      liquid_mass + factor * other.liquid_mass,
      wall_excess_energy + factor * other.wall_excess_energy,
      liquid_excess_energy + factor * other.liquid_excess_energy};
  }
};

enum class PressurantSpecies
{
  Foreign,
  PropellantVapor
};

template <std::floating_point Field = double>
struct PressurantFlow
{
  PressurantSpecies species;
  Field mass_flow; ///< kg/s
  Field specific_enthalpy; ///< J/kg
};

template <std::floating_point Field = double>
struct TankFlows
{
  Field liquid_outflow; ///< kg/s
  Field vent_outflow; ///< Of the mixed gas, kg/s.
  PressurantFlow<Field> pressurant;
};

/// What follows from the state alone.
template <std::floating_point Field = double>
struct TankCondition
{
  Field ullage_volume; ///< m^3
  Field liquid_level; ///< Above the lowest point, m.
  Field free_surface_area; ///< m^2
  Field dry_wall_area; ///< m^2
  Field pressure; ///< Pa
  Field vapor_pressure; ///< Partial pressure of the vapor, Pa.
  Field wall_temperature; ///< Of the dry wall, K.
  std::optional<GasState<Field>> pressurant;
  std::optional<GasState<Field>> vapor;
};

/// Heat and mass that leave the ullage.
template <std::floating_point Field = double>
struct UllageExchange
{
  Field surface_temperature; ///< K
  Field heat_to_wall; ///< W
  Field heat_to_surface; ///< Conducted from the gas at the surface, W.
  Field heat_to_liquid; ///< From the surface into the bulk, W.
  Field condensation; ///< Negative if liquid evaporates, kg/s.
  Field surface_vapor_enthalpy; ///< Saturated vapor at the surface, J/kg.
  Field surface_liquid_enthalpy; ///< Saturated liquid there, J/kg.
};

template <std::floating_point Field = double>
struct TankRates
{
  TankState<Field> state; ///< Each component per second.
  Field pressure_rate; ///< Pa/s
};

/// phi / (1 - exp(-phi)): heat conducted at a surface through which mass flows
/// toward it, over that without mass flow, (3.10a).
template <std::floating_point Field>
Field film_factor(const Field phi)
{
  const Field one {static_cast<Field>(1)};
  if (std::abs(phi) < static_cast<Field>(0.01))
  {
    const Field square {phi * phi};
    return one + phi * static_cast<Field>(1.0 / 2.0) +
      square * (static_cast<Field>(1.0 / 12.0) -
        square * static_cast<Field>(1.0 / 720.0));
  }
  return phi / -std::expm1(-phi);
}

/// The gases are held by reference and have to outlive the tank.
template <
  std::floating_point Field,
  UllageGas<Field> Pressurant,
  PropellantVapor<Field> Vapor>
class PressurizedTank
{
  public:

    PressurizedTank(
      const TankShape<Field>& shape,
      const StoredLiquid<Field>& liquid,
      const UllageHeatTransfer<Field>& heat_transfer,
      const Pressurant& pressurant,
      const Vapor& vapor
      ):
      shape_{shape},
      liquid_{liquid},
      heat_transfer_{heat_transfer},
      pressurant_{pressurant},
      vapor_{vapor}
    {}

    const TankShape<Field>& shape() const
    {
      return shape_;
    }

    const StoredLiquid<Field>& liquid() const
    {
      return liquid_;
    }

    const UllageHeatTransfer<Field>& heat_transfer() const
    {
      return heat_transfer_;
    }

    const Pressurant& pressurant() const
    {
      return pressurant_;
    }

    const Vapor& vapor() const
    {
      return vapor_;
    }

    /// A tank at rest, its dry wall as cold as the liquid.
    /// \param liquid_mass kg.
    /// \param gas_temperature K.
    /// \param pressure Of the ullage, Pa.
    /// \param vapor_pressure The part of it that is propellant vapor, Pa.
    /// \throws FeedSystemError<Field>::InvalidArgument, ::NoUllage, and what
    ///   the gases throw.
    TankState<Field> initial_state(
      const Field liquid_mass,
      const Field gas_temperature,
      const Field pressure,
      const Field vapor_pressure) const
    {
      const Field zero {static_cast<Field>(0)};
      Details::not_negative("liquid mass", liquid_mass);
      Details::positive("gas temperature", gas_temperature);
      Details::positive("ullage pressure", pressure);
      Details::not_negative("vapor pressure", vapor_pressure);
      if (vapor_pressure > pressure)
      {
        throw typename FeedSystemError<Field>::InvalidArgument {
          "vapor pressure",
          vapor_pressure};
      }
      const Field volume {ullage_volume(liquid_mass)};
      const Field foreign_pressure {pressure - vapor_pressure};
      return TankState<Field> {
        gas_temperature,
        foreign_pressure > zero ?
          volume * pressurant_.state_at_pressure(
            gas_temperature,
            foreign_pressure).density :
          zero,
        vapor_pressure > zero ?
          volume * vapor_.state_at_pressure(
            gas_temperature,
            vapor_pressure).density :
          zero,
        liquid_mass,
        zero,
        zero};
    }

    /// \throws FeedSystemError<Field>::TankEmpty, ::NoUllage,
    ///   ::InvalidArgument, ::VaporCondenses, and what the gases throw.
    TankCondition<Field> condition(const TankState<Field>& state) const
    {
      const Field zero {static_cast<Field>(0)};
      if (!(state.liquid_mass >= zero))
      {
        throw typename FeedSystemError<Field>::TankEmpty {};
      }
      Details::not_negative("pressurant mass", state.pressurant_mass);
      Details::not_negative("vapor mass", state.vapor_mass);
      const Field volume {ullage_volume(state.liquid_mass)};
      TankCondition<Field> result {};
      result.ullage_volume = volume;
      result.liquid_level =
        volume < static_cast<Field>(1.0 / 2.0) * shape_.capacity() ?
          shape_.level_under_gas(volume) :
          shape_.level_at_volume(state.liquid_mass / liquid_.density());
      result.free_surface_area = shape_.free_surface_area(result.liquid_level);
      result.dry_wall_area = std::max(
        zero,
        shape_.wall_area() - shape_.wetted_wall_area(result.liquid_level));
      if (state.pressurant_mass > zero)
      {
        result.pressurant = pressurant_.state_at_density(
          state.gas_temperature,
          state.pressurant_mass / volume);
        result.pressure += result.pressurant->pressure;
      }
      if (state.vapor_mass > zero)
      {
        result.vapor = vapor_.state_at_density(
          state.gas_temperature,
          state.vapor_mass / volume);
        result.vapor_pressure = result.vapor->pressure;
        result.pressure += result.vapor_pressure;
      }
      if (!result.pressurant && !result.vapor)
      {
        throw typename FeedSystemError<Field>::NoUllage {};
      }
      result.wall_temperature = liquid_.temperature() +
        (result.dry_wall_area > zero ?
          state.wall_excess_energy /
            (heat_transfer_.wall_heat_capacity() * result.dry_wall_area) :
          zero);
      return result;
    }

    /// (3.9) to (3.10b).
    /// \throws FeedSystemError<Field>::DidNotConverge and what the vapor
    ///   throws.
    UllageExchange<Field> exchange(
      const TankState<Field>& state,
      const TankCondition<Field>& condition) const
    {
      const Field zero {static_cast<Field>(0)};
      const Field surface {condition.free_surface_area};
      const Field gas_conductance {heat_transfer_.gas_to_surface() * surface};
      const Field liquid_conductance {
        heat_transfer_.surface_to_liquid() * surface};
      UllageExchange<Field> result {};
      result.heat_to_wall = heat_transfer_.gas_to_wall() *
        condition.dry_wall_area *
        (state.gas_temperature - condition.wall_temperature);
      if (!condition.vapor || (heat_transfer_.gas_to_surface() == zero &&
        heat_transfer_.surface_to_liquid() == zero))
      {
        result.surface_temperature = liquid_.temperature();
        result.heat_to_surface = gas_conductance *
          (state.gas_temperature - liquid_.temperature());
        result.heat_to_liquid = result.heat_to_surface;
        return result;
      }

      const Propellants::Saturation<Field> saturation {
        vapor_.saturation(condition.vapor_pressure)};
      const Field latent_heat {saturation.latent_heat()};
      const Field superheat {state.gas_temperature - saturation.temperature};
      const Field superheat_enthalpy {
        condition.vapor->specific_enthalpy -
        saturation.vapor.specific_enthalpy};
      result.surface_temperature = saturation.temperature;
      result.surface_vapor_enthalpy = saturation.vapor.specific_enthalpy;
      result.surface_liquid_enthalpy = saturation.liquid.specific_enthalpy;
      result.heat_to_liquid = liquid_conductance *
        (saturation.temperature - liquid_.temperature());
      if (gas_conductance == zero)
      {
        result.condensation = result.heat_to_liquid /
          (result.heat_to_liquid > zero ?
            latent_heat + superheat_enthalpy :
            latent_heat);
      }
      else
      {
        const Field heat_capacity {
          std::abs(superheat) < static_cast<Field>(shortest_superheat) *
            saturation.temperature ?
            saturation.vapor.isobaric_heat_capacity :
            superheat_enthalpy / superheat};
        const Field phi {flux_number(
          latent_heat / heat_capacity,
          superheat,
          result.heat_to_liquid / gas_conductance)};
        result.condensation = phi * gas_conductance / heat_capacity;
      }
      // What the surface does not get from the vapor comes from the gas, so
      // that its balance (3.10) closes to round-off.
      result.heat_to_surface =
        result.heat_to_liquid - result.condensation * latent_heat;
      return result;
    }

    /// (3.3) to (3.7), (3.11), (3.13).
    /// \throws FeedSystemError<Field>::InvalidArgument.
    TankRates<Field> rates(
      const TankState<Field>& state,
      const TankCondition<Field>& condition,
      const UllageExchange<Field>& exchange,
      const TankFlows<Field>& flows) const
    {
      const Field zero {static_cast<Field>(0)};
      const Field temperature {state.gas_temperature};
      const Field inflow {flows.pressurant.mass_flow};
      const bool foreign {
        flows.pressurant.species == PressurantSpecies::Foreign};
      const Field vented {
        flows.vent_outflow / (state.pressurant_mass + state.vapor_mass)};
      const Field volume_rate {
        (flows.liquid_outflow - exchange.condensation) / liquid_.density()};

      // Energy that comes with mass and heat, (3.4) without the last term.
      Field energy_rate {
        inflow * flows.pressurant.specific_enthalpy -
        exchange.condensation * exchange.surface_vapor_enthalpy -
        exchange.heat_to_wall - exchange.heat_to_surface};
      Field heat_capacity {zero};
      Field pressure_slope {zero};
      Field pressure_from_mass {zero};

      const auto add = [&](
        const GasState<Field>& gas,
        const Field mass,
        const Field mass_rate)
      {
        const Field thermal {temperature * gas.thermal_pressure_coefficient};
        energy_rate -= vented * mass * gas.specific_enthalpy;
        energy_rate -= (gas.specific_enthalpy - thermal) * mass_rate;
        energy_rate -= gas.density * thermal * volume_rate;
        heat_capacity += mass * gas.isochoric_heat_capacity;
        pressure_slope += gas.density * gas.thermal_pressure_coefficient;
        pressure_from_mass += gas.pressure_density_derivative *
          (mass_rate - gas.density * volume_rate) / condition.ullage_volume;
      };

      const Field pressurant_rate {
        (foreign ? inflow : zero) - vented * state.pressurant_mass};
      const Field vapor_rate {
        (foreign ? zero : inflow) - vented * state.vapor_mass -
        exchange.condensation};
      if (condition.pressurant || (foreign && inflow != zero))
      {
        add(
          condition.pressurant ?
            *condition.pressurant :
            pressurant_.state_at_density(temperature, zero),
          state.pressurant_mass,
          pressurant_rate);
      }
      if (condition.vapor || (!foreign && inflow != zero))
      {
        add(
          condition.vapor ?
            *condition.vapor :
            vapor_.state_at_density(temperature, zero),
          state.vapor_mass,
          vapor_rate);
      }
      const Field temperature_rate {energy_rate / heat_capacity};
      return TankRates<Field> {
        TankState<Field> {
          temperature_rate,
          pressurant_rate,
          vapor_rate,
          exchange.condensation - flows.liquid_outflow,
          exchange.heat_to_wall,
          exchange.heat_to_liquid + exchange.condensation *
            (exchange.surface_liquid_enthalpy - liquid_.specific_enthalpy())},
        pressure_slope * temperature_rate + pressure_from_mass};
    }

    /// The inflow with which the pressure changes at a wanted rate, not below
    /// zero, kg/s, (3.8). The mass flow in flows is not read.
    /// \param pressure_rate Pa/s.
    /// \throws as rates.
    Field pressurant_flow_for(
      const TankState<Field>& state,
      const TankCondition<Field>& condition,
      const UllageExchange<Field>& exchange,
      TankFlows<Field> flows,
      const Field pressure_rate) const
    {
      const Field zero {static_cast<Field>(0)};
      flows.pressurant.mass_flow = zero;
      const Field without {
        rates(state, condition, exchange, flows).pressure_rate};
      if (!(pressure_rate > without))
      {
        return zero;
      }
      flows.pressurant.mass_flow = static_cast<Field>(1);
      const Field per_unit {
        rates(state, condition, exchange, flows).pressure_rate - without};
      return (pressure_rate - without) / per_unit;
    }

    /// Of gas, wall and liquid, J: what (3.12) balances.
    Field energy(
      const TankState<Field>& state,
      const TankCondition<Field>& condition) const
    {
      Field total {state.wall_excess_energy + state.liquid_excess_energy +
        state.liquid_mass * (liquid_.specific_enthalpy() -
          condition.pressure / liquid_.density())};
      if (condition.pressurant)
      {
        total += state.pressurant_mass *
          condition.pressurant->specific_internal_energy;
      }
      if (condition.vapor)
      {
        total += state.vapor_mass * condition.vapor->specific_internal_energy;
      }
      return total;
    }

  private:

    /// Superheat over the surface temperature below which the mean heat
    /// capacity is that of saturated vapor. The quotient of two differences has
    /// lost its digits there.
    static constexpr double shortest_superheat {1.0e-3};

    /// How far the bounds of phi are moved apart, so that rounding cannot put
    /// the root outside.
    static constexpr double bracket_margin {1.0e-6};
    static constexpr int root_iterations {200};

    Field ullage_volume(const Field liquid_mass) const
    {
      const Field volume {
        shape_.capacity() - liquid_mass / liquid_.density()};
      if (!(volume > static_cast<Field>(0)))
      {
        throw typename FeedSystemError<Field>::NoUllage {};
      }
      return volume;
    }

    /// The root phi of latent phi + superheat B(phi) = heat, (3.10b), all in K.
    static Field flux_number(
      const Field latent,
      const Field superheat,
      const Field heat)
    {
      const Field one {static_cast<Field>(1)};
      const auto bound = [latent, superheat](const Field rest)
      {
        return rest / (rest > static_cast<Field>(0) ?
          latent + superheat :
          latent);
      };
      const Field first {bound(heat)};
      const Field second {bound(heat - superheat)};
      const Field upper {std::max(first, second)};
      const Field margin {
        static_cast<Field>(bracket_margin) * (one + std::abs(upper))};
      try
      {
        return Numerical::RootFinding::brent_root(
          [latent, superheat, heat](const Field phi)
          {
            return latent * phi + superheat * film_factor(phi) - heat;
          },
          std::min(first, second) - margin,
          upper + margin,
          std::numeric_limits<Field>::epsilon(),
          root_iterations);
      }
      catch (const std::invalid_argument&)
      {
        throw typename FeedSystemError<Field>::DidNotConverge {};
      }
      catch (const std::runtime_error&)
      {
        throw typename FeedSystemError<Field>::DidNotConverge {};
      }
    }

    TankShape<Field> shape_;
    StoredLiquid<Field> liquid_;
    UllageHeatTransfer<Field> heat_transfer_;
    const Pressurant& pressurant_;
    const Vapor& vapor_;
};

} // namespace FeedSystem
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_PRESSURIZED_TANK_H
