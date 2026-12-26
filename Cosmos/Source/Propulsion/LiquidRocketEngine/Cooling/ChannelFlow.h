//------------------------------------------------------------------------------
/// \file ChannelFlow.h
/// \brief Friction and heat transfer of a coolant in a rough channel.
///
/// Derivation: documents/derivations/RegenerativeCooling.md, sections 8.1 and
/// 8.2. Friction: Churchill's equation as printed in arXiv:1907.11281, Eq. 6.
/// Heat transfer to methane: Denies, MSc thesis, TU Delft (2015), Eqs. 3.13 to
/// 3.15 and 3.17 to 3.19. Sutton 9e Eqs. 8-11 (p. 296), 8-24 (p. 318).
/// Rust twin: cosmos_propulsion::liquid_engine::cooling::channel_flow.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_CHANNEL_FLOW_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_CHANNEL_FLOW_H

#include "Propulsion/LiquidRocketEngine/Cooling/CoolingError.h"
#include "Propulsion/LiquidRocketEngine/Propellants/FluidState.h"
#include "Propulsion/LiquidRocketEngine/Propellants/Propellant.h"
#include "Propulsion/LiquidRocketEngine/Propellants/PropellantError.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <stdexcept>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cooling
{

/// The heat transfer correlations are for turbulent flow only.
inline constexpr double LOWEST_TURBULENT_REYNOLDS_NUMBER {1.0e4};

/// Rocketdyne's upper limit of the gain from curvature, NASA CR-159790 p. 32.
inline constexpr double LARGEST_CURVATURE_FACTOR {1.4};

/// Below this difference between wall and bulk, relative to the bulk
/// temperature, the mean heat capacity is that of the bulk. Chosen: the
/// difference of two enthalpies has lost ten digits there.
inline constexpr double SMALLEST_TEMPERATURE_DIFFERENCE {1.0e-6};

/// Nusselt number of fully developed turbulent flow, with bulk properties
/// unless said otherwise. Entrance effects are left out, which is hot by a few
/// percent near the inlet.
template <std::floating_point Field = double>
struct CoolantCorrelation
{
  enum class Form
  {
    DittusBoelter,
    Taylor,
    Bishop,
    Prescribed
  };

  Form form;
  /// W/(m^2 K), for Form::Prescribed only.
  Field prescribed_coefficient;

  /// 0.023 Re^0.8 Pr^0.4. For methane far above its critical point.
  static CoolantCorrelation dittus_boelter()
  {
    return {Form::DittusBoelter, static_cast<Field>(0)};
  }

  /// Times (T_b / T_w)^0.57. For methane above the critical pressure and below
  /// the critical temperature.
  static CoolantCorrelation taylor()
  {
    return {Form::Taylor, static_cast<Field>(0)};
  }

  /// 0.0069 Re^0.9 Pr^0.66 (rho_w / rho_b)^0.43 with the mean heat capacity
  /// between bulk and wall. For methane whose wall is above the critical
  /// temperature and whose bulk is below it.
  static CoolantCorrelation bishop()
  {
    return {Form::Bishop, static_cast<Field>(0)};
  }

  /// A coefficient from elsewhere, W/(m^2 K). Roughness does not change it.
  static CoolantCorrelation prescribed(const Field coefficient)
  {
    return {
      Form::Prescribed,
      positive("coolant-side coefficient", coefficient)};
  }
};

/// Darcy's friction factor f, Eq. (8.3), with dp/ds = f rho u^2 / (2 D), from
/// laminar to fully rough flow. `relative_roughness` is sand roughness over
/// hydraulic diameter.
template <std::floating_point Field>
Field churchill_friction_factor(
  const Field reynolds_number,
  const Field relative_roughness)
{
  const Field one {static_cast<Field>(1)};
  const Field eight {static_cast<Field>(8)};
  const Field twelve {static_cast<Field>(12)};
  const Field sixteen {static_cast<Field>(16)};
  const Field inner {
    std::pow(static_cast<Field>(7) / reynolds_number, static_cast<Field>(0.9)) +
    static_cast<Field>(0.27) * relative_roughness};
  const Field turbulent {std::pow(
    std::abs(static_cast<Field>(2.457) * std::log(one / inner)),
    sixteen)};
  const Field transition {
    std::pow(static_cast<Field>(37530) / reynolds_number, sixteen)};
  return eight * std::pow(
    std::pow(eight / reynolds_number, twelve) +
      std::pow(turbulent + transition, static_cast<Field>(-1.5)),
    one / twelve);
}

/// Gain of heat transfer by roughness, Eq. (8.1), from the ratio of friction
/// factors, rough over smooth. It is less than that ratio, because roughness
/// does not thin the viscous sublayer.
template <std::floating_point Field>
Field roughness_factor(
  const Field friction_ratio,
  const Field reynolds_number,
  const Field prandtl_number)
{
  const Field one {static_cast<Field>(1)};
  const Field sublayer {static_cast<Field>(1.5) *
    std::pow(prandtl_number, -one / static_cast<Field>(6)) *
    std::pow(reynolds_number, static_cast<Field>(-0.125))};
  return friction_ratio * (one + sublayer * (prandtl_number - one)) /
    (one + sublayer * (prandtl_number * friction_ratio - one));
}

/// Gain of heat transfer on the outer wall of a bend, Eq. (8.2),
/// [Re (D / 2 R)^2]^(1/20) between one and LARGEST_CURVATURE_FACTOR. Hydraulic
/// diameter and radius of the bend in m.
template <std::floating_point Field>
Field curvature_factor(
  const Field reynolds_number,
  const Field hydraulic_diameter,
  const Field bend_radius)
{
  const Field slenderness {
    hydraulic_diameter / (static_cast<Field>(2) * bend_radius)};
  return std::max(
    std::min(
      std::pow(
        reynolds_number * slenderness * slenderness,
        static_cast<Field>(0.05)),
      static_cast<Field>(LARGEST_CURVATURE_FACTOR)),
    static_cast<Field>(1));
}

/// The coolant at the pressure of the bulk and the temperature of the wall, or
/// at the highest temperature of its data if the wall is hotter.
template <std::floating_point Field, typename Fluid>
requires Propellants::Propellant<Fluid, Field>
Propellants::FluidState<Field> state_at_wall(
  const Fluid& coolant,
  const Field wall_temperature,
  const Field pressure)
{
  try
  {
    return coolant.state(wall_temperature, pressure);
  }
  catch (const typename Propellants::PropellantError<Field>::
    TemperatureOutOfRange& error)
  {
    if (!(wall_temperature > error.highest))
    {
      throw;
    }
    return coolant.state(error.highest, pressure);
  }
}

/// The coolant in one section of a channel.
template <std::floating_point Field = double>
struct ChannelFlow
{
  Propellants::FluidState<Field> bulk; ///< mean over the section
  Propellants::TransportProperties<Field> transport; ///< of the bulk
  Field mass_flux; ///< G, kg/(m^2 s)
  Field hydraulic_diameter; ///< four sections over the wetted perimeter, m
  Field reynolds_number; ///< of the bulk
  Field prandtl_number; ///< of the bulk
  Field friction_factor; ///< Darcy's, of the rough channel
  Field roughness_factor; ///< gain of heat transfer by roughness

  /// Mass flux in kg/(m^2 s), hydraulic diameter and sand roughness in m.
  /// Throws CoolantNotTurbulent if the flow is not turbulent.
  template <typename Fluid>
  requires Propellants::Propellant<Fluid, Field>
  ChannelFlow(
    const Fluid& coolant,
    const Propellants::FluidState<Field>& bulk_state,
    const Field mass_flux_of_channel,
    const Field diameter,
    const Field roughness
    ):
    bulk{bulk_state},
    transport{coolant.transport_properties(bulk_state)},
    mass_flux{positive("coolant mass flux", mass_flux_of_channel)},
    hydraulic_diameter{positive("hydraulic diameter", diameter)},
    reynolds_number{
      mass_flux * hydraulic_diameter / transport.dynamic_viscosity},
    prandtl_number{transport.prandtl_number(bulk.isobaric_heat_capacity)},
    friction_factor{},
    roughness_factor{}
  {
    not_negative("roughness", roughness);
    if (!(reynolds_number >=
      static_cast<Field>(LOWEST_TURBULENT_REYNOLDS_NUMBER)))
    {
      throw typename CoolingError<Field>::CoolantNotTurbulent {
        reynolds_number};
    }
    friction_factor = churchill_friction_factor(
      reynolds_number,
      roughness / hydraulic_diameter);
    const Field smooth {
      churchill_friction_factor(reynolds_number, static_cast<Field>(0))};
    roughness_factor = Cooling::roughness_factor(
      friction_factor / smooth,
      reynolds_number,
      prandtl_number);
  }

  /// G / rho, m/s.
  Field velocity() const
  {
    return mass_flux / bulk.density;
  }

  /// f G^2 / (2 rho D), the pressure gradient of friction, Pa/m.
  Field friction_gradient() const
  {
    return friction_factor * mass_flux * velocity() /
      (static_cast<Field>(2) * hydraulic_diameter);
  }

  /// h_c, W/(m^2 K), at a wall temperature in K, for a straight channel.
  ///
  /// Bishop's form needs the density and the enthalpy of the coolant at the
  /// wall. A wall hotter than the data of the coolant counts as having their
  /// highest temperature, which only a search for the solution may use.
  template <typename Fluid>
  requires Propellants::Propellant<Fluid, Field>
  Field coefficient(
    const Fluid& coolant,
    const CoolantCorrelation<Field>& correlation,
    const Field wall_temperature) const
  {
    using Form = typename CoolantCorrelation<Field>::Form;
    if (correlation.form == Form::Prescribed)
    {
      return correlation.prescribed_coefficient;
    }
    const auto power = [](const Field base, const double exponent)
    {
      return std::pow(base, static_cast<Field>(exponent));
    };
    Field nusselt_number {};
    if (correlation.form == Form::Bishop)
    {
      const Propellants::FluidState<Field> wall {
        state_at_wall(coolant, wall_temperature, bulk.pressure)};
      const Field difference {wall.temperature - bulk.temperature};
      const Field smallest {
        static_cast<Field>(SMALLEST_TEMPERATURE_DIFFERENCE) *
        bulk.temperature};
      const Field mean_heat_capacity {std::abs(difference) <= smallest ?
        bulk.isobaric_heat_capacity :
        (wall.specific_enthalpy - bulk.specific_enthalpy) / difference};
      nusselt_number = static_cast<Field>(0.0069) *
        power(reynolds_number, 0.9) *
        power(transport.prandtl_number(mean_heat_capacity), 0.66) *
        power(wall.density / bulk.density, 0.43);
    }
    else
    {
      nusselt_number = static_cast<Field>(0.023) *
        power(reynolds_number, 0.8) * power(prandtl_number, 0.4);
      if (correlation.form == Form::Taylor)
      {
        nusselt_number *= power(bulk.temperature / wall_temperature, 0.57);
      }
    }
    return nusselt_number * roughness_factor *
      transport.thermal_conductivity / hydraulic_diameter;
  }
};

/// Whether liquid coolant touches a wall, temperature in K, that is hotter
/// than its boiling point. The correlations are not made for that. Beyond the
/// last vapor pressure that the propellant knows, for most fluids just below
/// the critical one, that value counts.
template <std::floating_point Field, typename Fluid>
requires Propellants::Propellant<Fluid, Field>
bool wall_may_boil(
  const Fluid& coolant,
  const Propellants::FluidState<Field>& bulk,
  const Field wall_temperature)
{
  if (bulk.phase != Propellants::Phase::Liquid)
  {
    return false;
  }
  try
  {
    return coolant.vapor_pressure(wall_temperature) > bulk.pressure;
  }
  catch (const typename Propellants::PropellantError<Field>::
    TemperatureOutOfRange& error)
  {
    return wall_temperature > error.highest &&
      coolant.vapor_pressure(error.highest) > bulk.pressure;
  }
}

} // namespace Cooling
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_CHANNEL_FLOW_H
