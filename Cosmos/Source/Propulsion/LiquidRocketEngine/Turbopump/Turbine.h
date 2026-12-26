//------------------------------------------------------------------------------
/// \file Turbine.h
/// \brief A turbine of equal stages on one shaft: gas flow, torque, power and
///   exit temperature at any speed and any supply.
///
/// Derivation: documents/derivations/Turbopumps.md, section 8. Power: Sutton 9e
/// Eq. 10-18, Humble Eq. 5.26 (p. 212). Isentropic drop from total to static:
/// NASA SP-8110 Eq. 1b (p. 21). Spouting velocity: Humble Eq. 5.68 (p. 258).
/// The flow function and the critical pressure ratio come from
/// Propulsion/SolidRocketMotor.
/// Rust twin: cosmos_propulsion::liquid_engine::turbopump::turbine.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_TURBINE_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_TURBINE_H

#include "Propulsion/LiquidRocketEngine/Turbopump/Requirements.h"
#include "Propulsion/LiquidRocketEngine/Turbopump/TurbineStage.h"
#include "Propulsion/SolidRocketMotor/CombustionProducts.h"

#include <cmath>
#include <concepts>
#include <cstddef>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Turbopump
{

/// The gas that drives a turbine, calorically perfect.
template <std::floating_point Field = double>
class WorkingGas
{
  public:

    /// specific_gas_constant in J/(kg K). Throws std::invalid_argument unless
    /// it is positive and the ratio of specific heats is finite and above one.
    WorkingGas(
      const Field specific_gas_constant,
      const Field heat_capacity_ratio
      ):
      specific_gas_constant_{specific_gas_constant},
      heat_capacity_ratio_{heat_capacity_ratio}
    {
      require(
        is_positive_and_finite(specific_gas_constant),
        "the specific gas constant must be positive and finite");
      require(
        heat_capacity_ratio > static_cast<Field>(1) &&
          std::isfinite(heat_capacity_ratio),
        "the ratio of specific heats must be finite and above one");
    }

    Field specific_gas_constant() const
    {
      return specific_gas_constant_;
    }

    Field heat_capacity_ratio() const
    {
      return heat_capacity_ratio_;
    }

    /// c_p = gamma R_g / (gamma - 1), J/(kg K).
    Field specific_heat() const
    {
      return heat_capacity_ratio_ * specific_gas_constant_ /
        (heat_capacity_ratio_ - static_cast<Field>(1));
    }

    /// (gamma - 1) / gamma, the exponent of pressure in the temperature of an
    /// isentropic expansion.
    Field isentropic_exponent() const
    {
      return (heat_capacity_ratio_ - static_cast<Field>(1)) /
        heat_capacity_ratio_;
    }

    /// 1 - Pi^(-(gamma - 1) / gamma): the isentropic drop over c_p T_01. Zero
    /// without a pressure ratio.
    Field isentropic_drop_fraction(const Field pressure_ratio) const
    {
      const Field one {static_cast<Field>(1)};
      if (pressure_ratio <= one)
      {
        return static_cast<Field>(0);
      }
      return one - std::pow(pressure_ratio, -isentropic_exponent());
    }

    /// Delta h_s, J/kg, from total to static conditions.
    Field isentropic_enthalpy_drop(
      const Field inlet_temperature,
      const Field pressure_ratio) const
    {
      return specific_heat() * inlet_temperature *
        isentropic_drop_fraction(pressure_ratio);
    }

    /// C_0 = sqrt(2 Delta h_s), m/s.
    Field spouting_velocity(
      const Field inlet_temperature,
      const Field pressure_ratio) const
    {
      return std::sqrt(static_cast<Field>(2) *
        isentropic_enthalpy_drop(inlet_temperature, pressure_ratio));
    }

  private:

    Field specific_gas_constant_;
    Field heat_capacity_ratio_;
};

/// P = eta mdot Delta h_s, W. The pressure ratio is total to static.
template <std::floating_point Field>
Field turbine_power(
  const WorkingGas<Field>& gas,
  const Field mass_flow,
  const Field inlet_temperature,
  const Field pressure_ratio,
  const Field efficiency)
{
  return efficiency * mass_flow *
    gas.isentropic_enthalpy_drop(inlet_temperature, pressure_ratio);
}

/// The total-to-static pressure ratio that delivers a power, W. Throws
/// std::invalid_argument when the gas does not carry that power.
template <std::floating_point Field>
Field turbine_pressure_ratio(
  const WorkingGas<Field>& gas,
  const Field mass_flow,
  const Field inlet_temperature,
  const Field power,
  const Field efficiency)
{
  const Field one {static_cast<Field>(1)};
  const Field drop {power /
    (efficiency * mass_flow * gas.specific_heat() * inlet_temperature)};
  require(
    drop >= static_cast<Field>(0) && drop < one,
    "the gas does not carry this power at any pressure ratio");
  return std::pow(one - drop, -one / gas.isentropic_exponent());
}

/// kappa, the part of the blade work that reaches the shaft, from an efficiency
/// known at one velocity ratio U/C_0 of the whole turbine. Throws
/// std::invalid_argument when the velocity triangles cannot reach that
/// efficiency.
template <std::floating_point Field>
Field shaft_work_fraction(
  const TurbineStage<Field>& stage,
  const std::size_t stage_count,
  const Field velocity_ratio,
  const Field efficiency)
{
  require(stage_count >= 1, "a turbine needs a stage");
  require(
    is_positive_and_finite(velocity_ratio),
    "the velocity ratio must be positive and finite");
  require(
    is_positive_fraction(efficiency),
    "the efficiency must lie in (0, 1]");
  const Field diagram_efficiency {stage.diagram_efficiency(
    std::sqrt(static_cast<Field>(stage_count)) * velocity_ratio)};
  require(
    diagram_efficiency > static_cast<Field>(0),
    "the stage does no work at this velocity ratio");
  const Field fraction {efficiency / diagram_efficiency};
  require(
    fraction <= static_cast<Field>(1),
    "the velocity triangles do not reach this efficiency");
  return fraction;
}

/// What the turbine is connected to.
template <std::floating_point Field = double>
struct TurbineSupply
{
  Field inlet_pressure; ///< Pa, total
  Field inlet_temperature; ///< K, total
  Field outlet_pressure; ///< Pa, static

  /// Pi = p_01 / p_2, or one when the inlet pressure is not the greater.
  Field pressure_ratio() const
  {
    return inlet_pressure <= outlet_pressure ?
      static_cast<Field>(1) :
      inlet_pressure / outlet_pressure;
  }
};

/// Mass flow per effective nozzle area.
template <std::floating_point Field = double>
struct NozzleMassFlux
{
  Field value; ///< kg/(m^2 s)
  bool choked;
};

/// The flow that the first row of nozzles passes. Its share of the isentropic
/// drop is (1 - R) / N.
template <std::floating_point Field>
NozzleMassFlux<Field> nozzle_mass_flux(
  const WorkingGas<Field>& gas,
  const TurbineStage<Field>& stage,
  const std::size_t stage_count,
  const TurbineSupply<Field>& supply)
{
  const Field one {static_cast<Field>(1)};
  const Field two {static_cast<Field>(2)};
  const Field gamma {gas.heat_capacity_ratio()};
  const Field drop {
    (one - stage.degree_of_reaction()) / static_cast<Field>(stage_count) *
      gas.isentropic_drop_fraction(supply.pressure_ratio())};
  if (drop <= static_cast<Field>(0))
  {
    return NozzleMassFlux<Field>{static_cast<Field>(0), false};
  }
  const Field flux_unit {supply.inlet_pressure /
    std::sqrt(gas.specific_gas_constant() * supply.inlet_temperature)};
  const Field row_pressure_ratio {
    std::pow(one - drop, one / gas.isentropic_exponent())};
  if (row_pressure_ratio <= SolidRocketMotor::critical_pressure_ratio(gamma))
  {
    return NozzleMassFlux<Field>{
      flux_unit * SolidRocketMotor::flow_function(gamma),
      true};
  }
  // z^(2/gamma) - z^((gamma+1)/gamma) = z^(2/gamma) times the drop of the row.
  return NozzleMassFlux<Field>{
    flux_unit * std::sqrt(two * gamma / (gamma - one) *
      std::pow(row_pressure_ratio, two / gamma) * drop),
    false};
}

/// C_d A_t, m^2, of the first row of nozzles for a design flow. Throws
/// std::invalid_argument unless there is a stage, a positive flow and a
/// pressure ratio.
template <std::floating_point Field>
Field turbine_nozzle_area(
  const WorkingGas<Field>& gas,
  const TurbineStage<Field>& stage,
  const std::size_t stage_count,
  const Field mass_flow,
  const TurbineSupply<Field>& supply)
{
  require(stage_count >= 1, "a turbine needs a stage");
  require(
    is_positive_and_finite(mass_flow),
    "the mass flow must be positive and finite");
  const Field flux {nozzle_mass_flux(gas, stage, stage_count, supply).value};
  require(
    is_positive_and_finite(flux),
    "no gas flows without a pressure ratio");
  return mass_flow / flux;
}

template <std::floating_point Field = double>
struct TurbineState
{
  Field mass_flow; ///< kg/s
  Field spouting_velocity; ///< m/s, of the whole turbine
  Field torque; ///< N m; negative beyond runaway
  Field power; ///< W
  Field exit_temperature; ///< K, total
  Field efficiency; ///< shaft work over the isentropic drop, total to static
  bool choked; ///< the first row of nozzles
};

template <std::floating_point Field = double>
class Turbine
{
  public:

    /// mean_radius in m; effective_nozzle_area is C_d A_t of the first row in
    /// m^2. Throws std::invalid_argument unless there is a stage, radius and
    /// area are positive, and the shaft work fraction is in (0, 1].
    Turbine(
      const WorkingGas<Field>& gas,
      const TurbineStage<Field>& stage,
      const std::size_t stage_count,
      const Field mean_radius,
      const Field effective_nozzle_area,
      const Field shaft_work_fraction
      ):
      gas_{gas},
      stage_{stage},
      stage_count_{stage_count},
      mean_radius_{mean_radius},
      effective_nozzle_area_{effective_nozzle_area},
      shaft_work_fraction_{shaft_work_fraction}
    {
      require(stage_count >= 1, "a turbine needs a stage");
      require(
        is_positive_and_finite(mean_radius),
        "the mean radius must be positive and finite");
      require(
        is_positive_and_finite(effective_nozzle_area),
        "the effective nozzle area must be positive and finite");
      require(
        is_positive_fraction(shaft_work_fraction),
        "the shaft work fraction must lie in (0, 1]");
    }

    const WorkingGas<Field>& gas() const
    {
      return gas_;
    }

    const TurbineStage<Field>& stage() const
    {
      return stage_;
    }

    std::size_t stage_count() const
    {
      return stage_count_;
    }

    Field mean_radius() const
    {
      return mean_radius_;
    }

    Field effective_nozzle_area() const
    {
      return effective_nozzle_area_;
    }

    Field shaft_work_fraction() const
    {
      return shaft_work_fraction_;
    }

    /// kg/s. It does not depend on speed.
    Field mass_flow(const TurbineSupply<Field>& supply) const
    {
      return effective_nozzle_area_ *
        nozzle_mass_flux(gas_, stage_, stage_count_, supply).value;
    }

    /// The speed, rad/s, at which the torque is zero.
    Field runaway_speed(const TurbineSupply<Field>& supply) const
    {
      return stage_.runaway_velocity_ratio() *
        gas_.spouting_velocity(
          supply.inlet_temperature,
          supply.pressure_ratio()) /
        (std::sqrt(static_cast<Field>(stage_count_)) * mean_radius_);
    }

    /// The turbine at any speed >= 0. Every stage has the isentropic drop
    /// Delta h_s / N and does the work U Delta c_u, of which the shaft gets the
    /// share kappa.
    TurbineState<Field> state(
      const Field speed,
      const TurbineSupply<Field>& supply) const
    {
      const Field zero {static_cast<Field>(0)};
      const Field enthalpy_drop {gas_.isentropic_enthalpy_drop(
        supply.inlet_temperature,
        supply.pressure_ratio())};
      if (enthalpy_drop <= zero)
      {
        return TurbineState<Field>{
          zero, zero, zero, zero, supply.inlet_temperature, zero, false};
      }
      const NozzleMassFlux<Field> flux {
        nozzle_mass_flux(gas_, stage_, stage_count_, supply)};
      const Field mass_flow {effective_nozzle_area_ * flux.value};
      const Field stages {static_cast<Field>(stage_count_)};
      const Field spouting_velocity {
        std::sqrt(static_cast<Field>(2) * enthalpy_drop)};
      const Field blade_speed {speed * mean_radius_};
      // Torque over mass flow and radius, m/s, of all stages. Neither work per
      // mass nor torque needs a division by the flow or by the speed.
      const Field shaft_velocity_change {shaft_work_fraction_ * stages *
        stage_.tangential_velocity_change(
          spouting_velocity / std::sqrt(stages),
          blade_speed)};
      const Field specific_work {blade_speed * shaft_velocity_change};
      const Field torque {mass_flow * mean_radius_ * shaft_velocity_change};
      return TurbineState<Field>{
        mass_flow,
        spouting_velocity,
        torque,
        torque * speed,
        supply.inlet_temperature - specific_work / gas_.specific_heat(),
        specific_work / enthalpy_drop,
        flux.choked};
    }

  private:

    WorkingGas<Field> gas_;
    TurbineStage<Field> stage_;
    std::size_t stage_count_;
    Field mean_radius_;
    Field effective_nozzle_area_;
    Field shaft_work_fraction_;
};

} // namespace Turbopump
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_TURBOPUMP_TURBINE_H
