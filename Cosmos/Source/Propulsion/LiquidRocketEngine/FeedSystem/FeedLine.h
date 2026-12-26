//------------------------------------------------------------------------------
/// \file FeedLine.h
/// \brief The line from the tank to the pump in slow flow: friction, fittings,
///   the weight of the column in the accelerating vehicle, and the suction head
///   that is left.
///
/// Derivation: documents/derivations/PropellantFeedSystem.md, section 5.
/// Rust twin: cosmos_propulsion::liquid_engine::feed_system::feed_line.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_FEED_LINE_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_FEED_LINE_H

#include "Propulsion/LiquidRocketEngine/FeedSystem/FeedSystemError.h"
#include "Propulsion/LiquidRocketEngine/Propellants/FluidState.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <numbers>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace FeedSystem
{

/// m/s^2, by definition; turns a pressure into a suction head.
inline constexpr double standard_gravity {9.80665};

/// Darcy's friction factor in every regime, Churchill's expression (5.2). The
/// powers are taken of ratios, so that single precision can hold them.
/// \param reynolds_number Above zero.
/// \param relative_roughness Roughness over diameter, from zero to below one.
/// \throws FeedSystemError<Field>::InvalidArgument.
template <std::floating_point Field>
Field darcy_friction_factor(
  const Field reynolds_number,
  const Field relative_roughness)
{
  const Field one {static_cast<Field>(1)};
  const Field eight {static_cast<Field>(8)};
  Details::positive("Reynolds number", reynolds_number);
  Details::not_negative("relative roughness", relative_roughness);
  if (!(relative_roughness < one))
  {
    throw typename FeedSystemError<Field>::InvalidArgument {
      "relative roughness",
      relative_roughness};
  }
  if (reynolds_number < one)
  {
    // The other terms are below 1e-90 of this one.
    return eight * eight / reynolds_number;
  }
  const Field turbulent {std::abs(static_cast<Field>(2.457) * std::log(
    std::pow(static_cast<Field>(7) / reynolds_number, static_cast<Field>(0.9)) +
    static_cast<Field>(0.27) * relative_roughness))};
  const Field transition {static_cast<Field>(37530) / reynolds_number};
  const Field larger {std::max(turbulent, transition)};
  const Field ratio {std::min(turbulent, transition) / larger};
  // The twelfth root of (A + B)^(-3/2).
  const Field rough {
    std::pow(one + std::pow(ratio, static_cast<Field>(16)), -one / eight) /
    (larger * larger)};
  const Field laminar {eight / reynolds_number};
  const Field high {std::max(laminar, rough)};
  const Field low {std::min(laminar, rough)};
  const Field twelve {static_cast<Field>(12)};
  return eight * high *
    std::pow(one + std::pow(low / high, twelve), one / twelve);
}

/// The liquid as a line sees it.
template <std::floating_point Field = double>
class LineLiquid
{
  public:

    /// \param density kg/m^3.
    /// \param viscosity Pa s.
    /// \param vapor_pressure Pa, zero if the liquid does not boil.
    /// \throws FeedSystemError<Field>::InvalidArgument.
    LineLiquid(
      const Field density,
      const Field viscosity,
      const Field vapor_pressure
      ):
      density_{Details::positive("liquid density", density)},
      viscosity_{Details::positive("liquid viscosity", viscosity)},
      vapor_pressure_{Details::not_negative("vapor pressure", vapor_pressure)}
    {}

    /// \throws What the propellant throws, WrongPhase if it is not liquid.
    template <typename Fluid>
    static LineLiquid of(
      const Fluid& propellant,
      const Field temperature,
      const Field pressure)
    {
      const Propellants::FluidState<Field> state {
        propellant.state(temperature, pressure).require(
          Propellants::Phase::Liquid)};
      return LineLiquid {
        state.density,
        propellant.transport_properties(state).dynamic_viscosity,
        propellant.vapor_pressure(temperature)};
    }

    Field density() const
    {
      return density_;
    }

    Field viscosity() const
    {
      return viscosity_;
    }

    Field vapor_pressure() const
    {
      return vapor_pressure_;
    }

  private:

    Field density_;
    Field viscosity_;
    Field vapor_pressure_;
};

template <std::floating_point Field = double>
struct LineFlow
{
  Field liquid_level; ///< Of the surface above the tank's outlet, m.
  /// What an accelerometer reads along the axis, positive forward, m/s^2.
  Field axial_acceleration;
  Field mass_flow; ///< Toward the pump, kg/s.
  Field mass_flow_rate; ///< Its growth, kg/s^2.
};

template <std::floating_point Field = double>
struct PumpInletCondition
{
  Field total_pressure; ///< Pa
  Field static_pressure; ///< Pa
  Field velocity; ///< m/s
  Field net_positive_suction_head; ///< m, negative if the liquid boils.
};

template <std::floating_point Field = double>
class FeedLine
{
  public:

    /// \param diameter m.
    /// \param length Along the line, m.
    /// \param roughness Height of the wall's roughness, m.
    /// \param loss_coefficient Of inlet, bends, bellows and valves together, in
    ///   velocity heads.
    /// \param drop Height of the tank's outlet above the pump, m; negative if
    ///   the line rises.
    /// \throws FeedSystemError<Field>::InvalidArgument.
    FeedLine(
      const Field diameter,
      const Field length,
      const Field roughness,
      const Field loss_coefficient,
      const Field drop
      ):
      diameter_{Details::positive("line diameter", diameter)},
      length_{Details::positive("line length", length)},
      roughness_{Details::not_negative("line roughness", roughness)},
      loss_coefficient_{
        Details::not_negative("loss coefficient", loss_coefficient)},
      drop_{Details::finite("line drop", drop)}
    {
      using Invalid = typename FeedSystemError<Field>::InvalidArgument;
      if (!(roughness < diameter))
      {
        throw Invalid {"line roughness", roughness};
      }
      if (std::abs(drop) > length)
      {
        throw Invalid {"line drop", drop};
      }
    }

    Field diameter() const
    {
      return diameter_;
    }

    Field length() const
    {
      return length_;
    }

    Field roughness() const
    {
      return roughness_;
    }

    Field loss_coefficient() const
    {
      return loss_coefficient_;
    }

    Field drop() const
    {
      return drop_;
    }

    /// m^2.
    Field area() const
    {
      return std::numbers::pi_v<Field> * diameter_ * diameter_ /
        static_cast<Field>(4);
    }

    /// Pressure that one kg/s^2 takes, 1/m.
    Field inertance() const
    {
      return length_ / area();
    }

    /// Of total pressure, with the sign of the flow, Pa.
    /// \throws FeedSystemError<Field>::InvalidArgument.
    Field pressure_loss(
      const LineLiquid<Field>& liquid,
      const Field mass_flow) const
    {
      Details::finite("mass flow", mass_flow);
      const Field zero {static_cast<Field>(0)};
      if (mass_flow == zero)
      {
        return zero;
      }
      const Field velocity {mass_flow / (liquid.density() * area())};
      const Field reynolds_number {
        std::abs(mass_flow) * diameter_ / (area() * liquid.viscosity())};
      const Field friction {
        darcy_friction_factor(reynolds_number, roughness_ / diameter_)};
      return (friction * length_ / diameter_ + loss_coefficient_) *
        static_cast<Field>(1.0 / 2.0) * liquid.density() * velocity *
        std::abs(velocity);
    }

    /// (5.1).
    /// \param ullage_pressure Pa.
    /// \throws FeedSystemError<Field>::InvalidArgument.
    PumpInletCondition<Field> pump_inlet(
      const LineLiquid<Field>& liquid,
      const Field ullage_pressure,
      const LineFlow<Field>& flow) const
    {
      Details::not_negative("ullage pressure", ullage_pressure);
      const Field total {ullage_pressure + pressure_gain(liquid, flow)};
      const Field velocity {flow.mass_flow / (liquid.density() * area())};
      return PumpInletCondition<Field> {
        total,
        total - static_cast<Field>(1.0 / 2.0) * liquid.density() * velocity *
          velocity,
        velocity,
        (total - liquid.vapor_pressure()) /
          (liquid.density() * static_cast<Field>(standard_gravity))};
    }

    /// The pressure in the tank that gives the pump a total pressure, Pa. Zero
    /// or less if the liquid column alone is enough. For a pressure-fed engine
    /// the pump inlet stands for the injector manifold.
    /// \throws FeedSystemError<Field>::InvalidArgument.
    Field required_ullage_pressure(
      const LineLiquid<Field>& liquid,
      const Field inlet_total_pressure,
      const LineFlow<Field>& flow) const
    {
      Details::finite("inlet total pressure", inlet_total_pressure);
      return inlet_total_pressure - pressure_gain(liquid, flow);
    }

  private:

    /// From the free surface to the pump, Pa.
    Field pressure_gain(
      const LineLiquid<Field>& liquid,
      const LineFlow<Field>& flow) const
    {
      Details::not_negative("liquid level", flow.liquid_level);
      Details::finite("axial acceleration", flow.axial_acceleration);
      Details::finite("rate of the mass flow", flow.mass_flow_rate);
      return liquid.density() * flow.axial_acceleration *
        (flow.liquid_level + drop_) - pressure_loss(liquid, flow.mass_flow) -
        inertance() * flow.mass_flow_rate;
    }

    Field diameter_;
    Field length_;
    Field roughness_;
    Field loss_coefficient_;
    Field drop_;
};

} // namespace FeedSystem
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_FEED_SYSTEM_FEED_LINE_H
