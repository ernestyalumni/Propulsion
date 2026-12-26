//------------------------------------------------------------------------------
/// \file Components.h
/// \brief What is assumed about the parts of an engine: efficiencies, pressure
///   losses and the heat taken up in the cooling jacket.
///
/// Derivation: documents/derivations/EngineCycles.md, sections 2 and 3; an
/// equation number in parentheses is one of that note.
/// Rust twin: cosmos_propulsion::liquid_engine::cycle::components.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_COMPONENTS_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_COMPONENTS_H

#include "Propulsion/LiquidRocketEngine/Cycle/CycleError.h"

#include <cmath>
#include <concepts>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cycle
{

/// Of the parts that do or take work. All in (0, 1]; none has a default.
template <std::floating_point Field = double>
struct Efficiencies
{
  /// Overall: isentropic work over shaft work, bearings and seals included.
  Field oxidizer_pump;
  Field fuel_pump; ///< overall
  /// Of the small pump that lifts the minor propellant of a staged combustion
  /// engine from the main pump into the preburner. Overall.
  Field kick_pump;
  /// Shaft work over the isentropic drop, for the turbine in the oxidizer-rich
  /// gas.
  Field oxidizer_rich_turbine;
  /// The same for the turbine in fuel-rich gas or heated fuel.
  Field fuel_rich_turbine;

  /// Nothing is lost: the limit that a check can calculate by hand.
  static Efficiencies ideal()
  {
    const Field one {static_cast<Field>(1)};
    return Efficiencies {one, one, one, one, one};
  }

  /// Throws InvalidInput for a value outside (0, 1].
  void check() const
  {
    Details::fraction("oxidizer pump efficiency", oxidizer_pump);
    Details::fraction("fuel pump efficiency", fuel_pump);
    Details::fraction("kick pump efficiency", kick_pump);
    Details::fraction(
      "oxidizer-rich turbine efficiency",
      oxidizer_rich_turbine);
    Details::fraction("fuel-rich turbine efficiency", fuel_rich_turbine);
  }
};

/// The pressure lost in a part, as a share of the pressure behind it plus a
/// constant.
template <std::floating_point Field = double>
struct PressureLoss
{
  Field fraction; ///< loss over the pressure behind the part
  Field constant; ///< Pa

  static PressureLoss none()
  {
    return PressureLoss {static_cast<Field>(0), static_cast<Field>(0)};
  }

  static PressureLoss proportional(const Field share)
  {
    return PressureLoss {share, static_cast<Field>(0)};
  }

  /// The pressure that must stand before the part, Pa, Eq. (2.1).
  Field inlet_pressure(const Field outlet_pressure) const
  {
    return outlet_pressure + fraction * outlet_pressure + constant;
  }

  /// The outlet pressure that belongs to an inlet pressure, Pa.
  Field outlet_pressure(const Field inlet_pressure) const
  {
    return (inlet_pressure - constant) / (static_cast<Field>(1) + fraction);
  }

  void check(const char* const name) const
  {
    Details::not_negative(name, fraction);
    Details::not_negative(name, constant);
  }
};

/// The pressure losses between pumps and thrust chamber.
template <std::floating_point Field = double>
struct PressureLosses
{
  PressureLoss<Field> line; ///< lines and valves behind each pump
  PressureLoss<Field> jacket; ///< cooling jacket, on the side of the fuel
  /// Injector of a preburner or gas generator.
  PressureLoss<Field> preburner_injector;
  /// Main injector for liquid, or for fuel straight from the jacket.
  PressureLoss<Field> liquid_injector;
  /// Main injector for turbine exhaust, its ducts included.
  PressureLoss<Field> gas_injector;
  /// Static pressure at the injector face over the chamber pressure, which is
  /// the stagnation pressure at the nozzle entrance.
  Field face_pressure_ratio;

  static PressureLosses none()
  {
    const PressureLoss<Field> nothing {PressureLoss<Field>::none()};
    return PressureLosses {
      nothing,
      nothing,
      nothing,
      nothing,
      nothing,
      static_cast<Field>(1)};
  }

  /// Throws InvalidInput for a loss that is negative or not finite.
  void check() const
  {
    line.check("line loss");
    jacket.check("jacket loss");
    preburner_injector.check("preburner injector loss");
    liquid_injector.check("liquid injector loss");
    gas_injector.check("gas injector loss");
    Details::positive("face pressure ratio", face_pressure_ratio);
  }

  /// I(p_f): before the main injector on its liquid side, Pa.
  Field liquid_injector_inlet(const Field chamber_pressure) const
  {
    return liquid_injector.inlet_pressure(
      face_pressure_ratio * chamber_pressure);
  }

  /// G(p_f): behind the turbines that feed the main injector, Pa.
  Field gas_injector_inlet(const Field chamber_pressure) const
  {
    return gas_injector.inlet_pressure(face_pressure_ratio * chamber_pressure);
  }

  /// L B(p_b): behind the pump that feeds a burner directly, Pa.
  Field discharge_to_burner(const Field burner_pressure) const
  {
    return line.inlet_pressure(
      preburner_injector.inlet_pressure(burner_pressure));
  }

  /// L J(p): behind the pump whose propellant passes the jacket to `end`, Pa.
  Field discharge_through_jacket(const Field end) const
  {
    return line.inlet_pressure(jacket.inlet_pressure(end));
  }
};

/// Share of the chamber pressure in the heat that a kilogram of propellant
/// gives to the walls: the heat flux rises as p_c^0.8 (Bartz, Sutton 9e Eq.
/// 8-22) and the flow through a throat as p_c.
inline constexpr double JACKET_HEAT_EXPONENT {-0.2};

/// The heat that the cooling jacket moves from the chamber gas to the fuel.
template <std::floating_point Field = double>
struct JacketHeat
{
  /// Heat flow over the mass flow of the whole engine, J/kg, at the reference
  /// chamber pressure.
  Field per_propellant;
  Field reference_chamber_pressure; ///< Pa

  /// Walls that take no heat.
  static JacketHeat none()
  {
    return JacketHeat {static_cast<Field>(0), static_cast<Field>(1)};
  }

  /// Heat over mass flow of the whole engine, J/kg, with the same throat, Eq.
  /// (2.2).
  Field at(const Field chamber_pressure) const
  {
    return per_propellant * std::pow(
      chamber_pressure / reference_chamber_pressure,
      static_cast<Field>(JACKET_HEAT_EXPONENT));
  }

  void check() const
  {
    Details::not_negative("jacket heat", per_propellant);
    Details::positive(
      "reference chamber pressure",
      reference_chamber_pressure);
  }
};

} // namespace Cycle
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_CYCLE_COMPONENTS_H
