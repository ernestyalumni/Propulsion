//------------------------------------------------------------------------------
/// \file Process.h
/// \brief A pump that compresses a propellant and a channel that heats it.
///
/// Derivation: documents/derivations/CryogenicPropellantProperties.md, section
/// 10. Rust twin: cosmos_propulsion::liquid_engine::propellants::process.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_PROCESS_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_PROCESS_H

#include "Propulsion/LiquidRocketEngine/Propellants/FluidState.h"
#include "Propulsion/LiquidRocketEngine/Propellants/Propellant.h"
#include "Propulsion/LiquidRocketEngine/Propellants/PropellantError.h"

#include <cmath>
#include <concepts>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Propellants
{

template <std::floating_point Field = double>
struct Compression
{
  /// A liquid below the critical pressure can boil if the losses are large.
  EquilibriumState<Field> outlet;
  /// Shaft work per mass, without the change of kinetic energy, J/kg.
  Field enthalpy_rise;
  /// The work of the same pressure rise without losses, J/kg.
  Field isentropic_enthalpy_rise;
};

/// Adiabatic compression with h_2 = h_1 + (h_2s - h_1) / efficiency.
/// \param isentropic_efficiency In (0, 1].
/// \throws PropellantError<Field>::InvalidArgument if the efficiency is not in
///   its range or the outlet pressure is below that of the inlet, and what
///   state_at_enthalpy throws.
template <std::floating_point Field, Propellant<Field> Fluid>
Compression<Field> compress(
  const Fluid& propellant,
  const FluidState<Field>& inlet,
  const Field outlet_pressure,
  const Field isentropic_efficiency)
{
  using Invalid = typename PropellantError<Field>::InvalidArgument;
  if (!(isentropic_efficiency > static_cast<Field>(0)) ||
    !(isentropic_efficiency <= static_cast<Field>(1)))
  {
    throw Invalid {"isentropic efficiency", isentropic_efficiency};
  }
  if (!(outlet_pressure >= inlet.pressure))
  {
    throw Invalid {"outlet pressure", outlet_pressure};
  }
  const Field ideal {
    propellant.isentropic_enthalpy(inlet.specific_entropy, outlet_pressure) -
      inlet.specific_enthalpy};
  const Field rise {ideal / isentropic_efficiency};
  return Compression<Field> {
    propellant.state_at_enthalpy(
      inlet.specific_enthalpy + rise,
      outlet_pressure),
    rise,
    ideal};
}

/// The fluid after it has taken up heat on its way to another pressure.
/// \param heat J/kg, negative if the fluid is cooled.
template <std::floating_point Field, Propellant<Field> Fluid>
EquilibriumState<Field> heat(
  const Fluid& propellant,
  const EquilibriumState<Field>& inlet,
  const Field heat,
  const Field outlet_pressure)
{
  if (!std::isfinite(heat))
  {
    throw typename PropellantError<Field>::InvalidArgument {"heat", heat};
  }
  return propellant.state_at_enthalpy(
    inlet.specific_enthalpy() + heat,
    outlet_pressure);
}

} // namespace Propellants
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_PROCESS_H
