//------------------------------------------------------------------------------
/// \file Propellant.h
/// \brief What a tank, a pump or a cooling channel may ask of a propellant,
///   whatever stands behind it.
///
/// Derivation: documents/derivations/CryogenicPropellantProperties.md, section
/// 15. Rust twin: the trait cosmos_propulsion::liquid_engine::propellants::
/// Propellant.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_PROPELLANT_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_PROPELLANT_H

#include "Propulsion/LiquidRocketEngine/Propellants/FluidState.h"

#include <concepts>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Propellants
{

/// HelmholtzFluid and CompressedLiquid.
template <typename Fluid, typename Field>
concept Propellant = std::floating_point<Field> &&
  requires(const Fluid& fluid, const Field x, const FluidState<Field>& state)
{
  /// Temperature, pressure: the stable state.
  { fluid.state(x, x) } -> std::same_as<FluidState<Field>>;
  /// Specific enthalpy, pressure.
  { fluid.state_at_enthalpy(x, x) } -> std::same_as<EquilibriumState<Field>>;
  /// Specific entropy, pressure.
  { fluid.state_at_entropy(x, x) } -> std::same_as<EquilibriumState<Field>>;
  /// Specific entropy, pressure; not tested against the melting line.
  { fluid.isentropic_enthalpy(x, x) } -> std::same_as<Field>;
  /// Temperature.
  { fluid.vapor_pressure(x) } -> std::same_as<Field>;
  { fluid.transport_properties(state) }
    -> std::same_as<TransportProperties<Field>>;
};

} // namespace Propellants
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_PROPELLANT_H
