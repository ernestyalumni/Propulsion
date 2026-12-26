//------------------------------------------------------------------------------
/// \file ChamberDesign.h
/// \brief A thrust chamber from its requirements: throat, flows, chamber,
///   injector holes, face and manifold pressures, stay time and shell.
///
/// Derivation: documents/derivations/ThrustChamberAndInjector.md, section 11.
/// Rust twin: cosmos_propulsion::liquid_engine::thrust_chamber::chamber_design.
///
/// In a full-flow engine the two propellants are the two turbine exhausts, and
/// the mixture ratio is that of the two streams, not of the engine.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_CHAMBER_DESIGN_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_CHAMBER_DESIGN_H

#include "Propulsion/LiquidRocketEngine/ThrustChamber/ChamberGeometry.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/FiniteContraction.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/Orifice.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/Validation.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/WallStress.h"

#include <cmath>
#include <concepts>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace ThrustChamber
{

/// How one propellant is to be injected.
template <std::floating_point Field = double>
struct InjectorRequirement
{
  InjectedFluid<Field> fluid;
  Field stiffness_ratio; ///< pressure drop over face pressure
  OrificePattern<Field> pattern;
  Field jet_inclination; ///< rad from the chamber axis
};

/// Everything is required. Nothing has a default.
template <std::floating_point Field = double>
struct ThrustChamberRequirements
{
  Field thrust; ///< N
  Field chamber_pressure; ///< Pa, stagnation, at the nozzle entrance
  Field thrust_coefficient; ///< at the ambient pressure of the thrust
  Field characteristic_velocity; ///< m/s, delivered
  Field heat_capacity_ratio; ///< of the burnt gas
  Field mixture_ratio; ///< oxidizer over fuel by mass, of the two streams
  Field characteristic_length; ///< m
  Field contraction_ratio; ///< chamber area over throat area
  Field convergent_half_angle; ///< rad
  Field allowable_hoop_stress; ///< Pa, with all factors of safety in it
  InjectorRequirement<Field> oxidizer;
  InjectorRequirement<Field> fuel;
};

/// The injector as one propellant sees it.
template <std::floating_point Field = double>
struct InjectorSide
{
  Field mass_flow; ///< kg/s
  Field manifold_pressure; ///< Pa
  Field pressure_drop; ///< Pa, from manifold to face
  Field jet_velocity; ///< m/s
  OrificeGroup<Field> orifices;
};

template <std::floating_point Field = double>
struct ThrustChamberDesign
{
  Field mass_flow; ///< kg/s
  ChamberGeometry<Field> geometry;
  NozzleEntranceState<Field> nozzle_entrance;
  Field injector_face_pressure; ///< Pa
  Field stay_time; ///< s
  Field shell_thickness; ///< m
  InjectorSide<Field> oxidizer;
  InjectorSide<Field> fuel;
};

/// Axial momentum flow in N of the jets of one propellant with the injector
/// face at `face_pressure`.
template <std::floating_point Field>
Field axial_jet_momentum(
  const InjectorRequirement<Field>& side,
  const Field mass_flow,
  const Field face_pressure)
{
  return mass_flow * std::cos(side.jet_inclination) * side.fluid.jet_velocity(
    side.pattern.discharge_coefficient(),
    face_pressure * (static_cast<Field>(1) + side.stiffness_ratio),
    face_pressure);
}

template <std::floating_point Field>
InjectorSide<Field> size_injector_side(
  const InjectorRequirement<Field>& side,
  const Field mass_flow,
  const Field face_pressure)
{
  const Field coefficient {side.pattern.discharge_coefficient()};
  const Field pressure_drop {side.stiffness_ratio * face_pressure};
  const Field manifold_pressure {face_pressure + pressure_drop};
  return InjectorSide<Field> {
    mass_flow,
    manifold_pressure,
    pressure_drop,
    side.fluid.jet_velocity(coefficient, manifold_pressure, face_pressure),
    OrificeGroup<Field>::for_area(
      mass_flow /
        side.fluid.mass_flux(coefficient, manifold_pressure, face_pressure),
      side.pattern)};
}

/// Throws std::invalid_argument if a requirement is out of its domain or if no
/// such chamber exists.
template <std::floating_point Field>
ThrustChamberDesign<Field> design_thrust_chamber(
  const ThrustChamberRequirements<Field>& requirements)
{
  const Field one {static_cast<Field>(1)};
  const Field throat_area {throat_area_for_thrust(
    requirements.thrust,
    requirements.thrust_coefficient,
    requirements.chamber_pressure)};
  require_positive(
    requirements.characteristic_velocity,
    "the characteristic velocity");
  require(
    requirements.heat_capacity_ratio > one &&
      std::isfinite(requirements.heat_capacity_ratio),
    "the ratio of specific heats must be finite and above 1");
  require_positive(requirements.mixture_ratio, "the mixture ratio");
  require_positive(
    requirements.allowable_hoop_stress,
    "the allowable hoop stress");
  for (const InjectorRequirement<Field>* const side :
    {&requirements.oxidizer, &requirements.fuel})
  {
    require_positive(side->stiffness_ratio, "the stiffness ratio");
    require_inclination(side->jet_inclination);
  }

  const Field mass_flow {requirements.chamber_pressure * throat_area /
    requirements.characteristic_velocity};
  const Field oxidizer_flow {mass_flow * requirements.mixture_ratio /
    (one + requirements.mixture_ratio)};
  const Field fuel_flow {mass_flow / (one + requirements.mixture_ratio)};
  const ChamberGeometry<Field> geometry {
    ChamberGeometry<Field>::from_characteristic_length(
      throat_area,
      requirements.contraction_ratio,
      requirements.convergent_half_angle,
      requirements.characteristic_length)};
  const Field chamber_area {geometry.chamber_area()};
  const NozzleEntranceState<Field> entrance {nozzle_entrance_state(
    requirements.chamber_pressure,
    requirements.characteristic_velocity,
    requirements.heat_capacity_ratio,
    requirements.contraction_ratio)};

  // The jets at the reference face pressure p_c. The speed of a gas jet is the
  // same at any face pressure, that of a liquid jet goes with its square root.
  const Field reference {requirements.chamber_pressure};
  Field gas_momentum_flux {static_cast<Field>(0)};
  Field liquid_momentum_coefficient {static_cast<Field>(0)};
  const auto add_jets = [&](
    const InjectorRequirement<Field>& side,
    const Field flow)
  {
    const Field momentum_flux {
      axial_jet_momentum(side, flow, reference) / chamber_area};
    if (side.fluid.is_gas())
    {
      gas_momentum_flux += momentum_flux;
    }
    else
    {
      liquid_momentum_coefficient += momentum_flux / std::sqrt(reference);
    }
  };
  add_jets(requirements.oxidizer, oxidizer_flow);
  add_jets(requirements.fuel, fuel_flow);
  const Field face_pressure {injector_face_pressure(
    entrance.impulse,
    gas_momentum_flux,
    liquid_momentum_coefficient)};

  const InjectorSide<Field> oxidizer {
    size_injector_side(requirements.oxidizer, oxidizer_flow, face_pressure)};
  const InjectorSide<Field> fuel {
    size_injector_side(requirements.fuel, fuel_flow, face_pressure)};
  require(
    oxidizer.orifices.total_area() + fuel.orifices.total_area() < chamber_area,
    "the injector holes take more room than the injector face has");
  return ThrustChamberDesign<Field> {
    mass_flow,
    geometry,
    entrance,
    face_pressure,
    stay_time(
      requirements.characteristic_length,
      requirements.characteristic_velocity,
      requirements.heat_capacity_ratio),
    shell_thickness(
      entrance.impulse,
      geometry.chamber_radius(),
      requirements.allowable_hoop_stress),
    oxidizer,
    fuel};
}

} // namespace ThrustChamber
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_CHAMBER_DESIGN_H
