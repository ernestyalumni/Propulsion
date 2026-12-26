//------------------------------------------------------------------------------
/// \file FiniteContraction.h
/// \brief What a chamber of finite area does to the pressure between the
///   injector face and the nozzle entrance.
///
/// Derivation: documents/derivations/ThrustChamberAndInjector.md, section 4.
/// Area ratio: Sutton 9e Eq. 3-14, Humble Eq. 5.37 (p. 221). Momentum balance
/// of the cylinder: NASA RP-1311, Eqs. 6.26-6.28.
/// Rust twin:
/// cosmos_propulsion::liquid_engine::thrust_chamber::finite_contraction.
///
/// p_c is the stagnation pressure at the nozzle entrance. The pressure at the
/// injector face follows from it and from the momentum the jets bring.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_FINITE_CONTRACTION_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_FINITE_CONTRACTION_H

#include "Propulsion/LiquidRocketEngine/ThrustChamber/Bisection.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/Validation.h"
#include "Propulsion/SolidRocketMotor/CombustionProducts.h"
#include "Propulsion/SolidRocketMotor/CompressibleFlow.h"

#include <cmath>
#include <concepts>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace ThrustChamber
{

/// The Mach number in (0, 1] of an isentropic flow at `area_ratio` times the
/// throat area, upstream of the throat. 1 for a ratio of 1 or less.
template <std::floating_point Field>
Field subsonic_mach_at_area_ratio(
  const Field area_ratio,
  const Field heat_capacity_ratio)
{
  const Field one {static_cast<Field>(1)};
  if (!(area_ratio > one))
  {
    return one;
  }
  // M >= K_0 / epsilon, because the bracket of epsilon(M) is at least 1.
  const Field lower {SolidRocketMotor::flow_function(heat_capacity_ratio) /
    std::sqrt(heat_capacity_ratio) / area_ratio};
  return bisect(
    lower,
    one,
    [&](const Field mach)
    {
      return SolidRocketMotor::area_ratio_at_mach(mach, heat_capacity_ratio) >
        area_ratio;
    });
}

/// p_c / p_f for propellants injected at rest and burnt in a cylinder that they
/// leave at `mach`: the loss of stagnation pressure by burning in motion.
template <std::floating_point Field>
Field rayleigh_stagnation_pressure_ratio(
  const Field mach,
  const Field heat_capacity_ratio)
{
  const Field one {static_cast<Field>(1)};
  return one / (SolidRocketMotor::static_to_stagnation_pressure_ratio(
    mach,
    heat_capacity_ratio) * (one + heat_capacity_ratio * mach * mach));
}

/// The gas at the end of the cylinder.
template <std::floating_point Field = double>
struct NozzleEntranceState
{
  Field mach;
  Field pressure; ///< Pa, static
  Field velocity; ///< m/s
  Field impulse; ///< Pa, p + rho v^2, which no static pressure exceeds
};

/// From the stagnation pressure in Pa, c* in m/s, gamma and A_c / A_t.
template <std::floating_point Field>
NozzleEntranceState<Field> nozzle_entrance_state(
  const Field chamber_pressure,
  const Field characteristic_velocity,
  const Field heat_capacity_ratio,
  const Field contraction_ratio)
{
  const Field one {static_cast<Field>(1)};
  const Field two {static_cast<Field>(2)};
  const Field gamma {heat_capacity_ratio};
  const Field mach {subsonic_mach_at_area_ratio(contraction_ratio, gamma)};
  const Field pressure {chamber_pressure *
    SolidRocketMotor::static_to_stagnation_pressure_ratio(mach, gamma)};
  // R T_c = (Gamma c*)^2, so v = M sqrt(gamma R T).
  const Field velocity {mach *
    std::sqrt(gamma / (one + (gamma - one) / two * mach * mach)) *
    SolidRocketMotor::flow_function(gamma) * characteristic_velocity};
  return NozzleEntranceState<Field> {
    mach,
    pressure,
    velocity,
    pressure * (one + gamma * mach * mach)};
}

/// p_f in Pa from p_f + G + B sqrt(p_f) = I: the impulse I at the nozzle
/// entrance, the momentum flux G in Pa of gas jets, whose speed does not depend
/// on p_f, and the coefficient B in sqrt(Pa) of liquid jets, whose speed grows
/// with sqrt(p_f). Throws std::invalid_argument if the gas jets alone carry the
/// whole impulse.
template <std::floating_point Field>
Field injector_face_pressure(
  const Field impulse,
  const Field gas_momentum_flux,
  const Field liquid_momentum_coefficient)
{
  const Field two {static_cast<Field>(2)};
  const Field four {static_cast<Field>(4)};
  const Field available {impulse - gas_momentum_flux};
  require(
    available > static_cast<Field>(0),
    "the injected momentum exceeds the impulse of the chamber");
  const Field root {two * available / (liquid_momentum_coefficient +
    std::sqrt(liquid_momentum_coefficient * liquid_momentum_coefficient +
      four * available))};
  return root * root;
}

} // namespace ThrustChamber
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_FINITE_CONTRACTION_H
