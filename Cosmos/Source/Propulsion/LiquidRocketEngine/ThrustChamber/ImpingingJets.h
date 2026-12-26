//------------------------------------------------------------------------------
/// \file ImpingingJets.h
/// \brief Two injector jets that meet: where the spray goes, how fast it is and
///   how much kinetic power the impact sets free.
///
/// Derivation: documents/derivations/ThrustChamberAndInjector.md, section 6.
/// Direction of the resultant: Sutton 9e Eqs. 8-6 and 8-7 (p. 283).
/// Rust twin: cosmos_propulsion::liquid_engine::thrust_chamber::impinging_jets.
///
/// The jets lie in one plane, on opposite sides of the chamber axis. The
/// pressure around them is uniform, so both momentum components are conserved.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_IMPINGING_JETS_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_IMPINGING_JETS_H

#include "Propulsion/LiquidRocketEngine/ThrustChamber/Validation.h"

#include <cmath>
#include <concepts>
#include <numbers>
#include <utility>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace ThrustChamber
{

template <std::floating_point Field = double>
class Jet
{
  public:

    /// kg/s, m/s, and rad from the chamber axis. Throws std::invalid_argument
    /// unless flow and speed are positive and the angle lies in [0, pi/2).
    Jet(
      const Field mass_flow,
      const Field velocity,
      const Field inclination
      ):
      mass_flow_{require_positive(mass_flow, "the mass flow of a jet")},
      velocity_{require_positive(velocity, "the velocity of a jet")},
      inclination_{require_inclination(inclination)}
    {}

    Field mass_flow() const
    {
      return mass_flow_;
    }

    Field velocity() const
    {
      return velocity_;
    }

    Field inclination() const
    {
      return inclination_;
    }

    /// Momentum flow in N.
    Field momentum() const
    {
      return mass_flow_ * velocity_;
    }

  private:

    Field mass_flow_;
    Field velocity_;
    Field inclination_;
};

/// The spray behind the point where two jets meet.
template <std::floating_point Field = double>
struct JetResultant
{
  Field axial_momentum; ///< N
  Field transverse_momentum; ///< N, positive the way the oxidizer jet heads
  Field deflection; ///< rad from the axis, positive like the momentum
  Field mean_velocity; ///< m/s, momentum over mass flow
  Field kinetic_power_lost; ///< W, spent on breaking up and mixing the liquid
};

/// The resultant of an oxidizer and a fuel jet, Sutton Eq. 8-6.
template <std::floating_point Field>
JetResultant<Field> impinge(const Jet<Field>& oxidizer, const Jet<Field>& fuel)
{
  const Field oxidizer_axial {
    oxidizer.velocity() * std::cos(oxidizer.inclination())};
  const Field oxidizer_transverse {
    oxidizer.velocity() * std::sin(oxidizer.inclination())};
  const Field fuel_axial {fuel.velocity() * std::cos(fuel.inclination())};
  const Field fuel_transverse {
    -fuel.velocity() * std::sin(fuel.inclination())};
  const Field axial {oxidizer.mass_flow() * oxidizer_axial +
    fuel.mass_flow() * fuel_axial};
  const Field transverse {oxidizer.mass_flow() * oxidizer_transverse +
    fuel.mass_flow() * fuel_transverse};
  const Field mass_flow {oxidizer.mass_flow() + fuel.mass_flow()};
  const Field axial_difference {oxidizer_axial - fuel_axial};
  const Field transverse_difference {oxidizer_transverse - fuel_transverse};
  return JetResultant<Field> {
    axial,
    transverse,
    std::atan2(transverse, axial),
    std::sqrt(axial * axial + transverse * transverse) / mass_flow,
    oxidizer.mass_flow() * fuel.mass_flow() / mass_flow *
      (axial_difference * axial_difference +
        transverse_difference * transverse_difference) /
      static_cast<Field>(2)};
}

/// The inclinations (oxidizer, fuel) in rad that send the spray along the axis,
/// for momentum flows in N and the angle between the jets, Sutton Eq. 8-7.
/// Throws std::invalid_argument unless the momenta are positive, the included
/// angle lies in (0, pi) and neither jet has to point back at the face.
template <std::floating_point Field>
std::pair<Field, Field> axial_impingement_angles(
  const Field oxidizer_momentum,
  const Field fuel_momentum,
  const Field included_angle)
{
  require_positive(oxidizer_momentum, "the momentum of the oxidizer jet");
  require_positive(fuel_momentum, "the momentum of the fuel jet");
  require(
    included_angle > static_cast<Field>(0) &&
      included_angle < std::numbers::pi_v<Field>,
    "the angle between two jets must lie in (0, pi) rad");
  const Field sine {std::sin(included_angle)};
  const Field cosine {std::cos(included_angle)};
  return {
    require_inclination(std::atan2(
      fuel_momentum * sine,
      oxidizer_momentum + fuel_momentum * cosine)),
    require_inclination(std::atan2(
      oxidizer_momentum * sine,
      fuel_momentum + oxidizer_momentum * cosine))};
}

} // namespace ThrustChamber
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_THRUST_CHAMBER_IMPINGING_JETS_H
