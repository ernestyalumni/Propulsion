//------------------------------------------------------------------------------
/// \file Bartz.h
/// \brief Bartz's closed form of the gas-side heat transfer coefficient, in
///   units where force is not a separate unit.
///
/// Derivation: documents/derivations/RegenerativeCooling.md, section 4. Bartz,
/// NASA CR-62615, Eqs. 47 to 50; Sutton 9e Eq. 8-22 (p. 314), whose density
/// ratio, as scanned, lacks the exponent 0.8.
/// Rust twin: cosmos_propulsion::liquid_engine::cooling::bartz.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_BARTZ_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_BARTZ_H

#include "Propulsion/LiquidRocketEngine/Cooling/AdiabaticWall.h"
#include "Propulsion/LiquidRocketEngine/Cooling/CoolingError.h"
#include "Propulsion/LiquidRocketEngine/Cooling/GasTransport.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/GasState.h"

#include <cmath>
#include <concepts>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cooling
{

/// Fitted by Bartz to boundary-layer solutions, with properties at the mean of
/// wall and free-stream temperature.
inline constexpr double BARTZ_CONSTANT {0.026};

/// The lower of the two temperatures between which the exponent of the
/// viscosity is taken, over the stagnation temperature. Chosen: about the mean
/// of wall and free stream at a cooled throat.
inline constexpr double COLD_VISCOSITY_TEMPERATURE_RATIO {0.6};

/// What fixes the burnt gas for heat transfer. Reference state: at rest in the
/// chamber, with the composition frozen.
template <std::floating_point Field = double>
struct NozzleGas
{
  Field stagnation_temperature; ///< K
  Field stagnation_pressure; ///< p_c at the nozzle entrance, Pa
  /// c* as delivered, m/s: p_c A_t over the mass flow.
  Field characteristic_velocity;
  Field heat_capacity_ratio; ///< the constant gamma of the expansion
  Field dynamic_viscosity; ///< at the stagnation temperature, Pa s
  /// At constant pressure and composition, J/(kg K).
  Field frozen_heat_capacity;
  /// With frozen heat capacity and frozen conductivity.
  Field prandtl_number;
  Field viscosity_exponent; ///< omega in mu ~ T^omega

  /// The gas of an equilibrium calculation of the chamber, with c* in m/s and
  /// the heat capacity ratio that the expansion is to be described with.
  /// Throws GasStateNotConverged for a state that is none.
  static NozzleGas from_chamber_state(
    const Thermochemistry::GasState<Field>& chamber,
    const Field characteristic_velocity,
    const Field heat_capacity_ratio)
  {
    if (!chamber.is_converged())
    {
      throw typename CoolingError<Field>::GasStateNotConverged {};
    }
    const auto& fractions = chamber.composition.mole_fractions;
    const Field ratio {static_cast<Field>(COLD_VISCOSITY_TEMPERATURE_RATIO)};
    const GasTransport<Field> hot {
      gas_transport_properties(chamber.temperature, fractions)};
    const GasTransport<Field> cold {
      gas_transport_properties(ratio * chamber.temperature, fractions)};
    return NozzleGas {
      chamber.temperature,
      chamber.pressure,
      characteristic_velocity,
      heat_capacity_ratio,
      hot.dynamic_viscosity,
      chamber.frozen_heat_capacity,
      hot.frozen_prandtl_number(chamber.frozen_heat_capacity),
      std::log(cold.dynamic_viscosity / hot.dynamic_viscosity) /
        std::log(ratio)}.validated();
  }

  /// This gas. Throws InvalidInput unless every number is in its domain.
  const NozzleGas& validated() const
  {
    positive("stagnation temperature", stagnation_temperature);
    positive("stagnation pressure", stagnation_pressure);
    positive("characteristic velocity", characteristic_velocity);
    positive(
      "heat capacity ratio - 1",
      heat_capacity_ratio - static_cast<Field>(1));
    positive("viscosity", dynamic_viscosity);
    positive("heat capacity", frozen_heat_capacity);
    positive("Prandtl number", prandtl_number);
    not_negative("viscosity exponent", viscosity_exponent);
    // From 4 on the coefficient would rise with the temperature of the wall.
    positive(
      "4 - viscosity exponent",
      static_cast<Field>(4) - viscosity_exponent);
    return *this;
  }
};

/// Bartz's correlation for one nozzle.
template <std::floating_point Field = double>
class BartzCorrelation
{
  public:

    /// Throat radius and radius of curvature of the wall at the throat in an
    /// axial plane, both in m. `multiplier` calibrates the coefficient against
    /// a measurement; one is the published correlation (note, section 4.4).
    BartzCorrelation(
      const NozzleGas<Field>& gas,
      const Field throat_radius,
      const Field throat_curvature_radius,
      const Field multiplier
      ):
      gas_{gas.validated()},
      throat_radius_{positive("throat radius", throat_radius)},
      throat_coefficient_{}
    {
      positive("throat curvature radius", throat_curvature_radius);
      positive("multiplier of the gas-side coefficient", multiplier);
      const Field throat_diameter {static_cast<Field>(2) * throat_radius};
      throat_coefficient_ = multiplier * static_cast<Field>(BARTZ_CONSTANT) *
        std::pow(
          gas.dynamic_viscosity / throat_diameter,
          static_cast<Field>(0.2)) *
        gas.frozen_heat_capacity /
        std::pow(gas.prandtl_number, static_cast<Field>(0.6)) *
        std::pow(
          gas.stagnation_pressure / gas.characteristic_velocity,
          static_cast<Field>(0.8)) *
        std::pow(
          throat_diameter / throat_curvature_radius,
          static_cast<Field>(0.1));
    }

    /// What the coefficient was made for.
    const NozzleGas<Field>& gas() const
    {
      return gas_;
    }

    /// m.
    Field throat_radius() const
    {
      return throat_radius_;
    }

    /// sigma, Eq. (4.4): density and viscosity at the mean of the wall
    /// temperature, in K, and the free-stream temperature, against density in
    /// the free stream and viscosity at stagnation.
    Field property_correction(
      const Field mach_number,
      const Field wall_temperature) const
    {
      const Field one {static_cast<Field>(1)};
      const Field omega {gas_.viscosity_exponent};
      const Field fifth {static_cast<Field>(0.2)};
      const Field theta {
        temperature_ratio_to_stagnation(gas_.heat_capacity_ratio, mach_number)};
      const Field mean_over_static {
        (wall_temperature / gas_.stagnation_temperature * theta + one) /
        static_cast<Field>(2)};
      return one /
        (std::pow(
          mean_over_static,
          static_cast<Field>(0.8) - omega * fifth) *
          std::pow(theta, omega * fifth));
    }

    /// h_g, W/(m^2 K), Eq. (4.3), where the Mach number and the area over the
    /// throat area are these and the wall has this temperature in K.
    Field coefficient(
      const Field mach_number,
      const Field area_ratio,
      const Field wall_temperature) const
    {
      return throat_coefficient_ /
        std::pow(area_ratio, static_cast<Field>(0.9)) *
        property_correction(mach_number, wall_temperature);
    }

  private:

    NozzleGas<Field> gas_;
    Field throat_radius_;
    /// B of the note, with the multiplier, W/(m^2 K).
    Field throat_coefficient_;
};

} // namespace Cooling
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_BARTZ_H
