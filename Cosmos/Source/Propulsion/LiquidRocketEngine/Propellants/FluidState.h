//------------------------------------------------------------------------------
/// \file FluidState.h
/// \brief What a propellant is like at a point of a tank, a pump or a channel.
///
/// SI units, per kilogram, pressures absolute. Enthalpy and entropy are zero
/// for the ideal gas at 298.15 K and 101325 Pa, so the enthalpy that a
/// combustion calculation needs is the heat of formation plus the specific
/// enthalpy. The datum of RP-1 is the liquid.
///
/// Derivation: documents/derivations/CryogenicPropellantProperties.md, sections
/// 2, 3.2 and 9. Rust twin:
/// cosmos_propulsion::liquid_engine::propellants::fluid_state.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_FLUID_STATE_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_FLUID_STATE_H

#include "Propulsion/LiquidRocketEngine/Propellants/PropellantError.h"

#include <concepts>
#include <optional>
#include <variant>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Propellants
{

/// One homogeneous phase.
template <std::floating_point Field = double>
struct FluidState
{
  Phase phase;
  Field temperature; ///< K
  Field pressure; ///< Pa
  Field density; ///< kg/m^3
  Field specific_internal_energy; ///< J/kg
  Field specific_enthalpy; ///< J/kg
  Field specific_entropy; ///< J/(kg K)
  Field isochoric_heat_capacity; ///< c_v, J/(kg K)
  Field isobaric_heat_capacity; ///< c_p, J/(kg K)
  Field speed_of_sound; ///< m/s
  /// Slope of the pressure with density at constant temperature, m^2/s^2.
  Field pressure_density_derivative;
  /// Slope of the pressure with temperature at constant density, Pa/K.
  Field pressure_temperature_derivative;

  /// kappa_T, 1/Pa.
  Field isothermal_compressibility() const
  {
    return static_cast<Field>(1) / (density * pressure_density_derivative);
  }

  /// alpha_p, 1/K.
  Field volume_expansivity() const
  {
    return pressure_temperature_derivative * isothermal_compressibility();
  }

  /// This state, if it is in the phase that the caller relies on.
  /// \throws PropellantError<Field>::WrongPhase.
  FluidState require(const Phase expected) const
  {
    if (phase != expected)
    {
      throw typename PropellantError<Field>::WrongPhase {expected, phase};
    }
    return *this;
  }
};

/// A liquid and a vapor in equilibrium.
template <std::floating_point Field = double>
struct Saturation
{
  Field temperature; ///< K
  Field pressure; ///< Pa
  FluidState<Field> liquid;
  FluidState<Field> vapor;

  /// J/kg.
  Field latent_heat() const
  {
    return vapor.specific_enthalpy - liquid.specific_enthalpy;
  }
};

/// Liquid and vapor that move together.
template <std::floating_point Field = double>
struct TwoPhaseMixture
{
  Saturation<Field> saturation;
  /// Mass of the vapor over the total mass.
  Field vapor_quality;

  Field mixed(const Field liquid, const Field vapor) const
  {
    return (static_cast<Field>(1) - vapor_quality) * liquid +
      vapor_quality * vapor;
  }
};

/// A state of equilibrium: one phase, or two.
template <std::floating_point Field = double>
class EquilibriumState
{
  public:

    explicit EquilibriumState(const FluidState<Field>& state):
      content_{state}
    {}

    EquilibriumState(
      const Saturation<Field>& saturation,
      const Field vapor_quality
      ):
      content_{TwoPhaseMixture<Field> {saturation, vapor_quality}}
    {}

    bool is_two_phase() const
    {
      return mixture() != nullptr;
    }

    /// Null if there is one phase.
    const TwoPhaseMixture<Field>* mixture() const
    {
      return std::get_if<TwoPhaseMixture<Field>>(&content_);
    }

    Field temperature() const
    {
      const TwoPhaseMixture<Field>* const two {mixture()};
      return two ? two->saturation.temperature : one().temperature;
    }

    Field pressure() const
    {
      const TwoPhaseMixture<Field>* const two {mixture()};
      return two ? two->saturation.pressure : one().pressure;
    }

    /// The specific volumes of the phases mix by mass.
    Field density() const
    {
      const Field unity {static_cast<Field>(1)};
      const TwoPhaseMixture<Field>* const two {mixture()};
      return two ?
        unity / two->mixed(
          unity / two->saturation.liquid.density,
          unity / two->saturation.vapor.density) :
        one().density;
    }

    Field specific_enthalpy() const
    {
      const TwoPhaseMixture<Field>* const two {mixture()};
      return two ?
        two->mixed(
          two->saturation.liquid.specific_enthalpy,
          two->saturation.vapor.specific_enthalpy) :
        one().specific_enthalpy;
    }

    Field specific_entropy() const
    {
      const TwoPhaseMixture<Field>* const two {mixture()};
      return two ?
        two->mixed(
          two->saturation.liquid.specific_entropy,
          two->saturation.vapor.specific_entropy) :
        one().specific_entropy;
    }

    /// Empty if there is one phase.
    std::optional<Field> vapor_quality() const
    {
      const TwoPhaseMixture<Field>* const two {mixture()};
      return two ? std::optional<Field> {two->vapor_quality} : std::nullopt;
    }

    /// \throws PropellantError<Field>::TwoPhase if there are two.
    FluidState<Field> single_phase() const
    {
      const TwoPhaseMixture<Field>* const two {mixture()};
      if (two)
      {
        throw typename PropellantError<Field>::TwoPhase {two->vapor_quality};
      }
      return one();
    }

  private:

    const FluidState<Field>& one() const
    {
      return std::get<FluidState<Field>>(content_);
    }

    std::variant<FluidState<Field>, TwoPhaseMixture<Field>> content_;
};

template <std::floating_point Field = double>
struct TransportProperties
{
  Field dynamic_viscosity; ///< Pa s
  Field thermal_conductivity; ///< W/(m K)

  /// eta c_p / lambda.
  Field prandtl_number(const Field isobaric_heat_capacity) const
  {
    return dynamic_viscosity * isobaric_heat_capacity / thermal_conductivity;
  }
};

/// The range over which a fluid may be used.
template <std::floating_point Field = double>
struct FluidLimits
{
  /// K. The triple point, for a fluid that has a vapor here.
  Field lowest_temperature;
  Field highest_temperature; ///< K
  Field highest_pressure; ///< Pa
};

} // namespace Propellants
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_PROPELLANTS_FLUID_STATE_H
