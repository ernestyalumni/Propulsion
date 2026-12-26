//------------------------------------------------------------------------------
/// \file FilmCooling.h
/// \brief A gaseous film on the wall as a lower adiabatic wall temperature.
///
/// Derivation: documents/derivations/RegenerativeCooling.md, section 12. Hatch
/// and Papell, NASA TN D-130 (1959), Eqs. 10 to 12a: air and helium films,
/// subsonic streams, no reaction. In a rocket this is a rough estimate.
/// Rust twin: cosmos_propulsion::liquid_engine::cooling::film_cooling.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_FILM_COOLING_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_FILM_COOLING_H

#include "Propulsion/LiquidRocketEngine/Cooling/CoolingError.h"

#include <cmath>
#include <concepts>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cooling
{

/// I / (w c_p) up to which the film keeps the wall at its own temperature.
inline constexpr double FILM_ONSET {0.04};

/// A tangential slot and the film that leaves it, in the state at the slot.
template <std::floating_point Field = double>
struct FilmSlot
{
  /// w, mass flow over the length of the slot, which is the circumference of
  /// the chamber there, kg/(s m).
  Field mass_flow_per_width;
  Field height; ///< S, m
  Field temperature; ///< T_f, K
  Field heat_capacity; ///< at constant pressure, J/(kg K)
  Field density; ///< kg/m^3
  Field thermal_diffusivity; ///< lambda / (rho c_p), m^2/s
  Field gas_velocity; ///< of the burnt gas beside the slot, m/s

  /// This slot. Throws InvalidInput unless every number is in its domain.
  const FilmSlot& validated() const
  {
    positive("film mass flow per width", mass_flow_per_width);
    positive("slot height", height);
    positive("film temperature", temperature);
    positive("film heat capacity", heat_capacity);
    positive("film density", density);
    positive("film thermal diffusivity", thermal_diffusivity);
    positive("gas velocity at the slot", gas_velocity);
    return *this;
  }

  /// V_f = w / (rho S), m/s.
  Field film_velocity() const
  {
    return mass_flow_per_width / (density * height);
  }

  /// eta_f in (0, 1], Eq. (12.2), after the film has passed the integral of
  /// the gas-side coefficient over the length of the wall, W/(m K): the drop
  /// of the adiabatic wall temperature over the largest possible one.
  Field effectiveness(const Field coefficient_integral) const
  {
    const Field one {static_cast<Field>(1)};
    const Field excess {
      coefficient_integral / (mass_flow_per_width * heat_capacity) -
      static_cast<Field>(FILM_ONSET)};
    if (excess <= static_cast<Field>(0))
    {
      return one;
    }
    const Field velocity_ratio {gas_velocity / film_velocity()};
    const Field mixing {velocity_ratio >= one ?
      one + static_cast<Field>(0.4) * std::atan(velocity_ratio - one) :
      std::pow(
        velocity_ratio,
        static_cast<Field>(-1.5) * (one / velocity_ratio - one))};
    const Field peclet_number {height * gas_velocity / thermal_diffusivity};
    return std::exp(
      -excess * std::pow(peclet_number, static_cast<Field>(0.125)) * mixing);
  }

  /// T_aw - eta_f (T_aw - T_f), Eq. (12.3), K, from the adiabatic wall
  /// temperature without a film in K and the same integral as effectiveness.
  Field adiabatic_wall_temperature(
    const Field without_film,
    const Field coefficient_integral) const
  {
    return without_film -
      effectiveness(coefficient_integral) * (without_film - temperature);
  }
};

} // namespace Cooling
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_FILM_COOLING_H
