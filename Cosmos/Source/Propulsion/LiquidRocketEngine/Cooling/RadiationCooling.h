//------------------------------------------------------------------------------
/// \file RadiationCooling.h
/// \brief An uncooled wall that radiates its heat away.
///
/// Derivation: documents/derivations/RegenerativeCooling.md, section 13. Humble
/// Eq. 5.51 (p. 240), Sutton 9e Eq. 8-26 (p. 321).
/// Rust twin: cosmos_propulsion::liquid_engine::cooling::radiation_cooling.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_RADIATION_COOLING_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_RADIATION_COOLING_H

#include "Propulsion/LiquidRocketEngine/Cooling/CoolingError.h"
#include "Propulsion/LiquidRocketEngine/Cooling/GasRadiation.h"
#include "Propulsion/LiquidRocketEngine/Cooling/WallBalance.h"

#include <algorithm>
#include <concepts>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cooling
{

/// The outside of a thin wall.
template <std::floating_point Field = double>
class RadiatingWall
{
  public:

    /// Emissivity of the outer surface at its temperature, in (0, 1], share of
    /// its radiation that reaches the surroundings, in (0, 1], and their
    /// temperature in K, zero allowed. Emissivity has no default because it
    /// depends on the coating.
    RadiatingWall(
      const Field emissivity,
      const Field view_factor,
      const Field surroundings_temperature
      ):
      emissivity_{fraction("emissivity", positive("emissivity", emissivity))},
      view_factor_{
        fraction("view factor", positive("view factor", view_factor))},
      surroundings_temperature_{
        not_negative("surroundings temperature", surroundings_temperature)}
    {}

    /// Net heat flux in W/m^2 that a wall of this temperature in K radiates.
    Field radiated_heat_flux(const Field wall_temperature) const
    {
      return emissivity_ * view_factor_ *
        (black_body_heat_flux(wall_temperature) -
          black_body_heat_flux(surroundings_temperature_));
    }

    /// K.
    Field surroundings_temperature() const
    {
      return surroundings_temperature_;
    }

  private:

    Field emissivity_;
    Field view_factor_;
    Field surroundings_temperature_;
};

/// The temperature in K at which a thin wall radiates what it gets, Eq. (13.1).
/// The heat flux of the gas, W/m^2, is a function of the wall temperature in K
/// and falls with it, for example GasSide::heat_flux; the adiabatic wall
/// temperature in K is where the search starts.
template <std::floating_point Field, std::invocable<Field> GasHeatFlux>
Field radiation_equilibrium_temperature(
  GasHeatFlux&& gas_heat_flux,
  const Field adiabatic_wall_temperature,
  const RadiatingWall<Field>& wall)
{
  const Field lower {wall.surroundings_temperature()};
  positive("adiabatic wall temperature", adiabatic_wall_temperature);
  if (!(gas_heat_flux(lower) > static_cast<Field>(0)))
  {
    throw typename CoolingError<Field>::WallNotHeated {
      adiabatic_wall_temperature, lower};
  }
  const auto excess = [&](const Field temperature) -> Field
  {
    return gas_heat_flux(temperature) - wall.radiated_heat_flux(temperature);
  };
  const Field upper {upper_bound_of_root(
    excess,
    std::max(adiabatic_wall_temperature, static_cast<Field>(2) * lower))};
  return root_of_falling_excess(excess, lower, upper);
}

} // namespace Cooling
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_RADIATION_COOLING_H
