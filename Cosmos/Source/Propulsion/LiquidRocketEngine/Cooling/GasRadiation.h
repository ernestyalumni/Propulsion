//------------------------------------------------------------------------------
/// \file GasRadiation.h
/// \brief Heat radiated by the steam and the carbon dioxide of the burnt gas.
///
/// Derivation: documents/derivations/RegenerativeCooling.md, section 5. The two
/// powers are the engineering correlations printed as Eqs. 3.9 and 3.10 in
/// Denies, MSc thesis, TU Delft (2015), from small oxygen/kerosene chambers at
/// 80 bar, without a statement of accuracy. ESTIMATE anywhere else; the black
/// body is the only firm bound.
/// Rust twin: cosmos_propulsion::liquid_engine::cooling::gas_radiation.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_GAS_RADIATION_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_GAS_RADIATION_H

#include <algorithm>
#include <cmath>
#include <concepts>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cooling
{

/// CODATA 2018, W/(m^2 K^4).
inline constexpr double STEFAN_BOLTZMANN_CONSTANT {5.670374419e-8};

/// W/m^2 for steam at 1 bar m and 100 K in the correlation.
inline constexpr double STEAM_RADIATION_CONSTANT {5.74};

/// The same for carbon dioxide.
inline constexpr double CARBON_DIOXIDE_RADIATION_CONSTANT {4.0};

/// sigma T^4, W/m^2, from K.
template <std::floating_point Field>
Field black_body_heat_flux(const Field temperature)
{
  const Field square {temperature * temperature};
  return static_cast<Field>(STEFAN_BOLTZMANN_CONSTANT) * square * square;
}

/// Heat flux in W/m^2 into a black, cold wall, Eqs. (5.1) and (5.2). Static
/// temperature of the gas in K, partial pressures in Pa, local radius of the
/// chamber in m. Never more than a black body of the temperature of the gas.
template <std::floating_point Field>
Field gas_radiative_heat_flux(
  const Field temperature,
  const Field steam_partial_pressure,
  const Field carbon_dioxide_partial_pressure,
  const Field local_radius)
{
  const Field bar {static_cast<Field>(1.0e5)};
  const auto depth = [&](const Field partial_pressure)
  {
    return std::pow(
      partial_pressure * local_radius / bar,
      static_cast<Field>(0.3));
  };
  const Field emission {
    static_cast<Field>(STEAM_RADIATION_CONSTANT) *
      depth(steam_partial_pressure) +
    static_cast<Field>(CARBON_DIOXIDE_RADIATION_CONSTANT) *
      depth(carbon_dioxide_partial_pressure)};
  const Field hundreds {temperature / static_cast<Field>(100)};
  return std::min(
    emission * std::pow(hundreds, static_cast<Field>(3.5)),
    black_body_heat_flux(temperature));
}

} // namespace Cooling
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_GAS_RADIATION_H
