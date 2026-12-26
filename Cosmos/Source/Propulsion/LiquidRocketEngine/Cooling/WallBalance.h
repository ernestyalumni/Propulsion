//------------------------------------------------------------------------------
/// \file WallBalance.h
/// \brief The wall temperatures at which the gas gives what the coolant takes.
///
/// Derivation: documents/derivations/RegenerativeCooling.md, section 9. Three
/// resistances in series, Sutton 9e Eqs. 8-14 to 8-18 (pp. 311-312), Humble Eq.
/// 3.184 (p. 133), solved with coefficients and a conductivity that depend on
/// the wall temperatures.
/// Rust twin: cosmos_propulsion::liquid_engine::cooling::wall_balance.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_WALL_BALANCE_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_WALL_BALANCE_H

#include "Numerical/RootFinding/BracketedRoot.h"
#include "Propulsion/LiquidRocketEngine/Cooling/CoolingError.h"
#include "Propulsion/LiquidRocketEngine/Cooling/WallConduction.h"

#include <algorithm>
#include <cmath>
#include <concepts>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Cooling
{

/// Calls of the balance that Brent's method may make. Chosen: twice what
/// bisection alone needs.
inline constexpr int MAXIMUM_ROOT_ITERATIONS {200};

/// Relative difference between the two heat fluxes at the balance. Rounding
/// stays far below it. Chosen: a jump of the coolant side that is smaller than
/// this does not matter beside the error of any correlation.
inline constexpr double LARGEST_IMBALANCE {1.0e-3};

/// Doublings of the upper end of the search. Chosen: a factor of a million.
inline constexpr int MAXIMUM_DOUBLINGS {20};

/// Heat flux and temperatures on both faces of the liner.
template <std::floating_point Field = double>
struct WallBalance
{
  Field heat_flux; ///< into the gas-side surface, W/m^2
  Field gas_side_temperature; ///< K
  Field coolant_side_temperature; ///< K
};

/// The first of start, 2 start, 4 start ... at which a falling `excess` is not
/// positive.
template <std::floating_point Field, std::invocable<Field> Excess>
Field upper_bound_of_root(Excess&& excess, const Field start)
{
  Field upper {start};
  for (int j {0}; j < MAXIMUM_DOUBLINGS; ++j)
  {
    if (excess(upper) <= static_cast<Field>(0))
    {
      return upper;
    }
    upper *= static_cast<Field>(2);
  }
  throw typename CoolingError<Field>::DidNotConverge {};
}

/// The root of a falling `excess` between two temperatures in K, to the last
/// digit. An error that `excess` throws passes through.
template <std::floating_point Field, std::invocable<Field> Excess>
Field root_of_falling_excess(
  Excess&& excess,
  const Field lower,
  const Field upper)
{
  using RootError = Numerical::RootFinding::BracketedRootError<Field>;
  try
  {
    return Numerical::RootFinding::brent_root<Field>(
      excess,
      lower,
      upper,
      static_cast<Field>(0),
      MAXIMUM_ROOT_ITERATIONS);
  }
  catch (const typename RootError::NotBracketed&)
  {
    throw typename CoolingError<Field>::DidNotConverge {};
  }
  catch (const typename RootError::NotANumber&)
  {
    throw typename CoolingError<Field>::DidNotConverge {};
  }
  catch (const typename RootError::DidNotConverge&)
  {
    throw typename CoolingError<Field>::DidNotConverge {};
  }
}

/// Solves the balance of one station, Eq. (9.1).
///
/// `gas_heat_flux` gives the heat flux in W/m^2 from the temperature of the
/// gas-side surface in K, and falls with it. `coolant_heat_flux` gives the
/// flux that the coolant takes, W/m^2 of the gas-side surface, from the
/// temperature of the channel floor in K; it is zero at the bulk temperature
/// and rises. If it jumps over the balance there is none, and that is an
/// error. `thickness` in m may be zero.
template <
  std::floating_point Field,
  std::invocable<Field> GasHeatFlux,
  std::invocable<Field> CoolantHeatFlux>
WallBalance<Field> solve_wall_balance(
  GasHeatFlux&& gas_heat_flux,
  const Field adiabatic_wall_temperature,
  const WallConductivity<Field>& conductivity,
  const Field thickness,
  CoolantHeatFlux&& coolant_heat_flux,
  const Field bulk_temperature)
{
  using Error = CoolingError<Field>;
  positive("adiabatic wall temperature", adiabatic_wall_temperature);
  positive("bulk temperature", bulk_temperature);
  not_negative("liner thickness", thickness);
  if (!(gas_heat_flux(bulk_temperature) > static_cast<Field>(0)))
  {
    throw typename Error::WallNotHeated {
      adiabatic_wall_temperature, bulk_temperature};
  }
  const auto surface_over = [&](const Field floor, const Field taken)
  {
    return conductivity.hot_side_temperature(floor, taken * thickness);
  };
  const auto excess = [&](const Field floor) -> Field
  {
    const Field taken {coolant_heat_flux(floor)};
    return gas_heat_flux(surface_over(floor, taken)) - taken;
  };
  const Field upper {upper_bound_of_root(
    excess,
    std::max(
      adiabatic_wall_temperature,
      static_cast<Field>(2) * bulk_temperature))};
  const Field floor {root_of_falling_excess(excess, bulk_temperature, upper)};
  const Field taken {coolant_heat_flux(floor)};
  const Field surface {surface_over(floor, taken)};
  conductivity.check_temperature(floor);
  conductivity.check_temperature(surface);
  const Field heat_flux {gas_heat_flux(surface)};
  // A search that halves its interval also ends where the function jumps.
  if (!(std::abs(heat_flux - taken) <=
    static_cast<Field>(LARGEST_IMBALANCE) * std::abs(heat_flux)))
  {
    throw typename Error::HeatFluxJumps {floor};
  }
  return {heat_flux, surface, floor};
}

} // namespace Cooling
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_COOLING_WALL_BALANCE_H
