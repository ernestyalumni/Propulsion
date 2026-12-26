//------------------------------------------------------------------------------
/// \file Preburner.h
/// \brief Two descriptions of a fuel-rich gas generator that is not in
///   equilibrium: all oxygen burns and the rest of the fuel stays inert, or a
///   core in equilibrium is diluted by inert fuel.
///
/// Derivation: documents/derivations/ChemicalEquilibrium.md, section 8; an
/// equation number in parentheses is one of that note, and section 8.5 says
/// which description to use when. The third description is `equilibrium`.
/// Rust twin: cosmos_propulsion::liquid_engine::thermochemistry::preburner.
///
/// Every function here runs inside a CUDA kernel.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_PREBURNER_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_PREBURNER_H

#include "Propulsion/LiquidRocketEngine/Thermochemistry/Equilibrium.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/GasState.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Reactants.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/SolutionStatus.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Species.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Thermochemistry
{

/// An estimate. The mixture ratio of the core whose dilution by inert methane
/// gives the gas of 36 finite-rate runs (1.74 to 1.99) and, on average, the
/// measured temperatures of 21 gas generator tests (sections 8.3 and 8.4).
inline constexpr double METHANE_CORE_MIXTURE_RATIO {1.9};

namespace Detail
{

/// How far the atoms of a stream may be from those of the gas it is said to
/// be, relative.
inline constexpr double ATOM_TOLERANCE {1.0e-6};

/// K, where the search for the temperature of a preburner gas begins.
inline constexpr double PREBURNER_FIRST_TEMPERATURE {1000.0};

/// True if `amounts` in mol/kg are the C, H, O and N of so many moles of j.
template <std::floating_point Field>
COSMOS_HOST_DEVICE bool are_atoms_of(
  const ThermodynamicTable<Field>& table,
  const int j,
  const Field moles,
  const Field (&amounts)[ELEMENT_COUNT])
{
  for (int i {0}; i < ELEMENT_COUNT; ++i)
  {
    const Field expected {table.atoms(j)[i] * moles};
    if (!(std::fabs(amounts[i] - expected) <=
      static_cast<Field>(ATOM_TOLERANCE) * moles))
    {
      return false;
    }
  }
  return true;
}

} // namespace Detail

/// The gas in which all oxygen has gone to CO2 and H2O and the excess fuel only
/// takes up heat, Eq. (8.2), at the enthalpy of `propellants` and a pressure in
/// Pa. With too much oxygen the oxygen is left; nitrogen stays N2. `fuel` is a
/// gas of the table made of hydrogen, or of carbon and hydrogen, and the carbon
/// of the mixture must be that of its hydrogen; else InvalidInput. So is a
/// product that the table leaves out.
template <std::floating_point Field>
COSMOS_HOST_DEVICE GasState<Field> complete_combustion(
  const ThermodynamicTable<Field>& table,
  const PropellantStream<Field>& propellants,
  const Species fuel,
  const Field pressure)
{
  const Field zero {static_cast<Field>(0)};
  const Field two {static_cast<Field>(2)};
  const int fuel_index {index(fuel)};
  const Field* const atoms {table.atoms(fuel_index)};
  const Field carbon {atoms[CARBON]};
  const Field hydrogen {atoms[HYDROGEN]};
  const Field (&amounts)[ELEMENT_COUNT] {propellants.element_amounts};
  if (!(hydrogen > zero) || atoms[OXYGEN] > zero || atoms[NITROGEN] > zero)
  {
    return GasState<Field>::failed(SolutionStatus::InvalidInput, 0);
  }
  for (int i {0}; i < ELEMENT_COUNT; ++i)
  {
    if (!(amounts[i] >= zero))
    {
      return GasState<Field>::failed(SolutionStatus::InvalidInput, 0);
    }
  }
  const Field fuel_amount {amounts[HYDROGEN] / hydrogen};
  if (!(fuel_amount > zero) ||
    !(std::fabs(amounts[CARBON] - carbon * fuel_amount) <=
      static_cast<Field>(Detail::ATOM_TOLERANCE) * carbon * fuel_amount))
  {
    return GasState<Field>::failed(SolutionStatus::InvalidInput, 0);
  }
  // Oxygen atoms for one mole of fuel.
  const Field demand {two * carbon + hydrogen / two};
  const Field supplied {amounts[OXYGEN] / demand};
  const Field burnt {supplied < fuel_amount ? supplied : fuel_amount};
  const Field oxygen_left {(amounts[OXYGEN] - demand * burnt) / two};
  Field moles[SPECIES_COUNT] {};
  moles[index(Species::CarbonDioxide)] = carbon * burnt;
  moles[index(Species::Water)] = hydrogen / two * burnt;
  moles[index(Species::Oxygen)] = oxygen_left > zero ? oxygen_left : zero;
  moles[index(Species::Nitrogen)] = amounts[NITROGEN] / two;
  moles[fuel_index] += fuel_amount - burnt;
  Composition<Field> composition {};
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    composition.gas_amount += moles[j];
  }
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    composition.mole_fractions[j] = moles[j] / composition.gas_amount;
  }
  return frozen_state(
    table,
    composition,
    AssignedState<Field>::specific_enthalpy(propellants.specific_enthalpy),
    pressure,
    static_cast<Field>(Detail::PREBURNER_FIRST_TEMPERATURE));
}

/// A core that burns to equilibrium at `core_mixture_ratio`, diluted without
/// reaction by the rest of the fuel, Eq. (8.3). `pressure` in Pa. At or above
/// the core's mixture ratio everything reacts. The state is always that of a
/// frozen mixture, so its derivatives are continuous there. The stream `fuel`
/// must hold the atoms of the gas `fuel_species`; else InvalidInput. A core
/// that fails gives its status.
template <std::floating_point Field>
COSMOS_HOST_DEVICE GasState<Field> diluted_core(
  const ThermodynamicTable<Field>& table,
  const PropellantStream<Field>& oxidizer,
  const PropellantStream<Field>& fuel,
  const Species fuel_species,
  const Field mixture_ratio,
  const Field core_mixture_ratio,
  const Field pressure)
{
  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  const int fuel_index {index(fuel_species)};
  const Field fuel_amount {one / table.molar_mass(fuel_index)};
  if (!(mixture_ratio > zero) || !std::isfinite(mixture_ratio) ||
    !(core_mixture_ratio > zero) || !std::isfinite(core_mixture_ratio) ||
    !table.is_included(fuel_index) || !Detail::are_atoms_of(
      table, fuel_index, fuel_amount, fuel.element_amounts))
  {
    return GasState<Field>::failed(SolutionStatus::InvalidInput, 0);
  }
  const Field core_ratio {mixture_ratio > core_mixture_ratio ?
    mixture_ratio : core_mixture_ratio};
  const PropellantStream<Field> core_propellants {
    PropellantStream<Field>::blended(oxidizer, fuel, core_ratio)};
  const GasState<Field> core {equilibrium(
    table,
    core_propellants.element_amounts,
    AssignedState<Field>::specific_enthalpy(
      core_propellants.specific_enthalpy),
    pressure,
    CarbonPhase::GasOnly,
    StartingPoint<Field>::cold())};
  if (!core.is_converged())
  {
    return core;
  }
  const Field core_mass {
    mixture_ratio * (one + core_ratio) / (core_ratio * (one + mixture_ratio))};
  const Field diluent {(one - core_mass) * fuel_amount};
  Composition<Field> composition {};
  composition.gas_amount = core_mass * core.composition.gas_amount + diluent;
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    Field moles {core_mass * core.composition.gas_amount *
      core.composition.mole_fractions[j]};
    if (j == fuel_index)
    {
      moles += diluent;
    }
    composition.mole_fractions[j] = moles / composition.gas_amount;
  }
  const PropellantStream<Field> whole {
    PropellantStream<Field>::blended(oxidizer, fuel, mixture_ratio)};
  return frozen_state(
    table,
    composition,
    AssignedState<Field>::specific_enthalpy(whole.specific_enthalpy),
    pressure,
    static_cast<Field>(Detail::PREBURNER_FIRST_TEMPERATURE));
}

} // namespace Thermochemistry
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_PREBURNER_H
