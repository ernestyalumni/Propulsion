//------------------------------------------------------------------------------
/// \file Reactants.h
/// \brief What flows into a chamber: the atoms and the enthalpy of a kilogram.
///
/// Derivation: documents/derivations/ChemicalEquilibrium.md, section 3; an
/// equation number in parentheses is one of that note. Assigned enthalpies of
/// the liquids: NASA/TP-2002-211556, Table B3. Mixtures: NASA RP-1311, Eqs.
/// 9.1-9.7 (pp. 41-42).
/// Rust twin: cosmos_propulsion::liquid_engine::thermochemistry::reactants.
///
/// The factories validate, throw and belong to the host. `blended` and the
/// other marked functions run inside a CUDA kernel.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_REACTANTS_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_REACTANTS_H

#include "Propulsion/LiquidRocketEngine/Thermochemistry/GasState.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/NasaPolynomial.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Species.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Thermochemistry
{

/// A liquid reactant as NASA assigns it.
struct LiquidPropellant
{
  double atoms[ELEMENT_COUNT]; ///< C, H, O, N of the formula
  double molar_enthalpy; ///< J/mol, on the scale of the heats of formation
  double temperature; ///< K, where that enthalpy holds
};

/// O2(L) at its boiling point.
inline constexpr LiquidPropellant LIQUID_OXYGEN {
  {0.0, 0.0, 2.0, 0.0}, -12979.0, 90.170};

/// CH4(L) at its boiling point.
inline constexpr LiquidPropellant LIQUID_METHANE {
  {1.0, 4.0, 0.0, 0.0}, -89233.0, 111.643};

/// H2(L) at its boiling point: parahydrogen.
inline constexpr LiquidPropellant LIQUID_HYDROGEN {
  {0.0, 2.0, 0.0, 0.0}, -9012.0, 20.270};

/// RP-1 as the formula CH1.95.
inline constexpr LiquidPropellant RP_1 {
  {1.0, 1.95, 0.0, 0.0}, -24717.7, 298.150};

/// A kilogram of something that flows into a chamber. Equilibrium remembers
/// nothing else of it.
template <std::floating_point Field = double>
struct PropellantStream
{
  Field element_amounts[ELEMENT_COUNT]; ///< C, H, O, N in mol/kg
  Field specific_enthalpy; ///< J/kg, on the scale of the heats of formation

  /// `atoms` of C, H, O and N in a molecule or a formula unit, which need not
  /// be whole numbers, and its enthalpy in J/mol. Throws std::invalid_argument
  /// for a negative count, no atoms, or an enthalpy that is not finite.
  static PropellantStream from_formula(
    const Field (&atoms)[ELEMENT_COUNT],
    const Field molar_enthalpy)
  {
    const Field zero {static_cast<Field>(0)};
    Field molar_mass {zero};
    for (int i {0}; i < ELEMENT_COUNT; ++i)
    {
      if (!(atoms[i] >= zero) || !std::isfinite(atoms[i]))
      {
        throw std::invalid_argument(
          "a formula needs atom counts that are finite and not negative");
      }
      molar_mass += atoms[i] * static_cast<Field>(ATOMIC_MASSES[i]);
    }
    if (!(molar_mass > zero))
    {
      throw std::invalid_argument("a formula needs at least one atom");
    }
    if (!std::isfinite(molar_enthalpy))
    {
      throw std::invalid_argument("the enthalpy of a formula must be finite");
    }
    PropellantStream stream {};
    for (int i {0}; i < ELEMENT_COUNT; ++i)
    {
      stream.element_amounts[i] = atoms[i] / molar_mass;
    }
    stream.specific_enthalpy = molar_enthalpy / molar_mass;
    return stream;
  }

  static PropellantStream from_liquid(const LiquidPropellant& liquid)
  {
    Field atoms[ELEMENT_COUNT] {};
    for (int i {0}; i < ELEMENT_COUNT; ++i)
    {
      atoms[i] = static_cast<Field>(liquid.atoms[i]);
    }
    return from_formula(atoms, static_cast<Field>(liquid.molar_enthalpy));
  }

  static PropellantStream liquid_oxygen()
  {
    return from_liquid(LIQUID_OXYGEN);
  }

  static PropellantStream liquid_methane()
  {
    return from_liquid(LIQUID_METHANE);
  }

  static PropellantStream liquid_hydrogen()
  {
    return from_liquid(LIQUID_HYDROGEN);
  }

  static PropellantStream rp_1()
  {
    return from_liquid(RP_1);
  }

  /// A gas of the table at a temperature in K. Nothing if the temperature lies
  /// outside the range of the table, or if the table leaves the gas out.
  static std::optional<PropellantStream> gas(
    const ThermodynamicTable<Field>& table,
    const Species species,
    const Field temperature)
  {
    const int j {index(species)};
    if (!table.is_included(j) ||
      !(temperature >= table.minimum_temperature()) ||
      !(temperature <= table.maximum_temperature()))
    {
      return std::nullopt;
    }
    Field atoms[ELEMENT_COUNT] {};
    for (int i {0}; i < ELEMENT_COUNT; ++i)
    {
      atoms[i] = table.atoms(j)[i];
    }
    const StandardState<Field> state {table.standard_state(
      j, TemperatureBasis<Field>::at(temperature))};
    return from_formula(
      atoms,
      static_cast<Field>(UNIVERSAL_GAS_CONSTANT) * temperature *
        state.enthalpy);
  }

  /// The result of one chamber as the inlet of the next.
  COSMOS_HOST_DEVICE static PropellantStream from_state(
    const GasState<Field>& state)
  {
    PropellantStream stream {};
    for (int i {0}; i < ELEMENT_COUNT; ++i)
    {
      stream.element_amounts[i] = state.element_amounts[i];
    }
    stream.specific_enthalpy = state.specific_enthalpy;
    return stream;
  }

  /// J/kg from a pump or a cooling jacket; negative for a turbine.
  COSMOS_HOST_DEVICE PropellantStream with_added_enthalpy(
    const Field added) const
  {
    PropellantStream stream {*this};
    stream.specific_enthalpy += added;
    return stream;
  }

  /// Eq. (3.2) without a test of the mixture ratio.
  COSMOS_HOST_DEVICE static PropellantStream blended(
    const PropellantStream& oxidizer,
    const PropellantStream& fuel,
    const Field mixture_ratio)
  {
    const Field total {static_cast<Field>(1) + mixture_ratio};
    PropellantStream stream {};
    for (int i {0}; i < ELEMENT_COUNT; ++i)
    {
      stream.element_amounts[i] =
        (mixture_ratio * oxidizer.element_amounts[i] +
          fuel.element_amounts[i]) / total;
    }
    stream.specific_enthalpy =
      (mixture_ratio * oxidizer.specific_enthalpy + fuel.specific_enthalpy) /
      total;
    return stream;
  }

  /// Two streams at a mixture ratio, oxidizer over fuel by mass. Throws
  /// std::invalid_argument unless it is positive and finite.
  static PropellantStream mixed(
    const PropellantStream& oxidizer,
    const PropellantStream& fuel,
    const Field mixture_ratio)
  {
    if (!(mixture_ratio > static_cast<Field>(0)) ||
      !std::isfinite(mixture_ratio))
    {
      throw std::invalid_argument(
        "the mixture ratio must be positive and finite");
    }
    return blended(oxidizer, fuel, mixture_ratio);
  }
};

// A kernel passes it by value.
static_assert(std::is_trivially_copyable_v<PropellantStream<double>>);
static_assert(std::is_trivially_copyable_v<PropellantStream<float>>);

} // namespace Thermochemistry
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_REACTANTS_H
