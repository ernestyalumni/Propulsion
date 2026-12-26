//------------------------------------------------------------------------------
/// \file GasState.h
/// \brief A combustion gas at one temperature and pressure, and the gas whose
///   composition is held while its temperature is found.
///
/// Derivation: documents/derivations/ChemicalEquilibrium.md, section 5; an
/// equation number in parentheses is one of that note. Entropy of a gas in a
/// mixture: Sutton 9e Eq. 5-17.
/// Rust twin: cosmos_propulsion::liquid_engine::thermochemistry::gas_state.
///
/// Every function here runs inside a CUDA kernel.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_GAS_STATE_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_GAS_STATE_H

#include "Propulsion/LiquidRocketEngine/Thermochemistry/NasaPolynomial.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/SolutionStatus.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Species.h"
#include "Utilities/HostDevice.h"
#include "Utilities/MachineEpsilon.h"

#include <cmath>
#include <concepts>
#include <type_traits>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Thermochemistry
{

enum class AssignedQuantity
{
  Temperature, ///< K
  SpecificEnthalpy, ///< J/kg, on the scale of the heats of formation
  SpecificEntropy ///< J/(kg K)
};

/// What is known of a state besides its pressure.
template <std::floating_point Field = double>
struct AssignedState
{
  AssignedQuantity quantity;
  Field value;

  COSMOS_HOST_DEVICE static AssignedState temperature(const Field value)
  {
    return AssignedState {AssignedQuantity::Temperature, value};
  }

  COSMOS_HOST_DEVICE static AssignedState specific_enthalpy(const Field value)
  {
    return AssignedState {AssignedQuantity::SpecificEnthalpy, value};
  }

  COSMOS_HOST_DEVICE static AssignedState specific_entropy(const Field value)
  {
    return AssignedState {AssignedQuantity::SpecificEntropy, value};
  }
};

/// What a kilogram of mixture is made of.
template <std::floating_point Field = double>
struct Composition
{
  Field mole_fractions[SPECIES_COUNT]; ///< of the gas
  Field gas_amount; ///< mol/kg, all gases together
  Field graphite_amount; ///< mol/kg
};

/// Moles of C, H, O and N atoms in a kilogram of mixture.
template <std::floating_point Field = double>
struct ElementAmounts
{
  Field amounts[ELEMENT_COUNT]; ///< mol/kg
};

template <std::floating_point Field = double>
struct GasState
{
  SolutionStatus status;
  int iteration_count;
  Field temperature; ///< K
  Field pressure; ///< Pa
  Composition<Field> composition;
  Field element_amounts[ELEMENT_COUNT]; ///< mol/kg
  /// pi_i = lambda_i / (R T). Zero for an absent element and in a frozen gas.
  Field element_potentials[ELEMENT_COUNT];
  Field molar_mass; ///< kg/mol, of the gas
  Field density; ///< kg/m^3, the volume of graphite neglected
  Field specific_enthalpy; ///< J/kg
  Field specific_entropy; ///< J/(kg K)
  Field frozen_heat_capacity; ///< J/(kg K), composition fixed
  Field heat_capacity; ///< J/(kg K), composition following
  Field thermal_expansion; ///< alpha = (d ln v / d ln T)_p
  Field compressibility; ///< kappa = -(d ln v / d ln p)_T
  Field isentropic_exponent; ///< gamma_s = (d ln p / d ln rho)_s
  Field speed_of_sound; ///< m/s
  /// Above one the gas is supersaturated with carbon.
  Field graphite_activity;
  /// Above one water would condense. Zero above 600 K, where its data end.
  Field liquid_water_activity;

  /// NaN in every number, so that nobody can take it for a state.
  COSMOS_HOST_DEVICE static GasState failed(
    const SolutionStatus status,
    const int iteration_count)
  {
    const Field nan {NOT_A_NUMBER<Field>};
    GasState state {};
    state.status = status;
    state.iteration_count = iteration_count;
    state.temperature = nan;
    state.pressure = nan;
    for (int j {0}; j < SPECIES_COUNT; ++j)
    {
      state.composition.mole_fractions[j] = nan;
    }
    state.composition.gas_amount = nan;
    state.composition.graphite_amount = nan;
    for (int i {0}; i < ELEMENT_COUNT; ++i)
    {
      state.element_amounts[i] = nan;
      state.element_potentials[i] = nan;
    }
    state.molar_mass = nan;
    state.density = nan;
    state.specific_enthalpy = nan;
    state.specific_entropy = nan;
    state.frozen_heat_capacity = nan;
    state.heat_capacity = nan;
    state.thermal_expansion = nan;
    state.compressibility = nan;
    state.isentropic_exponent = nan;
    state.speed_of_sound = nan;
    state.graphite_activity = nan;
    state.liquid_water_activity = nan;
    return state;
  }

  COSMOS_HOST_DEVICE bool is_converged() const
  {
    return status == SolutionStatus::Converged;
  }

  /// n R in J/(kg K): the gas constant of a kilogram of mixture.
  COSMOS_HOST_DEVICE Field specific_gas_constant() const
  {
    return composition.gas_amount *
      static_cast<Field>(UNIVERSAL_GAS_CONSTANT);
  }

  /// cp_f / (cp_f - n R), Eq. (5.8).
  COSMOS_HOST_DEVICE Field frozen_heat_capacity_ratio() const
  {
    return frozen_heat_capacity /
      (frozen_heat_capacity - specific_gas_constant());
  }

  /// (d ln T / d ln p)_s = n R alpha / cp, Eq. (5.6).
  COSMOS_HOST_DEVICE Field isentropic_temperature_exponent() const
  {
    return specific_gas_constant() * thermal_expansion / heat_capacity;
  }

  /// gamma_s and a from alpha, kappa and cp, Eq. (5.7).
  COSMOS_HOST_DEVICE void set_acoustics()
  {
    isentropic_exponent = static_cast<Field>(1) /
      (compressibility -
        isentropic_temperature_exponent() * thermal_expansion);
    speed_of_sound = std::sqrt(isentropic_exponent * pressure / density);
  }
};

namespace Detail
{

/// h, s and cp_f of a composition at one temperature, per kilogram and over R.
template <std::floating_point Field>
struct MixtureSums
{
  Field heat_capacity; ///< cp_f/R, mol/kg
  Field enthalpy; ///< h/(R T), mol/kg
  Field entropy; ///< s/R, mol/kg
};

/// Eq. (5.1). A species with no moles adds nothing, x ln x being zero there.
template <std::floating_point Field>
COSMOS_HOST_DEVICE MixtureSums<Field> mixture_sums(
  const ThermodynamicTable<Field>& table,
  const Composition<Field>& composition,
  const Field temperature,
  const Field log_pressure_ratio)
{
  const Field zero {static_cast<Field>(0)};
  const TemperatureBasis<Field> basis {
    TemperatureBasis<Field>::at(temperature)};
  Field heat_capacity {zero};
  Field enthalpy {zero};
  Field entropy {zero};
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    const Field x {composition.mole_fractions[j]};
    if (x > zero)
    {
      const StandardState<Field> state {table.standard_state(j, basis)};
      heat_capacity += x * state.heat_capacity;
      enthalpy += x * state.enthalpy;
      entropy += x * (state.entropy - std::log(x) - log_pressure_ratio);
    }
  }
  MixtureSums<Field> sums {
    composition.gas_amount * heat_capacity,
    composition.gas_amount * enthalpy,
    composition.gas_amount * entropy};
  if (composition.graphite_amount > zero)
  {
    const StandardState<Field> graphite {table.graphite(basis)};
    sums.heat_capacity += composition.graphite_amount * graphite.heat_capacity;
    sums.enthalpy += composition.graphite_amount * graphite.enthalpy;
    sums.entropy += composition.graphite_amount * graphite.entropy;
  }
  return sums;
}

} // namespace Detail

/// b_i of a composition, mol/kg, Eq. (4.3).
template <std::floating_point Field>
COSMOS_HOST_DEVICE ElementAmounts<Field> element_amounts_of(
  const ThermodynamicTable<Field>& table,
  const Composition<Field>& composition)
{
  ElementAmounts<Field> result {};
  for (int i {0}; i < ELEMENT_COUNT; ++i)
  {
    Field sum {static_cast<Field>(0)};
    for (int j {0}; j < SPECIES_COUNT; ++j)
    {
      sum += table.atoms(j)[i] * composition.mole_fractions[j];
    }
    result.amounts[i] = composition.gas_amount * sum;
  }
  result.amounts[CARBON] += composition.graphite_amount;
  return result;
}

namespace Detail
{

/// How far a composition may be from one kilogram and its mole fractions from
/// adding to one. Single precision needs this much for 26 terms.
inline constexpr double COMPOSITION_TOLERANCE {1.0e-5};

/// Whether this is a kilogram of gases of the table, and perhaps graphite.
template <std::floating_point Field>
COSMOS_HOST_DEVICE bool is_a_kilogram(
  const ThermodynamicTable<Field>& table,
  const Composition<Field>& composition)
{
  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  const Field tolerance {static_cast<Field>(COMPOSITION_TOLERANCE)};
  Field sum {zero};
  Field molar_mass {zero};
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    const Field x {composition.mole_fractions[j]};
    if (!(x >= zero) || (x > zero && !table.is_included(j)))
    {
      return false;
    }
    sum += x;
    molar_mass += x * table.molar_mass(j);
  }
  const Field mass {composition.gas_amount * molar_mass +
    composition.graphite_amount * table.atomic_mass(CARBON)};
  return composition.graphite_amount >= zero &&
    std::fabs(sum - one) <= tolerance && std::fabs(mass - one) <= tolerance;
}

/// Everything section 5.1 says of a composition at T and p, with the
/// derivatives of the frozen gas, section 5.4.
template <std::floating_point Field>
COSMOS_HOST_DEVICE GasState<Field> frozen_state_at(
  const ThermodynamicTable<Field>& table,
  const Composition<Field>& composition,
  const Field temperature,
  const Field pressure,
  const int iteration_count)
{
  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  const Field gas_constant {static_cast<Field>(UNIVERSAL_GAS_CONSTANT)};
  const MixtureSums<Field> sums {mixture_sums(
    table,
    composition,
    temperature,
    std::log(pressure / static_cast<Field>(STANDARD_PRESSURE)))};
  GasState<Field> state {};
  state.status = SolutionStatus::Converged;
  state.iteration_count = iteration_count;
  state.temperature = temperature;
  state.pressure = pressure;
  state.composition = composition;
  const ElementAmounts<Field> elements {
    element_amounts_of(table, composition)};
  Field molar_mass {zero};
  for (int j {0}; j < SPECIES_COUNT; ++j)
  {
    molar_mass += composition.mole_fractions[j] * table.molar_mass(j);
  }
  for (int i {0}; i < ELEMENT_COUNT; ++i)
  {
    state.element_amounts[i] = elements.amounts[i];
    state.element_potentials[i] = zero;
  }
  state.molar_mass = molar_mass;
  state.density =
    pressure / (composition.gas_amount * gas_constant * temperature);
  state.specific_enthalpy = gas_constant * temperature * sums.enthalpy;
  state.specific_entropy = gas_constant * sums.entropy;
  state.frozen_heat_capacity = gas_constant * sums.heat_capacity;
  state.heat_capacity = state.frozen_heat_capacity;
  state.thermal_expansion = one;
  state.compressibility = one;
  state.set_acoustics();
  state.graphite_activity = zero;
  state.liquid_water_activity = zero;
  return state;
}

} // namespace Detail

/// The state of a gas whose composition is given, at an assigned temperature,
/// enthalpy or entropy and a pressure in Pa. The search for the temperature
/// begins at `first_temperature`, in K, which changes the speed only. A
/// composition that is not a kilogram of gases of the table is InvalidInput.
template <std::floating_point Field>
COSMOS_HOST_DEVICE GasState<Field> frozen_state(
  const ThermodynamicTable<Field>& table,
  const Composition<Field>& composition,
  const AssignedState<Field>& assigned,
  const Field pressure,
  const Field first_temperature)
{
  constexpr int maximum_iterations {100};
  const Field zero {static_cast<Field>(0)};
  const Field gas_constant {static_cast<Field>(UNIVERSAL_GAS_CONSTANT)};
  const Field tolerance {
    static_cast<Field>(4096) * Utilities::MACHINE_EPSILON<Field>};
  if (!(pressure > zero) || !std::isfinite(pressure) ||
    !std::isfinite(assigned.value) ||
    !Detail::is_a_kilogram(table, composition))
  {
    return GasState<Field>::failed(SolutionStatus::InvalidInput, 0);
  }
  Field lower {table.minimum_temperature()};
  Field upper {table.maximum_temperature()};
  if (assigned.quantity == AssignedQuantity::Temperature)
  {
    if (assigned.value < lower)
    {
      return GasState<Field>::failed(SolutionStatus::TemperatureBelowRange, 0);
    }
    if (assigned.value > upper)
    {
      return GasState<Field>::failed(SolutionStatus::TemperatureAboveRange, 0);
    }
    return Detail::frozen_state_at(
      table, composition, assigned.value, pressure, 0);
  }

  const bool by_enthalpy {
    assigned.quantity == AssignedQuantity::SpecificEnthalpy};
  const Field log_pressure_ratio {
    std::log(pressure / static_cast<Field>(STANDARD_PRESSURE))};
  // How far h or s at T lies above what is assigned, over R T or R.
  Field excess {zero};
  Field heat_capacity {zero};
  const auto evaluate = [&](const Field temperature)
  {
    const Detail::MixtureSums<Field> sums {Detail::mixture_sums(
      table, composition, temperature, log_pressure_ratio)};
    heat_capacity = sums.heat_capacity;
    excess = by_enthalpy ?
      sums.enthalpy - assigned.value / (gas_constant * temperature) :
      sums.entropy - assigned.value / gas_constant;
  };

  evaluate(lower);
  if (excess > zero)
  {
    return GasState<Field>::failed(SolutionStatus::TemperatureBelowRange, 0);
  }
  evaluate(upper);
  if (excess < zero)
  {
    return GasState<Field>::failed(SolutionStatus::TemperatureAboveRange, 0);
  }

  // Written so that a NaN becomes the lower end.
  Field temperature {first_temperature > lower ? first_temperature : lower};
  temperature = temperature < upper ? temperature : upper;
  for (int iteration {1}; iteration <= maximum_iterations; ++iteration)
  {
    evaluate(temperature);
    if (excess > zero)
    {
      upper = temperature;
    }
    else
    {
      lower = temperature;
    }
    const Field step {temperature * excess / heat_capacity};
    Field next {temperature - step};
    if (std::fabs(step) <= tolerance * temperature)
    {
      next = next < table.minimum_temperature() ?
        table.minimum_temperature() : next;
      next = next > table.maximum_temperature() ?
        table.maximum_temperature() : next;
      return Detail::frozen_state_at(
        table, composition, next, pressure, iteration);
    }
    if (!(next > lower && next < upper))
    {
      next = (lower + upper) / static_cast<Field>(2);
    }
    temperature = next;
  }
  return GasState<Field>::failed(
    SolutionStatus::NotConverged, maximum_iterations);
}

// A kernel passes these by value.
static_assert(std::is_trivially_copyable_v<AssignedState<double>>);
static_assert(std::is_trivially_copyable_v<Composition<double>>);
static_assert(std::is_trivially_copyable_v<GasState<double>>);
static_assert(std::is_trivially_copyable_v<GasState<float>>);

} // namespace Thermochemistry
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_GAS_STATE_H
