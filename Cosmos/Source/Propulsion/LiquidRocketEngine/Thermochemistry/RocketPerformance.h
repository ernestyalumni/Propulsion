//------------------------------------------------------------------------------
/// \file RocketPerformance.h
/// \brief Chamber, throat and exit of an ideal rocket whose gas stays in
///   equilibrium or keeps its composition: characteristic velocity, thrust
///   coefficient and specific impulse.
///
/// Derivation: documents/derivations/ChemicalEquilibrium.md, section 6; an
/// equation number in parentheses is one of that note. Throat iteration: NASA
/// RP-1311 Eq. 6.17 (p. 28); first guess of the exit: Eqs. 6.21 and 6.22
/// (p. 29). Frozen and shifting flow: Sutton 9e section 5.3.
/// Rust twin:
/// cosmos_propulsion::liquid_engine::thermochemistry::rocket_performance.
///
/// Every function here runs inside a CUDA kernel.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_ROCKET_PERFORMANCE_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_ROCKET_PERFORMANCE_H

#include "Propulsion/LiquidRocketEngine/Thermochemistry/Equilibrium.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/GasState.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Reactants.h"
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

/// m/s^2, exact by definition (3rd CGPM, 1901).
inline constexpr double STANDARD_GRAVITY {9.80665};

enum class NozzleExitQuantity
{
  AreaRatio, ///< exit area over throat area
  Pressure ///< Pa
};

/// Where the nozzle ends.
template <std::floating_point Field = double>
struct NozzleExit
{
  NozzleExitQuantity quantity;
  Field value;

  COSMOS_HOST_DEVICE static NozzleExit area_ratio(const Field value)
  {
    return NozzleExit {NozzleExitQuantity::AreaRatio, value};
  }

  COSMOS_HOST_DEVICE static NozzleExit pressure(const Field value)
  {
    return NozzleExit {NozzleExitQuantity::Pressure, value};
  }
};

/// How far the composition follows the gas down the nozzle (section 6.4).
enum class ExpansionChemistry
{
  Shifting, ///< equilibrium everywhere
  FrozenFromChamber, ///< the composition of the chamber
  FrozenFromThroat ///< equilibrium to the throat, then fixed
};

template <std::floating_point Field = double>
struct NozzleStation
{
  GasState<Field> state;
  Field velocity; ///< m/s
  Field mach; ///< over the speed of sound of the state
  Field area_ratio; ///< area over throat area

  COSMOS_HOST_DEVICE static NozzleStation failed(const SolutionStatus status)
  {
    return NozzleStation {
      GasState<Field>::failed(status, 0),
      NOT_A_NUMBER<Field>,
      NOT_A_NUMBER<Field>,
      NOT_A_NUMBER<Field>};
  }
};

template <std::floating_point Field = double>
struct RocketPerformance
{
  SolutionStatus status;
  GasState<Field> chamber;
  NozzleStation<Field> throat;
  NozzleStation<Field> exit;
  Field characteristic_velocity; ///< c* = p_c A_t / mdot, m/s, Eq. (6.3)
  /// c_v, thrust in vacuum over mass flow, m/s, Eq. (6.7).
  Field vacuum_exhaust_velocity;

  /// c, thrust over mass flow against an ambient pressure in Pa, of a nozzle
  /// that flows full. m/s.
  COSMOS_HOST_DEVICE Field effective_exhaust_velocity(
    const Field ambient_pressure) const
  {
    return vacuum_exhaust_velocity -
      ambient_pressure / (exit.state.density * exit.velocity);
  }

  COSMOS_HOST_DEVICE Field thrust_coefficient(
    const Field ambient_pressure) const
  {
    return effective_exhaust_velocity(ambient_pressure) /
      characteristic_velocity;
  }

  COSMOS_HOST_DEVICE Field vacuum_thrust_coefficient() const
  {
    return vacuum_exhaust_velocity / characteristic_velocity;
  }

  /// s.
  COSMOS_HOST_DEVICE Field specific_impulse(const Field ambient_pressure) const
  {
    return effective_exhaust_velocity(ambient_pressure) /
      static_cast<Field>(STANDARD_GRAVITY);
  }

  /// s.
  COSMOS_HOST_DEVICE Field vacuum_specific_impulse() const
  {
    return vacuum_exhaust_velocity / static_cast<Field>(STANDARD_GRAVITY);
  }
};

namespace Detail
{

/// The isentrope that starts at rest in the chamber, Eq. (6.1).
template <std::floating_point Field>
struct Expansion
{
  const ThermodynamicTable<Field>* table;
  Field element_amounts[ELEMENT_COUNT];
  Field entropy; ///< s_c, J/(kg K)
  Field stagnation_enthalpy; ///< h_c, J/kg
  CarbonPhase carbon_phase;

  /// The state at a pressure, sought from a neighbour on the isentrope. The
  /// temperature is carried along by (5.6).
  COSMOS_HOST_DEVICE GasState<Field> state_at(
    const Field pressure,
    const GasState<Field>& neighbour,
    const bool frozen) const
  {
    const Field temperature {neighbour.temperature * std::pow(
      pressure / neighbour.pressure,
      neighbour.isentropic_temperature_exponent())};
    const AssignedState<Field> assigned {
      AssignedState<Field>::specific_entropy(entropy)};
    if (frozen)
    {
      return frozen_state(
        *table, neighbour.composition, assigned, pressure, temperature);
    }
    return equilibrium(
      *table,
      element_amounts,
      assigned,
      pressure,
      carbon_phase,
      StartingPoint<Field>::near(neighbour, temperature));
  }

  /// u = sqrt(2 (h_c - h)), zero where round-off makes h larger.
  COSMOS_HOST_DEVICE Field velocity(const GasState<Field>& state) const
  {
    const Field kinetic {stagnation_enthalpy - state.specific_enthalpy};
    return kinetic > static_cast<Field>(0) ?
      std::sqrt(static_cast<Field>(2) * kinetic) : static_cast<Field>(0);
  }
};

/// The largest mass flux on the isentrope (section 6.2).
template <std::floating_point Field>
COSMOS_HOST_DEVICE GasState<Field> throat_state(
  const Expansion<Field>& expansion,
  const GasState<Field>& chamber,
  const bool frozen)
{
  constexpr int maximum_iterations {100};
  const Field one {static_cast<Field>(1)};
  const Field two {static_cast<Field>(2)};
  const Field eps {Utilities::MACHINE_EPSILON<Field>};
  const Field mach_tolerance {std::sqrt(eps)};
  Field lower {static_cast<Field>(0)};
  Field upper {chamber.pressure};
  const Field exponent {chamber.isentropic_exponent};
  Field pressure {chamber.pressure *
    std::pow(two / (exponent + one), exponent / (exponent - one))};
  GasState<Field> state {chamber};
  for (int iteration {0}; iteration < maximum_iterations; ++iteration)
  {
    state = expansion.state_at(pressure, state, frozen);
    if (!state.is_converged())
    {
      return state;
    }
    const Field velocity {expansion.velocity(state)};
    const Field mach_squared {
      velocity * velocity / (state.speed_of_sound * state.speed_of_sound)};
    if (std::fabs(mach_squared - one) <= mach_tolerance)
    {
      return state;
    }
    if (mach_squared > one)
    {
      lower = pressure;
    }
    else
    {
      upper = pressure;
    }
    // The speed of sound jumps where soot appears, and M passes one in the
    // jump: the throat sits at that edge.
    if (upper - lower <= static_cast<Field>(4096) * eps * upper)
    {
      return state;
    }
    // Eq. (6.4).
    Field next {pressure * (one + state.isentropic_exponent * mach_squared) /
      (one + state.isentropic_exponent)};
    if (!(next > lower && next < upper))
    {
      next = (lower + upper) / two;
    }
    pressure = next;
  }
  return GasState<Field>::failed(
    SolutionStatus::NotConverged, maximum_iterations);
}

/// The supersonic state at an area ratio above one (section 6.3).
template <std::floating_point Field>
COSMOS_HOST_DEVICE GasState<Field> exit_state(
  const Expansion<Field>& expansion,
  const GasState<Field>& throat,
  const Field throat_mass_flux,
  const Field chamber_pressure,
  const Field area_ratio,
  const bool frozen)
{
  constexpr int maximum_iterations {200};
  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  const Field two {static_cast<Field>(2)};
  const Field tolerance {
    static_cast<Field>(16384) * Utilities::MACHINE_EPSILON<Field>};
  const Field log_area_ratio {std::log(area_ratio)};
  // Eq. (6.6). x = ln(p_t / p).
  Field x {area_ratio < two ?
    std::sqrt(static_cast<Field>(3.294) * log_area_ratio * log_area_ratio +
      static_cast<Field>(1.535) * log_area_ratio) :
    throat.isentropic_exponent + static_cast<Field>(1.4) * log_area_ratio -
      std::log(chamber_pressure / throat.pressure)};
  Field lower {zero};
  Field upper {zero};
  bool has_upper {false};
  bool upper_is_cold {false};
  if (!(x > zero))
  {
    x = one;
  }
  GasState<Field> warm {throat};
  for (int iteration {0}; iteration < maximum_iterations; ++iteration)
  {
    const GasState<Field> state {expansion.state_at(
      throat.pressure * std::exp(-x), warm, frozen)};
    Field next {zero};
    bool has_next {false};
    if (state.status == SolutionStatus::TemperatureBelowRange)
    {
      upper = x;
      has_upper = true;
      upper_is_cold = true;
    }
    else if (!state.is_converged())
    {
      return state;
    }
    else
    {
      warm = state;
      const Field velocity {expansion.velocity(state)};
      const Field mach_squared {
        velocity * velocity / (state.speed_of_sound * state.speed_of_sound)};
      const Field excess {
        std::log(throat_mass_flux / (state.density * velocity)) -
        log_area_ratio};
      if (std::fabs(excess) <= tolerance)
      {
        return state;
      }
      if (excess < zero)
      {
        lower = x;
      }
      else
      {
        upper = x;
        has_upper = true;
        upper_is_cold = false;
      }
      if (mach_squared > one)
      {
        // Eq. (6.5).
        next = x - excess * state.isentropic_exponent * mach_squared /
          (mach_squared - one);
        has_next = true;
      }
      if (has_upper && !upper_is_cold && upper - lower <= tolerance)
      {
        return state;
      }
    }
    if (has_upper && upper_is_cold && upper - lower <= tolerance)
    {
      return GasState<Field>::failed(
        SolutionStatus::TemperatureBelowRange, iteration + 1);
    }
    if (!has_next || !(next > lower) || (has_upper && !(next < upper)))
    {
      next = has_upper ? (lower + upper) / two : two * x;
    }
    x = next;
  }
  return GasState<Field>::failed(
    SolutionStatus::NotConverged, maximum_iterations);
}

} // namespace Detail

/// The ideal rocket fed by a kilogram of `propellants`, burning at
/// `chamber_pressure` in Pa in a chamber so wide that the gas in it is at rest.
/// A solve that fails gives the whole result its status; the chamber is
/// returned all the same, and the rest is NaN.
template <std::floating_point Field>
COSMOS_HOST_DEVICE RocketPerformance<Field> rocket_performance(
  const ThermodynamicTable<Field>& table,
  const PropellantStream<Field>& propellants,
  const Field chamber_pressure,
  const NozzleExit<Field>& nozzle_exit,
  const ExpansionChemistry chemistry,
  const CarbonPhase carbon_phase)
{
  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  RocketPerformance<Field> result {
    SolutionStatus::NotConverged,
    equilibrium(
      table,
      propellants.element_amounts,
      AssignedState<Field>::specific_enthalpy(propellants.specific_enthalpy),
      chamber_pressure,
      carbon_phase,
      StartingPoint<Field>::cold()),
    NozzleStation<Field>::failed(SolutionStatus::NotConverged),
    NozzleStation<Field>::failed(SolutionStatus::NotConverged),
    NOT_A_NUMBER<Field>,
    NOT_A_NUMBER<Field>};
  const auto fail = [&result](const SolutionStatus status)
  {
    result.status = status;
    result.throat = NozzleStation<Field>::failed(status);
    result.exit = NozzleStation<Field>::failed(status);
    return result;
  };
  if (!result.chamber.is_converged())
  {
    return fail(result.chamber.status);
  }
  const bool by_area {
    nozzle_exit.quantity == NozzleExitQuantity::AreaRatio};
  if (by_area ?
    !(nozzle_exit.value >= one) || !std::isfinite(nozzle_exit.value) :
    !(nozzle_exit.value > zero))
  {
    return fail(SolutionStatus::InvalidInput);
  }

  Detail::Expansion<Field> expansion {};
  expansion.table = &table;
  for (int i {0}; i < ELEMENT_COUNT; ++i)
  {
    expansion.element_amounts[i] = propellants.element_amounts[i];
  }
  expansion.entropy = result.chamber.specific_entropy;
  expansion.stagnation_enthalpy = result.chamber.specific_enthalpy;
  expansion.carbon_phase = carbon_phase;

  const bool frozen_to_throat {
    chemistry == ExpansionChemistry::FrozenFromChamber};
  const GasState<Field> throat {Detail::throat_state(
    expansion,
    frozen_to_throat ?
      Detail::frozen_state_at(
        table,
        result.chamber.composition,
        result.chamber.temperature,
        result.chamber.pressure,
        0) :
      result.chamber,
    frozen_to_throat)};
  if (!throat.is_converged())
  {
    return fail(throat.status);
  }
  const Field throat_velocity {expansion.velocity(throat)};
  const Field throat_mass_flux {throat.density * throat_velocity};

  GasState<Field> exit {throat};
  const bool frozen_to_exit {chemistry != ExpansionChemistry::Shifting};
  if (by_area)
  {
    if (nozzle_exit.value > one)
    {
      exit = Detail::exit_state(
        expansion,
        throat,
        throat_mass_flux,
        chamber_pressure,
        nozzle_exit.value,
        frozen_to_exit);
    }
  }
  else
  {
    if (!(nozzle_exit.value < throat.pressure))
    {
      return fail(SolutionStatus::NotChoked);
    }
    exit = expansion.state_at(nozzle_exit.value, throat, frozen_to_exit);
  }
  if (!exit.is_converged())
  {
    return fail(exit.status);
  }
  const Field exit_velocity {expansion.velocity(exit)};
  const Field exit_mass_flux {exit.density * exit_velocity};
  result.status = SolutionStatus::Converged;
  result.throat = NozzleStation<Field> {
    throat, throat_velocity, throat_velocity / throat.speed_of_sound, one};
  result.exit = NozzleStation<Field> {
    exit,
    exit_velocity,
    exit_velocity / exit.speed_of_sound,
    throat_mass_flux / exit_mass_flux};
  result.characteristic_velocity = chamber_pressure / throat_mass_flux;
  result.vacuum_exhaust_velocity =
    exit_velocity + exit.pressure / exit_mass_flux;
  return result;
}

// A kernel passes these by value.
static_assert(std::is_trivially_copyable_v<NozzleExit<double>>);
static_assert(std::is_trivially_copyable_v<NozzleStation<double>>);
static_assert(std::is_trivially_copyable_v<RocketPerformance<double>>);
static_assert(std::is_trivially_copyable_v<RocketPerformance<float>>);

} // namespace Thermochemistry
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_ROCKET_PERFORMANCE_H
