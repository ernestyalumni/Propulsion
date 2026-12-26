//------------------------------------------------------------------------------
/// \file PerformanceMap.h
/// \brief Ideal performance over mixture ratio and chamber pressure, one
///   independent point at a time.
///
/// Derivation: documents/derivations/ChemicalEquilibrium.md, section 9; an
/// equation number in parentheses is one of that note.
/// Rust twin:
/// cosmos_propulsion::liquid_engine::thermochemistry::performance_map.
///
/// PerformanceMapWork is a batch of Utilities/Batch.h: the host runs it in a
/// loop or on threads, and a CUDA kernel runs it with one point per thread.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_PERFORMANCE_MAP_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_PERFORMANCE_MAP_H

#include "Propulsion/LiquidRocketEngine/Thermochemistry/EffectiveGamma.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Equilibrium.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Reactants.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/RocketPerformance.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/SolutionStatus.h"
#include "Propulsion/LiquidRocketEngine/Thermochemistry/Species.h"
#include "Utilities/Batch.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace Thermochemistry
{

/// What every point of a map shares.
template <std::floating_point Field = double>
struct EngineConcept
{
  PropellantStream<Field> oxidizer;
  PropellantStream<Field> fuel;
  NozzleExit<Field> nozzle_exit;
  ExpansionChemistry chemistry;
  CarbonPhase carbon_phase;
};

template <std::floating_point Field = double>
struct PerformancePoint
{
  SolutionStatus status;
  Field mixture_ratio; ///< oxidizer over fuel by mass
  Field chamber_pressure; ///< Pa
  Field chamber_temperature; ///< K
  Field chamber_molar_mass; ///< kg/mol
  Field characteristic_velocity; ///< m/s
  Field vacuum_exhaust_velocity; ///< m/s
  Field area_ratio;
  Field exit_pressure; ///< Pa
  /// The gamma for FlightEngine, matched by thrust. NaN where none exists,
  /// which is no failure of the point (section 7).
  Field effective_heat_capacity_ratio;
};

/// The body of a kernel: mix, burn, expand, match gamma. `chamber_pressure` in
/// Pa. A mixture ratio that is not positive and finite is InvalidInput. A point
/// that fails is NaN but for its two arguments.
template <std::floating_point Field>
COSMOS_HOST_DEVICE PerformancePoint<Field> performance_point(
  const ThermodynamicTable<Field>& table,
  const EngineConcept<Field>& engine_concept,
  const Field mixture_ratio,
  const Field chamber_pressure)
{
  const Field nan {NOT_A_NUMBER<Field>};
  PerformancePoint<Field> point {
    SolutionStatus::InvalidInput,
    mixture_ratio,
    chamber_pressure,
    nan, nan, nan, nan, nan, nan, nan};
  if (!(mixture_ratio > static_cast<Field>(0)) ||
    !std::isfinite(mixture_ratio))
  {
    return point;
  }
  const RocketPerformance<Field> performance {rocket_performance(
    table,
    PropellantStream<Field>::blended(
      engine_concept.oxidizer, engine_concept.fuel, mixture_ratio),
    chamber_pressure,
    engine_concept.nozzle_exit,
    engine_concept.chemistry,
    engine_concept.carbon_phase)};
  point.status = performance.status;
  if (performance.status != SolutionStatus::Converged)
  {
    return point;
  }
  point.chamber_temperature = performance.chamber.temperature;
  point.chamber_molar_mass = performance.chamber.molar_mass;
  point.characteristic_velocity = performance.characteristic_velocity;
  point.vacuum_exhaust_velocity = performance.vacuum_exhaust_velocity;
  point.area_ratio = performance.exit.area_ratio;
  point.exit_pressure = performance.exit.state.pressure;
  point.effective_heat_capacity_ratio = heat_capacity_ratio_for_thrust(
    performance.vacuum_thrust_coefficient(), performance.exit.area_ratio);
  return point;
}

/// The map as a batch, Eq. (9.1): the mixture ratio runs fastest. On a device
/// every pointer is a device address.
template <std::floating_point Field = double>
struct PerformanceMapWork
{
  const ThermodynamicTable<Field>* table;
  EngineConcept<Field> engine_concept;
  const Field* mixture_ratios;
  int mixture_ratio_count;
  const Field* chamber_pressures; ///< Pa
  PerformancePoint<Field>* points;

  COSMOS_HOST_DEVICE void operator()(const int index) const
  {
    points[index] = performance_point(
      *table,
      engine_concept,
      mixture_ratios[index % mixture_ratio_count],
      chamber_pressures[index / mixture_ratio_count]);
  }
};

/// Fills points[k_p n_r + k_r] with the performance at mixture_ratios[k_r] and
/// chamber_pressures[k_p]. Host only. Throws std::invalid_argument unless there
/// is room for exactly n_r n_p points.
template <std::floating_point Field>
void performance_map(
  const ThermodynamicTable<Field>& table,
  const EngineConcept<Field>& engine_concept,
  const std::span<const std::type_identity_t<Field>> mixture_ratios,
  const std::span<const std::type_identity_t<Field>> chamber_pressures,
  const std::span<PerformancePoint<std::type_identity_t<Field>>> points)
{
  if (points.size() != mixture_ratios.size() * chamber_pressures.size())
  {
    throw std::invalid_argument(
      "a map needs one point for each mixture ratio and chamber pressure");
  }
  Utilities::run_batch(
    PerformanceMapWork<Field> {
      &table,
      engine_concept,
      mixture_ratios.data(),
      static_cast<int>(mixture_ratios.size()),
      chamber_pressures.data(),
      points.data()},
    static_cast<int>(points.size()));
}

// A kernel takes these by value.
static_assert(std::is_trivially_copyable_v<EngineConcept<double>>);
static_assert(std::is_trivially_copyable_v<PerformancePoint<double>>);
static_assert(std::is_trivially_copyable_v<PerformanceMapWork<double>>);
static_assert(std::is_trivially_copyable_v<PerformanceMapWork<float>>);

} // namespace Thermochemistry
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_THERMOCHEMISTRY_PERFORMANCE_MAP_H
