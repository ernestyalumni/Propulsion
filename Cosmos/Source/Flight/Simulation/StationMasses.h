//------------------------------------------------------------------------------
/// \file StationMasses.h
/// \brief Mass lumped at the stations where the bending moment is recorded.
///
/// Derivation: documents/derivations/SixDegreeOfFreedomFlight.md, equation
/// (9.1). Rust twin: cosmos_flight::simulation::vehicle::StationMasses.
//------------------------------------------------------------------------------
#ifndef FLIGHT_SIMULATION_STATION_MASSES_H
#define FLIGHT_SIMULATION_STATION_MASSES_H

#include "Flight/Simulation/Capacities.h"

#include <concepts>
#include <type_traits>

namespace Flight
{
namespace Simulation
{

/// Mass and transverse inertia at the load stations, entry by entry.
template <std::floating_point Field = double>
struct StationMasses
{
  /// kg.
  Field mass[LOAD_STATION_CAPACITY];
  /// What a station needs besides its mass so that the inertia of the whole
  /// across the axis is right, kg m^2. It can be negative: masses moved apart
  /// to two stations have too much.
  Field rotary_inertia[LOAD_STATION_CAPACITY];

  COSMOS_HOST_DEVICE static StationMasses zero()
  {
    StationMasses masses;
    for (int j {0}; j < LOAD_STATION_CAPACITY; ++j)
    {
      masses.mass[j] = static_cast<Field>(0);
      masses.rotary_inertia[j] = static_cast<Field>(0);
    }
    return masses;
  }

  /// Splits `added` (kg) at `station` (m) between the two load stations around
  /// it. Mass, first moment and moment of inertia stay what they are: equation
  /// (9.1) of the note. `own_inertia` (kg m^2) is that of the mass about its
  /// own centre. There are `count` load stations, at least two.
  COSMOS_HOST_DEVICE void add(
    const Field added,
    const Field own_inertia,
    const Field station,
    const Field* const load_stations,
    const int count)
  {
    int index {0};
    while (index + 2 < count && station >= load_stations[index + 1])
    {
      ++index;
    }
    const Field lower {load_stations[index]};
    const Field upper {load_stations[index + 1]};
    const Field fraction {(station - lower) / (upper - lower)};
    const Field rest {static_cast<Field>(1) - fraction};
    const Field rotary {
      own_inertia - added * (station - lower) * (upper - station)};
    mass[index] += added * rest;
    rotary_inertia[index] += rotary * rest;
    mass[index + 1] += added * fraction;
    rotary_inertia[index + 1] += rotary * fraction;
  }
};

static_assert(std::is_trivially_copyable_v<StationMasses<double>>);
static_assert(std::is_aggregate_v<StationMasses<double>>);

} // namespace Simulation
} // namespace Flight

#endif // FLIGHT_SIMULATION_STATION_MASSES_H
