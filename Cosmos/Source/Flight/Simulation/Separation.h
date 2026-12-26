//------------------------------------------------------------------------------
/// \file Separation.h
/// \brief One vehicle becomes two. Host only.
///
/// Derivation: documents/derivations/SixDegreeOfFreedomFlight.md, section 12.
/// Rust twin: cosmos_flight::simulation::separation.
//------------------------------------------------------------------------------
#ifndef FLIGHT_SIMULATION_SEPARATION_H
#define FLIGHT_SIMULATION_SEPARATION_H

#include "Dynamics/FlexibleBody/Separation.h"
#include "Flight/Simulation/VehicleState.h"

#include <concepts>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace Flight
{
namespace Simulation
{

/// How a vehicle that flies on its own was a part of another one. The axes of
/// both must be parallel in the undeformed vehicle; their origins may differ.
template <std::floating_point Field, int M>
struct SeparatedPart
{
  /// The part, built on its own with its own O.
  const FlightVehicle<Field, M>& vehicle;
  /// The particles of the structure that the part was built from.
  std::span<const MassParticle<Field, M>> structure;
  /// For each tank of the part, the index of the same tank in the whole
  /// vehicle, with the same knots.
  std::span<const int> tanks;
  /// The same for engines, and for flaps and fins.
  std::span<const int> engines;
  std::span<const int> surfaces;
};

/// The state of `part` at the moment it lets go of `whole`, without an impulse
/// at the joint. Its filters start anew.
///
/// `structure_of_part` are the particles of the structure of the whole vehicle
/// that are those of the part, in the same order and with the same masses. The
/// part keeps the linear and angular momentum its particles had. See
/// Dynamics::FlexibleBody::separated_state for what happens to the energy.
///
/// Throws std::invalid_argument for a list with another length than the part
/// has members, an index beyond the members of the whole, tanks with different
/// knots, and what separated_state refuses.
template <std::floating_point Field, int N, int M>
VehicleState<Field, M> separate(
  const FlightVehicle<Field, N>& whole,
  const VehicleState<Field, N>& state,
  const Field dry_mass_factor,
  const std::span<const MassParticle<Field, N>> structure_of_part,
  const SeparatedPart<Field, M>& part)
{
  using Details::require;
  const FlightVehicle<Field, M>& vehicle {part.vehicle};
  const auto surface_count = [](const auto& of)
  {
    return of.has_aerodynamics ? of.aerodynamics.surface_count : 0;
  };
  const auto fits = [](
    const std::span<const int> indices, const int count, const int of)
  {
    bool result {indices.size() == static_cast<std::size_t>(count)};
    for (const int index : indices)
    {
      result = result && index >= 0 && index < of;
    }
    return result;
  };
  require(
    part.structure.size() == structure_of_part.size() &&
      fits(part.tanks, vehicle.tank_count, whole.tank_count) &&
      fits(part.engines, vehicle.engine_count, whole.engine_count) &&
      fits(part.surfaces, surface_count(vehicle), surface_count(whole)),
    "the lists of a part do not match its members");
  for (std::size_t own {0}; own < part.tanks.size(); ++own)
  {
    const FlightTank<Field, M>& a {vehicle.tanks[own]};
    const FlightTank<Field, N>& b {whole.tanks[part.tanks[own]]};
    bool is_same {a.knot_count == b.knot_count};
    for (int k {0}; is_same && k < a.knot_count; ++k)
    {
      is_same = a.knots[k].mass == b.knots[k].mass;
    }
    require(is_same, "a tank of the part has other knots than in the whole");
  }

  const auto structure_with_factor = [dry_mass_factor](const auto& particles)
  {
    std::vector result(particles.begin(), particles.end());
    for (auto& particle : result)
    {
      particle.mass = dry_mass_factor * particle.mass;
    }
    return result;
  };
  std::vector<MassParticle<Field, N>> before {
    structure_with_factor(structure_of_part)};
  std::vector<MassParticle<Field, M>> after {
    structure_with_factor(part.structure)};
  for (std::size_t own {0}; own < part.tanks.size(); ++own)
  {
    const int index {part.tanks[own]};
    whole.tanks[index].append_particles(state.propellant[index], before);
    vehicle.tanks[own].append_particles(state.propellant[index], after);
  }
  FlexibleState<Field, M> motion;
  require(
    Dynamics::FlexibleBody::separated_state(
      state.motion, before.data(), static_cast<int>(before.size()),
      after.data(), static_cast<int>(after.size()), motion) ==
      Dynamics::FlexibleBody::FlexibleBodyError::None,
    "the particles of the part do not match, or have no state");

  Field propellant[TANK_CAPACITY];
  vehicle.dry_tanks(propellant);
  auto result = VehicleState<Field, M>::make(state.time, motion, propellant);
  for (std::size_t own {0}; own < part.tanks.size(); ++own)
  {
    result.propellant[own] = state.propellant[part.tanks[own]];
    result.tank_is_dry[own] = state.tank_is_dry[part.tanks[own]];
  }
  for (std::size_t own {0}; own < part.engines.size(); ++own)
  {
    const int index {part.engines[own]};
    result.chamber_pressure[own] = state.chamber_pressure[index];
    result.engine_is_lost[own] = state.engine_is_lost[index];
    result.gimbal[own] = state.gimbal[index];
  }
  for (std::size_t own {0}; own < part.surfaces.size(); ++own)
  {
    result.deflection[own] = state.deflection[part.surfaces[own]];
  }
  result.turbulence = state.turbulence;
  result.turbulence_draws = state.turbulence_draws;
  result.control_periods = state.control_periods;
  return result;
}

} // namespace Simulation
} // namespace Flight

#endif // FLIGHT_SIMULATION_SEPARATION_H
