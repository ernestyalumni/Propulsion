//------------------------------------------------------------------------------
/// \file MassProperties.h
/// \brief The vehicle at given propellant masses: integrals, geometric
///   stiffness, slosh, and what drain and exhaust do.
///
/// Derivation: documents/derivations/SixDegreeOfFreedomFlight.md, section 4.
/// Rust twin: cosmos_flight::simulation::mass_properties.
//------------------------------------------------------------------------------
#ifndef FLIGHT_SIMULATION_MASS_PROPERTIES_H
#define FLIGHT_SIMULATION_MASS_PROPERTIES_H

#include "Dynamics/FlexibleBody/InternalFlow.h"
#include "Flight/Simulation/FlightVehicle.h"

#include <concepts>
#include <type_traits>

namespace Flight
{
namespace Simulation
{

using Dynamics::FlexibleBody::InternalFlow;

/// The slosh mass of one tank at one fill.
template <std::floating_point Field = double>
struct SloshParameters
{
  SloshCoordinates coordinates;
  /// kg.
  Field mass;
  /// m.
  Field station;
  /// The coefficients of TankKnot, blended.
  Field stiffness_per_acceleration;
  Field holding_stiffness_per_acceleration;
  Field viscous_damping;
  Field baffle_damping;
  /// m/s^2.
  Field minimum_axial_acceleration;
  bool bulkhead_near_surface;
};

/// Everything about the mass of the vehicle that a step needs.
template <std::floating_point Field, int N>
struct MassProperties
{
  ShapeIntegrals<Field, N> integrals;
  /// G, kg m/([eta_i][eta_j]).
  Field geometric_stiffness[N][N];
  /// False for a tank that is not there or does not slosh.
  bool has_slosh[TANK_CAPACITY];
  SloshParameters<Field> slosh[TANK_CAPACITY];
};

/// total += factor matrix.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE void add_scaled_matrix(
  const Field factor,
  const Field (&matrix)[N][N],
  Field (&total)[N][N])
{
  for (int i {0}; i < N; ++i)
  {
    for (int j {0}; j < N; ++j)
    {
      total[i][j] += factor * matrix[i][j];
    }
  }
}

/// At propellant masses in kg per tank and a factor on the dry mass: equations
/// (4.1), (4.4), (4.7) and (4.8) of the note.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE void mass_properties(
  const FlightVehicle<Field, N>& vehicle,
  const Field dry_mass_factor,
  const Field (&propellant)[TANK_CAPACITY],
  MassProperties<Field, N>& result)
{
  const Field zero {static_cast<Field>(0)};
  result.integrals = vehicle.structure_integrals.scale(dry_mass_factor);
  for (int i {0}; i < N; ++i)
  {
    for (int j {0}; j < N; ++j)
    {
      result.geometric_stiffness[i][j] = zero;
    }
  }
  add_scaled_matrix(
    dry_mass_factor, vehicle.structure_geometric_stiffness,
    result.geometric_stiffness);
  for (int k {0}; k < TANK_CAPACITY; ++k)
  {
    result.has_slosh[k] = false;
    result.slosh[k] = SloshParameters<Field> {};
  }
  for (int k {0}; k < vehicle.tank_count; ++k)
  {
    const FlightTank<Field, N>& tank {vehicle.tanks[k]};
    const TankLocation<Field> at {tank.locate(propellant[k])};
    const TankKnot<Field, N>& lower {tank.knots[at.index]};
    const TankKnot<Field, N>& upper {tank.knots[at.index + 1]};
    const Field fraction {at.fraction};
    const Field rest {static_cast<Field>(1) - fraction};
    result.integrals = result.integrals.add_scaled(rest, lower.integrals)
      .add_scaled(fraction, upper.integrals);
    add_scaled_matrix(
      rest, lower.geometric_stiffness, result.geometric_stiffness);
    add_scaled_matrix(
      fraction, upper.geometric_stiffness, result.geometric_stiffness);
    if (!tank.has_slosh)
    {
      continue;
    }
    const auto blend = [rest, fraction](const Field a, const Field b)
    {
      return rest * a + fraction * b;
    };
    const bool lower_counts {rest > zero};
    const bool upper_counts {fraction > zero};
    SloshParameters<Field>& slosh {result.slosh[k]};
    result.has_slosh[k] = true;
    slosh.coordinates = tank.slosh;
    slosh.mass = blend(lower.slosh_mass, upper.slosh_mass);
    slosh.station = blend(lower.slosh_moment, upper.slosh_moment) / slosh.mass;
    slosh.stiffness_per_acceleration = blend(
      lower.slosh_stiffness_per_acceleration,
      upper.slosh_stiffness_per_acceleration);
    slosh.holding_stiffness_per_acceleration = blend(
      lower.holding_stiffness_per_acceleration,
      upper.holding_stiffness_per_acceleration);
    slosh.viscous_damping =
      blend(lower.viscous_damping, upper.viscous_damping);
    slosh.baffle_damping = blend(lower.baffle_damping, upper.baffle_damping);
    slosh.minimum_axial_acceleration = Aerodynamics::maximum(
      lower_counts ? lower.minimum_axial_acceleration : zero,
      upper_counts ? upper.minimum_axial_acceleration : zero);
    slosh.bulkhead_near_surface =
      (lower_counts && lower.bulkhead_near_surface) ||
      (upper_counts && upper.bulkhead_near_surface);
  }
}

/// Drain and exhaust at propellant masses in kg, flows out of the tanks and
/// through the engines in kg/s, none negative: equation (4.6) of the note. What
/// leaves the tanks must be what the engines burn. False for a flow that is not
/// finite.
template <std::floating_point Field, int N>
[[nodiscard]] COSMOS_HOST_DEVICE bool internal_flow(
  const FlightVehicle<Field, N>& vehicle,
  const Field (&propellant)[TANK_CAPACITY],
  const Field (&tank_flow)[TANK_CAPACITY],
  const Field (&engine_flow)[ENGINE_CAPACITY],
  InternalFlow<Field>& result)
{
  using namespace Algebra::FixedSize;
  InternalFlow<Field> flow {InternalFlow<Field>::zero()};
  for (int k {0}; k < vehicle.tank_count; ++k)
  {
    if (tank_flow[k] == static_cast<Field>(0))
    {
      continue;
    }
    const FlightTank<Field, N>& tank {vehicle.tanks[k]};
    const TankLocation<Field> at {tank.locate(propellant[k])};
    const TankKnot<Field, N>& lower {tank.knots[at.index]};
    const TankKnot<Field, N>& upper {tank.knots[at.index + 1]};
    const Field rate {-tank_flow[k] / (upper.mass - lower.mass)};
    flow.net_mass_rate -= tank_flow[k];
    flow.relative_momentum = add_scaled(
      flow.relative_momentum, rate,
      subtract(upper.integrals.first_moment, lower.integrals.first_moment));
    for (int i {0}; i < 3; ++i)
    {
      for (int j {0}; j < 3; ++j)
      {
        flow.inertia_rate[i][j] += rate *
          (upper.integrals.inertia[i][j] - lower.integrals.inertia[i][j]);
      }
    }
  }
  for (int i {0}; i < vehicle.engine_count; ++i)
  {
    const InstalledEngine<Field>& engine {vehicle.engines[i]};
    const Field station {
      vehicle.engine_sections[engine.section].section.station};
    if (!flow.add_exhaust(
      engine_flow[i],
      Vector3<Field> {{
        station - engine.exit_distance,
        engine.lateral_position[0],
        engine.lateral_position[1]}},
      flow))
    {
      return false;
    }
  }
  result = flow;
  return true;
}

static_assert(std::is_trivially_copyable_v<MassProperties<double, 3>>);
static_assert(std::is_aggregate_v<MassProperties<double, 3>>);

} // namespace Simulation
} // namespace Flight

#endif // FLIGHT_SIMULATION_MASS_PROPERTIES_H
