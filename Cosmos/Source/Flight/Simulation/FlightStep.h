//------------------------------------------------------------------------------
/// \file FlightStep.h
/// \brief One integration step.
///
/// Derivation: documents/derivations/SixDegreeOfFreedomFlight.md, section 7.
/// Rust twin: cosmos_flight::simulation::step.
//------------------------------------------------------------------------------
#ifndef FLIGHT_SIMULATION_FLIGHT_STEP_H
#define FLIGHT_SIMULATION_FLIGHT_STEP_H

#include "Dynamics/FlexibleBody/EquationsOfMotion.h"
#include "Flight/Simulation/VehicleLoads.h"

#include <cmath>
#include <concepts>
#include <type_traits>

namespace Flight
{
namespace Simulation
{

using Dynamics::FlexibleBody::FlexibleAcceleration;

/// Whether a step has a result, and why not.
enum class StepStatus : int
{
  Done,
  /// The equations of motion have no solution for the acceleration.
  SingularMassMatrix,
  /// A load or the new state is not a finite number.
  StateNotFinite
};

/// What a step reports besides the new state.
template <std::floating_point Field = double>
struct StepReport
{
  /// kg that left the tanks.
  Field propellant_used;
  /// Some slosh mass was held because the model did not describe its liquid.
  bool slosh_was_held;
};

/// What the first stage tells the other three, and why a stage failed.
template <std::floating_point Field = double>
struct FirstStage
{
  bool is_done;
  bool is_singular;
  bool slosh_is_held[TANK_CAPACITY];
  Field airspeed;
  Field altitude;
};

template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE bool is_finite_load(const GeneralizedForce<Field, N>& load)
{
  bool is_finite {Dynamics::FlexibleBody::is_finite_vector(load.force) &&
    Dynamics::FlexibleBody::is_finite_vector(load.torque)};
  for (int i {0}; i < N; ++i)
  {
    is_finite = is_finite && std::isfinite(load.generalized[i]);
  }
  return is_finite;
}

/// The accelerations at one stage of the step.
template <std::floating_point Field, int N>
struct FlightAccelerations
{
  const StepConditions<Field, N>* conditions;
  const EffectorStep<Field>* effectors;
  Field duration;
  FirstStage<Field>* first;

  COSMOS_HOST_DEVICE bool operator()(
    const Field time,
    const FlexibleState<Field, N>& motion,
    FlexibleAcceleration<Field, N>& result) const
  {
    // The stages are at 0, one half and one times the duration.
    const Field quarter {static_cast<Field>(0.25)};
    const int node {!(time > quarter * duration) ? 0 :
      (!(time > (static_cast<Field>(1) - quarter) * duration) ? 1 : 2)};
    VehicleLoads<Field, N> loads;
    NoLoadItems items {};
    vehicle_loads(
      *conditions, effectors->nodes[node], motion,
      first->is_done ? first->slosh_is_held : nullptr, items, loads);
    if (!first->is_done)
    {
      first->is_done = true;
      first->airspeed = loads.condition.airspeed;
      first->altitude = loads.condition.altitude;
      for (int k {0}; k < TANK_CAPACITY; ++k)
      {
        first->slosh_is_held[k] = loads.slosh_is_held[k];
      }
    }
    if (Dynamics::FlexibleBody::accelerations(
      conditions->mass->integrals, motion, loads.total, result))
    {
      return true;
    }
    first->is_singular = is_finite_load(loads.total);
    return false;
  }
};

/// Advances `state` by `duration` seconds under a held command: section 7 of
/// the note. `ambient_pressure` in Pa is that of advance_effectors. The state
/// stays as it was if the step fails.
template <std::floating_point Field, int N>
[[nodiscard]] COSMOS_HOST_DEVICE StepStatus flight_step(
  const FlightVehicle<Field, N>& vehicle,
  const FlightEnvironment<Field>& environment,
  const FlightDispersions<Field>& dispersions,
  const EffectorCommand<Field>& command,
  const FeedSelection feed,
  const Field ambient_pressure,
  const Field duration,
  VehicleState<Field, N>& state,
  StepReport<Field>& report)
{
  const Field zero {static_cast<Field>(0)};
  EffectorStep<Field> effectors;
  advance_effectors(
    vehicle, state, command, feed, dispersions, ambient_pressure, duration,
    effectors);
  MassProperties<Field, N> mass;
  mass_properties(
    vehicle, dispersions.dry_mass, effectors.propellant_middle, mass);
  const bool is_turbulent {
    dispersions.has_turbulence && environment.has_turbulence()};
  StepConditions<Field, N> conditions {
    &vehicle, &environment, &dispersions, &mass, InternalFlow<Field>::zero(),
    command.jet_couple, is_turbulent ? &state.turbulence : nullptr};
  if (!internal_flow(
    vehicle, effectors.propellant_middle, effectors.tank_flow,
    effectors.engine_flow, conditions.internal_flow))
  {
    return StepStatus::StateNotFinite;
  }

  FirstStage<Field> first {};
  const FlightAccelerations<Field, N> acceleration_at {
    &conditions, &effectors, duration, &first};
  FlexibleState<Field, N> motion;
  if (!Dynamics::FlexibleBody::runge_kutta_4_step(
    acceleration_at, zero, state.motion, duration, motion))
  {
    return first.is_singular ?
      StepStatus::SingularMassMatrix : StepStatus::StateNotFinite;
  }

  report.propellant_used = zero;
  report.slosh_was_held = false;
  for (int k {0}; k < vehicle.tank_count; ++k)
  {
    report.propellant_used +=
      state.propellant[k] - effectors.propellant_end[k];
    report.slosh_was_held = report.slosh_was_held || first.slosh_is_held[k];
  }
  state.motion = motion;
  for (int k {0}; k < TANK_CAPACITY; ++k)
  {
    state.propellant[k] = effectors.propellant_end[k];
    state.tank_is_dry[k] = effectors.tank_is_dry[k];
  }
  for (int i {0}; i < ENGINE_CAPACITY; ++i)
  {
    state.chamber_pressure[i] = effectors.nodes[2].chamber_pressure[i];
    state.gimbal[i] = effectors.gimbal[i];
  }
  for (int j {0}; j < SURFACE_CAPACITY; ++j)
  {
    state.deflection[j] = effectors.nodes[2].deflection[j];
  }
  Atmosphere::DrydenParameters<Field> parameters;
  if (is_turbulent &&
    environment.turbulence_parameters(first.altitude, parameters))
  {
    state.turbulence = state.turbulence.advanced(
      first.airspeed * duration, parameters.scale_lengths,
      Atmosphere::turbulence_normals<Field>(
        dispersions.turbulence, state.turbulence_draws));
    ++state.turbulence_draws;
  }
  state.time += duration;
  return StepStatus::Done;
}

static_assert(std::is_trivially_copyable_v<FlightAccelerations<double, 3>>);
static_assert(std::is_trivially_copyable_v<StepReport<double>>);

} // namespace Simulation
} // namespace Flight

#endif // FLIGHT_SIMULATION_FLIGHT_STEP_H
