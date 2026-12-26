//------------------------------------------------------------------------------
/// \file FlyPhase.h
/// \brief One phase of a flight: guidance, control and integration until the
///   end condition holds.
///
/// Derivation: documents/derivations/SixDegreeOfFreedomFlight.md, section 10.
/// Rust twin: cosmos_flight::simulation::phase.
//------------------------------------------------------------------------------
#ifndef FLIGHT_SIMULATION_FLY_PHASE_H
#define FLIGHT_SIMULATION_FLY_PHASE_H

#include "Flight/Simulation/BendingMoment.h"
#include "Flight/Simulation/FlightControl.h"
#include "Flight/Simulation/FlightRecord.h"
#include "Flight/Simulation/FlightStep.h"

#include <cmath>
#include <concepts>
#include <type_traits>

namespace Flight
{
namespace Simulation
{

/// How a phase is flown.
template <std::floating_point Field = double>
struct PhaseSettings
{
  /// s, between two commands.
  Field control_period;
  /// Integration steps in one control period, at least one. The step must stay
  /// below 2.8 over the highest frequency of the vehicle, rad/s.
  int steps_per_period;
  AttitudeController<Field> controller;
  EffectorSettings<Field> effectors;
  FeedSelection feed;
  /// Mission time at which the phase ends whatever else happens, s.
  Field latest_time;

  /// A positive period, at least one step, filters made for that period, and a
  /// latest time that is a number.
  COSMOS_HOST_DEVICE bool is_valid() const
  {
    for (int axis {0}; axis < 3; ++axis)
    {
      for (int k {0}; k < FILTER_CAPACITY; ++k)
      {
        if (controller.has_filter[axis][k] &&
          controller.filters[axis][k].sample_time() != control_period)
        {
          return false;
        }
      }
    }
    for (int j {0}; j < SURFACE_CAPACITY; ++j)
    {
      if (!std::isfinite(effectors.neutral_deflection[j]))
      {
        return false;
      }
    }
    return control_period > static_cast<Field>(0) &&
      std::isfinite(control_period) && steps_per_period > 0 &&
      !std::isnan(latest_time);
  }
};

/// Why fly_phase came back.
enum class PhaseStatus : int
{
  /// The end condition holds.
  Ended,
  /// The latest time has come.
  TimeLimit,
  /// The allowed number of control periods is flown. Call again to go on.
  Paused,
  /// Settings, dispersions, or the propellant of a tank outside their domain.
  /// Nothing was flown. A tank holds what its first knot has or more, at most
  /// what its last has.
  InvalidSettings,
  NavigationNotFinite,
  CommandNotFinite,
  /// The equations of motion have no solution. A vehicle that passed its
  /// builder gets here only with displacements that have run away.
  SingularMassMatrix,
  StateNotFinite
};

COSMOS_HOST_DEVICE inline PhaseStatus phase_status_of(const StepStatus failure)
{
  return failure == StepStatus::SingularMassMatrix ?
    PhaseStatus::SingularMassMatrix : PhaseStatus::StateNotFinite;
}

/// The vehicle at the start of a control period.
template <std::floating_point Field, int N>
struct FlightInstant
{
  MassProperties<Field, N> mass;
  FlightCondition<Field> condition;
  Guidance::NavigationState<Field> navigation;
  Vector3<Field> air_velocity;
  Vector3<Field> position;
  Vector3<Field> velocity;
};

template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE void observe(
  const FlightVehicle<Field, N>& vehicle,
  const FlightEnvironment<Field>& environment,
  const FlightDispersions<Field>& dispersions,
  const VehicleState<Field, N>& state,
  FlightInstant<Field, N>& instant)
{
  using namespace Algebra::FixedSize;
  mass_properties(
    vehicle, dispersions.dry_mass, state.propellant, instant.mass);
  const Matrix3<Field> rotation {rotation_matrix(state.motion.quaternion)};
  const CenterOfMass<Field> center {
    center_of_mass(instant.mass, state.motion, rotation)};
  instant.condition = environment.condition_at(
    dispersions, dispersions.has_turbulence ? &state.turbulence : nullptr,
    center.position, center.velocity);
  instant.navigation = navigation_state(
    vehicle, state, instant.mass.integrals.mass, center, instant.condition,
    dispersions.navigation_errors);
  instant.air_velocity = transpose_vector_product(
    rotation, instant.condition.air_relative_velocity);
  instant.position = center.position;
  instant.velocity = center.velocity;
}

/// Loads, accelerations and bending moments (N m) at the start of a period,
/// under its commands.
template <std::floating_point Field, int N>
[[nodiscard]] COSMOS_HOST_DEVICE StepStatus take_sample(
  const FlightVehicle<Field, N>& vehicle,
  const FlightEnvironment<Field>& environment,
  const FlightDispersions<Field>& dispersions,
  const FeedSelection feed,
  const FlightInstant<Field, N>& instant,
  const VehicleState<Field, N>& state,
  const FlightCommand<Field>& command,
  const EffectorCommand<Field>& effectors,
  FlightSample<Field, N>& sample,
  Field (&moments)[LOAD_STATION_CAPACITY])
{
  const Field zero {static_cast<Field>(0)};
  EffectorNode<Field> node;
  effectors_now(vehicle, state, node);
  Field engine_flow[ENGINE_CAPACITY];
  Field tank_flow[TANK_CAPACITY];
  for (int k {0}; k < TANK_CAPACITY; ++k)
  {
    tank_flow[k] = zero;
  }
  sample.mass_flow = zero;
  for (int i {0}; i < ENGINE_CAPACITY; ++i)
  {
    engine_flow[i] = zero;
    if (i >= vehicle.engine_count)
    {
      continue;
    }
    const InstalledEngine<Field>& engine {vehicle.engines[i]};
    if (!state.engine_can_run(vehicle, feed, i))
    {
      node.chamber_pressure[i] = zero;
    }
    engine_flow[i] = dispersed_flow(
      engine, dispersions, node.chamber_pressure[i],
      instant.condition.atmosphere.pressure);
    add_tank_flow(engine, feed_of(feed, engine), engine_flow[i], tank_flow);
    sample.mass_flow += engine_flow[i];
  }
  StepConditions<Field, N> conditions {
    &vehicle, &environment, &dispersions, &instant.mass,
    InternalFlow<Field>::zero(), effectors.jet_couple,
    dispersions.has_turbulence ? &state.turbulence : nullptr};
  if (!internal_flow(
    vehicle, state.propellant, tank_flow, engine_flow,
    conditions.internal_flow))
  {
    return StepStatus::StateNotFinite;
  }
  auto items = LoadsBetweenStations<Field>::make(
    vehicle.load_stations, vehicle.load_station_count);
  VehicleLoads<Field, N> loads;
  vehicle_loads(conditions, node, state.motion, nullptr, items, loads);
  for (int j {0}; j < LOAD_STATION_CAPACITY; ++j)
  {
    moments[j] = zero;
  }
  if (vehicle.load_station_count > 0)
  {
    FlexibleAcceleration<Field, N> acceleration;
    if (!Dynamics::FlexibleBody::accelerations(
      instant.mass.integrals, state.motion, loads.total, acceleration))
    {
      return StepStatus::SingularMassMatrix;
    }
    bending_moments(
      vehicle, dispersions.dry_mass, state.propellant, instant.mass,
      state.motion, acceleration, loads.gravity, items, moments);
  }
  sample.bending_moment = zero;
  sample.bending_moment_station = zero;
  for (int j {0}; j < vehicle.load_station_count; ++j)
  {
    if (moments[j] > sample.bending_moment)
    {
      sample.bending_moment = moments[j];
      sample.bending_moment_station = vehicle.load_stations[j].section.station;
    }
  }
  sample.heat_flux = zero;
  if (vehicle.has_aerodynamics && vehicle.aerodynamics.has_stagnation_point &&
    instant.condition.dynamic_pressure > zero)
  {
    const auto& point = vehicle.aerodynamics.stagnation_point;
    const Atmosphere::AtmosphereState<Field>& air {
      instant.condition.atmosphere};
    const Field airspeed {instant.condition.airspeed};
    sample.heat_flux = point.heat_flux(
      air, airspeed, point.equilibrium_wall_temperature(air, airspeed));
  }
  sample.state = state;
  sample.navigation = instant.navigation;
  sample.command = command;
  sample.effectors = effectors;
  sample.mass = instant.mass.integrals.mass;
  sample.position = instant.position;
  sample.velocity = instant.velocity;
  sample.aerodynamic_angles =
    Atmosphere::aerodynamic_angles(loads.air_velocity);
  sample.thrust = loads.thrust;
  sample.specific_force = Algebra::FixedSize::scale(
    loads.external_force, static_cast<Field>(1) / sample.mass);
  sample.slosh_is_held = false;
  for (int k {0}; k < TANK_CAPACITY; ++k)
  {
    sample.slosh_is_held = sample.slosh_is_held || loads.slosh_is_held[k];
  }
  return StepStatus::Done;
}

/// Flies until `end` holds, the latest time has come, or `maximum_periods`
/// control periods are flown.
///
/// `law(navigation, state, memory)` gives the FlightCommand of a period. It may
/// read from the state what gauges and health monitoring tell: propellant,
/// failed engines, deflections. Where the vehicle is comes from navigation.
/// `end(navigation, state, memory)` is asked before every period, before the
/// law. Neither is asked when navigation is not finite. In a kernel both are
/// trivially copyable functors whose operator() is marked for both sides.
///
/// State, memory and summary hold everything that lasts: a flight cut into any
/// number of calls has the same bits as one call.
template <
  std::floating_point Field, int N, typename Law, typename End, typename Memory,
  typename Recorder>
COSMOS_HOST_DEVICE PhaseStatus fly_phase(
  const FlightVehicle<Field, N>& vehicle,
  const FlightEnvironment<Field>& environment,
  const PhaseSettings<Field>& settings,
  const FlightDispersions<Field>& dispersions,
  VehicleState<Field, N>& state,
  const Law& law,
  const End& end,
  Memory& memory,
  Recorder& recorder,
  FlightSummary<Field>& summary,
  const int maximum_periods)
{
  const Field zero {static_cast<Field>(0)};
  if (!settings.is_valid() || !dispersions.is_valid(vehicle.engine_count))
  {
    return PhaseStatus::InvalidSettings;
  }
  for (int k {0}; k < vehicle.tank_count; ++k)
  {
    if (!(state.propellant[k] >= vehicle.tanks[k].least_mass()) ||
      !(state.propellant[k] <= vehicle.tanks[k].greatest_mass()))
    {
      return PhaseStatus::InvalidSettings;
    }
  }
  const Field step {
    settings.control_period / static_cast<Field>(settings.steps_per_period)};
  if (dispersions.has_turbulence && environment.has_turbulence() &&
    state.turbulence_draws == 0)
  {
    state.turbulence = DrydenState<Field>::stationary(
      Atmosphere::turbulence_normals<Field>(dispersions.turbulence, 0));
    state.turbulence_draws = 1;
  }
  for (int flown {0}; ; ++flown)
  {
    update_engines(vehicle, dispersions, state);
    FlightInstant<Field, N> instant;
    observe(vehicle, environment, dispersions, state, instant);
    if (!navigation_is_finite(instant.navigation))
    {
      return PhaseStatus::NavigationNotFinite;
    }
    if (end(instant.navigation, state, memory))
    {
      return PhaseStatus::Ended;
    }
    if (state.time >= settings.latest_time)
    {
      return PhaseStatus::TimeLimit;
    }
    if (flown >= maximum_periods)
    {
      return PhaseStatus::Paused;
    }

    const FlightCommand<Field> command {
      law(instant.navigation, state, memory)};
    if (!command.is_finite())
    {
      return PhaseStatus::CommandNotFinite;
    }
    extinguish_engines(vehicle, command.throttle, state);
    const EffectorCommand<Field> effectors {control(
      ControlInputs<Field, N> {
        &vehicle, &settings.controller, &settings.effectors, settings.feed,
        settings.control_period, &instant.mass, &instant.navigation,
        instant.air_velocity, &instant.condition},
      command, state)};

    {
      FlightSample<Field, N> sample;
      Field moments[LOAD_STATION_CAPACITY];
      const StepStatus status {take_sample(
        vehicle, environment, dispersions, settings.feed, instant, state,
        command, effectors, sample, moments)};
      if (status != StepStatus::Done)
      {
        return phase_status_of(status);
      }
      summary.add_sample(sample, moments);
      recorder.record(sample);
    }
    summary.jet_impulse += settings.control_period *
      Algebra::FixedSize::norm(effectors.jet_couple);
    if (instant.condition.altitude >
        environment.atmosphere.last_node_altitude() &&
      instant.condition.dynamic_pressure > zero)
    {
      summary.extrapolated_atmosphere_time += settings.control_period;
    }

    for (int k {0}; k < settings.steps_per_period; ++k)
    {
      StepReport<Field> report;
      const StepStatus status {flight_step(
        vehicle, environment, dispersions, effectors, settings.feed,
        instant.condition.atmosphere.pressure, step, state, report)};
      if (status != StepStatus::Done)
      {
        return phase_status_of(status);
      }
      summary.propellant_used += report.propellant_used;
      if (report.slosh_was_held)
      {
        summary.slosh_held_time += step;
      }
    }
    ++state.control_periods;
  }
}

static_assert(std::is_trivially_copyable_v<PhaseSettings<double>>);
static_assert(std::is_aggregate_v<PhaseSettings<double>>);
static_assert(std::is_trivially_copyable_v<FlightInstant<double, 3>>);

} // namespace Simulation
} // namespace Flight

#endif // FLIGHT_SIMULATION_FLY_PHASE_H
