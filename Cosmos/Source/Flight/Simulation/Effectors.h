//------------------------------------------------------------------------------
/// \file Effectors.h
/// \brief Engines, gimbals and surfaces during one step, under commands that
///   are held, and the propellant they use.
///
/// Derivation: documents/derivations/SixDegreeOfFreedomFlight.md, section 5.
/// Rust twin: cosmos_flight::simulation::effectors.
//------------------------------------------------------------------------------
#ifndef FLIGHT_SIMULATION_EFFECTORS_H
#define FLIGHT_SIMULATION_EFFECTORS_H

#include "Flight/Simulation/FlightDispersions.h"
#include "Flight/Simulation/VehicleState.h"

#include <cmath>
#include <concepts>
#include <type_traits>

namespace Flight
{
namespace Simulation
{

/// An engine without throttle ends when its chamber pressure is below this
/// fraction of the design value. A choice.
inline constexpr double EXTINCTION_FRACTION {1.0e-3};

/// What every effector is asked for during a control period.
template <std::floating_point Field = double>
struct EffectorCommand
{
  /// Of the design chamber pressure; zero for off.
  Field throttle[ENGINE_CAPACITY];
  /// Ignored for an engine that does not turn.
  GimbalAngles<Field> gimbal[ENGINE_CAPACITY];
  /// rad.
  Field deflection[SURFACE_CAPACITY];
  /// The couple of the jets, N m, body components.
  Vector3<Field> jet_couple;

  /// Engines off, everything straight.
  COSMOS_HOST_DEVICE static EffectorCommand none()
  {
    EffectorCommand command {};
    for (int i {0}; i < ENGINE_CAPACITY; ++i)
    {
      command.gimbal[i] = GimbalAngles<Field>::zero();
    }
    return command;
  }
};

/// The effectors at one instant, as the loads need them.
template <std::floating_point Field = double>
struct EffectorNode
{
  /// Pa.
  Field chamber_pressure[ENGINE_CAPACITY];
  /// Unit vectors in the axes of the section that carries the engine.
  Vector3<Field> thrust_direction[ENGINE_CAPACITY];
  /// rad.
  Field deflection[SURFACE_CAPACITY];
};

/// The effectors and the propellant over one step.
template <std::floating_point Field = double>
struct EffectorStep
{
  /// At the start, the middle and the end.
  EffectorNode<Field> nodes[3];
  /// At the end.
  GimbalState<Field> gimbal[ENGINE_CAPACITY];
  /// kg at the middle and at the end, equation (5.2) of the note.
  Field propellant_middle[TANK_CAPACITY];
  Field propellant_end[TANK_CAPACITY];
  /// kg/s at the middle.
  Field engine_flow[ENGINE_CAPACITY];
  Field tank_flow[TANK_CAPACITY];
  bool tank_is_dry[TANK_CAPACITY];
};

/// P_c + (P - P_c) exp(-t / tau), equation (5.1) of the note, Pa.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field chamber_pressure_after(
  const Field chamber_pressure,
  const Field commanded,
  const Field time_constant,
  const Field duration)
{
  return commanded +
    (chamber_pressure - commanded) * std::exp(-duration / time_constant);
}

/// The direction of the thrust of an engine in the axes of its section.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Vector3<Field> thrust_direction_of(
  const InstalledEngine<Field>& engine,
  const GimbalState<Field>& gimbal)
{
  return Dynamics::Gimbal::thrust_direction(
    engine.has_actuator ? engine.actuator.angles(gimbal) : engine.fixed_angles);
}

/// The effectors as they stand.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE void effectors_now(
  const FlightVehicle<Field, N>& vehicle,
  const VehicleState<Field, N>& state,
  EffectorNode<Field>& node)
{
  for (int i {0}; i < ENGINE_CAPACITY; ++i)
  {
    node.chamber_pressure[i] = state.chamber_pressure[i];
    node.thrust_direction[i] = i < vehicle.engine_count ?
      thrust_direction_of(vehicle.engines[i], state.gimbal[i]) :
      Algebra::FixedSize::zero_vector<Field>();
  }
  for (int j {0}; j < SURFACE_CAPACITY; ++j)
  {
    node.deflection[j] = state.deflection[j];
  }
}

/// Mass flow of an engine in a dispersed flight, kg/s, at a chamber pressure
/// and an ambient pressure in Pa.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field dispersed_flow(
  const InstalledEngine<Field>& engine,
  const FlightDispersions<Field>& dispersions,
  const Field chamber_pressure,
  const Field ambient_pressure)
{
  return Propulsion::LiquidRocketEngine::engine_output(
    engine.engine, dispersions.thrust * chamber_pressure, ambient_pressure)
    .mass_flow / dispersions.specific_impulse;
}

/// Adds the flow (kg/s) of one engine to those of its two tanks.
template <std::floating_point Field>
COSMOS_HOST_DEVICE void add_tank_flow(
  const InstalledEngine<Field>& engine,
  const PropellantFeed& tanks,
  const Field flow,
  Field (&tank_flow)[TANK_CAPACITY])
{
  const Field fuel {
    flow / (static_cast<Field>(1) + engine.engine.mixture_ratio)};
  tank_flow[tanks.oxidizer_tank] += flow - fuel;
  tank_flow[tanks.fuel_tank] += fuel;
}

/// Advances engines, gimbals and surfaces by `step` seconds under a held
/// command. `ambient_pressure` in Pa matters for the flow only while a throat
/// is not choked. Tanks that would end the step below their first knot are dry
/// from its start, and their engines off.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE void advance_effectors(
  const FlightVehicle<Field, N>& vehicle,
  const VehicleState<Field, N>& state,
  const EffectorCommand<Field>& command,
  const FeedSelection feed,
  const FlightDispersions<Field>& dispersions,
  const Field ambient_pressure,
  const Field step,
  EffectorStep<Field>& result)
{
  const Field zero {static_cast<Field>(0)};
  const Field half {static_cast<Field>(0.5)};
  const Field times[3] {zero, half * step, step};
  for (int node {0}; node < 3; ++node)
  {
    effectors_now(vehicle, state, result.nodes[node]);
  }
  for (int i {0}; i < ENGINE_CAPACITY; ++i)
  {
    result.gimbal[i] = state.gimbal[i];
    result.engine_flow[i] = zero;
  }
  for (int k {0}; k < TANK_CAPACITY; ++k)
  {
    result.propellant_middle[k] = state.propellant[k];
    result.propellant_end[k] = state.propellant[k];
    result.tank_flow[k] = zero;
    result.tank_is_dry[k] = state.tank_is_dry[k];
  }
  for (int i {0}; i < vehicle.engine_count; ++i)
  {
    const InstalledEngine<Field>& engine {vehicle.engines[i]};
    if (!engine.has_actuator)
    {
      continue;
    }
    for (int node {1}; node < 3; ++node)
    {
      result.gimbal[i] = engine.actuator.step(
        result.gimbal[i], command.gimbal[i], half * step);
      result.nodes[node].thrust_direction[i] =
        thrust_direction_of(engine, result.gimbal[i]);
    }
  }
  if (vehicle.has_aerodynamics)
  {
    for (int j {0}; j < vehicle.aerodynamics.surface_count; ++j)
    {
      for (int node {1}; node < 3; ++node)
      {
        result.nodes[node].deflection[j] =
          vehicle.aerodynamics.surfaces[j].actuator.after(
            state.deflection[j], command.deflection[j], times[node]);
      }
    }
  }

  // Each pass can find one more tank dry, which stops engines and may leave
  // enough in the others.
  for (int pass {0}; pass <= vehicle.tank_count; ++pass)
  {
    Field flows[3][TANK_CAPACITY];
    for (int node {0}; node < 3; ++node)
    {
      for (int k {0}; k < TANK_CAPACITY; ++k)
      {
        flows[node][k] = zero;
      }
    }
    for (int i {0}; i < vehicle.engine_count; ++i)
    {
      const InstalledEngine<Field>& engine {vehicle.engines[i]};
      const bool runs {
        state.engine_can_run(vehicle, feed, i, result.tank_is_dry)};
      const Field commanded {runs ?
        Propulsion::LiquidRocketEngine::commanded_chamber_pressure(
          engine.engine, command.throttle[i]) :
        zero};
      const Field start {runs ? state.chamber_pressure[i] : zero};
      const PropellantFeed tanks {feed_of(feed, engine)};
      for (int node {0}; node < 3; ++node)
      {
        const Field pressure {chamber_pressure_after(
          start, commanded, engine.engine.throttle_time_constant, times[node])};
        const Field flow {
          dispersed_flow(engine, dispersions, pressure, ambient_pressure)};
        result.nodes[node].chamber_pressure[i] = pressure;
        add_tank_flow(engine, tanks, flow, flows[node]);
        if (node == 1)
        {
          result.engine_flow[i] = flow;
        }
      }
    }
    bool found_dry_tank {false};
    for (int k {0}; k < TANK_CAPACITY; ++k)
    {
      result.tank_flow[k] = flows[1][k];
    }
    for (int k {0}; k < vehicle.tank_count; ++k)
    {
      const Field first {flows[0][k]};
      const Field middle {flows[1][k]};
      const Field last {flows[2][k]};
      result.propellant_middle[k] = state.propellant[k] -
        step / static_cast<Field>(24) * (static_cast<Field>(5) * first +
          static_cast<Field>(8) * middle - last);
      result.propellant_end[k] = state.propellant[k] -
        step / static_cast<Field>(6) *
          (first + static_cast<Field>(4) * middle + last);
      const bool is_used {first > zero || middle > zero || last > zero};
      if (is_used &&
        !(result.propellant_end[k] >= vehicle.tanks[k].least_mass()))
      {
        result.tank_is_dry[k] = true;
        found_dry_tank = true;
      }
    }
    if (!found_dry_tank)
    {
      break;
    }
  }
}

/// What happens to the engines between two control periods: failures whose time
/// has come.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE void update_engines(
  const FlightVehicle<Field, N>& vehicle,
  const FlightDispersions<Field>& dispersions,
  VehicleState<Field, N>& state)
{
  for (int k {0}; k < dispersions.engine_failure_count; ++k)
  {
    if (dispersions.engine_failures[k].time <= state.time)
    {
      state.engine_is_lost[dispersions.engine_failures[k].engine] = true;
    }
  }
  for (int i {0}; i < vehicle.engine_count; ++i)
  {
    if (state.engine_is_lost[i])
    {
      state.chamber_pressure[i] = static_cast<Field>(0);
    }
  }
}

/// Sets engines without throttle to zero once almost nothing burns in them.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE void extinguish_engines(
  const FlightVehicle<Field, N>& vehicle,
  const Field (&throttle)[ENGINE_CAPACITY],
  VehicleState<Field, N>& state)
{
  const Field zero {static_cast<Field>(0)};
  for (int i {0}; i < vehicle.engine_count; ++i)
  {
    const Field least {static_cast<Field>(EXTINCTION_FRACTION) *
      vehicle.engines[i].engine.design_chamber_pressure};
    if (!(throttle[i] > zero) && state.chamber_pressure[i] < least)
    {
      state.chamber_pressure[i] = zero;
    }
  }
}

static_assert(std::is_trivially_copyable_v<EffectorCommand<double>>);
static_assert(std::is_aggregate_v<EffectorCommand<double>>);
static_assert(std::is_trivially_copyable_v<EffectorStep<double>>);
static_assert(std::is_aggregate_v<EffectorStep<double>>);

} // namespace Simulation
} // namespace Flight

#endif // FLIGHT_SIMULATION_EFFECTORS_H
