//------------------------------------------------------------------------------
/// \file VehicleState.h
/// \brief What changes during a flight. Plain data: a flight can stop after any
///   control period and go on from this.
///
/// Rust twin: cosmos_flight::simulation::state.
//------------------------------------------------------------------------------
#ifndef FLIGHT_SIMULATION_VEHICLE_STATE_H
#define FLIGHT_SIMULATION_VEHICLE_STATE_H

#include "Atmosphere/Wind.h"
#include "Dynamics/AttitudeControl/SecondOrderFilter.h"
#include "Dynamics/FlexibleBody/State.h"
#include "Dynamics/Gimbal/GimbalActuator.h"
#include "Flight/Simulation/FlightVehicle.h"

#include <concepts>
#include <cstdint>
#include <type_traits>

namespace Flight
{
namespace Simulation
{

using Atmosphere::DrydenState;
using Dynamics::AttitudeControl::SecondOrderFilterState;
using Dynamics::Gimbal::GimbalState;

/// Which tanks the engines draw from in a phase.
enum class FeedSelection : int
{
  Main,
  Landing
};

/// The tanks of one engine.
template <std::floating_point Field>
COSMOS_HOST_DEVICE PropellantFeed feed_of(
  const FeedSelection selection,
  const InstalledEngine<Field>& engine)
{
  return selection == FeedSelection::Main ?
    engine.main_feed : engine.landing_feed;
}

/// The whole state of one vehicle in flight.
template <std::floating_point Field, int N>
struct VehicleState
{
  /// s, since the start of the mission.
  Field time;
  /// Of O, with the generalized coordinates.
  FlexibleState<Field, N> motion;
  /// kg, per tank.
  Field propellant[TANK_CAPACITY];
  /// The engines could not get another step out of this tank.
  bool tank_is_dry[TANK_CAPACITY];
  /// Pa, per engine, without the thrust factor of a dispersed flight.
  Field chamber_pressure[ENGINE_CAPACITY];
  /// Failed, for good.
  bool engine_is_lost[ENGINE_CAPACITY];
  GimbalState<Field> gimbal[ENGINE_CAPACITY];
  /// rad, per flap or fin.
  Field deflection[SURFACE_CAPACITY];
  /// Roll, pitch, yaw.
  SecondOrderFilterState<Field> filter_memory[3][FILTER_CAPACITY];
  bool filters_have_started;
  DrydenState<Field> turbulence;
  /// Draws of the turbulence so far; zero before the first.
  std::uint32_t turbulence_draws;
  /// Control periods flown.
  std::uint32_t control_periods;

  /// A vehicle with its engines off and its gimbals and surfaces at zero.
  /// `propellant` in kg per tank.
  COSMOS_HOST_DEVICE static VehicleState make(
    const Field time,
    const FlexibleState<Field, N>& motion,
    const Field (&propellant)[TANK_CAPACITY])
  {
    VehicleState state {};
    state.time = time;
    state.motion = motion;
    for (int k {0}; k < TANK_CAPACITY; ++k)
    {
      state.propellant[k] = propellant[k];
    }
    for (int i {0}; i < ENGINE_CAPACITY; ++i)
    {
      state.gimbal[i] = GimbalState<Field>::zero();
    }
    state.turbulence =
      DrydenState<Field>::stationary(Atmosphere::TurbulenceNormals<Field> {});
    return state;
  }

  /// Whether an engine could run if the tanks marked in `is_dry` were dry.
  COSMOS_HOST_DEVICE bool engine_can_run(
    const FlightVehicle<Field, N>& vehicle,
    const FeedSelection feed,
    const int engine,
    const bool (&is_dry)[TANK_CAPACITY]) const
  {
    const PropellantFeed tanks {feed_of(feed, vehicle.engines[engine])};
    return !engine_is_lost[engine] && !is_dry[tanks.oxidizer_tank] &&
      !is_dry[tanks.fuel_tank];
  }

  /// Whether an engine has neither failed nor run its tanks dry.
  COSMOS_HOST_DEVICE bool engine_can_run(
    const FlightVehicle<Field, N>& vehicle,
    const FeedSelection feed,
    const int engine) const
  {
    return engine_can_run(vehicle, feed, engine, tank_is_dry);
  }
};

static_assert(std::is_trivially_copyable_v<VehicleState<double, 3>>);
static_assert(std::is_aggregate_v<VehicleState<double, 3>>);

} // namespace Simulation
} // namespace Flight

#endif // FLIGHT_SIMULATION_VEHICLE_STATE_H
