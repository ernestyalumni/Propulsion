//------------------------------------------------------------------------------
/// \file FlightControl.h
/// \brief From the command of a guidance law to commands for every effector:
///   attitude feedback, filters, and the allocation of torque to engines,
///   surfaces and jets.
///
/// Derivation: documents/derivations/SixDegreeOfFreedomFlight.md, section 8.
/// Rust twin: cosmos_flight::simulation::control.
//------------------------------------------------------------------------------
#ifndef FLIGHT_SIMULATION_FLIGHT_CONTROL_H
#define FLIGHT_SIMULATION_FLIGHT_CONTROL_H

#include "Dynamics/AttitudeControl/AttitudeError.h"
#include "Dynamics/AttitudeControl/QuaternionFeedback.h"
#include "Dynamics/AttitudeControl/SecondOrderFilter.h"
#include "Flight/Guidance/NavigationState.h"
#include "Flight/Simulation/VehicleLoads.h"
#include "Numerical/LinearAlgebra/CholeskyFactorization.h"

#include <cmath>
#include <concepts>
#include <type_traits>

namespace Flight
{
namespace Simulation
{

using Dynamics::AttitudeControl::AttitudeCommand;
using Dynamics::AttitudeControl::QuaternionFeedback;
using Dynamics::AttitudeControl::SecondOrderFilter;

/// Half the change of deflection for the effectiveness of a surface, rad. A
/// choice: large against rounding, small against the range of a surface.
inline constexpr double DEFLECTION_DIFFERENCE {0.05};

/// Damping of the surface allocation, relative to the mean effectiveness. A
/// choice: equation (8.4) of the note.
inline constexpr double SURFACE_DAMPING {0.03};

/// What guidance asks for during one control period.
template <std::floating_point Field = double>
struct FlightCommand
{
  AttitudeCommand<Field> attitude;
  /// Of the design chamber pressure, per engine; zero for off.
  Field throttle[ENGINE_CAPACITY];

  /// An attitude with the engines off.
  COSMOS_HOST_DEVICE static FlightCommand coast(
    const AttitudeCommand<Field>& attitude)
  {
    FlightCommand command {};
    command.attitude = attitude;
    return command;
  }

  COSMOS_HOST_DEVICE bool is_finite() const
  {
    Field length_squared {static_cast<Field>(0)};
    for (int i {0}; i < 4; ++i)
    {
      length_squared += attitude.quaternion[i] * attitude.quaternion[i];
    }
    if (!(length_squared > static_cast<Field>(0)) ||
      !std::isfinite(length_squared) ||
      !Dynamics::FlexibleBody::is_finite_vector(attitude.angular_velocity) ||
      !Dynamics::FlexibleBody::is_finite_vector(attitude.angular_acceleration))
    {
      return false;
    }
    for (int i {0}; i < ENGINE_CAPACITY; ++i)
    {
      if (!std::isfinite(throttle[i]))
      {
        return false;
      }
    }
    return true;
  }
};

/// The attitude loop of a phase.
template <std::floating_point Field = double>
struct AttitudeController
{
  QuaternionFeedback<Field> feedback;
  /// Per axis, roll, pitch, yaw: applied one after the other to the angular
  /// acceleration that the feedback asks for. Their sample time must be the
  /// control period. Only those marked in `has_filter` count.
  bool has_filter[3][FILTER_CAPACITY];
  SecondOrderFilter<Field> filters[3][FILTER_CAPACITY];

  COSMOS_HOST_DEVICE static AttitudeController without_filters(
    const QuaternionFeedback<Field>& feedback)
  {
    AttitudeController controller {};
    controller.feedback = feedback;
    return controller;
  }

  /// Puts a filter in place `index` of `axis`, each from 0 to 2.
  COSMOS_HOST_DEVICE void set_filter(
    const int axis,
    const int index,
    const SecondOrderFilter<Field>& filter)
  {
    has_filter[axis][index] = true;
    filters[axis][index] = filter;
  }
};

/// Which effectors a phase uses, and how.
template <std::floating_point Field = double>
struct EffectorSettings
{
  bool uses_engines;
  bool uses_surfaces;
  bool uses_jets;
  /// rad. Where surfaces go when they are not needed.
  Field neutral_deflection[SURFACE_CAPACITY];
  /// Take the torque of the air at the present attitude, by the nominal model,
  /// off the demand.
  bool compensates_aerodynamic_torque;
};

/// q (1, theta / 2), normalized: q turned further by a small rotation about
/// body axes, rad.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Quaternion<Field> turned(
  const Quaternion<Field>& quaternion,
  const Vector3<Field>& rotation)
{
  const Field half {static_cast<Field>(0.5)};
  const Quaternion<Field> small {{
    static_cast<Field>(1), half * rotation[0], half * rotation[1],
    half * rotation[2]}};
  return Algebra::FixedSize::normalized_quaternion(
    Algebra::FixedSize::hamilton_product(quaternion, small));
}

/// What navigation says: the truth of the centre of mass, the attitude and rate
/// of the section with the sensor, and errors. Equation (8.1) of the note.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE Guidance::NavigationState<Field> navigation_state(
  const FlightVehicle<Field, N>& vehicle,
  const VehicleState<Field, N>& state,
  const Field mass,
  const CenterOfMass<Field>& center,
  const FlightCondition<Field>& condition,
  const NavigationErrors<Field>& errors)
{
  using Algebra::FixedSize::add;
  const auto motion =
    SectionMotion<Field>::of(vehicle.sensor_section, state.motion);
  const Quaternion<Field> quaternion {
    turned(state.motion.quaternion, motion.rotation)};
  const Vector3<Field> angular_velocity {motion.to_section(
    add(state.motion.angular_velocity, motion.rotation_rate))};
  Guidance::NavigationState<Field> navigation;
  navigation.time = state.time;
  navigation.position = add(center.position, errors.position);
  navigation.velocity = add(center.velocity, errors.velocity);
  navigation.air_relative_velocity = condition.air_relative_velocity;
  navigation.quaternion = turned(quaternion, errors.attitude);
  navigation.angular_velocity =
    add(angular_velocity, errors.angular_velocity);
  navigation.mass = mass;
  navigation.altitude = condition.altitude;
  navigation.ambient_pressure = condition.atmosphere.pressure;
  navigation.dynamic_pressure = condition.dynamic_pressure;
  navigation.mach = condition.mach;
  return navigation;
}

/// No NaN and no infinity in what guidance is about to read.
template <std::floating_point Field>
COSMOS_HOST_DEVICE bool navigation_is_finite(
  const Guidance::NavigationState<Field>& navigation)
{
  using Dynamics::FlexibleBody::is_finite_vector;
  bool is_finite {std::isfinite(navigation.time) &&
    std::isfinite(navigation.mass) && std::isfinite(navigation.altitude) &&
    std::isfinite(navigation.ambient_pressure) &&
    std::isfinite(navigation.dynamic_pressure) &&
    std::isfinite(navigation.mach) && is_finite_vector(navigation.position) &&
    is_finite_vector(navigation.velocity) &&
    is_finite_vector(navigation.air_relative_velocity) &&
    is_finite_vector(navigation.angular_velocity)};
  for (int i {0}; i < 4; ++i)
  {
    is_finite = is_finite && std::isfinite(navigation.quaternion[i]);
  }
  return is_finite;
}

/// The undeformed vehicle in the air of one instant, as the autopilot sees it.
template <std::floating_point Field, int N>
struct NominalAir
{
  /// Null without aerodynamics or without air.
  const VehicleAerodynamics<Field, N>* aerodynamics;
  AerodynamicEnvironment<Field> environment;
  /// Of O through the air, body components, m/s.
  Vector3<Field> velocity;
  FlexibleState<Field, N> state;
  Vector3<Field> center;

  /// Of the whole vehicle about the centre of mass, N m.
  COSMOS_HOST_DEVICE Vector3<Field> torque(
    const Field (&deflection)[SURFACE_CAPACITY]) const
  {
    using namespace Algebra::FixedSize;
    EngineExhaust<Field> no_exhaust[ENGINE_SECTION_CAPACITY];
    for (EngineExhaust<Field>& exhaust : no_exhaust)
    {
      exhaust = EngineExhaust<Field>::none();
    }
    NoLoadItems items {};
    const GeneralizedForce<Field, N> load {aerodynamic_loads(
      *aerodynamics, state, velocity, environment, deflection, no_exhaust,
      AerodynamicFactors<Field>::nominal(), items)};
    return subtract(load.torque, cross(center, load.force));
  }

  /// Of one surface about the centre of mass, N m.
  COSMOS_HOST_DEVICE Vector3<Field> surface_torque(
    const int index,
    const Field deflection) const
  {
    using namespace Algebra::FixedSize;
    const Field zero {static_cast<Field>(0)};
    const SurfaceSection<Field, N>& surface {aerodynamics->surfaces[index]};
    const Vector3<Field> station {{surface.section.station, zero, zero}};
    const AerodynamicLoad<Field> load {surface_load(
      *aerodynamics, surface, deflection,
      add(velocity, cross(state.angular_velocity, station)),
      state.angular_velocity, environment)};
    return add(load.moment, cross(subtract(station, center), load.force));
  }
};

/// Deflections `solution` from neutral that solve (8.4) of the note between
/// their stops, for the scaled effectiveness `matrix[j]` (column j, 1/s^2 per
/// rad) and the scaled demand `demand` (1/s^2).
template <std::floating_point Field>
COSMOS_HOST_DEVICE void solve_deflections(
  const Vector3<Field> (&matrix)[SURFACE_CAPACITY],
  const Vector3<Field>& demand,
  const Field (&lower)[SURFACE_CAPACITY],
  const Field (&upper)[SURFACE_CAPACITY],
  const int count,
  Field (&solution)[SURFACE_CAPACITY])
{
  using Algebra::FixedSize::dot;
  using Factorization =
    Numerical::LinearAlgebra::CholeskyFactorization<Field, SURFACE_CAPACITY>;
  const Field zero {static_cast<Field>(0)};
  Field trace {zero};
  bool is_fixed[SURFACE_CAPACITY];
  for (int j {0}; j < SURFACE_CAPACITY; ++j)
  {
    solution[j] = zero;
    is_fixed[j] = j >= count;
    trace += j < count ? dot(matrix[j], matrix[j]) : zero;
  }
  if (!(trace > zero))
  {
    return;
  }
  const Field damping {
    static_cast<Field>(SURFACE_DAMPING * SURFACE_DAMPING) * trace /
      static_cast<Field>(count)};
  for (int pass {0}; pass < count; ++pass)
  {
    Vector3<Field> rest {demand};
    for (int j {0}; j < count; ++j)
    {
      if (is_fixed[j])
      {
        rest = Algebra::FixedSize::add_scaled(rest, -solution[j], matrix[j]);
      }
    }
    Field normal[SURFACE_CAPACITY][SURFACE_CAPACITY];
    Field side[SURFACE_CAPACITY];
    for (int i {0}; i < SURFACE_CAPACITY; ++i)
    {
      for (int j {0}; j < SURFACE_CAPACITY; ++j)
      {
        normal[i][j] =
          is_fixed[i] || is_fixed[j] ? zero : dot(matrix[i], matrix[j]);
      }
      normal[i][i] += damping;
      side[i] = is_fixed[i] ? zero : dot(matrix[i], rest);
    }
    const Factorization factorization {Factorization::factorize(normal)};
    if (!factorization.is_positive_definite())
    {
      return;
    }
    Field free_solution[SURFACE_CAPACITY];
    factorization.solve(side, free_solution);
    bool found {false};
    for (int j {0}; j < count; ++j)
    {
      if (is_fixed[j])
      {
        continue;
      }
      solution[j] = Aerodynamics::minimum(
        Aerodynamics::maximum(free_solution[j], lower[j]), upper[j]);
      if (solution[j] != free_solution[j])
      {
        is_fixed[j] = true;
        found = true;
      }
    }
    if (!found)
    {
      return;
    }
  }
}

/// What the attitude loop needs besides the state: all at the start of the
/// control period.
template <std::floating_point Field, int N>
struct ControlInputs
{
  const FlightVehicle<Field, N>* vehicle;
  const AttitudeController<Field>* controller;
  const EffectorSettings<Field>* settings;
  FeedSelection feed;
  /// s.
  Field control_period;
  const MassProperties<Field, N>* mass;
  const Guidance::NavigationState<Field>* navigation;
  /// Of the centre of mass through the air, body components, m/s.
  Vector3<Field> air_velocity;
  const FlightCondition<Field>* condition;
};

/// Mass centre (m) and inertia about it (kg m^2) of the undeformed vehicle.
template <std::floating_point Field = double>
struct UndeformedInertia
{
  Vector3<Field> center;
  Matrix3<Field> inertia;
};

template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE UndeformedInertia<Field> undeformed_inertia(
  const MassProperties<Field, N>& mass)
{
  using namespace Algebra::FixedSize;
  const ShapeIntegrals<Field, N>& integrals {mass.integrals};
  UndeformedInertia<Field> result;
  result.center =
    scale(integrals.first_moment, static_cast<Field>(1) / integrals.mass);
  const Vector3<Field>& center {result.center};
  const Field distance_squared {dot(center, center)};
  for (int i {0}; i < 3; ++i)
  {
    for (int j {0}; j < 3; ++j)
    {
      const Field diagonal {i == j ? distance_squared : static_cast<Field>(0)};
      result.inertia[i][j] = integrals.inertia[i][j] -
        integrals.mass * (diagonal - center[i] * center[j]);
    }
  }
  return result;
}

/// The angular acceleration of feedback, filters and feed-forward, limited,
/// rad/s^2. Moves the memory of the filters on.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE Vector3<Field> demanded_angular_acceleration(
  const ControlInputs<Field, N>& inputs,
  const AttitudeCommand<Field>& attitude,
  VehicleState<Field, N>& state)
{
  const AttitudeController<Field>& controller {*inputs.controller};
  const auto error = Dynamics::AttitudeControl::attitude_error(
    attitude, inputs.navigation->quaternion,
    inputs.navigation->angular_velocity);
  Vector3<Field> demand {
    controller.feedback.feedback_angular_acceleration(error)};
  for (int axis {0}; axis < 3; ++axis)
  {
    for (int k {0}; k < FILTER_CAPACITY; ++k)
    {
      SecondOrderFilterState<Field>& memory {state.filter_memory[axis][k]};
      if (!controller.has_filter[axis][k])
      {
        // Every filter is at rest with this memory, so one that a later phase
        // puts here begins without a jump.
        memory = SecondOrderFilterState<Field> {
          static_cast<Field>(0), demand[axis]};
        continue;
      }
      const SecondOrderFilter<Field>& filter {controller.filters[axis][k]};
      if (!state.filters_have_started)
      {
        memory = filter.steady_state(demand[axis]);
      }
      const auto update = filter.update(memory, demand[axis]);
      memory = update.state;
      demand[axis] = update.output;
    }
  }
  state.filters_have_started = true;
  return controller.feedback.limited_angular_acceleration(
    Algebra::FixedSize::add(
      demand,
      Dynamics::AttitudeControl::feed_forward_angular_acceleration(
        attitude, error)));
}

/// The command to every effector for one control period: sections 8.2 to 8.5 of
/// the note. `command` must be finite. Changes only the memory of the filters.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE EffectorCommand<Field> control(
  const ControlInputs<Field, N>& inputs,
  const FlightCommand<Field>& command,
  VehicleState<Field, N>& state)
{
  using namespace Algebra::FixedSize;
  const Field zero {static_cast<Field>(0)};
  const Field half {static_cast<Field>(0.5)};
  const FlightVehicle<Field, N>& vehicle {*inputs.vehicle};
  const EffectorSettings<Field>& settings {*inputs.settings};
  const Vector3<Field>& omega {inputs.navigation->angular_velocity};
  EffectorCommand<Field> result {EffectorCommand<Field>::none()};
  for (int i {0}; i < ENGINE_CAPACITY; ++i)
  {
    result.throttle[i] = command.throttle[i];
  }

  AttitudeCommand<Field> attitude {command.attitude};
  attitude.quaternion = normalized_quaternion(attitude.quaternion);
  const Vector3<Field> angular_acceleration {
    demanded_angular_acceleration(inputs, attitude, state)};
  const UndeformedInertia<Field> body {undeformed_inertia(*inputs.mass)};
  Vector3<Field> rest {
    Dynamics::AttitudeControl::torque_from_angular_acceleration(
      body.inertia, omega, angular_acceleration)};

  const bool has_air {vehicle.has_aerodynamics &&
    inputs.condition->dynamic_pressure > zero};
  NominalAir<Field, N> air {};
  if (has_air)
  {
    air.aerodynamics = &vehicle.aerodynamics;
    air.environment =
      aerodynamic_environment(vehicle.aerodynamics, *inputs.condition);
    air.velocity = subtract(inputs.air_velocity, cross(omega, body.center));
    air.state = FlexibleState<Field, N>::rigid(
      zero_vector<Field>(), zero_vector<Field>(), identity_quaternion<Field>(),
      omega);
    air.center = body.center;
  }
  if (settings.compensates_aerodynamic_torque && has_air)
  {
    rest = subtract(rest, air.torque(state.deflection));
  }

  if (settings.uses_engines && vehicle.engine_count > 0)
  {
    Field thrusts[ENGINE_CAPACITY];
    for (int i {0}; i < ENGINE_CAPACITY; ++i)
    {
      thrusts[i] = zero;
      if (i >= vehicle.engine_count ||
        !state.engine_can_run(vehicle, inputs.feed, i))
      {
        continue;
      }
      const FlightEngine<Field>& engine {vehicle.engines[i].engine};
      const Field pressure {chamber_pressure_after(
        state.chamber_pressure[i],
        Propulsion::LiquidRocketEngine::commanded_chamber_pressure(
          engine, command.throttle[i]),
        engine.throttle_time_constant, half * inputs.control_period)};
      thrusts[i] = Aerodynamics::maximum(
        Propulsion::LiquidRocketEngine::engine_output(
          engine, pressure, inputs.condition->atmosphere.pressure).thrust,
        zero);
    }
    const auto allocation =
      vehicle.cluster.allocate(thrusts, body.center, rest);
    for (int i {0}; i < ENGINE_CAPACITY; ++i)
    {
      result.gimbal[i] = allocation.angles[i];
    }
    rest = subtract(rest, allocation.torque);
  }

  for (int j {0}; j < SURFACE_CAPACITY; ++j)
  {
    result.deflection[j] = settings.neutral_deflection[j];
  }
  if (settings.uses_surfaces && has_air)
  {
    const int count {vehicle.aerodynamics.surface_count};
    const Field difference {static_cast<Field>(DEFLECTION_DIFFERENCE)};
    Vector3<Field> effectiveness[SURFACE_CAPACITY];
    Vector3<Field> scaled[SURFACE_CAPACITY];
    Field lower[SURFACE_CAPACITY];
    Field upper[SURFACE_CAPACITY];
    Field present[SURFACE_CAPACITY];
    Vector3<Field> wanted {rest};
    for (int j {0}; j < SURFACE_CAPACITY; ++j)
    {
      effectiveness[j] = zero_vector<Field>();
      scaled[j] = zero_vector<Field>();
      lower[j] = zero;
      upper[j] = zero;
      present[j] = zero;
      if (j >= count)
      {
        continue;
      }
      const SurfaceActuator<Field>& actuator {
        vehicle.aerodynamics.surfaces[j].actuator};
      const Field deflection {state.deflection[j]};
      const Field neutral {settings.neutral_deflection[j]};
      effectiveness[j] = scale(
        subtract(
          air.surface_torque(j, deflection + difference),
          air.surface_torque(j, deflection - difference)),
        half / difference);
      lower[j] = actuator.lower_stop() - neutral;
      upper[j] = actuator.upper_stop() - neutral;
      if (settings.compensates_aerodynamic_torque)
      {
        present[j] = deflection - neutral;
        wanted = add_scaled(wanted, present[j], effectiveness[j]);
      }
      for (int a {0}; a < 3; ++a)
      {
        scaled[j][a] = effectiveness[j][a] / body.inertia[a][a];
      }
    }
    Vector3<Field> demand;
    for (int a {0}; a < 3; ++a)
    {
      demand[a] = wanted[a] / body.inertia[a][a];
    }
    Field solution[SURFACE_CAPACITY];
    solve_deflections(scaled, demand, lower, upper, count, solution);
    for (int j {0}; j < count; ++j)
    {
      result.deflection[j] = settings.neutral_deflection[j] + solution[j];
      rest = add_scaled(rest, -(solution[j] - present[j]), effectiveness[j]);
    }
  }

  if (settings.uses_jets && vehicle.has_reaction_jets)
  {
    result.jet_couple = vehicle.reaction_jets.average_torque(rest);
  }
  return result;
}

static_assert(std::is_trivially_copyable_v<FlightCommand<double>>);
static_assert(std::is_aggregate_v<FlightCommand<double>>);
static_assert(std::is_trivially_copyable_v<AttitudeController<double>>);
static_assert(std::is_aggregate_v<AttitudeController<double>>);
static_assert(std::is_trivially_copyable_v<EffectorSettings<double>>);

} // namespace Simulation
} // namespace Flight

#endif // FLIGHT_SIMULATION_FLIGHT_CONTROL_H
