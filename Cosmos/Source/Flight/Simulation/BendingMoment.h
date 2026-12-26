//------------------------------------------------------------------------------
/// \file BendingMoment.h
/// \brief The bending moment in the vehicle, from the loads and the inertia
///   ahead of each station.
///
/// Derivation: documents/derivations/SixDegreeOfFreedomFlight.md, section 9.
/// Rust twin: cosmos_flight::simulation::bending_moment.
//------------------------------------------------------------------------------
#ifndef FLIGHT_SIMULATION_BENDING_MOMENT_H
#define FLIGHT_SIMULATION_BENDING_MOMENT_H

#include "Dynamics/FlexibleBody/EquationsOfMotion.h"
#include "Flight/Simulation/MassProperties.h"
#include "Flight/Simulation/SectionLoad.h"

#include <cmath>
#include <concepts>
#include <type_traits>

namespace Flight
{
namespace Simulation
{

using Dynamics::FlexibleBody::FlexibleAcceleration;

/// Loads added up between the stations where the moment is wanted.
template <std::floating_point Field = double>
struct LoadsBetweenStations
{
  Field station[LOAD_STATION_CAPACITY];
  int count;
  /// Entry k: what enters ahead of k stations and not ahead of more. N, N m
  /// about O.
  Vector3<Field> force[LOAD_STATION_CAPACITY + 1];
  Vector3<Field> torque[LOAD_STATION_CAPACITY + 1];

  template <int N>
  COSMOS_HOST_DEVICE static LoadsBetweenStations make(
    const LoadStation<Field, N> (&load_stations)[LOAD_STATION_CAPACITY],
    const int count)
  {
    LoadsBetweenStations loads {};
    loads.count = count;
    for (int j {0}; j < count; ++j)
    {
      loads.station[j] = load_stations[j].section.station;
    }
    return loads;
  }

  COSMOS_HOST_DEVICE void add(
    const Field at,
    const Vector3<Field>& added_force,
    const Vector3<Field>& added_torque)
  {
    int behind {0};
    while (behind < count && station[behind] < at)
    {
      ++behind;
    }
    force[behind] = Algebra::FixedSize::add(force[behind], added_force);
    torque[behind] = Algebra::FixedSize::add(torque[behind], added_torque);
  }
};

/// Displacement (m), velocity (m/s) and acceleration (m/s^2) of a point
/// relative to its section, body components.
template <std::floating_point Field = double>
struct RelativeMotion
{
  Vector3<Field> displacement;
  Vector3<Field> velocity;
  Vector3<Field> acceleration;
};

/// Gravity minus the acceleration of a point, m/s^2: equation (9.2). Writes
/// where the point is, m from O, to `position`.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE Vector3<Field> apparent_gravity(
  const BeamSection<Field, N>& section,
  const FlexibleState<Field, N>& state,
  const FlexibleAcceleration<Field, N>& acceleration,
  const Vector3<Field>& gravity,
  const RelativeMotion<Field>& extra,
  Vector3<Field>& position)
{
  using namespace Algebra::FixedSize;
  const auto motion = SectionMotion<Field>::of(section, state);
  const Vector3<Field>& omega {state.angular_velocity};
  position = add(motion.position, extra.displacement);
  // Of the point relative to the body axes.
  const Vector3<Field> velocity {add(
    subtract(motion.velocity, cross(omega, motion.position)), extra.velocity)};
  Vector3<Field> second {extra.acceleration};
  for (int i {0}; i < N; ++i)
  {
    const Field rate {acceleration.generalized[i]};
    second[0] += section.axial[i] * rate;
    second[1] += section.lateral_y[i] * rate;
    second[2] += section.lateral_z[i] * rate;
  }
  // omega x (omega x p) + 2 omega x p' = omega x (omega x p + 2 p').
  const Vector3<Field> turning {cross(
    omega,
    add(cross(omega, position), scale(velocity, static_cast<Field>(2))))};
  const Vector3<Field> of_point {add(
    add(acceleration.linear, cross(acceleration.angular, position)),
    add(turning, second))};
  return subtract(gravity, of_point);
}

/// The section at a station between two load stations, linear between theirs.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE BeamSection<Field, N> section_near(
  const LoadStation<Field, N> (&stations)[LOAD_STATION_CAPACITY],
  const int count,
  const Field station)
{
  int index {0};
  while (index + 2 < count && station >= stations[index + 1].section.station)
  {
    ++index;
  }
  const BeamSection<Field, N>& lower {stations[index].section};
  const BeamSection<Field, N>& upper {stations[index + 1].section};
  const Field fraction {
    (station - lower.station) / (upper.station - lower.station)};
  const auto blend = [fraction](const Field a, const Field b)
  {
    return a + fraction * (b - a);
  };
  BeamSection<Field, N> section;
  section.station = station;
  for (int i {0}; i < N; ++i)
  {
    section.axial[i] = blend(lower.axial[i], upper.axial[i]);
    section.lateral_y[i] = blend(lower.lateral_y[i], upper.lateral_y[i]);
    section.lateral_z[i] = blend(lower.lateral_z[i], upper.lateral_z[i]);
    section.slope_y[i] = blend(lower.slope_y[i], upper.slope_y[i]);
    section.slope_z[i] = blend(lower.slope_z[i], upper.slope_z[i]);
    section.torsion[i] = blend(lower.torsion[i], upper.torsion[i]);
  }
  return section;
}

/// The bending moment (N m) at every load station, entry by entry; zero for the
/// entries that are not used. Equation (9.3) of the note.
///
/// `loads` holds the external loads of the instant, `acceleration` the solution
/// of the equations of motion for them, `gravity` is in body components, m/s^2.
/// `propellant` in kg is that of `mass`.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE void bending_moments(
  const FlightVehicle<Field, N>& vehicle,
  const Field dry_mass_factor,
  const Field (&propellant)[TANK_CAPACITY],
  const MassProperties<Field, N>& mass,
  const FlexibleState<Field, N>& state,
  const FlexibleAcceleration<Field, N>& acceleration,
  const Vector3<Field>& gravity,
  LoadsBetweenStations<Field> loads,
  Field (&result)[LOAD_STATION_CAPACITY])
{
  using namespace Algebra::FixedSize;
  const Field zero {static_cast<Field>(0)};
  const int count {vehicle.load_station_count};
  for (int j {0}; j < LOAD_STATION_CAPACITY; ++j)
  {
    result[j] = zero;
  }
  if (count == 0)
  {
    return;
  }
  StationMasses<Field> lumped {StationMasses<Field>::zero()};
  for (int j {0}; j < count; ++j)
  {
    const LoadStation<Field, N>& station {vehicle.load_stations[j]};
    lumped.mass[j] = dry_mass_factor * station.structure_mass;
    lumped.rotary_inertia[j] =
      dry_mass_factor * station.structure_rotary_inertia;
  }
  for (int k {0}; k < vehicle.tank_count; ++k)
  {
    const FlightTank<Field, N>& tank {vehicle.tanks[k]};
    const TankLocation<Field> at {tank.locate(propellant[k])};
    const Field shares[2] {static_cast<Field>(1) - at.fraction, at.fraction};
    for (int offset {0}; offset < 2; ++offset)
    {
      const StationMasses<Field>& liquid {
        tank.knots[at.index + offset].load_stations};
      for (int j {0}; j < count; ++j)
      {
        lumped.mass[j] += shares[offset] * liquid.mass[j];
        lumped.rotary_inertia[j] += shares[offset] * liquid.rotary_inertia[j];
      }
    }
  }

  // Each slosh mass as an item of its own, at its displaced place.
  for (int k {0}; k < TANK_CAPACITY; ++k)
  {
    if (!mass.has_slosh[k])
    {
      continue;
    }
    const SloshParameters<Field>& slosh {mass.slosh[k]};
    lumped.add(-slosh.mass, zero, slosh.station, loads.station, count);
    const int y {slosh.coordinates.y};
    const int z {slosh.coordinates.z};
    const RelativeMotion<Field> extra {
      {{zero, state.generalized_displacement[y],
        state.generalized_displacement[z]}},
      {{zero, state.generalized_velocity[y], state.generalized_velocity[z]}},
      {{zero, acceleration.generalized[y], acceleration.generalized[z]}}};
    Vector3<Field> position;
    const Vector3<Field> specific {apparent_gravity(
      section_near(vehicle.load_stations, count, slosh.station), state,
      acceleration, gravity, extra, position)};
    const Vector3<Field> force {scale(specific, slosh.mass)};
    loads.add(slosh.station, force, cross(position, force));
  }

  const RelativeMotion<Field> none {
    zero_vector<Field>(), zero_vector<Field>(), zero_vector<Field>()};
  Vector3<Field> force {zero_vector<Field>()};
  Vector3<Field> torque {zero_vector<Field>()};
  for (int j {count - 1}; j >= 0; --j)
  {
    force = add(force, loads.force[j + 1]);
    torque = add(torque, loads.torque[j + 1]);
    const BeamSection<Field, N>& section {vehicle.load_stations[j].section};
    Vector3<Field> position;
    const Vector3<Field> specific {apparent_gravity(
      section, state, acceleration, gravity, none, position)};
    const Vector3<Field> moment {subtract(torque, cross(position, force))};
    result[j] = std::sqrt(moment[1] * moment[1] + moment[2] * moment[2]);
    const Vector3<Field> weight {scale(specific, lumped.mass[j])};
    force = add(force, weight);
    torque = add(torque, cross(position, weight));
    Vector3<Field> turning {acceleration.angular};
    for (int i {0}; i < N; ++i)
    {
      turning[1] -= section.slope_z[i] * acceleration.generalized[i];
      turning[2] += section.slope_y[i] * acceleration.generalized[i];
    }
    // J omega' + omega x (J omega) of the disk that the station stands for.
    const Vector3<Field>& omega {state.angular_velocity};
    const Field across {lumped.rotary_inertia[j]};
    const Field gyroscopic {
      dry_mass_factor * vehicle.load_stations[j].structure_axial_inertia -
        across};
    torque[1] -= across * turning[1] + gyroscopic * omega[0] * omega[2];
    torque[2] -= across * turning[2] - gyroscopic * omega[0] * omega[1];
  }
}

static_assert(std::is_trivially_copyable_v<LoadsBetweenStations<double>>);
static_assert(std::is_aggregate_v<LoadsBetweenStations<double>>);

} // namespace Simulation
} // namespace Flight

#endif // FLIGHT_SIMULATION_BENDING_MOMENT_H
