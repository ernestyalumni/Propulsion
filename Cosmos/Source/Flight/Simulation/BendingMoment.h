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
#include "Flight/Simulation/FlightVehicle.h"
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

/// Where a point of the body is, m from O, and gravity minus its acceleration
/// there, m/s^2.
template <std::floating_point Field = double>
struct ApparentGravity
{
  Vector3<Field> position;
  Vector3<Field> specific;
};

/// Equation (9.2). `point` holds the undeformed position and the shapes.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE ApparentGravity<Field> apparent_gravity(
  const BodyPoint<Field, N>& point,
  const FlexibleState<Field, N>& state,
  const FlexibleAcceleration<Field, N>& acceleration,
  const Vector3<Field>& gravity)
{
  using namespace Algebra::FixedSize;
  const Vector3<Field>& omega {state.angular_velocity};
  Vector3<Field> position {point.position};
  // Of the point relative to the body axes.
  Vector3<Field> velocity {zero_vector<Field>()};
  Vector3<Field> second {zero_vector<Field>()};
  for (int i {0}; i < N; ++i)
  {
    const Vector3<Field>& shape {point.mode_shapes[i]};
    position = add_scaled(position, state.generalized_displacement[i], shape);
    velocity = add_scaled(velocity, state.generalized_velocity[i], shape);
    second = add_scaled(second, acceleration.generalized[i], shape);
  }
  // omega x (omega x p) + 2 omega x p' = omega x (omega x p + 2 p').
  const Vector3<Field> turning {cross(
    omega,
    add_scaled(cross(omega, position), static_cast<Field>(2), velocity))};
  const Vector3<Field> of_point {add(
    add(acceleration.linear, cross(acceleration.angular, position)),
    add(turning, second))};
  return ApparentGravity<Field> {position, subtract(gravity, of_point)};
}

/// Force and torque about O that act at each load station.
template <std::floating_point Field = double>
struct StationForces
{
  Vector3<Field> force[LOAD_STATION_CAPACITY];
  Vector3<Field> torque[LOAD_STATION_CAPACITY];
};

/// One of the two particles that stand for the liquid fixed to a tank: where it
/// rests on the axis (m), where it is now, and its apparent weight (N).
template <std::floating_point Field = double>
struct LiquidWeight
{
  Field station;
  Vector3<Field> position;
  Vector3<Field> force;
};

/// Spreads the apparent weight of the liquid that is fixed to a tank along its
/// depth: equation (9.4) of the note. `mass` is that of the liquid at each of
/// the `count` load stations, `axis` where these are now. Sum and moment stay
/// those of the pair of particles.
template <std::floating_point Field>
COSMOS_HOST_DEVICE void spread_liquid(
  const Field (&mass)[LOAD_STATION_CAPACITY],
  const Field (&station)[LOAD_STATION_CAPACITY],
  const Vector3<Field> (&axis)[LOAD_STATION_CAPACITY],
  const int count,
  const LiquidWeight<Field> (&pair)[2],
  StationForces<Field>& result)
{
  using namespace Algebra::FixedSize;
  const Field zero {static_cast<Field>(0)};
  Field total {zero};
  Field first {zero};
  for (int j {0}; j < count; ++j)
  {
    total += mass[j];
    first += mass[j] * station[j];
  }
  if (!(total > zero))
  {
    return;
  }
  const Field centroid {first / total};
  Field second {zero};
  for (int j {0}; j < count; ++j)
  {
    second += mass[j] / total * (station[j] - centroid) *
      (station[j] - centroid);
  }
  const Vector3<Field> force {add(pair[0].force, pair[1].force)};
  // How the force grows along the depth, N/m.
  Vector3<Field> slope {zero_vector<Field>()};
  if (second > zero)
  {
    for (const LiquidWeight<Field>& weight : pair)
    {
      slope = add_scaled(
        slope, (weight.station - centroid) / second, weight.force);
    }
  }
  Vector3<Field> rest {add(
    cross(pair[0].position, pair[0].force),
    cross(pair[1].position, pair[1].force))};
  Vector3<Field> share[LOAD_STATION_CAPACITY];
  for (int j {0}; j < count; ++j)
  {
    share[j] = scale(
      add_scaled(force, station[j] - centroid, slope), mass[j] / total);
    rest = subtract(rest, cross(axis[j], share[j]));
  }
  for (int j {0}; j < count; ++j)
  {
    result.force[j] = add(result.force[j], share[j]);
    result.torque[j] = add(
      result.torque[j],
      add_scaled(cross(axis[j], share[j]), mass[j] / total, rest));
  }
}

/// The bending moment (N m) at every load station, entry by entry; zero for the
/// entries that are not used. Equation (9.3) of the note.
///
/// `loads` holds the external loads of the instant, `acceleration` the solution
/// of the equations of motion for them, `gravity` is in body components, m/s^2,
/// `propellant` in kg.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE void bending_moments(
  const FlightVehicle<Field, N>& vehicle,
  const Field dry_mass_factor,
  const Field (&propellant)[TANK_CAPACITY],
  const FlexibleState<Field, N>& state,
  const FlexibleAcceleration<Field, N>& acceleration,
  const Vector3<Field>& gravity,
  LoadsBetweenStations<Field> loads,
  Field (&result)[LOAD_STATION_CAPACITY])
{
  using namespace Algebra::FixedSize;
  const Field zero {static_cast<Field>(0)};
  const int count {vehicle.load_station_count};
  Vector3<Field> position[LOAD_STATION_CAPACITY];
  Vector3<Field> specific[LOAD_STATION_CAPACITY];
  StationForces<Field> liquid {};
  for (int j {0}; j < LOAD_STATION_CAPACITY; ++j)
  {
    result[j] = zero;
  }
  for (int j {0}; j < count; ++j)
  {
    const ApparentGravity<Field> at {apparent_gravity(
      vehicle.load_stations[j].section.point(zero, zero), state, acceleration,
      gravity)};
    position[j] = at.position;
    specific[j] = at.specific;
  }

  // The liquid pushes as its particles in the equations of motion do.
  for (int k {0}; k < (count > 0 ? vehicle.tank_count : 0); ++k)
  {
    const FlightTank<Field, N>& tank {vehicle.tanks[k]};
    const TankLocation<Field> at {tank.locate(propellant[k])};
    const Field shares[2] {static_cast<Field>(1) - at.fraction, at.fraction};
    for (int offset {0}; offset < 2; ++offset)
    {
      const TankKnot<Field, N>& knot {tank.knots[at.index + offset]};
      LiquidWeight<Field> weights[TANK_PARTICLE_COUNT];
      for (int i {0}; i < TANK_PARTICLE_COUNT; ++i)
      {
        const MassParticle<Field, N>& particle {knot.particles[i]};
        const ApparentGravity<Field> of {
          apparent_gravity(particle.point(), state, acceleration, gravity)};
        weights[i] = LiquidWeight<Field> {
          particle.position[0],
          of.position,
          scale(of.specific, shares[offset] * particle.mass)};
      }
      const LiquidWeight<Field> pair[2] {weights[0], weights[1]};
      spread_liquid(
        knot.load_station_mass, loads.station, position, count, pair, liquid);
      const LiquidWeight<Field>& slosh {weights[2]};
      loads.add(
        slosh.station, slosh.force, cross(slosh.position, slosh.force));
    }
  }

  const Vector3<Field>& omega {state.angular_velocity};
  Vector3<Field> force {zero_vector<Field>()};
  Vector3<Field> torque {zero_vector<Field>()};
  for (int j {count - 1}; j >= 0; --j)
  {
    const LoadStation<Field, N>& station {vehicle.load_stations[j]};
    force = add(force, loads.force[j + 1]);
    torque = add(torque, loads.torque[j + 1]);
    const Vector3<Field> moment {subtract(torque, cross(position[j], force))};
    result[j] = std::sqrt(moment[1] * moment[1] + moment[2] * moment[2]);
    const Vector3<Field> weight {
      scale(specific[j], dry_mass_factor * station.structure_mass)};
    force = add(force, add(weight, liquid.force[j]));
    torque = add(torque, add(cross(position[j], weight), liquid.torque[j]));
    Vector3<Field> turning {acceleration.angular};
    for (int i {0}; i < N; ++i)
    {
      turning[1] -= station.section.slope_z[i] * acceleration.generalized[i];
      turning[2] += station.section.slope_y[i] * acceleration.generalized[i];
    }
    // J omega' + omega x (J omega) of the disk that the station stands for.
    const Field across {dry_mass_factor * station.structure_rotary_inertia};
    const Field gyroscopic {
      dry_mass_factor * station.structure_axial_inertia - across};
    torque[1] -= across * turning[1] + gyroscopic * omega[0] * omega[2];
    torque[2] -= across * turning[2] - gyroscopic * omega[0] * omega[1];
  }
}

static_assert(std::is_trivially_copyable_v<LoadsBetweenStations<double>>);
static_assert(std::is_aggregate_v<LoadsBetweenStations<double>>);

} // namespace Simulation
} // namespace Flight

#endif // FLIGHT_SIMULATION_BENDING_MOMENT_H
