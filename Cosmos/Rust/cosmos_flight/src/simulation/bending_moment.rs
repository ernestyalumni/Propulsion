//! The bending moment in the vehicle, from the loads and the inertia ahead of
//! each station. Note, section 9.
//!
//! C++ twin: `Flight/Simulation/BendingMoment.h`.

use cosmos_dynamics::flexible_body::{
  BodyPoint, FlexibleAcceleration, FlexibleState,
};
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, add_scaled, cross, scale, subtract, zero_vector, Vector3,
};

use super::loads::LoadItems;
use super::tank::TANK_PARTICLE_COUNT;
use super::vehicle::{
  FlightVehicle, LoadStation, LOAD_STATION_CAPACITY, TANK_CAPACITY,
};

/// Loads added up between the stations where the moment is wanted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoadsBetweenStations<T>
{
  station: [T; LOAD_STATION_CAPACITY],
  count: usize,
  /// Entry k: what enters ahead of k stations and not ahead of more. N, N m
  /// about O.
  force: [Vector3<T>; LOAD_STATION_CAPACITY + 1],
  torque: [Vector3<T>; LOAD_STATION_CAPACITY + 1],
}

impl<T: RealField> LoadsBetweenStations<T>
{
  pub fn new<const N: usize>(load_stations: &[LoadStation<T, N>]) -> Self
  {
    let mut result = Self
    {
      station: [T::zero(); LOAD_STATION_CAPACITY],
      count: load_stations.len(),
      force: [zero_vector(); LOAD_STATION_CAPACITY + 1],
      torque: [zero_vector(); LOAD_STATION_CAPACITY + 1],
    };
    for (station, given) in result.station.iter_mut().zip(load_stations)
    {
      *station = given.section.station;
    }
    result
  }
}

impl<T: RealField> LoadItems<T> for LoadsBetweenStations<T>
{
  fn add(&mut self, station: T, force: &Vector3<T>, torque: &Vector3<T>)
  {
    let mut behind = 0;
    while behind < self.count && self.station[behind] < station
    {
      behind += 1;
    }
    self.force[behind] = add(&self.force[behind], force);
    self.torque[behind] = add(&self.torque[behind], torque);
  }
}

/// Where a point of the body is, m from O, and gravity minus its acceleration,
/// m/s^2: equation (9.2). `point` holds its undeformed position and its shapes.
fn apparent_gravity<T: RealField, const N: usize>(
  point: &BodyPoint<T, N>,
  state: &FlexibleState<T, N>,
  acceleration: &FlexibleAcceleration<T, N>,
  gravity: &Vector3<T>) -> (Vector3<T>, Vector3<T>)
{
  let omega = &state.angular_velocity;
  let mut position = point.position;
  // Of the point relative to the body axes.
  let mut velocity = zero_vector();
  let mut second = zero_vector();
  for (i, shape) in point.mode_shapes.iter().enumerate()
  {
    position =
      add_scaled(&position, state.generalized_displacement[i], shape);
    velocity = add_scaled(&velocity, state.generalized_velocity[i], shape);
    second = add_scaled(&second, acceleration.generalized[i], shape);
  }
  // omega x (omega x p) + 2 omega x p' = omega x (omega x p + 2 p').
  let turning = cross(
    omega,
    &add_scaled(&cross(omega, &position), T::one() + T::one(), &velocity));
  let of_point = add(
    &add(&acceleration.linear, &cross(&acceleration.angular, &position)),
    &add(&turning, &second));
  (position, subtract(gravity, &of_point))
}

/// Force and torque about O that act at each load station.
struct StationForces<T>
{
  force: [Vector3<T>; LOAD_STATION_CAPACITY],
  torque: [Vector3<T>; LOAD_STATION_CAPACITY],
}

/// Spreads the apparent weight of the liquid that is fixed to a tank along its
/// depth: equation (9.4) of the note. `mass` is that of the liquid at each load
/// station, `forces` and `positions` belong to the two particles that stand for
/// it in the equations of motion. Sum and moment stay those of the particles.
fn spread_liquid<T: RealField>(
  mass: &[T],
  station: &[T],
  axis: &[Vector3<T>],
  positions: &[Vector3<T>; 2],
  undeformed: &[T; 2],
  forces: &[Vector3<T>; 2],
  result: &mut StationForces<T>)
{
  let zero = T::zero();
  let mut total = zero;
  let mut first = zero;
  for (&mass, &x) in mass.iter().zip(station)
  {
    total = total + mass;
    first = first + mass * x;
  }
  if !(total > zero)
  {
    return;
  }
  let centroid = first / total;
  let mut second = zero;
  for (&mass, &x) in mass.iter().zip(station)
  {
    second = second + mass / total * (x - centroid) * (x - centroid);
  }
  let force = add(&forces[0], &forces[1]);
  // How the force grows along the depth, N/m.
  let mut slope = zero_vector();
  if second > zero
  {
    for k in 0..2
    {
      slope = add_scaled(
        &slope, (undeformed[k] - centroid) / second, &forces[k]);
    }
  }
  let mut rest = add(
    &cross(&positions[0], &forces[0]), &cross(&positions[1], &forces[1]));
  let share_at = |j: usize| {
    scale(
      &add_scaled(&force, station[j] - centroid, &slope), mass[j] / total)
  };
  for j in 0..mass.len()
  {
    rest = subtract(&rest, &cross(&axis[j], &share_at(j)));
  }
  for j in 0..mass.len()
  {
    let share = share_at(j);
    result.force[j] = add(&result.force[j], &share);
    result.torque[j] = add(
      &result.torque[j],
      &add_scaled(&cross(&axis[j], &share), mass[j] / total, &rest));
  }
}

/// The bending moment (N m) at every load station, entry by entry; zero for the
/// entries that are not used. Equation (9.3) of the note.
///
/// `loads` holds the external loads of the instant, `acceleration` the solution
/// of the equations of motion for them, `gravity` is in body components, m/s^2,
/// `propellant` in kg.
pub fn bending_moments<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  dry_mass_factor: T,
  propellant: &[T; TANK_CAPACITY],
  state: &FlexibleState<T, N>,
  acceleration: &FlexibleAcceleration<T, N>,
  gravity: &Vector3<T>,
  loads: &LoadsBetweenStations<T>) -> [T; LOAD_STATION_CAPACITY]
{
  let zero = T::zero();
  let mut result = [zero; LOAD_STATION_CAPACITY];
  let stations = &vehicle.load_stations;
  let count = stations.len();
  if stations.is_empty()
  {
    return result;
  }
  let mut loads = *loads;
  let mut position = [zero_vector(); LOAD_STATION_CAPACITY];
  let mut specific = [zero_vector(); LOAD_STATION_CAPACITY];
  for (j, station) in stations.iter().enumerate()
  {
    (position[j], specific[j]) = apparent_gravity(
      &station.section.point(zero, zero), state, acceleration, gravity);
  }

  // The liquid pushes as its particles in the equations of motion do.
  let mut liquid = StationForces
  {
    force: [zero_vector(); LOAD_STATION_CAPACITY],
    torque: [zero_vector(); LOAD_STATION_CAPACITY],
  };
  for (k, tank) in vehicle.tanks.iter().enumerate()
  {
    let (index, fraction) = tank.locate(propellant[k]);
    for (knot, share) in [(index, T::one() - fraction), (index + 1, fraction)]
    {
      let knot = &tank.knots[knot];
      let mut at = [zero_vector(); TANK_PARTICLE_COUNT];
      let mut force = [zero_vector(); TANK_PARTICLE_COUNT];
      for (i, particle) in knot.particles.iter().enumerate()
      {
        let (point, apparent) =
          apparent_gravity(&particle.point(), state, acceleration, gravity);
        at[i] = point;
        force[i] = scale(&apparent, share * particle.mass);
      }
      let [lower, upper, slosh] = &knot.particles;
      spread_liquid(
        &knot.load_station_mass[..count], &loads.station[..count],
        &position[..count], &[at[0], at[1]],
        &[lower.position[0], upper.position[0]], &[force[0], force[1]],
        &mut liquid);
      loads.add(slosh.position[0], &force[2], &cross(&at[2], &force[2]));
    }
  }

  let [p, q, r] = state.angular_velocity;
  let mut force = zero_vector();
  let mut torque = zero_vector();
  for j in (0..count).rev()
  {
    let station = &stations[j];
    force = add(&force, &loads.force[j + 1]);
    torque = add(&torque, &loads.torque[j + 1]);
    let [_, moment_y, moment_z] =
      subtract(&torque, &cross(&position[j], &force));
    result[j] = (moment_y * moment_y + moment_z * moment_z).square_root();
    let weight =
      scale(&specific[j], dry_mass_factor * station.structure_mass);
    force = add(&force, &add(&weight, &liquid.force[j]));
    torque = add(
      &torque, &add(&cross(&position[j], &weight), &liquid.torque[j]));
    let mut turning = acceleration.angular;
    for i in 0..N
    {
      let rate = acceleration.generalized[i];
      turning[1] = turning[1] - station.section.slope_z[i] * rate;
      turning[2] = turning[2] + station.section.slope_y[i] * rate;
    }
    // J omega' + omega x (J omega) of the disk that the station stands for.
    let across = dry_mass_factor * station.structure_rotary_inertia;
    let gyroscopic =
      dry_mass_factor * station.structure_axial_inertia - across;
    torque[1] = torque[1] - (across * turning[1] + gyroscopic * p * r);
    torque[2] = torque[2] - (across * turning[2] - gyroscopic * p * q);
  }
  result
}

#[cfg(test)]
mod tests
{
  use super::*;

  /// On a straight axis two forces across it become station forces with the same
  /// sum and the same moment, and no couple is left to share.
  #[test]
  fn liquid_spread_along_a_straight_axis_leaves_no_couple()
  {
    let station = [3.0, 5.0, 7.0, 9.0];
    let mass = [10.0, 40.0, 30.0, 5.0];
    let axis = station.map(|x| [x, 0.0, 0.0]);
    let undeformed = [4.5, 7.5];
    let forces = [[2.0, 7.0, -1.0], [-1.0, -3.0, 4.0]];
    let mut result = StationForces
    {
      force: [[0.0; 3]; LOAD_STATION_CAPACITY],
      torque: [[0.0; 3]; LOAD_STATION_CAPACITY],
    };
    spread_liquid(
      &mass, &station, &axis, &undeformed.map(|x| [x, 0.0, 0.0]), &undeformed,
      &forces, &mut result);
    for k in 0..3
    {
      let sum: f64 = result.force.iter().map(|f| f[k]).sum();
      assert!((sum - forces[0][k] - forces[1][k]).abs() < 1.0e-12);
      let first: f64 =
        result.force.iter().zip(station).map(|(f, x)| x * f[k]).sum();
      let expected = 4.5 * forces[0][k] + 7.5 * forces[1][k];
      assert!((first - expected).abs() < 1.0e-12, "{first} {expected}");
    }
    for (j, x) in station.iter().enumerate()
    {
      let own = cross(&[*x, 0.0, 0.0], &result.force[j]);
      for k in 0..3
      {
        assert!((result.torque[j][k] - own[k]).abs() < 1.0e-12);
      }
    }
  }
}
