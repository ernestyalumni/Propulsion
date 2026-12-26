//! The bending moment in the vehicle, from the loads and the inertia ahead of
//! each station. Note, section 9.
//!
//! C++ twin: `Flight/Simulation/BendingMoment.h`.

use cosmos_dynamics::flexible_body::{
  BeamSection, FlexibleAcceleration, FlexibleState,
};
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, cross, scale, subtract, zero_vector, Vector3,
};

use super::loads::LoadItems;
use super::mass_properties::MassProperties;
use super::section_load::SectionMotion;
use super::vehicle::{
  FlightVehicle, LoadStation, StationMasses, LOAD_STATION_CAPACITY,
  TANK_CAPACITY,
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

/// Gravity minus the acceleration of a point, m/s^2: equation (9.2).
/// `extra` is the displacement, velocity and acceleration of the point relative
/// to its section, body components.
fn apparent_gravity<T: RealField, const N: usize>(
  section: &BeamSection<T, N>,
  state: &FlexibleState<T, N>,
  acceleration: &FlexibleAcceleration<T, N>,
  gravity: &Vector3<T>,
  extra: &[Vector3<T>; 3]) -> (Vector3<T>, Vector3<T>)
{
  let motion = SectionMotion::new(section, state);
  let omega = &state.angular_velocity;
  let position = add(&motion.position, &extra[0]);
  // Of the point relative to the body axes.
  let mut velocity = add(
    &subtract(&motion.velocity, &cross(omega, &motion.position)), &extra[1]);
  let mut second = extra[2];
  for i in 0..N
  {
    let rate = acceleration.generalized[i];
    let shape =
      [section.axial[i], section.lateral_y[i], section.lateral_z[i]];
    for k in 0..3
    {
      second[k] = second[k] + shape[k] * rate;
    }
  }
  // omega x (omega x p) + 2 omega x p' = omega x (omega x p + 2 p').
  velocity = scale(&velocity, T::one() + T::one());
  let turning = cross(omega, &add(&cross(omega, &position), &velocity));
  let of_point = add(
    &add(&acceleration.linear, &cross(&acceleration.angular, &position)),
    &add(&turning, &second));
  (position, subtract(gravity, &of_point))
}

/// The bending moment (N m) at every load station, entry by entry; zero for the
/// entries that are not used. Equation (9.3) of the note.
///
/// `loads` holds the external loads of the instant, `acceleration` the solution
/// of the equations of motion for them, `gravity` is in body components, m/s^2.
/// `propellant` in kg is that of `mass`.
#[allow(clippy::too_many_arguments)]
pub fn bending_moments<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  dry_mass_factor: T,
  propellant: &[T; TANK_CAPACITY],
  mass: &MassProperties<T, N>,
  state: &FlexibleState<T, N>,
  acceleration: &FlexibleAcceleration<T, N>,
  gravity: &Vector3<T>,
  loads: &LoadsBetweenStations<T>) -> [T; LOAD_STATION_CAPACITY]
{
  let zero = T::zero();
  let mut result = [zero; LOAD_STATION_CAPACITY];
  let stations = &vehicle.load_stations;
  if stations.is_empty()
  {
    return result;
  }
  let mut loads = *loads;
  let mut lumped = StationMasses::zero();
  for (j, station) in stations.iter().enumerate()
  {
    lumped.mass[j] = dry_mass_factor * station.structure_mass;
    lumped.rotary_inertia[j] =
      dry_mass_factor * station.structure_rotary_inertia;
  }
  for (k, tank) in vehicle.tanks.iter().enumerate()
  {
    let (index, fraction) = tank.locate(propellant[k]);
    for (knot, share) in [(index, T::one() - fraction), (index + 1, fraction)]
    {
      let liquid = &tank.knots[knot].load_stations;
      for j in 0..stations.len()
      {
        lumped.mass[j] = lumped.mass[j] + share * liquid.mass[j];
        lumped.rotary_inertia[j] =
          lumped.rotary_inertia[j] + share * liquid.rotary_inertia[j];
      }
    }
  }

  // Each slosh mass as an item of its own, at its displaced place.
  for slosh in mass.slosh.iter().flatten()
  {
    lumped.add(
      -slosh.mass, zero, slosh.station, &loads.station[..loads.count]);
    let nearest = section_near(stations, slosh.station);
    let (y, z) = (slosh.coordinates.y, slosh.coordinates.z);
    let extra = [
      [zero, state.generalized_displacement[y],
        state.generalized_displacement[z]],
      [zero, state.generalized_velocity[y], state.generalized_velocity[z]],
      [zero, acceleration.generalized[y], acceleration.generalized[z]]];
    let (position, specific) =
      apparent_gravity(&nearest, state, acceleration, gravity, &extra);
    let force = scale(&specific, slosh.mass);
    loads.add(slosh.station, &force, &cross(&position, &force));
  }

  let mut force = zero_vector();
  let mut torque = zero_vector();
  for j in (0..stations.len()).rev()
  {
    force = add(&force, &loads.force[j + 1]);
    torque = add(&torque, &loads.torque[j + 1]);
    let section = &stations[j].section;
    let (position, specific) = apparent_gravity(
      section, state, acceleration, gravity,
      &[zero_vector(); 3]);
    let [_, moment_y, moment_z] = subtract(&torque, &cross(&position, &force));
    result[j] = (moment_y * moment_y + moment_z * moment_z).square_root();
    let weight = scale(&specific, lumped.mass[j]);
    force = add(&force, &weight);
    torque = add(&torque, &cross(&position, &weight));
    let mut turning = acceleration.angular;
    for i in 0..N
    {
      let rate = acceleration.generalized[i];
      turning[1] = turning[1] - section.slope_z[i] * rate;
      turning[2] = turning[2] + section.slope_y[i] * rate;
    }
    // J omega' + omega x (J omega) of the disk that the station stands for.
    let [p, q, r] = state.angular_velocity;
    let across = lumped.rotary_inertia[j];
    let gyroscopic =
      dry_mass_factor * stations[j].structure_axial_inertia - across;
    torque[1] = torque[1] - (across * turning[1] + gyroscopic * p * r);
    torque[2] = torque[2] - (across * turning[2] - gyroscopic * p * q);
  }
  result
}

/// The section at a station between two load stations, linear between theirs.
fn section_near<T: RealField, const N: usize>(
  stations: &[LoadStation<T, N>],
  station: T) -> BeamSection<T, N>
{
  let mut index = 0;
  while index + 2 < stations.len()
    && station >= stations[index + 1].section.station
  {
    index += 1;
  }
  let (lower, upper) =
    (&stations[index].section, &stations[index + 1].section);
  let fraction =
    (station - lower.station) / (upper.station - lower.station);
  let blend = |a: &[T; N], b: &[T; N]| -> [T; N] {
    core::array::from_fn(|i| a[i] + fraction * (b[i] - a[i]))
  };
  BeamSection
  {
    station,
    axial: blend(&lower.axial, &upper.axial),
    lateral_y: blend(&lower.lateral_y, &upper.lateral_y),
    lateral_z: blend(&lower.lateral_z, &upper.lateral_z),
    slope_y: blend(&lower.slope_y, &upper.slope_y),
    slope_z: blend(&lower.slope_z, &upper.slope_z),
    torsion: blend(&lower.torsion, &upper.torsion),
  }
}
