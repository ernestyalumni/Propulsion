//! The motion of an entry vehicle as a point mass with lift and drag, and its
//! integration down to a speed.
//!
//! Sections 3 and 5.1 of `documents/derivations/EntryAndLandingGuidance.md`.

use super::entry_corridor::stagnation_point_heat_flux;
use super::lift_and_drag::LiftAndDrag;
use super::{positive, DescentError};
use crate::guidance::attitude_reference::closest_perpendicular;
use cosmos_atmosphere::planet::{
  geodetic_position, gravitational_acceleration, gravitational_potential,
  surface_frame_velocity, Planet, EARTH_STANDARD_GRAVITY};
use cosmos_atmosphere::planetary_atmosphere::PlanetaryAtmosphere;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add_scaled, cross, dot, norm, norm_squared, scale, subtract, Vector3};
use cosmos_numerical::ode::runge_kutta::state_vector::{
  runge_kutta_4_step_state, StateVector};

/// The greatest number of integration steps of a prediction.
pub const PREDICTION_STEPS: usize = 200;
/// The number of steps in which drag alone would bring the speed down to the
/// end speed, `N_V` of equation (5.1). The other steps are for the coast.
pub const SPEED_STEPS: usize = 120;
/// s, the longest step, taken where the air is too thin to slow the vehicle.
pub const LONGEST_STEP: f64 = 10.0;

/// The vehicle as the prediction needs it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntryVehicle<T: RealField, const N: usize>
{
  /// Along the angle-of-attack schedule that the vehicle flies.
  pub lift_and_drag: LiftAndDrag<T, N>,
  /// m, of the point whose heating is counted.
  pub nose_radius: T,
  /// kg^(1/2)/m, from
  /// [`heat_flux_coefficient`](super::entry_corridor::heat_flux_coefficient).
  pub heat_flux_coefficient: T,
}

impl<T: RealField, const N: usize> EntryVehicle<T, N>
{
  /// Radius in m and coefficient in kg^(1/2)/m, both above zero.
  pub fn new(
    lift_and_drag: LiftAndDrag<T, N>,
    nose_radius: T,
    heat_flux_coefficient: T) -> Result<Self, DescentError<T>>
  {
    Ok(Self {
      lift_and_drag,
      nose_radius: positive(nose_radius, "nose_radius")?,
      heat_flux_coefficient:
        positive(heat_flux_coefficient, "heat_flux_coefficient")?,
    })
  }
}

/// What acts on the vehicle at one state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntryMotion<T: RealField>
{
  /// m/s^2, gravitation, lift and drag, inertial components.
  pub acceleration: Vector3<T>,
  /// m/s, relative to air that turns with the planet.
  pub air_speed: T,
  /// m, above the ellipsoid of the planet that was passed in.
  pub altitude: T,
  /// kg/m^3
  pub density: T,
  /// Pa
  pub dynamic_pressure: T,
  /// m/s^2, of the lift, whatever its direction.
  pub lift: T,
  /// m/s^2, of the drag.
  pub drag: T,
}

/// Equation (3.1): the acceleration at an inertial position in m and velocity
/// in m/s, with the lift turned from the vertical plane by a bank angle given
/// by its cosine and sine. A cosine alone, with a sine of zero, is the vertical
/// part of a lift whose sign alternates. In still air there is no lift or drag.
pub fn entry_motion<T: RealField, const N: usize>(
  planet: &Planet<T>,
  atmosphere: &PlanetaryAtmosphere<T>,
  vehicle: &EntryVehicle<T, N>,
  position: &Vector3<T>,
  velocity: &Vector3<T>,
  bank_cosine: T,
  bank_sine: T) -> EntryMotion<T>
{
  let altitude = geodetic_position(planet, position).altitude;
  let air = atmosphere.state_at_altitude(altitude);
  let air_velocity =
    subtract(velocity, &surface_frame_velocity(planet, position));
  let air_speed = norm(&air_velocity);
  let dynamic_pressure =
    air.density * air_speed * air_speed / T::from_f64(2.0);
  let mach = air_speed / air.speed_of_sound;
  let lift = dynamic_pressure * vehicle.lift_and_drag.lift(mach);
  let drag = dynamic_pressure * vehicle.lift_and_drag.drag(mach);

  let mut acceleration = gravitational_acceleration(planet, position);
  if air_speed > T::zero()
  {
    let forward = scale(&air_velocity, T::one() / air_speed);
    let upward = closest_perpendicular(&forward, position);
    let right = cross(&forward, &upward);
    acceleration = add_scaled(&acceleration, -drag, &forward);
    acceleration = add_scaled(&acceleration, lift * bank_cosine, &upward);
    acceleration = add_scaled(&acceleration, lift * bank_sine, &right);
  }
  EntryMotion {
    acceleration,
    air_speed,
    altitude,
    density: air.density,
    dynamic_pressure,
    lift,
    drag,
  }
}

/// Where a prediction ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntryBounds<T: RealField>
{
  /// m/s relative to the air, at which the entry is over.
  pub end_speed: T,
  /// m, below which a flight counts as fallen short.
  pub floor_altitude: T,
  /// m, above which a climbing vehicle counts as skipped out.
  pub ceiling_altitude: T,
}

impl<T: RealField> EntryBounds<T>
{
  /// Speed in m/s, above zero; altitudes in m, the ceiling above the floor.
  pub fn new(
    end_speed: T,
    floor_altitude: T,
    ceiling_altitude: T) -> Result<Self, DescentError<T>>
  {
    if !(floor_altitude.is_finite() && ceiling_altitude.is_finite()
      && ceiling_altitude > floor_altitude)
    {
      return Err(DescentError::OutOfRange("ceiling_altitude"));
    }
    Ok(Self {
      end_speed: positive(end_speed, "end_speed")?,
      floor_altitude,
      ceiling_altitude,
    })
  }
}

/// How a predicted entry ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryEnd
{
  /// At the end speed.
  SpeedReached,
  /// At the floor, faster than the end speed.
  FellShort,
  /// Climbing through the ceiling.
  SkippedOut,
  /// Still flying after the last step.
  StepsUsedUp,
}

/// A predicted entry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntryPrediction<T: RealField>
{
  pub end: EntryEnd,
  /// s, from now to the end.
  pub duration: T,
  /// m, inertial, at the end.
  pub position: Vector3<T>,
  /// m/s, inertial, at the end.
  pub velocity: Vector3<T>,
  /// J/m^2 at the stagnation point, convective, cold wall.
  pub heat_load: T,
  /// W/m^2, greatest value at a step.
  pub peak_heat_flux: T,
  /// Pa, greatest value at a step.
  pub peak_dynamic_pressure: T,
  /// Greatest aerodynamic force at a step over mass times 9.80665 m/s^2.
  pub peak_load_factor: T,
}

/// Fly on from an inertial position in m and velocity in m/s with the vertical
/// part `lift_fraction = cos(bank)` of the lift and no lateral part, until one
/// of the bounds is met: section 5.1.
pub fn predict_entry<T: RealField, const N: usize>(
  planet: &Planet<T>,
  atmosphere: &PlanetaryAtmosphere<T>,
  vehicle: &EntryVehicle<T, N>,
  bounds: &EntryBounds<T>,
  position: &Vector3<T>,
  velocity: &Vector3<T>,
  lift_fraction: T) -> EntryPrediction<T>
{
  predict_entry_refined(
    planet, atmosphere, vehicle, bounds, position, velocity, lift_fraction, 1)
}

fn position_of<T: RealField>(state: &[T; 7]) -> Vector3<T>
{
  [state[0], state[1], state[2]]
}

fn velocity_of<T: RealField>(state: &[T; 7]) -> Vector3<T>
{
  [state[3], state[4], state[5]]
}

/// The prediction with every step divided by `refinement`.
#[allow(clippy::too_many_arguments)]
pub(super) fn predict_entry_refined<T: RealField, const N: usize>(
  planet: &Planet<T>,
  atmosphere: &PlanetaryAtmosphere<T>,
  vehicle: &EntryVehicle<T, N>,
  bounds: &EntryBounds<T>,
  position: &Vector3<T>,
  velocity: &Vector3<T>,
  lift_fraction: T,
  refinement: usize) -> EntryPrediction<T>
{
  let (zero, one) = (T::zero(), T::one());
  let motion_at = |state: &[T; 7]| entry_motion(
    planet, atmosphere, vehicle, &position_of(state), &velocity_of(state),
    lift_fraction, zero);
  let flux = |motion: &EntryMotion<T>| stagnation_point_heat_flux(
    vehicle.heat_flux_coefficient, vehicle.nose_radius, motion.density,
    motion.air_speed);
  let derivative = |_time: T, state: &[T; 7]| {
    let motion = motion_at(state);
    let a = motion.acceleration;
    [state[3], state[4], state[5], a[0], a[1], a[2], flux(&motion)]
  };

  let mut state = [
    position[0], position[1], position[2],
    velocity[0], velocity[1], velocity[2], zero];
  let mut now = motion_at(&state);
  let mut prediction = EntryPrediction {
    end: EntryEnd::StepsUsedUp,
    duration: zero,
    position: *position,
    velocity: *velocity,
    heat_load: zero,
    peak_heat_flux: zero,
    peak_dynamic_pressure: zero,
    peak_load_factor: zero,
  };
  if now.air_speed <= bounds.end_speed
  {
    prediction.end = EntryEnd::SpeedReached;
    return prediction;
  }

  let parts = T::from_f64(refinement as f64);
  let longest = T::from_f64(LONGEST_STEP) / parts;
  let relative_loss = (now.air_speed / bounds.end_speed).natural_logarithm()
    / (T::from_f64(SPEED_STEPS as f64) * parts);
  for _ in 0..PREDICTION_STEPS * refinement
  {
    let load = (now.lift * now.lift + now.drag * now.drag).square_root()
      / T::from_f64(EARTH_STANDARD_GRAVITY);
    prediction.peak_load_factor = prediction.peak_load_factor.maximum(load);
    prediction.peak_heat_flux =
      prediction.peak_heat_flux.maximum(flux(&now));
    prediction.peak_dynamic_pressure =
      prediction.peak_dynamic_pressure.maximum(now.dynamic_pressure);

    let loss = relative_loss * now.air_speed;
    let step = if now.drag * longest > loss { loss / now.drag } else { longest };
    let next = runge_kutta_4_step_state(&derivative, zero, &state, step);
    let after = motion_at(&next);

    // The part of the step before the first of the two ends inside it.
    let mut part = one;
    if after.air_speed <= bounds.end_speed
    {
      part = (now.air_speed - bounds.end_speed)
        / (now.air_speed - after.air_speed);
      prediction.end = EntryEnd::SpeedReached;
    }
    if after.altitude < bounds.floor_altitude
    {
      let to_floor = ((now.altitude - bounds.floor_altitude)
        / (now.altitude - after.altitude)).maximum(zero);
      if prediction.end != EntryEnd::SpeedReached || to_floor < part
      {
        part = to_floor;
        prediction.end = EntryEnd::FellShort;
      }
    }
    let change: [T; 7] = core::array::from_fn(|i| next[i] - state[i]);
    state = if part < one { state.add_scaled(part, &change) } else { next };
    prediction.duration = prediction.duration + part * step;
    if prediction.end == EntryEnd::StepsUsedUp
      && after.altitude > bounds.ceiling_altitude
      && dot(&position_of(&state), &velocity_of(&state)) > zero
    {
      prediction.end = EntryEnd::SkippedOut;
    }
    if prediction.end != EntryEnd::StepsUsedUp
    {
      break;
    }
    now = after;
  }
  prediction.position = position_of(&state);
  prediction.velocity = velocity_of(&state);
  prediction.heat_load = state[6];
  prediction
}

/// J/kg, kinetic energy relative to the planet less the potentials whose
/// gradients are gravitation and the centrifugal acceleration: `E` of equation
/// (3.3). Only drag changes it. Inertial position in m and velocity in m/s.
pub fn planet_relative_energy<T: RealField>(
  planet: &Planet<T>,
  position: &Vector3<T>,
  velocity: &Vector3<T>) -> T
{
  let carried = surface_frame_velocity(planet, position);
  let relative = subtract(velocity, &carried);
  (norm_squared(&relative) - norm_squared(&carried)) / T::from_f64(2.0)
    - gravitational_potential(planet, position)
}
