//! The motion of an entry vehicle as a point mass with lift and drag, and its
//! integration down to a speed.
//!
//! Sections 3 and 5.1 of `documents/derivations/EntryAndLandingGuidance.md`.

use super::entry_corridor::{stagnation_point_heat_flux, EntryLimits};
use super::lift_and_drag::LiftAndDrag;
use super::{positive, DescentError};
use crate::guidance::attitude_reference::closest_perpendicular;
use cosmos_atmosphere::planet::{
  east_north_up, geodetic_position, gravitational_acceleration,
  gravitational_potential, surface_frame_velocity, Planet,
  EARTH_STANDARD_GRAVITY};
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
/// m, the greatest change of altitude in a step: a fraction of the height in
/// which the density changes by a factor of e. It counts in steep entries.
pub const GREATEST_CLIMB: f64 = 2000.0;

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
  pub ambient_pressure: T,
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
    ambient_pressure: air.pressure,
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

/// How the vehicle keeps above the altitudes that its limits and the floor
/// forbid, whatever the range asks for: section 5.4. The law flies by it, and
/// the prediction knows it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntryProtection<T: RealField>
{
  pub limits: EntryLimits<T>,
  /// m
  pub floor_altitude: T,
  /// s, the time constant with which the altitude may approach the lowest one
  /// that is allowed. About as long as the body needs to turn its lift upward,
  /// and longer than the sink speed over `e` times the acceleration that the
  /// lift gives.
  pub limit_time: T,
  /// The greatest `cos(bank)` that the vehicle may fly.
  pub greatest_lift_fraction: T,
}

impl<T: RealField> EntryProtection<T>
{
  /// The least `cos(bank)` with which the altitude approaches the lowest one
  /// allowed like a critically damped oscillator, or slower: equation (5.3).
  /// No more than the greatest one, and negative while there is nothing to
  /// fear. Inertial position in m and velocity in m/s, the altitude in m, the
  /// speed relative to the air in m/s, the ambient pressure and the dynamic
  /// pressure in Pa, all three above zero, lift and drag per dynamic pressure
  /// and mass in m^2/kg, the lift above zero.
  #[allow(clippy::too_many_arguments)]
  pub fn least_lift_fraction(
    &self,
    planet: &Planet<T>,
    position: &Vector3<T>,
    velocity: &Vector3<T>,
    altitude: T,
    air_speed: T,
    ambient_pressure: T,
    dynamic_pressure: T,
    lift: T,
    drag: T) -> T
  {
    let two = T::from_f64(2.0);
    let density = two * dynamic_pressure / (air_speed * air_speed);
    let gravity = norm(&gravitational_acceleration(planet, position));
    // The altitude grows along the normal of the ellipsoid, to which the
    // velocity of the ground is perpendicular.
    let vertical = east_north_up(&geodetic_position(planet, position))[2];
    let climb = dot(&vertical, velocity);
    let relief = (norm_squared(velocity) - climb * climb) / norm(position);
    let time = self.limit_time;
    // The limits move down while the vehicle slows down: equation (5.4).
    let deceleration =
      drag * dynamic_pressure + gravity * climb / air_speed;
    let slowed = air_speed
      * (-two * time * deceleration / air_speed).exponential();
    let scale_height = ambient_pressure / (density * gravity);
    let above_limits = scale_height
      * (self.limits.greatest_density(slowed, lift, drag) / density)
        .natural_logarithm();
    let above = above_limits.minimum(altitude - self.floor_altitude);
    // The upward part of the drag is not counted on.
    let bound = (gravity - relief - (two * climb + above / time) / time)
      / (lift * dynamic_pressure);
    bound.minimum(self.greatest_lift_fraction)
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
/// part `lift_fraction = cos(bank)` of the lift, or more in the steps at whose
/// beginning the protection asks for it, and no lateral part, until one of the
/// bounds is met: section 5.1.
#[allow(clippy::too_many_arguments)]
pub fn predict_entry<T: RealField, const N: usize>(
  planet: &Planet<T>,
  atmosphere: &PlanetaryAtmosphere<T>,
  vehicle: &EntryVehicle<T, N>,
  bounds: &EntryBounds<T>,
  protection: &EntryProtection<T>,
  position: &Vector3<T>,
  velocity: &Vector3<T>,
  lift_fraction: T) -> EntryPrediction<T>
{
  predict_entry_refined(
    planet, atmosphere, vehicle, bounds, protection, position, velocity,
    lift_fraction, 1)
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
  protection: &EntryProtection<T>,
  position: &Vector3<T>,
  velocity: &Vector3<T>,
  lift_fraction: T,
  refinement: usize) -> EntryPrediction<T>
{
  let (zero, one) = (T::zero(), T::one());
  let motion_at = |state: &[T; 7], lift_fraction: T| entry_motion(
    planet, atmosphere, vehicle, &position_of(state), &velocity_of(state),
    lift_fraction, zero);
  let flux = |motion: &EntryMotion<T>| stagnation_point_heat_flux(
    vehicle.heat_flux_coefficient, vehicle.nose_radius, motion.density,
    motion.air_speed);
  let mut state = [
    position[0], position[1], position[2],
    velocity[0], velocity[1], velocity[2], zero];
  let mut now = motion_at(&state, lift_fraction);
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
  let longest_step = T::from_f64(LONGEST_STEP) / parts;
  let greatest_climb = T::from_f64(GREATEST_CLIMB) / parts;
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

    let (place, moving) = (position_of(&state), velocity_of(&state));
    let mut flown = lift_fraction;
    if now.lift > zero
    {
      let pressure = now.dynamic_pressure;
      flown = flown.maximum(protection.least_lift_fraction(
        planet, &place, &moving, now.altitude, now.air_speed,
        now.ambient_pressure, pressure, now.lift / pressure,
        now.drag / pressure));
    }
    let derivative = |_time: T, state: &[T; 7]| {
      let motion = motion_at(state, flown);
      let a = motion.acceleration;
      [state[3], state[4], state[5], a[0], a[1], a[2], flux(&motion)]
    };

    // Equation (5.1).
    let climb = (dot(&place, &moving) / norm(&place)).absolute_value();
    let longest = if climb * longest_step > greatest_climb
      { greatest_climb / climb } else { longest_step };
    let loss = relative_loss * now.air_speed;
    let step =
      if now.drag * longest > loss { loss / now.drag } else { longest };
    let next = runge_kutta_4_step_state(&derivative, zero, &state, step);
    let after = motion_at(&next, lift_fraction);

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
      // Nothing of the step when it begins at or below the floor already.
      let to_floor = if now.altitude > bounds.floor_altitude
      {
        (now.altitude - bounds.floor_altitude)
          / (now.altitude - after.altitude)
      }
      else
      {
        zero
      };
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

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::guidance::descent::entry_corridor::{
    equilibrium_glide_density, EquilibriumGlide};
  use crate::guidance::descent::test_flight::{isothermal, World};

  /// kg^(1/2)/m, close to that of air.
  const HEATING: f64 = 1.75e-4;

  fn vehicle(lift: f64, drag: f64) -> EntryVehicle<f64, 2>
  {
    EntryVehicle::new(
      LiftAndDrag::new(&[1.0, 30.0], &[lift, lift], &[drag, drag]).unwrap(),
      4.5, HEATING).unwrap()
  }

  /// An inertial position and velocity: altitude in m, speed relative to the
  /// planet in m/s and its angle above the horizontal in degrees, flying east
  /// and north by equal parts from latitude 0.2, longitude 0.
  fn start(
    planet: &Planet<f64>, altitude: f64, speed: f64,
    degrees: f64) -> (Vector3<f64>, Vector3<f64>)
  {
    let (sine, cosine) = 0.2_f64.sin_cos();
    let up = [cosine, 0.0, sine];
    let north = [-sine, 0.0, cosine];
    let position = scale(&up, planet.equatorial_radius + altitude);
    let (climb, level) = degrees.to_radians().sin_cos();
    let along = 0.5_f64.sqrt() * level * speed;
    let mut velocity = scale(&up, climb * speed);
    velocity = add_scaled(&velocity, along, &north);
    velocity = add_scaled(&velocity, along, &[0.0, 1.0, 0.0]);
    let carried = surface_frame_velocity(planet, &position);
    (position, add_scaled(&velocity, 1.0, &carried))
  }

  /// Limits and a floor that no flight comes near.
  fn without_limits() -> EntryProtection<f64>
  {
    EntryProtection {
      limits:
        EntryLimits::new(1.0e12, 1.0e12, 1.0e12, 4.5, HEATING).unwrap(),
      floor_altitude: -1.0e9,
      limit_time: 15.0,
      greatest_lift_fraction: 1.0,
    }
  }

  /// m, over the ground of a planet at rest.
  fn ground(from: &Vector3<f64>, to: &Vector3<f64>, radius: f64) -> f64
  {
    radius * norm(&cross(from, to)).atan2(dot(from, to))
  }

  #[test]
  fn only_drag_changes_the_energy()
  {
    // With J2, rotation and a lift turned to the side, equation (3.3).
    for world in [World::earth(), World::mars()]
    {
      let vehicle = vehicle(1.5e-3, 3.8e-3);
      let planet = &world.planet;
      let (position, velocity) = start(planet, 7.0e4, 4500.0, -3.0);
      let fly = |_time: f64, y: &[f64; 7]| {
        let motion = entry_motion(
          planet, &world.atmosphere, &vehicle, &position_of(y),
          &velocity_of(y), 0.6, -0.8);
        let a = motion.acceleration;
        [y[3], y[4], y[5], a[0], a[1], a[2], motion.drag * motion.air_speed]
      };
      let (r, v) = (position, velocity);
      let mut y = [r[0], r[1], r[2], v[0], v[1], v[2], 0.0];
      let before = planet_relative_energy(planet, &position, &velocity);
      for _ in 0..1000
      {
        y = runge_kutta_4_step_state(&fly, 0.0, &y, 0.1);
      }
      let after =
        planet_relative_energy(planet, &position_of(&y), &velocity_of(&y));
      assert!(y[6] > 1.0e5);
      assert!((before - after - y[6]).abs() < 1e-8 * y[6],
        "{} {}", before - after, y[6]);
    }
  }

  #[test]
  fn a_glide_covers_the_range_of_the_closed_form()
  {
    // A sphere at rest under isothermal air: H = R T / (M g) = 6.6 km.
    let (radius, gravity) = (6.371e6, 9.81);
    let planet = Planet::new(
      gravity * radius * radius, radius, 0.0, 0.0, 0.0, gravity).unwrap();
    let air = isothermal(225.0, 0.029, 1.4, gravity, radius, 1.0e5);
    let scale_height: f64 = 8.314462618 * 225.0 / (0.029 * gravity);
    for (lift, drag) in [(8.0e-3, 4.0e-3), (4.0e-3, 4.0e-3)]
    {
      let vehicle = vehicle(lift, drag);
      // The closed form flies at one height: 60 km, in the middle.
      let middle = radius + 6.0e4;
      let glide = EquilibriumGlide {
        radius: middle, gravity: gravity * (radius / middle).powi(2),
        vertical_lift: lift, drag };
      let circular = glide.circular_speed();
      let (first, last) = (0.9 * circular, 0.5 * circular);
      let density = equilibrium_glide_density(first, radius, gravity, lift);
      let surface: f64 = 1.0e5 * 0.029 / (8.314462618 * 225.0);
      let level = scale_height * (surface / density).ln();
      let altitude = radius * level / (radius - level);
      let angle: f64 = glide.flight_path_angle(first, scale_height);
      let (position, velocity) =
        start(&planet, altitude, first, angle.to_degrees());
      let bounds = EntryBounds::new(last, 0.0, 2.0e5).unwrap();
      let found = predict_entry(
        &planet, &air, &vehicle, &bounds, &without_limits(), &position,
        &velocity, 1.0);
      assert_eq!(found.end, EntryEnd::SpeedReached);
      let range = ground(&position, &found.position, middle);
      // It leaves the slope of the path out, which is worth a percent or two.
      let load = glide.heat_load(first, last, HEATING, 4.5);
      for (a, b) in [(range, glide.range(first, last)),
        (found.duration, glide.duration(first, last)), (found.heat_load, load)]
      {
        assert!((a / b - 1.0).abs() < 0.03, "{a} {b}");
      }
    }
  }

  #[test]
  fn a_steep_fall_slows_down_as_allen_and_eggers_say()
  {
    // Without lift, almost without gravity, over a large planet: straight.
    let (radius, gravity) = (1.0e9, 9.81);
    let planet =
      Planet::new(1.0e6, radius, 0.0, 0.0, 0.0, 1.0e-9).unwrap();
    let air = isothermal(225.0, 0.029, 1.4, gravity, radius, 1.0e5);
    let scale_height: f64 = 8.314462618 * 225.0 / (0.029 * gravity);
    let drag = 2.0e-3;
    let (position, velocity) = start(&planet, 9.0e4, 7000.0, -40.0);
    let bounds = EntryBounds::new(1500.0, 0.0, 2.0e5).unwrap();
    let found = predict_entry(
      &planet, &air, &vehicle(0.0, drag), &bounds, &without_limits(),
      &position, &velocity, 1.0);
    assert_eq!(found.end, EntryEnd::SpeedReached);
    let surface: f64 = 1.0e5 * 0.029 / (8.314462618 * 225.0);
    let density = |altitude: f64| surface * (-altitude / scale_height).exp();
    let sine = 40.0_f64.to_radians().sin();
    let passed = density(norm(&found.position) - radius) - density(9.0e4);
    let expected =
      7000.0 * (-passed * scale_height * drag / (2.0 * sine)).exp();
    assert!((expected / 1500.0 - 1.0).abs() < 5e-4, "{expected}");
    // The greatest deceleration: V^2 sin / (2 e H), whatever the vehicle.
    let greatest = 7000.0_f64.powi(2) * sine
      / (2.0 * core::f64::consts::E * scale_height * 9.80665);
    assert!((found.peak_load_factor / greatest - 1.0).abs() < 2e-3);
    let speed = 7000.0 * (-0.5_f64).exp();
    let at_peak = sine / (scale_height * drag);
    let pressure = 0.5 * at_peak * speed * speed;
    assert!((found.peak_dynamic_pressure / pressure - 1.0).abs() < 2e-3);
  }

  /// Two entries: from low orbit at Earth, and at Mars from a path that is
  /// slower and faster than circular speed there.
  fn entries() -> [(World, [f64; 3], EntryBounds<f64>); 3]
  {
    let bounds = |speed| EntryBounds::new(speed, 1000.0, 1.3e5).unwrap();
    [
      (World::earth(), [1.2e5, 7500.0, -1.4], bounds(700.0)),
      (World::mars(), [1.1e5, 4700.0, -10.8], bounds(700.0)),
      (World::mars(), [1.1e5, 7400.0, -12.0], bounds(700.0)),
    ]
  }

  /// What the corrector relies on, without limits and with a rule that levels
  /// every dive.
  #[test]
  fn the_range_grows_with_the_upward_part_of_the_lift()
  {
    let vehicle = vehicle(1.52e-3, 3.8e-3);
    let held = EntryProtection {
      limits: EntryLimits::new(2.0e4, 4.0, 8.0e5, 4.5, HEATING).unwrap(),
      floor_altitude: 5000.0,
      limit_time: 20.0,
      greatest_lift_fraction: 0.98,
    };
    let mut skipped = 0;
    let mut short = 0;
    for protection in [without_limits(), held]
    {
      for (world, [altitude, speed, degrees], bounds) in entries()
      {
        let (position, velocity) =
          start(&world.planet, altitude, speed, degrees);
        let mut before = 0.0;
        let mut gone = false;
        let mut flights = 0;
        for i in 0..=40
        {
          let fraction = -1.0 + 0.05 * i as f64;
          let found = predict_entry(
            &world.planet, &world.atmosphere, &vehicle, &bounds, &protection,
            &position, &velocity, fraction);
          if matches!(found.end, EntryEnd::SkippedOut | EntryEnd::StepsUsedUp)
          {
            skipped += 1;
            gone = true;
            continue;
          }
          // Once a flight leaves the atmosphere, all with more lift do.
          assert!(!gone, "{speed} {fraction}");
          short += usize::from(found.end == EntryEnd::FellShort);
          flights += 1;
          let range = ground(&position, &found.position, 1.0);
          assert!(range > before, "{speed} {fraction} {range} {before}");
          before = range;
        }
        assert!(flights > 10);
      }
    }
    assert!(skipped > 5 && short > 0, "{skipped} {short}");
  }

  /// Fly on with the least lift that the protection asks for, and measure how
  /// the altitude moves: equation (5.3), with (5.4) for limits that sink with
  /// the speed. The air of the Mars of the tests has one temperature, so the
  /// height above a limit is known exactly.
  #[test]
  fn the_altitude_approaches_a_limit_like_a_damped_oscillator()
  {
    let world = World::mars();
    let (lift, drag) = (1.6e-3, 3.9e-3);
    let vehicle = vehicle(lift, drag);
    let wide = 1.0e12;
    // Altitude, speed, angle, then what the limits allow over what is there,
    // and the floor below the vehicle.
    for (altitude, angle, [pressure, load, flux], room) in [
      (5.0e4, -2.0, [1.29, wide, wide], wide),
      (5.0e4, -2.0, [wide, 1.33, wide], wide),
      (5.5e4, -3.0, [wide, wide, 1.22], wide),
      (5.0e4, -2.0, [wide; 3], 4500.0)]
    {
      let (position, velocity) =
        start(&world.planet, altitude, 5500.0, angle);
      let motion_at = |y: &[f64; 6], x: f64| entry_motion(
        &world.planet, &world.atmosphere, &vehicle, &[y[0], y[1], y[2]],
        &[y[3], y[4], y[5]], x, 0.0);
      let (r, v) = (position, velocity);
      let first = [r[0], r[1], r[2], v[0], v[1], v[2]];
      let now = motion_at(&first, 0.0);
      let square = now.air_speed * now.air_speed;
      let force = now.dynamic_pressure * lift.hypot(drag) / 9.80665;
      let protection = EntryProtection {
        limits: EntryLimits::new(
          pressure * now.dynamic_pressure, load * force,
          flux * HEATING * (now.density / 4.5).sqrt() * square * now.air_speed,
          4.5, HEATING).unwrap(),
        floor_altitude: now.altitude - room,
        limit_time: 15.0,
        greatest_lift_fraction: 1.0,
      };
      let x = protection.least_lift_fraction(
        &world.planet, &position, &velocity, now.altitude, now.air_speed,
        now.ambient_pressure, now.dynamic_pressure, lift, drag);
      assert!(x.abs() < 0.95, "{altitude} {x}");

      let gravity =
        norm(&gravitational_acceleration(&world.planet, &position));
      let scale_height = now.ambient_pressure / (now.density * gravity);
      // m, the altitude and the height above the lowest one allowed.
      let measure = |time: f64| {
        let y = runge_kutta_4_step_state(
          &|_: f64, y: &[f64; 6]| {
            let a = motion_at(y, x).acceleration;
            [y[3], y[4], y[5], a[0], a[1], a[2]]
          }, 0.0, &first, time);
        let then = motion_at(&y, x);
        let allowed =
          protection.limits.greatest_density(then.air_speed, lift, drag);
        let above = scale_height * (allowed / then.density).ln();
        (then.altitude, above.min(then.altitude - protection.floor_altitude))
      };
      let (step, time) = (0.5, protection.limit_time);
      let (before, middle, next) =
        (measure(-step), measure(0.0), measure(step));
      let acceleration =
        (next.0 - 2.0 * middle.0 + before.0) / (step * step);
      let rate = (next.1 - before.1) / (2.0 * step);
      let wanted = -(2.0 * rate + middle.1 / time) / time;
      // What the rule leaves out: the drag along the vertical, and the lift
      // that the inclination of the path takes away.
      let sine = -angle.to_radians().sin();
      let help = now.dynamic_pressure
        * (drag * sine - lift * x * (1.0 - (1.0 - sine * sine).sqrt()));
      assert!((acceleration - wanted - help).abs() < 0.1,
        "{acceleration} {wanted} {help}");
      assert!(help > 0.3);
      // Both terms count: the test would see either one missing.
      assert!((2.0 * rate / time).abs() > 1.0
        && (middle.1 / (time * time)).abs() > 1.0, "{rate} {middle:?}");
    }
  }

  /// Full lift down into the air of the Earth and of Mars: 31, 10 and 21 g
  /// without limits. The rule holds them, and the flight uses nine tenths of
  /// what they allow. With an eighth of the steps, which follow the rule more
  /// closely, the end moves by up to 3.7 km.
  #[test]
  fn a_protected_prediction_stays_within_its_limits()
  {
    let vehicle = vehicle(1.52e-3, 3.8e-3);
    for ((world, [altitude, speed, degrees], bounds), limits) in
      entries().into_iter().zip([
        [2.0e4, 4.0, 8.0e5], [2.0e4, 3.0, 8.0e5], [2.0e4, 6.0, 8.0e5]])
    {
      let protection = EntryProtection {
        limits: EntryLimits::new(
          limits[0], limits[1], limits[2], 4.5, HEATING).unwrap(),
        floor_altitude: 5000.0,
        limit_time: 20.0,
        greatest_lift_fraction: 1.0,
      };
      let (position, velocity) =
        start(&world.planet, altitude, speed, degrees);
      let fly = |protection: &EntryProtection<f64>, refinement: usize|
        predict_entry_refined(
          &world.planet, &world.atmosphere, &vehicle, &bounds, protection,
          &position, &velocity, -1.0, refinement);
      let free = fly(&without_limits(), 1);
      let held = fly(&protection, 1);
      assert!(free.peak_load_factor > 9.0, "{free:?}");
      let used = [
        held.peak_dynamic_pressure / limits[0],
        held.peak_load_factor / limits[1], held.peak_heat_flux / limits[2]]
        .into_iter().fold(0.0, f64::max);
      assert!(used > 0.85 && used < 1.0, "{used} {held:?}");
      assert_eq!(held.end, EntryEnd::SpeedReached);
      let end = geodetic_position(&world.planet, &held.position);
      assert!(end.altitude > protection.floor_altitude);
      let fine = fly(&protection, 8);
      let apart = norm(&subtract(&held.position, &fine.position));
      assert!(apart < 5000.0, "{speed} {apart}");
    }
  }

  #[test]
  fn the_steps_are_fine_enough()
  {
    // Against steps an eighth as long: 100 m of range and one percent of the
    // peaks and the heat.
    let vehicle = vehicle(1.52e-3, 3.8e-3);
    for (world, [altitude, speed, degrees], bounds) in
      entries().into_iter().take(2)
    {
      let (position, velocity) =
        start(&world.planet, altitude, speed, degrees);
      for fraction in [0.2, 0.5, 0.8]
      {
        let predict = |refinement: usize| predict_entry_refined(
          &world.planet, &world.atmosphere, &vehicle, &bounds,
          &without_limits(), &position, &velocity, fraction, refinement);
        let (coarse, fine) = (predict(1), predict(8));
        assert_eq!(coarse.end, EntryEnd::SpeedReached);
        let apart = norm(&subtract(&coarse.position, &fine.position));
        assert!(apart < 100.0, "{speed} {fraction} {apart}");
        for (a, b) in [
          (coarse.duration, fine.duration), (coarse.heat_load, fine.heat_load),
          (coarse.peak_heat_flux, fine.peak_heat_flux),
          (coarse.peak_dynamic_pressure, fine.peak_dynamic_pressure),
          (coarse.peak_load_factor, fine.peak_load_factor)]
        {
          assert!((a / b - 1.0).abs() < 0.01, "{speed} {fraction} {a} {b}");
        }
      }
    }
  }

  #[test]
  fn a_flight_ends_at_the_first_bound_it_meets()
  {
    let world = World::earth();
    let vehicle = vehicle(1.52e-3, 3.8e-3);
    let predict = |state: [f64; 3], floor: f64, fraction: f64| {
      let (position, velocity) =
        start(&world.planet, state[0], state[1], state[2]);
      predict_entry(
        &world.planet, &world.atmosphere, &vehicle,
        &EntryBounds::new(700.0, floor, 1.3e5).unwrap(), &without_limits(),
        &position, &velocity, fraction)
    };
    let altitude = |found: &EntryPrediction<f64>|
      geodetic_position(&world.planet, &found.position).altitude;
    let speed = |found: &EntryPrediction<f64>| norm(&subtract(
      &found.velocity,
      &surface_frame_velocity(&world.planet, &found.position)));

    // At its end speed already.
    let found = predict([3.0e4, 600.0, -5.0], 0.0, 0.5);
    assert_eq!(found.end, EntryEnd::SpeedReached);
    assert_eq!((found.duration, found.heat_load), (0.0, 0.0));
    // The end speed, to the accuracy of the interpolation.
    let found = predict([1.2e5, 7500.0, -1.4], 0.0, 0.5);
    assert_eq!(found.end, EntryEnd::SpeedReached);
    assert!((speed(&found) - 700.0).abs() < 0.5);
    // The floor on the way.
    let found = predict([1.2e5, 7500.0, -1.4], 5.0e4, 0.5);
    assert_eq!(found.end, EntryEnd::FellShort);
    assert!((altitude(&found) - 5.0e4).abs() < 10.0 && speed(&found) > 700.0);
    // Faster than circular speed, and lift up.
    let found = predict([1.2e5, 1.0e4, -4.0], 0.0, 1.0);
    assert_eq!(found.end, EntryEnd::SkippedOut);
    assert!(altitude(&found) > 1.3e5);
    // An orbit that never comes down.
    let found = predict([1.25e5, 7500.0, 0.0], 0.0, 1.0);
    assert!(found.duration > 0.0);
    // Climbing through the ceiling at once.
    let found = predict([1.29e5, 8000.0, 5.0], 0.0, 0.0);
    assert_eq!(found.end, EntryEnd::SkippedOut);
  }

  #[test]
  fn a_flight_that_comes_down_from_above_the_ceiling_is_an_entry()
  {
    let world = World::earth();
    let vehicle = vehicle(1.52e-3, 3.8e-3);
    let bounds = EntryBounds::new(700.0, 0.0, 1.2e5).unwrap();
    for (degrees, expected) in
      [(-3.0, EntryEnd::SpeedReached), (3.0, EntryEnd::SkippedOut)]
    {
      let (position, velocity) =
        start(&world.planet, 1.5e5, 7000.0, degrees);
      let found = predict_entry(
        &world.planet, &world.atmosphere, &vehicle, &bounds,
        &without_limits(), &position, &velocity, 0.0);
      assert_eq!(found.end, expected);
    }
  }

  #[test]
  fn a_flight_that_stays_below_the_floor_ends_where_it_begins()
  {
    // Upward, level and downward, from more below the floor than 120 m/s can
    // climb.
    let world = World::earth();
    let vehicle = vehicle(0.0, 1.0e-9);
    let bounds = EntryBounds::new(1.0, 33.0e3, 90.0e3).unwrap();
    for degrees in [89.0, 0.0, -45.0]
    {
      let (position, velocity) =
        start(&world.planet, 30.0e3, 120.0, degrees);
      let found = predict_entry(
        &world.planet, &world.atmosphere, &vehicle, &bounds,
        &without_limits(), &position, &velocity, 0.0);
      assert_eq!(found.end, EntryEnd::FellShort);
      assert_eq!((found.duration, found.position), (0.0, position));
    }
  }

  #[test]
  fn a_body_at_rest_in_the_air_only_falls()
  {
    let world = World::earth();
    let position = [6.4e6, 0.0, 0.0];
    let velocity = surface_frame_velocity(&world.planet, &position);
    let motion = entry_motion(
      &world.planet, &world.atmosphere, &vehicle(1.0e-3, 2.0e-3), &position,
      &velocity, 1.0, 0.0);
    assert_eq!((motion.air_speed, motion.lift, motion.drag), (0.0, 0.0, 0.0));
    assert_eq!(motion.acceleration,
      gravitational_acceleration(&world.planet, &position));
  }

  #[test]
  fn a_positive_bank_angle_turns_to_the_right()
  {
    let world = World::earth();
    let position = [6.44e6, 0.0, 0.0];
    let carried = surface_frame_velocity(&world.planet, &position);
    // Northward at the equator: east, plus Y, is to the right.
    let velocity = add_scaled(&carried, 5000.0, &[0.0, 0.0, 1.0]);
    let side = |sine: f64| entry_motion(
      &world.planet, &world.atmosphere, &vehicle(1.0e-3, 2.0e-3), &position,
      &velocity, 0.0, sine);
    let motion = side(1.0);
    assert!((motion.acceleration[1] - motion.lift).abs() < 1e-9);
    assert!((side(-1.0).acceleration[1] + motion.lift).abs() < 1e-9);
  }

  #[test]
  fn wrong_parameters_are_refused()
  {
    let table =
      LiftAndDrag::<f64, 2>::new(&[1.0, 2.0], &[0.1; 2], &[0.1; 2]).unwrap();
    assert!(EntryVehicle::new(table, 1.0, 1.0e-4).is_ok());
    for (radius, heating) in
      [(0.0, 1.0), (f64::NAN, 1.0), (1.0, 0.0), (1.0, f64::INFINITY)]
    {
      assert!(EntryVehicle::new(table, radius, heating).is_err());
    }
    assert!(EntryBounds::new(500.0, -100.0, 1.0e5).is_ok());
    for (speed, floor, ceiling) in [
      (0.0, 0.0, 1.0), (f64::NAN, 0.0, 1.0), (5.0, 1.0, 1.0), (5.0, 2.0, 1.0),
      (5.0, f64::NAN, 1.0), (5.0, 0.0, f64::INFINITY)]
    {
      assert!(EntryBounds::new(speed, floor, ceiling).is_err());
    }
  }
}
