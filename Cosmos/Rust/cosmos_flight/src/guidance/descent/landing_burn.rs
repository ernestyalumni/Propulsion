//! The landing burn predicted, and the last moment to begin it.
//!
//! Section 7 of `documents/derivations/EntryAndLandingGuidance.md`: a turn to
//! the direction against the motion, then thrust against the motion with the
//! speed as the independent variable, with one change to a smaller set of
//! engines.

use super::belly_flop::nose_of;
use super::crossflow_drag::CrossflowDrag;
use super::landing_site::{height_above_site, site_motion, LandingSite};
use super::{not_negative, positive, within, DescentError};
use crate::guidance::attitude_reference::closest_perpendicular;
use crate::guidance::engine_capability::EngineCapability;
use crate::guidance::navigation_state::NavigationState;
use cosmos_atmosphere::planet::{
  gravitational_acceleration, surface_frame_velocity, Planet};
use cosmos_atmosphere::planetary_atmosphere::PlanetaryAtmosphere;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, add_scaled, cross, dot, norm, scale, subtract, Vector3};
use cosmos_numerical::ode::runge_kutta::state_vector::
  runge_kutta_4_step_state;

/// Integration steps of the turn.
pub const TURN_STEPS: usize = 16;
/// Integration steps for each set of engines.
pub const BURN_STEPS: usize = 16;

/// What the vehicle does between the decision to land and the ground.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandingBurn<T: RealField>
{
  /// The engines from ignition down to the switch speed.
  pub first_engines: EngineCapability<T>,
  /// The engines from there to the ground.
  pub second_engines: EngineCapability<T>,
  /// m/s. At or below the touchdown speed there is no switch, and the first
  /// engines do it all.
  pub switch_speed: T,
  /// The throttle that the prediction assumes for the first engines. Below the
  /// greatest one by the reserve that the guidance is to have.
  pub first_throttle: T,
  /// The same for the second engines.
  pub second_throttle: T,
  /// s, from the decision until the thrust opposes the motion.
  pub turn_time: T,
  /// Of the first engines while the body turns; zero for engines that are lit
  /// after the turn.
  pub turn_throttle: T,
  /// The body before and during the turn.
  pub falling_drag: CrossflowDrag<T>,
  /// m^2, the drag area `C S` against the motion while the engines burn. Zero
  /// leaves the drag out, which lights the engines earlier.
  pub burning_drag_area: T,
  /// m/s downward, at touchdown.
  pub touchdown_speed: T,
}

impl<T: RealField> LandingBurn<T>
{
  /// In the units of the fields. The reference throttles lie in the ranges of
  /// their engines, the turn throttle is zero or lies in that of the first.
  #[allow(clippy::too_many_arguments)]
  pub fn new(
    first_engines: EngineCapability<T>,
    second_engines: EngineCapability<T>,
    switch_speed: T,
    first_throttle: T,
    second_throttle: T,
    turn_time: T,
    turn_throttle: T,
    falling_drag: CrossflowDrag<T>,
    burning_drag_area: T,
    touchdown_speed: T) -> Result<Self, DescentError<T>>
  {
    let (first, second) = (&first_engines, &second_engines);
    within(
      first_throttle, first.minimum_throttle, first.maximum_throttle,
      "first_throttle")?;
    within(
      second_throttle, second.minimum_throttle, second.maximum_throttle,
      "second_throttle")?;
    if turn_throttle != T::zero()
    {
      within(
        turn_throttle, first.minimum_throttle, first.maximum_throttle,
        "turn_throttle")?;
    }
    Ok(Self {
      first_engines,
      second_engines,
      switch_speed: not_negative(switch_speed, "switch_speed")?,
      first_throttle,
      second_throttle,
      turn_time: not_negative(turn_time, "turn_time")?,
      turn_throttle,
      falling_drag,
      burning_drag_area:
        not_negative(burning_drag_area, "burning_drag_area")?,
      touchdown_speed: positive(touchdown_speed, "touchdown_speed")?,
    })
  }

  /// Whether the burn changes to the second engines on the way.
  pub fn has_switch(&self) -> bool
  {
    self.switch_speed > self.touchdown_speed
  }
}

/// A predicted landing burn, turn included.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BurnPrediction<T: RealField>
{
  /// False when the engines cannot slow the vehicle down at some speed on the
  /// way, or the tanks would burn more than the vehicle weighs; the other
  /// fields then mean nothing.
  pub stops: bool,
  /// m above the site, where the speed has fallen to the touchdown speed.
  pub stop_height: T,
  /// m, from where the vehicle is now to where that happens, in axes that turn
  /// with the planet and coincide with the inertial axes now.
  pub displacement: Vector3<T>,
  /// s, from now until then, turn included.
  pub duration: T,
  /// kg, burned until then. Whether the tanks hold as much is for the caller to
  /// check.
  pub propellant: T,
}

/// Position from the site (3), velocity relative to the planet (3), mass, time.
type BurnState<T> = [T; 8];

fn position_of<T: RealField>(state: &BurnState<T>) -> Vector3<T>
{
  [state[0], state[1], state[2]]
}

fn velocity_of<T: RealField>(state: &BurnState<T>) -> Vector3<T>
{
  [state[3], state[4], state[5]]
}

/// The surroundings of the burn, in axes fixed in the planet that coincide
/// with the inertial axes now.
struct Surroundings<'a, T: RealField>
{
  planet: &'a Planet<T>,
  atmosphere: &'a PlanetaryAtmosphere<T>,
  site_position: Vector3<T>,
  site_radius: T,
  up: Vector3<T>,
  /// m, altitude in the atmosphere less the height above the site.
  altitude_of_site: T,
}

impl<T: RealField> Surroundings<'_, T>
{
  fn height(&self, position: &Vector3<T>) -> T
  {
    height_above_site(position, &self.up, self.site_radius)
  }

  /// Density in kg/m^3 and pressure in Pa.
  fn air(&self, position: &Vector3<T>) -> (T, T)
  {
    let air = self.atmosphere.state_at_altitude(
      self.altitude_of_site + self.height(position));
    (air.density, air.pressure)
  }

  /// m/s^2, gravitation and centrifugal acceleration.
  fn gravity(&self, position: &Vector3<T>) -> Vector3<T>
  {
    let from_centre = add(&self.site_position, position);
    let carried = surface_frame_velocity(self.planet, &from_centre);
    subtract(
      &gravitational_acceleration(self.planet, &from_centre),
      &surface_frame_velocity(self.planet, &carried))
  }

  /// m/s^2, minus twice the rotation rate times the velocity.
  fn coriolis(&self, velocity: &Vector3<T>) -> Vector3<T>
  {
    scale(
      &surface_frame_velocity(self.planet, velocity), -T::from_f64(2.0))
  }
}

/// The burn that would begin now: section 7. The nose is where the navigation
/// state has it; the air is taken at rest relative to the planet.
pub fn predict_landing_burn<T: RealField>(
  burn: &LandingBurn<T>,
  planet: &Planet<T>,
  atmosphere: &PlanetaryAtmosphere<T>,
  site: &LandingSite<T>,
  navigation: &NavigationState<T>) -> BurnPrediction<T>
{
  predict_landing_burn_refined(burn, planet, atmosphere, site, navigation, 1)
}

/// The prediction with every step divided by `refinement`.
pub(super) fn predict_landing_burn_refined<T: RealField>(
  burn: &LandingBurn<T>,
  planet: &Planet<T>,
  atmosphere: &PlanetaryAtmosphere<T>,
  site: &LandingSite<T>,
  navigation: &NavigationState<T>,
  refinement: usize) -> BurnPrediction<T>
{
  let (zero, one) = (T::zero(), T::one());
  let motion = site_motion(planet, site, navigation.time);
  let start = subtract(&navigation.position, &motion.position);
  let site_radius = norm(&motion.position);
  let surroundings = Surroundings {
    planet,
    atmosphere,
    site_position: motion.position,
    site_radius,
    up: motion.up,
    altitude_of_site: navigation.altitude
      - height_above_site(&start, &motion.up, site_radius),
  };
  let velocity = subtract(
    &navigation.velocity,
    &surface_frame_velocity(planet, &navigation.position));
  let mut state = [
    start[0], start[1], start[2],
    velocity[0], velocity[1], velocity[2], navigation.mass, zero];

  let speed_now = norm(&velocity);
  if burn.turn_time > zero && speed_now > zero
  {
    let nose = nose_of(&navigation.quaternion);
    let last = scale(&velocity, -one / speed_now);
    let toward_last = closest_perpendicular(&nose, &last);
    let angle = norm(&cross(&nose, &last)).arctangent_2(dot(&nose, &last));
    let turning = |time: T, state: &BurnState<T>| -> BurnState<T> {
      let (position, velocity) = (position_of(state), velocity_of(state));
      let (density, pressure) = surroundings.air(&position);
      // Equation (7.1).
      let part = time / burn.turn_time;
      let turned = angle * part * part
        * (T::from_f64(3.0) - T::from_f64(2.0) * part);
      let axis = add_scaled(
        &scale(&nose, turned.cosine()), turned.sine(), &toward_last);
      let mut force = burn.falling_drag.force(density, &axis, &velocity);
      if burn.turn_throttle > zero
      {
        force = add_scaled(
          &force,
          burn.first_engines.thrust(burn.turn_throttle, pressure),
          &axis);
      }
      let acceleration = add_scaled(
        &add(&surroundings.gravity(&position),
          &surroundings.coriolis(&velocity)),
        one / state[6],
        &force);
      [
        velocity[0], velocity[1], velocity[2],
        acceleration[0], acceleration[1], acceleration[2],
        -burn.turn_throttle * burn.first_engines.mass_flow,
        one,
      ]
    };
    let steps = TURN_STEPS * refinement;
    let step = burn.turn_time / T::from_f64(steps as f64);
    for i in 0..steps
    {
      state = runge_kutta_4_step_state(
        &turning, T::from_f64(i as f64) * step, &state, step);
    }
  }

  let switch_speed = burn.switch_speed.maximum(burn.touchdown_speed);
  for (engines, throttle, end_speed) in [
    (&burn.first_engines, burn.first_throttle, switch_speed),
    (&burn.second_engines, burn.second_throttle, burn.touchdown_speed)]
  {
    let speed = norm(&velocity_of(&state));
    if speed > end_speed
    {
      let braking = |_lost: T, state: &BurnState<T>| -> BurnState<T> {
        let (position, velocity) = (position_of(state), velocity_of(state));
        let (density, pressure) = surroundings.air(&position);
        let speed = norm(&velocity);
        let drag = density * speed * speed / T::from_f64(2.0)
          * burn.burning_drag_area;
        let retarding =
          (engines.thrust(throttle, pressure) + drag) / state[6];
        let gravity = surroundings.gravity(&position);
        let acceleration = add_scaled(
          &add(&gravity, &surroundings.coriolis(&velocity)),
          -retarding / speed,
          &velocity);
        // Equation (7.2). Zero over zero marks a burn that does not brake; it
        // goes through every later operation to the end.
        let deceleration = retarding - dot(&velocity, &gravity) / speed;
        let time_per_speed = if deceleration > zero { one / deceleration }
          else { zero / zero };
        [
          velocity[0], velocity[1], velocity[2],
          acceleration[0], acceleration[1], acceleration[2],
          -throttle * engines.mass_flow,
          one,
        ].map(|rate| rate * time_per_speed)
      };
      let steps = BURN_STEPS * refinement;
      let step = (speed - end_speed) / T::from_f64(steps as f64);
      for _ in 0..steps
      {
        state = runge_kutta_4_step_state(&braking, zero, &state, step);
      }
    }
  }

  let end = position_of(&state);
  let stop_height = surroundings.height(&end);
  BurnPrediction {
    // A burn that does not brake has no time, a turn that the steps are too
    // long for has no height.
    stops: state[7].is_finite() && stop_height.is_finite()
      && state[6] > zero,
    stop_height,
    displacement: subtract(&end, &start),
    duration: state[7],
    propellant: navigation.mass - state[6],
  }
}

/// Whether to begin the landing burn now: equation (7.4). `altitude_margin` in
/// m is the height above the site at which the predicted burn is to end; it
/// covers the control period and an uncertain turn. A vehicle that does not
/// descend waits.
pub fn landing_ignition<T: RealField>(
  prediction: &BurnPrediction<T>,
  descent_speed: T,
  altitude_margin: T) -> bool
{
  descent_speed > T::zero()
    && !(prediction.stops && prediction.stop_height > altitude_margin)
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::guidance::attitude_reference::attitude_from_nose;
  use crate::guidance::descent::test_flight::{
    isothermal, Body, World};
  use cosmos_atmosphere::planet::{east_north_up, GeodeticPosition};
  use cosmos_numerical::linear_algebra::fixed_size::{
    matrix_vector_product, transpose_vector_product};

  /// The gravity on the ground of [`flat_world`], m/s^2.
  const GRAVITY: f64 = 9.81;
  const RADIUS: f64 = 1.0e10;
  const MASS: f64 = 2.0e5;

  fn close(a: f64, b: f64, tolerance: f64) -> bool
  {
    (a - b).abs() <= tolerance * b.abs().max(1.0)
  }

  /// A planet so large that a landing sees uniform gravity, at rest, under a
  /// gas so light that its pressure (Pa) and density do not change with height.
  fn flat_world(pressure: f64, molar_mass: f64) -> World
  {
    let radius = RADIUS;
    World {
      planet: Planet::new(
        GRAVITY * radius * radius, radius, 0.0, 0.0, 0.0, GRAVITY).unwrap(),
      atmosphere: isothermal(
        300.0, molar_mass, 1.4, GRAVITY, radius, pressure),
      wind: [0.0; 2],
    }
  }

  /// `height` m above the site at latitude and longitude zero, where up is X,
  /// east Y and north Z; velocity and nose in these axes.
  fn above_site(
    height: f64, velocity: Vector3<f64>, nose: Vector3<f64>) -> Body
  {
    Body {
      time: 0.0,
      position: [RADIUS + height, 0.0, 0.0],
      velocity,
      mass: MASS,
      quaternion: attitude_from_nose(&nose, &[0.3, 0.5, 0.8]),
    }
  }

  fn burn(
    first: EngineCapability<f64>, second: EngineCapability<f64>,
    switch_speed: f64) -> LandingBurn<f64>
  {
    LandingBurn::new(
      first, second, switch_speed, 0.8, 0.7, 0.0, 0.0,
      CrossflowDrag::new(0.0, 0.0).unwrap(), 0.0, 2.0).unwrap()
  }

  /// s and m, for a vertical burn at constant thrust in vacuum from the speed
  /// `first` to the speed `last`: Wie's (4.9), (4.10) with the signs of a
  /// descent, the time by bisection.
  fn vertical_burn(
    mass: f64, thrust: f64, exhaust_velocity: f64, first: f64,
    last: f64) -> (f64, f64)
  {
    let flow = thrust / exhaust_velocity;
    let speed = |time: f64| first + GRAVITY * time
      - exhaust_velocity * (mass / (mass - flow * time)).ln();
    let (mut short, mut long) = (0.0, 0.5 * mass / flow);
    for _ in 0..200
    {
      let middle = 0.5 * (short + long);
      if speed(middle) > last { short = middle } else { long = middle }
    }
    let burned = flow * short;
    let height = first * short + 0.5 * GRAVITY * short * short
      - exhaust_velocity / flow
        * (burned - (mass - burned) * (mass / (mass - burned)).ln());
    (short, height)
  }

  #[test]
  fn a_vertical_burn_in_vacuum_agrees_with_the_rocket_equation()
  {
    let world = flat_world(1.0e-9, 0.029);
    let site = world.site(0.0, 0.0);
    let engines = |thrust: f64|
      EngineCapability::new(thrust, 0.0, thrust / 3300.0, 0.4, 1.0).unwrap();
    let burn = burn(engines(1.0e7), engines(4.0e6), 60.0);
    let body = above_site(5000.0, [-280.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    let found = predict_landing_burn(
      &burn, &world.planet, &world.atmosphere, &site,
      &body.navigation(&world));

    let (time_1, height_1) =
      vertical_burn(MASS, 0.8 * 1.0e7, 3300.0, 280.0, 60.0);
    let left = MASS - 0.8 * 1.0e7 / 3300.0 * time_1;
    let (time_2, height_2) =
      vertical_burn(left, 0.7 * 4.0e6, 3300.0, 60.0, 2.0);
    let burned = MASS - left + 0.7 * 4.0e6 / 3300.0 * time_2;
    assert!(found.stops);
    assert!(close(found.duration, time_1 + time_2, 5e-6));
    assert!(close(found.stop_height, 5000.0 - height_1 - height_2, 1e-6));
    assert!(close(found.propellant, burned, 1e-6));
    assert!(close(found.displacement[0], -height_1 - height_2, 1e-6));
    assert!(found.displacement[1].abs() < 1e-6);
  }

  #[test]
  fn ambient_pressure_and_drag_enter_as_the_closed_forms_say()
  {
    // Constant pressure and density, almost no flow of mass:
    // d(w^2)/dh = 2 (F/m - g) + rho A w^2 / m.
    let world = flat_world(9.0e4, 1.0e-6);
    let site = world.site(0.0, 0.0);
    let engines = EngineCapability::new(6.0e6, 8.0, 1.0e-3, 0.4, 1.0).unwrap();
    let mut burn = burn(engines, engines, 0.0);
    burn.burning_drag_area = 4.0e5;
    let body = above_site(2000.0, [-250.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    let navigation = body.navigation(&world);
    let found = predict_landing_burn(
      &burn, &world.planet, &world.atmosphere, &site, &navigation);

    let net = (0.8 * 6.0e6 - 9.0e4 * 8.0) / MASS - GRAVITY;
    let density = 2.0 * navigation.dynamic_pressure / 250.0_f64.powi(2);
    let kappa = density * 4.0e5 / (2.0 * MASS);
    let square = |speed: f64| net + kappa * speed * speed;
    let height = (square(250.0) / square(2.0)).ln() / (2.0 * kappa);
    assert!(kappa * 250.0_f64.powi(2) > 0.1 * net);
    assert!(close(found.stop_height, 2000.0 - height, 2e-5));
  }

  #[test]
  fn the_turn_costs_the_time_and_the_height_of_a_fall()
  {
    let world = flat_world(1.0e-9, 0.029);
    let site = world.site(0.0, 0.0);
    let engines =
      EngineCapability::new(1.0e7, 0.0, 1.0e-3, 0.4, 1.0).unwrap();
    let mut burn = burn(engines, engines, 0.0);
    let (thrust, turn_time) = (1.0e7 / MASS, 4.0);
    let stop = |speed: f64| (speed * speed - 4.0)
      / (2.0 * (0.8 * thrust - GRAVITY));
    // Falling on its belly, the nose toward the north.
    let body = above_site(1500.0, [-80.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    let navigation = body.navigation(&world);
    let predict = |burn: &LandingBurn<f64>| predict_landing_burn(
      burn, &world.planet, &world.atmosphere, &site, &navigation);

    burn.turn_time = turn_time;
    let found = predict(&burn);
    let speed = 80.0 + GRAVITY * turn_time;
    let fall = 80.0 * turn_time + 0.5 * GRAVITY * turn_time.powi(2);
    assert!(close(found.stop_height, 1500.0 - fall - stop(speed), 1e-5));

    // Engines lit: the thrust turns with the nose through (7.1).
    burn.turn_throttle = 0.4;
    burn.touchdown_speed = 1.0e-3;
    let found = predict(&burn);
    let quarter = core::f64::consts::FRAC_PI_2;
    let (mut upward, mut northward) = (0.0, 0.0);
    let (mut lifted, mut carried) = (0.0, 0.0);
    let parts = 20000;
    for i in 0..parts
    {
      let part = (i as f64 + 0.5) / parts as f64;
      let angle = quarter * part * part * (3.0 - 2.0 * part);
      let step = 0.4 * thrust * turn_time / parts as f64;
      upward += step * angle.sin();
      northward += step * angle.cos();
      let left = turn_time * (1.0 - part);
      lifted += step * angle.sin() * left;
      carried += step * angle.cos() * left;
    }
    // After the turn the thrust opposes the motion; the path is integrated.
    let (mut x, mut z) = (1500.0 - fall + lifted, carried);
    let (mut u, mut w) = (upward - speed, northward);
    let step = 1.0e-5;
    while u.hypot(w) > 1.0e-2
    {
      let size = u.hypot(w);
      u -= step * (0.8 * thrust * u / size + GRAVITY);
      w -= step * 0.8 * thrust * w / size;
      x += step * u;
      z += step * w;
    }
    assert!((found.stop_height - x).abs() < 0.05);
    assert!((found.displacement[2] - z).abs() < 0.05);
  }

  /// The case that SciPy integrated: see the test below.
  fn mars_case() -> (World, LandingSite<f64>, LandingBurn<f64>, Body)
  {
    let world = World {
      planet: Planet::new(
        4.2828e13, 3.396e6, 0.005, 1.96e-3, 7.088e-5, 3.73).unwrap(),
      atmosphere: isothermal(214.0, 0.04349, 1.29, 3.73, 3.3895e6, 636.0),
      wind: [0.0; 2],
    };
    let place = GeodeticPosition {
      latitude: 0.3, longitude: 0.7, altitude: 0.0 };
    let site = LandingSite::new(&world.planet, &place);
    let frame = east_north_up(&place);
    let turned = |vector: &Vector3<f64>|
      transpose_vector_product(&frame, vector);
    let position =
      add(&site.position, &turned(&[-6000.0, 1500.0, 5200.0]));
    let nose = add(&turned(&[1.0, 0.0, 0.0]), &[0.2, -0.3, 0.1]);
    let nose = scale(&nose, 1.0 / norm(&nose));
    let body = Body {
      time: 0.0,
      position,
      velocity: add(
        &surface_frame_velocity(&world.planet, &position),
        &turned(&[430.0, -90.0, -260.0])),
      mass: 1.6e5,
      quaternion: attitude_from_nose(&nose, &[0.0, 0.0, 1.0]),
    };
    let burn = LandingBurn::new(
      EngineCapability::new(7.5e6, 13.5, 2040.0, 0.4, 1.0).unwrap(),
      EngineCapability::new(2.5e6, 4.5, 680.0, 0.4, 1.0).unwrap(),
      45.0, 0.7, 0.8, 3.5, 0.45, CrossflowDrag::new(500.0, 90.0).unwrap(),
      60.0, 2.0).unwrap();
    (world, site, burn, body)
  }

  #[test]
  fn the_prediction_agrees_with_an_independent_integration()
  {
    // SciPy 1.18.1, solve_ivp with DOP853 and a relative tolerance of 1e-12,
    // in the inertial frame with its own gravity, geodetic altitude and turn
    // and with stops at the speeds, for the numbers of `mars_case`:
    // displacement toward east, north and up in m, time in s, propellant in kg.
    let moved = [4741.0566, -718.2749, -2761.3027];
    let (duration, propellant) = (20.438944, 24179.1216);

    let (world, site, burn, body) = mars_case();
    let navigation = body.navigation(&world);
    let frame = east_north_up(&GeodeticPosition {
      latitude: 0.3, longitude: 0.7, altitude: 0.0 });
    for (refinement, tolerance) in [(1, 0.05), (8, 0.01)]
    {
      let found = predict_landing_burn_refined(
        &burn, &world.planet, &world.atmosphere, &site, &navigation,
        refinement);
      let displacement = matrix_vector_product(&frame, &found.displacement);
      for axis in 0..3
      {
        assert!((displacement[axis] - moved[axis]).abs() < tolerance,
          "{displacement:?}");
      }
      assert!((found.duration - duration).abs() < 1e-3 * tolerance);
      assert!((found.propellant - propellant).abs() < tolerance);
      // 5200 m above the horizontal plane of the site, and 6185 m aside.
      let curved = 6000.0_f64.hypot(1500.0).powi(2) / (2.0 * 3.396e6);
      let last = (6000.0_f64 - 4741.0).hypot(1500.0 - 718.0).powi(2)
        / (2.0 * 3.396e6);
      assert!(curved > 5.0 && last < 1.0);
      assert!((found.stop_height - (5200.0 + moved[2] + last)).abs() < 0.05);
    }
  }

  #[test]
  fn the_error_falls_with_the_fourth_power_of_the_step()
  {
    let (world, site, burn, body) = mars_case();
    let navigation = body.navigation(&world);
    let height = |refinement: usize| predict_landing_burn_refined(
      &burn, &world.planet, &world.atmosphere, &site, &navigation, refinement)
      .stop_height;
    let exact = height(32);
    let errors = [1, 2, 4].map(|refinement| (height(refinement) - exact).abs());
    assert!(errors[0] < 0.02, "{errors:?}");
    assert!(errors[0] / errors[1] > 10.0 && errors[1] / errors[2] > 10.0,
      "{errors:?}");
  }

  #[test]
  fn a_burn_that_cannot_stop_says_so()
  {
    let world = flat_world(1.0e-9, 0.029);
    let site = world.site(0.0, 0.0);
    let body = above_site(3000.0, [-150.0, 20.0, 0.0], [1.0, 0.0, 0.0]);
    let predict = |thrust: f64, flow: f64, body: &Body| {
      let engines =
        EngineCapability::new(thrust, 0.0, flow, 0.4, 1.0).unwrap();
      predict_landing_burn(
        &burn(engines, engines, 40.0), &world.planet, &world.atmosphere, &site,
        &body.navigation(&world))
    };
    // Less thrust than weight, and enough.
    assert!(!predict(1.0e6, 300.0, &body).stops);
    assert!(predict(5.0e6, 1500.0, &body).stops);
    // Slower than at touchdown already: it stops where it is.
    let slow = above_site(70.0, [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
    let found = predict(5.0e6, 1500.0, &slow);
    assert!(found.stops && (found.stop_height - 70.0).abs() < 1e-6);
    assert_eq!((found.duration, found.propellant), (0.0, 0.0));
    // At rest there is no direction to turn to.
    let mut still = burn(
      EngineCapability::new(5.0e6, 0.0, 1500.0, 0.4, 1.0).unwrap(),
      EngineCapability::new(5.0e6, 0.0, 1500.0, 0.4, 1.0).unwrap(), 40.0);
    still.turn_time = 3.0;
    let body = above_site(70.0, [0.0; 3], [0.0, 1.0, 0.0]);
    let found = predict_landing_burn(
      &still, &world.planet, &world.atmosphere, &site,
      &body.navigation(&world));
    assert!(found.stops && (found.stop_height - 70.0).abs() < 1e-6);
  }

  /// 1000 kg behind 550 m^2 at 7.5 km/s near the ground of Mars: in one step of
  /// the turn the drag would stop them sixteen times over.
  #[test]
  fn a_prediction_that_blows_up_does_not_stop()
  {
    let world = World::mars();
    let site = world.site(0.5, -2.0);
    let engine =
      EngineCapability::new(7.0e6, 3.9, 2100.0, 0.4, 1.0).unwrap();
    let burn = LandingBurn::new(
      engine, engine, 0.0, 0.6, 0.6, 4.0, 0.0,
      CrossflowDrag::new(550.0, 60.0).unwrap(), 0.0, 2.0).unwrap();
    let up = site.up;
    let mut without_height = 0;
    for lean in 0..60
    {
      let nose = add_scaled(&[up[1], -up[0], 0.0], 0.05 * lean as f64, &up);
      let body = Body {
        time: 0.0,
        position: add_scaled(&site.position, 20.0, &up),
        velocity: scale(&up, 7500.0),
        mass: 1000.0,
        quaternion: attitude_from_nose(&nose, &up),
      };
      let found = predict_landing_burn(
        &burn, &world.planet, &world.atmosphere, &site,
        &body.navigation(&world));
      if !found.stop_height.is_finite()
      {
        without_height += 1;
        assert!(!found.stops, "{lean} {found:?}");
        assert!(landing_ignition(&found, 1.0, 10.0));
      }
    }
    assert!(without_height > 10, "{without_height}");
  }

  #[test]
  fn a_turn_that_burns_more_than_the_whole_mass_does_not_stop()
  {
    // Engines without thrust that take 250 t in the turn from a vehicle of
    // 200 t. It is slower than the touchdown speed afterward, so no burn
    // follows that could fail.
    let world = flat_world(1.0e-9, 0.029);
    let site = world.site(0.0, 0.0);
    let idle = EngineCapability::new(1.0e-3, 0.0, 5.0e4, 0.4, 1.0).unwrap();
    let mut burn = burn(idle, idle, 0.0);
    burn.turn_time = 5.0;
    burn.turn_throttle = 1.0;
    burn.touchdown_speed = 80.0;
    let body = above_site(5000.0, [-10.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
    let navigation = body.navigation(&world);
    let found = predict_landing_burn(
      &burn, &world.planet, &world.atmosphere, &site, &navigation);
    assert!(found.propellant > MASS && found.stop_height.is_finite());
    assert!(!found.stops);
    burn.turn_time = 3.0;
    let found = predict_landing_burn(
      &burn, &world.planet, &world.atmosphere, &site, &navigation);
    assert!(found.stops && close(found.propellant, 1.5e5, 1e-9));
  }

  #[test]
  fn the_engines_are_lit_at_the_margin_or_when_it_is_too_late()
  {
    let prediction = |stops: bool, stop_height: f64| BurnPrediction {
      stops, stop_height, displacement: [0.0; 3], duration: 1.0,
      propellant: 1.0 };
    let margin = 15.0;
    let ignition = |stops, height, speed|
      landing_ignition(&prediction(stops, height), speed, margin);
    assert!(!ignition(true, 15.1, 80.0));
    assert!(ignition(true, 15.0, 80.0));
    assert!(ignition(true, -200.0, 80.0));
    assert!(ignition(false, 1000.0, 80.0));
    assert!(ignition(false, f64::NAN, 80.0));
    // Rising or hanging still: nothing to stop yet.
    assert!(!ignition(true, 10.0, 0.0) && !ignition(true, 10.0, -5.0));
  }

  #[test]
  fn wrong_parameters_are_refused()
  {
    let engines =
      EngineCapability::new(5.0e6, 1.0, 1500.0, 0.4, 0.9).unwrap();
    let drag = CrossflowDrag::new(1.0, 1.0).unwrap();
    // Switch speed, throttles, turn time, turn throttle, drag, touchdown.
    let good = [40.0, 0.7, 0.8, 3.0, 0.5, 20.0, 2.0];
    let build = |p: [f64; 7]| LandingBurn::new(
      engines, engines, p[0], p[1], p[2], p[3], p[4], drag, p[5], p[6]);
    assert!(build(good).unwrap().has_switch());
    for (index, allowed) in [(0, 0.0), (0, 2.0), (3, 0.0), (4, 0.0), (5, 0.0)]
    {
      let mut parameters = good;
      parameters[index] = allowed;
      let burn = build(parameters).unwrap();
      assert_eq!(burn.has_switch(), index != 0);
    }
    for (index, wrong) in [
      (0, -1.0), (0, f64::NAN), (1, 0.39), (1, 0.91), (1, f64::NAN), (2, 0.39),
      (2, 0.91), (3, -1.0), (3, f64::NAN), (4, 0.39), (4, 0.91), (4, f64::NAN),
      (5, -1.0), (5, f64::INFINITY), (6, 0.0), (6, f64::NAN)]
    {
      let mut parameters = good;
      parameters[index] = wrong;
      assert!(build(parameters).is_err(), "{index} {wrong}");
    }
  }
}
