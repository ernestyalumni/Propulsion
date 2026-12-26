//! The flight of a point mass, written apart from the laws under test.

use cosmos_atmosphere::planet::{
  geodetic_position, gravitational_acceleration, surface_frame_velocity, Planet,
};
use crate::guidance::ascent::{
  atmospheric_ascent, AscentCommand, AscentMemory, AscentProgram,
};
use crate::guidance::engine_capability::EngineCapability;
use crate::guidance::navigation_state::NavigationState;
use cosmos_numerical::linear_algebra::fixed_size::{
  add_scaled, identity_quaternion, norm, scale, subtract, zero_vector, Vector3,
};
use cosmos_numerical::ode::runge_kutta::state_vector::runge_kutta_4_step_state;

/// Position m, velocity m/s, both inertial, and mass kg.
pub type State = [f64; 7];

pub fn position(state: &State) -> Vector3<f64>
{
  [state[0], state[1], state[2]]
}

pub fn velocity(state: &State) -> Vector3<f64>
{
  [state[3], state[4], state[5]]
}

pub fn state(r: &Vector3<f64>, v: &Vector3<f64>, mass: f64) -> State
{
  [r[0], r[1], r[2], v[0], v[1], v[2], mass]
}

/// kg/m^3 and Pa at an altitude in m.
pub type Air = Box<dyn Fn(f64) -> (f64, f64)>;

pub struct PointMass
{
  pub planet: Planet<f64>,
  /// What the engines do. Guidance may believe something else.
  pub engines: EngineCapability<f64>,
  /// m^2, drag coefficient times reference area.
  pub drag_area: f64,
  pub air: Air,
  /// m/s, the same everywhere, inertial components.
  pub wind: Vector3<f64>,
}

impl PointMass
{
  pub fn in_vacuum(
    planet: Planet<f64>,
    engines: EngineCapability<f64>) -> Self
  {
    Self
    {
      planet,
      engines,
      drag_area: 0.0,
      air: Box::new(|_| (0.0, 0.0)),
      wind: zero_vector(),
    }
  }

  /// Exact navigation. The attitude is not used by these laws.
  pub fn navigation(&self, time: f64, state: &State) -> NavigationState<f64>
  {
    let r = position(state);
    let v = velocity(state);
    let relative = subtract(
      &subtract(&v, &surface_frame_velocity(&self.planet, &r)), &self.wind);
    let altitude = geodetic_position(&self.planet, &r).altitude;
    let (density, pressure) = (self.air)(altitude);
    let speed = norm(&relative);
    NavigationState
    {
      time,
      position: r,
      velocity: v,
      air_relative_velocity: relative,
      quaternion: identity_quaternion(),
      angular_velocity: zero_vector(),
      mass: state[6],
      altitude,
      ambient_pressure: pressure,
      dynamic_pressure: 0.5 * density * speed * speed,
      mach: 0.0,
    }
  }

  fn rate(
    &self,
    state: &State,
    direction: &Vector3<f64>,
    throttle: f64) -> State
  {
    let now = self.navigation(0.0, state);
    let speed = norm(&now.air_relative_velocity);
    let mut a = gravitational_acceleration(&self.planet, &now.position);
    if speed > 0.0
    {
      let drag = now.dynamic_pressure * self.drag_area;
      a = add_scaled(
        &a, -drag / (now.mass * speed), &now.air_relative_velocity);
    }
    if throttle > 0.0
    {
      let thrust = self.engines.thrust(throttle, now.ambient_pressure);
      a = add_scaled(&a, thrust / now.mass, direction);
    }
    let flow = throttle * self.engines.mass_flow;
    [state[3], state[4], state[5], a[0], a[1], a[2], -flow]
  }

  /// Flies for a duration in s, the direction of thrust carried on with its
  /// rate from the last command.
  pub fn advance(
    &self,
    state: &State,
    duration: f64,
    steps: usize,
    throttle: f64,
    direction: &Vector3<f64>,
    direction_rate: &Vector3<f64>) -> State
  {
    let h = duration / steps as f64;
    let mut state = *state;
    for n in 0..steps
    {
      let f = |t: f64, y: &State|
      {
        let d = add_scaled(direction, t, direction_rate);
        self.rate(y, &scale(&d, 1.0 / norm(&d)), throttle)
      };
      state = runge_kutta_4_step_state(&f, n as f64 * h, &state, h);
    }
    state
  }
}

/// An ascent in progress.
pub struct Climb<'a>
{
  pub vehicle: &'a PointMass,
  pub program: AscentProgram<f64>,
  pub state: State,
  pub time: f64,
  pub memory: AscentMemory<f64>,
}

impl Climb<'_>
{
  /// Calls the law every `period` s and flies on until `stop` is true. `stop`
  /// sees the state before each command is flown.
  pub fn run(
    &mut self,
    period: f64,
    steps: usize,
    mut stop: impl FnMut(
      &NavigationState<f64>, &AscentCommand<f64>, &AscentMemory<f64>) -> bool)
  {
    // Counted, so that the times are not a sum of roundings.
    let start = self.time;
    for n in 0..
    {
      self.time = start + n as f64 * period;
      let navigation = self.vehicle.navigation(self.time, &self.state);
      let (command, memory) = atmospheric_ascent(
        &self.program,
        &self.vehicle.engines,
        &self.vehicle.planet,
        &navigation,
        &self.memory);
      self.memory = memory;
      if stop(&navigation, &command, &memory)
      {
        return;
      }
      self.state = self.vehicle.advance(
        &self.state, period, steps, command.throttle.throttle,
        &command.direction, &command.direction_rate);
    }
  }
}
