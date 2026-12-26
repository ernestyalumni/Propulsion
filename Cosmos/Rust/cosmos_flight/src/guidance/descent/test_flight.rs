//! Point-mass flights for the tests of the descent laws.
//!
//! The dynamics are written here a second time, from the potential in spherical
//! coordinates and with forces resolved by angles, so that an error in the
//! module does not hide in its test. The vehicles are invented round numbers of
//! the size of a large reusable rocket. They describe no real vehicle.

use super::belly_flop::{
  belly_flop_guidance, straight_fall_miss, BellyFlopGuidance,
  BellyFlopMemory};
use super::landing_burn::{
  landing_ignition, predict_landing_burn, BurnPrediction, LandingBurn};
use super::landing_guidance::{
  landing_guidance, natural_displacement, LandingGuidance, LandingMemory};
use super::landing_site::{
  relative_state, turned_about_spin_axis, LandingSite};
use crate::guidance::attitude_reference::attitude_from_nose;
use crate::guidance::navigation_state::NavigationState;
use cosmos_atmosphere::earth::us_standard_atmosphere_1976;
use cosmos_atmosphere::gas::{
  PerfectGas, SutherlandViscosity, AVOGADRO_CONSTANT, MOLAR_GAS_CONSTANT};
use cosmos_atmosphere::hydrostatic_layers::{
  HydrostaticLayers, TemperaturePoint};
use cosmos_atmosphere::planet::{
  east_north_up, geodetic_position, position_from_geodetic, GeodeticPosition,
  Planet};
use cosmos_atmosphere::planetary_atmosphere::{
  MolarMassPoint, PlanetaryAtmosphere, UpperAtmosphereNode};
use cosmos_numerical::linear_algebra::fixed_size::{
  add, add_scaled, conjugate, cross, dot, hamilton_product, identity_quaternion,
  matrix_vector_product, norm, normalized_quaternion, quaternion_from_axis_angle,
  rotation_matrix, scale, subtract, transpose_vector_product};
use cosmos_numerical::ode::runge_kutta::state_vector::
  runge_kutta_4_step_state;

pub type Vector = [f64; 3];
pub type Attitude = [f64; 4];

/// A navigation state with a position and a velocity and nothing else.
pub fn navigation_at(
  time: f64, position: Vector, velocity: Vector) -> NavigationState<f64>
{
  NavigationState {
    time,
    position,
    velocity,
    air_relative_velocity: velocity,
    quaternion: identity_quaternion(),
    angular_velocity: [0.0; 3],
    mass: 1.0,
    altitude: 0.0,
    ambient_pressure: 0.0,
    dynamic_pressure: 0.0,
    mach: 0.0,
  }
}

/// An isothermal atmosphere with the surface pressure (636 Pa), the mean
/// temperature (214 K) and the molar mass of the NASA Mars fact sheet,
/// https://nssdc.gsfc.nasa.gov/planetary/factsheet/marsfact.html, accessed
/// 2026-12-25. Good for the size of the forces, not a model of Mars. The
/// viscosity and the collision diameter are arbitrary; nothing here uses them.
pub fn isothermal_mars() -> PlanetaryAtmosphere<f64>
{
  isothermal(214.0, 0.04349, 1.29, 3.73, 3.3895e6, 636.0)
}

/// Air of one temperature in K and one molar mass in kg/mol over a sphere with
/// a surface gravity in m/s^2 and a radius in m; pressure in Pa at the surface.
pub fn isothermal(
  temperature: f64, molar_mass: f64, heat_capacity_ratio: f64, gravity: f64,
  radius: f64, pressure: f64) -> PlanetaryAtmosphere<f64>
{
  let gas = PerfectGas::new(
    MOLAR_GAS_CONSTANT, AVOGADRO_CONSTANT, molar_mass, heat_capacity_ratio,
    SutherlandViscosity::new(1.5e-6, 220.0).unwrap(), 4.0e-10).unwrap();
  let scale_height =
    MOLAR_GAS_CONSTANT * temperature / (molar_mass * gravity);
  let density = |altitude: f64| {
    let level = radius * altitude / (radius + altitude);
    pressure * molar_mass / (MOLAR_GAS_CONSTANT * temperature)
      * (-level / scale_height).exp()
  };
  // The layers count in geopotential altitude, from their lowest point.
  let lowest = -1.0e4;
  let points = [lowest, 1.2e5]
    .map(|altitude| TemperaturePoint { altitude, temperature });
  let layers = HydrostaticLayers::through_temperatures(
    &gas, gravity, radius, &points,
    pressure * (-lowest / scale_height).exp()).unwrap();
  let joint = 1.0e5;
  let nodes = [1.2e5, 1.5e5].map(|altitude| UpperAtmosphereNode {
    altitude, temperature, molar_mass, density: density(altitude) });
  PlanetaryAtmosphere::new(
    &layers, &[MolarMassPoint { altitude: 0.0, molar_mass }], joint, &nodes)
    .unwrap()
}

/// A planet, its air, and a wind in m/s toward east and north that is the same
/// everywhere.
pub struct World
{
  pub planet: Planet<f64>,
  pub atmosphere: PlanetaryAtmosphere<f64>,
  pub wind: [f64; 2],
}

impl World
{
  pub fn earth() -> Self
  {
    Self {
      planet: Planet::earth(),
      atmosphere: us_standard_atmosphere_1976(),
      wind: [0.0; 2],
    }
  }

  pub fn mars() -> Self
  {
    Self {
      planet: Planet::mars().with_level_flattening(),
      atmosphere: isothermal_mars(),
      wind: [0.0; 2],
    }
  }

  pub fn site(&self, latitude: f64, longitude: f64) -> LandingSite<f64>
  {
    LandingSite::new(
      &self.planet, &GeodeticPosition { latitude, longitude, altitude: 0.0 })
  }

  /// m/s^2, from the derivatives of the potential with J2 in radius and
  /// latitude.
  pub fn gravity(&self, position: &Vector) -> Vector
  {
    let p = &self.planet;
    let r = norm(position);
    let across = position[0].hypot(position[1]);
    let (sine, cosine) = (position[2] / r, across / r);
    let ratio = p.second_zonal_harmonic * (p.equatorial_radius / r).powi(2);
    let size = p.gravitational_parameter / (r * r);
    let radial =
      -size * (1.0 - 1.5 * ratio * (3.0 * sine * sine - 1.0));
    let northward = -3.0 * size * ratio * sine * cosine;
    let outward = radial * cosine - northward * sine;
    let axial = radial * sine + northward * cosine;
    if across > 0.0
    {
      [outward * position[0] / across, outward * position[1] / across, axial]
    }
    else
    {
      [0.0, 0.0, axial]
    }
  }

  /// m/s, relative to the air with its wind.
  pub fn air_relative(&self, position: &Vector, velocity: &Vector) -> Vector
  {
    let rate = self.planet.rotation_rate;
    let across = position[0].hypot(position[1]);
    let east = [-position[1] / across, position[0] / across, 0.0];
    let up = scale(position, 1.0 / norm(position));
    let north = cross(&up, &east);
    let carried = add_scaled(
      &scale(&east, rate * across + self.wind[0]), self.wind[1], &north);
    subtract(velocity, &carried)
  }
}

/// A flying body: a point mass that has an attitude.
#[derive(Clone, Copy, Debug)]
pub struct Body
{
  pub time: f64,
  pub position: Vector,
  pub velocity: Vector,
  pub mass: f64,
  pub quaternion: Attitude,
}

impl Body
{
  pub fn nose(&self) -> Vector
  {
    matrix_vector_product(&rotation_matrix(&self.quaternion), &[1.0, 0.0, 0.0])
  }

  /// What navigation sees, without errors.
  pub fn navigation(&self, world: &World) -> NavigationState<f64>
  {
    let altitude = geodetic_position(&world.planet, &self.position).altitude;
    let air = world.atmosphere.state_at_altitude(altitude);
    let air_relative_velocity =
      world.air_relative(&self.position, &self.velocity);
    let speed = norm(&air_relative_velocity);
    NavigationState {
      time: self.time,
      position: self.position,
      velocity: self.velocity,
      air_relative_velocity,
      quaternion: self.quaternion,
      angular_velocity: [0.0; 3],
      mass: self.mass,
      altitude,
      ambient_pressure: air.pressure,
      dynamic_pressure: 0.5 * air.density * speed * speed,
      mach: speed / air.speed_of_sound,
    }
  }

  /// Turn toward a commanded attitude by the shortest way, no faster than
  /// `rate` in rad/s.
  pub fn turn_toward(&mut self, command: &Attitude, rate: f64, time: f64)
  {
    let mut error = hamilton_product(command, &conjugate(&self.quaternion));
    if error[0] < 0.0
    {
      error = error.map(|part| -part);
    }
    let axis = [error[1], error[2], error[3]];
    let sine = norm(&axis);
    let angle = 2.0 * sine.atan2(error[0]);
    if angle <= rate * time || sine == 0.0
    {
      self.quaternion = *command;
      return;
    }
    let part = quaternion_from_axis_angle(
      &scale(&axis, 1.0 / sine), rate * time);
    self.quaternion =
      normalized_quaternion(&hamilton_product(&part, &self.quaternion));
  }

  /// One RK4 step with a force in N that depends on the density in kg/m^3, the
  /// pressure in Pa and the air-relative velocity, and a constant mass flow.
  pub fn advance(
    &mut self,
    world: &World,
    step: f64,
    mass_flow: f64,
    force: &dyn Fn(f64, f64, f64, &Vector, &Vector) -> Vector)
  {
    let derivative = |_time: f64, y: &[f64; 7]| {
      let (position, velocity) = ([y[0], y[1], y[2]], [y[3], y[4], y[5]]);
      let altitude = geodetic_position(&world.planet, &position).altitude;
      let air = world.atmosphere.state_at_altitude(altitude);
      let wind = world.air_relative(&position, &velocity);
      let acceleration = add_scaled(
        &world.gravity(&position),
        1.0 / y[6],
        &force(air.density, air.pressure, air.speed_of_sound, &position,
          &wind));
      [y[3], y[4], y[5], acceleration[0], acceleration[1], acceleration[2],
        -mass_flow]
    };
    let (r, v) = (self.position, self.velocity);
    let next = runge_kutta_4_step_state(
      &derivative, 0.0, &[r[0], r[1], r[2], v[0], v[1], v[2], self.mass], step);
    self.position = [next[0], next[1], next[2]];
    self.velocity = [next[3], next[4], next[5]];
    self.mass = next[6];
    self.time += step;
  }
}

/// N, of the air on a slender body with a normal and an axial drag area in
/// m^2, resolved by the angle of attack.
pub fn slender_body_force(
  density: f64, normal_area: f64, axial_area: f64, nose: &Vector,
  air_velocity: &Vector) -> Vector
{
  let speed = norm(air_velocity);
  if speed == 0.0
  {
    return [0.0; 3];
  }
  let pressure = 0.5 * density * speed * speed;
  let along = (dot(nose, air_velocity) / speed).clamp(-1.0, 1.0);
  let alpha = along.acos();
  let normal = pressure * normal_area * alpha.sin().powi(2);
  let axial = pressure * axial_area * alpha.cos() * alpha.cos().abs();
  let across = add_scaled(&scale(air_velocity, 1.0 / speed), -along, nose);
  let size = norm(&across);
  let mut force = scale(nose, -axial);
  if size > 1.0e-12
  {
    force = add_scaled(&force, -normal / size, &across);
  }
  force
}

/// A small deterministic generator of numbers in [-1, 1), for dispersions.
/// The multiplier and increment are those of Knuth's MMIX.
pub struct Dice(pub u64);

impl Dice
{
  pub fn roll(&mut self) -> f64
  {
    self.0 = self.0
      .wrapping_mul(6364136223846793005)
      .wrapping_add(1442695040888963407);
    (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
  }
}

/// Everything about a landing that the law does not decide.
pub struct LandingCase
{
  pub world: World,
  pub site: LandingSite<f64>,
  pub burn: LandingBurn<f64>,
  pub guidance: LandingGuidance<f64>,
  /// m, given to the ignition rule.
  pub altitude_margin: f64,
  /// Steers the fall when it is there, with the fastest turn of the body in
  /// rad/s meanwhile. Otherwise the nose stays where it is.
  pub glide: Option<(BellyFlopGuidance<f64>, f64)>,
  /// m^2, across and along the body, before and after ignition.
  pub falling_areas: [f64; 2],
  pub burning_areas: [f64; 2],
  /// The thrust is one plus this times what the engine model says.
  pub thrust_error: f64,
  /// rad/s, the fastest turn of the body.
  pub turn_rate: f64,
  /// s, time constant with which the throttle follows.
  pub throttle_lag: f64,
  /// s, the control period and the integration step.
  pub step: f64,
}

/// How a landing ended.
#[derive(Clone, Copy, Debug)]
pub struct Touchdown
{
  /// m, horizontal, from the site.
  pub miss: f64,
  /// m, by which the law said it would miss.
  pub aim_offset: f64,
  /// m/s, downward and horizontal.
  pub descent_speed: f64,
  pub sideways_speed: f64,
  /// rad, between the nose and the vertical.
  pub tilt: f64,
  /// kg and s, since the ignition.
  pub propellant: f64,
  pub burn_time: f64,
  /// m, above zero when the flight was given up in the air.
  pub height: f64,
  /// m/s^2, the greatest demand of the law.
  pub greatest_demand: f64,
  /// Some demand was outside the limits.
  pub was_limited: bool,
  pub was_cut_off: bool,
}

impl Touchdown
{
  /// The moment of contact inside the last step of `step` s, which began in the
  /// state `before`, with the deceleration taken as constant.
  fn back_to_the_ground(&mut self, before: &Touchdown, step: f64)
  {
    let (height, first) = (before.height, before.descent_speed);
    let deceleration = (first - self.descent_speed) / step;
    let square = first * first - 2.0 * deceleration * height;
    if square < 0.0
    {
      return;
    }
    let last = square.sqrt();
    let part = (2.0 * height / ((first + last) * step)).min(1.0);
    let blend = |a: f64, b: f64| a + part * (b - a);
    self.descent_speed = last;
    self.miss = blend(before.miss, self.miss);
    self.sideways_speed = blend(before.sideways_speed, self.sideways_speed);
    self.tilt = blend(before.tilt, self.tilt);
    self.propellant = blend(before.propellant, self.propellant);
    self.burn_time = blend(before.burn_time, self.burn_time);
    self.height = 0.0;
  }
}

impl LandingCase
{
  /// A body at a height above the site, displaced to the east and north, with a
  /// velocity relative to the ground in the same axes. m and m/s.
  pub fn start(
    &self, offset: [f64; 3], velocity: [f64; 3], mass: f64, nose: Vector)
    -> Body
  {
    let ground = geodetic_position(&self.world.planet, &self.site.position);
    let frame = east_north_up(&ground);
    let turned = |vector: &Vector| transpose_vector_product(&frame, vector);
    let above = position_from_geodetic(
      &self.world.planet,
      &GeodeticPosition { altitude: ground.altitude + offset[2], ..ground });
    let position = add(&above, &turned(&[offset[0], offset[1], 0.0]));
    let rate = self.world.planet.rotation_rate;
    let carried = [-rate * position[1], rate * position[0], 0.0];
    // The shield toward the ground, or north for an upright vehicle.
    let shield = turned(
      if nose[2].abs() < 0.9 { &[0.0, 0.0, -1.0] } else { &[0.0, 1.0, 0.0] });
    let nose = turned(&nose);
    Body {
      time: 0.0,
      position,
      velocity: add(&carried, &turned(&velocity)),
      mass,
      quaternion: attitude_from_nose(&nose, &shield),
    }
  }

  /// Fall until the ignition rule fires. `None` when it never does.
  pub fn fall(&self, body: Body) -> Option<(Body, BurnPrediction<f64>)>
  {
    let (burn, world) = (&self.burn, &self.world);
    let mut body = body;
    let mut memory: Option<BellyFlopMemory<f64>> = None;
    for _ in 0..20000
    {
      let navigation = body.navigation(world);
      let relative = relative_state(&world.planet, &self.site, &navigation);
      if relative.height <= 0.0
      {
        return None;
      }
      let prediction = predict_landing_burn(
        burn, &world.planet, &world.atmosphere, &self.site, &navigation);
      if landing_ignition(
        &prediction, -dot(&relative.velocity, &relative.up),
        self.altitude_margin)
      {
        return Some((body, prediction));
      }
      if let Some((law, rate)) = &self.glide
      {
        let miss = straight_fall_miss(
          burn, &world.planet, &world.atmosphere, &self.site, &navigation);
        let known = memory.unwrap_or(
          BellyFlopMemory::new(&navigation, &relative.up));
        let (command, next) =
          belly_flop_guidance(law, &relative, &navigation, &miss, &known);
        memory = Some(next);
        body.turn_toward(&command.quaternion, *rate, self.step);
      }
      let (nose, areas) = (body.nose(), self.falling_areas);
      body.advance(
        world, self.step, 0.0,
        &|density, _pressure, _sound, _position, air|
          slender_body_force(density, areas[0], areas[1], &nose, air));
    }
    None
  }

  /// m toward east and north, from below the start to where the vehicle comes
  /// down by itself: after a turn the predicted end of the burn, otherwise the
  /// natural point of the landing law.
  pub fn range(&self, body: Body) -> [f64; 2]
  {
    let (lit, prediction) = self.fall(body).unwrap();
    let navigation = lit.navigation(&self.world);
    let displacement = if self.burn.turn_time > 0.0
    {
      prediction.displacement
    }
    else
    {
      natural_displacement(
        &self.burn,
        &relative_state(&self.world.planet, &self.site, &navigation),
        &navigation)
    };
    let frame = east_north_up(
      &geodetic_position(&self.world.planet, &self.site.position));
    // Compare in axes fixed in the planet.
    let turned = |time: f64, vector: &Vector|
      turned_about_spin_axis(vector, -self.world.planet.rotation_rate * time);
    let end = turned(lit.time, &add(&lit.position, &displacement));
    let way = subtract(&end, &turned(body.time, &body.position));
    let east_north_up = matrix_vector_product(&frame, &way);
    [east_north_up[0], east_north_up[1]]
  }

  /// Land from the ignition on, with a line of numbers every `every` steps.
  pub fn land(&self, body: Body, every: usize) -> Touchdown
  {
    let (burn, world) = (&self.burn, &self.world);
    let mut body = body;
    let (mass, start) = (body.mass, body.time);
    let mut memory = LandingMemory::new();
    let mut throttle = 0.0;
    let mut result = Touchdown {
      miss: 0.0, aim_offset: 0.0, descent_speed: 0.0, sideways_speed: 0.0,
      tilt: 0.0, propellant: 0.0, burn_time: 0.0, height: 0.0,
      greatest_demand: 0.0, was_limited: false, was_cut_off: false };
    for count in 0..6000
    {
      let before = result;
      let navigation = body.navigation(world);
      let relative = relative_state(&world.planet, &self.site, &navigation);
      let up = relative.up;
      let across = |vector: &Vector|
        norm(&add_scaled(vector, -dot(vector, &up), &up));
      let descent_speed = -dot(&relative.velocity, &up);
      result.miss = across(&relative.position);
      result.descent_speed = descent_speed;
      result.sideways_speed = across(&relative.velocity);
      result.tilt = dot(&body.nose(), &up).clamp(-1.0, 1.0).acos();
      result.propellant = mass - body.mass;
      result.burn_time = body.time - start;
      result.height = relative.height;
      if relative.height <= 0.0
      {
        if count > 0
        {
          result.back_to_the_ground(&before, self.step);
        }
        break;
      }
      let (command, next) = landing_guidance(
        &self.guidance, burn, &relative, &navigation, &memory);
      memory = next;
      let engines = if command.second_engines { &burn.second_engines }
        else { &burn.first_engines };
      throttle += (command.throttle - throttle)
        * (1.0 - (-self.step / self.throttle_lag).exp());
      if command.throttle == 0.0
      {
        throttle = 0.0;
      }
      body.turn_toward(&command.quaternion, self.turn_rate, self.step);
      result.aim_offset = norm(&command.aim_offset);
      result.greatest_demand = result.greatest_demand.max(command.demand);
      result.was_limited |= command.below_least_thrust
        || command.above_greatest_thrust || command.beyond_tilt;
      result.was_cut_off |= memory.cut_off;
      if every > 0 && count % every == 0
      {
        println!("t {:6.2} h {:8.2} w {:7.2} side {:8.2} u {:7.2} x {:.3} T {:5.2} P {:6.2} aim {:7.2} tilt {:4.1} {}{}{}{}{}",
          body.time, relative.height, descent_speed, result.miss,
          result.sideways_speed, throttle, command.time_to_touchdown,
          command.demand, result.aim_offset, result.tilt.to_degrees(),
          if command.second_engines { "2" } else { "1" },
          if command.below_least_thrust { " low" } else { "" },
          if command.above_greatest_thrust { " high" } else { "" },
          if command.beyond_tilt { " tilt" } else { "" },
          if memory.tracking { " track" } else { "" });
      }
      let areas = if memory.turned { self.burning_areas }
        else { self.falling_areas };
      let nose = body.nose();
      body.advance(
        world, self.step, throttle * engines.mass_flow,
        &|density, pressure, _sound, _position, air| {
          let thrust = if throttle > 0.0
          {
            engines.thrust(throttle, pressure).max(0.0)
              * (1.0 + self.thrust_error)
          }
          else
          {
            0.0
          };
          add_scaled(
            &slender_body_force(density, areas[0], areas[1], &nose, air),
            thrust, &nose)
        });
    }
    result
  }

  /// Fall and land.
  pub fn fly(&self, body: Body) -> Touchdown
  {
    let (lit, _) = self.fall(body).unwrap();
    self.land(lit, 0)
  }
}
