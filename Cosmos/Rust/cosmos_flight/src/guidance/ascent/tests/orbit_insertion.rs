use super::point_mass::{position, state, velocity, PointMass, State};
use super::{
  angle_between, assert_near, assert_vector, rotation_about, turned, DEGREE,
};
use crate::guidance::ascent::{
  orbit_insertion, predicted_cutoff, AscentGuidanceError, InsertionCommand,
  InsertionMemory, InsertionPhase, InsertionSettings, InsertionTarget,
  LinearTangent, ThrustProfile,
};
use crate::guidance::engine_capability::EngineCapability;
use cosmos_astrodynamics::propagation::{kepler_state, KeplerOrbit};
use cosmos_atmosphere::planet::Planet;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, add_scaled, cross, dot, norm, scale, subtract, zero_vector, Vector3,
};

/// Six engines of 2.45 MN with 3560 m/s, or fewer of them.
fn engines(count: f64) -> EngineCapability<f64>
{
  let thrust = count * 2.45e6;
  EngineCapability::new(thrust, 2.0 * count, thrust / 3560.0, 0.4, 1.0)
    .unwrap()
}

/// The same with its thrust and its mass flow off by a fraction each.
fn off_by(engines: &EngineCapability<f64>, thrust: f64, flow: f64)
  -> EngineCapability<f64>
{
  EngineCapability
  {
    vacuum_thrust: (1.0 + thrust) * engines.vacuum_thrust,
    mass_flow: (1.0 + flow) * engines.mass_flow,
    ..*engines
  }
}

/// The Earth without J2, for comparison with the optimum.
fn round_earth() -> Planet<f64>
{
  Planet { second_zonal_harmonic: 0.0, ..Planet::earth() }
}

/// An inclined plane through the point (1, 0, 0) of the equator.
const INCLINATION: f64 = 30.0 * DEGREE;

fn plane_normal() -> Vector3<f64>
{
  [0.0, -INCLINATION.sin(), INCLINATION.cos()]
}

/// 200 km above the equatorial radius, circular.
fn circular_target(planet: &Planet<f64>) -> InsertionTarget<f64>
{
  let radius = planet.equatorial_radius + 2.0e5;
  InsertionTarget::at_apsis(planet, radius, radius, &plane_normal()).unwrap()
}

/// In the plane: altitude in km, speed in m/s, angle above the horizontal in
/// degrees, mass in t.
fn after_staging(altitude: f64, speed: f64, angle: f64, mass: f64) -> State
{
  let up = [1.0, 0.0, 0.0];
  let downrange = cross(&plane_normal(), &up);
  let angle = angle * DEGREE;
  let direction = add_scaled(&scale(&up, angle.sin()), angle.cos(), &downrange);
  state(
    &scale(&up, 6_378_137.0 + 1.0e3 * altitude), &scale(&direction, speed),
    1.0e3 * mass)
}

fn settings() -> InsertionSettings<f64>
{
  InsertionSettings::new(1.0e9, 2.0 * DEGREE, 10.0, 24, 2).unwrap()
}

struct Burn
{
  planet: Planet<f64>,
  target: InsertionTarget<f64>,
  settings: InsertionSettings<f64>,
  state: State,
  time: f64,
  period: f64,
  /// Of the integration.
  steps_per_second: f64,
}

impl Burn
{
  fn new(planet: Planet<f64>, state: State) -> Self
  {
    Self
    {
      planet,
      target: circular_target(&planet),
      settings: settings(),
      state,
      time: 150.0,
      period: 1.0,
      steps_per_second: 10.0,
    }
  }

  /// Calls the law every period and flies until it shuts the engines down.
  /// `engines_at` gives, for the time since the start of the burn, the engines
  /// there are and those guidance knows of. Returns the duration in s.
  fn fly(
    &mut self,
    engines_at: impl Fn(f64) -> (EngineCapability<f64>, EngineCapability<f64>),
    mut watch: impl FnMut(
      &State, &InsertionCommand<f64>, &InsertionMemory<f64>)) -> f64
  {
    let start = self.time;
    let mut memory = InsertionMemory::start();
    for call in 0..2000
    {
      let (real, believed) = engines_at(self.time - start);
      let vehicle = PointMass::in_vacuum(self.planet, real);
      let (command, next) = orbit_insertion(
        &self.target, &self.settings, &believed, &self.planet,
        &vehicle.navigation(self.time, &self.state), &memory);
      memory = next;
      watch(&self.state, &command, &memory);
      if !command.engine_on
      {
        return self.time - start;
      }
      let left = start + (call + 1) as f64 * self.period - self.time;
      let step = left.min(command.time_to_go);
      self.state = vehicle.advance(
        &self.state, step, (step * self.steps_per_second).ceil() as usize,
        command.throttle,
        &command.direction, &command.direction_rate);
      self.time += step;
    }
    panic!("the burn does not end");
  }

  /// m, m/s, rad and rad: radius, speed, flight-path angle and plane at the end
  /// less those of the target.
  fn errors(&self) -> [f64; 4]
  {
    let (r, v) = (position(&self.state), velocity(&self.state));
    let up = scale(&r, 1.0 / norm(&r));
    [
      norm(&r) - self.target.radius,
      norm(&v) - self.target.speed,
      (dot(&v, &up) / norm(&v)).asin() - self.target.flight_path_angle,
      angle_between(&cross(&r, &v), &self.target.plane_normal),
    ]
  }

  /// The osculating orbit at the end. `cosmos_astrodynamics` turns the elements
  /// back into the state, which proves them.
  fn orbit(&self) -> KeplerOrbit
  {
    let (r, v) = (position(&self.state), velocity(&self.state));
    let mu = self.planet.gravitational_parameter;
    let (distance, speed_squared) = (norm(&r), dot(&v, &v));
    let h = cross(&r, &v);
    let node = [-h[1], h[0], 0.0];
    let node = scale(&node, 1.0 / norm(&node));
    let other = scale(&cross(&h, &node), 1.0 / norm(&h));
    let eccentricity_vector = subtract(
      &scale(&cross(&v, &h), 1.0 / mu), &scale(&r, 1.0 / distance));
    let e = norm(&eccentricity_vector);
    let a = 1.0 / (2.0 / distance - speed_squared / mu);
    let perigee =
      dot(&eccentricity_vector, &other).atan2(dot(&eccentricity_vector, &node));
    let latitude = dot(&r, &other).atan2(dot(&r, &node));
    let nu = latitude - perigee;
    let eccentric =
      ((1.0 - e * e).sqrt() * nu.sin()).atan2(e + nu.cos());
    let orbit = KeplerOrbit
    {
      gravitational_parameter: mu,
      semimajor_axis: a,
      eccentricity: e,
      inclination: (h[2] / norm(&h)).acos(),
      right_ascension: node[1].atan2(node[0]),
      argument_of_periapsis: perigee,
      mean_anomaly: eccentric - e * eccentric.sin(),
    };
    let back = kepler_state(orbit).unwrap();
    let back_r = [back.position.x, back.position.y, back.position.z];
    let back_v = [back.velocity.x, back.velocity.y, back.velocity.z];
    assert_vector(&back_r, &r, 1.0e-3, "position from the elements");
    assert_vector(&back_v, &v, 1.0e-6, "velocity from the elements");
    orbit
  }
}

/// The five conditions of section 9, met by the solution of the first call, and
/// the transversality condition (8.3): the slope has no downrange component.
#[test]
fn the_first_solution_meets_every_condition()
{
  let planet = Planet::<f64>::earth();
  for start in [
    after_staging(65.0, 1800.0, 28.0, 1450.0),
    after_staging(60.0, 1600.0, 22.0, 1450.0),
    after_staging(80.0, 2400.0, 20.0, 1000.0),
    after_staging(150.0, 5500.0, 6.0, 600.0),
  ]
  {
    let target = circular_target(&planet);
    let vehicle = PointMass::in_vacuum(planet, engines(6.0));
    let navigation = vehicle.navigation(12.0, &start);
    let settings = InsertionSettings { first_iterations: 60, ..settings() };
    let (command, memory) = orbit_insertion(
      &target, &settings, &engines(6.0), &planet, &navigation,
      &InsertionMemory::start());
    assert_eq!(memory.phase, InsertionPhase::Steering);
    assert_near(memory.cutoff_time, 12.0 + command.time_to_go, 1.0e-12, "time");

    let profile = ThrustProfile::new(&engines(6.0), start[6], 1.0e9);
    let (r, v) = predicted_cutoff(
      &planet, &profile, &memory.steering, 12.0, &navigation.position,
      &navigation.velocity, command.time_to_go);
    let up = scale(&r, 1.0 / norm(&r));
    assert_near(norm(&r), target.radius, 1.0e-4, "radius");
    assert_near(norm(&v), target.speed, 1.0e-6, "speed");
    assert_near(dot(&v, &up), 0.0, 1.0e-6, "vertical velocity");
    assert_near(dot(&r, &target.plane_normal), 0.0, 1.0e-4, "plane");
    assert_near(dot(&v, &target.plane_normal), 0.0, 1.0e-6, "plane");
    let downrange = cross(&target.plane_normal, &up);
    assert_near(
      dot(&memory.steering.slope, &downrange), 0.0,
      1.0e-9 * norm(&memory.steering.slope), "transversality");
    assert!(command.position_miss < 1.0e-4 && command.velocity_miss < 1.0e-6);
    assert_near(
      command.cutoff_mass, start[6] - command.time_to_go * 1.47e7 / 3560.0,
      1.0e-6 * start[6], "mass at the cut-off");
  }
}

/// From 50 km below the orbit, 79 s before the cut-off, the thrust would have
/// to turn faster than it may. The velocity is still met; the height gives way,
/// and the miss says by how much.
#[test]
fn a_bound_on_the_turning_rate_costs_height_and_not_velocity()
{
  let planet = Planet::<f64>::earth();
  let vehicle = PointMass::in_vacuum(planet, engines(6.0));
  let navigation =
    vehicle.navigation(0.0, &after_staging(150.0, 5500.0, 2.0, 600.0));
  let solve = |rate: f64|
  {
    let settings =
      InsertionSettings::new(1.0e9, rate * DEGREE, 10.0, 60, 2).unwrap();
    let (command, memory) = orbit_insertion(
      &circular_target(&planet), &settings, &engines(6.0), &planet, &navigation,
      &InsertionMemory::start());
    (command, norm(&memory.steering.slope) / DEGREE)
  };
  let (command, slope) = solve(2.0);
  assert_near(slope, 2.0, 1.0e-12, "slope at its bound");
  assert!(command.velocity_miss < 1.0e-6);
  assert!(command.position_miss > 1.0e4 && command.position_miss < 1.2e4);
  // Allowed to turn faster, it meets the height too.
  let (command, slope) = solve(6.0);
  assert!(slope > 2.4 && slope < 2.7);
  assert!(command.velocity_miss < 0.01 && command.position_miss < 1.0);
}

/// Flights with a perfect model, from states like those after staging, to a
/// circular orbit at 200 km: the orbital elements at the cut-off.
#[test]
fn a_perfect_model_reaches_the_orbit()
{
  for start in [
    after_staging(65.0, 1800.0, 28.0, 1450.0),
    after_staging(60.0, 1600.0, 22.0, 1450.0),
    after_staging(80.0, 2400.0, 20.0, 1000.0),
  ]
  {
    let mut burn = Burn::new(Planet::earth(), start);
    burn.fly(|_| (engines(6.0), engines(6.0)), |_, _, _| {});
    let [radius, speed, angle, plane] = burn.errors();
    assert!(radius.abs() < 0.1 && speed.abs() < 1.0e-3);
    assert!(angle.abs() < 1.0e-6 && plane < 1.0e-7);
    let orbit = burn.orbit();
    assert_near(orbit.semimajor_axis, 6_578_137.0, 1.0, "semi-major axis");
    assert!(orbit.eccentricity < 1.0e-6);
    assert_near(orbit.inclination, INCLINATION, 1.0e-7, "inclination");
  }
}

/// Nine calls of ten left out: the direction goes on with its last rate and the
/// burn ends at the stored time. With a perfect model that costs decimetres.
#[test]
fn calls_may_be_left_out()
{
  let mut burn = Burn::new(
    Planet::earth(), after_staging(65.0, 1800.0, 28.0, 1450.0));
  burn.period = 10.0;
  burn.fly(|_| (engines(6.0), engines(6.0)), |_, _, _| {});
  let [radius, speed, angle, plane] = burn.errors();
  assert!(radius.abs() < 0.3 && speed.abs() < 1.0e-3);
  assert!(angle.abs() < 1.0e-3 * DEGREE && plane < 1.0e-7);
}

/// The domain that section 9.3 of the note claims, by random starts: altitude,
/// speed, angle, thrust over weight, exhaust velocity, plane error,
/// acceleration limit and height of the orbit all vary.
#[test]
fn any_state_after_staging_leads_to_the_orbit()
{
  let planet = Planet::<f64>::earth();
  // Knuth's MMIX constants, as in the tests of `cosmos_numerical`.
  let mut number = 11_u64;
  let mut between = |low: f64, high: f64|
  {
    number = number
      .wrapping_mul(6364136223846793005)
      .wrapping_add(1442695040888963407);
    low + (high - low) * ((number >> 11) as f64 / (1_u64 << 53) as f64)
  };
  for trial in 0..40
  {
    let mut start = after_staging(
      between(55.0, 110.0), between(1500.0, 3200.0), between(5.0, 45.0), 1.0e3);
    // Up to 60 m/s across the plane.
    let across = between(-60.0, 60.0);
    for i in 0..3
    {
      start[3 + i] += across * plane_normal()[i];
    }
    let thrust = between(0.8, 1.6) * 1.0e6 * 9.81;
    let engines = EngineCapability::new(
      thrust, 0.0, thrust / between(3300.0, 3700.0), 0.2, 1.0).unwrap();
    let mut burn = Burn::new(planet, start);
    burn.settings.largest_acceleration = between(25.0, 60.0);
    let radius = planet.equatorial_radius + between(1.8e5, 3.0e5);
    burn.target =
      InsertionTarget::at_apsis(&planet, radius, radius, &plane_normal())
        .unwrap();
    burn.steps_per_second = 2.0;
    burn.fly(|_| (engines, engines), |_, _, _| {});
    let [radius, speed, angle, plane] = burn.errors();
    assert!(radius.abs() < 20.0 && speed.abs() < 0.5
      && angle.abs() < 0.01 * DEGREE && plane < 1.0e-4 * DEGREE,
      "{trial}: {radius} m, {speed} m/s, {angle} rad, {plane} rad");
  }
}

/// Propellant against the least possible. The optimum is a solution of
/// Pontryagin's conditions with central gravity by shooting, SciPy 1.18.1
/// (`solve_ivp` DOP853 at 1e-11 inside `fsolve`), for a radius of 6578137 m,
/// the circular speed there, c = 3560 m/s (3700 in the last case), and a free
/// place along the orbit. Mass flows at a constant rate, so time stands for
/// propellant.
#[test]
fn the_propellant_is_close_to_the_least_possible()
{
  let planet = round_earth();
  let faster = |mass_flow: f64| EngineCapability::new(
    1.47e7, 12.0, mass_flow, 0.4, 1.0).unwrap();
  for (start, engines, optimum) in [
    (after_staging(65.0, 1800.0, 28.0, 1450.0), engines(6.0), 294.921),
    (after_staging(60.0, 1600.0, 22.0, 1450.0), engines(6.0), 300.744),
    (after_staging(65.0, 1800.0, 28.0, 1450.0), engines(5.0), 356.030),
    (after_staging(80.0, 2400.0, 20.0, 1000.0), faster(1.47e7 / 3700.0),
      198.734),
  ]
  {
    let mut burn = Burn::new(planet, start);
    let time = burn.fly(|_| (engines, engines), |_, _, _| {});
    assert!(burn.errors()[0].abs() < 0.1);
    assert!(time > optimum - 1.0e-3, "nothing beats the optimum: {time}");
    assert!(time < optimum + 0.02, "{time} against {optimum}");
  }
}

/// The thrust 3 percent off, with the mass flow or without it, and guidance
/// does not know. The speed is off by at most the error of the acceleration
/// times the time since the last call; the radius by what the frozen seconds
/// make of it.
#[test]
fn an_orbit_with_the_thrust_three_percent_off()
{
  for (fraction, flow) in
    [(0.03, 0.03), (0.03, 0.0), (-0.03, -0.03), (-0.03, 0.0)]
  {
    for period in [1.0, 0.2]
    {
      let mut burn = Burn::new(
        Planet::earth(), after_staging(65.0, 1800.0, 28.0, 1450.0));
      burn.period = period;
      let mut last = 0.0;
      burn.fly(
        |_| (off_by(&engines(6.0), fraction, flow), engines(6.0)),
        |state, command, _| if command.engine_on
        {
          last = 1.47e7 / state[6] * command.time_to_go.min(period);
        });
      let [radius, speed, angle, plane] = burn.errors();
      // Section 9.6 of the note, with 5 percent for the second order.
      assert!(speed.abs() <= 1.05 * 0.03 * last + 0.01, "{speed} {last}");
      assert!(speed * fraction > 0.0, "more thrust, more speed");
      assert!(radius.abs() < 15.0);
      assert!(angle.abs() < 0.01 * DEGREE && plane < 1.0e-4 * DEGREE);
      // What the two errors make of the orbit, by the vis-viva equation, for a
      // circle: da = 2 dr + 2 a dv / v.
      let orbit = burn.orbit();
      let wanted = burn.target.radius;
      assert_near(
        orbit.semimajor_axis - wanted,
        2.0 * radius + 2.0 * wanted * speed / burn.target.speed, 1.0,
        "semi-major axis");
      assert!(orbit.eccentricity < 5.0e-4);
    }
  }
}

/// Engines fail, early, halfway and in the last seconds. Guidance learns of it
/// at the next call. In the last ten seconds the direction is frozen: with 5 s
/// to go, the burn becomes 1 s longer, in which gravity less the centrifugal
/// acceleration, 0.7 m/s^2, goes on pulling.
#[test]
fn an_orbit_with_engines_lost()
{
  let mut masses = Vec::new();
  for (failure, engines_left, metres, degrees) in [
    (0.0, 5.0, 0.01, 1.0e-5), (60.0, 5.0, 0.01, 1.0e-5),
    (150.0, 5.0, 0.01, 1.0e-5), (270.0, 5.0, 0.01, 1.0e-5),
    (290.0, 5.0, 20.0, 0.01),
    // Two engines of six with 9 s to go make it 27 s: time to steer again.
    (286.0, 2.0, 0.5, 1.0e-3),
  ]
  {
    let mut burn = Burn::new(
      Planet::earth(), after_staging(65.0, 1800.0, 28.0, 1450.0));
    let now = |time: f64|
    {
      let left = engines(if time < failure { 6.0 } else { engines_left });
      (left, left)
    };
    let mut phases = Vec::new();
    burn.fly(now, |_, _, memory|
      if phases.last() != Some(&memory.phase) { phases.push(memory.phase) });
    let [radius, speed, angle, plane] = burn.errors();
    use InsertionPhase::{Finished, Frozen, Steering};
    if engines_left == 2.0
    {
      assert_eq!(phases, [Steering, Frozen, Steering, Frozen, Finished]);
    }
    else
    {
      assert_eq!(phases, [Steering, Frozen, Finished]);
    }
    assert!(radius.abs() < metres, "{radius}");
    assert!(angle.abs() < degrees * DEGREE && plane < 1.0e-4 * DEGREE);
    // The cut-off is on the energy: v dv = -mu / r^2 dr.
    let gravity = burn.planet.gravitational_parameter
      / (burn.target.radius * burn.target.radius);
    assert_near(
      speed, -gravity * radius / burn.target.speed, 1.0e-4, "energy");
    // Gravity takes more from a longer burn: 7 t for a loss at the start.
    masses.push(burn.state[6]);
  }
  assert!(masses[..4].windows(2).all(|pair| pair[0] < pair[1]));
  assert_near(masses[4] - masses[0], 7.4e3, 5.0e2, "propellant");
}

/// With a limit of 30 m/s^2 the burn passes through all three arcs of the
/// profile, because the least throttle gives more below 196 t. The throttle is
/// held from call to call while the mass falls, so within a period the
/// acceleration grows by a / c = 0.84 percent per second.
#[test]
fn an_orbit_with_a_limit_on_the_acceleration()
{
  let mut burn = Burn::new(
    Planet::earth(), after_staging(65.0, 1800.0, 28.0, 1250.0));
  burn.settings =
    InsertionSettings::new(30.0, 2.0 * DEGREE, 10.0, 24, 2).unwrap();
  let mut throttles: Vec<f64> = Vec::new();
  let (mut at_calls, mut between) = (0.0_f64, 0.0_f64);
  burn.fly(|_| (engines(6.0), engines(6.0)), |state, command, _|
  {
    if command.throttle > 0.4
    {
      at_calls = at_calls.max(command.throttle * 1.47e7 / state[6]);
    }
    // The throttle of the last call with the mass of this one.
    if let Some(&last) = throttles.last().filter(|&&last| last > 0.4)
    {
      between = between.max(last * 1.47e7 / state[6]);
    }
    throttles.push(command.throttle);
  });
  let [radius, speed, angle, _] = burn.errors();
  assert!(at_calls <= 30.0 * (1.0 + 1.0e-12));
  assert!(between <= 30.0 / (1.0 - 30.0 / 3560.0) * (1.0 + 1.0e-12));
  assert!(between > 30.2);
  assert_eq!(throttles[0], 1.0);
  assert!(throttles.iter().any(|&t| t > 0.45 && t < 0.95));
  assert!(burn.state[6] > 1.0e5);
  assert!(radius.abs() < 3.0 && speed.abs() < 0.02);
  assert!(angle.abs() < 0.01 * DEGREE);
}

/// A start 20 km beside the plane, with 60 m/s across it.
#[test]
fn an_orbit_from_beside_its_plane()
{
  let mut start = after_staging(65.0, 1800.0, 28.0, 1450.0);
  let n = plane_normal();
  for i in 0..3
  {
    start[i] += 2.0e4 * n[i];
    start[3 + i] += 60.0 * n[i];
  }
  let mut burn = Burn::new(Planet::earth(), start);
  burn.fly(|_| (engines(6.0), engines(6.0)), |_, _, _| {});
  let [radius, speed, angle, plane] = burn.errors();
  assert!(radius.abs() < 0.1 && speed.abs() < 1.0e-3);
  assert!(angle.abs() < 1.0e-6 && plane < 1.0e-7);
}

/// An elliptic orbit entered at its perigee, and one entered while climbing.
#[test]
fn other_orbits_than_a_circle()
{
  let planet = Planet::<f64>::earth();
  let start = after_staging(65.0, 1800.0, 28.0, 1450.0);
  let mut burn = Burn::new(planet, start);
  burn.target = InsertionTarget::at_apsis(
    &planet, 6_528_137.0, 6_878_137.0, &plane_normal()).unwrap();
  burn.fly(|_| (engines(6.0), engines(6.0)), |_, _, _| {});
  let orbit = burn.orbit();
  let (a, e) = (orbit.semimajor_axis, orbit.eccentricity);
  assert_near(a * (1.0 - e), 6_528_137.0, 1.0, "perigee");
  assert_near(a * (1.0 + e), 6_878_137.0, 5.0, "apogee");

  let mut burn = Burn::new(planet, start);
  burn.target = InsertionTarget::new(
    6_540_000.0, 7700.0, 1.5 * DEGREE, &plane_normal()).unwrap();
  burn.fly(|_| (engines(6.0), engines(6.0)), |_, _, _| {});
  let [radius, speed, angle, plane] = burn.errors();
  assert!(radius.abs() < 0.1 && speed.abs() < 1.0e-3);
  assert!(angle.abs() < 1.0e-6 && plane < 1.0e-7);
}

/// The direction does not swing in the last seconds: errors of 10 m in the
/// measured position, new at every call, and thrust 3 percent low. The rate at
/// the end stays near that of the whole burn. Without a freeze it does not.
#[test]
fn the_thrust_does_not_swing_before_the_cutoff()
{
  let fly = |freeze: f64|
  {
    let planet = Planet::<f64>::earth();
    let vehicle =
      PointMass::in_vacuum(planet, off_by(&engines(6.0), -0.03, -0.03));
    let target = circular_target(&planet);
    let settings = InsertionSettings { freeze_time: freeze, ..settings() };
    let mut state = after_staging(65.0, 1800.0, 28.0, 1450.0);
    let mut memory = InsertionMemory::start();
    let mut time = 0.0;
    let mut largest_rate = 0.0_f64;
    for call in 0..1000
    {
      let mut navigation = vehicle.navigation(time, &state);
      // Pseudo-random and repeatable: the fraction of a multiple of an
      // irrational number.
      for i in 0..3
      {
        let u = ((3 * call + i) as f64 * 0.618_033_988_749_894_9).fract();
        navigation.position[i] += 20.0 * (u - 0.5);
      }
      let (command, next) = orbit_insertion(
        &target, &settings, &engines(6.0), &planet, &navigation, &memory);
      memory = next;
      if !command.engine_on
      {
        return (largest_rate, norm(&position(&state)) - target.radius);
      }
      largest_rate = largest_rate.max(norm(&command.direction_rate));
      let step = command.time_to_go.min(1.0);
      state = vehicle.advance(
        &state, step, 10, command.throttle, &command.direction,
        &command.direction_rate);
      time += step;
    }
    panic!("the burn does not end");
  };
  let (rate, radius) = fly(10.0);
  assert!(rate < 0.5 * DEGREE);
  assert!(radius.abs() < 40.0);
  let (wild, _) = fly(1.0);
  assert!(wild > 1.5 * DEGREE, "{}", wild / DEGREE);
}

/// Turning the inertial frame turns the result, for any rotation when gravity
/// is central, and for a rotation about the spin axis with J2.
#[test]
fn a_turned_inertial_frame_turns_the_result()
{
  let tilted = scale(&[0.3, -0.5, 0.7], 1.0 / 0.83_f64.sqrt());
  for (planet, axis) in
    [(round_earth(), tilted), (Planet::earth(), [0.0, 0.0, 1.0])]
  {
    let turn = rotation_about(&axis, 2.3);
    let vehicle = PointMass::in_vacuum(planet, engines(6.0));
    let start = after_staging(65.0, 1800.0, 28.0, 1450.0);
    let target = circular_target(&planet);
    let (command, _) = orbit_insertion(
      &target, &settings(), &engines(6.0), &planet,
      &vehicle.navigation(0.0, &start), &InsertionMemory::start());
    let other = state(
      &turned(&turn, &position(&start)), &turned(&turn, &velocity(&start)),
      start[6]);
    let other_target = InsertionTarget
    {
      plane_normal: turned(&turn, &target.plane_normal), ..target
    };
    let (other_command, _) = orbit_insertion(
      &other_target, &settings(), &engines(6.0), &planet,
      &vehicle.navigation(0.0, &other), &InsertionMemory::start());
    assert_near(
      other_command.time_to_go, command.time_to_go, 1.0e-9, "time to go");
    assert_vector(
      &other_command.direction, &turned(&turn, &command.direction), 1.0e-11,
      "direction");
    assert_vector(
      &other_command.attitude.angular_velocity,
      &command.attitude.angular_velocity, 1.0e-13, "body components");
  }
}

/// The engines stay off. A call after the end, and one that starts in the orbit
/// already, do not light them; a start seconds before the end goes straight to
/// the timing of the cut-off.
#[test]
fn the_end_is_the_end()
{
  let planet = Planet::<f64>::earth();
  let target = circular_target(&planet);
  let vehicle = PointMass::in_vacuum(planet, engines(6.0));
  let call = |time: f64, state: &State, memory: &InsertionMemory<f64>|
    orbit_insertion(
      &target, &settings(), &engines(6.0), &planet,
      &vehicle.navigation(time, state), memory);

  let mut burn = Burn::new(planet, after_staging(65.0, 1800.0, 28.0, 1450.0));
  let mut end = InsertionMemory::start();
  burn.fly(|_| (engines(6.0), engines(6.0)), |_, _, memory| end = *memory);
  assert_eq!(end.phase, InsertionPhase::Finished);
  let (last, _) = call(burn.time, &burn.state, &end);
  let slower = state(
    &position(&burn.state), &scale(&velocity(&burn.state), 0.999),
    burn.state[6]);
  let (command, memory) = call(burn.time + 60.0, &slower, &end);
  assert!(!command.engine_on);
  assert_eq!(command.time_to_go, 0.0);
  assert_eq!(command.direction, last.direction);
  assert_eq!(command.direction_rate, zero_vector());
  assert_eq!(memory, end);

  // At the height of the orbit, 100 m/s too slow or 1 m/s too fast: thrust
  // along the velocity that is missing, whatever way it points. The mass falls
  // by one percent in the two seconds that 100 m/s take.
  let up = [1.0, 0.0, 0.0];
  let downrange = cross(&plane_normal(), &up);
  let r = scale(&up, target.radius);
  let acceleration = 1.47e7 / 3.0e5;
  for missing in [100.0, -1.0, 0.0_f64]
  {
    let now =
      state(&r, &scale(&downrange, target.speed - missing), 3.0e5);
    let (command, memory) = call(9.0, &now, &InsertionMemory::start());
    let seconds = missing.abs() / acceleration;
    assert_near(
      command.time_to_go, seconds, 0.02 * seconds + 1.0e-9, "time to go");
    if missing != 0.0
    {
      assert_eq!(memory.phase, InsertionPhase::Frozen);
      assert_vector(
        &command.direction, &scale(&downrange, missing.signum()), 1.0e-9,
        "direction");
    }
    let (after, memory) = call(9.0 + 1.0 + seconds, &now, &memory);
    assert!(!after.engine_on);
    assert_eq!(memory.phase, InsertionPhase::Finished);
  }
}

/// With no velocity missing at all, on axes without rounding, there is nothing
/// to point the thrust at. The engines stay off and the nose stands along the
/// flight.
#[test]
fn nothing_missing_leaves_the_nose_along_the_flight()
{
  let planet = round_earth();
  // A power of two, whose reciprocal is exact.
  let radius = 2.0_f64.powi(23);
  let speed = (planet.gravitational_parameter / radius).sqrt();
  let target =
    InsertionTarget::new(radius, speed, 0.0, &[0.0, 0.0, 1.0]).unwrap();
  let vehicle = PointMass::in_vacuum(planet, engines(6.0));
  let now = state(&[radius, 0.0, 0.0], &[0.0, speed, 0.0], 3.0e5);
  let (command, memory) = orbit_insertion(
    &target, &settings(), &engines(6.0), &planet,
    &vehicle.navigation(9.0, &now), &InsertionMemory::start());
  assert!(!command.engine_on);
  assert_eq!(command.direction, [0.0, 1.0, 0.0]);
  assert_eq!(command.time_to_go, 0.0);
  assert_eq!(memory.phase, InsertionPhase::Finished);
  assert_eq!(memory.cutoff_time, 9.0);
}

/// The prediction is of fourth order in its steps. The steps are fixed, so a
/// burn of half the duration has a fraction of the error.
#[test]
fn the_prediction_agrees_with_a_fine_integration()
{
  let planet = Planet::<f64>::earth();
  let steering = LinearTangent
  {
    vector: scale(&add(&[0.2, 0.0, 0.0], &cross(&plane_normal(),
      &[1.0, 0.0, 0.0])), 1.0 / 1.04_f64.sqrt()),
    slope: [-2.0e-3, 0.0, 0.0],
    reference_time: 130.0,
  };
  let start = after_staging(65.0, 1800.0, 28.0, 1450.0);
  for (limit, duration, metres, speed) in [
    (1.0e9, 290.0, 8.0, 0.15), (1.0e9, 145.0, 0.05, 2.0e-3),
    // The kinks of the acceleration fall between steps, so three arcs are no
    // worse than one.
    (22.0, 380.0, 8.0, 0.15),
  ]
  {
    let profile = ThrustProfile::new(&engines(6.0), start[6], limit);
    let (r, v) = predicted_cutoff(
      &planet, &profile, &steering, 0.0, &position(&start), &velocity(&start),
      duration);
    // Fine steps of the same equations of motion, arc by arc.
    let mut fine = [start[0], start[1], start[2], start[3], start[4], start[5]];
    for arc in 0..3
    {
      let length = profile.arc_duration(arc, duration);
      if length == 0.0
      {
        continue;
      }
      let h = length / 4000.0;
      let f = |s: f64, y: &[f64; 6]| -> [f64; 6]
      {
        let g = cosmos_atmosphere::planet::gravitational_acceleration(
          &planet, &[y[0], y[1], y[2]]);
        let a = add_scaled(&g, profile.arc_acceleration(arc, s),
          &steering.direction(profile.start[arc] + s));
        [y[3], y[4], y[5], a[0], a[1], a[2]]
      };
      for n in 0..4000
      {
        fine = cosmos_numerical::ode::runge_kutta::state_vector
          ::runge_kutta_4_step_state(&f, n as f64 * h, &fine, h);
      }
    }
    let error = norm(&subtract(&r, &[fine[0], fine[1], fine[2]]));
    let velocity_error = norm(&subtract(&v, &[fine[3], fine[4], fine[5]]));
    assert!(error < metres && velocity_error < speed);
  }
}

#[test]
fn refuses_a_target_that_is_not_an_orbit()
{
  use AscentGuidanceError::{NoDirection, NotPositive, OutOfRange};
  let n = plane_normal();
  let make = InsertionTarget::<f64>::new;
  assert_eq!(make(0.0, 7.8e3, 0.0, &n), Err(NotPositive("radius")));
  assert_eq!(make(6.6e6, -7.8e3, 0.0, &n), Err(NotPositive("speed")));
  assert_eq!(make(6.6e6, 7.8e3, 1.6, &n), Err(OutOfRange("flight_path_angle")));
  assert_eq!(
    make(6.6e6, 7.8e3, 0.0, &[0.0; 3]), Err(NoDirection("plane_normal")));
  assert_eq!(
    InsertionTarget::at_apsis(&Planet::earth(), 6.6e6, 0.0, &n),
    Err(NotPositive("opposite_radius")));
  let make = InsertionSettings::<f64>::new;
  assert_eq!(make(0.0, 0.1, 10.0, 24, 2),
    Err(NotPositive("largest_acceleration")));
  assert_eq!(make(30.0, 0.0, 10.0, 24, 2),
    Err(NotPositive("largest_turn_rate")));
  assert_eq!(make(30.0, 0.1, 0.0, 24, 2), Err(NotPositive("freeze_time")));
  assert_eq!(make(30.0, 0.1, 10.0, 0, 2), Err(NotPositive("first_iterations")));
  assert_eq!(make(30.0, 0.1, 10.0, 24, 0), Err(NotPositive("iterations")));
}

/// Eqs. (9.6) and (9.7) are exact to first order in the turn of the thrust and
/// uniform gravity. A burn with a known steering ends somewhere; make that the
/// target, spoil the slope, and one pass has to restore it, also when the
/// thrust points far up and across the plane at once. Steeper than 60 degrees
/// the step is shortened by the ratio of the squares of the downrange
/// components, the true one over 1/4.
#[test]
fn one_pass_corrects_the_slope_in_full()
{
  let (radius, gravity) = (1.0e12, 9.0);
  let planet = Planet::new(
    gravity * radius * radius, radius, 0.0, 0.0, 0.0, gravity).unwrap();
  let (up, normal) = ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]);
  let engines = engines(6.0);
  let profile = ThrustProfile::new(&engines, 1.0e6, 1.0e9);
  let (time, duration) = (500.0, 100.0);
  let mean_time = profile.integrals(duration).mean_time();
  let settings = InsertionSettings::new(1.0e9, 1.0, 10.0, 1, 1).unwrap();
  for (high, across, left_over) in
    [(0.5, 0.4, 0.0), (-0.3, 0.6, 0.0), (0.9, 0.3, 0.6)]
  {
    let along = (1.0_f64 - high * high - across * across).sqrt();
    let steering = LinearTangent
    {
      vector: [along, across, high],
      slope: [0.0, 1.5e-5, -2.0e-5],
      reference_time: time + mean_time,
    };
    // Start beside the plane, so that the burn ends in it.
    let mut r = scale(&up, radius);
    let mut v = [2000.0, 0.0, 300.0];
    for _ in 0..2
    {
      let (end_r, end_v) = predicted_cutoff(
        &planet, &profile, &steering, time, &r, &v, duration);
      r[1] -= end_r[1] - duration * end_v[1];
      v[1] -= end_v[1];
    }
    let (end_r, end_v) = predicted_cutoff(
      &planet, &profile, &steering, time, &r, &v, duration);
    let target = InsertionTarget::new(
      norm(&end_r), norm(&end_v), (end_v[2] / norm(&end_v)).asin(), &normal)
      .unwrap();
    let error = [0.0, -1.0e-5, 3.0e-5];
    let memory = InsertionMemory
    {
      phase: InsertionPhase::Steering,
      steering: LinearTangent
      {
        slope: add(&steering.slope, &error), ..steering
      },
      cutoff_time: time + duration,
    };
    let vehicle = PointMass::in_vacuum(planet, engines);
    let (_, next) = orbit_insertion(
      &target, &settings, &engines, &planet,
      &vehicle.navigation(time, &state(&r, &v, 1.0e6)), &memory);
    assert_vector(
      &subtract(&next.steering.slope, &steering.slope),
      &scale(&error, left_over), 0.02 * norm(&error), "slope");
  }
}

/// Eq. (9.8): with an exact model the solution of one call, referred to the
/// next one, is still the solution. One pass per call then finds almost no
/// miss, where the slip of the mean time by half a period would make hundreds
/// of metres.
#[test]
fn a_solution_stays_a_solution()
{
  let planet = Planet::<f64>::earth();
  let mut burn = Burn::new(planet, after_staging(65.0, 1800.0, 28.0, 1450.0));
  burn.settings =
    InsertionSettings::new(1.0e9, 2.0 * DEGREE, 10.0, 24, 1).unwrap();
  let mut worst: f64 = 0.0;
  let mut calls = 0;
  burn.fly(|_| (engines(6.0), engines(6.0)), |_, command, memory|
  {
    if memory.phase == InsertionPhase::Steering && calls > 0
    {
      worst = worst.max(command.position_miss);
    }
    calls += 1;
  });
  assert!(calls > 280);
  assert!(worst < 0.1, "{worst}");
}

/// Eq. (9.9), in the last seconds. Two Newton steps reach the zero of the
/// energy that a bisection finds, also when the thrust turns fast. Thrust
/// almost across the flight feeds the energy too slowly to mean anything, and
/// adds no more than two freeze times.
#[test]
fn the_cutoff_is_at_the_energy_of_the_orbit()
{
  let planet = round_earth();
  let target = circular_target(&planet);
  let engines = engines(6.0);
  let vehicle = PointMass::in_vacuum(planet, engines);
  let up = [1.0, 0.0, 0.0];
  let downrange = cross(&plane_normal(), &up);
  let r = scale(&up, target.radius - 40.0);
  let v = add_scaled(
    &scale(&downrange, target.speed - 330.0), 9.0, &up);
  let now = state(&r, &v, 3.0e5);
  let call = |rise: f64, slope: f64|
  {
    let vector = add_scaled(&scale(&downrange, rise.cos()), rise.sin(), &up);
    let memory = InsertionMemory
    {
      phase: InsertionPhase::Frozen,
      steering: LinearTangent
      {
        vector, slope: scale(&up, slope), reference_time: 100.0,
      },
      cutoff_time: 108.5,
    };
    let (command, next) = orbit_insertion(
      &target, &settings(), &engines, &planet, &vehicle.navigation(100.0, &now),
      &memory);
    (command, next, memory.steering)
  };

  let profile = ThrustProfile::new(&engines, 3.0e5, 1.0e9);
  for (rise, slope) in [(0.1, -1.0e-3), (0.6, -0.05)]
  {
    let (command, next, steering) = call(rise, slope);
    assert_eq!(next.steering, steering);
    let energy = |duration: f64|
    {
      let (r, v) = predicted_cutoff(
        &planet, &profile, &steering, 100.0, &position(&now), &velocity(&now),
        duration);
      0.5 * dot(&v, &v) - planet.gravitational_parameter / norm(&r)
    };
    let (mut low, mut high) = (0.0, 20.0);
    for _ in 0..60
    {
      let middle = 0.5 * (low + high);
      let below = energy(middle)
        < -0.5 * planet.gravitational_parameter / target.radius;
      if below { low = middle } else { high = middle }
    }
    assert!(low > 5.0 && low < 7.8, "{low}");
    assert_near(command.time_to_go, low, 1.0e-4, "cut-off");
  }

  let (command, _, _) = call(89.9 * DEGREE, -1.0e-3);
  assert!(command.time_to_go > 8.5 && command.time_to_go <= 28.5);
}

/// The burn left over is three seconds and the memory says eleven. The steering
/// does not divide by three seconds; the next call, inside the freeze time,
/// finds the end from the energy.
#[test]
fn a_burn_that_turns_out_short_ends_by_its_energy()
{
  let planet = round_earth();
  let target = circular_target(&planet);
  let up = [1.0, 0.0, 0.0];
  let downrange = cross(&plane_normal(), &up);
  let vehicle = PointMass::in_vacuum(planet, engines(6.0));
  let mut now = state(
    &scale(&up, target.radius), &scale(&downrange, target.speed - 150.0),
    3.0e5);
  let mut memory = InsertionMemory
  {
    phase: InsertionPhase::Steering,
    steering: LinearTangent
    {
      vector: downrange, slope: zero_vector(), reference_time: 105.0,
    },
    cutoff_time: 111.0,
  };
  let mut time = 100.0;
  let mut phases = vec![];
  loop
  {
    let (command, next) = orbit_insertion(
      &target, &settings(), &engines(6.0), &planet,
      &vehicle.navigation(time, &now), &memory);
    memory = next;
    phases.push(next.phase);
    if !command.engine_on
    {
      break;
    }
    if phases.len() == 1
    {
      assert_eq!(command.time_to_go, 10.0);
      assert!(angle_between(&command.direction, &downrange) < 0.02);
    }
    let step = command.time_to_go.min(1.0);
    now = vehicle.advance(
      &now, step, 10, command.throttle, &command.direction,
      &command.direction_rate);
    time += step;
  }
  assert_eq!(phases[0], InsertionPhase::Steering);
  assert!(phases[1..phases.len() - 1].iter()
    .all(|phase| *phase == InsertionPhase::Frozen));
  assert_near(time, 103.0, 0.1, "the end");
  assert_near(norm(&velocity(&now)), target.speed, 0.05, "speed");
}

/// What air there still is takes `p_a A_e` off the thrust, and the throttle
/// makes up for it.
#[test]
fn the_throttle_holds_the_acceleration_against_ambient_pressure()
{
  let planet = Planet::<f64>::earth();
  let engines = engines(6.0);
  let vehicle = PointMass::in_vacuum(planet, engines);
  let settings =
    InsertionSettings::new(30.0, 2.0 * DEGREE, 10.0, 24, 2).unwrap();
  let now = after_staging(65.0, 1800.0, 28.0, 350.0);
  let mut navigation = vehicle.navigation(100.0, &now);
  navigation.ambient_pressure = 2.0e4;
  let (command, _) = orbit_insertion(
    &circular_target(&planet), &settings, &engines, &planet, &navigation,
    &InsertionMemory::start());
  assert_near(
    engines.thrust(command.throttle, 2.0e4) / 3.5e5, 30.0, 1.0e-12,
    "thrust over mass");
}

/// Engines that are off stay off, also when the clock steps back to before the
/// cut-off.
#[test]
fn a_clock_that_steps_back_does_not_light_the_engines()
{
  let planet = Planet::<f64>::earth();
  let vehicle = PointMass::in_vacuum(planet, engines(6.0));
  let now = after_staging(65.0, 1800.0, 28.0, 350.0);
  let off = InsertionMemory
  {
    phase: InsertionPhase::Finished,
    steering: InsertionMemory::start().steering,
    cutoff_time: 150.0,
  };
  let (command, memory) = orbit_insertion(
    &circular_target(&planet), &settings(), &engines(6.0), &planet,
    &vehicle.navigation(100.0, &now), &off);
  assert!(!command.engine_on);
  assert_eq!((command.time_to_go, memory), (0.0, off));
}
