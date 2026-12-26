use super::point_mass::{position, state, velocity, Climb, PointMass, State};
use super::{
  angle_between, assert_near, assert_vector, rotation_about, site, turned,
  DEGREE,
};
use crate::guidance::ascent::{
  atmospheric_ascent, AscentCommand, AscentGuidanceError, AscentMemory,
  AscentPhase, AscentProgram, LoadLimits, PitchProgram,
};
use crate::guidance::engine_capability::EngineCapability;
use cosmos_atmosphere::earth::us_standard_atmosphere_1976;
use cosmos_atmosphere::planet::{
  east_north_up, geodetic_position, gravitational_acceleration,
  surface_frame_velocity, Planet,
};
use cosmos_numerical::interpolation::fixed_table::FixedTable;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, add_scaled, cross, dot, norm, rotation_matrix, scale, subtract,
  transpose, zero_vector, Vector3,
};
use std::f64::consts::PI;

const GRAVITY: f64 = 9.81;

/// A sphere so large that it is flat: gravity falls by 2e-7 of itself over 100
/// km of height and turns by 1e-7 rad over 100 km of distance.
fn flat_planet() -> Planet<f64>
{
  let radius = 1.0e12;
  Planet::new(GRAVITY * radius * radius, radius, 0.0, 0.0, 0.0, GRAVITY)
    .unwrap()
}

/// Limits that never act.
fn no_limits() -> LoadLimits<f64>
{
  LoadLimits::new(1.0e9, 1.0, 1.0e9, 1.0e-6).unwrap()
}

/// 33 engines in vacuum. Round numbers.
fn booster_engines() -> EngineCapability<f64>
{
  EngineCapability::new(8.5e7, 45.0, 2.5e4, 0.4, 1.0).unwrap()
}

/// Engines without propellant flow worth mentioning: thrust over weight stays
/// at `ratio` for a mass of 1000 kg.
fn constant_thrust_over_weight(ratio: f64) -> EngineCapability<f64>
{
  EngineCapability::new(ratio * 1.0e3 * GRAVITY, 0.0, 1.0e-9, 1.0, 1.0)
    .unwrap()
}

fn gravity_turn(speed: f64, kick: f64, rate: f64, limits: LoadLimits<f64>)
  -> AscentProgram<f64>
{
  AscentProgram::new(
    100.0 * DEGREE, speed, rate, PitchProgram::GravityTurn { kick_angle: kick },
    limits).unwrap()
}

/// Up and downrange for the azimuth of `gravity_turn`.
fn launch_plane(planet: &Planet<f64>, r: &Vector3<f64>)
  -> (Vector3<f64>, Vector3<f64>)
{
  let [east, north, up] = east_north_up(&geodetic_position(planet, r));
  let azimuth = 100.0 * DEGREE;
  (up, add_scaled(&scale(&north, azimuth.cos()), azimuth.sin(), &east))
}

/// Eq. (5.5), Wie Eqs. (4.9) and (4.10): a vehicle that never tips over.
#[test]
fn a_vertical_flight_matches_its_closed_form()
{
  let planet = flat_planet();
  let vehicle = PointMass::in_vacuum(planet, booster_engines());
  let r = [planet.equatorial_radius, 0.0, 0.0];
  let mut climb = Climb
  {
    vehicle: &vehicle,
    program: gravity_turn(1.0e9, 0.1, 0.1, no_limits()),
    state: state(&r, &zero_vector(), 5.0e6),
    time: 0.0,
    memory: AscentMemory::on_the_pad(0.0),
  };
  climb.run(0.5, 2, |navigation, _, memory|
  {
    assert_eq!(memory.phase, AscentPhase::VerticalRise);
    navigation.time >= 120.0
  });
  let (c, t) = (8.5e7 / 2.5e4, 120.0);
  let ratio: f64 = 5.0e6 / (5.0e6 - 2.5e4 * t);
  let speed = c * ratio.ln() - GRAVITY * t;
  let height =
    c * t * (1.0 - ratio.ln() / (ratio - 1.0)) - 0.5 * GRAVITY * t * t;
  assert_near(climb.state[3], speed, 2.0e-4, "speed");
  assert_near(
    climb.state[0] - planet.equatorial_radius, height, 0.02, "height");
  assert_eq!(climb.state[4], 0.0);
}

/// Eqs. (5.6) to (5.8): speed, time, height and distance of a turn with
/// constant thrust over weight, all as functions of `z = tan(psi / 2)`.
#[test]
fn a_gravity_turn_matches_its_closed_form()
{
  let planet = flat_planet();
  for n in [1.15_f64, 1.4, 2.0]
  {
    let vehicle =
      PointMass::in_vacuum(planet, constant_thrust_over_weight(n));
    let (z0, z1) = ((5.0 * DEGREE / 2.0).tan(), (65.0 * DEGREE / 2.0).tan());
    let start_speed = 120.0;
    let c = start_speed / (z0.powf(n - 1.0) * (1.0 + z0 * z0));
    let time = |z: f64| c / GRAVITY
      * (z.powf(n - 1.0) / (n - 1.0) + z.powf(n + 1.0) / (n + 1.0));
    let height = |z: f64| c * c / GRAVITY
      * (z.powf(2.0 * n - 2.0) / (2.0 * n - 2.0)
        - z.powf(2.0 * n + 2.0) / (2.0 * n + 2.0));
    let distance = |z: f64| 2.0 * c * c / GRAVITY
      * (z.powf(2.0 * n - 1.0) / (2.0 * n - 1.0)
        + z.powf(2.0 * n + 1.0) / (2.0 * n + 1.0));

    let r = [planet.equatorial_radius, 0.0, 0.0];
    let (up, downrange) = launch_plane(&planet, &r);
    let angle = 5.0 * DEGREE;
    let direction =
      add_scaled(&scale(&up, angle.cos()), angle.sin(), &downrange);
    let duration = time(z1) - time(z0);
    let fly = |calls: usize|
    {
      let mut climb = Climb
      {
        vehicle: &vehicle,
        program: gravity_turn(50.0, angle, 1.0, no_limits()),
        state: state(&r, &scale(&direction, start_speed), 1.0e3),
        time: 0.0,
        memory: AscentMemory
        {
          phase: AscentPhase::GravityTurn, direction, time: 0.0,
        },
      };
      let mut call = 0;
      climb.run(duration / calls as f64, 1, |_, _, _|
      {
        call += 1;
        call > calls
      });
      climb.state
    };
    let speed = c * z1.powf(n - 1.0) * (1.0 + z1 * z1);
    let end = fly(4000);
    let v = velocity(&end);
    let along = duration * speed;
    assert_near(norm(&v), speed, 1.0e-6 * speed, "speed");
    assert_near(angle_between(&v, &up), 65.0 * DEGREE, 1.0e-6, "angle");
    let moved = subtract(&position(&end), &r);
    assert_near(
      dot(&moved, &up), height(z1) - height(z0), 1.0e-6 * along, "height");
    assert_near(
      dot(&moved, &downrange), distance(z1) - distance(z0), 1.0e-6 * along,
      "distance");
    assert_near(
      dot(&moved, &cross(&up, &downrange)), 0.0, 1.0e-9 * along, "plane");

    // What is left comes from the direction carried on with its rate between
    // two calls: an error of the second order in the period.
    let error = |calls: usize| (norm(&velocity(&fly(calls))) - speed).abs();
    let order = (error(300) / error(600)).log2();
    assert!((order - 2.0).abs() < 0.1, "observed order {order}");
  }
}

/// Eq. (5.9): with the thrust tilted at once, the velocity lines up with it
/// after v0 / g, whatever the thrust and the angle. Drag makes it earlier, a
/// wind that blows downrange later by w / (g tan(kick)).
#[test]
fn the_velocity_meets_the_tilted_thrust_after_v0_over_g()
{
  let planet = flat_planet();
  let r = [planet.equatorial_radius, 0.0, 0.0];
  let (_, downrange) = launch_plane(&planet, &r);
  let period = 0.01;
  let turning_time = |ratio: f64, kick: f64, density: f64, wind: f64|
  {
    let mut vehicle =
      PointMass::in_vacuum(planet, constant_thrust_over_weight(ratio));
    vehicle.drag_area = 0.3;
    vehicle.air = Box::new(move |_| (density, 0.0));
    vehicle.wind = scale(&downrange, wind);
    let mut climb = Climb
    {
      vehicle: &vehicle,
      // Fast enough to tilt within one call.
      program: gravity_turn(80.0, kick, 1.0e3, no_limits()),
      state: state(&r, &[80.0, 0.0, 0.0], 1.0e3),
      time: 0.0,
      memory: AscentMemory::on_the_pad(-period),
    };
    climb.run(period, 1, |_, _, memory|
      memory.phase == AscentPhase::GravityTurn);
    climb.time
  };
  for ratio in [1.2, 1.6, 2.5]
  {
    for kick in [0.5 * DEGREE, 4.0 * DEGREE, 30.0 * DEGREE]
    {
      let time = turning_time(ratio, kick, 0.0, 0.0);
      assert_near(time, 80.0 / GRAVITY, 1.01 * period, "time to line up");
      assert!(turning_time(ratio, kick, 1.2, 0.0) < time - 5.0 * period);
      let later = 0.4 / (GRAVITY * kick.tan());
      assert_near(
        turning_time(ratio, kick, 0.0, 0.4), 80.0 / GRAVITY + later,
        1.01 * period, "in a wind");
    }
  }
}

/// The whole ascent of a first stage in the standard atmosphere over the
/// rotating Earth.
fn first_stage(vehicle: &PointMass) -> Climb<'_>
{
  let r = site(&vehicle.planet, 26.0, 40.0);
  Climb
  {
    vehicle,
    program: gravity_turn(
      60.0, 4.0 * DEGREE, 1.0 * DEGREE,
      LoadLimits::new(3.5e4, 5.0e3, 30.0, 0.05).unwrap()),
    state: state(&r, &surface_frame_velocity(&vehicle.planet, &r), 5.0e6),
    time: 0.0,
    memory: AscentMemory::on_the_pad(0.0),
  }
}

fn booster() -> PointMass
{
  let air = us_standard_atmosphere_1976::<f64>();
  PointMass
  {
    planet: Planet::earth(),
    engines: booster_engines(),
    drag_area: 35.0,
    air: Box::new(move |altitude|
    {
      let now = air.state_at_altitude(altitude);
      (now.density, now.pressure)
    }),
    wind: [0.0; 3],
  }
}

/// What section 5.4 and 6 promise, along the whole ascent: the phases in order,
/// a bounded turning rate, no angle of attack in the turn, and both limits
/// held.
#[test]
fn the_ascent_keeps_its_limits_from_the_pad_to_burnout()
{
  let vehicle = booster();
  let mut climb = first_stage(&vehicle);
  let period = 0.1;
  let mut phases = vec![AscentPhase::VerticalRise];
  let mut last: Option<Vector3<f64>> = None;
  let (mut largest_pressure, mut largest_acceleration) = (0.0_f64, 0.0_f64);
  let (mut least_throttle, mut largest_angle) = (1.0_f64, 0.0_f64);
  climb.run(period, 4, |navigation, command, memory|
  {
    if *phases.last().unwrap() != memory.phase
    {
      phases.push(memory.phase);
    }
    if let Some(last) = last
    {
      let turned = angle_between(&last, &command.direction);
      assert!(turned <= 1.0 * DEGREE * period * (1.0 + 1.0e-9), "{turned}");
    }
    last = Some(command.direction);
    assert!(norm(&command.direction_rate) <= 1.0 * DEGREE * (1.0 + 1.0e-12));
    if memory.phase == AscentPhase::GravityTurn
    {
      largest_angle = largest_angle.max(
        angle_between(&command.direction, &navigation.air_relative_velocity));
    }
    let throttle = command.throttle.throttle;
    largest_pressure = largest_pressure.max(navigation.dynamic_pressure);
    largest_acceleration = largest_acceleration.max(
      vehicle.engines.thrust(throttle, navigation.ambient_pressure)
        / navigation.mass);
    least_throttle = least_throttle.min(throttle);
    navigation.mass <= 1.6e6
  });
  assert_eq!(phases, [AscentPhase::VerticalRise, AscentPhase::PitchOver,
    AscentPhase::GravityTurn]);
  assert!(largest_pressure < 3.5e4 && largest_pressure > 3.0e4,
    "{largest_pressure}");
  assert!(largest_acceleration <= 30.0 * (1.0 + 1.0e-12));
  assert!(largest_acceleration > 29.9, "{largest_acceleration}");
  assert!(least_throttle < 0.8, "the pressure ruled: {least_throttle}");
  // Where the turn starts, the thrust is the kick angle away from the vertical
  // and the velocity has just passed it.
  assert!(largest_angle < 0.01 * DEGREE, "{}", largest_angle / DEGREE);
}

/// Eq. (5.3) against the change of the command from call to call, in a turn
/// over the rotating Earth. With the two `Omega x v` of the Coriolis
/// acceleration the rate would be off by `|Omega x direction|`, 1000 times the
/// tolerance.
#[test]
fn the_rate_of_the_command_is_the_derivative_of_its_direction()
{
  // No air, so that nothing but gravity turns the path.
  let vehicle = PointMass::in_vacuum(Planet::earth(), booster_engines());
  let mut climb = first_stage(&vehicle);
  let period = 0.05;
  let mut last: Vec<(Vector3<f64>, Vector3<f64>)> = Vec::new();
  let mut compared = 0;
  let mut least_error_with_coriolis = f64::INFINITY;
  climb.run(period, 1, |navigation, command, memory|
  {
    if memory.phase == AscentPhase::GravityTurn
    {
      last.push((command.direction, command.direction_rate));
      if last.len() > 200
      {
        let k = last.len() - 2;
        let difference = scale(
          &subtract(&last[k + 1].0, &last[k - 1].0), 0.5 / period);
        let error = norm(&subtract(&difference, &last[k].1));
        assert!(error < 2.0e-8, "{error}");
        let extra = surface_frame_velocity(&vehicle.planet, &last[k].0);
        least_error_with_coriolis = least_error_with_coriolis.min(
          norm(&add(&subtract(&last[k].1, &extra),
            &scale(&difference, -1.0))));
        compared += 1;
      }
    }
    navigation.time >= 120.0
  });
  assert!(compared > 1000);
  assert!(least_error_with_coriolis > 2.0e-5, "{least_error_with_coriolis}");
}

/// A turn of 110 s with drag, J2, rotation and falling mass against SciPy
/// 1.18.1, `solve_ivp` with DOP853 at a relative tolerance of 1e-12, with the
/// thrust along the air-relative velocity at every instant, an altitude from
/// its own root search and the density `1.225 exp(-h / 7200 m)`, pressure
/// `101325 exp(-h / 7200 m)`. Start: 26 N, 0.3 rad E, 1000 m, 100 m/s at 3
/// degrees from the vertical toward azimuth 100 degrees, 4.6e6 kg.
#[test]
fn a_gravity_turn_matches_an_independent_integration()
{
  let planet = Planet::<f64>::earth();
  let vehicle = PointMass
  {
    planet,
    engines: booster_engines(),
    drag_area: 30.0,
    air: Box::new(|altitude|
    {
      let thinner = (-altitude / 7200.0).exp();
      (1.225 * thinner, 101_325.0 * thinner)
    }),
    wind: [0.0; 3],
  };
  let mut geodetic = geodetic_position(&planet, &site(&planet, 26.0, 0.0));
  geodetic.longitude = 0.3;
  geodetic.altitude = 1000.0;
  let r = cosmos_atmosphere::planet::position_from_geodetic(&planet, &geodetic);
  let (up, downrange) = launch_plane(&planet, &r);
  let tilt = 3.0 * DEGREE;
  let direction = add_scaled(&scale(&up, tilt.cos()), tilt.sin(), &downrange);
  let v = add(
    &scale(&direction, 100.0), &surface_frame_velocity(&planet, &r));
  let errors = |period: f64|
  {
    let mut climb = Climb
    {
      vehicle: &vehicle,
      program: gravity_turn(50.0, tilt, 1.0, no_limits()),
      state: state(&r, &v, 4.6e6),
      time: 0.0,
      memory: AscentMemory
      {
        phase: AscentPhase::GravityTurn, direction, time: 0.0,
      },
    };
    climb.run(period, 1, |navigation, _, _| navigation.time >= 110.0 - 1.0e-9);
    assert_near(climb.state[6], 1.85e6, 1.0e-6, "mass");
    let position_error = subtract(
      &position(&climb.state),
      &[5_534_748.8616, 1_798_110.0823, 2_812_003.9698]);
    let velocity_error = subtract(
      &velocity(&climb.state), &[1274.506850, 1891.431210, 657.767961]);
    (norm(&position_error), norm(&velocity_error))
  };
  // Over 90 km of climb. The direction is carried on linearly between two
  // calls, so the error falls with the square of the period.
  let (coarse, half) = (errors(0.1), errors(0.05));
  assert_near(coarse.0 / half.0, 4.0, 0.1, "second order in the period");
  let fine = errors(0.0125);
  assert!(fine.0 < 2.0e-3, "position off by {} m", fine.0);
  assert!(fine.1 < 5.0e-5, "velocity off by {} m/s", fine.1);
}

/// A table replaces the turn: the thrust stands at the tabulated angle from the
/// vertical, in the launch plane.
#[test]
fn a_pitch_table_is_followed()
{
  let vehicle = booster();
  let mut climb = first_stage(&vehicle);
  let table = FixedTable::new(
    &[60.0, 200.0, 800.0, 1800.0],
    &[0.0, 8.0 * DEGREE, 40.0 * DEGREE, 62.0 * DEGREE]).unwrap();
  climb.program.pitch = PitchProgram::Table(table);
  let mut followed = 0;
  climb.run(0.1, 4, |navigation, command, memory|
  {
    let speed = norm(&navigation.air_relative_velocity);
    if speed >= 60.0
    {
      assert_eq!(memory.phase, AscentPhase::PitchTable);
      let (up, downrange) = launch_plane(&vehicle.planet, &navigation.position);
      let angle = angle_between(&command.direction, &up);
      assert_near(angle, table.value(speed), 1.0e-12, "angle from the table");
      assert!(dot(&command.direction, &downrange) >= -1.0e-15);
      assert_near(
        dot(&command.direction, &cross(&up, &downrange)), 0.0, 1.0e-14,
        "plane");
      followed += 1;
    }
    speed > 1700.0
  });
  assert!(followed > 500);
}

fn one_call(
  vehicle: &PointMass,
  program: &AscentProgram<f64>,
  state: &State,
  time: f64,
  memory: &AscentMemory<f64>)
  -> (AscentCommand<f64>, AscentMemory<f64>)
{
  atmospheric_ascent(
    program, &vehicle.engines, &vehicle.planet,
    &vehicle.navigation(time, state), memory)
}

/// On the pad the velocity relative to the air is zero. The vehicle stands on
/// the plumb line, turns with the Earth, and the shield faces downrange.
#[test]
fn on_the_pad_the_command_is_the_vertical()
{
  let vehicle = booster();
  let climb = first_stage(&vehicle);
  let (command, memory) = one_call(
    &vehicle, &climb.program, &climb.state, 0.0, &climb.memory);
  let (up, downrange) = launch_plane(&vehicle.planet, &position(&climb.state));
  assert_eq!(memory.phase, AscentPhase::VerticalRise);
  assert_eq!(command.direction, up);
  assert_eq!(command.throttle.throttle, 1.0);
  let axes = transpose(&rotation_matrix(&command.attitude.quaternion));
  assert_vector(&axes[0], &up, 1.0e-15, "nose");
  assert_vector(&axes[2], &downrange, 1.0e-15, "shield");
  // The angular velocity of the Earth, less its part along the nose, which is
  // free: the shield keeps to the launch plane of the instant.
  let spin = [0.0, 0.0, vehicle.planet.rotation_rate];
  for i in 1..3
  {
    assert_near(
      command.attitude.angular_velocity[i], dot(&spin, &axes[i]), 1.0e-19,
      "angular velocity");
  }

  // The turn without a velocity: the last direction stands.
  let direction = scale(&add(&up, &downrange), 0.5_f64.sqrt());
  let turning = AscentMemory
  {
    phase: AscentPhase::GravityTurn, direction, time: 0.0,
  };
  let (command, _) =
    one_call(&vehicle, &climb.program, &climb.state, 1.0, &turning);
  assert_vector(&command.direction, &direction, 1.0e-15, "direction");
  assert_vector(&command.direction_rate, &zero_vector(), 1.0e-15, "rate");
}

/// A gravity turn that is exactly vertical stays so on a planet at rest, going
/// up and coming down.
#[test]
fn a_vertical_velocity_stays_vertical()
{
  let vehicle =
    PointMass::in_vacuum(flat_planet(), constant_thrust_over_weight(1.5));
  let r = [vehicle.planet.equatorial_radius, 0.0, 0.0];
  let program = gravity_turn(50.0, 0.05, 0.02, no_limits());
  for sign in [1.0, -1.0]
  {
    let up = [sign, 0.0, 0.0];
    let memory = AscentMemory
    {
      phase: AscentPhase::GravityTurn, direction: up, time: 0.0,
    };
    let (command, _) = one_call(
      &vehicle, &program, &state(&r, &scale(&up, 300.0), 1.0e3), 0.1, &memory);
    assert_eq!(command.direction, up);
    assert_eq!(command.direction_rate, zero_vector());
    let axes = transpose(&rotation_matrix(&command.attitude.quaternion));
    let (_, downrange) = launch_plane(&vehicle.planet, &r);
    assert_vector(&axes[2], &scale(&downrange, sign), 1.0e-15, "shield");
  }
}

/// When the velocity turns away at once, the command follows at its rate, by
/// the short way, and says so in the angular velocity.
#[test]
fn a_jump_of_the_velocity_is_followed_at_the_largest_rate()
{
  let vehicle = booster();
  let r = site(&vehicle.planet, 26.0, 40.0);
  let program = gravity_turn(50.0, 0.05, 0.02, no_limits());
  let (up, downrange) = launch_plane(&vehicle.planet, &r);
  let ground = surface_frame_velocity(&vehicle.planet, &r);
  let across = add(&up, &scale(&cross(&up, &downrange), 0.4));
  let v = add(&ground, &scale(&across, 200.0));
  let mut memory = AscentMemory
  {
    phase: AscentPhase::GravityTurn, direction: up, time: 0.0,
  };
  let wanted = angle_between(&across, &up);
  let mut angle = 0.0;
  let mut slowed = false;
  for n in 1..=40
  {
    let (command, next) = one_call(
      &vehicle, &program, &state(&r, &v, 3.0e6), 0.5 * n as f64, &memory);
    let expected = (0.02 * 0.5 * n as f64).min(wanted);
    angle = angle_between(&command.direction, &up);
    assert_near(angle, expected, 1.0e-14, "angle turned");
    if expected < wanted
    {
      let still_left = angle_between(&command.direction, &across);
      assert_near(still_left, wanted - expected, 1.0e-14, "short way");
      // Eq. (5.11): slower in the last stretch, to stop at the target.
      let rate = ((wanted - expected) / 0.5).min(0.02);
      assert_near(norm(&command.direction_rate), rate, 1.0e-13, "rate");
      slowed |= rate < 0.02;
      let next_direction =
        add_scaled(&command.direction, 0.5, &command.direction_rate);
      assert!(angle_between(&next_direction, &across) <= still_left);
      let [_, pitch, yaw] = command.attitude.angular_velocity;
      assert_near(pitch.hypot(yaw), rate, 1.0e-13, "angular velocity");
    }
    memory = next;
  }
  assert_near(angle, wanted, 1.0e-15, "arrived");
  assert!(slowed);
}

/// Nothing depends on the longitude: a problem turned about the spin axis gives
/// the turned command. Gravity and the atmosphere have no other symmetry.
#[test]
fn a_turned_inertial_frame_turns_the_command()
{
  let vehicle = booster();
  let mut climb = first_stage(&vehicle);
  let turn = rotation_about(&[0.0, 0.0, 1.0], 2.1);
  climb.run(0.1, 4, |navigation, _, _| navigation.time >= 47.0);
  let before = climb.memory;
  let (command, memory) = one_call(
    &vehicle, &climb.program, &climb.state, 47.1, &before);
  let other = state(
    &turned(&turn, &position(&climb.state)),
    &turned(&turn, &velocity(&climb.state)), climb.state[6]);
  let (turned_command, turned_memory) = one_call(
    &vehicle, &climb.program, &other, 47.1,
    &AscentMemory { direction: turned(&turn, &before.direction), ..before });
  assert_eq!(memory.phase, turned_memory.phase);
  assert_vector(
    &turned_command.direction, &turned(&turn, &command.direction), 1.0e-14,
    "direction");
  assert_vector(
    &turned_command.direction_rate, &turned(&turn, &command.direction_rate),
    1.0e-15, "rate");
  assert_vector(
    &turned_command.attitude.angular_velocity,
    &command.attitude.angular_velocity, 1.0e-15, "body components");
  assert_near(turned_command.throttle.throttle, command.throttle.throttle,
    1.0e-9, "throttle");
}

#[test]
fn refuses_a_program_that_cannot_be_flown()
{
  use AscentGuidanceError::{NotPositive, OutOfRange};
  let make = |azimuth, speed, rate, pitch|
    AscentProgram::<f64>::new(azimuth, speed, rate, pitch, no_limits());
  let kick = |kick_angle| PitchProgram::GravityTurn { kick_angle };
  assert!(make(1.7, 60.0, 0.02, kick(0.07)).is_ok());
  assert_eq!(make(f64::NAN, 60.0, 0.02, kick(0.07)),
    Err(OutOfRange("downrange_azimuth")));
  assert_eq!(make(1.7, 0.0, 0.02, kick(0.07)),
    Err(NotPositive("pitch_over_speed")));
  assert_eq!(make(1.7, 60.0, -0.02, kick(0.07)),
    Err(NotPositive("largest_turn_rate")));
  for angle in [0.0, -0.1, 0.5 * PI, f64::NAN]
  {
    assert_eq!(make(1.7, 60.0, 0.02, kick(angle)),
      Err(OutOfRange("kick_angle")));
  }
  let table = FixedTable::new(&[60.0, 90.0], &[0.0, 3.2]).unwrap();
  assert_eq!(make(1.7, 60.0, 0.02, PitchProgram::Table(table)),
    Err(OutOfRange("pitch table")));
}

/// The gravity that the turn uses is that of the planet, J2 included: its
/// direction differs from the plumb line by up to 0.0017 rad.
#[test]
fn the_turn_uses_the_whole_gravity()
{
  let vehicle = booster();
  let r = site(&vehicle.planet, 45.0, 0.0);
  let (up, downrange) = launch_plane(&vehicle.planet, &r);
  let direction = scale(&add(&up, &downrange), 0.5_f64.sqrt());
  let v = add(
    &scale(&direction, 500.0), &surface_frame_velocity(&vehicle.planet, &r));
  let memory = AscentMemory
  {
    phase: AscentPhase::GravityTurn, direction, time: 0.0,
  };
  let program = gravity_turn(50.0, 0.05, 0.1, no_limits());
  let (command, _) =
    one_call(&vehicle, &program, &state(&r, &v, 3.0e6), 0.1, &memory);
  let spin = [0.0, 0.0, vehicle.planet.rotation_rate];
  let acceleration = subtract(
    &gravitational_acceleration(&vehicle.planet, &r), &cross(&spin, &v));
  let across = add_scaled(
    &acceleration, -dot(&acceleration, &direction), &direction);
  assert_vector(
    &command.direction_rate, &scale(&across, 1.0 / 500.0), 1.0e-15, "rate");
}

/// One call on the Earth, for a velocity relative to the ground with components
/// up, downrange and along the normal, and a last command at 10 s that stood at
/// an angle from the vertical. Returns these three directions too.
fn from_memory(
  program: &AscentProgram<f64>,
  velocity: [f64; 3],
  time: f64,
  phase: AscentPhase,
  angle: f64)
  -> ([Vector3<f64>; 3], AscentCommand<f64>, AscentMemory<f64>)
{
  let vehicle = booster();
  let r = site(&vehicle.planet, 26.0, 40.0);
  let (up, downrange) = launch_plane(&vehicle.planet, &r);
  let normal = cross(&up, &downrange);
  let mut v = surface_frame_velocity(&vehicle.planet, &r);
  for (part, axis) in velocity.iter().zip([&up, &downrange, &normal])
  {
    v = add_scaled(&v, *part, axis);
  }
  let direction =
    add_scaled(&scale(&up, angle.cos()), angle.sin(), &downrange);
  let memory = AscentMemory { phase, direction, time: 10.0 };
  let (command, next) =
    one_call(&vehicle, program, &state(&r, &v, 3.0e6), time, &memory);
  ([up, downrange, normal], command, next)
}

/// The tilted thrust of the pitch-over is fixed to the ground, so in inertial
/// components it turns with the Earth.
#[test]
fn a_held_pitch_over_turns_with_the_ground()
{
  let program = gravity_turn(50.0, 0.1, 0.02, no_limits());
  let (_, command, memory) =
    from_memory(&program, [100.0, 0.0, 0.0], 11.0, AscentPhase::PitchOver, 0.1);
  assert_eq!(memory.phase, AscentPhase::PitchOver);
  let spin = [0.0, 0.0, Planet::<f64>::earth().rotation_rate];
  assert_vector(
    &command.direction_rate, &cross(&spin, &command.direction), 1.0e-18,
    "rate");
}

/// The end of the pitch-over is an angle in the launch plane. A cross wind
/// makes the velocity longer and does not delay it.
#[test]
fn a_cross_wind_does_not_delay_the_gravity_turn()
{
  let kick = 5.0 * DEGREE;
  let program = gravity_turn(50.0, kick, 0.02, no_limits());
  for (degrees, phase) in
    [(4.9, AscentPhase::PitchOver), (5.1, AscentPhase::GravityTurn)]
  {
    let angle: f64 = degrees * DEGREE;
    let v = [100.0 * angle.cos(), 100.0 * angle.sin(), 80.0];
    let (_, _, memory) =
      from_memory(&program, v, 11.0, AscentPhase::PitchOver, kick);
    assert_eq!(memory.phase, phase, "{degrees}");
  }
}

/// The command of a table goes on at the rate it had over the last period, and
/// a slow gravity turn, which gravity would turn at 0.4 rad/s, at the largest
/// rate.
#[test]
fn the_rates_of_a_table_and_of_a_slow_turn()
{
  let table = PitchProgram::Table(
    FixedTable::new(&[100.0, 200.0], &[0.0, 0.2]).unwrap());
  let program =
    AscentProgram::new(100.0 * DEGREE, 50.0, 0.02, table, no_limits()).unwrap();
  let ([up, downrange, _], command, _) = from_memory(
    &program, [160.0, 0.0, 0.0], 12.0, AscentPhase::PitchTable, 0.1);
  let along =
    add_scaled(&scale(&up, -0.12_f64.sin()), 0.12_f64.cos(), &downrange);
  assert_vector(&command.direction_rate, &scale(&along, 0.01), 1.0e-15, "rate");

  let program = gravity_turn(10.0, 0.05, 0.02, no_limits());
  let ([up, downrange, _], command, _) = from_memory(
    &program, [10.0, 300.0_f64.sqrt(), 0.0], 11.0, AscentPhase::GravityTurn,
    60.0 * DEGREE);
  let along = add_scaled(
    &scale(&up, -(60.0 * DEGREE).sin()), (60.0 * DEGREE).cos(), &downrange);
  assert_near(norm(&command.direction_rate), 0.02, 1.0e-16, "largest rate");
  assert!(angle_between(&command.direction_rate, &along) < 1.0e-3);
}

/// A clock that runs backward turns nothing backward.
#[test]
fn a_time_before_the_last_call_keeps_the_direction()
{
  let program = gravity_turn(10.0, 0.05, 0.02, no_limits());
  let ([up, downrange, _], command, _) = from_memory(
    &program, [100.0, 100.0, 0.0], 9.0, AscentPhase::GravityTurn, 0.3);
  let last = add_scaled(&scale(&up, 0.3_f64.cos()), 0.3_f64.sin(), &downrange);
  assert_vector(&command.direction, &last, 1.0e-15, "direction");
  assert_eq!(command.direction_rate, zero_vector());
}
