//! Whole flights through `fly_phase`.

use cosmos_atmosphere::earth::us_standard_atmosphere_1976;
use cosmos_atmosphere::planet::Planet;
use cosmos_atmosphere::wind::{
  DrydenParameters, LogarithmicSurfaceLayer, OneMinusCosineGust, SurfaceLayer,
  WindProfile,
};
use cosmos_dynamics::attitude_control::{
  AttitudeCommand, BendingMode, Complex, PlanarVehicle, QuaternionFeedback,
  SecondOrderFilter, SloshMass, ENGINE_CAPACITY,
};
use cosmos_dynamics::flexible_body::{
  BeamSection, FlexibleState, MassParticle, StructuralModel,
};
use cosmos_dynamics::gimbal::{GimbalActuator, GimbalAngles};
use cosmos_numerical::linear_algebra::fixed_size::{
  identity_quaternion, norm, quaternion_from_axis_angle, subtract,
};
use cosmos_numerical::random::RandomStream;

use super::synthetic::*;
use crate::simulation::*;

fn all_numbers<const N: usize>(state: &VehicleState<f64, N>) -> Vec<f64>
{
  let motion = &state.motion;
  motion.position.iter().chain(&motion.velocity).chain(&motion.quaternion)
    .chain(&motion.angular_velocity).chain(&motion.generalized_displacement)
    .chain(&motion.generalized_velocity).copied().collect()
}

fn distance(a: &[f64], b: &[f64]) -> f64
{
  a.iter().zip(b).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

/// The complete vehicle without air, on engines that do not use propellant.
fn vehicle_on_frugal_engines() -> FlightVehicle<f64, FULL>
{
  let mut parts = complete_parts();
  parts.aerodynamics = None;
  for engine in &mut parts.engines
  {
    engine.engine = frugal_engine(1.0e6);
    // So fast that the rate limit, a kink in the motion, is never met.
    engine.actuator =
      Some(GimbalActuator::new(20.0, 0.8, 0.5, 50.0).unwrap());
  }
  FlightVehicle::new(&parts, &beam()).unwrap()
}

fn powered_start(vehicle: &FlightVehicle<f64, FULL>)
  -> VehicleState<f64, FULL>
{
  let mut motion = FlexibleState::rigid(
    [6.5e6, 1.0e5, 0.0], [100.0, 7000.0, 0.0],
    quaternion_from_axis_angle(&[0.0, 0.6, 0.8], 0.02), [0.002, 0.004, -0.006]);
  motion.generalized_displacement =
    [0.1, -0.05, 0.05, 0.1, 0.01, 0.0, 0.004, -0.002];
  let mut propellant = vehicle.full_tanks();
  propellant[0] = 1.0e5;
  propellant[1] = 3.3e4;
  let mut state = VehicleState::new(0.0, motion, propellant);
  for i in 0..3
  {
    state.chamber_pressure[i] =
      0.7 * vehicle.engines[i].engine.design_chamber_pressure;
  }
  state
}

/// Under held commands, with bending, slosh, gimbals on the move and engines
/// that throttle up, the error falls with the fourth power of the step.
#[test]
fn the_step_has_order_four_under_held_commands()
{
  let vehicle = vehicle_on_frugal_engines();
  let end = |steps: usize| {
    let mut settings = phase(0.4, steps, 0.4);
    settings.effectors.uses_engines = true;
    let mut state = powered_start(&vehicle);
    fly(
      &vehicle, &earth(), &settings, &vacuum(), &mut state,
      hold(identity_quaternion(), 1.0));
    assert!(state.gimbal[0].pitch.abs() > 1.0e-3);
    all_numbers(&state)
  };
  let reference = end(1024);
  let errors = [128, 256].map(|steps| {
    // Without the position, whose digits end at 1e-9 m.
    distance(&end(steps)[3..], &reference[3..])
  });
  let order = (errors[0] / errors[1]).log2();
  assert!((order - 4.0).abs() < 0.4, "{errors:?}");
}

/// A held command is late by half a period on average, so the sampled loop
/// approaches the continuous one with order one.
#[test]
fn sampled_control_has_order_one()
{
  let vehicle = vehicle_on_frugal_engines();
  let end = |period: f64| {
    let mut settings = phase(period, (period / 0.005).round() as usize, 0.8);
    settings.effectors.uses_engines = true;
    let mut state = powered_start(&vehicle);
    fly(
      &vehicle, &earth(), &settings, &vacuum(), &mut state,
      hold(identity_quaternion(), 1.0));
    state.motion.quaternion.to_vec()
  };
  let ends = [0.04, 0.02, 0.01, 0.005].map(end);
  let steps: Vec<f64> =
    ends.windows(2).map(|pair| distance(&pair[0], &pair[1])).collect();
  for pair in steps.windows(2)
  {
    let order = (pair[0] / pair[1]).log2();
    assert!((order - 1.0).abs() < 0.25, "{steps:?}");
  }
}

/// A beam with an end thrust below and above the thrust that makes it flutter.
/// Six shapes put the limit at 122 instead of 109.69.
#[test]
fn a_beam_flutters_above_the_critical_thrust()
{
  let growth = |thrust: f64| {
    let vehicle = super::load_tests::thrust_beam::<6>(thrust);
    let mut motion = FlexibleState::rigid(
      [7.0e6, 0.0, 0.0], [0.0; 3], identity_quaternion(), [0.0; 3]);
    motion.generalized_displacement[0] = 1.0e-4;
    let mut state = VehicleState::new(0.0, motion, vehicle.full_tanks());
    state.chamber_pressure[0] =
      vehicle.engines[0].engine.design_chamber_pressure;
    let mut history = TimeHistory::new(1);
    let mut summary = FlightSummary::new();
    let status = fly_phase(
      &vehicle, &deep_space(), &phase(0.01, 10, 1.5), &vacuum(), &mut state,
      |_, _, _| hold(identity_quaternion(), 1.0), |_, _, _| false, &mut (),
      &mut history, &mut summary, usize::MAX);
    assert_eq!(status, PhaseStatus::TimeLimit);
    let greatest = |from: usize, to: usize| {
      history.samples[from..to].iter()
        .map(|sample| {
          sample.state.motion.generalized_displacement[0].abs()
        })
        .fold(0.0, f64::max)
    };
    greatest(75, 150) / greatest(0, 75)
  };
  let below = growth(100.0);
  assert!(below < 1.5, "{below}");
  let above = growth(140.0);
  assert!(above > 100.0, "{above}");
}

/// Free slosh in powered flight swings with Wie's pole (9.3a), which the load
/// tests check for one instant.
#[test]
fn slosh_swings_at_its_pole_in_flight()
{
  let vehicle = slosh_vehicle(16.0);
  let mut propellant = vehicle.full_tanks();
  propellant[0] = 1.1e5;
  let mass = mass_properties(&vehicle, 1.0, &propellant);
  let slosh = mass.slosh[0].unwrap();
  let total = mass.integrals.mass;
  let engine = &vehicle.engines[0].engine;
  let acceleration = 2.0e6 / total;
  let rest = total - slosh.mass;
  let rest_center =
    (mass.integrals.first_moment[0] - slosh.mass * slosh.station) / rest;
  let rest_inertia = mass.integrals.inertia[1][1]
    - slosh.mass * slosh.station.powi(2) - rest * rest_center.powi(2);
  let length = slosh.mass / slosh.stiffness_per_acceleration;
  let ahead = slosh.station - rest_center;
  let frequency = (acceleration / length * (1.0 + slosh.mass / rest
    + slosh.mass * ahead * (ahead + length) / rest_inertia)).sqrt();

  let mut motion = FlexibleState::rigid(
    [7.0e6, 0.0, 0.0], [0.0; 3], identity_quaternion(), [0.0; 3]);
  motion.generalized_displacement = [1.0e-3, -2.0e-3];
  let mut state = VehicleState::new(0.0, motion, propellant);
  state.chamber_pressure[0] = engine.design_chamber_pressure;
  let summary = fly(
    &vehicle, &deep_space(), &phase(0.05, 2, 10.0), &vacuum(), &mut state,
    hold(identity_quaternion(), 1.0));
  assert_eq!(summary.slosh_held_time, 0.0);
  assert!(frequency * 10.0 > 6.0 * core::f64::consts::PI);
  let swing = (frequency * 10.0).cos();
  let [y, z] = state.motion.generalized_displacement;
  assert!((y / 1.0e-3 - swing).abs() < 1.0e-4, "{y} {swing}");
  assert!((z / -2.0e-3 - swing).abs() < 1.0e-4, "{z} {swing}");
}

/// The first bending shape with the rigid motion taken out of it, so that it is
/// a mode of the whole vehicle with its slosh mass frozen: `P_2 + c0 + c1 x`
/// in `y` with coordinate 2 and in `z` with 3.
#[derive(Clone, Copy, Debug)]
struct FreeMode
{
  shift: f64,
  tilt: f64,
}

impl VehicleShapes<f64, 4> for FreeMode
{
  fn section(&self, station: f64) -> Option<BeamSection<f64, 4>>
  {
    let ratio = 2.0 / LENGTH;
    let [value, slope, _] = legendre(2, ratio * station - 1.0);
    let mut section = BeamSection::undeformed(station);
    let displacement = value + self.shift + self.tilt * station;
    let rotation = slope * ratio + self.tilt;
    (section.lateral_y[2], section.lateral_z[3]) = (displacement, displacement);
    (section.slope_y[2], section.slope_z[3]) = (rotation, rotation);
    Some(section)
  }
}

fn vehicle_with_one_mode(shapes: &FreeMode) -> FlightVehicle<f64, 4>
{
  let mut stiffness = [[0.0; 4]; 4];
  let mut damping = [[0.0; 4]; 4];
  for i in 2..4
  {
    // EI v'' v'' l with v'' = 3 (2/l)^2.
    stiffness[i][i] = 6.0e9 * (12.0 / (LENGTH * LENGTH)).powi(2) * LENGTH;
    damping[i][i] = 1.5e-3 * stiffness[i][i];
  }
  let mut tanks = weightless_tanks();
  tanks[0] = tank(
    16.0, 1100.0, 1.0e3, 1.8e5, 10, Some(SloshCoordinates { y: 0, z: 1 }));
  let mut engine = installation([0.0; 3]);
  engine.engine = frugal_engine(2.0e6);
  FlightVehicle::new(&FlightVehicleParts
  {
    structure: tube(shapes, LENGTH, 6.0e4, 1.8),
    structural_model: StructuralModel::new(stiffness, damping).unwrap(),
    tanks,
    engines: vec![engine],
    aerodynamics: None,
    reaction_jets: None,
    sensor_station: 6.0,
    load_stations: vec![],
  }, shapes).unwrap()
}

/// The gain at which the loop with bending, slosh, actuator and sampling goes
/// unstable, from the linear model of `cosmos_dynamics`, against flights with a
/// gain eight percent lower and higher. The models share the parameters of the
/// parts and nothing else.
#[test]
fn the_attitude_loop_has_the_gain_margin_of_the_planar_model()
{
  let fill = 8.0e4;
  let plain = FreeMode { shift: 0.0, tilt: 0.0 };
  let vehicle = vehicle_with_one_mode(&plain);
  let mut propellant = vehicle.full_tanks();
  propellant[0] = fill;
  let integrals = mass_properties(&vehicle, 1.0, &propellant).integrals;
  // sum m phi = 0 and sum m x phi = 0, rotary inertia included.
  let (m, s) = (integrals.mass, integrals.first_moment[0]);
  let j = integrals.inertia[2][2];
  let (a, b) = (-integrals.translation_coupling[2][1],
    -integrals.rotation_coupling[2][2]);
  let shapes = FreeMode
  {
    shift: (a * j - b * s) / (m * j - s * s),
    tilt: (m * b - s * a) / (m * j - s * s),
  };
  let vehicle = vehicle_with_one_mode(&shapes);
  let mass = mass_properties(&vehicle, 1.0, &propellant);
  let integrals = &mass.integrals;
  assert!(integrals.translation_coupling[2][1].abs() < 1.0e-9 * m);
  assert!(integrals.rotation_coupling[2][2].abs() < 1.0e-8 * s);

  let thrust = 2.0e6;
  let acceleration = thrust / m;
  let center = s / m;
  let inertia = j - s * center;
  let slosh = mass.slosh[0].unwrap();
  let modal_mass = integrals.modal_mass[2][2];
  let stiffness = vehicle.structural_model.stiffness[2][2];
  let mode_frequency = (stiffness / modal_mass).sqrt();
  let slosh_frequency =
    (slosh.stiffness_per_acceleration / slosh.mass * acceleration).sqrt();
  let slosh_damping = slosh.viscous_damping * acceleration.powf(0.25)
    + slosh.baffle_damping * acceleration.sqrt();
  let at = |station: f64| {
    let section = shapes.section(station).unwrap();
    (section.lateral_y[2], section.slope_y[2])
  };
  let planar = PlanarVehicle::new(
    m, inertia, thrust, center,
    Some(SloshMass
    {
      mass: slosh.mass,
      station: slosh.station - center,
      natural_frequency: slosh_frequency,
      damping_ratio: slosh_damping / (2.0 * slosh.mass * slosh_frequency),
    }),
    Some(BendingMode
    {
      generalized_mass: modal_mass,
      natural_frequency: mode_frequency,
      damping_ratio: vehicle.structural_model.damping[2][2]
        / (2.0 * modal_mass * mode_frequency),
      geometric_stiffness: -acceleration * mass.geometric_stiffness[2][2],
      gimbal_displacement: at(0.0).0,
      gimbal_slope: at(0.0).1,
      slosh_displacement: at(slosh.station).0,
      slosh_slope: at(slosh.station).1,
      sensor_slope: at(6.0).1,
    })).unwrap();

  let period = 0.02;
  let (frequency, damping) = (0.6, 0.8);
  let response = planar.sensed_attitude_response();
  let (proportional, rate) = planar.attitude_gains(frequency, damping);
  let loop_gain = |w: f64| {
    let actuator = Complex { real: 400.0, imaginary: 0.0 }
      / Complex { real: 400.0 - w * w, imaginary: 2.0 * 0.8 * 20.0 * w };
    let delay = Complex
      { real: (0.5 * w * period).cos(), imaginary: -(0.5 * w * period).sin() };
    response.frequency_response(w)
      * Complex { real: proportional, imaginary: rate * w } * actuator * delay
  };
  let bending = planar.bending_frequency().unwrap();
  let crossings = cosmos_dynamics::attitude_control::phase_crossings(
    loop_gain, 0.2, 60.0, 200_000);
  // The strongest crossing near the bending mode sets the limit.
  let critical = crossings.iter()
    .filter(|crossing| (crossing.angular_frequency / bending - 1.0).abs() < 0.3)
    .map(|crossing| crossing.magnitude.recip())
    .fold(f64::INFINITY, f64::min);
  assert!(critical > 1.0 && critical < 20.0, "{critical} {crossings:?}");

  let growth = |gain: f64| {
    let mut settings = phase(period, 2, 60.0);
    settings.effectors.uses_engines = true;
    // The gains go with the square of the frequency and with their product.
    settings.controller = feedback_with(
      frequency * gain.sqrt(), damping * gain.sqrt());
    let mut motion = FlexibleState::rigid(
      [7.0e6, 0.0, 0.0], [0.0; 3],
      quaternion_from_axis_angle(&[0.0, 0.6, 0.8], 1.0e-4), [0.0; 3]);
    motion.generalized_displacement[2] = 1.0e-5;
    let mut state = VehicleState::new(0.0, motion, propellant);
    state.chamber_pressure[0] =
      vehicle.engines[0].engine.design_chamber_pressure;
    let mut history = TimeHistory::new(1);
    let mut summary = FlightSummary::new();
    fly_phase(
      &vehicle, &deep_space(), &settings, &vacuum(), &mut state,
      |_, _, _| hold(identity_quaternion(), 1.0), |_, _, _| false, &mut (),
      &mut history, &mut summary, usize::MAX);
    // The rate of the mode, so that slow slosh does not hide it.
    let greatest = |from: usize, to: usize| {
      history.samples[from..to].iter()
        .map(|sample| sample.state.motion.generalized_velocity[2].abs())
        .fold(0.0, f64::max)
    };
    greatest(2500, 3000) / greatest(1500, 2000)
  };
  let (below, above) = (growth(0.92 * critical), growth(1.08 * critical));
  assert!(below < 0.9 && above > 1.1, "{critical} {below} {above}");
}

/// Everything at once: wind with a surface layer, a gust, turbulence, filters,
/// bending, slosh, engines and flaps in the air.
fn rich_flight() -> (
  FlightVehicle<f64, FULL>, FlightEnvironment<f64>, PhaseSettings<f64>,
  FlightDispersions<f64>, VehicleState<f64, FULL>)
{
  let vehicle = complete_vehicle();
  let mut environment = earth();
  let layer = LogarithmicSurfaceLayer::new(8.0, 18.3, 0.01).unwrap();
  environment.wind = Some(
    WindProfile::new(&[1000.0, 9000.0], &[15.0, 40.0], &[4.5, 4.9]).unwrap()
      .with_surface_layer(0.0, SurfaceLayer::Logarithmic(layer)).unwrap());
  environment.gust = Some(AltitudeGust
  {
    gust: OneMinusCosineGust::new(9.0, 3000.0, 60.0, 100.0).unwrap(),
    direction: 4.7,
  });
  environment.turbulence = Some(TurbulenceModel::Uniform(
    DrydenParameters::new(&[1.7, 1.7, 1.4], &[900.0, 900.0, 800.0]).unwrap()));
  let mut settings = phase(0.05, 4, 4.0);
  settings.controller = feedback(0.8);
  for axis in 1..3
  {
    settings.controller.filters[axis][0] =
      Some(SecondOrderFilter::notch(13.0, 0.05, 0.7, 0.05).unwrap());
  }
  settings.effectors.uses_engines = true;
  settings.effectors.uses_surfaces = true;
  settings.effectors.compensates_aerodynamic_torque = true;
  let dispersions = FlightDispersions
  {
    density: 1.03,
    crossflow_drag: 1.4,
    turbulence: Some(RandomStream { seed: 7, trajectory: 3, channel: 1 }),
    ..FlightDispersions::none()
  };
  let radius = 6_378_137.0 + 2900.0;
  let motion = FlexibleState::rigid(
    [radius, 0.0, 0.0],
    [180.0, environment.planet.rotation_rate * radius, 0.0],
    identity_quaternion(), [0.0; 3]);
  let mut propellant = [0.0; TANK_CAPACITY];
  propellant[..2].copy_from_slice(&[1.2e5, 4.0e4]);
  let mut state = VehicleState::new(0.0, motion, propellant);
  for i in 0..3
  {
    state.chamber_pressure[i] = 1.0e7;
  }
  (vehicle, environment, settings, dispersions, state)
}

/// Two flights are equal to the last bit, whether they are flown at once or in
/// pieces; and turbulence, the wind and the gust are really there.
#[test]
fn a_flight_in_pieces_has_the_same_bits()
{
  let (vehicle, environment, settings, dispersions, start) = rich_flight();
  let run = |dispersions: &FlightDispersions<f64>, pieces: usize| {
    let mut state = start;
    let mut summary = FlightSummary::new();
    let mut memory = 0_usize;
    loop
    {
      let status = fly_phase(
        &vehicle, &environment, &settings, dispersions, &mut state,
        |_, _, calls: &mut usize| {
          *calls += 1;
          hold(identity_quaternion(), 1.0)
        },
        |_, _, _| false, &mut memory, &mut NoRecorder, &mut summary, pieces);
      if status != PhaseStatus::Paused
      {
        assert_eq!(status, PhaseStatus::TimeLimit);
        break;
      }
    }
    assert_eq!(memory, 80);
    (state, summary)
  };
  let whole = run(&dispersions, usize::MAX);
  assert_eq!(whole, run(&dispersions, usize::MAX));
  assert_eq!(whole, run(&dispersions, 7));
  assert_eq!(whole, run(&dispersions, 1));
  assert_eq!(whole.0.control_periods, 80);
  assert_eq!(whole.0.turbulence_draws, 1 + 320);

  let calm = run(&FlightDispersions { turbulence: None, ..dispersions }, 80);
  assert!(norm(&subtract(
    &calm.0.motion.velocity, &whole.0.motion.velocity)) > 0.05);
  // It held its attitude in all this.
  assert!((whole.0.motion.quaternion[0].abs() - 1.0).abs() < 1.0e-2);
  let summary = &whole.1;
  assert!(summary.dynamic_pressure.value > 1.0e4);
  assert!(summary.bending_moment.value > 1.0e5);
  assert!(summary.heat_load > 0.0);
  let envelope = summary.bending_moment_envelope.iter()
    .fold(0.0_f64, |m, &x| m.max(x));
  assert_eq!(envelope, summary.bending_moment.value);
}

/// The whole flight in a steady wind and in still air seen from a frame that
/// moves with the wind: same attitude, same bending, and a path that differs by
/// the drift.
#[test]
fn a_flight_in_a_steady_wind_drifts_with_it()
{
  let (vehicle, _, mut settings, _, mut start) = rich_flight();
  settings.latest_time = 1.975;
  let environment = flat_planet();
  let mut windy = environment;
  // Toward the east, +y at longitude zero, from the west.
  let west = 1.5 * core::f64::consts::PI;
  windy.wind =
    Some(WindProfile::new(&[0.0, 9.0e4], &[30.0; 2], &[west; 2]).unwrap());
  start.motion.position = [1.0e9 + 5000.0, 0.0, 0.0];
  start.motion.velocity = [180.0, 0.0, 0.0];
  let none = FlightDispersions::none();
  let command = hold(identity_quaternion(), 1.0);
  let mut in_wind = start;
  fly(&vehicle, &windy, &settings, &none, &mut in_wind, command);
  let mut moving = start;
  moving.motion.velocity[1] -= 30.0;
  fly(&vehicle, &environment, &settings, &none, &mut moving, command);
  moving.motion.velocity[1] += 30.0;
  moving.motion.position[1] += 30.0 * 2.0;
  let difference =
    distance(&all_numbers(&in_wind), &all_numbers(&moving));
  assert!(difference < 1.0e-5, "{difference}");
  // The side wind did something.
  assert!(in_wind.motion.velocity[1].abs() > 0.05);
}

/// A uniform free beam pushed sideways at its end: `F x (1 - x/l)^2`.
#[test]
fn the_bending_moment_of_a_beam_pushed_at_its_end()
{
  let mut engine = installation([0.0; 3]);
  engine.engine = frugal_engine(1.0e6);
  engine.actuator = None;
  engine.fixed_angles = GimbalAngles { pitch: 0.0, yaw: 0.1 };
  let count = 32;
  let vehicle = FlightVehicle::<f64, 0>::new(&FlightVehicleParts
  {
    structure: tube_of(400, LENGTH, 5.0e4),
    structural_model: StructuralModel::new([], []).unwrap(),
    tanks: weightless_tanks(),
    engines: vec![engine],
    aerodynamics: None,
    reaction_jets: None,
    sensor_station: 0.0,
    load_stations: (0..count)
      .map(|k| LENGTH * k as f64 / (count - 1) as f64).collect(),
  }, &RigidShapes).unwrap();
  let mut state = VehicleState::new(0.0, FlexibleState::rigid(
    [7.0e6, 0.0, 0.0], [0.0; 3], identity_quaternion(), [0.0; 3]),
    vehicle.full_tanks());
  state.chamber_pressure[0] = vehicle.engines[0].engine.design_chamber_pressure;
  let summary = fly(
    &vehicle, &earth(), &phase(0.01, 1, 0.01), &vacuum(), &mut state,
    hold(identity_quaternion(), 1.0));
  let force = 1.0e6 * 0.1_f64.sin();
  let largest = 4.0 * force * LENGTH / 27.0;
  for k in 0..count
  {
    let x = k as f64 / (count - 1) as f64;
    let exact = force * LENGTH * x * (1.0 - x) * (1.0 - x);
    let found = summary.bending_moment_envelope[k];
    // Half the rotary inertia of one interval is at the station itself: an
    // error of F h^3/(2 l^2).
    assert!((found - exact).abs() < 1.3e-4 * largest, "{k} {found} {exact}");
  }
  // The nearest station to l/3 has 0.08 percent less.
  assert!((summary.bending_moment.value / largest - 1.0).abs() < 1.0e-3);
  let distance = (summary.bending_moment_station - LENGTH / 3.0).abs();
  assert!(distance < LENGTH / 31.0);
}

/// A free uniform tube that spins at p and cones at q. Euler's equations give
/// `r' = (I_x/I_t - 1) p q`, so with `mu` the mass per length, `k` the radius
/// of gyration of a section and `s` the distance from the middle a length
/// feels the force `-mu p q (I_x/I_t) s` and the couple
/// `-mu k^2 p q (I_x/I_t - 2)`. The moment of what is ahead of `s` is their
/// integral. It vanishes at both ends.
#[test]
fn the_bending_moment_of_a_free_tumbling_tube()
{
  let (mass, gyration, count, pieces) = (5.0e4, 1.8, 31, 1200);
  let structure = (0..pieces).flat_map(|k| {
    BeamSection::undeformed(LENGTH * (k as f64 + 0.5) / pieces as f64)
      .ring_of_particles::<4>(mass / pieces as f64, gyration).unwrap()
  }).collect();
  let vehicle = FlightVehicle::<f64, 0>::new(&FlightVehicleParts
  {
    structure,
    structural_model: StructuralModel::new([], []).unwrap(),
    tanks: weightless_tanks(),
    engines: vec![],
    aerodynamics: None,
    reaction_jets: None,
    sensor_station: 0.0,
    load_stations: (0..count)
      .map(|k| LENGTH * k as f64 / (count - 1) as f64).collect(),
  }, &RigidShapes).unwrap();
  let (p, q) = (0.3, 0.2);
  for omega in [[p, q, 0.0], [p, 0.0, -q]]
  {
    let mut state = VehicleState::new(0.0, FlexibleState::rigid(
      [7.0e6, 0.0, 0.0], [0.0; 3], identity_quaternion(), omega),
      vehicle.full_tanks());
    let summary = fly(
      &vehicle, &deep_space(), &phase(0.01, 1, 0.01), &vacuum(), &mut state,
      hold(identity_quaternion(), 0.0));
    let density = mass / LENGTH;
    let half = 0.5 * LENGTH;
    let ratio = 2.0 * gyration * gyration
      / (LENGTH * LENGTH / 12.0 + gyration * gyration);
    let exact = |s: f64| density * p * q
      * (ratio * ((half.powi(3) - s.powi(3)) / 3.0
          - 0.5 * s * (half * half - s * s))
        + gyration * gyration * (ratio - 2.0) * (half - s));
    let largest = (0..count).fold(0.0_f64, |m, k| {
      m.max(exact(LENGTH * k as f64 / (count - 1) as f64 - half).abs())
    });
    assert!(largest > 1.5e3);
    for k in 0..count
    {
      let s = LENGTH * k as f64 / (count - 1) as f64 - half;
      let found = summary.bending_moment_envelope[k];
      // The couple of half an interval sits at the station itself.
      let interval = if k + 1 < count { 0.5 * LENGTH / (count - 1) as f64 }
        else { 0.0 };
      let ahead = exact(s)
        - density * p * q * gyration * gyration * (ratio - 2.0) * interval;
      assert!(
        (found - ahead.abs()).abs() < 0.01 * largest, "{k} {found} {ahead}");
    }
  }
}

/// Without couples at the tail the moment there is zero, because the inertia
/// of all that is ahead balances all loads on it. A load left out or counted
/// twice would show.
fn moment_at_the_tail<const N: usize>(
  parts: &FlightVehicleParts<f64, N>,
  shapes: &impl VehicleShapes<f64, N>,
  propellant: [f64; TANK_CAPACITY],
  dispersions: &FlightDispersions<f64>) -> f64
{
  let (_, environment, mut settings, _, start) = rich_flight();
  settings.latest_time = 1.975;
  let mut parts = parts.clone();
  parts.engines[2].gimbal_point = [0.0; 3];
  parts.load_stations =
    (0..31).map(|k| LENGTH * k as f64 / 30.0).collect();
  let vehicle = FlightVehicle::new(&parts, shapes).unwrap();
  let motion = &start.motion;
  let mut state = VehicleState::new(
    0.0, FlexibleState::rigid(
      motion.position, motion.velocity, motion.quaternion, [0.0; 3]),
    propellant);
  for i in 0..3
  {
    state.chamber_pressure[i] =
      vehicle.engines[i].engine.design_chamber_pressure;
  }
  let summary = fly(
    &vehicle, &environment, &settings, dispersions, &mut state,
    hold(quaternion_from_axis_angle(&[0.0, 0.6, 0.8], 0.05), 1.0));
  assert!(summary.bending_moment.value > 3.0e4);
  summary.bending_moment_envelope[0] / summary.bending_moment.value
}

#[test]
fn no_bending_moment_is_left_at_the_tail()
{
  let (_, _, _, dispersions, start) = rich_flight();
  let mut parts = complete_parts();
  let full = moment_at_the_tail(
    &parts, &beam(), start.propellant, &dispersions);
  for engine in &mut parts.engines
  {
    engine.engine = frugal_engine(1.0e6);
  }
  let still = moment_at_the_tail(
    &parts, &beam(), start.propellant, &dispersions);
  let mut little = start.propellant;
  little[..2].copy_from_slice(&[2.1e3, 1.1e3]);
  let light = moment_at_the_tail(&parts, &beam(), little, &dispersions);
  let rigid = FlightVehicleParts::<f64, 4>
  {
    structure: tube(&RigidShapes, LENGTH, DRY_MASS, 1.8),
    structural_model:
      StructuralModel::new([[0.0; 4]; 4], [[0.0; 4]; 4]).unwrap(),
    tanks: parts.tanks.clone(),
    engines: parts.engines.clone(),
    aerodynamics: parts.aerodynamics.clone(),
    reaction_jets: None,
    sensor_station: 28.0,
    load_stations: vec![],
  };
  let rigid = moment_at_the_tail(
    &rigid, &RigidShapes, start.propellant, &dispersions);
  // The shapes between the stations, and in the first and the last the forces
  // of drain and exhaust, are what is left.
  assert!(rigid < 5.0e-4 && light < 5.0e-3, "{rigid} {light}");
  assert!(still < 5.0e-3 && full < 5.0e-3, "{still} {full}");
}

/// A vehicle with 200 t of liquid that vibrates and sloshes in empty space. No
/// load acts on it from outside, so its ends feel no moment, however large the
/// moment between them is. What is left at the tail comes from the shapes of
/// the structure, taken at the stations only: it falls as the square of their
/// distance.
#[test]
fn a_vibrating_vehicle_has_free_ends()
{
  let fine = free_end_moment(30);
  assert!(fine < 0.03, "{fine}");
  let ratio = free_end_moment(20) / fine;
  assert!((ratio - 1.5 * 1.5).abs() < 0.15, "{ratio}");
}

/// The moment at the tail over the greatest one, for a number of intervals.
fn free_end_moment(intervals: usize) -> f64
{
  let mut parts = complete_parts();
  // Many rings in every interval, so that their places in it do not matter.
  parts.structure = beam().structure(DRY_MASS, 1.8, 200);
  // One station behind the last mass, which has all of the vehicle ahead.
  parts.load_stations = core::iter::once(-1.0).chain((0..=intervals)
    .map(|k| LENGTH * k as f64 / intervals as f64)).collect();
  let vehicle = FlightVehicle::new(&parts, &beam()).unwrap();
  let mut motion = FlexibleState::<f64, FULL>::rigid(
    [2.0e7, 0.0, 0.0], [0.0; 3], identity_quaternion(), [0.02, -0.03, 0.05]);
  motion.generalized_displacement =
    [0.1, -0.2, 0.15, 0.1, 0.01, -0.02, 0.01, 0.01];
  motion.generalized_velocity =
    [0.2, 0.1, -0.3, 0.2, 0.1, 0.2, -0.1, 0.3];
  let mut propellant = vehicle.full_tanks();
  propellant[0] = 1.5e5;
  propellant[1] = 4.5e4;
  let mut state = VehicleState::new(0.0, motion, propellant);
  let summary = fly(
    &vehicle, &deep_space(), &phase(0.001, 1, 0.001), &vacuum(), &mut state,
    hold(identity_quaternion(), 0.0));
  let moments = &summary.bending_moment_envelope;
  assert!(summary.bending_moment.value > 1.0e6);
  assert_eq!(moments[intervals + 1], 0.0);
  moments[0] / summary.bending_moment.value
}

/// Equal rings at the middles of equal pieces.
fn tube_of(count: usize, length: f64, mass: f64)
  -> Vec<MassParticle<f64, 0>>
{
  (0..count).flat_map(|k| {
    BeamSection::undeformed(length * (k as f64 + 0.5) / count as f64)
      .ring_of_particles::<4>(mass / count as f64, 1.0e-3).unwrap()
  }).collect()
}

/// An engine that fails at a given time stops at the next command, the others
/// take over the attitude, and the thrust is a third less.
#[test]
fn an_engine_fails_at_its_time()
{
  let vehicle = vehicle_on_frugal_engines();
  let mut settings = phase(0.1, 10, 12.0);
  settings.effectors.uses_engines = true;
  let mut dispersions = vacuum();
  dispersions.engine_failures[2] =
    Some(EngineFailure { engine: 0, time: 1.05 });
  let mut state = powered_start(&vehicle);
  let mut history = TimeHistory::new(1);
  let mut summary = FlightSummary::new();
  let status = fly_phase(
    &vehicle, &deep_space(), &settings, &dispersions, &mut state,
    |_, _, _| hold(identity_quaternion(), 1.0), |_, _, _| false, &mut (),
    &mut history, &mut summary, usize::MAX);
  assert_eq!(status, PhaseStatus::TimeLimit);
  assert!(!history.samples[10].state.engine_is_lost[0]);
  let failed = &history.samples[11];
  assert!(failed.state.engine_is_lost[0]);
  assert_eq!(failed.state.chamber_pressure[0], 0.0);
  let last = history.samples.last().unwrap();
  assert!((last.thrust[0] / 2.0e6 - 1.0).abs() < 0.01, "{:?}", last.thrust);
  let error = 2.0 * norm(&[last.navigation.quaternion[1],
    last.navigation.quaternion[2], last.navigation.quaternion[3]]);
  assert!(error < 0.05, "{error}");
}

/// Engines stop when a tank has less than another step's worth above what it
/// cannot give, and do not start again.
#[test]
fn engines_stop_when_a_tank_is_dry()
{
  let vehicle = complete_vehicle();
  let mut settings = phase(0.1, 5, 6.0);
  settings.effectors.uses_engines = true;
  let mut state = powered_start(&vehicle);
  state.propellant[1] = 1.4e3;
  let summary = fly(
    &vehicle, &earth(), &settings, &vacuum(), &mut state,
    hold(identity_quaternion(), 1.0));
  assert_eq!(state.tank_is_dry[..3], [false, true, false]);
  assert_eq!(state.chamber_pressure[..3], [0.0; 3]);
  let left = state.propellant[1] - 1.0e3;
  assert!(left >= 0.0 && left < 0.02 * 78.0 * 3.2, "{left}");
  assert!(summary.propellant_used > 1.0e3);
  assert!(summary.slosh_held_time > 3.0 && summary.slosh_held_time < 6.0);
}

/// Jets turn a coasting vehicle to its command and keep it there.
#[test]
fn jets_hold_an_attitude_in_a_coast()
{
  let vehicle = complete_vehicle();
  let mut settings = phase(0.1, 10, 40.0);
  settings.controller = feedback_with(0.3, 1.0);
  settings.effectors.uses_jets = true;
  let mut motion = FlexibleState::rigid(
    [7.0e6, 0.0, 0.0], [0.0; 3],
    quaternion_from_axis_angle(&[0.48, 0.6, 0.64], 0.1), [0.0; 3]);
  motion.generalized_displacement[0] = 0.1;
  let mut state = VehicleState::new(0.0, motion, vehicle.dry_tanks());
  let summary = fly(
    &vehicle, &deep_space(), &settings, &vacuum(), &mut state,
    hold(identity_quaternion(), 0.0));
  assert!(summary.jet_impulse > 0.0);
  // Below a fifth of the period the valves stay shut, which leaves the angle
  // 0.2 T/(I omega^2) on each axis.
  let integrals =
    mass_properties(&vehicle, 1.0, &state.propellant).integrals;
  let center = integrals.first_moment[0] / integrals.mass;
  let lateral = integrals.inertia[1][1] - center * center * integrals.mass;
  let inertia = [integrals.inertia[0][0], lateral, lateral];
  for (i, torque) in [2.0e3, 2.0e4, 2.0e4].into_iter().enumerate()
  {
    let dead = 0.2 * torque / (inertia[i] * 0.3 * 0.3);
    let error = 2.0 * state.motion.quaternion[1 + i].abs();
    assert!(error < 1.05 * dead && dead < 0.05, "{i} {error} {dead}");
  }
}

/// Every reason to stop, by the input that causes it. None of them steps.
#[test]
fn every_status_has_its_cause()
{
  let (vehicle, environment, settings, dispersions, start) = rich_flight();
  let command = hold(identity_quaternion(), 1.0);
  let fly_with = |vehicle: &FlightVehicle<f64, FULL>,
    settings: &PhaseSettings<f64>,
    dispersions: &FlightDispersions<f64>,
    start: &VehicleState<f64, FULL>,
    command: FlightCommand<f64>,
    ends: bool| {
    let mut state = *start;
    let status = fly_phase(
      vehicle, &environment, settings, dispersions, &mut state,
      |_, _, _| command, |_, _, _| ends, &mut (), &mut NoRecorder,
      &mut FlightSummary::new(), 1);
    (status, state.time - start.time)
  };
  let usual = |command, ends| {
    fly_with(&vehicle, &settings, &dispersions, &start, command, ends)
  };
  assert_eq!(usual(command, true), (PhaseStatus::Ended, 0.0));
  assert_eq!(usual(command, false).0, PhaseStatus::Paused);
  let mut late = start;
  late.time = 4.0;
  assert_eq!(
    fly_with(&vehicle, &settings, &dispersions, &late, command, false),
    (PhaseStatus::TimeLimit, 0.0));

  let mut broken = command;
  broken.throttle[2] = f64::NAN;
  assert_eq!(usual(broken, false), (PhaseStatus::CommandNotFinite, 0.0));
  let mut broken = command;
  broken.attitude.quaternion = [0.0; 4];
  assert_eq!(usual(broken, false), (PhaseStatus::CommandNotFinite, 0.0));

  let mut lost = start;
  lost.motion.velocity[1] = f64::NAN;
  // The end condition is not asked about a vehicle that is nowhere.
  assert_eq!(
    fly_with(&vehicle, &settings, &dispersions, &lost, command, true),
    (PhaseStatus::NavigationNotFinite, 0.0));

  let mut without_mass = vehicle.clone();
  without_mass.structure_integrals.modal_mass = [[0.0; FULL]; FULL];
  for tank in &mut without_mass.tanks
  {
    for knot in &mut tank.knots
    {
      knot.integrals.modal_mass = [[0.0; FULL]; FULL];
    }
  }
  assert_eq!(
    fly_with(&without_mass, &settings, &dispersions, &start, command, false),
    (PhaseStatus::SingularMassMatrix, 0.0));

  // Ten thousand times too long a step for the bending of the vehicle.
  let mut coarse = settings;
  coarse.control_period = 500.0;
  coarse.steps_per_period = 1;
  coarse.latest_time = 1.0e9;
  coarse.controller.filters = [[None; FILTER_CAPACITY]; 3];
  let mut state = start;
  let mut last = PhaseStatus::Paused;
  for _ in 0..200
  {
    last = fly_phase(
      &vehicle, &environment, &coarse, &dispersions, &mut state,
      |_, _, _| command, |_, _, _| false, &mut (), &mut NoRecorder,
      &mut FlightSummary::new(), 1);
    if last != PhaseStatus::Paused
    {
      break;
    }
  }
  assert!(
    matches!(last, PhaseStatus::StateNotFinite
      | PhaseStatus::NavigationNotFinite | PhaseStatus::SingularMassMatrix),
    "{last:?}");

  for mass in [1.9e3, 1.9e5, f64::NAN]
  {
    let mut wrong = start;
    wrong.propellant[0] = mass;
    assert_eq!(
      fly_with(&vehicle, &settings, &dispersions, &wrong, command, true),
      (PhaseStatus::InvalidSettings, 0.0));
  }

  type Change = fn(&mut PhaseSettings<f64>, &mut FlightDispersions<f64>);
  let changes: [Change; 10] = [
    |settings, _| settings.latest_time = f64::NAN,
    |settings, _| settings.steps_per_period = 0,
    |settings, _| settings.control_period = 0.0,
    // The filters are made for another period.
    |settings, _| settings.control_period = 0.1,
    |settings, _| settings.effectors.neutral_deflection[5] = f64::NAN,
    |_, dispersions| dispersions.density = -0.1,
    |_, dispersions| dispersions.dry_mass = 0.0,
    |_, dispersions| dispersions.specific_impulse = f64::NAN,
    |_, dispersions| dispersions.crossflow_drag = f64::INFINITY,
    |_, dispersions| dispersions.engine_failures[0] =
      Some(EngineFailure { engine: 3, time: 0.0 }),
  ];
  for change in changes
  {
    let (mut settings, mut dispersions) = (settings, dispersions);
    change(&mut settings, &mut dispersions);
    assert_eq!(
      fly_with(&vehicle, &settings, &dispersions, &start, command, true),
      (PhaseStatus::InvalidSettings, 0.0));
  }
}

/// Guidance sees the errors of navigation, the vehicle does not.
#[test]
fn navigation_errors_reach_guidance_only()
{
  let (vehicle, environment, settings, mut dispersions, start) = rich_flight();
  let look = |dispersions: &FlightDispersions<f64>| {
    let mut history = TimeHistory::new(1);
    fly_phase(
      &vehicle, &environment, &settings, dispersions, &mut start.clone(),
      |_, _, _| hold(identity_quaternion(), 1.0), |_, _, _| false, &mut (),
      &mut history, &mut FlightSummary::new(), 1);
    history.samples[0]
  };
  let truth = look(&dispersions);
  dispersions.navigation_errors = NavigationErrors
  {
    position: [30.0, -20.0, 10.0],
    velocity: [0.3, 0.1, -0.2],
    attitude: [0.0, 1.0e-3, 0.0],
    angular_velocity: [1.0e-4, 0.0, 0.0],
  };
  let wrong = look(&dispersions);
  assert_eq!(truth.position, wrong.position);
  assert_eq!(truth.navigation.position, truth.position);
  let shift = subtract(&wrong.navigation.position, &wrong.position);
  assert!(norm(&subtract(&shift, &[30.0, -20.0, 10.0])) < 1.0e-8);
  let turn = wrong.navigation.quaternion[2] - truth.navigation.quaternion[2];
  assert!((turn - 0.5e-3).abs() < 1.0e-8);
  let rate = wrong.navigation.angular_velocity[0]
    - truth.navigation.angular_velocity[0];
  assert!((rate - 1.0e-4).abs() < 1.0e-15);
}

/// Anything legal: from inside the ground to far out, at up to 12 km/s and 5
/// rad/s, bent, with liquid against the walls and any factor. Nothing panics,
/// and a flight that goes on has finite numbers.
#[test]
fn odd_starts_end_with_a_status()
{
  let (vehicle, environment, mut settings, _, _) = rich_flight();
  settings.effectors.uses_jets = true;
  let stream = RandomStream { seed: 11, trajectory: 0, channel: 0 };
  let mut went_on = 0;
  for case in 0..150
  {
    let draw = |k: u32| stream.uniforms::<f64>(case, k)[0];
    let between = |k, low: f64, high: f64| low + (high - low) * draw(k);
    let altitude = -500.0 + 10.0_f64.powf(between(0, 0.0, 6.5));
    let axis = [between(1, -1.0, 1.0), between(2, -1.0, 1.0), 0.6];
    let axis = axis.map(|x| x / norm(&axis));
    let mut motion = FlexibleState::<f64, FULL>::rigid(
      [6_378_137.0 + altitude, 0.0, 0.0],
      core::array::from_fn(|i| between(3 + i as u32, -7.0e3, 7.0e3)),
      quaternion_from_axis_angle(&axis, between(6, 0.0, 6.0)),
      core::array::from_fn(|i| between(7 + i as u32, -3.0, 3.0)));
    for i in 0..FULL
    {
      motion.generalized_displacement[i] = between(10 + i as u32, -0.3, 0.3);
      motion.generalized_velocity[i] = between(20 + i as u32, -1.0, 1.0);
    }
    let mut propellant = [0.0; TANK_CAPACITY];
    propellant[0] = between(30, 2.0e3, 1.8e5);
    propellant[1] = between(31, 1.0e3, 6.0e4);
    let mut state = VehicleState::new(0.0, motion, propellant);
    for i in 0..3
    {
      state.chamber_pressure[i] = between(32 + i as u32, 0.0, 1.0e7);
    }
    let dispersions = FlightDispersions
    {
      density: between(40, 0.0, 3.0),
      wind: between(41, 0.0, 3.0),
      thrust: between(42, 0.1, 2.0),
      specific_impulse: between(43, 0.5, 1.5),
      dry_mass: between(44, 0.5, 2.0),
      aerodynamic_force: between(45, 0.0, 2.0),
      crossflow_drag: between(46, 0.0, 3.0),
      turbulence: Some(stream),
      ..FlightDispersions::none()
    };
    let status = fly_phase(
      &vehicle, &environment, &settings, &dispersions, &mut state,
      |_, _, _| hold(identity_quaternion(), draw(50) * 1.5), |_, _, _| false,
      &mut (), &mut NoRecorder, &mut FlightSummary::new(), 3);
    if status == PhaseStatus::Paused
    {
      went_on += 1;
      assert!(all_numbers(&state).iter().all(|x| x.is_finite()), "{case}");
      assert!(state.gimbal.iter().all(|g| g.pitch.abs() <= 0.151));
    }
    else
    {
      // Torn apart: at several km/s in dense air the shapes run away, and a
      // mass matrix with displacements of 1e100 m is singular in 53 bits.
      assert!(altitude < 2.0e4 && norm(&motion.velocity) > 2.5e3, "{case}");
      assert!(
        matches!(status, PhaseStatus::StateNotFinite
          | PhaseStatus::NavigationNotFinite
          | PhaseStatus::SingularMassMatrix), "{case} {status:?}");
    }
  }
  assert!(went_on > 60 && went_on < 150, "{went_on}");
}

/// The same code in single precision, near the origin of a small world.
#[test]
fn single_precision_flies_too()
{
  let particle = |x: f32, y: f32| {
    let section = BeamSection::<f32, 0>::undeformed(x);
    MassParticle::new(25.0, &section.point(y, 0.5)).unwrap()
  };
  let vehicle = FlightVehicle::<f32, 0>::new(&FlightVehicleParts
  {
    structure: vec![
      particle(0.0, 1.0), particle(0.0, -1.0), particle(4.0, 1.0),
      particle(4.0, -1.0)],
    structural_model: StructuralModel::new([], []).unwrap(),
    tanks: vec![],
    engines: vec![],
    aerodynamics: None,
    reaction_jets: None,
    sensor_station: 0.0,
    load_stations: vec![0.0, 2.0, 4.0],
  }, &RigidShapes).unwrap();
  let environment = FlightEnvironment::calm(
    Planet::new(9.8e6, 1.0e3, 0.0, 0.0, 0.0, 9.8).unwrap(),
    us_standard_atmosphere_1976());
  let settings = PhaseSettings
  {
    control_period: 0.0625_f32,
    steps_per_period: 1,
    controller: AttitudeController::without_filters(QuaternionFeedback::new(
      [1.0; 3], [0.8; 3], [1.0; 3], [1.0; 3]).unwrap()),
    effectors: EffectorSettings
    {
      uses_engines: false,
      uses_surfaces: false,
      uses_jets: false,
      neutral_deflection: [0.0; SURFACE_CAPACITY],
      compensates_aerodynamic_torque: false,
    },
    feed: FeedSelection::Main,
    latest_time: 1.0,
  };
  let dispersions =
    FlightDispersions { density: 0.0, ..FlightDispersions::none() };
  let mut state = VehicleState::new(0.0, FlexibleState::rigid(
    [1.1e3, 0.0, 0.0], [0.0; 3], identity_quaternion(), [0.0; 3]),
    [0.0; TANK_CAPACITY]);
  let status = fly_phase(
    &vehicle, &environment, &settings, &dispersions, &mut state,
    |_, _, _: &mut ()| FlightCommand
    {
      attitude: AttitudeCommand::hold(identity_quaternion()),
      throttle: [0.0; ENGINE_CAPACITY],
    },
    |_, _, _| false, &mut (), &mut NoRecorder, &mut FlightSummary::new(),
    usize::MAX);
  assert_eq!(status, PhaseStatus::TimeLimit);
  // 9.8e6/1102^2 = 8.07 m/s^2, falling a few metres.
  let speed = state.motion.velocity[0];
  assert!((speed + 8.1).abs() < 0.05, "{speed}");
}
