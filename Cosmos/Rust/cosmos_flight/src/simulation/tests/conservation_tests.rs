//! What a flight must keep, and what it must give up at a known rate.

use cosmos_dynamics::flexible_body::{
  angular_momentum, kinetic_energy, linear_momentum, FlexibleState,
};
use cosmos_dynamics::rigid_body;
use cosmos_numerical::linear_algebra::fixed_size::{
  identity_quaternion, norm, quaternion_from_axis_angle, rotation_matrix,
  scale, subtract,
};

use super::synthetic::*;
use crate::simulation::*;

const COAST: [f64; 4] = [1.0, 0.0, 0.0, 0.0];

fn tumbling<const N: usize>(displacement: f64) -> FlexibleState<f64, N>
{
  let mut motion = FlexibleState::rigid(
    [50.0, -20.0, 10.0], [3.0, -2.0, 1.0],
    quaternion_from_axis_angle(&[0.6, 0.0, 0.8], 0.4), [0.3, -0.2, 0.25]);
  for i in 0..N
  {
    let sign = if i % 2 == 0 { 1.0 } else { -0.7 };
    motion.generalized_displacement[i] = sign * displacement;
    motion.generalized_velocity[i] = -0.8 * sign * displacement;
  }
  motion
}

/// Tumbling in empty space with liquid that is held in its tanks: the springs
/// and dampers are inside the vehicle, so both momenta stay.
#[test]
fn a_coast_keeps_both_momenta()
{
  let vehicle = complete_vehicle();
  let mut propellant = [0.0; TANK_CAPACITY];
  propellant[..2].copy_from_slice(&[9.0e4, 2.0e4]);
  let integrals = mass_properties(&vehicle, 1.0, &propellant).integrals;
  let changes = |steps: usize| {
    let mut state = VehicleState::new(0.0, tumbling::<FULL>(0.05), propellant);
    let momentum = linear_momentum(&integrals, &state.motion);
    let spin = angular_momentum(&integrals, &state.motion);
    let summary = fly(
      &vehicle, &deep_space(), &phase(0.1, steps, 10.0), &vacuum(), &mut state,
      hold(COAST, 0.0));
    assert!((summary.slosh_held_time - 10.0).abs() < 1.0e-9);
    assert_eq!(summary.propellant_used, 0.0);
    [
      norm(&subtract(
        &linear_momentum(&integrals, &state.motion), &momentum))
        / norm(&momentum),
      norm(&subtract(&angular_momentum(&integrals, &state.motion), &spin))
        / norm(&spin),
    ]
  };
  // Neither is linear in the state, so they carry the error of the step.
  let (coarse, fine) = (changes(10), changes(20));
  for k in 0..2
  {
    assert!(coarse[k] < 1.0e-6, "{coarse:?}");
    assert!(fine[k] < coarse[k] / 14.0, "{coarse:?} {fine:?}");
  }
}

/// Without liquid and without structural damping the energy stays as well, up
/// to the error of the integration, which falls by 2^5 with half the step: RK4
/// loses energy at fifth order.
#[test]
fn an_undamped_coast_keeps_its_energy()
{
  let beam = PolynomialBeam { length: LENGTH, first: 0, shapes: 2 };
  let vehicle = FlightVehicle::<f64, 4>::new(&FlightVehicleParts
  {
    structure: beam.structure(DRY_MASS, 1.8, 12),
    structural_model: beam.structural_model(3.0e8, 0.0),
    tanks: vec![],
    engines: vec![],
    aerodynamics: None,
    reaction_jets: None,
    sensor_station: 0.0,
    load_stations: vec![],
  }, &beam).unwrap();
  let energy = |state: &VehicleState<f64, 4>| {
    kinetic_energy(&vehicle.structure_integrals, &state.motion)
      + vehicle.structural_model.strain_energy(&state.motion)
  };
  let loss = |steps: usize| {
    let mut state =
      VehicleState::new(0.0, tumbling::<4>(0.4), [0.0; TANK_CAPACITY]);
    let before = energy(&state);
    fly(
      &vehicle, &deep_space(), &phase(0.1, steps, 10.0), &vacuum(), &mut state,
      hold(COAST, 0.0));
    (energy(&state) / before - 1.0).abs()
  };
  let (coarse, fine) = (loss(10), loss(20));
  assert!(coarse < 1.0e-2 && fine < 4.0e-4, "{coarse} {fine}");
  let order = (coarse / fine).log2();
  assert!((order - 5.0).abs() < 0.4, "{order}");
}

/// One engine on the axis, no shapes, no slosh.
fn rocket() -> FlightVehicle<f64, 0>
{
  let mut tanks = complete_parts().tanks;
  for tank in &mut tanks
  {
    tank.slosh = None;
  }
  FlightVehicle::new(&FlightVehicleParts
  {
    structure: tube(&RigidShapes, LENGTH, DRY_MASS, 1.8),
    structural_model:
      cosmos_dynamics::flexible_body::StructuralModel::new([], []).unwrap(),
    tanks,
    engines: vec![installation([0.0; 3])],
    aerodynamics: None,
    reaction_jets: None,
    sensor_station: 0.0,
    load_stations: vec![],
  }, &RigidShapes).unwrap()
}

/// Straight up in a vacuum over flat ground: Sutton (4-20) and its integral.
/// The step freezes the mass at its middle. That costs the relative error
/// `(mdot h/m)^2 / 12` in speed. In height it costs `h^2/12` times the change
/// of the acceleration, less the integral of the lost speed. With a coarse
/// step they are what is left.
#[test]
fn the_rocket_equation_with_gravity()
{
  let vehicle = rocket();
  let engine = &vehicle.engines[0].engine;
  let flow = engine.design_chamber_pressure * engine.throat_area
    / engine.characteristic_velocity;
  let exhaust_velocity =
    engine.vacuum_thrust_coefficient * engine.characteristic_velocity;
  let mut propellant = [0.0; TANK_CAPACITY];
  propellant[..2].copy_from_slice(&[6.0e4, 2.1e4]);
  let start = 1.0e9;
  let duration = 160.0;
  let error = |period: f64| {
    let mut state = VehicleState::new(0.0, FlexibleState::rigid(
      [start, 0.0, 0.0], [0.0; 3], identity_quaternion(), [0.0; 3]),
      propellant);
    state.chamber_pressure[0] = engine.design_chamber_pressure;
    let full = DRY_MASS + 8.1e4;
    let summary = fly(
      &vehicle, &flat_planet(), &phase(period, 1, duration), &vacuum(),
      &mut state, hold(identity_quaternion(), 1.0));
    let ratio = full / (full - flow * duration);
    assert!((summary.propellant_used / (flow * duration) - 1.0).abs() < 1e-12);
    let gain = exhaust_velocity * ratio.ln() - 9.8 * duration;
    let height = exhaust_velocity * duration
      * (1.0 - ratio.ln() / (ratio - 1.0)) - 4.9 * duration * duration;
    let climbed = state.motion.position[0] - start;
    (state.motion.velocity[0] - gain, climbed - height, ratio)
  };
  let (fine, height, ratio) = error(0.1);
  // Gravity falls by 2 h/r, at 12 km by 2.4e-5: less than 0.04 m/s and 3 m.
  assert!(fine > 0.0 && fine < 0.04, "{fine}");
  assert!(height > 0.0 && height < 3.0, "{height}");
  let (coarse, coarse_height, _) = error(8.0);
  let last = (DRY_MASS + 8.1e4) / ratio;
  let expected = -exhaust_velocity * (8.0 * flow).powi(2) / 24.0
    * (last.powi(-2) - (DRY_MASS + 8.1e4).powi(-2));
  assert!(
    ((coarse - fine) / expected - 1.0).abs() < 0.03,
    "{} {expected}", coarse - fine);
  let thrust = exhaust_velocity * flow;
  let full = DRY_MASS + 8.1e4;
  let expected = 64.0 / 24.0 * thrust
    * (1.0 / last - 1.0 / full + flow * duration / (full * full));
  assert!(
    ((coarse_height - height) / expected - 1.0).abs() < 0.03,
    "{} {expected}", coarse_height - height);
}

/// The flow follows the chamber pressure through its lag, and what leaves the
/// tanks is its integral, split by the mixture ratio.
#[test]
fn the_propellant_used_is_the_integral_of_the_flow()
{
  let vehicle = rocket();
  let engine = &vehicle.engines[0].engine;
  let mut propellant = [0.0; TANK_CAPACITY];
  propellant[..2].copy_from_slice(&[6.0e4, 2.1e4]);
  let mut state = VehicleState::new(0.0, FlexibleState::rigid(
    [1.0e9, 0.0, 0.0], [0.0; 3], identity_quaternion(), [0.0; 3]), propellant);
  state.chamber_pressure[0] = 0.3 * engine.design_chamber_pressure;
  let summary = fly(
    &vehicle, &flat_planet(), &phase(0.1, 20, 2.0),
    &FlightDispersions { thrust: 1.02, specific_impulse: 0.97, ..vacuum() },
    &mut state, hold(identity_quaternion(), 0.8));
  let time_constant = engine.throttle_time_constant;
  let seconds = 0.8 * 2.0
    + (0.3 - 0.8) * time_constant * (1.0 - (-2.0 / time_constant).exp());
  let expected = 1.02 / 0.97 * seconds * engine.design_chamber_pressure
    * engine.throat_area / engine.characteristic_velocity;
  assert!((summary.propellant_used / expected - 1.0).abs() < 1.0e-9);
  let oxidizer = 6.0e4 - state.propellant[0];
  let fuel = 2.1e4 - state.propellant[1];
  assert!((oxidizer / fuel - 3.0).abs() < 1.0e-9);
}

/// A vehicle that hardly bends flies like a rigid body of the same mass
/// properties under the same thrust, and the difference goes with the inverse
/// of the stiffness.
#[test]
fn a_stiff_vehicle_is_a_rigid_body()
{
  let beam = PolynomialBeam { length: LENGTH, first: 0, shapes: 2 };
  let make = |stiffness: f64| {
    let mut engine = installation([0.0; 3]);
    engine.engine = frugal_engine(1.0e6);
    engine.actuator = None;
    engine.fixed_angles =
      cosmos_dynamics::gimbal::GimbalAngles { pitch: 0.02, yaw: -0.03 };
    FlightVehicle::<f64, 4>::new(&FlightVehicleParts
    {
      structure: beam.structure(DRY_MASS, 1.8, 12),
      structural_model: beam.structural_model(stiffness, 2.0e-4),
      tanks: weightless_tanks(),
      engines: vec![engine],
      aerodynamics: None,
      reaction_jets: None,
      sensor_station: 0.0,
      load_stations: vec![],
    }, &beam).unwrap()
  };
  let vehicle = make(1.0e12);
  let integrals = &vehicle.structure_integrals;
  let center = integrals.first_moment[0] / integrals.mass;
  let steiner = integrals.mass * center * center;
  let mut inertia = integrals.inertia;
  inertia[1][1] -= steiner;
  inertia[2][2] -= steiner;
  let model = rigid_body::Model::new(integrals.mass, inertia).unwrap();
  let direction = cosmos_dynamics::gimbal::thrust_direction(
    &vehicle.engines[0].fixed_angles);
  let force = scale(&direction, 1.0e6);
  let wrench = rigid_body::Wrench
  {
    force_body: force,
    torque_body: [0.0, center * force[2], -center * force[1]],
    force_inertial: [0.0; 3],
  };
  let duration = 2.0;
  let start = [1.0e6 + 100.0, 0.0, 0.0];
  let omega = [0.2, 0.01, -0.02];
  let rigid = rigid_body::State
  {
    position: [start[0] + center, 0.0, 0.0],
    // Of the centre of mass: omega x (center, 0, 0).
    velocity: [0.0, omega[2] * center, -omega[1] * center],
    quaternion: identity_quaternion(),
    angular_velocity_body: omega,
  };
  let rigid =
    model.propagate_classical_4(&rigid, &wrench, 1.0e-3, 2000).unwrap();
  let difference = |vehicle: &FlightVehicle<f64, 4>| {
    let mut state = VehicleState::new(0.0, FlexibleState::rigid(
      start, [0.0; 3], identity_quaternion(), omega), vehicle.full_tanks());
    state.chamber_pressure[0] =
      vehicle.engines[0].engine.design_chamber_pressure;
    fly(
      vehicle, &deep_space(), &phase(0.01, 20, duration), &vacuum(), &mut state,
      hold(identity_quaternion(), 1.0));
    let rotation = rotation_matrix(&state.motion.quaternion);
    let offset = [
      rotation[0][0] * center, rotation[1][0] * center,
      rotation[2][0] * center];
    let position: [f64; 3] =
      core::array::from_fn(|i| state.motion.position[i] + offset[i]);
    // The quaternion of the frame of the shapes, which sit 1e-5 rad askew.
    let turn: f64 = (0..4)
      .map(|i| (state.motion.quaternion[i] - rigid.quaternion[i]).powi(2))
      .sum::<f64>().sqrt();
    (norm(&subtract(&position, &rigid.position)), turn)
  };
  let (distance, turn) = difference(&vehicle);
  let (softer_distance, softer_turn) = difference(&make(1.0e11));
  // The path is 67 m, the rotation 0.4 rad.
  assert!(distance < 2.0e-3 && turn < 2.0e-5, "{distance} {turn}");
  assert!((softer_turn / turn - 10.0).abs() < 1.0, "{softer_turn} {turn}");
  assert!(softer_distance > 5.0 * distance);
}
