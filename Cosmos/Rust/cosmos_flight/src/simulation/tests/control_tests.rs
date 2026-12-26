//! From the attitude error to the torque that the vehicle feels.

use cosmos_dynamics::attitude_control::SecondOrderFilter;
use cosmos_dynamics::flexible_body::{FlexibleState, StructuralModel};
use cosmos_numerical::linear_algebra::fixed_size::{
  cross, hamilton_product, identity_quaternion, quaternion_from_axis_angle,
  rotation_matrix, subtract, transpose_vector_product,
};

use super::synthetic::*;
use crate::simulation::control::{control, navigation_state, ControlInputs};
use crate::simulation::effectors::{effectors_now, EffectorCommand};
use crate::simulation::loads::{
  center_of_mass, vehicle_loads, NoLoadItems, StepConditions,
};
use crate::simulation::*;

/// The complete vehicle without shapes, so that nothing bends or sloshes.
fn rigid_vehicle() -> FlightVehicle<f64, 0>
{
  let parts = complete_parts();
  let mut tanks = parts.tanks;
  for tank in &mut tanks
  {
    tank.slosh = None;
  }
  FlightVehicle::new(&FlightVehicleParts
  {
    structure: tube(&RigidShapes, LENGTH, DRY_MASS, 1.8),
    structural_model: StructuralModel::new([], []).unwrap(),
    tanks,
    engines: parts.engines,
    aerodynamics: parts.aerodynamics,
    reaction_jets: parts.reaction_jets,
    sensor_station: 28.0,
    load_stations: vec![],
  }, &RigidShapes).unwrap()
}

/// The command for an attitude error of `error` rad about body axes, and the
/// torques about the centre of mass at the present and the commanded
/// deflections and gimbal angles, with the demand `J alpha`.
fn command_and_torques(
  vehicle: &FlightVehicle<f64, 0>,
  settings: &EffectorSettings<f64>,
  motion: FlexibleState<f64, 0>,
  error: [f64; 3]) -> (EffectorCommand<f64>, [f64; 3], [f64; 3], [f64; 3])
{
  let environment = earth();
  let dispersions = FlightDispersions::none();
  let mut state = VehicleState::new(0.0, motion, vehicle.dry_tanks());
  state.propellant[0] = 2.0e4;
  state.propellant[1] = 6.0e3;
  if settings.uses_engines
  {
    state.chamber_pressure[..3].copy_from_slice(&[1.0e7; 3]);
  }
  state.deflection[..2].copy_from_slice(&[0.5; 2]);
  let mass = mass_properties(vehicle, 1.0, &state.propellant);
  let rotation = rotation_matrix(&motion.quaternion);
  let center = center_of_mass(&mass, &motion, &rotation);
  let condition = environment.condition_at(
    &dispersions, None, &center.position, &center.velocity);
  let navigation = navigation_state(
    vehicle, &state, mass.integrals.mass, &center, &condition,
    &NavigationErrors::none());
  // The feedback is linear in the vector part, for an error of any size.
  let half = error.map(|x| 0.5 * x);
  let whole = 1.0 - half.iter().map(|x| x * x).sum::<f64>();
  let small = [whole.sqrt(), half[0], half[1], half[2]];
  let command = hold(hamilton_product(&motion.quaternion, &small),
    if settings.uses_engines { 1.0 } else { 0.0 });
  let result = control(
    &ControlInputs
    {
      vehicle,
      controller: &feedback(0.5),
      settings,
      feed: FeedSelection::Main,
      control_period: 0.1,
      mass: &mass,
      navigation: &navigation,
      air_velocity: transpose_vector_product(
        &rotation, &condition.air_relative_velocity),
      condition: &condition,
    },
    &command, &mut state);

  let torque = |state: &VehicleState<f64, 0>, jet_couple: [f64; 3]| {
    let loads = vehicle_loads(
      &StepConditions
      {
        vehicle,
        environment: &environment,
        dispersions: &dispersions,
        mass: &mass,
        internal_flow:
          cosmos_dynamics::flexible_body::InternalFlow::zero(),
        jet_couple,
        turbulence: None,
      },
      &effectors_now(vehicle, state), &state.motion, None, &mut NoLoadItems);
    // Gravity has no torque about the centre of mass.
    subtract(
      &loads.total.torque, &cross(&center.offset, &loads.total.force))
  };
  let present = torque(&state, [0.0; 3]);
  let mut then = state;
  then.deflection = result.deflection;
  for i in 0..3
  {
    then.gimbal[i].pitch = result.gimbal[i].pitch;
    then.gimbal[i].yaw = result.gimbal[i].yaw;
  }
  let commanded = torque(&then, result.jet_couple);
  let integrals = &mass.integrals;
  let distance = integrals.first_moment[0] / integrals.mass;
  let lateral =
    integrals.inertia[1][1] - integrals.mass * distance * distance;
  // w^2 error - 2 zeta w omega, w = 0.5 and zeta = 0.8, on every axis, and
  // omega x J omega.
  let omega = motion.angular_velocity;
  let axial = integrals.inertia[0][0];
  let turning = cross(
    &omega, &[axial * omega[0], lateral * omega[1], lateral * omega[2]]);
  let demand = core::array::from_fn(|a| {
    let inertia = if a == 0 { axial } else { lateral };
    inertia * (0.25 * error[a] - 0.8 * omega[a]) + turning[a]
  });
  (result, present, commanded, demand)
}

/// A filter that a later phase brings in begins at rest at the signal it finds.
/// With a constant error the torque therefore does not change when it comes.
#[test]
fn a_filter_begins_without_a_jump_in_a_later_phase()
{
  let vehicle = rigid_vehicle();
  let motion = FlexibleState::<f64, 0>::rigid(
    [2.0e7, 0.0, 0.0], [0.0; 3], identity_quaternion(), [0.0; 3]);
  let mut state = VehicleState::new(0.0, motion, vehicle.full_tanks());
  state.chamber_pressure[..3].copy_from_slice(&[1.0e7; 3]);
  let mass = mass_properties(&vehicle, 1.0, &state.propellant);
  let center = center_of_mass(&mass, &motion, &rotation_matrix(
    &motion.quaternion));
  let condition = earth().condition_at(
    &vacuum(), None, &center.position, &center.velocity);
  let navigation = navigation_state(
    &vehicle, &state, mass.integrals.mass, &center, &condition,
    &NavigationErrors::none());
  let mut settings = no_effectors();
  settings.uses_engines = true;
  let command = hold(quaternion_from_axis_angle(&[0.0, 0.6, 0.8], 0.02), 1.0);
  let mut gimbal_with = |controller: &AttitudeController<f64>| {
    control(
      &ControlInputs
      {
        vehicle: &vehicle,
        controller,
        settings: &settings,
        feed: FeedSelection::Main,
        control_period: 0.1,
        mass: &mass,
        navigation: &navigation,
        air_velocity: [0.0; 3],
        condition: &condition,
      },
      &command, &mut state).gimbal[0]
  };
  let plain = feedback(0.5);
  let mut filtered = plain;
  for axis in 0..3
  {
    filtered.filters[axis][1] =
      Some(SecondOrderFilter::low_pass(6.0, 0.7, 0.1).unwrap());
  }
  let before = gimbal_with(&plain);
  assert!(before.pitch.abs() > 1.0e-3 && before.yaw.abs() > 1.0e-3);
  for _ in 0..3
  {
    let after = gimbal_with(&filtered);
    assert!((after.pitch - before.pitch).abs() < 1.0e-12);
    assert!((after.yaw - before.yaw).abs() < 1.0e-12);
  }
}

/// Belly first at 80 m/s and 3 km. Two flaps near the tail give pitch together
/// and roll apart: with the torque of the air compensated they make the torque
/// that the error asks for.
#[test]
fn flaps_make_the_demanded_torque()
{
  let vehicle = rigid_vehicle();
  let spin = 7.292115e-5 * (6_378_137.0 + 3000.0);
  let motion = |omega| FlexibleState::rigid(
    [6_378_137.0 + 3000.0, 0.0, 0.0], [-80.0, spin, 0.0],
    quaternion_from_axis_angle(
      &[0.0, 1.0, 0.0], -core::f64::consts::FRAC_PI_2), omega);
  let mut settings = no_effectors();
  settings.uses_surfaces = true;
  settings.compensates_aerodynamic_torque = true;
  settings.neutral_deflection[..2].copy_from_slice(&[0.5; 2]);
  for (change, omega) in [
    ([0.0, 2.0e4], [0.0; 3]), ([0.0, -2.0e4], [0.0; 3]),
    ([6.0e3, 0.0], [0.0; 3]), ([-6.0e3, 1.0e4], [0.0; 3]),
    ([0.0, 2.0e4], [0.0, 0.25, 0.0]), ([6.0e3, 0.0], [0.1, -0.2, 0.0])]
  {
    // What the flaps can hold: a demand that cancels most of the present
    // torque.
    let (_, present, _, none) =
      command_and_torques(&vehicle, &settings, motion(omega), [0.0; 3]);
    let (_, _, _, unit) =
      command_and_torques(&vehicle, &settings, motion(omega), [1.0; 3]);
    let error = [
      (present[0] + change[0] - none[0]) / (unit[0] - none[0]),
      (present[1] + change[1] - none[1]) / (unit[1] - none[1]), 0.0];
    let (command, _, commanded, demand) =
      command_and_torques(&vehicle, &settings, motion(omega), error);
    assert!(command.deflection[..2].iter().all(|x| x.abs() < 1.3));
    for axis in 0..2
    {
      let missed = commanded[axis] - demand[axis];
      let asked = change[0].abs() + change[1].abs();
      assert!(
        missed.abs() < 0.12 * asked,
        "{change:?} {omega:?} {commanded:?} {demand:?}");
    }
  }
}

/// Three engines and the jets in a vacuum. The engines give what is asked;
/// alone, the jets give no more than they have.
#[test]
fn engines_and_jets_make_the_demanded_torque()
{
  let vehicle = rigid_vehicle();
  let motion = FlexibleState::rigid(
    [2.0e7, 0.0, 0.0], [0.0; 3], identity_quaternion(), [0.0; 3]);
  let mut settings = no_effectors();
  settings.uses_engines = true;
  let error = [0.004, 0.03, -0.02];
  let (command, present, commanded, demand) =
    command_and_torques(&vehicle, &settings, motion, error);
  // The third engine sits off the axis: a torque that nothing compensates.
  assert!(present[1].abs() > 5.0e5);
  assert!(command.gimbal[..3].iter().all(|g| g.pitch.abs() < 0.15));
  for axis in 0..3
  {
    assert!(
      (commanded[axis] - demand[axis]).abs() < 0.02 * demand[1].abs(),
      "{commanded:?} {demand:?}");
  }

  // Next to engines that can do it all the jets have nothing to do.
  settings.uses_jets = true;
  let (command, _, commanded, demand) =
    command_and_torques(&vehicle, &settings, motion, error);
  assert_eq!(command.jet_couple[1..], [0.0; 2]);
  assert!((commanded[1] - demand[1]).abs() < 0.02 * demand[1].abs());

  settings.uses_engines = false;
  let (command, _, commanded, demand) =
    command_and_torques(&vehicle, &settings, motion, [0.03, 5.0e-3, -0.02]);
  assert_eq!(command.jet_couple[2], -2.0e4);
  for axis in 0..2
  {
    assert!(
      (commanded[axis] - demand[axis]).abs() < 1.0e-3 * demand[1].abs(),
      "{commanded:?} {demand:?}");
  }
}
