//! From guidance to the effectors: what the sensors read, the torque it takes,
//! and who provides it. Note, section 8.
//!
//! C++ twin: `Flight/Simulation/FlightControl.h`.

use cosmos_aerodynamics::axial_force::EngineExhaust;
use cosmos_aerodynamics::environment::AerodynamicEnvironment;
use cosmos_atmosphere::flight_condition::FlightCondition;
use cosmos_dynamics::attitude_control::{
  attitude_error, feed_forward_angular_acceleration,
  torque_from_angular_acceleration, AttitudeCommand, QuaternionFeedback,
  SecondOrderFilter, SecondOrderFilterState, ENGINE_CAPACITY,
};
use cosmos_dynamics::flexible_body::FlexibleState;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::cholesky::CholeskyFactorization;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, add_scaled, cross, hamilton_product, identity_quaternion,
  normalized_quaternion, scale, subtract, zero_vector, Matrix3, Quaternion,
  Vector3,
};
use cosmos_propulsion::liquid_engine::flight_engine::{
  commanded_chamber_pressure, engine_output,
};

use super::dispersions::NavigationErrors;
use super::effectors::{chamber_pressure_after, EffectorCommand};
use super::loads::{
  aerodynamic_environment, aerodynamic_loads, surface_load, AerodynamicFactors,
  CenterOfMass, NoLoadItems,
};
use super::mass_properties::MassProperties;
use super::section_load::SectionMotion;
use super::state::{FeedSelection, VehicleState, FILTER_CAPACITY};
use super::vehicle::{
  FlightVehicle, ENGINE_SECTION_CAPACITY, SURFACE_CAPACITY,
};
use crate::guidance::navigation_state::NavigationState;

/// Half the change of deflection for the effectiveness of a surface, rad. A
/// choice: large against rounding, small against the range of a surface.
pub const DEFLECTION_DIFFERENCE: f64 = 0.05;

/// Damping of the surface allocation, relative to the mean effectiveness. A
/// choice: equation (8.4) of the note.
pub const SURFACE_DAMPING: f64 = 0.03;

/// What guidance asks for during one control period.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlightCommand<T: RealField>
{
  pub attitude: AttitudeCommand<T>,
  /// Of the design chamber pressure, per engine; zero for off.
  pub throttle: [T; ENGINE_CAPACITY],
}

impl<T: RealField> FlightCommand<T>
{
  /// An attitude with the engines off.
  pub fn coast(attitude: AttitudeCommand<T>) -> Self
  {
    Self { attitude, throttle: [T::zero(); ENGINE_CAPACITY] }
  }

  pub fn is_finite(&self) -> bool
  {
    let attitude = &self.attitude;
    let length_squared = attitude.quaternion.iter()
      .fold(T::zero(), |sum, &x| sum + x * x);
    length_squared > T::zero() && length_squared.is_finite()
      && attitude.angular_velocity.iter().all(|x| x.is_finite())
      && attitude.angular_acceleration.iter().all(|x| x.is_finite())
      && self.throttle.iter().all(|x| x.is_finite())
  }
}

/// The attitude loop of a phase.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttitudeController<T: RealField>
{
  pub feedback: QuaternionFeedback<T>,
  /// Per axis, roll, pitch, yaw: applied one after the other to the angular
  /// acceleration that the feedback asks for. Their sample time must be the
  /// control period.
  pub filters: [[Option<SecondOrderFilter<T>>; FILTER_CAPACITY]; 3],
}

impl<T: RealField> AttitudeController<T>
{
  pub fn without_filters(feedback: QuaternionFeedback<T>) -> Self
  {
    Self { feedback, filters: [[None; FILTER_CAPACITY]; 3] }
  }
}

/// Which effectors a phase uses, and how.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EffectorSettings<T>
{
  pub uses_engines: bool,
  pub uses_surfaces: bool,
  pub uses_jets: bool,
  /// rad. Where surfaces go when they are not needed.
  pub neutral_deflection: [T; SURFACE_CAPACITY],
  /// Take the torque of the air at the present attitude, by the nominal model,
  /// off the demand.
  pub compensates_aerodynamic_torque: bool,
}

/// `q (1, theta / 2)`, normalized: `q` turned further by a small rotation about
/// body axes, rad.
fn turned<T: RealField>(
  quaternion: &Quaternion<T>,
  rotation: &Vector3<T>) -> Quaternion<T>
{
  let half = T::from_f64(0.5);
  let mut small = identity_quaternion::<T>();
  for i in 0..3
  {
    small[i + 1] = half * rotation[i];
  }
  normalized_quaternion(&hamilton_product(quaternion, &small))
}

/// What navigation says: the truth of the centre of mass, the attitude and rate
/// of the section with the sensor, and errors. Equation (8.1) of the note.
pub fn navigation_state<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  state: &VehicleState<T, N>,
  mass: T,
  center: &CenterOfMass<T>,
  condition: &FlightCondition<T>,
  errors: &NavigationErrors<T>) -> NavigationState<T>
{
  let motion = SectionMotion::new(&vehicle.sensor_section, &state.motion);
  let quaternion = turned(&state.motion.quaternion, &motion.rotation);
  let angular_velocity = motion.to_section(
    &add(&state.motion.angular_velocity, &motion.rotation_rate));
  NavigationState
  {
    time: state.time,
    position: add(&center.position, &errors.position),
    velocity: add(&center.velocity, &errors.velocity),
    air_relative_velocity: condition.air_relative_velocity,
    quaternion: turned(&quaternion, &errors.attitude),
    angular_velocity: add(&angular_velocity, &errors.angular_velocity),
    mass,
    altitude: condition.altitude,
    ambient_pressure: condition.atmosphere.pressure,
    dynamic_pressure: condition.dynamic_pressure,
    mach: condition.mach,
  }
}

/// No NaN and no infinity in what guidance is about to read.
pub fn navigation_is_finite<T: RealField>(
  navigation: &NavigationState<T>) -> bool
{
  [navigation.time, navigation.mass, navigation.altitude,
    navigation.ambient_pressure, navigation.dynamic_pressure, navigation.mach]
    .iter().chain(&navigation.position).chain(&navigation.velocity)
    .chain(&navigation.air_relative_velocity).chain(&navigation.quaternion)
    .chain(&navigation.angular_velocity).all(|x| x.is_finite())
}

/// The undeformed vehicle in the air of one instant, as the autopilot sees it.
struct NominalAir<'a, T: RealField, const N: usize>
{
  vehicle: &'a FlightVehicle<T, N>,
  environment: AerodynamicEnvironment<T>,
  /// Of O through the air, body components, m/s.
  velocity: Vector3<T>,
  state: FlexibleState<T, N>,
  center: Vector3<T>,
}

impl<T: RealField, const N: usize> NominalAir<'_, T, N>
{
  /// Of the whole vehicle about the centre of mass, N m.
  fn torque(&self, deflection: &[T; SURFACE_CAPACITY]) -> Vector3<T>
  {
    let Some(aerodynamics) = &self.vehicle.aerodynamics
    else { return zero_vector() };
    let load = aerodynamic_loads(
      aerodynamics, &self.state, &self.velocity, &self.environment, deflection,
      &[EngineExhaust::none(); ENGINE_SECTION_CAPACITY],
      &AerodynamicFactors::nominal(), &mut NoLoadItems);
    subtract(&load.torque, &cross(&self.center, &load.force))
  }

  /// Of one surface about the centre of mass, N m.
  fn surface_torque(&self, index: usize, deflection: T) -> Vector3<T>
  {
    let Some(aerodynamics) = &self.vehicle.aerodynamics
    else { return zero_vector() };
    let surface = &aerodynamics.surfaces[index];
    let station = [surface.section.station, T::zero(), T::zero()];
    let velocity = add(
      &self.velocity, &cross(&self.state.angular_velocity, &station));
    let load = surface_load(
      aerodynamics, surface, deflection, &velocity,
      &self.state.angular_velocity, &self.environment);
    add(&load.moment, &cross(&subtract(&station, &self.center), &load.force))
  }
}

/// Deflections `x` from neutral that solve (8.4) of the note between their
/// stops, for the scaled effectiveness `matrix[j]` (column j, 1/s^2 per rad)
/// and the scaled demand `demand` (1/s^2).
fn solve_deflections<T: RealField>(
  matrix: &[Vector3<T>; SURFACE_CAPACITY],
  demand: &Vector3<T>,
  lower: &[T; SURFACE_CAPACITY],
  upper: &[T; SURFACE_CAPACITY],
  count: usize) -> [T; SURFACE_CAPACITY]
{
  let zero = T::zero();
  let mut solution = [zero; SURFACE_CAPACITY];
  let mut trace = zero;
  for column in matrix.iter().take(count)
  {
    trace = trace + column.iter().fold(zero, |sum, &x| sum + x * x);
  }
  if !(trace > zero)
  {
    return solution;
  }
  let damping = T::from_f64(SURFACE_DAMPING * SURFACE_DAMPING) * trace
    / T::from_f64(count as f64);
  let mut is_fixed = [false; SURFACE_CAPACITY];
  for _ in 0..count
  {
    let mut rest = *demand;
    for j in 0..count
    {
      if is_fixed[j]
      {
        rest = add_scaled(&rest, -solution[j], &matrix[j]);
      }
    }
    let is_free = |j: usize| j < count && !is_fixed[j];
    let dot = |a: &Vector3<T>, b: &Vector3<T>| {
      a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    };
    let normal: [[T; SURFACE_CAPACITY]; SURFACE_CAPACITY] =
      core::array::from_fn(|i| core::array::from_fn(|j| {
        let shared = if is_free(i) && is_free(j)
        {
          dot(&matrix[i], &matrix[j])
        }
        else
        {
          zero
        };
        if i == j { shared + damping } else { shared }
      }));
    let side: [T; SURFACE_CAPACITY] = core::array::from_fn(|i| {
      if is_free(i) { dot(&matrix[i], &rest) } else { zero }
    });
    let Ok(factorization) = CholeskyFactorization::factorize(&normal)
    else { return solution };
    let free_solution = factorization.solve(&side);
    let mut found = false;
    for j in 0..count
    {
      if is_fixed[j]
      {
        continue;
      }
      solution[j] = free_solution[j].maximum(lower[j]).minimum(upper[j]);
      if solution[j] != free_solution[j]
      {
        is_fixed[j] = true;
        found = true;
      }
    }
    if !found
    {
      break;
    }
  }
  solution
}

/// What the attitude loop needs besides the state: all at the start of the
/// control period.
#[derive(Clone, Copy, Debug)]
pub struct ControlInputs<'a, T: RealField, const N: usize>
{
  pub vehicle: &'a FlightVehicle<T, N>,
  pub controller: &'a AttitudeController<T>,
  pub settings: &'a EffectorSettings<T>,
  pub feed: FeedSelection,
  /// s.
  pub control_period: T,
  pub mass: &'a MassProperties<T, N>,
  pub navigation: &'a NavigationState<T>,
  /// Of the centre of mass through the air, body components, m/s.
  pub air_velocity: Vector3<T>,
  pub condition: &'a FlightCondition<T>,
}

/// Mass centre (m) and inertia about it (kg m^2) of the undeformed vehicle.
fn undeformed_inertia<T: RealField, const N: usize>(
  mass: &MassProperties<T, N>) -> (Vector3<T>, Matrix3<T>)
{
  let integrals = &mass.integrals;
  let center = scale(&integrals.first_moment, T::one() / integrals.mass);
  let distance_squared =
    center.iter().fold(T::zero(), |sum, &x| sum + x * x);
  let inertia = core::array::from_fn(|i| core::array::from_fn(|j| {
    let diagonal = if i == j { distance_squared } else { T::zero() };
    integrals.inertia[i][j]
      - integrals.mass * (diagonal - center[i] * center[j])
  }));
  (center, inertia)
}

/// The angular acceleration of feedback, filters and feed-forward, limited,
/// rad/s^2. Moves the memory of the filters on.
fn demanded_angular_acceleration<T: RealField, const N: usize>(
  inputs: &ControlInputs<T, N>,
  attitude: &AttitudeCommand<T>,
  state: &mut VehicleState<T, N>) -> Vector3<T>
{
  let feedback = &inputs.controller.feedback;
  let error = attitude_error(
    attitude, &inputs.navigation.quaternion,
    &inputs.navigation.angular_velocity);
  let mut demand = feedback.feedback_angular_acceleration(&error);
  for axis in 0..3
  {
    for (filter, memory) in inputs.controller.filters[axis].iter()
      .zip(&mut state.filter_memory[axis])
    {
      let Some(filter) = filter else
      {
        // Every filter is at rest with this memory, so one that a later phase
        // puts here begins without a jump.
        *memory = SecondOrderFilterState
          { band_memory: T::zero(), low_memory: demand[axis] };
        continue
      };
      if !state.filters_have_started
      {
        *memory = filter.steady_state(demand[axis]);
      }
      let update = filter.update(memory, demand[axis]);
      *memory = update.state;
      demand[axis] = update.output;
    }
  }
  state.filters_have_started = true;
  feedback.limited_angular_acceleration(&add(
    &demand, &feed_forward_angular_acceleration(attitude, &error)))
}

/// The command to every effector for one control period: sections 8.2 to 8.5 of
/// the note. `command` must be finite. Changes only the memory of the filters.
pub fn control<T: RealField, const N: usize>(
  inputs: &ControlInputs<T, N>,
  command: &FlightCommand<T>,
  state: &mut VehicleState<T, N>) -> EffectorCommand<T>
{
  let zero = T::zero();
  let half = T::from_f64(0.5);
  let vehicle = inputs.vehicle;
  let settings = inputs.settings;
  let mut result = EffectorCommand::none();
  result.throttle = command.throttle;

  let mut attitude = command.attitude;
  attitude.quaternion = normalized_quaternion(&attitude.quaternion);
  let angular_acceleration =
    demanded_angular_acceleration(inputs, &attitude, state);
  let (center, inertia) = undeformed_inertia(inputs.mass);
  let mut rest = torque_from_angular_acceleration(
    &inertia, &inputs.navigation.angular_velocity, &angular_acceleration);

  let air = vehicle.aerodynamics.as_ref()
    .filter(|_| inputs.condition.dynamic_pressure > zero)
    .map(|aerodynamics| {
      let omega = inputs.navigation.angular_velocity;
      let mut rigid = FlexibleState::rigid(
        zero_vector(), zero_vector(), identity_quaternion(), omega);
      rigid.generalized_displacement = [zero; N];
      NominalAir
      {
        vehicle,
        environment: aerodynamic_environment(aerodynamics, inputs.condition),
        velocity: subtract(&inputs.air_velocity, &cross(&omega, &center)),
        state: rigid,
        center,
      }
    });
  if let (true, Some(air)) = (settings.compensates_aerodynamic_torque, &air)
  {
    rest = subtract(&rest, &air.torque(&state.deflection));
  }

  if let (true, Some(cluster)) = (settings.uses_engines, &vehicle.cluster)
  {
    let mut thrusts = [zero; ENGINE_CAPACITY];
    for (i, engine) in vehicle.engines.iter().enumerate()
    {
      if !state.engine_can_run(vehicle, inputs.feed, i)
      {
        continue;
      }
      let pressure = chamber_pressure_after(
        state.chamber_pressure[i],
        commanded_chamber_pressure(&engine.engine, command.throttle[i]),
        engine.engine.throttle_time_constant, half * inputs.control_period);
      thrusts[i] = engine_output(
        &engine.engine, pressure, inputs.condition.atmosphere.pressure)
        .thrust.maximum(zero);
    }
    let allocation = cluster.allocate(&thrusts, &center, &rest);
    result.gimbal = allocation.angles;
    rest = subtract(&rest, &allocation.torque);
  }

  result.deflection = settings.neutral_deflection;
  if let (true, Some(air), Some(aerodynamics)) =
    (settings.uses_surfaces, &air, &vehicle.aerodynamics)
  {
    let count = aerodynamics.surfaces.len();
    let difference = T::from_f64(DEFLECTION_DIFFERENCE);
    let mut effectiveness = [zero_vector(); SURFACE_CAPACITY];
    let mut scaled = [zero_vector(); SURFACE_CAPACITY];
    let mut lower = [zero; SURFACE_CAPACITY];
    let mut upper = [zero; SURFACE_CAPACITY];
    let mut present = [zero; SURFACE_CAPACITY];
    let mut wanted = rest;
    for (j, surface) in aerodynamics.surfaces.iter().enumerate()
    {
      let deflection = state.deflection[j];
      let neutral = settings.neutral_deflection[j];
      effectiveness[j] = scale(
        &subtract(
          &air.surface_torque(j, deflection + difference),
          &air.surface_torque(j, deflection - difference)),
        half / difference);
      lower[j] = surface.actuator.lower_stop() - neutral;
      upper[j] = surface.actuator.upper_stop() - neutral;
      if settings.compensates_aerodynamic_torque
      {
        present[j] = deflection - neutral;
        wanted = add_scaled(&wanted, present[j], &effectiveness[j]);
      }
      scaled[j] =
        core::array::from_fn(|a| effectiveness[j][a] / inertia[a][a]);
    }
    let demand = core::array::from_fn(|a| wanted[a] / inertia[a][a]);
    let solution = solve_deflections(&scaled, &demand, &lower, &upper, count);
    for j in 0..count
    {
      result.deflection[j] = settings.neutral_deflection[j] + solution[j];
      rest = add_scaled(
        &rest, -(solution[j] - present[j]), &effectiveness[j]);
    }
  }

  if let (true, Some(jets)) = (settings.uses_jets, &vehicle.reaction_jets)
  {
    result.jet_couple = jets.average_torque(&rest);
  }
  result
}

#[cfg(test)]
mod tests
{
  use super::*;

  fn pad(columns: &[Vector3<f64>]) -> [Vector3<f64>; SURFACE_CAPACITY]
  {
    core::array::from_fn(|j| columns.get(j).copied().unwrap_or([0.0; 3]))
  }

  /// Four fins in a cross make pitch, yaw and roll; the demand comes out up to
  /// the damping, which costs about its square.
  #[test]
  fn meets_a_demand_inside_the_stops()
  {
    let matrix = pad(&[
      [0.4, 0.0, 1.0], [0.4, 1.0, 0.0], [0.4, 0.0, -1.0], [0.4, -1.0, 0.0]]);
    let demand = [0.03, -0.05, 0.08];
    let limits = ([-0.5; 8], [0.5; 8]);
    let x = solve_deflections(&matrix, &demand, &limits.0, &limits.1, 4);
    for axis in 0..3
    {
      let met: f64 = (0..4).map(|j| matrix[j][axis] * x[j]).sum();
      let loss = (met - demand[axis]).abs() / demand[axis].abs();
      assert!(loss < 2.0e-3, "{axis} {loss}");
    }
    assert_eq!(x[4..], [0.0; 4]);
  }

  /// With one fin at its stop the others take over what they can.
  #[test]
  fn a_stop_shifts_the_demand_to_the_others()
  {
    let matrix = pad(&[[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]);
    let lower = [-0.1; 8];
    let mut upper = [1.0; 8];
    upper[0] = 0.1;
    let x = solve_deflections(&matrix, &[0.0, 0.9, 0.0], &lower, &upper, 3);
    assert_eq!(x[0], 0.1);
    assert!((x[1] - 0.4).abs() < 1.0e-3 && (x[1] - x[2]).abs() < 1.0e-11);
    // More than all of them have.
    let x = solve_deflections(&matrix, &[0.0, 9.0, 0.0], &lower, &upper, 3);
    assert_eq!(x[..3], [0.1, 1.0, 1.0]);
  }

  #[test]
  fn no_demand_or_no_air_leaves_neutral()
  {
    let matrix = pad(&[[0.4, 1.0, 0.0], [-0.4, 1.0, 0.0]]);
    let limits = ([-0.5; 8], [0.5; 8]);
    let x = solve_deflections(&matrix, &[0.0; 3], &limits.0, &limits.1, 2);
    assert_eq!(x, [0.0; 8]);
    let x =
      solve_deflections(&pad(&[]), &[1.0; 3], &limits.0, &limits.1, 2);
    assert_eq!(x, [0.0; 8]);
  }
}
