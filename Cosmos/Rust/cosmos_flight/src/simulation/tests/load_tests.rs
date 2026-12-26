//! The loads that appear only when the modules are joined.

use cosmos_aerodynamics::axial_force::EngineExhaust;
use cosmos_aerodynamics::strip::LocalFlow;
use cosmos_atmosphere::planet::{geodetic_position, position_from_geodetic};
use cosmos_atmosphere::wind::{local_to_inertial, HorizontalWind, WindProfile};
use cosmos_dynamics::flexible_body::{
  accelerations, BeamSection, FlexibleAcceleration, FlexibleState,
  GeneralizedForce, InternalFlow, MassParticle, StructuralModel,
};
use cosmos_dynamics::gimbal::GimbalAngles;
use cosmos_dynamics::propellant_slosh::{LateralSlosh, LiquidState};
use cosmos_numerical::linear_algebra::fixed_size::{
  add, cross, dot, hamilton_product, identity_quaternion, matrix_vector_product,
  quaternion_from_axis_angle, rotation_matrix, scale, subtract,
};

use super::synthetic::*;
use crate::simulation::effectors::{effectors_now, EffectorNode};
use crate::simulation::loads::{
  aerodynamic_environment, aerodynamic_loads, slosh_acceleration,
  vehicle_loads, AerodynamicFactors, LoadItems, NoLoadItems, StepConditions,
  VehicleLoads,
};
use crate::simulation::mass_properties::SloshParameters;
use crate::simulation::*;

const ORIGIN: [f64; 3] = [7.0e6, 0.0, 0.0];

/// All loads with nothing flowing.
fn loads<const N: usize>(
  vehicle: &FlightVehicle<f64, N>,
  environment: &FlightEnvironment<f64>,
  dispersions: &FlightDispersions<f64>,
  propellant: &[f64; TANK_CAPACITY],
  node: &EffectorNode<f64>,
  state: &FlexibleState<f64, N>) -> VehicleLoads<f64, N>
{
  let mass = mass_properties(vehicle, dispersions.dry_mass, propellant);
  vehicle_loads(
    &StepConditions
    {
      vehicle,
      environment,
      dispersions,
      mass: &mass,
      internal_flow: InternalFlow::zero(),
      jet_couple: [0.0; 3],
      turbulence: None,
    },
    node, state, None, &mut NoLoadItems)
}

/// Determinant by elimination with row exchanges.
fn determinant<const N: usize>(mut a: [[f64; N]; N]) -> f64
{
  let mut product = 1.0;
  for k in 0..N
  {
    let pivot = (k..N)
      .max_by(|&i, &j| a[i][k].abs().total_cmp(&a[j][k].abs())).unwrap();
    if pivot != k
    {
      a.swap(pivot, k);
      product = -product;
    }
    product *= a[k][k];
    for i in k + 1..N
    {
      let factor = a[i][k] / a[k][k];
      for j in k..N
      {
        a[i][j] -= factor * a[k][j];
      }
    }
  }
  product
}

/// A uniform beam with an end thrust, in units of its mass, length and bending
/// stiffness scaled by 1000, 10 and 10^6: the unit of frequency squared,
/// `EI/(m l^3)`, is one.
pub fn thrust_beam<const N: usize>(thrust: f64) -> FlightVehicle<f64, N>
{
  let beam = PlanarBeam { length: 10.0 };
  let mut engine = installation([0.0; 3]);
  engine.engine = frugal_engine(thrust * 1.0e4);
  engine.actuator = None;
  FlightVehicle::new(&FlightVehicleParts
  {
    // So thin that its rotary inertia does not count.
    structure: tube(&beam, 10.0, 1.0e3, 1.0e-4),
    structural_model: beam.structural_model(1.0e6),
    tanks: weightless_tanks(),
    engines: vec![engine],
    aerodynamics: None,
    reaction_jets: None,
    sensor_station: 0.0,
    load_stations: vec![],
  }, &beam).unwrap()
}

/// `-d eta''/d eta` for the beam in free flight.
fn dynamic_matrix<const N: usize>(vehicle: &FlightVehicle<f64, N>)
  -> [[f64; N]; N]
{
  let propellant = vehicle.dry_tanks();
  let mass = mass_properties(vehicle, 1.0, &propellant);
  let mut state = VehicleState::new(
    0.0, FlexibleState::rigid(
      ORIGIN, [0.0; 3], identity_quaternion(), [0.0; 3]), propellant);
  state.chamber_pressure[0] = vehicle.engines[0].engine.design_chamber_pressure;
  let node = effectors_now(vehicle, &state);
  let step = 1.0e-3;
  let mut columns = [[0.0; N]; N];
  for j in 0..N
  {
    let mut difference = [0.0; N];
    for sign in [-1.0, 1.0]
    {
      let mut motion = state.motion;
      motion.generalized_displacement[j] = sign * step;
      let loads = loads(
        vehicle, &deep_space(), &vacuum(), &propellant, &node, &motion);
      let result =
        accelerations(&mass.integrals, &motion, &loads.total).unwrap();
      for i in 0..N
      {
        difference[i] -= sign * result.generalized[i] / (2.0 * step);
      }
    }
    for i in 0..N
    {
      columns[i][j] = difference[i];
    }
  }
  columns
}

fn characteristic<const N: usize>(matrix: &[[f64; N]; N], square: f64) -> f64
{
  let mut shifted = *matrix;
  for i in 0..N
  {
    shifted[i][i] -= square;
    // The determinant of twelve large numbers would overflow a comparison.
    for j in 0..N
    {
      shifted[i][j] /= matrix[i][i].abs();
    }
  }
  determinant(shifted)
}

/// The two lowest squares of the frequency of the exact beam. Power series,
/// mpmath 1.3.0 with 30 digits: `FreeFreeBeamModes.md`, section 7.3. Checked
/// for this module with SciPy 1.18.1, a Chebyshev tau method of 30 terms: the
/// same to eight digits, and 109.689192 for the thrust where the two meet.
#[test]
fn thrust_moves_the_bending_frequencies_of_a_free_beam()
{
  for (thrust, squares) in [
    (0.0001, [500.5633, 3803.5347]),
    (5.0, [470.019327201, 3688.12528414]),
    (25.0, [353.093719592, 3219.72861255]),
    (50.0, [225.710497718, 2612.03954697]),
    (100.0, [194.554351616, 1160.20732957])]
  {
    let matrix = dynamic_matrix(&thrust_beam::<12>(thrust));
    for square in squares
    {
      let below = characteristic(&matrix, square * (1.0 - 2.0e-5));
      let above = characteristic(&matrix, square * (1.0 + 2.0e-5));
      assert!(below * above < 0.0, "{thrust} {square} {below} {above}");
    }
  }
}

/// The two frequencies meet at `T l^2/(EI) = 109.689`, `omega^2 = 532.4`, and
/// are gone beyond.
#[test]
fn the_two_bending_modes_merge_under_the_critical_thrust()
{
  let roots_between = |thrust: f64| {
    let matrix = dynamic_matrix(&thrust_beam::<12>(thrust));
    let values: Vec<f64> = (0..=600)
      .map(|k| characteristic(&matrix, 400.0 + 0.5 * k as f64)).collect();
    values.windows(2).filter(|pair| pair[0] * pair[1] < 0.0).count()
  };
  assert_eq!(roots_between(109.6), 2);
  assert_eq!(roots_between(109.8), 0);
}

/// One sloshing tank in a stiff vehicle, against Wie (9.3a) with the pendulum
/// hinged one length ahead of the slosh mass.
#[test]
fn the_slosh_pole_of_powered_flight_is_that_of_wie()
{
  let vehicle = slosh_vehicle(16.0);
  for fill in [0.3, 0.6, 0.9]
  {
    let mut propellant = vehicle.dry_tanks();
    propellant[0] = 1.8e5 * fill;
    let mass = mass_properties(&vehicle, 1.0, &propellant);
    let mut state = VehicleState::new(
      0.0, FlexibleState::rigid(
        ORIGIN, [0.0; 3], identity_quaternion(), [0.0; 3]), propellant);
    let engine = &vehicle.engines[0].engine;
    state.chamber_pressure[0] = engine.design_chamber_pressure;
    let node = effectors_now(&vehicle, &state);
    let thrust = engine.vacuum_thrust_coefficient
      * engine.design_chamber_pressure * engine.throat_area;

    let slosh = mass.slosh[0].unwrap();
    let total = mass.integrals.mass;
    let rest = total - slosh.mass;
    let rest_center =
      (mass.integrals.first_moment[0] - slosh.mass * slosh.station) / rest;
    let rest_inertia = mass.integrals.inertia[1][1]
      - slosh.mass * slosh.station.powi(2) - rest * rest_center.powi(2);
    let length = slosh.mass / slosh.stiffness_per_acceleration;
    let b = -(slosh.station - rest_center + length);
    let expected = thrust / (total * length)
      * (1.0 + slosh.mass / rest
        + slosh.mass * b * (b + length) / rest_inertia);

    for coordinate in 0..2
    {
      state.motion.generalized_displacement = [0.0; 2];
      state.motion.generalized_displacement[coordinate] = 1.0e-3;
      let loads = loads(
        &vehicle, &deep_space(), &vacuum(), &propellant, &node, &state.motion);
      assert!(!loads.slosh_is_held[0]);
      let result =
        accelerations(&mass.integrals, &state.motion, &loads.total).unwrap();
      let square = -result.generalized[coordinate] / 1.0e-3;
      assert!(
        (square / expected - 1.0).abs() < 1.0e-9, "{square} {expected}");
    }
  }
}

/// What the liquid feels at its station, (6.9) and (6.10), is the acceleration
/// that the equations of motion give a rigid vehicle there, for any rates. A
/// spinning vehicle that cones without torque hardly accelerates its axis
/// sideways, although `omega_x omega_y` times the distance is large.
#[test]
fn liquid_feels_the_acceleration_of_the_rigid_vehicle()
{
  let vehicle = FlightVehicle::<f64, 0>::new(&FlightVehicleParts
  {
    structure: tube(&RigidShapes, LENGTH, DRY_MASS, 1.8),
    structural_model: StructuralModel::new([], []).unwrap(),
    tanks: weightless_tanks(),
    engines: vec![],
    aerodynamics: None,
    reaction_jets: None,
    sensor_station: 0.0,
    load_stations: vec![],
  }, &RigidShapes).unwrap();
  let mass = mass_properties(&vehicle, 1.0, &vehicle.dry_tanks());
  let center = [0.5 * LENGTH, 0.0, 0.0];
  for (force, torque, omega) in [
    ([0.0; 3], [0.0; 3], [0.4, 0.3, 0.0]),
    ([0.0; 3], [0.0; 3], [0.4, 0.0, -0.3]),
    ([4.0e5, -2.0e4, 3.0e4], [1.0e4, 5.0e5, -8.0e5], [0.3, -0.2, 0.25])]
  {
    let load = GeneralizedForce
      { force, torque: add(&torque, &cross(&center, &force)),
        generalized: [] };
    let motion = FlexibleState::<f64, 0>::rigid(
      ORIGIN, [0.0; 3], identity_quaternion(), omega);
    let result = accelerations(&mass.integrals, &motion, &load).unwrap();
    for station in [3.0, 33.0]
    {
      let point = [station, 0.0, 0.0];
      let expected = add(
        &add(&result.linear, &cross(&result.angular, &point)),
        &cross(&omega, &cross(&omega, &point)));
      let slosh = SloshParameters
      {
        coordinates: SloshCoordinates { y: 0, z: 1 },
        mass: 1.0,
        station,
        stiffness_per_acceleration: 1.0,
        holding_stiffness_per_acceleration: 1.0,
        viscous_damping: 0.0,
        baffle_damping: 0.0,
        minimum_axial_acceleration: 0.0,
        bulkhead_near_surface: false,
      };
      let found = slosh_acceleration(&slosh, &mass, &load, &center, &omega);
      for axis in 0..3
      {
        assert!(
          (found[axis] - expected[axis]).abs() < 1.0e-9,
          "{omega:?} {found:?} {expected:?}");
      }
    }
  }
}

/// Outside the slosh model the liquid is held, and rests where a stiff spring
/// under the lateral acceleration puts it, inside the wall.
#[test]
fn sideways_liquid_is_held_inside_the_tank()
{
  let vehicle = slosh_vehicle(1.0);
  let propellant = vehicle.full_tanks();
  let mut node = effectors_now(&vehicle, &VehicleState::new(
    0.0, FlexibleState::rigid(
      ORIGIN, [0.0; 3], identity_quaternion(), [0.0; 3]), propellant));
  node.chamber_pressure[0] = vehicle.engines[0].engine.design_chamber_pressure;
  // A thrust across the axis.
  node.thrust_direction[0] = [0.0, 1.0, 0.0];
  let state = FlexibleState::<f64, 2>::rigid(
    ORIGIN, [0.0; 3], identity_quaternion(), [0.0; 3]);
  let loads = loads(
    &vehicle, &deep_space(), &vacuum(), &propellant, &node, &state);
  assert!(loads.slosh_is_held[0]);

  // At rest in a coast nothing pulls, displaced it is drawn back slowly.
  let mass = mass_properties(&vehicle, 1.0, &propellant);
  let slosh = mass.slosh[0].unwrap();
  node.chamber_pressure[0] = 0.0;
  let mut moved = state;
  moved.generalized_displacement[0] = 0.5;
  moved.generalized_velocity[0] = 0.1;
  let coast = super::load_tests::loads(
    &vehicle, &deep_space(), &vacuum(), &propellant, &node, &moved);
  assert!(coast.slosh_is_held[0]);
  let stiffness = slosh.holding_stiffness_per_acceleration;
  assert!(stiffness * 2.5 >= slosh.mass);
  let expected =
    -0.5 * stiffness - 0.1 * 2.0 * (stiffness * slosh.mass).sqrt();
  assert!((coast.total.generalized[0] / expected - 1.0).abs() < 1.0e-12);
}

/// Shapes that repeat the rotation of the body about z, y and x, followed by
/// the slosh coordinates. No vehicle can use them, since the frame turns too.
#[derive(Clone, Copy, Debug)]
struct RigidRotations;

impl VehicleShapes<f64, 7> for RigidRotations
{
  fn section(&self, station: f64) -> Option<BeamSection<f64, 7>>
  {
    let mut section = BeamSection::undeformed(station);
    (section.lateral_y[4], section.slope_y[4]) = (station, 1.0);
    (section.lateral_z[5], section.slope_z[5]) = (station, 1.0);
    section.torsion[6] = 1.0;
    Some(section)
  }
}

fn rotation_parts<const N: usize>(shapes: &impl VehicleShapes<f64, N>)
  -> FlightVehicleParts<f64, N>
{
  let complete = complete_parts();
  let mut engines = complete.engines;
  // A second engine station, away from O.
  engines[2].gimbal_point = [1.5, 0.0, 0.0];
  FlightVehicleParts
  {
    structure: tube(shapes, LENGTH, DRY_MASS, 1.8),
    structural_model:
      StructuralModel::new([[0.0; N]; N], [[0.0; N]; N]).unwrap(),
    tanks: complete.tanks,
    engines,
    aerodynamics: complete.aerodynamics,
    reaction_jets: complete.reaction_jets,
    sensor_station: 28.0,
    load_stations: vec![],
  }
}

/// `sum m J^T a` over the particles, the left side of Kane's equations.
fn inertia_side<const N: usize>(
  particles: &[MassParticle<f64, N>],
  state: &FlexibleState<f64, N>,
  acceleration: &FlexibleAcceleration<f64, N>) -> GeneralizedForce<f64, N>
{
  let mut total = GeneralizedForce::zero();
  let omega = &state.angular_velocity;
  for particle in particles
  {
    let displaced = |rates: &[f64; N]| {
      let mut sum = [0.0; 3];
      for i in 0..N
      {
        sum = add(&sum, &scale(&particle.mode_shapes[i], rates[i]));
      }
      sum
    };
    let position =
      add(&particle.position, &displaced(&state.generalized_displacement));
    let velocity = displaced(&state.generalized_velocity);
    let turning = cross(
      omega, &add(&cross(omega, &position), &scale(&velocity, 2.0)));
    let of_particle = add(
      &add(&acceleration.linear, &cross(&acceleration.angular, &position)),
      &add(&turning, &displaced(&acceleration.generalized)));
    let force = scale(&of_particle, particle.mass);
    total = total.add(&GeneralizedForce
    {
      force,
      torque: cross(&position, &force),
      generalized: core::array::from_fn(|i| {
        dot(&particle.mode_shapes[i], &force)
      }),
    });
  }
  total
}

/// The contract's check. A body turned by a small rotation without
/// deformation, and a body not turned whose shapes stand for the rotation, are
/// the same vehicle. The accelerations of the first must solve the equations of
/// the second up to the square of everything small. Thrust at two stations with
/// gimbal angles, gravity, air on strips, faces and flaps, slosh and axial load
/// all take part.
#[test]
fn a_rigid_rotation_as_a_shape_changes_nothing()
{
  /// Slosh alone: the four coordinates that both vehicles have.
  #[derive(Clone, Copy)]
  struct Straight;
  impl VehicleShapes<f64, 4> for Straight
  {
    fn section(&self, station: f64) -> Option<BeamSection<f64, 4>>
    {
      Some(BeamSection::undeformed(station))
    }
  }
  let turned = FlightVehicle::new(&rotation_parts(&Straight), &Straight)
    .unwrap();
  let shaped =
    FlightVehicle::arrange(&rotation_parts(&RigidRotations), &RigidRotations)
      .unwrap();
  assert_eq!(
    FlightVehicle::new(&rotation_parts(&RigidRotations), &RigidRotations).err(),
    Some(FlightVehicleError::SingularMassMatrix));

  let environment = earth();
  let dispersions = FlightDispersions
    { crossflow_drag: 1.5, ..FlightDispersions::none() };
  let mut propellant = [0.0; TANK_CAPACITY];
  propellant[..2].copy_from_slice(&[1.1e5, 3.3e4]);
  let mut node = EffectorNode
  {
    chamber_pressure: [0.0; 40],
    thrust_direction: [[1.0, 0.0, 0.0]; 40],
    deflection: [0.0; SURFACE_CAPACITY],
  };

  // Up at the equator at 8 km, 250 m/s through the air. What turns the vehicle
  // or pushes it sideways is of the size `small`.
  let mut residual = |small: f64| {
    node.chamber_pressure[..3]
      .copy_from_slice(&[1.0e7, 1.0e7 * (1.0 - small), 1.0e7]);
    node.thrust_direction[0] = cosmos_dynamics::gimbal::thrust_direction(
      &GimbalAngles { pitch: 1.1 * small, yaw: -0.7 * small });
    node.thrust_direction[2] = cosmos_dynamics::gimbal::thrust_direction(
      &GimbalAngles { pitch: 0.4 * small, yaw: 0.8 * small });
    let rotation = [1.3 * small, -0.6 * small, 0.9 * small];
    let slosh = [0.5 * small, -0.9 * small, 0.3 * small, 1.1 * small];
    let slosh_rate = [0.2 * small, 0.3 * small, -0.4 * small, 0.1 * small];
    let omega = [0.3 * small, 0.7 * small, -0.5 * small];
    let spin = environment.planet.rotation_rate * (6_378_137.0 + 8000.0);
    let velocity = [250.0, spin + 90.0 * small, -120.0 * small];
    let position = [6_378_137.0 + 8000.0, 0.0, 0.0];
    let angle = dot(&rotation, &rotation).sqrt();
    let turn =
      quaternion_from_axis_angle(&scale(&rotation, 1.0 / angle), angle);
    let to_shaped = rotation_matrix(&turn);

    let mut second = FlexibleState::<f64, 7>::rigid(
      position, velocity, identity_quaternion(), omega);
    second.generalized_displacement = [
      slosh[0], slosh[1], slosh[2], slosh[3], rotation[2], -rotation[1],
      rotation[0]];
    second.generalized_velocity[..4].copy_from_slice(&slosh_rate);

    let mut first = FlexibleState::<f64, 4>::rigid(
      position, velocity, hamilton_product(&identity_quaternion(), &turn),
      [0.0; 3]);
    first.angular_velocity = cosmos_numerical::linear_algebra::fixed_size
      ::transpose_vector_product(&to_shaped, &omega);
    first.generalized_displacement = slosh;
    first.generalized_velocity = slosh_rate;

    let mass = mass_properties(&turned, 1.0, &propellant);
    let first_loads = loads(
      &turned, &environment, &dispersions, &propellant, &node, &first);
    assert_eq!(first_loads.slosh_is_held, [false; TANK_CAPACITY]);
    let motion =
      accelerations(&mass.integrals, &first, &first_loads.total).unwrap();
    let mut generalized = [0.0; 7];
    generalized[..4].copy_from_slice(&motion.generalized);
    let motion = FlexibleAcceleration
    {
      linear: matrix_vector_product(&to_shaped, &motion.linear),
      angular: matrix_vector_product(&to_shaped, &motion.angular),
      generalized,
    };

    let mut particles = shaped.structure.clone();
    for (tank, &mass) in shaped.tanks.iter().zip(&propellant)
    {
      particles.extend(tank.particles(mass));
    }
    let inertia = inertia_side(&particles, &second, &motion);
    let load = loads(
      &shaped, &environment, &dispersions, &propellant, &node, &second).total;
    let force = subtract(&inertia.force, &load.force);
    let torque = subtract(&inertia.torque, &load.torque);
    let generalized: [f64; 7] =
      core::array::from_fn(|i| inertia.generalized[i] - load.generalized[i]);
    (force, torque, generalized)
  };
  // Thrust 3e6 N, 40 m: what one unit of angle makes.
  let size = |(force, torque, generalized): &([f64; 3], [f64; 3], [f64; 7])| {
    [
      force.iter().fold(0.0_f64, |m, x| m.max(x.abs())) / 3.0e6,
      torque.iter().fold(0.0_f64, |m, x| m.max(x.abs())) / 1.2e8,
      generalized[..4].iter().fold(0.0_f64, |m, x| m.max(x.abs())) / 3.0e6,
      generalized[4..].iter().fold(0.0_f64, |m, x| m.max(x.abs())) / 1.2e8,
    ]
  };
  let (coarse, fine) = (size(&residual(1.0e-3)), size(&residual(1.0e-4)));
  for k in 0..4
  {
    assert!(fine[k] < 1.0e-6, "{k} {coarse:?} {fine:?}");
    // Quadratic: a hundredth. First order would leave a tenth.
    assert!(fine[k] < 0.02 * coarse[k] + 1.0e-12, "{k} {coarse:?} {fine:?}");
  }
}

/// A vehicle in a steady wind has the loads of a vehicle in still air that
/// flies slower by the wind.
#[test]
fn a_steady_wind_is_a_moving_frame()
{
  let vehicle = complete_vehicle();
  let mut environment = earth();
  let mut place =
    geodetic_position(&environment.planet, &[6.0e6, 2.0e6, 1.5e6]);
  place.altitude = 9000.0;
  let position = position_from_geodetic(&environment.planet, &place);
  let wind = HorizontalWind { speed: 35.0, direction: 1.1 };
  let over_ground = local_to_inertial(&place, &wind.velocity());

  let mut state = FlexibleState::<f64, FULL>::rigid(
    position, [300.0, 420.0, -80.0],
    quaternion_from_axis_angle(&[0.6, 0.0, 0.8], 0.7), [0.02, -0.03, 0.05]);
  state.generalized_displacement =
    [0.1, -0.2, 0.05, 0.1, 0.03, -0.02, 0.01, 0.02];
  state.generalized_velocity = [0.1; FULL];
  let mut node = effectors_now(
    &vehicle, &VehicleState::new(0.0, state, vehicle.full_tanks()));
  node.chamber_pressure[..3].copy_from_slice(&[9.0e6; 3]);
  node.deflection[..2].copy_from_slice(&[0.4, 0.2]);
  let propellant = vehicle.full_tanks();
  let none = FlightDispersions::none();
  let mut slower = state;
  slower.velocity = subtract(&state.velocity, &over_ground);
  let still = loads(
    &vehicle, &environment, &none, &propellant, &node, &slower);
  let ignored = loads(
    &vehicle, &environment, &none, &propellant, &node, &state);
  environment.wind =
    Some(WindProfile::new(&[0.0, 2.0e4], &[35.0; 2], &[1.1; 2]).unwrap());
  let windy = loads(
    &vehicle, &environment, &none, &propellant, &node, &state);
  let components = |load: &GeneralizedForce<f64, FULL>| -> Vec<f64> {
    load.force.iter().chain(&load.torque).chain(&load.generalized)
      .copied().collect()
  };
  let (windy, still) = (components(&windy.total), components(&still.total));
  let ignored = components(&ignored.total);
  for i in 0..windy.len()
  {
    let size = windy[i].abs().max(1.0e4);
    // The wind turns with the local vertical on the 15 m from O to the centre
    // of mass, 2e-6 rad.
    assert!((windy[i] - still[i]).abs() < 1.0e-6 * size, "{i}");
  }
  assert!((windy[1] - ignored[1]).abs() > 1.0e3);
}

/// The factors do what they say.
#[test]
fn dispersions_scale_their_loads()
{
  let vehicle = complete_vehicle();
  let environment = earth();
  let propellant = vehicle.full_tanks();
  let position = [6_378_137.0 + 9000.0, 0.0, 0.0];
  // Broadside, falling at 80 m/s, engines off.
  let state = FlexibleState::<f64, FULL>::rigid(
    position,
    [-80.0, environment.planet.rotation_rate * position[0], 0.0],
    quaternion_from_axis_angle(&[0.0, 1.0, 0.0], -core::f64::consts::FRAC_PI_2),
    [0.0; 3]);
  let node = effectors_now(
    &vehicle, &VehicleState::new(0.0, state, propellant));
  let air = |dispersions: &FlightDispersions<f64>| {
    loads(&vehicle, &environment, dispersions, &propellant, &node, &state)
      .external_force
  };
  let none = FlightDispersions::none();
  let nominal = air(&none);
  // The windward side is +z, so the air pushes toward -z.
  assert!(nominal[2] < -1.0e4 && nominal[1].abs() < 1.0e-6 * nominal[2].abs());
  let doubled = air(&FlightDispersions { aerodynamic_force: 2.0, ..none });
  assert!((doubled[2] / nominal[2] - 2.0).abs() < 1.0e-12);
  let denser = air(&FlightDispersions { density: 1.1, ..none });
  // The Reynolds number changes a little too.
  assert!((denser[2] / nominal[2] - 1.1).abs() < 0.02);

  // Without its crossflow drag the body has almost no drag across the stream;
  // the flaps, edge on or face on, keep theirs.
  let zero = air(&FlightDispersions { crossflow_drag: 0.0, ..none });
  let half_more = air(&FlightDispersions { crossflow_drag: 1.5, ..none });
  let body = nominal[2] - zero[2];
  assert!((half_more[2] - nominal[2] - 0.5 * body).abs() < 1.0e-9 * body.abs());
  let mut parts = complete_parts();
  parts.aerodynamics.as_mut().unwrap().surfaces.clear();
  parts.aerodynamics.as_mut().unwrap().end_faces.clear();
  let bare = FlightVehicle::new(&parts, &beam()).unwrap();
  let alone = loads(
    &bare, &environment, &FlightDispersions { crossflow_drag: 0.0, ..none },
    &propellant, &node, &state).external_force;
  assert!(alone[2].abs() < 0.02 * body.abs(), "{alone:?} {body}");
}

/// The nozzles of a standing vehicle are below its centre of mass, where the
/// air presses more: by what the standard atmosphere says at their height.
#[test]
fn air_presses_on_the_engines_at_their_own_height()
{
  let mut parts = complete_parts();
  parts.aerodynamics = None;
  let vehicle = FlightVehicle::new(&parts, &beam()).unwrap();
  let propellant = vehicle.full_tanks();
  let environment = flat_planet();
  let state = FlexibleState::rigid(
    [1.0e9 + 3000.0, 0.0, 0.0], [0.0; 3], identity_quaternion(), [0.0; 3]);
  let mut at = VehicleState::new(0.0, state, propellant);
  at.chamber_pressure[..3].copy_from_slice(&[1.0e7; 3]);
  let node = effectors_now(&vehicle, &at);
  let thrust = |dispersions: &_| {
    loads(&vehicle, &environment, dispersions, &propellant, &node, &state)
      .thrust[0]
  };
  let area = 3.0 * vehicle.engines[0].engine.exit_area;
  let pressure =
    (thrust(&vacuum()) - thrust(&FlightDispersions::none())) / area;
  // The engines are at O, 3000 m above the ground.
  let air = |altitude: f64| {
    environment.atmosphere.state_at_altitude(altitude).pressure
  };
  assert!((pressure - air(3000.0)).abs() < 0.5, "{pressure}");
  // At the centre of mass it is much less.
  assert!(air(3000.0) - air(3010.0) > 80.0);
}

/// Force of the air on every strip, body components.
#[derive(Default)]
struct StripForces(Vec<(f64, [f64; 3])>);

impl LoadItems<f64> for StripForces
{
  fn add(&mut self, station: f64, force: &[f64; 3], _: &[f64; 3])
  {
    self.0.push((station, *force));
  }
}

/// Each strip gets the velocity of its material point through the air, seen in
/// the turned axes of the section, and the change of that velocity along the
/// axis. Here the velocity is written out from the displacement of the axis,
/// and its change is a difference quotient.
#[test]
fn air_meets_each_strip_as_it_moves()
{
  let vehicle = complete_vehicle();
  let aerodynamics = vehicle.aerodynamics.as_ref().unwrap();
  let condition = earth().condition_at(
    &FlightDispersions::none(), None, &[6_378_137.0 + 5000.0, 0.0, 0.0],
    &[200.0, 0.0, 0.0]);
  let environment = aerodynamic_environment(aerodynamics, &condition);
  let of_origin = [180.0, 9.0, -14.0];
  let still = [0.0; FULL];
  let bent = [0.0, 0.0, 0.0, 0.0, 2.0e-3, -3.0e-3, 1.0e-3, 2.0e-3];
  let moving = [0.0, 0.0, 0.0, 0.0, 0.7, -0.4, 0.3, 0.5];
  // The products of a turn of the section with the rates are dropped in (6.4),
  // so bending and rates are tested one at a time.
  for (omega, displacement, rate) in [
    ([0.0; 3], bent, still), ([0.1, 0.05, -0.08], still, moving)]
  {
    let mut state =
      FlexibleState::rigid([0.0; 3], [0.0; 3], identity_quaternion(), omega);
    state.generalized_displacement = displacement;
    state.generalized_velocity = rate;
    let mut found = StripForces::default();
    aerodynamic_loads(
      aerodynamics, &state, &of_origin, &environment, &[0.0; SURFACE_CAPACITY],
      &[EngineExhaust::none(); ENGINE_SECTION_CAPACITY],
      &AerodynamicFactors::nominal(), &mut found);

    let sum = |shape: &[f64; FULL], amounts: &[f64; FULL]| -> f64 {
      shape.iter().zip(amounts).map(|(a, b)| a * b).sum()
    };
    let turn = |station: f64| {
      let section: BeamSection<f64, FULL> = beam().section(station).unwrap();
      [0.0, -sum(&section.slope_z, &displacement),
        sum(&section.slope_y, &displacement)]
    };
    let local = |station: f64| {
      let section: BeamSection<f64, FULL> = beam().section(station).unwrap();
      let place = [station, sum(&section.lateral_y, &displacement),
        sum(&section.lateral_z, &displacement)];
      let moves = [0.0, sum(&section.lateral_y, &rate),
        sum(&section.lateral_z, &rate)];
      let through_air = add(&add(&of_origin, &cross(&omega, &place)), &moves);
      subtract(&through_air, &cross(&turn(station), &through_air))
    };
    // Faces and flaps come first, then the strips from the nose.
    let forces = &found.0[found.0.len() - aerodynamics.strips.len()..];
    let mut greatest = 0.0_f64;
    for (strip, (station, force)) in
      aerodynamics.strips.iter().rev().zip(forces)
    {
      assert_eq!(strip.section.station, *station);
      let h = 0.5 * strip.strip.length;
      let flow = LocalFlow
      {
        velocity: local(*station),
        velocity_gradient: scale(
          &subtract(&local(station + h), &local(station - h)), 0.5 / h),
      };
      let load =
        aerodynamics.body.strip_load(&strip.strip, &flow, &environment).force;
      let expected = add(&load, &cross(&turn(*station), &load));
      let size = dot(&expected, &expected).sqrt();
      greatest = greatest.max(size);
      for axis in 0..3
      {
        assert!(
          (force[axis] - expected[axis]).abs() < 2.0e-3 * size,
          "{station} {force:?} {expected:?}");
      }
    }
    assert!(greatest > 1.0e3, "{greatest}");
  }
}

/// Velocity through the air is that of O, not that of the centre of mass.
#[test]
fn a_turning_vehicle_moves_through_still_air()
{
  let vehicle = complete_vehicle();
  let aerodynamics = vehicle.aerodynamics.as_ref().unwrap();
  // This planet does not turn, so velocity is velocity through the air.
  let environment = flat_planet();
  let propellant = vehicle.full_tanks();
  let velocity = [150.0, 3.0, -4.0];
  let mut state = FlexibleState::rigid(
    [1.0e9 + 5000.0, 0.0, 0.0], velocity, identity_quaternion(),
    [0.1, 0.3, -0.2]);
  state.generalized_velocity = [0.5, -0.3, 0.2, 0.4, 0.5, -0.6, 0.2, 0.3];
  let node = effectors_now(
    &vehicle, &VehicleState::new(0.0, state, propellant));
  let none = FlightDispersions::none();
  let found =
    loads(&vehicle, &environment, &none, &propellant, &node, &state);
  let expected = aerodynamic_loads(
    aerodynamics, &state, &velocity,
    &aerodynamic_environment(aerodynamics, &found.condition), &node.deflection,
    &[EngineExhaust::none(); ENGINE_SECTION_CAPACITY],
    &AerodynamicFactors::nominal(), &mut NoLoadItems);
  let size = dot(&expected.force, &expected.force).sqrt();
  assert!(size > 1.0e4);
  let difference = subtract(&found.external_force, &expected.force);
  assert!(
    dot(&difference, &difference).sqrt() < 1.0e-9 * size, "{difference:?}");
}

/// The force on a slosh mass that moves at 1 m/s against the damping ratios of
/// the slosh library, at two axial accelerations: 2 zeta m (a Lambda)^(1/2).
#[test]
fn slosh_is_damped_as_the_tank_says()
{
  let mut parts = complete_parts();
  parts.aerodynamics = None;
  for engine in &mut parts.engines
  {
    engine.engine = frugal_engine(1.0e6);
  }
  let vehicle = FlightVehicle::new(&parts, &beam()).unwrap();
  let mut propellant = vehicle.dry_tanks();
  let knot = &vehicle.tanks[0].knots[3];
  propellant[0] = knot.mass;
  let liquid = LiquidState::with_mass(
    &parts.tanks[0].geometry, 1100.0, 2.0e-7, 0.013, knot.mass).unwrap();
  let slosh =
    LateralSlosh::<f64, 1>::evaluate(&parts.tanks[0].geometry, &liquid);
  let mass = mass_properties(&vehicle, 1.0, &propellant).integrals.mass;
  let state = FlexibleState::rigid(
    ORIGIN, [0.0; 3], identity_quaternion(), [0.0; 3]);
  for engines in [1, 3]
  {
    let mut at = VehicleState::new(0.0, state, propellant);
    for i in 0..engines
    {
      at.chamber_pressure[i] =
        vehicle.engines[i].engine.design_chamber_pressure;
    }
    let node = effectors_now(&vehicle, &at);
    let mut moving = state;
    moving.generalized_velocity[0] = 1.0;
    let force = |state: &_| {
      loads(&vehicle, &deep_space(), &vacuum(), &propellant, &node, state)
        .total.generalized[0]
    };
    let axial = 1.0e6 * engines as f64 / mass;
    let mode = &slosh.modes[0];
    let ratio = 0.01 + slosh.viscous_damping(axial)[0].damping_ratio;
    let expected = -2.0 * ratio * mode.mass
      * (axial * mode.frequency_squared_per_acceleration).sqrt();
    let found = force(&moving) - force(&state);
    assert!((found / expected - 1.0).abs() < 1.0e-6, "{found} {expected}");
  }
}
