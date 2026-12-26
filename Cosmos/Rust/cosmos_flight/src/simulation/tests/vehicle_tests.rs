//! The builder: what it computes from the parts, and what it refuses.

use cosmos_dynamics::flexible_body::{
  FlexibleState, ShapeIntegrals, StructuralModel,
};
use cosmos_dynamics::gimbal::GimbalAngles;
use cosmos_dynamics::propellant_slosh::{LateralSlosh, LiquidState};
use cosmos_numerical::linear_algebra::fixed_size::identity_quaternion;

use super::synthetic::*;
use crate::simulation::*;

fn close(actual: f64, expected: f64, relative: f64) -> bool
{
  (actual - expected).abs() <= relative * expected.abs().max(1.0e-300)
}

fn full_beam_shapes(station: f64)
  -> cosmos_dynamics::flexible_body::BeamSection<f64, FULL>
{
  VehicleShapes::<f64, FULL>::section(&beam(), station).unwrap()
}

#[test]
fn builds_a_simple_vehicle()
{
  let vehicle = complete_vehicle();
  assert_eq!(vehicle.engine_sections.len(), 1);
  assert_eq!(vehicle.engines.len(), 3);
  assert_eq!(vehicle.full_tanks()[..3], [1.8e5, 6.0e4, 0.0]);
  assert_eq!(vehicle.dry_tanks()[..3], [2.0e3, 1.0e3, 0.0]);
  assert!(close(vehicle.structure_integrals.mass, DRY_MASS, 1.0e-13));
  let aerodynamics = vehicle.aerodynamics.unwrap();
  let axis: f64 =
    aerodynamics.strips.iter().map(|strip| strip.compressed_length).sum();
  assert!(close(axis, LENGTH, 1.0e-14));
}

/// Every knot carries the mass, centre and transverse inertia of the liquid
/// that the slosh model gives with all of it at rest.
#[test]
fn a_tank_keeps_the_rigid_body_integrals_of_its_liquid()
{
  let parts = complete_parts();
  let vehicle = complete_vehicle();
  for (part, tank) in parts.tanks.iter().zip(&vehicle.tanks)
  {
    for (given, knot) in part.knots.iter().zip(&tank.knots)
    {
      let liquid = LiquidState::with_mass(
        &part.geometry, part.density, part.kinematic_viscosity,
        part.surface_tension, given.mass).unwrap();
      let slosh = LateralSlosh::<f64, 1>::evaluate(&part.geometry, &liquid);
      let level = slosh.surface.centroid_station;
      let center = part.base_station + level;
      let inertia = slosh.rigid_mass_inertia
        + slosh.rigid_mass * (slosh.rigid_mass_station - level).powi(2)
        + slosh.modes[0].mass * (slosh.modes[0].station - level).powi(2)
        + given.mass * center * center;
      assert!(close(knot.integrals.mass, given.mass, 1.0e-14));
      assert!(close(
        knot.integrals.first_moment[0], given.mass * center, 1.0e-13));
      assert!(close(knot.integrals.inertia[1][1], inertia, 1.0e-12));
      assert!(close(knot.integrals.inertia[2][2], inertia, 1.0e-12));
      // Liquid does not follow the roll of its tank.
      assert!(knot.integrals.inertia[0][0].abs() < 1.0e-9);
      let lumped: f64 = knot.load_station_mass.iter().sum();
      assert!(close(lumped, given.mass, 1.0e-12));
      let moment: f64 = knot.load_station_mass.iter().enumerate()
        .map(|(k, mass)| 2.0 * k as f64 * mass).sum();
      // The slices are 1/64 of the depth.
      assert!(close(moment, given.mass * center, 1.0e-3));
    }
  }
}

/// `G` from the particles with a quadrature of its own, plus the coupling of
/// slosh with the slope of the axis.
#[test]
fn the_geometric_stiffness_is_that_of_the_particles()
{
  let vehicle = complete_vehicle();
  let knot = &vehicle.tanks[0].knots[3];
  let mut expected = [[0.0; FULL]; FULL];
  for particle in &knot.particles
  {
    let steps = 4000;
    let step = particle.position[0] / steps as f64;
    for n in 0..steps
    {
      let section = full_beam_shapes((n as f64 + 0.5) * step);
      for i in 0..FULL
      {
        for j in 0..FULL
        {
          expected[i][j] += particle.mass * step
            * (section.slope_y[i] * section.slope_y[j]
              + section.slope_z[i] * section.slope_z[j]);
        }
      }
    }
  }
  let slosh = &knot.particles[2];
  let section = full_beam_shapes(slosh.position[0]);
  for i in 0..FULL
  {
    expected[i][0] += slosh.mass * section.slope_y[i];
    expected[0][i] += slosh.mass * section.slope_y[i];
    expected[i][1] += slosh.mass * section.slope_z[i];
    expected[1][i] += slosh.mass * section.slope_z[i];
  }
  let largest = expected.iter().flatten().fold(0.0_f64, |m, x| m.max(x.abs()));
  for i in 0..FULL
  {
    for j in 0..FULL
    {
      let difference = knot.geometric_stiffness[i][j] - expected[i][j];
      assert!(difference.abs() < 2.0e-6 * largest, "{i} {j} {difference}");
    }
  }
}

/// The blend of two knots is the sum over the particles it returns, and its
/// derivative with respect to the mass is constant between knots.
#[test]
fn a_blend_of_knots_is_a_set_of_particles()
{
  let vehicle = complete_vehicle();
  let tank = &vehicle.tanks[1];
  for mass in [1.0e3, 7.7e3, 3.1e4, 5.99e4, 6.0e4]
  {
    let (index, fraction) = tank.locate(mass);
    let blend =
      tank.knots[index].integrals
        .blend(&tank.knots[index + 1].integrals, fraction);
    let direct = ShapeIntegrals::from_particles(&tank.particles(mass));
    assert!(close(blend.mass, mass, 1.0e-14));
    assert!(close(direct.mass, mass, 1.0e-14));
    for i in 0..FULL
    {
      for j in 0..FULL
      {
        let difference = blend.modal_mass[i][j] - direct.modal_mass[i][j];
        assert!(difference.abs() < 1.0e-12 * mass);
      }
    }
  }
  assert_eq!(tank.locate(0.0), (0, 0.0));
  assert_eq!(tank.locate(1.0e6), (4, 1.0));
}

#[test]
fn a_rigid_vehicle_needs_no_shapes()
{
  let mut parts = complete_parts();
  let rigid = FlightVehicleParts::<f64, 0>
  {
    structure: beam().structure::<FULL>(DRY_MASS, 1.8, 12).iter()
      .map(|particle| cosmos_dynamics::flexible_body::MassParticle
      {
        mass: particle.mass,
        position: particle.position,
        mode_shapes: [],
      })
      .collect(),
    structural_model:
      cosmos_dynamics::flexible_body::StructuralModel::new([], []).unwrap(),
    tanks: parts.tanks.drain(..)
      .map(|tank| TankParts { slosh: None, ..tank }).collect(),
    engines: parts.engines,
    aerodynamics: parts.aerodynamics,
    reaction_jets: None,
    sensor_station: 0.0,
    load_stations: vec![],
  };
  let vehicle = FlightVehicle::new(&rigid, &RigidShapes).unwrap();
  assert_eq!(vehicle.tanks[0].knots[2].slosh_mass, 0.0);
}

/// Each change alone turns a good vehicle into one that is refused by name.
#[test]
fn refuses_parts_that_do_not_fit()
{
  type Change = fn(&mut FlightVehicleParts<f64, FULL>);
  let cases: Vec<(Change, FlightVehicleError)> = vec![
    (|p| p.tanks = vec![p.tanks[0].clone(); 7],
      FlightVehicleError::TooMany("tanks")),
    (|p| p.engines = vec![p.engines[0]; 41],
      FlightVehicleError::TooMany("engines")),
    (|p| p.tanks[1].slosh = p.tanks[0].slosh,
      FlightVehicleError::SloshCoordinateTaken(0)),
    (|p| p.tanks[1].slosh = Some(SloshCoordinates { y: 2, z: 8 }),
      FlightVehicleError::SloshCoordinateTaken(8)),
    (|p| p.tanks[1].slosh = Some(SloshCoordinates { y: 4, z: 3 }),
      FlightVehicleError::SloshCoordinateTaken(4)),
    // Without its tank, a slosh coordinate moves nothing.
    (|p| p.tanks[1].slosh = None, FlightVehicleError::SingularMassMatrix),
    (|p| p.tanks[0].knots.truncate(1),
      FlightVehicleError::TankKnotCount { tank: 0 }),
    (|p| p.tanks[0].knots = vec![p.tanks[0].knots[0]; 13],
      FlightVehicleError::TankKnotCount { tank: 0 }),
    (|p| p.tanks[1].knots.swap(1, 2),
      FlightVehicleError::TankKnotsOutOfOrder { tank: 1 }),
    (|p| p.tanks[1].knots[0].mass = 0.0,
      FlightVehicleError::TankKnotsOutOfOrder { tank: 1 }),
    (|p| p.tanks[1].knots[0].mass = f64::NAN,
      FlightVehicleError::TankKnotsOutOfOrder { tank: 1 }),
    (|p| p.tanks[1].knots[3].baffle_damping_ratio = -0.01,
      FlightVehicleError::NegativeBaffleDamping { tank: 1 }),
    (|p| p.tanks[0].knots[5].mass = 1.0e7,
      FlightVehicleError::PropellantSlosh(
        cosmos_dynamics::propellant_slosh::PropellantSloshError
          ::MassOutsideTank)),
    (|p| p.engines[2].main_feed.fuel_tank = 2,
      FlightVehicleError::FeedOutOfRange { engine: 2 }),
    (|p| p.engines[2].landing_feed.fuel_tank = 0,
      FlightVehicleError::FeedOutOfRange { engine: 2 }),
    (|p| p.engines[1].exit_distance = -0.1,
      FlightVehicleError::NegativeExitDistance { engine: 1 }),
    (|p| p.engines[1].fixed_angles =
        GimbalAngles { pitch: f64::NAN, yaw: 0.0 },
      FlightVehicleError::NotFinite("engine mount")),
    (|p| for k in 0..3 { p.engines[k].gimbal_point[0] = 0.5; },
      FlightVehicleError::NoEngineAtStation),
    (|p| p.aerodynamics.as_mut().unwrap().strips.swap(3, 4),
      FlightVehicleError::StripsOutOfOrder),
    (|p| p.aerodynamics.as_mut().unwrap().maximum_wall_temperature = 0.0,
      FlightVehicleError::InvalidWallTemperature),
    (|p| p.load_stations.swap(3, 4),
      FlightVehicleError::LoadStationsOutOfOrder),
    (|p| p.load_stations.truncate(20),
      FlightVehicleError::LoadStationsTooShort),
    (|p| p.load_stations = (0..33).map(|k| 1.5 * k as f64).collect(),
      FlightVehicleError::TooMany("load stations")),
    (|p| p.sensor_station = f64::INFINITY,
      FlightVehicleError::NotFinite("station")),
  ];
  for (index, (change, expected)) in cases.iter().enumerate()
  {
    let mut parts = complete_parts();
    change(&mut parts);
    assert_eq!(
      FlightVehicle::new(&parts, &beam()).err(), Some(*expected),
      "case {index}");
  }
}

/// A tank without slosh may run empty. Its first knot then weighs nothing and
/// adds nothing, at the load stations too.
#[test]
fn an_empty_tank_adds_nothing()
{
  let complete = complete_parts();
  let mut tanks = complete.tanks;
  for tank in &mut tanks
  {
    tank.slosh = None;
    tank.knots[0].mass = 0.0;
  }
  let vehicle = FlightVehicle::<f64, 0>::new(&FlightVehicleParts
  {
    structure: tube(&RigidShapes, LENGTH, DRY_MASS, 1.8),
    structural_model: StructuralModel::new([], []).unwrap(),
    tanks,
    engines: complete.engines,
    aerodynamics: None,
    reaction_jets: None,
    sensor_station: 28.0,
    load_stations: complete.load_stations,
  }, &RigidShapes).unwrap();
  let knot = &vehicle.tanks[0].knots[0];
  assert_eq!(knot.load_station_mass, [0.0; LOAD_STATION_CAPACITY]);
  assert_eq!(knot.integrals.inertia, [[0.0; 3]; 3]);
  let empty = mass_properties(&vehicle, 1.0, &vehicle.dry_tanks());
  assert_eq!(empty.integrals.mass, vehicle.structure_integrals.mass);

  // Turning end over end pulls the vehicle straight and does not bend it.
  let motion = FlexibleState::<f64, 0>::rigid(
    [7.0e6, 0.0, 0.0], [0.0; 3], identity_quaternion(), [0.0, 0.2, 0.0]);
  let mut state = VehicleState::new(0.0, motion, vehicle.dry_tanks());
  let summary = fly(
    &vehicle, &deep_space(), &phase(0.01, 1, 0.01), &vacuum(), &mut state,
    hold(identity_quaternion(), 0.0));
  assert!(summary.bending_moment_envelope.iter().all(|m| *m < 1.0e-6));
}

/// What guidance knows of the engines is what the loads make of them: thrust in
/// vacuum and flow of those that burn, throttles that all of them have.
#[test]
fn the_capability_of_the_engines_is_their_sum()
{
  let mut parts = complete_parts();
  let other = &mut parts.engines[1].engine;
  other.minimum_throttle = 0.5;
  other.maximum_throttle = 0.9;
  let vehicle = FlightVehicle::new(&parts, &beam()).unwrap();
  let mut burns = [false; 40];
  assert!(vehicle.engine_capability(&burns).is_none());
  burns[..2].copy_from_slice(&[true; 2]);
  let total = vehicle.engine_capability(&burns).unwrap();
  let engine = &vehicle.engines[0].engine;
  // C_F p_c A_t and p_c A_t/c*.
  let thrust = engine.vacuum_thrust_coefficient * 1.0e7 * 0.056;
  assert!(close(total.vacuum_thrust, 2.0 * thrust, 1.0e-12));
  assert!(close(total.mass_flow, 2.0 * 1.0e7 * 0.056 / 1800.0, 1.0e-12));
  assert!(close(total.exit_area, 2.2, 1.0e-12));
  assert_eq!(total.minimum_throttle, 0.5);
  assert_eq!(total.maximum_throttle, 0.9);
}
