//! One vehicle becomes two.

use cosmos_dynamics::flexible_body::{
  angular_momentum, linear_momentum, BeamSection, FlexibleState, MassParticle,
};
use cosmos_dynamics::gimbal::GimbalState;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, identity_quaternion, norm, quaternion_from_axis_angle, subtract,
};

use super::synthetic::*;
use crate::simulation::*;

/// The shapes of the whole beam seen from a point `origin` m up its axis, with
/// coordinates 2 to 5 for bending.
#[derive(Clone, Copy, Debug)]
struct PartOfBeam
{
  origin: f64,
}

impl VehicleShapes<f64, 6> for PartOfBeam
{
  fn section(&self, station: f64) -> Option<BeamSection<f64, 6>>
  {
    let whole = PolynomialBeam { length: LENGTH, first: 2, shapes: 2 };
    let mut section =
      VehicleShapes::<f64, 6>::section(&whole, station + self.origin)?;
    section.station = station;
    Some(section)
  }
}

fn part(
  whole: &FlightVehicleParts<f64, FULL>,
  origin: f64,
  structure: core::ops::Range<usize>,
  tank: usize,
  engines: &[usize]) -> FlightVehicle<f64, 6>
{
  let shapes = PartOfBeam { origin };
  let own_tank = TankParts
  {
    base_station: whole.tanks[tank].base_station - origin,
    slosh: Some(SloshCoordinates { y: 0, z: 1 }),
    ..whole.tanks[tank].clone()
  };
  let structure = whole.structure[structure].iter().map(|particle| {
    let [x, y, z] = particle.position;
    let point = shapes.section(x - origin).unwrap().point(y, z);
    MassParticle::new(particle.mass, &point).unwrap()
  }).collect();
  // The engines need a second tank to draw from.
  let mut tanks = vec![own_tank];
  let mut installations = vec![];
  if !engines.is_empty()
  {
    tanks.push(TankParts { slosh: None, ..whole.tanks[2].clone() });
    for &engine in engines
    {
      let feed = PropellantFeed { oxidizer_tank: 0, fuel_tank: 1 };
      installations.push(EngineInstallation
        { main_feed: feed, landing_feed: feed, ..whole.engines[engine] });
    }
  }
  FlightVehicle::new(&FlightVehicleParts
  {
    structure,
    structural_model: PolynomialBeam
      { length: LENGTH, first: 2, shapes: 2 }.structural_model(6.0e9, 1.0e-3),
    tanks,
    engines: installations,
    aerodynamics: None,
    reaction_jets: None,
    sensor_station: 5.0,
    load_stations: vec![],
  }, &shapes).unwrap()
}

#[test]
fn a_separation_keeps_momentum_and_everything_else()
{
  let mut parts = complete_parts();
  parts.aerodynamics = None;
  parts.tanks.push(tank(1.0, 420.0, 5.0e2, 2.0e3, 2, None));
  for engine in &mut parts.engines
  {
    engine.main_feed.fuel_tank = 2;
    engine.landing_feed.fuel_tank = 2;
  }
  let whole = FlightVehicle::new(&parts, &beam()).unwrap();
  // Rings of four at twelve stations: half of them are behind 20 m.
  let lower = part(&parts, 0.0, 0..24, 0, &[2, 0]);
  let upper = part(&parts, 19.0, 24..48, 1, &[]);

  let mut motion = FlexibleState::rigid(
    [6.5e6, 2.0e5, -3.0e4], [900.0, 1500.0, -200.0],
    quaternion_from_axis_angle(&[0.6, 0.0, 0.8], 0.9), [0.02, -0.05, 0.03]);
  motion.generalized_displacement =
    [0.2, -0.1, 0.1, 0.05, 0.03, -0.02, 0.01, 0.015];
  motion.generalized_velocity =
    [-0.1, 0.2, 0.05, 0.1, 0.2, -0.3, 0.15, 0.1];
  let mut propellant = [0.0; TANK_CAPACITY];
  propellant[..3].copy_from_slice(&[1.23e4, 5.5e4, 1.1e3]);
  let mut state = VehicleState::new(140.0, motion, propellant);
  state.chamber_pressure[..3].copy_from_slice(&[1.0e6, 2.0e6, 3.0e6]);
  state.gimbal[2] =
    GimbalState { pitch: 0.01, yaw: 0.02, pitch_rate: 0.1, yaw_rate: 0.0 };
  state.engine_is_lost[0] = true;
  state.tank_is_dry[2] = true;
  state.control_periods = 77;
  state.turbulence.second = [0.3, -0.2, 0.1];
  state.turbulence_draws = 9;

  let dry_mass = 1.02;
  let first = separate(&whole, &state, dry_mass, &SeparatedPart
  {
    vehicle: &lower,
    structure: 0..24,
    tanks: &[0, 2],
    engines: &[2, 0],
    surfaces: &[],
  }).unwrap();
  let second = separate(&whole, &state, dry_mass, &SeparatedPart
  {
    vehicle: &upper,
    structure: 24..48,
    tanks: &[1],
    engines: &[],
    surfaces: &[],
  }).unwrap();

  let integrals = |vehicle: &FlightVehicle<f64, 6>,
    state: &VehicleState<f64, 6>| {
    mass_properties(vehicle, dry_mass, &state.propellant).integrals
  };
  let before = mass_properties(&whole, dry_mass, &propellant).integrals;
  let (a, b) = (integrals(&lower, &first), integrals(&upper, &second));
  assert!(((a.mass + b.mass) / before.mass - 1.0).abs() < 1.0e-13);
  let linear = add(
    &linear_momentum(&a, &first.motion), &linear_momentum(&b, &second.motion));
  let expected = linear_momentum(&before, &state.motion);
  assert!(norm(&subtract(&linear, &expected)) < 1.0e-11 * norm(&expected));
  let angular = add(
    &angular_momentum(&a, &first.motion),
    &angular_momentum(&b, &second.motion));
  let expected = angular_momentum(&before, &state.motion);
  assert!(norm(&subtract(&angular, &expected)) < 1.0e-11 * norm(&expected));

  // The shapes are the same functions, so the coordinates go on as they are.
  for (part, slosh) in [(&first, 0), (&second, 2)]
  {
    let (own, old) = (&part.motion.generalized_displacement,
      &state.motion.generalized_displacement);
    for i in 0..2
    {
      assert!((own[i] - old[slosh + i]).abs() < 1.0e-7, "{own:?} {old:?}");
    }
    for i in 0..4
    {
      assert!((own[2 + i] - old[4 + i]).abs() < 1.0e-7, "{own:?} {old:?}");
    }
  }
  assert_eq!(first.propellant[..2], [1.23e4, 1.1e3]);
  assert_eq!(first.chamber_pressure[..2], [3.0e6, 1.0e6]);
  assert_eq!(first.gimbal[0], state.gimbal[2]);
  assert_eq!(first.engine_is_lost[..2], [false, true]);
  assert_eq!(first.tank_is_dry[..2], [false, true]);
  assert_eq!((second.time, second.control_periods), (140.0, 77));
  // No draw is used twice.
  assert_eq!(
    (second.turbulence, second.turbulence_draws), (state.turbulence, 9));

  let refuse = |part: SeparatedPart<f64, 6>| {
    separate(&whole, &state, dry_mass, &part).unwrap_err()
  };
  let good = SeparatedPart
  {
    vehicle: &upper,
    structure: 24..48,
    tanks: &[1],
    engines: &[],
    surfaces: &[],
  };
  let mismatch = SeparationError::PartsDoNotMatch;
  assert_eq!(
    refuse(SeparatedPart { structure: 24..47, ..good.clone() }), mismatch);
  assert_eq!(
    refuse(SeparatedPart { structure: 25..49, ..good.clone() }), mismatch);
  assert_eq!(refuse(SeparatedPart { tanks: &[3], ..good.clone() }), mismatch);
  assert_eq!(refuse(SeparatedPart { engines: &[0], ..good.clone() }), mismatch);
  assert_eq!(
    refuse(SeparatedPart { tanks: &[0], ..good }),
    SeparationError::TanksDiffer { tank: 0 });
}

/// A part that is the whole, with its flaps counted the other way round.
#[test]
fn surfaces_keep_their_deflections()
{
  let whole = complete_vehicle();
  let mut parts = complete_parts();
  parts.aerodynamics.as_mut().unwrap().surfaces.reverse();
  let same = FlightVehicle::new(&parts, &beam()).unwrap();
  let motion = FlexibleState::rigid(
    [7.0e6, 0.0, 0.0], [10.0, 20.0, 30.0], identity_quaternion(),
    [0.1, 0.2, 0.3]);
  let mut state = VehicleState::new(1.0, motion, whole.full_tanks());
  state.deflection[..2].copy_from_slice(&[0.2, 0.7]);
  let part = |surfaces| SeparatedPart
  {
    vehicle: &same,
    structure: 0..whole.structure.len(),
    tanks: &[0, 1],
    engines: &[0, 1, 2],
    surfaces,
  };
  let result = separate(&whole, &state, 1.0, &part(&[1, 0])).unwrap();
  assert_eq!(result.deflection[..2], [0.7, 0.2]);
  assert!(norm(&subtract(&result.motion.velocity, &motion.velocity)) < 1.0e-9);
  for wrong in [&[0][..], &[0, 2][..]]
  {
    assert_eq!(
      separate(&whole, &state, 1.0, &part(wrong)).unwrap_err(),
      SeparationError::PartsDoNotMatch);
  }
}
