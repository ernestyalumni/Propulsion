//! Vehicles made up for the tests. None of them resembles a real one.

use cosmos_aerodynamics::body_loads::BodyAerodynamics;
use cosmos_aerodynamics::coefficients::AerodynamicCoefficients;
use cosmos_aerodynamics::flap::FlapSurface;
use cosmos_aerodynamics::stagnation_heating::{
  StagnationPoint, AIR_HEATING_COEFFICIENT,
};
use cosmos_aerodynamics::strip::{strips_along_profile, EndFace, Facing};
use cosmos_atmosphere::earth::us_standard_atmosphere_1976;
use cosmos_atmosphere::planet::Planet;
use cosmos_dynamics::attitude_control::{
  AttitudeCommand, PulsedJets, QuaternionFeedback, ENGINE_CAPACITY,
};
use cosmos_dynamics::flexible_body::{
  BeamSection, MassParticle, StructuralModel,
};
use cosmos_dynamics::gimbal::{GimbalActuator, GimbalAngles};
use cosmos_dynamics::propellant_slosh::TankGeometry;
use cosmos_numerical::quadrature::gauss_legendre::GaussLegendreRule;
use cosmos_propulsion::liquid_engine::flight_engine::{
  FlightEngine, FlightEngineParameters,
};
use cosmos_propulsion::liquid_engine::nozzle::separation::SeparationCriterion;

use crate::simulation::*;

/// A uniform beam whose shapes are Legendre polynomials of degree 2 and up.
/// They contain no rigid motion, and with a uniform mass they are orthogonal.
/// Coordinate `first + 2 k` bends in `y`, `first + 2 k + 1` in `z`.
#[derive(Clone, Copy, Debug)]
pub struct PolynomialBeam
{
  pub length: f64,
  pub first: usize,
  /// Shapes per plane.
  pub shapes: usize,
}

/// `P_n`, its first and its second derivative by the three-term recurrence.
pub fn legendre(n: usize, x: f64) -> [f64; 3]
{
  let (mut previous, mut current) = ([0.0; 3], [1.0, 0.0, 0.0]);
  for k in 1..=n
  {
    let (k1, k2) = ((2 * k - 1) as f64, (k - 1) as f64);
    let next = [
      (k1 * x * current[0] - k2 * previous[0]) / k as f64,
      (k1 * (current[0] + x * current[1]) - k2 * previous[1]) / k as f64,
      (k1 * (2.0 * current[1] + x * current[2]) - k2 * previous[2])
        / k as f64,
    ];
    (previous, current) = (current, next);
  }
  current
}

impl PolynomialBeam
{
  pub fn curvature(&self, shape: usize, station: f64) -> f64
  {
    let ratio = 2.0 / self.length;
    legendre(shape + 2, ratio * station - 1.0)[2] * ratio * ratio
  }

  /// `K_ij`, the integral of `EI v_i'' v_j''`, and `beta K`.
  pub fn structural_model<const N: usize>(
    &self,
    bending_stiffness: f64,
    damping_time: f64) -> StructuralModel<f64, N>
  {
    let rule = GaussLegendreRule::<f64>::new(32).unwrap();
    let mut stiffness = [[0.0; N]; N];
    for i in 0..self.shapes
    {
      for j in 0..=i
      {
        let value = bending_stiffness * rule.integrate(
          |x| self.curvature(i, x) * self.curvature(j, x), 0.0, self.length);
        for plane in 0..2
        {
          let row = self.first + 2 * i + plane;
          let column = self.first + 2 * j + plane;
          stiffness[row][column] = value;
          stiffness[column][row] = value;
        }
      }
    }
    let damping = stiffness.map(|row| row.map(|x| damping_time * x));
    StructuralModel::new(stiffness, damping).unwrap()
  }

  /// Rings at Gauss points: every integral of a uniform tube is exact.
  pub fn structure<const N: usize>(
    &self,
    mass: f64,
    radius_of_gyration: f64,
    points: usize) -> Vec<MassParticle<f64, N>>
  {
    let rule = GaussLegendreRule::<f64>::new(points).unwrap();
    let mut particles = Vec::new();
    for (&node, &weight) in rule.nodes().iter().zip(rule.weights())
    {
      let section = VehicleShapes::<f64, N>::section(
        self, 0.5 * self.length * (1.0 + node)).unwrap();
      particles.extend(section.ring_of_particles::<4>(
        0.5 * mass * weight, radius_of_gyration).unwrap());
    }
    particles
  }
}

impl<const N: usize> VehicleShapes<f64, N> for PolynomialBeam
{
  fn section(&self, station: f64) -> Option<BeamSection<f64, N>>
  {
    let ratio = 2.0 / self.length;
    let mut section = BeamSection::undeformed(station);
    for shape in 0..self.shapes
    {
      let [value, slope, _] = legendre(shape + 2, ratio * station - 1.0);
      let index = self.first + 2 * shape;
      section.lateral_y[index] = value;
      section.slope_y[index] = slope * ratio;
      section.lateral_z[index + 1] = value;
      section.slope_z[index + 1] = slope * ratio;
    }
    Some(section)
  }
}

/// An engine of 1.0 MN in vacuum with round numbers.
pub fn engine() -> FlightEngine<f64>
{
  FlightEngine::new(FlightEngineParameters
  {
    design_chamber_pressure: 1.0e7,
    throat_area: 0.056,
    exit_area: 1.1,
    characteristic_velocity: 1800.0,
    heat_capacity_ratio: 1.2,
    thrust_coefficient_efficiency: 0.98,
    mixture_ratio: 3.0,
    minimum_throttle: 0.4,
    maximum_throttle: 1.0,
    throttle_time_constant: 0.2,
    separation_criterion: SeparationCriterion::stark(),
  }).unwrap()
}

pub fn gimbal() -> GimbalActuator<f64>
{
  GimbalActuator::new(20.0, 0.8, 0.15, 0.3).unwrap()
}

pub fn installation(gimbal_point: [f64; 3]) -> EngineInstallation<f64>
{
  let feed = PropellantFeed { oxidizer_tank: 0, fuel_tank: 1 };
  EngineInstallation
  {
    engine: engine(),
    gimbal_point,
    actuator: Some(gimbal()),
    fixed_angles: GimbalAngles::zero(),
    exit_distance: 2.0,
    main_feed: feed,
    landing_feed: feed,
  }
}

/// A tank of radius 2.5 m, filled to `most` kilograms at the last of `count`
/// knots.
pub fn tank(
  base_station: f64,
  density: f64,
  least: f64,
  most: f64,
  count: usize,
  slosh: Option<SloshCoordinates>) -> TankParts<f64>
{
  let geometry = TankGeometry::new(2.5, 1.0, 14.0, 1.0).unwrap();
  let knots = (0..count).map(|k| TankKnotParts
  {
    mass: least + (most - least) * k as f64 / (count - 1) as f64,
    baffle_damping_ratio: 0.01,
  }).collect();
  TankParts
  {
    geometry,
    base_station,
    density,
    kinematic_viscosity: 2.0e-7,
    surface_tension: 0.013,
    slosh,
    knots,
  }
}

pub const LENGTH: f64 = 40.0;
pub const DRY_MASS: f64 = 3.0e4;

/// Coordinates 0 to 3 belong to slosh, 4 to 7 to two bending shapes per plane.
pub const FULL: usize = 8;

pub fn beam() -> PolynomialBeam
{
  PolynomialBeam { length: LENGTH, first: 4, shapes: 2 }
}

pub fn aerodynamic_parts() -> AerodynamicParts<f64>
{
  let stations: Vec<f64> = (0..=16).map(|k| 2.5 * k as f64).collect();
  let radii: Vec<f64> = stations.iter()
    .map(|&x| if x <= 30.0 { 2.5 } else { 2.5 * (1.0 - (x - 30.0) / 12.5) })
    .collect();
  let flap = |side: f64| ControlSurface
  {
    geometry: ControlSurfaceGeometry::Flap(FlapSurface::new(
      12.0, 3.0, 4.0, 1.5, [4.0, side * 2.5, 0.0], [side, 0.0, 0.0],
      [0.0, side, 0.0]).unwrap()),
    attachment_station: 4.0,
    actuator: SurfaceActuator::new(0.1, 0.4, -0.3, 1.4).unwrap(),
  };
  AerodynamicParts
  {
    body: BodyAerodynamics::new(
      5.0, LENGTH, AerodynamicCoefficients::published()).unwrap(),
    strips: strips_along_profile(&stations, &radii).unwrap(),
    end_faces: vec![
      EndFaceInstallation
      {
        face: EndFace::new(0.0, 2.5, Facing::Aft).unwrap(),
        engine_station: Some(0.0),
      },
      EndFaceInstallation
      {
        face: EndFace::new(LENGTH, 0.5, Facing::Forward).unwrap(),
        engine_station: None,
      }],
    surfaces: vec![flap(1.0), flap(-1.0)],
    stagnation_point: Some(StagnationPoint::new(
      AIR_HEATING_COEFFICIENT, 2.5, 0.8).unwrap()),
    maximum_wall_temperature: 1500.0,
  }
}

/// Three engines, two sloshing tanks, bending, two flaps and jets.
pub fn complete_parts() -> FlightVehicleParts<f64, FULL>
{
  let beam = beam();
  let slosh = |y, z| Some(SloshCoordinates { y, z });
  FlightVehicleParts
  {
    structure: beam.structure(DRY_MASS, 1.8, 12),
    structural_model: beam.structural_model(6.0e9, 1.0e-3),
    tanks: vec![
      tank(2.0, 1100.0, 2.0e3, 1.8e5, 6, slosh(0, 1)),
      tank(20.0, 420.0, 1.0e3, 6.0e4, 6, slosh(2, 3))],
    engines: vec![
      installation([0.0, 1.0, 0.0]), installation([0.0, -1.0, 0.0]),
      installation([0.0, 0.0, 1.0])],
    aerodynamics: Some(aerodynamic_parts()),
    reaction_jets: Some(ReactionJets
    {
      station: 30.0,
      jets: PulsedJets::new([2.0e3, 2.0e4, 2.0e4], 0.02, 0.1).unwrap(),
    }),
    sensor_station: 28.0,
    load_stations: (0..=20).map(|k| 2.0 * k as f64).collect(),
  }
}

pub fn complete_vehicle() -> FlightVehicle<f64, FULL>
{
  FlightVehicle::new(&complete_parts(), &beam()).unwrap()
}

/// The same beam with every shape in the `x`, `y` plane: coordinate k has the
/// degree k + 2.
#[derive(Clone, Copy, Debug)]
pub struct PlanarBeam
{
  pub length: f64,
}

impl<const N: usize> VehicleShapes<f64, N> for PlanarBeam
{
  fn section(&self, station: f64) -> Option<BeamSection<f64, N>>
  {
    let ratio = 2.0 / self.length;
    let mut section = BeamSection::undeformed(station);
    for i in 0..N
    {
      let [value, slope, _] = legendre(i + 2, ratio * station - 1.0);
      section.lateral_y[i] = value;
      section.slope_y[i] = slope * ratio;
    }
    Some(section)
  }
}

impl PlanarBeam
{
  pub fn structural_model<const N: usize>(
    &self,
    bending_stiffness: f64) -> StructuralModel<f64, N>
  {
    let rule = GaussLegendreRule::<f64>::new(32).unwrap();
    let ratio = 2.0 / self.length;
    let curvature =
      |i: usize, x: f64| legendre(i + 2, ratio * x - 1.0)[2] * ratio * ratio;
    let mut stiffness = [[0.0; N]; N];
    for i in 0..N
    {
      for j in 0..=i
      {
        stiffness[i][j] = bending_stiffness * rule.integrate(
          |x| curvature(i, x) * curvature(j, x), 0.0, self.length);
        stiffness[j][i] = stiffness[i][j];
      }
    }
    StructuralModel::new(stiffness, [[0.0; N]; N]).unwrap()
  }
}

/// Rings at Gauss points of a uniform tube with the shapes of `shapes`.
pub fn tube<const N: usize>(
  shapes: &impl VehicleShapes<f64, N>,
  length: f64,
  mass: f64,
  radius_of_gyration: f64) -> Vec<MassParticle<f64, N>>
{
  let rule = GaussLegendreRule::<f64>::new(20).unwrap();
  rule.nodes().iter().zip(rule.weights())
    .flat_map(|(&node, &weight)| {
      shapes.section(0.5 * length * (1.0 + node)).unwrap()
        .ring_of_particles::<4>(0.5 * mass * weight, radius_of_gyration)
        .unwrap()
    })
    .collect()
}

/// Two tanks whose content weighs nothing to speak of, for engines that must
/// draw from something.
pub fn weightless_tanks() -> Vec<TankParts<f64>>
{
  vec![
    tank(2.0, 1000.0, 1.0e-6, 2.0e-6, 2, None),
    tank(20.0, 1000.0, 1.0e-6, 2.0e-6, 2, None)]
}

/// An engine that uses next to nothing: its characteristic velocity is 10^18
/// m/s. `thrust` in vacuum at full throttle, N.
pub fn frugal_engine(thrust: f64) -> FlightEngine<f64>
{
  let parameters = FlightEngineParameters
  {
    design_chamber_pressure: 1.0e7,
    throat_area: 0.05,
    exit_area: 1.0,
    characteristic_velocity: 1.0e18,
    heat_capacity_ratio: 1.2,
    thrust_coefficient_efficiency: 1.0,
    mixture_ratio: 3.0,
    minimum_throttle: 0.1,
    maximum_throttle: 1.0,
    throttle_time_constant: 0.2,
    separation_criterion: SeparationCriterion::stark(),
  };
  let one = FlightEngine::new(parameters).unwrap();
  let pressure = thrust / (one.vacuum_thrust_coefficient * 0.05);
  FlightEngine::new(FlightEngineParameters
    { design_chamber_pressure: pressure, ..parameters }).unwrap()
}

pub fn earth() -> FlightEnvironment<f64>
{
  FlightEnvironment::calm(Planet::earth(), us_standard_atmosphere_1976())
}

/// No gravity to speak of; without air when the density factor is zero.
pub fn deep_space() -> FlightEnvironment<f64>
{
  let planet = Planet::new(1.0e-9, 1.0e6, 0.0, 0.0, 0.0, 9.8).unwrap();
  FlightEnvironment::calm(planet, us_standard_atmosphere_1976())
}

/// So large that its surface is flat and its gravity uniform, 9.8 m/s^2.
pub fn flat_planet() -> FlightEnvironment<f64>
{
  let radius = 1.0e9;
  let planet =
    Planet::new(9.8 * radius * radius, radius, 0.0, 0.0, 0.0, 9.8).unwrap();
  FlightEnvironment::calm(planet, us_standard_atmosphere_1976())
}

pub fn vacuum() -> FlightDispersions<f64>
{
  FlightDispersions { density: 0.0, ..FlightDispersions::none() }
}

pub fn feedback(natural_frequency: f64) -> AttitudeController<f64>
{
  feedback_with(natural_frequency, 0.8)
}

/// The same loop on every axis, with limits that nothing reaches.
pub fn feedback_with(natural_frequency: f64, damping_ratio: f64)
  -> AttitudeController<f64>
{
  AttitudeController::without_filters(QuaternionFeedback::new(
    [natural_frequency; 3], [damping_ratio; 3], [10.0; 3], [100.0; 3])
    .unwrap())
}

/// Nothing steers.
pub fn no_effectors() -> EffectorSettings<f64>
{
  EffectorSettings
  {
    uses_engines: false,
    uses_surfaces: false,
    uses_jets: false,
    neutral_deflection: [0.0; SURFACE_CAPACITY],
    compensates_aerodynamic_torque: false,
  }
}

pub fn phase(control_period: f64, steps: usize, duration: f64)
  -> PhaseSettings<f64>
{
  PhaseSettings
  {
    control_period,
    steps_per_period: steps,
    controller: feedback(1.0),
    effectors: no_effectors(),
    feed: FeedSelection::Main,
    // Half a period early, so that rounding of the time does not matter.
    latest_time: duration - 0.5 * control_period,
  }
}

/// Holds an attitude with one throttle for all engines.
pub fn hold(attitude: [f64; 4], throttle: f64) -> FlightCommand<f64>
{
  FlightCommand
  {
    attitude: AttitudeCommand::hold(attitude),
    throttle: [throttle; ENGINE_CAPACITY],
  }
}

/// Flies until the time limit with a constant command.
pub fn fly<const N: usize>(
  vehicle: &FlightVehicle<f64, N>,
  environment: &FlightEnvironment<f64>,
  settings: &PhaseSettings<f64>,
  dispersions: &FlightDispersions<f64>,
  state: &mut VehicleState<f64, N>,
  command: FlightCommand<f64>) -> FlightSummary<f64>
{
  let mut summary = FlightSummary::new();
  let status = fly_phase(
    vehicle, environment, settings, dispersions, state,
    |_, _, _: &mut ()| command, |_, _, _| false, &mut (), &mut NoRecorder,
    &mut summary, usize::MAX);
  assert_eq!(status, PhaseStatus::TimeLimit);
  summary
}

/// Stiff, with one sloshing tank whose base is at `base_station` (m), an engine
/// on the axis that uses nothing, and no damping.
pub fn slosh_vehicle(base_station: f64) -> FlightVehicle<f64, 2>
{
  let mut tanks = weightless_tanks();
  tanks[0] = TankParts
  {
    kinematic_viscosity: 0.0,
    ..tank(
      base_station, 1100.0, 1.0e3, 1.8e5, 10,
      Some(SloshCoordinates { y: 0, z: 1 }))
  };
  for knot in &mut tanks[0].knots
  {
    knot.baffle_damping_ratio = 0.0;
  }
  let mut engine = installation([0.0; 3]);
  engine.engine = frugal_engine(2.0e6);
  FlightVehicle::new(&FlightVehicleParts
  {
    structure: tube(&RigidShapes, LENGTH, 6.0e4, 1.8),
    structural_model: StructuralModel::new([[0.0; 2]; 2], [[0.0; 2]; 2])
      .unwrap(),
    tanks,
    engines: vec![engine],
    aerodynamics: None,
    reaction_jets: None,
    sensor_station: 0.0,
    load_stations: vec![],
  }, &RigidShapes).unwrap()
}
