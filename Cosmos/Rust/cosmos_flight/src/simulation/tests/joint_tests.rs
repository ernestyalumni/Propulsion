//! Where two modules meet: flow and mass, exhaust and base, propellant and
//! tank, dispersions and vehicle. Every test here was written after a change of
//! that place went unnoticed.

use cosmos_aerodynamics::axial_force::EngineExhaust;
use cosmos_aerodynamics::grid_fin::GridFin;
use cosmos_atmosphere::mars;
use cosmos_atmosphere::planet::{
  position_from_geodetic, surface_frame_velocity, GeodeticPosition, Planet,
};
use cosmos_atmosphere::wind::{
  DrydenState, EarthTurbulence, TurbulenceSeverity, WindProfile,
};
use cosmos_dynamics::flexible_body::{
  BeamSection, FlexibleState, InternalFlow, StructuralModel,
};
use cosmos_dynamics::propellant_slosh::lateral_slosh::SURFACE_TILT_LIMIT;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, cross, dot, identity_quaternion, norm, quaternion_from_axis_angle,
  scale, subtract,
};

use super::synthetic::*;
use crate::simulation::tank::FlightTank;
use crate::simulation::effectors::{
  advance_effectors, effectors_now, EffectorCommand,
};
use crate::simulation::loads::{
  aerodynamic_environment, aerodynamic_loads, slosh_acceleration,
  vehicle_loads, AerodynamicFactors, LoadItems, NoLoadItems, StepConditions,
  VehicleLoads,
};
use crate::simulation::mass_properties::internal_flow;
use crate::simulation::*;

const GROUND: f64 = 6_378_137.0;

fn loads_of<const N: usize>(
  vehicle: &FlightVehicle<f64, N>,
  environment: &FlightEnvironment<f64>,
  dispersions: &FlightDispersions<f64>,
  state: &VehicleState<f64, N>) -> VehicleLoads<f64, N>
{
  let mass = mass_properties(vehicle, dispersions.dry_mass, &state.propellant);
  vehicle_loads(
    &StepConditions
    {
      vehicle, environment, dispersions, mass: &mass,
      internal_flow: InternalFlow::zero(), jet_couple: [0.0; 3],
      turbulence: None,
    },
    &effectors_now(vehicle, state), &state.motion, None, &mut NoLoadItems)
}

/// At `altitude` (m) above the equator with the nose up, rising at `speed`.
fn rising(altitude: f64, speed: f64) -> FlexibleState<f64, FULL>
{
  let radius = GROUND + altitude;
  FlexibleState::rigid(
    [radius, 0.0, 0.0], [speed, 7.292115e-5 * radius, 0.0],
    identity_quaternion(), [0.0; 3])
}

/// What flows inside is what the mass properties lose, and what leaves at the
/// exits: momentum d(first moment)/dt + sum f r, and the same for the products
/// x x' that make the inertia. The rates come from a small change of the
/// propellant.
#[test]
fn the_internal_flow_is_the_rate_of_the_mass_properties()
{
  let vehicle = complete_vehicle();
  let mut propellant = vehicle.full_tanks();
  propellant[0] = 1.0e5;
  propellant[1] = 3.0e4;
  let mut engine_flow = [0.0; 40];
  engine_flow[..3].copy_from_slice(&[300.0, 200.0, 100.0]);
  let mut tank_flow = [0.0; TANK_CAPACITY];
  tank_flow[..2].copy_from_slice(&[450.0, 150.0]);
  let flow =
    internal_flow(&vehicle, &propellant, &tank_flow, &engine_flow).unwrap();
  let h = 0.1;
  let at = |time: f64| {
    let mut then = propellant;
    then[0] -= tank_flow[0] * time;
    then[1] -= tank_flow[1] * time;
    mass_properties(&vehicle, 1.0, &then).integrals
  };
  let (before, after) = (at(-h), at(h));
  let rate = |a: f64, b: f64| (b - a) / (2.0 * h);
  // Nothing is made or lost: what the tanks lose goes out of the exits.
  assert!((rate(before.mass, after.mass) + 600.0).abs() < 1.0e-6);
  assert!(flow.net_mass_rate.abs() < 1.0e-9);
  // The exits are 2 m behind the gimbals.
  let exits = [[-2.0, 1.0, 0.0], [-2.0, -1.0, 0.0], [-2.0, 0.0, 1.0]];
  for i in 0..3
  {
    let leaves: f64 =
      exits.iter().zip(&engine_flow).map(|(r, f)| f * r[i]).sum();
    let expected =
      rate(before.first_moment[i], after.first_moment[i]) + leaves;
    assert!((flow.relative_momentum[i] - expected).abs() < 1.0e-5, "{i}");
    for j in 0..3
    {
      let leaves: f64 = exits.iter().zip(&engine_flow).map(|(r, f)| {
        let diagonal = if i == j { dot(r, r) } else { 0.0 };
        f * (diagonal - r[i] * r[j])
      }).sum();
      let expected =
        rate(before.inertia[i][j], after.inertia[i][j]) + leaves;
      assert!(
        (flow.inertia_rate[i][j] - expected).abs() < 1.0e-3, "{i} {j}");
    }
  }
}

/// A factor on the dry mass is a structure whose every particle weighs more.
#[test]
fn a_heavier_structure_is_heavier_everywhere()
{
  let vehicle = complete_vehicle();
  let mut parts = complete_parts();
  for particle in &mut parts.structure
  {
    particle.mass *= 1.1;
  }
  let heavier = FlightVehicle::new(&parts, &beam()).unwrap();
  let propellant = vehicle.full_tanks();
  let found = mass_properties(&vehicle, 1.1, &propellant);
  let expected = mass_properties(&heavier, 1.0, &propellant);
  let close = |a: f64, b: f64| (a - b).abs() <= 1.0e-12 * b.abs().max(1.0);
  assert!(close(found.integrals.mass, expected.integrals.mass));
  for i in 0..FULL
  {
    for j in 0..FULL
    {
      assert!(close(
        found.geometric_stiffness[i][j], expected.geometric_stiffness[i][j]));
      assert!(close(
        found.integrals.modal_mass[i][j], expected.integrals.modal_mass[i][j]));
    }
  }
}

/// Half a step after a change of throttle the tanks hold what they lose in many
/// small steps.
#[test]
fn propellant_at_the_middle_of_a_step()
{
  let vehicle = complete_vehicle();
  let mut state =
    VehicleState::new(0.0, rising(1.0e5, 0.0), vehicle.full_tanks());
  state.chamber_pressure[..3].copy_from_slice(&[1.0e7, 4.0e6, 9.0e6]);
  let mut command = EffectorCommand::none();
  command.throttle[..3].copy_from_slice(&[0.5, 1.0, 0.0]);
  let advance = |state: &VehicleState<f64, FULL>, step: f64| {
    advance_effectors(
      &vehicle, state, &command, FeedSelection::Main,
      &FlightDispersions::none(), 0.0, step)
  };
  let step = 0.02;
  let once = advance(&state, step);
  for _ in 0..50
  {
    let small = advance(&state, step / 100.0);
    state.propellant = small.propellant_end;
    state.chamber_pressure = small.nodes[2].chamber_pressure;
  }
  for k in 0..2
  {
    let missed = once.propellant_middle[k] - state.propellant[k];
    // The change of the flow in half a step moves 0.1 kg; its curvature less.
    assert!(missed.abs() < 1.0e-3, "{k} {missed}");
  }
}

/// More chamber pressure is more thrust, in the same measure.
#[test]
fn the_thrust_factor_scales_the_thrust_in_vacuum()
{
  let vehicle = complete_vehicle();
  let mut state =
    VehicleState::new(0.0, rising(1.0e5, 0.0), vehicle.full_tanks());
  state.chamber_pressure[..3].copy_from_slice(&[1.0e7; 3]);
  let thrust = |factor: f64| {
    loads_of(&vehicle, &earth(),
      &FlightDispersions { thrust: factor, ..vacuum() }, &state).thrust[0]
  };
  assert!((thrust(1.05) / thrust(1.0) - 1.05).abs() < 1.0e-12);
}

/// The base feels the thrust and the exits of all engines that fire at its
/// station together.
#[test]
fn the_base_feels_every_engine_that_fires()
{
  let vehicle = complete_vehicle();
  let aerodynamics = vehicle.aerodynamics.as_ref().unwrap();
  let mut state =
    VehicleState::new(0.0, rising(5.0e3, 200.0), vehicle.full_tanks());
  state.chamber_pressure[..2].copy_from_slice(&[1.0e7; 2]);
  let none = FlightDispersions::none();
  let found = loads_of(&vehicle, &earth(), &none, &state);
  let air = |exits: f64| {
    let mut exhaust = [EngineExhaust::none(); ENGINE_SECTION_CAPACITY];
    exhaust[0] =
      EngineExhaust { thrust: found.thrust[0], exit_area: 1.1 * exits };
    aerodynamic_loads(
      aerodynamics, &state.motion, &found.air_velocity,
      &aerodynamic_environment(aerodynamics, &found.condition),
      &state.deflection, &exhaust, &AerodynamicFactors::nominal(),
      &mut NoLoadItems).force[0]
  };
  let drag = found.external_force[0] - found.thrust[0];
  assert!(drag < -1.0e4, "{drag}");
  assert!((air(2.0) - drag).abs() < 1.0e-9 * drag.abs());
  // With one exit the base has more area for its own pressure.
  let ratio = air(1.0) / drag;
  assert!((ratio - 1.0).abs() > 1.0e-6, "{ratio}");
}

#[derive(Default)]
struct Items(Vec<(f64, [f64; 3], [f64; 3])>);

impl LoadItems<f64> for Items
{
  fn add(&mut self, station: f64, force: &[f64; 3], torque: &[f64; 3])
  {
    self.0.push((station, *force, *torque));
  }
}

/// A grid fin pulls at its own position, not where it is attached.
#[test]
fn a_grid_fin_pulls_where_it_is()
{
  let mut parts = complete_parts();
  let position = [33.0, 0.0, 3.5];
  parts.aerodynamics.as_mut().unwrap().surfaces = vec![ControlSurface
  {
    geometry: ControlSurfaceGeometry::GridFin(
      GridFin::new(6.0, position, [0.0, 0.0, 1.0]).unwrap()),
    attachment_station: 32.0,
    actuator: SurfaceActuator::new(0.1, 0.4, -0.3, 1.4).unwrap(),
  }];
  let vehicle = FlightVehicle::new(&parts, &beam()).unwrap();
  let aerodynamics = vehicle.aerodynamics.as_ref().unwrap();
  let condition = earth().condition_at(
    &FlightDispersions::none(), None, &[GROUND + 5000.0, 0.0, 0.0],
    &[300.0, 7.292115e-5 * GROUND, 0.0]);
  let mut deflection = [0.0; SURFACE_CAPACITY];
  deflection[0] = 0.2;
  let mut items = Items::default();
  aerodynamic_loads(
    aerodynamics, &rising(5000.0, 300.0), &[300.0, 20.0, 0.0],
    &aerodynamic_environment(aerodynamics, &condition), &deflection,
    &[EngineExhaust::none(); ENGINE_SECTION_CAPACITY],
    &AerodynamicFactors::nominal(), &mut items);
  let (_, force, torque) =
    items.0.iter().find(|(station, _, _)| *station == 32.0).unwrap();
  let expected = cross(&position, force);
  assert!(force[0] < -1.0e4 && force[1].abs() > 1.0e4, "{force:?}");
  for i in 0..3
  {
    assert!(
      (torque[i] - expected[i]).abs() < 1.0e-9 * dot(force, force).sqrt(),
      "{torque:?} {expected:?}");
  }
}

/// Where the molecules hardly meet, there is no crossflow drag to change.
#[test]
fn thin_air_knows_no_crossflow_drag()
{
  let mut parts = complete_parts();
  parts.aerodynamics.as_mut().unwrap().surfaces.clear();
  let vehicle = FlightVehicle::new(&parts, &beam()).unwrap();
  let change = |altitude: f64| {
    let mut motion = rising(altitude, -100.0);
    motion.quaternion = quaternion_from_axis_angle(
      &[0.0, 1.0, 0.0], -core::f64::consts::FRAC_PI_2);
    let state = VehicleState::new(0.0, motion, vehicle.full_tanks());
    let force = |factor: f64| {
      loads_of(&vehicle, &earth(), &FlightDispersions
        { crossflow_drag: factor, ..FlightDispersions::none() }, &state)
        .external_force[2]
    };
    force(2.0) / force(1.0) - 1.0
  };
  assert!(change(1.0e4) > 0.9, "{}", change(1.0e4));
  assert!(change(1.6e5).abs() < 0.02, "{}", change(1.6e5));
}

/// The skin glows no hotter than the vehicle allows.
#[test]
fn the_wall_has_a_greatest_temperature()
{
  let vehicle = complete_vehicle();
  let aerodynamics = vehicle.aerodynamics.as_ref().unwrap();
  let wall = |speed: f64| {
    let condition = earth().condition_at(
      &FlightDispersions::none(), None, &[GROUND + 5.0e4, 0.0, 0.0],
      &[speed, 7.292115e-5 * (GROUND + 5.0e4), 0.0]);
    aerodynamic_environment(aerodynamics, &condition).wall_temperature
  };
  assert!(wall(300.0) > 200.0 && wall(300.0) < 400.0);
  assert_eq!(wall(5000.0), 1500.0);
}

/// The slosh model is left where the surface would tilt too far and where the
/// surface tension rules, each just past its limit.
#[test]
fn slosh_is_held_outside_its_model()
{
  let vehicle = slosh_vehicle(1.0);
  let mut propellant = vehicle.full_tanks();
  propellant[0] = 1.0e5;
  let mass = mass_properties(&vehicle, 1.0, &propellant);
  let slosh = mass.slosh[0].unwrap();
  let state = FlexibleState::<f64, 2>::rigid(
    [2.0e7, 0.0, 0.0], [0.0; 3], identity_quaternion(), [0.0; 3]);
  let mut node =
    effectors_now(&vehicle, &VehicleState::new(0.0, state, propellant));
  let design = vehicle.engines[0].engine.design_chamber_pressure;
  let held = |node: &_| {
    let found = vehicle_loads(
      &StepConditions
      {
        vehicle: &vehicle, environment: &deep_space(),
        dispersions: &vacuum(), mass: &mass,
        internal_flow: InternalFlow::zero(), jet_couple: [0.0; 3],
        turbulence: None,
      }, node, &state, None, &mut NoLoadItems);
    let center = scale(
      &mass.integrals.first_moment, 1.0 / mass.integrals.mass);
    (found.slosh_is_held[0], slosh_acceleration(
      &slosh, &mass, &found.total, &center, &[0.0; 3]))
  };
  // A pressure across the axis turns the vehicle about its centre of mass, so
  // the tilt at the tank differs from the angle of the thrust.
  node.chamber_pressure[0] = design;
  let tilt = |node: &_| {
    let (is_held, a) = held(node);
    (is_held, a[1].hypot(a[2]) / a[0])
  };
  node.thrust_direction[0] = [0.99, 0.1, 0.0];
  let per_angle = tilt(&node).1 / (0.1 / 0.99);
  for (share, expected) in [(0.98, false), (1.02, true)]
  {
    node.thrust_direction[0] =
      [1.0, share * SURFACE_TILT_LIMIT / per_angle, 0.0];
    let (is_held, found) = tilt(&node);
    assert!((found / (share * SURFACE_TILT_LIMIT) - 1.0).abs() < 1.0e-9);
    assert_eq!(is_held, expected, "{share}");
  }

  let least = slosh.minimum_axial_acceleration;
  assert!(least > 0.0);
  let full = 2.0e6 / mass.integrals.mass;
  node.thrust_direction[0] = [1.0, 0.0, 0.0];
  for (share, expected) in [(0.98, true), (1.02, false)]
  {
    node.chamber_pressure[0] = design * share * least / full;
    assert_eq!(held(&node).0, expected, "{share}");
  }
}

/// Between them the strips carry the axial force from the nose to the tail,
/// over a gap in the row as well.
#[test]
fn compression_crosses_a_gap_between_the_strips()
{
  let mut parts = complete_parts();
  parts.aerodynamics.as_mut().unwrap().strips.remove(6);
  let vehicle = FlightVehicle::new(&parts, &beam()).unwrap();
  let strips = &vehicle.aerodynamics.as_ref().unwrap().strips;
  let carried: f64 = strips.iter().map(|x| x.compressed_length).sum();
  assert!((carried - LENGTH).abs() < 1.0e-12, "{carried}");
}

/// Only the liquid of a tank moves in the one shape of this vehicle.
struct LiquidOnly;

impl VehicleShapes<f64, 1> for LiquidOnly
{
  fn section(&self, station: f64) -> Option<BeamSection<f64, 1>>
  {
    Some(BeamSection::undeformed(station))
  }

  fn liquid_section(
    &self,
    _tank: usize,
    station: f64) -> Option<BeamSection<f64, 1>>
  {
    let mut section = BeamSection::undeformed(station);
    section.axial[0] = 1.0;
    Some(section)
  }
}

/// The mass matrix must have an inverse with full and with dry tanks.
#[test]
fn a_shape_that_moves_nothing_when_dry_is_refused()
{
  for (least, is_refused) in [(0.0, true), (10.0, false)]
  {
    let parts = FlightVehicleParts::<f64, 1>
    {
      structure: tube(&LiquidOnly, LENGTH, DRY_MASS, 1.8),
      structural_model: StructuralModel::new([[1.0e3]], [[0.0]]).unwrap(),
      tanks: vec![tank(2.0, 1100.0, least, 1.0e5, 4, None)],
      engines: vec![],
      aerodynamics: None,
      reaction_jets: None,
      sensor_station: 0.0,
      load_stations: vec![],
    };
    let result = FlightVehicle::new(&parts, &LiquidOnly);
    assert_eq!(
      result.err(),
      is_refused.then_some(FlightVehicleError::SingularMassMatrix));
  }
}

/// The deflection of a rigid turn grows with the station, also for a particle
/// that stands for liquid and lies outside the tank.
struct TurnAboutZ;

impl VehicleShapes<f64, 1> for TurnAboutZ
{
  fn section(&self, station: f64) -> Option<BeamSection<f64, 1>>
  {
    let mut section = BeamSection::undeformed(station);
    section.lateral_y[0] = station;
    section.slope_y[0] = 1.0;
    Some(section)
  }
}

#[test]
fn particles_outside_the_tank_ride_on_a_lever()
{
  let parts = tank(2.0, 1100.0, 1.0e2, 1.0e5, 12, None);
  let table = FlightTank::<f64, 1>::new(
    &parts, 0, &TurnAboutZ, &[]).unwrap();
  let mut outside = 0;
  for particle in table.knots.iter().flat_map(|knot| &knot.particles)
  {
    let station = particle.position[0];
    outside += usize::from(!(2.0..=18.0).contains(&station));
    assert!((particle.mode_shapes[0][1] - station).abs() < 1.0e-12);
  }
  assert!(outside > 0);
}

/// Liquid that does not slosh keeps a token that swings as in a deep tank, and
/// liquid held sideways rests no farther out than the wall.
#[test]
fn the_springs_of_token_and_held_liquid()
{
  let mut parts = complete_parts();
  let geometry = parts.tanks[0].geometry;
  let height = geometry.height();
  let most = 1100.0 * geometry.volume_below(height);
  parts.tanks[0].knots.last_mut().unwrap().mass = most;
  let vehicle = FlightVehicle::new(&parts, &beam()).unwrap();
  let full = vehicle.tanks[0].knots.last().unwrap();
  let per_mass = full.slosh_stiffness_per_acceleration / full.slosh_mass;
  // The first zero of J_1'.
  assert!((per_mass - 1.841_183_781_340_66 / 2.5).abs() < 1.0e-12);
  let mut shallow = 0;
  for knot in &vehicle.tanks[0].knots
  {
    let free = knot.slosh_stiffness_per_acceleration / knot.slosh_mass;
    let held = knot.holding_stiffness_per_acceleration / knot.slosh_mass;
    shallow += usize::from(free < 1.0 / 2.5);
    assert!((held - free.max(1.0 / 2.5)).abs() < 1.0e-12, "{held} {free}");
  }
  assert!(shallow > 0);
}

/// Density, pressure and the mean free path go together, and turbulence counts
/// its height from the ground.
#[test]
fn the_dispersed_air_is_one_gas()
{
  let mut environment = earth();
  let at = |environment: &FlightEnvironment<f64>, density: f64| {
    environment.condition_at(
      &FlightDispersions { density, ..FlightDispersions::none() }, None,
      &[GROUND + 7.0e4, 0.0, 0.0], &[2000.0, 0.0, 0.0])
  };
  let (nominal, dense) = (at(&environment, 1.0), at(&environment, 1.25));
  let (a, b) = (nominal.atmosphere, dense.atmosphere);
  for (found, expected) in [
    (b.density / a.density, 1.25), (b.pressure / a.pressure, 1.25),
    (b.mean_free_path / a.mean_free_path, 0.8),
    (dense.dynamic_pressure / nominal.dynamic_pressure, 1.25),
    (b.temperature / a.temperature, 1.0), (dense.mach / nominal.mach, 1.0)]
  {
    assert!((found - expected).abs() < 1.0e-12, "{found} {expected}");
  }

  let model = EarthTurbulence::new(TurbulenceSeverity::Moderate, 0.5).unwrap();
  environment.turbulence = Some(TurbulenceModel::Earth(model));
  environment.ground_altitude = 1500.0;
  assert_eq!(
    environment.turbulence_parameters(1600.0),
    Some(model.parameters_at(100.0)));
}

/// An engine that is shut down goes out: its pressure does not fall for ever.
#[test]
fn an_engine_that_is_shut_down_goes_out()
{
  let vehicle = complete_vehicle();
  let mut state =
    VehicleState::new(0.0, rising(1.5e5, 0.0), vehicle.full_tanks());
  state.chamber_pressure[..3].copy_from_slice(&[1.0e7; 3]);
  fly(
    &vehicle, &earth(), &phase(0.05, 2, 1.0), &vacuum(), &mut state,
    hold(identity_quaternion(), 0.0));
  // exp(-1 / 0.2) of 10 MPa.
  assert!((state.chamber_pressure[0] / 6.737947e4 - 1.0).abs() < 1.0e-6);
  fly(
    &vehicle, &earth(), &phase(0.05, 2, 1.5), &vacuum(), &mut state,
    hold(identity_quaternion(), 0.0));
  assert_eq!(state.chamber_pressure[0], 0.0);
}

/// The impulse of the jets is the sum of their couples over the periods, not
/// over the steps.
#[test]
fn the_impulse_of_the_jets_is_their_couple_over_time()
{
  let vehicle = complete_vehicle();
  let mut settings = phase(0.1, 4, 3.0);
  settings.controller = feedback_with(0.3, 1.0);
  settings.effectors.uses_jets = true;
  let motion = FlexibleState::rigid(
    [7.0e6, 0.0, 0.0], [0.0; 3],
    quaternion_from_axis_angle(&[0.48, 0.6, 0.64], 0.1), [0.0; 3]);
  let mut state = VehicleState::new(0.0, motion, vehicle.dry_tanks());
  let mut history = TimeHistory::new(1);
  let mut summary = FlightSummary::new();
  let command = hold(identity_quaternion(), 0.0);
  fly_phase(
    &vehicle, &deep_space(), &settings, &vacuum(), &mut state,
    |_, _, _: &mut ()| command, |_, _, _| false, &mut (), &mut history,
    &mut summary, usize::MAX);
  let sum: f64 = history.samples.iter().map(|sample| {
    let couple = sample.effectors.jet_couple;
    0.1 * dot(&couple, &couple).sqrt()
  }).sum();
  assert!(sum > 1.0e3);
  assert!((summary.jet_impulse / sum - 1.0).abs() < 1.0e-12);
}

/// Wind has a direction to the last metre: over a pole the air is as finite as
/// elsewhere, and its speed is that of the profile.
#[test]
fn wind_blows_over_the_pole()
{
  let mut environment = earth();
  environment.wind = Some(
    WindProfile::new(&[0.0, 2.0e4], &[30.0, 30.0], &[0.4, 0.4]).unwrap());
  environment.turbulence = Some(TurbulenceModel::Earth(
    EarthTurbulence::new(TurbulenceSeverity::Severe, 0.5).unwrap()));
  for sign in [-1.0, 1.0]
  {
    let condition = environment.condition_at(
      &FlightDispersions::none(), None, &[0.0, 0.0, sign * 6.366e6],
      &[0.0; 3]);
    assert!((condition.airspeed - 30.0).abs() < 1.0e-9, "{condition:?}");
    let turbulent = environment.condition_at(
      &FlightDispersions::none(),
      Some(&DrydenState { first: [1.0; 3], second: [0.5; 3] }),
      &[0.0, 0.0, sign * 6.366e6], &[0.0; 3]);
    assert!(turbulent.airspeed.is_finite() && turbulent.airspeed > 0.0);
  }
}

/// Mars, broadside at 2 km/s: the first deceleration is the load of the air
/// that its atmosphere gives, and the vehicle flies on for a while.
#[test]
fn the_vehicle_flies_on_mars()
{
  let planet = Planet::mars().with_level_flattening();
  let environment =
    FlightEnvironment::calm(planet, mars::reference_atmosphere());
  let vehicle = complete_vehicle();
  let position = position_from_geodetic(&planet, &GeodeticPosition
    { latitude: 0.6, longitude: 0.3, altitude: 3.0e4 });
  let up = scale(&position, 1.0 / norm(&position));
  let east = [-(0.3_f64.sin()), 0.3_f64.cos(), 0.0];
  let velocity =
    add(&surface_frame_velocity(&planet, &position), &scale(&east, 2.0e3));
  // Nose up, belly to the east.
  let quaternion = quaternion_from_axis_angle(
    &scale(&cross(&[1.0, 0.0, 0.0], &up),
      1.0 / norm(&cross(&[1.0, 0.0, 0.0], &up))), up[0].acos());
  let state = VehicleState::new(0.0, FlexibleState::rigid(
    position, velocity, quaternion, [0.0; 3]), vehicle.full_tanks());
  let mut settings = phase(0.05, 5, 2.0);
  settings.controller = feedback(0.3);
  settings.effectors.uses_jets = true;
  let mut history = TimeHistory::new(1);
  let mut summary = FlightSummary::new();
  let command = hold(quaternion, 0.0);
  let mut end = state;
  let status = fly_phase(
    &vehicle, &environment, &settings, &FlightDispersions::none(), &mut end,
    |_, _, _: &mut ()| command, |_, _, _| false, &mut (), &mut history,
    &mut summary, usize::MAX);
  assert_eq!(status, PhaseStatus::TimeLimit);
  let first = &history.samples[0];
  // Of the centre of mass, ahead of O.
  let altitude = first.navigation.altitude;
  assert!(altitude > 3.0e4 + 5.0 && altitude < 3.0e4 + 30.0, "{altitude}");
  let air = environment.atmosphere.state_at_altitude(altitude);
  let mach = 2.0e3 / air.speed_of_sound;
  assert!((first.navigation.mach - mach).abs() < 1.0e-5 * mach);
  // Side of 40 m by 5 m less the nose; a drag coefficient between 1 and 2.
  let push = norm(&first.specific_force) * first.mass
    / first.navigation.dynamic_pressure;
  assert!(push > 170.0 && push < 400.0, "{push}");
  // The summary adds the heat up by trapezoids and keeps the greatest side
  // force.
  let heat: f64 = history.samples.windows(2)
    .map(|pair| 0.025 * (pair[0].heat_flux + pair[1].heat_flux)).sum();
  assert!(heat > 0.0 && (summary.heat_load / heat - 1.0).abs() < 1.0e-9);
  let side = history.samples.iter()
    .map(|x| x.specific_force[1].hypot(x.specific_force[2]))
    .fold(0.0, f64::max);
  assert!((summary.lateral_specific_force.value - side).abs() < 1.0e-12);
  // It loses speed at the rate that this push gives.
  let speed = |sample: &FlightSample<f64, FULL>| {
    dot(&east, &subtract(
      &sample.velocity, &surface_frame_velocity(&planet, &sample.position)))
  };
  let lost = (speed(first) - speed(&history.samples[4])) / 0.2;
  let ratio = lost / norm(&first.specific_force);
  assert!((ratio - 1.0).abs() < 0.05, "{ratio}");
}
