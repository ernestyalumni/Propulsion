// Temporary probe: the entry phase in the simulation. Not part of the library.
use cosmos_aerodynamics::environment::AerodynamicEnvironment;
use cosmos_atmosphere::earth::us_standard_atmosphere_1976;
use cosmos_atmosphere::planet::{east_north_up, position_from_geodetic, GeodeticPosition, Planet, geodetic_position};
use cosmos_dynamics::attitude_control::{AttitudeCommand, PulsedJets};
use cosmos_dynamics::flexible_body::FlexibleState;
use cosmos_flight::guidance::attitude_reference::attitude_from_wind_angles;
use cosmos_flight::guidance::descent::entry_corridor::{heat_flux_coefficient, EntryLimits, AIR_HEAT_TRANSFER_COEFFICIENT};
use cosmos_flight::guidance::descent::entry_guidance::{entry_guidance, EntryGuidance, EntryMemory};
use cosmos_flight::guidance::descent::entry_prediction::{EntryBounds, EntryVehicle};
use cosmos_flight::guidance::descent::landing_site::{LandingSite, site_motion};
use cosmos_flight::guidance::descent::lift_and_drag::LiftAndDrag;
use cosmos_flight::simulation::*;
use cosmos_flight::starship::aerodynamic_shape::{rigid_load, ship_aerodynamics};
use cosmos_flight::starship::data::ControlData;
use cosmos_flight::starship::linear_stability::attitude_controller;
use cosmos_flight::starship::vehicle::Starship;
use cosmos_numerical::interpolation::fixed_table::FixedTable;
use cosmos_numerical::linear_algebra::fixed_size::*;

const PERIOD: f64 = 0.02;

fn main()
{
  let args: Vec<String> = std::env::args().collect();
  let range: f64 = args.get(1).map_or(6.0e6, |s| s.parse().unwrap());
  let q_switch: f64 = args.get(2).map_or(200.0, |s| s.parse().unwrap());
  let jet: f64 = args.get(3).map_or(3.0e5, |s| s.parse().unwrap());
  let data = Starship::<f64>::version_3().unwrap();
  let mut shaped = data.ship_alone(false).unwrap();
  shaped.vehicle.reaction_jets = Some(PulsedJets::new([jet * 0.1, jet, jet], 0.0, PERIOD).unwrap());
  let vehicle = &shaped.vehicle;
  let mut propellant = vehicle.dry_tanks();
  propellant[2] = data.ship_tanks.oxygen_header.propellant_mass;
  propellant[3] = data.ship_tanks.methane_header.propellant_mass;
  let mass = mass_properties(vehicle, 1.0, &propellant);
  let m = mass.integrals.mass;
  let c = mass.integrals.first_moment.map(|x| x / m);
  let parts = ship_aerodynamics(&data.ship, &data.unpublished).unwrap();
  let atmosphere = us_standard_atmosphere_1976::<f64>();
  let planet = Planet::<f64>::earth();
  // lift and drag table at 60 degrees
  let alpha = 60.0_f64.to_radians();
  let cases = [(28.0e3, 700.0), (35.0e3, 1200.0), (45.0e3, 2500.0), (55.0e3, 4500.0), (65.0e3, 6000.0), (75.0e3, 7400.0)];
  let mut machs = vec![]; let mut lifts = vec![]; let mut drags = vec![];
  for (altitude, speed) in cases
  {
    let air = atmosphere.state_at_altitude(altitude);
    let q = 0.5 * air.density * speed * speed;
    let environment = AerodynamicEnvironment::new(air, 1200.0).unwrap();
    let velocity = [speed * alpha.cos(), 0.0, speed * alpha.sin()];
    let moment = |forward: f64| {
      let aft = 80.0 - forward;
      let d = [forward, forward, aft, aft].map(f64::to_radians);
      let load = rigid_load(&parts, &velocity, &d, &environment);
      (load.about(&c.map(|x| -x)).moment[1], load)
    };
    let (mut lo, mut hi) = (0.0, 80.0);
    let m0 = moment(0.0).0;
    for _ in 0..50 { let mid = 0.5 * (lo + hi); if moment(mid).0 * m0 > 0.0 { lo = mid } else { hi = mid } }
    let (_, load) = moment(0.5 * (lo + hi));
    let (ca, sa) = (alpha.cos(), alpha.sin());
    let drag = -(load.force[0] * ca + load.force[2] * sa);
    let lift = load.force[0] * sa - load.force[2] * ca;
    machs.push(speed / air.speed_of_sound); lifts.push(lift / q / m); drags.push(drag / q / m);
  }
  println!("mach {machs:?}\nlift {lifts:?}\ndrag {drags:?}");
  let radius = 13.2;
  let k = heat_flux_coefficient(AIR_HEAT_TRANSFER_COEFFICIENT);
  let entry_vehicle = EntryVehicle::<f64, 8>::new(LiftAndDrag::new(&machs, &lifts, &drags).unwrap(), radius, k).unwrap();
  let speeds = [700.0, 2000.0, 4000.0, 8000.0];
  let guidance = EntryGuidance::<f64, 8>::new(
    FixedTable::new(&speeds, &[alpha; 4]).unwrap(),
    FixedTable::new(&speeds, &[1.0e3, 5.0e3, 2.5e4, 6.0e4]).unwrap(),
    0.2, 2.6, EntryBounds::new(700.0, 1.5e4, 1.3e5).unwrap(),
    EntryLimits::new(2.0e4, 4.0, 8.0e5, radius, k).unwrap(), 20.0, 2.0e4, 20.0).unwrap();
  // site and start
  let site_place = GeodeticPosition { latitude: 25.996_f64.to_radians(), longitude: -97.155_f64.to_radians(), altitude: 0.0 };
  let site = LandingSite::new(&planet, &site_place);
  let heading = 73.0_f64.to_radians();
  let frame = east_north_up(&site_place);
  let up = frame[2];
  let forward = transpose_vector_product(&frame, &[heading.sin(), heading.cos(), 0.0]);
  let angle = range / planet.equatorial_radius;
  let start_up = add_scaled(&scale(&up, angle.cos()), -angle.sin(), &forward);
  let start_forward = add_scaled(&scale(&forward, angle.cos()), angle.sin(), &up);
  let place = GeodeticPosition { latitude: start_up[2].asin(), longitude: start_up[1].atan2(start_up[0]), altitude: 120.0e3 };
  let position = position_from_geodetic(&planet, &place);
  let (speed, gamma) = (7856.0_f64, -0.9_f64.to_radians());
  let local_up = east_north_up(&place)[2];
  let level = closest(&local_up, &start_forward);
  let velocity = add_scaled(&scale(&level, speed * gamma.cos()), speed * gamma.sin(), &local_up);
  let rate = planet.rotation_rate;
  let air_velocity = subtract(&velocity, &[-rate * position[1], rate * position[0], 0.0]);
  println!("start lat {:.3} lon {:.3} air speed {:.1}", place.latitude.to_degrees(), place.longitude.to_degrees(), norm(&air_velocity));
  let quaternion = attitude_from_wind_angles(&air_velocity, &position, alpha, 1.1);
  // The position given is that of O: shift so that centre of mass is there? ignore.
  let motion = FlexibleState::rigid(position, velocity, quaternion, [0.0; 3]);
  let mut state = VehicleState::new(0.0, motion, propellant);
  let mut neutral = [0.0; SURFACE_CAPACITY];
  neutral[..4].copy_from_slice(&[20.0_f64, 20.0, 60.0, 60.0].map(f64::to_radians));
  state.deflection = neutral;
  let gains = ControlData { natural_frequency: 0.5, damping_ratio: 0.8, low_pass_frequency: 12.0, low_pass_damping: 0.8 };
  let controller = attitude_controller(&gains, PERIOD, [0.2; 3], [0.1; 3]).unwrap();
  let environment = FlightEnvironment::calm(planet, atmosphere);
  let dispersions = FlightDispersions::none();
  let mut summary = FlightSummary::new();
  let mut history = TimeHistory::new(250);
  let mut memory = EntryMemory::new(1.1, 0.0);
  let law = |navigation: &cosmos_flight::guidance::navigation_state::NavigationState<f64>, _: &VehicleState<f64, 9>, memory: &mut EntryMemory<f64>| {
    let (command, next) = entry_guidance(&guidance, &planet, &atmosphere, &entry_vehicle, &site, navigation, memory);
    *memory = next;
    FlightCommand::coast(AttitudeCommand::hold(command.quaternion))
  };
  let started = std::time::Instant::now();
  for (phase, surfaces) in [(0, false), (1, true)]
  {
    let settings = PhaseSettings {
      control_period: PERIOD, steps_per_period: 2, controller,
      effectors: EffectorSettings { uses_engines: false, uses_surfaces: surfaces, uses_jets: true, neutral_deflection: neutral, compensates_aerodynamic_torque: surfaces },
      feed: FeedSelection::Main, latest_time: 3000.0 };
    let status = fly_phase(vehicle, &environment, &settings, &dispersions, &mut state, law,
      |navigation, _, _| if phase == 0 { navigation.dynamic_pressure >= q_switch } else { norm(&navigation.air_relative_velocity) <= 700.0 },
      &mut memory, &mut history, &mut summary, usize::MAX);
    println!("phase {phase} {status:?} t {:.1} wall {:.2}s", state.time, started.elapsed().as_secs_f64());
  }
  for s in &history.samples
  {
    let n = &s.navigation;
    let g = geodetic_position(&planet, &n.position);
    let _ = g;
    let aa = s.aerodynamic_angles;
    let bank = cosmos_flight::guidance::attitude_reference::bank_angle(&n.quaternion, &n.air_relative_velocity, &n.position);
    let d = s.state.deflection;
    println!("t {:6.1} h {:6.2} V {:6.0} M {:5.2} q {:7.1} a {:5.1} b {:5.1} bank {:6.1} fl {:4.1} {:4.1} {:4.1} {:4.1} g {:4.2} jet {:.1e} eta {:.3} {:.3}",
      s.state.time, n.altitude / 1e3, norm(&n.air_relative_velocity), n.mach, n.dynamic_pressure,
      aa.angle_of_attack.to_degrees(), aa.sideslip.to_degrees(), bank.to_degrees(),
      d[0].to_degrees(), d[1].to_degrees(), d[2].to_degrees(), d[3].to_degrees(),
      norm(&s.specific_force) / 9.80665, norm(&s.effectors.jet_couple), s.state.motion.generalized_displacement[0], s.state.motion.generalized_displacement[5]);
  }
  let n = history.samples.last().unwrap().navigation;
  let site_now = site_motion(&planet, &site, state.time).position;
  let to_site = subtract(&site_now, &n.position);
  println!("end: h {:.2} km, distance to site {:.2} km, summary q {:.0} lat {:.2} ax {:.2} bm {:.3e} jets {:.3e} held {:.1}",
    n.altitude / 1e3, norm(&to_site) / 1e3, summary.dynamic_pressure.value, summary.lateral_specific_force.value, summary.axial_specific_force.value,
    summary.bending_moment.value, summary.jet_impulse, summary.slosh_held_time);
}

fn closest(axis: &[f64; 3], direction: &[f64; 3]) -> [f64; 3]
{
  let part = add_scaled(direction, -dot(direction, axis), axis);
  scale(&part, 1.0 / norm(&part))
}
