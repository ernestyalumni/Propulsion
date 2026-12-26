//! Tests of the ascent: note, section 13. Those that fly a whole mission are
//! ignored in the ordinary suite, because without optimization one flight
//! takes minutes. They run with
//!
//! ```text
//! cargo test --release -p cosmos_flight earth_ascent -- --include-ignored
//! ```

use std::sync::OnceLock;

use cosmos_astrodynamics::propagation::{
  kepler_state, propagate_kepler, rk89_propagate, KeplerOrbit, Rk89Settings,
};
use cosmos_atmosphere::earth::us_standard_atmosphere_1976;

use super::super::mission::{
  node_regression_per_revolution, sampled_dispersions, specific_orbital_energy,
  CampaignTally,
};
use super::*;

type Vector = [f64; 3];

fn vehicles() -> &'static AscentVehicles<f64>
{
  static VEHICLES: OnceLock<AscentVehicles<f64>> = OnceLock::new();
  VEHICLES.get_or_init(|| {
    AscentVehicles::from_starship(
      &Starship::version_3().unwrap(), NOSE_TIP_RADIUS, SKIN_EMISSIVITY)
      .unwrap()
  })
}

/// The worked example in calm air, with the gravity turn itself.
fn calm() -> EarthAscentConfiguration<f64>
{
  starbase_configuration(
    FlightEnvironment::calm(Planet::earth(), us_standard_atmosphere_1976()))
}

/// The pitch table of the worked example: one flight of the stack.
fn pitch_table() -> PitchProgram<f64>
{
  static TABLE: OnceLock<PitchProgram<f64>> = OnceLock::new();
  *TABLE.get_or_init(|| {
    pitch_table_of_gravity_turn(vehicles(), &calm()).unwrap()
  })
}

/// The worked example as it is flown, with the pitch table.
fn nominal() -> EarthAscentConfiguration<f64>
{
  let mut configuration = calm();
  configuration.plan.pitch = pitch_table();
  configuration
}

struct Flown
{
  mission: EarthAscent<f64>,
  flight: AscentFlight<f64>,
  history: AscentHistory<f64>,
  status: AscentStatus,
}

fn fly(mission: EarthAscent<f64>, every: usize) -> Flown
{
  let mut flight = AscentFlight::on_the_pad(&mission, vehicles());
  let mut history = AscentHistory::new(vehicles(), every);
  let status = fly_to_the_end(&mission, vehicles(), &mut flight, &mut history);
  Flown { mission, flight, history, status }
}

/// The nominal flight, with every sample. The tests share it.
fn nominal_flight() -> &'static Flown
{
  static FLOWN: OnceLock<Flown> = OnceLock::new();
  FLOWN.get_or_init(|| {
    fly(EarthAscent::new(vehicles(), &nominal()).unwrap(), 1)
  })
}

fn assert_near(actual: f64, expected: f64, tolerance: f64, what: &str)
{
  assert!((actual - expected).abs() <= tolerance,
    "{what}: {actual:e} is not {expected:e} within {tolerance:e}");
}

/// The tolerance of an insertion, fixed before the dispersed set was flown.
///
/// The speed at the cut-off is off by half a control period of thrust, 0.37
/// m/s; by three deviations of the velocity that navigation gives, 0.3 m/s;
/// and by three deviations of thrust over the lag of the engines, 0.2 m/s.
/// `d r_a / d v = 4 a^2 v / mu`, 3.4 km for 1 m/s, makes 3.0 km of that, and
/// 30 m of navigation error in height some hundred metres more: 5 km. The plane
/// has 0.3 m/s in 7.8 km/s, 0.002 degrees; 0.05 degrees is generous.
fn tolerance() -> InsertionTolerance<f64>
{
  InsertionTolerance
  {
    apsis_altitude: 5.0e3, plane: 0.05_f64.to_radians(),
  }
}

/// What the structure and the effectors must not exceed. Fixed before the
/// dispersed set was flown. Each says where it comes from.
fn peaks_beyond_their_limits(flight: &AscentFlight<f64>) -> Vec<String>
{
  let mut beyond = Vec::new();
  let mut limit = |what: &str, value: f64, most: f64| {
    if !(value <= most)
    {
      beyond.push(format!("{what} {value:.4e} > {most:.4e}"));
    }
  };
  let stack = &flight.stack_summary;
  let ship = &flight.ship_summary;
  // Computed from the webcast of Flight 16, 40.2 kPa +- 5 percent.
  limit("dynamic pressure", stack.dynamic_pressure.value, 42.2e3);
  // Seen in the webcasts: 25 and 37 m/s^2, 2 either way.
  limit("stack load", stack.axial_specific_force.value, 27.0);
  limit("ship load", ship.axial_specific_force.value, 39.0);
  // Starship Users Guide of 2020, Figure 5: 0.5 g to the side.
  limit("stack side load", stack.lateral_specific_force.value, 0.5 * 9.806_65);
  limit("ship side load", ship.lateral_specific_force.value, 0.5 * 9.806_65);
  // ESTIMATE: bending alone brings a hull of 4.5 m radius and 3.97 mm wall to
  // 205 MPa, the yield of annealed 304 steel: M = sigma pi r^2 t. The pressure
  // in the tanks and the axial load are not in it.
  let hull = 205.0e6 * std::f64::consts::PI * 4.5 * 4.5 * 3.97e-3;
  limit("stack bending", stack.bending_moment.value, hull);
  limit("ship bending", ship.bending_moment.value, hull);
  // ESTIMATE: steel keeps its strength to 1000 K; radiation at emissivity 0.8
  // carries this away.
  limit("heat flux", stack.heat_flux.value, 0.8 * 5.670_374e-8 * 1.0e12);
  // The gimbals of `starship::data`, 15 degrees: a third is left.
  limit("stack gimbal", flight.stack_monitor.gimbal_angle.value,
    10.0_f64.to_radians());
  limit("ship gimbal", flight.ship_monitor.gimbal_angle.value,
    10.0_f64.to_radians());
  // ESTIMATE: the linear model of slosh, to a fifth of the radius.
  limit("slosh", flight.stack_monitor.slosh_displacement.value, 0.9);
  limit("ship slosh", flight.ship_monitor.slosh_displacement.value, 0.9);
  // ESTIMATE: half as much again as the command may ask for, 4500 lbf/ft^2
  // degrees.
  limit("load angle", flight.stack_monitor.load_angle.value, 3750.0);
  beyond
}

/// Why a flight is not a success; empty for a success.
fn shortcomings(flown: &Flown) -> Vec<String>
{
  let mut reasons = Vec::new();
  if flown.status != AscentStatus::CutOff
  {
    reasons.push(format!("{:?}", flown.status));
  }
  match &flown.flight.insertion
  {
    None => reasons.push("no insertion".into()),
    Some(insertion) =>
    {
      if !insertion.meets(&flown.mission, &tolerance())
      {
        reasons.push(format!("orbit {:?} plane {:.4} deg",
          insertion.apsis_errors(&flown.mission),
          insertion.plane_error(&flown.mission).to_degrees()));
      }
      if !(insertion.usable_propellant > 0.0)
      {
        reasons.push("no propellant left".into());
      }
    }
  }
  reasons.extend(peaks_beyond_their_limits(&flown.flight));
  reasons
}

/// Flies configurations on as many threads as the machine has.
fn fly_all(configurations: &[EarthAscentConfiguration<f64>]) -> Vec<Flown>
{
  let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
  let next = std::sync::atomic::AtomicUsize::new(0);
  let mut flown: Vec<(usize, Flown)> = std::thread::scope(|scope| {
    let workers: Vec<_> = (0..threads.min(configurations.len())).map(|_| {
      scope.spawn(|| {
        let mut mine = Vec::new();
        loop
        {
          let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
          let Some(configuration) = configurations.get(index)
          else
          {
            return mine;
          };
          let mission = EarthAscent::new(vehicles(), configuration).unwrap();
          mine.push((index, fly(mission, 50)));
        }
      })
    }).collect();
    workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
  });
  flown.sort_by_key(|(index, _)| *index);
  flown.into_iter().map(|(_, flown)| flown).collect()
}

// ---------------------------------------------------------------------------
// The parts: ordinary tests.
// ---------------------------------------------------------------------------

#[test]
fn inputs_out_of_range_are_refused()
{
  let refused = |change: &dyn Fn(&mut EarthAscentConfiguration<f64>)| {
    let mut configuration = calm();
    change(&mut configuration);
    EarthAscent::new(vehicles(), &configuration).unwrap_err()
  };
  use EarthAscentError::{NoLaunchAzimuth, NotPositive, OutOfRange};
  assert_eq!(refused(&|c| c.plan.control_period = 0.0),
    NotPositive("control_period"));
  assert_eq!(refused(&|c| c.plan.largest_load_angle = f64::NAN),
    NotPositive("largest_load_angle"));
  assert_eq!(refused(&|c| c.plan.guidance_periods = 0),
    NotPositive("guidance_periods"));
  assert_eq!(refused(&|c| c.plan.ship_start_lead = 2.5),
    OutOfRange("ship_start_lead"));
  assert_eq!(refused(&|c| c.plan.staging_throttle = 0.1),
    OutOfRange("staging_throttle"));
  assert_eq!(refused(&|c| c.plan.handover_dynamic_pressure = [8.0e3, 9.0e3]),
    OutOfRange("handover_dynamic_pressure"));
  assert_eq!(refused(&|c| c.target.apoapsis_altitude = 1.0e5),
    OutOfRange("apoapsis_altitude"));
  assert_eq!(refused(&|c| c.dispersions.thrust = -1.0),
    OutOfRange("dispersions"));
  assert_eq!(refused(&|c| c.ship_engine_failures[0] =
    Some(EngineFailure { engine: 6, time: 1.0 })),
    OutOfRange("ship_engine_failures"));
  // The site is at 26 degrees north: no orbit of 20 degrees passes over it,
  // and degrees given for radians are no inclination at all.
  assert_eq!(refused(&|c| c.target.inclination = 20.0_f64.to_radians()),
    NoLaunchAzimuth);
}

/// The step follows from the fastest mode: one step for the stack, two for the
/// ship, `StarshipConfiguration.md`, section 10.5.
#[test]
fn steps_and_azimuth_follow_from_the_configuration()
{
  let mission = EarthAscent::new(vehicles(), &calm()).unwrap();
  assert_eq!(mission.steps_per_period, [1, 2]);
  // Spherical trigonometry: sin A = cos i / cos(latitude), geocentric, and the
  // southward one of the two.
  let site = position_from_geodetic(&Planet::earth(), &calm().site);
  let latitude = (site[2] / norm(&site)).asin();
  let expected = std::f64::consts::PI
    - (30.5_f64.to_radians().cos() / latitude.cos()).asin();
  assert_near(mission.azimuth.inertial_azimuth, expected, 1.0e-9, "azimuth");
  // Seen from the ground, which moves east at Omega times its distance from
  // the axis; the speed at the periapsis from the energy of the orbit.
  let planet = Planet::<f64>::earth();
  let [low, high] = [200.0e3, 270.0e3].map(|h| planet.equatorial_radius + h);
  let speed = (planet.gravitational_parameter
    * (2.0 / low - 2.0 / (low + high))).sqrt();
  let ground = planet.rotation_rate * site[0].hypot(site[1]);
  let relative = (speed * expected.sin() - ground).atan2(speed * expected.cos());
  assert_near(mission.azimuth.relative_azimuth, relative, 1.0e-9,
    "relative azimuth");
  // 9.79 m/s^2 is what a gravimeter reads at 26 degrees: the formula of
  // Somigliana with the constants of WGS 84 gives 9.7903 at this latitude.
  let sine = calm().site.latitude.sin().powi(2);
  let normal_gravity = 9.780_325_335_9 * (1.0 + 0.001_931_852_652_41 * sine)
    / (1.0 - 0.006_694_379_990_14 * sine).sqrt();
  assert_near(mission.pad_gravity, normal_gravity, 5.0e-4, "gravity");
}

#[test]
fn the_load_angle_limit_turns_the_command_toward_the_wind()
{
  let air = [300.0, 0.0, 0.0];
  let along = |angle: f64| [angle.cos(), 0.0, angle.sin()];
  let rate = [0.01, 0.02, 0.03];
  // 2500 Pa rad at 25 kPa are 0.1 rad.
  let limit = |angle: f64, pressure: f64| limited_to_load_angle(
    &along(angle), &rate, &air, pressure, 2500.0, 0.17);
  let (direction, same_rate, acted) = limit(0.099, 25.0e3);
  assert!(!acted && direction == along(0.099) && same_rate == rate);
  let (direction, rate, acted) = limit(0.3, 25.0e3);
  assert!(acted);
  for k in 0..3
  {
    assert_near(direction[k], along(0.1)[k], 1.0e-15, "limited direction");
  }
  assert_near(dot(&rate, &direction), 0.0, 1.0e-17, "rate along direction");
  // In thin air the angle itself is the limit; at rest there is none.
  let (direction, _, acted) = limit(0.3, 100.0);
  assert!(acted);
  assert_near(direction[2], 0.17_f64.sin(), 1.0e-15, "largest angle");
  assert!(!limited_to_load_angle(
    &along(0.3), &rate, &[0.0; 3], 25.0e3, 2500.0, 0.17).2);
}

#[test]
fn a_turn_is_bounded_and_arrives()
{
  let mut direction = [1.0, 0.0, 0.0];
  let toward = [0.0, 0.6, 0.8];
  // A right angle in steps of 0.1 rad: fifteen are not enough, sixteen are.
  for step in 1..=16
  {
    let (next, arrived) = turned_toward(&direction, &toward, 0.1);
    assert_eq!(arrived, step == 16);
    let expected = (0.1 * f64::from(step)).min(std::f64::consts::FRAC_PI_2);
    assert_near(next[0], expected.cos(), 1.0e-14, "angle turned");
    assert_near(norm(&next), 1.0, 1.0e-14, "unit vector");
    direction = next;
  }
  assert_eq!(direction, toward);
}

#[test]
fn knots_go_where_a_table_misses_the_curve_most()
{
  // One corner: three knots hold the curve exactly.
  let corner: Vec<[f64; 2]> = (0..=100).map(|k| {
    let x = f64::from(k);
    [x, if k < 30 { 0.0 } else { x - 30.0 }]
  }).collect();
  assert_eq!(knots_of_a_curve(&corner, 3), [0, 30, 100]);
  // A straight line needs no more than its ends.
  let line: Vec<[f64; 2]> =
    (0..9).map(|k| [f64::from(k), 2.0 * f64::from(k)]).collect();
  assert_eq!(knots_of_a_curve(&line, 5), [0, 8]);
  // A parabola: between knots h apart a chord misses by h^2/4.
  let parabola: Vec<[f64; 2]> =
    (0..=1000).map(|k| [f64::from(k) / 1000.0, (f64::from(k) / 1000.0).powi(2)])
      .collect();
  let kept = knots_of_a_curve(&parabola, 17);
  assert_eq!(kept.len(), 17);
  let widest = kept.windows(2).map(|w| w[1] - w[0]).max().unwrap();
  assert!(widest <= 63, "{widest}");
}

/// The clamps hold the vehicle on the turning ground until the thrust exceeds
/// the weight, and that is when a first-order lag says it does: Eq. (3.3).
#[test]
fn the_clamps_let_go_when_thrust_exceeds_weight()
{
  let mission = EarthAscent::new(vehicles(), &calm()).unwrap();
  let mut flight = AscentFlight::on_the_pad(&mission, vehicles());
  let mut history = AscentHistory::new(vehicles(), 1);
  while flight.stage == AscentStage::OnThePad
  {
    let ground = ground_state::<f64, STACK_COORDINATES>(
      &Planet::earth(), &mission.configuration.site, flight.stack.time,
      mission.configuration.pad_shield_azimuth);
    assert_eq!(flight.stack.motion.position, ground.position);
    assert_eq!(flight.stack.motion.velocity, ground.velocity);
    let status =
      advance(&mission, vehicles(), &mut flight, &mut history, 1);
    assert_eq!(status, AscentStatus::Paused);
    assert!(flight.stack.time < 2.0);
  }
  // Thrust of one engine at the pad: 250 tf at sea level, a little more for
  // the pressure at 71 m less.
  let vehicle = &vehicles().stack;
  let full = &history.samples[0];
  let pressure = 100_473.0; // US Standard Atmosphere at 71 m, Pa.
  let thrust = |chamber: f64| vehicle.engines.iter().map(|installed| {
    engine_output(&installed.engine, chamber, pressure).thrust
  }).sum::<f64>();
  let engine = &vehicle.engines[0].engine;
  let highest = commanded_chamber_pressure(engine, 1.0);
  // p(t) = p (1 - exp(-t / tau)), thrust linear in p.
  let weight = full.mass * mission.pad_gravity;
  let share = (weight - thrust(0.0)) / (thrust(highest) - thrust(0.0));
  let expected = -engine.throttle_time_constant * (1.0 - share).ln();
  let release = flight.events.lift_off.unwrap();
  assert!(release >= expected - 0.005 && release < expected + 0.03,
    "{release} against {expected}");
}

/// A flight cut into pieces has the bits of a flight in one piece.
#[test]
fn a_flight_can_pause_after_any_period()
{
  let mission = EarthAscent::new(vehicles(), &calm()).unwrap();
  let mut whole = AscentFlight::on_the_pad(&mission, vehicles());
  let mut pieces = whole;
  let mut none = crate::simulation::NoRecorder;
  let periods = 200;
  assert_eq!(advance(&mission, vehicles(), &mut whole, &mut none, periods),
    AscentStatus::Paused);
  let mut flown = 0;
  for piece in [1, 2, 13, 60, 7].iter().cycle()
  {
    let piece = (*piece).min(periods - flown);
    if piece == 0
    {
      break;
    }
    advance(&mission, vehicles(), &mut pieces, &mut none, piece);
    flown += piece;
  }
  assert_eq!(whole.stack.control_periods, periods as u32);
  assert!(whole == pieces);
  assert!(whole.events.lift_off.is_some());
}

/// Momentum and angular momentum about the inertial origin of particles that
/// move with a flexible vehicle.
fn momenta<const N: usize>(
  motion: &FlexibleState<f64, N>,
  particles: &[MassParticle<f64, N>]) -> (f64, Vector, Vector)
{
  let rotation = rotation_matrix(&motion.quaternion);
  let (mut mass, mut linear, mut angular) = (0.0, [0.0; 3], [0.0; 3]);
  for particle in particles
  {
    let displaced = |coordinates: &[f64; N]| core::array::from_fn(|k| {
      (0..N).map(|i| particle.mode_shapes[i][k] * coordinates[i]).sum::<f64>()
    });
    let place = add_scaled(&particle.position, 1.0,
      &displaced(&motion.generalized_displacement));
    let velocity = add_scaled(&cross(&motion.angular_velocity, &place), 1.0,
      &displaced(&motion.generalized_velocity));
    let position = add_scaled(
      &motion.position, 1.0, &matrix_vector_product(&rotation, &place));
    let velocity = add_scaled(
      &motion.velocity, 1.0, &matrix_vector_product(&rotation, &velocity));
    mass += particle.mass;
    linear = add_scaled(&linear, particle.mass, &velocity);
    angular =
      add_scaled(&angular, particle.mass, &cross(&position, &velocity));
  }
  (mass, linear, angular)
}

/// A stack at staging that turns, bends and sloshes.
fn stack_at_staging(mission: &EarthAscent<f64>)
  -> VehicleState<f64, STACK_COORDINATES>
{
  let mut state = AscentFlight::on_the_pad(mission, vehicles()).stack;
  state.motion.angular_velocity = [0.01, -0.02, 0.015];
  for i in 0..STACK_COORDINATES
  {
    state.motion.generalized_displacement[i] = 0.01 * (i as f64 - 5.0);
    state.motion.generalized_velocity[i] = 0.02 * (4.0 - i as f64);
  }
  state.time = 139.0;
  state
}

/// The ship takes the momentum of its particles along, and the engines have
/// used what the integral of their lagging flow says: Eqs. (6.2) and (6.3).
#[test]
fn the_ship_keeps_its_momentum_at_the_separation()
{
  let mission = EarthAscent::new(vehicles(), &calm()).unwrap();
  let stack = stack_at_staging(&mission);
  let (ship, used) = separate_ship(&mission, vehicles(), &stack).unwrap();

  let whole = &vehicles().stack;
  let alone = &vehicles().ship;
  let mut before: Vec<_> = vehicles().ship_in_stack.iter()
    .chain(&vehicles().headers_in_stack).map(|&i| whole.structure[i]).collect();
  let mut after = alone.structure.clone();
  after.extend(&vehicles().headers_in_ship);
  for (a, b) in [(stack_tanks::SHIP_OXYGEN, ship_tank_indices::OXYGEN),
    (stack_tanks::SHIP_METHANE, ship_tank_indices::METHANE)]
  {
    before.extend(whole.tanks[a].particles(stack.propellant[a]));
    after.extend(alone.tanks[b].particles(stack.propellant[a]));
  }
  let (mass, linear, angular) = momenta(&stack.motion, &before);
  let (ship_mass, ship_linear, ship_angular) = momenta(&ship.motion, &after);
  // Dry 126 t, payload 100 t and 1600 t of propellant, headers in it.
  assert_near(mass, 1.826e6, 2.0e4, "mass of the ship");
  assert_near(ship_mass, mass, 1.0e-9 * mass, "mass");
  for k in 0..3
  {
    assert_near(ship_linear[k], linear[k], 1.0e-9 * norm(&linear), "momentum");
    // About the centre of the planet, six thousand kilometres away; what the
    // turning of the ship has in it is 1e9, and 1e-12 of the whole is 5e3.
    assert_near(ship_angular[k], angular[k], 1.0e-11 * norm(&angular),
      "angular momentum");
  }

  // Midpoint sums of the flow of an engine that follows its command.
  let lead = mission.configuration.plan.ship_start_lead;
  let steps = 20_000;
  let step = lead / f64::from(steps);
  let flow: f64 = alone.engines.iter().map(|installed| {
    let engine = &installed.engine;
    let full = commanded_chamber_pressure(engine, engine.maximum_throttle);
    (0..steps).map(|k| {
      let since = (f64::from(k) + 0.5) * step;
      let pressure =
        full * (1.0 - (-since / engine.throttle_time_constant).exp());
      engine_output(engine, pressure, 0.0).mass_flow * step
    }).sum::<f64>()
  }).sum();
  assert_near(used, flow, 1.0e-6 * flow, "propellant of the start");
  let left: f64 = ship.propellant.iter().sum();
  let carried = stack.propellant[stack_tanks::SHIP_OXYGEN]
    + stack.propellant[stack_tanks::SHIP_METHANE]
    + alone.full_tanks()[ship_tank_indices::METHANE_HEADER]
    + alone.full_tanks()[ship_tank_indices::OXYGEN_HEADER];
  assert_near(left, carried - used, 1.0e-6 * carried, "propellant left");
}

/// An engine that failed before the separation neither starts nor draws.
#[test]
fn a_ship_engine_that_failed_on_the_booster_does_not_start()
{
  let mut configuration = calm();
  configuration.ship_engine_failures[0] =
    Some(EngineFailure { engine: 4, time: 100.0 });
  let whole = EarthAscent::new(vehicles(), &calm()).unwrap();
  let mission = EarthAscent::new(vehicles(), &configuration).unwrap();
  let stack = stack_at_staging(&mission);
  let (_, all) = separate_ship(&whole, vehicles(), &stack).unwrap();
  let (ship, used) = separate_ship(&mission, vehicles(), &stack).unwrap();
  assert!(ship.engine_is_lost[4] && !ship.engine_is_lost[3]);
  assert_eq!(ship.chamber_pressure[4], 0.0);
  assert!(ship.chamber_pressure[3] > 0.0);
  assert!(used < all && used > 0.7 * all, "{used} of {all}");
}

// ---------------------------------------------------------------------------
// The mission: ignored, because they fly it. They share the nominal flight.
// ---------------------------------------------------------------------------

#[test]
#[ignore = "flies a whole mission: run in release"]
fn the_nominal_flight_reaches_its_orbit()
{
  let flown = nominal_flight();
  assert_eq!(shortcomings(flown), Vec::<String>::new());
  let events = &flown.flight.events;
  let times = [events.lift_off, events.roll[0], events.roll[1],
    events.pitch_over, events.design_handover[0], events.design_handover[1],
    events.feed_switch, events.booster_cutoff, events.separation,
    events.ship_cutoff, events.insertion].map(Option::unwrap);
  assert!(times.windows(2).all(|pair| pair[0] < pair[1]), "{times:?}");
  // The booster keeps what it needs: the propellant that ran down first is at
  // its reserve, less what the engines draw while they stop and through
  // staging, under 10 t.
  let left = &flown.flight.stack.propellant;
  let spare = |k: usize| left[k] - vehicles().stack.tanks[k].least_mass();
  let first = (left[stack_tanks::BOOSTER_OXYGEN]
    - vehicles().booster_reserve[0]).min(
    spare(stack_tanks::BOOSTER_METHANE) + left[stack_tanks::BOOSTER_TUBE]
      - vehicles().booster_reserve[1]);
  assert!(first < 0.0 && first > -10.0e3, "{first}");
  let insertion = flown.flight.insertion.unwrap();
  // Margin: 1 percent of the ship's 1600 t is 16 t.
  assert!(insertion.usable_propellant > 16.0e3);
  // Navigation is perfect here. Two things are left, Eqs. (7.5) and (7.6).
  // The cut-off comes at the end of a control period, `late` or early. And in
  // the arc of held acceleration the chamber pressure lags behind a command
  // that falls, so the ship has a little more than the acceleration that the
  // law counts on, from its last call to the end of the thrust. A speed too
  // great by dv raises the apoapsis by 4 a^2 v / mu dv.
  let guidance = &flown.flight.ship_guidance;
  let late = guidance.cutoff_command_time.unwrap()
    + flown.mission.cutoff_lead - guidance.insertion.cutoff_time;
  assert!(late.abs() <= 0.5 * 0.02 + 1.0e-9, "{late}");
  let elements = insertion.elements.unwrap();
  let slope = 4.0 * elements.semi_major_axis.powi(2)
    * norm(&insertion.velocity) / Planet::<f64>::earth().gravitational_parameter;
  let acceleration = flown.flight.ship_summary.axial_specific_force.value;
  let plan = &flown.mission.configuration.plan;
  let since_the_last_call = plan.control_period * f64::from(
    plan.guidance_periods - 1 - guidance.periods_to_next_call);
  let excess = (acceleration - plan.largest_acceleration[1])
    * (since_the_last_call + flown.mission.cutoff_lead);
  let expected = slope * (acceleration * late + excess);
  let [periapsis, apoapsis] = insertion.apsis_errors(&flown.mission).unwrap();
  println!("late {late:e} s, apoapsis {apoapsis} m, expected {expected} m");
  assert_near(periapsis, 0.0, 20.0, "periapsis");
  assert_near(apoapsis, expected, 30.0, "apoapsis");
}

/// The samples of one leg in the order of time.
fn leg(flown: &Flown, leg: Leg) -> Vec<AscentSample<f64>>
{
  flown.history.samples.iter().filter(|s| s.leg == leg).copied().collect()
}

/// The trapezoidal rule over the samples of a leg.
fn integral<const K: usize>(
  samples: &[AscentSample<f64>],
  integrand: impl Fn(&AscentSample<f64>) -> [f64; K]) -> [f64; K]
{
  let mut sum = [0.0; K];
  for pair in samples.windows(2)
  {
    let half = 0.5 * (pair[1].time - pair[0].time);
    let (a, b) = (integrand(&pair[0]), integrand(&pair[1]));
    for k in 0..K
    {
      sum[k] += half * (a[k] + b[k]);
    }
  }
  sum
}

fn mean_exit_station<const N: usize>(vehicle: &FlightVehicle<f64, N>) -> f64
{
  vehicle.engines.iter().map(|engine| {
    vehicle.engine_sections[engine.section].section.station
      - engine.exit_distance
  }).sum::<f64>() / vehicle.engines.len() as f64
}

/// What forces of engines, air and gravity do is what the energy and the
/// angular momentum gain, but for what the draining liquid does: its reaction
/// in a body that turns, and the centre of mass that moves through the body,
/// Eqs. (9.2) to (9.4). Together 0.4 m/s of the stack's 1700.
#[test]
#[ignore = "flies a whole mission: run in release"]
fn propellant_energy_and_angular_momentum_are_accounted_for()
{
  let flown = nominal_flight();
  let planet = Planet::<f64>::earth();
  for which in [Leg::Stack, Leg::Ship]
  {
    let mut samples = leg(flown, which);
    if which == Leg::Stack
    {
      // From the release on: the clamps do work on the vehicle.
      let release = flown.flight.events.lift_off.unwrap();
      samples.retain(|s| s.time > release + 1.0e-6);
    }
    // To the cut-off command: the thrust points along the axis until then.
    samples.retain(|s| s.throttle > 0.0);
    let (first, last) = (samples[0], samples[samples.len() - 1]);
    let burnt = integral(&samples, |s| [s.mass_flow])[0];
    assert_near(burnt, first.mass - last.mass, 1.0e-5 * burnt, "propellant");

    let gained = specific_orbital_energy(&planet, &last.position,
      &last.velocity)
      - specific_orbital_energy(&planet, &first.position, &first.velocity);
    let worked =
      integral(&samples, |s| [dot(&s.specific_force, &s.velocity)])[0];
    let turned = integral(&samples, |s| {
      let all = add_scaled(&s.specific_force, 1.0,
        &gravitational_acceleration(&planet, &s.position));
      cross(&s.position, &all)
    });
    let axis = |s: &AscentSample<f64>| scale(
      &s.thrust_acceleration, 1.0 / norm(&s.thrust_acceleration));
    // Station of the exits, m: the mean over the engines of the vehicle.
    let exit = if which == Leg::Stack
    {
      mean_exit_station(&vehicles().stack)
    }
    else
    {
      mean_exit_station(&vehicles().ship)
    };
    let (mut drain_work, mut drain_turn) = (0.0, [0.0; 3]);
    for pair in samples.windows(2)
    {
      let [a, b] = [&pair[0], &pair[1]];
      let step = b.time - a.time;
      let moved = b.center_offset[0] - a.center_offset[0];
      let flow = 2.0 * a.mass_flow / a.mass * (a.center_offset[0] - exit);
      let kick =
        scale(&subtract(&axis(b), &axis(a)), flow - moved / step);
      drain_work += dot(&kick, &a.velocity)
        - moved * dot(&gravitational_acceleration(&planet, &a.position),
          &axis(a));
      drain_turn = add_scaled(
        &add_scaled(&drain_turn, 1.0, &cross(&a.position, &kick)),
        moved, &cross(&axis(a), &a.velocity));
    }
    let momentum = |s: &AscentSample<f64>| cross(&s.position, &s.velocity);
    let change = subtract(&momentum(&last), &momentum(&first));
    let miss = subtract(&change, &turned);
    let energy =
      [(gained - worked) / gained, (gained - worked - drain_work) / gained];
    let angular = [norm(&miss) / norm(&change),
      norm(&subtract(&miss, &drain_turn)) / norm(&change)];
    println!("{which:?}: mass {:e}, energy {energy:?}, angular momentum \
      {angular:?}", burnt / (first.mass - last.mass) - 1.0);
    assert!(energy[1].abs() < 2.0e-5, "energy {energy:?}");
    assert!(angular[1] < 2.0e-5, "angular momentum {angular:?}");
  }
  // The summary, over the whole flight and to the last bit but rounding, is
  // what the tanks have lost.
  let lost = |full: &[f64], left: &[f64]|
    full.iter().sum::<f64>() - left.iter().sum::<f64>();
  let flight = &flown.flight;
  let stack = lost(&vehicles().stack.full_tanks(), &flight.stack.propellant);
  assert_near(flight.stack_summary.propellant_used, stack, 1.0e-9 * stack,
    "propellant of the stack");
  let ship = lost(&vehicles().ship.full_tanks(), &flight.ship.propellant);
  assert_near(
    flight.ship_summary.propellant_used + flight.ship_start_propellant,
    ship, 1.0e-9 * ship, "propellant of the ship");
}

/// The ideal velocity of the propellant, by the rocket equation, is what the
/// vehicle gained and lost along its velocity: Humble Eqs. (2.54) to (2.60),
/// note, Eq. (9.5).
#[test]
#[ignore = "flies a whole mission: run in release"]
fn the_velocity_budget_closes()
{
  let flown = nominal_flight();
  let planet = Planet::<f64>::earth();
  let release = flown.flight.events.lift_off.unwrap();
  for which in [Leg::Stack, Leg::Ship]
  {
    let mut samples = leg(flown, which);
    samples.retain(|s| s.time > release + 1.0e-6);
    // Relative to the turning ground, as the webcasts give the speed.
    let ground = |s: &AscentSample<f64>| subtract(
      &s.velocity, &surface_frame_velocity(&planet, &s.position));
    let along = |s: &AscentSample<f64>| {
      let v = ground(s);
      scale(&v, 1.0 / norm(&v).max(1.0e-9))
    };
    let [ideal, gravity, drag, steering] = integral(&samples, |s| {
      let u = along(s);
      // In the turning frame the centrifugal acceleration is part of gravity.
      let turning = surface_frame_velocity(
        &planet, &surface_frame_velocity(&planet, &s.position));
      let g =
        subtract(&gravitational_acceleration(&planet, &s.position), &turning);
      let air = subtract(&s.specific_force, &s.thrust_acceleration);
      let thrust = norm(&s.thrust_acceleration);
      [thrust, -dot(&g, &u), -dot(&air, &u),
        thrust - dot(&s.thrust_acceleration, &u)]
    });
    let (first, last) = (samples[0], samples[samples.len() - 1]);
    let gained = norm(&ground(&last)) - norm(&ground(&first));
    println!("{which:?}: ideal {ideal:.1} gravity {gravity:.1} drag {drag:.1} \
      steering {steering:.1} gained {gained:.1} m/s, altitude {:.2} km, \
      ground speed {:.1} m/s", last.altitude / 1.0e3, norm(&ground(&last)));
    assert_near(ideal - gravity - drag - steering, gained, 2.0, "budget");
    if which == Leg::Ship
    {
      // In vacuum: engines of two kinds at one mixture, so the exhaust speed
      // is the thrust of all over the flow of all.
      let (thrust, flow) = vehicles().ship.engines.iter().fold(
        (0.0, 0.0), |sum, installed| {
          let engine = &installed.engine;
          let out = engine_output(
            engine, commanded_chamber_pressure(engine, 1.0), 0.0);
          (sum.0 + out.thrust, sum.1 + out.mass_flow)
        });
      let tsiolkovsky = thrust / flow * (first.mass / last.mass).ln();
      println!("rocket equation {tsiolkovsky:.1} m/s");
      assert_near(ideal, tsiolkovsky, 1.0e-3 * tsiolkovsky, "rocket equation");
    }
  }
  let near = |time: f64| leg(flown, Leg::Stack).into_iter()
    .min_by(|a, b| (a.time - time).abs().total_cmp(&(b.time - time).abs()))
    .unwrap();
  for time in [58.0, flown.flight.events.booster_cutoff.unwrap()]
  {
    let s = near(time);
    let v = subtract(
      &s.velocity, &surface_frame_velocity(&planet, &s.position));
    println!("t {time:.1}: altitude {:.2} km, ground speed {:.1} m/s",
      s.altitude / 1.0e3, norm(&v));
  }
}

/// One and two halvings of the step over five seconds near the greatest
/// dynamic pressure without an event, from one state: the difference falls by
/// the order of the method. The mass frozen at mid-step makes it two:
/// `SixDegreeOfFreedomFlight.md`, section 7.
///
/// Over a longer time events hide it: an event happens at the start of a
/// control period, and rounding in the clock can move it by one.
#[test]
#[ignore = "flies the stack for 50 seconds: run in release"]
fn halving_the_step_shows_the_order_of_the_method()
{
  let mission = EarthAscent::new(vehicles(), &nominal()).unwrap();
  let mut none = crate::simulation::NoRecorder;
  let mut start = AscentFlight::on_the_pad(&mission, vehicles());
  advance(&mission, vehicles(), &mut start, &mut none, 2250);
  let flights = [1, 2, 4].map(|refinement: usize| {
    let mut mission = mission;
    mission.steps_per_period = mission.steps_per_period.map(|n| n * refinement);
    let (mut flight, mut none) = (start, crate::simulation::NoRecorder);
    advance(&mission, vehicles(), &mut flight, &mut none, 250);
    assert_eq!(flight.design, start.design);
    flight
  });
  let apart = |a: usize, b: usize| {
    let (a, b) = (&flights[a].stack.motion, &flights[b].stack.motion);
    [norm(&subtract(&a.position, &b.position)),
      norm(&subtract(&a.velocity, &b.velocity)),
      norm(&subtract(&a.angular_velocity, &b.angular_velocity))]
  };
  let (coarse, fine) = (apart(0, 1), apart(1, 2));
  println!("halving: {coarse:?} then {fine:?}");
  assert!(coarse[0] < 1.0e-3 && coarse[1] < 1.0e-3);
  for k in 1..3
  {
    let order = (coarse[k] / fine[k]).log2();
    assert!(order > 1.7, "order {order}");
  }
}

/// The whole flight at half the step ends in the same orbit.
#[test]
#[ignore = "flies a whole mission: run in release"]
fn half_the_step_reaches_the_same_orbit()
{
  let mut mission = EarthAscent::new(vehicles(), &nominal()).unwrap();
  mission.steps_per_period = mission.steps_per_period.map(|n| 2 * n);
  let fine = fly(mission, 50);
  let coarse = nominal_flight();
  let end = |flown: &Flown| flown.flight.insertion.unwrap();
  let (a, b) = (end(coarse), end(&fine));
  println!("time {} mass {} apsides {:?} {:?}", a.time - b.time,
    a.mass - b.mass, a.apsis_errors(&coarse.mission),
    b.apsis_errors(&fine.mission));
  println!("bending {:e} {:e}", coarse.flight.stack_summary.bending_moment.value,
    fine.flight.stack_summary.bending_moment.value);
  assert!(shortcomings(&fine).is_empty());
  // One control period of the cut-off, and its propellant: 3.1 t/s.
  assert_near(a.time, b.time, 0.021, "time");
  assert_near(a.mass, b.mass, 62.0, "mass");
  let bending = |flown: &Flown| flown.flight.stack_summary.bending_moment.value;
  assert_near(bending(coarse), bending(&fine), 0.01 * bending(&fine), "bending");
}

/// The end of the burn is a state that the satellite library can fly: its
/// elements give the state back, one revolution in the field with J2 keeps the
/// energy, and the node goes back as first-order theory says.
#[test]
#[ignore = "flies a whole mission: run in release"]
fn the_satellite_library_flies_one_orbit_from_the_insertion()
{
  let insertion = nominal_flight().flight.insertion.unwrap();
  let planet = Planet::<f64>::earth();
  let mu = planet.gravitational_parameter;
  let start = insertion.elements.unwrap();
  let orbit = KeplerOrbit
  {
    gravitational_parameter: mu,
    semimajor_axis: start.semi_major_axis,
    eccentricity: start.eccentricity,
    inclination: start.inclination,
    right_ascension: start.right_ascension,
    argument_of_periapsis: start.argument_of_periapsis,
    mean_anomaly: start.mean_anomaly,
  };
  for state in [kepler_state(orbit).unwrap(),
    propagate_kepler(orbit, start.period).unwrap()]
  {
    let r = [state.position.x, state.position.y, state.position.z];
    let v = [state.velocity.x, state.velocity.y, state.velocity.z];
    assert!(norm(&subtract(&r, &insertion.position)) < 1.0e-2);
    assert!(norm(&subtract(&v, &insertion.velocity)) < 1.0e-5);
  }

  let (r, v) = (insertion.position, insertion.velocity);
  let mut state = [r[0], r[1], r[2], v[0], v[1], v[2]];
  let settings = Rk89Settings
  {
    tolerance: 1.0e-6, initial_step: 10.0, absolute_floor: 1.0e-3,
    absolute_cap: 300.0, max_steps: 100_000,
  };
  let mut lowest = f64::INFINITY;
  let step = start.period / 60.0;
  for k in 0..60
  {
    let from = f64::from(k) * step;
    state = rk89_propagate(from, state, from + step, settings, |_, y| {
      let g = gravitational_acceleration(&planet, &[y[0], y[1], y[2]]);
      [y[3], y[4], y[5], g[0], g[1], g[2]]
    }).unwrap();
    let place = [state[0], state[1], state[2]];
    lowest = lowest.min(geodetic_position(&planet, &place).altitude);
  }
  let (r1, v1) =
    ([state[0], state[1], state[2]], [state[3], state[4], state[5]]);
  let before = specific_orbital_energy(&planet, &r, &v);
  let after = specific_orbital_energy(&planet, &r1, &v1);
  assert_near(after, before, 1.0e-10 * before.abs(), "energy");
  // The ship stays in orbit: 190 km is above what drag brings down in a turn.
  assert!(lowest > 190.0e3, "{lowest}");
  let end = orbital_elements(mu, &r1, &v1).unwrap();
  let expected = node_regression_per_revolution(
    &planet, start.semi_major_axis * (1.0 - start.eccentricity.powi(2)),
    start.inclination);
  let node = end.right_ascension - start.right_ascension;
  println!("lowest {lowest} node {node:e} expected {expected:e}");
  assert_near(node, expected, 0.01 * expected.abs(), "node");
}

/// Two flights of one configuration are one flight, and one in pieces of any
/// size, through the separation, is that flight too.
#[test]
#[ignore = "flies a whole mission: run in release"]
fn a_whole_flight_in_pieces_has_the_same_bits()
{
  let flown = nominal_flight();
  let mut flight = AscentFlight::on_the_pad(&flown.mission, vehicles());
  let mut none = crate::simulation::NoRecorder;
  let status = loop
  {
    match advance(&flown.mission, vehicles(), &mut flight, &mut none, 777)
    {
      AscentStatus::Paused => {}
      AscentStatus::AtSeparation =>
        separate(&flown.mission, vehicles(), &mut flight),
      status => break status,
    }
  };
  assert_eq!(status, AscentStatus::CutOff);
  assert!(flight == flown.flight);
}

fn report(name: &str, flown: &Flown)
{
  let flight = &flown.flight;
  let (errors, plane, left) = flight.insertion.map_or(
    ([f64::NAN; 2], f64::NAN, f64::NAN), |i| (
      i.apsis_errors(&flown.mission).unwrap_or([f64::NAN; 2]),
      i.plane_error(&flown.mission).to_degrees(), i.usable_propellant));
  println!("{name:<18} {:?} apsides {:+7.1} {:+8.1} m, plane {plane:.4} deg, \
    left {:5.1} t, q {:4.1} kPa, M {:4.1} MN m, load angle {:4.0} Pa rad, \
    gimbal {:4.1} {:4.1} deg, slosh {:.2} m; held {:.2} {:.2} s {:?}",
    flown.status, errors[0], errors[1], left / 1.0e3,
    flight.stack_summary.dynamic_pressure.value / 1.0e3,
    flight.stack_summary.bending_moment.value / 1.0e6,
    flight.stack_monitor.load_angle.value,
    flight.stack_monitor.gimbal_angle.value.to_degrees(),
    flight.ship_monitor.gimbal_angle.value.to_degrees(),
    flight.stack_monitor.slosh_displacement.value,
    flight.stack_summary.slosh_held_time, flight.ship_summary.slosh_held_time,
    shortcomings(flown));
}

/// Twenty flights in the median west wind with moderate turbulence, seed 2026,
/// flights 1 to 20. Success, fixed before the set was flown: the cut-off by the
/// law, [`tolerance`] on the orbit, propellant left, and no peak beyond its
/// limit. A flight that ran away or stopped is a failure like any other.
///
/// Asked: at least 17 of 20. For 3 failures in 20 the reliability is above 65
/// percent with 95 percent confidence (Clopper and Pearson); twenty flights
/// cannot say more, and are no proof of a design.
#[test]
#[ignore = "flies twenty missions: run in release"]
fn dispersed_flights_reach_the_orbit()
{
  let environment = windy_environment(
    Planet::earth(), us_standard_atmosphere_1976(), WindPercentile::Fifty,
    270.0_f64.to_radians(), Some(TurbulenceSeverity::Moderate)).unwrap();
  let set: Vec<_> = (1..=20).map(|number| EarthAscentConfiguration
  {
    environment,
    dispersions: sampled_dispersions(
      &starship_dispersion_spread(), 2026, number, true),
    ..nominal()
  }).collect();
  let mut tally =
    CampaignTally { succeeded: 0, missed: 0, ran_away: 0, stopped: 0 };
  for (index, flown) in fly_all(&set).iter().enumerate()
  {
    report(&format!("flight {}", index + 1), flown);
    let count = if shortcomings(flown).is_empty()
    {
      &mut tally.succeeded
    }
    else if flight_ran_away(flown.status)
    {
      &mut tally.ran_away
    }
    else if flown.status == AscentStatus::CutOff
    {
      &mut tally.missed
    }
    else
    {
      &mut tally.stopped
    };
    *count += 1;
  }
  println!("{tally:?}");
  assert_eq!(tally.flown(), 20);
  assert!(tally.succeeded >= 17, "{tally:?}");
}

/// The wind that NASA's envelope exceeds on one day in twenty, from three
/// sides, and the loss of an engine: one of the booster at 30 s, one vacuum
/// engine and one sea-level engine of the ship at 200 s, and a ship engine that
/// never starts. Each must reach the orbit.
#[test]
#[ignore = "flies seven missions: run in release"]
fn strong_wind_and_a_lost_engine_do_not_cost_the_orbit()
{
  let windy = |from: f64| EarthAscentConfiguration
  {
    environment: windy_environment(
      Planet::earth(), us_standard_atmosphere_1976(),
      WindPercentile::NinetyFive, from.to_radians(), None).unwrap(),
    ..nominal()
  };
  let mut booster = nominal();
  booster.dispersions.engine_failures[0] =
    Some(EngineFailure { engine: 5, time: 30.0 });
  let ship = |engine: usize, time: f64| {
    let mut configuration = nominal();
    configuration.ship_engine_failures[0] =
      Some(EngineFailure { engine, time });
    configuration
  };
  let cases = [("wind from west", windy(270.0)),
    ("wind from east", windy(90.0)), ("wind from north", windy(0.0)),
    ("booster engine out", booster), ("vacuum engine out", ship(4, 200.0)),
    ("sea-level engine", ship(0, 200.0)), ("one never starts", ship(4, 100.0))];
  let configurations: Vec<_> = cases.iter().map(|case| case.1).collect();
  let flown = fly_all(&configurations);
  for ((name, _), flown) in cases.iter().zip(&flown)
  {
    report(name, flown);
  }
  for ((name, _), flown) in cases.iter().zip(&flown)
  {
    assert_eq!(shortcomings(flown), Vec::<String>::new(), "{name}");
  }
}
