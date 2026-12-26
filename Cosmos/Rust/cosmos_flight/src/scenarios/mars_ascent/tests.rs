//! Tests of the ascent from Mars. Numbers in brackets are equations of
//! `documents/derivations/MarsAscentFlight.md`; its section 13 lists them.
//!
//! The tests that fly a whole mission are `#[ignore]`d: a flight takes
//! seconds in release and minutes in a debug build. Run them with
//!
//! ```text
//! cargo test --release -p cosmos_flight mars_ascent -- --include-ignored
//! ```

use std::sync::OnceLock;

use super::*;
use cosmos_numerical::linear_algebra::fixed_size::add_scaled;

use crate::simulation::mass_properties::internal_flow;
use crate::simulation::{NoRecorder, TimeHistory};

type Ship = ShapedVehicle<f64, STAGE_COORDINATES>;
type Flight = MarsAscentFlight<f64, STAGE_COORDINATES>;

const PAYLOAD: f64 = 50.0e3;

fn ship() -> &'static (Ship, MarsAscentConfiguration<f64>)
{
  static SHIP: OnceLock<(Ship, MarsAscentConfiguration<f64>)> = OnceLock::new();
  SHIP.get_or_init(|| {
    let (starship, shaped) = mars_ascent_ship(PAYLOAD).unwrap();
    let nominal = nominal_configuration(&starship, &shaped.vehicle).unwrap();
    (shaped, nominal)
  })
}

fn close(actual: f64, expected: f64, tolerance: f64)
{
  assert!((actual - expected).abs() <= tolerance,
    "{actual} against {expected}, tolerance {tolerance}");
}

fn mission() -> (&'static Ship, MarsAscentMission<f64>)
{
  let (shaped, nominal) = ship();
  (shaped, plan_mars_ascent(&shaped.vehicle, nominal).unwrap())
}

// -- closed forms -----------------------------------------------------------

/// The transfer ellipse has its aphelion at Mars and its perihelion at the
/// Earth; (10.1) must agree with its speed from the angular momentum,
/// `h = sqrt(2 mu r1 r2 / (r1 + r2))`, which the code does not use.
#[test]
fn the_way_home_starts_with_the_aphelion_speed_of_hohmanns_ellipse()
{
  let mars = MARS_ORBIT_SEMI_MAJOR_AXIS * ASTRONOMICAL_UNIT;
  let earth = EARTH_ORBIT_SEMI_MAJOR_AXIS * ASTRONOMICAL_UNIT;
  let sun = SUN_GRAVITATIONAL_PARAMETER;
  let momentum = (2.0 * sun * mars * earth / (mars + earth)).sqrt();
  let excess = mars_to_earth_excess_speed::<f64>();
  close(excess, (sun / mars).sqrt() - momentum / mars, 1.0e-9);
  close(excess, 2649.0, 1.0);
  // The other way the ship leaves the Earth faster than the Earth moves.
  close(hohmann_excess_speed(sun, earth, mars),
    momentum / earth - (sun / earth).sqrt(), 1.0e-9);
}

/// Far away the kinetic energy that is left is that of the excess speed.
#[test]
fn the_injection_leaves_the_excess_speed_at_infinity()
{
  let (parameter, radius) = (4.2828e13, 3.4962e6);
  let (speed, excess) = (3536.6, 2649.0);
  let change = injection_velocity_change(parameter, radius, speed, excess);
  let left = 0.5 * (speed + change) * (speed + change) - parameter / radius;
  close(left, 0.5 * excess * excess, 1.0e-6 * left);
  // From rest at infinity nothing but the excess speed is needed.
  close(injection_velocity_change(0.0, radius, 0.0, excess), excess, 1.0e-9);
}

#[test]
fn the_payload_closed_form_inverts_the_rocket_equation()
{
  let (exhaust, propellant, inert) = (3553.0, 1.5e6, 1.6e5);
  let payload =
    payload_for_velocity_change(exhaust, 6000.0, propellant, inert);
  let change =
    ideal_velocity_change(exhaust, inert + payload + propellant, propellant);
  close(change, 6000.0, 1.0e-8);
  let nothing =
    payload_for_velocity_change(exhaust, 9000.0, propellant, inert);
  assert!(nothing < 0.0);
}

// -- the pad ----------------------------------------------------------------

/// (3.1) and (3.2): at the release the thrust carries the weight, and the
/// propellant that has gone is the integral of the flow, here by Simpson's
/// rule on the flow of the engine model.
#[test]
fn the_ship_is_released_when_its_thrust_carries_it()
{
  let (shaped, mission) = mission();
  let vehicle = &shaped.vehicle;
  let release = &mission.release;
  close(release.thrust / (release.mass * release.gravity), 1.0, 1.0e-12);
  // Gravity at 39.8 degrees, less the centrifugal acceleration.
  close(release.gravity, 3.72, 0.02);

  let engine_sum = |of: &dyn Fn(usize) -> f64| -> f64 {
    (0..vehicle.engines.len()).map(of).sum()
  };
  let flow = |time: f64| engine_sum(&|i| {
    let engine = &vehicle.engines[i].engine;
    let share = 1.0 - (-time / engine.throttle_time_constant).exp();
    engine_output(engine, share * engine.design_chamber_pressure, 700.0)
      .mass_flow
  });
  let count = 200;
  let width = release.time / count as f64;
  let used = (0..count).map(|k| {
    let start = k as f64 * width;
    width / 6.0 * (flow(start) + 4.0 * flow(start + 0.5 * width)
      + flow(start + width))
  }).sum::<f64>();
  let before: f64 = mission.configuration.propellant.iter().sum();
  let after: f64 = release.propellant.iter().sum();
  close(before - after, used, 1.0e-6 * used);
  // All six engines burn the same mixture, so it leaves the tanks.
  let [oxygen, methane] = [0, 1].map(|tank|
    mission.configuration.propellant[tank] - release.propellant[tank]);
  close(oxygen / methane, vehicle.engines[0].engine.mixture_ratio, 1.0e-9);
}

#[test]
fn a_ship_too_heavy_for_its_engines_is_not_released()
{
  let (shaped, nominal) = ship();
  let mut weak = *nominal;
  weak.dispersions.thrust = 0.4;
  assert_eq!(plan_mars_ascent(&shaped.vehicle, &weak).unwrap_err(),
    MarsAscentError::ThrustBelowWeight);
}

/// (3.5): nothing that has a spring moves when the ship is let go. The axial
/// coordinate is the one that would ring: started undeformed it would swing
/// to twice its static value.
#[test]
fn the_structure_does_not_ring_at_the_release()
{
  let (shaped, mission) = mission();
  let vehicle = &shaped.vehicle;
  let mut flight = mars_ascent_on_the_pad(vehicle, &mission);
  let before = flight.vehicle.motion;
  assert!(before.generalized_displacement[4].abs() > 0.1);
  let mut history = TimeHistory::new(1);
  fly_mars_ascent(vehicle, &mission, &mut flight, &mut history, 1);
  let after = flight.vehicle.motion;
  // In one period of 20 ms the mode of 61 rad/s would do 0.66 of its
  // amplitude from an undeformed start. The thrust still grows by 13 %.
  let moved = (after.generalized_displacement[4]
    - before.generalized_displacement[4]).abs();
  assert!(moved < 0.03 * before.generalized_displacement[4].abs(), "{moved}");
  // No torque either: the ship keeps its attitude.
  assert!(angle_between(&before.quaternion, &after.quaternion) < 1.0e-4);
}

#[test]
fn elimination_solves_a_system_that_needs_row_exchanges()
{
  let mut matrix = [[0.0, 2.0, 1.0], [1.0, -1.0, 0.0], [3.0, 0.0, -2.0]];
  let mut right = [7.0, -1.0, -3.0];
  assert!(solve_linear_system(&mut matrix, &mut right, 3));
  for (x, expected) in right.iter().zip([1.0, 2.0, 3.0])
  {
    close(*x, expected, 1.0e-14);
  }
  let mut singular = [[1.0, 2.0], [2.0, 4.0]];
  assert!(!solve_linear_system(&mut singular, &mut [1.0, 1.0], 2));
}

// -- the plan ---------------------------------------------------------------

/// (4.1): due east gives the least inclination, the geocentric latitude, and
/// the site lies in the plane. The speed is that of the vis-viva equation at
/// the periapsis.
#[test]
fn the_plan_puts_the_orbit_over_the_site()
{
  let (_, mission) = mission();
  let configuration = &mission.configuration;
  let (_, position) = pad_position(configuration, mission.release.time);
  let normal = &mission.target.plane_normal;
  close(norm(normal), 1.0, 1.0e-14);
  close(dot(normal, &position) / norm(&position), 0.0, 1.0e-14);
  let latitude = (position[2] / norm(&position)).asin();
  close(normal[2].acos(), latitude, 1.0e-12);

  let planet = &configuration.environment.planet;
  let (near, far) =
    (planet.equatorial_radius + 100.0e3, planet.equatorial_radius + 250.0e3);
  close(mission.target.radius, near, 1.0e-6);
  close(0.5 * mission.target.speed.powi(2)
      - planet.gravitational_parameter / near,
    -planet.gravitational_parameter / (near + far), 1.0e-6);
}

#[test]
fn inclined_planes_have_the_inclination_that_was_asked_for()
{
  let (shaped, nominal) = ship();
  let mut inclined = *nominal;
  for southward in [false, true]
  {
    let inclination = 50.0_f64.to_radians();
    inclined.orbit.plane = OrbitPlane::Inclined { inclination, southward };
    let mission = plan_mars_ascent(&shaped.vehicle, &inclined).unwrap();
    close(mission.target.plane_normal[2].acos(), inclination, 1.0e-12);
    let azimuth = mission.program.downrange_azimuth;
    assert_eq!(azimuth.cos() < 0.0, southward);
  }
  inclined.orbit.plane =
    OrbitPlane::Inclined { inclination: 0.3, southward: false };
  assert_eq!(plan_mars_ascent(&shaped.vehicle, &inclined).unwrap_err(),
    MarsAscentError::NoLaunchAzimuth);
}

/// (6.3): after the cut-off the chamber pressure decays exponentially, and the
/// impulse that is left is that of the lead at full thrust.
#[test]
fn the_cutoff_lead_has_the_impulse_of_the_tail_off()
{
  let (shaped, mission) = mission();
  let engines = &shaped.vehicle.engines;
  let thrust = |time: f64| -> f64 {
    engines.iter().map(|installed| {
      let engine = &installed.engine;
      let pressure = chamber_pressure_after(
        engine.design_chamber_pressure, 0.0, engine.throttle_time_constant,
        time);
      engine_output(engine, pressure, 0.0).thrust
    }).sum()
  };
  let (count, width) = (4000, 1.0e-3);
  let impulse: f64 = (0..count).map(|k| {
    let start = k as f64 * width;
    0.5 * width * (thrust(start) + thrust(start + width))
  }).sum();
  close(impulse / thrust(0.0), mission.cutoff_lead, 1.0e-5);
}

#[test]
fn inputs_out_of_their_domain_are_refused()
{
  let (shaped, nominal) = ship();
  let refused = |change: &dyn Fn(&mut MarsAscentConfiguration<f64>)| {
    let mut configuration = *nominal;
    change(&mut configuration);
    plan_mars_ascent(&shaped.vehicle, &configuration).unwrap_err()
  };
  assert_eq!(refused(&|c| c.site.ground.latitude = 1.6),
    MarsAscentError::OutOfRange("site"));
  // Degrees in place of radians.
  assert_eq!(refused(&|c| c.site.ground.latitude = 39.8),
    MarsAscentError::OutOfRange("site"));
  assert_eq!(refused(&|c| c.site.origin_height = -1.0),
    MarsAscentError::OutOfRange("origin_height"));
  assert_eq!(refused(&|c| c.orbit.insertion_altitude = f64::NAN),
    MarsAscentError::NotPositive("insertion_altitude"));
  // The insertion would take over above the orbit.
  assert_eq!(refused(&|c| c.shape.handover_altitude = 120.0e3),
    MarsAscentError::OutOfRange("handover_altitude"));
  assert_eq!(refused(&|c| c.solution_periods = 0),
    MarsAscentError::NotPositive("solution_periods"));
  assert_eq!(refused(&|c| c.excess_speed = -1.0),
    MarsAscentError::NotPositive("excess_speed"));
  assert_eq!(refused(&|c| c.criteria.speed_tolerance = 0.0),
    MarsAscentError::NotPositive("speed_tolerance"));
  assert_eq!(refused(&|c| c.propellant[0] *= 1.1),
    MarsAscentError::InvalidPhaseSettings);
  assert_eq!(refused(&|c| c.latest_time = f64::NAN),
    MarsAscentError::InvalidPhaseSettings);
  // One step in a control period does not follow the drained ship.
  assert!(matches!(refused(&|c| c.steps_per_period = 1),
    MarsAscentError::StepTooLong(product) if product > 2.83));
  assert_eq!(mars_ascent_ship::<f64>(-1.0).unwrap_err(),
    MarsAscentError::OutOfRange("payload_mass"));
}

// -- the first seconds, short enough for a debug build ----------------------

/// 3 seconds of flight in one call and in calls of 1, 2, 3, ... periods.
#[test]
fn a_flight_in_pieces_has_the_same_bits()
{
  let (shaped, mission) = mission();
  let vehicle = &shaped.vehicle;
  let total = 150;
  let mut whole = mars_ascent_on_the_pad(vehicle, &mission);
  assert_eq!(MarsAscentStatus::Paused,
    fly_mars_ascent(vehicle, &mission, &mut whole, &mut NoRecorder, total));
  let mut pieces = mars_ascent_on_the_pad(vehicle, &mission);
  let (mut left, mut piece) = (total, 1);
  while left > 0
  {
    let now = piece.min(left);
    fly_mars_ascent(vehicle, &mission, &mut pieces, &mut NoRecorder, now);
    left -= now;
    piece += 1;
  }
  assert_eq!(whole, pieces);
  close(whole.vehicle.time, mission.release.time + 3.0, 1.0e-9);
}

/// Without air and wind the vertical rise is a rocket in a field of gravity:
/// `v = c ln(m0/m) - g t` with the thrust growing to its value.
#[test]
fn the_rise_follows_the_rocket_equation()
{
  let (shaped, mission) = mission();
  let vehicle = &shaped.vehicle;
  let mut flight = mars_ascent_on_the_pad(vehicle, &mission);
  fly_mars_ascent(vehicle, &mission, &mut flight, &mut NoRecorder, 200);
  let start = flight.events.release.unwrap();
  let now = mark_of_truth(vehicle, &mission, &flight.vehicle);
  let pressure = mission.configuration.environment.atmosphere
    .state_at_altitude(now.altitude).pressure;
  let output = |engine| engine_output(
    engine, engine.design_chamber_pressure, pressure);
  let (thrust, flow) = vehicle.engines.iter()
    .map(|installed| output(&installed.engine))
    .fold((0.0, 0.0), |sum, one| (sum.0 + one.thrust, sum.1 + one.mass_flow));
  let time = now.time - start.time;
  let expected = thrust / flow * (start.mass / now.mass).ln()
    - mission.release.gravity * time;
  // Back pressure during the rise of the thrust, drag and the deflection of
  // the axis are left out of the closed form: a centimetre per second of 20.
  close(now.ground_speed, expected, 0.03);
}

// -- dispersions ------------------------------------------------------------

#[test]
fn dispersed_flights_are_reproducible_and_spread_as_stated()
{
  let (shaped, nominal) = ship();
  let vehicle = &shaped.vehicle;
  let uncertainty = MarsAscentUncertainty::estimates();
  let drawn = |trajectory: u32| dispersed_configuration(
    vehicle, nominal, &uncertainty,
    &RandomStream { seed: 7, trajectory, channel: DISPERSION_CHANNEL });
  assert_eq!(drawn(3), drawn(3));
  assert_ne!(drawn(3).dispersions, drawn(4).dispersions);

  let count = 4000;
  let mut sums = [0.0; 4];
  let mut failures = 0;
  for trajectory in 0..count
  {
    let configuration = drawn(trajectory);
    let dispersions = &configuration.dispersions;
    assert!(dispersions.is_valid(vehicle.engines.len()));
    let deviations = [
      dispersions.density.ln() / uncertainty.density_logarithm,
      (dispersions.thrust - 1.0) / uncertainty.thrust,
      (dispersions.dry_mass - 1.0) / uncertainty.dry_mass,
      dispersions.navigation_errors.velocity[1]
        / uncertainty.navigation_velocity];
    for (sum, deviation) in sums.iter_mut().zip(deviations)
    {
      *sum += deviation * deviation;
    }
    failures += dispersions.engine_failures.iter().flatten().count();
    assert!((1.0..=2.3).contains(&dispersions.crossflow_drag));
  }
  // The variance of a sample of n has the deviation sqrt(2/n), here 0.022.
  for sum in sums
  {
    close(sum / f64::from(count), 1.0, 0.09);
  }
  let expected = 6.0 * uncertainty.engine_failure_probability;
  close(failures as f64 / f64::from(count), expected, 0.04);
}

// -- whole flights ----------------------------------------------------------

/// Everything that a test wants from the samples of a flight, summed with code
/// of its own.
#[derive(Default)]
struct Observer
{
  first: Option<([f64; 3], [f64; 3])>,
  last: Option<([f64; 3], [f64; 3])>,
  last_flow: Option<(f64, f64)>,
  flow_integral: f64,
  last_drain: [f64; 3],
  /// J/kg, m^2/s and m/s: what the drain adds to the budgets of energy,
  /// angular momentum and ground speed. `drain_rates` has the parts.
  drain: [f64; 3],
}

impl FlightRecorder<f64, STAGE_COORDINATES> for Observer
{
  fn record(&mut self, sample: &FlightSample<f64, STAGE_COORDINATES>)
  {
    let now = (sample.position, sample.velocity);
    self.first.get_or_insert(now);
    self.last = Some(now);
    let (time, flow) = (sample.state.time, sample.mass_flow);
    let drain = drain_rates(sample);
    if let Some((earlier, before)) = self.last_flow
    {
      let width = 0.5 * (time - earlier);
      self.flow_integral += width * (before + flow);
      for k in 0..3
      {
        self.drain[k] += width * (self.last_drain[k] + drain[k]);
      }
    }
    self.last_drain = drain;
    self.last_flow = Some((time, flow));
  }
}

/// Equation (9.3): the propellant that flows through the turning ship exerts
/// `-2 omega x q`, and the centre of mass moves in the ship as the tanks drain.
/// Rates of what the two add to energy, axial momentum and ground speed.
fn drain_rates(sample: &FlightSample<f64, STAGE_COORDINATES>) -> [f64; 3]
{
  let (shaped, nominal) = ship();
  let vehicle = &shaped.vehicle;
  let mut engine_flow = [0.0; ENGINE_CAPACITY];
  let mut tank_flow = [0.0; TANK_CAPACITY];
  for (i, installed) in vehicle.engines.iter().enumerate()
  {
    let engine = &installed.engine;
    let flow =
      engine_output(engine, sample.state.chamber_pressure[i], 0.0).mass_flow;
    let fuel = flow / (1.0 + engine.mixture_ratio);
    engine_flow[i] = flow;
    tank_flow[installed.main_feed.oxidizer_tank] += flow - fuel;
    tank_flow[installed.main_feed.fuel_tank] += fuel;
  }
  let momentum = internal_flow(
    vehicle, &sample.state.propellant, &tank_flow, &engine_flow)
    .unwrap().relative_momentum;
  // The part of the tanks alone is the rate of the first moment.
  let moment_rate = internal_flow(
    vehicle, &sample.state.propellant, &tank_flow, &[0.0; ENGINE_CAPACITY])
    .unwrap().relative_momentum;
  let mass =
    mass_properties(vehicle, 1.0, &sample.state.propellant).integrals;
  let center = scale(&mass.first_moment, 1.0 / mass.mass);
  let flow: f64 = tank_flow.iter().sum();
  let rotation = rotation_matrix(&sample.state.motion.quaternion);
  let drift = scale(
    &add_scaled(&moment_rate, flow, &center), 1.0 / mass.mass);
  let planet = &nominal.environment.planet;
  let gravity = gravitational_acceleration(planet, &sample.position);
  let omega = &sample.state.motion.angular_velocity;
  // The velocity taken for the centre of mass is that of the material there,
  // and that point moves: `omega x drift`.
  let force = add_scaled(&cross(omega, &drift), -2.0 / sample.mass,
    &cross(omega, &momentum));
  let drift = matrix_vector_product(&rotation, &drift);
  let force = matrix_vector_product(&rotation, &force);
  let relative = subtract(
    &sample.velocity, &surface_frame_velocity(planet, &sample.position));
  let along = scale(&relative, 1.0 / norm(&relative).max(1.0e-3));
  [
    dot(&sample.velocity, &force) - dot(&gravity, &drift),
    cross(&sample.position, &force)[2] + cross(&drift, &sample.velocity)[2],
    dot(&along, &force),
  ]
}

struct Nominal
{
  mission: MarsAscentMission<f64>,
  flight: Flight,
  result: MarsAscentResult<f64>,
  observer: Observer,
}

/// The nominal flight, flown once for all tests.
fn nominal() -> &'static Nominal
{
  static NOMINAL: OnceLock<Nominal> = OnceLock::new();
  NOMINAL.get_or_init(|| {
    let (shaped, mission) = mission();
    let vehicle = &shaped.vehicle;
    let mut flight = mars_ascent_on_the_pad(vehicle, &mission);
    let mut observer = Observer::default();
    fly_mars_ascent(vehicle, &mission, &mut flight, &mut observer, usize::MAX);
    let result = mars_ascent_result(vehicle, &mission, &flight);
    Nominal { mission, flight, result, observer }
  })
}

#[test]
#[ignore = "flies a whole mission: seconds in release, minutes in debug"]
fn the_nominal_flight_reaches_its_orbit_with_margin()
{
  let Nominal { flight, result, mission, .. } = nominal();
  println!("{result:#?}\n{:#?}", flight.events);
  assert_eq!(result.status, MarsAscentStatus::EnginesOut);
  assert!(result.reached_orbit && result.can_inject);
  // A tenth of the tolerances or better without dispersions.
  close(result.radius_error, 0.0, 200.0);
  close(result.speed_error, 0.0, 0.5);
  close(result.flight_path_error.to_degrees(), 0.0, 0.01);
  close(result.plane_error.to_degrees(), 0.0, 0.01);
  assert!(result.velocity_margin > 1000.0);

  let events = &flight.events;
  let times: Vec<f64> = [events.release, events.pitch_over,
    events.gravity_turn, events.handover, events.cutoff, events.engines_out]
    .iter().map(|event| event.unwrap().time).collect();
  assert!(times.windows(2).all(|pair| pair[0] < pair[1]), "{times:?}");

  // Time goes on for the ship as the calls are counted.
  close(flight.vehicle.time, mission.release.time
    + 0.02 * f64::from(flight.vehicle.control_periods), 1.0e-7);
}

/// Sourced limits: dynamic pressure and acceleration that the ship has flown
/// on the Earth, gimbal angle and rate of the configuration. The others are
/// ESTIMATES; note, section 12.
#[test]
#[ignore = "flies a whole mission: seconds in release, minutes in debug"]
fn the_peaks_stay_inside_the_limits()
{
  let Nominal { flight, .. } = nominal();
  let summary = &flight.summary;
  let record = &flight.record;
  assert!(summary.dynamic_pressure.value < 0.05 * FLOWN_DYNAMIC_PRESSURE);
  assert!(summary.axial_specific_force.value < FLOWN_ACCELERATION);
  assert!(record.gimbal_angle.value < 15.0_f64.to_radians());
  assert!(record.gimbal_rate.value < 20.0_f64.to_radians());
  // The wall alone, 3.97 mm of steel on a radius of 4.5 m, bends with
  // `M / (pi R^2 t)`. Hard-rolled 304L yields beyond 500 MPa; a thin shell
  // buckles far earlier. ESTIMATE of what is harmless: 20 MPa.
  let stress = summary.bending_moment.value
    / (std::f64::consts::PI * 4.5 * 4.5 * 3.97e-3);
  assert!(stress < 20.0e6, "{stress}");
  // Linear slosh: a tenth of the tank's radius. ESTIMATE.
  assert!(record.slosh_amplitude.value < 0.45);
  // Bare steel that radiates 5 kW/m^2 stays below 600 K.
  assert!(summary.heat_flux.value < 5.0e3);
  assert!(summary.slosh_held_time < 1.0);
  assert_eq!(summary.extrapolated_atmosphere_time, 0.0);
}

/// (7.1): what left the tanks is the integral of the flow of the engines.
#[test]
#[ignore = "flies a whole mission: seconds in release, minutes in debug"]
fn the_propellant_used_is_the_integral_of_the_flow()
{
  let Nominal { flight, result, mission, observer } = nominal();
  let pad: f64 = mission.configuration.propellant.iter().sum::<f64>()
    - mission.release.propellant.iter().sum::<f64>();
  println!("used {} pad {pad} summary {} trapezoids {}",
    result.propellant_used, flight.summary.propellant_used,
    observer.flow_integral);
  close(pad + flight.summary.propellant_used, result.propellant_used, 1.0e-4);
  // The trapezoids of 20 ms miss a little of the start and of the tail-off.
  close(observer.flow_integral, flight.summary.propellant_used, 5.0);
  // The mass of the vehicle knows of nothing else.
  let release = flight.events.release.unwrap().mass;
  close(release - result.mass, flight.summary.propellant_used, 1.0e-4);
}

/// (8.2), (9.1), (9.2) with the terms of the drain, (9.3): the budgets close
/// to a few millionths, the trapezoids of 20 ms. Without those terms they miss
/// by 25 millionths.
#[test]
#[ignore = "flies a whole mission: seconds in release, minutes in debug"]
fn the_budgets_of_speed_energy_and_angular_momentum_close()
{
  let Nominal { flight, mission, observer, .. } = nominal();
  let planet = &mission.configuration.environment.planet;
  let record = &flight.record;
  let (first, last) = (observer.first.unwrap(), observer.last.unwrap());

  let energy = |(r, v): &([f64; 3], [f64; 3])| {
    0.5 * norm_squared(v) - gravitational_potential(planet, r)
  };
  let gain = energy(&last) - energy(&first);
  println!("energy {gain} work {} drain {:?}", record.specific_work,
    observer.drain);
  close(gain, record.specific_work + observer.drain[0], 5.0e-6 * gain);
  close(record.first_energy, energy(&first), 1.0e-6);

  let momentum = |(r, v): &([f64; 3], [f64; 3])| r[0] * v[1] - r[1] * v[0];
  let gain = momentum(&last) - momentum(&first);
  println!("momentum {gain} torque {}", record.axial_torque_impulse);
  close(gain, record.axial_torque_impulse + observer.drain[1],
    5.0e-6 * gain);

  let budget = &record.budget;
  let speed = |(r, v): &([f64; 3], [f64; 3])| {
    norm(&subtract(v, &surface_frame_velocity(planet, r)))
  };
  let sum = budget.thrust - budget.steering_loss - budget.drag_loss
    - budget.gravity_loss;
  println!("speed {} budget {sum}", speed(&last) - speed(&first));
  close(speed(&last) - speed(&first), sum + observer.drain[2], 0.01);
}

/// The insertion against a planar point mass without air that steers by
/// `tan(pitch) = a + b t` in inertial axes, flown with SciPy 1.18.1
/// (solve_ivp, DOP853, tolerance 1e-11) and solved with fsolve for a, b and the
/// duration. Inputs: from the hand-over of this flight radius 3,392,872.7 m,
/// 266.9 m/s up, 500.508 m/s in all, 1,520,203.03 kg; 15,848,921 N and
/// 4,460.25 kg/s; mu, J2 and radius of the planet of this module; target
/// periapsis and apoapsis 100 and 250 km. It burns for 214.823 s and arrives
/// with 562,040.6 kg. The flight must cost the same but for the
/// attitude error, drag and the frozen steering: 600 kg are 0.13 s of burning.
#[test]
#[ignore = "flies a whole mission: seconds in release, minutes in debug"]
fn the_insertion_costs_what_a_point_mass_needs()
{
  let Nominal { flight, result, mission, .. } = nominal();
  let handover = flight.events.handover.unwrap();
  close(handover.mass, 1_520_203.0, 1.0);
  close(handover.speed, 500.508, 1.0e-3);
  close(result.mass, 562_040.6, 600.0);
  let burn = flight.events.cutoff.unwrap().time + mission.cutoff_lead
    - handover.time;
  close(burn, 214.823, 0.13);
}

/// The first 40 s, with the pitch-over, in 2, 4 and 8 steps per period. The
/// command is held over a period and the mass over a step, so the difference
/// falls with the square of the step at least.
#[test]
#[ignore = "seconds in release, minutes in debug"]
fn halving_the_step_shrinks_the_error()
{
  let (shaped, nominal) = ship();
  let flown: Vec<Flight> = [2, 4, 8].iter().map(|&steps| {
    let mut configuration = *nominal;
    configuration.steps_per_period = steps;
    let mission = plan_mars_ascent(&shaped.vehicle, &configuration).unwrap();
    let mut flight = mars_ascent_on_the_pad(&shaped.vehicle, &mission);
    fly_mars_ascent(
      &shaped.vehicle, &mission, &mut flight, &mut NoRecorder, 2000);
    flight
  }).collect();
  let apart = |a: &Flight, b: &Flight| {
    let (a, b) = (&a.vehicle.motion, &b.vehicle.motion);
    (norm(&subtract(&a.position, &b.position)),
      norm(&subtract(&a.velocity, &b.velocity)))
  };
  let coarse = apart(&flown[0], &flown[1]);
  let fine = apart(&flown[1], &flown[2]);
  println!("2 to 4: {coarse:?}; 4 to 8: {fine:?}");
  assert!(coarse.0 < 1.0e-2 && coarse.1 < 1.0e-3);
  assert!(coarse.0 > 3.0 * fine.0);
}

/// Twenty flights of a seed that was never used to choose anything. The
/// criterion was stated before they were flown: at least 18 of 20 end in the
/// orbit within the tolerances of `SuccessCriteria` and can inject, and none
/// runs away. Note, section 11.
#[test]
#[ignore = "flies twenty missions: under 20 s in release"]
fn dispersed_flights_reach_the_orbit()
{
  let (shaped, nominal) = ship();
  let vehicle = &shaped.vehicle;
  let results: Vec<MarsAscentResult<f64>> = std::thread::scope(|scope| {
    let flights: Vec<_> = (0..20).map(|trajectory| scope.spawn(move || {
      let configuration = dispersed_configuration(
        vehicle, nominal, &MarsAscentUncertainty::estimates(),
        &RandomStream { seed: 90125, trajectory, channel: DISPERSION_CHANNEL });
      let mission = plan_mars_ascent(vehicle, &configuration).unwrap();
      let mut flight = mars_ascent_on_the_pad(vehicle, &mission);
      fly_mars_ascent(
        vehicle, &mission, &mut flight, &mut NoRecorder, usize::MAX);
      mars_ascent_result(vehicle, &mission, &flight)
    })).collect();
    flights.into_iter().map(|flight| flight.join().unwrap()).collect()
  });
  for (index, result) in results.iter().enumerate()
  {
    println!("{index} {:?} r {:.0} m v {:.2} m/s path {:.4} deg margin {:.0}",
      result.status, result.radius_error, result.speed_error,
      result.flight_path_error.to_degrees(), result.velocity_margin);
  }
  assert!(!results.iter().any(|result|
    matches!(result.status, MarsAscentStatus::Simulation(_))));
  assert!(results.iter().filter(|result| result.can_inject).count() >= 18);
}
