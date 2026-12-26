//! Tests of the ship's entry and landing. Section 11 of
//! `documents/derivations/ShipEntryFlight.md` lists them.
//!
//! The tests that fly the mission are ignored in the ordinary suite because a
//! flight takes about 13 s in release and minutes without optimization:
//!
//! ```bash
//! cargo test --release -p cosmos_flight ship_entry -- --include-ignored
//! ```

use super::ship_entry::*;
use super::ship_entry::ShipEntryPhase as Phase;
use crate::simulation::{
  mass_properties, FlightDispersions, FlightRecorder, FlightSample,
  FlightSummary, NoRecorder, PhaseStatus};
use crate::starship::aerodynamic_shape::{rigid_load, ship_aerodynamics};
use crate::starship::vehicle::Starship;
use cosmos_aerodynamics::environment::AerodynamicEnvironment;
use cosmos_dynamics::flexible_body::FlexibleState;
use cosmos_atmosphere::planet::{
  east_north_up, gravitational_potential, surface_frame_velocity,
  GeodeticPosition};
use cosmos_numerical::linear_algebra::fixed_size::{
  add_scaled, cross, dot, matrix_vector_product, norm, rotation_matrix, scale,
  subtract, Vector3};

type Mission = ShipEntryMission<f64, SHIP_COORDINATES>;
type Flight = ShipEntryFlight<f64, SHIP_COORDINATES>;

fn close(value: f64, expected: f64, relative: f64) -> bool
{
  (value - expected).abs() <= relative * expected.abs()
}

fn mission() -> Mission
{
  ShipEntryMission::starship(&ShipEntryConfiguration::starbase()).unwrap()
}

/// The ship as it enters, for the trim: its shape, centre of mass and the
/// inertia about it on the three axes.
struct EnteringShip
{
  parts: crate::simulation::AerodynamicParts<f64>,
  center: Vector3<f64>,
  inertia: Vector3<f64>,
}

fn entering_ship(mission: &Mission) -> EnteringShip
{
  let data = Starship::<f64>::version_3().unwrap();
  let mass = mass_properties(
    &mission.vehicle, 1.0, &mission.start.state.propellant).integrals;
  let center = scale(&mass.first_moment, 1.0 / mass.mass);
  let square = dot(&center, &center);
  EnteringShip {
    parts: ship_aerodynamics(&data.ship, &data.unpublished).unwrap(),
    center,
    inertia: core::array::from_fn(|i| {
      mass.inertia[i][i] - mass.mass * (square - center[i] * center[i])
    }),
  }
}

/// Tauber's formula with his own constant, 1.29e-4 in SI units, written out.
/// The module replaces 1.83e-4 by the constant of its caller.
#[test]
fn heat_flux_is_that_of_the_swept_cylinder()
{
  let (density, radius, speed) = (2.0e-4_f64, 4.5_f64, 7000.0_f64);
  for angle in [30.0_f64, 60.0, 90.0, 120.0]
  {
    let sweep = (90.0 - angle).to_radians();
    let expected = 1.29e-4 * (density / radius).sqrt() * speed.powi(3)
      * (1.0 - 0.18 * sweep.sin().powi(2)) * sweep.cos();
    let found = swept_cylinder_heat_flux(
      1.83e-4, radius, density, speed, angle.to_radians());
    assert!(close(found, expected, 1.0e-12), "{angle}: {found} {expected}");
  }
  // Along the axis there is no stagnation line.
  assert!(swept_cylinder_heat_flux(1.83e-4, radius, density, speed, 0.0)
    .abs() < 1.0e-6);
}

/// The entry law knows a sphere only: its flux on the equivalent radius is
/// that of the cylinder.
#[test]
fn a_sphere_of_the_equivalent_radius_is_heated_like_the_cylinder()
{
  for angle in [0.5_f64, 1.0, 1.5, 2.0]
  {
    let nose = equivalent_nose_radius(4.5, angle);
    let sphere = 1.7e-4 * (3.0e-5_f64 / nose).sqrt() * 6000.0_f64.powi(3);
    assert!(close(
      swept_cylinder_heat_flux(1.7e-4, 4.5, 3.0e-5, 6000.0, angle), sphere,
      1.0e-12));
    assert!(nose > 4.5);
  }
}

/// A black body at 1000 K radiates 56.704 kW/m^2.
#[test]
fn a_radiating_wall_gives_back_what_it_receives()
{
  assert!(close(radiated_heat_flux(1000.0_f64, 1.0), 56_703.744_19, 1.0e-10));
  for temperature in [300.0_f64, 1311.0, 1533.0]
  {
    let flux = radiated_heat_flux(temperature, 0.85);
    assert!(close(
      radiative_equilibrium_temperature(flux, 0.85), temperature, 1.0e-13));
  }
}

/// NASA/SP-8007-2020/REV 2, equations (8), (14), (15), by hand for r/t = 1024:
/// phi = 32/16 = 2, gamma = 1 - 0.731 (1 - e^-2) = 0.367930, and
/// M = pi r^2 t 0.605 gamma E t/r.
#[test]
fn the_skin_buckles_at_the_moment_of_the_design_criteria()
{
  let (radius, thickness, modulus) = (1.024_f64, 1.0e-3_f64, 2.0e11_f64);
  let gamma = 0.367_930_092_0;
  let stress = 0.605 * gamma * modulus / 1024.0;
  let expected = core::f64::consts::PI * radius * radius * thickness * stress;
  let found = skin_buckling_moment(radius, thickness, modulus);
  assert!(close(found, expected, 1.0e-9), "{found} {expected}");
  // The hull of the ship.
  assert!(close(mission().skin_buckling_moment, 9.63e6, 1.0e-3));
}

/// The speed and the angle at the interface against a fall that is integrated
/// from the apogee: velocity Verlet on the two-body problem.
#[test]
fn the_interface_lies_on_the_orbit()
{
  let configuration = ShipEntryConfiguration::starbase();
  let planet = &configuration.environment.planet;
  let mu = planet.gravitational_parameter;
  let apogee = planet.equatorial_radius + 270.0e3;
  let perigee = planet.equatorial_radius + 50.0e3;
  let interface = planet.equatorial_radius + configuration.interface.altitude;
  // At the apogee r v = h, and h^2 = mu p, with p = 2 ra rp / (ra + rp).
  let momentum = (mu * 2.0 * apogee * perigee / (apogee + perigee)).sqrt();
  let mut position = [apogee, 0.0];
  let mut velocity = [0.0, momentum / apogee];
  let step = 0.05;
  let pull = |r: &[f64; 2]| {
    let radius = r[0].hypot(r[1]);
    r.map(|x| -mu * x / radius.powi(3))
  };
  let mut last = apogee;
  loop
  {
    let before = pull(&position);
    for i in 0..2
    {
      position[i] += step * velocity[i] + 0.5 * step * step * before[i];
    }
    let after = pull(&position);
    for i in 0..2
    {
      velocity[i] += 0.5 * step * (before[i] + after[i]);
    }
    let radius = position[0].hypot(position[1]);
    if radius <= interface
    {
      break;
    }
    assert!(radius < last);
    last = radius;
  }
  let radius = position[0].hypot(position[1]);
  let speed = velocity[0].hypot(velocity[1]);
  let climb = (position[0] * velocity[0] + position[1] * velocity[1]) / radius;
  // One step passes 7 m of height, 1e-9 of the speed's scale and 2e-6 rad.
  assert!((speed - configuration.interface.speed).abs() < 0.02);
  assert!(((climb / speed).asin()
    - configuration.interface.flight_path_angle).abs() < 5.0e-6);
}

/// The first state has the altitude, the inertial speed and angle, the range,
/// the side and the attitude that were asked for.
#[test]
fn a_flight_begins_where_the_interface_says()
{
  let mission = mission();
  let configuration = ShipEntryConfiguration::starbase();
  let planet = &mission.environment.planet;
  let interface = EntryInterface {
    cross_range: 50.0e3, ..configuration.interface };
  let flight = mission.flight_from(
    &configuration.site, configuration.approach_azimuth, &interface).unwrap();
  let navigation = true_navigation(
    &mission.vehicle, &mission.environment, &still_air(),
    &flight.state);
  assert!((navigation.altitude - interface.altitude).abs() < 1.0e-3);
  assert!((norm(&navigation.velocity) - interface.speed).abs() < 1.0e-6);

  // The vertical there is the normal of the ellipsoid.
  let radius = norm(&navigation.position);
  let direction = scale(&navigation.position, 1.0 / radius);
  let geocentric = (dot(&navigation.velocity, &direction)
    / interface.speed).asin();
  // The two verticals differ by at most the flattening, 1/298.
  assert!((geocentric - interface.flight_path_angle).abs() < 3.4e-3);

  // The start is aside a to the left of the circle through the site, b before
  // it. The pole of the track is then cos a R + sin a A, with R to the right
  // and A the vertical above the start's foot, so the site lies to its right
  // by sin a cos b.
  let up = east_north_up(&GeodeticPosition {
    altitude: 0.0, ..configuration.site })[2];
  let ground = subtract(
    &navigation.velocity,
    &surface_frame_velocity(planet, &navigation.position));
  let pole = cross(&ground, &direction);
  let aside = (dot(&up, &pole) / norm(&pole)).asin();
  let expected = (interface.cross_range / planet.equatorial_radius).sin()
    * (interface.range / planet.equatorial_radius).cos();
  assert!(aside > 0.0);
  assert!((aside - expected).abs() < 3.0e-4, "{aside} {expected}");
  let along = dot(&direction, &up).acos() * planet.equatorial_radius;
  assert!((along - interface.range).abs() < 25.0e3, "{along}");

  // Belly to the wind at the angle of attack of the design, wings banked.
  let nose = matrix_vector_product(
    &rotation_matrix(&flight.state.motion.quaternion), &[1.0, 0.0, 0.0]);
  let air = &navigation.air_relative_velocity;
  assert!((dot(&nose, air) / norm(air)
    - mission.design.angle_of_attack.cos()).abs() < 1.0e-9);
  assert_eq!(flight.phase, Phase::Coast);
}

/// At the trim the torque about the centre of mass vanishes, lift and drag are
/// the force across and along the wind, and more deflection of the forward
/// flaps lowers the nose. The settings are those of the note on the vehicle:
/// 20/60 degrees at 60 degrees of angle of attack.
#[test]
fn the_flaps_trim_the_ship()
{
  let mission = mission();
  let ship = entering_ship(&mission);
  let atmosphere = &mission.environment.atmosphere;
  let alpha = 60.0_f64.to_radians();
  let sum = 80.0_f64.to_radians();
  for (mach, altitude) in [(0.3, 2.0e3), (0.9, 17.0e3), (2.5, 28.0e3),
    (8.0, 45.0e3), (20.0, 65.0e3)]
  {
    let air = atmosphere.state_at_altitude(altitude);
    let speed = mach * air.speed_of_sound;
    let trim = trimmed_ship(
      &ship.parts, &ship.center, &air, speed, alpha, sum).unwrap();
    assert!((trim.forward_deflection + trim.aft_deflection - sum).abs()
      < 1.0e-12);
    if mach > 5.0
    {
      let forward = trim.forward_deflection.to_degrees();
      assert!((forward - 20.0).abs() < 1.0, "Mach {mach}: {forward}");
    }
    let mut environment =
      AerodynamicEnvironment::with_insulated_wall(air, speed);
    environment.wall_temperature = environment.wall_temperature
      .min(ship.parts.maximum_wall_temperature);
    let load_at = |forward: f64| {
      let aft = sum - forward;
      rigid_load(
        &ship.parts, &[speed * alpha.cos(), 0.0, speed * alpha.sin()],
        &[forward, forward, aft, aft], &environment)
    };
    // M_c = M_O - c x F, written out for the pitch axis.
    let pitch = |forward: f64| {
      let load = load_at(forward);
      load.moment[1]
        - (ship.center[2] * load.force[0] - ship.center[0] * load.force[2])
    };
    let pressure = 0.5 * air.density * speed * speed;
    let scale_of_moment = pressure * 450.0 * 50.0;
    assert!(pitch(trim.forward_deflection).abs() < 1.0e-8 * scale_of_moment);
    assert!(pitch(trim.forward_deflection + 0.1) < 0.0);
    let load = load_at(trim.forward_deflection);
    let along = [alpha.cos(), 0.0, alpha.sin()];
    let drag = -dot(&load.force, &along);
    // Lift points away from the windward side: -z at 90 degrees is up.
    let lift = dot(&load.force, &[alpha.sin(), 0.0, -alpha.cos()]);
    assert!(close(trim.drag_area * pressure, drag, 1.0e-10));
    assert!(close(trim.lift_area * pressure, lift, 1.0e-10));
    assert!(lift > 0.0 && drag > 0.0);
  }
}

/// With 100 degrees the subsonic ship has no trim, and with the flaps at trim
/// every axis can be turned both ways.
#[test]
fn the_flaps_have_authority_on_every_axis_and_an_end()
{
  let mission = mission();
  let ship = entering_ship(&mission);
  let air = mission.environment.atmosphere.state_at_altitude(2.0e3);
  let speed = 0.3 * air.speed_of_sound;
  let sum = 80.0_f64.to_radians();
  let at = |degrees: f64| trimmed_ship(
    &ship.parts, &ship.center, &air, speed, degrees.to_radians(), sum);
  assert!(at(100.0).is_none());
  let mut last_up = f64::INFINITY;
  let mut last_down = 0.0;
  for degrees in [60.0, 70.0, 80.0, 90.0]
  {
    let authority = flap_authority(
      &ship.parts, &ship.center, &ship.inertia, &air, speed,
      &at(degrees).unwrap(), sum);
    // The nose-up authority shrinks toward the end of the trim.
    assert!(authority.pitch_up > 0.0 && authority.pitch_up < last_up);
    assert!(authority.pitch_down > last_down);
    assert!(authority.roll > 0.0 && authority.yaw > 0.0);
    // The weakest axis: note, table 4.
    assert!(authority.yaw < authority.roll);
    last_up = authority.pitch_up;
    last_down = authority.pitch_down;
  }
}

/// The tilts of the glide are ordered, keep the angle of attack inside its
/// range, and give the lift-to-drag ratio of the trimmed ship.
#[test]
fn the_glide_tables_describe_the_trimmed_ship()
{
  let mission = mission();
  let ship = entering_ship(&mission);
  let right_angle = core::f64::consts::FRAC_PI_2;
  for (mach, altitude) in [(0.3, 2.0e3), (0.5, 10.0e3), (0.9, 17.0e3),
    (1.5, 23.0e3)]
  {
    let body = mission.glide.body_at(mach);
    assert!(body.least_tilt <= body.reference_tilt
      && body.reference_tilt <= body.greatest_tilt);
    let greatest = mission.glide.greatest_angle.value(mach);
    assert!(close(right_angle + body.force_lean - body.least_tilt, greatest,
      1.0e-12));
    let air = mission.environment.atmosphere.state_at_altitude(altitude);
    let middle = 0.5 * (greatest + mission.glide.least_angle);
    let trim = trimmed_ship(
      &ship.parts, &ship.center, &air, mach * air.speed_of_sound, middle,
      mission.design.deflection_sum).unwrap();
    // Equation (6.1): the tilt of the force is arctan(L/D). One lean for the
    // whole range is a mean; 3 degrees is what it costs.
    let tilt = (trim.lift_area / trim.drag_area).atan();
    let from_table = right_angle + body.force_lean - middle;
    assert!((tilt - from_table).abs() < 3.0_f64.to_radians(),
      "Mach {mach}: {tilt} {from_table}");
  }
}

/// The laws predict with the air that is there.
#[test]
fn the_measured_atmosphere_has_the_density_of_the_flight()
{
  let mission = mission();
  let dispersions =
    FlightDispersions { density: 1.07, ..still_air() };
  let mut state = mission.start.state;
  // The same motion, but at 60 km, where the flaps fly the ship.
  let up = scale(
    &state.motion.position, 1.0 / norm(&state.motion.position));
  state.motion.position = add_scaled(&state.motion.position, -60.0e3, &up);
  let navigation = true_navigation(
    &mission.vehicle, &mission.environment, &dispersions, &state);
  let altitude = navigation.altitude;
  let nominal = &mission.environment.atmosphere;
  let measured = mission.measured_atmosphere(&navigation);
  assert!(close(
    measured.state_at_altitude(altitude).density,
    1.07 * nominal.state_at_altitude(altitude).density, 1.0e-9));
  // Above the flaps' air nothing is measured.
  let thin = true_navigation(
    &mission.vehicle, &mission.environment, &dispersions,
    &mission.start.state);
  assert_eq!(mission.measured_atmosphere(&thin), *nominal);
}

/// Numbers outside their domain are refused, and so is a step on which the
/// stiffest mode of the drained ship would grow.
#[test]
fn an_impossible_configuration_is_refused()
{
  let build = |change: &dyn Fn(&mut ShipEntryConfiguration<f64>)| {
    let mut configuration = ShipEntryConfiguration::starbase();
    change(&mut configuration);
    ShipEntryMission::starship(&configuration).err()
  };
  assert_eq!(build(&|_| {}), None);
  assert!(matches!(build(&|c| c.design.aerodynamic_steps = 1),
    Some(ShipEntryError::StepTooLong { angular_frequency })
      if angular_frequency > 140.0));
  assert_eq!(build(&|c| c.design.second_engine_count = 0),
    Some(ShipEntryError::OutOfRange("second_engine_count")));
  assert_eq!(build(&|c| c.design.second_engine_count = 4),
    Some(ShipEntryError::OutOfRange("second_engine_count")));
  assert_eq!(build(&|c| c.design.burn_shortfall = f64::NAN),
    Some(ShipEntryError::OutOfRange("burn_shortfall")));
  assert_eq!(build(&|c| c.interface.range = f64::NAN),
    Some(ShipEntryError::OutOfRange("interface")));
  assert_eq!(build(&|c| c.interface.speed = -1.0),
    Some(ShipEntryError::OutOfRange("interface")));
  // The nose cannot be held 20 degrees past broadside.
  assert!(matches!(
    build(&|c| c.design.angle_of_attack = 110.0_f64.to_radians()),
    Some(ShipEntryError::NoTrim { .. })));
}

/// A flight of a campaign depends on seed and index alone; without a spread
/// it is the nominal flight.
#[test]
fn a_dispersed_flight_is_drawn_from_seed_and_index()
{
  let configuration = ShipEntryConfiguration::starbase();
  let mission = mission();
  let draw = |mission: &Mission, index: u32| mission.dispersed_flight(
    &configuration.site, configuration.approach_azimuth, index).unwrap();
  let first = draw(&mission, 3);
  assert_eq!(first, draw(&mission, 3));
  let other = draw(&mission, 4);
  assert!(first.0.density != other.0.density);
  assert!(first.1.state != other.1.state);
  // The wind of a campaign blows: the air of the environment moves.
  let environment = &mission.environment;
  let wind = first.0.wind * environment.wind.unwrap().wind_at(12.0e3).speed;
  assert!(wind > 5.0, "{wind}");
  assert!(first.0.turbulence.is_some());
  assert!(environment.turbulence_parameters(1.0e3).unwrap()
    .standard_deviations[0] > 0.0);
  let calm = ShipEntryMission {
    spread: DispersionSpread::none(), ..mission.clone()
  };
  let (dispersions, flight) = draw(&calm, 3);
  assert_eq!(flight, calm.start);
  assert_eq!(dispersions, still_air());

  // The sample spread of many draws: 2000 flights know it to 1.6 percent.
  let densities: Vec<f64> =
    (0..2000).map(|i| draw(&mission, i).0.density).collect();
  let mean = densities.iter().sum::<f64>() / 2000.0;
  let variance = densities.iter().map(|x| (x - mean).powi(2)).sum::<f64>()
    / 1999.0;
  assert!((mean - 1.0).abs() < 4.0 * 0.05 / 2000.0_f64.sqrt());
  assert!(close(variance.sqrt(), 0.05, 0.065), "{}", variance.sqrt());
}

/// A flight that is cut into pieces has the bits of one that is not.
#[test]
fn a_flight_can_pause()
{
  let mission = mission();
  let calm = still_air();
  let fly = |pieces: &[usize]| {
    let mut flight = mission.start;
    for &periods in pieces
    {
      assert_eq!(
        fly_ship_entry(
          &mission, &calm, &mut flight, &mut NoRecorder, periods),
        ShipEntryStatus::Paused);
    }
    flight
  };
  let whole = fly(&[40]);
  assert_eq!(whole, fly(&[1, 13, 0, 26]));
  assert!(whole.state.time > 0.0);
}

/// A state that is not finite is a failed flight, not a landing.
#[test]
fn a_flight_that_ran_away_has_failed()
{
  let mission = mission();
  let calm = still_air();
  let mut flight = mission.start;
  flight.state.motion.velocity[0] = f64::NAN;
  let status =
    fly_ship_entry(&mission, &calm, &mut flight, &mut NoRecorder, 10);
  assert!(matches!(status, ShipEntryStatus::Failed {
    phase: Phase::Coast,
    status: PhaseStatus::NavigationNotFinite | PhaseStatus::StateNotFinite }));
  let outcome = mission.outcome(status, &calm, &flight);
  assert_eq!(outcome.landing_shortfalls(&LandingCriteria::estimates()),
    ["not landed"]);
}

/// Each criterion and each limit is watched, and a NaN counts as a failure.
#[test]
fn an_outcome_names_what_is_wrong()
{
  let mission = mission();
  let criteria = LandingCriteria::estimates();
  let limits = FlightLimits::of(&mission);
  let mut outcome = mission.outcome(
    ShipEntryStatus::Landed, &still_air(), &mission.start);
  outcome.touchdown = Touchdown {
    time: 0.0, height: 0.0, miss: 1.0, descent_speed: 1.0,
    sideways_speed: 0.1, tilt: 0.01, angular_rate: 0.0,
    usable_propellant: 1.0, mass: 1.0 };
  outcome.summary = FlightSummary::new();
  assert!(outcome.landing_shortfalls(&criteria).is_empty());
  assert!(outcome.exceeded_limits(&limits).is_empty());
  outcome.touchdown.miss = f64::NAN;
  outcome.touchdown.tilt = 1.1 * criteria.tilt;
  outcome.touchdown.usable_propellant = -1.0;
  assert_eq!(outcome.landing_shortfalls(&criteria),
    ["miss", "tilt", "propellant"]);
  outcome.summary.lateral_specific_force.value = 2.01 * STANDARD_GRAVITY;
  outcome.record.free_slosh.value = 0.26 * mission.hull_radius;
  assert_eq!(outcome.exceeded_limits(&limits), ["lateral load", "slosh"]);
}

/// One instant of a flight, for its budgets.
#[derive(Clone, Copy)]
struct Instant
{
  time: f64,
  /// J/kg, of the motion of the centre of mass, and its angular momentum
  /// about the axis of the planet, m^2/s.
  energy: f64,
  momentum: f64,
  /// What engines and air do to both, W/kg and m^2/s^2.
  power: f64,
  turning: f64,
  /// kg/s and kg.
  mass_flow: f64,
  mass: f64,
  /// W/m^2, by Tauber's formula written out.
  heat_flux: f64,
  burns: bool,
}

/// Work and torque of the force that an accelerometer feels, and the flow of
/// the engines, by the trapezoidal rule over the control periods.
struct Budget<'a>
{
  mission: &'a Mission,
  first: Option<Instant>,
  last: Option<Instant>,
  /// The last instant before the engines light.
  ignition: Option<Instant>,
  work: f64,
  torque: f64,
  propellant: f64,
  heat_load: f64,
  peak_heat_flux: f64,
}

impl FlightRecorder<f64, SHIP_COORDINATES> for Budget<'_>
{
  fn record(&mut self, sample: &FlightSample<f64, SHIP_COORDINATES>)
  {
    let force = matrix_vector_product(
      &rotation_matrix(&sample.state.motion.quaternion),
      &sample.specific_force);
    let (r, v) = (&sample.position, &sample.velocity);
    let navigation = &sample.navigation;
    let speed = norm(&navigation.air_relative_velocity);
    let density = 2.0 * navigation.dynamic_pressure / (speed * speed);
    let alpha = sample.aerodynamic_angles.angle_of_attack;
    let now = Instant {
      time: sample.state.time,
      energy: 0.5 * dot(v, v)
        - gravitational_potential(&self.mission.environment.planet, r),
      momentum: cross(r, v)[2],
      power: dot(&force, v),
      turning: cross(r, &force)[2],
      mass_flow: sample.mass_flow,
      mass: sample.mass,
      heat_flux: 1.29 / 1.83 * self.mission.heat_flux_coefficient
        * (density / 4.5).sqrt() * speed.powi(3)
        * (1.0 - 0.18 * alpha.cos().powi(2)) * alpha.sin().abs(),
      burns: sample.command.throttle.iter().any(|&x| x > 0.0),
    };
    if let Some(last) = &self.last
    {
      let half = 0.5 * (now.time - last.time);
      if !now.burns && self.ignition.is_some()
      {
        self.work += half * (now.power + last.power);
        self.torque += half * (now.turning + last.turning);
      }
      self.heat_load += half * (now.heat_flux + last.heat_flux);
      self.propellant += half * (now.mass_flow + last.mass_flow);
    }
    self.peak_heat_flux = self.peak_heat_flux.max(now.heat_flux);
    if !now.burns
    {
      self.ignition = Some(now);
    }
    self.first = self.first.or(Some(now));
    self.last = Some(now);
  }
}

/// The nominal flight, flown once for everything that is checked on it.
///
/// The slosh of the residual liquid leaves the range of its model while the
/// ship turns: a known fault, asserted so that a cure is noticed.
#[test]
#[ignore = "a whole flight: 13 s in release"]
fn the_nominal_flight_lands_and_its_budgets_close()
{
  let mission = mission();
  let mut flight: Flight = mission.start;
  let mut budget = Budget {
    mission: &mission, first: None, last: None, ignition: None, work: 0.0,
    torque: 0.0, propellant: 0.0, heat_load: 0.0, peak_heat_flux: 0.0 };
  let outcome = fly_to_the_end(
    &mission, &still_air(), &mut flight, &mut budget);

  assert_eq!(outcome.status, ShipEntryStatus::Landed);
  let short = outcome.landing_shortfalls(&LandingCriteria::estimates());
  assert!(short.is_empty(), "{short:?} {:?}", outcome.touchdown);
  assert_eq!(outcome.exceeded_limits(&FlightLimits::of(&mission)), ["slosh"]);
  // Observed: 14.6 t left of 31 t.
  assert!(outcome.touchdown.usable_propellant > 10.0e3);

  // The phases follow each other and begin where their conditions say.
  let start = outcome.record.phase_start.map(|point| point.unwrap());
  assert!(start.windows(2).all(|pair| pair[0].time < pair[1].time));
  // One control period may pass a threshold: 1 percent of q, 0.3 m/s.
  assert!(close(start[1].dynamic_pressure, 200.0, 0.01));
  assert!(close(start[2].airspeed, mission.design.end_speed, 1.0e-3));
  assert!(outcome.touchdown.height <= 0.0 && outcome.touchdown.height > -0.1);

  // Energy and angular momentum of the unpowered flight against the work and
  // the torque of the air. The potential is that of the library's planet; J2
  // has no torque about the axis. Observed: 1.5e-8 and 1.1e-8 of the change.
  let (first, last) = (budget.first.unwrap(), budget.last.unwrap());
  let ignition = budget.ignition.unwrap();
  let lost = ignition.energy - first.energy;
  assert!(lost < -2.5e7, "{lost}");
  assert!(close(budget.work, lost, 1.0e-6));
  let turned = ignition.momentum - first.momentum;
  assert!(close(budget.torque, turned, 1.0e-6));

  // Heating: the record of the scenario against the formula by hand.
  assert!(close(outcome.record.heat_load, budget.heat_load, 1.0e-9));
  assert!(close(
    outcome.record.heat_flux.value, budget.peak_heat_flux, 1.0e-9));

  // Mass: what is gone is what the simulation counts and what flowed. The
  // trapezoid misses the jump at ignition and at the switch, half a period
  // of a flow of 1 t/s each.
  let used = first.mass - outcome.touchdown.mass;
  assert!(close(outcome.summary.propellant_used, used, 1.0e-9));
  assert!((budget.propellant - used).abs() < 40.0);
  assert!(last.time < outcome.touchdown.time + 1.0e-9);
  assert_eq!(first.mass, ignition.mass);
}

/// The step against one half and one quarter of it, over the first 3 s of the
/// burn, which are the fastest of the flight. There is no order of
/// convergence to see: the gimbals run at their rate limit and the slosh model
/// is switched on and off, both at instants that the step rounds. What is left
/// is far below what guidance can notice.
#[test]
#[ignore = "flies to the burn: 13 s in release"]
fn a_halved_step_changes_little()
{
  let mission = mission();
  let calm = still_air();
  let mut flight = mission.start;
  while flight.phase != Phase::Landing
  {
    assert_eq!(
      fly_ship_entry(&mission, &calm, &mut flight, &mut NoRecorder, 10),
      ShipEntryStatus::Paused);
  }
  let ends = [1, 2, 4].map(|factor| {
    fly_with_finer_steps(&mission, &flight, factor, 150) });
  for (a, b) in [(0, 1), (1, 2)]
  {
    // Observed: 0.2 and 0.5 mm, 9e-6 and 8e-6 rad/s.
    let apart = subtract(&ends[a].position, &ends[b].position);
    assert!(norm(&apart) < 5.0e-3, "{apart:?}");
    let turning =
      subtract(&ends[a].angular_velocity, &ends[b].angular_velocity);
    assert!(norm(&turning) < 1.0e-4, "{turning:?}");
  }
}

/// The motion after some control periods, with `factor` times the steps of the
/// mission in each.
fn fly_with_finer_steps(
  mission: &Mission,
  flight: &Flight,
  factor: usize,
  periods: usize) -> FlexibleState<f64, SHIP_COORDINATES>
{
  let mut finer = mission.clone();
  for settings in &mut finer.settings
  {
    settings.steps_per_period *= factor;
  }
  let mut flight = *flight;
  assert_eq!(
    fly_ship_entry(&finer, &still_air(), &mut flight,
      &mut NoRecorder, periods),
    ShipEntryStatus::Paused);
  flight.state.motion
}

/// On the smooth part of the flight halving the step divides the error by 16,
/// the order of the method: 0.2 s of the coast with 8, 16 and 32 steps in a
/// period. With fewer the stiffest mode is not resolved, only stable.
#[test]
fn the_coast_converges_with_the_order_of_the_method()
{
  let mission = mission();
  let ends = [4, 8, 16].map(|factor| {
    fly_with_finer_steps(&mission, &mission.start, factor, 10)
      .angular_velocity });
  let coarse = norm(&subtract(&ends[0], &ends[1]));
  let fine = norm(&subtract(&ends[1], &ends[2]));
  println!("ratio {} {coarse:e} {fine:e}", coarse / fine);
  assert!(coarse / fine > 12.0 && coarse / fine < 20.0);
}
