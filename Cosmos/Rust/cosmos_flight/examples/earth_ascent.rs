//! Flies the worked example of `scenarios::earth_ascent` from the pad to the
//! orbit, prints its events and peaks, and hands the end of the burn to
//! `cosmos_astrodynamics` for one revolution.
//!
//! ```text
//! cargo run --release -p cosmos_flight --example earth_ascent -- [options]
//!   --history FILE          write the time history as tab-separated values
//!   --wind PERCENT FROM     Kennedy wind envelope 50, 75, 90, 95 or 99 and the
//!                           direction it blows from, degrees from north
//!   --flight N              flight N of the dispersed set (seed 2026) in the
//!                           median west wind with moderate turbulence
//!   --booster-out I T       booster engine I (0 to 32) fails at T s
//!   --ship-out I T          ship engine I (0 to 5) fails at T s
//! ```

use std::fmt::Write as _;
use std::time::Instant;

use cosmos_atmosphere::earth::us_standard_atmosphere_1976;
use cosmos_atmosphere::planet::{gravitational_acceleration, Planet};
use cosmos_atmosphere::wind::{TurbulenceSeverity, WindPercentile};
use cosmos_astrodynamics::propagation::{rk89_propagate, Rk89Settings};
use cosmos_flight::scenarios::earth_ascent::{
  fly_to_the_end, pitch_table_of_gravity_turn, starbase_configuration,
  starship_dispersion_spread, windy_environment, AscentFlight, AscentHistory,
  AscentVehicles, EarthAscent, EarthAscentConfiguration, Leg, LegMonitor,
  StructuralSnapshot, NOSE_TIP_RADIUS, SKIN_EMISSIVITY,
};
use cosmos_flight::scenarios::mission::{
  orbital_elements, sampled_dispersions, OrbitalElements,
};
use cosmos_flight::simulation::{EngineFailure, FlightEnvironment, FlightSummary};
use cosmos_flight::starship::vehicle::Starship;

/// The seed of the dispersed set.
const SEED: u64 = 2026;

/// The value after an option, as a number.
fn number(arguments: &mut impl Iterator<Item = String>, option: &str) -> f64
{
  arguments.next().and_then(|text| text.parse().ok())
    .unwrap_or_else(|| panic!("{option} needs a number"))
}

fn percentile(percent: f64) -> WindPercentile
{
  match percent as u32
  {
    50 => WindPercentile::Fifty,
    75 => WindPercentile::SeventyFive,
    90 => WindPercentile::Ninety,
    95 => WindPercentile::NinetyFive,
    99 => WindPercentile::NinetyNine,
    _ => panic!("the wind envelopes are those of 50, 75, 90, 95 and 99 %"),
  }
}

/// The configuration and the file for the history from the command line.
fn configuration_from_arguments()
  -> (EarthAscentConfiguration<f64>, Option<String>)
{
  let (planet, atmosphere) = (Planet::earth(), us_standard_atmosphere_1976());
  let mut configuration =
    starbase_configuration(FlightEnvironment::calm(planet, atmosphere));
  let mut history = None;
  let mut arguments = std::env::args().skip(1);
  while let Some(option) = arguments.next()
  {
    let next = &mut arguments;
    match option.as_str()
    {
      "--history" => history = next.next(),
      "--wind" =>
      {
        let percent = percentile(number(next, "--wind"));
        let from = number(next, "--wind").to_radians();
        configuration.environment =
          windy_environment(planet, atmosphere, percent, from, None)
            .expect("wind");
      }
      "--flight" =>
      {
        configuration.environment = windy_environment(
          planet, atmosphere, WindPercentile::Fifty, 270.0_f64.to_radians(),
          Some(TurbulenceSeverity::Moderate)).expect("wind");
        let failures = configuration.dispersions.engine_failures;
        configuration.dispersions = sampled_dispersions(
          &starship_dispersion_spread(), SEED,
          number(next, "--flight") as u32, true);
        configuration.dispersions.engine_failures = failures;
      }
      "--booster-out" | "--ship-out" =>
      {
        let engine = number(next, &option) as usize;
        let failure =
          Some(EngineFailure { engine, time: number(next, &option) });
        if option == "--ship-out"
        {
          configuration.ship_engine_failures[0] = failure;
        }
        else
        {
          configuration.dispersions.engine_failures[0] = failure;
        }
      }
      _ => panic!("unknown option {option}; the head of the file lists them"),
    }
  }
  (configuration, history)
}

fn print_peaks<const N: usize>(
  name: &str,
  summary: &FlightSummary<f64>,
  monitor: &LegMonitor<f64, N>)
{
  println!("\nPeaks of the {name}                            at");
  let line = |what: &str, value: f64, unit: &str, time: f64|
    println!("  {what:<30} {value:>10.3} {unit:<8} {time:>8.2} s");
  let degrees = f64::to_degrees;
  line("dynamic pressure", summary.dynamic_pressure.value / 1.0e3, "kPa",
    summary.dynamic_pressure.time);
  line("axial load", summary.axial_specific_force.value, "m/s^2",
    summary.axial_specific_force.time);
  line("lateral load", summary.lateral_specific_force.value, "m/s^2",
    summary.lateral_specific_force.time);
  line("heat flux, nose tip", summary.heat_flux.value / 1.0e3, "kW/m^2",
    summary.heat_flux.time);
  line("bending moment", summary.bending_moment.value / 1.0e6, "MN m",
    summary.bending_moment.time);
  line("nose tip off the axis", monitor.tip_deflection.value * 1.0e3, "mm",
    monitor.tip_deflection.time);
  line("slosh displacement", monitor.slosh_displacement.value, "m",
    monitor.slosh_displacement.time);
  line("gimbal angle", degrees(monitor.gimbal_angle.value), "deg",
    monitor.gimbal_angle.time);
  line("gimbal rate", degrees(monitor.gimbal_rate.value), "deg/s",
    monitor.gimbal_rate.time);
  line("dynamic pressure times angle", monitor.load_angle.value, "Pa rad",
    monitor.load_angle.time);
  line("attitude error", degrees(monitor.attitude_error.value), "deg",
    monitor.attitude_error.time);
  println!("  {:<30} {:>10.3} s", "slosh held at the wall for",
    summary.slosh_held_time);
}

fn print_structure(name: &str, at: &StructuralSnapshot<f64>)
{
  println!(
    "{name:<26} {:7.2} s: q {:6.2} kPa, Mach {:4.2}, bending {:6.2} MN m at \
     {:4.1} m, tip {:5.1} mm, slosh {:5.3} m, gimbal {:4.2} deg",
    at.time, at.dynamic_pressure / 1.0e3, at.mach, at.bending_moment / 1.0e6,
    at.bending_moment_station, at.tip_deflection * 1.0e3,
    at.slosh_displacement, at.gimbal_angle.to_degrees());
}

/// One revolution in the field with J2, by the integrator of the satellite
/// library.
fn one_revolution(
  planet: &Planet<f64>,
  start: &OrbitalElements<f64>,
  position: &[f64; 3],
  velocity: &[f64; 3]) -> Option<OrbitalElements<f64>>
{
  let state = [position[0], position[1], position[2],
    velocity[0], velocity[1], velocity[2]];
  // m and m/s: a tolerance of 1e-6 is a micrometre in a step.
  let settings = Rk89Settings
  {
    tolerance: 1.0e-6, initial_step: 10.0, absolute_floor: 1.0e-3,
    absolute_cap: 300.0, max_steps: 100_000,
  };
  let end = rk89_propagate(0.0, state, start.period, settings, |_, y| {
    let g = gravitational_acceleration(planet, &[y[0], y[1], y[2]]);
    [y[3], y[4], y[5], g[0], g[1], g[2]]
  }).ok()?;
  orbital_elements(planet.gravitational_parameter,
    &[end[0], end[1], end[2]], &[end[3], end[4], end[5]])
}

fn history_table(history: &AscentHistory<f64>) -> String
{
  let mut table = String::from(
    "leg\ttime_s\taltitude_m\tinertial_speed_m_s\tmass_kg\tmass_flow_kg_s\t\
     throttle\tdynamic_pressure_Pa\tmach\tangle_of_attack_rad\t\
     axial_specific_force_m_s2\theat_flux_W_m2\tattitude_error_rad\t\
     bending_moment_N_m\ttip_deflection_m\tslosh_displacement_m\t\
     gimbal_angle_rad\n");
  for sample in &history.samples
  {
    let at = &sample.structure;
    let speed = sample.velocity.iter().map(|x| x * x).sum::<f64>().sqrt();
    writeln!(table,
      "{}\t{:.3}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.4}\t{:.6e}\t{:.5}\t\
       {:.6e}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.6e}\t{:.6e}",
      if sample.leg == Leg::Stack { "stack" } else { "ship" }, sample.time,
      sample.altitude, speed, sample.mass, sample.mass_flow, sample.throttle,
      sample.dynamic_pressure, sample.mach, at.angle_of_attack,
      at.axial_specific_force, sample.heat_flux, sample.attitude_error,
      at.bending_moment, at.tip_deflection, at.slosh_displacement,
      at.gimbal_angle).expect("a string takes every line");
  }
  table
}

fn main()
{
  let (mut configuration, file) = configuration_from_arguments();
  let data = Starship::<f64>::version_3().expect("Starship data");
  let vehicles =
    AscentVehicles::from_starship(&data, NOSE_TIP_RADIUS, SKIN_EMISSIVITY)
      .expect("stack and ship");
  configuration.plan.pitch =
    pitch_table_of_gravity_turn(&vehicles, &configuration)
      .expect("a gravity turn in calm air");
  let mission = EarthAscent::new(&vehicles, &configuration).expect("mission");
  let mut flight = AscentFlight::on_the_pad(&mission, &vehicles);
  // Five samples a second.
  let mut history = AscentHistory::new(&vehicles, 10);
  let started = Instant::now();
  let status = fly_to_the_end(&mission, &vehicles, &mut flight, &mut history);
  println!("{status:?}, computed in {:.2} s", started.elapsed().as_secs_f64());

  let events = &flight.events;
  println!("\nEvents, s");
  for (name, time) in [
    ("lift-off", events.lift_off),
    ("roll begins", events.roll[0]),
    ("roll ends", events.roll[1]),
    ("pitch-over", events.pitch_over),
    ("design of max q", events.design_handover[0]),
    ("design of burnout", events.design_handover[1]),
    ("feed from the tube", events.feed_switch),
    ("booster cut-off", events.booster_cutoff),
    ("separation", events.separation),
    ("ship cut-off command", events.ship_cutoff),
    ("ship engines off", events.insertion)]
  {
    match time
    {
      Some(time) => println!("  {name:<22} {time:8.2}"),
      None => println!("  {name:<22}        -"),
    }
  }
  print_peaks("stack", &flight.stack_summary, &flight.stack_monitor);
  print_peaks("ship", &flight.ship_summary, &flight.ship_monitor);
  println!();
  print_structure("At max q",
    &flight.stack_monitor.at_greatest_dynamic_pressure);
  print_structure("Before the separation", &flight.at_staging);

  if let Some(insertion) = &flight.insertion
  {
    println!("\nInsertion: {:.1} t, of it {:.1} t of usable propellant",
      insertion.mass / 1.0e3, insertion.usable_propellant / 1.0e3);
    if let (Some(errors), Some(orbit)) =
      (insertion.apsis_errors(&mission), &insertion.elements)
    {
      println!("  periapsis {:+.1} m, apoapsis {:+.1} m, plane {:.5} deg off",
        errors[0], errors[1], insertion.plane_error(&mission).to_degrees());
      let planet = &configuration.environment.planet;
      let after = one_revolution(
        planet, orbit, &insertion.position, &insertion.velocity)
        .expect("one revolution");
      println!("One revolution of {:.1} s with J2, by cosmos_astrodynamics:",
        orbit.period);
      for (when, orbit) in [("before", orbit), ("after", &after)]
      {
        println!("  {when:<7} {:8.3} by {:8.3} km, {:.4} deg, node {:.4} deg",
          (orbit.periapsis_radius - planet.equatorial_radius) / 1.0e3,
          (orbit.apoapsis_radius - planet.equatorial_radius) / 1.0e3,
          orbit.inclination.to_degrees(), orbit.right_ascension.to_degrees());
      }
    }
  }
  if let Some(file) = file
  {
    std::fs::write(&file, history_table(&history)).expect("history file");
    println!("\n{} samples in {file}", history.samples.len());
  }
}
