//! Flies the ship from the surface of Mars into a low orbit and prints what
//! happened: events, peaks, where the velocity went, and what is left for the
//! injection toward the Earth.
//!
//! ```text
//! cargo run --release -p cosmos_flight --example mars_ascent -- \
//!   [--payload TONNES] [--history FILE.tsv] [--dispersed COUNT] [--seed N]
//! ```
//!
//! `--history` writes every tenth sample of the nominal flight as
//! tab-separated values. `--dispersed` flies that many dispersed flights after
//! the nominal one and prints one line for each.
//!
//! Derivation: `documents/derivations/MarsAscentFlight.md`.

use std::fmt::Write as _;
use std::time::Instant;

use cosmos_atmosphere::planet::surface_frame_velocity;
use cosmos_flight::scenarios::mars_ascent::{
  dispersed_configuration, fly_mars_ascent, mars_ascent_on_the_pad,
  mars_ascent_result, mars_ascent_ship, nominal_configuration,
  payload_for_velocity_change, plan_mars_ascent, EventMark, MarsAscentFlight,
  MarsAscentResult, MarsAscentUncertainty, DISPERSION_CHANNEL,
};
use cosmos_flight::scenarios::mission::SampleStatistics;
use cosmos_flight::simulation::{NoRecorder, TimeHistory};
use cosmos_flight::starship::data::STANDARD_GRAVITY;
use cosmos_flight::starship::vehicle::STAGE_COORDINATES;
use cosmos_numerical::linear_algebra::fixed_size::{norm, subtract};
use cosmos_numerical::random::RandomStream;

struct Arguments
{
  payload: f64,
  history: Option<String>,
  dispersed: u32,
  seed: u64,
}

fn arguments() -> Result<Arguments, String>
{
  let mut parsed = Arguments
  {
    payload: 50.0e3,
    history: None,
    dispersed: 0,
    seed: 2026,
  };
  let mut given = std::env::args().skip(1);
  while let Some(name) = given.next()
  {
    let value = given.next().ok_or(format!("{name} needs a value"))?;
    let number = || value.parse::<f64>().map_err(|_| {
      format!("{name}: {value} is not a number")
    });
    match name.as_str()
    {
      "--payload" => parsed.payload = 1.0e3 * number()?,
      "--history" => parsed.history = Some(value),
      "--dispersed" => parsed.dispersed = number()? as u32,
      "--seed" => parsed.seed = number()? as u64,
      _ => return Err(format!("unknown option {name}")),
    }
  }
  Ok(parsed)
}

fn event(name: &str, mark: &Option<EventMark<f64>>)
{
  match mark
  {
    Some(mark) => println!(
      "  {name:<22}{:>9.2}{:>11.3}{:>11.1}{:>11.1}{:>11.1}",
      mark.time, 1.0e-3 * mark.altitude, mark.ground_speed, mark.speed,
      1.0e-3 * mark.mass),
    None => println!("  {name:<22}  did not happen"),
  }
}

fn print_flight(
  flight: &MarsAscentFlight<f64, STAGE_COORDINATES>,
  result: &MarsAscentResult<f64>,
  payload: f64,
  equatorial_radius: f64)
{
  println!("status: {:?}", result.status);
  println!(
    "\nEvents               time, s    alt, km   ground m/s  inertial   mass, t");
  let events = &flight.events;
  event("release", &events.release);
  event("pitch-over", &events.pitch_over);
  event("gravity turn", &events.gravity_turn);
  event("insertion begins", &events.handover);
  event("cut-off command", &events.cutoff);
  event("engines out", &events.engines_out);

  let summary = &flight.summary;
  let record = &flight.record;
  println!("\nPeaks                           value      at s");
  let peak = |name: &str, value: f64, time: f64| {
    println!("  {name:<28}{value:>10.4}{time:>10.2}");
  };
  peak("dynamic pressure, Pa", summary.dynamic_pressure.value,
    summary.dynamic_pressure.time);
  peak("Mach number", summary.mach.value, summary.mach.time);
  peak("axial load, m/s^2", summary.axial_specific_force.value,
    summary.axial_specific_force.time);
  peak("lateral load, m/s^2", summary.lateral_specific_force.value,
    summary.lateral_specific_force.time);
  peak("nose heat flux, kW/m^2", 1.0e-3 * summary.heat_flux.value,
    summary.heat_flux.time);
  peak("bending moment, MN m", 1.0e-6 * summary.bending_moment.value,
    summary.bending_moment.time);
  peak("gimbal angle, deg", record.gimbal_angle.value.to_degrees(),
    record.gimbal_angle.time);
  peak("gimbal rate, deg/s", record.gimbal_rate.value.to_degrees(),
    record.gimbal_rate.time);
  peak("slosh amplitude, m", record.slosh_amplitude.value,
    record.slosh_amplitude.time);
  peak("attitude error, deg", record.attitude_error.value.to_degrees(),
    record.attitude_error.time);
  peak("q times incidence, Pa rad", record.incidence_load.value,
    record.incidence_load.time);
  println!("  bending moment station, m   {:>10.2}",
    summary.bending_moment_station);
  println!("  nose heat load, kJ/m^2      {:>10.2}",
    1.0e-3 * summary.heat_load);
  println!("  slosh held, s               {:>10.2}", summary.slosh_held_time);
  println!("  air extrapolated, s         {:>10.2}",
    summary.extrapolated_atmosphere_time);

  let budget = &record.budget;
  println!("\nVelocity, m/s, in the frame of the ground");
  println!("  thrust over mass            {:>10.1}", budget.thrust);
  println!("  gravity loss                {:>10.1}", budget.gravity_loss);
  println!("  steering loss               {:>10.1}", budget.steering_loss);
  println!("  drag loss                   {:>10.1}", budget.drag_loss);
  println!("  ground speed at the end     {:>10.1}", result.ground_speed);
  println!("  inertial speed at the end   {:>10.1}", result.speed);

  println!("\nOrbit (osculating, without J2)");
  if let Some(orbit) = &result.orbit
  {
    println!("  periapsis x apoapsis, km    {:>10.2} x {:.2}",
      1.0e-3 * (orbit.periapsis_radius - equatorial_radius),
      1.0e-3 * (orbit.apoapsis_radius - equatorial_radius));
    println!("  inclination, deg            {:>10.4}",
      orbit.inclination.to_degrees());
  }
  println!("  radius error, m             {:>10.2}", result.radius_error);
  println!("  speed error, m/s            {:>10.4}", result.speed_error);
  println!("  flight-path error, deg      {:>10.5}",
    result.flight_path_error.to_degrees());
  println!("  plane error, deg            {:>10.5}",
    result.plane_error.to_degrees());

  println!("\nPropellant and the way home");
  println!("  mass in orbit, t            {:>10.2}", 1.0e-3 * result.mass);
  println!("  propellant used, t          {:>10.2}",
    1.0e-3 * result.propellant_used);
  println!("  usable propellant left, t   {:>10.2}",
    1.0e-3 * result.usable_propellant);
  println!("  specific impulse, s         {:>10.2}",
    result.exhaust_velocity / STANDARD_GRAVITY);
  println!("  velocity left, m/s          {:>10.1}", result.velocity_left);
  println!("  injection needs, m/s        {:>10.1}",
    result.injection_velocity);
  println!("  margin, m/s                 {:>10.1}", result.velocity_margin);
  println!("  reached orbit: {}, can inject: {}",
    result.reached_orbit, result.can_inject);

  // Everything the main tanks give, for the ascent and the injection, at the
  // velocities this flight needed. A heavier ship climbs more slowly and loses
  // a little more to gravity, so this is somewhat too much.
  let inert = result.mass - result.usable_propellant - payload;
  let most = payload_for_velocity_change(
    result.exhaust_velocity, budget.thrust + result.injection_velocity,
    result.propellant_used + result.usable_propellant, inert);
  println!("  payload at no margin, t     {:>10.1}  (closed form)",
    1.0e-3 * most);
}

fn write_history(
  path: &str,
  history: &TimeHistory<f64, STAGE_COORDINATES>,
  planet: &cosmos_atmosphere::planet::Planet<f64>) -> std::io::Result<()>
{
  let mut text = String::from(
    "time_s\taltitude_m\tground_speed_m_s\tinertial_speed_m_s\tmass_kg\t\
     dynamic_pressure_Pa\tmach\tangle_of_attack_rad\tthrust_N\t\
     axial_specific_force_m_s2\tlateral_specific_force_m_s2\t\
     bending_moment_N_m\theat_flux_W_m2\tgimbal_pitch_rad\tgimbal_yaw_rad\t\
     slosh_oxygen_m\tslosh_methane_m\tthrottle\n");
  for sample in &history.samples
  {
    let ground = norm(&subtract(
      &sample.velocity, &surface_frame_velocity(planet, &sample.position)));
    let [x, y, z] = sample.specific_force;
    let eta = &sample.state.motion.generalized_displacement;
    let slosh = |first: usize| eta[first].hypot(eta[first + 1]);
    writeln!(
      text,
      "{:.3}\t{:.2}\t{:.3}\t{:.3}\t{:.1}\t{:.3}\t{:.4}\t{:.5}\t{:.0}\t{:.4}\t\
       {:.5}\t{:.0}\t{:.1}\t{:.6}\t{:.6}\t{:.5}\t{:.5}\t{:.4}",
      sample.state.time, sample.navigation.altitude, ground,
      norm(&sample.velocity), sample.mass, sample.navigation.dynamic_pressure,
      sample.navigation.mach, sample.aerodynamic_angles.angle_of_attack,
      norm(&sample.thrust), x, y.hypot(z), sample.bending_moment,
      sample.heat_flux, sample.state.gimbal[0].pitch,
      sample.state.gimbal[0].yaw, slosh(5), slosh(7),
      sample.command.throttle[0]).expect("writing to a string");
  }
  std::fs::write(path, text)
}

fn main() -> Result<(), String>
{
  let arguments = arguments()?;
  let built = Instant::now();
  let (starship, shaped) = mars_ascent_ship::<f64>(arguments.payload)
    .map_err(|error| format!("{error:?}"))?;
  let vehicle = &shaped.vehicle;
  let configuration = nominal_configuration(&starship, vehicle)
    .map_err(|error| format!("{error:?}"))?;
  let mission = plan_mars_ascent(vehicle, &configuration)
    .map_err(|error| format!("{error:?}"))?;
  let planet = &configuration.environment.planet;
  println!(
    "Ship with {:.1} t of payload, built in {:.2} s. Release after {:.3} s \
     at {:.1} t.",
    1.0e-3 * arguments.payload, built.elapsed().as_secs_f64(),
    mission.release.time, 1.0e-3 * mission.release.mass);

  let flown = Instant::now();
  let mut flight = mars_ascent_on_the_pad(vehicle, &mission);
  let mut history = TimeHistory::new(10);
  fly_mars_ascent(vehicle, &mission, &mut flight, &mut history, usize::MAX);
  let result = mars_ascent_result(vehicle, &mission, &flight);
  println!(
    "{} control periods in {:.2} s.",
    flight.vehicle.control_periods, flown.elapsed().as_secs_f64());
  print_flight(
    &flight, &result, arguments.payload, planet.equatorial_radius);
  if let Some(path) = &arguments.history
  {
    write_history(path, &history, planet).map_err(|error| error.to_string())?;
    println!("\n{} samples written to {path}.", history.samples.len());
  }

  if arguments.dispersed > 0
  {
    println!(
      "\nDispersed flights, seed {}\n  flight  status        r err, m  \
       v err, m/s  path, deg  plane, deg  peri, km  margin, m/s  q max, Pa  \
       gimbal, deg  lost  orbit",
      arguments.seed);
    let uncertainty = MarsAscentUncertainty::estimates();
    let indices: Vec<u32> = (0..arguments.dispersed).collect();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut lines: Vec<(u32, String, Option<f64>, bool)> = Vec::new();
    for chunk in indices.chunks(threads)
    {
      let flown: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = chunk.iter().map(|&index| {
          let nominal = &configuration;
          let uncertainty = &uncertainty;
          scope.spawn(move || {
            let stream = RandomStream
            {
              seed: arguments.seed,
              trajectory: index,
              channel: DISPERSION_CHANNEL,
            };
            let configuration =
              dispersed_configuration(vehicle, nominal, uncertainty, &stream);
            let failures = configuration.dispersions.engine_failures.iter()
              .flatten().count();
            let mission = match plan_mars_ascent(vehicle, &configuration)
            {
              Ok(mission) => mission,
              Err(error) => return (
                index, format!("  {index:>6}  not planned: {error:?}"), None,
                false),
            };
            let mut flight = mars_ascent_on_the_pad(vehicle, &mission);
            fly_mars_ascent(
              vehicle, &mission, &mut flight, &mut NoRecorder, usize::MAX);
            let result = mars_ascent_result(vehicle, &mission, &flight);
            let line = format!(
              "  {index:>6}  {:<12}{:>10.1}{:>12.3}{:>11.4}{:>12.4}{:>10.2}\
               {:>13.1}{:>11.1}{:>13.3}{:>6}  {}",
              format!("{:?}", result.status), result.radius_error,
              result.speed_error, result.flight_path_error.to_degrees(),
              result.plane_error.to_degrees(),
              result.orbit.map_or(f64::NAN, |orbit| {
                1.0e-3 * (orbit.periapsis_radius - planet.equatorial_radius)
              }),
              result.velocity_margin, flight.summary.dynamic_pressure.value,
              flight.record.gimbal_angle.value.to_degrees(), failures,
              result.reached_orbit);
            (
              index, line,
              result.reached_orbit.then_some(result.velocity_margin),
              result.can_inject,
            )
          })
        }).collect();
        handles.into_iter().map(|handle| handle.join().expect("a flight"))
          .collect()
      });
      lines.extend(flown);
    }
    for (_, line, _, _) in &lines
    {
      println!("{line}");
    }
    let mut margins = SampleStatistics::new();
    lines.iter().filter_map(|(_, _, margin, _)| *margin)
      .for_each(|margin| margins.add(margin));
    let successes = lines.iter().filter(|(_, _, _, can)| *can).count();
    println!("  {successes} of {} can inject.", arguments.dispersed);
    println!(
      "  margin of those in orbit: mean {:.1}, deviation {:.1}, least \
       {:.1}, greatest {:.1} m/s",
      margins.mean(), margins.standard_deviation(), margins.least,
      margins.greatest);
  }
  Ok(())
}
