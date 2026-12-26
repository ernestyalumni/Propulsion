//! Flies the ship from the entry interface to the ground and prints its events
//! and peaks.
//!
//! ```bash
//! cargo run --release -p cosmos_flight --example ship_entry -- \
//!   [--history FILE.tsv] [--every PERIODS] [--flights COUNT] [--seed SEED]
//! cargo run --release -p cosmos_flight --example ship_entry -- --trim 0.5
//! ```
//!
//! `--history` writes the nominal flight, one line for every `--every` control
//! periods (25, half a second). `--flights` also flies that many dispersed
//! copies, of the campaign with the seed of the configuration or of `--seed`.
//! `--trim` flies nothing: it prints the trim of the flaps and what they can
//! turn against Mach number, and the trim with the centre of mass that many
//! metres further aft and forward.

use std::fmt::Write as _;
use std::process::ExitCode;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;

use cosmos_flight::scenarios::ship_entry::{
  flap_authority, fly_to_the_end, radiative_equilibrium_temperature,
  still_air, trimmed_ship, FlightLimits,
  LandingCriteria, ShipEntryConfiguration, ShipEntryMission, ShipEntryOutcome,
  ShipEntryStatus, ShipTrim, FLAP_COUNT, PHASE_COUNT, SHIP_COORDINATES,
  STANDARD_GRAVITY,
};
use cosmos_flight::simulation::{
  mass_properties,
  FlightSample, NoRecorder, TimeHistory,
};
use cosmos_flight::starship::aerodynamic_shape::ship_aerodynamics;
use cosmos_flight::starship::vehicle::Starship;
use cosmos_flight::starship::StarshipError;
use cosmos_numerical::linear_algebra::fixed_size::norm;

const PHASES: [&str; PHASE_COUNT] = ["coast", "entry", "glide", "landing"];

fn degrees(angle: f64) -> f64 { angle.to_degrees() }

fn print_outcome(
  mission: &ShipEntryMission<f64, SHIP_COORDINATES>,
  outcome: &ShipEntryOutcome<f64>)
{
  println!("status {:?}\n", outcome.status);
  println!("{:<9} {:>8} {:>9} {:>8} {:>6} {:>9} {:>7} {:>9}",
    "phase", "time s", "height m", "air m/s", "Mach", "q Pa", "alpha",
    "mass kg");
  for (name, point) in PHASES.iter().zip(&outcome.record.phase_start)
  {
    if let Some(at) = point
    {
      println!("{name:<9} {:8.2} {:9.0} {:8.1} {:6.2} {:9.1} {:7.1} {:9.0}",
        at.time, at.altitude, at.airspeed, at.mach, at.dynamic_pressure,
        degrees(at.angle_of_attack), at.mass);
    }
  }
  let end = &outcome.touchdown;
  println!("\ntouchdown at {:.2} s, {:.2} m above its rest", end.time,
    end.height);
  println!("  miss {:.2} m, down {:.2} m/s, sideways {:.2} m/s", end.miss,
    end.descent_speed, end.sideways_speed);
  println!("  tilt {:.2} deg, turning {:.2} deg/s", degrees(end.tilt),
    degrees(end.angular_rate));
  println!("  usable propellant {:.0} kg of a mass of {:.0} kg",
    end.usable_propellant, end.mass);

  let limits = FlightLimits::of(mission);
  let (summary, record) = (&outcome.summary, &outcome.record);
  println!("\n{:<28} {:>12} {:>9} {:>12}", "peak", "value", "time s", "limit");
  let peak = |name: &str, value: f64, time: f64, limit: f64| {
    println!("{name:<28} {value:12.3} {time:9.2} {limit:12.3}");
  };
  let gravity = STANDARD_GRAVITY;
  let mega = 1.0e-6;
  for (name, at, limit, factor) in [
    ("dynamic pressure, kPa", &summary.dynamic_pressure,
      limits.dynamic_pressure, 1.0e-3),
    ("load across the axis, g", &summary.lateral_specific_force,
      limits.lateral_load_factor * gravity, 1.0 / gravity),
    ("load along the axis, g", &summary.axial_specific_force,
      limits.axial_load_factor * gravity, 1.0 / gravity),
    ("heat flux, kW/m^2", &record.heat_flux, limits.heat_flux, 1.0e-3),
    ("bending moment, MN m", &summary.bending_moment, limits.bending_moment,
      mega),
    ("gimbal angle, deg", &record.gimbal_angle, limits.gimbal_angle,
      degrees(1.0)),
    ("gimbal rate, deg/s", &record.gimbal_rate, limits.gimbal_rate,
      degrees(1.0)),
    ("slosh, model holds, m", &record.free_slosh, limits.slosh_displacement,
      1.0)]
  {
    peak(name, at.value * factor, at.time, limit * factor);
  }
  println!("wall at the greatest heat flux {:.0} K, heat load {:.1} MJ/m^2",
    radiative_equilibrium_temperature(
      record.heat_flux.value, mission.design.emissivity),
    record.heat_load * mega);
  println!("bending moment peak at station {:.1} m",
    summary.bending_moment_station);
  println!("slosh, liquid held {:.3} m for {:.1} s", record.held_slosh.value,
    summary.slosh_held_time);
  println!("greatest sideslip {:.1} deg at {:.1} s",
    degrees(record.sideslip.value), record.sideslip.time);
  println!("attitude error per phase, deg: {:?}", record.attitude_error
    .map(|at| (10.0 * degrees(at.value)).round() / 10.0));
  println!("impulse of the assumed jets per phase, MN m s: {:?}",
    record.jet_impulse.map(|x| (x * mega * 1.0e3).round() / 1.0e3));
  println!("a flap at a stop {:.1} s; bank reversals {}; periods held by \
    limits {}; glide at an end of its tilt {}", record.flap_stop_time,
    outcome.memory.bank_reversals, outcome.memory.limited_periods,
    outcome.memory.saturated_periods);
  println!("propellant used {:.0} kg", summary.propellant_used);
  println!("landing falls short in {:?}; limits exceeded {:?}",
    outcome.landing_shortfalls(&LandingCriteria::estimates()),
    outcome.exceeded_limits(&limits));
}

fn history_line(sample: &FlightSample<f64, SHIP_COORDINATES>) -> String
{
  let navigation = &sample.navigation;
  let motion = &sample.state.motion;
  let mut line = String::new();
  let values = [
    sample.state.time, navigation.altitude,
    norm(&navigation.air_relative_velocity), navigation.mach,
    navigation.dynamic_pressure,
    degrees(sample.aerodynamic_angles.angle_of_attack),
    degrees(sample.aerodynamic_angles.sideslip), sample.mass,
    sample.specific_force[0], sample.specific_force[1],
    sample.specific_force[2], sample.bending_moment,
    motion.angular_velocity[0], motion.angular_velocity[1],
    motion.angular_velocity[2], norm(&sample.thrust), sample.mass_flow,
    degrees(sample.state.gimbal[0].pitch), degrees(sample.state.gimbal[0].yaw)];
  for value in values
  {
    write!(line, "{value:.6e}\t").expect("a string takes all");
  }
  for flap in 0..FLAP_COUNT
  {
    write!(line, "{:.4}\t", degrees(sample.state.deflection[flap]))
      .expect("a string takes all");
  }
  for value in motion.generalized_displacement
  {
    write!(line, "{value:.5e}\t").expect("a string takes all");
  }
  line.pop();
  line.push('\n');
  line
}

const HISTORY_HEAD: &str = "time_s\taltitude_m\tairspeed_m_s\tmach\t\
  dynamic_pressure_pa\tangle_of_attack_deg\tsideslip_deg\tmass_kg\t\
  specific_force_x\tspecific_force_y\tspecific_force_z\tbending_moment_n_m\t\
  roll_rate\tpitch_rate\tyaw_rate\tthrust_n\tmass_flow_kg_s\t\
  gimbal_pitch_deg\tgimbal_yaw_deg\tflap_0_deg\tflap_1_deg\tflap_2_deg\t\
  flap_3_deg\tgeneralized_displacements\n";

/// One dispersed flight as a line of text, and whether its landing counts.
fn dispersed_line(
  mission: &ShipEntryMission<f64, SHIP_COORDINATES>,
  configuration: &ShipEntryConfiguration<f64>,
  index: u32) -> (String, bool)
{
  let drawn = mission.dispersed_flight(
    &configuration.site, configuration.approach_azimuth, index);
  let (dispersions, mut flight) = match drawn
  {
    Ok(drawn) => drawn,
    Err(error) => return (format!("{index:3} cannot start: {error:?}"), false),
  };
  let outcome =
    fly_to_the_end(mission, &dispersions, &mut flight, &mut NoRecorder);
  let short = outcome.landing_shortfalls(&LandingCriteria::estimates());
  let limits = FlightLimits::of(mission);
  let end = &outcome.touchdown;
  let status = if outcome.status == ShipEntryStatus::Landed
  {
    "landed".to_string()
  }
  else
  {
    format!("{:?}", outcome.status)
  };
  let distance_at = |phase: usize| outcome.record.phase_start[phase]
    .map_or(f64::NAN, |at| at.distance_to_site * 1.0e-3);
  let (handed_over, ignition) = (distance_at(2), distance_at(3));
  let line = format!("{index:3} {:7.3} {:5.2} {handed_over:9.2} \
    {ignition:8.3} {:8.1} {:6.2} {:6.2} {:6.2} {:6.2} {:7.0}  {status}; \
    short in {short:?}; over {:?}",
    dispersions.density, dispersions.wind, end.miss, end.descent_speed,
    end.sideways_speed, degrees(end.tilt), degrees(end.angular_rate),
    end.usable_propellant, outcome.exceeded_limits(&limits));
  (line, short.is_empty())
}

/// Flies the first `count` flights of the campaign on all processors.
fn fly_dispersed(
  mission: &ShipEntryMission<f64, SHIP_COORDINATES>,
  configuration: &ShipEntryConfiguration<f64>,
  count: u32)
{
  if count == 0
  {
    return;
  }
  let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
  let next = AtomicU32::new(0);
  let lines = Mutex::new(Vec::new());
  std::thread::scope(|scope| {
    for _ in 0..workers.min(count as usize)
    {
      scope.spawn(|| loop
      {
        let index = next.fetch_add(1, Ordering::Relaxed);
        if index >= count
        {
          break;
        }
        let line = dispersed_line(mission, configuration, index);
        lines.lock().expect("no flight panics").push((index, line));
      });
    }
  });
  let mut lines = lines.into_inner().expect("no flight panics");
  lines.sort_by_key(|(index, _)| *index);
  println!("\n  i density  wind  glide km  burn km   miss m   down   side \
    \u{20} tilt   rate left kg");
  for (_, (line, _)) in &lines
  {
    println!("{line}");
  }
  println!("{} of {count} landings count",
    lines.iter().filter(|(_, (_, counts))| *counts).count());
}

/// Mach numbers with the altitudes in m at which the nominal flight has them.
const TRIM_POINTS: [(f64, f64); 12] = [
  (0.3, 2.0e3), (0.4, 6.0e3), (0.5, 10.0e3), (0.7, 14.0e3), (0.9, 17.0e3),
  (1.1, 19.5e3), (1.5, 23.0e3), (2.5, 28.0e3), (4.0, 35.0e3), (8.0, 45.0e3),
  (20.0, 65.0e3), (26.0, 78.0e3)];

/// The trim of the entering ship and the authority of its flaps.
fn print_trim(
  mission: &ShipEntryMission<f64, SHIP_COORDINATES>,
  offset: f64) -> Result<(), StarshipError>
{
  let data = Starship::<f64>::version_3()?;
  let parts = ship_aerodynamics(&data.ship, &data.unpublished)?;
  let mass = mass_properties(
    &mission.vehicle, 1.0, &mission.start.state.propellant).integrals;
  let center = mass.first_moment.map(|x| x / mass.mass);
  let square = center.iter().map(|x| x * x).sum::<f64>();
  let inertia = core::array::from_fn(|i| {
    mass.inertia[i][i] - mass.mass * (square - center[i] * center[i])
  });
  let sum = mission.design.deflection_sum;
  println!("mass {:.0} kg, centre of mass {center:.3?} m, inertia \
    {inertia:.0?} kg m^2", mass.mass);
  println!("\nforward flaps at trim, deg, and L/D; accelerations of the \
    flaps, rad/s^2, at 60 deg");
  println!("{:>5} {:>6} | {:>10} | {:>10} | {:>10} | {:>6} {:>6} {:>6} {:>6} \
    | {:>6} {:>6}", "Mach", "q Pa", "60 deg", "75 deg", "90 deg", "up",
    "down", "yaw", "roll", "aft", "fwd");
  for (mach, altitude) in TRIM_POINTS
  {
    let air = mission.environment.atmosphere.state_at_altitude(altitude);
    let speed = mach * air.speed_of_sound;
    let trim = |angle: f64, moved: f64| trimmed_ship(
      &parts, &[center[0] + moved, center[1], center[2]], &air, speed,
      angle.to_radians(), sum);
    let forward = |trim: Option<ShipTrim<f64>>| trim.map_or(
      "none".to_string(),
      |at| format!("{:.1}", degrees(at.forward_deflection)));
    print!("{mach:5.1} {:6.0} |", 0.5 * air.density * speed * speed);
    for angle in [60.0, 75.0, 90.0]
    {
      let found = trim(angle, 0.0);
      let ratio = found.map_or(
        String::new(), |at| format!("{:.2}", at.lift_area / at.drag_area));
      print!(" {:>5} {ratio:>4} |", forward(found));
    }
    match trim(60.0, 0.0)
    {
      Some(at) =>
      {
        let can =
          flap_authority(&parts, &center, &inertia, &air, speed, &at, sum);
        print!(" {:6.3} {:6.3} {:6.3} {:6.2} |", can.pitch_up, can.pitch_down,
          can.yaw, can.roll);
      }
      None => print!(" {:>27} |", "none"),
    }
    println!(" {:>6} {:>6}", forward(trim(60.0, -offset)),
      forward(trim(60.0, offset)));
  }
  Ok(())
}

fn main() -> ExitCode
{
  let mut history_file = None;
  let mut configuration = ShipEntryConfiguration::starbase();
  let mut trim_offset = None;
  let (mut every, mut flights) = (25, 0);
  let mut arguments = std::env::args().skip(1);
  while let Some(name) = arguments.next()
  {
    let value = arguments.next();
    let number = value.as_ref().and_then(|text| text.parse::<u32>().ok());
    let offset = value.as_ref().and_then(|text| text.parse::<f64>().ok());
    match (name.as_str(), number)
    {
      ("--history", _) if value.is_some() => history_file = value,
      ("--every", Some(count)) => every = count as usize,
      ("--flights", Some(count)) => flights = count,
      ("--seed", Some(seed)) => configuration.seed = u64::from(seed),
      ("--trim", _) if offset.is_some() => trim_offset = offset,
      _ =>
      {
        eprintln!("usage: ship_entry [--history FILE] [--every N] \
          [--flights N] [--seed N] | --trim METRES");
        return ExitCode::FAILURE;
      }
    }
  }

  let mission = match ShipEntryMission::starship(&configuration)
  {
    Ok(mission) => mission,
    Err(error) =>
    {
      eprintln!("the mission cannot be built: {error:?}");
      return ExitCode::FAILURE;
    }
  };
  if let Some(offset) = trim_offset
  {
    return match print_trim(&mission, offset)
    {
      Ok(()) => ExitCode::SUCCESS,
      Err(error) =>
      {
        eprintln!("the ship cannot be built: {error:?}");
        ExitCode::FAILURE
      }
    };
  }

  let mut flight = mission.start;
  let mut history = TimeHistory::new(every);
  let outcome = fly_to_the_end(
    &mission, &still_air(), &mut flight, &mut history);
  print_outcome(&mission, &outcome);
  if let Some(file) = history_file
  {
    let lines = history.samples.iter().map(history_line).collect::<String>();
    if let Err(error) = std::fs::write(&file, HISTORY_HEAD.to_string() + &lines)
    {
      eprintln!("{file}: {error}");
      return ExitCode::FAILURE;
    }
  }

  fly_dispersed(&mission, &configuration, flights);
  ExitCode::SUCCESS
}
