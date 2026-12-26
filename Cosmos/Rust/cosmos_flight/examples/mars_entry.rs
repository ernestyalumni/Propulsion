//! Starship from the edge of the air of Mars to the ground: events and peaks.
//!
//! ```text
//! cargo run --release -p cosmos_flight --example mars_entry
//!   --history FILE   also write the time history, tab-separated
//!   --dispersed N    N flights with scattered air, wind, vehicle and interface
//!   --sites          the same flight to sites of other elevations
//!   --dust           the same flight on days with other dust
//!   --steps N        with any of these: N integration steps in a control period
//! ```

use std::io::Write;

use cosmos_flight::guidance::attitude_reference::bank_angle;
use cosmos_flight::scenarios::mars_entry::{
  fly_mars_entry, MarsEntryConfiguration, MarsEntryDraw, MarsEntryFlight,
  MarsEntryMission, MarsTouchdown};
use cosmos_flight::simulation::{NoRecorder, TimeHistory};
use cosmos_flight::starship::vehicle::STAGE_COORDINATES;
use cosmos_numerical::linear_algebra::fixed_size::norm;

/// m/s^2.
const EARTH_GRAVITY: f64 = 9.80665;

type Flown = (MarsEntryMission<f64>, MarsEntryFlight<f64>, MarsTouchdown<f64>);

/// Flies one mission without a history.
fn fly(
  configuration: &MarsEntryConfiguration<f64>,
  draw: &MarsEntryDraw<f64>) -> Result<Flown, String>
{
  let mission = MarsEntryMission::new(configuration, draw)
    .map_err(|error| format!("{error:?}"))?;
  let mut flight = mission.start();
  fly_mars_entry(
    &mission.vehicle, &mission.plan, &mut flight, &mut NoRecorder, usize::MAX);
  let touchdown = mission.plan.touchdown(&mission.vehicle, &flight);
  Ok((mission, flight, touchdown))
}

fn print_nominal(mission: &MarsEntryMission<f64>, flight: &MarsEntryFlight<f64>)
{
  let plan = &mission.plan;
  let record = &flight.memory.record;
  let summary = &flight.summary;
  let corridor = plan.entry_corridor(-0.05, -0.45, 1.0e-4);
  println!("status {:?}", flight.status);
  println!(
    "corridor by the predictor: {:.2} to {:.2} deg",
    corridor.shallowest.to_degrees(), corridor.steepest.to_degrees());
  println!("\n{:<18}{:>8}{:>10}{:>10}{:>7}{:>10}{:>11}{:>11}", "event",
    "t s", "alt m", "air m/s", "Mach", "mass kg", "ahead m", "right m");
  for (name, event) in [
    ("flaps steer", record.flaps_take_over),
    ("fall begins", record.fall_begins),
    ("engines light", record.ignition),
    ("nose has turned", record.turned),
    ("one engine", record.engine_switch)]
  {
    if event.happened
    {
      println!(
        "{name:<18}{:>8.1}{:>10.0}{:>10.1}{:>7.2}{:>10.0}{:>11.0}{:>11.0}",
        event.time, event.altitude, event.airspeed, event.mach, event.mass,
        event.site_ahead, event.site_right);
    }
  }
  let end = plan.touchdown(&mission.vehicle, flight);
  println!("\ntouchdown at {:.1} s, burn of {:.1} s",
    end.time, end.time - record.ignition.time);
  println!("  from the site           {:>9.0} m", end.miss);
  println!("  from the point aimed at {:>9.0} m", end.aim_miss);
  println!("  downward, sideways      {:>9.2} {:.2} m/s",
    end.descent_speed, end.sideways_speed);
  println!("  tilt, angular rate      {:>9.1} deg {:.3} rad/s",
    end.tilt.to_degrees(), end.angular_rate);
  println!("  limits of a success met {:>9}", end.is_success(&flight.status));
  println!("  propellant used, left   {:>9.0} {:.0} kg",
    summary.propellant_used, end.propellant_left);
  println!("\npeaks                          value       at s");
  let line = |name: &str, value: f64, time: f64| {
    println!("  {name:<26}{value:>10.3}{time:>10.1}");
  };
  let peak = summary.dynamic_pressure;
  line("dynamic pressure, kPa", peak.value / 1.0e3, peak.time);
  let peak = summary.lateral_specific_force;
  line("load across, g", peak.value / EARTH_GRAVITY, peak.time);
  let peak = summary.axial_specific_force;
  line("load along, g", peak.value / EARTH_GRAVITY, peak.time);
  line("heat flux, kW/m2", record.heat_flux.value / 1.0e3, record.heat_flux.time);
  let peak = summary.bending_moment;
  line("bending moment, MN m", peak.value / 1.0e6, peak.time);
  line("gimbal angle, deg",
    record.gimbal_angle.value.to_degrees(), record.gimbal_angle.time);
  line("gimbal rate, deg/s",
    record.gimbal_rate.value.to_degrees(), record.gimbal_rate.time);
  line("slosh amplitude, m",
    record.slosh_amplitude.value, record.slosh_amplitude.time);
  println!("  heat load {:.1} MJ/m2, bank reversals {}, limits held {:.0} s",
    record.heat_load / 1.0e6, record.bank_reversals, record.held_by_limits_time);
  println!("  slosh held {:.1} s, thrust short {:.1} s, thrust in excess {:.1} s",
    summary.slosh_held_time, record.above_greatest_thrust_time,
    record.below_least_thrust_time);
}

fn write_history(
  path: &str,
  history: &TimeHistory<f64, STAGE_COORDINATES>) -> std::io::Result<()>
{
  let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
  writeln!(file, "time_s\taltitude_m\tairspeed_m_s\tmach\tdynamic_pressure_pa\t\
    angle_of_attack_rad\tsideslip_rad\tbank_rad\tload_factor\tmass_kg\t\
    thrust_n\tmass_flow_kg_s\tbending_moment_n_m\tflap_1_rad\tflap_2_rad\t\
    flap_3_rad\tflap_4_rad")?;
  for sample in &history.samples
  {
    let seen = &sample.navigation;
    let bank = bank_angle(
      &seen.quaternion, &seen.air_relative_velocity, &seen.position);
    let flaps = &sample.state.deflection;
    writeln!(file,
      "{:.2}\t{:.2}\t{:.3}\t{:.4}\t{:.4}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.2}\t\
      {:.1}\t{:.3}\t{:.1}\t{:.4}\t{:.4}\t{:.4}\t{:.4}",
      seen.time, seen.altitude, norm(&seen.air_relative_velocity), seen.mach,
      seen.dynamic_pressure, sample.aerodynamic_angles.angle_of_attack,
      sample.aerodynamic_angles.sideslip, bank,
      norm(&sample.specific_force) / EARTH_GRAVITY, sample.mass,
      norm(&sample.thrust), sample.mass_flow, sample.bending_moment,
      flaps[0], flaps[1], flaps[2], flaps[3])?;
  }
  file.flush()
}

/// Flies all cases, on as many threads as the machine has, and prints a line
/// for each. Returns the number that met the limits of a success.
fn print_table(
  cases: &[(String, MarsEntryConfiguration<f64>, MarsEntryDraw<f64>)]) -> usize
{
  println!("{:<14}{:>9}{:>8}{:>8}{:>8}{:>9}{:>8}{:>8}{:>7}{:>7}{:>6}  {}",
    "case", "light m", "Mach", "burn s", "used t", "miss m", "down", "side",
    "tilt", "q kPa", "g", "end");
  let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
  let mut successes = 0;
  for group in cases.chunks(threads)
  {
    let flown: Vec<_> = std::thread::scope(|scope| {
      let handles: Vec<_> = group.iter()
        .map(|(_, configuration, draw)| scope.spawn(|| fly(configuration, draw)))
        .collect();
      handles.into_iter().map(|handle| handle.join().unwrap()).collect()
    });
    for ((name, ..), result) in group.iter().zip(flown)
    {
      match result
      {
        Err(error) => println!("{name:<14} no plan: {error}"),
        Ok((_, flight, end)) =>
        {
          let record = &flight.memory.record;
          let good = end.is_success(&flight.status);
          successes += usize::from(good);
          println!("{name:<14}{:>9.0}{:>8.2}{:>8.1}{:>8.1}{:>9.0}{:>8.2}{:>8.2}\
            {:>7.1}{:>7.1}{:>6.2}  {:?}{}",
            record.ignition_height, record.ignition.mach,
            end.time - record.ignition.time,
            flight.summary.propellant_used / 1.0e3, end.miss,
            end.descent_speed, end.sideways_speed, end.tilt.to_degrees(),
            flight.summary.dynamic_pressure.value / 1.0e3,
            flight.summary.lateral_specific_force.value / EARTH_GRAVITY,
            flight.status, if good { ", success" } else { "" });
        }
      }
    }
  }
  successes
}

/// The thin air by itself: at each elevation the density, and the speed at
/// which the drag of the ship at the angle of attack of the entry carries its
/// weight, without lift. Slower than that the air does not make it.
fn print_air(nominal: &MarsEntryConfiguration<f64>)
{
  let mission = MarsEntryMission::nominal(nominal)
    .expect("the nominal configuration is valid");
  let plan = &mission.plan;
  println!("\n{:<14}{:>14}{:>14}{:>8}", "elevation m", "density kg/m3",
    "terminal m/s", "Mach");
  for elevation in [-7.0e3, -5.0e3, -3.9e3, -3.0e3, -2.0e3, -1.0e3, 0.0, 2.0e3]
  {
    let (density, speed, mach) = plan.terminal_fall(elevation);
    println!("{elevation:<14.0}{density:>14.5}{speed:>14.1}{mach:>8.2}");
  }
}

fn main()
{
  let arguments: Vec<String> = std::env::args().skip(1).collect();
  let value_of = |name: &str| arguments.iter().position(|a| a == name)
    .and_then(|i| arguments.get(i + 1));
  let mut nominal = MarsEntryConfiguration::<f64>::nominal();
  if let Some(steps) = value_of("--steps").and_then(|n| n.parse().ok())
  {
    nominal.steps_per_period = steps;
  }
  if let Some(count) = value_of("--dispersed").and_then(|n| n.parse().ok())
  {
    let cases: Vec<_> = (0..count).map(|number: u32| (
      format!("flight {number}"), nominal,
      MarsEntryDraw::sample(nominal.seed, number))).collect();
    let successes = print_table(&cases);
    println!("{successes} of {count} met the limits of a success");
    return;
  }
  if arguments.iter().any(|a| a == "--sites")
  {
    let cases: Vec<_> = [-7.0e3, -5.0e3, -3.9e3, -3.0e3, -2.0e3, -1.0e3, 0.0]
      .iter().map(|&elevation| {
        let mut case = nominal;
        case.target.elevation = elevation;
        (format!("{elevation:.0} m"), case, MarsEntryDraw::none())
      }).collect();
    print_table(&cases);
    print_air(&nominal);
    return;
  }
  if arguments.iter().any(|a| a == "--dust")
  {
    let cases: Vec<_> = [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (2.0, 2.0),
      (1.0, 0.0), (2.0, 0.0), (0.0, 1.0)]
      .iter().map(|&(dust, expected)| {
        let mut case = nominal;
        case.dust = dust;
        case.expected_dust = expected;
        (format!("{dust} exp. {expected}"), case, MarsEntryDraw::none())
      }).collect();
    print_table(&cases);
    return;
  }

  let mission = MarsEntryMission::nominal(&nominal)
    .expect("the nominal configuration is valid");
  let mut flight = mission.start();
  let mut history = TimeHistory::new(5);
  fly_mars_entry(
    &mission.vehicle, &mission.plan, &mut flight, &mut history, usize::MAX);
  print_nominal(&mission, &flight);
  if let Some(path) = value_of("--history")
  {
    write_history(path, &history).expect("the history can be written");
    println!("\n{} samples written to {path}", history.samples.len());
  }
}
