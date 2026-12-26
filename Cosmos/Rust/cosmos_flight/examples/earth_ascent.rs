//! Flies the worked example of `scenarios::earth_ascent` and prints its events
//! and peaks.
//!
//!   cargo run --release -p cosmos_flight --example earth_ascent [history.tsv]

use std::time::Instant;

use cosmos_atmosphere::earth::us_standard_atmosphere_1976;
use cosmos_atmosphere::planet::Planet;
use cosmos_atmosphere::wind::{TurbulenceSeverity, WindPercentile};
use cosmos_flight::scenarios::earth_ascent::{
  fly_to_the_end, pitch_table_of_gravity_turn, starbase_configuration, starship_dispersion_spread,
  windy_environment, AscentFlight, AscentHistory, AscentVehicles, EarthAscent,
  Leg,
};
use cosmos_flight::scenarios::mission::sampled_dispersions;
use cosmos_flight::simulation::FlightEnvironment;
use cosmos_flight::starship::vehicle::Starship;

fn main()
{
  let started = Instant::now();
  let data = Starship::<f64>::version_3().expect("the data make a vehicle");
  let vehicles = AscentVehicles::from_starship(&data, 0.5, 0.8)
    .expect("stack and ship");
  println!("vehicles built in {:.2} s", started.elapsed().as_secs_f64());
  let number = |name: &str| std::env::var(name).ok().map(|x| x.parse::<f64>().unwrap());
  let environment = match number("WIND")
  {
    Some(percentile) => windy_environment(
      Planet::earth(), us_standard_atmosphere_1976(),
      match percentile as u32 { 50 => WindPercentile::Fifty, 75 => WindPercentile::SeventyFive, 90 => WindPercentile::Ninety, 95 => WindPercentile::NinetyFive, _ => WindPercentile::NinetyNine },
      number("WINDDIR").unwrap_or(270.0).to_radians(),
      match number("TURB") { Some(x) if x == 1.0 => Some(TurbulenceSeverity::Light), Some(x) if x == 2.0 => Some(TurbulenceSeverity::Moderate), Some(x) if x == 3.0 => Some(TurbulenceSeverity::Severe), _ => None }).unwrap(),
    None => FlightEnvironment::calm(Planet::earth(), us_standard_atmosphere_1976()),
  };
  let mut configuration = starbase_configuration(environment);
  if let Some(trajectory) = number("TRAJ")
  {
    configuration.dispersions = sampled_dispersions(
      &starship_dispersion_spread(), number("SEED").unwrap_or(2026.0) as u64, trajectory as u32, number("TURB").is_some());
    println!("DISPERSIONS {:?}", configuration.dispersions);
  }
  else if number("TURB").is_some()
  {
    configuration.dispersions.turbulence = Some(cosmos_numerical::random::RandomStream { seed: number("SEED").unwrap_or(2026.0) as u64, trajectory: 0, channel: 2 });
  }
  if let Some(engine) = number("BOOSTER_OUT")
  {
    configuration.dispersions.engine_failures[0] = Some(cosmos_flight::simulation::EngineFailure { engine: engine as usize, time: number("OUT_TIME").unwrap_or(30.0) });
  }
  if let Some(engine) = number("SHIP_OUT")
  {
    configuration.ship_engine_failures[0] = Some(cosmos_flight::simulation::EngineFailure { engine: engine as usize, time: number("OUT_TIME").unwrap_or(200.0) });
  }
  if let Ok(kick) = std::env::var("KICK")
  {
    configuration.plan.pitch = cosmos_flight::guidance::ascent::PitchProgram::GravityTurn {
      kick_angle: kick.parse::<f64>().unwrap().to_radians() };
  }
  if let Ok(speed) = std::env::var("V0")
  {
    configuration.plan.pitch_over_speed = speed.parse::<f64>().unwrap();
  }
  if let Some(x) = number("HQ_UP") { configuration.plan.handover_dynamic_pressure[0] = x; }
  if let Some(x) = number("HQ_DOWN") { configuration.plan.handover_dynamic_pressure[1] = x; }
  if let Some(x) = number("TURN") { configuration.plan.largest_turn_rate = x.to_radians(); }
  if let Some(x) = number("ROLLH") { configuration.plan.roll_start_height = x; }
  if let Some(x) = number("QMAX") { configuration.plan.largest_dynamic_pressure = x; }
  if let Some(x) = number("QFADE") { configuration.plan.dynamic_pressure_fade = x; }
  if let Some(x) = number("PADAZ") { configuration.pad_shield_azimuth = x.to_radians(); }
  if std::env::var("NOTABLE").is_err()
  {
    let started = Instant::now();
    configuration.plan.pitch =
      pitch_table_of_gravity_turn(&vehicles, &configuration).expect("table");
    println!("TABLE in {:.2} s: {:?}", started.elapsed().as_secs_f64(), configuration.plan.pitch);
  }
  let mission = EarthAscent::new(&vehicles, &configuration).expect("mission");
  println!("azimuth {:.2} deg rel {:.2} deg, steps {:?}, pad g {:.4}",
    mission.azimuth.inertial_azimuth.to_degrees(),
    mission.azimuth.relative_azimuth.to_degrees(),
    mission.steps_per_period, mission.pad_gravity);
  let mut flight = AscentFlight::on_the_pad(&mission, &vehicles);
  let mut history = AscentHistory::new(&vehicles, number("EVERY").unwrap_or(50.0) as usize);
  let started = Instant::now();
  let status = fly_to_the_end(&mission, &vehicles, &mut flight, &mut history);
  println!("{status:?} after {:.2} s of computing", started.elapsed().as_secs_f64());
  let e = &flight.events;
  let sm = &flight.stack_monitor; let ss = &flight.stack_summary;
  let km = &flight.ship_monitor; let ks = &flight.ship_summary;
  println!("EVENTS liftoff {:?} roll {:?} pitch {:?} turn {:?} handover {:?} feed {:?} meco {:?} sep {:?} seco {:?} ins {:?}",
    e.lift_off, e.roll, e.pitch_over, e.gravity_turn, e.design_handover, e.feed_switch, e.booster_cutoff, e.separation, e.ship_cutoff, e.insertion);
  println!("STACK q {:.0}@{:.1} ax {:.2} lat {:.3}@{:.1} Mb {:.2e}@{:.1} x{:.1} heat {:.0} gim {:.2}deg@{:.1} rate {:.2}deg/s@{:.1} slosh {:.3}@{:.1} tip {:.3}@{:.1} qa {:.0}@{:.1} err {:.2}deg@{:.1} held {:.2}",
    ss.dynamic_pressure.value, ss.dynamic_pressure.time, ss.axial_specific_force.value, ss.lateral_specific_force.value, ss.lateral_specific_force.time,
    ss.bending_moment.value, ss.bending_moment.time, ss.bending_moment_station, ss.heat_flux.value,
    sm.gimbal_angle.value.to_degrees(), sm.gimbal_angle.time, sm.gimbal_rate.value.to_degrees(), sm.gimbal_rate.time,
    sm.slosh_displacement.value, sm.slosh_displacement.time, sm.tip_deflection.value, sm.tip_deflection.time,
    sm.load_angle.value, sm.load_angle.time, sm.attitude_error.value.to_degrees(), sm.attitude_error.time, ss.slosh_held_time);
  println!("SHIP  q {:.0}@{:.1} ax {:.2} lat {:.3}@{:.1} Mb {:.2e}@{:.1} x{:.1} heat {:.0} gim {:.2}deg@{:.1} rate {:.2}deg/s@{:.1} slosh {:.3}@{:.1} tip {:.4}@{:.1} qa {:.0}@{:.1} err {:.2}deg@{:.1} held {:.2}",
    ks.dynamic_pressure.value, ks.dynamic_pressure.time, ks.axial_specific_force.value, ks.lateral_specific_force.value, ks.lateral_specific_force.time,
    ks.bending_moment.value, ks.bending_moment.time, ks.bending_moment_station, ks.heat_flux.value,
    km.gimbal_angle.value.to_degrees(), km.gimbal_angle.time, km.gimbal_rate.value.to_degrees(), km.gimbal_rate.time,
    km.slosh_displacement.value, km.slosh_displacement.time, km.tip_deflection.value, km.tip_deflection.time,
    km.load_angle.value, km.load_angle.time, km.attitude_error.value.to_degrees(), km.attitude_error.time, ks.slosh_held_time);
  if let Some(i) = &flight.insertion {
    println!("INSERTION t {:.2} m {:.0} usable {:.0} apsis errors {:?} plane {:.5} deg",
      i.time, i.mass, i.usable_propellant, i.apsis_errors(&mission), i.plane_error(&mission).to_degrees());
  }
  println!("MAXQ {:?}", sm.at_greatest_dynamic_pressure);
  println!("STAGING {:?}", flight.at_staging);
  if std::env::var("VERBOSE").is_err() { return; }
  println!("{:#?}", flight.events);
  println!("stack: {:#?}", flight.stack_summary);
  println!("ship: {:#?}", flight.ship_summary);
  println!("stack monitor: {:#?}", flight.stack_monitor);
  println!("ship monitor: {:#?}", flight.ship_monitor);
  println!("staging: {:#?}", flight.at_staging);
  println!("insertion: {:#?}", flight.insertion);
  println!("ship guidance: {:#?}", flight.ship_guidance);
  println!("ship propellant {:?}", &flight.ship.propellant[..4]);
  println!("stack propellant {:?}", &flight.stack.propellant[..5]);
  println!("   t     leg   alt km   v m/s    q kPa  Mach  thr   m t    aoa deg  err deg  Mb MNm  tip mm slosh mm gim deg");
  for sample in &history.samples
  {
    let s = &sample.structure;
    println!("{:7.2} {:5} {:8.2} {:8.1} {:7.2} {:5.2} {:5.2} {:7.1} {:7.3} {:7.3} {:7.2} {:7.1} {:7.1} {:6.2}",
      sample.time, if sample.leg == Leg::Stack { "stack" } else { "ship" },
      sample.altitude / 1e3,
      (sample.velocity.iter().map(|x| x * x).sum::<f64>()).sqrt(),
      sample.dynamic_pressure / 1e3, sample.mach, sample.throttle,
      sample.mass / 1e3, s.angle_of_attack.to_degrees(),
      sample.attitude_error.to_degrees(), s.bending_moment / 1e6,
      s.tip_deflection * 1e3, s.slosh_displacement * 1e3,
      s.gimbal_angle.to_degrees());
  }
}
