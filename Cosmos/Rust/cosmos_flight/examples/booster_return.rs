//! Flies the two segments of the booster's return and prints events and
//! peaks. `--history DIRECTORY` writes the time histories as TSV;
//! `--dispersed COUNT` flies that many dispersed copies of each segment.

use std::fmt::Write as _;
use std::time::Instant;

use cosmos_atmosphere::earth::us_standard_atmosphere_1976;
use cosmos_atmosphere::planet::Planet;
use cosmos_flight::guidance::descent::landing_site::relative_state;
use cosmos_flight::scenarios::booster_return::{
  angle_between, super_heavy, super_heavy_return, BoosterReturn,
  StartDispersions,
};
use cosmos_numerical::linear_algebra::fixed_size::{
  add_scaled, cross, dot, matrix_vector_product, norm, rotation_matrix,
};
use cosmos_flight::simulation::{
  FlightEnvironment, FlightSample, NoRecorder, PhaseStatus, TimeHistory,
};
use cosmos_flight::starship::data::{ControlData, RaptorData};
use cosmos_flight::starship::vehicle::{Starship, STAGE_COORDINATES};

type Sample = FlightSample<f64, STAGE_COORDINATES>;

fn history_table(
  mission: &BoosterReturn<f64, STAGE_COORDINATES>,
  samples: &[Sample]) -> String
{
  let mut text = String::from(
    "time_s\taltitude_m\tairspeed_m_s\tmach\tdynamic_pressure_Pa\tmass_kg\t\
     axial_specific_force_m_s2\tlateral_specific_force_m_s2\t\
     bending_moment_N_m\tgimbal_pitch_rad\tgimbal_yaw_rad\t\
     fin_0_rad\tfin_1_rad\tfin_2_rad\tslosh_y_m\tslosh_z_m\t\
     bending_y\tbending_z\trate_x_rad_s\trate_y_rad_s\trate_z_rad_s\t\
     chamber_0_Pa\tchamber_3_Pa\tslosh_is_held\theight_m\tmiss_m\t\
     climb_m_s\tsideways_m_s\ttilt_rad\tattitude_error_rad\n");
  let planet = &mission.environment.planet;
  for sample in samples
  {
    let state = &sample.state;
    let navigation = &sample.navigation;
    let [x, y, z] = sample.specific_force;
    let eta = &state.motion.generalized_displacement;
    let w = &state.motion.angular_velocity;
    let relative = relative_state(planet, mission.landing_site(), navigation);
    let up = &relative.up;
    let vertical = dot(&relative.position, up);
    let climb = dot(&relative.velocity, up);
    let axis = matrix_vector_product(
      &rotation_matrix(&state.motion.quaternion), &[1.0, 0.0, 0.0]);
    writeln!(
      text,
      "{:.2}\t{:.1}\t{:.2}\t{:.3}\t{:.0}\t{:.0}\t{:.3}\t{:.3}\t{:.4e}\t\
       {:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.5}\t{:.4}\t{:.4}\t{:.5}\t{:.5}\t\
       {:.5}\t{:.5}\t{:.5}\t{:.4e}\t{:.4e}\t{}\t{:.2}\t{:.3}\t{:.3}\t\
       {:.3}\t{:.5}\t{:.5}",
      state.time, navigation.altitude, norm(&navigation.air_relative_velocity),
      navigation.mach, navigation.dynamic_pressure, sample.mass, x,
      (y * y + z * z).sqrt(), sample.bending_moment, state.gimbal[0].pitch,
      state.gimbal[0].yaw, state.deflection[0], state.deflection[1],
      state.deflection[2], eta[5], eta[6], eta[0], eta[1], w[0], w[1], w[2],
      state.chamber_pressure[0], state.chamber_pressure[3],
      u8::from(sample.slosh_is_held), relative.height,
      norm(&add_scaled(&relative.position, -vertical, up)), climb,
      norm(&add_scaled(&relative.velocity, -climb, up)),
      norm(&cross(&axis, up)).atan2(dot(&axis, up)),
      angle_between(
        &sample.command.attitude.quaternion, &navigation.quaternion))
      .unwrap();
  }
  text
}

fn main()
{
  let arguments: Vec<String> = std::env::args().collect();
  let option = |name: &str| arguments.iter().position(|a| a == name)
    .and_then(|i| arguments.get(i + 1)).cloned();
  let history = option("--history");
  let dispersed: u32 =
    option("--dispersed").map_or(0, |count| count.parse().unwrap());

  let data = Starship::<f64>::version_3().unwrap();
  let shaped = data.booster_alone().unwrap();
  let vehicle = &shaped.vehicle;
  let atmosphere = us_standard_atmosphere_1976::<f64>();
  let reference_air =
    atmosphere.state_at_altitude(super_heavy::DRAG_REFERENCE_ALTITUDE);
  let mut configuration = super_heavy_return(
    vehicle, data.return_propellant(), data.booster.residual_masses,
    RaptorData::<f64>::sea_level().mixture_ratio, data.booster.radius,
    &reference_air, ControlData::booster_alone(),
    super_heavy::landing_gains()).unwrap();
  configuration.seed = 20261225;
  let env = |name: &str, value: f64| std::env::var(name).ok()
    .map_or(value, |text| text.parse().unwrap());
  {
    let l = &mut configuration.landing;
    l.least_time_to_go = env("TM", l.least_time_to_go);
    l.control.gains.natural_frequency = env("WN", l.control.gains.natural_frequency);
    l.control.gains.damping_ratio = env("ZETA", l.control.gains.damping_ratio);
    l.control.gains.low_pass_frequency = env("CF", l.control.gains.low_pass_frequency);
    l.control.gains.low_pass_damping = env("CZ", l.control.gains.low_pass_damping);
    l.switch_speed = env("VS", l.switch_speed);
    l.first_throttle = env("X1", l.first_throttle);
    l.second_throttle = env("X2", l.second_throttle);
    l.tilt_rate = env("TR", l.tilt_rate);
    l.greatest_tilt = env("GT", l.greatest_tilt);
    l.arrival_speed = env("WT", l.arrival_speed);
    l.arrival_tilt = env("AT", l.arrival_tilt);
    l.least_sideways_time = env("TH", l.least_sideways_time);
    l.ignition_margin = env("HM", l.ignition_margin);
    l.start_velocity[2] = -env("V0", -l.start_velocity[2]);
    l.start_position[2] = env("H0", l.start_position[2]);
    l.burning_drag_area = env("AB", l.burning_drag_area);
    let extra = env("MP", 0.0);
    l.propellant[0] += extra * 3.6 / 4.6;
    l.propellant[2] += extra / 4.6;
    let f = &mut configuration.flip;
    f.largest_rate = env("FW", f.largest_rate);
    f.largest_angular_acceleration *= env("FA", 1.0);
    f.engine_count = env("FE", 3.0) as usize;
    f.throttle = env("FX", f.throttle);
  }
  configuration.flip_dispersions = flip_dispersions();
  configuration.landing_dispersions = landing_dispersions();
  let environment = FlightEnvironment::calm(Planet::earth(), atmosphere);
  let mission =
    BoosterReturn::new(vehicle, environment, configuration).unwrap();
  let landing = &mission.configuration.landing;
  println!("drag areas: falling {:.1} m^2, burning {:.1} m^2, broadside {:.0} m^2",
    landing.falling_drag_area, landing.burning_drag_area,
    landing.broadside_drag_area);

  // The flip.
  let flip = &mission.configuration.flip;
  println!("flip: turn {:.1} deg, rate {:.3} rad/s, acceleration {:.4} rad/s^2, settle {:.1} s",
    flip.turn_angle.to_degrees(), flip.largest_rate,
    flip.largest_angular_acceleration, flip.settling_time);
  let mut flight = mission.start_flip(None);
  let mut record = TimeHistory::new(1);
  let clock = Instant::now();
  let status = mission.fly_flip(&mut flight, &mut record, usize::MAX);
  let result = mission.flip_result(&flight);
  println!("flip: {status:?} after {:.2} s of flight ({:.2} s to compute), success {}",
    result.duration, clock.elapsed().as_secs_f64(), result.success);
  println!("  slew {:.2} s; attitude error {:.3} deg, rate {:.4} deg/s, slosh at the end {:.3} m",
    flight.slew.duration, result.attitude_error.to_degrees(),
    result.angular_rate.to_degrees(), result.slosh_displacement);
  println!("  gimbal {:.2} deg ({:.0} % of range left), rate {:.2} deg/s ({:.0} % left)",
    result.monitor.gimbal_angle.to_degrees(),
    100.0 * result.gimbal_angle_margin,
    result.monitor.gimbal_rate.to_degrees(),
    100.0 * result.gimbal_rate_margin);
  println!("  slosh {:.3} m, tip {:.4} m, attitude lag {:.2} deg, rate {:.2} deg/s",
    result.monitor.slosh_displacement, result.monitor.tip_deflection,
    result.monitor.attitude_error.to_degrees(),
    result.monitor.angular_rate.to_degrees());
  println!("  q {:.0} Pa, bending {:.3e} N m at {:.1} m, axial {:.2}, lateral {:.2} m/s^2, heat {:.0} W/m^2",
    result.summary.dynamic_pressure.value, result.summary.bending_moment.value,
    result.summary.bending_moment_station,
    result.summary.axial_specific_force.value,
    result.summary.lateral_specific_force.value, result.monitor.heat_flux);
  println!("  propellant {:.0} kg, velocity change {:.1} m/s, slosh held {:.2} s",
    result.propellant_used, result.velocity_change,
    result.summary.slosh_held_time);
  if let Some(directory) = &history
  {
    std::fs::create_dir_all(directory).unwrap();
    std::fs::write(
      format!("{directory}/booster_flip.tsv"), history_table(&mission, &record.samples))
      .unwrap();
  }

  // The fall and the burn.
  let mut flight = mission.start_landing(None);
  let mut record = TimeHistory::new(1);
  let clock = Instant::now();
  let status = mission.fly_landing(&mut flight, &mut record, usize::MAX);
  let result = mission.landing_result(&flight);
  println!("landing: {status:?} after {:.2} s of flight ({:.2} s to compute), success {}",
    result.duration, clock.elapsed().as_secs_f64(), result.success);
  for (name, event) in [("ignition", result.ignition), ("switch", result.switch)]
  {
    if let Some(event) = event
    {
      println!("  {name}: t {:.2} s, height {:.0} m, descent {:.1} m/s, Mach {:.2}, q {:.0} Pa, mass {:.0} kg",
        event.time, event.height, event.descent_speed, event.mach,
        event.dynamic_pressure, event.mass);
    }
  }
  println!("  end: miss {:.3} m, height {:.2} m, descent {:.3} m/s, sideways {:.3} m/s, tilt {:.3} deg, rate {:.3} deg/s",
    result.position_error, result.height, result.descent_speed,
    result.sideways_speed, result.tilt.to_degrees(),
    result.angular_rate.to_degrees());
  println!("  propellant used {:.0} kg, left {:.0} kg; cut off {}, dry {}; announced miss {:.2} m",
    result.propellant_used, result.propellant_left, result.cut_off,
    result.ran_dry, result.announced_miss);
  println!("  periods below least thrust {}, above greatest {}, beyond tilt {}",
    flight.memory.periods_below_least_thrust,
    flight.memory.periods_above_greatest_thrust,
    flight.memory.periods_beyond_tilt);
  println!("  gimbal {:.2} deg, rate {:.2} deg/s, fin {:.2} deg, slosh {:.3} m, tip {:.4} m",
    result.monitor.gimbal_angle.to_degrees(),
    result.monitor.gimbal_rate.to_degrees(),
    result.monitor.fin_deflection.to_degrees(),
    result.monitor.slosh_displacement, result.monitor.tip_deflection);
  println!("  attitude lag {:.2} deg, angle of attack {:.2} deg, rate {:.2} deg/s",
    result.monitor.attitude_error.to_degrees(),
    result.monitor.angle_of_attack.to_degrees(),
    result.monitor.angular_rate.to_degrees());
  println!("  q {:.0} Pa at {:.1} s, Mach {:.2}, bending {:.3e} N m at {:.1} m, axial {:.2} at {:.1} s, lateral {:.2} m/s^2, heat {:.0} W/m^2",
    result.summary.dynamic_pressure.value, result.summary.dynamic_pressure.time,
    result.summary.mach.value, result.summary.bending_moment.value,
    result.summary.bending_moment_station,
    result.summary.axial_specific_force.value,
    result.summary.axial_specific_force.time,
    result.summary.lateral_specific_force.value, result.monitor.heat_flux);
  println!("  slosh held {:.2} s", result.summary.slosh_held_time);
  if let Some(directory) = &history
  {
    std::fs::write(
      format!("{directory}/booster_landing.tsv"),
      history_table(&mission, &record.samples)).unwrap();
  }

  if dispersed > 0
  {
    println!("flip, {dispersed} dispersed copies:");
    let mut successes = 0;
    for trajectory in 0..dispersed
    {
      let mut flight = mission.start_flip(Some(trajectory));
      let status = mission.fly_flip(&mut flight, &mut NoRecorder, usize::MAX);
      let result = mission.flip_result(&flight);
      successes += u32::from(result.success);
      println!("  {trajectory:3} {:?} ok {} error {:.3} deg rate {:.3} deg/s gimbal {:.2} deg {:.1} deg/s slosh {:.3} m held {:.2} s",
        status, result.success, result.attitude_error.to_degrees(),
        result.angular_rate.to_degrees(),
        result.monitor.gimbal_angle.to_degrees(),
        result.monitor.gimbal_rate.to_degrees(),
        result.monitor.slosh_displacement, result.summary.slosh_held_time);
    }
    println!("  {successes} of {dispersed} succeeded");
    println!("landing, {dispersed} dispersed copies:");
    let mut successes = 0;
    for trajectory in 0..dispersed
    {
      let mut flight = mission.start_landing(Some(trajectory));
      let status =
        mission.fly_landing(&mut flight, &mut NoRecorder, usize::MAX);
      let result = mission.landing_result(&flight);
      successes += u32::from(result.success);
      println!("  {trajectory:3} {:?} ok {} miss {:.2} m (announced {:.2}) w {:.2} u {:.2} m/s tilt {:.2} deg rate {:.2} deg/s left {:.0} kg cut {} dry {} t {:.1}",
        status, result.success, result.position_error, result.announced_miss,
        result.descent_speed, result.sideways_speed, result.tilt.to_degrees(),
        result.angular_rate.to_degrees(), result.propellant_left,
        result.cut_off, result.ran_dry, result.duration);
      let _ = PhaseStatus::Ended;
    }
    println!("  {successes} of {dispersed} succeeded");
  }
}

fn flip_dispersions() -> StartDispersions<f64>
{
  StartDispersions
  {
    position: [0.0, 0.0, 1000.0],
    velocity: [20.0, 20.0, 20.0],
    attitude: 0.035,
    angular_velocity: 0.0087,
    slosh_displacement: 0.1,
    density: 0.1,
    thrust: 0.02,
    specific_impulse: 0.005,
    dry_mass: 0.03,
    aerodynamic_force: 0.1,
    crossflow_drag: 0.2,
    propellant: 0.05,
    ..StartDispersions::none()
  }
}

fn landing_dispersions() -> StartDispersions<f64>
{
  StartDispersions
  {
    position: [10.0, 10.0, 100.0],
    velocity: [1.0, 1.0, 20.0],
    attitude: 0.0175,
    angular_velocity: 0.0087,
    slosh_displacement: 0.05,
    density: 0.03,
    thrust: 0.02,
    specific_impulse: 0.005,
    dry_mass: 0.03,
    aerodynamic_force: 0.1,
    crossflow_drag: 0.2,
    propellant: 0.05,
    ..StartDispersions::none()
  }
}
