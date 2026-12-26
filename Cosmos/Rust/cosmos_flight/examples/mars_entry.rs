//! Flies Starship from the edge of the air of Mars to the ground and prints
//! events and peaks.
use cosmos_flight::scenarios::mars_entry::*;
use cosmos_flight::simulation::TimeHistory;
use cosmos_numerical::linear_algebra::fixed_size::norm;
use cosmos_flight::guidance::attitude_reference::bank_angle;

fn main()
{
  let mut configuration = MarsEntryConfiguration::<f64>::nominal(); if let Ok(v) = std::env::var("FINAL") { configuration.interface.final_range = v.parse::<f64>().unwrap() * 1e3; }
  let started = std::time::Instant::now();
  let mission = MarsEntryMission::nominal(&configuration).unwrap();
  println!("built in {:.2} s", started.elapsed().as_secs_f64());
  let plan = &mission.plan;
  println!("steps per period {}", plan.entry_settings.steps_per_period);
  for mach in [1.2, 1.6, 2.0, 3.0, 4.0, 6.0, 10.0, 40.0]
  {
    let (l, d) = (plan.entry_vehicle.lift_and_drag.lift(mach), plan.entry_vehicle.lift_and_drag.drag(mach));
    println!("Mach {mach}: 1/beta {d:.5} m2/kg  L/D {:.3}", l / d);
  }
  println!("flap authority {:?} rad/s2 per Pa", plan.flap_authority);
  let corridor = plan.entry_corridor(-0.05, -0.45, 1.0e-4);
  println!("corridor {:.2} to {:.2} deg", corridor.shallowest.to_degrees(), corridor.steepest.to_degrees());
  {
    use cosmos_flight::guidance::descent::entry_prediction::{predict_entry, EntryProtection};
    let g = &plan.entry_guidance;
    let protection = EntryProtection { limits: g.limits, floor_altitude: g.bounds.floor_altitude, limit_time: g.limit_time, greatest_lift_fraction: g.least_bank_angle.cos() };
    for degrees in [-11.8f64, -12.0, -12.2, -12.4, -12.6, -12.8]
    {
      let angle = degrees.to_radians();
      let p = plan.interface_position;
      let v0 = plan.interface_velocity;
      let up = p.map(|x| x / norm(&p));
      let vu: f64 = (0..3).map(|i| v0[i] * up[i]).sum();
      let level: [f64; 3] = core::array::from_fn(|i| v0[i] - vu * up[i]);
      let ln = norm(&level);
      let v: [f64; 3] = core::array::from_fn(|i| 7500.0 * (angle.cos() * level[i] / ln + angle.sin() * up[i]));
      for x in [-0.857, -0.8, -0.7, -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0]
      {
        let r = predict_entry(&plan.environment.planet, &plan.expected_atmosphere, &plan.entry_vehicle, &g.bounds, &protection, &p, &v, x);
        let c: f64 = (0..3).map(|i| p[i] * r.position[i]).sum::<f64>() / (norm(&p) * norm(&r.position));
        println!("fpa {degrees} x {x:6.3}: {:?} range {:7.0} km  t {:5.0} s  g {:.2} q {:.0} flux {:.0} kW/m2 load {:.0} MJ/m2",
          r.end, c.acos() * 3389.5, r.duration, r.peak_load_factor, r.peak_dynamic_pressure, r.peak_heat_flux / 1e3, r.heat_load / 1e6);
      }
    }
  }
  if std::env::args().any(|a| a == "table") { return; }
  let start = std::env::args().nth(1).and_then(|a| a.parse::<f64>().ok()).unwrap_or(0.0);
  if std::env::args().any(|a| a == "glide")
  {
    use cosmos_flight::guidance::descent::landing_burn::{predict_landing_burn, LandingBurn};
    use cosmos_flight::guidance::descent::landing_site::relative_state;
    let mut plan = mission.plan;
    plan.ignition_margin = -1.0e9;
    let mut flight = plan.start(&mission.vehicle);
    let mut history = TimeHistory::new(100);
    let status = fly_mars_entry(&mission.vehicle, &plan, &mut flight, &mut history, 40000);
    println!("glide status {status:?}");
    for sample in &history.samples
    {
      let n = &sample.navigation;
      if n.time < 380.0 { continue; }
      let relative = relative_state(&plan.environment.planet, &plan.site, n);
      let w = -(0..3).map(|i| relative.velocity[i] * relative.up[i]).sum::<f64>();
      print!("t {:6.1} h {:7.0} V {:6.1} w {:6.1} bank {:6.1}:", n.time, relative.height, norm(&n.air_relative_velocity), w,
        bank_angle(&n.quaternion, &n.air_relative_velocity, &n.position).to_degrees());
      for count in 1..=3
      {
        let mut burns = [false; 40];
        for b in burns.iter_mut().take(count) { *b = true; }
        let engines = mission.vehicle.engine_capability(&burns).unwrap();
        for throttle in [0.7, 0.9]
        {
          let burn = LandingBurn { first_engines: engines, second_engines: engines, switch_speed: 0.0, first_throttle: throttle, second_throttle: throttle,
            turn_throttle: engines.minimum_throttle, ..plan.burn };
          let p = predict_landing_burn(&burn, &plan.environment.planet, &plan.expected_atmosphere, &plan.site, n);
          if p.stops { print!(" {count}@{throttle}: {:6.0} m {:4.1} s {:4.1} t {:5.0} m |", p.stop_height, p.duration, p.propellant / 1e3, norm(&p.displacement)); }
          else { print!(" {count}@{throttle}: no |"); }
        }
      }
      println!();
    }
    return;
  }
  let mut flight = mission.start();
  let mut history = TimeHistory::new(if std::env::args().any(|a| a == "end") { 25 } else if start > 0.0 { 100 } else { 500 });
  let started = std::time::Instant::now();
  let status = fly_mars_entry(&mission.vehicle, plan, &mut flight, &mut history, usize::MAX);
  println!("status {status:?} in {:.2} s wall", started.elapsed().as_secs_f64());
  for sample in &history.samples
  {
    if sample.navigation.time < start { continue; }
    let n = &sample.navigation;
    let f = norm(&sample.specific_force) / 9.80665;
    let tilt_of = |q: &[f64; 4]| {
      let r = cosmos_numerical::linear_algebra::fixed_size::rotation_matrix(q);
      let up = n.position.map(|x| x / norm(&n.position));
      (r[0][0] * up[0] + r[1][0] * up[1] + r[2][0] * up[2]).min(1.0).acos().to_degrees()
    };
    if std::env::args().any(|a| a == "end")
    {
      println!("t {:7.2} h {:8.1} V {:6.1} tilt {:5.1} asked {:5.1} thr {:.2} {:.2} gim {:5.1} {:5.1} rate {:5.2} {:5.2} {:5.2} defl {:4.0} {:4.0} {:4.0} {:4.0} m {:7.0}",
        n.time, n.altitude, norm(&n.air_relative_velocity), tilt_of(&n.quaternion), tilt_of(&sample.command.attitude.quaternion),
        sample.command.throttle[0], sample.command.throttle[1], sample.state.gimbal[0].pitch.to_degrees(), sample.state.gimbal[0].yaw.to_degrees(),
        n.angular_velocity[0], n.angular_velocity[1], n.angular_velocity[2],
        sample.state.deflection[0].to_degrees(), sample.state.deflection[1].to_degrees(), sample.state.deflection[2].to_degrees(), sample.state.deflection[3].to_degrees(), sample.mass);
      continue;
    }
    let bank = bank_angle(&n.quaternion, &n.air_relative_velocity, &n.position).to_degrees();
    let asked = bank_angle(&sample.command.attitude.quaternion, &n.air_relative_velocity, &n.position).to_degrees();
    println!("t {:7.1} h {:8.0} V {:7.1} M {:5.2} q {:7.1} aoa {:6.1} beta {:6.1} bank {:6.1} asked {:6.1} g {:5.2} m {:8.0} defl {:5.1} {:5.1} {:5.1} {:5.1} thr {:.2} gim {:5.1} {:5.1} bm {:.2e}",
      n.time, n.altitude, norm(&n.air_relative_velocity), n.mach, n.dynamic_pressure,
      sample.aerodynamic_angles.angle_of_attack.to_degrees(), sample.aerodynamic_angles.sideslip.to_degrees(), bank, asked, f, sample.mass,
      sample.state.deflection[0].to_degrees(), sample.state.deflection[1].to_degrees(),
      sample.state.deflection[2].to_degrees(), sample.state.deflection[3].to_degrees(),
      sample.command.throttle[0], sample.state.gimbal[0].pitch.to_degrees(), sample.state.gimbal[0].yaw.to_degrees(), sample.bending_moment);
  }
  let record = &flight.memory.record;
  for (name, e) in [("flaps", record.flaps_take_over), ("fall", record.fall_begins), ("ignition", record.ignition), ("turned", record.turned), ("switch", record.engine_switch)]
  {
    println!("EVENT {name}: t {:.1} h {:.0} V {:.1} M {:.2} m {:.0} ahead {:.0} right {:.0}", e.time, e.altitude, e.airspeed, e.mach, e.mass, e.site_ahead, e.site_right);
  }
  println!("{record:#?}");
  println!("{:#?}", flight.summary);
  println!("{:#?}", plan.touchdown(&mission.vehicle, &flight));
}
