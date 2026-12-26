// Temporary.
use cosmos_flight::scenarios::mars_entry::*;
use cosmos_flight::simulation::NoRecorder;
fn main()
{
  let arg = |name: &str, or: f64| std::env::args().find_map(|a| a.strip_prefix(&format!("{name}=")).map(|v| v.parse::<f64>().unwrap())).unwrap_or(or);
  let mut c = MarsEntryConfiguration::<f64>::nominal();
  c.interface.range = arg("range", c.interface.range / 1e3) * 1e3;
  c.interface.final_range = arg("final", c.interface.final_range / 1e3) * 1e3;
  c.interface.flight_path_angle = arg("fpa", c.interface.flight_path_angle.to_degrees()).to_radians();
  c.interface.cross_range = arg("cross", c.interface.cross_range / 1e3) * 1e3;
  c.target.elevation = arg("elevation", c.target.elevation);
  c.dust = arg("dust", c.dust);
  c.expected_dust = arg("expected", c.dust);
  c.solar_longitude = arg("ls", 0.0).to_radians();
  c.loading.main_propellant = arg("main", c.loading.main_propellant / 1e3) * 1e3;
  c.loading.first_engines = arg("e1", 3.0) as usize; c.loading.second_engines = arg("e2", 1.0) as usize;
  c.steps_per_period = arg("steps", 0.0) as usize;
  let m = match MarsEntryMission::nominal(&c) { Ok(m) => m, Err(e) => { println!("{e:?}"); return; } };
  let mut f = m.start();
  let status = fly_mars_entry(&m.vehicle, &m.plan, &mut f, &mut NoRecorder, usize::MAX);
  let r = &f.memory.record;
  let t = m.plan.touchdown(&m.vehicle, &f);
  let s = &f.summary;
  for (name, e) in [("flaps", r.flaps_take_over), ("fall", r.fall_begins), ("ignition", r.ignition), ("turned", r.turned), ("switch", r.engine_switch)]
  { println!("  {name:8} t {:.1} h {:.0} V {:.1} M {:.2} m {:.0} ahead {:.0} right {:.0}", e.time, e.altitude, e.airspeed, e.mach, e.mass, e.site_ahead, e.site_right); }
  println!("  {status:?} t {:.1} miss {:.0} aim {:.1} w {:.2} u {:.2} tilt {:.1} deg rate {:.3} used {:.0} left {:.0} natural {:.0}", t.time, t.miss, t.aim_miss, t.descent_speed, t.sideways_speed, t.tilt.to_degrees(), t.angular_rate, s.propellant_used, t.propellant_left, r.natural_miss);
  println!("  q {:.0} lat {:.1} ax {:.1} flux {:.0} load {:.1} M {:.2e} gimbal {:.1} rate {:.1} slosh {:.2} atterr {:.2}@{:.0} rev {} limits {:.0} over {:.1} under {:.1}", s.dynamic_pressure.value, s.lateral_specific_force.value, s.axial_specific_force.value, r.heat_flux.value/1e3, r.heat_load/1e6, s.bending_moment.value, r.gimbal_angle.value.to_degrees(), r.gimbal_rate.value.to_degrees(), r.slosh_amplitude.value, r.attitude_error.value, r.attitude_error.time, r.bank_reversals, r.held_by_limits_time, r.above_greatest_thrust_time, r.below_least_thrust_time);
}
