//! Scratch probe, not committed.
use cosmos_flight::scenarios::mars_ascent::*;
use cosmos_flight::simulation::{FlightRecorder, FlightSample};
use cosmos_numerical::linear_algebra::fixed_size::*;

struct Tail { lines: Vec<String>, from: f64, every: usize, seen: usize }
impl FlightRecorder<f64, 9> for Tail
{
  fn record(&mut self, s: &FlightSample<f64, 9>)
  {
    self.seen += 1;
    if s.state.time < self.from || self.seen % self.every != 0 { return; }
    let r = norm(&s.position);
    let vr = dot(&s.position, &s.velocity) / r;
    let rot = rotation_matrix(&s.state.motion.quaternion);
    let x = [rot[0][0], rot[1][0], rot[2][0]];
    let up = scale(&s.position, 1.0 / r);
    let pitch = dot(&x, &up).asin().to_degrees();
    let rc = rotation_matrix(&s.command.attitude.quaternion);
    let xc = [rc[0][0], rc[1][0], rc[2][0]];
    let pitch_c = dot(&xc, &up).asin().to_degrees();
    self.lines.push(format!("{:7.2} r {:10.1} vr {:8.3} v {:9.3} pitch {:8.3} cmd {:8.3} wy {:8.5} cmdw {:8.5} ax {:6.2} thr {:.3} gim {:7.3}",
      s.state.time, r - 3496190.0, vr, norm(&s.velocity), pitch, pitch_c,
      s.state.motion.angular_velocity[1].to_degrees(), s.command.attitude.angular_velocity[1].to_degrees(),
      s.specific_force[0], s.command.throttle[0], s.state.gimbal[0].pitch.to_degrees()));
  }
}

fn main()
{
  let (starship, shaped) = mars_ascent_ship::<f64>(50.0e3).unwrap();
  let vehicle = &shaped.vehicle;
  let mut c = nominal_configuration(&starship, vehicle).unwrap();
  let which: f64 = std::env::args().nth(1).map_or(1.0, |x| x.parse().unwrap());
  c.dispersions.thrust = which;
  let mission = plan_mars_ascent(vehicle, &c).unwrap();
  let mut flight = mars_ascent_on_the_pad(vehicle, &mission);
  let from: f64 = std::env::args().nth(2).map_or(240.0, |x| x.parse().unwrap());
  let every: usize = std::env::args().nth(3).map_or(25, |x| x.parse().unwrap());
  let mut tail = Tail { lines: Vec::new(), from, every, seen: 0 };
  loop
  {
    let status = fly_mars_ascent(vehicle, &mission, &mut flight, &mut tail, 25);
    if flight.vehicle.time > from && flight.phase == MarsAscentPhase::Insertion
    {
      let m = &flight.memory;
      tail.lines.push(format!("        guidance: phase {:?} tc {:.3} miss {:.2} m {:.3} m/s slope {:.5} deg/s",
        m.insertion.phase, m.insertion.cutoff_time, m.position_miss, m.velocity_miss,
        norm(&m.insertion.steering.slope).to_degrees()));
    }
    if status != MarsAscentStatus::Paused { break; }
  }
  for line in &tail.lines { println!("{line}"); }
  let r = mars_ascent_result(vehicle, &mission, &flight);
  println!("dr {:.1} dv {:.3} path {:.4}", r.radius_error, r.speed_error, r.flight_path_error.to_degrees());
}
