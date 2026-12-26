//! Scratch probe, not committed.
use cosmos_flight::scenarios::mars_ascent::*;
use cosmos_flight::simulation::NoRecorder;
fn main()
{
  let (starship, shaped) = mars_ascent_ship::<f64>(50.0e3).unwrap();
  let vehicle = &shaped.vehicle;
  let nominal = nominal_configuration(&starship, vehicle).unwrap();
  let a: Vec<f64> = std::env::args().skip(1).map(|x| x.parse().unwrap()).collect();
  // kick hand freeze v0 per case
  let results: Vec<String> = std::thread::scope(|scope| {
    let h: Vec<_> = a.chunks(4).map(|c| { let c = c.to_vec(); scope.spawn(move || {
      let mut line = format!("kick {:4} hand {:4} freeze {:4} per {:3}:", c[0], c[1], c[2], c[3]);
      for f in [1.0, 1.02, 0.98] {
        let mut k = nominal;
        k.shape.kick_angle = c[0].to_radians();
        k.shape.handover_altitude = c[1] * 1e3;
        k.insertion.freeze_time = c[2];
        k.solution_periods = c[3] as u32;
        k.dispersions.thrust = f;
        let m = plan_mars_ascent(vehicle, &k).unwrap();
        let mut fl = mars_ascent_on_the_pad(vehicle, &m);
        fly_mars_ascent(vehicle, &m, &mut fl, &mut NoRecorder, usize::MAX);
        let r = mars_ascent_result(vehicle, &m, &fl);
        line += &format!(" | dr {:7.1} dv {:6.2} path {:7.4} mar {:6.1} att {:4.1} q {:4.0} gim {:4.1} st {:4.0} slope {:5.2}", r.radius_error, r.speed_error,
          r.flight_path_error.to_degrees(), r.velocity_margin, fl.record.attitude_error.value.to_degrees(), fl.summary.dynamic_pressure.value, fl.record.gimbal_angle.value.to_degrees(), fl.record.budget.steering_loss,
          fl.memory.insertion.steering.slope.iter().map(|x| x*x).sum::<f64>().sqrt().to_degrees());
      }
      line
    })}).collect();
    h.into_iter().map(|h| h.join().unwrap()).collect()
  });
  for r in results { println!("{r}"); }
}
