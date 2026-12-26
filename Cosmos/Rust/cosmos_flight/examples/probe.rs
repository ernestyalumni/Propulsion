// Temporary probe: trim of the entering ship. Not part of the library.
use cosmos_aerodynamics::environment::AerodynamicEnvironment;
use cosmos_atmosphere::earth::us_standard_atmosphere_1976;
use cosmos_flight::simulation::mass_properties;
use cosmos_flight::starship::aerodynamic_shape::{rigid_load, ship_aerodynamics};
use cosmos_flight::starship::vehicle::Starship;

fn main()
{
  let data = Starship::<f64>::version_3().unwrap();
  let shaped = data.ship_alone(false).unwrap();
  let vehicle = &shaped.vehicle;
  let mut propellant = vehicle.dry_tanks();
  propellant[2] = data.ship_tanks.oxygen_header.propellant_mass;
  propellant[3] = data.ship_tanks.methane_header.propellant_mass;
  let mass = mass_properties(vehicle, 1.0, &propellant);
  let m = mass.integrals.mass;
  let c = mass.integrals.first_moment.map(|x| x / m);
  println!("mass {m:.0} kg centre {c:?} headers {} {}", propellant[2], propellant[3]);
  let dry = mass_properties(vehicle, 1.0, &vehicle.dry_tanks());
  let md = dry.integrals.mass;
  println!("dry mass {md:.0} centre {:?}", dry.integrals.first_moment.map(|x| x / md));
  println!("inertia {:?}", mass.integrals.inertia);
  let parts = ship_aerodynamics(&data.ship, &data.unpublished).unwrap();
  let atmosphere = us_standard_atmosphere_1976::<f64>();
  let cases = [(120.0e3, 7600.0), (90.0e3, 7600.0), (75.0e3, 7400.0), (65.0e3, 6000.0), (55.0e3, 4500.0),
    (45.0e3, 2500.0), (35.0e3, 1200.0), (28.0e3, 700.0), (24.0e3, 450.0), (20.0e3, 330.0),
    (17.0e3, 250.0), (12.0e3, 150.0), (5.0e3, 100.0), (1.0e3, 85.0)];
  for center in [c, [c[0] - 1.0, c[1], c[2]]]
  {
    println!("centre {center:?}");
    for (altitude, speed) in cases
    {
      let air = atmosphere.state_at_altitude(altitude);
      let mach = speed / air.speed_of_sound;
      let q = 0.5 * air.density * speed * speed;
      let environment = AerodynamicEnvironment::new(air, 1200.0).unwrap();
      print!("h {:5.0} km V {speed:5.0} M {mach:5.2} q {q:8.1} |", altitude / 1e3);
      for alpha_deg in [50.0, 60.0, 70.0, 80.0, 90.0, 100.0]
      {
        let alpha = f64::to_radians(alpha_deg);
        let velocity = [speed * alpha.cos(), 0.0, speed * alpha.sin()];
        let moment = |forward: f64| {
          let aft = 80.0 - forward;
          let d = [forward, forward, aft, aft].map(f64::to_radians);
          let load = rigid_load(&parts, &velocity, &d, &environment);
          (load.about(&center.map(|x| -x)).moment[1], load)
        };
        let (m0, _) = moment(0.0);
        let (m80, _) = moment(80.0);
        if m0 * m80 > 0.0
        {
          print!(" a{alpha_deg:3.0}: none({:+.1e},{:+.1e})", m0, m80);
          continue;
        }
        let (mut lo, mut hi) = (0.0, 80.0);
        for _ in 0..50
        {
          let mid = 0.5 * (lo + hi);
          if moment(mid).0 * m0 > 0.0 { lo = mid } else { hi = mid }
        }
        let forward = 0.5 * (lo + hi);
        let (_, load) = moment(forward);
        // lift and drag: force in body; velocity dir
        let (ca, sa) = (alpha.cos(), alpha.sin());
        let drag = -(load.force[0] * ca + load.force[2] * sa);
        let lift = load.force[0] * sa - load.force[2] * ca;
        print!(" a{alpha_deg:3.0}: f{forward:4.1} CdA {:5.0} L/D {:5.2}", drag / q, lift / drag);
      }
      println!();
    }
  }
}
