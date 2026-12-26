use cosmos_atmosphere::earth::us_standard_atmosphere_1976;
use cosmos_flight::simulation::mass_properties;
use cosmos_flight::starship::aerodynamic_shape::ship_aerodynamics;
use cosmos_flight::starship::vehicle::Starship;
use cosmos_flight::scenarios::ship_entry::*;
fn main()
{
  let data = Starship::<f64>::version_3().unwrap();
  let shaped = data.ship_alone(false).unwrap();
  let v = &shaped.vehicle;
  let mut p = v.dry_tanks();
  p[2] = data.ship_tanks.oxygen_header.propellant_mass; p[3] = data.ship_tanks.methane_header.propellant_mass;
  let mi = mass_properties(v, 1.0, &p).integrals;
  let c = mi.first_moment.map(|x| x / mi.mass);
  let d2 = c.iter().map(|x| x*x).sum::<f64>();
  let inertia = [0,1,2].map(|i| mi.inertia[i][i] - mi.mass*(d2 - c[i]*c[i]));
  println!("m {} c {:?} I {:?}", mi.mass, c, inertia);
  let parts = ship_aerodynamics(&data.ship, &data.unpublished).unwrap();
  let atm = us_standard_atmosphere_1976::<f64>();
  let r = f64::to_radians;
  for (mach, h) in [(0.3,2.0e3),(0.4,6.0e3),(0.5,10.0e3),(0.7,14.0e3),(0.9,17.0e3),(1.1,19.5e3),(1.5,23.0e3),(2.5,28.0e3),(4.0,35.0e3),(8.0,45.0e3),(20.0,65.0e3),(26.0,78.0e3)]
  {
    let air = atm.state_at_altitude(h); let speed = mach * air.speed_of_sound;
    print!("M{mach:5.1} q{:6.0} |", 0.5*air.density*speed*speed);
    for a in [55.0, 60.0,65.0,70.0,75.0,80.0,85.0,90.0,95.0] {
      match trimmed_ship(&parts, &c, &air, speed, r(a), r(80.0)) {
        Some(t) => { let u = flap_authority(&parts, &c, &inertia, &air, speed, &t, r(80.0));
          print!(" {a:3.0}:{:4.1} {:5.3}/{:5.3} y{:5.3} r{:4.2} L/D{:5.2}|", t.forward_deflection.to_degrees(), u.pitch_up, u.pitch_down, u.yaw, u.roll, t.lift_area/t.drag_area) }
        None => print!(" {a:3.0}: none |") } }
    println!();
  }
}
