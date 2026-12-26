// Temporary probe: the entry predicted as a point mass. Not part of the library.
use cosmos_atmosphere::earth::us_standard_atmosphere_1976;
use cosmos_atmosphere::planet::{east_north_up, position_from_geodetic, GeodeticPosition, Planet};
use cosmos_flight::guidance::descent::entry_corridor::{heat_flux_coefficient, EntryLimits, AIR_HEAT_TRANSFER_COEFFICIENT};
use cosmos_flight::guidance::descent::entry_prediction::{predict_entry, EntryBounds, EntryProtection, EntryVehicle};
use cosmos_flight::guidance::descent::lift_and_drag::LiftAndDrag;
use cosmos_numerical::linear_algebra::fixed_size::*;

fn main()
{
  let args: Vec<String> = std::env::args().collect();
  let load: f64 = args.get(1).map_or(4.0, |s| s.parse().unwrap());
  let gamma_deg: f64 = args.get(2).map_or(-0.9, |s| s.parse().unwrap());
  let speed: f64 = args.get(3).map_or(7856.0, |s| s.parse().unwrap());
  let planet = Planet::<f64>::earth();
  let atmosphere = us_standard_atmosphere_1976::<f64>();
  let machs = [2.33, 3.89, 7.67, 13.9, 19.6, 25.57];
  let lifts = [0.0014876, 0.0012659, 0.0011371, 0.0011391, 0.0011323, 0.0011155];
  let drags = [0.0030002, 0.0026331, 0.0024157, 0.0024111, 0.0024187, 0.0024423];
  let radius = 13.2;
  let k = heat_flux_coefficient(AIR_HEAT_TRANSFER_COEFFICIENT);
  let vehicle = EntryVehicle::<f64, 8>::new(LiftAndDrag::new(&machs, &lifts, &drags).unwrap(), radius, k).unwrap();
  let bounds = EntryBounds::new(700.0, 1.5e4, 1.3e5).unwrap();
  let protection = EntryProtection { limits: EntryLimits::new(2.0e4, load, 8.0e5, radius, k).unwrap(), floor_altitude: 1.5e4, limit_time: 20.0, greatest_lift_fraction: 0.98 };
  let place = GeodeticPosition { latitude: 0.05, longitude: -2.58, altitude: 120.0e3 };
  let position = position_from_geodetic(&planet, &place);
  let frame = east_north_up(&place);
  let gamma = gamma_deg.to_radians();
  let heading = 73.0_f64.to_radians();
  let velocity = transpose_vector_product(&frame, &[speed * gamma.cos() * heading.sin(), speed * gamma.cos() * heading.cos(), speed * gamma.sin()]);
  for fraction in [-0.5, 0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.98]
  {
    let p = predict_entry(&planet, &atmosphere, &vehicle, &bounds, &protection, &position, &velocity, fraction);
    let carried = [position[0], position[1], position[2]];
    let angle = norm(&cross(&carried, &p.position)).atan2(dot(&carried, &p.position));
    println!("cos {fraction:5.2}: {:?} t {:6.0} s range {:7.0} km (inertial angle) q {:6.0} Pa load {:4.2} g flux {:6.0} W/m2 heat {:.3e} J/m2",
      p.end, p.duration, angle * 6.378e3, p.peak_dynamic_pressure, p.peak_load_factor, p.peak_heat_flux, p.heat_load);
  }
}
