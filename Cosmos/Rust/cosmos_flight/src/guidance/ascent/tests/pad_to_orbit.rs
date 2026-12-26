//! One whole flight: two stages, one launch azimuth, all laws in turn.

use super::point_mass::{position, state, velocity, Climb, PointMass, State};
use super::{angle_between, assert_near, site, DEGREE};
use crate::guidance::ascent::{
  launch_azimuths, orbit_insertion, AscentMemory, AscentProgram,
  InsertionMemory, InsertionSettings, InsertionTarget, LaunchAzimuths,
  LoadLimits, PitchProgram,
};
use crate::guidance::engine_capability::EngineCapability;
use cosmos_atmosphere::earth::us_standard_atmosphere_1976;
use cosmos_atmosphere::planet::{surface_frame_velocity, Planet};
use cosmos_numerical::linear_algebra::fixed_size::{cross, dot, norm, Vector3};

/// kg: at lift-off, of the ship and of the booster at staging.
const LIFT_OFF: f64 = 5.0e6;
const SHIP: f64 = 1.45e6;
const BOOSTER: f64 = 5.0e5;
/// rad
const INCLINATION: f64 = 30.0 * DEGREE;
/// m/s^2 and m/s, of the ship.
const LARGEST_ACCELERATION: f64 = 35.0;
const EXHAUST_VELOCITY: f64 = 3560.0;

fn vehicle(engines: EngineCapability<f64>) -> PointMass
{
  let air = us_standard_atmosphere_1976::<f64>();
  PointMass
  {
    planet: Planet::earth(),
    engines,
    // A cylinder of 9 m with a drag coefficient of 0.5.
    drag_area: 0.5 * 63.6,
    air: Box::new(move |altitude|
    {
      let now = air.state_at_altitude(altitude);
      (now.density, now.pressure)
    }),
  }
}

/// Flies the booster until staging. Returns the time in s and the state there.
fn first_stage(pad: &Vector3<f64>, relative_azimuth: f64) -> (f64, State)
{
  let booster =
    vehicle(EngineCapability::new(8.5e7, 44.0, 2.5e4, 0.4, 1.0).unwrap());
  let mut climb = Climb
  {
    vehicle: &booster,
    program: AscentProgram::new(
      relative_azimuth, 60.0, 1.0 * DEGREE,
      PitchProgram::GravityTurn { kick_angle: 5.0 * DEGREE },
      LoadLimits::new(3.5e4, 5.0e3, 30.0, 0.05).unwrap()).unwrap(),
    state: state(
      pad, &surface_frame_velocity(&booster.planet, pad), LIFT_OFF),
    time: 0.0,
    memory: AscentMemory::on_the_pad(0.0),
  };
  climb.run(0.1, 2, |navigation, _, _|
  {
    assert!(navigation.dynamic_pressure < 3.5e4);
    navigation.mass <= SHIP + BOOSTER
  });
  (climb.time, climb.state)
}

/// Flies the ship until the cut-off and returns the state there.
fn second_stage(start: f64, state: &State, target: &InsertionTarget<f64>)
  -> State
{
  let ship = vehicle(EngineCapability::new(
    1.47e7, 12.0, 1.47e7 / EXHAUST_VELOCITY, 0.4, 1.0).unwrap());
  let settings = InsertionSettings::new(
    LARGEST_ACCELERATION, 2.0 * DEGREE, 10.0, 24, 2).unwrap();
  let mut state = *state;
  let mut time = start;
  let mut memory = InsertionMemory::start();
  for _ in 0..1000
  {
    let (command, next) = orbit_insertion(
      target, &settings, &ship.engines, &ship.planet,
      &ship.navigation(time, &state), &memory);
    memory = next;
    if !command.engine_on
    {
      return state;
    }
    let step = command.time_to_go.min(1.0);
    state = ship.advance(
      &state, step, 10, command.throttle, &command.direction,
      &command.direction_rate);
    time += step;
  }
  panic!("the burn does not end");
}

/// From a pad at 26 degrees north to a circular orbit 200 km high and inclined
/// by 30 degrees, on either azimuth. The orbit is that through the pad at
/// lift-off, or that through the vehicle at staging. The second one costs less,
/// because the ground carries the vehicle across the first one, section 3.
#[test]
fn a_flight_from_the_pad_ends_in_the_orbit()
{
  let planet = Planet::<f64>::earth();
  let radius = planet.equatorial_radius + 2.0e5;
  let speed = (planet.gravitational_parameter / radius).sqrt();
  let planes = |r: &Vector3<f64>| -> LaunchAzimuths<f64>
  {
    let azimuths = launch_azimuths(&planet, r, speed, INCLINATION);
    assert_eq!(azimuths.count, 2);
    azimuths
  };
  let pad = site(&planet, 26.0, -97.0);
  let through_pad = planes(&pad);
  for k in 0..2
  {
    let azimuth = through_pad.solutions[k];
    let (time, mut start) = first_stage(&pad, azimuth.relative_azimuth);
    start[6] = SHIP;
    let (r, v) = (position(&start), velocity(&start));
    println!("staging at {time:.1} s, {:.1} km, {:.0} m/s, {:.1} deg above the horizontal",
      1.0e-3 * (norm(&r) - norm(&pad)), norm(&v),
      90.0 - angle_between(&v, &r) / DEGREE);

    // The ground moves across the plane at `Omega r cos(latitude) cos(azimuth)`.
    let drift = dot(&r, &azimuth.orbit_normal);
    let across =
      dot(&surface_frame_velocity(&planet, &pad), &azimuth.orbit_normal);
    println!("{:.1} km beside the plane, ground {across:.1} m/s across", 1.0e-3 * drift);
    assert!(drift / (across * time) > 0.85 && drift / (across * time) < 1.0);

    let mut left = Vec::new();
    for normal in [
      azimuth.orbit_normal, planes(&r).solutions[k].orbit_normal,
    ]
    {
      let target =
        InsertionTarget::at_apsis(&planet, radius, radius, &normal).unwrap();
      let end = second_stage(time, &start, &target);
      let (r, v) = (position(&end), velocity(&end));
      let momentum = cross(&r, &v);
      let inclination = (momentum[2] / norm(&momentum)).acos();
      println!("cut-off with {:.2} t, {:.2} m, {:.2e} m/s, {:.2e} deg",
        1.0e-3 * end[6], norm(&r) - radius, norm(&v) - speed,
        (inclination - INCLINATION) / DEGREE);
      // The last period at the limit: a held throttle, falling mass, section 9.4.
      let gained = LARGEST_ACCELERATION.powi(2) / (2.0 * EXHAUST_VELOCITY);
      assert_near(norm(&r), radius, 5.0, "radius");
      assert_near(norm(&v), speed, gained, "speed");
      assert_near(dot(&r, &v) / (norm(&r) * norm(&v)), 0.0, 1.0e-5, "angle");
      assert_near(inclination, INCLINATION, 1.0e-6, "inclination");
      assert!(angle_between(&momentum, &normal) < 1.0e-6, "plane");
      left.push(end[6]);
    }
    println!("{:.0} kg more", left[1] - left[0]);
    assert!(left[1] > left[0]);
  }
}
