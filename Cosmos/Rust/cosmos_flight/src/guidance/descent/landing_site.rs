//! Where the vehicle is, seen from a landing site that turns with its planet.

use crate::guidance::navigation_state::NavigationState;
use cosmos_atmosphere::planet::{
  east_north_up, gravitational_acceleration, position_from_geodetic,
  surface_frame_velocity, GeodeticPosition, Planet};
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, dot, norm, norm_squared, subtract, Vector3};

/// A place on the ground, in planet-fixed components. The planet-fixed frame
/// coincides with the inertial frame at time zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandingSite<T: RealField>
{
  /// m, from the centre of the planet.
  pub position: Vector3<T>,
  /// The outward unit normal of the ellipsoid.
  pub up: Vector3<T>,
}

impl<T: RealField> LandingSite<T>
{
  /// From geodetic latitude and longitude in rad and altitude in m, on the
  /// ellipsoid of `planet`.
  pub fn new(planet: &Planet<T>, geodetic: &GeodeticPosition<T>) -> Self
  {
    Self {
      position: position_from_geodetic(planet, geodetic),
      up: east_north_up(geodetic)[2],
    }
  }
}

/// A landing site at one instant, inertial components.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SiteMotion<T: RealField>
{
  /// m
  pub position: Vector3<T>,
  /// m/s
  pub velocity: Vector3<T>,
  /// m/s^2, toward the spin axis.
  pub acceleration: Vector3<T>,
  /// Unit vector.
  pub up: Vector3<T>,
}

/// A vector turned about the spin axis by an angle in rad.
pub fn turned_about_spin_axis<T: RealField>(
  vector: &Vector3<T>,
  angle: T) -> Vector3<T>
{
  let (sine, cosine) = (angle.sine(), angle.cosine());
  [
    cosine * vector[0] - sine * vector[1],
    sine * vector[0] + cosine * vector[1],
    vector[2],
  ]
}

/// The site `time` seconds after the start of the mission.
pub fn site_motion<T: RealField>(
  planet: &Planet<T>,
  site: &LandingSite<T>,
  time: T) -> SiteMotion<T>
{
  let angle = planet.rotation_rate * time;
  let position = turned_about_spin_axis(&site.position, angle);
  let velocity = surface_frame_velocity(planet, &position);
  SiteMotion {
    position,
    velocity,
    // Omega x (Omega x r), the same operation applied twice.
    acceleration: surface_frame_velocity(planet, &velocity),
    up: turned_about_spin_axis(&site.up, angle),
  }
}

/// The vehicle seen from the site, in axes that move with it and do not
/// rotate: section 2.1 of the note.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RelativeState<T: RealField>
{
  /// m, from the site to the vehicle, inertial components.
  pub position: Vector3<T>,
  /// m/s, over the ground under the vehicle, inertial components: equation
  /// (2.3). Its vertical part is the rate of the height.
  pub velocity: Vector3<T>,
  /// The vertical of the site, a unit vector.
  pub up: Vector3<T>,
  /// m/s^2, what an unpowered vehicle does without air: gravitation less the
  /// acceleration of the site, equation (2.2).
  pub gravity: Vector3<T>,
  /// m above the site, equation (2.4).
  pub height: T,
}

/// m above the sphere that touches the horizontal plane of a site: equation
/// (2.4). `position` is relative to the site in m, `up` its unit normal and
/// `radius` its distance from the centre of the planet in m.
pub fn height_above_site<T: RealField>(
  position: &Vector3<T>,
  up: &Vector3<T>,
  radius: T) -> T
{
  let two = T::from_f64(2.0);
  let vertical = dot(position, up);
  let square = norm_squared(position);
  let sideways_square = (square - vertical * vertical).maximum(T::zero());
  let above = radius + vertical;
  (two * radius * vertical + square)
    / ((above * above + sideways_square).square_root() + radius)
}

/// The vehicle relative to a site at the time of the navigation state.
pub fn relative_state<T: RealField>(
  planet: &Planet<T>,
  site: &LandingSite<T>,
  navigation: &NavigationState<T>) -> RelativeState<T>
{
  let motion = site_motion(planet, site, navigation.time);
  let position = subtract(&navigation.position, &motion.position);
  RelativeState {
    position,
    velocity: subtract(
      &navigation.velocity,
      &surface_frame_velocity(planet, &navigation.position)),
    up: motion.up,
    gravity: subtract(
      &gravitational_acceleration(planet, &add(&motion.position, &position)),
      &motion.acceleration),
    height: height_above_site(&position, &motion.up, norm(&motion.position)),
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::guidance::descent::test_flight::navigation_at;
  use cosmos_numerical::linear_algebra::fixed_size::{
    add_scaled, cross, scale};
  use cosmos_numerical::ode::runge_kutta::state_vector::
    runge_kutta_4_step_state;

  const LATITUDE: f64 = 0.45;

  fn site(planet: &Planet<f64>) -> LandingSite<f64>
  {
    LandingSite::new(
      planet,
      &GeodeticPosition { latitude: LATITUDE, longitude: -1.7, altitude: 12.0 })
  }

  #[test]
  fn the_site_moves_as_its_velocity_and_acceleration_say()
  {
    let planet = Planet::<f64>::earth();
    let site = site(&planet);
    let step = 1.0;
    let (before, now, after) = (
      site_motion(&planet, &site, 999.0),
      site_motion(&planet, &site, 1000.0),
      site_motion(&planet, &site, 1001.0));
    for i in 0..3
    {
      let speed = (after.position[i] - before.position[i]) / (2.0 * step);
      assert!((speed - now.velocity[i]).abs() < 1.0e-5);
      let rate = (after.velocity[i] - before.velocity[i]) / (2.0 * step);
      assert!((rate - now.acceleration[i]).abs() < 1.0e-9);
    }
    assert!((norm(&now.up) - 1.0).abs() < 1.0e-14);
    // A sidereal day later the site is back.
    let day = 2.0 * std::f64::consts::PI / planet.rotation_rate;
    let again = site_motion(&planet, &site, 1000.0 + day);
    assert!(norm(&subtract(&again.position, &now.position)) < 1.0e-5);
  }

  #[test]
  fn the_height_is_the_distance_to_the_touching_sphere()
  {
    let radius = 3.39e6_f64;
    let up = [0.0, 0.0, 1.0];
    for (sideways, vertical) in [
      (0.0, 3000.0), (1.0e4, 0.0), (1.0e4, -14.0), (6.0e4, 9000.0), (0.0, -5.0)]
    {
      let exact =
        ((radius + vertical).powi(2) + f64::powi(sideways, 2)).sqrt() - radius;
      let height = height_above_site(&[sideways, 0.0, vertical], &up, radius);
      assert!((height - exact).abs() < 2.0e-9, "{height} {exact}");
    }
    // Section 2.3: ten kilometres away the ground of Mars is 15 m lower.
    let drop = height_above_site(&[1.0e4, 0.0, 0.0], &up, radius);
    assert!((drop - 14.75).abs() < 0.01);
    // Close to the site nothing is lost to rounding.
    assert_eq!(height_above_site(&[0.0, 0.0, 1.0e-6], &up, radius), 1.0e-6);
  }

  /// Equation (2.2): integrate the vehicle in inertial axes and compare the
  /// change of the relative velocity, in axes that turn with the planet, with
  /// the relative gravity and the Coriolis acceleration.
  #[test]
  fn an_unpowered_vehicle_accelerates_with_the_relative_gravity()
  {
    for planet in [Planet::<f64>::earth(), Planet::mars()]
    {
      let site = site(&planet);
      let time = 400.0;
      let motion = site_motion(&planet, &site, time);
      let start = [
        add_scaled(&motion.position, 3000.0, &motion.up),
        add(&motion.velocity, &[30.0, -20.0, -70.0])];
      let free_fall = |_t: f64, state: &[[f64; 3]; 2]|
        [state[1], gravitational_acceleration(&planet, &state[0])];
      let state_after = |h: f64| runge_kutta_4_step_state(
        &|t: f64, y: &[f64; 6]| {
          let d = free_fall(t, &[[y[0], y[1], y[2]], [y[3], y[4], y[5]]]);
          [d[0][0], d[0][1], d[0][2], d[1][0], d[1][1], d[1][2]]
        },
        0.0,
        &[start[0][0], start[0][1], start[0][2],
          start[1][0], start[1][1], start[1][2]],
        h);
      let relative = |h: f64| {
        let y = state_after(h);
        relative_state(
          &planet, &site,
          &navigation_at(time + h, [y[0], y[1], y[2]], [y[3], y[4], y[5]]))
      };
      let now = relative(0.0);
      // Central differences over 0.1 s: their error is some g^2 h^2 / r, 2e-8
      // m/s^2, a millionth of the centrifugal relief and the Coriolis terms.
      let half = 0.05;
      let (before, after) = (relative(-half), relative(half));
      let rate = |a: &[f64; 3], b: &[f64; 3]|
        scale(&subtract(a, b), 1.0 / (2.0 * half));
      let acceleration = rate(&after.velocity, &before.velocity);
      // In inertial axes the vector turns with the planet once, which leaves
      // one of the two parts of the Coriolis acceleration.
      let spin = [0.0, 0.0, planet.rotation_rate];
      let coriolis = cross(&spin, &now.velocity);
      // The gravity has the centrifugal part of the site, not of the vehicle.
      let height_part = cross(&spin, &cross(&spin, &now.position));
      let expected =
        subtract(&subtract(&now.gravity, &coriolis), &height_part);
      assert!(norm(&subtract(&acceleration, &expected)) < 1.0e-7);
      let velocity = subtract(
        &rate(&after.position, &before.position),
        &cross(&spin, &now.position));
      assert!(norm(&subtract(&velocity, &now.velocity)) < 1.0e-6);
      let climb = (after.height - before.height) / (2.0 * half);
      assert!((climb - dot(&now.velocity, &now.up)).abs() < 1.0e-6);
      // Straight up from the site.
      assert!((now.height - 3000.0).abs() < 1.0e-8);
      let sideways = subtract(&now.position, &scale(&now.up, 3000.0));
      assert!(norm(&sideways) < 1.0e-8);
    }
  }
}
