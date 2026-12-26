//! The fall with the belly to the wind, and how a tilt of the body steers it.
//!
//! Section 6 of `documents/derivations/EntryAndLandingGuidance.md`. The force
//! of the air on a slender body is normal to its axis, so a body that lowers
//! its nose by `theta` accelerates toward the nose with `g tan(theta)`.

use super::landing_burn::{predict_landing_burn, LandingBurn};
use super::landing_site::{relative_state, LandingSite, RelativeState};
use super::{positive, within, DescentError};
use crate::guidance::attitude_reference::{
  attitude_from_nose, closest_perpendicular};
use crate::guidance::navigation_state::NavigationState;
use cosmos_atmosphere::planet::Planet;
use cosmos_atmosphere::planetary_atmosphere::PlanetaryAtmosphere;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, add_scaled, dot, matrix_vector_product, norm, rotation_matrix, scale,
  subtract, Quaternion, Vector3};

/// m/s, at which the drag of the broadside carries the weight: equation (6.2).
/// `mass` in kg, `gravity` in m/s^2, `density` in kg/m^3, `broadside_area` the
/// drag area `C S` at 90 degrees in m^2.
pub fn terminal_speed<T: RealField>(
  mass: T,
  gravity: T,
  density: T,
  broadside_area: T) -> T
{
  (T::from_f64(2.0) * mass * gravity / (density * broadside_area))
    .square_root()
}

/// m, covered toward the nose in `time` s from vertical fall when the angle of
/// attack is held at 90 degrees less a small `tilt` in rad: equation (6.5).
/// `descent_speed` in m/s, `gravity` in m/s^2.
pub fn tilt_displacement<T: RealField>(
  tilt: T,
  descent_speed: T,
  gravity: T,
  time: T) -> T
{
  let lag = descent_speed / gravity;
  descent_speed * tilt
    * (time - lag * (T::one() - (-time / lag).exponential()))
}

/// The parameters of the law that removes the miss during the fall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BellyFlopGuidance<T: RealField>
{
  /// rad, the greatest departure of the angle of attack from 90 degrees.
  pub greatest_tilt: T,
  /// s, the time constant of the horizontal speed, `tau_c` of (6.6), (6.7).
  /// The position follows with a double pole at `-1 / (2 tau_c)`.
  pub response_time: T,
  /// rad, the tilt below which the heading is kept.
  pub heading_threshold: T,
}

impl<T: RealField> BellyFlopGuidance<T>
{
  /// Angles in rad between zero and a right angle, the greatest tilt above
  /// zero; time in s, above zero.
  pub fn new(
    greatest_tilt: T,
    response_time: T,
    heading_threshold: T) -> Result<Self, DescentError<T>>
  {
    let right_angle = T::pi() / T::from_f64(2.0);
    if !(greatest_tilt < right_angle)
    {
      return Err(DescentError::OutOfRange("greatest_tilt"));
    }
    Ok(Self {
      greatest_tilt: positive(greatest_tilt, "greatest_tilt")?,
      response_time: positive(response_time, "response_time")?,
      heading_threshold: within(
        heading_threshold, T::zero(), right_angle, "heading_threshold")?,
    })
  }
}

/// What the law remembers between calls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BellyFlopMemory<T: RealField>
{
  /// The heading asked for last: a horizontal unit vector, inertial components.
  pub heading: Vector3<T>,
}

/// What the law asks for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BellyFlopCommand<T: RealField>
{
  /// Body to inertial.
  pub quaternion: Quaternion<T>,
  /// rad, of the attitude asked for, once the body has turned to its heading.
  pub angle_of_attack: T,
  /// m/s^2, the horizontal acceleration that would remove the miss.
  pub acceleration: Vector3<T>,
  /// The tilt relative to the wind is at its greatest.
  pub at_greatest_tilt: bool,
}

/// The direction of the nose, a unit vector in inertial components.
pub(super) fn nose_of<T: RealField>(quaternion: &Quaternion<T>) -> Vector3<T>
{
  matrix_vector_product(
    &rotation_matrix(quaternion), &[T::one(), T::zero(), T::zero()])
}

impl<T: RealField> BellyFlopMemory<T>
{
  /// Before the first call: the heading that the vehicle has.
  pub fn new(navigation: &NavigationState<T>, up: &Vector3<T>) -> Self
  {
    Self {
      heading: closest_perpendicular(up, &nose_of(&navigation.quaternion)),
    }
  }
}

/// m, horizontal, inertial components: from the point where the vehicle would
/// come down if it fell straight from here, turn and landing burn included, to
/// the site: equation (6.9). Its sideways speed is left out of the prediction,
/// because the law below removes it. Where the engines cannot stop the vehicle
/// yet, the point below it is taken.
pub fn straight_fall_miss<T: RealField>(
  burn: &LandingBurn<T>,
  planet: &Planet<T>,
  atmosphere: &PlanetaryAtmosphere<T>,
  site: &LandingSite<T>,
  navigation: &NavigationState<T>) -> Vector3<T>
{
  let relative = relative_state(planet, site, navigation);
  let up = &relative.up;
  let horizontal = |vector: &Vector3<T>|
    add_scaled(vector, -dot(vector, up), up);
  let straight = NavigationState {
    velocity:
      subtract(&navigation.velocity, &horizontal(&relative.velocity)),
    ..*navigation
  };
  let prediction =
    predict_landing_burn(burn, planet, atmosphere, site, &straight);
  let end = if prediction.stops
  {
    add(&relative.position, &prediction.displacement)
  }
  else
  {
    relative.position
  };
  scale(&horizontal(&end), -T::one())
}

/// The attitude that brings the vehicle down on the site. `miss` in m is that
/// of [`straight_fall_miss`]; only its horizontal part counts.
pub fn belly_flop_guidance<T: RealField>(
  guidance: &BellyFlopGuidance<T>,
  relative: &RelativeState<T>,
  navigation: &NavigationState<T>,
  miss: &Vector3<T>,
  memory: &BellyFlopMemory<T>) -> (BellyFlopCommand<T>, BellyFlopMemory<T>)
{
  let (zero, one) = (T::zero(), T::one());
  let up = &relative.up;
  let horizontal = |vector: &Vector3<T>|
    add_scaled(vector, -dot(vector, up), up);
  let gravity = -dot(&relative.gravity, up);
  let descent_speed = (-dot(&relative.velocity, up)).maximum(zero);

  // Equations (6.6), (6.7).
  let time = guidance.response_time;
  let greatest_speed = descent_speed * guidance.greatest_tilt.tangent();
  let mut wanted =
    scale(&horizontal(miss), one / (T::from_f64(4.0) * time));
  let size = norm(&wanted);
  if size > greatest_speed
  {
    wanted = scale(&wanted, greatest_speed / size);
  }
  let acceleration = scale(
    &subtract(&wanted, &horizontal(&relative.velocity)), one / time);

  // Equation (6.4b): what the lift has to give besides carrying the weight,
  // the push of a wind from the side included. It can only point along the
  // axis, so the body turns until this vector lies in its plane.
  let air = &navigation.air_relative_velocity;
  let air_speed = norm(air);
  let falling = -dot(air, up);
  let lift = if falling > zero
  {
    add_scaled(&acceleration, gravity / falling, &horizontal(air))
  }
  else
  {
    acceleration
  };
  let heading_now =
    closest_perpendicular(up, &nose_of(&navigation.quaternion));
  let size = norm(&lift);
  let heading = if size > gravity * guidance.heading_threshold.tangent()
  {
    let sign = if dot(&lift, &heading_now) < zero { -one } else { one };
    closest_perpendicular(up, &scale(&lift, sign / size))
  }
  else
  {
    closest_perpendicular(up, &memory.heading)
  };

  // Equation (6.8), with the heading that the body has.
  let along = dot(&acceleration, &heading_now);
  let wind_tilt = if falling > zero
  {
    dot(air, &heading_now).arctangent_2(falling)
  }
  else
  {
    zero
  };
  let tilt = (along / gravity).arctangent() + wind_tilt;
  let held = tilt
    .maximum(-guidance.greatest_tilt)
    .minimum(guidance.greatest_tilt);
  let lowered = held - wind_tilt;
  let nose =
    add_scaled(&scale(&heading, lowered.cosine()), -lowered.sine(), up);
  let shield = if air_speed > zero { *air } else { scale(up, -one) };
  (
    BellyFlopCommand {
      quaternion: attitude_from_nose(&nose, &shield),
      angle_of_attack: T::pi() / T::from_f64(2.0) - held,
      acceleration,
      at_greatest_tilt: held != tilt,
    },
    BellyFlopMemory { heading },
  )
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::guidance::descent::crossflow_drag::CrossflowDrag;
  use crate::guidance::descent::landing_site::site_motion;
  use crate::guidance::descent::test_flight::{
    navigation_at, Body, Dice, World};
  use crate::guidance::engine_capability::EngineCapability;
  use cosmos_atmosphere::planet::surface_frame_velocity;
  use cosmos_numerical::linear_algebra::fixed_size::{
    cross, hamilton_product, normalized_quaternion};
  use cosmos_numerical::ode::runge_kutta::state_vector::
    runge_kutta_4_step_state;

  const UP: Vector3<f64> = [0.0, 0.0, 1.0];
  const GRAVITY: f64 = 9.81;
  const MASS: f64 = 1.3e5;
  const DENSITY: f64 = 1.1;
  const AREA: f64 = 540.0;

  fn close(a: f64, b: f64, tolerance: f64) -> bool
  {
    (a - b).abs() <= tolerance * b.abs().max(1.0)
  }

  fn guidance() -> BellyFlopGuidance<f64>
  {
    BellyFlopGuidance::new(0.3, 3.0, 0.02).unwrap()
  }

  /// Over a flat ground, the nose level toward `heading` rad from X to Y, in
  /// air that moves with `wind` in m/s.
  fn state(
    velocity: Vector3<f64>, wind: Vector3<f64>,
    heading: f64) -> (RelativeState<f64>, NavigationState<f64>)
  {
    let nose = [heading.cos(), heading.sin(), 0.0];
    let mut navigation = navigation_at(0.0, [0.0, 0.0, 3000.0], velocity);
    navigation.air_relative_velocity = subtract(&velocity, &wind);
    navigation.quaternion = attitude_from_nose(&nose, &[0.0, 0.0, -1.0]);
    let relative = RelativeState {
      position: [0.0, 0.0, 3000.0], velocity, up: UP,
      gravity: [0.0, 0.0, -GRAVITY], height: 3000.0 };
    (relative, navigation)
  }

  /// m/s^2, of gravity and the air on a body whose nose is lowered by `tilt`
  /// rad toward X.
  fn acceleration(tilt: f64, velocity: &Vector3<f64>) -> Vector3<f64>
  {
    let nose = [tilt.cos(), 0.0, -tilt.sin()];
    let force =
      CrossflowDrag::new(AREA, 0.0).unwrap().force(DENSITY, &nose, velocity);
    add_scaled(&[0.0, 0.0, -GRAVITY], 1.0 / MASS, &force)
  }

  #[test]
  fn the_fall_settles_at_the_terminal_speed()
  {
    let last = terminal_speed(MASS, GRAVITY, DENSITY, AREA);
    assert!(norm(&acceleration(0.0, &[0.0, 0.0, -last])) < 1e-12);
    // From twice that speed: the squares approach each other by a factor of e
    // for every m / (rho A) of height.
    let fall = |_height: f64, square: &[f64; 1]| {
      let speed = square[0].sqrt();
      [2.0 * acceleration(0.0, &[0.0, 0.0, -speed])[2]]
    };
    let mut square = [4.0 * last * last];
    let height = MASS / (DENSITY * AREA);
    for _ in 0..200
    {
      square = runge_kutta_4_step_state(&fall, 0.0, &square, -height / 200.0);
    }
    let excess = square[0] / (last * last) - 1.0;
    assert!(close(excess, 3.0 * (-1.0_f64).exp(), 1e-8));
  }

  #[test]
  fn a_far_site_is_approached_with_the_speed_of_the_greatest_tilt()
  {
    // At rest over the ground the whole of w tan(Theta) is wanted, and taken up
    // in one response time.
    let guidance = BellyFlopGuidance::new(0.5, 3.0, 0.02).unwrap();
    let (relative, navigation) = state([0.0, 0.0, -80.0], [0.0; 3], 0.0);
    let memory = BellyFlopMemory::new(&navigation, &UP);
    let (command, _) = belly_flop_guidance(
      &guidance, &relative, &navigation, &[1.0e5, 0.0, 0.0], &memory);
    assert!(
      close(command.acceleration[0], 80.0 * 0.5_f64.tan() / 3.0, 1e-12));
  }

  #[test]
  fn a_small_tilt_carries_the_body_as_the_closed_form_says()
  {
    // The angle of attack is held; nothing is linear here.
    let last = terminal_speed(MASS, GRAVITY, DENSITY, AREA);
    for tilt in [0.01, -0.04, 0.08]
    {
      let fly = |_time: f64, y: &[f64; 3]| {
        let velocity = [y[1], 0.0, -y[2]];
        let from_ahead = (y[1] / y[2]).atan();
        let a = acceleration(tilt - from_ahead, &velocity);
        [y[1], a[0], -a[2]]
      };
      let mut y = [0.0, 0.0, last];
      let step = 0.05;
      for i in 1..=600
      {
        y = runge_kutta_4_step_state(&fly, 0.0, &y, step);
        if i % 100 == 0
        {
          let time = i as f64 * step;
          let expected = tilt_displacement(tilt, last, GRAVITY, time);
          assert!((y[0] / expected - 1.0).abs() < 2.0 * tilt * tilt + 1e-6,
            "{tilt} {time} {} {expected}", y[0]);
        }
      }
      // The steady glide: a path tilted by the same angle, the body level, at
      // the same speed of descent.
      assert!((y[1] / y[2] - tilt.tan()).abs() < 0.02 * tilt.abs());
      assert!(close(y[2], last, tilt * tilt));
    }
  }

  #[test]
  fn the_miss_dies_out_without_overshoot()
  {
    // The acceleration that the law asks for, given at once: a double pole.
    let guidance = guidance();
    let start = 60.0;
    let law = |_time: f64, y: &[f64; 2]| {
      let (relative, navigation) =
        state([y[1], 0.0, -60.0], [0.0; 3], 0.0);
      let memory = BellyFlopMemory::new(&navigation, &UP);
      let (command, _) = belly_flop_guidance(
        &guidance, &relative, &navigation, &[-y[0], 0.0, 0.0], &memory);
      [y[1], command.acceleration[0]]
    };
    let mut y = [start, 0.0];
    let step = 0.05;
    for i in 1..=800
    {
      y = runge_kutta_4_step_state(&law, 0.0, &y, step);
      let time = i as f64 * step / (2.0 * guidance.response_time);
      let expected = start * (1.0 + time) * (-time).exp();
      assert!((y[0] - expected).abs() < 1e-6 && y[0] > 0.0);
    }
  }

  #[test]
  fn the_nose_goes_down_toward_the_site_and_up_away_from_it()
  {
    let guidance = guidance();
    let (relative, navigation) = state([0.0, 0.0, -60.0], [0.0; 3], 0.0);
    let memory = BellyFlopMemory::new(&navigation, &UP);
    let command = |miss: Vector3<f64>| belly_flop_guidance(
      &guidance, &relative, &navigation, &miss, &memory).0;
    // 20 m ahead: 20 / (4 tau^2) m/s^2, the nose down by its arctangent.
    let ahead = command([20.0, 0.0, 700.0]);
    let tilt = (20.0 / 36.0 / GRAVITY).atan();
    let nose = nose_of(&ahead.quaternion);
    assert!(close(nose[2], -tilt.sin(), 1e-12) && nose[0] > 0.0);
    assert!(close(ahead.angle_of_attack, core::f64::consts::FRAC_PI_2 - tilt,
      1e-12));
    let behind = command([-20.0, 0.0, 0.0]);
    let nose = nose_of(&behind.quaternion);
    assert!(close(nose[2], tilt.sin(), 1e-12) && nose[0] > 0.0);
    // The belly stays down.
    let shield = matrix_vector_product(
      &rotation_matrix(&ahead.quaternion), &[0.0, 0.0, 1.0]);
    assert!(shield[2] < -0.99);
    // Aside: the body turns there, by no more than a right angle, and does not
    // tilt before it has turned.
    for (miss, toward) in [
      ([0.0, 50.0, 0.0], [0.0, 1.0]), ([-3.0, 50.0, 0.0], [0.06, -1.0]),
      ([3.0, 50.0, 0.0], [0.06, 1.0])]
    {
      let nose = nose_of(&command(miss).quaternion);
      assert!(nose[0] * toward[0] + nose[1] * toward[1] > 0.99);
      assert!(nose[2].abs() < 0.01);
    }
    // No miss: level, with the heading that it has.
    let nose = nose_of(&command([0.0; 3]).quaternion);
    assert!(norm(&subtract(&nose, &[1.0, 0.0, 0.0])) < 1e-12);
  }

  #[test]
  fn the_tilt_against_the_wind_stays_within_its_limit()
  {
    let guidance = guidance();
    let mut dice = Dice(9);
    let mut held = 0;
    for _ in 0..500
    {
      let velocity =
        [15.0 * dice.roll(), 15.0 * dice.roll(), -65.0 + 20.0 * dice.roll()];
      let wind = [15.0 * dice.roll(), 15.0 * dice.roll(), 0.0];
      let heading = 3.0 * dice.roll();
      let (relative, navigation) = state(velocity, wind, heading);
      let memory = BellyFlopMemory::new(&navigation, &UP);
      // Along the heading, so that the body need not turn.
      let distance = 800.0 * dice.roll();
      let toward = [heading.cos(), heading.sin(), 0.0];
      let miss = add_scaled(
        &scale(&toward, distance), 4.0 * guidance.response_time, &velocity);
      let (command, _) = belly_flop_guidance(
        &guidance, &relative, &navigation, &miss, &memory);
      held += usize::from(command.at_greatest_tilt);
      let tilt = core::f64::consts::FRAC_PI_2 - command.angle_of_attack;
      assert!(tilt.abs() <= guidance.greatest_tilt + 1e-12);
      assert_eq!(command.at_greatest_tilt,
        tilt.abs() > guidance.greatest_tilt - 1e-12);
      // Where nothing holds it, the lift gives what was asked for.
      if !command.at_greatest_tilt
      {
        let nose = nose_of(&command.quaternion);
        let lowered = (-nose[2]).asin();
        let along = dot(&command.acceleration, &toward);
        assert!(close(GRAVITY * lowered.tan(), along, 1e-9));
        // The angle of attack is the one between nose and wind, seen in the
        // plane of the body and the vertical.
        let air = navigation.air_relative_velocity;
        let in_plane = [dot(&air, &toward), air[2]];
        let cosine = (lowered.cos() * in_plane[0]
          - lowered.sin() * in_plane[1]) / in_plane[0].hypot(in_plane[1]);
        assert!(close(cosine.acos(), command.angle_of_attack, 1e-9));
      }
    }
    assert!(held > 50 && held < 450, "{held}");
  }

  #[test]
  fn in_a_slow_fall_too_the_wind_is_taken_into_account()
  {
    // 6 m/s down in a wind of 0.5 m/s. The body is shifted from the vertical
    // by 0.083 rad by the wind alone; the force must still point where the
    // law wants it, to first order in the angles.
    for wind in [0.5, -0.5]
    {
      let (relative, navigation) =
        state([0.0, 0.0, -6.0], [wind, 0.0, 0.0], 0.0);
      let memory = BellyFlopMemory::new(&navigation, &UP);
      let (command, _) = belly_flop_guidance(
        &guidance(), &relative, &navigation, &[6.0, 0.0, 0.0], &memory);
      let force = CrossflowDrag::new(AREA, 0.0).unwrap().force(
        DENSITY, &nose_of(&command.quaternion),
        &navigation.air_relative_velocity);
      let wanted = command.acceleration[0] / GRAVITY;
      assert!(wanted > 0.01);
      assert!((force[0] / force[2] - wanted).abs() < 5e-3,
        "{wind} {} {wanted}", force[0] / force[2]);
    }
    // Wind from the side: the nose turns into the plane of the air and the
    // vertical, though the law wants no acceleration.
    let (relative, navigation) =
      state([0.0, 0.0, -6.0], [0.0, 0.5, 0.0], 0.0);
    let memory = BellyFlopMemory::new(&navigation, &UP);
    let (command, _) = belly_flop_guidance(
      &guidance(), &relative, &navigation, &[0.0; 3], &memory);
    assert!(nose_of(&command.quaternion)[0].abs() < 1e-12);
  }

  #[test]
  fn a_body_that_stands_in_the_wind_turns_its_nose_along_it()
  {
    // Over the site, at rest above the ground in a steady wind: with the nose
    // along the wind and the body level the air pushes nowhere.
    let guidance = guidance();
    let wind = [9.0, -5.0, 0.0];
    let (relative, mut navigation) = state([0.0, 0.0, -65.0], wind, 1.4);
    let mut memory = BellyFlopMemory::new(&navigation, &UP);
    let drag = CrossflowDrag::new(AREA, 0.0).unwrap();
    let push = |navigation: &NavigationState<f64>| {
      let force = drag.force(
        DENSITY, &nose_of(&navigation.quaternion),
        &navigation.air_relative_velocity);
      force[0].hypot(force[1]) / force[2]
    };
    assert!(push(&navigation) > 0.1);
    for _ in 0..3
    {
      let (command, next) = belly_flop_guidance(
        &guidance, &relative, &navigation, &[0.0; 3], &memory);
      navigation.quaternion = command.quaternion;
      memory = next;
    }
    let along = scale(&wind, 1.0 / norm(&wind));
    assert!(close(dot(&memory.heading, &along).abs(), 1.0, 1e-12));
    assert!(push(&navigation) < 1e-12);
  }

  #[test]
  fn the_miss_is_that_of_a_straight_fall()
  {
    let world = World::earth();
    let site = world.site(0.4, 0.9);
    let engines =
      EngineCapability::new(7.0e6, 4.0, 2100.0, 0.4, 1.0).unwrap();
    let burn = LandingBurn::new(
      engines, engines, 0.0, 0.6, 0.6, 4.0, 0.0,
      CrossflowDrag::new(AREA, 60.0).unwrap(), 0.0, 2.0).unwrap();
    let motion = site_motion(&world.planet, &site, 0.0);
    let east = scale(&motion.velocity, 1.0 / norm(&motion.velocity));
    let north = cross(&motion.up, &east);
    let at = |sideways: f64, engines: &LandingBurn<f64>| {
      let position = add_scaled(
        &add_scaled(&motion.position, 1200.0, &motion.up), 70.0, &north);
      let velocity = add_scaled(
        &add_scaled(&surface_frame_velocity(&world.planet, &position),
          -65.0, &motion.up), sideways, &north);
      let body = Body {
        time: 0.0, position, velocity, mass: MASS,
        quaternion:
          attitude_from_nose(&east, &scale(&motion.up, -1.0)) };
      let navigation = body.navigation(&world);
      let miss = straight_fall_miss(
        engines, &world.planet, &world.atmosphere, &site, &navigation);
      [dot(&miss, &east), dot(&miss, &north), dot(&miss, &motion.up)]
    };
    // The turn carries the body backward, to the west: the site then lies to
    // the east of where it comes down, and 70 m to the south.
    let still = at(0.0, &burn);
    assert!(still[0] > 15.0 && still[0] < 30.0, "{still:?}");
    assert!((still[1] + 70.0).abs() < 1.0 && still[2].abs() < 1e-9);
    // A sideways speed does not count.
    let moving = at(12.0, &burn);
    assert!(norm(&subtract(&still, &moving)) < 1e-6);
    // Engines that cannot stop it: the point below the vehicle.
    let weak = EngineCapability::new(1.0e6, 0.0, 300.0, 0.4, 1.0).unwrap();
    let falling = at(0.0, &LandingBurn { first_engines: weak, ..burn });
    assert!(falling[0].abs() < 1e-6 && (falling[1] + 70.0).abs() < 1e-6);
  }

  #[test]
  fn the_heading_is_kept_when_the_demand_is_small()
  {
    let guidance = guidance();
    let (relative, navigation) = state([0.0, 0.0, -60.0], [0.0; 3], 0.4);
    let memory = BellyFlopMemory { heading: [0.0, 1.0, 0.0] };
    // Below g tan(0.02), and above it.
    let small = GRAVITY * 0.02_f64.tan() * 4.0 * 9.0;
    for (distance, expected) in
      [(0.99 * small, [0.0, 1.0]), (1.01 * small, [1.0, 0.0])]
    {
      let (_, memory) = belly_flop_guidance(
        &guidance, &relative, &navigation, &[distance, 0.0, 0.0], &memory);
      assert!(close(memory.heading[0], expected[0], 1e-12));
      assert!(close(memory.heading[1], expected[1], 1e-12));
    }
  }

  #[test]
  fn at_the_edges_of_its_domain_the_law_stays_sensible()
  {
    let guidance = guidance();
    for (velocity, wind) in [
      ([0.0; 3], [0.0; 3]), ([0.0, 0.0, 30.0], [0.0; 3]),
      ([0.0, 0.0, -60.0], [0.0, 0.0, -60.0]), ([200.0, 0.0, -1.0], [0.0; 3])]
    {
      let (relative, navigation) = state(velocity, wind, 0.7);
      let memory = BellyFlopMemory::new(&navigation, &UP);
      for miss in [[0.0; 3], [1.0e6, -1.0e6, 1.0e5]]
      {
        let (command, memory) = belly_flop_guidance(
          &guidance, &relative, &navigation, &miss, &memory);
        assert!(command.quaternion.iter().all(|part| part.is_finite()));
        assert!(close(norm(&memory.heading), 1.0, 1e-12));
        assert!(command.angle_of_attack.is_finite());
      }
    }
  }

  #[test]
  fn the_command_turns_with_the_frame()
  {
    let guidance = guidance();
    let mut dice = Dice(14);
    for _ in 0..100
    {
      let velocity = [10.0 * dice.roll(), 10.0 * dice.roll(), -60.0];
      let wind = [10.0 * dice.roll(), 10.0 * dice.roll(), 0.0];
      let (relative, navigation) = state(velocity, wind, 3.0 * dice.roll());
      let miss = [300.0 * dice.roll(), 300.0 * dice.roll(), 0.0];
      let memory = BellyFlopMemory::new(&navigation, &UP);
      let (here, _) = belly_flop_guidance(
        &guidance, &relative, &navigation, &miss, &memory);
      let turn = normalized_quaternion(
        &[dice.roll(), dice.roll(), dice.roll(), dice.roll()]);
      let matrix = rotation_matrix(&turn);
      let turned = |vector: &Vector3<f64>|
        matrix_vector_product(&matrix, vector);
      let (there, _) = belly_flop_guidance(
        &guidance,
        &RelativeState {
          position: turned(&relative.position),
          velocity: turned(&relative.velocity),
          up: turned(&relative.up),
          gravity: turned(&relative.gravity),
          height: relative.height,
        },
        &NavigationState {
          air_relative_velocity: turned(&navigation.air_relative_velocity),
          quaternion: hamilton_product(&turn, &navigation.quaternion),
          ..navigation
        },
        &turned(&miss),
        &BellyFlopMemory { heading: turned(&memory.heading) });
      let expected = hamilton_product(&turn, &here.quaternion);
      let overlap: f64 =
        (0..4).map(|i| there.quaternion[i] * expected[i]).sum();
      assert!(overlap.abs() > 1.0 - 1e-12);
      assert!(close(there.angle_of_attack, here.angle_of_attack, 1e-12));
    }
  }

  #[test]
  fn wrong_parameters_are_refused()
  {
    let good = [0.3, 3.0, 0.02];
    let build = |p: [f64; 3]| BellyFlopGuidance::new(p[0], p[1], p[2]);
    assert!(build(good).is_ok() && build([0.3, 3.0, 0.0]).is_ok());
    for (index, wrong) in [
      (0, 0.0), (0, 1.6), (0, f64::NAN), (1, 0.0), (1, f64::NAN),
      (1, f64::INFINITY), (2, -0.1), (2, 1.6), (2, f64::NAN)]
    {
      let mut parameters = good;
      parameters[index] = wrong;
      assert!(build(parameters).is_err(), "{index} {wrong}");
    }
  }
}
