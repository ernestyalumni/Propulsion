//! How far from the predicted point the site may lie.
//!
//! Section 9 of `documents/derivations/EntryAndLandingGuidance.md`.

use super::landing_burn::LandingBurn;
use super::landing_guidance::{
  thrust_per_mass, vertical_stop, LandingGuidance, Target, NATURAL_RANGE,
  NATURAL_START};
use super::landing_site::RelativeState;
use crate::guidance::navigation_state::NavigationState;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add_scaled, dot, norm, norm_squared, scale, Vector3};

/// Halvings of the interval for the moment at which the farthest flight begins
/// to brake.
pub const REACH_BISECTIONS: usize = 50;

/// Horizontal distances from the point where the burn comes down when it does
/// not divert.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DivertReach<T: RealField>
{
  /// m, up to which the landing law aims at the site from the beginning and
  /// has the thrust and the tilt for it: equation (9.3).
  pub within_limits: T,
  /// m, beyond which no law reaches the site in the time of the burn:
  /// equation (9.5). Zero when no flight within the limits comes to rest.
  pub greatest: T,
}

/// m/s^2, the greatest horizontal acceleration that can be added to a thrust:
/// equation (9.2). `thrust` per mass in m/s^2 and `direction`, a horizontal
/// unit vector, in the same axes as the unit vertical `up`; `greatest_thrust`
/// per mass in m/s^2, `greatest_tilt` from the vertical in rad, below a right
/// angle. Zero when `thrust` is itself beyond a limit.
pub fn horizontal_authority<T: RealField>(
  thrust: &Vector3<T>,
  up: &Vector3<T>,
  direction: &Vector3<T>,
  greatest_thrust: T,
  greatest_tilt: T) -> T
{
  let zero = T::zero();
  let along = dot(thrust, direction);
  let upward = dot(thrust, up);
  let square = norm_squared(thrust);
  let sideways = upward * greatest_tilt.tangent();
  // The positive root of A^2 + 2 A along = room.
  let root = |room: T| if room > zero
  {
    (along * along + room).square_root() - along
  }
  else
  {
    zero
  };
  if !(upward > zero)
  {
    return zero;
  }
  root(greatest_thrust * greatest_thrust - square)
    .minimum(root(sideways * sideways - (square - upward * upward)))
}

/// The motions along one line that start with an acceleration, stay within a
/// greatest one and a greatest rate, and end at rest with no acceleration.
#[derive(Clone, Copy)]
struct DivertLine<T: RealField>
{
  /// m/s^2, now, no larger than the greatest one.
  start: T,
  /// m/s, now.
  speed: T,
  /// m/s^2, either way.
  greatest: T,
  /// m/s^3, either way, above zero.
  rate: T,
  /// s
  time: T,
}

impl<T: RealField> DivertLine<T>
{
  /// m and m/s, where the profile ends that rises to its peak, passes through
  /// zero at `crossing` s, falls to its trough and comes back to zero.
  fn flown(&self, crossing: T) -> (T, T)
  {
    let (two, six) = (T::from_f64(2.0), T::from_f64(6.0));
    let (rate, time) = (self.rate, self.time);
    let peak =
      ((self.start + rate * crossing) / two).minimum(self.greatest);
    let trough = (rate * (time - crossing) / two).minimum(self.greatest);
    let knots = [
      (self.start, T::zero()),
      (peak, (peak - self.start) / rate),
      (peak, crossing - peak / rate),
      (-trough, crossing + trough / rate),
      (-trough, time - trough / rate),
      (T::zero(), time)];
    let (mut place, mut speed) = (T::zero(), self.speed);
    for pair in knots.windows(2)
    {
      let ((before, from), (after, to)) = (pair[0], pair[1]);
      let step = to - from;
      place =
        place + step * (speed + step * (two * before + after) / six);
      speed = speed + step * (before + after) / two;
    }
    (place, speed)
  }

  /// m, the greatest displacement: equation (9.4). `None` when no such motion
  /// comes to rest in the time.
  fn greatest_displacement(&self) -> Option<T>
  {
    let zero = T::zero();
    let two = T::from_f64(2.0);
    // The speed at the end grows with the time of the crossing.
    let (mut early, mut late) = (self.start / self.rate, self.time);
    if !(early <= late && self.flown(early).1 <= zero
      && self.flown(late).1 >= zero)
    {
      return None;
    }
    for _ in 0..REACH_BISECTIONS
    {
      let middle = early + (late - early) / two;
      if self.flown(middle).1 > zero { late = middle } else { early = middle }
    }
    Some(self.flown(early).0)
  }
}

/// How far from the point of [`natural_displacement`] in the horizontal unit
/// vector `direction` the site may lie when the burn begins here, the turn
/// before it not counted: section 9. The drag is left out, and the engines give
/// per mass what they give now, so a flight that burns much of its mass goes
/// further. Zero for a vehicle that is on the ground or cannot stop.
///
/// [`natural_displacement`]: super::landing_guidance::natural_displacement
pub fn divert_reach<T: RealField>(
  guidance: &LandingGuidance<T>,
  burn: &LandingBurn<T>,
  relative: &RelativeState<T>,
  navigation: &NavigationState<T>,
  direction: &Vector3<T>) -> DivertReach<T>
{
  let (zero, one) = (T::zero(), T::one());
  let up = &relative.up;
  let descent_speed = -dot(&relative.velocity, up);
  let velocity = add_scaled(&relative.velocity, descent_speed, up);
  let target = Target::first(burn, relative, navigation);
  let stop = vertical_stop(
    relative.height - target.height, descent_speed, target.descent_speed);
  let (time, level) =
    (stop.time, stop.deceleration - dot(&relative.gravity, up));
  let (first, second) = (&burn.first_engines, &burn.second_engines);
  let greatest = thrust_per_mass(first, first.maximum_throttle, navigation);
  let mut reach = DivertReach { within_limits: zero, greatest: zero };
  if !(time > zero && level > zero && level < greatest)
  {
    return reach;
  }
  let whole_time = time + target.time_after;

  // The thrust of a landing at the natural point, now.
  let braking =
    scale(&velocity, -T::from_f64(NATURAL_START) / time);
  let thrust = add_scaled(&braking, level, up);
  let size = norm(&thrust);

  // Equation (9.3).
  let square = time * time;
  let now = horizontal_authority(
    &thrust, up, direction, greatest, guidance.tilt_limit(whole_time));
  // How far one can go along `direction` from a vector before its length
  // reaches a greatest one.
  let room_along = |vector: &Vector3<T>, longest: T| {
    let along = dot(vector, direction);
    let room = longest * longest - norm_squared(vector);
    if room > zero
    {
      (along * along + room).square_root() - along
    }
    else
    {
      zero
    }
  };
  let natural = scale(&velocity, T::from_f64(NATURAL_RANGE) * time);
  let later =
    room_along(&natural, guidance.farthest_aim(level, greatest, time));
  let turned =
    room_along(&scale(&braking, -one), guidance.tilt_rate * size * time);
  let within = (now * square / T::from_f64(12.0))
    .minimum(later)
    .minimum(turned * square / T::from_f64(48.0));

  // Equations (9.4), (9.5), with the better of the two sets of engines.
  let sideways = |level: T, greatest: T, tilt: T| (level * tilt.tangent())
    .minimum((greatest * greatest - level * level).maximum(zero).square_root());
  let mut most = sideways(level, greatest, guidance.tilt_limit(whole_time));
  let mut steepest = size;
  if target.time_after > zero
  {
    let level = thrust_per_mass(second, burn.second_throttle, navigation);
    most = most.maximum(sideways(
      level,
      thrust_per_mass(second, second.maximum_throttle, navigation),
      guidance.tilt_limit(target.time_after)));
    steepest = steepest.maximum(level);
  }
  let line = DivertLine {
    start: dot(&braking, direction),
    speed: dot(&velocity, direction),
    greatest: most,
    rate: guidance.tilt_rate * steepest,
    time: whole_time,
  };
  if norm(&braking) <= most && line.rate > zero
  {
    if let Some(farthest) = line.greatest_displacement()
    {
      reach.greatest = (farthest
        - T::from_f64(NATURAL_RANGE) * line.speed * time).maximum(zero);
    }
  }
  reach.within_limits = within.minimum(reach.greatest);
  reach
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::guidance::descent::crossflow_drag::CrossflowDrag;
  use crate::guidance::descent::landing_guidance::{
    landing_guidance, natural_displacement, LandingMemory};
  use crate::guidance::descent::test_flight::{navigation_at, Dice};
  use crate::guidance::engine_capability::EngineCapability;

  #[test]
  fn the_authority_ends_at_the_thrust_or_at_the_tilt()
  {
    let up = [0.0, 0.0, 1.0];
    let (greatest, tilt) = (30.0, 0.6_f64);
    let mut dice = Dice(21);
    let (mut thrust_bound, mut tilt_bound, mut none) = (0, 0, 0);
    for _ in 0..1000
    {
      let thrust =
        [12.0 * dice.roll(), 12.0 * dice.roll(), 20.0 + 12.0 * dice.roll()];
      let angle = 3.2 * dice.roll();
      let direction = [angle.cos(), angle.sin(), 0.0];
      let authority =
        horizontal_authority(&thrust, &up, &direction, greatest, tilt);
      let size = norm_squared(&thrust).sqrt();
      let lean = thrust[0].hypot(thrust[1]).atan2(thrust[2]);
      if size > greatest || lean > tilt
      {
        none += 1;
        assert_eq!(authority, 0.0);
        continue;
      }
      let together =
        [0, 1, 2].map(|axis| thrust[axis] + authority * direction[axis]);
      let size = norm_squared(&together).sqrt();
      let lean = together[0].hypot(together[1]).atan2(together[2]);
      assert!(size <= greatest * (1.0 + 1e-12) && lean <= tilt + 1e-12);
      let at_thrust = (size - greatest).abs() < 1e-9;
      let at_tilt = (lean - tilt).abs() < 1e-9;
      assert!(at_thrust || at_tilt);
      thrust_bound += usize::from(at_thrust);
      tilt_bound += usize::from(at_tilt);
    }
    assert!(thrust_bound > 50 && tilt_bound > 50 && none > 50);
    for thrust in [[0.0; 3], [0.0, 0.0, -9.0]]
    {
      assert_eq!(horizontal_authority(
        &thrust, &up, &[1.0, 0.0, 0.0], greatest, tilt), 0.0);
    }
  }

  /// m and m/s after `time`, from a speed, for accelerations in m/s^2 that
  /// follow each other in equal parts of the time and vary linearly in between.
  fn moved(accelerations: &[f64], start_speed: f64, time: f64) -> (f64, f64)
  {
    let step = time / (accelerations.len() - 1) as f64;
    let (mut place, mut speed) = (0.0, start_speed);
    for pair in accelerations.windows(2)
    {
      place += speed * step + (2.0 * pair[0] + pair[1]) * step * step / 6.0;
      speed += 0.5 * (pair[0] + pair[1]) * step;
    }
    (place, speed)
  }

  fn line(
    start: f64, speed: f64, greatest: f64, rate: f64, time: f64)
    -> DivertLine<f64>
  {
    DivertLine { start, speed, greatest, rate, time }
  }

  #[test]
  fn the_farthest_flight_is_the_solution_of_the_linear_programme()
  {
    // The greatest displacement over all histories that are linear in each of
    // 1600 equal steps, from SciPy 1.18.1, scipy.optimize.linprog (HiGHS):
    // start, speed, greatest acceleration, rate, time as below.
    for (found, expected) in [
      (line(-4.5, 30.0, 14.0, 3.0, 8.0), 135.725644),
      (line(4.5, -30.0, 14.0, 3.0, 8.0), -49.319344),
      (line(-9.0, 60.0, 14.0, 6.0, 8.0), 266.227539),
      (line(-6.0, 70.0, 20.0, 2.5, 14.0), 574.667619),
      (line(6.0, -70.0, 20.0, 2.5, 14.0), -181.596356)]
    {
      let place = found.greatest_displacement().unwrap();
      // The histories of the programme cannot bend inside a step.
      assert!(place >= expected - 1e-6 && place < expected + 2e-3,
        "{place} {expected}");
    }
    // Too fast to stop with this rate: the programme has no solution either.
    assert!(line(-9.0, 60.0, 14.0, 1.0, 8.0).greatest_displacement().is_none());
  }

  #[test]
  fn from_rest_the_farthest_flight_has_a_closed_form()
  {
    // A' (T/2) (T/2 - A'/j) with A' = min(A, j T/4): section 9.
    let time = 9.0;
    for (greatest, rate) in [(6.0, 1.0e6), (6.0, 2.0), (6.0, 5.0), (6.0, 1.0)]
    {
      let peak = f64::min(greatest, 0.25 * rate * time);
      let expected = peak * 0.5 * time * (0.5 * time - peak / rate);
      let found =
        line(0.0, 0.0, greatest, rate, time).greatest_displacement().unwrap();
      assert!((found - expected).abs() < 1e-9 * expected);
    }
  }

  #[test]
  fn a_moving_vehicle_that_turns_at_once_has_a_closed_form()
  {
    // Full acceleration one way and then the other: t_1 - t_2 = -v/A, so the
    // displacement is v T/2 + A T^2/4 - v^2/(4 A).
    let (greatest, time) = (12.0, 10.0);
    for speed in [-90.0, -30.0, 0.0, 30.0, 90.0]
    {
      let found = line(0.0, speed, greatest, 1.0e9, time)
        .greatest_displacement().unwrap();
      let expected = 0.5 * speed * time + 0.25 * greatest * time * time
        - 0.25 * speed * speed / greatest;
      assert!((found - expected).abs() < 1e-5, "{found} {expected}");
    }
  }

  #[test]
  fn no_flight_goes_further_than_the_farthest()
  {
    let time = 9.0;
    let parts = 360;
    let step = time / parts as f64;
    let mut dice = Dice(4);
    let mut closest: f64 = 0.0;
    for (greatest, rate) in [(6.0, 1.0e6), (6.0, 2.0), (6.0, 5.0), (6.0, 1.0)]
    {
      for _ in 0..200
      {
        let (a, b, c, d) =
          (dice.roll(), dice.roll(), dice.roll(), 0.3 * dice.roll());
        // Zero at the end, whatever it is at the beginning.
        let mut history: Vec<f64> = (0..=parts).map(|i| {
          let part = i as f64 / parts as f64;
          let phase = core::f64::consts::TAU * part;
          a * phase.sin() + b * (2.0 * phase).sin() + c * (3.0 * phase).sin()
            + d * (1.0 - part)
        }).collect();
        let steepest = history.windows(2)
          .map(|pair| (pair[1] - pair[0]).abs() / step)
          .fold(0.0, f64::max);
        let highest = history.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
        let factor = (greatest / highest).min(rate / steepest);
        history.iter_mut().for_each(|x| *x *= factor);
        // The speed that this history brings to rest.
        let speed = -moved(&history, 0.0, time).1;
        let (place, end) = moved(&history, speed, time);
        assert!(end.abs() < 1e-9);
        let farthest = line(history[0], speed, greatest, rate, time)
          .greatest_displacement().unwrap();
        assert!(place <= farthest + 1e-9, "{place} {farthest}");
        closest = closest.max(place / farthest);
      }
    }
    assert!(closest > 0.6, "{closest}");
  }

  /// A state of the burn of a vehicle of 100 t in vacuum with 9.81 m/s^2: from
  /// a height in m, a speed of descent in m/s and a horizontal velocity, with
  /// the site somewhere.
  fn state(height: f64, descent_speed: f64, velocity: [f64; 2], site: [f64; 2])
    -> (RelativeState<f64>, NavigationState<f64>)
  {
    let velocity = [velocity[0], velocity[1], -descent_speed];
    let mut navigation = navigation_at(0.0, [0.0; 3], velocity);
    navigation.mass = 1.0e5;
    // The nose up.
    let half = core::f64::consts::FRAC_1_SQRT_2;
    navigation.quaternion = [half, 0.0, -half, 0.0];
    (
      RelativeState {
        position: [-site[0], -site[1], height],
        velocity,
        up: [0.0, 0.0, 1.0],
        gravity: [0.0, 0.0, -9.81],
        height,
      },
      navigation)
  }

  fn burn(switch_speed: f64) -> LandingBurn<f64>
  {
    // 30 m/s^2 and 18 m/s^2 at the greatest throttle.
    let engines = |thrust: f64|
      EngineCapability::new(thrust, 0.0, thrust / 3300.0, 0.05, 1.0).unwrap();
    LandingBurn::new(
      engines(3.0e6), engines(1.8e6), switch_speed, 0.7, 0.8, 0.0, 0.0,
      CrossflowDrag::new(0.0, 0.0).unwrap(), 0.0, 1.0).unwrap()
  }

  #[test]
  fn the_landing_law_aims_at_every_site_within_the_reach_and_no_further()
  {
    let mut dice = Dice(5);
    let (mut let_go, mut limited, mut stopped, mut sites) = (0, 0, 0, 0);
    for i in 0..2000
    {
      let law = LandingGuidance::new(
        0.7 + 0.4 * dice.roll(), 0.03, 0.4 + 0.35 * dice.roll(), 1.0, 0.5)
        .unwrap();
      let burn = burn(if i % 2 == 0 { 30.0 } else { 0.0 });
      let (height, descent) =
        (900.0 + 500.0 * dice.roll(), 130.0 + 40.0 * dice.roll());
      let velocity = [90.0 * dice.roll(), 90.0 * dice.roll()];
      let angle = 3.2 * dice.roll();
      let direction = [angle.cos(), angle.sin(), 0.0];
      let (relative, navigation) =
        state(height, descent, velocity, [0.0; 2]);
      let reach =
        divert_reach(&law, &burn, &relative, &navigation, &direction);
      assert!(reach.within_limits <= reach.greatest);
      if reach.within_limits < 1.0
      {
        continue;
      }
      sites += 1;
      let natural = natural_displacement(&burn, &relative, &navigation);
      let call = |distance: f64| {
        let site = [0, 1].map(|i| natural[i] + distance * direction[i]);
        let (relative, navigation) = state(height, descent, velocity, site);
        landing_guidance(
          &law, &burn, &relative, &navigation, &LandingMemory::new()).0
      };
      let inside = call(reach.within_limits * (1.0 - 1e-9));
      assert!(norm(&inside.aim_offset) < 1e-9, "{:?}", inside.aim_offset);
      assert!(!inside.beyond_tilt && !inside.above_greatest_thrust);
      let outside = call(reach.within_limits * (1.0 + 1e-6));
      if norm(&outside.aim_offset) > 1e-9 { let_go += 1; }
      else if outside.beyond_tilt || outside.above_greatest_thrust
        { limited += 1; }
      else { stopped += 1; assert_eq!(reach.within_limits, reach.greatest); }
    }
    assert!(sites > 1000 && let_go > 100 && limited > 100 && stopped > 0,
      "{sites} {let_go} {limited} {stopped}");
  }

  #[test]
  fn with_a_gate_the_better_engines_and_the_whole_time_count()
  {
    // 60 m/s at 900 m, the gate at 30 m/s: the second engines give the larger
    // vertical thrust, 14.4 m/s^2 against 11.5. At rest over the ground the
    // reach is A' (T/2) (T/2 - A'/j) with the time to touchdown.
    let (relative, navigation) = state(900.0, 60.0, [0.0; 2], [0.0; 2]);
    let gate = (30.0 * 30.0 - 1.0) / (2.0 * (14.4 - 9.81));
    let time = 2.0 * (900.0 - gate) / 90.0 + 2.0 * gate / 31.0;
    let greatest = 14.4 * 0.5_f64.tan();
    for tilt_rate in [0.05, 0.3]
    {
      let law = LandingGuidance::new(0.5, 0.4, tilt_rate, 1.0, 0.5).unwrap();
      let rate = tilt_rate * 14.4;
      let peak = f64::min(greatest, 0.25 * rate * time);
      let expected = peak * 0.5 * time * (0.5 * time - peak / rate);
      let reach = divert_reach(
        &law, &burn(30.0), &relative, &navigation, &[1.0, 0.0, 0.0]);
      assert!((reach.greatest - expected).abs() < 1e-8 * expected,
        "{tilt_rate} {} {expected}", reach.greatest);
    }
  }

  #[test]
  fn braking_beyond_the_tilt_of_the_moment_leaves_no_reach()
  {
    // 18 s to go. A vehicle that turns by 0.01 rad/s may tilt by 0.23 rad now,
    // and 60 m/s over the ground need 4 m/s^2 beside 15.25 upward, 0.26 rad.
    let (relative, navigation) = state(900.0, 99.0, [60.0, 0.0], [0.0; 2]);
    for (tilt_rate, lands) in [(0.01, false), (0.3, true)]
    {
      let law = LandingGuidance::new(0.8, 0.05, tilt_rate, 1.0, 0.5).unwrap();
      let reach = divert_reach(
        &law, &burn(0.0), &relative, &navigation, &[0.0, 1.0, 0.0]);
      assert_eq!(reach.greatest > 0.0, lands, "{tilt_rate}");
      assert!(reach.within_limits <= reach.greatest);
    }
  }

  #[test]
  fn a_vehicle_that_cannot_land_has_no_reach()
  {
    let law = LandingGuidance::new(0.4, 0.03, 0.15, 1.0, 0.5).unwrap();
    for (height, descent, sideways) in [
      (0.0, 50.0, 0.0), (-5.0, 50.0, 0.0),
      // Needs more than the greatest thrust, upward or sideways.
      (100.0, 130.0, 0.0), (900.0, 130.0, 200.0)]
    {
      let (relative, navigation) =
        state(height, descent, [sideways, 0.0], [0.0; 2]);
      let reach = divert_reach(
        &law, &burn(0.0), &relative, &navigation, &[0.0, 1.0, 0.0]);
      assert_eq!((reach.within_limits, reach.greatest), (0.0, 0.0),
        "{height} {descent} {sideways}");
    }
    // A thrust that cannot turn reaches nothing but the natural point.
    let stiff = LandingGuidance::new(0.4, 0.4, 0.0, 1.0, 0.5).unwrap();
    let (relative, navigation) = state(900.0, 130.0, [0.0; 2], [0.0; 2]);
    let reach = divert_reach(
      &stiff, &burn(0.0), &relative, &navigation, &[0.0, 1.0, 0.0]);
    assert_eq!((reach.within_limits, reach.greatest), (0.0, 0.0));
  }
}
