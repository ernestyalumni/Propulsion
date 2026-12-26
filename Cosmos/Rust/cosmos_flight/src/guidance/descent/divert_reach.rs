//! How far from the predicted point the site may lie.
//!
//! Section 9 of `documents/derivations/EntryAndLandingGuidance.md`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{dot, norm_squared, Vector3};

/// Horizontal distances from the point where the burn comes down when it does
/// not divert.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DivertReach<T: RealField>
{
  /// m, up to which the landing law aims at the site from the beginning:
  /// equation (9.3).
  pub within_limits: T,
  /// m, beyond which no law reaches the site in the time of the burn:
  /// equation (9.4).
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

/// The reach of a burn that lasts `burn_time` s, the turn before it not
/// counted. `authority` in m/s^2 is that of [`horizontal_authority`] at its
/// beginning, `authority_rate` in m/s^3 how fast the vehicle can change it: its
/// thrust per mass times the rate in rad/s at which it tilts.
pub fn divert_reach<T: RealField>(
  authority: T,
  authority_rate: T,
  burn_time: T) -> DivertReach<T>
{
  let part = |number: f64| T::one() / T::from_f64(number);
  let square = burn_time * burn_time;
  let half = burn_time * part(2.0);
  let peak = authority.minimum(authority_rate * burn_time * part(4.0));
  DivertReach {
    within_limits: (authority * square * part(12.0))
      .minimum(authority_rate * square * burn_time * part(48.0)),
    greatest: if peak > T::zero()
    {
      peak * half * (half - peak / authority_rate)
    }
    else
    {
      T::zero()
    },
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::guidance::descent::landing_guidance::LandingGuidance;
  use crate::guidance::descent::test_flight::Dice;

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

  /// m, from rest to rest in `time`, for accelerations in m/s^2 that follow
  /// each other in equal parts of the time and vary linearly in between; the
  /// last one is adjusted so that the speed at the end is zero.
  fn moved(accelerations: &[f64], time: f64) -> (f64, f64)
  {
    let step = time / (accelerations.len() - 1) as f64;
    let (mut place, mut speed) = (0.0, 0.0);
    for pair in accelerations.windows(2)
    {
      place += speed * step + (2.0 * pair[0] + pair[1]) * step * step / 6.0;
      speed += 0.5 * (pair[0] + pair[1]) * step;
    }
    (place, speed)
  }

  #[test]
  fn no_flight_goes_further_than_the_greatest_reach()
  {
    let time = 9.0;
    let parts = 360;
    let mut dice = Dice(4);
    for (authority, rate) in [(6.0, 1.0e6), (6.0, 2.0), (6.0, 5.0), (6.0, 1.0)]
    {
      let reach = divert_reach(authority, rate, time);
      // Up as fast as it goes, hold, down through zero, and back.
      let ramp = |t: f64| (rate * t).min(authority);
      let best: Vec<f64> = (0..=parts).map(|i| {
        let t = i as f64 / parts as f64 * time;
        let first = t.min(0.5 * time - t);
        let second = (t - 0.5 * time).min(time - t);
        if t <= 0.5 * time { ramp(first) } else { -ramp(second) }
      }).collect();
      let (place, speed) = moved(&best, time);
      assert!(speed.abs() < 1e-9);
      assert!((place - reach.greatest).abs() < 0.02 * reach.greatest,
        "{place} {}", reach.greatest);
      assert!(reach.within_limits < reach.greatest);

      // Any other history within the limits that ends at rest covers less.
      for _ in 0..100
      {
        let (a, b, c) = (dice.roll(), dice.roll(), dice.roll());
        let wave = |i: usize| {
          let phase =
            core::f64::consts::TAU * i as f64 / parts as f64;
          a * phase.sin() + b * (2.0 * phase).sin() + c * (3.0 * phase).sin()
        };
        let mut history: Vec<f64> = (0..=parts).map(wave).collect();
        let step = time / parts as f64;
        let steepest = history.windows(2)
          .map(|pair| (pair[1] - pair[0]).abs() / step)
          .fold(0.0, f64::max);
        let highest = history.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
        let factor = (authority / highest).min(rate / steepest);
        history.iter_mut().for_each(|x| *x *= factor);
        let (place, speed) = moved(&history, time);
        assert!(speed.abs() < 1e-6);
        assert!(place.abs() < reach.greatest);
      }
    }
  }

  #[test]
  fn the_reach_has_its_limits()
  {
    // Turning at once: A T^2 / 12 and A T^2 / 4. Slowly: j T^3 / 48 and / 32.
    let quick = divert_reach(6.0_f64, 1.0e30, 10.0);
    assert!((quick.within_limits - 50.0).abs() < 1e-9);
    assert!((quick.greatest - 150.0).abs() < 1e-9);
    let slow = divert_reach(1.0e30_f64, 0.96, 10.0);
    assert!((slow.within_limits - 20.0).abs() < 1e-9);
    assert!((slow.greatest - 30.0).abs() < 1e-9);
    for none in [divert_reach(0.0, 5.0, 10.0), divert_reach(5.0, 0.0, 10.0),
      divert_reach(5.0, 5.0, 0.0), divert_reach(0.0, 0.0, 10.0)]
    {
      assert_eq!((none.within_limits, none.greatest), (0.0, 0.0));
    }
  }

  #[test]
  fn the_landing_law_aims_at_every_site_within_the_reach()
  {
    // In a vertical descent, where the thrust is the level one.
    let (level, greatest, time, tilt) = (20.0, 30.0, 8.0, 0.4_f64);
    for tilt_rate in [0.05, 0.1, 0.2, 5.0]
    {
      let law =
        LandingGuidance::new(tilt, tilt, tilt_rate, 1.0, 0.3).unwrap();
      let authority = horizontal_authority(
        &[0.0, 0.0, level], &[0.0, 0.0, 1.0], &[1.0, 0.0, 0.0], greatest,
        tilt);
      let reach = divert_reach(authority, tilt_rate * level, time);
      let site = [reach.within_limits, 0.0, 0.0];
      let aim =
        law.reachable_aim(&site, &[0.0; 3], level, greatest, time);
      assert!((aim[0] - site[0]).abs() < 1e-9);
      // The turn alone holds the law at the same distance.
      let further = [2.0 * tilt_rate * level * time.powi(3) / 48.0, 0.0, 0.0];
      let aim =
        law.reachable_aim(&further, &[0.0; 3], level, greatest, time);
      let turn = tilt_rate * level * time.powi(3) / 48.0;
      let lean = authority * time * time / 3.0;
      assert!((aim[0] - turn.min(lean)).abs() < 1e-9);
    }
  }
}
