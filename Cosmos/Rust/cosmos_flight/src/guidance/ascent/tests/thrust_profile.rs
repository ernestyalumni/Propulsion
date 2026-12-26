use super::assert_near;
use crate::guidance::ascent::ThrustProfile;
use crate::guidance::engine_capability::EngineCapability;

/// Six engines of 2.45 MN with 3560 m/s.
fn engines() -> EngineCapability<f64>
{
  EngineCapability::new(1.47e7, 12.0, 1.47e7 / 3560.0, 0.4, 1.0).unwrap()
}

/// All three arcs: 30 m/s^2 is reached at 490 t, the least throttle at 196 t.
fn profiles() -> [ThrustProfile<f64>; 5]
{
  [
    ThrustProfile::new(&engines(), 1.45e6, 30.0),
    ThrustProfile::new(&engines(), 1.45e6, 1.0e9),
    ThrustProfile::new(&engines(), 3.0e5, 30.0),
    ThrustProfile::new(&engines(), 1.5e5, 30.0),
    // One throttle only: no arc in the middle.
    ThrustProfile::new(
      &EngineCapability::new(1.47e7, 12.0, 4.0e3, 1.0, 1.0).unwrap(),
      1.45e6, 30.0),
  ]
}

/// Composite Simpson of a smooth function.
fn simpson(f: impl Fn(f64) -> f64, from: f64, to: f64) -> f64
{
  let n = 2000;
  let h = (to - from) / n as f64;
  let mut sum = f(from) + f(to);
  for k in 1..n
  {
    sum += if k % 2 == 1 { 4.0 } else { 2.0 } * f(from + k as f64 * h);
  }
  sum * h / 3.0
}

/// Eqs. (7.1) to (7.3) against quadrature of the acceleration, arc by arc.
#[test]
fn the_integrals_match_quadrature_across_all_arcs()
{
  for profile in &profiles()
  {
    let longest = profile.duration_for(9.0e3);
    for fraction in [0.01, 0.3, 0.8, 1.0]
    {
      let duration = fraction * longest;
      let quadrature = |power: i32|
      {
        let mut sum = 0.0;
        for arc in 0..3
        {
          let length = profile.arc_duration(arc, duration);
          let start = profile.start[arc];
          sum += simpson(
            |s| profile.arc_acceleration(arc, s) * (start + s).powi(power),
            0.0, length);
        }
        sum
      };
      let integrals = profile.integrals(duration);
      for (found, power) in [
        (integrals.velocity_change, 0),
        (integrals.first_moment, 1),
        (integrals.second_moment, 2),
      ]
      {
        let expected = quadrature(power);
        assert_near(found, expected, 1.0e-9 * expected, "moment");
      }
      // The spread is the second moment about the mean time.
      let mean = integrals.mean_time();
      assert!(mean > 0.0 && mean < duration);
      let expected = quadrature(2) - mean * mean * quadrature(0);
      assert_near(
        integrals.spread(), expected, 1.0e-8 * quadrature(2), "spread");
    }
  }
}

/// Eq. (7.4): moments of an arc short against the depletion time. The closed
/// forms lose all their digits there; the leading terms are those of a constant
/// acceleration, `a s, a s^2 / 2, a s^3 / 3`, times `1 + O(s / T1)`.
#[test]
fn a_short_burn_keeps_its_digits()
{
  let engines = engines();
  let profile = ThrustProfile::new(&engines, 1.45e6, 1.0e9);
  let depletion = profile.full_throttle_depletion_time;
  let acceleration = profile.acceleration(0.0);
  for x in [1.0e-3, 1.0e-6, 1.0e-9, 1.0e-12]
  {
    let s = x * depletion;
    let found = profile.integrals(s);
    // c = a T1, so l = a s (1 + x / 2), j = a s^2 (1 / 2 + x / 3) and
    // p = a s^3 (1 / 3 + x / 4), and the next terms are of the order x^2.
    let tolerance = x * x + 1.0e-14;
    for (moment, expected) in [
      (found.velocity_change, acceleration * s * (1.0 + x / 2.0)),
      (found.first_moment, acceleration * s * s * (0.5 + x / 3.0)),
      (found.second_moment, acceleration * s * s * s * (1.0 / 3.0 + x / 4.0)),
      (found.spread(), acceleration * s * s * s * (1.0 + x / 2.0) / 12.0),
    ]
    {
      assert_near(moment, expected, tolerance * expected, "moment");
    }
  }
  // Both sides of the switch from the series to the closed form.
  let [below, above] = [0.1 - 1.0e-12, 0.1 + 1.0e-12].map(
    |x| profile.integrals(x * depletion).second_moment);
  assert_near(below, above, 1.0e-10 * above, "switch");

  // In single precision ten seconds of burn are still known to six digits.
  let single = ThrustProfile::<f32>::new(
    &EngineCapability::new(1.47e7, 12.0, 1.47e7 / 3560.0, 0.4, 1.0).unwrap(),
    1.45e6, 1.0e9);
  let (exact, found) = (profile.integrals(10.0), single.integrals(10.0));
  assert_near(
    found.spread() as f64, exact.spread(), 2.0e-6 * exact.spread(), "f32");
}

/// No burn leaves less than e^-5 of the mass, however much is asked for.
#[test]
fn a_burn_ends_before_the_mass_does()
{
  for profile in &profiles()
  {
    let longest = profile.longest_duration();
    let least_mass = profile.mass * (-5.0_f64).exp();
    for change in [5.0 * 3675.0, 1.0e6, 1.0e300]
    {
      let duration = profile.duration_for(change);
      assert_eq!(duration, longest);
      assert_near(
        profile.mass_after(duration), least_mass, 1.0e-9 * least_mass, "mass");
    }
    assert!(profile.acceleration(longest).is_finite());
  }
}

#[test]
fn duration_and_velocity_change_are_inverse()
{
  for profile in &profiles()
  {
    for change in [1.0e-3, 5.0, 900.0, 3900.0, 5200.0, 6800.0, 9400.0]
    {
      let duration = profile.duration_for(change);
      let back = profile.integrals(duration).velocity_change;
      assert_near(back, change, 1.0e-10 * change + 1.0e-12, "velocity change");
      // The rocket equation, whatever the throttle does.
      assert_near(
        profile.mass_after(duration),
        profile.mass * (-change / profile.exhaust_velocity).exp(),
        1.0e-9 * profile.mass, "mass");
    }
  }
}

/// The acceleration does not jump where two arcs meet, the limit holds from
/// full throttle down to the least one, and the arcs start at the masses of the
/// note.
#[test]
fn the_arcs_join_at_the_limit()
{
  let profile = profiles()[0];
  let [_, second, third] = profile.start;
  let flow = 1.47e7 / 3560.0;
  assert_near(second, (1.45e6 - 4.9e5) / flow, 1.0e-10, "start of arc 2");
  assert_near(
    third - second, 3560.0 / 30.0 * 2.5_f64.ln(), 1.0e-10, "length of arc 2");
  assert_near(profile.mass_after(second), 4.9e5, 1.0e-7, "mass there");
  assert_near(profile.mass_after(third), 1.96e5, 1.0e-7, "mass there");
  for time in [second - 1.0e-9, second, 0.5 * (second + third), third - 1.0e-9,
    third]
  {
    assert_near(profile.acceleration(time), 30.0, 1.0e-6, "at the limit");
  }
  assert_near(profile.acceleration(0.0), 1.47e7 / 1.45e6, 1.0e-13, "now");
  assert!(profile.acceleration(third + 10.0) > 30.5);

  // A vehicle light enough starts in the second or in the third arc.
  let [_, _, light, lighter, _] = profiles();
  assert_eq!(light.start[1], 0.0);
  assert_eq!(light.acceleration(0.0), 30.0);
  assert_eq!(lighter.start[2], 0.0);
  assert_near(
    lighter.acceleration(0.0), 0.4 * 1.47e7 / 1.5e5, 1.0e-12, "least thrust");
}

/// The third order of -ln(1 - x) at x = 3/32, just below the bound of the
/// series, to 17 digits (Python 3 `decimal` with 50 digits). The closed form
/// would keep 12 of them.
#[test]
fn the_series_has_all_its_terms()
{
  let profile = ThrustProfile::new(&engines(), 1.45e6, 1.0e9);
  let depletion = profile.full_throttle_depletion_time;
  let c = profile.exhaust_velocity;
  let expected = c * depletion * depletion * 0.000_295_541_563_252_519_90;
  assert_near(
    profile.integrals(0.093_75 * depletion).second_moment, expected,
    1.0e-15 * expected, "second moment");
}
