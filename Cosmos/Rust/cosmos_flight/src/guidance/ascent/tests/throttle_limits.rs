use super::assert_near;
use crate::guidance::ascent::{
  limited_throttle, smooth_minimum, AscentGuidanceError, LoadLimits,
};
use crate::guidance::engine_capability::EngineCapability;

fn engines() -> EngineCapability<f64>
{
  EngineCapability::new(8.5e7, 44.0, 2.5e4, 0.4, 1.0).unwrap()
}

fn limits() -> LoadLimits<f64>
{
  LoadLimits::new(3.5e4, 5.0e3, 30.0, 0.05).unwrap()
}

/// Eq. (6.5): the three properties that let it stand for a minimum.
#[test]
fn the_smooth_minimum_is_below_the_minimum_and_has_a_continuous_slope()
{
  let w = 0.1;
  for k in -40..=40
  {
    let (a, b) = (0.7 + 0.005 * k as f64, 0.7);
    let value = smooth_minimum(a, b, w);
    assert_eq!(value, smooth_minimum(b, a, w));
    assert!(value <= a.min(b));
    assert!(value >= a.min(b) - 0.25 * w - 1.0e-16);
    if (a - b).abs() >= w
    {
      assert_eq!(value, a.min(b));
    }
    // The slope from its formula in the note, against a central difference.
    let slope = if a <= b
    {
      1.0 - (w - (b - a)).max(0.0) / (2.0 * w)
    }
    else
    {
      (w - (a - b)).max(0.0) / (2.0 * w)
    };
    let h = 1.0e-6;
    let difference =
      (smooth_minimum(a + h, b, w) - smooth_minimum(a - h, b, w)) / (2.0 * h);
    assert_near(difference, slope, 6.0e-6, "slope");
  }
  assert_near(smooth_minimum(0.7, 0.7, w), 0.7 - 0.025, 1.0e-16, "at a = b");
}

/// Far from both limits nothing is lost. A limiter that cut the acceleration
/// throttle at one would lose a quarter of the fade here.
#[test]
fn far_from_the_limits_the_engines_run_at_full_throttle()
{
  let command = limited_throttle(&limits(), &engines(), 5.0e6, 1.0e5, 1.0e4);
  assert_eq!(command.throttle, 1.0);
  assert!(command.acceleration_limit_holds);
}

/// Eq. (6.1): full throttle where the fade begins, the least at the limit and
/// beyond, in between a slope that starts and ends at zero.
#[test]
fn the_throttle_falls_to_its_least_value_at_the_largest_pressure()
{
  let throttle = |q: f64|
    limited_throttle(&limits(), &engines(), 5.0e6, 2.0e4, q).throttle;
  assert_eq!(throttle(3.0e4), 1.0);
  assert_near(throttle(3.25e4), 0.7, 1.0e-15, "half way");
  assert_near(throttle(3.5e4), 0.4, 1.0e-15, "at the limit");
  assert_eq!(throttle(5.0e4), 0.4);
  let slope = |q: f64| (throttle(q + 1.0) - throttle(q - 1.0)) / 2.0;
  for q in [3.0e4, 3.5e4]
  {
    assert!(slope(q).abs() < 1.0e-6, "smooth at the ends of the fade");
  }
  // S' = 3/2 half way, the largest slope, which Eq. (6.3) uses.
  assert_near(slope(3.25e4), -0.6 * 1.5 / 5.0e3, 1.0e-10, "largest slope");
}

/// Eq. (6.4): once the acceleration rules, thrust over mass is the limit, in
/// air as in vacuum, and never more.
#[test]
fn thrust_over_mass_stays_at_its_limit()
{
  let engines = engines();
  for pressure in [0.0, 3.0e4]
  {
    let mut held = 0;
    for tonnes in 1200..4000
    {
      let mass = 1.0e3 * tonnes as f64;
      let command = limited_throttle(&limits(), &engines, mass, pressure, 0.0);
      let acceleration = engines.thrust(command.throttle, pressure) / mass;
      assert!(acceleration <= 30.0 * (1.0 + 1.0e-15), "{acceleration}");
      if (mass * 30.0 + pressure * 44.0) / 8.5e7 <= 1.0 - 0.05
      {
        assert_near(acceleration, 30.0, 1.0e-12, "held at the limit");
        held += 1;
      }
    }
    assert!(held > 1000);
  }
}

/// At 1000 t even the least throttle gives 34 m/s^2.
#[test]
fn it_says_when_no_throttle_holds_the_acceleration()
{
  let command = limited_throttle(&limits(), &engines(), 1.0e6, 0.0, 0.0);
  assert_eq!(command.throttle, 0.4);
  assert!(!command.acceleration_limit_holds);
}

#[test]
fn refuses_limits_that_limit_nothing()
{
  use AscentGuidanceError::{NotPositive, OutOfRange};
  let make = LoadLimits::<f64>::new;
  assert_eq!(make(0.0, 5.0e3, 30.0, 0.05),
    Err(NotPositive("largest_dynamic_pressure")));
  assert_eq!(make(3.5e4, -1.0, 30.0, 0.05),
    Err(NotPositive("dynamic_pressure_fade")));
  assert_eq!(make(3.5e4, 5.0e3, f64::NAN, 0.05),
    Err(NotPositive("largest_acceleration")));
  assert_eq!(make(3.5e4, 5.0e3, 30.0, 0.0), Err(NotPositive("throttle_fade")));
  assert_eq!(make(3.5e4, 3.6e4, 30.0, 0.05),
    Err(OutOfRange("dynamic_pressure_fade")));
}

/// The report changes where the least throttle gives the limit, 0.4 of 85 MN
/// over 30 m/s^2, and not before: between there and full throttle the engines
/// hold it.
#[test]
fn the_report_changes_at_the_least_throttle()
{
  let lightest = 0.4 * 8.5e7 / 30.0;
  for (part, holds) in [(1.001, true), (2.0, true), (0.999, false)]
  {
    let mass = part * lightest;
    let command = limited_throttle(&limits(), &engines(), mass, 0.0, 0.0);
    assert_eq!(command.acceleration_limit_holds, holds, "{mass}");
  }
}
