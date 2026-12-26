//! Throttle that keeps dynamic pressure and acceleration within limits.
//! Derivation note, section 6. C++ twin: `ThrottleLimits.h`.

use super::{positive, AscentGuidanceError};
use crate::guidance::engine_capability::EngineCapability;
use cosmos_numerical::field::RealField;

/// What the structure stands, and how softly the throttle approaches it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoadLimits<T: RealField>
{
  /// Pa. At this dynamic pressure the engines run at their least throttle.
  pub largest_dynamic_pressure: T,
  /// Pa. The throttle starts to fall this far below the largest dynamic
  /// pressure. Eq. (6.3) gives the speed of the loop, which the lag of the
  /// engines bounds.
  pub dynamic_pressure_fade: T,
  /// m/s^2, of thrust over mass. The structure feels a little less, by the
  /// drag.
  pub largest_acceleration: T,
  /// The width in throttle over which one limit takes over from the other,
  /// Eq. (6.5).
  pub throttle_fade: T,
}

impl<T: RealField> LoadLimits<T>
{
  /// All positive; the fade of the dynamic pressure at most its largest value.
  /// A limit that does not matter is a large number.
  pub fn new(
    largest_dynamic_pressure: T,
    dynamic_pressure_fade: T,
    largest_acceleration: T,
    throttle_fade: T) -> Result<Self, AscentGuidanceError>
  {
    let limits = Self
    {
      largest_dynamic_pressure:
        positive(largest_dynamic_pressure, "largest_dynamic_pressure")?,
      dynamic_pressure_fade:
        positive(dynamic_pressure_fade, "dynamic_pressure_fade")?,
      largest_acceleration:
        positive(largest_acceleration, "largest_acceleration")?,
      throttle_fade: positive(throttle_fade, "throttle_fade")?,
    };
    if dynamic_pressure_fade > largest_dynamic_pressure
    {
      return Err(AscentGuidanceError::OutOfRange("dynamic_pressure_fade"));
    }
    Ok(limits)
  }
}

/// The throttle, and whether it is enough.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThrottleCommand<T: RealField>
{
  /// Between the least and the greatest throttle of the engines.
  pub throttle: T,
  /// False when thrust over mass exceeds its limit even at the least throttle.
  /// Engines then have to be shut down.
  pub acceleration_limit_holds: bool,
}

/// A minimum of two numbers with a continuous slope, Eq. (6.5): never above the
/// lesser one, equal to it once they differ by `width`, and below it by at most
/// a quarter of `width`.
pub fn smooth_minimum<T: RealField>(a: T, b: T, width: T) -> T
{
  let overlap =
    (width - (a - b).absolute_value()).maximum(T::zero());
  a.minimum(b) - overlap * overlap / (T::from_f64(4.0) * width)
}

/// The greatest throttle that respects both limits, Eqs. (6.1), (6.4) and
/// (6.6). `mass` in kg, `ambient_pressure` and `dynamic_pressure` in Pa.
pub fn limited_throttle<T: RealField>(
  limits: &LoadLimits<T>,
  engines: &EngineCapability<T>,
  mass: T,
  ambient_pressure: T,
  dynamic_pressure: T) -> ThrottleCommand<T>
{
  let zero = T::zero();
  let one = T::one();
  let range = engines.maximum_throttle - engines.minimum_throttle;
  let fade = (one
    + (dynamic_pressure - limits.largest_dynamic_pressure)
      / limits.dynamic_pressure_fade)
    .maximum(zero)
    .minimum(one);
  let step = fade * fade * (T::from_f64(3.0) - T::from_f64(2.0) * fade);
  let for_dynamic_pressure = engines.maximum_throttle - range * step;

  // Not `throttle_for_thrust`, which is held inside the range: cut off at the
  // greatest throttle, it would meet the other limit there and lower the
  // throttle all the way up.
  let for_acceleration = (mass * limits.largest_acceleration
    + ambient_pressure * engines.exit_area) / engines.vacuum_thrust;

  ThrottleCommand
  {
    throttle: smooth_minimum(
      for_dynamic_pressure, for_acceleration, limits.throttle_fade)
      .maximum(engines.minimum_throttle),
    acceleration_limit_holds: for_acceleration >= engines.minimum_throttle,
  }
}
