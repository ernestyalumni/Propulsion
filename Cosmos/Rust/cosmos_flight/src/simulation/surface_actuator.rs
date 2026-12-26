//! The actuator of an aerodynamic surface: a first-order lag behind the
//! command, a limit on the rate, and two stops. Its motion under a held command
//! is known in closed form. Note, section 5.3.
//!
//! C++ twin: `Flight/Simulation/SurfaceActuator.h`.

use cosmos_numerical::field::RealField;

use super::FlightVehicleError;

/// How the deflection of a flap or a fin follows its command.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceActuator<T: RealField>
{
  time_constant: T,
  rate_limit: T,
  lower_stop: T,
  upper_stop: T,
}

impl<T: RealField> SurfaceActuator<T>
{
  /// `time_constant` in s, `rate_limit` in rad/s, the stops in rad.
  pub fn new(
    time_constant: T,
    rate_limit: T,
    lower_stop: T,
    upper_stop: T) -> Result<Self, FlightVehicleError>
  {
    let is_positive = |x: T| x > T::zero() && x.is_finite();
    if !is_positive(time_constant) || !is_positive(rate_limit)
    {
      return Err(FlightVehicleError::InvalidSurfaceActuator);
    }
    if !lower_stop.is_finite() || !upper_stop.is_finite()
      || !(lower_stop < upper_stop)
    {
      return Err(FlightVehicleError::InvalidSurfaceActuator);
    }
    Ok(Self { time_constant, rate_limit, lower_stop, upper_stop })
  }

  /// s.
  pub fn time_constant(&self) -> T { self.time_constant }
  /// rad/s.
  pub fn rate_limit(&self) -> T { self.rate_limit }
  /// rad.
  pub fn lower_stop(&self) -> T { self.lower_stop }
  /// rad.
  pub fn upper_stop(&self) -> T { self.upper_stop }

  /// `deflection` moved between the stops. NaN stays NaN.
  pub fn within_stops(&self, deflection: T) -> T
  {
    deflection.maximum(self.lower_stop).minimum(self.upper_stop)
  }

  /// The deflection (rad) `duration` seconds after `deflection`, with the
  /// command held: equation (5.4) of the note. Exact, so two calls over half
  /// the time are one call over the whole.
  pub fn after(&self, deflection: T, command: T, duration: T) -> T
  {
    let target = self.within_stops(command);
    let distance = target - deflection;
    // Within this distance the lag alone asks for less than the rate limit.
    let near = self.rate_limit * self.time_constant;
    let far = distance.absolute_value() - near;
    if !(far > T::zero())
    {
      return target
        - distance * (-duration / self.time_constant).exponential();
    }
    let direction = if distance > T::zero() { T::one() } else { -T::one() };
    let slewing = far / self.rate_limit;
    if duration <= slewing
    {
      return deflection + direction * self.rate_limit * duration;
    }
    target
      - direction * near
        * (-(duration - slewing) / self.time_constant).exponential()
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  fn actuator() -> SurfaceActuator<f64>
  {
    SurfaceActuator::new(0.1, 0.5, -0.2, 1.4).unwrap()
  }

  /// `x' = clamp((u - x) / tau, +-V)` integrated with 2e5 small steps, a method
  /// that does not know the two arcs.
  #[test]
  fn the_closed_form_solves_the_limited_lag()
  {
    let actuator = actuator();
    for (start, command, duration) in [
      (0.0, 0.03, 0.2), (0.0, 0.9, 0.7), (0.0, 0.9, 1.9), (1.2, -5.0, 3.3),
      (0.3, 9.0, 2.5)]
    {
      let steps = 200_000;
      let step = duration / steps as f64;
      let target = f64::clamp(command, -0.2, 1.4);
      let mut deflection = start;
      for _ in 0..steps
      {
        let rate = |x: f64| ((target - x) / 0.1).clamp(-0.5, 0.5);
        let middle = deflection + 0.5 * step * rate(deflection);
        deflection += step * rate(middle);
      }
      let exact = actuator.after(start, command, duration);
      assert!((exact - deflection).abs() < 1.0e-9, "{exact} {deflection}");
    }
  }

  #[test]
  fn two_halves_are_one_whole_and_the_stops_hold()
  {
    let actuator = actuator();
    for (start, command) in
      [(0.0, 0.03), (0.0, 0.9), (1.4, -9.0), (-0.2, 7.0), (0.5, 0.5)]
    {
      for duration in [0.0, 0.01, 0.4, 1.7, 50.0]
      {
        let whole = actuator.after(start, command, duration);
        let half = actuator.after(start, command, 0.5 * duration);
        let halves = actuator.after(half, command, 0.5 * duration);
        assert!((whole - halves).abs() < 1.0e-15);
        assert!((-0.2..=1.4).contains(&whole));
        assert!((whole - start).abs() <= 0.5 * duration + 1.0e-15);
      }
      let end = actuator.after(start, command, 50.0);
      assert!((end - f64::clamp(command, -0.2, 1.4)).abs() < 1.0e-15);
    }
  }

  #[test]
  fn refuses_what_does_not_move()
  {
    for (time_constant, rate, lower, upper) in [
      (0.0, 0.5, -0.2, 0.2), (0.1, 0.0, -0.2, 0.2), (0.1, 0.5, 0.2, 0.2),
      (0.1, 0.5, 0.3, 0.2), (f64::NAN, 0.5, -0.2, 0.2),
      (0.1, f64::INFINITY, -0.2, 0.2), (0.1, 0.5, f64::NAN, 0.2),
      (0.1, 0.5, -0.2, f64::INFINITY)]
    {
      assert_eq!(
        SurfaceActuator::new(time_constant, rate, lower, upper),
        Err(FlightVehicleError::InvalidSurfaceActuator));
    }
  }
}
