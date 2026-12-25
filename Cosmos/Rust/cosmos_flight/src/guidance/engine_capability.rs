//! What the engines in use can do together, in the form guidance needs.

use super::GuidanceError;
use cosmos_numerical::field::RealField;

/// The engines of one phase as a single source of thrust along the body axis.
///
/// A nozzle that flows full gives `F = throttle F_vacuum - p_a A_e`, with
/// `throttle` the chamber pressure over the design chamber pressure. That is
/// the thrust equation of `cosmos_propulsion`'s nozzle module with the momentum
/// and exit-pressure terms, both proportional to chamber pressure, collected in
/// `F_vacuum`. A separated nozzle does better than this line; guidance then
/// errs on the side of asking for more throttle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineCapability<T: RealField>
{
  /// N, in vacuum at the design chamber pressure.
  pub vacuum_thrust: T,
  /// m^2, exit areas added up.
  pub exit_area: T,
  /// kg/s, at the design chamber pressure.
  pub mass_flow: T,
  /// Least and greatest chamber pressure over the design chamber pressure.
  pub minimum_throttle: T,
  pub maximum_throttle: T,
}

fn positive<T: RealField>(
  value: T,
  name: &'static str) -> Result<T, GuidanceError>
{
  if value > T::zero() && value.is_finite()
  {
    Ok(value)
  }
  else
  {
    Err(GuidanceError::NotPositive(name))
  }
}

impl<T: RealField> EngineCapability<T>
{
  pub fn new(
    vacuum_thrust: T,
    exit_area: T,
    mass_flow: T,
    minimum_throttle: T,
    maximum_throttle: T) -> Result<Self, GuidanceError>
  {
    if !(exit_area >= T::zero() && exit_area.is_finite())
    {
      return Err(GuidanceError::Negative("exit_area"));
    }
    let engines = Self
    {
      vacuum_thrust: positive(vacuum_thrust, "vacuum_thrust")?,
      exit_area,
      mass_flow: positive(mass_flow, "mass_flow")?,
      minimum_throttle: positive(minimum_throttle, "minimum_throttle")?,
      maximum_throttle: positive(maximum_throttle, "maximum_throttle")?,
    };
    if minimum_throttle > maximum_throttle
    {
      return Err(GuidanceError::ThrottleRange);
    }
    Ok(engines)
  }

  /// N, at a throttle setting and an ambient pressure in Pa.
  pub fn thrust(&self, throttle: T, ambient_pressure: T) -> T
  {
    throttle * self.vacuum_thrust - ambient_pressure * self.exit_area
  }

  /// The throttle that gives a thrust in N, held inside the throttle range.
  /// The engines cannot give less than the least throttle without shutting
  /// down, so a small demand returns more thrust than asked for.
  pub fn throttle_for_thrust(&self, thrust: T, ambient_pressure: T) -> T
  {
    ((thrust + ambient_pressure * self.exit_area) / self.vacuum_thrust)
      .maximum(self.minimum_throttle)
      .minimum(self.maximum_throttle)
  }

  /// m/s, vacuum thrust over mass flow. It does not depend on the throttle.
  pub fn vacuum_exhaust_velocity(&self) -> T
  {
    self.vacuum_thrust / self.mass_flow
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  // Round numbers for the test, not the data of an engine.
  fn engines() -> EngineCapability<f64>
  {
    EngineCapability::new(7.5e6, 4.0, 2.1e3, 0.4, 1.0).unwrap()
  }

  #[test]
  fn throttle_and_thrust_are_inverse_inside_the_range()
  {
    for ambient_pressure in [0.0, 610.0, 101_325.0]
    {
      for throttle in [0.4, 0.55, 0.83, 1.0]
      {
        let thrust = engines().thrust(throttle, ambient_pressure);
        let back = engines().throttle_for_thrust(thrust, ambient_pressure);
        assert!((back - throttle).abs() < 1.0e-15);
      }
    }
    // Sea-level air takes p_a A_e off the vacuum thrust: 101325 Pa on 4 m^2.
    assert_eq!(engines().thrust(1.0, 0.0) - engines().thrust(1.0, 101_325.0),
      405_300.0);
  }

  #[test]
  fn a_demand_outside_the_range_is_held_at_its_end()
  {
    assert_eq!(engines().throttle_for_thrust(0.0, 0.0), 0.4);
    assert_eq!(engines().throttle_for_thrust(1.0e9, 0.0), 1.0);
  }

  #[test]
  fn the_exhaust_velocity_obeys_the_momentum_equation()
  {
    let engines = engines();
    let flow = 0.7 * engines.mass_flow;
    assert!((engines.thrust(0.7, 0.0)
      - flow * engines.vacuum_exhaust_velocity()).abs() < 1.0e-9);
  }

  #[test]
  fn refuses_what_no_engine_can_be()
  {
    use GuidanceError::{Negative, NotPositive, ThrottleRange};
    let make = EngineCapability::<f64>::new;
    assert_eq!(make(0.0, 4.0, 2.1e3, 0.4, 1.0), Err(NotPositive("vacuum_thrust")));
    assert_eq!(make(f64::NAN, 4.0, 2.1e3, 0.4, 1.0),
      Err(NotPositive("vacuum_thrust")));
    assert_eq!(make(7.5e6, -4.0, 2.1e3, 0.4, 1.0), Err(Negative("exit_area")));
    assert_eq!(make(7.5e6, 4.0, f64::INFINITY, 0.4, 1.0),
      Err(NotPositive("mass_flow")));
    assert_eq!(make(7.5e6, 4.0, 2.1e3, 0.0, 1.0),
      Err(NotPositive("minimum_throttle")));
    assert_eq!(make(7.5e6, 4.0, 2.1e3, 1.1, 1.0), Err(ThrottleRange));
  }
}
