//! The air around the vehicle and the temperature of its wall.
//!
//! C++ twin: `Aerodynamics/Environment.h`.

// `!(x > 0)` also refuses a value that is not a number.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use cosmos_atmosphere::planetary_atmosphere::AtmosphereState;
use cosmos_numerical::field::RealField;

use crate::AerodynamicsError;

/// Share of the kinetic energy that a turbulent boundary layer returns to an
/// insulated wall as temperature. Hopkins, NASA TN D-6945, 1972.
pub const TURBULENT_RECOVERY_FACTOR: f64 = 0.88;

/// The undisturbed air and the wall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AerodynamicEnvironment<T: RealField>
{
  /// The air far from the vehicle.
  pub atmosphere: AtmosphereState<T>,
  /// K. It enters the skin friction and the momentum of re-emitted molecules.
  pub wall_temperature: T,
}

impl<T: RealField> AerodynamicEnvironment<T>
{
  /// From the state of the air and the wall temperature in K.
  pub fn new(atmosphere: AtmosphereState<T>, wall_temperature: T)
    -> Result<Self, AerodynamicsError>
  {
    if !(wall_temperature > T::zero() && wall_temperature.is_finite())
    {
      return Err(AerodynamicsError::WallTemperatureOutOfRange);
    }
    Ok(Self { atmosphere, wall_temperature })
  }

  /// With a wall that takes no heat from a turbulent boundary layer at the
  /// airspeed given in m/s. For ascent; at entry speeds the wall radiates, and
  /// `stagnation_heating` gives its temperature.
  pub fn with_insulated_wall(atmosphere: AtmosphereState<T>, airspeed: T)
    -> Self
  {
    let mach = airspeed / atmosphere.speed_of_sound;
    let rise = T::from_f64(0.5 * TURBULENT_RECOVERY_FACTOR)
      * (atmosphere.heat_capacity_ratio - T::one()) * mach * mach;
    Self {
      atmosphere,
      wall_temperature: atmosphere.temperature * (T::one() + rise),
    }
  }

  /// Wall temperature over air temperature.
  pub fn wall_temperature_ratio(&self) -> T
  {
    self.wall_temperature / self.atmosphere.temperature
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use cosmos_atmosphere::earth::us_standard_atmosphere_1976;

  #[test]
  fn an_insulated_wall_is_warmer_than_the_air()
  {
    let air = us_standard_atmosphere_1976::<f64>().state_at_altitude(11_000.0);
    let rest = AerodynamicEnvironment::with_insulated_wall(air, 0.0);
    assert_eq!(rest.wall_temperature, air.temperature);
    let fast = AerodynamicEnvironment::with_insulated_wall(
      air, 2.0 * air.speed_of_sound);
    // 1 + 0.88 * 0.2 * 4
    assert!((fast.wall_temperature_ratio() - 1.704).abs() < 1.0e-14);
  }

  #[test]
  fn a_wall_has_a_temperature()
  {
    let air = us_standard_atmosphere_1976::<f64>().state_at_altitude(0.0);
    for temperature in [0.0, -3.0, f64::NAN, f64::INFINITY]
    {
      assert_eq!(
        AerodynamicEnvironment::new(air, temperature),
        Err(AerodynamicsError::WallTemperatureOutOfRange));
    }
    assert!(AerodynamicEnvironment::new(air, 300.0).is_ok());
  }
}
