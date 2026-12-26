//! The temperature of a wall that takes no heat (note, section 3).
//!
//! Humble Eqs. 3.178 and 3.179 (pp. 131-132); r = Pr^(1/3) for a turbulent
//! boundary layer after Bartz, NASA CR-62615.
//! C++ twin: `Propulsion/LiquidRocketEngine/Cooling/AdiabaticWall.h`.

use cosmos_numerical::field::RealField;

/// r = Pr^(1/3): the share of its kinetic energy that a turbulent boundary
/// layer returns to the wall as heat. One for a Prandtl number of one.
pub fn recovery_factor<T: RealField>(prandtl_number: T) -> T
{
  prandtl_number.power(T::one() / T::from_f64(3.0))
}

/// T_aw = T_0 (r + (1 - r) / Theta) with Theta = 1 + (gamma - 1) M^2 / 2, K,
/// from the stagnation temperature in K. It lies between the static and the
/// stagnation temperature for r in [0, 1].
pub fn adiabatic_wall_temperature<T: RealField>(
  stagnation_temperature: T,
  heat_capacity_ratio: T,
  mach_number: T,
  recovery_factor: T) -> T
{
  let one = T::one();
  let theta =
    temperature_ratio_to_stagnation(heat_capacity_ratio, mach_number);
  stagnation_temperature
    * (recovery_factor + (one - recovery_factor) / theta)
}

/// Theta = T_0 / T = 1 + (gamma - 1) M^2 / 2.
pub(super) fn temperature_ratio_to_stagnation<T: RealField>(
  heat_capacity_ratio: T,
  mach_number: T) -> T
{
  T::one() + (heat_capacity_ratio - T::one()) / T::from_f64(2.0)
    * mach_number * mach_number
}

#[cfg(test)]
mod tests
{
  use super::super::test_support::assert_close;
  use super::*;

  /// The definition r = (T_aw - T) / (T_0 - T), turned around.
  #[test]
  fn recovers_the_recovery_factor()
  {
    for mach in [0.3, 1.0, 2.5, 6.0]
    {
      let (gamma, recovery) = (1.2, 0.87);
      let stagnation = 3500.0;
      let static_temperature = stagnation / (1.0 + 0.1 * mach * mach);
      let wall = adiabatic_wall_temperature(stagnation, gamma, mach, recovery);
      assert_close(
        (wall - static_temperature) / (stagnation - static_temperature),
        recovery, 1.0e-12);
    }
  }

  #[test]
  fn limits()
  {
    assert_eq!(recovery_factor(1.0), 1.0);
    // Humble p. 132 gives 0.91 up to Mach 4: a Prandtl number of 0.75.
    assert_close(recovery_factor(0.75), 0.91, 2.0e-3);
    assert_eq!(adiabatic_wall_temperature(3000.0, 1.2, 0.0, 0.9), 3000.0);
    assert_eq!(adiabatic_wall_temperature(3000.0, 1.2, 3.0, 1.0), 3000.0);
    let far = adiabatic_wall_temperature(3000.0, 1.2, 1.0e6, 0.9);
    assert_close(far, 2700.0, 1.0e-9);
    // At the throat the wall is within one percent of stagnation.
    let throat = adiabatic_wall_temperature(3000.0, 1.15, 1.0, 0.87);
    assert!(throat < 3000.0 && throat > 2970.0);
  }
}
