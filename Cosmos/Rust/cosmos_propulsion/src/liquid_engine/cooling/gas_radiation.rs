//! Heat radiated by the steam and the carbon dioxide of the burnt gas (note,
//! section 5).
//!
//! The two powers are the engineering correlations printed as Eqs. 3.9 and
//! 3.10 in Denies, MSc thesis, TU Delft (2015), from small oxygen/kerosene
//! chambers at 80 bar, without a statement of accuracy. ESTIMATE anywhere
//! else; the black body is the only firm bound.
//! C++ twin: `Propulsion/LiquidRocketEngine/Cooling/GasRadiation.h`.

use cosmos_numerical::field::RealField;

/// CODATA 2018, W/(m^2 K^4).
pub const STEFAN_BOLTZMANN_CONSTANT: f64 = 5.670374419e-8;

/// W/m^2 for steam at 1 bar m and 100 K in the correlation.
const STEAM_CONSTANT: f64 = 5.74;

/// The same for carbon dioxide.
const CARBON_DIOXIDE_CONSTANT: f64 = 4.0;

/// sigma T^4, W/m^2, from K.
pub fn black_body_heat_flux<T: RealField>(temperature: T) -> T
{
  let square = temperature * temperature;
  T::from_f64(STEFAN_BOLTZMANN_CONSTANT) * square * square
}

/// Heat flux in W/m^2 into a black, cold wall. Static temperature of the gas in
/// K, partial pressures in Pa, local radius of the chamber in m. Never more
/// than a black body of the temperature of the gas.
pub fn gas_radiative_heat_flux<T: RealField>(
  temperature: T,
  steam_partial_pressure: T,
  carbon_dioxide_partial_pressure: T,
  local_radius: T) -> T
{
  let bar = T::from_f64(1.0e5);
  let depth = |partial_pressure: T|
    (partial_pressure * local_radius / bar).power(T::from_f64(0.3));
  let emission = T::from_f64(STEAM_CONSTANT) * depth(steam_partial_pressure)
    + T::from_f64(CARBON_DIOXIDE_CONSTANT)
      * depth(carbon_dioxide_partial_pressure);
  let hundreds = temperature / T::from_f64(100.0);
  (emission * hundreds.power(T::from_f64(3.5)))
    .minimum(black_body_heat_flux(temperature))
}

#[cfg(test)]
mod tests
{
  use super::super::test_support::assert_close;
  use super::*;

  /// A gas without steam and carbon dioxide does not radiate.
  #[test]
  fn transparent_gas_radiates_nothing()
  {
    assert_eq!(gas_radiative_heat_flux(3500.0, 0.0, 0.0, 0.1), 0.0);
  }

  /// One bar meter of each at 100 K, where the powers are one. The black body
  /// would give 5.67 W/m^2 only, so the bound acts.
  #[test]
  fn constants_and_bound()
  {
    // Thin enough to stay below the bound: 0.001 bar m, 0.001^0.3 = 0.1258925.
    let thin = gas_radiative_heat_flux(100.0, 1.0e5, 0.0, 0.001);
    assert_close(thin, 5.74 * 0.125_892_541_179_416_73, 1.0e-14);
    let thin = gas_radiative_heat_flux(100.0, 0.0, 1.0e5, 0.001);
    assert_close(thin, 4.0 * 0.125_892_541_179_416_73, 1.0e-14);
    let thick = gas_radiative_heat_flux(100.0, 1.0e5, 1.0e5, 1.0);
    assert_close(thick, 5.670374419, 1.0e-14);
  }

  /// Hot, dense gas: 3700 K, 150 bar of steam, 45 bar of carbon dioxide,
  /// 0.17 m.
  /// (150 * 0.17)^0.3 = 2.6420, (45 * 0.17)^0.3 = 1.8412, 37^3.5 = 308112.
  #[test]
  fn large_chamber_by_hand()
  {
    let flux = gas_radiative_heat_flux(3700.0, 1.5e7, 4.5e6, 0.17);
    let by_hand = (5.74 * 2.6420 + 4.0 * 1.8412) * 308_112.0;
    assert_close(flux, by_hand, 1.0e-3);
    assert!(flux < black_body_heat_flux(3700.0));
  }
}
