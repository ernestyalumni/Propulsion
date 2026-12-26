//! Convective heating of the stagnation point of a blunt nose, and the
//! temperature at which its wall radiates it away. Note, section 10.
//!
//! C++ twin: `Aerodynamics/StagnationHeating.h`.

// `!(x > 0)` also refuses a value that is not a number.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use cosmos_atmosphere::gas::MOLAR_GAS_CONSTANT;
use cosmos_atmosphere::planetary_atmosphere::AtmosphereState;
use cosmos_numerical::field::RealField;

use crate::compressible_flow::stagnation_pressure_coefficient;
use crate::AerodynamicsError;

/// `K` of eq. (38) in kg/(s m^(3/2) atm^(1/2)). Sutton & Graves, NASA TR R-376,
/// Table II, p. 39: within 10 % of their solutions for 2.3 to 116 MJ/kg and
/// 0.001 to 100 atm.
pub const AIR_HEATING_COEFFICIENT: f64 = 0.1113;
pub const CARBON_DIOXIDE_HEATING_COEFFICIENT: f64 = 0.1210;
pub const NITROGEN_HEATING_COEFFICIENT: f64 = 0.1112;
/// Pa per standard atmosphere, exact.
pub const STANDARD_ATMOSPHERE: f64 = 101_325.0;
/// Stefan-Boltzmann constant, W/(m^2 K^4). NIST CODATA 2018, exact in the SI.
pub const STEFAN_BOLTZMANN_CONSTANT: f64 = 5.670374419e-8;

/// More steps than Newton's method needs: it starts within a factor of two.
const MAXIMUM_ITERATIONS: usize = 12;

/// The stagnation point of a spherical nose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StagnationPoint<T>
{
  /// `K / sqrt(101325)`, kg/(s m^(3/2) Pa^(1/2)).
  coefficient: T,
  nose_radius: T,
  emissivity: T,
}

impl<T: RealField> StagnationPoint<T>
{
  /// From `K` in kg/(s m^(3/2) atm^(1/2)), the radius of curvature of the nose
  /// in m, and the emissivity of the wall in (0, 1].
  pub fn new(heating_coefficient: T, nose_radius: T, emissivity: T)
    -> Result<Self, AerodynamicsError>
  {
    let positive = |x: T| x > T::zero() && x.is_finite();
    if !positive(heating_coefficient)
    {
      return Err(AerodynamicsError::CoefficientOutOfRange);
    }
    if !positive(nose_radius)
    {
      return Err(AerodynamicsError::NonPositiveLength);
    }
    if !(emissivity > T::zero() && emissivity <= T::one())
    {
      return Err(AerodynamicsError::EmissivityOutOfRange);
    }
    Ok(Self {
      coefficient: heating_coefficient
        / T::from_f64(STANDARD_ATMOSPHERE).square_root(),
      nose_radius,
      emissivity,
    })
  }

  /// Heat flux over enthalpy difference, kg/(m^2 s), and the heat capacity of
  /// the air, J/(kg K).
  fn conductance(&self, air: &AtmosphereState<T>, airspeed: T) -> (T, T)
  {
    let gamma = air.heat_capacity_ratio;
    let mach = airspeed / air.speed_of_sound;
    let pressure = air.pressure
      + T::from_f64(0.5) * air.density * airspeed * airspeed
        * stagnation_pressure_coefficient(mach, gamma);
    let heat_capacity = gamma / (gamma - T::one())
      * T::from_f64(MOLAR_GAS_CONSTANT) / air.molar_mass;
    (
      self.coefficient * (pressure / self.nose_radius).square_root(),
      heat_capacity,
    )
  }

  /// Convective heat flux into a wall of the given temperature in K, W/m^2,
  /// eqs. (38) and (39). Airspeed in m/s. Negative if the wall is hotter than
  /// the stagnating air.
  pub fn heat_flux(
    &self,
    air: &AtmosphereState<T>,
    airspeed: T,
    wall_temperature: T,
  ) -> T
  {
    let (conductance, heat_capacity) = self.conductance(air, airspeed);
    conductance * (T::from_f64(0.5) * airspeed * airspeed
      + heat_capacity * (air.temperature - wall_temperature))
  }

  /// Temperature in K at which the wall radiates all the convective heat it
  /// receives, eq. (40). Conduction, storage and radiation from outside are
  /// left out, so it tends to zero in a vacuum.
  pub fn equilibrium_wall_temperature(
    &self,
    air: &AtmosphereState<T>,
    airspeed: T,
  ) -> T
  {
    let (conductance, heat_capacity) = self.conductance(air, airspeed);
    let convective = conductance * heat_capacity;
    let received = conductance * (T::from_f64(0.5) * airspeed * airspeed
      + heat_capacity * air.temperature);
    let radiative = self.emissivity * T::from_f64(STEFAN_BOLTZMANN_CONSTANT);
    if received <= T::zero()
    {
      return T::zero();
    }
    // To the right of the root, and less than twice as far from zero.
    let mut temperature = (received / convective).minimum(
      (received / radiative).square_root().square_root());
    for _ in 0..MAXIMUM_ITERATIONS
    {
      let cube = temperature * temperature * temperature;
      let residual =
        radiative * cube * temperature + convective * temperature - received;
      let next = temperature
        - residual / (T::from_f64(4.0) * radiative * cube + convective);
      if !(next < temperature)
      {
        break;
      }
      temperature = next;
    }
    temperature
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use cosmos_atmosphere::earth::us_standard_atmosphere_1976;

  fn air(altitude: f64) -> AtmosphereState<f64>
  {
    us_standard_atmosphere_1976().state_at_altitude(altitude)
  }

  fn nose() -> StagnationPoint<f64>
  {
    StagnationPoint::new(AIR_HEATING_COEFFICIENT, 2.0, 0.85).unwrap()
  }

  /// At high speed the stagnation pressure is 0.92 rho V^2 for c_p/c_v = 1.4,
  /// so the flux is 1.748e-4 sqrt(0.92 rho / r) V^3 less the wall's share.
  #[test]
  fn the_flux_goes_with_the_cube_of_the_speed()
  {
    let state = air(65_000.0);
    let (speed, wall) = (7000.0, 1500.0);
    let flux = nose().heat_flux(&state, speed, wall);
    let coefficient = stagnation_pressure_coefficient(
      speed / state.speed_of_sound, state.heat_capacity_ratio);
    let share =
      1.0 + 2.0 * 1004.68 * (state.temperature - wall) / speed.powi(2);
    let expected = 1.7482e-4 * (0.5 * coefficient * state.density / 2.0).sqrt()
      * speed.powi(3) * share;
    // 8 Pa of ambient pressure against 3700 Pa
    assert!((flux / expected - 1.0).abs() < 2.0e-3, "{flux} {expected}");
  }

  /// `q = C sqrt(rho / r) V^3` with `p_s = rho V^2` and a cold wall. The
  /// constants are `K / (2 sqrt(101325))` by hand.
  #[test]
  fn each_gas_has_its_constant()
  {
    let mut state = air(50_000.0);
    let speed = 1.0e6;
    let coefficient = stagnation_pressure_coefficient(
      speed / state.speed_of_sound, state.heat_capacity_ratio);
    // so that the stagnation pressure is rho V^2 with a density of 0.01
    state.density = 0.02 / coefficient;
    for (gas, expected) in [
      (AIR_HEATING_COEFFICIENT, 1.748_263e-4),
      (CARBON_DIOXIDE_HEATING_COEFFICIENT, 1.900_628e-4),
      (NITROGEN_HEATING_COEFFICIENT, 1.746_693e-4)]
    {
      let point = StagnationPoint::new(gas, 0.25, 1.0).unwrap();
      let flux = point.heat_flux(&state, speed, 0.0);
      let cubed = expected * (0.01_f64 / 0.25).sqrt() * speed.powi(3);
      assert!((flux / cubed - 1.0).abs() < 2.0e-6, "{gas}: {}", flux / cubed);
    }
  }

  /// `sigma = 2 pi^5 k^4 / (15 h^3 c^2)` from the constants that define the SI.
  #[test]
  fn the_radiation_constant_follows_from_the_si()
  {
    let (k, h, c): (f64, f64, f64) =
      (1.380_649e-23, 6.626_070_15e-34, 299_792_458.0);
    let sigma = 2.0 * core::f64::consts::PI.powi(5) * k.powi(4)
      / (15.0 * h.powi(3) * c * c);
    assert!((STEFAN_BOLTZMANN_CONSTANT / sigma - 1.0).abs() < 1.0e-10);
  }

  /// The heat capacity belongs to the gas: `c_p T = a^2 / (gamma - 1)`. A wall
  /// at rest takes `K sqrt(p / r) c_p (T - T_w)`.
  #[test]
  fn a_heavy_gas_has_a_small_heat_capacity()
  {
    // carbon dioxide on Mars
    let (gamma, molar_mass, temperature) = (1.29, 0.044_01, 210.0);
    let sound_squared =
      gamma * MOLAR_GAS_CONSTANT * temperature / molar_mass;
    let pressure = 600.0;
    let gas = AtmosphereState {
      temperature, pressure, molar_mass,
      density: gamma * pressure / sound_squared,
      heat_capacity_ratio: gamma,
      speed_of_sound: sound_squared.sqrt(),
      dynamic_viscosity: 1.1e-5,
      mean_free_path: 6.0e-6,
    };
    let nose = StagnationPoint::new(
      CARBON_DIOXIDE_HEATING_COEFFICIENT, 2.0, 0.85).unwrap();
    let expected = 0.1210 * (pressure / 101_325.0 / 2.0).sqrt()
      * sound_squared / (gamma - 1.0) * (1.0 - 300.0 / temperature);
    let flux = nose.heat_flux(&gas, 0.0, 300.0);
    assert!((flux / expected - 1.0).abs() < 1.0e-12, "{flux} {expected}");
  }

  #[test]
  fn the_wall_radiates_what_it_receives()
  {
    for (altitude, speed) in
      [(0.0, 0.0), (0.0, 80.0), (30.0e3, 2000.0), (70.0e3, 7500.0),
        (120.0e3, 7800.0), (400.0e3, 7700.0)]
    {
      let state = air(altitude);
      let temperature = nose().equilibrium_wall_temperature(&state, speed);
      let radiated =
        0.85 * STEFAN_BOLTZMANN_CONSTANT * temperature.powi(4);
      let flux = nose().heat_flux(&state, speed, temperature);
      let size = nose().heat_flux(&state, speed, 0.0);
      assert!((radiated - flux).abs() < 1.0e-13 * size,
        "{altitude} {speed}: {temperature}");
    }
  }

  #[test]
  fn the_wall_is_cooler_than_the_air_that_stagnates()
  {
    let state = air(60_000.0);
    let mut previous = 0.0;
    for i in 1..80
    {
      let speed = 100.0 * i as f64;
      let temperature = nose().equilibrium_wall_temperature(&state, speed);
      let stagnating = state.temperature + 0.5 * speed * speed / 1004.68;
      assert!(temperature > previous && temperature < stagnating);
      previous = temperature;
    }
    // a blunter nose is cooler: the flux falls as the root of the radius
    let sharp =
      StagnationPoint::new(AIR_HEATING_COEFFICIENT, 0.5, 0.85).unwrap();
    assert!((sharp.heat_flux(&state, 7000.0, 300.0)
      / nose().heat_flux(&state, 7000.0, 300.0) - 2.0).abs() < 1.0e-14);
  }

  #[test]
  fn extremes_stay_finite()
  {
    let mut state = air(100_000.0);
    state.pressure = 0.0;
    state.density = 0.0;
    assert_eq!(nose().equilibrium_wall_temperature(&state, 7000.0), 0.0);
    assert_eq!(nose().heat_flux(&state, 7000.0, 300.0), 0.0);
    let single = us_standard_atmosphere_1976::<f32>().state_at_altitude(70.0e3);
    let nose_in_single =
      StagnationPoint::new(0.1113_f32, 2.0, 0.85).unwrap();
    let warm =
      nose_in_single.equilibrium_wall_temperature(&single, 7500.0) as f64;
    let expected = nose().equilibrium_wall_temperature(&air(70.0e3), 7500.0);
    assert!((warm / expected - 1.0).abs() < 1.0e-5);
  }

  #[test]
  fn a_nose_has_a_radius_and_an_emissivity()
  {
    use AerodynamicsError::*;
    let new = StagnationPoint::<f64>::new;
    assert_eq!(new(0.0, 1.0, 0.8), Err(CoefficientOutOfRange));
    assert_eq!(new(0.1, 0.0, 0.8), Err(NonPositiveLength));
    assert_eq!(new(0.1, 1.0, 0.0), Err(EmissivityOutOfRange));
    assert_eq!(new(0.1, 1.0, 1.1), Err(EmissivityOutOfRange));
    assert_eq!(new(0.1, 1.0, f64::NAN), Err(EmissivityOutOfRange));
  }
}
