//! A liquid whose Gibbs energy is built from a measured density.
//!
//! RP-1 is a mixture without a published equation of state that fits here. Its
//! density is known as a function of temperature and pressure, and its heat
//! capacity at one pressure. The Gibbs energy that follows from both gives
//! every other property without contradiction.
//!
//! Derivation: `documents/derivations/CryogenicPropellantProperties.md`
//! section 11. C++ twin: `CompressedLiquid.h`.

use cosmos_numerical::field::RealField;

use super::fluid_state::{
  EquilibriumState, FluidState, Phase, TransportProperties};
use super::helmholtz_fluid::FluidLimits;
use super::transport::{
  rocket_propellant_1_conductivity, rocket_propellant_1_viscosity};
use super::{
  check_pressure, check_range, check_reach, finite_constant,
  positive_constant, temperature_of, Propellant, PropellantError};

/// The constants of the model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompressedLiquidConstants<T>
{
  /// beta_4 of the density at the reference pressure, kg/m^3.
  pub density_scale: T,
  /// beta_5, between 0 and 1.
  pub density_base: T,
  /// beta_6, K: above every temperature of the range.
  pub density_temperature: T,
  /// beta_7, between 0 and 1.
  pub density_exponent: T,
  /// C of the equation of Tait.
  pub tait_factor: T,
  /// The coefficients of B(T) in powers of the temperature, Pa, Pa/K, Pa/K^2.
  pub tait_pressure: [T; 3],
  /// p_0, Pa: where density and heat capacity are given.
  pub reference_pressure: T,
  /// The coefficients of the heat capacity at the reference pressure in powers
  /// of the temperature, J/(kg K) and J/(kg K^2).
  pub heat_capacity: [T; 2],
  /// K: enthalpy and entropy are zero here at the reference pressure.
  pub datum_temperature: T,
  /// A and B of the vapor pressure `exp(A - B/T)` in Pa, B in K.
  pub vapor_pressure: [T; 2],
  /// Lowest and highest temperature and highest pressure.
  pub limits: FluidLimits<T>,
}

/// The liquid RP-1 or a similar kerosene.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompressedLiquid<T>
{
  constants: CompressedLiquidConstants<T>,
}

impl<T: RealField> CompressedLiquid<T>
{
  pub fn new(constants: CompressedLiquidConstants<T>)
    -> Result<Self, PropellantError<T>>
  {
    let c = &constants;
    let one = T::one();
    positive_constant("density scale", c.density_scale)?;
    positive_constant("density base", c.density_base)?;
    positive_constant("density temperature", c.density_temperature)?;
    positive_constant("density exponent", c.density_exponent)?;
    positive_constant("Tait factor", c.tait_factor)?;
    positive_constant("reference pressure", c.reference_pressure)?;
    positive_constant("datum temperature", c.datum_temperature)?;
    positive_constant("lowest temperature", c.limits.lowest_temperature)?;
    positive_constant("highest pressure", c.limits.highest_pressure)?;
    for value in c.tait_pressure.iter().chain(&c.heat_capacity)
      .chain(&c.vapor_pressure)
    {
      finite_constant("polynomial coefficient", *value)?;
    }
    for (name, value) in [
      ("density base", c.density_base),
      ("density exponent", c.density_exponent),
    ]
    {
      if !(value < one)
      {
        return Err(PropellantError::InvalidConstant { name, value });
      }
    }
    if !(c.limits.highest_temperature > c.limits.lowest_temperature)
      || !(c.limits.highest_temperature < c.density_temperature)
    {
      return Err(PropellantError::InvalidConstant {
        name: "highest temperature", value: c.limits.highest_temperature });
    }
    positive_constant("slope of the vapor pressure", c.vapor_pressure[1])?;
    let liquid = Self { constants };
    // B(T) is a parabola: it is positive on the range if it is so at the ends
    // and at its vertex
    let [_, linear, square] = c.tait_pressure;
    let vertex = -linear / (square + square);
    for temperature in
      [c.limits.lowest_temperature, c.limits.highest_temperature, vertex]
    {
      if temperature >= c.limits.lowest_temperature
        && temperature <= c.limits.highest_temperature
      {
        positive_constant("Tait pressure", liquid.tait(temperature)[0])?;
        positive_constant(
          "heat capacity", liquid.reference_heat_capacity(temperature))?;
      }
    }
    // a density equation stretched too far gives a negative volume or a liquid
    // that is not stable
    for temperature in
      [c.limits.lowest_temperature, c.limits.highest_temperature]
    {
      for pressure in [c.reference_pressure, c.limits.highest_pressure]
      {
        let corner = liquid.properties(temperature, pressure);
        positive_constant("density at a corner of the range", corner.density)?;
        positive_constant(
          "isochoric heat capacity at a corner of the range",
          corner.isochoric_heat_capacity)?;
      }
    }
    Ok(liquid)
  }

  pub fn constants(&self) -> CompressedLiquidConstants<T>
  {
    self.constants
  }

  /// Specific volume at the reference pressure and its first two derivatives
  /// by temperature.
  fn reference_volume(&self, temperature: T) -> [T; 3]
  {
    let c = &self.constants;
    let one = T::one();
    let logarithm = c.density_base.natural_logarithm();
    let distance = one - temperature / c.density_temperature;
    let raised = distance.power(c.density_exponent);
    let volume = ((one + raised) * logarithm).exponential() / c.density_scale;
    // logarithmic slope and its derivative
    let slope = -logarithm * c.density_exponent * raised
      / (distance * c.density_temperature);
    let bend = logarithm * c.density_exponent * (c.density_exponent - one)
      * raised / (distance * distance * c.density_temperature
        * c.density_temperature);
    [volume, volume * slope, volume * (slope * slope + bend)]
  }

  /// B(T) in Pa and its first two derivatives.
  fn tait(&self, temperature: T) -> [T; 3]
  {
    let [constant, linear, square] = self.constants.tait_pressure;
    let twice = square + square;
    [
      constant + temperature * (linear + temperature * square),
      linear + twice * temperature,
      twice,
    ]
  }

  fn reference_heat_capacity(&self, temperature: T) -> T
  {
    let [constant, linear] = self.constants.heat_capacity;
    constant + linear * temperature
  }

  /// All properties at a temperature and a pressure (note 11.2).
  fn properties(&self, temperature: T, pressure: T) -> FluidState<T>
  {
    let c = &self.constants;
    let one = T::one();
    let two = T::from_f64(2.0);
    let factor = c.tait_factor;
    let [volume_0, volume_1, volume_2] = self.reference_volume(temperature);
    let [tait, tait_1, tait_2] = self.tait(temperature);
    let rise = pressure - c.reference_pressure;
    let high = pressure + tait;
    let low = c.reference_pressure + tait;
    let logarithm = (high / low).natural_logarithm();
    // the integral of v/v_0 over the pressure, and its derivatives by B
    let integral = (one + factor) * rise - factor * high * logarithm;
    let integral_1 = -factor * (logarithm - rise / low);
    let integral_2 = -factor * rise * rise / (high * low * low);
    // W and its derivatives by temperature
    let work = volume_0 * integral;
    let work_1 = volume_1 * integral + volume_0 * integral_1 * tait_1;
    let work_2 = volume_2 * integral + two * volume_1 * integral_1 * tait_1
      + volume_0 * (integral_2 * tait_1 * tait_1 + integral_1 * tait_2);
    let [constant, linear] = c.heat_capacity;
    let datum = c.datum_temperature;
    let enthalpy_0 = constant * (temperature - datum)
      + linear * (temperature * temperature - datum * datum) / two;
    let entropy_0 = constant * (temperature / datum).natural_logarithm()
      + linear * (temperature - datum);
    let compression = one - factor * logarithm;
    let volume = volume_0 * compression;
    let volume_by_pressure = -volume_0 * factor / high;
    let volume_by_temperature = volume_1 * compression
      + volume_0 * factor * tait_1 * rise / (high * low);
    let isobaric =
      self.reference_heat_capacity(temperature) - temperature * work_2;
    let isochoric = isobaric + temperature * volume_by_temperature
      * volume_by_temperature / volume_by_pressure;
    let pressure_density_derivative = -volume * volume / volume_by_pressure;
    let enthalpy = enthalpy_0 + work - temperature * work_1;
    FluidState {
      phase: Phase::Liquid,
      temperature,
      pressure,
      density: one / volume,
      specific_internal_energy: enthalpy - pressure * volume,
      specific_enthalpy: enthalpy,
      specific_entropy: entropy_0 - work_1,
      isochoric_heat_capacity: isochoric,
      isobaric_heat_capacity: isobaric,
      speed_of_sound:
        (isobaric / isochoric * pressure_density_derivative).square_root(),
      pressure_density_derivative,
      pressure_temperature_derivative:
        -volume_by_temperature / volume_by_pressure,
    }
  }

  /// The highest temperature in K at which the liquid exists at a pressure.
  fn hottest(&self, pressure: T) -> Result<T, PropellantError<T>>
  {
    let c = &self.constants;
    let [constant, slope] = c.vapor_pressure;
    let denominator = constant - pressure.natural_logarithm();
    let highest = c.limits.highest_temperature;
    let boiling = if denominator > T::zero()
    {
      (slope / denominator).minimum(highest)
    }
    else
    {
      highest
    };
    if !(boiling > c.limits.lowest_temperature)
    {
      return Err(PropellantError::BelowVaporPressure {
        pressure,
        vapor_pressure: self.saturated(c.limits.lowest_temperature),
      });
    }
    Ok(boiling)
  }

  /// Pa
  fn saturated(&self, temperature: T) -> T
  {
    let [constant, slope] = self.constants.vapor_pressure;
    (constant - slope / temperature).exponential()
  }

  fn find(
    &self, target: T, pressure: T, property: fn(&FluidState<T>) -> T)
    -> Result<FluidState<T>, PropellantError<T>>
  {
    let limits = &self.constants.limits;
    check_pressure(pressure, limits.highest_pressure)?;
    let lowest = limits.lowest_temperature;
    let highest = self.hottest(pressure)?;
    let value = |temperature: T| property(&self.properties(
      temperature, pressure));
    check_reach(target, value(lowest), value(highest))?;
    let temperature = temperature_of(
      target, lowest, highest, |temperature| Ok(value(temperature)))?;
    Ok(self.properties(temperature, pressure))
  }
}

impl<T: RealField> Propellant<T> for CompressedLiquid<T>
{
  fn state(&self, temperature: T, pressure: T)
    -> Result<FluidState<T>, PropellantError<T>>
  {
    let limits = &self.constants.limits;
    check_range(
      temperature, pressure, limits.lowest_temperature,
      limits.highest_temperature, limits.highest_pressure)?;
    let vapor_pressure = self.saturated(temperature);
    if pressure < vapor_pressure
    {
      return Err(PropellantError::BelowVaporPressure {
        pressure, vapor_pressure });
    }
    Ok(self.properties(temperature, pressure))
  }

  fn state_at_enthalpy(&self, specific_enthalpy: T, pressure: T)
    -> Result<EquilibriumState<T>, PropellantError<T>>
  {
    self.find(specific_enthalpy, pressure, |state| state.specific_enthalpy)
      .map(EquilibriumState::SinglePhase)
  }

  fn state_at_entropy(&self, specific_entropy: T, pressure: T)
    -> Result<EquilibriumState<T>, PropellantError<T>>
  {
    self.find(specific_entropy, pressure, |state| state.specific_entropy)
      .map(EquilibriumState::SinglePhase)
  }

  fn isentropic_enthalpy(&self, specific_entropy: T, pressure: T)
    -> Result<T, PropellantError<T>>
  {
    self.find(specific_entropy, pressure, |state| state.specific_entropy)
      .map(|state| state.specific_enthalpy)
  }

  fn vapor_pressure(&self, temperature: T) -> Result<T, PropellantError<T>>
  {
    let limits = &self.constants.limits;
    let (lowest, highest) =
      (limits.lowest_temperature, limits.highest_temperature);
    if !(temperature >= lowest) || !(temperature <= highest)
    {
      return Err(PropellantError::TemperatureOutOfRange {
        temperature, lowest, highest });
    }
    Ok(self.saturated(temperature))
  }

  fn transport_properties(&self, state: &FluidState<T>)
    -> TransportProperties<T>
  {
    let c = &self.constants;
    let reference_density =
      T::one() / self.reference_volume(state.temperature)[0];
    TransportProperties {
      dynamic_viscosity: rocket_propellant_1_viscosity(
        state.temperature, state.pressure, reference_density,
        c.reference_pressure),
      thermal_conductivity: rocket_propellant_1_conductivity(
        state.temperature, state.pressure),
    }
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::liquid_engine::propellants::substances::rocket_propellant_1;

  fn kerosene() -> CompressedLiquid<f64>
  {
    rocket_propellant_1().unwrap()
  }

  fn assert_close(found: f64, expected: f64, tolerance: f64)
  {
    assert!(
      (found / expected - 1.0).abs() < tolerance,
      "{found} instead of {expected}");
  }

  #[test]
  fn density_agrees_with_the_measurements_it_was_fitted_to()
  {
    // Outcalt et al. 2009, Table 2: K, Pa, kg/m^3
    let liquid = kerosene();
    for (temperature, pressure, density) in [
      (270.0, 40.00e6, 843.2), (270.0, 1.00e6, 822.4),
      (310.0, 20.01e6, 806.6), (350.0, 0.083e6, 763.3),
      (390.0, 40.01e6, 770.7), (430.0, 9.99e6, 716.0),
      (470.0, 40.00e6, 724.3), (470.0, 0.99e6, 670.0),
    ]
    {
      let state = liquid.state(temperature, pressure).unwrap();
      assert_close(state.density, density, 7.0e-4);
    }
  }

  #[test]
  fn speed_of_sound_agrees_with_a_measurement_that_is_not_used()
  {
    // Outcalt et al. 2009: the fit of the measured speed of sound at 0.083
    // MPa, 278 to 343 K. The model is lower, because its heat capacity is an
    // estimate.
    let liquid = kerosene();
    for (temperature, lowest, highest) in [
      (278.15, 0.023, 0.025), (293.15, 0.016, 0.019),
      (323.15, 0.007, 0.009), (343.15, 0.003, 0.005),
    ]
    {
      let measured = 2797.7044 - 6.154_668_5 * temperature
        + 3.819_581_7e-3 * temperature * temperature;
      let state = liquid.state(temperature, 0.083e6).unwrap();
      let deficit = 1.0 - state.speed_of_sound / measured;
      assert!(deficit > lowest && deficit < highest, "{deficit}");
    }
  }

  #[test]
  fn pressure_acts_as_on_a_similar_liquid()
  {
    // n-Dodecane, CoolProp 8.1.0: K, Pa, and c_p, c_v and speed of sound over
    // their values at the same temperature and 1 MPa. The second derivative of
    // the density of RP-1 decides here, which no measurement fixes above 470 K
    // or 40 MPa. So the last row differs by 12, 23 and 4 percent.
    let liquid = kerosene();
    for (temperature, pressure, expected, tolerances) in [
      (300.0, 1.0e8, [0.9952, 1.0307, 1.3454], [0.01, 0.035, 0.02]),
      (400.0, 1.0e8, [0.9789, 1.0209, 1.5924], [0.005, 0.02, 0.015]),
      (450.0, 3.0e7, [0.9785, 1.0043, 1.3293], [0.005, 0.015, 0.01]),
      (450.0, 1.0e8, [0.9696, 1.0173, 1.7946], [0.025, 0.06, 0.02]),
      (490.0, 4.0e7, [0.9673, 1.0047, 1.5562], [0.035, 0.09, 0.005]),
      (490.0, 1.0e8, [0.9604, 1.0146, 2.0309], [0.125, 0.23, 0.045]),
    ]
    {
      let low = liquid.state(temperature, 1.0e6).unwrap();
      let high = liquid.state(temperature, pressure).unwrap();
      for (found, (expected, tolerance)) in [
        high.isobaric_heat_capacity / low.isobaric_heat_capacity,
        high.isochoric_heat_capacity / low.isochoric_heat_capacity,
        high.speed_of_sound / low.speed_of_sound,
      ].into_iter().zip(expected.into_iter().zip(tolerances))
      {
        assert_close(found, expected, tolerance);
      }
    }
  }

  #[test]
  fn the_datum_and_the_heat_capacity_are_those_of_the_reference_pressure()
  {
    let liquid = kerosene();
    let state = liquid.state(298.15, 0.083e6).unwrap();
    assert_eq!(state.specific_enthalpy, 0.0);
    assert_eq!(state.specific_entropy, 0.0);
    // 0.388 + 0.00045 t in Btu/(lb F), t in F, over the root of the specific
    // gravity 60 F/60 F, NBS Miscellaneous Publication 97, Eq. 5
    let gravity = liquid.state(288.705_555_6, 0.083e6).unwrap().density
      / 999.016;
    let fahrenheit = 298.15 * 1.8 - 459.67;
    let expected =
      4186.8 * (0.388 + 0.000_45 * fahrenheit) / gravity.sqrt();
    assert_close(state.isobaric_heat_capacity, expected, 1.0e-6);
    // Sutton Table 7-1: 0.48 kcal/(kg K) at 298 K
    assert_close(state.isobaric_heat_capacity, 0.48 * 4186.8, 0.025);
  }

  #[test]
  fn vapor_pressure_passes_through_the_two_points_it_was_made_from()
  {
    // Sutton Table 7-1
    let liquid = kerosene();
    assert_close(liquid.vapor_pressure(344.0).unwrap(), 2000.0, 1.0e-5);
    assert_close(liquid.vapor_pressure(422.0).unwrap(), 23_000.0, 1.0e-5);
    // one atmosphere is reached inside his boiling range of 460 to 540 K
    assert!(liquid.vapor_pressure(460.0).unwrap() < 101_325.0);
    assert!(liquid.vapor_pressure(490.0).unwrap() > 101_325.0);
  }

  #[test]
  fn viscosity_rises_with_pressure_as_measured()
  {
    // NISTIR 6646, Table 12: MPa, K, and viscosity times density in
    // mPa s g/cm^3, of another batch; so each point is compared with the
    // low-pressure point of its temperature.
    let liquid = kerosene();
    let ratio = |pressure: f64, temperature: f64, product: f64|
    {
      let state = liquid.state(temperature, pressure * 1.0e6).unwrap();
      let viscosity = liquid.transport_properties(&state).dynamic_viscosity;
      viscosity * state.density / product
    };
    let cold = ratio(1.166_86, 297.30, 1.1368);
    let warm = ratio(1.0233, 400.06, 0.3070);
    // the batches differ by a tenth
    assert!(cold > 1.1 && cold < 1.2 && warm > 1.0 && warm < 1.1);
    for (pressure, temperature, product, reference) in [
      (65.7032, 295.23, 2.5287, cold), (31.5127, 295.78, 1.6851, cold),
      (11.3880, 297.23, 1.2843, cold), (68.1731, 400.08, 0.6202, warm),
      (29.4055, 400.06, 0.4335, warm),
    ]
    {
      assert_close(ratio(pressure, temperature, product), reference, 0.035);
    }
    // Outcalt et al. 2009, 293.15 K and 0.083 MPa: 2.21 mm^2/s to 1.5 percent
    let state = liquid.state(293.15, 0.083e6).unwrap();
    let kinematic =
      liquid.transport_properties(&state).dynamic_viscosity / state.density;
    assert_close(
      kinematic, 1.0e-6 * (2.170_38_f64
        / (293.15 / 273.15 - 0.424_087) - 2.567_15).exp(), 1.0e-12);
  }

  #[test]
  fn conductivity_agrees_with_the_points_it_was_fitted_to()
  {
    // NISTIR 6646, Table 10: K, MPa, W/(m K) with the correction for radiation
    for (temperature, pressure, conductivity) in [
      (301.798, 63.3444, 0.12695), (353.436, 66.4743, 0.12296),
      (402.27, 67.8698, 0.11682), (449.679, 49.9987, 0.10558),
      (503.16, 39.1892, 0.09555), (547.197, 20.5868, 0.08344),
    ]
    {
      // the last two are beyond the range of the density
      assert_close(
        rocket_propellant_1_conductivity(temperature, pressure * 1.0e6),
        conductivity, 0.038);
    }
  }

  #[test]
  fn states_outside_the_liquid_are_refused()
  {
    let liquid = kerosene();
    assert!(matches!(
      liquid.state(490.0, 1.0e5),
      Err(PropellantError::BelowVaporPressure { .. })));
    assert!(matches!(
      liquid.state(249.0, 1.0e6),
      Err(PropellantError::TemperatureOutOfRange { .. })));
    assert!(matches!(
      liquid.state(490.1, 1.0e6),
      Err(PropellantError::TemperatureOutOfRange { .. })));
    assert!(matches!(
      liquid.state(300.0, 1.1e8),
      Err(PropellantError::PressureOutOfRange { .. })));
    for (temperature, pressure) in [
      (f64::NAN, 1.0e6), (300.0, f64::NAN), (300.0, 0.0), (300.0, -1.0),
      (300.0, f64::INFINITY)]
    {
      assert!(liquid.state(temperature, pressure).is_err());
    }
    assert!(liquid.vapor_pressure(600.0).is_err());
    // heated until it would boil: at 1 bar this is at 489 K
    let boiling = liquid.state(489.0, 1.02e5).unwrap().specific_enthalpy;
    assert!(liquid.state_at_enthalpy(0.99 * boiling, 1.0e5).is_ok());
    assert!(matches!(
      liquid.state_at_enthalpy(1.05 * boiling, 1.0e5),
      Err(PropellantError::OutOfReach { .. })));
    assert!(matches!(
      liquid.state_at_enthalpy(f64::NAN, 1.0e5),
      Err(PropellantError::OutOfReach { .. })));
    assert!(matches!(
      liquid.state_at_enthalpy(0.0, 1.0),
      Err(PropellantError::BelowVaporPressure { .. })));
  }

  #[test]
  fn invalid_constants_are_refused()
  {
    let good = kerosene().constants();
    assert!(CompressedLiquid::new(good).is_ok());
    let refused = |change: fn(&mut CompressedLiquidConstants<f64>)|
    {
      let mut constants = good;
      change(&mut constants);
      CompressedLiquid::new(constants).is_err()
    };
    assert!(refused(|c| c.density_scale = 0.0));
    assert!(refused(|c| c.density_base = 1.0));
    assert!(refused(|c| c.density_exponent = 1.5));
    assert!(refused(|c| c.density_temperature = 480.0));
    // the heat capacity turns negative at 540 K and 74 MPa
    assert!(refused(|c| c.limits.highest_temperature = 550.0));
    assert!(refused(|c| c.tait_factor = -0.1));
    // The volume v0 [1 - C ln(...)] turns negative, whatever the heat capacity.
    assert!(refused(|c|
    {
      c.tait_factor = 4.0;
      c.heat_capacity = [1.0e9, 0.0];
    }));
    assert!(refused(|c| c.tait_pressure[0] = f64::NAN));
    // B(T) negative at the warm end
    assert!(refused(|c| c.tait_pressure[1] *= 1.2));
    assert!(refused(|c| c.heat_capacity[0] = -3000.0));
    assert!(refused(|c| c.reference_pressure = 0.0));
    assert!(refused(|c| c.datum_temperature = 0.0));
    assert!(refused(|c| c.vapor_pressure[1] = -1.0));
    assert!(refused(|c| c.limits.lowest_temperature = 560.0));
    assert!(refused(|c| c.limits.highest_pressure = f64::NAN));
    // B(T) = 1e4 (T - 370 K)^2 is positive at both ends and zero between them
    let mut constants = good;
    constants.tait_pressure = [1.0e4 * 370.0 * 370.0, -2.0e4 * 370.0, 1.0e4];
    assert!(matches!(
      CompressedLiquid::new(constants),
      Err(PropellantError::InvalidConstant { name: "Tait pressure", .. })));
  }
}
