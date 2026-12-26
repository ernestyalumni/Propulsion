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
      ("density base", c.density_base), ("density exponent", c.density_exponent)]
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
