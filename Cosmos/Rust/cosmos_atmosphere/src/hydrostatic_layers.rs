//! A perfect gas in hydrostatic equilibrium with a piecewise-linear
//! temperature, in closed form, for any planet.
//!
//! Derivation: `documents/derivations/PlanetaryAtmospheres.md`, section 4.
//! In geopotential altitude H the pressure obeys dp/dH = -kappa p / T_M. One
//! formula covers every lapse rate, zero included. The equation is homogeneous
//! in p, so a solution may be multiplied by a constant.
//! C++ twin: `Atmosphere/HydrostaticLayers.h`.

// `!(x > 0)` also refuses a value that is not a number.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use crate::gas::PerfectGas;
use cosmos_numerical::field::RealField;

/// Capacity of `HydrostaticLayers`. The U.S. Standard Atmosphere has 7.
pub const MAXIMUM_LAYERS: usize = 16;

/// A column of gas that cannot be built.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HydrostaticError
{
  NonPositiveStandardGravity,
  NonPositiveEffectiveRadius,
  /// No layer, or more than `MAXIMUM_LAYERS`.
  LayerCountOutOfRange,
  /// The bases are not finite or do not increase.
  BasesNotIncreasing,
  /// A temperature at a base is not positive and finite, or a lapse rate is not
  /// finite.
  NonPositiveTemperature,
  NonPositivePressure,
}

/// A layer in which the molecular-scale temperature is linear.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer<T: RealField>
{
  /// Geopotential altitude of the bottom, m.
  pub base_altitude: T,
  /// dT_M / dH, K/m, positive when it warms upward.
  pub lapse_rate: T,
}

/// A point of a temperature profile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemperaturePoint<T: RealField>
{
  /// Geopotential altitude, m.
  pub altitude: T,
  /// Molecular-scale temperature, K.
  pub temperature: T,
}

/// What hydrostatic equilibrium fixes at one altitude.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HydrostaticState<T: RealField>
{
  /// T_M = T M0 / M, K.
  pub molecular_scale_temperature: T,
  /// Pa.
  pub pressure: T,
}

/// A static column of perfect gas, layer by layer. The first layer extends
/// downward without limit and the last one upward.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HydrostaticLayers<T: RealField>
{
  gas: PerfectGas<T>,
  effective_radius: T,
  /// kappa = g0 M0 / R, K/m.
  gravity_over_gas_constant: T,
  layer_count: usize,
  base_altitude: [T; MAXIMUM_LAYERS],
  lapse_rate: [T; MAXIMUM_LAYERS],
  base_temperature: [T; MAXIMUM_LAYERS],
  base_pressure: [T; MAXIMUM_LAYERS],
}

/// H = r0 z / (r0 + z), m, from the geometric altitude z in m. Gravity
/// g0 (r0 / (r0 + z))^2 does the work g0 H in lifting unit mass to z.
pub fn geopotential_altitude<T: RealField>(
  effective_radius: T,
  geometric_altitude: T) -> T
{
  effective_radius * geometric_altitude
    / (effective_radius + geometric_altitude)
}

/// z = r0 H / (r0 - H), m, the inverse of `geopotential_altitude`.
pub fn geometric_altitude<T: RealField>(
  effective_radius: T,
  geopotential_altitude: T) -> T
{
  effective_radius * geopotential_altitude
    / (effective_radius - geopotential_altitude)
}

/// ln(1 + x) / x, and 1 at x = 0, to one unit of round-off for x > -1.
///
/// 1 + x is rounded, so the logarithm belongs to a nearby argument. Dividing by
/// that argument instead of x keeps the pair consistent. An optimizer that
/// simplifies (1 + x) - 1 breaks this.
fn logarithm_quotient<T: RealField>(x: T) -> T
{
  let sum = T::one() + x;
  let rounded = sum - T::one();
  if rounded == T::zero()
  {
    return T::one();
  }
  sum.natural_logarithm() / rounded
}

/// Index of the last of the increasing `values` that is not above `x`; 0 when
/// all are above it or `x` is not a number. There must be at least one value.
pub(crate) fn last_not_above<T: RealField>(values: &[T], x: T) -> usize
{
  let mut low = 0;
  let mut high = values.len();
  while high - low > 1
  {
    let middle = low + (high - low) / 2;
    if values[middle] <= x
    {
      low = middle;
    }
    else
    {
      high = middle;
    }
  }
  low
}

impl<T: RealField> HydrostaticLayers<T>
{
  /// From g0 in m/s^2 and r0 in m, which define geopotential altitude, the
  /// layers from the bottom up, and the molecular-scale temperature in K and
  /// pressure in Pa at the first base.
  pub fn new(
    gas: &PerfectGas<T>,
    standard_gravity: T,
    effective_radius: T,
    layers: &[Layer<T>],
    base_temperature: T,
    base_pressure: T) -> Result<Self, HydrostaticError>
  {
    let zero = T::zero();
    if !(standard_gravity > zero && standard_gravity.is_finite())
    {
      return Err(HydrostaticError::NonPositiveStandardGravity);
    }
    if !(effective_radius > zero && effective_radius.is_finite())
    {
      return Err(HydrostaticError::NonPositiveEffectiveRadius);
    }
    if layers.is_empty() || layers.len() > MAXIMUM_LAYERS
    {
      return Err(HydrostaticError::LayerCountOutOfRange);
    }
    if !(base_pressure > zero && base_pressure.is_finite())
    {
      return Err(HydrostaticError::NonPositivePressure);
    }

    let mut column = Self {
      gas: *gas,
      effective_radius,
      gravity_over_gas_constant:
        standard_gravity * gas.molar_mass() / gas.molar_gas_constant(),
      layer_count: layers.len(),
      base_altitude: [zero; MAXIMUM_LAYERS],
      lapse_rate: [zero; MAXIMUM_LAYERS],
      base_temperature: [zero; MAXIMUM_LAYERS],
      base_pressure: [zero; MAXIMUM_LAYERS],
    };
    let mut state = HydrostaticState {
      molecular_scale_temperature: base_temperature,
      pressure: base_pressure,
    };
    for (i, layer) in layers.iter().enumerate()
    {
      if !layer.base_altitude.is_finite()
      {
        return Err(HydrostaticError::BasesNotIncreasing);
      }
      if i > 0
      {
        if !(layer.base_altitude > layers[i - 1].base_altitude)
        {
          return Err(HydrostaticError::BasesNotIncreasing);
        }
        state = column.state_in_layer(i - 1, layer.base_altitude);
      }
      let temperature = state.molecular_scale_temperature;
      if !(temperature > zero && temperature.is_finite()
        && layer.lapse_rate.is_finite())
      {
        return Err(HydrostaticError::NonPositiveTemperature);
      }
      column.base_altitude[i] = layer.base_altitude;
      column.lapse_rate[i] = layer.lapse_rate;
      column.base_temperature[i] = temperature;
      column.base_pressure[i] = state.pressure;
    }
    Ok(column)
  }

  /// The column whose temperature is linear between the given points, from the
  /// bottom up, and constant above the last. `base_pressure` in Pa is that at
  /// the first point.
  pub fn through_temperatures(
    gas: &PerfectGas<T>,
    standard_gravity: T,
    effective_radius: T,
    points: &[TemperaturePoint<T>],
    base_pressure: T) -> Result<Self, HydrostaticError>
  {
    if points.is_empty() || points.len() > MAXIMUM_LAYERS
    {
      return Err(HydrostaticError::LayerCountOutOfRange);
    }
    let mut layers =
      [Layer { base_altitude: T::zero(), lapse_rate: T::zero() };
        MAXIMUM_LAYERS];
    for (i, point) in points.iter().enumerate()
    {
      if !(point.temperature > T::zero() && point.temperature.is_finite())
      {
        return Err(HydrostaticError::NonPositiveTemperature);
      }
      layers[i].base_altitude = point.altitude;
      if let Some(above) = points.get(i + 1)
      {
        if !(above.altitude > point.altitude)
        {
          return Err(HydrostaticError::BasesNotIncreasing);
        }
        layers[i].lapse_rate = (above.temperature - point.temperature)
          / (above.altitude - point.altitude);
      }
    }
    Self::new(
      gas, standard_gravity, effective_radius, &layers[..points.len()],
      points[0].temperature, base_pressure)
  }

  /// The same temperatures with the pressure, in Pa, given at a geopotential
  /// altitude in m anywhere in the column.
  pub fn with_pressure_at(
    &self,
    geopotential_altitude: T,
    pressure: T) -> Result<Self, HydrostaticError>
  {
    let factor = pressure / self.state(geopotential_altitude).pressure;
    if !(pressure > T::zero() && factor > T::zero() && factor.is_finite())
    {
      return Err(HydrostaticError::NonPositivePressure);
    }
    Ok(self.scaled(factor))
  }

  /// Every pressure times a constant.
  pub(crate) fn scaled(&self, factor: T) -> Self
  {
    let mut column = *self;
    for pressure in &mut column.base_pressure
    {
      *pressure = *pressure * factor;
    }
    column
  }

  /// The gas of the column.
  pub fn gas(&self) -> &PerfectGas<T> { &self.gas }

  /// r0 of the geopotential altitude, m.
  pub fn effective_radius(&self) -> T { self.effective_radius }

  /// Temperature and pressure at a geopotential altitude in m. Where the first
  /// or the last layer extends below absolute zero the temperature is negative
  /// and the pressure is not a number.
  pub fn state(&self, geopotential_altitude: T) -> HydrostaticState<T>
  {
    let layer = last_not_above(
      &self.base_altitude[..self.layer_count], geopotential_altitude);
    self.state_in_layer(layer, geopotential_altitude)
  }

  /// p = p_b exp(-(kappa D / T_b) ln(1 + X) / X), D = H - H_b, X = L D / T_b.
  fn state_in_layer(&self, layer: usize, geopotential_altitude: T)
    -> HydrostaticState<T>
  {
    let height = geopotential_altitude - self.base_altitude[layer];
    let base_temperature = self.base_temperature[layer];
    let warming = self.lapse_rate[layer] * height;
    let exponent = self.gravity_over_gas_constant * height / base_temperature
      * logarithm_quotient(warming / base_temperature);
    HydrostaticState {
      molecular_scale_temperature: base_temperature + warming,
      pressure: self.base_pressure[layer] * (-exponent).exponential(),
    }
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::gas::{SutherlandViscosity, AVOGADRO_CONSTANT, MOLAR_GAS_CONSTANT};
  use crate::planet::{gravitational_acceleration, Planet};
  use cosmos_numerical::ode::runge_kutta::classical_4::runge_kutta_4_step;

  fn gas(molar_mass: f64) -> PerfectGas<f64>
  {
    PerfectGas::new(
      MOLAR_GAS_CONSTANT, AVOGADRO_CONSTANT, molar_mass, 1.4,
      SutherlandViscosity::new(1.458e-6, 110.4).unwrap(), 3.65e-10).unwrap()
  }

  fn point(altitude: f64, temperature: f64) -> TemperaturePoint<f64>
  {
    TemperaturePoint { altitude, temperature }
  }

  struct Case
  {
    gas: PerfectGas<f64>,
    gravity: f64,
    radius: f64,
    points: Vec<TemperaturePoint<f64>>,
    pressure: f64,
  }

  impl Case
  {
    fn column(&self) -> HydrostaticLayers<f64>
    {
      HydrostaticLayers::through_temperatures(
        &self.gas, self.gravity, self.radius, &self.points, self.pressure)
        .unwrap()
    }
  }

  /// An Earth-like and a Mars-like column. The numbers are round and serve as
  /// arguments of the theorem, not as data about either planet.
  fn cases() -> [Case; 2]
  {
    [
      Case {
        gas: gas(0.029),
        gravity: 9.8,
        radius: 6.36e6,
        points: vec![
          point(0.0, 290.0), point(1.1e4, 215.0), point(2.0e4, 215.0),
          point(4.7e4, 270.0), point(5.1e4, 270.0), point(8.5e4, 187.0)],
        pressure: 1.0e5,
      },
      Case {
        gas: gas(0.0434),
        gravity: 3.73,
        radius: 3.39e6,
        points: vec![
          point(-8.0e3, 235.0), point(0.0, 215.0), point(5.0e3, 218.0),
          point(4.0e4, 150.0), point(9.0e4, 130.0)],
        pressure: 1200.0,
      },
    ]
  }

  /// Pressure at the last point of a case by classical Runge-Kutta, `steps` in
  /// each layer, from dp/dz = -g(z) rho in the coordinate z that `coordinate`
  /// gives for a geopotential altitude. The closed form is not used.
  fn integrated_pressure(
    case: &Case,
    steps: usize,
    coordinate: impl Fn(f64) -> f64,
    geopotential: impl Fn(f64) -> f64,
    gravity: impl Fn(f64) -> f64) -> f64
  {
    let mut pressure = case.pressure;
    for pair in case.points.windows(2)
    {
      let low = coordinate(pair[0].altitude);
      let step = (coordinate(pair[1].altitude) - low) / steps as f64;
      let rate = |z: f64, state: &[f64; 1]| {
        let fraction = (geopotential(z) - pair[0].altitude)
          / (pair[1].altitude - pair[0].altitude);
        let temperature = pair[0].temperature
          + fraction * (pair[1].temperature - pair[0].temperature);
        let density =
          case.gas.density(temperature, state[0], case.gas.molar_mass());
        [-gravity(z) * density]
      };
      for i in 0..steps
      {
        pressure = runge_kutta_4_step(
          &rate, low + i as f64 * step, &[pressure], step)[0];
      }
    }
    pressure
  }

  /// The integral tends to the closed form at the integrator's fourth order.
  fn assert_converges_to_the_closed_form(
    case: &Case, integral: impl Fn(usize) -> f64)
  {
    let top = case.points.last().unwrap().altitude;
    let closed = case.column().state(top).pressure;
    let error = |steps: usize| integral(steps) / closed - 1.0;
    let (coarse, fine) = (error(150), error(300));
    assert!(fine.abs() < 2.0e-8, "{fine:e}");
    assert!((coarse / fine - 16.0).abs() < 0.5, "ratio {}", coarse / fine);
  }

  #[test]
  fn closed_form_solves_the_hydrostatic_equation()
  {
    for case in cases()
    {
      assert_converges_to_the_closed_form(&case, |steps|
        integrated_pressure(&case, steps, |h| h, |z| z, |_| case.gravity));
    }
  }

  /// The same in geometric altitude, where gravity falls with height.
  #[test]
  fn geopotential_altitude_absorbs_the_fall_of_gravity()
  {
    for case in cases()
    {
      let radius = case.radius;
      assert_converges_to_the_closed_form(&case, |steps|
        integrated_pressure(
          &case, steps,
          |h| geometric_altitude(radius, h),
          |z| geopotential_altitude(radius, z),
          |z| case.gravity * (radius / (radius + z)).powi(2)));
    }
  }

  /// With g0 = GM / R^2 and r0 = R the geopotential is that of a point mass.
  #[test]
  fn geopotential_altitude_belongs_to_an_inverse_square_field()
  {
    let mars = Planet { second_zonal_harmonic: 0.0, ..Planet::<f64>::mars() };
    let radius = mars.equatorial_radius;
    let gravity_at = |z: f64|
      -gravitational_acceleration(&mars, &[radius + z, 0.0, 0.0])[0];
    for z in [-7.0e3, 0.0, 3.0e4, 1.2e5]
    {
      let step = 10.0;
      let slope = (geopotential_altitude(radius, z + step)
        - geopotential_altitude(radius, z - step)) / (2.0 * step);
      assert!(
        (gravity_at(0.0) * slope / gravity_at(z) - 1.0).abs() < 1.0e-10);
      let there_and_back =
        geometric_altitude(radius, geopotential_altitude(radius, z));
      assert!((there_and_back - z).abs() < 1.0e-9);
    }
  }

  #[test]
  fn weight_of_the_air_between_two_levels_is_their_pressure_difference()
  {
    for case in cases()
    {
      let column = case.column();
      for pair in case.points.windows(2)
      {
        let density = |altitude: f64| {
          let state = column.state(altitude);
          case.gas.density(
            state.molecular_scale_temperature, state.pressure,
            case.gas.molar_mass())
        };
        // Simpson's rule on each layer.
        let intervals = 200;
        let step =
          (pair[1].altitude - pair[0].altitude) / intervals as f64;
        let mut sum = density(pair[0].altitude) + density(pair[1].altitude);
        for i in 1..intervals
        {
          let weight = if i % 2 == 1 { 4.0 } else { 2.0 };
          sum += weight * density(pair[0].altitude + i as f64 * step);
        }
        let weight = case.gravity * sum * step / 3.0;
        let difference = column.state(pair[0].altitude).pressure
          - column.state(pair[1].altitude).pressure;
        assert!((weight / difference - 1.0).abs() < 1.0e-8);
      }
    }
  }

  #[test]
  fn splitting_a_layer_changes_nothing()
  {
    for case in cases()
    {
      let column = case.column();
      let (low, high) = (case.points[1], case.points[2]);
      let middle = 0.3 * low.altitude + 0.7 * high.altitude;
      let mut points = case.points.clone();
      points.insert(2, point(
        middle, 0.3 * low.temperature + 0.7 * high.temperature));
      let split = HydrostaticLayers::through_temperatures(
        &case.gas, case.gravity, case.radius, &points, case.pressure).unwrap();
      for i in -10..100
      {
        let altitude = i as f64 * 1.0e3;
        let (one, other) = (column.state(altitude), split.state(altitude));
        assert!((one.pressure / other.pressure - 1.0).abs() < 1.0e-14);
      }
    }
  }

  fn single_layer(lapse_rate: f64) -> HydrostaticLayers<f64>
  {
    HydrostaticLayers::new(
      &gas(0.0289644), 9.80665, 6_356_766.0,
      &[Layer { base_altitude: 1.1e4, lapse_rate }], 216.65, 22_632.0)
      .unwrap()
  }

  /// The textbook's two branches are the limits of the one formula.
  #[test]
  fn textbook_power_law_and_exponential_are_recovered()
  {
    let kappa = 9.80665 * 0.0289644 / MOLAR_GAS_CONSTANT;
    for lapse_rate in [-6.5e-3, -2.0e-3, 1.0e-3, 2.8e-3]
    {
      let state = single_layer(lapse_rate).state(2.0e4);
      let ratio = 216.65 / state.molecular_scale_temperature;
      let expected = 22_632.0 * ratio.powf(kappa / lapse_rate);
      assert!((state.pressure / expected - 1.0).abs() < 1.0e-13);
    }
    let expected = 22_632.0 * (-kappa * 9.0e3 / 216.65).exp();
    let isothermal = single_layer(0.0).state(2.0e4);
    assert!((isothermal.pressure / expected - 1.0).abs() < 1.0e-15);
    assert_eq!(isothermal.molecular_scale_temperature, 216.65);
  }

  /// Near a zero lapse rate the pressure follows ln(1 + x)/x = 1 - x/2 + ...
  /// to round-off. The power law has lost every digit at 1e-17 K/m.
  #[test]
  fn pressure_keeps_its_digits_through_a_zero_lapse_rate()
  {
    let height = 9.0e3;
    let thickness = 9.80665 * 0.0289644 / MOLAR_GAS_CONSTANT * height / 216.65;
    let isothermal = single_layer(0.0).state(2.0e4).pressure;
    for exponent in -30..=-7
    {
      for sign in [-1.0, 1.0]
      {
        let lapse_rate = sign * 10.0_f64.powi(exponent);
        let x = lapse_rate * height / 216.65;
        let series = 0.5 * x - x * x / 3.0 + 0.25 * x * x * x;
        let expected = isothermal * (thickness * series).exp();
        let pressure = single_layer(lapse_rate).state(2.0e4).pressure;
        assert!(
          (pressure / expected - 1.0).abs() < 4.0 * f64::EPSILON,
          "lapse rate {lapse_rate:e}: {:e}", pressure / expected - 1.0);
      }
    }
    // Digits lost by the formula this one replaces.
    let power_law = |lapse_rate: f64| {
      let kappa = 9.80665 * 0.0289644 / MOLAR_GAS_CONSTANT;
      (216.65 / (216.65 + lapse_rate * height)).powf(kappa / lapse_rate)
        / (-thickness).exp() - 1.0
    };
    assert!(power_law(1.0e-11).abs() > 1.0e-8);
    assert!(power_law(1.0e-17).abs() > 1.0e-2);
  }

  #[test]
  fn logarithm_quotient_is_accurate_on_its_whole_domain()
  {
    assert_eq!(logarithm_quotient(0.0_f64), 1.0);
    for i in 0..=2000
    {
      // From -1 + 1e-6 to 1e3, dense near zero on both sides.
      let size = 10.0_f64.powf(-18.0 + 21.0 * i as f64 / 2000.0);
      for x in [size, -size]
      {
        if x <= -1.0 + 1.0e-6
        {
          continue;
        }
        let expected = x.ln_1p() / x;
        assert!(
          (logarithm_quotient(x) / expected - 1.0).abs() < 3.0 * f64::EPSILON,
          "x = {x:e}");
        let single = logarithm_quotient(x as f32) as f64;
        let expected = f64::from(x as f32).ln_1p() / f64::from(x as f32);
        assert!(
          (single / expected - 1.0).abs() < 3.0 * f64::from(f32::EPSILON),
          "x = {x:e} in single precision");
      }
    }
  }

  #[test]
  fn pressure_can_be_given_at_any_altitude()
  {
    let column = cases()[1].column();
    let anchored = column.with_pressure_at(0.0, 610.5).unwrap();
    assert!((anchored.state(0.0).pressure / 610.5 - 1.0).abs() < 1.0e-15);
    let factor = 610.5 / column.state(0.0).pressure;
    for i in -12..120
    {
      let altitude = i as f64 * 1.0e3;
      let (before, after) = (column.state(altitude), anchored.state(altitude));
      assert_eq!(
        before.molecular_scale_temperature, after.molecular_scale_temperature);
      let ratio = after.pressure / before.pressure;
      assert!((ratio / factor - 1.0).abs() < 1.0e-15);
    }
    // However thin.
    assert!(column.with_pressure_at(0.0, 1.0e-9).is_ok());
    for wrong in [0.0, -1.0, f64::NAN, f64::INFINITY]
    {
      assert_eq!(
        column.with_pressure_at(0.0, wrong),
        Err(HydrostaticError::NonPositivePressure));
    }
  }

  #[test]
  fn end_layers_extend_outward()
  {
    let column = cases()[0].column();
    let below = column.state(-5.0e3);
    let slope = (215.0 - 290.0) / 1.1e4;
    assert!((below.molecular_scale_temperature - (290.0 - 5.0e3 * slope)).abs()
      < 1.0e-12);
    assert!(below.pressure > 1.0e5);
    // The last temperature is held above the last point.
    let above = column.state(2.0e5).molecular_scale_temperature;
    assert!((above - 187.0).abs() < 1.0e-12);
    // A last layer that cools ends where its temperature reaches zero.
    let cooling = single_layer(-6.5e-3);
    let top = 1.1e4 + 216.65 / 6.5e-3;
    assert!(cooling.state(top - 1.0).pressure > 0.0);
    assert!(cooling.state(top - 1.0).pressure < 1.0e-12);
    assert!(cooling.state(top + 1.0).pressure.is_nan());
    assert!(cooling.state(f64::NAN).pressure.is_nan());
  }

  #[test]
  fn columns_that_cannot_exist_are_rejected()
  {
    let gas = gas(0.029);
    let layer = |base_altitude: f64, lapse_rate: f64|
      Layer { base_altitude, lapse_rate };
    let build = |g: f64, r: f64, layers: &[Layer<f64>], t: f64, p: f64|
      HydrostaticLayers::new(&gas, g, r, layers, t, p).err();
    let one = [layer(0.0, 0.0)];
    assert_eq!(build(9.8, 6.4e6, &one, 288.0, 1.0e5), None);
    // However thin.
    assert_eq!(build(9.8, 6.4e6, &one, 288.0, 1.0e-9), None);
    for wrong in [0.0, -9.8, f64::NAN, f64::INFINITY]
    {
      assert_eq!(
        build(wrong, 6.4e6, &one, 288.0, 1.0e5),
        Some(HydrostaticError::NonPositiveStandardGravity));
      assert_eq!(
        build(9.8, wrong, &one, 288.0, 1.0e5),
        Some(HydrostaticError::NonPositiveEffectiveRadius));
      assert_eq!(
        build(9.8, 6.4e6, &one, wrong, 1.0e5),
        Some(HydrostaticError::NonPositiveTemperature));
      assert_eq!(
        build(9.8, 6.4e6, &one, 288.0, wrong),
        Some(HydrostaticError::NonPositivePressure));
    }
    assert_eq!(
      build(9.8, 6.4e6, &[], 288.0, 1.0e5),
      Some(HydrostaticError::LayerCountOutOfRange));
    let many: Vec<_> =
      (0..=MAXIMUM_LAYERS).map(|i| layer(i as f64, 0.0)).collect();
    assert_eq!(build(9.8, 6.4e6, &many[1..], 288.0, 1.0e5), None);
    assert_eq!(
      build(9.8, 6.4e6, &many, 288.0, 1.0e5),
      Some(HydrostaticError::LayerCountOutOfRange));
    for bases in [[0.0, 0.0], [1.0, 0.0], [0.0, f64::NAN]]
    {
      assert_eq!(
        build(
          9.8, 6.4e6, &[layer(bases[0], 0.0), layer(bases[1], 0.0)], 288.0,
          1.0e5),
        Some(HydrostaticError::BasesNotIncreasing));
    }
    for base in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY]
    {
      assert_eq!(
        build(9.8, 6.4e6, &[layer(base, 0.0)], 288.0, 1.0e5),
        Some(HydrostaticError::BasesNotIncreasing));
    }
    // A lapse rate in K/km freezes the air below absolute zero.
    assert_eq!(
      build(
        9.8, 6.4e6, &[layer(0.0, -6.5), layer(1.1e4, 0.0)], 288.0, 1.0e5),
      Some(HydrostaticError::NonPositiveTemperature));
    assert_eq!(
      build(9.8, 6.4e6, &[layer(0.0, f64::NAN)], 288.0, 1.0e5),
      Some(HydrostaticError::NonPositiveTemperature));
    // The points themselves are checked, not only what the lapse rates make of
    // them: 288.15 - (288.15 / 2153) 2153 rounds to 6e-14 and not to 0.
    for wrong in [0.0, -5.0, f64::NAN, f64::INFINITY]
    {
      for i in 0..3
      {
        let mut points =
          [point(0.0, 288.15), point(2153.0, 288.15), point(4306.0, 288.15)];
        points[i].temperature = wrong;
        assert_eq!(
          HydrostaticLayers::through_temperatures(
            &gas, 9.8, 6.4e6, &points, 600.0),
          Err(HydrostaticError::NonPositiveTemperature));
      }
    }
    let crossed = [point(0.0, 210.0), point(0.0, 200.0)];
    assert_eq!(
      HydrostaticLayers::through_temperatures(
        &gas, 3.7, 3.4e6, &crossed, 600.0),
      Err(HydrostaticError::BasesNotIncreasing));
    let sounding = |count: usize|
    {
      let points: Vec<_> =
        (0..count).map(|i| point(1.0e3 * i as f64, 200.0)).collect();
      HydrostaticLayers::through_temperatures(
        &gas, 3.7, 3.4e6, &points, 600.0).err()
    };
    assert_eq!(sounding(1), None);
    assert_eq!(sounding(MAXIMUM_LAYERS), None);
    for count in [0, MAXIMUM_LAYERS + 1]
    {
      assert_eq!(
        sounding(count), Some(HydrostaticError::LayerCountOutOfRange));
    }
  }

  #[test]
  fn search_returns_the_last_value_not_above()
  {
    let values = [0.0, 1.0, 2.0, 5.0, 9.0];
    for count in 1..=values.len()
    {
      for x in [-1.0, 0.0, 0.5, 1.0, 1.5, 4.9, 5.0, 8.0, 9.0, 20.0]
      {
        let expected = values[..count].iter()
          .rposition(|value| *value <= x).unwrap_or(0);
        assert_eq!(last_not_above(&values[..count], x), expected);
      }
      assert_eq!(last_not_above(&values[..count], f64::NAN), 0);
    }
  }
}
