//! Conductivity of a wall that depends on temperature, and conduction across
//! it (note, section 6).
//!
//! The integral of the conductivity over temperature, Kirchhoff's transform,
//! turns the problem into a linear one: heat flux times thickness is the
//! difference of the integral between the two faces.
//! C++ twin: `Propulsion/LiquidRocketEngine/Cooling/WallConduction.h`.

use cosmos_numerical::field::RealField;

use super::{positive, CoolingError};

/// Lowest and highest temperature of the data behind `grcop_84`, K.
pub const GRCOP_84_TEMPERATURE_RANGE: [f64; 2] = [90.0, 1173.0];

/// Spacing of the points of `grcop_84`, K.
const GRCOP_84_TEMPERATURE_STEP: f64 = 10.0;

/// k = 6893 - 3466 L + 599.5 L^2 - 34.18 L^3 with L = ln T, W/(m K).
const GRCOP_84_COEFFICIENTS: [f64; 4] = [6893.0, -3466.0, 599.5, -34.18];

/// Thermal conductivity, linear between measured points.
#[derive(Clone, Debug, PartialEq)]
pub struct WallConductivity<T: RealField>
{
  /// K, increasing.
  temperatures: Vec<T>,
  /// W/(m K).
  conductivities: Vec<T>,
  /// Integral of the conductivity from the first temperature, W/m.
  integrals: Vec<T>,
}

impl<T: RealField> WallConductivity<T>
{
  /// At least two points of temperature in K, increasing, and conductivity in
  /// W/(m K). A constant conductivity is two equal points at the ends of the
  /// range where the material may be used.
  pub fn new(points: &[[T; 2]]) -> Result<Self, CoolingError<T>>
  {
    if points.len() < 2
    {
      return Err(CoolingError::InvalidInput {
        name: "number of conductivity points",
        value: T::from_f64(points.len() as f64) });
    }
    let mut wall = Self
    {
      temperatures: Vec::with_capacity(points.len()),
      conductivities: Vec::with_capacity(points.len()),
      integrals: Vec::with_capacity(points.len()),
    };
    let mut integral = T::zero();
    for (j, [temperature, conductivity]) in points.iter().copied().enumerate()
    {
      positive("wall temperature", temperature)?;
      positive("wall conductivity", conductivity)?;
      if j > 0
      {
        let step = positive(
          "step of the wall temperature",
          temperature - wall.temperatures[j - 1])?;
        integral = integral + step
          * (wall.conductivities[j - 1] + conductivity) / T::from_f64(2.0);
      }
      wall.temperatures.push(temperature);
      wall.conductivities.push(conductivity);
      wall.integrals.push(integral);
    }
    Ok(wall)
  }

  /// K, where the data begin and end.
  pub fn temperature_range(&self) -> [T; 2]
  {
    [self.temperatures[0], self.temperatures[self.temperatures.len() - 1]]
  }

  /// An error unless the conductivity is known at this temperature in K.
  pub fn check_temperature(&self, temperature: T) -> Result<T, CoolingError<T>>
  {
    let [lowest, highest] = self.temperature_range();
    if !(temperature >= lowest && temperature <= highest)
    {
      return Err(CoolingError::WallTemperatureOutsideData {
        temperature, lowest, highest });
    }
    Ok(temperature)
  }

  /// W/(m K) at a temperature in K. Beyond the data it is the value at the
  /// nearer end; only a search for the solution may go there.
  pub fn at(&self, temperature: T) -> T
  {
    let last = self.temperatures.len() - 1;
    if temperature <= self.temperatures[0]
    {
      return self.conductivities[0];
    }
    if temperature >= self.temperatures[last]
    {
      return self.conductivities[last];
    }
    let j = Self::interval(&self.temperatures, temperature);
    self.conductivities[j]
      + self.slope(j) * (temperature - self.temperatures[j])
  }

  /// Heat flux times thickness, W/m, between a cold and a hot face in K: the
  /// integral of the conductivity between them.
  pub fn conducted(&self, cold_temperature: T, hot_temperature: T) -> T
  {
    self.integral_to(hot_temperature) - self.integral_to(cold_temperature)
  }

  /// The temperature in K of the hot face, from that of the cold face and the
  /// heat flux times the thickness, W/m.
  pub fn hot_side_temperature(&self, cold_temperature: T, conducted: T) -> T
  {
    let integral = self.integral_to(cold_temperature) + conducted;
    let last = self.temperatures.len() - 1;
    if integral <= T::zero()
    {
      return self.temperatures[0] + integral / self.conductivities[0];
    }
    if integral >= self.integrals[last]
    {
      return self.temperatures[last]
        + (integral - self.integrals[last]) / self.conductivities[last];
    }
    let j = Self::interval(&self.integrals, integral);
    let two = T::from_f64(2.0);
    let rest = integral - self.integrals[j];
    let k = self.conductivities[j];
    self.temperatures[j]
      + two * rest / (k + (k * k + two * self.slope(j) * rest).square_root())
  }

  /// Zero at the first point, W/m.
  fn integral_to(&self, temperature: T) -> T
  {
    let last = self.temperatures.len() - 1;
    if temperature <= self.temperatures[0]
    {
      return self.conductivities[0] * (temperature - self.temperatures[0]);
    }
    if temperature >= self.temperatures[last]
    {
      return self.integrals[last]
        + self.conductivities[last] * (temperature - self.temperatures[last]);
    }
    let j = Self::interval(&self.temperatures, temperature);
    let above = temperature - self.temperatures[j];
    self.integrals[j] + above
      * (self.conductivities[j] + self.slope(j) * above / T::from_f64(2.0))
  }

  /// W/(m K^2) between points j and j + 1.
  fn slope(&self, j: usize) -> T
  {
    (self.conductivities[j + 1] - self.conductivities[j])
      / (self.temperatures[j + 1] - self.temperatures[j])
  }

  /// j with values[j] <= value < values[j + 1], for a value inside the list.
  fn interval(values: &[T], value: T) -> usize
  {
    values.partition_point(|entry| *entry <= value) - 1
  }
}

/// GRCop-84, copper with 8 % chromium and 4 % niobium, 90 to 1173 K. NASA
/// CR-2000-210055 Eq. 17, a fit to five powder lots with a scatter of
/// 6.6 W/(m K), tabulated every 10 K.
pub fn grcop_84<T: RealField>() -> WallConductivity<T>
{
  let [lowest, highest] = GRCOP_84_TEMPERATURE_RANGE;
  let count = ((highest - lowest) / GRCOP_84_TEMPERATURE_STEP) as usize + 1;
  let points: Vec<[T; 2]> = (0..count)
    .map(|j| lowest + GRCOP_84_TEMPERATURE_STEP * j as f64)
    .chain([highest])
    .map(|temperature|
    {
      let logarithm = temperature.natural_logarithm();
      let conductivity = GRCOP_84_COEFFICIENTS
        .iter().rev().fold(0.0, |sum, c| sum * logarithm + c);
      [T::from_f64(temperature), T::from_f64(conductivity)]
    })
    .collect();
  WallConductivity::new(&points).expect("constant table")
}

#[cfg(test)]
mod tests
{
  use super::super::test_support::assert_close;
  use super::*;

  fn steep() -> WallConductivity<f64>
  {
    WallConductivity::new(
      &[[200.0, 400.0], [400.0, 380.0], [700.0, 290.0], [1000.0, 320.0]])
      .unwrap()
  }

  /// The integral is exact for a linear conductivity: compare with the mean
  /// value times the difference on single intervals and with their sum.
  #[test]
  fn conducted_heat_is_the_integral_of_the_conductivity()
  {
    let wall = steep();
    let inside = |a: f64, b: f64|
      0.5 * (wall.at(a) + wall.at(b)) * (b - a);
    assert!((wall.conducted(250.0, 390.0) / inside(250.0, 390.0) - 1.0).abs()
      < 1e-14);
    let whole =
      inside(230.0, 400.0) + inside(400.0, 700.0) + inside(700.0, 940.0);
    assert!((wall.conducted(230.0, 940.0) / whole - 1.0).abs() < 1e-14);
    assert_eq!(wall.at(400.0), 380.0);
    assert!((wall.at(550.0) - 335.0).abs() < 1e-12);
  }

  /// The inverse undoes the integral, for falling, rising and constant
  /// conductivity, across points and beyond both ends.
  #[test]
  fn hot_side_inverts_the_integral()
  {
    let wall = steep();
    let mut temperatures = vec![150.0, 200.0, 1000.0, 1300.0];
    temperatures.extend((0..40).map(|j| 201.0 + 19.7 * f64::from(j)));
    for cold in temperatures.iter().copied()
    {
      for hot in temperatures.iter().copied().filter(|hot| *hot >= cold)
      {
        let found = wall.hot_side_temperature(cold, wall.conducted(cold, hot));
        assert!((found - hot).abs() < 1.0e-9, "{cold} {hot} {found}");
      }
    }
  }

  #[test]
  fn constant_conductivity_is_ohms_law()
  {
    let wall = WallConductivity::new(&[[300.0, 26.0], [2000.0, 26.0]]).unwrap();
    // 1.4e7 W/m^2 through 2.5 mm.
    let hot = wall.hot_side_temperature(423.15, 1.4e7 * 0.0025);
    assert_close(hot, 423.15 + 1.4e7 * 0.0025 / 26.0, 1.0e-14);
  }

  /// The table of GRCop-84 against the fit between its points, and against the
  /// second fit of the same report (Eq. 15, for 296 to 1173 K).
  #[test]
  fn grcop_84_follows_the_report()
  {
    let wall = grcop_84::<f64>();
    assert_eq!(wall.temperature_range(), [90.0, 1173.0]);
    for j in 0..=216
    {
      let temperature = 90.0 + 5.0 * f64::from(j);
      let l = temperature.ln();
      let fit = 6893.0 - 3466.0 * l + 599.5 * l * l - 34.18 * l * l * l;
      let found = wall.at(temperature);
      assert!((found - fit).abs() < 0.6, "{temperature}: {found} {fit}");
      if temperature > 296.0
      {
        let second = 243.8 + 0.1792 * temperature
          - 1.325e-4 * temperature * temperature;
        assert!((found - second).abs() < 6.633, "{temperature}: {second}");
      }
    }
  }

  #[test]
  fn refuses_what_is_not_a_table()
  {
    let refused = |points: &[[f64; 2]]|
      matches!(WallConductivity::new(points),
        Err(CoolingError::InvalidInput { .. }));
    assert!(refused(&[]));
    assert!(refused(&[[300.0, 300.0]]));
    assert!(refused(&[[300.0, 300.0], [300.0, 200.0]]));
    assert!(refused(&[[300.0, 300.0], [400.0, 0.0]]));
    assert!(refused(&[[0.0, 300.0], [400.0, 200.0]]));
    assert!(refused(&[[300.0, 300.0], [f64::NAN, 200.0]]));
    let wall = steep();
    assert!(wall.check_temperature(1000.0).is_ok());
    assert_eq!(wall.check_temperature(1000.1),
      Err(CoolingError::WallTemperatureOutsideData {
        temperature: 1000.1, lowest: 200.0, highest: 1000.0 }));
    assert!(wall.check_temperature(199.0).is_err());
    assert!(wall.check_temperature(f64::NAN).is_err());
  }
}
