//! Yield strength against temperature, given as data and never extrapolated,
//! and the margin of safety (note, §8.5).
//!
//! C++ twin: `Propulsion/LiquidRocketEngine/ThrustChamber/MaterialStrength.h`.

use cosmos_numerical::field::RealField;

use super::{positive, ThrustChamberError};

/// strength / stress - 1: zero at yield, negative beyond, infinite without
/// load. Both in Pa.
pub fn margin_of_safety<T: RealField>(strength: T, effective_stress: T) -> T
{
  strength / effective_stress - T::one()
}

/// One measured point: temperature in K, strength in Pa.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrengthPoint<T: RealField>
{
  /// K.
  pub temperature: T,
  /// Pa.
  pub strength: T,
}

/// Strength linear between measured points.
#[derive(Clone, Debug, PartialEq)]
pub struct TemperatureDependentStrength<T: RealField>
{
  points: Vec<StrengthPoint<T>>,
}

impl<T: RealField> TemperatureDependentStrength<T>
{
  /// At least two points in order of increasing temperature.
  pub fn new(points: Vec<StrengthPoint<T>>) -> Result<Self, ThrustChamberError>
  {
    if points.len() < 2
    {
      return Err(ThrustChamberError::StrengthTableTooShort);
    }
    for point in &points
    {
      positive(point.temperature, ThrustChamberError::NonPositiveTemperature)?;
      positive(point.strength, ThrustChamberError::NonPositiveStrength)?;
    }
    if points
      .windows(2)
      .any(|pair| !(pair[0].temperature < pair[1].temperature))
    {
      return Err(ThrustChamberError::StrengthTemperaturesNotIncreasing);
    }
    Ok(Self { points })
  }

  /// The data, in order of increasing temperature.
  pub fn points(&self) -> &[StrengthPoint<T>] { &self.points }

  /// Strength in Pa at a temperature in K. An error outside the data: a
  /// strength at a temperature nobody measured is an invented number.
  pub fn at(&self, temperature: T) -> Result<T, ThrustChamberError>
  {
    let last = self.points[self.points.len() - 1];
    if !(temperature >= self.points[0].temperature
      && temperature <= last.temperature)
    {
      return Err(ThrustChamberError::TemperatureOutsideStrengthData);
    }
    for pair in self.points.windows(2)
    {
      let (left, right) = (pair[0], pair[1]);
      if temperature < right.temperature
      {
        let fraction = (temperature - left.temperature)
          / (right.temperature - left.temperature);
        return Ok(left.strength + (right.strength - left.strength) * fraction);
      }
    }
    Ok(last.strength)
  }

  /// Margin of safety of an effective stress in Pa at a temperature in K.
  pub fn margin(
    &self,
    temperature: T,
    effective_stress: T) -> Result<T, ThrustChamberError>
  {
    Ok(margin_of_safety(self.at(temperature)?, effective_stress))
  }
}

#[cfg(test)]
mod tests
{
  use super::super::test_support::assert_close;
  use super::*;

  fn table(points: &[(f64, f64)])
    -> Result<TemperatureDependentStrength<f64>, ThrustChamberError>
  {
    TemperatureDependentStrength::new(
      points
        .iter()
        .map(|&(temperature, strength)| StrengthPoint { temperature, strength })
        .collect(),
    )
  }

  /// Made-up numbers: only the interpolation is tested here.
  const POINTS: [(f64, f64); 4] =
    [(300.0, 160.0e6), (500.0, 140.0e6), (800.0, 90.0e6), (1000.0, 35.0e6)];

  #[test]
  fn the_table_is_exact_at_its_points_and_linear_between()
  {
    let strength = table(&POINTS).unwrap();
    for (temperature, value) in POINTS
    {
      assert_eq!(strength.at(temperature), Ok(value));
    }
    for pair in POINTS.windows(2)
    {
      let ((cold, high), (hot, low)) = (pair[0], pair[1]);
      let at = |temperature: f64| strength.at(temperature).unwrap();
      assert_close(at((cold + hot) / 2.0), (high + low) / 2.0, 1.0e-15);
      assert_close(
        at(cold + 0.25 * (hot - cold)), 0.75 * high + 0.25 * low, 1.0e-15);
    }
  }

  #[test]
  fn the_table_is_never_extrapolated()
  {
    let strength = table(&POINTS).unwrap();
    for temperature in [299.999, 1000.001, 0.0, -10.0, f64::NAN, f64::INFINITY]
    {
      assert_eq!(
        strength.at(temperature),
        Err(ThrustChamberError::TemperatureOutsideStrengthData)
      );
      assert!(strength.margin(temperature, 1.0e6).is_err());
    }
    // 500 degrees Celsius given for a table in kelvin is caught only when it
    // leaves the data; 25 degrees does.
    assert!(strength.at(25.0).is_err());
  }

  #[test]
  fn the_margin_is_zero_at_yield()
  {
    let strength = table(&POINTS).unwrap();
    let yield_strength = strength.at(650.0).unwrap();
    assert_eq!(strength.margin(650.0, yield_strength), Ok(0.0));
    let half_loaded = strength.margin(650.0, yield_strength / 2.0).unwrap();
    assert_close(half_loaded, 1.0, 1.0e-15);
    assert!(strength.margin(650.0, 2.0 * yield_strength).unwrap() < 0.0);
    assert_eq!(strength.margin(650.0, 0.0), Ok(f64::INFINITY));
  }

  #[test]
  fn refuses_tables_that_are_not_data()
  {
    use ThrustChamberError::*;
    assert_eq!(table(&[]), Err(StrengthTableTooShort));
    assert_eq!(table(&[(300.0, 1.0e8)]), Err(StrengthTableTooShort));
    for (first, second, error) in
    [
      ((300.0, 1.0e8), (300.0, 0.9e8), StrengthTemperaturesNotIncreasing),
      ((500.0, 1.0e8), (300.0, 0.9e8), StrengthTemperaturesNotIncreasing),
      ((300.0, 1.0e8), (500.0, 0.0), NonPositiveStrength),
      ((-20.0, 1.0e8), (500.0, 0.9e8), NonPositiveTemperature),
      ((300.0, 1.0e8), (f64::NAN, 0.9e8), NonPositiveTemperature),
    ]
    {
      assert_eq!(table(&[first, second]), Err(error));
    }
  }
}
