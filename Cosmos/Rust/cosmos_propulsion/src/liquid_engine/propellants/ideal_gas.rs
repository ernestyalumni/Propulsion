//! The ideal-gas part of a fluid: heat capacity, enthalpy and entropy.
//!
//! Derivation: `documents/derivations/CryogenicPropellantProperties.md`
//! section 3. C++ twin: `IdealGas.h`.

use cosmos_numerical::field::RealField;

use super::{finite_constant, positive_constant, PropellantError};

/// Temperature of the state where the ideal gas has zero enthalpy and entropy,
/// K. The heat of formation of a compound is defined for this state.
pub const DATUM_TEMPERATURE: f64 = 298.15;

/// Pressure of that state, Pa: one standard atmosphere.
pub const DATUM_PRESSURE: f64 = 101_325.0;

/// A term `factor * T^exponent` of the heat capacity, T in kelvin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeatCapacityPower<T>
{
  /// Contribution to c_p/R at 1 K.
  pub factor: T,
  /// Neither 0 nor -1.
  pub exponent: T,
}

/// Energy levels with the partition function
/// `(1 + weight e^(-temperature/T))^multiplicity`.
///
/// `weight = multiplicity = -1` is a harmonic oscillator; `multiplicity = 1`
/// is one excited level whose degeneracy is `weight` times that of the ground
/// state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnergyLevels<T>
{
  pub multiplicity: T,
  /// Not below -1.
  pub weight: T,
  /// Level spacing over the Boltzmann constant, K.
  pub temperature: T,
}

/// The heat capacity of an ideal gas as a sum of a constant, powers of the
/// temperature and energy levels, with its integrals.
#[derive(Clone, Debug, PartialEq)]
pub struct IdealGas<T>
{
  constant: T,
  powers: Vec<HeatCapacityPower<T>>,
  levels: Vec<EnergyLevels<T>>,
  enthalpy_at_datum: T,
  entropy_at_datum: T,
}

impl<T: RealField> IdealGas<T>
{
  /// `constant` is c_p/R of the translation and of what rotation is fully
  /// excited.
  pub fn new(
    constant: T,
    powers: Vec<HeatCapacityPower<T>>,
    levels: Vec<EnergyLevels<T>>)
    -> Result<Self, PropellantError<T>>
  {
    positive_constant("ideal-gas heat capacity", constant)?;
    for power in &powers
    {
      finite_constant("heat capacity factor", power.factor)?;
      finite_constant("heat capacity exponent", power.exponent)?;
      if power.exponent == T::zero() || power.exponent == -T::one()
      {
        return Err(PropellantError::InvalidConstant {
          name: "heat capacity exponent", value: power.exponent });
      }
    }
    for level in &levels
    {
      finite_constant("level multiplicity", level.multiplicity)?;
      positive_constant("level temperature", level.temperature)?;
      if !(level.weight >= -T::one()) || !level.weight.is_finite()
      {
        return Err(PropellantError::InvalidConstant {
          name: "level weight", value: level.weight });
      }
    }
    let mut gas = Self {
      constant,
      powers,
      levels,
      enthalpy_at_datum: T::zero(),
      entropy_at_datum: T::zero(),
    };
    let datum = T::from_f64(DATUM_TEMPERATURE);
    gas.enthalpy_at_datum = gas.enthalpy(datum);
    gas.entropy_at_datum = gas.entropy(datum);
    Ok(gas)
  }

  /// c_p/R at a temperature in K.
  pub fn heat_capacity(&self, temperature: T) -> T
  {
    let mut sum = self.constant;
    for power in &self.powers
    {
      sum = sum + power.factor * temperature.power(power.exponent);
    }
    for level in &self.levels
    {
      let ratio = level.temperature / temperature;
      let excited = level.weight * (-ratio).exponential();
      let population = excited / (T::one() + excited);
      sum = sum + level.multiplicity * ratio * ratio * population
        / (T::one() + excited);
    }
    sum
  }

  /// Enthalpy over the gas constant, K; zero at 298.15 K.
  pub fn enthalpy(&self, temperature: T) -> T
  {
    let one = T::one();
    let mut sum = self.constant * temperature;
    for power in &self.powers
    {
      let raised = power.exponent + one;
      sum = sum + power.factor * temperature.power(raised) / raised;
    }
    for level in &self.levels
    {
      let excited =
        level.weight * (-level.temperature / temperature).exponential();
      sum = sum + level.multiplicity * level.temperature * excited
        / (one + excited);
    }
    sum - self.enthalpy_at_datum
  }

  /// Entropy over the gas constant at 101 325 Pa; zero at 298.15 K.
  pub fn entropy(&self, temperature: T) -> T
  {
    let one = T::one();
    let mut sum = self.constant * temperature.natural_logarithm();
    for power in &self.powers
    {
      sum = sum + power.factor * temperature.power(power.exponent)
        / power.exponent;
    }
    for level in &self.levels
    {
      let ratio = level.temperature / temperature;
      let excited = level.weight * (-ratio).exponential();
      sum = sum + level.multiplicity
        * ((one + excited).natural_logarithm()
          + ratio * excited / (one + excited));
    }
    sum - self.entropy_at_datum
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  fn mixed_gas() -> IdealGas<f64>
  {
    IdealGas::new(
      3.5,
      vec![HeatCapacityPower { factor: 1.07, exponent: -1.5 }],
      vec![
        EnergyLevels { multiplicity: -1.0, weight: -1.0, temperature: 2242.0 },
        EnergyLevels { multiplicity: 1.0, weight: 0.7, temperature: 900.0 },
      ]).unwrap()
  }

  #[test]
  fn enthalpy_and_entropy_are_the_integrals_of_the_heat_capacity()
  {
    let gas = mixed_gas();
    for temperature in [60.0, 298.15, 1500.0]
    {
      let step = 1.0e-4 * temperature;
      let capacity = gas.heat_capacity(temperature);
      let from_enthalpy = (gas.enthalpy(temperature + step)
        - gas.enthalpy(temperature - step)) / (2.0 * step);
      let from_entropy = temperature * (gas.entropy(temperature + step)
        - gas.entropy(temperature - step)) / (2.0 * step);
      assert!((from_enthalpy / capacity - 1.0).abs() < 1.0e-7);
      assert!((from_entropy / capacity - 1.0).abs() < 1.0e-7);
    }
  }

  #[test]
  fn the_datum_has_zero_enthalpy_and_entropy()
  {
    let gas = mixed_gas();
    assert_eq!(gas.enthalpy(DATUM_TEMPERATURE), 0.0);
    assert_eq!(gas.entropy(DATUM_TEMPERATURE), 0.0);
  }

  #[test]
  fn an_oscillator_is_frozen_when_cold_and_classical_when_hot()
  {
    let gas = IdealGas::new(2.5, vec![], vec![EnergyLevels {
      multiplicity: -1.0, weight: -1.0, temperature: 1000.0 }]).unwrap();
    assert_eq!(gas.heat_capacity(1.0), 2.5);
    // x^2 e^x/(e^x - 1)^2 = 1 - x^2/12 + O(x^4)
    let expected = 3.5_f64 - 1.0e-4 / 12.0;
    assert!((gas.heat_capacity(1.0e5) - expected).abs() < 1.0e-9);
  }

  #[test]
  fn a_two_level_system_gains_the_entropy_of_its_degeneracy()
  {
    let level = EnergyLevels {
      multiplicity: 1.0, weight: 2.0 / 3.0, temperature: 100.0 };
    let gas = IdealGas::new(2.5, vec![], vec![level]).unwrap();
    let bare = IdealGas::new(2.5, vec![], vec![]).unwrap();
    let gain = (gas.entropy(1.0e7) - gas.entropy(0.5))
      - (bare.entropy(1.0e7) - bare.entropy(0.5));
    assert!((gain - (5.0_f64 / 3.0).ln()).abs() < 1.0e-9);
  }

  #[test]
  fn invalid_terms_are_refused()
  {
    assert!(IdealGas::new(0.0, vec![], vec![]).is_err());
    assert!(IdealGas::new(f64::NAN, vec![], vec![]).is_err());
    for exponent in [0.0, -1.0, f64::NAN]
    {
      let power = HeatCapacityPower { factor: 1.0, exponent };
      assert!(IdealGas::new(3.5, vec![power], vec![]).is_err());
    }
    let good = EnergyLevels {
      multiplicity: 1.0, weight: 1.0, temperature: 100.0 };
    for bad in [
      EnergyLevels { weight: -1.1, ..good },
      EnergyLevels { temperature: 0.0, ..good },
      EnergyLevels { multiplicity: f64::INFINITY, ..good },
    ]
    {
      assert!(IdealGas::new(3.5, vec![], vec![bad]).is_err());
    }
  }
}
