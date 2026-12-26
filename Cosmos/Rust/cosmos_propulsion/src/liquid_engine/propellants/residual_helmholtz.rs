//! The residual Helmholtz energy: what a real fluid adds to an ideal gas.
//!
//! Every equation of state enters the module through six dimensionless
//! numbers, `ResidualProducts`. They do not depend on the constants that an
//! equation uses to reduce temperature and density.
//!
//! Derivation: `documents/derivations/CryogenicPropellantProperties.md`
//! sections 2, 5 and 6. C++ twin: `ResidualHelmholtz.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::dense_matrix::DenseMatrix;
use cosmos_numerical::root_finding::newton_system::{
  solve_system_with_jacobian, NewtonScales, NewtonSettings};

use super::{finite_constant, positive_constant, PropellantError};

/// The residual Helmholtz energy over R T and its logarithmic slopes, with
/// `D = rho d/d rho` and `H = -T d/dT` (note 2). All are dimensionless.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResidualProducts<T>
{
  /// The function itself.
  pub value: T,
  /// `D` of the function.
  pub density: T,
  /// `D (D - 1)` of the function.
  pub density_density: T,
  /// `H` of the function.
  pub temperature: T,
  /// `H (H - 1)` of the function.
  pub temperature_temperature: T,
  /// `D H` of the function.
  pub density_temperature: T,
}

impl<T: RealField> ResidualProducts<T>
{
  /// An ideal gas.
  pub fn zero() -> Self
  {
    let zero = T::zero();
    Self {
      value: zero,
      density: zero,
      density_density: zero,
      temperature: zero,
      temperature_temperature: zero,
      density_temperature: zero,
    }
  }

  /// Z = p v/(R T).
  pub fn compressibility_factor(&self) -> T
  {
    T::one() + self.density
  }

  /// The slope of the pressure with molar density at constant temperature,
  /// over R T. Positive in a stable phase.
  pub fn pressure_density_slope(&self) -> T
  {
    T::one() + self.density + self.density + self.density_density
  }

  /// The slope of the pressure with temperature at constant density, over the
  /// molar density times R.
  pub fn pressure_temperature_slope(&self) -> T
  {
    T::one() + self.density - self.density_temperature
  }

  /// Logarithm of fugacity over pressure.
  pub fn fugacity_coefficient_logarithm(&self) -> T
  {
    self.value + self.density
      - self.compressibility_factor().natural_logarithm()
  }

  /// Enthalpy less that of the ideal gas at the same temperature, over R T.
  pub fn enthalpy_departure(&self) -> T
  {
    self.temperature + self.density
  }

  /// Entropy less that of the ideal gas at the same temperature and pressure,
  /// over R.
  pub fn entropy_departure(&self) -> T
  {
    self.enthalpy_departure() - self.fugacity_coefficient_logarithm()
  }

  /// c_v less that of the ideal gas, over R.
  pub fn isochoric_heat_capacity_departure(&self) -> T
  {
    -self.temperature_temperature
  }

  /// c_p less that of the ideal gas, over R.
  pub fn isobaric_heat_capacity_departure(&self) -> T
  {
    let slope = self.pressure_temperature_slope();
    slope * slope / self.pressure_density_slope() - T::one()
      + self.isochoric_heat_capacity_departure()
  }
}

/// An equation of state in the form of a residual Helmholtz energy.
/// Temperatures in K, molar densities in mol/m^3, pressures in Pa.
pub trait ResidualHelmholtz<T: RealField>
{
  /// The gas constant this equation was fitted with, J/(mol K).
  fn gas_constant(&self) -> T;

  fn critical_temperature(&self) -> T;

  fn critical_pressure(&self) -> T;

  /// The six numbers at a temperature and a molar density, zero for the ideal
  /// gas.
  fn products(&self, temperature: T, molar_density: T) -> ResidualProducts<T>;

  /// Molar densities of the liquid and of the vapor that are in equilibrium at
  /// a temperature up to `saturation_limit` times the critical one.
  fn saturated_molar_densities(&self, temperature: T)
    -> Result<(T, T), PropellantError<T>>;

  /// For a temperature below the critical one, a molar density below that of
  /// every liquid at or above the critical pressure, and above which the
  /// pressure passes the critical one only once (note 7).
  fn dense_side_molar_density(&self, temperature: T) -> T;

  /// The molar density at which the pressure becomes infinite, or infinity if
  /// the equation has none.
  fn highest_molar_density(&self) -> T
  {
    T::from_f64(f64::INFINITY)
  }

  /// Pressure, Pa.
  fn pressure(&self, temperature: T, molar_density: T) -> T
  {
    molar_density * self.gas_constant() * temperature
      * self.products(temperature, molar_density).compressibility_factor()
  }
}

/// Distance from the critical temperature, as a fraction of it, within which
/// the two phases are not told apart. The critical point of a fitted equation
/// is itself up to 1.2e-4 away from the published temperature.
pub const SATURATION_GAP: f64 = 1.0e-4;

/// The gap is at least this many times the 2/3 power of the rounding error.
/// The pressure loop between the phases is as deep as the 3/2 power of the
/// distance, so rounding hides it closer in; this decides for `f32` only.
/// Chosen: rounding is taken as 200^(3/2), about three thousand units.
const ROUNDING_GAP: f64 = 200.0;

/// The highest temperature at which liquid and vapor are told apart, over the
/// critical one (note 6).
pub fn saturation_limit<T: RealField>() -> T
{
  let rounding = T::from_f64(ROUNDING_GAP)
    * T::machine_epsilon().power(T::from_f64(2.0 / 3.0));
  T::one() - rounding.maximum(T::from_f64(SATURATION_GAP))
}

/// The first guess for the liquid density times this lies inside the two-phase
/// region at every temperature below the critical one (note 7).
const DENSE_SIDE_FRACTION: f64 = 0.98;

/// Newton steps for the saturation line. Chosen: far from the critical point
/// four suffice, and close to it each step may only halve the error.
const MAXIMUM_SATURATION_STEPS: usize = 60;

/// `n delta^d tau^t exp(-delta^l)`, without the exponential when `l` is 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PowerTerm<T>
{
  /// n
  pub coefficient: T,
  /// d
  pub density_exponent: T,
  /// t
  pub temperature_exponent: T,
  /// l
  pub exponential_order: u32,
}

/// `n delta^d tau^t exp(-eta (delta - epsilon)^2 - beta (tau - gamma)^2)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianTerm<T>
{
  /// n
  pub coefficient: T,
  /// d
  pub density_exponent: T,
  /// t
  pub temperature_exponent: T,
  /// eta, not negative
  pub density_narrowness: T,
  /// epsilon
  pub density_center: T,
  /// beta, not negative
  pub temperature_narrowness: T,
  /// gamma
  pub temperature_center: T,
}

/// First guesses for the densities of the coexisting phases, as pairs of a
/// coefficient m and an exponent q of `theta = 1 - T/T_c` (note 6).
#[derive(Clone, Debug, PartialEq)]
pub struct SaturationGuess<T>
{
  /// Liquid density over the critical one is `1 + sum m theta^q`.
  pub liquid: Vec<(T, T)>,
  /// The logarithm of vapor density over the critical one is
  /// `(T_c/T) sum m theta^q`.
  pub vapor: Vec<(T, T)>,
}

/// A published reference equation of state with many fitted terms.
#[derive(Clone, Debug, PartialEq)]
pub struct MultiparameterResidual<T>
{
  critical_temperature: T,
  critical_pressure: T,
  critical_molar_density: T,
  gas_constant: T,
  power_terms: Vec<PowerTerm<T>>,
  gaussian_terms: Vec<GaussianTerm<T>>,
  guess: SaturationGuess<T>,
}

impl<T: RealField> MultiparameterResidual<T>
{
  /// Critical temperature in K, critical pressure in Pa, critical density in
  /// mol/m^3, and the gas constant that the terms were fitted with in
  /// J/(mol K).
  pub fn new(
    critical_temperature: T,
    critical_pressure: T,
    critical_molar_density: T,
    gas_constant: T,
    power_terms: Vec<PowerTerm<T>>,
    gaussian_terms: Vec<GaussianTerm<T>>,
    guess: SaturationGuess<T>)
    -> Result<Self, PropellantError<T>>
  {
    positive_constant("critical temperature", critical_temperature)?;
    positive_constant("critical pressure", critical_pressure)?;
    positive_constant("critical molar density", critical_molar_density)?;
    positive_constant("gas constant", gas_constant)?;
    // A term with a negative density exponent is infinite in the ideal gas.
    let not_negative = |name: &'static str, value: T|
    {
      if !(value >= T::zero()) || !value.is_finite()
      {
        return Err(PropellantError::InvalidConstant { name, value });
      }
      Ok(value)
    };
    for term in &power_terms
    {
      finite_constant("term coefficient", term.coefficient)?;
      not_negative("density exponent", term.density_exponent)?;
      finite_constant("temperature exponent", term.temperature_exponent)?;
    }
    for term in &gaussian_terms
    {
      not_negative("density exponent", term.density_exponent)?;
      for value in [
        term.coefficient,
        term.temperature_exponent,
        term.density_center,
        term.temperature_center,
      ]
      {
        finite_constant("Gaussian term", value)?;
      }
      for value in [term.density_narrowness, term.temperature_narrowness]
      {
        not_negative("Gaussian narrowness", value)?;
      }
    }
    for (coefficient, exponent) in guess.liquid.iter().chain(&guess.vapor)
    {
      finite_constant("saturation guess coefficient", *coefficient)?;
      positive_constant("saturation guess exponent", *exponent)?;
    }
    Ok(Self {
      critical_temperature,
      critical_pressure,
      critical_molar_density,
      gas_constant,
      power_terms,
      gaussian_terms,
      guess,
    })
  }

  /// mol/m^3
  pub fn critical_molar_density(&self) -> T
  {
    self.critical_molar_density
  }

  /// First guess for the density of saturated liquid, mol/m^3, at a
  /// temperature below the critical one.
  pub fn liquid_density_guess(&self, temperature: T) -> T
  {
    self.critical_molar_density
      * (T::one() + self.guess_sum(&self.guess.liquid, temperature))
  }

  /// First guess for the density of saturated vapor, mol/m^3, at a temperature
  /// below the critical one.
  pub fn vapor_density_guess(&self, temperature: T) -> T
  {
    let sum = self.guess_sum(&self.guess.vapor, temperature);
    self.critical_molar_density
      * (self.critical_temperature / temperature * sum).exponential()
  }

  fn guess_sum(&self, pairs: &[(T, T)], temperature: T) -> T
  {
    let theta = T::one() - temperature / self.critical_temperature;
    pairs.iter().fold(T::zero(), |sum, &(coefficient, exponent)|
      sum + coefficient * theta.power(exponent))
  }
}

/// Adds the contribution of one term: `value` is the term, `density` and
/// `temperature` its logarithmic slopes E and F over the term, `bend` and
/// `warp` what `E (E - 1)` and `F (F - 1)` lack in the second slopes.
fn add_term<T: RealField>(
  sum: &mut ResidualProducts<T>,
  value: T,
  density: T,
  temperature: T,
  bend: T,
  warp: T)
{
  let one = T::one();
  sum.value = sum.value + value;
  sum.density = sum.density + value * density;
  sum.density_density =
    sum.density_density + value * (density * (density - one) + bend);
  sum.temperature = sum.temperature + value * temperature;
  sum.temperature_temperature = sum.temperature_temperature
    + value * (temperature * (temperature - one) + warp);
  sum.density_temperature =
    sum.density_temperature + value * density * temperature;
}

impl<T: RealField> ResidualHelmholtz<T> for MultiparameterResidual<T>
{
  fn gas_constant(&self) -> T
  {
    self.gas_constant
  }

  fn critical_temperature(&self) -> T
  {
    self.critical_temperature
  }

  fn critical_pressure(&self) -> T
  {
    self.critical_pressure
  }

  fn products(&self, temperature: T, molar_density: T) -> ResidualProducts<T>
  {
    let two = T::from_f64(2.0);
    let delta = molar_density / self.critical_molar_density;
    let tau = self.critical_temperature / temperature;
    let log_delta = delta.natural_logarithm();
    let log_tau = tau.natural_logarithm();
    // ln(delta^d), also at zero density, where delta^0 is one
    let log_density_power = |exponent: T| if exponent > T::zero()
    {
      exponent * log_delta
    }
    else
    {
      T::zero()
    };
    let mut sum = ResidualProducts::zero();
    for term in &self.power_terms
    {
      // delta^l and the order l as a number; both zero without exponential
      let mut decay = T::zero();
      let mut order = T::zero();
      if term.exponential_order > 0
      {
        decay = T::one();
        for _ in 0..term.exponential_order
        {
          decay = decay * delta;
          order = order + T::one();
        }
      }
      let value = term.coefficient
        * (log_density_power(term.density_exponent)
          + term.temperature_exponent * log_tau - decay).exponential();
      add_term(
        &mut sum,
        value,
        term.density_exponent - order * decay,
        term.temperature_exponent,
        -order * order * decay,
        T::zero());
    }
    for term in &self.gaussian_terms
    {
      let density_offset = delta - term.density_center;
      let temperature_offset = tau - term.temperature_center;
      let density_pull = two * term.density_narrowness * delta;
      let temperature_pull = two * term.temperature_narrowness * tau;
      let value = term.coefficient
        * (log_density_power(term.density_exponent)
          + term.temperature_exponent * log_tau
          - term.density_narrowness * density_offset * density_offset
          - term.temperature_narrowness * temperature_offset
            * temperature_offset).exponential();
      // E - d and F - t
      let density_shift = -density_pull * density_offset;
      let temperature_shift = -temperature_pull * temperature_offset;
      add_term(
        &mut sum,
        value,
        term.density_exponent + density_shift,
        term.temperature_exponent + temperature_shift,
        density_shift - density_pull * delta,
        temperature_shift - temperature_pull * tau);
    }
    sum
  }

  fn saturated_molar_densities(&self, temperature: T)
    -> Result<(T, T), PropellantError<T>>
  {
    if !(temperature > T::zero())
      || !(temperature <= saturation_limit::<T>() * self.critical_temperature)
    {
      return Err(PropellantError::InvalidArgument {
        name: "saturation temperature", value: temperature });
    }
    let density = self.critical_molar_density;
    let first = [
      self.liquid_density_guess(temperature) / density,
      self.vapor_density_guess(temperature) / density,
    ];
    // J and K of the note: pressure and Gibbs energy, both over R T
    let pressure_and_potential = |delta: T|
    {
      let products = self.products(temperature, delta * density);
      (
        delta * products.compressibility_factor(),
        products.value + products.density + delta.natural_logarithm(),
      )
    };
    let failed = |_| PropellantError::DidNotConverge;
    let scales =
      NewtonScales::new(first.to_vec(), vec![T::one(); 2]).map_err(failed)?;
    let solution = solve_system_with_jacobian(
      |deltas: &[T]|
      {
        let (liquid_pressure, liquid_potential) =
          pressure_and_potential(deltas[0]);
        let (vapor_pressure, vapor_potential) =
          pressure_and_potential(deltas[1]);
        vec![
          liquid_pressure - vapor_pressure,
          liquid_potential - vapor_potential,
        ]
      },
      |deltas: &[T]|
      {
        let mut jacobian = DenseMatrix::zeros(2, 2);
        for (column, sign) in [(0, T::one()), (1, -T::one())]
        {
          let slope = sign * self.products(
            temperature, deltas[column] * density).pressure_density_slope();
          jacobian.set(0, column, slope);
          jacobian.set(1, column, slope / deltas[column]);
        }
        jacobian
      },
      &first,
      &scales,
      &NewtonSettings::to_working_precision(MAXIMUM_SATURATION_STEPS))
      .map_err(|_| PropellantError::DidNotConverge)?;
    let [liquid, vapor] = [solution.unknowns[0], solution.unknowns[1]];
    if !(vapor > T::zero()) || !(liquid > T::one()) || !(vapor < T::one())
    {
      return Err(PropellantError::DidNotConverge);
    }
    Ok((liquid * density, vapor * density))
  }

  fn dense_side_molar_density(&self, temperature: T) -> T
  {
    self.liquid_density_guess(temperature) * T::from_f64(DENSE_SIDE_FRACTION)
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  fn no_guess() -> SaturationGuess<f64>
  {
    SaturationGuess { liquid: vec![], vapor: vec![] }
  }

  fn equation(
    power_terms: Vec<PowerTerm<f64>>, gaussian_terms: Vec<GaussianTerm<f64>>)
    -> Result<MultiparameterResidual<f64>, PropellantError<f64>>
  {
    MultiparameterResidual::new(
      150.0, 5.0e6, 1.3e4, 8.3, power_terms, gaussian_terms, no_guess())
  }

  #[test]
  fn one_term_of_each_kind_has_the_slopes_of_its_value()
  {
    let power = PowerTerm {
      coefficient: 0.7,
      density_exponent: 3.0,
      temperature_exponent: 1.5,
      exponential_order: 2,
    };
    let gaussian = GaussianTerm {
      coefficient: -0.4,
      density_exponent: 2.0,
      temperature_exponent: 3.0,
      density_narrowness: 1.7,
      density_center: 0.9,
      temperature_narrowness: 0.8,
      temperature_center: 1.2,
    };
    for equation in [
      equation(vec![power], vec![]).unwrap(),
      equation(vec![], vec![gaussian]).unwrap(),
    ]
    {
      let (temperature, density) = (170.0, 1.0e4);
      let step = 1.0e-4_f64;
      // value as a function of ln(rho) and -ln(T)
      let value = |a: f64, b: f64| equation.products(
        temperature * (-b).exp(), density * a.exp()).value;
      let center = value(0.0, 0.0);
      let first = |plus: f64, minus: f64| (plus - minus) / (2.0 * step);
      let second = |plus: f64, minus: f64|
        (plus - 2.0 * center + minus) / (step * step);
      let by_density = first(value(step, 0.0), value(-step, 0.0));
      let by_temperature = first(value(0.0, step), value(0.0, -step));
      let twice_by_density = second(value(step, 0.0), value(-step, 0.0));
      let twice_by_temperature = second(value(0.0, step), value(0.0, -step));
      let mixed = (value(step, step) - value(step, -step)
        - value(-step, step) + value(-step, -step)) / (4.0 * step * step);
      let products = equation.products(temperature, density);
      assert!((products.density - by_density).abs() < 1.0e-7);
      assert!((products.temperature - by_temperature).abs() < 1.0e-7);
      assert!((products.density_density
        - (twice_by_density - by_density)).abs() < 1.0e-6);
      assert!((products.temperature_temperature
        - (twice_by_temperature - by_temperature)).abs() < 1.0e-6);
      assert!((products.density_temperature - mixed).abs() < 1.0e-6);
    }
  }

  #[test]
  fn invalid_equations_are_refused()
  {
    let term = PowerTerm {
      coefficient: 1.0,
      density_exponent: 1.0,
      temperature_exponent: 1.0,
      exponential_order: 0,
    };
    assert!(equation(vec![term], vec![]).is_ok());
    let bad = PowerTerm { coefficient: f64::NAN, ..term };
    assert!(equation(vec![bad], vec![]).is_err());
    // infinite in the ideal gas
    let bad = PowerTerm { density_exponent: -1.0, ..term };
    assert!(equation(vec![bad], vec![]).is_err());
    let gaussian = GaussianTerm {
      coefficient: 1.0,
      density_exponent: 1.0,
      temperature_exponent: 1.0,
      density_narrowness: -1.0,
      density_center: 1.0,
      temperature_narrowness: 1.0,
      temperature_center: 1.0,
    };
    assert!(equation(vec![], vec![gaussian]).is_err());
    let build = |temperature, pressure, density, constant|
      MultiparameterResidual::new(
        temperature, pressure, density, constant, vec![], vec![], no_guess());
    assert!(build(150.0, 5.0e6, 1.3e4, 8.3).is_ok());
    assert!(build(0.0, 5.0e6, 1.3e4, 8.3).is_err());
    assert!(build(150.0, -5.0e6, 1.3e4, 8.3).is_err());
    assert!(build(150.0, 5.0e6, f64::NAN, 8.3).is_err());
    assert!(build(150.0, 5.0e6, 1.3e4, f64::INFINITY).is_err());
  }
}
