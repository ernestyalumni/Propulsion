//! NASA's nine-coefficient form of the standard-state functions of a species.
//!
//! McBride, Zehe and Gordon, NASA/TP-2002-211556, Eqs. 1-3 (p. 2), at the
//! standard pressure of 1 bar:
//!
//! ```text
//! Cp/R =  a1/T^2 + a2/T + a3 + a4 T + a5 T^2 + a6 T^3 + a7 T^4
//! H/RT = -a1/T^2 + a2 ln(T)/T + a3 + a4 T/2 + a5 T^2/3 + a6 T^3/4 + a7 T^4/5
//!        + b1/T
//! S/R  = -a1/(2 T^2) - a2/T + a3 ln(T) + a4 T + a5 T^2/2 + a6 T^3/3
//!        + a7 T^4/4 + b2
//! ```
//!
//! `H` counts the heat of formation: the elements in their reference states
//! have `H = 0` at 298.15 K, so enthalpies of different species may be added.
//! C++ twin: `Thermochemistry/NasaPolynomial.h`.

use cosmos_numerical::field::RealField;

/// a1 to a7, then the integration constants b1 (K) and b2.
pub const COEFFICIENT_COUNT: usize = 9;
const POWER_COUNT: usize = 7;

/// The standard state of one species at one temperature, dimensionless.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StandardState<T: RealField>
{
  /// `Cp / R`.
  pub heat_capacity: T,
  /// `H / (R T)`, heat of formation included.
  pub enthalpy: T,
  /// `S / R` at 1 bar.
  pub entropy: T,
}

impl<T: RealField> StandardState<T>
{
  /// The reference that leaves a species as it is in [`Self::relative_to`].
  pub fn zero() -> Self
  {
    Self { heat_capacity: T::zero(), enthalpy: T::zero(), entropy: T::zero() }
  }

  /// `mu / (R T) = H/(R T) - S/R`, the chemical potential of the pure species
  /// at 1 bar.
  pub fn chemical_potential(&self) -> T
  {
    self.enthalpy - self.entropy
  }

  /// `self - multiple * other`, for a species measured against another.
  pub fn relative_to(&self, other: &Self, multiple: T) -> Self
  {
    Self
    {
      heat_capacity: self.heat_capacity - multiple * other.heat_capacity,
      enthalpy: self.enthalpy - multiple * other.enthalpy,
      entropy: self.entropy - multiple * other.entropy,
    }
  }
}

/// The functions of temperature that multiply the coefficients. They are the
/// same for every species, so a mixture computes them once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemperatureBasis<T: RealField>
{
  /// The temperature the basis was made for, K.
  pub temperature: T,
  reciprocal: T,
  heat_capacity: [T; POWER_COUNT],
  enthalpy: [T; POWER_COUNT],
  entropy: [T; POWER_COUNT],
}

impl<T: RealField> TemperatureBasis<T>
{
  /// `temperature` in K, positive.
  pub fn new(temperature: T) -> Self
  {
    let one = T::one();
    let two = T::from_f64(2.0);
    let three = T::from_f64(3.0);
    let four = T::from_f64(4.0);
    let five = T::from_f64(5.0);
    let t = temperature;
    let reciprocal = one / t;
    let logarithm = t.natural_logarithm();
    let square = t * t;
    let cube = square * t;
    let fourth = square * square;
    Self
    {
      temperature,
      reciprocal,
      heat_capacity: [
        reciprocal * reciprocal, reciprocal, one, t, square, cube, fourth],
      enthalpy: [
        -reciprocal * reciprocal, logarithm * reciprocal, one, t / two,
        square / three, cube / four, fourth / five],
      entropy: [
        -reciprocal * reciprocal / two, -reciprocal, logarithm, t,
        square / two, cube / three, fourth / four],
    }
  }
}

/// The coefficients of one species over one temperature interval.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NasaPolynomial<T: RealField>
{
  coefficients: [T; COEFFICIENT_COUNT],
}

impl<T: RealField> NasaPolynomial<T>
{
  /// From a1 to a7, b1 and b2 as NASA prints them, for temperatures in K.
  pub fn from_f64(coefficients: &[f64; COEFFICIENT_COUNT]) -> Self
  {
    Self
    {
      coefficients: core::array::from_fn(|k| T::from_f64(coefficients[k])),
    }
  }

  /// `Cp/R`, `H/(R T)` and `S/R` at the temperature of `basis` (TP-2002-211556
  /// Eqs. 1-3). The interval of the fit is not checked.
  pub fn standard_state(&self, basis: &TemperatureBasis<T>) -> StandardState<T>
  {
    let mut state = StandardState
    {
      heat_capacity: T::zero(),
      enthalpy: self.coefficients[POWER_COUNT] * basis.reciprocal,
      entropy: self.coefficients[POWER_COUNT + 1],
    };
    for k in 0..POWER_COUNT
    {
      let coefficient = self.coefficients[k];
      state.heat_capacity =
        state.heat_capacity + coefficient * basis.heat_capacity[k];
      state.enthalpy = state.enthalpy + coefficient * basis.enthalpy[k];
      state.entropy = state.entropy + coefficient * basis.entropy[k];
    }
    state
  }

  /// The same heat capacity with b1 and b2 chosen so that `H` and `S` equal
  /// those of `lower` at `temperature`.
  ///
  /// NASA's fits agree at the common point of two intervals (TP-2002-211556
  /// p. 3), but ten printed digits leave gaps of up to 2e-7 in `H/(R T)`. A
  /// gap in the enthalpy of a mixture leaves assigned enthalpies that no
  /// temperature reaches, so the table closes it.
  pub fn continued_from(&self, lower: &Self, temperature: T) -> Self
  {
    let basis = TemperatureBasis::new(temperature);
    let below = lower.standard_state(&basis);
    let above = self.standard_state(&basis);
    let mut joined = *self;
    joined.coefficients[POWER_COUNT] = joined.coefficients[POWER_COUNT]
      + (below.enthalpy - above.enthalpy) * temperature;
    joined.coefficients[POWER_COUNT + 1] =
      joined.coefficients[POWER_COUNT + 1] + (below.entropy - above.entropy);
    joined
  }
}
