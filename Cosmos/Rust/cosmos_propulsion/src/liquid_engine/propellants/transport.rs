//! Viscosity and thermal conductivity as functions of temperature and density.
//!
//! Each correlation is a dilute-gas part, a residual part in density and, for
//! the conductivity, the enhancement near the critical point. Reducing
//! constants are those of the papers.
//!
//! Derivation: `documents/derivations/CryogenicPropellantProperties.md`
//! section 12, with the sources. C++ twin: `Transport.h`.

use cosmos_numerical::field::RealField;

use super::fluid_state::{FluidState, TransportProperties};
use super::ideal_gas::IdealGas;
use super::residual_helmholtz::ResidualHelmholtz;
use super::substances::METHANE_VAPOR_GUESS;

/// J/K, exact by the definition of the kelvin.
pub const BOLTZMANN_CONSTANT_SI: f64 = 1.380_649e-23;

/// 1/mol, exact by the definition of the mole.
pub const AVOGADRO_CONSTANT_SI: f64 = 6.022_140_76e23;

/// Pa s in a micropascal second, and W in a microwatt.
const MICRO: f64 = 1.0e-6;
const MILLI: f64 = 1.0e-3;

/// Which substance the properties belong to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TransportCorrelation
{
  /// Lemmon and Jacobsen 2004.
  Oxygen,
  /// Viscosity of Sotiriadou et al. 2025, conductivity of Friend et al. 1989.
  Methane,
  /// Muzny et al. 2013 with the erratum of 2022, Assael et al. 2011.
  Parahydrogen,
}

impl TransportCorrelation
{
  /// Properties of a state of this substance that was calculated with an
  /// equation of state, an ideal gas and a molar mass in kg/mol.
  pub fn properties<T: RealField, R: ResidualHelmholtz<T>>(
    self, residual: &R, ideal_gas: &IdealGas<T>, molar_mass: T,
    state: &FluidState<T>)
    -> TransportProperties<T>
  {
    let temperature = state.temperature;
    let density = state.density / molar_mass;
    match self
    {
      Self::Oxygen =>
      {
        let viscosity = oxygen_viscosity(temperature, density);
        TransportProperties {
          dynamic_viscosity: viscosity,
          thermal_conductivity:
            oxygen_background_conductivity(temperature, density)
              + OXYGEN_ENHANCEMENT.conductivity(
                residual, molar_mass, state, viscosity),
        }
      }
      Self::Methane =>
      {
        let viscosity = methane_viscosity(temperature, density);
        TransportProperties {
          dynamic_viscosity: viscosity,
          thermal_conductivity:
            methane_background_conductivity(
              temperature, density, ideal_gas.heat_capacity(temperature))
              + methane_enhancement(
                residual, temperature, density, viscosity),
        }
      }
      Self::Parahydrogen =>
      {
        let viscosity = hydrogen_viscosity(temperature, density);
        TransportProperties {
          dynamic_viscosity: viscosity,
          thermal_conductivity:
            parahydrogen_background_conductivity(temperature, density)
              + PARAHYDROGEN_ENHANCEMENT.conductivity(
                residual, molar_mass, state, viscosity),
        }
      }
    }
  }
}

/// `sum c_i x^i`, the constant first.
fn polynomial<T: RealField>(coefficients: &[f64], argument: T) -> T
{
  coefficients.iter().rev().fold(T::zero(), |sum, &coefficient|
    sum * argument + T::from_f64(coefficient))
}

/// `sum N tau^t delta^d exp(-delta^l)` over terms (N, t, d, l), without the
/// exponential where l is zero.
fn density_terms<T: RealField>(terms: &[(f64, f64, f64, f64)], tau: T, delta: T)
  -> T
{
  terms.iter().fold(T::zero(), |sum, &(factor, tau_power, power, order)|
  {
    let term = T::from_f64(factor) * tau.power(T::from_f64(tau_power))
      * delta.power(T::from_f64(power));
    sum + if order > 0.0
    {
      term * (-delta.power(T::from_f64(order))).exponential()
    }
    else
    {
      term
    }
  })
}

/// Viscosity of a dilute gas, uPa s (Chapman and Enskog): `factor` times the
/// root of molar mass in g/mol times temperature, over diameter in nm squared
/// and collision integral.
fn chapman_enskog<T: RealField>(
  factor: f64, molar_mass: f64, diameter: f64, temperature: T, integral: T)
  -> T
{
  T::from_f64(factor / (diameter * diameter))
    * (T::from_f64(molar_mass) * temperature).square_root() / integral
}

// ---------------------------------------------------------------- oxygen

/// Critical temperature in K and molar density in mol/m^3.
const OXYGEN_CRITICAL: (f64, f64) = (154.581, 13_630.0);
/// Molar mass in g/mol, diameter in nm, well depth over k in K.
const OXYGEN_MOLECULE: (f64, f64, f64) = (31.9988, 0.3428, 118.5);
const OXYGEN_COLLISION: [f64; 5] =
  [0.431, -0.4623, 0.084_06, 0.005_341, -0.003_31];
const OXYGEN_VISCOSITY: [(f64, f64, f64, f64); 5] = [
  (17.67, 0.05, 1.0, 0.0),
  (0.4042, 0.0, 5.0, 0.0),
  (0.000_107_7, 2.10, 12.0, 0.0),
  (0.3510, 0.0, 8.0, 1.0),
  (-13.67, 0.5, 1.0, 2.0),
];
const OXYGEN_CONDUCTIVITY: [(f64, f64, f64, f64); 6] = [
  (15.31, 0.0, 1.0, 0.0),
  (8.898, 0.0, 3.0, 0.0),
  (-0.7336, 0.3, 4.0, 0.0),
  (6.728, 4.3, 5.0, 2.0),
  (-4.374, 0.5, 7.0, 2.0),
  (-0.4747, 1.8, 10.0, 2.0),
];
const OXYGEN_ENHANCEMENT: CriticalEnhancement = CriticalEnhancement {
  critical_pressure: 5.0430e6,
  critical_molar_density: 13_630.0,
  amplitude: 0.055,
  correlation_length: 0.24e-9,
  cutoff_length: 0.51e-9,
  reference_temperature: 309.162,
};

/// uPa s
fn oxygen_dilute_viscosity<T: RealField>(temperature: T) -> T
{
  let (molar_mass, diameter, well_depth) = OXYGEN_MOLECULE;
  let logarithm = (temperature / T::from_f64(well_depth)).natural_logarithm();
  chapman_enskog(
    0.026_695_8, molar_mass, diameter, temperature,
    polynomial(&OXYGEN_COLLISION, logarithm).exponential())
}

/// Viscosity of oxygen, Pa s, at a temperature in K and a molar density in
/// mol/m^3 (Lemmon and Jacobsen 2004; 5 percent).
pub fn oxygen_viscosity<T: RealField>(temperature: T, molar_density: T) -> T
{
  let tau = T::from_f64(OXYGEN_CRITICAL.0) / temperature;
  let delta = molar_density / T::from_f64(OXYGEN_CRITICAL.1);
  T::from_f64(MICRO) * (oxygen_dilute_viscosity(temperature)
    + density_terms(&OXYGEN_VISCOSITY, tau, delta))
}

/// Conductivity of oxygen without the critical enhancement, W/(m K).
pub fn oxygen_background_conductivity<T: RealField>(
  temperature: T, molar_density: T) -> T
{
  let tau = T::from_f64(OXYGEN_CRITICAL.0) / temperature;
  let delta = molar_density / T::from_f64(OXYGEN_CRITICAL.1);
  T::from_f64(MILLI)
    * (T::from_f64(1.036) * oxygen_dilute_viscosity(temperature)
      + T::from_f64(6.283) * tau.power(T::from_f64(-0.9))
      - T::from_f64(4.262) * tau.power(T::from_f64(-0.6))
      + density_terms(&OXYGEN_CONDUCTIVITY, tau, delta))
}

// --------------------------------------------------------------- methane

/// Critical temperature in K and molar density in mol/m^3 of the viscosity.
const METHANE_CRITICAL: (f64, f64) = (190.564, 10_139.128);
/// Diameter in m, well depth over k in K, for the initial density dependence.
const METHANE_MOLECULE: (f64, f64) = (0.4115e-9, 112.2);
/// uPa s at 298.15 K.
const METHANE_DILUTE_VISCOSITY: f64 = 11.0631;
/// a_1 to a_8, after a zero for the power 0.
const METHANE_DILUTE: [f64; 9] = [
  0.0, 0.873_963, -0.117_213, 3.292_56e-4, 0.026_509_1, -0.009_116_59,
  -0.001_650_50, 0.001_788_860, -3.388_60e-4,
];
/// Second viscosity virial coefficient: b_0 to b_6 in powers of T*^(-1/4).
const METHANE_VIRIAL: [f64; 7] = [
  -19.572_881, 219.739_99, -1015.3226, 2471.012_51, -3375.1717, 2491.6597,
  -787.260_86,
];
/// The two terms that remain, with their exponents.
const METHANE_VIRIAL_TAIL: [(f64, f64); 2] =
  [(14.085_455, -2.5), (-0.346_641_58, -5.5)];
/// Critical temperature in K and molar density in mol/m^3 of the conductivity.
const METHANE_CONDUCTIVITY_CRITICAL: (f64, f64) = (190.551, 10_139.0);
/// C_1 to C_9 of the collision integral, times t^((i - 1)/3 - 1).
const METHANE_COLLISION: [f64; 9] = [
  -3.032_813_828_1, 16.918_880_086, -37.189_364_917, 41.288_861_858,
  -24.615_921_140, 8.948_843_095_9, -1.873_924_504_2, 0.209_661_013_90,
  -0.009_657_043_707_4,
];
/// (j, s, r, 0) of the residual conductivity: j delta^r tau^s.
const METHANE_CONDUCTIVITY: [(f64, f64, f64, f64); 6] = [
  (2.414_920_7, 0.0, 1.0, 0.0),
  (0.551_663_31, 0.0, 3.0, 0.0),
  (-0.528_377_34, 0.0, 4.0, 0.0),
  (0.073_809_553, 1.0, 4.0, 0.0),
  (0.244_655_07, 0.0, 5.0, 0.0),
  (-0.047_613_626, 1.0, 5.0, 0.0),
];

/// Viscosity of methane, Pa s, at a temperature in K and a molar density in
/// mol/m^3 (Sotiriadou et al. 2025; 0.8 to 4 percent to 625 K, shown by the
/// authors to extrapolate well to 1500 K).
pub fn methane_viscosity<T: RealField>(temperature: T, molar_density: T) -> T
{
  let one = T::one();
  let logarithm = (temperature / T::from_f64(298.15)).natural_logarithm();
  let dilute = T::from_f64(METHANE_DILUTE_VISCOSITY)
    * polynomial(&METHANE_DILUTE, logarithm).exponential();
  let scaled = temperature / T::from_f64(METHANE_MOLECULE.1);
  let virial = METHANE_VIRIAL_TAIL.iter().fold(
    polynomial(&METHANE_VIRIAL, scaled.power(T::from_f64(-0.25))),
    |sum, &(factor, exponent)|
      sum + T::from_f64(factor) * scaled.power(T::from_f64(exponent)));
  let packing =
    T::from_f64(molar_volume_of_cubes(METHANE_MOLECULE.0)) * molar_density;
  let reduced = temperature / T::from_f64(METHANE_CRITICAL.0);
  let ratio = molar_density / T::from_f64(METHANE_CRITICAL.1);
  let rational = ratio * ratio * polynomial(&[0.293_514, 0.923], ratio)
    / (T::from_f64(2.57) + reduced - ratio);
  let series = polynomial(
    &[0.0, 1.653_650_300_856, 4.218_535_015_2, -2.846_307_84, 0.775_32],
    ratio);
  let warmth = T::from_f64(0.513) + reduced.power(T::from_f64(-1.48));
  let residual = ratio.power(T::from_f64(2.0 / 3.0)) * reduced.square_root()
    * (rational + warmth * series);
  T::from_f64(MICRO) * (dilute * (one + virial * packing) + residual)
}

/// Conductivity of methane without the critical enhancement, W/(m K), at a
/// temperature in K, a molar density in mol/m^3 and the ideal-gas c_p over R
/// (Friend et al. 1989; 2 percent to 700 K). Extrapolated above; estimate: 5
/// percent at 900 K (note 12.2).
pub fn methane_background_conductivity<T: RealField>(
  temperature: T, molar_density: T, ideal_heat_capacity: T) -> T
{
  let one = T::one();
  let critical = T::from_f64(METHANE_CONDUCTIVITY_CRITICAL.0);
  let critical_density = T::from_f64(METHANE_CONDUCTIVITY_CRITICAL.1);
  let tau = critical / temperature;
  let delta = molar_density / critical_density;
  let scaled = temperature / T::from_f64(174.0);
  let viscosity = T::from_f64(10.50) * scaled.square_root()
    * polynomial(&METHANE_COLLISION, scaled.power(T::from_f64(1.0 / 3.0)))
    / scaled;
  let exchange =
    T::from_f64(1.458_850) - T::from_f64(0.437_716_2) / scaled;
  let dilute = T::from_f64(0.518_26) * viscosity
    * (T::from_f64(3.75)
      + exchange * (ideal_heat_capacity - T::from_f64(2.5)));
  let vapor_density = if temperature < critical && delta < one
  {
    methane_vapor_density_guess(temperature) / critical_density
  }
  else
  {
    one
  };
  let residual = T::from_f64(6.296_38)
    * (density_terms(&METHANE_CONDUCTIVITY, tau, delta)
      + T::from_f64(1.555_461_2) * delta * delta / vapor_density);
  T::from_f64(MILLI) * (dilute + residual)
}

/// Critical enhancement of the conductivity of methane, W/(m K), with the
/// viscosity in Pa s (Friend et al. 1989).
pub fn methane_enhancement<T: RealField, R: ResidualHelmholtz<T>>(
  residual: &R, temperature: T, molar_density: T, viscosity: T) -> T
{
  let one = T::one();
  let tau = T::from_f64(METHANE_CONDUCTIVITY_CRITICAL.0) / temperature;
  let delta = molar_density / T::from_f64(METHANE_CONDUCTIVITY_CRITICAL.1);
  let products = residual.products(temperature, molar_density);
  let slope = products.pressure_temperature_slope();
  let susceptibility = T::from_f64(0.286_31) * delta * tau
    / products.pressure_density_slope();
  let dilution = one - delta;
  let damping = (-(T::from_f64(2.646)
      * (one - one / tau).absolute_value().square_root()
    + T::from_f64(2.678) * dilution * dilution
    - T::from_f64(0.637) * dilution)).exponential();
  T::from_f64(MILLI * 91.855 * MICRO) / (viscosity * tau * tau)
    * slope * slope * susceptibility.power(T::from_f64(0.4681)) * damping
}

/// Density of saturated methane vapor, mol/m^3, within 0.05 percent.
fn methane_vapor_density_guess<T: RealField>(temperature: T) -> T
{
  let (critical, critical_density) = METHANE_CRITICAL;
  let ratio = temperature / T::from_f64(critical);
  let sum = METHANE_VAPOR_GUESS.iter().fold(
    T::zero(), |sum, &(coefficient, exponent)|
      sum + T::from_f64(coefficient)
        * (T::one() - ratio).power(T::from_f64(exponent)));
  T::from_f64(critical_density) * (sum / ratio).exponential()
}

// -------------------------------------------------------------- hydrogen

/// Molar mass in g/mol, diameter in nm, well depth over k in K.
const HYDROGEN_MOLECULE: (f64, f64, f64) = (2.015_88, 0.297, 30.41);
const HYDROGEN_COLLISION: [f64; 5] =
  [0.209_630, -0.455_274, 0.143_602, -0.033_532_5, 0.002_769_81];
/// b_0 to b_6 in powers of 1/T*.
const HYDROGEN_VIRIAL: [f64; 7] =
  [-0.1870, 2.4871, 3.7151, -11.0972, 9.0965, -3.8292, 0.5166];
/// c_1 to c_6.
const HYDROGEN_VISCOSITY: [f64; 6] = [
  6.434_496_73, 0.045_633_406_8, 0.232_797_868, 0.958_326_120, 0.127_941_189,
  0.363_576_595,
];
/// Reducing temperature in K and density in kg/m^3 of the viscosity.
const HYDROGEN_VISCOSITY_SCALE: (f64, f64) = (33.145, 90.909_090_909);
/// Reducing temperature in K and density in kg/m^3 of the conductivity.
const PARAHYDROGEN_CRITICAL: (f64, f64) = (32.938, 31.322_743_44);
const PARAHYDROGEN_DILUTE_ABOVE: [f64; 8] = [
  -1.245, 310.212, -331.004, 246.016, -65.781, 10.826, -0.519_659,
  0.014_397_9,
];
const PARAHYDROGEN_DILUTE_BELOW: [f64; 7] = [
  14_230.4, -19_392.2, 15_837.9, -4818.12, 728.639, -35.7365, 1.0,
];
/// P_1 to P_5 and S_1 to S_5, after a zero for the power 0.
const PARAHYDROGEN_CONDUCTIVITY: [[f64; 6]; 2] = [
  [0.0, 0.026_597_5, -0.001_338_26, 0.013_021_9, -0.005_676_78, -9.2338e-5],
  [0.0, -0.001_217_27, 0.003_666_63, 0.003_887_15, -0.009_210_55,
    0.004_007_23],
];
const PARAHYDROGEN_ENHANCEMENT: CriticalEnhancement = CriticalEnhancement {
  critical_pressure: 1.2858e6,
  critical_molar_density: 15_538.0,
  amplitude: 0.052,
  correlation_length: 0.15e-9,
  cutoff_length: 0.50e-9,
  reference_temperature: 49.407,
};

/// Viscosity of hydrogen, Pa s, at a temperature in K and a molar density in
/// mol/m^3 (Muzny et al. 2013 with the erratum of 2022; 4 percent). Fitted to
/// normal hydrogen and taken to hold for parahydrogen.
pub fn hydrogen_viscosity<T: RealField>(temperature: T, molar_density: T) -> T
{
  let one = T::one();
  let (molar_mass, diameter, well_depth) = HYDROGEN_MOLECULE;
  let scaled = temperature / T::from_f64(well_depth);
  let dilute = chapman_enskog(
    0.021_357, molar_mass, diameter, temperature,
    polynomial(&HYDROGEN_COLLISION, scaled.natural_logarithm())
      .exponential());
  let virial = polynomial(&HYDROGEN_VIRIAL, one / scaled);
  let packing =
    T::from_f64(molar_volume_of_cubes(diameter * 1.0e-9)) * molar_density;
  let reduced = temperature / T::from_f64(HYDROGEN_VISCOSITY_SCALE.0);
  let ratio = molar_density
    * T::from_f64(molar_mass * MILLI / HYDROGEN_VISCOSITY_SCALE.1);
  let square = ratio * ratio;
  let [scale, linear, inverse, rational, offset, sixth] =
    HYDROGEN_VISCOSITY.map(|value| T::from_f64(value));
  let residual = scale * square
    * (linear * reduced + inverse / reduced
      + rational * square / (offset + reduced)
      + sixth * square * square * square).exponential();
  T::from_f64(MICRO) * (dilute * (one + virial * packing) + residual)
}

/// Conductivity of parahydrogen without the critical enhancement, W/(m K), at
/// a temperature in K and a molar density in mol/m^3 (Assael et al. 2011).
pub fn parahydrogen_background_conductivity<T: RealField>(
  temperature: T, molar_density: T) -> T
{
  let reduced = temperature / T::from_f64(PARAHYDROGEN_CRITICAL.0);
  let ratio = molar_density
    * T::from_f64(HYDROGEN_MOLECULE.0 * MILLI / PARAHYDROGEN_CRITICAL.1);
  let [cold, warm] = &PARAHYDROGEN_CONDUCTIVITY;
  polynomial(&PARAHYDROGEN_DILUTE_ABOVE, reduced)
    / polynomial(&PARAHYDROGEN_DILUTE_BELOW, reduced)
    + polynomial(cold, ratio) + reduced * polynomial(warm, ratio)
}

/// Avogadro's number of cubes with this edge in m, m^3/mol.
fn molar_volume_of_cubes(edge: f64) -> f64
{
  AVOGADRO_CONSTANT_SI * edge * edge * edge
}

// --------------------------------------------------- critical enhancement

/// R_0, nu and gamma: the same for every fluid (note 12.4).
const ENHANCEMENT_AMPLITUDE: f64 = 1.01;
const CORRELATION_EXPONENT: f64 = 0.63;
const SUSCEPTIBILITY_EXPONENT: f64 = 1.2415;

/// What a fluid needs for the simplified Olchowy-Sengers enhancement of the
/// thermal conductivity.
#[derive(Clone, Copy, Debug, PartialEq)]
struct CriticalEnhancement
{
  /// Pa
  critical_pressure: f64,
  /// mol/m^3
  critical_molar_density: f64,
  /// Gamma, of the susceptibility
  amplitude: f64,
  /// xi_0, m
  correlation_length: f64,
  /// 1/q_D, m
  cutoff_length: f64,
  /// The temperature above which fluctuations are not counted, K
  reference_temperature: f64,
}

impl CriticalEnhancement
{
  /// W/(m K) for a state with this viscosity in Pa s.
  fn conductivity<T: RealField, R: ResidualHelmholtz<T>>(
    &self, residual: &R, molar_mass: T, state: &FluidState<T>, viscosity: T)
    -> T
  {
    let one = T::one();
    let two = T::from_f64(2.0);
    let three = T::from_f64(3.0);
    let pi = T::pi();
    let density = state.density / molar_mass;
    let critical_density = T::from_f64(self.critical_molar_density);
    let reference = T::from_f64(self.reference_temperature);
    let susceptibility = |temperature: T|
      T::from_f64(self.critical_pressure) * density
        / (critical_density * critical_density * residual.gas_constant()
          * temperature
          * residual.products(temperature, density).pressure_density_slope());
    let excess = susceptibility(state.temperature)
      - reference / state.temperature * susceptibility(reference);
    if !(excess > T::zero())
    {
      return T::zero();
    }
    let length = T::from_f64(self.correlation_length)
      * (excess / T::from_f64(self.amplitude)).power(
        T::from_f64(CORRELATION_EXPONENT / SUSCEPTIBILITY_EXPONENT));
    let reach = length / T::from_f64(self.cutoff_length);
    let share = state.isochoric_heat_capacity / state.isobaric_heat_capacity;
    let whole =
      two / pi * ((one - share) * reach.arctangent() + share * reach);
    let dilution = reach * critical_density / density;
    let background = two / pi * (one
      - (-one / (one / reach + dilution * dilution / three)).exponential());
    // density times heat capacity is the same per mole and per kilogram
    state.density * state.isobaric_heat_capacity
      * T::from_f64(ENHANCEMENT_AMPLITUDE * BOLTZMANN_CONSTANT_SI)
      * state.temperature
      / (T::from_f64(6.0) * pi * viscosity * length) * (whole - background)
  }
}

// ------------------------------------------------------------------ RP-1

/// Kinematic viscosity of RP-1 at 0.083 MPa: a, b, c of
/// `ln nu/(mm^2/s) = a/(T/273.15 K - b) + c` (Outcalt et al. 2009).
const ROCKET_PROPELLANT_VISCOSITY: [f64; 3] = [2.170_38, 0.424_087, -2.567_15];
/// Slope of the logarithm of the viscosity with pressure at 300 K, 1/MPa, and
/// its change per 100 K. Fitted here to NISTIR 6646, Table 12.
const ROCKET_PROPELLANT_THICKENING: [f64; 2] = [0.010_972, -0.001_196];
/// lambda_0, n, slope and m of
/// `lambda_0 y^(-n) (1 + slope p/MPa y^m)`, y = T/293.15 K, W/(m K). Fitted
/// here to NISTIR 6646, Table 10.
const ROCKET_PROPELLANT_CONDUCTIVITY: [f64; 4] =
  [0.114_65, 0.7066, 0.002_438_7, 1.531];

/// Viscosity of RP-1, Pa s, at a temperature in K and a pressure in Pa.
/// `reference_density` is that of the liquid at `reference_pressure`, for
/// which the low-pressure formula holds.
pub fn rocket_propellant_1_viscosity<T: RealField>(
  temperature: T, pressure: T, reference_density: T, reference_pressure: T)
  -> T
{
  let [numerator, pole, offset] =
    ROCKET_PROPELLANT_VISCOSITY.map(|value| T::from_f64(value));
  let kinematic = T::from_f64(MICRO)
    * (numerator / (temperature / T::from_f64(273.15) - pole) + offset)
      .exponential();
  let [slope, change] =
    ROCKET_PROPELLANT_THICKENING.map(|value| T::from_f64(value));
  let hundreds = (temperature - T::from_f64(300.0)) / T::from_f64(100.0);
  kinematic * reference_density * ((slope + change * hundreds)
    * (pressure - reference_pressure) * T::from_f64(MICRO)).exponential()
}

/// Conductivity of RP-1, W/(m K), at a temperature in K and a pressure in Pa.
pub fn rocket_propellant_1_conductivity<T: RealField>(
  temperature: T, pressure: T) -> T
{
  let [scale, fall, slope, rise] =
    ROCKET_PROPELLANT_CONDUCTIVITY.map(|value| T::from_f64(value));
  let reduced = temperature / T::from_f64(293.15);
  scale * reduced.power(-fall) * (T::one()
    + slope * pressure * T::from_f64(MICRO) * reduced.power(rise))
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::liquid_engine::propellants::substances::{
    methane, oxygen, parahydrogen, ReferenceFluid};
  use crate::liquid_engine::propellants::{Phase, Propellant};

  fn assert_close(found: f64, expected: f64, tolerance: f64)
  {
    assert!(
      (found / expected - 1.0).abs() < tolerance,
      "{found} instead of {expected}");
  }

  /// Transport properties at a temperature in K and a density in mol/m^3.
  fn at_density(fluid: &ReferenceFluid<f64>, temperature: f64, density: f64)
    -> TransportProperties<f64>
  {
    let pressure = fluid.residual().pressure(temperature, density);
    let state = fluid.state(temperature, pressure).unwrap();
    assert_close(state.density, density * fluid.molar_mass(), 1.0e-6);
    fluid.transport_properties(&state)
  }

  #[test]
  fn oxygen_reproduces_the_check_values_of_its_paper()
  {
    // Lemmon and Jacobsen 2004, Table V: K, mol/m^3, Pa s, W/(m K)
    for (temperature, viscosity, conductivity) in
      [(100.0, 7.70243e-6, 8.94334e-3), (300.0, 20.6307e-6, 26.4403e-3)]
    {
      assert_close(oxygen_viscosity(temperature, 0.0), viscosity, 1.0e-6);
      assert_close(
        oxygen_background_conductivity(temperature, 0.0), conductivity,
        1.0e-6);
    }
    let fluid = oxygen().unwrap();
    for (temperature, density, viscosity, conductivity, tolerance) in [
      (100.0, 35_000.0, 172.136e-6, 146.044e-3, 1.0e-5),
      (200.0, 10_000.0, 22.4445e-6, 34.6124e-3, 1.0e-5),
      (300.0, 5_000.0, 23.7577e-6, 32.5491e-3, 1.0e-5),
      // in the critical region, where most of it is the enhancement
      (154.6, 13_600.0, 24.7898e-6, 377.476e-3, 1.0e-4),
    ]
    {
      let found = at_density(&fluid, temperature, density);
      assert_close(found.dynamic_viscosity, viscosity, 1.0e-5);
      assert_close(found.thermal_conductivity, conductivity, tolerance);
    }
  }

  #[test]
  fn hydrogen_reproduces_the_check_values_of_its_papers()
  {
    let molar = |density: f64| density / 0.002_015_88;
    // Muzny et al., erratum of 2022, at 40 K: kg/m^3, Pa s
    for (density, viscosity) in
      [(0.0, 1.9772e-6), (50.0, 5.9905e-6), (100.0, 49.034e-6)]
    {
      assert_close(
        hydrogen_viscosity(40.0, molar(density)), viscosity, 2.0e-5);
    }
    // Assael et al. 2011, Table 7, parahydrogen: K, W/(m K) at zero density
    for (temperature, conductivity) in
      [(298.15, 192.38e-3), (35.0, 27.222e-3), (18.0, 13.643e-3)]
    {
      assert_close(
        parahydrogen_background_conductivity(temperature, 0.0), conductivity,
        4.0e-5);
    }
    let fluid = parahydrogen().unwrap();
    for (temperature, density, conductivity, tolerance) in [
      (298.15, 0.80844, 192.81e-3, 1.0e-4),
      (298.15, 14.4813, 207.85e-3, 1.0e-4),
      (18.0, 75.0, 100.52e-3, 1.0e-4),
      // the paper uses another viscosity in the enhancement
      (35.0, 30.0, 70.335e-3, 2.0e-2),
    ]
    {
      let found = at_density(&fluid, temperature, molar(density));
      assert_close(found.thermal_conductivity, conductivity, tolerance);
    }
  }

  #[test]
  fn methane_reproduces_the_check_values_of_its_papers()
  {
    // Sotiriadou et al. 2025 at 300 K: kg/m^3, Pa s
    for (density, viscosity) in
      [(0.0, 11.1230e-6), (3.2, 11.1891e-6), (75.0, 13.7130e-6)]
    {
      assert_close(
        methane_viscosity(300.0, density / 0.016_042_8), viscosity, 1.0e-5);
    }
    // Friend et al. 1989, Table A3: K, Pa, W/(m K). The table was made with
    // the paper's own equation of state and viscosity; with that viscosity the
    // enhancement at 200 K and 5 MPa would give 40.396 instead of 40.620.
    let fluid = methane().unwrap();
    for (temperature, pressure, conductivity) in [
      (150.0, 2.0e7, 157.7e-3), (150.0, 5.0e6, 136.5e-3),
      (180.0, 5.0e6, 93.3e-3), (200.0, 5.0e6, 40.4e-3),
      (200.0, 5.0e7, 144.8e-3), (210.0, 1.0e7, 73.1e-3),
      (220.0, 1.0e7, 63.5e-3), (240.0, 2.0e7, 78.7e-3),
      (240.0, 5.0e7, 119.7e-3),
    ]
    {
      let state = fluid.state(temperature, pressure).unwrap();
      assert_close(
        fluid.transport_properties(&state).thermal_conductivity, conductivity,
        6.0e-3);
    }
  }

  #[test]
  fn methane_conductivity_agrees_with_another_copy_of_the_paper()
  {
    // CoolProp 8.1.0, AbstractState("HEOS", "Methane"), conductivity() at a
    // temperature in K and a density in mol/m^3. The critical enhancement,
    // for which it has another viscosity, is below 0.4 percent here.
    let fluid = methane().unwrap();
    for (temperature, density, conductivity) in [
      (100.0, 28_000.0, 0.213_347_611_3),
      (150.0, 23_000.0, 0.138_380_730_4),
      (150.0, 300.0, 0.016_327_794_69),
      (300.0, 100.0, 0.034_492_032_16),
      (600.0, 5_000.0, 0.099_259_179_88),
      (800.0, 3_000.0, 0.138_385_746_3),
    ]
    {
      assert_close(
        at_density(&fluid, temperature, density).thermal_conductivity,
        conductivity, 6.0e-5);
    }
  }

  #[test]
  fn hot_dilute_methane_agrees_with_kinetic_theory()
  {
    // Cantera 3.2.0, gri30.yaml, multicomponent transport, pure CH4 at 101 325
    // Pa: K, Pa s, W/(m K). The conductivity is extrapolated above 700 K.
    let fluid = methane().unwrap();
    for (temperature, viscosity, conductivity) in [
      (500.0, 17.084e-6, 68.61e-3), (700.0, 21.710e-6, 109.22e-3),
      (900.0, 25.773e-6, 151.75e-3), (1000.0, 27.658e-6, 173.96e-3),
    ]
    {
      let state = fluid.state(temperature, 101_325.0).unwrap();
      let found = fluid.transport_properties(&state);
      assert_close(found.dynamic_viscosity, viscosity, 0.013);
      assert_close(found.thermal_conductivity, conductivity, 0.027);
    }
  }

  #[test]
  fn the_guess_for_methane_vapor_is_close_to_the_saturated_density()
  {
    let fluid = methane::<f64>().unwrap();
    for temperature in [95.0, 130.0, 170.0, 188.0]
    {
      let vapor =
        fluid.saturation_at_temperature(temperature).unwrap().vapor;
      assert_close(
        methane_vapor_density_guess(temperature) * fluid.molar_mass(),
        vapor.density, 1.0e-3);
    }
  }

  #[test]
  fn conductivity_peaks_near_the_critical_density_and_not_far_away()
  {
    for (fluid, temperature, density) in [
      (oxygen::<f64>().unwrap(), 160.0, 13_630.0),
      (methane().unwrap(), 195.0, 10_139.0),
      (parahydrogen().unwrap(), 34.0, 15_538.0),
    ]
    {
      let background = |density: f64| match fluid.limits().lowest_temperature
      {
        lowest if lowest > 80.0 => methane_background_conductivity(
          temperature, density, fluid.ideal_gas().heat_capacity(temperature)),
        lowest if lowest > 20.0 =>
          oxygen_background_conductivity(temperature, density),
        _ => parahydrogen_background_conductivity(temperature, density),
      };
      let share = |density: f64|
      {
        let whole =
          at_density(&fluid, temperature, density).thermal_conductivity;
        whole / background(density) - 1.0
      };
      let peak = share(density);
      assert!(peak > 0.25, "{peak}");
      for far in [0.05, 2.4]
      {
        let small = share(far * density);
        assert!(small > -1.0e-12 && small < 0.2 * peak, "{small} {peak}");
      }
    }
  }

  #[test]
  fn the_two_phases_of_one_temperature_are_far_apart()
  {
    let fluid = oxygen::<f64>().unwrap();
    let saturation = fluid.saturation_at_temperature(100.0).unwrap();
    assert_eq!(saturation.liquid.phase, Phase::Liquid);
    let liquid = fluid.transport_properties(&saturation.liquid);
    let vapor = fluid.transport_properties(&saturation.vapor);
    assert!(liquid.dynamic_viscosity > 15.0 * vapor.dynamic_viscosity);
    assert!(liquid.thermal_conductivity > 10.0 * vapor.thermal_conductivity);
    // Prandtl number of a gas is near 0.8
    let prandtl =
      vapor.prandtl_number(saturation.vapor.isobaric_heat_capacity);
    assert!(prandtl > 0.7 && prandtl < 1.0, "{prandtl}");
  }
}
