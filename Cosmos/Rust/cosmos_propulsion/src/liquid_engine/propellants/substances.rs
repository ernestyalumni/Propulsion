//! The propellants themselves: their constants and where these come from.
//!
//! Derivation and sources: section 5 to 8, 11 and 17 of
//! `documents/derivations/CryogenicPropellantProperties.md`. C++ twin:
//! `Substances.h`.

use cosmos_numerical::field::RealField;

use super::compressed_liquid::{CompressedLiquid, CompressedLiquidConstants};
use super::helmholtz_fluid::{FluidLimits, HelmholtzFluid};
use super::ideal_gas::{
  EnergyLevels, HeatCapacityPower, IdealGas, DATUM_PRESSURE,
  DATUM_TEMPERATURE};
use super::melting_line::{MeltingLine, MeltingSegment};
use super::peng_robinson::PengRobinson;
use super::residual_helmholtz::{
  GaussianTerm, MultiparameterResidual, PowerTerm, SaturationGuess};
use super::transport::TransportCorrelation;
use super::PropellantError;

/// A fluid with a published reference equation of state.
pub type ReferenceFluid<T> = HelmholtzFluid<T, MultiparameterResidual<T>>;

/// A fluid with the translated Peng-Robinson equation.
pub type CubicFluid<T> = HelmholtzFluid<T, PengRobinson<T>>;

/// What is known of a pure substance besides its equation of state.
struct Substance
{
  /// K
  critical_temperature: f64,
  /// Pa
  critical_pressure: f64,
  /// mol/m^3
  critical_molar_density: f64,
  /// The gas constant the reference equation was fitted with, J/(mol K)
  fitted_gas_constant: f64,
  /// kg/mol
  molar_mass: f64,
  /// K
  triple_temperature: f64,
  /// Pa: the highest pressure admitted here
  highest_pressure: f64,
  /// c_p/R of the ideal gas: the constant, (factor, exponent) of the powers
  /// and (multiplicity, weight, temperature in K) of the levels
  ideal_constant: f64,
  ideal_powers: &'static [(f64, f64)],
  ideal_levels: &'static [(f64, f64, f64)],
  /// (n, d, t, l)
  power_terms: &'static [(f64, f64, f64, u32)],
  /// (n, d, t, eta, epsilon, beta, gamma)
  gaussian_terms: &'static [(f64, f64, f64, f64, f64, f64, f64)],
  liquid_guess: &'static [(f64, f64)],
  vapor_guess: &'static [(f64, f64)],
  /// (lowest temperature, offset in Pa, reference temperature in K,
  /// (factor in Pa, exponent))
  melting: &'static [(f64, f64, f64, &'static [(f64, f64)])],
  /// For the cubic: acentric factor, and temperature in K and molar density in
  /// mol/m^3 of the liquid that boils at one standard atmosphere, all three
  /// from the reference equation
  acentric_factor: f64,
  boiling_temperature: f64,
  boiling_molar_density: f64,
  transport: TransportCorrelation,
}

/// Highest temperature admitted, K. The equation of hydrogen was fitted to
/// here; those of oxygen, above 300 K, and methane, above 625 K, are
/// extrapolated in density (assumption F3 of the note).
const HIGHEST_TEMPERATURE: f64 = 1000.0;

/// Stewart, Jacobsen and Wagner 1991, Eq. 11 and Table 4; melting line of
/// Younglove 1982.
const OXYGEN: Substance = Substance {
  critical_temperature: 154.581,
  critical_pressure: 5.0430e6,
  critical_molar_density: 13_630.0,
  fitted_gas_constant: 8.314_34,
  molar_mass: 0.031_998_8,
  triple_temperature: 54.361,
  highest_pressure: 8.0e7,
  ideal_constant: 3.500_42,
  ideal_powers: &[(1.067_78, -1.5), (0.166_961e-7, 2.0)],
  // the vibration, and the first excited electronic state, 2 to 3 degenerate
  ideal_levels:
    &[(-1.012_58, -1.0, 2242.45), (0.944_365, 2.0 / 3.0, 11_580.4)],
  power_terms: &OXYGEN_POWER_TERMS,
  gaussian_terms: &[],
  liquid_guess: &OXYGEN_LIQUID_GUESS,
  vapor_guess: &OXYGEN_VAPOR_GUESS,
  melting: &[(54.361, -267_226_854.0, 1.0, &[(227_606.348, 1.769)])],
  acentric_factor: 0.022_177_687,
  boiling_temperature: 90.187_808,
  boiling_molar_density: 35_662.966_207,
  transport: TransportCorrelation::Oxygen,
};

/// Setzmann and Wagner 1991, Tables 27 and 33 to 35, Eq. 3.7.
const METHANE: Substance = Substance {
  critical_temperature: 190.564,
  critical_pressure: 4.5992e6,
  critical_molar_density: 10_139.128,
  fitted_gas_constant: 8.314_51,
  molar_mass: 0.016_042_8,
  triple_temperature: 90.6941,
  highest_pressure: 1.0e8,
  ideal_constant: 4.0016,
  ideal_powers: &[],
  ideal_levels: &[
    (-0.008_449, -1.0, 648.0),
    (-4.6942, -1.0, 1957.0),
    (-3.4865, -1.0, 3895.0),
    (-1.6572, -1.0, 5705.0),
    (-1.4115, -1.0, 15_080.0),
  ],
  power_terms: &METHANE_POWER_TERMS,
  gaussian_terms: &METHANE_GAUSSIAN_TERMS,
  liquid_guess: &METHANE_LIQUID_GUESS,
  vapor_guess: &METHANE_VAPOR_GUESS,
  // 11 696 Pa (1 + 24 756.8 (x^1.85 - 1) - 7366.02 (x^2.1 - 1))
  melting: &[(
    90.6941,
    11_696.0 * (1.0 - 24_756.8 + 7366.02),
    90.6941,
    &[(11_696.0 * 24_756.8, 1.85), (-11_696.0 * 7366.02, 2.1)],
  )],
  acentric_factor: 0.011_418_311,
  boiling_temperature: 111.667_205,
  boiling_molar_density: 26_326.811_491,
  transport: TransportCorrelation::Methane,
};

/// Leachman et al. 2009, Tables 4 to 6; melting line of Younglove 1982.
const PARAHYDROGEN: Substance = Substance {
  critical_temperature: 32.938,
  critical_pressure: 1.2858e6,
  critical_molar_density: 15_538.0,
  fitted_gas_constant: 8.314_472,
  molar_mass: 0.002_015_88,
  triple_temperature: 13.8033,
  highest_pressure: 1.0e8,
  ideal_constant: 2.5,
  ideal_powers: &[],
  ideal_levels: &[
    (-4.302_56, -1.0, 499.0),
    (-13.0289, -1.0, 826.5),
    (47.7365, -1.0, 970.8),
    (-50.0013, -1.0, 1166.2),
    (18.6261, -1.0, 1341.4),
    (-0.993_973, -1.0, 5395.0),
    (-0.536_078, -1.0, 10_185.0),
  ],
  power_terms: &PARAHYDROGEN_POWER_TERMS,
  gaussian_terms: &PARAHYDROGEN_GAUSSIAN_TERMS,
  liquid_guess: &PARAHYDROGEN_LIQUID_GUESS,
  vapor_guess: &PARAHYDROGEN_VAPOR_GUESS,
  melting: &[
    (13.8033, -21_281_484.395, 1.0, &[(125_746.643, 1.955)]),
    (22.0, -26_528_911.5, 1.0, &[(248_578.596, 1.764_739)]),
  ],
  acentric_factor: -0.218_603_652,
  boiling_temperature: 20.271_251,
  boiling_molar_density: 35_135.075_118,
  transport: TransportCorrelation::Parahydrogen,
};

fn pairs<T: RealField>(values: &[(f64, f64)]) -> Vec<(T, T)>
{
  values.iter()
    .map(|&(first, second)| (T::from_f64(first), T::from_f64(second)))
    .collect()
}

impl Substance
{
  /// The fluid with one or the other equation of state.
  fn fluid<T, R>(&self, residual: R)
    -> Result<HelmholtzFluid<T, R>, PropellantError<T>>
  where
    T: RealField,
    R: super::residual_helmholtz::ResidualHelmholtz<T>,
  {
    let ideal_gas = IdealGas::new(
      T::from_f64(self.ideal_constant),
      self.ideal_powers.iter().map(|&(factor, exponent)| HeatCapacityPower {
        factor: T::from_f64(factor),
        exponent: T::from_f64(exponent),
      }).collect(),
      self.ideal_levels.iter()
        .map(|&(multiplicity, weight, temperature)| EnergyLevels {
          multiplicity: T::from_f64(multiplicity),
          weight: T::from_f64(weight),
          temperature: T::from_f64(temperature),
        }).collect())?;
    let melting_line = MeltingLine::new(self.melting.iter()
      .map(|&(lowest, offset, reference, terms)| MeltingSegment {
        lowest_temperature: T::from_f64(lowest),
        offset: T::from_f64(offset),
        reference_temperature: T::from_f64(reference),
        terms: pairs(terms),
      }).collect())?;
    HelmholtzFluid::new(
      residual, ideal_gas, melting_line, self.transport,
      T::from_f64(self.molar_mass),
      FluidLimits {
        lowest_temperature: T::from_f64(self.triple_temperature),
        highest_temperature: T::from_f64(HIGHEST_TEMPERATURE),
        highest_pressure: T::from_f64(self.highest_pressure),
      })
  }

  fn reference<T: RealField>(&self)
    -> Result<ReferenceFluid<T>, PropellantError<T>>
  {
    let number = T::from_f64;
    let power_terms = self.power_terms.iter().map(|&(n, d, t, l)| PowerTerm {
      coefficient: number(n),
      density_exponent: number(d),
      temperature_exponent: number(t),
      exponential_order: l,
    }).collect();
    let gaussian_terms = self.gaussian_terms.iter()
      .map(|&(n, d, t, eta, epsilon, beta, gamma)| GaussianTerm {
        coefficient: number(n),
        density_exponent: number(d),
        temperature_exponent: number(t),
        density_narrowness: number(eta),
        density_center: number(epsilon),
        temperature_narrowness: number(beta),
        temperature_center: number(gamma),
      }).collect();
    self.fluid(MultiparameterResidual::new(
      number(self.critical_temperature),
      number(self.critical_pressure),
      number(self.critical_molar_density),
      number(self.fitted_gas_constant),
      power_terms,
      gaussian_terms,
      SaturationGuess {
        liquid: pairs(self.liquid_guess),
        vapor: pairs(self.vapor_guess),
      })?)
  }

  fn cubic<T: RealField>(&self) -> Result<CubicFluid<T>, PropellantError<T>>
  {
    self.fluid(PengRobinson::matching_liquid_density(
      T::from_f64(self.critical_temperature),
      T::from_f64(self.critical_pressure),
      T::from_f64(self.acentric_factor),
      T::from_f64(self.boiling_temperature),
      T::from_f64(DATUM_PRESSURE),
      T::from_f64(self.boiling_molar_density))?)
  }
}

/// Oxygen, 54.361 to 1000 K and to 80 MPa.
pub fn oxygen<T: RealField>() -> Result<ReferenceFluid<T>, PropellantError<T>>
{
  OXYGEN.reference()
}

/// Methane, 90.6941 to 1000 K and to 100 MPa.
pub fn methane<T: RealField>()
  -> Result<ReferenceFluid<T>, PropellantError<T>>
{
  METHANE.reference()
}

/// Parahydrogen, the form of hydrogen that is stored as a liquid, 13.8033 to
/// 1000 K and to 100 MPa. It is taken not to convert into orthohydrogen on its
/// way through an engine.
pub fn parahydrogen<T: RealField>()
  -> Result<ReferenceFluid<T>, PropellantError<T>>
{
  PARAHYDROGEN.reference()
}

/// Oxygen with the translated Peng-Robinson equation. For gases: in the liquid
/// at 800 bar its speed of sound is 47 percent high.
pub fn cubic_oxygen<T: RealField>()
  -> Result<CubicFluid<T>, PropellantError<T>>
{
  OXYGEN.cubic()
}

/// Methane with the translated Peng-Robinson equation. Within 2 percent in
/// density above 300 K; not for a coolant near the critical point.
pub fn cubic_methane<T: RealField>()
  -> Result<CubicFluid<T>, PropellantError<T>>
{
  METHANE.cubic()
}

/// Parahydrogen with the translated Peng-Robinson equation, for gas above
/// 150 K and to 300 bar. A cubic knows nothing of quantum effects.
pub fn cubic_parahydrogen<T: RealField>()
  -> Result<CubicFluid<T>, PropellantError<T>>
{
  PARAHYDROGEN.cubic()
}

/// Density of RP-1 at 60 F over that of water, 999.016 kg/m^3.
const ROCKET_PROPELLANT_1_SPECIFIC_GRAVITY: f64 = 0.808_793_4;

/// J/(kg K) in one Btu/(lb F).
const BRITISH_HEAT_CAPACITY: f64 = 4186.8;

/// Liquid RP-1, 250 to 490 K and to 100 MPa.
///
/// The density is that of Outcalt et al. 2009, measured from 270 to 470 K and
/// to 40 MPa. The authors advise against more than 20 K beyond, and from 540 K
/// their equation gives a negative heat capacity under pressure. Above 450 K
/// and 40 MPa the heat capacity is already low, at the corner of the range by
/// 12 percent.
/// Two properties are estimates: the heat capacity at low pressure, from the
/// general equation for petroleum oils of the U.S. Bureau of Standards
/// (Miscellaneous Publication 97, 1929), and the vapor pressure, from two
/// points in Sutton's Table 7-1.
pub fn rocket_propellant_1<T: RealField>()
  -> Result<CompressedLiquid<T>, PropellantError<T>>
{
  let number = T::from_f64;
  let ice = 273.15;
  let heat_capacity =
    BRITISH_HEAT_CAPACITY / ROCKET_PROPELLANT_1_SPECIFIC_GRAVITY.sqrt();
  CompressedLiquid::new(CompressedLiquidConstants {
    density_scale: number(287.671_29),
    density_base: number(0.533_650_16),
    density_temperature: number(574.262_84),
    density_exponent: number(0.628_866_40),
    tait_factor: number(0.079_635_78),
    tait_pressure: [
      number(320.026_84e6),
      number(-285.519_55e6 / ice),
      number(66.068_79e6 / (ice * ice)),
    ],
    reference_pressure: number(0.083e6),
    // 0.388 + 0.000 45 t with t = 1.8 T - 459.67 in degrees Fahrenheit
    heat_capacity: [
      number(heat_capacity * 0.181_148_5), number(heat_capacity * 0.000_81)],
    datum_temperature: number(DATUM_TEMPERATURE),
    vapor_pressure: [number(20.814_626), number(4545.521)],
    limits: FluidLimits {
      lowest_temperature: number(250.0),
      highest_temperature: number(490.0),
      highest_pressure: number(1.0e8),
    },
  })
}

const OXYGEN_POWER_TERMS: [(f64, f64, f64, u32); 32] = [
  (0.3983768749, 1.0, 0.0, 0),
  (-1.846157454, 1.0, 1.5, 0),
  (0.4183473197, 1.0, 2.5, 0),
  (0.02370620711, 2.0, -0.5, 0),
  (0.09771730573, 2.0, 1.5, 0),
  (0.03017891294, 2.0, 2.0, 0),
  (0.02273353212, 3.0, 0.0, 0),
  (0.01357254086, 3.0, 1.0, 0),
  (-0.04052698943, 3.0, 2.5, 0),
  (0.0005454628515, 6.0, 0.0, 0),
  (0.0005113182277, 7.0, 2.0, 0),
  (2.953466883e-07, 7.0, 5.0, 0),
  (-8.687645072e-05, 8.0, 2.0, 0),
  (-0.2127082589, 1.0, 5.0, 2),
  (0.08735941958, 1.0, 6.0, 2),
  (0.127550919, 2.0, 3.5, 2),
  (-0.09067701064, 2.0, 5.5, 2),
  (-0.03540084206, 3.0, 3.0, 2),
  (-0.03623278059, 3.0, 7.0, 2),
  (0.0132769929, 5.0, 6.0, 2),
  (-0.0003254111865, 6.0, 8.5, 2),
  (-0.008313582932, 7.0, 4.0, 2),
  (0.002124570559, 8.0, 6.5, 2),
  (-0.0008325206232, 10.0, 5.5, 2),
  (-2.626173276e-05, 2.0, 22.0, 4),
  (0.002599581482, 3.0, 11.0, 4),
  (0.009984649663, 3.0, 18.0, 4),
  (0.002199923153, 4.0, 11.0, 4),
  (-0.02591350486, 4.0, 23.0, 4),
  (-0.1259630848, 5.0, 17.0, 4),
  (0.1478355637, 5.0, 18.0, 4),
  (-0.01011251078, 5.0, 23.0, 4),
];

/// First guesses for the saturated densities (note 6): from the fluid files of
/// CoolProp 8.1.0. They only start the iteration.
const OXYGEN_LIQUID_GUESS: [(f64, f64); 6] = [
  (2.39853423, 0.398),
  (-0.960248973, 0.86),
  (4.60852196, 1.704),
  (-4.45990769, 2.122),
  (1.47562391, 4.266),
  (-71.130055, 18.786),
];

const OXYGEN_VAPOR_GUESS: [(f64, f64); 6] = [
  (-4.04589824, 0.311),
  (13.3515804, 0.407),
  (-13.2573949, 0.472),
  (-0.583992943, 1.701),
  (-2.39502381, 4.684),
  (-4.56106261, 16.677),
];

const METHANE_POWER_TERMS: [(f64, f64, f64, u32); 36] = [
  (0.04367901028, 1.0, -0.5, 0),
  (0.6709236199, 1.0, 0.5, 0),
  (-1.765577859, 1.0, 1.0, 0),
  (0.8582330241, 2.0, 0.5, 0),
  (-1.206513052, 2.0, 1.0, 0),
  (0.512046722, 2.0, 1.5, 0),
  (-0.0004000010791, 2.0, 4.5, 0),
  (-0.01247842423, 3.0, 0.0, 0),
  (0.03100269701, 4.0, 1.0, 0),
  (0.001754748522, 4.0, 3.0, 0),
  (-3.171921605e-06, 8.0, 1.0, 0),
  (-2.24034684e-06, 9.0, 3.0, 0),
  (2.947056156e-07, 10.0, 3.0, 0),
  (0.1830487909, 1.0, 0.0, 1),
  (0.1511883679, 1.0, 1.0, 1),
  (-0.4289363877, 1.0, 2.0, 1),
  (0.06894002446, 2.0, 0.0, 1),
  (-0.01408313996, 4.0, 0.0, 1),
  (-0.0306305483, 5.0, 2.0, 1),
  (-0.02969906708, 6.0, 2.0, 1),
  (-0.01932040831, 1.0, 5.0, 2),
  (-0.1105739959, 2.0, 5.0, 2),
  (0.09952548995, 3.0, 5.0, 2),
  (0.008548437825, 4.0, 2.0, 2),
  (-0.06150555662, 4.0, 4.0, 2),
  (-0.04291792423, 3.0, 12.0, 3),
  (-0.0181320729, 5.0, 8.0, 3),
  (0.0344590476, 5.0, 10.0, 3),
  (-0.00238591945, 8.0, 10.0, 3),
  (-0.01159094939, 2.0, 10.0, 4),
  (0.06641693602, 3.0, 14.0, 4),
  (-0.0237154959, 4.0, 12.0, 4),
  (-0.03961624905, 4.0, 18.0, 4),
  (-0.01387292044, 4.0, 22.0, 4),
  (0.03389489599, 5.0, 18.0, 4),
  (-0.002927378753, 6.0, 14.0, 4),
];

const METHANE_GAUSSIAN_TERMS: [(f64, f64, f64, f64, f64, f64, f64); 4] = [
  (9.324799946e-05, 2.0, 2.0, 20.0, 1.0, 200.0, 1.07),
  (-6.287171518, 0.0, 0.0, 40.0, 1.0, 250.0, 1.11),
  (12.71069467, 0.0, 1.0, 40.0, 1.0, 250.0, 1.11),
  (-6.423953466, 0.0, 2.0, 40.0, 1.0, 250.0, 1.11),
];

const METHANE_LIQUID_GUESS: [(f64, f64); 6] = [
  (1.04594504, 0.309),
  (1.13748295, 0.502),
  (0.252678505, 1.402),
  (-0.15127346, 3.858),
  (11.3048431, 10.533),
  (-1807.59491, 19.547),
];

/// Also used by the conductivity correlation.
pub(super) const METHANE_VAPOR_GUESS: [(f64, f64); 6] = [
  (-3.258091, 0.392),
  (24.2789937, 0.606),
  (-25.2564024, 0.631),
  (-0.174940672, 1.024),
  (0.337520972, 2.03),
  (-2.30996998, 4.077),
];

const PARAHYDROGEN_POWER_TERMS: [(f64, f64, f64, u32); 9] = [
  (-7.33375, 1.0, 0.6855, 0),
  (0.01, 4.0, 1.0, 0),
  (2.60375, 1.0, 1.0, 0),
  (4.66279, 1.0, 0.489, 0),
  (0.68239, 2.0, 0.774, 0),
  (-1.47078, 2.0, 1.133, 0),
  (0.135801, 3.0, 1.386, 0),
  (-1.05327, 1.0, 1.619, 1),
  (0.328239, 3.0, 1.162, 1),
];

const PARAHYDROGEN_GAUSSIAN_TERMS: [(f64, f64, f64, f64, f64, f64, f64); 5] = [
  (-0.0577833, 2.0, 3.96, 1.7437, 1.5487, 0.194, 0.8048),
  (0.0449743, 1.0, 5.276, 0.5516, 0.1785, 0.2019, 1.5248),
  (0.0703464, 3.0, 0.99, 0.0634, 1.28, 0.0301, 0.6648),
  (-0.0401766, 1.0, 6.791, 2.1341, 0.6319, 0.2383, 0.6832),
  (0.11951, 1.0, 3.19, 1.777, 1.7104, 0.3253, 1.493),
];

const PARAHYDROGEN_LIQUID_GUESS: [(f64, f64); 6] = [
  (2.42209314, 0.44),
  (-0.810575765, 0.833),
  (5.29244175, 4.399),
  (-801.409984, 8.501),
  (965.415839, 8.893),
  (-2288.92799, 17.08),
];

const PARAHYDROGEN_VAPOR_GUESS: [(f64, f64); 6] = [
  (-5.10239089, 0.533),
  (15.4726332, 1.001),
  (-25.5399381, 1.276),
  (65.897129, 1.876),
  (-53.5619227, 1.958),
  (-9.17829111, 19.379),
];
