//! Viscosity and frozen thermal conductivity of a burnt gas from those of its
//! species (note, section 2).
//!
//! NASA's mixture rule, RP-1311 Eqs. 5.3 to 5.6. CEA adds measured
//! interactions of some pairs (its Eq. 5.7), which are left out here.
//! C++ twin: `Propulsion/LiquidRocketEngine/Cooling/GasTransport.h`.

use cosmos_numerical::field::RealField;

use super::gas_transport_data::{PropertyFit, TRANSPORT_FITS};
use super::{fraction, CoolingError};
use crate::liquid_engine::thermochemistry::species::{
  ATOMIC_MASSES, SPECIES_COUNT, SPECIES_RECORDS};

/// K. The fit of hydrogen atoms, continued below its 1000 K, turns upward just
/// below 500 K.
pub const LOWEST_TRANSPORT_TEMPERATURE: f64 = 500.0;

/// Upper end of the fits used, K.
pub const HIGHEST_TRANSPORT_TEMPERATURE: f64 = 5000.0;

/// Mole fraction of species without data above which a gas is refused. Chosen:
/// 30 times what burnt oxygen and methane has.
pub const LARGEST_UNCOVERED_MOLE_FRACTION: f64 = 0.01;

/// Pa s in a micropoise.
const MICROPOISE: f64 = 1.0e-7;

/// W/(m K) in a microwatt/(cm K).
const MICROWATT_PER_CENTIMETER_KELVIN: f64 = 1.0e-4;

/// Of a gas mixture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasTransport<T: RealField>
{
  /// Pa s.
  pub dynamic_viscosity: T,
  /// Without the heat carried by reactions, W/(m K).
  pub frozen_thermal_conductivity: T,
  /// Share of the molecules that have transport data.
  pub covered_mole_fraction: T,
}

impl<T: RealField> GasTransport<T>
{
  /// mu c_p / lambda. The heat capacity in J/(kg K) has to be the frozen one,
  /// because the conductivity is.
  pub fn frozen_prandtl_number(&self, frozen_heat_capacity: T) -> T
  {
    self.dynamic_viscosity * frozen_heat_capacity
      / self.frozen_thermal_conductivity
  }
}

/// The fitted property at a temperature in K, in the unit of the fit.
fn evaluate<T: RealField>(fit: &PropertyFit, temperature: T) -> T
{
  let [a, b, c, d] = if temperature < T::from_f64(fit.boundary)
  {
    fit.low
  }
  else
  {
    fit.high
  }.map(T::from_f64);
  (a * temperature.natural_logarithm() + (b + c / temperature) / temperature
    + d).exponential()
}

/// kg/mol.
fn molar_mass<T: RealField>(species: usize) -> T
{
  let atoms = &SPECIES_RECORDS[species].atoms;
  let mass = atoms.iter().zip(&ATOMIC_MASSES).map(|(n, m)| n * m).sum();
  T::from_f64(mass)
}

/// Transport properties at a temperature in K of a gas whose mole fractions
/// are in the order of `Species`. The pressure does not matter for a dilute
/// gas.
pub fn gas_transport_properties<T: RealField>(
  temperature: T,
  mole_fractions: &[T; SPECIES_COUNT])
  -> Result<GasTransport<T>, CoolingError<T>>
{
  if !(temperature >= T::from_f64(LOWEST_TRANSPORT_TEMPERATURE)
    && temperature <= T::from_f64(HIGHEST_TRANSPORT_TEMPERATURE))
  {
    return Err(CoolingError::InvalidInput {
      name: "gas temperature", value: temperature });
  }
  let zero = T::zero();
  let one = T::one();
  let mut covered = zero;
  let mut total = zero;
  // Mole fraction, molar mass, viscosity, conductivity.
  let mut gases = Vec::with_capacity(SPECIES_COUNT);
  for (species, x) in mole_fractions.iter().enumerate()
  {
    let x = fraction("mole fraction", *x)?;
    total = total + x;
    if let Some(fit) = &TRANSPORT_FITS[species]
    {
      covered = covered + x;
      if x > zero
      {
        gases.push([
          x,
          molar_mass(species),
          T::from_f64(MICROPOISE) * evaluate(&fit.viscosity, temperature),
          T::from_f64(MICROWATT_PER_CENTIMETER_KELVIN)
            * evaluate(&fit.conductivity, temperature),
        ]);
      }
    }
  }
  if !(total > zero)
  {
    return Err(CoolingError::InvalidInput {
      name: "sum of the mole fractions", value: total });
  }
  let uncovered = one - covered / total;
  if uncovered > T::from_f64(LARGEST_UNCOVERED_MOLE_FRACTION)
  {
    return Err(CoolingError::UncoveredSpecies { mole_fraction: uncovered });
  }

  let two = T::from_f64(2.0);
  let mut viscosity = zero;
  let mut conductivity = zero;
  for (i, [x_i, m_i, mu_i, lambda_i]) in gases.iter().copied().enumerate()
  {
    let mut viscous_sum = x_i;
    let mut thermal_sum = x_i;
    for (j, [x_j, m_j, mu_j, _]) in gases.iter().copied().enumerate()
    {
      if j == i
      {
        continue;
      }
      let sum = m_i + m_j;
      let root = one
        + (mu_i / mu_j * (m_j / m_i).square_root()).square_root();
      let phi = root * root / T::from_f64(4.0)
        * (two * m_j / sum).square_root();
      let psi = phi * (one + T::from_f64(2.41) * (m_i - m_j)
        * (m_i - T::from_f64(0.142) * m_j) / (sum * sum));
      viscous_sum = viscous_sum + x_j * phi;
      thermal_sum = thermal_sum + x_j * psi;
    }
    viscosity = viscosity + x_i * mu_i / viscous_sum;
    conductivity = conductivity + x_i * lambda_i / thermal_sum;
  }
  Ok(GasTransport
  {
    dynamic_viscosity: viscosity,
    frozen_thermal_conductivity: conductivity,
    covered_mole_fraction: covered / total,
  })
}

#[cfg(test)]
mod tests
{
  use super::super::test_support::{assert_close, refused};
  use super::*;
  use crate::liquid_engine::thermochemistry::species::Species;

  fn mixture(parts: &[(Species, f64)]) -> [f64; SPECIES_COUNT]
  {
    let mut fractions = [0.0; SPECIES_COUNT];
    for (species, x) in parts
    {
      fractions[species.index()] = *x;
    }
    fractions
  }

  /// A mixture of one gas is that gas. Nitrogen at 1000 K by hand from the
  /// coefficients of `trans.inp`: ln mu = 6.0313, ln lambda = 6.4732.
  #[test]
  fn pure_gas_is_its_fit()
  {
    let nitrogen = mixture(&[(Species::Nitrogen, 1.0)]);
    let found = gas_transport_properties(1000.0, &nitrogen).unwrap();
    assert_close(found.dynamic_viscosity, 1.0e-7 * f64::exp(6.0313), 1.0e-4);
    assert_close(
      found.frozen_thermal_conductivity, 1.0e-4 * f64::exp(6.4732), 1.0e-4);
    assert_eq!(found.covered_mole_fraction, 1.0);
    // The two intervals meet to the accuracy of the fits.
    let below = gas_transport_properties(999.999_999, &nitrogen).unwrap();
    assert_close(below.dynamic_viscosity, found.dynamic_viscosity, 2.0e-3);
    assert_close(
      below.frozen_thermal_conductivity, found.frozen_thermal_conductivity,
      2.0e-3);
  }

  /// Molecules of the same mass, viscosity and conductivity do not notice each
  /// other: carbon monoxide has the coefficients of nitrogen in NASA's table.
  #[test]
  fn equal_molecules_mix_without_effect()
  {
    let pure = gas_transport_properties(
      2500.0, &mixture(&[(Species::Nitrogen, 1.0)])).unwrap();
    let mixed = gas_transport_properties(
      2500.0,
      &mixture(&[(Species::Nitrogen, 0.4), (Species::CarbonMonoxide, 0.6)]))
      .unwrap();
    // Their masses differ by 1e-4.
    assert_close(mixed.dynamic_viscosity, pure.dynamic_viscosity, 1.0e-4);
    assert_close(
      mixed.frozen_thermal_conductivity, pure.frozen_thermal_conductivity,
      1.0e-4);
  }

  /// Two gases of very different mass, against the rule worked out for a pair:
  /// mu = mu_1 / (1 + R phi_12) + mu_2 / (1 + phi_21 / R) with R = x_2 / x_1,
  /// and the same for the conductivity with psi. Wilke's phi also has to obey
  /// phi_21 mu_1 M_2 = phi_12 mu_2 M_1.
  #[test]
  fn a_pair_of_gases_by_hand()
  {
    let (x_1, x_2) = (0.35, 0.65);
    let temperature = 1500.0;
    let pure = |species| gas_transport_properties(
      temperature, &mixture(&[(species, 1.0)])).unwrap();
    let (one, two) = (pure(Species::Hydrogen), pure(Species::Water));
    let (m_1, m_2) = (2.01588, 18.01528);
    let phi = |mu_i: f64, mu_j: f64, m_i: f64, m_j: f64|
      (1.0 + (mu_i / mu_j).sqrt() * (m_j / m_i).powf(0.25)).powi(2)
        / (8.0 * (1.0 + m_i / m_j)).sqrt();
    let (mu_1, mu_2) = (one.dynamic_viscosity, two.dynamic_viscosity);
    let phi_12 = phi(mu_1, mu_2, m_1, m_2);
    let phi_21 = phi(mu_2, mu_1, m_2, m_1);
    assert_close(phi_21 * mu_1 * m_2, phi_12 * mu_2 * m_1, 1.0e-13);
    let psi = |phi: f64, m_i: f64, m_j: f64| phi * (1.0
      + 2.41 * (m_i - m_j) * (m_i - 0.142 * m_j) / (m_i + m_j).powi(2));
    let ratio = x_2 / x_1;
    let found = gas_transport_properties(
      temperature,
      &mixture(&[(Species::Hydrogen, x_1), (Species::Water, x_2)])).unwrap();
    assert_close(
      found.dynamic_viscosity,
      mu_1 / (1.0 + ratio * phi_12) + mu_2 / (1.0 + phi_21 / ratio), 1.0e-6);
    assert_close(
      found.frozen_thermal_conductivity,
      one.frozen_thermal_conductivity / (1.0 + ratio * psi(phi_12, m_1, m_2))
        + two.frozen_thermal_conductivity
          / (1.0 + psi(phi_21, m_2, m_1) / ratio),
      1.0e-6);
  }

  /// Hydrogen burnt in air at 3000 K: viscosity in millipoise and frozen
  /// conductivity in millicalorie/(cm s K) of example 2 of NASA's CEA2
  /// (`test/main_interface/reference_output/example2.out`, commit 7640d8fc),
  /// first and second density, without the 0.7 % of argon. CEA uses measured
  /// interactions of pairs, so the mixture rule alone may differ: it is 2.8 %
  /// low in viscosity and 2 to 3.5 % low in conductivity.
  #[test]
  fn hot_air_with_hydrogen_as_nasa_calculates_it()
  {
    use Species::*;
    for (fractions, viscosity, conductivity) in [
      (
        mixture(&[
          (CarbonMonoxide, 0.170705772533581e-3),
          (CarbonDioxide, 0.710881455558636e-4),
          (HydrogenAtom, 0.407311351817471e-1),
          (Hydrogen, 0.672664872701465e-1),
          (Water, 0.207330847746831),
          (NitrogenAtom, 0.105722398433616e-4),
          (NitricOxide, 0.123021499655014e-1),
          (Nitrogen, 0.585694265474062),
          (OxygenAtom, 0.153886484094796e-1),
          (Hydroxyl, 0.451658088540598e-1),
          (Oxygen, 0.187567252486008e-1)]),
        0.935760499961917, 0.628979431432464),
      (
        mixture(&[
          (CarbonMonoxide, 0.184174931660265e-3),
          (HydrogenAtom, 0.142874416952341),
          (Hydrogen, 0.827190198739082e-1),
          (Water, 0.958067748077456e-1),
          (NitricOxide, 0.137052467204353e-1),
          (Nitrogen, 0.514496043013081),
          (OxygenAtom, 0.578595999439189e-1),
          (Hydroxyl, 0.595337741233333e-1),
          (Oxygen, 0.265007174818317e-1)]),
        0.940138625915723, 0.726529017470931),
    ]
    {
      let found = gas_transport_properties(3000.0, &fractions).unwrap();
      assert_close(found.dynamic_viscosity, 1.0e-4 * viscosity, 0.03);
      assert_close(
        found.frozen_thermal_conductivity, 0.4184 * conductivity, 0.036);
    }
  }

  /// Burnt oxygen and methane at 3700 K and at 2200 K against Cantera 3.2.0,
  /// gri30.yaml, mixture-averaged transport, 300 bar, same mole fractions.
  /// Cantera uses another potential for each species and another average of
  /// the conductivity: 4 and 2 % apart in viscosity, 2 and 8 % in conductivity.
  #[test]
  fn burnt_oxygen_and_methane_against_cantera()
  {
    use Species::*;
    let gas = mixture(&[
      (CarbonMonoxide, 0.155), (CarbonDioxide, 0.152), (HydrogenAtom, 0.0148),
      (Hydrogen, 0.0603), (Water, 0.5126), (OxygenAtom, 0.0092),
      (Oxygen, 0.0299), (Hydroxyl, 0.0662)]);
    for (temperature, viscosity, conductivity) in
      [(3700.0, 1.0623476e-4, 0.3843939), (2200.0, 7.3940943e-5, 0.2494771)]
    {
      let found = gas_transport_properties(temperature, &gas).unwrap();
      assert_close(found.dynamic_viscosity, viscosity, 0.05);
      assert_close(found.frozen_thermal_conductivity, conductivity, 0.08);
    }
  }

  /// Every species with data can be the whole gas, and gives positive numbers
  /// that rise with temperature.
  #[test]
  fn every_fit_rises_with_temperature()
  {
    for species in 0..SPECIES_COUNT
    {
      let mut fractions = [0.0; SPECIES_COUNT];
      fractions[species] = 1.0;
      if TRANSPORT_FITS[species].is_none()
      {
        assert_eq!(
          gas_transport_properties(2000.0, &fractions),
          Err(CoolingError::UncoveredSpecies { mole_fraction: 1.0 }));
        continue;
      }
      let mut before = [0.0, 0.0];
      for step in 0..=90
      {
        let temperature = 500.0 + 50.0 * f64::from(step);
        let found = gas_transport_properties(temperature, &fractions).unwrap();
        let now =
          [found.dynamic_viscosity, found.frozen_thermal_conductivity];
        // Fits of neighboring intervals differ by up to 1 %.
        assert!(now[0] > 0.99 * before[0] && now[1] > 0.97 * before[1],
          "{species} at {temperature}: {before:?} {now:?}");
        before = now;
      }
    }
  }

  #[test]
  fn refuses_what_it_does_not_know()
  {
    let steam = mixture(&[(Species::Water, 1.0)]);
    for temperature in [499.0, 5001.0, f64::NAN]
    {
      assert!(refused(
        gas_transport_properties(temperature, &steam), "gas temperature"));
    }
    let negative =
      mixture(&[(Species::Water, 1.0), (Species::Hydrogen, -0.1)]);
    assert!(refused(
      gas_transport_properties(2000.0, &negative), "mole fraction"));
    assert!(refused(
      gas_transport_properties(2000.0, &mixture(&[])),
      "sum of the mole fractions"));
    let ozone = mixture(&[(Species::Water, 0.98), (Species::Ozone, 0.02)]);
    assert!(matches!(
      gas_transport_properties(2000.0, &ozone),
      Err(CoolingError::UncoveredSpecies { .. })));
  }
}
