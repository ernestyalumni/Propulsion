//! Fuel-rich gas that reactions do not take all the way to equilibrium.
//!
//! A fuel-rich preburner runs at 700-1200 K, set by the turbine. The oxygen
//! burns in thin hot layers, and the rest of the fuel mixes in within
//! milliseconds. Below some 2300 K methane no longer breaks that fast, so the
//! gas keeps the composition it had at that temperature. Three descriptions
//! bound it (derivation note, section 8, with the measured temperatures and the
//! finite-rate runs behind them):
//!
//! - [`complete_combustion`]: the oxygen burns to carbon dioxide and water, and
//!   the excess fuel only takes up heat. With methane no other gas of the same
//!   atoms and enthalpy is hotter. Oxygen/methane gas was measured 15 and 28 %
//!   colder, the means of two test series.
//! - `equilibrium` without graphite: right on average for the staged combustion
//!   tests, and 12 % too hot for the gas generator tests.
//! - [`diluted_core`]: the oxygen burns with part of the fuel to equilibrium,
//!   and the rest of the fuel dilutes that core without reacting. With
//!   [`METHANE_CORE_MIXTURE_RATIO`] it follows the finite-rate runs and is
//!   right on average for the gas generator tests.
//!
//! Equilibrium with graphite is none of these: soot takes far longer to form.
//! With hydrogen all three agree, because steam in hydrogen is the equilibrium.
//! C++ twin: `Thermochemistry/Preburner.h`.

use cosmos_numerical::field::RealField;

use super::equilibrium::{equilibrium, CarbonPhase, StartingPoint};
use super::gas_state::{
  frozen_state, AssignedState, Composition, GasState};
use super::reactants::PropellantStream;
use super::species::{
  Species, ThermodynamicTable, CARBON, ELEMENT_COUNT, HYDROGEN, NITROGEN,
  OXYGEN, SPECIES_COUNT};
use super::SolutionStatus;

/// Mixture ratio of the reacting core of a fuel-rich oxygen/methane flame.
///
/// An estimate. 36 finite-rate runs (GRI-Mech 3.0; 69 to 900 bar, overall
/// mixture ratios of 0.2 to 0.5, methane mixed in over 0.1 to 5 ms) ask for
/// 1.74 to 1.99, and methane that enters at 500 to 700 K for 1.69 to 1.89. With
/// 1.9 the temperatures of 21 gas generator tests come out right on average,
/// with a scatter of 5.5 % (derivation note, section 8).
pub const METHANE_CORE_MIXTURE_RATIO: f64 = 1.9;

/// Largest relative departure of a stream from the formula of its fuel.
const FORMULA_TOLERANCE: f64 = 1.0e-6;
/// Where the temperature search starts, K; any value in range will do.
const FIRST_TEMPERATURE: f64 = 1000.0;

/// The gas in which the oxygen has burnt `fuel` completely and the excess, be
/// it fuel or oxygen, is inert.
///
/// `propellants` is one kilogram of `fuel`, oxygen and perhaps nitrogen, which
/// stays inert too. `fuel` is a species of the table made of hydrogen, or of
/// carbon and hydrogen; the status is `InvalidInput` for anything else, such as
/// RP-1, whose vapour the table does not hold.
pub fn complete_combustion<T: RealField>(
  table: &ThermodynamicTable<T>,
  propellants: &PropellantStream<T>,
  fuel: Species,
  pressure: T) -> GasState<T>
{
  let zero = T::zero();
  let two = T::from_f64(2.0);
  let amounts = propellants.element_amounts();
  let atoms = table.atoms(fuel.index());
  let is_fuel = atoms[HYDROGEN] > zero && atoms[OXYGEN] == zero
    && atoms[NITROGEN] == zero && amounts[HYDROGEN] > zero;
  let fuel_amount = amounts[HYDROGEN] / atoms[HYDROGEN];
  let carbon_of_fuel = fuel_amount * atoms[CARBON];
  let mismatch = (amounts[CARBON] - carbon_of_fuel).absolute_value();
  if !is_fuel || !(mismatch <= T::from_f64(FORMULA_TOLERANCE) * carbon_of_fuel)
  {
    return GasState::failed(SolutionStatus::InvalidInput, 0);
  }

  // CcHh + (c + h/4) O2 -> c CO2 + h/2 H2O.
  let oxygen_atoms_per_fuel = two * atoms[CARBON] + atoms[HYDROGEN] / two;
  let burnt = fuel_amount.minimum(amounts[OXYGEN] / oxygen_atoms_per_fuel);
  let mut moles = [zero; SPECIES_COUNT];
  moles[fuel.index()] = fuel_amount - burnt;
  moles[Species::CarbonDioxide.index()] = burnt * atoms[CARBON];
  moles[Species::Water.index()] = burnt * atoms[HYDROGEN] / two;
  moles[Species::Oxygen.index()] =
    (amounts[OXYGEN] - burnt * oxygen_atoms_per_fuel).maximum(zero) / two;
  moles[Species::Nitrogen.index()] = amounts[NITROGEN] / two;
  unreacting_gas(table, &moles, propellants.specific_enthalpy(), pressure)
}

/// The gas in which a core of `core_mixture_ratio` has reached equilibrium and
/// the rest of the fuel dilutes it without reacting.
///
/// `fuel` must consist of `fuel_species`, a species of the table; it enters
/// with any enthalpy. The core burns all of the oxidizer at constant enthalpy
/// and `pressure`, without soot. It is never richer than the whole: from an
/// overall `mixture_ratio` of `core_mixture_ratio` on, all of the fuel reacts.
/// The state returned is that of the frozen mixture.
pub fn diluted_core<T: RealField>(
  table: &ThermodynamicTable<T>,
  oxidizer: &PropellantStream<T>,
  fuel: &PropellantStream<T>,
  fuel_species: Species,
  mixture_ratio: T,
  core_mixture_ratio: T,
  pressure: T) -> GasState<T>
{
  let one = T::one();
  if !(core_mixture_ratio > T::zero())
    || !consists_of(table, fuel, fuel_species)
  {
    return GasState::failed(SolutionStatus::InvalidInput, 0);
  }
  let core_ratio = core_mixture_ratio.maximum(mixture_ratio);
  let (Ok(whole), Ok(core)) = (
    PropellantStream::mixed(oxidizer, fuel, mixture_ratio),
    PropellantStream::mixed(oxidizer, fuel, core_ratio)) else
  {
    return GasState::failed(SolutionStatus::InvalidInput, 0);
  };
  let burnt = equilibrium(
    table,
    core.element_amounts(),
    AssignedState::SpecificEnthalpy(core.specific_enthalpy()),
    pressure,
    CarbonPhase::GasOnly,
    &StartingPoint::cold());
  if !burnt.is_converged()
  {
    return GasState::failed(burnt.status, burnt.iteration_count);
  }
  // Both hold the same oxidizer: r/(1 + r) of the whole, r_c/(1 + r_c) of the
  // core.
  let core_mass = mixture_ratio * (one + core_ratio)
    / (core_ratio * (one + mixture_ratio));
  let mut moles = burnt.composition.mole_fractions
    .map(|fraction| core_mass * burnt.composition.gas_amount * fraction);
  let k = fuel_species.index();
  moles[k] =
    moles[k] + (one - core_mass).maximum(T::zero()) / table.molar_mass(k);
  unreacting_gas(table, &moles, whole.specific_enthalpy(), pressure)
}

/// Whether a kilogram of `stream` holds the atoms of a kilogram of `species`.
fn consists_of<T: RealField>(
  table: &ThermodynamicTable<T>,
  stream: &PropellantStream<T>,
  species: Species) -> bool
{
  let j = species.index();
  let tolerance = T::from_f64(FORMULA_TOLERANCE);
  table.is_included(j) && (0..ELEMENT_COUNT).all(|i| {
    let molecules = stream.element_amounts()[i] * table.molar_mass(j);
    (molecules - table.atoms(j)[i]).absolute_value() <= tolerance
  })
}

/// A kilogram of gas made of `moles`, in mol, that holds `specific_enthalpy`.
/// `frozen_state` refuses species the table leaves out.
fn unreacting_gas<T: RealField>(
  table: &ThermodynamicTable<T>,
  moles: &[T; SPECIES_COUNT],
  specific_enthalpy: T,
  pressure: T) -> GasState<T>
{
  let mut gas_amount = T::zero();
  for j in 0..SPECIES_COUNT
  {
    gas_amount = gas_amount + moles[j];
  }
  let composition = Composition
  {
    mole_fractions: moles.map(|amount| amount / gas_amount),
    gas_amount,
    graphite_amount: T::zero(),
  };
  frozen_state(
    table,
    &composition,
    AssignedState::SpecificEnthalpy(specific_enthalpy),
    pressure,
    T::from_f64(FIRST_TEMPERATURE))
}

#[cfg(test)]
mod tests
{
  use super::*;
  use super::super::nasa_polynomial::TemperatureBasis;
  use super::super::species::SPECIES_RECORDS;

  type Stream = PropellantStream<f64>;

  fn mixture(fuel: Stream, mixture_ratio: f64) -> Stream
  {
    Stream::mixed(&Stream::liquid_oxygen(), &fuel, mixture_ratio).unwrap()
  }

  fn at_equilibrium(
    table: &ThermodynamicTable<f64>,
    propellants: &Stream,
    pressure: f64) -> GasState<f64>
  {
    let gas = equilibrium(
      table, propellants.element_amounts(),
      AssignedState::SpecificEnthalpy(propellants.specific_enthalpy()),
      pressure, CarbonPhase::GasOnly, &StartingPoint::cold());
    assert!(gas.is_converged());
    gas
  }

  fn methane_core(
    table: &ThermodynamicTable<f64>,
    mixture_ratio: f64,
    pressure: f64) -> GasState<f64>
  {
    let gas = diluted_core(
      table, &Stream::liquid_oxygen(), &Stream::liquid_methane(),
      Species::Methane, mixture_ratio, METHANE_CORE_MIXTURE_RATIO, pressure);
    assert!(gas.is_converged());
    gas
  }

  #[test]
  fn complete_combustion_matches_an_independent_enthalpy_balance()
  {
    // Cantera 3.2.0 with the same species data: the composition written down by
    // hand from CH4 + 2 O2 = CO2 + 2 H2O and H2 + O2/2 = H2O, the temperature
    // by bisection of its enthalpy. Columns: fuel, O/F, T, 1000 M, cp.
    let table = ThermodynamicTable::<f64>::new();
    let methane = (Stream::liquid_methane(), Species::Methane);
    let hydrogen = (Stream::liquid_hydrogen(), Species::Hydrogen);
    for ((stream, fuel), ratio, temperature, mass, heat_capacity) in [
      (methane, 0.2, 765.55178565, 17.49658460, 3399.596351),
      (methane, 0.3, 1019.91396889, 18.12859082, 3801.612296),
      (methane, 0.5, 1425.73941160, 19.24059536, 4015.426917),
      (hydrogen, 0.7, 692.71383186, 3.42699600, 8793.818463),
      (hydrogen, 0.919, 902.19777895, 3.86847372, 8027.419149),
      (methane, 50.0, 842.15641202, 31.38667869, 1118.833506)]
    {
      let propellants = mixture(stream, ratio);
      let gas = complete_combustion(&table, &propellants, fuel, 1.0e7);
      assert!(gas.is_converged());
      assert!((gas.temperature / temperature - 1.0).abs() < 3.0e-7);
      assert!((gas.molar_mass / (1.0e-3 * mass) - 1.0).abs() < 1.0e-9);
      assert!((gas.heat_capacity / heat_capacity - 1.0).abs() < 1.0e-6);
      assert_brings_its_propellants(&gas, &propellants);
    }
  }

  fn assert_brings_its_propellants(gas: &GasState<f64>, propellants: &Stream)
  {
    let enthalpy = propellants.specific_enthalpy();
    assert!((gas.specific_enthalpy / enthalpy - 1.0).abs() < 1.0e-12);
    for i in 0..ELEMENT_COUNT
    {
      let expected = propellants.element_amounts()[i];
      assert!((gas.element_amounts[i] - expected).abs() <= 2.0e-12 * expected);
    }
  }

  #[test]
  fn no_other_gas_of_the_same_atoms_is_hotter()
  {
    // Give each element the enthalpy that makes CH4, CO2, H2O and N2 worth
    // exactly theirs. If every other gas has more than its atoms are worth, a
    // mixture of those four has the least enthalpy at each temperature, so at
    // a given enthalpy the highest temperature. Graphite alone has less.
    let table = ThermodynamicTable::<f64>::new();
    for k in 0..28
    {
      let basis = TemperatureBasis::new(300.0 + 100.0 * k as f64);
      let enthalpy =
        |j: usize| table.standard_state(j, &basis).enthalpy;
      let methane = enthalpy(Species::Methane.index());
      let dioxide = enthalpy(Species::CarbonDioxide.index());
      let water = enthalpy(Species::Water.index());
      let hydrogen = (methane - dioxide + 2.0 * water) / 8.0;
      let worth = [methane - 4.0 * hydrogen, hydrogen, water - 2.0 * hydrogen,
        enthalpy(Species::Nitrogen.index()) / 2.0];
      for (j, record) in SPECIES_RECORDS.iter().enumerate()
      {
        let atoms: f64 =
          (0..ELEMENT_COUNT).map(|i| record.atoms[i] * worth[i]).sum();
        assert!(enthalpy(j) >= atoms - 1.0e-10 * atoms.abs(),
          "{} at {} K", record.formula, basis.temperature);
      }
      assert!(table.graphite(&basis).enthalpy < worth[CARBON]);
    }
  }

  #[test]
  fn a_diluted_core_matches_an_independent_calculation()
  {
    // Cantera 3.2.0 with the same species data: the core by its equilibrium
    // solver inside a bisection of the enthalpy, then the frozen mixture by
    // another. Columns: O/F, core O/F, Pa, J/kg added to the methane, T,
    // 1000 M, cp, mole fractions of H2 and CO.
    let table = ThermodynamicTable::<f64>::new();
    let oxygen = Stream::liquid_oxygen();
    for (ratio, core, pressure, added, temperature, mass, heat_capacity,
      hydrogen, monoxide) in [
      (0.2, 1.9, 6.9e6, 0.0, 536.043236, 15.90022038, 2788.92768,
        0.103945348, 0.078047888),
      (0.3, 1.9, 3.0e7, 0.0, 737.094796, 15.84866817, 3198.54245,
        0.143488436, 0.107714511),
      (0.5, 1.9, 3.0e7, 0.0, 1043.879703, 15.76403330, 3467.92767,
        0.206154262, 0.154756759),
      (0.3, 1.7, 5.0e7, 1.4e6, 989.053935, 15.41961081, 3753.04573,
        0.178636400, 0.120101118),
      (0.4, 3.0, 9.0e7, 0.0, 1072.574988, 17.61105249, 3685.64524,
        0.038209882, 0.069472303)]
    {
      let fuel = Stream::liquid_methane().with_added_enthalpy(added);
      let gas = diluted_core(&table, &oxygen, &fuel, Species::Methane, ratio,
        core, pressure);
      assert!(gas.is_converged());
      assert!((gas.temperature / temperature - 1.0).abs() < 3.0e-7);
      assert!((gas.molar_mass / (1.0e-3 * mass) - 1.0).abs() < 1.0e-8);
      assert!((gas.heat_capacity / heat_capacity - 1.0).abs() < 1.0e-6);
      let fractions = gas.composition.mole_fractions;
      assert!((fractions[Species::Hydrogen.index()] - hydrogen).abs() < 1.0e-8);
      assert!((fractions[Species::CarbonMonoxide.index()] - monoxide).abs()
        < 1.0e-8);
      assert_brings_its_propellants(&gas, &mixture(fuel, ratio));
    }
  }

  #[test]
  fn a_core_no_richer_than_the_whole_is_the_whole()
  {
    let table = ThermodynamicTable::<f64>::new();
    for ratio in [0.3, 0.6, 3.6]
    {
      let expected = at_equilibrium(
        &table, &mixture(Stream::liquid_methane(), ratio), 3.0e7);
      for core in [0.1, ratio]
      {
        let gas = diluted_core(&table, &Stream::liquid_oxygen(),
          &Stream::liquid_methane(), Species::Methane, ratio, core, 3.0e7);
        assert!((gas.temperature / expected.temperature - 1.0).abs() < 1.0e-11);
        assert!((gas.molar_mass / expected.molar_mass - 1.0).abs() < 1.0e-12);
        assert!((gas.specific_entropy / expected.specific_entropy - 1.0).abs()
          < 1.0e-12);
      }
    }
  }

  #[test]
  fn measured_methane_gas_lies_between_the_descriptions()
  {
    // Gas temperatures of oxygen/methane gas generators as (O/F, K, bar), read
    // by eye from Fig. 17 of Bossard, Burkhardt, Niiya and Braam, "Effect of
    // Propellant Flowrate and Purity on Carbon Deposition in LO2/Methane Gas
    // Generators" (NTRS 19900009152), good to 20 K. The first seven ran on
    // liquefied natural gas. One test at O/F 0.81 is left out: it lay beyond
    // the range of the thermocouples.
    let generator = [
      (0.245, 557.0, 69.0), (0.344, 790.0, 69.0), (0.379, 817.0, 69.0),
      (0.450, 949.0, 69.0), (0.583, 1114.0, 69.0), (0.360, 831.0, 103.0),
      (0.570, 1125.0, 103.0), (0.239, 685.0, 69.0), (0.265, 751.0, 69.0),
      (0.371, 889.0, 69.0), (0.395, 970.0, 69.0), (0.550, 1068.0, 69.0),
      (0.556, 1087.0, 69.0), (0.571, 1113.0, 103.0), (0.221, 570.0, 52.0),
      (0.331, 781.0, 52.0), (0.505, 994.0, 52.0), (0.242, 653.0, 103.0),
      (0.232, 612.0, 138.0), (0.443, 955.0, 69.0), (0.445, 988.0, 103.0)];
    // Staged combustion tests on natural gas at 111 to 214 bar, same figure.
    let staged = [
      (0.309, 1050.0, 160.0), (0.283, 830.0, 160.0), (0.372, 988.0, 160.0),
      (0.369, 954.0, 160.0), (0.391, 1018.0, 160.0), (0.414, 1043.0, 160.0),
      (0.432, 1012.0, 160.0), (0.448, 1104.0, 160.0)];
    let table = ThermodynamicTable::<f64>::new();
    let complete = |ratio, pressure| complete_combustion(&table,
      &mixture(Stream::liquid_methane(), ratio), Species::Methane, pressure);
    let whole = |ratio, pressure| at_equilibrium(
      &table, &mixture(Stream::liquid_methane(), ratio), pressure);
    let core = |ratio, pressure| methane_core(&table, ratio, pressure);
    // Mean of measured over calculated temperature, and scatter about one.
    let compare = |data: &[(f64, f64, f64)],
      model: &dyn Fn(f64, f64) -> GasState<f64>| {
      let count = data.len() as f64;
      let ratios = data.iter().map(|&(ratio, temperature, bar)|
        temperature / model(ratio, 1.0e5 * bar).temperature);
      let mean = ratios.clone().sum::<f64>() / count;
      let scatter = ratios.map(|r| (r - 1.0) * (r - 1.0)).sum::<f64>() / count;
      (mean, scatter.sqrt())
    };
    let near = |found: (f64, f64), mean: f64, scatter: f64| {
      assert!((found.0 - mean).abs() < 5.0e-3, "{found:?}");
      assert!((found.1 - scatter).abs() < 5.0e-3, "{found:?}");
    };
    near(compare(&generator, &complete), 0.723, 0.279);
    near(compare(&generator, &whole), 0.880, 0.152);
    near(compare(&generator, &core), 0.999, 0.055);
    near(compare(&staged, &complete), 0.848, 0.165);
    near(compare(&staged, &whole), 0.986, 0.058);
    near(compare(&staged, &core), 1.166, 0.190);
    for &(ratio, temperature, bar) in generator.iter().chain(&staged)
    {
      let p = 1.0e5 * bar;
      assert!(temperature > 0.88 * core(ratio, p).temperature);
      assert!(temperature < 1.12 * whole(ratio, p).temperature);
      assert!(temperature < 1.02 * complete(ratio, p).temperature);
    }
  }

  #[test]
  fn a_diluted_core_follows_finite_rate_chemistry()
  {
    // Cantera 3.2.0 with GRI-Mech 3.0: a core of O/F 3.9892 in equilibrium
    // takes up liquid methane at a constant rate for 1 ms and reacts for 9 ms
    // more, at constant pressure and without heat loss. Columns: bar, then
    // (T, 1000 M, cp) at O/F 0.2, 0.3, 0.4 and 0.5.
    let table = ThermodynamicTable::<f64>::new();
    for (bar, runs) in [
      (69.0, [(521.0, 15.873, 2747.0), (711.9, 15.764, 3149.0),
        (866.9, 15.663, 3328.0), (1001.8, 15.569, 3407.0)]),
      (300.0, [(530.8, 15.884, 2775.0), (724.9, 15.781, 3178.0),
        (882.2, 15.681, 3356.0), (1018.8, 15.585, 3432.0)]),
      (900.0, [(532.3, 15.865, 2779.0), (724.5, 15.748, 3178.0),
        (880.1, 15.636, 3353.0), (1015.1, 15.531, 3428.0)])]
    {
      for (ratio, (temperature, mass, heat_capacity)) in
        [0.2, 0.3, 0.4, 0.5].into_iter().zip(runs)
      {
        let gas = methane_core(&table, ratio, 1.0e5 * bar);
        assert!((gas.temperature / temperature - 1.0).abs() < 0.045);
        assert!((gas.molar_mass / (1.0e-3 * mass) - 1.0).abs() < 0.016);
        assert!((gas.heat_capacity / heat_capacity - 1.0).abs() < 0.02);
      }
    }
  }

  #[test]
  fn nitrogen_passes_through_as_molecules()
  {
    // Methane in air-like oxidizer, 0.233 oxygen by mass: x_N2 from the masses.
    let table = ThermodynamicTable::<f64>::new();
    let nitrogen =
      Stream::from_formula(&[0.0, 0.0, 0.0, 2.0], 0.0).unwrap();
    let air = Stream::mixed(
      &Stream::liquid_oxygen(), &nitrogen, 0.233 / 0.767).unwrap();
    let methane = Stream::liquid_methane();
    let mass = |species: Species| table.molar_mass(species.index());
    for ratio in [2.0, 40.0]
    {
      let whole = Stream::mixed(&air, &methane, ratio).unwrap();
      let expected = 0.767 * ratio / (1.0 + ratio) / mass(Species::Nitrogen);
      let burnt = complete_combustion(&table, &whole, Species::Methane, 1.0e7);
      let core = diluted_core(&table, &air, &methane, Species::Methane, ratio,
        8.0, 1.0e7);
      for state in [burnt, core]
      {
        assert!(state.is_converged());
        let found = state.composition.gas_amount
          * state.composition.mole_fractions[Species::Nitrogen.index()];
        // The core makes traces of NO and ammonia of it.
        assert!((found / expected - 1.0).abs() < 1.0e-3, "{found} {expected}");
        assert!((state.element_amounts[NITROGEN] / (2.0 * expected) - 1.0)
          .abs() < 1.0e-11);
      }
      let found = burnt.composition.gas_amount
        * burnt.composition.mole_fractions[Species::Nitrogen.index()];
      assert!((found / expected - 1.0).abs() < 1.0e-13);
    }
  }

  #[test]
  fn hydrogen_needs_no_special_treatment()
  {
    // Steam in excess hydrogen is the equilibrium up to 1200 K, so the models
    // agree, but for the few atoms of a core at 1700 K. Methane is the case
    // where they part: 100 K at O/F 0.3 between the first two.
    let table = ThermodynamicTable::<f64>::new();
    let oxygen = Stream::liquid_oxygen();
    for ratio in [0.7, 0.919, 1.2]
    {
      let propellants = mixture(Stream::liquid_hydrogen(), ratio);
      let expected = at_equilibrium(&table, &propellants, 1.0e7).temperature;
      let gas =
        complete_combustion(&table, &propellants, Species::Hydrogen, 1.0e7);
      assert!((gas.temperature / expected - 1.0).abs() < 1.0e-6);
      let gas = diluted_core(&table, &oxygen, &Stream::liquid_hydrogen(),
        Species::Hydrogen, ratio, 1.9, 1.0e7);
      assert!((gas.temperature / expected - 1.0).abs() < 1.0e-4);
    }
    let propellants = mixture(Stream::liquid_methane(), 0.3);
    let gas =
      complete_combustion(&table, &propellants, Species::Methane, 1.0e7);
    let difference = gas.temperature
      - at_equilibrium(&table, &propellants, 1.0e7).temperature;
    assert!((difference - 100.0).abs() < 1.0, "{difference}");
  }

  #[test]
  fn an_oxygen_rich_preburner_burns_its_methane()
  {
    // Lean of O/F 40 the equilibrium is carbon dioxide and steam in oxygen.
    let table = ThermodynamicTable::<f64>::new();
    for ratio in [40.0, 50.0, 60.0, 80.0]
    {
      let propellants = mixture(Stream::liquid_methane(), ratio);
      let gas =
        complete_combustion(&table, &propellants, Species::Methane, 5.0e7);
      let expected = at_equilibrium(&table, &propellants, 5.0e7);
      assert!((gas.temperature / expected.temperature - 1.0).abs() < 1.0e-6);
      assert!((gas.heat_capacity / expected.heat_capacity - 1.0).abs()
        < 2.0e-5);
    }
  }

  #[test]
  fn excess_changes_sides_at_the_stoichiometric_ratio()
  {
    // 4 oxygen atoms per methane: O/F = 63.9976/16.04246.
    let table = ThermodynamicTable::<f64>::new();
    let left_over = |ratio| {
      let gas = complete_combustion(&table,
        &mixture(Stream::liquid_methane(), ratio), Species::Methane, 1.0e7);
      assert!(gas.is_converged());
      let fractions = gas.composition.mole_fractions;
      (fractions[Species::Methane.index()], fractions[Species::Oxygen.index()])
    };
    let stoichiometric = 63.9976 / 16.04246;
    let (methane, oxygen) = left_over(0.999 * stoichiometric);
    assert!(methane > 0.0 && oxygen < 1.0e-15);
    let (methane, oxygen) = left_over(1.001 * stoichiometric);
    assert!(methane < 1.0e-15 && oxygen > 0.0);
  }

  #[test]
  fn fuels_without_a_formula_in_the_table_are_refused()
  {
    let table = ThermodynamicTable::<f64>::new();
    let refused = |propellants: &Stream, fuel| {
      let gas = complete_combustion(&table, propellants, fuel, 1.0e7);
      assert!(gas.temperature.is_nan());
      assert_eq!(gas.status, SolutionStatus::InvalidInput);
    };
    refused(&mixture(Stream::rp_1(), 0.3), Species::Methane);
    refused(&mixture(Stream::liquid_methane(), 0.3), Species::Hydrogen);
    refused(&mixture(Stream::liquid_methane(), 0.3), Species::Water);
    refused(&mixture(Stream::liquid_hydrogen(), 0.3), Species::Methane);
    refused(&Stream::liquid_oxygen(), Species::Methane);
    // The products must be in the table too.
    let small = ThermodynamicTable::<f64>::with_species(
      &[Species::Methane, Species::Water]).unwrap();
    assert_eq!(complete_combustion(&small,
      &mixture(Stream::liquid_methane(), 0.3), Species::Methane, 1.0e7).status,
      SolutionStatus::InvalidInput);
    // Colder than the data: too little oxygen to warm the methane to 300 K.
    assert_eq!(complete_combustion(&table,
      &mixture(Stream::liquid_methane(), 0.05), Species::Methane, 1.0e7).status,
      SolutionStatus::TemperatureBelowRange);
  }

  #[test]
  fn a_core_without_an_answer_says_why()
  {
    let table = ThermodynamicTable::<f64>::new();
    let status = |fuel: Stream, species, ratio, core, pressure| {
      let gas = diluted_core(&table, &Stream::liquid_oxygen(), &fuel, species,
        ratio, core, pressure);
      assert!(gas.temperature.is_nan());
      gas.status
    };
    let methane = Stream::liquid_methane();
    let invalid = SolutionStatus::InvalidInput;
    assert_eq!(status(Stream::rp_1(), Species::Methane, 0.3, 1.9, 1.0e7),
      invalid);
    assert_eq!(status(methane, Species::Hydrogen, 0.3, 1.9, 1.0e7), invalid);
    for bad in [0.0, -1.0, f64::NAN]
    {
      assert_eq!(status(methane, Species::Methane, bad, 1.9, 1.0e7), invalid);
      assert_eq!(status(methane, Species::Methane, 0.3, bad, 1.0e7), invalid);
      assert_eq!(status(methane, Species::Methane, 0.3, 1.9, bad), invalid);
    }
    assert_eq!(status(methane, Species::Methane, 0.05, 1.9, 1.0e7),
      SolutionStatus::TemperatureBelowRange);
    // The core of a species the table leaves out.
    let small = ThermodynamicTable::<f64>::with_species(
      &[Species::Water, Species::Oxygen]).unwrap();
    assert_eq!(diluted_core(&small, &Stream::liquid_oxygen(), &methane,
      Species::Methane, 0.3, 1.9, 1.0e7).status, invalid);
  }
}
