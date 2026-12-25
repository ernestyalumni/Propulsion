//! What flows into a chamber: atoms and enthalpy per kilogram.
//!
//! Equilibrium does not remember where the atoms came from, so a propellant is
//! no more than its element amounts and its enthalpy on the same scale as the
//! products: heat of formation at 298.15 K, minus everything taken out to cool
//! and condense it (McBride, Zehe and Gordon, NASA/TP-2002-211556, p. 3).
//!
//! The four liquids are saturated at one atmosphere. A pump and a cooling
//! jacket add enthalpy to them: [`PropellantStream::with_added_enthalpy`].
//! C++ twin: `Thermochemistry/Reactants.h`.

use cosmos_numerical::field::RealField;

use super::gas_state::{
  element_amounts_of, mixture_sums, Composition, GasState};
use super::species::{
  Species, ThermodynamicTable, ATOMIC_MASSES, ELEMENT_COUNT, SPECIES_COUNT,
  STANDARD_PRESSURE, UNIVERSAL_GAS_CONSTANT};
use super::ThermochemistryError;

/// A liquid as NASA assigns it: one state, one enthalpy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AssignedReactant
{
  /// Atoms of C, H, O, N in a formula unit.
  pub atoms: [f64; ELEMENT_COUNT],
  /// The temperature the enthalpy belongs to, K.
  pub temperature: f64,
  /// Enthalpy, J/mol of formula units.
  pub molar_enthalpy: f64,
}

/// O2(L) at its boiling point (CEA `thermo.inp`; TP-2002-211556 Table B3).
pub const LIQUID_OXYGEN: AssignedReactant = AssignedReactant
{
  atoms: [0.0, 0.0, 2.0, 0.0], temperature: 90.170, molar_enthalpy: -12979.0 };

/// CH4(L) at its boiling point (same sources).
pub const LIQUID_METHANE: AssignedReactant = AssignedReactant
{
  atoms: [1.0, 4.0, 0.0, 0.0], temperature: 111.643, molar_enthalpy: -89233.0 };

/// H2(L) at its boiling point (same sources). The number is that of
/// parahydrogen; normal hydrogen would lie 1.06 kJ/mol higher.
pub const LIQUID_HYDROGEN: AssignedReactant = AssignedReactant
{
  atoms: [0.0, 2.0, 0.0, 0.0], temperature: 20.270, molar_enthalpy: -9012.0 };

/// RP-1 as CH1.95 at 298.15 K (same sources). Kerosene is a blend: the ratio
/// and the enthalpy are NASA's choice of a typical one.
pub const RP_1: AssignedReactant = AssignedReactant
{
  atoms: [1.0, 1.95, 0.0, 0.0],
  temperature: 298.150,
  molar_enthalpy: -24717.7,
};

/// One kilogram of what flows in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PropellantStream<T: RealField>
{
  element_amounts: [T; ELEMENT_COUNT],
  specific_enthalpy: T,
}

impl<T: RealField> PropellantStream<T>
{
  /// From a formula and an enthalpy in J/mol of formula units, on the scale of
  /// heats of formation at 298.15 K.
  pub fn from_formula(
    atoms: &[T; ELEMENT_COUNT],
    molar_enthalpy: T) -> Result<Self, ThermochemistryError>
  {
    let mut molar_mass = T::zero();
    for i in 0..ELEMENT_COUNT
    {
      if !(atoms[i] >= T::zero()) || !atoms[i].is_finite()
      {
        return Err(ThermochemistryError::NegativeAtomCount);
      }
      molar_mass = molar_mass + atoms[i] * T::from_f64(ATOMIC_MASSES[i]);
    }
    if !(molar_mass > T::zero())
    {
      return Err(ThermochemistryError::NoAtoms);
    }
    if !molar_enthalpy.is_finite()
    {
      return Err(ThermochemistryError::NonFiniteEnthalpy);
    }
    Ok(Self
    {
      element_amounts: atoms.map(|count| count / molar_mass),
      specific_enthalpy: molar_enthalpy / molar_mass,
    })
  }

  fn from_assigned(reactant: &AssignedReactant) -> Self
  {
    let mut molar_mass = 0.0;
    for i in 0..ELEMENT_COUNT
    {
      molar_mass += reactant.atoms[i] * ATOMIC_MASSES[i];
    }
    Self
    {
      element_amounts: reactant.atoms.map(|n| T::from_f64(n / molar_mass)),
      specific_enthalpy: T::from_f64(reactant.molar_enthalpy / molar_mass),
    }
  }

  /// [`LIQUID_OXYGEN`].
  pub fn liquid_oxygen() -> Self { Self::from_assigned(&LIQUID_OXYGEN) }
  /// [`LIQUID_METHANE`].
  pub fn liquid_methane() -> Self { Self::from_assigned(&LIQUID_METHANE) }
  /// [`LIQUID_HYDROGEN`].
  pub fn liquid_hydrogen() -> Self { Self::from_assigned(&LIQUID_HYDROGEN) }
  /// [`RP_1`].
  pub fn rp_1() -> Self { Self::from_assigned(&RP_1) }

  /// A pure ideal gas at `temperature`, K. `None` outside the range of the
  /// table, or for a species the table leaves out.
  pub fn gas(
    table: &ThermodynamicTable<T>,
    species: Species,
    temperature: T) -> Option<Self>
  {
    let in_range = temperature >= table.minimum_temperature()
      && temperature <= table.maximum_temperature();
    if !in_range || !table.is_included(species.index())
    {
      return None;
    }
    let mut mole_fractions = [T::zero(); SPECIES_COUNT];
    mole_fractions[species.index()] = T::one();
    let composition = Composition
    {
      mole_fractions,
      gas_amount: T::one() / table.molar_mass(species.index()),
      graphite_amount: T::zero(),
    };
    let sums = mixture_sums(
      table, &composition, temperature, T::from_f64(STANDARD_PRESSURE));
    Some(Self
    {
      element_amounts: element_amounts_of(table, &composition),
      specific_enthalpy:
        T::from_f64(UNIVERSAL_GAS_CONSTANT) * temperature * sums.enthalpy,
    })
  }

  /// The gas another solve produced, for example a preburner's, on its way to
  /// the next chamber.
  pub fn from_state(state: &GasState<T>) -> Self
  {
    Self
    {
      element_amounts: state.element_amounts,
      specific_enthalpy: state.specific_enthalpy,
    }
  }

  /// The same matter with `added` J/kg more enthalpy: pump work, heat taken up
  /// in a cooling jacket, or a warmer tank; negative for a colder one.
  pub fn with_added_enthalpy(&self, added: T) -> Self
  {
    Self
    {
      element_amounts: self.element_amounts,
      specific_enthalpy: self.specific_enthalpy + added,
    }
  }

  /// One kilogram of `oxidizer` and `fuel` at `mixture_ratio` = oxidizer mass
  /// over fuel mass (RP-1311 Eqs. 9.1-9.7). The enthalpies add because no heat
  /// is lost and no work is done in mixing at constant pressure.
  pub fn mixed(
    oxidizer: &Self,
    fuel: &Self,
    mixture_ratio: T) -> Result<Self, ThermochemistryError>
  {
    if !(mixture_ratio > T::zero()) || !mixture_ratio.is_finite()
    {
      return Err(ThermochemistryError::NonPositiveMixtureRatio);
    }
    let total = T::one() + mixture_ratio;
    let mix = |a: T, b: T| (mixture_ratio * a + b) / total;
    Ok(Self
    {
      element_amounts: core::array::from_fn(
        |i| mix(oxidizer.element_amounts[i], fuel.element_amounts[i])),
      specific_enthalpy:
        mix(oxidizer.specific_enthalpy, fuel.specific_enthalpy),
    })
  }

  /// Atoms of C, H, O, N, mol/kg.
  pub fn element_amounts(&self) -> &[T; ELEMENT_COUNT]
  {
    &self.element_amounts
  }

  /// J/kg, on the scale of heats of formation at 298.15 K.
  pub fn specific_enthalpy(&self) -> T { self.specific_enthalpy }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use super::super::species::{CARBON, HYDROGEN, OXYGEN};

  type Stream = PropellantStream<f64>;

  #[test]
  fn liquids_carry_their_assigned_enthalpies()
  {
    // J/mol over kg/mol, by hand.
    let close = |a: f64, b: f64| assert!((a / b - 1.0).abs() < 1.0e-12);
    close(Stream::liquid_oxygen().specific_enthalpy(), -12979.0 / 31.9988e-3);
    close(Stream::liquid_methane().specific_enthalpy(), -89233.0 / 16.04246e-3);
    close(Stream::liquid_hydrogen().specific_enthalpy(), -9012.0 / 2.01588e-3);
    close(Stream::rp_1().specific_enthalpy(), -24717.7 / 13.976183e-3);
    let methane = Stream::liquid_methane();
    close(methane.element_amounts()[HYDROGEN], 4.0 / 16.04246e-3);
    close(methane.element_amounts()[CARBON], 1.0 / 16.04246e-3);
  }

  #[test]
  fn mixing_conserves_mass_atoms_and_enthalpy()
  {
    let (oxygen, fuel) = (Stream::liquid_oxygen(), Stream::rp_1());
    let mixture = Stream::mixed(&oxygen, &fuel, 2.5).unwrap();
    let mass: f64 = (0..ELEMENT_COUNT)
      .map(|i| mixture.element_amounts()[i] * ATOMIC_MASSES[i]).sum();
    assert!((mass - 1.0).abs() < 1.0e-15);
    let expected = 2.5 / 3.5 * oxygen.element_amounts()[OXYGEN];
    assert!((mixture.element_amounts()[OXYGEN] - expected).abs() < 1.0e-13);
    let expected =
      (2.5 * oxygen.specific_enthalpy() + fuel.specific_enthalpy()) / 3.5;
    assert!((mixture.specific_enthalpy() / expected - 1.0).abs() < 1.0e-15);
  }

  #[test]
  fn a_gas_stream_at_298_kelvin_has_its_heat_of_formation()
  {
    let table =
      ThermodynamicTable::<f64>::with_species(&[Species::Methane]).unwrap();
    let methane = Stream::gas(&table, Species::Methane, 298.15).unwrap();
    // -74600 J/mol from the record; 5.7e-6 is the change of gas constant.
    let expected = -74600.0 / 16.04246e-3;
    assert!((methane.specific_enthalpy() / expected - 1.0).abs() < 6.0e-6);
    assert!(Stream::gas(&table, Species::Methane, 150.0).is_none());
    assert!(Stream::gas(&table, Species::Water, 400.0).is_none());
  }

  #[test]
  fn streams_reject_what_is_not_a_kilogram_of_something()
  {
    assert_eq!(Stream::from_formula(&[0.0; 4], 0.0),
      Err(ThermochemistryError::NoAtoms));
    assert_eq!(Stream::from_formula(&[1.0, -4.0, 0.0, 0.0], 0.0),
      Err(ThermochemistryError::NegativeAtomCount));
    assert_eq!(Stream::from_formula(&[f64::NAN, 1.0, 0.0, 0.0], 0.0),
      Err(ThermochemistryError::NegativeAtomCount));
    assert_eq!(Stream::from_formula(&[1.0, 4.0, 0.0, 0.0], f64::NAN),
      Err(ThermochemistryError::NonFiniteEnthalpy));
    let (oxygen, fuel) = (Stream::liquid_oxygen(), Stream::liquid_methane());
    for ratio in [0.0, -1.0, f64::NAN, f64::INFINITY]
    {
      assert_eq!(Stream::mixed(&oxygen, &fuel, ratio),
        Err(ThermochemistryError::NonPositiveMixtureRatio));
    }
  }
}
