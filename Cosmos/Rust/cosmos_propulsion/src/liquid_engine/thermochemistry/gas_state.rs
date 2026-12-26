//! A gas mixture with its composition and thermodynamic properties, and the
//! gas whose composition is frozen.
//!
//! All specific quantities are per kilogram of mixture, solid carbon included.
//! The gas is ideal, `p v = n R T` with `n` moles of gas per kilogram, and the
//! volume of solid carbon is neglected. The derivatives are those of the
//! assumed chemistry: composition following equilibrium, or fixed
//! (derivation note, section 5). C++ twin: `Thermochemistry/GasState.h`.

use cosmos_numerical::field::RealField;

use super::nasa_polynomial::TemperatureBasis;
use super::species::{
  ThermodynamicTable, CARBON, ELEMENT_COUNT, SPECIES_COUNT, STANDARD_PRESSURE,
  UNIVERSAL_GAS_CONSTANT};
use super::SolutionStatus;

/// The variable that is known beside the pressure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AssignedState<T: RealField>
{
  /// K.
  Temperature(T),
  /// J/kg on NASA's scale, heats of formation included.
  SpecificEnthalpy(T),
  /// J/(kg K).
  SpecificEntropy(T),
}

/// Moles of everything in a kilogram of mixture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Composition<T: RealField>
{
  /// Mole fractions of the gas phase, in the order of `Species`.
  pub mole_fractions: [T; SPECIES_COUNT],
  /// Gas, mol/kg.
  pub gas_amount: T,
  /// Graphite, mol/kg.
  pub graphite_amount: T,
}

/// A mixture at one temperature and pressure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasState<T: RealField>
{
  /// `Converged`, or why every number below is NaN.
  pub status: SolutionStatus,
  /// Newton iterations spent, for diagnosis.
  pub iteration_count: usize,
  /// K.
  pub temperature: T,
  /// Pa.
  pub pressure: T,
  /// What a kilogram is made of.
  pub composition: Composition<T>,
  /// Atoms of C, H, O, N, mol/kg.
  pub element_amounts: [T; ELEMENT_COUNT],
  /// Element potentials `pi_i = lambda_i / (R T)`, zero for an absent element
  /// and for a frozen gas.
  pub element_potentials: [T; ELEMENT_COUNT],
  /// Mean molar mass of the gas phase, kg/mol.
  pub molar_mass: T,
  /// Mixture mass over gas volume, kg/m^3.
  pub density: T,
  /// J/kg, heats of formation included.
  pub specific_enthalpy: T,
  /// J/(kg K).
  pub specific_entropy: T,
  /// Heat capacity at constant pressure and composition, J/(kg K).
  pub frozen_heat_capacity: T,
  /// Heat capacity at constant pressure of the assumed chemistry, J/(kg K).
  pub heat_capacity: T,
  /// `(d ln v / d ln T)_p`, 1 for a frozen gas.
  pub thermal_expansion: T,
  /// `-(d ln v / d ln p)_T`, 1 for a frozen gas.
  pub compressibility: T,
  /// `gamma_s = (d ln p / d ln rho)_s`.
  pub isentropic_exponent: T,
  /// `(gamma_s p / rho)^(1/2)`, m/s.
  pub speed_of_sound: T,
  /// Activity of carbon against graphite. Above 1 the gas is supersaturated
  /// and soot would lower the Gibbs energy; 1 where graphite is present. Zero
  /// for a mixture without carbon and for a frozen gas.
  pub graphite_activity: T,
  /// Activity of water against its liquid. Above 1 water would condense. Zero
  /// above 600 K, where NASA's fit of the liquid ends, for a mixture without
  /// hydrogen or oxygen, and for a frozen gas.
  pub liquid_water_activity: T,
}

fn not_a_number<T: RealField>() -> T
{
  T::zero() / T::zero()
}

impl<T: RealField> GasState<T>
{
  /// A state that reports `status` and holds NaN everywhere else.
  pub fn failed(status: SolutionStatus, iteration_count: usize) -> Self
  {
    let none = not_a_number();
    Self
    {
      status,
      iteration_count,
      temperature: none,
      pressure: none,
      composition: Composition
      {
        mole_fractions: [none; SPECIES_COUNT],
        gas_amount: none,
        graphite_amount: none,
      },
      element_amounts: [none; ELEMENT_COUNT],
      element_potentials: [none; ELEMENT_COUNT],
      molar_mass: none,
      density: none,
      specific_enthalpy: none,
      specific_entropy: none,
      frozen_heat_capacity: none,
      heat_capacity: none,
      thermal_expansion: none,
      compressibility: none,
      isentropic_exponent: none,
      speed_of_sound: none,
      graphite_activity: none,
      liquid_water_activity: none,
    }
  }

  /// Whether the numbers are an answer.
  pub fn is_converged(&self) -> bool
  {
    self.status == SolutionStatus::Converged
  }

  /// Heat capacity ratio `cp / cv` at fixed composition.
  pub fn frozen_heat_capacity_ratio(&self) -> T
  {
    let gas_constant = self.composition.gas_amount
      * T::from_f64(UNIVERSAL_GAS_CONSTANT);
    self.frozen_heat_capacity / (self.frozen_heat_capacity - gas_constant)
  }

  /// `(d ln T / d ln p)_s`, the exponent of an isentrope through this state.
  pub fn isentropic_temperature_exponent(&self) -> T
  {
    self.composition.gas_amount * T::from_f64(UNIVERSAL_GAS_CONSTANT)
      * self.thermal_expansion / self.heat_capacity
  }
}

/// Enthalpy over `R T`, entropy over `R` and frozen heat capacity over `R` of a
/// kilogram, in mol/kg.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct MixtureSums<T: RealField>
{
  pub enthalpy: T,
  pub entropy: T,
  pub heat_capacity: T,
}

pub(super) fn mixture_sums<T: RealField>(
  table: &ThermodynamicTable<T>,
  composition: &Composition<T>,
  temperature: T,
  pressure: T) -> MixtureSums<T>
{
  let basis = TemperatureBasis::new(temperature);
  let logarithm_of_pressure =
    (pressure / T::from_f64(STANDARD_PRESSURE)).natural_logarithm();
  let mut enthalpy = T::zero();
  let mut entropy = T::zero();
  let mut heat_capacity = T::zero();
  for j in 0..SPECIES_COUNT
  {
    let fraction = composition.mole_fractions[j];
    if fraction > T::zero()
    {
      let state = table.standard_state(j, &basis);
      enthalpy = enthalpy + fraction * state.enthalpy;
      heat_capacity = heat_capacity + fraction * state.heat_capacity;
      entropy = entropy + fraction
        * (state.entropy - fraction.natural_logarithm()
          - logarithm_of_pressure);
    }
  }
  let solid = table.graphite(&basis);
  let (gas, graphite) = (composition.gas_amount, composition.graphite_amount);
  MixtureSums
  {
    enthalpy: gas * enthalpy + graphite * solid.enthalpy,
    entropy: gas * entropy + graphite * solid.entropy,
    heat_capacity: gas * heat_capacity + graphite * solid.heat_capacity,
  }
}

/// Atoms of each element in a kilogram of `composition`, mol/kg.
pub fn element_amounts_of<T: RealField>(
  table: &ThermodynamicTable<T>,
  composition: &Composition<T>) -> [T; ELEMENT_COUNT]
{
  let mut amounts = [T::zero(); ELEMENT_COUNT];
  for j in 0..SPECIES_COUNT
  {
    let atoms = table.atoms(j);
    for i in 0..ELEMENT_COUNT
    {
      amounts[i] = amounts[i]
        + composition.gas_amount * composition.mole_fractions[j] * atoms[i];
    }
  }
  amounts[CARBON] = amounts[CARBON] + composition.graphite_amount;
  amounts
}

const MAXIMUM_TEMPERATURE_ITERATIONS: usize = 100;
/// Relative Newton step that ends the frozen iteration, in machine epsilons.
/// The error left is of the order of its square, so this gives all digits there
/// are. Round-off alone moves the temperature by up to some 200 epsilons,
/// because heats of formation cancel in the enthalpy.
const TEMPERATURE_TOLERANCE_IN_EPSILONS: f64 = 4096.0;

/// The state of a gas whose composition does not change.
///
/// Enthalpy and entropy rise with temperature at fixed composition and
/// pressure, because the frozen heat capacity is positive. So the temperature
/// is a single root, found by Newton's method inside a bracket.
pub fn frozen_state<T: RealField>(
  table: &ThermodynamicTable<T>,
  composition: &Composition<T>,
  assigned: AssignedState<T>,
  pressure: T,
  first_temperature: T) -> GasState<T>
{
  if !(pressure > T::zero()) || !pressure.is_finite()
  {
    return GasState::failed(SolutionStatus::InvalidInput, 0);
  }
  let gas_constant = T::from_f64(UNIVERSAL_GAS_CONSTANT);
  let (minimum, maximum) =
    (table.minimum_temperature(), table.maximum_temperature());
  // Excess over the assigned value, and its derivative in temperature.
  let excess = |temperature: T| {
    let sums = mixture_sums(table, composition, temperature, pressure);
    match assigned
    {
      AssignedState::Temperature(value) => (temperature - value, T::one()),
      AssignedState::SpecificEnthalpy(value) => (
        gas_constant * temperature * sums.enthalpy - value,
        gas_constant * sums.heat_capacity),
      AssignedState::SpecificEntropy(value) => (
        gas_constant * sums.entropy - value,
        gas_constant * sums.heat_capacity / temperature),
    }
  };
  let (at_minimum, at_maximum) = (excess(minimum).0, excess(maximum).0);
  if !at_minimum.is_finite() || !at_maximum.is_finite()
  {
    return GasState::failed(SolutionStatus::InvalidInput, 0);
  }
  if at_minimum > T::zero()
  {
    return GasState::failed(SolutionStatus::TemperatureBelowRange, 0);
  }
  if at_maximum < T::zero()
  {
    return GasState::failed(SolutionStatus::TemperatureAboveRange, 0);
  }
  let tolerance = T::from_f64(TEMPERATURE_TOLERANCE_IN_EPSILONS)
    * T::machine_epsilon();
  let (mut lower, mut upper) = (minimum, maximum);
  let mut temperature = first_temperature.maximum(minimum).minimum(maximum);
  for iteration_count in 1..=MAXIMUM_TEMPERATURE_ITERATIONS
  {
    let (value, slope) = excess(temperature);
    if value > T::zero() { upper = temperature; } else { lower = temperature; }
    let step = value / slope;
    let next = temperature - step;
    if step.absolute_value() <= tolerance * temperature
    {
      let solution = next.maximum(minimum).minimum(maximum);
      return frozen_state_at(
        table, composition, solution, pressure, iteration_count);
    }
    temperature = if next > lower && next < upper
    {
      next
    }
    else
    {
      (lower + upper) / T::from_f64(2.0)
    };
  }
  GasState::failed(
    SolutionStatus::NotConverged, MAXIMUM_TEMPERATURE_ITERATIONS)
}

fn frozen_state_at<T: RealField>(
  table: &ThermodynamicTable<T>,
  composition: &Composition<T>,
  temperature: T,
  pressure: T,
  iteration_count: usize) -> GasState<T>
{
  let gas_constant = T::from_f64(UNIVERSAL_GAS_CONSTANT);
  let one = T::one();
  let sums = mixture_sums(table, composition, temperature, pressure);
  let moles = composition.gas_amount;
  let mut molar_mass = T::zero();
  for j in 0..SPECIES_COUNT
  {
    molar_mass =
      molar_mass + composition.mole_fractions[j] * table.molar_mass(j);
  }
  let exponent = sums.heat_capacity / (sums.heat_capacity - moles);
  let pressure_over_density = moles * gas_constant * temperature;
  let heat_capacity = gas_constant * sums.heat_capacity;
  GasState
  {
    status: SolutionStatus::Converged,
    iteration_count,
    temperature,
    pressure,
    composition: *composition,
    element_amounts: element_amounts_of(table, composition),
    element_potentials: [T::zero(); ELEMENT_COUNT],
    molar_mass,
    density: pressure / pressure_over_density,
    specific_enthalpy: gas_constant * temperature * sums.enthalpy,
    specific_entropy: gas_constant * sums.entropy,
    frozen_heat_capacity: heat_capacity,
    heat_capacity,
    thermal_expansion: one,
    compressibility: one,
    isentropic_exponent: exponent,
    speed_of_sound: (exponent * pressure_over_density).square_root(),
    graphite_activity: T::zero(),
    liquid_water_activity: T::zero(),
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use super::super::species::{Species, OXYGEN};

  /// Roughly the gas of a LOX/methane chamber; it need not be in equilibrium.
  fn combustion_gas(table: &ThermodynamicTable<f64>) -> Composition<f64>
  {
    let mut mole_fractions = [0.0; SPECIES_COUNT];
    for (species, fraction) in [(Species::Water, 0.52),
      (Species::CarbonMonoxide, 0.16), (Species::CarbonDioxide, 0.15),
      (Species::Hydrogen, 0.07), (Species::Hydroxyl, 0.07),
      (Species::Oxygen, 0.03)]
    {
      mole_fractions[species.index()] = fraction;
    }
    let mass: f64 = (0..SPECIES_COUNT)
      .map(|j| mole_fractions[j] * table.molar_mass(j)).sum();
    Composition { mole_fractions, gas_amount: 1.0 / mass, graphite_amount: 0.0 }
  }

  #[test]
  fn a_frozen_state_is_found_from_each_of_its_variables()
  {
    let table = ThermodynamicTable::<f64>::new();
    let gas = combustion_gas(&table);
    for temperature in [300.0, 777.0, 1000.0, 2500.0, 6000.0]
    {
      let solve =
        |assigned| frozen_state(&table, &gas, assigned, 2.0e6, 1500.0);
      let state = solve(AssignedState::Temperature(temperature));
      assert!(state.is_converged());
      assert!((state.temperature / temperature - 1.0).abs() < 1.0e-14);
      if temperature > 300.0 && temperature < 6000.0
      {
        for assigned in [
          AssignedState::SpecificEnthalpy(state.specific_enthalpy),
          AssignedState::SpecificEntropy(state.specific_entropy)]
        {
          let again = solve(assigned);
          assert!((again.temperature / temperature - 1.0).abs() < 1.0e-13);
        }
      }
      let gas_constant = UNIVERSAL_GAS_CONSTANT / state.molar_mass;
      let expected = state.heat_capacity / (state.heat_capacity - gas_constant);
      assert!((state.isentropic_exponent - expected).abs() < 1.0e-14);
      assert!((state.density * gas_constant * temperature / 2.0e6 - 1.0).abs()
        < 1.0e-14);
    }
  }

  #[test]
  fn a_frozen_search_ends_where_round_off_begins()
  {
    // Atoms with heats of formation of 140 R T and more leave the enthalpy
    // uncertain by some hundred epsilons of T cp. A search that waits for a
    // smaller step than that never ends.
    let table = ThermodynamicTable::<f64>::new();
    let atom = Species::NitrogenAtom.index();
    for (other, fraction, temperature) in
      [(Species::Methane, 0.9, 401.0), (Species::HydrogenAtom, 0.8, 351.0)]
    {
      let mut mole_fractions = [0.0; SPECIES_COUNT];
      mole_fractions[atom] = fraction;
      mole_fractions[other.index()] = 1.0 - fraction;
      let mass: f64 = (0..SPECIES_COUNT)
        .map(|j| mole_fractions[j] * table.molar_mass(j)).sum();
      let gas = Composition {
        mole_fractions, gas_amount: 1.0 / mass, graphite_amount: 0.0 };
      let solve =
        |assigned| frozen_state(&table, &gas, assigned, 1.0e6, 1500.0);
      let state = solve(AssignedState::Temperature(temperature));
      let again =
        solve(AssignedState::SpecificEnthalpy(state.specific_enthalpy));
      assert!((again.temperature / temperature - 1.0).abs() < 1.0e-13);
      assert!(again.iteration_count < 10, "{}", again.iteration_count);
    }
  }

  #[test]
  fn a_frozen_isentrope_is_the_integral_of_its_slope()
  {
    // d ln T / d ln p = n R / cp(T), by the classical Runge-Kutta method over
    // a pressure ratio of 1000, against the state solved from the entropy.
    let table = ThermodynamicTable::<f64>::new();
    let gas = combustion_gas(&table);
    let start = frozen_state(
      &table, &gas, AssignedState::Temperature(3500.0), 1.0e7, 3500.0);
    let slope = |logarithm: f64| frozen_state(&table, &gas,
      AssignedState::Temperature(logarithm.exp()), 1.0e7, 3500.0)
      .isentropic_temperature_exponent();
    let steps = 200;
    let step = -(1000.0_f64).ln() / steps as f64;
    let mut logarithm = 3500.0_f64.ln();
    for _ in 0..steps
    {
      let k1 = slope(logarithm);
      let k2 = slope(logarithm + step / 2.0 * k1);
      let k3 = slope(logarithm + step / 2.0 * k2);
      let k4 = slope(logarithm + step * k3);
      logarithm += step / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    let end = frozen_state(&table, &gas,
      AssignedState::SpecificEntropy(start.specific_entropy), 1.0e4, 1000.0);
    assert!((end.temperature / logarithm.exp() - 1.0).abs() < 1.0e-9);
  }

  #[test]
  fn elements_are_counted_from_the_composition()
  {
    let table = ThermodynamicTable::<f64>::new();
    let mut gas = combustion_gas(&table);
    let amounts = element_amounts_of(&table, &gas);
    // Carbon 0.16 + 0.15, oxygen 0.52 + 0.16 + 0.30 + 0.07 + 0.06.
    assert!((amounts[CARBON] / gas.gas_amount - 0.31).abs() < 1.0e-14);
    assert!((amounts[OXYGEN] / gas.gas_amount - 1.11).abs() < 1.0e-14);
    gas.graphite_amount = 2.0;
    let with_soot = element_amounts_of(&table, &gas);
    assert!((with_soot[CARBON] - amounts[CARBON] - 2.0).abs() < 1.0e-13);
  }

  #[test]
  fn a_frozen_gas_out_of_range_says_so()
  {
    let table = ThermodynamicTable::<f64>::new();
    let gas = combustion_gas(&table);
    let status = |assigned, pressure| {
      let state = frozen_state(&table, &gas, assigned, pressure, 1500.0);
      assert!(state.temperature.is_nan());
      state.status
    };
    let below = SolutionStatus::TemperatureBelowRange;
    let above = SolutionStatus::TemperatureAboveRange;
    assert_eq!(status(AssignedState::Temperature(299.9), 1.0e6), below);
    assert_eq!(status(AssignedState::SpecificEnthalpy(-1.0e9), 1.0e6), below);
    assert_eq!(status(AssignedState::SpecificEntropy(0.0), 1.0e6), below);
    assert_eq!(status(AssignedState::SpecificEnthalpy(1.0e9), 1.0e6), above);
    let invalid = SolutionStatus::InvalidInput;
    assert_eq!(status(AssignedState::Temperature(1000.0), 0.0), invalid);
    assert_eq!(status(AssignedState::Temperature(f64::NAN), 1.0e6), invalid);
    // Nothing at all has no enthalpy at any temperature.
    let nothing = Composition {
      mole_fractions: [0.0; SPECIES_COUNT], gas_amount: 0.0,
      graphite_amount: 0.0 };
    let state = frozen_state(&table, &nothing,
      AssignedState::SpecificEnthalpy(0.0), 1.0e6, 1500.0);
    assert_eq!(state.status, SolutionStatus::NotConverged);
  }
}
