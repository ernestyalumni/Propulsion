//! The gas that drives a turbine: preburner gas of fixed composition, dense
//! enough that it is not ideal.
//!
//! Composition and heats of formation come from the chemistry. The departure
//! from the ideal gas is that of one real fluid, the main component, taken for
//! every molecule. Enthalpy, entropy and density of the mixture then still
//! belong to one Gibbs energy, so an expansion conserves energy and entropy
//! exactly. Derivation: `documents/derivations/EngineCycles.md` section 4. C++
//! twin: `Cycle/TurbineGas.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::root_finding::bracketed::brent_root;

use super::super::propellants::residual_helmholtz::{
  ResidualHelmholtz, ResidualProducts};
use super::super::propellants::FluidState;
use super::super::thermochemistry::equilibrium::{
  equilibrium, CarbonPhase, StartingPoint};
use super::super::thermochemistry::gas_state::{
  frozen_state, AssignedState, Composition};
use super::super::thermochemistry::preburner::diluted_core;
use super::super::thermochemistry::reactants::PropellantStream;
use super::super::thermochemistry::species::{
  ThermodynamicTable, UNIVERSAL_GAS_CONSTANT};
use super::propellant_feed::PropellantFeed;
use super::{positive, CycleError};

/// Lowest temperature of a real gas over the critical temperature of its main
/// component. Above it no isotherm bends, so the density is a single root.
/// Chosen: Boyle's and the critical temperature leave a wide margin.
pub const LOWEST_REDUCED_TEMPERATURE: f64 = 1.5;

/// Highest temperature a turbine gas is calculated at, K. Turbines end at some
/// 1400 K with cooled blades (Sutton section 10.6). The equations of the main
/// components are published to 625 K (methane) and 1000 K (oxygen, hydrogen);
/// above that only their small departure from the ideal gas is extrapolated.
pub const HIGHEST_TEMPERATURE: f64 = 1600.0;

/// Factor by which the density moves away from the ideal one until it encloses
/// the pressure, and how often it may. Chosen: 1.2^12 = 8.9, beyond every
/// compressibility factor of these gases, in steps so short that the equation
/// is not asked for densities far above that of the liquid.
const DENSITY_STEP: f64 = 1.2;
const MAXIMUM_DENSITY_STEPS: usize = 12;

const MAXIMUM_ROOT_ITERATIONS: usize = 200;

/// Tolerances of the density relative to the ideal one, and of temperatures in
/// units of `HIGHEST_TEMPERATURE`, in machine epsilons.
const ROOT_TOLERANCE_IN_EPSILONS: f64 = 4.0;

/// How the burner gas is described.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BurnerChemistry<T>
{
  /// Equilibrium without soot.
  Equilibrium,
  /// A core of this mixture ratio at equilibrium, diluted by inert fuel. For
  /// fuel-rich methane; `METHANE_CORE_MIXTURE_RATIO` is 1.9.
  DilutedCore { mixture_ratio: T },
}

/// The main component of a gas, and how far its equation of state is used.
#[derive(Clone, Copy)]
pub struct MainComponent<'a, T: RealField>
{
  equation: &'a dyn ResidualHelmholtz<T>,
  highest_pressure: T,
}

impl<'a, T: RealField> MainComponent<'a, T>
{
  /// `highest_pressure` in Pa. The published range of oxygen ends at 80 MPa;
  /// a larger value is a declared extrapolation.
  pub fn new(equation: &'a dyn ResidualHelmholtz<T>, highest_pressure: T)
    -> Result<Self, CycleError<T>>
  {
    positive("highest gas pressure", highest_pressure)?;
    Ok(Self { equation, highest_pressure })
  }

  fn lowest_temperature(&self) -> T
  {
    T::from_f64(LOWEST_REDUCED_TEMPERATURE)
      * self.equation.critical_temperature()
  }

  /// The six numbers of the equation at a temperature and a pressure.
  fn products(&self, temperature: T, pressure: T)
    -> Result<ResidualProducts<T>, CycleError<T>>
  {
    if !(pressure <= self.highest_pressure)
    {
      return Err(CycleError::TurbineGasPressure {
        pressure, highest: self.highest_pressure });
    }
    let one = T::one();
    let step = T::from_f64(DENSITY_STEP);
    let ideal = pressure / (self.equation.gas_constant() * temperature);
    let excess = |ratio: T|
      self.equation.pressure(temperature, ratio * ideal) / pressure - one;
    let is_thin = excess(one) < T::zero();
    let (mut near, mut far) = (one, one);
    for _ in 0..MAXIMUM_DENSITY_STEPS
    {
      far = if is_thin { near * step } else { near / step };
      if (excess(far) < T::zero()) != is_thin
      {
        break;
      }
      near = far;
    }
    let density = brent_root(
      excess, near.minimum(far), near.maximum(far),
      T::from_f64(ROOT_TOLERANCE_IN_EPSILONS) * T::machine_epsilon(),
      MAXIMUM_ROOT_ITERATIONS)
      .map_err(|_| CycleError::TurbineGasPressure {
        pressure, highest: self.highest_pressure })?;
    Ok(self.equation.products(temperature, density * ideal))
  }
}

/// How the gas of one burner is calculated.
#[derive(Clone, Copy)]
pub struct GasModel<'a, T: RealField>
{
  pub chemistry: BurnerChemistry<T>,
  /// `None`: the gas is ideal. That underestimates the turbine work by 3 % at
  /// 150 bar and 12 % at 550 bar (note, section 4).
  pub main_component: Option<MainComponent<'a, T>>,
}

/// One state of a turbine gas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasPoint<T>
{
  /// K
  pub temperature: T,
  /// Pa
  pub pressure: T,
  /// kg/m^3
  pub density: T,
  /// J/kg, heats of formation included.
  pub specific_enthalpy: T,
  /// J/(kg K)
  pub specific_entropy: T,
  /// `(d ln p / d ln rho)_s = rho c^2 / p`.
  pub isentropic_exponent: T,
}

impl<T: RealField> GasPoint<T>
{
  /// m/s
  pub fn speed_of_sound(&self) -> T
  {
    (self.isentropic_exponent * self.pressure / self.density).square_root()
  }

  /// From a state of a pure fluid and its heat of formation, J/kg.
  pub fn of_fluid(state: &FluidState<T>, formation_enthalpy: T) -> Self
  {
    Self {
      temperature: state.temperature,
      pressure: state.pressure,
      density: state.density,
      specific_enthalpy: state.specific_enthalpy + formation_enthalpy,
      specific_entropy: state.specific_entropy,
      isentropic_exponent: state.density * state.speed_of_sound
        * state.speed_of_sound / state.pressure,
    }
  }
}

/// A gas whose composition no longer changes.
#[derive(Clone, Copy)]
pub struct TurbineGas<'a, T: RealField>
{
  table: &'a ThermodynamicTable<T>,
  composition: Composition<T>,
  main_component: Option<MainComponent<'a, T>>,
}

/// The gas of a burner and its state there.
#[derive(Clone, Copy)]
pub struct BurnerGas<'a, T: RealField>
{
  pub gas: TurbineGas<'a, T>,
  pub state: GasPoint<T>,
}

/// Burns `oxidizer` and `fuel`, each one kilogram as it enters, at
/// `mixture_ratio` and `pressure`, Pa.
pub fn burn<'a, T: RealField>(
  table: &'a ThermodynamicTable<T>,
  model: &GasModel<'a, T>,
  oxidizer: &PropellantStream<T>,
  fuel: &PropellantStream<T>,
  fuel_feed: &PropellantFeed<'a, T>,
  mixture_ratio: T,
  pressure: T,
  place: &'static str) -> Result<BurnerGas<'a, T>, CycleError<T>>
{
  let mixture = PropellantStream::mixed(oxidizer, fuel, mixture_ratio)
    .map_err(|_| CycleError::InvalidInput {
      name: "burner mixture ratio", value: mixture_ratio })?;
  let burnt = match model.chemistry
  {
    BurnerChemistry::Equilibrium => equilibrium(
      table,
      mixture.element_amounts(),
      AssignedState::SpecificEnthalpy(mixture.specific_enthalpy()),
      pressure,
      CarbonPhase::GasOnly,
      &StartingPoint::cold()),
    BurnerChemistry::DilutedCore { mixture_ratio: core } =>
    {
      let species = fuel_feed.species().ok_or(CycleError::InvalidInput {
        name: "diluted core of a fuel that is not in the table", value: core
      })?;
      diluted_core(
        table, oxidizer, fuel, species, mixture_ratio, core, pressure)
    }
  };
  if !burnt.is_converged()
  {
    return Err(CycleError::Thermochemistry { place, status: burnt.status });
  }
  let gas = TurbineGas {
    table,
    composition: burnt.composition,
    main_component: model.main_component,
  };
  let state = gas.at_enthalpy(mixture.specific_enthalpy(), pressure)?;
  Ok(BurnerGas { gas, state })
}

impl<'a, T: RealField> TurbineGas<'a, T>
{
  pub fn new(
    table: &'a ThermodynamicTable<T>,
    composition: Composition<T>,
    main_component: Option<MainComponent<'a, T>>) -> Self
  {
    Self { table, composition, main_component }
  }

  pub fn composition(&self) -> &Composition<T> { &self.composition }

  /// The state at a temperature, K, and a pressure, Pa (note, section 4).
  pub fn at(&self, temperature: T, pressure: T)
    -> Result<GasPoint<T>, CycleError<T>>
  {
    let one = T::one();
    let ideal = frozen_state(
      self.table, &self.composition, AssignedState::Temperature(temperature),
      pressure, temperature);
    if !ideal.is_converged()
    {
      return Err(CycleError::Thermochemistry {
        place: "turbine gas", status: ideal.status });
    }
    let residual = match &self.main_component
    {
      Some(component) => component.products(temperature, pressure)?,
      None => ResidualProducts::zero(),
    };
    // the gas constant of the mixture, J/(kg K)
    let constant =
      self.composition.gas_amount * T::from_f64(UNIVERSAL_GAS_CONSTANT);
    let compressibility = residual.compressibility_factor();
    let density_slope = residual.pressure_density_slope();
    let temperature_slope = residual.pressure_temperature_slope();
    let heat_capacity = ideal.frozen_heat_capacity
      + constant * residual.isobaric_heat_capacity_departure();
    let adiabatic_share = constant * temperature_slope * temperature_slope
      / (density_slope * heat_capacity);
    Ok(GasPoint {
      temperature,
      pressure,
      density: pressure / (constant * temperature * compressibility),
      specific_enthalpy: ideal.specific_enthalpy
        + constant * temperature * residual.enthalpy_departure(),
      specific_entropy: ideal.specific_entropy
        + constant * residual.entropy_departure(),
      isentropic_exponent:
        density_slope / (compressibility * (one - adiabatic_share)),
    })
  }

  /// The state at an enthalpy, J/kg, and a pressure, Pa.
  pub fn at_enthalpy(&self, specific_enthalpy: T, pressure: T)
    -> Result<GasPoint<T>, CycleError<T>>
  {
    self.at_property(
      specific_enthalpy, pressure, |state| state.specific_enthalpy)
  }

  /// The state at an entropy, J/(kg K), and a pressure, Pa.
  pub fn at_entropy(&self, specific_entropy: T, pressure: T)
    -> Result<GasPoint<T>, CycleError<T>>
  {
    self.at_property(
      specific_entropy, pressure, |state| state.specific_entropy)
  }

  /// Enthalpy and entropy rise with temperature at constant pressure in every
  /// stable state, so the temperature is a single root.
  fn at_property(
    &self, target: T, pressure: T, property: fn(&GasPoint<T>) -> T)
    -> Result<GasPoint<T>, CycleError<T>>
  {
    let highest = T::from_f64(HIGHEST_TEMPERATURE);
    let lowest = match &self.main_component
    {
      Some(component) => component.lowest_temperature()
        .maximum(self.table.minimum_temperature()),
      None => self.table.minimum_temperature(),
    };
    let (cold, hot) = (self.at(lowest, pressure)?, self.at(highest, pressure)?);
    for (end, outside) in
      [(cold, property(&cold) > target), (hot, property(&hot) < target)]
    {
      if outside || !target.is_finite()
      {
        return Err(CycleError::TurbineGasTemperature {
          temperature: end.temperature, lowest, highest });
      }
    }
    let scale = property(&hot) - property(&cold);
    let mut failure = None;
    let root = brent_root(
      |share: T| match self.at(share * highest, pressure)
      {
        Ok(state) => (property(&state) - target) / scale,
        Err(error) =>
        {
          failure = Some(error);
          T::from_f64(f64::NAN)
        }
      },
      lowest / highest, T::one(),
      T::from_f64(ROOT_TOLERANCE_IN_EPSILONS) * T::machine_epsilon(),
      MAXIMUM_ROOT_ITERATIONS);
    if let Some(error) = failure
    {
      return Err(error);
    }
    match root
    {
      Ok(share) => self.at(share * highest, pressure),
      Err(_) => Err(CycleError::TurbineGasTemperature {
        temperature: highest, lowest, highest }),
    }
  }

  /// The state behind a turbine of isentropic `efficiency`.
  pub fn expand(&self, inlet: &GasPoint<T>, outlet_pressure: T, efficiency: T)
    -> Result<GasPoint<T>, CycleError<T>>
  {
    let end = self.at_entropy(inlet.specific_entropy, outlet_pressure)?;
    let work =
      efficiency * (inlet.specific_enthalpy - end.specific_enthalpy);
    self.at_enthalpy(inlet.specific_enthalpy - work, outlet_pressure)
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::liquid_engine::propellants::substances::{
    methane, oxygen, ReferenceFluid};
  use crate::liquid_engine::propellants::Propellant;
  use crate::liquid_engine::thermochemistry::species::Species;
  use crate::liquid_engine::thermochemistry::species::SPECIES_COUNT;

  fn mixture(
    table: &ThermodynamicTable<f64>, parts: &[(Species, f64)])
    -> Composition<f64>
  {
    // rounded fractions need not add to one
    let sum: f64 = parts.iter().map(|&(_, share)| share).sum();
    let mut mole_fractions = [0.0; SPECIES_COUNT];
    let mut mass = 0.0;
    for (species, share) in parts.iter().map(|&(s, share)| (s, share / sum))
    {
      mole_fractions[species.index()] = share;
      mass += share * table.molar_mass(species.index());
    }
    Composition { mole_fractions, gas_amount: 1.0 / mass, graphite_amount: 0.0 }
  }

  fn oxidizer_rich(table: &ThermodynamicTable<f64>) -> Composition<f64>
  {
    mixture(table, &[
      (Species::Oxygen, 0.899), (Species::CarbonDioxide, 0.0337),
      (Species::Water, 0.0673)])
  }

  fn real(fluid: &ReferenceFluid<f64>) -> Option<MainComponent<'_, f64>>
  {
    Some(MainComponent::new(fluid.residual(), 2.0e8).unwrap())
  }

  #[test]
  fn a_pure_main_component_is_the_fluid_itself()
  {
    let table = ThermodynamicTable::<f64>::new();
    let fluid = oxygen().unwrap();
    let gas = TurbineGas::new(
      &table, mixture(&table, &[(Species::Oxygen, 1.0)]), real(&fluid));
    // The two modules have their own heat capacities of ideal oxygen, and
    // their own gas constants: 1e-3 is what they differ by.
    for (temperature, pressure) in [(700.0, 20.0e6), (800.0, 75.0e6)]
    {
      let mine = gas.at(temperature, pressure).unwrap();
      let theirs = fluid.state(temperature, pressure).unwrap();
      let close = |a: f64, b: f64, tolerance: f64|
        assert!((a / b - 1.0).abs() < tolerance, "{a} {b}");
      close(mine.density, theirs.density, 3.0e-5);
      close(mine.specific_enthalpy, theirs.specific_enthalpy, 1.0e-3);
      close(mine.speed_of_sound(), theirs.speed_of_sound, 1.0e-3);
    }
  }

  #[test]
  fn at_low_pressure_the_gas_is_ideal()
  {
    let table = ThermodynamicTable::<f64>::new();
    let fluid = oxygen().unwrap();
    let composition = oxidizer_rich(&table);
    let dense = TurbineGas::new(&table, composition, real(&fluid));
    let ideal = TurbineGas::new(&table, composition, None);
    let mut last = f64::INFINITY;
    for pressure in [1.0e6, 1.0e5, 1.0e4]
    {
      let (a, b) = (
        dense.at(700.0, pressure).unwrap(), ideal.at(700.0, pressure).unwrap());
      let error = (a.density / b.density - 1.0).abs()
        + (a.isentropic_exponent / b.isentropic_exponent - 1.0).abs()
        + (a.specific_enthalpy - b.specific_enthalpy).abs() / 7.0e5;
      assert!(error < 0.11 * last, "{error}");
      last = error;
    }
  }

  #[test]
  fn enthalpy_entropy_and_density_belong_to_one_gibbs_energy()
  {
    // T ds = dh - v dp along any path; (dh/dp)_s = v; n = d ln p/d ln rho.
    let table = ThermodynamicTable::<f64>::new();
    let fluid = oxygen().unwrap();
    let gas = TurbineGas::new(&table, oxidizer_rich(&table), real(&fluid));
    let state = gas.at(760.0, 60.0e6).unwrap();
    let (dt, dp) = (0.02, 2.0e3);
    let central = |t: f64, p: f64, f: fn(&GasPoint<f64>) -> f64|
      f(&gas.at(760.0 + t, 60.0e6 + p).unwrap())
        - f(&gas.at(760.0 - t, 60.0e6 - p).unwrap());
    let volume = 1.0 / state.density;
    for (t, p) in [(dt, 0.0), (0.0, dp), (dt, -dp)]
    {
      let heat = 760.0 * central(t, p, |s| s.specific_entropy);
      let balance =
        central(t, p, |s| s.specific_enthalpy) - volume * 2.0 * p;
      let scale = central(dt, 0.0, |s| s.specific_enthalpy);
      assert!((heat - balance).abs() < 1.0e-7 * scale, "{heat} {balance}");
    }
    let end = |p: f64| gas.at_entropy(state.specific_entropy, p).unwrap();
    let (low, high) = (end(59.9e6), end(60.1e6));
    let exponent =
      (high.pressure / low.pressure).ln() / (high.density / low.density).ln();
    assert!((exponent / state.isentropic_exponent - 1.0).abs() < 1.0e-6);
  }

  #[test]
  fn the_work_is_near_that_of_a_mixture_model()
  {
    // CoolProp 8.1.0 HEOS mixture (Kunz-Wagner reducing functions) with ideal
    // gases of Cantera 3.2.0 (nasa_gas.yaml), isentropic from 505 to 336 bar:
    // oxygen-rich gas at 753.5 K 86.6 kJ/kg, methane-rich gas at 855.2 K
    // 185.5 kJ/kg. One fluid for all molecules gives 0.7 to 0.9 % more; the
    // ideal gas 11 and 12 % less.
    let table = ThermodynamicTable::<f64>::new();
    let (oxygen, methane) = (oxygen().unwrap(), methane().unwrap());
    let fuel_rich = mixture(&table, &[
      (Species::Methane, 0.839), (Species::CarbonDioxide, 0.048),
      (Species::Water, 0.082), (Species::CarbonMonoxide, 0.005),
      (Species::Hydrogen, 0.025)]);
    let cases = [
      (oxidizer_rich(&table), &oxygen, 753.5, 86.6e3),
      (fuel_rich, &methane, 855.2, 185.5e3)];
    for (composition, fluid, temperature, expected) in cases
    {
      let work = |component| {
        let gas = TurbineGas::new(&table, composition, component);
        let inlet = gas.at(temperature, 505.0e5).unwrap();
        let end = gas.at_entropy(inlet.specific_entropy, 336.0e5).unwrap();
        inlet.specific_enthalpy - end.specific_enthalpy
      };
      let one_fluid = work(real(fluid)) / expected - 1.0;
      let ideal = work(None) / expected - 1.0;
      assert!(one_fluid > 0.004 && one_fluid < 0.012, "{one_fluid}");
      assert!(ideal > -0.13 && ideal < -0.10, "{ideal}");
    }
  }

  #[test]
  fn a_perfect_turbine_keeps_the_entropy_and_a_real_one_adds_to_it()
  {
    let table = ThermodynamicTable::<f64>::new();
    let fluid = oxygen().unwrap();
    let gas = TurbineGas::new(&table, oxidizer_rich(&table), real(&fluid));
    let inlet = gas.at(760.0, 60.0e6).unwrap();
    let perfect = gas.expand(&inlet, 35.0e6, 1.0).unwrap();
    let lossy = gas.expand(&inlet, 35.0e6, 0.7).unwrap();
    assert!(
      (perfect.specific_entropy - inlet.specific_entropy).abs() < 1.0e-9);
    assert!(lossy.specific_entropy > inlet.specific_entropy);
    let work = |end: &GasPoint<f64>|
      inlet.specific_enthalpy - end.specific_enthalpy;
    assert!((work(&lossy) / work(&perfect) - 0.7).abs() < 1.0e-10);
  }

  #[test]
  fn states_outside_the_range_are_named()
  {
    let table = ThermodynamicTable::<f64>::new();
    let fluid = oxygen().unwrap();
    let component = MainComponent::new(fluid.residual(), 8.0e7).unwrap();
    let gas = TurbineGas::new(
      &table, oxidizer_rich(&table), Some(component));
    assert!(matches!(
      gas.at(700.0, 8.1e7), Err(CycleError::TurbineGasPressure { .. })));
    assert!(matches!(
      gas.at_enthalpy(1.0e8, 1.0e7),
      Err(CycleError::TurbineGasTemperature { .. })));
    assert!(matches!(
      gas.at_enthalpy(-1.0e8, 1.0e7),
      Err(CycleError::TurbineGasTemperature { .. })));
    assert!(gas.at_enthalpy(f64::NAN, 1.0e7).is_err());
    assert!(MainComponent::new(fluid.residual(), 0.0).is_err());
  }
}
