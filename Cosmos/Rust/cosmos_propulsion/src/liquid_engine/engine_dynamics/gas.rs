//! The content of a gas volume and what follows from it.
//!
//! A volume holds gas made from the two propellants and inert gas for purging
//! and spin-up. The reacting gas is described along one line, the mixtures of
//! the two streams that feed it at the design pressure, by a table that is
//! exact at the design point. Temperature and pressure follow from masses and
//! energy without iteration.
//! Derivation: `documents/derivations/EngineTransients.md` section 4. C++
//! twin: `EngineDynamics/Gas.h`.

use cosmos_numerical::field::RealField;

use crate::solid_rocket_motor::combustion_products::{
  critical_pressure_ratio, flow_function};

use super::super::cycle::propellant_feed::DATUM_TEMPERATURE;
use super::{positive, DynamicsError};

/// Share of the reacting gas in the mass of a volume below which its
/// composition is taken inside the table. Chosen: it changes the temperature
/// by less than that share.
pub const INERT_SHARE: f64 = 1.0e-6;

/// Upper end of the search for the exponent of an expansion. Chosen: the
/// isentropic exponents of these gases lie between 1.1 and 2.7.
const HIGHEST_EXPONENT: f64 = 3.0;

/// Halvings of that search: more than the bits of `f64`.
const EXPONENT_HALVINGS: usize = 60;

/// The reacting gas of one composition near its table line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasNode<T>
{
  /// Mass from the oxidizer tank over the reacting mass.
  pub oxidizer_fraction: T,
  /// Of the gas on the line, J/kg, heats of formation included.
  pub reference_enthalpy: T,
  /// Of the gas on the line, K.
  pub temperature: T,
  /// Change of enthalpy with temperature, J/(kg K).
  pub heat_capacity: T,
  /// `p/(rho T)`, J/(kg K), the compressibility factor included.
  pub gas_constant: T,
  /// The heat capacity of the perfect gas that expands with the same work,
  /// J/(kg K).
  pub expansion_heat_capacity: T,
}

/// Reacting gas by composition.
#[derive(Clone, Debug, PartialEq)]
pub struct ReactingGas<T: RealField>
{
  nodes: Vec<GasNode<T>>,
}

impl<T: RealField> ReactingGas<T>
{
  /// `nodes` in rising order of the oxidizer fraction.
  pub fn new(nodes: Vec<GasNode<T>>) -> Result<Self, DynamicsError<T>>
  {
    let invalid =
      |name, value| Err(DynamicsError::InvalidInput { name, value });
    if nodes.is_empty()
    {
      return invalid("number of gas nodes", T::zero());
    }
    for (k, node) in nodes.iter().enumerate()
    {
      let x = node.oxidizer_fraction;
      if !(x > T::zero() && x < T::one())
        || (k > 0 && !(x > nodes[k - 1].oxidizer_fraction))
      {
        return invalid("oxidizer fraction of a gas node", x);
      }
      if !node.reference_enthalpy.is_finite()
      {
        return invalid("enthalpy of a gas node", node.reference_enthalpy);
      }
      positive("temperature of a gas node", node.temperature)?;
      positive("gas constant of a gas node", node.gas_constant)?;
      positive(
        "isochoric heat capacity of a gas node",
        node.heat_capacity - node.gas_constant)?;
      positive(
        "expansion heat capacity of a gas node less its gas constant",
        node.expansion_heat_capacity - node.gas_constant)?;
    }
    Ok(Self { nodes })
  }

  pub fn nodes(&self) -> &[GasNode<T>] { &self.nodes }

  /// Oxidizer fraction of the first node.
  pub fn lowest(&self) -> T { self.nodes[0].oxidizer_fraction }

  /// Oxidizer fraction of the last node.
  pub fn highest(&self) -> T
  {
    self.nodes[self.nodes.len() - 1].oxidizer_fraction
  }

  pub fn contains(&self, oxidizer_fraction: T) -> bool
  {
    oxidizer_fraction >= self.lowest() && oxidizer_fraction <= self.highest()
  }

  /// The gas of any composition: linear between nodes, and beyond the last
  /// ones along the nearest piece.
  pub fn at(&self, oxidizer_fraction: T) -> GasNode<T>
  {
    let count = self.nodes.len();
    if count == 1
    {
      return GasNode { oxidizer_fraction, ..self.nodes[0] };
    }
    let next = self.nodes.iter()
      .position(|node| node.oxidizer_fraction > oxidizer_fraction)
      .unwrap_or(count - 1).max(1);
    let (a, b) = (&self.nodes[next - 1], &self.nodes[next]);
    let share = (oxidizer_fraction - a.oxidizer_fraction)
      / (b.oxidizer_fraction - a.oxidizer_fraction);
    // exact at both ends
    let rest = T::one() - share;
    let between = |from: T, to: T| rest * from + share * to;
    GasNode {
      oxidizer_fraction,
      reference_enthalpy: between(a.reference_enthalpy, b.reference_enthalpy),
      temperature: between(a.temperature, b.temperature),
      heat_capacity: between(a.heat_capacity, b.heat_capacity),
      gas_constant: between(a.gas_constant, b.gas_constant),
      expansion_heat_capacity:
        between(a.expansion_heat_capacity, b.expansion_heat_capacity),
    }
  }
}

/// The perfect gas that purges and spins up, helium or nitrogen. Its enthalpy
/// is zero at 298.15 K, where the heats of formation are given.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InertGas<T: RealField>
{
  gas_constant: T,
  heat_capacity: T,
}

impl<T: RealField> InertGas<T>
{
  /// `gas_constant` in J/(kg K), `heat_capacity_ratio` above 1.
  pub fn new(gas_constant: T, heat_capacity_ratio: T)
    -> Result<Self, DynamicsError<T>>
  {
    positive("gas constant of the inert gas", gas_constant)?;
    positive(
      "heat capacity ratio of the inert gas less one",
      heat_capacity_ratio - T::one())?;
    Ok(Self {
      gas_constant,
      heat_capacity: heat_capacity_ratio * gas_constant
        / (heat_capacity_ratio - T::one()),
    })
  }

  /// J/(kg K)
  pub fn gas_constant(&self) -> T { self.gas_constant }

  /// At constant pressure, J/(kg K).
  pub fn heat_capacity(&self) -> T { self.heat_capacity }

  pub fn heat_capacity_ratio(&self) -> T
  {
    self.heat_capacity / (self.heat_capacity - self.gas_constant)
  }

  /// J/kg at a temperature, K.
  pub fn specific_enthalpy(&self, temperature: T) -> T
  {
    self.heat_capacity * (temperature - T::from_f64(DATUM_TEMPERATURE))
  }
}

/// What a volume holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasContent<T>
{
  /// Mass that came from the oxidizer tank, kg.
  pub oxidizer_mass: T,
  /// Mass that came from the fuel tank, kg.
  pub fuel_mass: T,
  /// kg
  pub inert_mass: T,
  /// Internal energy with heats of formation, J.
  pub energy: T,
}

impl<T: RealField> GasContent<T>
{
  /// kg
  pub fn mass(&self) -> T
  {
    self.oxidizer_mass + self.fuel_mass + self.inert_mass
  }
}

/// The state of the gas in a volume.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VolumeState<T>
{
  /// K
  pub temperature: T,
  /// Pa
  pub pressure: T,
  /// kg/m^3
  pub density: T,
  /// J/kg
  pub specific_enthalpy: T,
  /// Of the mixture, J/(kg K).
  pub gas_constant: T,
  /// Heat capacity ratio of the perfect gas that expands like this one.
  pub expansion_ratio: T,
  /// Of the reacting gas.
  pub oxidizer_fraction: T,
  /// Reacting over total mass.
  pub reacting_share: T,
}

/// Temperature, pressure and enthalpy of a `content` in a `volume`, m^3. Note,
/// Eq. 4.4. An empty volume, or one with less energy than its gas has at 0 K,
/// gives values that are not positive or not finite; the caller checks.
pub fn gas_state<T: RealField>(
  table: &ReactingGas<T>,
  inert: &InertGas<T>,
  volume: T,
  content: &GasContent<T>) -> VolumeState<T>
{
  let reacting = content.oxidizer_mass + content.fuel_mass;
  let mass = content.mass();
  let reacting_share = reacting / mass;
  let mut oxidizer_fraction = content.oxidizer_mass / reacting;
  if !(reacting_share > T::from_f64(INERT_SHARE))
  {
    oxidizer_fraction = if oxidizer_fraction > table.lowest()
    {
      oxidizer_fraction.minimum(table.highest())
    }
    else
    {
      table.lowest()
    };
  }
  let node = table.at(oxidizer_fraction);
  let datum = T::from_f64(DATUM_TEMPERATURE);
  let at_zero = reacting
    * (node.reference_enthalpy - node.heat_capacity * node.temperature)
    - content.inert_mass * inert.heat_capacity * datum;
  let isochoric = reacting * (node.heat_capacity - node.gas_constant)
    + content.inert_mass * (inert.heat_capacity - inert.gas_constant);
  let temperature = (content.energy - at_zero) / isochoric;
  let constant = reacting * node.gas_constant
    + content.inert_mass * inert.gas_constant;
  let pressure = constant * temperature / volume;
  let expansion = reacting * node.expansion_heat_capacity
    + content.inert_mass * inert.heat_capacity;
  VolumeState {
    temperature,
    pressure,
    density: mass / volume,
    specific_enthalpy: (content.energy + pressure * volume) / mass,
    gas_constant: constant / mass,
    expansion_ratio: expansion / (expansion - constant),
    oxidizer_fraction,
    reacting_share,
  }
}

/// Reacting gas alone at a `temperature`, K, and a `pressure`, Pa.
pub fn reacting_content<T: RealField>(
  table: &ReactingGas<T>,
  volume: T,
  oxidizer_fraction: T,
  temperature: T,
  pressure: T) -> GasContent<T>
{
  let node = table.at(oxidizer_fraction);
  let mass = pressure * volume / (node.gas_constant * temperature);
  let enthalpy = node.reference_enthalpy
    + node.heat_capacity * (temperature - node.temperature);
  GasContent {
    oxidizer_mass: mass * oxidizer_fraction,
    fuel_mass: mass * (T::one() - oxidizer_fraction),
    inert_mass: T::zero(),
    energy: mass * enthalpy - pressure * volume,
  }
}

/// Inert gas alone at a `temperature`, K, and a `pressure`, Pa.
pub fn inert_content<T: RealField>(
  inert: &InertGas<T>, volume: T, temperature: T, pressure: T)
  -> GasContent<T>
{
  let mass = pressure * volume / (inert.gas_constant * temperature);
  GasContent {
    oxidizer_mass: T::zero(),
    fuel_mass: T::zero(),
    inert_mass: mass,
    energy: mass * inert.specific_enthalpy(temperature) - pressure * volume,
  }
}

/// `m sqrt(R T) / (A p)` of a perfect gas that expands from rest at `p` to
/// `back_pressure_ratio` times `p`: constant while choked, zero without a
/// drop. Note, Eq. 4.7; Sutton Eqs. 3-20 and 3-24.
pub fn nozzle_flow_function<T: RealField>(
  heat_capacity_ratio: T, back_pressure_ratio: T) -> T
{
  let one = T::one();
  let two = T::from_f64(2.0);
  let gamma = heat_capacity_ratio;
  if back_pressure_ratio >= one
  {
    return T::zero();
  }
  if back_pressure_ratio <= critical_pressure_ratio(gamma)
  {
    return flow_function(gamma);
  }
  let released =
    one - back_pressure_ratio.power((gamma - one) / gamma);
  (two * gamma / (gamma - one) * back_pressure_ratio.power(two / gamma)
    * released).square_root()
}

/// Work per mass of an expansion `p v^n = constant` over the first `p v`, by
/// the exponent and the pressure ratio, inlet over outlet. Note, Eq. 4.5.
fn expansion_work<T: RealField>(exponent: T, pressure_ratio: T) -> T
{
  let share = (exponent - T::one()) / exponent;
  (T::one() - pressure_ratio.power(-share)) / share
}

/// The exponent n of the perfect gas whose isentropic drop of enthalpy over
/// `pressure_ratio`, inlet over outlet, is `enthalpy_drop`, J/kg.
/// `pressure_over_density` at the inlet in J/kg. Rejects a drop that no
/// exponent between 1 and 3 gives.
pub fn expansion_exponent<T: RealField>(
  enthalpy_drop: T, pressure_over_density: T, pressure_ratio: T)
  -> Result<T, DynamicsError<T>>
{
  // A larger exponent means a smaller volume growth on the way down, and less
  // work: the difference has one sign change.
  let wanted = enthalpy_drop / pressure_over_density;
  let mut low = T::one() + T::machine_epsilon().square_root();
  let mut high = T::from_f64(HIGHEST_EXPONENT);
  let rises = |n: T| expansion_work(n, pressure_ratio) - wanted;
  let (at_low, at_high) = (rises(low), rises(high));
  if !(pressure_ratio > T::one())
    || !(at_low.minimum(at_high) <= T::zero())
    || !(at_low.maximum(at_high) >= T::zero())
  {
    return Err(DynamicsError::InvalidInput {
      name: "enthalpy drop over p/rho", value: wanted });
  }
  let upward = at_high > at_low;
  for _ in 0..EXPONENT_HALVINGS
  {
    let middle = low + (high - low) * T::from_f64(0.5);
    if (rises(middle) < T::zero()) == upward
    {
      low = middle;
    }
    else
    {
      high = middle;
    }
  }
  Ok(high)
}

#[cfg(test)]
mod tests
{
  use super::*;

  fn table() -> ReactingGas<f64>
  {
    let node = |x: f64, temperature: f64| GasNode {
      oxidizer_fraction: x,
      reference_enthalpy: -1.0e6 + 4.0e5 * x,
      temperature,
      heat_capacity: 3000.0,
      gas_constant: 500.0 - 100.0 * x,
      expansion_heat_capacity: 2500.0,
    };
    ReactingGas::new(
      vec![node(0.2, 700.0), node(0.3, 900.0), node(0.5, 1500.0)]).unwrap()
  }

  fn helium() -> InertGas<f64> { InertGas::new(2077.3, 5.0 / 3.0).unwrap() }

  #[test]
  fn a_content_gives_back_its_state()
  {
    let (table, inert) = (table(), helium());
    let content = reacting_content(&table, 0.02, 0.25, 850.0, 3.0e6);
    let gas = gas_state(&table, &inert, 0.02, &content);
    assert!((gas.temperature - 850.0).abs() < 1.0e-9);
    assert!((gas.pressure / 3.0e6 - 1.0).abs() < 1.0e-12);
    // 800 K is the temperature of the line there
    let enthalpy = -0.9e6 + 3000.0 * 50.0;
    assert!((gas.specific_enthalpy / enthalpy - 1.0).abs() < 1.0e-12);
    assert!((gas.expansion_ratio - 2500.0 / (2500.0 - 475.0)).abs() < 1.0e-12);

    let bottle = inert_content(&inert, 0.02, 250.0, 1.0e6);
    let gas = gas_state(&table, &inert, 0.02, &bottle);
    assert!((gas.temperature - 250.0).abs() < 1.0e-10);
    assert!((gas.pressure / 1.0e6 - 1.0).abs() < 1.0e-12);
    assert!((gas.expansion_ratio - 5.0 / 3.0).abs() < 1.0e-12);
    assert!((gas.specific_enthalpy - inert.specific_enthalpy(250.0)).abs()
      < 1.0e-6);
  }

  #[test]
  fn mixed_contents_share_their_energy_and_add_their_pressures()
  {
    let (table, inert) = (table(), helium());
    let one = reacting_content(&table, 0.02, 0.25, 600.0, 2.0e6);
    let other = inert_content(&inert, 0.02, 600.0, 1.0e6);
    let both = GasContent {
      inert_mass: other.inert_mass, energy: one.energy + other.energy, ..one };
    let gas = gas_state(&table, &inert, 0.02, &both);
    assert!((gas.temperature - 600.0).abs() < 1.0e-9);
    assert!((gas.pressure / 3.0e6 - 1.0).abs() < 1.0e-12);
  }

  #[test]
  fn the_nozzle_function_is_continuous_and_ends_at_equal_pressures()
  {
    for gamma in [1.13f64, 1.4, 5.0 / 3.0]
    {
      let critical = critical_pressure_ratio(gamma);
      let choked = nozzle_flow_function(gamma, 0.0);
      let expected = gamma.sqrt() * (2.0 / (gamma + 1.0))
        .powf((gamma + 1.0) / (2.0 * (gamma - 1.0)));
      assert!((choked - expected).abs() < 1.0e-14);
      let above = nozzle_flow_function(gamma, critical * (1.0 + 1.0e-7));
      assert!((above / choked - 1.0).abs() < 1.0e-12);
      assert_eq!(nozzle_flow_function(gamma, 1.0), 0.0);
      assert_eq!(nozzle_flow_function(gamma, 1.5), 0.0);
      // a small drop flows as an incompressible fluid does
      let slow = nozzle_flow_function(gamma, 1.0 - 1.0e-6);
      assert!((slow / 2.0e-6f64.sqrt() - 1.0).abs() < 1.0e-5);
    }
  }

  #[test]
  fn the_exponent_of_a_perfect_gas_is_found()
  {
    for exponent in [1.1f64, 1.4, 2.2]
    {
      for ratio in [1.3f64, 1.8, 15.0]
      {
        let power = (exponent - 1.0) / exponent;
        let drop = 2.0e5 / power * (1.0 - ratio.powf(-power));
        let found = expansion_exponent(drop, 2.0e5, ratio).unwrap();
        assert!((found - exponent).abs() < 1.0e-10, "{found} {exponent}");
      }
    }
    assert!(expansion_exponent(1.0e7, 2.0e5, 1.8).is_err());
    assert!(expansion_exponent(1.0e5, 2.0e5, 0.9).is_err());
  }

  #[test]
  fn impossible_gases_are_refused()
  {
    let good = table().nodes()[0];
    assert!(ReactingGas::<f64>::new(vec![]).is_err());
    assert!(ReactingGas::new(vec![good, good]).is_err());
    for bad in [
      GasNode { oxidizer_fraction: 0.0, ..good },
      GasNode { temperature: -1.0, ..good },
      GasNode { reference_enthalpy: f64::NAN, ..good },
      GasNode { heat_capacity: 400.0, ..good },
      GasNode { expansion_heat_capacity: 400.0, ..good }]
    {
      assert!(ReactingGas::new(vec![bad]).is_err());
    }
    assert!(InertGas::new(2077.3, 1.0).is_err());
    assert!(InertGas::new(-1.0, 1.4).is_err());
  }
}
