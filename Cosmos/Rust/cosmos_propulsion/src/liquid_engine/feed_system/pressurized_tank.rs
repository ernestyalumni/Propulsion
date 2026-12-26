//! Mass and energy balance of the gas above the liquid while a tank drains,
//! with heat to the wall and the liquid and condensation on its surface.
//!
//! Derivation: `documents/derivations/PropellantFeedSystem.md` sections 3.2
//! and 3.3. C++ twin: `FeedSystem/PressurizedTank.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::ode::runge_kutta::state_vector::StateVector;
use cosmos_numerical::root_finding::bracketed::brent_root;

use super::super::propellants::{Phase, Propellant, Saturation};
use super::tank_shape::TankShape;
use super::ullage_gas::{GasState, PropellantVapor, UllageGas};
use super::{finite, not_negative, positive, FeedSystemError};

/// How well heat moves in the tank. All coefficients in W/(m^2 K) and those of
/// a well-mixed ullage; they have to come from tests.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UllageHeatTransfer<T>
{
  gas_to_wall: T,
  gas_to_surface: T,
  surface_to_liquid: T,
  wall_heat_capacity: T,
}

impl<T: RealField> UllageHeatTransfer<T>
{
  /// `surface_to_liquid` stands for conduction and stirring below the surface;
  /// sloshing raises it. `wall_heat_capacity` is per wall area, J/(m^2 K).
  pub fn new(
    gas_to_wall: T,
    gas_to_surface: T,
    surface_to_liquid: T,
    wall_heat_capacity: T)
    -> Result<Self, FeedSystemError<T>>
  {
    Ok(Self {
      gas_to_wall: not_negative("gas to wall coefficient", gas_to_wall)?,
      gas_to_surface:
        not_negative("gas to surface coefficient", gas_to_surface)?,
      surface_to_liquid:
        not_negative("surface to liquid coefficient", surface_to_liquid)?,
      wall_heat_capacity: positive("wall heat capacity", wall_heat_capacity)?,
    })
  }

  /// No heat and no mass crosses the boundary of the gas.
  pub fn none() -> Self
  {
    Self {
      gas_to_wall: T::zero(),
      gas_to_surface: T::zero(),
      surface_to_liquid: T::zero(),
      wall_heat_capacity: T::one(),
    }
  }

  /// W/(m^2 K)
  pub fn gas_to_wall(&self) -> T { self.gas_to_wall }
  /// W/(m^2 K)
  pub fn gas_to_surface(&self) -> T { self.gas_to_surface }
  /// W/(m^2 K)
  pub fn surface_to_liquid(&self) -> T { self.surface_to_liquid }
  /// J/(m^2 K)
  pub fn wall_heat_capacity(&self) -> T { self.wall_heat_capacity }
}

/// The bulk of the liquid, which keeps its state while the tank drains.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StoredLiquid<T>
{
  temperature: T,
  density: T,
  specific_enthalpy: T,
}

impl<T: RealField> StoredLiquid<T>
{
  /// Temperature in K, density in kg/m^3, enthalpy in J/kg on the scale of the
  /// vapor above it.
  pub fn new(temperature: T, density: T, specific_enthalpy: T)
    -> Result<Self, FeedSystemError<T>>
  {
    Ok(Self {
      temperature: positive("liquid temperature", temperature)?,
      density: positive("liquid density", density)?,
      specific_enthalpy: finite("liquid enthalpy", specific_enthalpy)?,
    })
  }

  /// The propellant at a temperature, K, and the pressure of the tank, Pa.
  pub fn of<P: Propellant<T>>(propellant: &P, temperature: T, pressure: T)
    -> Result<Self, FeedSystemError<T>>
  {
    let state =
      propellant.state(temperature, pressure)?.require(Phase::Liquid)?;
    Self::new(temperature, state.density, state.specific_enthalpy)
  }

  /// K
  pub fn temperature(&self) -> T { self.temperature }
  /// kg/m^3
  pub fn density(&self) -> T { self.density }
  /// J/kg
  pub fn specific_enthalpy(&self) -> T { self.specific_enthalpy }
}

/// What changes while the tank drains.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TankState<T>
{
  /// Of the well-mixed ullage, K.
  pub gas_temperature: T,
  /// Foreign gas in the ullage, kg.
  pub pressurant_mass: T,
  /// Propellant vapor in the ullage, kg.
  pub vapor_mass: T,
  /// kg
  pub liquid_mass: T,
  /// Heat that the dry wall holds above the temperature of the liquid, J.
  pub wall_excess_energy: T,
  /// Heat that went into the liquid, J: its upper layer, the last to leave the
  /// tank, holds it.
  pub liquid_excess_energy: T,
}

impl<T: RealField> StateVector<T> for TankState<T>
{
  fn add_scaled(&self, factor: T, direction: &Self) -> Self
  {
    let sum = |value: T, slope: T| value + factor * slope;
    Self {
      gas_temperature: sum(self.gas_temperature, direction.gas_temperature),
      pressurant_mass: sum(self.pressurant_mass, direction.pressurant_mass),
      vapor_mass: sum(self.vapor_mass, direction.vapor_mass),
      liquid_mass: sum(self.liquid_mass, direction.liquid_mass),
      wall_excess_energy:
        sum(self.wall_excess_energy, direction.wall_excess_energy),
      liquid_excess_energy:
        sum(self.liquid_excess_energy, direction.liquid_excess_energy),
    }
  }
}

/// Which gas is blown into the tank.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PressurantSpecies
{
  /// A stored gas such as helium.
  Foreign,
  /// The propellant's own vapor, warmed by the engine: autogenous. Some vapor
  /// must be in the tank already.
  PropellantVapor,
}

/// Gas on its way into the tank.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PressurantFlow<T>
{
  pub species: PressurantSpecies,
  /// kg/s
  pub mass_flow: T,
  /// J/kg
  pub specific_enthalpy: T,
}

/// What crosses the tank's valves, all flows positive, kg/s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TankFlows<T>
{
  /// Liquid to the engines.
  pub liquid_outflow: T,
  /// Gas let out, of the composition of the ullage.
  pub vent_outflow: T,
  pub pressurant: PressurantFlow<T>,
}

/// What follows from the state alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TankCondition<T>
{
  /// m^3
  pub ullage_volume: T,
  /// Height of the free surface above the lowest point of the tank, m.
  pub liquid_level: T,
  /// m^2
  pub free_surface_area: T,
  /// Wall in contact with the gas, m^2.
  pub dry_wall_area: T,
  /// Pa
  pub pressure: T,
  /// Partial pressure of the propellant's vapor, Pa.
  pub vapor_pressure: T,
  /// Of the dry wall, K.
  pub wall_temperature: T,
  /// The foreign gas at its own partial pressure; `None` without any.
  pub pressurant: Option<GasState<T>>,
  /// The vapor at its own partial pressure; `None` without any.
  pub vapor: Option<GasState<T>>,
}

/// Heat and mass that cross the boundary of the ullage, note (3.9) to
/// (3.10b).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UllageExchange<T>
{
  /// Of the surface of the liquid, K.
  pub surface_temperature: T,
  /// From gas to wall, W.
  pub heat_to_wall: T,
  /// From gas to the surface, W, without the enthalpy of condensing vapor.
  pub heat_to_surface: T,
  /// From the surface into the bulk of the liquid, W, without the enthalpy of
  /// condensate.
  pub heat_to_liquid: T,
  /// Vapor that turns liquid, kg/s. Negative is evaporation.
  pub condensation: T,
  /// Enthalpy of saturated vapor and liquid at the surface, J/kg.
  pub surface_vapor_enthalpy: T,
  /// J/kg
  pub surface_liquid_enthalpy: T,
}

/// The rates of change that a set of flows causes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TankRates<T>
{
  /// The state's components per second.
  pub state: TankState<T>,
  /// Pa/s
  pub pressure_rate: T,
}

/// Below this Stefan number the film factor comes from its series. Chosen: the
/// first term left out, `x^6 / 30240`, is then below 1e-16.
const FILM_SERIES_LIMIT: f64 = 1.0e-2;

/// Below this difference between gas and surface, over the temperature of the
/// surface, the mean heat capacity of the film is that of saturated vapor.
/// Chosen: above the round-off of an enthalpy difference.
const SMALL_TEMPERATURE_DIFFERENCE: f64 = 1.0e-3;

/// Calls that Brent's method may make. Chosen: above the 53 bisections that
/// `f64` can need.
const MAXIMUM_ROOT_ITERATIONS: usize = 200;

/// How much more heat a film conducts at the surface because vapor flows
/// through it, `x / (1 - exp(-x))` for the flow of heat capacity `x` over the
/// conductance: note (3.10a).
fn film_factor<T: RealField>(x: T) -> T
{
  let one = T::one();
  if x.absolute_value() < T::from_f64(FILM_SERIES_LIMIT)
  {
    let square = x * x;
    return one + x / T::from_f64(2.0) + square / T::from_f64(12.0)
      - square * square / T::from_f64(720.0);
  }
  x / (one - (-x).exponential())
}

/// The flow of condensing vapor, kg/s, and the heat that the film conducts to
/// the surface, W: the solution of note (3.10b).
///
/// `conductance` of the film in W/K without flow, `temperature_difference` K
/// and `enthalpy_difference` J/kg between the vapor in the gas and the
/// saturated vapor, `heat_to_liquid` in W.
fn condensation_through_film<T: RealField>(
  conductance: T,
  temperature_difference: T,
  enthalpy_difference: T,
  saturation: &Saturation<T>,
  heat_to_liquid: T)
  -> Result<(T, T), FeedSystemError<T>>
{
  let zero = T::zero();
  let latent_heat = saturation.latent_heat();
  if !(conductance > zero)
  {
    if !(heat_to_liquid > zero)
    {
      return Ok((heat_to_liquid / latent_heat, zero));
    }
    let flow = heat_to_liquid / (latent_heat + enthalpy_difference);
    return Ok((flow, flow * enthalpy_difference));
  }
  let small = T::from_f64(SMALL_TEMPERATURE_DIFFERENCE)
    * saturation.temperature;
  let heat_capacity = if temperature_difference.absolute_value() < small
  {
    saturation.vapor.isobaric_heat_capacity
  }
  else
  {
    enthalpy_difference / temperature_difference
  };
  let latent = latent_heat / heat_capacity;
  let wanted = heat_to_liquid / conductance;
  let balance = |x: T|
    latent * x + temperature_difference * film_factor(x) - wanted;
  // the film factor lies between max(0, x) and one more
  let bound = |right: T| if right > zero
  {
    right / (latent + temperature_difference)
  }
  else
  {
    right / latent
  };
  let (first, second) =
    (bound(wanted), bound(wanted - temperature_difference));
  let (lower, upper) = (first.minimum(second), first.maximum(second));
  // room for round-off where the two bounds meet
  let margin = T::from_f64(1.0e-6) * (T::one() + upper.absolute_value());
  let x = brent_root(
    balance, lower - margin, upper + margin, T::machine_epsilon(),
    MAXIMUM_ROOT_ITERATIONS)
    .map_err(|_| FeedSystemError::DidNotConverge)?;
  let flow = x * conductance / heat_capacity;
  Ok((flow, conductance * temperature_difference * film_factor(x)))
}

/// A tank with its liquid, the foreign gas `G` and the vapor `V` above it.
#[derive(Debug, PartialEq)]
pub struct PressurizedTank<'a, T, G, V>
{
  shape: TankShape<T>,
  liquid: StoredLiquid<T>,
  heat_transfer: UllageHeatTransfer<T>,
  pressurant: &'a G,
  vapor: &'a V,
}

// The gases are borrowed, so they need not be copied with it.
impl<T: Copy, G, V> Clone for PressurizedTank<'_, T, G, V>
{
  fn clone(&self) -> Self { *self }
}

impl<T: Copy, G, V> Copy for PressurizedTank<'_, T, G, V> {}

impl<'a, T, G, V> PressurizedTank<'a, T, G, V>
where
  T: RealField,
  G: UllageGas<T>,
  V: PropellantVapor<T>,
{
  pub fn new(
    shape: TankShape<T>,
    liquid: StoredLiquid<T>,
    heat_transfer: UllageHeatTransfer<T>,
    pressurant: &'a G,
    vapor: &'a V)
    -> Self
  {
    Self { shape, liquid, heat_transfer, pressurant, vapor }
  }

  pub fn shape(&self) -> &TankShape<T> { &self.shape }
  pub fn liquid(&self) -> &StoredLiquid<T> { &self.liquid }
  pub fn heat_transfer(&self) -> &UllageHeatTransfer<T>
  {
    &self.heat_transfer
  }
  pub fn pressurant(&self) -> &G { self.pressurant }
  pub fn vapor(&self) -> &V { self.vapor }

  /// The tank with `liquid_mass`, kg, under a gas at a temperature, K, and a
  /// total pressure, Pa, of which `vapor_pressure` is the vapor's share: all
  /// of it for autogenous pressurization, the vapor pressure of the liquid
  /// when helium has just been let into a vented tank, zero for a liquid
  /// without vapor. The dry wall starts at the temperature of the liquid.
  pub fn initial_state(
    &self,
    liquid_mass: T,
    gas_temperature: T,
    pressure: T,
    vapor_pressure: T)
    -> Result<TankState<T>, FeedSystemError<T>>
  {
    not_negative("liquid mass", liquid_mass)?;
    positive("ullage pressure", pressure)?;
    not_negative("vapor pressure", vapor_pressure)?;
    if vapor_pressure > pressure
    {
      return Err(FeedSystemError::InvalidArgument {
        name: "vapor pressure", value: vapor_pressure });
    }
    let volume = self.ullage_volume(liquid_mass)?;
    let foreign = pressure - vapor_pressure;
    let pressurant_mass = if foreign > T::zero()
    {
      let gas = self.pressurant.state_at_pressure(gas_temperature, foreign)?;
      gas.density * volume
    }
    else
    {
      T::zero()
    };
    let vapor_mass = if vapor_pressure > T::zero()
    {
      let gas =
        self.vapor.state_at_pressure(gas_temperature, vapor_pressure)?;
      gas.density * volume
    }
    else
    {
      T::zero()
    };
    Ok(TankState {
      gas_temperature,
      pressurant_mass,
      vapor_mass,
      liquid_mass,
      wall_excess_energy: T::zero(),
      liquid_excess_energy: T::zero(),
    })
  }

  /// m^3 above `liquid_mass`, kg.
  fn ullage_volume(&self, liquid_mass: T) -> Result<T, FeedSystemError<T>>
  {
    if !(liquid_mass >= T::zero())
    {
      return Err(FeedSystemError::TankEmpty);
    }
    let volume = self.shape.capacity() - liquid_mass / self.liquid.density;
    if !(volume > T::zero())
    {
      return Err(FeedSystemError::NoUllage);
    }
    Ok(volume)
  }

  /// Geometry, pressures and temperatures of a state.
  pub fn condition(&self, state: &TankState<T>)
    -> Result<TankCondition<T>, FeedSystemError<T>>
  {
    let zero = T::zero();
    let ullage_volume = self.ullage_volume(state.liquid_mass)?;
    not_negative("pressurant mass", state.pressurant_mass)?;
    not_negative("vapor mass", state.vapor_mass)?;
    let temperature = state.gas_temperature;
    let pressurant = if state.pressurant_mass > zero
    {
      Some(self.pressurant.state_at_density(
        temperature, state.pressurant_mass / ullage_volume)?)
    }
    else
    {
      None
    };
    let vapor = if state.vapor_mass > zero
    {
      Some(self.vapor.state_at_density(
        temperature, state.vapor_mass / ullage_volume)?)
    }
    else
    {
      None
    };
    if pressurant.is_none() && vapor.is_none()
    {
      return Err(FeedSystemError::NoUllage);
    }
    let pressure_of =
      |gas: &Option<GasState<T>>| gas.map_or(zero, |state| state.pressure);
    let vapor_pressure = pressure_of(&vapor);
    let half = self.shape.capacity() / T::from_f64(2.0);
    let liquid_level = if ullage_volume < half
    {
      self.shape.level_under_gas(ullage_volume)
    }
    else
    {
      self.shape.level_at_volume(state.liquid_mass / self.liquid.density)
    };
    let dry_wall_area =
      self.shape.wall_area() - self.shape.wetted_wall_area(liquid_level);
    let wall_capacity = self.heat_transfer.wall_heat_capacity * dry_wall_area;
    let excess_temperature = if wall_capacity > zero
    {
      state.wall_excess_energy / wall_capacity
    }
    else
    {
      zero
    };
    Ok(TankCondition {
      ullage_volume,
      liquid_level,
      free_surface_area: self.shape.free_surface_area(liquid_level),
      dry_wall_area,
      pressure: pressure_of(&pressurant) + vapor_pressure,
      vapor_pressure,
      wall_temperature: self.liquid.temperature + excess_temperature,
      pressurant,
      vapor,
    })
  }

  /// Heat and mass that leave the gas, note (3.9) to (3.10b).
  pub fn exchange(&self, state: &TankState<T>, condition: &TankCondition<T>)
    -> Result<UllageExchange<T>, FeedSystemError<T>>
  {
    let zero = T::zero();
    let coefficients = &self.heat_transfer;
    let area = condition.free_surface_area;
    let bulk = self.liquid.temperature;
    let heat_to_wall = coefficients.gas_to_wall * condition.dry_wall_area
      * (state.gas_temperature - condition.wall_temperature);
    let still = !(coefficients.gas_to_surface > zero)
      && !(coefficients.surface_to_liquid > zero);
    let (vapor, still) = match condition.vapor
    {
      Some(vapor) => (vapor.specific_enthalpy, still),
      None => (zero, true),
    };
    if still
    {
      // nothing can condense: heat alone goes through the surface
      let heat = coefficients.gas_to_surface * area
        * (state.gas_temperature - bulk);
      return Ok(UllageExchange {
        surface_temperature: bulk,
        heat_to_wall,
        heat_to_surface: heat,
        heat_to_liquid: heat,
        condensation: zero,
        surface_vapor_enthalpy: zero,
        surface_liquid_enthalpy: zero,
      });
    }
    let saturation = self.vapor.saturation(condition.vapor_pressure)?;
    let surface = saturation.temperature;
    let heat_to_liquid =
      coefficients.surface_to_liquid * area * (surface - bulk);
    let (condensation, heat_to_surface) = condensation_through_film(
      coefficients.gas_to_surface * area,
      state.gas_temperature - surface,
      vapor - saturation.vapor.specific_enthalpy,
      &saturation, heat_to_liquid)?;
    Ok(UllageExchange {
      surface_temperature: surface,
      heat_to_wall,
      heat_to_surface,
      heat_to_liquid,
      condensation,
      surface_vapor_enthalpy: saturation.vapor.specific_enthalpy,
      surface_liquid_enthalpy: saturation.liquid.specific_enthalpy,
    })
  }

  /// The gas state of a component with nothing in the tank yet and gas of its
  /// kind coming in.
  fn entering<Gas: UllageGas<T>>(
    present: &Option<GasState<T>>, gas: &Gas, temperature: T, inflow: T)
    -> Result<Option<GasState<T>>, FeedSystemError<T>>
  {
    if present.is_none() && inflow > T::zero()
    {
      return Ok(Some(gas.state_at_density(temperature, T::zero())?));
    }
    Ok(*present)
  }

  /// The rates that `flows` cause in a state whose condition and exchange are
  /// known. Note (3.3) to (3.7), (3.11) and (3.13).
  pub fn rates(
    &self,
    state: &TankState<T>,
    condition: &TankCondition<T>,
    exchange: &UllageExchange<T>,
    flows: &TankFlows<T>)
    -> Result<TankRates<T>, FeedSystemError<T>>
  {
    let zero = T::zero();
    let volume = condition.ullage_volume;
    let temperature = state.gas_temperature;
    let inflow = flows.pressurant.mass_flow;
    let (foreign_inflow, vapor_inflow) = match flows.pressurant.species
    {
      PressurantSpecies::Foreign => (inflow, zero),
      PressurantSpecies::PropellantVapor => (zero, inflow),
    };
    let pressurant = Self::entering(
      &condition.pressurant, self.pressurant, temperature, foreign_inflow)?;
    let vapor = Self::entering(
      &condition.vapor, self.vapor, temperature, vapor_inflow)?;
    let vented_share =
      flows.vent_outflow / (state.pressurant_mass + state.vapor_mass);
    let components = [
      (pressurant, state.pressurant_mass,
        foreign_inflow - vented_share * state.pressurant_mass),
      (vapor, state.vapor_mass,
        vapor_inflow - vented_share * state.vapor_mass
          - exchange.condensation),
    ];
    let liquid_rate = exchange.condensation - flows.liquid_outflow;
    let volume_rate = -liquid_rate / self.liquid.density;

    // everything in (3.4) but the work on the liquid
    let mut energy = inflow * flows.pressurant.specific_enthalpy
      - exchange.condensation * exchange.surface_vapor_enthalpy
      - exchange.heat_to_wall - exchange.heat_to_surface;
    let mut heat_capacity = zero;
    let mut thermal_slope = zero;
    for (gas, mass, rate) in components
    {
      if let Some(gas) = gas
      {
        let coefficient = gas.thermal_pressure_coefficient;
        energy = energy - vented_share * mass * gas.specific_enthalpy
          - rate * (gas.specific_enthalpy - temperature * coefficient);
        heat_capacity = heat_capacity + mass * gas.isochoric_heat_capacity;
        thermal_slope = thermal_slope + gas.density * coefficient;
      }
    }
    let temperature_rate =
      (energy - temperature * thermal_slope * volume_rate) / heat_capacity;
    let mut pressure_rate = thermal_slope * temperature_rate;
    for (gas, _, rate) in components
    {
      if let Some(gas) = gas
      {
        pressure_rate = pressure_rate + gas.pressure_density_derivative
          * (rate - gas.density * volume_rate) / volume;
      }
    }
    Ok(TankRates {
      state: TankState {
        gas_temperature: temperature_rate,
        pressurant_mass: components[0].2,
        vapor_mass: components[1].2,
        liquid_mass: liquid_rate,
        wall_excess_energy: exchange.heat_to_wall,
        liquid_excess_energy: exchange.heat_to_liquid + exchange.condensation
          * (exchange.surface_liquid_enthalpy - self.liquid.specific_enthalpy),
      },
      pressure_rate,
    })
  }

  /// The flow of pressurant, kg/s, that makes the pressure change at
  /// `pressure_rate`, Pa/s, note (3.8). Zero if the pressure rises at least
  /// that fast without any. The mass flow in `flows` is ignored.
  pub fn pressurant_flow_for(
    &self,
    state: &TankState<T>,
    condition: &TankCondition<T>,
    exchange: &UllageExchange<T>,
    flows: &TankFlows<T>,
    pressure_rate: T)
    -> Result<T, FeedSystemError<T>>
  {
    let rate_with = |mass_flow: T|
    {
      let pressurant = PressurantFlow { mass_flow, ..flows.pressurant };
      self.rates(
        state, condition, exchange, &TankFlows { pressurant, ..*flows })
        .map(|rates| rates.pressure_rate)
    };
    let shut = rate_with(T::zero())?;
    let open = rate_with(T::one())?;
    Ok(((pressure_rate - shut) / (open - shut)).maximum(T::zero()))
  }

  /// Energy of gas, wall and liquid, J, whose changes note (3.12) balances.
  pub fn energy(&self, state: &TankState<T>, condition: &TankCondition<T>) -> T
  {
    let gas = |gas: &Option<GasState<T>>, mass: T|
      gas.map_or(T::zero(), |found| mass * found.specific_internal_energy);
    gas(&condition.pressurant, state.pressurant_mass)
      + gas(&condition.vapor, state.vapor_mass)
      + state.wall_excess_energy + state.liquid_excess_energy
      + state.liquid_mass * (self.liquid.specific_enthalpy
        - condition.pressure / self.liquid.density)
  }
}

#[cfg(test)]
mod tests
{
  use super::super::super::propellants::substances::{
    methane, oxygen, ReferenceFluid};
  use super::super::ullage_gas::{CovolumeGas, NoVapor};
  use super::*;
  use cosmos_numerical::ode::runge_kutta::state_vector::
    runge_kutta_4_step_state;

  type HeliumOverOxygen<'a> =
    PressurizedTank<'a, f64, CovolumeGas<f64>, ReferenceFluid<f64>>;

  fn relative(value: f64, reference: f64) -> f64
  {
    (value - reference).abs() / reference.abs()
  }

  fn shape() -> TankShape<f64>
  {
    TankShape::new(2.0, 1.2, 6.0, 1.2).unwrap()
  }

  /// Integrate with constant flows. The second component adds up what the
  /// right side of (3.12) brings.
  fn integrate<G: UllageGas<f64>, V: PropellantVapor<f64>>(
    tank: &PressurizedTank<'_, f64, G, V>,
    start: TankState<f64>,
    flows: &TankFlows<f64>,
    duration: f64,
    steps: usize)
    -> (TankState<f64>, f64)
  {
    #[derive(Clone)]
    struct Balance(TankState<f64>, [f64; 1]);
    impl StateVector<f64> for Balance
    {
      fn add_scaled(&self, factor: f64, direction: &Self) -> Self
      {
        Self(
          self.0.add_scaled(factor, &direction.0),
          self.1.add_scaled(factor, &direction.1))
      }
    }
    let rates = |_: f64, y: &Balance|
    {
      let condition = tank.condition(&y.0).unwrap();
      let exchange = tank.exchange(&y.0, &condition).unwrap();
      let rates = tank.rates(&y.0, &condition, &exchange, flows).unwrap();
      let share = |gas: Option<GasState<f64>>, mass: f64|
        gas.map_or(0.0, |found| found.specific_enthalpy * mass);
      let vented = (share(condition.pressurant, y.0.pressurant_mass)
        + share(condition.vapor, y.0.vapor_mass))
        / (y.0.pressurant_mass + y.0.vapor_mass);
      let brought = flows.pressurant.mass_flow
        * flows.pressurant.specific_enthalpy
        - flows.vent_outflow * vented
        - flows.liquid_outflow * tank.liquid().specific_enthalpy()
        - y.0.liquid_mass / tank.liquid().density() * rates.pressure_rate;
      Balance(rates.state, [brought])
    };
    let step = duration / steps as f64;
    let mut y = Balance(start, [0.0]);
    for _ in 0..steps
    {
      y = runge_kutta_4_step_state(&rates, 0.0, &y, step);
    }
    (y.0, y.1[0])
  }

  fn flows(
    liquid_outflow: f64, vent_outflow: f64, species: PressurantSpecies,
    mass_flow: f64, specific_enthalpy: f64)
    -> TankFlows<f64>
  {
    TankFlows {
      liquid_outflow, vent_outflow,
      pressurant: PressurantFlow { species, mass_flow, specific_enthalpy },
    }
  }

  /// Everything at once: helium and vapor, inflow, vent, drain, a cold wall
  /// and a cold liquid. The heat transfer coefficients are invented.
  #[test]
  fn mass_and_energy_are_conserved_at_fourth_order()
  {
    let helium = CovolumeGas::helium();
    let oxygen = oxygen::<f64>().unwrap();
    let tank: HeliumOverOxygen = PressurizedTank::new(
      shape(),
      StoredLiquid::of(&oxygen, 90.0, 3.0e5).unwrap(),
      UllageHeatTransfer::new(30.0, 40.0, 200.0, 1.0e4).unwrap(),
      &helium, &oxygen);
    let start = tank.initial_state(9.0e4, 200.0, 3.0e5, 1.0e5).unwrap();
    let hot = helium.state_at_pressure(350.0, 3.0e5).unwrap();
    let flows = flows(
      900.0, 0.03, PressurantSpecies::Foreign, 0.5, hot.specific_enthalpy);
    let energy = |state: &TankState<f64>|
      tank.energy(state, &tank.condition(state).unwrap());
    let defect = |steps: usize|
    {
      let (end, brought) = integrate(&tank, start, &flows, 60.0, steps);
      // mass is linear in the rates, so it closes to round-off
      let mass = |state: &TankState<f64>|
        state.pressurant_mass + state.vapor_mass + state.liquid_mass;
      let supplied = (0.5 - 0.03 - 900.0) * 60.0;
      assert!(
        (mass(&end) - mass(&start) - supplied).abs() < 1.0e-9 * mass(&start));
      assert!(end.vapor_mass != start.vapor_mass);
      energy(&end) - energy(&start) - brought
    };
    let exchanged = {
      let (end, _) = integrate(&tank, start, &flows, 60.0, 40);
      end.wall_excess_energy + end.liquid_excess_energy
    };
    let coarse = defect(20);
    let fine = defect(40);
    let order = (coarse / fine).abs().log2();
    assert!(fine.abs() < 1.0e-6 * exchanged, "{fine} of {exchanged}");
    assert!(order > 3.5, "{coarse} {fine} order {order}");
  }

  /// Blowdown without heat follows the isentrope of the gas,
  /// `p (V - m covolume)^gamma`, to the order of the integration.
  #[test]
  fn adiabatic_blowdown_is_isentropic()
  {
    let helium = CovolumeGas::<f64>::helium();
    let tank = PressurizedTank::new(
      shape(), StoredLiquid::new(290.0, 1000.0, 0.0).unwrap(),
      UllageHeatTransfer::none(), &helium, &NoVapor);
    let start = tank.initial_state(7.0e4, 290.0, 2.0e6, 0.0).unwrap();
    let none = flows(500.0, 0.0, PressurantSpecies::Foreign, 0.0, 0.0);
    let (end, _) = integrate(&tank, start, &none, 100.0, 200);
    let of = |state: &TankState<f64>| tank.condition(state).unwrap();
    let invariant = |state: &TankState<f64>| of(state).pressure
      * (of(state).ullage_volume - state.pressurant_mass * helium.covolume())
        .powf(helium.heat_capacity_ratio());
    assert!(of(&end).ullage_volume > 1.9 * of(&start).ullage_volume);
    assert!(relative(invariant(&end), invariant(&start)) < 1.0e-9);
  }

  /// The same for the real vapor: its entropy per mass stays.
  #[test]
  fn adiabatic_blowdown_of_real_vapor_keeps_its_entropy()
  {
    let methane = methane::<f64>().unwrap();
    let tank = PressurizedTank::new(
      shape(), StoredLiquid::of(&methane, 112.0, 5.0e5).unwrap(),
      UllageHeatTransfer::none(), &NoVapor, &methane);
    let start = tank.initial_state(2.6e4, 280.0, 5.0e5, 5.0e5).unwrap();
    let none = flows(200.0, 0.0, PressurantSpecies::PropellantVapor, 0.0, 0.0);
    let (end, _) = integrate(&tank, start, &none, 60.0, 60);
    let entropy = |state: &TankState<f64>|
    {
      let pressure = tank.condition(state).unwrap().pressure;
      methane.state(state.gas_temperature, pressure).unwrap()
        .specific_entropy
    };
    assert!(end.gas_temperature < 250.0);
    assert!((entropy(&end) - entropy(&start)).abs() < 1.0e-3);
  }

  /// A wall of large heat capacity at the temperature of the gas keeps a
  /// blowdown isothermal: `p V` is constant.
  #[test]
  fn blowdown_against_a_massive_wall_is_isothermal()
  {
    let gas = CovolumeGas::new(2077.0_f64, 3116.0, 0.0).unwrap();
    let tank = PressurizedTank::new(
      shape(), StoredLiquid::new(290.0, 1000.0, 0.0).unwrap(),
      UllageHeatTransfer::new(5.0e3, 0.0, 0.0, 1.0e9).unwrap(),
      &gas, &NoVapor);
    let start = tank.initial_state(7.0e4, 290.0, 5.0e5, 0.0).unwrap();
    let none = flows(500.0, 0.0, PressurantSpecies::Foreign, 0.0, 0.0);
    let (end, _) = integrate(&tank, start, &none, 100.0, 4000);
    let product = |state: &TankState<f64>|
    {
      let condition = tank.condition(state).unwrap();
      condition.pressure * condition.ullage_volume
    };
    assert!(relative(product(&end), product(&start)) < 1.0e-3);
  }

  #[test]
  fn pressurant_flow_gives_the_pressure_rate_that_was_asked_for()
  {
    let helium = CovolumeGas::<f64>::helium();
    let oxygen = oxygen::<f64>().unwrap();
    let tank: HeliumOverOxygen = PressurizedTank::new(
      shape(), StoredLiquid::of(&oxygen, 90.0, 3.0e5).unwrap(),
      UllageHeatTransfer::new(20.0, 20.0, 200.0, 1.0e4).unwrap(),
      &helium, &oxygen);
    let warm = oxygen.state_at_pressure(300.0, 3.0e5).unwrap();
    let hot = helium.state_at_pressure(300.0, 3.0e5).unwrap();
    for (species, enthalpy, vapor_pressure) in [
      (PressurantSpecies::Foreign, hot.specific_enthalpy, 1.0e5),
      (PressurantSpecies::PropellantVapor, warm.specific_enthalpy, 3.0e5),
      // helium into a tank that holds only vapor
      (PressurantSpecies::Foreign, hot.specific_enthalpy, 3.0e5),
    ]
    {
      let state =
        tank.initial_state(8.0e4, 150.0, 3.0e5, vapor_pressure).unwrap();
      let condition = tank.condition(&state).unwrap();
      let exchange = tank.exchange(&state, &condition).unwrap();
      for wanted in [0.0, 2.0e4]
      {
        let mut flows = flows(500.0, 0.01, species, 99.0, enthalpy);
        flows.pressurant.mass_flow = tank.pressurant_flow_for(
          &state, &condition, &exchange, &flows, wanted).unwrap();
        assert!(flows.pressurant.mass_flow > 0.0);
        let rates =
          tank.rates(&state, &condition, &exchange, &flows).unwrap();
        assert!((rates.pressure_rate - wanted).abs() < 1.0e-6);
      }
      let shut = tank.pressurant_flow_for(
        &state, &condition, &exchange,
        &flows(0.0, 0.0, species, 0.0, enthalpy), -1.0e6).unwrap();
      assert_eq!(shut, 0.0);
    }
  }

  /// The pressure rate is the derivative of the pressure along the solution.
  #[test]
  fn pressure_rate_is_the_slope_of_the_pressure()
  {
    let helium = CovolumeGas::<f64>::helium();
    let oxygen = oxygen::<f64>().unwrap();
    let tank: HeliumOverOxygen = PressurizedTank::new(
      shape(), StoredLiquid::of(&oxygen, 90.0, 3.0e5).unwrap(),
      UllageHeatTransfer::new(20.0, 20.0, 200.0, 1.0e4).unwrap(),
      &helium, &oxygen);
    let state = tank.initial_state(8.0e4, 170.0, 3.0e5, 1.2e5).unwrap();
    let flows = flows(700.0, 0.2, PressurantSpecies::Foreign, 0.3, 1.5e6);
    let condition = tank.condition(&state).unwrap();
    let exchange = tank.exchange(&state, &condition).unwrap();
    let rates = tank.rates(&state, &condition, &exchange, &flows).unwrap();
    let pressure = |time: f64|
      tank.condition(&state.add_scaled(time, &rates.state)).unwrap().pressure;
    let slope = (pressure(1.0e-3) - pressure(-1.0e-3)) / 2.0e-3;
    assert!(relative(rates.pressure_rate, slope) < 1.0e-6);
  }

  /// Cold liquid under saturated vapor of its own takes vapor out of the
  /// ullage; the same liquid at its boiling point under helium gives it.
  #[test]
  fn vapor_condenses_on_cold_liquid_and_boils_off_warm_liquid()
  {
    let helium = CovolumeGas::<f64>::helium();
    let oxygen = oxygen::<f64>().unwrap();
    let transfer = UllageHeatTransfer::new(0.0, 10.0, 300.0, 1.0e4).unwrap();
    let cold: HeliumOverOxygen = PressurizedTank::new(
      shape(), StoredLiquid::of(&oxygen, 80.0, 5.0e5).unwrap(), transfer,
      &helium, &oxygen);
    let state = cold.initial_state(8.0e4, 120.0, 5.0e5, 5.0e5).unwrap();
    let condition = cold.condition(&state).unwrap();
    let exchange = cold.exchange(&state, &condition).unwrap();
    assert!(exchange.condensation > 0.0);
    // CoolProp 8.1.0, PropsSI("T", "P", 5e5, "Q", 1, "Oxygen"): 108.8062 K
    assert!((exchange.surface_temperature - 108.8062).abs() < 1.0e-3);
    // the surface neither stores heat nor makes it
    let latent =
      exchange.surface_vapor_enthalpy - exchange.surface_liquid_enthalpy;
    assert!(relative(
      exchange.heat_to_surface + exchange.condensation * latent,
      exchange.heat_to_liquid) < 1.0e-13);

    let state = cold.initial_state(8.0e4, 120.0, 5.0e5, 1.0e4).unwrap();
    let condition = cold.condition(&state).unwrap();
    let exchange = cold.exchange(&state, &condition).unwrap();
    assert!(exchange.condensation < 0.0);
  }

  /// The film by itself: its solution by integrating the energy equation
  /// across it, and the limits of strong and of no flow.
  #[test]
  fn film_factor_is_the_solution_of_the_stagnant_film()
  {
    // dT/dy + x T = flux with T(0) = 0 reaches T(1) = 1
    for x in [-30.0_f64, -2.0, -1.0e-3, 0.0, 9.9e-3, 1.01e-2, 1.0, 40.0]
    {
      let flux = film_factor(x);
      let steps = 4000;
      let slope = |_: f64, y: &[f64; 1]| [flux - x * y[0]];
      let mut y = [0.0];
      for _ in 0..steps
      {
        y = runge_kutta_4_step_state(&slope, 0.0, &y, 1.0 / steps as f64);
      }
      assert!((y[0] - 1.0).abs() < 1.0e-9, "{x} {}", y[0]);
    }
    let oxygen = oxygen::<f64>().unwrap();
    let saturation = oxygen.saturation(5.0e5).unwrap();
    let latent = saturation.latent_heat();
    let solve = |conductance: f64, heat: f64| condensation_through_film(
      conductance, 190.0, 1.8e5, &saturation, heat).unwrap();
    for heat in [-3.0e5, -1.0, 0.0, 10.0, 1.0e3, 4.0e6]
    {
      for conductance in [0.0, 1.0e-3, 1.0, 60.0, 1.0e4]
      {
        let (flow, conducted) = solve(conductance, heat);
        let scale = heat.abs() + conductance * 190.0;
        assert!((flow * latent + conducted - heat).abs() <= 1.0e-9 * scale);
        // no less than the sensible heat of the vapor that arrives
        assert!(conducted >= flow * 1.8e5 - 1.0e-9 * scale);
        assert!(conducted >= 0.0);
      }
      let (closed, _) = solve(0.0, heat);
      let (nearly, _) = solve(1.0e-6 * (1.0 + heat.abs()) / 190.0, heat);
      assert!((closed - nearly).abs() < 1.0e-5 * (1.0 + heat.abs()) / latent);
    }
  }

  /// Where its series takes over the film factor has no step.
  #[test]
  fn film_factor_is_smooth()
  {
    for x in [FILM_SERIES_LIMIT, -FILM_SERIES_LIMIT]
    {
      let slope = (film_factor(x) - film_factor(0.999 * x)) / (0.001 * x);
      // 1/2 + x/6 at the middle, to the round-off of the closed form
      assert!((slope - 0.5 - 0.9995 * x / 6.0).abs() < 1.0e-8, "{slope}");
    }
  }

  /// Heat goes through the surface of a liquid without vapor as through a
  /// plate.
  #[test]
  fn liquid_without_vapor_only_takes_heat()
  {
    let helium = CovolumeGas::<f64>::helium();
    let tank = PressurizedTank::new(
      shape(), StoredLiquid::new(290.0, 810.0, 0.0).unwrap(),
      UllageHeatTransfer::new(10.0, 4.0, 700.0, 2.0e4).unwrap(),
      &helium, &NoVapor);
    let state = tank.initial_state(3.0e4, 350.0, 4.0e5, 0.0).unwrap();
    let condition = tank.condition(&state).unwrap();
    let exchange = tank.exchange(&state, &condition).unwrap();
    // the level is in the barrel, of 2 m radius
    let heat = 4.0 * core::f64::consts::PI * 4.0 * 60.0;
    assert!(relative(exchange.heat_to_surface, heat) < 1.0e-13);
    assert_eq!(exchange.heat_to_surface, exchange.heat_to_liquid);
    assert_eq!(exchange.condensation, 0.0);
  }

  /// Only one side of the surface conducts. A gas that does not conduct still
  /// gives up the heat of the vapor that arrives. A liquid that does not
  /// conduct evaporates, and the vapor that leaves shields it: the root of
  /// (3.10b) with q_l = 0 is `-ln(1 + superheat / latent heat)`.
  #[test]
  fn condensation_with_one_side_insulated()
  {
    let helium = CovolumeGas::<f64>::helium();
    let oxygen = oxygen::<f64>().unwrap();
    let pressure = 5.0e5;
    let exchange = |gas: f64, liquid: f64|
    {
      let tank: HeliumOverOxygen = PressurizedTank::new(
        shape(), StoredLiquid::of(&oxygen, 90.0, pressure).unwrap(),
        UllageHeatTransfer::new(0.0, gas, liquid, 1.0e4).unwrap(),
        &helium, &oxygen);
      let state =
        tank.initial_state(6.0e4, 250.0, pressure, pressure).unwrap();
      tank.exchange(&state, &tank.condition(&state).unwrap()).unwrap()
    };
    let line = PropellantVapor::saturation(&oxygen, pressure).unwrap();
    let superheat = oxygen.state_at_pressure(250.0, pressure).unwrap()
      .specific_enthalpy - line.vapor.specific_enthalpy;
    let area = core::f64::consts::PI * 4.0;

    let calm = exchange(0.0, 500.0);
    let heat = 500.0 * area * (line.temperature - 90.0);
    assert!(relative(calm.heat_to_liquid, heat) < 1.0e-10);
    assert!(relative(
      calm.condensation, heat / (line.latent_heat() + superheat)) < 1.0e-10);

    let warm = exchange(10.0, 0.0);
    assert_eq!(warm.heat_to_liquid, 0.0);
    let mean = superheat / (250.0 - line.temperature);
    let flow =
      -10.0 * area / mean * (superheat / line.latent_heat()).ln_1p();
    assert!(relative(warm.condensation, flow) < 1.0e-10);
    assert!(relative(
      warm.heat_to_surface, -flow * line.latent_heat()) < 1.0e-10);
  }

  #[test]
  fn impossible_tanks_and_states_are_refused()
  {
    assert!(UllageHeatTransfer::new(-1.0_f64, 0.0, 0.0, 1.0).is_err());
    assert!(UllageHeatTransfer::new(1.0_f64, 0.0, 0.0, 0.0).is_err());
    let oxygen = oxygen::<f64>().unwrap();
    // liquid oxygen boils at 90.2 K under one atmosphere
    assert!(StoredLiquid::of(&oxygen, 95.0, 101325.0).is_err());
    let helium = CovolumeGas::<f64>::helium();
    let tank: HeliumOverOxygen = PressurizedTank::new(
      shape(), StoredLiquid::of(&oxygen, 90.0, 3.0e5).unwrap(),
      UllageHeatTransfer::none(), &helium, &oxygen);
    let full = shape().capacity() * tank.liquid().density();
    assert_eq!(
      tank.initial_state(full * 1.01, 200.0, 3.0e5, 0.0),
      Err(FeedSystemError::NoUllage));
    assert!(tank.initial_state(1.0e4, 200.0, 3.0e5, 4.0e5).is_err());
    assert!(tank.initial_state(-1.0, 200.0, 3.0e5, 0.0).is_err());
    let mut state = tank.initial_state(1.0e4, 200.0, 3.0e5, 1.0e5).unwrap();
    state.liquid_mass = -1.0;
    assert_eq!(tank.condition(&state), Err(FeedSystemError::TankEmpty));
    state.liquid_mass = 1.0e4;
    state.pressurant_mass = 0.0;
    state.vapor_mass = 0.0;
    assert_eq!(tank.condition(&state), Err(FeedSystemError::NoUllage));
  }
}
