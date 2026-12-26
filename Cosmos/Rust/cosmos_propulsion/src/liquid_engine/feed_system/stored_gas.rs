//! Pressurant in a bottle: how it cools as it leaves, and how large the
//! bottle has to be.
//!
//! Derivation: `documents/derivations/PropellantFeedSystem.md` section 4. C++
//! twin: `FeedSystem/StoredGas.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::ode::runge_kutta::state_vector::StateVector;

use super::ullage_gas::{GasState, UllageGas};
use super::{not_negative, positive, FeedSystemError};

/// A rigid bottle that takes up heat from surroundings of one temperature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasBottle<T>
{
  volume: T,
  heat_conductance: T,
  surroundings_temperature: T,
}

/// What is in the bottle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BottleState<T>
{
  /// kg
  pub mass: T,
  /// K
  pub temperature: T,
}

impl<T: RealField> StateVector<T> for BottleState<T>
{
  fn add_scaled(&self, factor: T, direction: &Self) -> Self
  {
    Self {
      mass: self.mass + factor * direction.mass,
      temperature: self.temperature + factor * direction.temperature,
    }
  }
}

impl<T: RealField> GasBottle<T>
{
  /// Volume in m^3, conductance from the surroundings to the gas in W/K, zero
  /// for an adiabatic bottle, and temperature of the surroundings in K.
  pub fn new(volume: T, heat_conductance: T, surroundings_temperature: T)
    -> Result<Self, FeedSystemError<T>>
  {
    Ok(Self {
      volume: positive("bottle volume", volume)?,
      heat_conductance: not_negative("heat conductance", heat_conductance)?,
      surroundings_temperature:
        positive("surroundings temperature", surroundings_temperature)?,
    })
  }

  /// m^3
  pub fn volume(&self) -> T { self.volume }
  /// W/K
  pub fn heat_conductance(&self) -> T { self.heat_conductance }
  /// K
  pub fn surroundings_temperature(&self) -> T
  {
    self.surroundings_temperature
  }

  /// The bottle filled at a temperature, K, to a pressure, Pa.
  pub fn filled<G: UllageGas<T>>(&self, gas: &G, temperature: T, pressure: T)
    -> Result<BottleState<T>, FeedSystemError<T>>
  {
    let state = gas.state_at_pressure(temperature, pressure)?;
    Ok(BottleState { mass: state.density * self.volume, temperature })
  }

  /// The gas in the bottle. It leaves with this enthalpy, which a regulator
  /// does not change.
  pub fn gas_state<G: UllageGas<T>>(&self, gas: &G, state: &BottleState<T>)
    -> Result<GasState<T>, FeedSystemError<T>>
  {
    gas.state_at_density(state.temperature, state.mass / self.volume)
  }

  /// Rates of mass, kg/s, and temperature, K/s, while `outflow`, kg/s, leaves
  /// a bottle whose gas is in the state `gas`. Note (4.1).
  pub fn rates(
    &self, state: &BottleState<T>, gas: &GasState<T>, outflow: T)
    -> BottleState<T>
  {
    let heat = self.heat_conductance
      * (self.surroundings_temperature - state.temperature);
    let expansion =
      outflow * state.temperature * gas.thermal_pressure_coefficient;
    BottleState {
      mass: -outflow,
      temperature: (heat - expansion)
        / (state.mass * gas.isochoric_heat_capacity),
    }
  }
}

/// The bottle volume, m^3, that expels `displaced_volume`, m^3, at a constant
/// `tank_pressure`, for a perfect gas and pressures in Pa. Note (4.2).
///
/// `exponent` is the heat capacity ratio when no heat reaches the gas anywhere
/// and one when everything stays at the initial temperature, Sutton Eq. 6-6.
/// The end pressure of the bottle is the tank pressure plus the drop of the
/// regulator. Humble's Eqs. 5.86 to 5.88 let all the gas expand isentropically
/// and give 2.4 times the adiabatic volume in his example.
pub fn stored_gas_volume<T: RealField>(
  initial_pressure: T,
  end_pressure: T,
  tank_pressure: T,
  displaced_volume: T,
  exponent: T)
  -> Result<T, FeedSystemError<T>>
{
  positive("tank pressure", tank_pressure)?;
  positive("displaced volume", displaced_volume)?;
  if !(end_pressure >= tank_pressure)
  {
    return Err(FeedSystemError::InvalidArgument {
      name: "end pressure", value: end_pressure });
  }
  if !(initial_pressure > end_pressure) || !initial_pressure.is_finite()
  {
    return Err(FeedSystemError::InvalidArgument {
      name: "initial pressure", value: initial_pressure });
  }
  if !(exponent >= T::one()) || !exponent.is_finite()
  {
    return Err(FeedSystemError::InvalidArgument {
      name: "exponent", value: exponent });
  }
  Ok(exponent * tank_pressure * displaced_volume
    / (initial_pressure - end_pressure))
}

#[cfg(test)]
mod tests
{
  use super::super::ullage_gas::CovolumeGas;
  use super::*;
  use cosmos_numerical::ode::runge_kutta::state_vector::
    runge_kutta_4_step_state;

  fn relative(value: f64, reference: f64) -> f64
  {
    (value - reference).abs() / reference.abs()
  }

  /// Let out half of the gas in `time` seconds.
  fn half_empty(
    gas: &CovolumeGas<f64>, bottle: &GasBottle<f64>, time: f64)
    -> (BottleState<f64>, BottleState<f64>)
  {
    let start = bottle.filled(gas, 300.0, 3.0e7).unwrap();
    let outflow = 0.5 * start.mass / time;
    let rates = |_: f64, state: &BottleState<f64>|
      bottle.rates(state, &bottle.gas_state(gas, state).unwrap(), outflow);
    let steps = 400;
    let mut state = start;
    for _ in 0..steps
    {
      state =
        runge_kutta_4_step_state(&rates, 0.0, &state, time / steps as f64);
    }
    (start, state)
  }

  /// The gas that stays expands isentropically:
  /// `T (1/rho - covolume)^(gamma - 1)` is constant.
  #[test]
  fn gas_left_in_an_adiabatic_bottle_keeps_its_entropy()
  {
    let gas = CovolumeGas::helium();
    let bottle = GasBottle::new(0.4_f64, 0.0, 300.0).unwrap();
    let (start, end) = half_empty(&gas, &bottle, 10.0);
    let invariant = |state: &BottleState<f64>| state.temperature
      * (0.4 / state.mass - gas.covolume())
        .powf(gas.heat_capacity_ratio() - 1.0);
    assert!(relative(invariant(&end), invariant(&start)) < 1.0e-10);
    assert!(end.temperature < 200.0);
  }

  #[test]
  fn a_well_heated_bottle_stays_warm()
  {
    let gas = CovolumeGas::helium();
    let bottle = GasBottle::new(0.4_f64, 1.0e6, 300.0).unwrap();
    // slow enough for the heat, with steps short enough for the conductance
    let (_, end) = half_empty(&gas, &bottle, 10.0);
    assert!((end.temperature - 300.0).abs() < 1.0);
  }

  /// Sutton Example 6-2, isothermal: 0.180 m^3 at 3.4 MPa from 14 MPa takes
  /// 0.0577 m^3, for any gas.
  #[test]
  fn isothermal_volume_of_suttons_example()
  {
    let volume =
      stored_gas_volume(14.0e6_f64, 3.4e6, 3.4e6, 0.180, 1.0).unwrap();
    assert!((volume - 0.0577).abs() < 1.0e-4);
  }

  /// Conservation of energy for bottle and tank together, a perfect gas and
  /// no heat: what the gas in the bottle lost is what the gas in the tank has
  /// plus the work on the liquid.
  #[test]
  fn adiabatic_volume_closes_the_energy_balance()
  {
    let (initial, end, tank, displaced) = (21.0e6_f64, 1.5e6, 0.94e6, 5.9);
    let ratio = 5.0 / 3.0;
    let volume =
      stored_gas_volume(initial, end, tank, displaced, ratio).unwrap();
    let lost = volume * (initial - end) / (ratio - 1.0);
    let gained = tank * displaced / (ratio - 1.0) + tank * displaced;
    assert!(relative(lost, gained) < 1.0e-14);
  }

  #[test]
  fn impossible_bottles_are_refused()
  {
    assert!(GasBottle::new(0.0_f64, 0.0, 300.0).is_err());
    assert!(GasBottle::new(1.0_f64, -1.0, 300.0).is_err());
    assert!(GasBottle::new(1.0_f64, 0.0, f64::NAN).is_err());
    let volume = |initial, end, exponent|
      stored_gas_volume(initial, end, 1.0e6_f64, 1.0, exponent);
    assert!(volume(1.0e7, 0.9e6, 1.4).is_err());
    assert!(volume(1.0e6, 1.0e6, 1.4).is_err());
    assert!(volume(1.0e7, 1.0e6, 0.9).is_err());
    assert!(volume(1.0e7, 1.0e6, 1.4).is_ok());
  }
}
