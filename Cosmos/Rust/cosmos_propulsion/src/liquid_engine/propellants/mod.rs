//! Thermodynamic and transport properties of liquid propellants.
//!
//! Oxygen, methane, parahydrogen and RP-1, from the triple point to hot coolant
//! and to 800 bar and beyond. Every equilibrium property of a fluid is a
//! derivative of one potential, so that pressure, enthalpy, entropy, heat
//! capacity and sound speed agree with each other exactly.
//!
//! Derivation: `documents/derivations/CryogenicPropellantProperties.md`. C++
//! twin: `Cosmos/Source/Propulsion/LiquidRocketEngine/Propellants/`.
//!
//! `substances` has the fluids. The functions without "cubic" in the name use
//! the published reference equations and are the ones to calculate an engine
//! with. The cubic is a light model for gases; section 13 of the note says how
//! wrong it is, and where.
//!
//! Units are SI, pressures absolute, energies per kilogram. The enthalpy of
//! oxygen, methane and hydrogen is zero for the ideal gas at 298.15 K, so
//! adding the heat of formation gives the enthalpy that a combustion
//! calculation needs. For RP-1 the zero is the liquid at 298.15 K.

use cosmos_numerical::field::RealField;
use cosmos_numerical::root_finding::bracketed::{brent_root, BracketedRootError};

pub mod compressed_liquid;
pub mod fluid_state;
pub mod helmholtz_fluid;
pub mod ideal_gas;
pub mod melting_line;
pub mod peng_robinson;
pub mod process;
pub mod residual_helmholtz;
pub mod substances;
pub mod transport;

#[cfg(test)]
mod comparison_tests;
#[cfg(test)]
mod golden_tests;
#[cfg(test)]
mod identity_tests;

pub use fluid_state::{
  EquilibriumState, FluidState, Phase, Saturation, TransportProperties};

/// Why there is no answer. Temperatures in K, pressures in Pa.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PropellantError<T>
{
  /// A constant given to a constructor is outside its domain.
  InvalidConstant { name: &'static str, value: T },
  /// An argument is NaN, infinite or outside its domain.
  InvalidArgument { name: &'static str, value: T },
  TemperatureOutOfRange { temperature: T, lowest: T, highest: T },
  PressureOutOfRange { pressure: T, highest: T },
  /// The pressure is above the melting pressure at this temperature.
  Solid { temperature: T, pressure: T, melting_pressure: T },
  /// Below the critical pressure and so close to the critical temperature that
  /// the two phases cannot be told apart.
  NearCriticalPoint { temperature: T, pressure: T },
  /// RP-1 is modeled as a liquid only, and this state would boil.
  BelowVaporPressure { pressure: T, vapor_pressure: T },
  /// No state at this pressure has the enthalpy, in J/kg, or the entropy, in
  /// J/(kg K), that was asked for; `lowest` and `highest` can be reached.
  OutOfReach { target: T, lowest: T, highest: T },
  WrongPhase { expected: Phase, found: Phase },
  /// One phase was asked for and there are two.
  TwoPhase { vapor_quality: T },
  DidNotConverge,
}

/// What tanks, pumps, channels and injectors ask of a propellant.
///
/// Temperature in K, pressure in Pa absolute, enthalpy in J/kg, entropy in
/// J/(kg K).
pub trait Propellant<T: RealField>
{
  /// The stable state at a temperature and a pressure (note 7).
  fn state(&self, temperature: T, pressure: T)
    -> Result<FluidState<T>, PropellantError<T>>;

  /// The state at an enthalpy and a pressure, for example of a coolant that
  /// has taken up heat (note 9).
  fn state_at_enthalpy(&self, specific_enthalpy: T, pressure: T)
    -> Result<EquilibriumState<T>, PropellantError<T>>;

  /// The state at an entropy and a pressure (note 9).
  fn state_at_entropy(&self, specific_entropy: T, pressure: T)
    -> Result<EquilibriumState<T>, PropellantError<T>>;

  /// The enthalpy at an entropy and a pressure, J/kg, for the end point of an
  /// ideal compression. The liquid is continued below its melting line,
  /// because this point is a number in a formula and not a state that anything
  /// passes through (note 8 and 10).
  fn isentropic_enthalpy(&self, specific_entropy: T, pressure: T)
    -> Result<T, PropellantError<T>>;

  /// The pressure at which liquid of this temperature boils, Pa.
  fn vapor_pressure(&self, temperature: T) -> Result<T, PropellantError<T>>;

  /// Viscosity and thermal conductivity of a state of this fluid (note 12).
  fn transport_properties(&self, state: &FluidState<T>)
    -> TransportProperties<T>;
}

/// Calls of the function that Brent's method may make. Chosen: twice what
/// bisection alone needs for the 53 bits of `f64` over 14 decades.
const MAXIMUM_ROOT_ITERATIONS: usize = 200;

/// Tolerance of a temperature relative to the upper end of the interval it is
/// searched in: at most 1e-9 K.
const TEMPERATURE_TOLERANCE: f64 = 1.0e-12;

/// `value` if it is positive and finite.
fn positive_constant<T: RealField>(name: &'static str, value: T)
  -> Result<T, PropellantError<T>>
{
  if !(value > T::zero()) || !value.is_finite()
  {
    return Err(PropellantError::InvalidConstant { name, value });
  }
  Ok(value)
}

/// `value` if it is finite.
fn finite_constant<T: RealField>(name: &'static str, value: T)
  -> Result<T, PropellantError<T>>
{
  if !value.is_finite()
  {
    return Err(PropellantError::InvalidConstant { name, value });
  }
  Ok(value)
}

/// The root of an increasing `function` in `[lower, upper]`. A target that
/// rounding puts just outside the interval gives the nearer end.
fn increasing_root<T, F>(
  mut function: F, lower: T, upper: T, tolerance: T)
  -> Result<T, PropellantError<T>>
where
  T: RealField,
  F: FnMut(T) -> T,
{
  match brent_root(
    &mut function, lower, upper, tolerance, MAXIMUM_ROOT_ITERATIONS)
  {
    Ok(root) => Ok(root),
    Err(BracketedRootError::NotBracketed { value_at_lower, .. }) =>
    {
      Ok(if value_at_lower > T::zero() { lower } else { upper })
    }
    Err(_) => Err(PropellantError::DidNotConverge),
  }
}

/// The temperature in `[lower, upper]` at which `value`, a property that rises
/// with temperature, equals `target`; the nearer end if it does so nowhere.
fn temperature_of<T, F>(target: T, lower: T, upper: T, mut value: F)
  -> Result<T, PropellantError<T>>
where
  T: RealField,
  F: FnMut(T) -> Result<T, PropellantError<T>>,
{
  let mut failure = None;
  let root = increasing_root(
    |temperature| match value(temperature)
    {
      Ok(found) => found - target,
      Err(error) =>
      {
        failure = Some(error);
        T::from_f64(f64::NAN)
      }
    },
    lower, upper, upper * T::from_f64(TEMPERATURE_TOLERANCE));
  match failure
  {
    Some(error) => Err(error),
    None => root,
  }
}

/// An error unless `target` lies between two values that can be reached.
fn check_reach<T: RealField>(target: T, lowest: T, highest: T)
  -> Result<(), PropellantError<T>>
{
  if !(target >= lowest) || !(target <= highest)
  {
    return Err(PropellantError::OutOfReach { target, lowest, highest });
  }
  Ok(())
}

/// An error unless the temperature is in range, and the pressure is positive
/// and not above `highest_pressure`.
fn check_range<T: RealField>(
  temperature: T, pressure: T, lowest: T, highest: T, highest_pressure: T)
  -> Result<(), PropellantError<T>>
{
  if !(temperature >= lowest) || !(temperature <= highest)
  {
    return Err(PropellantError::TemperatureOutOfRange {
      temperature, lowest, highest });
  }
  check_pressure(pressure, highest_pressure)
}

/// An error unless the pressure is positive and not above `highest`.
fn check_pressure<T: RealField>(pressure: T, highest: T)
  -> Result<(), PropellantError<T>>
{
  if !(pressure > T::zero())
  {
    return Err(PropellantError::InvalidArgument {
      name: "pressure", value: pressure });
  }
  if pressure > highest
  {
    return Err(PropellantError::PressureOutOfRange { pressure, highest });
  }
  Ok(())
}
