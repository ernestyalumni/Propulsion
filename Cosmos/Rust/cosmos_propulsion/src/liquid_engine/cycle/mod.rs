//! Steady power balance of an engine cycle, from pressure-fed to full-flow
//! staged combustion.
//!
//! An [`engine::Engine`] is a set of pumps, burners, turbines, a cooling jacket
//! and a thrust chamber joined by stations. Its state is known when the
//! mixture ratio and pressure of each turbine's gas are. Two sets of equations
//! close it:
//!
//! - [`design_balance`]: the turbine temperatures are given, and each turbine
//!   must deliver what its pumps take. Efficiencies and pressure losses go in;
//!   preburner mixture ratios, pressures, flows and specific impulse come out.
//! - [`fixed_hardware`]: the areas and wheels of a balanced engine are given,
//!   and thrust, mixture ratio and temperatures follow from the efficiencies.
//!
//! The design balance of a closed cycle has two solutions up to some chamber
//! pressure and none above it. [`highest_pressure`] finds that pressure, and
//! [`shaft_limit`] has it in closed form for constant properties.
//! [`raptor_class`] applies all of it to a methane engine with public numbers,
//! and [`flight`] turns a balanced engine into a
//! [`FlightEngine`](super::flight_engine::FlightEngine).
//!
//! Derivation: `documents/derivations/EngineCycles.md`. C++ twin:
//! `Cosmos/Source/Propulsion/LiquidRocketEngine/Cycle/`.
//!
//! SI units, absolute pressures, enthalpies with heats of formation.

use cosmos_numerical::field::RealField;
use cosmos_numerical::root_finding::newton_system::NewtonError;

use super::flight_engine::FlightEngineError;
use super::propellants::PropellantError;
use super::thermochemistry::SolutionStatus;
use super::turbopump::TurbopumpError;

pub mod components;
pub mod design_balance;
pub mod engine;
pub mod fixed_hardware;
pub mod flight;
pub mod highest_pressure;
pub mod network;
pub mod propellant_feed;
pub mod raptor_class;
pub mod shaft_limit;
pub mod turbine_gas;

#[cfg(test)]
mod balance_tests;
#[cfg(test)]
mod golden_tests;
#[cfg(test)]
mod published_engine_tests;
#[cfg(test)]
mod test_support;

/// What drives a turbine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drive
{
  /// Gas of a preburner with excess oxidizer.
  OxidizerRich,
  /// Gas of a preburner with excess fuel.
  FuelRich,
  /// Gas that leaves the engine past the thrust chamber.
  GasGenerator,
  /// Fuel heated in the cooling jacket.
  HeatedFuel,
}

/// Why there is no answer. Pressures in Pa, temperatures in K.
#[derive(Clone, Debug, PartialEq)]
pub enum CycleError<T: RealField>
{
  /// An input is NaN, infinite or outside its physical domain.
  InvalidInput { name: &'static str, value: T },
  /// A propellant has no such state: solid, two-phase, or outside its data.
  Propellant { place: &'static str, error: PropellantError<T> },
  /// The combustion gas has no such state.
  Thermochemistry { place: &'static str, status: SolutionStatus },
  /// The turbine gas is outside the range it is calculated in.
  TurbineGasTemperature { temperature: T, lowest: T, highest: T },
  /// The turbine gas is above the pressure its real-gas data are used to.
  TurbineGasPressure { pressure: T, highest: T },
  /// The inlet pressure of a turbine is not above its outlet pressure.
  NoExpansion { drive: Drive, inlet_pressure: T, outlet_pressure: T },
  /// The mixture ratio of the engine must lie between those of the burners.
  MixtureRatioNotBetweenBurners { fuel_rich: T, engine: T, oxidizer_rich: T },
  /// The burner takes more of a propellant than the engine has. What is left
  /// for the thrust chamber, over the flow of the engine.
  BurnerTakesTooMuch { oxidizer_left: T, fuel_left: T },
  /// No pressure ratio of the turbines lets them drive the pumps at this
  /// chamber pressure. `drive` is the shaft that gives out.
  PowerLimit { chamber_pressure: T, highest: T, drive: Drive },
  /// Full flow: whichever burner is taken to set the pressures behind the
  /// pumps, the balance then says that it is another one. There is no balance.
  NoConsistentDemand,
  /// The heated fuel would be above the limit of the turbine.
  TurbineTemperatureLimit { temperature: T, limit: T },
  /// Data end at `chamber_pressure`, below the power limit of the cycle.
  DataEndBelowLimit { chamber_pressure: T, cause: Box<CycleError<T>> },
  /// The operation has no meaning for this cycle.
  NotForThisCycle { operation: &'static str },
  Turbopump(TurbopumpError),
  /// No constant heat capacity ratio gives the thrust of the real expansion.
  NoConstantHeatCapacityRatio { vacuum_thrust_coefficient: T, area_ratio: T },
  FlightEngine(FlightEngineError),
  Newton(NewtonError<T>),
}

impl<T: RealField> From<TurbopumpError> for CycleError<T>
{
  fn from(error: TurbopumpError) -> Self { Self::Turbopump(error) }
}

impl<T: RealField> From<FlightEngineError> for CycleError<T>
{
  fn from(error: FlightEngineError) -> Self { Self::FlightEngine(error) }
}

impl<T: RealField> From<NewtonError<T>> for CycleError<T>
{
  fn from(error: NewtonError<T>) -> Self { Self::Newton(error) }
}

/// `value` if it is positive and finite.
fn positive<T: RealField>(name: &'static str, value: T)
  -> Result<T, CycleError<T>>
{
  if !(value > T::zero()) || !value.is_finite()
  {
    return Err(CycleError::InvalidInput { name, value });
  }
  Ok(value)
}

/// `value` if it is finite and not negative.
fn not_negative<T: RealField>(name: &'static str, value: T)
  -> Result<T, CycleError<T>>
{
  if !(value >= T::zero()) || !value.is_finite()
  {
    return Err(CycleError::InvalidInput { name, value });
  }
  Ok(value)
}

/// `value` if it lies in (0, 1].
fn fraction<T: RealField>(name: &'static str, value: T)
  -> Result<T, CycleError<T>>
{
  if !(value > T::zero()) || !(value <= T::one())
  {
    return Err(CycleError::InvalidInput { name, value });
  }
  Ok(value)
}
