//! Chemical equilibrium of combustion products and the rocket performance it
//! gives.
//!
//! Given what a kilogram of propellant brings to a chamber, its atoms and its
//! enthalpy, this module finds the composition, temperature and properties of
//! the combustion gas and expands it through an ideal nozzle:
//!
//! - [`nasa_polynomial`], [`species`]: NASA's nine-coefficient data for 26
//!   gases of C, H, O and N, with graphite and liquid water beside them;
//! - [`reactants`]: liquid oxygen, methane, hydrogen and RP-1 with their
//!   assigned enthalpies, and any warmer or pumped inlet;
//! - [`equilibrium`]: the composition of least Gibbs energy at an assigned
//!   pressure and temperature, enthalpy or entropy;
//! - [`gas_state`]: what every solver returns, and the frozen gas;
//! - [`rocket_performance`]: chamber, throat and exit, shifting or frozen;
//! - [`effective_gamma`]: the constant heat capacity ratio that gives a flight
//!   engine the same vacuum thrust;
//! - [`preburner`]: fuel-rich gas that stops short of equilibrium, between
//!   inert excess fuel and a diluted core;
//! - [`performance_map`]: one point of a map, and the loop over a map.
//!
//! Every solver works in fixed arrays, allocates nothing and reports failure by
//! a [`SolutionStatus`], so its C++ twin can run in a kernel.
//!
//! Derivation: `documents/derivations/ChemicalEquilibrium.md`. C++ twin:
//! `Cosmos/Source/Propulsion/LiquidRocketEngine/Thermochemistry/`.

pub mod effective_gamma;
pub mod equilibrium;
pub mod gas_state;
pub mod nasa_polynomial;
pub mod performance_map;
pub mod preburner;
pub mod reactants;
pub mod rocket_performance;
pub mod species;

#[cfg(test)]
mod golden_tests;
#[cfg(test)]
mod reference_tests;

/// A parameter outside its physical or mathematical domain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ThermochemistryError
{
  /// A table was asked for with no gas in it.
  NoSpecies,
  /// A count of atoms is negative or not a number.
  NegativeAtomCount,
  /// A formula has no atoms.
  NoAtoms,
  /// The enthalpy of a formula is not finite.
  NonFiniteEnthalpy,
  /// Oxidizer over fuel by mass is not positive and finite.
  NonPositiveMixtureRatio,
  /// The slice for the points is not mixture ratios times pressures long.
  MapSizeMismatch,
}

/// What a solver can say about its answer. Numbers that belong to any status
/// but `Converged` are NaN, so they cannot pass for results.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolutionStatus
{
  /// The conditions of equilibrium hold to the stated tolerance.
  Converged,
  /// The answer lies below the lowest temperature of the data.
  TemperatureBelowRange,
  /// The answer lies above the highest temperature of the data.
  TemperatureAboveRange,
  /// The iteration stopped short. Seen only where the included gases cannot
  /// hold the elements in these proportions, or only just.
  NotConverged,
  /// Not finite, not positive, not one kilogram, or an element that no
  /// included species holds.
  InvalidInput,
  /// The assigned exit pressure does not choke the nozzle.
  NotChoked,
}
