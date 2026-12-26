//! Tanks, pressurization, feed lines, suction head and pogo.
//!
//! Derivation: `documents/derivations/PropellantFeedSystem.md`, whose section
//! and equation numbers the comments give. C++ twin:
//! `Cosmos/Source/Propulsion/LiquidRocketEngine/FeedSystem/`.
//!
//! - `tank_shape`: volume, level, free surface and wall area of a tank.
//! - `ullage_gas`, `pressurized_tank`, `stored_gas`, `expulsion`: the gas above
//!   the liquid while the tank drains, and how much of it is needed.
//! - `feed_line`: friction, inlet pressure and suction head of the pump.
//! - `line_dynamics`: pressure waves, water hammer and line frequencies.
//! - `polynomial`, `pogo`: the loop of structure, line, pump and thrust.
//!
//! Heat transfer coefficients, loss coefficients, cavitation compliance, pump
//! gain and the structural mode are inputs: no source gives them for a general
//! design. Flow is mass per time and compliance mass per pressure.

use cosmos_numerical::field::RealField;

use super::propellants::PropellantError;

pub mod expulsion;
pub mod feed_line;
pub mod line_dynamics;
pub mod pogo;
pub mod polynomial;
pub mod pressurized_tank;
pub mod stored_gas;
pub mod tank_shape;
pub mod ullage_gas;

#[cfg(test)]
mod golden_tests;

/// Why there is no answer. SI units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FeedSystemError<T>
{
  /// An argument is NaN, infinite or outside its physical domain.
  InvalidArgument { name: &'static str, value: T },
  /// Two domes that bulge into the tank, or one, are higher than the barrel,
  /// m.
  DomesDoNotFit { barrel_length: T, needed_length: T },
  /// The propellant has no such state.
  Propellant(PropellantError<T>),
  /// The vapor in the ullage is denser, kg/m^3, than saturated vapor at its
  /// temperature, K: it would condense in the bulk of the gas.
  VaporCondenses { temperature: T, density: T },
  /// Vapor was asked for above a liquid that is modeled without any.
  NoVapor,
  /// There is no gas, or no room for it, above the liquid.
  NoUllage,
  /// The liquid ran out before the end that was asked for.
  TankEmpty,
  /// The pressure, Pa, in the gas bottle is too low for the regulator.
  StoredGasExhausted { pressure: T },
  /// The pressure, Pa, at this point of the line fell to the vapor pressure:
  /// the liquid column tears, and the wave equation ends.
  ColumnSeparation { point: usize, pressure: T },
  /// The feed system oscillates by itself in a structure that does not move
  /// (cavitation surge), or is on the edge of it.
  FeedSystemUnstable,
  /// An iteration ran out.
  DidNotConverge,
}

impl<T> From<PropellantError<T>> for FeedSystemError<T>
{
  fn from(error: PropellantError<T>) -> Self
  {
    Self::Propellant(error)
  }
}

/// `value` if it is positive and finite.
fn positive<T: RealField>(name: &'static str, value: T)
  -> Result<T, FeedSystemError<T>>
{
  if !(value > T::zero()) || !value.is_finite()
  {
    return Err(FeedSystemError::InvalidArgument { name, value });
  }
  Ok(value)
}

/// `value` if it is not negative and finite.
fn not_negative<T: RealField>(name: &'static str, value: T)
  -> Result<T, FeedSystemError<T>>
{
  if !(value >= T::zero()) || !value.is_finite()
  {
    return Err(FeedSystemError::InvalidArgument { name, value });
  }
  Ok(value)
}

/// `value` if it is finite.
fn finite<T: RealField>(name: &'static str, value: T)
  -> Result<T, FeedSystemError<T>>
{
  if !value.is_finite()
  {
    return Err(FeedSystemError::InvalidArgument { name, value });
  }
  Ok(value)
}
