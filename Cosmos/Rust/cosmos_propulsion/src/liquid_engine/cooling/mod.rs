//! Regenerative, film and radiation cooling of a thrust chamber.
//!
//! Heat goes from the burnt gas through the liner into a coolant that flows in
//! rectangular channels. `cooling_jacket` marches along the chamber and returns
//! wall temperatures, heat flux and the state of the coolant; the other files
//! hold the pieces, and `radiation_cooling` the uncooled extension.
//!
//! Derivation: `documents/derivations/RegenerativeCooling.md`; section numbers
//! in the submodules refer to it. C++ twin:
//! `Cosmos/Source/Propulsion/LiquidRocketEngine/Cooling/`.
//!
//! SI units, absolute pressures. A heat flux is positive into the wall on the
//! gas side and is referred to the gas-side surface.
//!
//! The gas-side coefficient is a correlation that measurements miss by tens of
//! percent; its multiplier is a required input. Not modeled: boiling,
//! deterioration and coking of the coolant, stratification of deep channels,
//! conduction along the wall (note, section 17).

use cosmos_numerical::field::RealField;

use super::propellants::PropellantError;

pub mod adiabatic_wall;
pub mod bartz;
pub mod channel_flow;
pub mod cooling_jacket;
pub mod film_cooling;
pub mod fin;
pub mod gas_radiation;
pub mod gas_side;
pub mod gas_transport;
pub mod gas_transport_data;
pub mod radiation_cooling;
pub mod wall_balance;
pub mod wall_conduction;
pub mod wall_profile;

#[cfg(test)]
mod book_tests;
#[cfg(test)]
mod golden_tests;
#[cfg(test)]
mod raptor_class_tests;
#[cfg(test)]
mod test_support;

/// Why there is no answer. SI units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CoolingError<T>
{
  /// An input is NaN, infinite or outside its domain.
  InvalidInput { name: &'static str, value: T },
  /// Two lists that have one entry per station differ in length.
  StationCountMismatch { expected: usize, found: usize },
  /// Species without transport data make up more than
  /// `gas_transport::LARGEST_UNCOVERED_MOLE_FRACTION`.
  UncoveredSpecies { mole_fraction: T },
  /// The combustion calculation did not converge.
  GasStateNotConverged,
  /// The adiabatic wall temperature is not above that of the coolant, so the
  /// wall is not heated.
  WallNotHeated { adiabatic_wall_temperature: T, bulk_temperature: T },
  /// The conductivity of the wall is not known at its own temperature, for
  /// example because the wall would melt.
  WallTemperatureOutsideData { temperature: T, lowest: T, highest: T },
  /// No wall temperature balances the heat fluxes: the coolant takes less than
  /// the gas gives just below this one and more just above it. This is the
  /// boiling point, where the properties of the coolant at the wall jump.
  HeatFluxJumps { wall_temperature: T },
  /// Below `channel_flow::LOWEST_TURBULENT_REYNOLDS_NUMBER`.
  CoolantNotTurbulent { reynolds_number: T },
  /// Friction and acceleration have used up the pressure.
  PressureExhausted { pressure: T },
  /// The coolant reached the speed of sound.
  CoolantChoked { mach_number: T },
  /// The state of the coolant does not exist in one phase, or is outside the
  /// data of the propellant.
  Propellant(PropellantError<T>),
  /// The iterations ran out. In a march this means steps so long that the
  /// temperature of the coolant swings: more stations help.
  DidNotConverge,
}

impl<T> From<PropellantError<T>> for CoolingError<T>
{
  fn from(error: PropellantError<T>) -> Self
  {
    Self::Propellant(error)
  }
}

/// `value` if it is positive and finite.
fn positive<T: RealField>(name: &'static str, value: T)
  -> Result<T, CoolingError<T>>
{
  if !(value > T::zero()) || !value.is_finite()
  {
    return Err(CoolingError::InvalidInput { name, value });
  }
  Ok(value)
}

/// `value` if it is zero or positive, and finite.
fn not_negative<T: RealField>(name: &'static str, value: T)
  -> Result<T, CoolingError<T>>
{
  if !(value >= T::zero()) || !value.is_finite()
  {
    return Err(CoolingError::InvalidInput { name, value });
  }
  Ok(value)
}

/// `value` if it lies in [0, 1].
fn fraction<T: RealField>(name: &'static str, value: T)
  -> Result<T, CoolingError<T>>
{
  if !(value >= T::zero()) || !(value <= T::one())
  {
    return Err(CoolingError::InvalidInput { name, value });
  }
  Ok(value)
}
