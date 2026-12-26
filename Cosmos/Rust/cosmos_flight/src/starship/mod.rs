//! Starship and Super Heavy as data: geometry, masses, engines, tanks and
//! flaps, each with its source, and the flight vehicles made from them.

pub mod data;
pub mod outline;
pub mod raptor;
pub mod tanks;

use cosmos_dynamics::propellant_slosh::PropellantSloshError;
use cosmos_propulsion::liquid_engine::flight_engine::FlightEngineError;

/// Why a vehicle could not be built from the data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StarshipError
{
  /// Thrust, specific impulse, pressure, diameter, c* or C_F of an engine that
  /// is not positive.
  NonPositiveEngineData,
  /// An efficiency above one: the published numbers contradict each other.
  EngineBetterThanIdeal,
  /// No constant heat capacity ratio gives the ideal thrust coefficient.
  NoHeatCapacityRatio,
  Engine(FlightEngineError),
  /// A nose that is not longer than wide, or a sphere wider than it.
  InvalidOutline,
  /// A share outside its range, or a negative depth or mass of a tank.
  InvalidTankData,
  /// The volumes are too small for the masses.
  PropellantDoesNotFit,
  Tank(PropellantSloshError),
}
