//! Starship and Super Heavy as data: geometry, masses, engines, tanks and
//! flaps, each with its source, and the flight vehicles made from them.

pub mod aerodynamic_shape;
pub mod annular_slosh;
pub mod data;
pub mod linear_stability;
pub mod mass_model;
pub mod outline;
pub mod raptor;
pub mod structure;
pub mod tanks;
pub mod vehicle;

#[cfg(test)]
mod golden_tests;
#[cfg(test)]
mod tests;

use cosmos_aerodynamics::AerodynamicsError;
use cosmos_dynamics::attitude_control::AttitudeControlError;
use cosmos_dynamics::flexible_body::FlexibleBodyError;
use cosmos_dynamics::gimbal::GimbalError;
use cosmos_dynamics::propellant_slosh::PropellantSloshError;
use cosmos_dynamics::structural_modes::StructuralModesError;
use cosmos_propulsion::liquid_engine::flight_engine::FlightEngineError;

use crate::simulation::FlightVehicleError;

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
  /// The eigenvalues of the slosh wave were not found.
  NoSloshMode,
  /// Engines, domes and the like weigh more than the stage they belong to.
  PartsHeavierThanStage,
  /// No shapes at the station (m) of some part.
  ShapesUndefined(f64),
  /// A vehicle without any wall.
  NoWalls,
  /// Fewer or more tanks than the vehicle has, no thrust that turns, drag
  /// above thrust, or an airspeed that is not positive.
  InvalidLoading,
  /// The frequencies of the vehicle in its shapes were not found.
  NoModes,
  Structure(StructuralModesError),
  FlexibleBody(FlexibleBodyError),
  Aerodynamics(AerodynamicsError),
  Gimbal(GimbalError),
  Control(AttitudeControlError),
  Vehicle(FlightVehicleError),
}
