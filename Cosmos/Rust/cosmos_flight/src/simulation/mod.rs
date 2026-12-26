//! One flexible vehicle in flight: its parts, the loads on it, its control, and
//! the loop that advances it. The module joins the atmosphere, the
//! aerodynamics, the engines, slosh, bending and guidance; the physics of each
//! stays in its own module.
//!
//! Derivation: `documents/derivations/SixDegreeOfFreedomFlight.md`.
//! C++ twin: `Cosmos/Source/Flight/Simulation/`.

use cosmos_dynamics::attitude_control::AttitudeControlError;
use cosmos_dynamics::flexible_body::FlexibleBodyError;
use cosmos_dynamics::propellant_slosh::PropellantSloshError;

pub mod bending_moment;
pub mod control;
pub mod dispersions;
pub mod effectors;
pub mod environment;
pub mod loads;
pub mod mass_properties;
pub mod phase;
pub mod record;
pub mod section_load;
pub mod separation;
pub mod state;
pub mod step;
pub mod surface_actuator;
pub mod tank;
pub mod vehicle;
pub mod vehicle_shapes;

#[cfg(test)]
mod tests;

pub use control::{AttitudeController, EffectorSettings, FlightCommand};
pub use dispersions::{
  EngineFailure, FlightDispersions, NavigationErrors, ENGINE_FAILURE_CAPACITY,
};
pub use environment::{AltitudeGust, FlightEnvironment, TurbulenceModel};
pub use mass_properties::{mass_properties, MassProperties};
pub use phase::{fly_phase, PhaseSettings, PhaseStatus};
pub use record::{
  FlightRecorder, FlightSample, FlightSummary, NoRecorder, Peak, TimeHistory,
};
pub use section_load::{section_load, SectionMotion};
pub use separation::{separate, SeparatedPart, SeparationError};
pub use state::{FeedSelection, VehicleState, FILTER_CAPACITY};
pub use surface_actuator::SurfaceActuator;
pub use tank::{
  FlightTank, SloshCoordinates, TankKnot, TankKnotParts, TankParts,
  LEAST_SLOSH_FRACTION, TANK_KNOT_CAPACITY, TANK_PARTICLE_COUNT,
};
pub use vehicle::{
  AerodynamicParts, ControlSurface, ControlSurfaceGeometry, EndFaceInstallation,
  EngineInstallation, FlightVehicle, FlightVehicleParts, PropellantFeed,
  ReactionJets, END_FACE_CAPACITY, ENGINE_SECTION_CAPACITY,
  LOAD_STATION_CAPACITY, STRIP_CAPACITY, SURFACE_CAPACITY, TANK_CAPACITY,
};
pub use vehicle_shapes::{RigidShapes, VehicleShapes};

/// Why the parts do not make a vehicle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FlightVehicleError
{
  /// NaN or infinity in the named input.
  NotFinite(&'static str),
  /// More of the named parts than the arrays of the C++ twin hold.
  TooMany(&'static str),
  /// Fewer than two knots, or more than `TANK_KNOT_CAPACITY`.
  TankKnotCount { tank: usize },
  /// Masses that do not increase, a negative one, or none in a sloshing tank.
  TankKnotsOutOfOrder { tank: usize },
  NegativeBaffleDamping { tank: usize },
  /// A slosh coordinate at or above `N`, used twice, or used by the structure.
  SloshCoordinateTaken(usize),
  /// No shapes at a station (m) where a part sits.
  ShapesUndefined(f64),
  /// A tank index that does not exist, or one tank for both propellants.
  FeedOutOfRange { engine: usize },
  NegativeExitDistance { engine: usize },
  /// An end face names an engine station where no engine is.
  NoEngineAtStation,
  /// Strips that overlap or do not run from the tail to the nose.
  StripsOutOfOrder,
  InvalidWallTemperature,
  LoadStationsOutOfOrder,
  /// Some mass lies outside the load stations.
  LoadStationsTooShort,
  InvalidSurfaceActuator,
  /// A coordinate that moves no mass, or a shape that repeats a rigid motion.
  SingularMassMatrix,
  FlexibleBody(FlexibleBodyError),
  PropellantSlosh(PropellantSloshError),
  AttitudeControl(AttitudeControlError),
}
