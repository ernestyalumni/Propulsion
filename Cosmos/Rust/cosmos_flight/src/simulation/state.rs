//! What changes during a flight. Plain data: a flight can stop after any
//! control period and go on from this.
//!
//! C++ twin: `Flight/Simulation/VehicleState.h`.

use cosmos_atmosphere::wind::DrydenState;
use cosmos_dynamics::attitude_control::{
  SecondOrderFilterState, ENGINE_CAPACITY,
};
use cosmos_dynamics::flexible_body::FlexibleState;
use cosmos_dynamics::gimbal::GimbalState;
use cosmos_numerical::field::RealField;

use super::vehicle::{
  FlightVehicle, InstalledEngine, PropellantFeed, SURFACE_CAPACITY,
  TANK_CAPACITY,
};

/// Most filters in a row on one axis of the attitude loop.
pub const FILTER_CAPACITY: usize = 3;

/// Which tanks the engines draw from in a phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeedSelection
{
  Main,
  Landing,
}

impl FeedSelection
{
  /// The tanks of one engine.
  pub fn of<T: RealField>(&self, engine: &InstalledEngine<T>) -> PropellantFeed
  {
    match self
    {
      Self::Main => engine.main_feed,
      Self::Landing => engine.landing_feed,
    }
  }
}

/// The whole state of one vehicle in flight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VehicleState<T: RealField, const N: usize>
{
  /// s, since the start of the mission.
  pub time: T,
  /// Of O, with the generalized coordinates.
  pub motion: FlexibleState<T, N>,
  /// kg, per tank.
  pub propellant: [T; TANK_CAPACITY],
  /// The engines could not get another step out of this tank.
  pub tank_is_dry: [bool; TANK_CAPACITY],
  /// Pa, per engine, without the thrust factor of a dispersed flight.
  pub chamber_pressure: [T; ENGINE_CAPACITY],
  /// Failed, for good.
  pub engine_is_lost: [bool; ENGINE_CAPACITY],
  pub gimbal: [GimbalState<T>; ENGINE_CAPACITY],
  /// rad, per flap or fin.
  pub deflection: [T; SURFACE_CAPACITY],
  /// Roll, pitch, yaw.
  pub filter_memory: [[SecondOrderFilterState<T>; FILTER_CAPACITY]; 3],
  pub filters_have_started: bool,
  pub turbulence: DrydenState<T>,
  /// Draws of the turbulence so far; zero before the first.
  pub turbulence_draws: u32,
  /// Control periods flown.
  pub control_periods: u32,
}

impl<T: RealField, const N: usize> VehicleState<T, N>
{
  /// A vehicle with its engines off and its gimbals and surfaces at zero.
  /// `propellant` in kg per tank.
  pub fn new(
    time: T,
    motion: FlexibleState<T, N>,
    propellant: [T; TANK_CAPACITY]) -> Self
  {
    let zero = T::zero();
    Self
    {
      time,
      motion,
      propellant,
      tank_is_dry: [false; TANK_CAPACITY],
      chamber_pressure: [zero; ENGINE_CAPACITY],
      engine_is_lost: [false; ENGINE_CAPACITY],
      gimbal: [GimbalState::zero(); ENGINE_CAPACITY],
      deflection: [zero; SURFACE_CAPACITY],
      filter_memory: [[SecondOrderFilterState
        { band_memory: zero, low_memory: zero }; FILTER_CAPACITY]; 3],
      filters_have_started: false,
      turbulence: DrydenState::stationary(&[zero; 6]),
      turbulence_draws: 0,
      control_periods: 0,
    }
  }

  /// Whether an engine has neither failed nor run its tanks dry.
  pub fn engine_can_run(
    &self,
    vehicle: &FlightVehicle<T, N>,
    feed: FeedSelection,
    engine: usize) -> bool
  {
    let tanks = feed.of(&vehicle.engines[engine]);
    !self.engine_is_lost[engine] && !self.tank_is_dry[tanks.oxidizer_tank]
      && !self.tank_is_dry[tanks.fuel_tank]
  }
}
