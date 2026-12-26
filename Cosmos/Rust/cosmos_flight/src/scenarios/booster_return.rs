//! Super Heavy after staging, in two separate segments: the flip on gimballed
//! engines, and the fall on grid fins with the landing burn to the catch
//! arms. The flight between the two is not modelled.
//!
//! A scenario adds no physics. It is a starting state, a sequence of
//! `fly_phase` calls with their laws and end conditions, and the numbers that
//! show whether the result makes sense.
//!
//! Derivation: `documents/derivations/BoosterReturnFlight.md`.
//! C++ twin: `Cosmos/Source/Flight/Scenarios/BoosterReturn.h`.
//!
//! Not here, in any form: a prediction of where an unpowered vehicle comes
//! down, and steering that moves that point. The fall holds the angle of
//! attack at zero and is not steered.

use cosmos_aerodynamics::axial_force::EngineExhaust;
use cosmos_aerodynamics::environment::AerodynamicEnvironment;
use cosmos_atmosphere::planet::{
  east_north_up, position_from_geodetic, surface_frame_velocity,
  GeodeticPosition,
};
use cosmos_atmosphere::planetary_atmosphere::AtmosphereState;
use cosmos_dynamics::attitude_control::{AttitudeCommand, ENGINE_CAPACITY};
use cosmos_dynamics::flexible_body::FlexibleState;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, conjugate, cross, dot, hamilton_product, matrix_vector_product, norm,
  normalized_quaternion, quaternion_from_axis_angle, rotation_matrix, scale,
  subtract, transpose_vector_product, zero_vector, Quaternion, Vector3,
};
use cosmos_numerical::random::RandomStream;

use crate::guidance::ascent::EigenaxisSlew;
use crate::guidance::attitude_reference::attitude_from_nose;
use crate::guidance::descent::crossflow_drag::CrossflowDrag;
use crate::guidance::descent::entry_corridor::{
  heat_flux_coefficient, stagnation_point_heat_flux,
  AIR_HEAT_TRANSFER_COEFFICIENT,
};
use crate::guidance::descent::landing_burn::{
  landing_ignition, predict_landing_burn, LandingBurn,
};
use crate::guidance::descent::landing_guidance::{
  landing_guidance, LandingGuidance, LandingMemory,
};
use crate::guidance::descent::landing_site::{relative_state, LandingSite};
use crate::guidance::navigation_state::NavigationState;
use crate::simulation::loads::{
  aerodynamic_loads, center_of_mass, AerodynamicFactors, NoLoadItems,
};
use crate::simulation::{
  fly_phase, mass_properties, AttitudeController, EffectorSettings,
  FeedSelection, FlightCommand, FlightDispersions, FlightEnvironment,
  FlightRecorder, FlightSummary, FlightVehicle, PhaseSettings, PhaseStatus,
  VehicleState, ENGINE_SECTION_CAPACITY, SURFACE_CAPACITY, TANK_CAPACITY,
};
use crate::starship::data::ControlData;
use crate::starship::linear_stability::attitude_controller;

/// The channel of the random stream that draws the starting states. A choice;
/// it only has to differ from [`TURBULENCE_CHANNEL`].
pub const START_CHANNEL: u32 = 0x0B00;
/// The channel that the turbulence of a dispersed flight draws from.
pub const TURBULENCE_CHANNEL: u32 = 0x0B01;
/// The trajectory numbers of the two segments are offset by this, so that the
/// flip and the landing of one copy do not share their draws.
pub const LANDING_TRAJECTORY_OFFSET: u32 = 1 << 20;
/// A drawn number counts no further than this many standard deviations from
/// its mean. A choice: a factor on a mass or a density stays positive for any
/// deviation below a third.
pub const LARGEST_DEVIATION: f64 = 3.0;
/// Slope of the liquid surface, lateral over axial acceleration, up to which
/// the slosh model holds: `PropellantSlosh.md`, section 13.
pub const LARGEST_SLOSH_SLOPE: f64 = 0.25;

/// Why a configuration cannot be flown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoosterReturnError
{
  /// The named number must be finite and positive.
  NotPositive(&'static str),
  /// The named number must be finite and not negative.
  Negative(&'static str),
  /// The named number is not finite or outside the range its name allows.
  OutOfRange(&'static str),
  /// More engines asked for than the vehicle has, none, engines that do not
  /// turn, or a second set that is not part of the first.
  Engines,
  /// A tank holds less than its first knot or more than its last.
  Propellant,
  /// The controller cannot be made from the gains.
  Controller,
  /// The landing law refuses its parameters. Names the one.
  LandingLaw(&'static str),
  /// The vehicle has no outer surface where the scenario needs one.
  NoAerodynamics,
}

fn positive<T: RealField>(
  value: T,
  name: &'static str) -> Result<T, BoosterReturnError>
{
  if value > T::zero() && value.is_finite()
  {
    Ok(value)
  }
  else
  {
    Err(BoosterReturnError::NotPositive(name))
  }
}

fn not_negative<T: RealField>(
  value: T,
  name: &'static str) -> Result<T, BoosterReturnError>
{
  if value >= T::zero() && value.is_finite()
  {
    Ok(value)
  }
  else
  {
    Err(BoosterReturnError::Negative(name))
  }
}

fn finite<T: RealField>(
  values: &[T],
  name: &'static str) -> Result<(), BoosterReturnError>
{
  if values.iter().all(|x| x.is_finite())
  {
    Ok(())
  }
  else
  {
    Err(BoosterReturnError::OutOfRange(name))
  }
}

/// The attitude loop of one segment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SegmentControl<T>
{
  /// Gains and low-pass filter, `StarshipConfiguration.md`, section 10.4.
  pub gains: ControlData<T>,
  /// s, between two commands.
  pub control_period: T,
  /// Runge-Kutta steps in one control period. The step must stay below 2.8
  /// over the highest angular frequency of the vehicle.
  pub steps_per_period: usize,
  /// rad/s, the most that the attitude error may ask for.
  pub largest_angular_velocity: T,
  /// rad/s^2, the most that the loop may ask for.
  pub largest_angular_acceleration: T,
}

impl<T: RealField> SegmentControl<T>
{
  fn controller(&self) -> Result<AttitudeController<T>, BoosterReturnError>
  {
    positive(self.control_period, "control_period")?;
    if self.steps_per_period == 0
    {
      return Err(BoosterReturnError::NotPositive("steps_per_period"));
    }
    let rate = positive(
      self.largest_angular_velocity, "largest_angular_velocity")?;
    let acceleration = positive(
      self.largest_angular_acceleration, "largest_angular_acceleration")?;
    attitude_controller(
      &self.gains, self.control_period, [rate; 3], [acceleration; 3])
      .map_err(|_| BoosterReturnError::Controller)
  }
}

/// Standard deviations of what differs between the copies of one segment.
/// Every number is drawn from a normal distribution cut off at
/// [`LARGEST_DEVIATION`]. All zero is the nominal flight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StartDispersions<T>
{
  /// m, east, north, up, of the centre of mass.
  pub position: Vector3<T>,
  /// m/s, east, north, up, relative to the ground.
  pub velocity: Vector3<T>,
  /// rad, about each body axis.
  pub attitude: T,
  /// rad/s, about each body axis.
  pub angular_velocity: T,
  /// m, of each slosh coordinate.
  pub slosh_displacement: T,
  /// Of the factor on the density of the air.
  pub density: T,
  /// Of the factor on the mean wind.
  pub wind: T,
  /// Of the factor on the thrust.
  pub thrust: T,
  /// Of the factor on the specific impulse.
  pub specific_impulse: T,
  /// Of the factor on the dry mass.
  pub dry_mass: T,
  /// Of the factor on every aerodynamic force.
  pub aerodynamic_force: T,
  /// Of the factor on the crossflow drag.
  pub crossflow_drag: T,
  /// Of the factor on the propellant above what the engines cannot use.
  pub propellant: T,
  /// Turbulence blows, if the environment has a model of it.
  pub turbulence: bool,
}

impl<T: RealField> StartDispersions<T>
{
  /// The nominal flight.
  pub fn none() -> Self
  {
    let zero = T::zero();
    Self
    {
      position: zero_vector(),
      velocity: zero_vector(),
      attitude: zero,
      angular_velocity: zero,
      slosh_displacement: zero,
      density: zero,
      wind: zero,
      thrust: zero,
      specific_impulse: zero,
      dry_mass: zero,
      aerodynamic_force: zero,
      crossflow_drag: zero,
      propellant: zero,
      turbulence: false,
    }
  }

  fn check(&self) -> Result<(), BoosterReturnError>
  {
    let third = T::one() / T::from_f64(LARGEST_DEVIATION);
    let all = [self.position[0], self.position[1], self.position[2],
      self.velocity[0], self.velocity[1], self.velocity[2], self.attitude,
      self.angular_velocity, self.slosh_displacement];
    let factors = [self.density, self.wind, self.thrust,
      self.specific_impulse, self.dry_mass, self.aerodynamic_force,
      self.crossflow_drag, self.propellant];
    if all.iter().all(|x| *x >= T::zero() && x.is_finite())
      && factors.iter().all(|x| *x >= T::zero() && *x < third)
    {
      Ok(())
    }
    else
    {
      Err(BoosterReturnError::OutOfRange("dispersions"))
    }
  }
}

/// What one copy drew: deviations from the nominal start and the factors of
/// the simulation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StartDraw<T>
{
  /// m, east, north, up.
  pub position: Vector3<T>,
  /// m/s, east, north, up.
  pub velocity: Vector3<T>,
  /// rad, a small rotation about body axes.
  pub attitude: Vector3<T>,
  /// rad/s, body components.
  pub angular_velocity: Vector3<T>,
  /// m, for the first four slosh coordinates of the vehicle.
  pub slosh_displacement: [T; 4],
  /// Factor on the usable propellant of every tank.
  pub propellant: T,
  pub flight: FlightDispersions<T>,
}

impl<T: RealField> StartDraw<T>
{
  /// The nominal copy.
  pub fn nominal() -> Self
  {
    Self
    {
      position: zero_vector(),
      velocity: zero_vector(),
      attitude: zero_vector(),
      angular_velocity: zero_vector(),
      slosh_displacement: [T::zero(); 4],
      propellant: T::one(),
      flight: FlightDispersions::none(),
    }
  }

  /// The copy `trajectory` of the campaign `seed`. Number `k` of the draw is
  /// element `k mod 4` of block `k / 4` at step 0 of the stream with
  /// [`START_CHANNEL`], in this order: position (3), velocity (3), attitude
  /// (3), angular velocity (3), slosh (4), then the factors on density, wind,
  /// thrust, specific impulse, dry mass, aerodynamic force, crossflow drag and
  /// propellant.
  pub fn sample(
    dispersions: &StartDispersions<T>,
    seed: u64,
    trajectory: u32) -> Self
  {
    let stream = RandomStream { seed, trajectory, channel: START_CHANNEL };
    let bound = T::from_f64(LARGEST_DEVIATION);
    let number = |k: u32| {
      let normals: [T; 4] = stream.standard_normals(0, k / 4);
      normals[(k % 4) as usize].maximum(-bound).minimum(bound)
    };
    let factor = |k: u32, deviation: T| T::one() + deviation * number(k);
    let three = |first: u32, deviation: &Vector3<T>| -> Vector3<T> {
      core::array::from_fn(|i| deviation[i] * number(first + i as u32))
    };
    let same = |deviation: T| [deviation; 3];
    Self
    {
      position: three(0, &dispersions.position),
      velocity: three(3, &dispersions.velocity),
      attitude: three(6, &same(dispersions.attitude)),
      angular_velocity: three(9, &same(dispersions.angular_velocity)),
      slosh_displacement: core::array::from_fn(|i| {
        dispersions.slosh_displacement * number(12 + i as u32)
      }),
      propellant: factor(23, dispersions.propellant),
      flight: FlightDispersions
      {
        density: factor(16, dispersions.density),
        wind: factor(17, dispersions.wind),
        thrust: factor(18, dispersions.thrust),
        specific_impulse: factor(19, dispersions.specific_impulse),
        dry_mass: factor(20, dispersions.dry_mass),
        aerodynamic_force: factor(21, dispersions.aerodynamic_force),
        crossflow_drag: factor(22, dispersions.crossflow_drag),
        turbulence: dispersions.turbulence.then_some(RandomStream
          { seed, trajectory, channel: TURBULENCE_CHANNEL }),
        ..FlightDispersions::none()
      },
    }
  }
}

/// The flip: where it begins and what it is to do.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlipConfiguration<T: RealField>
{
  /// rad and m: the centre of mass at the start.
  pub start: GeodeticPosition<T>,
  /// m/s, relative to the ground.
  pub speed: T,
  /// rad, of that velocity above the horizontal.
  pub flight_path_angle: T,
  /// rad, of that velocity clockwise from north.
  pub azimuth: T,
  /// kg, per tank of the vehicle.
  pub propellant: [T; TANK_CAPACITY],
  /// The first so many engines of the vehicle burn. All of them must turn.
  pub engine_count: usize,
  /// Of the design chamber pressure, held through the segment.
  pub throttle: T,
  /// Body components of the axis the vehicle turns about; any length.
  pub turn_axis: Vector3<T>,
  /// rad, right-handed about that axis, above zero and below a full turn.
  pub turn_angle: T,
  /// rad/s and rad/s^2, of the commanded turn.
  pub largest_rate: T,
  pub largest_angular_acceleration: T,
  /// s, after the commanded turn has ended, until the result is taken.
  pub settling_time: T,
  pub control: SegmentControl<T>,
  /// rad and rad/s: at rest in the new attitude means within these.
  pub attitude_tolerance: T,
  pub rate_tolerance: T,
}

/// What a catch tolerates. Nothing of it is public: inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CatchTolerance<T>
{
  /// m, horizontal, from the vertical of the site.
  pub position: T,
  /// m/s, downward or upward.
  pub vertical_speed: T,
  /// m/s.
  pub sideways_speed: T,
  /// rad, of the axis from the vertical.
  pub tilt: T,
  /// rad/s.
  pub angular_rate: T,
}

/// The fall and the landing burn: where they begin and how they are flown.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandingConfiguration<T: RealField>
{
  /// Where the centre of mass is to come to rest: rad, and m above the
  /// ellipsoid.
  pub site: GeodeticPosition<T>,
  /// m, east, north, up from the site, of the centre of mass at the start.
  pub start_position: Vector3<T>,
  /// m/s, east, north, up, relative to the ground.
  pub start_velocity: Vector3<T>,
  /// kg, per tank of the vehicle.
  pub propellant: [T; TANK_CAPACITY],
  /// The first so many engines light at ignition; the first
  /// `second_engine_count` of them finish.
  pub first_engine_count: usize,
  pub second_engine_count: usize,
  /// m/s, at which the burn changes to the second set.
  pub switch_speed: T,
  /// Of the design chamber pressure: what the prediction of the burn assumes.
  pub first_throttle: T,
  pub second_throttle: T,
  /// m^2, drag coefficient times area along the axis, engines off.
  pub falling_drag_area: T,
  /// m^2, the same with the first engines burning.
  pub burning_drag_area: T,
  /// m^2, across the axis.
  pub broadside_drag_area: T,
  /// m/s downward, with which the law arrives. It must be positive; the
  /// result is judged against zero.
  pub arrival_speed: T,
  /// m, above the site, at which the predicted burn is to end.
  pub ignition_margin: T,
  /// rad, rad, rad/s, s, rad: `LandingGuidance::new`.
  pub greatest_tilt: T,
  pub arrival_tilt: T,
  pub tilt_rate: T,
  pub least_time_to_go: T,
  pub alignment_angle: T,
  /// s, at which the horizontal gains of the landing law stop growing:
  /// `LandingGuidance::with_least_sideways_time`.
  pub least_sideways_time: T,
  pub control: SegmentControl<T>,
  /// s, after which the segment gives up.
  pub longest_duration: T,
  /// m, of the blunt face that meets the air, for the record of heating.
  pub nose_radius: T,
  pub tolerance: CatchTolerance<T>,
}

/// Both segments, their dispersions and the seed of a campaign.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoosterReturnConfiguration<T: RealField>
{
  pub flip: FlipConfiguration<T>,
  pub landing: LandingConfiguration<T>,
  pub flip_dispersions: StartDispersions<T>,
  pub landing_dispersions: StartDispersions<T>,
  /// One number for a whole campaign.
  pub seed: u64,
}

/// Greatest values that the summary of the simulation does not keep, taken at
/// the start of every control period.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlightMonitor<T>
{
  /// rad, of any engine from its axis.
  pub gimbal_angle: T,
  /// rad/s, of any engine.
  pub gimbal_rate: T,
  /// m, of any slosh mass from the axis of its tank.
  pub slosh_displacement: T,
  /// m, of the forward end of the structure across the body axis.
  pub tip_deflection: T,
  /// rad, of any fin from neutral.
  pub fin_deflection: T,
  /// rad, between the commanded attitude and what navigation says.
  pub attitude_error: T,
  /// rad/s.
  pub angular_rate: T,
  /// rad, between the air-relative velocity and the body axis, either way.
  pub angle_of_attack: T,
  /// W/m^2, cold wall, at a hemisphere of the nose radius: an upper bound for
  /// a flat face.
  pub heat_flux: T,
}

impl<T: RealField> FlightMonitor<T>
{
  pub fn new() -> Self
  {
    let zero = T::zero();
    Self
    {
      gimbal_angle: zero,
      gimbal_rate: zero,
      slosh_displacement: zero,
      tip_deflection: zero,
      fin_deflection: zero,
      attitude_error: zero,
      angular_rate: zero,
      angle_of_attack: zero,
      heat_flux: zero,
    }
  }
}

impl<T: RealField> Default for FlightMonitor<T>
{
  fn default() -> Self { Self::new() }
}

/// The angle of the rotation between two attitudes, rad, 0 to pi.
pub fn angle_between<T: RealField>(
  a: &Quaternion<T>,
  b: &Quaternion<T>) -> T
{
  let turn = hamilton_product(
    &conjugate(&normalized_quaternion(a)), &normalized_quaternion(b));
  let sine = norm(&[turn[1], turn[2], turn[3]]);
  T::from_f64(2.0) * sine.arctangent_2(turn[0].absolute_value())
}

/// The flip in flight. Plain data: a flight can stop after any control period
/// and go on from this.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlipFlight<T: RealField, const N: usize>
{
  pub phase: FlipPhase,
  pub state: VehicleState<T, N>,
  pub dispersions: FlightDispersions<T>,
  /// The commanded turn.
  pub slew: EigenaxisSlew<T>,
  pub monitor: FlightMonitor<T>,
  pub summary: FlightSummary<T>,
  /// Of the last call.
  pub status: PhaseStatus,
  /// m/s, of the centre of mass at the start, inertial components.
  pub start_velocity: Vector3<T>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlipPhase
{
  /// The command turns.
  Turning,
  /// The command holds the new attitude.
  Settling,
  Done,
}

/// What the flip came to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlipResult<T: RealField>
{
  /// At rest in the new attitude within the tolerances, and flown to the end.
  pub success: bool,
  pub status: PhaseStatus,
  /// s, of the whole segment.
  pub duration: T,
  /// rad, between the body and the new attitude.
  pub attitude_error: T,
  /// rad/s.
  pub angular_rate: T,
  /// m, of the slosh masses at the end.
  pub slosh_displacement: T,
  /// Share of the gimbal range and of the gimbal rate that was never used.
  pub gimbal_angle_margin: T,
  pub gimbal_rate_margin: T,
  /// m/s, change of the velocity of the centre of mass, gravity included.
  pub velocity_change: T,
  /// kg.
  pub propellant_used: T,
  pub monitor: FlightMonitor<T>,
  pub summary: FlightSummary<T>,
}

/// The vehicle at an event.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EventState<T>
{
  /// s.
  pub time: T,
  /// m, above the site.
  pub height: T,
  /// m/s, downward.
  pub descent_speed: T,
  pub mach: T,
  /// Pa.
  pub dynamic_pressure: T,
  /// kg.
  pub mass: T,
}

/// What the laws of the landing segment remember.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandingLawMemory<T: RealField>
{
  pub landing: LandingMemory<T>,
  pub monitor: FlightMonitor<T>,
  /// Inertial direction that the body's z axis keeps as close to as the nose
  /// allows, during the fall.
  pub roll_reference: Vector3<T>,
  pub ignition: Option<EventState<T>>,
  pub switch: Option<EventState<T>>,
  /// m, the farthest that the law announced it would miss the site by.
  pub announced_miss: T,
  /// Control periods in which the demand was beyond the engines or the tilt.
  pub periods_below_least_thrust: u32,
  pub periods_above_greatest_thrust: u32,
  pub periods_beyond_tilt: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LandingPhase
{
  /// Engines off, fins hold the angle of attack at zero.
  Falling,
  /// The landing law.
  Burning,
  Done,
}

/// The fall and the burn in flight. Plain data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandingFlight<T: RealField, const N: usize>
{
  pub phase: LandingPhase,
  pub state: VehicleState<T, N>,
  pub dispersions: FlightDispersions<T>,
  pub memory: LandingLawMemory<T>,
  pub summary: FlightSummary<T>,
  /// Of the last call.
  pub status: PhaseStatus,
}

/// What the landing came to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandingResult<T: RealField>
{
  /// Flown to the catch height with engines burning, and within every
  /// tolerance there.
  pub success: bool,
  pub status: PhaseStatus,
  /// The engines were cut off above the site.
  pub cut_off: bool,
  /// Some tank ran dry.
  pub ran_dry: bool,
  /// s, of the whole segment.
  pub duration: T,
  /// m, horizontal, from the vertical of the site.
  pub position_error: T,
  /// m, of the centre of mass above the site.
  pub height: T,
  /// m/s, downward.
  pub descent_speed: T,
  /// m/s.
  pub sideways_speed: T,
  /// rad, of the body axis from the vertical.
  pub tilt: T,
  /// rad/s.
  pub angular_rate: T,
  /// kg, that the engines could still use.
  pub propellant_left: T,
  /// kg.
  pub propellant_used: T,
  pub ignition: Option<EventState<T>>,
  pub switch: Option<EventState<T>>,
  /// m.
  pub announced_miss: T,
  pub monitor: FlightMonitor<T>,
  pub summary: FlightSummary<T>,
}

/// The two segments, ready to fly.
#[derive(Clone, Debug)]
pub struct BoosterReturn<'a, T: RealField, const N: usize>
{
  pub vehicle: &'a FlightVehicle<T, N>,
  pub environment: FlightEnvironment<T>,
  pub configuration: BoosterReturnConfiguration<T>,
  flip_settings: PhaseSettings<T>,
  fall_settings: PhaseSettings<T>,
  burn_settings: PhaseSettings<T>,
  burn: LandingBurn<T>,
  guidance: LandingGuidance<T>,
  site: LandingSite<T>,
  heat_coefficient: T,
}

/// Throttles with the first `count` engines at `throttle`.
fn throttles<T: RealField>(count: usize, throttle: T) -> [T; ENGINE_CAPACITY]
{
  core::array::from_fn(|i| if i < count { throttle } else { T::zero() })
}

/// `q (1, theta / 2)`, normalized: turned further by a small rotation about
/// body axes, rad.
fn turned<T: RealField>(
  quaternion: &Quaternion<T>,
  rotation: &Vector3<T>) -> Quaternion<T>
{
  let half = T::from_f64(0.5);
  normalized_quaternion(&hamilton_product(
    quaternion,
    &[T::one(), half * rotation[0], half * rotation[1], half * rotation[2]]))
}

/// Drag coefficient times area of a vehicle that moves tail first along its
/// axis, m^2, by its own aerodynamic model: the axial force over the dynamic
/// pressure. `air` is the state of the air, `speed` in m/s, and `thrust` in N
/// with `exit_area` in m^2 those of the engines that fire through the base;
/// zero for none. None for a vehicle without an outer surface, or thrust or
/// area that are negative.
pub fn tail_first_drag_area<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  air: &AtmosphereState<T>,
  speed: T,
  thrust: T,
  exit_area: T) -> Option<T>
{
  let aerodynamics = vehicle.aerodynamics.as_ref()?;
  let mut environment =
    AerodynamicEnvironment::with_insulated_wall(*air, speed);
  environment.wall_temperature = environment.wall_temperature
    .minimum(aerodynamics.maximum_wall_temperature);
  let state = FlexibleState::rigid(
    zero_vector(), zero_vector(), [T::one(), T::zero(), T::zero(), T::zero()],
    zero_vector());
  let mut exhaust = [EngineExhaust::none(); ENGINE_SECTION_CAPACITY];
  if thrust > T::zero()
  {
    exhaust = [EngineExhaust::new(thrust, exit_area).ok()?;
      ENGINE_SECTION_CAPACITY];
  }
  let load = aerodynamic_loads(
    aerodynamics, &state, &[-speed, T::zero(), T::zero()], &environment,
    &[T::zero(); SURFACE_CAPACITY], &exhaust,
    &AerodynamicFactors::nominal(), &mut NoLoadItems);
  let dynamic_pressure = T::from_f64(0.5) * air.density * speed * speed;
  Some(load.force[0] / dynamic_pressure)
}

/// Drag coefficient times area of the same vehicle moving across its axis,
/// m^2.
pub fn broadside_drag_area<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  air: &AtmosphereState<T>,
  speed: T) -> Option<T>
{
  let aerodynamics = vehicle.aerodynamics.as_ref()?;
  let mut environment =
    AerodynamicEnvironment::with_insulated_wall(*air, speed);
  environment.wall_temperature = environment.wall_temperature
    .minimum(aerodynamics.maximum_wall_temperature);
  let state = FlexibleState::rigid(
    zero_vector(), zero_vector(), [T::one(), T::zero(), T::zero(), T::zero()],
    zero_vector());
  let load = aerodynamic_loads(
    aerodynamics, &state, &[T::zero(), T::zero(), speed], &environment,
    &[T::zero(); SURFACE_CAPACITY],
    &[EngineExhaust::none(); ENGINE_SECTION_CAPACITY],
    &AerodynamicFactors::nominal(), &mut NoLoadItems);
  let dynamic_pressure = T::from_f64(0.5) * air.density * speed * speed;
  Some(-load.force[2] / dynamic_pressure)
}

impl<'a, T: RealField, const N: usize> BoosterReturn<'a, T, N>
{
  /// Checks the configuration against the vehicle and prepares the phases.
  pub fn new(
    vehicle: &'a FlightVehicle<T, N>,
    environment: FlightEnvironment<T>,
    configuration: BoosterReturnConfiguration<T>)
    -> Result<Self, BoosterReturnError>
  {
    use BoosterReturnError::{Engines, LandingLaw, OutOfRange, Propellant};
    let flip = &configuration.flip;
    let landing = &configuration.landing;
    configuration.flip_dispersions.check()?;
    configuration.landing_dispersions.check()?;

    // The flip.
    finite(&[flip.start.latitude, flip.start.longitude, flip.start.altitude,
      flip.flight_path_angle, flip.azimuth], "flip.start")?;
    positive(flip.speed, "flip.speed")?;
    positive(flip.largest_rate, "flip.largest_rate")?;
    positive(
      flip.largest_angular_acceleration, "flip.largest_angular_acceleration")?;
    not_negative(flip.settling_time, "flip.settling_time")?;
    positive(flip.attitude_tolerance, "flip.attitude_tolerance")?;
    positive(flip.rate_tolerance, "flip.rate_tolerance")?;
    let full_turn = T::from_f64(2.0) * T::pi();
    if !(flip.turn_angle > T::zero() && flip.turn_angle < full_turn)
    {
      return Err(OutOfRange("flip.turn_angle"));
    }
    let axis_length = norm(&flip.turn_axis);
    if !(axis_length > T::zero() && axis_length.is_finite())
    {
      return Err(OutOfRange("flip.turn_axis"));
    }
    let turns = |count: usize| count > 0 && count <= vehicle.engines.len()
      && vehicle.engines[..count].iter()
        .all(|engine| engine.actuator.is_some());
    let in_range = |count: usize, throttle: T| {
      vehicle.engines[..count].iter().all(|installed| {
        throttle >= installed.engine.minimum_throttle
          && throttle <= installed.engine.maximum_throttle
      })
    };
    if !turns(flip.engine_count)
    {
      return Err(Engines);
    }
    if !in_range(flip.engine_count, flip.throttle)
    {
      return Err(OutOfRange("flip.throttle"));
    }
    let holds = |propellant: &[T; TANK_CAPACITY]| {
      vehicle.tanks.iter().zip(propellant).all(|(tank, &mass)| {
        mass >= tank.least_mass() && mass <= tank.greatest_mass()
      })
    };
    if !holds(&flip.propellant) || !holds(&landing.propellant)
    {
      return Err(Propellant);
    }

    // The landing.
    finite(&[landing.site.latitude, landing.site.longitude,
      landing.site.altitude], "landing.site")?;
    finite(&landing.start_position, "landing.start_position")?;
    finite(&landing.start_velocity, "landing.start_velocity")?;
    positive(landing.start_position[2], "landing.start_position")?;
    positive(landing.longest_duration, "landing.longest_duration")?;
    positive(landing.nose_radius, "landing.nose_radius")?;
    not_negative(landing.ignition_margin, "landing.ignition_margin")?;
    let tolerance = &landing.tolerance;
    positive(tolerance.position, "tolerance.position")?;
    positive(tolerance.vertical_speed, "tolerance.vertical_speed")?;
    positive(tolerance.sideways_speed, "tolerance.sideways_speed")?;
    positive(tolerance.tilt, "tolerance.tilt")?;
    positive(tolerance.angular_rate, "tolerance.angular_rate")?;
    if !turns(landing.first_engine_count)
      || landing.second_engine_count == 0
      || landing.second_engine_count > landing.first_engine_count
    {
      return Err(Engines);
    }
    let capability = |count: usize| {
      let burns: [bool; ENGINE_CAPACITY] = core::array::from_fn(|i| i < count);
      vehicle.engine_capability(&burns).ok_or(Engines)
    };
    let burn = LandingBurn::new(
      capability(landing.first_engine_count)?,
      capability(landing.second_engine_count)?,
      landing.switch_speed, landing.first_throttle, landing.second_throttle,
      T::zero(), T::zero(),
      CrossflowDrag::new(
        landing.broadside_drag_area, landing.falling_drag_area)
        .map_err(|_| LandingLaw("drag area"))?,
      landing.burning_drag_area, landing.arrival_speed)
      .map_err(|_| LandingLaw("burn"))?;
    let guidance = LandingGuidance::new(
      landing.greatest_tilt, landing.arrival_tilt, landing.tilt_rate,
      landing.least_time_to_go, landing.alignment_angle)
      .and_then(|law| {
        law.with_least_sideways_time(landing.least_sideways_time)
      })
      .map_err(|_| LandingLaw("guidance"))?;

    let neutral = [T::zero(); SURFACE_CAPACITY];
    let settings = |control: &SegmentControl<T>,
      uses_engines: bool,
      uses_surfaces: bool,
      latest_time: T| -> Result<PhaseSettings<T>, BoosterReturnError> {
      Ok(PhaseSettings
      {
        control_period: control.control_period,
        steps_per_period: control.steps_per_period,
        controller: control.controller()?,
        effectors: EffectorSettings
        {
          uses_engines,
          uses_surfaces,
          uses_jets: false,
          neutral_deflection: neutral,
          compensates_aerodynamic_torque: true,
        },
        feed: FeedSelection::Landing,
        latest_time,
      })
    };
    // The slew alone says how long the flip takes; the limit here only keeps
    // a broken flight from going on for ever.
    let flip_limit = full_turn / flip.largest_rate
      + flip.largest_rate / flip.largest_angular_acceleration
      + flip.settling_time + T::from_f64(60.0);
    Ok(Self
    {
      flip_settings: settings(&flip.control, true, false, flip_limit)?,
      fall_settings:
        settings(&landing.control, false, true, landing.longest_duration)?,
      burn_settings:
        settings(&landing.control, true, true, landing.longest_duration)?,
      burn,
      guidance,
      site: LandingSite::new(&environment.planet, &landing.site),
      heat_coefficient: heat_flux_coefficient(
        T::from_f64(AIR_HEAT_TRANSFER_COEFFICIENT)),
      vehicle,
      environment,
      configuration,
    })
  }

  /// The burn as the landing law sees it.
  pub fn landing_burn(&self) -> &LandingBurn<T> { &self.burn }

  /// The site in planet-fixed components.
  pub fn landing_site(&self) -> &LandingSite<T> { &self.site }

  /// The state of a vehicle whose centre of mass is at `position` (m) from
  /// the point `origin` of the ellipsoid and moves with `velocity` (m/s)
  /// relative to the ground, both east, north, up, at mission time zero.
  fn starting_state(
    &self,
    origin: &GeodeticPosition<T>,
    position: &Vector3<T>,
    velocity: &Vector3<T>,
    quaternion: &Quaternion<T>,
    propellant: &[T; TANK_CAPACITY],
    draw: &StartDraw<T>) -> VehicleState<T, N>
  {
    let planet = &self.environment.planet;
    let axes = east_north_up(origin);
    let place = add(
      &position_from_geodetic(planet, origin),
      &transpose_vector_product(&axes, &add(position, &draw.position)));
    let speed = add(
      &transpose_vector_product(&axes, &add(velocity, &draw.velocity)),
      &surface_frame_velocity(planet, &place));
    let mut tanks = *propellant;
    for (mass, tank) in tanks.iter_mut().zip(&self.vehicle.tanks)
    {
      let least = tank.least_mass();
      *mass = (least + draw.propellant * (*mass - least))
        .minimum(tank.greatest_mass());
    }
    let mut motion = FlexibleState::rigid(
      place, speed, turned(quaternion, &draw.attitude),
      draw.angular_velocity);
    let mut drawn = 0;
    for tank in &self.vehicle.tanks
    {
      if let (Some(slosh), true) = (&tank.slosh, drawn + 1 < 4)
      {
        motion.generalized_displacement[slosh.y] =
          draw.slosh_displacement[drawn];
        motion.generalized_displacement[slosh.z] =
          draw.slosh_displacement[drawn + 1];
        drawn += 2;
      }
    }
    // The state is that of O; the start is given for the centre of mass.
    let mass = mass_properties(self.vehicle, draw.flight.dry_mass, &tanks);
    let center = center_of_mass(
      &mass, &motion, &rotation_matrix(&motion.quaternion));
    motion.position =
      subtract(&motion.position, &subtract(&center.position, &place));
    motion.velocity =
      subtract(&motion.velocity, &subtract(&center.velocity, &speed));
    VehicleState::new(T::zero(), motion, tanks)
  }

  /// The copy `trajectory` of the flip; `None` flies the nominal one.
  pub fn start_flip(&self, trajectory: Option<u32>) -> FlipFlight<T, N>
  {
    let flip = &self.configuration.flip;
    let draw = match trajectory
    {
      Some(trajectory) => StartDraw::sample(
        &self.configuration.flip_dispersions, self.configuration.seed,
        trajectory),
      None => StartDraw::nominal(),
    };
    let (sine, cosine) =
      (flip.flight_path_angle.sine(), flip.flight_path_angle.cosine());
    let direction = [cosine * flip.azimuth.sine(),
      cosine * flip.azimuth.cosine(), sine];
    let origin = GeodeticPosition { altitude: T::zero(), ..flip.start };
    let axes = east_north_up(&origin);
    let nose = transpose_vector_product(&axes, &direction);
    // The body's z axis points down as far as the nose allows, so that a turn
    // about +y lifts the nose.
    let down = scale(&axes[2], -T::one());
    let from = attitude_from_nose(&nose, &down);
    let mut state = self.starting_state(
      &origin, &[T::zero(), T::zero(), flip.start.altitude],
      &scale(&direction, flip.speed), &from, &flip.propellant, &draw);
    // The engines of the flip have burned through staging.
    for (pressure, installed) in state.chamber_pressure.iter_mut()
      .zip(&self.vehicle.engines).take(flip.engine_count)
    {
      *pressure = flip.throttle * installed.engine.design_chamber_pressure;
    }
    let length = norm(&flip.turn_axis);
    let axis = scale(&flip.turn_axis, T::one() / length);
    let to = normalized_quaternion(&hamilton_product(
      &from, &quaternion_from_axis_angle(&axis, flip.turn_angle)));
    // Checked by `new`: the rates are positive and the attitudes are units.
    let slew = EigenaxisSlew::about(
      T::zero(), &from, &to, &axis, flip.largest_rate,
      flip.largest_angular_acceleration)
      .expect("a checked configuration makes a slew");
    let mass = mass_properties(
      self.vehicle, draw.flight.dry_mass, &state.propellant);
    let center = center_of_mass(
      &mass, &state.motion, &rotation_matrix(&state.motion.quaternion));
    FlipFlight
    {
      phase: FlipPhase::Turning,
      state,
      dispersions: draw.flight,
      slew,
      monitor: FlightMonitor::new(),
      summary: FlightSummary::new(),
      status: PhaseStatus::Paused,
      start_velocity: center.velocity,
    }
  }

  /// Takes the values of one control period into the monitor.
  fn watch(
    &self,
    navigation: &NavigationState<T>,
    state: &VehicleState<T, N>,
    command: &Quaternion<T>,
    nose_radius: T,
    monitor: &mut FlightMonitor<T>)
  {
    let zero = T::zero();
    for (gimbal, installed) in state.gimbal.iter().zip(&self.vehicle.engines)
    {
      if installed.actuator.is_some()
      {
        let angle = (gimbal.pitch * gimbal.pitch + gimbal.yaw * gimbal.yaw)
          .square_root();
        let rate = (gimbal.pitch_rate * gimbal.pitch_rate
          + gimbal.yaw_rate * gimbal.yaw_rate).square_root();
        monitor.gimbal_angle = monitor.gimbal_angle.maximum(angle);
        monitor.gimbal_rate = monitor.gimbal_rate.maximum(rate);
      }
    }
    let displacement = &state.motion.generalized_displacement;
    monitor.slosh_displacement = monitor.slosh_displacement
      .maximum(self.slosh_displacement(state));
    if let Some(tip) = self.vehicle.load_stations.last()
    {
      let (mut y, mut z) = (zero, zero);
      for i in 0..N
      {
        y = y + tip.section.lateral_y[i] * displacement[i];
        z = z + tip.section.lateral_z[i] * displacement[i];
      }
      monitor.tip_deflection =
        monitor.tip_deflection.maximum((y * y + z * z).square_root());
    }
    for deflection in &state.deflection
    {
      monitor.fin_deflection =
        monitor.fin_deflection.maximum(deflection.absolute_value());
    }
    monitor.attitude_error = monitor.attitude_error
      .maximum(angle_between(command, &navigation.quaternion));
    monitor.angular_rate =
      monitor.angular_rate.maximum(norm(&navigation.angular_velocity));
    let airspeed = norm(&navigation.air_relative_velocity);
    if airspeed > zero && navigation.dynamic_pressure > zero
    {
      let axis = matrix_vector_product(
        &rotation_matrix(&navigation.quaternion),
        &[T::one(), zero, zero]);
      let along = dot(&axis, &navigation.air_relative_velocity) / airspeed;
      let across = norm(&cross(&axis, &navigation.air_relative_velocity))
        / airspeed;
      monitor.angle_of_attack = monitor.angle_of_attack
        .maximum(across.arctangent_2(along.absolute_value()));
      let density = T::from_f64(2.0) * navigation.dynamic_pressure
        / (airspeed * airspeed);
      monitor.heat_flux = monitor.heat_flux.maximum(
        stagnation_point_heat_flux(
          self.heat_coefficient, nose_radius, density, airspeed));
    }
  }

  /// The farthest slosh mass from the axis of its tank, m.
  fn slosh_displacement(&self, state: &VehicleState<T, N>) -> T
  {
    let displacement = &state.motion.generalized_displacement;
    let mut greatest = T::zero();
    for tank in &self.vehicle.tanks
    {
      if let Some(slosh) = &tank.slosh
      {
        let (y, z) = (displacement[slosh.y], displacement[slosh.z]);
        greatest = greatest.maximum((y * y + z * z).square_root());
      }
    }
    greatest
  }

  /// Flies the flip on until it is done, something fails, or
  /// `maximum_periods` control periods are flown in this call. `Ended` means
  /// done; `Paused` means call again; anything else is a failed flight.
  pub fn fly_flip(
    &self,
    flight: &mut FlipFlight<T, N>,
    recorder: &mut impl FlightRecorder<T, N>,
    maximum_periods: usize) -> PhaseStatus
  {
    let flip = &self.configuration.flip;
    let first = flight.state.control_periods;
    let throttle = throttles(flip.engine_count, flip.throttle);
    let slew = flight.slew;
    let turn_end = slew.start_time + slew.duration;
    let segment_end = turn_end + flip.settling_time;
    let law = |navigation: &NavigationState<T>,
      state: &VehicleState<T, N>,
      monitor: &mut FlightMonitor<T>| {
      let attitude = slew.command(navigation.time);
      self.watch(
        navigation, state, &attitude.quaternion, self.configuration.landing
          .nose_radius, monitor);
      FlightCommand { attitude, throttle }
    };
    loop
    {
      let flown = (flight.state.control_periods - first) as usize;
      let end_time = match flight.phase
      {
        FlipPhase::Turning => turn_end,
        FlipPhase::Settling => segment_end,
        FlipPhase::Done =>
        {
          flight.status = PhaseStatus::Ended;
          return PhaseStatus::Ended;
        }
      };
      let status = fly_phase(
        self.vehicle, &self.environment, &self.flip_settings,
        &flight.dispersions, &mut flight.state, law,
        |navigation, _, _| navigation.time >= end_time,
        &mut flight.monitor, recorder, &mut flight.summary,
        maximum_periods.saturating_sub(flown));
      match status
      {
        PhaseStatus::Ended => flight.phase = match flight.phase
        {
          FlipPhase::Turning => FlipPhase::Settling,
          _ => FlipPhase::Done,
        },
        other =>
        {
          flight.status = other;
          return other;
        }
      }
    }
  }

  /// What the flip came to. Meaningful once [`Self::fly_flip`] has returned
  /// anything but `Paused`.
  pub fn flip_result(&self, flight: &FlipFlight<T, N>) -> FlipResult<T>
  {
    let flip = &self.configuration.flip;
    let state = &flight.state;
    let attitude_error =
      angle_between(&state.motion.quaternion, &flight.slew.to);
    let angular_rate = norm(&state.motion.angular_velocity);
    let mass = mass_properties(
      self.vehicle, flight.dispersions.dry_mass, &state.propellant);
    let center = center_of_mass(
      &mass, &state.motion, &rotation_matrix(&state.motion.quaternion));
    let (mut angle_limit, mut rate_limit) = (T::zero(), T::zero());
    for installed in &self.vehicle.engines[..flip.engine_count]
    {
      if let Some(actuator) = &installed.actuator
      {
        angle_limit = actuator.angle_limit();
        rate_limit = actuator.rate_limit();
      }
    }
    let done =
      flight.phase == FlipPhase::Done && flight.status == PhaseStatus::Ended;
    FlipResult
    {
      success: done && attitude_error <= flip.attitude_tolerance
        && angular_rate <= flip.rate_tolerance,
      status: flight.status,
      duration: state.time,
      attitude_error,
      angular_rate,
      slosh_displacement: self.slosh_displacement(state),
      gimbal_angle_margin:
        T::one() - flight.monitor.gimbal_angle / angle_limit,
      gimbal_rate_margin: T::one() - flight.monitor.gimbal_rate / rate_limit,
      velocity_change: norm(&subtract(&center.velocity,
        &flight.start_velocity)),
      propellant_used: flight.summary.propellant_used,
      monitor: flight.monitor,
      summary: flight.summary,
    }
  }

  /// The copy `trajectory` of the landing; `None` flies the nominal one.
  pub fn start_landing(&self, trajectory: Option<u32>) -> LandingFlight<T, N>
  {
    let landing = &self.configuration.landing;
    let draw = match trajectory
    {
      Some(trajectory) => StartDraw::sample(
        &self.configuration.landing_dispersions, self.configuration.seed,
        trajectory + LANDING_TRAJECTORY_OFFSET),
      None => StartDraw::nominal(),
    };
    let axes = east_north_up(&landing.site);
    // Engines first: the nose points against the motion over the ground.
    let nose = transpose_vector_product(
      &axes, &scale(&landing.start_velocity, -T::one()));
    let north = axes[1];
    let state = self.starting_state(
      &landing.site, &landing.start_position, &landing.start_velocity,
      &attitude_from_nose(&nose, &north), &landing.propellant, &draw);
    let rotation = rotation_matrix(&state.motion.quaternion);
    let roll_reference = [rotation[0][2], rotation[1][2], rotation[2][2]];
    LandingFlight
    {
      phase: LandingPhase::Falling,
      state,
      dispersions: draw.flight,
      memory: LandingLawMemory
      {
        landing: LandingMemory::new(),
        monitor: FlightMonitor::new(),
        roll_reference,
        ignition: None,
        switch: None,
        announced_miss: T::zero(),
        periods_below_least_thrust: 0,
        periods_above_greatest_thrust: 0,
        periods_beyond_tilt: 0,
      },
      summary: FlightSummary::new(),
      status: PhaseStatus::Paused,
    }
  }

  fn event(&self, navigation: &NavigationState<T>) -> EventState<T>
  {
    let relative =
      relative_state(&self.environment.planet, &self.site, navigation);
    EventState
    {
      time: navigation.time,
      height: relative.height,
      descent_speed: -dot(&relative.velocity, &relative.up),
      mach: navigation.mach,
      dynamic_pressure: navigation.dynamic_pressure,
      mass: navigation.mass,
    }
  }

  /// The command of the fall: no thrust, the nose against the air.
  fn fall_law(
    &self,
    navigation: &NavigationState<T>,
    state: &VehicleState<T, N>,
    memory: &mut LandingLawMemory<T>) -> FlightCommand<T>
  {
    let against = scale(&navigation.air_relative_velocity, -T::one());
    let quaternion = if norm(&against) > T::zero()
    {
      attitude_from_nose(&against, &memory.roll_reference)
    }
    else
    {
      navigation.quaternion
    };
    self.watch(
      navigation, state, &quaternion, self.configuration.landing.nose_radius,
      &mut memory.monitor);
    FlightCommand::coast(AttitudeCommand::hold(quaternion))
  }

  /// Whether the burn must begin now: equation (7.4) of the landing note.
  fn must_ignite(&self, navigation: &NavigationState<T>) -> bool
  {
    let planet = &self.environment.planet;
    let relative = relative_state(planet, &self.site, navigation);
    let prediction = predict_landing_burn(
      &self.burn, planet, &self.environment.atmosphere, &self.site,
      navigation);
    landing_ignition(
      &prediction, -dot(&relative.velocity, &relative.up),
      self.configuration.landing.ignition_margin)
  }

  /// The command of the burn.
  fn burn_law(
    &self,
    navigation: &NavigationState<T>,
    state: &VehicleState<T, N>,
    memory: &mut LandingLawMemory<T>) -> FlightCommand<T>
  {
    let landing = &self.configuration.landing;
    if memory.ignition.is_none()
    {
      memory.ignition = Some(self.event(navigation));
    }
    let relative =
      relative_state(&self.environment.planet, &self.site, navigation);
    let (command, next) = landing_guidance(
      &self.guidance, &self.burn, &relative, navigation, &memory.landing);
    if next.second_engines && memory.switch.is_none()
    {
      memory.switch = Some(self.event(navigation));
    }
    memory.landing = next;
    memory.announced_miss =
      memory.announced_miss.maximum(norm(&command.aim_offset));
    memory.periods_below_least_thrust +=
      u32::from(command.below_least_thrust);
    memory.periods_above_greatest_thrust +=
      u32::from(command.above_greatest_thrust);
    memory.periods_beyond_tilt += u32::from(command.beyond_tilt);
    self.watch(
      navigation, state, &command.quaternion, landing.nose_radius,
      &mut memory.monitor);
    let count = if command.second_engines
    {
      landing.second_engine_count
    }
    else
    {
      landing.first_engine_count
    };
    FlightCommand
    {
      attitude: AttitudeCommand::hold(command.quaternion),
      throttle: throttles(count, command.throttle),
    }
  }

  /// Flies the landing on until it is done, something fails, or
  /// `maximum_periods` control periods are flown in this call. `Ended` means
  /// that the centre of mass has reached the height of the site or that the
  /// law has cut the engines off; `Paused` means call again; anything else is
  /// a failed flight.
  pub fn fly_landing(
    &self,
    flight: &mut LandingFlight<T, N>,
    recorder: &mut impl FlightRecorder<T, N>,
    maximum_periods: usize) -> PhaseStatus
  {
    let first = flight.state.control_periods;
    loop
    {
      let flown = (flight.state.control_periods - first) as usize;
      let left = maximum_periods.saturating_sub(flown);
      let status = match flight.phase
      {
        LandingPhase::Falling => fly_phase(
          self.vehicle, &self.environment, &self.fall_settings,
          &flight.dispersions, &mut flight.state,
          |navigation, state, memory| {
            self.fall_law(navigation, state, memory)
          },
          |navigation, _, _| self.must_ignite(navigation),
          &mut flight.memory, recorder, &mut flight.summary, left),
        LandingPhase::Burning => fly_phase(
          self.vehicle, &self.environment, &self.burn_settings,
          &flight.dispersions, &mut flight.state,
          |navigation, state, memory| {
            self.burn_law(navigation, state, memory)
          },
          |navigation, _, memory: &LandingLawMemory<T>| {
            let relative = relative_state(
              &self.environment.planet, &self.site, navigation);
            let descends =
              dot(&relative.velocity, &relative.up) < T::zero();
            memory.landing.cut_off || !(relative.height > T::zero())
              || (memory.landing.second_engines && !descends)
          },
          &mut flight.memory, recorder, &mut flight.summary, left),
        LandingPhase::Done =>
        {
          flight.status = PhaseStatus::Ended;
          return PhaseStatus::Ended;
        }
      };
      match status
      {
        PhaseStatus::Ended => flight.phase = match flight.phase
        {
          LandingPhase::Falling => LandingPhase::Burning,
          _ => LandingPhase::Done,
        },
        other =>
        {
          flight.status = other;
          return other;
        }
      }
    }
  }

  /// What the landing came to. Meaningful once [`Self::fly_landing`] has
  /// returned anything but `Paused`.
  pub fn landing_result(
    &self,
    flight: &LandingFlight<T, N>) -> LandingResult<T>
  {
    let landing = &self.configuration.landing;
    let tolerance = &landing.tolerance;
    let state = &flight.state;
    let planet = &self.environment.planet;
    let rotation = rotation_matrix(&state.motion.quaternion);
    let mass = mass_properties(
      self.vehicle, flight.dispersions.dry_mass, &state.propellant);
    let center = center_of_mass(&mass, &state.motion, &rotation);
    // The truth, not what navigation says.
    let truth = NavigationState
    {
      time: state.time,
      position: center.position,
      velocity: center.velocity,
      air_relative_velocity: zero_vector(),
      quaternion: state.motion.quaternion,
      angular_velocity: state.motion.angular_velocity,
      mass: mass.integrals.mass,
      altitude: T::zero(),
      ambient_pressure: T::zero(),
      dynamic_pressure: T::zero(),
      mach: T::zero(),
    };
    let relative = relative_state(planet, &self.site, &truth);
    let up = &relative.up;
    let vertical = dot(&relative.position, up);
    let position_error = norm(&subtract(
      &relative.position, &scale(up, vertical)));
    let climb = dot(&relative.velocity, up);
    let sideways_speed = norm(&subtract(
      &relative.velocity, &scale(up, climb)));
    let axis = [rotation[0][0], rotation[1][0], rotation[2][0]];
    let tilt = norm(&cross(&axis, up)).arctangent_2(dot(&axis, up));
    let angular_rate = norm(&state.motion.angular_velocity);
    let mut propellant_left = T::zero();
    for (tank, &mass) in self.vehicle.tanks.iter().zip(&state.propellant)
    {
      propellant_left = propellant_left + (mass - tank.least_mass());
    }
    let cut_off = flight.memory.landing.cut_off && relative.height > T::zero();
    let ran_dry = state.tank_is_dry.iter().any(|&dry| dry);
    let done = flight.phase == LandingPhase::Done
      && flight.status == PhaseStatus::Ended;
    LandingResult
    {
      success: done && !cut_off && !ran_dry
        && position_error <= tolerance.position
        && climb.absolute_value() <= tolerance.vertical_speed
        && sideways_speed <= tolerance.sideways_speed
        && tilt <= tolerance.tilt
        && angular_rate <= tolerance.angular_rate,
      status: flight.status,
      cut_off,
      ran_dry,
      duration: state.time,
      position_error,
      height: relative.height,
      descent_speed: -climb,
      sideways_speed,
      tilt,
      angular_rate,
      propellant_left,
      propellant_used: flight.summary.propellant_used,
      ignition: flight.memory.ignition,
      switch: flight.memory.switch,
      announced_miss: flight.memory.announced_miss,
      monitor: flight.memory.monitor,
      summary: flight.summary,
    }
  }
}

/// The numbers of the worked example that are not data of the vehicle: where
/// the segments begin, how they are flown and what counts as success. Each is
/// an estimate or a choice, and says which.
pub mod super_heavy
{
  use crate::starship::data::ControlData;
  use cosmos_numerical::field::RealField;

  /// Gains of the attitude loop for the fall and the landing burn: natural
  /// frequency 0.8 rad/s, damping 0.8, low-pass at 12 rad/s with damping 0.8.
  /// Designed here with the linear analysis of `starship::linear_stability`:
  /// the fastest loop with the filter of the design for the booster alone
  /// that keeps 40 degrees of phase from 76.8 t of oxygen on thirteen engines
  /// down to 25 t on three; the gain may rise by 12.6 dB. The note, section 6.
  pub fn landing_gains<T: RealField>() -> ControlData<T>
  {
    ControlData
    {
      natural_frequency: T::from_f64(0.8),
      damping_ratio: T::from_f64(0.8),
      low_pass_frequency: T::from_f64(12.0),
      low_pass_damping: T::from_f64(0.8),
    }
  }

  /// Starbase, Pad 2, degrees: reported from map data, 20 m either way
  /// (research sheet, `site.starbase.pad2`).
  pub const PAD_LATITUDE_DEGREES: f64 = 25.9967;
  pub const PAD_LONGITUDE_DEGREES: f64 = -97.1581;
  /// m above the ellipsoid, at which the centre of mass comes to rest between
  /// the arms. ESTIMATE: no height of the arms at a catch is public. The
  /// catch points sit 38 m above the centre of mass of the drained booster and
  /// the nozzles 27 m below it, so this value puts the nozzles 33 m above the
  /// ellipsoid.
  pub const CATCH_ALTITUDE: f64 = 60.0;

  /// Flight 16, webcast: 54.6 km at cut-off, T+138 s, and staging two seconds
  /// later while climbing at 0.85 km/s. ESTIMATE, 1 km either way.
  pub const STAGING_ALTITUDE: f64 = 56.3e3;
  /// Flight 16, webcast: 5,817 km/h relative to the ground at staging.
  pub const STAGING_SPEED: f64 = 5817.0 / 3.6;
  /// ESTIMATE from the same webcast: 6.8 km of climb in the 8 s before
  /// cut-off at a mean speed of 1,570 m/s. Three degrees either way.
  pub const STAGING_FLIGHT_PATH_ANGLE_DEGREES: f64 = 33.0;
  /// Assumed by the author of the webcast readings, not read from them.
  pub const STAGING_AZIMUTH_DEGREES: f64 = 97.0;
  /// The engines that stay lit through staging: the three in the middle.
  /// Flight 15 showed five or six of them four seconds after staging.
  pub const FLIP_ENGINES: usize = 3;
  /// A choice: full thrust gives the gimbals the most to turn with.
  pub const FLIP_THROTTLE: f64 = 1.0;
  /// Share of the gimbal range that the commanded turn plans to use. A
  /// choice: the rest is for slosh, air and errors. See the note, section 4.
  pub const FLIP_GIMBAL_SHARE: f64 = 0.25;
  /// rad/s. A choice.
  pub const FLIP_RATE: f64 = 0.2;
  /// rad and rad/s: at rest in the new attitude. Choices.
  pub const FLIP_ATTITUDE_TOLERANCE: f64 = 0.0175;
  pub const FLIP_RATE_TOLERANCE: f64 = 0.0087;

  /// m above the site and m/s downward at the start of the fall. ESTIMATE
  /// between two webcast readings of Flights 4 to 6: about 850 m/s at 10 km,
  /// from the greatest dynamic pressure, and 333 to 385 m/s at 1 to 2 km.
  pub const FALL_HEIGHT: f64 = 4000.0;
  pub const FALL_SPEED: f64 = 380.0;
  /// kg, usable, at the start of the fall. ESTIMATE of the research sheet
  /// from the rocket equation: 60 to 75 t.
  pub const LANDING_PROPELLANT: f64 = 75.0e3;
  /// Official: thirteen engines, then three.
  pub const FIRST_ENGINES: usize = 13;
  pub const SECOND_ENGINES: usize = 3;
  /// m/s. A choice: the three engines stop from it within some seconds.
  pub const SWITCH_SPEED: f64 = 40.0;
  /// Of the design chamber pressure. Choices, by section 8.11 of the landing
  /// note: a reserve of thrust above, and room for the mass burned below.
  pub const FIRST_THROTTLE: f64 = 0.5;
  pub const SECOND_THROTTLE: f64 = 0.75;
  /// m/s. A choice: the law needs a positive speed to arrive with.
  pub const ARRIVAL_SPEED: f64 = 0.5;
  /// m. The fall during one control period and one time constant of the
  /// chamber pressure at 300 m/s, 66 m, rounded up.
  pub const IGNITION_MARGIN: f64 = 80.0;
  /// rad, rad, rad/s, s, rad: the parameters of the landing law. Choices.
  pub const GREATEST_TILT: f64 = 0.35;
  pub const ARRIVAL_TILT: f64 = 0.03;
  pub const TILT_RATE: f64 = 0.1;
  pub const LEAST_TIME_TO_GO: f64 = 2.0;
  /// Angular frequency at which the horizontal loop of the landing law crosses
  /// over, times the time at which its gains stop growing, and that frequency
  /// over the natural frequency of the attitude loop for 40 degrees of phase
  /// margin with a damping ratio of 0.8: the note, section 6.
  pub const SIDEWAYS_CROSSOVER_TIMES_TIME: f64 = 6.0;
  pub const SIDEWAYS_CROSSOVER_SHARE: f64 = 0.345;
  pub const ALIGNMENT_ANGLE: f64 = 0.5;
  /// s.
  pub const LONGEST_LANDING: f64 = 120.0;
  /// What a catch tolerates. ESTIMATES: nothing is public.
  pub const POSITION_TOLERANCE: f64 = 3.0;
  pub const VERTICAL_SPEED_TOLERANCE: f64 = 1.5;
  pub const SIDEWAYS_SPEED_TOLERANCE: f64 = 0.5;
  pub const TILT_TOLERANCE: f64 = 0.035;
  pub const RATE_TOLERANCE: f64 = 0.0175;
  /// s and steps: 0.02 s is below 2.8 over the 88 rad/s of the drained
  /// booster.
  pub const CONTROL_PERIOD: f64 = 0.02;
  pub const STEPS_PER_PERIOD: usize = 1;
  /// rad/s and rad/s^2: the limits of the attitude loop. Choices, above
  /// anything the segments ask for.
  pub const LARGEST_ANGULAR_VELOCITY: f64 = 1.0;
  pub const LARGEST_ANGULAR_ACCELERATION: f64 = 1.0;
  /// m/s and m: the air in which the drag areas of the landing law are taken,
  /// near the ignition of the burn.
  pub const DRAG_REFERENCE_SPEED: f64 = 300.0;
  pub const DRAG_REFERENCE_ALTITUDE: f64 = 1500.0;
}

/// The worked example: Super Heavy of `vehicle` with the propellant of
/// `return_propellant` (oxygen and methane, kg, residuals included) at
/// staging, residuals `residual_masses`, in the air `reference_air` near the
/// ignition of the landing burn, for a hull of `hull_radius` m. Tanks are
/// those of `starship::vehicle::stack_tanks`.
pub fn super_heavy_return<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  return_propellant: [T; 2],
  residual_masses: [T; 2],
  mixture_ratio: T,
  hull_radius: T,
  reference_air: &AtmosphereState<T>,
  flip_control: ControlData<T>,
  landing_control: ControlData<T>)
  -> Result<BoosterReturnConfiguration<T>, BoosterReturnError>
{
  use super_heavy::*;
  use BoosterReturnError::{Engines, NoAerodynamics, Propellant};
  let f = T::from_f64;
  let zero = T::zero();
  if vehicle.tanks.len() < 3 || vehicle.engines.len() < FIRST_ENGINES
  {
    return Err(Engines);
  }
  let upper = vehicle.tanks[1].least_mass();
  let load = |oxygen: T, methane: T| {
    let mut tanks = [zero; TANK_CAPACITY];
    tanks[0] = oxygen;
    tanks[1] = upper;
    tanks[2] = methane;
    tanks
  };
  let flip_propellant = load(return_propellant[0], return_propellant[1]);
  let fuel = f(LANDING_PROPELLANT) / (T::one() + mixture_ratio);
  let landing_propellant = load(
    residual_masses[0] + f(LANDING_PROPELLANT) - fuel,
    residual_masses[1] + fuel);
  let control = |gains: ControlData<T>| SegmentControl
  {
    gains,
    control_period: f(CONTROL_PERIOD),
    steps_per_period: STEPS_PER_PERIOD,
    largest_angular_velocity: f(LARGEST_ANGULAR_VELOCITY),
    largest_angular_acceleration: f(LARGEST_ANGULAR_ACCELERATION),
  };

  // What the gimbals can do at the start of the flip: thrust times its arm
  // over the inertia about the centre of mass.
  let mass = mass_properties(vehicle, T::one(), &flip_propellant);
  let total = mass.integrals.mass;
  if !(total > zero)
  {
    return Err(Propellant);
  }
  let arm = mass.integrals.first_moment[0] / total;
  let inertia = mass.integrals.inertia[1][1] - total * arm * arm;
  let burns: [bool; ENGINE_CAPACITY] =
    core::array::from_fn(|i| i < FLIP_ENGINES);
  let engines = vehicle.engine_capability(&burns).ok_or(Engines)?;
  let angle_limit = vehicle.engines[0].actuator.as_ref().ok_or(Engines)?
    .angle_limit();
  let effectiveness =
    f(FLIP_THROTTLE) * engines.vacuum_thrust * arm / inertia;
  let flight_path_angle = f(STAGING_FLIGHT_PATH_ANGLE_DEGREES.to_radians());
  let site = GeodeticPosition
  {
    latitude: f(PAD_LATITUDE_DEGREES.to_radians()),
    longitude: f(PAD_LONGITUDE_DEGREES.to_radians()),
    altitude: f(CATCH_ALTITUDE),
  };
  let flip = FlipConfiguration
  {
    start: GeodeticPosition { altitude: f(STAGING_ALTITUDE), ..site },
    speed: f(STAGING_SPEED),
    flight_path_angle,
    azimuth: f(STAGING_AZIMUTH_DEGREES.to_radians()),
    propellant: flip_propellant,
    engine_count: FLIP_ENGINES,
    throttle: f(FLIP_THROTTLE),
    turn_axis: [zero, T::one(), zero],
    // The nose ends level and against the horizontal velocity.
    turn_angle: T::pi() - flight_path_angle,
    largest_rate: f(FLIP_RATE),
    largest_angular_acceleration:
      f(FLIP_GIMBAL_SHARE) * effectiveness * angle_limit,
    // The time in which the attitude loop comes within 2 percent.
    settling_time:
      f(4.0) / (flip_control.damping_ratio * flip_control.natural_frequency),
    control: control(flip_control),
    attitude_tolerance: f(FLIP_ATTITUDE_TOLERANCE),
    rate_tolerance: f(FLIP_RATE_TOLERANCE),
  };

  let speed = f(DRAG_REFERENCE_SPEED);
  let first: [bool; ENGINE_CAPACITY] =
    core::array::from_fn(|i| i < FIRST_ENGINES);
  let first_engines = vehicle.engine_capability(&first).ok_or(Engines)?;
  let thrust =
    first_engines.thrust(f(FIRST_THROTTLE), reference_air.pressure);
  let landing = LandingConfiguration
  {
    site,
    start_position: [zero, zero, f(FALL_HEIGHT)],
    start_velocity: [zero, zero, -f(FALL_SPEED)],
    propellant: landing_propellant,
    first_engine_count: FIRST_ENGINES,
    second_engine_count: SECOND_ENGINES,
    switch_speed: f(SWITCH_SPEED),
    first_throttle: f(FIRST_THROTTLE),
    second_throttle: f(SECOND_THROTTLE),
    falling_drag_area:
      tail_first_drag_area(vehicle, reference_air, speed, zero, zero)
        .ok_or(NoAerodynamics)?,
    burning_drag_area: tail_first_drag_area(
      vehicle, reference_air, speed, thrust, first_engines.exit_area)
      .ok_or(NoAerodynamics)?.maximum(zero),
    broadside_drag_area: broadside_drag_area(vehicle, reference_air, speed)
      .ok_or(NoAerodynamics)?,
    arrival_speed: f(ARRIVAL_SPEED),
    ignition_margin: f(IGNITION_MARGIN),
    greatest_tilt: f(GREATEST_TILT),
    arrival_tilt: f(ARRIVAL_TILT),
    tilt_rate: f(TILT_RATE),
    least_time_to_go: f(LEAST_TIME_TO_GO),
    alignment_angle: f(ALIGNMENT_ANGLE),
    least_sideways_time: f(SIDEWAYS_CROSSOVER_TIMES_TIME)
      / (f(SIDEWAYS_CROSSOVER_SHARE) * landing_control.natural_frequency),
    control: control(landing_control),
    longest_duration: f(LONGEST_LANDING),
    nose_radius: hull_radius,
    tolerance: CatchTolerance
    {
      position: f(POSITION_TOLERANCE),
      vertical_speed: f(VERTICAL_SPEED_TOLERANCE),
      sideways_speed: f(SIDEWAYS_SPEED_TOLERANCE),
      tilt: f(TILT_TOLERANCE),
      angular_rate: f(RATE_TOLERANCE),
    },
  };
  Ok(BoosterReturnConfiguration
  {
    flip,
    landing,
    flip_dispersions: StartDispersions::none(),
    landing_dispersions: StartDispersions::none(),
    seed: 0,
  })
}
