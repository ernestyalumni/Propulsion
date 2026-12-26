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
  /// m, above the site, at which the vehicle may come to rest.
  pub height: T,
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
  /// rad, of any engine about either of its two axes.
  pub gimbal_angle: T,
  /// rad/s, of any engine about either axis.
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
  /// Pa rad, dynamic pressure times the angle between the air-relative
  /// velocity and the body axis, either way: what loads a slender body across.
  /// The angle alone means nothing at the end, where the vehicle stands still.
  pub pressure_angle: T,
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
      pressure_angle: zero,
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
  if !(thrust >= T::zero()) || !(exit_area >= T::zero())
  {
    return None;
  }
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
    positive(tolerance.height, "tolerance.height")?;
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
        // The stops and the rate limit act on each axis by itself.
        let angle = gimbal.pitch.absolute_value()
          .maximum(gimbal.yaw.absolute_value());
        let rate = gimbal.pitch_rate.absolute_value()
          .maximum(gimbal.yaw_rate.absolute_value());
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
      monitor.pressure_angle = monitor.pressure_angle.maximum(
        navigation.dynamic_pressure
          * across.arctangent_2(along.absolute_value()));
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
        && angular_rate <= tolerance.angular_rate
        && relative.height <= tolerance.height,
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
  use super::StartDispersions;
  use crate::starship::data::ControlData;
  use cosmos_numerical::field::RealField;

  /// What differs between copies of the flip, one standard deviation each.
  /// ESTIMATES: nothing of it is public. Staging leaves the booster within a
  /// kilometre and 20 m/s of its plan, two degrees and half a degree per
  /// second off, the liquid a tenth of a metre aside; the air at 56 km is
  /// known to a tenth, the forces on a body across the stream to a fifth.
  pub fn flip_dispersions<T: RealField>() -> StartDispersions<T>
  {
    let f = T::from_f64;
    StartDispersions
    {
      position: [f(0.0), f(0.0), f(1000.0)],
      velocity: [f(20.0); 3],
      attitude: f(0.035),
      angular_velocity: f(0.0087),
      slosh_displacement: f(0.1),
      density: f(0.1),
      thrust: f(0.02),
      specific_impulse: f(0.005),
      dry_mass: f(0.03),
      aerodynamic_force: f(0.1),
      crossflow_drag: f(0.2),
      propellant: f(0.05),
      ..StartDispersions::none()
    }
  }

  /// The same for the fall and the burn. ESTIMATES. The fall is not steered,
  /// so what a steered descent, which this library does not have, would hand
  /// over is taken as 5 m and half a metre per second sideways.
  pub fn landing_dispersions<T: RealField>() -> StartDispersions<T>
  {
    let f = T::from_f64;
    StartDispersions
    {
      position: [f(5.0), f(5.0), f(50.0)],
      velocity: [f(0.5), f(0.5), f(10.0)],
      attitude: f(0.0175),
      angular_velocity: f(0.0087),
      slosh_displacement: f(0.05),
      density: f(0.03),
      thrust: f(0.01),
      specific_impulse: f(0.003),
      dry_mass: f(0.01),
      aerodynamic_force: f(0.1),
      crossflow_drag: f(0.2),
      propellant: f(0.02),
      ..StartDispersions::none()
    }
  }

  /// Gains of the attitude loop for the fall and the landing burn: natural
  /// frequency 0.8 rad/s, damping 0.8, low-pass at 12 rad/s with damping 0.8.
  /// Designed here with the linear analysis of `starship::linear_stability`:
  /// the fastest loop with the filter of the design for the booster alone
  /// that keeps 40 degrees of phase from 76.8 t of oxygen on thirteen engines
  /// down to 25 t on three; the gain may rise by 12.6 dB. The note, section 4.4.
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
  /// choice: the rest is for slosh, air and errors. See the note, section 3.2.
  pub const FLIP_GIMBAL_SHARE: f64 = 0.15;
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
  /// over the natural frequency of the attitude loop. Together with a damping
  /// ratio of 0.8 they leave 39.5 degrees of phase: the note, section 4.3.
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
  pub const HEIGHT_TOLERANCE: f64 = 3.0;
  /// s and steps: 0.02 s is below 2.8 over the 88 rad/s of the drained
  /// booster.
  pub const CONTROL_PERIOD: f64 = 0.02;
  pub const STEPS_PER_PERIOD: usize = 1;
  /// rad/s and rad/s^2: the limits of the attitude loop. Choices, above
  /// anything the segments ask for.
  pub const LARGEST_ANGULAR_VELOCITY: f64 = 1.0;
  pub const LARGEST_ANGULAR_ACCELERATION: f64 = 1.0;
  /// The seed of the campaign of the worked example: the date on which it was
  /// first flown. Not chosen by its outcome.
  pub const SEED: u64 = 2026_12_26;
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
      height: f(HEIGHT_TOLERANCE),
    },
  };
  Ok(BoosterReturnConfiguration
  {
    flip,
    landing,
    flip_dispersions: flip_dispersions(),
    landing_dispersions: landing_dispersions(),
    seed: SEED,
  })
}

#[cfg(test)]
mod tests
{
  use std::sync::OnceLock;

  use cosmos_atmosphere::earth::us_standard_atmosphere_1976;
  use cosmos_atmosphere::planet::{gravitational_acceleration, Planet};
  use cosmos_atmosphere::wind::{kennedy_launch_wind, WindPercentile};
  use cosmos_dynamics::flexible_body::{angular_momentum, linear_momentum};
  use cosmos_numerical::linear_algebra::fixed_size::add_scaled;
  use cosmos_propulsion::liquid_engine::flight_engine::engine_output;

  use super::*;
  use crate::simulation::{FlightSample, NoRecorder, TimeHistory};
  use crate::starship::data::RaptorData;
  use crate::starship::linear_stability::{
    ControlDesign, Loading, PitchLoop, PitchPlane,
  };
  use crate::starship::vehicle::{
    ShapedVehicle, Starship, STAGE_COORDINATES,
  };

  const N: usize = STAGE_COORDINATES;
  type Sample = FlightSample<f64, N>;
  type Mission = BoosterReturn<'static, f64, N>;

  /// Standard gravity, m/s^2, for limits given in g.
  const G: f64 = 9.80665;

  fn starship() -> &'static (Starship<f64>, ShapedVehicle<f64, N>)
  {
    static DATA: OnceLock<(Starship<f64>, ShapedVehicle<f64, N>)> =
      OnceLock::new();
    DATA.get_or_init(|| {
      let data = Starship::version_3().unwrap();
      let booster = data.booster_alone().unwrap();
      (data, booster)
    })
  }

  fn configuration() -> BoosterReturnConfiguration<f64>
  {
    let (data, booster) = starship();
    let air = us_standard_atmosphere_1976::<f64>()
      .state_at_altitude(super_heavy::DRAG_REFERENCE_ALTITUDE);
    super_heavy_return(
      &booster.vehicle, data.return_propellant(),
      data.booster.residual_masses, RaptorData::<f64>::sea_level()
        .mixture_ratio, data.booster.radius, &air,
      ControlData::booster_alone(), super_heavy::landing_gains()).unwrap()
  }

  fn calm() -> FlightEnvironment<f64>
  {
    FlightEnvironment::calm(Planet::earth(), us_standard_atmosphere_1976())
  }

  fn mission_of(configuration: BoosterReturnConfiguration<f64>) -> Mission
  {
    BoosterReturn::new(&starship().1.vehicle, calm(), configuration).unwrap()
  }

  fn mission() -> Mission { mission_of(configuration()) }

  struct Flown<Flight, Result>
  {
    flight: Flight,
    result: Result,
    samples: Vec<Sample>,
  }

  type FlownFlip = Flown<FlipFlight<f64, N>, FlipResult<f64>>;
  type FlownLanding = Flown<LandingFlight<f64, N>, LandingResult<f64>>;

  fn fly_flip_of(
    mission: &Mission,
    mut flight: FlipFlight<f64, N>) -> FlownFlip
  {
    let mut history = TimeHistory::new(1);
    mission.fly_flip(&mut flight, &mut history, usize::MAX);
    let result = mission.flip_result(&flight);
    Flown { flight, result, samples: history.samples }
  }

  fn fly_landing_of(
    mission: &Mission,
    mut flight: LandingFlight<f64, N>) -> FlownLanding
  {
    let mut history = TimeHistory::new(1);
    mission.fly_landing(&mut flight, &mut history, usize::MAX);
    let result = mission.landing_result(&flight);
    Flown { flight, result, samples: history.samples }
  }

  fn nominal_flip() -> &'static FlownFlip
  {
    static FLOWN: OnceLock<FlownFlip> = OnceLock::new();
    FLOWN.get_or_init(|| {
      let mission = mission();
      fly_flip_of(&mission, mission.start_flip(None))
    })
  }

  fn nominal_landing() -> &'static FlownLanding
  {
    static FLOWN: OnceLock<FlownLanding> = OnceLock::new();
    FLOWN.get_or_init(|| {
      let mission = mission();
      fly_landing_of(&mission, mission.start_landing(None))
    })
  }

  fn close(a: f64, b: f64, tolerance: f64)
  {
    assert!((a - b).abs() <= tolerance * b.abs(), "{a} against {b}");
  }

  /// The trapezoid sum of `value` over the samples and the state at the end.
  fn integral(
    samples: &[Sample],
    end_time: f64,
    end_value: Vector3<f64>,
    value: impl Fn(&Sample) -> Vector3<f64>) -> Vector3<f64>
  {
    let mut total = [0.0; 3];
    for (k, sample) in samples.iter().enumerate()
    {
      let (next_time, next) = match samples.get(k + 1)
      {
        Some(next) => (next.state.time, value(next)),
        None => (end_time, end_value),
      };
      let step = 0.5 * (next_time - sample.state.time);
      total = add_scaled(&total, step, &add(&value(sample), &next));
    }
    total
  }

  /// The largest slosh displacement that the linear model allows for the
  /// propellant of a state, m: a quarter over the largest `Lambda`.
  fn slosh_limit(propellant: &[f64; TANK_CAPACITY]) -> f64
  {
    let mass = mass_properties(&starship().1.vehicle, 1.0, propellant);
    let largest = mass.slosh.iter().flatten()
      .map(|slosh| slosh.stiffness_per_acceleration / slosh.mass)
      .fold(0.0, f64::max);
    LARGEST_SLOSH_SLOPE / largest
  }

  /// The flip ends at rest in the new attitude, far inside its tolerances, at
  /// the time that the slew and the settling of the loop give.
  #[test]
  fn the_nominal_flip_ends_at_rest_in_the_new_attitude()
  {
    let flown = nominal_flip();
    let result = &flown.result;
    let flip = configuration().flip;
    assert!(result.success, "{result:?}");
    assert_eq!(result.status, PhaseStatus::Ended);
    // A tenth of the tolerances of one degree and half a degree per second.
    assert!(result.attitude_error < 0.1 * flip.attitude_tolerance);
    assert!(result.angular_rate < 0.1 * flip.rate_tolerance);
    // Equation (10.2) of the ascent note: theta / W + W / A.
    let slew = flip.turn_angle / flip.largest_rate
      + flip.largest_rate / flip.largest_angular_acceleration;
    close(flown.flight.slew.duration, slew, 1.0e-12);
    assert!((result.duration - slew - flip.settling_time).abs()
      <= flip.control.control_period);
    // The commanded rate is reached and not exceeded by more than the loop
    // overshoots: 0.2 rad/s.
    assert!(result.monitor.angular_rate > flip.largest_rate
      && result.monitor.angular_rate < 1.05 * flip.largest_rate);
  }

  /// Geometry in closed form, which the code does not use: the turn by pi
  /// minus the flight-path angle about the pitch axis leaves the nose level
  /// with the horizon of the start and against the ground track. Where the
  /// vehicle is by then the vertical has turned: with the distance flown over
  /// the ground, and with the planet.
  #[test]
  fn the_nose_ends_level_and_against_the_ground_track()
  {
    let flown = nominal_flip();
    let flip = configuration().flip;
    let state = &flown.flight.state;
    let rotation = rotation_matrix(&state.motion.quaternion);
    let nose = [rotation[0][0], rotation[1][0], rotation[2][0]];
    let [east, north, up] = east_north_up(&flip.start);
    let (sine, cosine) = (flip.azimuth.sin(), flip.azimuth.cos());
    let track = add(&scale(&east, sine), &scale(&north, cosine));
    let error = norm(&cross(&nose, &track)).asin();
    assert!(dot(&nose, &track) < 0.0 && error < 0.1 * flip.attitude_tolerance,
      "{error}");
    // Over the ground east and north; the engines brake by the last speed.
    let planet = Planet::<f64>::earth();
    let end = flown.samples.last().unwrap();
    let ground = subtract(
      &end.velocity, &surface_frame_velocity(&planet, &end.position));
    let speed = 0.5 * (flip.speed * flip.flight_path_angle.cos()
      + dot(&ground, &track));
    let time = flown.result.duration;
    let turned = speed * time / (planet.equatorial_radius + 70.0e3)
      + planet.rotation_rate * flip.start.latitude.cos() * sine * time;
    let geodetic = cosmos_atmosphere::planet::geodetic_position(
      &planet, &state.motion.position);
    let elevation = dot(&nose, &east_north_up(&geodetic)[2]).asin();
    assert!(dot(&up, &nose).abs() < 1.0e-3);
    assert!((elevation + turned).abs() < 1.0e-3, "{elevation} {turned}");
  }

  /// How slosh, bending and the gimbals answer the flip, and what is left.
  #[test]
  fn the_flip_stays_inside_gimbals_and_the_linear_range_of_slosh()
  {
    let flown = nominal_flip();
    let result = &flown.result;
    let flip = configuration().flip;
    // Planned: 15 % of the range. Used: less than a third, slosh included.
    assert!(result.gimbal_angle_margin > 0.7, "{}", result.gimbal_angle_margin);
    // The command jumps where the ramps begin and end, and the actuator runs
    // at its rate limit for a moment: nothing of the rate is left.
    assert!(result.gimbal_rate_margin.abs() < 1.0e-9);
    // The liquid: inside the linear range, never held, and calming down.
    let limit = slosh_limit(&flip.propellant);
    close(limit, 0.831, 2.0e-3);
    assert!(result.monitor.slosh_displacement < 0.7 * limit);
    assert!(result.monitor.slosh_displacement > 0.3,
      "the flip moves the liquid");
    assert_eq!(result.summary.slosh_held_time, 0.0);
    assert!(result.slosh_displacement < 0.2 * result.monitor.slosh_displacement);
    // Bending: millimetres at the forward end of 70 m.
    assert!(result.monitor.tip_deflection < 0.01);
    assert!(result.monitor.tip_deflection > 1.0e-4);
  }

  /// The landing comes to rest at the height of the arms with margins to
  /// every tolerance, on the engines that the plan names.
  #[test]
  fn the_nominal_landing_comes_to_rest_at_the_arms()
  {
    let flown = nominal_landing();
    let result = &flown.result;
    let tolerance = configuration().landing.tolerance;
    assert!(result.success, "{result:?}");
    assert!(!result.cut_off && !result.ran_dry);
    assert!(result.position_error < 0.5 * tolerance.position);
    assert!(result.height.abs() < 0.1 * tolerance.height);
    assert!(result.descent_speed.abs() < 0.1 * tolerance.vertical_speed);
    assert!(result.sideways_speed < 0.7 * tolerance.sideways_speed);
    assert!(result.tilt < 0.3 * tolerance.tilt);
    assert!(result.angular_rate < 0.1 * tolerance.angular_rate);
    // More than 5 t of the 75 t are left.
    assert!(result.propellant_left > 5.0e3, "{}", result.propellant_left);
    assert_eq!(result.announced_miss, 0.0);
    // The fall begins supersonic and the burn ends it: the transonic range is
    // crossed with the engines lit.
    let ignition = result.ignition.unwrap();
    let switch = result.switch.unwrap();
    assert!(flown.samples[0].navigation.mach > 1.15);
    assert!(ignition.mach > 1.0 && ignition.mach < 1.1);
    assert!(switch.mach < 0.2);
    assert!(ignition.height > 2000.0 && ignition.height < 2600.0);
    assert!(switch.height > 100.0 && switch.height < 300.0);
    assert!((switch.descent_speed - super_heavy::SWITCH_SPEED).abs() < 3.0);
  }

  /// The fall against an independent integration: SciPy 1.18.1, DOP853,
  /// tolerance 1e-11, one dimension, the standard atmosphere in closed form,
  /// normal gravity of 1980 with the free-air gradient at 25.9967 degrees, a
  /// mass of 431 t, and the drag area of the model as a table over the Mach
  /// number (108.181 m^2 at 1.0698 to 111.944 m^2 at 1.1716). It falls from
  /// 4060 m and 380 m/s to 2363.94 m in 4.6199 s and arrives with 354.217
  /// m/s; after 2 s it is at 3311.08 m with 368.880 m/s.
  #[test]
  fn the_fall_agrees_with_an_independent_integration()
  {
    let flown = nominal_landing();
    let ignition = flown.result.ignition.unwrap();
    close(ignition.time, 4.62, 1.0e-12);
    close(ignition.height, 2303.94, 1.0e-5);
    // The fins trim the vehicle and the oracle has none: 0.02 m/s.
    close(ignition.descent_speed, 354.217, 1.0e-4);
    let sample = &flown.samples[100];
    close(sample.state.time, 2.0, 1.0e-12);
    close(sample.navigation.altitude, 3311.08, 2.0e-5);
    close(norm(&sample.navigation.air_relative_velocity), 368.880, 5.0e-5);
  }

  /// Peaks against limits. Each limit is sourced or an estimate, and says so.
  #[test]
  fn the_peaks_stay_inside_their_limits()
  {
    let (data, booster) = starship();
    let actuator = booster.vehicle.engines[0].actuator.unwrap();
    let fin_stop = 45.0_f64.to_radians();
    // ESTIMATE of the bending moment that takes the wall of a pressurized
    // tank out of tension: (p pi R^2 - F) R / 2 with 6 bar in the tanks and
    // the greatest axial force of the flight.
    let radius = data.booster.radius;
    let bending_limit = |axial: f64, mass: f64| {
      (6.0e5 * core::f64::consts::PI * radius * radius - axial * mass)
        * radius / 2.0
    };
    // ESTIMATE: what a wall at the hottest skin temperature of the vehicle
    // data, 1200 K, radiates as a black body, sigma T^4.
    let heat_limit = 5.670_374e-8 * 1200.0_f64.powi(4);
    for (name, summary, monitor, mass, propellant) in [
      ("flip", &nominal_flip().result.summary, &nominal_flip().result.monitor,
        685.0e3, configuration().flip.propellant),
      ("landing", &nominal_landing().result.summary,
        &nominal_landing().result.monitor, 431.0e3,
        configuration().landing.propellant)]
    {
      // Webcast, Flight 12: the booster came down through 196 kPa. An
      // estimate from speed and altitude in the standard atmosphere.
      assert!(summary.dynamic_pressure.value < 196.4e3, "{name}");
      // 6 g along the axis and 2 g across: the design load factors of the
      // payload guide of 2020. For the booster an ESTIMATE.
      assert!(summary.axial_specific_force.value < 6.0 * G, "{name}");
      assert!(summary.lateral_specific_force.value < 2.0 * G, "{name}");
      let limit =
        bending_limit(summary.axial_specific_force.value, mass);
      assert!(limit > 2.0e7);
      assert!(summary.bending_moment.value < 0.25 * limit, "{name}");
      assert!(monitor.heat_flux < 0.1 * heat_limit, "{name}");
      // ESTIMATES of the vehicle data: 15 degrees, 20 degrees per second on
      // each axis, fins to 45 degrees.
      assert!(monitor.gimbal_angle < 0.3 * actuator.angle_limit(), "{name}");
      assert!(monitor.gimbal_rate <= actuator.rate_limit() * (1.0 + 1.0e-9),
        "{name}");
      assert!(monitor.fin_deflection < 0.1 * fin_stop, "{name}");
      assert!(monitor.slosh_displacement < 0.7 * slosh_limit(&propellant),
        "{name}");
      assert_eq!(summary.slosh_held_time, 0.0, "{name}");
      assert_eq!(summary.extrapolated_atmosphere_time, 0.0, "{name}");
    }
    // What the numbers are, so that a change shows.
    let flip = &nominal_flip().result;
    let landing = &nominal_landing().result;
    close(flip.summary.dynamic_pressure.value, 635.0, 0.02);
    close(landing.summary.dynamic_pressure.value, 60.9e3, 0.01);
    close(landing.summary.axial_specific_force.value, 43.4, 0.01);
    close(landing.summary.bending_moment.value, 4.0e6, 0.05);
    close(flip.summary.bending_moment.value, 2.8e6, 0.05);
  }

  /// The greatest heat flux against the correlation evaluated with the density
  /// of the standard atmosphere, not with the one that the monitor takes back
  /// out of the dynamic pressure.
  #[test]
  fn the_heat_flux_is_that_of_the_standard_atmosphere()
  {
    let atmosphere = us_standard_atmosphere_1976::<f64>();
    let coefficient =
      heat_flux_coefficient(AIR_HEAT_TRANSFER_COEFFICIENT);
    let radius = starship().0.booster.radius;
    for (samples, monitor) in [
      (&nominal_flip().samples, &nominal_flip().result.monitor),
      (&nominal_landing().samples, &nominal_landing().result.monitor)]
    {
      let greatest = samples.iter().map(|sample| stagnation_point_heat_flux(
        coefficient, radius,
        atmosphere.state_at_altitude(sample.navigation.altitude).density,
        norm(&sample.navigation.air_relative_velocity))).fold(0.0, f64::max);
      close(monitor.heat_flux, greatest, 1.0e-9);
    }
  }

  /// The propellant that the summary counts is what left the tanks, and it is
  /// the integral of the recorded flow.
  #[test]
  fn the_propellant_used_is_the_integral_of_the_flow()
  {
    let config = configuration();
    for (name, samples, state, used, start) in [
      ("flip", &nominal_flip().samples, &nominal_flip().flight.state,
        nominal_flip().result.propellant_used, config.flip.propellant),
      ("landing", &nominal_landing().samples, &nominal_landing().flight.state,
        nominal_landing().result.propellant_used, config.landing.propellant)]
    {
      let left: f64 = state.propellant.iter().sum();
      let loaded: f64 = start.iter().sum();
      close(used, loaded - left, 1.0e-12);
      // The flow at the end is that of the last sample: the engines hold
      // their throttle there.
      let last = samples.last().unwrap().mass_flow;
      let flow = integral(
        samples, state.time, [last, 0.0, 0.0],
        |sample| [sample.mass_flow, 0.0, 0.0])[0];
      // The trapezoid rule on a flow that changes with a lag of 0.2 s.
      close(flow, used, if name == "flip" { 1.0e-9 } else { 2.0e-4 });
    }
  }

  /// What the engines and the air did to the centre of mass, from the record
  /// alone: the change of its velocity is the integral of the specific force
  /// and of gravity, and the change of its kinetic energy per mass is their
  /// work. Section 7 of the note has the term that the exhaust of a turning
  /// vehicle adds.
  #[cfg_attr(debug_assertions, ignore = "minutes in debug: run in release")]
  #[test]
  fn the_velocity_and_energy_budgets_close()
  {
    let planet = Planet::<f64>::earth();
    let vehicle = &starship().1.vehicle;
    for (name, samples, velocity_tolerance, energy_tolerance) in [
      ("flip", &nominal_flip().samples, 2.0e-5, 2.0e-5),
      ("landing", &nominal_landing().samples, 2.0e-4, 2.0e-4)]
    {
      let acceleration = |sample: &Sample| {
        let state = &sample.state;
        let rotation = rotation_matrix(&state.motion.quaternion);
        let mass = mass_properties(vehicle, 1.0, &state.propellant);
        let center = scale(
          &mass.integrals.first_moment, 1.0 / mass.integrals.mass);
        // Equation (7.3): mass leaves through the exits of a turning vehicle,
        // and the stream from the tanks to the exits turns with it.
        let mut stream = [0.0; 3];
        let mut left_behind = [0.0; 3];
        for (i, installed) in vehicle.engines.iter().enumerate()
        {
          let rate = engine_output(
            &installed.engine, state.chamber_pressure[i],
            sample.navigation.ambient_pressure).mass_flow;
          let section = &vehicle.engine_sections[installed.section];
          let exit = [section.section.station - installed.exit_distance,
            installed.lateral_position[0], installed.lateral_position[1]];
          stream = add_scaled(&stream, rate, &exit);
          left_behind =
            add_scaled(&left_behind, rate, &subtract(&exit, &center));
          // What the drain does to the first moment: a kilogram less in a tank.
          let ratio = installed.engine.mixture_ratio;
          let feed = installed.landing_feed;
          for (tank, share) in [(feed.oxidizer_tank, ratio / (1.0 + ratio)),
            (feed.fuel_tank, 1.0 / (1.0 + ratio))]
          {
            let mut less = state.propellant;
            less[tank] -= 1.0;
            let change = subtract(
              &mass_properties(vehicle, 1.0, &less).integrals.first_moment,
              &mass.integrals.first_moment);
            stream = add_scaled(&stream, share * rate, &change);
          }
        }
        let carried = scale(
          &cross(
            &state.motion.angular_velocity, &add(&stream, &left_behind)),
          -1.0 / sample.mass);
        add(
          &matrix_vector_product(
            &rotation, &add(&sample.specific_force, &carried)),
          &gravitational_acceleration(&planet, &sample.position))
      };
      let first = &samples[0];
      let last = samples.last().unwrap();
      let gained = integral(
        &samples[..samples.len() - 1], last.state.time, acceleration(last),
        acceleration);
      let change = subtract(&last.velocity, &first.velocity);
      let size = norm(&change);
      let miss = norm(&subtract(&gained, &change));
      assert!(miss < velocity_tolerance * size, "{name}: {miss} of {size}");
      let work = integral(
        &samples[..samples.len() - 1], last.state.time,
        [dot(&last.velocity, &acceleration(last)), 0.0, 0.0],
        |sample| [dot(&sample.velocity, &acceleration(sample)), 0.0, 0.0])[0];
      let energy = 0.5 * (dot(&last.velocity, &last.velocity)
        - dot(&first.velocity, &first.velocity));
      assert!((work - energy).abs() < energy_tolerance * energy.abs(),
        "{name}: {work} against {energy}");
    }
  }

  /// The angular momentum of the vehicle about its centre of mass, with slosh
  /// and bending, changes by the torque of the engines and by what the
  /// exhaust carries away: equation (7.5) of the note. Flown without air, so
  /// that the engines are the only load that turns.
  #[cfg_attr(debug_assertions, ignore = "a whole flight: run in release")]
  #[test]
  fn the_angular_momentum_budget_of_the_flip_closes_without_air()
  {
    let mission = mission();
    let vehicle = mission.vehicle;
    let mut flight = mission.start_flip(None);
    flight.dispersions.density = 0.0;
    let flown = fly_flip_of(&mission, flight);
    assert!(flown.result.success);
    // About the centre of mass, inertial components: it does not depend on
    // where the vehicle is or how fast it flies.
    let about_center = |sample: &Sample| {
      let state = &sample.state;
      let mut motion = state.motion;
      motion.position = [0.0; 3];
      motion.velocity = [0.0; 3];
      let mass = mass_properties(vehicle, 1.0, &state.propellant);
      let rotation = rotation_matrix(&motion.quaternion);
      let center = center_of_mass(&mass, &motion, &rotation);
      (subtract(
        &angular_momentum(&mass.integrals, &motion),
        &cross(&center.position, &linear_momentum(&mass.integrals, &motion))),
        center.offset)
    };
    let torque = |sample: &Sample| {
      let state = &sample.state;
      let (_, center) = about_center(sample);
      let omega = &state.motion.angular_velocity;
      let mut total = [0.0; 3];
      for (i, installed) in vehicle.engines.iter().enumerate()
      {
        let output = engine_output(
          &installed.engine, state.chamber_pressure[i], 0.0);
        let section = &vehicle.engine_sections[installed.section];
        let point = [section.section.station, installed.lateral_position[0],
          installed.lateral_position[1]];
        let (pitch, yaw) = (state.gimbal[i].pitch, state.gimbal[i].yaw);
        let direction =
          [pitch.cos() * yaw.cos(), pitch.cos() * yaw.sin(), -pitch.sin()];
        // The mount moves and turns with the bent structure: (0, v, w) and
        // the small rotation (0, -w', v').
        let (mut moved, mut tilt) = ([0.0; 3], [0.0; 3]);
        for (j, eta) in
          state.motion.generalized_displacement.iter().enumerate()
        {
          moved[1] += section.section.lateral_y[j] * eta;
          moved[2] += section.section.lateral_z[j] * eta;
          tilt[1] -= section.section.slope_z[j] * eta;
          tilt[2] += section.section.slope_y[j] * eta;
        }
        let direction = add(&direction, &cross(&tilt, &direction));
        total = add_scaled(
          &total, output.thrust,
          &cross(&subtract(&add(&point, &moved), &center), &direction));
        let exit = subtract(
          &[point[0] - installed.exit_distance, point[1], point[2]], &center);
        total = add_scaled(
          &total, -output.mass_flow, &cross(&exit, &cross(omega, &exit)));
      }
      matrix_vector_product(
        &rotation_matrix(&state.motion.quaternion), &total)
    };
    let samples = &flown.samples;
    let last = samples.last().unwrap();
    let given = integral(
      &samples[..samples.len() - 1], last.state.time, torque(last), torque);
    let change =
      subtract(&about_center(last).0, &about_center(&samples[0]).0);
    let greatest = samples.iter()
      .map(|sample| norm(&about_center(sample).0)).fold(0.0, f64::max);
    // 2.85e8 kg m^2 at 0.2 rad/s.
    close(greatest, 5.6e7, 0.05);
    let miss = norm(&subtract(&given, &change));
    assert!(miss < 2.0e-3 * greatest, "{miss} of {greatest}");
    // Without the exhaust term the budget is off by what it carries away.
    let engines_only = |sample: &Sample| {
      let mut still = *sample;
      still.state.motion.angular_velocity = [0.0; 3];
      torque(&still)
    };
    let given = integral(
      &samples[..samples.len() - 1], last.state.time, engines_only(last),
      engines_only);
    let miss = norm(&subtract(&given, &change));
    assert!(miss > 1.0e-2 * greatest, "{miss} of {greatest}");
  }

  fn bits_of(state: &VehicleState<f64, N>) -> Vec<u64>
  {
    let motion = &state.motion;
    motion.position.iter().chain(&motion.velocity).chain(&motion.quaternion)
      .chain(&motion.angular_velocity).chain(&motion.generalized_displacement)
      .chain(&motion.generalized_velocity).chain(&state.propellant)
      .chain(&state.chamber_pressure).chain(&state.deflection)
      .chain(&[state.time]).map(|x| x.to_bits()).collect()
  }

  /// A landing flown in pieces of 37 control periods is the landing flown in
  /// one piece, bit for bit, through the change of phase.
  #[test]
  fn a_paused_landing_goes_on_with_the_same_bits()
  {
    let mission = mission();
    let mut flight = mission.start_landing(None);
    let mut calls = 0;
    loop
    {
      let status = mission.fly_landing(&mut flight, &mut NoRecorder, 37);
      calls += 1;
      if status != PhaseStatus::Paused
      {
        assert_eq!(status, PhaseStatus::Ended);
        break;
      }
      assert!(calls < 1000);
    }
    let whole = nominal_landing();
    assert!(calls > 30, "{calls}");
    assert_eq!(bits_of(&flight.state), bits_of(&whole.flight.state));
    assert_eq!(flight.memory, whole.flight.memory);
    assert_eq!(flight.summary, whole.flight.summary);
    assert_eq!(mission.landing_result(&flight), whole.result);
    // Flown on after the end, nothing changes.
    let before = flight;
    assert_eq!(
      mission.fly_landing(&mut flight, &mut NoRecorder, 5),
      PhaseStatus::Ended);
    assert_eq!(flight, before);
  }

  /// The same for the flip, with a pause of zero periods in between.
  #[cfg_attr(debug_assertions, ignore = "a whole flight: run in release")]
  #[test]
  fn a_paused_flip_goes_on_with_the_same_bits()
  {
    let mission = mission();
    let mut flight = mission.start_flip(None);
    assert_eq!(
      mission.fly_flip(&mut flight, &mut NoRecorder, 0), PhaseStatus::Paused);
    while mission.fly_flip(&mut flight, &mut NoRecorder, 211)
      == PhaseStatus::Paused
    {}
    let whole = nominal_flip();
    assert_eq!(bits_of(&flight.state), bits_of(&whole.flight.state));
    assert_eq!(flight.monitor, whole.flight.monitor);
    assert_eq!(mission.flip_result(&flight), whole.result);
  }

  /// With the control period held and the step halved, the state changes by
  /// the order of the method: between two, which the mass frozen at the middle
  /// of a step leaves, and four.
  #[cfg_attr(debug_assertions, ignore = "seven whole flights: run in release")]
  #[test]
  fn halving_the_step_changes_the_result_by_the_order_of_the_method()
  {
    let mission_with = |steps: usize| {
      let mut config = configuration();
      config.flip.control.steps_per_period = steps;
      config.landing.control.steps_per_period = steps;
      mission_of(config)
    };
    // Of the centre of mass: the origin of the body frame also shakes with the
    // stiffest modes, which decay before they matter to anything else.
    let distance = |a: &Sample, b: &Sample| {
      [norm(&subtract(&a.position, &b.position)),
        norm(&subtract(&a.velocity, &b.velocity)),
        angle_between(
          &a.state.motion.quaternion, &b.state.motion.quaternion)]
    };
    // m, m/s, rad. Ratios of the differences of two pairs of flights.
    let converges = |name: &str, coarse: [f64; 3], fine: [f64; 3]| {
      for (coarse, fine) in coarse.into_iter().zip(fine)
      {
        let ratio = coarse / fine;
        assert!(ratio > 3.0 && ratio < 80.0, "{name} {coarse} {fine} {ratio}");
      }
    };
    // The flip: its events depend on the clock alone.
    let [one, two, four] = [1, 2, 4].map(|steps| {
      let mission = mission_with(steps);
      let flown = fly_flip_of(&mission, mission.start_flip(None));
      assert!(flown.result.success);
      *flown.samples.last().unwrap()
    });
    let coarse = distance(&one, &two);
    assert!(coarse[0] < 0.05 && coarse[1] < 5.0e-3 && coarse[2] < 1.0e-4,
      "{coarse:?}");
    converges("flip", coarse, distance(&two, &four));

    // The landing: ignition and the change of engines fall on the same control
    // periods.
    let flown = [1, 2, 4, 8].map(|steps| {
      let mission = mission_with(steps);
      let flown = fly_landing_of(&mission, mission.start_landing(None));
      assert!(flown.result.success);
      flown
    });
    // The clock adds up steps, so it rounds differently.
    let period = super_heavy::CONTROL_PERIOD;
    for other in &flown[1..]
    {
      let (a, b) = (&flown[0].result, &other.result);
      for (a, b) in [
        (a.ignition.unwrap().time, b.ignition.unwrap().time),
        (a.switch.unwrap().time, b.switch.unwrap().time),
        (a.duration, b.duration)]
      {
        assert!((a - b).abs() < 1.0e-6 * period, "{a} {b}");
      }
    }
    // In the fall, at 3.6 s, the first halving already shows the order.
    let fall = |i: usize| &flown[i].samples[180];
    converges("fall", distance(fall(0), fall(1)), distance(fall(1), fall(2)));
    // Ignition is a corner in the thrust, and only four steps in a control
    // period resolve what follows. The error is below a millimetre all the
    // same.
    let end = |i: usize| flown[i].samples.last().unwrap();
    let differences = [(0, 1), (1, 2), (2, 3)]
      .map(|(i, j)| distance(end(i), end(j)));
    for difference in &differences
    {
      assert!(difference[0] < 1.0e-3 && difference[1] < 1.0e-4
        && difference[2] < 1.0e-5, "{differences:?}");
    }
    converges("landing", differences[1], differences[2]);
  }

  /// Twenty dispersed flips with the seed of the worked example. Success is
  /// what `FlipResult::success` says, stated before any was flown: at rest
  /// within one degree and half a degree per second after the settling time,
  /// with every phase ended.
  #[cfg_attr(debug_assertions, ignore = "twenty flights: run in release")]
  #[test]
  fn twenty_dispersed_flips()
  {
    let mission = mission();
    let limit = slosh_limit(&mission.configuration.flip.propellant);
    let mut beyond_linear_slosh = 0;
    for trajectory in 0..20
    {
      let mut flight = mission.start_flip(Some(trajectory));
      let status = mission.fly_flip(&mut flight, &mut NoRecorder, usize::MAX);
      let result = mission.flip_result(&flight);
      // A runaway counts as a failure, never as missing.
      assert_eq!(status, PhaseStatus::Ended, "{trajectory}");
      assert!(result.success, "{trajectory}: {result:?}");
      assert!(result.gimbal_angle_margin > 0.3, "{trajectory}");
      beyond_linear_slosh +=
        u32::from(result.monitor.slosh_displacement > limit);
      assert_eq!(result.summary.slosh_held_time, 0.0);
    }
    // The liquid stays in the range in which the slosh model is linear.
    assert_eq!(beyond_linear_slosh, 0);
  }

  /// Twenty dispersed landings with the same seed. Success is what
  /// `LandingResult::success` says: at the height of the arms or at rest no
  /// more than 3 m above, within 3 m, 1.5 m/s vertical, 0.5 m/s sideways, 2
  /// degrees and 1 degree per second, engines burning, no tank dry. Two of
  /// the twenty fail, and both for the sideways speed alone, 0.52 and 0.53
  /// m/s: the horizontal loop is still closing when the vehicle arrives.
  #[cfg_attr(debug_assertions, ignore = "twenty flights: run in release")]
  #[test]
  fn twenty_dispersed_landings()
  {
    let mission = mission();
    let tolerance = mission.configuration.landing.tolerance;
    let mut failed = Vec::new();
    for trajectory in 0..20
    {
      let mut flight = mission.start_landing(Some(trajectory));
      let status =
        mission.fly_landing(&mut flight, &mut NoRecorder, usize::MAX);
      let result = mission.landing_result(&flight);
      assert_eq!(status, PhaseStatus::Ended, "{trajectory}");
      assert!(!result.cut_off && !result.ran_dry, "{trajectory}");
      // Everything but the sideways speed holds in every copy.
      assert!(result.position_error < tolerance.position, "{trajectory}");
      assert!(result.descent_speed.abs() < tolerance.vertical_speed);
      assert!(result.tilt < 0.5 * tolerance.tilt, "{trajectory}");
      assert!(result.angular_rate < 0.2 * tolerance.angular_rate);
      assert!(result.height < 0.1 * tolerance.height, "{trajectory}");
      assert!(result.sideways_speed < 1.1 * tolerance.sideways_speed);
      assert!(result.propellant_left > 3.0e3, "{trajectory}");
      if !result.success
      {
        failed.push(trajectory);
      }
    }
    assert_eq!(failed, [11, 17]);
  }

  /// From 600 m/s at 6 km, where the webcasts put the booster, a burn planned
  /// at half thrust must begin at once and lasts too long: the tanks run dry.
  /// Planned at nine tenths it stops at the arms. Then only the sideways speed
  /// misses its tolerance, 0.508 of 0.5 m/s.
  #[cfg_attr(debug_assertions, ignore = "two whole flights: run in release")]
  #[test]
  fn a_fast_start_needs_more_than_the_planned_half_thrust()
  {
    let fly = |throttle: f64| {
      let mut config = configuration();
      config.landing.start_position[2] = 6000.0;
      config.landing.start_velocity[2] = -600.0;
      config.landing.first_throttle = throttle;
      let mission = mission_of(config);
      fly_landing_of(&mission, mission.start_landing(None)).result
    };
    let half = fly(0.5);
    assert_eq!(half.status, PhaseStatus::Ended);
    assert!(!half.success && half.ran_dry);
    let ignition = half.ignition.unwrap();
    assert!(ignition.height > 4000.0 && ignition.descent_speed > 500.0);
    assert!(half.descent_speed > 50.0, "{}", half.descent_speed);
    let nearly_full = fly(0.9);
    assert!(!nearly_full.ran_dry && !nearly_full.success);
    assert!(nearly_full.descent_speed.abs() < 0.2);
    assert!(nearly_full.position_error < 3.0);
    assert!(nearly_full.sideways_speed < 0.6, "{}", nearly_full.sideways_speed);
    assert!(nearly_full.propellant_left > 2.0e3);
  }

  /// The gains of the attitude loop in the fall and the burn against the
  /// linear analysis of the vehicle with slosh, bending, gimbals, filter and
  /// delay: at least 40 degrees and a factor of four from ignition to the end.
  #[test]
  fn the_landing_loop_has_margins_through_the_burn()
  {
    let (data, booster) = starship();
    let vehicle = &booster.vehicle;
    let flown = nominal_landing();
    let control = ControlDesign::new(
      &super_heavy::landing_gains(), &data.unpublished,
      super_heavy::CONTROL_PERIOD).unwrap();
    let ignition = flown.result.ignition.unwrap().time;
    let (mut least_phase, mut least_gain) = (f64::INFINITY, f64::INFINITY);
    // One second after ignition the thrust has built up.
    for sample in flown.samples.iter()
      .filter(|sample| sample.state.time > ignition + 1.0).step_by(100)
    {
      let state = &sample.state;
      let thrust = sample.thrust[0];
      let plane = PitchPlane::new(vehicle, &Loading
      {
        tank_masses: state.propellant[..vehicle.tanks.len()].to_vec(),
        thrust,
        gimballed_thrust: thrust,
        drag: 0.0,
      }, None).unwrap();
      let margins = PitchLoop { plane, control: control.clone() }.margins();
      assert_eq!(margins.unstable_poles, 0);
      least_phase = least_phase.min(margins.phase_margin().unwrap());
      least_gain = least_gain.min(margins.gain_margins().0.unwrap());
      assert!(margins.gain_margins().1.is_none());
    }
    let degrees = least_phase.to_degrees();
    assert!(degrees > 40.0 && least_gain > 4.0, "{degrees} {least_gain}");
  }

  /// And what the horizontal loop cannot do. In the median wind of Kennedy
  /// Space Center from the west, the nearest that the library has to the
  /// coast of Texas, the vehicle arrives upright and at rest in the vertical,
  /// but more than 10 m from the arms.
  #[cfg_attr(debug_assertions, ignore = "a whole flight: run in release")]
  #[test]
  fn a_median_wind_carries_the_landing_off_the_arms()
  {
    let mut environment = calm();
    environment.wind = Some(kennedy_launch_wind(
      WindPercentile::Fifty, 270.0_f64.to_radians(), 0.0).unwrap());
    let mission = BoosterReturn::new(
      &starship().1.vehicle, environment, configuration()).unwrap();
    let flown = fly_landing_of(&mission, mission.start_landing(None));
    let result = &flown.result;
    assert_eq!(result.status, PhaseStatus::Ended);
    assert!(!result.success && !result.ran_dry && !result.cut_off);
    assert!(result.position_error > 10.0 && result.position_error < 20.0,
      "{}", result.position_error);
    assert!(result.descent_speed.abs() < 0.2);
    assert!(result.tilt < 0.02, "{}", result.tilt);
  }

  /// Same seed and trajectory, same draw; another trajectory, another draw;
  /// no standard deviation, the nominal start; nothing beyond three standard
  /// deviations; and the two segments of one copy draw different numbers.
  #[test]
  fn the_draw_is_repeatable_and_bounded()
  {
    let dispersions = super_heavy::landing_dispersions::<f64>();
    let draw = |trajectory: u32| {
      StartDraw::sample(&dispersions, super_heavy::SEED, trajectory)
    };
    assert_eq!(draw(3), draw(3));
    assert_ne!(draw(3), draw(4));
    assert_ne!(draw(3), draw(3 + LANDING_TRAJECTORY_OFFSET));
    assert_eq!(
      StartDraw::sample(&StartDispersions::<f64>::none(), 7, 3),
      StartDraw::nominal());
    let mut greatest: f64 = 0.0;
    for trajectory in 0..2000
    {
      let draw = draw(trajectory);
      for i in 0..3
      {
        greatest = greatest
          .max((draw.position[i] / dispersions.position[i]).abs())
          .max((draw.velocity[i] / dispersions.velocity[i]).abs())
          .max((draw.attitude[i] / dispersions.attitude).abs());
      }
      greatest = greatest
        .max(((draw.flight.thrust - 1.0) / dispersions.thrust).abs())
        .max(((draw.propellant - 1.0) / dispersions.propellant).abs());
      assert!(draw.flight.is_valid(33));
    }
    // 22000 numbers: some reach the bound of three, none passes it.
    // The division by the deviation rounds.
    close(greatest, LARGEST_DEVIATION, 1.0e-14);
    // A dispersed start is where its draw puts it.
    let mission = mission();
    let (nominal, moved) =
      (mission.start_landing(None), mission.start_landing(Some(5)));
    let shift = norm(&subtract(
      &moved.state.motion.position, &nominal.state.motion.position));
    let drawn = draw(5 + LANDING_TRAJECTORY_OFFSET);
    assert!((shift - norm(&drawn.position)).abs() < 0.5, "{shift}");
    // The rotation (1, theta / 2), normalized, turns by 2 atan(theta / 2).
    let turned = angle_between(
      &nominal.state.motion.quaternion, &moved.state.motion.quaternion);
    close(turned, 2.0 * (0.5 * norm(&drawn.attitude)).atan(), 1.0e-9);
    assert!(moved.state.propellant[0] != nominal.state.propellant[0]);
  }

  /// The start is given for the centre of mass, whatever the liquid does.
  #[test]
  fn the_start_is_that_of_the_centre_of_mass()
  {
    let mission = mission();
    let flight = mission.start_landing(None);
    let landing = &mission.configuration.landing;
    let truth = NavigationState
    {
      time: 0.0,
      position: flight.state.motion.position,
      velocity: flight.state.motion.velocity,
      air_relative_velocity: [0.0; 3],
      quaternion: flight.state.motion.quaternion,
      angular_velocity: [0.0; 3],
      mass: 0.0, altitude: 0.0, ambient_pressure: 0.0, dynamic_pressure: 0.0,
      mach: 0.0,
    };
    // O is below the centre of mass by its station, 21.2 m, nose up.
    let origin = relative_state(
      &mission.environment.planet, mission.landing_site(), &truth);
    close(landing.start_position[2] - origin.height, 21.2, 0.01);
    let sample = &nominal_landing().samples[0];
    let relative = relative_state(
      &mission.environment.planet, mission.landing_site(),
      &sample.navigation);
    close(relative.height, landing.start_position[2], 1.0e-9);
    close(-dot(&relative.velocity, &relative.up),
      -landing.start_velocity[2], 1.0e-12);
    close(sample.mass, 431.0e3, 1.0e-9);
    // The flip starts with the nose along the velocity over the ground.
    let sample = &nominal_flip().samples[0];
    close(sample.mass, 685.0e3 + 1.0e3, 1.0e-9);
    close(norm(&sample.navigation.air_relative_velocity),
      super_heavy::STAGING_SPEED, 1.0e-9);
    assert!(sample.aerodynamic_angles.angle_of_attack.abs() < 1.0e-9);
  }

  /// What cannot fly is refused, with the name of what is wrong.
  #[test]
  fn configurations_that_cannot_fly_are_refused()
  {
    use BoosterReturnError::*;
    let vehicle = &starship().1.vehicle;
    let refused = |change: &dyn Fn(&mut BoosterReturnConfiguration<f64>)| {
      let mut config = configuration();
      change(&mut config);
      BoosterReturn::new(vehicle, calm(), config).err()
    };
    assert_eq!(refused(&|_| {}), None);
    assert_eq!(refused(&|c| c.flip.speed = 0.0), Some(NotPositive("flip.speed")));
    assert_eq!(refused(&|c| c.flip.speed = f64::NAN),
      Some(NotPositive("flip.speed")));
    assert_eq!(refused(&|c| c.flip.turn_angle = 0.0),
      Some(OutOfRange("flip.turn_angle")));
    assert_eq!(refused(&|c| c.flip.turn_angle = 7.0),
      Some(OutOfRange("flip.turn_angle")));
    assert_eq!(refused(&|c| c.flip.turn_axis = [0.0; 3]),
      Some(OutOfRange("flip.turn_axis")));
    assert_eq!(refused(&|c| c.flip.start.altitude = f64::INFINITY),
      Some(OutOfRange("flip.start")));
    assert_eq!(refused(&|c| c.flip.engine_count = 0), Some(Engines));
    // The outer twenty engines do not turn.
    assert_eq!(refused(&|c| c.flip.engine_count = 14), Some(Engines));
    assert_eq!(refused(&|c| c.landing.first_engine_count = 34), Some(Engines));
    assert_eq!(refused(&|c| c.landing.second_engine_count = 14), Some(Engines));
    assert_eq!(refused(&|c| c.flip.throttle = 0.3),
      Some(OutOfRange("flip.throttle")));
    assert_eq!(refused(&|c| c.flip.propellant[0] = 1.0), Some(Propellant));
    assert_eq!(refused(&|c| c.landing.propellant[2] = 1.0e9), Some(Propellant));
    assert_eq!(refused(&|c| c.landing.start_position[2] = -1.0),
      Some(NotPositive("landing.start_position")));
    assert_eq!(refused(&|c| c.landing.first_throttle = 0.2),
      Some(LandingLaw("burn")));
    assert_eq!(refused(&|c| c.landing.arrival_speed = 0.0),
      Some(LandingLaw("burn")));
    assert_eq!(refused(&|c| c.landing.greatest_tilt = 2.0),
      Some(LandingLaw("guidance")));
    assert_eq!(refused(&|c| c.landing.least_sideways_time = 1.0),
      Some(LandingLaw("guidance")));
    assert_eq!(refused(&|c| c.landing.control.steps_per_period = 0),
      Some(NotPositive("steps_per_period")));
    assert_eq!(refused(&|c| c.flip.control.control_period = -0.02),
      Some(NotPositive("control_period")));
    assert_eq!(refused(&|c| c.landing.tolerance.tilt = 0.0),
      Some(NotPositive("tolerance.tilt")));
    assert_eq!(refused(&|c| c.landing_dispersions.dry_mass = 0.4),
      Some(OutOfRange("dispersions")));
    assert_eq!(refused(&|c| c.flip_dispersions.attitude = -1.0),
      Some(OutOfRange("dispersions")));
  }

  /// The drag areas that the landing law is given are those of the vehicle
  /// model: with the engines off, the force of the fall over the dynamic
  /// pressure; with them on, a third of it, because the jets fill the base.
  #[test]
  fn the_drag_areas_are_those_of_the_model()
  {
    let landing = configuration().landing;
    let sample = &nominal_landing().samples[0];
    let model = sample.specific_force[0] * sample.mass
      / sample.navigation.dynamic_pressure;
    let air = us_standard_atmosphere_1976::<f64>().state_at_altitude(4060.0);
    close(
      tail_first_drag_area(&starship().1.vehicle, &air, 380.0, 0.0, 0.0)
        .unwrap(), model, 1.0e-6);
    close(landing.falling_drag_area, 92.0, 5.0e-3);
    close(landing.burning_drag_area, 33.9, 5.0e-3);
    close(landing.broadside_drag_area, 972.0, 5.0e-3);
    assert_eq!(
      tail_first_drag_area(&starship().1.vehicle, &air, 380.0, -1.0, 1.0),
      None);
  }
}
