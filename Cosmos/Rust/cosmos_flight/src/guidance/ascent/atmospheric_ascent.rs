//! Vertical rise, pitch-over and gravity turn.
//! Derivation note, section 5. C++ twin: `AtmosphericAscent.h`.

use super::steering::attitude_along;
use super::throttle_limits::{limited_throttle, LoadLimits, ThrottleCommand};
use super::{positive, AscentGuidanceError};
use crate::guidance::attitude_reference::closest_perpendicular;
use crate::guidance::engine_capability::EngineCapability;
use crate::guidance::navigation_state::NavigationState;
use cosmos_atmosphere::planet::{
  east_north_up, geodetic_position, gravitational_acceleration,
  surface_frame_velocity, Planet,
};
use cosmos_dynamics::attitude_control::AttitudeCommand;
use cosmos_numerical::field::RealField;
use cosmos_numerical::interpolation::fixed_table::FixedTable;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, add_scaled, cross, dot, norm, scale, subtract, zero_vector, Vector3,
};

/// The knots a pitch table can hold.
pub const PITCH_TABLE_CAPACITY: usize = 16;

/// How far beyond the angle of one step a target may lie and still count as
/// reached, in machine epsilons: the rounding of the angle between two unit
/// vectors. Chosen, not physics.
pub const ARRIVAL_TOLERANCE_IN_EPSILONS: f64 = 8.0;

/// What follows the vertical rise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PitchProgram<T: RealField>
{
  /// Tilt the thrust to `kick_angle` in rad from the vertical, hold it until
  /// the velocity has turned there too, then thrust along the velocity relative
  /// to the air.
  GravityTurn { kick_angle: T },
  /// The angle of the thrust from the vertical in rad against the speed
  /// relative to the air in m/s.
  Table(FixedTable<T, PITCH_TABLE_CAPACITY>),
}

/// The settings of the ascent through the atmosphere.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AscentProgram<T: RealField>
{
  /// rad, clockwise from north, of the launch plane relative to the ground.
  /// `LaunchAzimuth::relative_azimuth` gives it.
  pub downrange_azimuth: T,
  /// m/s, relative to the air. The vertical rise ends here.
  pub pitch_over_speed: T,
  /// rad/s. The commanded direction never turns faster, once off the vertical.
  pub largest_turn_rate: T,
  pub pitch: PitchProgram<T>,
  pub limits: LoadLimits<T>,
}

impl<T: RealField> AscentProgram<T>
{
  /// A kick angle lies between 0 and a right angle, both excluded; the angles
  /// of a table lie between 0 and pi.
  pub fn new(
    downrange_azimuth: T,
    pitch_over_speed: T,
    largest_turn_rate: T,
    pitch: PitchProgram<T>,
    limits: LoadLimits<T>) -> Result<Self, AscentGuidanceError>
  {
    if !downrange_azimuth.is_finite()
    {
      return Err(AscentGuidanceError::OutOfRange("downrange_azimuth"));
    }
    match &pitch
    {
      PitchProgram::GravityTurn { kick_angle } =>
      {
        let right_angle = T::from_f64(0.5) * T::pi();
        if !(*kick_angle > T::zero() && *kick_angle < right_angle)
        {
          return Err(AscentGuidanceError::OutOfRange("kick_angle"));
        }
      }
      PitchProgram::Table(table) =>
      {
        for &angle in table.ordinates()
        {
          if !(angle >= T::zero() && angle <= T::pi())
          {
            return Err(AscentGuidanceError::OutOfRange("pitch table"));
          }
        }
      }
    }
    Ok(Self
    {
      downrange_azimuth,
      pitch_over_speed: positive(pitch_over_speed, "pitch_over_speed")?,
      largest_turn_rate: positive(largest_turn_rate, "largest_turn_rate")?,
      pitch,
      limits,
    })
  }
}

/// Where the ascent is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AscentPhase
{
  VerticalRise,
  PitchOver,
  GravityTurn,
  PitchTable,
}

/// What the law remembers from call to call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AscentMemory<T: RealField>
{
  pub phase: AscentPhase,
  /// The last commanded direction of the thrust, a unit vector, inertial
  /// components. Not used in the vertical rise.
  pub direction: Vector3<T>,
  /// s, of the last call.
  pub time: T,
}

impl<T: RealField> AscentMemory<T>
{
  /// Before the first call, at a time in s.
  pub fn on_the_pad(time: T) -> Self
  {
    Self
    {
      phase: AscentPhase::VerticalRise,
      direction: [T::zero(), T::zero(), T::one()],
      time,
    }
  }
}

/// What the ascent asks for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AscentCommand<T: RealField>
{
  pub attitude: AttitudeCommand<T>,
  /// Where the thrust axis points, a unit vector, inertial components.
  pub direction: Vector3<T>,
  /// 1/s, its time derivative. Between two calls the direction may be carried
  /// on with it.
  pub direction_rate: Vector3<T>,
  pub throttle: ThrottleCommand<T>,
}

/// The attitude and the throttle of the ascent, once per control period.
///
/// Uses the time, position, air-relative velocity, mass and pressures of
/// `navigation`. In the vertical rise the command is the local vertical, in the
/// pitch-over a fixed angle from it in the launch plane, in the gravity turn
/// the direction of the velocity relative to the air, so that the vehicle flies
/// without an angle of attack while gravity turns its path, Wie Eqs. (4.21).
/// The command follows these no faster than the program allows, Eq. (5.10).
/// Without air-relative velocity the last direction stands.
pub fn atmospheric_ascent<T: RealField>(
  program: &AscentProgram<T>,
  engines: &EngineCapability<T>,
  planet: &Planet<T>,
  navigation: &NavigationState<T>,
  memory: &AscentMemory<T>) -> (AscentCommand<T>, AscentMemory<T>)
{
  let zero = T::zero();
  let position = &navigation.position;
  let velocity = &navigation.air_relative_velocity;
  let speed = norm(velocity);
  // The planet is a figure of revolution, so inertial components do.
  let [east, north, up] = east_north_up(&geodetic_position(planet, position));
  let azimuth = program.downrange_azimuth;
  let downrange =
    add_scaled(&scale(&north, azimuth.cosine()), azimuth.sine(), &east);
  let plane_normal = cross(&up, &downrange);

  let mut phase = memory.phase;
  if phase == AscentPhase::VerticalRise && speed >= program.pitch_over_speed
  {
    phase = match program.pitch
    {
      PitchProgram::GravityTurn { .. } => AscentPhase::PitchOver,
      PitchProgram::Table(_) => AscentPhase::PitchTable,
    };
  }
  if let (AscentPhase::PitchOver, PitchProgram::GravityTurn { kick_angle }) =
    (phase, &program.pitch)
  {
    let turned = dot(velocity, &downrange).arctangent_2(dot(velocity, &up));
    if turned >= *kick_angle
    {
      phase = AscentPhase::GravityTurn;
    }
  }

  let (direction, direction_rate) = if phase == AscentPhase::VerticalRise
  {
    (up, surface_frame_velocity(planet, &up))
  }
  else
  {
    let tilted = |angle: T|
      add_scaled(&scale(&up, angle.cosine()), angle.sine(), &downrange);
    let target = match (phase, &program.pitch)
    {
      (AscentPhase::PitchOver, PitchProgram::GravityTurn { kick_angle }) =>
        tilted(*kick_angle),
      (AscentPhase::PitchTable, PitchProgram::Table(table)) =>
        tilted(table.value(speed)),
      _ if speed > zero => scale(velocity, T::one() / speed),
      _ => memory.direction,
    };
    let elapsed = (navigation.time - memory.time).maximum(zero);
    let step = follow(
      &memory.direction, &target, program.largest_turn_rate * elapsed);
    let largest_rate = program.largest_turn_rate;
    let rate = if !step.arrived && elapsed > zero
    {
      // Not so fast that the command, carried on with this rate for another
      // period, would pass the target.
      scale(&step.tangent, largest_rate.minimum(step.left / elapsed))
    }
    else if !step.arrived
    {
      zero_vector()
    }
    else if phase == AscentPhase::PitchOver
    {
      surface_frame_velocity(planet, &step.direction)
    }
    else if phase == AscentPhase::GravityTurn && speed > zero
    {
      let turning =
        gravity_turn_rate(planet, position, velocity, &step.direction, speed);
      shortened(&turning, largest_rate)
    }
    else if elapsed > zero
    {
      scale(&step.tangent, step.angle / elapsed)
    }
    else
    {
      zero_vector()
    };
    (step.direction, rate)
  };

  let command = AscentCommand
  {
    attitude: attitude_along(&direction, &direction_rate, &plane_normal),
    direction,
    direction_rate,
    throttle: limited_throttle(
      &program.limits,
      engines,
      navigation.mass,
      navigation.ambient_pressure,
      navigation.dynamic_pressure),
  };
  (command, AscentMemory { phase, direction, time: navigation.time })
}

/// One step of a direction toward another.
struct Step<T: RealField>
{
  direction: Vector3<T>,
  /// rad, turned in this step, and left after it.
  angle: T,
  left: T,
  /// The unit vector along the turn, perpendicular to the new direction.
  tangent: Vector3<T>,
  arrived: bool,
}

/// Turns the unit vector `from` toward the unit vector `toward` by at most
/// `largest_angle` in rad, Eq. (5.10).
fn follow<T: RealField>(
  from: &Vector3<T>,
  toward: &Vector3<T>,
  largest_angle: T) -> Step<T>
{
  let whole = norm(&cross(from, toward)).arctangent_2(dot(from, toward));
  let rounding =
    T::from_f64(ARRIVAL_TOLERANCE_IN_EPSILONS) * T::machine_epsilon();
  let arrived = whole <= largest_angle + rounding;
  let angle = whole.minimum(largest_angle);
  let across = closest_perpendicular(from, toward);
  let (sine, cosine) = (angle.sine(), angle.cosine());
  Step
  {
    direction: if arrived
    {
      *toward
    }
    else
    {
      add_scaled(&scale(from, cosine), sine, &across)
    },
    angle,
    left: whole - angle,
    tangent: add_scaled(&scale(&across, cosine), -sine, from),
    arrived,
  }
}

/// 1/s, the rate in inertial components at which gravity turns the velocity
/// relative to the air, Eq. (5.3). There is one `Omega x v` in it, not the two
/// of the Coriolis acceleration, because the frame of the command does not
/// rotate.
fn gravity_turn_rate<T: RealField>(
  planet: &Planet<T>,
  position: &Vector3<T>,
  velocity: &Vector3<T>,
  direction: &Vector3<T>,
  speed: T) -> Vector3<T>
{
  let inertial = add(velocity, &surface_frame_velocity(planet, position));
  let acceleration = subtract(
    &gravitational_acceleration(planet, position),
    &surface_frame_velocity(planet, &inertial));
  let across = add_scaled(
    &acceleration, -dot(&acceleration, direction), direction);
  scale(&across, T::one() / speed)
}

/// The vector, or the one of the length `largest` along it if it is longer.
pub(super) fn shortened<T: RealField>(
  vector: &Vector3<T>,
  largest: T) -> Vector3<T>
{
  let size = norm(vector);
  if size > largest
  {
    scale(vector, largest / size)
  }
  else
  {
    *vector
  }
}
