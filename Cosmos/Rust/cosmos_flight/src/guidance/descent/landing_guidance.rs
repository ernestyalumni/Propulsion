//! The landing law: thrust direction and throttle from ignition to the ground.
//!
//! Section 8 of `documents/derivations/EntryAndLandingGuidance.md`. The
//! vertical thrust is constant and stops the vehicle at its target; the
//! horizontal thrust brings it over the target with a path of fourth degree
//! and vanishes there, so that the vehicle stands upright.

use super::belly_flop::nose_of;
use super::landing_burn::LandingBurn;
use super::landing_site::RelativeState;
use super::{not_negative, positive, within, DescentError};
use crate::guidance::engine_capability::EngineCapability;
use crate::guidance::navigation_state::NavigationState;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, add_scaled, cross, dot, hamilton_product, matrix_vector_product, norm,
  normalized_quaternion, rotation_matrix, scale, subtract, zero_vector,
  Quaternion, Vector3};

/// The argument below which the drag share is computed from its series.
pub const SERIES_LIMIT: f64 = 1.0e-2;
/// Where a vehicle comes down that brakes its horizontal speed evenly, over
/// that speed times the time to go: equation (8.8).
pub const NATURAL_RANGE: f64 = 0.4;
/// The horizontal deceleration on the way there, over the mean one: now, and at
/// its greatest a quarter of the burn later.
pub const NATURAL_START: f64 = 1.2;
pub const NATURAL_PEAK: f64 = 1.35;
/// The greatest braking on the way to an aim point that the vehicle would reach
/// or not quite reach by itself, over the distance to it divided by the square
/// of the time to go, is never more than this: equation (8.10).
pub const AIM_PEAK: f64 = 4.0;

/// A stop on the vertical at constant deceleration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VerticalStop<T: RealField>
{
  /// s, until the final speed is reached.
  pub time: T,
  /// m/s^2, upward; negative when the vehicle has to become faster.
  pub deceleration: T,
}

/// Equation (8.5): from a descent speed to a final one, both in m/s downward,
/// over a distance in m. A vehicle that rises counts as one at rest.
pub fn vertical_stop<T: RealField>(
  distance: T,
  descent_speed: T,
  final_speed: T) -> VerticalStop<T>
{
  let zero = T::zero();
  let two = T::from_f64(2.0);
  let speed = descent_speed.maximum(zero);
  if !(distance > zero)
  {
    return VerticalStop { time: zero, deceleration: zero };
  }
  VerticalStop {
    time: two * distance / (speed + final_speed),
    deceleration:
      (speed * speed - final_speed * final_speed) / (two * distance),
  }
}

/// m/s^2, the horizontal thrust per mass now that brings the vehicle over a
/// point `to_aim` m away, at rest and with no horizontal thrust, in
/// `time_to_go` s: equation (8.6). `velocity` in m/s. Horizontal vectors.
pub fn sideways_demand<T: RealField>(
  to_aim: &Vector3<T>,
  velocity: &Vector3<T>,
  time_to_go: T) -> Vector3<T>
{
  let rate = T::one() / time_to_go;
  add_scaled(
    &scale(to_aim, T::from_f64(12.0) * rate * rate),
    -T::from_f64(6.0) * rate,
    velocity)
}

/// Whether engines that give `thrust` m/s^2 per mass can bring the vehicle from
/// here to rest on the ground, wherever it comes down: equation (8.18). A
/// vehicle slower than the touchdown speed is let go, which takes no thrust.
/// `height` in m, speeds in m/s, `weight` the gravity in m/s^2.
pub fn can_finish<T: RealField>(
  height: T,
  descent_speed: T,
  sideways_speed: T,
  touchdown_speed: T,
  weight: T,
  thrust: T) -> bool
{
  let stop = vertical_stop(height, descent_speed, touchdown_speed);
  let upward = (weight + stop.deceleration).maximum(T::zero());
  let sideways = T::from_f64(NATURAL_PEAK) * sideways_speed / stop.time;
  upward * upward + sideways * sideways <= thrust * thrust
}

/// The share of the present drag that the thrust may leave out so that it stays
/// constant to the end: equation (8.15). `argument` is
/// `density area distance / mass`, zero or more.
pub fn drag_share<T: RealField>(argument: T) -> T
{
  let (one, half) = (T::one(), T::from_f64(0.5));
  if argument < T::from_f64(SERIES_LIMIT)
  {
    let cube = argument * argument * argument;
    half - argument / T::from_f64(12.0) + cube / T::from_f64(720.0)
  }
  else
  {
    one / argument - one / (argument.exponential() - one)
  }
}

/// The attitude that turns the nose from where `quaternion` has it to `nose`,
/// a unit vector in inertial components, by the shortest way: equation (8.26).
/// Half a turn is made about the pitch axis of the body.
pub fn attitude_by_shortest_turn<T: RealField>(
  quaternion: &Quaternion<T>,
  nose: &Vector3<T>) -> Quaternion<T>
{
  let now = nose_of(quaternion);
  let scalar = T::one() + dot(&now, nose);
  let turn = if scalar > T::machine_epsilon().square_root()
  {
    let axis = cross(&now, nose);
    [scalar, axis[0], axis[1], axis[2]]
  }
  else
  {
    let pitch_axis = matrix_vector_product(
      &rotation_matrix(quaternion), &[T::zero(), T::one(), T::zero()]);
    [T::zero(), pitch_axis[0], pitch_axis[1], pitch_axis[2]]
  };
  normalized_quaternion(
    &hamilton_product(&normalized_quaternion(&turn), quaternion))
}

/// The parameters of the landing law that do not concern the engines.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandingGuidance<T: RealField>
{
  /// rad, the greatest angle between thrust and vertical at any time.
  pub greatest_tilt: T,
  /// rad, the greatest such angle at touchdown.
  pub touchdown_tilt: T,
  /// rad/s, at which the allowed tilt grows with the time to touchdown.
  pub tilt_rate: T,
  /// s, `T_m` of section 8.8: the gains stop growing when the time to go falls
  /// to this. The attitude loop must follow `sqrt(12) / T_m` rad/s.
  pub least_time_to_go: T,
  /// rad, the angle between nose and demanded thrust at which the turn at the
  /// beginning of the burn is over.
  pub alignment_angle: T,
  /// s, the same as `least_time_to_go` for the horizontal part alone, and not
  /// below it: the gains on the horizontal position and velocity stop growing
  /// when the time to go falls to this. Thrust is turned by turning the body,
  /// so `sqrt(12)` over this time must stay well below the bandwidth of the
  /// attitude loop; the vertical part goes through the throttle and may be
  /// quicker. Section 8.8.
  pub least_sideways_time: T,
}

impl<T: RealField> LandingGuidance<T>
{
  /// In the units of the fields. Tilts below a right angle.
  pub fn new(
    greatest_tilt: T,
    touchdown_tilt: T,
    tilt_rate: T,
    least_time_to_go: T,
    alignment_angle: T) -> Result<Self, DescentError<T>>
  {
    let right_angle = T::pi() / T::from_f64(2.0);
    if !(greatest_tilt < right_angle)
    {
      return Err(DescentError::OutOfRange("greatest_tilt"));
    }
    Ok(Self {
      greatest_tilt: positive(greatest_tilt, "greatest_tilt")?,
      touchdown_tilt:
        within(touchdown_tilt, T::zero(), greatest_tilt, "touchdown_tilt")?,
      tilt_rate: not_negative(tilt_rate, "tilt_rate")?,
      least_time_to_go: positive(least_time_to_go, "least_time_to_go")?,
      alignment_angle: within(
        positive(alignment_angle, "alignment_angle")?, T::zero(), T::pi(),
        "alignment_angle")?,
      least_sideways_time: least_time_to_go,
    })
  }

  /// The same law with horizontal gains that stop growing `time` s before the
  /// target, for a body that turns more slowly than the throttle answers.
  /// `time` must be finite and not below `least_time_to_go`.
  pub fn with_least_sideways_time(
    self,
    time: T) -> Result<Self, DescentError<T>>
  {
    if !(time >= self.least_time_to_go && time.is_finite())
    {
      return Err(DescentError::OutOfRange("least_sideways_time"));
    }
    Ok(Self { least_sideways_time: time, ..self })
  }
}

/// What the law remembers between calls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandingMemory<T: RealField>
{
  /// The nose has come round to the thrust that is asked for.
  pub turned: bool,
  /// The switch to the second engines has been made.
  pub second_engines: bool,
  /// The present target is the gate, not the ground.
  pub toward_gate: bool,
  /// The last seconds of section 8.8 have begun for the present target.
  pub tracking: bool,
  /// m/s^2, the deceleration kept for them.
  pub deceleration: T,
  /// m, horizontal, from the site to the point that the law aims at.
  pub aim_offset: Vector3<T>,
  /// The engines are off for good.
  pub cut_off: bool,
}

impl<T: RealField> LandingMemory<T>
{
  /// At ignition.
  pub fn new() -> Self
  {
    Self {
      turned: false,
      second_engines: false,
      toward_gate: false,
      tracking: false,
      deceleration: T::zero(),
      aim_offset: zero_vector(),
      cut_off: false,
    }
  }
}

impl<T: RealField> Default for LandingMemory<T>
{
  fn default() -> Self
  {
    Self::new()
  }
}

/// What the law asks for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandingCommand<T: RealField>
{
  /// Body to inertial; the nose along `thrust_direction`.
  pub quaternion: Quaternion<T>,
  /// Unit vector, inertial components.
  pub thrust_direction: Vector3<T>,
  /// Of the engines in use; zero when they are off.
  pub throttle: T,
  /// The second engines are the ones in use.
  pub second_engines: bool,
  /// s, to the ground.
  pub time_to_touchdown: T,
  /// m/s^2, the thrust per mass that the law would like, before the limits.
  pub demand: T,
  /// m, horizontal, from the site to the point aimed at: zero when the site is
  /// within reach, otherwise by how much the landing will miss it.
  pub aim_offset: Vector3<T>,
  /// The demand is below the least thrust of the engines in use.
  pub below_least_thrust: bool,
  /// The demand is above the greatest thrust of the engines in use.
  pub above_greatest_thrust: bool,
  /// The demand leans further than the tilt allows.
  pub beyond_tilt: bool,
}

/// A point on the vertical of the site, and how to arrive there.
#[derive(Clone, Copy)]
pub(super) struct Target<T: RealField>
{
  /// m above the site.
  pub(super) height: T,
  /// m/s downward.
  pub(super) descent_speed: T,
  /// s, from there to the ground.
  pub(super) time_after: T,
}

impl<T: RealField> Target<T>
{
  /// The site, on the ground.
  fn ground(burn: &LandingBurn<T>) -> Self
  {
    Self {
      height: T::zero(),
      descent_speed: burn.touchdown_speed,
      time_after: T::zero(),
    }
  }

  /// Equation (8.17): where the second engines take over at their reference
  /// throttle. `None` without a change of engines, or when the second ones
  /// cannot slow the vehicle down. `weight` is the gravity in m/s^2.
  fn gate(
    burn: &LandingBurn<T>,
    navigation: &NavigationState<T>,
    weight: T) -> Option<Self>
  {
    let thrust = burn.second_engines.thrust(
      burn.second_throttle, navigation.ambient_pressure);
    let deceleration = thrust / navigation.mass - weight;
    if !burn.has_switch() || !(deceleration > T::zero())
    {
      return None;
    }
    let two = T::from_f64(2.0);
    let (first, last) = (burn.switch_speed, burn.touchdown_speed);
    let height = (first * first - last * last) / (two * deceleration);
    Some(Self {
      height,
      descent_speed: first,
      time_after: two * height / (first + last),
    })
  }

  /// What the law steers for when the burn begins here: the gate while the
  /// vehicle is above it, otherwise the ground.
  pub(super) fn first(
    burn: &LandingBurn<T>,
    relative: &RelativeState<T>,
    navigation: &NavigationState<T>) -> Self
  {
    let weight = -dot(&relative.gravity, &relative.up);
    match Self::gate(burn, navigation, weight)
    {
      Some(gate) if relative.height > gate.height => gate,
      _ => Self::ground(burn),
    }
  }
}

/// m, horizontal, inertial components: from the vehicle to where the law comes
/// down with the least sideways thrust when the burn begins here, equation
/// (8.8). The flight before the burn should bring the site there; section 9
/// says how far from there it may lie. Zero for a vehicle that has landed.
pub fn natural_displacement<T: RealField>(
  burn: &LandingBurn<T>,
  relative: &RelativeState<T>,
  navigation: &NavigationState<T>) -> Vector3<T>
{
  let up = &relative.up;
  let descent_speed = -dot(&relative.velocity, up);
  let target = Target::first(burn, relative, navigation);
  let time = vertical_stop(
    relative.height - target.height, descent_speed, target.descent_speed).time;
  scale(
    &add_scaled(&relative.velocity, descent_speed, up),
    T::from_f64(NATURAL_RANGE) * time)
}

/// What thrust should do for one target.
struct PlannedDemand<T: RealField>
{
  /// m/s^2, thrust per mass, the share of the drag already left out.
  demand: Vector3<T>,
  /// s, to the ground.
  time_to_touchdown: T,
}

impl<T: RealField> LandingGuidance<T>
{
  /// rad, the angle that the thrust may make with the vertical `time` s before
  /// touchdown: equation (8.23).
  pub fn tilt_limit(&self, time: T) -> T
  {
    (self.touchdown_tilt + self.tilt_rate * time).minimum(self.greatest_tilt)
  }

  /// m, the point at which the law aims, seen from the vehicle: the site, or
  /// the point on the way to it that the vehicle can reach standing upright.
  /// Equations (8.9), (8.10). `to_site` in m and `velocity` in m/s are
  /// horizontal, `level` is the vertical thrust per mass and `greatest` the
  /// greatest one in m/s^2, `time_to_go` in s.
  pub fn reachable_aim(
    &self,
    to_site: &Vector3<T>,
    velocity: &Vector3<T>,
    level: T,
    greatest: T,
    time_to_go: T) -> Vector3<T>
  {
    let square = time_to_go * time_to_go;
    let level = level.maximum(T::zero()).minimum(greatest);
    // The thrust that is asked for may turn no faster than the tilt rate.
    let braking = T::from_f64(NATURAL_START) * norm(velocity) / time_to_go;
    let size = (level * level + braking * braking).square_root();
    let steady = scale(velocity, T::from_f64(0.375) * time_to_go);
    let turning =
      self.tilt_rate * size * square * time_to_go / T::from_f64(48.0);
    let apart = subtract(to_site, &steady);
    let distance = norm(&apart);
    let aim = if distance > turning
    {
      add_scaled(&steady, turning / distance, &apart)
    }
    else
    {
      *to_site
    };
    no_longer(&aim, self.farthest_aim(level, greatest, time_to_go))
  }

  /// m, equation (8.10): on the way to a point no further than this the
  /// horizontal braking stays within the thrust and the tilt limit at half the
  /// time to go. `level` between zero and `greatest`, m/s^2; time in s.
  pub(super) fn farthest_aim(&self, level: T, greatest: T, time_to_go: T) -> T
  {
    let tilt = self.tilt_limit(time_to_go / T::from_f64(2.0));
    let authority = (level * tilt.tangent()).minimum(
      (greatest * greatest - level * level).maximum(T::zero()).square_root());
    authority * time_to_go * time_to_go / T::from_f64(AIM_PEAK)
  }

  /// Sections 8.2 to 8.6 and 8.8. `greatest` is the thrust per mass in m/s^2
  /// at the greatest throttle. The memory takes up the point aimed at and the
  /// beginning of the last seconds.
  fn planned_demand(
    &self,
    burn: &LandingBurn<T>,
    relative: &RelativeState<T>,
    navigation: &NavigationState<T>,
    target: &Target<T>,
    greatest: T,
    memory: &mut LandingMemory<T>) -> PlannedDemand<T>
  {
    let (zero, one, two) = (T::zero(), T::one(), T::from_f64(2.0));
    let up = &relative.up;
    let velocity = &relative.velocity;
    let horizontal = |vector: &Vector3<T>|
      add_scaled(vector, -dot(vector, up), up);
    let to_site = scale(&horizontal(&relative.position), -one);
    let descent_speed = -dot(velocity, up);
    let above = (relative.height - target.height).maximum(zero);
    let stop = vertical_stop(above, descent_speed, target.descent_speed);

    if !memory.tracking
    {
      memory.aim_offset = if stop.time > zero
      {
        let aim = self.reachable_aim(
          &to_site, &horizontal(velocity),
          stop.deceleration - dot(&relative.gravity, up), greatest,
          stop.time.maximum(self.least_sideways_time));
        subtract(&aim, &to_site)
      }
      else
      {
        zero_vector()
      };
      if !(stop.time > self.least_time_to_go)
      {
        memory.tracking = true;
        memory.deceleration = stop.deceleration.maximum(zero);
      }
    }
    let to_aim = add(&to_site, &horizontal(&memory.aim_offset));
    let (climb, time) = if memory.tracking
    {
      // Equations (8.19), (8.20).
      let floor = self.least_time_to_go;
      let reference = (target.descent_speed * target.descent_speed
        + two * memory.deceleration * above).square_root();
      let correction =
        T::from_f64(3.0) * (descent_speed - reference) / floor;
      (memory.deceleration + correction, floor)
    }
    else
    {
      (stop.deceleration, stop.time)
    };
    let mut demand = add_scaled(
      &sideways_demand(
        &to_aim, &horizontal(velocity),
        time.maximum(self.least_sideways_time)),
      climb, up);
    demand = subtract(&demand, &relative.gravity);

    // Equation (8.16).
    let air = &navigation.air_relative_velocity;
    let air_speed = norm(air);
    if air_speed > zero
    {
      let drag = navigation.dynamic_pressure * burn.burning_drag_area
        / navigation.mass;
      let to_go = norm(&add_scaled(&to_aim, -above, up));
      let argument = two * drag * to_go / (air_speed * air_speed);
      demand = add_scaled(
        &demand, drag * drag_share(argument) / air_speed, air);
    }
    PlannedDemand {
      demand, time_to_touchdown: stop.time + target.time_after }
  }
}

/// m/s^2, the thrust per mass at a throttle, not below zero.
pub(super) fn thrust_per_mass<T: RealField>(
  engines: &EngineCapability<T>,
  throttle: T,
  navigation: &NavigationState<T>) -> T
{
  (engines.thrust(throttle, navigation.ambient_pressure) / navigation.mass)
    .maximum(T::zero())
}

/// The vector, shortened to `length` when it is longer.
fn no_longer<T: RealField>(vector: &Vector3<T>, length: T) -> Vector3<T>
{
  let size = norm(vector);
  if size > length { scale(vector, length / size) } else { *vector }
}

/// m/s^2, the demand within the limits of tilt and thrust, the vertical part
/// first: equation (8.24). `least` and `greatest` thrust per mass in m/s^2,
/// `tilt` in rad.
fn limited_thrust<T: RealField>(
  demand: &Vector3<T>,
  up: &Vector3<T>,
  least: T,
  greatest: T,
  tilt: T) -> Vector3<T>
{
  let zero = T::zero();
  let vertical = dot(demand, up);
  let sideways = add_scaled(demand, -vertical, up);
  let size = norm(&sideways);
  let mut upward = vertical.maximum(least * tilt.cosine()).minimum(greatest);
  let room = (upward * tilt.tangent()).minimum(
    (greatest * greatest - upward * upward).maximum(zero).square_root());
  let kept = size.minimum(room);
  if upward * upward + kept * kept < least * least
  {
    upward = (least * least - kept * kept).square_root();
  }
  let part = if size > zero { kept / size } else { zero };
  add_scaled(&scale(up, upward), part, &sideways)
}

/// The attitude and the throttle for the landing burn, and the memory for the
/// next call. Call it from ignition until touchdown.
pub fn landing_guidance<T: RealField>(
  guidance: &LandingGuidance<T>,
  burn: &LandingBurn<T>,
  relative: &RelativeState<T>,
  navigation: &NavigationState<T>,
  memory: &LandingMemory<T>) -> (LandingCommand<T>, LandingMemory<T>)
{
  let zero = T::zero();
  let mut memory = *memory;
  let up = &relative.up;
  let height = relative.height;
  let descent_speed = -dot(&relative.velocity, up);
  let weight = -dot(&relative.gravity, up);
  let (mass, pressure) = (navigation.mass, navigation.ambient_pressure);

  if memory.cut_off || !(height > zero)
  {
    memory.cut_off = true;
    return (engines_off(navigation, up, &memory), memory);
  }

  // Which engines, and where they take the vehicle: section 8.7.
  let per_mass = |engines: &EngineCapability<T>, throttle: T|
    thrust_per_mass(engines, throttle, navigation);
  let touchdown_speed = burn.touchdown_speed;
  let sideways_speed =
    norm(&add_scaled(&relative.velocity, descent_speed, up));
  let second_can_finish = |throttle: T| can_finish(
    height, descent_speed, sideways_speed, touchdown_speed, weight,
    per_mass(&burn.second_engines, throttle));
  let mut target = Target::ground(burn);
  let mut toward_gate = false;
  if !memory.second_engines
  {
    if let Some(gate) = Target::gate(burn, navigation, weight)
    {
      // A vehicle that is still turning falls on. What it could do now says
      // nothing about what it can do when it stands.
      let above = height > gate.height;
      let finishes = second_can_finish(burn.second_throttle)
        || (!above && second_can_finish(burn.second_engines.maximum_throttle));
      if memory.turned && finishes
      {
        memory.second_engines = true;
        memory.tracking = false;
      }
      else if above
      {
        toward_gate = true;
        target = gate;
      }
    }
  }
  if toward_gate != memory.toward_gate
  {
    memory.toward_gate = toward_gate;
    memory.tracking = false;
  }

  let engines = if memory.second_engines { &burn.second_engines }
    else { &burn.first_engines };
  let least = per_mass(engines, engines.minimum_throttle);
  let greatest = per_mass(engines, engines.maximum_throttle);
  let plan = guidance.planned_demand(
    burn, relative, navigation, &target, greatest, &mut memory);

  // Section 8.9.
  let size = norm(&plan.demand);
  let below_least_thrust = size < least;
  if memory.turned && below_least_thrust && least > weight
    && !(descent_speed > zero)
  {
    memory.cut_off = true;
    return (engines_off(navigation, up, &memory), memory);
  }
  let tilt = guidance.tilt_limit(plan.time_to_touchdown);
  let vertical = dot(&plan.demand, up);
  let sideways = norm(&add_scaled(&plan.demand, -vertical, up));
  let thrust = limited_thrust(&plan.demand, up, least, greatest, tilt);
  let magnitude = norm(&thrust);
  let thrust_direction = if magnitude > zero
  {
    scale(&thrust, T::one() / magnitude)
  }
  else
  {
    *up
  };

  // Section 8.10.
  let nose = nose_of(&navigation.quaternion);
  memory.turned = memory.turned
    || dot(&nose, &thrust_direction) >= guidance.alignment_angle.cosine();
  let throttle = if memory.turned
  {
    engines.throttle_for_thrust(mass * magnitude, pressure)
  }
  else
  {
    burn.turn_throttle
  };
  (
    LandingCommand {
      quaternion:
        attitude_by_shortest_turn(&navigation.quaternion, &thrust_direction),
      thrust_direction,
      throttle,
      second_engines: memory.second_engines,
      time_to_touchdown: plan.time_to_touchdown,
      demand: size,
      aim_offset: memory.aim_offset,
      below_least_thrust,
      above_greatest_thrust: size > greatest,
      beyond_tilt: !(sideways <= vertical * tilt.tangent()),
    },
    memory,
  )
}

/// Upright, engines off.
fn engines_off<T: RealField>(
  navigation: &NavigationState<T>,
  up: &Vector3<T>,
  memory: &LandingMemory<T>) -> LandingCommand<T>
{
  LandingCommand {
    quaternion: attitude_by_shortest_turn(&navigation.quaternion, up),
    thrust_direction: *up,
    throttle: T::zero(),
    second_engines: memory.second_engines,
    time_to_touchdown: T::zero(),
    demand: T::zero(),
    aim_offset: memory.aim_offset,
    below_least_thrust: false,
    above_greatest_thrust: false,
    beyond_tilt: false,
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::guidance::descent::crossflow_drag::CrossflowDrag;
  use crate::guidance::descent::test_flight::Dice;
  use cosmos_numerical::ode::runge_kutta::state_vector::
    runge_kutta_4_step_state;

  const UP: Vector3<f64> = [0.0, 0.0, 1.0];

  fn close(a: f64, b: f64, tolerance: f64) -> bool
  {
    (a - b).abs() <= tolerance * b.abs().max(1.0)
  }

  /// Engines without a nozzle exit, so that the thrust is proportional to the
  /// throttle: N at full throttle.
  fn engines(thrust: f64, least: f64) -> EngineCapability<f64>
  {
    EngineCapability::new(thrust, 0.0, thrust / 3400.0, least, 1.0).unwrap()
  }

  /// 40 and 16 m/s^2 for a mass of 1000 kg, the change at 30 m/s.
  fn burn() -> LandingBurn<f64>
  {
    LandingBurn::new(
      engines(4.0e4, 0.4), engines(1.6e4, 0.4), 30.0, 0.8, 0.8, 0.0, 0.0,
      CrossflowDrag::new(0.0, 0.0).unwrap(), 0.0, 2.0).unwrap()
  }

  fn guidance() -> LandingGuidance<f64>
  {
    LandingGuidance::new(0.5, 0.05, 0.2, 1.5, 0.3).unwrap()
  }

  /// 1000 kg in vacuum over a flat ground, upright.
  fn state(
    position: Vector3<f64>,
    velocity: Vector3<f64>) -> (RelativeState<f64>, NavigationState<f64>)
  {
    let half = 0.5_f64.sqrt();
    (
      RelativeState {
        position, velocity, up: UP, gravity: [0.0, 0.0, -9.81],
        height: position[2] },
      NavigationState {
        time: 0.0,
        position,
        velocity,
        air_relative_velocity: velocity,
        quaternion: [half, 0.0, -half, 0.0],
        angular_velocity: [0.0; 3],
        mass: 1000.0,
        altitude: position[2],
        ambient_pressure: 0.0,
        dynamic_pressure: 0.0,
        mach: 0.0,
      },
    )
  }

  #[test]
  fn a_vertical_stop_covers_its_distance_and_ends_at_its_final_speed()
  {
    for (distance, speed, last) in
      [(500.0, 90.0, 2.0), (3.0, 1.0, 2.0), (4000.0, 0.0, 1.0)]
    {
      let stop = vertical_stop(distance, speed, last);
      let (a, t) = (stop.deceleration, stop.time);
      assert!(close(speed - a * t, last, 1e-12));
      assert!(close(speed * t - 0.5 * a * t * t, distance, 1e-12));
    }
    assert_eq!(vertical_stop(50.0, -7.0, 2.0), vertical_stop(50.0, 0.0, 2.0));
    for distance in [0.0, -1.0]
    {
      let stop = vertical_stop(distance, 5.0, 2.0);
      assert_eq!((stop.time, stop.deceleration), (0.0, 0.0));
    }
  }

  /// Equation (8.7), written out in the share of the time that is left.
  fn profile(to_aim: f64, speed: f64, time: f64, left: f64) -> f64
  {
    let (x, u) = (to_aim / (time * time), speed / time);
    left * (6.0 * u - 24.0 * x + left * (36.0 * x - 12.0 * u))
  }

  #[test]
  fn the_sideways_law_flies_the_path_of_fourth_degree()
  {
    let time = 12.0;
    let (aim, velocity) = ([300.0, -80.0], [25.0, 14.0]);
    let law = |t: f64, y: &[f64; 4]| {
      let demand = sideways_demand(
        &[y[0], y[1], 0.0], &[y[2], y[3], 0.0], time - t);
      [-y[2], -y[3], demand[0], demand[1]]
    };
    let mut y = [aim[0], aim[1], velocity[0], velocity[1]];
    let steps = 1200;
    let step = time / steps as f64;
    for i in 0..steps - 12
    {
      let t = i as f64 * step;
      let demand = law(t, &y);
      for axis in 0..2
      {
        let expected =
          profile(aim[axis], velocity[axis], time, 1.0 - t / time);
        assert!(close(demand[2 + axis], expected, 1e-4), "{t}");
      }
      y = runge_kutta_4_step_state(&law, t, &y, step);
    }
    // One percent of the time is left. The distance has fallen with its third
    // power, the speed with its square, the thrust with itself.
    assert!(y[0].hypot(y[1]) < 3e-3 && y[2].hypot(y[3]) < 0.1);
    assert!(norm(&sideways_demand(
      &[y[0], y[1], 0.0], &[y[2], y[3], 0.0], 0.01 * time)) < 0.5);
  }

  #[test]
  fn the_natural_point_is_where_the_least_sideways_thrust_leads()
  {
    let (speed, time) = (40.0, 10.0);
    let mean = speed / time;
    let greatest = |range: f64| (0..=1000)
      .map(|i| profile(range * speed * time, speed, time, i as f64 / 1000.0))
      .fold(0.0, |peak: f64, value| peak.max(value.abs()));
    assert!(close(greatest(NATURAL_RANGE), NATURAL_PEAK * mean, 1e-9));
    let now = |left: f64|
      profile(NATURAL_RANGE * speed * time, speed, time, left);
    assert!(close(now(1.0), -NATURAL_START * mean, 1e-12));
    assert!(close(now(0.5), -NATURAL_START * mean, 1e-12));
    assert!(close(now(0.75), -NATURAL_PEAK * mean, 1e-12));
    // Two percent above the least of all points, 4/3 at 5/12.
    let least = (0..=1000).map(|i| greatest(i as f64 / 1000.0))
      .fold(f64::MAX, f64::min);
    assert!(close(least, 4.0 / 3.0 * mean, 1e-3));
    assert!(greatest(0.35) > 1.3 * greatest(NATURAL_RANGE));
    assert!(greatest(0.5) > 1.1 * greatest(NATURAL_RANGE));
  }

  #[test]
  fn the_braking_to_come_is_bounded_by_the_distance_to_the_aim_point()
  {
    // From rest to the natural point, a speed times the time to go between 0
    // and 2.5 distances: at most 4 distances over the square of the time, 3.375
    // at the natural point. A vehicle that is faster has to brake harder.
    let (distance, time) = (700.0, 13.0);
    let peak = |ratio: f64| (0..=30000).map(|i| -profile(
        distance, ratio * distance / time, time, i as f64 / 30000.0))
      .fold(0.0, f64::max) * time * time / distance;
    assert!(close(peak(0.0), AIM_PEAK, 1e-9));
    assert!(close(peak(1.0 / NATURAL_RANGE), 3.375, 1e-9));
    assert!((0..=250).all(|i| 
      peak(0.01 * i as f64) <= AIM_PEAK * (1.0 + 1e-12)));
    assert!(peak(3.0) > 1.05 * AIM_PEAK);
  }

  #[test]
  fn the_aim_point_keeps_turn_and_tilt_within_their_limits()
  {
    let guidance = guidance();
    let greatest = 26.0;
    let mut dice = Dice(5);
    let (mut free, mut turning, mut leaning) = (0, 0, 0);
    for _ in 0..2000
    {
      let site = [300.0 * dice.roll(), 300.0 * dice.roll(), 0.0];
      let velocity = [60.0 * dice.roll(), 60.0 * dice.roll(), 0.0];
      let level = 15.0 + 5.0 * dice.roll();
      let time = 10.0 + 6.0 * dice.roll();
      let aim =
        guidance.reachable_aim(&site, &velocity, level, greatest, time);

      // The bound (8.10) on the braking to come, against tilt and thrust.
      let braking = norm(&aim) * AIM_PEAK / (time * time);
      let steepest = (level * guidance.tilt_limit(time / 2.0).tan())
        .min((greatest * greatest - level * level).sqrt());
      assert!(braking <= steepest * (1.0 + 1e-12));

      // How fast the thrust turns now, by a difference along the path, as if
      // it were as large as the one that brakes evenly.
      let at = |left: f64| [0, 1].map(|axis: usize|
        profile(aim[axis], velocity[axis], time, left));
      let (now, later) = (at(1.0), at(1.0 - 1e-6));
      let slope =
        (later[0] - now[0]).hypot(later[1] - now[1]) / (1e-6 * time);
      let size = (NATURAL_START * norm(&velocity) / time).hypot(level);
      let turn = slope / size;
      if aim == site
      {
        free += 1;
        assert!(turn <= guidance.tilt_rate * 1.001);
      }
      else if braking < steepest * (1.0 - 1e-12)
      {
        turning += 1;
        assert!(close(turn, guidance.tilt_rate, 1e-3));
      }
      else
      {
        leaning += 1;
      }
    }
    assert!(free > 100 && turning > 100 && leaning > 100,
      "{free} {turning} {leaning}");
  }

  /// m, covered from rest toward a far site by the law with the demand held
  /// below `authority` and the time to go counting down.
  fn covered(
    guidance: &LandingGuidance<f64>, level: f64, authority: f64,
    time: f64) -> f64
  {
    let far = [1.0e7, 0.0, 0.0];
    let law = |t: f64, y: &[f64; 2]| {
      let left = time - t;
      let velocity = [y[1], 0.0, 0.0];
      let aim =
        guidance.reachable_aim(&far, &velocity, level, 1.0e6, left);
      let demand = sideways_demand(&aim, &velocity, left)[0];
      [y[1], demand.min(authority)]
    };
    let mut y = [0.0, 0.0];
    let steps = 6000;
    let step = time / steps as f64;
    for i in 0..steps - 6
    {
      y = runge_kutta_4_step_state(&law, i as f64 * step, &y, step);
    }
    y[0]
  }

  #[test]
  fn from_rest_the_law_covers_what_the_closed_forms_say()
  {
    let (level, time) = (20.0, 10.0);
    // Only the tilt holds: 5/28 of A T^2, equation (8.12).
    let tilt = LandingGuidance::new(0.3, 0.3, 1.0e9, 1.0, 1.0).unwrap();
    let authority = level * 0.3_f64.tan();
    assert!(close(
      covered(&tilt, level, authority, time),
      5.0 / 28.0 * authority * time * time, 1e-4));
    // Only the turn holds: j T^3 / 30, with j the thrust times the rate. The
    // thrust is taken a million times larger than the braking.
    let turn = LandingGuidance::new(1.5, 1.5, 1.0e-6, 1.0, 1.0).unwrap();
    let level = 1.0e4;
    assert!(close(
      covered(&turn, level, f64::MAX, time),
      1.0e-6 * level * time.powi(3) / 30.0, 1e-4));
  }

  #[test]
  fn engines_can_finish_when_they_give_the_thrust_of_the_stop()
  {
    // 50 m/s over 250 m: 5 m/s^2 above the weight; 1.35 * 8 m/s over 10 s.
    let (height, last) = (250.0, 0.0);
    let needed = 14.81_f64.hypot(1.35 * 8.0 / 10.0);
    for (thrust, expected) in
      [(needed * 1.0001, true), (needed * 0.9999, false)]
    {
      assert_eq!(
        can_finish(height, 50.0, 8.0, last, 9.81, thrust), expected);
    }
  }

  #[test]
  fn a_slow_vehicle_near_the_ground_can_always_finish()
  {
    // 0.1 m high and nearly at rest, with 2 m/s allowed: letting go for a
    // moment does it, with engines that lift no more than the weight.
    for height in [1.0, 0.3, 0.1, 0.01]
    {
      assert!(can_finish(height, 0.2, 0.0, 2.0, 3.7, 3.8), "{height}");
    }
  }

  #[test]
  fn the_share_of_the_drag_keeps_the_thrust_constant()
  {
    // A stop with constant density and the thrust of (8.16), held.
    let (gravity, kappa) = (9.81, 2.0e-3);
    for (height, speed) in [(900.0, 150.0), (100.0, 30.0), (3.0, 4.0)]
    {
      let drag = kappa * speed * speed;
      let thrust = gravity + speed * speed / (2.0 * height)
        - drag_share(2.0 * kappa * height) * drag;
      let fall = |_height: f64, square: &[f64; 1]|
        [2.0 * (thrust - gravity) + 2.0 * kappa * square[0]];
      let mut square = [speed * speed];
      for i in 0..400
      {
        square = runge_kutta_4_step_state(
          &fall, i as f64, &square, -height / 400.0);
      }
      assert!(square[0].abs() < 1e-8 * speed * speed);
    }
    for argument in [1e-9, 1e-3, 0.5 * SERIES_LIMIT, SERIES_LIMIT, 0.3, 9.0]
    {
      let exact = 1.0 / argument - 1.0 / f64::exp_m1(argument);
      let rounding = 1e-15 / argument.powi(2);
      assert!((drag_share(argument) - exact).abs() < rounding);
    }
    assert!(close(drag_share(0.0), 0.5, 1e-15));
    assert!(close(drag_share(1.0e3), 1.0e-3, 1e-12));
  }

  #[test]
  fn the_drag_does_its_share_of_the_stop()
  {
    // Straight down in air of constant density: the thrust that the law asks
    // for, held to the ground, takes the whole speed away together with the
    // drag.
    let burn = LandingBurn {
      switch_speed: 0.0, burning_drag_area: 6.0, touchdown_speed: 1e-6,
      ..burn() };
    let (height, speed, density) = (500.0, 110.0, 1.2);
    let (relative, mut navigation) =
      state([0.0, 0.0, height], [0.0, 0.0, -speed]);
    navigation.dynamic_pressure = 0.5 * density * speed * speed;
    let (command, _) = landing_guidance(
      &guidance(), &burn, &relative, &navigation, &LandingMemory::new());
    let kappa = 0.5 * density * 6.0 / 1000.0;
    // Without the share of the drag it would ask for 21.9 m/s^2.
    assert!(command.demand < 17.0 && command.demand > 9.81);
    let fall = |_height: f64, square: &[f64; 1]|
      [2.0 * (command.demand - 9.81) + 2.0 * kappa * square[0]];
    let mut square = [speed * speed];
    for _ in 0..400
    {
      square = runge_kutta_4_step_state(&fall, 0.0, &square, -height / 400.0);
    }
    assert!(square[0].abs() < 1e-6 * speed * speed, "{}", square[0]);
  }

  #[test]
  fn below_the_gate_the_second_engines_may_use_all_they_have()
  {
    // They need 13.45 m/s^2 and 13.20 m/s^2; at the reference throttle they
    // give 12.8, at the greatest 16. The gate is at 149.8 m.
    let turned = LandingMemory { turned: true, ..LandingMemory::new() };
    for (height, speed, expected) in [(140.0, 32.0, true), (155.0, 32.5, false)]
    {
      let (relative, navigation) =
        state([0.0, 0.0, height], [0.0, 0.0, -speed]);
      let (command, memory) = landing_guidance(
        &guidance(), &burn(), &relative, &navigation, &turned);
      assert_eq!(memory.second_engines, expected, "{height}");
      assert_eq!(command.second_engines, expected);
    }
  }

  #[test]
  fn engines_that_can_sink_are_not_cut_off()
  {
    // At rest 0.3 m above the ground the second engines at their least throttle
    // give 6.4 m/s^2, less than the weight, so the vehicle comes down on them.
    let (relative, navigation) = state([0.0, 0.0, 0.3], [0.0; 3]);
    let memory = LandingMemory {
      turned: true, second_engines: true, ..LandingMemory::new() };
    let (command, next) = landing_guidance(
      &guidance(), &burn(), &relative, &navigation, &memory);
    assert!(command.below_least_thrust && !next.cut_off);
    assert!(close(command.throttle, 0.4, 1e-12));
  }

  #[test]
  fn a_weak_engine_makes_the_demand_grow_as_a_power_of_the_height()
  {
    let gravity = 9.81;
    let demand = |height: f64, square: f64|
      gravity + vertical_stop(height, square.sqrt(), 0.0).deceleration;
    for error in [-0.03, 0.03]
    {
      let (top, start) = (1000.0, 120.0_f64.powi(2));
      let fall = |height: f64, square: &[f64; 1]| [
        2.0 * ((1.0 + error) * demand(height, square[0]) - gravity)];
      let mut square = [start];
      let ratio: f64 = 0.99;
      let mut height = top;
      for _ in 0..200
      {
        square = runge_kutta_4_step_state(
          &fall, height, &square, height * (ratio - 1.0));
        height *= ratio;
      }
      let expected = demand(top, start) * (height / top).powf(error);
      assert!(close(demand(height, square[0]), expected, 1e-8));
    }
  }

  #[test]
  fn the_last_seconds_shrink_an_offset_by_the_factors_of_the_note()
  {
    let time = 1.7;
    for (offset, speed) in [(1.0, 0.0), (0.0, 1.0)]
    {
      let law = |_t: f64, y: &[f64; 2]| [
        y[1],
        sideways_demand(&[-y[0], 0.0, 0.0], &[y[1], 0.0, 0.0], time)[0]];
      let mut y = [offset, speed];
      for _ in 0..1000
      {
        y = runge_kutta_4_step_state(&law, 0.0, &y, time / 1000.0);
      }
      let expected = [
        0.0771 * offset + 0.0284 * speed * time,
        -0.340 * offset / time - 0.0931 * speed];
      assert!((y[0] - expected[0]).abs() < 1e-4
        && (y[1] - expected[1]).abs() < 3e-4);
    }
  }

  #[test]
  fn the_last_seconds_keep_their_deceleration_and_their_time()
  {
    // 2.5 m above the ground at 3 m/s there is 1 s to go, less than the 1.5 s
    // of the law: from there it follows a deceleration of 1 m/s^2 to 2 m/s.
    let mut burn = burn();
    burn.switch_speed = 0.0;
    let start = LandingMemory { turned: true, ..LandingMemory::new() };
    let (relative, navigation) = state([0.0, 0.0, 2.5], [0.0, 0.0, -3.0]);
    let (command, memory) = landing_guidance(
      &guidance(), &burn, &relative, &navigation, &start);
    assert!(memory.tracking && close(memory.deceleration, 1.0, 1e-12));
    assert!(close(command.demand, 9.81 + 1.0, 1e-12));
    // Too fast and to one side, 0.1 m above the ground. The stop alone would
    // ask for 6.45 m/s^2, and 0.0465 s to go for 555 m/s^2 to the side.
    let (relative, navigation) = state([0.1, 0.0, 0.1], [0.0, 0.0, -2.3]);
    let (command, memory) = landing_guidance(
      &guidance(), &burn, &relative, &navigation, &memory);
    let reference = (4.0_f64 + 2.0 * 0.1).sqrt();
    let upward = 9.81 + 1.0 + 3.0 * (2.3 - reference) / 1.5;
    let sideways = 12.0 * 0.1 / (1.5 * 1.5);
    assert!(close(command.demand, upward.hypot(sideways), 1e-12));
    assert!(memory.tracking && close(memory.deceleration, 1.0, 1e-12));
  }

  #[test]
  fn the_shortest_turn_brings_the_nose_there_without_a_roll()
  {
    let mut dice = Dice(11);
    for _ in 0..200
    {
      let quaternion = normalized_quaternion(
        &[dice.roll(), dice.roll(), dice.roll(), dice.roll()]);
      let direction = [dice.roll(), dice.roll(), dice.roll()];
      let direction = scale(&direction, 1.0 / norm(&direction));
      let turned = attitude_by_shortest_turn(&quaternion, &direction);
      assert!(norm(&subtract(&nose_of(&turned), &direction)) < 1e-12);
      // The turn has no part about the nose.
      let conjugate =
        [quaternion[0], -quaternion[1], -quaternion[2], -quaternion[3]];
      let turn = hamilton_product(&turned, &conjugate);
      let axis = [turn[1], turn[2], turn[3]];
      assert!(dot(&axis, &nose_of(&quaternion)).abs() < 1e-12);
    }
    // The opposite direction: half a turn about the pitch axis.
    let quaternion = normalized_quaternion(&[0.3, -0.5, 0.2, 0.9]);
    let nose = nose_of(&quaternion);
    let back = scale(&nose, -1.0);
    let turned = attitude_by_shortest_turn(&quaternion, &back);
    assert!(norm(&subtract(&nose_of(&turned), &back)) < 1e-12);
    let pitch_axis = |q: &Quaternion<f64>|
      matrix_vector_product(&rotation_matrix(q), &[0.0, 1.0, 0.0]);
    assert!(norm(&subtract(
      &pitch_axis(&turned), &pitch_axis(&quaternion))) < 1e-12);
  }

  #[test]
  fn a_limited_thrust_serves_the_vertical_first()
  {
    let (least, greatest, tilt) = (12.0, 30.0, 0.4_f64);
    let mut dice = Dice(3);
    let mut unchanged = 0;
    for _ in 0..3000
    {
      let demand =
        [20.0 * dice.roll(), 20.0 * dice.roll(), 20.0 + 25.0 * dice.roll()];
      let thrust = limited_thrust(&demand, &UP, least, greatest, tilt);
      let size = norm(&thrust);
      assert!(size >= least * (1.0 - 1e-12));
      assert!(size <= greatest * (1.0 + 1e-12));
      let sideways = thrust[0].hypot(thrust[1]);
      assert!(sideways <= thrust[2] * tilt.tan() * (1.0 + 1e-12));
      // The horizontal part keeps its direction.
      assert!((thrust[0] * demand[1] - thrust[1] * demand[0]).abs() < 1e-9);
      assert!(thrust[0] * demand[0] + thrust[1] * demand[1] >= 0.0);
      // The vertical part is given whenever the engines have it.
      if demand[2] >= least && demand[2] <= greatest
      {
        assert!(close(thrust[2], demand[2], 1e-12));
      }
      let asked = demand[0].hypot(demand[1]);
      let allowed = norm(&demand) >= least && norm(&demand) <= greatest
        && asked <= demand[2] * tilt.tan()
        && demand[2] >= least * tilt.cos();
      if allowed
      {
        unchanged += 1;
        assert!(norm(&subtract(&thrust, &demand)) < 1e-12);
      }
    }
    assert!(unchanged > 100);
    // Nothing asked, or a thrust downward: upright at the least thrust.
    for demand in [[0.0; 3], [0.0, 0.0, -5.0]]
    {
      assert_eq!(
        limited_thrust(&demand, &UP, least, greatest, tilt),
        [0.0, 0.0, least]);
    }
  }

  #[test]
  fn the_law_flies_to_the_gate_and_then_to_the_ground()
  {
    let (guidance, burn) = (guidance(), burn());
    // The second engines give 12.8 m/s^2: (30^2 - 2^2) / (2 * 2.99) m.
    let gate = 896.0 / (2.0 * 2.99);
    let (relative, navigation) =
      state([40.0, 0.0, 900.0], [-15.0, 0.0, -180.0]);
    let (command, memory) = landing_guidance(
      &guidance, &burn, &relative, &navigation, &LandingMemory::new());
    assert!(memory.toward_gate && !memory.second_engines);
    let to_gate = 2.0 * (900.0 - gate) / (180.0 + 30.0);
    assert!(close(
      command.time_to_touchdown, to_gate + 2.0 * gate / 32.0, 1e-12));
    let upward = 9.81
      + (180.0_f64.powi(2) - 900.0) / (2.0 * (900.0 - gate));
    let sideways = profile(-40.0, -15.0, to_gate, 1.0);
    assert!(close(command.demand, upward.hypot(sideways), 1e-12));
    let throttle = command.demand / 40.0;
    assert!(close(command.throttle, throttle, 1e-12));
    assert!(close(
      command.thrust_direction[0], sideways / command.demand, 1e-12));
    assert_eq!(command.aim_offset, [0.0; 3]);

    // Natural point: 0.4 of the way at the present speed.
    let natural = natural_displacement(&burn, &relative, &navigation);
    assert!(close(natural[0], -0.4 * 15.0 * to_gate, 1e-12));
    assert_eq!((natural[1], natural[2]), (0.0, 0.0));

    // Below the gate and too fast for the second engines.
    let (relative, navigation) = state([0.0, 0.0, 140.0], [0.0, 0.0, -60.0]);
    let memory = LandingMemory { tracking: true, ..memory };
    let (command, memory) = landing_guidance(
      &guidance, &burn, &relative, &navigation, &memory);
    assert!(!memory.toward_gate && !memory.second_engines);
    // A new target starts anew: the last seconds of the old one are over.
    assert!(!memory.tracking);
    assert!(close(
      command.demand, 9.81 + (3600.0 - 4.0) / 280.0, 1e-12));

    // Slow enough: the second engines take over, once and for all.
    let (relative, navigation) = state([0.0, 0.0, 140.0], [0.0, 0.0, -25.0]);
    let (command, memory) = landing_guidance(
      &guidance, &burn, &relative, &navigation, &memory);
    assert!(memory.second_engines && command.second_engines);
    assert!(close(command.throttle * 16.0, command.demand, 1e-12));
    let (relative, navigation) = state([0.0, 0.0, 100.0], [0.0, 0.0, -60.0]);
    let (command, _) = landing_guidance(
      &guidance, &burn, &relative, &navigation, &memory);
    assert!(command.second_engines && command.above_greatest_thrust);
    assert_eq!(command.throttle, 1.0);
  }

  #[test]
  fn the_change_of_engines_waits_for_the_turn()
  {
    let (guidance, burn) = (guidance(), burn());
    let (relative, mut navigation) =
      state([0.0, 0.0, 400.0], [0.0, 0.0, -40.0]);
    // The second engines could finish from here, but the nose is level.
    navigation.quaternion = [1.0, 0.0, 0.0, 0.0];
    let (command, memory) = landing_guidance(
      &guidance, &burn, &relative, &navigation, &LandingMemory::new());
    assert!(!memory.turned && !memory.second_engines);
    assert_eq!(command.throttle, burn.turn_throttle);
    navigation.quaternion = command.quaternion;
    let (command, memory) = landing_guidance(
      &guidance, &burn, &relative, &navigation, &memory);
    assert!(memory.turned && command.throttle > 0.0);
    let (_, memory) = landing_guidance(
      &guidance, &burn, &relative, &navigation, &memory);
    assert!(memory.second_engines);
  }

  #[test]
  fn at_the_edges_of_its_domain_the_law_stays_sensible()
  {
    let (guidance, burn) = (guidance(), burn());
    let fly = |position: Vector3<f64>, velocity: Vector3<f64>| {
      let (relative, navigation) = state(position, velocity);
      landing_guidance(
        &guidance, &burn, &relative, &navigation, &LandingMemory::new())
    };
    let finite = |command: &LandingCommand<f64>|
      command.quaternion.iter().all(|part| part.is_finite())
      && command.throttle.is_finite() && command.throttle <= 1.0
      && command.time_to_touchdown.is_finite();

    // On the site, or below it: engines off, upright, and for good.
    for height in [0.0, -1.0]
    {
      let (command, memory) = fly([0.0, 0.0, height], [0.0; 3]);
      assert!(memory.cut_off && command.throttle == 0.0 && finite(&command));
      assert_eq!(command.thrust_direction, UP);
      let (relative, navigation) = state([0.0, 0.0, 50.0], [0.0; 3]);
      let (later, _) = landing_guidance(
        &guidance, &burn, &relative, &navigation, &memory);
      assert_eq!(later.throttle, 0.0);
    }

    // At rest above the site, without any wind. The first engines give at
    // least 16 m/s^2 and would lift it; the second ones let it down.
    let (command, memory) = fly([0.0, 0.0, 300.0], [0.0; 3]);
    assert!(finite(&command) && command.below_least_thrust);
    assert!(memory.turned && !memory.cut_off);
    let (relative, navigation) = state([0.0, 0.0, 300.0], [0.0; 3]);
    let (command, later) = landing_guidance(
      &guidance, &burn, &relative, &navigation, &memory);
    assert!(later.second_engines && !later.cut_off);
    assert!(!command.below_least_thrust);
    assert!(command.demand < 9.81 && command.demand > 9.7);
    // Without a second set that can hold it, the engines are cut off.
    let alone = LandingBurn { switch_speed: 0.0,
      second_engines: burn.first_engines, ..burn };
    let (command, later) = landing_guidance(
      &guidance, &alone, &relative, &navigation, &memory);
    assert!(later.cut_off && command.throttle == 0.0);

    // Rising, and far away.
    let (command, _) = fly([5.0e4, 0.0, 300.0], [0.0, 90.0, 80.0]);
    assert!(finite(&command));

    // Too fast to stop: everything the engines have, against the fall.
    let (command, memory) = fly([0.0, 0.0, 50.0], [30.0, 0.0, -300.0]);
    assert!(command.above_greatest_thrust && !memory.cut_off);
    assert!(finite(&command) && command.throttle == 1.0);
    assert!(command.thrust_direction[2] > 0.99);

    // A demand below the least thrust, still falling: the least throttle.
    let (command, memory) = fly([0.0, 0.0, 3000.0], [0.0, 0.0, -100.0]);
    assert!(command.below_least_thrust && !memory.cut_off);
    assert!(close(command.throttle, 0.4, 1e-12));
  }

  #[test]
  fn the_command_turns_with_the_frame()
  {
    let (guidance, burn) = (guidance(), burn());
    let mut dice = Dice(8);
    for _ in 0..100
    {
      let position = [
        200.0 * dice.roll(), 200.0 * dice.roll(), 500.0 + 450.0 * dice.roll()];
      let velocity = [
        30.0 * dice.roll(), 30.0 * dice.roll(), -90.0 + 80.0 * dice.roll()];
      let (relative, mut navigation) = state(position, velocity);
      navigation.quaternion = normalized_quaternion(
        &[dice.roll(), dice.roll(), dice.roll(), dice.roll()]);
      navigation.dynamic_pressure = 900.0;
      let memory = LandingMemory { turned: true, ..LandingMemory::new() };
      let (here, after) = landing_guidance(
        &guidance, &burn, &relative, &navigation, &memory);

      let turn = normalized_quaternion(
        &[dice.roll(), dice.roll(), dice.roll(), dice.roll()]);
      let matrix = rotation_matrix(&turn);
      let turned = |vector: &Vector3<f64>|
        matrix_vector_product(&matrix, vector);
      let there_relative = RelativeState {
        position: turned(&relative.position),
        velocity: turned(&relative.velocity),
        up: turned(&relative.up),
        gravity: turned(&relative.gravity),
        height: relative.height,
      };
      let there_navigation = NavigationState {
        air_relative_velocity: turned(&navigation.air_relative_velocity),
        quaternion: hamilton_product(&turn, &navigation.quaternion),
        ..navigation
      };
      let (there, _) = landing_guidance(
        &guidance, &burn, &there_relative, &there_navigation, &memory);
      assert!(close(there.throttle, here.throttle, 1e-9));
      assert!(norm(&subtract(
        &there.thrust_direction, &turned(&here.thrust_direction))) < 1e-9);
      assert!(norm(&subtract(
        &there.aim_offset, &turned(&after.aim_offset))) < 1e-6);
      let expected = hamilton_product(&turn, &here.quaternion);
      let overlap: f64 = (0..4)
        .map(|i| there.quaternion[i] * expected[i]).sum();
      assert!(overlap.abs() > 1.0 - 1e-12);
    }
  }

  #[test]
  fn wrong_parameters_are_refused()
  {
    let good = [0.5, 0.05, 0.2, 1.5, 0.3];
    let build = |p: [f64; 5]|
      LandingGuidance::new(p[0], p[1], p[2], p[3], p[4]);
    assert!(build(good).is_ok());
    for (index, wrong) in [
      (0, 1.6), (0, 0.0), (0, f64::NAN), (1, -0.1), (1, 0.6), (1, f64::NAN),
      (2, -0.1), (2, f64::INFINITY), (3, 0.0), (3, f64::NAN), (4, 0.0),
      (4, 3.2)]
    {
      let mut parameters = good;
      parameters[index] = wrong;
      assert!(build(parameters).is_err(), "{index} {wrong}");
    }
  }
}
