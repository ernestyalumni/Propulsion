//! A turn from one attitude at rest to another, about one axis.
//! Derivation note, section 10. C++ twin: `EigenaxisSlew.h`.

use super::{positive, AscentGuidanceError};
use cosmos_dynamics::attitude_control::AttitudeCommand;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  conjugate, dot, hamilton_product, norm, normalized_quaternion,
  quaternion_from_axis_angle, quaternion_norm, scale, Quaternion, Vector3,
};

/// Attitudes count as equal when the sine of half the angle between them is not
/// above this many machine epsilons, the rounding of the product of two unit
/// quaternions. Chosen, not physics.
pub const EQUAL_ATTITUDE_TOLERANCE_IN_EPSILONS: f64 = 8.0;

/// The quickest turn about the eigenaxis with a limited rate and a limited
/// angular acceleration: speed up, coast, slow down, Eqs. (10.1) and (10.2).
///
/// It serves the flip after staging and the flip before landing. The limits are
/// those of the vehicle about the axis of this turn.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EigenaxisSlew<T: RealField>
{
  /// s
  pub start_time: T,
  /// Body to inertial, at the start and at the end.
  pub from: Quaternion<T>,
  pub to: Quaternion<T>,
  /// The axis of the turn, a unit vector with the same components in the body
  /// at the start, during the turn and at the end.
  pub axis: Vector3<T>,
  /// rad, not negative.
  pub angle: T,
  /// rad/s^2, held during both ramps.
  pub angular_acceleration: T,
  /// s, of each ramp.
  pub ramp_duration: T,
  /// s, of the whole turn.
  pub duration: T,
}

impl<T: RealField> EigenaxisSlew<T>
{
  /// The short way round. The attitudes are quaternions of any length but zero,
  /// body to inertial, `start_time` in s, `largest_rate` in rad/s and
  /// `largest_acceleration` in rad/s^2. At exactly half a turn both ways are
  /// equally long; use [`EigenaxisSlew::about`] to choose.
  pub fn new(
    start_time: T,
    from: &Quaternion<T>,
    to: &Quaternion<T>,
    largest_rate: T,
    largest_acceleration: T) -> Result<Self, AscentGuidanceError>
  {
    let turn = Self::turn(from, to)?;
    let sign = if turn[0] < T::zero() { -T::one() } else { T::one() };
    Self::along(start_time, from, to, &turn, sign, largest_rate,
      largest_acceleration)
  }

  /// The way round that turns about an axis with a component along `body_axis`,
  /// even if it is the long one: for a flip near half a turn that must go in a
  /// given direction. A turn about an axis perpendicular to `body_axis` goes
  /// the short way, and so does one between attitudes that are equal but for
  /// rounding, which would otherwise go all the way round.
  pub fn about(
    start_time: T,
    from: &Quaternion<T>,
    to: &Quaternion<T>,
    body_axis: &Vector3<T>,
    largest_rate: T,
    largest_acceleration: T) -> Result<Self, AscentGuidanceError>
  {
    let turn = Self::turn(from, to)?;
    let vector = [turn[1], turn[2], turn[3]];
    let along = dot(&vector, body_axis);
    if !along.is_finite()
    {
      return Err(AscentGuidanceError::NoDirection("body_axis"));
    }
    let rounding = T::from_f64(EQUAL_ATTITUDE_TOLERANCE_IN_EPSILONS)
      * T::machine_epsilon();
    let deciding = if along == T::zero() || norm(&vector) <= rounding
    {
      turn[0]
    }
    else
    {
      along
    };
    let sign = if deciding < T::zero() { -T::one() } else { T::one() };
    Self::along(start_time, from, to, &turn, sign, largest_rate,
      largest_acceleration)
  }

  /// `from* to`, the rotation from the end to the start frame.
  fn turn(
    from: &Quaternion<T>,
    to: &Quaternion<T>) -> Result<Quaternion<T>, AscentGuidanceError>
  {
    for (quaternion, name) in [(from, "from"), (to, "to")]
    {
      let size = quaternion_norm(quaternion);
      if !(size > T::zero() && size.is_finite())
      {
        return Err(AscentGuidanceError::NoDirection(name));
      }
    }
    Ok(hamilton_product(
      &conjugate(&normalized_quaternion(from)),
      &normalized_quaternion(to)))
  }

  #[allow(clippy::too_many_arguments)]
  fn along(
    start_time: T,
    from: &Quaternion<T>,
    to: &Quaternion<T>,
    turn: &Quaternion<T>,
    sign: T,
    largest_rate: T,
    largest_acceleration: T) -> Result<Self, AscentGuidanceError>
  {
    if !start_time.is_finite()
    {
      return Err(AscentGuidanceError::OutOfRange("start_time"));
    }
    let rate = positive(largest_rate, "largest_rate")?;
    let acceleration =
      positive(largest_acceleration, "largest_acceleration")?;
    let two = T::from_f64(2.0);
    let vector = [sign * turn[1], sign * turn[2], sign * turn[3]];
    let sine = norm(&vector);
    let angle = two * sine.arctangent_2(sign * turn[0]);
    // Without a turn there is no axis, and none is needed.
    let axis = if sine > T::zero()
    {
      scale(&vector, T::one() / sine)
    }
    else
    {
      [T::one(), T::zero(), T::zero()]
    };
    let ramp_to_full_rate = rate / acceleration;
    let (ramp_duration, duration) = if angle >= rate * ramp_to_full_rate
    {
      (ramp_to_full_rate, angle / rate + ramp_to_full_rate)
    }
    else
    {
      let ramp = (angle / acceleration).square_root();
      (ramp, two * ramp)
    };
    Ok(Self
    {
      start_time,
      from: normalized_quaternion(from),
      to: normalized_quaternion(to),
      axis,
      angle,
      angular_acceleration: acceleration,
      ramp_duration,
      duration,
    })
  }

  /// The attitude, angular velocity and angular acceleration to follow at a
  /// time in s. Before the start and after the end it holds the attitudes
  /// there.
  pub fn command(&self, time: T) -> AttitudeCommand<T>
  {
    let elapsed = time - self.start_time;
    let left = self.duration - elapsed;
    if !(elapsed > T::zero())
    {
      return AttitudeCommand::hold(self.from);
    }
    if !(left > T::zero())
    {
      return AttitudeCommand::hold(self.to);
    }
    let half = T::from_f64(0.5);
    let acceleration = self.angular_acceleration;
    let ramp = self.ramp_duration;
    let (angle, rate, second) = if elapsed < ramp
    {
      (half * acceleration * elapsed * elapsed, acceleration * elapsed,
        acceleration)
    }
    else if left < ramp
    {
      (self.angle - half * acceleration * left * left, acceleration * left,
        -acceleration)
    }
    else
    {
      (acceleration * ramp * (elapsed - half * ramp), acceleration * ramp,
        T::zero())
    };
    AttitudeCommand
    {
      quaternion: normalized_quaternion(&hamilton_product(
        &self.from, &quaternion_from_axis_angle(&self.axis, angle))),
      angular_velocity: scale(&self.axis, rate),
      angular_acceleration: scale(&self.axis, second),
    }
  }
}
