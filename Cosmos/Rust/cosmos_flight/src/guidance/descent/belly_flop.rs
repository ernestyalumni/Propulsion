//! The fall with the belly to the wind, and how a tilt of the body steers it.
//!
//! Section 6 of `documents/derivations/EntryAndLandingGuidance.md`. The force
//! of the air on a slender body is normal to its axis, so a body that lowers
//! its nose by `theta` accelerates toward the nose with `g tan(theta)`.

use super::landing_site::RelativeState;
use super::{positive, within, DescentError};
use crate::guidance::attitude_reference::{
  attitude_from_nose, closest_perpendicular};
use crate::guidance::navigation_state::NavigationState;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add_scaled, dot, matrix_vector_product, norm, rotation_matrix, scale,
  subtract, Quaternion, Vector3};

/// m/s, at which the drag of the broadside carries the weight: equation (6.2).
/// `mass` in kg, `gravity` in m/s^2, `density` in kg/m^3, `broadside_area` the
/// drag area `C S` at 90 degrees in m^2.
pub fn terminal_speed<T: RealField>(
  mass: T,
  gravity: T,
  density: T,
  broadside_area: T) -> T
{
  (T::from_f64(2.0) * mass * gravity / (density * broadside_area))
    .square_root()
}

/// m, covered toward the nose in `time` s from vertical fall when the angle of
/// attack is held at 90 degrees less a small `tilt` in rad: equation (6.5).
/// `descent_speed` in m/s, `gravity` in m/s^2.
pub fn tilt_displacement<T: RealField>(
  tilt: T,
  descent_speed: T,
  gravity: T,
  time: T) -> T
{
  let lag = descent_speed / gravity;
  descent_speed * tilt
    * (time - lag * (T::one() - (-time / lag).exponential()))
}

/// The parameters of the law that removes the miss during the fall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BellyFlopGuidance<T: RealField>
{
  /// rad, the greatest departure of the angle of attack from 90 degrees.
  pub greatest_tilt: T,
  /// s, the time constant of the horizontal speed, `tau_c` of (6.6), (6.7).
  /// The position follows with a double pole at `-1 / (2 tau_c)`.
  pub response_time: T,
  /// rad, the tilt below which the heading is kept.
  pub heading_threshold: T,
}

impl<T: RealField> BellyFlopGuidance<T>
{
  /// Angles in rad between zero and a right angle, the greatest tilt above
  /// zero; time in s, above zero.
  pub fn new(
    greatest_tilt: T,
    response_time: T,
    heading_threshold: T) -> Result<Self, DescentError<T>>
  {
    let right_angle = T::pi() / T::from_f64(2.0);
    if !(greatest_tilt < right_angle)
    {
      return Err(DescentError::OutOfRange("greatest_tilt"));
    }
    Ok(Self {
      greatest_tilt: positive(greatest_tilt, "greatest_tilt")?,
      response_time: positive(response_time, "response_time")?,
      heading_threshold: within(
        heading_threshold, T::zero(), right_angle, "heading_threshold")?,
    })
  }
}

/// What the law remembers between calls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BellyFlopMemory<T: RealField>
{
  /// The heading asked for last: a horizontal unit vector, inertial components.
  pub heading: Vector3<T>,
}

/// What the law asks for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BellyFlopCommand<T: RealField>
{
  /// Body to inertial.
  pub quaternion: Quaternion<T>,
  /// rad, of the attitude asked for, once the body has turned to its heading.
  pub angle_of_attack: T,
  /// m/s^2, the horizontal acceleration that would remove the miss.
  pub acceleration: Vector3<T>,
  /// The tilt relative to the wind is at its greatest.
  pub at_greatest_tilt: bool,
}

/// The direction of the nose, a unit vector in inertial components.
pub(super) fn nose_of<T: RealField>(quaternion: &Quaternion<T>) -> Vector3<T>
{
  matrix_vector_product(
    &rotation_matrix(quaternion), &[T::one(), T::zero(), T::zero()])
}

impl<T: RealField> BellyFlopMemory<T>
{
  /// Before the first call: the heading that the vehicle has.
  pub fn new(navigation: &NavigationState<T>, up: &Vector3<T>) -> Self
  {
    Self {
      heading: closest_perpendicular(up, &nose_of(&navigation.quaternion)),
    }
  }
}

/// The attitude that brings the vehicle down on the site. `miss` is the
/// vector in m, inertial components, from the point where the vehicle would
/// come down if it fell straight, turn and landing burn included, to the site;
/// only its horizontal part counts.
pub fn belly_flop_guidance<T: RealField>(
  guidance: &BellyFlopGuidance<T>,
  relative: &RelativeState<T>,
  navigation: &NavigationState<T>,
  miss: &Vector3<T>,
  memory: &BellyFlopMemory<T>) -> (BellyFlopCommand<T>, BellyFlopMemory<T>)
{
  let (zero, one) = (T::zero(), T::one());
  let up = &relative.up;
  let horizontal = |vector: &Vector3<T>|
    add_scaled(vector, -dot(vector, up), up);
  let gravity = -dot(&relative.gravity, up);
  let descent_speed = (-dot(&relative.velocity, up)).maximum(zero);

  // Equations (6.6), (6.7).
  let time = guidance.response_time;
  let greatest_speed = descent_speed * guidance.greatest_tilt.tangent();
  let mut wanted =
    scale(&horizontal(miss), one / (T::from_f64(4.0) * time));
  let size = norm(&wanted);
  if size > greatest_speed
  {
    wanted = scale(&wanted, greatest_speed / size);
  }
  let acceleration = scale(
    &subtract(&wanted, &horizontal(&relative.velocity)), one / time);

  // The body turns until the demand lies in the plane of its axis.
  let heading_now =
    closest_perpendicular(up, &nose_of(&navigation.quaternion));
  let demand = norm(&acceleration);
  let along = dot(&acceleration, &heading_now);
  let heading = if demand > gravity * guidance.heading_threshold.tangent()
  {
    let sign = if along < zero { -one } else { one };
    closest_perpendicular(up, &scale(&acceleration, sign / demand))
  }
  else
  {
    closest_perpendicular(up, &memory.heading)
  };

  // Equation (6.8).
  let air = &navigation.air_relative_velocity;
  let air_speed = norm(air);
  let falling = -dot(air, up);
  let wind_tilt = if falling > zero
  {
    dot(air, &heading_now).arctangent_2(falling)
  }
  else
  {
    zero
  };
  let tilt = (along / gravity).arctangent() + wind_tilt;
  let held = tilt
    .maximum(-guidance.greatest_tilt)
    .minimum(guidance.greatest_tilt);
  let lowered = held - wind_tilt;
  let nose =
    add_scaled(&scale(&heading, lowered.cosine()), -lowered.sine(), up);
  let shield = if air_speed > zero { *air } else { scale(up, -one) };
  (
    BellyFlopCommand {
      quaternion: attitude_from_nose(&nose, &shield),
      angle_of_attack: T::pi() / T::from_f64(2.0) - held,
      acceleration,
      at_greatest_tilt: held != tilt,
    },
    BellyFlopMemory { heading },
  )
}
