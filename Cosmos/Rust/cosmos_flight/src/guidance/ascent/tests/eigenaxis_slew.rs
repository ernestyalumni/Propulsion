use super::{assert_near, assert_vector, DEGREE};
use crate::guidance::ascent::{AscentGuidanceError, EigenaxisSlew};
use cosmos_dynamics::attitude_control::{
  rotation_vector, short_way_quaternion, AttitudeCommand,
};
use cosmos_numerical::linear_algebra::fixed_size::{
  conjugate, hamilton_product, norm, quaternion_derivative,
  quaternion_from_axis_angle, quaternion_norm, scale, subtract, zero_vector,
  Quaternion, Vector3,
};
use cosmos_numerical::ode::runge_kutta::state_vector::runge_kutta_4_step_state;
use std::f64::consts::PI;

const AXIS: Vector3<f64> = [0.36, -0.8, 0.48];
const RATE: f64 = 0.12;
const ACCELERATION: f64 = 0.02;

fn from() -> Quaternion<f64>
{
  quaternion_from_axis_angle(&[0.6, 0.64, -0.48], 1.9)
}

fn to(angle: f64) -> Quaternion<f64>
{
  hamilton_product(&from(), &quaternion_from_axis_angle(&AXIS, angle))
}

fn slew(angle: f64) -> EigenaxisSlew<f64>
{
  EigenaxisSlew::new(5.0, &from(), &to(angle), RATE, ACCELERATION).unwrap()
}

/// rad, the angle of the rotation between two attitudes.
fn distance(a: &Quaternion<f64>, b: &Quaternion<f64>) -> f64
{
  norm(&rotation_vector(
    &short_way_quaternion(&hamilton_product(&conjugate(a), b))))
}

fn assert_at_rest(command: &AttitudeCommand<f64>)
{
  assert_eq!(command.angular_velocity, zero_vector());
  assert_eq!(command.angular_acceleration, zero_vector());
}

/// From rest to rest inside both limits, for angles from almost nothing to half
/// a turn; angular velocity and acceleration are the derivatives of the
/// attitude, `omega = 2 q* q'`.
#[test]
fn a_slew_starts_and_ends_at_rest_inside_its_limits()
{
  for angle in [1.0e-9, 1.0e-3, 0.3, 0.7, 0.75, 2.0, PI - 1.0e-9, PI]
  {
    let slew = slew(angle);
    // Between two turned quaternions the angle carries their rounding.
    assert_near(slew.angle, angle, 1.0e-15, "angle");
    assert_vector(&slew.axis, &AXIS, 1.0e-15 / angle.min(1.0) + 1.0e-15,
      "axis");
    // 5 + duration - 5 is the duration but for rounding, hence the small step.
    let end = 5.0 + slew.duration;
    for (time, attitude) in [
      (4.0, from()), (5.0, from()), (end + 1.0e-9, to(angle)),
      (end + 9.0, to(angle)),
    ]
    {
      let command = slew.command(time);
      assert_at_rest(&command);
      assert!(distance(&command.quaternion, &attitude) < 1.0e-15);
    }
    // It arrives without a jump.
    let just_before = slew.command(end - 1.0e-6);
    assert!(distance(&just_before.quaternion, &to(angle)) < 1.0e-13);
    assert!(norm(&just_before.angular_velocity) < 1.0e-7);

    let h = 1.0e-4 * slew.duration;
    for k in 1..200
    {
      let time = 5.0 + slew.duration * k as f64 / 200.0;
      let command = slew.command(time);
      assert_near(quaternion_norm(&command.quaternion), 1.0, 1.0e-15, "norm");
      assert!(norm(&command.angular_velocity) <= RATE * (1.0 + 1.0e-15));
      let acceleration = norm(&command.angular_acceleration);
      assert!(acceleration <= ACCELERATION * (1.0 + 1.0e-15));
      assert!(acceleration == 0.0
        || acceleration >= ACCELERATION * (1.0 - 1.0e-15));

      // Not across a switch of the acceleration.
      let (before, after) = (slew.command(time - h), slew.command(time + h));
      if before.angular_acceleration != after.angular_acceleration
      {
        continue;
      }
      let derivative: Quaternion<f64> = std::array::from_fn(
        |i| (after.quaternion[i] - before.quaternion[i]) / (2.0 * h));
      let twice =
        hamilton_product(&conjugate(&command.quaternion), &derivative);
      let omega = [2.0 * twice[1], 2.0 * twice[2], 2.0 * twice[3]];
      let tolerance = 1.0e-7 * RATE + 1.0e-15 / h;
      assert_vector(&command.angular_velocity, &omega, tolerance, "rate");
      let difference = scale(
        &subtract(&after.angular_velocity, &before.angular_velocity),
        0.5 / h);
      assert_vector(
        &command.angular_acceleration, &difference, 1.0e-10, "acceleration");
    }
  }
}

/// Kinematics decides: a body that starts at the first attitude and turns with
/// the commanded angular velocity ends at the second one.
#[test]
fn the_angular_velocity_leads_from_one_attitude_to_the_other()
{
  for angle in [0.4, 1.7, PI]
  {
    let slew = slew(angle);
    // Steps end where the acceleration switches.
    let coast = slew.duration - 2.0 * slew.ramp_duration;
    let mut q = from();
    let mut time = 5.0;
    for length in [slew.ramp_duration, coast, slew.ramp_duration]
    {
      let h = length / 100.0;
      for n in 0..100
      {
        // Inside the segment, so that the ends count to their own side.
        let f = |t: f64, q: &Quaternion<f64>| quaternion_derivative(
          q, &slew.command(time + t).angular_velocity);
        q = runge_kutta_4_step_state(&f, n as f64 * h, &q, h);
      }
      time += length;
    }
    assert!(distance(&q, &to(angle)) < 1.0e-8, "{}", distance(&q, &to(angle)));
  }
}

/// Eq. (10.2): with a coast above W^2 / A = 0.72 rad, without one below, and
/// the same duration at the border. No quicker profile exists: the time is the
/// least one for a double integrator with these bounds.
#[test]
fn the_duration_is_that_of_the_quickest_profile()
{
  let border = RATE * RATE / ACCELERATION;
  assert_near(border, 0.72, 1.0e-15, "border");
  let long = slew(2.0);
  assert_near(long.ramp_duration, 6.0, 1.0e-14, "ramp");
  assert_near(long.duration, 2.0 / RATE + 6.0, 1.0e-13, "duration");
  assert_near(
    norm(&long.command(5.0 + 0.5 * long.duration).angular_velocity), RATE,
    1.0e-16, "coasts at the limit");
  let short = slew(0.18);
  assert_near(short.duration, 2.0 * 3.0, 1.0e-14, "duration");
  assert_near(
    norm(&short.command(8.0 - 1.0e-9).angular_velocity), 0.06, 1.0e-10,
    "peak below the limit");
  for angle in [border - 1.0e-9, border + 1.0e-9]
  {
    assert_near(slew(angle).duration, 12.0, 1.0e-7, "border");
  }
}

/// A flip has to go the intended way round. `about` turns toward the given body
/// axis even when that is the long way; `new` always takes the short one.
#[test]
fn a_flip_goes_the_way_that_is_asked_for()
{
  for (angle, sign) in
    [(170.0, 1.0), (170.0, -1.0), (190.0, 1.0), (180.0, 1.0), (180.0, -1.0)]
  {
    let target = to(angle * DEGREE);
    let asked = scale(&AXIS, sign);
    let slew = EigenaxisSlew::about(
      0.0, &from(), &target, &asked, RATE, ACCELERATION).unwrap();
    let expected = if sign > 0.0 { angle } else { 360.0 - angle };
    assert_near(slew.angle, expected * DEGREE, 1.0e-14, "angle");
    assert_vector(&slew.axis, &asked, 1.0e-15, "axis");
    let half_way = slew.command(0.5 * slew.duration).quaternion;
    let there = hamilton_product(&from(),
      &quaternion_from_axis_angle(&asked, 0.5 * expected * DEGREE));
    assert!(distance(&half_way, &there) < 1.0e-14);
    assert!(distance(&slew.command(1.0e3).quaternion, &target) < 1.0e-15);

    let short = EigenaxisSlew::new(
      0.0, &from(), &target, RATE, ACCELERATION).unwrap();
    assert!(short.angle <= PI + 1.0e-15);
  }
  // An axis that says nothing about the turn leaves the short way.
  let about = EigenaxisSlew::about(
    0.0, &from(), &to(1.0), &[0.0; 3], RATE, ACCELERATION).unwrap();
  assert_near(about.angle, 1.0, 1.0e-15, "short way");
}

/// q and -q are one attitude, and between equal attitudes nothing moves.
#[test]
fn equal_attitudes_need_no_slew()
{
  let negative: Quaternion<f64> = from().map(|c| -c);
  for target in [from(), negative]
  {
    let slew =
      EigenaxisSlew::new(3.0, &from(), &target, RATE, ACCELERATION).unwrap();
    assert!(slew.angle < 1.0e-15 && slew.duration < 1.0e-6);
    for time in [0.0, 3.0, 3.0 + 0.5 * slew.duration, 4.0]
    {
      let command = slew.command(time);
      assert!(distance(&command.quaternion, &from()) < 1.0e-15);
      assert!(command.angular_velocity.iter().all(|w| w.is_finite()));
    }
  }
  let same = slew(1.2);
  let negative: Quaternion<f64> = to(1.2).map(|c| -c);
  let other = EigenaxisSlew::new(
    5.0, &from(), &negative, RATE, ACCELERATION).unwrap();
  assert_near(other.duration, same.duration, 1.0e-13, "sign of the target");
}

#[test]
fn refuses_what_is_not_an_attitude_or_a_limit()
{
  use AscentGuidanceError::{NoDirection, NotPositive, OutOfRange};
  let (a, b) = (from(), to(1.0));
  let make = EigenaxisSlew::<f64>::new;
  assert_eq!(make(0.0, &[0.0; 4], &b, 0.1, 0.1), Err(NoDirection("from")));
  assert_eq!(make(0.0, &a, &[f64::NAN; 4], 0.1, 0.1), Err(NoDirection("to")));
  assert_eq!(make(f64::NAN, &a, &b, 0.1, 0.1), Err(OutOfRange("start_time")));
  assert_eq!(make(0.0, &a, &b, 0.0, 0.1), Err(NotPositive("largest_rate")));
  assert_eq!(
    make(0.0, &a, &b, 0.1, -1.0), Err(NotPositive("largest_acceleration")));
  assert_eq!(
    EigenaxisSlew::about(0.0, &a, &b, &[f64::NAN, 0.0, 0.0], 0.1, 0.1),
    Err(NoDirection("body_axis")));
}

/// Rounding must not send the vehicle once around. The second attitude is the
/// first one turned there and back, so it differs in the last digits only, and
/// one of the two axes sees that difference as the start of a whole turn.
#[test]
fn attitudes_equal_but_for_rounding_need_no_slew()
{
  for n in 1..200
  {
    let angle = 0.031 * n as f64;
    let there = hamilton_product(
      &from(), &quaternion_from_axis_angle(&AXIS, angle));
    let back = hamilton_product(
      &there, &quaternion_from_axis_angle(&AXIS, -angle));
    for sign in [1.0, -1.0]
    {
      let slew = EigenaxisSlew::about(
        0.0, &from(), &back.map(|c| sign * c), &scale(&AXIS, sign), RATE,
        ACCELERATION).unwrap();
      assert!(slew.angle < 1.0e-14, "{angle}: {}", slew.angle);
    }
  }
  // A small turn that is not rounding still goes the way that is asked for.
  let slew = EigenaxisSlew::about(
    0.0, &from(), &to(1.0e-6), &scale(&AXIS, -1.0), RATE, ACCELERATION)
    .unwrap();
  assert_near(slew.angle, 2.0 * PI - 1.0e-6, 1.0e-14, "the long way");
}

/// The short way, where the axis does not decide, is also taken from a target
/// with the other sign.
#[test]
fn the_sign_of_the_target_does_not_matter_without_an_axis()
{
  let negative: Quaternion<f64> = to(1.0).map(|c| -c);
  let slew = EigenaxisSlew::about(
    0.0, &from(), &negative, &[0.0; 3], RATE, ACCELERATION).unwrap();
  assert_near(slew.angle, 1.0, 1.0e-15, "short way");
}
