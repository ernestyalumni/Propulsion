use super::{angle_between, assert_near, assert_vector};
use crate::guidance::ascent::{attitude_along, LinearTangent};
use cosmos_numerical::linear_algebra::fixed_size::{
  add_scaled, conjugate, cross, dot, hamilton_product, norm,
  normalized_quaternion, quaternion_norm, rotation_matrix, scale, subtract,
  transpose, zero_vector, Quaternion, Vector3,
};

const UP: Vector3<f64> = [0.48, 0.6, 0.64];
const DOWNRANGE: Vector3<f64> = [0.8, 0.0, -0.6];

fn normal() -> Vector3<f64>
{
  cross(&UP, &DOWNRANGE)
}

/// The body axes in inertial components.
fn axes(q: &Quaternion<f64>) -> [Vector3<f64>; 3]
{
  transpose(&rotation_matrix(q))
}

/// Eq. (4.1), from the pad to horizontal flight: the plane of symmetry is the
/// plane of flight, the shield faces downrange on the pad and the ground in
/// orbit.
#[test]
fn the_shield_faces_downrange_on_the_pad_and_the_ground_in_level_flight()
{
  let still = zero_vector();
  for degrees in [0.0_f64, 1.0e-9, 5.0, 45.0, 90.0, 120.0]
  {
    let angle = degrees.to_radians();
    let nose =
      add_scaled(&scale(&UP, angle.cos()), angle.sin(), &DOWNRANGE);
    let command = attitude_along(&nose, &still, &normal());
    let [x, y, z] = axes(&command.quaternion);
    assert_vector(&x, &nose, 1.0e-15, "nose");
    assert_vector(&y, &scale(&normal(), -1.0), 1.0e-15, "right side");
    let shield =
      add_scaled(&scale(&DOWNRANGE, angle.cos()), -angle.sin(), &UP);
    assert_vector(&z, &shield, 1.0e-15, "shield");
    assert_vector(&command.angular_velocity, &still, 0.0, "at rest");
  }
}

/// Eqs. (4.2) and (4.3) against the derivative of the quaternion,
/// `omega = 2 q* q'`, for a direction that also leaves the plane.
#[test]
fn the_angular_velocity_is_that_of_the_attitude()
{
  let vector = |t: f64|
  {
    let v = add_scaled(&UP, 0.7 + 0.2 * t, &DOWNRANGE);
    add_scaled(&v, 0.4 - 0.5 * t * t, &normal())
  };
  let direction = |t: f64| scale(&vector(t), 1.0 / norm(&vector(t)));
  let still = zero_vector();
  let attitude =
    |t: f64| attitude_along(&direction(t), &still, &normal()).quaternion;
  let h = 1.0e-4;
  let mut largest_roll = 0.0_f64;
  for t in [-1.0, -0.2, 0.0, 0.9, 2.0]
  {
    let rate = scale(
      &subtract(&direction(t + h), &direction(t - h)), 0.5 / h);
    let command = attitude_along(&direction(t), &rate, &normal());
    let (after, before) = (attitude(t + h), attitude(t - h));
    let derivative: Quaternion<f64> =
      std::array::from_fn(|i| (after[i] - before[i]) / (2.0 * h));
    let twice = hamilton_product(&conjugate(&attitude(t)), &derivative);
    let omega = [2.0 * twice[1], 2.0 * twice[2], 2.0 * twice[3]];
    largest_roll = omega[0].abs().max(largest_roll);
    assert_vector(
      &command.angular_velocity, &omega, 1.0e-8, "angular velocity");
  }
  assert!(largest_roll > 0.05, "a direction out of the plane needs roll");
}

/// A direction across the plane leaves the roll angle open; the result is still
/// an attitude.
#[test]
fn a_direction_along_the_normal_still_gives_an_attitude()
{
  for nose in [normal(), scale(&normal(), -1.0)]
  {
    let command = attitude_along(&nose, &scale(&UP, 0.01), &normal());
    assert_near(quaternion_norm(&command.quaternion), 1.0, 1.0e-15, "norm");
    assert_vector(&axes(&command.quaternion)[0], &nose, 1.0e-15, "nose");
    assert!(command.angular_velocity.iter().all(|w| w.abs() < 0.02));
  }
}

/// Eq. (8.2): the tangent of the angle above the fixed horizontal is linear in
/// time.
#[test]
fn the_tangent_of_the_steering_angle_is_linear_in_time()
{
  let vector = add_scaled(&scale(&DOWNRANGE, 0.8), 0.6, &UP);
  let steering = LinearTangent
  {
    vector, slope: scale(&UP, -0.004), reference_time: 210.0,
  };
  let tangent = |t: f64|
  {
    let d = steering.direction(t);
    assert_near(norm(&d), 1.0, 1.0e-15, "unit vector");
    dot(&d, &UP) / dot(&d, &DOWNRANGE)
  };
  assert_near(tangent(210.0), 0.75, 1.0e-15, "at the reference time");
  for t in [60.0, 210.0, 330.0, 480.0]
  {
    assert_near(
      tangent(t), 0.75 - 0.005 * (t - 210.0), 1.0e-14, "linear tangent");
    let h = 1.0e-3;
    let difference = scale(&subtract(
      &steering.direction(t + h), &steering.direction(t - h)), 0.5 / h);
    assert_vector(
      &steering.direction_and_rate(t).1, &difference, 1.0e-10, "rate");
  }
}

/// Eq. (9.8).
#[test]
fn another_reference_time_describes_the_same_directions()
{
  let steering = LinearTangent
  {
    vector: scale(&DOWNRANGE, 1.0),
    slope: [0.001, -0.002, 0.0015],
    reference_time: 100.0,
  };
  let other = steering.referred_to(171.0);
  assert_near(norm(&other.vector), 1.0, 1.0e-15, "unit vector");
  for t in [0.0, 100.0, 171.0, 400.0]
  {
    assert!(
      angle_between(&steering.direction(t), &other.direction(t)) < 1.0e-15);
    assert_vector(
      &steering.direction_and_rate(t).1, &other.direction_and_rate(t).1,
      1.0e-17, "rate");
  }
  // Both ways it is the same quaternion too.
  let q = attitude_along(&other.direction(9.0), &zero_vector(), &normal());
  assert_eq!(q.quaternion, normalized_quaternion(&q.quaternion));
}

/// The vector passes through zero two seconds after the reference time. It has
/// no direction there, and `vector` stands for it; before and after the
/// direction is one of two opposite ones.
#[test]
fn a_vector_that_passes_through_zero_gives_a_direction()
{
  let steering = LinearTangent
  {
    vector: UP, slope: scale(&UP, -0.5), reference_time: 10.0,
  };
  let (direction, rate) = steering.direction_and_rate(12.0);
  assert_eq!(direction, UP);
  assert_eq!(rate, zero_vector());
  assert_vector(&steering.direction(11.9), &UP, 1.0e-14, "before");
  assert_vector(&steering.direction(12.1), &scale(&UP, -1.0), 1.0e-14, "after");
}
