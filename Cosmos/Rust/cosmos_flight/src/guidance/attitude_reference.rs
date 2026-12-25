//! The attitude that points the vehicle where a guidance law wants it.
//!
//! Body axes of the contract (`Cosmos/VEHICLE_LIBRARY.md`): `x` to the nose,
//! `z` to the heat shield, `y = z x x`. With the velocity `v` relative to the
//! air in the plane of `x` and `z` (no sideslip), the angle of attack `alpha`
//! puts
//!
//! ```text
//! v / |v| = cos(alpha) x + sin(alpha) z
//! ```
//!
//! and the lift, which is perpendicular to `v` and points away from the heat
//! shield, along `L = sin(alpha) x - cos(alpha) z`. Solving for the axes:
//!
//! ```text
//! x = cos(alpha) v / |v| + sin(alpha) L
//! z = sin(alpha) v / |v| - cos(alpha) L
//! ```
//!
//! The bank angle turns `L` about `v`, from the vertical plane toward the right
//! of an observer who looks along `v` with the local vertical upward:
//! `L = cos(bank) L0 + sin(bank) (v / |v|) x L0`, with `L0` the direction
//! perpendicular to `v` closest to up.

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add_scaled, cross, dot, matrix_vector_product, norm,
  quaternion_from_rotation_matrix, rotation_matrix, scale,
  transpose_vector_product, zero_vector, Quaternion, Vector3,
};

/// Sine of the angle below which two directions count as parallel, in units of
/// the square root of the machine epsilon. A cross product or a projection of
/// two directions closer than that has lost half its digits. Chosen, not
/// physics.
pub const PARALLEL_TOLERANCE_IN_ROOT_EPSILONS: f64 = 1.0;

/// The unit vector perpendicular to `unit_axis` that is closest to `direction`.
///
/// When `direction` is parallel to the axis, or zero, no perpendicular is closer
/// than another. The coordinate axis with the smallest component along
/// `unit_axis` then takes its place, so the result is a unit vector always. A
/// reference that passes through the axis turns the result by half a turn, as it
/// must.
pub fn closest_perpendicular<T: RealField>(
  unit_axis: &Vector3<T>,
  direction: &Vector3<T>) -> Vector3<T>
{
  let part = add_scaled(direction, -dot(direction, unit_axis), unit_axis);
  let size = norm(&part);
  let tolerance = T::from_f64(PARALLEL_TOLERANCE_IN_ROOT_EPSILONS)
    * T::machine_epsilon().square_root();
  if size > tolerance * norm(direction)
  {
    // Once more: the first projection leaves a part along the axis of the size
    // of rounding in `direction`, which matters when `size` is small.
    let part = add_scaled(&part, -dot(&part, unit_axis), unit_axis);
    return scale(&part, T::one() / norm(&part));
  }
  let mut smallest = 0;
  for i in 1..3
  {
    if unit_axis[i].absolute_value() < unit_axis[smallest].absolute_value()
    {
      smallest = i;
    }
  }
  let mut coordinate = zero_vector();
  coordinate[smallest] = T::one();
  let part = add_scaled(&coordinate, -unit_axis[smallest], unit_axis);
  scale(&part, T::one() / norm(&part))
}

/// The quaternion whose body axes `x` and `z` are the given perpendicular unit
/// vectors, inertial components.
fn attitude_from_nose_and_shield<T: RealField>(
  x: &Vector3<T>,
  z: &Vector3<T>) -> Quaternion<T>
{
  let y = cross(z, x);
  quaternion_from_rotation_matrix(&[
    [x[0], y[0], z[0]],
    [x[1], y[1], z[1]],
    [x[2], y[2], z[2]],
  ])
}

/// The attitude, body to inertial, with the nose along `nose` and the heat
/// shield as close to `shield` as that allows. Both are directions of any
/// length in inertial components; `nose` must not be zero.
pub fn attitude_from_nose<T: RealField>(
  nose: &Vector3<T>,
  shield: &Vector3<T>) -> Quaternion<T>
{
  let x = scale(nose, T::one() / norm(nose));
  attitude_from_nose_and_shield(&x, &closest_perpendicular(&x, shield))
}

/// The attitude, body to inertial, that flies at an angle of attack and a bank
/// angle, both in rad, without sideslip. `air_relative_velocity` must not be
/// zero; `up` is the local vertical. In vertical flight the bank angle has no
/// zero of its own and counts from the substitute that
/// [`closest_perpendicular`] chooses.
pub fn attitude_from_wind_angles<T: RealField>(
  air_relative_velocity: &Vector3<T>,
  up: &Vector3<T>,
  angle_of_attack: T,
  bank_angle: T) -> Quaternion<T>
{
  let forward =
    scale(air_relative_velocity, T::one() / norm(air_relative_velocity));
  let lift_without_bank = closest_perpendicular(&forward, up);
  let right = cross(&forward, &lift_without_bank);
  let lift = add_scaled(
    &scale(&lift_without_bank, bank_angle.cosine()),
    bank_angle.sine(),
    &right);

  let (sine, cosine) = (angle_of_attack.sine(), angle_of_attack.cosine());
  let x = add_scaled(&scale(&forward, cosine), sine, &lift);
  let z = add_scaled(&scale(&forward, sine), -cosine, &lift);
  attitude_from_nose_and_shield(&x, &z)
}

/// The bank angle in rad, in `(-pi, pi]`, of an attitude: the inverse of
/// [`attitude_from_wind_angles`] when there is no sideslip. With sideslip it is
/// that of the lift direction in the plane of symmetry.
pub fn bank_angle<T: RealField>(
  quaternion: &Quaternion<T>,
  air_relative_velocity: &Vector3<T>,
  up: &Vector3<T>) -> T
{
  let forward =
    scale(air_relative_velocity, T::one() / norm(air_relative_velocity));
  let r = rotation_matrix(quaternion);
  let body = transpose_vector_product(&r, &forward);
  // L = sin(alpha) x - cos(alpha) z, with (cos, sin) proportional to (u, w).
  let lift = matrix_vector_product(&r, &[body[2], T::zero(), -body[0]]);
  let lift_without_bank = closest_perpendicular(&forward, up);
  let right = cross(&forward, &lift_without_bank);
  dot(&lift, &right).arctangent_2(dot(&lift, &lift_without_bank))
}

#[cfg(test)]
mod tests
{
  use super::*;
  use cosmos_numerical::linear_algebra::fixed_size::quaternion_norm;
  use std::f64::consts::PI;

  const VELOCITIES: [Vector3<f64>; 4] = [
    [7300.0, -900.0, 220.0],
    [-3.0, 0.2, -68.0],
    [0.0, 510.0, 0.0],
    [-1200.0, -2100.0, 640.0],
  ];
  const UPS: [Vector3<f64>; 3] =
    [[0.6, 0.0, 0.8], [-0.48, 0.6, 0.64], [0.0, -0.28, 0.96]];

  fn body_components(q: &Quaternion<f64>, v: &Vector3<f64>) -> Vector3<f64>
  {
    transpose_vector_product(&rotation_matrix(q), v)
  }

  fn assert_close(a: &Vector3<f64>, b: &Vector3<f64>, tolerance: f64)
  {
    for i in 0..3
    {
      assert!((a[i] - b[i]).abs() <= tolerance, "{a:?} {b:?}");
    }
  }

  /// The definition in the contract: `alpha = atan2(w, u)` and no sideslip.
  #[test]
  fn the_wind_comes_in_at_the_angle_of_attack_without_sideslip()
  {
    for v in &VELOCITIES
    {
      let speed = norm(v);
      for up in &UPS
      {
        for alpha in [-0.4_f64, 0.0, 0.3, 1.2, 0.5 * PI, 2.8]
        {
          for bank in [-2.5, 0.0, 0.7, 3.1]
          {
            let q = attitude_from_wind_angles(v, up, alpha, bank);
            assert!((quaternion_norm(&q) - 1.0).abs() < 1.0e-15);
            assert_close(
              &body_components(&q, v),
              &[speed * alpha.cos(), 0.0, speed * alpha.sin()],
              4.0e-15 * speed);
          }
        }
      }
    }
  }

  /// Lift points away from the heat shield. Without bank it is as far up as a
  /// direction across the velocity can be, and a positive bank tilts it to the
  /// right, `v x up`.
  #[test]
  fn lift_is_up_without_bank_and_a_positive_bank_tilts_it_right()
  {
    // Level flight along inertial x, up along z, so right is -y.
    let (v, up) = ([250.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    let alpha = 0.5 * PI;
    // At 90 degrees the wind blows straight on the shield: z = v / |v| and the
    // nose carries the lift direction.
    for (bank, lift) in [
      (0.0, [0.0, 0.0, 1.0]),
      (0.5 * PI, [0.0, -1.0, 0.0]),
      (-0.5 * PI, [0.0, 1.0, 0.0]),
      (PI, [0.0, 0.0, -1.0]),
    ]
    {
      let r = rotation_matrix(&attitude_from_wind_angles(&v, &up, alpha, bank));
      assert_close(&matrix_vector_product(&r, &[1.0, 0.0, 0.0]), &lift, 1.0e-15);
      assert_close(
        &matrix_vector_product(&r, &[0.0, 0.0, 1.0]), &[1.0, 0.0, 0.0], 1.0e-15);
    }
    // At a small angle of attack the shield faces down.
    let r = rotation_matrix(&attitude_from_wind_angles(&v, &up, 0.1, 0.0));
    let shield = matrix_vector_product(&r, &[0.0, 0.0, 1.0]);
    assert!(shield[2] < -0.99);
  }

  #[test]
  fn the_bank_angle_comes_back()
  {
    for v in &VELOCITIES
    {
      for up in &UPS
      {
        for alpha in [0.05, 0.9, 1.5, 2.0]
        {
          for bank in [-3.0, -0.2, 0.0, 1.1, 3.1]
          {
            let q = attitude_from_wind_angles(v, up, alpha, bank);
            let found: f64 = bank_angle(&q, v, up);
            assert!((found - bank).abs() < 1.0e-13, "{found} {bank}");
          }
        }
      }
    }
  }

  /// Of all attitudes with this nose, the shield is closest to the reference:
  /// a roll either way makes the angle to it larger.
  #[test]
  fn the_nose_is_exact_and_the_shield_as_close_as_a_roll_can_bring_it()
  {
    for nose in &VELOCITIES
    {
      for shield in &UPS
      {
        let r = rotation_matrix(&attitude_from_nose(nose, shield));
        let x = matrix_vector_product(&r, &[1.0, 0.0, 0.0]);
        assert_close(&scale(&x, norm(nose)), nose, 4.0e-15 * norm(nose));
        let along = |roll: f64|
          dot(&matrix_vector_product(&r, &[0.0, roll.sin(), roll.cos()]), shield);
        assert!(along(0.0) > along(0.01) && along(0.0) > along(-0.01));
      }
    }
  }

  /// A reference along the axis, a zero one, and one that is almost parallel.
  #[test]
  fn a_parallel_reference_still_gives_an_attitude()
  {
    let nose = [0.0, 0.6, -0.8];
    for shield in [[0.0, 3.0, -4.0], [0.0, -6.0, 8.0], [0.0, 0.0, 0.0]]
    {
      let r = rotation_matrix(&attitude_from_nose(&nose, &shield));
      assert_close(&matrix_vector_product(&r, &[1.0, 0.0, 0.0]), &nose, 4.0e-16);
    }
    for tilt in [1.0e-7, 1.0e-6, 1.0e-3]
    {
      let shield = [tilt, 0.6, -0.8];
      let z = closest_perpendicular(&nose, &shield);
      assert!(dot(&z, &nose).abs() < 4.0e-16);
      assert_close(&z, &[1.0, 0.0, 0.0], 1.0e-8);
    }
    // Falling straight down, belly first: the angle of attack still holds.
    let (v, up) = ([0.0, 0.0, -70.0], [0.0, 0.0, 1.0]);
    let q = attitude_from_wind_angles(&v, &up, 0.5 * PI, 0.4);
    assert_close(&body_components(&q, &v), &[0.0, 0.0, 70.0], 1.0e-13);
  }

  #[test]
  fn single_precision_works_too()
  {
    let v = [7300.0_f32, -900.0, 220.0];
    let q = attitude_from_wind_angles(&v, &[0.6, 0.0, 0.8], 1.2, -0.7);
    let body = transpose_vector_product(&rotation_matrix(&q), &v);
    assert!((body[2].atan2(body[0]) - 1.2).abs() < 1.0e-6);
    assert!(body[1].abs() < 1.0e-6 * norm(&v));
  }
}
