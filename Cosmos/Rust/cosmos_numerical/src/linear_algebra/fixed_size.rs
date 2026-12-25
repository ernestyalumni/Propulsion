//! 3-vectors, 3x3 matrices and unit quaternions over a real field, as plain
//! arrays. Twin of `Cosmos/Source/Algebra/FixedSize/FixedSize.h`, which the
//! CUDA kernels share.
//!
//! # Groups and conventions (story 08)
//!
//! A rotation matrix lives in SO(3). A unit quaternion lives in SU(2), which
//! double-covers SO(3): `q` and `-q` give the same rotation. The five choices
//! are those of `Cosmos/QuaternionConventionLab/README.md`:
//!
//! - Hamilton multiplication, `i j = k`;
//! - scalar first, `(w, x, y, z)`;
//! - active rotation of vectors;
//! - body frame to inertial frame, `v_inertial = q (0, v_body) q*`;
//! - `q2 q1` applies `q1`, then `q2`.
//!
//! `cosmos_dynamics::rigid_body::algebra` holds the same convention for `f64`.
//! It keeps its own summation order because its golden vectors are bitwise.

use crate::field::RealField;

pub type Vector3<T> = [T; 3];
/// Row-major: `matrix[row][column]`.
pub type Matrix3<T> = [[T; 3]; 3];
/// Scalar-first Hamilton quaternion `w + x i + y j + z k`.
pub type Quaternion<T> = [T; 4];

pub fn zero_vector<T: RealField>() -> Vector3<T>
{
  [T::zero(); 3]
}

pub fn zero_matrix<T: RealField>() -> Matrix3<T>
{
  [[T::zero(); 3]; 3]
}

pub fn identity_matrix<T: RealField>() -> Matrix3<T>
{
  let (zero, one) = (T::zero(), T::one());
  [[one, zero, zero], [zero, one, zero], [zero, zero, one]]
}

pub fn identity_quaternion<T: RealField>() -> Quaternion<T>
{
  [T::one(), T::zero(), T::zero(), T::zero()]
}

pub fn dot<T: RealField>(a: &Vector3<T>, b: &Vector3<T>) -> T
{
  a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross<T: RealField>(a: &Vector3<T>, b: &Vector3<T>) -> Vector3<T>
{
  [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ]
}

pub fn add<T: RealField>(a: &Vector3<T>, b: &Vector3<T>) -> Vector3<T>
{
  [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn subtract<T: RealField>(a: &Vector3<T>, b: &Vector3<T>) -> Vector3<T>
{
  [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn scale<T: RealField>(a: &Vector3<T>, factor: T) -> Vector3<T>
{
  [a[0] * factor, a[1] * factor, a[2] * factor]
}

/// `a + factor b`.
pub fn add_scaled<T: RealField>(
  a: &Vector3<T>,
  factor: T,
  b: &Vector3<T>) -> Vector3<T>
{
  [a[0] + factor * b[0], a[1] + factor * b[1], a[2] + factor * b[2]]
}

pub fn norm_squared<T: RealField>(a: &Vector3<T>) -> T
{
  dot(a, a)
}

pub fn norm<T: RealField>(a: &Vector3<T>) -> T
{
  norm_squared(a).square_root()
}

pub fn matrix_vector_product<T: RealField>(
  matrix: &Matrix3<T>,
  vector: &Vector3<T>) -> Vector3<T>
{
  [
    dot(&matrix[0], vector),
    dot(&matrix[1], vector),
    dot(&matrix[2], vector),
  ]
}

/// `matrix^T vector`: for a rotation matrix body to inertial, this takes
/// inertial components to body components.
pub fn transpose_vector_product<T: RealField>(
  matrix: &Matrix3<T>,
  vector: &Vector3<T>) -> Vector3<T>
{
  [
    matrix[0][0] * vector[0] + matrix[1][0] * vector[1]
      + matrix[2][0] * vector[2],
    matrix[0][1] * vector[0] + matrix[1][1] * vector[1]
      + matrix[2][1] * vector[2],
    matrix[0][2] * vector[0] + matrix[1][2] * vector[1]
      + matrix[2][2] * vector[2],
  ]
}

pub fn transpose<T: RealField>(matrix: &Matrix3<T>) -> Matrix3<T>
{
  core::array::from_fn(|i| core::array::from_fn(|j| matrix[j][i]))
}

pub fn matrix_product<T: RealField>(
  left: &Matrix3<T>,
  right: &Matrix3<T>) -> Matrix3<T>
{
  core::array::from_fn(|i| {
    core::array::from_fn(|j| {
      left[i][0] * right[0][j] + left[i][1] * right[1][j]
        + left[i][2] * right[2][j]
    })
  })
}

/// The skew matrix of `v`: `hat(v) b = v x b`.
pub fn hat<T: RealField>(v: &Vector3<T>) -> Matrix3<T>
{
  let zero = T::zero();
  [[zero, -v[2], v[1]], [v[2], zero, -v[0]], [-v[1], v[0], zero]]
}

pub fn hamilton_product<T: RealField>(
  a: &Quaternion<T>,
  b: &Quaternion<T>) -> Quaternion<T>
{
  [
    a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
    a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
    a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
    a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
  ]
}

pub fn conjugate<T: RealField>(q: &Quaternion<T>) -> Quaternion<T>
{
  [q[0], -q[1], -q[2], -q[3]]
}

pub fn quaternion_norm<T: RealField>(q: &Quaternion<T>) -> T
{
  (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).square_root()
}

/// `q / |q|`, the nearest point of SU(2). A zero quaternion has none and
/// returns the identity.
pub fn normalized_quaternion<T: RealField>(q: &Quaternion<T>) -> Quaternion<T>
{
  let length = quaternion_norm(q);
  if !(length > T::zero())
  {
    return identity_quaternion();
  }
  [q[0] / length, q[1] / length, q[2] / length, q[3] / length]
}

/// The rotation matrix of a unit quaternion, body components to inertial
/// components. Quadratic in `q`, so `q` and `-q` agree.
pub fn rotation_matrix<T: RealField>(q: &Quaternion<T>) -> Matrix3<T>
{
  let one = T::one();
  let two = one + one;
  let [w, x, y, z] = *q;
  [
    [
      one - two * (y * y + z * z),
      two * (x * y - w * z),
      two * (x * z + w * y),
    ],
    [
      two * (x * y + w * z),
      one - two * (x * x + z * z),
      two * (y * z - w * x),
    ],
    [
      two * (x * z - w * y),
      two * (y * z + w * x),
      one - two * (x * x + y * y),
    ],
  ]
}

/// `dq/dt = (1/2) q (0, omega_body)`, for `omega` in body components.
pub fn quaternion_derivative<T: RealField>(
  q: &Quaternion<T>,
  angular_velocity_body: &Vector3<T>) -> Quaternion<T>
{
  let half = T::one() / (T::one() + T::one());
  let spin = [
    T::zero(),
    angular_velocity_body[0],
    angular_velocity_body[1],
    angular_velocity_body[2],
  ];
  let product = hamilton_product(q, &spin);
  [
    half * product[0],
    half * product[1],
    half * product[2],
    half * product[3],
  ]
}

/// The unit quaternion of a right-handed turn by `angle` about `unit_axis`.
pub fn quaternion_from_axis_angle<T: RealField>(
  unit_axis: &Vector3<T>,
  angle: T) -> Quaternion<T>
{
  let half_angle = angle / (T::one() + T::one());
  let sine = half_angle.sine();
  [
    half_angle.cosine(),
    sine * unit_axis[0],
    sine * unit_axis[1],
    sine * unit_axis[2],
  ]
}

/// A quaternion of a rotation matrix, with `w >= 0` when `w` is the largest
/// component. Divides by the largest of `|w|, |x|, |y|, |z|` (at least 1/2),
/// so no branch is singular.
pub fn quaternion_from_rotation_matrix<T: RealField>(
  m: &Matrix3<T>) -> Quaternion<T>
{
  let one = T::one();
  let two = one + one;
  let four = two + two;
  // Four times the square of each component.
  let squares = [
    one + m[0][0] + m[1][1] + m[2][2],
    one + m[0][0] - m[1][1] - m[2][2],
    one - m[0][0] + m[1][1] - m[2][2],
    one - m[0][0] - m[1][1] + m[2][2],
  ];
  let mut largest = 0;
  for i in 1..4
  {
    if squares[i] > squares[largest]
    {
      largest = i;
    }
  }
  let component = squares[largest].square_root() / two;
  let divisor = four * component;
  let products = [
    // w times x, y, z
    [m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]],
    // x y, x z, y z
    [m[0][1] + m[1][0], m[0][2] + m[2][0], m[1][2] + m[2][1]],
  ];
  let q = match largest
  {
    0 => [
      component,
      products[0][0] / divisor,
      products[0][1] / divisor,
      products[0][2] / divisor,
    ],
    1 => [
      products[0][0] / divisor,
      component,
      products[1][0] / divisor,
      products[1][1] / divisor,
    ],
    2 => [
      products[0][1] / divisor,
      products[1][0] / divisor,
      component,
      products[1][2] / divisor,
    ],
    _ => [
      products[0][2] / divisor,
      products[1][1] / divisor,
      products[1][2] / divisor,
      component,
    ],
  };
  normalized_quaternion(&q)
}

#[cfg(test)]
mod tests
{
  use super::*;

  fn close(a: f64, b: f64)
  {
    assert!((a - b).abs() < 1.0e-14, "{a} vs {b}");
  }

  /// Attitudes that make each of w, x, y, z the largest component in turn.
  fn attitudes() -> Vec<Quaternion<f64>>
  {
    let axes = [
      [1.0, 0.0, 0.0],
      [0.0, 1.0, 0.0],
      [0.0, 0.0, 1.0],
      [0.48, -0.6, 0.64],
    ];
    let mut all = Vec::new();
    for axis in axes
    {
      for angle in [0.0, 0.3, 1.5, 2.9, 3.1, -2.0]
      {
        all.push(quaternion_from_axis_angle(&axis, angle));
      }
    }
    all
  }

  #[test]
  fn a_quarter_turn_about_z_takes_x_to_y()
  {
    let q = quaternion_from_axis_angle(&[0.0, 0.0, 1.0], f64::pi() / 2.0);
    let turned = matrix_vector_product(&rotation_matrix(&q), &[1.0, 0.0, 0.0]);
    close(turned[0], 0.0);
    close(turned[1], 1.0);
    close(turned[2], 0.0);
  }

  #[test]
  fn the_quaternion_double_covers_the_rotation()
  {
    for q in attitudes()
    {
      let minus = [-q[0], -q[1], -q[2], -q[3]];
      assert_eq!(rotation_matrix(&q), rotation_matrix(&minus));
      let back = quaternion_from_rotation_matrix(&rotation_matrix(&q));
      let overlap =
        q[0] * back[0] + q[1] * back[1] + q[2] * back[2] + q[3] * back[3];
      close(overlap.abs(), 1.0);
    }
  }

  #[test]
  fn composition_applies_the_right_factor_first()
  {
    for first in attitudes()
    {
      for second in attitudes()
      {
        let together = rotation_matrix(&hamilton_product(&second, &first));
        let product =
          matrix_product(&rotation_matrix(&second), &rotation_matrix(&first));
        for i in 0..3
        {
          for j in 0..3
          {
            close(together[i][j], product[i][j]);
          }
        }
      }
    }
  }

  #[test]
  fn hat_is_the_cross_product_and_the_transpose_inverts_a_rotation()
  {
    let (a, b) = ([0.3, -1.2, 2.0], [1.1, 0.7, -0.4]);
    assert_eq!(matrix_vector_product(&hat(&a), &b), cross(&a, &b));
    for q in attitudes()
    {
      let r = rotation_matrix(&q);
      let back = transpose_vector_product(&r, &matrix_vector_product(&r, &a));
      for i in 0..3
      {
        close(back[i], a[i]);
      }
    }
  }

  /// dR/dt = R hat(omega) for body rates, checked by a central difference.
  #[test]
  fn the_quaternion_derivative_matches_r_hat_omega()
  {
    let omega = [0.4, -0.9, 0.25];
    let step = 1.0e-6;
    for q in attitudes()
    {
      let rate = quaternion_derivative(&q, &omega);
      let ahead: Quaternion<f64> =
        core::array::from_fn(|i| q[i] + step * rate[i]);
      let behind: Quaternion<f64> =
        core::array::from_fn(|i| q[i] - step * rate[i]);
      let (after, before) =
        (rotation_matrix(&ahead), rotation_matrix(&behind));
      let expected = matrix_product(&rotation_matrix(&q), &hat(&omega));
      for i in 0..3
      {
        for j in 0..3
        {
          let slope = (after[i][j] - before[i][j]) / (2.0 * step);
          assert!((slope - expected[i][j]).abs() < 1.0e-9);
        }
      }
    }
  }
}
