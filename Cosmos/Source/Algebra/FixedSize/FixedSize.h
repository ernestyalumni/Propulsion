//------------------------------------------------------------------------------
/// \file FixedSize.h
/// \brief 3-vectors, 3x3 matrices and unit quaternions as plain aggregates,
///   usable on the host and in CUDA kernels.
///
/// Groups and conventions (story 08). A rotation matrix lives in SO(3). A unit
/// quaternion lives in SU(2), which double-covers SO(3): q and -q give the same
/// rotation. The five choices are those of
/// Cosmos/QuaternionConventionLab/README.md:
///   - Hamilton multiplication, i j = k;
///   - scalar first, (w, x, y, z);
///   - active rotation of vectors;
///   - body frame to inertial frame, v_inertial = q (0, v_body) q*;
///   - q2 q1 applies q1, then q2.
///
/// Algebra::Modules::Vectors::Vector3 has a virtual destructor, so its objects
/// carry a host vtable pointer and cannot be copied to a device. These types
/// are trivially copyable.
///
/// Rust twin: cosmos_numerical::linear_algebra::fixed_size.
//------------------------------------------------------------------------------
#ifndef ALGEBRA_FIXED_SIZE_FIXED_SIZE_H
#define ALGEBRA_FIXED_SIZE_FIXED_SIZE_H

#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>

namespace Algebra
{
namespace FixedSize
{

template <std::floating_point Field = double>
struct Vector3
{
  Field entries[3];

  COSMOS_HOST_DEVICE Field& operator[](const int i)
  {
    return entries[i];
  }

  COSMOS_HOST_DEVICE const Field& operator[](const int i) const
  {
    return entries[i];
  }
};

/// Row-major: matrix[row][column].
template <std::floating_point Field = double>
struct Matrix3
{
  Vector3<Field> rows[3];

  COSMOS_HOST_DEVICE Vector3<Field>& operator[](const int i)
  {
    return rows[i];
  }

  COSMOS_HOST_DEVICE const Vector3<Field>& operator[](const int i) const
  {
    return rows[i];
  }
};

/// Scalar-first Hamilton quaternion w + x i + y j + z k.
template <std::floating_point Field = double>
struct Quaternion
{
  Field entries[4];

  COSMOS_HOST_DEVICE Field& operator[](const int i)
  {
    return entries[i];
  }

  COSMOS_HOST_DEVICE const Field& operator[](const int i) const
  {
    return entries[i];
  }
};

template <std::floating_point Field = double>
COSMOS_HOST_DEVICE Vector3<Field> zero_vector()
{
  return Vector3<Field> {{
    static_cast<Field>(0),
    static_cast<Field>(0),
    static_cast<Field>(0)}};
}

template <std::floating_point Field = double>
COSMOS_HOST_DEVICE Matrix3<Field> zero_matrix()
{
  return Matrix3<Field> {{
    zero_vector<Field>(),
    zero_vector<Field>(),
    zero_vector<Field>()}};
}

template <std::floating_point Field = double>
COSMOS_HOST_DEVICE Matrix3<Field> identity_matrix()
{
  Matrix3<Field> identity {zero_matrix<Field>()};
  for (int i {0}; i < 3; ++i)
  {
    identity[i][i] = static_cast<Field>(1);
  }
  return identity;
}

template <std::floating_point Field = double>
COSMOS_HOST_DEVICE Quaternion<Field> identity_quaternion()
{
  return Quaternion<Field> {{
    static_cast<Field>(1),
    static_cast<Field>(0),
    static_cast<Field>(0),
    static_cast<Field>(0)}};
}

template <std::floating_point Field>
COSMOS_HOST_DEVICE Field dot(const Vector3<Field>& a, const Vector3<Field>& b)
{
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

template <std::floating_point Field>
COSMOS_HOST_DEVICE Vector3<Field> cross(
  const Vector3<Field>& a,
  const Vector3<Field>& b)
{
  return Vector3<Field> {{
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0]}};
}

template <std::floating_point Field>
COSMOS_HOST_DEVICE Vector3<Field> add(
  const Vector3<Field>& a,
  const Vector3<Field>& b)
{
  return Vector3<Field> {{a[0] + b[0], a[1] + b[1], a[2] + b[2]}};
}

template <std::floating_point Field>
COSMOS_HOST_DEVICE Vector3<Field> subtract(
  const Vector3<Field>& a,
  const Vector3<Field>& b)
{
  return Vector3<Field> {{a[0] - b[0], a[1] - b[1], a[2] - b[2]}};
}

template <std::floating_point Field>
COSMOS_HOST_DEVICE Vector3<Field> scale(
  const Vector3<Field>& a,
  const Field factor)
{
  return Vector3<Field> {{a[0] * factor, a[1] * factor, a[2] * factor}};
}

/// a + factor b.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Vector3<Field> add_scaled(
  const Vector3<Field>& a,
  const Field factor,
  const Vector3<Field>& b)
{
  return Vector3<Field> {{
    a[0] + factor * b[0],
    a[1] + factor * b[1],
    a[2] + factor * b[2]}};
}

template <std::floating_point Field>
COSMOS_HOST_DEVICE Field norm_squared(const Vector3<Field>& a)
{
  return dot(a, a);
}

template <std::floating_point Field>
COSMOS_HOST_DEVICE Field norm(const Vector3<Field>& a)
{
  return std::sqrt(norm_squared(a));
}

template <std::floating_point Field>
COSMOS_HOST_DEVICE Vector3<Field> matrix_vector_product(
  const Matrix3<Field>& matrix,
  const Vector3<Field>& vector)
{
  return Vector3<Field> {{
    dot(matrix[0], vector),
    dot(matrix[1], vector),
    dot(matrix[2], vector)}};
}

/// matrix^T vector: for a rotation matrix body to inertial, this takes
/// inertial components to body components.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Vector3<Field> transpose_vector_product(
  const Matrix3<Field>& matrix,
  const Vector3<Field>& vector)
{
  return Vector3<Field> {{
    matrix[0][0] * vector[0] + matrix[1][0] * vector[1] +
      matrix[2][0] * vector[2],
    matrix[0][1] * vector[0] + matrix[1][1] * vector[1] +
      matrix[2][1] * vector[2],
    matrix[0][2] * vector[0] + matrix[1][2] * vector[1] +
      matrix[2][2] * vector[2]}};
}

template <std::floating_point Field>
COSMOS_HOST_DEVICE Matrix3<Field> transpose(const Matrix3<Field>& matrix)
{
  Matrix3<Field> result {zero_matrix<Field>()};
  for (int i {0}; i < 3; ++i)
  {
    for (int j {0}; j < 3; ++j)
    {
      result[i][j] = matrix[j][i];
    }
  }
  return result;
}

template <std::floating_point Field>
COSMOS_HOST_DEVICE Matrix3<Field> matrix_product(
  const Matrix3<Field>& left,
  const Matrix3<Field>& right)
{
  Matrix3<Field> result {zero_matrix<Field>()};
  for (int i {0}; i < 3; ++i)
  {
    for (int j {0}; j < 3; ++j)
    {
      result[i][j] = left[i][0] * right[0][j] + left[i][1] * right[1][j] +
        left[i][2] * right[2][j];
    }
  }
  return result;
}

/// The skew matrix of v: hat(v) b = v x b.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Matrix3<Field> hat(const Vector3<Field>& v)
{
  const Field zero {static_cast<Field>(0)};
  return Matrix3<Field> {{
    Vector3<Field> {{zero, -v[2], v[1]}},
    Vector3<Field> {{v[2], zero, -v[0]}},
    Vector3<Field> {{-v[1], v[0], zero}}}};
}

template <std::floating_point Field>
COSMOS_HOST_DEVICE Quaternion<Field> hamilton_product(
  const Quaternion<Field>& a,
  const Quaternion<Field>& b)
{
  return Quaternion<Field> {{
    a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
    a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
    a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
    a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]}};
}

template <std::floating_point Field>
COSMOS_HOST_DEVICE Quaternion<Field> conjugate(const Quaternion<Field>& q)
{
  return Quaternion<Field> {{q[0], -q[1], -q[2], -q[3]}};
}

template <std::floating_point Field>
COSMOS_HOST_DEVICE Field quaternion_norm(const Quaternion<Field>& q)
{
  return std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
}

/// q / |q|, the nearest point of SU(2). A zero quaternion has none and returns
/// the identity.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Quaternion<Field> normalized_quaternion(
  const Quaternion<Field>& q)
{
  const Field length {quaternion_norm(q)};
  if (!(length > static_cast<Field>(0)))
  {
    return identity_quaternion<Field>();
  }
  return Quaternion<Field> {{
    q[0] / length,
    q[1] / length,
    q[2] / length,
    q[3] / length}};
}

/// The rotation matrix of a unit quaternion, body components to inertial
/// components. Quadratic in q, so q and -q agree.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Matrix3<Field> rotation_matrix(const Quaternion<Field>& q)
{
  const Field one {static_cast<Field>(1)};
  const Field two {static_cast<Field>(2)};
  const Field w {q[0]};
  const Field x {q[1]};
  const Field y {q[2]};
  const Field z {q[3]};
  return Matrix3<Field> {{
    Vector3<Field> {{
      one - two * (y * y + z * z),
      two * (x * y - w * z),
      two * (x * z + w * y)}},
    Vector3<Field> {{
      two * (x * y + w * z),
      one - two * (x * x + z * z),
      two * (y * z - w * x)}},
    Vector3<Field> {{
      two * (x * z - w * y),
      two * (y * z + w * x),
      one - two * (x * x + y * y)}}}};
}

/// dq/dt = (1/2) q (0, omega_body), for omega in body components.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Quaternion<Field> quaternion_derivative(
  const Quaternion<Field>& q,
  const Vector3<Field>& angular_velocity_body)
{
  const Field half {static_cast<Field>(1) / static_cast<Field>(2)};
  const Quaternion<Field> spin {{
    static_cast<Field>(0),
    angular_velocity_body[0],
    angular_velocity_body[1],
    angular_velocity_body[2]}};
  const Quaternion<Field> product {hamilton_product(q, spin)};
  return Quaternion<Field> {{
    half * product[0],
    half * product[1],
    half * product[2],
    half * product[3]}};
}

/// The unit quaternion of a right-handed turn by angle about unit_axis.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Quaternion<Field> quaternion_from_axis_angle(
  const Vector3<Field>& unit_axis,
  const Field angle)
{
  const Field half_angle {angle / static_cast<Field>(2)};
  const Field sine {std::sin(half_angle)};
  return Quaternion<Field> {{
    std::cos(half_angle),
    sine * unit_axis[0],
    sine * unit_axis[1],
    sine * unit_axis[2]}};
}

/// A quaternion of a rotation matrix, with w >= 0 when w is the largest
/// component. Divides by the largest of |w|, |x|, |y|, |z| (at least 1/2), so
/// no branch is singular.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Quaternion<Field> quaternion_from_rotation_matrix(
  const Matrix3<Field>& m)
{
  const Field one {static_cast<Field>(1)};
  const Field two {static_cast<Field>(2)};
  const Field four {static_cast<Field>(4)};
  // Four times the square of each component.
  const Field squares[4] {
    one + m[0][0] + m[1][1] + m[2][2],
    one + m[0][0] - m[1][1] - m[2][2],
    one - m[0][0] + m[1][1] - m[2][2],
    one - m[0][0] - m[1][1] + m[2][2]};
  int largest {0};
  for (int i {1}; i < 4; ++i)
  {
    if (squares[i] > squares[largest])
    {
      largest = i;
    }
  }
  const Field component {std::sqrt(squares[largest]) / two};
  const Field divisor {four * component};
  const Field wx {(m[2][1] - m[1][2]) / divisor};
  const Field wy {(m[0][2] - m[2][0]) / divisor};
  const Field wz {(m[1][0] - m[0][1]) / divisor};
  const Field xy {(m[0][1] + m[1][0]) / divisor};
  const Field xz {(m[0][2] + m[2][0]) / divisor};
  const Field yz {(m[1][2] + m[2][1]) / divisor};
  Quaternion<Field> q {{component, wx, wy, wz}};
  if (largest == 1)
  {
    q = Quaternion<Field> {{wx, component, xy, xz}};
  }
  else if (largest == 2)
  {
    q = Quaternion<Field> {{wy, xy, component, yz}};
  }
  else if (largest == 3)
  {
    q = Quaternion<Field> {{wz, xz, yz, component}};
  }
  return normalized_quaternion(q);
}

} // namespace FixedSize
} // namespace Algebra

#endif // ALGEBRA_FIXED_SIZE_FIXED_SIZE_H
