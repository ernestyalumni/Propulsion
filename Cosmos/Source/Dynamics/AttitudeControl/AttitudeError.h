//------------------------------------------------------------------------------
/// \file AttitudeError.h
/// \brief The attitude error on SO(3), taken the short way round, and the
///   feed-forward for a moving command.
///
/// Derivation: documents/derivations/ThrustVectorControl.md, sections 4 and
/// 5.6. Error quaternion: Wie (7.69), p. 429, through the adapter for his
/// scalar-last order. Kinematics: Wie (7.67), p. 428.
///
/// q and -q are the same attitude. Of the two error quaternions the one whose
/// first nonzero component is positive is used, so both give the same torque,
/// also at exactly 180 degrees.
///
/// Rust twin: cosmos_dynamics::attitude_control::attitude_error.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_ATTITUDE_CONTROL_ATTITUDE_ERROR_H
#define DYNAMICS_ATTITUDE_CONTROL_ATTITUDE_ERROR_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <type_traits>

namespace Dynamics
{
namespace AttitudeControl
{

/// The commanded frame: its attitude (commanded frame to inertial), its angular
/// velocity, rad/s, and angular acceleration, rad/s^2, both in components of
/// the commanded frame.
template <std::floating_point Field = double>
struct AttitudeCommand
{
  Algebra::FixedSize::Quaternion<Field> quaternion;
  Algebra::FixedSize::Vector3<Field> angular_velocity;
  Algebra::FixedSize::Vector3<Field> angular_acceleration;

  /// A fixed attitude.
  COSMOS_HOST_DEVICE static AttitudeCommand hold(
    const Algebra::FixedSize::Quaternion<Field>& quaternion)
  {
    return AttitudeCommand {
      quaternion,
      Algebra::FixedSize::zero_vector<Field>(),
      Algebra::FixedSize::zero_vector<Field>()};
  }
};

/// q_e, body components to commanded-frame components, the short way, and the
/// error angular velocity, rad/s, in body components.
template <std::floating_point Field = double>
struct AttitudeError
{
  Algebra::FixedSize::Quaternion<Field> quaternion;
  Algebra::FixedSize::Vector3<Field> angular_velocity;
};

/// Of q and -q, the one whose first nonzero component is positive.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Quaternion<Field> short_way_quaternion(
  const Algebra::FixedSize::Quaternion<Field>& q)
{
  const Field zero {static_cast<Field>(0)};
  for (int i {0}; i < 4; ++i)
  {
    if (q[i] > zero)
    {
      return q;
    }
    if (q[i] < zero)
    {
      return Algebra::FixedSize::Quaternion<Field> {{
        -q[0], -q[1], -q[2], -q[3]}};
    }
  }
  return q;
}

/// q_e = q_c* q taken the short way, omega_e = omega - R_e^T omega_c, for the
/// attitude `quaternion` (unit, body to inertial) and the angular velocity,
/// rad/s, in body components.
template <std::floating_point Field>
COSMOS_HOST_DEVICE AttitudeError<Field> attitude_error(
  const AttitudeCommand<Field>& command,
  const Algebra::FixedSize::Quaternion<Field>& quaternion,
  const Algebra::FixedSize::Vector3<Field>& angular_velocity)
{
  using namespace Algebra::FixedSize;
  const Quaternion<Field> error {short_way_quaternion(
    hamilton_product(conjugate(command.quaternion), quaternion))};
  return AttitudeError<Field> {
    error,
    subtract(
      angular_velocity,
      transpose_vector_product(
        rotation_matrix(error),
        command.angular_velocity))};
}

/// The rotation of q as axis times angle, rad, the short way round: the
/// logarithm of its rotation matrix. Its length is at most pi.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> rotation_vector(
  const Algebra::FixedSize::Quaternion<Field>& q)
{
  using namespace Algebra::FixedSize;
  const Field two {static_cast<Field>(2)};
  const Quaternion<Field> shortest {short_way_quaternion(q)};
  const Vector3<Field> vector {{shortest[1], shortest[2], shortest[3]}};
  const Field sine {norm(vector)};
  if (!(sine > static_cast<Field>(0)))
  {
    // The limit of 2 atan2(s, w)/s for s -> 0 with w = 1.
    return scale(vector, two);
  }
  return scale(vector, two * std::atan2(sine, shortest[0]) / sine);
}

/// R_e^T omega_c' - omega_e x (R_e^T omega_c), (5.7), rad/s^2 in body
/// components: the angular acceleration that keeps the error constant while the
/// command moves.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field>
feed_forward_angular_acceleration(
  const AttitudeCommand<Field>& command,
  const AttitudeError<Field>& error)
{
  using namespace Algebra::FixedSize;
  const Matrix3<Field> rotation {rotation_matrix(error.quaternion)};
  const Vector3<Field> commanded_angular_velocity {
    transpose_vector_product(rotation, command.angular_velocity)};
  return subtract(
    transpose_vector_product(rotation, command.angular_acceleration),
    cross(error.angular_velocity, commanded_angular_velocity));
}

/// Four numbers in Wie's order (q_1, q_2, q_3, q_4), scalar last. A type of its
/// own, so that it cannot be passed where a scalar-first quaternion is meant.
template <std::floating_point Field = double>
struct ScalarLastQuaternion
{
  Field entries[4];
};

/// (w, x, y, z) = (q_4, q_1, q_2, q_3).
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Quaternion<Field>
quaternion_from_scalar_last(const ScalarLastQuaternion<Field>& q)
{
  return Algebra::FixedSize::Quaternion<Field> {{
    q.entries[3], q.entries[0], q.entries[1], q.entries[2]}};
}

template <std::floating_point Field>
COSMOS_HOST_DEVICE ScalarLastQuaternion<Field> scalar_last_from_quaternion(
  const Algebra::FixedSize::Quaternion<Field>& q)
{
  return ScalarLastQuaternion<Field> {{q[1], q[2], q[3], q[0]}};
}

static_assert(std::is_trivially_copyable_v<AttitudeCommand<double>>);
static_assert(std::is_trivially_copyable_v<AttitudeError<double>>);
static_assert(std::is_trivially_copyable_v<ScalarLastQuaternion<double>>);

} // namespace AttitudeControl
} // namespace Dynamics

#endif // DYNAMICS_ATTITUDE_CONTROL_ATTITUDE_ERROR_H
