//------------------------------------------------------------------------------
/// \file State.h
/// \brief Position, attitude, shape and their rates.
///
/// Derivation: documents/derivations/FlexibleBodySixDegreesOfFreedom.md,
/// sections 2 and 9. Rust twin: cosmos_dynamics::flexible_body::state.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_FLEXIBLE_BODY_STATE_H
#define DYNAMICS_FLEXIBLE_BODY_STATE_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <limits>
#include <type_traits>

namespace Dynamics
{
namespace FlexibleBody
{

using Algebra::FixedSize::Matrix3;
using Algebra::FixedSize::Quaternion;
using Algebra::FixedSize::Vector3;

/// The distance from 1 to the next larger number. A kernel may read this
/// constant, but it may not call std::numeric_limits<Field>::epsilon(), which is
/// a host function (CUDA C++ Programming Guide 13.0.2, sections 18.5.22.4 and
/// 18.5.22.5).
template <std::floating_point Field>
inline constexpr Field MACHINE_EPSILON {std::numeric_limits<Field>::epsilon()};

/// True when every entry is a number: neither NaN nor infinite.
template <std::floating_point Field>
COSMOS_HOST_DEVICE bool is_finite_vector(const Vector3<Field>& v)
{
  return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

/// The time derivative of a state has the same six fields, each divided by a
/// second.
template <std::floating_point Field, int N>
requires (N >= 1)
struct FlexibleState
{
  /// Position of O, inertial components, m.
  Vector3<Field> position;
  /// Velocity of O, inertial components, m/s.
  Vector3<Field> velocity;
  /// Attitude, body to inertial, unit norm.
  Quaternion<Field> quaternion;
  /// Angular velocity of B relative to I, body components, rad/s.
  Vector3<Field> angular_velocity;
  /// eta, [eta_i].
  Field generalized_displacement[N];
  /// eta', [eta_i]/s.
  Field generalized_velocity[N];

  /// A vehicle with eta = eta' = 0.
  COSMOS_HOST_DEVICE static FlexibleState rigid(
    const Vector3<Field>& position,
    const Vector3<Field>& velocity,
    const Quaternion<Field>& quaternion,
    const Vector3<Field>& angular_velocity)
  {
    FlexibleState state;
    state.position = position;
    state.velocity = velocity;
    state.quaternion = quaternion;
    state.angular_velocity = angular_velocity;
    for (int i {0}; i < N; ++i)
    {
      state.generalized_displacement[i] = static_cast<Field>(0);
      state.generalized_velocity[i] = static_cast<Field>(0);
    }
    return state;
  }

  /// this + factor direction, field by field: the one operation a Runge-Kutta
  /// step needs (Numerical/ODE/StateVector.h).
  COSMOS_HOST_DEVICE FlexibleState add_scaled(
    const Field factor,
    const FlexibleState& direction) const
  {
    FlexibleState sum;
    sum.position =
      Algebra::FixedSize::add_scaled(position, factor, direction.position);
    sum.velocity =
      Algebra::FixedSize::add_scaled(velocity, factor, direction.velocity);
    for (int i {0}; i < 4; ++i)
    {
      sum.quaternion[i] = quaternion[i] + factor * direction.quaternion[i];
    }
    sum.angular_velocity = Algebra::FixedSize::add_scaled(
      angular_velocity, factor, direction.angular_velocity);
    for (int i {0}; i < N; ++i)
    {
      sum.generalized_displacement[i] = generalized_displacement[i] +
        factor * direction.generalized_displacement[i];
      sum.generalized_velocity[i] = generalized_velocity[i] +
        factor * direction.generalized_velocity[i];
    }
    return sum;
  }

  /// V = R^T x_O', body components, m/s.
  COSMOS_HOST_DEVICE Vector3<Field> velocity_body() const
  {
    return transpose_vector_product(rotation_matrix(quaternion), velocity);
  }

  /// The same state with the quaternion back on the unit sphere.
  COSMOS_HOST_DEVICE FlexibleState with_unit_quaternion() const
  {
    FlexibleState projected {*this};
    projected.quaternion = normalized_quaternion(quaternion);
    return projected;
  }

  COSMOS_HOST_DEVICE bool is_finite() const
  {
    bool finite {
      is_finite_vector(position) &&
      is_finite_vector(velocity) &&
      is_finite_vector(angular_velocity)};
    for (int i {0}; i < 4; ++i)
    {
      finite = finite && std::isfinite(quaternion[i]);
    }
    for (int i {0}; i < N; ++i)
    {
      finite = finite && std::isfinite(generalized_displacement[i]) &&
        std::isfinite(generalized_velocity[i]);
    }
    return finite;
  }
};

static_assert(std::is_trivially_copyable_v<FlexibleState<double, 3>>);
static_assert(std::is_aggregate_v<FlexibleState<double, 3>>);

} // namespace FlexibleBody
} // namespace Dynamics

#endif // DYNAMICS_FLEXIBLE_BODY_STATE_H
