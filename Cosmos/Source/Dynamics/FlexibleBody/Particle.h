//------------------------------------------------------------------------------
/// \file Particle.h
/// \brief Points and point masses that follow the body frame and the shapes.
///
/// Derivation: documents/derivations/FlexibleBodySixDegreesOfFreedom.md,
/// sections 1 and 2. Rust twin: cosmos_dynamics::flexible_body::particle.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_FLEXIBLE_BODY_PARTICLE_H
#define DYNAMICS_FLEXIBLE_BODY_PARTICLE_H

#include "Dynamics/FlexibleBody/FlexibleBodyError.h"
#include "Dynamics/FlexibleBody/State.h"

#include <cmath>
#include <concepts>
#include <type_traits>

namespace Dynamics
{
namespace FlexibleBody
{

/// sum_i amplitudes[i] vectors[i].
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE Vector3<Field> combination(
  const Vector3<Field> (&vectors)[N],
  const Field (&amplitudes)[N])
{
  Vector3<Field> sum {Algebra::FixedSize::zero_vector<Field>()};
  for (int i {0}; i < N; ++i)
  {
    sum = add_scaled(sum, amplitudes[i], vectors[i]);
  }
  return sum;
}

/// A point of the structure: where it stands in the undeformed vehicle, and
/// where each shape moves it. Loads, engines, sensors and feed lines attach to
/// body points.
template <std::floating_point Field, int N>
requires (N >= 1)
struct BodyPoint
{
  /// Undeformed position rho from O, m.
  Vector3<Field> position;
  /// Displacement per unit of generalized displacement i, m/[eta_i].
  Vector3<Field> mode_shapes[N];

  /// Host only. Throws std::invalid_argument for NaN and infinity.
  static BodyPoint make(
    const Vector3<Field>& position,
    const Vector3<Field> (&mode_shapes)[N])
  {
    BodyPoint point;
    point.position = position;
    for (int i {0}; i < N; ++i)
    {
      point.mode_shapes[i] = mode_shapes[i];
    }
    if (!point.is_finite())
    {
      throw_unless_none(FlexibleBodyError::NonFiniteInput);
    }
    return point;
  }

  COSMOS_HOST_DEVICE bool is_finite() const
  {
    bool finite {is_finite_vector(position)};
    for (int i {0}; i < N; ++i)
    {
      finite = finite && is_finite_vector(mode_shapes[i]);
    }
    return finite;
  }

  /// p = rho + sum_i Phi_i eta_i, equation (1): body components, from O, m.
  COSMOS_HOST_DEVICE Vector3<Field> displaced_position(
    const Field (&generalized_displacement)[N]) const
  {
    return add(position, combination(mode_shapes, generalized_displacement));
  }

  /// omega x p + Phi eta': the velocity relative to O, body components, m/s.
  COSMOS_HOST_DEVICE Vector3<Field> relative_velocity(
    const FlexibleState<Field, N>& state) const
  {
    return add(
      cross(
        state.angular_velocity,
        displaced_position(state.generalized_displacement)),
      combination(mode_shapes, state.generalized_velocity));
  }

  /// x_O + R p, inertial components, m.
  COSMOS_HOST_DEVICE Vector3<Field> inertial_position(
    const FlexibleState<Field, N>& state) const
  {
    return add(
      state.position,
      matrix_vector_product(
        rotation_matrix(state.quaternion),
        displaced_position(state.generalized_displacement)));
  }

  /// x_O' + R (omega x p + Phi eta'), inertial components, m/s.
  COSMOS_HOST_DEVICE Vector3<Field> inertial_velocity(
    const FlexibleState<Field, N>& state) const
  {
    return add(
      state.velocity,
      matrix_vector_product(
        rotation_matrix(state.quaternion),
        relative_velocity(state)));
  }
};

/// A point mass that follows the body frame and the shapes.
template <std::floating_point Field, int N>
requires (N >= 1)
struct MassParticle
{
  /// kg.
  Field mass;
  /// Undeformed position rho from O, m.
  Vector3<Field> position;
  /// Displacement per unit of generalized displacement i, m/[eta_i].
  Vector3<Field> mode_shapes[N];

  /// Host only. Zero mass is allowed. Throws std::invalid_argument for a
  /// negative mass and for NaN and infinity.
  static MassParticle make(
    const Field mass,
    const BodyPoint<Field, N>& point)
  {
    if (!std::isfinite(mass) || !point.is_finite())
    {
      throw_unless_none(FlexibleBodyError::NonFiniteInput);
    }
    if (mass < static_cast<Field>(0))
    {
      throw_unless_none(FlexibleBodyError::NegativeMass);
    }
    MassParticle particle;
    particle.mass = mass;
    particle.position = point.position;
    for (int i {0}; i < N; ++i)
    {
      particle.mode_shapes[i] = point.mode_shapes[i];
    }
    return particle;
  }

  COSMOS_HOST_DEVICE BodyPoint<Field, N> point() const
  {
    BodyPoint<Field, N> result;
    result.position = position;
    for (int i {0}; i < N; ++i)
    {
      result.mode_shapes[i] = mode_shapes[i];
    }
    return result;
  }
};

static_assert(std::is_trivially_copyable_v<BodyPoint<double, 3>>);
static_assert(std::is_aggregate_v<BodyPoint<double, 3>>);
static_assert(std::is_trivially_copyable_v<MassParticle<double, 3>>);
static_assert(std::is_aggregate_v<MassParticle<double, 3>>);

} // namespace FlexibleBody
} // namespace Dynamics

#endif // DYNAMICS_FLEXIBLE_BODY_PARTICLE_H
