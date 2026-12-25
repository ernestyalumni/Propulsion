//------------------------------------------------------------------------------
/// \file GeneralizedForce.h
/// \brief A load on the vehicle: force, torque about O and modal forces.
///
/// Derivation: documents/derivations/FlexibleBodySixDegreesOfFreedom.md,
/// sections 3.2, 6.1 and 6.2. Rust twin:
/// cosmos_dynamics::flexible_body::generalized_force.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_FLEXIBLE_BODY_GENERALIZED_FORCE_H
#define DYNAMICS_FLEXIBLE_BODY_GENERALIZED_FORCE_H

#include "Dynamics/FlexibleBody/Particle.h"
#include "Dynamics/FlexibleBody/ShapeIntegrals.h"
#include "Dynamics/FlexibleBody/State.h"

#include <concepts>
#include <type_traits>

namespace Dynamics
{
namespace FlexibleBody
{

/// The load (F, T, Q) whose power on the motion (V, omega, eta') is
/// F . V + T . omega + Q . eta'.
template <std::floating_point Field, int N>
requires (N >= 1)
struct GeneralizedForce
{
  /// Body components, N.
  Vector3<Field> force;
  /// About O, body components, N m.
  Vector3<Field> torque;
  /// Q_i, J/[eta_i].
  Field generalized[N];

  COSMOS_HOST_DEVICE static GeneralizedForce zero()
  {
    GeneralizedForce load;
    load.force = Algebra::FixedSize::zero_vector<Field>();
    load.torque = Algebra::FixedSize::zero_vector<Field>();
    for (int i {0}; i < N; ++i)
    {
      load.generalized[i] = static_cast<Field>(0);
    }
    return load;
  }

  COSMOS_HOST_DEVICE GeneralizedForce add(const GeneralizedForce& other) const
  {
    GeneralizedForce sum;
    sum.force = Algebra::FixedSize::add(force, other.force);
    sum.torque = Algebra::FixedSize::add(torque, other.torque);
    for (int i {0}; i < N; ++i)
    {
      sum.generalized[i] = generalized[i] + other.generalized[i];
    }
    return sum;
  }

  /// A force, body components, N, at a point of the structure, equation (15).
  /// It acts at the present place of the point, and in the direction it has
  /// now: a thrust that turns with the bent structure is the caller's turn.
  COSMOS_HOST_DEVICE static GeneralizedForce point_force(
    const Vector3<Field>& force,
    const BodyPoint<Field, N>& point,
    const FlexibleState<Field, N>& state)
  {
    GeneralizedForce load;
    load.force = force;
    load.torque = cross(
      point.displaced_position(state.generalized_displacement), force);
    for (int i {0}; i < N; ++i)
    {
      load.generalized[i] = dot(point.mode_shapes[i], force);
    }
    return load;
  }

  /// One gravitational acceleration, inertial components, m/s^2, for every
  /// particle: F = m g, T = s x g, Q_i = S_i . g.
  COSMOS_HOST_DEVICE static GeneralizedForce uniform_gravity(
    const ShapeIntegrals<Field, N>& integrals,
    const FlexibleState<Field, N>& state,
    const Vector3<Field>& gravity_inertial)
  {
    const Vector3<Field> gravity {transpose_vector_product(
      rotation_matrix(state.quaternion), gravity_inertial)};
    GeneralizedForce load;
    load.force = Algebra::FixedSize::scale(gravity, integrals.mass);
    load.torque = cross(
      integrals.first_moment_at(state.generalized_displacement), gravity);
    for (int i {0}; i < N; ++i)
    {
      load.generalized[i] = dot(integrals.translation_coupling[i], gravity);
    }
    return load;
  }

  /// F . V + T . omega + Q . eta', W.
  COSMOS_HOST_DEVICE Field power(const FlexibleState<Field, N>& state) const
  {
    Field sum {
      dot(force, state.velocity_body()) + dot(torque, state.angular_velocity)};
    for (int i {0}; i < N; ++i)
    {
      sum += generalized[i] * state.generalized_velocity[i];
    }
    return sum;
  }
};

static_assert(std::is_trivially_copyable_v<GeneralizedForce<double, 3>>);
static_assert(std::is_aggregate_v<GeneralizedForce<double, 3>>);

} // namespace FlexibleBody
} // namespace Dynamics

#endif // DYNAMICS_FLEXIBLE_BODY_GENERALIZED_FORCE_H
