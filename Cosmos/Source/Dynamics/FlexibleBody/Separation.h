//------------------------------------------------------------------------------
/// \file Separation.h
/// \brief One vehicle becomes two: the state in which a part flies on.
///
/// Derivation: documents/derivations/FlexibleBodySixDegreesOfFreedom.md,
/// section 11. The particles of the part keep their places and velocities. The
/// part has its own origin, undeformed positions, shapes and amplitudes, so
/// both must be fitted: the places by Gauss-Newton on the mass-weighted
/// distance, (32), the velocities by the mass-weighted projection (33) with the
/// actual moment arms. The part then has exactly the momentum and the angular
/// momentum its particles had, however bad the fit.
///
/// Rust twin: cosmos_dynamics::flexible_body::separation.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_FLEXIBLE_BODY_SEPARATION_H
#define DYNAMICS_FLEXIBLE_BODY_SEPARATION_H

#include "Dynamics/FlexibleBody/EquationsOfMotion.h"
#include "Dynamics/FlexibleBody/FlexibleBodyError.h"
#include "Dynamics/FlexibleBody/GeneralizedForce.h"
#include "Dynamics/FlexibleBody/Particle.h"
#include "Dynamics/FlexibleBody/ShapeIntegrals.h"
#include "Dynamics/FlexibleBody/State.h"
#include "Utilities/MachineEpsilon.h"

#include <cmath>
#include <concepts>

namespace Dynamics
{
namespace FlexibleBody
{

/// The fit stops when its root-mean-square step is this many machine epsilons
/// of the root-mean-square distance of the particles from the origin of the
/// part. A choice about rounding, not physics.
inline constexpr double FIT_TOLERANCE_IN_EPSILONS {64.0};

/// Gauss-Newton steps before the fit gives up. A choice about effort.
inline constexpr int MAXIMUM_FIT_ITERATIONS {50};

/// The unit quaternion of the turn by |v| about v.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Quaternion<Field> quaternion_from_rotation_vector(
  const Vector3<Field>& v)
{
  const Field angle {norm(v)};
  if (!(angle > static_cast<Field>(0)))
  {
    return Algebra::FixedSize::identity_quaternion<Field>();
  }
  return quaternion_from_axis_angle(
    scale(v, static_cast<Field>(1) / angle), angle);
}

/// load + (m a, m arm x a, m Phi^T a): what a vector `a` at one particle adds
/// to the right side of (32) and (33).
template <std::floating_point Field, int M>
COSMOS_HOST_DEVICE void add_particle_moment(
  const MassParticle<Field, M>& particle,
  const Vector3<Field>& arm,
  const Vector3<Field>& a,
  GeneralizedForce<Field, M>& load)
{
  load.force = add_scaled(load.force, particle.mass, a);
  load.torque = add_scaled(load.torque, particle.mass, cross(arm, a));
  for (int i {0}; i < M; ++i)
  {
    load.generalized[i] += particle.mass * dot(particle.mode_shapes[i], a);
  }
}

/// The state of a part at the instant the joint opens without an impulse.
///
/// The two lists hold the same particles in the same order: the first in the
/// coordinates and shapes of the parent, the second in those of the part. The
/// axes of the part are those of the parent up to a small rotation.
///
/// Returns None and writes `result`, or returns the reason and leaves `result`
/// alone.
template <std::floating_point Field, int N, int M>
[[nodiscard]] COSMOS_HOST_DEVICE FlexibleBodyError separated_state(
  const FlexibleState<Field, N>& parent,
  const MassParticle<Field, N>* const parent_particles,
  const int parent_count,
  const MassParticle<Field, M>* const part_particles,
  const int part_count,
  FlexibleState<Field, M>& result)
{
  if (parent_count != part_count || part_count < 1)
  {
    return FlexibleBodyError::ParticleCountMismatch;
  }
  if (!parent.is_finite())
  {
    return FlexibleBodyError::NonFiniteInput;
  }
  for (int k {0}; k < part_count; ++k)
  {
    if (!std::isfinite(parent_particles[k].mass) ||
      !std::isfinite(part_particles[k].mass) ||
      !parent_particles[k].point().is_finite() ||
      !part_particles[k].point().is_finite())
    {
      return FlexibleBodyError::NonFiniteInput;
    }
    if (parent_particles[k].mass < static_cast<Field>(0) ||
      part_particles[k].mass < static_cast<Field>(0))
    {
      return FlexibleBodyError::NegativeMass;
    }
    if (parent_particles[k].mass != part_particles[k].mass)
    {
      return FlexibleBodyError::ParticleMassMismatch;
    }
  }

  const ShapeIntegrals<Field, M> integrals {
    ShapeIntegrals<Field, M>::from_particles(part_particles, part_count)};
  if (!(integrals.mass > static_cast<Field>(0)))
  {
    return FlexibleBodyError::SingularMassMatrix;
  }

  // Everything below is relative to the O of the parent, in inertial axes: at
  // orbital distance and speed the digits of the vehicle would be lost.
  const Matrix3<Field> parent_rotation {rotation_matrix(parent.quaternion)};
  FlexibleState<Field, M> part {FlexibleState<Field, M>::rigid(
    Algebra::FixedSize::zero_vector<Field>(),
    Algebra::FixedSize::zero_vector<Field>(),
    normalized_quaternion(parent.quaternion),
    Algebra::FixedSize::zero_vector<Field>())};
  Vector3<Field> offset {Algebra::FixedSize::zero_vector<Field>()};
  for (int k {0}; k < part_count; ++k)
  {
    offset = add_scaled(
      offset,
      parent_particles[k].mass,
      subtract(
        parent_particles[k].point().displaced_position(
          parent.generalized_displacement),
        part_particles[k].position));
  }
  part.position = matrix_vector_product(
    parent_rotation, scale(offset, static_cast<Field>(1) / integrals.mass));

  const Field tolerance {
    static_cast<Field>(FIT_TOLERANCE_IN_EPSILONS) *
    Utilities::MACHINE_EPSILON<Field>};
  bool is_fitted {false};
  for (int iteration {0};
    iteration < MAXIMUM_FIT_ITERATIONS && !is_fitted;
    ++iteration)
  {
    const DeformedIntegrals<Field, M> deformed {
      integrals.at(part.generalized_displacement)};
    MassMatrixFactorization<Field, M> factorization;
    if (!MassMatrixFactorization<Field, M>::factorize(
      integrals, deformed, factorization))
    {
      return FlexibleBodyError::SingularMassMatrix;
    }
    const Matrix3<Field> rotation {rotation_matrix(part.quaternion)};
    GeneralizedForce<Field, M> misfit {GeneralizedForce<Field, M>::zero()};
    for (int k {0}; k < part_count; ++k)
    {
      const Vector3<Field> model {part_particles[k].point().displaced_position(
        part.generalized_displacement)};
      const Vector3<Field> actual {matrix_vector_product(
        parent_rotation,
        parent_particles[k].point().displaced_position(
          parent.generalized_displacement))};
      const Vector3<Field> arm {transpose_vector_product(
        rotation, subtract(actual, part.position))};
      add_particle_moment(
        part_particles[k], model, subtract(arm, model), misfit);
    }
    FlexibleAcceleration<Field, M> change;
    if (!factorization.solve(misfit, change))
    {
      return FlexibleBodyError::SingularMassMatrix;
    }
    part.position =
      add(part.position, matrix_vector_product(rotation, change.linear));
    part.quaternion = normalized_quaternion(hamilton_product(
      part.quaternion, quaternion_from_rotation_vector(change.angular)));
    Field squared_step {
      dot(change.linear, misfit.force) + dot(change.angular, misfit.torque)};
    for (int i {0}; i < M; ++i)
    {
      part.generalized_displacement[i] += change.generalized[i];
      squared_step += change.generalized[i] * misfit.generalized[i];
    }
    // Both sums still carry the mass: squared_step is m times the mean square
    // step, and half the trace of J is m times the mean square distance.
    const Field squared_distance {
      (deformed.inertia[0][0] + deformed.inertia[1][1] +
        deformed.inertia[2][2]) / static_cast<Field>(2)};
    is_fitted = squared_step <= tolerance * tolerance * squared_distance;
  }
  if (!is_fitted)
  {
    return FlexibleBodyError::ConfigurationFitDidNotConverge;
  }

  const DeformedIntegrals<Field, M> deformed {
    integrals.at(part.generalized_displacement)};
  MassMatrixFactorization<Field, M> factorization;
  if (!MassMatrixFactorization<Field, M>::factorize(
    integrals, deformed, factorization))
  {
    return FlexibleBodyError::SingularMassMatrix;
  }
  const Matrix3<Field> rotation {rotation_matrix(part.quaternion)};
  GeneralizedForce<Field, M> momentum {GeneralizedForce<Field, M>::zero()};
  for (int k {0}; k < part_count; ++k)
  {
    const BodyPoint<Field, N> point {parent_particles[k].point()};
    const Vector3<Field> actual {matrix_vector_product(
      parent_rotation,
      point.displaced_position(parent.generalized_displacement))};
    const Vector3<Field> velocity {matrix_vector_product(
      parent_rotation, point.relative_velocity(parent))};
    add_particle_moment(
      part_particles[k],
      transpose_vector_product(rotation, subtract(actual, part.position)),
      transpose_vector_product(rotation, velocity),
      momentum);
  }
  FlexibleAcceleration<Field, M> rates;
  if (!factorization.solve(momentum, rates))
  {
    return FlexibleBodyError::SingularMassMatrix;
  }

  part.position = add(parent.position, part.position);
  part.velocity =
    add(parent.velocity, matrix_vector_product(rotation, rates.linear));
  part.angular_velocity = rates.angular;
  for (int i {0}; i < M; ++i)
  {
    part.generalized_velocity[i] = rates.generalized[i];
  }
  result = part;
  return FlexibleBodyError::None;
}

} // namespace FlexibleBody
} // namespace Dynamics

#endif // DYNAMICS_FLEXIBLE_BODY_SEPARATION_H
