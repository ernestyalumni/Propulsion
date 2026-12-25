//------------------------------------------------------------------------------
/// \file Invariants.h
/// \brief Momentum, angular momentum and energy of the vehicle.
///
/// Derivation: documents/derivations/FlexibleBodySixDegreesOfFreedom.md,
/// sections 3.4 and 5. Without loads, damping and mass flow the momentum, the
/// angular momentum and the kinetic plus strain energy are constant at any
/// amplitude. Rust twin: cosmos_dynamics::flexible_body::invariants.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_FLEXIBLE_BODY_INVARIANTS_H
#define DYNAMICS_FLEXIBLE_BODY_INVARIANTS_H

#include "Dynamics/FlexibleBody/ShapeIntegrals.h"
#include "Dynamics/FlexibleBody/State.h"
#include "Dynamics/FlexibleBody/StructuralModel.h"

#include <concepts>

namespace Dynamics
{
namespace FlexibleBody
{

/// m V + omega x s + S eta', body components, kg m/s.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE Vector3<Field> body_momentum(
  const ShapeIntegrals<Field, N>& integrals,
  const FlexibleState<Field, N>& state)
{
  return add(
    add(
      scale(state.velocity_body(), integrals.mass),
      cross(
        state.angular_velocity,
        integrals.first_moment_at(state.generalized_displacement))),
    combination(integrals.translation_coupling, state.generalized_velocity));
}

/// P = R (m V + omega x s + S eta'), equation (12): inertial components,
/// kg m/s.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE Vector3<Field> linear_momentum(
  const ShapeIntegrals<Field, N>& integrals,
  const FlexibleState<Field, N>& state)
{
  return matrix_vector_product(
    rotation_matrix(state.quaternion), body_momentum(integrals, state));
}

/// L = x_O x P + R (s x V + J omega + H eta'), equation (13): about the
/// inertial origin, inertial components, kg m^2/s.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE Vector3<Field> angular_momentum(
  const ShapeIntegrals<Field, N>& integrals,
  const FlexibleState<Field, N>& state)
{
  const DeformedIntegrals<Field, N> deformed {
    integrals.at(state.generalized_displacement)};
  const Vector3<Field> about_origin_of_body {add(
    add(
      cross(deformed.first_moment, state.velocity_body()),
      matrix_vector_product(deformed.inertia, state.angular_velocity)),
    combination(deformed.rotation_coupling, state.generalized_velocity))};
  return add(
    cross(state.position, linear_momentum(integrals, state)),
    matrix_vector_product(
      rotation_matrix(state.quaternion), about_origin_of_body));
}

/// Equation (9), J.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE Field kinetic_energy(
  const ShapeIntegrals<Field, N>& integrals,
  const FlexibleState<Field, N>& state)
{
  const Field two {static_cast<Field>(2)};
  const DeformedIntegrals<Field, N> deformed {
    integrals.at(state.generalized_displacement)};
  const Vector3<Field> velocity {state.velocity_body()};
  const Vector3<Field>& omega {state.angular_velocity};
  const Vector3<Field> drift {add(
    cross(omega, deformed.first_moment),
    combination(integrals.translation_coupling, state.generalized_velocity))};
  return integrals.mass * norm_squared(velocity) / two +
    dot(velocity, drift) +
    dot(omega, matrix_vector_product(deformed.inertia, omega)) / two +
    dot(
      omega,
      combination(deformed.rotation_coupling, state.generalized_velocity)) +
    quadratic_form(integrals.modal_mass, state.generalized_velocity) / two;
}

/// -m g . x_O - (R^T g) . s, J, zero for a particle at the inertial origin: the
/// potential of one gravitational acceleration, inertial components, m/s^2.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE Field gravitational_energy(
  const ShapeIntegrals<Field, N>& integrals,
  const FlexibleState<Field, N>& state,
  const Vector3<Field>& gravity_inertial)
{
  const Vector3<Field> gravity {transpose_vector_product(
    rotation_matrix(state.quaternion), gravity_inertial)};
  return -integrals.mass * dot(gravity_inertial, state.position) -
    dot(gravity, integrals.first_moment_at(state.generalized_displacement));
}

} // namespace FlexibleBody
} // namespace Dynamics

#endif // DYNAMICS_FLEXIBLE_BODY_INVARIANTS_H
