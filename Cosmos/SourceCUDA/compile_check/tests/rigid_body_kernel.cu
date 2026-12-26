//------------------------------------------------------------------------------
/// \file rigid_body_kernel.cu
/// \brief Second positive control: a constrained kernel template that steps a
///   torque-free rigid body with the library's RK4, in double and in float.
///
/// It uses every function of FixedSize.h that a flight kernel needs, the
/// StateVector concept, and a right-hand side passed as a function object.
//------------------------------------------------------------------------------
#include "Algebra/FixedSize/FixedSize.h"
#include "Numerical/ODE/StateVector.h"

#include <cuda_runtime.h>

#include <concepts>
#include <type_traits>

namespace FixedSize = Algebra::FixedSize;

template <std::floating_point Field>
struct RigidBodyState
{
  FixedSize::Quaternion<Field> quaternion;
  FixedSize::Vector3<Field> angular_velocity;

  COSMOS_HOST_DEVICE RigidBodyState add_scaled(
    const Field factor,
    const RigidBodyState& direction) const
  {
    RigidBodyState result {*this};
    for (int i {0}; i < 4; ++i)
    {
      result.quaternion[i] += factor * direction.quaternion[i];
    }
    result.angular_velocity = FixedSize::add_scaled(
      angular_velocity, factor, direction.angular_velocity);
    return result;
  }
};

/// Euler's equations for principal moments of inertia, no torque.
template <std::floating_point Field>
struct TorqueFreeRotation
{
  FixedSize::Vector3<Field> principal_inertia;

  COSMOS_HOST_DEVICE RigidBodyState<Field> operator()(
    const Field /* t */,
    const RigidBodyState<Field>& state) const
  {
    const FixedSize::Vector3<Field>& omega {state.angular_velocity};
    const FixedSize::Vector3<Field> angular_momentum {{
      principal_inertia[0] * omega[0],
      principal_inertia[1] * omega[1],
      principal_inertia[2] * omega[2]}};
    const FixedSize::Vector3<Field> torque {
      FixedSize::cross(angular_momentum, omega)};
    return RigidBodyState<Field> {
      FixedSize::quaternion_derivative(state.quaternion, omega),
      FixedSize::Vector3<Field> {{
        torque[0] / principal_inertia[0],
        torque[1] / principal_inertia[1],
        torque[2] / principal_inertia[2]}}};
  }
};

static_assert(std::is_trivially_copyable_v<RigidBodyState<double>>);
static_assert(std::is_trivially_copyable_v<TorqueFreeRotation<double>>);
static_assert(Numerical::ODE::StateVector<RigidBodyState<double>, double>);

template <std::floating_point Field, typename RightHandSide>
requires std::is_trivially_copyable_v<RightHandSide>
__global__ void step_batch(
  RigidBodyState<Field>* const states,
  const RightHandSide right_hand_side,
  const Field step,
  const int number_of_steps,
  const int number_of_states)
{
  const int i {static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x)};
  if (i >= number_of_states)
  {
    return;
  }
  RigidBodyState<Field> state {states[i]};
  Field t {static_cast<Field>(0)};
  for (int n {0}; n < number_of_steps; ++n)
  {
    state = Numerical::ODE::runge_kutta_4_step_state(
      right_hand_side, t, state, step);
    state.quaternion = FixedSize::normalized_quaternion(state.quaternion);
    t += step;
  }
  states[i] = state;
}

template __global__ void step_batch(
  RigidBodyState<double>*, TorqueFreeRotation<double>, double, int, int);
template __global__ void step_batch(
  RigidBodyState<float>*, TorqueFreeRotation<float>, float, int, int);

/// The remaining functions of FixedSize.h, each reached from the device.
__global__ void attitude_round_trip(
  FixedSize::Quaternion<double>* const quaternions,
  FixedSize::Vector3<double>* const vectors)
{
  const int i {static_cast<int>(threadIdx.x)};
  const FixedSize::Matrix3<double> rotation {
    FixedSize::rotation_matrix(quaternions[i])};
  const FixedSize::Matrix3<double> product {FixedSize::matrix_product(
    FixedSize::transpose(rotation), FixedSize::hat(vectors[i]))};
  const FixedSize::Vector3<double> axis {FixedSize::scale(
    vectors[i], 1.0 / FixedSize::norm(vectors[i]))};
  vectors[i] = FixedSize::subtract(
    FixedSize::matrix_vector_product(product, axis),
    FixedSize::transpose_vector_product(rotation, axis));
  quaternions[i] = FixedSize::hamilton_product(
    FixedSize::quaternion_from_rotation_matrix(rotation),
    FixedSize::conjugate(
      FixedSize::quaternion_from_axis_angle(axis, 0.25)));
}
