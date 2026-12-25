//------------------------------------------------------------------------------
/// \file StateVector.h
/// \brief Classical RK4 on a structured state, for the host and CUDA kernels.
///
/// A flight state is a pose, velocities and modal amplitudes, so it is a struct
/// rather than an array. The only vector-space operation a Runge-Kutta step
/// needs is y + factor k, which the state supplies as add_scaled.
///
/// Tableau: Hairer, Norsett and Wanner, Solving ODEs I, section II.1, Table 1.2
/// (left). Rust twin: cosmos_numerical::ode::runge_kutta::state_vector.
//------------------------------------------------------------------------------
#ifndef NUMERICAL_ODE_STATE_VECTOR_H
#define NUMERICAL_ODE_STATE_VECTOR_H

#include "Utilities/HostDevice.h"

#include <concepts>

namespace Numerical
{
namespace ODE
{

/// A state whose derivative has the same shape.
template <typename State, typename Field>
concept StateVector = requires(
  const State& y,
  const Field factor,
  const State& direction)
{
  { y.add_scaled(factor, direction) } -> std::same_as<State>;
};

/// One step y(t) -> y(t + h) of classical RK4 for y' = f(t, y).
///
/// A unit quaternion inside the state leaves SU(2) by O(h^5) per step; the
/// caller projects it back after the step.
template <std::floating_point Field, typename State, typename RightHandSide>
requires StateVector<State, Field>
COSMOS_HOST_DEVICE State runge_kutta_4_step_state(
  const RightHandSide& f,
  const Field t,
  const State& y,
  const Field h)
{
  const Field half {static_cast<Field>(1.0 / 2.0)};
  const Field one {static_cast<Field>(1)};
  const Field sixth {static_cast<Field>(1.0 / 6.0)};
  const Field third {static_cast<Field>(1.0 / 3.0)};
  const State k1 {f(t, y)};
  const State k2 {f(t + half * h, y.add_scaled(h * half, k1))};
  const State k3 {f(t + half * h, y.add_scaled(h * half, k2))};
  const State k4 {f(t + one * h, y.add_scaled(h * one, k3))};
  return y.add_scaled(h * sixth, k1)
    .add_scaled(h * third, k2)
    .add_scaled(h * third, k3)
    .add_scaled(h * sixth, k4);
}

} // namespace ODE
} // namespace Numerical

#endif // NUMERICAL_ODE_STATE_VECTOR_H
