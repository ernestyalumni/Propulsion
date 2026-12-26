//------------------------------------------------------------------------------
/// \file EquationsOfMotion.h
/// \brief The accelerations of a flexible, sloshing vehicle, and one step.
///
/// Derivation: documents/derivations/FlexibleBodySixDegreesOfFreedom.md,
/// sections 3, 8 and 9. In body components, with a_O the inertial acceleration
/// of O:
///
///   [ m 1     -hat(s)  S ] [ a_O    ]   [ F - w x (w x s) - 2 w x (S eta')   ]
///   [ hat(s)   J       H ] [ omega' ] = [ T - w x (J w + H eta') - J'_eta w  ]
///   [ S^T      H^T     M ] [ eta''  ]   [ Q_i + (1/2) w^T (dJ/d eta_i) w
///                                              - 2 w . sum_j G_ji eta'_j     ]
///
/// and J'_eta = sum_i eta'_i dJ/d eta_i, equation (8). The modes are eliminated
/// first, so two factorizations of orders N and 6 solve the system.
///
/// Rust twin: cosmos_dynamics::flexible_body::equations_of_motion.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_FLEXIBLE_BODY_EQUATIONS_OF_MOTION_H
#define DYNAMICS_FLEXIBLE_BODY_EQUATIONS_OF_MOTION_H

#include "Dynamics/FlexibleBody/GeneralizedForce.h"
#include "Dynamics/FlexibleBody/ShapeIntegrals.h"
#include "Dynamics/FlexibleBody/State.h"
#include "Numerical/LinearAlgebra/CholeskyFactorization.h"
#include "Numerical/ODE/StateVector.h"
#include "Utilities/MachineEpsilon.h"

#include <cmath>
#include <concepts>
#include <type_traits>

namespace Dynamics
{
namespace FlexibleBody
{

/// Margin over the rounding error in the two tests for a singular mass matrix,
/// (29) and (29a) of the note. Not physics: a pivot, or an energy, below
/// ROUNDING_SAFETY_FACTOR (N + 6) epsilon of what it is made of cannot be told
/// from zero.
inline constexpr double ROUNDING_SAFETY_FACTOR {16.0};

/// Translation and rotation, three components each.
inline constexpr int RIGID {6};

/// 16 (N + 6) epsilon.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE Field rounding_tolerance()
{
  return static_cast<Field>(ROUNDING_SAFETY_FACTOR) *
    static_cast<Field>(N + RIGID) * Utilities::MACHINE_EPSILON<Field>;
}

/// The unknowns of the equations of motion, in body components.
template <std::floating_point Field, int N>
requires (N >= 1)
struct FlexibleAcceleration
{
  /// a_O, the inertial acceleration of O, m/s^2. It includes gravity.
  Vector3<Field> linear;
  /// omega', rad/s^2.
  Vector3<Field> angular;
  /// eta'', [eta_i]/s^2.
  Field generalized[N];

  COSMOS_HOST_DEVICE bool is_finite() const
  {
    bool finite {is_finite_vector(linear) && is_finite_vector(angular)};
    for (int i {0}; i < N; ++i)
    {
      finite = finite && std::isfinite(generalized[i]);
    }
    return finite;
  }
};

/// [m 1, -hat(s); hat(s), J], the rigid block A of the mass matrix.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE void rigid_block(
  const DeformedIntegrals<Field, N>& deformed,
  Field (&block)[RIGID][RIGID])
{
  const Matrix3<Field> moment {hat(deformed.first_moment)};
  for (int row {0}; row < 3; ++row)
  {
    for (int column {0}; column < 3; ++column)
    {
      block[row][column] =
        row == column ? deformed.mass : static_cast<Field>(0);
      block[row][column + 3] = -moment[row][column];
      block[row + 3][column] = moment[row][column];
      block[row + 3][column + 3] = deformed.inertia[row][column];
    }
  }
}

/// The mass matrix of (8), factored as in (27): M = L L^T, Y = L^-1 B^T with
/// B = [S; H], and the Schur complement A - Y^T Y, which is the inertia left to
/// the rigid motion when every mode is free to give way.
template <std::floating_point Field, int N>
requires (N >= 1)
struct MassMatrixFactorization
{
  template <int SIZE>
  using Cholesky = Numerical::LinearAlgebra::CholeskyFactorization<Field, SIZE>;

  /// L.
  Cholesky<N> modal;
  /// Y^T: row a belongs to rigid direction a.
  Field coupling[RIGID][N];
  /// Factor of A - Y^T Y.
  Cholesky<RIGID> reduced;
  /// Size of the terms behind the diagonal of A: m three times, kg, then
  /// J0_aa + J_aa, kg m^2.
  Field rigid_magnitude[RIGID];
  /// Diagonal of M, kg m^2/[eta_i]^2.
  Field modal_diagonal[N];

  /// False when a pivot cannot be told from zero, (29): a shape, or a
  /// combination of shapes, repeats a rigid motion; a coordinate moves no mass;
  /// or all mass lies on one line. Also false for NaN and infinity. `result`
  /// then means nothing.
  [[nodiscard]] COSMOS_HOST_DEVICE static bool factorize(
    const ShapeIntegrals<Field, N>& integrals,
    const DeformedIntegrals<Field, N>& deformed,
    MassMatrixFactorization& result)
  {
    for (int i {0}; i < N; ++i)
    {
      result.modal_diagonal[i] = integrals.modal_mass[i][i];
    }
    result.modal = Cholesky<N>::factorize(integrals.modal_mass);
    if (!result.modal.is_positive_definite() ||
      !pivots_are_resolved(result.modal, result.modal_diagonal))
    {
      return false;
    }

    for (int a {0}; a < 3; ++a)
    {
      Field translation[N];
      Field rotation[N];
      for (int i {0}; i < N; ++i)
      {
        translation[i] = integrals.translation_coupling[i][a];
        rotation[i] = deformed.rotation_coupling[i][a];
      }
      result.modal.solve_lower(translation, result.coupling[a]);
      result.modal.solve_lower(rotation, result.coupling[a + 3]);
    }

    Field block[RIGID][RIGID];
    rigid_block(deformed, block);
    // The shape can cancel an inertia that was there without it, but not the
    // rounding of its terms.
    for (int a {0}; a < 3; ++a)
    {
      result.rigid_magnitude[a] = block[a][a];
      result.rigid_magnitude[a + 3] =
        block[a + 3][a + 3] + integrals.inertia[a][a];
    }
    for (int a {0}; a < RIGID; ++a)
    {
      for (int b {0}; b < RIGID; ++b)
      {
        for (int i {0}; i < N; ++i)
        {
          block[a][b] -= result.coupling[a][i] * result.coupling[b][i];
        }
      }
    }
    result.reduced = Cholesky<RIGID>::factorize(block);
    return result.reduced.is_positive_definite() &&
      pivots_are_resolved(result.reduced, result.rigid_magnitude);
  }

  /// The solution (28) for a right side given as a load. False, and `result`
  /// left alone, when the solution is mostly a motion that moves no mass,
  /// (29a), or not finite.
  [[nodiscard]] COSMOS_HOST_DEVICE bool solve(
    const GeneralizedForce<Field, N>& right_side,
    FlexibleAcceleration<Field, N>& result) const
  {
    Field y[N];
    modal.solve_lower(right_side.generalized, y);

    Field rigid[RIGID];
    for (int a {0}; a < 3; ++a)
    {
      rigid[a] = right_side.force[a];
      rigid[a + 3] = right_side.torque[a];
    }
    for (int a {0}; a < RIGID; ++a)
    {
      for (int i {0}; i < N; ++i)
      {
        rigid[a] -= coupling[a][i] * y[i];
      }
    }
    reduced.solve(rigid, rigid);

    for (int i {0}; i < N; ++i)
    {
      for (int a {0}; a < RIGID; ++a)
      {
        y[i] -= coupling[a][i] * rigid[a];
      }
    }
    modal.solve_upper(y, y);

    FlexibleAcceleration<Field, N> solution;
    solution.linear = Vector3<Field> {{rigid[0], rigid[1], rigid[2]}};
    solution.angular = Vector3<Field> {{rigid[3], rigid[4], rigid[5]}};
    for (int i {0}; i < N; ++i)
    {
      solution.generalized[i] = y[i];
    }
    if (!solution.is_finite() || !moves_mass(solution, right_side))
    {
      return false;
    }
    result = solution;
    return true;
  }

  /// Every pivot stands clear of the rounding of its diagonal entry, whose
  /// terms have the size `magnitude`. A NaN fails the comparison.
  template <int SIZE>
  COSMOS_HOST_DEVICE static bool pivots_are_resolved(
    const Cholesky<SIZE>& factor,
    const Field (&magnitude)[SIZE])
  {
    const Field tolerance {rounding_tolerance<Field, N>()};
    for (int j {0}; j < SIZE; ++j)
    {
      const Field pivot {factor.lower[j][j] * factor.lower[j][j]};
      if (!(pivot > tolerance * magnitude[j]))
      {
        return false;
      }
    }
    return true;
  }

  /// u^T r >= 16 (N + 6) epsilon sum_a D_a u_a^2, equation (29a), with the size
  /// D of the terms on the diagonal of the mass matrix.
  COSMOS_HOST_DEVICE bool moves_mass(
    const FlexibleAcceleration<Field, N>& u,
    const GeneralizedForce<Field, N>& right_side) const
  {
    Field energy {dot(u.linear, right_side.force) +
      dot(u.angular, right_side.torque)};
    Field separate {static_cast<Field>(0)};
    for (int a {0}; a < 3; ++a)
    {
      separate += rigid_magnitude[a] * u.linear[a] * u.linear[a];
      separate += rigid_magnitude[a + 3] * u.angular[a] * u.angular[a];
    }
    for (int i {0}; i < N; ++i)
    {
      energy += u.generalized[i] * right_side.generalized[i];
      separate += modal_diagonal[i] * u.generalized[i] * u.generalized[i];
    }
    return energy >= rounding_tolerance<Field, N>() * separate;
  }
};

/// The centrifugal and Coriolis terms on the right side of (8), for the shape
/// and the rates in `state`.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE GeneralizedForce<Field, N> inertial_force(
  const ShapeIntegrals<Field, N>& integrals,
  const DeformedIntegrals<Field, N>& deformed,
  const FlexibleState<Field, N>& state)
{
  const Field two {static_cast<Field>(2)};
  const Vector3<Field>& omega {state.angular_velocity};
  const Field (&rate)[N] {state.generalized_velocity};

  // -w x (w x s) - 2 w x (S eta')
  const Vector3<Field> drift {
    combination(integrals.translation_coupling, rate)};
  GeneralizedForce<Field, N> load;
  load.force = scale(
    cross(
      omega,
      add_scaled(cross(omega, deformed.first_moment), two, drift)),
    static_cast<Field>(-1));

  // -w x (J w + H eta') - J'_eta w
  Vector3<Field> relative_momentum {add(
    matrix_vector_product(deformed.inertia, omega),
    combination(deformed.rotation_coupling, rate))};
  Vector3<Field> torque {cross(omega, relative_momentum)};
  for (int i {0}; i < N; ++i)
  {
    const Vector3<Field> change {
      matrix_vector_product(deformed.inertia_derivative[i], omega)};
    torque = add_scaled(torque, rate[i], change);

    // (1/2) w^T (dJ/d eta_i) w - 2 w . sum_j G_ji eta'_j
    Vector3<Field> gyroscopic {Algebra::FixedSize::zero_vector<Field>()};
    for (int j {0}; j < N; ++j)
    {
      gyroscopic = add_scaled(
        gyroscopic, rate[j], integrals.gyroscopic_coupling[j][i]);
    }
    load.generalized[i] =
      dot(omega, change) / two - two * dot(omega, gyroscopic);
  }
  load.torque = scale(torque, static_cast<Field>(-1));
  return load;
}

/// Solve (8) for the motion under `applied`, the sum of every load: external
/// forces, structure, slosh springs and internal flow.
///
/// False, and `result` left alone, when the mass matrix is singular (see
/// MassMatrixFactorization) or an input is not finite. The result never holds a
/// NaN.
template <std::floating_point Field, int N>
[[nodiscard]] COSMOS_HOST_DEVICE bool accelerations(
  const ShapeIntegrals<Field, N>& integrals,
  const FlexibleState<Field, N>& state,
  const GeneralizedForce<Field, N>& applied,
  FlexibleAcceleration<Field, N>& result)
{
  const DeformedIntegrals<Field, N> deformed {
    integrals.at(state.generalized_displacement)};
  MassMatrixFactorization<Field, N> factorization;
  if (!MassMatrixFactorization<Field, N>::factorize(
    integrals, deformed, factorization))
  {
    return false;
  }
  return factorization.solve(
    applied.add(inertial_force(integrals, deformed, state)), result);
}

/// The time derivative of the state, note section 9, as a state.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE FlexibleState<Field, N> state_derivative(
  const FlexibleState<Field, N>& state,
  const FlexibleAcceleration<Field, N>& acceleration)
{
  FlexibleState<Field, N> rate;
  rate.position = state.velocity;
  rate.velocity = matrix_vector_product(
    rotation_matrix(state.quaternion), acceleration.linear);
  rate.quaternion =
    quaternion_derivative(state.quaternion, state.angular_velocity);
  rate.angular_velocity = acceleration.angular;
  for (int i {0}; i < N; ++i)
  {
    rate.generalized_displacement[i] = state.generalized_velocity[i];
    rate.generalized_velocity[i] = acceleration.generalized[i];
  }
  return rate;
}

/// The right side of the first-order system for runge_kutta_4_step_state. It
/// notes a stage without an acceleration in *failed and then stops asking.
template <std::floating_point Field, int N, typename AccelerationAt>
struct FlexibleRightHandSide
{
  const AccelerationAt* acceleration_at;
  bool* failed;

  COSMOS_HOST_DEVICE FlexibleState<Field, N> operator()(
    const Field time,
    const FlexibleState<Field, N>& state) const
  {
    FlexibleAcceleration<Field, N> acceleration;
    if (*failed || !(*acceleration_at)(time, state, acceleration))
    {
      *failed = true;
      return state;
    }
    return state_derivative(state, acceleration);
  }
};

/// One step of classical RK4 from `time` to `time + step`, then the projection
/// of the quaternion on the unit sphere.
///
/// acceleration_at(t, state, acceleration) forms the loads, calls
/// accelerations() and returns what it returned. False, and `result` left
/// alone, if any of the four stages has no acceleration or the new state is not
/// finite. `result` may be `state`.
///
/// Stable while `step` times the highest free frequency stays below 2 sqrt 2.
template <std::floating_point Field, int N, typename AccelerationAt>
[[nodiscard]] COSMOS_HOST_DEVICE bool runge_kutta_4_step(
  const AccelerationAt& acceleration_at,
  const Field time,
  const FlexibleState<Field, N>& state,
  const Field step,
  FlexibleState<Field, N>& result)
{
  bool failed {false};
  const FlexibleRightHandSide<Field, N, AccelerationAt> right_hand_side {
    &acceleration_at, &failed};
  const FlexibleState<Field, N> next {
    Numerical::ODE::runge_kutta_4_step_state(
      right_hand_side, time, state, step)};
  // A NaN quaternion has no direction to keep, so look before the projection.
  if (failed || !next.is_finite())
  {
    return false;
  }
  result = next.with_unit_quaternion();
  return true;
}

static_assert(std::is_trivially_copyable_v<FlexibleAcceleration<double, 3>>);
static_assert(std::is_aggregate_v<FlexibleAcceleration<double, 3>>);
static_assert(std::is_trivially_copyable_v<MassMatrixFactorization<double, 3>>);
static_assert(std::is_aggregate_v<MassMatrixFactorization<double, 3>>);

} // namespace FlexibleBody
} // namespace Dynamics

#endif // DYNAMICS_FLEXIBLE_BODY_EQUATIONS_OF_MOTION_H
