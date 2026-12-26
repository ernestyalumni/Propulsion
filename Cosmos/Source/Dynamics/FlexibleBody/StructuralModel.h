//------------------------------------------------------------------------------
/// \file StructuralModel.h
/// \brief Linear stiffness and damping of the assumed shapes.
///
/// Derivation: documents/derivations/FlexibleBodySixDegreesOfFreedom.md,
/// section 6.3. The shapes are a fixed basis, so K stays when propellant
/// drains. It is an ordinary field: a caller who wants the softening of the
/// vehicle under axial load adds the geometric stiffness (34) to it.
///
/// Rust twin: cosmos_dynamics::flexible_body::structural_model.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_FLEXIBLE_BODY_STRUCTURAL_MODEL_H
#define DYNAMICS_FLEXIBLE_BODY_STRUCTURAL_MODEL_H

#include "Dynamics/FlexibleBody/FlexibleBodyError.h"
#include "Dynamics/FlexibleBody/GeneralizedForce.h"
#include "Dynamics/FlexibleBody/State.h"
#include "Utilities/MachineEpsilon.h"

#include <cmath>
#include <concepts>
#include <type_traits>

namespace Dynamics
{
namespace FlexibleBody
{

/// How far matrix[i][j] and matrix[j][i] may differ, in machine epsilons of
/// sqrt(|matrix[i][i] matrix[j][j]|). Room for the rounding of a stiffness
/// formed by quadrature, not a physical tolerance.
inline constexpr double SYMMETRY_TOLERANCE_IN_EPSILONS {64.0};

/// x^T matrix x.
template <std::floating_point Field, int N>
COSMOS_HOST_DEVICE Field quadratic_form(
  const Field (&matrix)[N][N],
  const Field (&x)[N])
{
  Field sum {static_cast<Field>(0)};
  for (int i {0}; i < N; ++i)
  {
    for (int j {0}; j < N; ++j)
    {
      sum += x[i] * matrix[i][j] * x[j];
    }
  }
  return sum;
}

/// Strain energy = eta^T K eta / 2 and damping force = -C eta'.
template <std::floating_point Field, int N>
requires (N >= 1)
struct StructuralModel
{
  /// K_ij, J/([eta_i][eta_j]). Zero for a slosh coordinate, whose spring is
  /// SloshSpring.
  Field stiffness[N][N];
  /// C_ij, J s/([eta_i][eta_j]).
  Field damping[N][N];

  /// Host only. Throws std::invalid_argument for NaN and infinity, for a matrix
  /// that is not symmetric and for a negative diagonal entry of the damping. A
  /// negative stiffness is allowed: a structure under axial load can have one.
  static StructuralModel make(
    const Field (&stiffness)[N][N],
    const Field (&damping)[N][N])
  {
    StructuralModel model;
    for (int i {0}; i < N; ++i)
    {
      for (int j {0}; j < N; ++j)
      {
        if (!std::isfinite(stiffness[i][j]) || !std::isfinite(damping[i][j]))
        {
          throw_unless_none(FlexibleBodyError::NonFiniteInput);
        }
        model.stiffness[i][j] = stiffness[i][j];
        model.damping[i][j] = damping[i][j];
      }
    }
    if (!is_symmetric(stiffness) || !is_symmetric(damping))
    {
      throw_unless_none(FlexibleBodyError::AsymmetricMatrix);
    }
    for (int i {0}; i < N; ++i)
    {
      if (damping[i][i] < static_cast<Field>(0))
      {
        throw_unless_none(FlexibleBodyError::NegativeDamping);
      }
    }
    return model;
  }

  /// K_ii = M_ii Omega_i^2 and C_ii = 2 zeta_i M_ii Omega_i, for modes with the
  /// frequency Omega_i, rad/s, and the damping ratio zeta_i about a frame that
  /// is held. Host only. Throws std::invalid_argument for a negative or
  /// non-finite number.
  static StructuralModel from_modes(
    const Field (&modal_mass)[N],
    const Field (&frequency)[N],
    const Field (&damping_ratio)[N])
  {
    const Field zero {static_cast<Field>(0)};
    const Field two {static_cast<Field>(2)};
    StructuralModel model;
    for (int i {0}; i < N; ++i)
    {
      if (!std::isfinite(modal_mass[i]) || !std::isfinite(frequency[i]) ||
        !std::isfinite(damping_ratio[i]))
      {
        throw_unless_none(FlexibleBodyError::NonFiniteInput);
      }
      if (modal_mass[i] < zero)
      {
        throw_unless_none(FlexibleBodyError::NegativeMass);
      }
      if (frequency[i] < zero)
      {
        throw_unless_none(FlexibleBodyError::NegativeFrequency);
      }
      if (damping_ratio[i] < zero)
      {
        throw_unless_none(FlexibleBodyError::NegativeDamping);
      }
      for (int j {0}; j < N; ++j)
      {
        model.stiffness[i][j] = zero;
        model.damping[i][j] = zero;
      }
      model.stiffness[i][i] = modal_mass[i] * frequency[i] * frequency[i];
      model.damping[i][i] =
        two * damping_ratio[i] * modal_mass[i] * frequency[i];
    }
    return model;
  }

  /// -K eta - C eta', with no force and no torque: the structure pushes on
  /// itself.
  COSMOS_HOST_DEVICE GeneralizedForce<Field, N> generalized_force(
    const FlexibleState<Field, N>& state) const
  {
    GeneralizedForce<Field, N> load {GeneralizedForce<Field, N>::zero()};
    for (int i {0}; i < N; ++i)
    {
      Field sum {static_cast<Field>(0)};
      for (int j {0}; j < N; ++j)
      {
        sum += stiffness[i][j] * state.generalized_displacement[j] +
          damping[i][j] * state.generalized_velocity[j];
      }
      load.generalized[i] = -sum;
    }
    return load;
  }

  /// eta^T K eta / 2, J.
  COSMOS_HOST_DEVICE Field strain_energy(
    const FlexibleState<Field, N>& state) const
  {
    return quadratic_form(stiffness, state.generalized_displacement) /
      static_cast<Field>(2);
  }

  /// eta'^T C eta', W.
  COSMOS_HOST_DEVICE Field dissipated_power(
    const FlexibleState<Field, N>& state) const
  {
    return quadratic_form(damping, state.generalized_velocity);
  }

  /// |a_ij - a_ji| <= 64 epsilon sqrt|a_ii a_jj| for every pair.
  COSMOS_HOST_DEVICE static bool is_symmetric(const Field (&matrix)[N][N])
  {
    const Field tolerance {
      static_cast<Field>(SYMMETRY_TOLERANCE_IN_EPSILONS) *
        Utilities::MACHINE_EPSILON<Field>};
    for (int i {0}; i < N; ++i)
    {
      for (int j {0}; j < i; ++j)
      {
        const Field scale {
          std::sqrt(std::abs(matrix[i][i])) *
            std::sqrt(std::abs(matrix[j][j]))};
        if (!(std::abs(matrix[i][j] - matrix[j][i]) <= tolerance * scale))
        {
          return false;
        }
      }
    }
    return true;
  }
};

static_assert(std::is_trivially_copyable_v<StructuralModel<double, 3>>);
static_assert(std::is_aggregate_v<StructuralModel<double, 3>>);

} // namespace FlexibleBody
} // namespace Dynamics

#endif // DYNAMICS_FLEXIBLE_BODY_STRUCTURAL_MODEL_H
