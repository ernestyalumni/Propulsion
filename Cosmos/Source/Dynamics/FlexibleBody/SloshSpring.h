//------------------------------------------------------------------------------
/// \file SloshSpring.h
/// \brief The lateral spring of a slosh mass, as stiff as the vehicle
///   accelerates.
///
/// Derivation: documents/derivations/FlexibleBodySixDegreesOfFreedom.md,
/// section 6.4, equation (16). With this spring the slosh mass loads the
/// vehicle like the pendulum of Wie (9.1a)-(9.1d), p. 536, to first order in
/// the displacement: the moment of the axial force on the displaced mass is
/// already in the equations of motion.
///
/// Rust twin: cosmos_dynamics::flexible_body::slosh_spring.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_FLEXIBLE_BODY_SLOSH_SPRING_H
#define DYNAMICS_FLEXIBLE_BODY_SLOSH_SPRING_H

#include "Dynamics/FlexibleBody/FlexibleBodyError.h"
#include "Dynamics/FlexibleBody/GeneralizedForce.h"
#include "Dynamics/FlexibleBody/State.h"

#include <cmath>
#include <concepts>
#include <type_traits>

namespace Dynamics
{
namespace FlexibleBody
{

/// One lateral coordinate of one slosh mass, held by
/// Q = -m Lambda a eta - 2 zeta m sqrt(Lambda a) eta'. A slosh mass that moves
/// in both lateral directions has two of these.
///
/// The axial acceleration a, m/s^2, is what an accelerometer reads: without
/// gravity, positive toward the nose. For a <= 0 nothing presses the liquid on
/// the tank bottom, and the spring and its damping are zero.
template <std::floating_point Field, int N>
requires (N >= 1)
struct SloshSpring
{
  /// Index of the generalized coordinate, 0 ... N - 1.
  int coordinate;
  /// The slosh mass, kg: the mass of its particle at the present fill level.
  Field mass;
  /// Lambda = omega_s^2 / a, 1/m: one over the length of the pendulum with the
  /// same frequency. It depends on the tank and on the fill level only.
  Field reciprocal_pendulum_length;
  /// zeta, relative to critical.
  Field damping_ratio;

  /// Host only. Throws std::invalid_argument for a coordinate outside
  /// 0 ... N - 1 and for a negative or non-finite number.
  static SloshSpring make(
    const int coordinate,
    const Field mass,
    const Field reciprocal_pendulum_length,
    const Field damping_ratio)
  {
    const Field zero {static_cast<Field>(0)};
    if (coordinate < 0 || coordinate >= N)
    {
      throw_unless_none(FlexibleBodyError::CoordinateOutOfRange);
    }
    if (!std::isfinite(mass) || !std::isfinite(reciprocal_pendulum_length) ||
      !std::isfinite(damping_ratio))
    {
      throw_unless_none(FlexibleBodyError::NonFiniteInput);
    }
    if (mass < zero)
    {
      throw_unless_none(FlexibleBodyError::NegativeMass);
    }
    if (reciprocal_pendulum_length < zero)
    {
      throw_unless_none(FlexibleBodyError::NegativeReciprocalPendulumLength);
    }
    if (damping_ratio < zero)
    {
      throw_unless_none(FlexibleBodyError::NegativeDamping);
    }
    return SloshSpring {
      coordinate, mass, reciprocal_pendulum_length, damping_ratio};
  }

  /// sqrt(Lambda max(a, 0)), rad/s, with the vehicle held. A NaN acceleration
  /// gives NaN.
  COSMOS_HOST_DEVICE Field frequency(const Field axial_acceleration) const
  {
    return std::sqrt(
      reciprocal_pendulum_length * pressing_acceleration(axial_acceleration));
  }

  COSMOS_HOST_DEVICE GeneralizedForce<Field, N> generalized_force(
    const FlexibleState<Field, N>& state,
    const Field axial_acceleration) const
  {
    const Field two {static_cast<Field>(2)};
    const Field spring {mass * reciprocal_pendulum_length *
      pressing_acceleration(axial_acceleration)};
    const Field damper {
      two * damping_ratio * mass * frequency(axial_acceleration)};
    GeneralizedForce<Field, N> load {GeneralizedForce<Field, N>::zero()};
    load.generalized[coordinate] =
      -spring * state.generalized_displacement[coordinate] -
        damper * state.generalized_velocity[coordinate];
    return load;
  }

  /// m Lambda max(a, 0) eta^2 / 2, J.
  COSMOS_HOST_DEVICE Field potential_energy(
    const FlexibleState<Field, N>& state,
    const Field axial_acceleration) const
  {
    const Field eta {state.generalized_displacement[coordinate]};
    return mass * reciprocal_pendulum_length *
      pressing_acceleration(axial_acceleration) * eta * eta /
        static_cast<Field>(2);
  }

  /// max(a, 0), and NaN for NaN.
  COSMOS_HOST_DEVICE static Field pressing_acceleration(
    const Field axial_acceleration)
  {
    return axial_acceleration <= static_cast<Field>(0) ?
      static_cast<Field>(0) : axial_acceleration;
  }
};

static_assert(std::is_trivially_copyable_v<SloshSpring<double, 3>>);
static_assert(std::is_aggregate_v<SloshSpring<double, 3>>);

} // namespace FlexibleBody
} // namespace Dynamics

#endif // DYNAMICS_FLEXIBLE_BODY_SLOSH_SPRING_H
