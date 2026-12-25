//------------------------------------------------------------------------------
/// \file InternalFlow.h
/// \brief What propellant does to the motion while it flows from the tanks to
///   the engines.
///
/// Derivation: documents/derivations/FlexibleBodySixDegreesOfFreedom.md,
/// section 7. The matter inside the vehicle moves with the velocity w relative
/// to it, so it pushes back with -2 omega x w per unit mass. For steady flow,
/// continuity turns the sum of that over the vehicle into rates of the mass
/// integrals and flows through the exits, without the path of the stream:
/// InternalFlow, (22). FeedLineSegment keeps the path and, with it, the terms
/// that involve the modes, (25). Use one or the other.
///
/// The thrust is not here. It is an external force at the exit.
///
/// Rust twin: cosmos_dynamics::flexible_body::internal_flow.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_FLEXIBLE_BODY_INTERNAL_FLOW_H
#define DYNAMICS_FLEXIBLE_BODY_INTERNAL_FLOW_H

#include "Dynamics/FlexibleBody/FlexibleBodyError.h"
#include "Dynamics/FlexibleBody/GeneralizedForce.h"
#include "Dynamics/FlexibleBody/Particle.h"
#include "Dynamics/FlexibleBody/ShapeIntegrals.h"
#include "Dynamics/FlexibleBody/State.h"

#include <cmath>
#include <concepts>
#include <type_traits>

namespace Dynamics
{
namespace FlexibleBody
{

/// Drain and exhaust, summed over tanks and engines.
template <std::floating_point Field>
struct InternalFlow
{
  /// Drain (negative) plus exhaust (positive), kg/s. Zero when every kilogram
  /// that leaves a tank leaves the vehicle; the terms mean nothing otherwise.
  Field net_mass_rate;
  /// q = s'_m + sum mdot p_e, kg m/s: momentum of the internal flow relative to
  /// the body axes.
  Vector3<Field> relative_momentum;
  /// J'_m + sum mdot (|p_e|^2 1 - p_e p_e^T), kg m^2/s.
  Matrix3<Field> inertia_rate;

  COSMOS_HOST_DEVICE static InternalFlow zero()
  {
    return InternalFlow {
      static_cast<Field>(0),
      Algebra::FixedSize::zero_vector<Field>(),
      Algebra::FixedSize::zero_matrix<Field>()};
  }

  /// Adds the change of the mass integrals by drain alone: `rate` is a set of
  /// integrals with mass rates, negative for a drain, in place of masses.
  template <int N>
  COSMOS_HOST_DEVICE InternalFlow add_drain(
    const ShapeIntegrals<Field, N>& rate,
    const Field (&generalized_displacement)[N]) const
  {
    const DeformedIntegrals<Field, N> present {
      rate.at(generalized_displacement)};
    return InternalFlow {
      net_mass_rate + present.mass,
      add(relative_momentum, present.first_moment),
      matrix_add_scaled(
        inertia_rate, static_cast<Field>(1), present.inertia)};
  }

  /// Adds the stream mass_flow, kg/s, that leaves at exit_position, the present
  /// place of the exit in body components from O, m. Returns false, and leaves
  /// `result` alone, for a flow that is negative or not finite and for a
  /// position that is not finite. `result` may be this object.
  [[nodiscard]] COSMOS_HOST_DEVICE bool add_exhaust(
    const Field mass_flow,
    const Vector3<Field>& exit_position,
    InternalFlow& result) const
  {
    if (!std::isfinite(mass_flow) || !is_finite_vector(exit_position) ||
      mass_flow < static_cast<Field>(0))
    {
      return false;
    }
    result = InternalFlow {
      net_mass_rate + mass_flow,
      add_scaled(relative_momentum, mass_flow, exit_position),
      matrix_add_scaled(
        inertia_rate, mass_flow, inertia_form(exit_position, exit_position))};
    return true;
  }

  /// F = -2 omega x q and T = -(inertia_rate) omega, equation (22).
  template <int N>
  COSMOS_HOST_DEVICE GeneralizedForce<Field, N> generalized_force(
    const FlexibleState<Field, N>& state) const
  {
    const Vector3<Field>& omega {state.angular_velocity};
    GeneralizedForce<Field, N> load {GeneralizedForce<Field, N>::zero()};
    load.force =
      scale(cross(omega, relative_momentum), static_cast<Field>(-2));
    load.torque = scale(
      matrix_vector_product(inertia_rate, omega), static_cast<Field>(-1));
    return load;
  }
};

/// A straight run of feed line that carries mass_flow from start to end.
///
/// Whatever the vehicle does, the stream pushes back with the force -mdot dv at
/// the start and the same force at the end, where dv is the difference of the
/// velocities of the structure at the two ends, equation (25). A line with
/// bends is a chain of runs. The chain starts where the mass leaves the
/// inventory, at the free surface of the liquid, and ends at the engine exit.
template <std::floating_point Field, int N>
requires (N >= 1)
struct FeedLineSegment
{
  /// kg/s, from start to end.
  Field mass_flow;
  BodyPoint<Field, N> start;
  BodyPoint<Field, N> end;

  /// Host only. Throws std::invalid_argument for a flow that is negative or not
  /// finite and for a point that is not finite.
  static FeedLineSegment make(
    const Field mass_flow,
    const BodyPoint<Field, N>& start,
    const BodyPoint<Field, N>& end)
  {
    if (!std::isfinite(mass_flow) || !start.is_finite() || !end.is_finite())
    {
      throw_unless_none(FlexibleBodyError::NonFiniteInput);
    }
    if (mass_flow < static_cast<Field>(0))
    {
      throw_unless_none(FlexibleBodyError::NegativeMassFlow);
    }
    return FeedLineSegment {mass_flow, start, end};
  }

  COSMOS_HOST_DEVICE GeneralizedForce<Field, N> generalized_force(
    const FlexibleState<Field, N>& state) const
  {
    const Vector3<Field> velocity_difference {subtract(
      end.relative_velocity(state), start.relative_velocity(state))};
    const Vector3<Field> force {scale(velocity_difference, -mass_flow)};
    return GeneralizedForce<Field, N>::point_force(force, start, state)
      .add(GeneralizedForce<Field, N>::point_force(force, end, state));
  }
};

static_assert(std::is_trivially_copyable_v<InternalFlow<double>>);
static_assert(std::is_aggregate_v<InternalFlow<double>>);
static_assert(std::is_trivially_copyable_v<FeedLineSegment<double, 3>>);
static_assert(std::is_aggregate_v<FeedLineSegment<double, 3>>);

} // namespace FlexibleBody
} // namespace Dynamics

#endif // DYNAMICS_FLEXIBLE_BODY_INTERNAL_FLOW_H
