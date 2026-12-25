//------------------------------------------------------------------------------
/// \file GimbalActuator.h
/// \brief A two-axis gimbal actuator: a second-order response with an angle and
///   a rate limit on each axis (Zipfel, section 10.2.3.1, p. 425).
///
/// The limits are kept by evaluating the right-hand side on the projection of
/// the state into the admissible set, and by projecting once more after the
/// step. Every value that is read is an output of the projection, so the limits
/// hold exactly, for any step size and any command.
///
/// Derivation: documents/derivations/ThrustVectorControl.md, section 3.
///
/// Rust twin: cosmos_dynamics::gimbal, actuator.rs.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_GIMBAL_GIMBAL_ACTUATOR_H
#define DYNAMICS_GIMBAL_GIMBAL_ACTUATOR_H

#include "Dynamics/Gimbal/ClampSymmetric.h"
#include "Dynamics/Gimbal/ThrustWrench.h"
#include "Numerical/ODE/StateVector.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <numbers>
#include <stdexcept>
#include <type_traits>

namespace Dynamics
{
namespace Gimbal
{

/// The deflections of one engine, rad, and their rates, rad/s. As a derivative
/// it holds rates in the angle fields and angular accelerations in the rate
/// fields.
///
/// Inside a Runge-Kutta stage the numbers may lie outside the limits. Read the
/// deflections through GimbalActuator::angles, never directly.
template <std::floating_point Field = double>
struct GimbalState
{
  Field pitch;
  Field yaw;
  Field pitch_rate;
  Field yaw_rate;

  /// Centred and at rest.
  COSMOS_HOST_DEVICE static GimbalState zero()
  {
    return GimbalState {
      static_cast<Field>(0),
      static_cast<Field>(0),
      static_cast<Field>(0),
      static_cast<Field>(0)};
  }

  COSMOS_HOST_DEVICE GimbalState add_scaled(
    const Field factor,
    const GimbalState& direction) const
  {
    return GimbalState {
      pitch + factor * direction.pitch,
      yaw + factor * direction.yaw,
      pitch_rate + factor * direction.pitch_rate,
      yaw_rate + factor * direction.yaw_rate};
  }
};

/// The parameters of an actuator, the same for both axes. The members are
/// public only so that the type is an aggregate, which a kernel can take by
/// value: build one with make(), which checks them.
template <std::floating_point Field = double>
struct GimbalActuator
{
  Field natural_frequency_; // rad/s
  Field damping_ratio_;
  Field angle_limit_; // rad
  Field rate_limit_;  // rad/s

  /// Host only. Throws std::invalid_argument unless the four numbers are
  /// positive and finite and the angle limit is below pi/2.
  static GimbalActuator make(
    const Field natural_frequency,
    const Field damping_ratio,
    const Field angle_limit,
    const Field rate_limit)
  {
    const auto is_positive = [](const Field value)
    {
      return value > static_cast<Field>(0) && std::isfinite(value);
    };
    if (!is_positive(natural_frequency))
    {
      throw std::invalid_argument(
        "The natural frequency of an actuator must be positive and finite");
    }
    if (!is_positive(damping_ratio))
    {
      throw std::invalid_argument(
        "The damping ratio of an actuator must be positive and finite");
    }
    const Field right_angle {
      std::numbers::pi_v<Field> / static_cast<Field>(2)};
    if (!(angle_limit > static_cast<Field>(0)) || !(angle_limit < right_angle))
    {
      throw std::invalid_argument(
        "The angle limit of an actuator must be inside (0, pi/2)");
    }
    if (!is_positive(rate_limit))
    {
      throw std::invalid_argument(
        "The rate limit of an actuator must be positive and finite");
    }
    return GimbalActuator {
      natural_frequency, damping_ratio, angle_limit, rate_limit};
  }

  /// rad/s.
  COSMOS_HOST_DEVICE Field natural_frequency() const
  {
    return natural_frequency_;
  }

  COSMOS_HOST_DEVICE Field damping_ratio() const
  {
    return damping_ratio_;
  }

  /// rad.
  COSMOS_HOST_DEVICE Field angle_limit() const
  {
    return angle_limit_;
  }

  /// rad/s.
  COSMOS_HOST_DEVICE Field rate_limit() const
  {
    return rate_limit_;
  }

  /// The admissible state that `state` stands for: inside both limits, and not
  /// moving outward at a stop. Idempotent. Apply it after every step of an
  /// integrator that carries a GimbalState.
  COSMOS_HOST_DEVICE GimbalState<Field> project(
    const GimbalState<Field>& state) const
  {
    const AxisState pitch {project_axis(state.pitch, state.pitch_rate)};
    const AxisState yaw {project_axis(state.yaw, state.yaw_rate)};
    return GimbalState<Field> {
      pitch.deflection, yaw.deflection, pitch.rate, yaw.rate};
  }

  /// The deflections the engine has when an integrator holds `state`: those of
  /// project(), so within the angle limit exactly.
  COSMOS_HOST_DEVICE GimbalAngles<Field> angles(
    const GimbalState<Field>& state) const
  {
    return GimbalAngles<Field> {
      clamp_symmetric(state.pitch, angle_limit_),
      clamp_symmetric(state.yaw, angle_limit_)};
  }

  /// The time derivative of `state` under the commanded deflections, (3.2).
  COSMOS_HOST_DEVICE GimbalState<Field> derivative(
    const GimbalState<Field>& state,
    const GimbalAngles<Field>& command) const
  {
    const GimbalState<Field> admissible {project(state)};
    return GimbalState<Field> {
      admissible.pitch_rate,
      admissible.yaw_rate,
      acceleration(admissible.pitch, admissible.pitch_rate, command.pitch),
      acceleration(admissible.yaw, admissible.yaw_rate, command.yaw)};
  }

  /// One RK4 step of `time_step` seconds with the command held, projected.
  COSMOS_HOST_DEVICE GimbalState<Field> step(
    const GimbalState<Field>& state,
    const GimbalAngles<Field>& command,
    const Field time_step) const
  {
    const auto right_hand_side = [this, &command](
      const Field,
      const GimbalState<Field>& y)
    {
      return derivative(y, command);
    };
    return project(Numerical::ODE::runge_kutta_4_step_state(
      right_hand_side, static_cast<Field>(0), state, time_step));
  }

  struct AxisState
  {
    Field deflection;
    Field rate;
  };

  /// (3.1) for one axis: both limits, and an inelastic stop that removes a rate
  /// pointing out of the angle limit.
  COSMOS_HOST_DEVICE AxisState project_axis(
    const Field deflection,
    const Field rate) const
  {
    const Field zero {static_cast<Field>(0)};
    AxisState axis {
      clamp_symmetric(deflection, angle_limit_),
      clamp_symmetric(rate, rate_limit_)};
    if ((axis.deflection >= angle_limit_ && axis.rate > zero) ||
      (axis.deflection <= -angle_limit_ && axis.rate < zero))
    {
      axis.rate = zero;
    }
    return axis;
  }

  /// The angular acceleration of one axis from an admissible state, rad/s^2. It
  /// is dropped where it would push the rate past its limit.
  COSMOS_HOST_DEVICE Field acceleration(
    const Field deflection,
    const Field rate,
    const Field command) const
  {
    const Field zero {static_cast<Field>(0)};
    const Field two {static_cast<Field>(2)};
    const Field target {clamp_symmetric(command, angle_limit_)};
    const Field value {
      natural_frequency_ * natural_frequency_ * (target - deflection) -
        two * damping_ratio_ * natural_frequency_ * rate};
    if ((rate >= rate_limit_ && value > zero) ||
      (rate <= -rate_limit_ && value < zero))
    {
      return zero;
    }
    return value;
  }
};

static_assert(std::is_trivially_copyable_v<GimbalState<double>>);
static_assert(std::is_aggregate_v<GimbalState<double>>);
static_assert(std::is_trivially_copyable_v<GimbalActuator<double>>);
static_assert(std::is_aggregate_v<GimbalActuator<double>>);

} // namespace Gimbal
} // namespace Dynamics

#endif // DYNAMICS_GIMBAL_GIMBAL_ACTUATOR_H
