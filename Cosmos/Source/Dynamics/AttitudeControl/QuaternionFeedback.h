//------------------------------------------------------------------------------
/// \file QuaternionFeedback.h
/// \brief Quaternion feedback with rate damping and gyroscopic decoupling,
///   inside limits on angular velocity and angular acceleration.
///
/// Derivation: documents/derivations/ThrustVectorControl.md, section 5. Law:
/// Wie (7.74), p. 431, with a gain for each axis. Gains: Wie, below (7.100).
/// Error energy: Wie (7.98) and (7.99), p. 438, extended to the limits.
///
///   torque = J alpha + omega x J omega,
///   alpha_i = clamp(-k_i kappa e_i - c_i omega_e,i + feed-forward, +-A_i),
///   k_i = 2 omega_n,i^2,  c_i = 2 zeta_i omega_n,i,  kappa = min(1, q_s/|e|).
///
/// Rust twin: cosmos_dynamics::attitude_control, quaternion_feedback.rs.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_ATTITUDE_CONTROL_QUATERNION_FEEDBACK_H
#define DYNAMICS_ATTITUDE_CONTROL_QUATERNION_FEEDBACK_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Dynamics/AttitudeControl/AttitudeError.h"
#include "Dynamics/Gimbal/ClampSymmetric.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <stdexcept>
#include <type_traits>

namespace Dynamics
{
namespace AttitudeControl
{

/// `value` with each component moved into [-limit, limit] of that component.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> clamp_components(
  const Algebra::FixedSize::Vector3<Field>& value,
  const Algebra::FixedSize::Vector3<Field>& limit)
{
  return Algebra::FixedSize::Vector3<Field> {{
    Gimbal::clamp_symmetric(value[0], limit[0]),
    Gimbal::clamp_symmetric(value[1], limit[1]),
    Gimbal::clamp_symmetric(value[2], limit[2])}};
}

/// J alpha + omega x J omega, N m: the torque that gives a rigid body with
/// inertia J, kg m^2 about its centre of mass, the angular acceleration alpha,
/// rad/s^2, at the angular velocity omega, rad/s. Euler's equation, Wie (7.65).
/// All in body components.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field>
torque_from_angular_acceleration(
  const Algebra::FixedSize::Matrix3<Field>& inertia,
  const Algebra::FixedSize::Vector3<Field>& angular_velocity,
  const Algebra::FixedSize::Vector3<Field>& angular_acceleration)
{
  using namespace Algebra::FixedSize;
  return add(
    matrix_vector_product(inertia, angular_acceleration),
    cross(
      angular_velocity,
      matrix_vector_product(inertia, angular_velocity)));
}

/// The gains and limits of the attitude feedback, per body axis (roll, pitch,
/// yaw). The members are public only so that the type is an aggregate, which a
/// kernel can take by value: build one with make(), which checks them.
template <std::floating_point Field = double>
struct QuaternionFeedback
{
  Algebra::FixedSize::Vector3<Field> proportional_gain_;            // 1/s^2
  Algebra::FixedSize::Vector3<Field> rate_gain_;                    // 1/s
  Algebra::FixedSize::Vector3<Field> maximum_angular_acceleration_; // rad/s^2
  Field error_saturation_; // q_s

  /// Host only. A small error on axis i decays like a second-order system with
  /// natural_frequency[i], rad/s, and damping_ratio[i].
  /// maximum_angular_velocity, rad/s, bounds the angular velocity relative to
  /// the commanded frame, maximum_angular_acceleration, rad/s^2, the commanded
  /// angular acceleration; choose the second from the torque that is available
  /// on the axis over the inertia. Throws std::invalid_argument unless every
  /// number is positive and finite.
  static QuaternionFeedback make(
    const Algebra::FixedSize::Vector3<Field>& natural_frequency,
    const Algebra::FixedSize::Vector3<Field>& damping_ratio,
    const Algebra::FixedSize::Vector3<Field>& maximum_angular_velocity,
    const Algebra::FixedSize::Vector3<Field>& maximum_angular_acceleration)
  {
    require_positive(
      natural_frequency,
      "Each natural frequency of the feedback must be positive and finite");
    require_positive(
      damping_ratio,
      "Each damping ratio of the feedback must be positive and finite");
    require_positive(
      maximum_angular_velocity,
      "Each largest angular velocity must be positive and finite");
    require_positive(
      maximum_angular_acceleration,
      "Each largest angular acceleration must be positive and finite");

    const Field two {static_cast<Field>(2)};
    QuaternionFeedback feedback {};
    feedback.maximum_angular_acceleration_ = maximum_angular_acceleration;
    feedback.error_saturation_ = static_cast<Field>(1);
    for (int i {0}; i < 3; ++i)
    {
      // (5.3)
      const Field k {two * natural_frequency[i] * natural_frequency[i]};
      const Field c {two * damping_ratio[i] * natural_frequency[i]};
      feedback.proportional_gain_[i] = k;
      feedback.rate_gain_[i] = c;
      // (5.4): neither the slew rate nor the acceleration limit can be exceeded
      // by the error term alone.
      const Field largest_error_term {std::fmin(
        c * maximum_angular_velocity[i], maximum_angular_acceleration[i])};
      feedback.error_saturation_ =
        std::fmin(feedback.error_saturation_, largest_error_term / k);
    }
    return feedback;
  }

  /// 2 omega_n^2 per axis, 1/s^2.
  COSMOS_HOST_DEVICE const Algebra::FixedSize::Vector3<Field>&
  proportional_gain() const
  {
    return proportional_gain_;
  }

  /// 2 zeta omega_n per axis, 1/s.
  COSMOS_HOST_DEVICE const Algebra::FixedSize::Vector3<Field>& rate_gain() const
  {
    return rate_gain_;
  }

  /// rad/s^2 per axis.
  COSMOS_HOST_DEVICE const Algebra::FixedSize::Vector3<Field>&
  maximum_angular_acceleration() const
  {
    return maximum_angular_acceleration_;
  }

  /// The length to which the vector part of the error quaternion is limited, in
  /// (0, 1]. Beyond it a turn runs at constant rate.
  COSMOS_HOST_DEVICE Field error_saturation() const
  {
    return error_saturation_;
  }

  /// -k kappa e - c omega_e, (5.2), rad/s^2, before the acceleration limit.
  /// This is the signal the bending filters act on.
  COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field>
  feedback_angular_acceleration(const AttitudeError<Field>& error) const
  {
    using namespace Algebra::FixedSize;
    const Vector3<Field> vector_part {{
      error.quaternion[1], error.quaternion[2], error.quaternion[3]}};
    const Field length {norm(vector_part)};
    const Field shortening {length > error_saturation_ ?
      error_saturation_ / length : static_cast<Field>(1)};
    Vector3<Field> result {zero_vector<Field>()};
    for (int i {0}; i < 3; ++i)
    {
      result[i] = -proportional_gain_[i] * shortening * vector_part[i] -
        rate_gain_[i] * error.angular_velocity[i];
    }
    return result;
  }

  /// `angular_acceleration` inside the limit of each axis, (5.5), rad/s^2.
  COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field>
  limited_angular_acceleration(
    const Algebra::FixedSize::Vector3<Field>& angular_acceleration) const
  {
    return clamp_components(
      angular_acceleration, maximum_angular_acceleration_);
  }

  /// The error energy (5.6), without unit: zero only at the commanded state,
  /// and never increasing under commanded_torque() with a fixed command.
  COSMOS_HOST_DEVICE Field lyapunov_function(const AttitudeError<Field>& error)
    const
  {
    using namespace Algebra::FixedSize;
    const Field one {static_cast<Field>(1)};
    const Field two {static_cast<Field>(2)};
    const Vector3<Field> vector_part {{
      error.quaternion[1], error.quaternion[2], error.quaternion[3]}};
    const Field sine {norm(vector_part)};
    // 2 (1 - cos(theta/2)) without the cancellation at small angles.
    Field potential {two * sine * sine / (one + error.quaternion[0])};
    if (!(sine <= error_saturation_))
    {
      const Field saturation {error_saturation_};
      const Field cosine {std::sqrt(one - saturation * saturation)};
      const Field angle {two * std::atan2(sine, error.quaternion[0])};
      potential = two * saturation * saturation / (one + cosine) +
        saturation * (angle - two * std::asin(saturation));
    }
    Field kinetic {static_cast<Field>(0)};
    for (int i {0}; i < 3; ++i)
    {
      kinetic += error.angular_velocity[i] * error.angular_velocity[i] /
        (two * proportional_gain_[i]);
    }
    return kinetic + potential;
  }

  /// The torque, N m, body components, about the centre of mass, that drives a
  /// rigid body with `inertia`, kg m^2, to `command`: feedback, feed-forward,
  /// acceleration limit and gyroscopic decoupling, without filters.
  /// `quaternion` is the attitude (unit, body to inertial), `angular_velocity`
  /// is in rad/s in body components.
  COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> commanded_torque(
    const Algebra::FixedSize::Matrix3<Field>& inertia,
    const AttitudeCommand<Field>& command,
    const Algebra::FixedSize::Quaternion<Field>& quaternion,
    const Algebra::FixedSize::Vector3<Field>& angular_velocity) const
  {
    const AttitudeError<Field> error {
      attitude_error(command, quaternion, angular_velocity)};
    return torque_from_angular_acceleration(
      inertia,
      angular_velocity,
      limited_angular_acceleration(Algebra::FixedSize::add(
        feedback_angular_acceleration(error),
        feed_forward_angular_acceleration(command, error))));
  }

  static void require_positive(
    const Algebra::FixedSize::Vector3<Field>& values,
    const char* const message)
  {
    for (int i {0}; i < 3; ++i)
    {
      if (!(values[i] > static_cast<Field>(0) && std::isfinite(values[i])))
      {
        throw std::invalid_argument(message);
      }
    }
  }
};

static_assert(std::is_trivially_copyable_v<QuaternionFeedback<double>>);
static_assert(std::is_aggregate_v<QuaternionFeedback<double>>);

} // namespace AttitudeControl
} // namespace Dynamics

#endif // DYNAMICS_ATTITUDE_CONTROL_QUATERNION_FEEDBACK_H
