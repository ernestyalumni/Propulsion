//------------------------------------------------------------------------------
/// \file ReactionControl.h
/// \brief Reaction-control jets, for flight outside the air: a bounded torque
///   with a deadband.
///
/// PulsedJets is the mean torque over a control period; SchmittTrigger is the
/// switching itself, a relay with deadband and hysteresis.
///
/// Derivation: documents/derivations/ThrustVectorControl.md, section 8. Pulse
/// width: Wie, section 7.7.5, p. 482. Relay: Wie, section 7.7.2 and Fig. 7.11,
/// p. 479; its limit cycle is derived in the note, because two of Wie's three
/// formulas are misprinted.
///
/// Rust twin: cosmos_dynamics::attitude_control, reaction_control.rs.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_ATTITUDE_CONTROL_REACTION_CONTROL_H
#define DYNAMICS_ATTITUDE_CONTROL_REACTION_CONTROL_H

#include "Algebra/FixedSize/FixedSize.h"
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

/// Jets that fire for a fraction of every control period, a pair of couples on
/// each body axis. The members are public only so that the type is an
/// aggregate: build one with make(), which checks them.
template <std::floating_point Field = double>
struct PulsedJets
{
  Algebra::FixedSize::Vector3<Field> maximum_torque_; // N m
  Field smallest_fraction_; // shortest pulse over control period

  /// Host only. maximum_torque, N m, of the jets of each axis while they fire;
  /// minimum_pulse, s, the shortest time a valve can open; control_period, s.
  /// Throws std::invalid_argument unless the torques and the period are
  /// positive and finite and 0 <= minimum_pulse <= control_period.
  static PulsedJets make(
    const Algebra::FixedSize::Vector3<Field>& maximum_torque,
    const Field minimum_pulse,
    const Field control_period)
  {
    const Field zero {static_cast<Field>(0)};
    for (int i {0}; i < 3; ++i)
    {
      if (!(maximum_torque[i] > zero && std::isfinite(maximum_torque[i])))
      {
        throw std::invalid_argument(
          "The torque of the jets of each axis must be positive and finite");
      }
    }
    if (!(control_period > zero && std::isfinite(control_period)))
    {
      throw std::invalid_argument(
        "The control period must be positive and finite");
    }
    if (!(minimum_pulse >= zero && minimum_pulse <= control_period))
    {
      throw std::invalid_argument(
        "The shortest pulse must lie between zero and the control period");
    }
    return PulsedJets {maximum_torque, minimum_pulse / control_period};
  }

  /// N m, per axis.
  COSMOS_HOST_DEVICE const Algebra::FixedSize::Vector3<Field>& maximum_torque()
    const
  {
    return maximum_torque_;
  }

  /// The mean torque, N m, over a control period in answer to `demand`, N m,
  /// (8.1): nothing below the shortest pulse, and never more than the jets
  /// have. NaN stays NaN.
  COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> average_torque(
    const Algebra::FixedSize::Vector3<Field>& demand) const
  {
    Algebra::FixedSize::Vector3<Field> result {
      Algebra::FixedSize::zero_vector<Field>()};
    for (int i {0}; i < 3; ++i)
    {
      const Field largest {maximum_torque_[i]};
      if (!(std::fabs(demand[i]) < smallest_fraction_ * largest))
      {
        result[i] = Gimbal::clamp_symmetric(demand[i], largest);
      }
    }
    return result;
  }
};

/// Which jets of an axis fire.
enum class JetFiring : int
{
  Negative = -1, ///< Those that make a negative torque.
  Off = 0,
  Positive = 1   ///< Those that make a positive torque.
};

/// A relay with a deadband and hysteresis (Wie (7.171) and Fig. 7.11, p. 479).
/// The thresholds have the unit of its input. The members are public only so
/// that the type is an aggregate: build one with make(), which checks them.
template <std::floating_point Field = double>
struct SchmittTrigger
{
  Field on_threshold_;
  Field off_threshold_;

  /// Host only. Jets open when the input reaches on_threshold in size, and
  /// close when it falls to off_threshold. Throws std::invalid_argument unless
  /// on_threshold is positive and finite and 0 <= off_threshold <=
  /// on_threshold.
  static SchmittTrigger make(
    const Field on_threshold,
    const Field off_threshold)
  {
    const Field zero {static_cast<Field>(0)};
    if (!(on_threshold > zero && std::isfinite(on_threshold)))
    {
      throw std::invalid_argument(
        "The on threshold must be positive and finite");
    }
    if (!(off_threshold >= zero && off_threshold <= on_threshold))
    {
      throw std::invalid_argument(
        "The off threshold must lie between zero and the on threshold");
    }
    return SchmittTrigger {on_threshold, off_threshold};
  }

  COSMOS_HOST_DEVICE Field on_threshold() const
  {
    return on_threshold_;
  }

  COSMOS_HOST_DEVICE Field off_threshold() const
  {
    return off_threshold_;
  }

  /// What fires after `input`, given what fired before it: (8.2). NaN turns the
  /// jets off.
  COSMOS_HOST_DEVICE JetFiring update(
    const JetFiring firing,
    const Field input) const
  {
    const bool holds_positive {
      firing == JetFiring::Positive && input > off_threshold_};
    const bool holds_negative {
      firing == JetFiring::Negative && input < -off_threshold_};
    if (input >= on_threshold_ || holds_positive)
    {
      return JetFiring::Positive;
    }
    if (input <= -on_threshold_ || holds_negative)
    {
      return JetFiring::Negative;
    }
    return JetFiring::Off;
  }
};

static_assert(std::is_trivially_copyable_v<PulsedJets<double>>);
static_assert(std::is_aggregate_v<PulsedJets<double>>);
static_assert(std::is_trivially_copyable_v<SchmittTrigger<double>>);
static_assert(std::is_aggregate_v<SchmittTrigger<double>>);

} // namespace AttitudeControl
} // namespace Dynamics

#endif // DYNAMICS_ATTITUDE_CONTROL_REACTION_CONTROL_H
