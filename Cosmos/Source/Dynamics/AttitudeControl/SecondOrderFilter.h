//------------------------------------------------------------------------------
/// \file SecondOrderFilter.h
/// \brief Second-order notch and low-pass filters for bending and slosh, at a
///   fixed sample time and with an explicit state.
///
/// Derivation: documents/derivations/ThrustVectorControl.md, section 6. The
/// prototype is Wie (2.30), p. 137,
///
///   H(s) = (s^2/w_z^2 + 2 z_z s/w_z + 1) / (s^2/w_p^2 + 2 z_p s/w_p + 1),
///
/// or the same with numerator 1. It is discretized with the prewarped bilinear
/// map, Wie (2.60), p. 157, in the form of two trapezoidal integrators. The
/// update is exactly the discrete transfer function: the gain and the phase at
/// the design frequency are those of the prototype at any sample time.
///
/// update() is flight code; the factories and the frequency response are for
/// the host.
///
/// Rust twin: cosmos_dynamics::attitude_control, second_order_filter.rs.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_ATTITUDE_CONTROL_SECOND_ORDER_FILTER_H
#define DYNAMICS_ATTITUDE_CONTROL_SECOND_ORDER_FILTER_H

#include "Dynamics/AttitudeControl/TransferFunction.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <numbers>
#include <stdexcept>
#include <type_traits>

namespace Dynamics
{
namespace AttitudeControl
{

/// The memory of the two trapezoidal integrators, in the unit of the signal.
template <std::floating_point Field = double>
struct SecondOrderFilterState
{
  Field band_memory; // m_1 of the note, of the band-pass signal
  Field low_memory;  // m_2 of the note, of the low-pass signal
};

/// The output of one sample and the state for the next.
template <std::floating_point Field = double>
struct FilterUpdate
{
  Field output;
  SecondOrderFilterState<Field> state;
};

/// The members are public only so that the type is an aggregate, which a kernel
/// can take by value: build one with make(), notch() or low_pass().
template <std::floating_point Field = double>
struct SecondOrderFilter
{
  Field integrator_gain_; // g = tan(w_p T_s/2)
  Field band_feedback_;   // f = 2 z_p + g
  Field loop_factor_;     // D = 1/(1 + 2 z_p g + g^2)
  Field high_weight_;     // r^2, r = g/tan(w_z T_s/2); zero for a low-pass
  Field band_weight_;     // 2 z_z r; zero for a low-pass
  Field pole_damping_;
  Field sample_time_;     // s

  /// Host only. The general filter: frequencies in rad/s, strictly between zero
  /// and the Nyquist frequency pi/sample_time, and sample_time in s. The
  /// damping of the poles must be positive. That of the zeros may have any
  /// sign: a negative one makes a nonminimum-phase filter (Wie, Figs. 2.11 to
  /// 2.13). Throws std::invalid_argument.
  static SecondOrderFilter make(
    const Field zero_frequency,
    const Field zero_damping,
    const Field pole_frequency,
    const Field pole_damping,
    const Field sample_time)
  {
    if (!std::isfinite(zero_damping))
    {
      throw std::invalid_argument(
        "The damping of the zeros of a filter must be finite");
    }
    SecondOrderFilter filter {
      low_pass(pole_frequency, pole_damping, sample_time)};
    const Field ratio {
      filter.integrator_gain_ /
        half_sample_tangent(zero_frequency, sample_time)};
    filter.high_weight_ = ratio * ratio;
    filter.band_weight_ = static_cast<Field>(2) * zero_damping * ratio;
    return filter;
  }

  /// Host only. A notch: gain zero_damping/pole_damping and no phase shift at
  /// center_frequency, rad/s, Wie (2.33). Throws std::invalid_argument, also
  /// for a negative damping of the zeros.
  static SecondOrderFilter notch(
    const Field center_frequency,
    const Field zero_damping,
    const Field pole_damping,
    const Field sample_time)
  {
    if (!(zero_damping >= static_cast<Field>(0)))
    {
      throw std::invalid_argument(
        "The damping of the zeros of a notch must not be negative");
    }
    return make(
      center_frequency,
      zero_damping,
      center_frequency,
      pole_damping,
      sample_time);
  }

  /// Host only. A low-pass filter: gain 1/(2 damping_ratio) and phase -90
  /// degrees at corner_frequency, rad/s, and gain zero at the Nyquist
  /// frequency. Throws std::invalid_argument.
  static SecondOrderFilter low_pass(
    const Field corner_frequency,
    const Field damping_ratio,
    const Field sample_time)
  {
    const Field zero {static_cast<Field>(0)};
    const Field one {static_cast<Field>(1)};
    const Field two {static_cast<Field>(2)};
    if (!(damping_ratio > zero && std::isfinite(damping_ratio)))
    {
      throw std::invalid_argument(
        "The damping of the poles of a filter must be positive and finite");
    }
    const Field g {half_sample_tangent(corner_frequency, sample_time)};
    return SecondOrderFilter {
      g,
      two * damping_ratio + g,
      one / (one + two * damping_ratio * g + g * g),
      zero,
      zero,
      damping_ratio,
      sample_time};
  }

  /// s.
  COSMOS_HOST_DEVICE Field sample_time() const
  {
    return sample_time_;
  }

  /// The state in which a constant input passes unchanged. Start here to avoid
  /// a transient.
  COSMOS_HOST_DEVICE SecondOrderFilterState<Field> steady_state(
    const Field input) const
  {
    return SecondOrderFilterState<Field> {static_cast<Field>(0), input};
  }

  /// One sample, (6.8).
  COSMOS_HOST_DEVICE FilterUpdate<Field> update(
    const SecondOrderFilterState<Field>& state,
    const Field input) const
  {
    const Field g {integrator_gain_};
    const Field high {
      (input - band_feedback_ * state.band_memory - state.low_memory) *
        loop_factor_};
    const Field band {g * high + state.band_memory};
    const Field low {g * band + state.low_memory};
    return FilterUpdate<Field> {
      high_weight_ * high + band_weight_ * band + low,
      SecondOrderFilterState<Field> {band + g * high, low + g * band}};
  }

  /// Host only. The response of the sampled filter to a sine of
  /// angular_frequency, rad/s, below the Nyquist frequency, (6.9). Exact, with
  /// the frequency warping included.
  Complex<Field> frequency_response(const Field angular_frequency) const
  {
    const Field one {static_cast<Field>(1)};
    const Field two {static_cast<Field>(2)};
    const Field t {
      std::tan(angular_frequency * sample_time_ / two) / integrator_gain_};
    return Complex<Field> {one - high_weight_ * t * t, band_weight_ * t} /
      Complex<Field> {one - t * t, two * pole_damping_ * t};
  }

  /// Host only. tan(w T_s/2) for a frequency strictly between zero and Nyquist.
  static Field half_sample_tangent(
    const Field angular_frequency,
    const Field sample_time)
  {
    const Field zero {static_cast<Field>(0)};
    if (!(sample_time > zero && std::isfinite(sample_time)))
    {
      throw std::invalid_argument(
        "The sample time of a filter must be positive and finite");
    }
    const Field angle {angular_frequency * sample_time};
    if (!(angle > zero && angle < std::numbers::pi_v<Field>))
    {
      throw std::invalid_argument(
        "A filter frequency must lie between zero and the Nyquist frequency");
    }
    return std::tan(angle / static_cast<Field>(2));
  }
};

static_assert(std::is_trivially_copyable_v<SecondOrderFilterState<double>>);
static_assert(std::is_aggregate_v<SecondOrderFilterState<double>>);
static_assert(std::is_trivially_copyable_v<FilterUpdate<double>>);
static_assert(std::is_aggregate_v<FilterUpdate<double>>);
static_assert(std::is_trivially_copyable_v<SecondOrderFilter<double>>);
static_assert(std::is_aggregate_v<SecondOrderFilter<double>>);

} // namespace AttitudeControl
} // namespace Dynamics

#endif // DYNAMICS_ATTITUDE_CONTROL_SECOND_ORDER_FILTER_H
