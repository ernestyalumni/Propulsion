//------------------------------------------------------------------------------
/// \file DelayIntegration.h
/// \brief Delay equations in time, and the growth rate read from a record.
///
/// Derivation: documents/derivations/CombustionStability.md, section 9: the
/// method of steps with the classical Runge-Kutta tableau (Hairer, Norsett and
/// Wanner, Solving ODEs I, Table II.1.2), cubic Hermite interpolation of the
/// past, and least squares on the recurrence that samples of one oscillation
/// obey.
/// Rust twin:
/// cosmos_propulsion::liquid_engine::combustion_stability::delay_integration.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_DELAY_INTEGRATION_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_DELAY_INTEGRATION_H

#include "Propulsion/LiquidRocketEngine/ThrustChamber/Validation.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <vector>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace CombustionStability
{

using ThrustChamber::require;
using ThrustChamber::require_positive;

/// The states at 0, step, 2 step, ...
template <std::floating_point Field, std::size_t N>
struct DelayTrajectory
{
  Field step; ///< s
  std::vector<std::array<Field, N>> states;

  /// One component over time.
  std::vector<Field> component(const std::size_t index) const
  {
    std::vector<Field> values {};
    values.reserve(states.size());
    for (const std::array<Field, N>& state : states)
    {
      values.push_back(state[index]);
    }
    return values;
  }
};

/// Integrates x' = rate(t, x, earlier), where earlier(delay) is x(t - delay),
/// from `history(0)` over `steps` steps of `step` seconds. `history(t)` is the
/// state for t <= 0. Throws std::invalid_argument unless the step is positive
/// and at most as long as every positive delay, and no delay is negative.
///
/// `rate` may ask for the delays in `delays` and for no others. The order is
/// four where the solution is smooth. If the history jumps at t = 0, the step
/// that contains t = delay has an error of first order.
template <
  std::size_t N,
  std::floating_point Field,
  typename History,
  typename Rate>
DelayTrajectory<Field, N> integrate_delay_equation(
  const History& history,
  const Rate& rate,
  const std::vector<Field>& delays,
  const Field step,
  const std::size_t steps)
{
  using State = std::array<Field, N>;
  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  const Field two {static_cast<Field>(2)};
  const Field three {static_cast<Field>(3)};
  const Field half {static_cast<Field>(0.5)};
  const Field six {static_cast<Field>(6)};
  require_positive(step, "the time step");
  for (const Field delay : delays)
  {
    require(
      delay >= zero && std::isfinite(delay),
      "a delay must be finite and not negative");
    require(
      delay == zero || step <= delay,
      "the time step must not exceed a delay");
  }

  std::vector<State> states {};
  std::vector<State> rates {};
  states.reserve(steps + 1);
  rates.reserve(steps + 1);
  states.push_back(history(zero));

  const auto past = [&](const Field time) -> State
  {
    if (time <= zero)
    {
      return history(time);
    }
    const Field position {time / step};
    const std::size_t interval {std::min(
      static_cast<std::size_t>(position), rates.size() - 1)};
    const Field u {position - static_cast<Field>(interval)};
    if (interval + 1 >= rates.size())
    {
      // Within rounding of the last point.
      return states[interval];
    }
    const Field v {one - u};
    State result {};
    for (std::size_t i {0}; i < N; ++i)
    {
      result[i] =
        v * v * (one + two * u) * states[interval][i] +
        u * u * (three - two * u) * states[interval + 1][i] +
        step * u * v *
          (v * rates[interval][i] - u * rates[interval + 1][i]);
    }
    return result;
  };
  const auto evaluate = [&](const Field time, const State& state) -> State
  {
    return rate(time, state, [&](const Field delay) -> State
    {
      return delay == zero ? state : past(time - delay);
    });
  };
  const auto advance = [&](
    const State& state,
    const Field factor,
    const State& direction)
  {
    State result {state};
    for (std::size_t i {0}; i < N; ++i)
    {
      result[i] += factor * direction[i];
    }
    return result;
  };

  for (std::size_t k {0}; k < steps; ++k)
  {
    const Field time {static_cast<Field>(k) * step};
    const Field middle {(static_cast<Field>(k) + half) * step};
    const Field end {static_cast<Field>(k + 1) * step};
    const State& state {states[k]};
    // The slope at the start of the step also serves the interpolation.
    rates.push_back(evaluate(time, state));
    const State k1 {rates.back()};
    const State k2 {evaluate(middle, advance(state, half * step, k1))};
    const State k3 {evaluate(middle, advance(state, half * step, k2))};
    const State k4 {evaluate(end, advance(state, step, k3))};
    State next {state};
    for (std::size_t i {0}; i < N; ++i)
    {
      next[i] += step / six * (k1[i] + two * k2[i] + two * k3[i] + k4[i]);
    }
    states.push_back(next);
  }
  return DelayTrajectory<Field, N> {step, std::move(states)};
}

/// Growth rate in 1/s and angular frequency in rad/s, as real and imaginary
/// part, of samples `interval` seconds apart of one oscillation about zero.
/// Throws std::invalid_argument for fewer than four samples, and if the record
/// is not one oscillation with more than two samples a period.
template <std::floating_point Field>
std::complex<Field> fit_oscillation(
  const std::vector<Field>& samples,
  const Field interval)
{
  require_positive(interval, "the time between samples");
  require(samples.size() >= 4, "a fit needs at least four samples");
  const Field zero {static_cast<Field>(0)};
  const Field two {static_cast<Field>(2)};
  // y(k + 1) = a y(k) + b y(k - 1)
  Field now_now {zero};
  Field now_before {zero};
  Field before_before {zero};
  Field next_now {zero};
  Field next_before {zero};
  for (std::size_t k {1}; k + 1 < samples.size(); ++k)
  {
    now_now += samples[k] * samples[k];
    now_before += samples[k] * samples[k - 1];
    before_before += samples[k - 1] * samples[k - 1];
    next_now += samples[k + 1] * samples[k];
    next_before += samples[k + 1] * samples[k - 1];
  }
  const Field determinant {
    now_now * before_before - now_before * now_before};
  const Field a {
    (next_now * before_before - next_before * now_before) / determinant};
  const Field b {
    (next_before * now_now - next_now * now_before) / determinant};
  const Field factor {std::sqrt(-b)};
  const Field cosine {a / (two * factor)};
  require(
    determinant > zero && b < zero && std::abs(cosine) < static_cast<Field>(1),
    "the record does not oscillate");
  return std::complex<Field> {
    std::log(factor) / interval,
    std::acos(cosine) / interval};
}

} // namespace CombustionStability
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_DELAY_INTEGRATION_H
