#ifndef ASTRODYNAMICS_ESTIMATION_H
#define ASTRODYNAMICS_ESTIMATION_H

#include "Astrodynamics/Covariance.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace Astrodynamics
{
namespace Estimation
{

/// Caller-unit Cartesian vector. Angles elsewhere in this header are radians.
struct Cartesian
{
  double x;
  double y;
  double z;

  Cartesian operator-(const Cartesian& other) const
  {
    return Cartesian {x - other.x, y - other.y, z - other.z};
  }

  double dot(const Cartesian& other) const
  {
    return x * other.x + y * other.y + z * other.z;
  }

  double norm() const
  {
    return std::sqrt(x * x + y * y + z * z);
  }
};

struct Radec
{
  double right_ascension;
  double declination;
  double range;
  double right_ascension_rate;
  double declination_rate;
  double range_rate;
};

struct Razel
{
  double range;
  double azimuth;
  double elevation;
  double range_rate;
  double azimuth_rate;
  double elevation_rate;
};

/// `weight` is the diagonal of W = diag(1/σ²), not a measurement covariance.
struct WeightedObservation
{
  double epoch;
  std::vector<double> observed;
  std::vector<double> weight;
  /// Empty means no component is an angle.
  std::vector<bool> angular;
};

struct BatchOptions
{
  /// Forward-difference step, in the caller's length unit.
  double step {1.0e-5};
  /// Stop when the relative weighted-RMS change is at most this value.
  double rms_tolerance {1.0e-6};
  std::size_t max_iterations {250};
};

struct BatchEstimate
{
  std::array<double, 6> state;
  Covariance::StateCovariance covariance;
  double weighted_rms;
  std::size_t iterations;
};

struct GaussNewtonOptions
{
  double step {1.0e-5};
  /// Stop when the length of the correction is at most this value.
  double correction_tolerance {1.0e-6};
  std::size_t max_iterations {250};
};

template <std::size_t N>
struct GaussNewtonSolution
{
  std::array<double, N> parameters;
  double rms;
  std::size_t iterations;
};

/// Diagonal of the measurement covariance, σ².
inline std::vector<double> measurement_variance(const std::vector<double>& sigmas)
{
  std::vector<double> variance;
  variance.reserve(sigmas.size());
  for (const double sigma : sigmas)
  {
    if (!std::isfinite(sigma))
    {
      throw std::invalid_argument("measurement sigma is not finite");
    }
    variance.push_back(sigma * sigma);
  }
  return variance;
}

/// Diagonal of the weight W = diag(1/σ²).
inline std::vector<double> diagonal_weight(const std::vector<double>& sigmas)
{
  std::vector<double> weight;
  weight.reserve(sigmas.size());
  for (const double sigma : sigmas)
  {
    if (!(std::isfinite(sigma) && sigma > 0.0))
    {
      throw std::invalid_argument("measurement sigma must be positive");
    }
    weight.push_back(1.0 / (sigma * sigma));
  }
  return weight;
}

inline double wrap_signed(double angle)
{
  return std::atan2(std::sin(angle), std::cos(angle));
}

inline double wrap_two_pi(double angle)
{
  const double turn {2.0 * std::numbers::pi};
  double wrapped {std::fmod(angle, turn)};
  if (wrapped < 0.0)
  {
    wrapped += turn;
  }
  return wrapped;
}

inline Cartesian rotate_z(const Cartesian& vector, double angle)
{
  const double cosine {std::cos(angle)};
  const double sine {std::sin(angle)};
  return Cartesian {
    cosine * vector.x + sine * vector.y,
    -sine * vector.x + cosine * vector.y,
    vector.z};
}

inline Cartesian rotate_y(const Cartesian& vector, double angle)
{
  const double cosine {std::cos(angle)};
  const double sine {std::sin(angle)};
  return Cartesian {
    cosine * vector.x - sine * vector.z,
    vector.y,
    sine * vector.x + cosine * vector.z};
}

inline Cartesian south_east_zenith(
  const Cartesian& earth_fixed,
  double latitude,
  double longitude)
{
  const Cartesian turned {rotate_z(earth_fixed, longitude)};
  return rotate_y(turned, std::numbers::pi / 2.0 - latitude);
}

inline Radec line_of_sight_radec(const Cartesian& position, const Cartesian& velocity)
{
  const double range {position.norm()};
  if (!(range > 0.0))
  {
    throw std::invalid_argument("line of sight is singular");
  }
  const double horizontal_squared {position.x * position.x + position.y * position.y};
  const double horizontal {std::sqrt(horizontal_squared)};
  const double declination {std::asin(std::clamp(position.z / range, -1.0, 1.0))};
  const double range_rate {position.dot(velocity) / range};
  double right_ascension {0.0};
  double right_ascension_rate {0.0};
  double declination_rate {0.0};
  if (horizontal > 0.0)
  {
    right_ascension = std::atan2(position.y, position.x);
    right_ascension_rate =
      (position.x * velocity.y - position.y * velocity.x) / horizontal_squared;
    declination_rate = (velocity.z - range_rate * std::sin(declination)) / horizontal;
  }
  else if (std::abs(velocity.x) > 0.0 || std::abs(velocity.y) > 0.0)
  {
    throw std::invalid_argument("right ascension rate is singular");
  }
  else
  {
    const double numerator {velocity.z - range_rate * std::sin(declination)};
    if (std::abs(numerator) > 1.0e-12 * (1.0 + std::abs(velocity.z)))
    {
      throw std::invalid_argument("declination rate is singular");
    }
    right_ascension = std::atan2(velocity.y, velocity.x);
  }
  return Radec {
    right_ascension,
    declination,
    range,
    right_ascension_rate,
    declination_rate,
    range_rate};
}

inline Radec geocentric_radec(const Cartesian& position, const Cartesian& velocity)
{
  return line_of_sight_radec(position, velocity);
}

/// Topocentric angles use position - site and velocity - site velocity.
inline Radec topocentric_radec(
  const Cartesian& position,
  const Cartesian& velocity,
  const Cartesian& site_position,
  const Cartesian& site_velocity)
{
  return line_of_sight_radec(position - site_position, velocity - site_velocity);
}

/// Azimuth is atan2(-east, south) + π. Elevation is asin(zenith / range).
inline Razel razel_from_south_east_zenith(
  double south,
  double east,
  double zenith,
  double south_rate,
  double east_rate,
  double zenith_rate)
{
  const double range {std::sqrt(south * south + east * east + zenith * zenith)};
  if (!(range > 0.0))
  {
    throw std::invalid_argument("range is singular");
  }
  const double horizontal_squared {south * south + east * east};
  const double horizontal {std::sqrt(horizontal_squared)};
  const double elevation {std::asin(std::clamp(zenith / range, -1.0, 1.0))};
  const double range_rate {
    (south * south_rate + east * east_rate + zenith * zenith_rate) / range};
  double azimuth {0.0};
  double azimuth_rate {0.0};
  double elevation_rate {0.0};
  if (horizontal > 0.0)
  {
    azimuth = std::atan2(-east, south) + std::numbers::pi;
    azimuth_rate = (south_rate * east - east_rate * south) / horizontal_squared;
    elevation_rate = (zenith_rate - range_rate * std::sin(elevation)) / horizontal;
  }
  else if (std::abs(south_rate) > 0.0 || std::abs(east_rate) > 0.0)
  {
    throw std::invalid_argument("azimuth rate is singular");
  }
  else
  {
    azimuth = std::atan2(-east_rate, south_rate) + std::numbers::pi;
  }
  return Razel {
    range,
    wrap_two_pi(azimuth),
    elevation,
    range_rate,
    azimuth_rate,
    elevation_rate};
}

/// Earth-fixed satellite-minus-site vector and Earth-fixed velocity.
/// Latitude and longitude are radians.
inline Razel razel_from_ecef(
  const Cartesian& satellite_minus_site,
  const Cartesian& earth_fixed_velocity,
  double latitude,
  double longitude)
{
  const Cartesian position {
    south_east_zenith(satellite_minus_site, latitude, longitude)};
  const Cartesian velocity {
    south_east_zenith(earth_fixed_velocity, latitude, longitude)};
  return razel_from_south_east_zenith(
    position.x,
    position.y,
    position.z,
    velocity.x,
    velocity.y,
    velocity.z);
}

inline bool angle_component(const WeightedObservation& observation, std::size_t component)
{
  return component < observation.angular.size() && observation.angular[component];
}

inline double root_mean_square(const std::vector<double>& residual)
{
  double square {0.0};
  for (const double value : residual)
  {
    square += value * value;
  }
  return std::sqrt(square / static_cast<double>(residual.size()));
}

/// Batch least squares for a 6-vector epoch state.
/// propagate(epoch_state, time) returns the state at time.
/// predict(state_at_time, observation_index) returns the model measurement.
/// The update is Aᵀ W A Δx = Aᵀ W b, with b = observed - predicted.
template <typename Propagate, typename Predict>
BatchEstimate batch_least_squares(
  const std::array<double, 6>& initial_state,
  const std::vector<WeightedObservation>& observations,
  Propagate propagate,
  Predict predict,
  BatchOptions options = {})
{
  if (observations.empty())
  {
    throw std::invalid_argument("no observations");
  }
  if (!(options.step > 0.0) || !std::isfinite(options.step))
  {
    throw std::invalid_argument("difference step must be positive");
  }
  if (options.max_iterations == 0)
  {
    throw std::invalid_argument("iteration limit must be positive");
  }
  std::array<double, 6> state {initial_state};
  double weighted_rms {std::numeric_limits<double>::infinity()};
  std::array<double, 36> normal {};
  std::size_t iterations {0};
  while (iterations < options.max_iterations)
  {
    ++iterations;
    normal.fill(0.0);
    std::array<double, 6> information {};
    double weighted_square {0.0};
    std::size_t measurement_count {0};
    for (std::size_t index {0}; index < observations.size(); ++index)
    {
      const WeightedObservation& observation {observations[index]};
      const std::size_t length {observation.observed.size()};
      if (length == 0 || observation.weight.size() != length)
      {
        throw std::invalid_argument("observation weight");
      }
      if (!observation.angular.empty() && observation.angular.size() != length)
      {
        throw std::invalid_argument("observation angle flags");
      }
      const std::vector<double> predicted {
        predict(propagate(state, observation.epoch), index)};
      if (predicted.size() != length)
      {
        throw std::invalid_argument("predicted measurement length");
      }
      std::vector<double> residual(length, 0.0);
      for (std::size_t component {0}; component < length; ++component)
      {
        if (!std::isfinite(observation.weight[component])
          || observation.weight[component] < 0.0)
        {
          throw std::invalid_argument("observation weight");
        }
        const double difference {
          observation.observed[component] - predicted[component]};
        residual[component] = angle_component(observation, component)
          ? wrap_signed(difference)
          : difference;
        weighted_square += observation.weight[component]
          * residual[component]
          * residual[component];
      }
      measurement_count += length;
      std::vector<double> jacobian(length * 6, 0.0);
      for (std::size_t column {0}; column < 6; ++column)
      {
        std::array<double, 6> perturbed {state};
        perturbed[column] += options.step;
        const std::vector<double> high {
          predict(propagate(perturbed, observation.epoch), index)};
        if (high.size() != length)
        {
          throw std::invalid_argument("predicted measurement length");
        }
        for (std::size_t component {0}; component < length; ++component)
        {
          const double difference {high[component] - predicted[component]};
          const double slope {angle_component(observation, component)
            ? wrap_signed(difference)
            : difference};
          jacobian[component * 6 + column] = slope / options.step;
        }
      }
      for (std::size_t row {0}; row < 6; ++row)
      {
        for (std::size_t component {0}; component < length; ++component)
        {
          const double weighted_row {
            jacobian[component * 6 + row] * observation.weight[component]};
          information[row] += weighted_row * residual[component];
          for (std::size_t column {0}; column < 6; ++column)
          {
            normal[row * 6 + column] +=
              weighted_row * jacobian[component * 6 + column];
          }
        }
      }
    }
    if (measurement_count == 0)
    {
      throw std::invalid_argument("no observations");
    }
    const double new_weighted_rms {
      std::sqrt(weighted_square / static_cast<double>(measurement_count))};
    bool stop {false};
    if (std::isfinite(weighted_rms))
    {
      if (weighted_rms > 0.0)
      {
        stop = std::abs((weighted_rms - new_weighted_rms) / weighted_rms)
          <= options.rms_tolerance;
      }
      else
      {
        stop = true;
      }
    }
    const std::array<double, 6> correction {
      Covariance::detail::solve_linear<6>(normal, information)};
    for (std::size_t index {0}; index < 6; ++index)
    {
      state[index] += correction[index];
      if (!std::isfinite(state[index]))
      {
        throw std::invalid_argument("state correction is not finite");
      }
    }
    weighted_rms = new_weighted_rms;
    if (stop)
    {
      break;
    }
  }
  BatchEstimate estimate {};
  estimate.state = state;
  estimate.covariance.matrix = Covariance::detail::symmetric_pseudoinverse(normal);
  estimate.covariance.frame = Covariance::Frame::inertial;
  estimate.weighted_rms = weighted_rms;
  estimate.iterations = iterations;
  return estimate;
}

/// Gauss-Newton correction of residual(parameters) = 0.
/// The Jacobian is a forward difference and the step is x := x - J⁺ r.
/// N = 8 may carry an inverse ballistic coefficient and an inverse
/// area-to-mass ratio in the last two entries. N = 6 is the state alone.
template <std::size_t N, typename Residual>
GaussNewtonSolution<N> gauss_newton(
  const std::array<double, N>& initial,
  Residual residual,
  GaussNewtonOptions options = {})
{
  static_assert(N > 0, "no parameters");
  if (!(options.step > 0.0) || !std::isfinite(options.step))
  {
    throw std::invalid_argument("difference step must be positive");
  }
  if (options.max_iterations == 0)
  {
    throw std::invalid_argument("iteration limit must be positive");
  }
  std::array<double, N> parameters {initial};
  double previous_rms {std::numeric_limits<double>::infinity()};
  double scale {1.0};
  std::size_t iterations {0};
  int halvings {0};
  while (iterations < options.max_iterations)
  {
    const std::vector<double> value {residual(parameters)};
    if (value.empty())
    {
      throw std::invalid_argument("residual is empty");
    }
    const std::size_t rows {value.size()};
    std::vector<double> jacobian(rows * N, 0.0);
    for (std::size_t column {0}; column < N; ++column)
    {
      std::array<double, N> perturbed {parameters};
      perturbed[column] += options.step;
      const std::vector<double> high {residual(perturbed)};
      if (high.size() != rows)
      {
        throw std::invalid_argument("residual length changed");
      }
      for (std::size_t row {0}; row < rows; ++row)
      {
        jacobian[row * N + column] = (high[row] - value[row]) / options.step;
      }
    }
    std::array<double, N * N> gram {};
    std::array<double, N> right_hand {};
    for (std::size_t row {0}; row < rows; ++row)
    {
      for (std::size_t left {0}; left < N; ++left)
      {
        const double entry {jacobian[row * N + left]};
        right_hand[left] += entry * value[row];
        for (std::size_t right {0}; right < N; ++right)
        {
          gram[left * N + right] += entry * jacobian[row * N + right];
        }
      }
    }
    const std::array<double, N> step {
      Covariance::detail::solve_linear<N>(gram, right_hand)};
    double length_squared {0.0};
    std::array<double, N> updated {parameters};
    for (std::size_t index {0}; index < N; ++index)
    {
      const double change {scale * step[index]};
      length_squared += change * change;
      updated[index] -= change;
      if (!std::isfinite(updated[index]))
      {
        throw std::invalid_argument("state correction is not finite");
      }
    }
    const double length {std::sqrt(length_squared)};
    const std::vector<double> updated_residual {residual(updated)};
    if (updated_residual.size() != rows)
    {
      throw std::invalid_argument("residual length changed");
    }
    const double rms {root_mean_square(updated_residual)};
    if (rms > previous_rms && scale > 1.0e-12)
    {
      scale *= 0.5;
      ++halvings;
      if (halvings > 40)
      {
        throw std::invalid_argument("line search failed");
      }
      continue;
    }
    ++iterations;
    parameters = updated;
    previous_rms = rms;
    if (length <= options.correction_tolerance)
    {
      return GaussNewtonSolution<N> {parameters, rms, iterations};
    }
  }
  return GaussNewtonSolution<N> {parameters, previous_rms, iterations};
}

} // namespace Estimation
} // namespace Astrodynamics

#endif // ASTRODYNAMICS_ESTIMATION_H
