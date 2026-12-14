#ifndef ASTRODYNAMICS_NUMERICS_H
#define ASTRODYNAMICS_NUMERICS_H

#include "Algebra/Modules/Vectors/Vector3.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace Astrodynamics
{
namespace Numerics
{

using Vector3 = Algebra::Modules::Vectors::Vector3<double>;

struct KinematicSample
{
  Vector3 position;
  Vector3 velocity;
};

struct LagrangeValue
{
  double value;
  double rate;
};

/// Clenshaw evaluation on [start, end]. The stored constant term follows
/// the Dart evaluator: c0/2 + c1 T1(x) + ..., not c0 T0(x).
inline double chebyshev_value(
  const std::span<const double> coefficients,
  const double time,
  const double start,
  const double end)
{
  if (coefficients.empty())
  {
    throw std::invalid_argument("Chebyshev series is empty");
  }
  const double span {end - start};
  if (!(span != 0.0) || !std::isfinite(span) || !std::isfinite(time))
  {
    throw std::invalid_argument("Chebyshev interval is empty");
  }
  const double x {(time - 0.5 * (end + start)) / (0.5 * span)};
  const double alpha {2.0 * x};
  double leading {0.0};
  double previous {0.0};
  for (std::size_t index {coefficients.size()}; index-- > 1; )
  {
    const double saved {leading};
    leading = alpha * leading - previous + coefficients[index];
    previous = saved;
  }
  return x * leading - previous + 0.5 * coefficients[0];
}

inline std::vector<double> chebyshev_derivative(
  const std::span<const double> coefficients,
  const double start,
  const double end)
{
  const double span {end - start};
  if (!(span != 0.0) || !std::isfinite(span))
  {
    throw std::invalid_argument("Chebyshev interval is empty");
  }
  const std::size_t count {coefficients.size()};
  std::vector<double> derivative(count, 0.0);
  if (count >= 2)
  {
    derivative[count - 2] = 2.0 * static_cast<double>(count - 1)
      * coefficients[count - 1];
  }
  if (count >= 3)
  {
    for (std::size_t index {count - 3}; ; --index)
    {
      derivative[index] = derivative[index + 2]
        + 2.0 * static_cast<double>(index + 1) * coefficients[index + 1];
      if (index == 0)
      {
        break;
      }
    }
  }
  const double scale {2.0 / span};
  for (double& value : derivative)
  {
    value *= scale;
  }
  return derivative;
}

inline KinematicSample chebyshev_sample(
  const std::span<const double> coefficient_x,
  const std::span<const double> coefficient_y,
  const std::span<const double> coefficient_z,
  const double time,
  const double start,
  const double end)
{
  const std::vector<double> derivative_x {
    chebyshev_derivative(coefficient_x, start, end)};
  const std::vector<double> derivative_y {
    chebyshev_derivative(coefficient_y, start, end)};
  const std::vector<double> derivative_z {
    chebyshev_derivative(coefficient_z, start, end)};
  return KinematicSample {
    Vector3 {
      chebyshev_value(coefficient_x, time, start, end),
      chebyshev_value(coefficient_y, time, start, end),
      chebyshev_value(coefficient_z, time, start, end)},
    Vector3 {
      chebyshev_value(derivative_x, time, start, end),
      chebyshev_value(derivative_y, time, start, end),
      chebyshev_value(derivative_z, time, start, end)}};
}

/// Hermite cubic on one pair of states. It matches endpoint position and
/// velocity. It is not a global C2 spline.
inline KinematicSample hermite_cubic(
  const double time_0,
  const Vector3& position_0,
  const Vector3& velocity_0,
  const double time_1,
  const Vector3& position_1,
  const Vector3& velocity_1,
  const double time)
{
  const double dt {time_1 - time_0};
  if (!(dt != 0.0) || !std::isfinite(dt) || !std::isfinite(time))
  {
    throw std::invalid_argument("Hermite interval is empty");
  }
  const Vector3 d {position_0};
  const Vector3 c {velocity_0 * dt};
  const Vector3 a {
    velocity_1 * dt - position_1 * 2.0 + position_0 * 2.0
      + velocity_0 * dt};
  const Vector3 b {position_1 - position_0 - velocity_0 * dt - a};
  const double tn {(time - time_0) / dt};
  const double tn2 {tn * tn};
  return KinematicSample {
    d + c * tn + b * tn2 + a * (tn2 * tn),
    c * (1.0 / dt) + b * (2.0 * tn / dt) + a * (3.0 * tn2 / dt)};
}

/// Lagrange value and time derivative on every supplied node.
/// The Dart position loop stopped at k = N - 1 and dropped the last node,
/// while the velocity loop used all N. Both sums here use every node.
/// There is no compatibility mode.
inline LagrangeValue lagrange_value_and_rate(
  const std::span<const double> times,
  const std::span<const double> values,
  const double time)
{
  if (times.size() != values.size() || times.empty() || !std::isfinite(time))
  {
    throw std::invalid_argument("Lagrange nodes");
  }
  const std::size_t count {times.size()};
  double value {0.0};
  for (std::size_t j {0}; j < count; ++j)
  {
    double basis {values[j]};
    for (std::size_t m {0}; m < count; ++m)
    {
      if (j == m)
      {
        continue;
      }
      const double denominator {times[j] - times[m]};
      if (denominator == 0.0)
      {
        throw std::invalid_argument("Lagrange nodes are not distinct");
      }
      basis *= (time - times[m]) / denominator;
    }
    value += basis;
  }
  double rate {0.0};
  for (std::size_t j {0}; j < count; ++j)
  {
    double total {0.0};
    for (std::size_t i {0}; i < count; ++i)
    {
      if (i == j)
      {
        continue;
      }
      double product {1.0 / (times[j] - times[i])};
      for (std::size_t m {0}; m < count; ++m)
      {
        if (m == i || m == j)
        {
          continue;
        }
        product *= (time - times[m]) / (times[j] - times[m]);
      }
      total += product;
    }
    rate += values[j] * total;
  }
  return LagrangeValue {value, rate};
}

inline double lagrange_value(
  const std::span<const double> times,
  const std::span<const double> values,
  const double time)
{
  return lagrange_value_and_rate(times, values, time).value;
}

inline KinematicSample lagrange_sample(
  const std::span<const double> times,
  const std::span<const Vector3> positions,
  const double time)
{
  if (times.size() != positions.size())
  {
    throw std::invalid_argument("Lagrange nodes");
  }
  std::vector<double> xs(positions.size());
  std::vector<double> ys(positions.size());
  std::vector<double> zs(positions.size());
  for (std::size_t index {0}; index < positions.size(); ++index)
  {
    xs[index] = positions[index].x();
    ys[index] = positions[index].y();
    zs[index] = positions[index].z();
  }
  const LagrangeValue x {lagrange_value_and_rate(times, xs, time)};
  const LagrangeValue y {lagrange_value_and_rate(times, ys, time)};
  const LagrangeValue z {lagrange_value_and_rate(times, zs, time)};
  return KinematicSample {
    Vector3 {x.value, y.value, z.value},
    Vector3 {x.rate, y.rate, z.rate}};
}

inline constexpr double verlet_step_cap {5.0};

inline std::size_t nearest_index(
  const std::span<const double> times,
  const double time)
{
  if (time <= times.front())
  {
    return 0;
  }
  const std::size_t last {times.size() - 1};
  if (time >= times[last])
  {
    return last;
  }
  std::size_t low {0};
  std::size_t high {times.size()};
  while (low < high)
  {
    const std::size_t mid {(low + high) / 2};
    if (times[mid] < time)
    {
      low = mid + 1;
    }
    else
    {
      high = mid;
    }
  }
  const std::size_t right {low};
  const std::size_t left {low - 1};
  if ((time - times[left]) >= (times[right] - time))
  {
    return right;
  }
  return left;
}

inline Vector3 two_body_acceleration(
  const Vector3& position,
  const double gravitational_parameter)
{
  const double radius {position.norm()};
  if (!(radius > 0.0))
  {
    throw std::invalid_argument("two-body acceleration is singular");
  }
  const double cube {radius * radius * radius};
  return position * (-gravitational_parameter / cube);
}

/// Two-body velocity Verlet restarted from the nearest cached state.
/// This is not an interpolant. Acceleration is -μ r / r^3, and each step
/// is at most 5 seconds. An equal time gap keeps the later sample.
inline KinematicSample verlet_from_nearest(
  const std::span<const double> times,
  const std::span<const Vector3> positions,
  const std::span<const Vector3> velocities,
  const double gravitational_parameter,
  const double time)
{
  if (times.empty() || times.size() != positions.size()
      || times.size() != velocities.size() || !std::isfinite(time))
  {
    throw std::invalid_argument("Verlet cache");
  }
  if (!(gravitational_parameter > 0.0))
  {
    throw std::invalid_argument("Verlet gravitational parameter");
  }
  for (std::size_t index {1}; index < times.size(); ++index)
  {
    if (!(times[index] > times[index - 1]))
    {
      throw std::invalid_argument("Verlet times must increase");
    }
  }
  const std::size_t index {nearest_index(times, time)};
  double sample_time {times[index]};
  Vector3 position {positions[index]};
  Vector3 velocity {velocities[index]};
  std::size_t steps {0};
  while (sample_time != time)
  {
    if (steps >= 1000000)
    {
      throw std::runtime_error("Verlet step limit");
    }
    ++steps;
    const double delta {time - sample_time};
    const double step_magnitude {std::min(std::abs(delta), verlet_step_cap)};
    const double step {std::copysign(step_magnitude, delta)};
    const Vector3 acceleration_0 {
      two_body_acceleration(position, gravitational_parameter)};
    const Vector3 next_position {
      position + velocity * step + acceleration_0 * (0.5 * step * step)};
    const Vector3 acceleration_1 {
      two_body_acceleration(next_position, gravitational_parameter)};
    const Vector3 next_velocity {
      velocity + (acceleration_0 + acceleration_1) * (0.5 * step)};
    position = next_position;
    velocity = next_velocity;
    if (step_magnitude == std::abs(delta))
    {
      sample_time = time;
    }
    else
    {
      sample_time += step;
    }
  }
  return KinematicSample {position, velocity};
}

/// Nelder–Mead (downhill simplex). A zero coordinate would make a purely
/// relative offset vanish, so that coordinate uses `step` as an absolute
/// offset and the initial simplex is not degenerate.
template <typename Cost>
std::vector<double> downhill_simplex(
  const Cost& cost,
  const std::vector<double>& start,
  const double step = 0.01,
  const double position_tolerance = 1.0e-12,
  const double value_tolerance = 1.0e-12,
  const std::size_t max_iterations = 10000,
  const bool adaptive = false)
{
  if (start.empty() || !std::isfinite(step) || step == 0.0
      || !std::isfinite(position_tolerance)
      || !std::isfinite(value_tolerance))
  {
    throw std::invalid_argument("Nelder-Mead start");
  }
  const std::size_t dimension {start.size()};
  struct SimplexVertex
  {
    std::vector<double> point;
    double score;
  };
  std::vector<SimplexVertex> simplex;
  simplex.reserve(dimension + 1);
  auto push = [&](std::vector<double> point)
  {
    const double score {cost(point)};
    simplex.push_back(SimplexVertex {std::move(point), score});
  };
  push(start);
  for (std::size_t index {0}; index < dimension; ++index)
  {
    std::vector<double> point {start};
    const double offset {
      point[index] == 0.0 ? step : point[index] * step};
    point[index] += offset;
    push(std::move(point));
  }
  const double reflect {1.0};
  const double expand {
    adaptive && dimension >= 2 ? 1.0 + 2.0 / static_cast<double>(dimension)
                               : 2.0};
  const double contract {
    adaptive && dimension >= 2
      ? 0.75 - 1.0 / (2.0 * static_cast<double>(dimension))
      : 0.5};
  const double shrink {
    adaptive && dimension >= 2
      ? 1.0 - 1.0 / static_cast<double>(dimension)
      : 0.5};
  auto moved = [&](
    const std::vector<double>& origin,
    const double scale,
    const std::vector<double>& plus,
    const std::vector<double>& minus)
  {
    std::vector<double> point(dimension);
    for (std::size_t i {0}; i < dimension; ++i)
    {
      point[i] = origin[i] + scale * (plus[i] - minus[i]);
    }
    const double score {cost(point)};
    return SimplexVertex {std::move(point), score};
  };
  auto distance = [](
    const std::vector<double>& left,
    const std::vector<double>& right)
  {
    double total {0.0};
    for (std::size_t i {0}; i < left.size(); ++i)
    {
      const double delta {left[i] - right[i]};
      total += delta * delta;
    }
    return std::sqrt(total);
  };
  for (std::size_t iteration {0}; iteration <= max_iterations; ++iteration)
  {
    std::stable_sort(
      simplex.begin(),
      simplex.end(),
      [](const SimplexVertex& left, const SimplexVertex& right)
      {
        return left.score < right.score;
      });
    const std::size_t count {simplex.size()};
    std::vector<double> centroid(dimension, 0.0);
    for (std::size_t vertex {0}; vertex + 1 < count; ++vertex)
    {
      for (std::size_t coordinate {0}; coordinate < dimension; ++coordinate)
      {
        centroid[coordinate] += simplex[vertex].point[coordinate];
      }
    }
    const double used {static_cast<double>(count - 1)};
    for (double& coordinate : centroid)
    {
      coordinate /= used;
    }
    const double centroid_score {cost(centroid)};
    double position_gap {0.0};
    double value_gap {0.0};
    for (std::size_t vertex {1}; vertex < count; ++vertex)
    {
      position_gap = std::max(
        position_gap,
        distance(centroid, simplex[vertex].point));
      value_gap = std::max(
        value_gap,
        std::abs(centroid_score - simplex[vertex].score));
    }
    if (iteration != 0
        && (position_gap < position_tolerance || value_gap < value_tolerance))
    {
      return simplex.front().point;
    }
    if (iteration == max_iterations)
    {
      return simplex.front().point;
    }
    const std::vector<double> worst {simplex.back().point};
    const double worst_score {simplex.back().score};
    const double second_worst {simplex[count - 2].score};
    const double best_score {simplex.front().score};
    const SimplexVertex reflected {moved(centroid, reflect, centroid, worst)};
    if (best_score <= reflected.score && reflected.score < second_worst)
    {
      simplex.back() = reflected;
      continue;
    }
    if (reflected.score < best_score)
    {
      const SimplexVertex expanded {
        moved(centroid, expand, reflected.point, centroid)};
      simplex.back() = expanded.score < reflected.score ? expanded : reflected;
      continue;
    }
    const bool outside {reflected.score < worst_score};
    const SimplexVertex contracted {
      outside ? moved(centroid, contract, reflected.point, centroid)
              : moved(centroid, contract, worst, centroid)};
    const bool improved {
      outside ? contracted.score < reflected.score
              : contracted.score < worst_score};
    if (improved)
    {
      simplex.back() = contracted;
      continue;
    }
    const std::vector<double> best {simplex.front().point};
    for (std::size_t index {1}; index < count; ++index)
    {
      const std::vector<double> current {simplex[index].point};
      simplex[index] = moved(best, shrink, current, best);
    }
  }
  throw std::runtime_error("Nelder-Mead did not return");
}

template <typename Function>
double golden_section(
  const Function& function,
  double lower,
  double upper,
  const double tolerance = 1.0e-5,
  const bool solve_maximum = false)
{
  if (!(tolerance > 0.0) || !std::isfinite(tolerance) || !std::isfinite(lower)
      || !std::isfinite(upper))
  {
    throw std::invalid_argument("golden section tolerance");
  }
  const double inverse_phi {1.0 / (0.5 * (std::sqrt(5.0) + 1.0))};
  double left {upper - (upper - lower) * inverse_phi};
  double right {lower + (upper - lower) * inverse_phi};
  while (std::abs(upper - lower) > tolerance)
  {
    const bool keep_left {
      solve_maximum ? function(left) > function(right)
                    : function(left) < function(right)};
    if (keep_left)
    {
      upper = right;
    }
    else
    {
      lower = left;
    }
    left = upper - (upper - lower) * inverse_phi;
    right = lower + (upper - lower) * inverse_phi;
  }
  return 0.5 * (upper + lower);
}

inline std::vector<double> exponential_smooth(
  const std::span<const double> samples,
  const double alpha)
{
  std::vector<double> smoothed;
  smoothed.reserve(samples.size());
  for (std::size_t index {0}; index < samples.size(); ++index)
  {
    if (index == 0)
    {
      smoothed.push_back(samples[0]);
    }
    else
    {
      smoothed.push_back(
        alpha * samples[index] + (1.0 - alpha) * smoothed[index - 1]);
    }
  }
  return smoothed;
}

inline std::vector<double> exponential_smooth_trend(
  const std::span<const double> samples,
  const double alpha,
  const double beta)
{
  if (samples.size() < 2)
  {
    throw std::invalid_argument("trend smoothing needs two samples");
  }
  std::vector<double> level;
  std::vector<double> trend;
  level.reserve(samples.size());
  trend.reserve(samples.size());
  for (std::size_t index {0}; index < samples.size(); ++index)
  {
    if (index == 0)
    {
      level.push_back(samples[0]);
      trend.push_back(samples[1] - samples[0]);
      continue;
    }
    level.push_back(
      alpha * samples[index]
      + (1.0 - alpha) * (level[index - 1] + trend[index - 1]));
    trend.push_back(
      beta * (level[index] - level[index - 1])
      + (1.0 - beta) * trend[index - 1]);
  }
  return level;
}

inline std::vector<double> exponential_smooth_time(
  const std::span<const double> times,
  const std::span<const double> samples,
  const double time_constant)
{
  if (times.size() != samples.size())
  {
    throw std::invalid_argument("time smoothing lengths");
  }
  if (!(time_constant > 0.0))
  {
    throw std::invalid_argument("time constant");
  }
  std::vector<double> smoothed;
  smoothed.reserve(samples.size());
  for (std::size_t index {0}; index < samples.size(); ++index)
  {
    if (index == 0)
    {
      smoothed.push_back(samples[0]);
      continue;
    }
    const double alpha {
      1.0 - std::exp(-(times[index] - times[index - 1]) / time_constant)};
    smoothed.push_back(
      alpha * samples[index] + (1.0 - alpha) * smoothed[index - 1]);
  }
  return smoothed;
}

} // namespace Numerics
} // namespace Astrodynamics

#endif // ASTRODYNAMICS_NUMERICS_H
