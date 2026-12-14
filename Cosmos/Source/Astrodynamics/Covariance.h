#ifndef ASTRODYNAMICS_COVARIANCE_H
#define ASTRODYNAMICS_COVARIANCE_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace Astrodynamics
{
namespace Covariance
{

inline constexpr std::size_t state_dimension {6};
inline constexpr std::size_t lower_triangle_length {21};
inline constexpr std::size_t sigma_point_count {12};
inline constexpr double sigma_point_weight {1.0 / 12.0};

/// Smallest positive power of one half that does not change 1 when added.
/// State-covariance variances are floored at this value.
inline double machine_epsilon()
{
  double epsilon {1.0};
  while (1.0 + epsilon != 1.0)
  {
    epsilon *= 0.5;
  }
  return epsilon;
}

/// Frame of a 6×6 state covariance. Equinoctial is not earth-fixed.
enum class Frame
{
  inertial,
  earth_fixed,
  ric,
  equinoctial
};

struct StateCovariance
{
  std::array<double, state_dimension * state_dimension> matrix {};
  Frame frame {Frame::inertial};
};

inline StateCovariance from_sigmas(
  const std::array<double, state_dimension>& sigmas,
  Frame frame)
{
  const double floor {machine_epsilon()};
  StateCovariance covariance {};
  covariance.frame = frame;
  for (std::size_t index {0}; index < state_dimension; ++index)
  {
    if (!std::isfinite(sigmas[index]))
    {
      throw std::invalid_argument("covariance sigma is not finite");
    }
    const double variance {sigmas[index] * sigmas[index]};
    covariance.matrix[index * state_dimension + index] =
      variance > floor ? variance : floor;
  }
  return covariance;
}

/// Lower triangle in row-major order: row i, then columns 0 through i.
inline StateCovariance from_lower_triangle(
  const std::array<double, lower_triangle_length>& values,
  Frame frame)
{
  StateCovariance covariance {};
  covariance.frame = frame;
  std::size_t index {0};
  for (std::size_t row {0}; row < state_dimension; ++row)
  {
    for (std::size_t column {0}; column <= row; ++column)
    {
      const double value {values[index]};
      if (!std::isfinite(value))
      {
        throw std::invalid_argument("covariance entry is not finite");
      }
      covariance.matrix[row * state_dimension + column] = value;
      covariance.matrix[column * state_dimension + row] = value;
      ++index;
    }
  }
  return covariance;
}

inline std::array<double, state_dimension> sigmas(const StateCovariance& covariance)
{
  std::array<double, state_dimension> result {};
  for (std::size_t index {0}; index < state_dimension; ++index)
  {
    const double variance {covariance.matrix[index * state_dimension + index]};
    result[index] = std::sqrt(variance > 0.0 ? variance : 0.0);
  }
  return result;
}

namespace detail
{

inline double block_entry(
  const std::array<double, 9>& rotation,
  std::size_t row,
  std::size_t column)
{
  if (row / 3 != column / 3)
  {
    return 0.0;
  }
  return rotation[(row % 3) * 3 + (column % 3)];
}

template <std::size_t N>
std::array<double, N> solve_linear(
  const std::array<double, N * N>& matrix,
  const std::array<double, N>& rhs)
{
  static_assert(N > 0, "linear system dimensions");
  std::array<double, N * N> coefficients {matrix};
  std::array<double, N> residual {rhs};
  double scale {0.0};
  for (const double value : coefficients)
  {
    scale = std::max(scale, std::abs(value));
  }
  const double pivot_limit {1.0e-14 * std::max(scale, 1.0)};
  const double residual_limit {1.0e-8 * std::max(scale, 1.0)};
  for (std::size_t pivot_index {0}; pivot_index < N; ++pivot_index)
  {
    std::size_t pivot_row {pivot_index};
    double pivot_abs {std::abs(coefficients[pivot_index * N + pivot_index])};
    for (std::size_t row {pivot_index + 1}; row < N; ++row)
    {
      const double value {std::abs(coefficients[row * N + pivot_index])};
      if (value > pivot_abs)
      {
        pivot_abs = value;
        pivot_row = row;
      }
    }
    if (pivot_abs <= pivot_limit)
    {
      for (std::size_t row {pivot_index}; row < N; ++row)
      {
        if (std::abs(residual[row]) > residual_limit)
        {
          throw std::invalid_argument("normal matrix is singular");
        }
      }
      for (std::size_t row {pivot_index}; row < N; ++row)
      {
        for (std::size_t column {0}; column < N; ++column)
        {
          coefficients[row * N + column] = 0.0;
        }
        coefficients[row * N + row] = 1.0;
        residual[row] = 0.0;
      }
      break;
    }
    if (pivot_row != pivot_index)
    {
      for (std::size_t column {0}; column < N; ++column)
      {
        std::swap(
          coefficients[pivot_index * N + column],
          coefficients[pivot_row * N + column]);
      }
      std::swap(residual[pivot_index], residual[pivot_row]);
    }
    const double pivot {coefficients[pivot_index * N + pivot_index]};
    for (std::size_t row {pivot_index + 1}; row < N; ++row)
    {
      const double factor {coefficients[row * N + pivot_index] / pivot};
      for (std::size_t column {pivot_index}; column < N; ++column)
      {
        coefficients[row * N + column] -=
          factor * coefficients[pivot_index * N + column];
      }
      residual[row] -= factor * residual[pivot_index];
    }
  }
  std::array<double, N> solution {};
  for (std::size_t reverse {0}; reverse < N; ++reverse)
  {
    const std::size_t row {N - 1 - reverse};
    double sum {residual[row]};
    for (std::size_t column {row + 1}; column < N; ++column)
    {
      sum -= coefficients[row * N + column] * solution[column];
    }
    const double pivot {coefficients[row * N + row]};
    if (std::abs(pivot) <= pivot_limit)
    {
      if (std::abs(sum) > residual_limit)
      {
        throw std::invalid_argument("normal matrix is singular");
      }
      solution[row] = 0.0;
    }
    else
    {
      solution[row] = sum / pivot;
    }
  }
  return solution;
}

inline std::array<double, 36> symmetric_pseudoinverse(
  const std::array<double, 36>& matrix)
{
  constexpr std::size_t n {state_dimension};
  std::array<double, 36> factor {matrix};
  for (std::size_t row {0}; row < n; ++row)
  {
    for (std::size_t column {row + 1}; column < n; ++column)
    {
      const double average {
        0.5 * (factor[row * n + column] + factor[column * n + row])};
      factor[row * n + column] = average;
      factor[column * n + row] = average;
    }
  }
  std::array<double, 36> vectors {};
  for (std::size_t index {0}; index < n; ++index)
  {
    vectors[index * n + index] = 1.0;
  }
  for (int sweep {0}; sweep < 48; ++sweep)
  {
    std::size_t left {0};
    std::size_t right {1};
    double largest {0.0};
    for (std::size_t row {0}; row < n; ++row)
    {
      for (std::size_t column {row + 1}; column < n; ++column)
      {
        const double value {std::abs(factor[row * n + column])};
        if (value > largest)
        {
          largest = value;
          left = row;
          right = column;
        }
      }
    }
    if (largest <= 1.0e-15)
    {
      break;
    }
    const double diagonal_left {factor[left * n + left]};
    const double diagonal_right {factor[right * n + right]};
    const double off {factor[left * n + right]};
    const double tau {(diagonal_right - diagonal_left) / (2.0 * off)};
    const double tangent {
      tau >= 0.0
        ? 1.0 / (tau + std::sqrt(1.0 + tau * tau))
        : -1.0 / (-tau + std::sqrt(1.0 + tau * tau))};
    const double cosine {1.0 / std::sqrt(1.0 + tangent * tangent)};
    const double sine {tangent * cosine};
    for (std::size_t row {0}; row < n; ++row)
    {
      if (row == left || row == right)
      {
        continue;
      }
      const double left_entry {factor[row * n + left]};
      const double right_entry {factor[row * n + right]};
      const double new_left {cosine * left_entry - sine * right_entry};
      const double new_right {sine * left_entry + cosine * right_entry};
      factor[row * n + left] = new_left;
      factor[left * n + row] = new_left;
      factor[row * n + right] = new_right;
      factor[right * n + row] = new_right;
    }
    factor[left * n + left] = cosine * cosine * diagonal_left
      - 2.0 * sine * cosine * off
      + sine * sine * diagonal_right;
    factor[right * n + right] = sine * sine * diagonal_left
      + 2.0 * sine * cosine * off
      + cosine * cosine * diagonal_right;
    factor[left * n + right] = 0.0;
    factor[right * n + left] = 0.0;
    for (std::size_t row {0}; row < n; ++row)
    {
      const double left_vector {vectors[row * n + left]};
      const double right_vector {vectors[row * n + right]};
      vectors[row * n + left] = cosine * left_vector - sine * right_vector;
      vectors[row * n + right] = sine * left_vector + cosine * right_vector;
    }
  }
  double largest_eigenvalue {0.0};
  for (std::size_t index {0}; index < n; ++index)
  {
    largest_eigenvalue =
      std::max(largest_eigenvalue, std::abs(factor[index * n + index]));
  }
  const double cutoff {1.0e-12 * std::max(largest_eigenvalue, 1.0)};
  std::array<double, n> inverse_eigenvalue {};
  for (std::size_t index {0}; index < n; ++index)
  {
    const double eigenvalue {factor[index * n + index]};
    if (std::abs(eigenvalue) > cutoff)
    {
      inverse_eigenvalue[index] = 1.0 / eigenvalue;
    }
  }
  std::array<double, 36> inverse {};
  for (std::size_t row {0}; row < n; ++row)
  {
    for (std::size_t column {0}; column < n; ++column)
    {
      double sum {0.0};
      for (std::size_t mode {0}; mode < n; ++mode)
      {
        sum += vectors[row * n + mode]
          * inverse_eigenvalue[mode]
          * vectors[column * n + mode];
      }
      inverse[row * n + column] = sum;
    }
  }
  return inverse;
}

} // namespace detail

/// P' = T P Tᵀ with T = diag(R, R). `frame` is the destination name.
inline StateCovariance rotate(
  const StateCovariance& covariance,
  const std::array<double, 9>& rotation,
  Frame frame)
{
  constexpr std::size_t n {state_dimension};
  std::array<double, 36> product {};
  for (std::size_t row {0}; row < n; ++row)
  {
    for (std::size_t column {0}; column < n; ++column)
    {
      double sum {0.0};
      for (std::size_t inner {0}; inner < n; ++inner)
      {
        sum += covariance.matrix[row * n + inner]
          * detail::block_entry(rotation, column, inner);
      }
      product[row * n + column] = sum;
    }
  }
  StateCovariance result {};
  result.frame = frame;
  for (std::size_t row {0}; row < n; ++row)
  {
    for (std::size_t column {0}; column < n; ++column)
    {
      double sum {0.0};
      for (std::size_t inner {0}; inner < n; ++inner)
      {
        sum += detail::block_entry(rotation, row, inner) * product[inner * n + column];
      }
      result.matrix[row * n + column] = sum;
    }
  }
  for (std::size_t row {0}; row < n; ++row)
  {
    for (std::size_t column {row + 1}; column < n; ++column)
    {
      const double average {0.5 * (
        result.matrix[row * n + column] + result.matrix[column * n + row])};
      result.matrix[row * n + column] = average;
      result.matrix[column * n + row] = average;
    }
  }
  return result;
}

inline std::array<double, 36> cholesky(const StateCovariance& covariance)
{
  constexpr std::size_t n {state_dimension};
  std::array<double, 36> lower {};
  for (std::size_t row {0}; row < n; ++row)
  {
    for (std::size_t column {0}; column <= row; ++column)
    {
      double sum {0.0};
      for (std::size_t inner {0}; inner < column; ++inner)
      {
        sum += lower[row * n + inner] * lower[column * n + inner];
      }
      if (row == column)
      {
        const double diagonal {covariance.matrix[row * n + row] - sum};
        if (!(diagonal > 0.0))
        {
          throw std::invalid_argument("covariance is not positive definite");
        }
        lower[row * n + row] = std::sqrt(diagonal);
      }
      else
      {
        const double pivot {lower[column * n + column]};
        if (!(pivot > 0.0))
        {
          throw std::invalid_argument("covariance is not positive definite");
        }
        lower[row * n + column] =
          (covariance.matrix[row * n + column] - sum) / pivot;
      }
    }
  }
  return lower;
}

/// Twelve offsets: sqrt(6) times each Cholesky column, then its negative.
inline std::array<std::array<double, state_dimension>, sigma_point_count>
sigma_points(const StateCovariance& covariance)
{
  const std::array<double, 36> lower {cholesky(covariance)};
  const double scale {std::sqrt(static_cast<double>(state_dimension))};
  std::array<std::array<double, state_dimension>, sigma_point_count> points {};
  for (std::size_t column {0}; column < state_dimension; ++column)
  {
    for (std::size_t row {0}; row < state_dimension; ++row)
    {
      const double value {lower[row * state_dimension + column] * scale};
      points[2 * column][row] = value;
      points[2 * column + 1][row] = -value;
    }
  }
  return points;
}

/// Each of the twelve samples has weight 1/12. The frame is the one passed in.
inline StateCovariance covariance_from_sigma_points(
  const std::array<std::array<double, state_dimension>, sigma_point_count>& points,
  Frame frame)
{
  std::array<double, state_dimension> mean {};
  for (const auto& point : points)
  {
    for (std::size_t index {0}; index < state_dimension; ++index)
    {
      mean[index] += point[index];
    }
  }
  for (double& value : mean)
  {
    value *= sigma_point_weight;
  }
  StateCovariance covariance {};
  covariance.frame = frame;
  for (const auto& point : points)
  {
    for (std::size_t row {0}; row < state_dimension; ++row)
    {
      const double row_offset {point[row] - mean[row]};
      for (std::size_t column {0}; column < state_dimension; ++column)
      {
        covariance.matrix[row * state_dimension + column] +=
          row_offset * (point[column] - mean[column]);
      }
    }
  }
  for (double& value : covariance.matrix)
  {
    value *= sigma_point_weight;
  }
  return covariance;
}

} // namespace Covariance
} // namespace Astrodynamics

#endif // ASTRODYNAMICS_COVARIANCE_H
