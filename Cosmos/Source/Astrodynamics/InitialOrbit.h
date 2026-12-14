#ifndef ASTRODYNAMICS_INITIAL_ORBIT_H
#define ASTRODYNAMICS_INITIAL_ORBIT_H

#include "Algebra/Modules/Vectors/Vector3.h"
#include "Astrodynamics/SatelliteModels.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

namespace Astrodynamics
{
namespace InitialOrbit
{

using Vector = Algebra::Modules::Vectors::Vector3<double>;

struct OrbitState
{
  Vector position;
  Vector velocity;
};

/// One optical sight: epoch, observer position, and line of sight.
struct LineOfSight
{
  double time;
  Vector observer;
  Vector direction;
};

/// Advances a state by a signed time step. The force model must match the
/// gravitational parameter passed to the solver.
using StatePropagator = std::function<OrbitState(
  const Vector& position,
  const Vector& velocity,
  double dt)>;

namespace detail
{

inline constexpr double kCoplanarLimit {5.0 * std::numbers::pi / 180.0};
inline constexpr double kLambertTolerance {1.0e-13};
inline constexpr int kLambertIterations {50};
inline constexpr double kGoodingRangeTolerance {1.0e-14};
inline constexpr int kGoodingIterations {100};
inline constexpr double kGoodingFiniteDifference {1.0e-6};

inline Vector cross(const Vector& a, const Vector& b)
{
  return Vector{
    a.y() * b.z() - a.z() * b.y(),
    a.z() * b.x() - a.x() * b.z(),
    a.x() * b.y() - a.y() * b.x()};
}

inline bool finite_vector(const Vector& value)
{
  return std::isfinite(value.x()) && std::isfinite(value.y())
    && std::isfinite(value.z());
}

inline Vector unit_vector(const Vector& value, const char* error)
{
  if (!finite_vector(value))
  {
    throw std::invalid_argument(error);
  }
  const double magnitude {value.norm()};
  if (!(magnitude > 0.0))
  {
    throw std::invalid_argument(error);
  }
  return value * (1.0 / magnitude);
}

inline double out_of_plane_angle(
  const Vector& first,
  const Vector& middle,
  const Vector& third)
{
  const double first_norm {first.norm()};
  const double middle_norm {middle.norm()};
  const double third_norm {third.norm()};
  if (!(first_norm > 0.0) || !(middle_norm > 0.0) || !(third_norm > 0.0))
  {
    throw std::invalid_argument("position is singular");
  }
  const double triple {
    (first * (1.0 / first_norm)).dot(
      cross(
        middle * (1.0 / middle_norm),
        third * (1.0 / third_norm)))};
  const double clamped {std::clamp(triple, -1.0, 1.0)};
  return std::fabs(std::numbers::pi / 2.0 - std::acos(clamped));
}

inline double nonnegative_radical(double value)
{
  if (value >= 0.0)
  {
    return std::sqrt(value);
  }
  if (value > -1.0e-12)
  {
    return 0.0;
  }
  throw std::invalid_argument("Lambert geometry is singular");
}

/// Lancaster–Blanchard time of flight. x is the minimum-semimajor-axis
/// variable. long_way is +1 on the short arc and -1 on the long arc.
inline double lambert_time_of_flight(
  double x,
  double long_way,
  int revolutions,
  double minimum_semimajor_axis,
  double semiperimeter,
  double chord)
{
  const double denominator {1.0 - x * x};
  if (!std::isfinite(denominator) || std::fabs(denominator) < 1.0e-14)
  {
    throw std::invalid_argument("Lambert geometry is singular");
  }
  const double semimajor {minimum_semimajor_axis / denominator};
  double time {0.0};
  if (std::fabs(x) < 1.0)
  {
    const double beta_argument {(semiperimeter - chord) / (2.0 * semimajor)};
    const double beta {
      long_way * 2.0 * std::asin(nonnegative_radical(beta_argument))};
    const double alpha {2.0 * std::acos(std::clamp(x, -1.0, 1.0))};
    if (!(semimajor > 0.0))
    {
      throw std::invalid_argument("Lambert geometry is singular");
    }
    time = semimajor * std::sqrt(semimajor)
      * (alpha - std::sin(alpha) - (beta - std::sin(beta))
        + 2.0 * std::numbers::pi * static_cast<double>(revolutions));
  }
  else if (x > 1.0)
  {
    const double alpha {std::acosh(x)};
    if (!std::isfinite(alpha))
    {
      throw std::invalid_argument("Lambert geometry is singular");
    }
    const double beta_argument {(semiperimeter - chord) / (-2.0 * semimajor)};
    const double beta {
      long_way * 2.0 * std::asinh(nonnegative_radical(beta_argument))};
    const double full_alpha {2.0 * alpha};
    if (!(-semimajor > 0.0))
    {
      throw std::invalid_argument("Lambert geometry is singular");
    }
    time = -semimajor * std::sqrt(-semimajor)
      * ((std::sinh(full_alpha) - full_alpha) - (std::sinh(beta) - beta));
  }
  else
  {
    throw std::invalid_argument("Lambert geometry is singular");
  }
  if (!(time > 0.0) || !std::isfinite(time))
  {
    throw std::invalid_argument("Lambert time of flight is singular");
  }
  return time;
}

/// Radial and tangential departure speeds for a canonical μ of 1.
inline std::pair<double, double> lambert_canonical(
  double radius_1,
  double radius_2,
  double transfer_angle,
  double time_of_flight,
  int revolutions)
{
  const double long_way {transfer_angle > std::numbers::pi ? -1.0 : 1.0};
  const bool left_branch {transfer_angle < std::numbers::pi};
  const double chord {std::sqrt(
    radius_1 * radius_1 + radius_2 * radius_2
    - 2.0 * radius_1 * radius_2 * std::cos(transfer_angle))};
  const double semiperimeter {0.5 * (radius_1 + radius_2 + chord)};
  if (!(semiperimeter > 0.0) || !(chord >= 0.0))
  {
    throw std::invalid_argument("Lambert geometry is singular");
  }
  const double minimum_semimajor_axis {0.5 * semiperimeter};
  const double lambda {
    long_way * nonnegative_radical(1.0 - chord / semiperimeter)};
  const double log_time {std::log(time_of_flight)};
  if (!std::isfinite(log_time))
  {
    throw std::invalid_argument("Lambert time of flight is singular");
  }

  // Izzo's starter brackets. Multi-revolution uses the tangent variable.
  double seed_1 {0.0};
  double seed_2 {0.0};
  double x1 {0.0};
  double x2 {0.0};
  if (revolutions == 0)
  {
    seed_1 = -0.6523333;
    seed_2 = 0.6523333;
    x1 = std::log(1.0 + seed_1);
    x2 = std::log(1.0 + seed_2);
  }
  else if (!left_branch)
  {
    seed_1 = -0.523334;
    seed_2 = -0.223334;
    const double half_pi {0.5 * std::numbers::pi};
    x1 = std::tan(seed_1 * half_pi);
    x2 = std::tan(seed_2 * half_pi);
  }
  else
  {
    seed_1 = 0.723334;
    seed_2 = 0.523334;
    const double half_pi {0.5 * std::numbers::pi};
    x1 = std::tan(seed_1 * half_pi);
    x2 = std::tan(seed_2 * half_pi);
  }
  const double tof_1 {lambert_time_of_flight(
    seed_1, long_way, revolutions, minimum_semimajor_axis, semiperimeter, chord)};
  const double tof_2 {lambert_time_of_flight(
    seed_2, long_way, revolutions, minimum_semimajor_axis, semiperimeter, chord)};
  double y1 {0.0};
  double y2 {0.0};
  if (revolutions == 0)
  {
    y1 = std::log(tof_1) - log_time;
    y2 = std::log(tof_2) - log_time;
  }
  else
  {
    y1 = tof_1 - time_of_flight;
    y2 = tof_2 - time_of_flight;
  }
  if (!std::isfinite(y1) || !std::isfinite(y2))
  {
    throw std::invalid_argument("Lambert iteration is singular");
  }

  double error {1.0e20};
  int iterations {0};
  double x_new {0.0};
  while (error > kLambertTolerance && iterations < kLambertIterations)
  {
    const double denominator {y2 - y1};
    if (denominator == 0.0 || !std::isfinite(denominator))
    {
      throw std::invalid_argument("Lambert iteration is singular");
    }
    x_new = (x1 * y2 - y1 * x2) / denominator;
    const double x_transfer {revolutions == 0
      ? std::exp(x_new) - 1.0
      : std::atan(x_new) * 2.0 / std::numbers::pi};
    const double tof {lambert_time_of_flight(
      x_transfer,
      long_way,
      revolutions,
      minimum_semimajor_axis,
      semiperimeter,
      chord)};
    const double y_new {revolutions == 0
      ? std::log(tof) - log_time
      : tof - time_of_flight};
    if (!std::isfinite(x_new) || !std::isfinite(y_new))
    {
      throw std::invalid_argument("Lambert iteration is singular");
    }
    x1 = x2;
    x2 = x_new;
    y1 = y2;
    y2 = y_new;
    error = std::fabs(x1 - x_new);
    ++iterations;
  }
  if (error > kLambertTolerance)
  {
    throw std::invalid_argument("Lambert iteration did not converge");
  }

  const double x {revolutions == 0
    ? std::exp(x_new) - 1.0
    : std::atan(x_new) * 2.0 / std::numbers::pi};
  const double semimajor_denominator {1.0 - x * x};
  if (!std::isfinite(x) || std::fabs(semimajor_denominator) < 1.0e-14)
  {
    throw std::invalid_argument("Lambert geometry is singular");
  }
  const double semimajor {minimum_semimajor_axis / semimajor_denominator};
  double eta {0.0};
  if (std::fabs(x) < 1.0)
  {
    const double alpha {2.0 * std::acos(std::clamp(x, -1.0, 1.0))};
    const double beta_argument {(semiperimeter - chord) / (2.0 * semimajor)};
    const double beta {
      long_way * 2.0 * std::asin(nonnegative_radical(beta_argument))};
    const double psi {0.5 * (alpha - beta)};
    eta = nonnegative_radical(
      2.0 * semimajor * std::sin(psi) * std::sin(psi) / semiperimeter);
  }
  else if (x > 1.0)
  {
    const double gamma {2.0 * std::acosh(x)};
    const double delta_argument {(chord - semiperimeter) / (2.0 * semimajor)};
    const double delta {
      long_way * 2.0 * std::asinh(nonnegative_radical(delta_argument))};
    const double psi {0.5 * (gamma - delta)};
    eta = nonnegative_radical(
      -2.0 * semimajor * std::sinh(psi) * std::sinh(psi) / semiperimeter);
  }
  else
  {
    throw std::invalid_argument("Lambert geometry is singular");
  }
  if (!(eta > 0.0) || !(minimum_semimajor_axis > 0.0))
  {
    throw std::invalid_argument("Lambert geometry is singular");
  }
  const double speed {std::sqrt(1.0 / minimum_semimajor_axis)};
  const double radial {speed / eta
    * (2.0 * lambda * minimum_semimajor_axis / radius_1 - (lambda + x * eta))};
  const double tangential {speed / eta
    * std::sqrt(radius_2 / radius_1) * std::sin(0.5 * transfer_angle)};
  if (!std::isfinite(radial) || !std::isfinite(tangential))
  {
    throw std::invalid_argument("Lambert geometry is singular");
  }
  return {radial, tangential};
}

inline std::pair<double, double> geometric_ranges(
  const Vector& first_observer,
  const Vector& first_direction,
  const Vector& third_observer,
  const Vector& third_direction)
{
  const Vector separation {third_observer - first_observer};
  const double d1 {separation.dot(first_direction)};
  const double d3 {separation.dot(third_direction)};
  const double d2 {first_direction.dot(third_direction)};
  const double denominator {1.0 - d2 * d2};
  if (!std::isfinite(denominator) || std::fabs(denominator) < 1.0e-14)
  {
    throw std::invalid_argument("Gooding lines of sight are singular");
  }
  return {
    std::max((d1 - d3 * d2) / denominator, 0.0),
    std::max((d1 * d2 - d3) / denominator, 0.0)};
}

inline std::array<double, 6> solve_6(
  std::array<std::array<double, 6>, 6>& matrix,
  std::array<double, 6>& right_hand)
{
  double scale {0.0};
  for (const auto& row : matrix)
  {
    for (const double entry : row)
    {
      scale = std::max(scale, std::fabs(entry));
    }
  }
  if (!(scale > 0.0))
  {
    throw std::invalid_argument("Modified Gooding correction is singular");
  }
  for (std::size_t column {0}; column < 6; ++column)
  {
    std::size_t pivot {column};
    double best {std::fabs(matrix[column][column])};
    for (std::size_t row {column + 1}; row < 6; ++row)
    {
      const double magnitude {std::fabs(matrix[row][column])};
      if (magnitude > best)
      {
        best = magnitude;
        pivot = row;
      }
    }
    if (best <= 1.0e-14 * scale)
    {
      throw std::invalid_argument("Modified Gooding correction is singular");
    }
    if (pivot != column)
    {
      std::swap(matrix[column], matrix[pivot]);
      std::swap(right_hand[column], right_hand[pivot]);
    }
    const double diagonal {matrix[column][column]};
    for (std::size_t row {column + 1}; row < 6; ++row)
    {
      const double factor {matrix[row][column] / diagonal};
      for (std::size_t entry {column}; entry < 6; ++entry)
      {
        matrix[row][entry] -= factor * matrix[column][entry];
      }
      right_hand[row] -= factor * right_hand[column];
    }
  }
  std::array<double, 6> solution {};
  for (std::size_t row_index {0}; row_index < 6; ++row_index)
  {
    const std::size_t row {5 - row_index};
    double value {right_hand[row]};
    for (std::size_t column {row + 1}; column < 6; ++column)
    {
      value -= matrix[row][column] * solution[column];
    }
    if (matrix[row][row] == 0.0)
    {
      throw std::invalid_argument("Modified Gooding correction is singular");
    }
    solution[row] = value / matrix[row][row];
    if (!std::isfinite(solution[row]))
    {
      throw std::invalid_argument("Modified Gooding correction is singular");
    }
  }
  return solution;
}

inline double state_component(const OrbitState& state, std::size_t index)
{
  const Vector& value {index < 3 ? state.position : state.velocity};
  const std::size_t axis {index < 3 ? index : index - 3};
  if (axis == 0)
  {
    return value.x();
  }
  if (axis == 1)
  {
    return value.y();
  }
  return value.z();
}

inline OrbitState with_state_component(
  OrbitState state,
  std::size_t index,
  double updated)
{
  Vector& value {index < 3 ? state.position : state.velocity};
  const std::size_t axis {index < 3 ? index : index - 3};
  double x {value.x()};
  double y {value.y()};
  double z {value.z()};
  if (axis == 0)
  {
    x = updated;
  }
  else if (axis == 1)
  {
    y = updated;
  }
  else
  {
    z = updated;
  }
  value = Vector{x, y, z};
  return state;
}

inline double root_mean_square(const std::vector<double>& residual)
{
  double sum {0.0};
  for (const double value : residual)
  {
    sum += value * value;
  }
  return std::sqrt(sum / static_cast<double>(residual.size()));
}

inline std::pair<Vector, Vector> perpendicular_basis(const Vector& direction)
{
  const Vector auxiliary {std::fabs(direction.z()) < 0.9
    ? Vector{0.0, 0.0, 1.0}
    : Vector{1.0, 0.0, 0.0}};
  const Vector first {cross(direction, auxiliary)};
  const double magnitude {first.norm()};
  if (!(magnitude > 0.0))
  {
    throw std::invalid_argument("Gooding line of sight is singular");
  }
  const Vector unit {first * (1.0 / magnitude)};
  return {unit, cross(direction, unit)};
}

inline std::vector<double> optical_residuals(
  const OrbitState& state,
  double epoch,
  const std::vector<LineOfSight>& observations,
  const std::vector<std::pair<Vector, Vector>>& bases,
  const StatePropagator& propagate)
{
  std::vector<double> residual;
  residual.reserve(observations.size() * 2);
  for (std::size_t index {0}; index < observations.size(); ++index)
  {
    const LineOfSight& sight {observations[index]};
    const double dt {sight.time - epoch};
    const OrbitState arrived {std::fabs(dt) < 1.0e-14
      ? state
      : propagate(state.position, state.velocity, dt)};
    const Vector relative {arrived.position - sight.observer};
    const double range {relative.norm()};
    if (!(range > 0.0) || !std::isfinite(range))
    {
      throw std::invalid_argument("Modified Gooding sight meets the observer");
    }
    residual.push_back(bases[index].first.dot(relative) / range);
    residual.push_back(bases[index].second.dot(relative) / range);
  }
  return residual;
}

} // namespace detail

/// Departure velocity of a Keplerian arc from start to finish.
///
/// short_path selects the shorter sweep and defaults to true, matching the
/// Dart posigrade default. revolutions is the extra full turns and defaults
/// to 0. A zero flight time, identical positions, or an undefined plane is
/// an error.
inline Vector lambert_departure_velocity(
  const Vector& start,
  const Vector& finish,
  double time_of_flight,
  double gravitational_parameter,
  bool short_path = true,
  int revolutions = 0)
{
  if (!(gravitational_parameter > 0.0) || !std::isfinite(gravitational_parameter))
  {
    throw std::invalid_argument("Lambert gravitational parameter");
  }
  if (!(time_of_flight > 0.0) || !std::isfinite(time_of_flight))
  {
    throw std::invalid_argument("Lambert time of flight is not positive");
  }
  if (revolutions < 0)
  {
    throw std::invalid_argument("Lambert revolutions are negative");
  }
  if (!detail::finite_vector(start) || !detail::finite_vector(finish))
  {
    throw std::invalid_argument("Lambert position is singular");
  }
  const double radius_1 {start.norm()};
  const double radius_2 {finish.norm()};
  if (!(radius_1 > 0.0) || !(radius_2 > 0.0))
  {
    throw std::invalid_argument("Lambert position is singular");
  }
  if ((start - finish).norm() <= 1.0e-14 * std::max(radius_1, radius_2))
  {
    throw std::invalid_argument("Lambert positions are identical");
  }
  const Vector plane {detail::cross(start, finish)};
  if (plane.norm() <= 1.0e-14 * radius_1 * radius_2)
  {
    throw std::invalid_argument("Lambert transfer plane is singular");
  }
  const double separation {std::atan2(plane.norm(), start.dot(finish))};
  const double transfer_angle {short_path
    ? separation
    : 2.0 * std::numbers::pi - separation};
  const double radius_scale {std::max(radius_1, radius_2)};
  const double speed_scale {std::sqrt(gravitational_parameter / radius_scale)};
  const double time_scale {radius_scale / speed_scale};
  const std::pair<double, double> components {detail::lambert_canonical(
    radius_1 / radius_scale,
    radius_2 / radius_scale,
    transfer_angle,
    time_of_flight / time_scale,
    revolutions)};
  const Vector tangential_direction {detail::cross(plane, start)};
  double tangential_norm {tangential_direction.norm()};
  if (!short_path)
  {
    tangential_norm = -tangential_norm;
  }
  if (tangential_norm == 0.0 || !std::isfinite(tangential_norm))
  {
    throw std::invalid_argument("Lambert transfer plane is singular");
  }
  const Vector velocity {
    start * (speed_scale * components.first / radius_1)
    + tangential_direction * (speed_scale * components.second / tangential_norm)};
  if (!detail::finite_vector(velocity))
  {
    throw std::invalid_argument("Lambert geometry is singular");
  }
  return velocity;
}

/// Middle velocity from three inertial positions and their epochs.
///
/// Taylor correction of the Gibbs construction. The gravitational parameter
/// is length³/time². Times must increase. A triple more than five degrees
/// out of plane is rejected, the same limit Gibbs uses.
inline Vector herrick_gibbs_velocity(
  const Vector& first,
  const Vector& middle,
  const Vector& third,
  double time_first,
  double time_middle,
  double time_third,
  double gravitational_parameter)
{
  if (!(gravitational_parameter > 0.0) || !std::isfinite(gravitational_parameter))
  {
    throw std::invalid_argument("Herrick-Gibbs gravitational parameter");
  }
  if (!detail::finite_vector(first) || !detail::finite_vector(middle)
      || !detail::finite_vector(third))
  {
    throw std::invalid_argument("Herrick-Gibbs position is singular");
  }
  const double radius_1 {first.norm()};
  const double radius_2 {middle.norm()};
  const double radius_3 {third.norm()};
  if (!(radius_1 > 0.0) || !(radius_2 > 0.0) || !(radius_3 > 0.0))
  {
    throw std::invalid_argument("Herrick-Gibbs position is singular");
  }
  if (detail::out_of_plane_angle(first, middle, third) > detail::kCoplanarLimit)
  {
    throw std::invalid_argument("Herrick-Gibbs positions are not coplanar");
  }
  if (!std::isfinite(time_first) || !std::isfinite(time_middle)
      || !std::isfinite(time_third))
  {
    throw std::invalid_argument("Herrick-Gibbs time span is singular");
  }
  const double dt21 {time_middle - time_first};
  const double dt32 {time_third - time_middle};
  const double dt31 {time_third - time_first};
  if (!(dt21 > 0.0) || !(dt32 > 0.0) || !(dt31 > 0.0))
  {
    throw std::invalid_argument("Herrick-Gibbs time span is singular");
  }
  const auto cube = [](double radius) { return radius * radius * radius; };
  const auto term = [&](double radius, double span) {
    return 1.0 / span + gravitational_parameter / (12.0 * cube(radius));
  };
  const Vector velocity {
    first * (-dt32 * term(radius_1, dt21 * dt31))
    + middle * ((dt32 - dt21) * term(radius_2, dt21 * dt32))
    + third * (dt21 * term(radius_3, dt32 * dt31))};
  if (!detail::finite_vector(velocity))
  {
    throw std::invalid_argument("Herrick-Gibbs geometry is singular");
  }
  return velocity;
}

/// Solve the two unknown ranges so a Lambert arc meets the middle sight.
///
/// propagate advances the Lambert departure state to the middle epoch. The
/// returned state is at that epoch. short_path defaults to the short arc and
/// revolutions defaults to 0.
inline OrbitState gooding(
  const LineOfSight& first,
  const LineOfSight& middle,
  const LineOfSight& third,
  double range_first,
  double range_third,
  double gravitational_parameter,
  const StatePropagator& propagate,
  bool short_path = true,
  int revolutions = 0)
{
  if (!(gravitational_parameter > 0.0) || !std::isfinite(gravitational_parameter))
  {
    throw std::invalid_argument("Gooding gravitational parameter");
  }
  if (!std::isfinite(range_first) || !std::isfinite(range_third))
  {
    throw std::invalid_argument("Gooding range is singular");
  }
  const Vector first_direction {
    detail::unit_vector(first.direction, "Gooding line of sight is singular")};
  const Vector middle_direction {
    detail::unit_vector(middle.direction, "Gooding line of sight is singular")};
  const Vector third_direction {
    detail::unit_vector(third.direction, "Gooding line of sight is singular")};
  if (!detail::finite_vector(first.observer)
      || !detail::finite_vector(middle.observer)
      || !detail::finite_vector(third.observer))
  {
    throw std::invalid_argument("Gooding observer is singular");
  }
  const double dt12 {middle.time - first.time};
  const double dt13 {third.time - first.time};
  if (!(dt12 > 0.0) || !(dt13 > dt12) || !std::isfinite(dt12) || !std::isfinite(dt13))
  {
    throw std::invalid_argument("Gooding observation times are singular");
  }

  const auto arrival = [&](double rho1, double rho3) {
    const Vector start {first.observer + first_direction * rho1};
    const Vector finish {third.observer + third_direction * rho3};
    const Vector velocity {lambert_departure_velocity(
      start,
      finish,
      dt13,
      gravitational_parameter,
      short_path,
      revolutions)};
    return propagate(start, velocity, dt12).position;
  };

  double rho1 {range_first};
  double rho3 {range_third};
  double stopping {10.0 * detail::kGoodingRangeTolerance};
  bool on_line {false};
  int iterations {0};
  while (iterations < detail::kGoodingIterations
    && std::fabs(stopping) > detail::kGoodingRangeTolerance)
  {
    bool predicted_ok {false};
    Vector predicted {0.0, 0.0, 0.0};
    try
    {
      predicted = arrival(rho1, rho3);
      predicted_ok = true;
    }
    catch (const std::invalid_argument&)
    {
      const std::pair<double, double> reset {detail::geometric_ranges(
        first.observer, first_direction, third.observer, third_direction)};
      rho1 = reset.first;
      rho3 = reset.second;
      stopping = 1.0;
    }
    if (predicted_ok)
    {
      const Vector relative {predicted - middle.observer};
      const double radius {predicted.norm()};
      const double along {middle_direction.dot(relative)};
      const Vector normal {detail::cross(middle_direction, relative)};
      if (normal.norm() <= 1.0e-14 * std::max(relative.norm(), 1.0))
      {
        on_line = true;
        break;
      }
      const Vector plane_direction {detail::cross(normal, middle_direction)};
      const double plane_norm {plane_direction.norm()};
      if (!(plane_norm > 0.0))
      {
        on_line = true;
        break;
      }
      const Vector plane_axis {plane_direction * (1.0 / plane_norm)};
      const Vector transverse {detail::cross(middle_direction, plane_axis)};
      const double transverse_norm {transverse.norm()};
      if (!(transverse_norm > 0.0))
      {
        on_line = true;
        break;
      }
      const Vector transverse_axis {transverse * (1.0 / transverse_norm)};
      const double miss {plane_axis.dot(relative)};
      const double dx {detail::kGoodingFiniteDifference * rho1};
      const double dy {detail::kGoodingFiniteDifference * rho3};
      if (dx == 0.0 || dy == 0.0 || !std::isfinite(dx) || !std::isfinite(dy))
      {
        throw std::invalid_argument("Gooding range step is singular");
      }
      const auto components = [&](double range_1, double range_3) {
        Vector place {0.0, 0.0, 0.0};
        try
        {
          place = arrival(range_1, range_3);
        }
        catch (const std::invalid_argument&)
        {
          throw std::invalid_argument("Gooding range iteration is singular");
        }
        const Vector offset {place - middle.observer};
        return std::pair<double, double>{
          plane_axis.dot(offset), transverse_axis.dot(offset)};
      };
      const auto low_1 = components(rho1 - dx, rho3);
      const auto high_1 = components(rho1 + dx, rho3);
      const auto low_3 = components(rho1, rho3 - dy);
      const auto high_3 = components(rho1, rho3 + dy);
      const double df_dr1 {(high_1.first - low_1.first) / (2.0 * dx)};
      const double dg_dr1 {(high_1.second - low_1.second) / (2.0 * dx)};
      const double df_dr3 {(high_3.first - low_3.first) / (2.0 * dy)};
      const double dg_dr3 {(high_3.second - low_3.second) / (2.0 * dy)};
      const double determinant {df_dr1 * dg_dr3 - df_dr3 * dg_dr1};
      if (!std::isfinite(determinant) || determinant == 0.0)
      {
        throw std::invalid_argument("Gooding range iteration is singular");
      }
      // The transverse residual is zero by construction of the basis.
      rho1 += -dg_dr3 * miss / determinant;
      rho3 += dg_dr1 * miss / determinant;
      if (!std::isfinite(rho1) || !std::isfinite(rho3))
      {
        throw std::invalid_argument("Gooding range iteration is singular");
      }
      const double denominator {std::max(along, radius)};
      if (!(denominator > 0.0) || !std::isfinite(denominator))
      {
        throw std::invalid_argument("Gooding range iteration is singular");
      }
      stopping = miss / denominator;
      if (!std::isfinite(stopping))
      {
        throw std::invalid_argument("Gooding range iteration is singular");
      }
    }
    ++iterations;
  }
  if (!on_line && std::fabs(stopping) > detail::kGoodingRangeTolerance)
  {
    throw std::invalid_argument("Gooding range iteration did not converge");
  }

  const Vector predicted {arrival(rho1, rho3)};
  const double rho2 {middle_direction.dot(predicted - middle.observer)};
  if (!std::isfinite(rho2))
  {
    throw std::invalid_argument("Gooding range iteration is singular");
  }
  const Vector position_1 {first.observer + first_direction * rho1};
  const Vector position_2 {middle.observer + middle_direction * rho2};
  const Vector position_3 {third.observer + third_direction * rho3};
  const Vector velocity {SatelliteModels::gibbs_velocity(
    position_1, position_2, position_3, gravitational_parameter)};
  if (!detail::finite_vector(position_2) || !detail::finite_vector(velocity))
  {
    throw std::invalid_argument("Gooding geometry is singular");
  }
  return OrbitState{position_2, velocity};
}

/// Gooding ranges, then a Gauss-Newton correction of the six-element state.
///
/// observations has at least three sights in increasing time. The ranges
/// belong to the first and last sights. The propagator must accept a negative
/// step. The returned state is at the middle sight.
inline OrbitState modified_gooding(
  const std::vector<LineOfSight>& observations,
  double range_first,
  double range_last,
  double gravitational_parameter,
  const StatePropagator& propagate,
  bool short_path = true,
  int revolutions = 0)
{
  if (observations.size() < 3)
  {
    throw std::invalid_argument("Modified Gooding needs three lines of sight");
  }
  const std::size_t middle_index {observations.size() / 2};
  OrbitState state {gooding(
    observations.front(),
    observations[middle_index],
    observations.back(),
    range_first,
    range_last,
    gravitational_parameter,
    propagate,
    short_path,
    revolutions)};
  const double epoch {observations[middle_index].time};
  std::vector<std::pair<Vector, Vector>> bases;
  bases.reserve(observations.size());
  for (const LineOfSight& sight : observations)
  {
    const Vector direction {
      detail::unit_vector(sight.direction, "Gooding line of sight is singular")};
    bases.push_back(detail::perpendicular_basis(direction));
  }
  for (int iteration {0}; iteration < 25; ++iteration)
  {
    const std::vector<double> residual {detail::optical_residuals(
      state, epoch, observations, bases, propagate)};
    const double rms {detail::root_mean_square(residual)};
    if (!std::isfinite(rms))
    {
      throw std::invalid_argument("Modified Gooding residual is singular");
    }
    if (rms < 1.0e-10)
    {
      return state;
    }
    std::vector<std::array<double, 6>> jacobian(residual.size());
    for (std::size_t column {0}; column < 6; ++column)
    {
      const double value {detail::state_component(state, column)};
      const double step {1.0e-6 * std::max(std::fabs(value), 1.0)};
      const OrbitState perturbed {
        detail::with_state_component(state, column, value + step)};
      const std::vector<double> high {detail::optical_residuals(
        perturbed, epoch, observations, bases, propagate)};
      for (std::size_t row {0}; row < residual.size(); ++row)
      {
        jacobian[row][column] = (high[row] - residual[row]) / step;
      }
    }
    std::array<std::array<double, 6>, 6> normal {};
    std::array<double, 6> right_hand {};
    for (std::size_t row {0}; row < residual.size(); ++row)
    {
      for (std::size_t i {0}; i < 6; ++i)
      {
        right_hand[i] += jacobian[row][i] * residual[row];
        for (std::size_t k {0}; k < 6; ++k)
        {
          normal[i][k] += jacobian[row][i] * jacobian[row][k];
        }
      }
    }
    const std::array<double, 6> correction {detail::solve_6(normal, right_hand)};
    double scale {1.0};
    bool improved {false};
    for (int halving {0}; halving < 8; ++halving)
    {
      OrbitState trial {state};
      bool finite {true};
      for (std::size_t index {0}; index < 6; ++index)
      {
        const double updated {
          detail::state_component(state, index) - scale * correction[index]};
        trial = detail::with_state_component(trial, index, updated);
        if (!std::isfinite(updated))
        {
          finite = false;
        }
      }
      if (!finite || !detail::finite_vector(trial.position)
          || !detail::finite_vector(trial.velocity))
      {
        scale *= 0.5;
        continue;
      }
      const std::vector<double> trial_residual {detail::optical_residuals(
        trial, epoch, observations, bases, propagate)};
      if (detail::root_mean_square(trial_residual) <= rms)
      {
        double step_norm {0.0};
        for (const double value : correction)
        {
          step_norm += value * value;
        }
        state = trial;
        improved = true;
        if (std::sqrt(step_norm) * scale < 1.0e-12)
        {
          return state;
        }
        break;
      }
      scale *= 0.5;
    }
    if (!improved)
    {
      throw std::invalid_argument(
        "Modified Gooding differential correction did not converge");
    }
  }
  throw std::invalid_argument(
    "Modified Gooding differential correction did not converge");
}

} // namespace InitialOrbit
} // namespace Astrodynamics

#endif
