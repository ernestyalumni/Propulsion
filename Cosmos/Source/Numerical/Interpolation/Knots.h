//------------------------------------------------------------------------------
/// \file Knots.h
/// \brief What all tables share: the search for an interval, linear
///   interpolation in it, and the check of the knots.
///
/// The search and the interpolation run on the host and in CUDA kernels, so
/// FixedTable and PiecewiseLinear are one function and agree bit for bit. The
/// checks throw and stay on the host.
///
/// Derivation: documents/derivations/NumericalFoundations.md, section 7.
/// Rust twin: cosmos_numerical::interpolation::knots.
//------------------------------------------------------------------------------
#ifndef NUMERICAL_INTERPOLATION_KNOTS_H
#define NUMERICAL_INTERPOLATION_KNOTS_H

#include "Utilities/HostDevice.h"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace Numerical
{
namespace Interpolation
{

/// Two knots and the fraction of the way from the lower to the upper one. At
/// and beyond the ends both are the end knot and the fraction is 0.
template <std::floating_point Field = double>
struct Location
{
  int lower;
  int upper;
  Field fraction;
};

/// The knots around x, by bisection of the index, for count >= 1 increasing
/// abscissae. A knot belongs to the interval on its right, where the fraction
/// is 0, so a tabulated value comes back exactly. The fraction of a NaN is NaN.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Location<Field> locate(
  const Field* const abscissae,
  const int count,
  const Field x)
{
  const Field zero {static_cast<Field>(0)};
  const int last {count - 1};
  if (std::isnan(x))
  {
    return Location<Field> {0, 0, x};
  }
  if (x <= abscissae[0])
  {
    return Location<Field> {0, 0, zero};
  }
  if (x >= abscissae[last])
  {
    return Location<Field> {last, last, zero};
  }
  int lower {0};
  int upper {last};
  while (upper - lower > 1)
  {
    const int middle {lower + (upper - lower) / 2};
    if (abscissae[middle] <= x)
    {
      lower = middle;
    }
    else
    {
      upper = middle;
    }
  }
  return Location<Field> {
    lower,
    upper,
    (x - abscissae[lower]) / (abscissae[upper] - abscissae[lower])};
}

/// lower + fraction (upper - lower).
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field between(
  const Field lower,
  const Field upper,
  const Field fraction)
{
  return lower + fraction * (upper - lower);
}

/// Twice the span has to be a number, because the slope at the end of a
/// monotone cubic adds up to two widths and another one (note, section 7.4). A
/// difference that overflows would make a table wrong without a sign of it.
/// \throws std::invalid_argument if it is not.
template <std::floating_point Field>
void check_span(const Field lowest, const Field highest)
{
  const Field span {highest - lowest};
  if (!std::isfinite(span + span))
  {
    throw std::invalid_argument(
      "Table: the numbers spread over more than half the largest number");
  }
}

/// \throws std::invalid_argument unless there are at least required abscissae,
///   one or more, and at most the largest int, all finite and strictly
///   increasing, over a span that cannot overflow.
template <std::floating_point Field>
void check_abscissae(
  const std::vector<Field>& abscissae,
  const std::size_t required)
{
  const std::size_t count {abscissae.size()};
  if (count < required ||
    count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
  {
    throw std::invalid_argument(
      "Table: " + std::to_string(count) + " knots, at least " +
      std::to_string(required) + " required");
  }
  for (std::size_t i {0}; i < count; ++i)
  {
    if (!std::isfinite(abscissae[i]))
    {
      throw std::invalid_argument(
        "Table: abscissa " + std::to_string(i) + " is not finite");
    }
    if (i > 0 && !(abscissae[i] > abscissae[i - 1]))
    {
      throw std::invalid_argument(
        "Table: abscissa " + std::to_string(i) +
        " is not above the one before it");
    }
  }
  check_span(abscissae.front(), abscissae.back());
}

/// \throws std::invalid_argument unless the values, one or more, are finite and
///   no change between two of them can overflow.
template <std::floating_point Field>
void check_values(const std::vector<Field>& values)
{
  Field lowest {values.front()};
  Field highest {values.front()};
  for (std::size_t i {0}; i < values.size(); ++i)
  {
    if (!std::isfinite(values[i]))
    {
      throw std::invalid_argument(
        "Table: value " + std::to_string(i) + " is not finite");
    }
    lowest = std::min(lowest, values[i]);
    highest = std::max(highest, values[i]);
  }
  check_span(lowest, highest);
}

/// The knots of a function of one variable.
/// \throws std::invalid_argument unless there is one value for each abscissa
///   and both pass their checks.
template <std::floating_point Field>
void check_knots(
  const std::vector<Field>& abscissae,
  const std::vector<Field>& ordinates,
  const std::size_t required)
{
  if (abscissae.size() != ordinates.size())
  {
    throw std::invalid_argument(
      "Table: " + std::to_string(abscissae.size()) + " abscissae and " +
      std::to_string(ordinates.size()) + " ordinates");
  }
  check_abscissae(abscissae, required);
  check_values(ordinates);
}

} // namespace Interpolation
} // namespace Numerical

#endif // NUMERICAL_INTERPOLATION_KNOTS_H
