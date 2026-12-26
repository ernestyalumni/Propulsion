//------------------------------------------------------------------------------
/// \file Bessel.h
/// \brief Bessel functions of integer order and the points where they are
///   stationary, which are the transverse wavenumbers of a round chamber.
///
/// Derivation: documents/derivations/CombustionStability.md, sections 2.2 and
/// 2.3. Rust twin:
/// cosmos_propulsion::liquid_engine::combustion_stability::bessel.
///
/// J_m is the mean of cos(m t - x sin t) over a turn. The integrand is periodic
/// and analytic, so equally spaced points converge faster than any power of
/// their number.
//------------------------------------------------------------------------------
#ifndef PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_BESSEL_H
#define PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_BESSEL_H

#include "Numerical/RootFinding/BracketedRoot.h"
#include "Propulsion/LiquidRocketEngine/ThrustChamber/Validation.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>

namespace Propulsion
{
namespace LiquidRocketEngine
{
namespace CombustionStability
{

using ThrustChamber::require;
using ThrustChamber::require_positive;

/// Nodal lines of a mode beyond this mean a wrong argument. An estimate.
inline constexpr std::size_t maximum_order {100};

/// Beyond this argument the functions return a NaN, because the number of
/// points grows with it. No accepted mode needs it: the last root is 461. An
/// estimate.
inline constexpr double maximum_bessel_argument {1.0e6};

namespace Detail
{

/// Brent's method needs a dozen; more would be a defect.
inline constexpr int bessel_root_iterations {100};

/// N = m + ceil(1.5 |x|) + 30, so that the first neglected term J_{N - m}(x) is
/// below 1e-19.
template <std::floating_point Field>
std::size_t trapezoidal_points(const std::size_t order, const Field argument)
{
  return order + 30 + static_cast<std::size_t>(
    std::ceil(static_cast<Field>(1.5) * std::abs(argument)));
}

/// 2 pi (m j mod N) / N, reduced as an integer so that the angle stays exact.
template <std::floating_point Field>
Field turned_angle(
  const std::size_t multiple,
  const std::size_t index,
  const std::size_t points)
{
  return static_cast<Field>(2) * std::numbers::pi_v<Field> *
    static_cast<Field>((multiple * index) % points) /
    static_cast<Field>(points);
}

template <std::floating_point Field>
bool within_bessel_range(const Field argument)
{
  return std::abs(argument) <= static_cast<Field>(maximum_bessel_argument);
}

} // namespace Detail

/// J_m(x). Not a number for an argument beyond `maximum_bessel_argument`.
template <std::floating_point Field>
Field bessel_j(const std::size_t order, const Field argument)
{
  if (!Detail::within_bessel_range(argument))
  {
    return std::numeric_limits<Field>::quiet_NaN();
  }
  const std::size_t points {Detail::trapezoidal_points(order, argument)};
  Field sum {static_cast<Field>(0)};
  for (std::size_t j {0}; j < points; ++j)
  {
    const Field angle {Detail::turned_angle<Field>(1, j, points)};
    sum += std::cos(Detail::turned_angle<Field>(order, j, points) -
      argument * std::sin(angle));
  }
  return sum / static_cast<Field>(points);
}

/// J_m'(x).
template <std::floating_point Field>
Field bessel_j_derivative(const std::size_t order, const Field argument)
{
  if (!Detail::within_bessel_range(argument))
  {
    return std::numeric_limits<Field>::quiet_NaN();
  }
  const std::size_t points {Detail::trapezoidal_points(order, argument)};
  Field sum {static_cast<Field>(0)};
  for (std::size_t j {0}; j < points; ++j)
  {
    const Field sine {std::sin(Detail::turned_angle<Field>(1, j, points))};
    sum += sine * std::sin(
      Detail::turned_angle<Field>(order, j, points) - argument * sine);
  }
  return sum / static_cast<Field>(points);
}

/// The root of J_m' with `nodal_circles` zeros of J_m between it and the axis:
/// zero for m = 0 without a circle, where the pressure is uniform. Throws
/// std::invalid_argument if either number exceeds `maximum_order`.
///
/// Neighbouring roots lie more than 2.69 apart (section 2.3), so a scan with
/// step 1 meets each of them alone.
template <std::floating_point Field = double>
Field stationary_point(
  const std::size_t order,
  const std::size_t nodal_circles)
{
  require(
    order <= maximum_order && nodal_circles <= maximum_order,
    "a mode has at most 100 nodal diameters and 100 nodal circles");
  const Field zero {static_cast<Field>(0)};
  const Field one {static_cast<Field>(1)};
  if (order == 0 && nodal_circles == 0)
  {
    return zero;
  }
  // J_0' starts out negative, every other J_m' positive.
  std::size_t roots_to_pass {order == 0 ? nodal_circles - 1 : nodal_circles};
  Field lower {order == 0 ? one : static_cast<Field>(order)};
  bool positive {bessel_j_derivative(order, lower) > zero};
  while (true)
  {
    const Field upper {lower + one};
    const bool positive_after {bessel_j_derivative(order, upper) > zero};
    if (positive_after != positive)
    {
      if (roots_to_pass == 0)
      {
        return Numerical::RootFinding::brent_root(
          [order](const Field x) { return bessel_j_derivative(order, x); },
          lower,
          upper,
          static_cast<Field>(0),
          Detail::bessel_root_iterations);
      }
      --roots_to_pass;
    }
    lower = upper;
    positive = positive_after;
  }
}

} // namespace CombustionStability
} // namespace LiquidRocketEngine
} // namespace Propulsion

#endif // PROPULSION_LIQUID_ROCKET_ENGINE_COMBUSTION_STABILITY_BESSEL_H
