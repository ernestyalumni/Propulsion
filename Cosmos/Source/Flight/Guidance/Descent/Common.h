//------------------------------------------------------------------------------
/// \file Common.h
/// \brief What the descent laws share: two comparisons that behave like those
///   of the Rust twin, a few operations on vectors, and the checks of the
///   settings.
///
/// Rust twin: cosmos_flight::guidance::descent, mod.rs.
//------------------------------------------------------------------------------
#ifndef FLIGHT_GUIDANCE_DESCENT_COMMON_H
#define FLIGHT_GUIDANCE_DESCENT_COMMON_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <stdexcept>

namespace Flight
{
namespace Guidance
{
namespace Descent
{
namespace Details
{

/// The larger of two numbers. A first argument that is not a number stays; a
/// second one is dropped.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field larger(const Field a, const Field b)
{
  return b > a ? b : a;
}

/// The smaller of two numbers. A first argument that is not a number stays; a
/// second one is dropped.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field smaller(const Field a, const Field b)
{
  return b < a ? b : a;
}

/// The part of a vector at right angles to the unit vector `up`.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> horizontal_part(
  const Algebra::FixedSize::Vector3<Field>& vector,
  const Algebra::FixedSize::Vector3<Field>& up)
{
  using namespace Algebra::FixedSize;
  return add_scaled(vector, -dot(vector, up), up);
}

/// The vector, shortened to `length` when it is longer.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> no_longer(
  const Algebra::FixedSize::Vector3<Field>& vector,
  const Field length)
{
  const Field size {Algebra::FixedSize::norm(vector)};
  return size > length ?
    Algebra::FixedSize::scale(vector, length / size) : vector;
}

/// The direction of the nose, a unit vector in inertial components.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> nose_of(
  const Algebra::FixedSize::Quaternion<Field>& quaternion)
{
  using namespace Algebra::FixedSize;
  const Field zero {static_cast<Field>(0)};
  return matrix_vector_product(
    rotation_matrix(quaternion),
    Vector3<Field> {{static_cast<Field>(1), zero, zero}});
}

/// Host only.
/// \throws std::invalid_argument unless value is above zero and finite.
template <std::floating_point Field>
Field checked_positive(const Field value, const char* const name)
{
  if (!(value > static_cast<Field>(0)) || !std::isfinite(value))
  {
    throw std::invalid_argument(name);
  }
  return value;
}

/// Host only.
/// \throws std::invalid_argument unless value is zero or more and finite.
template <std::floating_point Field>
Field checked_not_negative(const Field value, const char* const name)
{
  if (!(value >= static_cast<Field>(0)) || !std::isfinite(value))
  {
    throw std::invalid_argument(name);
  }
  return value;
}

/// Host only.
/// \throws std::invalid_argument unless low <= value <= high.
template <std::floating_point Field>
Field checked_within(
  const Field value,
  const Field low,
  const Field high,
  const char* const name)
{
  if (!(value >= low && value <= high))
  {
    throw std::invalid_argument(name);
  }
  return value;
}

} // namespace Details
} // namespace Descent
} // namespace Guidance
} // namespace Flight

#endif // FLIGHT_GUIDANCE_DESCENT_COMMON_H
