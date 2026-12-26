//------------------------------------------------------------------------------
/// \file Common.h
/// \brief What the ascent laws share: two comparisons that behave like those of
///   the Rust twin, a bound on the length of a vector, and the checks of the
///   settings.
///
/// Rust twin: cosmos_flight::guidance::ascent, mod.rs.
//------------------------------------------------------------------------------
#ifndef FLIGHT_GUIDANCE_ASCENT_COMMON_H
#define FLIGHT_GUIDANCE_ASCENT_COMMON_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <stdexcept>

namespace Flight
{
namespace Guidance
{
namespace Ascent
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

/// The vector, or the one of the length `largest` along it if it is longer.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> shortened(
  const Algebra::FixedSize::Vector3<Field>& vector,
  const Field largest)
{
  const Field size {Algebra::FixedSize::norm(vector)};
  if (size > largest)
  {
    return Algebra::FixedSize::scale(vector, largest / size);
  }
  return vector;
}

/// Host only.
/// \throws std::invalid_argument unless value is positive and finite.
template <std::floating_point Field>
Field checked_positive(const Field value, const char* const name)
{
  if (!(value > static_cast<Field>(0)) || !std::isfinite(value))
  {
    throw std::invalid_argument(name);
  }
  return value;
}

/// The unit vector along a vector of any length but zero. Host only.
/// \throws std::invalid_argument for a vector without a direction.
template <std::floating_point Field>
Algebra::FixedSize::Vector3<Field> checked_direction(
  const Algebra::FixedSize::Vector3<Field>& vector,
  const char* const name)
{
  const Field size {Algebra::FixedSize::norm(vector)};
  if (!(size > static_cast<Field>(0)) || !std::isfinite(size))
  {
    throw std::invalid_argument(name);
  }
  return Algebra::FixedSize::scale(vector, static_cast<Field>(1) / size);
}

} // namespace Details
} // namespace Ascent
} // namespace Guidance
} // namespace Flight

#endif // FLIGHT_GUIDANCE_ASCENT_COMMON_H
