//------------------------------------------------------------------------------
/// \file AttitudeReference.h
/// \brief The attitude that points the vehicle where a guidance law wants it.
///
/// Body axes of the contract (Cosmos/VEHICLE_LIBRARY.md): x to the nose, z to
/// the heat shield, y = z x x. Without sideslip, the velocity v relative to the
/// air is |v| (cos(alpha) x + sin(alpha) z), and the lift, perpendicular to v
/// and away from the heat shield, is along L = sin(alpha) x - cos(alpha) z. So
///
///   x = cos(alpha) v / |v| + sin(alpha) L,
///   z = sin(alpha) v / |v| - cos(alpha) L.
///
/// The bank angle turns L about v, from the vertical plane toward the right of
/// an observer who looks along v with the local vertical upward:
/// L = cos(bank) L0 + sin(bank) (v / |v|) x L0, with L0 the direction
/// perpendicular to v closest to up.
///
/// Rust twin: cosmos_flight::guidance::attitude_reference.
//------------------------------------------------------------------------------
#ifndef FLIGHT_GUIDANCE_ATTITUDE_REFERENCE_H
#define FLIGHT_GUIDANCE_ATTITUDE_REFERENCE_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <limits>

namespace Flight
{
namespace Guidance
{

/// Sine of the angle below which two directions count as parallel, in units of
/// the square root of the machine epsilon. A cross product or a projection of
/// two directions closer than that has lost half its digits. Chosen, not
/// physics.
inline constexpr double PARALLEL_TOLERANCE_IN_ROOT_EPSILONS {1.0};

/// The unit vector perpendicular to unit_axis that is closest to direction.
///
/// When direction is parallel to the axis, or zero, no perpendicular is closer
/// than another. The coordinate axis with the smallest component along unit_axis
/// then takes its place, so the result is a unit vector always.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> closest_perpendicular(
  const Algebra::FixedSize::Vector3<Field>& unit_axis,
  const Algebra::FixedSize::Vector3<Field>& direction)
{
  using namespace Algebra::FixedSize;

  constexpr Field one {static_cast<Field>(1)};
  constexpr Field epsilon {std::numeric_limits<Field>::epsilon()};
  constexpr Field parallel {
    static_cast<Field>(PARALLEL_TOLERANCE_IN_ROOT_EPSILONS)};

  Vector3<Field> part {
    add_scaled(direction, -dot(direction, unit_axis), unit_axis)};
  if (norm(part) > parallel * std::sqrt(epsilon) * norm(direction))
  {
    // Once more: the first projection leaves a part along the axis of the size
    // of rounding in direction, which matters when the part is small.
    part = add_scaled(part, -dot(part, unit_axis), unit_axis);
    return scale(part, one / norm(part));
  }

  int smallest {0};
  for (int i {1}; i < 3; ++i)
  {
    if (std::abs(unit_axis[i]) < std::abs(unit_axis[smallest]))
    {
      smallest = i;
    }
  }
  Vector3<Field> coordinate {zero_vector<Field>()};
  coordinate[smallest] = one;
  part = add_scaled(coordinate, -unit_axis[smallest], unit_axis);
  return scale(part, one / norm(part));
}

/// The quaternion whose body axes x and z are the given perpendicular unit
/// vectors, inertial components.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Quaternion<Field>
  attitude_from_nose_and_shield(
    const Algebra::FixedSize::Vector3<Field>& x,
    const Algebra::FixedSize::Vector3<Field>& z)
{
  using namespace Algebra::FixedSize;

  const Vector3<Field> y {cross(z, x)};
  Matrix3<Field> axes {zero_matrix<Field>()};
  for (int i {0}; i < 3; ++i)
  {
    axes[i][0] = x[i];
    axes[i][1] = y[i];
    axes[i][2] = z[i];
  }
  return quaternion_from_rotation_matrix(axes);
}

/// The attitude, body to inertial, with the nose along nose and the heat shield
/// as close to shield as that allows. Both are directions of any length in
/// inertial components; nose must not be zero.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Quaternion<Field> attitude_from_nose(
  const Algebra::FixedSize::Vector3<Field>& nose,
  const Algebra::FixedSize::Vector3<Field>& shield)
{
  using namespace Algebra::FixedSize;

  const Vector3<Field> x {scale(nose, static_cast<Field>(1) / norm(nose))};
  return attitude_from_nose_and_shield(x, closest_perpendicular(x, shield));
}

/// The attitude, body to inertial, that flies at an angle of attack and a bank
/// angle, both in rad, without sideslip. air_relative_velocity must not be zero;
/// up is the local vertical. In vertical flight the bank angle has no zero of
/// its own and counts from the substitute that closest_perpendicular chooses.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Quaternion<Field>
  attitude_from_wind_angles(
    const Algebra::FixedSize::Vector3<Field>& air_relative_velocity,
    const Algebra::FixedSize::Vector3<Field>& up,
    const Field angle_of_attack,
    const Field bank_angle)
{
  using namespace Algebra::FixedSize;

  const Vector3<Field> forward {scale(
    air_relative_velocity,
    static_cast<Field>(1) / norm(air_relative_velocity))};
  const Vector3<Field> lift_without_bank {closest_perpendicular(forward, up)};
  const Vector3<Field> right {cross(forward, lift_without_bank)};
  const Vector3<Field> lift {add_scaled(
    scale(lift_without_bank, std::cos(bank_angle)),
    std::sin(bank_angle),
    right)};

  const Field sine {std::sin(angle_of_attack)};
  const Field cosine {std::cos(angle_of_attack)};
  return attitude_from_nose_and_shield(
    add_scaled(scale(forward, cosine), sine, lift),
    add_scaled(scale(forward, sine), -cosine, lift));
}

/// The bank angle in rad, in (-pi, pi], of an attitude: the inverse of
/// attitude_from_wind_angles when there is no sideslip. With sideslip it is that
/// of the lift direction in the plane of symmetry.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field bank_angle(
  const Algebra::FixedSize::Quaternion<Field>& quaternion,
  const Algebra::FixedSize::Vector3<Field>& air_relative_velocity,
  const Algebra::FixedSize::Vector3<Field>& up)
{
  using namespace Algebra::FixedSize;

  const Vector3<Field> forward {scale(
    air_relative_velocity,
    static_cast<Field>(1) / norm(air_relative_velocity))};
  const Matrix3<Field> r {rotation_matrix(quaternion)};
  const Vector3<Field> body {transpose_vector_product(r, forward)};
  // L = sin(alpha) x - cos(alpha) z, with (cos, sin) proportional to (u, w).
  const Vector3<Field> lift {matrix_vector_product(
    r,
    Vector3<Field> {{body[2], static_cast<Field>(0), -body[0]}})};
  const Vector3<Field> lift_without_bank {closest_perpendicular(forward, up)};
  const Vector3<Field> right {cross(forward, lift_without_bank)};
  return std::atan2(dot(lift, right), dot(lift, lift_without_bank));
}

} // namespace Guidance
} // namespace Flight

#endif // FLIGHT_GUIDANCE_ATTITUDE_REFERENCE_H
