//------------------------------------------------------------------------------
/// \file Steering.h
/// \brief From a direction of thrust to an attitude command, and the direction
///   whose tangent is linear in time.
///
/// Derivation: documents/derivations/AscentGuidance.md, sections 4 and 8. With
/// n the normal of the plane of flight, up x downrange, and u the direction,
///
///   x = u,  z = n x u / |n x u|,  y = z x x,
///   omega_y = -u'.z,  omega_z = u'.y,  omega_x = omega_y (x.n) / (y.n).
///
/// Rust twin: cosmos_flight::guidance::ascent, steering.rs.
//------------------------------------------------------------------------------
#ifndef FLIGHT_GUIDANCE_ASCENT_STEERING_H
#define FLIGHT_GUIDANCE_ASCENT_STEERING_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Dynamics/AttitudeControl/AttitudeError.h"
#include "Flight/Guidance/AttitudeReference.h"
#include "Utilities/HostDevice.h"
#include "Utilities/MachineEpsilon.h"

#include <concepts>
#include <type_traits>

namespace Flight
{
namespace Guidance
{
namespace Ascent
{

/// The attitude with the nose along `direction` and the plane of symmetry in
/// the plane of flight, Eq. (4.1): the heat shield faces downrange on the pad
/// and the ground in horizontal flight.
///
/// `direction` is a unit vector, `direction_rate` its time derivative in 1/s,
/// both in inertial components. `plane_normal` is the unit vector up x
/// downrange, for an orbit the direction of the angular momentum. It counts as
/// fixed, so the angular velocity is that of Eqs. (4.2) and (4.3). The angular
/// acceleration of the command is zero.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Dynamics::AttitudeControl::AttitudeCommand<Field>
  attitude_along(
    const Algebra::FixedSize::Vector3<Field>& direction,
    const Algebra::FixedSize::Vector3<Field>& direction_rate,
    const Algebra::FixedSize::Vector3<Field>& plane_normal)
{
  using namespace Algebra::FixedSize;

  const Quaternion<Field> quaternion {
    attitude_from_nose(direction, cross(plane_normal, direction))};
  const Matrix3<Field> axes {transpose(rotation_matrix(quaternion))};
  const Vector3<Field> x {axes[0]};
  const Vector3<Field> y {axes[1]};
  const Vector3<Field> z {axes[2]};
  const Field pitch {-dot(direction_rate, z)};
  const Field yaw {dot(direction_rate, y)};
  // y is -n for a direction in the plane, and perpendicular to n for one along
  // n, where the plane no longer tells the roll angle.
  const Field along {dot(y, plane_normal)};
  const Field roll {
    along * along > Utilities::MACHINE_EPSILON<Field> ?
      pitch * dot(x, plane_normal) / along : static_cast<Field>(0)};
  return Dynamics::AttitudeControl::AttitudeCommand<Field> {
    quaternion,
    Vector3<Field> {{roll, pitch, yaw}},
    zero_vector<Field>()};
}

/// A direction and its time derivative, 1/s, inertial components.
template <std::floating_point Field = double>
struct DirectionAndRate
{
  Algebra::FixedSize::Vector3<Field> direction;
  Algebra::FixedSize::Vector3<Field> rate;
};

/// A direction of thrust along `vector + slope (t - reference_time)`, Eq.
/// (8.2).
///
/// The tangent of its angle above a fixed horizontal is a linear function of
/// time when the slope has no component along that horizontal. That is the best
/// direction in vacuum and uniform gravity when the place of the cut-off along
/// the orbit is free.
template <std::floating_point Field = double>
struct LinearTangent
{
  /// The direction at the reference time, a unit vector, inertial components.
  Algebra::FixedSize::Vector3<Field> vector;
  Algebra::FixedSize::Vector3<Field> slope; ///< 1/s
  Field reference_time; ///< s

  /// The same directions, described from another reference time in s, Eq.
  /// (9.8). At the instant at which `vector + slope (t - reference_time)`
  /// passes through zero and has no direction, `vector` stands for it.
  COSMOS_HOST_DEVICE LinearTangent referred_to(const Field time) const
  {
    using namespace Algebra::FixedSize;
    const Vector3<Field> moved {
      add_scaled(vector, time - reference_time, slope)};
    const Field size {norm(moved)};
    if (!(size > static_cast<Field>(0)))
    {
      return LinearTangent {vector, zero_vector<Field>(), time};
    }
    const Field inverse {static_cast<Field>(1) / size};
    return LinearTangent {scale(moved, inverse), scale(slope, inverse), time};
  }

  /// The unit vector along which to thrust at a time in s.
  COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> direction(
    const Field time) const
  {
    return referred_to(time).vector;
  }

  /// The same with its time derivative in 1/s.
  COSMOS_HOST_DEVICE DirectionAndRate<Field> direction_and_rate(
    const Field time) const
  {
    using namespace Algebra::FixedSize;
    const LinearTangent now {referred_to(time)};
    const Field along {dot(now.slope, now.vector)};
    return DirectionAndRate<Field> {
      now.vector, add_scaled(now.slope, -along, now.vector)};
  }
};

static_assert(std::is_trivially_copyable_v<DirectionAndRate<double>>);
static_assert(std::is_trivially_copyable_v<LinearTangent<double>>);

} // namespace Ascent
} // namespace Guidance
} // namespace Flight

#endif // FLIGHT_GUIDANCE_ASCENT_STEERING_H
