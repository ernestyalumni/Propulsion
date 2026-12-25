//------------------------------------------------------------------------------
/// \file ThrustWrench.h
/// \brief The direction of a gimbaled thrust, and its force and torque.
///
/// Derivation: documents/derivations/ThrustVectorControl.md, section 2. The
/// direction is that of Cosmos/VEHICLE_LIBRARY.md, "Gimbal"; Zipfel, section
/// 10.2.3.2, p. 426, has the same one with his eta for pitch and zeta for yaw.
///
/// Rust twin: cosmos_dynamics::gimbal, thrust_wrench.rs.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_GIMBAL_THRUST_WRENCH_H
#define DYNAMICS_GIMBAL_THRUST_WRENCH_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <type_traits>

namespace Dynamics
{
namespace Gimbal
{

/// The deflection of an engine from the body +x axis, rad: a right-handed turn
/// by pitch about +y, then by yaw about +z. Also the commanded deflection of an
/// actuator.
template <std::floating_point Field = double>
struct GimbalAngles
{
  Field pitch;
  Field yaw;

  /// The engine along the body axis.
  COSMOS_HOST_DEVICE static GimbalAngles zero()
  {
    return GimbalAngles {static_cast<Field>(0), static_cast<Field>(0)};
  }
};

/// A force, N, and its torque about a stated point, N m, in body components.
template <std::floating_point Field = double>
struct ThrustWrench
{
  Algebra::FixedSize::Vector3<Field> force;
  Algebra::FixedSize::Vector3<Field> torque;
};

/// d = R_z(yaw) R_y(pitch) x = (cos p cos y, cos p sin y, -sin p).
template <std::floating_point Field>
COSMOS_HOST_DEVICE Algebra::FixedSize::Vector3<Field> thrust_direction(
  const GimbalAngles<Field>& angles)
{
  const Field cosine_pitch {std::cos(angles.pitch)};
  return Algebra::FixedSize::Vector3<Field> {{
    cosine_pitch * std::cos(angles.yaw),
    cosine_pitch * std::sin(angles.yaw),
    -std::sin(angles.pitch)}};
}

/// The force of an engine with this thrust, N, at gimbal_point, and its torque
/// about reference. Both points are body positions, m, from the same origin. On
/// a flexible vehicle the angles are the gimbal angles plus the rotation of the
/// structure at the mount.
template <std::floating_point Field>
COSMOS_HOST_DEVICE ThrustWrench<Field> thrust_wrench(
  const Field thrust,
  const GimbalAngles<Field>& angles,
  const Algebra::FixedSize::Vector3<Field>& gimbal_point,
  const Algebra::FixedSize::Vector3<Field>& reference)
{
  const Algebra::FixedSize::Vector3<Field> force {
    Algebra::FixedSize::scale(thrust_direction(angles), thrust)};
  const Algebra::FixedSize::Vector3<Field> torque {Algebra::FixedSize::cross(
    Algebra::FixedSize::subtract(gimbal_point, reference), force)};
  return ThrustWrench<Field> {force, torque};
}

static_assert(std::is_trivially_copyable_v<GimbalAngles<double>>);
static_assert(std::is_aggregate_v<GimbalAngles<double>>);
static_assert(std::is_trivially_copyable_v<ThrustWrench<double>>);
static_assert(std::is_aggregate_v<ThrustWrench<double>>);

} // namespace Gimbal
} // namespace Dynamics

#endif // DYNAMICS_GIMBAL_THRUST_WRENCH_H
