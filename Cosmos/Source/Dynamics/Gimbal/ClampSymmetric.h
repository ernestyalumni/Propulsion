//------------------------------------------------------------------------------
/// \file ClampSymmetric.h
/// \brief A number limited to [-limit, limit]. Every angle, rate, torque and
///   acceleration limit of the gimbals and the attitude control is this clamp.
///
/// Derivation: documents/derivations/ThrustVectorControl.md, section 3.2.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_GIMBAL_CLAMP_SYMMETRIC_H
#define DYNAMICS_GIMBAL_CLAMP_SYMMETRIC_H

#include "Utilities/HostDevice.h"

#include <concepts>

namespace Dynamics
{
namespace Gimbal
{

/// The value, or exactly the nearer limit when it lies outside, for limit >= 0.
/// The comparisons are false for NaN, so NaN stays NaN and is not hidden as a
/// limit.
template <std::floating_point Field>
COSMOS_HOST_DEVICE Field clamp_symmetric(const Field value, const Field limit)
{
  const Field raised {-limit > value ? -limit : value};
  return limit < raised ? limit : raised;
}

} // namespace Gimbal
} // namespace Dynamics

#endif // DYNAMICS_GIMBAL_CLAMP_SYMMETRIC_H
