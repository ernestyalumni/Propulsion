//------------------------------------------------------------------------------
/// \file NavigationState.h
/// \brief What guidance knows about the vehicle at one instant.
///
/// The simulation fills it from the true state, with or without navigation
/// errors; a guidance law cannot tell the difference.
///
/// Rust twin: cosmos_flight::guidance::navigation_state.
//------------------------------------------------------------------------------
#ifndef FLIGHT_GUIDANCE_NAVIGATION_STATE_H
#define FLIGHT_GUIDANCE_NAVIGATION_STATE_H

#include "Algebra/FixedSize/FixedSize.h"

#include <concepts>

namespace Flight
{
namespace Guidance
{

template <std::floating_point Field = double>
struct NavigationState
{
  Field time; ///< s, since the start of the mission
  /// m, of the centre of mass, inertial components
  Algebra::FixedSize::Vector3<Field> position;
  /// m/s, of the centre of mass, inertial components
  Algebra::FixedSize::Vector3<Field> velocity;
  /// m/s, of the vehicle relative to the air, inertial components
  Algebra::FixedSize::Vector3<Field> air_relative_velocity;
  Algebra::FixedSize::Quaternion<Field> quaternion; ///< body to inertial
  /// rad/s, body components
  Algebra::FixedSize::Vector3<Field> angular_velocity;
  Field mass; ///< kg
  Field altitude; ///< m, above the ellipsoid
  Field ambient_pressure; ///< Pa, absolute
  Field dynamic_pressure; ///< Pa
  Field mach;
};

} // namespace Guidance
} // namespace Flight

#endif // FLIGHT_GUIDANCE_NAVIGATION_STATE_H
