//------------------------------------------------------------------------------
/// \file EigenaxisSlew.h
/// \brief A turn from one attitude at rest to another, about one axis.
///
/// Derivation: documents/derivations/AscentGuidance.md, section 10. The angle
/// speeds up with the largest angular acceleration, coasts at the largest rate
/// and slows down again, the quickest profile inside both limits. Compare Wie
/// section 7.3.4, p. 435, where feedback produces the same three phases.
///
/// Rust twin: cosmos_flight::guidance::ascent, eigenaxis_slew.rs.
//------------------------------------------------------------------------------
#ifndef FLIGHT_GUIDANCE_ASCENT_EIGENAXIS_SLEW_H
#define FLIGHT_GUIDANCE_ASCENT_EIGENAXIS_SLEW_H

#include "Algebra/FixedSize/FixedSize.h"
#include "Dynamics/AttitudeControl/AttitudeError.h"
#include "Flight/Guidance/Ascent/Common.h"
#include "Utilities/HostDevice.h"
#include "Utilities/MachineEpsilon.h"

#include <cmath>
#include <concepts>
#include <stdexcept>
#include <type_traits>

namespace Flight
{
namespace Guidance
{
namespace Ascent
{

/// Attitudes count as equal when the sine of half the angle between them is not
/// above this many machine epsilons, the rounding of the product of two unit
/// quaternions. Chosen, not physics.
inline constexpr double EQUAL_ATTITUDE_TOLERANCE_IN_EPSILONS {8.0};

/// The quickest turn about the eigenaxis with a limited rate and a limited
/// angular acceleration: speed up, coast, slow down, Eqs. (10.1) and (10.2).
///
/// It serves the flip after staging and the flip before landing. The limits are
/// those of the vehicle about the axis of this turn.
template <std::floating_point Field = double>
struct EigenaxisSlew
{
  Field start_time; ///< s
  /// Body to inertial, at the start and at the end.
  Algebra::FixedSize::Quaternion<Field> from;
  Algebra::FixedSize::Quaternion<Field> to;
  /// The axis of the turn, a unit vector with the same components in the body
  /// at the start, during the turn and at the end.
  Algebra::FixedSize::Vector3<Field> axis;
  Field angle; ///< rad, not negative
  Field angular_acceleration; ///< rad/s^2, held during both ramps
  Field ramp_duration; ///< s, of each ramp
  Field duration; ///< s, of the whole turn

  /// The short way round. The attitudes are quaternions of any length but zero,
  /// body to inertial, `start_time` in s, `largest_rate` in rad/s and
  /// `largest_acceleration` in rad/s^2. At exactly half a turn both ways are
  /// equally long; use `about` to choose. Host only.
  /// \throws std::invalid_argument for a zero quaternion, a start time that is
  ///   not finite, or a limit that is not positive.
  static EigenaxisSlew create(
    const Field start_time,
    const Algebra::FixedSize::Quaternion<Field>& from,
    const Algebra::FixedSize::Quaternion<Field>& to,
    const Field largest_rate,
    const Field largest_acceleration)
  {
    const Algebra::FixedSize::Quaternion<Field> turn {
      turn_between(from, to)};
    return along(
      start_time,
      from,
      to,
      turn,
      turn[0] < static_cast<Field>(0) ?
        -static_cast<Field>(1) : static_cast<Field>(1),
      largest_rate,
      largest_acceleration);
  }

  /// The way round that turns about an axis with a component along `body_axis`,
  /// even if it is the long one: for a flip near half a turn that must go in a
  /// given direction. A turn about an axis perpendicular to `body_axis` goes
  /// the short way, and so does one between attitudes that are equal but for
  /// rounding, which would otherwise go all the way round. Host only.
  /// \throws std::invalid_argument as create, and for an axis that is not
  ///   finite.
  static EigenaxisSlew about(
    const Field start_time,
    const Algebra::FixedSize::Quaternion<Field>& from,
    const Algebra::FixedSize::Quaternion<Field>& to,
    const Algebra::FixedSize::Vector3<Field>& body_axis,
    const Field largest_rate,
    const Field largest_acceleration)
  {
    const Algebra::FixedSize::Quaternion<Field> turn {
      turn_between(from, to)};
    const Algebra::FixedSize::Vector3<Field> vector {{
      turn[1], turn[2], turn[3]}};
    const Field component {Algebra::FixedSize::dot(vector, body_axis)};
    if (!std::isfinite(component))
    {
      throw std::invalid_argument("body_axis");
    }
    const Field rounding {
      static_cast<Field>(EQUAL_ATTITUDE_TOLERANCE_IN_EPSILONS) *
        Utilities::MACHINE_EPSILON<Field>};
    const Field deciding {
      component == static_cast<Field>(0) ||
          Algebra::FixedSize::norm(vector) <= rounding ?
        turn[0] : component};
    return along(
      start_time,
      from,
      to,
      turn,
      deciding < static_cast<Field>(0) ?
        -static_cast<Field>(1) : static_cast<Field>(1),
      largest_rate,
      largest_acceleration);
  }

  /// The attitude, angular velocity and angular acceleration to follow at a
  /// time in s. Before the start and after the end it holds the attitudes
  /// there.
  COSMOS_HOST_DEVICE Dynamics::AttitudeControl::AttitudeCommand<Field> command(
    const Field time) const
  {
    using namespace Algebra::FixedSize;
    using Command = Dynamics::AttitudeControl::AttitudeCommand<Field>;

    const Field zero {static_cast<Field>(0)};
    const Field half {static_cast<Field>(0.5)};
    const Field elapsed {time - start_time};
    const Field left {duration - elapsed};
    if (!(elapsed > zero))
    {
      return Command::hold(from);
    }
    if (!(left > zero))
    {
      return Command::hold(to);
    }
    // While it coasts:
    Field turned {
      angular_acceleration * ramp_duration * (elapsed - half * ramp_duration)};
    Field rate {angular_acceleration * ramp_duration};
    Field second {zero};
    if (elapsed < ramp_duration)
    {
      turned = half * angular_acceleration * elapsed * elapsed;
      rate = angular_acceleration * elapsed;
      second = angular_acceleration;
    }
    else if (left < ramp_duration)
    {
      turned = angle - half * angular_acceleration * left * left;
      rate = angular_acceleration * left;
      second = -angular_acceleration;
    }
    return Command {
      normalized_quaternion(
        hamilton_product(from, quaternion_from_axis_angle(axis, turned))),
      scale(axis, rate),
      scale(axis, second)};
  }

  private:

    /// from* to, the rotation from the end to the start frame.
    static Algebra::FixedSize::Quaternion<Field> turn_between(
      const Algebra::FixedSize::Quaternion<Field>& from,
      const Algebra::FixedSize::Quaternion<Field>& to)
    {
      using namespace Algebra::FixedSize;
      const Field from_size {quaternion_norm(from)};
      const Field to_size {quaternion_norm(to)};
      if (!(from_size > static_cast<Field>(0)) || !std::isfinite(from_size))
      {
        throw std::invalid_argument("from");
      }
      if (!(to_size > static_cast<Field>(0)) || !std::isfinite(to_size))
      {
        throw std::invalid_argument("to");
      }
      return hamilton_product(
        conjugate(normalized_quaternion(from)), normalized_quaternion(to));
    }

    static EigenaxisSlew along(
      const Field start_time,
      const Algebra::FixedSize::Quaternion<Field>& from,
      const Algebra::FixedSize::Quaternion<Field>& to,
      const Algebra::FixedSize::Quaternion<Field>& turn,
      const Field sign,
      const Field largest_rate,
      const Field largest_acceleration)
    {
      using namespace Algebra::FixedSize;
      if (!std::isfinite(start_time))
      {
        throw std::invalid_argument("start_time");
      }
      Details::checked_positive(largest_rate, "largest_rate");
      Details::checked_positive(largest_acceleration, "largest_acceleration");

      const Field zero {static_cast<Field>(0)};
      const Field one {static_cast<Field>(1)};
      const Field two {static_cast<Field>(2)};
      const Vector3<Field> vector {{
        sign * turn[1], sign * turn[2], sign * turn[3]}};
      const Field sine {norm(vector)};
      const Field angle {two * std::atan2(sine, sign * turn[0])};
      const Field ramp_to_full_rate {largest_rate / largest_acceleration};
      const bool coasts {angle >= largest_rate * ramp_to_full_rate};
      const Field ramp {
        coasts ? ramp_to_full_rate : std::sqrt(angle / largest_acceleration)};
      return EigenaxisSlew {
        start_time,
        normalized_quaternion(from),
        normalized_quaternion(to),
        // Without a turn there is no axis, and none is needed.
        sine > zero ?
          scale(vector, one / sine) : Vector3<Field> {{one, zero, zero}},
        angle,
        largest_acceleration,
        ramp,
        coasts ? angle / largest_rate + ramp_to_full_rate : two * ramp};
    }
};

static_assert(std::is_trivially_copyable_v<EigenaxisSlew<double>>);
static_assert(std::is_aggregate_v<EigenaxisSlew<double>>);

} // namespace Ascent
} // namespace Guidance
} // namespace Flight

#endif // FLIGHT_GUIDANCE_ASCENT_EIGENAXIS_SLEW_H
