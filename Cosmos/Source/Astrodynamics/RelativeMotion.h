#ifndef ASTRODYNAMICS_RELATIVE_MOTION_H
#define ASTRODYNAMICS_RELATIVE_MOTION_H

#include "Algebra/Modules/Vectors/Vector3.h"

#include <cmath>
#include <stdexcept>

namespace Astrodynamics
{
namespace RelativeMotion
{

template <std::floating_point Field = double>
using Vector3 = Algebra::Modules::Vectors::Vector3<Field>;

/// Chief radial, in-track, and cross-track unit vectors.
/// The rows of the inertial-to-RIC matrix are these three vectors, in that
/// order. The basis is built from the chief. A basis built from the deputy
/// is a different frame.
template <std::floating_point Field>
struct RicBasis
{
  Vector3<Field> radial;
  Vector3<Field> intrack;
  Vector3<Field> crosstrack;
};

template <std::floating_point Field>
struct RelativeState
{
  Vector3<Field> position;
  Vector3<Field> velocity;
};

/// Cartesian Clohessy–Wiltshire state. x is radial, y is in-track, z is
/// cross-track. Rates are the derivatives in the chief frame.
template <std::floating_point Field>
struct CwState
{
  Field radial {0};
  Field intrack {0};
  Field crosstrack {0};
  Field radial_rate {0};
  Field intrack_rate {0};
  Field crosstrack_rate {0};
};

template <std::floating_point Field>
Vector3<Field> cross(const Vector3<Field>& a, const Vector3<Field>& b)
{
  return Vector3<Field>{
    a.y() * b.z() - a.z() * b.y(),
    a.z() * b.x() - a.x() * b.z(),
    a.x() * b.y() - a.y() * b.x()};
}

template <std::floating_point Field>
RicBasis<Field> ric_basis(
  const Vector3<Field>& position,
  const Vector3<Field>& velocity)
{
  const Field radius {position.norm()};
  if (!(radius > static_cast<Field>(0)))
  {
    throw std::invalid_argument("chief position is singular");
  }
  const Vector3<Field> angular {cross(position, velocity)};
  const Field angular_norm {angular.norm()};
  if (!(angular_norm > static_cast<Field>(0)))
  {
    throw std::invalid_argument("chief angular momentum is singular");
  }
  const Vector3<Field> radial {position / radius};
  const Vector3<Field> crosstrack {angular / angular_norm};
  return RicBasis<Field>{radial, cross(crosstrack, radial), crosstrack};
}

template <std::floating_point Field>
Vector3<Field> inertial_to_ric(
  const RicBasis<Field>& basis,
  const Vector3<Field>& inertial)
{
  return Vector3<Field>{
    basis.radial.dot(inertial),
    basis.intrack.dot(inertial),
    basis.crosstrack.dot(inertial)};
}

template <std::floating_point Field>
Vector3<Field> ric_to_inertial(
  const RicBasis<Field>& basis,
  const Vector3<Field>& ric)
{
  return basis.radial * ric.x() + basis.intrack * ric.y() + basis.crosstrack * ric.z();
}

/// Deputy offset in the chief frame. `cross_track_rate` is the chief-frame
/// angular rate about the cross-track axis, in rad/s. For the Clohessy–Wiltshire
/// map that rate is the mean motion, not h/r^2.
template <std::floating_point Field>
RelativeState<Field> relative_state(
  const Vector3<Field>& chief_position,
  const Vector3<Field>& chief_velocity,
  const Vector3<Field>& deputy_position,
  const Vector3<Field>& deputy_velocity,
  const Field cross_track_rate)
{
  if (!std::isfinite(cross_track_rate))
  {
    throw std::invalid_argument("chief frame rate");
  }
  const RicBasis<Field> basis {ric_basis(chief_position, chief_velocity)};
  const Vector3<Field> offset {
    inertial_to_ric(basis, deputy_position - chief_position)};
  const Vector3<Field> velocity_offset {
    inertial_to_ric(basis, deputy_velocity - chief_velocity)};
  // omega x rho in RIC coordinates, with omega = (0, 0, rate).
  const Vector3<Field> transport {
    -cross_track_rate * offset.y(),
    cross_track_rate * offset.x(),
    static_cast<Field>(0)};
  return RelativeState<Field>{offset, velocity_offset - transport};
}

template <std::floating_point Field>
Vector3<Field> deputy_position(
  const Vector3<Field>& chief_position,
  const Vector3<Field>& chief_velocity,
  const Vector3<Field>& relative_position)
{
  return chief_position + ric_to_inertial(
    ric_basis(chief_position, chief_velocity), relative_position);
}

/// Mean motion sqrt(mu/a^3). Semimajor axis and mu use the same length unit.
template <std::floating_point Field>
Field mean_motion(const Field gravitational_parameter, const Field semimajor_axis)
{
  if (!(gravitational_parameter > static_cast<Field>(0))
      || !(semimajor_axis > static_cast<Field>(0)))
  {
    throw std::invalid_argument("mean motion");
  }
  const Field cube {semimajor_axis * semimajor_axis * semimajor_axis};
  return std::sqrt(gravitational_parameter / cube);
}

/// Linear Clohessy–Wiltshire map for a circular chief. `mean_motion` is n.
template <std::floating_point Field>
CwState<Field> clohessy_wiltshire(
  const CwState<Field>& initial,
  const Field mean_motion,
  const Field seconds)
{
  if (!(mean_motion > static_cast<Field>(0)) || !std::isfinite(seconds))
  {
    throw std::invalid_argument("Clohessy-Wiltshire");
  }
  const Field nt {mean_motion * seconds};
  const Field sine {std::sin(nt)};
  const Field cosine {std::cos(nt)};
  const Field inverse_n {static_cast<Field>(1) / mean_motion};
  const Field x {initial.radial};
  const Field y {initial.intrack};
  const Field z {initial.crosstrack};
  const Field xd {initial.radial_rate};
  const Field yd {initial.intrack_rate};
  const Field zd {initial.crosstrack_rate};
  CwState<Field> next {};
  next.radial = (static_cast<Field>(4) - static_cast<Field>(3) * cosine) * x
    + sine * inverse_n * xd
    + static_cast<Field>(2) * (static_cast<Field>(1) - cosine) * inverse_n * yd;
  next.intrack = static_cast<Field>(6) * (sine - nt) * x
    + y
    + static_cast<Field>(2) * (cosine - static_cast<Field>(1)) * inverse_n * xd
    + (static_cast<Field>(4) * sine - static_cast<Field>(3) * nt) * inverse_n * yd;
  next.crosstrack = cosine * z + sine * inverse_n * zd;
  next.radial_rate = static_cast<Field>(3) * mean_motion * sine * x
    + cosine * xd
    + static_cast<Field>(2) * sine * yd;
  next.intrack_rate = static_cast<Field>(6) * mean_motion * (cosine - static_cast<Field>(1)) * x
    - static_cast<Field>(2) * sine * xd
    + (static_cast<Field>(4) * cosine - static_cast<Field>(3)) * yd;
  next.crosstrack_rate = -mean_motion * sine * z + cosine * zd;
  return next;
}

} // namespace RelativeMotion
} // namespace Astrodynamics

#endif
