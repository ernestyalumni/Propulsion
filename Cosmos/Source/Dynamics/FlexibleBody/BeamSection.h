//------------------------------------------------------------------------------
/// \file BeamSection.h
/// \brief One cross-section of a slender vehicle, and the points that ride on
///   it: rings of structure, slosh masses, engines, fins, sensors.
///
/// Derivation: documents/derivations/FlexibleBodySixDegreesOfFreedom.md,
/// section 10. A section moves by (u, v, w) and turns by (torsion, -w', v'), so
/// a point at (y, z) from the axis is displaced by
///
///   (u - y v' - z w',  v - z torsion,  w + y torsion).                 (30)
///
/// Rust twin: cosmos_dynamics::flexible_body::beam_section.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_FLEXIBLE_BODY_BEAM_SECTION_H
#define DYNAMICS_FLEXIBLE_BODY_BEAM_SECTION_H

#include "Dynamics/FlexibleBody/FlexibleBodyError.h"
#include "Dynamics/FlexibleBody/Particle.h"

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <type_traits>

namespace Dynamics
{
namespace FlexibleBody
{

/// Entry i of each array belongs to generalized coordinate i and is per unit
/// eta_i. A bending mode in the pitch plane has only lateral_z and slope_z, one
/// in the yaw plane only lateral_y and slope_y.
template <std::floating_point Field, int N>
requires (N >= 1)
struct BeamSection
{
  /// x, m from O toward the nose.
  Field station;
  /// u_i, m/[eta_i].
  Field axial[N];
  /// v_i, m/[eta_i].
  Field lateral_y[N];
  /// w_i, m/[eta_i].
  Field lateral_z[N];
  /// dv_i/dx, 1/[eta_i].
  Field slope_y[N];
  /// dw_i/dx, 1/[eta_i].
  Field slope_z[N];
  /// Rotation about x, rad/[eta_i].
  Field torsion[N];

  /// A section that no shape moves.
  COSMOS_HOST_DEVICE static BeamSection undeformed(const Field station)
  {
    const Field zero {static_cast<Field>(0)};
    BeamSection section;
    section.station = station;
    for (int i {0}; i < N; ++i)
    {
      section.axial[i] = zero;
      section.lateral_y[i] = zero;
      section.lateral_z[i] = zero;
      section.slope_y[i] = zero;
      section.slope_z[i] = zero;
      section.torsion[i] = zero;
    }
    return section;
  }

  /// The point of the section at (y, z) from the axis, equation (30).
  COSMOS_HOST_DEVICE BodyPoint<Field, N> point(
    const Field y,
    const Field z) const
  {
    BodyPoint<Field, N> result;
    result.position = Vector3<Field> {{station, y, z}};
    for (int i {0}; i < N; ++i)
    {
      result.mode_shapes[i] = Vector3<Field> {{
        axial[i] - y * slope_y[i] - z * slope_z[i],
        lateral_y[i] - z * torsion[i],
        lateral_z[i] + y * torsion[i]}};
    }
    return result;
  }

  /// COUNT equal particles on a circle of radius sqrt(2) radius_of_gyration,
  /// particle j at the angle 2 pi j / COUNT from +y toward +z. They have the
  /// mass, the centre and the second moments mass radius_of_gyration^2 about
  /// both transverse axes, equation (31), hence every shape integral of the
  /// section. About the axis the inertia is twice that.
  ///
  /// Host only. Throws std::invalid_argument for fewer than three particles, a
  /// negative or non-finite mass or radius, and non-finite shapes.
  template <int COUNT>
  std::array<MassParticle<Field, N>, static_cast<std::size_t>(COUNT)>
    ring_of_particles(const Field mass, const Field radius_of_gyration) const
  {
    if (COUNT < 3)
    {
      throw_unless_none(FlexibleBodyError::TooFewRingParticles);
    }
    if (!std::isfinite(radius_of_gyration))
    {
      throw_unless_none(FlexibleBodyError::NonFiniteInput);
    }
    if (radius_of_gyration < static_cast<Field>(0))
    {
      throw_unless_none(FlexibleBodyError::NegativeRadiusOfGyration);
    }
    const Field count {static_cast<Field>(COUNT)};
    const Field two {static_cast<Field>(2)};
    const Field radius {std::sqrt(two) * radius_of_gyration};
    std::array<MassParticle<Field, N>, static_cast<std::size_t>(COUNT)> ring;
    for (int j {0}; j < COUNT; ++j)
    {
      const Field angle {
        two * std::numbers::pi_v<Field> * static_cast<Field>(j) / count};
      ring[static_cast<std::size_t>(j)] = MassParticle<Field, N>::make(
        mass / count,
        point(radius * std::cos(angle), radius * std::sin(angle)));
    }
    return ring;
  }

  /// The place of a slosh mass: on the axis, moving with the section and in
  /// addition by one metre per metre of its own two coordinates, along +y and
  /// +z.
  ///
  /// Host only. Throws std::invalid_argument for a coordinate outside
  /// 0 ... N - 1 and for two equal coordinates.
  BodyPoint<Field, N> slosh_point(
    const int coordinate_y,
    const int coordinate_z) const
  {
    if (coordinate_y < 0 || coordinate_y >= N ||
      coordinate_z < 0 || coordinate_z >= N)
    {
      throw_unless_none(FlexibleBodyError::CoordinateOutOfRange);
    }
    if (coordinate_y == coordinate_z)
    {
      throw_unless_none(FlexibleBodyError::RepeatedCoordinate);
    }
    BodyPoint<Field, N> result {
      point(static_cast<Field>(0), static_cast<Field>(0))};
    result.mode_shapes[coordinate_y][1] += static_cast<Field>(1);
    result.mode_shapes[coordinate_z][2] += static_cast<Field>(1);
    if (!result.is_finite())
    {
      throw_unless_none(FlexibleBodyError::NonFiniteInput);
    }
    return result;
  }
};

static_assert(std::is_trivially_copyable_v<BeamSection<double, 3>>);
static_assert(std::is_aggregate_v<BeamSection<double, 3>>);

} // namespace FlexibleBody
} // namespace Dynamics

#endif // DYNAMICS_FLEXIBLE_BODY_BEAM_SECTION_H
