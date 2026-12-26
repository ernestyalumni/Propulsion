//------------------------------------------------------------------------------
/// \file NewtonianPanels.h
/// \brief Modified Newtonian flow over a surface of flat triangles: the check
///   on the closed forms of the strips, and a loop for a GPU. Note, section 11.
///
/// Derivation: documents/derivations/StripAerodynamics.md. Equation numbers are
/// the note's. Rust twin: cosmos_aerodynamics::newtonian_panels.
//------------------------------------------------------------------------------
#ifndef AERODYNAMICS_NEWTONIAN_PANELS_H
#define AERODYNAMICS_NEWTONIAN_PANELS_H

#include "Aerodynamics/Strip.h"
#include "Algebra/FixedSize/FixedSize.h"
#include "Utilities/HostDevice.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace Aerodynamics
{

/// Corners in body components, m, counter-clockwise seen from outside.
template <std::floating_point Field = double>
struct Triangle
{
  Vector3<Field> corners[3];
};

/// Eq. (41): the load on one triangle about the origin of the body axes.
template <std::floating_point Field>
COSMOS_HOST_DEVICE AerodynamicLoad<Field> newtonian_triangle_load(
  const Triangle<Field>& triangle,
  const Vector3<Field>& velocity,
  const Field density,
  const Field stagnation_coefficient)
{
  using namespace Algebra::FixedSize;
  const Vector3<Field>& first {triangle.corners[0]};
  const Vector3<Field> area {scale(
    cross(
      subtract(triangle.corners[1], first),
      subtract(triangle.corners[2], first)),
    static_cast<Field>(0.5))};
  const Field flow {dot(velocity, area)};
  // A triangle without area has flow = 0.
  if (!(flow > static_cast<Field>(0)))
  {
    return AerodynamicLoad<Field>::zero();
  }
  const Vector3<Field> force {scale(
    area,
    static_cast<Field>(-0.5) * density * stagnation_coefficient * flow * flow /
      norm_squared(area))};
  const Vector3<Field> centre {scale(
    add(add(first, triangle.corners[1]), triangle.corners[2]),
    static_cast<Field>(1) / static_cast<Field>(3))};
  return AerodynamicLoad<Field> {force, cross(centre, force)};
}

/// The sum over count triangles, about the origin of the body axes.
template <std::floating_point Field>
COSMOS_HOST_DEVICE AerodynamicLoad<Field> newtonian_surface_load(
  const Triangle<Field>* const triangles,
  const int count,
  const Vector3<Field>& velocity,
  const Field density,
  const Field stagnation_coefficient)
{
  AerodynamicLoad<Field> total {AerodynamicLoad<Field>::zero()};
  for (int i {0}; i < count; ++i)
  {
    total = total.add(newtonian_triangle_load(
      triangles[i],
      velocity,
      density,
      stagnation_coefficient));
  }
  return total;
}

/// Host only. The closed surface of a body with the profile r(x), engines to
/// nose, turned about x with `sides` sides. The corners lie on the body. An end
/// whose radius is not zero is closed by a flat polygon.
/// \throws std::invalid_argument for the profiles strips_along_profile()
///   refuses and for fewer than three sides.
template <std::floating_point Field>
std::vector<Triangle<Field>> triangulate_body_of_revolution(
  const std::span<const Field> stations,
  const std::span<const Field> radii,
  const int sides)
{
  if (sides < 3)
  {
    throw std::invalid_argument("triangulate: fewer than three sides");
  }
  // The checks of the profile.
  strips_along_profile(stations, radii);

  const Field zero {static_cast<Field>(0)};
  const auto corner = [&](const std::size_t knot, const int side)
  {
    const Field angle {static_cast<Field>(2) * std::numbers::pi_v<Field> *
      static_cast<Field>(side % sides) / static_cast<Field>(sides)};
    return Vector3<Field> {{
      stations[knot],
      radii[knot] * std::cos(angle),
      radii[knot] * std::sin(angle)}};
  };
  std::vector<Triangle<Field>> triangles {};
  for (std::size_t aft {0}; aft + 1 < stations.size(); ++aft)
  {
    for (int side {0}; side < sides; ++side)
    {
      // Seen from outside with x to the right, the angle grows downward.
      const Vector3<Field> a {corner(aft, side)};
      const Vector3<Field> b {corner(aft + 1, side)};
      const Vector3<Field> c {corner(aft + 1, side + 1)};
      const Vector3<Field> d {corner(aft, side + 1)};
      if (radii[aft + 1] > zero)
      {
        triangles.push_back(Triangle<Field> {{a, c, b}});
      }
      if (radii[aft] > zero)
      {
        triangles.push_back(Triangle<Field> {{a, d, c}});
      }
    }
  }
  const std::size_t last {stations.size() - 1};
  const Vector3<Field> base {{stations[0], zero, zero}};
  const Vector3<Field> nose {{stations[last], zero, zero}};
  for (int side {0}; side < sides; ++side)
  {
    if (radii[0] > zero)
    {
      triangles.push_back(Triangle<Field> {{
        base, corner(0, side + 1), corner(0, side)}});
    }
    if (radii[last] > zero)
    {
      triangles.push_back(Triangle<Field> {{
        nose, corner(last, side), corner(last, side + 1)}});
    }
  }
  return triangles;
}

/// Host only. The parallelogram corner + s first_edge + t second_edge for
/// s, t in [0, 1], cut into first_count x second_count cells, once for each
/// side.
/// \throws std::invalid_argument for a count below one.
template <std::floating_point Field>
std::vector<Triangle<Field>> triangulate_plate(
  const Vector3<Field>& corner,
  const Vector3<Field>& first_edge,
  const Vector3<Field>& second_edge,
  const int first_count,
  const int second_count)
{
  if (first_count < 1 || second_count < 1)
  {
    throw std::invalid_argument("triangulate_plate: no division");
  }
  const auto point = [&](const int i, const int j)
  {
    return Algebra::FixedSize::add_scaled(
      Algebra::FixedSize::add_scaled(
        corner,
        static_cast<Field>(i) / static_cast<Field>(first_count),
        first_edge),
      static_cast<Field>(j) / static_cast<Field>(second_count),
      second_edge);
  };
  std::vector<Triangle<Field>> triangles {};
  for (int i {0}; i < first_count; ++i)
  {
    for (int j {0}; j < second_count; ++j)
    {
      const Vector3<Field> a {point(i, j)};
      const Vector3<Field> b {point(i + 1, j)};
      const Vector3<Field> c {point(i + 1, j + 1)};
      const Vector3<Field> d {point(i, j + 1)};
      triangles.push_back(Triangle<Field> {{a, b, c}});
      triangles.push_back(Triangle<Field> {{a, c, d}});
      triangles.push_back(Triangle<Field> {{a, c, b}});
      triangles.push_back(Triangle<Field> {{a, d, c}});
    }
  }
  return triangles;
}

static_assert(std::is_trivially_copyable_v<Triangle<double>>);

} // namespace Aerodynamics

#endif // AERODYNAMICS_NEWTONIAN_PANELS_H
