//------------------------------------------------------------------------------
/// \file BendingElement.h
/// \brief The beam element of the note, section 3.3: rows that act on
///   (v_1, psi_1, v_2, psi_2, s_0, s_1).
///
/// The shear strain is s_0 + (1 - 2 xi) s_1 and the rotation of the section a
/// quadratic. The displacement is the exact integral of their sum, so the
/// element does not lock. Without s_0 and s_1 it is the Hermite cubic.
///
/// Derivation: documents/derivations/FreeFreeBeamModes.md, equations (17)-(20).
/// Rust twin: cosmos_dynamics::structural_modes::bending_element.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_STRUCTURAL_MODES_BENDING_ELEMENT_H
#define DYNAMICS_STRUCTURAL_MODES_BENDING_ELEMENT_H

#include <array>
#include <concepts>
#include <cstddef>

namespace Dynamics
{
namespace StructuralModes
{
namespace Details
{

inline constexpr std::size_t ELEMENT_VALUES {6};

template <std::floating_point Field>
struct BendingElement
{
  using Row = std::array<Field, ELEMENT_VALUES>;

  /// N_v, m per unit of each value.
  Row displacement;
  /// N_psi.
  Row rotation;
  /// N_gamma.
  Row shear_strain;
  /// N_psi', 1/m.
  Row curvature;

  /// \param length l, m.
  /// \param xi Fraction of the element from its aft end.
  static BendingElement at(const Field length, const Field xi)
  {
    const Field zero {static_cast<Field>(0)};
    const Field one {static_cast<Field>(1)};
    const Field two {static_cast<Field>(2)};
    const Field three {static_cast<Field>(3)};
    const Field six {static_cast<Field>(6)};
    const Field half {one / two};
    const Field square {xi * xi};
    // D - s_0, by which the rotation leaves the chord between the nodes.
    const Row d {-one / length, -half, one / length, -half, -one, zero};
    const Field bubble {six * xi * (one - xi)};
    const Field integral_of_bubble {square * (three - two * xi)};
    const Field slope_of_bubble {six * (one - two * xi)};

    BendingElement rows;
    rows.displacement = Row {
      one,
      length * (xi - half * square),
      zero,
      length * half * square,
      length * xi,
      length * xi * (one - xi)};
    rows.rotation = Row {zero, one - xi, zero, xi, zero, zero};
    rows.shear_strain = Row {zero, zero, zero, zero, one, one - two * xi};
    rows.curvature = Row {zero, -one, zero, one, zero, zero};
    for (std::size_t i {0}; i < ELEMENT_VALUES; ++i)
    {
      rows.displacement[i] += length * integral_of_bubble * d[i];
      rows.rotation[i] += bubble * d[i];
      rows.curvature[i] =
        (rows.curvature[i] + slope_of_bubble * d[i]) / length;
    }
    return rows;
  }

  /// N_v' = N_psi + N_gamma: the slope of the axis.
  Row slope() const
  {
    Row result;
    for (std::size_t i {0}; i < ELEMENT_VALUES; ++i)
    {
      result[i] = rotation[i] + shear_strain[i];
    }
    return result;
  }
};

} // namespace Details
} // namespace StructuralModes
} // namespace Dynamics

#endif // DYNAMICS_STRUCTURAL_MODES_BENDING_ELEMENT_H
