//------------------------------------------------------------------------------
/// \file ThinShell.h
/// \brief A thin circular shell as a beam, and the stiffness of its bottom.
///
/// Derivation: documents/derivations/FreeFreeBeamModes.md, sections 2 and 5.2.
/// Rust twin: cosmos_dynamics::structural_modes::thin_shell.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_STRUCTURAL_MODES_THIN_SHELL_H
#define DYNAMICS_STRUCTURAL_MODES_THIN_SHELL_H

#include "Dynamics/StructuralModes/SectionProperties.h"
#include "Dynamics/StructuralModes/StructuralModesError.h"

#include <cmath>
#include <concepts>
#include <numbers>

namespace Dynamics
{
namespace StructuralModes
{

/// Largest thickness over radius. The formulas of a thin ring are then within a
/// quarter of a percent of the exact annulus, (t / 2 R)^2.
inline constexpr double LARGEST_THICKNESS_RATIO {0.1};

/// A plain wall: no stringers, no ribs, no pressure. Internal pressure does not
/// change its stiffness as a beam (note, section 7.2). It raises the load at
/// which the wall wrinkles, which is a strength and not here.
template <std::floating_point Field = double>
struct ThinCircularShell
{
  /// Of the middle surface, m.
  Field radius;
  /// m.
  Field thickness;
  /// At the temperature of the wall, Pa.
  Field youngs_modulus;
  Field poisson_ratio;
  /// kg/m^3.
  Field density;

  /// \throws StructuralModesException.
  void validate() const
  {
    const Field zero {static_cast<Field>(0)};
    for (const Field value : {radius, thickness, youngs_modulus, density})
    {
      if (!(value > zero) || !std::isfinite(value))
      {
        throw StructuralModesException {
          StructuralModesError::NonPositiveShellProperty};
      }
    }
    if (!(poisson_ratio >= zero && poisson_ratio <= static_cast<Field>(0.5)))
    {
      throw StructuralModesException {
        StructuralModesError::PoissonRatioOutOfRange};
    }
    if (thickness > static_cast<Field>(LARGEST_THICKNESS_RATIO) * radius)
    {
      throw StructuralModesException {StructuralModesError::ShellNotThin};
    }
  }

  /// Equations (1), (2) and (8). The shear stiffness counts the change of shape
  /// of the section and is exact for long waves of an empty shell.
  /// \throws StructuralModesException.
  SectionProperties<Field> section() const
  {
    validate();
    const Field one {static_cast<Field>(1)};
    const Field two {static_cast<Field>(2)};
    const Field radius_squared {radius * radius};
    const Field half_area {std::numbers::pi_v<Field> * radius * thickness};
    const Field shear_modulus {
      youngs_modulus / (two * (one + poisson_ratio))};
    return SectionProperties<Field> {
      half_area * radius_squared * youngs_modulus,
      half_area * youngs_modulus / (two + poisson_ratio),
      two * half_area * youngs_modulus,
      two * half_area * radius_squared * shear_modulus,
      two * half_area * density,
      half_area * radius_squared * density};
  }

  /// Force on a hemispherical bottom over the mean displacement of the liquid
  /// on it, N/m, equation (30). The radius cancels.
  /// \throws StructuralModesException.
  Field hemispherical_bottom_stiffness() const
  {
    validate();
    return std::numbers::pi_v<Field> * youngs_modulus * thickness /
      (static_cast<Field>(1) - poisson_ratio);
  }
};

} // namespace StructuralModes
} // namespace Dynamics

#endif // DYNAMICS_STRUCTURAL_MODES_THIN_SHELL_H
