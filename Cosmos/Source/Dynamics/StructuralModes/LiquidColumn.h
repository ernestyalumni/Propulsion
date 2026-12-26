//------------------------------------------------------------------------------
/// \file LiquidColumn.h
/// \brief A column of liquid in a tank.
///
/// Derivation: documents/derivations/FreeFreeBeamModes.md, section 5.
/// Rust twin: cosmos_dynamics::structural_modes::liquid_column.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_STRUCTURAL_MODES_LIQUID_COLUMN_H
#define DYNAMICS_STRUCTURAL_MODES_LIQUID_COLUMN_H

#include "Dynamics/StructuralModes/StructuralModesError.h"
#include "Dynamics/StructuralModes/ThinShell.h"

#include <cmath>
#include <concepts>
#include <numbers>

namespace Dynamics
{
namespace StructuralModes
{

/// Liquid between a tank bottom and its free surface, as a cylinder. Choose the
/// bottom station and the height so that area * height is the volume of the
/// liquid and the middle of the column is its centre of mass.
template <std::floating_point Field = double>
struct LiquidColumn
{
  /// Where the bottom hands its load to the wall, m.
  Field bottom_station;
  /// m.
  Field height;
  /// Cross-section, m^2.
  Field area;
  /// kg/m^3.
  Field density;
  /// K_e of equation (25), Pa: compressibility of the liquid and give of the
  /// hoops together.
  Field effective_bulk_modulus;
  /// Poisson's ratio of the wall, by which its stretching squeezes the liquid,
  /// times the area inside the wall over `area`: 1 without a core, equation
  /// (25a). Zero for a tank whose wall is not the wall of the vehicle.
  Field wall_poisson_ratio;
  /// k_b of equation (29), N/m: force on the bottom over the mean displacement
  /// of the liquid on it.
  Field bottom_stiffness;

  /// Liquid that fills the cross-section of the shell, the tank being part of
  /// the vehicle's wall.
  /// \param density kg/m^3.
  /// \param bulk_modulus Of the liquid alone, Pa.
  /// \param bottom_stiffness N/m, for example from
  ///   ThinCircularShell::hemispherical_bottom_stiffness.
  /// \throws StructuralModesException.
  static LiquidColumn in_shell(
    const ThinCircularShell<Field>& shell,
    const Field bottom_station,
    const Field height,
    const Field density,
    const Field bulk_modulus,
    const Field bottom_stiffness)
  {
    return around_core(
      shell,
      static_cast<Field>(0),
      bottom_station,
      height,
      density,
      bulk_modulus,
      bottom_stiffness);
  }

  /// Liquid between the shell and a rigid core, for example a feed line with
  /// liquid on both sides of its wall.
  ///
  /// The hull opens by the same area whatever stands in it, so the narrower
  /// column gives way more, equation (25a). A core that leaves the liquid less
  /// than 2 nu of the section is refused.
  /// \param core_area Cross-section of the core, m^2.
  /// \throws StructuralModesException.
  static LiquidColumn around_core(
    const ThinCircularShell<Field>& shell,
    const Field core_area,
    const Field bottom_station,
    const Field height,
    const Field density,
    const Field bulk_modulus,
    const Field bottom_stiffness)
  {
    shell.validate();
    const Field zero {static_cast<Field>(0)};
    const Field one {static_cast<Field>(1)};
    const Field nu {shell.poisson_ratio};
    const Field hoop_compliance {
      static_cast<Field>(2) * shell.radius * (one - nu * nu) /
        (shell.youngs_modulus * shell.thickness)};
    const Field section {
      std::numbers::pi_v<Field> * shell.radius * shell.radius};
    const Field area {section - core_area};
    const Field ratio {section / area};
    const LiquidColumn column {
      bottom_station,
      height,
      area,
      density,
      one / (one / bulk_modulus + ratio * hoop_compliance),
      ratio * nu,
      bottom_stiffness};
    if (!(core_area >= zero) || !(bulk_modulus > zero) ||
      !std::isfinite(bulk_modulus) || !column.is_valid())
    {
      throw StructuralModesException {
        StructuralModesError::NonPositiveLiquidProperty};
    }
    return column;
  }

  bool is_valid() const
  {
    const Field zero {static_cast<Field>(0)};
    for (const Field value :
      {height, area, density, effective_bulk_modulus, bottom_stiffness})
    {
      if (!(value > zero) || !std::isfinite(value))
      {
        return false;
      }
    }
    return std::isfinite(bottom_station) && wall_poisson_ratio >= zero &&
      wall_poisson_ratio <= static_cast<Field>(0.5);
  }

  /// Station of the free surface, m.
  Field surface_station() const
  {
    return bottom_station + height;
  }

  /// kg/m.
  Field mass_per_length() const
  {
    return density * area;
  }

  /// kg.
  Field mass() const
  {
    return mass_per_length() * height;
  }

  /// Speed of a pressure wave along the axis in a wall that does not stretch,
  /// sqrt(K_e / rho), m/s.
  Field wave_speed() const
  {
    return std::sqrt(effective_bulk_modulus / density);
  }
};

} // namespace StructuralModes
} // namespace Dynamics

#endif // DYNAMICS_STRUCTURAL_MODES_LIQUID_COLUMN_H
