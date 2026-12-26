//------------------------------------------------------------------------------
/// \file SectionProperties.h
/// \brief Stiffness and inertia of the structure at one station.
///
/// Derivation: documents/derivations/FreeFreeBeamModes.md, sections 1 and 2.
/// Rust twin: cosmos_dynamics::structural_modes::vehicle_beam.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_STRUCTURAL_MODES_SECTION_PROPERTIES_H
#define DYNAMICS_STRUCTURAL_MODES_SECTION_PROPERTIES_H

#include <concepts>

namespace Dynamics
{
namespace StructuralModes
{

/// Mass that is fastened to the wall belongs here. Liquid does not: it neither
/// turns with the section nor follows the wall along the axis. It is given as
/// LiquidColumn.
template <std::floating_point Field = double>
struct SectionProperties
{
  /// E I, N m^2.
  Field bending_stiffness;
  /// kappa G A, N. Only BeamTheory::Timoshenko reads it.
  Field shear_stiffness;
  /// E A, N.
  Field axial_stiffness;
  /// G J, N m^2.
  Field torsional_stiffness;
  /// kg/m.
  Field mass_per_length;
  /// About a transverse axis through the centre of the section, kg m. Twice
  /// this is the inertia about the vehicle's axis, equation (24).
  Field rotary_inertia_per_length;

  /// (1 - fraction) aft + fraction fore, property by property.
  static SectionProperties blend(
    const SectionProperties& aft,
    const SectionProperties& fore,
    const Field fraction)
  {
    const auto mix = [fraction](const Field a, const Field b) -> Field
    {
      return (static_cast<Field>(1) - fraction) * a + fraction * b;
    };
    return SectionProperties {
      mix(aft.bending_stiffness, fore.bending_stiffness),
      mix(aft.shear_stiffness, fore.shear_stiffness),
      mix(aft.axial_stiffness, fore.axial_stiffness),
      mix(aft.torsional_stiffness, fore.torsional_stiffness),
      mix(aft.mass_per_length, fore.mass_per_length),
      mix(aft.rotary_inertia_per_length, fore.rotary_inertia_per_length)};
  }
};

} // namespace StructuralModes
} // namespace Dynamics

#endif // DYNAMICS_STRUCTURAL_MODES_SECTION_PROPERTIES_H
