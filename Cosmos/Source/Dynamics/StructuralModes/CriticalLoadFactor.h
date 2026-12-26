//------------------------------------------------------------------------------
/// \file CriticalLoadFactor.h
/// \brief How far an axial load is from bending the vehicle for good.
///
/// Derivation: documents/derivations/FreeFreeBeamModes.md, section 7.4.
/// Rust twin: cosmos_dynamics::structural_modes::axial_load.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_STRUCTURAL_MODES_CRITICAL_LOAD_FACTOR_H
#define DYNAMICS_STRUCTURAL_MODES_CRITICAL_LOAD_FACTOR_H

#include "Dynamics/StructuralModes/AxialLoad.h"
#include "Dynamics/StructuralModes/BendingModes.h"
#include "Dynamics/StructuralModes/ElasticModes.h"
#include "Dynamics/StructuralModes/VehicleBeam.h"

#include <concepts>
#include <optional>
#include <vector>

namespace Dynamics
{
namespace StructuralModes
{

/// The smallest positive factor on the load at which the beam stays bent
/// without a side force, equation (44); nothing if the load never does that.
///
/// For a vehicle in flight the factor is the margin of a controlled vehicle
/// against static divergence, and of any vehicle whose thrust keeps its
/// direction. Without control the thrust follows the structure and the limit is
/// a flutter at a higher load: note, sections 7.3 and 7.4. The wrinkling of the
/// wall, which comes first in a thin shell, is not in it.
///
/// The result lies above the exact factor by the error (22), except for a beam
/// so stubby that the compression reaches the shear stiffness first: there the
/// error falls with the first order of the element length only.
/// \throws StructuralModesException.
template <std::floating_point Field>
std::optional<Field> critical_load_factor(
  const VehicleBeam<Field>& beam,
  const BeamModel<Field>& model,
  const AxialLoad<Field>& load)
{
  load.validate(beam);
  std::vector<Field> forces;
  for (const AxialForce<Field>& force : load.forces)
  {
    forces.push_back(force.station);
  }
  const Details::BendingSystem<Field> system {beam, model, forces};
  return Details::smallest_load_factor(
    system.stiffness(beam),
    system.load_matrix(beam, load),
    system.rotation(),
    system.left_out());
}

} // namespace StructuralModes
} // namespace Dynamics

#endif // DYNAMICS_STRUCTURAL_MODES_CRITICAL_LOAD_FACTOR_H
