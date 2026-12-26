//------------------------------------------------------------------------------
/// \file StructuralModes.h
/// \brief Bending, axial and torsional modes of a vehicle that nothing holds.
///
/// A VehicleBeam is a table of stiffness and mass over the station, with point
/// masses and columns of liquid. BendingModes, AxialModes and TorsionalModes are
/// its lowest elastic modes by finite elements, with the rigid motions taken out
/// exactly. ModalBasis turns them into the assumed shapes that FlexibleBody
/// wants. AxialLoad is the thrust, weight and drag that soften the vehicle in
/// bending; critical_load_factor says how far that is from buckling.
///
/// Stations are measured along the axis toward the nose, in the frame of the
/// caller. All quantities are SI. Shapes have unit modal mass, so a displacement
/// is in 1/sqrt(kg). The two lateral planes are alike.
///
/// In bending the liquid moves with its tank. Along the axis it slides on the
/// wall and is held by the tank bottom and by the hoop stiffness of the wall, so
/// it has a displacement of its own.
///
/// Damping ratios are inputs: neither the equations nor the sources give them.
///
/// Host only: the module allocates and throws. What a kernel reads is the
/// BeamSection, the StructuralModel and the ModalMatrix it returns, which are
/// trivially copyable.
///
/// Derivation: documents/derivations/FreeFreeBeamModes.md; equation numbers in
/// these headers are the note's.
/// Rust twin: cosmos_dynamics::structural_modes.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_STRUCTURAL_MODES_STRUCTURAL_MODES_H
#define DYNAMICS_STRUCTURAL_MODES_STRUCTURAL_MODES_H

#include "Dynamics/StructuralModes/AxialLoad.h"
#include "Dynamics/StructuralModes/BarModes.h"
#include "Dynamics/StructuralModes/BendingModes.h"
#include "Dynamics/StructuralModes/CriticalLoadFactor.h"
#include "Dynamics/StructuralModes/LiquidColumn.h"
#include "Dynamics/StructuralModes/ModalBasis.h"
#include "Dynamics/StructuralModes/SectionProperties.h"
#include "Dynamics/StructuralModes/StructuralModesError.h"
#include "Dynamics/StructuralModes/ThinShell.h"
#include "Dynamics/StructuralModes/VehicleBeam.h"

#endif // DYNAMICS_STRUCTURAL_MODES_STRUCTURAL_MODES_H
