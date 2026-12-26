//! Bending, axial and torsional modes of a vehicle that nothing holds.
//!
//! A [`VehicleBeam`] is a table of stiffness and mass over the station, with
//! point masses and columns of liquid. [`BendingModes`], [`AxialModes`] and
//! [`TorsionalModes`] are its lowest elastic modes by finite elements, with the
//! rigid motions taken out exactly. [`ModalBasis`] turns them into the assumed
//! shapes that `flexible_body` wants. [`AxialLoad`] is the thrust, weight and
//! drag that soften the vehicle in bending, as a matrix linear in the load;
//! [`critical_load_factor`] says how far that is from buckling.
//!
//! Stations are measured along the axis toward the nose, in the frame of the
//! caller. All quantities are SI. Shapes have unit modal mass, so a
//! displacement is in 1/sqrt(kg). The two lateral planes are alike.
//!
//! In bending the liquid moves with its tank. Along the axis it slides on the
//! wall and is held by the tank bottom and by the hoop stiffness of the wall,
//! so it has a displacement of its own.
//!
//! Damping ratios are inputs: neither the equations nor the sources give them.
//!
//! Derivation: `documents/derivations/FreeFreeBeamModes.md`; equation numbers
//! in this module are the note's. C++ twin:
//! `Cosmos/Source/Dynamics/StructuralModes/`.

pub mod axial_load;
pub mod bar_modes;
pub mod bending_modes;
pub mod liquid_column;
pub mod modal_basis;
pub mod thin_shell;
pub mod vehicle_beam;

mod bending_element;
mod elastic_modes;
mod mesh;

#[cfg(test)]
mod exact_solution;
#[cfg(test)]
mod golden_tests;
#[cfg(test)]
mod tests;

pub use axial_load::{critical_load_factor, AxialForce, AxialLoad};
pub use bar_modes::{AxialModes, TorsionalModes};
pub use bending_modes::{BeamModel, BeamTheory, BendingModes, EndCondition};
pub use liquid_column::LiquidColumn;
pub use mesh::MAXIMUM_ELEMENT_COUNT;
pub use modal_basis::{AssumedShape, ModalBasis};
pub use thin_shell::ThinCircularShell;
pub use vehicle_beam::{BeamStation, PointMass, SectionProperties, VehicleBeam};

/// Why an input was refused. Infinite values and NaN fail the same check as a
/// value of the wrong sign. An `index` counts from zero in the list given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StructuralModesError
{
  /// A radius, thickness, modulus or density of a shell that is not positive.
  NonPositiveShellProperty,
  /// A wall thicker than a tenth of the radius. A thickness in millimetres ends
  /// here.
  ShellNotThin,
  /// Outside `[0, 1/2]`.
  PoissonRatioOutOfRange,
  /// A height, density, modulus or stiffness that is not positive, given to
  /// [`LiquidColumn::in_shell`], or a core that leaves too little room.
  NonPositiveLiquidProperty,
  /// A beam needs two stations.
  TooFewStations,
  /// Not finite, below its predecessor, or the third at one place.
  StationsNotAscending { index: usize },
  /// A repeated station at an end of the beam, where a jump means nothing.
  JumpAtEnd,
  /// A stiffness or a mass per length that is not positive.
  NonPositiveSectionProperty { index: usize },
  NegativeRotaryInertia { index: usize },
  /// A negative mass or moment of inertia.
  InvalidPointMass { index: usize },
  PointMassOutsideBeam { index: usize },
  /// A height, area, density, modulus or stiffness that is not positive.
  InvalidLiquidColumn { index: usize },
  LiquidColumnOutsideBeam { index: usize },
  /// Both ends of the column fall on one node: note, section 9.1.
  LiquidColumnTooShort { index: usize },
  NonPositiveElementLength,
  /// More than [`MAXIMUM_ELEMENT_COUNT`].
  TooManyElements,
  /// More modes than the mesh has values with inertia, or one so far above the
  /// first that the solver cannot tell it from a value without inertia.
  TooManyModes,
  /// By equation (49) rounding may have changed a squared frequency or a load
  /// factor by a part in 1000: elements too short, or stiffnesses or masses too
  /// many orders of magnitude apart, for this precision.
  LostToRoundOff,
  /// The stiffness matrix lost even its definiteness to rounding.
  StiffnessNotPositiveDefinite,
  /// A matrix entry overflowed, or the eigenvalues did not settle.
  EigenvaluesNotFound,
  /// Nothing is extrapolated.
  StationOutsideBeam,
  StationOutsideLiquid,
  ModeOutOfRange,
  LiquidColumnOutOfRange,
  /// One mode on two generalized coordinates: they could not be told apart.
  RepeatedShape,
  NonFiniteLoad,
  LoadOutsideBeam,
  /// The masses belong to a beam that ends elsewhere than that of the modes.
  DifferentEnds,
  /// The beam is free to turn and the integral of the compression is zero.
  LoadWithoutNetCompression,
}
