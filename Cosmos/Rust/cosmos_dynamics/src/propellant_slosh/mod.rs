//! Lateral sloshing in a tank as an equivalent mechanical system.
//!
//! A tank of liquid under axial acceleration `a` loads its vehicle exactly as
//! a fixed mass with inertia plus one mass on a spring per lateral mode does,
//! for every small motion of the tank. [`LateralSlosh::evaluate`] gives those
//! masses, their stations and `lambda = omega^2 / a`, which depends on the
//! geometry only. [`LateralSlosh::springs`] gives the springs and dampers at
//! the acceleration of the moment, or a [`SloshRegime`] that says why there
//! are none: in a coast, under reversed acceleration or in a belly flop no
//! spring describes the liquid.
//!
//! Stations are measured along the axis from the lowest point of the tank
//! toward the nose. All quantities are SI. Each slosh mass moves in both
//! lateral directions with the same parameters, by symmetry.
//!
//! Exact for an upright cylinder. Domes are an equal-volume approximation;
//! its error is tabulated in the note.
//!
//! Derivation: `documents/derivations/PropellantSlosh.md`; equation numbers in
//! this module are the note's. C++ twin:
//! `Cosmos/Source/Dynamics/PropellantSlosh/`.

pub mod cylinder;
pub mod damping;
pub mod lateral_slosh;
pub mod tank;

#[cfg(test)]
mod exact_solution;
#[cfg(test)]
mod golden_tests;
#[cfg(test)]
mod tests;

pub use cylinder::{LATERAL_MODE_COUNT, LATERAL_MODE_ROOTS};
pub use damping::{DampingEstimate, RingBaffle};
pub use lateral_slosh::{LateralSlosh, LiquidState, SloshMode, SloshRegime, SloshSpring};
pub use tank::{FreeSurface, SurfaceLocation, TankGeometry};

/// A parameter outside its physical domain. Infinite values and NaN fail the
/// same check as a value of the wrong sign.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PropellantSloshError
{
  NonPositiveRadius,
  /// A barrel length or an upper dome height below zero.
  NegativeLength,
  /// An inverted lower dome that is taller than the barrel around it.
  InvertedDomeAboveBarrel,
  /// Both domes and the barrel are flat.
  NoVolume,
  NonPositiveDensity,
  NegativeKinematicViscosity,
  NegativeSurfaceTension,
  /// A liquid mass that is negative or does not fit in the tank.
  MassOutsideTank,
  /// A liquid level below the lowest point of the tank or above its top.
  LevelOutsideTank,
  /// A ring width that is not between zero and the tank radius.
  BaffleWidthOutOfRange,
  /// A ring that is not on the barrel.
  BaffleOutsideBarrel,
}
