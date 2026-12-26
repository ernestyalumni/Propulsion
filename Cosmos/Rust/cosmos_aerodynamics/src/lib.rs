//! Aerodynamic loads distributed along a launch or entry vehicle. Twin of
//! `Cosmos/Source/Aerodynamics`, whose headers the CUDA kernels share.
//!
//! Loads are computed strip by strip from the local relative wind, so bending
//! of the vehicle changes them and they force the bending in turn.
//! `body_loads::BodyAerodynamics` is the entry: it returns the force and the
//! moment on a strip, an end face, a flap or a grid fin, from lift-off through
//! free-molecular flow. The other modules hold one law each and can be used
//! alone.
//!
//! Derivation, sources, accuracy and limits:
//! `documents/derivations/StripAerodynamics.md`.

// Index loops mirror the subscripted equations and the C++ twin.
#![allow(clippy::needless_range_loop)]

pub mod axial_force;
pub mod blending;
pub mod body_loads;
pub mod coefficients;
pub mod compressible_flow;
pub mod environment;
pub mod error_function;
pub mod flap;
pub mod free_molecular;
pub mod grid_fin;
pub mod newtonian;
pub mod newtonian_panels;
pub mod slender_body;
pub mod stagnation_heating;
pub mod strip;

#[cfg(test)]
mod golden_tests;
#[cfg(test)]
mod vehicle_tests;
#[cfg(test)]
mod wind_tunnel_tests;

/// A shape or a state outside the domain of the module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AerodynamicsError
{
  /// A length, diameter or chord is not positive and finite.
  NonPositiveLength,
  /// An area is not positive and finite.
  NonPositiveArea,
  /// A radius is negative or not finite, or both ends of a strip have none.
  RadiusOutOfRange,
  /// A station, position or distance is not finite.
  PositionNotFinite,
  /// Stations of a profile do not increase from the engines to the nose, or
  /// there are fewer than two, or not as many radii.
  ProfileOutOfOrder,
  /// An axis has no direction, or two axes that must be perpendicular are not.
  AxesNotPerpendicular,
  /// A surface with fewer than three sides or a plate with no division.
  TooFewDivisions,
  /// A wall temperature is not positive and finite.
  WallTemperatureOutOfRange,
  /// An emissivity outside (0, 1].
  EmissivityOutOfRange,
  /// A coefficient that must be positive and finite is not.
  CoefficientOutOfRange,
}
