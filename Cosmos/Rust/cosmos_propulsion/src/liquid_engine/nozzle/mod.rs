//! Nozzle contours, thrust, losses and flow separation.
//!
//! Derivation: `documents/derivations/NozzlePerformance.md`; an equation number
//! in parentheses here is an equation of that note. C++ twin:
//! `Cosmos/Source/Propulsion/LiquidRocketEngine/Nozzle/`.
//!
//! Every thrust here is a coefficient, thrust over p_c A_t, so a chamber
//! pressure and a throat area turn it into newtons. The area-Mach relation, its
//! supersonic root, the flow function and the critical pressure ratio come from
//! `solid_rocket_motor`.

pub mod contour;
pub mod divergence;
pub mod performance;
pub mod separation;

#[cfg(test)]
mod golden_tests;

/// A nozzle parameter outside its physical or mathematical domain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NozzleError
{
  /// The ratio of specific heats must be finite and above one.
  HeatCapacityRatioNotAboveOne,
  /// The area ratio must be finite and at least one; above one for a contour.
  InvalidExpansionRatio,
  /// No supersonic expansion ends at this pressure: it must lie in (0, pi*].
  PressureRatioNotSupersonic,
  /// A separation law needs 0 < coefficient <= 1 and 0 <= exponent <= 1.
  InvalidSeparationCriterion,
  NonPositiveThroatRadius,
  NonPositiveArcRadius,
  NonPositiveLengthFraction,
  /// 0 <= exit < inflection < pi/2 and 0 <= convergence <= pi/2 must hold.
  InvalidWallAngle,
  /// No parabola joins the two ends at these angles, Eq. (5.4).
  MeanSlopeOutsideWallAngles,
}
