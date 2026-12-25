//! Six degrees of freedom of a flexible, variable-mass vehicle with sloshing
//! propellant.
//!
//! The vehicle is a set of particles that move with a body frame and along `N`
//! assumed shapes. Bending, axial and torsional modes and the lateral motion of
//! each slosh mass are all generalized coordinates. The equations of motion are
//! exact for the particles at any amplitude, so without loads, damping and mass
//! flow they conserve linear momentum, angular momentum and energy.
//!
//! Derivation: `documents/derivations/FlexibleBodySixDegreesOfFreedom.md`.
//! "Note §4" and "(8)" in the comments below refer to it. C++ twin:
//! `Cosmos/Source/Dynamics/FlexibleBody/`.
//!
//! # Use
//!
//! 1. Describe the vehicle by [`MassParticle`]s, most of them made by
//!    [`BeamSection`]s, and sum them into [`ShapeIntegrals`]: one set for each
//!    fill level.
//! 2. At each instant blend the sets, add up the [`GeneralizedForce`]s, and ask
//!    [`accelerations`] for the motion.
//! 3. Step with [`runge_kutta_4_step`], or put [`state_derivative`] into a
//!    larger state of your own.
//! 4. At staging, call [`separated_state`] once for each part.
//!
//! Units are SI. Vectors are in body components unless a name or a comment says
//! inertial. The unit of generalized coordinate `i` is the caller's choice and
//! is written `[eta_i]`.

pub mod beam_section;
pub mod equations_of_motion;
pub mod generalized_force;
pub mod internal_flow;
pub mod invariants;
pub mod particle;
pub mod separation;
pub mod shape_integrals;
pub mod slosh_spring;
pub mod state;
pub mod structural_model;

#[cfg(test)]
mod golden_tests;
#[cfg(test)]
mod tests;

pub use beam_section::BeamSection;
pub use equations_of_motion::{
  accelerations,
  inertial_force,
  runge_kutta_4_step,
  state_derivative,
  FlexibleAcceleration,
  MassMatrixFactorization,
};
pub use generalized_force::GeneralizedForce;
pub use internal_flow::{FeedLineSegment, InternalFlow};
pub use invariants::{
  angular_momentum,
  gravitational_energy,
  kinetic_energy,
  linear_momentum,
};
pub use particle::{BodyPoint, MassParticle};
pub use separation::separated_state;
pub use shape_integrals::{DeformedIntegrals, ShapeIntegrals};
pub use slosh_spring::SloshSpring;
pub use state::FlexibleState;
pub use structural_model::StructuralModel;

/// An input outside its physical or mathematical domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlexibleBodyError
{
  /// NaN or infinity where a number is needed.
  NonFiniteInput,
  NegativeMass,
  NegativeRadiusOfGyration,
  /// Fewer than three particles do not have isotropic second moments.
  TooFewRingParticles,
  /// A generalized coordinate index at or above `N`.
  CoordinateOutOfRange,
  /// The two lateral coordinates of a slosh mass are the same one.
  RepeatedCoordinate,
  /// A stiffness or damping matrix that is not symmetric.
  AsymmetricMatrix,
  NegativeFrequency,
  /// A negative damping ratio or a negative diagonal damping coefficient.
  NegativeDamping,
  NegativeReciprocalPendulumLength,
  NegativeMassFlow,
  /// The two particle lists of a separation differ in length or are empty.
  ParticleCountMismatch,
  /// The two particle lists of a separation differ in a mass.
  ParticleMassMismatch,
  /// A shape repeats a rigid motion, or a coordinate moves no mass.
  SingularMassMatrix,
  /// The shape of a separated part could not be fitted.
  ConfigurationFitDidNotConverge,
}
