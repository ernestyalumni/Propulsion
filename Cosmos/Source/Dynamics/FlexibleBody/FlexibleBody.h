//------------------------------------------------------------------------------
/// \file FlexibleBody.h
/// \brief Six degrees of freedom of a flexible, variable-mass vehicle with
///   sloshing propellant: the whole module.
///
/// The vehicle is a set of particles that move with a body frame and along N
/// assumed shapes. Bending, axial and torsional modes and the lateral motion of
/// each slosh mass are all generalized coordinates. The equations of motion are
/// exact for the particles at any amplitude, so without loads, damping and mass
/// flow they conserve linear momentum, angular momentum and energy.
///
/// Derivation: documents/derivations/FlexibleBodySixDegreesOfFreedom.md. The
/// numbers in parentheses in these headers are its equations.
///
/// Use:
///   1. Describe the vehicle by MassParticles, most of them made by
///      BeamSections, and sum them into ShapeIntegrals: one set for each fill
///      level.
///   2. At each instant blend the sets, add up the GeneralizedForces, and ask
///      accelerations() for the motion.
///   3. Step with runge_kutta_4_step(), or put state_derivative() into a larger
///      state of your own.
///   4. At staging, call separated_state() once for each part.
///
/// Units are SI. Vectors are in body components unless a name or a comment says
/// inertial. The unit of generalized coordinate i is the caller's choice and is
/// written [eta_i].
///
/// Everything a flight step needs is COSMOS_HOST_DEVICE. A marked function that
/// can fail returns false, or a FlexibleBodyError, and leaves its result alone.
/// The factories make(), from_modes(), ring_of_particles() and slosh_point()
/// run on the host and throw std::invalid_argument.
///
/// Rust twin: cosmos_dynamics::flexible_body, with the same names; its new() is
/// make() here.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_FLEXIBLE_BODY_FLEXIBLE_BODY_H
#define DYNAMICS_FLEXIBLE_BODY_FLEXIBLE_BODY_H

#include "Dynamics/FlexibleBody/BeamSection.h"
#include "Dynamics/FlexibleBody/EquationsOfMotion.h"
#include "Dynamics/FlexibleBody/FlexibleBodyError.h"
#include "Dynamics/FlexibleBody/GeneralizedForce.h"
#include "Dynamics/FlexibleBody/InternalFlow.h"
#include "Dynamics/FlexibleBody/Invariants.h"
#include "Dynamics/FlexibleBody/Particle.h"
#include "Dynamics/FlexibleBody/Separation.h"
#include "Dynamics/FlexibleBody/ShapeIntegrals.h"
#include "Dynamics/FlexibleBody/SloshSpring.h"
#include "Dynamics/FlexibleBody/State.h"
#include "Dynamics/FlexibleBody/StructuralModel.h"

#endif // DYNAMICS_FLEXIBLE_BODY_FLEXIBLE_BODY_H
