//------------------------------------------------------------------------------
/// \file FlexibleBodyError.h
/// \brief Why an input of the flexible-body module is refused, note section 14.
///
/// A function that runs on the device cannot throw: it returns false, or one of
/// these reasons. The host-only factories, all named make() or from_modes() or
/// after what they build, throw std::invalid_argument with the description.
///
/// Rust twin: cosmos_dynamics::flexible_body::FlexibleBodyError. The Rust enum
/// has no None, because Result says that there is no error.
//------------------------------------------------------------------------------
#ifndef DYNAMICS_FLEXIBLE_BODY_FLEXIBLE_BODY_ERROR_H
#define DYNAMICS_FLEXIBLE_BODY_FLEXIBLE_BODY_ERROR_H

#include <stdexcept>

namespace Dynamics
{
namespace FlexibleBody
{

enum class FlexibleBodyError
{
  None,
  /// NaN or infinity where a number is needed.
  NonFiniteInput,
  NegativeMass,
  NegativeRadiusOfGyration,
  /// Fewer than three particles do not have isotropic second moments.
  TooFewRingParticles,
  /// A generalized coordinate index below 0 or at or above N.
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
  ConfigurationFitDidNotConverge
};

/// Host only.
inline const char* describe(const FlexibleBodyError error)
{
  switch (error)
  {
    case FlexibleBodyError::None:
      return "no error";
    case FlexibleBodyError::NonFiniteInput:
      return "an input is NaN or infinite";
    case FlexibleBodyError::NegativeMass:
      return "a mass must not be negative";
    case FlexibleBodyError::NegativeRadiusOfGyration:
      return "a radius of gyration must not be negative";
    case FlexibleBodyError::TooFewRingParticles:
      return "a ring needs at least three particles";
    case FlexibleBodyError::CoordinateOutOfRange:
      return "a generalized coordinate must lie in 0 ... N - 1";
    case FlexibleBodyError::RepeatedCoordinate:
      return "the two coordinates of a slosh mass must differ";
    case FlexibleBodyError::AsymmetricMatrix:
      return "a stiffness or damping matrix must be symmetric";
    case FlexibleBodyError::NegativeFrequency:
      return "a frequency must not be negative";
    case FlexibleBodyError::NegativeDamping:
      return "a damping ratio or coefficient must not be negative";
    case FlexibleBodyError::NegativeReciprocalPendulumLength:
      return "a reciprocal pendulum length must not be negative";
    case FlexibleBodyError::NegativeMassFlow:
      return "a mass flow must not be negative";
    case FlexibleBodyError::ParticleCountMismatch:
      return "a separation needs two particle lists of one length above zero";
    case FlexibleBodyError::ParticleMassMismatch:
      return "the particle lists of a separation must have the same masses";
    case FlexibleBodyError::SingularMassMatrix:
      return "the mass matrix is singular";
    case FlexibleBodyError::ConfigurationFitDidNotConverge:
      return "the shape of a separated part could not be fitted";
  }
  return "unknown error";
}

/// Host only.
inline void throw_unless_none(const FlexibleBodyError error)
{
  if (error != FlexibleBodyError::None)
  {
    throw std::invalid_argument(describe(error));
  }
}

} // namespace FlexibleBody
} // namespace Dynamics

#endif // DYNAMICS_FLEXIBLE_BODY_FLEXIBLE_BODY_ERROR_H
