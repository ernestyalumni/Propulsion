//! Chamber acoustics and combustion instability of a liquid-propellant engine.
//!
//! - [`acoustic_modes`]: longitudinal, tangential, radial and mixed modes of a
//!   cylindrical chamber;
//! - [`nozzle_admittance`]: the choked nozzle as the end of the chamber, how it
//!   damps a longitudinal mode and how it lengthens the chamber;
//! - [`screech`]: growth of a mode under a combustion response with a sensitive
//!   time lag, and the least interaction index that makes it unstable;
//! - [`absorber`]: Helmholtz and quarter-wave cavities, their tuning, bandwidth
//!   and effect on a mode;
//! - [`chug`]: the slow instability that couples injectors and feed lines to
//!   the chamber pressure through the combustion lag;
//! - [`delay_characteristic`]: how many roots of a characteristic equation with
//!   delays are unstable, by the argument principle, and the fastest-growing
//!   one;
//! - [`delay_integration`]: the same delay equations integrated in time, and
//!   growth rate and frequency read from a record.
//!
//! Derivation: `documents/derivations/CombustionStability.md`; section numbers
//! in the submodules refer to it. C++ twin:
//! `Cosmos/Source/Propulsion/LiquidRocketEngine/CombustionStability/`.
//!
//! SI units, absolute pressures, radians. Disturbances vary as e^{st}: the real
//! part of s is a growth rate in 1/s, the imaginary part an angular frequency
//! in rad/s. The models are linear. They say whether a small disturbance grows,
//! not how large it becomes.

pub mod absorber;
pub mod acoustic_modes;
pub mod bessel;
pub mod chug;
pub mod complex_number;
pub mod delay_characteristic;
pub mod delay_integration;
pub mod nozzle_admittance;
pub mod screech;

#[cfg(test)]
mod golden_tests;
#[cfg(test)]
mod raptor_class_example;

use cosmos_numerical::field::RealField;

/// A parameter outside its physical domain, or a question without an answer.
/// "Positive" includes finite. Each variant is documented by the quantity it
/// refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CombustionStabilityError
{
  /// A radius, depth or acoustic length, m.
  NonPositiveLength,
  /// A length that may be zero, m.
  NegativeLength,
  /// The burning zone is longer than the chamber.
  BurningZoneLongerThanChamber,
  /// m/s.
  NonPositiveSpeedOfSound,
  /// kg/m^3.
  NonPositiveDensity,
  /// gamma.
  HeatCapacityRatioNotAboveOne,
  /// The Mach number at the nozzle entrance is outside (0, 1).
  MachNumberOutOfRange,
  /// The specific admittance of the nozzle is not finite.
  NonFiniteAdmittance,
  /// The half-angle of the cone is outside (0, pi/2), rad.
  ConeAngleOutOfRange,
  /// The throat arc ends at a radius larger than that of the chamber.
  ContourDoesNotFit,
  /// Not positive (the admittance alone allows zero), or so high that a wave
  /// against the flow turns more than
  /// [`MAXIMUM_PHASE`](nozzle_admittance::MAXIMUM_PHASE) in the nozzle, rad/s.
  AngularFrequencyOutOfRange,
  /// A mode or Bessel order above
  /// [`MAXIMUM_ORDER`](bessel::MAXIMUM_ORDER).
  ModeOrderTooHigh,
  /// The nozzle swallows the wave: it returns less than
  /// [`MAXIMUM_ATTENUATION`](nozzle_admittance::MAXIMUM_ATTENUATION) allows.
  NoStandingWave,
  /// The question needs a mode with at least one longitudinal half-wave.
  NotALongitudinalMode,
  /// The mode (0, 0, 0): a uniform rise and fall, which is not a sound wave.
  UniformMode,
  /// With this nozzle admittance the mode grows without any combustion
  /// response, so no interaction index is neutral.
  NonPositiveDamping,
  /// n of the combustion response.
  NegativeInteractionIndex,
  /// A combustion lag or delay, s.
  NegativeLag,
  /// theta, s.
  NonPositiveResidenceTime,
  /// Oxidizer over fuel, by mass.
  NonPositiveMixtureRatio,
  /// d ln c* / d ln r is not finite.
  NonFiniteCharacteristicVelocitySlope,
  /// Relative flow change over relative pressure change of an injector.
  NegativeFlowGain,
  /// Inertia time of a feed line, s.
  NegativeInertiaTime,
  /// kg/s.
  NonPositiveMassFlow,
  /// A pressure, or the pressure drop of an injector, Pa.
  NonPositivePressure,
  /// The pressure drop of a line, Pa.
  NegativePressureDrop,
  /// Integral of dl/A along a line, 1/m.
  NegativeInertance,
  /// A propellant with a negative loop gain: more pressure would bring more of
  /// the burnt mixture, and the closed form does not apply.
  NegativeLoopGain,
  /// Stiffness ratio, or lag over residence time.
  NonPositiveRatio,
  /// m^2.
  NonPositiveArea,
  /// m^3.
  NonPositiveVolume,
  /// Of an absorber opening, Pa s/m.
  NegativeResistance,
  /// Loss coefficient of an opening.
  NonPositiveLossCoefficient,
  /// The openings of an absorber take more than the face of the chamber.
  AbsorberLargerThanChamber,
  /// So few absorbers that a tangential mode can turn its nodes onto all of
  /// them, where they do not act: their number divides twice that of the nodal
  /// diameters.
  AbsorbersOnNodes,
  /// Open area over total area, outside [0, 1).
  OpenAreaRatioOutOfRange,
  /// The undelayed polynomial is empty, constant or not finite.
  DegenerateCharacteristic,
  /// A delayed polynomial reaches the degree of the undelayed one, or has a
  /// coefficient that is not finite.
  NotRetarded,
  /// A root lies on the line to the right of which the roots were to be
  /// counted: the system is neutral there.
  RootOnLine,
  /// The path along the line needs more steps than allowed.
  CountDidNotFinish,
  /// No root passed the test for the dominant one.
  DominantRootNotFound,
  /// The time step is not positive, or longer than the shortest delay or time
  /// constant of the system.
  StepOutOfRange,
  /// Fewer than four samples, a sampling interval that is not positive, or a
  /// record that does not oscillate.
  NotAnOscillation,
  /// The initial pressure is infinite or not a number.
  NonFiniteInitialPressure,
}

pub(crate) fn positive<T: RealField>(
  value: T,
  error: CombustionStabilityError) -> Result<T, CombustionStabilityError>
{
  if value > T::zero() && value.is_finite() { Ok(value) } else { Err(error) }
}

pub(crate) fn not_negative<T: RealField>(
  value: T,
  error: CombustionStabilityError) -> Result<T, CombustionStabilityError>
{
  if value >= T::zero() && value.is_finite() { Ok(value) } else { Err(error) }
}

pub(crate) fn heat_capacity_ratio<T: RealField>(
  value: T) -> Result<T, CombustionStabilityError>
{
  if value > T::one() && value.is_finite()
  {
    Ok(value)
  }
  else
  {
    Err(CombustionStabilityError::HeatCapacityRatioNotAboveOne)
  }
}

pub(crate) fn subsonic_mach<T: RealField>(
  value: T) -> Result<T, CombustionStabilityError>
{
  if value > T::zero() && value < T::one()
  {
    Ok(value)
  }
  else
  {
    Err(CombustionStabilityError::MachNumberOutOfRange)
  }
}
