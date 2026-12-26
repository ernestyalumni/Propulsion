//! Injectors, chamber sizing and wall stress of a liquid-propellant thrust
//! chamber, from the manifolds to the throat.
//!
//! Derivation: `documents/derivations/ThrustChamberAndInjector.md`; section
//! numbers in the submodules refer to it. C++ twin:
//! `Cosmos/Source/Propulsion/LiquidRocketEngine/ThrustChamber/`.
//!
//! SI units, absolute pressures, radians. *Chamber pressure* means the
//! stagnation pressure at the nozzle entrance, the one for which the mass flow
//! is p_c A_t / c*. The pressure at the injector face is a result.

pub mod chamber_design;
pub mod chamber_geometry;
pub mod coaxial_element;
pub mod finite_contraction;
pub mod impinging_jets;
pub mod material_strength;
pub mod orifice;
pub mod swirl_element;
pub mod wall_stress;

mod bisection;
#[cfg(test)]
mod golden_tests;
#[cfg(test)]
mod test_support;

use cosmos_numerical::field::RealField;

/// A parameter outside its physical domain, or a chamber that cannot exist.
/// "Positive" includes finite. Each variant is documented by the quantity it
/// refuses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ThrustChamberError
{
  /// Thrust, N.
  NonPositiveThrust,
  /// C_F.
  NonPositiveThrustCoefficient,
  /// A pressure or a pressure drop, Pa.
  NonPositivePressure,
  /// K.
  NonPositiveTemperature,
  /// c*, m/s.
  NonPositiveCharacteristicVelocity,
  /// gamma.
  HeatCapacityRatioNotAboveOne,
  /// Oxidizer over fuel, by mass.
  NonPositiveMixtureRatio,
  /// L*, m.
  NonPositiveCharacteristicLength,
  /// A_c / A_t.
  ContractionRatioBelowOne,
  /// Outside (0, pi/2) rad.
  ConvergentHalfAngleOutOfRange,
  /// The cone alone is larger than the volume L* A_t.
  CharacteristicLengthTooShort,
  /// A length that may be zero, m.
  NegativeLength,
  /// A radius, width, gap or thickness, m, or an outer radius that does not
  /// exceed the inner one.
  NonPositiveLength,
  /// m^2.
  NonPositiveArea,
  /// kg/s.
  NonPositiveMassFlow,
  /// Of a jet, m/s.
  NonPositiveVelocity,
  /// Momentum flow of a jet, N.
  NonPositiveMomentum,
  /// kg/m^3.
  NonPositiveDensity,
  /// (p_manifold - p_face) / p_face.
  NonPositiveStiffnessRatio,
  /// A_g of a swirl element.
  NonPositiveGeometricCharacteristic,
  /// Outside (0, 1].
  DischargeCoefficientOutOfRange,
  /// No element, or more than `MAXIMUM_ORIFICE_COUNT` holes.
  OrificeCountOutOfRange,
  /// Outside [0, pi/2) rad from the chamber axis.
  JetInclinationOutOfRange,
  /// Outside (0, pi) rad.
  ImpingementAngleOutOfRange,
  /// The speed of an under-expanded jet is not modeled.
  ChokedOrifice,
  /// The holes together take as much room as the injector face, or more.
  OrificesLargerThanFace,
  /// The jets carry more momentum than the whole impulse at the nozzle
  /// entrance, so no face pressure balances them.
  InjectionMomentumTooLarge,
  /// Of the shell, Pa.
  NonPositiveAllowableStress,
  /// Young's modulus, Pa.
  NonPositiveElasticModulus,
  /// Linear coefficient of thermal expansion, 1/K.
  NegativeThermalExpansion,
  /// Outside (-1, 1/2), where an isotropic solid is stable.
  PoissonRatioOutOfRange,
  /// W/(m K).
  NonPositiveThermalConductivity,
  /// Outside [0, 1].
  RibRestraintOutOfRange,
  /// Fewer than two points.
  StrengthTableTooShort,
  /// Two points of the table at one temperature, or in the wrong order.
  StrengthTemperaturesNotIncreasing,
  /// Yield strength, Pa.
  NonPositiveStrength,
  /// Strength is data and is never extrapolated.
  TemperatureOutsideStrengthData,
}

/// `value` if it is positive and finite, `error` otherwise (also for NaN).
fn positive<T: RealField>(
  value: T,
  error: ThrustChamberError) -> Result<T, ThrustChamberError>
{
  if value > T::zero() && value.is_finite() { Ok(value) } else { Err(error) }
}

/// `heat_capacity_ratio` if it is finite and above one.
fn above_one<T: RealField>(
  heat_capacity_ratio: T) -> Result<T, ThrustChamberError>
{
  if heat_capacity_ratio > T::one() && heat_capacity_ratio.is_finite()
  {
    Ok(heat_capacity_ratio)
  }
  else
  {
    Err(ThrustChamberError::HeatCapacityRatioNotAboveOne)
  }
}

/// A jet inclination in [0, pi/2) rad.
fn inclination_from_axis<T: RealField>(
  inclination: T) -> Result<T, ThrustChamberError>
{
  if inclination >= T::zero() && inclination < T::pi() / T::from_f64(2.0)
  {
    Ok(inclination)
  }
  else
  {
    Err(ThrustChamberError::JetInclinationOutOfRange)
  }
}
