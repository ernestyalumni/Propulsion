//! A state of a fluid and what can be read off it.
//!
//! Derivation: `documents/derivations/CryogenicPropellantProperties.md`
//! sections 2, 7 and 9. C++ twin: `FluidState.h`.

use cosmos_numerical::field::RealField;

use super::PropellantError;

/// Which phase a homogeneous state belongs to (note 7).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Phase
{
  /// Below the critical temperature and at or above the vapor pressure, also
  /// when the pressure is above the critical one.
  Liquid,
  /// Below the critical temperature and below the vapor pressure.
  Vapor,
  /// At or above the critical temperature, whatever the pressure.
  Supercritical,
}

/// A homogeneous state in SI units, energies and heat capacities per kilogram.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidState<T>
{
  pub phase: Phase,
  /// K
  pub temperature: T,
  /// Pa
  pub pressure: T,
  /// kg/m^3
  pub density: T,
  /// J/kg
  pub specific_internal_energy: T,
  /// J/kg
  pub specific_enthalpy: T,
  /// J/(kg K)
  pub specific_entropy: T,
  /// c_v, J/(kg K)
  pub isochoric_heat_capacity: T,
  /// c_p, J/(kg K)
  pub isobaric_heat_capacity: T,
  /// m/s
  pub speed_of_sound: T,
  /// Slope of the pressure with density at constant temperature, m^2/s^2.
  pub pressure_density_derivative: T,
  /// Slope of the pressure with temperature at constant density, Pa/K.
  pub pressure_temperature_derivative: T,
}

impl<T: RealField> FluidState<T>
{
  /// Relative loss of volume per pressure at constant temperature, 1/Pa.
  pub fn isothermal_compressibility(&self) -> T
  {
    T::one() / (self.density * self.pressure_density_derivative)
  }

  /// Relative gain of volume per temperature at constant pressure, 1/K.
  pub fn volume_expansivity(&self) -> T
  {
    self.isothermal_compressibility() * self.pressure_temperature_derivative
  }

  /// This state, if it is in the phase that the caller relies on: a pump needs
  /// `Liquid` at its inlet.
  pub fn require(self, expected: Phase) -> Result<Self, PropellantError<T>>
  {
    if self.phase != expected
    {
      return Err(PropellantError::WrongPhase { expected, found: self.phase });
    }
    Ok(self)
  }
}

/// Liquid and vapor in equilibrium.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Saturation<T>
{
  /// K
  pub temperature: T,
  /// Pa
  pub pressure: T,
  pub liquid: FluidState<T>,
  pub vapor: FluidState<T>,
}

impl<T: RealField> Saturation<T>
{
  /// Heat of vaporization, J/kg.
  pub fn latent_heat(&self) -> T
  {
    self.vapor.specific_enthalpy - self.liquid.specific_enthalpy
  }
}

/// A state of equilibrium: one phase, or liquid and vapor that move together.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EquilibriumState<T>
{
  SinglePhase(FluidState<T>),
  /// `vapor_quality` is the mass of the vapor over the total mass.
  TwoPhase { saturation: Saturation<T>, vapor_quality: T },
}

impl<T: RealField> EquilibriumState<T>
{
  /// K
  pub fn temperature(&self) -> T
  {
    match self
    {
      Self::SinglePhase(state) => state.temperature,
      Self::TwoPhase { saturation, .. } => saturation.temperature,
    }
  }

  /// Pa
  pub fn pressure(&self) -> T
  {
    match self
    {
      Self::SinglePhase(state) => state.pressure,
      Self::TwoPhase { saturation, .. } => saturation.pressure,
    }
  }

  /// kg/m^3; of a mixture, its mass over its volume.
  pub fn density(&self) -> T
  {
    T::one() / self.per_mass(|state| T::one() / state.density)
  }

  /// J/kg
  pub fn specific_enthalpy(&self) -> T
  {
    self.per_mass(|state| state.specific_enthalpy)
  }

  /// J/(kg K)
  pub fn specific_entropy(&self) -> T
  {
    self.per_mass(|state| state.specific_entropy)
  }

  /// The mass fraction of vapor, if there are two phases.
  pub fn vapor_quality(&self) -> Option<T>
  {
    match self
    {
      Self::SinglePhase(_) => None,
      Self::TwoPhase { vapor_quality, .. } => Some(*vapor_quality),
    }
  }

  /// The state, if there is only one phase. Heat capacity, sound speed and
  /// transport properties of a mixture depend on the flow and are not defined
  /// here.
  pub fn single_phase(&self) -> Result<FluidState<T>, PropellantError<T>>
  {
    match self
    {
      Self::SinglePhase(state) => Ok(*state),
      Self::TwoPhase { vapor_quality, .. } =>
        Err(PropellantError::TwoPhase { vapor_quality: *vapor_quality }),
    }
  }

  /// A property that belongs to the mass, mixed by mass.
  fn per_mass(&self, property: impl Fn(&FluidState<T>) -> T) -> T
  {
    match self
    {
      Self::SinglePhase(state) => property(state),
      Self::TwoPhase { saturation, vapor_quality } =>
        (T::one() - *vapor_quality) * property(&saturation.liquid)
          + *vapor_quality * property(&saturation.vapor),
    }
  }
}

/// Viscosity and thermal conductivity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransportProperties<T>
{
  /// Pa s
  pub dynamic_viscosity: T,
  /// W/(m K)
  pub thermal_conductivity: T,
}

impl<T: RealField> TransportProperties<T>
{
  /// c_p times viscosity over conductivity, with c_p in J/(kg K).
  pub fn prandtl_number(&self, isobaric_heat_capacity: T) -> T
  {
    isobaric_heat_capacity * self.dynamic_viscosity / self.thermal_conductivity
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  fn state(phase: Phase, density: f64, enthalpy: f64) -> FluidState<f64>
  {
    FluidState {
      phase,
      temperature: 100.0,
      pressure: 3.0e4,
      density,
      specific_internal_energy: 0.0,
      specific_enthalpy: enthalpy,
      specific_entropy: enthalpy / 100.0,
      isochoric_heat_capacity: 1.0,
      isobaric_heat_capacity: 2.0,
      speed_of_sound: 1.0,
      pressure_density_derivative: 4.0,
      pressure_temperature_derivative: 8.0,
    }
  }

  fn half_boiled() -> EquilibriumState<f64>
  {
    EquilibriumState::TwoPhase {
      saturation: Saturation {
        temperature: 100.0,
        pressure: 3.0e4,
        liquid: state(Phase::Liquid, 400.0, -900.0),
        vapor: state(Phase::Vapor, 1.0, -400.0),
      },
      vapor_quality: 0.25,
    }
  }

  #[test]
  fn a_mixture_adds_volumes_and_enthalpies_by_mass()
  {
    let mixture = half_boiled();
    assert_eq!(mixture.specific_enthalpy(), -775.0);
    assert_eq!(mixture.specific_entropy(), -7.75);
    let volume = 0.75 / 400.0 + 0.25;
    assert!((mixture.density() * volume - 1.0).abs() < 1.0e-15);
    assert_eq!(mixture.vapor_quality(), Some(0.25));
    assert_eq!(mixture.temperature(), 100.0);
    assert_eq!(mixture.pressure(), 3.0e4);
    assert_eq!(
      mixture.single_phase(),
      Err(PropellantError::TwoPhase { vapor_quality: 0.25 }));
  }

  #[test]
  fn derived_quantities_follow_their_definitions()
  {
    let liquid = state(Phase::Liquid, 400.0, -900.0);
    assert_eq!(liquid.isothermal_compressibility(), 1.0 / 1600.0);
    assert_eq!(liquid.volume_expansivity(), 8.0 / 1600.0);
    assert_eq!(liquid.require(Phase::Liquid), Ok(liquid));
    assert_eq!(liquid.require(Phase::Vapor), Err(PropellantError::WrongPhase {
      expected: Phase::Vapor, found: Phase::Liquid }));
    let single = EquilibriumState::SinglePhase(liquid);
    assert_eq!(single.vapor_quality(), None);
    assert_eq!(single.single_phase(), Ok(liquid));
    let transport = TransportProperties {
      dynamic_viscosity: 2.0e-4, thermal_conductivity: 0.1 };
    assert!((transport.prandtl_number(3500.0_f64) - 7.0).abs() < 1.0e-14);
  }
}
