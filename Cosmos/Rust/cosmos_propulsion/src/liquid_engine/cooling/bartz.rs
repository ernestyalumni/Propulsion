//! Bartz's closed form of the gas-side heat transfer coefficient, in units
//! where force is not a separate unit (note, section 4).
//!
//! Bartz, NASA CR-62615, Eqs. 47 to 50; Sutton 9e Eq. 8-22 (p. 314), whose
//! density ratio, as scanned, lacks the exponent 0.8.
//! C++ twin: `Propulsion/LiquidRocketEngine/Cooling/Bartz.h`.

use cosmos_numerical::field::RealField;

use super::adiabatic_wall::temperature_ratio_to_stagnation;
use super::gas_transport::gas_transport_properties;
use super::{not_negative, positive, CoolingError};
use crate::liquid_engine::thermochemistry::gas_state::GasState;

/// Fitted by Bartz to boundary-layer solutions, with properties at the mean of
/// wall and free-stream temperature.
pub const BARTZ_CONSTANT: f64 = 0.026;

/// The lower of the two temperatures between which the exponent of the
/// viscosity is taken, over the stagnation temperature. Chosen: about the mean
/// of wall and free stream at a cooled throat.
pub const COLD_VISCOSITY_TEMPERATURE_RATIO: f64 = 0.6;

/// What fixes the burnt gas for heat transfer. Reference state: at rest in the
/// chamber, with the composition frozen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NozzleGas<T: RealField>
{
  /// K.
  pub stagnation_temperature: T,
  /// p_c at the nozzle entrance, Pa.
  pub stagnation_pressure: T,
  /// c* as delivered, m/s: p_c A_t over the mass flow.
  pub characteristic_velocity: T,
  /// The constant gamma of the expansion.
  pub heat_capacity_ratio: T,
  /// At the stagnation temperature, Pa s.
  pub dynamic_viscosity: T,
  /// At constant pressure and composition, J/(kg K).
  pub frozen_heat_capacity: T,
  /// With frozen heat capacity and frozen conductivity.
  pub prandtl_number: T,
  /// omega in mu ~ T^omega.
  pub viscosity_exponent: T,
}

impl<T: RealField> NozzleGas<T>
{
  /// The gas of an equilibrium calculation of the chamber, with c* in m/s and
  /// the heat capacity ratio that the expansion is to be described with.
  pub fn from_chamber_state(
    chamber: &GasState<T>,
    characteristic_velocity: T,
    heat_capacity_ratio: T) -> Result<Self, CoolingError<T>>
  {
    if !chamber.is_converged()
    {
      return Err(CoolingError::GasStateNotConverged);
    }
    let fractions = &chamber.composition.mole_fractions;
    let hot = gas_transport_properties(chamber.temperature, fractions)?;
    let ratio = T::from_f64(COLD_VISCOSITY_TEMPERATURE_RATIO);
    let cold =
      gas_transport_properties(ratio * chamber.temperature, fractions)?;
    Self
    {
      stagnation_temperature: chamber.temperature,
      stagnation_pressure: chamber.pressure,
      characteristic_velocity,
      heat_capacity_ratio,
      dynamic_viscosity: hot.dynamic_viscosity,
      frozen_heat_capacity: chamber.frozen_heat_capacity,
      prandtl_number: hot.frozen_prandtl_number(chamber.frozen_heat_capacity),
      viscosity_exponent:
        (cold.dynamic_viscosity / hot.dynamic_viscosity).natural_logarithm()
          / ratio.natural_logarithm(),
    }.validated()
  }

  /// This gas, if every number is in its domain.
  pub fn validated(self) -> Result<Self, CoolingError<T>>
  {
    positive("stagnation temperature", self.stagnation_temperature)?;
    positive("stagnation pressure", self.stagnation_pressure)?;
    positive("characteristic velocity", self.characteristic_velocity)?;
    positive("heat capacity ratio - 1", self.heat_capacity_ratio - T::one())?;
    positive("viscosity", self.dynamic_viscosity)?;
    positive("heat capacity", self.frozen_heat_capacity)?;
    positive("Prandtl number", self.prandtl_number)?;
    not_negative("viscosity exponent", self.viscosity_exponent)?;
    // From 4 on the coefficient would rise with the temperature of the wall.
    positive("4 - viscosity exponent",
      T::from_f64(4.0) - self.viscosity_exponent)?;
    Ok(self)
  }
}

/// Bartz's correlation for one nozzle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BartzCorrelation<T: RealField>
{
  gas: NozzleGas<T>,
  throat_radius: T,
  /// B of the note, with the multiplier, W/(m^2 K).
  throat_coefficient: T,
}

impl<T: RealField> BartzCorrelation<T>
{
  /// Throat radius and radius of curvature of the wall at the throat in an
  /// axial plane, both in m. `multiplier` calibrates the coefficient against a
  /// measurement; one is the published correlation (note, section 4.4).
  pub fn new(
    gas: NozzleGas<T>,
    throat_radius: T,
    throat_curvature_radius: T,
    multiplier: T) -> Result<Self, CoolingError<T>>
  {
    let gas = gas.validated()?;
    positive("throat radius", throat_radius)?;
    positive("throat curvature radius", throat_curvature_radius)?;
    positive("multiplier of the gas-side coefficient", multiplier)?;
    let throat_diameter = T::from_f64(2.0) * throat_radius;
    let fifth = T::from_f64(0.2);
    let throat_coefficient = multiplier * T::from_f64(BARTZ_CONSTANT)
      * (gas.dynamic_viscosity / throat_diameter).power(fifth)
      * gas.frozen_heat_capacity
      / gas.prandtl_number.power(T::from_f64(0.6))
      * (gas.stagnation_pressure / gas.characteristic_velocity)
        .power(T::from_f64(0.8))
      * (throat_diameter / throat_curvature_radius).power(T::from_f64(0.1));
    Ok(Self { gas, throat_radius, throat_coefficient })
  }

  /// What the coefficient was made for.
  pub fn gas(&self) -> &NozzleGas<T> { &self.gas }
  /// m.
  pub fn throat_radius(&self) -> T { self.throat_radius }

  /// sigma: density and viscosity at the mean of the wall temperature, in K,
  /// and the free-stream temperature, against density in the free stream and
  /// viscosity at stagnation.
  pub fn property_correction(&self, mach_number: T, wall_temperature: T) -> T
  {
    let omega = self.gas.viscosity_exponent;
    let fifth = T::from_f64(0.2);
    let theta = temperature_ratio_to_stagnation(
      self.gas.heat_capacity_ratio, mach_number);
    let mean_over_static = (wall_temperature
      / self.gas.stagnation_temperature * theta + T::one())
      / T::from_f64(2.0);
    T::one()
      / (mean_over_static.power(T::from_f64(0.8) - omega * fifth)
        * theta.power(omega * fifth))
  }

  /// h_g, W/(m^2 K), where the Mach number and the area over the throat area
  /// are these and the wall has this temperature in K.
  pub fn coefficient(
    &self,
    mach_number: T,
    area_ratio: T,
    wall_temperature: T) -> T
  {
    self.throat_coefficient / area_ratio.power(T::from_f64(0.9))
      * self.property_correction(mach_number, wall_temperature)
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::liquid_engine::thermochemistry::equilibrium::CarbonPhase;
  use crate::liquid_engine::thermochemistry::reactants::PropellantStream;
  use crate::liquid_engine::thermochemistry::rocket_performance::{
    rocket_performance, ExpansionChemistry, NozzleExit};
  use crate::liquid_engine::thermochemistry::species::ThermodynamicTable;
  use crate::liquid_engine::thermochemistry::SolutionStatus;

  fn gas() -> NozzleGas<f64>
  {
    NozzleGas
    {
      stagnation_temperature: 3600.0,
      stagnation_pressure: 1.0e7,
      characteristic_velocity: 1800.0,
      heat_capacity_ratio: 1.15,
      dynamic_viscosity: 1.05e-4,
      frozen_heat_capacity: 2300.0,
      prandtl_number: 0.63,
      viscosity_exponent: 0.66,
    }
  }

  /// From burnt oxygen and methane: the power law of the viscosity goes through
  /// the values at T_0 and at 0.6 T_0, and is within 0.3 percent of the
  /// mixture rule between them. All properties are those of the gas at rest,
  /// with its composition frozen.
  #[test]
  fn gas_of_a_combustion_chamber()
  {
    let propellants = PropellantStream::mixed(
      &PropellantStream::liquid_oxygen(), &PropellantStream::liquid_methane(),
      3.2).unwrap();
    let chamber = rocket_performance(
      &ThermodynamicTable::<f64>::new(), &propellants, 1.0e7,
      NozzleExit::AreaRatio(20.0), ExpansionChemistry::Shifting,
      CarbonPhase::GasOnly).chamber;
    let gas = NozzleGas::from_chamber_state(&chamber, 1800.0, 1.15).unwrap();
    let transport = |temperature: f64| gas_transport_properties(
      temperature, &chamber.composition.mole_fractions).unwrap();
    let hot = transport(chamber.temperature);
    assert_eq!(gas.stagnation_temperature, chamber.temperature);
    assert_eq!(gas.stagnation_pressure, 1.0e7);
    assert_eq!(gas.characteristic_velocity, 1800.0);
    assert_eq!(gas.dynamic_viscosity, hot.dynamic_viscosity);
    assert_eq!(gas.frozen_heat_capacity, chamber.frozen_heat_capacity);
    assert!(chamber.heat_capacity > 1.5 * chamber.frozen_heat_capacity);
    let diffusivity_ratio = hot.dynamic_viscosity
      * chamber.frozen_heat_capacity / hot.frozen_thermal_conductivity;
    assert!((gas.prandtl_number / diffusivity_ratio - 1.0).abs() < 1.0e-14);
    for (share, tolerance) in [(1.0, 1.0e-14), (0.6, 1.0e-13), (0.8, 3.0e-3)]
    {
      let power_law =
        gas.dynamic_viscosity * f64::powf(share, gas.viscosity_exponent);
      let found = transport(share * chamber.temperature).dynamic_viscosity;
      assert!((power_law / found - 1.0).abs() < tolerance, "{share}");
    }
    let stuck = GasState { status: SolutionStatus::NotConverged, ..chamber };
    assert_eq!(
      NozzleGas::from_chamber_state(&stuck, 1800.0, 1.15),
      Err(CoolingError::GasStateNotConverged));
  }

  /// The closed form has to be the film-temperature pipe law it was derived
  /// from, with every property at the mean temperature and the local diameter,
  /// velocity and density of the isentropic flow (note, Eq. 4.1).
  #[test]
  fn closed_form_is_the_pipe_law_at_the_mean_temperature()
  {
    let gas = gas();
    let radius = 0.06;
    let curvature = 0.05;
    let correlation =
      BartzCorrelation::new(gas, radius, curvature, 1.0).unwrap();
    for (mach, area_ratio, wall) in
      [(0.2, 2.96, 700.0), (1.0, 1.0, 900.0), (2.4, 4.1, 600.0)]
    {
      let theta = 1.0 + 0.075 * mach * mach;
      let static_temperature = 3600.0 / theta;
      let mean = 0.5 * (static_temperature + wall);
      let diameter = 0.12 * f64::sqrt(area_ratio);
      let mass_flux = 1.0e7 / 1800.0 / area_ratio;
      let viscosity = 1.05e-4 * f64::powf(mean / 3600.0, 0.66);
      let reynolds =
        mass_flux * static_temperature / mean * diameter / viscosity;
      let conductivity = viscosity * 2300.0 / 0.63;
      let expected = 0.026 * reynolds.powf(0.8) * 0.63f64.powf(0.4)
        * conductivity / diameter * (0.12f64 / 0.05).powf(0.1);
      let found = correlation.coefficient(mach, area_ratio, wall);
      assert!((found / expected - 1.0).abs() < 1.0e-13);
    }
  }

  /// The same coefficient from the form in inches, pounds and Btu, where the
  /// pressure needs the factor g_c = 32.174 lbm ft/(lbf s^2) (note, 4.3).
  #[test]
  fn american_units_give_the_same_coefficient()
  {
    let correlation = BartzCorrelation::new(gas(), 0.06, 0.05, 1.0).unwrap();
    let pound = 0.45359237;
    let inch = 0.0254;
    let foot = 0.3048;
    let btu = 1055.05585262;
    let pound_force = pound * 9.80665;
    let diameter = 0.12 / inch;
    let viscosity = 1.05e-4 * inch / pound; // lbm/(in s)
    let heat_capacity = 2300.0 * pound / btu / 1.8; // Btu/(lbm F)
    let pressure = 1.0e7 * inch * inch / pound_force; // psia
    let velocity = 1800.0 / foot; // ft/s
    let sigma = correlation.property_correction(1.0, 800.0);
    let coefficient = 0.026 / f64::powf(diameter, 0.2)
      * (f64::powf(viscosity, 0.2) * heat_capacity / 0.63f64.powf(0.6))
      * f64::powf(pressure * 32.174 / velocity, 0.8)
      * f64::powf(diameter / (0.05 / inch), 0.1)
      * sigma; // Btu/(in^2 s F)
    let si = coefficient * btu / (inch * inch) * 1.8;
    assert!((1055.05585 / (inch * inch) * 1.8 / 2.943612e6 - 1.0).abs() < 1e-6);
    let found = correlation.coefficient(1.0, 1.0, 800.0);
    // 32.174 has five figures.
    assert!((found / si - 1.0).abs() < 2.0e-6);
  }

  /// The exponents 0.68 and 0.12 of the literature are those of omega = 0.6.
  #[test]
  fn property_correction_has_the_usual_exponents()
  {
    let gas = NozzleGas { viscosity_exponent: 0.6, ..gas() };
    let correlation = BartzCorrelation::new(gas, 0.06, 0.05, 1.0).unwrap();
    let theta = 1.0 + 0.075 * 1.7 * 1.7;
    let usual = 1.0
      / (f64::powf(0.5 * 900.0 / 3600.0 * theta + 0.5, 0.68)
        * f64::powf(theta, 0.12));
    let found = correlation.property_correction(1.7, 900.0);
    assert!((found / usual - 1.0).abs() < 1.0e-14);
    // Gas at rest beside a wall of its own temperature needs no correction.
    assert!((correlation.property_correction(0.0, 3600.0) - 1.0).abs() < 1e-15);
  }

  /// Sutton's Eq. 8-22 as scanned, without the exponent on the density ratio,
  /// is 10 percent high at a cooled throat (note, section 0).
  #[test]
  fn missing_exponent_of_the_book_matters()
  {
    let gas = gas();
    let theta: f64 = 1.075;
    let mean_over_static: f64 = 0.5 * (800.0 / 3600.0 * theta + 1.0);
    let excess = mean_over_static.powf(-0.2);
    assert!(excess > 1.09 && excess < 1.11, "{excess}");
    assert!(gas.validated().is_ok());
  }

  /// Two chambers of the same gas: the flux density of mass counts with 0.8,
  /// the size with -0.2, the contraction with 0.9.
  #[test]
  fn scales_with_pressure_size_and_area()
  {
    let base = BartzCorrelation::new(gas(), 0.06, 0.05, 1.0).unwrap();
    let reference = base.coefficient(1.0, 1.0, 800.0);
    let pressed = NozzleGas { stagnation_pressure: 3.0e7, ..gas() };
    let pressed = BartzCorrelation::new(pressed, 0.06, 0.05, 1.0).unwrap();
    let larger = BartzCorrelation::new(gas(), 0.12, 0.10, 1.0).unwrap();
    let ratio = |found: f64| found / reference;
    let close = |a: f64, b: f64| (a / b - 1.0).abs() < 1.0e-13;
    assert!(close(
      ratio(pressed.coefficient(1.0, 1.0, 800.0)), 3.0f64.powf(0.8)));
    assert!(close(
      ratio(larger.coefficient(1.0, 1.0, 800.0)), 2.0f64.powf(-0.2)));
    assert!(close(
      ratio(base.coefficient(1.0, 4.0, 800.0)), 4.0f64.powf(-0.9)));
    let calibrated = BartzCorrelation::new(gas(), 0.06, 0.05, 0.8).unwrap();
    assert!(close(ratio(calibrated.coefficient(1.0, 1.0, 800.0)), 0.8));
  }

  #[test]
  fn refuses_what_is_not_a_gas()
  {
    let refused = |gas: NozzleGas<f64>|
      matches!(gas.validated(), Err(CoolingError::InvalidInput { .. }));
    assert!(refused(NozzleGas { stagnation_temperature: 0.0, ..gas() }));
    assert!(refused(NozzleGas { stagnation_pressure: f64::NAN, ..gas() }));
    assert!(refused(NozzleGas { characteristic_velocity: -1.0, ..gas() }));
    assert!(refused(NozzleGas { heat_capacity_ratio: 1.0, ..gas() }));
    assert!(refused(NozzleGas { dynamic_viscosity: 0.0, ..gas() }));
    assert!(refused(NozzleGas { frozen_heat_capacity: 0.0, ..gas() }));
    assert!(refused(NozzleGas { prandtl_number: 0.0, ..gas() }));
    assert!(refused(NozzleGas { viscosity_exponent: -0.1, ..gas() }));
    assert!(refused(NozzleGas { viscosity_exponent: 4.0, ..gas() }));
    for (radius, curvature, multiplier) in
      [(0.0, 0.05, 1.0), (0.06, f64::INFINITY, 1.0), (0.06, 0.05, 0.0)]
    {
      assert!(
        BartzCorrelation::new(gas(), radius, curvature, multiplier).is_err());
    }
  }
}
