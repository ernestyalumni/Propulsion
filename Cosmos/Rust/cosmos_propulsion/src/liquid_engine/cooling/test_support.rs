//! Fluids and chambers for the tests of this module.

use super::CoolingError;
use crate::liquid_engine::nozzle::contour::{BellContour, BellContourParameters};
use crate::liquid_engine::propellants::{
  EquilibriumState, FluidState, Phase, Propellant, PropellantError,
  TransportProperties};
use crate::liquid_engine::thrust_chamber::chamber_geometry::ChamberGeometry;

/// A chamber of contraction ratio 2.5 with a cylinder of 0.1 m and a cone of 30
/// degrees, and an 80 % bell of area ratio 20 with Rao's arcs.
pub fn chamber_and_nozzle(throat_radius: f64)
  -> (ChamberGeometry<f64>, BellContour<f64>)
{
  let chamber = ChamberGeometry::new(
    std::f64::consts::PI * throat_radius * throat_radius, 2.5,
    f64::to_radians(30.0), 0.1).unwrap();
  let nozzle = BellContour::new(BellContourParameters {
    throat_radius,
    expansion_ratio: 20.0,
    length_fraction: 0.8,
    inflection_angle: f64::to_radians(30.0),
    exit_angle: f64::to_radians(9.0),
    convergence_angle: f64::to_radians(30.0),
    upstream_arc_ratio: 1.5,
    downstream_arc_ratio: 0.382,
  }).unwrap();
  (chamber, nozzle)
}

/// An incompressible liquid with constant properties, for which the march has
/// a closed solution: h = c (T - 300 K) + p / rho.
#[derive(Clone, Copy, Debug)]
pub struct ConstantLiquid
{
  pub density: f64,
  pub heat_capacity: f64,
  pub dynamic_viscosity: f64,
  pub thermal_conductivity: f64,
}

impl Propellant<f64> for ConstantLiquid
{
  fn state(&self, temperature: f64, pressure: f64)
    -> Result<FluidState<f64>, PropellantError<f64>>
  {
    let energy = self.heat_capacity * (temperature - 300.0);
    Ok(FluidState {
      phase: Phase::Liquid,
      temperature,
      pressure,
      density: self.density,
      specific_internal_energy: energy,
      specific_enthalpy: energy + pressure / self.density,
      specific_entropy: self.heat_capacity * (temperature / 300.0).ln(),
      isochoric_heat_capacity: self.heat_capacity,
      isobaric_heat_capacity: self.heat_capacity,
      speed_of_sound: 1.0e6,
      pressure_density_derivative: 1.0e12,
      pressure_temperature_derivative: 0.0,
    })
  }

  fn state_at_enthalpy(&self, specific_enthalpy: f64, pressure: f64)
    -> Result<EquilibriumState<f64>, PropellantError<f64>>
  {
    let energy = specific_enthalpy - pressure / self.density;
    self.state(300.0 + energy / self.heat_capacity, pressure)
      .map(EquilibriumState::SinglePhase)
  }

  fn state_at_entropy(&self, _entropy: f64, _pressure: f64)
    -> Result<EquilibriumState<f64>, PropellantError<f64>>
  {
    Err(PropellantError::DidNotConverge)
  }

  fn isentropic_enthalpy(&self, _entropy: f64, _pressure: f64)
    -> Result<f64, PropellantError<f64>>
  {
    Err(PropellantError::DidNotConverge)
  }

  fn vapor_pressure(&self, _temperature: f64)
    -> Result<f64, PropellantError<f64>>
  {
    Ok(1.0)
  }

  fn transport_properties(&self, _state: &FluidState<f64>)
    -> TransportProperties<f64>
  {
    TransportProperties {
      dynamic_viscosity: self.dynamic_viscosity,
      thermal_conductivity: self.thermal_conductivity,
    }
  }
}

pub fn assert_close(found: f64, expected: f64, relative_tolerance: f64)
{
  assert!(
    (found - expected).abs() <= relative_tolerance * expected.abs(),
    "found {found:e}, expected {expected:e}, relative difference {:e}",
    (found / expected - 1.0).abs());
}

/// Whether an input was refused by the name of `name`.
pub fn refused<V>(result: Result<V, CoolingError<f64>>, name: &str) -> bool
{
  matches!(
    result, Err(CoolingError::InvalidInput { name: found, .. })
      if found == name)
}
