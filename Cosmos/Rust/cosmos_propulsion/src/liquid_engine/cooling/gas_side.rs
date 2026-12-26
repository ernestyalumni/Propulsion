//! What the burnt gas does to the wall at each station of a profile (note,
//! sections 3 to 5, 11 and 12).
//!
//! C++ twin: `Propulsion/LiquidRocketEngine/Cooling/GasSide.h`.

use cosmos_numerical::field::RealField;

use super::adiabatic_wall::{
  adiabatic_wall_temperature, recovery_factor, temperature_ratio_to_stagnation};
use super::bartz::BartzCorrelation;
use super::film_cooling::FilmSlot;
use super::gas_radiation::gas_radiative_heat_flux;
use super::wall_profile::WallProfile;
use super::{fraction, not_negative, positive, CoolingError};
use crate::liquid_engine::thrust_chamber::finite_contraction::
  subsonic_mach_at_area_ratio;
use crate::solid_rocket_motor::compressible_flow::{
  static_to_stagnation_pressure_ratio, supersonic_exit_mach};

/// How far below the throat radius a point of the profile may lie, relative.
const THROAT_RADIUS_TOLERANCE: f64 = 1.0e-9;

/// Heat from the gas, station by station of a `WallProfile`.
pub trait GasSide<T: RealField>
{
  /// Stations this object knows.
  fn station_count(&self) -> usize;

  /// h_g, W/(m^2 K), at a wall temperature in K.
  fn coefficient(&self, station: usize, wall_temperature: T) -> T;

  /// T_aw, K, with the effect of a film if there is one.
  fn adiabatic_wall_temperature(&self, station: usize) -> T;

  /// Heat flux from the gas into the wall by radiation, W/m^2.
  fn radiative_heat_flux(&self, station: usize) -> T;

  /// Static, Pa.
  fn static_pressure(&self, station: usize) -> T;

  /// Convection and radiation, W/m^2, at a wall temperature in K. It has to
  /// fall with the wall temperature.
  fn heat_flux(&self, station: usize, wall_temperature: T) -> T
  {
    self.coefficient(station, wall_temperature)
      * (self.adiabatic_wall_temperature(station) - wall_temperature)
      + self.radiative_heat_flux(station)
  }
}

/// The one-dimensional gas flow at one station.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasStation<T: RealField>
{
  /// Subsonic before the throat, supersonic after it.
  pub mach_number: T,
  /// Area over throat area.
  pub area_ratio: T,
  /// K.
  pub static_temperature: T,
  /// Pa.
  pub static_pressure: T,
  /// Of the wall, or of the film on it, K.
  pub adiabatic_wall_temperature: T,
  /// W/m^2.
  pub radiative_heat_flux: T,
}

/// Bartz's correlation along a profile, with isentropic flow of constant
/// heat capacity ratio.
#[derive(Clone, Debug, PartialEq)]
pub struct BartzGasSide<T: RealField>
{
  correlation: BartzCorrelation<T>,
  stations: Vec<GasStation<T>>,
}

impl<T: RealField> BartzGasSide<T>
{
  /// No radiation and no film. The profile has its throat at zero with the
  /// throat radius of the correlation; it may start or end anywhere.
  pub fn new(profile: &WallProfile<T>, correlation: BartzCorrelation<T>)
    -> Result<Self, CoolingError<T>>
  {
    let one = T::one();
    let gas = correlation.gas();
    let gamma = gas.heat_capacity_ratio;
    let recovery = recovery_factor(gas.prandtl_number);
    let tolerance = T::from_f64(THROAT_RADIUS_TOLERANCE);
    let mut stations = Vec::with_capacity(profile.len());
    for (position, radius) in
      profile.axial_positions().iter().zip(profile.radii())
    {
      let relative_radius = *radius / correlation.throat_radius();
      let is_throat = *position == T::zero();
      if relative_radius < one - tolerance
        || (is_throat && relative_radius > one + tolerance)
      {
        return Err(CoolingError::InvalidInput {
          name: "wall radius against the throat radius", value: *radius });
      }
      let area_ratio = if is_throat
      {
        one
      }
      else
      {
        (relative_radius * relative_radius).maximum(one)
      };
      let mach_number = if *position <= T::zero()
      {
        subsonic_mach_at_area_ratio(area_ratio, gamma)
      }
      else
      {
        supersonic_exit_mach(area_ratio, gamma)
      };
      stations.push(GasStation
      {
        mach_number,
        area_ratio,
        static_temperature: gas.stagnation_temperature
          / temperature_ratio_to_stagnation(gamma, mach_number),
        static_pressure: gas.stagnation_pressure
          * static_to_stagnation_pressure_ratio(mach_number, gamma),
        adiabatic_wall_temperature: adiabatic_wall_temperature(
          gas.stagnation_temperature, gamma, mach_number, recovery),
        radiative_heat_flux: T::zero(),
      });
    }
    Ok(Self { correlation, stations })
  }

  /// Adds the radiation of steam and carbon dioxide, given by their mole
  /// fractions. ESTIMATE; see `gas_radiation`.
  pub fn with_radiation(
    mut self,
    profile: &WallProfile<T>,
    steam_mole_fraction: T,
    carbon_dioxide_mole_fraction: T) -> Result<Self, CoolingError<T>>
  {
    profile.check_count(self.stations.len())?;
    fraction("steam mole fraction", steam_mole_fraction)?;
    fraction("carbon dioxide mole fraction", carbon_dioxide_mole_fraction)?;
    for (station, radius) in self.stations.iter_mut().zip(profile.radii())
    {
      station.radiative_heat_flux = gas_radiative_heat_flux(
        station.static_temperature,
        steam_mole_fraction * station.static_pressure,
        carbon_dioxide_mole_fraction * station.static_pressure,
        *radius);
    }
    Ok(self)
  }

  /// Lays a film on the wall from a slot at station `slot_station` onward: the
  /// adiabatic wall temperature moves toward that of the film. The heat that
  /// the film has taken up is counted with the coefficient of a wall at the
  /// temperature of the film, and with the local circumference. A second slot
  /// farther on takes the wall temperature under the first film as its own
  /// surroundings.
  pub fn with_film(
    mut self,
    profile: &WallProfile<T>,
    slot: &FilmSlot<T>,
    slot_station: usize) -> Result<Self, CoolingError<T>>
  {
    profile.check_count(self.stations.len())?;
    let slot = slot.validated()?;
    let radii = profile.radii();
    let arc_lengths = profile.arc_lengths();
    if slot_station >= radii.len()
    {
      return Err(CoolingError::StationCountMismatch {
        expected: radii.len(), found: slot_station });
    }
    let conductance = |i: usize, station: &GasStation<T>|
      self.correlation.coefficient(
        station.mach_number, station.area_ratio, slot.temperature)
        * radii[i] / radii[slot_station];
    let mut integral = T::zero();
    let mut before = conductance(slot_station, &self.stations[slot_station]);
    for (i, station) in self.stations.iter_mut().enumerate().skip(slot_station)
    {
      let here = conductance(i, station);
      if i > slot_station
      {
        integral = integral + (before + here) / T::from_f64(2.0)
          * (arc_lengths[i] - arc_lengths[i - 1]);
      }
      before = here;
      station.adiabatic_wall_temperature = slot.adiabatic_wall_temperature(
        station.adiabatic_wall_temperature, integral);
    }
    Ok(self)
  }

  /// The gas flow, in the order of the profile.
  pub fn stations(&self) -> &[GasStation<T>] { &self.stations }
}

impl<T: RealField> GasSide<T> for BartzGasSide<T>
{
  fn station_count(&self) -> usize { self.stations.len() }

  fn coefficient(&self, station: usize, wall_temperature: T) -> T
  {
    let flow = &self.stations[station];
    self.correlation.coefficient(
      flow.mach_number, flow.area_ratio, wall_temperature)
  }

  fn adiabatic_wall_temperature(&self, station: usize) -> T
  {
    self.stations[station].adiabatic_wall_temperature
  }

  fn radiative_heat_flux(&self, station: usize) -> T
  {
    self.stations[station].radiative_heat_flux
  }

  fn static_pressure(&self, station: usize) -> T
  {
    self.stations[station].static_pressure
  }
}

/// Coefficients from a measurement or from a calculation of the boundary layer,
/// which do not depend on the wall temperature.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrescribedGasStation<T: RealField>
{
  /// W/(m^2 K).
  pub coefficient: T,
  /// K.
  pub adiabatic_wall_temperature: T,
  /// W/m^2.
  pub radiative_heat_flux: T,
  /// Pa.
  pub static_pressure: T,
}

/// One prescribed state of the gas side per station.
#[derive(Clone, Debug, PartialEq)]
pub struct PrescribedGasSide<T: RealField>
{
  stations: Vec<PrescribedGasStation<T>>,
}

impl<T: RealField> PrescribedGasSide<T>
{
  /// In the order of the profile.
  pub fn new(stations: Vec<PrescribedGasStation<T>>)
    -> Result<Self, CoolingError<T>>
  {
    for station in &stations
    {
      positive("gas-side coefficient", station.coefficient)?;
      positive(
        "adiabatic wall temperature", station.adiabatic_wall_temperature)?;
      not_negative("radiative heat flux", station.radiative_heat_flux)?;
      positive("static pressure of the gas", station.static_pressure)?;
    }
    Ok(Self { stations })
  }
}

impl<T: RealField> GasSide<T> for PrescribedGasSide<T>
{
  fn station_count(&self) -> usize { self.stations.len() }

  fn coefficient(&self, station: usize, _wall_temperature: T) -> T
  {
    self.stations[station].coefficient
  }

  fn adiabatic_wall_temperature(&self, station: usize) -> T
  {
    self.stations[station].adiabatic_wall_temperature
  }

  fn radiative_heat_flux(&self, station: usize) -> T
  {
    self.stations[station].radiative_heat_flux
  }

  fn static_pressure(&self, station: usize) -> T
  {
    self.stations[station].static_pressure
  }
}

#[cfg(test)]
mod tests
{
  use super::super::bartz::NozzleGas;
  use super::super::test_support::{assert_close, chamber_and_nozzle, refused};
  use super::*;

  const GAMMA: f64 = 1.15;

  fn correlation() -> BartzCorrelation<f64>
  {
    let gas = NozzleGas
    {
      stagnation_temperature: 3600.0,
      stagnation_pressure: 1.0e7,
      characteristic_velocity: 1800.0,
      heat_capacity_ratio: GAMMA,
      dynamic_viscosity: 1.05e-4,
      frozen_heat_capacity: 2300.0,
      prandtl_number: 0.63,
      viscosity_exponent: 0.66,
    };
    BartzCorrelation::new(gas, 0.05, 0.047, 1.0).unwrap()
  }

  fn profile() -> WallProfile<f64>
  {
    let (chamber, nozzle) = chamber_and_nozzle(0.05);
    WallProfile::from_chamber(&chamber, &nozzle, 0.2, 10).unwrap()
  }

  /// The same mass flows through every section: p M A (Theta / T_0)^(1/2) is
  /// constant along the nozzle.
  #[test]
  fn flow_conserves_mass_and_stagnation_temperature()
  {
    let profile = profile();
    let side = BartzGasSide::new(&profile, correlation()).unwrap();
    let flow = |i: usize|
    {
      let station = &side.stations()[i];
      station.static_pressure * station.mach_number * station.area_ratio
        / station.static_temperature.sqrt()
    };
    for (i, station) in side.stations().iter().enumerate()
    {
      assert_close(flow(i), flow(30), 1.0e-9);
      let position = profile.axial_positions()[i];
      assert!((station.mach_number - 1.0) * position >= 0.0);
      let theta =
        1.0 + 0.5 * (GAMMA - 1.0) * station.mach_number * station.mach_number;
      assert_close(station.static_temperature * theta, 3600.0, 1.0e-14);
      let recovery = 0.63f64.cbrt();
      assert_close(
        station.adiabatic_wall_temperature,
        station.static_temperature
          + recovery * (3600.0 - station.static_temperature), 1.0e-13);
      assert_eq!(station.radiative_heat_flux, 0.0);
    }
    assert_eq!(side.stations()[30].mach_number, 1.0);
    assert_eq!(side.stations()[30].area_ratio, 1.0);
    // The peak of the coefficient is at the throat.
    assert!((0..side.station_count()).all(|i|
      side.coefficient(i, 800.0) <= side.coefficient(30, 800.0)));
  }

  #[test]
  fn heat_flux_is_convection_and_radiation()
  {
    let profile = profile();
    let dark = BartzGasSide::new(&profile, correlation()).unwrap();
    let bright =
      dark.clone().with_radiation(&profile, 0.5, 0.15).unwrap();
    for i in [0, 20, 30, 45]
    {
      let station = &bright.stations()[i];
      let radiation = gas_radiative_heat_flux(
        station.static_temperature, 0.5 * station.static_pressure,
        0.15 * station.static_pressure, profile.radii()[i]);
      assert!(radiation > 0.0);
      assert_close(
        bright.heat_flux(i, 800.0) - dark.heat_flux(i, 800.0), radiation,
        1.0e-9);
      assert_close(
        dark.heat_flux(i, 800.0),
        dark.coefficient(i, 800.0)
          * (dark.adiabatic_wall_temperature(i) - 800.0), 1.0e-14);
    }
  }

  /// In the cylinder, where nothing changes along the wall, the film sees
  /// h_g s; before the slot nothing happens. A cone gathers the film on a
  /// smaller circumference.
  #[test]
  fn film_cools_what_lies_behind_the_slot()
  {
    let profile = profile();
    let bare = BartzGasSide::new(&profile, correlation()).unwrap();
    let slot = FilmSlot
    {
      mass_flow_per_width: 8.0,
      height: 2.0e-3,
      temperature: 500.0,
      heat_capacity: 3500.0,
      density: 40.0,
      thermal_diffusivity: 1.0e-6,
      gas_velocity: 250.0,
    };
    let film = bare.clone().with_film(&profile, &slot, 3).unwrap();
    let without = bare.adiabatic_wall_temperature(3);
    for i in 0..3
    {
      assert_eq!(film.stations()[i], bare.stations()[i]);
    }
    let coefficient = bare.coefficient(3, 500.0);
    for i in 3..=10
    {
      let length = profile.arc_lengths()[i] - profile.arc_lengths()[3];
      assert_close(
        film.adiabatic_wall_temperature(i),
        slot.adiabatic_wall_temperature(without, coefficient * length),
        1.0e-9);
    }
    assert_eq!(film.adiabatic_wall_temperature(3), 500.0);
    // By hand over the cone, stations 10 to 20.
    let radii = profile.radii();
    let mut integral =
      coefficient * (profile.arc_lengths()[10] - profile.arc_lengths()[3]);
    for i in 11..=20
    {
      let ends = [i - 1, i]
        .map(|j| bare.coefficient(j, 500.0) * radii[j] / radii[0]);
      integral += 0.5 * (ends[0] + ends[1])
        * (profile.arc_lengths()[i] - profile.arc_lengths()[i - 1]);
    }
    assert_close(
      film.adiabatic_wall_temperature(20),
      slot.adiabatic_wall_temperature(
        bare.adiabatic_wall_temperature(20), integral), 1.0e-9);
  }

  /// A film that flows backward, or weighs nothing, is not a film. Before the
  /// check it cooled the wall perfectly or gave NaN.
  #[test]
  fn refuses_a_film_that_cannot_be()
  {
    let profile = profile();
    let side = BartzGasSide::new(&profile, correlation()).unwrap();
    let slot = FilmSlot
    {
      mass_flow_per_width: 8.0,
      height: 2.0e-3,
      temperature: 500.0,
      heat_capacity: 3500.0,
      density: 40.0,
      thermal_diffusivity: 1.0e-6,
      gas_velocity: 250.0,
    };
    assert!(refused(
      side.clone().with_film(
        &profile, &FilmSlot { mass_flow_per_width: -8.0, ..slot }, 0),
      "film mass flow per width"));
    assert!(refused(
      side.clone().with_film(
        &profile, &FilmSlot { density: -40.0, ..slot }, 0), "film density"));
    assert_eq!(
      side.with_film(&profile, &slot, profile.len()).err(),
      Some(CoolingError::StationCountMismatch {
        expected: profile.len(), found: profile.len() }));
  }

  #[test]
  fn refuses_a_profile_of_another_nozzle()
  {
    let points = |throat: f64| WallProfile::new(
      &[[-0.1, 0.08], [0.0, throat], [0.1, 0.08]]).unwrap();
    assert!(BartzGasSide::new(&points(0.05), correlation()).is_ok());
    for throat in [0.049, 0.051]
    {
      assert!(refused(
        BartzGasSide::new(&points(throat), correlation()),
        "wall radius against the throat radius"));
    }
    // A jacket may cover the bell alone.
    let bell = WallProfile::new(&[[0.1, 0.08], [0.2, 0.12]]).unwrap();
    let side = BartzGasSide::new(&bell, correlation()).unwrap();
    assert!(side.stations()[0].mach_number > 1.0);
    let mismatch = side.clone().with_radiation(&points(0.05), 0.5, 0.1);
    assert_eq!(mismatch, Err(CoolingError::StationCountMismatch {
      expected: 3, found: 2 }));
    assert!(refused(
      side.with_radiation(&bell, 1.5, 0.1), "steam mole fraction"));
    let gas = PrescribedGasStation {
      coefficient: 1.0e4, adiabatic_wall_temperature: 3000.0,
      radiative_heat_flux: 0.0, static_pressure: 1.0e6 };
    assert!(PrescribedGasSide::new(vec![gas]).is_ok());
    assert!(refused(
      PrescribedGasSide::new(
        vec![gas, PrescribedGasStation { coefficient: -1.0, ..gas }]),
      "gas-side coefficient"));
    assert!(refused(
      PrescribedGasSide::new(
        vec![PrescribedGasStation { radiative_heat_flux: -1.0, ..gas }]),
      "radiative heat flux"));
  }
}
