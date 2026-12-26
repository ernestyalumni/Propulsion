//! ESTIMATE of the cooling of a Raptor-class chamber (note, section 15).
//!
//! Published: throat radius 4.362 in, downstream arc 1.309 in, wall angles and
//! area ratio (FAA-hosted report 2019-001b); 300 bar and a mixture ratio of
//! 3.6 from the press. Assumed, because no public document has them: the
//! chamber (contraction ratio 2.5, L* 1 m, 30 degrees, Rao's upstream arc), the
//! jacket (from 0.4 m behind the throat to the injector, 440 channels as wide
//! as their ribs, 6 mm deep at the throat, liner of 0.6 mm GRCop-84, 5 um
//! rough), and its supply (all fuel at 130 K and 750 bar). The numbers show
//! that the pieces work together and how large the uncertainty is, not what
//! the engine does.

use std::f64::consts::PI;

use super::bartz::{BartzCorrelation, NozzleGas};
use super::channel_flow::CoolantCorrelation;
use super::cooling_jacket::{
  ChannelSection, CoolantSupply, CoolingJacket, FlowDirection, JacketSolution};
use super::film_cooling::FilmSlot;
use super::gas_side::BartzGasSide;
use super::test_support::assert_close;
use super::wall_conduction::grcop_84;
use super::wall_profile::WallProfile;
use crate::liquid_engine::nozzle::contour::{BellContour, BellContourParameters};
use crate::liquid_engine::propellants::substances::methane;
use crate::liquid_engine::propellants::Propellant;
use crate::liquid_engine::thermochemistry::equilibrium::CarbonPhase;
use crate::liquid_engine::thermochemistry::reactants::PropellantStream;
use crate::liquid_engine::thermochemistry::rocket_performance::{
  rocket_performance, ExpansionChemistry, NozzleExit};
use crate::liquid_engine::thermochemistry::species::{
  Species, ThermodynamicTable};
use crate::liquid_engine::thrust_chamber::chamber_geometry::ChamberGeometry;

const CHANNEL_COUNT: usize = 440;
const CHAMBER_PRESSURE: f64 = 3.0e7;

struct Estimate
{
  profile: WallProfile<f64>,
  gas_side: BartzGasSide<f64>,
  sections: Vec<ChannelSection<f64>>,
  fuel_flow: f64,
}

/// `panels` steps in each of the five parts of the contour.
fn estimate(panels: usize) -> Estimate
{
  let propellants = PropellantStream::mixed(
    &PropellantStream::liquid_oxygen(), &PropellantStream::liquid_methane(),
    3.6).unwrap();
  let performance = rocket_performance(
    &ThermodynamicTable::<f64>::new(), &propellants, CHAMBER_PRESSURE,
    NozzleExit::AreaRatio(34.34), ExpansionChemistry::Shifting,
    CarbonPhase::GasOnly);
  let velocity = 0.986 * performance.characteristic_velocity;
  // The constant gamma that `flight_engine` uses for this engine.
  let gas =
    NozzleGas::from_chamber_state(&performance.chamber, velocity, 1.135)
      .unwrap();
  // Cantera 3.2.0, gri30.yaml, equilibrium at 300 bar: 3766 K, 1.075e-4 Pa s,
  // Pr 0.637, 2308 J/(kg K).
  assert_close(gas.stagnation_temperature, 3766.0, 2.0e-3);
  assert_close(gas.dynamic_viscosity, 1.075e-4, 0.05);
  assert_close(gas.prandtl_number, 0.637, 0.06);
  assert_close(gas.frozen_heat_capacity, 2308.0, 3.0e-3);

  let throat_radius = 4.362 * 0.0254; // 4.362 in
  let downstream_arc_ratio = 1.309 / 4.362;
  let convergent_angle = f64::to_radians(30.0);
  let nozzle = BellContour::new(BellContourParameters {
    throat_radius,
    expansion_ratio: 34.34,
    length_fraction: 0.757,
    inflection_angle: f64::to_radians(32.0),
    exit_angle: f64::to_radians(6.0),
    convergence_angle: convergent_angle,
    upstream_arc_ratio: 1.5,
    downstream_arc_ratio,
  }).unwrap();
  let throat_area = PI * throat_radius * throat_radius;
  let chamber = ChamberGeometry::from_characteristic_length(
    throat_area, 2.5, convergent_angle, 1.0).unwrap();
  let profile =
    WallProfile::from_chamber(&chamber, &nozzle, 0.4, panels).unwrap();
  // The mean of the two arcs stands for the curvature at the throat.
  let curvature_radius = 0.5 * (1.5 + downstream_arc_ratio) * throat_radius;
  let correlation =
    BartzCorrelation::new(gas, throat_radius, curvature_radius, 1.0).unwrap();
  let fractions = &performance.chamber.composition.mole_fractions;
  let gas_side = BartzGasSide::new(&profile, correlation).unwrap()
    .with_radiation(
      &profile, fractions[Species::Water.index()],
      fractions[Species::CarbonDioxide.index()]).unwrap();
  let liner_thickness = 0.6e-3;
  let sections = profile.radii().iter().map(|radius| ChannelSection {
    width: PI * (radius + liner_thickness) / CHANNEL_COUNT as f64,
    depth: 6.0e-3 + 0.03 * (radius - throat_radius),
    liner_thickness,
    coolant_enhancement: 1.0,
  }).collect();
  Estimate {
    profile,
    gas_side,
    sections,
    fuel_flow: CHAMBER_PRESSURE * throat_area / velocity / 4.6,
  }
}

impl Estimate
{
  fn solve(
    &self,
    gas_side: &BartzGasSide<f64>,
    correlation: CoolantCorrelation<f64>) -> JacketSolution<f64>
  {
    let jacket = CoolingJacket::new(
      self.profile.clone(), self.sections.clone(), CHANNEL_COUNT, 5.0e-6,
      grcop_84(), correlation).unwrap();
    let supply = CoolantSupply {
      mass_flow: self.fuel_flow, temperature: 130.0, pressure: 7.5e7 };
    jacket.solve(
      gas_side, &methane().unwrap(), supply, FlowDirection::Counterflow)
      .unwrap()
  }
}

/// Throat flux of 150 to 170 MW/m^2, and a wall whose temperature depends on
/// the coolant correlation by more than 150 K.
#[test]
fn chamber_survives_on_paper()
{
  let estimate = estimate(8);
  let mut hottest = Vec::new();
  for correlation in [
    CoolantCorrelation::DittusBoelter, CoolantCorrelation::Bishop,
    CoolantCorrelation::Taylor]
  {
    let solution = estimate.solve(&estimate.gas_side, correlation);
    let throat = &solution.stations[24];
    println!(
      "{correlation:?}: {:.1} MW, {:.0} bar, out {:.0} K, hottest {:.0} K at \
       {:.3} m; throat {:.0} MW/m^2, h_g {:.0}, walls {:.0} and {:.0} K, bulk \
       {:.0} K, {:.0} m/s, h_c {:.0}, fin {:.2}",
      solution.heat_load / 1.0e6, solution.pressure_drop() / 1.0e5,
      solution.outlet().coolant.bulk.temperature,
      solution.hottest_station().gas_side_wall_temperature,
      solution.hottest_station().axial_position, throat.heat_flux / 1.0e6,
      throat.gas_side_coefficient, throat.gas_side_wall_temperature,
      throat.coolant_side_wall_temperature, throat.coolant.bulk.temperature,
      throat.coolant.velocity(), throat.coolant_side_coefficient,
      throat.fin_efficiency);
    assert_eq!(throat.axial_position, 0.0);
    assert!(throat.heat_flux > 1.4e8 && throat.heat_flux < 1.8e8);
    // Sutton p. 286: 0.5 to 5 percent of the energy that the propellants
    // release goes into the walls. Methane has 50.0 MJ/kg.
    let share = solution.heat_load / (5.0e7 * estimate.fuel_flow);
    assert!(share > 0.005 && share < 0.05, "{share}");
    assert!(solution.pressure_drop() > 2.0e7);
    assert!(solution.outlet().coolant.bulk.pressure > CHAMBER_PRESSURE);
    assert!(solution.stations.iter().all(|station| !station.wall_may_boil));
    let load = throat.wall_load().unwrap();
    assert!(load.net_pressure() > 3.0e7);
    hottest.push(solution.hottest_station().gas_side_wall_temperature);
    assert!(
      solution.hottest_station().axial_position.abs() < 0.03,
      "the hottest wall is at the throat");
  }
  assert!(hottest[2] - hottest[0] > 150.0, "{hottest:?}");
}

/// Five percent of the fuel, already as warm as the coolant that leaves, as a
/// film from the injector: it cools the chamber and is spent before the
/// throat.
#[test]
fn film_helps_the_chamber_more_than_the_throat()
{
  let estimate = estimate(8);
  let correlation = CoolantCorrelation::DittusBoelter;
  let bare = estimate.solve(&estimate.gas_side, correlation);
  let state = methane::<f64>().unwrap().state(325.0, CHAMBER_PRESSURE).unwrap();
  let transport = methane::<f64>().unwrap().transport_properties(&state);
  let slot = FilmSlot
  {
    mass_flow_per_width: 0.05 * estimate.fuel_flow
      / (2.0 * PI * estimate.profile.radii()[0]),
    height: 0.5e-3,
    temperature: state.temperature,
    heat_capacity: state.isobaric_heat_capacity,
    density: state.density,
    thermal_diffusivity: transport.thermal_conductivity
      / (state.density * state.isobaric_heat_capacity),
    gas_velocity: 290.0,
  }.validated().unwrap();
  let gas_side = estimate.gas_side.clone()
    .with_film(&estimate.profile, &slot, 0).unwrap();
  let film = estimate.solve(&gas_side, correlation);
  println!("film: {:.1} MW instead of {:.1} MW, hottest {:.0} K, throat T_aw \
    {:.0} K instead of {:.0} K, film {:.0} m/s",
    film.heat_load / 1.0e6, bare.heat_load / 1.0e6,
    film.hottest_station().gas_side_wall_temperature,
    film.stations[24].adiabatic_wall_temperature,
    bare.stations[24].adiabatic_wall_temperature, slot.film_velocity());
  let saved = |i: usize|
    1.0 - film.stations[i].heat_flux / bare.stations[i].heat_flux;
  assert!(saved(1) > 0.5, "{}", saved(1));
  assert!(saved(24) < 0.2 && saved(24) > 0.0, "{}", saved(24));
  assert!(film.heat_load < bare.heat_load);
}
