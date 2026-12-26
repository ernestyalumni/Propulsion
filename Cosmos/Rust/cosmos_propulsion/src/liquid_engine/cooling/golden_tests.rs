//! Cross-language golden vectors (story 16). The C++ twin writes
//! `golden/cooling_*.tsv` with `tools/emit_cooling_golden.cpp`; every row is
//! computed again here.
//!
//! Three things may differ between the twins:
//!
//! - rounding, a few digits at the end, where both do the same operations;
//! - the state of the coolant, which the propellant twins find in different
//!   ways, and which its heat capacity repeats enlarged;
//! - the number of repetitions of a step. Each ends when temperature and
//!   pressure change by less than 1e-10. If one twin stops a repetition
//!   earlier, a station is off by the part of that which later repetitions
//!   would have removed, and the stations after it carry it on.
//!
//! Enthalpies are compared over c_p T, because their zero is arbitrary.

use super::adiabatic_wall::{adiabatic_wall_temperature, recovery_factor};
use super::bartz::{BartzCorrelation, NozzleGas};
use super::channel_flow::{
  churchill_friction_factor, curvature_factor, roughness_factor, wall_may_boil,
  ChannelFlow, CoolantCorrelation};
use super::cooling_jacket::{
  ChannelSection, CoolantSupply, CoolingJacket, FlowDirection, JacketSolution};
use super::film_cooling::FilmSlot;
use super::fin::fin_efficiency;
use super::gas_radiation::gas_radiative_heat_flux;
use super::gas_side::BartzGasSide;
use super::gas_transport::gas_transport_properties;
use super::radiation_cooling::{
  radiation_equilibrium_temperature, RadiatingWall};
use super::wall_conduction::{grcop_84, WallConductivity};
use super::wall_profile::WallProfile;
use crate::liquid_engine::nozzle::contour::{BellContour, BellContourParameters};
use crate::liquid_engine::propellants::substances::{
  methane, parahydrogen, rocket_propellant_1};
use crate::liquid_engine::propellants::Propellant;
use crate::liquid_engine::thermochemistry::species::SPECIES_COUNT;
use crate::liquid_engine::thrust_chamber::chamber_geometry::ChamberGeometry;

const FUNCTIONS: &str =
  include_str!("../../../../golden/cooling_functions.tsv");
const TRANSPORT: &str =
  include_str!("../../../../golden/cooling_transport.tsv");
const BARTZ: &str = include_str!("../../../../golden/cooling_bartz.tsv");
const CHANNEL: &str = include_str!("../../../../golden/cooling_channel.tsv");
const CASE: &str = include_str!("../../../../golden/cooling_case.tsv");
const MARCH: &str = include_str!("../../../../golden/cooling_march.tsv");

const FUNCTION_TOLERANCE: f64 = 1.0e-13;
const TRANSPORT_TOLERANCE: f64 = 1.0e-13;
const BARTZ_TOLERANCE: f64 = 1.0e-13;
const CHANNEL_TOLERANCE: f64 = 1.0e-10;
const MARCH_TOLERANCE: f64 = 1.0e-8;

fn rows(table: &str) -> impl Iterator<Item = Vec<&str>>
{
  table
    .lines()
    .filter(|line| !line.starts_with('#'))
    .skip(1)
    .map(|line| line.split('\t').collect())
}

fn numbers(fields: &[&str]) -> Vec<f64>
{
  fields.iter().map(|field| field.parse().expect("golden number")).collect()
}

/// The largest difference so far, over a scale.
#[derive(Default)]
struct Worst(f64);

impl Worst
{
  fn check_over(
    &mut self,
    computed: f64,
    golden: f64,
    scale: f64,
    tolerance: f64,
    context: &str)
  {
    let difference = (computed - golden).abs() / scale.abs();
    assert!(
      computed == golden || difference <= tolerance,
      "{context}: rust {computed:e}, c++ {golden:e}, relative {difference:e}");
    if computed != golden
    {
      self.0 = self.0.max(difference);
    }
  }

  fn check(&mut self, computed: f64, golden: f64, tolerance: f64, context: &str)
  {
    self.check_over(computed, golden, golden, tolerance, context);
  }
}

fn burnt_gas() -> NozzleGas<f64>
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

fn film(gas_velocity: f64) -> FilmSlot<f64>
{
  FilmSlot
  {
    mass_flow_per_width: 8.0,
    height: 2.0e-3,
    temperature: 500.0,
    heat_capacity: 3500.0,
    density: 40.0,
    thermal_diffusivity: 1.0e-6,
    gas_velocity,
  }
}

fn function(name: &str, x: &[f64]) -> f64
{
  match name
  {
    "recovery_factor" => recovery_factor(x[0]),
    "adiabatic_wall_temperature" =>
      adiabatic_wall_temperature(x[0], x[1], x[2], x[3]),
    "fin_efficiency" => fin_efficiency(x[0], x[1], x[2], x[3]),
    "gas_radiative_heat_flux" =>
      gas_radiative_heat_flux(x[0], x[1], x[2], x[3]),
    "churchill_friction_factor" => churchill_friction_factor(x[0], x[1]),
    "roughness_factor" => roughness_factor(x[0], x[1], x[2]),
    "curvature_factor" => curvature_factor(x[0], x[1], x[2]),
    "grcop_84_at" => grcop_84().at(x[0]),
    "grcop_84_conducted" => grcop_84().conducted(x[0], x[1]),
    "grcop_84_hot_side_temperature" =>
      grcop_84().hot_side_temperature(x[0], x[1]),
    "film_adiabatic_wall_temperature" =>
    {
      let slot = FilmSlot
      {
        mass_flow_per_width: x[0],
        height: x[1],
        temperature: x[2],
        heat_capacity: x[3],
        density: x[4],
        thermal_diffusivity: x[5],
        gas_velocity: x[6],
      };
      slot.adiabatic_wall_temperature(3400.0, x[7])
    }
    "radiation_equilibrium_temperature" =>
      radiation_equilibrium_temperature(
        |wall| x[0] * (x[1] - wall), x[1],
        &RadiatingWall::new(x[2], x[3], x[4]).unwrap()).unwrap(),
    _ => panic!("no function {name}"),
  }
}

#[test]
fn golden_functions()
{
  let mut worst = Worst::default();
  let mut count = 0;
  for row in rows(FUNCTIONS)
  {
    let x = numbers(&row[1..]);
    worst.check(
      function(row[0], &x), x[8], FUNCTION_TOLERANCE, &row.join(" "));
    count += 1;
  }
  assert_eq!(count, 92);
  println!("functions: worst {:e}", worst.0);
}

#[test]
fn golden_transport()
{
  let mut worst = Worst::default();
  let mut count = 0;
  for row in rows(TRANSPORT)
  {
    let x = numbers(&row);
    let fractions: [f64; SPECIES_COUNT] =
      x[1..=SPECIES_COUNT].try_into().unwrap();
    let found = gas_transport_properties(x[0], &fractions).unwrap();
    let context = format!("mixture of row {count}");
    let golden = &x[SPECIES_COUNT + 1..];
    for (computed, golden) in [
      found.dynamic_viscosity, found.frozen_thermal_conductivity,
      found.covered_mole_fraction].into_iter().zip(golden)
    {
      worst.check(computed, *golden, TRANSPORT_TOLERANCE, &context);
    }
    count += 1;
  }
  assert_eq!(count, 105);
  println!("transport: worst {:e}", worst.0);
}

#[test]
fn golden_bartz()
{
  let mut worst = Worst::default();
  let mut count = 0;
  for row in rows(BARTZ)
  {
    let x = numbers(&row);
    let gas = NozzleGas
    {
      stagnation_temperature: x[0],
      stagnation_pressure: x[1],
      characteristic_velocity: x[2],
      heat_capacity_ratio: x[3],
      dynamic_viscosity: x[4],
      frozen_heat_capacity: x[5],
      prandtl_number: x[6],
      viscosity_exponent: x[7],
    };
    let correlation = BartzCorrelation::new(gas, x[8], x[9], x[10]).unwrap();
    let context = row.join(" ");
    worst.check(
      correlation.property_correction(x[11], x[13]), x[14], BARTZ_TOLERANCE,
      &context);
    worst.check(
      correlation.coefficient(x[11], x[12], x[13]), x[15], BARTZ_TOLERANCE,
      &context);
    count += 1;
  }
  assert_eq!(count, 27);
  println!("bartz: worst {:e}", worst.0);
}

/// By their number in the tables.
fn correlation(number: f64) -> CoolantCorrelation<f64>
{
  [
    CoolantCorrelation::DittusBoelter, CoolantCorrelation::Taylor,
    CoolantCorrelation::Bishop, CoolantCorrelation::Prescribed(8.0e4),
  ][number as usize]
}

fn check_channel<P: Propellant<f64>>(
  fluid: &P,
  x: &[f64],
  worst: &mut Worst,
  context: &str)
{
  let bulk = fluid.state(x[0], x[1]).unwrap();
  let flow = ChannelFlow::new(fluid, bulk, x[2], x[3], x[4]).unwrap();
  let coefficient =
    flow.coefficient(fluid, correlation(x[5]), x[6]).unwrap();
  for (computed, golden) in [
    flow.reynolds_number, flow.prandtl_number, flow.friction_factor,
    flow.roughness_factor, coefficient].into_iter().zip(&x[7..])
  {
    worst.check(computed, *golden, CHANNEL_TOLERANCE, context);
  }
  assert_eq!(wall_may_boil(fluid, &bulk, x[6]), x[12] == 1.0, "{context}");
}

#[test]
fn golden_channel()
{
  let mut worst = Worst::default();
  let mut count = 0;
  for row in rows(CHANNEL)
  {
    let x = numbers(&row[1..]);
    let context = row.join(" ");
    match row[0]
    {
      "methane" =>
        check_channel(&methane().unwrap(), &x, &mut worst, &context),
      "parahydrogen" =>
        check_channel(&parahydrogen().unwrap(), &x, &mut worst, &context),
      _ => check_channel(
        &rocket_propellant_1().unwrap(), &x, &mut worst, &context),
    }
    count += 1;
  }
  assert_eq!(count, 28);
  println!("channel: worst {:e}", worst.0);
}

/// The march of one row of the table of cases; the emitter describes it.
fn march(fluid: &str, x: &[f64]) -> JacketSolution<f64>
{
  let throat_radius = x[2];
  let panels = x[3] as usize;
  let chamber = ChamberGeometry::new(
    std::f64::consts::PI * throat_radius * throat_radius, 2.5,
    f64::to_radians(30.0), 2.0 * throat_radius).unwrap();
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
  let profile = WallProfile::from_chamber(
    &chamber, &nozzle, 4.0 * throat_radius, panels).unwrap();
  let bartz = BartzCorrelation::new(
    burnt_gas(), throat_radius, throat_radius, 1.0).unwrap();
  let mut gas = BartzGasSide::new(&profile, bartz).unwrap();
  if x[6] == 1.0
  {
    gas = gas.with_radiation(&profile, 0.4, 0.1).unwrap();
  }
  if x[5] == 1.0
  {
    gas = gas.with_film(&profile, &film(250.0), panels).unwrap();
  }
  let sections = profile.radii().iter().map(|radius| ChannelSection {
    width: 1.0e-3,
    depth: 0.03 * radius + 1.0e-3,
    liner_thickness: 1.0e-3,
    coolant_enhancement: 1.0,
  }).collect();
  let wall = if x[4] == 0.0
  {
    grcop_84()
  }
  else
  {
    WallConductivity::new(&[[1.0, x[4]], [4000.0, x[4]]]).unwrap()
  };
  let jacket = CoolingJacket::new(
    profile, sections, 160, 5.0e-6, wall, correlation(x[0])).unwrap();
  let direction = if x[1] == 1.0
  {
    FlowDirection::Counterflow
  }
  else
  {
    FlowDirection::CoFlow
  };
  let supply =
    CoolantSupply { mass_flow: x[7], temperature: x[8], pressure: x[9] };
  match fluid
  {
    "methane" => jacket.solve(&gas, &methane().unwrap(), supply, direction),
    "parahydrogen" =>
      jacket.solve(&gas, &parahydrogen().unwrap(), supply, direction),
    _ => jacket.solve(
      &gas, &rocket_propellant_1().unwrap(), supply, direction),
  }.unwrap()
}

#[test]
fn golden_march()
{
  let mut worst = Worst::default();
  let solutions: Vec<JacketSolution<f64>> = rows(CASE).map(|row|
  {
    let x = numbers(&row[1..]);
    let solution = march(row[0], &x);
    let context = row.join(" ");
    worst.check(solution.heat_load, x[10], MARCH_TOLERANCE, &context);
    worst.check(solution.pressure_drop(), x[11], MARCH_TOLERANCE, &context);
    solution
  }).collect();
  assert_eq!(solutions.len(), 5);
  let mut count = 0;
  for row in rows(MARCH)
  {
    let x = numbers(&row);
    let context = format!("case {} station {}", x[0], x[1]);
    let station = &solutions[x[0] as usize].stations[x[1] as usize];
    let bulk = &station.coolant.bulk;
    for (computed, golden) in [
      station.axial_position, station.radius, station.heat_flux,
      station.gas_side_coefficient, station.adiabatic_wall_temperature,
      station.gas_pressure, station.gas_side_wall_temperature,
      station.coolant_side_wall_temperature, bulk.temperature, bulk.pressure,
      bulk.density, station.coolant.friction_factor,
      station.coolant_side_coefficient, station.fin_efficiency,
    ].into_iter().zip(&x[2..])
    {
      worst.check(computed, *golden, MARCH_TOLERANCE, &context);
    }
    worst.check_over(
      station.total_enthalpy, x[16],
      bulk.isobaric_heat_capacity * bulk.temperature, MARCH_TOLERANCE,
      &context);
    worst.check(
      station.heat_per_length, x[17], MARCH_TOLERANCE, &context);
    assert_eq!(station.wall_may_boil, x[18] == 1.0, "{context}");
    count += 1;
  }
  assert_eq!(count, solutions.iter().map(|s| s.stations.len()).sum::<usize>());
  println!("march: worst {:e}", worst.0);
}
