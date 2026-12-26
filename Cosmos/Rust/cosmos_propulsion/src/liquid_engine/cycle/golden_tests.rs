//! Cross-language golden vectors (story 16). The C++ twin writes
//! `golden/cycle_*.tsv` with `tools/emit_cycle_golden.cpp`; every row is
//! computed again here.
//!
//! The tolerances have their reasons:
//!
//! - `shaft`, `pump` and `turbine` are single roots of the same functions. They
//!   differ by rounding and by the tolerance of Brent's method, and an
//!   enthalpy difference of a small part of the enthalpy enlarges that.
//! - A balance ends when its residuals are below 1e-10. At a chamber pressure
//!   near the power limit a pressure answers a shaft power many times as
//!   strongly, so the pressures of the twins may differ by more than that.
//! - The highest chamber pressure is an extreme, found to 1e-5 in the path
//!   parameter `s`. It is itself good to the square of that, but the pump
//!   pressures there move in proportion to `s`. The twins take the same steps,
//!   so the tolerance there is a tenth of what the search promises.
//! - An influence coefficient is a central difference with a step of 1e-4, so
//!   the 1e-13 of the states becomes 1e-9 in it.

use super::super::nozzle::separation::SeparationCriterion;
use super::super::thermochemistry::reactants::PropellantStream;
use super::super::thermochemistry::species::Species;
use super::super::turbopump::pump::PumpCharacteristic;
use super::super::turbopump::turbine_stage::TurbineStage;
use super::components::Efficiencies;
use super::design_balance::design_balance;
use super::engine::{Cycle, EngineSpecification, TurbineDuty};
use super::fixed_hardware::{FixedHardware, HardwareModel, Parameter};
use super::flight::{flight_engine, ThrottleBehavior};
use super::highest_pressure::{highest_chamber_pressure, Bound};
use super::propellant_feed::PropellantFeed;
use super::raptor_class::{
  Assumptions, MethaneAndOxygen, LOWEST_THRUST_FRACTION, RAPTOR_2, RAPTOR_3,
  RAPTOR_3_VACUUM};
use super::shaft_limit::ClosedShaft;
use super::test_support::{engine, pumped_cycles, Materials};
use super::turbine_gas::{burn, BurnerChemistry, GasModel, MainComponent};
use super::Drive;

const SHAFT: &str = include_str!("../../../../golden/cycle_shaft.tsv");
const PUMP: &str = include_str!("../../../../golden/cycle_pump.tsv");
const TURBINE: &str = include_str!("../../../../golden/cycle_turbine.tsv");
const BALANCE: &str = include_str!("../../../../golden/cycle_balance.tsv");
const LIMIT: &str = include_str!("../../../../golden/cycle_limit.tsv");
const CORNER: &str = include_str!("../../../../golden/cycle_corner.tsv");
const INFLUENCE: &str = include_str!("../../../../golden/cycle_influence.tsv");
const RAPTOR: &str = include_str!("../../../../golden/cycle_raptor.tsv");

const SHAFT_TOLERANCE: f64 = 1.0e-12;
const PUMP_TOLERANCE: f64 = 1.0e-11;
const TURBINE_TOLERANCE: f64 = 1.0e-11;
const BALANCE_TOLERANCE: f64 = 1.0e-9;
const LIMIT_TOLERANCE: f64 = 1.0e-8;
const DISCHARGE_AT_LIMIT_TOLERANCE: f64 = 1.0e-6;
/// Absolute: a coefficient can be zero.
const INFLUENCE_TOLERANCE: f64 = 1.0e-7;
const RAPTOR_TOLERANCE: f64 = 1.0e-9;

/// To which the equations of state are declared to hold in the tables, Pa.
const DECLARED_PRESSURE: f64 = 4.0e8;

fn rows(table: &str) -> impl Iterator<Item = Vec<f64>> + '_
{
  table
    .lines()
    .filter(|line| !line.starts_with('#'))
    .skip(1)
    .map(|line| line.split('\t')
      .map(|field| field.parse().expect("golden number")).collect())
}

/// The largest relative difference so far.
#[derive(Default)]
struct Worst(f64);

impl Worst
{
  fn check_over(
    &mut self, computed: f64, golden: f64, scale: f64, tolerance: f64,
    context: &str)
  {
    if computed == golden
    {
      return;
    }
    let difference = (computed - golden).abs() / scale.abs();
    assert!(
      difference <= tolerance,
      "{context}: rust {computed:e}, c++ {golden:e}, relative {difference:e}");
    self.0 = self.0.max(difference);
  }

  fn check_all(
    &mut self, computed: &[f64], golden: &[f64], tolerance: f64, context: &str)
  {
    assert_eq!(computed.len(), golden.len(), "{context}");
    for (k, (&mine, &theirs)) in computed.iter().zip(golden).enumerate()
    {
      self.check_over(
        mine, theirs, theirs, tolerance, &format!("{context}, value {k}"));
    }
  }
}

/// The engine of `test_support` for the cycle of this number. The fuel of the
/// expander takes up more heat, as in all its tests.
fn methane_engine(materials: &Materials, cycle: usize)
  -> EngineSpecification<'_, f64>
{
  let cycle = pumped_cycles()[cycle];
  let mut engine = materials.methane_engine(cycle);
  if matches!(cycle, Cycle::Expander { .. })
  {
    engine.jacket_heat.per_propellant = 2.6e5;
  }
  engine
}

/// Mixture ratio, both pressures, both temperatures and power, or six zeros.
fn turbine_columns(turbine: &Option<TurbineDuty<f64>>) -> [f64; 6]
{
  turbine.map_or([0.0; 6], |turbine| [
    turbine.mixture_ratio, turbine.inlet.pressure, turbine.outlet.pressure,
    turbine.inlet.temperature, turbine.outlet.temperature, turbine.power()])
}

#[test]
fn shaft_matches_cpp()
{
  let mut worst = Worst::default();
  let mut count = 0;
  for row in rows(SHAFT)
  {
    let shaft = ClosedShaft::new(row[0], row[1]).unwrap();
    let loading = row[2] * shaft.largest_loading();
    worst.check_all(
      &[
        shaft.largest_loading(), shaft.pressure_ratio_at_limit(),
        shaft.surplus(loading, 2.0)],
      &[row[3], row[4], row[6]], SHAFT_TOLERANCE, &format!("{row:?}"));
    // Next to the limit the surplus is flat in the pressure ratio, so the root
    // is worth less: the square root of 1e-4 is the slope that is left.
    let ratio = shaft.pressure_ratio(loading).unwrap().unwrap();
    worst.check_all(
      &[ratio], &row[5..6],
      SHAFT_TOLERANCE / (1.0 - row[2]).sqrt(), &format!("{row:?}"));
    count += 1;
  }
  assert_eq!(count, 48);
  println!("cycle_shaft {:e}", worst.0);
}

#[test]
fn pump_matches_cpp()
{
  let materials = Materials::new();
  let mut worst = Worst::default();
  let mut count = 0;
  for row in rows(PUMP)
  {
    let feed = match row[0] as usize
    {
      0 => PropellantFeed::of_species(
        &materials.oxygen, Species::Oxygen, row[1], row[2]),
      1 => PropellantFeed::of_species(
        &materials.methane, Species::Methane, row[1], row[2]),
      2 => PropellantFeed::of_species(
        &materials.hydrogen, Species::Hydrogen, row[1], row[2]),
      _ => PropellantFeed::new(
        &materials.kerosene, PropellantStream::rp_1(), None, row[1], row[2]),
    }.unwrap().continued_to(DECLARED_PRESSURE).unwrap();
    let pump = feed.pump(2.0, row[3], row[4]).unwrap();
    let first = feed.pump(2.0, 1.0e7, 0.7).unwrap();
    let second = feed.second_pump(
      feed.tank_enthalpy() + first.specific_work, 1.0e7, 0.1,
      row[3] + 5.0e6, 0.6).unwrap();
    worst.check_all(
      &[
        feed.tank_enthalpy(), feed.tank().density, pump.isentropic_work,
        pump.specific_work, pump.mean_density(), second.specific_work],
      &row[5..], PUMP_TOLERANCE, &format!("{:?}", &row[..4]));
    count += 1;
  }
  assert_eq!(count, 30);
  println!("cycle_pump {:e}", worst.0);
}

#[test]
fn turbine_gas_matches_cpp()
{
  let materials = Materials::new();
  let feeds = methane_engine(&materials, 4);
  let oxidizer = feeds.oxidizer.datum().with_added_enthalpy(-5.0e5);
  let fuel = feeds.fuel.datum().with_added_enthalpy(-8.0e5);
  let mut worst = Worst::default();
  let mut count = 0;
  for row in rows(TURBINE)
  {
    let model = GasModel {
      chemistry: if row[1] > 0.0
      {
        BurnerChemistry::DilutedCore { mixture_ratio: row[1] }
      }
      else
      {
        BurnerChemistry::Equilibrium
      },
      main_component: [None, Some(&materials.oxygen), Some(&materials.methane)]
        [row[0] as usize].map(|fluid|
          MainComponent::new(fluid.residual(), DECLARED_PRESSURE).unwrap()),
    };
    let burnt = burn(
      &materials.table, &model, &oxidizer, &fuel, &feeds.fuel, row[2], row[3],
      "burner").unwrap();
    let outlet = burnt.gas.expand(&burnt.state, row[4], row[5]).unwrap();
    worst.check_all(
      &[
        burnt.state.temperature, burnt.state.density,
        burnt.state.specific_enthalpy, burnt.state.specific_entropy,
        burnt.state.isentropic_exponent, outlet.temperature, outlet.density,
        outlet.specific_enthalpy],
      &row[6..], TURBINE_TOLERANCE, &format!("{:?}", &row[..5]));
    count += 1;
  }
  assert_eq!(count, 21);
  println!("cycle_turbine {:e}", worst.0);
}

#[test]
fn balance_matches_cpp()
{
  let materials = Materials::new();
  let mut worst = Worst::default();
  let mut count = 0;
  for row in rows(BALANCE)
  {
    let cycle = row[1] as usize;
    let engine = engine(if row[0] > 0.0
    {
      materials.kerosene_engine(pumped_cycles()[cycle])
    }
    else
    {
      methane_engine(&materials, cycle)
    });
    let state = design_balance(&engine, row[2]).unwrap();
    let performance = engine.performance(&state).unwrap();
    let mut computed = vec![
      state.point.oxidizer_discharge_pressure,
      state.point.fuel_discharge_pressure, state.point.kick_discharge_pressure,
      state.point.generator_fraction];
    computed.extend(turbine_columns(&state.oxidizer_rich));
    computed.extend(turbine_columns(&state.fuel_rich));
    computed.extend([
      state.pump_power(), state.chamber.specific_enthalpy,
      performance.chamber_temperature, performance.characteristic_velocity,
      performance.throat_area, performance.vacuum_thrust]);
    worst.check_all(
      &computed, &row[3..], BALANCE_TOLERANCE, &format!("{:?}", &row[..3]));
    count += 1;
  }
  assert_eq!(count, 25);
  println!("cycle_balance {:e}", worst.0);
}

#[test]
fn highest_pressure_matches_cpp()
{
  let materials = Materials::new();
  let (mut worst, mut worst_discharge) = (Worst::default(), Worst::default());
  let mut count = 0;
  for row in rows(LIMIT)
  {
    let engine = engine(methane_engine(&materials, row[0] as usize));
    let limit = highest_chamber_pressure(
      &engine, (row[1] > 0.0).then_some(row[1])).unwrap();
    let drive = match limit.bound
    {
      Bound::PumpDischarge => 0.0,
      Bound::TurbinePower(Drive::OxidizerRich) => 1.0,
      Bound::TurbinePower(Drive::FuelRich) => 2.0,
      Bound::TurbinePower(_) => 3.0,
    };
    let context = format!("{:?}", &row[..2]);
    assert_eq!(drive, row[3], "{context}");
    worst.check_all(
      &[limit.chamber_pressure], &row[2..3], LIMIT_TOLERANCE, &context);
    let point = &limit.state.point;
    worst_discharge.check_all(
      &[
        point.oxidizer_discharge_pressure, point.fuel_discharge_pressure,
        point.kick_discharge_pressure],
      &row[4..],
      if row[1] > 0.0 { LIMIT_TOLERANCE } else { DISCHARGE_AT_LIMIT_TOLERANCE },
      &context);
    count += 1;
  }
  assert_eq!(count, 16);
  println!("cycle_limit {:e}, discharge {:e}", worst.0, worst_discharge.0);
}

#[test]
fn highest_pressure_near_a_corner_matches_cpp()
{
  let materials = Materials::new();
  let (mut worst, mut worst_burner) = (Worst::default(), Worst::default());
  let mut count = 0;
  for row in rows(CORNER)
  {
    let mut given = materials.methane_engine(Cycle::FullFlow {
      oxidizer_rich_temperature: row[0], fuel_rich_temperature: row[1] });
    given.efficiencies = Efficiencies {
      oxidizer_pump: row[2],
      fuel_pump: row[2],
      kick_pump: row[2],
      oxidizer_rich_turbine: row[2],
      fuel_rich_turbine: row[2],
    };
    given.mixture_ratio = row[3];
    let limit = highest_chamber_pressure(&engine(given), None).unwrap();
    let context = format!("{:?}", &row[..4]);
    let drive = match limit.bound
    {
      Bound::TurbinePower(Drive::OxidizerRich) => 1.0,
      Bound::TurbinePower(Drive::FuelRich) => 2.0,
      _ => 0.0,
    };
    assert_eq!(drive, row[5], "{context}");
    worst.check_all(
      &[limit.chamber_pressure], &row[4..5], LIMIT_TOLERANCE, &context);
    worst_burner.check_all(
      &[
        limit.state.oxidizer_rich.unwrap().inlet.pressure,
        limit.state.fuel_rich.unwrap().inlet.pressure],
      &row[6..], DISCHARGE_AT_LIMIT_TOLERANCE, &context);
    count += 1;
  }
  assert_eq!(count, 10);
  println!("cycle_corner {:e}, burner {:e}", worst.0, worst_burner.0);
}

#[test]
fn influence_matches_cpp()
{
  use Parameter::*;
  let numbers = [
    OxidizerPumpEfficiency, FuelPumpEfficiency, KickPumpEfficiency,
    OxidizerRichTurbineEfficiency, FuelRichTurbineEfficiency,
    CharacteristicVelocityEfficiency];
  let materials = Materials::new();
  let model = HardwareModel {
    turbine_stage: TurbineStage::half_reaction(0.35, 0.6, 0.95, 0.9).unwrap(),
    turbine_stage_count: 1,
    pump: PumpCharacteristic::generic_centrifugal(),
  };
  let mut worst = Worst::default();
  let mut count = 0;
  let golden: Vec<Vec<f64>> = rows(INFLUENCE).collect();
  for k in 0..pumped_cycles().len()
  {
    let engine = engine(methane_engine(&materials, k));
    let design = design_balance(&engine, 8.0e6).unwrap();
    let found = FixedHardware::new(&engine, &design, model).unwrap()
      .influence_coefficients().unwrap();
    let mut expected = golden.iter().filter(|row| row[0] == k as f64);
    for influence in &found
    {
      let row = expected.next().unwrap();
      assert_eq!(influence.parameter, numbers[row[1] as usize]);
      let computed = [
        influence.vacuum_thrust, influence.vacuum_specific_impulse,
        influence.chamber_pressure, influence.mixture_ratio,
        influence.oxidizer_rich_temperature.unwrap_or(0.0),
        influence.fuel_rich_temperature.unwrap_or(0.0)];
      for (&mine, &theirs) in computed.iter().zip(&row[2..])
      {
        worst.check_over(
          mine, theirs, 1.0, INFLUENCE_TOLERANCE, &format!("{:?}", &row[..2]));
      }
      count += 1;
    }
    assert!(expected.next().is_none());
  }
  assert_eq!(count, golden.len());
  assert_eq!(count, 23);
  println!("cycle_influence {:e} absolute", worst.0);
}

#[test]
fn raptor_class_matches_cpp()
{
  let materials = MethaneAndOxygen::<f64>::new().unwrap();
  let mut worst = Worst::default();
  let mut count = 0;
  for row in rows(RAPTOR)
  {
    let public = &[RAPTOR_3, RAPTOR_3_VACUUM, RAPTOR_2][row[0] as usize];
    let assumed = Assumptions::sourced(if row[1] > 0.0
    {
      BurnerChemistry::DilutedCore { mixture_ratio: row[1] }
    }
    else
    {
      BurnerChemistry::Equilibrium
    });
    let engine = materials.balance(public, &assumed).unwrap();
    let (state, performance) = (&engine.state, &engine.performance);
    let throttle = performance.throttle_at_thrust_fraction(
      LOWEST_THRUST_FRACTION, public.ambient_pressure);
    let flight = flight_engine(state, performance, &ThrottleBehavior {
      minimum_throttle: throttle,
      maximum_throttle: 1.0,
      time_constant: 0.2,
      separation_criterion: SeparationCriterion::stark(),
    }).unwrap();
    let mut computed = vec![
      performance.mass_flow, state.point.oxidizer_discharge_pressure,
      state.point.fuel_discharge_pressure];
    computed.extend(turbine_columns(&state.oxidizer_rich));
    computed.extend(turbine_columns(&state.fuel_rich));
    computed.extend([
      engine.thrust_coefficient_efficiency, performance.throat_area,
      performance.exit_area, performance.vacuum_thrust,
      flight.characteristic_velocity, flight.heat_capacity_ratio,
      flight.thrust_coefficient_efficiency, throttle]);
    worst.check_all(
      &computed, &row[2..], RAPTOR_TOLERANCE, &format!("{:?}", &row[..2]));
    count += 1;
  }
  assert_eq!(count, 6);
  println!("cycle_raptor {:e}", worst.0);
}
