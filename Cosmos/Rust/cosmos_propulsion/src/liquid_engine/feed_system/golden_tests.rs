//! Cross-language golden vectors (story 16). The C++ twin writes
//! `golden/feed_system_*.tsv` with `tools/emit_feed_system_golden.cpp`; every
//! row is computed again here from its inputs.
//!
//! Observed on one machine: line and transient equal to 4e-16, tank and gas to
//! 6e-16, ullage to 6e-16 and expulsion to 4e-15 relative, pogo to 7e-12. The
//! tolerances allow for another compiler and mathematical library. How far
//! rounding alone moves the tables was measured by compiling the C++ emitter
//! with fused and reordered arithmetic: 2e-15 for tank, gas and line, 4e-15 for
//! the transient, 3e-13 for an expulsion (the heat in the liquid where it
//! changes sign), 3e-11 for a neutral damping of 2e-6. The tolerances are ten
//! to forty times that.

use super::expulsion::{
  Expulsion, ExpulsionState, PressurantSupply, Regulator};
use super::feed_line::{darcy_friction_factor, FeedLine, LineFlow, LineLiquid};
use super::line_dynamics::{
  LineOutlet, LineTransient, LiquidLine, PipeRestraint, PipeWall};
use super::pogo::{
  Accumulator, CavitationDynamics, EngineResponse, OscillatingLine, PogoLoop,
  StructuralMode};
use super::pressurized_tank::{
  PressurantFlow, PressurantSpecies, PressurizedTank, StoredLiquid, TankFlows,
  UllageHeatTransfer};
use super::stored_gas::{stored_gas_volume, GasBottle};
use super::tank_shape::TankShape;
use super::ullage_gas::{
  CovolumeGas, GasState, NoVapor, PropellantVapor, UllageGas};
use crate::liquid_engine::propellants::substances::{methane, oxygen};

const TANK: &str = include_str!("../../../../golden/feed_system_tank.tsv");
const GAS: &str = include_str!("../../../../golden/feed_system_gas.tsv");
const ULLAGE: &str = include_str!("../../../../golden/feed_system_ullage.tsv");
const EXPULSION: &str =
  include_str!("../../../../golden/feed_system_expulsion.tsv");
const LINE: &str = include_str!("../../../../golden/feed_system_line.tsv");
const TRANSIENT: &str =
  include_str!("../../../../golden/feed_system_transient.tsv");
const POGO: &str = include_str!("../../../../golden/feed_system_pogo.tsv");

const SMOOTH_TOLERANCE: f64 = 5.0e-14;
const ULLAGE_TOLERANCE: f64 = 1.0e-13;
const EXPULSION_TOLERANCE: f64 = 5.0e-12;
const POGO_TOLERANCE: f64 = 1.0e-10;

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

/// The difference over a scale is within the tolerance. NaN and zero must be
/// met exactly.
fn check(
  computed: f64, golden: f64, scale: f64, tolerance: f64, context: &str)
{
  if golden.is_nan() || golden == 0.0
  {
    assert!(
      computed == golden || (computed.is_nan() && golden.is_nan()),
      "{context}: rust {computed:e}, c++ {golden:e}");
    return;
  }
  let difference = (computed - golden).abs() / scale.abs();
  assert!(
    difference <= tolerance,
    "{context}: rust {computed:e}, c++ {golden:e}, difference {difference:e}"
  );
}

fn check_relative(computed: f64, golden: f64, tolerance: f64, context: &str)
{
  check(computed, golden, golden, tolerance, context);
}

#[test]
fn tanks_match_the_cpp_golden_vectors()
{
  let mut count = 0;
  for fields in rows(TANK)
  {
    let x = numbers(&fields[1..]);
    let tank = TankShape::new(x[0], x[1], x[2], x[3]).unwrap();
    let computed = match fields[0]
    {
      "capacity" => tank.capacity(),
      "wall_area" => tank.wall_area(),
      "height" => tank.height(),
      "barrel_for_capacity" =>
        TankShape::with_capacity(x[4], x[0], x[1], x[3]).unwrap()
          .barrel_length(),
      "volume_below" => tank.volume_below(x[4]),
      "free_surface_area" => tank.free_surface_area(x[4]),
      "wetted_wall_area" => tank.wetted_wall_area(x[4]),
      "level_at_volume" => tank.level_at_volume(x[4]),
      "level_under_gas" => tank.level_under_gas(x[4]),
      name => panic!("unknown function {name}"),
    };
    // The wall of a shallow pool is the whole dome less the rest of it.
    let scale = match fields[0]
    {
      "wetted_wall_area" => tank.wall_area(),
      _ => x[5],
    };
    check(
      computed, x[5], scale, SMOOTH_TOLERANCE, &fields.join(" "));
    count += 1;
  }
  assert_eq!(count, 352);
}

fn state_through_door<G: UllageGas<f64>>(gas: &G, door: &str, x: &[f64])
  -> GasState<f64>
{
  match door
  {
    "density" => gas.state_at_density(x[0], x[1]),
    "pressure" => gas.state_at_pressure(x[0], x[1]),
    "enthalpy" => gas.state_at_enthalpy(x[0], x[1]),
    _ => panic!("unknown door {door}"),
  }.unwrap()
}

#[test]
fn gases_match_the_cpp_golden_vectors()
{
  let mut count = 0;
  let helium = CovolumeGas::helium();
  let oxygen = oxygen::<f64>().unwrap();
  let methane = methane::<f64>().unwrap();
  for fields in rows(GAS)
  {
    let x = numbers(&fields[2..]);
    let state = match fields[0]
    {
      "helium" => state_through_door(&helium, fields[1], &x),
      "oxygen" => state_through_door(&oxygen, fields[1], &x),
      "methane" => state_through_door(&methane, fields[1], &x),
      name => panic!("unknown gas {name}"),
    };
    let context = fields[..4].join(" ");
    // Energies have an arbitrary zero: compare over c_v T.
    let energy = state.isochoric_heat_capacity * state.temperature;
    for (computed, golden, scale) in [
      (state.temperature, x[2], x[2]),
      (state.density, x[3], x[3]),
      (state.pressure, x[4], x[4]),
      (state.specific_internal_energy, x[5], energy),
      (state.specific_enthalpy, x[6], energy),
      (state.isochoric_heat_capacity, x[7], x[7]),
      (state.thermal_pressure_coefficient, x[8], x[8]),
      (state.pressure_density_derivative, x[9], x[9]),
    ]
    {
      check(computed, golden, scale, SMOOTH_TOLERANCE, &context);
    }
    count += 1;
  }
  assert_eq!(count, 30);
}

#[test]
fn one_moment_of_an_ullage_matches_the_cpp_golden_vectors()
{
  let mut count = 0;
  let vapor = oxygen::<f64>().unwrap();
  let helium = CovolumeGas::helium();
  let liquid = StoredLiquid::of(&vapor, 88.0, 6.0e5).unwrap();
  for (index, fields) in rows(ULLAGE).enumerate()
  {
    let x = numbers(&fields);
    let lower = if index % 2 == 0 { 2.0 } else { -2.0 };
    let tank = PressurizedTank::new(
      TankShape::new(4.5, lower, 12.0, 2.5).unwrap(),
      liquid,
      UllageHeatTransfer::new(x[0], x[1], x[2], x[3]).unwrap(),
      &helium,
      &vapor);
    let mut state = tank.initial_state(x[4], x[5], x[6], x[7]).unwrap();
    state.wall_excess_energy = x[8];
    let flows = TankFlows {
      liquid_outflow: x[9],
      vent_outflow: x[10],
      pressurant: PressurantFlow {
        species: if x[11] == 0.0
        {
          PressurantSpecies::Foreign
        }
        else
        {
          PressurantSpecies::PropellantVapor
        },
        mass_flow: x[12],
        specific_enthalpy: x[13],
      },
    };
    let condition = tank.condition(&state).unwrap();
    let exchange = tank.exchange(&state, &condition).unwrap();
    let rates = tank.rates(&state, &condition, &exchange, &flows).unwrap();
    // Streams that nearly cancel are compared over the larger of them.
    let heat = x[20].abs() + x[21].abs() + x[22].abs();
    let stream = x[9] + x[10] + x[12] + x[23].abs();
    for (column, computed, scale) in [
      (14, state.pressurant_mass, x[14]),
      (15, state.vapor_mass, x[15]),
      (16, condition.liquid_level, x[16]),
      (17, condition.dry_wall_area, x[17]),
      (18, condition.wall_temperature, x[18]),
      (19, exchange.surface_temperature, x[19]),
      (20, exchange.heat_to_wall, heat),
      (21, exchange.heat_to_surface, heat),
      (22, exchange.heat_to_liquid, heat),
      (23, exchange.condensation, heat / 2.0e5),
      (24, rates.state.gas_temperature, x[24].abs() + 1.0),
      (25, rates.state.pressurant_mass, stream),
      (26, rates.state.vapor_mass, stream),
      (27, rates.state.liquid_mass, stream),
      (28, rates.state.wall_excess_energy, heat),
      (29, rates.pressure_rate, x[29].abs() + 1.0e3),
      (30, tank.pressurant_flow_for(
        &state, &condition, &exchange, &flows, 0.0).unwrap(), stream),
      (31, tank.energy(&state, &condition), x[31]),
    ]
    {
      check(
        computed, x[column], scale, ULLAGE_TOLERANCE,
        &format!("row {index}, column {column}"));
    }
    count += 1;
  }
  assert_eq!(count, 24);
}

/// Compares a run with its rows, 10 s apart.
fn check_run<V: PropellantVapor<f64>>(
  name: &str,
  expulsion: &Expulsion<f64, CovolumeGas<f64>, V>,
  start: ExpulsionState<f64>,
  outflow: f64,
  vent: f64) -> usize
{
  let time_step = 0.25;
  let mut state = start;
  let mut steps = 0;
  let mut count = 0;
  for fields in rows(EXPULSION).filter(|fields| fields[0] == name)
  {
    let x = numbers(&fields[1..]);
    while (steps as f64) * time_step < x[0]
    {
      state = expulsion.step(&state, outflow, vent, time_step).unwrap();
      steps += 1;
    }
    let tank = &state.tank;
    let context = format!("{name} at {} s", x[0]);
    let pressure = expulsion.tank().condition(tank).unwrap().pressure;
    for (column, computed) in [
      tank.gas_temperature, tank.pressurant_mass, tank.vapor_mass,
      tank.liquid_mass, tank.wall_excess_energy, tank.liquid_excess_energy,
      state.bottle.mass, state.bottle.temperature, state.pressurant_supplied,
      state.ideal_pressurant, pressure]
      .into_iter().enumerate()
    {
      check_relative(
        computed, x[column + 1], EXPULSION_TOLERANCE,
        &format!("{context}, column {column}"));
    }
    count += 1;
  }
  count
}

#[test]
fn expulsions_match_the_cpp_golden_vectors()
{
  let mut count = 0;
  let helium = CovolumeGas::helium();
  let shape = TankShape::new(2.0, 1.2, 6.0, 1.2).unwrap();
  let valve = |pressure: f64, drop: f64|
    Regulator::new(pressure, 0.5, drop).unwrap();

  let oxygen = oxygen::<f64>().unwrap();
  let tank = || PressurizedTank::new(
    shape,
    StoredLiquid::of(&oxygen, 90.0, 5.0e5).unwrap(),
    UllageHeatTransfer::new(20.0, 5.0, 2000.0, 2.0e4).unwrap(),
    &helium,
    &oxygen);
  let autogenous = Expulsion::new(tank(), PressurantSupply::Autogenous {
    specific_enthalpy:
      oxygen.state_at_pressure(300.0, 5.0e5).unwrap().specific_enthalpy,
    regulator: valve(5.0e5, 0.0),
  }).unwrap();
  let start = autogenous.start(
    tank().initial_state(1.0e5, 150.0, 4.8e5, 4.8e5).unwrap(), None).unwrap();
  count += check_run(
    "autogenous_oxygen", &autogenous, start, 1200.0, 0.0);

  let bottle = GasBottle::new(3.0, 80.0, 300.0).unwrap();
  let stored = Expulsion::new(tank(), PressurantSupply::Stored {
    bottle, regulator: valve(5.0e5, 5.0e5) }).unwrap();
  let start = stored.start(
    tank().initial_state(1.0e5, 150.0, 5.0e5, 3.0e5).unwrap(),
    Some(bottle.filled(&helium, 300.0, 2.5e7).unwrap())).unwrap();
  count += check_run(
    "helium_over_oxygen", &stored, start, 1200.0, 0.02);

  let methane = methane::<f64>().unwrap();
  let tank = PressurizedTank::new(
    shape,
    StoredLiquid::of(&methane, 112.0, 5.0e5).unwrap(),
    UllageHeatTransfer::new(15.0, 3.0, 1000.0, 2.0e4).unwrap(),
    &helium,
    &methane);
  let start = tank.initial_state(3.6e4, 180.0, 4.0e5, 4.0e5).unwrap();
  let autogenous = Expulsion::new(tank, PressurantSupply::Autogenous {
    specific_enthalpy:
      methane.state_at_pressure(320.0, 4.0e5).unwrap().specific_enthalpy,
    regulator: valve(4.0e5, 0.0),
  }).unwrap();
  let start = autogenous.start(start, None).unwrap();
  count += check_run(
    "autogenous_methane", &autogenous, start, 400.0, 0.0);

  let tank = PressurizedTank::new(
    shape,
    StoredLiquid::new(290.0, 810.0, 0.0).unwrap(),
    UllageHeatTransfer::new(10.0, 4.0, 700.0, 2.0e4).unwrap(),
    &helium,
    &NoVapor);
  let start = tank.initial_state(5.0e4, 300.0, 2.0e6, 0.0).unwrap();
  let blowdown = Expulsion::new(tank, PressurantSupply::None).unwrap();
  let start = blowdown.start(start, None).unwrap();
  count += check_run("blowdown", &blowdown, start, 500.0, 0.01);

  assert_eq!(count, 4 * 7);
}

#[test]
fn lines_match_the_cpp_golden_vectors()
{
  let mut count = 0;
  let pipe = FeedLine::new(0.6, 25.0, 2.0e-5, 1.7, 22.0).unwrap();
  let liquid = LineLiquid::new(1141.0, 1.95e-4, 9.94e4).unwrap();
  let waves = LiquidLine::new(25.0, 0.28, 1141.0, 700.0).unwrap();
  for fields in rows(LINE)
  {
    let x = numbers(&fields[1..]);
    let flow = LineFlow {
      liquid_level: x[0],
      axial_acceleration: x[1],
      mass_flow: x[2],
      mass_flow_rate: x[3],
    };
    let inlet = || pipe.pump_inlet(&liquid, 3.5e5, &flow).unwrap();
    let computed = match fields[0]
    {
      "friction" => darcy_friction_factor(x[0], x[1]).unwrap(),
      "total_pressure" => inlet().total_pressure,
      "static_pressure" => inlet().static_pressure,
      "velocity" => inlet().velocity,
      "suction_head" => inlet().net_positive_suction_head,
      "ullage_pressure" =>
        pipe.required_ullage_pressure(&liquid, 6.0e5, &flow).unwrap(),
      "wave_speed" => PipeWall::new(
        x[0], x[1], PipeRestraint::Anchored { poisson_ratio: x[2] })
        .unwrap().wave_speed(905.0, 1141.0, x[3]).unwrap(),
      "sudden_closure" => waves.sudden_closure_pressure_rise(x[0]),
      "linear_closure" =>
        waves.linear_closure_pressure_rise(x[0], x[1]).unwrap(),
      "natural_frequency" =>
        waves.natural_frequency(x[0] as usize, x[1]).unwrap(),
      "stored_gas_volume" =>
        stored_gas_volume(x[0], x[1], x[2], x[3], x[4]).unwrap(),
      name => panic!("unknown function {name}"),
    };
    check_relative(computed, x[5], SMOOTH_TOLERANCE, &fields.join(" "));
    count += 1;
  }
  assert_eq!(count, 125);
}

#[test]
fn transients_match_the_cpp_golden_vectors()
{
  let mut count = 0;
  let pipe = FeedLine::new(0.4, 18.0, 3.0e-5, 2.0, 15.0).unwrap();
  let liquid = LineLiquid::new(1141.0, 1.95e-4, 9.94e4).unwrap();
  for name in ["valve", "orifice"]
  {
    let mut line = LineTransient::steady(
      pipe, liquid, 700.0, 6, 9.0e5, 20.0, 300.0).unwrap();
    let mut done = 0;
    for fields in rows(TRANSIENT).filter(|fields| fields[0] == name)
    {
      let x = numbers(&fields[1..]);
      while (done as f64) < x[0]
      {
        let time = done as f64;
        let outlet = if name == "valve"
        {
          LineOutlet::MassFlow((300.0 - 5.0 * time).max(150.0))
        }
        else
        {
          LineOutlet::Orifice { effective_area: 6.0e-3, back_pressure: 1.0e5 }
        };
        line.step(9.0e5 + 200.0 * time, 20.0 + 0.05 * time, &outlet).unwrap();
        done += 1;
      }
      let point = x[1] as usize;
      let context = format!("{name}, step {}, point {point}", x[0]);
      check_relative(
        line.pressure()[point], x[2], SMOOTH_TOLERANCE, &context);
      check_relative(
        line.mass_flow()[point], x[3], SMOOTH_TOLERANCE, &context);
      count += 1;
    }
  }
  assert_eq!(count, 2 * 7 * 7);
}

#[test]
fn pogo_loops_match_the_cpp_golden_vectors()
{
  let mut counts = [0; 4];
  for (index, fields) in rows(POGO).enumerate()
  {
    let x = numbers(&fields);
    let accumulator = (x[15] != 0.0).then_some(Accumulator {
      compliance: x[15], inertance: x[16], resistance: x[17] });
    let loop_ = PogoLoop::new(
      &StructuralMode {
        angular_frequency: x[0],
        damping_ratio: x[1],
        modal_mass: x[2],
        tank_outlet_displacement: x[3],
        pump_displacement: x[4],
        thrust_displacement: x[5],
        tank_pressure_gain: x[6],
      },
      &OscillatingLine {
        line: LiquidLine::new(x[7], x[8], x[9], x[10]).unwrap(),
        resistance: x[11],
        segments: x[12] as usize,
      },
      &CavitationDynamics { compliance: x[13], mass_flow_gain_factor: x[14] },
      accumulator.as_ref(),
      &EngineResponse {
        pump_gain: x[18],
        resistance: x[19],
        discharge_inertance: x[20],
        chamber_pressure_per_flow: x[21],
        chamber_time_constant: x[22],
        thrust_per_chamber_pressure: x[23],
      }).unwrap();
    let roots = loop_.unstable_root_count().unwrap();
    assert_eq!(roots as f64, x[24], "row {index}");
    let root = loop_.structural_root().unwrap();
    let neutral = loop_.neutral_damping().ok();
    let context = |name: &str| format!("row {index}, {name}");
    check(
      root.growth_rate, x[25], x[0], POGO_TOLERANCE, &context("growth rate"));
    check(
      root.angular_frequency, x[26], x[0], POGO_TOLERANCE,
      &context("frequency"));
    check(
      neutral.map_or(f64::NAN, |found| found.damping_ratio),
      x[27], x[27].abs() + 1.0e-3, POGO_TOLERANCE,
      &context("neutral damping"));
    check_relative(
      neutral.map_or(f64::NAN, |found| found.angular_frequency),
      x[28], POGO_TOLERANCE, &context("neutral frequency"));
    check_relative(
      loop_.critical_thrust_factor().ok().flatten().unwrap_or(f64::NAN),
      x[29], POGO_TOLERANCE, &context("critical thrust factor"));
    counts[roots / 2] += 1;
  }
  assert_eq!(counts.iter().sum::<usize>(), 40);
  // The table holds loops on both sides of the boundary.
  assert!(counts[0] > 20 && counts[1] > 3, "{counts:?}");
}
