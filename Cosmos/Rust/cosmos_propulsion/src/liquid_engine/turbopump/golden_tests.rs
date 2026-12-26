//! Cross-language golden vectors (story 16). The C++ twin writes
//! `golden/turbopump_*.tsv` with `tools/emit_turbopump_golden.cpp`; every row
//! is computed again here.
//!
//! Both languages do the same operations in the same order, so with one
//! mathematical library the rows agree to the last digit or two. The tolerance
//! is for another library. It was measured by putting an error of up to two
//! units in the last place on every `pow`, `exp`, `sin`, `cos` and `atan2` of
//! the C++, eight times over. That moved the slip factor of a nearly closed
//! passage (inlet diameter 0.99 of the exit) by 6e-15, and every other value by
//! less than 1.5e-15 of its size.
//!
//! The size of a value is the size of the terms it is the sum of, where those
//! can cancel. The one cancellation that loses many digits is
//! 1 - Pi^(-(gamma - 1) / gamma), the share of c_p T_01 that a gas gives up at
//! a pressure ratio near one: an error e of the power is an error e / share of
//! the enthalpy drop.

use super::impeller::{rotor_hydraulic_efficiency, slip_factor, Impeller};
use super::pump::{
  pump_shaft_power, pump_temperature_rise, DischargeLine, Pump,
  PumpCharacteristic, PumpDesignPoint, PumpedLiquid,
};
use super::rotor::{
  critical_speed, is_clear_of_critical_speed, power_balance_error, Rotor,
  ShaftPump, Turbopump,
};
use super::similarity::{
  head_coefficient, head_from_pressure_rise, impeller_diameter,
  impeller_tip_speed, pressure_rise_from_head, specific_speed, stage_count,
  us_customary_specific_speed, STANDARD_GRAVITY,
};
use super::suction::{
  cavitation_limited_speed, net_positive_suction_head,
  required_net_positive_suction_head, suction_specific_speed, Inducer,
};
use super::turbine::{
  turbine_nozzle_area, turbine_power, turbine_pressure_ratio, Turbine,
  TurbineSupply, WorkingGas,
};
use super::turbine_stage::TurbineStage;

const FUNCTIONS: &str =
  include_str!("../../../../golden/turbopump_functions.tsv");
const IMPELLER: &str =
  include_str!("../../../../golden/turbopump_impeller.tsv");
const PUMP: &str = include_str!("../../../../golden/turbopump_pump.tsv");
const STAGE: &str = include_str!("../../../../golden/turbopump_stage.tsv");
const TURBINE: &str = include_str!("../../../../golden/turbopump_turbine.tsv");
const SHAFT: &str = include_str!("../../../../golden/turbopump_shaft.tsv");

const TOLERANCE: f64 = 2.0e-14;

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

/// The largest difference so far, over the size of the value.
#[derive(Default)]
struct Worst(f64);

impl Worst
{
  fn check(&mut self, computed: f64, golden: f64, size: f64, context: &str)
  {
    if computed == golden
    {
      return;
    }
    let difference = (computed - golden).abs() / size.abs();
    assert!(
      difference <= TOLERANCE,
      "{context}: rust {computed:e}, c++ {golden:e}, difference {difference:e}"
    );
    self.0 = self.0.max(difference);
  }
}

/// 1 - Pi^(-(gamma - 1) / gamma), the share of c_p T_01 that is given up.
fn released_share(heat_capacity_ratio: f64, pressure_ratio: f64) -> f64
{
  1.0 - pressure_ratio.powf(1.0 / heat_capacity_ratio - 1.0)
}

fn function(name: &str, x: &[f64]) -> f64
{
  let inducer = || Inducer::new(x[0], x[1]).expect("an inducer of the table");
  let gas = || WorkingGas::new(x[0], x[1]).expect("a gas of the table");
  let generic = PumpCharacteristic::generic_centrifugal();
  match name
  {
    "head_from_pressure_rise" => head_from_pressure_rise(x[0], x[1]),
    "pressure_rise_from_head" => pressure_rise_from_head(x[0], x[1]),
    "specific_speed" => specific_speed(x[0], x[1], x[2]),
    "us_customary_specific_speed" => us_customary_specific_speed(x[0]),
    "impeller_tip_speed" => impeller_tip_speed(x[0], x[1]),
    "head_coefficient" => head_coefficient(x[0], x[1]),
    "impeller_diameter" => impeller_diameter(x[0], x[1]),
    "stage_count" => stage_count(x[0], x[1]).unwrap() as f64,
    "net_positive_suction_head" =>
      net_positive_suction_head(x[0], x[1], x[2]),
    "cavitation_limited_speed" => cavitation_limited_speed(x[0], x[1], x[2]),
    "suction_specific_speed" => suction_specific_speed(x[0], x[1], x[2]),
    "required_net_positive_suction_head" =>
      required_net_positive_suction_head(x[0], x[1], x[2]),
    "best_flow_coefficient" => inducer().best_flow_coefficient(),
    "inducer_suction_specific_speed" =>
      inducer().suction_specific_speed(x[2]),
    "inlet_tip_diameter" => inducer().inlet_tip_diameter(x[2], x[3], x[4]),
    "slip_factor" => slip_factor(x[0] as usize, x[1], x[2]).unwrap(),
    "rotor_hydraulic_efficiency" => rotor_hydraulic_efficiency(x[0]).unwrap(),
    "generic_shutoff_head_ratio" => generic.shutoff_head_ratio(),
    "generic_head_slope" => generic.head_slope(),
    "generic_shutoff_torque_ratio" => generic.shutoff_torque_ratio(),
    "pump_shaft_power" => pump_shaft_power(x[0], x[1], x[2], x[3]),
    "pump_temperature_rise" =>
    {
      let liquid = PumpedLiquid {
        density: x[2],
        specific_heat: x[3],
        thermal_expansion: x[4],
        temperature: x[5],
      };
      pump_temperature_rise(x[0], x[1], &liquid)
    }
    "specific_heat" => gas().specific_heat(),
    "isentropic_enthalpy_drop" => gas().isentropic_enthalpy_drop(x[2], x[3]),
    "spouting_velocity" => gas().spouting_velocity(x[2], x[3]),
    "turbine_power" => turbine_power(&gas(), x[2], x[3], x[4], x[5]),
    "turbine_pressure_ratio" =>
      turbine_pressure_ratio(&gas(), x[2], x[3], x[4], x[5]).unwrap(),
    "critical_speed" => critical_speed(x[0], x[1]),
    "is_clear_of_critical_speed" =>
      f64::from(is_clear_of_critical_speed(x[0], x[1])),
    "power_balance_error" => power_balance_error(x[0], x[1]).unwrap(),
    other => panic!("no function {other}"),
  }
}

#[test]
fn functions_agree_with_the_cpp_twin()
{
  let mut worst = Worst::default();
  let mut checked = 0;
  for fields in rows(FUNCTIONS)
  {
    let x = numbers(&fields[1..]);
    let share = match fields[0]
    {
      "isentropic_enthalpy_drop" | "spouting_velocity" =>
        released_share(x[1], x[3]),
      "turbine_power" => released_share(x[1], x[4]),
      _ => 1.0,
    };
    let computed = function(fields[0], &x[..6]);
    worst.check(computed, x[6], x[6] / share, &fields.join(" "));
    checked += 1;
  }
  assert_eq!(checked, 276);
  println!("{checked} rows, worst difference {:e}", worst.0);
}

#[test]
fn impellers_agree_with_the_cpp_twin()
{
  let mut worst = Worst::default();
  let mut checked = 0;
  for fields in rows(IMPELLER)
  {
    let x = numbers(&fields);
    let context = fields.join(" ");
    let flow = Impeller::new(x[0], x[1], x[2], x[3])
      .expect("an impeller of the table")
      .flow(x[4], x[5], x[6], x[7]);
    // The blade speed, the turning by the blades and the swirl can cancel.
    let velocity = x[8] + x[9] / x[2].tan() + x[6].abs() / x[0];
    let head = x[8] * velocity / STANDARD_GRAVITY;
    let torque = x[7] * x[5] * x[0] * velocity;
    worst.check(flow.tip_speed, x[8], x[8], &context);
    worst.check(flow.meridional_velocity, x[9], x[9], &context);
    worst.check(flow.tangential_velocity, x[10], velocity, &context);
    worst.check(flow.euler_head, x[11], head, &context);
    worst.check(flow.torque, x[12], torque, &context);
    checked += 1;
  }
  assert_eq!(checked, 60);
  println!("{checked} rows, worst difference {:e}", worst.0);
}

/// Shape, then design point: the columns of `pump` and of `shaft`.
fn pump_of(x: &[f64]) -> Pump<f64>
{
  let point = PumpDesignPoint {
    speed: x[3],
    volumetric_flow: x[4],
    head: x[5],
    efficiency: x[6],
  };
  let shape = PumpCharacteristic::new(x[0], x[1], x[2])
    .expect("a characteristic of the table");
  Pump::new(point, shape).expect("a pump of the table")
}

/// The sum of the sizes of the three terms of a quadratic in n and q.
fn size_of_quadratic(coefficients: [f64; 3], n: f64, q: f64) -> f64
{
  let [a, b, c] = coefficients;
  (a * n * n).abs() + (b * n * q).abs() + (c * q * q).abs()
}

#[test]
fn pumps_agree_with_the_cpp_twin()
{
  let mut worst = Worst::default();
  let mut checked = 0;
  for fields in rows(PUMP)
  {
    let x = numbers(&fields);
    let context = fields.join(" ");
    let pump = pump_of(&x);
    let shape = pump.characteristic();
    let (density, speed, flow) = (x[7], x[8], x[9]);
    let state = pump.state(speed, flow, density);
    let (n, q) = (speed / x[3], flow / x[4]);
    let head = x[5] * size_of_quadratic(shape.head_coefficients(), n, q);
    let torque =
      x[21] * size_of_quadratic(shape.torque_coefficients(), n, q);
    let rise = pressure_rise_from_head(head, density);
    worst.check(state.head, x[10], head, &context);
    worst.check(state.pressure_rise, x[11], rise, &context);
    worst.check(state.torque, x[12], torque, &context);
    worst.check(state.hydraulic_power, x[13], rise * flow, &context);
    worst.check(state.shaft_power, x[14], torque * speed, &context);
    let efficiency = state.efficiency().unwrap_or(0.0);
    let cancelled = rise / x[11].abs() + torque / x[12].abs();
    worst.check(efficiency, x[15], x[15] * cancelled, &context);

    let line = DischargeLine {
      density,
      static_pressure_rise: x[16],
      resistance: x[17],
    };
    worst.check(pump.flow_through(speed, &line), x[18], x[4], &context);
    worst.check(shape.peak_head_flow_ratio(), x[19], 1.0, &context);
    worst.check(shape.minimum_dissipation(x[6]), x[20], 1.0, &context);
    worst.check(pump.design_torque(density), x[21], x[21], &context);
    checked += 1;
  }
  assert_eq!(checked, 120);
  println!("{checked} rows, worst difference {:e}", worst.0);
}

#[test]
fn stages_agree_with_the_cpp_twin()
{
  let mut worst = Worst::default();
  let mut checked = 0;
  for fields in rows(STAGE)
  {
    let x = numbers(&fields);
    let context = fields.join(" ");
    let stage = TurbineStage::new(x[0], x[1], x[2], x[3], x[4], x[5])
      .expect("a stage of the table");
    let ratio = x[6];
    let energy = stage.energy(ratio);
    let size = 1.0 + ratio * ratio;
    for (computed, golden) in [
      (stage.torque_coefficient(ratio), x[7]),
      (energy.work, x[8]),
      (energy.nozzle_loss, x[9]),
      (energy.incidence_loss, x[10]),
      (energy.blade_loss, x[11]),
      (energy.leaving_energy, x[12]),
    ]
    {
      worst.check(computed, golden, size, &context);
    }
    worst.check(stage.runaway_velocity_ratio(), x[13], x[13], &context);
    worst.check(stage.best_velocity_ratio(), x[14], x[14], &context);
    checked += 1;
  }
  assert_eq!(checked, 120);
  println!("{checked} rows, worst difference {:e}", worst.0);
}

#[test]
fn turbines_agree_with_the_cpp_twin()
{
  let mut worst = Worst::default();
  let mut checked = 0;
  for fields in rows(TURBINE)
  {
    let x = numbers(&fields);
    let context = fields.join(" ");
    let gas = WorkingGas::new(x[0], x[1]).expect("a gas of the table");
    let stage = TurbineStage::new(x[2], x[3], x[4], x[5], x[6], x[7])
      .expect("a stage of the table");
    let stages = x[8] as usize;
    let turbine = Turbine::new(gas, stage, stages, x[9], x[10], x[11])
      .expect("a turbine of the table");
    let supply = TurbineSupply {
      inlet_pressure: x[12],
      inlet_temperature: x[13],
      outlet_pressure: x[14],
    };
    let speed = x[15];
    let state = turbine.state(speed, &supply);
    // The share that expands in the first nozzle row sets the flow.
    let share = (1.0 - x[5]) / x[8] * released_share(x[1], x[12] / x[14]);
    // Torque and work vanish at the runaway speed, so they are compared with
    // the torque and the enthalpy that the gas could give.
    let torque = x[16] * x[17] * x[9] / share;
    worst.check(state.mass_flow, x[16], x[16] / share, &context);
    worst.check(state.spouting_velocity, x[17], x[17] / share, &context);
    worst.check(state.torque, x[18], torque, &context);
    worst.check(state.power, x[19], torque * speed, &context);
    worst.check(state.exit_temperature, x[20], x[13], &context);
    worst.check(state.efficiency, x[21], 1.0 / share, &context);
    assert_eq!(f64::from(state.choked), x[22], "{context}");
    let runaway = turbine.runaway_speed(&supply);
    worst.check(runaway, x[23], x[23] / share, &context);
    let area = turbine_nozzle_area(&gas, &stage, stages, x[16], &supply)
      .expect("a flow of the table");
    worst.check(area, x[24], x[24] / share, &context);
    checked += 1;
  }
  assert_eq!(checked, 120);
  println!("{checked} rows, worst difference {:e}", worst.0);
}

#[test]
fn shafts_agree_with_the_cpp_twin()
{
  let mut worst = Worst::default();
  let mut checked = 0;
  for fields in rows(SHAFT)
  {
    let x = numbers(&fields);
    let context = fields.join(" ");
    let gas = WorkingGas::new(x[0], x[1]).expect("a gas of the table");
    let stage = TurbineStage::impulse(x[2], x[3], x[4], x[5])
      .expect("a stage of the table");
    let turbine = Turbine::new(gas, stage, x[6] as usize, x[7], x[8], x[9])
      .expect("a turbine of the table");
    let pumps = [&x[10..18], &x[18..26]]
      .map(|x| ShaftPump { pump: pump_of(x), speed_ratio: x[7] });
    let rotor = Rotor::new(x[26], x[27]).expect("a rotor of the table");
    let machine =
      Turbopump::new(turbine, pumps, rotor).expect("a shaft of the table");
    let supply = TurbineSupply {
      inlet_pressure: x[28],
      inlet_temperature: x[29],
      outlet_pressure: x[30],
    };
    let lines = [&x[31..34], &x[34..37]].map(|x| DischargeLine {
      density: x[0],
      static_pressure_rise: x[1],
      resistance: x[2],
    });
    let speed = x[37];
    let state = machine.state(speed, &supply, &lines);
    // The net torque vanishes at the steady speed: compare it with the
    // torque at the start.
    let start = machine.turbine().state(0.0, &supply).torque;
    let size = start + x[41].abs();
    worst.check(state.turbine.torque, x[38], size, &context);
    for (pump, (golden, design)) in
      state.pumps.iter().zip([(x[39], x[14]), (x[40], x[22])])
    {
      worst.check(pump.volumetric_flow, golden, design, &context);
    }
    worst.check(state.load_torque, x[41], size, &context);
    worst.check(state.net_torque, x[42], size, &context);
    worst.check(state.angular_acceleration, x[43], size / x[26], &context);
    let steady = machine.steady_speed(&supply, &lines).expect("a steady speed");
    worst.check(steady, x[44], x[44], &context);
    checked += 1;
  }
  assert_eq!(checked, 80);
  println!("{checked} rows, worst difference {:e}", worst.0);
}
