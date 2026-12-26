//! Two engines to try the equations on: a full-flow engine around the balance
//! of [`raptor_class`](super::super::cycle::raptor_class) and a gas generator
//! engine of the same propellants.
//!
//! **Every number in this file is an estimate without a source.** Inertias,
//! speeds, volumes, lines, valve times and start sequences of Raptor or any
//! engine like it are not public. The values were chosen once, by the size of
//! the flows; they show what the equations do and not what a real engine does.
//! Derivation: `documents/derivations/EngineTransients.md` section 13. C++
//! twin: `EngineDynamics/Demonstration.h`.

use super::super::cycle::design_balance::{design_balance, sized_for_thrust};
use super::super::cycle::engine::{Cycle, Engine};
use super::super::cycle::raptor_class::{
  Assumptions, MethaneAndOxygen, PublicEngine, RAPTOR_3, SEA_LEVEL_PRESSURE};
use super::super::cycle::turbine_gas::BurnerChemistry;
use super::super::turbopump::pump::PumpCharacteristic;
use super::super::turbopump::turbine_stage::TurbineStage;
use super::from_cycle::{
  full_flow_model, gas_generator_model, FullFlowHardware,
  GasGeneratorHardware, JacketHardware, LineHardware, PumpHardware,
  ShaftHardware};
use super::gas::InertGas;
use super::network::EngineModel;
use super::simulation::{Controls, Igniter, Simulation};
use super::valve::ValveSchedule;
use super::DynamicsError;

/// Of helium, J/(kg K): the molar gas constant over 4.0026 g/mol.
pub const HELIUM_GAS_CONSTANT: f64 = 2077.3;

/// Of a monatomic gas.
pub const HELIUM_HEAT_CAPACITY_RATIO: f64 = 5.0 / 3.0;

/// Temperature of the engine and of the helium bottles, K.
pub const AMBIENT_TEMPERATURE: f64 = 293.15;

/// Suction specific speed that the inlets bear. An inducer reaches 15.
const SUCTION_SPECIFIC_SPEED: f64 = 15.0;

/// Chamber pressure of the gas generator engine, Pa.
const GAS_GENERATOR_CHAMBER_PRESSURE: f64 = 1.0e7;

/// A nozzle angle of 20 degrees and blades without incidence at the velocity
/// ratio of one stage; velocity coefficients of nozzles and blades.
const NOZZLE_ANGLE: f64 = 20.0 * core::f64::consts::PI / 180.0;
const NOZZLE_COEFFICIENT: f64 = 0.97;
const BLADE_COEFFICIENT: f64 = 0.93;

fn pump(liquid_mass: f64, suction_inertance: f64) -> PumpHardware<f64>
{
  PumpHardware {
    characteristic: PumpCharacteristic::generic_centrifugal(),
    liquid_mass,
    suction_inertance,
    suction_specific_speed: SUCTION_SPECIFIC_SPEED,
  }
}

fn line(inertance: f64, dome_volume: f64) -> LineHardware<f64>
{
  LineHardware { inertance, dome_volume, valve_share: 0.2 }
}

/// Of the full-flow engine.
pub fn full_flow_hardware()
  -> Result<FullFlowHardware<f64>, DynamicsError<f64>>
{
  let shaft = |design_speed: f64, moment_of_inertia: f64|
    Ok::<_, DynamicsError<f64>>(ShaftHardware {
      design_speed,
      moment_of_inertia,
      drag_torque: 0.0,
      turbine_stage: TurbineStage::half_reaction(
        NOZZLE_ANGLE, 0.7, NOZZLE_COEFFICIENT, BLADE_COEFFICIENT)?,
      turbine_stage_count: 1,
      design_velocity_ratio: 0.7,
    });
  Ok(FullFlowHardware {
    shafts: [shaft(1500.0, 1.0)?, shaft(3000.0, 0.3)?],
    pumps: [pump(20.0, 20.0), pump(5.0, 20.0)],
    lines: [
      line(50.0, 3.0e-3), line(500.0, 3.0e-4), line(1000.0, 3.0e-4),
      line(200.0, 3.0e-3)],
    volumes: [5.0e-3, 5.0e-3, 5.0e-3, 5.0e-3, 4.0e-2],
    jacket: JacketHardware { coolant_mass: 5.0, wall_temperature: 800.0 },
  })
}

/// The full-flow engine of the size of Raptor 3 at sea level.
pub fn full_flow_engine(
  materials: &MethaneAndOxygen<f64>, chemistry: BurnerChemistry<f64>)
  -> Result<EngineModel<f64>, DynamicsError<f64>>
{
  let assumed = Assumptions::sourced(chemistry);
  let engine =
    Engine::new(materials.specification(&RAPTOR_3, &assumed, None)?)?;
  let balanced = materials.balance(&RAPTOR_3, &assumed)?;
  full_flow_model(
    &engine, &balanced.state, &balanced.performance, &full_flow_hardware()?,
    InertGas::new(HELIUM_GAS_CONSTANT, HELIUM_HEAT_CAPACITY_RATIO)?,
    SEA_LEVEL_PRESSURE)
}

/// Of the gas generator engine.
pub fn gas_generator_hardware()
  -> Result<GasGeneratorHardware<f64>, DynamicsError<f64>>
{
  Ok(GasGeneratorHardware {
    shaft: ShaftHardware {
      design_speed: 1200.0,
      moment_of_inertia: 2.0,
      drag_torque: 0.0,
      turbine_stage: TurbineStage::impulse(
        NOZZLE_ANGLE, 0.35, NOZZLE_COEFFICIENT, BLADE_COEFFICIENT)?,
      turbine_stage_count: 1,
      design_velocity_ratio: 0.35,
    },
    pumps: [pump(20.0, 20.0), pump(5.0, 20.0)],
    lines: [
      line(50.0, 5.0e-3), line(200.0, 5.0e-3), line(2000.0, 2.0e-4),
      line(2000.0, 3.0e-4)],
    volumes: [5.0e-3, 2.0e-2, 0.1],
    jacket: JacketHardware { coolant_mass: 5.0, wall_temperature: 800.0 },
  })
}

/// A gas generator engine of 1 MN at sea level and 100 bar.
pub fn gas_generator_engine(materials: &MethaneAndOxygen<f64>)
  -> Result<EngineModel<f64>, DynamicsError<f64>>
{
  let mut assumed = Assumptions::sourced(BurnerChemistry::Equilibrium);
  assumed.turbine_efficiency = 0.6;
  let public = PublicEngine {
    thrust: 1.0e6,
    ambient_pressure: SEA_LEVEL_PRESSURE,
    chamber_pressure: GAS_GENERATOR_CHAMBER_PRESSURE,
    mixture_ratio: 3.2,
    area_ratio: 16.0,
    ..RAPTOR_3
  };
  let cycle = Cycle::GasGenerator {
    gas_temperature: 900.0,
    turbine_pressure_ratio: 15.0,
    generator_pressure_ratio: 0.8,
    exhaust_area_ratio: 4.0,
    exhaust_efficiency: 0.95,
  };
  let engine =
    Engine::new(materials.specification(&public, &assumed, Some(cycle))?)?;
  let (state, performance) = sized_for_thrust(
    &engine, &design_balance(&engine, public.chamber_pressure)?,
    public.thrust, public.ambient_pressure)?;
  gas_generator_model(
    &engine, &state, &performance, &gas_generator_hardware()?,
    InertGas::new(HELIUM_GAS_CONSTANT, HELIUM_HEAT_CAPACITY_RATIO)?,
    public.ambient_pressure)
}

/// Time of the cut-off command in the runs below, s.
pub const CUTOFF_TIME: f64 = 3.0;

/// Fastest motion of a valve, 1/s.
const VALVE_RATE: f64 = 20.0;

/// Pressure of the helium bottles, Pa.
const BOTTLE_PRESSURE: f64 = 3.0e7;

/// Time in which a line valve opens and in which it shuts, s.
const OPENING_TIME: f64 = 0.2;
const SHUTTING_TIME: f64 = 0.1;

/// A line valve that starts to open at `opening`, s, and to shut `delay`, s,
/// after the cut-off command.
fn line_valve(opening: f64, delay: f64)
  -> Result<ValveSchedule<f64>, DynamicsError<f64>>
{
  let shutting = CUTOFF_TIME + delay;
  ValveSchedule::new(
    vec![opening, opening + OPENING_TIME, shutting, shutting + SHUTTING_TIME],
    vec![0.0, 1.0, 1.0, 0.0], VALVE_RATE)
}

/// Spin gas from time zero to `end`, s.
fn spin_valve(end: f64) -> Result<ValveSchedule<f64>, DynamicsError<f64>>
{
  ValveSchedule::new(
    vec![0.0, 0.05, end, end + 0.1], vec![0.0, 1.0, 1.0, 0.0], VALVE_RATE)
}

/// Igniters that are on until two seconds, in a volume above one bar.
fn igniters(count: usize) -> Vec<Igniter<f64>>
{
  vec![Igniter { on_time: 0.0, off_time: 2.0, minimum_pressure: 1.0e5 }; count]
}

/// The gas generator engine from rest with spin gas in the generator: main
/// valves first, then those of the generator; at `CUTOFF_TIME` the valves of
/// the generator shut first.
pub fn gas_generator_run(materials: &MethaneAndOxygen<f64>)
  -> Result<Simulation<f64>, DynamicsError<f64>>
{
  let model = gas_generator_engine(materials)?
    .with_supply(0, 2.2e-4, BOTTLE_PRESSURE, AMBIENT_TEMPERATURE)?;
  let controls = Controls {
    line_valves: vec![
      line_valve(0.2, 0.1)?, line_valve(0.2, 0.1)?, line_valve(0.3, 0.0)?,
      line_valve(0.3, 0.0)?],
    supply_valves: vec![spin_valve(0.6)?],
    igniters: igniters(model.volumes.len()),
  };
  Simulation::at_rest(model, controls, AMBIENT_TEMPERATURE)
}

/// The full-flow engine from rest with spin gas in both preburners. The areas
/// of the bottle valves and the times of the line valves were searched for a
/// start in which burners go out rarely and turbines stay cool. At
/// `CUTOFF_TIME` the valves of the minor flows, which set the power, shut
/// first.
pub fn full_flow_run(
  materials: &MethaneAndOxygen<f64>, chemistry: BurnerChemistry<f64>)
  -> Result<Simulation<f64>, DynamicsError<f64>>
{
  let model = full_flow_engine(materials, chemistry)?
    .with_supply(0, 3.0e-4, BOTTLE_PRESSURE, AMBIENT_TEMPERATURE)?
    .with_supply(1, 3.2e-4, BOTTLE_PRESSURE, AMBIENT_TEMPERATURE)?;
  let controls = Controls {
    line_valves: vec![
      line_valve(0.07, 0.1)?, line_valve(0.28, 0.0)?, line_valve(0.22, 0.0)?,
      line_valve(0.05, 0.1)?],
    supply_valves: vec![spin_valve(0.6)?, spin_valve(0.6)?],
    igniters: igniters(model.volumes.len()),
  };
  Simulation::at_rest(model, controls, AMBIENT_TEMPERATURE)
}
