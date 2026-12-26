//! An engine model frozen from a balance of [`cycle`](super::super::cycle).
//!
//! Resistances, nozzle areas and pump wheels are those that pass the flows of
//! the balance at its pressures, so the balance is a steady state of the
//! model. What a balance does not know, inertias and volumes, is an input.
//! Derivation: `documents/derivations/EngineTransients.md` sections 4.2 and 8.
//! C++ twin: `EngineDynamics/FromCycle.h`.

use cosmos_numerical::field::RealField;

use super::super::cycle::engine::{
  Cycle, Engine, EngineState, Performance, TurbineDuty};
use super::super::cycle::propellant_feed::{PropellantFeed, PumpDuty};
use super::super::cycle::turbine_gas::{burn, GasModel, GasPoint, TurbineGas};
use super::super::cycle::CycleError;
use super::super::thermochemistry::equilibrium::{
  equilibrium, CarbonPhase, StartingPoint};
use super::super::thermochemistry::gas_state::AssignedState;
use super::super::thermochemistry::reactants::PropellantStream;
use super::super::turbopump::pump::{
  Pump, PumpCharacteristic, PumpDesignPoint};
use super::super::turbopump::rotor::Rotor;
use super::super::turbopump::similarity::STANDARD_GRAVITY;
use super::super::turbopump::turbine::{
  shaft_work_fraction, turbine_nozzle_area, TurbineSupply, WorkingGas};
use super::super::turbopump::turbine_stage::TurbineStage;
use super::gas::{
  expansion_exponent, gas_state, nozzle_flow_function, reacting_content,
  GasNode, InertGas, ReactingGas};
use super::network::{
  EngineModel, GasInjector, GasVolume, Jacket, LiquidLine, NozzlePath,
  PumpUnit, Shaft, Side, TurbinePath};
use super::{fraction, not_negative, positive, DynamicsError};

/// Nodes of a gas table between the design point and the nearer of the pure
/// propellants. Chosen; a test states the error of the interpolation.
pub const NODES_TO_PURE: usize = 8;

/// Most nodes on one side of the design point. Chosen.
pub const MOST_NODES: usize = 64;

/// Step in temperature for the heat capacity, K. Chosen.
const HEAT_CAPACITY_STEP: f64 = 1.0;

/// What a balance does not say about a shaft and its turbine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShaftHardware<T: RealField>
{
  /// rad/s
  pub design_speed: T,
  /// kg m^2
  pub moment_of_inertia: T,
  /// N m. The balance holds without drag, because its efficiencies are
  /// overall ones; a drag here lowers the steady state.
  pub drag_torque: T,
  pub turbine_stage: TurbineStage<T>,
  pub turbine_stage_count: usize,
  /// Blade speed over the spouting velocity of the whole turbine.
  pub design_velocity_ratio: T,
}

/// What a balance does not say about a pump.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PumpHardware<T: RealField>
{
  pub characteristic: PumpCharacteristic<T>,
  /// Liquid that takes up the losses, kg.
  pub liquid_mass: T,
  /// Of the line from the tank, 1/m; may be zero.
  pub suction_inertance: T,
  /// What the inlet bears without loss of head, dimensionless.
  pub suction_specific_speed: T,
}

/// What a balance does not say about a line and the dome at its end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineHardware<T>
{
  /// Length over cross section, 1/m.
  pub inertance: T,
  /// Between the seat of the valve and the holes of the injector, m^3.
  pub dome_volume: T,
  /// Of the open valve in the loss between pump and dome, (0, 1].
  pub valve_share: T,
}

/// What a balance does not say about the cooling jacket.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JacketHardware<T>
{
  /// Fuel in the jacket, kg.
  pub coolant_mass: T,
  /// Of the gas side of the wall, K.
  pub wall_temperature: T,
}

/// Parts of a full-flow engine, in the order of the note, section 8.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FullFlowHardware<T: RealField>
{
  /// Oxidizer, fuel.
  pub shafts: [ShaftHardware<T>; 2],
  /// Oxidizer, fuel.
  pub pumps: [PumpHardware<T>; 2],
  /// Oxidizer to the oxidizer-rich and to the fuel-rich preburner, fuel to
  /// the oxidizer-rich and, through the jacket, to the fuel-rich preburner.
  pub lines: [LineHardware<T>; 4],
  /// Oxidizer-rich and fuel-rich preburner, the manifolds behind their
  /// turbines, chamber, m^3.
  pub volumes: [T; 5],
  pub jacket: JacketHardware<T>,
}

/// Parts of a gas generator engine, in the order of the note, section 8.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasGeneratorHardware<T: RealField>
{
  pub shaft: ShaftHardware<T>,
  /// Oxidizer, fuel.
  pub pumps: [PumpHardware<T>; 2],
  /// Oxidizer and, through the jacket, fuel to the chamber; oxidizer and fuel
  /// to the generator.
  pub lines: [LineHardware<T>; 4],
  /// Generator, exhaust duct, chamber, m^3.
  pub volumes: [T; 3],
  pub jacket: JacketHardware<T>,
}

/// Oxidizer over total mass from oxidizer over fuel.
fn oxidizer_fraction<T: RealField>(mixture_ratio: T) -> T
{
  mixture_ratio / (T::one() + mixture_ratio)
}

/// What `node` gives at the oxidizer fractions `design + k step`, in rising
/// order. The first refusal ends a side.
fn collect_nodes<T, N, F>(design: T, node: F)
  -> Result<Vec<N>, DynamicsError<T>>
where
  T: RealField,
  F: Fn(T) -> Result<N, DynamicsError<T>>,
{
  let one = T::one();
  let step =
    design.minimum(one - design) / T::from_f64(NODES_TO_PURE as f64);
  let side = |sign: T| (1..=MOST_NODES)
    .map(move |k| design + sign * T::from_f64(k as f64) * step)
    .take_while(|&x| x > T::zero() && x < one)
    .map_while(|x| node(x).ok());
  let mut nodes: Vec<N> = side(-one).collect();
  nodes.reverse();
  nodes.push(node(design)?);
  nodes.extend(side(one));
  Ok(nodes)
}

/// Heat capacity at constant pressure and composition from a difference.
fn heat_capacity<T: RealField>(gas: &TurbineGas<'_, T>, at: &GasPoint<T>)
  -> Result<T, DynamicsError<T>>
{
  let half = T::from_f64(0.5 * HEAT_CAPACITY_STEP);
  let above = gas.at(at.temperature + half, at.pressure)?;
  let below = gas.at(at.temperature - half, at.pressure)?;
  Ok((above.specific_enthalpy - below.specific_enthalpy)
    / T::from_f64(HEAT_CAPACITY_STEP))
}

fn node_of<T: RealField>(
  x: T, gas: &TurbineGas<'_, T>, at: &GasPoint<T>, exponent: T)
  -> Result<GasNode<T>, DynamicsError<T>>
{
  let gas_constant = at.pressure / (at.density * at.temperature);
  Ok(GasNode {
    oxidizer_fraction: x,
    reference_enthalpy: at.specific_enthalpy,
    temperature: at.temperature,
    heat_capacity: heat_capacity(gas, at)?,
    gas_constant,
    expansion_heat_capacity:
      exponent * gas_constant / (exponent - T::one()),
  })
}

/// The gas of a burner and the gas behind its turbine, around the design
/// point `duty`. The enthalpies are those of the propellants as they arrive
/// there, J/kg, heats of formation included.
pub fn burner_tables<'a, T: RealField>(
  engine: &Engine<'a, T>,
  model: &GasModel<'a, T>,
  duty: &TurbineDuty<T>,
  oxidizer_enthalpy: T,
  fuel_enthalpy: T,
  turbine_efficiency: T)
  -> Result<[ReactingGas<T>; 2], DynamicsError<T>>
{
  let given = engine.specification();
  let oxidizer = given.oxidizer.stream_at(oxidizer_enthalpy);
  let fuel = given.fuel.stream_at(fuel_enthalpy);
  let (inlet_pressure, outlet_pressure) =
    (duty.inlet.pressure, duty.outlet.pressure);
  // a gas that is too hot to burn or too cold behind the turbine ends both
  let node = |x: T|
  {
    let burnt = burn(
      given.table, model, &oxidizer, &fuel, &given.fuel, x / (T::one() - x),
      inlet_pressure, "burner table")?;
    let (gas, before) = (&burnt.gas, &burnt.state);
    let ideal = gas.at_entropy(before.specific_entropy, outlet_pressure)?;
    let exponent = expansion_exponent(
      before.specific_enthalpy - ideal.specific_enthalpy,
      inlet_pressure / before.density, inlet_pressure / outlet_pressure)?;
    let behind = gas.expand(before, outlet_pressure, turbine_efficiency)?;
    Ok((
      node_of(x, gas, before, exponent)?,
      node_of(x, gas, &behind, behind.isentropic_exponent)?))
  };
  let (inlet, outlet) =
    collect_nodes(oxidizer_fraction(duty.mixture_ratio), node)?
      .into_iter().unzip();
  Ok([ReactingGas::new(inlet)?, ReactingGas::new(outlet)?])
}

/// A stream that enters the chamber.
#[derive(Clone, Copy)]
struct Feed<T>
{
  oxidizer_fraction: T,
  specific_enthalpy: T,
}

impl<T: RealField> Feed<T>
{
  fn of_node(node: &GasNode<T>) -> Self
  {
    Self {
      oxidizer_fraction: node.oxidizer_fraction,
      specific_enthalpy: node.reference_enthalpy,
    }
  }
}

/// The gas of the thrust chamber: equilibrium of what `feeds` give, less the
/// heat of the design point, along the line of Eq. 4.2. `ends` are the
/// leanest and the richest gas that can arrive, with their own enthalpies.
fn chamber_table<T: RealField>(
  engine: &Engine<'_, T>, state: &EngineState<T>, feeds: [Feed<T>; 2],
  ends: Option<[Feed<T>; 2]>) -> Result<ReactingGas<T>, DynamicsError<T>>
{
  let given = engine.specification();
  let pressure = state.point.chamber_pressure;
  let design = oxidizer_fraction(state.chamber.mixture_ratio);
  let slope = (feeds[1].specific_enthalpy - feeds[0].specific_enthalpy)
    / (feeds[1].oxidizer_fraction - feeds[0].oxidizer_fraction);
  let node_at = |x: T, enthalpy: T|
  {
    let mixture = PropellantStream::mixed(
      given.oxidizer.datum(), given.fuel.datum(), x / (T::one() - x))
      .map_err(|_| DynamicsError::InvalidInput {
        name: "oxidizer fraction of a chamber node", value: x })?;
    let gas = equilibrium(
      given.table, mixture.element_amounts(),
      AssignedState::SpecificEnthalpy(enthalpy), pressure,
      CarbonPhase::GasOnly, &StartingPoint::cold());
    if !gas.is_converged()
    {
      return Err(CycleError::Thermochemistry {
        place: "chamber table", status: gas.status }.into());
    }
    let gas_constant = pressure / (gas.density * gas.temperature);
    let exponent = gas.isentropic_exponent;
    Ok(GasNode {
      oxidizer_fraction: x,
      reference_enthalpy: enthalpy,
      temperature: gas.temperature,
      heat_capacity: gas.heat_capacity,
      gas_constant,
      expansion_heat_capacity:
        exponent * gas_constant / (exponent - T::one()),
    })
  };
  // anchored at what the balance says enters the nozzle
  let mut nodes = collect_nodes(design, |x|
    node_at(x, state.chamber.specific_enthalpy + slope * (x - design)))?;
  if let Some([lowest, highest]) = ends
  {
    if lowest.oxidizer_fraction < nodes[0].oxidizer_fraction
    {
      nodes.insert(
        0, node_at(lowest.oxidizer_fraction, lowest.specific_enthalpy)?);
    }
    if highest.oxidizer_fraction > nodes[nodes.len() - 1].oxidizer_fraction
    {
      nodes.push(
        node_at(highest.oxidizer_fraction, highest.specific_enthalpy)?);
    }
  }
  ReactingGas::new(nodes)
}

fn volume_at<T: RealField>(
  size: T, table: ReactingGas<T>, inert: &InertGas<T>, x: T, pressure: T,
  burns_liquids: bool, face_pressure_ratio: T)
  -> Result<GasVolume<T>, DynamicsError<T>>
{
  positive("size of a gas volume", size)?;
  let design_content =
    reacting_content(&table, size, x, table.at(x).temperature, pressure);
  let design_state = gas_state(&table, inert, size, &design_content);
  Ok(GasVolume {
    volume: size, table, burns_liquids, face_pressure_ratio, design_content,
    design_state })
}

fn shaft_of<T: RealField>(hardware: &ShaftHardware<T>)
  -> Result<Shaft<T>, DynamicsError<T>>
{
  Ok(Shaft {
    rotor: Rotor::new(hardware.moment_of_inertia, hardware.drag_torque)?,
    design_speed: positive("design speed", hardware.design_speed)?,
  })
}

fn pump_of<T: RealField>(
  side: Side, shaft: usize, feed: &PropellantFeed<'_, T>, duty: &PumpDuty<T>,
  hardware: &PumpHardware<T>, design_speed: T)
  -> Result<PumpUnit<T>, DynamicsError<T>>
{
  positive("work of a pump at the design point", duty.isentropic_work)?;
  let density = duty.mean_density();
  let tank = feed.tank();
  let vapor_pressure = feed.fluid().vapor_pressure(tank.temperature)
    .map_err(|error| CycleError::Propellant { place: "tank", error })?;
  Ok(PumpUnit {
    side,
    shaft,
    pump: Pump::new(PumpDesignPoint {
      speed: design_speed,
      volumetric_flow: duty.mass_flow / density,
      head: duty.isentropic_work / T::from_f64(STANDARD_GRAVITY),
      efficiency: duty.isentropic_work / duty.specific_work,
    }, hardware.characteristic)?,
    density,
    tank_pressure: tank.pressure,
    tank_enthalpy: feed.tank_enthalpy(),
    vapor_pressure,
    suction_inertance:
      not_negative("suction inertance", hardware.suction_inertance)?,
    suction_specific_speed:
      positive("suction specific speed", hardware.suction_specific_speed)?,
    liquid_mass: positive("liquid in a pump", hardware.liquid_mass)?,
    // a pump without losses still needs a scale
    design_loss: (duty.specific_work - duty.isentropic_work)
      .maximum(duty.isentropic_work * T::from_f64(1.0e-3)),
  })
}

/// Where a line ends: the volume, the pressure at the injector face and
/// before the injector, Pa, the flow, kg/s, and whether it cools.
struct LineEnd<T>
{
  volume: usize,
  face_pressure: T,
  dome_pressure: T,
  flow: T,
  cools: bool,
}

fn line_of<T: RealField>(
  pump: usize, unit: &PumpUnit<T>, duty: &PumpDuty<T>, speed_of_sound: T,
  end: &LineEnd<T>, hardware: &LineHardware<T>)
  -> Result<LiquidLine<T>, DynamicsError<T>>
{
  positive("flow of a line at the design point", end.flow)?;
  let drop = positive(
    "pressure drop of a liquid injector at the design point",
    end.dome_pressure - end.face_pressure)?;
  let loss = positive(
    "pressure loss of a line at the design point",
    duty.outlet_pressure - end.dome_pressure)?;
  let per_loss = unit.density / (end.flow * end.flow);
  let dome_volume = positive("volume of a dome", hardware.dome_volume)?;
  Ok(LiquidLine {
    pump,
    volume: end.volume,
    inertance: positive("inertance of a line", hardware.inertance)?,
    resistance: loss * per_loss,
    valve_share: fraction("share of a valve", hardware.valve_share)?,
    injector_resistance: drop * per_loss,
    dome_volume,
    compliance: dome_volume / (speed_of_sound * speed_of_sound),
    cools: end.cools,
    design_flow: end.flow,
    design_injector_drop: drop,
  })
}

fn turbine_of<T: RealField>(
  path: (usize, usize, usize), volumes: &[GasVolume<T>],
  duty: &TurbineDuty<T>, efficiency: T, hardware: &ShaftHardware<T>)
  -> Result<TurbinePath<T>, DynamicsError<T>>
{
  let (from, to, shaft) = path;
  let inlet = &volumes[from].design_state;
  let gas = WorkingGas::new(inlet.gas_constant, inlet.expansion_ratio)?;
  let ratio =
    positive("design velocity ratio", hardware.design_velocity_ratio)?;
  let (stage, count) = (hardware.turbine_stage, hardware.turbine_stage_count);
  let supply = TurbineSupply {
    inlet_pressure: inlet.pressure,
    inlet_temperature: inlet.temperature,
    outlet_pressure: volumes[to].design_state.pressure,
  };
  let spouting =
    gas.spouting_velocity(inlet.temperature, supply.pressure_ratio());
  Ok(TurbinePath {
    from,
    to,
    shaft,
    stage,
    stage_count: count,
    mean_radius: ratio * spouting / hardware.design_speed,
    effective_nozzle_area:
      turbine_nozzle_area(&gas, &stage, count, duty.mass_flow, &supply)?,
    shaft_work_fraction:
      shaft_work_fraction(&stage, count, ratio, efficiency)?,
  })
}

fn nozzle_of<T: RealField>(
  from: usize, volume: &GasVolume<T>, flow: T, vacuum_thrust: T)
  -> NozzlePath<T>
{
  let gas = &volume.design_state;
  NozzlePath {
    from,
    effective_area: flow * (gas.gas_constant * gas.temperature).square_root()
      / (gas.pressure * nozzle_flow_function(gas.expansion_ratio, T::zero())),
    thrust_per_pressure: vacuum_thrust / gas.pressure,
    design_flow: flow,
  }
}

fn jacket_of<T: RealField>(
  state: &EngineState<T>, chamber: &GasVolume<T>, volume: usize, nozzle: usize,
  hardware: &JacketHardware<T>) -> Result<Option<Jacket<T>>, DynamicsError<T>>
{
  if !(state.jacket_heat_flow > T::zero())
  {
    return Ok(None);
  }
  positive(
    "gas temperature less wall temperature",
    chamber.design_state.temperature - hardware.wall_temperature)?;
  Ok(Some(Jacket {
    volume,
    nozzle,
    design_heat_flow: state.jacket_heat_flow,
    wall_temperature:
      positive("wall temperature", hardware.wall_temperature)?,
    coolant_mass: positive("fuel in the jacket", hardware.coolant_mass)?,
    design_enthalpy_rise: state.jacket_heat_flow / state.flows.jacket,
  }))
}

/// The full-flow engine `engine` in the balance `state`, with the parts of
/// `hardware`; `inert` purges and spins it up. `ambient_pressure` in Pa.
pub fn full_flow_model<T: RealField>(
  engine: &Engine<'_, T>, state: &EngineState<T>, performance: &Performance<T>,
  hardware: &FullFlowHardware<T>, inert: InertGas<T>, ambient_pressure: T)
  -> Result<EngineModel<T>, DynamicsError<T>>
{
  let given = engine.specification();
  let (Cycle::FullFlow { .. }, Some(rich), Some(lean)) =
    (given.cycle, &state.oxidizer_rich, &state.fuel_rich)
  else
  {
    return Err(DynamicsError::NotForThisCycle);
  };
  let (one, flows, losses) = (T::one(), &state.flows, &given.pressure_losses);
  let oxidizer = given.oxidizer.tank_enthalpy()
    + state.oxidizer_pump.specific_work;
  let fuel = given.fuel.tank_enthalpy() + state.fuel_pump.specific_work;
  let [rich_table, rich_exhaust] = burner_tables(
    engine, &given.oxidizer_rich_gas, rich, oxidizer, fuel,
    given.efficiencies.oxidizer_rich_turbine)?;
  let [lean_table, lean_exhaust] = burner_tables(
    engine, &given.fuel_rich_gas, lean, oxidizer, state.jacket_outlet_enthalpy,
    given.efficiencies.fuel_rich_turbine)?;
  let (x_rich, x_lean) = (
    oxidizer_fraction(rich.mixture_ratio),
    oxidizer_fraction(lean.mixture_ratio));
  let chamber = chamber_table(
    engine, state,
    [
      Feed {
        oxidizer_fraction: x_lean,
        specific_enthalpy: lean.outlet.specific_enthalpy },
      Feed {
        oxidizer_fraction: x_rich,
        specific_enthalpy: rich.outlet.specific_enthalpy },
    ],
    Some([
      Feed::of_node(&lean_exhaust.nodes()[0]),
      Feed::of_node(&rich_exhaust.nodes()[rich_exhaust.nodes().len() - 1]),
    ]))?;
  let sizes = &hardware.volumes;
  let pressure = state.point.chamber_pressure;
  let volumes = vec![
    volume_at(
      sizes[0], rich_table, &inert, x_rich, rich.inlet.pressure, true, one)?,
    volume_at(
      sizes[1], lean_table, &inert, x_lean, lean.inlet.pressure, true, one)?,
    volume_at(
      sizes[2], rich_exhaust, &inert, x_rich, rich.outlet.pressure, false,
      one)?,
    volume_at(
      sizes[3], lean_exhaust, &inert, x_lean, lean.outlet.pressure, false,
      one)?,
    volume_at(
      sizes[4], chamber, &inert, oxidizer_fraction(state.chamber.mixture_ratio),
      pressure, false, losses.face_pressure_ratio)?,
  ];
  let shafts =
    vec![shaft_of(&hardware.shafts[0])?, shaft_of(&hardware.shafts[1])?];
  let duties = [&state.oxidizer_pump, &state.fuel_pump];
  let feeds = [&given.oxidizer, &given.fuel];
  let pumps = vec![
    pump_of(Side::Oxidizer, 0, feeds[0], duties[0], &hardware.pumps[0],
      shafts[0].design_speed)?,
    pump_of(Side::Fuel, 1, feeds[1], duties[1], &hardware.pumps[1],
      shafts[1].design_speed)?,
  ];
  let to_burner = |volume: usize, burner: T, flow: T, cools: bool| LineEnd {
    volume,
    face_pressure: burner,
    dome_pressure: losses.preburner_injector.inlet_pressure(burner),
    flow,
    cools,
  };
  let (at_rich, at_lean) = (rich.inlet.pressure, lean.inlet.pressure);
  let ends = [
    (0, to_burner(0, at_rich, flows.oxidizer_to_oxidizer_rich, false)),
    (0, to_burner(1, at_lean, flows.oxidizer_to_fuel_rich, false)),
    (1, to_burner(0, at_rich, flows.fuel_to_oxidizer_rich, false)),
    (1, to_burner(1, at_lean, flows.fuel_to_fuel_rich, true)),
  ];
  let lines = ends.iter().zip(&hardware.lines).map(|((pump, end), part)|
    line_of(*pump, &pumps[*pump], duties[*pump],
      feeds[*pump].tank().speed_of_sound, end, part))
    .collect::<Result<Vec<_>, _>>()?;
  let turbines = vec![
    turbine_of((0, 2, 0), &volumes, rich,
      given.efficiencies.oxidizer_rich_turbine, &hardware.shafts[0])?,
    turbine_of((1, 3, 1), &volumes, lean,
      given.efficiencies.fuel_rich_turbine, &hardware.shafts[1])?,
  ];
  let injectors = [(2, rich), (3, lean)].into_iter().map(|(from, duty)|
  {
    let gas = &volumes[from].design_state;
    let design_drop = positive(
      "pressure drop of the main injector at the design point",
      gas.pressure - losses.face_pressure_ratio * pressure)?;
    Ok(GasInjector {
      from,
      to: 4,
      resistance:
        design_drop * gas.density / (duty.mass_flow * duty.mass_flow),
      design_drop,
    })
  }).collect::<Result<Vec<_>, DynamicsError<T>>>()?;
  let nozzles = vec![nozzle_of(
    4, &volumes[4], state.chamber.mass_flow, performance.vacuum_thrust)];
  let jacket = jacket_of(state, &volumes[4], 4, 0, &hardware.jacket)?;
  Ok(EngineModel {
    shafts, pumps, lines, volumes, turbines, injectors, nozzles,
    supplies: Vec::new(),
    jacket,
    inert,
    ambient_pressure: not_negative("ambient pressure", ambient_pressure)?,
    chamber: 4,
  })
}

/// The gas generator engine `engine` in the balance `state`; as
/// [`full_flow_model`].
pub fn gas_generator_model<T: RealField>(
  engine: &Engine<'_, T>, state: &EngineState<T>, performance: &Performance<T>,
  hardware: &GasGeneratorHardware<T>, inert: InertGas<T>, ambient_pressure: T)
  -> Result<EngineModel<T>, DynamicsError<T>>
{
  let given = engine.specification();
  let (Cycle::GasGenerator { .. }, Some(duty), Some(exhaust)) =
    (given.cycle, &state.fuel_rich, &performance.turbine_exhaust)
  else
  {
    return Err(DynamicsError::NotForThisCycle);
  };
  let (one, flows, losses) = (T::one(), &state.flows, &given.pressure_losses);
  let oxidizer = given.oxidizer.tank_enthalpy()
    + state.oxidizer_pump.specific_work;
  let fuel = given.fuel.tank_enthalpy() + state.fuel_pump.specific_work;
  let efficiency = given.efficiencies.fuel_rich_turbine;
  let [generator, duct] = burner_tables(
    engine, &given.fuel_rich_gas, duty, oxidizer, fuel, efficiency)?;
  // pure propellants meet in the chamber: oxidizer fractions 0 and 1
  let chamber = chamber_table(
    engine, state,
    [
      Feed {
        oxidizer_fraction: T::zero(),
        specific_enthalpy: state.jacket_outlet_enthalpy },
      Feed { oxidizer_fraction: one, specific_enthalpy: oxidizer },
    ],
    None)?;
  let sizes = &hardware.volumes;
  let pressure = state.point.chamber_pressure;
  let x = oxidizer_fraction(duty.mixture_ratio);
  let volumes = vec![
    volume_at(
      sizes[0], generator, &inert, x, duty.inlet.pressure, true, one)?,
    volume_at(sizes[1], duct, &inert, x, duty.outlet.pressure, false, one)?,
    volume_at(
      sizes[2], chamber, &inert, oxidizer_fraction(state.chamber.mixture_ratio),
      pressure, true, losses.face_pressure_ratio)?,
  ];
  let shafts = vec![shaft_of(&hardware.shaft)?];
  let speed = shafts[0].design_speed;
  let duties = [&state.oxidizer_pump, &state.fuel_pump];
  let feeds = [&given.oxidizer, &given.fuel];
  let pumps = vec![
    pump_of(Side::Oxidizer, 0, feeds[0], duties[0], &hardware.pumps[0],
      speed)?,
    pump_of(Side::Fuel, 0, feeds[1], duties[1], &hardware.pumps[1], speed)?,
  ];
  let face = losses.face_pressure_ratio * pressure;
  let to_chamber = |flow: T, cools: bool| LineEnd {
    volume: 2,
    face_pressure: face,
    dome_pressure: losses.liquid_injector.inlet_pressure(face),
    flow,
    cools,
  };
  let to_generator = |flow: T| LineEnd {
    volume: 0,
    face_pressure: duty.inlet.pressure,
    dome_pressure:
      losses.preburner_injector.inlet_pressure(duty.inlet.pressure),
    flow,
    cools: false,
  };
  let ends = [
    (0, to_chamber(flows.oxidizer_to_chamber, false)),
    (1, to_chamber(flows.fuel_to_chamber, true)),
    (0, to_generator(flows.oxidizer_to_fuel_rich)),
    (1, to_generator(flows.fuel_to_fuel_rich)),
  ];
  let lines = ends.iter().zip(&hardware.lines).map(|((pump, end), part)|
    line_of(*pump, &pumps[*pump], duties[*pump],
      feeds[*pump].tank().speed_of_sound, end, part))
    .collect::<Result<Vec<_>, _>>()?;
  let turbines =
    vec![turbine_of((0, 1, 0), &volumes, duty, efficiency, &hardware.shaft)?];
  let nozzles = vec![
    nozzle_of(
      2, &volumes[2], state.chamber.mass_flow,
      state.chamber.mass_flow * performance.chamber_vacuum_exhaust_velocity),
    nozzle_of(
      1, &volumes[1], exhaust.mass_flow,
      exhaust.mass_flow * exhaust.vacuum_exhaust_velocity),
  ];
  let jacket = jacket_of(state, &volumes[2], 2, 0, &hardware.jacket)?;
  Ok(EngineModel {
    shafts, pumps, lines, volumes, turbines, injectors: Vec::new(), nozzles,
    supplies: Vec::new(),
    jacket,
    inert,
    ambient_pressure: not_negative("ambient pressure", ambient_pressure)?,
    chamber: 2,
  })
}

#[cfg(test)]
mod tests
{
  use super::*;
  use super::super::demonstration::{
    full_flow_hardware, gas_generator_hardware, HELIUM_GAS_CONSTANT};
  use crate::liquid_engine::cycle::raptor_class::{
    Assumptions, MethaneAndOxygen, RAPTOR_3};
  use crate::liquid_engine::cycle::turbine_gas::BurnerChemistry;

  #[test]
  fn the_tables_are_the_gas_of_the_cycle()
  {
    let materials = MethaneAndOxygen::<f64>::new().unwrap();
    let assumed = Assumptions::sourced(BurnerChemistry::Equilibrium);
    let engine = Engine::new(
      materials.specification(&RAPTOR_3, &assumed, None).unwrap()).unwrap();
    let state = materials.balance(&RAPTOR_3, &assumed).unwrap().state;
    let given = engine.specification();
    let oxidizer = given.oxidizer.tank_enthalpy()
      + state.oxidizer_pump.specific_work;
    let cases = [
      (state.oxidizer_rich.unwrap(), &given.oxidizer_rich_gas,
        given.fuel.tank_enthalpy() + state.fuel_pump.specific_work, 0.5),
      (state.fuel_rich.unwrap(), &given.fuel_rich_gas,
        state.jacket_outlet_enthalpy, 1.5),
    ];
    for (duty, model, fuel, tolerance) in cases
    {
      let [before, behind] =
        burner_tables(&engine, model, &duty, oxidizer, fuel, 0.79).unwrap();
      let design = oxidizer_fraction(duty.mixture_ratio);
      let (inlet, outlet) = (before.at(design), behind.at(design));
      assert!((inlet.temperature - duty.inlet.temperature).abs() < 1.0e-8);
      assert!((outlet.temperature - duty.outlet.temperature).abs() < 1.0e-6);
      assert!((outlet.reference_enthalpy - duty.outlet.specific_enthalpy).abs()
        < 1.0e-3);
      // the perfect gas of the table gives up the enthalpy of the real one
      let gamma = inlet.expansion_heat_capacity
        / (inlet.expansion_heat_capacity - inlet.gas_constant);
      let drop = WorkingGas::new(inlet.gas_constant, gamma).unwrap()
        .isentropic_enthalpy_drop(inlet.temperature, duty.pressure_ratio());
      assert!((drop * 0.79 / duty.specific_work() - 1.0).abs() < 1.0e-9);
      // halfway between nodes, where the interpolation is worst
      let mut worst = 0.0f64;
      for pair in before.nodes().windows(2)
      {
        let x = 0.5 * (pair[0].oxidizer_fraction + pair[1].oxidizer_fraction);
        let exact = burn(
          given.table, model, &given.oxidizer.stream_at(oxidizer),
          &given.fuel.stream_at(fuel), &given.fuel, x / (1.0 - x),
          duty.inlet.pressure, "test").unwrap().state;
        let table = before.at(x);
        // on the line of mixing the enthalpy is linear, so it is exact
        assert!((table.reference_enthalpy / exact.specific_enthalpy - 1.0)
          .abs() < 1.0e-9);
        worst = worst.max((table.temperature - exact.temperature).abs());
      }
      assert!(worst < tolerance, "{worst}");
    }
  }

  #[test]
  fn hardware_that_cannot_be_is_refused()
  {
    let materials = MethaneAndOxygen::<f64>::new().unwrap();
    let assumed = Assumptions::sourced(BurnerChemistry::Equilibrium);
    let engine = Engine::new(
      materials.specification(&RAPTOR_3, &assumed, None).unwrap()).unwrap();
    let balance = materials.balance(&RAPTOR_3, &assumed).unwrap();
    let helium = InertGas::new(HELIUM_GAS_CONSTANT, 5.0 / 3.0).unwrap();
    let build = |hardware: &FullFlowHardware<f64>| full_flow_model(
      &engine, &balance.state, &balance.performance, hardware, helium, 1.0e5);
    let good = full_flow_hardware().unwrap();
    assert!(build(&good).is_ok());
    let spoil: [fn(&mut FullFlowHardware<f64>); 12] = [
      |h| h.shafts[0].moment_of_inertia = 0.0,
      |h| h.shafts[1].design_speed = -1.0,
      |h| h.shafts[1].drag_torque = -1.0,
      |h| h.shafts[0].design_velocity_ratio = f64::NAN,
      |h| h.pumps[0].liquid_mass = 0.0,
      |h| h.pumps[1].suction_inertance = -1.0,
      |h| h.pumps[1].suction_specific_speed = 0.0,
      |h| h.lines[2].inertance = 0.0,
      |h| h.lines[3].dome_volume = 0.0,
      |h| h.lines[0].valve_share = 1.1,
      |h| h.volumes[4] = f64::INFINITY,
      |h| h.jacket.wall_temperature = 5000.0,
    ];
    for (k, change) in spoil.into_iter().enumerate()
    {
      let mut hardware = good;
      change(&mut hardware);
      assert!(build(&hardware).is_err(), "{k}");
    }
    assert!(matches!(
      gas_generator_model(
        &engine, &balance.state, &balance.performance,
        &gas_generator_hardware().unwrap(), helium, 1.0e5),
      Err(DynamicsError::NotForThisCycle)));
  }
}
