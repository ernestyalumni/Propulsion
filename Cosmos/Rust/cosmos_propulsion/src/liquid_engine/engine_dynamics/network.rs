//! The equations of an engine: gas volumes, liquid lines with a dome at their
//! end, shafts, and the paths between them.
//!
//! [`EngineModel::evaluate`] calculates every flow, pressure and torque of one
//! state, and [`EngineModel::rates`] the time derivatives of all states and
//! accumulators from them. Derivation:
//! `documents/derivations/EngineTransients.md` sections 3 to 8. C++ twin:
//! `EngineDynamics/Network.h`.

use cosmos_numerical::field::RealField;

use super::super::turbopump::pump::Pump;
use super::super::turbopump::rotor::Rotor;
use super::super::turbopump::suction::{
  net_positive_suction_head, required_net_positive_suction_head};
use super::super::turbopump::turbine::{Turbine, TurbineSupply, WorkingGas};
use super::super::turbopump::turbine_stage::TurbineStage;
use super::gas::{
  gas_state, nozzle_flow_function, GasContent, InertGas, ReactingGas,
  VolumeState};
use super::{positive, DynamicsError};

/// Share of the design pressure drop of an orifice below which its flow is
/// taken from a parabola, because the root has an infinite slope at no drop.
/// Chosen: it lies far below every drop of a running engine.
pub const SMOOTHED_DROP_SHARE: f64 = 1.0e-3;

/// Opening of a line valve up to which it counts as shut. Chosen: its loss is
/// 1e12 times that of the open valve, and round-off of a schedule stays below.
pub const SEATED_OPENING: f64 = 1.0e-6;

/// Exponent of the mass flux in the heat transfer to the wall. Bartz, Sutton
/// Eq. 8-22.
pub const HEAT_FLUX_EXPONENT: f64 = 0.8;

/// Tank of a propellant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side
{
  Oxidizer,
  Fuel,
}

/// A rotor and its design speed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shaft<T: RealField>
{
  pub rotor: Rotor<T>,
  /// rad/s
  pub design_speed: T,
}

/// A pump with its tank and suction line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PumpUnit<T: RealField>
{
  pub side: Side,
  pub shaft: usize,
  pub pump: Pump<T>,
  /// Mean in the pump, kg/m^3.
  pub density: T,
  /// Pa
  pub tank_pressure: T,
  /// J/kg, heat of formation included.
  pub tank_enthalpy: T,
  /// In the tank, Pa.
  pub vapor_pressure: T,
  /// 1/m
  pub suction_inertance: T,
  /// What the inlet bears without loss of head, dimensionless.
  pub suction_specific_speed: T,
  /// Liquid that takes up the losses, kg.
  pub liquid_mass: T,
  /// Shaft less isentropic work at the design point, J/kg.
  pub design_loss: T,
}

/// A line from a pump through a valve to the dome of an injector.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiquidLine<T>
{
  pub pump: usize,
  /// The gas volume behind the injector.
  pub volume: usize,
  /// 1/m
  pub inertance: T,
  /// With an open valve: pressure loss times density over flow squared, 1/m^4.
  pub resistance: T,
  /// Of the open valve in that resistance, (0, 1].
  pub valve_share: T,
  /// 1/m^4
  pub injector_resistance: T,
  /// m^3
  pub dome_volume: T,
  /// kg/Pa
  pub compliance: T,
  /// The line cools the thrust chamber.
  pub cools: bool,
  /// kg/s
  pub design_flow: T,
  /// Injector pressure drop at the design point, Pa.
  pub design_injector_drop: T,
}

impl<T: RealField> LiquidLine<T>
{
  /// Resistance with the valve `opening` in (0, 1], 1/m^4. Note, Eq. 3.2.
  pub fn resistance_at(&self, opening: T) -> T
  {
    let one = T::one();
    self.resistance
      * ((one - self.valve_share) + self.valve_share / (opening * opening))
  }

  /// Mass in the full dome under the pressure `back`, Pa, behind its holes.
  pub fn priming_mass(&self, density: T, back: T) -> T
  {
    density * self.dome_volume + self.compliance * back
  }
}

/// A stirred volume of gas.
#[derive(Clone, Debug, PartialEq)]
pub struct GasVolume<T: RealField>
{
  /// m^3
  pub volume: T,
  pub table: ReactingGas<T>,
  /// Its gas is made in it from liquids, so that it has to be lit.
  pub burns_liquids: bool,
  /// Static pressure at the injector face over the pressure of the volume.
  pub face_pressure_ratio: T,
  /// At the design point.
  pub design_content: GasContent<T>,
  pub design_state: VolumeState<T>,
}

/// A turbine between two volumes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurbinePath<T: RealField>
{
  pub from: usize,
  pub to: usize,
  pub shaft: usize,
  pub stage: TurbineStage<T>,
  pub stage_count: usize,
  /// m
  pub mean_radius: T,
  /// m^2
  pub effective_nozzle_area: T,
  pub shaft_work_fraction: T,
}

/// An injector for gas between two volumes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasInjector<T>
{
  pub from: usize,
  pub to: usize,
  /// 1/m^4
  pub resistance: T,
  /// Pa
  pub design_drop: T,
}

/// A nozzle to the outside.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NozzlePath<T>
{
  pub from: usize,
  /// m^2
  pub effective_area: T,
  /// Vacuum thrust over the pressure of the volume, m^2.
  pub thrust_per_pressure: T,
  /// kg/s
  pub design_flow: T,
}

/// A bottle of inert gas that keeps its state, with a valve to a volume.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GasSupply<T>
{
  pub to: usize,
  /// Of the open valve, m^2.
  pub effective_area: T,
  /// Pa
  pub pressure: T,
  /// K
  pub temperature: T,
}

/// The cooling jacket: heat from a volume into one line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jacket<T>
{
  /// The volume that loses the heat.
  pub volume: usize,
  /// The nozzle whose flow sets the heat transfer.
  pub nozzle: usize,
  /// W
  pub design_heat_flow: T,
  /// Of the gas side of the wall, K.
  pub wall_temperature: T,
  /// kg
  pub coolant_mass: T,
  /// J/kg
  pub design_enthalpy_rise: T,
}

/// An engine as plain data. The functions of
/// [`from_cycle`](super::from_cycle) build and check it.
#[derive(Clone, Debug, PartialEq)]
pub struct EngineModel<T: RealField>
{
  pub shafts: Vec<Shaft<T>>,
  pub pumps: Vec<PumpUnit<T>>,
  pub lines: Vec<LiquidLine<T>>,
  pub volumes: Vec<GasVolume<T>>,
  pub turbines: Vec<TurbinePath<T>>,
  pub injectors: Vec<GasInjector<T>>,
  pub nozzles: Vec<NozzlePath<T>>,
  pub supplies: Vec<GasSupply<T>>,
  pub jacket: Option<Jacket<T>>,
  pub inert: InertGas<T>,
  /// Pa
  pub ambient_pressure: T,
  /// The volume whose pressure is the chamber pressure.
  pub chamber: usize,
}

/// What changes only between steps: what burns and which domes are full.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Flags
{
  /// By volume; not read for a volume that is fed by gas.
  pub lit: Vec<bool>,
  /// By line.
  pub primed: Vec<bool>,
}

/// Positions of the valves, 0 shut to 1 open.
#[derive(Clone, Debug, PartialEq)]
pub struct Openings<T>
{
  pub lines: Vec<T>,
  pub supplies: Vec<T>,
}

/// A line and its dome at one instant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineState<T>
{
  /// kg/s
  pub flow: T,
  /// kg/s^2
  pub flow_rate: T,
  /// Pa
  pub dome_pressure: T,
  /// At the injector face, Pa.
  pub back_pressure: T,
  /// kg/s
  pub injected_flow: T,
  /// Of what is injected, J/kg.
  pub specific_enthalpy: T,
}

/// A pump at one instant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PumpInstant<T>
{
  /// kg/s
  pub flow: T,
  /// Pa
  pub inlet_pressure: T,
  /// Pa
  pub outlet_pressure: T,
  /// N m
  pub torque: T,
  /// Turned into heat, W.
  pub dissipation: T,
  /// Net positive suction head less what the inlet needs, m.
  pub cavitation_margin: T,
}

/// A gas path at one instant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PathState<T>
{
  /// kg/s
  pub flow: T,
  /// Shaft torque of a turbine, N m; zero for the other paths.
  pub torque: T,
}

/// Everything that follows from one state.
#[derive(Clone, Debug, PartialEq)]
pub struct Instant<T>
{
  pub speeds: Vec<T>,
  pub lines: Vec<LineState<T>>,
  pub pumps: Vec<PumpInstant<T>>,
  pub volumes: Vec<VolumeState<T>>,
  pub turbines: Vec<PathState<T>>,
  pub injectors: Vec<PathState<T>>,
  pub nozzles: Vec<PathState<T>>,
  pub supplies: Vec<PathState<T>>,
  /// Through the wall of the chamber, W.
  pub jacket_heat_flow: T,
  /// In vacuum, N.
  pub vacuum_thrust: T,
}

/// Masses of each kind and energy of a volume.
const VOLUME_STATES: usize = 4;

/// Accumulators that every engine has, before those of the shafts.
const COMMON_ACCUMULATORS: usize = 11;
/// Turbine, pump and drag work.
const SHAFT_ACCUMULATORS: usize = 3;

/// Places of the accumulators behind the proper states, in kg, J and N s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Accumulator
{
  PumpedOxidizer,
  PumpedFuel,
  SuppliedMass,
  NozzleMass,
  UnburntOxidizer,
  UnburntFuel,
  InjectedEnthalpy,
  SuppliedEnthalpy,
  NozzleEnthalpy,
  JacketHeat,
  /// Vacuum impulse.
  Impulse,
}

/// `sqrt(drop)`, but below `smoothed` the parabola that joins it with the same
/// value and slope and ends at zero. Zero for a negative drop.
fn smoothed_root<T: RealField>(drop: T, smoothed: T) -> T
{
  if !(drop > T::zero())
  {
    return T::zero();
  }
  if drop >= smoothed
  {
    return drop.square_root();
  }
  let share = drop / smoothed;
  smoothed.square_root() * share
    * (T::from_f64(1.5) - T::from_f64(0.5) * share)
}

impl<T: RealField> EngineModel<T>
{
  /// Adds a bottle of inert gas that blows into the volume `to` through an
  /// open area in m^2, from a pressure in Pa and a temperature in K.
  pub fn with_supply(mut self, to: usize, effective_area: T, pressure: T,
    temperature: T) -> Result<Self, DynamicsError<T>>
  {
    if to >= self.volumes.len()
    {
      return Err(DynamicsError::InvalidInput {
        name: "volume of a supply", value: T::from_f64(to as f64) });
    }
    self.supplies.push(GasSupply {
      to,
      effective_area: positive("area of a supply", effective_area)?,
      pressure: positive("pressure of a supply", pressure)?,
      temperature: positive("temperature of a supply", temperature)?,
    });
    Ok(self)
  }

  pub(super) fn flow_index(&self, line: usize) -> usize
  {
    self.shafts.len() + line
  }

  pub(super) fn dome_index(&self, line: usize) -> usize
  {
    self.flow_index(self.lines.len()) + line
  }

  pub(super) fn heat_index(&self, pump: usize) -> usize
  {
    self.dome_index(self.lines.len()) + pump
  }

  pub(super) fn jacket_index(&self) -> usize
  {
    self.heat_index(self.pumps.len())
  }

  pub(super) fn volume_index(&self, volume: usize) -> usize
  {
    self.jacket_index() + usize::from(self.jacket.is_some())
      + VOLUME_STATES * volume
  }

  /// States that act on the rates; the accumulators follow them.
  pub fn proper_state_count(&self) -> usize
  {
    self.volume_index(self.volumes.len())
  }

  pub fn state_count(&self) -> usize
  {
    self.shaft_accumulator(self.shafts.len())
  }

  /// Place of an accumulator in the state.
  pub fn accumulator(&self, which: Accumulator) -> usize
  {
    self.proper_state_count() + which as usize
  }

  /// Place of the turbine work of a shaft, J; pump and drag work follow.
  pub fn shaft_accumulator(&self, shaft: usize) -> usize
  {
    self.proper_state_count() + COMMON_ACCUMULATORS
      + SHAFT_ACCUMULATORS * shaft
  }

  pub fn content(&self, volume: usize, state: &[T]) -> GasContent<T>
  {
    let first = self.volume_index(volume);
    GasContent {
      oxidizer_mass: state[first],
      fuel_mass: state[first + 1],
      inert_mass: state[first + 2],
      energy: state[first + 3],
    }
  }

  pub(super) fn set_content(
    &self, volume: usize, content: &GasContent<T>, state: &mut [T])
  {
    let first = self.volume_index(volume);
    state[first] = content.oxidizer_mass;
    state[first + 1] = content.fuel_mass;
    state[first + 2] = content.inert_mass;
    state[first + 3] = content.energy;
  }

  /// A typical size of every proper state, in its unit.
  pub fn scales(&self) -> Vec<T>
  {
    let mut scales: Vec<T> =
      self.shafts.iter().map(|shaft| shaft.design_speed).collect();
    scales.extend(self.lines.iter().map(|line| line.design_flow));
    scales.extend(self.lines.iter().map(|line|
      self.pumps[line.pump].density * line.dome_volume));
    scales.extend(self.pumps.iter().map(|unit| unit.design_loss));
    scales.extend(self.jacket.iter().map(|jacket| jacket.design_enthalpy_rise));
    for volume in &self.volumes
    {
      let mass = volume.design_content.mass();
      let design = &volume.design_state;
      let heat = design.expansion_ratio / (design.expansion_ratio - T::one())
        * design.gas_constant * design.temperature;
      scales.extend([mass, mass, mass, mass * heat]);
    }
    scales
  }

  /// Flows, pressures and torques of a state. Refused where the gas of a
  /// volume is not a gas.
  pub fn evaluate(&self, flags: &Flags, openings: &Openings<T>, state: &[T])
    -> Result<Instant<T>, DynamicsError<T>>
  {
    let zero = T::zero();
    let speeds = state[..self.shafts.len()].to_vec();
    let volumes: Vec<VolumeState<T>> = self.volumes.iter().enumerate()
      .map(|(k, volume)| gas_state(
        &volume.table, &self.inert, volume.volume, &self.content(k, state)))
      .collect();
    let mut lines: Vec<LineState<T>> = self.lines.iter().enumerate()
      .map(|(k, line)| self.dome(k, line, flags.primed[k], &volumes, state))
      .collect();
    let pumps: Vec<PumpInstant<T>> = (0..self.pumps.len())
      .map(|k| self.pump(k, &speeds, openings, state, &mut lines)).collect();

    let turbines = self.turbines.iter().map(|path|
    {
      let (inlet, outlet) = (&volumes[path.from], &volumes[path.to]);
      let gas = WorkingGas::new(inlet.gas_constant, inlet.expansion_ratio)?;
      let turbine = Turbine::new(
        gas, path.stage, path.stage_count, path.mean_radius,
        path.effective_nozzle_area, path.shaft_work_fraction)?;
      let found = turbine.state(speeds[path.shaft], &TurbineSupply {
        inlet_pressure: inlet.pressure,
        inlet_temperature: inlet.temperature,
        outlet_pressure: outlet.pressure,
      });
      Ok(PathState { flow: found.mass_flow, torque: found.torque })
    }).collect::<Result<Vec<_>, DynamicsError<T>>>()?;
    let injectors = self.injectors.iter().map(|path|
    {
      let inlet = &volumes[path.from];
      let face =
        self.volumes[path.to].face_pressure_ratio * volumes[path.to].pressure;
      let root = smoothed_root(
        inlet.pressure - face,
        T::from_f64(SMOOTHED_DROP_SHARE) * path.design_drop);
      PathState {
        flow: (inlet.density / path.resistance).square_root() * root,
        torque: zero,
      }
    }).collect();
    let expand = |area: T, pressure: T, temperature: T, constant: T, gamma: T,
      back: T| PathState {
        flow: area * pressure * nozzle_flow_function(gamma, back / pressure)
          / (constant * temperature).square_root(),
        torque: zero,
      };
    let nozzles: Vec<PathState<T>> = self.nozzles.iter().map(|nozzle|
    {
      let gas = &volumes[nozzle.from];
      expand(nozzle.effective_area, gas.pressure, gas.temperature,
        gas.gas_constant, gas.expansion_ratio, self.ambient_pressure)
    }).collect();
    let supplies = self.supplies.iter().zip(&openings.supplies)
      .map(|(supply, &opening)| expand(
        opening * supply.effective_area, supply.pressure, supply.temperature,
        self.inert.gas_constant(), self.inert.heat_capacity_ratio(),
        volumes[supply.to].pressure))
      .collect();
    let vacuum_thrust = self.nozzles.iter().fold(zero, |sum, nozzle|
      sum + nozzle.thrust_per_pressure * volumes[nozzle.from].pressure);
    let jacket_heat_flow = self.jacket.as_ref().map_or(zero, |jacket|
    {
      let design = self.volumes[jacket.volume].design_state.temperature;
      let wall = jacket.wall_temperature;
      let flow = nozzles[jacket.nozzle].flow
        / self.nozzles[jacket.nozzle].design_flow;
      jacket.design_heat_flow * flow.power(T::from_f64(HEAT_FLUX_EXPONENT))
        * (volumes[jacket.volume].temperature - wall).maximum(zero)
        / (design - wall)
    });
    Ok(Instant {
      speeds, lines, pumps, volumes, turbines, injectors, nozzles, supplies,
      jacket_heat_flow, vacuum_thrust,
    })
  }

  /// The dome of a line; `flow_rate` and enthalpy are left to its pump.
  fn dome(
    &self, k: usize, line: &LiquidLine<T>, primed: bool,
    volumes: &[VolumeState<T>], state: &[T]) -> LineState<T>
  {
    let zero = T::zero();
    let density = self.pumps[line.pump].density;
    let back_pressure = self.volumes[line.volume].face_pressure_ratio
      * volumes[line.volume].pressure;
    let mut dome_pressure = back_pressure;
    let mut injected_flow = zero;
    if primed
    {
      dome_pressure = (state[self.dome_index(k)] - density * line.dome_volume)
        / line.compliance;
      injected_flow = (density / line.injector_resistance).square_root()
        * smoothed_root(
          dome_pressure - back_pressure,
          T::from_f64(SMOOTHED_DROP_SHARE) * line.design_injector_drop);
    }
    LineState {
      flow: state[self.flow_index(k)],
      flow_rate: zero,
      dome_pressure,
      back_pressure,
      injected_flow,
      specific_enthalpy: zero,
    }
  }

  /// Pump `k` and the momentum of its lines, Eqs. 3.1 and 3.6 to 3.9.
  fn pump(
    &self, k: usize, speeds: &[T], openings: &Openings<T>, state: &[T],
    lines: &mut [LineState<T>]) -> PumpInstant<T>
  {
    let (zero, one) = (T::zero(), T::one());
    let unit = &self.pumps[k];
    let own: Vec<usize> =
      (0..self.lines.len()).filter(|&j| self.lines[j].pump == k).collect();
    let flow = own.iter().fold(zero, |sum, &j| sum + lines[j].flow);
    let speed = speeds[unit.shaft];
    let found = unit.pump.state(speed, flow / unit.density, unit.density);

    // A check valve holds a line whose liquid is at rest and would go back.
    let mut moving: Vec<usize> = own.iter().copied()
      .filter(|&j| openings.lines[j] > T::from_f64(SEATED_OPENING)).collect();
    let rate_of_flow = loop
    {
      let (mut forces, mut mobility) = (zero, zero);
      for &j in &moving
      {
        let line = &self.lines[j];
        let now = lines[j].flow;
        let force = unit.tank_pressure + found.pressure_rise
          - lines[j].dome_pressure
          - line.resistance_at(openings.lines[j]) * now * now.absolute_value()
            / unit.density;
        lines[j].flow_rate = force;
        forces = forces + force / line.inertance;
        mobility = mobility + one / line.inertance;
      }
      let total = forces / (one + unit.suction_inertance * mobility);
      let before = moving.len();
      let suction = unit.suction_inertance * total;
      for &j in &moving
      {
        lines[j].flow_rate =
          (lines[j].flow_rate - suction) / self.lines[j].inertance;
      }
      moving.retain(|&j|
      {
        let held = lines[j].flow <= zero && lines[j].flow_rate <= zero;
        if held
        {
          lines[j].flow_rate = zero;
        }
        !held
      });
      if moving.len() == before
      {
        break total;
      }
    };
    let inlet_pressure =
      unit.tank_pressure - unit.suction_inertance * rate_of_flow;
    let heat = state[self.heat_index(k)];
    let specific_enthalpy =
      unit.tank_enthalpy + found.pressure_rise / unit.density + heat;
    for &j in &own
    {
      let warmed = self.lines[j].cools && self.jacket.is_some();
      lines[j].specific_enthalpy = if warmed
      {
        specific_enthalpy + state[self.jacket_index()]
      }
      else
      {
        specific_enthalpy
      };
    }
    let forward = flow.maximum(zero) / unit.density;
    PumpInstant {
      flow,
      inlet_pressure,
      outlet_pressure: inlet_pressure + found.pressure_rise,
      torque: found.torque,
      dissipation: found.shaft_power - found.hydraulic_power,
      cavitation_margin: net_positive_suction_head(
        inlet_pressure, unit.vapor_pressure, unit.density)
        - required_net_positive_suction_head(
          speed.maximum(zero), forward, unit.suction_specific_speed),
    }
  }

  /// Time derivatives of all states, accumulators included.
  pub fn rates(&self, flags: &Flags, openings: &Openings<T>, state: &[T])
    -> Result<Vec<T>, DynamicsError<T>>
  {
    let now = self.evaluate(flags, openings, state)?;
    let mut rates = vec![T::zero(); self.state_count()];
    self.liquid_rates(flags, &now, state, &mut rates);
    self.gas_rates(&now, state, &mut rates);
    self.shaft_rates(&now, &mut rates);
    rates[self.accumulator(Accumulator::Impulse)] = now.vacuum_thrust;
    Ok(rates)
  }

  fn liquid_rates(
    &self, flags: &Flags, now: &Instant<T>, state: &[T], rates: &mut [T])
  {
    let zero = T::zero();
    for (k, (line, found)) in self.lines.iter().zip(&now.lines).enumerate()
    {
      rates[self.flow_index(k)] = found.flow_rate;
      rates[self.dome_index(k)] = found.flow - found.injected_flow;
      let (pumped, unburnt, kind) = match self.pumps[line.pump].side
      {
        Side::Oxidizer => (
          Accumulator::PumpedOxidizer, Accumulator::UnburntOxidizer, 0),
        Side::Fuel => (Accumulator::PumpedFuel, Accumulator::UnburntFuel, 1),
      };
      add(rates, self.accumulator(pumped), found.flow);
      if !flags.lit[line.volume]
      {
        add(rates, self.accumulator(unburnt), found.injected_flow);
        continue;
      }
      let first = self.volume_index(line.volume);
      let enthalpy = found.injected_flow * found.specific_enthalpy;
      add(rates, first + kind, found.injected_flow);
      add(rates, first + 3, enthalpy);
      add(rates, self.accumulator(Accumulator::InjectedEnthalpy), enthalpy);
    }
    for (k, (unit, found)) in self.pumps.iter().zip(&now.pumps).enumerate()
    {
      let heat = state[self.heat_index(k)];
      rates[self.heat_index(k)] =
        (found.dissipation - found.flow.maximum(zero) * heat)
          / unit.liquid_mass;
    }
    if let Some(jacket) = &self.jacket
    {
      let flow = self.lines.iter().zip(&now.lines)
        .filter(|(line, _)| line.cools)
        .fold(zero, |sum, (_, found)| sum + found.flow);
      let place = self.jacket_index();
      rates[place] =
        (now.jacket_heat_flow - flow.maximum(zero) * state[place])
          / jacket.coolant_mass;
      add(
        rates, self.volume_index(jacket.volume) + 3, -now.jacket_heat_flow);
      rates[self.accumulator(Accumulator::JacketHeat)] = now.jacket_heat_flow;
    }
  }

  fn gas_rates(&self, now: &Instant<T>, state: &[T], rates: &mut [T])
  {
    let zero = T::zero();
    // `flow` leaves the volume `from` as it is there and gives up `work`, W;
    // what is left enters the volume `to`
    let mut pass = |from: usize, to: Option<usize>, flow: T, work: T|
    {
      let content = self.content(from, state);
      let first = self.volume_index(from);
      let share = flow / content.mass();
      let masses =
        [content.oxidizer_mass, content.fuel_mass, content.inert_mass];
      let enthalpy = flow * now.volumes[from].specific_enthalpy;
      for (kind, mass) in masses.into_iter().enumerate()
      {
        add(rates, first + kind, -(share * mass));
        if let Some(to) = to
        {
          add(rates, self.volume_index(to) + kind, share * mass);
        }
      }
      add(rates, first + 3, -enthalpy);
      match to
      {
        Some(to) => add(rates, self.volume_index(to) + 3, enthalpy - work),
        None =>
        {
          add(rates, self.accumulator(Accumulator::NozzleMass), flow);
          add(rates, self.accumulator(Accumulator::NozzleEnthalpy), enthalpy);
        }
      }
    };
    for (path, found) in self.turbines.iter().zip(&now.turbines)
    {
      let work = found.torque * now.speeds[path.shaft];
      pass(path.from, Some(path.to), found.flow, work);
    }
    for (path, found) in self.injectors.iter().zip(&now.injectors)
    {
      pass(path.from, Some(path.to), found.flow, zero);
    }
    for (path, found) in self.nozzles.iter().zip(&now.nozzles)
    {
      pass(path.from, None, found.flow, zero);
    }
    for (supply, found) in self.supplies.iter().zip(&now.supplies)
    {
      let first = self.volume_index(supply.to);
      let enthalpy =
        found.flow * self.inert.specific_enthalpy(supply.temperature);
      add(rates, first + 2, found.flow);
      add(rates, first + 3, enthalpy);
      add(rates, self.accumulator(Accumulator::SuppliedMass), found.flow);
      add(rates, self.accumulator(Accumulator::SuppliedEnthalpy), enthalpy);
    }
  }

  fn shaft_rates(&self, now: &Instant<T>, rates: &mut [T])
  {
    let zero = T::zero();
    for (k, shaft) in self.shafts.iter().enumerate()
    {
      let driving = self.turbines.iter().zip(&now.turbines)
        .filter(|(path, _)| path.shaft == k)
        .fold(zero, |sum, (_, found)| sum + found.torque);
      let load = self.pumps.iter().zip(&now.pumps)
        .filter(|(unit, _)| unit.shaft == k)
        .fold(zero, |sum, (_, found)| sum + found.torque);
      let speed = now.speeds[k];
      rates[k] = shaft.rotor.angular_acceleration(speed, driving, load);
      let first = self.shaft_accumulator(k);
      rates[first] = driving * speed;
      rates[first + 1] = load * speed;
      rates[first + 2] = shaft.rotor.drag_torque() * speed;
    }
  }
}

fn add<T: RealField>(rates: &mut [T], place: usize, value: T)
{
  rates[place] = rates[place] + value;
}

#[cfg(test)]
mod tests
{
  use super::*;
  use super::super::stiff::rosenbrock_step;
  use crate::liquid_engine::feed_system::line_dynamics::LiquidLine as Pipe;

  #[test]
  fn the_smoothed_root_joins_the_root()
  {
    assert_eq!(smoothed_root(-1.0, 0.01), 0.0);
    assert_eq!(smoothed_root(0.0, 0.01), 0.0);
    assert_eq!(smoothed_root(4.0, 0.01), 2.0);
    let (below, above): (f64, f64) =
      (smoothed_root(0.01 - 1.0e-9, 0.01), smoothed_root(0.01 + 1.0e-9, 0.01));
    assert!((above - below - 1.0e-8).abs() < 1.0e-13, "{}", above - below);
  }

  /// A rigid column behind a valve that shuts evenly, note Eq. 13.3, against
  /// the integrator; and the elastic pipe of the feed system around it.
  #[test]
  fn a_shutting_valve_gives_the_water_hammer_of_a_rigid_column()
  {
    let (density, length, area, sound) = (1200.0, 2.0, 0.01, 900.0);
    let (pressure, flow) = (4.0e6, 60.0);
    let pipe: Pipe<f64> = Pipe::new(length, area, density, sound).unwrap();
    let line = LiquidLine {
      pump: 0,
      volume: 0,
      inertance: pipe.inertance(),
      resistance: density * pressure / (flow * flow),
      valve_share: 1.0,
      injector_resistance: 1.0,
      dome_volume: 1.0,
      compliance: 1.0,
      cools: false,
      design_flow: flow,
      design_injector_drop: 1.0,
    };
    for closing_time in [0.02, 0.1, 1.0]
    {
      let loss = |time: f64, flow: f64|
        line.resistance_at(1.0 - time / closing_time) * flow * flow / density;
      let rate = |time: f64, y: &[f64]|
        vec![(pressure - loss(time, y[0])) / line.inertance];
      let count = 20_000;
      let end = 0.99;
      let step = end * closing_time / count as f64;
      let mut state = vec![flow];
      for k in 0..count
      {
        state = rosenbrock_step(
          &rate, k as f64 * step, &state, step, &[flow], 1).unwrap();
      }
      let found = loss(end * closing_time, state[0]) / pressure;
      let root = line.inertance * flow / (pressure * closing_time);
      let expected =
        1.0 + root * root / 2.0 + root * (1.0 + root * root / 4.0).sqrt();
      assert!((found / expected - 1.0).abs() < 2.0e-3,
        "{closing_time}: {found} {expected}");
      // an elastic pipe without losses swings up to twice the mean rise
      let elastic =
        pipe.linear_closure_pressure_rise(flow, closing_time).unwrap();
      assert!((elastic / pressure / (2.0 * root) - 1.0).abs() < 1.0e-12);
    }
  }
}
