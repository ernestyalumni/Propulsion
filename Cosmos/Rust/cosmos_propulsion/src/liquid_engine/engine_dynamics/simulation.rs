//! An engine in time: valves, ignition, priming, and what is watched and
//! counted along the way.
//!
//! Derivation: `documents/derivations/EngineTransients.md` sections 7, 9, 10
//! and 12. C++ twin: `EngineDynamics/Simulation.h`.

use cosmos_numerical::field::RealField;

use super::super::combustion_stability::chug::neutral_stiffness_ratio;
use super::gas::{gas_state, inert_content, INERT_SHARE};
use super::network::{
  Accumulator, EngineModel, Flags, Instant, Openings, Side, SEATED_OPENING};
use super::stiff::{difference_jacobian, rosenbrock_step_with};
use super::valve::ValveSchedule;
use super::{not_negative, positive, DynamicsError};

/// Mass below zero, over its scale, that is set to zero after a step; more
/// fails the step. Chosen: round-off of a difference of flows.
pub const NEGLIGIBLE_MASS: f64 = 1.0e-9;

/// Halvings in a row of a step that fails. The most common reason is a gas
/// that arrives in a volume behind another: the method gives it a mass below
/// zero of the third order in the step.
pub const MOST_HALVINGS: usize = 12;

/// Distance to the full dome, over its capacity, that counts as full. Chosen:
/// a pressure step of a millionth of the bulk modulus, below 3 kPa.
pub const PRIMING_TOLERANCE: f64 = 1.0e-6;

/// Least flow of a line, over its design flow, at which the matrix of the
/// integrator is taken. Chosen; the method is of second order for any matrix.
pub const MOVING_FLOW_SHARE: f64 = 1.0e-2;

/// Pieces a step may be cut into where domes fill.
const MOST_PIECES: usize = 200;

/// How far a composition may lie outside its table. The stirred gas lies
/// between its inflows, so only the error of a step can bring it there.
const COMPOSITION_TOLERANCE: f64 = 1.0e-3;

/// When a volume that burns liquids may be lit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Igniter<T>
{
  /// s
  pub on_time: T,
  /// s
  pub off_time: T,
  /// Of the volume, Pa.
  pub minimum_pressure: T,
}

/// The program of a run. One schedule for each line and each supply of the
/// model, one igniter for each volume; that of a volume fed by gas is not
/// read.
#[derive(Clone, Debug, PartialEq)]
pub struct Controls<T: RealField>
{
  pub line_valves: Vec<ValveSchedule<T>>,
  pub supply_valves: Vec<ValveSchedule<T>>,
  pub igniters: Vec<Igniter<T>>,
}

impl<T: RealField> Controls<T>
{
  /// All lines open, all supplies shut, no igniter: the design point.
  pub fn steady(model: &EngineModel<T>) -> Result<Self, DynamicsError<T>>
  {
    let (zero, one) = (T::zero(), T::one());
    Ok(Self {
      line_valves: vec![ValveSchedule::held(one)?; model.lines.len()],
      supply_valves: vec![ValveSchedule::held(zero)?; model.supplies.len()],
      igniters: vec![Igniter {
        on_time: zero, off_time: zero, minimum_pressure: zero };
        model.volumes.len()],
    })
  }
}

/// The worst value of a quantity and when it was reached, s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Extreme<T>
{
  pub time: T,
  pub value: T,
}

/// What is watched after every step.
#[derive(Clone, Debug, PartialEq)]
pub struct Watch<T>
{
  /// Highest temperature, K, before each turbine.
  pub turbine_temperature: Vec<Extreme<T>>,
  /// Lowest margin of the net positive suction head, m, of each pump.
  pub cavitation_margin: Vec<Extreme<T>>,
  /// Largest excess of the pressure behind a gas injector over that before
  /// it, Pa. Gas would flow back; the model holds it. Negative if never.
  pub reverse_pressure: Vec<Extreme<T>>,
  /// Highest speed over the design speed of each shaft.
  pub speed_ratio: Vec<Extreme<T>>,
  /// How often each volume went out.
  pub flameouts: Vec<usize>,
}

/// Sums that the equations keep constant, note Eq. 9.1.
#[derive(Clone, Debug, PartialEq)]
pub struct Ledger<T>
{
  /// kg
  pub mass: T,
  /// J
  pub gas_energy: T,
  /// By shaft, J. Kept to the error of the integration only.
  pub rotor_energy: Vec<T>,
}

/// A run of an engine.
#[derive(Clone, Debug)]
pub struct Simulation<T: RealField>
{
  model: EngineModel<T>,
  controls: Controls<T>,
  scales: Vec<T>,
  time: T,
  state: Vec<T>,
  flags: Flags,
  openings: Openings<T>,
  watch: Watch<T>,
}

impl<T: RealField> Simulation<T>
{
  /// The balance the model was frozen from, everything open and burning, at
  /// time zero.
  pub fn at_design(model: EngineModel<T>, controls: Controls<T>)
    -> Result<Self, DynamicsError<T>>
  {
    let mut state = vec![T::zero(); model.state_count()];
    for (k, shaft) in model.shafts.iter().enumerate()
    {
      state[k] = shaft.design_speed;
    }
    for (k, line) in model.lines.iter().enumerate()
    {
      let target = &model.volumes[line.volume];
      let dome = target.face_pressure_ratio * target.design_state.pressure
        + line.design_injector_drop;
      state[model.flow_index(k)] = line.design_flow;
      state[model.dome_index(k)] =
        line.priming_mass(model.pumps[line.pump].density, dome);
    }
    for (k, unit) in model.pumps.iter().enumerate()
    {
      let design = unit.pump.design_point();
      let work = design.head * T::from_f64(
        super::super::turbopump::similarity::STANDARD_GRAVITY);
      state[model.heat_index(k)] = work / design.efficiency - work;
    }
    if let Some(jacket) = &model.jacket
    {
      state[model.jacket_index()] = jacket.design_enthalpy_rise;
    }
    for (k, volume) in model.volumes.iter().enumerate()
    {
      model.set_content(k, &volume.design_content, &mut state);
    }
    let flags = Flags {
      lit: vec![true; model.volumes.len()],
      primed: vec![true; model.lines.len()],
    };
    Self::new(model, controls, state, flags)
  }

  /// An engine at rest with empty domes, every volume full of inert gas at
  /// the ambient pressure and `temperature`, K, at time zero.
  pub fn at_rest(model: EngineModel<T>, controls: Controls<T>, temperature: T)
    -> Result<Self, DynamicsError<T>>
  {
    positive("temperature of an engine at rest", temperature)?;
    positive("ambient pressure at rest", model.ambient_pressure)?;
    let mut state = vec![T::zero(); model.state_count()];
    for (k, volume) in model.volumes.iter().enumerate()
    {
      let content = inert_content(
        &model.inert, volume.volume, temperature, model.ambient_pressure);
      model.set_content(k, &content, &mut state);
    }
    let flags = Flags {
      lit: vec![false; model.volumes.len()],
      primed: vec![false; model.lines.len()],
    };
    Self::new(model, controls, state, flags)
  }

  fn new(
    model: EngineModel<T>, controls: Controls<T>, state: Vec<T>, flags: Flags)
    -> Result<Self, DynamicsError<T>>
  {
    for (name, found, wanted) in [
      ("number of line valves", controls.line_valves.len(), model.lines.len()),
      ("number of supply valves", controls.supply_valves.len(),
        model.supplies.len()),
      ("number of igniters", controls.igniters.len(), model.volumes.len())]
    {
      if found != wanted
      {
        return Err(DynamicsError::InvalidInput {
          name, value: T::from_f64(found as f64) });
      }
    }
    for igniter in &controls.igniters
    {
      not_negative("lowest pressure for ignition", igniter.minimum_pressure)?;
    }
    let zero = T::zero();
    let start = |valves: &[ValveSchedule<T>]|
      valves.iter().map(|valve| valve.commanded(zero)).collect();
    let openings = Openings {
      lines: start(&controls.line_valves),
      supplies: start(&controls.supply_valves),
    };
    let lowest = |count: usize|
      vec![Extreme { time: zero, value: -T::one() / zero }; count];
    let watch = Watch {
      turbine_temperature: lowest(model.turbines.len()),
      cavitation_margin:
        vec![Extreme { time: zero, value: T::one() / zero }; model.pumps.len()],
      reverse_pressure: lowest(model.injectors.len()),
      speed_ratio: lowest(model.shafts.len()),
      flameouts: vec![0; model.volumes.len()],
    };
    let scales = model.scales();
    let mut simulation = Self {
      model, controls, scales, time: zero, state, flags, openings, watch };
    simulation.settle_flags()?;
    simulation.look()?;
    Ok(simulation)
  }

  pub fn model(&self) -> &EngineModel<T> { &self.model }

  /// s
  pub fn time(&self) -> T { self.time }

  /// Proper states and accumulators, in the order of the note, section 16.
  pub fn state(&self) -> &[T] { &self.state }

  pub fn flags(&self) -> &Flags { &self.flags }

  pub fn openings(&self) -> &Openings<T> { &self.openings }

  pub fn watch(&self) -> &Watch<T> { &self.watch }

  /// Flows, pressures and torques now.
  pub fn instant(&self) -> Result<Instant<T>, DynamicsError<T>>
  {
    self.model.evaluate(&self.flags, &self.openings, &self.state)
  }

  /// Time derivatives of the states now.
  pub fn rates(&self) -> Result<Vec<T>, DynamicsError<T>>
  {
    self.model.rates(&self.flags, &self.openings, &self.state)
  }

  pub fn accumulated(&self, which: Accumulator) -> T
  {
    self.state[self.model.accumulator(which)]
  }

  /// Vacuum impulse since time zero, N s.
  pub fn impulse(&self) -> T { self.accumulated(Accumulator::Impulse) }

  /// Pressure of the main chamber over its design value.
  pub fn chamber_pressure_ratio(&self) -> T
  {
    let chamber = &self.model.volumes[self.model.chamber];
    let now = gas_state(
      &chamber.table, &self.model.inert, chamber.volume,
      &self.model.content(self.model.chamber, &self.state));
    now.pressure / chamber.design_state.pressure
  }

  /// Oxidizer over fuel in the pumps; not a number without flow of fuel.
  pub fn mixture_ratio(&self) -> T
  {
    let of = |side: Side| self.model.lines.iter().enumerate()
      .filter(|(_, line)| self.model.pumps[line.pump].side == side)
      .fold(T::zero(), |sum, (k, _)|
        sum + self.state[self.model.flow_index(k)]);
    of(Side::Oxidizer) / of(Side::Fuel)
  }

  /// Liquid in each dome, kg.
  pub fn dome_masses(&self) -> &[T]
  {
    let first = self.model.dome_index(0);
    &self.state[first..first + self.model.lines.len()]
  }

  /// Oxidizer and fuel that left without burning, kg.
  pub fn unburnt(&self) -> (T, T)
  {
    (
      self.accumulated(Accumulator::UnburntOxidizer),
      self.accumulated(Accumulator::UnburntFuel))
  }

  /// The conserved sums now, note Eq. 9.1.
  pub fn ledger(&self) -> Ledger<T>
  {
    let model = &self.model;
    let of = |which| self.accumulated(which);
    let half = T::from_f64(0.5);
    let contents: Vec<_> = (0..model.volumes.len())
      .map(|k| model.content(k, &self.state)).collect();
    let work = (0..model.shafts.len()).fold(T::zero(), |sum, k|
      sum + self.state[model.shaft_accumulator(k)]);
    let liquid =
      self.dome_masses().iter().fold(T::zero(), |sum, mass| sum + *mass);
    Ledger {
      mass: contents.iter().fold(liquid, |sum, gas| sum + gas.mass())
        + of(Accumulator::NozzleMass) + of(Accumulator::UnburntOxidizer)
        + of(Accumulator::UnburntFuel) - of(Accumulator::PumpedOxidizer)
        - of(Accumulator::PumpedFuel) - of(Accumulator::SuppliedMass),
      gas_energy: contents.iter().fold(work, |sum, gas| sum + gas.energy)
        + of(Accumulator::NozzleEnthalpy) + of(Accumulator::JacketHeat)
        - of(Accumulator::InjectedEnthalpy)
        - of(Accumulator::SuppliedEnthalpy),
      rotor_energy: model.shafts.iter().enumerate().map(|(k, shaft)|
      {
        let first = model.shaft_accumulator(k);
        half * shaft.rotor.moment_of_inertia() * self.state[k] * self.state[k]
          + self.state[first + 1] + self.state[first + 2] - self.state[first]
      }).collect(),
    }
  }

  /// Pressure drop of each liquid injector over the pressure behind it; `None`
  /// while its dome is empty or the volume does not burn.
  pub fn injector_stiffness(&self)
    -> Result<Vec<Option<T>>, DynamicsError<T>>
  {
    let now = self.instant()?;
    Ok(now.lines.iter().zip(&self.model.lines).enumerate()
      .map(|(k, (line, part))|
        (self.flags.primed[k] && self.flags.lit[part.volume]).then(||
          (line.dome_pressure - line.back_pressure) / line.back_pressure))
      .collect())
  }

  /// Mass over outflow of each volume, s.
  pub fn residence_times(&self) -> Result<Vec<T>, DynamicsError<T>>
  {
    let now = self.instant()?;
    let model = &self.model;
    let ends = model.turbines.iter().zip(&now.turbines)
      .map(|(path, found)| (path.from, found.flow))
      .chain(model.injectors.iter().zip(&now.injectors)
        .map(|(path, found)| (path.from, found.flow)))
      .chain(model.nozzles.iter().zip(&now.nozzles)
        .map(|(path, found)| (path.from, found.flow)));
    let mut outflow = vec![T::zero(); model.volumes.len()];
    for (from, flow) in ends
    {
      outflow[from] = outflow[from] + flow;
    }
    Ok(outflow.into_iter().enumerate()
      .map(|(k, flow)| model.content(k, &self.state).mass() / flow).collect())
  }

  /// The least stiffness of a liquid injector of a burning volume less the one
  /// at which that volume chugs with a `combustion_lag`, s. Negative: it
  /// chugs. No source gives the lag at the pressures of these engines.
  pub fn chug_margin(&self, combustion_lag: T)
    -> Result<Option<T>, DynamicsError<T>>
  {
    let residence = self.residence_times()?;
    let mut least: Option<T> = None;
    for (line, stiffness) in
      self.model.lines.iter().zip(self.injector_stiffness()?)
    {
      if let Some(stiffness) = stiffness
      {
        let margin = stiffness
          - neutral_stiffness_ratio(combustion_lag / residence[line.volume])?;
        least = Some(least.map_or(margin, |old| old.minimum(margin)));
      }
    }
    Ok(least)
  }

  /// One step of `step` s. It is cut where a dome fills and where a result is
  /// not a state.
  pub fn advance(&mut self, step: T) -> Result<(), DynamicsError<T>>
  {
    positive("time step", step)?;
    let zero = T::zero();
    let move_all = |valves: &[ValveSchedule<T>], from: &[T]| -> Vec<T>
    {
      valves.iter().zip(from)
        .map(|(valve, now)| valve.advanced(*now, self.time, step)).collect()
    };
    let end = Openings {
      lines: move_all(&self.controls.line_valves, &self.openings.lines),
      supplies: move_all(&self.controls.supply_valves, &self.openings.supplies),
    };
    let (start_time, start) = (self.time, self.openings.clone());
    let between = |time: T|
    {
      let share = ((time - start_time) / step).minimum(T::one());
      let mix = |from: &[T], to: &[T]| -> Vec<T>
      {
        from.iter().zip(to)
          .map(|(a, b)| *a + share * (*b - *a)).collect()
      };
      Openings {
        lines: mix(&start.lines, &end.lines),
        supplies: mix(&start.supplies, &end.supplies),
      }
    };
    // `done` counts from the start of the step, so that nothing accumulates
    let mut done = zero;
    let mut piece = step;
    let mut halvings = 0;
    for _ in 0..MOST_PIECES
    {
      if !(done < step)
      {
        self.time = start_time + step;
        self.openings = end;
        return Ok(());
      }
      piece = piece.minimum(step - done);
      match self.attempt(&between, piece)
      {
        Ok(new) =>
        {
          if let Some(shorter) = self.until_full(&new, piece)?
          {
            piece = shorter;
            continue;
          }
          done = done + piece;
          self.time = start_time + done;
          self.openings = between(self.time);
          self.accept(new)?;
          // after halvings the pieces grow again by a factor of two
          piece = if halvings == 0 { step - done } else { piece + piece };
          halvings = 0;
        }
        Err(error) =>
        {
          halvings += 1;
          if halvings > MOST_HALVINGS
          {
            return Err(error);
          }
          piece = piece * T::from_f64(0.5);
        }
      }
    }
    Err(DynamicsError::StepFailed { time: self.time })
  }

  /// Steps of `step` s until `end` s; `record` sees every state after a step.
  /// The last step is as long as it has to be.
  pub fn run<F>(&mut self, end: T, step: T, mut record: F)
    -> Result<(), DynamicsError<T>>
  where
    F: FnMut(&Self) -> Result<(), DynamicsError<T>>,
  {
    positive("time step", step)?;
    // a remainder of round-off is not a step
    while end - self.time > step * T::from_f64(1.0e-6)
    {
      self.advance(step.minimum(end - self.time))?;
      record(self)?;
    }
    Ok(())
  }

  /// The state after `step`, checked.
  fn attempt<F>(&self, openings: &F, step: T)
    -> Result<Vec<T>, DynamicsError<T>>
  where
    F: Fn(T) -> Openings<T>,
  {
    let rate = |time: T, state: &[T]|
      self.model.rates(&self.flags, &openings(time), state)
        .unwrap_or_else(|_|
          vec![T::from_f64(f64::NAN); self.model.state_count()]);
    // The matrix belongs to the end of the step and to lines that move. A
    // quadratic loss has no slope at rest, and that of a valve just off its
    // seat is huge: without this the first flow would overshoot.
    // A line that its check valve holds stays as it is.
    let end = rate(self.time + step, &self.state);
    let mut moving = self.state.clone();
    let first_line = self.model.flow_index(0);
    for k in first_line..first_line + self.model.lines.len()
    {
      if moving[k] > T::zero() || end[k] > T::zero()
      {
        moving[k] =
          moving[k].maximum(T::from_f64(MOVING_FLOW_SHARE) * self.scales[k]);
      }
    }
    let matrix = difference_jacobian(
      &rate, self.time + step, &moving, &self.scales,
      self.model.proper_state_count());
    let new = rosenbrock_step_with(
      &matrix, &rate, self.time, &self.state, step)?;
    let failed = Err(DynamicsError::StepFailed { time: self.time });
    if !new.iter().all(|value| value.is_finite())
    {
      return failed;
    }
    let lowest = -T::from_f64(NEGLIGIBLE_MASS);
    for (k, volume) in self.model.volumes.iter().enumerate()
    {
      let content = self.model.content(k, &new);
      let scale = volume.design_content.mass();
      let masses =
        [content.oxidizer_mass, content.fuel_mass, content.inert_mass];
      if masses.into_iter().any(|mass| mass < lowest * scale)
      {
        return failed;
      }
      let gas =
        gas_state(&volume.table, &self.model.inert, volume.volume, &content);
      if !(gas.temperature > T::zero()) || !(gas.pressure > T::zero())
      {
        return failed;
      }
      let margin = T::from_f64(COMPOSITION_TOLERANCE);
      let x = gas.oxidizer_fraction;
      if gas.reacting_share > T::from_f64(INERT_SHARE)
        && !(x >= volume.table.lowest() - margin
          && x <= volume.table.highest() + margin)
      {
        return Err(DynamicsError::GasOutsideModel {
          volume: k, time: self.time, oxidizer_fraction: x });
      }
    }
    Ok(new)
  }

  /// The part of `step` after which the first dome is full, if one would be
  /// overfull. Note, section 10, rule 2.
  fn until_full(&self, new: &[T], step: T)
    -> Result<Option<T>, DynamicsError<T>>
  {
    let now = self.instant()?;
    let mut shortest: Option<T> = None;
    for (k, line) in self.model.lines.iter().enumerate()
    {
      let place = self.model.dome_index(k);
      let full = line.priming_mass(
        self.model.pumps[line.pump].density, now.lines[k].back_pressure);
      let excess = new[place] - full;
      if !self.flags.primed[k]
        && excess > T::from_f64(PRIMING_TOLERANCE) * self.scales[place]
      {
        let share =
          (full - self.state[place]) / (new[place] - self.state[place]);
        let part = step * share;
        shortest = Some(shortest.map_or(part, |old| old.minimum(part)));
      }
    }
    // a dome that is full but for round-off ends a step at once
    Ok(shortest.map(|part| part.maximum(step * T::from_f64(1.0e-6))))
  }

  fn accept(&mut self, new: Vec<T>) -> Result<(), DynamicsError<T>>
  {
    let zero = T::zero();
    self.state = new;
    for k in 0..self.model.lines.len()
    {
      let place = self.model.flow_index(k);
      if self.openings.lines[k] <= T::from_f64(SEATED_OPENING)
        || self.state[place] < zero
      {
        self.state[place] = zero;
      }
    }
    for speed in &mut self.state[..self.model.shafts.len()]
    {
      *speed = speed.maximum(zero);
    }
    for k in 0..self.model.volumes.len()
    {
      let first = self.model.volume_index(k);
      for mass in &mut self.state[first..first + 3]
      {
        *mass = mass.maximum(zero);
      }
    }
    self.settle_flags()?;
    self.look()
  }

  /// Which domes are full and which volumes burn. Note, section 7.
  fn settle_flags(&mut self) -> Result<(), DynamicsError<T>>
  {
    let zero = T::zero();
    let now = self.instant()?;
    for (k, line) in self.model.lines.iter().enumerate()
    {
      let place = self.model.dome_index(k);
      let full = line.priming_mass(
        self.model.pumps[line.pump].density, now.lines[k].back_pressure);
      if self.state[place]
        >= full - T::from_f64(PRIMING_TOLERANCE) * self.scales[place]
      {
        self.flags.primed[k] = true;
      }
    }
    for (k, volume) in self.model.volumes.iter().enumerate()
    {
      if !volume.burns_liquids
      {
        self.flags.lit[k] = true;
        continue;
      }
      let injected = |side: Side| self.model.lines.iter().zip(&now.lines)
        .filter(|(line, _)|
          line.volume == k && self.model.pumps[line.pump].side == side)
        .fold(zero, |sum, (_, found)| sum + found.injected_flow);
      let (oxidizer, fuel) = (injected(Side::Oxidizer), injected(Side::Fuel));
      let burns = oxidizer > zero && fuel > zero
        && volume.table.contains(oxidizer / (oxidizer + fuel));
      let igniter = &self.controls.igniters[k];
      let is_on = self.time >= igniter.on_time && self.time < igniter.off_time
        && now.volumes[k].pressure >= igniter.minimum_pressure;
      let was_lit = self.flags.lit[k];
      self.flags.lit[k] = burns && (was_lit || is_on);
      if was_lit && !burns
      {
        self.watch.flameouts[k] += 1;
      }
    }
    Ok(())
  }

  /// Updates the extremes with the present state.
  fn look(&mut self) -> Result<(), DynamicsError<T>>
  {
    let now = self.instant()?;
    let (model, time) = (&self.model, self.time);
    let rise = |extreme: &mut Extreme<T>, value: T|
      if value > extreme.value
      {
        *extreme = Extreme { time, value };
      };
    for (path, extreme) in
      model.turbines.iter().zip(&mut self.watch.turbine_temperature)
    {
      rise(extreme, now.volumes[path.from].temperature);
    }
    for (path, extreme) in
      model.injectors.iter().zip(&mut self.watch.reverse_pressure)
    {
      let face = model.volumes[path.to].face_pressure_ratio
        * now.volumes[path.to].pressure;
      rise(extreme, face - now.volumes[path.from].pressure);
    }
    for (k, extreme) in self.watch.speed_ratio.iter_mut().enumerate()
    {
      rise(extreme, now.speeds[k] / model.shafts[k].design_speed);
    }
    for (found, extreme) in
      now.pumps.iter().zip(&mut self.watch.cavitation_margin)
    {
      if found.cavitation_margin < extreme.value
      {
        *extreme = Extreme { time, value: found.cavitation_margin };
      }
    }
    Ok(())
  }
}
