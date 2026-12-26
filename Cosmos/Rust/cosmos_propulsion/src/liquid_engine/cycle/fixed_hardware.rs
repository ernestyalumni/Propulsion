//! How an engine that exists answers to a change of its parts.
//!
//! A balanced engine is frozen into hardware: throat, flow resistances, turbine
//! nozzles and pump wheels. When an efficiency then changes, all flows,
//! pressures, mixture ratios, temperatures and speeds move until the same
//! hardware is in balance again. The linear answer is the table of influence
//! coefficients. Derivation: `documents/derivations/EngineCycles.md` section 8.
//! C++ twin: `Cycle/FixedHardware.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::dense_matrix::DenseMatrix;
use cosmos_numerical::linear_algebra::lu::LuFactorization;
use cosmos_numerical::root_finding::newton_system::{
  solve_system, NewtonScales, NewtonSettings};

use super::super::turbopump::pump::PumpCharacteristic;
use super::super::turbopump::turbine::{
  turbine_nozzle_area, TurbineSupply, WorkingGas};
use super::super::turbopump::turbine_stage::TurbineStage;
use super::engine::{
  Cycle, Engine, EngineState, OperatingPoint, Performance, TurbineDuty,
  TurbinePoint};
use super::propellant_feed::PumpDuty;
use super::{CycleError, Drive};

/// Of the hardware conditions when the balance is solved again. Chosen: what
/// the nozzle calculation leaves, 1e-11, with a margin.
const RESIDUAL_TOLERANCE: f64 = 1.0e-9;
const STEP_TOLERANCE: f64 = 1.0e-7;
const MAXIMUM_ITERATIONS: usize = 40;

/// Step in the logarithm of an unknown or a parameter, for central
/// differences. The error is its square, and the noise 1e-11 over it.
const DIFFERENCE_STEP: f64 = 1.0e-4;

/// A part whose quality is varied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parameter
{
  OxidizerPumpEfficiency,
  FuelPumpEfficiency,
  KickPumpEfficiency,
  OxidizerRichTurbineEfficiency,
  FuelRichTurbineEfficiency,
  /// Of the main chamber.
  CharacteristicVelocityEfficiency,
}

/// The relative change of an engine for a small relative change of one
/// parameter: `d ln(result) / d ln(parameter)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Influence<T>
{
  pub parameter: Parameter,
  pub vacuum_thrust: T,
  /// Vacuum thrust over mass flow of the whole engine.
  pub vacuum_specific_impulse: T,
  pub chamber_pressure: T,
  pub mixture_ratio: T,
  /// At the inlet of the turbine in oxidizer-rich gas.
  pub oxidizer_rich_temperature: Option<T>,
  /// At the inlet of the other turbine.
  pub fuel_rich_temperature: Option<T>,
}

/// What the performance of the hardware depends on beside the balance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HardwareModel<T: RealField>
{
  /// Of every turbine; only its degree of reaction and the number of stages
  /// matter, and they only for a turbine that is not choked.
  pub turbine_stage: TurbineStage<T>,
  pub turbine_stage_count: usize,
  /// Of every pump, around its design point.
  pub pump: PumpCharacteristic<T>,
}

/// A balanced engine that is now fixed.
#[derive(Clone)]
pub struct FixedHardware<'a, T: RealField>
{
  engine: Engine<'a, T>,
  model: HardwareModel<T>,
  design: EngineState<T>,
  performance: Performance<T>,
  /// The unknowns at the design point: see `unknowns_of`.
  unknowns: Vec<T>,
  measures: Vec<T>,
}

/// A solution for changed parts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Response<T>
{
  pub state: EngineState<T>,
  pub performance: Performance<T>,
}

impl<'a, T: RealField> FixedHardware<'a, T>
{
  /// Freezes an engine that is in balance. Every line must have a pressure
  /// loss, or its flow would not be determined.
  pub fn new(
    engine: &Engine<'a, T>, design: &EngineState<T>, model: HardwareModel<T>)
    -> Result<Self, CycleError<T>>
  {
    if matches!(engine.specification().cycle, Cycle::PressureFed)
    {
      return Err(CycleError::NotForThisCycle {
        operation: "fixed turbopump hardware" });
    }
    let performance = engine.performance(design)?;
    let unknowns = unknowns_of(engine, &design.point);
    let measures = measures(engine, &model, design, &performance)?;
    for &value in &measures
    {
      super::positive("pressure loss of a line at the design point", value)?;
    }
    // an idle pump has no head that a wheel could be sized for
    for pump in [&design.oxidizer_pump, &design.fuel_pump].into_iter()
      .chain(design.kick_pump.as_ref())
    {
      super::positive("pump work at the design point", pump.isentropic_work)?;
    }
    Ok(Self {
      engine: *engine,
      model,
      design: *design,
      performance,
      unknowns,
      measures,
    })
  }

  /// The number of unknowns and of conditions.
  pub fn size(&self) -> usize { self.unknowns.len() }

  /// How far the hardware is from what it was built as, each relative; zero at
  /// a solution for the same hardware.
  fn conditions(&self, engine: &Engine<'a, T>, unknowns: &[T])
    -> Result<(Vec<T>, Response<T>), CycleError<T>>
  {
    let one = T::one();
    let (point, speeds) = point_of(engine, unknowns);
    let state = engine.evaluate(&point)?;
    let performance = engine.performance(&state)?;
    let mut conditions: Vec<T> = measures(
      engine, &self.model, &state, &performance)?
      .iter().zip(&self.measures).map(|(&now, &built)| now / built - one)
      .collect();
    // main pumps, then the kick pump; the second shaft drives the fuel pump
    let speed_of_fuel_pump = speeds[speeds.len() - 1];
    let mut pump = |now: &PumpDuty<T>, built: &PumpDuty<T>, speed: T|
    {
      // the liquid at the inlet does not change, so flow ratios are those of
      // the volumes
      let head = self.model.pump
        .head_ratio(speed, now.mass_flow / built.mass_flow);
      conditions.push(
        now.isentropic_work / (built.isentropic_work * head) - one);
    };
    pump(&state.oxidizer_pump, &self.design.oxidizer_pump, speeds[0]);
    pump(&state.fuel_pump, &self.design.fuel_pump, speed_of_fuel_pump);
    if let (Some(now), Some(built)) = (&state.kick_pump, &self.design.kick_pump)
    {
      pump(now, built, speeds[0]);
    }
    conditions.extend(state.turbines().map(|turbine| turbine.surplus()));
    Ok((conditions, Response { state, performance }))
  }

  /// The steady state of the same hardware when a parameter is multiplied by
  /// `factor`.
  pub fn respond(&self, parameter: Parameter, factor: T)
    -> Result<Response<T>, CycleError<T>>
  {
    super::positive("change of a parameter", factor)?;
    let engine = changed(&self.engine, parameter, factor);
    Engine::new(*engine.specification())?;
    let count = self.unknowns.len();
    let scales =
      NewtonScales::new(vec![T::one(); count], vec![T::one(); count])?;
    let settings = NewtonSettings::new(
      T::from_f64(RESIDUAL_TOLERANCE), T::from_f64(STEP_TOLERANCE),
      MAXIMUM_ITERATIONS)?;
    let mut refusal = None;
    let solution = solve_system(
      |unknowns: &[T]| match self.conditions(&engine, unknowns)
      {
        Ok((conditions, _)) => conditions,
        Err(error) =>
        {
          refusal = Some(error);
          vec![T::from_f64(f64::NAN); count]
        }
      },
      &self.unknowns, &scales, &settings);
    match solution
    {
      Ok(solution) =>
        Ok(self.conditions(&engine, &solution.unknowns)?.1),
      Err(error) => Err(refusal.unwrap_or(CycleError::Newton(error))),
    }
  }

  /// The influence coefficients of the parameters that this cycle has.
  pub fn influence_coefficients(&self)
    -> Result<Vec<Influence<T>>, CycleError<T>>
  {
    let step = T::from_f64(DIFFERENCE_STEP);
    let width = step + step;
    let count = self.unknowns.len();
    // the conditions followed by the results, differentiated together
    let values = |engine: &Engine<'a, T>, unknowns: &[T]|
    {
      let (mut values, response) = self.conditions(engine, unknowns)?;
      values.extend(results(&response));
      Ok::<Vec<T>, CycleError<T>>(values)
    };
    let quotient = |above: Vec<T>, below: Vec<T>| -> Vec<T>
    {
      above.iter().zip(&below).map(|(&a, &b)| (a - b) / width).collect()
    };
    let mut columns = Vec::with_capacity(count);
    let mut matrix = DenseMatrix::zeros(count, count);
    for j in 0..count
    {
      let shifted = |shift: T|
      {
        let mut unknowns = self.unknowns.clone();
        unknowns[j] = unknowns[j] + shift;
        values(&self.engine, &unknowns)
      };
      let column = quotient(shifted(step)?, shifted(-step)?);
      for i in 0..count
      {
        matrix.set(i, j, column[i]);
      }
      columns.push(column);
    }
    let factors = LuFactorization::factorize(&matrix).map_err(|_|
      CycleError::NotForThisCycle {
        operation: "influence coefficients at a power limit" })?;
    let mut influences = Vec::new();
    for parameter in parameters(&self.engine.specification().cycle)
    {
      let with = |shift: T| values(
        &changed(&self.engine, parameter, shift.exponential()),
        &self.unknowns);
      let direct = quotient(with(step)?, with(-step)?);
      let right_side: Vec<T> =
        direct[..count].iter().map(|&value| -value).collect();
      let answer = factors.solve(&right_side);
      let total: Vec<T> = (count..direct.len()).map(|i|
        columns.iter().zip(&answer).fold(
          direct[i], |sum, (column, &change)| sum + column[i] * change))
        .collect();
      let turbines: Vec<Drive> =
        self.design.turbines().map(|turbine| turbine.drive).collect();
      let temperature = |is_wanted: fn(&Drive) -> bool|
        turbines.iter().position(is_wanted).map(|k| total[RESULTS + k]);
      influences.push(Influence {
        parameter,
        vacuum_thrust: total[0],
        vacuum_specific_impulse: total[1],
        chamber_pressure: total[2],
        mixture_ratio: total[3],
        oxidizer_rich_temperature:
          temperature(|&drive| drive == Drive::OxidizerRich),
        fuel_rich_temperature:
          temperature(|&drive| drive != Drive::OxidizerRich),
      });
    }
    Ok(influences)
  }

  /// The engine as it was built.
  pub fn design(&self) -> Response<T>
  {
    Response { state: self.design, performance: self.performance }
  }
}

/// How many of the `results` come before the turbine temperatures.
const RESULTS: usize = 4;

/// Logarithms of thrust, specific impulse, chamber pressure, mixture ratio and
/// turbine inlet temperatures.
fn results<T: RealField>(response: &Response<T>) -> Vec<T>
{
  let (state, performance) = (&response.state, &response.performance);
  let mut results = vec![
    performance.vacuum_thrust.natural_logarithm(),
    (performance.vacuum_thrust / performance.mass_flow).natural_logarithm(),
    state.point.chamber_pressure.natural_logarithm(),
    state.point.mixture_ratio.natural_logarithm(),
  ];
  results.extend(state.turbines()
    .map(|turbine| turbine.inlet.temperature.natural_logarithm()));
  results
}

fn parameters<T>(cycle: &Cycle<T>) -> Vec<Parameter>
{
  use Parameter::*;
  let mut all = vec![OxidizerPumpEfficiency, FuelPumpEfficiency];
  match cycle
  {
    Cycle::PressureFed => {}
    Cycle::GasGenerator { .. } | Cycle::Expander { .. } =>
      all.push(FuelRichTurbineEfficiency),
    Cycle::OxidizerRichStaged { .. } =>
      all.extend([KickPumpEfficiency, OxidizerRichTurbineEfficiency]),
    Cycle::FuelRichStaged { .. } =>
      all.extend([KickPumpEfficiency, FuelRichTurbineEfficiency]),
    Cycle::FullFlow { .. } =>
      all.extend([OxidizerRichTurbineEfficiency, FuelRichTurbineEfficiency]),
  }
  all.push(CharacteristicVelocityEfficiency);
  all
}

/// The same engine with one parameter multiplied by `factor`.
fn changed<'a, T: RealField>(
  engine: &Engine<'a, T>, parameter: Parameter, factor: T) -> Engine<'a, T>
{
  let mut specification = *engine.specification();
  let efficiencies = &mut specification.efficiencies;
  let value = match parameter
  {
    Parameter::OxidizerPumpEfficiency => &mut efficiencies.oxidizer_pump,
    Parameter::FuelPumpEfficiency => &mut efficiencies.fuel_pump,
    Parameter::KickPumpEfficiency => &mut efficiencies.kick_pump,
    Parameter::OxidizerRichTurbineEfficiency =>
      &mut efficiencies.oxidizer_rich_turbine,
    Parameter::FuelRichTurbineEfficiency =>
      &mut efficiencies.fuel_rich_turbine,
    Parameter::CharacteristicVelocityEfficiency =>
      &mut specification.nozzle.characteristic_velocity_efficiency,
  };
  *value = *value * factor;
  Engine::unchecked(specification)
}

/// The logarithms of everything in the operating point that is free, and of
/// the shaft speeds over their design values.
fn unknowns_of<T: RealField>(engine: &Engine<'_, T>, point: &OperatingPoint<T>)
  -> Vec<T>
{
  let mut values =
    vec![point.mass_flow, point.chamber_pressure, point.mixture_ratio,
      point.oxidizer_discharge_pressure, point.fuel_discharge_pressure];
  let mut shafts = 0;
  for turbine in point.oxidizer_rich.iter().chain(point.fuel_rich.iter())
  {
    values.extend([turbine.inlet_pressure, turbine.outlet_pressure]);
    if turbine.mixture_ratio > T::zero()
    {
      values.push(turbine.mixture_ratio);
    }
    shafts += 1;
  }
  match engine.specification().cycle
  {
    Cycle::GasGenerator { .. } => values.push(point.generator_fraction),
    Cycle::OxidizerRichStaged { .. } | Cycle::FuelRichStaged { .. } =>
      values.push(point.kick_discharge_pressure),
    _ => {}
  }
  values.extend(vec![T::one(); shafts]);
  values.iter().map(|value| value.natural_logarithm()).collect()
}

/// The operating point and the shaft speeds of a vector of unknowns.
fn point_of<T: RealField>(engine: &Engine<'_, T>, unknowns: &[T])
  -> (OperatingPoint<T>, Vec<T>)
{
  let cycle = engine.specification().cycle;
  let mut values = unknowns.iter().map(|value| value.exponential());
  let mut next = || values.next().unwrap_or(T::from_f64(f64::NAN));
  let mut point = OperatingPoint {
    mass_flow: next(),
    chamber_pressure: next(),
    mixture_ratio: next(),
    oxidizer_rich: None,
    fuel_rich: None,
    generator_fraction: T::zero(),
    oxidizer_discharge_pressure: next(),
    fuel_discharge_pressure: next(),
    kick_discharge_pressure: T::zero(),
  };
  let mut turbine = |burns: bool| Some(TurbinePoint {
    inlet_pressure: next(),
    outlet_pressure: next(),
    mixture_ratio: if burns { next() } else { T::zero() },
  });
  let mut shafts = 1;
  match cycle
  {
    Cycle::PressureFed => shafts = 0,
    Cycle::OxidizerRichStaged { .. } => point.oxidizer_rich = turbine(true),
    Cycle::Expander { .. } => point.fuel_rich = turbine(false),
    Cycle::GasGenerator { .. } | Cycle::FuelRichStaged { .. } =>
      point.fuel_rich = turbine(true),
    Cycle::FullFlow { .. } =>
    {
      point.oxidizer_rich = turbine(true);
      point.fuel_rich = turbine(true);
      shafts = 2;
    }
  }
  match cycle
  {
    Cycle::GasGenerator { .. } => point.generator_fraction = next(),
    Cycle::OxidizerRichStaged { .. } | Cycle::FuelRichStaged { .. } =>
      point.kick_discharge_pressure = next(),
    _ => {}
  }
  let speeds = (0..shafts).map(|_| next()).collect();
  (point, speeds)
}

/// What the hardware keeps: the throat area, the resistance `dp rho / flow^2`
/// of each line, and the areas of the turbine nozzles and of an exhaust nozzle.
fn measures<T: RealField>(
  engine: &Engine<'_, T>,
  model: &HardwareModel<T>,
  state: &EngineState<T>,
  performance: &Performance<T>) -> Result<Vec<T>, CycleError<T>>
{
  let given = engine.specification();
  let (point, flows) = (&state.point, &state.flows);
  let face =
    given.pressure_losses.face_pressure_ratio * point.chamber_pressure;
  let mut measures = vec![performance.throat_area];
  let mut line = |inlet: T, outlet: T, density: T, flow: T|
    measures.push((inlet - outlet) * density / (flow * flow));
  let oxidizer = state.oxidizer_pump.mean_density();
  let fuel = state.fuel_pump.mean_density();
  let from_oxidizer_pump = point.oxidizer_discharge_pressure;
  let from_fuel_pump = point.fuel_discharge_pressure;
  let from_kick_pump = point.kick_discharge_pressure;
  let burner = |turbine: &Option<TurbineDuty<T>>|
    turbine.map_or(T::zero(), |turbine| turbine.inlet.pressure);
  match given.cycle
  {
    Cycle::PressureFed => {}
    Cycle::GasGenerator { .. } =>
    {
      let generator = burner(&state.fuel_rich);
      line(from_oxidizer_pump, face, oxidizer, flows.oxidizer_to_chamber);
      line(from_fuel_pump, face, fuel, flows.fuel_to_chamber);
      line(
        from_oxidizer_pump, generator, oxidizer, flows.oxidizer_to_fuel_rich);
      line(from_fuel_pump, generator, fuel, flows.fuel_to_fuel_rich);
    }
    Cycle::Expander { .. } =>
    {
      line(from_oxidizer_pump, face, oxidizer, flows.oxidizer_to_chamber);
      line(from_fuel_pump, burner(&state.fuel_rich), fuel, flows.fuel);
    }
    Cycle::OxidizerRichStaged { .. } =>
    {
      let preburner = burner(&state.oxidizer_rich);
      line(
        from_oxidizer_pump, preburner, oxidizer,
        flows.oxidizer_to_oxidizer_rich);
      line(from_kick_pump, preburner, fuel, flows.fuel_to_oxidizer_rich);
      line(from_fuel_pump, face, fuel, flows.fuel_to_chamber);
    }
    Cycle::FuelRichStaged { .. } =>
    {
      let preburner = burner(&state.fuel_rich);
      line(from_fuel_pump, preburner, fuel, flows.fuel_to_fuel_rich);
      line(from_kick_pump, preburner, oxidizer, flows.oxidizer_to_fuel_rich);
      line(from_oxidizer_pump, face, oxidizer, flows.oxidizer_to_chamber);
    }
    Cycle::FullFlow { .. } =>
    {
      let (rich, lean) =
        (burner(&state.oxidizer_rich), burner(&state.fuel_rich));
      line(
        from_oxidizer_pump, rich, oxidizer, flows.oxidizer_to_oxidizer_rich);
      line(from_oxidizer_pump, lean, oxidizer, flows.oxidizer_to_fuel_rich);
      line(from_fuel_pump, rich, fuel, flows.fuel_to_oxidizer_rich);
      line(from_fuel_pump, lean, fuel, flows.fuel_to_fuel_rich);
    }
  }
  for turbine in state.turbines()
  {
    if turbine.drive != Drive::GasGenerator
    {
      let gas = &turbine.outlet;
      line(gas.pressure, face, gas.density, turbine.mass_flow);
    }
  }
  for turbine in state.turbines()
  {
    // The gas flows as a perfect gas with its own density and isentropic
    // exponent does (note, section 8).
    let inlet = &turbine.inlet;
    let gas = WorkingGas::new(
      inlet.pressure / (inlet.density * inlet.temperature),
      inlet.isentropic_exponent)?;
    measures.push(turbine_nozzle_area(
      &gas, &model.turbine_stage, model.turbine_stage_count, turbine.mass_flow,
      &TurbineSupply {
        inlet_pressure: inlet.pressure,
        inlet_temperature: inlet.temperature,
        outlet_pressure: turbine.outlet.pressure,
      })?);
  }
  measures.extend(
    performance.turbine_exhaust.map(|exhaust| exhaust.throat_area));
  Ok(measures)
}

#[cfg(test)]
mod tests
{
  use super::*;
  use super::super::design_balance::design_balance;
  use super::super::test_support::{
    engine, expander, full_flow, gas_generator, Materials};

  fn model() -> HardwareModel<f64>
  {
    HardwareModel {
      turbine_stage: TurbineStage::half_reaction(0.35, 0.6, 0.95, 0.9).unwrap(),
      turbine_stage_count: 1,
      pump: PumpCharacteristic::generic_centrifugal(),
    }
  }

  fn hardware(
    materials: &Materials, cycle: Cycle<f64>, chamber_pressure: f64)
    -> FixedHardware<'_, f64>
  {
    let mut given = materials.methane_engine(cycle);
    if matches!(cycle, Cycle::Expander { .. })
    {
      given.jacket_heat.per_propellant = 2.6e5;
    }
    let engine = engine(given);
    let state = design_balance(&engine, chamber_pressure).unwrap();
    FixedHardware::new(&engine, &state, model()).unwrap()
  }

  fn influence(all: &[Influence<f64>], parameter: Parameter)
    -> Influence<f64>
  {
    *all.iter().find(|influence| influence.parameter == parameter).unwrap()
  }

  #[test]
  fn there_are_as_many_conditions_as_unknowns()
  {
    // The counts of section 8 of the note.
    let materials = Materials::new();
    for (cycle, count) in [
      (gas_generator(), 10), (expander(), 8),
      (Cycle::OxidizerRichStaged { gas_temperature: 750.0 }, 10),
      (Cycle::FuelRichStaged { gas_temperature: 850.0 }, 10),
      (full_flow(), 13)]
    {
      let hardware = hardware(&materials, cycle, 8.0e6);
      assert_eq!(hardware.size(), count);
      let (conditions, response) =
        hardware.conditions(&hardware.engine, &hardware.unknowns).unwrap();
      assert_eq!(conditions.len(), count);
      // the engine as built satisfies its own hardware
      assert!(conditions.iter().all(|value| value.abs() < 1.0e-9));
      let built = hardware.design().state;
      assert!((response.state.pump_power() / built.pump_power() - 1.0).abs()
        < 1.0e-12);
    }
  }

  #[test]
  fn the_coefficients_are_the_limit_of_a_full_solution()
  {
    let materials = Materials::new();
    for cycle in [
      gas_generator(), expander(),
      Cycle::OxidizerRichStaged { gas_temperature: 750.0 },
      Cycle::FuelRichStaged { gas_temperature: 850.0 }, full_flow()]
    {
      let hardware = hardware(&materials, cycle, 8.0e6);
      let design = hardware.design();
      let all = hardware.influence_coefficients().unwrap();
      for wanted in [all[1], all[all.len() - 2]]
      {
        // central, so the error is of second order in the change
        let change = 0.003_f64;
        let end = |sign: f64| hardware
          .respond(wanted.parameter, (sign * change).exp()).unwrap();
        let (more, less) = (end(1.0), end(-1.0));
        let slope = |value: fn(&Response<f64>) -> f64|
          (value(&more) / value(&less)).ln() / (2.0 * change);
        let close = |found: f64, expected: f64|
          assert!((found - expected).abs() < 2.0e-4, "{found} {expected}");
        close(slope(|r| r.performance.vacuum_thrust), wanted.vacuum_thrust);
        close(slope(|r| r.state.point.mixture_ratio), wanted.mixture_ratio);
        close(
          slope(|r| r.state.point.chamber_pressure), wanted.chamber_pressure);
        if let Some(expected) = wanted.fuel_rich_temperature
        {
          close(
            slope(|r| r.state.fuel_rich.unwrap().inlet.temperature), expected);
        }
        // and the way there leads through the design point
        let thrust = |r: &Response<f64>| r.performance.vacuum_thrust;
        let middle = 0.5 * (thrust(&more) + thrust(&less))
          / design.performance.vacuum_thrust;
        assert!((middle - 1.0).abs() < 1.0e-4);
      }
    }
  }

  #[test]
  fn a_line_keeps_its_resistance()
  {
    // Turbulent losses: the pressure drop goes with the square of the flow and
    // the inverse of the density, so this ratio must not change.
    let materials = Materials::new();
    let hardware = hardware(
      &materials, Cycle::OxidizerRichStaged { gas_temperature: 750.0 }, 8.0e6);
    let changed =
      hardware.respond(Parameter::OxidizerPumpEfficiency, 1.03).unwrap();
    let resistances = |response: &Response<f64>|
    {
      let (state, flows) = (&response.state, &response.state.flows);
      let turbine = state.oxidizer_rich.unwrap();
      let (gas, point) = (turbine.outlet, &state.point);
      // the face of the injector is at the chamber pressure here
      [
        (gas.pressure - point.chamber_pressure) * gas.density
          / turbine.mass_flow.powi(2),
        (point.fuel_discharge_pressure - point.chamber_pressure)
          * state.fuel_pump.mean_density() / flows.fuel_to_chamber.powi(2),
        (point.oxidizer_discharge_pressure - turbine.inlet.pressure)
          * state.oxidizer_pump.mean_density()
          / flows.oxidizer_to_oxidizer_rich.powi(2),
      ]
    };
    let flow = |response: &Response<f64>|
      response.state.oxidizer_rich.unwrap().mass_flow;
    assert!(flow(&changed) / flow(&hardware.design()) > 1.005);
    for (after, before) in
      resistances(&changed).iter().zip(resistances(&hardware.design()))
    {
      assert!((after / before - 1.0).abs() < 1.0e-8, "{after} {before}");
    }
  }

  #[test]
  fn an_unchanged_engine_stays_where_it_is()
  {
    let materials = Materials::new();
    let hardware = hardware(&materials, full_flow(), 8.0e6);
    let same =
      hardware.respond(Parameter::FuelPumpEfficiency, 1.0).unwrap();
    let ratio = same.performance.vacuum_thrust
      / hardware.design().performance.vacuum_thrust;
    assert!((ratio - 1.0).abs() < 1.0e-9);
    assert!(hardware.respond(Parameter::FuelPumpEfficiency, 2.0).is_err());
    assert!(hardware.respond(Parameter::FuelPumpEfficiency, f64::NAN).is_err());
  }

  #[test]
  fn on_two_shafts_a_better_pump_pulls_the_mixture_to_its_side()
  {
    // More oxidizer cools the oxidizer-rich burner and heats the other one.
    let materials = Materials::new();
    let all = hardware(&materials, full_flow(), 1.0e7)
      .influence_coefficients().unwrap();
    for (parameter, sign) in [
      (Parameter::OxidizerPumpEfficiency, 1.0),
      (Parameter::OxidizerRichTurbineEfficiency, 1.0),
      (Parameter::FuelPumpEfficiency, -1.0),
      (Parameter::FuelRichTurbineEfficiency, -1.0)]
    {
      let found = influence(&all, parameter);
      assert!(found.vacuum_thrust > 0.2, "{found:?}");
      assert!(sign * found.mixture_ratio > 0.1, "{found:?}");
      assert!(
        sign * found.oxidizer_rich_temperature.unwrap() < -0.1, "{found:?}");
      assert!(sign * found.fuel_rich_temperature.unwrap() > 0.1, "{found:?}");
    }
  }

  #[test]
  fn on_one_shaft_the_turbine_counts_as_much_as_all_pumps()
  {
    // The power balance holds the product of the two efficiencies. What is
    // left is the heat of the pump losses in the propellant.
    let materials = Materials::new();
    for cycle in [
      gas_generator(), Cycle::OxidizerRichStaged { gas_temperature: 750.0 }]
    {
      let all = hardware(&materials, cycle, 1.0e7)
        .influence_coefficients().unwrap();
      let turbine = all.iter().find(|influence| matches!(influence.parameter,
        Parameter::OxidizerRichTurbineEfficiency
          | Parameter::FuelRichTurbineEfficiency)).unwrap().vacuum_thrust;
      let pumps: f64 = all.iter().filter(|influence| matches!(
        influence.parameter, Parameter::OxidizerPumpEfficiency
          | Parameter::FuelPumpEfficiency | Parameter::KickPumpEfficiency))
        .map(|influence| influence.vacuum_thrust).sum();
      assert!((pumps / turbine - 1.0).abs() < 0.08, "{pumps} {turbine}");
      let nozzle =
        influence(&all, Parameter::CharacteristicVelocityEfficiency);
      assert!((nozzle.vacuum_specific_impulse - 1.0).abs() < 0.04);
    }
  }

  #[test]
  fn hardware_without_a_pump_or_a_resistance_is_refused()
  {
    let materials = Materials::new();
    let fed = engine(materials.methane_engine(Cycle::PressureFed));
    let state = design_balance(
      &engine(materials.methane_engine(full_flow())), 8.0e6).unwrap();
    assert!(FixedHardware::new(&fed, &state, model()).is_err());
    let mut open = materials.methane_engine(full_flow());
    open.pressure_losses = super::super::components::PressureLosses::none();
    let open = engine(open);
    let state = design_balance(&open, 8.0e6).unwrap();
    assert!(matches!(
      FixedHardware::new(&open, &state, model()),
      Err(CycleError::InvalidInput { .. })));
  }
}
