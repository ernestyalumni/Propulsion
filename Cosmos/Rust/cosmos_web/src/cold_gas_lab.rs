//! Web bindings for the cold-gas model in cosmos_propulsion.

use cosmos_propulsion::cold_gas::{ColdGasThruster, Propellant, Sample, Settings};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct ColdGasSettings
{
  pub propellant: u32,
  pub tank_bar: f64,
  pub tank_cm3: f64,
  pub temperature_kelvin: f64,
  pub regulator_bar: f64,
  pub ambient_bar: f64,
  pub valve_mm: f64,
  pub response_ms: f64,
  pub plenum_cm3: f64,
  pub throat_mm: f64,
  pub expansion_ratio: f64,
  pub wall_conductance: f64,
}

#[wasm_bindgen]
impl ColdGasSettings
{
  #[wasm_bindgen(constructor)]
  pub fn new() -> Self { Self::default() }
}

impl Default for ColdGasSettings
{
  fn default() -> Self
  {
    let settings = Settings::default();
    Self {
      propellant: 0, tank_bar: settings.tank_pressure / 1e5, tank_cm3: settings.tank_volume * 1e6,
      temperature_kelvin: settings.initial_temperature, regulator_bar: settings.regulator_pressure / 1e5,
      ambient_bar: settings.ambient_pressure / 1e5, valve_mm: settings.valve_diameter * 1e3,
      response_ms: settings.valve_response * 1e3, plenum_cm3: settings.plenum_volume * 1e6,
      throat_mm: settings.throat_diameter * 1e3, expansion_ratio: settings.expansion_ratio,
      wall_conductance: settings.wall_conductance,
    }
  }
}

impl ColdGasSettings
{
  fn to_si(&self) -> Result<Settings, JsError>
  {
    let propellant = match self.propellant
    {
      0 => Propellant::Nitrogen,
      1 => Propellant::Helium,
      2 => Propellant::Argon,
      _ => return Err(JsError::new("Unknown propellant.")),
    };
    Ok(Settings {
      propellant, tank_pressure: self.tank_bar * 1e5, tank_volume: self.tank_cm3 * 1e-6,
      initial_temperature: self.temperature_kelvin, regulator_pressure: self.regulator_bar * 1e5,
      ambient_pressure: self.ambient_bar * 1e5, valve_diameter: self.valve_mm * 1e-3,
      valve_response: self.response_ms * 1e-3, plenum_volume: self.plenum_cm3 * 1e-6,
      throat_diameter: self.throat_mm * 1e-3, expansion_ratio: self.expansion_ratio,
      wall_conductance: self.wall_conductance,
    })
  }
}

#[wasm_bindgen]
pub struct ColdGasReadout
{
  pub time: f64,
  pub tank_bar: f64,
  pub tank_temperature: f64,
  pub feed_bar: f64,
  pub plenum_bar: f64,
  pub valve_opening: f64,
  pub mass_flow_mg_s: f64,
  pub thrust_mn: f64,
  pub impulse_mns: f64,
  pub expelled_mg: f64,
  pub tank_fill: f64,
  pub specific_impulse: f64,
  pub mass_residual_mg: f64,
  pub energy_residual: f64,
  regime: &'static str,
}

#[wasm_bindgen]
impl ColdGasReadout
{
  #[wasm_bindgen(getter)]
  pub fn regime(&self) -> String { self.regime.into() }
}

impl From<Sample> for ColdGasReadout
{
  fn from(sample: Sample) -> Self
  {
    Self {
      time: sample.time, tank_bar: sample.tank_pressure / 1e5,
      tank_temperature: sample.tank_temperature, feed_bar: sample.feed_pressure / 1e5,
      plenum_bar: sample.plenum_pressure / 1e5, valve_opening: sample.valve_opening,
      mass_flow_mg_s: sample.mass_flow * 1e6, thrust_mn: sample.force * 1e3,
      impulse_mns: sample.impulse * 1e3, expelled_mg: sample.expelled_mass * 1e6,
      tank_fill: sample.tank_mass_fraction, specific_impulse: sample.specific_impulse,
      mass_residual_mg: sample.mass_residual * 1e6, energy_residual: sample.energy_residual,
      regime: sample.regime.name(),
    }
  }
}

#[derive(Clone, Copy, Default)]
enum Command
{
  #[default]
  Closed,
  Pulse { until: f64 },
  Hold,
}

#[wasm_bindgen]
pub struct ColdGasLab
{
  thruster: ColdGasThruster,
  command: Command,
}

#[wasm_bindgen]
impl ColdGasLab
{
  #[wasm_bindgen(constructor)]
  pub fn new(settings: &ColdGasSettings) -> Result<Self, JsError>
  {
    let thruster = ColdGasThruster::new(settings.to_si()?).map_err(|error| JsError::new(&error))?;
    Ok(Self { thruster, command: Command::Closed })
  }

  #[wasm_bindgen(js_name = firePulse)]
  pub fn fire_pulse(&mut self, duration: f64) -> Result<(), JsError>
  {
    if !(0.01..=2.0).contains(&duration)
    {
      return Err(JsError::new("Pulse width must be 10–2000 ms."));
    }
    self.command = Command::Pulse { until: self.thruster.sample().time + duration };
    Ok(())
  }

  pub fn hold(&mut self) { self.command = Command::Hold; }

  pub fn close(&mut self) { self.command = Command::Closed; }

  pub fn reset(&mut self)
  {
    self.close();
    self.thruster.reset();
  }

  pub fn sample(&self) -> ColdGasReadout { self.thruster.sample().into() }

  #[wasm_bindgen(getter, js_name = commandedOpen)]
  pub fn commanded_open(&self) -> bool { !matches!(self.command, Command::Closed) }

  pub fn advance(&mut self, duration: f64) -> Result<ColdGasReadout, JsError>
  {
    if !(0.0..=1.0).contains(&duration)
    {
      return Err(JsError::new("Step duration must lie between zero and one second."));
    }
    let current_time = self.thruster.sample().time;
    let apply = |model: &mut ColdGasThruster, time, command| {
      model.advance(time, command).map_err(|error| JsError::new(&error))
    };
    let sample = match self.command
    {
      Command::Closed => apply(&mut self.thruster, duration, 0.0)?,
      Command::Hold => apply(&mut self.thruster, duration, 1.0)?,
      Command::Pulse { until } => {
        let open_for = (until - current_time).clamp(0.0, duration);
        let sample = apply(&mut self.thruster, open_for, 1.0)?;
        if current_time + duration >= until
        {
          self.close();
          apply(&mut self.thruster, duration - open_for, 0.0)?
        }
        else
        {
          sample
        }
      }
    };
    Ok(sample.into())
  }
}
