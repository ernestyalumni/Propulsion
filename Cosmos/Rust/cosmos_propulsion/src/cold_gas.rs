//! A single-phase, calorically perfect cold-gas tank, metering valve,
//! plenum, and quasi-steady converging–diverging nozzle. All inputs are SI.
//! See the cold-gas topic in the Propulsion notes for the balance laws.

use std::f64::consts::PI;

use cosmos_numerical::ode::runge_kutta::dormand_prince_5::integrator;
use cosmos_numerical::ode::runge_kutta::embedded::IntegratorOptions;
use cosmos_numerical::ode::runge_kutta::tolerance::Tolerance;

use crate::solid_rocket_motor::combustion_products::CombustionProducts;
use crate::solid_rocket_motor::compressible_flow::{
  area_ratio_at_mach, forward_restriction_mass_flow, static_to_stagnation_pressure_ratio,
  supersonic_exit_mach,
};

const STANDARD_GRAVITY: f64 = 9.80665;
const MINIMUM_EQUAL_PRESSURE_TIME: f64 = 2.5e-5;
const TANK_MASS: usize = 0;
const TANK_ENERGY: usize = 1;
const PLENUM_MASS: usize = 2;
const PLENUM_ENERGY: usize = 3;
const OPENING: usize = 4;
const EXPELLED: usize = 5;
const IMPULSE: usize = 6;
const EXIT_ENERGY: usize = 7;
const WALL_ENERGY: usize = 8;
type State = [f64; 9];

#[derive(Clone, Copy, Debug, Default)]
pub enum Propellant
{
  #[default]
  Nitrogen,
  Helium,
  Argon,
}

impl Propellant
{
  fn gas(self, temperature: f64) -> CombustionProducts<f64>
  {
    let (molar_mass, gamma) = match self
    {
      Self::Nitrogen => (0.028_013_4, 1.4),
      Self::Helium => (0.004_002_602, 5.0 / 3.0),
      Self::Argon => (0.039_948, 5.0 / 3.0),
    };
    // The existing perfect-gas flow functions take this library type.
    // Their temperature argument is the live stagnation temperature.
    CombustionProducts::with_si_gas_constant(temperature, molar_mass, gamma)
      .expect("validated temperature and positive gas properties")
  }
}

#[derive(Clone, Copy, Debug)]
pub struct Settings
{
  pub propellant: Propellant,
  pub tank_pressure: f64,
  pub tank_volume: f64,
  pub initial_temperature: f64,
  /// Zero selects direct blowdown. A positive value caps the valve supply pressure.
  pub regulator_pressure: f64,
  pub ambient_pressure: f64,
  pub valve_diameter: f64,
  pub valve_response: f64,
  pub plenum_volume: f64,
  pub throat_diameter: f64,
  pub expansion_ratio: f64,
  /// Conductance from a wall held at the initial gas temperature, in W/K.
  pub wall_conductance: f64,
}

impl Default for Settings
{
  fn default() -> Self
  {
    Self {
      propellant: Propellant::Nitrogen,
      tank_pressure: 1.2e6,
      tank_volume: 250e-6,
      initial_temperature: 298.15,
      regulator_pressure: 4.0e5,
      ambient_pressure: 0.0,
      valve_diameter: 0.75e-3,
      valve_response: 0.015,
      plenum_volume: 0.75e-6,
      throat_diameter: 0.45e-3,
      expansion_ratio: 4.0,
      wall_conductance: 0.02,
    }
  }
}

impl Settings
{
  fn validate(&self) -> Result<(), String>
  {
    let ranges = [
      (self.tank_pressure, 1e5, 5e6, "Tank pressure must be 1–50 bar absolute."),
      (self.tank_volume, 10e-6, 5e-3, "Tank volume must be 10–5000 cm³."),
      (self.initial_temperature, 230.0, 400.0, "Initial temperature must be 230–400 K."),
      (self.regulator_pressure, 0.0, 5e6, "Regulator pressure must be 0–50 bar absolute."),
      (self.ambient_pressure, 0.0, 105_000.0, "Ambient pressure must be 0–1.05 bar absolute."),
      (self.valve_diameter, 0.1e-3, 2e-3, "Valve bore must be 0.10–2.00 mm."),
      (self.valve_response, 0.002, 0.15, "Valve response must be 2–150 ms."),
      (self.plenum_volume, 0.2e-6, 20e-6, "Plenum volume must be 0.20–20 cm³."),
      (self.throat_diameter, 0.1e-3, 1.5e-3, "Throat diameter must be 0.10–1.50 mm."),
      (self.expansion_ratio, 1.0, 25.0, "Expansion ratio must be 1–25."),
      (self.wall_conductance, 0.0, 1.0, "Wall conductance must be 0–1 W/K."),
    ];
    for (value, minimum, maximum, message) in ranges
    {
      // Include a few ulps for the browser's decimal unit conversions.
      let rounding = maximum * 4.0 * f64::EPSILON;
      if !value.is_finite() || value < minimum - rounding || value > maximum + rounding
      {
        return Err(message.into());
      }
    }
    Ok(())
  }
}

fn circular_area(diameter: f64) -> f64 { PI * diameter.powi(2) / 4.0 }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlowRegime
{
  NoOutflow,
  Subsonic,
  InternalShock,
  Choked,
}

impl FlowRegime
{
  pub fn name(self) -> &'static str
  {
    match self
    {
      Self::NoOutflow => "No outflow",
      Self::Subsonic => "Subsonic",
      Self::InternalShock => "Internal shock",
      Self::Choked => "Choked throat",
    }
  }
}

#[derive(Clone, Copy, Debug)]
struct Nozzle
{
  throat_area: f64,
  exit_area: f64,
  supersonic_mach: f64,
  supersonic_pressure_ratio: f64,
  first_choke_ratio: f64,
  shock_at_exit_ratio: f64,
}

#[derive(Clone, Copy, Debug)]
struct Outlet
{
  mass_flow: f64,
  force: f64,
  regime: FlowRegime,
}

impl Nozzle
{
  fn new(throat_area: f64, expansion_ratio: f64, gamma: f64) -> Self
  {
    let supersonic_mach = supersonic_exit_mach(expansion_ratio, gamma);
    let supersonic_pressure_ratio = static_to_stagnation_pressure_ratio(supersonic_mach, gamma);
    let mut left = 0.0_f64;
    let mut right = 1.0_f64;
    for _ in 0..48
    {
      let middle = (left + right) / 2.0;
      if area_ratio_at_mach(middle, gamma) > expansion_ratio
      {
        left = middle;
      }
      else
      {
        right = middle;
      }
    }
    let first_choke_ratio = static_to_stagnation_pressure_ratio((left + right) / 2.0, gamma);
    let shock_jump = 1.0 + 2.0 * gamma / (gamma + 1.0) * (supersonic_mach.powi(2) - 1.0);
    Self {
      throat_area,
      exit_area: throat_area * expansion_ratio,
      supersonic_mach,
      supersonic_pressure_ratio,
      first_choke_ratio,
      shock_at_exit_ratio: supersonic_pressure_ratio * shock_jump,
    }
  }

  fn outlet(&self, gas: &CombustionProducts<f64>, pressure: f64, temperature: f64, ambient: f64) -> Outlet
  {
    if pressure <= ambient
    {
      return Outlet { mass_flow: 0.0, force: 0.0, regime: FlowRegime::NoOutflow };
    }
    let ratio = ambient / pressure;
    let gamma = gas.heat_capacity_ratio();
    let gas_constant = gas.specific_gas_constant();
    let exponent = (gamma - 1.0) / gamma;
    if ratio > self.first_choke_ratio
    {
      // A subsonic exit matches the ambient pressure. Evaluate the library's
      // unchoked mass flux over the exit rather than the throat.
      let mass_flow = forward_restriction_mass_flow(gas, self.exit_area, pressure, temperature, ambient);
      let velocity = (2.0 * gas.specific_heat_at_constant_pressure() * temperature
        * (1.0 - ratio.powf(exponent))).sqrt();
      return Outlet { mass_flow, force: mass_flow * velocity, regime: FlowRegime::Subsonic };
    }

    let mass_flow = forward_restriction_mass_flow(gas, self.throat_area, pressure, temperature, 0.0);
    let mach_factor = (gamma - 1.0) / 2.0;
    if ratio > self.shock_at_exit_ratio
    {
      // The throat is choked and the exit is subsonic at ambient pressure.
      // Invert the exit mass flux using its static pressure and conserved h0:
      // M^2 (1 + (gamma − 1) M^2 / 2) = q^2.
      let q = mass_flow / (self.exit_area * ambient) * (gas_constant * temperature / gamma).sqrt();
      let mach_squared = 2.0 * q.powi(2) / (1.0 + (1.0 + 4.0 * mach_factor * q.powi(2)).sqrt());
      let velocity = (mach_squared * gamma * gas_constant * temperature
        / (1.0 + mach_factor * mach_squared)).sqrt();
      return Outlet { mass_flow, force: mass_flow * velocity, regime: FlowRegime::InternalShock };
    }

    let exit_temperature = temperature / (1.0 + mach_factor * self.supersonic_mach.powi(2));
    let velocity = self.supersonic_mach * (gamma * gas_constant * exit_temperature).sqrt();
    let pressure_force = (pressure * self.supersonic_pressure_ratio - ambient) * self.exit_area;
    Outlet { mass_flow, force: mass_flow * velocity + pressure_force, regime: FlowRegime::Choked }
  }
}

#[derive(Clone, Copy, Debug)]
pub struct Sample
{
  pub time: f64,
  pub tank_pressure: f64,
  pub tank_temperature: f64,
  pub feed_pressure: f64,
  pub plenum_pressure: f64,
  pub plenum_temperature: f64,
  pub valve_opening: f64,
  pub mass_flow: f64,
  pub force: f64,
  pub impulse: f64,
  pub expelled_mass: f64,
  pub tank_mass_fraction: f64,
  pub specific_impulse: f64,
  pub mass_residual: f64,
  pub energy_residual: f64,
  pub regime: FlowRegime,
}

pub struct ColdGasThruster
{
  settings: Settings,
  gas: CombustionProducts<f64>,
  nozzle: Nozzle,
  valve_area: f64,
  specific_heat_cv: f64,
  time: f64,
  initial: State,
  state: State,
}

impl ColdGasThruster
{
  pub fn new(settings: Settings) -> Result<Self, String>
  {
    settings.validate()?;
    let gas = settings.propellant.gas(settings.initial_temperature);
    let gamma = gas.heat_capacity_ratio();
    let nozzle = Nozzle::new(circular_area(settings.throat_diameter), settings.expansion_ratio, gamma);
    let mut initial = [0.0; 9];
    initial[TANK_ENERGY] = settings.tank_pressure * settings.tank_volume / (gamma - 1.0);
    initial[PLENUM_ENERGY] = settings.ambient_pressure * settings.plenum_volume / (gamma - 1.0);
    let specific_heat_cv = gas.specific_gas_constant() / (gamma - 1.0);
    let energy_per_mass = specific_heat_cv * settings.initial_temperature;
    initial[TANK_MASS] = initial[TANK_ENERGY] / energy_per_mass;
    initial[PLENUM_MASS] = initial[PLENUM_ENERGY] / energy_per_mass;
    Ok(Self {
      settings, gas, nozzle, valve_area: circular_area(settings.valve_diameter),
      specific_heat_cv, time: 0.0, initial, state: initial,
    })
  }

  pub fn reset(&mut self)
  {
    self.time = 0.0;
    self.state = self.initial;
  }

  fn temperature(&self, mass: f64, energy: f64) -> f64
  {
    if mass > 0.0 && energy > 0.0
    {
      energy / (mass * self.specific_heat_cv)
    }
    else
    {
      // The temperature of the initially empty, evacuated plenum has no
      // thermodynamic meaning and carries no flux.
      self.settings.initial_temperature
    }
  }

  fn tank_pressure(&self, state: &State) -> f64
  {
    (self.gas.heat_capacity_ratio() - 1.0) * state[TANK_ENERGY] / self.settings.tank_volume
  }

  fn plenum_pressure(&self, state: &State) -> f64
  {
    (self.gas.heat_capacity_ratio() - 1.0) * state[PLENUM_ENERGY] / self.settings.plenum_volume
  }

  fn feed_pressure(&self, tank_pressure: f64) -> f64
  {
    if self.settings.regulator_pressure > 0.0
    {
      tank_pressure.min(self.settings.regulator_pressure)
    }
    else
    {
      tank_pressure
    }
  }

  /// Continue the inviscid square-root law with a finite conductance
  /// near pressure equality. This bounds the pressure relaxation rate
  /// in a small plenum where the ideal pressure-drop law has infinite slope.
  fn equal_pressure_flow(&self, flow: f64, upstream: f64, downstream: f64, temperature: f64) -> f64
  {
    let drop = (upstream - downstream).max(0.0);
    let pressure_per_mass = self.gas.heat_capacity_ratio() * self.gas.specific_gas_constant()
      * temperature / self.settings.plenum_volume;
    let linear_flow = drop / (pressure_per_mass * MINIMUM_EQUAL_PRESSURE_TIME);
    flow.min(linear_flow)
  }

  fn exhaust(&self, pressure: f64, temperature: f64) -> Outlet
  {
    let ambient = self.settings.ambient_pressure;
    let mut outlet = self.nozzle.outlet(&self.gas, pressure, temperature, ambient);
    if outlet.mass_flow > 0.0
    {
      let flow = self.equal_pressure_flow(outlet.mass_flow, pressure, ambient, temperature);
      outlet.force *= flow / outlet.mass_flow;
      outlet.mass_flow = flow;
    }
    outlet
  }

  fn derivative(&self, state: &State, command: f64) -> State
  {
    let tank_temperature = self.temperature(state[TANK_MASS], state[TANK_ENERGY]);
    let plenum_temperature = self.temperature(state[PLENUM_MASS], state[PLENUM_ENERGY]);
    let tank_pressure = self.tank_pressure(state);
    let plenum_pressure = self.plenum_pressure(state);
    let feed_pressure = self.feed_pressure(tank_pressure);
    let valve_flow = forward_restriction_mass_flow(
      &self.gas, self.valve_area * state[OPENING].clamp(0.0, 1.0), feed_pressure,
      tank_temperature, plenum_pressure.max(0.0),
    );
    let valve_flow = self.equal_pressure_flow(valve_flow, feed_pressure, plenum_pressure.max(0.0), tank_temperature);
    let exhaust = self.exhaust(plenum_pressure, plenum_temperature);
    let cp = self.gas.specific_heat_at_constant_pressure();
    let feed_energy = valve_flow * cp * tank_temperature;
    let exhaust_energy = exhaust.mass_flow * cp * plenum_temperature;
    let wall_heat = self.settings.wall_conductance * (self.settings.initial_temperature - tank_temperature);
    [
      -valve_flow, wall_heat - feed_energy,
      valve_flow - exhaust.mass_flow, feed_energy - exhaust_energy,
      (command - state[OPENING]) / self.settings.valve_response,
      exhaust.mass_flow, exhaust.force, exhaust_energy, wall_heat,
    ]
  }

  /// Hold the valve command for a time interval. Restart at a command edge so
  /// the integrator never interpolates across a change in the input.
  pub fn advance(&mut self, duration: f64, command: f64) -> Result<Sample, String>
  {
    if !(0.0..=1.0).contains(&duration) || !(0.0..=1.0).contains(&command)
    {
      return Err("Step duration and valve command must lie between zero and one.".into());
    }
    if duration == 0.0
    {
      return Ok(self.sample());
    }
    let tolerance = Tolerance::componentwise(
      [1e-13, 1e-8, 1e-14, 1e-9, 1e-8, 1e-13, 1e-10, 1e-8, 1e-8], [2e-7; 9],
    ).expect("positive simulation tolerances");
    let options = IntegratorOptions {
      maximum_step: Some(self.settings.valve_response / 2.0),
      maximum_attempts: 20_000,
      dense_output: false,
      ..Default::default()
    };
    let end = self.time + duration;
    let next = integrator(
      |_, state| self.derivative(state, command), self.time, self.state, end, tolerance, options,
    ).and_then(|mut solver| solver.integrate_to_end())
      .map_err(|error| format!("Integration stopped: {error}"))?;
    if !next.iter().all(|value| value.is_finite())
      || next[TANK_MASS] <= 0.0 || next[TANK_ENERGY] <= 0.0
      || next[PLENUM_MASS] < -1e-13 || next[PLENUM_ENERGY] < -1e-8
    {
      return Err("Integration stopped outside the gas model's inventory domain.".into());
    }
    self.time = end;
    self.state = next;
    Ok(self.sample())
  }

  pub fn sample(&self) -> Sample
  {
    let state = &self.state;
    let tank_pressure = self.tank_pressure(state);
    let plenum_pressure = self.plenum_pressure(state).max(0.0);
    let plenum_temperature = self.temperature(state[PLENUM_MASS], state[PLENUM_ENERGY]);
    let outlet = self.exhaust(plenum_pressure, plenum_temperature);
    Sample {
      time: self.time, tank_pressure, plenum_pressure, plenum_temperature,
      tank_temperature: self.temperature(state[TANK_MASS], state[TANK_ENERGY]),
      feed_pressure: self.feed_pressure(tank_pressure),
      valve_opening: state[OPENING].clamp(0.0, 1.0),
      mass_flow: outlet.mass_flow, force: outlet.force, regime: outlet.regime,
      impulse: state[IMPULSE], expelled_mass: state[EXPELLED],
      specific_impulse: if state[EXPELLED] > 0.0 { state[IMPULSE] / (STANDARD_GRAVITY * state[EXPELLED]) } else { 0.0 },
      tank_mass_fraction: state[TANK_MASS] / self.initial[TANK_MASS],
      mass_residual: state[TANK_MASS] + state[PLENUM_MASS] + state[EXPELLED]
        - self.initial[TANK_MASS] - self.initial[PLENUM_MASS],
      energy_residual: state[TANK_ENERGY] + state[PLENUM_ENERGY] + state[EXIT_ENERGY]
        - state[WALL_ENERGY] - self.initial[TANK_ENERGY] - self.initial[PLENUM_ENERGY],
    }
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  #[test]
  fn firing_and_closing_conserves_mass_and_energy()
  {
    let mut lab = ColdGasThruster::new(Settings::default()).unwrap();
    let initial = lab.sample();
    assert_eq!(initial.force, 0.0);
    let on = lab.advance(0.18, 1.0).unwrap();
    assert!(on.force > 0.05 && on.impulse > 0.005);
    assert!(on.tank_pressure < initial.tank_pressure);
    let off = lab.advance(0.35, 0.0).unwrap();
    assert!(off.impulse > on.impulse && off.force < 1e-4 * on.force);
    assert!(off.mass_residual.abs() < 1e-14 && off.energy_residual.abs() < 1e-10);
    lab.reset();
    assert_eq!(lab.sample().impulse, 0.0);
  }

  #[test]
  fn cd_nozzle_crosses_both_regime_boundaries_continuously()
  {
    let gas = Propellant::Nitrogen.gas(300.0);
    let nozzle = Nozzle::new(1e-7, 1.5, gas.heat_capacity_ratio());
    assert!((nozzle.first_choke_ratio - 0.88051683).abs() < 1e-8);
    assert!((nozzle.shock_at_exit_ratio - 0.61572764).abs() < 1e-8);
    for (boundary, above, below) in [
      (nozzle.first_choke_ratio, FlowRegime::Subsonic, FlowRegime::InternalShock),
      (nozzle.shock_at_exit_ratio, FlowRegime::InternalShock, FlowRegime::Choked),
    ]
    {
      let l = nozzle.outlet(&gas, 1.0e5, 300.0, 1.0e5 * (boundary - 1e-8));
      let r = nozzle.outlet(&gas, 1.0e5, 300.0, 1.0e5 * (boundary + 1e-8));
      assert_eq!((r.regime, l.regime), (above, below));
      assert!((l.mass_flow / r.mass_flow - 1.0).abs() < 1e-6);
      assert!((l.force / r.force - 1.0).abs() < 1e-6);
    }
  }

  #[test]
  fn presets_run_at_the_pressure_and_size_limits()
  {
    for propellant in [Propellant::Nitrogen, Propellant::Helium, Propellant::Argon]
    {
      for ambient_pressure in [0.0, 101_325.0]
      {
        let settings = Settings {
          propellant, ambient_pressure, regulator_pressure: 0.0,
          tank_pressure: 5e6, tank_volume: 10e-6, plenum_volume: 0.2e-6,
          valve_diameter: 2e-3, throat_diameter: 1.5e-3,
          valve_response: 0.002, expansion_ratio: 25.0, ..Settings::default()
        };
        let mut lab = ColdGasThruster::new(settings).unwrap();
        let on = lab.advance(0.2, 1.0).unwrap_or_else(|error| panic!("{settings:?}: {error}"));
        let off = lab.advance(0.2, 0.0).unwrap();
        assert!(on.impulse > 0.0 && off.mass_residual.abs() < 1e-14);
      }
    }
  }
}
