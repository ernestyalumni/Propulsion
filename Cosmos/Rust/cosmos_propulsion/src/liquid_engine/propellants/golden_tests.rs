//! Cross-language golden vectors (story 16). The C++ twin writes
//! `golden/propellants_*.tsv` with `tools/emit_propellants_golden.cpp`; every
//! row is computed again here, and an error must be the same error.
//!
//! The twins were written apart and bracket the density, the saturation line
//! and the temperature in different ways, so a row holds two solutions of the
//! same equations. What they may differ by is not rounding alone:
//!
//! - the terms of a residual function cancel: 1e-13 of the largest;
//! - a density carries that error times R T / (dp/drho), and the heat capacity
//!   and the speed of sound, which vary fastest at the critical point, about as
//!   much again times (1 - T/T_c)^-1;
//! - at the critical point itself p - p_c grows as the third power of the
//!   density difference, so that rounding leaves the density open by the cube
//!   root of the machine epsilon, 6e-6, times a factor of the order of one.
//!   Heat capacity, speed of sound and conductivity mean nothing there;
//! - a temperature found from h or s is within 1e-12 times the upper end of
//!   its interval, at most 1e-9 K, and the other properties of that state
//!   follow it.
//!
//! Enthalpies are compared over c_p T and entropies over c_p, since both can
//! vanish. The tolerances are at least 19 times the largest difference seen,
//! which section 16 of the note lists.

use super::fluid_state::{EquilibriumState, Phase};
use super::helmholtz_fluid::HelmholtzFluid;
use super::process::{compress, heat};
use super::residual_helmholtz::ResidualHelmholtz;
use super::substances::{
  cubic_methane, cubic_oxygen, cubic_parahydrogen, methane, oxygen,
  parahydrogen, rocket_propellant_1};
use super::{Propellant, PropellantError};

const POTENTIALS: &str =
  include_str!("../../../../golden/propellants_potentials.tsv");
const STATES: &str = include_str!("../../../../golden/propellants_states.tsv");
const SATURATION: &str =
  include_str!("../../../../golden/propellants_saturation.tsv");
const INVERSIONS: &str =
  include_str!("../../../../golden/propellants_inversions.tsv");
const PROCESSES: &str =
  include_str!("../../../../golden/propellants_processes.tsv");

const POTENTIAL_TOLERANCE: f64 = 1.0e-12;
const SATURATION_TOLERANCE: f64 = 1.0e-11;
const NEAR_CRITICAL_SATURATION_TOLERANCE: f64 = 5.0e-9;
const INVERSION_TOLERANCE: f64 = 2.0e-10;

struct Row
{
  names: Vec<&'static str>,
  numbers: Vec<f64>,
}

/// Every row as its words and its numbers.
fn rows(table: &'static str) -> Vec<Row>
{
  table.lines().filter(|line| !line.starts_with('#')).skip(1).map(|line|
  {
    let mut row = Row { names: vec![], numbers: vec![] };
    for field in line.split('\t')
    {
      match field.parse()
      {
        Ok(number) => row.numbers.push(number),
        Err(_) => row.names.push(field),
      }
    }
    row
  }).collect()
}

fn outcome<T>(result: &Result<T, PropellantError<f64>>) -> &'static str
{
  match result
  {
    Ok(_) => "",
    Err(PropellantError::InvalidArgument { .. }) => "InvalidArgument",
    Err(PropellantError::TemperatureOutOfRange { .. }) =>
      "TemperatureOutOfRange",
    Err(PropellantError::PressureOutOfRange { .. }) => "PressureOutOfRange",
    Err(PropellantError::Solid { .. }) => "Solid",
    Err(PropellantError::NearCriticalPoint { .. }) => "NearCriticalPoint",
    Err(PropellantError::BelowVaporPressure { .. }) => "BelowVaporPressure",
    Err(PropellantError::OutOfReach { .. }) => "OutOfReach",
    Err(_) => "another error",
  }
}

fn name_of(phase: Phase) -> &'static str
{
  match phase
  {
    Phase::Liquid => "liquid",
    Phase::Vapor => "vapor",
    Phase::Supercritical => "supercritical",
  }
}

/// The largest difference over its tolerance, and where it is.
#[derive(Default)]
struct Worst
{
  difference: f64,
  place: String,
}

impl Worst
{
  fn check(
    &mut self, found: f64, golden: f64, scale: f64, tolerance: f64,
    place: &str)
  {
    let difference =
      if found == golden { 0.0 } else { ((found - golden) / scale).abs() };
    assert!(difference <= tolerance,
      "{place}: rust {found:e}, c++ {golden:e}, difference {difference:e}");
    if difference > self.difference
    {
      self.difference = difference;
      self.place = place.to_string();
    }
  }
}

macro_rules! with_fluid
{
  ($name:expr, $function:ident $(, $argument:expr)*) =>
  {
    match $name
    {
      "oxygen" => $function(&oxygen().unwrap() $(, $argument)*),
      "methane" => $function(&methane().unwrap() $(, $argument)*),
      "parahydrogen" => $function(&parahydrogen().unwrap() $(, $argument)*),
      "cubic_oxygen" => $function(&cubic_oxygen().unwrap() $(, $argument)*),
      "cubic_methane" => $function(&cubic_methane().unwrap() $(, $argument)*),
      "cubic_parahydrogen" =>
        $function(&cubic_parahydrogen().unwrap() $(, $argument)*),
      other => panic!("no fluid {other}"),
    }
  };
}

#[test]
fn potentials_match_cpp()
{
  fn values<R: ResidualHelmholtz<f64>>(
    fluid: &HelmholtzFluid<f64, R>, temperature: f64, density: f64)
    -> [f64; 11]
  {
    let products = fluid.residual().products(temperature, density);
    let ideal = fluid.ideal_gas();
    [
      products.value, products.density, products.density_density,
      products.temperature, products.temperature_temperature,
      products.density_temperature,
      fluid.residual().pressure(temperature, density),
      ideal.heat_capacity(temperature), ideal.enthalpy(temperature),
      ideal.entropy(temperature), fluid.melting_pressure(temperature),
    ]
  }
  let mut worst = Worst::default();
  let table = rows(POTENTIALS);
  assert_eq!(table.len(), 6 * 6 * 5);
  for row in table
  {
    let (temperature, density) = (row.numbers[0], row.numbers[1]);
    let found = with_fluid!(row.names[0], values, temperature, density);
    let golden = &row.numbers[2..];
    let residual = golden[..6].iter().fold(0.0_f64, |a, b| a.max(b.abs()));
    let thermal = 8.314 * temperature * density;
    for (column, (&found, &golden)) in found.iter().zip(golden).enumerate()
    {
      let scale = match column
      {
        0..=5 => residual,
        6 => thermal * (1.0 + residual),
        // the ideal gas has its datum at 298.15 K
        8 => temperature.max(298.15) * 3.5,
        9 => 3.5,
        // a sum of larger terms than its value near the triple point
        10 => golden.abs().max(1.0e8),
        _ => golden.abs(),
      };
      worst.check(found, golden, scale, POTENTIAL_TOLERANCE,
        &format!("{} {temperature} {density} column {column}", row.names[0]));
    }
  }
  println!("potentials: {:e} at {}", worst.difference, worst.place);
}

/// Differences that a state may have, relative or over c_p T and c_p.
struct StateTolerance
{
  density: f64,
  caloric: f64,
  second_order: f64,
}

fn state_tolerance(temperature_ratio: f64) -> StateTolerance
{
  let distance = (temperature_ratio - 1.0).abs();
  if distance < 0.02
  {
    StateTolerance {
      density: 1.0e-11, caloric: 1.0e-11, second_order: 1.0e-10 }
  }
  else
  {
    StateTolerance {
      density: 1.0e-12, caloric: 1.0e-12, second_order: 1.0e-12 }
  }
}

fn compute_state<P: Propellant<f64>>(
  fluid: &P, temperature: f64, pressure: f64)
  -> (&'static str, [f64; 11])
{
  let result = fluid.state(temperature, pressure);
  match &result
  {
    Err(_) => (outcome(&result), [0.0; 11]),
    Ok(state) =>
    {
      let transport = fluid.transport_properties(state);
      (name_of(state.phase), [
        state.density, state.specific_internal_energy, state.specific_enthalpy,
        state.specific_entropy, state.isochoric_heat_capacity,
        state.isobaric_heat_capacity, state.speed_of_sound,
        state.pressure_density_derivative,
        state.pressure_temperature_derivative, transport.dynamic_viscosity,
        transport.thermal_conductivity,
      ])
    }
  }
}

fn critical_temperature_of(name: &str) -> f64
{
  match name
  {
    "oxygen" | "cubic_oxygen" => 154.581,
    "methane" | "cubic_methane" => 190.564,
    "parahydrogen" | "cubic_parahydrogen" => 32.938,
    _ => 660.0,
  }
}

fn critical_pressure_of(name: &str) -> f64
{
  match name
  {
    "oxygen" | "cubic_oxygen" => 5.0430e6,
    "methane" | "cubic_methane" => 4.5992e6,
    "parahydrogen" | "cubic_parahydrogen" => 1.2858e6,
    _ => f64::NAN,
  }
}

#[test]
fn states_match_cpp()
{
  let mut worst: [Worst; 3] = Default::default();
  let mut near: [Worst; 3] = Default::default();
  let table = rows(STATES);
  assert_eq!(table.len(), 6 * 11 * 7 + 6 * 6);
  let mut critical_points = 0;
  for row in table
  {
    let name = row.names[0];
    let (temperature, pressure) = (row.numbers[0], row.numbers[1]);
    let (outcome, found) = if name == "rocket_propellant_1"
    {
      compute_state(&rocket_propellant_1().unwrap(), temperature, pressure)
    }
    else
    {
      with_fluid!(name, compute_state, temperature, pressure)
    };
    let place = format!("{name} {temperature} K {pressure} Pa");
    let golden = &row.numbers[2..];
    let ratio = temperature / critical_temperature_of(name);
    if ratio == 1.0 && row.numbers[1] == critical_pressure_of(name)
    {
      // The slope of the pressure is zero here, and rounding decides whether it
      // is positive and the state accepted.
      assert!(outcome == "NearCriticalPoint"
        || (found[0] / golden[0] - 1.0).abs() < 1.0e-4, "{place}");
      critical_points += 1;
      continue;
    }
    assert_eq!(outcome, row.names[1], "{place}");
    let heat_capacity = golden[5];
    let tolerance = state_tolerance(ratio);
    let worst =
      if (ratio - 1.0).abs() < 0.02 { &mut near } else { &mut worst };
    for (column, (&found, &golden)) in found.iter().zip(golden).enumerate()
    {
      let (kind, scale, tolerance) = match column
      {
        0 => (0, golden, tolerance.density),
        1 | 2 => (1, heat_capacity * temperature, tolerance.caloric),
        3 => (1, heat_capacity, tolerance.caloric),
        _ => (2, golden, tolerance.second_order),
      };
      worst[kind].check(
        found, golden, scale, tolerance, &format!("{place} column {column}"));
    }
  }
  assert_eq!(critical_points, 6);
  for worst in worst.iter().chain(&near)
  {
    println!("states: {:e} at {}", worst.difference, worst.place);
  }
}

#[test]
fn saturation_matches_cpp()
{
  fn values<R: ResidualHelmholtz<f64>>(
    fluid: &HelmholtzFluid<f64, R>, temperature: f64) -> [f64; 8]
  {
    let found = fluid.saturation_at_temperature(temperature).unwrap();
    let again = if temperature == fluid.limits().lowest_temperature
    {
      temperature
    }
    else
    {
      fluid.saturation_at_pressure(found.pressure).unwrap().temperature
    };
    let (liquid, vapor) = (found.liquid, found.vapor);
    [
      found.pressure, liquid.density, vapor.density, liquid.specific_enthalpy,
      vapor.specific_enthalpy, liquid.specific_entropy, vapor.specific_entropy,
      again,
    ]
  }
  let (mut worst, mut near) = (Worst::default(), Worst::default());
  let table = rows(SATURATION);
  assert_eq!(table.len(), 6 * 10);
  for row in table
  {
    let name = row.names[0];
    let temperature = row.numbers[0];
    let found = with_fluid!(name, values, temperature);
    let golden = &row.numbers[1..];
    let constant = golden[0] / (golden[2] * temperature);
    let distance = 1.0 - temperature / critical_temperature_of(name);
    let (worst, tolerance) = if distance > 0.02
    {
      (&mut worst, SATURATION_TOLERANCE)
    }
    else
    {
      (&mut near, NEAR_CRITICAL_SATURATION_TOLERANCE)
    };
    for (column, (&found, &golden)) in found.iter().zip(golden).enumerate()
    {
      let scale = match column
      {
        3 | 4 => constant * temperature,
        5 | 6 => constant,
        _ => golden,
      };
      worst.check(found, golden, scale, tolerance,
        &format!("{name} {temperature} K column {column}"));
    }
  }
  println!("saturation: {:e} at {}", worst.difference, worst.place);
  println!("near T_c: {:e} at {}", near.difference, near.place);
}

fn compute_inversion<P: Propellant<f64>>(
  fluid: &P, property: &str, target: f64, pressure: f64)
  -> (&'static str, [f64; 6], f64)
{
  let (result, continued) = if property == "enthalpy"
  {
    (fluid.state_at_enthalpy(target, pressure), 0.0)
  }
  else
  {
    (
      fluid.state_at_entropy(target, pressure),
      fluid.isentropic_enthalpy(target, pressure).unwrap_or(0.0),
    )
  };
  let mut heat_capacity = 1.0;
  let name = match &result
  {
    Err(_) => outcome(&result),
    Ok(EquilibriumState::TwoPhase { saturation, .. }) =>
    {
      heat_capacity = saturation.vapor.isobaric_heat_capacity;
      "two_phase"
    }
    Ok(EquilibriumState::SinglePhase(state)) =>
    {
      heat_capacity = state.isobaric_heat_capacity;
      name_of(state.phase)
    }
  };
  let numbers = match &result
  {
    Err(_) => [0.0, 0.0, 0.0, 0.0, 0.0, continued],
    Ok(state) => [
      state.temperature(), state.density(), state.specific_enthalpy(),
      state.specific_entropy(), state.vapor_quality().unwrap_or(-1.0),
      continued,
    ],
  };
  (name, numbers, heat_capacity)
}

#[test]
fn inversions_match_cpp()
{
  let mut worst = Worst::default();
  let table = rows(INVERSIONS);
  assert_eq!(table.len(), 6 * 8 * 8 * 2 + 4 * 6 * 2);
  for row in table
  {
    let (name, property) = (row.names[0], row.names[1]);
    let (target, pressure) = (row.numbers[0], row.numbers[1]);
    let (outcome, found, heat_capacity) = if name == "rocket_propellant_1"
    {
      compute_inversion(
        &rocket_propellant_1().unwrap(), property, target, pressure)
    }
    else
    {
      with_fluid!(name, compute_inversion, property, target, pressure)
    };
    let place = format!("{name} {property} {target} {pressure} Pa");
    assert_eq!(outcome, row.names[2], "{place}");
    let golden = &row.numbers[2..];
    let temperature = golden[0].max(1.0);
    for (column, (&found, &golden)) in found.iter().zip(golden).enumerate()
    {
      let scale = match column
      {
        2 => heat_capacity * temperature,
        3 => heat_capacity,
        4 => 1.0,
        // of a state that may be a solid and have no heat capacity here
        5 => golden.abs().max(1.0e4),
        _ => golden,
      };
      worst.check(
        found, golden, scale, INVERSION_TOLERANCE,
        &format!("{place} column {column}"));
    }
  }
  println!("inversions: {:e} at {}", worst.difference, worst.place);
}

fn compute_process<P: Propellant<f64>>(fluid: &P, given: &[f64])
  -> (&'static str, [f64; 6])
{
  let &[temperature, inlet_pressure, outlet_pressure, efficiency, taken_up] =
    given else { panic!("five numbers") };
  let inlet = fluid.state(temperature, inlet_pressure).unwrap();
  let pump = compress(fluid, &inlet, outlet_pressure, efficiency);
  let pump = match &pump
  {
    Err(_) => return (outcome(&pump), [0.0; 6]),
    Ok(pump) => pump,
  };
  let heated =
    heat(fluid, &pump.outlet, taken_up, 0.9 * outlet_pressure).unwrap();
  let quality = heated.vapor_quality();
  (
    if quality.is_some() { "two_phase" } else { "one_phase" },
    [
      pump.outlet.temperature(), pump.enthalpy_rise,
      pump.isentropic_enthalpy_rise, heated.temperature(), heated.density(),
      quality.unwrap_or(-1.0),
    ],
  )
}

#[test]
fn processes_match_cpp()
{
  let mut worst = Worst::default();
  let table = rows(PROCESSES);
  assert_eq!(table.len(), 9 * 3 * 4);
  for row in table
  {
    let name = row.names[0];
    let given = &row.numbers[..5];
    let (outcome, found) = if name == "rocket_propellant_1"
    {
      compute_process(&rocket_propellant_1().unwrap(), given)
    }
    else
    {
      with_fluid!(name, compute_process, given)
    };
    let place = format!("{name} {given:?}");
    assert_eq!(outcome, row.names[1], "{place}");
    for (column, (&found, &golden)) in
      found.iter().zip(&row.numbers[5..]).enumerate()
    {
      worst.check(
        found, golden, golden, INVERSION_TOLERANCE,
        &format!("{place} column {column}"));
    }
  }
  println!("processes: {:e} at {}", worst.difference, worst.place);
}
