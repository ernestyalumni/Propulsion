//! Cross-language golden vectors (story 16). The C++ twin writes
//! `golden/nozzle_*.tsv` with `tools/emit_nozzle_golden.cpp`; every row is
//! computed again here, the flight engine included.
//!
//! Both languages do the same operations in the same order, so with one
//! mathematical library the rows agree to the last digit or two. The tolerances
//! are for another library. They were measured by putting an error of up to two
//! units in the last place on every `pow`, `exp`, `log` and trigonometric call
//! of the C++, eight times over, and are a few times what that moved:
//!
//! - the contour by 2e-15, expansion and engine data by 2e-14;
//! - a separation station by 5e-13, at the throat for gamma = 1.02;
//! - an unchoked jet by 1e-11 where the chamber is 0.1 % above ambient, because
//!   1 - r^((gamma - 1) / gamma) cancels.

use super::contour::{BellContour, BellContourParameters, WallPoint};
use super::divergence::{
  conical_divergence_factor, contoured_divergence_factor,
};
use super::performance::{
  characteristic_velocity, mach_number_at_pressure_ratio,
  momentum_thrust_coefficient, specific_impulse, unchoked_mass_flow_fraction,
  unchoked_thrust_coefficient, vacuum_thrust_coefficient, NozzleExpansion,
};
use super::separation::{
  admitted_by_normal_shock, normal_shock_pressure_ratio,
  schmucker_pressure_ratio, separated_thrust_coefficient,
  separation_mach_number, separation_onset_pressure_ratio,
  separation_pressure_ratio, SeparationCriterion,
};
use crate::liquid_engine::flight_engine::{
  chamber_pressure_rate, commanded_chamber_pressure, engine_output,
  FlightEngine, FlightEngineParameters,
};

const PERFORMANCE: &str =
  include_str!("../../../../golden/nozzle_performance.tsv");
const SEPARATION: &str =
  include_str!("../../../../golden/nozzle_separation.tsv");
const CONTOUR: &str = include_str!("../../../../golden/nozzle_contour.tsv");
const ENGINE: &str = include_str!("../../../../golden/nozzle_engine.tsv");
const FLIGHT_ENGINE: &str =
  include_str!("../../../../golden/nozzle_flight_engine.tsv");

const CONTOUR_TOLERANCE: f64 = 1.0e-14;
const EXPANSION_TOLERANCE: f64 = 1.0e-13;
const SEPARATION_TOLERANCE: f64 = 2.0e-12;
const NEARLY_EQUAL_PRESSURES_TOLERANCE: f64 = 5.0e-11;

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

/// The largest relative difference so far. A golden zero must be met exactly.
#[derive(Default)]
struct Worst(f64);

impl Worst
{
  fn check(&mut self, computed: f64, golden: f64, tolerance: f64, context: &str)
  {
    let difference = if golden == 0.0
    {
      assert_eq!(computed, 0.0, "{context}");
      0.0
    }
    else
    {
      (computed / golden - 1.0).abs()
    };
    assert!(
      difference <= tolerance,
      "{context}: rust {computed:e}, c++ {golden:e}, relative {difference:e}"
    );
    self.0 = self.0.max(difference);
  }
}

/// The value of one row, and the tolerance it has to meet.
fn function(name: &str, x: &[f64]) -> (f64, f64)
{
  let expansion =
    || NozzleExpansion::new(x[0], x[1]).expect("an expansion of the table");
  let matched = || {
    NozzleExpansion::matched_to_ambient(x[0], x[1])
      .expect("a matched expansion of the table")
  };
  let law =
    || SeparationCriterion::new(x[0], x[1]).expect("a law of the table");
  let of_the_expansion = |value: f64| (value, EXPANSION_TOLERANCE);
  let of_the_station = |value: f64| (value, SEPARATION_TOLERANCE);
  let of_the_jet = |value: f64| {
    let tolerance = if x[0] > 0.99
    {
      NEARLY_EQUAL_PRESSURES_TOLERANCE
    }
    else
    {
      EXPANSION_TOLERANCE
    };
    (value, tolerance)
  };
  match name
  {
    "mach_number_at_pressure_ratio" =>
      of_the_expansion(mach_number_at_pressure_ratio(x[0], x[1])),
    "matched_expansion_ratio" => of_the_expansion(matched().expansion_ratio()),
    "matched_thrust_coefficient" =>
      of_the_expansion(matched().thrust_coefficient(1.0, x[0])),
    "momentum_thrust_coefficient" =>
      of_the_expansion(momentum_thrust_coefficient(x[0], x[1])),
    "vacuum_thrust_coefficient" =>
      of_the_expansion(vacuum_thrust_coefficient(x[0], x[1])),
    "unchoked_mass_flow_fraction" =>
      of_the_jet(unchoked_mass_flow_fraction(x[0], x[1])),
    "unchoked_thrust_coefficient" =>
      of_the_jet(unchoked_thrust_coefficient(x[0], x[1])),
    "characteristic_velocity" =>
      of_the_expansion(characteristic_velocity(x[0], x[1], x[2])),
    "exit_mach_number" => of_the_expansion(expansion().exit_mach_number()),
    "exit_pressure_ratio" =>
      of_the_expansion(expansion().exit_pressure_ratio()),
    "thrust_coefficient" =>
      of_the_expansion(expansion().thrust_coefficient(x[2], x[3])),
    "efficiency_from_momentum_factor" =>
      of_the_expansion(expansion().efficiency_from_momentum_factor(x[2])),
    "momentum_factor_from_efficiency" =>
      of_the_expansion(expansion().momentum_factor_from_efficiency(x[2])),
    "specific_impulse" => of_the_expansion(specific_impulse(x[0], x[1])),
    "conical_divergence_factor" =>
      of_the_expansion(conical_divergence_factor(x[0])),
    "contoured_divergence_factor" =>
      of_the_expansion(contoured_divergence_factor(x[0], x[1])),
    "schmucker_pressure_ratio" =>
      of_the_expansion(schmucker_pressure_ratio(x[0])),
    "normal_shock_pressure_ratio" =>
      of_the_expansion(normal_shock_pressure_ratio(x[0], x[1])),
    "separation_pressure_ratio" =>
      of_the_expansion(separation_pressure_ratio(&law(), x[2])),
    "separation_onset_pressure_ratio" =>
      of_the_expansion(separation_onset_pressure_ratio(&law(), x[2], x[3])),
    "separation_mach_number" =>
      of_the_station(separation_mach_number(&law(), x[2], x[3])),
    "separated_thrust_coefficient" =>
      of_the_expansion(separated_thrust_coefficient(x[0], x[1], x[2], x[3])),
    "admitted_by_normal_shock" =>
      (f64::from(admitted_by_normal_shock(&law(), x[2])), 0.0),
    other => panic!("no function {other}"),
  }
}

#[test]
fn functions_agree_with_the_cpp_twin()
{
  for (table, count) in [(PERFORMANCE, 457), (SEPARATION, 417)]
  {
    let mut worst = Worst::default();
    let mut checked = 0;
    for fields in rows(table)
    {
      let x = numbers(&fields[1..]);
      let (computed, tolerance) = function(fields[0], &x[..4]);
      worst.check(computed, x[4], tolerance, &fields.join(" "));
      checked += 1;
    }
    assert_eq!(checked, count);
    println!("{checked} rows, worst relative difference {:e}", worst.0);
  }
}

#[test]
fn contours_agree_with_the_cpp_twin()
{
  let mut worst = Worst::default();
  let mut checked = 0;
  for fields in rows(CONTOUR)
  {
    let x = numbers(&fields);
    let contour = BellContour::new(BellContourParameters {
      throat_radius: x[0],
      expansion_ratio: x[1],
      length_fraction: x[2],
      inflection_angle: x[3],
      exit_angle: x[4],
      convergence_angle: x[5],
      upstream_arc_ratio: x[6],
      downstream_arc_ratio: x[7],
    })
    .expect("a bell of the table");
    let upstream = contour.upstream_arc();
    let mut computed = Vec::from(contour.inflection_point());
    computed.extend(contour.control_point());
    computed.extend([
      contour.length(),
      contour.exit_radius(),
      contour.wall_length(),
      contour.surface_area(),
      contour.volume(),
      contour.inscribed_cone_half_angle(),
      contour.divergence_factor(),
      upstream.length(),
      upstream.surface_area(),
      upstream.volume(),
    ]);
    for station in [x[22], x[25], x[28]]
    {
      let WallPoint { radius, slope } =
        contour.wall_point(station).expect("a wall at the station");
      computed.extend([station, radius, slope]);
    }
    assert_eq!(computed.len(), x.len() - 8);
    for (index, (&computed, &golden)) in
      computed.iter().zip(&x[8..]).enumerate()
    {
      let context = format!("bell {checked}, output {index}");
      worst.check(computed, golden, CONTOUR_TOLERANCE, &context);
    }
    checked += 1;
  }
  assert_eq!(checked, 8);
  println!("{checked} rows, worst relative difference {:e}", worst.0);
}

fn engine_of_row(x: &[f64]) -> FlightEngine<f64>
{
  FlightEngine::new(FlightEngineParameters {
    design_chamber_pressure: x[0],
    throat_area: x[1],
    exit_area: x[2],
    characteristic_velocity: x[3],
    heat_capacity_ratio: x[4],
    thrust_coefficient_efficiency: x[5],
    mixture_ratio: x[6],
    minimum_throttle: x[7],
    maximum_throttle: x[8],
    throttle_time_constant: x[9],
    separation_criterion: SeparationCriterion {
      coefficient: x[10],
      mach_exponent: x[11],
    },
  })
  .expect("an engine of the table")
}

#[test]
fn engines_agree_with_the_cpp_twin()
{
  let mut worst = Worst::default();
  let mut checked = 0;
  for fields in rows(ENGINE)
  {
    let x = numbers(&fields);
    let engine = engine_of_row(&x);
    let computed = [
      engine.expansion_ratio,
      engine.exit_mach_number,
      engine.exit_pressure_ratio,
      engine.vacuum_thrust_coefficient,
      engine.momentum_factor,
      engine.critical_pressure_ratio,
      engine.separation_onset_pressure_ratio,
    ];
    assert_eq!(computed.len(), x.len() - 12);
    for (index, (&computed, &golden)) in
      computed.iter().zip(&x[12..]).enumerate()
    {
      let context = format!("engine {checked}, derived field {index}");
      worst.check(computed, golden, EXPANSION_TOLERANCE, &context);
    }
    checked += 1;
  }
  assert_eq!(checked, 7);
  println!("{checked} rows, worst relative difference {:e}", worst.0);
}

#[test]
fn engine_output_agrees_with_the_cpp_twin()
{
  let engines: Vec<FlightEngine<f64>> =
    rows(ENGINE).map(|fields| engine_of_row(&numbers(&fields))).collect();
  let mut worst = Worst::default();
  let mut checked = 0;
  for fields in rows(FLIGHT_ENGINE)
  {
    let x = numbers(&fields);
    let engine = &engines[x[0] as usize];
    let (chamber_pressure, ambient_pressure) = (x[1], x[2]);
    let output = engine_output(engine, chamber_pressure, ambient_pressure);
    let command = commanded_chamber_pressure(
      engine,
      chamber_pressure / engine.design_chamber_pressure,
    );
    let rate = chamber_pressure_rate(engine, chamber_pressure, command);
    let ratio = ambient_pressure / chamber_pressure;
    let tolerance = if ratio > 0.99
    {
      NEARLY_EQUAL_PRESSURES_TOLERANCE
    }
    else
    {
      SEPARATION_TOLERANCE
    };
    let context = fields.join(" ");
    worst.check(output.thrust, x[3], tolerance, &context);
    worst.check(output.mass_flow, x[4], tolerance, &context);
    worst.check(output.exit_pressure, x[5], tolerance, &context);
    assert_eq!(f64::from(output.separated), x[6], "{context}");
    worst.check(command, x[7], EXPANSION_TOLERANCE, &context);
    worst.check(rate, x[8], EXPANSION_TOLERANCE, &context);
    checked += 1;
  }
  assert_eq!(checked, 133);
  println!("{checked} rows, worst relative difference {:e}", worst.0);
}
