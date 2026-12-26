//! Golden vectors from the C++ twin (story 16), emitted by
//! `tools/emit_aerodynamics_golden.cpp`. Every row holds all its inputs. Never
//! regenerate a table to make a comparison pass.
//!
//! # Tolerances
//!
//! The C++ was written from the derivation note before this code was read, so
//! some sums are formed in another order, and `erf`, `log10` and the powers
//! come from other algorithms. A load is compared as a vector, relative to its
//! own size: a small component has the round-off of the large one. What
//! enlarges the rounding of a few units, 1e-15, is a difference of nearly equal
//! numbers: the edge of the shadow, `b - c`; the pressure near ambient, `P(S)`
//! at a small speed ratio; the sum over hundreds of triangles. `TOLERANCE`
//! allows a factor of some hundred for them. On the machine that made the
//! tables (macOS, Apple silicon) the worst difference is 2.6e-14, in `strips`.

use cosmos_atmosphere::planetary_atmosphere::AtmosphereState;
use cosmos_numerical::linear_algebra::fixed_size::{norm, Vector3};

use crate::axial_force::{
  leading_face_pressure_coefficient, skin_friction_coefficient,
  windward_slope_pressure_coefficient, EngineExhaust};
use crate::blending::{logarithmic_smooth_step, smooth_step};
use crate::body_loads::BodyAerodynamics;
use crate::coefficients::AerodynamicCoefficients;
use crate::compressible_flow::{
  stagnation_pressure_coefficient, vacuum_pressure_coefficient};
use crate::environment::AerodynamicEnvironment;
use crate::error_function::error_function;
use crate::flap::{plate_normal_force_coefficient, FlapSurface};
use crate::free_molecular::bridging_weights;
use crate::grid_fin::GridFin;
use crate::newtonian::circumference_integrals;
use crate::newtonian_panels::{
  newtonian_surface_load, triangulate_body_of_revolution, triangulate_plate};
use crate::slender_body::ward_factor;
use crate::stagnation_heating::StagnationPoint;
use crate::strip::{AerodynamicStrip, EndFace, Facing, LocalFlow};

const TOLERANCE: f64 = 2.0e-13;

macro_rules! table
{
  ($name:literal) => {
    include_str!(concat!("../../golden/aerodynamics_", $name, ".tsv"))
  };
}

/// The lines after the comments and the column names.
fn lines(table: &'static str) -> impl Iterator<Item = &'static str>
{
  table.lines().filter(|line| !line.starts_with('#')).skip(1)
}

fn numbers(text: &str) -> Vec<f64>
{
  text.split('\t').map(|cell| cell.parse().expect("a number")).collect()
}

/// Takes the numbers of a row one after another.
struct Row(std::vec::IntoIter<f64>);

impl Row
{
  fn new(line: &str) -> Self { Self(numbers(line).into_iter()) }

  fn next(&mut self) -> f64 { self.0.next().expect("another column") }

  fn vector(&mut self) -> Vector3<f64>
  {
    [self.next(), self.next(), self.next()]
  }

  fn environment(&mut self) -> AerodynamicEnvironment<f64>
  {
    let air = AtmosphereState {
      temperature: self.next(),
      pressure: self.next(),
      density: self.next(),
      molar_mass: self.next(),
      heat_capacity_ratio: self.next(),
      speed_of_sound: self.next(),
      dynamic_viscosity: self.next(),
      mean_free_path: self.next(),
    };
    AerodynamicEnvironment::new(air, self.next()).unwrap()
  }

  fn finish(mut self) { assert_eq!(self.0.next(), None, "a column is left"); }
}

/// The largest difference so far, over the size of the compared quantity.
#[derive(Default)]
struct Comparison
{
  worst: f64,
  rows: usize,
}

impl Comparison
{
  fn quantity(&mut self, computed: &[f64], expected: &[f64])
  {
    assert_eq!(computed.len(), expected.len());
    let size = expected.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
    for (a, b) in computed.iter().zip(expected)
    {
      let difference = (a - b).abs();
      assert!(difference.is_finite(), "{computed:?} against {expected:?}");
      if difference > 0.0
      {
        self.worst = self.worst.max(difference / size);
      }
    }
  }

  fn finish(&self, name: &str, rows: usize)
  {
    println!("{name}: {} rows, worst difference {:e}", self.rows, self.worst);
    assert_eq!(self.rows, rows, "{name}");
    assert!(self.worst <= TOLERANCE, "{name}: {:e}", self.worst);
  }
}

fn body(diameter: f64, length: f64) -> BodyAerodynamics<f64>
{
  BodyAerodynamics::new(
    diameter, length, AerodynamicCoefficients::published()).unwrap()
}

#[test]
fn coefficients_agree_with_cpp()
{
  let c = AerodynamicCoefficients::<f64>::published();
  let mut comparison = Comparison::default();
  for line in lines(table!("coefficients"))
  {
    let row = numbers(line);
    let x = row[0];
    let values = [
      c.subcritical_crossflow_drag.value(x),
      c.supercritical_crossflow_drag.value(x),
      c.low_speed_end_factor.value(x.ln()),
      c.end_effect_share.value(x),
      c.crossflow_axial_pressure.value(x),
      c.base_suction.value(x),
      c.engine_on_base_ratio.value(x),
      c.retained_face_share.value(x),
      c.plate_level.value(x),
      c.grid_fin_axial.value(x),
      c.crossflow_drag(x, 2.0e5 * x.exp()),
      c.end_factor(x, 0.62),
      c.grid_fin_normal_slope,
    ];
    assert_eq!(values.len(), row.len() - 1);
    for (value, expected) in values.iter().zip(&row[1..])
    {
      // a table may pass through zero: the size of a coefficient is one
      comparison.quantity(&[*value, 1.0], &[*expected, 1.0]);
    }
    comparison.rows += 1;
  }
  comparison.finish("coefficients", 221);
}

#[test]
fn functions_agree_with_cpp()
{
  let mut comparison = Comparison::default();
  for line in lines(table!("functions"))
  {
    let (name, rest) = line.split_once('\t').unwrap();
    let row = numbers(rest);
    let count = row[0] as usize;
    let (x, expected) = row[1..].split_at(count);
    let computed = match name
    {
      "smooth_step" => vec![smooth_step(x[0], x[1], x[2])],
      "logarithmic_smooth_step" =>
        vec![logarithmic_smooth_step(x[0], x[1], x[2])],
      "stagnation_pressure_coefficient" =>
        vec![stagnation_pressure_coefficient(x[0], x[1])],
      "vacuum_pressure_coefficient" =>
        vec![vacuum_pressure_coefficient(x[0], x[1])],
      "windward_slope_pressure_coefficient" =>
        vec![windward_slope_pressure_coefficient(x[0], x[1], x[2])],
      "leading_face_pressure_coefficient" =>
        vec![leading_face_pressure_coefficient(x[0], x[1], x[2])],
      "plate_normal_force_coefficient" =>
        vec![plate_normal_force_coefficient(x[0], x[1], x[2], x[3])],
      "skin_friction_coefficient" =>
        vec![skin_friction_coefficient(x[0], x[1], x[2], x[3])],
      "ward_factor" => vec![ward_factor(x[0], x[1])],
      "circumference_integrals" =>
      {
        let integrals = circumference_integrals(x[0], x[1]);
        vec![integrals.plain, integrals.cosine_per_crossflow]
      }
      "bridging_weights" =>
      {
        let weights = bridging_weights(x[0]);
        vec![weights.axial, weights.normal]
      }
      "error_function" => vec![error_function(x[0])],
      _ => panic!("{name} is not compared"),
    };
    comparison.quantity(&computed, expected);
    comparison.rows += 1;
  }
  comparison.finish("functions", 2 * 20 + 10 * 48);
}

#[test]
fn strips_agree_with_cpp()
{
  let mut comparison = Comparison::default();
  for line in lines(table!("strips"))
  {
    let mut row = Row::new(line);
    let body = body(row.next(), row.next());
    let strip = AerodynamicStrip::between(
      row.next(), row.next(), row.next(), row.next()).unwrap();
    let flow = LocalFlow {
      velocity: row.vector(),
      velocity_gradient: [0.0, row.next(), row.next()],
    };
    let load = body.strip_load(&strip, &flow, &row.environment());
    comparison.quantity(&load.force, &row.vector());
    comparison.quantity(&load.moment, &row.vector());
    comparison.rows += 1;
    row.finish();
  }
  comparison.finish("strips", 240);
}

#[test]
fn faces_agree_with_cpp()
{
  let mut comparison = Comparison::default();
  for line in lines(table!("faces"))
  {
    let mut row = Row::new(line);
    let body = body(row.next(), row.next());
    let radius = row.next();
    let facing =
      if row.next() > 0.0 { Facing::Forward } else { Facing::Aft };
    let face = EndFace::new(0.0, radius, facing).unwrap();
    let exhaust = EngineExhaust::new(row.next(), row.next()).unwrap();
    let velocity = row.vector();
    let load =
      body.end_face_load(&face, &velocity, &exhaust, &row.environment());
    comparison.quantity(&load.force, &row.vector());
    assert_eq!(load.moment, [0.0; 3]);
    comparison.rows += 1;
    row.finish();
  }
  comparison.finish("faces", 180);
}

#[test]
fn flaps_agree_with_cpp()
{
  let mut comparison = Comparison::default();
  for line in lines(table!("flaps"))
  {
    let mut row = Row::new(line);
    let diameter = row.next();
    let body = body(diameter, 5.0 * diameter);
    let flap = FlapSurface::new(
      row.next(), row.next(), row.next(), row.next(), row.vector(),
      row.vector(), row.vector()).unwrap();
    let (deflection, velocity) = (row.next(), row.vector());
    let result =
      body.flap_load(&flap, deflection, &velocity, &row.environment());
    comparison.quantity(&result.load.force, &row.vector());
    let moment = row.vector();
    comparison.quantity(&result.load.moment, &moment);
    // the part about the hinge has the round-off of the whole moment
    let size = norm(&moment);
    comparison.quantity(&[result.hinge_moment, size], &[row.next(), size]);
    comparison.rows += 1;
    row.finish();
  }
  comparison.finish("flaps", 180);
}

#[test]
fn grid_fins_agree_with_cpp()
{
  let body = body(9.0, 70.0);
  let mut comparison = Comparison::default();
  for line in lines(table!("grid_fins"))
  {
    let mut row = Row::new(line);
    let area = row.next();
    let fin = GridFin::new(
      area, [60.0, 0.0, 0.0], [0.0, row.next(), row.next()]).unwrap();
    let (deflection, velocity) = (row.next(), row.vector());
    let force =
      body.grid_fin_force(&fin, deflection, &velocity, &row.environment());
    comparison.quantity(&force, &row.vector());
    comparison.rows += 1;
    row.finish();
  }
  comparison.finish("grid fins", 120);
}

#[test]
fn panels_agree_with_cpp()
{
  let mut comparison = Comparison::default();
  for line in lines(table!("panels"))
  {
    let mut row = Row::new(line);
    let plate = row.next() > 0.0;
    let (first, second) = (row.next() as usize, row.next() as usize);
    let (a, b, c) = (row.vector(), row.vector(), row.vector());
    let triangles = if plate
    {
      triangulate_plate(
        &a, &[b[0], b[1], -b[2]], &[-c[0], c[1], c[2]], first, second)
    }
    else
    {
      triangulate_body_of_revolution(
        &[a[0], a[2], b[1]], &[a[1], b[0], b[2]], first)
    }
    .unwrap();
    let velocity = row.vector();
    let load =
      newtonian_surface_load(&triangles, &velocity, row.next(), row.next());
    assert_eq!(triangles.len(), row.next() as usize);
    comparison.quantity(&load.force, &row.vector());
    comparison.quantity(&load.moment, &row.vector());
    comparison.rows += 1;
    row.finish();
  }
  comparison.finish("panels", 48);
}

#[test]
fn heating_agrees_with_cpp()
{
  let mut comparison = Comparison::default();
  for line in lines(table!("heating"))
  {
    let mut row = Row::new(line);
    let nose =
      StagnationPoint::new(row.next(), row.next(), row.next()).unwrap();
    let airspeed = row.next();
    let around = row.environment();
    let air = &around.atmosphere;
    // the flux may pass through zero: its size is the heat that arrives at a
    // wall of no temperature
    let size = nose.heat_flux(air, airspeed, 0.0);
    comparison.quantity(
      &[nose.heat_flux(air, airspeed, around.wall_temperature), size],
      &[row.next(), size]);
    comparison.quantity(
      &[nose.equilibrium_wall_temperature(air, airspeed)], &[row.next()]);
    comparison.rows += 1;
    row.finish();
  }
  comparison.finish("heating", 120);
}
