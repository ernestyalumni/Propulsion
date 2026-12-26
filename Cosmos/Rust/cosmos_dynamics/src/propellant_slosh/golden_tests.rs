//! Golden vectors from the C++ twin (story 16), emitted by
//! `tools/emit_propellant_slosh_golden.cpp`. Never regenerate a table to make a
//! comparison pass.

use super::cylinder::{
  constriction_factor, contained_liquid_inertia,
  frequency_squared_per_acceleration, slosh_mass_submergence, slosh_volume,
  wave_height_per_displacement,
};
use super::damping::{
  laminar_damping_factor, measured_fundamental_damping_factor, ring_damping,
  vertical_flow_decay, viscous_group,
};
use super::*;

const SYSTEM: &str =
  include_str!("../../../golden/propellant_slosh_system.tsv");
const SPRINGS: &str =
  include_str!("../../../golden/propellant_slosh_springs.tsv");
const FUNCTIONS: &str =
  include_str!("../../../golden/propellant_slosh_functions.tsv");

/// Both languages perform the same operations in the same order, so what is left
/// is the last digit or two of tanh, sinh, cosh, exp, sin, asin and pow from two
/// math libraries. Relative to the scale named at each comparison: a quantity
/// itself, or the lengths and the mass whose difference it is.
const TOLERANCE: f64 = 4.0e-15;

fn assert_golden(actual: f64, expected: f64, scale: f64, context: &str)
{
  assert!(
    (actual - expected).abs() <= TOLERANCE * scale.abs(),
    "{context}: {actual:e} against {expected:e}, scale {scale:e}"
  );
}

struct Row<'a>
{
  cells: Vec<&'a str>,
}

impl Row<'_>
{
  fn number(&self, column: usize) -> f64
  {
    self.cells[column].parse().unwrap()
  }

  fn flag(&self, column: usize) -> bool
  {
    match self.cells[column]
    {
      "0" => false,
      "1" => true,
      other => panic!("not a flag: {other}"),
    }
  }

  /// The first eight columns of a table of tanks.
  fn tank_and_liquid(&self) -> (TankGeometry<f64>, LiquidState<f64>)
  {
    let x: Vec<f64> = (0..8).map(|i| self.number(i)).collect();
    let tank = TankGeometry::new(x[0], x[1], x[2], x[3]).unwrap();
    let liquid =
      LiquidState::with_mass(&tank, x[4], x[5], x[6], x[7]).unwrap();
    (tank, liquid)
  }
}

/// A comment, a header, then one row per case.
fn rows(table: &str) -> impl Iterator<Item = Row<'_>>
{
  table.lines().skip(2).map(|line| Row { cells: line.split('\t').collect() })
}

#[test]
fn equivalent_systems_match_the_reference()
{
  let mut count = 0;
  for row in rows(SYSTEM)
  {
    let (tank, liquid) = row.tank_and_liquid();
    let context = row.cells[..9].join(" ");
    let slosh = LateralSlosh::<f64, 3>::evaluate(&tank, &liquid);
    assert_eq!(format!("{:?}", slosh.surface.location), row.cells[8]);
    assert_eq!(slosh.bulkhead_near_surface, row.flag(9), "{context}");
    assert_eq!(slosh.equal_volume_approximation, row.flag(10), "{context}");
    let height = tank.height();
    let mass = liquid.mass;
    let [lower, upper] = slosh.rigid_mass_particle_stations();
    let itself = |column: usize| row.number(column);
    let mut expected = vec![
      (slosh.surface.station, height),
      (slosh.surface.radius, tank.radius),
      (slosh.surface.centroid_station, height),
      (slosh.equivalent_depth, itself(14)),
      (slosh.viscous_group_coefficient, itself(15)),
      (slosh.minimum_axial_acceleration, itself(16)),
      (slosh.rigid_mass, mass),
      (slosh.rigid_mass_station, height),
      (slosh.rigid_mass_inertia, mass * height * height),
      (lower, height),
      (upper, height),
    ];
    for (n, mode) in slosh.modes.iter().enumerate()
    {
      let column = 22 + 5 * n;
      expected.extend([
        (mode.mass, itself(column)),
        (mode.station, height),
        (mode.frequency_squared_per_acceleration, itself(column + 2)),
        (mode.wave_height_per_displacement, itself(column + 3)),
        (mode.viscous_damping_factor, itself(column + 4)),
      ]);
      assert_eq!(mode.baffle_damping_ratio, 0.0);
    }
    assert_eq!(row.cells.len(), 11 + expected.len());
    for (i, (value, scale)) in expected.into_iter().enumerate()
    {
      let column = 11 + i;
      assert_golden(
        value,
        row.number(column),
        scale,
        &format!("{context}, column {column}"),
      );
    }
    count += 1;
  }
  assert_eq!(count, 72);
}

#[test]
fn springs_and_reasons_match_the_reference()
{
  let mut count = 0;
  for row in rows(SPRINGS)
  {
    let (tank, liquid) = row.tank_and_liquid();
    let context = row.cells[..11].join(" ");
    let mut slosh = LateralSlosh::<f64, 3>::evaluate(&tank, &liquid);
    let ring =
      RingBaffle::new(&tank, row.number(10), row.number(11)).unwrap();
    let baffle = slosh.ring_baffle_damping(&[ring], row.number(12));
    let ratio = row.number(13);
    assert_golden(baffle.damping_ratio, ratio, ratio, &context);
    assert_eq!(baffle.within_tested_range, row.flag(14), "{context}");
    slosh.modes[0].baffle_damping_ratio = baffle.damping_ratio;
    match slosh.springs(row.number(8), row.number(9))
    {
      Err(reason) => assert_eq!(format!("{reason:?}"), row.cells[15]),
      Ok(springs) =>
      {
        assert_eq!(row.cells[15], "Linear", "{context}");
        for (n, spring) in springs.iter().enumerate()
        {
          let values = [
            spring.natural_frequency,
            spring.damping_ratio,
            spring.stiffness,
            spring.damping,
          ];
          for (i, value) in values.into_iter().enumerate()
          {
            let expected = row.number(16 + 4 * n + i);
            assert_golden(value, expected, expected, &context);
          }
        }
      }
    }
    count += 1;
  }
  assert_eq!(count, 360);
}

#[test]
fn free_functions_match_the_reference()
{
  let mut count = 0;
  for row in rows(FUNCTIONS)
  {
    let x: Vec<f64> = (1..6).map(|i| row.number(i)).collect();
    let context = row.cells.join(" ");
    let (expected, tested) = (row.number(6), row.flag(7));
    let value = match row.cells[0]
    {
      "root" => LATERAL_MODE_ROOTS[x[0] as usize],
      "lambda" => frequency_squared_per_acceleration(x[0], x[1], x[2]),
      "volume" => slosh_volume(x[0], x[1], x[2]),
      "submergence" => slosh_mass_submergence(x[0], x[1], x[2]),
      "wave" => wave_height_per_displacement(x[0], x[1], x[2]),
      "laminar" => laminar_damping_factor(x[0], x[1]),
      "constriction" => constriction_factor(x[0] as usize, x[1]),
      "inertia" => contained_liquid_inertia(x[0], x[1]),
      "measured" => measured_fundamental_damping_factor(x[0]),
      "group" => viscous_group(x[0], x[1], x[2]),
      "decay" => vertical_flow_decay(x[0], x[1], x[2]),
      "ring" =>
      {
        let estimate = ring_damping(x[0], x[1], x[2], x[3], x[4]);
        assert_eq!(estimate.within_tested_range, tested, "{context}");
        estimate.damping_ratio
      }
      other => panic!("unknown function {other}"),
    };
    // The inertia is a difference of squares of the lengths.
    let scale = if row.cells[0] == "inertia"
    {
      x[0] * x[0] + x[1] * x[1]
    }
    else
    {
      expected
    };
    assert_golden(value, expected, scale, &context);
    count += 1;
  }
  assert_eq!(count, 303);
}
