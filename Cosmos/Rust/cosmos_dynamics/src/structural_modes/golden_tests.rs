//! Golden vectors from the C++ twin (story 16), emitted by
//! `tools/emit_structural_modes_golden.cpp`. Never regenerate a table to make a
//! comparison pass.
//!
//! The twins blend the station table and add up their matrices in another
//! order, so they agree to rounding and not to the bit. Rounding acts on the
//! matrices like springs to ground (note, section 9.3): on a mesh whose
//! shortest element is d of a beam of length l, an entry of the stiffness is
//! wrong by epsilon EI / d^3 in bending and by epsilon EA / d in a bar, against
//! EI / l^3 and EA / l of the beam itself. [`rounding_in_bending`] and
//! [`rounding_in_bars`] are these ratios. In bending they reach 6e-6, because
//! the first vehicle has a mass as near to a station as the rules of the mesh
//! allow. Changing its inputs in the last digit moves its frequencies as much.

use super::*;

const WALLS: &str =
  include_str!("../../../golden/structural_modes_walls.tsv");
const VEHICLES: &str =
  include_str!("../../../golden/structural_modes_vehicles.tsv");
const FREQUENCIES: &str =
  include_str!("../../../golden/structural_modes_frequencies.tsv");
const SHAPES: &str =
  include_str!("../../../golden/structural_modes_shapes.tsv");
const MATRICES: &str =
  include_str!("../../../golden/structural_modes_matrices.tsv");

const MODES: usize = 3;

/// Closed formulas of a wall and its liquid: a few operations.
const WALL_TOLERANCE: f64 = 8.0 * f64::EPSILON;
/// In units of the rounding of the matrices. Their entries are up to 12 EI /
/// d^3 and 16 EA / 3 d. Shapes, relative to their largest value, mix with their
/// neighbours by the rounding over the relative distance of the squared
/// frequencies, which is a few tenths.
const TOLERANCE: f64 = 30.0;
/// What the eigenvalue method adds: epsilon for each of about 100 values.
const SOLVER: f64 = 100.0 * f64::EPSILON;

/// The largest differences seen, relative to their scale and to the tolerance.
struct Comparison
{
  worst: f64,
  worst_over_tolerance: f64,
}

impl Comparison
{
  fn new() -> Self
  {
    Self { worst: 0.0, worst_over_tolerance: 0.0 }
  }

  /// `tolerance` relative to `scale`.
  fn check(
    &mut self,
    actual: f64,
    expected: f64,
    scale: f64,
    tolerance: f64,
    context: &str)
  {
    let difference = if actual == expected { 0.0 }
      else { (actual - expected).abs() / scale.abs() };
    assert!(
      difference <= tolerance,
      "{context}: {actual:e} against {expected:e}, scale {scale:e}, \
       difference {difference:e}, tolerance {tolerance:e}");
    self.worst = self.worst.max(difference);
    self.worst_over_tolerance =
      self.worst_over_tolerance.max(difference / tolerance);
  }

  fn report(&self, table: &str)
  {
    println!(
      "{table}: worst difference {:e}, {:.3} of the tolerance", self.worst,
      self.worst_over_tolerance);
  }
}

/// The shortest element of a mesh with nodes wanted at `stations`, of which
/// those nearer than `nearest` to their neighbour get none.
fn shortest_element(
  mut stations: Vec<f64>,
  nearest: f64,
  maximum_element_length: f64) -> f64
{
  stations.sort_by(f64::total_cmp);
  stations.windows(2)
    .map(|pair| pair[1] - pair[0])
    .filter(|&distance| distance > nearest)
    .fold(maximum_element_length, |shortest, distance| {
      shortest.min(distance / (distance / maximum_element_length).ceil())
    })
}

fn greatest(values: impl Iterator<Item = f64>) -> f64
{
  values.fold(0.0, f64::max)
}

fn least(values: impl Iterator<Item = f64>) -> f64
{
  values.fold(f64::INFINITY, f64::min)
}

/// Relative size of the rounding errors in the stiffness of a bending mesh with
/// nodes at the masses and the forces.
fn rounding_in_bending(
  beam: &VehicleBeam<f64>,
  load: &AxialLoad<f64>,
  maximum_element_length: f64) -> f64
{
  let mut stations: Vec<f64> =
    beam.stations().iter().map(|row| row.station).collect();
  stations.extend(beam.point_masses().iter().map(|point| point.station));
  stations.extend(load.forces.iter().map(|force| force.station));
  let nearest = 4.0 * f64::EPSILON.powf(0.25) * beam.length();
  let shortest = shortest_element(stations, nearest, maximum_element_length);
  let stiffness =
    || beam.stations().iter().map(|row| row.section.bending_stiffness);
  SOLVER + f64::EPSILON * greatest(stiffness()) / least(stiffness())
    * (beam.length() / shortest).powi(3)
}

/// The same for a bar with `stiffness` in N, springs (N/m) and nodes at the
/// masses and `ends`.
fn rounding_in_bars(
  beam: &VehicleBeam<f64>,
  stiffness: &[f64],
  springs: &[f64],
  ends: Vec<f64>,
  maximum_element_length: f64) -> f64
{
  let mut stations = ends;
  stations.extend(beam.stations().iter().map(|row| row.station));
  stations.extend(beam.point_masses().iter().map(|point| point.station));
  let nearest = f64::EPSILON.sqrt() * beam.length();
  let shortest = shortest_element(stations, nearest, maximum_element_length);
  let greatest_entry = greatest(stiffness.iter().copied()) / shortest
    + greatest(springs.iter().copied());
  SOLVER + f64::EPSILON * greatest_entry * beam.length()
    / least(stiffness.iter().copied())
}

fn rounding_in_axial_motion(
  beam: &VehicleBeam<f64>,
  maximum_element_length: f64) -> f64
{
  let mut stiffness: Vec<f64> =
    beam.stations().iter().map(|row| row.section.axial_stiffness).collect();
  let mut springs = Vec::new();
  let mut ends = Vec::new();
  for column in beam.liquid_columns()
  {
    stiffness.push(column.area * column.effective_bulk_modulus);
    springs.push(column.bottom_stiffness);
    ends.extend([column.bottom_station, column.surface_station()]);
  }
  rounding_in_bars(beam, &stiffness, &springs, ends, maximum_element_length)
}

fn rounding_in_torsion(
  beam: &VehicleBeam<f64>,
  maximum_element_length: f64) -> f64
{
  let stiffness: Vec<f64> =
    beam.stations().iter().map(|row| row.section.torsional_stiffness).collect();
  rounding_in_bars(beam, &stiffness, &[], Vec::new(), maximum_element_length)
}

/// A comment, a header, then one row per case.
fn rows(table: &str) -> impl Iterator<Item = Vec<&str>>
{
  table.lines().skip(2).map(|line| line.split('\t').collect())
}

fn number(cell: &str) -> f64
{
  cell.parse().unwrap()
}

fn numbers(cells: &[&str]) -> Vec<f64>
{
  cells.iter().map(|cell| number(cell)).collect()
}

/// The name of the variant, which is that of the C++ enumerator.
fn name_of(error: StructuralModesError) -> String
{
  let debug = format!("{error:?}");
  debug.split(' ').next().unwrap().to_owned()
}

fn vehicles() -> Vec<(VehicleBeam<f64>, AxialLoad<f64>)>
{
  let mut result = Vec::new();
  let all: Vec<Vec<&str>> = rows(VEHICLES).collect();
  let count: usize = all.last().unwrap()[0].parse().unwrap();
  for vehicle in 0..=count
  {
    let mut stations = Vec::new();
    let mut points = Vec::new();
    let mut columns = Vec::new();
    let mut load = AxialLoad::from_acceleration(f64::NAN);
    for row in all.iter().filter(|row| row[0] == vehicle.to_string())
    {
      let x = numbers(&row[2..]);
      match row[1]
      {
        "station" => stations.push(BeamStation
        {
          station: x[0],
          section: SectionProperties
          {
            bending_stiffness: x[1],
            shear_stiffness: x[2],
            axial_stiffness: x[3],
            torsional_stiffness: x[4],
            mass_per_length: x[5],
            rotary_inertia_per_length: x[6],
          },
        }),
        "point_mass" => points.push(PointMass
        {
          station: x[0],
          mass: x[1],
          transverse_inertia: x[2],
          axial_inertia: x[3],
        }),
        "liquid_column" => columns.push(LiquidColumn
        {
          bottom_station: x[0],
          height: x[1],
          area: x[2],
          density: x[3],
          effective_bulk_modulus: x[4],
          wall_poisson_ratio: x[5],
          bottom_stiffness: x[6],
        }),
        "load" => load.acceleration = x[0],
        "force" =>
          load.forces.push(AxialForce { station: x[0], force: x[1] }),
        other => panic!("no such part: {other}"),
      }
    }
    result.push((VehicleBeam::new(stations, points, columns).unwrap(), load));
  }
  result
}

#[test]
fn walls_and_their_liquid_match_the_reference()
{
  let mut comparison = Comparison::new();
  let mut refused = 0;
  let mut count = 0;
  for row in rows(WALLS)
  {
    let x = numbers(&row[..8]);
    let shell = ThinCircularShell
    {
      radius: x[0],
      thickness: x[1],
      youngs_modulus: x[2],
      poisson_ratio: x[3],
      density: x[4],
    };
    let result = shell.section().and_then(|section| {
      let bottom = shell.hemispherical_bottom_stiffness()?;
      let column = LiquidColumn::around_core(
        &shell, x[5], 2.0, 15.0, x[6], x[7], bottom)?;
      Ok([
        section.bending_stiffness, section.shear_stiffness,
        section.axial_stiffness, section.torsional_stiffness,
        section.mass_per_length, section.rotary_inertia_per_length, bottom,
        column.area, column.effective_bulk_modulus, column.wall_poisson_ratio,
        column.mass(), column.wave_speed()])
    });
    match result
    {
      Ok(values) =>
      {
        assert_eq!(row.len(), 8 + values.len());
        for (i, value) in values.into_iter().enumerate()
        {
          let expected = number(row[8 + i]);
          comparison.check(
            value, expected, expected, WALL_TOLERANCE,
            &format!("{x:?}, column {}", 8 + i));
        }
      }
      Err(error) =>
      {
        assert_eq!(row[8..], [name_of(error)], "{x:?}");
        refused += 1;
      }
    }
    count += 1;
  }
  // Nine walls are thicker than a tenth of their radius. Of the other 27 cases
  // nine have a core that is too large: nu / (1 - core / pi R^2) > 1/2 for the
  // larger core at nu = 0.3 and for both at nu = 0.5.
  assert_eq!((count, refused), (36, 9 + 9));
  comparison.report("walls");
}

/// Values against a table, or the reason why there are none against its first
/// cell.
fn check_or_refuse(
  comparison: &mut Comparison,
  actual: Result<Vec<f64>, StructuralModesError>,
  cells: &[&str],
  rounding: f64,
  context: &str)
{
  match actual
  {
    Ok(values) =>
    {
      assert_eq!(values.len(), cells.len(), "{context}");
      for (value, cell) in values.into_iter().zip(cells)
      {
        let expected = cell.parse()
          .unwrap_or_else(|_| panic!("{context}: {value} against {cell}"));
        comparison.check(
          value, expected, expected, TOLERANCE * rounding, context);
      }
    }
    Err(error) => assert_eq!(name_of(error), cells[0], "{context}"),
  }
}

#[test]
fn frequencies_and_critical_loads_match_the_reference()
{
  let vehicles = vehicles();
  let end = |name: &str| match name
  {
    "Free" => EndCondition::Free,
    "Pinned" => EndCondition::Pinned,
    "Clamped" => EndCondition::Clamped,
    other => panic!("no such end: {other}"),
  };
  let mut comparison = Comparison::new();
  let mut count = 0;
  for row in rows(FREQUENCIES)
  {
    let (beam, load) = &vehicles[row[0].parse::<usize>().unwrap()];
    let model = BeamModel
    {
      theory: match row[1]
      {
        "Timoshenko" => BeamTheory::Timoshenko,
        "EulerBernoulli" => BeamTheory::EulerBernoulli,
        other => panic!("no such theory: {other}"),
      },
      aft_end: end(row[2]),
      fore_end: end(row[3]),
      maximum_element_length: number(row[4]),
    };
    let context = row[..5].join(" ");
    let length = model.maximum_element_length;
    let mut check = |actual, cells: &[&str], rounding: f64, what: &str| {
      check_or_refuse(
        &mut comparison, actual, cells, rounding,
        &format!("{context} {what}"));
    };
    check(
      BendingModes::new(beam, &model, MODES)
        .map(|modes| modes.angular_frequencies().to_vec()),
      &row[5..8],
      rounding_in_bending(beam, &AxialLoad::from_acceleration(0.0), length),
      "bending");
    check(
      AxialModes::new(beam, &model, MODES)
        .map(|modes| modes.angular_frequencies().to_vec()),
      &row[8..11], rounding_in_axial_motion(beam, length), "axial");
    check(
      TorsionalModes::new(beam, &model, MODES)
        .map(|modes| modes.angular_frequencies().to_vec()),
      &row[11..14], rounding_in_torsion(beam, length), "torsion");
    // Infinite if the load never buckles the beam.
    check(
      critical_load_factor(beam, &model, load)
        .map(|factor| vec![factor.unwrap_or(f64::INFINITY)]),
      &row[14..], rounding_in_bending(beam, load, length), "critical load");
    count += 1;
  }
  assert_eq!(count, 7 * vehicles.len());
  comparison.report("frequencies");
}

#[test]
fn shapes_match_the_reference()
{
  let vehicles = vehicles();
  let all: Vec<Vec<&str>> = rows(SHAPES).collect();
  let mut comparison = Comparison::new();
  let mut liquids = 0;
  // One group for each vehicle and mode, over the stations.
  let mut start = 0;
  while start < all.len()
  {
    let head = &all[start];
    let end = start + all[start..].iter()
      .take_while(|row| row[0] == head[0] && row[2] == head[2]).count();
    let group = &all[start..end];
    let (beam, _) = &vehicles[head[0].parse::<usize>().unwrap()];
    let model = BeamModel::in_flight(number(head[1]));
    let mode: usize = head[2].parse().unwrap();
    let bending = BendingModes::new(beam, &model, MODES).unwrap();
    let axial = AxialModes::new(beam, &model, MODES).unwrap();
    let torsion = TorsionalModes::new(beam, &model, MODES).unwrap();
    let length = model.maximum_element_length;
    let in_bending = TOLERANCE
      * rounding_in_bending(beam, &AxialLoad::from_acceleration(0.0), length);
    let in_axial_motion =
      TOLERANCE * rounding_in_axial_motion(beam, length);
    let in_torsion = TOLERANCE * rounding_in_torsion(beam, length);
    let largest = |column: usize| {
      greatest(group.iter().map(|row| number(row[column]).abs()))
    };
    for row in group
    {
      let x = number(row[3]);
      let context = row[..4].join(" ");
      let actual = [
        (bending.displacement(mode, x).unwrap(), in_bending),
        (bending.rotation(mode, x).unwrap(), in_bending),
        (bending.slope(mode, x).unwrap(), in_bending),
        (axial.displacement(mode, x).unwrap(), in_axial_motion),
        (torsion.twist(mode, x).unwrap(), in_torsion),
      ];
      for (i, (value, tolerance)) in actual.into_iter().enumerate()
      {
        comparison.check(
          value, number(row[4 + i]), largest(4 + i), tolerance,
          &format!("{context}, column {}", 4 + i));
      }
      assert_eq!(row.len(), 9 + beam.liquid_columns().len(), "{context}");
      for (column, cell) in row[9..].iter().enumerate()
      {
        match axial.liquid_displacement(mode, column, x)
        {
          Ok(value) =>
          {
            // The wall and the liquid share one normalization.
            let expected = number(cell);
            comparison.check(
              value, expected, largest(7).max(expected.abs()),
              in_axial_motion, &context);
            liquids += 1;
          }
          Err(error) =>
          {
            assert_eq!(error, StructuralModesError::StationOutsideLiquid);
            assert_eq!(*cell, "-", "{context}");
          }
        }
      }
    }
    start = end;
  }
  assert_eq!(all.len(), 13 * 7 * MODES);
  assert!(liquids > 60);
  comparison.report("shapes");
}

#[test]
fn slope_products_and_geometric_stiffness_match_the_reference()
{
  let vehicles = vehicles();
  let mut comparison = Comparison::new();
  let mut count = 0;
  for row in rows(MATRICES)
  {
    let (beam, load) = &vehicles[row[0].parse::<usize>().unwrap()];
    let x = numbers(&row[1..]);
    let modes =
      BendingModes::new(beam, &BeamModel::in_flight(x[0]), MODES).unwrap();
    let columns = beam.liquid_columns().iter()
      .map(|column| LiquidColumn { height: column.height * x[3], ..*column })
      .collect();
    let filled = VehicleBeam::new(
      beam.stations().to_vec(), beam.point_masses().to_vec(), columns)
      .unwrap();
    let tolerance = TOLERANCE
      * rounding_in_bending(beam, &AxialLoad::from_acceleration(0.0), x[0]);
    let products = modes.slope_products(x[1], x[2]).unwrap();
    let softening = modes.geometric_stiffness(&filled, load).unwrap();
    for (matrix, expected) in [products, softening].iter()
      .zip([&x[4..13], &x[13..22]])
    {
      let largest = greatest(expected.iter().map(|entry| entry.abs()));
      for i in 0..MODES
      {
        for j in 0..MODES
        {
          comparison.check(
            matrix.get(i, j), expected[MODES * i + j], largest, tolerance,
            &format!("vehicle {}, level {}, {i} {j}", row[0], x[3]));
        }
      }
    }
    count += 1;
  }
  assert_eq!(count, 2 * vehicles.len());
  comparison.report("matrices");
}
