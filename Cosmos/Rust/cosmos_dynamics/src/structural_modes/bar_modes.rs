//! Axial and torsional modes of the vehicle (note, sections 4, 5 and 6).
//!
//! C++ twin: `Dynamics/StructuralModes/BarModes.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::dense_matrix::DenseMatrix;

use super::bending_modes::{BeamModel, EndCondition};
use super::elastic_modes::{lowest_elastic_modes, RigidMotion};
use super::liquid_column::LiquidColumn;
use super::mesh::Mesh;
use super::vehicle_beam::{SectionProperties, VehicleBeam};
use super::StructuralModesError;

/// `N` of equation (35), quadratic between the ends and the middle.
fn values_at<T: RealField>(xi: T) -> [T; 3]
{
  let one = T::one();
  let two = T::from_f64(2.0);
  let four = T::from_f64(4.0);
  [
    (one - xi) * (one - two * xi),
    four * xi * (one - xi),
    xi * (two * xi - one),
  ]
}

/// `N'` of equation (35), 1/m.
fn derivatives_at<T: RealField>(xi: T, length: T) -> [T; 3]
{
  let one = T::one();
  let three = T::from_f64(3.0);
  let four = T::from_f64(4.0);
  let eight = T::from_f64(8.0);
  [
    (four * xi - three) / length,
    (four - eight * xi) / length,
    (four * xi - one) / length,
  ]
}

/// The shortest element of a bar: ends of liquid closer than this, m, are one
/// node.
fn one_node<T: RealField>(beam: &VehicleBeam<T>) -> T
{
  T::machine_epsilon().square_root() * beam.length()
}

/// Three consecutive values of a field that starts at `first`.
fn places(first: usize, element: usize) -> [usize; 3]
{
  let aft = first + 2 * element;
  [aft, aft + 1, aft + 2]
}

/// Adds `factor row^T row`.
fn add<T: RealField, const COUNT: usize>(
  matrix: &mut DenseMatrix<T>,
  place: &[usize; COUNT],
  factor: T,
  row: &[T; COUNT])
{
  for i in 0..COUNT
  {
    for j in 0..COUNT
    {
      matrix.add_to(place[i], place[j], factor * (row[i] * row[j]));
    }
  }
}

/// Stiffness and mass of the wall alone, in the first rows of matrices of
/// `size` rows.
fn wall_matrices<T: RealField>(
  mesh: &Mesh<T>,
  beam: &VehicleBeam<T>,
  size: usize,
  stiffness_of: fn(&SectionProperties<T>) -> T,
  inertia_of: fn(&SectionProperties<T>) -> T)
  -> (DenseMatrix<T>, DenseMatrix<T>)
{
  let mut stiffness = DenseMatrix::zeros(size, size);
  let mut mass = DenseMatrix::zeros(size, size);
  mesh.visit(beam.aft_station(), beam.fore_station(), &[], |point| {
    let element = &mesh.elements[point.element];
    let section = element.section(point.xi);
    let place = places(0, point.element);
    add(&mut stiffness, &place, point.weight * stiffness_of(&section),
      &derivatives_at(point.xi, element.length));
    add(&mut mass, &place, point.weight * inertia_of(&section),
      &values_at(point.xi));
  });
  (stiffness, mass)
}

/// The end values that the supports hold.
fn held_ends<T: RealField>(
  model: &BeamModel<T>,
  last_value: usize,
  holds: fn(EndCondition) -> bool) -> Vec<usize>
{
  let mut held = Vec::new();
  if holds(model.aft_end)
  {
    held.push(0);
  }
  if holds(model.fore_end)
  {
    held.push(last_value);
  }
  held
}

/// The uniform motion, if nothing holds it.
fn uniform_motion<T: RealField>(size: usize, held: &[usize])
  -> Vec<RigidMotion<T>>
{
  if held.is_empty()
  {
    vec![RigidMotion { values: vec![T::one(); size], suppressed: 0 }]
  }
  else
  {
    Vec::new()
  }
}

fn interpolate<T: RealField>(shape: &[T], place: &[usize; 3], xi: T) -> T
{
  values_at(xi).iter().zip(place)
    .fold(T::zero(), |sum, (&weight, &i)| sum + weight * shape[i])
}

/// The elements that a column of liquid fills.
#[derive(Clone, Copy, Debug, PartialEq)]
struct FilledElements
{
  first: usize,
  /// One past the last.
  end: usize,
  /// Place of the liquid's lowest value.
  first_value: usize,
}

/// The lowest elastic axial modes: the wall and every column of liquid move
/// together, each with its own displacement.
///
/// The frequencies belong to one filling of the tanks. Unlike those in bending
/// the stiffness changes as a tank drains.
#[derive(Clone, Debug, PartialEq)]
pub struct AxialModes<T: RealField>
{
  mesh: Mesh<T>,
  liquid_columns: Vec<LiquidColumn<T>>,
  /// Of every column, or none if no mode was wanted.
  filled_elements: Vec<FilledElements>,
  angular_frequencies: Vec<T>,
  shapes: Vec<Vec<T>>,
}

impl<T: RealField> AxialModes<T>
{
  /// The `count` lowest modes that strain the wall or the liquid. An end that
  /// is pinned or clamped does not move along the axis.
  pub fn new(
    beam: &VehicleBeam<T>,
    model: &BeamModel<T>,
    count: usize) -> Result<Self, StructuralModesError>
  {
    let mut nodes: Vec<T> =
      beam.point_masses().iter().map(|point| point.station).collect();
    for column in beam.liquid_columns()
    {
      nodes.extend([column.bottom_station, column.surface_station()]);
    }
    let mesh = Mesh::new(
      beam, model.maximum_element_length, nodes, one_node(beam))?;
    if count == 0
    {
      // A nearly empty tank does not stand in the way of a basis without axial
      // modes.
      return Ok(Self
      {
        mesh,
        liquid_columns: beam.liquid_columns().to_vec(),
        filled_elements: Vec::new(),
        angular_frequencies: Vec::new(),
        shapes: Vec::new(),
      });
    }
    let last_wall_value = 2 * mesh.elements.len();
    let mut size = last_wall_value + 1;
    let mut columns = Vec::new();
    for (index, column) in beam.liquid_columns().iter().enumerate()
    {
      let first = mesh.nearest_node(column.bottom_station);
      let end = mesh.nearest_node(column.surface_station());
      if first == end
      {
        return Err(StructuralModesError::LiquidColumnTooShort { index });
      }
      columns.push(FilledElements
      {
        first,
        end,
        first_value: size,
      });
      size += 2 * (end - first) + 1;
    }

    let (mut stiffness, mut mass) = wall_matrices(
      &mesh, beam, size,
      |section| section.axial_stiffness, |section| section.mass_per_length);
    for point in beam.point_masses()
    {
      let place = 2 * mesh.nearest_node(point.station);
      mass.add_to(place, place, point.mass);
    }
    for (column, filled) in beam.liquid_columns().iter().zip(&columns)
    {
      add(&mut stiffness, &[2 * filled.first, filled.first_value],
        column.bottom_stiffness, &[-T::one(), T::one()]);
      let coupling = -(T::from_f64(2.0) * column.wall_poisson_ratio);
      let modulus = column.area * column.effective_bulk_modulus;
      let end_of_column = if filled.end == mesh.elements.len()
        { beam.fore_station() } else { mesh.elements[filled.end].aft };
      let start_of_column = mesh.elements[filled.first].aft;
      mesh.visit(start_of_column, end_of_column, &[], |point| {
        let length = mesh.elements[point.element].length;
        let wall = places(0, point.element);
        let liquid =
          places(filled.first_value, point.element - filled.first);
        let n = derivatives_at(point.xi, length);
        add(
          &mut stiffness,
          &[wall[0], wall[1], wall[2], liquid[0], liquid[1], liquid[2]],
          point.weight * modulus,
          &[
            coupling * n[0], coupling * n[1], coupling * n[2],
            n[0], n[1], n[2],
          ]);
        add(&mut mass, &liquid, point.weight * column.mass_per_length(),
          &values_at(point.xi));
      });
    }

    let held =
      held_ends(model, last_wall_value, |end| end != EndCondition::Free);
    let modes = lowest_elastic_modes(
      &stiffness, &mass, &held, uniform_motion(size, &held), count)?;
    Ok(Self
    {
      mesh,
      liquid_columns: beam.liquid_columns().to_vec(),
      filled_elements: columns,
      angular_frequencies: modes.angular_frequencies,
      shapes: modes.shapes,
    })
  }

  /// rad/s, ascending.
  pub fn angular_frequencies(&self) -> &[T]
  {
    &self.angular_frequencies
  }

  /// Displacement of the wall toward the nose, 1/sqrt(kg), at `station` in m.
  pub fn displacement(&self, mode: usize, station: T)
    -> Result<T, StructuralModesError>
  {
    let shape = self.shapes.get(mode)
      .ok_or(StructuralModesError::ModeOutOfRange)?;
    let (element, xi) = self.mesh.locate(station)?;
    Ok(interpolate(shape, &places(0, element), xi))
  }

  /// Displacement toward the nose, 1/sqrt(kg), of the liquid of column `column`
  /// that rests at `station` (m), averaged over the section.
  pub fn liquid_displacement(&self, mode: usize, column: usize, station: T)
    -> Result<T, StructuralModesError>
  {
    let shape = self.shapes.get(mode)
      .ok_or(StructuralModesError::ModeOutOfRange)?;
    self.check_liquid_station(column, station)?;
    let filled = &self.filled_elements[column];
    let (element, _) = self.mesh.locate(station)?;
    let element = element.max(filled.first).min(filled.end - 1);
    let xi = self.mesh.elements[element].local(station);
    let place = places(filled.first_value, element - filled.first);
    Ok(interpolate(shape, &place, xi))
  }

  /// Refuses a column that does not exist and a `station` (m) outside its
  /// liquid, also when no axial mode was wanted.
  pub(super) fn check_liquid_station(&self, column: usize, station: T)
    -> Result<(), StructuralModesError>
  {
    let liquid = self.liquid_columns.get(column)
      .ok_or(StructuralModesError::LiquidColumnOutOfRange)?;
    if !(station >= liquid.bottom_station
      && station <= liquid.surface_station())
    {
      return Err(StructuralModesError::StationOutsideLiquid);
    }
    Ok(())
  }
}

/// The lowest elastic modes in torsion. Liquid does not turn with its tank.
#[derive(Clone, Debug, PartialEq)]
pub struct TorsionalModes<T: RealField>
{
  mesh: Mesh<T>,
  angular_frequencies: Vec<T>,
  shapes: Vec<Vec<T>>,
}

impl<T: RealField> TorsionalModes<T>
{
  /// The `count` lowest modes that twist the wall. Only a clamped end does not
  /// turn.
  pub fn new(
    beam: &VehicleBeam<T>,
    model: &BeamModel<T>,
    count: usize) -> Result<Self, StructuralModesError>
  {
    let nodes = beam.point_masses().iter().map(|point| point.station).collect();
    let mesh = Mesh::new(
      beam, model.maximum_element_length, nodes, one_node(beam))?;
    let last_value = 2 * mesh.elements.len();
    let size = last_value + 1;
    let (stiffness, mut inertia) = wall_matrices(
      &mesh, beam, size,
      |section| section.torsional_stiffness,
      |section| T::from_f64(2.0) * section.rotary_inertia_per_length);
    for point in beam.point_masses()
    {
      let place = 2 * mesh.nearest_node(point.station);
      inertia.add_to(place, place, point.axial_inertia);
    }
    let held =
      held_ends(model, last_value, |end| end == EndCondition::Clamped);
    let modes = lowest_elastic_modes(
      &stiffness, &inertia, &held, uniform_motion(size, &held), count)?;
    Ok(Self
    {
      mesh,
      angular_frequencies: modes.angular_frequencies,
      shapes: modes.shapes,
    })
  }

  /// rad/s, ascending.
  pub fn angular_frequencies(&self) -> &[T]
  {
    &self.angular_frequencies
  }

  /// Rotation of the section about the axis, 1/(m sqrt(kg)), at `station` in m.
  pub fn twist(&self, mode: usize, station: T)
    -> Result<T, StructuralModesError>
  {
    let shape = self.shapes.get(mode)
      .ok_or(StructuralModesError::ModeOutOfRange)?;
    let (element, xi) = self.mesh.locate(station)?;
    Ok(interpolate(shape, &places(0, element), xi))
  }
}
