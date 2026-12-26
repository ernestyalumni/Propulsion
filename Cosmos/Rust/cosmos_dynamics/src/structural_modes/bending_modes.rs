//! Lateral modes of the vehicle (note, sections 3, 6 and 7).
//!
//! C++ twin: `Dynamics/StructuralModes/BendingModes.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::dense_matrix::DenseMatrix;

use super::axial_load::AxialLoad;
use super::bending_element::{BendingShape, ELEMENT_VALUES, NODAL_VALUES};
use super::elastic_modes::{lowest_elastic_modes, RigidMotion};
use super::mesh::{ascending, Mesh};
use super::vehicle_beam::VehicleBeam;
use super::StructuralModesError;

/// A mass or a force nearer to a station than this many times
/// `epsilon^(1/4)` lengths of the beam gets no node of its own. Rounding in the
/// short element would cost more than equation (22a) of the note, section 9.1.
const NEAREST_NODE: f64 = 4.0;

/// How a section moves when the axis bends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BeamTheory
{
  /// Sections stay normal to the axis. The rotary inertia is kept.
  EulerBernoulli,
  /// Sections also shear. In the stack of the note's section 13 this lowers the
  /// first three frequencies by 2.5, 8 and 15 percent.
  Timoshenko,
}

/// What holds an end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndCondition
{
  /// No force and no moment.
  Free,
  /// No displacement, sideways or along the axis; the section may turn and
  /// twist.
  Pinned,
  /// Neither displacement nor rotation nor twist.
  Clamped,
}

/// How a beam is held and how finely it is cut.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BeamModel<T: RealField>
{
  pub theory: BeamTheory,
  pub aft_end: EndCondition,
  pub fore_end: EndCondition,
  /// m. The relative error of a frequency is about `(k l)^4 / 1440` for a wave
  /// number `k` and elements of length `l`, equation (22).
  pub maximum_element_length: T,
}

impl<T: RealField> BeamModel<T>
{
  /// Both ends free, with shear.
  pub fn in_flight(maximum_element_length: T) -> Self
  {
    Self
    {
      theory: BeamTheory::Timoshenko,
      aft_end: EndCondition::Free,
      fore_end: EndCondition::Free,
      maximum_element_length,
    }
  }
}

/// Where the values of an element stand in the vector of all values, and how
/// many the element has. Each node carries `v` and `psi`; with shear the two
/// internal values of an element follow its aft node.
fn places(theory: BeamTheory, element: usize)
  -> ([usize; ELEMENT_VALUES], usize)
{
  let block = values_per_element(theory);
  let (aft, fore) = (block * element, block * (element + 1));
  let count = match theory
  {
    BeamTheory::EulerBernoulli => NODAL_VALUES,
    BeamTheory::Timoshenko => ELEMENT_VALUES,
  };
  ([aft, aft + 1, fore, fore + 1, aft + 2, aft + 3], count)
}

fn values_per_element(theory: BeamTheory) -> usize
{
  match theory
  {
    BeamTheory::EulerBernoulli => 2,
    BeamTheory::Timoshenko => 4,
  }
}

/// The assembled matrices of a beam and what holds it.
pub(super) struct BendingSystem<T: RealField>
{
  mesh: Mesh<T>,
  theory: BeamTheory,
  /// Values that the supports hold at zero.
  pub supported: Vec<usize>,
  /// The value to suppress for the rigid translation, if there is one.
  pub translation: Option<usize>,
  pub rotation: Option<RigidMotion<T>>,
}

impl<T: RealField> BendingSystem<T>
{
  /// The point masses get nodes, and so do `forces`, the stations (m) of axial
  /// forces: the shear strain jumps there.
  pub fn new(
    beam: &VehicleBeam<T>,
    model: &BeamModel<T>,
    forces: impl Iterator<Item = T>) -> Result<Self, StructuralModesError>
  {
    use EndCondition::{Clamped, Free, Pinned};

    let nearest = T::from_f64(NEAREST_NODE)
      * T::machine_epsilon().square_root().square_root() * beam.length();
    let mesh = Mesh::new(
      beam,
      model.maximum_element_length,
      beam.point_masses().iter().map(|point| point.station).chain(forces)
        .collect(),
      nearest)?;
    let block = values_per_element(model.theory);
    let last = block * mesh.elements.len();
    let mut supported = Vec::new();
    for (end, node) in [(model.aft_end, 0), (model.fore_end, last)]
    {
      match end
      {
        Free => {}
        Pinned => supported.push(node),
        Clamped => supported.extend([node, node + 1]),
      }
    }
    let translation = match (model.aft_end, model.fore_end)
    {
      (Free, Free) => Some(0),
      _ => None,
    };
    let pivot = match (model.aft_end, model.fore_end)
    {
      (Free, Free) | (Pinned, Free) => Some((beam.aft_station(), 1)),
      (Free, Pinned) => Some((beam.fore_station(), last + 1)),
      _ => None,
    };
    let rotation = pivot.map(|(centre, suppressed)| {
      let mut values = vec![T::zero(); last + 2];
      for node in 0..=mesh.elements.len()
      {
        let station = if node == mesh.elements.len() { beam.fore_station() }
          else { mesh.elements[node].aft };
        values[block * node] = station - centre;
        values[block * node + 1] = T::one();
      }
      RigidMotion { values, suppressed }
    });
    Ok(Self { mesh, theory: model.theory, supported, translation, rotation })
  }

  fn size(&self) -> usize
  {
    values_per_element(self.theory) * self.mesh.elements.len() + 2
  }

  /// Adds `factor row^T row` of one element.
  fn add(
    &self,
    matrix: &mut DenseMatrix<T>,
    element: usize,
    factor: T,
    row: &[T; ELEMENT_VALUES])
  {
    let (place, count) = places(self.theory, element);
    for i in 0..count
    {
      for j in 0..count
      {
        matrix.add_to(place[i], place[j], factor * (row[i] * row[j]));
      }
    }
  }

  /// `K` of equation (21).
  pub fn stiffness(&self, beam: &VehicleBeam<T>) -> DenseMatrix<T>
  {
    let mut matrix = DenseMatrix::zeros(self.size(), self.size());
    self.mesh.visit(beam.aft_station(), beam.fore_station(), &[], |point| {
      let element = &self.mesh.elements[point.element];
      let section = element.section(point.xi);
      let shape = BendingShape::at(point.xi, element.length);
      self.add(&mut matrix, point.element,
        point.weight * section.bending_stiffness, &shape.curvature);
      self.add(&mut matrix, point.element,
        point.weight * section.shear_stiffness, &shape.shear_strain);
    });
    matrix
  }

  /// `M` of equation (21): structure, liquid and point masses.
  fn mass(&self, beam: &VehicleBeam<T>) -> DenseMatrix<T>
  {
    let mut matrix = DenseMatrix::zeros(self.size(), self.size());
    let mut surfaces = Vec::new();
    for column in beam.liquid_columns()
    {
      surfaces.extend([column.bottom_station, column.surface_station()]);
    }
    let breaks = ascending(surfaces);
    self.mesh.visit(beam.aft_station(), beam.fore_station(), &breaks, |point| {
      let element = &self.mesh.elements[point.element];
      let section = element.section(point.xi);
      let shape = BendingShape::at(point.xi, element.length);
      let mass_per_length = section.mass_per_length
        + beam.liquid_mass_per_length(point.station);
      self.add(&mut matrix, point.element,
        point.weight * mass_per_length, &shape.displacement);
      self.add(&mut matrix, point.element,
        point.weight * section.rotary_inertia_per_length, &shape.rotation);
    });
    for point in beam.point_masses()
    {
      let (index, xi) = self.mesh.locate(point.station)
        .expect("the beam has checked its point masses");
      let shape = BendingShape::at(xi, self.mesh.elements[index].length);
      self.add(&mut matrix, index, point.mass, &shape.displacement);
      self.add(&mut matrix, index, point.transverse_inertia, &shape.rotation);
    }
    matrix
  }

  /// `K_N` of equation (41) in the nodal and internal values.
  pub fn load_matrix(&self, beam: &VehicleBeam<T>, load: &AxialLoad<T>)
    -> DenseMatrix<T>
  {
    let mut matrix = DenseMatrix::zeros(self.size(), self.size());
    let breaks = load.breaks(beam);
    self.mesh.visit(beam.aft_station(), beam.fore_station(), &breaks, |point| {
      let length = self.mesh.elements[point.element].length;
      let slope = BendingShape::at(point.xi, length).slope();
      let compression = load.compression(beam, point.station);
      self.add(
        &mut matrix, point.element, point.weight * compression, &slope);
    });
    matrix
  }
}

/// The lowest elastic bending modes, the same in both lateral planes.
///
/// A shape is a displacement in 1/sqrt(kg) and a rotation in 1/(m sqrt(kg)).
/// It is positive at a free aft end.
#[derive(Clone, Debug, PartialEq)]
pub struct BendingModes<T: RealField>
{
  mesh: Mesh<T>,
  theory: BeamTheory,
  angular_frequencies: Vec<T>,
  shapes: Vec<Vec<T>>,
}

impl<T: RealField> BendingModes<T>
{
  /// The `count` lowest modes that bend the beam. Rigid motions are not among
  /// them and are not returned.
  pub fn new(
    beam: &VehicleBeam<T>,
    model: &BeamModel<T>,
    count: usize) -> Result<Self, StructuralModesError>
  {
    let system = BendingSystem::new(beam, model, core::iter::empty())?;
    let (stiffness, mass) = (system.stiffness(beam), system.mass(beam));
    let mut rigid_motions = Vec::new();
    if let Some(suppressed) = system.translation
    {
      let mut values = vec![T::zero(); system.size()];
      values.iter_mut().step_by(values_per_element(system.theory))
        .for_each(|displacement| *displacement = T::one());
      rigid_motions.push(RigidMotion { values, suppressed });
    }
    rigid_motions.extend(system.rotation);
    let modes = lowest_elastic_modes(
      &stiffness, &mass, &system.supported, rigid_motions, count)?;
    Ok(Self
    {
      mesh: system.mesh,
      theory: system.theory,
      angular_frequencies: modes.angular_frequencies,
      shapes: modes.shapes,
    })
  }

  /// rad/s, ascending. Without axial load.
  pub fn angular_frequencies(&self) -> &[T]
  {
    &self.angular_frequencies
  }

  /// The sum of a row of the element over the values of a mode.
  fn value(
    &self,
    mode: usize,
    station: T,
    row: fn(&BendingShape<T>) -> [T; ELEMENT_VALUES])
    -> Result<T, StructuralModesError>
  {
    if mode >= self.shapes.len()
    {
      return Err(StructuralModesError::ModeOutOfRange);
    }
    let (element, xi) = self.mesh.locate(station)?;
    let shape = BendingShape::at(xi, self.mesh.elements[element].length);
    Ok(self.sum(mode, element, &row(&shape)))
  }

  fn sum(&self, mode: usize, element: usize, row: &[T; ELEMENT_VALUES]) -> T
  {
    let (place, count) = places(self.theory, element);
    (0..count).fold(T::zero(), |sum, i| {
      sum + row[i] * self.shapes[mode][place[i]]
    })
  }

  /// Displacement of the axis, `phi_i`, 1/sqrt(kg), at `station` in m.
  pub fn displacement(&self, mode: usize, station: T)
    -> Result<T, StructuralModesError>
  {
    self.value(mode, station, |shape| shape.displacement)
  }

  /// Rotation of the section, `psi_i`, 1/(m sqrt(kg)). It turns what is mounted
  /// there: engines, gyroscopes.
  pub fn rotation(&self, mode: usize, station: T)
    -> Result<T, StructuralModesError>
  {
    self.value(mode, station, |shape| shape.rotation)
  }

  /// Slope of the axis, `phi_i'`, 1/(m sqrt(kg)). It exceeds the rotation by
  /// the shear strain, jumps with it, and at a node is that of the element
  /// ahead.
  pub fn slope(&self, mode: usize, station: T)
    -> Result<T, StructuralModesError>
  {
    self.value(mode, station, BendingShape::slope)
  }

  /// `S_ij`, the integral of `phi_i' phi_j'` from `lower` to `upper` (m),
  /// 1/(kg m), equation (41). Negative if `upper` is the smaller.
  ///
  /// A mass `m` at `x` in the apparent gravity `a` lowers the stiffness by
  /// `a m S(O, x)`.
  pub fn slope_products(&self, lower: T, upper: T)
    -> Result<DenseMatrix<T>, StructuralModesError>
  {
    self.mesh.locate(lower)?;
    self.mesh.locate(upper)?;
    let (start, end) = (lower.minimum(upper), lower.maximum(upper));
    let sign = if lower > upper { -T::one() } else { T::one() };
    Ok(self.integral_of_slopes(start, end, &[], |_| sign))
  }

  /// `K_N`, 1/s^2: what `load` takes from the stiffness `diag(omega_i^2)`,
  /// equation (41). Linear in the load, positive under compression.
  ///
  /// `beam` gives the masses of the moment. It may be another loading of the
  /// same vehicle than the one the modes come from, but must have the same
  /// ends.
  pub fn geometric_stiffness(
    &self,
    beam: &VehicleBeam<T>,
    load: &AxialLoad<T>) -> Result<DenseMatrix<T>, StructuralModesError>
  {
    load.validate(beam)?;
    if !self.mesh.has_ends_of(beam)
    {
      return Err(StructuralModesError::DifferentEnds);
    }
    Ok(self.integral_of_slopes(
      beam.aft_station(),
      beam.fore_station(),
      &load.breaks(beam),
      |station| load.compression(beam, station)))
  }

  fn integral_of_slopes<F: Fn(T) -> T>(
    &self,
    lower: T,
    upper: T,
    breaks: &[T],
    weight: F) -> DenseMatrix<T>
  {
    let count = self.shapes.len();
    let mut matrix = DenseMatrix::zeros(count, count);
    self.mesh.visit(lower, upper, breaks, |point| {
      let length = self.mesh.elements[point.element].length;
      let row = BendingShape::at(point.xi, length).slope();
      let slopes: Vec<T> = (0..count)
        .map(|mode| self.sum(mode, point.element, &row))
        .collect();
      let factor = point.weight * weight(point.station);
      for i in 0..count
      {
        for j in 0..count
        {
          matrix.add_to(i, j, factor * (slopes[i] * slopes[j]));
        }
      }
    });
    matrix
  }
}
