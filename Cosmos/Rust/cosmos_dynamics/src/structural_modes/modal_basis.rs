//! The modes as assumed shapes of `flexible_body` (note, section 8).
//!
//! C++ twin: `Dynamics/StructuralModes/ModalBasis.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::dense_matrix::DenseMatrix;

use super::axial_load::AxialLoad;
use super::bar_modes::{AxialModes, TorsionalModes};
use super::bending_modes::{BeamModel, BendingModes};
use super::vehicle_beam::VehicleBeam;
use super::StructuralModesError;
use crate::flexible_body::{BeamSection, FlexibleBodyError, StructuralModel};

/// The mode that a generalized coordinate stands for. Modes count from zero,
/// the lowest elastic one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssumedShape
{
  /// Bending in the x-y plane.
  BendingY(usize),
  /// Bending in the x-z plane.
  BendingZ(usize),
  Axial(usize),
  Torsion(usize),
  /// A coordinate that belongs to something else, for example slosh.
  Unassigned,
}

/// Elastic modes of a vehicle on `N` generalized coordinates.
///
/// Every mode has unit modal mass for the loading it was computed with, so a
/// coordinate is in m sqrt(kg) and the stiffness is the square of the
/// frequency.
#[derive(Clone, Debug, PartialEq)]
pub struct ModalBasis<T: RealField, const N: usize>
{
  coordinates: [AssumedShape; N],
  bending: BendingModes<T>,
  axial: AxialModes<T>,
  torsion: TorsionalModes<T>,
}

impl<T: RealField, const N: usize> ModalBasis<T, N>
{
  /// Computes as many modes of each kind as `coordinates` asks for.
  pub fn new(
    beam: &VehicleBeam<T>,
    model: &BeamModel<T>,
    coordinates: [AssumedShape; N]) -> Result<Self, StructuralModesError>
  {
    let (mut bending, mut axial, mut torsion) = (0, 0, 0);
    for (index, &shape) in coordinates.iter().enumerate()
    {
      if shape != AssumedShape::Unassigned
        && coordinates[..index].contains(&shape)
      {
        return Err(StructuralModesError::RepeatedShape);
      }
      match shape
      {
        AssumedShape::BendingY(mode) | AssumedShape::BendingZ(mode) =>
          bending = bending.max(mode.saturating_add(1)),
        AssumedShape::Axial(mode) =>
          axial = axial.max(mode.saturating_add(1)),
        AssumedShape::Torsion(mode) =>
          torsion = torsion.max(mode.saturating_add(1)),
        AssumedShape::Unassigned => {}
      }
    }
    Ok(Self
    {
      coordinates,
      bending: BendingModes::new(beam, model, bending)?,
      axial: AxialModes::new(beam, model, axial)?,
      torsion: TorsionalModes::new(beam, model, torsion)?,
    })
  }

  pub fn coordinates(&self) -> &[AssumedShape; N]
  {
    &self.coordinates
  }

  pub fn bending(&self) -> &BendingModes<T>
  {
    &self.bending
  }

  pub fn axial(&self) -> &AxialModes<T>
  {
    &self.axial
  }

  pub fn torsion(&self) -> &TorsionalModes<T>
  {
    &self.torsion
  }

  /// rad/s, without axial load. Zero for a coordinate without a shape.
  pub fn angular_frequencies(&self) -> [T; N]
  {
    self.coordinates.map(|shape| match shape
    {
      AssumedShape::BendingY(mode) | AssumedShape::BendingZ(mode) =>
        self.bending.angular_frequencies()[mode],
      AssumedShape::Axial(mode) => self.axial.angular_frequencies()[mode],
      AssumedShape::Torsion(mode) => self.torsion.angular_frequencies()[mode],
      AssumedShape::Unassigned => T::zero(),
    })
  }

  /// The section of the structure at `station` (m) with every shape there.
  ///
  /// The slopes are the rotation of the section, not the slope of the axis:
  /// they turn the ring of wall, the engines and the instruments at that
  /// station.
  pub fn structure_section(&self, station: T)
    -> Result<BeamSection<T, N>, StructuralModesError>
  {
    let mut section = self.lateral_section(station)?;
    for (i, &shape) in self.coordinates.iter().enumerate()
    {
      match shape
      {
        AssumedShape::Axial(mode) =>
          section.axial[i] = self.axial.displacement(mode, station)?,
        AssumedShape::Torsion(mode) =>
          section.torsion[i] = self.torsion.twist(mode, station)?,
        _ => {}
      }
    }
    Ok(section)
  }

  /// The slice of liquid of column `column` that rests at `station` (m). It
  /// follows the wall sideways, has its own axial displacement and does not
  /// turn about the axis. Use `section.point(0, 0)` for its particle.
  pub fn liquid_section(&self, column: usize, station: T)
    -> Result<BeamSection<T, N>, StructuralModesError>
  {
    self.axial.check_liquid_station(column, station)?;
    let mut section = self.lateral_section(station)?;
    for (i, &shape) in self.coordinates.iter().enumerate()
    {
      if let AssumedShape::Axial(mode) = shape
      {
        section.axial[i] =
          self.axial.liquid_displacement(mode, column, station)?;
      }
    }
    Ok(section)
  }

  fn lateral_section(&self, station: T)
    -> Result<BeamSection<T, N>, StructuralModesError>
  {
    let mut section = BeamSection::undeformed(station);
    for (i, &shape) in self.coordinates.iter().enumerate()
    {
      match shape
      {
        AssumedShape::BendingY(mode) =>
        {
          section.lateral_y[i] = self.bending.displacement(mode, station)?;
          section.slope_y[i] = self.bending.rotation(mode, station)?;
        }
        AssumedShape::BendingZ(mode) =>
        {
          section.lateral_z[i] = self.bending.displacement(mode, station)?;
          section.slope_z[i] = self.bending.rotation(mode, station)?;
        }
        _ => {}
      }
    }
    Ok(section)
  }

  /// `K = diag(omega_i^2)` and `C = diag(2 zeta_i omega_i)`, with the ratio to
  /// critical damping of every coordinate given by the caller.
  pub fn structural_model(&self, damping_ratio: &[T; N])
    -> Result<StructuralModel<T, N>, FlexibleBodyError>
  {
    StructuralModel::from_modes(
      &[T::one(); N], &self.angular_frequencies(), damping_ratio)
  }

  /// `K_N` of equation (41), 1/s^2. Subtract it from the stiffness of
  /// [`Self::structural_model`], together with the term (43) of a thrust that
  /// turns with the engine mount.
  ///
  /// `beam` holds the masses of the moment; it may be filled differently from
  /// the one the shapes come from.
  pub fn geometric_stiffness(
    &self,
    beam: &VehicleBeam<T>,
    load: &AxialLoad<T>) -> Result<[[T; N]; N], StructuralModesError>
  {
    Ok(self.on_coordinates(&self.bending.geometric_stiffness(beam, load)?))
  }

  /// Integral of `v_i' v_j' + w_i' w_j'` from `lower` to `upper` (m), 1/(kg m).
  /// Summed with the masses, `sum_k m_k S(O, x_k)`, it is the matrix `G` of the
  /// contract, for any loading. `O` is the gimbal plane: let the beam begin
  /// there.
  pub fn slope_products(&self, lower: T, upper: T)
    -> Result<[[T; N]; N], StructuralModesError>
  {
    Ok(self.on_coordinates(&self.bending.slope_products(lower, upper)?))
  }

  /// A matrix over the bending modes, placed on the coordinates of each lateral
  /// plane. The planes do not couple.
  fn on_coordinates(&self, matrix: &DenseMatrix<T>) -> [[T; N]; N]
  {
    use AssumedShape::{BendingY, BendingZ};

    core::array::from_fn(|i| {
      core::array::from_fn(|j| {
        match (self.coordinates[i], self.coordinates[j])
        {
          (BendingY(a), BendingY(b)) | (BendingZ(a), BendingZ(b)) =>
            matrix.get(a, b),
          _ => T::zero(),
        }
      })
    })
  }
}
