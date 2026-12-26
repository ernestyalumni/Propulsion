//! Compression of the vehicle and what it does to bending (note, section 7).
//!
//! C++ twin: `Dynamics/StructuralModes/AxialLoad.h`.

use cosmos_numerical::field::RealField;

use super::bending_modes::{BeamModel, BendingSystem};
use super::elastic_modes::smallest_load_factor;
use super::mesh::ascending;
use super::vehicle_beam::VehicleBeam;
use super::StructuralModesError;

/// An external force along the axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AxialForce<T: RealField>
{
  /// m.
  pub station: T,
  /// N, positive toward the nose. Drag is negative.
  pub force: T,
}

/// What compresses the vehicle.
///
/// The acceleration and the forces belong together: with the thrust they
/// satisfy `acceleration * mass = sum of forces`. Thrust at the aft end lies
/// ahead of nothing and may be left out; at any other station it must be given.
#[derive(Clone, Debug, PartialEq)]
pub struct AxialLoad<T: RealField>
{
  /// Along the axis, as an accelerometer reads it, m/s^2, positive toward the
  /// nose. On the pad it is the acceleration of gravity.
  pub acceleration: T,
  pub forces: Vec<AxialForce<T>>,
}

impl<T: RealField> AxialLoad<T>
{
  /// Thrust at the aft end against the inertia of the vehicle, no drag.
  pub fn from_acceleration(acceleration: T) -> Self
  {
    Self { acceleration, forces: Vec::new() }
  }

  /// `N(x)` of equation (40), N: compression in the whole section, liquid
  /// included. Negative means tension.
  pub fn compression(&self, beam: &VehicleBeam<T>, station: T) -> T
  {
    self.forces.iter()
      .filter(|force| force.station > station)
      .fold(self.acceleration * beam.mass_ahead(station), |compression, force| {
        compression - force.force
      })
  }

  pub(super) fn validate(&self, beam: &VehicleBeam<T>)
    -> Result<(), StructuralModesError>
  {
    if !self.acceleration.is_finite()
      || self.forces.iter().any(|force| !force.force.is_finite())
    {
      return Err(StructuralModesError::NonFiniteLoad);
    }
    if self.forces.iter().any(|force| !beam.contains(force.station))
    {
      return Err(StructuralModesError::LoadOutsideBeam);
    }
    Ok(())
  }

  /// Where `N(x)` or a derivative of it jumps, ascending, m. The stations are
  /// among them: the modes may come from another table than `beam`.
  pub(super) fn breaks(&self, beam: &VehicleBeam<T>) -> Vec<T>
  {
    let mut breaks: Vec<T> =
      self.forces.iter().map(|force| force.station).collect();
    breaks.extend(beam.stations().iter().map(|row| row.station));
    breaks.extend(beam.point_masses().iter().map(|point| point.station));
    for column in beam.liquid_columns()
    {
      breaks.extend([column.bottom_station, column.surface_station()]);
    }
    ascending(breaks)
  }
}

/// The smallest positive factor on `load` at which the beam stays bent without
/// a side force, equation (44); `None` if the load never does that.
///
/// For a vehicle in flight the factor is the margin of a controlled vehicle
/// against static divergence, and of any vehicle whose thrust keeps its
/// direction. Without control the thrust follows the structure and the limit is
/// a flutter at a higher load: note, sections 7.3 and 7.4. The wrinkling of the
/// wall, which comes first in a thin shell, is not in it.
///
/// The result lies above the exact factor by the error (22), except for a beam
/// so stubby that the compression reaches the shear stiffness first: there the
/// error falls with the first order of the element length only.
pub fn critical_load_factor<T: RealField>(
  beam: &VehicleBeam<T>,
  model: &BeamModel<T>,
  load: &AxialLoad<T>) -> Result<Option<T>, StructuralModesError>
{
  load.validate(beam)?;
  let system = BendingSystem::new(
    beam, model, load.forces.iter().map(|force| force.station))?;
  let stiffness = system.stiffness(beam);
  let load_matrix = system.load_matrix(beam, load);
  smallest_load_factor(
    &stiffness,
    &load_matrix,
    &system.supported,
    system.translation,
    system.rotation)
}
