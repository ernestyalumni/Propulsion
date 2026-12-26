//! The vehicle as a table over the station (note, section 1).
//!
//! C++ twin: `Dynamics/StructuralModes/VehicleBeam.h`.

use cosmos_numerical::field::RealField;

use super::liquid_column::LiquidColumn;
use super::StructuralModesError;

/// Stiffness and inertia of the structure at one station.
///
/// Mass that is fastened to the wall belongs here. Liquid does not: it neither
/// turns with the section nor follows the wall along the axis. It is given as
/// [`LiquidColumn`]s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SectionProperties<T: RealField>
{
  /// `EI`, N m^2.
  pub bending_stiffness: T,
  /// `kappa G A`, N. Only [`super::BeamTheory::Timoshenko`] reads it.
  pub shear_stiffness: T,
  /// `EA`, N.
  pub axial_stiffness: T,
  /// `GJ`, N m^2.
  pub torsional_stiffness: T,
  /// kg/m.
  pub mass_per_length: T,
  /// About a transverse axis through the centre of the section, kg m. Twice
  /// this is the inertia about the vehicle's axis, equation (24).
  pub rotary_inertia_per_length: T,
}

impl<T: RealField> SectionProperties<T>
{
  /// `(1 - fraction) aft + fraction fore`, property by property.
  pub(super) fn blend(aft: &Self, fore: &Self, fraction: T) -> Self
  {
    let mix = |a: T, b: T| (T::one() - fraction) * a + fraction * b;
    Self
    {
      bending_stiffness: mix(aft.bending_stiffness, fore.bending_stiffness),
      shear_stiffness: mix(aft.shear_stiffness, fore.shear_stiffness),
      axial_stiffness: mix(aft.axial_stiffness, fore.axial_stiffness),
      torsional_stiffness:
        mix(aft.torsional_stiffness, fore.torsional_stiffness),
      mass_per_length: mix(aft.mass_per_length, fore.mass_per_length),
      rotary_inertia_per_length:
        mix(aft.rotary_inertia_per_length, fore.rotary_inertia_per_length),
    }
  }
}

/// A row of the table. Between rows every property is linear in the station.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BeamStation<T: RealField>
{
  /// m.
  pub station: T,
  pub section: SectionProperties<T>,
}

/// A mass on the axis, for example the engines.
///
/// Put a station where an important one sits: the shapes have a kink there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointMass<T: RealField>
{
  /// m.
  pub station: T,
  /// kg.
  pub mass: T,
  /// About a transverse axis through `station`, kg m^2.
  pub transverse_inertia: T,
  /// About the vehicle's axis, kg m^2.
  pub axial_inertia: T,
}

/// A checked vehicle: every property is positive and everything lies between
/// its ends.
#[derive(Clone, Debug, PartialEq)]
pub struct VehicleBeam<T: RealField>
{
  stations: Vec<BeamStation<T>>,
  point_masses: Vec<PointMass<T>>,
  liquid_columns: Vec<LiquidColumn<T>>,
}

impl<T: RealField> VehicleBeam<T>
{
  /// `stations` ascend. A station that occurs twice is a jump from the first
  /// row to the second. The lists of point masses and columns may be empty.
  pub fn new(
    stations: Vec<BeamStation<T>>,
    point_masses: Vec<PointMass<T>>,
    liquid_columns: Vec<LiquidColumn<T>>)
    -> Result<Self, StructuralModesError>
  {
    if stations.len() < 2
    {
      return Err(StructuralModesError::TooFewStations);
    }
    for (index, row) in stations.iter().enumerate()
    {
      check_station(&stations, index)?;
      check_section(&row.section, index)?;
    }
    let last = stations.len() - 1;
    if stations[0].station == stations[1].station
      || stations[last - 1].station == stations[last].station
    {
      return Err(StructuralModesError::JumpAtEnd);
    }
    let beam = Self { stations, point_masses, liquid_columns };
    for (index, point) in beam.point_masses.iter().enumerate()
    {
      let values = [point.mass, point.transverse_inertia, point.axial_inertia];
      if values.iter().any(|&x| !(x >= T::zero()) || !x.is_finite())
      {
        return Err(StructuralModesError::InvalidPointMass { index });
      }
      if !beam.contains(point.station)
      {
        return Err(StructuralModesError::PointMassOutsideBeam { index });
      }
    }
    for (index, column) in beam.liquid_columns.iter().enumerate()
    {
      if !column.is_valid()
      {
        return Err(StructuralModesError::InvalidLiquidColumn { index });
      }
      if !beam.contains(column.bottom_station)
        || !beam.contains(column.surface_station())
      {
        return Err(StructuralModesError::LiquidColumnOutsideBeam { index });
      }
    }
    Ok(beam)
  }

  pub fn stations(&self) -> &[BeamStation<T>]
  {
    &self.stations
  }

  pub fn point_masses(&self) -> &[PointMass<T>]
  {
    &self.point_masses
  }

  pub fn liquid_columns(&self) -> &[LiquidColumn<T>]
  {
    &self.liquid_columns
  }

  /// m.
  pub fn aft_station(&self) -> T
  {
    self.stations[0].station
  }

  /// m.
  pub fn fore_station(&self) -> T
  {
    self.stations[self.stations.len() - 1].station
  }

  /// m.
  pub fn length(&self) -> T
  {
    self.fore_station() - self.aft_station()
  }

  /// Whether `station` (m) lies between the ends, both included.
  pub fn contains(&self, station: T) -> bool
  {
    station >= self.aft_station() && station <= self.fore_station()
  }

  /// Everything ahead of `station` (m), kg: structure, liquid at its own
  /// station, and point masses, those exactly at `station` left out. This is
  /// what the section at `station` has to push.
  pub fn mass_ahead(&self, station: T) -> T
  {
    let half = T::from_f64(0.5);
    let mut mass = T::zero();
    for pair in self.stations.windows(2)
    {
      let (aft, fore) = (&pair[0], &pair[1]);
      let length = fore.station - aft.station;
      if !(length > T::zero()) || !(fore.station > station)
      {
        continue;
      }
      let start = aft.station.maximum(station);
      let blend = SectionProperties::blend(
        &aft.section, &fore.section, (start - aft.station) / length);
      mass = mass + half * (fore.station - start)
        * (blend.mass_per_length + fore.section.mass_per_length);
    }
    for column in &self.liquid_columns
    {
      let start = column.bottom_station.maximum(station);
      let depth = column.surface_station() - start;
      mass = mass + column.mass_per_length() * depth.maximum(T::zero());
    }
    for point in &self.point_masses
    {
      if point.station > station
      {
        mass = mass + point.mass;
      }
    }
    mass
  }

  /// kg.
  pub fn total_mass(&self) -> T
  {
    let at_aft_end = self.point_masses.iter()
      .filter(|point| !(point.station > self.aft_station()))
      .fold(T::zero(), |sum, point| sum + point.mass);
    self.mass_ahead(self.aft_station()) + at_aft_end
  }

  /// Mass per length that moves sideways at `station` besides the structure's,
  /// kg/m.
  pub(super) fn liquid_mass_per_length(&self, station: T) -> T
  {
    self.liquid_columns.iter()
      .filter(|column| station >= column.bottom_station
        && station < column.surface_station())
      .fold(T::zero(), |sum, column| sum + column.mass_per_length())
  }
}

fn check_station<T: RealField>(
  stations: &[BeamStation<T>],
  index: usize) -> Result<(), StructuralModesError>
{
  let refused = Err(StructuralModesError::StationsNotAscending { index });
  let station = stations[index].station;
  if !station.is_finite()
    || (index > 0 && !(station >= stations[index - 1].station))
    || (index > 1 && station == stations[index - 2].station)
  {
    return refused;
  }
  Ok(())
}

fn check_section<T: RealField>(
  section: &SectionProperties<T>,
  index: usize) -> Result<(), StructuralModesError>
{
  let positive = [
    section.bending_stiffness, section.shear_stiffness,
    section.axial_stiffness, section.torsional_stiffness,
    section.mass_per_length];
  if positive.iter().any(|&x| !(x > T::zero()) || !x.is_finite())
  {
    return Err(StructuralModesError::NonPositiveSectionProperty { index });
  }
  let inertia = section.rotary_inertia_per_length;
  if !(inertia >= T::zero()) || !inertia.is_finite()
  {
    return Err(StructuralModesError::NegativeRotaryInertia { index });
  }
  Ok(())
}
