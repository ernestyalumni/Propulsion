//! The vehicle as a beam, and its lowest modes as assumed shapes. Note,
//! section 8.
//!
//! C++ twin: `Flight/Starship/Structure.h`.

use cosmos_dynamics::flexible_body::BeamSection;
use cosmos_dynamics::structural_modes::{
  AssumedShape, BeamModel, BeamStation, LiquidColumn, ModalBasis, PointMass,
  SectionProperties, ThinCircularShell, VehicleBeam};
use cosmos_numerical::field::RealField;

use super::data::MaterialData;
use super::mass_model::{StageMassModel, WallSegment};
use super::tanks::{BoosterTanks, ShipTanks};
use super::StarshipError;
use crate::simulation::VehicleShapes;

/// Longest finite element, m. The first three bending frequencies of the stack
/// change by less than 1e-3 when it is a fifth of this (test).
const LONGEST_ELEMENT: f64 = 20.0;

/// Radius of the tip where its mass is concerned, m: a beam must have some
/// everywhere. It adds half a kilogram.
const TIP_RADIUS: f64 = 1.0e-3;

/// Parts this close to the first of a group, m, are one mass of the beam.
const NEIGHBOUR_DISTANCE: f64 = 2.0;

/// Least radius for the stiffness of the nose, m. It keeps the last metre from
/// having none; nothing hangs there.
const LEAST_BEAM_RADIUS: f64 = 0.5;

/// Liquid in the main tanks, kg. The methane of the booster fills the tube
/// first.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MainPropellant<T>
{
  pub booster_oxygen: T,
  pub booster_methane: T,
  pub ship_oxygen: T,
  pub ship_methane: T,
}

fn shell<T: RealField>(
  radius: T,
  materials: &MaterialData<T>,
  is_cold: bool) -> ThinCircularShell<T>
{
  ThinCircularShell
  {
    radius,
    thickness: materials.wall_thickness,
    youngs_modulus: if is_cold { materials.cold_youngs_modulus }
      else { materials.warm_youngs_modulus },
    poisson_ratio: materials.poisson_ratio,
    density: materials.steel_density,
  }
}

/// The column of a liquid that stands in the wall of the vehicle on a dome
/// whose edge is at `dome_station`. A bottom at two thirds of the depth leaves
/// the volume right. None without liquid.
fn column_in_hull<T: RealField>(
  radius: T,
  materials: &MaterialData<T>,
  dome_station: T,
  dome_depth: T,
  mass: T,
  density: T,
  bulk_modulus: T) -> Result<Option<LiquidColumn<T>>, StarshipError>
{
  if !(mass > T::zero())
  {
    return Ok(None);
  }
  let wall = shell(radius, materials, true);
  let height = mass / density / (T::pi() * radius * radius);
  let bottom = dome_station - T::from_f64(2.0 / 3.0) * dome_depth;
  let stiffness = wall.hemispherical_bottom_stiffness()
    .map_err(StarshipError::Structure)?;
  LiquidColumn::in_shell(
    &wall, bottom, height, density, bulk_modulus, stiffness)
    .map(Some)
    .map_err(StarshipError::Structure)
}

/// The columns of the ship's tanks, oxygen and methane, `distance` m forward of
/// its own frame.
pub fn ship_columns<T: RealField>(
  tanks: &ShipTanks<T>,
  materials: &MaterialData<T>,
  propellant: &MainPropellant<T>,
  distance: T) -> Result<[Option<LiquidColumn<T>>; 2], StarshipError>
{
  let oxygen = &tanks.oxygen.geometry;
  let methane = &tanks.methane.geometry;
  Ok([
    column_in_hull(
      oxygen.radius, materials, tanks.aft_dome_station + distance,
      oxygen.lower_dome_height, propellant.ship_oxygen,
      materials.oxygen_density, materials.oxygen_bulk_modulus)?,
    column_in_hull(
      methane.radius, materials, tanks.common_dome_station + distance,
      methane.lower_dome_height, propellant.ship_methane,
      materials.methane_density, materials.methane_bulk_modulus)?,
  ])
}

/// The columns of the booster's tanks: oxygen around the tube, methane above
/// the common dome, methane in the tube.
pub fn booster_columns<T: RealField>(
  tanks: &BoosterTanks<T>,
  materials: &MaterialData<T>,
  propellant: &MainPropellant<T>)
  -> Result<[Option<LiquidColumn<T>>; 3], StarshipError>
{
  let (zero, one) = (T::zero(), T::one());
  let [inner, outer] = tanks.oxygen_radii;
  let methane = &tanks.methane.geometry;
  let in_tube = propellant.booster_methane.minimum(tanks.tube_mass);
  let above = column_in_hull(
    outer, materials, tanks.common_dome_station, methane.lower_dome_height,
    propellant.booster_methane - in_tube, materials.methane_density,
    materials.methane_bulk_modulus)?;

  // Equation (8.2): the hoops of the hull give, those of the tube, with liquid
  // on both sides, do not.
  let whole = column_in_hull(
    outer, materials, tanks.bottom_station, zero, propellant.booster_oxygen,
    materials.oxygen_density, materials.oxygen_bulk_modulus)?;
  let around = whole.map(|column| {
    let area = column.area - T::pi() * inner * inner;
    let share = column.area / area;
    let hoops = one / column.effective_bulk_modulus
      - one / materials.oxygen_bulk_modulus;
    LiquidColumn
    {
      height: column.height * share,
      area,
      effective_bulk_modulus:
        one / (one / materials.oxygen_bulk_modulus + share * hoops),
      wall_poisson_ratio: column.wall_poisson_ratio * share,
      ..column
    }
  });
  let tube = if in_tube > zero && inner > zero
  {
    let wall = shell(inner, materials, true);
    let stiffness = wall.hemispherical_bottom_stiffness()
      .map_err(StarshipError::Structure)?;
    let height =
      in_tube / materials.methane_density / (T::pi() * inner * inner);
    let mut column = LiquidColumn::in_shell(
      &wall, tanks.bottom_station, height, materials.methane_density,
      materials.methane_bulk_modulus, stiffness)
      .map_err(StarshipError::Structure)?;
    // The tube is not the wall of the vehicle.
    column.wall_poisson_ratio = zero;
    Some(column)
  }
  else
  {
    None
  };
  Ok([around, above, tube])
}

/// Stages one on top of the other, each already in its place. Walls meet
/// exactly.
pub fn joined<T: RealField>(stages: &[&StageMassModel<T>]) -> StageMassModel<T>
{
  let mut whole = StageMassModel { walls: Vec::new(), parts: Vec::new() };
  for stage in stages
  {
    for wall in &stage.walls
    {
      let aft_station = whole.walls.last()
        .map_or(wall.aft_station, |below: &WallSegment<T>| {
          below.forward_station
        });
      whole.walls.push(WallSegment { aft_station, ..*wall });
    }
    whole.parts.extend(&stage.parts);
  }
  whole
}

/// The vehicle as a table for `structural_modes`: walls with the stiffness of
/// the bare skin times `stiffness_factor`, parts as point masses.
///
/// Parts within [`NEIGHBOUR_DISTANCE`] become one. A mass behind the first wall,
/// the booster's engines, is put on its edge with the inertia of its distance.
pub fn vehicle_beam<T: RealField>(
  model: &StageMassModel<T>,
  materials: &MaterialData<T>,
  stiffness_factor: T,
  columns: Vec<LiquidColumn<T>>) -> Result<VehicleBeam<T>, StarshipError>
{
  let half = T::from_f64(0.5);
  let mut stations = Vec::new();
  for wall in &model.walls
  {
    for (station, radius) in [
      (wall.aft_station, wall.aft_radius),
      (wall.forward_station, wall.forward_radius)]
    {
      let stiff_radius = radius.maximum(T::from_f64(LEAST_BEAM_RADIUS));
      let skin = shell(stiff_radius, materials, wall.is_cold).section()
        .map_err(StarshipError::Structure)?;
      let radius = radius.maximum(T::from_f64(TIP_RADIUS));
      let mass_per_length = wall.mass_per_length(radius);
      stations.push(BeamStation
      {
        station,
        section: SectionProperties
        {
          bending_stiffness: stiffness_factor * skin.bending_stiffness,
          shear_stiffness: stiffness_factor * skin.shear_stiffness,
          axial_stiffness: stiffness_factor * skin.axial_stiffness,
          torsional_stiffness: stiffness_factor * skin.torsional_stiffness,
          mass_per_length,
          rotary_inertia_per_length: half * mass_per_length * radius * radius,
        },
      });
    }
  }
  if stations.is_empty()
  {
    return Err(StarshipError::NoWalls);
  }
  let aft = stations[0].station;
  // Neighbours become one mass: mass, first moment and inertia stay.
  let mut parts = model.parts.clone();
  parts.sort_by(|a, b| {
    a.position[0].partial_cmp(&b.position[0])
      .unwrap_or(core::cmp::Ordering::Equal)
  });
  let reach = T::from_f64(NEIGHBOUR_DISTANCE);
  let mut points = Vec::new();
  let mut rest = &parts[..];
  while let Some(first) = rest.first()
  {
    let end = first.position[0].maximum(aft) + reach;
    let count = rest.iter().take_while(|part| part.position[0] <= end).count();
    let (group, others) = rest.split_at(count);
    rest = others;
    let mass = group.iter().fold(T::zero(), |sum, part| sum + part.mass);
    let center = group.iter().fold(T::zero(), |sum, part| {
      sum + part.mass * part.position[0]
    }) / mass;
    let station = center.maximum(aft);
    let (transverse_inertia, axial_inertia) =
      group.iter().fold((T::zero(), T::zero()), |(across, along), part| {
        let [x, y, z] = part.position;
        let square = y * y + z * z + part.ring_radius * part.ring_radius;
        let distance = x - station;
        (across + part.mass * (half * square + distance * distance),
          along + part.mass * square)
      });
    points.push(PointMass { station, mass, transverse_inertia, axial_inertia });
  }
  VehicleBeam::new(stations, points, columns)
    .map_err(StarshipError::Structure)
}

/// Free at both ends, with shear.
pub fn beam_model<T: RealField>() -> BeamModel<T>
{
  BeamModel::in_flight(T::from_f64(LONGEST_ELEMENT))
}

/// The shapes of a vehicle on `N` generalized coordinates: two bending modes in
/// each plane and one axial mode, then slosh.
///
/// Behind the first wall the vehicle is a rigid extension of it: there hang the
/// engines.
#[derive(Clone, Debug)]
pub struct StarshipShapes<T: RealField, const N: usize>
{
  basis: ModalBasis<T, N>,
  aft_station: T,
  forward_station: T,
  /// For every tank of the vehicle its column in the reference beam, with the
  /// stations of its bottom and its surface.
  columns: Vec<Option<(usize, T, T)>>,
}

/// Coordinates taken by the structure.
pub const STRUCTURAL_COORDINATES: usize = 5;

impl<T: RealField, const N: usize> StarshipShapes<T, N>
{
  /// `beam` is the vehicle in the loading whose modes are to be the shapes.
  /// `tank_columns` holds the column of each tank in the order of the
  /// vehicle's tanks, those without liquid left out of the beam.
  pub fn new(
    beam: &VehicleBeam<T>,
    tank_columns: &[Option<LiquidColumn<T>>]) -> Result<Self, StarshipError>
  {
    let coordinates = core::array::from_fn(|i| match i
    {
      0 => AssumedShape::BendingY(0),
      1 => AssumedShape::BendingZ(0),
      2 => AssumedShape::BendingY(1),
      3 => AssumedShape::BendingZ(1),
      4 => AssumedShape::Axial(0),
      _ => AssumedShape::Unassigned,
    });
    let basis = ModalBasis::new(beam, &beam_model(), coordinates)
      .map_err(StarshipError::Structure)?;
    let mut next = 0;
    let columns = tank_columns.iter().map(|column| {
      column.as_ref().map(|column| {
        next += 1;
        (next - 1, column.bottom_station, column.surface_station())
      })
    }).collect();
    let rows = beam.stations();
    Ok(Self
    {
      basis,
      aft_station: rows[0].station,
      forward_station: rows[rows.len() - 1].station,
      columns,
    })
  }

  pub fn basis(&self) -> &ModalBasis<T, N>
  {
    &self.basis
  }

  /// The tip, m.
  pub fn forward_station(&self) -> T { self.forward_station }

  /// `station` within the beam, if it lies there up to rounding, or behind it.
  fn on_beam(&self, station: T) -> Option<T>
  {
    let slack = T::from_f64(1.0e-6) * (self.forward_station - self.aft_station);
    if !(station <= self.forward_station + slack)
    {
      return None;
    }
    Some(station.minimum(self.forward_station).maximum(self.aft_station))
  }

  fn products_from_aft_end(&self, station: T) -> Option<[[T; N]; N]>
  {
    let on_beam = self.on_beam(station)?;
    if station < self.aft_station
    {
      let section = self.basis.structure_section(on_beam).ok()?;
      let length = station - self.aft_station;
      return Some(core::array::from_fn(|i| {
        core::array::from_fn(|j| {
          length * (section.slope_y[i] * section.slope_y[j]
            + section.slope_z[i] * section.slope_z[j])
        })
      }));
    }
    if on_beam == self.aft_station
    {
      return Some([[T::zero(); N]; N]);
    }
    self.basis.slope_products(self.aft_station, on_beam).ok()
  }
}

impl<T: RealField, const N: usize> VehicleShapes<T, N> for StarshipShapes<T, N>
{
  fn section(&self, station: T) -> Option<BeamSection<T, N>>
  {
    let on_beam = self.on_beam(station)?;
    let mut section = self.basis.structure_section(on_beam).ok()?;
    let beyond = station - on_beam;
    section.station = station;
    for i in 0..N
    {
      section.lateral_y[i] =
        section.lateral_y[i] + beyond * section.slope_y[i];
      section.lateral_z[i] =
        section.lateral_z[i] + beyond * section.slope_z[i];
    }
    Some(section)
  }

  /// Above the surface of the reference loading the liquid moves along the axis
  /// like its surface there, below the bottom of the column like that bottom.
  fn liquid_section(&self, tank: usize, station: T)
    -> Option<BeamSection<T, N>>
  {
    let mut section = self.section(station)?;
    if let Some(&Some((column, bottom, surface))) = self.columns.get(tank)
    {
      let within = station.maximum(bottom).minimum(surface);
      section.axial = self.basis.liquid_section(column, within).ok()?.axial;
    }
    Some(section)
  }

  fn slope_products(&self, station: T) -> Option<[[T; N]; N]>
  {
    let to_station = self.products_from_aft_end(station)?;
    let to_origin = self.products_from_aft_end(T::zero())?;
    Some(core::array::from_fn(|i| {
      core::array::from_fn(|j| to_station[i][j] - to_origin[i][j])
    }))
  }
}
