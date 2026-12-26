//! The outside of a vehicle for `cosmos_aerodynamics`: strips from the
//! outline, end faces, flaps and grid fins. Note, section 7.
//!
//! C++ twin: `Flight/Starship/AerodynamicShape.h`.

use cosmos_aerodynamics::body_loads::BodyAerodynamics;
use cosmos_aerodynamics::coefficients::AerodynamicCoefficients;
use cosmos_aerodynamics::flap::FlapSurface;
use cosmos_aerodynamics::grid_fin::GridFin;
use cosmos_aerodynamics::strip::{strips_along_profile, EndFace, Facing};
use cosmos_numerical::field::RealField;

use super::data::{BoosterData, FlapData, ShipData, UnpublishedData};
use super::mass_model::{hinge_foot, lateral_position, ship_outline};
use super::StarshipError;
use crate::simulation::{
  AerodynamicParts, ControlSurface, ControlSurfaceGeometry, EndFaceInstallation,
  SurfaceActuator};

/// Longest strip of the cylinder, m: about one radius. Halving it changes the
/// loads by less than a percent (test).
const LONGEST_STRIP: f64 = 4.8;

/// Strips of the nose.
const NOSE_STRIPS: usize = 8;

/// The outline of a vehicle: stations and radii, m, from the tail to the nose,
/// the cylinder cut into strips.
type Outline<T> = (Vec<T>, Vec<T>);

/// Adds the cylinder from the last station to `end`, m.
fn extend_cylinder<T: RealField>(outline: &mut Outline<T>, end: T)
{
  let (stations, radii) = outline;
  let last = stations.len() - 1;
  let (start, radius) = (stations[last], radii[last]);
  let pieces = ((end - start).to_f64() / LONGEST_STRIP).ceil() as usize;
  for i in 1..=pieces
  {
    let share = T::from_f64(i as f64 / pieces as f64);
    stations.push(start + share * (end - start));
    radii.push(radius);
  }
}

/// One flap of the pair as a plate on a hinge, moved `distance` m forward. The
/// flap at `side` = 1 is the one of the data, that at -1 its mirror image.
///
/// Zero deflection is the extended flap. A positive one folds it toward the
/// leeward side, on both sides of the ship: equation (7.1).
pub fn flap_surface<T: RealField>(
  ship: &ShipData<T>,
  flap: &FlapData<T>,
  side: T,
  distance: T) -> Result<FlapSurface<T>, StarshipError>
{
  let (foot, centroid_distance) = hinge_foot(flap);
  let point = |height: T, radius: T| {
    let [y, z] = lateral_position(radius, flap.hinge_azimuth);
    [ship.station(height) + distance, side * y, z]
  };
  let (aft, forward) = (
    point(flap.hinge_aft[0], flap.hinge_aft[1]),
    point(flap.hinge_forward[0], flap.hinge_forward[1]));
  let axis: [T; 3] =
    core::array::from_fn(|i| side * (forward[i] - aft[i]));
  let [out_y, out_z] = lateral_position(T::one(), flap.plane_azimuth);
  let outward = [T::zero(), side * out_y, out_z];
  // The part of the outward direction that is perpendicular to the hinge.
  let dot = |a: &[T; 3], b: &[T; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  let share = dot(&outward, &axis) / dot(&axis, &axis);
  let chord: [T; 3] =
    core::array::from_fn(|i| outward[i] - share * axis[i]);
  FlapSurface::new(
    flap.area, flap.reach, flap.area / flap.reach, centroid_distance,
    point(foot[0], foot[1]), axis, chord)
    .map_err(StarshipError::Aerodynamics)
}

fn flaps<T: RealField>(
  ship: &ShipData<T>,
  unpublished: &UnpublishedData<T>,
  distance: T) -> Result<Vec<ControlSurface<T>>, StarshipError>
{
  let mut surfaces = Vec::new();
  for flap in [&ship.forward_flaps, &ship.aft_flaps]
  {
    for side in [T::one(), -T::one()]
    {
      let surface = flap_surface(ship, flap, side, distance)?;
      surfaces.push(ControlSurface
      {
        geometry: ControlSurfaceGeometry::Flap(surface),
        attachment_station: surface.hinge_position[0],
        actuator: SurfaceActuator::new(
          unpublished.surface_time_constant, unpublished.surface_rate_limit,
          T::zero(), flap.largest_deflection)
          .map_err(StarshipError::Vehicle)?,
      });
    }
  }
  Ok(surfaces)
}

fn grid_fins<T: RealField>(
  booster: &BoosterData<T>,
  unpublished: &UnpublishedData<T>)
  -> Result<Vec<ControlSurface<T>>, StarshipError>
{
  booster.grid_fins.iter().map(|fin| {
    let [y, z] = lateral_position(fin.radius, fin.azimuth);
    let station = booster.station(fin.height);
    let surface =
      GridFin::new(fin.area, [station, y, z], [T::zero(), y, z])
        .map_err(StarshipError::Aerodynamics)?;
    Ok(ControlSurface
    {
      geometry: ControlSurfaceGeometry::GridFin(surface),
      attachment_station: station,
      actuator: SurfaceActuator::new(
        unpublished.surface_time_constant, unpublished.surface_rate_limit,
        -fin.largest_deflection, fin.largest_deflection)
        .map_err(StarshipError::Vehicle)?,
    })
  }).collect()
}

/// `base` is the station of the lower edge of the skirt; the engines behind it
/// have their gimbal points at station zero.
fn assemble<T: RealField>(
  outline: &Outline<T>,
  blunt_top: bool,
  surfaces: Vec<ControlSurface<T>>,
  unpublished: &UnpublishedData<T>)
  -> Result<AerodynamicParts<T>, StarshipError>
{
  let (stations, radii) = outline;
  let last = stations.len() - 1;
  let face = |index: usize, facing: Facing| {
    EndFace::new(stations[index], radii[index], facing)
      .map_err(StarshipError::Aerodynamics)
  };
  let mut end_faces = vec![EndFaceInstallation
  {
    face: face(0, Facing::Aft)?,
    engine_station: Some(T::zero()),
  }];
  if blunt_top
  {
    end_faces.push(EndFaceInstallation
    {
      face: face(last, Facing::Forward)?,
      engine_station: None,
    });
  }
  Ok(AerodynamicParts
  {
    body: BodyAerodynamics::new(
      T::from_f64(2.0) * radii[0], stations[last] - stations[0],
      AerodynamicCoefficients::published())
      .map_err(StarshipError::Aerodynamics)?,
    strips: strips_along_profile(stations, radii)
      .map_err(StarshipError::Aerodynamics)?,
    end_faces,
    surfaces,
    stagnation_point: None,
    maximum_wall_temperature: unpublished.maximum_wall_temperature,
  })
}

/// The ship alone. Surfaces in the order forward -y, forward +y, aft -y,
/// aft +y.
pub fn ship_aerodynamics<T: RealField>(
  ship: &ShipData<T>,
  unpublished: &UnpublishedData<T>)
  -> Result<AerodynamicParts<T>, StarshipError>
{
  let (stations, radii) = ship_outline(ship, NOSE_STRIPS)?;
  let mut outline = (vec![stations[0]], vec![radii[0]]);
  extend_cylinder(&mut outline, stations[1]);
  outline.0.extend(&stations[2..]);
  outline.1.extend(&radii[2..]);
  let surfaces = flaps(ship, unpublished, T::zero())?;
  assemble(&outline, false, surfaces, unpublished)
}

/// The booster alone. Its truss is taken as closed: note, section 7.3.
/// Surfaces in the order of the data.
pub fn booster_aerodynamics<T: RealField>(
  booster: &BoosterData<T>,
  unpublished: &UnpublishedData<T>)
  -> Result<AerodynamicParts<T>, StarshipError>
{
  let mut outline =
    (vec![booster.station(booster.skirt_height)], vec![booster.radius]);
  extend_cylinder(&mut outline, booster.station(booster.truss_top_height));
  let surfaces = grid_fins(booster, unpublished)?;
  assemble(&outline, true, surfaces, unpublished)
}

/// Both stages, in the frame of the booster. First the grid fins, then the
/// flaps.
pub fn stack_aerodynamics<T: RealField>(
  booster: &BoosterData<T>,
  ship: &ShipData<T>,
  unpublished: &UnpublishedData<T>)
  -> Result<AerodynamicParts<T>, StarshipError>
{
  let distance = ship_origin(booster, ship);
  let mut outline =
    (vec![booster.station(booster.skirt_height)], vec![booster.radius]);
  extend_cylinder(&mut outline, booster.station(booster.truss_top_height));
  let (stations, radii) = ship_outline(ship, NOSE_STRIPS)?;
  extend_cylinder(&mut outline, stations[1] + distance);
  for i in 2..stations.len()
  {
    outline.0.push(stations[i] + distance);
    outline.1.push(radii[i]);
  }
  let mut surfaces = grid_fins(booster, unpublished)?;
  surfaces.extend(flaps(ship, unpublished, distance)?);
  assemble(&outline, false, surfaces, unpublished)
}

/// Station of the ship's gimbal plane in the frame of the stack, m: the ship
/// stands with its skirt on the truss.
pub fn ship_origin<T: RealField>(
  booster: &BoosterData<T>,
  ship: &ShipData<T>) -> T
{
  booster.station(booster.truss_top_height) - ship.station(T::zero())
}
