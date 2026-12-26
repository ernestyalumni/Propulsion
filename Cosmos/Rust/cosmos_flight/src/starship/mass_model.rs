//! What each stage weighs and where: walls as rings, everything else as rings
//! or points on a section. Note, section 5.
//!
//! The same description gives the particles of the flexible body and the line
//! masses of the beam its shapes come from, so the two cannot differ.
//!
//! C++ twin: `Flight/Starship/MassModel.h`.

use cosmos_dynamics::flexible_body::{BeamSection, MassParticle};
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::Vector3;

use super::data::{BoosterData, FlapData, MaterialData, RaptorData, ShipData};
use super::outline::TangentOgive;
use super::tanks::{BoosterTanks, ShipTanks};
use super::StarshipError;

/// Longest slice of wall that two rings of particles stand for, m. A choice:
/// the integrals of a shape with wave number k err by about `(k l)^4 / 4320`.
const LONGEST_SLICE: f64 = 2.5;

/// Particles in a ring. Three are enough for the integrals; four keep both
/// planes of symmetry.
const RING_PARTICLES: usize = 4;

/// Particles across the heat shield.
const SHIELD_PARTICLES: usize = 7;

/// Frusta that the nose is made of.
pub const NOSE_SEGMENTS: usize = 8;

/// kg of thrust structure per N of thrust: University of Maryland, ENAE 483,
/// lecture 8, "Mass Estimating Relations" (2024). Its data are stages an order
/// of magnitude smaller.
const THRUST_STRUCTURE_PER_NEWTON: f64 = 2.55e-4;

/// From the edge of a dome to the centroid of its shell, over its depth: 0.564
/// at a depth of 0.5 radii and 0.579 at 0.42, by quadrature.
const DOME_CENTROID: f64 = 0.57;

/// Mean square distance of the shell of a dome from the axis over the radius
/// squared: 0.600 and 0.585 at the same depths.
const DOME_MEAN_SQUARE_RADIUS: f64 = 0.6;

/// A frustum of wall with what is spread over it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WallSegment<T>
{
  /// m.
  pub aft_station: T,
  /// m.
  pub forward_station: T,
  /// m.
  pub aft_radius: T,
  /// m.
  pub forward_radius: T,
  /// Of the wall and of all that is spread evenly around it, kg/m^2.
  pub mass_per_area: T,
  /// Of the heat shield where it covers the wall, kg/m^2.
  pub shield_mass_per_area: T,
  /// How far the heat shield reaches to either side of azimuth zero, rad.
  pub shield_half_angle: T,
  /// Whether the wall is as cold as a filled tank.
  pub is_cold: bool,
}

impl<T: RealField> WallSegment<T>
{
  /// m.
  pub fn length(&self) -> T
  {
    self.forward_station - self.aft_station
  }

  /// Slant length over axial length.
  fn slant(&self) -> T
  {
    let slope = (self.forward_radius - self.aft_radius) / self.length();
    (T::one() + slope * slope).square_root()
  }

  /// Of the side, m^2.
  pub fn area(&self) -> T
  {
    T::pi() * (self.aft_radius + self.forward_radius)
      * self.slant() * self.length()
  }

  /// All around where the radius is `radius` m, kg/m.
  pub fn mass_per_length(&self, radius: T) -> T
  {
    let shield = self.shield_mass_per_area * self.shield_half_angle / T::pi();
    T::from_f64(2.0) * T::pi() * radius * self.slant()
      * (self.mass_per_area + shield)
  }

  /// kg.
  pub fn mass(&self) -> T
  {
    T::from_f64(0.5) * self.length()
      * (self.mass_per_length(self.aft_radius)
        + self.mass_per_length(self.forward_radius))
  }
}

/// A mass at one station.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Part<T>
{
  /// kg.
  pub mass: T,
  /// Of its centre, m.
  pub position: Vector3<T>,
  /// Of the ring around `position` on which it lies, m; zero for a point. A
  /// disk is a ring of its radius over the square root of two.
  pub ring_radius: T,
}

/// A stage without its propellant, or a load on it.
#[derive(Clone, Debug, PartialEq)]
pub struct StageMassModel<T>
{
  /// From aft to forward, end to end.
  pub walls: Vec<WallSegment<T>>,
  pub parts: Vec<Part<T>>,
}

impl<T: RealField> StageMassModel<T>
{
  /// kg.
  pub fn mass(&self) -> T
  {
    let walls = self.walls.iter()
      .fold(T::zero(), |sum, wall| sum + wall.mass());
    self.parts.iter().fold(walls, |sum, part| sum + part.mass)
  }

  /// The same stage with its origin `distance` m farther forward.
  pub fn moved_forward(&self, distance: T) -> Self
  {
    let mut moved = self.clone();
    for wall in &mut moved.walls
    {
      wall.aft_station = wall.aft_station + distance;
      wall.forward_station = wall.forward_station + distance;
    }
    for part in &mut moved.parts
    {
      part.position[0] = part.position[0] + distance;
    }
    moved
  }

  /// Particles with the shapes of the section they belong to. `section_at`
  /// gives the shapes at a station in m, or None where there are none.
  ///
  /// Mass, first moment, inertia and all integrals of the shapes are those of
  /// the description, except for the choices of section 5.1.
  pub fn particles<const N: usize>(
    &self,
    section_at: impl Fn(T) -> Option<BeamSection<T, N>>)
    -> Result<Vec<MassParticle<T, N>>, StarshipError>
  {
    let mut particles = Vec::new();
    let mut place = |station: T, mass: T, y: T, z: T, radius: T, count: usize| {
      let section = section_at(station)
        .ok_or(StarshipError::ShapesUndefined(station.to_f64()))?;
      for k in 0..count
      {
        let angle = T::from_f64(2.0) * T::pi() * T::from_f64(k as f64)
          / T::from_f64(count as f64);
        let point = section.point(
          y + radius * angle.sine(), z + radius * angle.cosine());
        particles.push(
          MassParticle::new(mass / T::from_f64(count as f64), &point)
            .map_err(StarshipError::FlexibleBody)?);
      }
      Ok(())
    };
    let half = T::from_f64(0.5);
    let gauss = half / T::from_f64(3.0).square_root();
    let zero = T::zero();
    for wall in &self.walls
    {
      let slices = (wall.length().to_f64() / LONGEST_SLICE).ceil().max(1.0);
      let slice = wall.length() / T::from_f64(slices);
      for i in 0..slices as usize
      {
        for offset in [half - gauss, half + gauss]
        {
          let along = slice * (T::from_f64(i as f64) + offset);
          let radius = wall.aft_radius + along / wall.length()
            * (wall.forward_radius - wall.aft_radius);
          let station = wall.aft_station + along;
          let all = half * slice * wall.mass_per_length(radius);
          let shield = all * wall.shield_mass_per_area * wall.shield_half_angle
            / (wall.shield_mass_per_area * wall.shield_half_angle
              + wall.mass_per_area * T::pi());
          place(station, all - shield, zero, zero, radius, RING_PARTICLES)?;
          if shield > zero
          {
            let count = T::from_f64(SHIELD_PARTICLES as f64);
            for k in 0..SHIELD_PARTICLES
            {
              let azimuth = wall.shield_half_angle
                * (T::from_f64((2 * k + 1) as f64) / count - T::one());
              place(station, shield / count, -radius * azimuth.sine(),
                radius * azimuth.cosine(), zero, 1)?;
            }
          }
        }
      }
    }
    for part in &self.parts
    {
      let count = if part.ring_radius > zero { RING_PARTICLES } else { 1 };
      let [station, y, z] = part.position;
      place(station, part.mass, y, z, part.ring_radius, count)?;
    }
    Ok(particles)
  }
}

/// `[y, z]` of a point `radius` m from the axis, equation (1.1).
pub fn lateral_position<T: RealField>(radius: T, azimuth: T) -> [T; 2]
{
  [-radius * azimuth.sine(), radius * azimuth.cosine()]
}

fn on_axis<T: RealField>(mass: T, station: T, ring_radius: T) -> Part<T>
{
  Part { mass, position: [station, T::zero(), T::zero()], ring_radius }
}

/// Side of half an ellipsoid of revolution, m^2: equation (5.2).
pub fn dome_area<T: RealField>(radius: T, depth: T) -> T
{
  let one = T::one();
  let ratio = depth / radius;
  if ratio >= one - T::from_f64(1.0e-6)
  {
    return T::from_f64(2.0) * T::pi() * radius * radius;
  }
  let eccentricity = (one - ratio * ratio).square_root();
  let inverse_tangent = ((one + eccentricity) / ratio).natural_logarithm();
  T::pi() * radius * radius
    * (one + ratio * ratio / eccentricity * inverse_tangent)
}

/// A dome as one ring at its centroid with its mean square radius: note,
/// section 5.1.
fn dome<T: RealField>(
  mass_per_area: T,
  radius: T,
  depth: T,
  edge_station: T,
  toward_nose: bool) -> Part<T>
{
  let distance = T::from_f64(DOME_CENTROID) * depth;
  let station = if toward_nose { edge_station + distance }
    else { edge_station - distance };
  on_axis(mass_per_area * dome_area(radius, depth), station,
    radius * T::from_f64(DOME_MEAN_SQUARE_RADIUS).square_root())
}

/// Spreads what is left of the dry mass over the walls: equation (5.1).
fn spread_the_rest<T: RealField>(
  model: &mut StageMassModel<T>,
  dry_mass: T) -> Result<(), StarshipError>
{
  let rest = dry_mass - model.mass();
  if !(rest >= T::zero())
  {
    return Err(StarshipError::PartsHeavierThanStage);
  }
  let area = model.walls.iter()
    .fold(T::zero(), |sum, wall| sum + wall.area());
  for wall in &mut model.walls
  {
    wall.mass_per_area = wall.mass_per_area + rest / area;
  }
  Ok(())
}

/// The point of the hinge line abreast of the centroid (height, radius) and the
/// distance from there to the centroid, m: equation (7.2).
pub(super) fn hinge_foot<T: RealField>(flap: &FlapData<T>) -> ([T; 2], T)
{
  let along = [
    flap.hinge_forward[0] - flap.hinge_aft[0],
    flap.hinge_forward[1] - flap.hinge_aft[1]];
  let to_centroid = [
    flap.centroid[0] - flap.hinge_aft[0],
    flap.centroid[1] - flap.hinge_aft[1]];
  let length = (along[0] * along[0] + along[1] * along[1]).square_root();
  let share = (to_centroid[0] * along[0] + to_centroid[1] * along[1])
    / (length * length);
  let distance = (to_centroid[1] * along[0] - to_centroid[0] * along[1])
    / length;
  (
    [
      flap.hinge_aft[0] + share * along[0],
      flap.hinge_aft[1] + share * along[1],
    ],
    distance,
  )
}

/// Walls between ascending stations with radii, all alike.
fn walls_along<T: RealField>(
  stations: &[T],
  radii: &[T],
  mass_per_area: T,
  is_cold: bool) -> Vec<WallSegment<T>>
{
  (1..stations.len()).map(|i| WallSegment
  {
    aft_station: stations[i - 1],
    forward_station: stations[i],
    aft_radius: radii[i - 1],
    forward_radius: radii[i],
    mass_per_area,
    shield_mass_per_area: T::zero(),
    shield_half_angle: T::zero(),
    is_cold,
  }).collect()
}

/// Outline of the ship without its flaps: stations in its own frame and radii,
/// m, with the nose in `nose_segments` pieces.
pub fn ship_outline<T: RealField>(
  ship: &ShipData<T>,
  nose_segments: usize) -> Result<(Vec<T>, Vec<T>), StarshipError>
{
  let nose = TangentOgive::new(ship.radius, ship.nose_length)?;
  let base = ship.station(ship.length - ship.nose_length);
  let mut stations = vec![ship.station(T::zero())];
  let mut radii = vec![ship.radius];
  for i in 0..=nose_segments
  {
    let distance = ship.nose_length
      * T::from_f64(i as f64 / nose_segments as f64);
    stations.push(base + distance);
    radii.push(nose.radius(distance));
  }
  Ok((stations, radii))
}

/// The ship without propellant and payload, stations in its own frame.
///
/// Fails when the parts weigh more than the stage.
pub fn ship_mass_model<T: RealField>(
  ship: &ShipData<T>,
  materials: &MaterialData<T>) -> Result<StageMassModel<T>, StarshipError>
{
  let tanks = ShipTanks::new(ship, materials)?;
  let skin = materials.wall_thickness * materials.steel_density;
  let (stations, radii) = ship_outline(ship, NOSE_SEGMENTS)?;
  let forward_dome = ship.station(ship.forward_dome_height);
  // The barrel is cold from the aft dome to the forward one.
  let barrel = [
    stations[0], tanks.aft_dome_station, forward_dome, stations[1]];
  let mut walls = Vec::new();
  for (pair, is_cold) in barrel.windows(2).zip([false, true, false])
  {
    walls.extend(walls_along(pair, &[ship.radius; 2], skin, is_cold));
  }
  walls.extend(walls_along(&stations[1..], &radii[1..], skin, false));

  let covered = walls.iter().fold(T::zero(), |sum, wall| sum + wall.area())
    * ship.heat_shield_half_angle / T::pi();
  for wall in &mut walls
  {
    wall.shield_mass_per_area = ship.heat_shield_mass / covered;
    wall.shield_half_angle = ship.heat_shield_half_angle;
  }

  let depth = ship.dome_depth;
  let mut parts = vec![
    dome(skin, ship.radius, depth, tanks.aft_dome_station, false),
    dome(skin, ship.radius, depth, tanks.common_dome_station, false),
    dome(skin, ship.radius, depth, forward_dome, true)];
  for header in [&tanks.oxygen_header, &tanks.methane_header]
  {
    // A spherical shell: 2/3 r^2 about every diameter.
    let area = T::from_f64(4.0) * T::pi() * header.radius * header.radius;
    parts.push(on_axis(skin * area, header.station,
      header.radius * T::from_f64(2.0 / 3.0).square_root()));
  }

  let (sea_level, vacuum) = (RaptorData::sea_level(), RaptorData::vacuum());
  let mut thrust = T::zero();
  for (places, engine) in [
    (&ship.sea_level_engines, &sea_level), (&ship.vacuum_engines, &vacuum)]
  {
    for place in places
    {
      let [y, z] = lateral_position(place.radius, place.azimuth);
      let height = place.exit_height + engine.center_of_mass_height;
      parts.push(Part
      {
        mass: engine.installed_mass,
        position: [ship.station(height), y, z],
        ring_radius: T::zero(),
      });
      thrust = thrust + engine.vacuum_thrust;
    }
  }
  parts.push(on_axis(
    T::from_f64(THRUST_STRUCTURE_PER_NEWTON) * thrust,
    tanks.aft_dome_station - depth,
    ship.vacuum_engines[0].radius));

  // The flaps half folded, both sides.
  for flap in [&ship.forward_flaps, &ship.aft_flaps]
  {
    let (foot, distance) = hinge_foot(flap);
    let [hinge_y, hinge_z] = lateral_position(foot[1], flap.hinge_azimuth);
    let folded =
      flap.plane_azimuth + T::from_f64(0.5) * flap.largest_deflection;
    let [out_y, out_z] = lateral_position(distance, folded);
    for side in [T::one(), -T::one()]
    {
      parts.push(Part
      {
        mass: flap.mass,
        position:
          [ship.station(foot[0]), side * (hinge_y + out_y), hinge_z + out_z],
        ring_radius: T::zero(),
      });
    }
  }
  let mut model = StageMassModel { walls, parts };
  spread_the_rest(&mut model, ship.dry_mass)?;
  Ok(model)
}

/// The payload as two solid disks that have the inertia of a cylinder which
/// fills the payload bay. Stations of the ship.
pub fn payload_mass_model<T: RealField>(ship: &ShipData<T>)
  -> StageMassModel<T>
{
  let half = T::from_f64(0.5);
  let top = ship.length - ship.nose_length;
  let middle = ship.station(half * (ship.payload_bay_height + top));
  let offset = half * (top - ship.payload_bay_height)
    / T::from_f64(3.0).square_root();
  // A beam has no points without mass.
  let stations = if ship.payload_mass == T::zero() { Vec::new() }
    else { vec![middle - offset, middle + offset] };
  let parts = stations.into_iter()
    .map(|station| on_axis(half * ship.payload_mass, station,
      ship.radius * half.square_root()))
    .collect();
  StageMassModel { walls: Vec::new(), parts }
}

/// What the header tanks hold, as points: a sphere of liquid does not turn with
/// its tank. Stations of the ship.
pub fn header_propellant_mass_model<T: RealField>(tanks: &ShipTanks<T>)
  -> StageMassModel<T>
{
  let parts = [&tanks.oxygen_header, &tanks.methane_header]
    .map(|tank| on_axis(tank.propellant_mass, tank.station, T::zero()));
  StageMassModel { walls: Vec::new(), parts: parts.to_vec() }
}

/// The booster without propellant, stations in its own frame.
///
/// Fails when the parts weigh more than the stage.
pub fn booster_mass_model<T: RealField>(
  booster: &BoosterData<T>,
  materials: &MaterialData<T>) -> Result<StageMassModel<T>, StarshipError>
{
  let tanks = BoosterTanks::new(booster, materials)?;
  let skin = materials.wall_thickness * materials.steel_density;
  let radii = [booster.radius; 2];
  let wall_top = booster.station(booster.wall_top_height);
  let truss_top = booster.station(booster.truss_top_height);
  let mut walls =
    walls_along(&[tanks.bottom_station, wall_top], &radii, skin, true);

  let engine = RaptorData::sea_level();
  let mut parts = vec![
    dome(skin, booster.radius, booster.common_dome_depth,
      tanks.common_dome_station, false),
    dome(skin, booster.radius, booster.forward_dome_depth, wall_top, true)];
  let mut thrust = T::zero();
  for place in &booster.engines
  {
    let [y, z] = lateral_position(place.radius, place.azimuth);
    let height = place.exit_height + engine.center_of_mass_height;
    parts.push(Part
    {
      mass: engine.installed_mass,
      position: [booster.station(height), y, z],
      ring_radius: T::zero(),
    });
    thrust = thrust + engine.vacuum_thrust;
  }
  // A plate, so a disk.
  parts.push(on_axis(
    T::from_f64(THRUST_STRUCTURE_PER_NEWTON) * thrust, tanks.bottom_station,
    booster.radius * T::from_f64(0.5).square_root()));
  for fin in &booster.grid_fins
  {
    let [y, z] = lateral_position(fin.radius, fin.azimuth);
    parts.push(Part
    {
      mass: fin.mass,
      position: [booster.station(fin.height), y, z],
      ring_radius: T::zero(),
    });
  }
  // The tube, on two Gauss points of either half.
  let tube_mass = skin * T::from_f64(2.0) * T::pi()
    * booster.transfer_tube_radius * tanks.tube_length;
  let quarter = T::from_f64(0.25);
  let offset = quarter / T::from_f64(3.0).square_root();
  for share in [
    quarter - offset, quarter + offset,
    T::from_f64(0.75) - offset, T::from_f64(0.75) + offset]
  {
    parts.push(on_axis(
      quarter * tube_mass, tanks.bottom_station + share * tanks.tube_length,
      booster.transfer_tube_radius));
  }
  let mut model = StageMassModel { walls: walls.clone(), parts };
  // The truss carries nothing but itself, so the rest goes to the tank wall.
  spread_the_rest(&mut model, booster.dry_mass - booster.truss_mass)?;
  walls = walls_along(&[wall_top, truss_top], &radii, T::zero(), false);
  let truss_area = walls[0].area();
  walls[0].mass_per_area = booster.truss_mass / truss_area;
  model.walls.extend(walls);
  Ok(model)
}

#[cfg(test)]
mod tests
{
  use super::*;
  use core::f64::consts::PI;
  use cosmos_dynamics::flexible_body::ShapeIntegrals;

  fn rigid(model: &StageMassModel<f64>) -> ShapeIntegrals<f64, 0>
  {
    ShapeIntegrals::from_particles(
      &model.particles(|x| Some(BeamSection::undeformed(x))).unwrap())
  }

  fn close(found: f64, expected: f64, tolerance: f64)
  {
    assert!((found / expected - 1.0).abs() < tolerance,
      "{found} instead of {expected}");
  }

  fn stages() -> [(StageMassModel<f64>, f64); 2]
  {
    let materials = MaterialData::published();
    let (ship, booster) = (ShipData::version_3(), BoosterData::version_3());
    [
      (ship_mass_model(&ship, &materials).unwrap(), ship.dry_mass),
      (booster_mass_model(&booster, &materials).unwrap(), booster.dry_mass)]
  }

  /// Both the description and its particles weigh what the stage weighs.
  #[test]
  fn the_parts_add_up_to_the_dry_mass()
  {
    for (model, dry_mass) in stages()
    {
      close(model.mass(), dry_mass, 1.0e-13);
      close(rigid(&model).mass, dry_mass, 1.0e-13);
      assert!(model.walls.iter().all(|wall| wall.mass_per_area > 0.0));
    }
  }

  /// Walls touch, and nothing but the two sides of the engines and the fins
  /// lies off the plane of symmetry: no product of inertia with y.
  #[test]
  fn the_stages_are_symmetric()
  {
    for (model, _) in stages()
    {
      for pair in model.walls.windows(2)
      {
        assert_eq!(pair[0].forward_station, pair[1].aft_station);
      }
      let sums = rigid(&model);
      let scale = sums.inertia[1][1];
      assert!(sums.first_moment[1].abs() < 1.0e-12 * sums.first_moment[0]);
      assert!(sums.inertia[0][1].abs() < 1.0e-12 * scale);
      assert!(sums.inertia[1][2].abs() < 1.0e-12 * scale);
      // The shield, or the third fin, pulls the centre of mass to windward.
      assert!(sums.first_moment[2] > 0.0);
      assert!(sums.first_moment[2] < 0.2 * sums.mass);
    }
  }

  /// The wall integrals against a fine grid on its surface, shield included.
  #[test]
  fn particles_have_the_integrals_of_the_wall()
  {
    let wall = WallSegment
    {
      aft_station: 3.0, forward_station: 14.0, aft_radius: 4.5,
      forward_radius: 2.0, mass_per_area: 40.0, shield_mass_per_area: 12.0,
      shield_half_angle: 1.8, is_cold: false,
    };
    let sums = rigid(&StageMassModel { walls: vec![wall], parts: vec![] });
    let (rows, columns) = (400, 720);
    let slant = (1.0_f64 + (2.5_f64 / 11.0).powi(2)).sqrt();
    let mut grid = [0.0; 6];
    for i in 0..rows
    {
      let x = 11.0 * (i as f64 + 0.5) / rows as f64;
      let r = 4.5 - 2.5 * x / 11.0;
      for k in 0..columns
      {
        let azimuth = PI * ((2 * k + 1) as f64 / columns as f64 - 1.0);
        let shield = if azimuth.abs() < 1.8 { 12.0 } else { 0.0 };
        let mass = (40.0 + shield) * slant * r * 11.0 / rows as f64
          * 2.0 * PI / columns as f64;
        let (x, z) = (x + 3.0, r * azimuth.cos());
        let y = -r * azimuth.sin();
        for (sum, term) in grid.iter_mut().zip([
          1.0, x, z, y * y + z * z, x * x + z * z, x * z])
        {
          *sum += mass * term;
        }
      }
    }
    // Seven points stand for the shield: its first moment comes out larger by
    // u / sin u = 1.011 with u = 1.8 / 7.
    close(sums.mass, grid[0], 2.0e-3);
    close(sums.first_moment[0], grid[1], 2.0e-3);
    close(sums.first_moment[2], grid[2], 1.2e-2);
    close(sums.inertia[0][0], grid[3], 2.0e-3);
    close(sums.inertia[1][1], grid[4], 2.0e-3);
    close(-sums.inertia[0][2], grid[5], 1.2e-2);
    close(wall.mass(), grid[0], 2.0e-3);
  }

  /// Archimedes for the sphere, the disk for a flat dome, and quadrature of the
  /// meridian between them.
  #[test]
  fn dome_areas()
  {
    close(dome_area(2.0, 2.0), 8.0 * PI, 1.0e-15);
    close(dome_area(2.0, 1.99999), 8.0 * PI, 1.0e-4);
    close(dome_area(2.0, 1.0e-9), 4.0 * PI, 1.0e-12);
    let (radius, depth, count) = (4.5_f64, 2.25_f64, 20_000);
    let (mut area, mut first, mut second) = (0.0, 0.0, 0.0);
    for i in 0..count
    {
      let t = 0.5 * PI * (i as f64 + 0.5) / count as f64;
      let ring = 2.0 * PI * radius * t.cos() * 0.5 * PI / count as f64
        * (radius * t.sin()).hypot(depth * t.cos());
      area += ring;
      first += ring * depth * t.sin();
      second += ring * (radius * t.cos()).powi(2);
    }
    close(dome_area(radius, depth), area, 1.0e-8);
    close(first / area / depth, DOME_CENTROID, 0.02);
    close(second / area / radius / radius, DOME_MEAN_SQUARE_RADIUS, 1.0e-3);
  }

  /// Parts whose masses, places and inertias follow from the data alone: the
  /// engines of the booster, the shells of the ship's header tanks and the
  /// methane tube.
  #[test]
  fn parts_have_the_inertia_of_their_bodies()
  {
    let part_of = |parts: Vec<Part<f64>>| {
      rigid(&StageMassModel { walls: vec![], parts })
    };
    let [(ship, _), (booster, _)] = stages();
    let engines = part_of(booster.parts.iter().copied()
      .filter(|part| part.mass == 1720.0).collect());
    close(engines.mass, 33.0 * 1720.0, 1.0e-14);
    // Exits at -0.5, -0.2 and 0 m, centres 1.6 m above them, O at the mean of
    // the gimbals.
    let gimbals = 2.58 - (10.0 * 0.2 + 3.0 * 0.5) / 13.0;
    close(engines.first_moment[0],
      1720.0 * (33.0 * (1.6 - gimbals) - 3.0 * 0.5 - 10.0 * 0.2), 1.0e-12);

    let skin = 3.97e-3 * 7900.0;
    for (volume, station) in [(19.0_f64, 46.494), (17.0, 43.244)]
    {
      let radius = (0.75 * volume / PI).cbrt();
      let shell = part_of(ship.parts.iter().copied()
        .filter(|part| (part.position[0] - station).abs() < 1.0e-3).collect());
      close(shell.mass, 4.0 * PI * radius * radius * skin, 1.0e-12);
      let about_diameter = 2.0 / 3.0 * shell.mass * radius * radius;
      let center = shell.first_moment[0] / shell.mass;
      close(shell.inertia[0][0], about_diameter, 1.0e-12);
      // A flat ring has half of that across: note, section 5.1.
      close(shell.inertia[1][1] - shell.mass * center * center,
        0.5 * about_diameter, 1.0e-9);
    }

    let tube = part_of(booster.parts.iter().copied()
      .filter(|part| part.ring_radius == 1.5).collect());
    // Its length is that of the methane in it, 133,527 kg.
    let length = 133_527.0 / 446.1 / (PI * 1.5 * 1.5);
    let center = tube.first_moment[0] / tube.mass;
    close(tube.mass, 2.0 * PI * 1.5 * length * skin, 1.0e-5);
    close(center, 2.7 - gimbals + 0.5 * length, 1.0e-5);
    close(tube.inertia[0][0], tube.mass * 1.5 * 1.5, 1.0e-12);
    close(tube.inertia[1][1] - tube.mass * center * center,
      tube.mass * (0.5 * 1.5 * 1.5 + length * length / 12.0), 1.0e-5);
  }

  /// The tiles weigh 10.4 t and pull to windward like an arc of 210 degrees:
  /// its centroid is at `r sin(psi) / psi`.
  #[test]
  fn the_heat_shield_has_its_mass_and_its_side()
  {
    let data = ShipData::<f64>::version_3();
    let [(ship, _), _] = stages();
    let shield: f64 = ship.walls.iter().map(|wall| {
      wall.area() * wall.shield_mass_per_area * wall.shield_half_angle / PI
    }).sum();
    close(shield, 10.4e3, 1.0e-13);
    let sums = rigid(&StageMassModel { walls: ship.walls, parts: vec![] });
    let nose = TangentOgive::new(4.5, 13.7).unwrap();
    let base = 38.4;
    let (mut side, mut moment) = (0.0, 0.0);
    let count = 20_000;
    let length = (base + 13.7) / count as f64;
    for i in 0..count
    {
      let x = (i as f64 + 0.5) * length;
      let radius = |x: f64| nose.radius(x - base);
      let slope = (radius(x + 1.0e-4) - radius(x - 1.0e-4)) / 2.0e-4;
      let area = 2.0 * PI * radius(x) * length * (1.0 + slope * slope).sqrt();
      side += area;
      moment += area * radius(x);
    }
    let half = data.heat_shield_half_angle;
    // Seven points stand for the arc, 1.1 % too far out.
    close(sums.first_moment[2],
      10.4e3 / side * moment * half.sin() / half, 1.5e-2);
  }

  /// Steel that touches liquid is cold, the skirt, the bays, the nose and the
  /// truss are not.
  #[test]
  fn the_wall_is_cold_where_the_liquid_is()
  {
    let materials = MaterialData::published();
    let [(ship, _), (booster, _)] = stages();
    let ship_tanks =
      ShipTanks::new(&ShipData::version_3(), &materials).unwrap();
    let ends = [
      (ship, ship_tanks.aft_dome_station, 31.4 - 2.58),
      (booster, 2.7 - 2.3108, 69.3 - 2.3108)];
    for (model, bottom, top) in ends
    {
      let cold: Vec<_> =
        model.walls.iter().filter(|wall| wall.is_cold).collect();
      assert_eq!(cold.len(), 1);
      assert!((cold[0].aft_station - bottom).abs() < 1.0e-4);
      assert!((cold[0].forward_station - top).abs() < 1.0e-4);
    }
  }

  /// The foot of the perpendicular on a hinge: the connecting line is
  /// perpendicular to it and has the distance's length.
  #[test]
  fn hinge_feet()
  {
    let ship = ShipData::<f64>::version_3();
    for flap in [&ship.forward_flaps, &ship.aft_flaps]
    {
      let (foot, distance) = hinge_foot(flap);
      let arm = [flap.centroid[0] - foot[0], flap.centroid[1] - foot[1]];
      let hinge = [flap.hinge_forward[0] - flap.hinge_aft[0],
        flap.hinge_forward[1] - flap.hinge_aft[1]];
      assert!((arm[0] * hinge[0] + arm[1] * hinge[1]).abs() < 1.0e-12);
      close(arm[0].hypot(arm[1]), distance, 1.0e-14);
      assert!(distance > 0.0 && distance < flap.reach);
    }
  }

  /// A solid cylinder: m (3 r^2 + h^2) / 12 across, m r^2 / 2 along.
  #[test]
  fn the_payload_turns_like_a_cylinder()
  {
    let ship = ShipData::<f64>::version_3();
    let sums = rigid(&payload_mass_model(&ship));
    let height = ship.length - ship.nose_length - ship.payload_bay_height;
    let center = sums.first_moment[0] / sums.mass;
    close(sums.mass, 100.0e3, 1.0e-14);
    close(sums.inertia[0][0], 100.0e3 * 4.5 * 4.5 / 2.0, 1.0e-12);
    close(sums.inertia[1][1] - sums.mass * center * center,
      100.0e3 * (3.0 * 4.5 * 4.5 + height * height) / 12.0, 1.0e-10);
    close(center, 32.9 + 0.5 * height - 2.58, 1.0e-12);
  }

  #[test]
  fn a_stage_lighter_than_its_parts_is_refused()
  {
    let materials = MaterialData::<f64>::published();
    let light = ShipData { dry_mass: 40.0e3, ..ShipData::version_3() };
    assert_eq!(ship_mass_model(&light, &materials),
      Err(StarshipError::PartsHeavierThanStage));
    let light = BoosterData { dry_mass: 1.0e5, ..BoosterData::version_3() };
    assert_eq!(booster_mass_model(&light, &materials),
      Err(StarshipError::PartsHeavierThanStage));
  }

  /// Moving a stage changes its first moment by mass times distance, and
  /// shapes that end short of a part are reported with its station.
  #[test]
  fn stages_move_and_missing_shapes_are_reported()
  {
    let [(ship, _), _] = stages();
    let (here, there) = (rigid(&ship), rigid(&ship.moved_forward(70.0)));
    close(there.first_moment[0] - here.first_moment[0], 70.0 * here.mass,
      1.0e-12);
    let result = ship.particles::<0>(|x| {
      (x < 40.0).then(|| BeamSection::undeformed(x))
    });
    assert!(matches!(result, Err(StarshipError::ShapesUndefined(x))
      if x >= 40.0 && x < 50.0));
  }
}
