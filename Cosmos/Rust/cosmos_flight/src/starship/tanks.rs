//! Where the tanks are, from what they hold. Note, section 4.
//!
//! No public drawing gives the domes. The wall, the upper dome and the volumes
//! of the propellants do: the common dome and the bottom follow from them.
//!
//! C++ twin: `Flight/Starship/Tanks.h`.

use cosmos_dynamics::propellant_slosh::TankGeometry;
use cosmos_numerical::field::RealField;

use super::data::{BoosterData, MaterialData, RaptorData, ShipData};
use super::outline::TangentOgive;
use super::StarshipError;

/// A tank between two flat or domed ends in the frame of its stage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlacedTank<T: RealField>
{
  /// Of the lowest point, m.
  pub bottom_station: T,
  pub geometry: TankGeometry<T>,
  /// At lift-off, kg.
  pub propellant_mass: T,
}

/// A sphere on the axis, filled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeaderTank<T>
{
  /// Of the centre, m.
  pub station: T,
  /// m.
  pub radius: T,
  /// kg.
  pub propellant_mass: T,
}

/// The tanks of the ship, stations in its own frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShipTanks<T: RealField>
{
  /// Of the edge of the aft dome, m.
  pub aft_dome_station: T,
  /// Of the edge of the dome between the liquids, m.
  pub common_dome_station: T,
  /// The dome that hangs into the top of the oxygen is replaced by a flat lid
  /// that leaves the same volume: equation (4.4).
  pub oxygen: PlacedTank<T>,
  pub methane: PlacedTank<T>,
  pub oxygen_header: HeaderTank<T>,
  pub methane_header: HeaderTank<T>,
}

fn cylinder_area<T: RealField>(radius: T) -> T
{
  T::pi() * radius * radius
}

/// Volume of half an ellipsoid of revolution, m^3.
fn dome_volume<T: RealField>(radius: T, depth: T) -> T
{
  T::from_f64(2.0 / 3.0) * cylinder_area(radius) * depth
}

fn sphere_radius<T: RealField>(volume: T) -> T
{
  (T::from_f64(0.75) * volume / T::pi()).power(T::from_f64(1.0 / 3.0))
}

/// Oxygen and methane of `mass` kg at the mixture ratio.
pub fn split_propellant<T: RealField>(mass: T, mixture_ratio: T) -> [T; 2]
{
  let methane = mass / (T::one() + mixture_ratio);
  [mass - methane, methane]
}

impl<T: RealField> ShipTanks<T>
{
  /// Equations (4.1) to (4.5). Fails when the propellant does not fit.
  pub fn new(ship: &ShipData<T>, materials: &MaterialData<T>)
    -> Result<Self, StarshipError>
  {
    let (zero, one) = (T::zero(), T::one());
    let two_thirds = T::from_f64(2.0 / 3.0);
    if !(ship.ullage_fraction >= zero && ship.ullage_fraction < one)
      || !(ship.dome_depth >= zero) || !(ship.header_propellant_mass >= zero)
    {
      return Err(StarshipError::InvalidTankData);
    }

    // The header tanks are filled to the same level: equation (4.2).
    let full_oxygen = ship.oxygen_header_volume * materials.oxygen_density;
    let full_methane = ship.methane_header_volume * materials.methane_density;
    let fill = ship.header_propellant_mass / (full_oxygen + full_methane);
    if !(fill <= one)
    {
      return Err(StarshipError::PropellantDoesNotFit);
    }
    let nose = TangentOgive::new(ship.radius, ship.nose_length)?;
    let nose_base = ship.station(ship.length - ship.nose_length);
    let oxygen_radius = sphere_radius(ship.oxygen_header_volume);
    let oxygen_header = HeaderTank
    {
      station: nose_base + nose.distance_of_inscribed_sphere(oxygen_radius)?,
      radius: oxygen_radius,
      propellant_mass: fill * full_oxygen,
    };
    let methane_radius = sphere_radius(ship.methane_header_volume);
    let methane_header = HeaderTank
    {
      station: oxygen_header.station - oxygen_radius - methane_radius,
      radius: methane_radius,
      propellant_mass: fill * full_methane,
    };

    let mixture_ratio = RaptorData::<T>::sea_level().mixture_ratio;
    let [oxygen, methane] =
      split_propellant(ship.propellant_mass, mixture_ratio);
    let oxygen_mass = oxygen - oxygen_header.propellant_mass;
    let methane_mass = methane - methane_header.propellant_mass;

    let area = cylinder_area(ship.radius);
    let filled = one - ship.ullage_fraction;
    let oxygen_volume = oxygen_mass / materials.oxygen_density / filled;
    let methane_volume = methane_mass / materials.methane_density / filled;
    let depth = ship.dome_depth;
    // Two domes and a barrel hold the methane, equation (4.3); the oxygen
    // gains below what it loses above.
    let methane_barrel = methane_volume / area
      - T::from_f64(2.0) * two_thirds * depth;
    let oxygen_barrel = oxygen_volume / area - two_thirds * depth;
    let common_dome_station =
      ship.station(ship.forward_dome_height) - methane_barrel;
    let aft_dome_station = common_dome_station - oxygen_volume / area;
    if !(aft_dome_station - depth > ship.station(zero))
    {
      return Err(StarshipError::PropellantDoesNotFit);
    }
    Ok(Self
    {
      aft_dome_station,
      common_dome_station,
      oxygen: PlacedTank
      {
        bottom_station: aft_dome_station - depth,
        geometry: TankGeometry::new(ship.radius, depth, oxygen_barrel, zero)
          .map_err(StarshipError::Tank)?,
        propellant_mass: oxygen_mass,
      },
      methane: PlacedTank
      {
        bottom_station: common_dome_station - depth,
        geometry: TankGeometry::new(ship.radius, depth, methane_barrel, depth)
          .map_err(StarshipError::Tank)?,
        propellant_mass: methane_mass,
      },
      oxygen_header,
      methane_header,
    })
  }
}

/// The tanks of the booster, stations in its own frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoosterTanks<T: RealField>
{
  /// Of the plate on which the oxygen stands, m.
  pub bottom_station: T,
  /// Of the edge of the dome between the liquids, m.
  pub common_dome_station: T,
  /// Radii of the ring of oxygen around the tube, m.
  pub oxygen_radii: [T; 2],
  /// Of a flat lid that leaves the volume of the oxygen tank, over the bottom,
  /// m: equation (4.7).
  pub oxygen_height: T,
  /// At lift-off, kg.
  pub oxygen_mass: T,
  /// The tank above the common dome.
  pub methane: PlacedTank<T>,
  /// Length of the tube that holds as much as is below the methane tank, m.
  pub tube_length: T,
  /// In the full tube, kg.
  pub tube_mass: T,
  /// Share left free in both tanks at lift-off.
  pub ullage_fraction: T,
}

impl<T: RealField> BoosterTanks<T>
{
  /// Equations (4.6) to (4.9): the dome is where both tanks are equally full.
  /// Fails when the propellant does not fit.
  pub fn new(booster: &BoosterData<T>, materials: &MaterialData<T>)
    -> Result<Self, StarshipError>
  {
    let (zero, one) = (T::zero(), T::one());
    let (outer, inner) = (booster.radius, booster.transfer_tube_radius);
    if !(inner >= zero && inner < outer) || !(booster.common_dome_depth >= zero)
    {
      return Err(StarshipError::InvalidTankData);
    }
    let mixture_ratio = RaptorData::<T>::sea_level().mixture_ratio;
    let [oxygen_mass, methane_mass] =
      split_propellant(booster.propellant_mass, mixture_ratio);
    let oxygen_volume = oxygen_mass / materials.oxygen_density;
    let methane_volume = methane_mass / materials.methane_density;

    let bottom_station = booster.station(booster.thrust_plate_height);
    let wall_top = booster.station(booster.wall_top_height);
    let area = cylinder_area(outer);
    let tube_area = cylinder_area(inner);
    let ring_area = area - tube_area;
    let common_dome = dome_volume(outer, booster.common_dome_depth);
    // The part of the common dome outside the tube, equation (4.6).
    let open = one - tube_area / area;
    let common_dome_ring = common_dome * open * open.square_root();
    let capacity = area * (wall_top - bottom_station)
      + dome_volume(outer, booster.forward_dome_depth);
    let filled = (oxygen_volume + methane_volume) / capacity;
    if !(filled <= one)
    {
      return Err(StarshipError::PropellantDoesNotFit);
    }
    let edge_height =
      (oxygen_volume / filled + common_dome_ring) / ring_area;
    let common_dome_station = bottom_station + edge_height;
    let tube_length = if inner > zero
    {
      edge_height - (common_dome - common_dome_ring) / tube_area
    }
    else
    {
      zero
    };
    let tube_mass = tube_area * tube_length * materials.methane_density;
    Ok(Self
    {
      bottom_station,
      common_dome_station,
      oxygen_radii: [inner, outer],
      oxygen_height: oxygen_volume / filled / ring_area,
      oxygen_mass,
      methane: PlacedTank
      {
        bottom_station: common_dome_station - booster.common_dome_depth,
        geometry: TankGeometry::new(
          outer, booster.common_dome_depth, wall_top - common_dome_station,
          booster.forward_dome_depth).map_err(StarshipError::Tank)?,
        propellant_mass: methane_mass - tube_mass,
      },
      tube_length,
      tube_mass,
      ullage_fraction: one - filled,
    })
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use core::f64::consts::PI;
  use cosmos_dynamics::propellant_slosh::TankGeometry;

  fn ship() -> (ShipData<f64>, MaterialData<f64>, ShipTanks<f64>)
  {
    let (ship, materials) = (ShipData::version_3(), MaterialData::published());
    (ship, materials, ShipTanks::new(&ship, &materials).unwrap())
  }

  fn booster() -> (BoosterData<f64>, MaterialData<f64>, BoosterTanks<f64>)
  {
    let (booster, materials) =
      (BoosterData::version_3(), MaterialData::published());
    (booster, materials, BoosterTanks::new(&booster, &materials).unwrap())
  }

  /// Volumes counted slice by slice from the domes themselves, not from the
  /// formulas: at every height the area inside the wall belongs to one liquid.
  #[test]
  fn the_ship_tanks_hold_the_propellant()
  {
    let (data, materials, tanks) = ship();
    let depth = data.dome_depth;
    let slices = 400_000;
    let (low, high) = (0.0, 40.0);
    let step = (high - low) / slices as f64;
    // area below a dome with its edge at `edge` and its bottom `depth` lower,
    // seen from inside it
    let inside = |x: f64, edge: f64| {
      if x >= edge { 1.0 }
      else { (1.0 - ((edge - x) / depth).powi(2)).max(0.0) }
    };
    let (mut oxygen, mut methane) = (0.0, 0.0);
    for i in 0..slices
    {
      let x = low + (i as f64 + 0.5) * step;
      let over_aft = inside(x, tanks.aft_dome_station);
      let over_common = inside(x, tanks.common_dome_station);
      let forward_edge = data.station(data.forward_dome_height);
      let under_forward = if x <= forward_edge { 1.0 }
        else { (1.0 - ((x - forward_edge) / depth).powi(2)).max(0.0) };
      let area = PI * data.radius * data.radius * step;
      oxygen += area * (over_aft - over_common);
      methane += area * (over_common + under_forward - 1.0).max(0.0);
    }
    for (volume, tank, density) in [
      (oxygen, &tanks.oxygen, materials.oxygen_density),
      (methane, &tanks.methane, materials.methane_density)]
    {
      assert!((tank.geometry.capacity() / volume - 1.0).abs() < 1.0e-6);
      let filled = tank.propellant_mass / density / volume;
      assert!((filled - 0.97).abs() < 1.0e-6, "{filled}");
    }
    let total = tanks.oxygen.propellant_mass + tanks.methane.propellant_mass
      + tanks.oxygen_header.propellant_mass
      + tanks.methane_header.propellant_mass;
    assert!((total - 1.6e6).abs() < 1.0e-6);
  }

  /// The two domes that were not used agree with photographs. The common one:
  /// its ring is 1.106 m above the edge and centred 22.9 m above the skirt,
  /// and the collar at 21.5 m, half a metre either way. The aft one: 6 m, 1.5 m
  /// either way. [RW-TANKS, GH-DIM]
  #[test]
  fn the_domes_of_the_ship_are_where_photographs_have_them()
  {
    let (data, _, tanks) = ship();
    let height = |station: f64| station + data.gimbal_plane_height;
    let common = height(tanks.common_dome_station);
    assert!((common - 21.8).abs() < 0.5, "{common}");
    let aft = height(tanks.aft_dome_station);
    assert!((aft - 6.0).abs() < 0.5, "{aft}");
    // Room for engines of 2.9 m below the dome, and at 3.2 m from the axis for
    // those of 4.4 m to end a few centimetres inside it.
    let bottom = height(tanks.oxygen.bottom_station);
    assert!(bottom > 2.9 + 0.5, "{bottom}");
    let over_vacuum_engine =
      aft - data.dome_depth * (1.0 - (3.2_f64 / 4.5).powi(2)).sqrt();
    assert!((over_vacuum_engine - 4.4).abs() < 0.1, "{over_vacuum_engine}");
  }

  #[test]
  fn the_header_tanks_fit_the_nose()
  {
    let (data, _, tanks) = ship();
    let base = data.station(data.length - data.nose_length);
    let nose = TangentOgive::new(data.radius, data.nose_length).unwrap();
    for tank in [tanks.oxygen_header, tanks.methane_header]
    {
      let clearance = (0..=1000).map(|i| {
        let x = base + 13.7 * i as f64 / 1000.0;
        nose.radius(x - base).hypot(x - tank.station) - tank.radius
      }).fold(f64::INFINITY, f64::min);
      assert!(clearance > -1.0e-4, "{clearance}");
      let bay = data.station(data.payload_bay_height);
      assert!(tank.station - tank.radius > bay);
    }
    assert!((tanks.oxygen_header.station
      - tanks.oxygen_header.radius - tanks.methane_header.radius
      - tanks.methane_header.station).abs() < 1.0e-12);
    let total = tanks.oxygen_header.propellant_mass
      + tanks.methane_header.propellant_mass;
    assert!((total - 30_650.0).abs() < 1.0e-9);
  }

  /// The three volumes of the booster add up to its inside, and each liquid
  /// fills the same share.
  #[test]
  fn the_booster_tanks_hold_the_propellant()
  {
    let (data, materials, tanks) = booster();
    let ring = PI * (4.5_f64.powi(2) - 1.5_f64.powi(2));
    let oxygen = ring * tanks.oxygen_height;
    let tube = PI * 1.5_f64.powi(2) * tanks.tube_length;
    let inside = PI * 4.5_f64.powi(2) * (69.3 - 2.7)
      + 2.0 / 3.0 * PI * 4.5_f64.powi(2) * 1.9;
    let sum = oxygen + tube + tanks.methane.geometry.capacity();
    assert!((sum / inside - 1.0).abs() < 1.0e-12, "{sum} {inside}");

    let oxygen_share = tanks.oxygen_mass / materials.oxygen_density / oxygen;
    let methane_share = (tanks.methane.propellant_mass + tanks.tube_mass)
      / materials.methane_density / (tube + tanks.methane.geometry.capacity());
    assert!((oxygen_share - methane_share).abs() < 1.0e-12);
    assert!((oxygen_share + tanks.ullage_fraction - 1.0).abs() < 1.0e-12);
    // Sutton, p. 196: usually 3 to 10 percent.
    assert!(tanks.ullage_fraction > 0.03 && tanks.ullage_fraction < 0.10);
    let total = tanks.oxygen_mass + tanks.methane.propellant_mass
      + tanks.tube_mass;
    assert!((total - data.propellant_mass).abs() < 1.0e-6);
    // Reported: a tube about 50 m tall [NSF, through GH-DIM].
    assert!((tanks.tube_length - 45.0).abs() < 5.0, "{}", tanks.tube_length);
  }

  /// Volume of the oxygen under the dome, by slices.
  #[test]
  fn the_flat_lid_leaves_the_volume_of_the_domed_tank()
  {
    let (data, _, tanks) = booster();
    let edge = tanks.common_dome_station - tanks.bottom_station;
    let slices = 200_000;
    let step = edge / slices as f64;
    let mut volume = 0.0;
    for i in 0..slices
    {
      let below_edge = edge - (i as f64 + 0.5) * step;
      // radius inside which the dome has already begun
      let taken = 4.5 * (1.0 - (below_edge / data.common_dome_depth).powi(2))
        .max(0.0).sqrt();
      let inner = taken.max(1.5);
      volume += PI * (4.5_f64.powi(2) - inner * inner) * step;
    }
    let ring = PI * (4.5_f64.powi(2) - 1.5_f64.powi(2));
    assert!((ring * tanks.oxygen_height / volume - 1.0).abs() < 1.0e-6);
  }

  #[test]
  fn too_much_propellant_is_refused()
  {
    let (data, materials, _) = ship();
    let heavy = ShipData { propellant_mass: 2.0e6, ..data };
    assert_eq!(ShipTanks::new(&heavy, &materials),
      Err(StarshipError::PropellantDoesNotFit));
    let headers = ShipData { header_propellant_mass: 40.0e3, ..data };
    assert_eq!(ShipTanks::new(&headers, &materials),
      Err(StarshipError::PropellantDoesNotFit));
    let in_percent = ShipData { ullage_fraction: 3.0, ..data };
    assert_eq!(ShipTanks::new(&in_percent, &materials),
      Err(StarshipError::InvalidTankData));
    let (data, materials, _) = booster();
    let heavy = BoosterData { propellant_mass: 4.0e6, ..data };
    assert_eq!(BoosterTanks::new(&heavy, &materials),
      Err(StarshipError::PropellantDoesNotFit));
  }

  #[test]
  fn a_booster_without_a_tube_has_two_plain_tanks()
  {
    let (data, materials, _) = booster();
    let plain = BoosterData { transfer_tube_radius: 0.0, ..data };
    let tanks = BoosterTanks::new(&plain, &materials).unwrap();
    assert_eq!((tanks.tube_length, tanks.tube_mass), (0.0, 0.0));
    let oxygen = TankGeometry::upright_cylinder(4.5, tanks.oxygen_height)
      .unwrap().capacity();
    let share = tanks.oxygen_mass / materials.oxygen_density / oxygen;
    assert!((share + tanks.ullage_fraction - 1.0).abs() < 1.0e-12);
  }
}
