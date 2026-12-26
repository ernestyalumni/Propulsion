//! One flexible vehicle: what it is made of, checked once, and arranged so that
//! a step of the flight reads it without repeating work. Note, sections 2 to 4.
//!
//! C++ twin: `Flight/Simulation/FlightVehicle.h`.

use cosmos_aerodynamics::body_loads::BodyAerodynamics;
use cosmos_aerodynamics::flap::FlapSurface;
use cosmos_aerodynamics::grid_fin::GridFin;
use cosmos_aerodynamics::stagnation_heating::StagnationPoint;
use cosmos_aerodynamics::strip::{AerodynamicStrip, EndFace};
use cosmos_dynamics::attitude_control::{
  EngineCluster, EngineMount, PulsedJets, ENGINE_CAPACITY,
};
use cosmos_dynamics::flexible_body::{
  BeamSection, MassMatrixFactorization, MassParticle, ShapeIntegrals,
  StructuralModel,
};
use cosmos_dynamics::gimbal::{GimbalActuator, GimbalAngles};
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::Vector3;
use cosmos_propulsion::liquid_engine::flight_engine::{
  engine_output, FlightEngine,
};

use super::surface_actuator::SurfaceActuator;
use super::tank::{FlightTank, TankParts};
use super::vehicle_shapes::VehicleShapes;
use super::FlightVehicleError;
use crate::guidance::engine_capability::EngineCapability;

/// Most tanks of one vehicle, header tanks included.
pub const TANK_CAPACITY: usize = 6;
/// Most different stations of gimbal points.
pub const ENGINE_SECTION_CAPACITY: usize = 4;
/// Most aerodynamic strips along the body.
pub const STRIP_CAPACITY: usize = 48;
/// Most flat faces across the body: base, interstage ring, blunt top.
pub const END_FACE_CAPACITY: usize = 4;
/// Most flaps and grid fins together.
pub const SURFACE_CAPACITY: usize = 8;
/// Most stations at which the bending moment is recorded.
pub const LOAD_STATION_CAPACITY: usize = 32;

/// The tanks an engine draws from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PropellantFeed
{
  /// Index into the tanks of the vehicle.
  pub oxidizer_tank: usize,
  pub fuel_tank: usize,
}

/// An engine and how it is mounted, as given to the builder.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineInstallation<T: RealField>
{
  pub engine: FlightEngine<T>,
  /// From O in the undeformed vehicle, m. The thrust acts here.
  pub gimbal_point: Vector3<T>,
  /// None for an engine that does not turn.
  pub actuator: Option<GimbalActuator<T>>,
  /// The direction of an engine that does not turn; ignored for one that does.
  pub fixed_angles: GimbalAngles<T>,
  /// From the gimbal point back to the exit plane, m.
  pub exit_distance: T,
  /// The tanks used unless the settings of a phase ask for the landing tanks.
  pub main_feed: PropellantFeed,
  /// Header tanks, or the main tanks again.
  pub landing_feed: PropellantFeed,
}

/// The surfaces the aerodynamics know.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ControlSurfaceGeometry<T>
{
  Flap(FlapSurface<T>),
  GridFin(GridFin<T>),
}

/// A flap or a fin with its actuator and the section that carries it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ControlSurface<T: RealField>
{
  pub geometry: ControlSurfaceGeometry<T>,
  /// Station of the section that takes its load and carries it along, m.
  pub attachment_station: T,
  pub actuator: SurfaceActuator<T>,
}

/// A flat face, and the engines that fire through it, if any.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EndFaceInstallation<T>
{
  pub face: EndFace<T>,
  /// The gimbal station of the engines whose jets leave through this face. The
  /// pressure on a base changes with their thrust.
  pub engine_station: Option<T>,
}

/// The outer surface, as given to the builder.
#[derive(Clone, Debug, PartialEq)]
pub struct AerodynamicParts<T: RealField>
{
  pub body: BodyAerodynamics<T>,
  /// From the tail to the nose, without overlap.
  pub strips: Vec<AerodynamicStrip<T>>,
  pub end_faces: Vec<EndFaceInstallation<T>>,
  pub surfaces: Vec<ControlSurface<T>>,
  /// The hottest point, for the record of heating. It acts on nothing.
  pub stagnation_point: Option<StagnationPoint<T>>,
  /// K. The skin has the temperature of an insulated wall, but not more.
  pub maximum_wall_temperature: T,
}

/// Thrusters for attitude in coast, as a pure couple on one section.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReactionJets<T: RealField>
{
  /// m.
  pub station: T,
  pub jets: PulsedJets<T>,
}

/// Everything a vehicle is made of. Stations are measured from O along the
/// undeformed axis, positive toward the nose.
#[derive(Clone, Debug, PartialEq)]
pub struct FlightVehicleParts<T: RealField, const N: usize>
{
  /// All that is not propellant, with the shapes at its place. Every one of the
  /// `N` coordinates must move some mass, of these or of a slosh mass.
  pub structure: Vec<MassParticle<T, N>>,
  pub structural_model: StructuralModel<T, N>,
  pub tanks: Vec<TankParts<T>>,
  pub engines: Vec<EngineInstallation<T>>,
  pub aerodynamics: Option<AerodynamicParts<T>>,
  pub reaction_jets: Option<ReactionJets<T>>,
  /// Where attitude and rate are measured, m.
  pub sensor_station: T,
  /// Where the bending moment is recorded, ascending, from behind the last mass
  /// to ahead of the first; or empty for no record.
  pub load_stations: Vec<T>,
}

/// A section with the geometric stiffness of one kilogram on the axis there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineSection<T, const N: usize>
{
  pub section: BeamSection<T, N>,
  /// `S_ij(x)`, `m/([eta_i][eta_j])`.
  pub slope_products: [[T; N]; N],
}

/// An engine in the arrangement a step reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InstalledEngine<T: RealField>
{
  pub engine: FlightEngine<T>,
  pub actuator: Option<GimbalActuator<T>>,
  pub fixed_angles: GimbalAngles<T>,
  /// Index into the engine sections.
  pub section: usize,
  /// From the axis to the gimbal point, m.
  pub lateral_position: [T; 2],
  pub exit_distance: T,
  pub main_feed: PropellantFeed,
  pub landing_feed: PropellantFeed,
}

/// A strip with the shapes at its middle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StripSection<T, const N: usize>
{
  pub strip: AerodynamicStrip<T>,
  pub section: BeamSection<T, N>,
  /// Mean of `v_i''` and `w_i''` along the strip, `1/(m [eta_i])`.
  pub curvature_y: [T; N],
  pub curvature_z: [T; N],
  /// The length of axis that the load ahead of this strip shortens, m. It adds
  /// up to the distance from O.
  pub compressed_length: T,
}

/// A flat face with the shapes at its station.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EndFaceSection<T, const N: usize>
{
  pub face: EndFace<T>,
  pub section: BeamSection<T, N>,
  /// The engine section that fires through the face.
  pub engine_section: Option<usize>,
  /// How many strips have their middle behind the face. Its axial load goes
  /// through all of them.
  pub strips_behind: usize,
}

/// A flap or fin with the shapes where it is attached.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceSection<T: RealField, const N: usize>
{
  pub geometry: ControlSurfaceGeometry<T>,
  pub actuator: SurfaceActuator<T>,
  pub section: BeamSection<T, N>,
  /// How many strips have their middle behind the attachment.
  pub strips_behind: usize,
}

/// The outer surface in the arrangement a step reads.
#[derive(Clone, Debug, PartialEq)]
pub struct VehicleAerodynamics<T: RealField, const N: usize>
{
  pub body: BodyAerodynamics<T>,
  pub strips: Vec<StripSection<T, N>>,
  pub end_faces: Vec<EndFaceSection<T, N>>,
  pub surfaces: Vec<SurfaceSection<T, N>>,
  pub stagnation_point: Option<StagnationPoint<T>>,
  pub maximum_wall_temperature: T,
}

/// Where a bending moment is recorded, with the dry mass that is lumped there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoadStation<T, const N: usize>
{
  pub section: BeamSection<T, N>,
  /// kg.
  pub structure_mass: T,
  /// See [`StationMasses::rotary_inertia`], kg m^2.
  pub structure_rotary_inertia: T,
  /// Of the structure about the axis, kg m^2. Liquid has none.
  pub structure_axial_inertia: T,
}

/// A vehicle ready to fly. The builder is [`FlightVehicle::new`]; the fields
/// are public to be read, not to be changed one by one.
#[derive(Clone, Debug, PartialEq)]
pub struct FlightVehicle<T: RealField, const N: usize>
{
  /// Kept for separation. Host only.
  pub structure: Vec<MassParticle<T, N>>,
  /// Of the structure without propellant.
  pub structure_integrals: ShapeIntegrals<T, N>,
  /// `G` of the structure without propellant, `kg m/([eta_i][eta_j])`.
  pub structure_geometric_stiffness: [[T; N]; N],
  pub structural_model: StructuralModel<T, N>,
  pub tanks: Vec<FlightTank<T, N>>,
  pub engine_sections: Vec<EngineSection<T, N>>,
  pub engines: Vec<InstalledEngine<T>>,
  /// For the allocation of torque. None without engines.
  pub cluster: Option<EngineCluster<T>>,
  pub aerodynamics: Option<VehicleAerodynamics<T, N>>,
  pub reaction_jets: Option<PulsedJets<T>>,
  pub jet_section: BeamSection<T, N>,
  pub sensor_section: BeamSection<T, N>,
  pub load_stations: Vec<LoadStation<T, N>>,
}

/// Adds `mass * S(station)` to `total`: equation (4.4) of the note.
pub(super) fn slope_products_of_mass<T: RealField, const N: usize>(
  total: &mut [[T; N]; N],
  mass: T,
  station: T,
  shapes: &impl VehicleShapes<T, N>) -> Result<(), FlightVehicleError>
{
  if mass == T::zero()
  {
    return Ok(());
  }
  let products = shapes.slope_products(station)
    .ok_or(FlightVehicleError::ShapesUndefined(station.to_f64()))?;
  for i in 0..N
  {
    for j in 0..N
    {
      total[i][j] = total[i][j] + mass * products[i][j];
    }
  }
  Ok(())
}

/// Mass and transverse inertia at the load stations, entry by entry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StationMasses<T>
{
  /// kg.
  pub mass: [T; LOAD_STATION_CAPACITY],
  /// What a station needs besides its mass so that the inertia of the whole
  /// across the axis is right, kg m^2. It can be negative: masses moved apart
  /// to two stations have too much.
  pub rotary_inertia: [T; LOAD_STATION_CAPACITY],
}

impl<T: RealField> StationMasses<T>
{
  pub(super) fn zero() -> Self
  {
    let zero = [T::zero(); LOAD_STATION_CAPACITY];
    Self { mass: zero, rotary_inertia: zero }
  }

  /// Splits `mass` (kg) at `station` (m) between the two load stations around
  /// it. Mass, first moment and moment of inertia stay what they are: equation
  /// (9.1) of the note. `rotary_inertia` (kg m^2) is that of the mass about its
  /// own centre.
  pub(super) fn add(
    &mut self,
    mass: T,
    rotary_inertia: T,
    station: T,
    load_stations: &[T])
  {
    let mut index = 0;
    while index + 2 < load_stations.len()
      && station >= load_stations[index + 1]
    {
      index += 1;
    }
    let (lower, upper) = (load_stations[index], load_stations[index + 1]);
    let fraction = (station - lower) / (upper - lower);
    let rotary = rotary_inertia - mass * (station - lower) * (upper - station);
    for (j, share) in [(index, T::one() - fraction), (index + 1, fraction)]
    {
      self.mass[j] = self.mass[j] + mass * share;
      self.rotary_inertia[j] = self.rotary_inertia[j] + rotary * share;
    }
  }
}

impl<T: RealField, const N: usize> FlightVehicle<T, N>
{
  /// Checks the parts and arranges them. `shapes` gives the assumed shapes at
  /// any station of the vehicle, the same ones the particles of the structure
  /// were made with.
  pub fn new(
    parts: &FlightVehicleParts<T, N>,
    shapes: &impl VehicleShapes<T, N>) -> Result<Self, FlightVehicleError>
  {
    let vehicle = Self::arrange(parts, shapes)?;
    vehicle.check_mass_matrix(true)?;
    vehicle.check_mass_matrix(false)?;
    Ok(vehicle)
  }

  /// All of [`FlightVehicle::new`] but the check of the mass matrix.
  pub(super) fn arrange(
    parts: &FlightVehicleParts<T, N>,
    shapes: &impl VehicleShapes<T, N>) -> Result<Self, FlightVehicleError>
  {
    let zero = T::zero();
    let section_at = |station: T| {
      if !station.is_finite()
      {
        return Err(FlightVehicleError::NotFinite("station"));
      }
      shapes.section(station)
        .ok_or(FlightVehicleError::ShapesUndefined(station.to_f64()))
    };
    check_count("tanks", parts.tanks.len(), TANK_CAPACITY)?;
    check_count("engines", parts.engines.len(), ENGINE_CAPACITY)?;
    check_slosh_coordinates(parts)?;
    check_load_stations(parts)?;

    let mut structure_geometric_stiffness = [[zero; N]; N];
    for particle in &parts.structure
    {
      slope_products_of_mass(
        &mut structure_geometric_stiffness, particle.mass,
        particle.position[0], shapes)?;
    }
    let tanks = parts.tanks.iter().enumerate()
      .map(|(index, tank)| {
        FlightTank::new(tank, index, shapes, &parts.load_stations)
      })
      .collect::<Result<Vec<_>, _>>()?;

    let mut lumped = StationMasses::zero();
    // Inertia about the axis is shared like a mass.
    let mut about_axis = StationMasses::zero();
    if !parts.load_stations.is_empty()
    {
      for particle in &parts.structure
      {
        let [x, y, z] = particle.position;
        let axial = particle.mass * (y * y + z * z);
        lumped.add(
          particle.mass, axial / (T::one() + T::one()), x,
          &parts.load_stations);
        about_axis.add(axial, zero, x, &parts.load_stations);
      }
    }
    let load_stations = parts.load_stations.iter().enumerate()
      .map(|(j, &station)| {
        Ok(LoadStation
        {
          section: section_at(station)?,
          structure_mass: lumped.mass[j],
          structure_rotary_inertia: lumped.rotary_inertia[j],
          structure_axial_inertia: about_axis.mass[j],
        })
      })
      .collect::<Result<Vec<_>, FlightVehicleError>>()?;

    let (engine_sections, engines) = arrange_engines(parts, shapes)?;
    let mounts: Vec<EngineMount<T>> = parts.engines.iter()
      .map(|engine| match &engine.actuator
      {
        Some(actuator) =>
          EngineMount::gimbaled(engine.gimbal_point, actuator.angle_limit()),
        None => EngineMount::fixed(engine.gimbal_point, engine.fixed_angles),
      })
      .collect();
    let cluster = if mounts.is_empty()
    {
      None
    }
    else
    {
      Some(EngineCluster::new(&mounts)
        .map_err(FlightVehicleError::AttitudeControl)?)
    };
    let aerodynamics = match &parts.aerodynamics
    {
      Some(aerodynamics) =>
        Some(arrange_aerodynamics(aerodynamics, &engine_sections, shapes)?),
      None => None,
    };
    let sensor_section = section_at(parts.sensor_station)?;
    let jet_section = match &parts.reaction_jets
    {
      Some(jets) => section_at(jets.station)?,
      None => sensor_section,
    };

    Ok(Self
    {
      structure: parts.structure.clone(),
      structure_integrals: ShapeIntegrals::from_particles(&parts.structure),
      structure_geometric_stiffness,
      structural_model: parts.structural_model,
      tanks,
      engine_sections,
      engines,
      cluster,
      aerodynamics,
      reaction_jets: parts.reaction_jets.map(|jets| jets.jets),
      jet_section,
      sensor_section,
      load_stations,
    })
  }

  /// The engines that `burns` marks, added up for a guidance law: thrust in
  /// vacuum, exit area and flow at the design chamber pressure, and the range
  /// of throttle that all of them have. None if there are none.
  pub fn engine_capability(
    &self,
    burns: &[bool; ENGINE_CAPACITY]) -> Option<EngineCapability<T>>
  {
    let zero = T::zero();
    let mut total: Option<[T; 5]> = None;
    for (installed, _) in self.engines.iter().zip(burns).filter(|(_, &on)| on)
    {
      let engine = &installed.engine;
      let output = engine_output(engine, engine.design_chamber_pressure, zero);
      let [thrust, area, flow, least, most] = total.unwrap_or(
        [zero, zero, zero, engine.minimum_throttle, engine.maximum_throttle]);
      total = Some([
        thrust + output.thrust, area + engine.exit_area,
        flow + output.mass_flow, least.maximum(engine.minimum_throttle),
        most.minimum(engine.maximum_throttle)]);
    }
    let [thrust, area, flow, least, most] = total?;
    EngineCapability::new(thrust, area, flow, least, most).ok()
  }

  /// Propellant that fills every tank to its last knot, kg.
  pub fn full_tanks(&self) -> [T; TANK_CAPACITY]
  {
    core::array::from_fn(|k| {
      self.tanks.get(k).map_or(T::zero(), FlightTank::greatest_mass)
    })
  }

  /// Propellant that the engines cannot use, kg.
  pub fn dry_tanks(&self) -> [T; TANK_CAPACITY]
  {
    core::array::from_fn(|k| {
      self.tanks.get(k).map_or(T::zero(), FlightTank::least_mass)
    })
  }

  /// The mass matrix must have an inverse from full to dry. Positive masses are
  /// positive in every blend between, so the two ends are enough.
  fn check_mass_matrix(&self, full: bool) -> Result<(), FlightVehicleError>
  {
    let mut integrals = self.structure_integrals;
    for tank in &self.tanks
    {
      let knot = if full { tank.knots.len() - 1 } else { 0 };
      integrals = integrals.add(&tank.knots[knot].integrals);
    }
    let deformed = integrals.at(&[T::zero(); N]);
    match MassMatrixFactorization::factorize(&integrals, &deformed)
    {
      Some(_) => Ok(()),
      None => Err(FlightVehicleError::SingularMassMatrix),
    }
  }
}

fn check_count(
  what: &'static str,
  count: usize,
  capacity: usize) -> Result<(), FlightVehicleError>
{
  if count > capacity
  {
    return Err(FlightVehicleError::TooMany(what));
  }
  Ok(())
}

/// Each slosh coordinate belongs to one slosh mass and to nothing else: no
/// particle of the structure moves with it and no structural spring holds it.
fn check_slosh_coordinates<T: RealField, const N: usize>(
  parts: &FlightVehicleParts<T, N>) -> Result<(), FlightVehicleError>
{
  let zero = T::zero();
  let mut taken = [false; N];
  for tank in &parts.tanks
  {
    let Some(slosh) = &tank.slosh else { continue };
    for coordinate in [slosh.y, slosh.z]
    {
      if coordinate >= N || taken[coordinate]
      {
        return Err(FlightVehicleError::SloshCoordinateTaken(coordinate));
      }
      taken[coordinate] = true;
      let model = &parts.structural_model;
      let has_spring = (0..N).any(|j| {
        model.stiffness[coordinate][j] != zero
          || model.damping[coordinate][j] != zero
      });
      let moves_structure = parts.structure.iter()
        .any(|particle| particle.mode_shapes[coordinate] != [zero; 3]);
      if has_spring || moves_structure
      {
        return Err(FlightVehicleError::SloshCoordinateTaken(coordinate));
      }
    }
  }
  Ok(())
}

fn check_load_stations<T: RealField, const N: usize>(
  parts: &FlightVehicleParts<T, N>) -> Result<(), FlightVehicleError>
{
  let stations = &parts.load_stations;
  check_count("load stations", stations.len(), LOAD_STATION_CAPACITY)?;
  if stations.is_empty()
  {
    return Ok(());
  }
  if stations.len() < 2 || !stations.windows(2).all(|pair| pair[1] > pair[0])
  {
    return Err(FlightVehicleError::LoadStationsOutOfOrder);
  }
  let (first, last) = (stations[0], stations[stations.len() - 1]);
  let covers = |lower: T, upper: T| lower >= first && upper <= last;
  let structure_is_covered = parts.structure.iter()
    .all(|particle| covers(particle.position[0], particle.position[0]));
  let tanks_are_covered = parts.tanks.iter().all(|tank| {
    covers(tank.base_station, tank.base_station + tank.geometry.height())
  });
  if !structure_is_covered || !tanks_are_covered
  {
    return Err(FlightVehicleError::LoadStationsTooShort);
  }
  Ok(())
}

type ArrangedEngines<T, const N: usize> =
  (Vec<EngineSection<T, N>>, Vec<InstalledEngine<T>>);

fn arrange_engines<T: RealField, const N: usize>(
  parts: &FlightVehicleParts<T, N>,
  shapes: &impl VehicleShapes<T, N>)
  -> Result<ArrangedEngines<T, N>, FlightVehicleError>
{
  let mut sections: Vec<EngineSection<T, N>> = Vec::new();
  let mut engines = Vec::new();
  for (index, installation) in parts.engines.iter().enumerate()
  {
    let [station, y, z] = installation.gimbal_point;
    if ![station, y, z, installation.fixed_angles.pitch,
      installation.fixed_angles.yaw].iter().all(|x| x.is_finite())
    {
      return Err(FlightVehicleError::NotFinite("engine mount"));
    }
    if !(installation.exit_distance >= T::zero()
      && installation.exit_distance.is_finite())
    {
      return Err(FlightVehicleError::NegativeExitDistance { engine: index });
    }
    for feed in [installation.main_feed, installation.landing_feed]
    {
      if feed.oxidizer_tank >= parts.tanks.len()
        || feed.fuel_tank >= parts.tanks.len()
        || feed.oxidizer_tank == feed.fuel_tank
      {
        return Err(FlightVehicleError::FeedOutOfRange { engine: index });
      }
    }
    let known = sections.iter()
      .position(|section| section.section.station == station);
    let section = match known
    {
      Some(section) => section,
      None =>
      {
        let undefined =
          FlightVehicleError::ShapesUndefined(station.to_f64());
        sections.push(EngineSection
        {
          section: shapes.section(station).ok_or(undefined)?,
          slope_products: shapes.slope_products(station).ok_or(undefined)?,
        });
        sections.len() - 1
      }
    };
    engines.push(InstalledEngine
    {
      engine: installation.engine,
      actuator: installation.actuator,
      fixed_angles: installation.fixed_angles,
      section,
      lateral_position: [y, z],
      exit_distance: installation.exit_distance,
      main_feed: installation.main_feed,
      landing_feed: installation.landing_feed,
    });
  }
  check_count("engine stations", sections.len(), ENGINE_SECTION_CAPACITY)?;
  Ok((sections, engines))
}

fn arrange_aerodynamics<T: RealField, const N: usize>(
  parts: &AerodynamicParts<T>,
  engine_sections: &[EngineSection<T, N>],
  shapes: &impl VehicleShapes<T, N>)
  -> Result<VehicleAerodynamics<T, N>, FlightVehicleError>
{
  let zero = T::zero();
  let half = T::from_f64(0.5);
  check_count("strips", parts.strips.len(), STRIP_CAPACITY)?;
  check_count("end faces", parts.end_faces.len(), END_FACE_CAPACITY)?;
  check_count("surfaces", parts.surfaces.len(), SURFACE_CAPACITY)?;
  if !(parts.maximum_wall_temperature > zero
    && parts.maximum_wall_temperature.is_finite())
  {
    return Err(FlightVehicleError::InvalidWallTemperature);
  }
  let section_at = |station: T| {
    shapes.section(station)
      .ok_or(FlightVehicleError::ShapesUndefined(station.to_f64()))
  };

  // Strips given by their neighbours' ends touch within rounding.
  let slack = T::from_f64(1.0e-6) * parts.body.length();
  let mut strips = Vec::new();
  let mut reached = zero;
  let mut previous_end: Option<T> = None;
  for strip in &parts.strips
  {
    let aft_end = strip.station - half * strip.length;
    let forward_end = strip.station + half * strip.length;
    if previous_end.is_some_and(|end| aft_end < end - slack)
    {
      return Err(FlightVehicleError::StripsOutOfOrder);
    }
    previous_end = Some(forward_end);
    let (aft, forward) = (section_at(aft_end)?, section_at(forward_end)?);
    let compressed_length = (forward_end - reached).maximum(zero);
    reached = reached.maximum(forward_end);
    strips.push(StripSection
    {
      strip: *strip,
      section: section_at(strip.station)?,
      curvature_y: core::array::from_fn(|i| {
        (forward.slope_y[i] - aft.slope_y[i]) / strip.length
      }),
      curvature_z: core::array::from_fn(|i| {
        (forward.slope_z[i] - aft.slope_z[i]) / strip.length
      }),
      compressed_length,
    });
  }

  let strips_behind = |station: T| {
    parts.strips.iter().filter(|strip| strip.station < station).count()
  };
  let end_faces = parts.end_faces.iter()
    .map(|installation| {
      let engine_section = match installation.engine_station
      {
        None => None,
        Some(station) => Some(engine_sections.iter()
          .position(|section| section.section.station == station)
          .ok_or(FlightVehicleError::NoEngineAtStation)?),
      };
      Ok(EndFaceSection
      {
        face: installation.face,
        section: section_at(installation.face.station)?,
        engine_section,
        strips_behind: strips_behind(installation.face.station),
      })
    })
    .collect::<Result<Vec<_>, FlightVehicleError>>()?;
  let surfaces = parts.surfaces.iter()
    .map(|surface| {
      if !surface.attachment_station.is_finite()
      {
        return Err(FlightVehicleError::NotFinite("attachment_station"));
      }
      Ok(SurfaceSection
      {
        geometry: surface.geometry,
        actuator: surface.actuator,
        section: section_at(surface.attachment_station)?,
        strips_behind: strips_behind(surface.attachment_station),
      })
    })
    .collect::<Result<Vec<_>, FlightVehicleError>>()?;
  Ok(VehicleAerodynamics
  {
    body: parts.body,
    strips,
    end_faces,
    surfaces,
    stagnation_point: parts.stagnation_point,
    maximum_wall_temperature: parts.maximum_wall_temperature,
  })
}
