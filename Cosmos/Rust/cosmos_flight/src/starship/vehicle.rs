//! The full stack, the booster and the ship as flight vehicles. Note,
//! section 9.
//!
//! C++ twin: `Flight/Starship/Vehicle.h`.

use cosmos_dynamics::gimbal::{GimbalActuator, GimbalAngles};
use cosmos_dynamics::propellant_slosh::TankGeometry;
use cosmos_dynamics::structural_modes::{LiquidColumn, VehicleBeam};
use cosmos_numerical::field::RealField;
use cosmos_propulsion::liquid_engine::flight_engine::FlightEngine;

use super::aerodynamic_shape::{
  booster_aerodynamics, ship_aerodynamics, ship_origin, stack_aerodynamics};
use super::annular_slosh::AnnularSlosh;
use super::data::{
  BoosterData, EnginePlace, MaterialData, RaptorData, ShipData,
  UnpublishedData};
use super::mass_model::{
  booster_mass_model, header_propellant_mass_model, lateral_position,
  payload_mass_model, ship_mass_model, StageMassModel};
use super::raptor::raptor_flight_engine;
use super::structure::{
  booster_columns, joined, ship_columns, vehicle_beam, MainPropellant,
  StarshipShapes, STRUCTURAL_COORDINATES};
use super::tanks::{split_propellant, BoosterTanks, ShipTanks};
use super::StarshipError;
use crate::simulation::{
  AerodynamicParts, EngineInstallation, FlightVehicle, FlightVehicleParts,
  PropellantFeed, SloshCoordinates, TankKnotParts, TankParts,
  VehicleShapes, TANK_KNOT_CAPACITY};

/// Coordinates of the full stack: two bending modes in each plane, one axial
/// mode, slosh in four tanks.
pub const STACK_COORDINATES: usize = STRUCTURAL_COORDINATES + 8;
/// Coordinates of a stage alone, with slosh in two tanks.
pub const STAGE_COORDINATES: usize = STRUCTURAL_COORDINATES + 4;

/// Stations at which the bending moment is recorded.
const LOAD_STATIONS: usize = 32;

/// Share of the booster's propellant in the loading that gives the stack its
/// shapes. A choice: note, section 8.3.
const STACK_REFERENCE_SHARE: f64 = 0.6;

/// The same for a stage alone.
const STAGE_REFERENCE_SHARE: f64 = 0.4;

/// Methane left in the booster's upper tank when it runs dry into the tube, kg.
/// A choice: slosh needs some mass.
const LEAST_UPPER_METHANE: f64 = 1.0e3;

/// Indices of the tanks of the full stack. The booster alone has the first
/// three.
pub mod stack_tanks
{
  pub const BOOSTER_OXYGEN: usize = 0;
  /// The tank above the common dome.
  pub const BOOSTER_METHANE: usize = 1;
  /// The tube through the oxygen: what is left when the tank above is empty.
  pub const BOOSTER_TUBE: usize = 2;
  pub const SHIP_OXYGEN: usize = 3;
  pub const SHIP_METHANE: usize = 4;
}

/// Indices of the tanks of the ship alone.
pub mod ship_tank_indices
{
  pub const OXYGEN: usize = 0;
  pub const METHANE: usize = 1;
  pub const OXYGEN_HEADER: usize = 2;
  pub const METHANE_HEADER: usize = 3;
}

/// The data with all that follows from them, in the frames of the stages.
#[derive(Clone, Debug)]
pub struct Starship<T: RealField>
{
  pub ship: ShipData<T>,
  pub booster: BoosterData<T>,
  pub materials: MaterialData<T>,
  pub unpublished: UnpublishedData<T>,
  pub ship_tanks: ShipTanks<T>,
  pub booster_tanks: BoosterTanks<T>,
  pub sea_level_engine: FlightEngine<T>,
  pub vacuum_engine: FlightEngine<T>,
  /// Without propellant and payload.
  pub ship_structure: StageMassModel<T>,
  pub booster_structure: StageMassModel<T>,
}

/// What one vehicle consists of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Configuration
{
  /// Booster and ship with payload and full header tanks, in the frame of the
  /// booster.
  FullStack,
  Booster,
  /// Its header tanks are tanks of the vehicle, not part of its structure.
  Ship { with_payload: bool },
}

/// A vehicle with the shapes it was built on.
#[derive(Clone, Debug)]
pub struct ShapedVehicle<T: RealField, const N: usize>
{
  pub vehicle: FlightVehicle<T, N>,
  pub shapes: StarshipShapes<T, N>,
}

impl<T: RealField> Starship<T>
{
  /// Version 3 with the estimates of [`UnpublishedData`].
  pub fn version_3() -> Result<Self, StarshipError>
  {
    Self::new(
      ShipData::version_3(), BoosterData::version_3(),
      MaterialData::published(), UnpublishedData::estimates())
  }

  pub fn new(
    ship: ShipData<T>,
    booster: BoosterData<T>,
    materials: MaterialData<T>,
    unpublished: UnpublishedData<T>) -> Result<Self, StarshipError>
  {
    let lag = unpublished.throttle_time_constant;
    Ok(Self
    {
      ship_tanks: ShipTanks::new(&ship, &materials)?,
      booster_tanks: BoosterTanks::new(&booster, &materials)?,
      sea_level_engine: raptor_flight_engine(&RaptorData::sea_level(), lag)?,
      vacuum_engine: raptor_flight_engine(&RaptorData::vacuum(), lag)?,
      ship_structure: ship_mass_model(&ship, &materials)?,
      booster_structure: booster_mass_model(&booster, &materials)?,
      ship,
      booster,
      materials,
      unpublished,
    })
  }

  /// All main tanks as at lift-off.
  pub fn full_propellant(&self) -> MainPropellant<T>
  {
    MainPropellant
    {
      booster_oxygen: self.booster_tanks.oxygen_mass,
      booster_methane: self.booster_tanks.methane.propellant_mass
        + self.booster_tanks.tube_mass,
      ship_oxygen: self.ship_tanks.oxygen.propellant_mass,
      ship_methane: self.ship_tanks.methane.propellant_mass,
    }
  }

  /// Where the ship's origin is in the frame of the stack, m.
  pub fn ship_origin(&self) -> T
  {
    ship_origin(&self.booster, &self.ship)
  }

  /// All that is not propellant of a tank of the vehicle.
  pub fn structure(&self, configuration: Configuration) -> StageMassModel<T>
  {
    match configuration
    {
      Configuration::Booster => self.booster_structure.clone(),
      Configuration::Ship { with_payload: false } =>
        self.ship_structure.clone(),
      Configuration::Ship { with_payload: true } =>
        joined(&[&self.ship_structure, &payload_mass_model(&self.ship)]),
      Configuration::FullStack =>
      {
        let origin = self.ship_origin();
        let [ship, payload, headers] = [
          self.ship_structure.moved_forward(origin),
          payload_mass_model(&self.ship).moved_forward(origin),
          header_propellant_mass_model(&self.ship_tanks)
            .moved_forward(origin)];
        joined(&[&self.booster_structure, &ship, &payload, &headers])
      }
    }
  }

  /// The liquid columns of the tanks in the order of the vehicle's tanks.
  pub fn columns(
    &self,
    configuration: Configuration,
    propellant: &MainPropellant<T>)
    -> Result<Vec<Option<LiquidColumn<T>>>, StarshipError>
  {
    let booster =
      || booster_columns(&self.booster_tanks, &self.materials, propellant);
    let ship = |distance: T| {
      ship_columns(&self.ship_tanks, &self.materials, propellant, distance)
    };
    Ok(match configuration
    {
      Configuration::Booster => booster()?.to_vec(),
      Configuration::Ship { .. } => ship(T::zero())?.to_vec(),
      Configuration::FullStack =>
        [booster()?.to_vec(), ship(self.ship_origin())?.to_vec()].concat(),
    })
  }

  /// The vehicle as a beam in one loading, the ship's header tanks full.
  pub fn beam(
    &self,
    configuration: Configuration,
    propellant: &MainPropellant<T>) -> Result<VehicleBeam<T>, StarshipError>
  {
    let columns = self.columns(configuration, propellant)?;
    let mut model = self.structure(configuration);
    if matches!(configuration, Configuration::Ship { .. })
    {
      model.parts.extend(header_propellant_mass_model(&self.ship_tanks).parts);
    }
    vehicle_beam(
      &model, &self.materials,
      self.unpublished.stiffness_factor,
      columns.into_iter().flatten().collect())
  }

  fn shapes<const N: usize>(
    &self,
    configuration: Configuration,
    propellant: &MainPropellant<T>)
    -> Result<StarshipShapes<T, N>, StarshipError>
  {
    StarshipShapes::new(
      &self.beam(configuration, propellant)?,
      &self.columns(configuration, propellant)?)
  }

  /// The loading whose modes become the assumed shapes of a vehicle: for the
  /// stack the booster 60 % full, for a stage alone 40 % of what it has when it
  /// begins to fly alone. Section 8.3 of the note compares others.
  pub fn reference_propellant(&self, configuration: Configuration)
    -> MainPropellant<T>
  {
    let full = self.full_propellant();
    let zero = T::zero();
    match configuration
    {
      Configuration::FullStack =>
      {
        let share = T::from_f64(STACK_REFERENCE_SHARE);
        MainPropellant
        {
          booster_oxygen: share * full.booster_oxygen,
          booster_methane: share * full.booster_methane,
          ..full
        }
      }
      Configuration::Booster =>
      {
        let [booster_oxygen, booster_methane] =
          self.return_propellant().map(|mass| {
            T::from_f64(STAGE_REFERENCE_SHARE) * mass
          });
        MainPropellant
        {
          booster_oxygen, booster_methane, ship_oxygen: zero,
          ship_methane: zero,
        }
      }
      Configuration::Ship { .. } =>
      {
        let share = T::from_f64(STAGE_REFERENCE_SHARE);
        MainPropellant
        {
          booster_oxygen: zero, booster_methane: zero,
          ship_oxygen: share * full.ship_oxygen,
          ship_methane: share * full.ship_methane,
        }
      }
    }
  }

  /// Oxygen and methane of the booster when it separates, the residuals
  /// included, kg.
  pub fn return_propellant(&self) -> [T; 2]
  {
    let [oxygen, methane] = split_propellant(
      self.booster.return_propellant_mass,
      RaptorData::<T>::sea_level().mixture_ratio);
    let [oxygen_residual, methane_residual] = self.booster.residual_masses;
    [oxygen + oxygen_residual, methane + methane_residual]
  }

  /// Both stages with payload.
  ///
  /// The main feed draws methane from the tank above the common dome, the
  /// landing feed from the tube below it. In an ascent that keeps the return
  /// propellant the upper tank runs dry before cut-off: end the phase there and
  /// go on with the landing feed (note, section 9.1).
  pub fn full_stack(&self)
    -> Result<ShapedVehicle<T, STACK_COORDINATES>, StarshipError>
  {
    let mut tanks = self.booster_tank_parts()?;
    tanks.extend(
      self.ship_tank_parts(self.ship_origin(), STRUCTURAL_COORDINATES + 4));
    self.assemble(
      Configuration::FullStack, tanks,
      self.engines(&self.booster.engines, &self.sea_level_engine,
        self.booster.gimbal_plane_height, [0, 1], [0, 2])?,
      stack_aerodynamics(&self.booster, &self.ship, &self.unpublished)?,
      self.booster.station(self.unpublished.booster_sensor_height))
  }

  /// The booster without the ship.
  pub fn booster_alone(&self)
    -> Result<ShapedVehicle<T, STAGE_COORDINATES>, StarshipError>
  {
    self.assemble(
      Configuration::Booster, self.booster_tank_parts()?,
      self.engines(&self.booster.engines, &self.sea_level_engine,
        self.booster.gimbal_plane_height, [0, 1], [0, 2])?,
      booster_aerodynamics(&self.booster, &self.unpublished)?,
      self.booster.station(self.unpublished.booster_sensor_height))
  }

  /// The ship without the booster. Engines draw from the main tanks, and from
  /// the header tanks when the landing feed is asked for.
  pub fn ship_alone(&self, with_payload: bool)
    -> Result<ShapedVehicle<T, STAGE_COORDINATES>, StarshipError>
  {
    let mut tanks = self.ship_tank_parts(T::zero(), STRUCTURAL_COORDINATES);
    for (header, oxygen) in [
      (&self.ship_tanks.oxygen_header, true),
      (&self.ship_tanks.methane_header, false)]
    {
      let sphere = TankGeometry::new(
        header.radius, header.radius, T::zero(), header.radius)
        .map_err(StarshipError::Tank)?;
      tanks.push(self.tank_parts(
        sphere, header.station - header.radius, oxygen, None, T::zero(),
        header.propellant_mass));
    }
    let gimbal_plane = self.ship.gimbal_plane_height;
    let mut engines = self.engines(
      &self.ship.sea_level_engines, &self.sea_level_engine, gimbal_plane,
      [0, 1], [2, 3])?;
    engines.extend(self.engines(
      &self.ship.vacuum_engines, &self.vacuum_engine, gimbal_plane, [0, 1],
      [2, 3])?);
    self.assemble(
      Configuration::Ship { with_payload }, tanks, engines,
      ship_aerodynamics(&self.ship, &self.unpublished)?,
      self.ship.station(self.unpublished.ship_sensor_height))
  }

  fn engines(
    &self,
    places: &[EnginePlace<T>],
    engine: &FlightEngine<T>,
    gimbal_plane_height: T,
    main: [usize; 2],
    landing: [usize; 2])
    -> Result<Vec<EngineInstallation<T>>, StarshipError>
  {
    let actuator = GimbalActuator::new(
      self.unpublished.gimbal_natural_frequency,
      self.unpublished.gimbal_damping_ratio,
      self.unpublished.gimbal_angle_limit,
      self.unpublished.gimbal_rate_limit).map_err(StarshipError::Gimbal)?;
    let feed = |tanks: [usize; 2]| PropellantFeed
    {
      oxidizer_tank: tanks[0], fuel_tank: tanks[1],
    };
    Ok(places.iter().map(|place| {
      let [y, z] = lateral_position(place.radius, place.azimuth);
      EngineInstallation
      {
        engine: *engine,
        gimbal_point: [T::zero(), y, z],
        actuator: place.gimballed.then_some(actuator),
        fixed_angles: GimbalAngles::zero(),
        exit_distance: gimbal_plane_height - place.exit_height,
        main_feed: feed(main),
        landing_feed: feed(landing),
      }
    }).collect())
  }

  fn tank_parts(
    &self,
    geometry: TankGeometry<T>,
    base_station: T,
    is_oxygen: bool,
    slosh: Option<SloshCoordinates>,
    least: T,
    greatest: T) -> TankParts<T>
  {
    let materials = &self.materials;
    let last = T::from_f64((TANK_KNOT_CAPACITY - 1) as f64);
    let knots = (0..TANK_KNOT_CAPACITY).map(|i| {
      let share = T::from_f64(i as f64) / last;
      TankKnotParts
      {
        mass: least + share * (greatest - least),
        baffle_damping_ratio: self.unpublished.slosh_damping_ratio,
      }
    }).collect();
    TankParts
    {
      geometry,
      base_station,
      density: if is_oxygen { materials.oxygen_density }
        else { materials.methane_density },
      kinematic_viscosity: if is_oxygen { materials.oxygen_kinematic_viscosity }
        else { materials.methane_kinematic_viscosity },
      surface_tension: if is_oxygen { materials.oxygen_surface_tension }
        else { materials.methane_surface_tension },
      slosh,
      knots,
    }
  }

  /// Oxygen, methane above the common dome and methane in the tube.
  fn booster_tank_parts(&self) -> Result<Vec<TankParts<T>>, StarshipError>
  {
    let tanks = &self.booster_tanks;
    let [oxygen_residual, methane_residual] = self.booster.residual_masses;
    let [inner, outer] = tanks.oxygen_radii;
    // A cylinder with the cross-section of the ring: `correct_for_the_tube`
    // makes the wave right.
    let same_area = (outer * outer - inner * inner).square_root();
    let ring = TankGeometry::upright_cylinder(same_area, tanks.oxygen_height)
      .map_err(StarshipError::Tank)?;
    let tube = TankGeometry::upright_cylinder(inner, tanks.tube_length)
      .map_err(StarshipError::Tank)?;
    let pair = |first: usize| {
      Some(SloshCoordinates { y: first, z: first + 1 })
    };
    let first = STRUCTURAL_COORDINATES;
    Ok(vec![
      self.tank_parts(ring, tanks.bottom_station, true, pair(first),
        oxygen_residual, tanks.oxygen_mass),
      self.tank_parts(tanks.methane.geometry, tanks.methane.bottom_station,
        false, pair(first + 2), T::from_f64(LEAST_UPPER_METHANE),
        tanks.methane.propellant_mass),
      self.tank_parts(tube, tanks.bottom_station, false, None,
        methane_residual, tanks.tube_mass)])
  }

  /// Oxygen and methane of the main tanks; `first` is the first coordinate of
  /// their slosh.
  fn ship_tank_parts(&self, distance: T, first: usize) -> Vec<TankParts<T>>
  {
    [&self.ship_tanks.oxygen, &self.ship_tanks.methane].iter().enumerate()
      .map(|(i, tank)| {
        let y = first + 2 * i;
        self.tank_parts(
          tank.geometry, tank.bottom_station + distance, i == 0,
          Some(SloshCoordinates { y, z: y + 1 }), self.ship.residual_masses[i],
          tank.propellant_mass)
      })
      .collect()
  }

  fn assemble<const N: usize>(
    &self,
    configuration: Configuration,
    tanks: Vec<TankParts<T>>,
    engines: Vec<EngineInstallation<T>>,
    aerodynamics: AerodynamicParts<T>,
    sensor_station: T) -> Result<ShapedVehicle<T, N>, StarshipError>
  {
    let shapes = self.shapes::<N>(
      configuration, &self.reference_propellant(configuration))?;
    let structure = self.structure(configuration)
      .particles(|station| shapes.section(station))?;
    let damping = core::array::from_fn(|i| {
      if i < STRUCTURAL_COORDINATES
      {
        self.unpublished.structural_damping_ratio
      }
      else { T::zero() }
    });
    // From behind the engines to the tip.
    let first = structure.iter()
      .fold(T::zero(), |least, particle| least.minimum(particle.position[0]));
    let last = shapes.forward_station();
    let load_stations = (0..LOAD_STATIONS).map(|i| {
      let share = T::from_f64(i as f64 / (LOAD_STATIONS - 1) as f64);
      first + share * (last - first)
    }).collect();
    let mut vehicle = FlightVehicle::new(
      &FlightVehicleParts
      {
        structure,
        structural_model: shapes.basis().structural_model(&damping)
          .map_err(StarshipError::FlexibleBody)?,
        tanks,
        engines,
        aerodynamics: Some(aerodynamics),
        reaction_jets: None,
        sensor_station,
        load_stations,
      },
      &shapes).map_err(StarshipError::Vehicle)?;
    if !matches!(configuration, Configuration::Ship { .. })
    {
      self.correct_for_the_tube(&mut vehicle)?;
    }
    Ok(ShapedVehicle { vehicle, shapes })
  }

  /// Gives the spring and the dampers of the booster's oxygen the wave of a
  /// ring instead of that of the cylinder in the table: note, equation (6.8).
  /// The slosh mass of the two differs by 4 % and stays.
  fn correct_for_the_tube<const N: usize>(
    &self,
    vehicle: &mut FlightVehicle<T, N>) -> Result<(), StarshipError>
  {
    let [inner, outer] = self.booster_tanks.oxygen_radii;
    let ring = AnnularSlosh::new(inner, outer)?;
    let area = T::pi() * (outer * outer - inner * inner);
    for knot in &mut vehicle.tanks[stack_tanks::BOOSTER_OXYGEN].knots
    {
      let depth = knot.mass / self.materials.oxygen_density / area;
      let in_table = knot.slosh_stiffness_per_acceleration / knot.slosh_mass;
      let ratio = ring.frequency_squared_per_acceleration(depth) / in_table;
      knot.slosh_stiffness_per_acceleration =
        ratio * knot.slosh_stiffness_per_acceleration;
      knot.viscous_damping = ratio.square_root() * knot.viscous_damping;
      knot.baffle_damping = ratio.square_root() * knot.baffle_damping;
    }
    Ok(())
  }
}
