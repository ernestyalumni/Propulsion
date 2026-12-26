//! From the pad to orbit: lift-off, roll and pitch-over, gravity turn with a
//! throttle bucket, hot staging, and the ship's burn into a given orbit.
//!
//! A scenario adds no physics. It is a starting state, a sequence of
//! [`fly_phase`] calls with their laws and end conditions, and three stated
//! rules for what the simulation does not hold: the pad, the plume between the
//! stages, and the tail of the thrust after the cut-off.
//!
//! ```text
//!   AscentVehicles     stack and ship, and which particles of one are the other
//!   EarthAscent        the mission: configuration and all that follows from it
//!   AscentFlight       everything that lasts; a flight can pause after any period
//!   advance            flies up to a number of control periods
//!   fly_to_the_end     the whole flight on the host
//! ```
//!
//! Derivation: `documents/derivations/EarthAscentFlight.md`; equation numbers
//! are its own. There is no C++ version yet: `Cosmos/handover/earth_ascent.md`.

use cosmos_aerodynamics::stagnation_heating::{
  StagnationPoint, AIR_HEATING_COEFFICIENT,
};
use cosmos_atmosphere::planet::{
  east_north_up, geodetic_position, gravitational_acceleration,
  position_from_geodetic, surface_frame_velocity, GeodeticPosition, Planet,
};
use cosmos_atmosphere::planetary_atmosphere::PlanetaryAtmosphere;
use cosmos_atmosphere::wind::{
  kennedy_launch_wind, EarthTurbulence, KennedySurfaceWind,
  LogarithmicSurfaceLayer, TurbulenceSeverity, WindError, WindPercentile,
  KENNEDY_LAUNCH_PEAK_WIND, REFERENCE_WIND_HEIGHT,
};
use cosmos_dynamics::attitude_control::{AttitudeCommand, ENGINE_CAPACITY};
use cosmos_dynamics::flexible_body::{
  separated_state, BeamSection, FlexibleBodyError, FlexibleState, MassParticle,
};
use cosmos_numerical::field::RealField;
use cosmos_numerical::interpolation::fixed_table::FixedTable;
use cosmos_numerical::linear_algebra::fixed_size::{
  add_scaled, cross, dot, identity_quaternion, matrix_vector_product, norm,
  rotation_matrix, scale, subtract, transpose_vector_product, zero_vector,
  Vector3,
};
use cosmos_propulsion::liquid_engine::flight_engine::{
  commanded_chamber_pressure, engine_output,
};

use super::mission::{
  ground_state, orbital_elements, ran_away, DispersionSpread, OrbitalElements,
};
use crate::guidance::ascent::{
  atmospheric_ascent, attitude_along, launch_azimuths, orbit_insertion,
  AscentGuidanceError, AscentMemory, AscentPhase, AscentProgram, EigenaxisSlew,
  InsertionMemory, InsertionPhase, InsertionSettings, InsertionTarget,
  LaunchAzimuth, LoadLimits, PitchProgram, PITCH_TABLE_CAPACITY,
};
use crate::guidance::attitude_reference::closest_perpendicular;
use crate::guidance::navigation_state::NavigationState;
use crate::simulation::loads::center_of_mass;
use crate::simulation::{
  fly_phase, mass_properties, AttitudeController, EffectorSettings,
  EngineFailure, FeedSelection, FlightCommand, FlightDispersions,
  FlightEnvironment, FlightRecorder, FlightSample, FlightSummary,
  FlightVehicle, PhaseSettings, PhaseStatus, TurbulenceModel, VehicleShapes,
  VehicleState,
  ENGINE_FAILURE_CAPACITY, SURFACE_CAPACITY,
};
use crate::starship::data::ControlData;
use crate::starship::linear_stability::{
  attitude_controller, highest_angular_frequency,
};
use crate::starship::mass_model::{
  header_propellant_mass_model, payload_mass_model, StageMassModel,
};
use crate::starship::structure::STRUCTURAL_COORDINATES;
use crate::starship::vehicle::{
  ship_tank_indices, stack_tanks, Configuration, Starship, STACK_COORDINATES,
  STAGE_COORDINATES,
};
use crate::starship::StarshipError;

/// The engines of the booster that stay lit through staging: the centre trio,
/// first in the order of the stack's engines.
pub const CENTER_ENGINE_COUNT: usize = 3;
/// The product of step and highest free frequency that the classical
/// Runge-Kutta method stands, a little below its bound of 2 sqrt(2).
/// `SixDegreeOfFreedomFlight.md`, section 7.
pub const LARGEST_STEP_FREQUENCY_PRODUCT: f64 = 2.8;
/// How closely the masses of the ship's particles in the two vehicles must
/// agree, as a share. Chosen: far above rounding, far below any mass.
pub const PARTICLE_MASS_TOLERANCE: f64 = 1.0e-9;
/// How closely their places must agree, m.
pub const PARTICLE_PLACE_TOLERANCE: f64 = 1.0e-6;
/// Control periods of main-engine methane that are left in the booster's upper
/// tank when the feed goes over to the tube. Chosen: the tank must not be
/// found dry, which would stop every engine at once.
pub const FEED_SWITCH_PERIODS: f64 = 4.0;

/// Radius of the tip of the ship's nose, m, for the heat flux of the ascent.
/// ESTIMATE: none is public. The flux goes with its square root.
pub const NOSE_TIP_RADIUS: f64 = 0.5;
/// Emissivity of the hot skin there. ESTIMATE.
pub const SKIN_EMISSIVITY: f64 = 0.8;

/// Why a mission could not be set up, or a flight could not go on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EarthAscentError
{
  /// The input must be finite and positive. Names it.
  NotPositive(&'static str),
  /// The input lies outside the range its documentation gives. Names it.
  OutOfRange(&'static str),
  /// No orbit of the inclination passes over the site.
  NoLaunchAzimuth,
  /// The ship as built alone is not the ship that the stack carries.
  PartsDoNotMatch,
  /// A vehicle has no engine, or none that turns.
  NoEngines,
  /// The gravity turn that should give the pitch table did not reach the
  /// cut-off of the booster.
  NoReferenceFlight,
  Guidance(AscentGuidanceError),
  Starship(StarshipError),
  Separation(FlexibleBodyError),
}

impl From<AscentGuidanceError> for EarthAscentError
{
  fn from(error: AscentGuidanceError) -> Self { Self::Guidance(error) }
}

impl From<StarshipError> for EarthAscentError
{
  fn from(error: StarshipError) -> Self { Self::Starship(error) }
}

fn positive<T: RealField>(
  value: T,
  name: &'static str) -> Result<T, EarthAscentError>
{
  if value > T::zero() && value.is_finite()
  {
    Ok(value)
  }
  else
  {
    Err(EarthAscentError::NotPositive(name))
  }
}

// ---------------------------------------------------------------------------
// The vehicles.
// ---------------------------------------------------------------------------

/// The stack that lifts off and the ship that flies on, with what the
/// separation needs to know: which particles of the stack are the ship.
#[derive(Clone, Debug)]
pub struct AscentVehicles<T: RealField>
{
  pub stack: FlightVehicle<T, STACK_COORDINATES>,
  pub ship: FlightVehicle<T, STAGE_COORDINATES>,
  /// For every particle of the ship's structure, in its order, the index of
  /// the same particle in the structure of the stack.
  pub ship_in_stack: Vec<usize>,
  /// The propellant of the header tanks, which the stack carries as structure:
  /// its particles in the stack, and the same with the shapes of the ship.
  pub headers_in_stack: Vec<usize>,
  pub headers_in_ship: Vec<MassParticle<T, STAGE_COORDINATES>>,
  /// Oxygen and methane that the booster still holds when its outer engines
  /// stop, residuals included, kg.
  pub booster_reserve: [T; 2],
}

/// How many particles a mass model makes.
fn particle_count<T: RealField>(
  model: &StageMassModel<T>) -> Result<usize, StarshipError>
{
  Ok(model
    .particles(|station| Some(BeamSection::<T, 1>::undeformed(station)))?
    .len())
}

impl<T: RealField> AscentVehicles<T>
{
  /// Stack and ship of `data`, the ship with its payload.
  ///
  /// `nose_radius` in m and `emissivity` describe the tip of the nose for the
  /// heat flux of the ascent, which the Starship data leave open because the
  /// ship enters broadside. Both are inputs without a public value.
  pub fn from_starship(
    data: &Starship<T>,
    nose_radius: T,
    emissivity: T) -> Result<Self, EarthAscentError>
  {
    let mut stack = data.full_stack()?.vehicle;
    let ship = data.ship_alone(true)?;
    let headers = header_propellant_mass_model(&data.ship_tanks);
    let headers_in_ship =
      headers.particles(|station| ship.shapes.section(station))?;
    let mut ship = ship.vehicle;
    let point = StagnationPoint::new(
      T::from_f64(AIR_HEATING_COEFFICIENT), nose_radius, emissivity)
      .map_err(|error| EarthAscentError::Starship(
        StarshipError::Aerodynamics(error)))?;
    if let Some(aerodynamics) = &mut stack.aerodynamics
    {
      aerodynamics.stagnation_point = Some(point);
    }
    if let Some(aerodynamics) = &mut ship.aerodynamics
    {
      aerodynamics.stagnation_point = Some(point);
    }

    // `StageMassModel::particles` makes the walls first and then the parts,
    // and `joined` keeps the order of the stages within each.
    let whole = data.structure(Configuration::FullStack);
    let walls = |count: usize| StageMassModel
    {
      walls: whole.walls[..count].to_vec(), parts: Vec::new(),
    };
    let parts = |model: &StageMassModel<T>| StageMassModel
    {
      walls: Vec::new(), parts: model.parts.clone(),
    };
    let booster_walls =
      particle_count(&walls(data.booster_structure.walls.len()))?;
    let all_walls = particle_count(&walls(whole.walls.len()))?;
    let booster_parts = particle_count(&parts(&data.booster_structure))?;
    let ship_parts = particle_count(&parts(&data.ship_structure))?
      + particle_count(&payload_mass_model(&data.ship))?;
    let header_parts = particle_count(&headers)?;
    let first_part = all_walls + booster_parts;
    let first_header = first_part + ship_parts;
    let vehicles = Self
    {
      booster_reserve: data.return_propellant(),
      stack,
      ship,
      ship_in_stack: (booster_walls..all_walls)
        .chain(first_part..first_header).collect(),
      headers_in_stack: (first_header..first_header + header_parts).collect(),
      headers_in_ship,
    };
    vehicles.check(data.ship_origin(), first_header + header_parts)?;
    Ok(vehicles)
  }

  /// The particles that the lists pair are the same: mass and place.
  fn check(&self, ship_origin: T, count: usize) -> Result<(), EarthAscentError>
  {
    let mismatch = Err(EarthAscentError::PartsDoNotMatch);
    if count != self.stack.structure.len()
      || self.ship_in_stack.len() != self.ship.structure.len()
      || self.headers_in_stack.len() != self.headers_in_ship.len()
      || self.stack.engines.len() <= CENTER_ENGINE_COUNT
      || self.stack.tanks.len() <= stack_tanks::SHIP_METHANE
      || self.ship.tanks.len() <= ship_tank_indices::METHANE_HEADER
    {
      return mismatch;
    }
    let same = |before: &MassParticle<T, STACK_COORDINATES>,
      after: &MassParticle<T, STAGE_COORDINATES>| {
      let place = [
        before.position[0] - ship_origin - after.position[0],
        before.position[1] - after.position[1],
        before.position[2] - after.position[2]];
      (before.mass - after.mass).absolute_value()
        <= T::from_f64(PARTICLE_MASS_TOLERANCE) * after.mass
        && norm(&place) <= T::from_f64(PARTICLE_PLACE_TOLERANCE)
    };
    let pairs = self.ship_in_stack.iter().zip(&self.ship.structure)
      .chain(self.headers_in_stack.iter().zip(&self.headers_in_ship));
    for (&index, after) in pairs
    {
      if !same(&self.stack.structure[index], after)
      {
        return mismatch;
      }
    }
    Ok(())
  }
}

// ---------------------------------------------------------------------------
// The configuration.
// ---------------------------------------------------------------------------

/// The orbit that the ship's burn ends in, at its periapsis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TargetOrbit<T>
{
  /// m above the equatorial radius of the planet.
  pub periapsis_altitude: T,
  /// m above the equatorial radius, not below the periapsis.
  pub apoapsis_altitude: T,
  /// rad, 0 to pi.
  pub inclination: T,
  /// Of the two azimuths that lead into the orbit the southward one, the
  /// second solution of [`launch_azimuths`], and not the northward one.
  pub southward: bool,
}

/// How the mission is flown. Every number is an input; `EarthAscent::new`
/// checks them. Where the example takes its values from is said there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AscentPlan<T: RealField>
{
  /// s, between two commands. The attitude designs are made for one value.
  pub control_period: T,
  /// rad/s and rad/s^2 about roll, pitch and yaw that an attitude error may
  /// ask for.
  pub largest_angular_velocity: Vector3<T>,
  pub largest_angular_acceleration: Vector3<T>,
  /// The attitude designs of the stack at lift-off, at the greatest dynamic
  /// pressure and before burnout, and of the ship.
  pub designs: [ControlData<T>; 4],
  /// Pa. The stack flies the second design from the first value on, rising,
  /// until the dynamic pressure has fallen to the second, lesser one.
  pub handover_dynamic_pressure: [T; 2],

  /// m that the vehicle has risen when it begins to roll.
  pub roll_start_height: T,
  /// rad/s and rad/s^2 of the roll to the launch azimuth.
  pub roll_rate: T,
  pub roll_acceleration: T,
  /// m/s relative to the air at which the pitch-over begins.
  pub pitch_over_speed: T,
  /// What follows the vertical rise: a gravity turn after a kick, or the
  /// angle of the thrust from the vertical against the airspeed. A flight
  /// through wind needs the second, [`pitch_table_of_gravity_turn`] makes it
  /// from the first: note, section 4.2.
  pub pitch: PitchProgram<T>,
  /// rad/s, of the commanded direction in the air.
  pub largest_turn_rate: T,
  /// Pa. The throttle bucket: the least throttle at this dynamic pressure, the
  /// fall of the throttle beginning the fade below it.
  pub largest_dynamic_pressure: T,
  pub dynamic_pressure_fade: T,
  /// m/s^2 of thrust over mass, for the stack and for the ship.
  pub largest_acceleration: [T; 2],
  /// Width in throttle over which one limit takes over from the other.
  pub throttle_fade: T,
  /// Pa rad. The commanded thrust direction stays within this over the dynamic
  /// pressure of the velocity relative to the air,
  pub largest_load_angle: T,
  /// and within this angle, rad.
  pub largest_angle_of_attack: T,

  /// Throttle of the centre engines between the cut-off of the others and the
  /// separation.
  pub staging_throttle: T,
  /// s from that cut-off to the separation.
  pub staging_duration: T,
  /// s before the separation at which the ship's engines get their start
  /// command, at most the staging duration.
  pub ship_start_lead: T,

  /// rad/s, bound on the slope of the steering direction of the ship.
  pub insertion_turn_rate: T,
  /// s before the cut-off after which the direction is no longer corrected.
  pub freeze_time: T,
  /// Passes of the correction in the first call of the insertion and later.
  pub first_iterations: usize,
  pub iterations: usize,
  /// Control periods between two calls of the insertion law.
  pub guidance_periods: u32,
  /// s of mission time after which the stack, and the ship, give up.
  pub latest_time: [T; 2],
}

/// Everything that distinguishes one flight of the mission from another.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EarthAscentConfiguration<T: RealField>
{
  /// Planet, air, wind, gust and turbulence.
  pub environment: FlightEnvironment<T>,
  /// Where the origin O of the stack stands, with the longitude of the site
  /// at mission time zero.
  pub site: GeodeticPosition<T>,
  /// rad, clockwise from north: where the heat shield faces on the pad.
  pub pad_shield_azimuth: T,
  pub target: TargetOrbit<T>,
  pub plan: AscentPlan<T>,
  /// Factors, navigation errors and the stream of the turbulence for the whole
  /// flight; its engine failures are those of the booster.
  pub dispersions: FlightDispersions<T>,
  /// Failures of the ship's engines, in the order of the ship's engines.
  pub ship_engine_failures:
    [Option<EngineFailure<T>>; ENGINE_FAILURE_CAPACITY],
}

/// The attitude design that the stack flies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackDesign
{
  LiftOff,
  GreatestDynamicPressure,
  Burnout,
}

/// The mission: the configuration and what follows from it once and for all.
/// Plain data, the same for every control period of a flight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EarthAscent<T: RealField>
{
  pub configuration: EarthAscentConfiguration<T>,
  /// Of the launch, from the site at mission time zero.
  pub azimuth: LaunchAzimuth<T>,
  pub program: AscentProgram<T>,
  pub target: InsertionTarget<T>,
  pub insertion: InsertionSettings<T>,
  /// In the order of [`AscentPlan::designs`].
  pub controllers: [AttitudeController<T>; 4],
  /// Runge-Kutta steps in a control period, for the stack and for the ship.
  pub steps_per_period: [usize; 2],
  /// m/s^2: what an accelerometer reads on the pad, Eq. (3.2).
  pub pad_gravity: T,
  /// kg: methane above which the booster's upper tank still feeds, Eq. (5.2).
  pub feed_switch_mass: T,
  /// s: the lag of the ship's engines, by which the cut-off command leads.
  pub cutoff_lead: T,
  /// The dispersions with the failures of the ship's engines.
  pub ship_dispersions: FlightDispersions<T>,
}

impl<T: RealField> EarthAscent<T>
{
  /// Checks the configuration against the vehicles and derives the launch
  /// azimuth, the programs of the laws, the controllers and the steps.
  pub fn new(
    vehicles: &AscentVehicles<T>,
    configuration: &EarthAscentConfiguration<T>)
    -> Result<Self, EarthAscentError>
  {
    use EarthAscentError::OutOfRange;
    let zero = T::zero();
    let plan = &configuration.plan;
    let planet = &configuration.environment.planet;
    let target = &configuration.target;
    positive(plan.control_period, "control_period")?;
    positive(plan.roll_rate, "roll_rate")?;
    positive(plan.roll_acceleration, "roll_acceleration")?;
    positive(plan.largest_load_angle, "largest_load_angle")?;
    positive(plan.largest_angle_of_attack, "largest_angle_of_attack")?;
    positive(plan.staging_duration, "staging_duration")?;
    positive(target.periapsis_altitude, "periapsis_altitude")?;
    if !(plan.roll_start_height >= zero && plan.roll_start_height.is_finite())
    {
      return Err(OutOfRange("roll_start_height"));
    }
    if !(plan.handover_dynamic_pressure[1] > zero
      && plan.handover_dynamic_pressure[0] > plan.handover_dynamic_pressure[1]
      && plan.handover_dynamic_pressure[0].is_finite())
    {
      return Err(OutOfRange("handover_dynamic_pressure"));
    }
    if !(plan.ship_start_lead >= zero
      && plan.ship_start_lead <= plan.staging_duration)
    {
      return Err(OutOfRange("ship_start_lead"));
    }
    if !(target.apoapsis_altitude >= target.periapsis_altitude
      && target.apoapsis_altitude.is_finite())
    {
      return Err(OutOfRange("apoapsis_altitude"));
    }
    if plan.guidance_periods == 0
    {
      return Err(EarthAscentError::NotPositive("guidance_periods"));
    }
    if !(plan.latest_time[0] > zero && plan.latest_time[1] > zero)
    {
      return Err(EarthAscentError::NotPositive("latest_time"));
    }
    if !configuration.dispersions.is_valid(vehicles.stack.engines.len())
    {
      return Err(OutOfRange("dispersions"));
    }
    let ship_dispersions = FlightDispersions
    {
      engine_failures: configuration.ship_engine_failures,
      ..configuration.dispersions
    };
    if !ship_dispersions.is_valid(vehicles.ship.engines.len())
    {
      return Err(OutOfRange("ship_engine_failures"));
    }

    let mut all = [false; ENGINE_CAPACITY];
    all[..vehicles.stack.engines.len()].fill(true);
    let booster = vehicles.stack.engine_capability(&all)
      .ok_or(EarthAscentError::NoEngines)?;
    if !(plan.staging_throttle >= booster.minimum_throttle
      && plan.staging_throttle <= booster.maximum_throttle)
    {
      return Err(OutOfRange("staging_throttle"));
    }

    // Insertion at the periapsis, Eq. (7.1).
    let periapsis = planet.equatorial_radius + target.periapsis_altitude;
    let apoapsis = planet.equatorial_radius + target.apoapsis_altitude;
    let site = position_from_geodetic(planet, &configuration.site);
    let speed = (T::from_f64(2.0) * planet.gravitational_parameter * apoapsis
      / (periapsis * (periapsis + apoapsis))).square_root();
    let azimuths = launch_azimuths(planet, &site, speed, target.inclination);
    if azimuths.count == 0
    {
      return Err(EarthAscentError::NoLaunchAzimuth);
    }
    let azimuth = azimuths.solutions[
      if target.southward && azimuths.count == 2 { 1 } else { 0 }];

    let program = AscentProgram::new(
      azimuth.relative_azimuth, plan.pitch_over_speed, plan.largest_turn_rate,
      plan.pitch,
      LoadLimits::new(
        plan.largest_dynamic_pressure, plan.dynamic_pressure_fade,
        plan.largest_acceleration[0], plan.throttle_fade)?)?;
    let insertion = InsertionSettings::new(
      plan.largest_acceleration[1], plan.insertion_turn_rate, plan.freeze_time,
      plan.first_iterations, plan.iterations)?;
    let mut controllers = [attitude_controller(
      &plan.designs[0], plan.control_period, plan.largest_angular_velocity,
      plan.largest_angular_acceleration)?; 4];
    for (controller, design) in controllers.iter_mut().zip(&plan.designs)
    {
      *controller = attitude_controller(
        design, plan.control_period, plan.largest_angular_velocity,
        plan.largest_angular_acceleration)?;
    }

    // Drained tanks have the highest frequency.
    let steps = |highest: T| {
      let product = highest * plan.control_period
        / T::from_f64(LARGEST_STEP_FREQUENCY_PRODUCT);
      (product.to_f64().ceil() as usize).max(1)
    };
    let stack_tanks = vehicles.stack.dry_tanks();
    let ship_tanks = vehicles.ship.dry_tanks();
    let steps_per_period = [
      steps(highest_angular_frequency(
        &vehicles.stack, &stack_tanks[..vehicles.stack.tanks.len()])?),
      steps(highest_angular_frequency(
        &vehicles.ship, &ship_tanks[..vehicles.ship.tanks.len()])?)];

    // Eq. (3.2): gravity less the centripetal acceleration of the ground.
    let turning = surface_frame_velocity(
      planet, &surface_frame_velocity(planet, &site));
    let pad_gravity =
      norm(&subtract(&gravitational_acceleration(planet, &site), &turning));

    // Eq. (5.2): what the engines draw in a few control periods.
    let fuel_share = T::one()
      / (T::one() + vehicles.stack.engines[0].engine.mixture_ratio);
    let upper = &vehicles.stack.tanks[stack_tanks::BOOSTER_METHANE];
    let feed_switch_mass = upper.least_mass()
      + T::from_f64(FEED_SWITCH_PERIODS) * plan.control_period
        * booster.maximum_throttle * booster.mass_flow * fuel_share;

    let target = InsertionTarget::at_apsis(
      planet, periapsis, apoapsis, &azimuth.orbit_normal)?;
    Ok(Self
    {
      configuration: *configuration,
      azimuth,
      program,
      target,
      insertion,
      controllers,
      steps_per_period,
      pad_gravity,
      feed_switch_mass,
      cutoff_lead: vehicles.ship.engines.first()
        .ok_or(EarthAscentError::NoEngines)?.engine.throttle_time_constant,
      ship_dispersions,
    })
  }

  /// The settings of a phase flown with one of the designs, on the stack
  /// (`leg` 0) or on the ship (1). On the clamps the engines do not work
  /// against the torque of the wind: with little thrust they would swing to
  /// their stops, and the clamps hold the vehicle anyway.
  fn settings(
    &self,
    controller: usize,
    leg: usize,
    feed: FeedSelection,
    on_the_pad: bool) -> PhaseSettings<T>
  {
    PhaseSettings
    {
      control_period: self.configuration.plan.control_period,
      steps_per_period: self.steps_per_period[leg],
      controller: self.controllers[controller],
      effectors: EffectorSettings
      {
        uses_engines: true,
        uses_surfaces: false,
        uses_jets: false,
        neutral_deflection: [T::zero(); SURFACE_CAPACITY],
        compensates_aerodynamic_torque: !on_the_pad,
      },
      feed,
      latest_time: self.configuration.plan.latest_time[leg],
    }
  }
}

// ---------------------------------------------------------------------------
// What the laws remember.
// ---------------------------------------------------------------------------

/// Where the roll to the launch azimuth is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RollPhase
{
  /// Rising with the attitude of the pad.
  Waiting,
  Turning,
  Done,
}

/// The memory of the stack's guidance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StackGuidance<T: RealField>
{
  pub ascent: AscentMemory<T>,
  pub roll: RollPhase,
  /// The roll, once it has begun.
  pub slew: Option<EigenaxisSlew<T>>,
  /// m: the altitude that navigation gave at the first call.
  pub pad_altitude: Option<T>,
  /// The design that the dynamic pressure asks for.
  pub design: StackDesign,
  /// Whether the last command was held back by the load-angle limit.
  pub load_angle_limited: bool,
  /// s, mission time: when the roll began and ended, the pitch-over began and
  /// the gravity turn began.
  pub roll_times: [Option<T>; 2],
  pub pitch_over_time: Option<T>,
  pub gravity_turn_time: Option<T>,
}

impl<T: RealField> StackGuidance<T>
{
  /// Before the engines start, at a mission time in s.
  pub fn on_the_pad(time: T) -> Self
  {
    Self
    {
      ascent: AscentMemory::on_the_pad(time),
      roll: RollPhase::Waiting,
      slew: None,
      pad_altitude: None,
      design: StackDesign::LiftOff,
      load_angle_limited: false,
      roll_times: [None; 2],
      pitch_over_time: None,
      gravity_turn_time: None,
    }
  }
}

/// The memory of the ship's guidance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShipGuidance<T: RealField>
{
  pub insertion: InsertionMemory<T>,
  /// Control periods until the insertion law is called again.
  pub periods_to_next_call: u32,
  /// The last commanded thrust direction, a unit vector in inertial
  /// components, and its mission time in s; none before the first command.
  pub direction: Option<Vector3<T>>,
  pub time: T,
  /// s, mission time, at which the engines were told to stop.
  pub cutoff_command_time: Option<T>,
  /// The attitude held after the cut-off.
  pub final_attitude: AttitudeCommand<T>,
  /// m and m/s, what the last prediction of the law missed the target by.
  pub position_miss: T,
  pub velocity_miss: T,
  /// kg, the mass that the law expects at the cut-off.
  pub cutoff_mass: T,
}

impl<T: RealField> ShipGuidance<T>
{
  pub fn at_separation() -> Self
  {
    Self
    {
      insertion: InsertionMemory::start(),
      periods_to_next_call: 0,
      direction: None,
      time: T::zero(),
      cutoff_command_time: None,
      final_attitude: AttitudeCommand::hold(identity_quaternion()),
      position_miss: T::zero(),
      velocity_miss: T::zero(),
      cutoff_mass: T::zero(),
    }
  }
}

// ---------------------------------------------------------------------------
// The laws.
// ---------------------------------------------------------------------------

/// The commanded thrust direction, held within the load angle that the dynamic
/// pressure allows: Eq. (4.3).
///
/// `direction` and `direction_rate` (1/s) are the command, `air_velocity` in
/// m/s is the velocity relative to the air, all in inertial components. The
/// angle between the result and the air velocity is at most
/// `largest_load_angle / dynamic_pressure` (Pa rad over Pa) and at most
/// `largest_angle` in rad. Returns the direction, its rate, and whether the
/// limit acted. Without airspeed or dynamic pressure nothing is limited.
pub fn limited_to_load_angle<T: RealField>(
  direction: &Vector3<T>,
  direction_rate: &Vector3<T>,
  air_velocity: &Vector3<T>,
  dynamic_pressure: T,
  largest_load_angle: T,
  largest_angle: T) -> (Vector3<T>, Vector3<T>, bool)
{
  let zero = T::zero();
  let airspeed = norm(air_velocity);
  if !(airspeed > zero && dynamic_pressure > zero)
  {
    return (*direction, *direction_rate, false);
  }
  let allowed = largest_angle.minimum(largest_load_angle / dynamic_pressure);
  let along = scale(air_velocity, T::one() / airspeed);
  let angle = norm(&cross(&along, direction))
    .arctangent_2(dot(&along, direction));
  if angle <= allowed
  {
    return (*direction, *direction_rate, false);
  }
  let across = closest_perpendicular(&along, direction);
  let limited =
    add_scaled(&scale(&along, allowed.cosine()), allowed.sine(), &across);
  // A rate has no part along its direction.
  let rate =
    add_scaled(direction_rate, -dot(direction_rate, &limited), &limited);
  (limited, rate, true)
}

/// The unit vector `from` turned toward the unit vector `toward` by at most
/// `largest_angle` in rad, and whether that reaches it.
pub fn turned_toward<T: RealField>(
  from: &Vector3<T>,
  toward: &Vector3<T>,
  largest_angle: T) -> (Vector3<T>, bool)
{
  let angle = norm(&cross(from, toward)).arctangent_2(dot(from, toward));
  if angle <= largest_angle
  {
    return (*toward, true);
  }
  let across = closest_perpendicular(from, toward);
  (
    add_scaled(
      &scale(from, largest_angle.cosine()), largest_angle.sine(), &across),
    false,
  )
}

/// The command of the stack for one control period: Eqs. (4.1) to (4.4).
///
/// In `staging` only the centre engines burn, at the staging throttle.
pub fn stack_command<T: RealField>(
  mission: &EarthAscent<T>,
  vehicle: &FlightVehicle<T, STACK_COORDINATES>,
  staging: bool,
  navigation: &NavigationState<T>,
  state: &VehicleState<T, STACK_COORDINATES>,
  memory: &mut StackGuidance<T>) -> FlightCommand<T>
{
  let zero = T::zero();
  let configuration = &mission.configuration;
  let plan = &configuration.plan;
  let planet = &configuration.environment.planet;
  let now = navigation.time;
  let mut burns = [false; ENGINE_CAPACITY];
  for (index, burn) in burns.iter_mut().enumerate()
    .take(vehicle.engines.len())
  {
    *burn = !state.engine_is_lost[index]
      && (!staging || index < CENTER_ENGINE_COUNT);
  }
  let pad_altitude = *memory.pad_altitude.get_or_insert(navigation.altitude);
  let Some(engines) = vehicle.engine_capability(&burns)
  else
  {
    return FlightCommand::coast(AttitudeCommand::hold(navigation.quaternion));
  };
  let (command, next) = atmospheric_ascent(
    &mission.program, &engines, planet, navigation, &memory.ascent);

  let [east, north, up] =
    east_north_up(&geodetic_position(planet, &navigation.position));
  let normal_of = |azimuth: T| {
    let horizontal =
      add_scaled(&scale(&north, azimuth.cosine()), azimuth.sine(), &east);
    cross(&up, &horizontal)
  };
  let plane_normal = normal_of(mission.program.downrange_azimuth);
  let mut attitude = command.attitude;
  memory.load_angle_limited = false;
  if memory.roll == RollPhase::Done
  {
    if memory.ascent.phase == AscentPhase::VerticalRise
      && next.phase != AscentPhase::VerticalRise
    {
      memory.pitch_over_time = Some(now);
    }
    if memory.ascent.phase != AscentPhase::GravityTurn
      && next.phase == AscentPhase::GravityTurn
    {
      memory.gravity_turn_time = Some(now);
    }
    memory.ascent = next;
    let (direction, rate, limited) = limited_to_load_angle(
      &command.direction, &command.direction_rate,
      &navigation.air_relative_velocity, navigation.dynamic_pressure,
      plan.largest_load_angle, plan.largest_angle_of_attack);
    if limited
    {
      attitude = attitude_along(&direction, &rate, &plane_normal);
      memory.load_angle_limited = true;
    }
  }
  else
  {
    // The pitch program waits for the roll: the law stays in its vertical
    // rise, whose command is the vertical.
    memory.ascent = AscentMemory::on_the_pad(now);
    let rate = surface_frame_velocity(planet, &up);
    let on_the_pad = attitude_along(
      &up, &rate, &normal_of(configuration.pad_shield_azimuth));
    let rolled = attitude_along(&up, &rate, &plane_normal);
    attitude = on_the_pad;
    if memory.roll == RollPhase::Waiting
      && navigation.altitude - pad_altitude >= plan.roll_start_height
    {
      memory.slew = EigenaxisSlew::new(
        now, &on_the_pad.quaternion, &rolled.quaternion, plan.roll_rate,
        plan.roll_acceleration).ok();
      memory.roll = RollPhase::Turning;
      memory.roll_times[0] = Some(now);
    }
    if memory.roll == RollPhase::Turning
    {
      match &memory.slew
      {
        Some(slew) if now < slew.start_time + slew.duration =>
          attitude = slew.command(now),
        _ =>
        {
          attitude = rolled;
          memory.roll = RollPhase::Done;
          memory.roll_times[1] = Some(now);
        }
      }
    }
  }

  // Eq. (6.1): the hand-over between the designs.
  let dynamic_pressure = navigation.dynamic_pressure;
  memory.design = match memory.design
  {
    StackDesign::LiftOff
      if dynamic_pressure >= plan.handover_dynamic_pressure[0] =>
      StackDesign::GreatestDynamicPressure,
    StackDesign::GreatestDynamicPressure
      if dynamic_pressure <= plan.handover_dynamic_pressure[1] =>
      StackDesign::Burnout,
    design => design,
  };

  let mut throttle = [zero; ENGINE_CAPACITY];
  for (index, _) in burns.iter().enumerate().filter(|(_, &burn)| burn)
  {
    throttle[index] =
      if staging { plan.staging_throttle } else { command.throttle.throttle };
  }
  FlightCommand { attitude, throttle }
}

/// The command of the ship for one control period: Eqs. (7.2) to (7.4).
pub fn ship_command<T: RealField>(
  mission: &EarthAscent<T>,
  vehicle: &FlightVehicle<T, STAGE_COORDINATES>,
  navigation: &NavigationState<T>,
  state: &VehicleState<T, STAGE_COORDINATES>,
  memory: &mut ShipGuidance<T>) -> FlightCommand<T>
{
  let zero = T::zero();
  let now = navigation.time;
  if memory.cutoff_command_time.is_some()
  {
    return FlightCommand::coast(memory.final_attitude);
  }
  let mut burns = [false; ENGINE_CAPACITY];
  for (index, burn) in burns.iter_mut().enumerate()
    .take(vehicle.engines.len())
  {
    *burn =
      state.engine_can_run(vehicle, FeedSelection::Main, index);
  }
  let Some(engines) = vehicle.engine_capability(&burns)
  else
  {
    // Nothing burns any more: the attitude of now is as good as any.
    memory.final_attitude = AttitudeCommand::hold(navigation.quaternion);
    return FlightCommand::coast(memory.final_attitude);
  };
  let planet = &mission.configuration.environment.planet;
  if memory.periods_to_next_call == 0
    || memory.insertion.phase == InsertionPhase::Start
  {
    let (command, next) = orbit_insertion(
      &mission.target, &mission.insertion, &engines, planet, navigation,
      &memory.insertion);
    memory.insertion = next;
    memory.position_miss = command.position_miss;
    memory.velocity_miss = command.velocity_miss;
    memory.cutoff_mass = command.cutoff_mass;
    memory.periods_to_next_call = mission.configuration.plan.guidance_periods;
  }
  memory.periods_to_next_call -= 1;

  // Eq. (7.4): the thrust that is left after the command adds the velocity of
  // one time constant at the present thrust, so the command leads by it.
  let insertion = &memory.insertion;
  let time_to_go = insertion.cutoff_time - now;
  let half_period =
    T::from_f64(0.5) * mission.configuration.plan.control_period;
  if insertion.phase == InsertionPhase::Finished
    || time_to_go <= mission.cutoff_lead + half_period
  {
    let direction = insertion.steering.direction(insertion.cutoff_time);
    memory.final_attitude = attitude_along(
      &direction, &zero_vector(), &mission.target.plane_normal);
    memory.cutoff_command_time = Some(now);
    return FlightCommand::coast(memory.final_attitude);
  }
  // Eq. (7.3): the ship comes off the booster with the attitude of the
  // gravity turn, and the command goes from there to the direction of the law
  // no faster than the law itself may turn.
  let plan = &mission.configuration.plan;
  let (wanted, wanted_rate) = insertion.steering.direction_and_rate(now);
  let nose = matrix_vector_product(
    &rotation_matrix(&navigation.quaternion), &[T::one(), zero, zero]);
  let last = memory.direction.unwrap_or(nose);
  let elapsed = if memory.direction.is_some()
  {
    (now - memory.time).maximum(zero)
  }
  else
  {
    zero
  };
  let (direction, arrived) =
    turned_toward(&last, &wanted, plan.insertion_turn_rate * elapsed);
  let rate = if arrived
  {
    wanted_rate
  }
  else
  {
    let ahead = closest_perpendicular(&direction, &wanted);
    scale(&ahead, plan.insertion_turn_rate)
  };
  memory.direction = Some(direction);
  memory.time = now;
  let attitude =
    attitude_along(&direction, &rate, &mission.target.plane_normal);
  let level = engines.throttle_for_thrust(
    navigation.mass * mission.insertion.largest_acceleration,
    navigation.ambient_pressure);
  let mut throttle = [zero; ENGINE_CAPACITY];
  for (index, _) in burns.iter().enumerate().filter(|(_, &burn)| burn)
  {
    throttle[index] = level;
  }
  FlightCommand { attitude, throttle }
}

// ---------------------------------------------------------------------------
// What a flight leaves behind.
// ---------------------------------------------------------------------------

/// The greatest value of a quantity and when it occurred.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Greatest<T>
{
  pub value: T,
  /// Mission time, s.
  pub time: T,
}

impl<T: RealField> Greatest<T>
{
  fn none() -> Self { Self { value: T::zero(), time: T::zero() } }

  fn update(&mut self, value: T, time: T)
  {
    if value > self.value
    {
      *self = Self { value, time };
    }
  }
}

/// Bending and slosh at one instant, with what loads them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StructuralSnapshot<T>
{
  /// Mission time, s.
  pub time: T,
  /// Pa.
  pub dynamic_pressure: T,
  pub mach: T,
  /// rad, between the body axis and the velocity relative to the air.
  pub angle_of_attack: T,
  /// m/s^2, along the body axis: force of engines and air over the mass.
  pub axial_specific_force: T,
  /// N m, the greatest along the vehicle, and its station in m.
  pub bending_moment: T,
  pub bending_moment_station: T,
  /// m, of the tip of the nose from the undeformed axis.
  pub tip_deflection: T,
  /// m, of the slosh mass from the tank axis, the greatest of all tanks.
  pub slosh_displacement: T,
  /// rad, the greatest deflection of an engine.
  pub gimbal_angle: T,
}

impl<T: RealField> StructuralSnapshot<T>
{
  fn none() -> Self
  {
    let zero = T::zero();
    Self
    {
      time: zero, dynamic_pressure: zero, mach: zero, angle_of_attack: zero,
      axial_specific_force: zero, bending_moment: zero,
      bending_moment_station: zero, tip_deflection: zero,
      slosh_displacement: zero, gimbal_angle: zero,
    }
  }
}

/// What the summary of the simulation does not hold: peaks of the gimbals, of
/// slosh and bending, and of the load angle, and the structure at the greatest
/// dynamic pressure and at the last sample. Plain data, fed with every sample.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LegMonitor<T: RealField, const N: usize>
{
  /// The section at the tip of the nose, for its deflection.
  tip: BeamSection<T, N>,
  first_slosh_coordinate: usize,
  engine_count: usize,
  /// rad and rad/s, of any engine about either axis.
  pub gimbal_angle: Greatest<T>,
  pub gimbal_rate: Greatest<T>,
  /// m.
  pub slosh_displacement: Greatest<T>,
  pub tip_deflection: Greatest<T>,
  /// Pa rad: dynamic pressure times the angle of attack.
  pub load_angle: Greatest<T>,
  /// rad, between the commanded and the measured attitude.
  pub attitude_error: Greatest<T>,
  pub at_greatest_dynamic_pressure: StructuralSnapshot<T>,
  pub last: StructuralSnapshot<T>,
  /// Samples seen.
  pub samples: u32,
}

/// rad, between the body axis and the velocity relative to the air, from the
/// two angles of the contract: `cos = cos(alpha) cos(beta)`.
fn total_angle_of_attack<T: RealField>(angle_of_attack: T, sideslip: T) -> T
{
  (angle_of_attack.cosine() * sideslip.cosine())
    .maximum(-T::one()).minimum(T::one()).arccosine()
}

impl<T: RealField, const N: usize> LegMonitor<T, N>
{
  /// For a vehicle whose coordinates from `first_slosh_coordinate` on are
  /// slosh displacements in m.
  pub fn new(vehicle: &FlightVehicle<T, N>, first_slosh_coordinate: usize)
    -> Self
  {
    Self
    {
      tip: vehicle.load_stations.last().map_or(
        BeamSection::undeformed(T::zero()), |station| station.section),
      first_slosh_coordinate,
      engine_count: vehicle.engines.len(),
      gimbal_angle: Greatest::none(),
      gimbal_rate: Greatest::none(),
      slosh_displacement: Greatest::none(),
      tip_deflection: Greatest::none(),
      load_angle: Greatest::none(),
      attitude_error: Greatest::none(),
      at_greatest_dynamic_pressure: StructuralSnapshot::none(),
      last: StructuralSnapshot::none(),
      samples: 0,
    }
  }

  /// The structure in one sample.
  pub fn snapshot(&self, sample: &FlightSample<T, N>) -> StructuralSnapshot<T>
  {
    let zero = T::zero();
    let eta = &sample.state.motion.generalized_displacement;
    let mut tip = [zero; 2];
    for i in 0..N
    {
      tip[0] = tip[0] + self.tip.lateral_y[i] * eta[i];
      tip[1] = tip[1] + self.tip.lateral_z[i] * eta[i];
    }
    let mut slosh = zero;
    let mut pair = self.first_slosh_coordinate;
    while pair + 1 < N
    {
      slosh = slosh.maximum(
        (eta[pair] * eta[pair] + eta[pair + 1] * eta[pair + 1]).square_root());
      pair += 2;
    }
    let mut gimbal = zero;
    for engine in &sample.state.gimbal[..self.engine_count]
    {
      gimbal = gimbal.maximum(engine.pitch.absolute_value())
        .maximum(engine.yaw.absolute_value());
    }
    let angles = &sample.aerodynamic_angles;
    StructuralSnapshot
    {
      time: sample.state.time,
      dynamic_pressure: sample.navigation.dynamic_pressure,
      mach: sample.navigation.mach,
      angle_of_attack:
        total_angle_of_attack(angles.angle_of_attack, angles.sideslip),
      axial_specific_force: sample.specific_force[0],
      bending_moment: sample.bending_moment,
      bending_moment_station: sample.bending_moment_station,
      tip_deflection: (tip[0] * tip[0] + tip[1] * tip[1]).square_root(),
      slosh_displacement: slosh,
      gimbal_angle: gimbal,
    }
  }
}

impl<T: RealField, const N: usize> FlightRecorder<T, N> for LegMonitor<T, N>
{
  fn record(&mut self, sample: &FlightSample<T, N>)
  {
    let now = self.snapshot(sample);
    let time = now.time;
    let mut rate = T::zero();
    for engine in &sample.state.gimbal[..self.engine_count]
    {
      rate = rate.maximum(engine.pitch_rate.absolute_value())
        .maximum(engine.yaw_rate.absolute_value());
    }
    // A gimbal that swings while the thrust dies away turns nothing.
    if sample.command.throttle.iter().any(|&x| x > T::zero())
    {
      self.gimbal_angle.update(now.gimbal_angle, time);
      self.gimbal_rate.update(rate, time);
    }
    self.slosh_displacement.update(now.slosh_displacement, time);
    self.tip_deflection.update(now.tip_deflection, time);
    self.load_angle.update(now.dynamic_pressure * now.angle_of_attack, time);
    self.attitude_error.update(
      angle_between_attitudes(
        &sample.command.attitude.quaternion, &sample.navigation.quaternion),
      time);
    if self.samples == 0
      || now.dynamic_pressure
        > self.at_greatest_dynamic_pressure.dynamic_pressure
    {
      self.at_greatest_dynamic_pressure = now;
    }
    self.last = now;
    self.samples += 1;
  }
}

/// Feeds the monitor of a leg and the recorder of the caller.
struct Watched<'a, T: RealField, R, const N: usize>
{
  monitor: &'a mut LegMonitor<T, N>,
  recorder: &'a mut R,
}

impl<T: RealField, R: FlightRecorder<T, N>, const N: usize>
  FlightRecorder<T, N> for Watched<'_, T, R, N>
{
  fn record(&mut self, sample: &FlightSample<T, N>)
  {
    self.monitor.record(sample);
    self.recorder.record(sample);
  }
}

/// Which vehicle a sample belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Leg
{
  Stack,
  Ship,
}

/// One line of the time history: the flight at the start of a control period.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AscentSample<T>
{
  pub leg: Leg,
  /// Mission time, s.
  pub time: T,
  /// Of the centre of mass, inertial components, m and m/s.
  pub position: Vector3<T>,
  pub velocity: Vector3<T>,
  /// From O to the centre of mass, body components, m.
  pub center_offset: Vector3<T>,
  /// rad/s, body components.
  pub angular_velocity: Vector3<T>,
  /// kg and kg/s.
  pub mass: T,
  pub mass_flow: T,
  /// Force of engines and air over the mass, and of the engines alone,
  /// inertial components, m/s^2.
  pub specific_force: Vector3<T>,
  pub thrust_acceleration: Vector3<T>,
  /// m, above the ellipsoid.
  pub altitude: T,
  /// Pa.
  pub dynamic_pressure: T,
  pub mach: T,
  /// The greatest throttle that any engine was asked for.
  pub throttle: T,
  /// rad, commanded against measured attitude.
  pub attitude_error: T,
  /// W/m^2, at the tip of the nose.
  pub heat_flux: T,
  pub slosh_is_held: bool,
  pub structure: StructuralSnapshot<T>,
}

/// The time history of a flight. Host only.
#[derive(Clone, Debug, PartialEq)]
pub struct AscentHistory<T: RealField>
{
  every: usize,
  seen: [usize; 2],
  stack: LegMonitor<T, STACK_COORDINATES>,
  ship: LegMonitor<T, STAGE_COORDINATES>,
  pub samples: Vec<AscentSample<T>>,
}

impl<T: RealField> AscentHistory<T>
{
  /// Keeps one sample in `every` of each leg; zero counts as one.
  pub fn new(vehicles: &AscentVehicles<T>, every: usize) -> Self
  {
    Self
    {
      every: every.max(1),
      seen: [0; 2],
      stack: LegMonitor::new(&vehicles.stack, STRUCTURAL_COORDINATES),
      ship: LegMonitor::new(&vehicles.ship, STRUCTURAL_COORDINATES),
      samples: Vec::new(),
    }
  }

  /// Whether the next sample of a leg is one to keep.
  fn takes(&mut self, leg: Leg) -> bool
  {
    let seen = &mut self.seen[leg as usize];
    *seen += 1;
    (*seen - 1) % self.every == 0
  }
}

/// rad, between two attitudes given as unit quaternions.
fn angle_between_attitudes<T: RealField>(a: &[T; 4], b: &[T; 4]) -> T
{
  let cosine = (0..4).fold(T::zero(), |sum, k| sum + a[k] * b[k])
    .absolute_value().minimum(T::one());
  T::from_f64(2.0) * cosine.arccosine()
}

/// One line of the history from one sample of the simulation.
fn ascent_sample<T: RealField, const N: usize>(
  monitor: &LegMonitor<T, N>,
  leg: Leg,
  sample: &FlightSample<T, N>) -> AscentSample<T>
{
  let rotation = rotation_matrix(&sample.state.motion.quaternion);
  AscentSample
  {
    leg,
    time: sample.state.time,
    position: sample.position,
    velocity: sample.velocity,
    center_offset: transpose_vector_product(
      &rotation, &subtract(&sample.position, &sample.state.motion.position)),
    angular_velocity: sample.state.motion.angular_velocity,
    mass: sample.mass,
    mass_flow: sample.mass_flow,
    specific_force: matrix_vector_product(&rotation, &sample.specific_force),
    thrust_acceleration: matrix_vector_product(
      &rotation, &scale(&sample.thrust, T::one() / sample.mass)),
    altitude: sample.navigation.altitude,
    dynamic_pressure: sample.navigation.dynamic_pressure,
    mach: sample.navigation.mach,
    throttle: sample.command.throttle.iter()
      .fold(T::zero(), |most, &x| most.maximum(x)),
    attitude_error: angle_between_attitudes(
      &sample.command.attitude.quaternion, &sample.navigation.quaternion),
    heat_flux: sample.heat_flux,
    slosh_is_held: sample.slosh_is_held,
    structure: monitor.snapshot(sample),
  }
}

impl<T: RealField> FlightRecorder<T, STACK_COORDINATES> for AscentHistory<T>
{
  fn record(&mut self, sample: &FlightSample<T, STACK_COORDINATES>)
  {
    if self.takes(Leg::Stack)
    {
      self.samples.push(ascent_sample(&self.stack, Leg::Stack, sample));
    }
  }
}

impl<T: RealField> FlightRecorder<T, STAGE_COORDINATES> for AscentHistory<T>
{
  fn record(&mut self, sample: &FlightSample<T, STAGE_COORDINATES>)
  {
    if self.takes(Leg::Ship)
    {
      self.samples.push(ascent_sample(&self.ship, Leg::Ship, sample));
    }
  }
}

/// Mission times of what happened, s. None for what has not.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AscentEvents<T>
{
  /// The clamps let go.
  pub lift_off: Option<T>,
  pub roll: [Option<T>; 2],
  pub pitch_over: Option<T>,
  pub gravity_turn: Option<T>,
  /// The stack takes the design of the greatest dynamic pressure, and leaves
  /// it for that of burnout.
  pub design_handover: [Option<T>; 2],
  /// The engines draw methane from the tube.
  pub feed_switch: Option<T>,
  /// All engines of the booster but the centre trio are told to stop.
  pub booster_cutoff: Option<T>,
  pub separation: Option<T>,
  /// The ship's engines are told to stop, and have stopped.
  pub ship_cutoff: Option<T>,
  pub insertion: Option<T>,
}

impl<T: RealField> AscentEvents<T>
{
  fn none() -> Self
  {
    Self
    {
      lift_off: None, roll: [None; 2], pitch_over: None, gravity_turn: None,
      design_handover: [None; 2], feed_switch: None, booster_cutoff: None,
      separation: None, ship_cutoff: None, insertion: None,
    }
  }
}

/// Where a flight is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AscentStage
{
  /// Engines run up; the clamps hold. Section 3.
  OnThePad,
  /// The stack on all its engines.
  StackAscent,
  /// The stack on the centre engines while the ship's engines start.
  HotStaging,
  /// The stages come apart: host only.
  Separation,
  ShipAscent,
  /// The ship's engines have stopped.
  Ended,
}

/// How a call of [`advance`] came back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AscentStatus
{
  /// The allowed number of control periods is flown. Call again to go on.
  Paused,
  /// The flight waits for [`separate_ship`], which runs on the host only.
  AtSeparation,
  /// The ship has cut its engines off by the law. Whether it is in the orbit
  /// is for [`Insertion::meets`] to say.
  CutOff,
  /// The ship's tanks ran dry before the law was done.
  PropellantExhausted,
  /// A phase of the simulation ended in another way than it should. A status
  /// for which [`ran_away`] holds is a vehicle that broke up.
  Stopped(PhaseStatus),
  /// The ship has no state that keeps the momentum of its particles.
  SeparationFailed(FlexibleBodyError),
}

/// The state that the ship's burn ends in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Insertion<T: RealField>
{
  /// Mission time, s.
  pub time: T,
  /// Of the centre of mass, inertial components, m and m/s.
  pub position: Vector3<T>,
  pub velocity: Vector3<T>,
  /// kg.
  pub mass: T,
  /// Main propellant above what the engines cannot use, kg.
  pub usable_propellant: T,
  /// None when the path is no ellipse.
  pub elements: Option<OrbitalElements<T>>,
}

/// How far an insertion may be from its target and count as one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InsertionTolerance<T>
{
  /// m, on the altitude of either apsis.
  pub apsis_altitude: T,
  /// rad, between the orbit plane and the target plane.
  pub plane: T,
}

impl<T: RealField> Insertion<T>
{
  /// m, periapsis and apoapsis less those of the target; None without orbit.
  pub fn apsis_errors(&self, mission: &EarthAscent<T>) -> Option<[T; 2]>
  {
    let radius = mission.configuration.environment.planet.equatorial_radius;
    let target = &mission.configuration.target;
    self.elements.map(|elements| [
      elements.periapsis_radius - radius - target.periapsis_altitude,
      elements.apoapsis_radius - radius - target.apoapsis_altitude])
  }

  /// rad, between the angular momentum and the normal of the target plane.
  pub fn plane_error(&self, mission: &EarthAscent<T>) -> T
  {
    let momentum = cross(&self.position, &self.velocity);
    let normal = &mission.target.plane_normal;
    norm(&cross(&momentum, normal)).arctangent_2(dot(&momentum, normal))
  }

  /// Whether the ship is in the orbit it was sent to, within the tolerance.
  pub fn meets(
    &self,
    mission: &EarthAscent<T>,
    tolerance: &InsertionTolerance<T>) -> bool
  {
    self.apsis_errors(mission).is_some_and(|errors| {
      errors.iter().all(|x| x.absolute_value() <= tolerance.apsis_altitude)
    }) && self.plane_error(mission) <= tolerance.plane
  }
}

/// Everything that lasts in a flight. Plain data: a flight that is cut into
/// any number of calls of [`advance`] has the same bits as one call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AscentFlight<T: RealField>
{
  pub stage: AscentStage,
  /// Why the flight is over, once it is.
  pub outcome: Option<AscentStatus>,
  pub stack: VehicleState<T, STACK_COORDINATES>,
  /// The ship after the separation.
  pub ship: VehicleState<T, STAGE_COORDINATES>,
  pub design: StackDesign,
  pub feed: FeedSelection,
  pub stack_guidance: StackGuidance<T>,
  pub ship_guidance: ShipGuidance<T>,
  pub stack_summary: FlightSummary<T>,
  pub ship_summary: FlightSummary<T>,
  pub stack_monitor: LegMonitor<T, STACK_COORDINATES>,
  pub ship_monitor: LegMonitor<T, STAGE_COORDINATES>,
  pub events: AscentEvents<T>,
  /// The structure of the stack in its last sample before the separation.
  pub at_staging: StructuralSnapshot<T>,
  /// kg that the ship's engines used while they started on the booster,
  /// Eq. (6.3). The summaries do not hold it.
  pub ship_start_propellant: T,
  pub insertion: Option<Insertion<T>>,
}

impl<T: RealField> AscentFlight<T>
{
  /// The stack on the pad at mission time zero, tanks full, engines off.
  pub fn on_the_pad(mission: &EarthAscent<T>, vehicles: &AscentVehicles<T>)
    -> Self
  {
    let zero = T::zero();
    let configuration = &mission.configuration;
    let motion = ground_state(
      &configuration.environment.planet, &configuration.site, zero,
      configuration.pad_shield_azimuth);
    let at_rest = FlexibleState::rigid(
      zero_vector(), zero_vector(), identity_quaternion(), zero_vector());
    Self
    {
      stage: AscentStage::OnThePad,
      outcome: None,
      stack: VehicleState::new(zero, motion, vehicles.stack.full_tanks()),
      ship: VehicleState::new(zero, at_rest, vehicles.ship.full_tanks()),
      design: StackDesign::LiftOff,
      feed: FeedSelection::Main,
      stack_guidance: StackGuidance::on_the_pad(zero),
      ship_guidance: ShipGuidance::at_separation(),
      stack_summary: FlightSummary::new(),
      ship_summary: FlightSummary::new(),
      stack_monitor: LegMonitor::new(&vehicles.stack, STRUCTURAL_COORDINATES),
      ship_monitor: LegMonitor::new(&vehicles.ship, STRUCTURAL_COORDINATES),
      events: AscentEvents::none(),
      at_staging: StructuralSnapshot::none(),
      ship_start_propellant: zero,
      insertion: None,
    }
  }

  /// Control periods flown so far by both vehicles.
  pub fn control_periods(&self) -> u32
  {
    match self.stage
    {
      AscentStage::ShipAscent | AscentStage::Ended =>
        self.ship.control_periods,
      _ => self.stack.control_periods,
    }
  }
}

// ---------------------------------------------------------------------------
// The flight.
// ---------------------------------------------------------------------------

/// Whether the booster's outer engines are due to stop: either propellant is
/// down to what the booster keeps, Eq. (5.3).
fn booster_cutoff_is_due<T: RealField>(
  vehicles: &AscentVehicles<T>,
  state: &VehicleState<T, STACK_COORDINATES>) -> bool
{
  let upper = &vehicles.stack.tanks[stack_tanks::BOOSTER_METHANE];
  let methane = state.propellant[stack_tanks::BOOSTER_METHANE]
    - upper.least_mass() + state.propellant[stack_tanks::BOOSTER_TUBE];
  state.propellant[stack_tanks::BOOSTER_OXYGEN] <= vehicles.booster_reserve[0]
    || methane <= vehicles.booster_reserve[1]
}

/// The state of the ship at the moment it lets go of the booster, its engines
/// started `ship_start_lead` earlier: Eqs. (6.2) and (6.3). Host only.
///
/// The ship keeps the linear and angular momentum that its particles had in
/// the stack. Returns the state and the propellant in kg that the start used.
pub fn separate_ship<T: RealField>(
  mission: &EarthAscent<T>,
  vehicles: &AscentVehicles<T>,
  stack: &VehicleState<T, STACK_COORDINATES>)
  -> Result<(VehicleState<T, STAGE_COORDINATES>, T), FlexibleBodyError>
{
  let zero = T::zero();
  let one = T::one();
  let dispersions = &mission.ship_dispersions;
  let (whole, ship) = (&vehicles.stack, &vehicles.ship);
  let tanks = [
    (stack_tanks::SHIP_OXYGEN, ship_tank_indices::OXYGEN),
    (stack_tanks::SHIP_METHANE, ship_tank_indices::METHANE)];

  let dry = |mass: T| dispersions.dry_mass * mass;
  let mut before: Vec<MassParticle<T, STACK_COORDINATES>> =
    vehicles.ship_in_stack.iter().chain(&vehicles.headers_in_stack)
      .map(|&index| {
        let particle = &whole.structure[index];
        MassParticle { mass: dry(particle.mass), ..*particle }
      })
      .collect();
  let mut after: Vec<MassParticle<T, STAGE_COORDINATES>> =
    ship.structure.iter().chain(&vehicles.headers_in_ship).copied().collect();
  for (in_stack, in_ship) in tanks
  {
    before.extend(whole.tanks[in_stack].particles(stack.propellant[in_stack]));
    after.extend(ship.tanks[in_ship].particles(stack.propellant[in_stack]));
  }
  if before.len() != after.len()
  {
    return Err(FlexibleBodyError::ParticleCountMismatch);
  }
  // The same particles have the same mass: the two descriptions differ by
  // rounding, and `separated_state` compares exactly.
  for (after, before) in after.iter_mut().zip(&before)
  {
    after.mass = before.mass;
  }
  let motion = separated_state(&stack.motion, &before, &after)?;

  let mut state = VehicleState::new(stack.time, motion, ship.full_tanks());
  for (in_stack, in_ship) in tanks
  {
    state.propellant[in_ship] = stack.propellant[in_stack];
  }
  state.turbulence = stack.turbulence;
  state.turbulence_draws = stack.turbulence_draws;
  state.control_periods = stack.control_periods;

  // Eq. (6.3): chamber pressure and flow of an engine that was told to run
  // `lead` seconds ago and has followed with its lag since.
  let plan = &mission.configuration.plan;
  let lead = plan.ship_start_lead;
  let mut used = [zero; 2];
  for (index, installed) in ship.engines.iter().enumerate()
  {
    let failed_before = dispersions.engine_failures.iter().flatten()
      .any(|failure| failure.engine == index && failure.time <= stack.time);
    if failed_before
    {
      state.engine_is_lost[index] = true;
      continue;
    }
    let engine = &installed.engine;
    let lag = engine.throttle_time_constant;
    let rise = one - (-lead / lag).exponential();
    let commanded = commanded_chamber_pressure(engine, engine.maximum_throttle);
    state.chamber_pressure[index] = commanded * rise;
    let flow = engine_output(engine, dispersions.thrust * commanded, zero)
      .mass_flow / dispersions.specific_impulse;
    let burnt = flow * (lead - lag * rise);
    let fuel = burnt / (one + engine.mixture_ratio);
    used[0] = used[0] + (burnt - fuel);
    used[1] = used[1] + fuel;
  }
  for (k, (_, in_ship)) in tanks.iter().enumerate()
  {
    let least = ship.tanks[*in_ship].least_mass();
    state.propellant[*in_ship] =
      (state.propellant[*in_ship] - used[k]).maximum(least);
  }
  Ok((state, used[0] + used[1]))
}

/// The state that the ship's burn has ended in.
fn insertion_of<T: RealField>(
  mission: &EarthAscent<T>,
  vehicles: &AscentVehicles<T>,
  ship: &VehicleState<T, STAGE_COORDINATES>) -> Insertion<T>
{
  let vehicle = &vehicles.ship;
  let mass = mass_properties(
    vehicle, mission.ship_dispersions.dry_mass, &ship.propellant);
  let center = center_of_mass(
    &mass, &ship.motion, &rotation_matrix(&ship.motion.quaternion));
  let usable = |tank: usize| {
    ship.propellant[tank] - vehicle.tanks[tank].least_mass()
  };
  Insertion
  {
    time: ship.time,
    position: center.position,
    velocity: center.velocity,
    mass: mass.integrals.mass,
    usable_propellant: usable(ship_tank_indices::OXYGEN)
      + usable(ship_tank_indices::METHANE),
    elements: orbital_elements(
      mission.configuration.environment.planet.gravitational_parameter,
      &center.position, &center.velocity),
  }
}

/// Flies up to `maximum_periods` control periods of the mission and returns
/// why it stopped. Everything that lasts is in `flight`.
///
/// It does not take the stages apart: at [`AscentStatus::AtSeparation`] the
/// caller runs [`separate`], which allocates. [`fly_to_the_end`] does both.
pub fn advance<T, R>(
  mission: &EarthAscent<T>,
  vehicles: &AscentVehicles<T>,
  flight: &mut AscentFlight<T>,
  recorder: &mut R,
  maximum_periods: usize) -> AscentStatus
where
  T: RealField,
  R: FlightRecorder<T, STACK_COORDINATES> + FlightRecorder<T, STAGE_COORDINATES>,
{
  let configuration = &mission.configuration;
  let plan = &configuration.plan;
  let environment = &configuration.environment;
  let mut left = maximum_periods;
  loop
  {
    if let Some(outcome) = flight.outcome
    {
      return outcome;
    }
    let stage = flight.stage;
    if stage == AscentStage::Separation
    {
      return AscentStatus::AtSeparation;
    }
    if left == 0
    {
      return AscentStatus::Paused;
    }
    let flown_before = flight.control_periods();
    let status = match stage
    {
      AscentStage::OnThePad | AscentStage::StackAscent
        | AscentStage::HotStaging =>
      {
        let staging = stage == AscentStage::HotStaging;
        let design = flight.design;
        let feed = flight.feed;
        let separation_time = flight.events.booster_cutoff
          .map(|time| time + plan.staging_duration);
        let settings = mission.settings(
          design as usize, 0, feed, stage == AscentStage::OnThePad);
        let mut watched = Watched
        {
          monitor: &mut flight.stack_monitor, recorder: &mut *recorder,
        };
        fly_phase(
          &vehicles.stack, environment, &settings, &configuration.dispersions,
          &mut flight.stack,
          |navigation, state, memory: &mut StackGuidance<T>| stack_command(
            mission, &vehicles.stack, staging, navigation, state, memory),
          |_, state, memory| match stage
          {
            AscentStage::OnThePad => false,
            AscentStage::HotStaging =>
              separation_time.is_some_and(|time| state.time >= time),
            _ => memory.design != design
              || (feed == FeedSelection::Main
                && state.propellant[stack_tanks::BOOSTER_METHANE]
                  <= mission.feed_switch_mass)
              || booster_cutoff_is_due(vehicles, state),
          },
          &mut flight.stack_guidance, &mut watched,
          &mut flight.stack_summary,
          if stage == AscentStage::OnThePad { 1 } else { left })
      }
      AscentStage::ShipAscent =>
      {
        let settings = mission.settings(3, 1, FeedSelection::Main, false);
        let mut watched = Watched
        {
          monitor: &mut flight.ship_monitor, recorder: &mut *recorder,
        };
        fly_phase(
          &vehicles.ship, environment, &settings, &mission.ship_dispersions,
          &mut flight.ship,
          |navigation, state, memory: &mut ShipGuidance<T>| ship_command(
            mission, &vehicles.ship, navigation, state, memory),
          |_, state, memory| {
            // Over when no engine has pressure any more, after the cut-off
            // or with nothing left that could burn.
            let ship = &vehicles.ship;
            state.chamber_pressure.iter().all(|&p| p == T::zero())
              && (memory.cutoff_command_time.is_some()
                || (0..ship.engines.len()).all(|index| {
                  !state.engine_can_run(ship, FeedSelection::Main, index)
                }))
          },
          &mut flight.ship_guidance, &mut watched, &mut flight.ship_summary,
          left)
      }
      AscentStage::Separation | AscentStage::Ended => PhaseStatus::Ended,
    };
    let flown = (flight.control_periods() - flown_before) as usize;
    left = left.saturating_sub(flown);

    // What the laws noted.
    let guidance = &flight.stack_guidance;
    flight.events.roll = guidance.roll_times;
    flight.events.pitch_over = guidance.pitch_over_time;
    flight.events.gravity_turn = guidance.gravity_turn_time;

    match (stage, status)
    {
      (AscentStage::OnThePad, PhaseStatus::Paused) =>
      {
        // Eq. (3.2): the clamps hold while thrust is less than weight. The
        // sample is that of the start of the period just flown.
        let reading = flight.stack_monitor.last.axial_specific_force;
        if reading < mission.pad_gravity
        {
          let ground = ground_state::<T, STACK_COORDINATES>(
            &environment.planet, &configuration.site, flight.stack.time,
            configuration.pad_shield_azimuth);
          let motion = &mut flight.stack.motion;
          motion.position = ground.position;
          motion.velocity = ground.velocity;
          motion.quaternion = ground.quaternion;
          motion.angular_velocity = ground.angular_velocity;
        }
        else
        {
          flight.events.lift_off = Some(flight.stack_monitor.last.time);
          flight.stage = AscentStage::StackAscent;
        }
      }
      (AscentStage::StackAscent, PhaseStatus::Ended) =>
      {
        let now = flight.stack.time;
        let wanted = flight.stack_guidance.design;
        if booster_cutoff_is_due(vehicles, &flight.stack)
        {
          flight.events.booster_cutoff = Some(now);
          flight.stage = AscentStage::HotStaging;
        }
        else if flight.feed == FeedSelection::Main
          && flight.stack.propellant[stack_tanks::BOOSTER_METHANE]
            <= mission.feed_switch_mass
        {
          flight.events.feed_switch = Some(now);
          flight.feed = FeedSelection::Landing;
        }
        else if wanted != flight.design
        {
          let index =
            if wanted == StackDesign::Burnout { 1 } else { 0 };
          flight.events.design_handover[index] = Some(now);
          flight.design = wanted;
        }
      }
      (AscentStage::HotStaging, PhaseStatus::Ended) =>
      {
        flight.at_staging = flight.stack_monitor.last;
        flight.stage = AscentStage::Separation;
      }
      (AscentStage::ShipAscent, PhaseStatus::Ended) =>
      {
        let now = flight.ship.time;
        flight.events.ship_cutoff = flight.ship_guidance.cutoff_command_time;
        flight.events.insertion = Some(now);
        flight.insertion =
          Some(insertion_of(mission, vehicles, &flight.ship));
        flight.stage = AscentStage::Ended;
        flight.outcome = Some(
          if flight.ship_guidance.cutoff_command_time.is_some()
          {
            AscentStatus::CutOff
          }
          else
          {
            AscentStatus::PropellantExhausted
          });
      }
      (_, PhaseStatus::Paused) => {}
      (_, other) =>
      {
        flight.outcome = Some(AscentStatus::Stopped(other));
      }
    }
  }
}

/// Takes the stages apart when the flight waits for it. Host only.
pub fn separate<T: RealField>(
  mission: &EarthAscent<T>,
  vehicles: &AscentVehicles<T>,
  flight: &mut AscentFlight<T>)
{
  if flight.stage != AscentStage::Separation || flight.outcome.is_some()
  {
    return;
  }
  match separate_ship(mission, vehicles, &flight.stack)
  {
    Ok((ship, used)) =>
    {
      flight.ship = ship;
      flight.ship_start_propellant = used;
      flight.ship_guidance = ShipGuidance::at_separation();
      flight.events.separation = Some(flight.stack.time);
      flight.stage = AscentStage::ShipAscent;
    }
    Err(error) =>
    {
      flight.outcome = Some(AscentStatus::SeparationFailed(error));
    }
  }
}

/// The whole flight from where `flight` is, on the host.
pub fn fly_to_the_end<T, R>(
  mission: &EarthAscent<T>,
  vehicles: &AscentVehicles<T>,
  flight: &mut AscentFlight<T>,
  recorder: &mut R) -> AscentStatus
where
  T: RealField,
  R: FlightRecorder<T, STACK_COORDINATES> + FlightRecorder<T, STAGE_COORDINATES>,
{
  loop
  {
    match advance(mission, vehicles, flight, recorder, usize::MAX)
    {
      AscentStatus::AtSeparation => separate(mission, vehicles, flight),
      // A pause after usize::MAX periods does not happen; go on if it does.
      AscentStatus::Paused => {}
      status => return status,
    }
  }
}

/// Keeps where the commanded thrust pointed against the airspeed.
struct PitchRecord<'a, T: RealField>
{
  mission: &'a EarthAscent<T>,
  /// m/s and rad from the vertical, the speed increasing.
  knots: Vec<[T; 2]>,
}

impl<T: RealField> FlightRecorder<T, STACK_COORDINATES> for PitchRecord<'_, T>
{
  fn record(&mut self, sample: &FlightSample<T, STACK_COORDINATES>)
  {
    let navigation = &sample.navigation;
    let speed = norm(&navigation.air_relative_velocity);
    let fastest = self.knots.last()
      .map_or(self.mission.program.pitch_over_speed, |knot| knot[0]);
    if self.knots.is_empty() && speed < fastest
      || !self.knots.is_empty() && speed <= fastest
    {
      return;
    }
    let planet = &self.mission.configuration.environment.planet;
    let [east, north, up] =
      east_north_up(&geodetic_position(planet, &navigation.position));
    let azimuth = self.mission.program.downrange_azimuth;
    let downrange =
      add_scaled(&scale(&north, azimuth.cosine()), azimuth.sine(), &east);
    let nose = matrix_vector_product(
      &rotation_matrix(&sample.command.attitude.quaternion),
      &[T::one(), T::zero(), T::zero()]);
    self.knots.push(
      [speed, dot(&nose, &downrange).arctangent_2(dot(&nose, &up))]);
  }
}

impl<T: RealField> FlightRecorder<T, STAGE_COORDINATES> for PitchRecord<'_, T>
{
  fn record(&mut self, _: &FlightSample<T, STAGE_COORDINATES>) {}
}

/// The points of a curve that a table of `capacity` knots should keep: the
/// ends, and then again and again the point that the table so far misses by
/// most. `points` are `[x, y]` with x increasing. Indices in ascending order.
pub fn knots_of_a_curve<T: RealField>(
  points: &[[T; 2]],
  capacity: usize) -> Vec<usize>
{
  let count = points.len();
  if count <= 2 || capacity <= 2
  {
    return (0..count.min(capacity.max(1))).map(|k| k * (count - 1).max(1)
      / (count.min(capacity.max(1)) - 1).max(1)).collect();
  }
  let mut kept = vec![0, count - 1];
  while kept.len() < capacity.min(count)
  {
    let mut worst = (T::zero(), None);
    for pair in kept.windows(2)
    {
      let (a, b) = (points[pair[0]], points[pair[1]]);
      for index in pair[0] + 1..pair[1]
      {
        let [x, y] = points[index];
        let line = a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]);
        let miss = (y - line).absolute_value();
        if miss > worst.0
        {
          worst = (miss, Some(index));
        }
      }
    }
    let Some(index) = worst.1 else { break };
    let place = kept.partition_point(|&k| k < index);
    kept.insert(place, index);
  }
  kept
}

/// The pitch table that repeats the gravity turn of `configuration` in still
/// air: the angle of the commanded thrust from the vertical against the
/// airspeed, from the pitch-over speed to the cut-off of the booster. Host
/// only: it flies the stack once, without wind, dispersions or failures.
///
/// A gravity turn steers along the velocity relative to the air and so lets
/// every wind bend its path: a head wind at the kick flattens the whole
/// ascent. A table holds the attitude, and the load-angle limit of
/// [`limited_to_load_angle`] holds the load. Note, section 4.2.
pub fn pitch_table_of_gravity_turn<T: RealField>(
  vehicles: &AscentVehicles<T>,
  configuration: &EarthAscentConfiguration<T>)
  -> Result<PitchProgram<T>, EarthAscentError>
{
  if !matches!(configuration.plan.pitch, PitchProgram::GravityTurn { .. })
  {
    return Err(EarthAscentError::OutOfRange("pitch"));
  }
  let environment = &configuration.environment;
  let calm = EarthAscentConfiguration
  {
    environment:
      FlightEnvironment::calm(environment.planet, environment.atmosphere),
    dispersions: FlightDispersions::none(),
    ship_engine_failures: [None; ENGINE_FAILURE_CAPACITY],
    ..*configuration
  };
  let mission = EarthAscent::new(vehicles, &calm)?;
  let mut flight = AscentFlight::on_the_pad(&mission, vehicles);
  let mut record = PitchRecord { mission: &mission, knots: Vec::new() };
  while flight.stage == AscentStage::OnThePad
    || flight.stage == AscentStage::StackAscent
  {
    if let AscentStatus::Stopped(_) =
      advance(&mission, vehicles, &mut flight, &mut record, 1)
    {
      return Err(EarthAscentError::NoReferenceFlight);
    }
  }
  let knots = &record.knots;
  let kept = knots_of_a_curve(knots, PITCH_TABLE_CAPACITY);
  let speeds: Vec<T> = kept.iter().map(|&index| knots[index][0]).collect();
  let angles: Vec<T> = kept.iter()
    .map(|&index| knots[index][1].maximum(T::zero())).collect();
  FixedTable::new(&speeds, &angles)
    .map(PitchProgram::Table)
    .map_err(|_| EarthAscentError::NoReferenceFlight)
}

/// Whether a flight ended with a vehicle that ran away.
pub fn flight_ran_away(status: AscentStatus) -> bool
{
  match status
  {
    AscentStatus::Stopped(phase) => ran_away(phase),
    AscentStatus::SeparationFailed(_) => true,
    _ => false,
  }
}

// ---------------------------------------------------------------------------
// The worked example: Starship version 3 from Starbase.
// ---------------------------------------------------------------------------

/// The plan of the worked example. Sources and reasons: note, section 12.
pub fn starship_plan<T: RealField>() -> AscentPlan<T>
{
  let f = T::from_f64;
  let degrees = |angle: f64| f(angle.to_radians());
  AscentPlan
  {
    // The designs of `StarshipConfiguration.md`, section 10.4, are made for it.
    control_period: f(0.02),
    // Choices: above what the roll and the pitch-over ask for, below what the
    // gimbals give.
    largest_angular_velocity: [f(0.2), f(0.1), f(0.1)],
    largest_angular_acceleration: [f(0.1), f(0.05), f(0.05)],
    designs: [
      ControlData::stack_at_lift_off(),
      ControlData::stack_at_greatest_dynamic_pressure(),
      ControlData::stack_at_burnout(),
      ControlData::ship_in_ascent()],
    // Choice, section 6.1 of the note.
    handover_dynamic_pressure: [f(20.0e3), f(8.0e3)],
    // ASSUMPTION: the height of a launch tower; none is in the data.
    roll_start_height: f(150.0),
    // Choices.
    roll_rate: degrees(5.0),
    roll_acceleration: degrees(2.0),
    pitch_over_speed: f(80.0),
    // Choice: of the kicks tried, the one that leaves the ship the most
    // propellant. Note, section 12.
    pitch: PitchProgram::GravityTurn { kick_angle: degrees(10.0) },
    largest_turn_rate: degrees(1.0),
    // ESTIMATE: the greatest dynamic pressure computed from the webcast of a
    // flight that flew, Flight 16; the allowable is not public.
    largest_dynamic_pressure: f(40.0e3),
    dynamic_pressure_fade: f(10.0e3),
    // ESTIMATE: the greatest accelerations seen in the webcasts, 25 and 37
    // m/s^2 give or take 2. The allowable is not public.
    largest_acceleration: [f(25.0), f(37.0)],
    throttle_fade: f(0.05),
    // ESTIMATE: 3000 lbf/ft^2 degrees, the size that launch vehicles are
    // built for; none is public for this one.
    largest_load_angle: f(2500.0),
    // Humble, section 2.6.3: beyond some ten degrees the product is no
    // measure of the load.
    largest_angle_of_attack: degrees(10.0),
    // Choice: half thrust, a little above the least the engines can do.
    staging_throttle: f(0.5),
    // The published timelines of Flights 13 to 16 have 2 to 3 s.
    staging_duration: f(2.0),
    // Choice: five time constants of the engines.
    ship_start_lead: f(1.0),
    // As in the tests of the insertion law.
    insertion_turn_rate: degrees(2.0),
    freeze_time: f(10.0),
    first_iterations: 24,
    iterations: 2,
    guidance_periods: 25,
    latest_time: [f(400.0), f(1500.0)],
  }
}

/// The configuration of the worked example in a given environment: from Pad 2
/// of Starbase into 200 km by 270 km at 30.5 degrees, heading south of east.
pub fn starbase_configuration<T: RealField>(
  environment: FlightEnvironment<T>) -> EarthAscentConfiguration<T>
{
  let f = T::from_f64;
  let degrees = |angle: f64| f(angle.to_radians());
  EarthAscentConfiguration
  {
    environment,
    // Reported, 20 m either way; the altitude of O is an ASSUMPTION.
    site: GeodeticPosition
    {
      latitude: degrees(25.9967),
      longitude: degrees(-97.1581),
      altitude: f(25.0),
    },
    // ASSUMPTION: no source says which way the shield faces on the pad.
    pad_shield_azimuth: degrees(90.0),
    target: TargetOrbit
    {
      periapsis_altitude: f(200.0e3),
      apoapsis_altitude: f(270.0e3),
      inclination: degrees(30.5),
      southward: true,
    },
    plan: starship_plan(),
    dispersions: FlightDispersions::none(),
    ship_engine_failures: [None; ENGINE_FAILURE_CAPACITY],
  }
}

/// Roughness length of the ground around the pad, m. ESTIMATE: sand and tidal
/// flats, the upper end of NASA's range for sand (NASA/TM-2008-215633, Table
/// 2-21).
pub const PAD_ROUGHNESS_LENGTH: f64 = 1.0e-3;

/// The air of a windy day: NASA's envelope of the wind over Kennedy Space
/// Center at a percentile, blowing from `direction` (rad, clockwise from
/// north), joined to the ground wind of the greatest peak allowed for launch,
/// and turbulence of a severity if one is given.
///
/// ASSUMPTION: no wind statistics of Starbase are in this library; those of
/// the other coast of the Gulf stand in for them.
pub fn windy_environment<T: RealField>(
  planet: Planet<T>,
  atmosphere: PlanetaryAtmosphere<T>,
  percentile: WindPercentile,
  direction: T,
  severity: Option<TurbulenceSeverity>) -> Result<FlightEnvironment<T>, WindError>
{
  let ground_altitude = T::zero();
  let wind = kennedy_launch_wind(percentile, direction, ground_altitude)?;
  let turbulence = match severity
  {
    Some(severity) =>
    {
      let height = T::from_f64(REFERENCE_WIND_HEIGHT);
      let mean = KennedySurfaceWind::new(T::from_f64(KENNEDY_LAUNCH_PEAK_WIND))?
        .mean_speed(height);
      let layer = LogarithmicSurfaceLayer::new(
        mean, height, T::from_f64(PAD_ROUGHNESS_LENGTH))?;
      Some(TurbulenceModel::Earth(
        EarthTurbulence::new(severity, layer.friction_velocity())?))
    }
    None => None,
  };
  Ok(FlightEnvironment
  {
    planet,
    atmosphere,
    wind: Some(wind),
    gust: None,
    turbulence,
    ground_altitude,
  })
}

/// One standard deviation of what the dispersed flights of the worked example
/// draw. Every number is an ESTIMATE of the size that launch vehicles are
/// analysed with; none is a datum of this vehicle. Note, section 11.
pub fn starship_dispersion_spread<T: RealField>() -> DispersionSpread<T>
{
  let f = T::from_f64;
  DispersionSpread
  {
    density: f(0.03),
    wind: f(0.2),
    thrust: f(0.01),
    specific_impulse: f(0.003),
    dry_mass: f(0.01),
    aerodynamic_force: f(0.1),
    crossflow_drag: f(0.2),
    navigation_position: f(10.0),
    navigation_velocity: f(0.1),
    navigation_attitude: f(1.0e-3),
    navigation_rate: f(1.0e-5),
    truncation: f(3.0),
  }
}

#[cfg(test)]
mod tests;
