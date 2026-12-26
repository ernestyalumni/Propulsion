//! The ship alone from the surface of Mars into a low orbit, and the velocity
//! it has left there for the injection toward the Earth.
//!
//! A scenario adds no physics. It is a state at the instant the ship leaves the
//! ground, three calls of `fly_phase` with their laws and end conditions, and
//! the sums that show what the flight did:
//!
//! ```text
//!   pad        engines start; hold until thrust exceeds weight (closed form)
//!   ascent     vertical rise, pitch-over, gravity turn      atmospheric_ascent
//!   insertion  linear tangent law to the orbit              orbit_insertion
//!   tail-off   engines off, thrust decays, attitude held
//! ```
//!
//! Everything that lasts is plain data: a flight stops after any number of
//! control periods and goes on with the same bits.
//!
//! Derivation: `documents/derivations/MarsAscentFlight.md`; equation numbers
//! here are its own. C++ twin: `Cosmos/Source/Flight/Scenarios/MarsAscent.h`.

use cosmos_aerodynamics::stagnation_heating::{
  StagnationPoint, CARBON_DIOXIDE_HEATING_COEFFICIENT,
};
use cosmos_atmosphere::mars::{
  altitude_above_level_ellipsoid, insight_design_wind, reference_atmosphere,
};
use cosmos_atmosphere::planet::{
  east_north_up, geodetic_position, gravitational_acceleration,
  gravitational_potential, position_from_geodetic, surface_frame_velocity,
  GeodeticPosition, Planet,
};
use cosmos_dynamics::attitude_control::{AttitudeCommand, ENGINE_CAPACITY};
use cosmos_dynamics::flexible_body::{
  accelerations, FlexibleState, InternalFlow,
};
use cosmos_dynamics::gimbal::GimbalState;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add_scaled, conjugate, cross, dot, hamilton_product, matrix_vector_product,
  norm, norm_squared, rotation_matrix, scale, subtract,
  transpose_vector_product, zero_vector, Quaternion, Vector3,
};
use cosmos_numerical::random::RandomStream;
use cosmos_propulsion::liquid_engine::flight_engine::{
  commanded_chamber_pressure, engine_output,
};

use crate::guidance::ascent::{
  atmospheric_ascent, attitude_along, launch_azimuths, orbit_insertion,
  AscentGuidanceError, AscentMemory, AscentPhase, AscentProgram,
  InsertionMemory, InsertionPhase, InsertionSettings, InsertionTarget,
  LoadLimits, PitchProgram,
};
use crate::guidance::attitude_reference::attitude_from_nose;
use crate::guidance::navigation_state::NavigationState;
use crate::simulation::effectors::{chamber_pressure_after, effectors_now};
use crate::simulation::loads::{
  center_of_mass, vehicle_loads, NoLoadItems, StepConditions,
};
use crate::simulation::{
  fly_phase, mass_properties, AttitudeController, EffectorSettings,
  EngineFailure, FeedSelection, FlightCommand, FlightDispersions,
  FlightEnvironment, FlightRecorder, FlightSample, FlightSummary,
  FlightVehicle, NavigationErrors, Peak, PhaseSettings, PhaseStatus,
  VehicleState, ENGINE_FAILURE_CAPACITY, SURFACE_CAPACITY, TANK_CAPACITY,
};
use crate::starship::data::{
  BoosterData, ControlData, MaterialData, ShipData, UnpublishedData,
};
use crate::starship::linear_stability::{
  attitude_controller, highest_angular_frequency,
};
use crate::starship::vehicle::{ShapedVehicle, Starship, STAGE_COORDINATES};
use crate::starship::StarshipError;

// ---------------------------------------------------------------------------
// Constants. Each is in the note, section 15, with its source.
// ---------------------------------------------------------------------------

/// GM of the Sun, m^3/s^2. JPL, "Astrodynamic Parameters", from DE440.
pub const SUN_GRAVITATIONAL_PARAMETER: f64 = 1.327_124_400_412_794_19e20;
/// The astronomical unit, m. IAU 2012 Resolution B2, exact.
pub const ASTRONOMICAL_UNIT: f64 = 149_597_870_700.0;
/// Semi-major axis of the orbit of the Earth-Moon barycentre, au. JPL,
/// "Approximate Positions of the Planets", Table 1.
pub const EARTH_ORBIT_SEMI_MAJOR_AXIS: f64 = 1.000_002_61;
/// Semi-major axis of the orbit of Mars, au. Same table.
pub const MARS_ORBIT_SEMI_MAJOR_AXIS: f64 = 1.523_710_34;

/// The search for the instant of release looks this many of the longest
/// throttle time constants ahead: `exp(-40)` is below the rounding of 1.
pub const PAD_SEARCH_TIME_CONSTANTS: f64 = 40.0;
/// Halvings of that interval: the release is found to its rounding.
pub const PAD_BISECTIONS: usize = 64;
/// Newton steps for the shape of the standing ship. The equations are linear
/// in the shape but for terms of second order, so the second step only
/// confirms the first.
pub const STATIC_SHAPE_PASSES: usize = 2;
/// The change of a coordinate from which the second pass takes its
/// differences, relative to the largest coordinate.
pub const STATIC_SHAPE_DIFFERENCE: f64 = 1.0e-4;
/// The greatest product of the integration step and the highest free frequency
/// of the vehicle. The classical Runge-Kutta method is stable to 2.83; the rest
/// is for a structure 7 % lighter than its estimate.
pub const LARGEST_STEP_FREQUENCY_PRODUCT: f64 = 2.6;
/// The channel of the random numbers of a dispersed flight: "MARS" in ASCII.
pub const DISPERSION_CHANNEL: u32 = 0x4D41_5253;

/// Largest dynamic pressure the ship has flown through on the Earth, Pa:
/// 40.2 kPa on Flight 16, computed from the webcast with the standard
/// atmosphere. Mars never comes near it.
pub const FLOWN_DYNAMIC_PRESSURE: f64 = 40.0e3;
/// Largest sensed acceleration of the ship in ascent that the webcasts show,
/// m/s^2 (36 to 38 from the slope of the speed; 35 read by DLR). The user's
/// guide of 2020 allows a payload 6 g.
pub const FLOWN_ACCELERATION: f64 = 35.0;
/// Candidate landing site AP-1 in Arcadia Planitia: latitude and east
/// longitude in degrees, elevation above the areoid in m. Golombek et al.,
/// LPSC 2021, with an author from SpaceX.
pub const ARCADIA_PLANITIA_SITE: [f64; 3] = [39.8, 202.1, -3.9e3];
/// Radius of curvature of the nose tip, m. ESTIMATE: no drawing is public.
/// The heat flux goes with its inverse square root.
pub const NOSE_RADIUS_ESTIMATE: f64 = 1.0;
/// Emissivity of the tiles on the nose. ESTIMATE.
pub const NOSE_EMISSIVITY_ESTIMATE: f64 = 0.85;

// ---------------------------------------------------------------------------
// Closed forms of the orbit and of the way home.
// ---------------------------------------------------------------------------

/// The speed in m/s, far from the planet, of a vehicle that leaves a planet on
/// a circular orbit of radius `departure_radius` about the Sun for another of
/// radius `arrival_radius`, both in m, along Hohmann's ellipse. Wie Eqs.
/// (4.59), (4.69). `sun_parameter` in m^3/s^2.
pub fn hohmann_excess_speed<T: RealField>(
  sun_parameter: T,
  departure_radius: T,
  arrival_radius: T) -> T
{
  let two = T::from_f64(2.0);
  let circular = (sun_parameter / departure_radius).square_root();
  let transfer = (two * sun_parameter / departure_radius
    - two * sun_parameter / (departure_radius + arrival_radius)).square_root();
  (transfer - circular).absolute_value()
}

/// The excess speed of the Hohmann transfer from Mars to the Earth, m/s, with
/// both orbits circular at their semi-major axes: 2,649 m/s.
pub fn mars_to_earth_excess_speed<T: RealField>() -> T
{
  let unit = T::from_f64(ASTRONOMICAL_UNIT);
  hohmann_excess_speed(
    T::from_f64(SUN_GRAVITATIONAL_PARAMETER),
    T::from_f64(MARS_ORBIT_SEMI_MAJOR_AXIS) * unit,
    T::from_f64(EARTH_ORBIT_SEMI_MAJOR_AXIS) * unit)
}

/// The velocity change in m/s at the periapsis of an orbit, radius in m and
/// speed in m/s there, that leaves the planet with `excess_speed` in m/s.
/// Wie Eq. (4.64) with the speed of the orbit in place of the circular one.
pub fn injection_velocity_change<T: RealField>(
  gravitational_parameter: T,
  periapsis_radius: T,
  periapsis_speed: T,
  excess_speed: T) -> T
{
  let two = T::from_f64(2.0);
  (excess_speed * excess_speed
    + two * gravitational_parameter / periapsis_radius).square_root()
    - periapsis_speed
}

/// The velocity in m/s that `propellant` kg give a vehicle of `mass` kg, that
/// propellant included, at an exhaust velocity in m/s. Sutton Eq. (4-6).
pub fn ideal_velocity_change<T: RealField>(
  exhaust_velocity: T,
  mass: T,
  propellant: T) -> T
{
  exhaust_velocity * (mass / (mass - propellant)).natural_logarithm()
}

/// The payload in kg with which `propellant` kg give `velocity_change` m/s to
/// a vehicle that weighs `inert_mass` kg without payload and without that
/// propellant: Sutton Eq. (4-6) solved for the payload. Negative if the
/// vehicle cannot do it empty.
pub fn payload_for_velocity_change<T: RealField>(
  exhaust_velocity: T,
  velocity_change: T,
  propellant: T,
  inert_mass: T) -> T
{
  propellant
    / ((velocity_change / exhaust_velocity).exponential() - T::one())
    - inert_mass
}

/// The orbit that a position and a velocity belong to, without J2.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitReached<T: RealField>
{
  /// m, from the centre.
  pub radius: T,
  /// m/s, inertial.
  pub speed: T,
  /// rad, of the velocity above the horizontal.
  pub flight_path_angle: T,
  /// rad.
  pub inclination: T,
  /// J/kg, `v^2/2 - mu/r`.
  pub specific_energy: T,
  /// m. Negative on a hyperbola.
  pub semi_major_axis: T,
  pub eccentricity: T,
  /// m.
  pub periapsis_radius: T,
  /// m. Infinite when the orbit is not closed.
  pub apoapsis_radius: T,
  /// m/s, at the periapsis.
  pub periapsis_speed: T,
  /// Direction of the angular momentum, a unit vector.
  pub normal: Vector3<T>,
}

/// The osculating orbit of a state. A private helper: it moves to
/// `scenarios::mission` when that file exists. Wie Eqs. (3.8), (3.13), (3.18)
/// and (3.39).
fn orbit_from_state<T: RealField>(
  gravitational_parameter: T,
  position: &Vector3<T>,
  velocity: &Vector3<T>) -> OrbitReached<T>
{
  let one = T::one();
  let two = T::from_f64(2.0);
  let mu = gravitational_parameter;
  let radius = norm(position);
  let speed = norm(velocity);
  let momentum = cross(position, velocity);
  let momentum_size = norm(&momentum);
  let specific_energy = speed * speed / two - mu / radius;
  let vector = subtract(
    &scale(&cross(velocity, &momentum), one / mu),
    &scale(position, one / radius));
  let eccentricity = norm(&vector);
  let semi_major_axis = -mu / (two * specific_energy);
  let parameter = momentum_size * momentum_size / mu;
  let periapsis_radius = parameter / (one + eccentricity);
  let apoapsis_radius = if eccentricity < one
  {
    parameter / (one - eccentricity)
  }
  else
  {
    T::from_f64(f64::INFINITY)
  };
  OrbitReached
  {
    radius,
    speed,
    flight_path_angle:
      (dot(position, velocity) / (radius * speed)).arcsine(),
    inclination: (momentum[2] / momentum_size).arccosine(),
    specific_energy,
    semi_major_axis,
    eccentricity,
    periapsis_radius,
    apoapsis_radius,
    periapsis_speed: momentum_size / periapsis_radius,
    normal: scale(&momentum, one / momentum_size),
  }
}

// ---------------------------------------------------------------------------
// What a mission is given.
// ---------------------------------------------------------------------------

/// Why a mission cannot be planned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MarsAscentError
{
  /// The named input must be finite and positive.
  NotPositive(&'static str),
  /// The named input must be finite and lie in the range its documentation
  /// gives.
  OutOfRange(&'static str),
  /// No orbit of this inclination passes over the site.
  NoLaunchAzimuth,
  /// With every engine at full throttle the ship stays on the ground.
  ThrustBelowWeight,
  /// The integration step times the highest frequency of the vehicle, above
  /// `LARGEST_STEP_FREQUENCY_PRODUCT`.
  StepTooLong(f64),
  /// A tank holds less than its first knot or more than its last, the factors
  /// of the dispersions are out of their domain, or a filter was made for
  /// another control period.
  InvalidPhaseSettings,
  Guidance(AscentGuidanceError),
  Starship(StarshipError),
}

fn positive<T: RealField>(
  value: T,
  name: &'static str) -> Result<T, MarsAscentError>
{
  if value > T::zero() && value.is_finite()
  {
    Ok(value)
  }
  else
  {
    Err(MarsAscentError::NotPositive(name))
  }
}

/// Where the ship stands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaunchSite<T: RealField>
{
  /// Latitude and east longitude in rad, altitude of the ground in m, on the
  /// level ellipsoid of the planet.
  pub ground: GeodeticPosition<T>,
  /// Height of the body origin O, the gimbal plane, over the ground, m.
  pub origin_height: T,
}

/// The plane of the orbit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OrbitPlane<T: RealField>
{
  /// The plane through the site whose inclination is the geocentric latitude
  /// of the site: the least there is, and the launch goes due east.
  DueEast,
  /// An inclination in rad, reached on the northward azimuth or on the
  /// southward one.
  Inclined { inclination: T, southward: bool },
}

/// The orbit the ascent ends in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParkingOrbit<T: RealField>
{
  /// Of the apsis at which the burn ends, m above the equatorial radius.
  pub insertion_altitude: T,
  /// Of the other apsis, m above the equatorial radius. Equal altitudes make a
  /// circle.
  pub opposite_altitude: T,
  pub plane: OrbitPlane<T>,
}

/// How the ascent through the air is shaped. The shape is an input: the note,
/// section 5, says how these were chosen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AscentShape<T: RealField>
{
  /// m/s relative to the air at which the vertical rise ends.
  pub pitch_over_speed: T,
  /// rad from the vertical.
  pub kick_angle: T,
  /// rad/s, of the commanded direction in the air.
  pub largest_turn_rate: T,
  /// m above the site at which the insertion takes over.
  pub handover_altitude: T,
}

/// Limits that the throttle holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AscentLimits<T: RealField>
{
  /// m/s^2, of thrust over mass.
  pub largest_acceleration: T,
  /// Pa.
  pub largest_dynamic_pressure: T,
  /// Pa below the limit where the throttle begins to fall.
  pub dynamic_pressure_fade: T,
  /// Width of the smooth minimum of the two throttle limits.
  pub throttle_fade: T,
}

/// When a flight counts as a success. Stated before the flights are flown.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SuccessCriteria<T: RealField>
{
  /// m, of the radius at the end against the target.
  pub radius_tolerance: T,
  /// m/s, of the inertial speed.
  pub speed_tolerance: T,
  /// rad, of the flight-path angle.
  pub flight_path_tolerance: T,
  /// rad, between the plane reached and the plane wanted.
  pub plane_tolerance: T,
  /// m above the equatorial radius: the osculating periapsis must clear it.
  pub least_periapsis_altitude: T,
  /// m/s that must be left beyond the injection.
  pub least_velocity_margin: T,
}

/// Everything one flight is given. Plain data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarsAscentConfiguration<T: RealField>
{
  /// The planet with its level ellipsoid, the air and the wind.
  pub environment: FlightEnvironment<T>,
  pub site: LaunchSite<T>,
  pub orbit: ParkingOrbit<T>,
  pub shape: AscentShape<T>,
  pub limits: AscentLimits<T>,
  /// Its largest acceleration is replaced by that of `limits`.
  pub insertion: InsertionSettings<T>,
  /// Control periods between two solutions of the insertion, at least one.
  /// Between them the stored steering is carried on. Once the steering is
  /// frozen the cut-off time is solved every period.
  pub solution_periods: u32,
  /// s.
  pub control_period: T,
  pub steps_per_period: usize,
  pub controller: AttitudeController<T>,
  /// kg per tank when the engines start.
  pub propellant: [T; TANK_CAPACITY],
  pub dispersions: FlightDispersions<T>,
  /// Mission time in s at which the flight is given up.
  pub latest_time: T,
  /// m/s, far from Mars, on the way to the Earth.
  pub excess_speed: T,
  pub criteria: SuccessCriteria<T>,
}

// ---------------------------------------------------------------------------
// The pad.
// ---------------------------------------------------------------------------

/// The ship at the instant its thrust equals its weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PadRelease<T: RealField>
{
  /// s after the engines were started.
  pub time: T,
  /// Pa, per engine, without the thrust factor.
  pub chamber_pressure: [T; ENGINE_CAPACITY],
  /// kg per tank.
  pub propellant: [T; TANK_CAPACITY],
  /// N, of all engines along the axis.
  pub thrust: T,
  /// kg.
  pub mass: T,
  /// m/s^2, of gravity less the centrifugal acceleration, along the vertical.
  pub gravity: T,
}

/// The inertial position of O on the pad, m, at a time in s after the planet
/// frame and the inertial frame coincided.
fn pad_position<T: RealField>(
  configuration: &MarsAscentConfiguration<T>,
  time: T) -> (GeodeticPosition<T>, Vector3<T>)
{
  let planet = &configuration.environment.planet;
  let site = &configuration.site;
  let geodetic = GeodeticPosition
  {
    latitude: site.ground.latitude,
    longitude: site.ground.longitude + planet.rotation_rate * time,
    altitude: site.ground.altitude + site.origin_height,
  };
  (geodetic, position_from_geodetic(planet, &geodetic))
}

/// The motion of the ship standing on the pad at a time in s: at rest on the
/// ground, nose up, heat shield toward `downrange`.
fn pad_motion<T: RealField, const N: usize>(
  configuration: &MarsAscentConfiguration<T>,
  time: T,
  downrange_azimuth: T) -> FlexibleState<T, N>
{
  let planet = &configuration.environment.planet;
  let (geodetic, position) = pad_position(configuration, time);
  let [east, north, up] = east_north_up(&geodetic);
  let downrange = add_scaled(
    &scale(&north, downrange_azimuth.cosine()), downrange_azimuth.sine(),
    &east);
  let quaternion = attitude_from_nose(&up, &downrange);
  let spin = [T::zero(), T::zero(), planet.rotation_rate];
  FlexibleState::rigid(
    position, surface_frame_velocity(planet, &position), quaternion,
    transpose_vector_product(&rotation_matrix(&quaternion), &spin))
}

/// Thrust less weight in N at a time in s after the engines were started, all
/// at full throttle, and the state of engines and tanks then. Note, section 3.
fn pad_state<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  configuration: &MarsAscentConfiguration<T>,
  time: T) -> (T, PadRelease<T>)
{
  let zero = T::zero();
  let one = T::one();
  let planet = &configuration.environment.planet;
  let dispersions = &configuration.dispersions;
  let (geodetic, _) = pad_position(configuration, time);
  let ambient = configuration.environment.atmosphere
    .state_at_altitude(geodetic.altitude).pressure * dispersions.density;

  let mut release = PadRelease
  {
    time,
    chamber_pressure: [zero; ENGINE_CAPACITY],
    propellant: configuration.propellant,
    thrust: zero,
    mass: zero,
    gravity: zero,
  };
  for (i, installed) in vehicle.engines.iter().enumerate()
  {
    let engine = &installed.engine;
    let lag = engine.throttle_time_constant;
    let commanded =
      commanded_chamber_pressure(engine, engine.maximum_throttle);
    let pressure = chamber_pressure_after(zero, commanded, lag, time);
    release.chamber_pressure[i] = pressure;
    release.thrust = release.thrust
      + engine_output(engine, dispersions.thrust * pressure, ambient).thrust;
    // The integral of the choked flow of (3.2) over the hold.
    let rate = dispersions.thrust * commanded * engine.throat_area
      / engine.characteristic_velocity / dispersions.specific_impulse;
    let used = rate * (time - lag * (one - (-time / lag).exponential()));
    let fuel = used / (one + engine.mixture_ratio);
    let tanks = installed.main_feed;
    release.propellant[tanks.oxidizer_tank] =
      release.propellant[tanks.oxidizer_tank] - (used - fuel);
    release.propellant[tanks.fuel_tank] =
      release.propellant[tanks.fuel_tank] - fuel;
  }

  let motion = pad_motion::<T, N>(configuration, time, zero);
  let mass =
    mass_properties(vehicle, dispersions.dry_mass, &release.propellant);
  let rotation = rotation_matrix(&motion.quaternion);
  let center = center_of_mass(&mass, &motion, &rotation);
  let [_, _, up] = east_north_up(&geodetic);
  let apparent = subtract(
    &gravitational_acceleration(planet, &center.position),
    &surface_frame_velocity(
      planet, &surface_frame_velocity(planet, &center.position)));
  release.mass = mass.integrals.mass;
  release.gravity = -dot(&apparent, &up);
  (release.thrust - release.mass * release.gravity, release)
}

/// The instant at which the thrust of all engines, started together at full
/// throttle, exceeds the weight, with the engines and tanks as they are then.
/// None if it never does. Note, section 3.
pub fn pad_release<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  configuration: &MarsAscentConfiguration<T>) -> Option<PadRelease<T>>
{
  let zero = T::zero();
  let half = T::from_f64(0.5);
  let longest = vehicle.engines.iter().fold(zero, |longest, installed| {
    longest.maximum(installed.engine.throttle_time_constant)
  });
  let mut early = zero;
  let mut late = T::from_f64(PAD_SEARCH_TIME_CONSTANTS) * longest;
  if !(pad_state(vehicle, configuration, late).0 > zero)
  {
    return None;
  }
  for _ in 0..PAD_BISECTIONS
  {
    let middle = half * (early + late);
    if pad_state(vehicle, configuration, middle).0 > zero
    {
      late = middle;
    }
    else
    {
      early = middle;
    }
  }
  Some(pad_state(vehicle, configuration, late).1)
}

// ---------------------------------------------------------------------------
// The mission: a configuration that was checked, with what follows from it.
// ---------------------------------------------------------------------------

/// A flight ready to leave the pad. Plain data; `plan_mars_ascent` makes it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarsAscentMission<T: RealField>
{
  pub configuration: MarsAscentConfiguration<T>,
  pub release: PadRelease<T>,
  pub program: AscentProgram<T>,
  pub target: InsertionTarget<T>,
  pub insertion: InsertionSettings<T>,
  pub settings: PhaseSettings<T>,
  /// The same with the engines left out of the attitude loop, so that they
  /// centre: for the tail-off, when their thrust is going.
  pub tail_off_settings: PhaseSettings<T>,
  /// s by which the cut-off command leads the cut-off time of the guidance:
  /// the thrust that is left after the command has the impulse of this much
  /// more burning. Equation (6.3).
  pub cutoff_lead: T,
}

/// Checks a configuration against a vehicle and works out the release from
/// the pad, the launch plane and the target of the insertion.
pub fn plan_mars_ascent<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  configuration: &MarsAscentConfiguration<T>)
  -> Result<MarsAscentMission<T>, MarsAscentError>
{
  let zero = T::zero();
  let planet = &configuration.environment.planet;
  let site = &configuration.site;
  let right_angle = T::from_f64(0.5) * T::pi();
  if !(site.ground.latitude.absolute_value() <= right_angle)
    || !site.ground.longitude.is_finite() || !site.ground.altitude.is_finite()
  {
    return Err(MarsAscentError::OutOfRange("site"));
  }
  if !(site.origin_height >= zero && site.origin_height.is_finite())
  {
    return Err(MarsAscentError::OutOfRange("origin_height"));
  }
  let orbit = &configuration.orbit;
  positive(orbit.insertion_altitude, "insertion_altitude")?;
  positive(orbit.opposite_altitude, "opposite_altitude")?;
  let shape = &configuration.shape;
  positive(shape.handover_altitude, "handover_altitude")?;
  let insertion_radius = planet.equatorial_radius + orbit.insertion_altitude;
  let (_, start) = pad_position(configuration, zero);
  if !(norm(&start) + shape.handover_altitude < insertion_radius)
  {
    return Err(MarsAscentError::OutOfRange("handover_altitude"));
  }
  positive(configuration.excess_speed, "excess_speed")?;
  if configuration.solution_periods == 0
  {
    return Err(MarsAscentError::NotPositive("solution_periods"));
  }
  let criteria = &configuration.criteria;
  positive(criteria.radius_tolerance, "radius_tolerance")?;
  positive(criteria.speed_tolerance, "speed_tolerance")?;
  positive(criteria.flight_path_tolerance, "flight_path_tolerance")?;
  positive(criteria.plane_tolerance, "plane_tolerance")?;
  if !criteria.least_periapsis_altitude.is_finite()
    || !criteria.least_velocity_margin.is_finite()
  {
    return Err(MarsAscentError::OutOfRange("criteria"));
  }

  let settings = PhaseSettings
  {
    control_period: configuration.control_period,
    steps_per_period: configuration.steps_per_period,
    controller: configuration.controller,
    effectors: EffectorSettings
    {
      uses_engines: true,
      uses_surfaces: false,
      uses_jets: false,
      neutral_deflection: [zero; SURFACE_CAPACITY],
      compensates_aerodynamic_torque: false,
    },
    feed: FeedSelection::Main,
    latest_time: configuration.latest_time,
  };
  let tanks_are_valid = vehicle.tanks.iter().zip(&configuration.propellant)
    .all(|(tank, &mass)| {
      mass >= tank.least_mass() && mass <= tank.greatest_mass()
    });
  if !settings.is_valid() || !tanks_are_valid
    || !configuration.dispersions.is_valid(vehicle.engines.len())
    || !(configuration.latest_time > zero)
  {
    return Err(MarsAscentError::InvalidPhaseSettings);
  }

  // The stiffest loading of this flight: the main tanks drained, the others
  // as they are.
  let mut drained = configuration.propellant;
  for installed in &vehicle.engines
  {
    for tank in
      [installed.main_feed.oxidizer_tank, installed.main_feed.fuel_tank]
    {
      drained[tank] = vehicle.tanks[tank].least_mass();
    }
  }
  let frequency = highest_angular_frequency(
    vehicle, &drained[..vehicle.tanks.len()])
    .map_err(MarsAscentError::Starship)?
    / configuration.dispersions.dry_mass.square_root();
  let step = configuration.control_period
    / T::from_f64(configuration.steps_per_period as f64);
  if !(step * frequency <= T::from_f64(LARGEST_STEP_FREQUENCY_PRODUCT))
  {
    return Err(MarsAscentError::StepTooLong((step * frequency).to_f64()));
  }

  let release = pad_release(vehicle, configuration)
    .ok_or(MarsAscentError::ThrustBelowWeight)?;
  let (geodetic, position) = pad_position(configuration, release.time);
  let opposite_radius = planet.equatorial_radius + orbit.opposite_altitude;
  let two = T::from_f64(2.0);
  let speed = (two * planet.gravitational_parameter * opposite_radius
    / (insertion_radius * (insertion_radius + opposite_radius)))
    .square_root();
  let (azimuth, normal) = match orbit.plane
  {
    OrbitPlane::DueEast =>
    {
      // Equation (3.1) of the guidance note with the azimuth of a right
      // angle: the normal is the geocentric north.
      let up = scale(&position, T::one() / norm(&position));
      let [east, _, _] = east_north_up(&geodetic);
      (right_angle, cross(&up, &east))
    }
    OrbitPlane::Inclined { inclination, southward } =>
    {
      let azimuths = launch_azimuths(planet, &position, speed, inclination);
      if azimuths.count == 0
      {
        return Err(MarsAscentError::NoLaunchAzimuth);
      }
      let chosen = if southward && azimuths.count == 2 { 1 } else { 0 };
      let solution = &azimuths.solutions[chosen];
      (solution.relative_azimuth, solution.orbit_normal)
    }
  };

  let limits = &configuration.limits;
  let load_limits = LoadLimits::new(
    limits.largest_dynamic_pressure, limits.dynamic_pressure_fade,
    limits.largest_acceleration, limits.throttle_fade)
    .map_err(MarsAscentError::Guidance)?;
  let program = AscentProgram::new(
    azimuth, shape.pitch_over_speed, shape.largest_turn_rate,
    PitchProgram::GravityTurn { kick_angle: shape.kick_angle }, load_limits)
    .map_err(MarsAscentError::Guidance)?;
  let target = InsertionTarget::at_apsis(
    planet, insertion_radius, opposite_radius, &normal)
    .map_err(MarsAscentError::Guidance)?;
  let given = &configuration.insertion;
  let insertion = InsertionSettings::new(
    limits.largest_acceleration, given.largest_turn_rate, given.freeze_time,
    given.first_iterations, given.iterations)
    .map_err(MarsAscentError::Guidance)?;

  // Thrust-weighted mean of the throttle lags: equation (6.3).
  let mut thrust = zero;
  let mut moment = zero;
  for installed in &vehicle.engines
  {
    let engine = &installed.engine;
    let full =
      engine_output(engine, engine.design_chamber_pressure, zero).thrust;
    thrust = thrust + full;
    moment = moment + full * engine.throttle_time_constant;
  }
  Ok(MarsAscentMission
  {
    configuration: *configuration,
    release,
    program,
    target,
    insertion,
    settings,
    tail_off_settings: PhaseSettings
    {
      effectors: EffectorSettings { uses_engines: false, ..settings.effectors },
      ..settings
    },
    cutoff_lead: moment / thrust,
  })
}

// ---------------------------------------------------------------------------
// What a flight carries.
// ---------------------------------------------------------------------------

/// Where a flight is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarsAscentPhase
{
  Ascent,
  Insertion,
  TailOff,
  /// Over, one way or the other: see the status.
  Done,
}

/// Why `fly_mars_ascent` came back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarsAscentStatus
{
  /// The allowed number of control periods is flown. Call again to go on.
  Paused,
  /// The engines are out after the cut-off of the insertion. Whether the orbit
  /// is the one wanted is for `mars_ascent_result` to say.
  EnginesOut,
  /// Below the ground of the site.
  FellBack,
  /// No engine can run before the cut-off: tanks dry, or all engines lost.
  NoThrust,
  /// The latest time came first.
  TimeLimit,
  /// The simulation ended the flight: a state, a command or navigation that is
  /// not finite, a singular mass matrix, or settings out of their domain. A
  /// flight that ran away ends here. It is a failed flight.
  Simulation(PhaseStatus),
}

/// An instant of the flight worth a line in a table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EventMark<T: RealField>
{
  /// s, mission time.
  pub time: T,
  /// m above the level ellipsoid.
  pub altitude: T,
  /// m/s, relative to the ground.
  pub ground_speed: T,
  /// m/s, inertial.
  pub speed: T,
  /// kg.
  pub mass: T,
}

/// The events of one flight. None for those that did not happen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarsAscentEvents<T: RealField>
{
  pub release: Option<EventMark<T>>,
  pub pitch_over: Option<EventMark<T>>,
  pub gravity_turn: Option<EventMark<T>>,
  pub handover: Option<EventMark<T>>,
  pub cutoff: Option<EventMark<T>>,
  pub engines_out: Option<EventMark<T>>,
}

/// What guidance remembers, and what the mission remembers for it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarsAscentMemory<T: RealField>
{
  pub ascent: AscentMemory<T>,
  pub insertion: InsertionMemory<T>,
  /// Control periods until the next solution of the insertion.
  pub periods_to_solution: u32,
  /// Engines that could run at the last solution.
  pub engines_at_solution: u32,
  /// The last commanded attitude. The tail-off holds it.
  pub attitude: Quaternion<T>,
  /// m and m/s, of the last solution of the insertion.
  pub position_miss: T,
  pub velocity_miss: T,
  pub pitch_over: Option<EventMark<T>>,
  pub gravity_turn: Option<EventMark<T>>,
}

/// The velocity that the engines gave and where it went, m/s, in the frame
/// that turns with the planet. Equation (8.2):
/// `ground speed = thrust - steering - drag - gravity`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VelocityBudget<T: RealField>
{
  /// Integral of thrust over mass.
  pub thrust: T,
  /// Of the thrust that does not point along the velocity.
  pub steering_loss: T,
  /// Of the force of the air against the velocity.
  pub drag_loss: T,
  /// Of gravity, less the centrifugal acceleration, against the velocity.
  pub gravity_loss: T,
}

/// Sums over the samples of a flight that `FlightSummary` does not keep.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarsAscentRecord<T: RealField>
{
  /// rad, the largest deflection of any engine that turns.
  pub gimbal_angle: Peak<T>,
  /// rad/s.
  pub gimbal_rate: Peak<T>,
  /// m, of the slosh mass of any tank from the axis.
  pub slosh_amplitude: Peak<T>,
  /// rad, between the measured attitude and the commanded one.
  pub attitude_error: Peak<T>,
  /// Pa rad, dynamic pressure times the angle between axis and air stream.
  pub incidence_load: Peak<T>,
  pub budget: VelocityBudget<T>,
  /// J/kg: the integral of velocity times specific force, inertial. It equals
  /// the gain of `v^2/2 - U`, equation (9.1).
  pub specific_work: T,
  /// m^2/s: the integral of `(r x f/m)_z`. It equals the gain of the angular
  /// momentum about the spin axis, equation (9.2).
  pub axial_torque_impulse: T,
  /// The first sample: J/kg, m^2/s, m/s.
  pub first_energy: T,
  pub first_axial_momentum: T,
  pub first_ground_speed: T,
  /// The last sample: its time and the six integrands.
  last: Option<[T; 7]>,
}

impl<T: RealField> MarsAscentRecord<T>
{
  fn new() -> Self
  {
    let zero = T::zero();
    let none = Peak { value: zero, time: zero };
    Self
    {
      gimbal_angle: none,
      gimbal_rate: none,
      slosh_amplitude: none,
      attitude_error: none,
      incidence_load: none,
      budget: VelocityBudget
      {
        thrust: zero, steering_loss: zero, drag_loss: zero,
        gravity_loss: zero,
      },
      specific_work: zero,
      axial_torque_impulse: zero,
      first_energy: zero,
      first_axial_momentum: zero,
      first_ground_speed: zero,
      last: None,
    }
  }
}

fn raise<T: RealField>(peak: &mut Peak<T>, value: T, time: T)
{
  if value > peak.value
  {
    *peak = Peak { value, time };
  }
}

/// The angle in rad of the rotation between two attitudes.
fn angle_between<T: RealField>(a: &Quaternion<T>, b: &Quaternion<T>) -> T
{
  let difference = hamilton_product(&conjugate(a), b);
  let vector = [difference[1], difference[2], difference[3]];
  T::from_f64(2.0)
    * norm(&vector).arctangent_2(difference[0].absolute_value())
}

/// Takes one sample into the record: peaks, and the trapezoids of the
/// integrals of sections 8 and 9 of the note.
fn add_to_record<T: RealField, const N: usize>(
  record: &mut MarsAscentRecord<T>,
  vehicle: &FlightVehicle<T, N>,
  planet: &Planet<T>,
  sample: &FlightSample<T, N>)
{
  let zero = T::zero();
  let half = T::from_f64(0.5);
  let time = sample.state.time;
  for (installed, gimbal) in vehicle.engines.iter().zip(&sample.state.gimbal)
  {
    if let Some(actuator) = &installed.actuator
    {
      let angles = actuator.angles(gimbal);
      raise(&mut record.gimbal_angle,
        (angles.pitch * angles.pitch + angles.yaw * angles.yaw).square_root(),
        time);
      raise(&mut record.gimbal_rate,
        (gimbal.pitch_rate * gimbal.pitch_rate
          + gimbal.yaw_rate * gimbal.yaw_rate).square_root(),
        time);
    }
  }
  let displacement = &sample.state.motion.generalized_displacement;
  for slosh in vehicle.tanks.iter().filter_map(|tank| tank.slosh.as_ref())
  {
    let (y, z) = (displacement[slosh.y], displacement[slosh.z]);
    raise(&mut record.slosh_amplitude, (y * y + z * z).square_root(), time);
  }
  raise(&mut record.attitude_error,
    angle_between(
      &sample.command.attitude.quaternion, &sample.navigation.quaternion),
    time);
  let angles = &sample.aerodynamic_angles;
  let incidence = (angles.angle_of_attack.cosine() * angles.sideslip.cosine())
    .maximum(-T::one()).minimum(T::one()).arccosine();
  raise(&mut record.incidence_load,
    sample.navigation.dynamic_pressure * incidence, time);

  let rotation = rotation_matrix(&sample.state.motion.quaternion);
  let (position, velocity) = (&sample.position, &sample.velocity);
  let ground = surface_frame_velocity(planet, position);
  let relative = subtract(velocity, &ground);
  let ground_speed = norm(&relative);
  let force = matrix_vector_product(&rotation, &sample.specific_force);
  let thrust = matrix_vector_product(
    &rotation, &scale(&sample.thrust, T::one() / sample.mass));
  let thrust_size = norm(&thrust);
  // At rest on the ground the speed grows along the axis.
  let along = if ground_speed > zero
  {
    scale(&relative, T::one() / ground_speed)
  }
  else
  {
    [rotation[0][0], rotation[1][0], rotation[2][0]]
  };
  let apparent = subtract(
    &gravitational_acceleration(planet, position),
    &surface_frame_velocity(planet, &ground));
  let now = [
    time,
    thrust_size,
    thrust_size - dot(&thrust, &along),
    -dot(&subtract(&force, &thrust), &along),
    -dot(&apparent, &along),
    dot(velocity, &force),
    cross(position, &force)[2]];
  match &record.last
  {
    Some(last) =>
    {
      let width = half * (time - last[0]);
      let sum = |k: usize| width * (last[k] + now[k]);
      record.budget.thrust = record.budget.thrust + sum(1);
      record.budget.steering_loss = record.budget.steering_loss + sum(2);
      record.budget.drag_loss = record.budget.drag_loss + sum(3);
      record.budget.gravity_loss = record.budget.gravity_loss + sum(4);
      record.specific_work = record.specific_work + sum(5);
      record.axial_torque_impulse = record.axial_torque_impulse + sum(6);
    }
    None =>
    {
      record.first_energy = half * norm_squared(velocity)
        - gravitational_potential(planet, position);
      record.first_axial_momentum = cross(position, velocity)[2];
      record.first_ground_speed = ground_speed;
    }
  }
  record.last = Some(now);
}

/// Passes every sample on to the caller's recorder after the record has it.
struct Bookkeeper<'a, T: RealField, R, const N: usize>
{
  record: &'a mut MarsAscentRecord<T>,
  vehicle: &'a FlightVehicle<T, N>,
  planet: &'a Planet<T>,
  recorder: &'a mut R,
}

impl<T, R, const N: usize> FlightRecorder<T, N> for Bookkeeper<'_, T, R, N>
where
  T: RealField,
  R: FlightRecorder<T, N>,
{
  fn record(&mut self, sample: &FlightSample<T, N>)
  {
    add_to_record(self.record, self.vehicle, self.planet, sample);
    self.recorder.record(sample);
  }
}

/// One flight: everything that lasts from call to call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarsAscentFlight<T: RealField, const N: usize>
{
  pub phase: MarsAscentPhase,
  /// `Paused` while the flight goes on.
  pub status: MarsAscentStatus,
  pub vehicle: VehicleState<T, N>,
  pub memory: MarsAscentMemory<T>,
  pub summary: FlightSummary<T>,
  pub record: MarsAscentRecord<T>,
  pub events: MarsAscentEvents<T>,
}

/// The true state of the centre of mass.
struct Truth<T: RealField>
{
  position: Vector3<T>,
  velocity: Vector3<T>,
  mass: T,
  altitude: T,
}

fn truth<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  mission: &MarsAscentMission<T>,
  state: &VehicleState<T, N>) -> Truth<T>
{
  let configuration = &mission.configuration;
  let mass = mass_properties(
    vehicle, configuration.dispersions.dry_mass, &state.propellant);
  let rotation = rotation_matrix(&state.motion.quaternion);
  let center = center_of_mass(&mass, &state.motion, &rotation);
  Truth
  {
    position: center.position,
    velocity: center.velocity,
    mass: mass.integrals.mass,
    altitude: geodetic_position(
      &configuration.environment.planet, &center.position).altitude,
  }
}

fn mark<T: RealField>(
  planet: &Planet<T>,
  time: T,
  position: &Vector3<T>,
  velocity: &Vector3<T>,
  altitude: T,
  mass: T) -> EventMark<T>
{
  EventMark
  {
    time,
    altitude,
    ground_speed:
      norm(&subtract(velocity, &surface_frame_velocity(planet, position))),
    speed: norm(velocity),
    mass,
  }
}

fn mark_of_truth<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  mission: &MarsAscentMission<T>,
  state: &VehicleState<T, N>) -> EventMark<T>
{
  let truth = truth(vehicle, mission, state);
  mark(
    &mission.configuration.environment.planet, state.time, &truth.position,
    &truth.velocity, truth.altitude, truth.mass)
}

fn mark_of_navigation<T: RealField>(
  planet: &Planet<T>,
  navigation: &NavigationState<T>) -> EventMark<T>
{
  mark(
    planet, navigation.time, &navigation.position, &navigation.velocity,
    navigation.altitude, navigation.mass)
}

/// Solves `matrix x = right` for the first `count` unknowns by elimination with
/// row exchanges. False if the matrix has no inverse; `right` is then spoiled.
fn solve_linear_system<T: RealField, const N: usize>(
  matrix: &mut [[T; N]; N],
  right: &mut [T; N],
  count: usize) -> bool
{
  let zero = T::zero();
  for column in 0..count
  {
    let mut pivot = column;
    for row in column + 1..count
    {
      if matrix[row][column].absolute_value()
        > matrix[pivot][column].absolute_value()
      {
        pivot = row;
      }
    }
    if !(matrix[pivot][column].absolute_value() > zero)
    {
      return false;
    }
    matrix.swap(column, pivot);
    right.swap(column, pivot);
    for row in column + 1..count
    {
      let factor = matrix[row][column] / matrix[column][column];
      for k in column..count
      {
        matrix[row][k] = matrix[row][k] - factor * matrix[column][k];
      }
      right[row] = right[row] - factor * right[column];
    }
  }
  for row in (0..count).rev()
  {
    for k in row + 1..count
    {
      right[row] = right[row] - matrix[row][k] * right[k];
    }
    right[row] = right[row] / matrix[row][row];
  }
  true
}

/// The ship as it stands at the instant of release, in equilibrium: its weight
/// carried by the thrust, the engines turned so that the thrust passes through
/// the centre of mass, and the structure in the shape that this load gives it.
/// Note, section 3.3.
fn pad_equilibrium<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  mission: &MarsAscentMission<T>) -> VehicleState<T, N>
{
  let zero = T::zero();
  let configuration = &mission.configuration;
  let dispersions = &configuration.dispersions;
  let release = &mission.release;
  let motion = pad_motion(
    configuration, release.time, mission.program.downrange_azimuth);
  let mut state = VehicleState::new(release.time, motion, release.propellant);
  state.chamber_pressure = release.chamber_pressure;
  let mass = mass_properties(vehicle, dispersions.dry_mass, &release.propellant);
  let rotation = rotation_matrix(&motion.quaternion);
  let center = center_of_mass(&mass, &motion, &rotation);

  // The trim: no torque about the centre of mass, as the autopilot reckons
  // it, with the thrust of its model.
  if let Some(cluster) = &vehicle.cluster
  {
    let ambient = configuration.environment.atmosphere.state_at_altitude(
      geodetic_position(&configuration.environment.planet, &center.position)
        .altitude).pressure * dispersions.density;
    let mut thrusts = [zero; ENGINE_CAPACITY];
    for (i, installed) in vehicle.engines.iter().enumerate()
    {
      thrusts[i] = engine_output(
        &installed.engine, release.chamber_pressure[i], ambient).thrust;
    }
    let trim = cluster.allocate(&thrusts, &center.offset, &zero_vector());
    for (i, installed) in vehicle.engines.iter().enumerate()
    {
      if installed.actuator.is_some()
      {
        state.gimbal[i] = GimbalState
        {
          pitch: trim.angles[i].pitch,
          yaw: trim.angles[i].yaw,
          pitch_rate: zero,
          yaw_rate: zero,
        };
      }
    }
  }

  // The shape: the coordinates that have a structural spring are moved until
  // none of them accelerates. Equation (3.5).
  let conditions = StepConditions
  {
    vehicle,
    environment: &configuration.environment,
    dispersions,
    mass: &mass,
    internal_flow: InternalFlow::zero(),
    jet_couple: zero_vector(),
    turbulence: None,
  };
  let node = effectors_now(vehicle, &state);
  let residual = |shape: &[T; N]| -> Option<[T; N]> {
    let mut trial = motion;
    trial.generalized_displacement = *shape;
    let loads =
      vehicle_loads(&conditions, &node, &trial, None, &mut NoLoadItems);
    accelerations(&mass.integrals, &trial, &loads.total)
      .map(|acceleration| acceleration.generalized)
  };
  let mut elastic = [0; N];
  let mut count = 0;
  for i in 0..N
  {
    if vehicle.structural_model.stiffness[i][i] > zero
    {
      elastic[count] = i;
      count += 1;
    }
  }
  let mut shape = [zero; N];
  for pass in 0..STATIC_SHAPE_PASSES
  {
    let Some(base) = residual(&shape) else { break };
    let largest = shape.iter()
      .fold(zero, |largest, x| largest.maximum(x.absolute_value()));
    let difference = if pass == 0 || !(largest > zero)
    {
      T::one()
    }
    else
    {
      T::from_f64(STATIC_SHAPE_DIFFERENCE) * largest
    };
    let mut slopes = [[zero; N]; N];
    let mut right = [zero; N];
    let mut is_finite = true;
    for b in 0..count
    {
      let mut moved = shape;
      moved[elastic[b]] = moved[elastic[b]] + difference;
      let Some(changed) = residual(&moved) else { is_finite = false; break };
      for a in 0..count
      {
        slopes[a][b] = (changed[elastic[a]] - base[elastic[a]]) / difference;
      }
      right[b] = -base[elastic[b]];
    }
    if !is_finite || !solve_linear_system(&mut slopes, &mut right, count)
    {
      break;
    }
    for a in 0..count
    {
      shape[elastic[a]] = shape[elastic[a]] + right[a];
    }
  }
  state.motion.generalized_displacement = shape;
  state
}

/// The ship at the instant of release: on the ground, nose up, heat shield
/// downrange, in equilibrium, engines at the pressure they have reached. Note,
/// section 3.
pub fn mars_ascent_on_the_pad<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  mission: &MarsAscentMission<T>) -> MarsAscentFlight<T, N>
{
  let release = &mission.release;
  let state = pad_equilibrium(vehicle, mission);
  let zero = T::zero();
  let memory = MarsAscentMemory
  {
    ascent: AscentMemory::on_the_pad(release.time),
    insertion: InsertionMemory::start(),
    periods_to_solution: 0,
    engines_at_solution: 0,
    attitude: state.motion.quaternion,
    position_miss: zero,
    velocity_miss: zero,
    pitch_over: None,
    gravity_turn: None,
  };
  let events = MarsAscentEvents
  {
    release: Some(mark_of_truth(vehicle, mission, &state)),
    pitch_over: None,
    gravity_turn: None,
    handover: None,
    cutoff: None,
    engines_out: None,
  };
  MarsAscentFlight
  {
    phase: MarsAscentPhase::Ascent,
    status: MarsAscentStatus::Paused,
    vehicle: state,
    memory,
    summary: FlightSummary::new(),
    record: MarsAscentRecord::new(),
    events,
  }
}

// ---------------------------------------------------------------------------
// The laws and end conditions of the three phases.
// ---------------------------------------------------------------------------

/// The engines that can run.
fn running<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  state: &VehicleState<T, N>) -> ([bool; ENGINE_CAPACITY], u32)
{
  let mut burns = [false; ENGINE_CAPACITY];
  let mut count = 0;
  for i in 0..vehicle.engines.len()
  {
    burns[i] = state.engine_can_run(vehicle, FeedSelection::Main, i);
    count += u32::from(burns[i]);
  }
  (burns, count)
}

fn throttles<T: RealField>(
  burns: &[bool; ENGINE_CAPACITY],
  throttle: T) -> [T; ENGINE_CAPACITY]
{
  core::array::from_fn(|i| if burns[i] { throttle } else { T::zero() })
}

/// Vertical rise, pitch-over and gravity turn with every engine that can run.
fn ascent_law<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  mission: &MarsAscentMission<T>,
  navigation: &NavigationState<T>,
  state: &VehicleState<T, N>,
  memory: &mut MarsAscentMemory<T>) -> FlightCommand<T>
{
  let planet = &mission.configuration.environment.planet;
  let (burns, _) = running(vehicle, state);
  let Some(engines) = vehicle.engine_capability(&burns) else
  {
    return FlightCommand::coast(AttitudeCommand::hold(memory.attitude));
  };
  let before = memory.ascent.phase;
  let (command, next) = atmospheric_ascent(
    &mission.program, &engines, planet, navigation, &memory.ascent);
  memory.ascent = next;
  if before == AscentPhase::VerticalRise
    && next.phase != AscentPhase::VerticalRise
  {
    memory.pitch_over = Some(mark_of_navigation(planet, navigation));
  }
  if before != AscentPhase::GravityTurn
    && next.phase == AscentPhase::GravityTurn
  {
    memory.gravity_turn = Some(mark_of_navigation(planet, navigation));
  }
  memory.attitude = command.attitude.quaternion;
  FlightCommand
  {
    attitude: command.attitude,
    throttle: throttles(&burns, command.throttle.throttle),
  }
}

/// The linear tangent law. A solution every `solution_periods` control
/// periods, at once when an engine is lost, and every period once the steering
/// is frozen; between solutions the stored steering is carried on.
fn insertion_law<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  mission: &MarsAscentMission<T>,
  navigation: &NavigationState<T>,
  state: &VehicleState<T, N>,
  memory: &mut MarsAscentMemory<T>) -> FlightCommand<T>
{
  let configuration = &mission.configuration;
  let planet = &configuration.environment.planet;
  let (burns, count) = running(vehicle, state);
  let Some(engines) = vehicle.engine_capability(&burns) else
  {
    return FlightCommand::coast(AttitudeCommand::hold(memory.attitude));
  };
  let phase = memory.insertion.phase;
  if memory.periods_to_solution == 0 || count != memory.engines_at_solution
    || phase == InsertionPhase::Start || phase == InsertionPhase::Frozen
  {
    let (command, next) = orbit_insertion(
      &mission.target, &mission.insertion, &engines, planet, navigation,
      &memory.insertion);
    memory.insertion = next;
    memory.position_miss = command.position_miss;
    memory.velocity_miss = command.velocity_miss;
    memory.periods_to_solution = configuration.solution_periods;
    memory.engines_at_solution = count;
  }
  memory.periods_to_solution -= 1;
  let steering = &memory.insertion.steering;
  let finished = memory.insertion.phase == InsertionPhase::Finished;
  let (direction, rate) = if finished
  {
    (steering.direction(memory.insertion.cutoff_time), zero_vector())
  }
  else
  {
    steering.direction_and_rate(navigation.time)
  };
  let attitude =
    attitude_along(&direction, &rate, &mission.target.plane_normal);
  memory.attitude = attitude.quaternion;
  let throttle = if finished
  {
    T::zero()
  }
  else
  {
    engines.throttle_for_thrust(
      navigation.mass * mission.insertion.largest_acceleration,
      navigation.ambient_pressure)
  };
  FlightCommand { attitude, throttle: throttles(&burns, throttle) }
}

/// Whether the cut-off command is due: equation (6.3) of the note. The
/// command comes at the control period nearest to the cut-off time of the
/// guidance less the lead.
fn cutoff_is_due<T: RealField>(
  mission: &MarsAscentMission<T>,
  time: T,
  memory: &MarsAscentMemory<T>) -> bool
{
  let half = T::from_f64(0.5);
  match memory.insertion.phase
  {
    InsertionPhase::Start => false,
    InsertionPhase::Finished => true,
    _ => time + half * mission.settings.control_period
      >= memory.insertion.cutoff_time - mission.cutoff_lead,
  }
}

fn is_below_ground<T: RealField>(
  mission: &MarsAscentMission<T>,
  altitude: T) -> bool
{
  altitude < mission.configuration.site.ground.altitude
}

/// Flies until the engines are out after the insertion, the flight has failed,
/// or `maximum_periods` control periods are flown. `recorder` receives every
/// sample.
///
/// A flight cut into any number of calls has the same bits as one call.
pub fn fly_mars_ascent<T, R, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  mission: &MarsAscentMission<T>,
  flight: &mut MarsAscentFlight<T, N>,
  recorder: &mut R,
  maximum_periods: usize) -> MarsAscentStatus
where
  T: RealField,
  R: FlightRecorder<T, N>,
{
  let configuration = &mission.configuration;
  let environment = &configuration.environment;
  let planet = &environment.planet;
  let dispersions = &configuration.dispersions;
  let handover = configuration.site.ground.altitude
    + configuration.shape.handover_altitude;
  let engines_can_run = |state: &VehicleState<T, N>| running(vehicle, state).1 > 0;
  let mut left = maximum_periods;
  loop
  {
    let phase = flight.phase;
    if phase == MarsAscentPhase::Done
    {
      return flight.status;
    }
    let before = flight.vehicle.control_periods;
    let mut bookkeeper = Bookkeeper
    {
      record: &mut flight.record,
      vehicle,
      planet,
      recorder: &mut *recorder,
    };
    let status = match phase
    {
      MarsAscentPhase::Ascent => fly_phase(
        vehicle, environment, &mission.settings, dispersions,
        &mut flight.vehicle,
        |navigation, state, memory: &mut MarsAscentMemory<T>| {
          ascent_law(vehicle, mission, navigation, state, memory)
        },
        |navigation, state, _| {
          navigation.altitude >= handover
            || is_below_ground(mission, navigation.altitude)
            || !engines_can_run(state)
        },
        &mut flight.memory, &mut bookkeeper, &mut flight.summary, left),
      MarsAscentPhase::Insertion => fly_phase(
        vehicle, environment, &mission.settings, dispersions,
        &mut flight.vehicle,
        |navigation, state, memory: &mut MarsAscentMemory<T>| {
          insertion_law(vehicle, mission, navigation, state, memory)
        },
        |navigation, state, memory| {
          cutoff_is_due(mission, navigation.time, memory)
            || is_below_ground(mission, navigation.altitude)
            || !engines_can_run(state)
        },
        &mut flight.memory, &mut bookkeeper, &mut flight.summary, left),
      _ => fly_phase(
        vehicle, environment, &mission.tail_off_settings, dispersions,
        &mut flight.vehicle,
        |_, _, memory: &mut MarsAscentMemory<T>| {
          FlightCommand::coast(AttitudeCommand::hold(memory.attitude))
        },
        |_, state, _| {
          state.chamber_pressure[..vehicle.engines.len()].iter()
            .all(|&pressure| pressure == T::zero())
        },
        &mut flight.memory, &mut bookkeeper, &mut flight.summary, left),
    };
    left -= (flight.vehicle.control_periods - before) as usize;
    flight.events.pitch_over = flight.memory.pitch_over;
    flight.events.gravity_turn = flight.memory.gravity_turn;

    let end = |flight: &mut MarsAscentFlight<T, N>,
      status: MarsAscentStatus| {
      flight.phase = MarsAscentPhase::Done;
      flight.status = status;
      status
    };
    match status
    {
      PhaseStatus::Paused => return MarsAscentStatus::Paused,
      PhaseStatus::Ended => {}
      PhaseStatus::TimeLimit => return end(flight, MarsAscentStatus::TimeLimit),
      other => return end(flight, MarsAscentStatus::Simulation(other)),
    }
    // Why the phase ended, from the state alone: the same numbers decide as
    // decided inside the phase, but for the navigation errors, which are far
    // below the heights in question.
    let here = mark_of_truth(vehicle, mission, &flight.vehicle);
    if phase == MarsAscentPhase::TailOff
    {
      flight.events.engines_out = Some(here);
      return end(flight, MarsAscentStatus::EnginesOut);
    }
    if !engines_can_run(&flight.vehicle)
    {
      return end(flight, MarsAscentStatus::NoThrust);
    }
    if phase == MarsAscentPhase::Ascent
    {
      if here.altitude
        < configuration.site.ground.altitude
          + T::from_f64(0.5) * configuration.shape.handover_altitude
      {
        return end(flight, MarsAscentStatus::FellBack);
      }
      flight.events.handover = Some(here);
      flight.phase = MarsAscentPhase::Insertion;
    }
    else
    {
      if !cutoff_is_due(mission, flight.vehicle.time, &flight.memory)
      {
        return end(flight, MarsAscentStatus::FellBack);
      }
      flight.events.cutoff = Some(here);
      flight.phase = MarsAscentPhase::TailOff;
    }
  }
}

// ---------------------------------------------------------------------------
// What the flight did.
// ---------------------------------------------------------------------------

/// The end of a flight in numbers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarsAscentResult<T: RealField>
{
  pub status: MarsAscentStatus,
  /// The orbit of the true centre of mass at the end.
  pub orbit: OrbitReached<T>,
  /// Reached minus wanted: m, m/s, rad.
  pub radius_error: T,
  pub speed_error: T,
  pub flight_path_error: T,
  /// rad, between the plane reached and the plane wanted.
  pub plane_error: T,
  /// kg, at the end.
  pub mass: T,
  /// kg, that the engines can still burn from the main tanks.
  pub usable_propellant: T,
  /// kg, burnt since the engines were started, the hold on the pad included.
  pub propellant_used: T,
  /// m/s, of the engines that are left, thrust over flow in vacuum.
  pub exhaust_velocity: T,
  /// m/s that the usable propellant gives: Sutton Eq. (4-6).
  pub velocity_left: T,
  /// m/s at the periapsis of the orbit for the excess speed of the
  /// configuration: equation (10.3).
  pub injection_velocity: T,
  /// m/s, left less needed.
  pub velocity_margin: T,
  /// m/s, relative to the ground, at the end.
  pub ground_speed: T,
  /// The orbit is the one wanted, inside the tolerances of the criteria.
  pub reached_orbit: bool,
  /// And the margin is not below the least one.
  pub can_inject: bool,
}

/// The orbit, the propellant and the margin of a flight as it stands.
/// Meaningful once the flight is over.
pub fn mars_ascent_result<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  mission: &MarsAscentMission<T>,
  flight: &MarsAscentFlight<T, N>) -> MarsAscentResult<T>
{
  let zero = T::zero();
  let one = T::one();
  let configuration = &mission.configuration;
  let planet = &configuration.environment.planet;
  let state = &flight.vehicle;
  let truth = truth(vehicle, mission, state);
  let orbit = orbit_from_state(
    planet.gravitational_parameter, &truth.position, &truth.velocity);
  let target = &mission.target;

  // Propellant of the main feed above the first knots, and the share of
  // oxidizer in the flow of the engines that are left.
  let mut counted = [false; TANK_CAPACITY];
  let mut oxidizer_left = zero;
  let mut fuel_left = zero;
  let mut flow = zero;
  let mut oxidizer_flow = zero;
  let mut burns = [false; ENGINE_CAPACITY];
  for (i, installed) in vehicle.engines.iter().enumerate()
  {
    let tanks = installed.main_feed;
    for (tank, is_oxidizer) in
      [(tanks.oxidizer_tank, true), (tanks.fuel_tank, false)]
    {
      if !counted[tank]
      {
        counted[tank] = true;
        let usable = state.propellant[tank] - vehicle.tanks[tank].least_mass();
        if is_oxidizer { oxidizer_left = oxidizer_left + usable; }
        else { fuel_left = fuel_left + usable; }
      }
    }
    if state.engine_is_lost[i]
    {
      continue;
    }
    burns[i] = true;
    let engine = &installed.engine;
    let rate =
      engine_output(engine, engine.design_chamber_pressure, zero).mass_flow;
    flow = flow + rate;
    oxidizer_flow =
      oxidizer_flow + rate * engine.mixture_ratio / (one + engine.mixture_ratio);
  }
  let (usable_propellant, exhaust_velocity) =
    match vehicle.engine_capability(&burns)
    {
      Some(engines) if flow > zero =>
      {
        let share = oxidizer_flow / flow;
        (
          (oxidizer_left / share).minimum(fuel_left / (one - share))
            .maximum(zero),
          engines.vacuum_exhaust_velocity(),
        )
      }
      _ => (zero, zero),
    };
  let velocity_left =
    ideal_velocity_change(exhaust_velocity, truth.mass, usable_propellant);
  let injection_velocity = injection_velocity_change(
    planet.gravitational_parameter, orbit.periapsis_radius,
    orbit.periapsis_speed, configuration.excess_speed);
  let velocity_margin = velocity_left - injection_velocity;

  let radius_error = orbit.radius - target.radius;
  let speed_error = orbit.speed - target.speed;
  let flight_path_error = orbit.flight_path_angle - target.flight_path_angle;
  let plane_error = norm(&cross(&orbit.normal, &target.plane_normal))
    .arctangent_2(dot(&orbit.normal, &target.plane_normal));
  let criteria = &configuration.criteria;
  let reached_orbit = flight.status == MarsAscentStatus::EnginesOut
    && radius_error.absolute_value() <= criteria.radius_tolerance
    && speed_error.absolute_value() <= criteria.speed_tolerance
    && flight_path_error.absolute_value() <= criteria.flight_path_tolerance
    && plane_error <= criteria.plane_tolerance
    && orbit.periapsis_radius
      >= planet.equatorial_radius + criteria.least_periapsis_altitude;
  let loaded = configuration.propellant.iter()
    .fold(zero, |sum, &mass| sum + mass);
  let held = state.propellant.iter().fold(zero, |sum, &mass| sum + mass);
  MarsAscentResult
  {
    status: flight.status,
    orbit,
    radius_error,
    speed_error,
    flight_path_error,
    plane_error,
    mass: truth.mass,
    usable_propellant,
    propellant_used: loaded - held,
    exhaust_velocity,
    velocity_left,
    injection_velocity,
    velocity_margin,
    ground_speed: norm(&subtract(
      &truth.velocity, &surface_frame_velocity(planet, &truth.position))),
    reached_orbit,
    can_inject: reached_orbit
      && velocity_margin >= criteria.least_velocity_margin,
  }
}

// ---------------------------------------------------------------------------
// Dispersed flights.
// ---------------------------------------------------------------------------

/// How far a flight may differ from the nominal one. Standard deviations
/// unless said otherwise. Every number is in the note, section 11, with its
/// source or the word ESTIMATE.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarsAscentUncertainty<T: RealField>
{
  /// Of the logarithm of the density.
  pub density_logarithm: T,
  /// Of the thrust, as a share.
  pub thrust: T,
  /// Of the specific impulse, as a share.
  pub specific_impulse: T,
  /// Of the mass without propellant, as a share.
  pub dry_mass: T,
  /// Of every aerodynamic force, as a share.
  pub aerodynamic_force: T,
  /// Of the propellant loaded in each main tank, as a share. A tank holds no
  /// more than it can.
  pub propellant_loading: T,
  /// The factor on the crossflow drag is uniform between these two.
  pub crossflow_drag: [T; 2],
  /// Chance that one engine fails during the burn.
  pub engine_failure_probability: T,
  /// s after the release within which a failing engine fails, uniformly.
  pub engine_failure_window: T,
  /// Whether the wind is that of the InSight design set, with one standard
  /// normal number for each component. Otherwise the wind of the nominal
  /// flight stays.
  pub disperses_wind: bool,
  /// m, per axis.
  pub navigation_position: T,
  /// m/s, per axis.
  pub navigation_velocity: T,
  /// rad, per axis.
  pub navigation_attitude: T,
  /// rad/s, per axis.
  pub navigation_rate: T,
}

impl<T: RealField> MarsAscentUncertainty<T>
{
  /// The values of the note, section 11.
  pub fn estimates() -> Self
  {
    let f = T::from_f64;
    Self
    {
      density_logarithm: f(0.12),
      thrust: f(0.01),
      specific_impulse: f(0.005),
      dry_mass: f(0.04),
      aerodynamic_force: f(0.1),
      propellant_loading: f(0.0025),
      crossflow_drag: [f(1.0), f(2.3)],
      engine_failure_probability: f(2.0 / 30.0),
      engine_failure_window: f(250.0),
      disperses_wind: true,
      navigation_position: f(100.0),
      navigation_velocity: f(0.5),
      navigation_attitude: f(1.0e-3),
      navigation_rate: f(1.0e-5),
    }
  }
}

/// The configuration of one dispersed flight: the nominal one with the factors,
/// failures, errors and wind that `stream` draws. Note, section 11, lists which
/// random number goes where.
pub fn dispersed_configuration<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  nominal: &MarsAscentConfiguration<T>,
  uncertainty: &MarsAscentUncertainty<T>,
  stream: &RandomStream) -> MarsAscentConfiguration<T>
{
  let one = T::one();
  let mut configuration = *nominal;
  let [density, thrust, impulse, dry] = stream.standard_normals::<T>(0, 0);
  let [force, east, north, loading] = stream.standard_normals::<T>(1, 0);
  let [crossflow, _, _, _] = stream.uniforms::<T>(2, 0);
  let dispersions = &mut configuration.dispersions;
  dispersions.density = (uncertainty.density_logarithm * density).exponential();
  dispersions.thrust = one + uncertainty.thrust * thrust;
  dispersions.specific_impulse = one + uncertainty.specific_impulse * impulse;
  dispersions.dry_mass = one + uncertainty.dry_mass * dry;
  dispersions.aerodynamic_force =
    (one + uncertainty.aerodynamic_force * force).maximum(T::zero());
  let [least, greatest] = uncertainty.crossflow_drag;
  dispersions.crossflow_drag = least + (greatest - least) * crossflow;

  let errors: [[T; 4]; 3] =
    core::array::from_fn(|k| stream.standard_normals(3 + k as u32, 0));
  let triple = |k: usize, deviation: T| -> Vector3<T> {
    core::array::from_fn(|axis| {
      let index = 3 * k + axis;
      deviation * errors[index / 4][index % 4]
    })
  };
  dispersions.navigation_errors = NavigationErrors
  {
    position: triple(0, uncertainty.navigation_position),
    velocity: triple(1, uncertainty.navigation_velocity),
    attitude: triple(2, uncertainty.navigation_attitude),
    angular_velocity: triple(3, uncertainty.navigation_rate),
  };

  let mut failures = [None; ENGINE_FAILURE_CAPACITY];
  let mut count = 0;
  for engine in 0..vehicle.engines.len()
  {
    let block = (engine / 2) as u32;
    let draws = stream.uniforms::<T>(6, block);
    let (chance, share) = (draws[2 * (engine % 2)], draws[2 * (engine % 2) + 1]);
    if chance < uncertainty.engine_failure_probability
      && count < ENGINE_FAILURE_CAPACITY
    {
      failures[count] = Some(EngineFailure
      {
        engine,
        time: share * uncertainty.engine_failure_window,
      });
      count += 1;
    }
  }
  dispersions.engine_failures = failures;

  // The loading of the tanks that feed the engines.
  let mut seen = [false; TANK_CAPACITY];
  for installed in &vehicle.engines
  {
    for tank in
      [installed.main_feed.oxidizer_tank, installed.main_feed.fuel_tank]
    {
      if !seen[tank]
      {
        seen[tank] = true;
        let table = &vehicle.tanks[tank];
        configuration.propellant[tank] = (configuration.propellant[tank]
          * (one + uncertainty.propellant_loading * loading))
          .minimum(table.greatest_mass()).maximum(table.least_mass());
      }
    }
  }
  if uncertainty.disperses_wind
  {
    // Finite deviations always make a profile.
    configuration.environment.wind = insight_design_wind(east, north).ok();
  }
  configuration
}

/// Mean and standard deviation of a sample, Zipfel Eq. (10.127), with its
/// extremes. A private helper: it moves to `scenarios::mission` when that
/// file exists.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleStatistics
{
  pub count: usize,
  pub mean: f64,
  /// With `count - 1` in the denominator; zero for fewer than two values.
  pub standard_deviation: f64,
  pub least: f64,
  pub greatest: f64,
}

/// The statistics of some values. None for no value.
pub fn sample_statistics(values: &[f64]) -> Option<SampleStatistics>
{
  if values.is_empty()
  {
    return None;
  }
  let count = values.len();
  let mean = values.iter().sum::<f64>() / count as f64;
  let squares: f64 = values.iter().map(|x| (x - mean) * (x - mean)).sum();
  Some(SampleStatistics
  {
    count,
    mean,
    standard_deviation: if count > 1
    {
      (squares / (count - 1) as f64).sqrt()
    }
    else
    {
      0.0
    },
    least: values.iter().copied().fold(f64::INFINITY, f64::min),
    greatest: values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
  })
}

// ---------------------------------------------------------------------------
// The ship of version 3 on Mars.
// ---------------------------------------------------------------------------

/// The ship alone with a payload in kg, refilled on Mars, and a stagnation
/// point on its nose so that the summary records the heating of the ascent.
/// The nose radius and the emissivity are ESTIMATES.
pub fn mars_ascent_ship<T: RealField>(payload_mass: T)
  -> Result<(Starship<T>, ShapedVehicle<T, STAGE_COORDINATES>), MarsAscentError>
{
  if !(payload_mass >= T::zero() && payload_mass.is_finite())
  {
    return Err(MarsAscentError::OutOfRange("payload_mass"));
  }
  let ship = ShipData { payload_mass, ..ShipData::version_3() };
  let starship = Starship::new(
    ship, BoosterData::version_3(), MaterialData::published(),
    UnpublishedData::estimates()).map_err(MarsAscentError::Starship)?;
  let mut shaped = starship.ship_alone(payload_mass > T::zero())
    .map_err(MarsAscentError::Starship)?;
  let point = StagnationPoint::new(
    T::from_f64(CARBON_DIOXIDE_HEATING_COEFFICIENT),
    T::from_f64(NOSE_RADIUS_ESTIMATE), T::from_f64(NOSE_EMISSIVITY_ESTIMATE))
    .map_err(|error| {
      MarsAscentError::Starship(StarshipError::Aerodynamics(error))
    })?;
  if let Some(aerodynamics) = &mut shaped.vehicle.aerodynamics
  {
    aerodynamics.stagnation_point = Some(point);
  }
  Ok((starship, shaped))
}

/// The nominal flight of the ship from Arcadia Planitia due east into a
/// circular orbit 200 km above the equatorial radius, with full main tanks
/// and the header tanks kept for the landing on the Earth. Every number is in
/// the note, section 15.
pub fn nominal_configuration<T: RealField>(
  starship: &Starship<T>,
  vehicle: &FlightVehicle<T, STAGE_COORDINATES>)
  -> Result<MarsAscentConfiguration<T>, MarsAscentError>
{
  let f = T::from_f64;
  let planet = Planet::<T>::mars().with_level_flattening();
  let [latitude, longitude, elevation] = ARCADIA_PLANITIA_SITE;
  let ground = GeodeticPosition
  {
    latitude: f(latitude.to_radians()),
    longitude: f(longitude.to_radians()),
    altitude: altitude_above_level_ellipsoid(f(elevation)),
  };
  let mut environment =
    FlightEnvironment::calm(planet, reference_atmosphere());
  environment.wind = insight_design_wind(T::zero(), T::zero()).ok();
  environment.ground_altitude = ground.altitude;
  let control_period = f(0.02);
  let controller = attitude_controller(
    &ControlData::ship_in_ascent(), control_period, [f(0.2); 3], [f(0.2); 3])
    .map_err(MarsAscentError::Starship)?;
  Ok(MarsAscentConfiguration
  {
    environment,
    site: LaunchSite { ground, origin_height: starship.ship.gimbal_plane_height },
    orbit: ParkingOrbit
    {
      insertion_altitude: f(100.0e3),
      opposite_altitude: f(250.0e3),
      plane: OrbitPlane::DueEast,
    },
    shape: AscentShape
    {
      pitch_over_speed: f(30.0),
      kick_angle: f(30.0_f64.to_radians()),
      largest_turn_rate: f(2.0_f64.to_radians()),
      handover_altitude: f(8.0e3),
    },
    limits: AscentLimits
    {
      largest_acceleration: f(FLOWN_ACCELERATION),
      largest_dynamic_pressure: f(FLOWN_DYNAMIC_PRESSURE),
      dynamic_pressure_fade: f(5.0e3),
      throttle_fade: f(0.05),
    },
    insertion: InsertionSettings::new(
      f(FLOWN_ACCELERATION), f(2.0_f64.to_radians()), f(10.0), 24, 2)
      .map_err(MarsAscentError::Guidance)?,
    solution_periods: 25,
    control_period,
    steps_per_period: 2,
    controller,
    propellant: vehicle.full_tanks(),
    dispersions: FlightDispersions::none(),
    latest_time: f(1500.0),
    excess_speed: mars_to_earth_excess_speed(),
    criteria: SuccessCriteria
    {
      radius_tolerance: f(2.0e3),
      speed_tolerance: f(5.0),
      flight_path_tolerance: f(0.1_f64.to_radians()),
      plane_tolerance: f(0.1_f64.to_radians()),
      least_periapsis_altitude: f(90.0e3),
      least_velocity_margin: T::zero(),
    },
  })
}
