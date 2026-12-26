//! Starship from the edge of the air of Mars to the ground: entry at 7.5 km/s
//! with the lift first down and then up, bank reversals, a landing burn that
//! begins supersonic, touchdown at a site with a stated elevation.
//!
//! `documents/derivations/MarsEntryFlight.md` derives the choices and names the
//! source of every number. C++ twin: `Cosmos/Source/Flight/Scenarios/MarsEntry.h`.
//!
//! A scenario adds no physics. It is a starting state, a sequence of
//! [`fly_phase`] calls with their laws and end conditions, and the checks that
//! show that the result makes sense.

use cosmos_aerodynamics::environment::AerodynamicEnvironment;
use cosmos_atmosphere::mars::{
  altitude_above_level_ellipsoid, insight_design_wind,
  mars_density_uncertainty, DensityDispersion, DensityUncertainty,
  MarsDensityBase, MarsError, MarsSeason};
use cosmos_atmosphere::planet::{
  geodetic_position, gravitational_acceleration, gravitational_potential,
  position_from_geodetic, surface_frame_velocity, GeodeticPosition, Planet};
use cosmos_atmosphere::planetary_atmosphere::PlanetaryAtmosphere;
use cosmos_atmosphere::wind::WindError;
use cosmos_dynamics::attitude_control::{
  AttitudeCommand, QuaternionFeedback, ENGINE_CAPACITY};
use cosmos_dynamics::flexible_body::FlexibleState;
use cosmos_numerical::field::RealField;
use cosmos_numerical::interpolation::fixed_table::FixedTable;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, add_scaled, cross, dot, matrix_vector_product, norm, rotation_matrix,
  scale, subtract, Vector3};
use cosmos_numerical::random::RandomStream;

use crate::guidance::attitude_reference::{
  attitude_from_wind_angles, bank_angle, closest_perpendicular};
use crate::guidance::descent::crossflow_drag::CrossflowDrag;
use crate::guidance::descent::entry_corridor::{
  heat_flux_coefficient, stagnation_point_heat_flux, EntryLimits,
  CARBON_DIOXIDE_HEAT_TRANSFER_COEFFICIENT};
use crate::guidance::descent::entry_guidance::{
  cross_range, entry_guidance, EntryGuidance, EntryMemory};
use crate::guidance::descent::entry_prediction::{
  predict_entry, EntryBounds, EntryEnd, EntryProtection, EntryVehicle};
use crate::guidance::descent::landing_burn::{
  landing_ignition, predict_landing_burn, LandingBurn};
use crate::guidance::descent::landing_guidance::{
  landing_guidance, natural_displacement, LandingGuidance,
  LandingMemory};
use crate::guidance::descent::landing_site::{
  relative_state, site_motion, turned_about_spin_axis, LandingSite};
use crate::guidance::descent::lift_and_drag::LiftAndDrag;
use crate::guidance::descent::DescentError;
use crate::guidance::navigation_state::NavigationState;
use crate::simulation::loads::center_of_mass;
use crate::simulation::{
  fly_phase, mass_properties, EffectorSettings, FeedSelection, FlightCommand,
  FlightDispersions, FlightEnvironment, FlightRecorder, FlightSummary,
  FlightVehicle, Peak, PhaseSettings, PhaseStatus, VehicleState,
  SURFACE_CAPACITY, TANK_CAPACITY};
use crate::starship::aerodynamic_shape::{
  pitching_moment, rigid_load, ship_aerodynamics};
use crate::starship::data::ControlData;
use crate::starship::linear_stability::{
  attitude_controller, highest_angular_frequency};
use crate::starship::vehicle::{
  ship_tank_indices, Starship, STAGE_COORDINATES};
use crate::starship::StarshipError;

/// Coordinates of the ship alone.
pub const COORDINATES: usize = STAGE_COORDINATES;

/// Knots of the tables of the entry guidance.
pub const TABLE_KNOTS: usize = 8;

// ---------------------------------------------------------------------------
// Numbers. Each is in the table of constants of the note, with its source.
// ---------------------------------------------------------------------------

/// m above the areoid, where the entry begins. The radius of 3522.2 km at
/// which NASA's landers count their entry is 125.2 km above the equator.
pub const INTERFACE_ALTITUDE: f64 = 125.0e3;
/// m/s, inertial, at the interface [SX-MARS].
pub const INTERFACE_SPEED: f64 = 7500.0;
/// rad, of the inertial velocity above the horizontal at the interface. A
/// choice inside the corridor of section 4 of the note.
pub const INTERFACE_FLIGHT_PATH_ANGLE: f64 = -0.2129;
/// m along the ground from under the interface to the site. A choice: with
/// 1400 to 1700 km the entry guidance ended within 2 km of its range, with
/// 1300 and 1800 km it did not.
pub const INTERFACE_RANGE: f64 = 1.6e6;
/// m, by which the site lies to the right of the first ground track.
pub const INTERFACE_CROSS_RANGE: f64 = 4.0e4;

/// Candidate site AP-1 in Arcadia Planitia [LPSC-2021]: rad north, rad east,
/// m above the areoid.
pub const SITE_LATITUDE: f64 = 39.8 * core::f64::consts::PI / 180.0;
pub const SITE_LONGITUDE: f64 = 202.1 * core::f64::consts::PI / 180.0;
pub const SITE_ELEVATION: f64 = -3.9e3;
/// rad from north to east: the direction in which the ground track reaches
/// the site. A choice: toward the east, with the rotation of the planet.
pub const SITE_APPROACH_AZIMUTH: f64 = 80.0 * core::f64::consts::PI / 180.0;

/// kg, landing propellant in the main tanks beyond their residuals, besides
/// the full header tanks. A choice: section 8 of the note shows that the
/// header tanks alone do not land this ship.
pub const MAIN_TANK_LANDING_PROPELLANT: f64 = 2.0e4;
/// kg, in a main tank above its residual when the burn changes to the header
/// tanks: more than two engines draw in the time the feed is held.
pub const FEED_RESERVE: f64 = 1.0e3;
/// rad, the angle of attack of the whole entry. ESTIMATE: SpaceX has stated
/// none for Mars; the flaps trim it in the middle of their travel.
pub const ENTRY_ANGLE_OF_ATTACK: f64 = 60.0 * core::f64::consts::PI / 180.0;
/// rad, the angle of attack of the fall between the entry and the burn: the
/// belly to the wind, as far as the flaps hold it with room to steer.
pub const FALL_ANGLE_OF_ATTACK: f64 = 80.0 * core::f64::consts::PI / 180.0;
/// rad/s, the greatest rate of the angle of attack.
pub const PITCH_RATE: f64 = 0.1;
/// rad, the aft flaps in the landing burn: folded, which lets the nose rise.
pub const FOLDED_FLAP: f64 = 80.0 * core::f64::consts::PI / 180.0;
/// rad, the middle of the travel of a flap.
const FLAP_MIDDLE: f64 = 40.0 * core::f64::consts::PI / 180.0;

/// s, between two commands of the autopilot, as in the designs of the
/// Starship note.
pub const CONTROL_PERIOD: f64 = 0.02;
/// The integration step stays below this over the highest frequency: RK4 is
/// stable up to 2.83.
pub const STABLE_STEP_PRODUCT: f64 = 2.8;
/// Control periods over which the factor on the density is held.
pub const DENSITY_PERIODS: u32 = 10;

/// Pa, the dynamic pressure from which the flaps steer. ESTIMATE.
pub const FLAP_DYNAMIC_PRESSURE: f64 = 20.0;

/// The entry loop on the flaps: rad/s, damping, corner of the low-pass in
/// rad/s and its damping. ESTIMATE: the Starship note has no design for the
/// flaps; these are the gains of its test of the entering ship.
pub const ENTRY_GAINS: [f64; 4] = [0.5, 0.8, 12.0, 0.8];
/// rad/s, the greatest rate at which the attitude loop turns the ship. The
/// entry guidance asks for 0.15 rad/s about the velocity.
pub const ENTRY_TURN_RATE: f64 = 0.2;
/// rad/s^2, the greatest angular acceleration that it ever asks of the flaps.
pub const ENTRY_TURN_ACCELERATION: f64 = 0.1;
/// The share of what the flaps can give about an axis that the attitude loop
/// and the turn of the bank angle may each ask for. A choice: the flaps serve
/// three axes at once.
pub const FLAP_AUTHORITY_SHARE: f64 = 0.5;
/// rad/s, the greatest rate of the bank angle. The entry guidance asks for
/// 0.15 rad/s.
pub const BANK_RATE: f64 = 0.15;
/// rad/s^2, the greatest acceleration of the bank angle.
pub const BANK_ACCELERATION: f64 = 0.05;
/// s, the time constant with which the bank angle closes on its target at the
/// end of a turn.
pub const BANK_SETTLING_TIME: f64 = 2.0;
/// rad, the travel of a flap that counts as its authority: from the neutral
/// deflections to the nearer stop.
pub const FLAP_AUTHORITY_TRAVEL: f64 = 15.0 * core::f64::consts::PI / 180.0;
/// The Mach number at which the authority is computed.
const AUTHORITY_MACH: f64 = 20.0;
/// rad/s^2, the greatest angular acceleration that the attitude loop asks of
/// the engines. ESTIMATE: what three engines at their least throttle give; one
/// engine gives two thirds of it. Section 7 of the note.
pub const LANDING_TURN_ACCELERATION: f64 = 0.3;
/// rad/s, the rate of a long turn: the acceleration over `2 zeta omega_n` of
/// `ControlData::ship_at_landing`, which the loop cannot exceed.
pub const LANDING_TURN_RATE: f64 =
  LANDING_TURN_ACCELERATION / (2.0 * 0.8 * 1.0);

/// Limits of the entry: Pa, multiples of 9.80665 m/s^2, W/m^2. Section 5 of
/// the note.
pub const DYNAMIC_PRESSURE_LIMIT: f64 = 2.0e4;
pub const LOAD_FACTOR_LIMIT: f64 = 5.0;
pub const HEAT_FLUX_LIMIT: f64 = 1.0e6;
/// s, `tau_l` of the entry guidance.
pub const LIMIT_TIME: f64 = 30.0;
/// rad, least and greatest bank angle.
pub const LEAST_BANK_ANGLE: f64 = 0.2;
pub const GREATEST_BANK_ANGLE: f64 = 2.6;
/// Solutions for the size of the bank angle before the interface.
pub const FIRST_SOLUTIONS: usize = 6;
/// s, between two solutions for the size of the bank angle.
pub const GUIDANCE_UPDATE_PERIOD: f64 = 10.0;
/// m/s relative to the air, at which the entry guidance stops steering.
pub const ENTRY_END_SPEED: f64 = 900.0;
/// m above the site, below which a predicted entry has fallen short.
pub const FLOOR_HEIGHT: f64 = 6.0e3;
/// m above the areoid, above which a climbing vehicle has left.
pub const CEILING_ALTITUDE: f64 = 1.3e5;
/// m, before the site, where the entry is to end: the ground that the fall and
/// the burn cover from there in the nominal flight. It is 35 km to 60 km,
/// depending on where the lift points when the fall begins, and nothing steers
/// that out: section 8 of the note.
pub const FINAL_RANGE: f64 = 4.3e4;

/// Reference throttle of the three engines and of the single one. During the
/// turn the three run at their least throttle.
pub const FIRST_THROTTLE: f64 = 0.7;
pub const SECOND_THROTTLE: f64 = 0.55;
/// m/s, at which one engine takes over from three.
pub const SWITCH_SPEED: f64 = 30.0;
/// m/s downward at touchdown. ESTIMATE.
pub const TOUCHDOWN_SPEED: f64 = 2.0;
/// m, the distance of the site from the place where the burn comes down by
/// itself, up to which the burn is aimed at the site. ESTIMATE: the landing
/// law reached sites 150 m away in the tests of its note.
pub const SITE_REACH: f64 = 150.0;
/// m above the ground at which the predicted burn is to end. A choice between
/// 100 m, which asks for more than full thrust, and 600 m, after which one
/// engine at its least throttle stops the ship high above the ground.
pub const IGNITION_MARGIN: f64 = 400.0;
/// Landing law: greatest tilt, tilt at touchdown, tilt rate, least time to
/// go, alignment angle. The tilt rate is half of `LANDING_TURN_RATE`: the
/// attitude loop follows a ramp `2 zeta / omega_n` = 1.6 s late, which leaves
/// 0.16 rad at the ground.
pub const LANDING_LAW: [f64; 5] = [1.4, 0.03, 0.1, 4.0, 0.5];

/// A flight is a success when it touches down no faster than this downward and
/// sideways, in m/s, and leaning no more than this, in rad. ESTIMATES: SpaceX
/// has published no limits. The angle is a little less than the one at which a
/// ship standing on the edge of its skirt tips over, section 9 of the note.
pub const SUCCESS_DESCENT_SPEED: f64 = 6.0;
pub const SUCCESS_SIDEWAYS_SPEED: f64 = 6.0;
pub const SUCCESS_TILT: f64 = 12.0 * core::f64::consts::PI / 180.0;

/// s, after which a flight is given up.
pub const LATEST_TIME: f64 = 3000.0;

/// Mach numbers of the lift and drag table, and the altitude above the areoid
/// in m whose air it is computed in.
const TABLE_MACH: [f64; TABLE_KNOTS] =
  [1.2, 1.6, 2.0, 3.0, 4.0, 6.0, 10.0, 40.0];
const TABLE_ALTITUDE: f64 = 4.0e4;

/// Why a mission could not be prepared.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MarsEntryError<T>
{
  Starship(StarshipError),
  Mars(MarsError),
  Wind(WindError),
  Descent(DescentError<T>),
  /// A number of the configuration outside its range. Names it.
  OutOfRange(&'static str),
  /// The flaps do not trim the ship at the angle of attack of the entry.
  NoTrim,
}

impl<T> From<StarshipError> for MarsEntryError<T>
{
  fn from(error: StarshipError) -> Self { Self::Starship(error) }
}

impl<T> From<MarsError> for MarsEntryError<T>
{
  fn from(error: MarsError) -> Self { Self::Mars(error) }
}

impl<T> From<WindError> for MarsEntryError<T>
{
  fn from(error: WindError) -> Self { Self::Wind(error) }
}

impl<T> From<DescentError<T>> for MarsEntryError<T>
{
  fn from(error: DescentError<T>) -> Self { Self::Descent(error) }
}

impl<T> From<crate::guidance::GuidanceError> for MarsEntryError<T>
{
  fn from(error: crate::guidance::GuidanceError) -> Self
  {
    Self::Descent(DescentError::Guidance(error))
  }
}

/// What the ship carries when it arrives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarsEntryLoading<T>
{
  pub with_payload: bool,
  /// kg in the two main tanks together, beyond their residuals, at the mixture
  /// ratio of the engines.
  pub main_propellant: T,
  /// Share of the header tanks that is filled, 0 to 1.
  pub header_fill: T,
  /// Which tanks the landing burn draws from.
  pub feed: FeedSelection,
  /// How many of the engines that turn begin the landing burn, and how many
  /// of those end it: 1 to 3, the second no more than the first.
  pub first_engines: usize,
  pub second_engines: usize,
}

/// Where the ship is to land. Planet-fixed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarsLandingTarget<T>
{
  /// rad, geodetic, north.
  pub latitude: T,
  /// rad, east.
  pub longitude: T,
  /// m above the areoid.
  pub elevation: T,
  /// rad from north to east, of the ground track where it reaches the site.
  pub approach_azimuth: T,
}

/// The state at the edge of the air.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntryInterface<T>
{
  /// m above the areoid.
  pub altitude: T,
  /// m/s, inertial.
  pub speed: T,
  /// rad above the horizontal, of the inertial velocity; negative.
  pub flight_path_angle: T,
  /// m along the ground to the site.
  pub range: T,
  /// m, by which the site lies to the right of the first ground track.
  pub cross_range: T,
  /// m along the ground before the site, where the entry guidance is to end:
  /// the ground that the fall and the landing burn cover.
  pub final_range: T,
}

/// Standard deviations of what differs from flight to flight. Section 9 of
/// the note.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarsEntryUncertainties<T>
{
  /// Whether the density scatters as `mars_density_uncertainty` says.
  pub density: bool,
  /// Whether the InSight design wind blows, with a standard normal deviation
  /// on each component.
  pub wind: bool,
  /// rad, of the flight-path angle at the interface.
  pub flight_path_angle: T,
  /// m, of the place of the interface along and across the track.
  pub interface_position: T,
  /// Of the factors on aerodynamic force, crossflow drag, thrust, specific
  /// impulse and dry mass.
  pub aerodynamic_force: T,
  pub crossflow_drag: T,
  pub thrust: T,
  pub specific_impulse: T,
  pub dry_mass: T,
}

/// One mission: planet and air, vehicle, target, dispersions and seed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarsEntryConfiguration<T: RealField>
{
  /// `Planet::mars().with_level_flattening()`.
  pub planet: Planet<T>,
  /// rad, the areocentric longitude of the Sun.
  pub solar_longitude: T,
  /// The dust of the day, 0 to 2, and what the guidance expects.
  pub dust: T,
  pub expected_dust: T,
  pub loading: MarsEntryLoading<T>,
  pub target: MarsLandingTarget<T>,
  pub interface: EntryInterface<T>,
  pub uncertainties: MarsEntryUncertainties<T>,
  /// Of the random numbers of a campaign.
  pub seed: u64,
  /// Integration steps in a control period; zero for the least that the
  /// highest frequency of the vehicle allows.
  pub steps_per_period: usize,
}

impl<T: RealField> MarsEntryConfiguration<T>
{
  /// The flight of the note: no payload, full header tanks, the site AP-1,
  /// northern spring without dust.
  pub fn nominal() -> Self
  {
    let f = T::from_f64;
    Self
    {
      planet: Planet::mars().with_level_flattening(),
      solar_longitude: T::zero(),
      dust: T::zero(),
      expected_dust: T::zero(),
      loading: MarsEntryLoading
      {
        with_payload: false,
        main_propellant: f(MAIN_TANK_LANDING_PROPELLANT),
        header_fill: T::one(),
        feed: FeedSelection::Landing,
        first_engines: 3,
        second_engines: 1,
      },
      target: MarsLandingTarget
      {
        latitude: f(SITE_LATITUDE),
        longitude: f(SITE_LONGITUDE),
        elevation: f(SITE_ELEVATION),
        approach_azimuth: f(SITE_APPROACH_AZIMUTH),
      },
      interface: EntryInterface
      {
        altitude: f(INTERFACE_ALTITUDE),
        speed: f(INTERFACE_SPEED),
        flight_path_angle: f(INTERFACE_FLIGHT_PATH_ANGLE),
        range: f(INTERFACE_RANGE),
        cross_range: f(INTERFACE_CROSS_RANGE),
        final_range: f(FINAL_RANGE),
      },
      uncertainties: MarsEntryUncertainties
      {
        density: true,
        wind: true,
        flight_path_angle: f(0.2_f64.to_radians()),
        interface_position: f(5.0e3),
        aerodynamic_force: f(0.05),
        crossflow_drag: f(0.15),
        thrust: f(0.02),
        specific_impulse: f(0.005),
        dry_mass: f(0.01),
      },
      seed: 0x4d61_7273_2032_3032,
      steps_per_period: 0,
    }
  }
}

/// Channels of the random stream of one flight.
const DENSITY_CHANNEL: u32 = 0;
const FACTOR_CHANNEL: u32 = 1;

/// The numbers drawn for one flight, each in standard deviations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarsEntryDraw<T: RealField>
{
  pub density: DensityDispersion<T>,
  pub wind: [T; 2],
  pub flight_path_angle: T,
  pub interface_position: [T; 2],
  pub aerodynamic_force: T,
  pub crossflow_drag: T,
  pub thrust: T,
  pub specific_impulse: T,
  pub dry_mass: T,
}

impl<T: RealField> MarsEntryDraw<T>
{
  /// The flight without deviations.
  pub fn none() -> Self
  {
    let zero = T::zero();
    Self
    {
      density: DensityDispersion::none(),
      wind: [zero; 2],
      flight_path_angle: zero,
      interface_position: [zero; 2],
      aerodynamic_force: zero,
      crossflow_drag: zero,
      thrust: zero,
      specific_impulse: zero,
      dry_mass: zero,
    }
  }

  /// Flight number `trajectory` of the campaign with this seed.
  pub fn sample(seed: u64, trajectory: u32) -> Self
  {
    let factors =
      RandomStream { seed, trajectory, channel: FACTOR_CHANNEL };
    let first: [T; 4] = factors.standard_normals(0, 0);
    let second: [T; 4] = factors.standard_normals(1, 0);
    let third: [T; 4] = factors.standard_normals(2, 0);
    Self
    {
      density: DensityDispersion::sample(
        &RandomStream { seed, trajectory, channel: DENSITY_CHANNEL }),
      wind: [first[0], first[1]],
      flight_path_angle: first[2],
      interface_position: [first[3], second[0]],
      aerodynamic_force: second[1],
      crossflow_drag: second[2],
      thrust: second[3],
      specific_impulse: third[0],
      dry_mass: third[1],
    }
  }
}

/// Which part of the mission is being flown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarsEntryPhase
{
  /// From the interface until the flaps bite. Nothing steers.
  Coast,
  /// On the flaps, by the entry guidance, down to its end speed.
  Entry,
  /// On the flaps, with the belly to the wind, until the landing burn must
  /// begin.
  Fall,
  /// On the engines, to the ground.
  Landing,
  /// Over.
  Done,
}

/// How a mission stands or ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarsEntryStatus
{
  /// The allowed control periods are flown. Call again.
  Paused,
  /// The ship has reached the height of the ground.
  Touchdown,
  /// It climbed out of the air again.
  SkippedOut,
  /// A phase ended in a way that is no landing: time limit, invalid settings,
  /// or a state that has run away.
  Failed(PhaseStatus),
}

/// What the laws keep between control periods, and what they note.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarsEntryMemory<T: RealField>
{
  pub entry: EntryMemory<T>,
  pub landing: LandingMemory<T>,
  /// Where the landing burn takes the ship: the site, or the place where the
  /// burn comes down by itself when the site is out of its reach.
  pub landing_site: LandingSite<T>,
  /// rad and rad/s: the bank angle that is commanded now, on its way to the
  /// one the guidance asks for.
  pub bank_angle: T,
  pub bank_rate: T,
  /// rad and rad/s: the same for the angle of attack.
  pub angle_of_attack: T,
  pub angle_of_attack_rate: T,
  /// The entry guidance has reached its end speed.
  pub entry_has_ended: bool,
  /// The last moment for the burn has come.
  pub burn_is_due: bool,
  pub record: MarsEntryRecord<T>,
}

/// One moment of the flight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarsEntryEvent<T>
{
  pub happened: bool,
  /// s.
  pub time: T,
  /// m above the areoid.
  pub altitude: T,
  /// m/s relative to the air.
  pub airspeed: T,
  pub mach: T,
  /// kg.
  pub mass: T,
  /// m along the ground to the site: ahead in the direction of flight, and to
  /// the right of it.
  pub site_ahead: T,
  pub site_right: T,
}

impl<T: RealField> MarsEntryEvent<T>
{
  fn none() -> Self
  {
    let zero = T::zero();
    Self
    {
      happened: false, time: zero, altitude: zero, airspeed: zero, mach: zero,
      mass: zero, site_ahead: zero, site_right: zero,
    }
  }

  fn at(
    planet: &Planet<T>,
    site: &LandingSite<T>,
    navigation: &NavigationState<T>) -> Self
  {
    let there = site_motion(planet, site, navigation.time).position;
    let here = &navigation.position;
    let ground_velocity = subtract(
      &navigation.velocity, &surface_frame_velocity(planet, here));
    let away = norm(&there) * norm(&cross(here, &there))
      .arctangent_2(dot(here, &there));
    let right = cross_range(here, &ground_velocity, &there);
    let ahead = (away * away - right * right).maximum(T::zero()).square_root();
    let toward = dot(&ground_velocity, &subtract(&there, here));
    Self
    {
      happened: true,
      time: navigation.time,
      altitude: navigation.altitude
        + T::from_f64(cosmos_atmosphere::mars::LEVEL_ELLIPSOID_ABOVE_AREOID),
      airspeed: norm(&navigation.air_relative_velocity),
      mach: navigation.mach,
      mass: navigation.mass,
      site_ahead: if toward < T::zero() { -ahead } else { ahead },
      site_right: right,
    }
  }
}

/// Peaks and events that the summary of the simulation does not hold. Plain
/// data, filled by the laws once in every control period.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarsEntryRecord<T: RealField>
{
  /// W/m^2, at the stagnation point of a sphere with the radius of the hull,
  /// cold wall: a measure, section 5 of the note.
  pub heat_flux: Peak<T>,
  /// J/m^2, its integral by the trapezoidal rule.
  pub heat_load: T,
  last_heat_flux: T,
  last_time: T,
  /// Pa, as navigation last gave it.
  pub dynamic_pressure: T,
  /// Changes of the sign of the bank angle.
  pub bank_reversals: u32,
  last_bank_sign: T,
  /// s, during which the limits held the lift up.
  pub held_by_limits_time: T,
  /// rad, the greatest deflection of an engine, and rad/s, its greatest rate.
  pub gimbal_angle: Peak<T>,
  pub gimbal_rate: Peak<T>,
  /// m, the greatest displacement of a slosh mass.
  pub slosh_amplitude: Peak<T>,
  /// rad, the greatest distance of the attitude from its command while the
  /// flaps or the engines steer.
  pub attitude_error: Peak<T>,
  /// rad, the same at the moment the flaps took over.
  pub attitude_error_after_coast: T,
  pub flaps_take_over: MarsEntryEvent<T>,
  pub fall_begins: MarsEntryEvent<T>,
  pub ignition: MarsEntryEvent<T>,
  /// m above the ground at ignition, and rad below the horizontal, the
  /// direction of flight there.
  pub ignition_height: T,
  pub ignition_descent_angle: T,
  pub turned: MarsEntryEvent<T>,
  pub engine_switch: MarsEntryEvent<T>,
  /// m, from the site to where the burn comes down by itself, at ignition.
  pub natural_miss: T,
  /// m, from the place aimed at to the point the landing law first aimed at.
  pub announced_miss: T,
  /// s, during which the demand was above the greatest or below the least
  /// thrust.
  pub above_greatest_thrust_time: T,
  pub below_least_thrust_time: T,
}

fn no_peak<T: RealField>() -> Peak<T>
{
  Peak { value: T::zero(), time: T::zero() }
}

fn raise<T: RealField>(peak: &mut Peak<T>, value: T, time: T)
{
  if value > peak.value
  {
    *peak = Peak { value, time };
  }
}

impl<T: RealField> MarsEntryRecord<T>
{
  fn new() -> Self
  {
    let zero = T::zero();
    Self
    {
      heat_flux: no_peak(),
      heat_load: zero,
      last_heat_flux: zero,
      last_time: zero,
      dynamic_pressure: zero,
      bank_reversals: 0,
      last_bank_sign: zero,
      held_by_limits_time: zero,
      gimbal_angle: no_peak(),
      gimbal_rate: no_peak(),
      slosh_amplitude: no_peak(),
      attitude_error: no_peak(),
      attitude_error_after_coast: zero,
      flaps_take_over: MarsEntryEvent::none(),
      fall_begins: MarsEntryEvent::none(),
      ignition: MarsEntryEvent::none(),
      ignition_height: zero,
      ignition_descent_angle: zero,
      turned: MarsEntryEvent::none(),
      engine_switch: MarsEntryEvent::none(),
      natural_miss: zero,
      announced_miss: zero,
      above_greatest_thrust_time: zero,
      below_least_thrust_time: zero,
    }
  }
}

/// A mission in flight: everything that lasts. Plain data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarsEntryFlight<T: RealField>
{
  pub phase: MarsEntryPhase,
  pub status: MarsEntryStatus,
  pub state: VehicleState<T, COORDINATES>,
  pub memory: MarsEntryMemory<T>,
  pub summary: FlightSummary<T>,
  /// On the density of the air, held for `DENSITY_PERIODS`.
  pub density_factor: T,
}

/// The ship at the end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarsTouchdown<T>
{
  /// s.
  pub time: T,
  /// m, along the ground from the site.
  pub miss: T,
  /// m, along the ground from the place the burn was aimed at.
  pub aim_miss: T,
  /// m, of the centre of mass above where it stands on the ground.
  pub height: T,
  /// m/s, downward and along the ground, relative to the ground.
  pub descent_speed: T,
  pub sideways_speed: T,
  /// rad, of the axis from the vertical.
  pub tilt: T,
  /// rad/s.
  pub angular_rate: T,
  /// kg, the whole ship.
  pub mass: T,
  /// kg, above the residuals in all tanks.
  pub propellant_left: T,
}

impl<T: RealField> MarsTouchdown<T>
{
  /// Whether the flight ended on the ground within `SUCCESS_DESCENT_SPEED`,
  /// `SUCCESS_SIDEWAYS_SPEED` and `SUCCESS_TILT`. The distance from the site is
  /// no part of it: it is reported by itself. A number that is not finite fails.
  pub fn is_success(&self, status: &MarsEntryStatus) -> bool
  {
    *status == MarsEntryStatus::Touchdown
      && self.descent_speed <= T::from_f64(SUCCESS_DESCENT_SPEED)
      && self.sideways_speed <= T::from_f64(SUCCESS_SIDEWAYS_SPEED)
      && self.tilt <= T::from_f64(SUCCESS_TILT)
  }
}

/// Everything that a flight reads and does not change, but the vehicle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarsEntryPlan<T: RealField>
{
  pub environment: FlightEnvironment<T>,
  /// The air as the guidance expects it.
  pub expected_atmosphere: PlanetaryAtmosphere<T>,
  pub dispersions: FlightDispersions<T>,
  pub density_uncertainty: DensityUncertainty<T>,
  pub density_dispersion: Option<DensityDispersion<T>>,
  /// Where the centre of mass is when the ship stands on the ground.
  pub site: LandingSite<T>,
  pub entry_vehicle: EntryVehicle<T, TABLE_KNOTS>,
  pub entry_guidance: EntryGuidance<T, TABLE_KNOTS>,
  /// Its turn time is a placeholder: every prediction sets its own.
  pub burn: LandingBurn<T>,
  pub landing_guidance: LandingGuidance<T>,
  pub coast_settings: PhaseSettings<T>,
  pub entry_settings: PhaseSettings<T>,
  pub landing_settings: PhaseSettings<T>,
  /// Which engines burn first, and which one lands.
  pub first_engines: [bool; ENGINE_CAPACITY],
  pub second_engines: [bool; ENGINE_CAPACITY],
  /// Pa.
  pub flap_dynamic_pressure: T,
  /// rad/s^2 per Pa of dynamic pressure, about roll, pitch and yaw: what the
  /// attitude loop may ask of the flaps.
  pub flap_authority: Vector3<T>,
  /// rad/s^2 per Pa, the acceleration of the bank angle that the law plans
  /// with.
  pub bank_authority: T,
  /// rad/s^2 per Pa, the same for the angle of attack.
  pub pitch_authority: T,
  /// m.
  pub ignition_margin: T,
  /// m above the level ellipsoid.
  pub ceiling_altitude: T,
  /// m, nose radius, and kg^(1/2)/m, of the heat flux that is recorded.
  pub heating_radius: T,
  pub heating_coefficient: T,
  /// kg, in the tanks at the interface.
  pub propellant: [T; TANK_CAPACITY],
  /// m and m/s, of the centre of mass at the interface, inertial.
  pub interface_position: Vector3<T>,
  pub interface_velocity: Vector3<T>,
}

/// A vehicle with the plan of its flight. Host only: the vehicle holds its
/// tables in vectors.
#[derive(Clone, Debug)]
pub struct MarsEntryMission<T: RealField>
{
  pub vehicle: FlightVehicle<T, COORDINATES>,
  pub plan: MarsEntryPlan<T>,
}

/// Unit vectors at a place: from the centre of the planet, and along the
/// ground in a direction given from north to east.
fn track_axes<T: RealField>(
  outward: &Vector3<T>,
  azimuth: T) -> (Vector3<T>, Vector3<T>)
{
  let up = scale(outward, T::one() / norm(outward));
  let axis = [T::zero(), T::zero(), T::one()];
  let north = closest_perpendicular(&up, &axis);
  let east = cross(&north, &up);
  let forward = add_scaled(
    &scale(&north, azimuth.cosine()), azimuth.sine(), &east);
  (up, forward)
}

/// The deflections of the four flaps, forward pair and aft pair moved against
/// one another about the middle of their travel, that trim the ship at an
/// angle of attack in rad and a speed in m/s. Section 3 of the note.
fn trim_deflections<T: RealField>(
  parts: &crate::simulation::AerodynamicParts<T>,
  center_of_mass: &Vector3<T>,
  angle_of_attack: T,
  speed: T,
  environment: &AerodynamicEnvironment<T>)
  -> Result<[T; 4], MarsEntryError<T>>
{
  let middle = T::from_f64(FLAP_MIDDLE);
  let half = T::from_f64(0.5);
  let flaps = |shift: T| {
    [middle - shift, middle - shift, middle + shift, middle + shift]
  };
  let moment = |shift: T| pitching_moment(
    parts, center_of_mass, angle_of_attack, speed, &flaps(shift), environment);
  // Folding the aft pair and opening the forward pair raises the nose.
  let (mut low, mut high) = (-middle, middle);
  if !(moment(low) < T::zero() && moment(high) > T::zero())
  {
    return Err(MarsEntryError::NoTrim);
  }
  for _ in 0..50
  {
    let centre = half * (low + high);
    if moment(centre) < T::zero() { low = centre } else { high = centre }
  }
  Ok(flaps(half * (low + high)))
}

/// The air of the tables and the skin in it, at a Mach number.
fn table_environment<T: RealField>(
  parts: &crate::simulation::AerodynamicParts<T>,
  atmosphere: &PlanetaryAtmosphere<T>,
  mach: f64) -> (AerodynamicEnvironment<T>, T)
{
  let air = atmosphere.state_at_altitude(
    altitude_above_level_ellipsoid(T::from_f64(TABLE_ALTITUDE)));
  let speed = T::from_f64(mach) * air.speed_of_sound;
  let mut environment = AerodynamicEnvironment::with_insulated_wall(air, speed);
  environment.wall_temperature = environment.wall_temperature
    .minimum(parts.maximum_wall_temperature);
  (environment, speed)
}

/// Lift and drag per dynamic pressure and mass of the ship that the flaps trim
/// at the angle of attack of the entry, against the Mach number. Section 3 of
/// the note.
pub fn trimmed_lift_and_drag<T: RealField>(
  data: &Starship<T>,
  atmosphere: &PlanetaryAtmosphere<T>,
  mass: T,
  center_of_mass: &Vector3<T>,
  angle_of_attack: T) -> Result<LiftAndDrag<T, TABLE_KNOTS>, MarsEntryError<T>>
{
  let parts = ship_aerodynamics(&data.ship, &data.unpublished)?;
  let half = T::from_f64(0.5);
  let mut lift = [T::zero(); TABLE_KNOTS];
  let mut drag = [T::zero(); TABLE_KNOTS];
  for (i, mach) in TABLE_MACH.iter().enumerate()
  {
    let (environment, speed) = table_environment(&parts, atmosphere, *mach);
    let flaps = trim_deflections(
      &parts, center_of_mass, angle_of_attack, speed, &environment)?;
    let velocity = [
      speed * angle_of_attack.cosine(), T::zero(),
      speed * angle_of_attack.sine()];
    let load = rigid_load(&parts, &velocity, &flaps, &environment);
    let pressure =
      half * environment.atmosphere.density * speed * speed;
    let along = dot(&load.force, &velocity) / speed;
    let across = (load.force[0] * angle_of_attack.sine()
      - load.force[2] * angle_of_attack.cosine()) / (pressure * mass);
    lift[i] = across.maximum(T::zero());
    drag[i] = -along / (pressure * mass);
  }
  Ok(LiftAndDrag::new(&TABLE_MACH.map(T::from_f64), &lift, &drag)?)
}

/// The flaps that trim the ship at the angle of attack of the entry at
/// `AUTHORITY_MACH`: about these the attitude loop works.
pub fn neutral_flaps<T: RealField>(
  data: &Starship<T>,
  atmosphere: &PlanetaryAtmosphere<T>,
  center_of_mass: &Vector3<T>,
  angle_of_attack: T) -> Result<[T; 4], MarsEntryError<T>>
{
  let parts = ship_aerodynamics(&data.ship, &data.unpublished)?;
  let (environment, speed) =
    table_environment(&parts, atmosphere, AUTHORITY_MACH);
  trim_deflections(
    &parts, center_of_mass, angle_of_attack, speed, &environment)
}

/// The angular acceleration in rad/s^2 per Pa of dynamic pressure that the
/// flaps can give about roll, pitch and yaw alone, each without torque about
/// the other two, when no flap moves by more than `FLAP_AUTHORITY_TRAVEL` from
/// `neutral`. `inertia` about O in kg m^2. Section 6 of the note.
pub fn flap_authority<T: RealField>(
  data: &Starship<T>,
  atmosphere: &PlanetaryAtmosphere<T>,
  inertia: &[[T; 3]; 3],
  mass: T,
  center_of_mass: &Vector3<T>,
  angle_of_attack: T,
  neutral: &[T; 4]) -> Result<Vector3<T>, MarsEntryError<T>>
{
  let parts = ship_aerodynamics(&data.ship, &data.unpublished)?;
  if parts.surfaces.len() != neutral.len()
  {
    return Err(MarsEntryError::OutOfRange("flaps"));
  }
  let (environment, speed) =
    table_environment(&parts, atmosphere, AUTHORITY_MACH);
  let velocity = [
    speed * angle_of_attack.cosine(), T::zero(),
    speed * angle_of_attack.sine()];
  let pressure =
    T::from_f64(0.5) * environment.atmosphere.density * speed * speed;
  let difference =
    T::from_f64(crate::simulation::control::DEFLECTION_DIFFERENCE);
  let back = center_of_mass.map(|x| -x);
  let distance_squared = dot(center_of_mass, center_of_mass);
  // Angular acceleration per rad of each flap and per Pa.
  let slopes: [Vector3<T>; 4] = core::array::from_fn(|j| {
    let at = |angle: T| crate::starship::aerodynamic_shape::surface_load(
      &parts.body, &parts.surfaces[j].geometry, angle, &velocity, &environment)
      .about(&back).moment;
    let slope = subtract(
      &at(neutral[j] + difference), &at(neutral[j] - difference));
    core::array::from_fn(|axis| {
      let about_center = inertia[axis][axis] - mass
        * (distance_squared - center_of_mass[axis] * center_of_mass[axis]);
      slope[axis] / (T::from_f64(2.0) * difference * about_center * pressure)
    })
  });
  let travel = T::from_f64(FLAP_AUTHORITY_TRAVEL);
  // The pair in front and the pair behind, each moved against one another.
  let forward = subtract(&slopes[1], &slopes[0]);
  let aft = subtract(&slopes[3], &slopes[2]);
  // The most about `wanted` with nothing about `other`.
  let alone = |wanted: usize, other: usize| {
    let (first, second) =
      if aft[other].absolute_value() >= forward[other].absolute_value()
      {
        (forward, aft)
      }
      else
      {
        (aft, forward)
      };
    if second[other] == T::zero()
    {
      return travel
        * (first[wanted].absolute_value() + second[wanted].absolute_value());
    }
    (travel * (first[wanted] - second[wanted] * first[other] / second[other]))
      .absolute_value()
  };
  let together = slopes.iter()
    .fold(T::zero(), |sum, slope| sum + slope[1].absolute_value());
  Ok([alone(0, 2), travel * together, alone(2, 0)])
}

/// One control period of an angle on its way to a target.
struct Approach<T>
{
  /// rad, by which the angle changes in the period.
  change: T,
  /// rad/s, at its end.
  rate: T,
  /// rad/s^2, during it.
  acceleration: T,
}

/// Moves an angle that is `error` rad short of its target and changes at
/// `rate` rad/s: as fast as `greatest_rate` allows, never faster than
/// `greatest_acceleration` can still stop before the target, and with
/// `BANK_SETTLING_TIME` at the end. Section 6 of the note.
fn approach<T: RealField>(
  error: T,
  rate: T,
  greatest_acceleration: T,
  greatest_rate: T,
  period: T) -> Approach<T>
{
  let two = T::from_f64(2.0);
  let size = error.absolute_value();
  let wanted = (two * greatest_acceleration * size).square_root()
    .minimum(size / T::from_f64(BANK_SETTLING_TIME))
    .minimum(greatest_rate);
  let wanted = if error < T::zero() { -wanted } else { wanted };
  let step = greatest_acceleration * period;
  let change = (wanted - rate).maximum(-step).minimum(step);
  Approach
  {
    change: (rate + change / two) * period,
    rate: rate + change,
    acceleration: change / period,
  }
}

impl<T: RealField> MarsEntryMission<T>
{
  /// The flight without deviations.
  pub fn nominal(configuration: &MarsEntryConfiguration<T>)
    -> Result<Self, MarsEntryError<T>>
  {
    Self::new(configuration, &MarsEntryDraw::none())
  }

  /// Flight number `trajectory` of the campaign.
  pub fn dispersed(
    configuration: &MarsEntryConfiguration<T>,
    trajectory: u32) -> Result<Self, MarsEntryError<T>>
  {
    Self::new(
      configuration, &MarsEntryDraw::sample(configuration.seed, trajectory))
  }

  /// Builds vehicle, air, laws and starting state.
  pub fn new(
    configuration: &MarsEntryConfiguration<T>,
    draw: &MarsEntryDraw<T>) -> Result<Self, MarsEntryError<T>>
  {
    let data = Starship::<T>::version_3()?;
    let vehicle = data.ship_alone(configuration.loading.with_payload)?.vehicle;
    let plan = MarsEntryPlan::new(configuration, draw, &data, &vehicle)?;
    Ok(Self { vehicle, plan })
  }

  /// The flight at the interface.
  pub fn start(&self) -> MarsEntryFlight<T>
  {
    self.plan.start(&self.vehicle)
  }
}

impl<T: RealField> MarsEntryPlan<T>
{
  /// The plan of one flight of a vehicle built from `data`.
  pub fn new(
    configuration: &MarsEntryConfiguration<T>,
    draw: &MarsEntryDraw<T>,
    data: &Starship<T>,
    vehicle: &FlightVehicle<T, COORDINATES>)
    -> Result<Self, MarsEntryError<T>>
  {
    let f = T::from_f64;
    let (zero, one) = (T::zero(), T::one());
    let planet = configuration.planet;
    let uncertainties = &configuration.uncertainties;
    let loading = &configuration.loading;
    if !(loading.header_fill >= zero && loading.header_fill <= one)
    {
      return Err(MarsEntryError::OutOfRange("header_fill"));
    }
    if !(loading.main_propellant >= zero)
    {
      return Err(MarsEntryError::OutOfRange("main_propellant"));
    }
    let interface = &configuration.interface;
    if !(interface.flight_path_angle < zero && interface.speed > zero
      && interface.range > zero)
    {
      return Err(MarsEntryError::OutOfRange("interface"));
    }

    // Air: the day as it is, and as the guidance expects it.
    let atmosphere = MarsSeason::new(
      configuration.solar_longitude, configuration.dust)?.atmosphere();
    let expected_atmosphere = MarsSeason::new(
      configuration.solar_longitude, configuration.expected_dust)?
      .atmosphere();
    let mut environment = FlightEnvironment::calm(planet, atmosphere);
    let site_altitude =
      altitude_above_level_ellipsoid(configuration.target.elevation);
    environment.ground_altitude = site_altitude;
    if uncertainties.wind && (draw.wind[0] != zero || draw.wind[1] != zero)
    {
      environment.wind =
        Some(insight_design_wind(draw.wind[0], draw.wind[1])?);
    }

    // Propellant.
    let mut propellant = vehicle.dry_tanks();
    let full = vehicle.full_tanks();
    let ratio = vehicle.engines[0].engine.mixture_ratio;
    let fuel = loading.main_propellant / (one + ratio);
    propellant[ship_tank_indices::OXYGEN] =
      propellant[ship_tank_indices::OXYGEN] + loading.main_propellant - fuel;
    propellant[ship_tank_indices::METHANE] =
      propellant[ship_tank_indices::METHANE] + fuel;
    for tank in
      [ship_tank_indices::OXYGEN_HEADER, ship_tank_indices::METHANE_HEADER]
    {
      propellant[tank] =
        propellant[tank] + loading.header_fill * (full[tank] - propellant[tank]);
    }
    for tank in 0..vehicle.tanks.len()
    {
      if propellant[tank] > full[tank]
      {
        return Err(MarsEntryError::OutOfRange("main_propellant"));
      }
    }

    // The vehicle as the guidance knows it: nominal masses.
    let mass = mass_properties(vehicle, one, &propellant);
    let total_mass = mass.integrals.mass;
    let center = scale(&mass.integrals.first_moment, one / total_mass);
    let angle_of_attack = f(ENTRY_ANGLE_OF_ATTACK);
    let heating_coefficient =
      heat_flux_coefficient(f(CARBON_DIOXIDE_HEAT_TRANSFER_COEFFICIENT));
    let heating_radius = data.ship.radius;
    let entry_vehicle = EntryVehicle::new(
      trimmed_lift_and_drag(
        data, &expected_atmosphere, total_mass, &center, angle_of_attack)?,
      heating_radius, heating_coefficient)?;

    let neutral_flaps =
      neutral_flaps(data, &expected_atmosphere, &center, angle_of_attack)?;
    let flap_authority = flap_authority(
      data, &expected_atmosphere, &mass.integrals.inertia, total_mass,
      &center, angle_of_attack, &neutral_flaps)?;

    // The site: where the centre of mass is when the ship stands on it.
    let drained = mass_properties(vehicle, one, &vehicle.dry_tanks());
    let standing_height = drained.integrals.first_moment[0]
      / drained.integrals.mass + data.ship.gimbal_plane_height;
    let target = &configuration.target;
    let site = LandingSite::new(&planet, &GeodeticPosition
    {
      latitude: target.latitude,
      longitude: target.longitude,
      altitude: site_altitude + standing_height,
    });

    // Laws.
    let speeds = [f(ENTRY_END_SPEED), f(2000.0), f(4000.0), f(8000.0)];
    let bounds = EntryBounds::new(
      f(ENTRY_END_SPEED), site_altitude + f(FLOOR_HEIGHT),
      altitude_above_level_ellipsoid(f(CEILING_ALTITUDE)))?;
    let limits = EntryLimits::new(
      f(DYNAMIC_PRESSURE_LIMIT), f(LOAD_FACTOR_LIMIT), f(HEAT_FLUX_LIMIT),
      heating_radius, heating_coefficient)?;
    let entry_guidance = EntryGuidance::new(
      FixedTable::new(&speeds, &[angle_of_attack; 4])
        .map_err(DescentError::Table)?,
      FixedTable::new(&speeds, &[f(1.0e3), f(5.0e3), f(2.5e4), f(6.0e4)])
        .map_err(DescentError::Table)?,
      f(LEAST_BANK_ANGLE), f(GREATEST_BANK_ANGLE), bounds, limits,
      f(LIMIT_TIME), interface.final_range, f(GUIDANCE_UPDATE_PERIOD))?;

    let mut first_engines = [false; ENGINE_CAPACITY];
    let mut second_engines = [false; ENGINE_CAPACITY];
    let mut turning = 0;
    for (i, engine) in vehicle.engines.iter().enumerate()
    {
      if engine.actuator.is_some()
      {
        first_engines[i] = turning < loading.first_engines;
        second_engines[i] = turning < loading.second_engines;
        turning += 1;
      }
    }
    if loading.second_engines == 0 || loading.second_engines > loading.first_engines
      || loading.first_engines > turning
    {
      return Err(MarsEntryError::OutOfRange("engines"));
    }
    // With one set of engines there is no switch.
    let switch_speed = if loading.second_engines < loading.first_engines
    {
      f(SWITCH_SPEED)
    }
    else
    {
      zero
    };
    let capability = |burns: &[bool; ENGINE_CAPACITY]| {
      vehicle.engine_capability(burns)
        .ok_or(MarsEntryError::OutOfRange("engines"))
    };
    // The body broadside and end on, from the table of the entry: what the
    // prediction of the burn takes for the fall and the turn.
    let broadside = entry_vehicle.lift_and_drag.drag(f(3.0)) * total_mass
      / (angle_of_attack.sine() * angle_of_attack.sine());
    let first = capability(&first_engines)?;
    let burn = LandingBurn::new(
      first, capability(&second_engines)?,
      switch_speed, f(FIRST_THROTTLE), f(SECOND_THROTTLE), one,
      first.minimum_throttle,
      CrossflowDrag::new(broadside, T::pi() * data.ship.radius * data.ship.radius)?,
      zero, f(TOUCHDOWN_SPEED))?;
    let [tilt, touchdown_tilt, tilt_rate, time_to_go, alignment] =
      LANDING_LAW.map(f);
    let landing_guidance = LandingGuidance::new(
      tilt, touchdown_tilt, tilt_rate, time_to_go, alignment)?;

    // Step and loops.
    let highest = highest_angular_frequency(
      vehicle, &vehicle.dry_tanks()[..vehicle.tanks.len()])?;
    let period = f(CONTROL_PERIOD);
    let steps_per_period = if configuration.steps_per_period > 0
    {
      configuration.steps_per_period
    }
    else
    {
      (period * highest / f(STABLE_STEP_PRODUCT)).to_f64().floor() as usize + 1
    };
    let mut neutral = [zero; SURFACE_CAPACITY];
    neutral[..4].copy_from_slice(&neutral_flaps);
    let [frequency, damping, corner, corner_damping] = ENTRY_GAINS.map(f);
    let entry_gains = ControlData
    {
      natural_frequency: frequency, damping_ratio: damping,
      low_pass_frequency: corner, low_pass_damping: corner_damping,
    };
    let settings = |gains: &ControlData<T>, rate: f64, acceleration: f64,
      engines: bool, surfaces: bool, feed: FeedSelection|
      -> Result<PhaseSettings<T>, MarsEntryError<T>>
    {
      Ok(PhaseSettings
      {
        control_period: period,
        steps_per_period,
        controller: attitude_controller(
          gains, period, [f(rate); 3], [f(acceleration); 3])?,
        effectors: EffectorSettings
        {
          uses_engines: engines, uses_surfaces: surfaces, uses_jets: false,
          neutral_deflection: neutral,
          compensates_aerodynamic_torque: engines || surfaces,
        },
        feed,
        latest_time: f(LATEST_TIME),
      })
    };
    let coast_settings = settings(
      &entry_gains, ENTRY_TURN_RATE, ENTRY_TURN_ACCELERATION, false, false,
      FeedSelection::Main)?;
    let entry_settings = settings(
      &entry_gains, ENTRY_TURN_RATE, ENTRY_TURN_ACCELERATION, false, true,
      FeedSelection::Main)?;
    let mut landing_settings = settings(
      &ControlData::ship_at_landing(), LANDING_TURN_RATE,
      LANDING_TURN_ACCELERATION, true, true, loading.feed)?;
    let neutral = &mut landing_settings.effectors.neutral_deflection;
    neutral[0] = zero;
    neutral[1] = zero;
    neutral[2] = f(FOLDED_FLAP);
    neutral[3] = f(FOLDED_FLAP);

    // Factors of this flight.
    let factor = |deviation: T, draw: T| one + deviation * draw;
    let mut dispersions = FlightDispersions::none();
    dispersions.aerodynamic_force =
      factor(uncertainties.aerodynamic_force, draw.aerodynamic_force);
    dispersions.crossflow_drag =
      factor(uncertainties.crossflow_drag, draw.crossflow_drag);
    dispersions.thrust = factor(uncertainties.thrust, draw.thrust);
    dispersions.specific_impulse =
      factor(uncertainties.specific_impulse, draw.specific_impulse);
    dispersions.dry_mass = factor(uncertainties.dry_mass, draw.dry_mass);
    if !dispersions.is_valid(vehicle.engines.len())
    {
      return Err(MarsEntryError::OutOfRange("uncertainties"));
    }

    // The interface: back from the site along the track that reaches it.
    let site_at_start = site_motion(&planet, &site, zero);
    let (site_up, site_forward) =
      track_axes(&site_at_start.position, target.approach_azimuth);
    let site_right = cross(&site_forward, &site_up);
    let radius = norm(&site_at_start.position);
    let across = (interface.cross_range
      + uncertainties.interface_position * draw.interface_position[1])
      / radius;
    let aim = add_scaled(&scale(&site_up, across.cosine()), -across.sine(),
      &site_right);
    let aim_forward = closest_perpendicular(&aim, &site_forward);
    let angle = (interface.range
      + uncertainties.interface_position * draw.interface_position[0])
      / radius;
    let outward = add_scaled(
      &scale(&aim, angle.cosine()), -angle.sine(), &aim_forward);
    let forward = add_scaled(
      &scale(&aim, angle.sine()), angle.cosine(), &aim_forward);
    let below = geodetic_position(&planet, &scale(&outward, radius));
    let interface_position = position_from_geodetic(&planet, &GeodeticPosition
    {
      altitude: altitude_above_level_ellipsoid(interface.altitude),
      ..below
    });
    let up = scale(&interface_position, one / norm(&interface_position));
    let level = closest_perpendicular(&up, &forward);
    let path_angle = interface.flight_path_angle
      + uncertainties.flight_path_angle * draw.flight_path_angle;
    let interface_velocity = scale(
      &add_scaled(&scale(&level, path_angle.cosine()), path_angle.sine(), &up),
      interface.speed);

    Ok(Self
    {
      environment,
      expected_atmosphere,
      dispersions,
      density_uncertainty: mars_density_uncertainty(MarsDensityBase::Season),
      density_dispersion: uncertainties.density.then_some(draw.density),
      site,
      entry_vehicle,
      entry_guidance,
      burn,
      landing_guidance,
      coast_settings,
      entry_settings,
      landing_settings,
      first_engines,
      second_engines,
      flap_dynamic_pressure: f(FLAP_DYNAMIC_PRESSURE),
      flap_authority,
      pitch_authority: f(FLAP_AUTHORITY_SHARE) * flap_authority[1],
      bank_authority: f(FLAP_AUTHORITY_SHARE)
        * (flap_authority[0] / angle_of_attack.cosine())
          .minimum(flap_authority[2] / angle_of_attack.sine()),
      ignition_margin: f(IGNITION_MARGIN),
      ceiling_altitude: altitude_above_level_ellipsoid(f(CEILING_ALTITUDE)),
      heating_radius,
      heating_coefficient,
      propellant,
      interface_position,
      interface_velocity,
    })
  }

  /// The settings of the entry at a dynamic pressure in Pa: the attitude loop
  /// asks of the flaps what they can give there.
  pub fn entry_settings_at(&self, dynamic_pressure: T) -> PhaseSettings<T>
  {
    let mut settings = self.entry_settings;
    let greatest = T::from_f64(ENTRY_TURN_ACCELERATION);
    let pressure = dynamic_pressure.maximum(self.flap_dynamic_pressure);
    let [frequency, damping, _, _] = ENTRY_GAINS.map(T::from_f64);
    if let Ok(feedback) = QuaternionFeedback::new(
      [frequency; 3], [damping; 3], [T::from_f64(ENTRY_TURN_RATE); 3],
      self.flap_authority.map(|slope| {
        (T::from_f64(FLAP_AUTHORITY_SHARE) * slope * pressure).minimum(greatest)
      }))
    {
      settings.controller.feedback = feedback;
    }
    settings
  }

  /// The settings of the landing burn with these masses in the tanks, kg: it
  /// draws from the main tanks while both hold more than `FEED_RESERVE` above
  /// their residuals, then from the tanks of the loading.
  pub fn landing_settings_with(
    &self,
    vehicle: &FlightVehicle<T, COORDINATES>,
    propellant: &[T; TANK_CAPACITY]) -> PhaseSettings<T>
  {
    let mut settings = self.landing_settings;
    let reserve = T::from_f64(FEED_RESERVE);
    let holds = |tank: usize| {
      propellant[tank] > vehicle.tanks[tank].least_mass() + reserve
    };
    if holds(ship_tank_indices::OXYGEN) && holds(ship_tank_indices::METHANE)
    {
      settings.feed = FeedSelection::Main;
    }
    settings
  }

  /// The factor on the density at an altitude in m above the level ellipsoid.
  pub fn density_factor(&self, altitude: T) -> T
  {
    match &self.density_dispersion
    {
      Some(dispersion) =>
        dispersion.density_factor(&self.density_uncertainty, altitude),
      None => T::one(),
    }
  }

  /// The flight at the interface: in the attitude that the entry guidance asks
  /// for first, at rest in inertial space, flaps where the trim needs them.
  pub fn start(&self, vehicle: &FlightVehicle<T, COORDINATES>)
    -> MarsEntryFlight<T>
  {
    let (zero, one) = (T::zero(), T::one());
    let condition = self.environment.condition_at(
      &self.dispersions, None, &self.interface_position,
      &self.interface_velocity);
    let mass = mass_properties(
      vehicle, self.dispersions.dry_mass, &self.propellant);
    let total_mass = mass.integrals.mass;
    let mut navigation = NavigationState
    {
      time: zero,
      position: self.interface_position,
      velocity: self.interface_velocity,
      air_relative_velocity: condition.air_relative_velocity,
      quaternion: [one, zero, zero, zero],
      angular_velocity: [zero; 3],
      mass: total_mass,
      altitude: condition.altitude,
      ambient_pressure: condition.atmosphere.pressure,
      dynamic_pressure: condition.dynamic_pressure,
      mach: condition.mach,
    };
    // The size of the bank angle is solved for before the flight begins, as
    // it would be during the approach.
    let mut entry = EntryMemory::new(
      T::from_f64(0.5 * (LEAST_BANK_ANGLE + GREATEST_BANK_ANGLE)), zero);
    let mut command = entry_guidance(
      &self.entry_guidance, &self.environment.planet,
      &self.expected_atmosphere, &self.entry_vehicle, &self.site, &navigation,
      &entry).0;
    for _ in 0..FIRST_SOLUTIONS
    {
      entry.next_update = zero;
      (command, entry) = entry_guidance(
        &self.entry_guidance, &self.environment.planet,
        &self.expected_atmosphere, &self.entry_vehicle, &self.site,
        &navigation, &entry);
    }
    navigation.quaternion = command.quaternion;
    let offset = scale(&mass.integrals.first_moment, one / total_mass);
    let rotation = rotation_matrix(&command.quaternion);
    let motion = FlexibleState::rigid(
      subtract(
        &self.interface_position, &matrix_vector_product(&rotation, &offset)),
      self.interface_velocity, command.quaternion, [zero; 3]);
    let mut state = VehicleState::new(zero, motion, self.propellant);
    state.deflection = self.entry_settings.effectors.neutral_deflection;
    MarsEntryFlight
    {
      phase: MarsEntryPhase::Coast,
      status: MarsEntryStatus::Paused,
      state,
      memory: MarsEntryMemory
      {
        entry,
        landing: LandingMemory::new(),
        landing_site: self.site,
        bank_angle: command.bank_angle,
        bank_rate: zero,
        angle_of_attack: command.angle_of_attack,
        angle_of_attack_rate: zero,
        entry_has_ended: false,
        burn_is_due: false,
        record: MarsEntryRecord::new(),
      },
      summary: FlightSummary::new(),
      density_factor: one,
    }
  }

  /// The angle in rad between the attitude and its command.
  fn attitude_distance(
    navigation: &NavigationState<T>,
    command: &[T; 4]) -> T
  {
    let cosine = navigation.quaternion.iter().zip(command)
      .fold(T::zero(), |sum, (a, b)| sum + *a * *b);
    T::from_f64(2.0) * cosine.absolute_value().minimum(T::one()).arccosine()
  }

  fn event(&self, navigation: &NavigationState<T>) -> MarsEntryEvent<T>
  {
    MarsEntryEvent::at(&self.environment.planet, &self.site, navigation)
  }

  /// What every law notes in every control period.
  fn note(
    &self,
    navigation: &NavigationState<T>,
    state: &VehicleState<T, COORDINATES>,
    record: &mut MarsEntryRecord<T>)
  {
    let zero = T::zero();
    let time = navigation.time;
    let speed = norm(&navigation.air_relative_velocity);
    let flux = if speed > zero
    {
      let density =
        T::from_f64(2.0) * navigation.dynamic_pressure / (speed * speed);
      stagnation_point_heat_flux(
        self.heating_coefficient, self.heating_radius, density, speed)
    }
    else
    {
      zero
    };
    raise(&mut record.heat_flux, flux, time);
    record.heat_load = record.heat_load
      + T::from_f64(0.5) * (flux + record.last_heat_flux)
        * (time - record.last_time);
    record.last_heat_flux = flux;
    record.last_time = time;
    record.dynamic_pressure = navigation.dynamic_pressure;
    for gimbal in &state.gimbal
    {
      let angle =
        (gimbal.pitch * gimbal.pitch + gimbal.yaw * gimbal.yaw).square_root();
      let rate = (gimbal.pitch_rate * gimbal.pitch_rate
        + gimbal.yaw_rate * gimbal.yaw_rate).square_root();
      raise(&mut record.gimbal_angle, angle, time);
      raise(&mut record.gimbal_rate, rate, time);
    }
    let slosh = &state.motion.generalized_displacement;
    for pair in (COORDINATES - 4..COORDINATES).step_by(2)
    {
      let amplitude = (slosh[pair] * slosh[pair]
        + slosh[pair + 1] * slosh[pair + 1]).square_root();
      raise(&mut record.slosh_amplitude, amplitude, time);
    }
  }

  /// The command while the air steers: coast, entry and fall. Section 6 of the
  /// note.
  fn aerodynamic_law(
    &self,
    navigation: &NavigationState<T>,
    state: &VehicleState<T, COORDINATES>,
    memory: &mut MarsEntryMemory<T>,
    phase: MarsEntryPhase) -> FlightCommand<T>
  {
    let zero = T::zero();
    let period = self.entry_settings.control_period;
    let steers = phase != MarsEntryPhase::Coast;
    let falls = phase == MarsEntryPhase::Fall;
    let (mut wanted_bank, mut wanted_angle) =
      (zero, T::from_f64(FALL_ANGLE_OF_ATTACK));
    if !falls
    {
      let (command, entry) = entry_guidance(
        &self.entry_guidance, &self.environment.planet,
        &self.expected_atmosphere, &self.entry_vehicle, &self.site,
        navigation, &memory.entry);
      memory.entry = entry;
      memory.entry_has_ended = command.ended;
      wanted_bank = command.bank_angle;
      wanted_angle = command.angle_of_attack;
      let record = &mut memory.record;
      if record.last_bank_sign * entry.bank_sign < zero
      {
        record.bank_reversals += 1;
      }
      record.last_bank_sign = entry.bank_sign;
      if command.held_by_limits
      {
        record.held_by_limits_time = record.held_by_limits_time + period;
      }
    }
    if falls
    {
      self.watch_for_ignition(navigation, memory);
    }
    self.note(navigation, state, &mut memory.record);
    let air_velocity = &navigation.air_relative_velocity;
    if !(norm(air_velocity) > zero)
    {
      return FlightCommand::coast(AttitudeCommand::hold(navigation.quaternion));
    }
    if !steers
    {
      // Nothing turns the ship: the command waits where the ship is.
      memory.bank_angle =
        bank_angle(&navigation.quaternion, air_velocity, &navigation.position);
      memory.bank_rate = zero;
    }
    let (angle, bank) = (memory.angle_of_attack, memory.bank_angle);
    let (angle_rate, bank_rate) =
      (memory.angle_of_attack_rate, memory.bank_rate);
    let quaternion = attitude_from_wind_angles(
      air_velocity, &navigation.position, angle, bank);
    let distance = Self::attitude_distance(navigation, &quaternion);
    let (mut angle_acceleration, mut bank_acceleration) = (zero, zero);
    if steers
    {
      let record = &mut memory.record;
      if !record.flaps_take_over.happened
      {
        record.flaps_take_over = self.event(navigation);
        record.attitude_error_after_coast = distance;
      }
      if falls && !record.fall_begins.happened
      {
        record.fall_begins = self.event(navigation);
      }
      raise(&mut record.attitude_error, distance, navigation.time);
      // The shortest way round to the bank angle that is asked for, at a rate
      // from which the flaps can still stop the turn.
      let pressure = navigation.dynamic_pressure;
      let full_turn = T::from_f64(2.0) * T::pi();
      let wrapped = |x: T| x - full_turn * ((x + T::pi()) / full_turn).floor();
      let turn = approach(
        wrapped(wanted_bank - bank), bank_rate,
        (self.bank_authority * pressure)
          .minimum(T::from_f64(BANK_ACCELERATION)),
        T::from_f64(BANK_RATE), period);
      bank_acceleration = turn.acceleration;
      memory.bank_angle = wrapped(bank + turn.change);
      memory.bank_rate = turn.rate;
      let pitch = approach(
        wanted_angle - angle, angle_rate,
        (self.pitch_authority * pressure)
          .minimum(T::from_f64(BANK_ACCELERATION)),
        T::from_f64(PITCH_RATE), period);
      angle_acceleration = pitch.acceleration;
      memory.angle_of_attack = angle + pitch.change;
      memory.angle_of_attack_rate = pitch.rate;
    }
    // A turn of the bank angle is a rotation about the velocity, one of the
    // angle of attack a rotation about the body's y axis.
    let about = |bank: T, pitch: T| {
      [bank * angle.cosine(), pitch, bank * angle.sine()]
    };
    FlightCommand::coast(AttitudeCommand
    {
      quaternion,
      angular_velocity: about(bank_rate, angle_rate),
      angular_acceleration: about(bank_acceleration, angle_acceleration),
    })
  }

  /// Whether the landing burn must begin: section 7 of the note. It is asked in
  /// the fall only: above `ENTRY_END_SPEED` the propellant cannot stop the ship,
  /// so the air has to. While the air slows the ship more than its engines
  /// would, the answer is no. After that the burn is due when its prediction ends less than the margin
  /// above the ground. The turn takes the angle between the nose and the
  /// thrust over the rate at which the attitude loop turns.
  fn watch_for_ignition(
    &self,
    navigation: &NavigationState<T>,
    memory: &mut MarsEntryMemory<T>)
  {
    let burn = &self.burn;
    let drag = navigation.dynamic_pressure
      * self.entry_vehicle.lift_and_drag.drag(navigation.mach);
    let thrust = burn.first_engines.thrust(
      burn.first_throttle, navigation.ambient_pressure) / navigation.mass;
    if drag > thrust
    {
      memory.burn_is_due = false;
      return;
    }
    let planet = &self.environment.planet;
    let relative = relative_state(planet, &self.site, navigation);
    let descent_speed = -dot(&relative.velocity, &relative.up);
    let nose = matrix_vector_product(
      &rotation_matrix(&navigation.quaternion),
      &[T::one(), T::zero(), T::zero()]);
    let speed = norm(&relative.velocity);
    let angle = (-dot(&nose, &relative.velocity) / speed)
      .maximum(-T::one()).minimum(T::one()).arccosine();
    let turn_time = (angle / T::from_f64(LANDING_TURN_RATE))
      .maximum(self.landing_settings.control_period);
    let prediction = predict_landing_burn(
      &LandingBurn { turn_time, ..*burn }, planet, &self.expected_atmosphere, &self.site, navigation);
    memory.burn_is_due =
      landing_ignition(&prediction, descent_speed, self.ignition_margin);
  }

  /// The command of the landing burn.
  fn landing_law(
    &self,
    navigation: &NavigationState<T>,
    state: &VehicleState<T, COORDINATES>,
    memory: &mut MarsEntryMemory<T>) -> FlightCommand<T>
  {
    let zero = T::zero();
    let planet = &self.environment.planet;
    if !memory.landing.turned
    {
      // Until the nose has come round: the site, if the burn reaches it;
      // otherwise the place where the burn comes down by itself, at the
      // height of the site.
      memory.landing_site = self.site;
      let relative = relative_state(planet, &self.site, navigation);
      let natural = natural_displacement(&self.burn, &relative, navigation);
      let to_site = add_scaled(
        &relative.position, -dot(&relative.position, &relative.up),
        &relative.up);
      let from_site = add(&to_site, &natural);
      memory.record.natural_miss = norm(&from_site);
      if memory.record.natural_miss > T::from_f64(SITE_REACH)
      {
        let site = site_motion(planet, &self.site, navigation.time);
        let fixed = turned_about_spin_axis(
          &add(&site.position, &from_site),
          -planet.rotation_rate * navigation.time);
        let place = geodetic_position(planet, &fixed);
        let height = geodetic_position(planet, &self.site.position).altitude;
        memory.landing_site = LandingSite::new(
          planet, &GeodeticPosition { altitude: height, ..place });
      }
    }
    let relative = relative_state(planet, &memory.landing_site, navigation);
    let before = memory.landing;
    let (command, landing) = landing_guidance(
      &self.landing_guidance, &self.burn, &relative, navigation, &before);
    memory.landing = landing;
    let record = &mut memory.record;
    self.note(navigation, state, record);
    let period = self.landing_settings.control_period;
    if !record.ignition.happened
    {
      record.ignition = self.event(navigation);
      record.ignition_height = relative.height;
      let descent = -dot(&relative.velocity, &relative.up);
      record.ignition_descent_angle =
        (descent / norm(&relative.velocity)).arcsine();
      record.announced_miss = norm(&command.aim_offset);
    }
    if landing.turned && !record.turned.happened
    {
      record.turned = self.event(navigation);
    }
    if landing.second_engines && !record.engine_switch.happened
    {
      record.engine_switch = self.event(navigation);
    }
    if command.above_greatest_thrust
    {
      record.above_greatest_thrust_time =
        record.above_greatest_thrust_time + period;
    }
    if command.below_least_thrust
    {
      record.below_least_thrust_time = record.below_least_thrust_time + period;
    }
    if landing.turned
    {
      raise(
        &mut record.attitude_error,
        Self::attitude_distance(navigation, &command.quaternion),
        navigation.time);
    }
    let burns = if command.second_engines { &self.second_engines }
      else { &self.first_engines };
    let mut throttle = [zero; ENGINE_CAPACITY];
    for (value, &on) in throttle.iter_mut().zip(burns)
    {
      if on
      {
        *value = command.throttle;
      }
    }
    FlightCommand
    {
      attitude: AttitudeCommand::hold(command.quaternion),
      throttle,
    }
  }

  /// Whether the centre of mass is where it is when the ship stands.
  fn has_landed(
    &self,
    site: &LandingSite<T>,
    navigation: &NavigationState<T>) -> bool
  {
    let relative = relative_state(&self.environment.planet, site, navigation);
    !(relative.height > T::zero())
  }

  /// The ship as it is now, seen from the site.
  pub fn touchdown(
    &self,
    vehicle: &FlightVehicle<T, COORDINATES>,
    flight: &MarsEntryFlight<T>) -> MarsTouchdown<T>
  {
    let zero = T::zero();
    let state = &flight.state;
    let mass = mass_properties(
      vehicle, self.dispersions.dry_mass, &state.propellant);
    let rotation = rotation_matrix(&state.motion.quaternion);
    let center = center_of_mass(&mass, &state.motion, &rotation);
    let planet = &self.environment.planet;
    let aimed =
      site_motion(planet, &flight.memory.landing_site, state.time);
    let from_aim = subtract(&center.position, &aimed.position);
    let aim_miss =
      norm(&add_scaled(&from_aim, -dot(&from_aim, &aimed.up), &aimed.up));
    let site = site_motion(planet, &self.site, state.time);
    let position = subtract(&center.position, &site.position);
    let velocity = subtract(
      &center.velocity,
      &surface_frame_velocity(planet, &center.position));
    let height = dot(&from_aim, &aimed.up);
    let descent_speed = -dot(&velocity, &site.up);
    let nose = matrix_vector_product(
      &rotation, &[T::one(), zero, zero]);
    let least = vehicle.dry_tanks();
    let propellant_left = (0..vehicle.tanks.len())
      .fold(zero, |sum, tank| sum + state.propellant[tank] - least[tank]);
    MarsTouchdown
    {
      time: state.time,
      miss: norm(
        &add_scaled(&position, -dot(&position, &site.up), &site.up)),
      aim_miss,
      height,
      descent_speed,
      sideways_speed: norm(&add_scaled(&velocity, descent_speed, &site.up)),
      tilt: dot(&nose, &site.up).minimum(T::one()).arccosine(),
      angular_rate: norm(&state.motion.angular_velocity),
      mass: mass.integrals.mass,
      propellant_left,
    }
  }
}

/// Flies the mission on for at most `maximum_periods` control periods. A
/// flight cut into any number of calls has the same bits as one call.
pub fn fly_mars_entry<T: RealField>(
  vehicle: &FlightVehicle<T, COORDINATES>,
  plan: &MarsEntryPlan<T>,
  flight: &mut MarsEntryFlight<T>,
  recorder: &mut impl FlightRecorder<T, COORDINATES>,
  maximum_periods: usize) -> MarsEntryStatus
{
  let mut left = maximum_periods;
  loop
  {
    if flight.phase == MarsEntryPhase::Done
    {
      return flight.status;
    }
    let within = flight.state.control_periods % DENSITY_PERIODS;
    if within == 0
    {
      let altitude = geodetic_position(
        &plan.environment.planet, &flight.state.motion.position).altitude;
      flight.density_factor = plan.density_factor(altitude);
    }
    if left == 0
    {
      return MarsEntryStatus::Paused;
    }
    let periods = left.min((DENSITY_PERIODS - within) as usize);
    let mut dispersions = plan.dispersions;
    dispersions.density = dispersions.density * flight.density_factor;
    let before = flight.state.control_periods;
    let phase = flight.phase;
    let status = match phase
    {
      MarsEntryPhase::Coast => fly_phase(
        vehicle, &plan.environment, &plan.coast_settings, &dispersions,
        &mut flight.state,
        |navigation, state, memory: &mut MarsEntryMemory<T>| {
          plan.aerodynamic_law(navigation, state, memory, phase)
        },
        |navigation, _, _| {
          navigation.dynamic_pressure >= plan.flap_dynamic_pressure
        },
        &mut flight.memory, recorder, &mut flight.summary, periods),
      MarsEntryPhase::Entry | MarsEntryPhase::Fall => fly_phase(
        vehicle, &plan.environment,
        &plan.entry_settings_at(flight.memory.record.dynamic_pressure),
        &dispersions, &mut flight.state,
        |navigation, state, memory: &mut MarsEntryMemory<T>| {
          plan.aerodynamic_law(navigation, state, memory, phase)
        },
        |navigation, _, memory| {
          memory.burn_is_due
            || (phase == MarsEntryPhase::Entry && memory.entry_has_ended)
            || plan.has_landed(&plan.site, navigation)
            || (navigation.altitude > plan.ceiling_altitude
              && dot(&navigation.position, &navigation.velocity) > T::zero())
        },
        &mut flight.memory, recorder, &mut flight.summary, periods),
      MarsEntryPhase::Landing => fly_phase(
        vehicle, &plan.environment,
        &plan.landing_settings_with(vehicle, &flight.state.propellant),
        &dispersions,
        &mut flight.state,
        |navigation, state, memory: &mut MarsEntryMemory<T>| {
          plan.landing_law(navigation, state, memory)
        },
        |navigation, _, memory| {
          plan.has_landed(&memory.landing_site, navigation)
        },
        &mut flight.memory, recorder, &mut flight.summary, periods),
      MarsEntryPhase::Done => PhaseStatus::Ended,
    };
    left -= (flight.state.control_periods - before) as usize;
    match (status, flight.phase)
    {
      (PhaseStatus::Paused, _) => {}
      (PhaseStatus::Ended, MarsEntryPhase::Coast) =>
      {
        flight.phase = MarsEntryPhase::Entry;
      }
      (PhaseStatus::Ended, MarsEntryPhase::Entry | MarsEntryPhase::Fall) =>
      {
        // The centre of mass is above the ceiling; O is within the length of
        // the ship from it.
        let altitude = geodetic_position(
          &plan.environment.planet, &flight.state.motion.position).altitude;
        let margin = plan.heating_radius * T::from_f64(20.0);
        if altitude > plan.ceiling_altitude - margin
        {
          flight.phase = MarsEntryPhase::Done;
          flight.status = MarsEntryStatus::SkippedOut;
        }
        else if flight.memory.burn_is_due
        {
          flight.phase = MarsEntryPhase::Landing;
          flight.memory.landing = LandingMemory::new();
        }
        else if phase == MarsEntryPhase::Entry
          && flight.memory.entry_has_ended
        {
          flight.phase = MarsEntryPhase::Fall;
        }
        else
        {
          // On the ground without a burn.
          flight.phase = MarsEntryPhase::Done;
          flight.status = MarsEntryStatus::Touchdown;
        }
      }
      (PhaseStatus::Ended, _) =>
      {
        flight.phase = MarsEntryPhase::Done;
        flight.status = MarsEntryStatus::Touchdown;
      }
      (failure, _) =>
      {
        flight.phase = MarsEntryPhase::Done;
        flight.status = MarsEntryStatus::Failed(failure);
      }
    }
  }
}

/// The inertial energy of the centre of mass per mass, J/kg: kinetic less the
/// potential of the planet with its second zonal harmonic.
pub fn orbital_energy<T: RealField>(
  planet: &Planet<T>,
  position: &Vector3<T>,
  velocity: &Vector3<T>) -> T
{
  T::from_f64(0.5) * dot(velocity, velocity)
    - gravitational_potential(planet, position)
}

/// The angles at the interface between which the ship can be flown to the
/// ground. Section 4 of the note.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntryCorridor<T>
{
  /// rad: shallower than this, the ship leaves again even with all its lift
  /// down.
  pub shallowest: T,
  /// rad: steeper than this, a limit is passed even with all its lift up.
  pub steepest: T,
}

impl<T: RealField> MarsEntryPlan<T>
{
  /// Density in kg/m^3 of the expected air at an altitude in m above the
  /// areoid, and the speed in m/s and the Mach number at which the drag of the
  /// ship, in the attitude of the entry and at its mass there, equals its
  /// weight. Section 8 of the note.
  pub fn terminal_fall(&self, altitude: T) -> (T, T, T)
  {
    let air = self.expected_atmosphere
      .state_at_altitude(altitude_above_level_ellipsoid(altitude));
    let gravity = norm(&gravitational_acceleration(
      &self.environment.planet, &self.site.position));
    // The drag changes slowly with the Mach number: the sequence contracts.
    let mut speed = air.speed_of_sound;
    for _ in 0..40
    {
      let drag = self.entry_vehicle.lift_and_drag
        .drag(speed / air.speed_of_sound);
      speed = (T::from_f64(2.0) * gravity / (air.density * drag)).square_root();
    }
    (air.density, speed, speed / air.speed_of_sound)
  }

  /// The interface state turned to another flight-path angle in rad.
  fn interface_velocity_at(&self, flight_path_angle: T) -> Vector3<T>
  {
    let position = &self.interface_position;
    let up = scale(position, T::one() / norm(position));
    let level = closest_perpendicular(&up, &self.interface_velocity);
    scale(
      &add_scaled(
        &scale(&level, flight_path_angle.cosine()), flight_path_angle.sine(),
        &up),
      norm(&self.interface_velocity))
  }

  /// The corridor by the predictor of the entry guidance, between
  /// `shallow` and `steep` in rad, to `tolerance` in rad.
  pub fn entry_corridor(&self, shallow: T, steep: T, tolerance: T)
    -> EntryCorridor<T>
  {
    let half = T::from_f64(0.5);
    let guidance = &self.entry_guidance;
    let protection = EntryProtection
    {
      limits: guidance.limits,
      floor_altitude: guidance.bounds.floor_altitude,
      limit_time: guidance.limit_time,
      greatest_lift_fraction: guidance.least_bank_angle.cosine(),
    };
    let predict = |angle: T, lift_fraction: T| predict_entry(
      &self.environment.planet, &self.expected_atmosphere,
      &self.entry_vehicle, &guidance.bounds, &protection,
      &self.interface_position, &self.interface_velocity_at(angle),
      lift_fraction);
    let captured = |angle: T| matches!(
      predict(angle, guidance.greatest_bank_angle.cosine()).end,
      EntryEnd::SpeedReached | EntryEnd::FellShort);
    let bearable = |angle: T| {
      let flight = predict(angle, guidance.least_bank_angle.cosine());
      let limits = &guidance.limits;
      flight.peak_load_factor <= limits.load_factor
        && flight.peak_heat_flux <= limits.heat_flux
        && flight.peak_dynamic_pressure <= limits.dynamic_pressure
    };
    let boundary = |holds_when_steep: &dyn Fn(T) -> bool| {
      let (mut low, mut high) = (shallow, steep);
      while (low - high).absolute_value() > tolerance
      {
        let middle = half * (low + high);
        if holds_when_steep(middle) { high = middle } else { low = middle }
      }
      half * (low + high)
    };
    EntryCorridor
    {
      shallowest: boundary(&captured),
      steepest: boundary(&|angle| !bearable(angle)),
    }
  }
}

#[cfg(test)]
mod tests
{
  use std::sync::OnceLock;

  use cosmos_numerical::linear_algebra::fixed_size::hamilton_product;

  use super::*;
  use crate::simulation::{FlightSample, NoRecorder, TimeHistory};

  type Vector = Vector3<f64>;

  fn close(a: f64, b: f64, tolerance: f64) -> bool
  {
    (a - b).abs() <= tolerance * b.abs().max(1.0e-300)
  }

  fn mission() -> &'static MarsEntryMission<f64>
  {
    static MISSION: OnceLock<MarsEntryMission<f64>> = OnceLock::new();
    MISSION.get_or_init(|| {
      MarsEntryMission::nominal(&MarsEntryConfiguration::nominal()).unwrap()
    })
  }

  /// The nominal flight with every control period kept. All tests that need a
  /// whole flight share it.
  fn flown() -> &'static (MarsEntryFlight<f64>, TimeHistory<f64, COORDINATES>)
  {
    static FLOWN: OnceLock<(MarsEntryFlight<f64>, TimeHistory<f64, COORDINATES>)>
      = OnceLock::new();
    FLOWN.get_or_init(|| {
      let mission = mission();
      let mut flight = mission.start();
      let mut history = TimeHistory::new(1);
      fly_mars_entry(
        &mission.vehicle, &mission.plan, &mut flight, &mut history, usize::MAX);
      (flight, history)
    })
  }

  // -------------------------------------------------------------------------
  // The starting state and the pieces, in the ordinary suite
  // -------------------------------------------------------------------------

  /// Section 2 of the note: altitude, speed, angle, and the site ahead and to
  /// the right, measured back from the vectors with other formulas.
  #[test]
  fn the_interface_is_where_the_configuration_puts_it()
  {
    let configuration = MarsEntryConfiguration::<f64>::nominal();
    let plan = &mission().plan;
    let (r, v) = (&plan.interface_position, &plan.interface_velocity);
    let above_areoid = geodetic_position(&configuration.planet, r).altitude
      + cosmos_atmosphere::mars::LEVEL_ELLIPSOID_ABOVE_AREOID;
    assert!((above_areoid - 125.0e3).abs() < 1.0e-3, "{above_areoid}");
    assert!(close(norm(v), 7500.0, 1.0e-13));
    let sine = dot(r, v) / (norm(r) * norm(v));
    assert!((sine.asin() - INTERFACE_FLIGHT_PATH_ANGLE).abs() < 1.0e-13);

    let site = site_motion(&configuration.planet, &plan.site, 0.0).position;
    let radius = norm(&site);
    let angle = (dot(r, &site) / (norm(r) * radius)).acos();
    // Napier's rule: cos c = cos a cos b, legs along and across the track. The
    // interface lies along the normal of the ellipsoid, up to f sin 2 phi times
    // 125 km = 0.7 km from the radius: 5e-4 of the range.
    let along = INTERFACE_RANGE / radius;
    let across = INTERFACE_CROSS_RANGE / radius;
    assert!(close(angle, (along.cos() * across.cos()).acos(), 5.0e-4));
    // The site lies to the right: v x r points there.
    assert!(dot(&cross(v, r), &site) > 0.0);
  }

  /// The place of the interface moves by one deviation of the draw.
  #[test]
  fn a_draw_changes_the_state_and_the_factors_it_names()
  {
    let configuration = MarsEntryConfiguration::<f64>::nominal();
    let mut draw = MarsEntryDraw::none();
    draw.flight_path_angle = 2.0;
    draw.thrust = -1.5;
    draw.dry_mass = 1.0;
    let plan = MarsEntryMission::new(&configuration, &draw).unwrap().plan;
    let (r, v) = (&plan.interface_position, &plan.interface_velocity);
    let angle = (dot(r, v) / (norm(r) * norm(v))).asin();
    let expected = INTERFACE_FLIGHT_PATH_ANGLE + 0.4_f64.to_radians();
    assert!((angle - expected).abs() < 1.0e-13);
    assert!(close(plan.dispersions.thrust, 0.97, 1.0e-14));
    assert!(close(plan.dispersions.dry_mass, 1.01, 1.0e-14));
    assert_eq!(plan.dispersions.crossflow_drag, 1.0);
    assert!(plan.environment.wind.is_none());

    let one = MarsEntryDraw::<f64>::sample(7, 3);
    assert_eq!(one, MarsEntryDraw::sample(7, 3));
    assert_ne!(one, MarsEntryDraw::sample(7, 4));
    assert_ne!(one, MarsEntryDraw::sample(8, 3));
  }

  #[test]
  fn numbers_outside_their_range_are_refused()
  {
    type Change = fn(&mut MarsEntryConfiguration<f64>);
    let changes: [Change; 7] = [
      |c| c.loading.header_fill = 1.01,
      |c| c.loading.main_propellant = -1.0,
      |c| c.loading.main_propellant = 1.0e8,
      |c| c.loading.second_engines = 0,
      |c| c.loading.first_engines = 4,
      |c| c.interface.flight_path_angle = 0.1,
      |c| c.interface.range = f64::NAN,
    ];
    for (i, change) in changes.iter().enumerate()
    {
      let mut configuration = MarsEntryConfiguration::<f64>::nominal();
      change(&mut configuration);
      assert!(matches!(
        MarsEntryMission::nominal(&configuration),
        Err(MarsEntryError::OutOfRange(_))), "{i}");
    }
  }

  /// Section 3: about the flaps found, a little more angle of attack turns the
  /// nose down and a little less turns it up, and the moment between is zero.
  #[test]
  fn the_flaps_trim_the_ship_and_the_trim_is_stable()
  {
    let data = Starship::<f64>::version_3().unwrap();
    let mission = mission();
    let mass = mass_properties(
      &mission.vehicle, 1.0, &mission.plan.propellant);
    let center =
      scale(&mass.integrals.first_moment, 1.0 / mass.integrals.mass);
    let flaps = neutral_flaps(
      &data, &mission.plan.expected_atmosphere, &center, ENTRY_ANGLE_OF_ATTACK)
      .unwrap();
    assert_eq!((flaps[0], flaps[2]), (flaps[1], flaps[3]));
    assert!(close(flaps[0] + flaps[2], 2.0 * FLAP_MIDDLE, 1.0e-12));
    let parts = ship_aerodynamics(&data.ship, &data.unpublished).unwrap();
    let (environment, speed) = table_environment(
      &parts, &mission.plan.expected_atmosphere, AUTHORITY_MACH);
    let moment = |angle: f64| pitching_moment(
      &parts, &center, angle, speed, &flaps, &environment);
    let scale = moment(ENTRY_ANGLE_OF_ATTACK + 0.1).abs();
    assert!(moment(ENTRY_ANGLE_OF_ATTACK).abs() < 1.0e-9 * scale);
    assert!(moment(ENTRY_ANGLE_OF_ATTACK + 0.02) < 0.0);
    assert!(moment(ENTRY_ANGLE_OF_ATTACK - 0.02) > 0.0);
  }

  /// Section 6: rate and acceleration stay inside their limits, the angle
  /// comes to its target without passing it by more than one step, and the
  /// time is that of a trapezoidal rate profile and the settling at its end.
  #[test]
  fn the_bank_angle_approaches_its_target_within_the_limits()
  {
    let (acceleration, rate, period) = (0.02, 0.15, 0.02);
    let target = 2.0;
    let (mut angle, mut speed, mut time) = (0.0_f64, 0.0_f64, 0.0);
    while (target - angle).abs() > 0.02
    {
      let turn = approach(target - angle, speed, acceleration, rate, period);
      assert!(turn.acceleration.abs() <= acceleration * (1.0 + 1.0e-12));
      assert!(turn.rate.abs() <= rate * (1.0 + 1.0e-12));
      angle += turn.change;
      speed = turn.rate;
      time += period;
      assert!(angle <= target + 1.0e-3 && time < 60.0);
    }
    // At least the trapezoid, distance over rate plus rate over acceleration,
    // without the time in which its end covers the last 0.02 rad.
    let least = target / rate + rate / acceleration
      - (2.0 * 0.02 / acceleration).sqrt();
    assert!(time > least - 10.0 * period && time < least + 4.0 * BANK_SETTLING_TIME,
      "{time} {least}");
    let there = approach(-1.0, 0.0, acceleration, rate, period);
    let back = approach(1.0, 0.0, acceleration, rate, period);
    assert_eq!(there.change, -back.change);
  }

  /// Section 7: the rate of a long turn is what the attitude loop allows, and
  /// the cone of the landing law closes at half of it or slower.
  #[test]
  fn the_turn_rate_is_the_one_the_attitude_loop_allows()
  {
    let feedback = &mission().plan.landing_settings.controller.feedback;
    // In a steady turn k kappa = c omega.
    for axis in 0..3
    {
      let steady = feedback.proportional_gain()[axis]
        * feedback.error_saturation() / feedback.rate_gain()[axis];
      assert!(close(steady, LANDING_TURN_RATE, 1.0e-12), "{steady}");
    }
    assert!(LANDING_LAW[2] <= 0.6 * LANDING_TURN_RATE);
  }

  /// Section 8: at the terminal speed the drag carries the weight, thinner air
  /// makes it faster, and it is supersonic at every elevation of Mars where a
  /// ship may land.
  #[test]
  fn the_air_of_mars_does_not_make_the_ship_subsonic()
  {
    let plan = &mission().plan;
    let gravity = norm(&gravitational_acceleration(
      &plan.environment.planet, &plan.site.position));
    assert!(gravity > 3.69 && gravity < 3.76);
    let mut last = 0.0;
    for altitude in [-7.0e3, -3.9e3, 0.0, 2.0e3]
    {
      let (density, speed, mach) = plan.terminal_fall(altitude);
      let drag = 0.5 * density * speed * speed
        * plan.entry_vehicle.lift_and_drag.drag(mach);
      assert!(close(drag, gravity, 1.0e-9), "{altitude}: {drag}");
      assert!(speed > last && mach > 1.2, "{altitude}: {speed} {mach}");
      last = speed;
    }
  }

  #[test]
  fn the_interface_lies_inside_the_corridor()
  {
    let corridor = mission().plan.entry_corridor(-0.05, -0.45, 1.0e-4);
    assert!(corridor.shallowest > INTERFACE_FLIGHT_PATH_ANGLE);
    assert!(INTERFACE_FLIGHT_PATH_ANGLE > corridor.steepest);
    // About two degrees wide; the deviation of the draws is 0.2 degrees.
    let width = (corridor.shallowest - corridor.steepest).to_degrees();
    assert!(width > 1.5 && width < 2.6, "{width}");
  }

  #[test]
  fn only_a_soft_upright_touchdown_is_a_success()
  {
    let good = MarsTouchdown {
      time: 1.0, miss: 1.0e5, aim_miss: 0.0, height: 0.0, descent_speed: 5.0,
      sideways_speed: 1.0, tilt: 0.1, angular_rate: 0.0, mass: 1.0,
      propellant_left: 0.0 };
    let ended = MarsEntryStatus::Touchdown;
    assert!(good.is_success(&ended));
    assert!(!good.is_success(&MarsEntryStatus::SkippedOut));
    assert!(!good.is_success(
      &MarsEntryStatus::Failed(PhaseStatus::StateNotFinite)));
    for bad in [
      MarsTouchdown { descent_speed: 6.1, ..good },
      MarsTouchdown { descent_speed: f64::NAN, ..good },
      MarsTouchdown { sideways_speed: 6.1, ..good },
      MarsTouchdown { tilt: 0.22, ..good }]
    {
      assert!(!bad.is_success(&ended));
    }
  }

  /// A success leans less than a ship that would tip over on the edge of its
  /// skirt: the centre of mass must stay inside the hull's radius.
  #[test]
  fn a_ship_at_the_limit_of_the_tilt_stands_up_again()
  {
    let data = Starship::<f64>::version_3().unwrap();
    let vehicle = &mission().vehicle;
    let drained = mass_properties(vehicle, 1.0, &vehicle.dry_tanks());
    let height = drained.integrals.first_moment[0] / drained.integrals.mass
      + data.ship.gimbal_plane_height;
    let tipping = (data.ship.radius / height).atan();
    assert!(SUCCESS_TILT < tipping, "{} deg", tipping.to_degrees());
  }

  /// A pause changes no bit, wherever it falls.
  #[test]
  fn a_flight_in_pieces_has_the_bits_of_one_in_a_piece()
  {
    let mission = mission();
    let mut whole = mission.start();
    let mut pieces = whole;
    let status = fly_mars_entry(
      &mission.vehicle, &mission.plan, &mut whole, &mut NoRecorder, 57);
    assert_eq!(status, MarsEntryStatus::Paused);
    for periods in [1, 9, 13, 0, 34]
    {
      fly_mars_entry(
        &mission.vehicle, &mission.plan, &mut pieces, &mut NoRecorder, periods);
    }
    assert_eq!(whole, pieces);
  }

  // -------------------------------------------------------------------------
  // Whole flights: a few seconds in release, minutes without optimization.
  // cargo test --release -p cosmos_flight mars_entry -- --ignored
  // -------------------------------------------------------------------------

  /// Section 9: what the nominal flight must reach. The bounds hold for 2, 4, 8
  /// and 16 steps in a period, which land 1.0 to 6.2 km from the site, leaning 9
  /// to 12 degrees: the end of a flight depends on the last digits, so tighter
  /// ones would test the machine. With the 2 steps in use it is a success.
  #[test]
  #[ignore = "a whole flight: run in release"]
  fn the_nominal_flight_lands()
  {
    let (flight, _) = flown();
    let end = mission().plan.touchdown(&mission().vehicle, flight);
    println!("success {} {end:?}", end.is_success(&flight.status));
    assert_eq!(flight.status, MarsEntryStatus::Touchdown);
    assert!(end.descent_speed <= SUCCESS_DESCENT_SPEED, "{end:?}");
    assert!(end.sideways_speed <= SUCCESS_SIDEWAYS_SPEED, "{end:?}");
    assert!(end.tilt <= 15.0_f64.to_radians(), "{end:?}");
    assert!(end.miss < 1.0e4 && end.height.abs() < 0.2, "{end:?}");
    assert!(end.propellant_left > 1.0e4, "{end:?}");
    // SpaceX, 2017: over 99 percent of the energy goes into the air.
    let start = &flown().1.samples[0].navigation;
    let speed = norm(&start.air_relative_velocity);
    let light = flight.memory.record.ignition.airspeed;
    assert!(1.0 - (light / speed).powi(2) > 0.99);
  }

  /// Limits: 5 g is SpaceX's statement of 2017 for the entry; the gimbal has
  /// 15 deg and 20 deg/s on each of two axes (Starship note); the slosh mass
  /// cannot pass the wall at 4.5 m; the bending moment that brings a skin of
  /// 3 mm without pressure to 205 MPa, pi R^2 t sigma, is an ESTIMATE, and so
  /// are the limits on dynamic pressure and heat flux.
  #[test]
  #[ignore = "a whole flight: run in release"]
  fn the_peaks_stay_inside_their_limits()
  {
    let (flight, _) = flown();
    let (summary, record) = (&flight.summary, &flight.memory.record);
    assert!(summary.dynamic_pressure.value < DYNAMIC_PRESSURE_LIMIT);
    assert!(record.heat_flux.value < HEAT_FLUX_LIMIT);
    let gravity = 9.80665;
    assert!(summary.lateral_specific_force.value < 5.0 * gravity);
    assert!(summary.axial_specific_force.value < 5.0 * gravity);
    let yield_moment =
      core::f64::consts::PI * 4.5 * 4.5 * 0.003 * 205.0e6;
    assert!(summary.bending_moment.value < 0.5 * yield_moment);
    let both_axes = 2.0_f64.sqrt() * (1.0 + 1.0e-9);
    assert!(record.gimbal_angle.value <= 15.0_f64.to_radians() * both_axes);
    assert!(record.gimbal_rate.value <= 20.0_f64.to_radians() * both_axes);
    assert!(record.slosh_amplitude.value <= 4.5 * (1.0 + 1.0e-3));
  }

  /// The heat flux of the record against the formula of Sutton and Graves with
  /// the usual constant for Mars, 1.9e-4 kg^(1/2)/m, from the history.
  #[test]
  #[ignore = "a whole flight: run in release"]
  fn the_heat_flux_is_that_of_the_formula()
  {
    let (flight, history) = flown();
    let flux = |sample: &FlightSample<f64, COORDINATES>| {
      let speed = norm(&sample.navigation.air_relative_velocity);
      let density =
        2.0 * sample.navigation.dynamic_pressure / (speed * speed);
      1.9e-4 * (density / 4.5).sqrt() * speed.powi(3)
    };
    let greatest = history.samples.iter().map(flux).fold(0.0, f64::max);
    let record = &flight.memory.record;
    assert!(close(record.heat_flux.value, greatest, 0.02), "{greatest}");
    let load: f64 = history.samples.windows(2)
      .map(|pair| flux(&pair[0])
        * (pair[1].navigation.time - pair[0].navigation.time)).sum();
    assert!(close(record.heat_load, load, 0.02), "{load}");
  }

  /// Propellant gone from the tanks is the integral of the flow, and so is the
  /// mass that the ship has lost.
  #[test]
  #[ignore = "a whole flight: run in release"]
  fn the_propellant_used_is_the_integral_of_the_flow()
  {
    let (flight, history) = flown();
    let samples = &history.samples;
    let integral: f64 = samples.windows(2)
      .map(|pair| 0.5 * (pair[0].mass_flow + pair[1].mass_flow)
        * (pair[1].navigation.time - pair[0].navigation.time)).sum();
    let used = flight.summary.propellant_used;
    // The trapezoids miss the corners of the throttle.
    assert!(close(integral, used, 2.0e-3), "{integral} {used}");
    let (first, last) = (&samples[0], &samples[samples.len() - 1]);
    let lost = first.mass - last.mass;
    assert!((lost - used).abs() < last.mass_flow * 0.02 + 1.0, "{lost} {used}");
    let tanks: f64 = (0..4).map(|tank| {
      mission().plan.propellant[tank] - flight.state.propellant[tank]
    }).sum();
    assert!(close(tanks, used, 1.0e-9), "{tanks} {used}");
  }

  /// The work of thrust and air on the centre of mass is the change of its
  /// orbital energy, and their moment about the axis of the planet the change
  /// of its angular momentum about it: gravity with J2 has a potential and is
  /// the same all around the axis. Both integrals are trapezoids over the
  /// control periods of what an accelerometer reads.
  #[test]
  #[ignore = "a whole flight: run in release"]
  fn energy_and_angular_momentum_budgets_close()
  {
    let samples = &flown().1.samples;
    let planet = &mission().plan.environment.planet;
    let push = |sample: &FlightSample<f64, COORDINATES>| -> Vector {
      matrix_vector_product(
        &rotation_matrix(&sample.state.motion.quaternion),
        &sample.specific_force)
    };
    let power = |s: &FlightSample<f64, COORDINATES>| dot(&push(s), &s.velocity);
    let moment = |s: &FlightSample<f64, COORDINATES>|
      cross(&s.position, &push(s))[2];
    let (mut work, mut turn) = (0.0, 0.0);
    for pair in samples.windows(2)
    {
      let step = pair[1].navigation.time - pair[0].navigation.time;
      work += 0.5 * step * (power(&pair[0]) + power(&pair[1]));
      turn += 0.5 * step * (moment(&pair[0]) + moment(&pair[1]));
    }
    let (first, last) = (&samples[0], &samples[samples.len() - 1]);
    let energy = |s: &FlightSample<f64, COORDINATES>|
      orbital_energy(planet, &s.position, &s.velocity);
    let change = energy(last) - energy(first);
    assert!(change < -2.6e7 && change > -2.9e7, "{change}");
    assert!(close(work, change, 1.0e-4), "work {work} energy {change}");
    let spin = |s: &FlightSample<f64, COORDINATES>|
      cross(&s.position, &s.velocity)[2];
    let change = spin(last) - spin(first);
    assert!(close(turn, change, 1.0e-4), "moment {turn} change {change}");
  }

  /// The first 50 s, the flaps at work for half of them, with 2, 4 and 8 steps
  /// in a period: the angular velocity converges between the third and the
  /// fourth order, and the position to the rounding of a number of 3.5e6 m.
  /// This does NOT hold for the whole flight: from about 100 s on the loop
  /// makes kilometres out of such differences, section 9 of the note.
  #[test]
  #[ignore = "2500 control periods three times: run in release"]
  fn half_the_step_changes_the_entry_by_the_order_of_the_method()
  {
    let motion = |steps: usize| {
      let mut configuration = MarsEntryConfiguration::<f64>::nominal();
      configuration.steps_per_period = steps;
      let mission = MarsEntryMission::nominal(&configuration).unwrap();
      let mut flight = mission.start();
      fly_mars_entry(
        &mission.vehicle, &mission.plan, &mut flight, &mut NoRecorder, 2500);
      assert_eq!(flight.phase, MarsEntryPhase::Entry);
      flight.state.motion
    };
    assert_eq!(mission().plan.entry_settings.steps_per_period, 2);
    let flights = [2, 4, 8].map(motion);
    let difference = |i: usize| (
      norm(&subtract(&flights[i].position, &flights[i + 1].position)),
      norm(&subtract(
        &flights[i].angular_velocity, &flights[i + 1].angular_velocity)));
    let (first, second) = (difference(0), difference(1));
    assert!(first.0 < 1.0e-5 && second.0 < 1.0e-5, "{first:?} {second:?}");
    let ratio = first.1 / second.1;
    assert!(ratio > 8.0 && ratio < 20.0, "{ratio}");
  }

  /// Twenty flights of the seed in the configuration. The limits of a success
  /// were fixed before they were flown; 13 met them. Every flight must at least
  /// come to the ground with a finite state.
  #[test]
  #[ignore = "twenty flights: run in release"]
  fn most_dispersed_flights_land()
  {
    let configuration = MarsEntryConfiguration::<f64>::nominal();
    let ends: Vec<_> = std::thread::scope(|scope| {
      let handles: Vec<_> = (0..20).map(|number| scope.spawn(move || {
        let mission =
          MarsEntryMission::dispersed(&configuration, number).unwrap();
        let mut flight = mission.start();
        fly_mars_entry(
          &mission.vehicle, &mission.plan, &mut flight, &mut NoRecorder,
          usize::MAX);
        (flight.status, mission.plan.touchdown(&mission.vehicle, &flight))
      })).collect();
      handles.into_iter().map(|handle| handle.join().unwrap()).collect()
    });
    for (number, (status, end)) in ends.iter().enumerate()
    {
      assert_eq!(*status, MarsEntryStatus::Touchdown, "{number}");
      assert!(end.descent_speed.is_finite() && end.tilt.is_finite());
    }
    let successes =
      ends.iter().filter(|(status, end)| end.is_success(status)).count();
    assert!(successes >= 11, "{successes} of 20");
  }
}
