//! Starship's way down at the Earth: from the entry interface at 120 km to
//! the ground, as four phases of the flight simulation.
//!
//! 1. *Coast*: the air is too thin for the flaps; assumed jets hold the
//!    attitude of the entry law.
//! 2. *Entry*: 60 degrees of angle of attack held by the four flaps, range by
//!    the size of the bank angle, cross-range by its sign.
//! 3. *Glide*: below the end speed of the entry the ship falls on its belly.
//!    Its flaps cannot hold it level against the suction on its nose, so it
//!    glides toward the site.
//! 4. *Landing*: three sea-level engines on header-tank propellant turn the
//!    ship and brake it, two of them set it down.
//!
//! A scenario adds no physics. The laws are those of `guidance::descent`, the
//! vehicle is that of `starship`, and `fly_phase` flies them. What is new here
//! is derived in `documents/derivations/ShipEntryFlight.md`: the heating of
//! the windward side, the state at the interface from an orbit, the trim of
//! the flaps against Mach number, and the budgets that check a flight.
//!
//! C++ twin, host and device: `Cosmos/Source/Flight/Scenarios/ShipEntry.h`.

use cosmos_aerodynamics::environment::AerodynamicEnvironment;
use cosmos_atmosphere::earth::us_standard_atmosphere_1976;
use cosmos_atmosphere::planet::{
  east_north_up, position_from_geodetic, surface_frame_velocity,
  GeodeticPosition, Planet};
use cosmos_atmosphere::planetary_atmosphere::{
  AtmosphereState, PlanetaryAtmosphere};
use cosmos_atmosphere::wind::{
  kennedy_launch_wind, EarthTurbulence, KennedySurfaceWind,
  LogarithmicSurfaceLayer, TurbulenceSeverity, WindPercentile,
  KENNEDY_LAUNCH_PEAK_WIND, REFERENCE_WIND_HEIGHT};
use cosmos_dynamics::attitude_control::{
  AttitudeCommand, AttitudeControlError, PulsedJets, ENGINE_CAPACITY};
use cosmos_dynamics::flexible_body::FlexibleState;
use cosmos_numerical::field::RealField;
use cosmos_numerical::interpolation::fixed_table::FixedTable;
use cosmos_numerical::interpolation::knots::TableError;
use cosmos_numerical::linear_algebra::fixed_size::{
  add_scaled, cross, dot, hamilton_product, conjugate,
  matrix_vector_product, norm, rotation_matrix, scale, subtract,
  transpose_vector_product, Vector3};
use cosmos_numerical::random::RandomStream;

use crate::guidance::attitude_reference::{
  attitude_from_wind_angles, closest_perpendicular};
use crate::guidance::descent::belly_flop::{
  falling_body_guidance, glide_fall_miss, BellyFlopGuidance, BellyFlopMemory,
  FallingBody};
use crate::guidance::descent::crossflow_drag::CrossflowDrag;
use crate::guidance::descent::entry_corridor::{
  heat_flux_coefficient, EntryLimits, AIR_HEAT_TRANSFER_COEFFICIENT};
use crate::guidance::descent::entry_guidance::{
  entry_guidance, EntryGuidance, EntryMemory};
use crate::guidance::descent::entry_prediction::{EntryBounds, EntryVehicle};
use crate::guidance::descent::landing_burn::{
  landing_ignition, predict_landing_burn, LandingBurn};
use crate::guidance::descent::landing_guidance::{
  landing_guidance, LandingGuidance, LandingMemory};
use crate::guidance::descent::landing_site::{relative_state, LandingSite};
use crate::guidance::descent::lift_and_drag::LiftAndDrag;
use crate::guidance::descent::DescentError;
use crate::guidance::navigation_state::NavigationState;
use crate::simulation::control::navigation_state;
use crate::simulation::loads::center_of_mass;
use crate::simulation::{
  fly_phase, mass_properties, AerodynamicParts, AttitudeController,
  EffectorSettings,
  FeedSelection, FlightCommand, FlightDispersions, FlightEnvironment,
  FlightRecorder, FlightSample, FlightSummary, FlightVehicle,
  NavigationErrors, Peak, PhaseSettings, PhaseStatus, TurbulenceModel,
  VehicleState, SURFACE_CAPACITY};
use crate::starship::aerodynamic_shape::{rigid_load, ship_aerodynamics};
use crate::starship::data::ControlData;
use crate::starship::linear_stability::{
  attitude_controller, highest_angular_frequency};
use crate::starship::structure::STRUCTURAL_COORDINATES;
use crate::starship::vehicle::{
  ship_tank_indices, Starship, STAGE_COORDINATES};
use crate::starship::StarshipError;

/// Generalized coordinates of the ship alone.
pub const SHIP_COORDINATES: usize = STAGE_COORDINATES;

/// Knots of the tables against Mach number and speed.
pub const TABLE_CAPACITY: usize = 8;

/// The four flaps in the order of the vehicle: forward on -y and +y, aft on
/// -y and +y.
pub const FLAP_COUNT: usize = 4;

/// Heat flux on the stagnation line of an unswept cylinder over that on the
/// stagnation point of a sphere of the same radius: the constants 1.29e-4 and
/// 1.83e-4 of Tauber, NASA TP-2914, equations (41) and (40), pp. 6-7. The
/// theory of equal velocity gradients gives 1/sqrt(2).
pub const CYLINDER_HEATING_RATIO: f64 = 1.29 / 1.83;

/// The loss of recovery enthalpy with sweep in Tauber's equation (41):
/// `1 - 0.18 sin^2(sweep)`.
pub const SWEEP_HEATING_LOSS: f64 = 0.18;

/// Stefan-Boltzmann constant, W/(m^2 K^4), exact in the SI of 2019.
pub const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;

/// Roughness length of the coastal flats around the pad, m: the upper end of
/// NASA's range for sand (NASA/TM-2008-215633, Table 2-21).
pub const ROUGHNESS_LENGTH: f64 = 1.0e-3;

/// Standard gravity, m/s^2, in which load factors are counted.
pub const STANDARD_GRAVITY: f64 = 9.806_65;

/// The nominal flight: no dispersion, and the wind of the environment does not
/// blow.
pub fn still_air<T: RealField>() -> FlightDispersions<T>
{
  FlightDispersions { wind: T::zero(), ..FlightDispersions::none() }
}

/// The channel of the random stream from which this scenario draws its
/// dispersions, and the one it hands to the turbulence. A choice.
pub const DISPERSION_CHANNEL: u32 = 0x5e17;
pub const TURBULENCE_CHANNEL: u32 = 0x5e18;

/// W/m^2 on the windward stagnation line of a cylinder at an angle of attack,
/// with a cold wall: equation (2.2) of the note, Tauber's (41) with the
/// constant of the stagnation point taken from `coefficient` (kg^(1/2)/m, of
/// `heat_flux_coefficient`). `radius` of the cylinder in m, `density` in
/// kg/m^3, `speed` in m/s, `angle_of_attack` in rad between the axis and the
/// wind. The sweep of the axis is 90 degrees less that angle.
pub fn swept_cylinder_heat_flux<T: RealField>(
  coefficient: T,
  radius: T,
  density: T,
  speed: T,
  angle_of_attack: T) -> T
{
  let sweep_sine = angle_of_attack.cosine();
  let sweep_cosine = angle_of_attack.sine().absolute_value();
  T::from_f64(CYLINDER_HEATING_RATIO) * coefficient
    * (density / radius).square_root() * speed * speed * speed
    * (T::one() - T::from_f64(SWEEP_HEATING_LOSS) * sweep_sine * sweep_sine)
    * sweep_cosine
}

/// m, the radius of the sphere whose stagnation point is heated like the
/// stagnation line of a cylinder of `radius` m at `angle_of_attack` rad:
/// equation (2.3). The entry law counts its heat flux on a nose radius.
pub fn equivalent_nose_radius<T: RealField>(radius: T, angle_of_attack: T) -> T
{
  let sweep_sine = angle_of_attack.cosine();
  let factor = T::from_f64(CYLINDER_HEATING_RATIO)
    * (T::one() - T::from_f64(SWEEP_HEATING_LOSS) * sweep_sine * sweep_sine)
    * angle_of_attack.sine().absolute_value();
  radius / (factor * factor)
}

/// W/m^2 that a wall of a temperature in K and an emissivity radiates:
/// equation (2.4).
pub fn radiated_heat_flux<T: RealField>(temperature: T, emissivity: T) -> T
{
  let square = temperature * temperature;
  emissivity * T::from_f64(STEFAN_BOLTZMANN) * square * square
}

/// N m, at which the bare skin of a cylinder buckles in bending when no
/// pressure and no stiffener helps it: equation (10.1) of the note, after
/// NASA/SP-8007-2020/REV 2, equations (8), (14), (15). `radius` and
/// `thickness` in m, their ratio at most 1500; `youngs_modulus` in Pa,
/// Poisson's ratio 0.3.
pub fn skin_buckling_moment<T: RealField>(
  radius: T,
  thickness: T,
  youngs_modulus: T) -> T
{
  let slenderness = (radius / thickness).square_root() / T::from_f64(16.0);
  let knockdown = T::one()
    - T::from_f64(0.731) * (T::one() - (-slenderness).exponential());
  let stress = T::from_f64(0.605) * knockdown * youngs_modulus * thickness
    / radius;
  T::pi() * radius * radius * thickness * stress
}

/// K, of a wall that radiates what it receives: the inverse of
/// [`radiated_heat_flux`].
pub fn radiative_equilibrium_temperature<T: RealField>(
  heat_flux: T,
  emissivity: T) -> T
{
  (heat_flux / (emissivity * T::from_f64(STEFAN_BOLTZMANN)))
    .square_root().square_root()
}

/// Speed in m/s and flight-path angle in rad, negative on the way down, at a
/// radius between periapsis and apoapsis of an orbit about a point mass:
/// equations (3.1), (3.2), from energy and angular momentum. Radii in m from
/// the centre, `gravitational_parameter` in m^3/s^2. `None` when the radius
/// is not on the orbit or the radii are out of order.
///
/// A private helper until the scenarios share one: orbit elements belong to
/// `scenarios::mission`.
fn descent_from_orbit<T: RealField>(
  gravitational_parameter: T,
  apoapsis_radius: T,
  periapsis_radius: T,
  radius: T) -> Option<(T, T)>
{
  let two = T::from_f64(2.0);
  if !(periapsis_radius > T::zero() && apoapsis_radius >= periapsis_radius
    && radius >= periapsis_radius && radius <= apoapsis_radius
    && apoapsis_radius.is_finite())
  {
    return None;
  }
  let semi_major_axis = (apoapsis_radius + periapsis_radius) / two;
  let speed = (gravitational_parameter
    * (two / radius - T::one() / semi_major_axis)).square_root();
  let momentum = (two * gravitational_parameter * apoapsis_radius
    * periapsis_radius / (apoapsis_radius + periapsis_radius)).square_root();
  let cosine = (momentum / (radius * speed)).minimum(T::one());
  Some((speed, -cosine.arccosine()))
}

/// The ship at one Mach number, held at one angle of attack by its flaps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShipTrim<T>
{
  pub mach: T,
  /// rad
  pub angle_of_attack: T,
  /// rad, of both forward flaps. Zero is extended.
  pub forward_deflection: T,
  /// rad, of both aft flaps.
  pub aft_deflection: T,
  /// m^2, lift over dynamic pressure.
  pub lift_area: T,
  /// m^2, drag over dynamic pressure.
  pub drag_area: T,
}

/// The rigid ship in a stream at an angle of attack, with the forward flaps
/// folded by `forward` rad and the aft ones by `sum - forward`: pitching
/// moment about the centre of mass in N m, lift and drag in N.
fn symmetric_load<T: RealField>(
  parts: &AerodynamicParts<T>,
  center_of_mass: &Vector3<T>,
  environment: &AerodynamicEnvironment<T>,
  speed: T,
  angle_of_attack: T,
  forward: T,
  sum: T) -> [T; 3]
{
  let (sine, cosine) = (angle_of_attack.sine(), angle_of_attack.cosine());
  let velocity = [speed * cosine, T::zero(), speed * sine];
  let aft = sum - forward;
  let load = rigid_load(
    parts, &velocity, &[forward, forward, aft, aft], environment);
  let moment = load.about(&center_of_mass.map(|x| -x)).moment[1];
  let drag = -(load.force[0] * cosine + load.force[2] * sine);
  let lift = load.force[0] * sine - load.force[2] * cosine;
  [moment, lift, drag]
}

/// The skin as the simulation takes it: the recovery temperature of a
/// turbulent layer, at most the hottest that the vehicle allows.
fn skin_environment<T: RealField>(
  parts: &AerodynamicParts<T>,
  air: &AtmosphereState<T>,
  speed: T) -> AerodynamicEnvironment<T>
{
  let mut environment =
    AerodynamicEnvironment::with_insulated_wall(*air, speed);
  environment.wall_temperature =
    environment.wall_temperature.minimum(parts.maximum_wall_temperature);
  environment
}

/// The pair of deflections with the sum `deflection_sum` (rad) at which the
/// pitching moment about `center_of_mass` (m) vanishes at `angle_of_attack`
/// (rad) and `speed` (m/s) in the air `air`: equation (4.1) of the note, by
/// bisection, which the fall of the moment with the forward deflection allows.
/// `None` when no such pair lies between the stops, zero and the sum.
pub fn trimmed_ship<T: RealField>(
  parts: &AerodynamicParts<T>,
  center_of_mass: &Vector3<T>,
  air: &AtmosphereState<T>,
  speed: T,
  angle_of_attack: T,
  deflection_sum: T) -> Option<ShipTrim<T>>
{
  let zero = T::zero();
  let environment = skin_environment(parts, air, speed);
  let load = |forward: T| symmetric_load(
    parts, center_of_mass, &environment, speed, angle_of_attack, forward,
    deflection_sum);
  let (mut below, mut above) = (zero, deflection_sum);
  if !(load(below)[0] >= zero && load(above)[0] <= zero)
  {
    return None;
  }
  for _ in 0..TRIM_BISECTIONS
  {
    let middle = (below + above) / T::from_f64(2.0);
    if load(middle)[0] > zero { below = middle } else { above = middle }
  }
  let forward = (below + above) / T::from_f64(2.0);
  let [_, lift, drag] = load(forward);
  let pressure = T::from_f64(0.5) * air.density * speed * speed;
  Some(ShipTrim {
    mach: speed / air.speed_of_sound,
    angle_of_attack,
    forward_deflection: forward,
    aft_deflection: deflection_sum - forward,
    lift_area: lift / pressure,
    drag_area: drag / pressure,
  })
}

/// Bisections of the trim: the deflection to 80 degrees / 2^40.
pub const TRIM_BISECTIONS: usize = 40;

/// What the flaps can add to the torque of the air about the centre of mass,
/// as angular accelerations in rad/s^2: the least over the two signs of the
/// greatest torque about an axis among the sixteen settings with every flap
/// at a stop, less the torque at trim, over the inertia about that axis.
/// Equation (4.3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlapAuthority<T>
{
  pub roll: T,
  /// Nose up.
  pub pitch_up: T,
  pub pitch_down: T,
  pub yaw: T,
}

/// See [`FlapAuthority`]. `inertia` is that about the centre of mass on the
/// three body axes, kg m^2; `largest_deflection` the stop, rad.
#[allow(clippy::too_many_arguments)]
pub fn flap_authority<T: RealField>(
  parts: &AerodynamicParts<T>,
  center_of_mass: &Vector3<T>,
  inertia: &Vector3<T>,
  air: &AtmosphereState<T>,
  speed: T,
  trim: &ShipTrim<T>,
  largest_deflection: T) -> FlapAuthority<T>
{
  let zero = T::zero();
  let environment = skin_environment(parts, air, speed);
  let alpha = trim.angle_of_attack;
  let velocity = [speed * alpha.cosine(), zero, speed * alpha.sine()];
  let torque = |deflections: &[T; FLAP_COUNT]| {
    rigid_load(parts, &velocity, deflections, &environment)
      .about(&center_of_mass.map(|x| -x)).moment
  };
  let (forward, aft) = (trim.forward_deflection, trim.aft_deflection);
  let at_trim = torque(&[forward, forward, aft, aft]);
  let mut greatest = [zero; 3];
  let mut least = [zero; 3];
  for corner in 0..(1 << FLAP_COUNT)
  {
    let deflections = core::array::from_fn(|flap| {
      if corner >> flap & 1 == 1 { largest_deflection } else { zero }
    });
    let change = subtract(&torque(&deflections), &at_trim);
    for axis in 0..3
    {
      greatest[axis] = greatest[axis].maximum(change[axis]);
      least[axis] = least[axis].minimum(change[axis]);
    }
  }
  let both = |axis: usize| greatest[axis].minimum(-least[axis]) / inertia[axis];
  FlapAuthority {
    roll: both(0),
    // y = z x x with z to windward, so a positive moment about y raises the
    // nose and the angle of attack.
    pitch_up: greatest[1] / inertia[1],
    pitch_down: -least[1] / inertia[1],
    yaw: both(2),
  }
}

/// The state at the entry interface, in the orbit plane that the site and the
/// approach azimuth fix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntryInterface<T>
{
  /// m above the ellipsoid.
  pub altitude: T,
  /// m/s, inertial.
  pub speed: T,
  /// rad, of the inertial velocity above the local horizontal: negative.
  pub flight_path_angle: T,
  /// m over the ground from the point below the interface to the site.
  pub range: T,
  /// m, by which the start lies to the left of the great circle that arrives
  /// at the site with the approach azimuth.
  pub cross_range: T,
}

impl<T: RealField> EntryInterface<T>
{
  fn is_valid(&self) -> bool
  {
    self.speed > T::zero() && self.altitude > T::zero()
      && self.range >= T::zero()
      && self.flight_path_angle.absolute_value() < T::one()
      && self.cross_range.is_finite()
      && (self.speed + self.altitude + self.range).is_finite()
  }
}

/// Every choice of this scenario that is not a property of the vehicle. The
/// note, section 9, gives the reason for each.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShipEntryDesign<T: RealField>
{
  /// rad, held from the interface to the end speed.
  pub angle_of_attack: T,
  /// rad, forward plus aft deflection of the trim that is the flaps' neutral.
  pub deflection_sum: T,
  /// rad, before the entry law has made its first prediction.
  pub first_bank_angle: T,
  pub least_bank_angle: T,
  pub greatest_bank_angle: T,
  /// m/s relative to the air, at which the entry law hands over.
  pub end_speed: T,
  /// m, floor and ceiling of the entry prediction.
  pub floor_altitude: T,
  pub ceiling_altitude: T,
  /// m, half the width of the cross-range corridor at the end speed, and how
  /// much it grows per m/s above it.
  pub corridor_width: T,
  pub corridor_growth: T,
  /// Pa, limit of the entry law.
  pub guided_dynamic_pressure: T,
  /// Of 9.80665 m/s^2, limit of the entry law.
  pub guided_load_factor: T,
  /// K, the hottest that the windward tiles may get, and their emissivity.
  pub wall_temperature_limit: T,
  pub emissivity: T,
  /// s, time constant of the approach to a limit.
  pub limit_time: T,
  /// s, between two predictions of the entry law.
  pub update_period: T,
  /// m before the site at which the entry is to end.
  pub final_range: T,
  /// Pa, the dynamic pressure from which the flaps fly the ship.
  pub flap_dynamic_pressure: T,
  /// N m about roll, pitch and yaw, of the assumed attitude jets, and their
  /// shortest pulse in s.
  pub jet_torque: Vector3<T>,
  pub jet_minimum_pulse: T,
  /// The attitude loop on flaps and jets, with the rates (rad/s) and angular
  /// accelerations (rad/s^2) that an error may ask for.
  pub aerodynamic_gains: ControlData<T>,
  pub entry_rate: Vector3<T>,
  pub entry_acceleration: Vector3<T>,
  pub glide_rate: Vector3<T>,
  pub glide_acceleration: Vector3<T>,
  /// rad, the least angle of attack of the glide, and the least deflection
  /// that its trim leaves the forward flaps.
  pub glide_least_angle: T,
  pub glide_flap_margin: T,
  /// rad, the tilt of the glide from which the miss is counted.
  pub glide_reference_tilt: T,
  /// s, the response time of the glide above and below the speed of sound:
  /// long while there is much speed to lose, short to arrive.
  pub glide_response_times: [T; 2],
  /// m, by which the flown burn ends short of the predicted one, measured on
  /// the nominal flight: the glide aims this far beyond the site.
  pub burn_shortfall: T,
  /// rad, of the fall.
  pub glide_heading_threshold: T,
  /// Engines that end the burn, from the first centre engine on.
  pub second_engine_count: usize,
  /// m/s, at which they take over from all three.
  pub switch_speed: T,
  pub first_throttle: T,
  pub second_throttle: T,
  /// s, and the throttle of the three engines meanwhile.
  pub turn_time: T,
  pub turn_throttle: T,
  /// m/s downward at touchdown.
  pub touchdown_speed: T,
  /// m, at which the predicted burn is to end above the site.
  pub ignition_margin: T,
  /// rad, rad, rad/s, s, rad: the parameters of the landing law.
  pub landing_tilt: T,
  pub touchdown_tilt: T,
  pub tilt_rate: T,
  pub least_time_to_go: T,
  pub alignment_angle: T,
  /// The attitude loop on the engines.
  pub landing_gains: ControlData<T>,
  pub landing_rate: T,
  pub landing_acceleration: T,
  /// s, between two commands.
  pub control_period: T,
  /// Integration steps in a control period, in the air and on the engines.
  pub aerodynamic_steps: usize,
  pub landing_steps: usize,
  /// s of mission time after which a phase is given up.
  pub latest_time: T,
}

/// One standard deviation of everything that differs between flights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DispersionSpread<T>
{
  pub density: T,
  pub thrust: T,
  pub specific_impulse: T,
  pub dry_mass: T,
  pub aerodynamic_force: T,
  pub crossflow_drag: T,
  /// Mean and deviation of the factor on the wind of the environment. The
  /// factor is not negative.
  pub mean_wind: T,
  pub wind: T,
  /// Whether the turbulence of the environment blows.
  pub turbulence: bool,
  /// m and m/s on every axis of navigation; rad and rad/s on every body axis.
  pub navigation_position: T,
  pub navigation_velocity: T,
  pub navigation_attitude: T,
  pub navigation_rate: T,
  /// m/s, rad, m, m at the interface.
  pub interface_speed: T,
  pub interface_angle: T,
  pub interface_range: T,
  pub interface_cross_range: T,
}

/// The mission as plain data: where, from where, how, and what varies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShipEntryConfiguration<T: RealField>
{
  pub environment: FlightEnvironment<T>,
  /// Where the ship is to stand.
  pub site: GeodeticPosition<T>,
  /// rad from north to east, of the flight over the ground at the site.
  pub approach_azimuth: T,
  pub interface: EntryInterface<T>,
  pub design: ShipEntryDesign<T>,
  pub spread: DispersionSpread<T>,
  /// Of the campaign: flight `i` draws from trajectory `i` of this seed.
  pub seed: u64,
}

/// Why a mission could not be built.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ShipEntryError
{
  Starship(StarshipError),
  Descent(DescentError<f64>),
  Table(TableError<f64>),
  Jets(AttitudeControlError),
  /// The flaps do not trim the ship at the Mach number and the angle of attack
  /// in rad.
  NoTrim { mach: f64, angle_of_attack: f64 },
  /// The integration step is too long for the highest frequency, rad/s.
  StepTooLong { angular_frequency: f64 },
  /// The named number of the configuration is outside its domain.
  OutOfRange(&'static str),
}

impl From<StarshipError> for ShipEntryError
{
  fn from(error: StarshipError) -> Self { Self::Starship(error) }
}

impl From<DescentError<f64>> for ShipEntryError
{
  fn from(error: DescentError<f64>) -> Self { Self::Descent(error) }
}

impl From<TableError<f64>> for ShipEntryError
{
  fn from(error: TableError<f64>) -> Self { Self::Table(error) }
}

/// The phases of the flight, in their order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShipEntryPhase
{
  Coast,
  Entry,
  Glide,
  Landing,
  /// The centre of mass has come down to its height over the site.
  Landed,
}

impl ShipEntryPhase
{
  /// Position among the flown phases; `Landed` counts as the fifth.
  pub fn index(self) -> usize
  {
    match self
    {
      Self::Coast => 0,
      Self::Entry => 1,
      Self::Glide => 2,
      Self::Landing => 3,
      Self::Landed => 4,
    }
  }
}

/// Phases that are flown.
pub const PHASE_COUNT: usize = 4;

/// How a call of [`fly_ship_entry`] came back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShipEntryStatus
{
  /// The allowed number of control periods is flown. Call again.
  Paused,
  Landed,
  /// A phase ended otherwise than by its end condition. A flight whose state
  /// ran away ends here, and counts as failed.
  Failed { phase: ShipEntryPhase, status: PhaseStatus },
}

/// The fall, as tables against Mach number: section 6 of the note.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlideTables<T: RealField>
{
  /// rad, the lean of the force of the air toward the nose.
  pub force_lean: FixedTable<T, TABLE_CAPACITY>,
  /// rad, the greatest angle of attack that the flaps hold with their margin.
  pub greatest_angle: FixedTable<T, TABLE_CAPACITY>,
  /// rad, the least angle of attack that is flown.
  pub least_angle: T,
  /// rad
  pub reference_tilt: T,
}

impl<T: RealField> GlideTables<T>
{
  /// The falling body at a Mach number: equation (6.2). The tilts are those
  /// that keep the angle of attack between its least and its greatest, and
  /// the reference is moved into their range.
  pub fn body_at(&self, mach: T) -> FallingBody<T>
  {
    let right_angle = T::pi() / T::from_f64(2.0);
    let lean = self.force_lean.value(mach);
    let least = right_angle + lean - self.greatest_angle.value(mach);
    let greatest = right_angle + lean - self.least_angle;
    FallingBody {
      force_lean: lean,
      least_tilt: least,
      greatest_tilt: greatest,
      reference_tilt: self.reference_tilt.maximum(least).minimum(greatest),
    }
  }
}

/// A flight at one instant, for the table of events.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlightPoint<T>
{
  /// s
  pub time: T,
  /// m
  pub altitude: T,
  /// m over the ground of the ellipsoid to the site, straight.
  pub distance_to_site: T,
  /// m/s relative to the air.
  pub airspeed: T,
  pub mach: T,
  /// Pa
  pub dynamic_pressure: T,
  /// rad
  pub angle_of_attack: T,
  /// kg
  pub mass: T,
}

/// What the scenario watches besides the summary of the simulation. Plain
/// data; it goes from call to call with the flight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShipEntryRecord<T: RealField>
{
  /// The first instant of every phase that has begun.
  pub phase_start: [Option<FlightPoint<T>>; PHASE_COUNT],
  /// W/m^2 on the windward stagnation line, cold wall, and J/m^2 by the
  /// trapezoidal rule.
  pub heat_flux: Peak<T>,
  pub heat_load: T,
  /// rad and rad/s, the greatest of any engine that burns.
  pub gimbal_angle: Peak<T>,
  pub gimbal_rate: Peak<T>,
  /// m, the greatest displacement of a slosh mass from the axis while the
  /// slosh model holds, and while the liquid is held.
  pub free_slosh: Peak<T>,
  pub held_slosh: Peak<T>,
  /// rad between the attitude that is asked for and the one that is flown,
  /// per phase.
  pub attitude_error: [Peak<T>; PHASE_COUNT],
  /// rad, the greatest sideslip in the air (above `flap_dynamic_pressure`).
  pub sideslip: Peak<T>,
  /// s during which some flap is commanded to a stop.
  pub flap_stop_time: T,
  /// N m s of the jets, per phase.
  pub jet_impulse: [T; PHASE_COUNT],
  /// Of the last sample, for the trapezoid.
  last_heat_flux: Option<Peak<T>>,
}

impl<T: RealField> ShipEntryRecord<T>
{
  /// Before the flight.
  pub fn new() -> Self
  {
    let none = Peak { value: T::zero(), time: T::zero() };
    Self {
      phase_start: [None; PHASE_COUNT],
      heat_flux: none,
      heat_load: T::zero(),
      gimbal_angle: none,
      gimbal_rate: none,
      free_slosh: none,
      held_slosh: none,
      attitude_error: [none; PHASE_COUNT],
      sideslip: none,
      flap_stop_time: T::zero(),
      jet_impulse: [T::zero(); PHASE_COUNT],
      last_heat_flux: None,
    }
  }
}

impl<T: RealField> Default for ShipEntryRecord<T>
{
  fn default() -> Self { Self::new() }
}

fn raise<T: RealField>(peak: &mut Peak<T>, value: T, time: T)
{
  if value > peak.value
  {
    *peak = Peak { value, time };
  }
}

/// What the laws remember, and what the scenario counts in them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShipEntryMemory<T: RealField>
{
  pub entry: EntryMemory<T>,
  /// None before the first call of the glide.
  pub glide: Option<BellyFlopMemory<T>>,
  pub landing: LandingMemory<T>,
  pub bank_reversals: u32,
  /// Control periods in which the limits of the entry held the bank angle,
  /// and in which the glide was at an end of its tilt.
  pub limited_periods: u32,
  pub saturated_periods: u32,
}

/// One flight, from the interface on. Plain data: a flight can stop after any
/// control period and go on from this.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShipEntryFlight<T: RealField, const N: usize>
{
  pub phase: ShipEntryPhase,
  pub state: VehicleState<T, N>,
  pub memory: ShipEntryMemory<T>,
  pub summary: FlightSummary<T>,
  pub record: ShipEntryRecord<T>,
}

/// The mission, ready to fly: the vehicle, its surroundings, the laws with
/// their tables, and the settings of every phase.
#[derive(Clone, Debug)]
pub struct ShipEntryMission<T: RealField, const N: usize>
{
  pub vehicle: FlightVehicle<T, N>,
  pub environment: FlightEnvironment<T>,
  /// Where the centre of mass of the standing ship is.
  pub site: LandingSite<T>,
  /// The nominal flight at the interface.
  pub start: ShipEntryFlight<T, N>,
  pub entry_guidance: EntryGuidance<T, TABLE_CAPACITY>,
  pub entry_vehicle: EntryVehicle<T, TABLE_CAPACITY>,
  /// Pa
  pub flap_dynamic_pressure: T,
  /// Above and below the speed of sound.
  pub glide_guidance: [BellyFlopGuidance<T>; 2],
  /// m
  pub burn_shortfall: T,
  pub glide: GlideTables<T>,
  pub burn: LandingBurn<T>,
  pub landing_guidance: LandingGuidance<T>,
  /// m
  pub ignition_margin: T,
  /// Which engines make the first and the second set of the burn.
  pub first_engines: [bool; ENGINE_CAPACITY],
  pub second_engines: [bool; ENGINE_CAPACITY],
  pub settings: [PhaseSettings<T>; PHASE_COUNT],
  /// m, of the hull, and kg^(1/2)/m: for the heat flux.
  pub hull_radius: T,
  pub heat_flux_coefficient: T,
  /// N m, [`skin_buckling_moment`] of the hull at the temperature of a tank
  /// wall without cold propellant.
  pub skin_buckling_moment: T,
  /// The coordinates of the slosh masses, `[y, z]` per tank.
  pub slosh_coordinates: [[usize; 2]; 2],
  /// The design it was made from.
  pub design: ShipEntryDesign<T>,
  pub interface: EntryInterface<T>,
  pub spread: DispersionSpread<T>,
  pub seed: u64,
}

/// Feeds the record of the scenario and passes every sample on.
struct Observer<'a, T: RealField, const N: usize, R>
{
  mission: &'a ShipEntryMission<T, N>,
  phase: usize,
  record: &'a mut ShipEntryRecord<T>,
  inner: &'a mut R,
}

impl<T, const N: usize, R> FlightRecorder<T, N> for Observer<'_, T, N, R>
where
  T: RealField,
  R: FlightRecorder<T, N>,
{
  fn record(&mut self, sample: &FlightSample<T, N>)
  {
    let (zero, two) = (T::zero(), T::from_f64(2.0));
    let mission = self.mission;
    let navigation = &sample.navigation;
    let time = sample.state.time;
    let airspeed = norm(&navigation.air_relative_velocity);
    let angle_of_attack = sample.aerodynamic_angles.angle_of_attack;
    let record = &mut *self.record;
    if record.phase_start[self.phase].is_none()
    {
      let relative =
        relative_state(&mission.environment.planet, &mission.site, navigation);
      record.phase_start[self.phase] = Some(FlightPoint {
        time,
        distance_to_site: norm(&add_scaled(
          &relative.position, -relative.height, &relative.up)),
        altitude: navigation.altitude,
        airspeed,
        mach: navigation.mach,
        dynamic_pressure: navigation.dynamic_pressure,
        angle_of_attack,
        mass: sample.mass,
      });
    }

    // Equation (2.2), with the density that dynamic pressure and airspeed
    // give.
    let heat_flux = if airspeed > zero
    {
      swept_cylinder_heat_flux(
        mission.heat_flux_coefficient, mission.hull_radius,
        two * navigation.dynamic_pressure / (airspeed * airspeed), airspeed,
        angle_of_attack)
    }
    else
    {
      zero
    };
    raise(&mut record.heat_flux, heat_flux, time);
    if let Some(last) = &record.last_heat_flux
    {
      record.heat_load = record.heat_load
        + (last.value + heat_flux) / two * (time - last.time);
    }
    record.last_heat_flux = Some(Peak { value: heat_flux, time });

    for (engine, gimbal) in sample.state.gimbal.iter().enumerate()
    {
      if sample.command.throttle[engine] > zero
      {
        raise(&mut record.gimbal_angle,
          gimbal.pitch.absolute_value().maximum(gimbal.yaw.absolute_value()),
          time);
        raise(&mut record.gimbal_rate,
          gimbal.pitch_rate.absolute_value()
            .maximum(gimbal.yaw_rate.absolute_value()),
          time);
      }
    }
    let displacement = &sample.state.motion.generalized_displacement;
    for [y, z] in mission.slosh_coordinates
    {
      let size = (displacement[y] * displacement[y]
        + displacement[z] * displacement[z]).square_root();
      let peak = if sample.slosh_is_held { &mut record.held_slosh }
        else { &mut record.free_slosh };
      raise(peak, size, time);
    }

    let error = hamilton_product(
      &conjugate(&sample.command.attitude.quaternion), &navigation.quaternion);
    let sine = (error[1] * error[1] + error[2] * error[2]
      + error[3] * error[3]).square_root();
    raise(&mut record.attitude_error[self.phase],
      two * sine.arctangent_2(error[0].absolute_value()), time);
    if navigation.dynamic_pressure >= mission.flap_dynamic_pressure
    {
      raise(&mut record.sideslip,
        sample.aerodynamic_angles.sideslip.absolute_value(), time);
    }

    let period = mission.settings[self.phase].control_period;
    if let Some(aerodynamics) = &mission.vehicle.aerodynamics
    {
      let at_stop = aerodynamics.surfaces.iter()
        .zip(&sample.effectors.deflection)
        .any(|(surface, &deflection)| {
          deflection <= surface.actuator.lower_stop()
            || deflection >= surface.actuator.upper_stop()
        });
      if at_stop && mission.settings[self.phase].effectors.uses_surfaces
      {
        record.flap_stop_time = record.flap_stop_time + period;
      }
    }
    record.jet_impulse[self.phase] = record.jet_impulse[self.phase]
      + period * norm(&sample.effectors.jet_couple);
    self.inner.record(sample);
  }
}

/// What navigation would say of a state without its errors: the truth of the
/// centre of mass.
pub fn true_navigation<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  environment: &FlightEnvironment<T>,
  dispersions: &FlightDispersions<T>,
  state: &VehicleState<T, N>) -> NavigationState<T>
{
  let mass = mass_properties(vehicle, dispersions.dry_mass, &state.propellant);
  let rotation = rotation_matrix(&state.motion.quaternion);
  let center = center_of_mass(&mass, &state.motion, &rotation);
  let turbulence = dispersions.turbulence.as_ref().map(|_| &state.turbulence);
  let condition = environment.condition_at(
    dispersions, turbulence, &center.position, &center.velocity);
  navigation_state(
    vehicle, state, mass.integrals.mass, &center, &condition,
    &NavigationErrors::none())
}

/// The ship where its flight ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Touchdown<T>
{
  /// s
  pub time: T,
  /// m, of the centre of mass above the point where it is to rest.
  pub height: T,
  /// m, horizontal, from that point.
  pub miss: T,
  /// m/s, downward and over the ground.
  pub descent_speed: T,
  pub sideways_speed: T,
  /// rad, between the nose and the vertical.
  pub tilt: T,
  /// rad/s
  pub angular_rate: T,
  /// kg, what the header tanks still hold that the engines can burn at their
  /// mixture ratio.
  pub usable_propellant: T,
  /// kg
  pub mass: T,
}

/// What a landing must meet to count: all of it stated before any dispersed
/// flight was flown. Note, section 10.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandingCriteria<T>
{
  /// m
  pub miss: T,
  /// m/s
  pub descent_speed: T,
  pub sideways_speed: T,
  /// rad
  pub tilt: T,
  /// rad/s
  pub angular_rate: T,
}

/// The limits that the peaks of a flight must stay inside. Each is sourced or
/// marked as an estimate where it is given a value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlightLimits<T>
{
  /// Pa
  pub dynamic_pressure: T,
  /// Of 9.80665 m/s^2, across the axis and along it.
  pub lateral_load_factor: T,
  pub axial_load_factor: T,
  /// W/m^2, cold wall, on the windward stagnation line.
  pub heat_flux: T,
  /// N m
  pub bending_moment: T,
  /// rad and rad/s
  pub gimbal_angle: T,
  pub gimbal_rate: T,
  /// m, of a slosh mass while the slosh model holds.
  pub slosh_displacement: T,
}

/// A flight that is over, judged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShipEntryOutcome<T: RealField>
{
  pub status: ShipEntryStatus,
  pub touchdown: Touchdown<T>,
  pub summary: FlightSummary<T>,
  pub record: ShipEntryRecord<T>,
  pub memory: ShipEntryMemory<T>,
}

impl<T: RealField> ShipEntryOutcome<T>
{
  /// The names of what the landing fails to meet; empty for a landing that
  /// counts.
  pub fn landing_shortfalls(
    &self,
    criteria: &LandingCriteria<T>) -> Vec<&'static str>
  {
    let mut found = Vec::new();
    if self.status != ShipEntryStatus::Landed
    {
      found.push("not landed");
      return found;
    }
    let end = &self.touchdown;
    for (value, limit, name) in [
      (end.miss, criteria.miss, "miss"),
      (end.descent_speed, criteria.descent_speed, "descent speed"),
      (end.sideways_speed, criteria.sideways_speed, "sideways speed"),
      (end.tilt, criteria.tilt, "tilt"),
      (end.angular_rate, criteria.angular_rate, "angular rate")]
    {
      if !(value <= limit)
      {
        found.push(name);
      }
    }
    if !(end.usable_propellant >= T::zero())
    {
      found.push("propellant");
    }
    found
  }

  /// The names of the peaks that are outside their limits.
  pub fn exceeded_limits(&self, limits: &FlightLimits<T>) -> Vec<&'static str>
  {
    let gravity = T::from_f64(STANDARD_GRAVITY);
    let (summary, record) = (&self.summary, &self.record);
    [
      (summary.dynamic_pressure.value, limits.dynamic_pressure,
        "dynamic pressure"),
      (summary.lateral_specific_force.value / gravity,
        limits.lateral_load_factor, "lateral load"),
      (summary.axial_specific_force.value / gravity,
        limits.axial_load_factor, "axial load"),
      (record.heat_flux.value, limits.heat_flux, "heat flux"),
      (summary.bending_moment.value, limits.bending_moment, "bending moment"),
      (record.gimbal_angle.value, limits.gimbal_angle, "gimbal angle"),
      (record.gimbal_rate.value, limits.gimbal_rate, "gimbal rate"),
      (record.free_slosh.value, limits.slosh_displacement, "slosh"),
    ].into_iter()
      .filter(|(value, limit, _)| !(*value <= *limit))
      .map(|(_, _, name)| name)
      .collect()
  }
}

impl<T: RealField, const N: usize> ShipEntryMission<T, N>
{
  /// The throttles of the engines of one set, the others off.
  fn throttles(
    &self,
    second_engines: bool,
    throttle: T) -> [T; ENGINE_CAPACITY]
  {
    let burns = if second_engines { &self.second_engines }
      else { &self.first_engines };
    core::array::from_fn(|i| if burns[i] { throttle } else { T::zero() })
  }

  /// The atmosphere that the laws predict with: the nominal one, with every
  /// density times what the vehicle measures over what the nominal one has at
  /// its altitude, equation (5.1). The density follows from the dynamic
  /// pressure and the airspeed of navigation. Below `flap_dynamic_pressure`
  /// nothing is measured and the nominal atmosphere is taken.
  pub fn measured_atmosphere(
    &self,
    navigation: &NavigationState<T>) -> PlanetaryAtmosphere<T>
  {
    let nominal = &self.environment.atmosphere;
    let air = &navigation.air_relative_velocity;
    if !(navigation.dynamic_pressure >= self.flap_dynamic_pressure)
    {
      return *nominal;
    }
    let density =
      T::from_f64(2.0) * navigation.dynamic_pressure / dot(air, air);
    let expected = nominal.state_at_altitude(navigation.altitude).density;
    // The multiplier is refused only when it is not finite: over a vacuum.
    nominal.with_density_multiplier(density / expected).unwrap_or(*nominal)
  }

  /// The command of the entry law, in the coast and in the entry.
  fn entry_command(
    &self,
    navigation: &NavigationState<T>,
    memory: &mut ShipEntryMemory<T>) -> FlightCommand<T>
  {
    let (command, next) = entry_guidance(
      &self.entry_guidance, &self.environment.planet,
      &self.measured_atmosphere(navigation), &self.entry_vehicle, &self.site,
      navigation, &memory.entry);
    if memory.entry.bank_sign != T::zero()
      && next.bank_sign != memory.entry.bank_sign
    {
      memory.bank_reversals += 1;
    }
    memory.limited_periods += u32::from(command.held_by_limits);
    memory.entry = next;
    FlightCommand::coast(AttitudeCommand::hold(command.quaternion))
  }

  /// The command of the glide: section 6 of the note.
  fn glide_command(
    &self,
    navigation: &NavigationState<T>,
    memory: &mut ShipEntryMemory<T>) -> FlightCommand<T>
  {
    let planet = &self.environment.planet;
    let relative = relative_state(planet, &self.site, navigation);
    let body = self.glide.body_at(navigation.mach);
    let mut miss = glide_fall_miss(
      &self.burn, &body, planet, &self.measured_atmosphere(navigation),
      &self.site, navigation);
    // Equation (6.3): the predicted end belongs beyond the site.
    let to_site = add_scaled(
      &scale(&relative.position, -T::one()), relative.height, &relative.up);
    let distance = norm(&to_site);
    if distance > T::zero()
    {
      miss = add_scaled(&miss, self.burn_shortfall / distance, &to_site);
    }
    let guidance =
      &self.glide_guidance[usize::from(navigation.mach < T::one())];
    let known = memory.glide
      .unwrap_or(BellyFlopMemory::new(navigation, &relative.up));
    let (command, next) = falling_body_guidance(
      guidance, &body, &relative, navigation, &miss, &known);
    memory.glide = Some(next);
    memory.saturated_periods += u32::from(command.at_greatest_tilt);
    FlightCommand::coast(AttitudeCommand::hold(command.quaternion))
  }

  /// The command of the landing burn.
  fn landing_command(
    &self,
    navigation: &NavigationState<T>,
    memory: &mut ShipEntryMemory<T>) -> FlightCommand<T>
  {
    let relative =
      relative_state(&self.environment.planet, &self.site, navigation);
    let (command, next) = landing_guidance(
      &self.landing_guidance, &self.burn, &relative, navigation,
      &memory.landing);
    memory.landing = next;
    FlightCommand {
      attitude: AttitudeCommand::hold(command.quaternion),
      throttle: self.throttles(command.second_engines, command.throttle),
    }
  }

  /// Whether the burn has to begin now: equation (7.4) of the guidance note.
  fn burn_is_due(&self, navigation: &NavigationState<T>) -> bool
  {
    let planet = &self.environment.planet;
    let relative = relative_state(planet, &self.site, navigation);
    let prediction = predict_landing_burn(
      &self.burn, planet, &self.measured_atmosphere(navigation), &self.site,
      navigation);
    landing_ignition(
      &prediction, -dot(&relative.velocity, &relative.up),
      self.ignition_margin)
  }

  /// The ship at the end of a flight, without the errors of navigation.
  pub fn touchdown(
    &self,
    dispersions: &FlightDispersions<T>,
    state: &VehicleState<T, N>) -> Touchdown<T>
  {
    let navigation =
      true_navigation(&self.vehicle, &self.environment, dispersions, state);
    let relative =
      relative_state(&self.environment.planet, &self.site, &navigation);
    let up = &relative.up;
    let across = |vector: &Vector3<T>|
      norm(&add_scaled(vector, -dot(vector, up), up));
    let nose = matrix_vector_product(
      &rotation_matrix(&state.motion.quaternion),
      &[T::one(), T::zero(), T::zero()]);
    let one = T::one();
    // What burns until the first header tank is empty.
    let engine = &self.vehicle.engines[0];
    let feed = &engine.landing_feed;
    let ratio = engine.engine.mixture_ratio;
    let least = self.vehicle.dry_tanks();
    let oxygen =
      state.propellant[feed.oxidizer_tank] - least[feed.oxidizer_tank];
    let fuel = state.propellant[feed.fuel_tank] - least[feed.fuel_tank];
    Touchdown {
      time: state.time,
      height: relative.height,
      miss: across(&relative.position),
      descent_speed: -dot(&relative.velocity, up),
      sideways_speed: across(&relative.velocity),
      tilt: dot(&nose, up).maximum(-one).minimum(one).arccosine(),
      angular_rate: norm(&state.motion.angular_velocity),
      usable_propellant: (oxygen * (one + one / ratio))
        .minimum(fuel * (one + ratio)),
      mass: navigation.mass,
    }
  }

  /// The flight when it is over.
  pub fn outcome(
    &self,
    status: ShipEntryStatus,
    dispersions: &FlightDispersions<T>,
    flight: &ShipEntryFlight<T, N>) -> ShipEntryOutcome<T>
  {
    ShipEntryOutcome {
      status,
      touchdown: self.touchdown(dispersions, &flight.state),
      summary: flight.summary,
      record: flight.record,
      memory: flight.memory,
    }
  }
}

/// Flies the mission on, for at most `maximum_periods` control periods.
///
/// `flight` holds everything that lasts: a flight cut into any number of calls
/// has the same bits as one call. A status other than `Paused` is final;
/// calling again returns it again and changes nothing.
pub fn fly_ship_entry<T, const N: usize, R>(
  mission: &ShipEntryMission<T, N>,
  dispersions: &FlightDispersions<T>,
  flight: &mut ShipEntryFlight<T, N>,
  recorder: &mut R,
  maximum_periods: usize) -> ShipEntryStatus
where
  T: RealField,
  R: FlightRecorder<T, N>,
{
  let planet = &mission.environment.planet;
  let mut left = maximum_periods;
  loop
  {
    let phase = flight.phase;
    if phase == ShipEntryPhase::Landed
    {
      return ShipEntryStatus::Landed;
    }
    let index = phase.index();
    let before = flight.state.control_periods;
    let mut observer = Observer {
      mission, phase: index, record: &mut flight.record, inner: recorder };
    let settings = &mission.settings[index];
    let status = match phase
    {
      ShipEntryPhase::Coast => fly_phase(
        &mission.vehicle, &mission.environment, settings, dispersions,
        &mut flight.state,
        |navigation, _, memory: &mut ShipEntryMemory<T>|
          mission.entry_command(navigation, memory),
        |navigation, _, _|
          navigation.dynamic_pressure >= mission.flap_dynamic_pressure,
        &mut flight.memory, &mut observer, &mut flight.summary, left),
      ShipEntryPhase::Entry => fly_phase(
        &mission.vehicle, &mission.environment, settings, dispersions,
        &mut flight.state,
        |navigation, _, memory: &mut ShipEntryMemory<T>|
          mission.entry_command(navigation, memory),
        |navigation, _, _| {
          !(norm(&navigation.air_relative_velocity)
            > mission.entry_guidance.bounds.end_speed)
        },
        &mut flight.memory, &mut observer, &mut flight.summary, left),
      ShipEntryPhase::Glide => fly_phase(
        &mission.vehicle, &mission.environment, settings, dispersions,
        &mut flight.state,
        |navigation, _, memory: &mut ShipEntryMemory<T>|
          mission.glide_command(navigation, memory),
        |navigation, _, _| mission.burn_is_due(navigation),
        &mut flight.memory, &mut observer, &mut flight.summary, left),
      ShipEntryPhase::Landing | ShipEntryPhase::Landed => fly_phase(
        &mission.vehicle, &mission.environment, settings, dispersions,
        &mut flight.state,
        |navigation, _, memory: &mut ShipEntryMemory<T>|
          mission.landing_command(navigation, memory),
        |navigation, _, _| {
          !(relative_state(planet, &mission.site, navigation).height
            > T::zero())
        },
        &mut flight.memory, &mut observer, &mut flight.summary, left),
    };
    left -= (flight.state.control_periods - before) as usize;
    match status
    {
      PhaseStatus::Ended =>
      {
        flight.phase = match phase
        {
          ShipEntryPhase::Coast => ShipEntryPhase::Entry,
          ShipEntryPhase::Entry => ShipEntryPhase::Glide,
          ShipEntryPhase::Glide => ShipEntryPhase::Landing,
          _ => ShipEntryPhase::Landed,
        };
      }
      PhaseStatus::Paused => return ShipEntryStatus::Paused,
      other => return ShipEntryStatus::Failed { phase, status: other },
    }
  }
}

/// The nominal design of this scenario. Every number is a choice or an
/// estimate; the note, section 9, says which and why.
impl ShipEntryDesign<f64>
{
  pub fn nominal() -> Self
  {
    let degrees = f64::to_radians;
    Self {
      // Where the flaps stand in the middle of their travel: section 4.
      angle_of_attack: degrees(60.0),
      deflection_sum: degrees(80.0),
      first_bank_angle: 0.8,
      least_bank_angle: 0.2,
      greatest_bank_angle: 2.6,
      end_speed: 700.0,
      floor_altitude: 15.0e3,
      ceiling_altitude: 130.0e3,
      corridor_width: 1.0e3,
      corridor_growth: 8.0,
      // ESTIMATE: above the 7.3 to 9.6 kPa that the webcasts imply.
      guided_dynamic_pressure: 12.0e3,
      // The 2 g across the axis of the payload guide.
      guided_load_factor: 2.0,
      // Tiles of the kind of the Shuttle's: 1260 C. The emissivity is an
      // ESTIMATE.
      wall_temperature_limit: 1533.0,
      emissivity: 0.85,
      limit_time: 20.0,
      update_period: 5.0,
      final_range: 31.5e3,
      flap_dynamic_pressure: 200.0,
      // ASSUMPTION: no thrust of the ship's jets is public.
      jet_torque: [3.0e4, 3.0e5, 3.0e5],
      jet_minimum_pulse: 0.0,
      aerodynamic_gains: ControlData {
        natural_frequency: 0.5, damping_ratio: 0.8, low_pass_frequency: 12.0,
        low_pass_damping: 0.8,
      },
      entry_rate: [0.2; 3],
      entry_acceleration: [0.1; 3],
      glide_rate: [0.05; 3],
      glide_acceleration: [0.1, 0.03, 0.03],
      glide_least_angle: degrees(60.0),
      glide_flap_margin: degrees(15.0),
      glide_reference_tilt: 0.46,
      glide_response_times: [15.0, 5.0],
      burn_shortfall: 140.0,
      glide_heading_threshold: 0.02,
      second_engine_count: 2,
      switch_speed: 30.0,
      first_throttle: 0.6,
      second_throttle: 0.6,
      turn_time: 8.0,
      turn_throttle: 0.45,
      touchdown_speed: 1.0,
      ignition_margin: 150.0,
      landing_tilt: 0.9,
      touchdown_tilt: 0.0,
      tilt_rate: 0.065,
      least_time_to_go: 3.0,
      alignment_angle: 0.3,
      landing_gains: ControlData::ship_at_landing(),
      landing_rate: 0.5,
      landing_acceleration: 0.8,
      control_period: 0.02,
      aerodynamic_steps: 2,
      landing_steps: 3,
      latest_time: 3000.0,
    }
  }
}

impl DispersionSpread<f64>
{
  /// ESTIMATES of one standard deviation: note, section 10.
  pub fn estimates() -> Self
  {
    Self {
      density: 0.05,
      thrust: 0.01,
      specific_impulse: 0.003,
      dry_mass: 0.005,
      aerodynamic_force: 0.03,
      crossflow_drag: 0.10,
      mean_wind: 0.5,
      wind: 0.25,
      turbulence: true,
      navigation_position: 5.0,
      navigation_velocity: 0.05,
      navigation_attitude: 1.0e-3,
      navigation_rate: 1.0e-5,
      interface_speed: 5.0,
      interface_angle: 0.02_f64.to_radians(),
      interface_range: 30.0e3,
      interface_cross_range: 20.0e3,
    }
  }

  /// No dispersion at all.
  pub fn none() -> Self
  {
    Self {
      density: 0.0, thrust: 0.0, specific_impulse: 0.0, dry_mass: 0.0,
      aerodynamic_force: 0.0, crossflow_drag: 0.0, mean_wind: 0.0,
      wind: 0.0, turbulence: false,
      navigation_position: 0.0, navigation_velocity: 0.0,
      navigation_attitude: 0.0, navigation_rate: 0.0, interface_speed: 0.0,
      interface_angle: 0.0, interface_range: 0.0, interface_cross_range: 0.0,
    }
  }
}

impl LandingCriteria<f64>
{
  /// ESTIMATES, stated before the dispersed flights: note, section 10.
  pub fn estimates() -> Self
  {
    Self {
      miss: 20.0,
      descent_speed: 3.0,
      sideways_speed: 1.0,
      tilt: 5.0_f64.to_radians(),
      angular_rate: 5.0_f64.to_radians(),
    }
  }
}

impl FlightLimits<f64>
{
  /// The limits of the note, section 10, for a mission.
  pub fn of(mission: &ShipEntryMission<f64, SHIP_COORDINATES>) -> Self
  {
    let design = &mission.design;
    Self {
      // ESTIMATE, as the limit of the entry law.
      dynamic_pressure: design.guided_dynamic_pressure,
      // Official for a payload: 2 g across the axis, 3.5 g along it at that
      // lateral load (Starship Users Guide, 2020, Figure 5).
      lateral_load_factor: 2.0,
      axial_load_factor: 3.5,
      heat_flux: radiated_heat_flux(
        design.wall_temperature_limit, design.emissivity),
      bending_moment: mission.skin_buckling_moment,
      // Reported, and an estimate after the Shuttle's main engine.
      gimbal_angle: 15.0_f64.to_radians(),
      gimbal_rate: 20.0_f64.to_radians(),
      // A quarter of the radius: the largest wave of the slosh note.
      slosh_displacement: 0.25 * mission.hull_radius,
    }
  }
}

impl ShipEntryConfiguration<f64>
{
  /// To Starbase from the orbit of Flights 14 to 16, in standard air. The wind
  /// of the environment is for dispersed flights: NASA's envelope over Kennedy
  /// Space Center that is not exceeded half of the time in the windiest month,
  /// from the west, with light turbulence.
  ///
  /// ASSUMPTION: the library has no wind statistics of Starbase; those of the
  /// other coast of the Gulf stand in.
  pub fn starbase() -> Self
  {
    let planet = Planet::<f64>::earth();
    let altitude = 120.0e3;
    // 270 km circular, lowered to a perigee of 50 km: section 3.
    let (speed, flight_path_angle) = descent_from_orbit(
      planet.gravitational_parameter, planet.equatorial_radius + 270.0e3,
      planet.equatorial_radius + 50.0e3, planet.equatorial_radius + altitude)
      .expect("the interface lies between perigee and apogee");
    // Turbulence near the ground goes with the wind there: the mean of the
    // greatest peak wind allowed for a launch, over sand.
    let mean = KennedySurfaceWind::new(KENNEDY_LAUNCH_PEAK_WIND)
      .expect("the launch limit is above the least peak wind")
      .mean_speed(REFERENCE_WIND_HEIGHT);
    let friction_velocity = LogarithmicSurfaceLayer::new(
      mean, REFERENCE_WIND_HEIGHT, ROUGHNESS_LENGTH)
      .expect("the reference height is above the roughness")
      .friction_velocity();
    Self {
      environment: FlightEnvironment {
        wind: Some(kennedy_launch_wind(
          WindPercentile::Fifty, 1.5 * core::f64::consts::PI, 0.0)
          .expect("the published winds form a profile")),
        turbulence: Some(TurbulenceModel::Earth(
          EarthTurbulence::new(TurbulenceSeverity::Light, friction_velocity)
            .expect("the friction velocity is positive"))),
        ..FlightEnvironment::calm(planet, us_standard_atmosphere_1976())
      },
      // Pad 2 of Starbase, reported (map data, Wikipedia).
      site: GeodeticPosition {
        latitude: 25.9967_f64.to_radians(),
        longitude: -97.1581_f64.to_radians(),
        altitude: 0.0,
      },
      // Northbound on an orbit inclined by 30.5 degrees.
      approach_azimuth: 73.0_f64.to_radians(),
      interface: EntryInterface {
        altitude,
        speed,
        flight_path_angle,
        range: 7.1e6,
        cross_range: 0.0,
      },
      design: ShipEntryDesign::nominal(),
      spread: DispersionSpread::estimates(),
      // Not the seed on whose first ten flights the design was settled (2026).
      seed: 2027,
    }
  }
}

/// Mach numbers of the entry table with the altitudes in m at which the
/// nominal flight has them: where the Reynolds and Knudsen numbers of the
/// table are taken.
const ENTRY_TABLE: [(f64, f64); TABLE_CAPACITY] = [
  (2.3, 28.0e3), (3.0, 31.0e3), (4.0, 35.0e3), (5.5, 39.0e3), (8.0, 45.0e3),
  (14.0, 55.0e3), (20.0, 65.0e3), (26.0, 78.0e3)];

/// The same for the glide.
const GLIDE_TABLE: [(f64, f64); TABLE_CAPACITY] = [
  (0.3, 2.0e3), (0.4, 6.0e3), (0.5, 10.0e3), (0.7, 14.0e3), (0.9, 17.0e3),
  (1.1, 19.5e3), (1.5, 23.0e3), (2.5, 28.0e3)];

/// rad, the step in which the greatest angle of attack of the glide is
/// searched.
const ANGLE_STEP: f64 = 0.5 * core::f64::consts::PI / 180.0;

impl ShipEntryMission<f64, SHIP_COORDINATES>
{
  /// The ship of version 3 without payload, with the propellant it enters
  /// with, and the laws for the configuration.
  pub fn starship(
    configuration: &ShipEntryConfiguration<f64>)
    -> Result<Self, ShipEntryError>
  {
    if !configuration.interface.is_valid()
    {
      return Err(ShipEntryError::OutOfRange("interface"));
    }
    let design = &configuration.design;
    let environment = &configuration.environment;
    let planet = &environment.planet;
    let atmosphere = &environment.atmosphere;
    let data = Starship::<f64>::version_3()?;
    let mut vehicle = data.ship_alone(false)?.vehicle;
    vehicle.reaction_jets = Some(
      PulsedJets::new(
        design.jet_torque, design.jet_minimum_pulse, design.control_period)
        .map_err(ShipEntryError::Jets)?);
    let parts = ship_aerodynamics(&data.ship, &data.unpublished)?;

    // What it enters with: the residuals of the main tanks, full headers.
    let mut propellant = vehicle.dry_tanks();
    propellant[ship_tank_indices::OXYGEN_HEADER] =
      data.ship_tanks.oxygen_header.propellant_mass;
    propellant[ship_tank_indices::METHANE_HEADER] =
      data.ship_tanks.methane_header.propellant_mass;
    let entering = mass_properties(&vehicle, 1.0, &propellant).integrals;
    let center = scale(&entering.first_moment, 1.0 / entering.mass);

    // The step: equation (8.1).
    let tank_count = vehicle.tanks.len();
    let stiffest = highest_angular_frequency(
      &vehicle, &vehicle.dry_tanks()[..tank_count])?;
    let longest = design.control_period
      / design.aerodynamic_steps.min(design.landing_steps).max(1) as f64;
    if !(stiffest * longest < STABILITY_LIMIT)
    {
      return Err(ShipEntryError::StepTooLong { angular_frequency: stiffest });
    }

    // The entry law: lift and drag of the trimmed ship against Mach number.
    let trim_at = |mach: f64, altitude: f64, angle: f64| {
      let air = atmosphere.state_at_altitude(altitude);
      trimmed_ship(
        &parts, &center, &air, mach * air.speed_of_sound, angle,
        design.deflection_sum)
        .ok_or(ShipEntryError::NoTrim { mach, angle_of_attack: angle })
    };
    let mut lift = [0.0; TABLE_CAPACITY];
    let mut drag = [0.0; TABLE_CAPACITY];
    for (i, (mach, altitude)) in ENTRY_TABLE.into_iter().enumerate()
    {
      let trim = trim_at(mach, altitude, design.angle_of_attack)?;
      lift[i] = trim.lift_area / entering.mass;
      drag[i] = trim.drag_area / entering.mass;
    }
    let coefficient = heat_flux_coefficient(AIR_HEAT_TRANSFER_COEFFICIENT);
    let radius =
      equivalent_nose_radius(data.ship.radius, design.angle_of_attack);
    let entry_vehicle = EntryVehicle::new(
      LiftAndDrag::new(&ENTRY_TABLE.map(|(mach, _)| mach), &lift, &drag)?,
      radius, coefficient)?;
    let fastest = 2.0 * configuration.interface.speed;
    let speeds = [design.end_speed, fastest];
    let entry_guidance = EntryGuidance::new(
      FixedTable::new(&speeds, &[design.angle_of_attack; 2])?,
      FixedTable::new(&speeds, &[
        design.corridor_width,
        design.corridor_width
          + design.corridor_growth * (fastest - design.end_speed)])?,
      design.least_bank_angle, design.greatest_bank_angle,
      EntryBounds::new(
        design.end_speed, design.floor_altitude, design.ceiling_altitude)?,
      EntryLimits::new(
        design.guided_dynamic_pressure, design.guided_load_factor,
        radiated_heat_flux(design.wall_temperature_limit, design.emissivity),
        radius, coefficient)?,
      design.limit_time, design.final_range, design.update_period)?;

    // The glide: lean and range of the angle of attack against Mach number.
    let mut lean = [0.0; TABLE_CAPACITY];
    let mut greatest_angle = [0.0; TABLE_CAPACITY];
    let right_angle = core::f64::consts::FRAC_PI_2;
    for (i, (mach, altitude)) in GLIDE_TABLE.into_iter().enumerate()
    {
      let least = trim_at(mach, altitude, design.glide_least_angle)?;
      let mut last = least;
      loop
      {
        let next = trim_at(mach, altitude, last.angle_of_attack + ANGLE_STEP);
        match next
        {
          Ok(trim) if trim.forward_deflection >= design.glide_flap_margin
            && trim.angle_of_attack < 2.0 * right_angle => last = trim,
          _ => break,
        }
      }
      greatest_angle[i] = last.angle_of_attack;
      // Equation (6.1): the lean that gives the two ends of the range their
      // lift-to-drag ratios, in the mean.
      let lean_of = |trim: &ShipTrim<f64>| {
        (trim.lift_area / trim.drag_area).atan()
          - (right_angle - trim.angle_of_attack)
      };
      lean[i] = 0.5 * (lean_of(&least) + lean_of(&last));
    }
    let glide_machs = GLIDE_TABLE.map(|(mach, _)| mach);
    let glide = GlideTables {
      force_lean: FixedTable::new(&glide_machs, &lean)?,
      greatest_angle: FixedTable::new(&glide_machs, &greatest_angle)?,
      least_angle: design.glide_least_angle,
      reference_tilt: design.glide_reference_tilt,
    };
    let slowest = glide.body_at(glide_machs[0]);
    let glide_at = |response_time: f64| BellyFlopGuidance::new(
      slowest.greatest_tilt, response_time, design.glide_heading_threshold);
    let glide_guidance = [
      glide_at(design.glide_response_times[0])?,
      glide_at(design.glide_response_times[1])?];
    if !design.burn_shortfall.is_finite()
    {
      return Err(ShipEntryError::OutOfRange("burn_shortfall"));
    }

    // The burn: three sea-level engines, then fewer, on the header tanks.
    if !(1..=data.ship.sea_level_engines.len())
      .contains(&design.second_engine_count)
    {
      return Err(ShipEntryError::OutOfRange("second_engine_count"));
    }
    let engine_set = |count: usize| core::array::from_fn(|i| i < count);
    let first_engines: [bool; ENGINE_CAPACITY] =
      engine_set(data.ship.sea_level_engines.len());
    let second_engines: [bool; ENGINE_CAPACITY] =
      engine_set(design.second_engine_count);
    let capability = |burns: &[bool; ENGINE_CAPACITY]| {
      vehicle.engine_capability(burns)
        .ok_or(ShipEntryError::OutOfRange("engines"))
    };
    // The drag areas of the fall: broadside at the slowest Mach number of the
    // glide, and along the axis.
    let (mach, altitude) = GLIDE_TABLE[0];
    let air = atmosphere.state_at_altitude(altitude);
    let speed = mach * air.speed_of_sound;
    let broadside = trim_at(mach, altitude, glide.greatest_angle.value(mach))?;
    let pressure = 0.5 * air.density * speed * speed;
    let along = symmetric_load(
      &parts, &center, &skin_environment(&parts, &air, speed), speed, 0.0,
      broadside.forward_deflection, design.deflection_sum)[2] / pressure;
    let burn = LandingBurn::new(
      capability(&first_engines)?, capability(&second_engines)?,
      design.switch_speed, design.first_throttle, design.second_throttle,
      design.turn_time, design.turn_throttle,
      CrossflowDrag::new(broadside.drag_area, along.max(0.0))
        .map_err(DescentError::from)?,
      0.0, design.touchdown_speed)?;
    let landing_guidance = LandingGuidance::new(
      design.landing_tilt, design.touchdown_tilt, design.tilt_rate,
      design.least_time_to_go, design.alignment_angle)?;

    // The site of the laws: where the centre of mass of the standing ship is.
    let landed = mass_properties(&vehicle, 1.0, &vehicle.dry_tanks()).integrals;
    let standing_height = landed.first_moment[0] / landed.mass
      + data.ship.gimbal_plane_height;
    let site = LandingSite::new(planet, &GeodeticPosition {
      altitude: configuration.site.altitude + standing_height,
      ..configuration.site
    });

    // The phases.
    let period = design.control_period;
    let neutral_of = |forward: f64, aft: f64| {
      let mut neutral = [0.0; SURFACE_CAPACITY];
      neutral[..FLAP_COUNT].copy_from_slice(&[forward, forward, aft, aft]);
      neutral
    };
    let hypersonic = trim_at(
      ENTRY_TABLE[TABLE_CAPACITY - 2].0, ENTRY_TABLE[TABLE_CAPACITY - 2].1,
      design.angle_of_attack)?;
    let entry_neutral =
      neutral_of(hypersonic.forward_deflection, hypersonic.aft_deflection);
    let reference_angle =
      right_angle + slowest.force_lean - slowest.reference_tilt;
    let subsonic = trim_at(mach, altitude, reference_angle)?;
    let glide_neutral =
      neutral_of(subsonic.forward_deflection, subsonic.aft_deflection);
    // On the engines the forward flaps stay out and the aft ones fold: the
    // tail leads, and what is behind the centre of mass steadies it.
    let landing_neutral =
      neutral_of(0.0, data.ship.aft_flaps.largest_deflection);
    let in_entry = attitude_controller(
      &design.aerodynamic_gains, period, design.entry_rate,
      design.entry_acceleration)?;
    let in_glide = attitude_controller(
      &design.aerodynamic_gains, period, design.glide_rate,
      design.glide_acceleration)?;
    let on_engines = attitude_controller(
      &design.landing_gains, period, [design.landing_rate; 3],
      [design.landing_acceleration; 3])?;
    let phase = |
      controller: AttitudeController<f64>, flaps: bool, jets: bool,
      engines: bool, neutral: [f64; SURFACE_CAPACITY]| PhaseSettings {
      control_period: period,
      steps_per_period: if engines { design.landing_steps }
        else { design.aerodynamic_steps },
      controller,
      effectors: EffectorSettings {
        uses_engines: engines,
        uses_surfaces: flaps,
        uses_jets: jets,
        neutral_deflection: neutral,
        compensates_aerodynamic_torque: flaps || engines,
      },
      feed: if engines { FeedSelection::Landing } else { FeedSelection::Main },
      latest_time: design.latest_time,
    };
    let settings = [
      phase(in_entry, false, true, false, entry_neutral),
      phase(in_entry, true, true, false, entry_neutral),
      phase(in_glide, true, false, false, glide_neutral),
      phase(on_engines, false, false, true, landing_neutral)];

    let first = STRUCTURAL_COORDINATES;
    let mut mission = Self {
      vehicle,
      environment: *environment,
      site,
      // Replaced below, once the mission can place a flight.
      start: ShipEntryFlight {
        phase: ShipEntryPhase::Coast,
        state: VehicleState::new(
          0.0,
          FlexibleState::rigid(
            [planet.equatorial_radius, 0.0, 0.0], [0.0; 3],
            [1.0, 0.0, 0.0, 0.0], [0.0; 3]),
          propellant),
        memory: ShipEntryMemory {
          entry: EntryMemory::new(design.first_bank_angle, 0.0),
          glide: None,
          landing: LandingMemory::new(),
          bank_reversals: 0,
          limited_periods: 0,
          saturated_periods: 0,
        },
        summary: FlightSummary::new(),
        record: ShipEntryRecord::new(),
      },
      entry_guidance,
      entry_vehicle,
      flap_dynamic_pressure: design.flap_dynamic_pressure,
      glide_guidance,
      burn_shortfall: design.burn_shortfall,
      glide,
      burn,
      landing_guidance,
      ignition_margin: design.ignition_margin,
      first_engines,
      second_engines,
      settings,
      hull_radius: data.ship.radius,
      heat_flux_coefficient: coefficient,
      skin_buckling_moment: skin_buckling_moment(
        data.ship.radius, data.materials.wall_thickness,
        data.materials.warm_youngs_modulus),
      slosh_coordinates: [[first, first + 1], [first + 2, first + 3]],
      design: *design,
      interface: configuration.interface,
      spread: configuration.spread,
      seed: configuration.seed,
    };
    mission.start = mission.flight_from(
      &configuration.site, configuration.approach_azimuth,
      &configuration.interface)?;
    Ok(mission)
  }

  /// The flight at an interface: equations (3.3) to (3.5). The ship has the
  /// attitude that the entry law will ask for first, at rest, its flaps at
  /// their neutral.
  pub fn flight_from(
    &self,
    site: &GeodeticPosition<f64>,
    approach_azimuth: f64,
    interface: &EntryInterface<f64>)
    -> Result<ShipEntryFlight<f64, SHIP_COORDINATES>, ShipEntryError>
  {
    let planet = &self.environment.planet;
    if !interface.is_valid()
    {
      return Err(ShipEntryError::OutOfRange("interface"));
    }
    // On the sphere of the equatorial radius: back along the great circle
    // that arrives at the site with the approach azimuth, and aside.
    let frame = east_north_up(site);
    let up = frame[2];
    let forward = transpose_vector_product(
      &frame, &[approach_azimuth.sin(), approach_azimuth.cos(), 0.0]);
    let right = cross(&forward, &up);
    let back = interface.range / planet.equatorial_radius;
    let aside = interface.cross_range / planet.equatorial_radius;
    let above = add_scaled(&scale(&up, back.cos()), -back.sin(), &forward);
    let along = add_scaled(&scale(&forward, back.cos()), back.sin(), &up);
    let start_up =
      add_scaled(&scale(&above, aside.cos()), -aside.sin(), &right);
    let place = GeodeticPosition {
      latitude: start_up[2].asin(),
      longitude: start_up[1].atan2(start_up[0]),
      altitude: interface.altitude,
    };
    let position = position_from_geodetic(planet, &place);
    let vertical = east_north_up(&place)[2];
    let level = closest_perpendicular(&vertical, &along);
    // Equation (3.4): the inertial speed, with the part over the ground along
    // the great circle.
    let carried = surface_frame_velocity(planet, &position);
    let carried_level =
      add_scaled(&carried, -dot(&carried, &vertical), &vertical);
    let level_speed = interface.speed * interface.flight_path_angle.cos();
    let with_track = dot(&carried_level, &level);
    let square = with_track * with_track - dot(&carried_level, &carried_level)
      + level_speed * level_speed;
    if !(square > 0.0)
    {
      return Err(ShipEntryError::OutOfRange("interface.speed"));
    }
    let over_ground = square.sqrt() - with_track;
    let velocity = add_scaled(
      &add_scaled(&carried_level, over_ground, &level),
      interface.speed * interface.flight_path_angle.sin(), &vertical);
    let air_velocity = subtract(&velocity, &carried);
    let quaternion = attitude_from_wind_angles(
      &air_velocity, &position, self.design.angle_of_attack,
      self.design.first_bank_angle);
    // The state holds the origin O; the interface is where the centre of mass
    // is.
    let mut flight = self.start;
    let mass = mass_properties(&self.vehicle, 1.0, &flight.state.propellant);
    let offset = matrix_vector_product(
      &rotation_matrix(&quaternion),
      &scale(&mass.integrals.first_moment, 1.0 / mass.integrals.mass));
    flight.state.motion = FlexibleState::rigid(
      subtract(&position, &offset), velocity, quaternion, [0.0; 3]);
    flight.state.deflection = self.settings[0].effectors.neutral_deflection;
    Ok(flight)
  }

  /// Flight `index` of the campaign: its dispersions and where it starts.
  /// Flight 0 is drawn like every other; the nominal flight is
  /// [`still_air`] from `self.start`.
  pub fn dispersed_flight(
    &self,
    site: &GeodeticPosition<f64>,
    approach_azimuth: f64,
    index: u32)
    -> Result<
      (FlightDispersions<f64>, ShipEntryFlight<f64, SHIP_COORDINATES>),
      ShipEntryError>
  {
    let stream = RandomStream {
      seed: self.seed, trajectory: index, channel: DISPERSION_CHANNEL };
    let spread = &self.spread;
    let draws: [[f64; 4]; 6] =
      core::array::from_fn(|block| stream.standard_normals(0, block as u32));
    let factor = |draw: f64, deviation: f64| {
      (1.0 + deviation * draw.clamp(-DRAW_LIMIT, DRAW_LIMIT)).max(0.0)
    };
    let vector = |block: usize, deviation: f64| -> Vector3<f64> {
      core::array::from_fn(|i| deviation * draws[block][i])
    };
    let dispersions = FlightDispersions {
      density: factor(draws[0][0], spread.density),
      thrust: factor(draws[0][1], spread.thrust),
      specific_impulse: factor(draws[0][2], spread.specific_impulse),
      dry_mass: factor(draws[0][3], spread.dry_mass),
      aerodynamic_force: factor(draws[1][0], spread.aerodynamic_force),
      crossflow_drag: factor(draws[1][1], spread.crossflow_drag),
      wind: (spread.mean_wind + spread.wind * draws[1][2]).max(0.0),
      navigation_errors: NavigationErrors {
        position: vector(2, spread.navigation_position),
        velocity: vector(3, spread.navigation_velocity),
        attitude: vector(4, spread.navigation_attitude),
        angular_velocity: vector(5, spread.navigation_rate),
      },
      turbulence: spread.turbulence.then_some(RandomStream {
        seed: self.seed, trajectory: index, channel: TURBULENCE_CHANNEL }),
      ..FlightDispersions::none()
    };
    let interface = EntryInterface {
      speed: self.interface.speed + spread.interface_speed * draws[1][3],
      flight_path_angle: self.interface.flight_path_angle
        + spread.interface_angle * draws[2][3],
      range: self.interface.range + spread.interface_range * draws[3][3],
      cross_range: self.interface.cross_range
        + spread.interface_cross_range * draws[4][3],
      ..self.interface
    };
    Ok((dispersions, self.flight_from(site, approach_azimuth, &interface)?))
  }
}

/// The classical Runge-Kutta method is stable on the imaginary axis up to
/// `2 sqrt(2)`; the simulation asks for 2.8.
pub const STABILITY_LIMIT: f64 = 2.8;

/// Standard deviations beyond which a drawn factor is held: three.
pub const DRAW_LIMIT: f64 = 3.0;

/// Flies a whole flight on the host and judges it.
pub fn fly_to_the_end<T, const N: usize, R>(
  mission: &ShipEntryMission<T, N>,
  dispersions: &FlightDispersions<T>,
  flight: &mut ShipEntryFlight<T, N>,
  recorder: &mut R) -> ShipEntryOutcome<T>
where
  T: RealField,
  R: FlightRecorder<T, N>,
{
  let status =
    fly_ship_entry(mission, dispersions, flight, recorder, usize::MAX);
  mission.outcome(status, dispersions, flight)
}
