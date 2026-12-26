//! The laws in 32 bits against the same laws in 64 bits, one call each.

use super::belly_flop::{
  belly_flop_guidance, straight_fall_miss, BellyFlopGuidance,
  BellyFlopMemory};
use super::crossflow_drag::CrossflowDrag;
use super::entry_corridor::EntryLimits;
use super::entry_guidance::{entry_guidance, EntryGuidance, EntryMemory};
use super::entry_prediction::{EntryBounds, EntryVehicle};
use super::landing_burn::{predict_landing_burn, LandingBurn};
use super::landing_guidance::{
  landing_guidance, LandingGuidance, LandingMemory};
use super::landing_site::{relative_state, LandingSite};
use super::lift_and_drag::LiftAndDrag;
use crate::guidance::attitude_reference::attitude_from_wind_angles;
use crate::guidance::engine_capability::EngineCapability;
use crate::guidance::navigation_state::NavigationState;
use cosmos_atmosphere::earth::us_standard_atmosphere_1976;
use cosmos_atmosphere::planet::{
  east_north_up, geodetic_position, position_from_geodetic, GeodeticPosition,
  Planet};
use cosmos_numerical::field::RealField;
use cosmos_numerical::interpolation::fixed_table::FixedTable;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, norm, transpose_vector_product};

/// Above latitude 0.35 and longitude 0.5 rad on Earth, at an altitude in m and
/// with a velocity over the ground in m/s, angle of attack in rad, mass in kg.
fn state<T: RealField>(
  altitude: f64, velocity: [f64; 3], angle: f64, mass: f64)
  -> NavigationState<T>
{
  let planet = Planet::<T>::earth();
  let place = GeodeticPosition {
    latitude: T::from_f64(0.35), longitude: T::from_f64(0.5),
    altitude: T::from_f64(altitude) };
  let position = position_from_geodetic(&planet, &place);
  let relative = transpose_vector_product(
    &east_north_up(&place), &velocity.map(T::from_f64));
  let rate = planet.rotation_rate;
  let carried = [-rate * position[1], rate * position[0], T::zero()];
  let altitude = geodetic_position(&planet, &position).altitude;
  let air = us_standard_atmosphere_1976::<T>().state_at_altitude(altitude);
  let speed = norm(&relative);
  NavigationState {
    time: T::zero(),
    position,
    velocity: add(&relative, &carried),
    air_relative_velocity: relative,
    quaternion: attitude_from_wind_angles(
      &relative, &position, T::from_f64(angle), T::zero()),
    angular_velocity: [T::zero(); 3],
    mass: T::from_f64(mass),
    altitude,
    ambient_pressure: air.pressure,
    dynamic_pressure: T::from_f64(0.5) * air.density * speed * speed,
    mach: speed / air.speed_of_sound,
  }
}

/// rad and rad per unit: the bank angle and the slope of the range.
fn entry<T: RealField>() -> [f64; 2]
{
  let real = T::from_f64;
  let planet = Planet::<T>::earth();
  let speeds = [real(1000.0), real(8000.0)];
  let heating = real(1.75e-4);
  let guidance = EntryGuidance::<T, 2>::new(
    FixedTable::new(&speeds, &[real(1.2), real(1.0)]).unwrap(),
    FixedTable::new(&speeds, &[real(2.0e3), real(8.0e4)]).unwrap(),
    real(0.2), real(2.6),
    EntryBounds::new(real(700.0), real(1.0e4), real(1.3e5)).unwrap(),
    EntryLimits::new(real(2.0e4), real(4.0), real(8.0e5), real(4.5), heating)
      .unwrap(),
    real(15.0), real(2.0e4), real(20.0)).unwrap();
  let vehicle = EntryVehicle::<T, 2>::new(
    LiftAndDrag::new(&[real(1.0), real(30.0)], &[real(1.6e-3); 2],
      &[real(3.9e-3); 2]).unwrap(), real(4.5), heating).unwrap();
  let site = LandingSite::new(&planet, &GeodeticPosition {
    latitude: real(0.45), longitude: real(0.72), altitude: T::zero() });
  let (command, memory) = entry_guidance(
    &guidance, &planet, &us_standard_atmosphere_1976(), &vehicle, &site,
    &state(7.5e4, [6000.0, 3200.0, -40.0], 1.05, 1.3e5),
    &EntryMemory::new(real(1.0), T::zero()));
  [command.bank_angle.to_f64(), memory.range_slope.to_f64()]
}

/// m, m, kg of a burn after a turn; the angle of attack in rad in the glide
/// above it; m/s^2 and the throttle of a landing under way.
fn landing<T: RealField>() -> [f64; 6]
{
  let real = T::from_f64;
  let planet = Planet::<T>::earth();
  let air = us_standard_atmosphere_1976();
  let engines = |count: f64| EngineCapability::new(
    real(2.4e6 * count), real(1.3 * count), real(700.0 * count), real(0.4),
    T::one()).unwrap();
  let burn = LandingBurn::new(
    engines(3.0), engines(1.0), real(15.0), real(0.55), real(0.75), real(4.0),
    T::zero(), CrossflowDrag::new(real(550.0), real(60.0)).unwrap(),
    T::zero(), real(1.5)).unwrap();
  let site = LandingSite::new(&planet, &GeodeticPosition {
    latitude: real(0.35), longitude: real(0.5), altitude: T::zero() });
  let falling = state::<T>(1500.0, [4.0, -3.0, -72.0], 1.5, 1.3e5);
  let prediction =
    predict_landing_burn(&burn, &planet, &air, &site, &falling);
  let miss = straight_fall_miss(&burn, &planet, &air, &site, &falling);
  let relative = relative_state(&planet, &site, &falling);
  let (glide, _) = belly_flop_guidance(
    &BellyFlopGuidance::new(real(0.2), real(3.0), real(0.02)).unwrap(),
    &relative, &falling, &miss,
    &BellyFlopMemory::new(&falling, &relative.up));
  let burning = state::<T>(90.0, [3.0, 2.0, -60.0], 3.1, 1.25e5);
  let (command, _) = landing_guidance(
    &LandingGuidance::new(real(0.35), real(0.03), real(0.2), real(1.0),
      real(0.3)).unwrap(),
    &burn, &relative_state(&planet, &site, &burning), &burning,
    &LandingMemory::new());
  assert!(prediction.stops);
  [
    prediction.stop_height.to_f64(),
    norm(&prediction.displacement).to_f64(),
    prediction.propellant.to_f64(),
    glide.angle_of_attack.to_f64(),
    command.demand.to_f64(),
    command.throttle.to_f64(),
  ]
}

/// 32 bits hold an inertial position on Earth to 0.5 m. That is nothing for an
/// entry and 0.3 percent of the demand at 90 m above the site. The last metres
/// need 64 bits, or positions relative to the site.
#[test]
fn single_precision_gives_the_same_commands()
{
  let compare = |found: &[f64], expected: &[f64], tolerances: &[f64]| {
    for ((a, b), tolerance) in found.iter().zip(expected).zip(tolerances)
    {
      assert!((a - b).abs() < *tolerance, "{found:?} {expected:?}");
    }
  };
  compare(&entry::<f32>(), &entry::<f64>(), &[1.0e-3, 2.0e-4]);
  compare(&landing::<f32>(), &landing::<f64>(),
    &[0.5, 0.1, 0.5, 1.0e-3, 0.3, 0.01]);
}
