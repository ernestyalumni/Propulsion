//! Entries flown in a closed loop, from the edge of the air to the end speed.
//!
//! The vehicle is an invented round one of the size of a large upper stage: a
//! ballistic coefficient of 260 kg/m^2 and a lift-to-drag ratio of 0.4, both at
//! hypersonic speed. The truth takes the lift from where the body points, so a
//! reversal of the bank angle takes its time and passes through the angles in
//! between.

use super::entry_corridor::{
  heat_flux_coefficient, stagnation_point_heat_flux, EntryLimits,
  AIR_HEAT_TRANSFER_COEFFICIENT, CARBON_DIOXIDE_HEAT_TRANSFER_COEFFICIENT};
use super::entry_guidance::{entry_guidance, EntryGuidance, EntryMemory};
use super::entry_prediction::{EntryBounds, EntryVehicle};
use super::landing_site::{site_motion, LandingSite};
use super::lift_and_drag::LiftAndDrag;
use super::test_flight::{Body, Dice, Vector, World};
use crate::guidance::attitude_reference::{
  attitude_from_wind_angles, closest_perpendicular};
use cosmos_atmosphere::planet::{
  east_north_up, position_from_geodetic, GeodeticPosition};
use cosmos_numerical::interpolation::fixed_table::FixedTable;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, add_scaled, cross, dot, norm, scale, transpose_vector_product};

const NOSE_RADIUS: f64 = 4.5;
/// rad/s, an assumption: it turns the lift from straight down to straight up in
/// 21 s. At 0.1 rad/s two of 200 entries from afar to Mars end 160 to 180 km
/// too far, because a reversal at circular speed lifts them out of the air that
/// they need.
const ROLL_RATE: f64 = 0.15;
/// rad and rad, of the place below which every entry starts, and rad from north
/// to east, its direction.
const LATITUDE: f64 = 0.35;
const LONGITUDE: f64 = 0.5;
const HEADING: f64 = 1.05;

#[derive(Clone, Copy)]
struct EntryCase
{
  earth: bool,
  /// m and m/s at the start, and rad above the horizontal.
  altitude: f64,
  speed: f64,
  angle: f64,
  /// m along the first ground track and to its right.
  site: [f64; 2],
  guidance: EntryGuidance<f64, 4>,
}

/// Over what the tables say: the density, which the guidance is told as a
/// vehicle with air data would know it, the lift and the drag.
#[derive(Clone, Copy)]
struct Errors
{
  density: f64,
  lift: f64,
  drag: f64,
  /// Whether the guidance is told the lift and the drag too.
  known: bool,
}

const NO_ERRORS: Errors =
  Errors { density: 1.0, lift: 1.0, drag: 1.0, known: true };

#[derive(Clone, Copy, Debug)]
struct EntryResult
{
  /// m along the ground, from the point asked for: beyond it and right of it.
  beyond: f64,
  aside: f64,
  reversals: usize,
  /// Of 9.80665 m/s^2, Pa, W/m^2, m.
  greatest_load: f64,
  greatest_pressure: f64,
  greatest_flux: f64,
  lowest: f64,
}

fn heating(earth: bool) -> f64
{
  heat_flux_coefficient(if earth { AIR_HEAT_TRANSFER_COEFFICIENT }
    else { CARBON_DIOXIDE_HEAT_TRANSFER_COEFFICIENT })
}

fn vehicle(earth: bool, lift: f64, drag: f64) -> EntryVehicle<f64, 4>
{
  EntryVehicle::new(
    LiftAndDrag::new(
      &[1.0, 3.0, 8.0, 30.0],
      &[1.7e-3, 1.6e-3, 1.52e-3, 1.52e-3].map(|value| value * lift),
      &[4.6e-3, 4.2e-3, 3.8e-3, 3.8e-3].map(|value| value * drag)).unwrap(),
    NOSE_RADIUS, heating(earth)).unwrap()
}

fn guidance(earth: bool, limits: [f64; 3]) -> EntryGuidance<f64, 4>
{
  let speeds = [700.0, 2000.0, 4000.0, 8000.0];
  let bounds = if earth { EntryBounds::new(700.0, 1.5e4, 1.3e5) }
    else { EntryBounds::new(900.0, 5.0e3, 1.3e5) };
  EntryGuidance::new(
    FixedTable::new(&speeds, &[1.2, 1.1, 1.05, 1.05]).unwrap(),
    FixedTable::new(&speeds, &[1.0e3, 5.0e3, 2.5e4, 6.0e4]).unwrap(),
    0.2, 2.6, bounds.unwrap(),
    EntryLimits::new(
      limits[0], limits[1], limits[2], NOSE_RADIUS, heating(earth)).unwrap(),
    20.0, 2.0e4, 20.0).unwrap()
}

/// 20 kPa, 4 g, 800 kW/m^2: only the load is ever near its limit.
const WIDE_LIMITS: [f64; 3] = [2.0e4, 4.0, 8.0e5];

/// From a low orbit of the Earth.
fn earth_from_orbit() -> EntryCase
{
  EntryCase {
    earth: true, altitude: 1.2e5, speed: 7500.0, angle: -0.0244,
    site: [4.6e6, 6.0e4], guidance: guidance(true, WIDE_LIMITS) }
}

/// From a high orbit of Mars, below the speed of escape.
fn mars_from_orbit() -> EntryCase
{
  EntryCase {
    earth: false, altitude: 1.1e5, speed: 4700.0, angle: -0.1885,
    site: [1.3e6, 6.0e4], guidance: guidance(false, WIDE_LIMITS) }
}

/// Straight from the way between the planets: at twice the circular speed the
/// lift must point down after the first dive, or the vehicle leaves again.
fn mars_from_afar() -> EntryCase
{
  EntryCase { speed: 7000.0, angle: -0.192, site: [1.6e6, 6.0e4],
    ..mars_from_orbit() }
}

impl EntryCase
{
  fn world(&self, density: f64) -> World
  {
    let world = if self.earth { World::earth() } else { World::mars() };
    World {
      atmosphere: world.atmosphere.with_density_multiplier(density).unwrap(),
      ..world
    }
  }

  fn start(&self, world: &World) -> Body
  {
    let place = GeodeticPosition {
      latitude: LATITUDE, longitude: LONGITUDE, altitude: self.altitude };
    let position = position_from_geodetic(&world.planet, &place);
    let (climb, level) = self.angle.sin_cos();
    let relative = transpose_vector_product(
      &east_north_up(&place),
      &[level * HEADING.sin(), level * HEADING.cos(), climb]
        .map(|part| part * self.speed));
    let rate = world.planet.rotation_rate;
    Body {
      time: 0.0,
      position,
      velocity:
        add(&relative, &[-rate * position[1], rate * position[0], 0.0]),
      mass: 1.3e5,
      quaternion: attitude_from_wind_angles(&relative, &position, 1.05, 0.0),
    }
  }

  /// The place that lies as far ahead and to the right as asked for, on the
  /// sphere through the equator.
  fn place(&self, world: &World) -> LandingSite<f64>
  {
    let frame = east_north_up(&GeodeticPosition {
      latitude: LATITUDE, longitude: LONGITUDE, altitude: 0.0 });
    let up = frame[2];
    let forward = transpose_vector_product(
      &frame, &[HEADING.sin(), HEADING.cos(), 0.0]);
    let [ahead, aside] =
      self.site.map(|distance| distance / world.planet.equatorial_radius);
    let along = add_scaled(&scale(&up, ahead.cos()), ahead.sin(), &forward);
    let direction = add_scaled(
      &scale(&along, aside.cos()), aside.sin(), &cross(&forward, &up));
    world.site(direction[2].asin(), direction[1].atan2(direction[0]))
  }

  /// Fly down to the end speed with a body that turns at `ROLL_RATE`.
  fn fly(&self, errors: Errors) -> EntryResult
  {
    let world = self.world(errors.density);
    let site = self.place(&world);
    let truth = vehicle(self.earth, errors.lift, errors.drag);
    let believed = if errors.known { truth }
      else { vehicle(self.earth, 1.0, 1.0) };
    let mut body = self.start(&world);
    let mut memory = EntryMemory::new(1.1, body.time);
    let mut result = EntryResult { beyond: f64::NAN, aside: f64::NAN,
      reversals: 0, greatest_load: 0.0, greatest_pressure: 0.0,
      greatest_flux: 0.0, lowest: f64::INFINITY };
    for _ in 0..4000
    {
      let navigation = body.navigation(&world);
      let sign = memory.bank_sign;
      let (command, next) = entry_guidance(
        &self.guidance, &world.planet, &world.atmosphere, &believed, &site,
        &navigation, &memory);
      memory = next;
      result.reversals += usize::from(sign * memory.bank_sign < 0.0);
      let pressure = navigation.dynamic_pressure;
      let speed = norm(&navigation.air_relative_velocity);
      let table = &truth.lift_and_drag;
      let load = pressure / 9.80665
        * table.lift(navigation.mach).hypot(table.drag(navigation.mach));
      let flux = stagnation_point_heat_flux(
        truth.heat_flux_coefficient, NOSE_RADIUS,
        2.0 * pressure / (speed * speed), speed);
      result.greatest_load = result.greatest_load.max(load);
      result.greatest_pressure = result.greatest_pressure.max(pressure);
      result.greatest_flux = result.greatest_flux.max(flux);
      result.lowest = result.lowest.min(navigation.altitude);
      if command.ended
      {
        let site = site_motion(&world.planet, &site, body.time).position;
        let up = scale(&body.position, 1.0 / norm(&body.position));
        let track = cross(&navigation.air_relative_velocity, &up);
        let right = scale(&track, 1.0 / norm(&track));
        let ahead = norm(&site)
          * dot(&site, &cross(&up, &right)).atan2(dot(&site, &up));
        result.beyond = self.guidance.final_range - ahead;
        result.aside = -dot(&site, &right);
        break;
      }
      let step = 0.5;
      body.turn_toward(&command.quaternion, ROLL_RATE, step);
      let (nose, mass) = (body.nose(), body.mass);
      body.advance(&world, step, 0.0,
        &|density: f64, _pressure, sound: f64, _position: &Vector, air| {
          let speed = norm(air);
          let forward = scale(air, 1.0 / speed);
          let size = 0.5 * density * speed * speed * mass;
          add_scaled(
            &scale(&forward, -size * table.drag(speed / sound)),
            size * table.lift(speed / sound),
            &closest_perpendicular(&forward, &nose))
        });
    }
    result
  }
}

fn worst(results: &[EntryResult], of: fn(&EntryResult) -> f64) -> f64
{
  results.iter().map(of).fold(f64::NEG_INFINITY, f64::max)
}

/// The density up to 15 percent off, lift and drag up to 10 percent.
fn fly_with_errors(case: &EntryCase, known: bool) -> [EntryResult; 8]
{
  let mut dice = Dice(6);
  std::array::from_fn(|_| case.fly(Errors {
    density: 1.0 + 0.15 * dice.roll(),
    lift: 1.0 + 0.1 * dice.roll(),
    drag: 1.0 + 0.1 * dice.roll(),
    known,
  }))
}

/// The greatest distances beyond, short of and beside the point asked for, km.
fn misses(results: &[EntryResult]) -> [f64; 3]
{
  [
    worst(results, |one| one.beyond) / 1000.0,
    worst(results, |one| -one.beyond) / 1000.0,
    worst(results, |one| one.aside.abs()) / 1000.0,
  ]
}

fn assert_within(found: &[f64], bounds: &[f64])
{
  for (value, bound) in found.iter().zip(bounds)
  {
    assert!(value < bound, "{found:?} {bounds:?}");
  }
}

/// 20 km before the site after 4600 km. The worst of eight: 2.8 km too far and
/// 3.8 km aside when lift and drag are known (4.1 km and 4.7 km of 200). When
/// the tables are up to 10 percent wrong and nobody corrects them it is 28 km
/// too far or 36 km short (47 km and 112 km of 200, nine of ten within 26 km),
/// because the vehicle learns of its error only when little range is left to
/// correct.
#[test]
fn an_entry_from_orbit_to_the_earth_ends_near_the_point_asked_for()
{
  let case = earth_from_orbit();
  let one = case.fly(NO_ERRORS);
  assert_within(&[one.beyond.abs(), one.aside.abs()], &[1500.0, 4000.0]);
  let known = fly_with_errors(&case, true);
  assert_within(&misses(&known), &[4.0, 1.0, 5.0]);
  let unknown = fly_with_errors(&case, false);
  assert_within(&misses(&unknown), &[33.0, 42.0, 5.5]);
  for one in known.iter().chain(&unknown)
  {
    // (5.9) gives about four for this corridor and a bank angle of 45 degrees.
    assert!(one.reversals >= 2 && one.reversals <= 5, "{one:?}");
    assert!(one.greatest_load < 4.0 && one.lowest > 2.0e4, "{one:?}");
  }
}

/// The same on Mars at 900 m/s, from an orbit and from afar. The worst of eight
/// is 5.4 km along and 2.9 km aside, even with wrong tables. Of 200 it is 4.9
/// and 5.5 km when they are right, 23 and 7.5 km when they are wrong.
#[test]
fn entries_to_mars_end_near_the_point_asked_for()
{
  for (case, bounds) in [
    (mars_from_orbit(), [2.0, 6.0, 4.0]),
    (mars_from_afar(), [2.0, 6.5, 4.0])]
  {
    for known in [true, false]
    {
      let results = fly_with_errors(&case, known);
      assert_within(&misses(&results), &bounds);
      for one in &results
      {
        assert!(one.reversals >= 3 && one.reversals <= 7, "{one:?}");
        assert!(one.greatest_load < 4.0 && one.lowest > 5.0e3, "{one:?}");
      }
    }
  }
}

/// A site 170 to 640 km nearer than the vehicle can come down within its
/// limits. The range alone would dive at 8.0 g, 19 kPa and 435 kW/m^2; each
/// limit holds.
#[test]
fn the_limits_hold_against_a_site_that_is_too_near()
{
  let site = [3.0e6, 2.0e4];
  let wide = [1.0e6, 1.0e3, 1.0e9];
  let base = earth_from_orbit();
  let free = EntryCase { site, guidance: guidance(true, wide), ..base }
    .fly(NO_ERRORS);
  assert!(free.greatest_load > 7.5 && free.greatest_pressure > 1.8e4
    && free.greatest_flux > 4.0e5, "{free:?}");
  for limits in [[2.0e4, 4.0, 8.0e5], [9.0e3, 6.0, 8.0e5], [2.0e4, 4.0, 3.0e5]]
  {
    let one = EntryCase { site, guidance: guidance(true, limits), ..base }
      .fly(NO_ERRORS);
    assert!(one.greatest_pressure < limits[0], "{limits:?} {one:?}");
    assert!(one.greatest_load < limits[1], "{limits:?} {one:?}");
    assert!(one.greatest_flux < limits[2], "{limits:?} {one:?}");
    // And one of them is used well: the flight comes within 13 percent.
    let used = (one.greatest_pressure / limits[0])
      .max(one.greatest_load / limits[1])
      .max(one.greatest_flux / limits[2]);
    assert!(used > 0.87, "{limits:?} {one:?}");
  }
}

/// At a site only 700 km away on Mars the vehicle dives. The law levels it out
/// above the floor of 5 km; without the law it would hit the ground.
#[test]
fn the_floor_keeps_a_dive_on_mars_off_the_ground()
{
  let near = EntryCase { site: [7.0e5, 2.0e4], ..mars_from_orbit() };
  let one = near.fly(NO_ERRORS);
  assert!(one.lowest > 5.0e3, "{one:?}");
  let mut blind = EntryCase {
    guidance: guidance(false, [1.0e6, 1.0e3, 1.0e9]), ..near };
  blind.guidance.bounds.floor_altitude = -1.0e5;
  assert!(blind.fly(NO_ERRORS).lowest < 0.0);
}
