//! Entry guidance: an angle of attack from a table, a bank angle whose size
//! sets the range and whose sign sets the cross-range.
//!
//! Section 5 of `documents/derivations/EntryAndLandingGuidance.md`. The size
//! comes from a predictor-corrector on the range, with `cos(bank)` as its
//! unknown because the range is nearly proportional to it.

use super::entry_corridor::EntryLimits;
use super::entry_prediction::{
  predict_entry, EntryBounds, EntryEnd, EntryPrediction, EntryVehicle};
use super::landing_site::{
  site_motion, turned_about_spin_axis, LandingSite};
use super::{not_negative, positive, within, DescentError};
use crate::guidance::attitude_reference::attitude_from_wind_angles;
use crate::guidance::navigation_state::NavigationState;
use cosmos_atmosphere::planet::{gravitational_acceleration, Planet};
use cosmos_atmosphere::planetary_atmosphere::PlanetaryAtmosphere;
use cosmos_numerical::field::RealField;
use cosmos_numerical::interpolation::fixed_table::FixedTable;
use cosmos_numerical::linear_algebra::fixed_size::{
  cross, dot, norm, norm_squared, Quaternion, Vector3};

/// The number of predictions at every update of the bank angle.
pub const CORRECTIONS: usize = 3;
/// The first change of `cos(bank)` while the slope of the range is unknown.
pub const FIRST_CORRECTION: f64 = 0.1;
/// The least distance in `cos(bank)` between a prediction and the next one of
/// the same update. A shorter one would leave the slope unmeasured, and the
/// slope falls by a hundred during an entry.
pub const LEAST_CORRECTION: f64 = 0.02;
/// rad from the vertical, below which a path has no ground track.
pub const LEAST_TRACK_ANGLE: f64 = 1.0e-6;

/// The parameters of the law, for tables of up to `N` speeds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntryGuidance<T: RealField, const N: usize>
{
  /// rad against the speed relative to the air in m/s.
  pub angle_of_attack: FixedTable<T, N>,
  /// m, half of its width, against the speed relative to the air in m/s.
  pub cross_range_corridor: FixedTable<T, N>,
  /// rad, between zero (lift up) and pi (lift down).
  pub least_bank_angle: T,
  /// rad, between the least bank angle and pi.
  pub greatest_bank_angle: T,
  /// Where the entry ends, and the floor above which the law stays.
  pub bounds: EntryBounds<T>,
  pub limits: EntryLimits<T>,
  /// s, the time constant with which the altitude may approach the one where
  /// a limit or the floor is reached: section 5.4. It must be longer than the
  /// body needs to turn its lift upward, and than the sink speed over `e` times
  /// the acceleration that the lift gives.
  pub limit_time: T,
  /// m, the distance before the site at which the entry is to end. Negative
  /// for an end beyond the site.
  pub final_range: T,
  /// s, between two updates of the size of the bank angle.
  pub update_period: T,
}

impl<T: RealField, const N: usize> EntryGuidance<T, N>
{
  /// In the units of the fields.
  #[allow(clippy::too_many_arguments)]
  pub fn new(
    angle_of_attack: FixedTable<T, N>,
    cross_range_corridor: FixedTable<T, N>,
    least_bank_angle: T,
    greatest_bank_angle: T,
    bounds: EntryBounds<T>,
    limits: EntryLimits<T>,
    limit_time: T,
    final_range: T,
    update_period: T) -> Result<Self, DescentError<T>>
  {
    let (zero, pi) = (T::zero(), T::pi());
    for angle in angle_of_attack.ordinates()
    {
      within(*angle, zero, pi, "angle_of_attack")?;
    }
    for width in cross_range_corridor.ordinates()
    {
      positive(*width, "cross_range_corridor")?;
    }
    within(greatest_bank_angle, zero, pi, "greatest_bank_angle")?;
    within(least_bank_angle, zero, greatest_bank_angle, "least_bank_angle")?;
    if !final_range.is_finite()
    {
      return Err(DescentError::OutOfRange("final_range"));
    }
    Ok(Self {
      angle_of_attack,
      cross_range_corridor,
      least_bank_angle,
      greatest_bank_angle,
      bounds,
      limits,
      limit_time: positive(limit_time, "limit_time")?,
      final_range,
      update_period: not_negative(update_period, "update_period")?,
    })
  }
}

/// What the law remembers between calls.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntryMemory<T: RealField>
{
  /// The solution `cos(bank)` of the last update.
  pub lift_fraction: T,
  /// rad of range per unit of `cos(bank)`, zero while unknown.
  pub range_slope: T,
  /// 1 for a bank to the right, -1 to the left, 0 before the first call.
  pub bank_sign: T,
  /// s, when the size of the bank angle is computed next.
  pub next_update: T,
}

impl<T: RealField> EntryMemory<T>
{
  /// Before the first call, with a first guess of the size of the bank angle in
  /// rad and the time of the first call in s.
  pub fn new(bank_angle: T, time: T) -> Self
  {
    Self {
      lift_fraction: bank_angle.cosine(),
      range_slope: T::zero(),
      bank_sign: T::zero(),
      next_update: time,
    }
  }
}

/// What the law asks for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntryCommand<T: RealField>
{
  /// Body to inertial.
  pub quaternion: Quaternion<T>,
  /// rad
  pub angle_of_attack: T,
  /// rad, positive to the right.
  pub bank_angle: T,
  /// m, positive when the site lies to the right of the ground track.
  pub cross_range: T,
  /// The limits ask for more upward lift than the range does.
  pub held_by_limits: bool,
  /// The speed is at or below the end speed: the next phase begins.
  pub ended: bool,
}

/// rad between two directions, exact for small and large angles.
fn angle_between<T: RealField>(a: &Vector3<T>, b: &Vector3<T>) -> T
{
  norm(&cross(a, b)).arctangent_2(dot(a, b))
}

/// m, how far the site lies to the right of the great circle along which the
/// vehicle moves: equation (5.5). Zero for motion within [`LEAST_TRACK_ANGLE`]
/// of the vertical. Inertial components, positions in m, the velocity relative
/// to the planet in m/s.
pub fn cross_range<T: RealField>(
  position: &Vector3<T>,
  planet_relative_velocity: &Vector3<T>,
  site_position: &Vector3<T>) -> T
{
  let to_the_right = cross(planet_relative_velocity, position);
  let size = norm(&to_the_right);
  let least = T::from_f64(LEAST_TRACK_ANGLE)
    * norm(planet_relative_velocity) * norm(position);
  if !(size > least)
  {
    return T::zero();
  }
  let radius = norm(site_position);
  let one = T::one();
  let sine = (dot(site_position, &to_the_right) / (radius * size))
    .maximum(-one)
    .minimum(one);
  radius * sine.arcsine()
}

/// rad, by how much the ground covered by a prediction exceeds the ground to
/// cover: equation (5.2). `None` when the flight has no end, which counts as
/// too long. `position` is where the vehicle is now, `site_position` where the
/// site is now, both inertial in m; `final_range` in m.
pub fn range_error<T: RealField>(
  planet: &Planet<T>,
  position: &Vector3<T>,
  site_position: &Vector3<T>,
  final_range: T,
  prediction: &EntryPrediction<T>) -> Option<T>
{
  match prediction.end
  {
    EntryEnd::SkippedOut | EntryEnd::StepsUsedUp => None,
    EntryEnd::SpeedReached | EntryEnd::FellShort =>
    {
      let carried = turned_about_spin_axis(
        position, planet.rotation_rate * prediction.duration);
      let covered = angle_between(&carried, &prediction.position);
      let to_cover = angle_between(position, site_position)
        - final_range / norm(site_position);
      Some(covered - to_cover)
    }
  }
}

/// `cos(bank)` and the slope of the range after [`CORRECTIONS`] predictions:
/// section 5.3. `error` returns the range error in rad of a `cos(bank)`.
fn corrected_lift_fraction<T: RealField>(
  error: &impl Fn(T) -> Option<T>,
  least: T,
  greatest: T,
  start: T,
  range_slope: T) -> (T, T)
{
  let zero = T::zero();
  let middle_of = |a: T, b: T| (a + b) / T::from_f64(2.0);
  let shortest = T::from_f64(LEAST_CORRECTION);
  let (mut lower, mut upper) = (least, greatest);
  // Whether the upper end is a flight without a range.
  let mut skips = false;
  let mut x = start.maximum(least).minimum(greatest);
  let mut slope = range_slope;
  let mut previous: Option<(T, T)> = None;
  for i in 0..CORRECTIONS
  {
    let found = error(x);
    let wanted = match found
    {
      Some(value) =>
      {
        if value > zero
        {
          upper = x;
          skips = false;
        }
        else
        {
          lower = x;
        }
        if let Some((other, other_value)) = previous
        {
          let base = x - other;
          if base.absolute_value() + base.absolute_value() > shortest
          {
            let measured = (value - other_value) / base;
            slope = if measured > zero { measured } else { slope };
          }
        }
        previous = Some((x, value));
        let size = if slope > zero { value.absolute_value() / slope }
          else { T::from_f64(FIRST_CORRECTION) };
        let size = if i + 1 < CORRECTIONS { size.maximum(shortest) }
          else { size };
        if value > zero { x - size } else { x + size }
      }
      None =>
      {
        upper = x;
        skips = true;
        middle_of(lower, upper)
      }
    };
    x = if wanted <= lower { lower }
      else if wanted < upper { wanted }
      else if skips { middle_of(lower, upper) }
      else { upper };
  }
  (x, slope)
}

/// The attitude for the entry and the memory for the next call. `site` is where
/// the flight is to end up; `vehicle` is the vehicle at its present mass.
pub fn entry_guidance<T: RealField, const N: usize>(
  guidance: &EntryGuidance<T, N>,
  planet: &Planet<T>,
  atmosphere: &PlanetaryAtmosphere<T>,
  vehicle: &EntryVehicle<T, N>,
  site: &LandingSite<T>,
  navigation: &NavigationState<T>,
  memory: &EntryMemory<T>) -> (EntryCommand<T>, EntryMemory<T>)
{
  let (zero, one) = (T::zero(), T::one());
  let mut memory = *memory;
  let position = &navigation.position;
  let speed = norm(&navigation.air_relative_velocity);
  let site_position =
    site_motion(planet, site, navigation.time).position;
  let least = guidance.greatest_bank_angle.cosine();
  let greatest = guidance.least_bank_angle.cosine();
  let cross_range = cross_range(
    position, &navigation.air_relative_velocity, &site_position);

  let ended = !(speed > guidance.bounds.end_speed);
  if !ended
  {
    if navigation.time >= memory.next_update
    {
      let error = |lift_fraction: T| range_error(
        planet, position, &site_position, guidance.final_range,
        &predict_entry(
          planet, atmosphere, vehicle, &guidance.bounds, position,
          &navigation.velocity, lift_fraction));
      let (lift_fraction, range_slope) = corrected_lift_fraction(
        &error, least, greatest, memory.lift_fraction, memory.range_slope);
      memory.lift_fraction = lift_fraction;
      memory.range_slope = range_slope;
      memory.next_update = navigation.time + guidance.update_period;
    }
    let width = guidance.cross_range_corridor.value(speed);
    if cross_range > width
    {
      memory.bank_sign = one;
    }
    else if cross_range < -width
    {
      memory.bank_sign = -one;
    }
  }
  if memory.bank_sign == zero
  {
    memory.bank_sign = if cross_range < zero { -one } else { one };
  }

  let mut lift_fraction =
    memory.lift_fraction.maximum(least).minimum(greatest);
  let mut held_by_limits = false;
  let angle_of_attack = guidance.angle_of_attack.value(speed);
  let lift = vehicle.lift_and_drag.lift(navigation.mach);
  let pressure = navigation.dynamic_pressure;
  if !ended && lift * pressure > zero
  {
    // Equation (5.3): the altitude may approach the lowest one that the limits
    // and the floor allow like a critically damped oscillator, and no faster.
    let two = T::from_f64(2.0);
    let drag = vehicle.lift_and_drag.drag(navigation.mach);
    let radius = norm(position);
    let density = two * pressure / (speed * speed);
    let gravity = norm(&gravitational_acceleration(planet, position));
    let climb = dot(position, &navigation.velocity) / radius;
    let relief =
      (norm_squared(&navigation.velocity) - climb * climb) / radius;
    let time = guidance.limit_time;
    // The limits move down while the drag slows the vehicle: equation (5.4).
    let slowed =
      speed * (-two * time * drag * pressure / speed).exponential();
    let scale_height = navigation.ambient_pressure / (density * gravity);
    let above_limits = scale_height
      * (guidance.limits.greatest_density(slowed, lift, drag) / density)
        .natural_logarithm();
    let above = above_limits
      .minimum(navigation.altitude - guidance.bounds.floor_altitude);
    let bound = (gravity - relief - (two * climb + above / time) / time)
      / (lift * pressure);
    if bound > lift_fraction
    {
      held_by_limits = true;
      lift_fraction = bound.minimum(greatest);
    }
  }

  let bank_angle = memory.bank_sign * lift_fraction.arccosine();
  let quaternion = if speed > zero
  {
    attitude_from_wind_angles(
      &navigation.air_relative_velocity, position, angle_of_attack, bank_angle)
  }
  else
  {
    navigation.quaternion
  };
  (
    EntryCommand {
      quaternion,
      angle_of_attack,
      bank_angle,
      cross_range,
      held_by_limits,
      ended,
    },
    memory,
  )
}

#[cfg(test)]
mod tests
{
  use super::super::lift_and_drag::LiftAndDrag;
  use super::super::test_flight::{Body, Vector, World};
  use super::*;
  use crate::guidance::attitude_reference::bank_angle;
  use crate::guidance::GuidanceError;
  use cosmos_atmosphere::planet::{
    east_north_up, position_from_geodetic, GeodeticPosition};
  use cosmos_numerical::linear_algebra::fixed_size::{
    add, hamilton_product, scale, subtract, transpose_vector_product};

  /// On the unit sphere.
  fn point(latitude: f64, longitude: f64) -> Vector
  {
    let (sine, cosine) = latitude.sin_cos();
    [cosine * longitude.cos(), cosine * longitude.sin(), sine]
  }

  /// rad between two places, by the haversine formula, and rad from north to
  /// east, the direction of the second place as seen from the first.
  fn way(from: (f64, f64), to: (f64, f64)) -> (f64, f64)
  {
    let across = to.1 - from.1;
    let half = ((to.0 - from.0) / 2.0).sin().powi(2)
      + from.0.cos() * to.0.cos() * (across / 2.0).sin().powi(2);
    let bearing = (across.sin() * to.0.cos()).atan2(
      from.0.cos() * to.0.sin() - from.0.sin() * to.0.cos() * across.cos());
    (2.0 * half.sqrt().asin(), bearing)
  }

  /// m/s, with a direction in rad from north to east and a climb.
  fn velocity(place: (f64, f64), heading: f64, level: f64, climb: f64) -> Vector
  {
    let frame = east_north_up(&GeodeticPosition {
      latitude: place.0, longitude: place.1, altitude: 0.0 });
    transpose_vector_product(
      &frame, &[level * heading.sin(), level * heading.cos(), climb])
  }

  #[test]
  fn the_cross_range_is_that_of_spherical_trigonometry()
  {
    let radius = 6.4e6;
    let from = (0.3, -1.2);
    for to in [(0.35, -1.0), (0.1, -0.7), (0.3, -1.25)]
    {
      for heading in [0.4, 1.5, 3.0, -2.0]
      {
        let (distance, bearing) = way(from, to);
        let expected =
          radius * (distance.sin() * (bearing - heading).sin()).asin();
        let found = cross_range(
          &scale(&point(from.0, from.1), 6.5e6),
          &velocity(from, heading, 5000.0, -800.0),
          &scale(&point(to.0, to.1), radius));
        assert!((found - expected).abs() < 1.0e-6, "{found} {expected}");
      }
    }
    // Straight down there is no track to be beside of.
    let place = point(0.3, 0.2);
    assert_eq!(cross_range(&scale(&place, 6.5e6), &scale(&place, -100.0),
      &scale(&point(0.4, 0.2), radius)), 0.0);
  }

  #[test]
  fn the_range_is_counted_on_the_turning_ground()
  {
    let planet = Planet::earth();
    let (start, end, site) = ((0.3, 0.5), (0.45, 0.8), (0.5, 0.9));
    let duration = 900.0;
    let position = scale(&point(start.0, start.1), 6.5e6);
    // After 900 s the place of the end has gone east with the ground.
    let carried = end.1 + planet.rotation_rate * duration;
    let mut prediction = EntryPrediction {
      end: EntryEnd::SpeedReached,
      duration,
      position: scale(&point(end.0, carried), 6.41e6),
      velocity: [0.0; 3],
      heat_load: 0.0,
      peak_heat_flux: 0.0,
      peak_dynamic_pressure: 0.0,
      peak_load_factor: 0.0,
    };
    let (site_radius, final_range) = (6.378e6, 2.0e4);
    let error = |prediction: &EntryPrediction<f64>| range_error(
      &planet, &position, &scale(&point(site.0, site.1), site_radius),
      final_range, prediction);
    let expected = way(start, end).0
      - (way(start, site).0 - final_range / site_radius);
    assert!((error(&prediction).unwrap() - expected).abs() < 1.0e-12);
    assert!(expected < 0.0);
    // A flight that falls short has a range, one without an end has none.
    prediction.end = EntryEnd::FellShort;
    assert!(error(&prediction).is_some());
    for end in [EntryEnd::SkippedOut, EntryEnd::StepsUsedUp]
    {
      assert_eq!(error(&EntryPrediction { end, ..prediction }), None);
    }
  }

  #[test]
  fn three_corrections_solve_what_an_entry_puts_to_them()
  {
    let (least, greatest) = (-0.8, 0.98);
    // The range grows faster and faster with cos(bank). From a first guess and
    // no slope, three calls of three predictions reach the root to 2e-4: they
    // end with a secant over LEAST_CORRECTION.
    for root in [-0.5_f64, 0.1, 0.7]
    {
      let error = |x: f64| Some((1.5 * x).exp() - (1.5 * root).exp());
      let (mut x, mut slope) = (0.4, 0.0);
      let mut miss: f64 = 1.0;
      for _ in 0..3
      {
        (x, slope) = corrected_lift_fraction(&error, least, greatest, x, slope);
        assert!((x - root).abs() < miss.max(2.0e-4), "{root} {x}");
        miss = (x - root).abs();
      }
      assert!(miss < 2.0e-4, "{root} {x}");
      // The slope is that of the range at the root, though not to its last bit.
      assert!((slope / (1.5 * (1.5 * root).exp()) - 1.0).abs() < 0.05);
    }
    // A slope a hundred times too steep, as it is left by an earlier part of
    // the entry, does not hold the solution back.
    let error = |x: f64| Some(0.01 * (x - 0.6));
    let (x, slope) = corrected_lift_fraction(&error, least, greatest, 0.2, 1.0);
    assert!((x - 0.6).abs() < 1.0e-9 && (slope - 0.01).abs() < 1.0e-12, "{x}");
    // A solution stays where it is.
    let again = corrected_lift_fraction(&error, least, greatest, x, slope).0;
    assert!((again - 0.6).abs() < 1.0e-9, "{again}");
  }

  #[test]
  fn a_target_out_of_reach_drives_the_bank_angle_to_its_limit()
  {
    let (least, greatest) = (-0.8, 0.98);
    for (offset, limit) in [(5.0, least), (-5.0, greatest)]
    {
      let error = |x: f64| Some(x + offset);
      let (x, _) = corrected_lift_fraction(&error, least, greatest, 0.3, 0.0);
      let (x, slope) = corrected_lift_fraction(&error, least, greatest, x, 1.0);
      assert_eq!(x, limit);
      assert_eq!(slope, 1.0);
    }
  }

  #[test]
  fn a_flight_that_skips_out_counts_as_too_long()
  {
    // No range above 0.3, a root just below it.
    let error = |x: f64| if x > 0.3 { None } else { Some(x - 0.25) };
    let (mut x, mut slope) = (0.9, 0.0);
    for _ in 0..4
    {
      (x, slope) = corrected_lift_fraction(&error, -0.8, 0.98, x, slope);
    }
    assert!((x - 0.25).abs() < 1.0e-6, "{x}");
    // When everything skips, the lift turns down as far as it may.
    let nothing = |_: f64| None;
    let mut x = 0.9;
    for _ in 0..8
    {
      (x, _) = corrected_lift_fraction(&nothing, -0.8, 0.98, x, 0.0);
    }
    assert!(x < -0.55, "{x}");
  }

  fn vehicle() -> EntryVehicle<f64, 2>
  {
    EntryVehicle::new(
      LiftAndDrag::new(&[1.0, 30.0], &[1.6e-3; 2], &[3.9e-3; 2]).unwrap(),
      4.5, 1.75e-4).unwrap()
  }

  fn guidance() -> EntryGuidance<f64, 2>
  {
    EntryGuidance::new(
      FixedTable::new(&[1000.0, 8000.0], &[1.2, 1.0]).unwrap(),
      FixedTable::new(&[1000.0, 8000.0], &[2.0e3, 8.0e4]).unwrap(),
      0.2, 2.6, EntryBounds::new(700.0, 1.0e4, 1.3e5).unwrap(),
      EntryLimits::new(2.0e4, 4.0, 8.0e5, 4.5, 1.75e-4).unwrap(),
      15.0, 2.0e4, 20.0).unwrap()
  }

  const START: (f64, f64) = (0.3, 0.5);

  /// At an altitude in m, with a velocity over the ground of (0.3, 0.5).
  fn state(world: &World, altitude: f64, relative: &Vector) -> Body
  {
    let place = GeodeticPosition {
      latitude: START.0, longitude: START.1, altitude };
    let position = position_from_geodetic(&world.planet, &place);
    let rate = world.planet.rotation_rate;
    Body {
      time: 0.0,
      position,
      velocity: add(relative, &[-rate * position[1], rate * position[0], 0.0]),
      mass: 1.3e5,
      quaternion: [0.5, 0.5, -0.5, 0.5],
    }
  }

  #[test]
  fn the_body_flies_at_the_commanded_wind_angles()
  {
    let world = World::earth();
    let site = world.site(0.4, 0.9);
    for speed in [7000.0, 3000.0]
    {
      let body =
        state(&world, 7.0e4, &velocity(START, 1.2, speed, -50.0));
      let navigation = body.navigation(&world);
      let (command, memory) = entry_guidance(
        &guidance(), &world.planet, &world.atmosphere, &vehicle(), &site,
        &navigation, &EntryMemory::new(1.0, 0.0));
      let nose = Body { quaternion: command.quaternion, ..body }.nose();
      let air = navigation.air_relative_velocity;
      let angle = angle_between(&nose, &air);
      let expected = 1.2 - 0.2 * (norm(&air) - 1000.0) / 7000.0;
      assert!((angle - expected).abs() < 1.0e-12);
      assert_eq!(command.angle_of_attack, guidance().angle_of_attack
        .value(norm(&air)));
      let bank = bank_angle(&command.quaternion, &air, &body.position);
      assert!((bank - command.bank_angle).abs() < 1.0e-9);
      assert!((bank.abs().cos() - memory.lift_fraction).abs() < 1.0e-9);
      assert_eq!(memory.next_update, 20.0);
      assert!(!command.ended && !command.held_by_limits);
    }
  }

  #[test]
  fn the_bank_angle_changes_sides_only_outside_the_corridor()
  {
    let world = World::earth();
    // 0.1 rad to the north-east; 1.2 rad is nearly the way there.
    let to = (0.35, 0.6);
    let site = world.site(to.0, to.1);
    let bearing = way(START, to).1;
    let speed: f64 = 4500.0;
    let width = guidance().cross_range_corridor.value(speed);
    let once = |turn: f64, sign: f64| {
      let body = state(
        &world, 6.0e4, &velocity(START, bearing + turn, speed, -30.0));
      let memory = EntryMemory {
        bank_sign: sign, next_update: 1.0e9, ..EntryMemory::new(1.0, 0.0) };
      let (command, memory) = entry_guidance(
        &guidance(), &world.planet, &world.atmosphere, &vehicle(), &site,
        &body.navigation(&world), &memory);
      assert_eq!(command.bank_angle.signum(), memory.bank_sign);
      (command.cross_range, memory.bank_sign)
    };
    // The track passes the site by the distance times the turn.
    let turn = width / (way(START, to).0 * world.planet.equatorial_radius);
    for sign in [1.0, -1.0]
    {
      let (inside, kept) = once(sign * 0.8 * turn, sign);
      assert!(inside * sign < 0.0 && inside.abs() < width, "{inside} {width}");
      assert_eq!(kept, sign);
      let (outside, changed) = once(sign * 1.2 * turn, sign);
      assert!(outside.abs() > width);
      assert_eq!(changed, -sign);
      // The first call takes the side of the site at once.
      assert_eq!(once(sign * 0.1 * turn, 0.0).1, -sign);
    }
  }

  #[test]
  fn at_rest_or_below_the_end_speed_the_entry_is_over()
  {
    let world = World::earth();
    let site = world.site(0.3, 0.51);
    let memory = EntryMemory::new(1.0, 0.0);
    for (relative, moves) in
      [([0.0; 3], false), (velocity(START, 1.2, 650.0, -100.0), true)]
    {
      let mut navigation =
        state(&world, 2.5e4, &relative).navigation(&world);
      if !moves
      {
        // The sum of two velocities is not exactly at rest.
        navigation.air_relative_velocity = [0.0; 3];
        navigation.dynamic_pressure = 0.0;
        navigation.mach = 0.0;
      }
      let (command, after) = entry_guidance(
        &guidance(), &world.planet, &world.atmosphere, &vehicle(), &site,
        &navigation, &memory);
      assert!(command.ended);
      assert_eq!(after.lift_fraction, memory.lift_fraction);
      assert_eq!(after.next_update, memory.next_update);
      assert!(command.quaternion.iter().all(|part| part.is_finite()));
      assert_eq!(command.quaternion == navigation.quaternion, !moves);
      assert!(command.cross_range.is_finite());
    }
  }

  /// The planet, its air and the site turn together, so an entry that starts a
  /// few hours later over the same ground is the same entry, turned about the
  /// spin axis.
  #[test]
  fn the_law_depends_neither_on_the_clock_nor_on_the_inertial_axes()
  {
    let world = World::earth();
    let site = world.site(0.45, 1.0);
    let early = state(&world, 7.5e4, &velocity(START, 1.1, 6800.0, -40.0));
    let delay = 12_000.0;
    let angle = world.planet.rotation_rate * delay;
    let turn = [(0.5 * angle).cos(), 0.0, 0.0, (0.5 * angle).sin()];
    let late = Body {
      time: delay,
      position: turned_about_spin_axis(&early.position, angle),
      velocity: turned_about_spin_axis(&early.velocity, angle),
      quaternion: hamilton_product(&turn, &early.quaternion),
      ..early
    };
    let call = |body: &Body| entry_guidance(
      &guidance(), &world.planet, &world.atmosphere, &vehicle(), &site,
      &body.navigation(&world), &EntryMemory::new(1.0, body.time));
    let ((one, first), (other, second)) = (call(&early), call(&late));
    assert!((one.bank_angle - other.bank_angle).abs() < 1.0e-7);
    assert!((one.cross_range - other.cross_range).abs() < 1.0e-3);
    assert!((first.range_slope - second.range_slope).abs() < 1.0e-6);
    let turned = hamilton_product(&turn, &one.quaternion);
    let same: f64 = turned.iter().zip(&other.quaternion)
      .map(|(a, b)| a * b).sum();
    assert!((same.abs() - 1.0).abs() < 1.0e-12, "{same}");
    assert!(norm(&subtract(&early.position, &late.position)) > 1.0e6);
  }

  #[test]
  fn parameters_without_meaning_are_refused()
  {
    let good = guidance();
    let build = |alpha: f64, width: f64, bank: [f64; 2], time: f64, range: f64,
      period: f64| EntryGuidance::<f64, 2>::new(
        FixedTable::new(&[1.0, 2.0], &[alpha, 1.0]).unwrap(),
        FixedTable::new(&[1.0, 2.0], &[width, 1.0]).unwrap(),
        bank[0], bank[1], good.bounds, good.limits, time, range, period);
    let pi = std::f64::consts::PI;
    assert!(build(1.0, 1.0, [0.0, pi], 10.0, -5.0, 0.0).is_ok());
    for (found, name) in [
      (build(3.2, 1.0, [0.0, 1.0], 10.0, 0.0, 1.0), "angle_of_attack"),
      (build(1.0, 1.0, [0.0, 3.2], 10.0, 0.0, 1.0), "greatest_bank_angle"),
      (build(1.0, 1.0, [1.1, 1.0], 10.0, 0.0, 1.0), "least_bank_angle"),
      (build(1.0, 1.0, [0.0, 1.0], 10.0, f64::NAN, 1.0), "final_range")]
    {
      assert_eq!(found, Err(DescentError::OutOfRange(name)));
    }
    for (found, name) in [
      (build(1.0, 0.0, [0.0, 1.0], 10.0, 0.0, 1.0), "cross_range_corridor"),
      (build(1.0, 1.0, [0.0, 1.0], 0.0, 0.0, 1.0), "limit_time")]
    {
      assert_eq!(found, Err(DescentError::Guidance(
        GuidanceError::NotPositive(name))));
    }
    assert!(build(1.0, 1.0, [0.0, 1.0], 10.0, 0.0, -1.0).is_err());
  }
}
