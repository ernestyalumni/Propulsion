//! Entry guidance: an angle of attack from a table, a bank angle whose size
//! sets the range and whose sign sets the cross-range.
//!
//! Section 5 of `documents/derivations/EntryAndLandingGuidance.md`. The size
//! comes from a predictor-corrector on the range, with `cos(bank)` as its
//! unknown because the range is nearly proportional to it.

use super::entry_corridor::{glide_lift_fraction, EntryLimits};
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
/// The slope is not measured between points of `cos(bank)` that are closer
/// than this: the range has kinks of the size of the interpolation at its end.
pub const SMALLEST_SLOPE_BASE: f64 = 1.0e-3;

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
  pub bounds: EntryBounds<T>,
  pub limits: EntryLimits<T>,
  /// m/s relative to the air, below which the bank angle is held.
  pub hold_speed: T,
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
    hold_speed: T,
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
    if !(hold_speed >= bounds.end_speed && hold_speed.is_finite())
    {
      return Err(DescentError::OutOfRange("hold_speed"));
    }
    Ok(Self {
      angle_of_attack,
      cross_range_corridor,
      least_bank_angle,
      greatest_bank_angle,
      bounds,
      limits,
      hold_speed,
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
  /// The corridor of section 4.1 asked for more vertical lift than the range.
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
/// vehicle moves: equation (5.3). Zero for motion along the vertical. Inertial
/// components, positions in m, the velocity relative to the planet in m/s.
pub fn cross_range<T: RealField>(
  position: &Vector3<T>,
  planet_relative_velocity: &Vector3<T>,
  site_position: &Vector3<T>) -> T
{
  let to_the_right = cross(planet_relative_velocity, position);
  let size = norm(&to_the_right);
  if !(size > T::zero())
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
  let (mut lower, mut upper) = (least, greatest);
  let mut x = start.maximum(least).minimum(greatest);
  let mut slope = range_slope;
  let mut previous: Option<(T, T)> = None;
  for _ in 0..CORRECTIONS
  {
    let found = error(x);
    let wanted = match found
    {
      Some(value) =>
      {
        if value > zero { upper = x } else { lower = x }
        if let Some((other, other_value)) = previous
        {
          let base = x - other;
          if base.absolute_value() > T::from_f64(SMALLEST_SLOPE_BASE)
          {
            let measured = (value - other_value) / base;
            slope = if measured > zero { measured } else { slope };
          }
        }
        previous = Some((x, value));
        let first = T::from_f64(FIRST_CORRECTION);
        if slope > zero { x - value / slope }
        else if value > zero { x - first }
        else { x + first }
      }
      None =>
      {
        upper = x;
        middle_of(lower, upper)
      }
    };
    x = if wanted > lower && wanted < upper { wanted }
      else if wanted >= upper && upper == greatest { greatest }
      else if wanted <= lower && lower == least { least }
      else { middle_of(lower, upper) };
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

  if speed > guidance.hold_speed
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

  // The bound (4.6), with the centrifugal relief of the inertial speed.
  let mut lift_fraction =
    memory.lift_fraction.maximum(least).minimum(greatest);
  let mut held_by_limits = false;
  let angle_of_attack = guidance.angle_of_attack.value(speed);
  let ended = !(speed > guidance.bounds.end_speed);
  if speed > zero
  {
    let lift = vehicle.lift_and_drag.lift(navigation.mach);
    let drag = vehicle.lift_and_drag.drag(navigation.mach);
    let radius = norm(position);
    let relief =
      (speed * speed - norm_squared(&navigation.velocity)) / radius;
    let bound = glide_lift_fraction(
      guidance.limits.greatest_density(speed, lift, drag),
      speed,
      radius,
      norm(&gravitational_acceleration(planet, position)) + relief,
      lift).minimum(greatest);
    held_by_limits = !ended && bound > lift_fraction;
    lift_fraction = if held_by_limits { bound } else { lift_fraction };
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
