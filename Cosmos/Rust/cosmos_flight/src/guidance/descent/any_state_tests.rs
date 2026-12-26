//! Every law answers every state with a command that a vehicle can follow:
//! over the poles, below the ground, rising, at rest, at 12 km/s, with a site
//! on the other side of the planet and with a memory that fits nothing.

use super::belly_flop::{
  belly_flop_guidance, straight_fall_miss, BellyFlopGuidance,
  BellyFlopMemory};
use super::crossflow_drag::CrossflowDrag;
use super::entry_corridor::EntryLimits;
use super::entry_guidance::{entry_guidance, EntryGuidance, EntryMemory};
use super::entry_prediction::{EntryBounds, EntryVehicle};
use super::landing_burn::{
  landing_ignition, predict_landing_burn, LandingBurn};
use super::landing_guidance::{
  landing_guidance, natural_displacement, LandingGuidance, LandingMemory};
use super::landing_site::{relative_state, site_motion, LandingSite};
use super::lift_and_drag::LiftAndDrag;
use super::test_flight::{Body, Dice, Vector, World};
use crate::guidance::engine_capability::EngineCapability;
use cosmos_atmosphere::planet::{
  east_north_up, position_from_geodetic, GeodeticPosition};
use cosmos_numerical::interpolation::fixed_table::FixedTable;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, dot, norm, normalized_quaternion, transpose_vector_product};

/// One of the values, by chance.
fn pick(dice: &mut Dice, values: &[f64]) -> f64
{
  let part = 0.5 * (dice.roll() + 1.0) * values.len() as f64;
  values[(part as usize).min(values.len() - 1)]
}

fn vector(dice: &mut Dice) -> Vector
{
  [dice.roll(), dice.roll(), dice.roll()]
}

fn is_unit(values: &[f64]) -> bool
{
  let square: f64 = values.iter().map(|value| value * value).sum();
  (square - 1.0).abs() < 1.0e-9
}

#[test]
fn every_state_gets_a_command_that_can_be_followed()
{
  let engines = |count: f64| EngineCapability::new(
    2.4e6 * count, 1.3 * count, 700.0 * count, 0.4, 1.0).unwrap();
  let speeds = [700.0, 8000.0];
  let entry_law = EntryGuidance::<f64, 2>::new(
    FixedTable::new(&speeds, &[1.2, 1.0]).unwrap(),
    FixedTable::new(&speeds, &[2.0e3, 8.0e4]).unwrap(),
    0.0, 3.1, EntryBounds::new(300.0, 0.0, 1.5e5).unwrap(),
    EntryLimits::new(2.0e4, 4.0, 8.0e5, 4.5, 1.75e-4).unwrap(),
    15.0, 2.0e4, 0.0).unwrap();
  let vehicle = EntryVehicle::<f64, 2>::new(
    LiftAndDrag::new(&[1.0, 30.0], &[1.6e-3; 2], &[3.9e-3; 2]).unwrap(),
    4.5, 1.75e-4).unwrap();
  let landing_law = LandingGuidance::new(0.5, 0.05, 0.2, 1.0, 0.3).unwrap();
  let fall_law = BellyFlopGuidance::new(0.3, 3.0, 0.02).unwrap();
  let mut dice = Dice(77);
  for round in 0..800
  {
    let world = if round % 2 == 0 { World::earth() } else { World::mars() };
    let quarter = std::f64::consts::FRAC_PI_2;
    let latitude = pick(&mut dice, &[quarter, -quarter, 0.0, 0.5, -1.2]);
    let longitude = pick(&mut dice, &[0.0, 3.14, -2.0]);
    let place = GeodeticPosition {
      latitude, longitude,
      altitude: pick(&mut dice,
        &[-30.0, 0.0, 1.0e-6, 0.5, 20.0, 800.0, 5.0e3, 4.0e4, 9.0e4, 1.4e5]) };
    let position = position_from_geodetic(&world.planet, &place);
    let direction = pick(&mut dice, &[0.0, 1.0, 1.0, 1.0]);
    let speed = direction * pick(&mut dice,
      &[1.0e-9, 0.01, 3.0, 70.0, 299.0, 301.0, 2000.0, 7500.0, 1.2e4]);
    let along = vector(&mut dice).map(|part| part * speed);
    let relative = match round % 5
    {
      // Straight down, straight up, level, and any other way.
      0 => [0.0, 0.0, -speed],
      1 => [0.0, 0.0, speed],
      2 => [speed, 0.0, 0.0],
      _ => along,
    };
    let rate = world.planet.rotation_rate;
    let body = Body {
      time: pick(&mut dice, &[0.0, 5.0e4]),
      position,
      velocity: add(
        &transpose_vector_product(&east_north_up(&place), &relative),
        &[-rate * position[1], rate * position[0], 0.0]),
      mass: pick(&mut dice, &[1.0e3, 1.3e5, 5.0e6]),
      quaternion: normalized_quaternion(
        &[1.0 + dice.roll(), dice.roll(), dice.roll(), dice.roll()]),
    };
    let navigation = body.navigation(&world);
    // The site below the vehicle, near it, or anywhere on the planet.
    let below = world.site(
      latitude, longitude - rate * body.time);
    let site: LandingSite<f64> = match round % 3
    {
      0 => below,
      1 => world.site(latitude * 0.9999, longitude - rate * body.time + 1.0e-4),
      _ => world.site(-latitude, longitude + 3.0),
    };
    let told = format!("{round} {place:?} {relative:?} {:?}", body.mass);

    // Entry.
    let mut memory = EntryMemory::new(1.0, 0.0);
    memory.range_slope = pick(&mut dice, &[0.0, 1.0e-6, 1.0, 100.0]);
    let (command, after) = entry_guidance(
      &entry_law, &world.planet, &world.atmosphere, &vehicle, &site,
      &navigation, &memory);
    assert!(is_unit(&command.quaternion), "{told} {command:?}");
    assert!(command.bank_angle.abs() <= 3.1 + 1.0e-12, "{told} {command:?}");
    assert!(command.cross_range.is_finite() && after.lift_fraction.is_finite()
      && after.range_slope.is_finite(), "{told} {after:?}");

    // The burn, the fall, the landing.
    let has_switch = pick(&mut dice, &[0.0, 40.0]);
    let burn = LandingBurn::new(
      engines(3.0), engines(1.0), has_switch, 0.6, 0.7,
      pick(&mut dice, &[0.0, 4.0]), pick(&mut dice, &[0.0, 0.4]),
      CrossflowDrag::new(550.0, 60.0).unwrap(),
      pick(&mut dice, &[0.0, 40.0]), 2.0).unwrap();
    let relative = relative_state(&world.planet, &site, &navigation);
    let prediction = predict_landing_burn(
      &burn, &world.planet, &world.atmosphere, &site, &navigation);
    assert!(!prediction.stops || (prediction.stop_height.is_finite()
      && prediction.displacement.iter().all(|part| part.is_finite())
      && prediction.duration >= 0.0 && prediction.propellant >= 0.0),
      "{told} {prediction:?}");
    landing_ignition(&prediction, 1.0, 10.0);
    let miss = straight_fall_miss(
      &burn, &world.planet, &world.atmosphere, &site, &navigation);
    let (glide, _) = belly_flop_guidance(
      &fall_law, &relative, &navigation, &miss,
      &BellyFlopMemory::new(&navigation, &relative.up));
    assert!(is_unit(&glide.quaternion), "{told} {glide:?}");
    assert!((glide.angle_of_attack - std::f64::consts::FRAC_PI_2).abs()
      <= 0.3 + 1.0e-12, "{told} {glide:?}");

    let mut memory = LandingMemory::new();
    memory.turned = dice.roll() > 0.0;
    memory.second_engines = dice.roll() > 0.5;
    memory.tracking = dice.roll() > 0.5;
    memory.toward_gate = dice.roll() > 0.0;
    memory.deceleration = pick(&mut dice, &[0.0, 15.0]);
    let (command, after) = landing_guidance(
      &landing_law, &burn, &relative, &navigation, &memory);
    assert!(is_unit(&command.quaternion) && is_unit(&command.thrust_direction),
      "{told} {command:?}");
    assert!(command.throttle == 0.0
      || (command.throttle >= 0.4 && command.throttle <= 1.0),
      "{told} {command:?}");
    assert!(dot(&command.thrust_direction, &relative.up)
      >= 0.5_f64.cos() - 1.0e-9, "{told} {command:?}");
    assert!(command.demand.is_finite() && command.time_to_touchdown >= 0.0
      && norm(&command.aim_offset).is_finite(), "{told} {command:?}");
    assert!(after.deceleration.is_finite(), "{told} {after:?}");
    let range = natural_displacement(&burn, &relative, &navigation);
    assert!(norm(&range).is_finite(), "{told}");
    assert!(norm(&site_motion(&world.planet, &site, body.time).up) > 0.999);
  }
}
