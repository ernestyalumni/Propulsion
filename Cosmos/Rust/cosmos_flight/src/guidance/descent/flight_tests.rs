//! Landings flown in a closed loop, from the fall to the ground.
//!
//! The vehicles are invented round numbers; none of them describes a real one.

use super::belly_flop::BellyFlopGuidance;
use super::crossflow_drag::CrossflowDrag;
use super::divert_reach::divert_reach;
use super::landing_burn::LandingBurn;
use super::landing_guidance::{
  landing_guidance, natural_displacement, sideways_demand, vertical_stop,
  LandingGuidance, LandingMemory};
use super::landing_site::{relative_state, turned_about_spin_axis};
use super::test_flight::{
  isothermal, navigation_at, Body, Dice, LandingCase, Touchdown, World};
use crate::guidance::engine_capability::EngineCapability;
use crate::guidance::navigation_state::NavigationState;
use cosmos_atmosphere::planet::{east_north_up, geodetic_position, Planet};
use cosmos_numerical::linear_algebra::fixed_size::{
  add, add_scaled, dot, hamilton_product, norm, quaternion_from_axis_angle,
  scale, subtract, transpose_vector_product};

/// 300 t that fall engines first and land on thirteen engines, then three.
fn booster() -> LandingCase
{
  let world = World::earth();
  let site = world.site(0.45, -1.7);
  let engines = |count: f64| EngineCapability::new(
    2.4e6 * count, 1.3 * count, 700.0 * count, 0.4, 1.0).unwrap();
  LandingCase {
    world,
    site,
    burn: LandingBurn::new(
      engines(13.0), engines(3.0), 40.0, 0.5, 0.75, 0.0, 0.0,
      CrossflowDrag::new(700.0, 70.0).unwrap(), 40.0, 2.0).unwrap(),
    guidance: LandingGuidance::new(0.35, 0.03, 0.15, 1.5, 0.5).unwrap(),
    altitude_margin: 10.0,
    glide: None,
    falling_areas: [700.0, 70.0],
    burning_areas: [700.0, 40.0],
    thrust_error: 0.0,
    turn_rate: 0.2,
    throttle_lag: 0.15,
    step: 0.05,
  }
}

/// 130 t that fall on their belly, turn in 4 s and land on three engines, then
/// one.
fn ship() -> LandingCase
{
  let world = World::earth();
  let site = world.site(0.45, -1.7);
  let engines = |count: f64| EngineCapability::new(
    2.4e6 * count, 1.3 * count, 700.0 * count, 0.4, 1.0).unwrap();
  LandingCase {
    world,
    site,
    burn: LandingBurn::new(
      engines(3.0), engines(1.0), 15.0, 0.55, 0.75, 4.0, 0.0,
      CrossflowDrag::new(550.0, 60.0).unwrap(), 0.0, 1.5).unwrap(),
    guidance: LandingGuidance::new(0.35, 0.03, 0.2, 1.0, 0.3).unwrap(),
    altitude_margin: 10.0,
    glide: None,
    falling_areas: [550.0, 60.0],
    burning_areas: [550.0, 30.0],
    thrust_error: 0.0,
    turn_rate: 0.4,
    throttle_lag: 0.15,
    step: 0.05,
  }
}

/// 200 t that reach the ground of Mars at twice the speed of sound and more,
/// and land on three engines, then one. The drag is left out of the prediction.
fn mars_ship() -> LandingCase
{
  let world = World::mars();
  let site = world.site(0.32, 1.3);
  let engines = |count: f64| EngineCapability::new(
    2.5e6 * count, 4.5 * count, 680.0 * count, 0.4, 1.0).unwrap();
  LandingCase {
    world,
    site,
    burn: LandingBurn::new(
      engines(3.0), engines(1.0), 15.0, 0.7, 0.75, 0.0, 0.0,
      CrossflowDrag::new(600.0, 100.0).unwrap(), 0.0, 2.0).unwrap(),
    guidance: LandingGuidance::new(1.4, 0.03, 0.2, 1.5, 0.5).unwrap(),
    altitude_margin: 60.0,
    glide: None,
    falling_areas: [600.0, 100.0],
    burning_areas: [100.0, 10.0],
    thrust_error: 0.0,
    turn_rate: 0.2,
    throttle_lag: 0.15,
    step: 0.05,
  }
}

/// The greatest numbers of many landings.
#[derive(Debug, Default)]
struct Worst
{
  /// m, from the site.
  miss: f64,
  /// m, of the miss from what the law had announced.
  surprise: f64,
  /// m/s
  descent_speed: f64,
  sideways_speed: f64,
  /// rad
  tilt: f64,
}

impl Worst
{
  fn take(&mut self, end: &Touchdown)
  {
    assert!(end.height <= 0.0, "still in the air: {end:?}");
    self.miss = self.miss.max(end.miss);
    self.surprise = self.surprise.max((end.miss - end.aim_offset).abs());
    self.descent_speed = self.descent_speed.max(end.descent_speed);
    self.sideways_speed = self.sideways_speed.max(end.sideways_speed);
    self.tilt = self.tilt.max(end.tilt);
  }

  /// Whether nothing exceeds a miss in m, a surprise in m, a speed down and a
  /// speed aside in m/s, and a tilt in rad.
  fn stays_below(&self, limits: [f64; 5]) -> bool
  {
    let found = [self.miss, self.surprise, self.descent_speed,
      self.sideways_speed, self.tilt];
    (0..5).all(|i| found[i] <= limits[i])
  }
}

#[test]
fn a_booster_lands_with_wrong_thrust_wind_and_a_wrong_start()
{
  // The thrust within 3 percent, 15 m/s of wind from any side, 4 m/s of
  // sideways speed. Within 40 m of the vertical the burn reaches the site or
  // misses it by a few metres; further away it says by how much.
  let mut dice = Dice(1);
  for (spread, limits) in [
    (40.0, [15.0, 0.2, 3.1, 0.15, 0.04]),
    (150.0, [160.0, 0.2, 3.1, 0.2, 0.04])]
  {
    let mut case = booster();
    let mut worst = Worst::default();
    for _ in 0..24
    {
      case.world.wind = [15.0 * dice.roll(), 15.0 * dice.roll()];
      case.thrust_error = 0.03 * dice.roll();
      let body = case.start(
        [spread * dice.roll(), spread * dice.roll(), 1900.0],
        [4.0 * dice.roll(), 4.0 * dice.roll(), -345.0], 3.0e5,
        [0.0, 0.0, 1.0]);
      worst.take(&case.fly(body));
    }
    assert!(worst.stays_below(limits), "{worst:.2?}");
  }
}

#[test]
fn a_ship_lands_after_its_turn_from_the_belly_flop()
{
  // It falls at terminal speed. The turn carries it 22 m aside, which the
  // prediction knows. Winds up to 8 m/s, sideways speeds up to 2 m/s.
  let mut dice = Dice(2);
  let mut case = ship();
  let nose = [1.0, 0.0, 0.0];
  let range =
    case.range(case.start([0.0, 0.0, 700.0], [0.0, 0.0, -66.0], 1.3e5, nose));
  assert!(range[0] < -20.0 && range[0] > -25.0);
  let mut worst = Worst::default();
  for _ in 0..24
  {
    case.world.wind = [8.0 * dice.roll(), 8.0 * dice.roll()];
    case.thrust_error = 0.03 * dice.roll();
    let body = case.start(
      [10.0 * dice.roll() - range[0], 10.0 * dice.roll() - range[1], 700.0],
      [2.0 * dice.roll(), 2.0 * dice.roll(), -66.0], 1.3e5, nose);
    worst.take(&case.fly(body));
  }
  assert!(worst.stays_below([35.0, 0.1, 2.0, 0.15, 0.04]), "{worst:.2?}");
}

#[test]
fn a_ship_lands_on_mars_from_supersonic_speed()
{
  // Altitude in m, speed in m/s and angle below the horizontal in degrees; the
  // least Mach number at ignition; the greatest miss in m. The site lies
  // within 150 m of the natural point, the thrust is wrong by 3 percent, the
  // wind blows with 20 m/s. A shallow and slow burn is the hardest: it has the
  // least time for its horizontal speed.
  let mut dice = Dice(3);
  for (height, speed, degrees, least_mach, greatest_miss) in [
    (4500.0, 640.0, 20.0_f64, 2.7, 30.0), (2800.0, 640.0, 12.0, 2.7, 80.0),
    (3500.0, 500.0, 25.0, 2.1, 70.0), (2300.0, 500.0, 15.0, 2.1, 170.0),
    (6000.0, 520.0, 70.0, 2.2, 1.0)]
  {
    let mut case = mars_ship();
    let angle = degrees.to_radians();
    let velocity = [speed * angle.cos(), 0.0, -speed * angle.sin()];
    let nose = [-angle.cos(), 0.0, angle.sin()];
    let start = case.start([0.0, 0.0, height], velocity, 2.0e5, nose);
    let range = case.range(start);
    let (lit, _) = case.fall(start).unwrap();
    assert!(lit.navigation(&case.world).mach > least_mach);
    let mut worst = Worst::default();
    for _ in 0..12
    {
      case.world.wind = [20.0 * dice.roll(), 20.0 * dice.roll()];
      case.thrust_error = 0.03 * dice.roll();
      let body = case.start(
        [150.0 * dice.roll() - range[0], 150.0 * dice.roll() - range[1],
          height], velocity, 2.0e5, nose);
      worst.take(&case.fly(body));
    }
    assert!(worst.stays_below([greatest_miss, 0.4, 2.7, 0.35, 0.06]),
      "{degrees} {speed} {worst:.2?}");
  }
}

/// A vertical landing on one set of engines over a large planet without air.
fn vacuum_lander(first_throttle: f64) -> LandingCase
{
  let (gravity, radius) = (9.81, 1.0e9);
  let world = World {
    planet: Planet::new(
      gravity * radius * radius, radius, 0.0, 0.0, 0.0, gravity).unwrap(),
    atmosphere: isothermal(250.0, 0.029, 1.4, gravity, radius, 1.0e-9),
    wind: [0.0; 2],
  };
  let site = world.site(0.0, 0.0);
  let engines =
    EngineCapability::new(7.0e6, 0.0, 7.0e6 / 3300.0, 0.2, 1.0).unwrap();
  LandingCase {
    world,
    site,
    burn: LandingBurn::new(
      engines, engines, 0.0, first_throttle, first_throttle, 0.0, 0.0,
      CrossflowDrag::new(0.0, 0.0).unwrap(), 0.0, 1.0).unwrap(),
    guidance: LandingGuidance::new(0.5, 0.03, 0.2, 1.0, 0.5).unwrap(),
    altitude_margin: 5.0,
    glide: None,
    falling_areas: [0.0; 2],
    burning_areas: [0.0; 2],
    thrust_error: 0.0,
    turn_rate: 0.3,
    throttle_lag: 0.05,
    step: 0.05,
  }
}

/// kg, the least propellant that brings a mass in kg from a height in m and a
/// speed of descent in m/s down to the ground at the speed `last`: equation
/// (10.2), free fall and then full thrust, by bisection on what is burned.
fn least_propellant(
  mass: f64, height: f64, speed: f64, last: f64, gravity: f64,
  engines: &EngineCapability<f64>) -> f64
{
  let flow = engines.mass_flow;
  let exhaust = engines.vacuum_thrust / flow;
  let (mut low, mut high) = (0.0, 0.9 * mass);
  for _ in 0..200
  {
    let burned = 0.5 * (low + high);
    let time = burned / flow;
    let logarithm = (mass / (mass - burned)).ln();
    let first = last + exhaust * logarithm - gravity * time;
    let depth = first * time + 0.5 * gravity * time * time
      - exhaust / flow * (burned - (mass - burned) * logarithm);
    // Faster at the ignition than the fall can have made it: too much burned.
    if first * first + 2.0 * gravity * depth
      > speed * speed + 2.0 * gravity * height
    {
      high = burned;
    }
    else
    {
      low = burned;
    }
  }
  low
}

#[test]
fn no_landing_is_cheaper_than_the_cheapest()
{
  let (mass, height, speed) = (1.5e5, 2500.0, 60.0);
  let mut before = f64::MAX;
  for throttle in [0.5, 0.65, 0.8, 0.92]
  {
    let case = vacuum_lander(throttle);
    let body = case.start(
      [0.0, 0.0, height], [0.0, 0.0, -speed], mass, [0.0, 0.0, 1.0]);
    let end = case.fly(body);
    assert!(end.height <= 0.0 && end.descent_speed < 1.5, "{end:?}");
    // The gravity at the start is the weakest on the way.
    let gravity = -case.world.gravity(&body.position)[0];
    let least = least_propellant(
      mass, height, speed, end.descent_speed, gravity,
      &case.burn.first_engines);
    let ratio = end.propellant / least;
    assert!(ratio > 1.0 && ratio < before, "{throttle} {ratio}");
    before = ratio;
  }
  // With 8 percent of the thrust in reserve it costs little more.
  assert!(before < 1.04, "{before}");
}

#[test]
fn the_reach_tells_which_sites_the_burn_can_serve()
{
  let mut case = vacuum_lander(0.8);
  let body = case.start(
    [0.0, 0.0, 2500.0], [0.0, 0.0, -60.0], 1.5e5, [0.0, 0.0, 1.0]);
  let (lit, _) = case.fall(body).unwrap();
  let navigation = lit.navigation(&case.world);
  let relative = relative_state(&case.world.planet, &case.site, &navigation);
  let reach = divert_reach(
    &case.guidance, &case.burn, &relative, &navigation, &[0.0, 1.0, 0.0]);
  assert!(reach.within_limits > 30.0);

  let mut miss = |distance: f64| {
    let site = case.world.site(0.0, distance / 1.0e9);
    case.site = site;
    let end = case.land(lit);
    assert!(end.height <= 0.0 && end.descent_speed < 1.7
      && end.sideways_speed < 0.2 && end.tilt < 0.04, "{end:?}");
    assert!((end.miss - end.aim_offset).abs() < 0.2);
    end.miss
  };
  assert!(miss(0.95 * reach.within_limits) < 0.5);
  let beyond = 1.2 * reach.greatest;
  assert!(miss(beyond) > beyond - reach.greatest);
  // A site a hundred kilometres away changes nothing about the landing.
  assert!(miss(1.0e5) > 9.9e4);
}

#[test]
fn a_ship_lands_softly_wherever_the_site_is()
{
  // To the ground of Mars at supersonic speed, with sites on the point where
  // the burn comes down by itself and up to 20 km from it, ahead along the
  // path, behind and across. The rate of the law is that of the body or less.
  for (height, speed, degrees, tilt_rate) in [
    (4500.0, 640.0, 20.0_f64, 0.2), (2300.0, 500.0, 15.0, 0.2),
    (3500.0, 500.0, 25.0, 0.2), (6000.0, 520.0, 70.0, 0.2),
    (4500.0, 640.0, 20.0, 0.15)]
  {
    let mut case = mars_ship();
    case.guidance.tilt_rate = tilt_rate;
    let angle = degrees.to_radians();
    let start = case.start(
      [0.0, 0.0, height], [speed * angle.cos(), 0.0, -speed * angle.sin()],
      2.0e5, [-angle.cos(), 0.0, angle.sin()]);
    let (lit, _) = case.fall(start).unwrap();
    let navigation = lit.navigation(&case.world);
    let relative =
      relative_state(&case.world.planet, &case.site, &navigation);
    let natural = natural_displacement(&case.burn, &relative, &navigation);
    let frame = east_north_up(
      &geodetic_position(&case.world.planet, &case.site.position));
    let turned = case.world.planet.rotation_rate * lit.time;
    for (east, north) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0)]
    {
      let direction = turned_about_spin_axis(
        &transpose_vector_product(&frame, &[east, north, 0.0]), turned);
      let reach = divert_reach(
        &case.guidance, &case.burn, &relative, &navigation, &direction);
      for distance in [0.0, 300.0, 1000.0, 2000.0, 4000.0, 20000.0]
      {
        let place =
          add_scaled(&add(&lit.position, &natural), distance, &direction);
        let ground = geodetic_position(
          &case.world.planet, &turned_about_spin_axis(&place, -turned));
        case.site = case.world.site(ground.latitude, ground.longitude);
        let end = case.land(lit);
        assert!(end.height <= 0.0 && end.descent_speed < 2.1
          && end.sideways_speed < 0.5 && end.tilt < 0.05,
          "{distance} {east} {north} {end:?}");
        assert!((end.miss - end.aim_offset).abs() < 0.5, "{end:?}");
        // No nearer than the greatest reach allows.
        assert!(end.miss > distance - reach.greatest, "{end:?} {reach:?}");
      }
    }
  }
}

#[test]
fn a_landing_does_not_depend_on_the_clock()
{
  // Later by a third of a day, with the start turned on with the planet, the
  // same flight ends in the same way.
  let case = ship();
  let start = case.start(
    [25.0, -5.0, 650.0], [2.0, 1.0, -66.0], 1.3e5, [1.0, 0.0, 0.0]);
  let time = 28800.0;
  let angle = case.world.planet.rotation_rate * time;
  let turn = quaternion_from_axis_angle(&[0.0, 0.0, 1.0], angle);
  let later = Body {
    time,
    position: turned_about_spin_axis(&start.position, angle),
    velocity: turned_about_spin_axis(&start.velocity, angle),
    quaternion: hamilton_product(&turn, &start.quaternion),
    ..start
  };
  let (one, two) = (case.fly(start), case.fly(later));
  assert!((one.burn_time - two.burn_time).abs() < 1e-6);
  for (a, b) in [
    (one.miss, two.miss), (one.descent_speed, two.descent_speed),
    (one.sideways_speed, two.sideways_speed),
    (one.propellant, two.propellant)]
  {
    assert!((a - b).abs() < 1e-3 * (1.0 + a.abs()), "{a} {b}");
  }
}

#[test]
fn a_burn_that_begins_too_late_brakes_as_hard_as_it_can()
{
  // Lit at half of the height that it needs: it hits the ground, upright and
  // much slower than without engines.
  let case = booster();
  let start = case.start(
    [0.0, 0.0, 1900.0], [0.0, 0.0, -345.0], 3.0e5, [0.0, 0.0, 1.0]);
  let (lit, _) = case.fall(start).unwrap();
  let height = lit.navigation(&case.world).altitude;
  let mut body = lit;
  let up = [0, 1, 2].map(|i| start.position[i] - case.site.position[i]);
  let size = dot(&up, &up).sqrt();
  for (axis, part) in body.position.iter_mut().enumerate()
  {
    *part -= 0.6 * height * up[axis] / size;
  }
  let end = case.land(body);
  assert!(end.height <= 0.0 && end.tilt < 0.05);
  assert!(end.descent_speed > 20.0 && end.descent_speed < 250.0, "{end:?}");
  assert!(end.was_limited && !end.was_cut_off);
}

#[test]
fn a_ship_comes_down_on_its_belly_and_lands_on_the_site()
{
  // The whole way from 3.5 km: up to 200 m aside, 5 m/s of sideways speed,
  // 8 m/s of wind from any side, the nose in any direction, and a body that
  // turns with 0.15 rad/s while it falls. The fall removes the miss, the
  // burn the rest.
  let mut dice = Dice(4);
  let mut case = ship();
  case.step = 0.1;
  case.glide =
    Some((BellyFlopGuidance::new(0.3, 3.0, 0.02).unwrap(), 0.15));
  let mut worst = Worst::default();
  for _ in 0..8
  {
    case.world.wind = [8.0 * dice.roll(), 8.0 * dice.roll()];
    case.thrust_error = 0.03 * dice.roll();
    let heading = 3.1 * dice.roll();
    let body = case.start(
      [200.0 * dice.roll(), 200.0 * dice.roll(), 3500.0],
      [5.0 * dice.roll(), 5.0 * dice.roll(), -75.0], 1.3e5,
      [heading.cos(), heading.sin(), 0.0]);
    worst.take(&case.fly(body));
  }
  assert!(worst.stays_below([0.1, 0.1, 2.0, 0.1, 0.04]), "{worst:.2?}");
}

/// Equation (8.20a): below the least sideways time the horizontal gains stand
/// still and the vertical part goes on with the true time to go; above it, and
/// for a law that was not given one, nothing changes.
#[test]
fn the_sideways_gains_stop_growing_at_their_own_time()
{
  let case = booster();
  let slow = case.guidance.with_least_sideways_time(12.0).unwrap();
  let planet = Planet::<f64>::earth();
  let axes = east_north_up(
    &geodetic_position(&planet, &case.site.position));
  let state_at = |height: f64, descent: f64| {
    let position = add(
      &case.site.position,
      &transpose_vector_product(&axes, &[3.0, -2.0, height]));
    let rate = planet.rotation_rate;
    let carried = [-rate * position[1], rate * position[0], 0.0];
    NavigationState {
      mass: 3.0e5,
      ..navigation_at(0.0, position, add(&carried,
        &transpose_vector_product(&axes, &[-0.4, 0.3, -descent])))
    }
  };
  // On three engines, 10 s and 20 s before the ground.
  for (height, descent, floor) in [(110.0, 20.0, true), (310.0, 29.0, false)]
  {
    let state = state_at(height, descent);
    let relative = relative_state(&planet, &case.site, &state);
    let memory = LandingMemory {
      turned: true, second_engines: true, ..LandingMemory::new() };
    let ask = |law: &LandingGuidance<f64>| {
      let (command, _) =
        landing_guidance(law, &case.burn, &relative, &state, &memory);
      assert!(!command.beyond_tilt && !command.below_least_thrust);
      assert_eq!(command.aim_offset, [0.0; 3]);
      scale(&command.thrust_direction, command.demand)
    };
    let (usual, slower) = (ask(&case.guidance), ask(&slow));
    let up = &relative.up;
    assert!((dot(&usual, up) - dot(&slower, up)).abs() < 1.0e-9);
    let time = vertical_stop(
      relative.height, -dot(&relative.velocity, up),
      case.burn.touchdown_speed).time;
    assert_eq!(time < 12.0, floor, "{time}");
    let across = |vector: &[f64; 3]| add_scaled(vector, -dot(vector, up), up);
    let to_site = scale(&across(&relative.position), -1.0);
    let velocity = across(&relative.velocity);
    for (demand, time) in [(usual, time), (slower, time.max(12.0))]
    {
      let found = across(&add(&demand, &relative.gravity));
      let expected = sideways_demand(&to_site, &velocity, time);
      assert!(norm(&subtract(&found, &expected)) < 1.0e-9 * norm(&expected)
        + 1.0e-12, "{found:?} {expected:?}");
    }
  }
  assert!(case.guidance.with_least_sideways_time(1.4).is_err());
  assert!(case.guidance.with_least_sideways_time(f64::INFINITY).is_err());
}
