//! Whatever the constructors accept, over many orders of magnitude, on the pad,
//! in the wrong place, too late: every output is a finite number, every
//! direction and quaternion has length one, every throttle is one that the
//! engines have. In both precisions.

use crate::guidance::ascent::{
  atmospheric_ascent, launch_azimuths, orbit_insertion, AscentMemory,
  AscentPhase, AscentProgram, EigenaxisSlew, InsertionMemory, InsertionPhase,
  InsertionSettings, InsertionTarget, LoadLimits, PitchProgram,
};
use crate::guidance::engine_capability::EngineCapability;
use crate::guidance::navigation_state::NavigationState;
use cosmos_atmosphere::planet::{surface_frame_velocity, Planet};
use cosmos_dynamics::attitude_control::AttitudeCommand;
use cosmos_numerical::field::RealField;
use cosmos_numerical::interpolation::fixed_table::FixedTable;
use cosmos_numerical::linear_algebra::fixed_size::{
  identity_quaternion, norm, quaternion_norm, scale, subtract, zero_vector,
  Quaternion, Vector3,
};

/// Repeatable random numbers: Knuth's MMIX linear congruential constants, as in
/// the tests of `cosmos_numerical`.
struct Dice(u64);

impl Dice
{
  fn unit(&mut self) -> f64
  {
    self.0 = self.0
      .wrapping_mul(6364136223846793005)
      .wrapping_add(1442695040888963407);
    (self.0 >> 11) as f64 / (1_u64 << 53) as f64
  }

  fn one_in(&mut self, n: f64) -> bool
  {
    self.unit() * n < 1.0
  }

  fn between<T: RealField>(&mut self, low: f64, high: f64) -> T
  {
    T::from_f64(low + (high - low) * self.unit())
  }

  /// Every order of magnitude is as likely as another.
  fn size<T: RealField>(&mut self, low: f64, high: f64) -> T
  {
    T::from_f64((low.ln() + (high / low).ln() * self.unit()).exp())
  }

  /// A unit vector, often along an axis.
  fn direction<T: RealField>(&mut self) -> Vector3<T>
  {
    let mut vector: Vector3<T> =
      std::array::from_fn(|_| self.between(-1.0, 1.0));
    if self.one_in(3.0)
    {
      let sign = if self.one_in(2.0) { -T::one() } else { T::one() };
      vector = zero_vector();
      vector[(3.0 * self.unit()) as usize] = sign;
    }
    scale(&vector, T::one() / norm(&vector))
  }

  fn planet<T: RealField>(&mut self) -> Planet<T>
  {
    if self.one_in(3.0) { Planet::mars() } else { Planet::earth() }
  }

  fn engines<T: RealField>(&mut self) -> EngineCapability<T>
  {
    let thrust: T = self.size(1.0e2, 1.0e9);
    let exhaust_velocity: T = self.size(3.0e2, 5.0e4);
    EngineCapability::new(
      thrust, self.size(1.0e-3, 1.0e3), thrust / exhaust_velocity,
      self.between(0.01, 1.0), T::one()).unwrap()
  }

  /// From deep inside the planet to far away, with a thrust that gives from 0.01
  /// to 1000 m/s^2, often at rest on the ground or in vacuum.
  fn navigation<T: RealField>(
    &mut self,
    time: f64,
    planet: &Planet<T>,
    engines: &EngineCapability<T>) -> NavigationState<T>
  {
    let zero = T::zero();
    let distance = planet.equatorial_radius * self.size(0.5, 20.0);
    let position = scale(&self.direction(), distance);
    let ground = surface_frame_velocity(planet, &position);
    let speed = self.size(1.0e-6, 3.0e4);
    let velocity =
      if self.one_in(6.0) { ground } else { scale(&self.direction(), speed) };
    let vacuum = self.one_in(3.0);
    NavigationState
    {
      time: T::from_f64(time),
      position,
      velocity,
      air_relative_velocity: subtract(&velocity, &ground),
      quaternion: identity_quaternion(),
      angular_velocity: zero_vector(),
      mass: engines.vacuum_thrust / self.size(0.01, 1.0e3),
      altitude: norm(&position) - planet.equatorial_radius,
      ambient_pressure: if vacuum { zero } else { self.size(1.0e-6, 1.0e6) },
      dynamic_pressure: if vacuum { zero } else { self.size(1.0e-6, 1.0e7) },
      mach: zero,
    }
  }
}

fn is_unit<T: RealField>(size: T) -> bool
{
  (size - T::one()).absolute_value()
    <= T::from_f64(32.0) * T::machine_epsilon()
}

fn is_command<T: RealField>(command: &AttitudeCommand<T>) -> bool
{
  is_unit(quaternion_norm(&command.quaternion))
    && norm(&command.angular_velocity).is_finite()
    && norm(&command.angular_acceleration).is_finite()
}

fn azimuths<T: RealField>()
{
  let mut dice = Dice(1);
  for _ in 0..20_000
  {
    let planet: Planet<T> = dice.planet();
    let distance = dice.size(1.0e5, 1.0e9);
    let position = scale(&dice.direction(), distance);
    let speed = dice.size(1.0e-3, 1.0e5);
    let inclination = dice.between(0.0, std::f64::consts::PI);
    let found = launch_azimuths(&planet, &position, speed, inclination);
    let turn = T::from_f64(2.0) * T::pi();
    for solution in &found.solutions[..found.count]
    {
      for angle in [solution.inertial_azimuth, solution.relative_azimuth]
      {
        assert!(angle >= T::zero() && angle <= turn);
      }
      assert!(solution.relative_speed.is_finite());
      assert!(is_unit(norm(&solution.orbit_normal)));
    }
  }
}

#[test]
fn launch_azimuths_are_numbers()
{
  azimuths::<f64>();
  azimuths::<f32>();
}

fn ascent<T: RealField>()
{
  let mut dice = Dice(2);
  for _ in 0..20_000
  {
    let planet: Planet<T> = dice.planet();
    let engines = dice.engines();
    let pitch = if dice.one_in(3.0)
    {
      let first: T = dice.size(1.0e-3, 1.0e3);
      PitchProgram::Table(FixedTable::new(
        &[first, first * dice.between(1.1, 1.0e3)],
        &[dice.between(0.0, 3.14), dice.between(0.0, 3.14)]).unwrap())
    }
    else
    {
      PitchProgram::GravityTurn { kick_angle: dice.size(1.0e-6, 1.57) }
    };
    let pressure = dice.size(1.0, 1.0e6);
    let program = AscentProgram::new(
      dice.between(-7.0, 7.0), dice.size(1.0e-3, 1.0e3),
      dice.size(1.0e-6, 1.0e2), pitch,
      LoadLimits::new(
        pressure, pressure * dice.size(1.0e-6, 1.0), dice.size(1.0e-2, 1.0e6),
        dice.size(1.0e-6, 1.0)).unwrap()).unwrap();
    let mut time = dice.between(-1.0e3, 1.0e5);
    let mut memory = AscentMemory::on_the_pad(T::from_f64(time));
    if dice.one_in(2.0)
    {
      memory.direction = dice.direction();
      memory.phase = if matches!(program.pitch, PitchProgram::Table(_))
      {
        AscentPhase::PitchTable
      }
      else if dice.one_in(2.0)
      {
        AscentPhase::PitchOver
      }
      else
      {
        AscentPhase::GravityTurn
      };
    }
    for _ in 0..4
    {
      let navigation = dice.navigation(time, &planet, &engines);
      let (command, next) =
        atmospheric_ascent(&program, &engines, &planet, &navigation, &memory);
      assert!(is_command(&command.attitude), "{navigation:?} {memory:?}");
      assert!(is_unit(norm(&command.direction)));
      assert!(norm(&command.direction_rate).is_finite());
      let throttle = command.throttle.throttle;
      assert!(throttle >= engines.minimum_throttle && throttle <= T::one());
      memory = next;
      // Sometimes twice at one time, sometimes backward.
      let step: f64 = dice.size(1.0e-6, 1.0e3);
      time += step * dice.between::<f64>(-1.0, 3.0).max(-0.5).floor();
    }
  }
}

#[test]
fn the_ascent_commands_numbers()
{
  ascent::<f64>();
  ascent::<f32>();
}

fn insertion<T: RealField>()
{
  let mut dice = Dice(3);
  let mut finished = 0;
  for _ in 0..4_000
  {
    let planet: Planet<T> = dice.planet();
    let mut engines = dice.engines();
    let target = InsertionTarget::new(
      planet.equatorial_radius * dice.size(1.0, 10.0),
      dice.size(1.0, 3.0e4), dice.between(-1.5, 1.5), &dice.direction())
      .unwrap();
    let settings = InsertionSettings::new(
      dice.size(0.1, 1.0e9), dice.size(1.0e-4, 10.0), dice.size(0.1, 1.0e3),
      1 + (24.0 * dice.unit()) as usize, 1 + (3.0 * dice.unit()) as usize)
      .unwrap();
    let mut memory = InsertionMemory::start();
    let mut time = dice.between(0.0, 1.0e4);
    let mut navigation = dice.navigation(time, &planet, &engines);
    for _ in 0..6
    {
      navigation.time = T::from_f64(time);
      let (command, next) = orbit_insertion(
        &target, &settings, &engines, &planet, &navigation, &memory);
      let good = is_command(&command.attitude)
        && is_unit(norm(&command.direction))
        && norm(&command.direction_rate).is_finite()
        && command.throttle >= engines.minimum_throttle
        && command.throttle <= T::one()
        && command.time_to_go >= T::zero()
        && command.time_to_go.is_finite()
        && command.cutoff_mass > T::zero()
        && command.cutoff_mass <= navigation.mass
        && command.position_miss.is_finite()
        && command.velocity_miss.is_finite()
        && next.cutoff_time.is_finite();
      assert!(good, "{command:?}\n{next:?}\n{memory:?}\n{navigation:?}\n\
        {engines:?}\n{settings:?}\n{target:?}");
      assert_eq!(command.engine_on, next.phase != InsertionPhase::Finished);
      finished += usize::from(!command.engine_on);
      memory = next;
      time += dice.size::<f64>(1.0e-3, 1.0e3);
      // It loses engines, or it is somewhere else, with another mass.
      if dice.one_in(6.0)
      {
        let left: T = dice.between(0.1, 1.0);
        engines.vacuum_thrust = left * engines.vacuum_thrust;
        engines.mass_flow = left * engines.mass_flow;
      }
      if dice.one_in(3.0)
      {
        navigation = dice.navigation(time, &planet, &engines);
      }
    }
  }
  assert!(finished > 1_000 && finished < 20_000, "{finished}");
}

#[test]
fn the_insertion_commands_numbers()
{
  insertion::<f64>();
  insertion::<f32>();
}

fn slew<T: RealField>()
{
  let mut dice = Dice(4);
  for _ in 0..20_000
  {
    let mut attitude = || -> Quaternion<T>
    {
      let size: T = dice.size(1.0e-3, 1.0e3);
      std::array::from_fn(|_| size * dice.between(-1.0, 1.0))
    };
    let (from, mut to) = (attitude(), attitude());
    if dice.one_in(4.0)
    {
      to = from.map(|c| -c * T::from_f64(3.0));
    }
    let start = dice.between(-1.0e3, 1.0e3);
    let slew = EigenaxisSlew::about(
      start, &from, &to, &dice.direction(), dice.size(1.0e-6, 1.0e3),
      dice.size(1.0e-6, 1.0e3)).unwrap();
    assert!(slew.duration.is_finite() && is_unit(norm(&slew.axis)));
    for _ in 0..6
    {
      let time = start + slew.duration * dice.between(-0.2, 1.2);
      assert!(is_command(&slew.command(time)), "{slew:?} at {time:?}");
    }
  }
}

#[test]
fn a_slew_commands_numbers()
{
  slew::<f64>();
  slew::<f32>();
}
