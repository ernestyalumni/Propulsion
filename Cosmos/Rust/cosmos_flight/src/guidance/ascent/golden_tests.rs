//! Golden vectors from the C++ twin (story 16), emitted by
//! `tools/emit_ascent_guidance_golden.cpp`. Every row holds all its inputs.
//! Never regenerate a table to make a comparison pass.
//!
//! # Tolerances
//!
//! Both languages perform the same operations in the same order, without fused
//! multiplications, so sums, products, quotients and square roots agree to the
//! bit. What can differ is the last digit of a sine, cosine, exponential,
//! logarithm or arctangent.
//!
//! On the machine that made the tables (macOS, Apple silicon) six of the seven
//! agree to the bit. In the seventh, `atmospheric`, five rows differ by up to
//! 1.3e-15, because the C++ compiler takes a sine and a cosine of one angle out
//! of one library call, whose last digit is not always that of two. Told not to
//! (`-fno-builtin`), it gives the numbers of Rust.
//!
//! For another library, the C++ functions were moved by up to one unit in the
//! last place, at random and three times over. The worst differences were
//! 2e-15 (launch_azimuth, slew), 0 (steering, throttle), 1.2e-14 (atmospheric),
//! 7e-14 (insertion, whose first call makes 16 passes) and 1.7e-13
//! (thrust_profile, just above the bound of the series, where the third order
//! of a logarithm is 4e-4 of the whole). The tolerances leave a factor of about
//! five.

use super::*;
use crate::guidance::engine_capability::EngineCapability;
use crate::guidance::navigation_state::NavigationState;
use cosmos_atmosphere::planet::Planet;
use cosmos_dynamics::attitude_control::AttitudeCommand;
use cosmos_numerical::interpolation::fixed_table::FixedTable;
use cosmos_numerical::linear_algebra::fixed_size::{
  identity_quaternion, zero_vector, Quaternion,
};

macro_rules! table
{
  ($name:literal) => {
    include_str!(concat!("../../../../golden/ascent_guidance_", $name, ".tsv"))
  };
}

/// The numbers of one row, read from left to right.
struct Cells
{
  numbers: Vec<f64>,
  next: usize,
}

impl Cells
{
  fn number(&mut self) -> f64
  {
    self.next += 1;
    self.numbers[self.next - 1]
  }

  fn numbers<const N: usize>(&mut self) -> [f64; N]
  {
    core::array::from_fn(|_| self.number())
  }

  fn vector(&mut self) -> Vector3<f64>
  {
    self.numbers()
  }

  fn quaternion(&mut self) -> Quaternion<f64>
  {
    self.numbers()
  }

  fn planet(&mut self) -> Planet<f64>
  {
    if self.number() == 0.0 { Planet::earth() } else { Planet::mars() }
  }

  fn engines(&mut self) -> EngineCapability<f64>
  {
    let [thrust, exit_area, mass_flow, least, greatest] = self.numbers();
    EngineCapability::new(thrust, exit_area, mass_flow, least, greatest)
      .unwrap()
  }

  fn steering(&mut self) -> LinearTangent<f64>
  {
    LinearTangent
    {
      vector: self.vector(),
      slope: self.vector(),
      reference_time: self.number(),
    }
  }
}

fn rows(table: &'static str) -> impl Iterator<Item = Cells>
{
  table.lines().skip(2).map(|line| Cells
  {
    numbers: line.split('\t').map(|cell| cell.parse().unwrap()).collect(),
    next: 0,
  })
}

/// The largest difference so far, over the size of the compared quantity.
struct Comparison
{
  name: &'static str,
  tolerance: f64,
  worst: f64,
  rows: usize,
}

impl Comparison
{
  fn new(name: &'static str, tolerance: f64) -> Self
  {
    Self { name, tolerance, worst: 0.0, rows: 0 }
  }

  /// Compares with the next cells of the row, as a whole and in units of
  /// `size`.
  fn scaled(&mut self, computed: &[f64], cells: &mut Cells, size: f64)
  {
    for &a in computed
    {
      let difference = (a - cells.number()).abs();
      assert!(
        difference <= self.tolerance * size,
        "{} row {}, column {}: {a} is off by {difference:e}",
        self.name, self.rows + 1, cells.next);
      if difference > 0.0
      {
        self.worst = self.worst.max(difference / size);
      }
    }
  }

  /// In units of the expected number itself.
  fn number(&mut self, computed: f64, cells: &mut Cells)
  {
    let size = cells.numbers[cells.next].abs();
    self.scaled(&[computed], cells, size);
  }

  fn attitude(
    &mut self,
    command: &AttitudeCommand<f64>,
    cells: &mut Cells,
    rate: f64)
  {
    self.scaled(&command.quaternion, cells, 1.0);
    self.scaled(&command.angular_velocity, cells, rate);
  }

  fn end_of_row(&mut self, cells: &Cells)
  {
    assert_eq!(cells.next, cells.numbers.len(), "{}", self.name);
    self.rows += 1;
  }

  fn finish(&self, rows: usize)
  {
    println!(
      "{}: {} rows, worst difference {:e}", self.name, self.rows, self.worst);
    assert_eq!(self.rows, rows, "{}", self.name);
  }
}

#[test]
fn golden_launch_azimuth()
{
  let mut comparison = Comparison::new("launch_azimuth", 1.0e-14);
  for mut row in rows(table!("launch_azimuth"))
  {
    let planet = row.planet();
    let position = row.vector();
    let [speed, inclination] = row.numbers();
    let azimuths = launch_azimuths(&planet, &position, speed, inclination);
    assert_eq!(azimuths.count as f64, row.number());
    for launch in &azimuths.solutions
    {
      comparison.scaled(
        &[launch.inertial_azimuth, launch.relative_azimuth], &mut row, 1.0);
      comparison.scaled(&[launch.relative_speed], &mut row, speed);
      comparison.scaled(&launch.orbit_normal, &mut row, 1.0);
    }
    comparison.end_of_row(&row);
  }
  comparison.finish(80);
}

#[test]
fn golden_steering()
{
  let mut comparison = Comparison::new("steering", 4.0e-15);
  for mut row in rows(table!("steering"))
  {
    let steering = row.steering();
    let normal = row.vector();
    let time = row.number();
    let (direction, rate) = steering.direction_and_rate(time);
    comparison.scaled(&direction, &mut row, 1.0);
    comparison.scaled(&rate, &mut row, norm(&steering.slope));
    comparison.attitude(
      &attitude_along(&direction, &rate, &normal), &mut row,
      norm(&steering.slope));
    comparison.end_of_row(&row);
  }
  comparison.finish(60);
}

#[test]
fn golden_throttle()
{
  let mut comparison = Comparison::new("throttle", 4.0e-15);
  for mut row in rows(table!("throttle"))
  {
    let [pressure, pressure_fade, acceleration, fade] = row.numbers();
    let limits =
      LoadLimits::new(pressure, pressure_fade, acceleration, fade).unwrap();
    let engines = row.engines();
    let [mass, ambient, dynamic] = row.numbers();
    let command = limited_throttle(&limits, &engines, mass, ambient, dynamic);
    comparison.number(command.throttle, &mut row);
    assert_eq!(command.acceleration_limit_holds, row.number() == 1.0);
    comparison.end_of_row(&row);
  }
  comparison.finish(80);
}

#[test]
fn golden_atmospheric()
{
  let phases = [
    AscentPhase::VerticalRise, AscentPhase::PitchOver,
    AscentPhase::GravityTurn, AscentPhase::PitchTable,
  ];
  let mut comparison = Comparison::new("atmospheric", 6.0e-14);
  for mut row in rows(table!("atmospheric"))
  {
    let planet = row.planet();
    let [azimuth, speed, largest_rate, kind, kick_angle] = row.numbers();
    let speeds: [f64; 4] = row.numbers();
    let angles: [f64; 4] = row.numbers();
    let pitch = if kind == 0.0
    {
      PitchProgram::GravityTurn { kick_angle }
    }
    else
    {
      PitchProgram::Table(FixedTable::new(&speeds, &angles).unwrap())
    };
    let program = AscentProgram::new(
      azimuth, speed, largest_rate, pitch,
      LoadLimits::new(3.0e4, 8.0e3, 25.0, 0.05).unwrap()).unwrap();
    let engines = row.engines();
    let time = row.number();
    let position = row.vector();
    let air_relative_velocity = row.vector();
    let [mass, ambient_pressure, dynamic_pressure] = row.numbers();
    let navigation = NavigationState
    {
      time,
      position,
      velocity: zero_vector(),
      air_relative_velocity,
      quaternion: identity_quaternion(),
      angular_velocity: zero_vector(),
      mass,
      altitude: 0.0,
      ambient_pressure,
      dynamic_pressure,
      mach: 0.0,
    };
    let memory = AscentMemory
    {
      phase: phases[row.number() as usize],
      direction: row.vector(),
      time: row.number(),
    };
    let (command, next) =
      atmospheric_ascent(&program, &engines, &planet, &navigation, &memory);
    assert_eq!(next.phase, phases[row.number() as usize]);
    assert_eq!(next.time, time);
    assert_eq!(next.direction, command.direction);
    comparison.scaled(&command.direction, &mut row, 1.0);
    // The rate of a table is a difference of directions over the period.
    let elapsed = time - memory.time;
    let rate = if elapsed > 0.0
    {
      largest_rate.max(f64::EPSILON / (elapsed * comparison.tolerance))
    }
    else
    {
      largest_rate
    };
    comparison.scaled(&command.direction_rate, &mut row, rate);
    comparison.attitude(&command.attitude, &mut row, rate);
    comparison.number(command.throttle.throttle, &mut row);
    assert_eq!(command.throttle.acceleration_limit_holds, row.number() == 1.0);
    comparison.end_of_row(&row);
  }
  comparison.finish(160);
}

#[test]
fn golden_thrust_profile()
{
  let mut comparison = Comparison::new("thrust_profile", 1.0e-12);
  for mut row in rows(table!("thrust_profile"))
  {
    let engines = row.engines();
    let [mass, limit, duration] = row.numbers();
    let profile = ThrustProfile::new(&engines, mass, limit);
    let longest = profile.longest_duration();
    let total = profile.integrals(duration);
    comparison.scaled(&profile.start[1..], &mut row, longest);
    comparison.number(total.velocity_change, &mut row);
    comparison.number(total.first_moment, &mut row);
    comparison.number(total.second_moment, &mut row);
    comparison.number(total.spread(), &mut row);
    comparison.number(profile.acceleration(duration), &mut row);
    comparison.number(profile.mass_after(duration), &mut row);
    comparison.scaled(
      &[profile.duration_for(total.velocity_change)], &mut row, longest);
    comparison.number(longest, &mut row);
    comparison.end_of_row(&row);
  }
  comparison.finish(90);
}

#[test]
fn golden_insertion()
{
  let phases = [
    InsertionPhase::Start, InsertionPhase::Steering, InsertionPhase::Frozen,
    InsertionPhase::Finished,
  ];
  let mut comparison = Comparison::new("insertion", 4.0e-13);
  for mut row in rows(table!("insertion"))
  {
    let planet = row.planet();
    let [radius, speed, angle] = row.numbers();
    // Not through `new`, which would divide the unit normal by its length once
    // more and change its last digit.
    let target = InsertionTarget
    {
      radius,
      speed,
      flight_path_angle: angle,
      plane_normal: row.vector(),
    };
    let [acceleration, turn_rate, freeze_time, first, later] = row.numbers();
    let settings = InsertionSettings::new(
      acceleration, turn_rate, freeze_time, first as usize, later as usize)
      .unwrap();
    let engines = row.engines();
    let time = row.number();
    let (position, velocity) = (row.vector(), row.vector());
    let [mass, ambient_pressure] = row.numbers();
    let navigation = NavigationState
    {
      time,
      position,
      velocity,
      air_relative_velocity: zero_vector(),
      quaternion: identity_quaternion(),
      angular_velocity: zero_vector(),
      mass,
      altitude: 0.0,
      ambient_pressure,
      dynamic_pressure: 0.0,
      mach: 0.0,
    };
    let memory = InsertionMemory
    {
      phase: phases[row.number() as usize],
      steering: row.steering(),
      cutoff_time: row.number(),
    };
    let (command, next) = orbit_insertion(
      &target, &settings, &engines, &planet, &navigation, &memory);
    assert_eq!(next.phase, phases[row.number() as usize]);
    comparison.scaled(&next.steering.vector, &mut row, 1.0);
    // The slope is a turn per second: the turn over the freeze time counts.
    let per_second = 1.0 / freeze_time;
    comparison.scaled(&next.steering.slope, &mut row, per_second);
    comparison.scaled(&[next.steering.reference_time], &mut row, 1.0e3);
    comparison.scaled(&[next.cutoff_time], &mut row, 1.0e3);
    comparison.scaled(&command.direction, &mut row, 1.0);
    comparison.scaled(&command.direction_rate, &mut row, per_second);
    comparison.attitude(&command.attitude, &mut row, per_second);
    comparison.number(command.throttle, &mut row);
    assert_eq!(command.engine_on, row.number() == 1.0);
    comparison.scaled(&[command.time_to_go], &mut row, 1.0e3);
    comparison.number(command.cutoff_mass, &mut row);
    comparison.scaled(&[command.position_miss], &mut row, radius);
    comparison.scaled(&[command.velocity_miss], &mut row, speed);
    comparison.end_of_row(&row);
  }
  comparison.finish(84);
}

#[test]
fn golden_slew()
{
  let mut comparison = Comparison::new("slew", 1.0e-14);
  for mut row in rows(table!("slew"))
  {
    let start_time = row.number();
    let (from, to) = (row.quaternion(), row.quaternion());
    let chooses = row.number() == 1.0;
    let body_axis = row.vector();
    let [rate, acceleration, time] = row.numbers();
    let slew = if chooses
    {
      EigenaxisSlew::about(
        start_time, &from, &to, &body_axis, rate, acceleration)
    }
    else
    {
      EigenaxisSlew::new(start_time, &from, &to, rate, acceleration)
    }.unwrap();
    // The axis of a small turn has the rounding of the attitudes over the
    // sine of half its angle.
    let half_sine = (0.5 * slew.angle).sin().min(1.0);
    comparison.scaled(&slew.axis, &mut row, 1.0 / half_sine);
    comparison.scaled(&[slew.angle], &mut row, 1.0);
    comparison.scaled(
      &[slew.ramp_duration, slew.duration], &mut row,
      slew.duration / half_sine);
    let command = slew.command(time);
    comparison.scaled(&command.quaternion, &mut row, 1.0);
    comparison.scaled(
      &command.angular_velocity, &mut row, rate / half_sine);
    comparison.scaled(
      &command.angular_acceleration, &mut row, acceleration / half_sine);
    comparison.end_of_row(&row);
  }
  comparison.finish(90);
}
