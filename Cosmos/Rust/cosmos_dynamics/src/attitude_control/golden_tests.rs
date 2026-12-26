//! Golden vectors from the C++ twins (story 16) of this module and of
//! `crate::gimbal`, emitted by `tools/emit_attitude_control_golden.cpp`. Every
//! row holds all its inputs. Never regenerate a table to make a comparison
//! pass.
//!
//! # Tolerances
//!
//! Both languages perform the same operations in the same order, without fused
//! multiplications, and IEEE 754 rounds sums, products, quotients and square
//! roots the same way everywhere. What can differ is the last digit of a sine,
//! cosine, tangent, arcsine or arctangent from another math library.
//!
//! On the machine that made the tables (macOS, Apple silicon) every difference
//! is zero. To see what another library would do, the C++ functions were moved
//! by up to one unit in the last place, at random: the worst difference was
//! 1.4e-14 for the filter and 8e-16 for all others. The filter is more
//! sensitive because its integrator gain g = tan(w T/2) is 14 in two cases, and
//! round-off grows by g^2.

use super::*;
use crate::gimbal::{
  thrust_direction, thrust_wrench, GimbalActuator, GimbalAngles, GimbalState,
};
use cosmos_numerical::linear_algebra::fixed_size::{Matrix3, Vector3};

macro_rules! table
{
  ($name:literal) => {
    include_str!(concat!("../../../golden/attitude_control_", $name, ".tsv"))
  };
}

/// The rows without comments and column names: the text of a first column that
/// is not a number, and the numbers.
fn rows(table: &'static str) -> impl Iterator<Item = (&'static str, Vec<f64>)>
{
  table.lines().filter(|line| !line.starts_with('#')).skip(1).map(|line| {
    let first = line.split('\t').next().unwrap();
    let skipped = usize::from(first.parse::<f64>().is_err());
    let numbers = line.split('\t')
      .skip(skipped)
      .map(|cell| cell.parse().expect("a number"))
      .collect();
    (first, numbers)
  })
}

fn vector(x: &[f64]) -> Vector3<f64> { [x[0], x[1], x[2]] }

fn largest(x: &[f64]) -> f64 { x.iter().fold(0.0, |a: f64, b| a.max(b.abs())) }

/// The largest difference so far, over the size of the compared quantity.
#[derive(Default)]
struct Comparison
{
  worst: f64,
  rows: usize,
}

impl Comparison
{
  /// Compares a quantity as a whole: a small component of a large vector has
  /// the round-off of the vector.
  fn quantity(&mut self, computed: &[f64], expected: &[f64])
  {
    self.scaled(computed, expected, largest(expected));
  }

  fn scaled(&mut self, computed: &[f64], expected: &[f64], size: f64)
  {
    assert_eq!(computed.len(), expected.len());
    for (a, b) in computed.iter().zip(expected)
    {
      let difference = (a - b).abs();
      assert!(difference.is_finite(), "{computed:?} against {expected:?}");
      if difference > 0.0
      {
        self.worst = self.worst.max(difference / size);
      }
    }
  }

  fn finish(&self, name: &str, rows: usize, tolerance: f64)
  {
    println!("{name}: {} rows, worst difference {:e}", self.rows, self.worst);
    assert_eq!(self.rows, rows, "{name}");
    assert!(self.worst <= tolerance, "{name}: {:e}", self.worst);
  }
}

#[test]
fn golden_thrust()
{
  let mut comparison = Comparison::default();
  for (_, x) in rows(table!("thrust"))
  {
    let angles = GimbalAngles { pitch: x[1], yaw: x[2] };
    let wrench =
      thrust_wrench(x[0], &angles, &vector(&x[3..]), &vector(&x[6..]));
    comparison.quantity(&thrust_direction(&angles), &x[9..12]);
    comparison.quantity(&wrench.force, &x[12..15]);
    comparison.quantity(&wrench.torque, &x[15..18]);
    comparison.rows += 1;
  }
  comparison.finish("thrust", 40, 4.0e-15);
}

#[test]
fn golden_actuator()
{
  let mut comparison = Comparison::default();
  for (_, x) in rows(table!("actuator"))
  {
    let actuator = GimbalActuator::new(x[0], x[1], x[2], x[3]).unwrap();
    let state =
      GimbalState { pitch: x[4], yaw: x[5], pitch_rate: x[6], yaw_rate: x[7] };
    let command = GimbalAngles { pitch: x[8], yaw: x[9] };
    let next = actuator.step(&state, &command, x[10]);
    comparison.scaled(&[next.pitch, next.yaw], &x[11..13], x[2]);
    comparison.scaled(&[next.pitch_rate, next.yaw_rate], &x[13..15], x[3]);
    comparison.rows += 1;
  }
  comparison.finish("actuator", 320, 4.0e-15);
}

#[test]
fn golden_feedback()
{
  let feedback = QuaternionFeedback::new(
    [0.6, 0.25, 0.35],
    [0.5, 0.8, 1.2],
    [0.1, 0.03, 0.05],
    [0.02, 0.01, 0.015]).unwrap();
  let inertia: Matrix3<f64> =
    [[1200.0, 100.0, -200.0], [100.0, 2200.0, 300.0], [-200.0, 300.0, 3100.0]];
  let mut comparison = Comparison::default();
  for (_, x) in rows(table!("feedback"))
  {
    let command = AttitudeCommand {
      quaternion: [x[0], x[1], x[2], x[3]],
      angular_velocity: vector(&x[4..]),
      angular_acceleration: vector(&x[7..]),
    };
    let quaternion = [x[10], x[11], x[12], x[13]];
    let angular_velocity = vector(&x[14..]);
    let error = attitude_error(&command, &quaternion, &angular_velocity);
    comparison.quantity(&error.quaternion, &x[17..21]);
    comparison.quantity(&error.angular_velocity, &x[21..24]);
    comparison.quantity(&rotation_vector(&error.quaternion), &x[24..27]);
    comparison.quantity(
      &feed_forward_angular_acceleration(&command, &error), &x[27..30]);
    comparison.quantity(
      &feedback.feedback_angular_acceleration(&error), &x[30..33]);
    comparison.quantity(&[feedback.lyapunov_function(&error)], &x[33..34]);
    comparison.quantity(
      &feedback.commanded_torque(
        &inertia, &command, &quaternion, &angular_velocity),
      &x[34..37]);
    comparison.rows += 1;
  }
  comparison.finish("feedback", 90, 4.0e-15);
}

fn filter_of(kind: &str, x: &[f64]) -> SecondOrderFilter<f64>
{
  match kind
  {
    "notch" => SecondOrderFilter::notch(x[0], x[1], x[3], x[4]),
    "low_pass" => SecondOrderFilter::low_pass(x[2], x[3], x[4]),
    "general" => SecondOrderFilter::new(x[0], x[1], x[2], x[3], x[4]),
    other => panic!("unknown filter {other}"),
  }.unwrap()
}

#[test]
fn golden_filter()
{
  let mut comparison = Comparison::default();
  for (kind, x) in rows(table!("filter"))
  {
    let state = SecondOrderFilterState { band_memory: x[5], low_memory: x[6] };
    let next = filter_of(kind, &x).update(&state, x[7]);
    comparison.scaled(
      &[next.output, next.state.band_memory, next.state.low_memory],
      &x[8..11],
      largest(&x[5..11]));
    comparison.rows += 1;
  }
  comparison.finish("filter", 240, 1.0e-13);
}

/// The zeros of a transfer function leave little of the terms they are made of,
/// so the size here is one, the gain at frequency zero.
#[test]
fn golden_response()
{
  let mut comparison = Comparison::default();
  for (kind, x) in rows(table!("response"))
  {
    let response = filter_of(kind, &x).frequency_response(x[5]);
    comparison.scaled(
      &[response.real, response.imaginary],
      &x[6..8],
      largest(&x[6..8]).max(1.0));
    comparison.rows += 1;
  }
  comparison.finish("response", 30, 1.0e-14);
}

#[test]
fn golden_allocation()
{
  let mut comparison = Comparison::default();
  let mut deflections = rows(table!("deflections"));
  for (name, x) in rows(table!("demands"))
  {
    let mut mounts = Vec::new();
    let mut thrusts = [0.0; ENGINE_CAPACITY];
    for (_, e) in rows(table!("clusters")).filter(|row| row.0 == name)
    {
      thrusts[mounts.len()] = e[6];
      mounts.push(EngineMount {
        gimbal_point: vector(&e),
        angle_limit: e[3],
        fixed_angles: GimbalAngles { pitch: e[4], yaw: e[5] },
      });
    }
    let cluster = EngineCluster::new(&mounts).unwrap();
    let center_of_mass = vector(&x);
    let authority = cluster.torque_authority(&thrusts, &center_of_mass);
    let allocation =
      cluster.allocate(&thrusts, &center_of_mass, &vector(&x[3..]));
    let force =
      cluster.wrench(&thrusts, &allocation.angles, &center_of_mass).force;
    comparison.quantity(&authority, &x[6..9]);
    comparison.scaled(&allocation.torque, &x[9..12], largest(&x[6..9]));
    comparison.quantity(&force, &x[12..15]);
    for angles in &allocation.angles[..mounts.len()]
    {
      let (cluster, expected) = deflections.next().unwrap();
      assert_eq!(cluster, name);
      comparison.scaled(&[angles.pitch, angles.yaw], &expected, 1.0);
    }
    comparison.rows += 1;
  }
  assert!(deflections.next().is_none());
  comparison.finish("allocation", 36, 1.0e-14);
}

#[test]
fn golden_jets()
{
  let firing = |x: f64| {
    if x > 0.0 { JetFiring::Positive }
    else if x < 0.0 { JetFiring::Negative }
    else { JetFiring::Off }
  };
  let mut comparison = Comparison::default();
  for (kind, x) in rows(table!("jets"))
  {
    if kind == "relay"
    {
      let relay = SchmittTrigger::new(x[0], x[1]).unwrap();
      assert_eq!(relay.update(firing(x[2]), x[3]), firing(x[8]), "{x:?}");
    }
    else
    {
      let jets = PulsedJets::new(vector(&x), x[3], x[4]).unwrap();
      comparison.quantity(&jets.average_torque(&vector(&x[5..])), &x[8..11]);
    }
    comparison.rows += 1;
  }
  comparison.finish("jets", 63, 0.0);
}

/// Each coefficient is compared with its own size, although it is a sum with
/// terms of both signs. The difference is zero as long as the order of the
/// operations is the same; the tolerance allows another order.
#[test]
fn golden_planar()
{
  let mut comparison = Comparison::default();
  for (_, x) in rows(table!("planar"))
  {
    let slosh = (x[4] > 0.0).then_some(SloshMass {
      mass: x[4],
      station: x[5],
      natural_frequency: x[6],
      damping_ratio: x[7],
    });
    let bending = (x[8] > 0.0).then_some(BendingMode {
      generalized_mass: x[8],
      natural_frequency: x[9],
      damping_ratio: x[10],
      geometric_stiffness: x[11],
      gimbal_displacement: x[12],
      gimbal_slope: x[13],
      slosh_displacement: x[14],
      slosh_slope: x[15],
      sensor_slope: x[16],
    });
    let vehicle =
      PlanarVehicle::new(x[0], x[1], x[2], x[3], slosh, bending).unwrap();
    let response = vehicle.sensed_attitude_response();
    for (polynomial, expected) in
      [(&response.numerator, &x[17..24]), (&response.denominator, &x[24..31])]
    {
      let mut computed = polynomial.coefficients().to_vec();
      computed.resize(7, 0.0);
      for i in 0..7
      {
        comparison.quantity(&computed[i..=i], &expected[i..=i]);
      }
    }
    let (proportional, rate) = vehicle.attitude_gains(0.8, 0.7);
    comparison.quantity(&[proportional], &x[31..32]);
    comparison.quantity(&[rate], &x[32..33]);
    let stations = vehicle.unstable_slosh_stations().unwrap_or((0.0, 0.0));
    comparison.quantity(&[stations.0], &x[33..34]);
    comparison.quantity(&[stations.1], &x[34..35]);
    comparison.quantity(
      &[vehicle.bending_frequency().unwrap_or(0.0)], &x[35..36]);
    let loop_gain = TransferFunction {
      numerator: Polynomial::new(&[proportional, rate]),
      denominator: Polynomial::new(&[1.0]),
    }.in_series_with(&response);
    let is_stable = loop_gain.closed_loop_polynomial().is_hurwitz();
    assert_eq!(is_stable, x[36] > 0.5, "{x:?}");
    comparison.rows += 1;
  }
  comparison.finish("planar", 48, 1.0e-13);
}
