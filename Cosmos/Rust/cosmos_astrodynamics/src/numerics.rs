//! Ephemeris samples, scalar optimizers, and exponential smoothing.
//!
//! The cubic here is a Hermite segment on one pair of states, not a global
//! C2 spline. Verlet restart is not an interpolant.

use crate::Vector3;

/// Position and velocity at one sample time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KinematicSample
{
  pub position: Vector3,
  pub velocity: Vector3,
}

/// Clenshaw evaluation of a Chebyshev series on `[start, end]`.
///
/// The stored constant term follows the Dart evaluator: the sum is
/// `c0/2 + c1 T1(x) + c2 T2(x) + ...`, not `c0 T0(x)`.
pub fn chebyshev_value(
  coefficients: &[f64],
  time: f64,
  start: f64,
  end: f64,
) -> Result<f64, &'static str>
{
  if coefficients.is_empty()
  {
    return Err("Chebyshev series is empty");
  }
  let span = end - start;
  if !(span != 0.0) || !span.is_finite() || !time.is_finite()
  {
    return Err("Chebyshev interval is empty");
  }
  let x = (time - 0.5 * (end + start)) / (0.5 * span);
  let alpha = 2.0 * x;
  let mut leading = 0.0;
  let mut previous = 0.0;
  for index in (1..coefficients.len()).rev()
  {
    let saved = leading;
    leading = alpha * leading - previous + coefficients[index];
    previous = saved;
  }
  Ok(x * leading - previous + 0.5 * coefficients[0])
}

/// Coefficients of the derivative series, including the chain-rule factor
/// `2 / (end − start)`. The same `c0/2` evaluator applies to the result.
pub fn chebyshev_derivative(
  coefficients: &[f64],
  start: f64,
  end: f64,
) -> Result<Vec<f64>, &'static str>
{
  let count = coefficients.len();
  let span = end - start;
  if !(span != 0.0) || !span.is_finite()
  {
    return Err("Chebyshev interval is empty");
  }
  let mut derivative = vec![0.0; count];
  if count >= 2
  {
    derivative[count - 2] =
      2.0 * (count - 1) as f64 * coefficients[count - 1];
    for index in (0..count.saturating_sub(2)).rev()
    {
      let next_next = if index + 2 < count
      {
        derivative[index + 2]
      }
      else
      {
        0.0
      };
      derivative[index] =
        next_next + 2.0 * (index + 1) as f64 * coefficients[index + 1];
    }
  }
  let scale = 2.0 / span;
  for value in &mut derivative
  {
    *value *= scale;
  }
  Ok(derivative)
}

/// Interpolate one Cartesian Chebyshev ephemeris segment.
pub fn chebyshev_sample(
  coefficient_x: &[f64],
  coefficient_y: &[f64],
  coefficient_z: &[f64],
  time: f64,
  start: f64,
  end: f64,
) -> Result<KinematicSample, &'static str>
{
  let derivative_x = chebyshev_derivative(coefficient_x, start, end)?;
  let derivative_y = chebyshev_derivative(coefficient_y, start, end)?;
  let derivative_z = chebyshev_derivative(coefficient_z, start, end)?;
  Ok(KinematicSample {
    position: Vector3::new(
      chebyshev_value(coefficient_x, time, start, end)?,
      chebyshev_value(coefficient_y, time, start, end)?,
      chebyshev_value(coefficient_z, time, start, end)?,
    ),
    velocity: Vector3::new(
      chebyshev_value(&derivative_x, time, start, end)?,
      chebyshev_value(&derivative_y, time, start, end)?,
      chebyshev_value(&derivative_z, time, start, end)?,
    ),
  })
}

/// Hermite cubic matching position and velocity at both endpoints.
pub fn hermite_cubic(
  time_0: f64,
  position_0: Vector3,
  velocity_0: Vector3,
  time_1: f64,
  position_1: Vector3,
  velocity_1: Vector3,
  time: f64,
) -> Result<KinematicSample, &'static str>
{
  let dt = time_1 - time_0;
  if !(dt != 0.0) || !dt.is_finite() || !time.is_finite()
  {
    return Err("Hermite interval is empty");
  }
  let d = position_0;
  let c = velocity_0.scale(dt);
  let a = velocity_1
    .scale(dt)
    .sub(position_1.scale(2.0))
    .add(position_0.scale(2.0))
    .add(velocity_0.scale(dt));
  let b = position_1.sub(position_0).sub(velocity_0.scale(dt)).sub(a);
  let tn = (time - time_0) / dt;
  let tn2 = tn * tn;
  let position = d
    .add(c.scale(tn))
    .add(b.scale(tn2))
    .add(a.scale(tn2 * tn));
  let velocity = c
    .scale(1.0 / dt)
    .add(b.scale(2.0 * tn / dt))
    .add(a.scale(3.0 * tn2 / dt));
  Ok(KinematicSample { position, velocity })
}

/// Lagrange value and time derivative on every supplied node.
/// The Dart position loop stopped at `k = N − 1` and dropped the last node,
/// while the velocity loop used all N. Both sums here use every node.
/// There is no compatibility mode.
pub fn lagrange_value_and_rate(
  times: &[f64],
  values: &[f64],
  time: f64,
) -> Result<(f64, f64), &'static str>
{
  if times.len() != values.len() || times.is_empty() || !time.is_finite()
  {
    return Err("Lagrange nodes");
  }
  let count = times.len();
  let mut value = 0.0;
  for j in 0..count
  {
    let mut basis = values[j];
    for m in 0..count
    {
      if j == m
      {
        continue;
      }
      let denominator = times[j] - times[m];
      if denominator == 0.0
      {
        return Err("Lagrange nodes are not distinct");
      }
      basis *= (time - times[m]) / denominator;
    }
    value += basis;
  }
  let mut rate = 0.0;
  for j in 0..count
  {
    let mut total = 0.0;
    for i in 0..count
    {
      if i == j
      {
        continue;
      }
      let mut product = 1.0 / (times[j] - times[i]);
      for m in 0..count
      {
        if m == i || m == j
        {
          continue;
        }
        product *= (time - times[m]) / (times[j] - times[m]);
      }
      total += product;
    }
    rate += values[j] * total;
  }
  Ok((value, rate))
}

/// Component-wise Lagrange interpolation of a position ephemeris.
pub fn lagrange_sample(
  times: &[f64],
  positions: &[Vector3],
  time: f64,
) -> Result<KinematicSample, &'static str>
{
  if times.len() != positions.len()
  {
    return Err("Lagrange nodes");
  }
  let component = |pick: fn(Vector3) -> f64| {
    let values: Vec<f64> = positions.iter().copied().map(pick).collect();
    lagrange_value_and_rate(times, &values, time)
  };
  let (x, vx) = component(|position| position.x)?;
  let (y, vy) = component(|position| position.y)?;
  let (z, vz) = component(|position| position.z)?;
  Ok(KinematicSample {
    position: Vector3::new(x, y, z),
    velocity: Vector3::new(vx, vy, vz),
  })
}

const VERLET_STEP_CAP: f64 = 5.0;

fn nearest_index(times: &[f64], time: f64) -> usize
{
  if time <= times[0]
  {
    return 0;
  }
  let last = times.len() - 1;
  if time >= times[last]
  {
    return last;
  }
  let mut low = 0usize;
  let mut high = times.len();
  while low < high
  {
    let mid = (low + high) / 2;
    if times[mid] < time
    {
      low = mid + 1;
    }
    else
    {
      high = mid;
    }
  }
  let right = low;
  let left = low - 1;
  if (time - times[left]) >= (times[right] - time)
  {
    right
  }
  else
  {
    left
  }
}

fn two_body_acceleration(
  position: Vector3,
  gravitational_parameter: f64,
) -> Result<Vector3, &'static str>
{
  let radius = position.norm();
  if !(radius > 0.0)
  {
    return Err("two-body acceleration is singular");
  }
  let cube = radius * radius * radius;
  Ok(position.scale(-gravitational_parameter / cube))
}

/// Two-body velocity Verlet restarted from the nearest cached state.
/// This is not an interpolant. Acceleration is `−μ r / r³`, and each step
/// is at most 5 seconds. An equal time gap keeps the later sample.
pub fn verlet_from_nearest(
  times: &[f64],
  positions: &[Vector3],
  velocities: &[Vector3],
  gravitational_parameter: f64,
  time: f64,
) -> Result<KinematicSample, &'static str>
{
  if times.is_empty()
    || times.len() != positions.len()
    || times.len() != velocities.len()
    || !time.is_finite()
  {
    return Err("Verlet cache");
  }
  if !(gravitational_parameter > 0.0)
  {
    return Err("Verlet gravitational parameter");
  }
  for pair in times.windows(2)
  {
    if !(pair[1] > pair[0])
    {
      return Err("Verlet times must increase");
    }
  }
  let index = nearest_index(times, time);
  let mut sample_time = times[index];
  let mut position = positions[index];
  let mut velocity = velocities[index];
  let mut steps = 0usize;
  while sample_time != time
  {
    if steps >= 1_000_000
    {
      return Err("Verlet step limit");
    }
    steps += 1;
    let delta = time - sample_time;
    let step_magnitude = delta.abs().min(VERLET_STEP_CAP);
    let step = step_magnitude.copysign(delta);
    let acceleration_0 =
      two_body_acceleration(position, gravitational_parameter)?;
    let next_position = position
      .add(velocity.scale(step))
      .add(acceleration_0.scale(0.5 * step * step));
    let acceleration_1 =
      two_body_acceleration(next_position, gravitational_parameter)?;
    let next_velocity = velocity.add(
      acceleration_0
        .add(acceleration_1)
        .scale(0.5 * step),
    );
    position = next_position;
    velocity = next_velocity;
    if step_magnitude == delta.abs()
    {
      sample_time = time;
    }
    else
    {
      sample_time += step;
    }
  }
  Ok(KinematicSample { position, velocity })
}

struct SimplexVertex
{
  point: Vec<f64>,
  score: f64,
}

fn euclidean(left: &[f64], right: &[f64]) -> f64
{
  left
    .iter()
    .zip(right)
    .map(|(a, b)| {
      let delta = a - b;
      delta * delta
    })
    .sum::<f64>()
    .sqrt()
}

/// Nelder–Mead (downhill simplex) minimization.
///
/// A zero coordinate would make the Dart relative offset vanish and collapse
/// the initial simplex. That coordinate uses `step` as an absolute offset.
pub fn downhill_simplex<Cost>(
  cost: Cost,
  start: &[f64],
  step: f64,
  position_tolerance: f64,
  value_tolerance: f64,
  max_iterations: usize,
  adaptive: bool,
) -> Result<Vec<f64>, &'static str>
where
  Cost: Fn(&[f64]) -> f64,
{
  if start.is_empty()
    || !step.is_finite()
    || step == 0.0
    || !position_tolerance.is_finite()
    || !value_tolerance.is_finite()
  {
    return Err("Nelder-Mead start");
  }
  let dimension = start.len();
  let mut vertices = Vec::with_capacity(dimension + 1);
  vertices.push(start.to_vec());
  for index in 0..dimension
  {
    let mut point = start.to_vec();
    let offset = if point[index] == 0.0
    {
      step
    }
    else
    {
      point[index] * step
    };
    point[index] += offset;
    vertices.push(point);
  }
  let reflect = 1.0;
  let (expand, contract, shrink) = if adaptive && dimension >= 2
  {
    (
      1.0 + 2.0 / dimension as f64,
      0.75 - 1.0 / (2.0 * dimension as f64),
      1.0 - 1.0 / dimension as f64,
    )
  }
  else
  {
    (2.0, 0.5, 0.5)
  };
  let mut simplex: Vec<SimplexVertex> = vertices
    .into_iter()
    .map(|point| {
      let score = cost(&point);
      SimplexVertex { point, score }
    })
    .collect();
  let moved = |origin: &[f64], scale: f64, plus: &[f64], minus: &[f64]| {
    let point: Vec<f64> = origin
      .iter()
      .zip(plus.iter().zip(minus.iter()))
      .map(|(base, (add, sub))| base + scale * (add - sub))
      .collect();
    let score = cost(&point);
    SimplexVertex { point, score }
  };
  for iteration in 0..=max_iterations
  {
    simplex.sort_by(|left, right| left.score.total_cmp(&right.score));
    let count = simplex.len();
    let mut centroid = vec![0.0; dimension];
    for vertex in simplex.iter().take(count - 1)
    {
      for (sum, coordinate) in centroid.iter_mut().zip(&vertex.point)
      {
        *sum += *coordinate;
      }
    }
    let used = (count - 1) as f64;
    for coordinate in &mut centroid
    {
      *coordinate /= used;
    }
    let centroid_score = cost(&centroid);
    let mut position_gap: f64 = 0.0;
    let mut value_gap: f64 = 0.0;
    for vertex in simplex.iter().skip(1)
    {
      position_gap = position_gap.max(euclidean(&centroid, &vertex.point));
      value_gap = value_gap.max((centroid_score - vertex.score).abs());
    }
    if iteration != 0
      && (position_gap < position_tolerance || value_gap < value_tolerance)
    {
      return Ok(simplex[0].point.clone());
    }
    if iteration == max_iterations
    {
      return Ok(simplex[0].point.clone());
    }
    let worst = simplex[count - 1].point.clone();
    let second_worst = simplex[count - 2].score;
    let best_score = simplex[0].score;
    let reflected = moved(&centroid, reflect, &centroid, &worst);
    if best_score <= reflected.score && reflected.score < second_worst
    {
      simplex[count - 1] = reflected;
      continue;
    }
    if reflected.score < best_score
    {
      let expanded = moved(&centroid, expand, &reflected.point, &centroid);
      simplex[count - 1] = if expanded.score < reflected.score
      {
        expanded
      }
      else
      {
        reflected
      };
      continue;
    }
    let outside = reflected.score < simplex[count - 1].score;
    let contracted = if outside
    {
      moved(&centroid, contract, &reflected.point, &centroid)
    }
    else
    {
      moved(&centroid, contract, &worst, &centroid)
    };
    let improved = if outside
    {
      contracted.score < reflected.score
    }
    else
    {
      contracted.score < simplex[count - 1].score
    };
    if improved
    {
      simplex[count - 1] = contracted;
      continue;
    }
    let best = simplex[0].point.clone();
    for index in 1..count
    {
      let current = simplex[index].point.clone();
      simplex[index] = moved(&best, shrink, &current, &best);
    }
  }
  Err("Nelder-Mead did not return")
}

/// Golden-section search on a bracket. Returns the midpoint of the final
/// interval. `solve_maximum` selects the larger value instead of the smaller.
pub fn golden_section<Function>(
  function: Function,
  mut lower: f64,
  mut upper: f64,
  tolerance: f64,
  solve_maximum: bool,
) -> Result<f64, &'static str>
where
  Function: Fn(f64) -> f64,
{
  if !(tolerance > 0.0)
    || !tolerance.is_finite()
    || !lower.is_finite()
    || !upper.is_finite()
  {
    return Err("golden section tolerance");
  }
  let inverse_phi = 1.0 / (0.5 * (5.0_f64.sqrt() + 1.0));
  let mut left = upper - (upper - lower) * inverse_phi;
  let mut right = lower + (upper - lower) * inverse_phi;
  while (upper - lower).abs() > tolerance
  {
    let keep_left = if solve_maximum
    {
      function(left) > function(right)
    }
    else
    {
      function(left) < function(right)
    };
    if keep_left
    {
      upper = right;
    }
    else
    {
      lower = left;
    }
    left = upper - (upper - lower) * inverse_phi;
    right = lower + (upper - lower) * inverse_phi;
  }
  Ok(0.5 * (upper + lower))
}

/// Simple exponential smoothing. The first sample is copied unchanged.
pub fn exponential_smooth(samples: &[f64], alpha: f64) -> Vec<f64>
{
  let mut smoothed = Vec::with_capacity(samples.len());
  for (index, sample) in samples.iter().enumerate()
  {
    if index == 0
    {
      smoothed.push(*sample);
    }
    else
    {
      let previous = smoothed[index - 1];
      smoothed.push(alpha * sample + (1.0 - alpha) * previous);
    }
  }
  smoothed
}

/// Holt linear smoothing. Needs at least two samples. Returns the level.
pub fn exponential_smooth_trend(
  samples: &[f64],
  alpha: f64,
  beta: f64,
) -> Result<Vec<f64>, &'static str>
{
  if samples.len() < 2
  {
    return Err("trend smoothing needs two samples");
  }
  let mut level = Vec::with_capacity(samples.len());
  let mut trend = Vec::with_capacity(samples.len());
  for index in 0..samples.len()
  {
    if index == 0
    {
      level.push(samples[0]);
      trend.push(samples[1] - samples[0]);
      continue;
    }
    let next_level = alpha * samples[index]
      + (1.0 - alpha) * (level[index - 1] + trend[index - 1]);
    level.push(next_level);
    trend.push(
      beta * (level[index] - level[index - 1])
        + (1.0 - beta) * trend[index - 1],
    );
  }
  Ok(level)
}

/// Continuous-time exponential smoothing. `time_constant` is the e-folding
/// time of a unit step.
pub fn exponential_smooth_time(
  times: &[f64],
  samples: &[f64],
  time_constant: f64,
) -> Result<Vec<f64>, &'static str>
{
  if times.len() != samples.len()
  {
    return Err("time smoothing lengths");
  }
  if !(time_constant > 0.0)
  {
    return Err("time constant");
  }
  let mut smoothed = Vec::with_capacity(samples.len());
  for index in 0..samples.len()
  {
    if index == 0
    {
      smoothed.push(samples[0]);
      continue;
    }
    let alpha =
      1.0 - (-(times[index] - times[index - 1]) / time_constant).exp();
    smoothed.push(
      alpha * samples[index] + (1.0 - alpha) * smoothed[index - 1],
    );
  }
  Ok(smoothed)
}

#[cfg(test)]
mod tests
{
  use super::*;

  fn chebyshev_polynomial(order: usize, x: f64) -> f64
  {
    if order == 0
    {
      return 1.0;
    }
    if order == 1
    {
      return x;
    }
    let mut previous = 1.0;
    let mut current = x;
    for _ in 2..=order
    {
      let next = 2.0 * x * current - previous;
      previous = current;
      current = next;
    }
    current
  }

  #[test]
  fn chebyshev_clenshaw_matches_the_direct_sum()
  {
    let coefficients = [2.0, 3.0, 4.0, 5.0];
    let start = 0.0;
    let end = 4.0;
    let time = 3.0;
    let x = (time - 0.5 * (end + start)) / (0.5 * (end - start));
    let mut direct = 0.5 * coefficients[0];
    for order in 1..coefficients.len()
    {
      direct += coefficients[order] * chebyshev_polynomial(order, x);
    }
    let value = chebyshev_value(&coefficients, time, start, end).unwrap();
    let error = (value - direct).abs();
    assert!(error < 1e-12, "Chebyshev error {error:.3e}");
  }

  #[test]
  fn hermite_matches_endpoints_and_a_linear_midpoint()
  {
    let position_0 = Vector3::new(1.0, -2.0, 0.5);
    let velocity_0 = Vector3::new(0.25, 0.5, -1.0);
    let position_1 = Vector3::new(-3.0, 4.0, 1.5);
    let velocity_1 = Vector3::new(1.0, -0.5, 0.25);
    let start = hermite_cubic(
      0.0,
      position_0,
      velocity_0,
      2.0,
      position_1,
      velocity_1,
      0.0,
    )
    .unwrap();
    let finish = hermite_cubic(
      0.0,
      position_0,
      velocity_0,
      2.0,
      position_1,
      velocity_1,
      2.0,
    )
    .unwrap();
    assert!(start.position.sub(position_0).norm() < 1e-15);
    assert!(start.velocity.sub(velocity_0).norm() < 1e-15);
    assert!(finish.position.sub(position_1).norm() < 1e-12);
    assert!(finish.velocity.sub(velocity_1).norm() < 1e-12);

    let linear_0 = Vector3::new(0.0, 0.0, 0.0);
    let linear_velocity = Vector3::new(1.0, 0.0, 0.0);
    let linear_1 = Vector3::new(2.0, 0.0, 0.0);
    let midpoint = hermite_cubic(
      0.0,
      linear_0,
      linear_velocity,
      2.0,
      linear_1,
      linear_velocity,
      1.0,
    )
    .unwrap();
    assert!((midpoint.position.x - 1.0).abs() < 1e-15);
    assert!(midpoint.position.y.abs() < 1e-15);
    assert!(midpoint.position.z.abs() < 1e-15);
    assert!((midpoint.velocity.x - 1.0).abs() < 1e-15);
    assert!(midpoint.velocity.y.abs() < 1e-15);
  }

  #[test]
  fn lagrange_quadratic_uses_every_node()
  {
    let (value, rate) = lagrange_value_and_rate(
      &[0.0, 1.0, 2.0],
      &[0.0, 1.0, 4.0],
      1.5,
    )
    .unwrap();
    assert!((value - 2.25).abs() < 1e-12, "Lagrange value {value}");
    assert!((rate - 3.0).abs() < 1e-12, "Lagrange rate {rate}");
    let sample = lagrange_sample(
      &[0.0, 1.0, 2.0],
      &[
        Vector3::new(0.0, 0.0, 0.0),
        Vector3::new(1.0, 0.0, 0.0),
        Vector3::new(4.0, 0.0, 0.0),
      ],
      1.5,
    )
    .unwrap();
    assert!((sample.position.x - 2.25).abs() < 1e-12);
  }

  #[test]
  fn verlet_from_the_cached_state_takes_one_step()
  {
    let times = [0.0];
    let positions = [Vector3::new(1.0, 0.0, 0.0)];
    let velocities = [Vector3::new(0.0, 1.0, 0.0)];
    let held = verlet_from_nearest(
      &times,
      &positions,
      &velocities,
      1.0,
      0.0,
    )
    .unwrap();
    assert!(held.position.sub(positions[0]).norm() < 1e-15);
    let stepped = verlet_from_nearest(
      &times,
      &positions,
      &velocities,
      1.0,
      1.0,
    )
    .unwrap();
    assert!((stepped.position.x - 0.5).abs() < 1e-12);
    assert!((stepped.position.y - 1.0).abs() < 1e-12);
    assert!(stepped.position.z.abs() < 1e-12);
  }

  #[test]
  fn nelder_mead_finds_the_quadratic_minimum()
  {
    let point = downhill_simplex(
      |x| (x[0] - 1.0).powi(2) + (x[1] + 2.0).powi(2),
      &[0.0, 0.0],
      0.01,
      1e-12,
      1e-12,
      10_000,
      false,
    )
    .unwrap();
    assert!((point[0] - 1.0).abs() < 1e-4, "x {}", point[0]);
    assert!((point[1] + 2.0).abs() < 1e-4, "y {}", point[1]);
  }

  #[test]
  fn golden_section_finds_the_parabola()
  {
    let location = golden_section(
      |x| (x - 0.3).powi(2),
      0.0,
      1.0,
      1e-8,
      false,
    )
    .unwrap();
    assert!(
      (location - 0.3).abs() < 1e-6,
      "golden section {location}"
    );
  }

  #[test]
  fn constant_series_is_unchanged_by_exponential_smoothing()
  {
    for alpha in [0.2, 0.5, 0.8]
    {
      let smoothed = exponential_smooth(&[1.0, 1.0, 1.0], alpha);
      assert_eq!(smoothed, vec![1.0, 1.0, 1.0]);
    }
  }
}
