//! The stiff integrator: a linearly implicit two-stage method (ROS2), L-stable
//! and of second order for any matrix in place of the Jacobian.
//!
//! The state is split into proper states, which act on the rates, and
//! accumulators behind them, which only collect a rate. Every linear invariant
//! of the equations is kept to round-off, accumulators included.
//! Derivation: `documents/derivations/EngineTransients.md` section 10. C++
//! twin: `EngineDynamics/Stiff.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::dense_matrix::DenseMatrix;
use cosmos_numerical::linear_algebra::lu::LuFactorization;

use super::DynamicsError;

/// `1 + 1/sqrt(2)`, the root of `g^2 - 2 g + 1/2` for which the method never
/// changes the sign of a decaying mode (note, Eq. 10.4).
pub const ROSENBROCK_GAMMA: f64 = 1.707_106_781_186_547_5;

/// New over old value after one step on `y' = lambda y`, `product` being the
/// step times `lambda`. Note, Eq. 10.3.
pub fn rosenbrock_stability_function<T: RealField>(product: T) -> T
{
  let one = T::one();
  let gamma = T::from_f64(ROSENBROCK_GAMMA);
  let denominator = one - gamma * product;
  (one + (one - gamma - gamma) * product) / (denominator * denominator)
}

/// Forward difference quotient of `rate` at `state` for the first
/// `stiff_count` states: a column for each of them, a row for every state.
/// The step in state `j` is the root of the machine epsilon times the larger
/// of the state and its scale.
pub fn difference_jacobian<T, F>(
  rate: &F,
  time: T,
  state: &[T],
  scales: &[T],
  stiff_count: usize) -> DenseMatrix<T>
where
  T: RealField,
  F: Fn(T, &[T]) -> Vec<T>,
{
  let base = rate(time, state);
  let mut matrix = DenseMatrix::zeros(state.len(), stiff_count);
  let mut moved = state.to_vec();
  for column in 0..stiff_count
  {
    let step = T::machine_epsilon().square_root()
      * state[column].absolute_value().maximum(scales[column]);
    moved[column] = state[column] + step;
    // what was added after rounding
    let taken = moved[column] - state[column];
    for (row, (value, before)) in
      rate(time, &moved).into_iter().zip(&base).enumerate()
    {
      matrix.set(row, column, (value - *before) / taken);
    }
    moved[column] = state[column];
  }
  matrix
}

/// One step from `time` over `step` with the `matrix` of
/// [`difference_jacobian`] or any other of its shape. The time derivative of
/// the rate is its difference over the step. Note, Eqs. 10.1, 10.5.
pub fn rosenbrock_step_with<T, F>(
  matrix: &DenseMatrix<T>,
  rate: &F,
  time: T,
  state: &[T],
  step: T) -> Result<Vec<T>, DynamicsError<T>>
where
  T: RealField,
  F: Fn(T, &[T]) -> Vec<T>,
{
  let two = T::from_f64(2.0);
  let stiff_count = matrix.columns();
  let implicit = T::from_f64(ROSENBROCK_GAMMA) * step;
  let mut left = DenseMatrix::identity(stiff_count);
  for row in 0..stiff_count
  {
    for column in 0..stiff_count
    {
      left.add_to(row, column, -implicit * matrix.get(row, column));
    }
  }
  let factors = LuFactorization::factorize(&left)
    .map_err(|_| DynamicsError::SingularJacobian)?;
  // (1 - gamma h A) k = right, the accumulators by substitution
  let solve = |right: Vec<T>|
  {
    let mut slope = factors.solve(&right[..stiff_count]);
    for row in stiff_count..right.len()
    {
      let coupling = matrix.row(row).iter().zip(&slope)
        .fold(T::zero(), |sum, (entry, value)| sum + *entry * *value);
      slope.push(right[row] + implicit * coupling);
    }
    slope
  };
  let now = rate(time, state);
  // gamma h df/dt; it changes the order in no case but the stiff one
  let drift: Vec<T> = rate(time + step, state).into_iter().zip(&now)
    .map(|(later, value)|
      T::from_f64(ROSENBROCK_GAMMA) * (later - *value)).collect();
  let first = solve(
    now.iter().zip(&drift).map(|(value, moved)| *value + *moved).collect());
  let predicted: Vec<T> = state.iter().zip(&first)
    .map(|(value, slope)| *value + step * *slope).collect();
  let second = solve(
    rate(time + step, &predicted).into_iter().zip(first.iter().zip(&drift))
      .map(|(value, (slope, moved))| value - two * *slope - *moved)
      .collect());
  let half = step / two;
  Ok(state.iter().zip(first.iter().zip(&second))
    .map(|(value, (one, other))|
      *value + half * (T::from_f64(3.0) * *one + *other))
    .collect())
}

/// One step of `state' = rate(time, state)` from `time` over `step`. The first
/// `stiff_count` states are the proper ones; the rest are accumulators, on
/// which no rate may depend. `scales` holds a typical size for each proper
/// state, in its unit.
pub fn rosenbrock_step<T, F>(
  rate: &F,
  time: T,
  state: &[T],
  step: T,
  scales: &[T],
  stiff_count: usize) -> Result<Vec<T>, DynamicsError<T>>
where
  T: RealField,
  F: Fn(T, &[T]) -> Vec<T>,
{
  let matrix = difference_jacobian(rate, time, state, scales, stiff_count);
  rosenbrock_step_with(&matrix, rate, time, state, step)
}

#[cfg(test)]
mod tests
{
  use super::*;

  #[test]
  fn gamma_makes_the_method_l_stable()
  {
    let gamma = ROSENBROCK_GAMMA;
    assert!((gamma * gamma - 2.0 * gamma + 0.5).abs() < 1.0e-15);
    assert!(rosenbrock_stability_function::<f64>(-1.0e12).abs() < 1.0e-11);
    let mut last = 1.0;
    for k in 0..400
    {
      let factor =
        rosenbrock_stability_function(-10f64.powf(-3.0 + 0.03 * k as f64));
      assert!(factor > 0.0 && factor < last, "{k} {factor}");
      last = factor;
    }
  }

  #[test]
  fn one_step_multiplies_a_decay_by_the_stability_function()
  {
    for product in [-1.0e-3, -0.4, -2.41, -30.0, -1.0e6, 0.2]
    {
      let rate = |_: f64, y: &[f64]| vec![product * y[0]];
      let matrix = DenseMatrix::from_rows(&[[product]]).unwrap();
      let new = rosenbrock_step_with(
        &matrix, &rate, 0.0, &[1.0], 1.0).unwrap()[0];
      let expected = rosenbrock_stability_function(product);
      assert!((new - expected).abs() < 4.0e-15 * expected.abs().max(1.0),
        "{product}: {new} {expected}");
    }
  }

  #[test]
  fn an_undamped_oscillation_does_not_grow()
  {
    // y'' = -w^2 y at steps from far below to far above its period
    for frequency in [0.01, 0.3, 1.0, 3.0, 100.0]
    {
      let rate = |_: f64, y: &[f64]| vec![frequency * y[1], -frequency * y[0]];
      let matrix =
        DenseMatrix::from_rows(&[[0.0, frequency], [-frequency, 0.0]]).unwrap();
      let new =
        rosenbrock_step_with(&matrix, &rate, 0.0, &[1.0, 0.0], 1.0).unwrap();
      let size = new[0].hypot(new[1]);
      assert!(size <= 1.0 + 1.0e-14, "{frequency} {size}");
      // |R|^2 = (1 + 2 g^2 y^2)/(1 + g^2 y^2)^2
      let share = (ROSENBROCK_GAMMA * frequency).powi(2);
      let expected = (1.0 + 2.0 * share).sqrt() / (1.0 + share);
      assert!((size / expected - 1.0).abs() < 1.0e-13);
    }
  }

  /// `y' = -y^2 + cos(t) + sin(t)^2`, `y = sin t` from 0: nonlinear and with
  /// an explicit time.
  fn error_at_one(steps: usize, matrix: Option<f64>) -> f64
  {
    let rate = |t: f64, y: &[f64]|
      vec![-y[0] * y[0] + t.cos() + t.sin().powi(2)];
    let step = 1.0 / steps as f64;
    let mut y = vec![0.0];
    for k in 0..steps
    {
      let time = k as f64 * step;
      y = match matrix
      {
        Some(entry) => rosenbrock_step_with(
          &DenseMatrix::from_rows(&[[entry]]).unwrap(), &rate, time, &y, step),
        None => rosenbrock_step(&rate, time, &y, step, &[1.0], 1),
      }.unwrap();
    }
    (y[0] - 1f64.sin()).abs()
  }

  #[test]
  fn the_order_is_two_with_the_jacobian_and_with_a_wrong_matrix()
  {
    for matrix in [None, Some(0.0), Some(-3.0)]
    {
      let ratio = error_at_one(80, matrix) / error_at_one(160, matrix);
      assert!((ratio - 4.0).abs() < 0.25, "{matrix:?} {ratio}");
    }
  }

  #[test]
  fn a_stiff_problem_is_followed_a_thousand_times_above_its_fast_scale()
  {
    // y' = -L (y - cos t) - sin t has the smooth solution cos t.
    let stiffness = 1.0e5;
    let rate =
      |t: f64, y: &[f64]| vec![-stiffness * (y[0] - t.cos()) - t.sin()];
    let step = 0.01;
    let mut y = vec![1.0];
    for k in 0..200
    {
      y = rosenbrock_step(
        &rate, k as f64 * step, &y, step, &[1.0], 1).unwrap();
    }
    // without df/dt the result would lag by gamma h, an error of 0.016
    assert!((y[0] - 2f64.cos()).abs() < 2.0e-4, "{}", y[0] - 2f64.cos());
  }

  #[test]
  fn accumulators_keep_a_linear_invariant_to_round_off()
  {
    // Robertson's reaction with a drain of the third species to an
    // accumulator: the sum of all four is constant.
    let rate = |_: f64, y: &[f64]|
    {
      let first = 0.04 * y[0];
      let back = 1.0e4 * y[1] * y[2];
      let second = 3.0e7 * y[1] * y[1];
      let drain = 0.1 * y[2];
      vec![-first + back, first - back - second, second - drain, drain]
    };
    let scales = [1.0, 1.0e-4, 1.0];
    // the second species starts near its quasi-steady value
    let start = 3.6e-5;
    let mut y = vec![1.0 - start, start, 0.0, 0.0];
    let mut without = y.clone();
    for k in 0..400
    {
      let time = 0.1 * k as f64;
      y = rosenbrock_step(&rate, time, &y, 0.1, &scales, 3).unwrap();
      let mut matrix = difference_jacobian(&rate, time, &without, &scales, 3);
      for column in 0..3
      {
        matrix.set(3, column, 0.0);
      }
      without =
        rosenbrock_step_with(&matrix, &rate, time, &without, 0.1).unwrap();
    }
    let sum: f64 = y.iter().sum();
    assert!((sum - 1.0).abs() < 1.0e-13, "{sum}");
    assert!(y[3] > 0.05);
    let lost = without.iter().sum::<f64>() - 1.0;
    assert!(lost.abs() > 1.0e-8, "{lost}");
  }

  #[test]
  fn a_matrix_without_a_solution_is_refused()
  {
    // 1 - gamma h A = 0
    let matrix =
      DenseMatrix::from_rows(&[[0.0, 1.0 / ROSENBROCK_GAMMA], [
        1.0 / ROSENBROCK_GAMMA, 0.0]]).unwrap();
    let rate = |_: f64, y: &[f64]| y.to_vec();
    assert_eq!(
      rosenbrock_step_with(&matrix, &rate, 0.0, &[1.0, 1.0], 1.0),
      Err(DynamicsError::SingularJacobian));
  }
}
