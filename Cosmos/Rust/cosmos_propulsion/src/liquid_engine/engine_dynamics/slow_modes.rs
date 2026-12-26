//! The slowest modes of a small deviation from a steady state, and the time
//! constant of a recorded response.
//!
//! Derivation: `documents/derivations/EngineTransients.md` section 11. C++
//! twin: `EngineDynamics/SlowModes.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::dense_matrix::DenseMatrix;
use cosmos_numerical::linear_algebra::lu::LuFactorization;

use super::DynamicsError;

/// Sweeps of the inverse iteration. Chosen: enough for moduli that differ by
/// 12 percent, and twice what the tests need.
const MAXIMUM_SWEEPS: usize = 200;

/// Change of an eigenvalue in a sweep, over its modulus, that ends the
/// iteration, in square roots of the machine epsilon: 1.5e-10 in `f64`.
const TOLERANCE_IN_ROOTS: f64 = 1.0e-2;

/// A mode `exp(lambda t)` of a linear system.
#[derive(Clone, Debug, PartialEq)]
pub struct Mode<T>
{
  /// 1/s
  pub real: T,
  /// 1/s, not negative.
  pub imaginary: T,
  /// `|A v - lambda v| / |lambda v|`: how well it is converged.
  pub residual: T,
  /// The real part of the eigenvector `v`, of unit length, in the units of the
  /// matrix.
  pub direction: Vec<T>,
}

impl<T: RealField> Mode<T>
{
  /// The time in which a decay falls by the factor e, s. Negative for growth.
  pub fn time_constant(&self) -> T { -T::one() / self.real }
}

/// Derivative of `rate` at `state` by central differences with the cube root
/// of the machine epsilon as relative step, in units of the `scales`: entry
/// `(i, j)` is `(dy_i'/s_i) / (dy_j/s_j)`. The eigenvalues are those of the
/// plain derivative, and the matrix is dimensionally one, 1/s throughout.
pub fn central_jacobian<T, F>(rate: &F, state: &[T], scales: &[T])
  -> DenseMatrix<T>
where
  T: RealField,
  F: Fn(&[T]) -> Vec<T>,
{
  let count = scales.len();
  let relative = T::machine_epsilon().power(T::one() / T::from_f64(3.0));
  let mut matrix = DenseMatrix::zeros(count, count);
  let mut moved = state.to_vec();
  for column in 0..count
  {
    let step =
      relative * state[column].absolute_value().maximum(scales[column]);
    let (above, below) = (state[column] + step, state[column] - step);
    moved[column] = above;
    let forward = rate(&moved);
    moved[column] = below;
    let backward = rate(&moved);
    moved[column] = state[column];
    for row in 0..count
    {
      matrix.set(row, column, (forward[row] - backward[row])
        / (above - below) * scales[column] / scales[row]);
    }
  }
  matrix
}

fn dot<T: RealField>(a: &[T], b: &[T]) -> T
{
  a.iter().zip(b).fold(T::zero(), |sum, (x, y)| sum + *x * *y)
}

fn combined<T: RealField>(x: T, a: &[T], y: T, b: &[T]) -> Vec<T>
{
  a.iter().zip(b).map(|(p, q)| x * *p + y * *q).collect()
}

fn normalized<T: RealField>(vector: Vec<T>) -> Vec<T>
{
  let length = dot(&vector, &vector).square_root();
  vector.into_iter().map(|value| value / length).collect()
}

/// Two orthonormal vectors that span what `first` and `second` span. The
/// second pass removes what round-off leaves of the first vector.
fn orthonormal<T: RealField>(first: Vec<T>, second: Vec<T>) -> [Vec<T>; 2]
{
  let first = normalized(first);
  let mut second = normalized(second);
  for _ in 0..2
  {
    let share = dot(&first, &second);
    second = normalized(combined(T::one(), &second, -share, &first));
  }
  [first, second]
}

/// Real parts and imaginary part of the eigenvalues of a 2 by 2 matrix, the
/// smaller modulus first; the imaginary parts are plus and minus the third
/// number.
fn eigenvalues<T: RealField>(b: &[[T; 2]; 2]) -> [T; 3]
{
  let half = T::from_f64(0.5);
  let mean = half * (b[0][0] + b[1][1]);
  let away = half * (b[0][0] - b[1][1]);
  let discriminant = away * away + b[0][1] * b[1][0];
  if discriminant < T::zero()
  {
    return [mean, mean, (-discriminant).square_root()];
  }
  let root = discriminant.square_root();
  // the larger one without cancellation, the smaller from the determinant
  let larger = if mean < T::zero() { mean - root } else { mean + root };
  let determinant = b[0][0] * b[1][1] - b[0][1] * b[1][0];
  let smaller =
    if larger == T::zero() { larger } else { determinant / larger };
  [smaller, larger, T::zero()]
}

/// The two modes of `matrix` whose eigenvalues have the smallest modulus. A
/// complex pair is returned twice. If the second and third modulus are equal
/// only the first mode converges: read `residual`.
pub fn slowest_modes<T: RealField>(matrix: &DenseMatrix<T>)
  -> Result<[Mode<T>; 2], DynamicsError<T>>
{
  let count = matrix.rows();
  if count < 2 || !matrix.is_square()
  {
    return Err(DynamicsError::InvalidInput {
      name: "size of the matrix", value: T::from_f64(count as f64) });
  }
  let factors = LuFactorization::factorize(matrix)
    .map_err(|_| DynamicsError::SingularJacobian)?;
  let tolerance =
    T::from_f64(TOLERANCE_IN_ROOTS) * T::machine_epsilon().square_root();
  // Two starts without a symmetry that a mode could be orthogonal to.
  let start = |k: usize, shift: f64|
    T::from_f64(1.0 + ((k as f64 + shift) * 0.754_877_666).fract());
  let mut basis = orthonormal(
    (0..count).map(|k| start(k, 0.0)).collect(),
    (0..count).map(|k| start(k * k, 0.5)).collect());
  let mut last = [T::zero(); 3];
  let mut images = [Vec::new(), Vec::new()];
  let mut small = [[T::zero(); 2]; 2];
  let mut settled = false;
  for _ in 0..MAXIMUM_SWEEPS
  {
    let [first, second] = &basis;
    basis = orthonormal(factors.solve(first), factors.solve(second));
    images = [
      matrix.multiply_vector(&basis[0]), matrix.multiply_vector(&basis[1])];
    for row in 0..2
    {
      for column in 0..2
      {
        small[row][column] = dot(&basis[row], &images[column]);
      }
    }
    let found = eigenvalues(&small);
    let modulus = (found[0] * found[0] + found[2] * found[2]).square_root();
    settled = found.iter().zip(&last).all(|(new, old)|
      (*new - *old).absolute_value() <= tolerance * modulus);
    last = found;
    if settled
    {
      break;
    }
  }
  if !last.iter().all(|value| value.is_finite())
  {
    return Err(DynamicsError::SingularJacobian);
  }
  let mode = |real: T, imaginary: T|
  {
    // an eigenvector of the small matrix from the row that is further from 0
    let (a, b) = (small[0][0] - real, small[1][1] - real);
    let by_first = a.absolute_value() + small[0][1].absolute_value()
      >= b.absolute_value() + small[1][0].absolute_value();
    // x + i y, as [[x0, x1], [y0, y1]]
    let vector = if by_first
    {
      [[-small[0][1], a], [T::zero(), -imaginary]]
    }
    else
    {
      [[b, -small[1][0]], [-imaginary, T::zero()]]
    };
    let lifted = |of: &[Vec<T>; 2], part: usize|
      combined(vector[part][0], &of[0], vector[part][1], &of[1]);
    let (x, y) = (lifted(&basis, 0), lifted(&basis, 1));
    let (image_x, image_y) = (lifted(&images, 0), lifted(&images, 1));
    let mut error = T::zero();
    let mut size = T::zero();
    for k in 0..count
    {
      let expected_x = real * x[k] - imaginary * y[k];
      let expected_y = real * y[k] + imaginary * x[k];
      let (off_x, off_y) = (image_x[k] - expected_x, image_y[k] - expected_y);
      error = error + off_x * off_x + off_y * off_y;
      size = size + expected_x * expected_x + expected_y * expected_y;
    }
    Mode {
      real,
      imaginary,
      residual: (error / size).square_root(),
      direction: normalized(x),
    }
  };
  let modes = [mode(last[0], last[2]), mode(last[1], last[2])];
  let first_is_good = modes[0].residual
    <= T::machine_epsilon().square_root();
  if !settled && !first_is_good
  {
    return Err(DynamicsError::NoConvergence);
  }
  Ok(modes)
}

/// The time constant, s, of the first-order lag with the same area between the
/// response and its end: `integral of (end - value) dt / (end - start)`. The
/// record starts at the step and has settled at its last sample. For a linear
/// response this is the sum of its time constants less those of its zeros.
/// Note, Eq. 11.1; trapezoid rule.
pub fn lag_time_constant<T: RealField>(times: &[T], values: &[T])
  -> Result<T, DynamicsError<T>>
{
  let count = times.len();
  if count < 2 || values.len() != count
  {
    return Err(DynamicsError::InvalidInput {
      name: "samples of a response", value: T::from_f64(count as f64) });
  }
  let end = values[count - 1];
  let change = end - values[0];
  if !(change.absolute_value() > T::zero()) || !change.is_finite()
  {
    return Err(DynamicsError::InvalidInput {
      name: "change of a response", value: change });
  }
  let half = T::from_f64(0.5);
  let mut area = T::zero();
  for k in 1..count
  {
    let width = times[k] - times[k - 1];
    if !(width >= T::zero())
    {
      return Err(DynamicsError::InvalidInput {
        name: "time of a sample", value: times[k] });
    }
    area = area + half * width * ((end - values[k]) + (end - values[k - 1]));
  }
  Ok(area / change)
}

#[cfg(test)]
mod tests
{
  use super::*;

  /// `P D P^-1` for a matrix P with a simple inverse: P = 1 + u w^T, w.u = 0.
  fn similar(diagonal_blocks: &DenseMatrix<f64>) -> DenseMatrix<f64>
  {
    let count = diagonal_blocks.rows();
    let u: Vec<f64> = (0..count)
      .map(|k| if k % 2 == 0 { 1.0 } else { -1.0 }).collect();
    let w: Vec<f64> = (0..count).map(|k| 0.3 + (k / 2) as f64).collect();
    assert!(dot(&u, &w).abs() < 1.0e-12);
    let mut there = DenseMatrix::identity(count);
    let mut back = DenseMatrix::identity(count);
    for i in 0..count
    {
      for j in 0..count
      {
        there.add_to(i, j, u[i] * w[j]);
        back.add_to(i, j, -u[i] * w[j]);
      }
    }
    there.multiply(diagonal_blocks).multiply(&back)
  }

  fn diagonal(values: &[f64]) -> DenseMatrix<f64>
  {
    let mut matrix = DenseMatrix::zeros(values.len(), values.len());
    for (k, value) in values.iter().enumerate()
    {
      matrix.set(k, k, *value);
    }
    matrix
  }

  #[test]
  fn two_real_modes_are_found_with_their_directions()
  {
    let matrix =
      similar(&diagonal(&[-50.0, -3.0, -700.0, -9.0, -1.0e4, -33.0]));
    let [slow, next] = slowest_modes(&matrix).unwrap();
    assert!((slow.real + 3.0).abs() < 1.0e-9, "{slow:?}");
    assert!((next.real + 9.0).abs() < 1.0e-9, "{next:?}");
    assert_eq!((slow.imaginary, next.imaginary), (0.0, 0.0));
    assert!(slow.residual < 1.0e-6 && next.residual < 1.0e-6);
    assert!((slow.time_constant() - 1.0 / 3.0).abs() < 1.0e-9);
    let image = matrix.multiply_vector(&slow.direction);
    for (value, along) in image.iter().zip(&slow.direction)
    {
      assert!((value + 3.0 * along).abs() < 1.0e-6);
    }
  }

  #[test]
  fn a_complex_pair_is_found()
  {
    let mut blocks = diagonal(&[-2.0, -2.0, -40.0, -90.0]);
    blocks.set(0, 1, 7.0);
    blocks.set(1, 0, -7.0);
    let [one, other] = slowest_modes(&similar(&blocks)).unwrap();
    for mode in [one, other]
    {
      assert!((mode.real + 2.0).abs() < 1.0e-8, "{mode:?}");
      assert!((mode.imaginary - 7.0).abs() < 1.0e-8, "{mode:?}");
      assert!(mode.residual < 1.0e-6);
    }
  }

  #[test]
  fn a_real_mode_before_a_pair_is_told_by_its_residual()
  {
    let mut blocks = diagonal(&[-1.0, -20.0, -20.0, -400.0]);
    blocks.set(1, 2, 15.0);
    blocks.set(2, 1, -15.0);
    let [slow, next] = slowest_modes(&similar(&blocks)).unwrap();
    assert!((slow.real + 1.0).abs() < 1.0e-9 && slow.residual < 1.0e-9);
    assert!(next.residual > 1.0e-3, "{next:?}");
  }

  #[test]
  fn a_rest_state_that_is_not_isolated_is_refused()
  {
    assert_eq!(
      slowest_modes(&diagonal(&[0.0, -1.0, -2.0])),
      Err(DynamicsError::SingularJacobian));
    assert!(slowest_modes(&diagonal(&[-1.0])).is_err());
  }

  #[test]
  fn the_jacobian_is_second_order_and_scaled()
  {
    let rate = |y: &[f64]| vec![y[0] * y[0] * y[1], -y[1] * 3.0 + y[0].sin()];
    let scales = [2.0, 10.0];
    let state = [1.3, 4.0];
    let matrix = central_jacobian(&rate, &state, &scales);
    let expected = [[2.0 * 1.3 * 4.0, 1.69 * 10.0 / 2.0],
      [1.3f64.cos() * 2.0 / 10.0, -3.0]];
    for (row, values) in expected.iter().enumerate()
    {
      for (column, value) in values.iter().enumerate()
      {
        assert!((matrix.get(row, column) - value).abs() < 1.0e-8);
      }
    }
  }

  #[test]
  fn the_area_of_a_lag_is_its_time_constant()
  {
    let constant = 0.07;
    let times: Vec<f64> = (0..=4000).map(|k| 5.0e-4 * k as f64).collect();
    let lag: Vec<f64> =
      times.iter().map(|t| 3.0 - 1.2 * (-t / constant).exp()).collect();
    let found = lag_time_constant(&times, &lag).unwrap();
    // the trapezoid rule errs by (step/constant)^2/12
    assert!((found / constant - 1.0).abs() < 5.0e-6, "{found}");
    // two lags in series add their constants
    let (a, b) = (0.07, 0.02);
    let two: Vec<f64> = times.iter()
      .map(|t| 1.0 - (a * (-t / a).exp() - b * (-t / b).exp()) / (a - b))
      .collect();
    let found = lag_time_constant(&times, &two).unwrap();
    assert!((found - 0.09).abs() < 1.0e-6, "{found}");
    assert!(lag_time_constant(&times, &vec![1.0; times.len()]).is_err());
    assert!(lag_time_constant(&times[..1], &lag[..1]).is_err());
    assert!(lag_time_constant(&[1.0, 0.0], &[1.0, 0.0]).is_err());
  }
}
