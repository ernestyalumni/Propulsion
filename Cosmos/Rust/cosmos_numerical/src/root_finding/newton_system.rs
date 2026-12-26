//! Several equations in as many unknowns: a damped Newton method.
//!
//! The balances of an engine or of a reacting gas mix pascals, kilograms per
//! second and watts, so the caller states the size of every unknown and of
//! every residual. All norms, tolerances and pivots then refer to
//! dimensionless numbers.
//!
//! Derivation of the step, the difference quotient, the damping and the two
//! stopping rules: `documents/derivations/NumericalFoundations.md` section 6.
//! C++ twin: `Cosmos/Source/Numerical/RootFinding/NewtonSystem.h`.

use crate::field::RealField;
use crate::linear_algebra::dense_matrix::DenseMatrix;
use crate::linear_algebra::lu::{LuError, LuFactorization};

/// The fraction of the promised decrease that a step has to deliver. Small, so
/// that it only rejects steps that do not help (KINSOL, section 7.2.5).
pub const SUFFICIENT_DECREASE: f64 = 1.0e-4;

/// One failed trial shortens the step at most to this fraction. A choice, not
/// a sensitive one: a failed trial already halves the step by itself.
pub const SHORTEST_BACKTRACK: f64 = 0.1;

/// The magnitudes that turn unknowns and residuals into numbers of order one.
#[derive(Clone, Debug, PartialEq)]
pub struct NewtonScales<T>
{
  unknowns: Vec<T>,
  residuals: Vec<T>,
}

impl<T: RealField> NewtonScales<T>
{
  /// `unknowns[j]` is a typical size of unknown `j` in its own unit, for
  /// example 1e7 for a chamber pressure in Pa. `residuals[i]` is the size of
  /// the terms that cancel in equation `i`, in the unit of that equation.
  /// All must be positive and finite.
  pub fn new(unknowns: Vec<T>, residuals: Vec<T>)
    -> Result<Self, NewtonError<T>>
  {
    if unknowns.is_empty()
    {
      return Err(NewtonError::NoUnknowns);
    }
    if residuals.len() != unknowns.len()
    {
      return Err(NewtonError::SizeMismatch {
        expected: unknowns.len(), found: residuals.len() });
    }
    for scales in [&unknowns, &residuals]
    {
      for (index, &value) in scales.iter().enumerate()
      {
        if !(value > T::zero()) || !value.is_finite()
        {
          return Err(NewtonError::InvalidScale { index, value });
        }
      }
    }
    Ok(Self { unknowns, residuals })
  }
}

/// When the iteration ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NewtonSettings<T>
{
  residual_tolerance: T,
  step_tolerance: T,
  maximum_iterations: usize,
}

impl<T: RealField> NewtonSettings<T>
{
  /// Stop when no residual exceeds `residual_tolerance` times its scale, or
  /// when the full Newton step moves no unknown by more than `step_tolerance`
  /// times its scale and no residual exceeds `step_tolerance` times its own.
  /// The second rule estimates the error of the unknowns, and that step is
  /// still taken, so the final error is of the order of its square. Both
  /// tolerances are dimensionless; zero switches a rule off.
  pub fn new(
    residual_tolerance: T, step_tolerance: T, maximum_iterations: usize)
    -> Result<Self, NewtonError<T>>
  {
    for tolerance in [residual_tolerance, step_tolerance]
    {
      if !(tolerance >= T::zero()) || !tolerance.is_finite()
      {
        return Err(NewtonError::InvalidTolerance(tolerance));
      }
    }
    Ok(Self { residual_tolerance, step_tolerance, maximum_iterations })
  }

  /// Tolerances for a function evaluated to round-off: `epsilon` for the
  /// residuals and `sqrt(epsilon)` for the step, whose square is `epsilon`.
  /// A function that is itself the result of an iteration needs larger ones.
  pub fn to_working_precision(maximum_iterations: usize) -> Self
  {
    Self {
      residual_tolerance: T::machine_epsilon(),
      step_tolerance: T::machine_epsilon().square_root(),
      maximum_iterations,
    }
  }
}

/// The last point of an iteration.
#[derive(Clone, Debug, PartialEq)]
pub struct NewtonSolution<T>
{
  /// The unknowns, in their own units.
  pub unknowns: Vec<T>,
  /// The residuals at `unknowns`, in their own units.
  pub residuals: Vec<T>,
  /// The largest residual relative to its scale.
  pub residual_norm: T,
  /// The largest component, relative to its scale, of the last full Newton
  /// step: an estimate of the error before that step. Zero if none was
  /// computed.
  pub step_norm: T,
  /// Jacobians factored.
  pub iterations: usize,
  /// Calls of the function, those for difference quotients included.
  pub evaluations: usize,
}

/// Why no solution was returned. The `estimate` is the last accepted point.
#[derive(Clone, Debug, PartialEq)]
pub enum NewtonError<T>
{
  /// There is nothing to solve for.
  NoUnknowns,
  /// A vector or a Jacobian has `found` entries on a side that needs
  /// `expected`.
  SizeMismatch { expected: usize, found: usize },
  /// A scale is not positive and finite.
  InvalidScale { index: usize, value: T },
  /// A tolerance is negative, NaN or infinite.
  InvalidTolerance(T),
  /// The initial point or the residual with this index there is not finite.
  NotFiniteAtStart { index: usize },
  /// The derivative of a residual by an unknown is not finite.
  JacobianNotFinite
  {
    residual: usize, unknown: usize, estimate: NewtonSolution<T>,
  },
  /// The linearized equations do not determine this unknown.
  SingularJacobian { unknown: usize, estimate: NewtonSolution<T> },
  /// No fraction of the Newton step lowers the residuals: a minimum that is
  /// not a root, a wrong Jacobian, or a function noisier than the tolerances.
  NoDescent { estimate: NewtonSolution<T> },
  /// The iterations ran out.
  DidNotConverge { estimate: NewtonSolution<T> },
}

/// Solve `f(x) = 0` with a Jacobian from difference quotients.
///
/// `f` maps the unknowns to as many residuals, in the units of `scales`. It
/// may return NaN to forbid a point, for example a negative temperature: the
/// step is then shortened. Each iteration costs one call per unknown and at
/// least one more.
pub fn solve_system<T, F>(
  f: F,
  initial: &[T],
  scales: &NewtonScales<T>,
  settings: &NewtonSettings<T>)
  -> Result<NewtonSolution<T>, NewtonError<T>>
where
  T: RealField,
  F: FnMut(&[T]) -> Vec<T>,
{
  iterate(
    ScaledFunction { f, scales, evaluations: 0 },
    difference_jacobian, initial, settings)
}

/// Solve `f(x) = 0` with the Jacobian supplied: entry `(i, j)` is the
/// derivative of residual `i` by unknown `j`, in physical units.
pub fn solve_system_with_jacobian<T, F, J>(
  f: F,
  mut jacobian: J,
  initial: &[T],
  scales: &NewtonScales<T>,
  settings: &NewtonSettings<T>)
  -> Result<NewtonSolution<T>, NewtonError<T>>
where
  T: RealField,
  F: FnMut(&[T]) -> Vec<T>,
  J: FnMut(&[T]) -> DenseMatrix<T>,
{
  let size = scales.unknowns.len();
  let scaled_jacobian = |
    function: &mut ScaledFunction<'_, T, F>, point: &Point<T>|
  {
    let mut matrix = jacobian(&point.unknowns);
    for found in [matrix.rows(), matrix.columns()]
    {
      if found != size
      {
        return Err(NewtonError::SizeMismatch { expected: size, found });
      }
    }
    for i in 0..size
    {
      for j in 0..size
      {
        let scale = function.scales.unknowns[j] / function.scales.residuals[i];
        matrix.set(i, j, matrix.get(i, j) * scale);
      }
    }
    Ok(matrix)
  };
  iterate(
    ScaledFunction { f, scales, evaluations: 0 },
    scaled_jacobian, initial, settings)
}

/// The function together with its scales and the number of calls.
struct ScaledFunction<'a, T, F>
{
  f: F,
  scales: &'a NewtonScales<T>,
  evaluations: usize,
}

/// A point with the function values there.
struct Point<T>
{
  unknowns: Vec<T>,
  residuals: Vec<T>,
  /// The residuals over their scales.
  scaled_residuals: Vec<T>,
}

impl<T: RealField, F: FnMut(&[T]) -> Vec<T>> ScaledFunction<'_, T, F>
{
  /// The function at a point. A step may end beyond the largest number: the
  /// function is not called there, and its value counts as NaN.
  fn evaluate(&mut self, unknowns: Vec<T>) -> Result<Point<T>, NewtonError<T>>
  {
    if unknowns.iter().any(|x| !x.is_finite())
    {
      let nothing = vec![T::from_f64(f64::NAN); unknowns.len()];
      return Ok(Point {
        unknowns, residuals: nothing.clone(), scaled_residuals: nothing });
    }
    self.evaluations += 1;
    let residuals = (self.f)(&unknowns);
    if residuals.len() != unknowns.len()
    {
      return Err(NewtonError::SizeMismatch {
        expected: unknowns.len(), found: residuals.len() });
    }
    let scaled_residuals = residuals.iter().zip(&self.scales.residuals)
      .map(|(&residual, &scale)| residual / scale).collect();
    Ok(Point { unknowns, residuals, scaled_residuals })
  }

  /// The point `x_j + fraction * X_j * step_j`.
  fn evaluate_along(&mut self, from: &Point<T>, step: &[T], fraction: T)
    -> Result<Point<T>, NewtonError<T>>
  {
    let unknowns = (0..step.len())
      .map(|j| from.unknowns[j] + fraction * self.scales.unknowns[j] * step[j])
      .collect();
    self.evaluate(unknowns)
  }
}

impl<T: RealField> Point<T>
{
  fn first_not_finite(&self) -> Option<usize>
  {
    self.scaled_residuals.iter().position(|residual| !residual.is_finite())
  }

  /// Half the sum of the squared scaled residuals.
  fn merit(&self) -> T
  {
    let sum = self.scaled_residuals.iter()
      .fold(T::zero(), |sum, &residual| sum + residual * residual);
    T::from_f64(0.5) * sum
  }

  fn as_solution(&self, step_norm: T, iterations: usize, evaluations: usize)
    -> NewtonSolution<T>
  {
    NewtonSolution {
      unknowns: self.unknowns.clone(),
      residuals: self.residuals.clone(),
      residual_norm: maximum_norm(&self.scaled_residuals),
      step_norm,
      iterations,
      evaluations,
    }
  }
}

/// The largest magnitude among finite numbers.
fn maximum_norm<T: RealField>(vector: &[T]) -> T
{
  vector.iter()
    .fold(T::zero(), |largest, x| largest.maximum(x.absolute_value()))
}

/// The scaled Jacobian by one-sided differences (note 6.3), forward unless
/// that leaves the domain of the function.
fn difference_jacobian<T, F>(
  function: &mut ScaledFunction<'_, T, F>, point: &Point<T>)
  -> Result<DenseMatrix<T>, NewtonError<T>>
where
  T: RealField,
  F: FnMut(&[T]) -> Vec<T>,
{
  let size = point.unknowns.len();
  let mut jacobian = DenseMatrix::zeros(size, size);
  for j in 0..size
  {
    let x = point.unknowns[j];
    let scale = function.scales.unknowns[j];
    let increment =
      T::machine_epsilon().square_root() * x.absolute_value().maximum(scale);
    let mut shifted = point.unknowns.clone();
    shifted[j] = x + increment;
    let mut neighbour = function.evaluate(shifted)?;
    if neighbour.first_not_finite().is_some()
    {
      let mut shifted = point.unknowns.clone();
      shifted[j] = x - increment;
      neighbour = function.evaluate(shifted)?;
    }
    // The difference that was applied, after rounding.
    let applied = (neighbour.unknowns[j] - x) / scale;
    for i in 0..size
    {
      let difference =
        neighbour.scaled_residuals[i] - point.scaled_residuals[i];
      jacobian.set(i, j, difference / applied);
    }
  }
  Ok(jacobian)
}

/// The algorithm of note 6.6. `jacobian` returns the scaled matrix.
fn iterate<T, F, J>(
  mut function: ScaledFunction<'_, T, F>,
  mut jacobian: J,
  initial: &[T],
  settings: &NewtonSettings<T>)
  -> Result<NewtonSolution<T>, NewtonError<T>>
where
  T: RealField,
  F: FnMut(&[T]) -> Vec<T>,
  J: FnMut(&mut ScaledFunction<'_, T, F>, &Point<T>)
    -> Result<DenseMatrix<T>, NewtonError<T>>,
{
  let size = function.scales.unknowns.len();
  if initial.len() != size
  {
    return Err(NewtonError::SizeMismatch {
      expected: size, found: initial.len() });
  }
  if let Some(index) = initial.iter().position(|x| !x.is_finite())
  {
    return Err(NewtonError::NotFiniteAtStart { index });
  }
  let zero = T::zero();
  let one = T::one();
  let half = T::from_f64(0.5);
  let promised = T::from_f64(2.0 * SUFFICIENT_DECREASE);
  let shortest = T::from_f64(SHORTEST_BACKTRACK);
  let small_residual =
    settings.residual_tolerance.maximum(settings.step_tolerance);

  let mut point = function.evaluate(initial.to_vec())?;
  if let Some(index) = point.first_not_finite()
  {
    return Err(NewtonError::NotFiniteAtStart { index });
  }
  let mut step_norm = zero;
  let mut iterations = 0;
  loop
  {
    if maximum_norm(&point.scaled_residuals) <= settings.residual_tolerance
    {
      return Ok(point.as_solution(step_norm, iterations, function.evaluations));
    }
    if iterations == settings.maximum_iterations
    {
      return Err(NewtonError::DidNotConverge {
        estimate:
          point.as_solution(step_norm, iterations, function.evaluations) });
    }

    let matrix = jacobian(&mut function, &point)?;
    iterations += 1;
    let estimate =
      point.as_solution(step_norm, iterations, function.evaluations);
    let step = match LuFactorization::factorize(&matrix)
    {
      Ok(factors) =>
      {
        let opposite: Vec<T> =
          point.scaled_residuals.iter().map(|&residual| -residual).collect();
        factors.solve(&opposite)
      }
      Err(LuError::NotFinite { row, column }) =>
      {
        return Err(NewtonError::JacobianNotFinite {
          residual: row, unknown: column, estimate });
      }
      Err(LuError::Singular { pivot_index }) =>
      {
        return Err(NewtonError::SingularJacobian {
          unknown: pivot_index, estimate });
      }
      Err(LuError::Empty) | Err(LuError::NotSquare { .. }) =>
      {
        unreachable!("the Jacobian has the size of the scales")
      }
    };
    if let Some(unknown) = step.iter().position(|x| !x.is_finite())
    {
      return Err(NewtonError::SingularJacobian { unknown, estimate });
    }
    step_norm = maximum_norm(&step);

    let present = point.merit();
    let mut fraction = one;
    let mut trial = function.evaluate_along(&point, &step, fraction)?;
    if step_norm <= settings.step_tolerance
    {
      // Short because the root is near, or because the function is steep?
      // Only near a root is the residual small as well (note 6.5).
      let improved =
        trial.first_not_finite().is_none() && trial.merit() < present;
      let best = if improved { &trial } else { &point };
      if maximum_norm(&best.scaled_residuals) <= small_residual
      {
        return Ok(
          best.as_solution(step_norm, iterations, function.evaluations));
      }
    }

    // Backtracking: the slope of the merit along the step is -2 * present.
    loop
    {
      let merit = trial.merit();
      if trial.first_not_finite().is_some() || !merit.is_finite()
      {
        fraction = half * fraction;
      }
      // The bound rounds to the present value for a very short step.
      else if merit < present
        && merit <= (one - promised * fraction) * present
      {
        break;
      }
      else
      {
        let curvature = merit - present + (present + present) * fraction;
        let lowest = present * fraction * fraction / curvature;
        fraction = lowest.maximum(shortest * fraction);
      }
      if !(fraction * step_norm > T::machine_epsilon())
      {
        return Err(NewtonError::NoDescent {
          estimate:
            point.as_solution(step_norm, iterations, function.evaluations) });
      }
      trial = function.evaluate_along(&point, &step, fraction)?;
    }
    point = trial;
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::interpolation::piecewise_linear::PiecewiseLinear;

  const EPSILON: f64 = f64::EPSILON;

  fn unit_scales(size: usize) -> NewtonScales<f64>
  {
    NewtonScales::new(vec![1.0; size], vec![1.0; size]).unwrap()
  }

  fn settings() -> NewtonSettings<f64>
  {
    NewtonSettings::to_working_precision(50)
  }

  fn one_by_one(value: f64) -> DenseMatrix<f64>
  {
    DenseMatrix::from_rows(&[[value]]).unwrap()
  }

  #[test]
  fn the_error_constant_of_a_square_root_is_the_predicted_one()
  {
    // e_{k+1} / e_k^2 -> F'' / (2 F') = 1 / (2 sqrt(2)) for x^2 - 2. With the
    // exact Jacobian and full steps the function is called at the iterates
    // and nowhere else.
    let mut iterates = Vec::new();
    let solution = solve_system_with_jacobian(
      |x: &[f64]| { iterates.push(x[0]); vec![x[0] * x[0] - 2.0] },
      |x: &[f64]| one_by_one(2.0 * x[0]),
      &[1.0], &unit_scales(1), &settings()).unwrap();
    let exact = 2.0_f64.sqrt();
    assert!((solution.unknowns[0] - exact).abs() <= EPSILON * exact);
    assert_eq!(solution.evaluations, iterates.len());

    let errors: Vec<f64> = iterates.iter().map(|x| (x - exact).abs()).collect();
    let mut checked = 0;
    for pair in errors.windows(2)
    {
      if pair[0] < 1.0e-1 && pair[1] > 1.0e-13
      {
        let constant = pair[1] / (pair[0] * pair[0]);
        assert!(
          (constant * 2.0 * exact - 1.0).abs() <= 0.1, "constant {constant}");
        checked += 1;
      }
    }
    assert!(checked >= 2, "{errors:?}");
  }

  #[test]
  fn an_affine_system_takes_one_step()
  {
    // 3x + y = 9, x - 2y = -4: x = 2, y = 3.
    let solution = solve_system_with_jacobian(
      |x: &[f64]| vec![3.0 * x[0] + x[1] - 9.0, x[0] - 2.0 * x[1] + 4.0],
      |_: &[f64]| DenseMatrix::from_rows(&[[3.0, 1.0], [1.0, -2.0]]).unwrap(),
      &[-7.0, 40.0], &unit_scales(2),
      &NewtonSettings::new(1.0e-13, 0.0, 1).unwrap()).unwrap();
    assert_eq!(solution.iterations, 1);
    assert!((solution.unknowns[0] - 2.0).abs() <= 1.0e-14);
    assert!((solution.unknowns[1] - 3.0).abs() <= 1.0e-14);
  }

  #[test]
  fn differences_and_derivatives_lead_to_the_same_root()
  {
    // Rosenbrock's valley as a system, from the usual start (-1.2, 1): the
    // full step from there raises the residual norm.
    let valley = |x: &[f64]| vec![10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]];
    let slope = |x: &[f64]|
      DenseMatrix::from_rows(&[[-20.0 * x[0], 10.0], [-1.0, 0.0]]).unwrap();
    let start = [-1.2, 1.0];
    let exact = solve_system_with_jacobian(
      valley, slope, &start, &unit_scales(2), &settings()).unwrap();
    let differences =
      solve_system(valley, &start, &unit_scales(2), &settings()).unwrap();
    for solution in [&exact, &differences]
    {
      for x in &solution.unknowns
      {
        assert!((x - 1.0).abs() <= 8.0 * EPSILON, "{solution:?}");
      }
    }
    // Two more calls per iteration for the two difference quotients.
    assert_eq!(exact.iterations, differences.iterations);
    assert_eq!(
      differences.evaluations, exact.evaluations + 2 * differences.iterations);
  }

  #[test]
  fn damping_saves_a_start_from_which_the_full_step_diverges()
  {
    // The full step for arctan x leads away from the root for |x| > 1.3917.
    for start in [1.5, 10.0, -1.0e3, 1.0e6]
    {
      let full = start - (1.0 + start * start) * f64::atan(start);
      assert!(full.abs() > f64::abs(start));
      let solution = solve_system(
        |x: &[f64]| vec![x[0].atan()],
        &[start], &unit_scales(1), &settings()).unwrap();
      assert!(solution.unknowns[0].abs() <= 1.0e-14, "{solution:?}");
    }
  }

  #[test]
  fn a_failed_step_is_shortened_to_the_minimum_of_the_parabola()
  {
    // Note 6.4 with lambda = 1: the next fraction is g0 / (g1 + g0), here
    // with g = arctan(x)^2 / 2 from x = 1.5, where the full step overshoots.
    let mut called = Vec::new();
    solve_system_with_jacobian(
      |x: &[f64]| { called.push(x[0]); vec![x[0].atan()] },
      |x| one_by_one(1.0 / (1.0 + x[0] * x[0])),
      &[1.5], &unit_scales(1), &settings()).unwrap();
    let step = -(1.0 + 1.5 * 1.5) * 1.5_f64.atan();
    assert!((called[1] - (1.5 + step)).abs() <= 4.0 * EPSILON);
    let (before, after) = (1.5_f64.atan().powi(2), called[1].atan().powi(2));
    assert!(after > before);
    let fraction = before / (after + before);
    assert!((0.1..0.5).contains(&fraction), "{fraction}");
    assert!((called[2] - (1.5 + fraction * step)).abs() <= 8.0 * EPSILON);
  }

  #[test]
  fn a_trial_that_is_far_off_is_shortened_tenfold()
  {
    // x^3 = 1 from 0.1: the full step is 33.3. After it, and again after a
    // tenth of it, the parabola asks for less than the limit of note 6.4.
    let mut called = Vec::new();
    let solution = solve_system_with_jacobian(
      |x: &[f64]| { called.push(x[0]); vec![x[0] * x[0] * x[0] - 1.0] },
      |x| one_by_one(3.0 * x[0] * x[0]),
      &[0.1], &unit_scales(1), &settings()).unwrap();
    let step = (1.0 - 0.001) / 0.03;
    for (trial, fraction) in [(1, 1.0), (2, 0.1), (3, 0.01)]
    {
      let expected = 0.1 + fraction * step;
      assert!((called[trial] / expected - 1.0).abs() <= 1.0e-14, "{trial}");
    }
    assert!((solution.unknowns[0] - 1.0).abs() <= 2.0 * EPSILON);
  }

  /// The points where a function of one unknown is called that gives these
  /// values one after the other, and zero from then on. The start is 0 and the
  /// Jacobian -1, so the first full step is the first value.
  fn calls_for(values: &[f64]) -> Vec<f64>
  {
    let mut calls = Vec::new();
    let scripted = |x: &[f64]|
    {
      calls.push(x[0]);
      vec![values.get(calls.len() - 1).copied().unwrap_or(0.0)]
    };
    solve_system_with_jacobian(
      scripted, |_| one_by_one(-1.0), &[0.0], &unit_scales(1), &settings())
      .unwrap();
    calls
  }

  #[test]
  fn the_line_search_keeps_its_rules()
  {
    // From the value 1 the full step is 1, and the trials are the fractions
    // of it. Note 6.4: the value y after a fraction f is good enough if
    // y^2 <= 1 - 2e-4 f. Otherwise the minimum of the parabola through 1, its
    // slope -2 and y^2 comes next, but at least f / 10.
    let next = |f: f64, y: f64|
      (f * f / (y * y - 1.0 + 2.0 * f)).max(0.1 * f);
    for y in [1.0, 2.0, 3.5, 0.99992]
    {
      let first = calls_for(&[1.0, y]);
      assert_eq!(first[..2], [0.0, 1.0]);
      assert!((first[2] - next(1.0, y)).abs() <= 4.0 * EPSILON, "{y}");
      for z in [1.0, 1.5, 0.999995]
      {
        let second = calls_for(&[1.0, y, z]);
        let expected = next(first[2], z);
        assert!((second[3] - expected).abs() <= 4.0 * EPSILON, "{y} {z}");
      }
    }
    // Good enough, after the full step and after half of it: the next step
    // starts from there.
    assert_eq!(calls_for(&[1.0, 0.99988]), [0.0, 1.0, 1.0 + 0.99988]);
    assert_eq!(
      calls_for(&[1.0, 1.0, 0.99993]), [0.0, 1.0, 0.5, 0.5 + 0.99993]);
    // Not a number, or one whose square is not: half of it.
    for y in [f64::NAN, f64::INFINITY, 1.0e200]
    {
      assert_eq!(calls_for(&[1.0, y, y])[..4], [0.0, 1.0, 0.5, 0.25]);
    }
  }

  #[test]
  fn the_line_search_gives_up_at_round_off()
  {
    // A value that never falls: each trial halves the step, 2^k at first,
    // until it is eps = 2^-52 of the scale.
    for k in [0, 10]
    {
      let value = 2.0_f64.powi(k);
      match solve_system_with_jacobian(
        |_: &[f64]| vec![value], |_| one_by_one(-1.0), &[0.0], &unit_scales(1),
        &settings())
      {
        Err(NewtonError::NoDescent { estimate }) =>
          assert_eq!(estimate.evaluations, 1 + 52 + k as usize),
        other => panic!("{other:?}"),
      }
    }
  }

  #[test]
  fn a_difference_looks_ahead_and_at_an_edge_back()
  {
    // sqrt(eps) of the unknown or of its scale, whichever is larger.
    let relative = EPSILON.sqrt();
    let mut calls = Vec::new();
    for (start, size) in [(-1000.0, 1000.0), (1000.0, 1000.0), (0.5, 2.0)]
    {
      calls.clear();
      solve_system(
        |x: &[f64]| { calls.push(x[0]); vec![x[0] - 5.0] }, &[start],
        &NewtonScales::new(vec![2.0], vec![1.0]).unwrap(), &settings())
        .unwrap();
      assert_eq!(calls[1], start + relative * size);
    }
    // sqrt(2 - x) = 1 from the edge of its domain.
    calls.clear();
    let solution = solve_system(
      |x: &[f64]| { calls.push(x[0]); vec![(2.0 - x[0]).sqrt() - 1.0] },
      &[2.0], &unit_scales(1), &settings()).unwrap();
    assert_eq!(calls[1..3], [2.0 + 2.0 * relative, 2.0 - 2.0 * relative]);
    assert!((solution.unknowns[0] - 1.0).abs() <= 4.0 * EPSILON);
  }

  #[test]
  fn the_better_of_the_last_two_points_is_returned()
  {
    // A full step of 1e-9, as long as the tolerance, ends the search if the
    // better residual is no larger than that. Noise can make the residual after
    // the step the larger one.
    let settings = NewtonSettings::new(0.0, 1.0e-9, 5).unwrap();
    for (after, unknown, residual) in
      [(2.0e-9, 0.0, 1.0e-9), (5.0e-10, 1.0e-9, 5.0e-10)]
    {
      let mut values = [1.0e-9, after].into_iter();
      let solution = solve_system_with_jacobian(
        |_: &[f64]| vec![values.next().unwrap()], |_| one_by_one(-1.0),
        &[0.0], &unit_scales(1), &settings).unwrap();
      assert_eq!(solution.unknowns, [unknown]);
      assert_eq!(solution.residual_norm, residual);
    }
  }

  #[test]
  fn an_exact_root_needs_no_tolerance()
  {
    let exact = NewtonSettings::new(0.0, 0.0, 5).unwrap();
    let solution = solve_system_with_jacobian(
      |x: &[f64]| vec![x[0] - 1.0], |_| one_by_one(1.0), &[3.0],
      &unit_scales(1), &exact).unwrap();
    assert_eq!(solution.unknowns, [1.0]);
    assert_eq!((solution.iterations, solution.evaluations), (1, 2));
  }

  #[test]
  fn an_unknown_may_start_at_zero()
  {
    // The increment of the difference quotient then comes from the scale.
    // cos x = x at 0.739085..., where the residual changes sign.
    let solution = solve_system(
      |x: &[f64]| vec![x[0].cos() - x[0]], &[0.0], &unit_scales(1),
      &settings()).unwrap();
    let x = solution.unknowns[0];
    assert!((x - 0.739_085_133_215_160_6).abs() <= 2.0 * EPSILON, "{x}");
    let residual = |x: f64| x.cos() - x;
    assert!(residual(x - 4.0 * EPSILON) > 0.0);
    assert!(residual(x + 4.0 * EPSILON) < 0.0);
  }

  #[test]
  fn a_step_out_of_the_domain_is_shortened()
  {
    // ln x = 0 from x = 10: the full step ends at 10 - 10 ln 10 < 0.
    let solution = solve_system(
      |x: &[f64]| vec![x[0].ln()], &[10.0], &unit_scales(1), &settings())
      .unwrap();
    assert!((solution.unknowns[0] - 1.0).abs() <= 2.0 * EPSILON);
    // sqrt(1 - x) = 0.5 from the edge of its domain, x = 1 - 1e-9: a forward
    // difference leaves the domain, a backward one does not.
    let solution = solve_system(
      |x: &[f64]| vec![(1.0 - x[0]).sqrt() - 0.5],
      &[1.0 - 1.0e-9], &unit_scales(1), &settings()).unwrap();
    assert!((solution.unknowns[0] - 0.75).abs() <= 4.0 * EPSILON);
  }

  #[test]
  fn a_step_beyond_the_largest_number_is_shortened()
  {
    // A table that starts flat and holds its last value, 1. From the flat part
    // the full step is 1000 times the scale, 8e40, and infinite in single
    // precision. The table is 1 there too, but infinity is not a solution.
    let table = PiecewiseLinear::new(
      vec![0.0_f32, 8.0e37, 8.5e37], vec![0.0, 1.0e-3, 1.0]).unwrap();
    let mut called = Vec::new();
    let solution = solve_system(
      |x: &[f32]| { called.push(x[0]); vec![table.value(x[0]) - 1.0] },
      &[1.0e37], &NewtonScales::new(vec![8.0e37], vec![1.0]).unwrap(),
      &NewtonSettings::to_working_precision(50)).unwrap();
    assert!(solution.unknowns[0].is_finite(), "{solution:?}");
    assert_eq!(solution.residuals, vec![0.0]);
    assert!(called.iter().all(|x| x.is_finite()), "{called:?}");
    assert_eq!(solution.evaluations, called.len());
  }

  #[test]
  fn a_change_of_units_does_not_change_the_iteration()
  {
    // Unknown and residual in units 2^20 and 2^-13 times as small. Powers of
    // two are exact, so every scaled number is the same bit for bit.
    let (x_unit, f_unit) = (2.0_f64.powi(20), 2.0_f64.powi(-13));
    let f = |x: f64, y: f64| (x * x + y * y - 4.0, x * y - 1.0);
    let start = [2.0, 0.3];
    let plain = solve_system(
      |v: &[f64]| { let (a, b) = f(v[0], v[1]); vec![a, b] },
      &start, &NewtonScales::new(vec![1.5, 1.0], vec![4.0, 1.0]).unwrap(),
      &settings()).unwrap();
    let converted = solve_system(
      |v: &[f64]|
      {
        let (a, b) = f(v[0] / x_unit, v[1]);
        vec![a, b * f_unit]
      },
      &[start[0] * x_unit, start[1]],
      &NewtonScales::new(vec![1.5 * x_unit, 1.0], vec![4.0, f_unit]).unwrap(),
      &settings()).unwrap();
    assert_eq!(converted.unknowns[0], plain.unknowns[0] * x_unit);
    assert_eq!(converted.unknowns[1], plain.unknowns[1]);
    assert_eq!(converted.evaluations, plain.evaluations);
    assert_eq!(converted.step_norm, plain.step_norm);
    // x^2 + y^2 = 4 and x y = 1 give (x + y)^2 = 6 and (x - y)^2 = 2.
    let x = (6.0_f64.sqrt() + 2.0_f64.sqrt()) / 2.0;
    let y = (6.0_f64.sqrt() - 2.0_f64.sqrt()) / 2.0;
    assert!((plain.unknowns[0] - x).abs() <= 4.0 * EPSILON);
    assert!((plain.unknowns[1] - y).abs() <= 4.0 * EPSILON);
  }

  #[test]
  fn the_heated_duct_agrees_with_its_closed_form()
  {
    // Humble (3.169)-(3.171), printed p. 124, with the sign of v1^2
    // corrected: hydrogen as a perfect gas in a pipe of constant area. The
    // unknowns are p2 in Pa, T2 in K and v2 in m/s.
    let gamma = 1.4;
    // J/(kg K): the CODATA value of the molar gas constant over 2.016 g/mol.
    let gas_constant = 8.314_462_618 / 2.016e-3;
    let heat_capacity = gamma * gas_constant / (gamma - 1.0);
    let (p1, t1, mach_1) = (300.0e3, 500.0, 0.2_f64);
    let v1 = mach_1 * f64::sqrt(gamma * gas_constant * t1);
    let heat = 1.5e7; // J/kg
    let mass_flux = p1 * v1 / (gas_constant * t1);
    let balance = |x: &[f64]|
    {
      let (p2, t2, v2) = (x[0], x[1], x[2]);
      vec![
        p2 * v2 / (gas_constant * t2) - mass_flux,
        p2 - p1 - mass_flux * (v1 - v2),
        heat_capacity * (t2 - t1) + 0.5 * (v2 * v2 - v1 * v1) - heat,
      ]
    };
    // The derivatives in physical units, so that the scales matter.
    let slopes = |x: &[f64]|
    {
      let (p2, t2, v2) = (x[0], x[1], x[2]);
      let flux = p2 * v2 / (gas_constant * t2);
      DenseMatrix::from_rows(&[
        [flux / p2, -flux / t2, flux / v2],
        [1.0, 0.0, mass_flux],
        [0.0, heat_capacity, v2]]).unwrap()
    };
    let start = [p1, t1, v1];
    let scales =
      NewtonScales::new(vec![p1, t1, v1], vec![mass_flux, p1, heat]).unwrap();
    let solution =
      solve_system(balance, &start, &scales, &settings()).unwrap();
    let with_slopes = solve_system_with_jacobian(
      balance, slopes, &start, &scales, &settings()).unwrap();
    assert_eq!(with_slopes.iterations, solution.iterations);

    // F(M2^2) = (1 + q / (cp T01)) F(M1^2), a quadratic for M2^2.
    let recovery = 1.0 + 0.5 * (gamma - 1.0) * mach_1 * mach_1;
    let momentum_1 = 1.0 + gamma * mach_1 * mach_1;
    let ratio = 1.0 + heat / (heat_capacity * t1 * recovery);
    let phi =
      ratio * mach_1 * mach_1 * recovery / (momentum_1 * momentum_1);
    let a = 0.5 * (gamma - 1.0) - gamma * gamma * phi;
    let b = 1.0 - 2.0 * gamma * phi;
    let m = 2.0 * phi / (b + f64::sqrt(b * b + 4.0 * a * phi));
    let t2 = ratio * t1 * recovery / (1.0 + 0.5 * (gamma - 1.0) * m);
    let expected = [
      p1 * momentum_1 / (1.0 + gamma * m),
      t2,
      f64::sqrt(m * gamma * gas_constant * t2),
    ];
    assert!(m < 1.0, "the subsonic state");
    for unknowns in [&solution.unknowns, &with_slopes.unknowns]
    {
      for (actual, expected) in unknowns.iter().zip(expected)
      {
        assert!(
          (actual / expected - 1.0).abs() <= 1.0e-13, "{actual} {expected}");
      }
    }
  }

  #[test]
  fn equations_without_a_root_end_with_an_error()
  {
    // x^2 + 1 is smallest at 0, where its slope vanishes.
    let square = |x: &[f64]| vec![x[0] * x[0] + 1.0];
    let estimate =
      match solve_system(square, &[3.0], &unit_scales(1), &settings())
      {
        Err(NewtonError::NoDescent { estimate })
          | Err(NewtonError::DidNotConverge { estimate })
          | Err(NewtonError::SingularJacobian { estimate, .. }) => estimate,
        other => panic!("{other:?}"),
      };
    assert!(estimate.residual_norm >= 1.0, "{estimate:?}");
    assert!(estimate.unknowns[0].abs() < 3.0, "{estimate:?}");
    // The slope is exactly zero at the start.
    match solve_system_with_jacobian(
      |x: &[f64]| vec![x[0] * x[0] - 1.0], |x| one_by_one(2.0 * x[0]),
      &[0.0], &unit_scales(1), &settings())
    {
      Err(NewtonError::SingularJacobian { unknown: 0, estimate }) =>
        assert_eq!(estimate.unknowns, vec![0.0]),
      other => panic!("{other:?}"),
    }
  }

  #[test]
  fn a_wrong_jacobian_is_not_reported_as_convergence()
  {
    // The sign of the slope is wrong, so the step climbs.
    let result = solve_system_with_jacobian(
      |x: &[f64]| vec![x[0] - 1.0], |_| one_by_one(-1.0),
      &[0.0], &unit_scales(1), &settings());
    assert!(matches!(result, Err(NewtonError::NoDescent { .. })), "{result:?}");
  }

  #[test]
  fn a_double_root_is_found_slowly_and_to_half_the_digits()
  {
    // Newton halves the error of x^2 = 0 in every iteration (note 6.5).
    let square = |x: &[f64]| vec![x[0] * x[0]];
    let settings = NewtonSettings::new(0.0, 1.0e-8, 50).unwrap();
    let solution =
      solve_system_with_jacobian(
        square, |x| one_by_one(2.0 * x[0]), &[1.0], &unit_scales(1), &settings)
        .unwrap();
    // The step is x/2, so the rule stops at the first x = 2^-k <= 2e-8,
    // k = 26, and the last step leaves half of that.
    assert_eq!(solution.iterations, 27);
    assert_eq!(solution.unknowns[0], 2.0_f64.powi(-27));
  }

  #[test]
  fn a_short_step_is_not_mistaken_for_a_solution()
  {
    // A trace species, ln(x / 1e-12) = 0, whose scale was given as 1. From
    // 1e-9 the full step is -6.9e-9: short on that scale, yet the residual is
    // 6.9 and the answer a thousand times too large.
    let solution = solve_system_with_jacobian(
      |x: &[f64]| vec![(x[0] / 1.0e-12).ln()], |x| one_by_one(1.0 / x[0]),
      &[1.0e-9], &unit_scales(1), &settings()).unwrap();
    assert!(
      (solution.unknowns[0] / 1.0e-12 - 1.0).abs() <= EPSILON.sqrt(),
      "{solution:?}");
    // 1/x has no root. From 1e-9 the full step is 1e-9.
    let result = solve_system_with_jacobian(
      |x: &[f64]| vec![1.0 / x[0]], |x| one_by_one(-1.0 / (x[0] * x[0])),
      &[1.0e-9], &unit_scales(1), &settings());
    assert!(
      matches!(result, Err(NewtonError::DidNotConverge { .. })), "{result:?}");
  }

  #[test]
  fn a_good_start_costs_one_evaluation()
  {
    let solution = solve_system(
      |x: &[f64]| vec![x[0] - 1.0], &[1.0], &unit_scales(1), &settings())
      .unwrap();
    assert_eq!((solution.iterations, solution.evaluations), (0, 1));
    assert_eq!(solution.step_norm, 0.0);
  }

  #[test]
  fn invalid_input_is_reported()
  {
    let none = NewtonScales::<f64>::new(vec![], vec![]);
    assert_eq!(none, Err(NewtonError::NoUnknowns));
    assert_eq!(
      NewtonScales::new(vec![1.0], vec![1.0, 2.0]),
      Err(NewtonError::SizeMismatch { expected: 1, found: 2 }));
    assert_eq!(
      NewtonScales::new(vec![1.0, 0.0], vec![1.0, 1.0]),
      Err(NewtonError::InvalidScale { index: 1, value: 0.0 }));
    assert_eq!(
      NewtonSettings::new(-1.0, 0.0, 5),
      Err(NewtonError::InvalidTolerance(-1.0)));

    let scales = unit_scales(2);
    let identity = |x: &[f64]| x.to_vec();
    assert_eq!(
      solve_system(identity, &[1.0], &scales, &settings()),
      Err(NewtonError::SizeMismatch { expected: 2, found: 1 }));
    assert_eq!(
      solve_system(|x: &[f64]| vec![x[0]], &[1.0, 2.0], &scales, &settings()),
      Err(NewtonError::SizeMismatch { expected: 2, found: 1 }));
    assert_eq!(
      solve_system(identity, &[1.0, f64::NAN], &scales, &settings()),
      Err(NewtonError::NotFiniteAtStart { index: 1 }));
    assert_eq!(
      solve_system(
        |x: &[f64]| vec![x[0], x[1].ln()], &[1.0, -2.0], &scales, &settings()),
      Err(NewtonError::NotFiniteAtStart { index: 1 }));
    assert!(matches!(
      solve_system_with_jacobian(
        identity, |_| DenseMatrix::identity(3), &[1.0, 2.0], &scales,
        &settings()),
      Err(NewtonError::SizeMismatch { expected: 2, found: 3 })));
    let mut hole = DenseMatrix::identity(2);
    hole.set(1, 0, f64::NAN);
    assert!(matches!(
      solve_system_with_jacobian(
        identity, |_| hole.clone(), &[1.0, 2.0], &scales, &settings()),
      Err(NewtonError::JacobianNotFinite { residual: 1, unknown: 0, .. })));
    // Too few iterations: the estimate comes with the error.
    match solve_system(
      |x: &[f64]| vec![x[0] * x[0] - 2.0], &[1.0], &unit_scales(1),
      &NewtonSettings::to_working_precision(2))
    {
      Err(NewtonError::DidNotConverge { estimate }) =>
      {
        assert_eq!(estimate.iterations, 2);
        assert!((estimate.unknowns[0] - 2.0_f64.sqrt()).abs() <= 1.0e-2);
      }
      other => panic!("{other:?}"),
    }
  }

  #[test]
  fn single_precision_reaches_its_own_round_off()
  {
    let scales = NewtonScales::new(vec![1.0_f32], vec![2.0]).unwrap();
    let solution = solve_system(
      |x: &[f32]| vec![x[0] * x[0] - 2.0], &[1.0], &scales,
      &NewtonSettings::to_working_precision(20)).unwrap();
    let error = (solution.unknowns[0] - 2.0_f32.sqrt()).abs();
    assert!(error <= 4.0 * f32::EPSILON, "{error:e}");
  }
}
