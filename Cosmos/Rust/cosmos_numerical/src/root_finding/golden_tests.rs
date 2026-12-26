//! Cross-language golden vectors (story 16). The C++ twin writes
//! `golden/numerics_{brent,newton,failure}.tsv` with
//! `tools/emit_numerics_golden.cpp`.
//!
//! The numbers of iterations and of calls have to be equal, so both languages
//! take the same path. The path does not hang on the last digits of a library
//! function: errors of up to two units in the last place on each of them, 300
//! times over, changed no count of these tables. They moved
//!
//! - a root of Brent's method by up to 4e-12, for a tolerance of 1e-8. A
//!   hundredth of the tolerance is allowed, and `8 eps |x|` where it is zero,
//!   because either root is good to `4 eps |x|`;
//! - a solution of Newton's method by up to 3e-16 of its value. Writing the
//!   balances of the duct in three other orders moved it by up to 4e-16. 1e-14
//!   is allowed, of the value or of its scale, whichever is larger.
//!
//! The estimates in the table of failures are iterates on the way, or the place
//! of a minimum. Both are known to `sqrt(eps)`; four times that is allowed.

use crate::interpolation::piecewise_linear::PiecewiseLinear;
use crate::linear_algebra::cholesky::CholeskyFactorization;
use crate::linear_algebra::dense_matrix::DenseMatrix;
use crate::linear_algebra::golden_tests::{number, rows, Worst};
use crate::linear_algebra::lu::{LuError, LuFactorization};
use crate::linear_algebra::symmetric_eigen::{
  generalized_symmetric_eigen_decomposition, SymmetricEigenError,
};

use super::bracketed::{brent_root, BracketedRootError};
use super::newton_system::{
  solve_system, solve_system_with_jacobian, NewtonError, NewtonScales,
  NewtonSettings, NewtonSolution,
};

const BRENT: &str = include_str!("../../../golden/numerics_brent.tsv");
const NEWTON: &str = include_str!("../../../golden/numerics_newton.tsv");
const FAILURE: &str = include_str!("../../../golden/numerics_failure.tsv");

fn ninth_power(x: f64) -> f64
{
  let cube = x * x * x;
  cube * cube * cube
}

/// Levels off like the arctangent, with correctly rounded operations only.
fn saturating(x: f64) -> f64
{
  x / (1.0 + x * x).sqrt()
}

#[test]
fn brent_agrees_with_the_cpp()
{
  let mut worst = Worst::default();
  for row in rows(BRENT)
  {
    let f: fn(f64) -> f64 = match row[0]
    {
      "cube_root" => |x| x * x * x - 2.0,
      "cosine" => f64::cos,
      "exponential" => |x| (x - 1.0).exp() - 1.0,
      "cubic" => |x| (x + 3.0) * (x - 1.0) * (x - 1.0),
      "ninth_power" => ninth_power,
      "sigmoid" => |x| (1.0e6 * (x - 0.3)).tanh() + 0.9,
      "flat" => |x| if x == 0.0 { 0.0 } else { x * (-1.0 / (x * x)).exp() },
      "uneven_table" => |x| PiecewiseLinear::new(
        vec![0.0, 6.0, 9.0, 15.0, 21.0],
        vec![-0.1, -60.0, 0.008, 3.0, 0.03]).unwrap().value(x),
      "coarse_table" => |x| PiecewiseLinear::new(
        vec![-3.0, -2.0, 1.0, 8.0],
        vec![-1000.0, -4.0, 1.0, 1000.0]).unwrap().value(x),
      "flat_table" => |x| PiecewiseLinear::new(
        vec![-5.0, 4.0, 7.0, 14.0, 15.0],
        vec![-4.0, -2.0, 0.001, 0.001, 4.0]).unwrap().value(x),
      name => panic!("{name} is not a function of the table"),
    };
    let (lower, upper) = (number(row[1]), number(row[2]));
    let (tolerance, golden) = (number(row[3]), number(row[4]));
    let context = format!("{} to {tolerance:e}", row[0]);

    let mut evaluations = 0;
    let counted = |x| { evaluations += 1; f(x) };
    let root = brent_root(counted, lower, upper, tolerance, 500).unwrap();
    assert_eq!(evaluations.to_string(), row[5], "{context}");
    let allowed = 0.01 * tolerance + 8.0 * f64::EPSILON * golden.abs();
    worst.check(root, golden, allowed, &context);
  }
  assert_eq!(rows(BRENT).count(), 14);
  println!("brent: 14 rows, {} of the tolerance used", worst.0);
}

#[test]
fn newton_agrees_with_the_cpp()
{
  let mut worst = Worst::default();
  let rows: Vec<Vec<&str>> = rows(NEWTON).collect();
  for case in rows.chunk_by(|row, next| row[0] == next[0])
  {
    let column =
      |k: usize| case.iter().map(|row| number(row[k])).collect::<Vec<f64>>();
    let name = case[0][1];
    let (start, golden) = (column(2), column(5));
    let (unknown_scales, residual_scales) = (column(3), column(4));
    let balance = |x: &[f64]| match name
    {
      "square_root" => vec![x[0] * x[0] - 2.0],
      "arctangent" => vec![x[0].atan()],
      "saturating" => vec![saturating(x[0])],
      "cube_root" => vec![x[0] * x[0] * x[0] - 1.0],
      "logarithm" => vec![x[0].ln()],
      "cosine" => vec![x[0].cos() - x[0]],
      "heated_duct" =>
      {
        // The inlet state is the start; its flux and the heat are scales.
        let (p_1, t_1, v_1) = (start[0], start[1], start[2]);
        let (mass_flux, heat) = (residual_scales[0], residual_scales[2]);
        let gas_constant = 8.314_462_618 / 2.016e-3;
        let heat_capacity = 1.4 * gas_constant / (1.4 - 1.0);
        let (p_2, t_2, v_2) = (x[0], x[1], x[2]);
        vec![
          p_2 * v_2 / (gas_constant * t_2) - mass_flux,
          p_2 - p_1 - mass_flux * (v_1 - v_2),
          heat_capacity * (t_2 - t_1) + 0.5 * (v_2 * v_2 - v_1 * v_1) - heat,
        ]
      }
      _ => panic!("{name} is not a problem of the table"),
    };

    let scales =
      NewtonScales::new(unknown_scales.clone(), residual_scales.clone())
        .unwrap();
    let solution = solve_system(
      balance, &start, &scales, &NewtonSettings::to_working_precision(60))
      .unwrap();
    for (j, row) in case.iter().enumerate()
    {
      let context = format!("{name} from {}, unknown {j}", start[j]);
      assert_eq!(solution.iterations.to_string(), row[6], "{context}");
      assert_eq!(solution.evaluations.to_string(), row[7], "{context}");
      worst.check(
        solution.unknowns[j], golden[j],
        1.0e-14 * golden[j].abs().max(unknown_scales[j]), &context);
    }
  }
  assert_eq!(rows.len(), 11);
  println!("newton: 11 rows, {} of the tolerance used", worst.0);
}

/// The kind of an error and its fields, in the words of the table.
type Failure = (&'static str, Vec<(&'static str, f64)>);

fn of_brent(error: BracketedRootError<f64>) -> Failure
{
  match error
  {
    BracketedRootError::NotBracketed { value_at_lower, value_at_upper } => (
      "not_bracketed",
      vec![
        ("value_at_lower", value_at_lower),
        ("value_at_upper", value_at_upper),
      ]),
    BracketedRootError::NotANumber { abscissa } =>
      ("not_a_number", vec![("abscissa", abscissa)]),
    BracketedRootError::DidNotConverge { estimate } =>
      ("did_not_converge", vec![("estimate", estimate)]),
    error => panic!("{error:?} is not in the table"),
  }
}

fn of_newton(error: NewtonError<f64>) -> Failure
{
  let with_estimate =
    |mut fields: Vec<(&'static str, f64)>, best: NewtonSolution<f64>|
  {
    fields.push(("estimate", best.unknowns[0]));
    fields.push(("iterations", best.iterations as f64));
    fields.push(("evaluations", best.evaluations as f64));
    fields
  };
  match error
  {
    NewtonError::NotFiniteAtStart { index } =>
      ("not_finite_at_start", vec![("index", index as f64)]),
    NewtonError::JacobianNotFinite { residual, unknown, estimate } => (
      "jacobian_not_finite",
      with_estimate(
        vec![("residual", residual as f64), ("unknown", unknown as f64)],
        estimate)),
    NewtonError::SingularJacobian { unknown, estimate } => (
      "singular_jacobian",
      with_estimate(vec![("unknown", unknown as f64)], estimate)),
    NewtonError::NoDescent { estimate } =>
      ("no_descent", with_estimate(vec![], estimate)),
    NewtonError::DidNotConverge { estimate } =>
      ("did_not_converge", with_estimate(vec![], estimate)),
    error => panic!("{error:?} is not in the table"),
  }
}

fn failure_of(problem: &str) -> Failure
{
  let working_precision = NewtonSettings::to_working_precision(60);
  let unit_scales =
    |size: usize| NewtonScales::new(vec![1.0; size], vec![1.0; size]).unwrap();
  let logarithm_of_second = |x: &[f64]| vec![x[0], x[1].ln()];
  match problem
  {
    "dependent_rows" =>
    {
      let a = DenseMatrix::from_rows(&[[1.0, 2.0], [2.0, 4.0]]).unwrap();
      match LuFactorization::factorize(&a)
      {
        Err(LuError::Singular { pivot_index }) =>
          ("singular", vec![("pivot_index", pivot_index as f64)]),
        other => panic!("{other:?}"),
      }
    }
    "indefinite_matrix" =>
    {
      let pivot = CholeskyFactorization::factorize(&[[1.0, 2.0], [2.0, 1.0]])
        .unwrap_err();
      (
        "not_positive_definite",
        vec![
          ("pivot_index", pivot.pivot_index as f64),
          ("pivot_value", pivot.pivot_value),
        ])
    }
    "indefinite_mass" =>
    {
      let mass = DenseMatrix::from_rows(
        &[[1.0, 0.0, 0.0], [0.0, 1.0, 2.0], [0.0, 2.0, 1.0]]).unwrap();
      match generalized_symmetric_eigen_decomposition(
        &DenseMatrix::identity(3), &mass)
      {
        Err(SymmetricEigenError::MassNotPositiveDefinite(pivot)) => (
          "mass_not_positive_definite",
          vec![
            ("pivot_index", pivot.pivot_index as f64),
            ("pivot_value", pivot.pivot_value),
          ]),
        other => panic!("{other:?}"),
      }
    }
    "no_change_of_sign" => of_brent(
      brent_root(|x| x * x + 1.0, -1.0, 2.0, 1.0e-8, 100).unwrap_err()),
    "a_gap" => of_brent(
      brent_root(
        |x: f64|
          ((x - 1.0) * (x - 2.0)).sqrt() * if x < 1.0 { -1.0 } else { 1.0 },
        0.0, 4.0, 1.0e-8, 100).unwrap_err()),
    "five_steps" =>
      of_brent(brent_root(ninth_power, -1.0, 4.0, 1.0e-8, 5).unwrap_err()),
    "start_is_not_a_number" => of_newton(
      solve_system(
        logarithm_of_second, &[1.0, f64::NAN], &unit_scales(2),
        &working_precision).unwrap_err()),
    "start_outside_the_domain" => of_newton(
      solve_system(
        logarithm_of_second, &[1.0, -1.0], &unit_scales(2),
        &working_precision).unwrap_err()),
    "infinite_derivative" => of_newton(
      solve_system_with_jacobian(
        logarithm_of_second,
        |_| DenseMatrix::from_rows(&[[1.0, 0.0], [0.0, f64::INFINITY]])
          .unwrap(),
        &[1.0, 2.0], &unit_scales(2), &working_precision).unwrap_err()),
    "contradicting_equations" => of_newton(
      solve_system(
        |x: &[f64]| vec![x[0] + x[1] - 1.0, 2.0 * x[0] + 2.0 * x[1] - 3.0],
        &[0.0, 0.0], &unit_scales(2), &working_precision).unwrap_err()),
    "parabola_without_a_root" => of_newton(
      solve_system(
        |x: &[f64]| vec![x[0] * x[0] + 1.0], &[3.0], &unit_scales(1),
        &working_precision).unwrap_err()),
    "kink_without_a_root" => of_newton(
      solve_system(
        |x: &[f64]| vec![x[0].abs() + 1.0], &[3.0], &unit_scales(1),
        &working_precision).unwrap_err()),
    "two_iterations" => of_newton(
      solve_system(
        |x: &[f64]| vec![saturating(x[0])], &[10.0], &unit_scales(1),
        &NewtonSettings::to_working_precision(2)).unwrap_err()),
    _ => panic!("{problem} is not a problem of the table"),
  }
}

/// Both languages refuse the same input for the same reason, at the same place
/// and after the same number of steps.
#[test]
fn failures_agree_with_the_cpp()
{
  let mut worst = Worst::default();
  let rows: Vec<Vec<&str>> = rows(FAILURE).collect();
  let mut problems = 0;
  for golden in rows.chunk_by(|row, next| row[0] == next[0])
  {
    let problem = golden[0][0];
    let (kind, fields) = failure_of(problem);
    assert_eq!(fields.len(), golden.len(), "{problem}");
    for ((field, value), row) in fields.into_iter().zip(golden)
    {
      assert_eq!([kind, field], row[1..3], "{problem}");
      let context = format!("{problem}, {field}");
      match field
      {
        "value_at_lower" | "value_at_upper" | "pivot_value" | "abscissa"
          | "estimate" =>
          worst.check(
            value, number(row[3]), 4.0 * f64::EPSILON.sqrt(), &context),
        _ => assert_eq!(value, number(row[3]), "{context}"),
      }
    }
    problems += 1;
  }
  assert_eq!((problems, rows.len()), (13, 29));
  println!("failure: 29 rows, {} of the tolerance used", worst.0);
}
