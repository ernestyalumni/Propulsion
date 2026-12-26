//! Cross-language golden vectors (story 16) for this directory, and the reader
//! that the golden tests of `root_finding`, `interpolation` and `quadrature`
//! share. The C++ twin writes `golden/numerics_*.tsv` with
//! `tools/emit_numerics_golden.cpp`. The tables carry the matrices they are
//! about, so both languages start from the same numbers.
//!
//! Both do the same operations `+ - * / sqrt` in the same order, and IEEE 754
//! fixes the result of each, so the two agree in every bit until one of them is
//! rearranged. The tolerances are for that day: they are error bounds of the
//! note, relative to the largest entry of a quantity, and four times larger
//! because there are two results.
//!
//! - `n kappa eps` for factors, solutions and determinants (3.3), with the
//!   condition number `kappa` in the maximum norm;
//! - `n eps lambda_max` for eigenvalues, and that over the distance to the next
//!   one for their vectors (4.7). Of a repeated value only the projector on the
//!   space of its vectors is determined.
//!
//! LAPACK (SciPy 1.18.1), which orders all of this differently, meets them.
//! A permutation and a number of sweeps have to be equal.

use std::collections::BTreeMap;
use std::ops::Range;

use super::cholesky::CholeskyFactorization;
use super::dense_matrix::DenseMatrix;
use super::lu::LuFactorization;
use super::symmetric_eigen::{
  generalized_symmetric_eigen_decomposition, symmetric_eigen_decomposition,
};

const CHOLESKY: &str = include_str!("../../../golden/numerics_cholesky.tsv");
const LU: &str = include_str!("../../../golden/numerics_lu.tsv");
const SYMMETRIC_EIGEN: &str =
  include_str!("../../../golden/numerics_symmetric_eigen.tsv");

/// The rows of a table without its comment and its header.
pub(crate) fn rows(table: &str) -> impl Iterator<Item = Vec<&str>>
{
  table.lines()
    .filter(|line| !line.starts_with('#'))
    .skip(1)
    .map(|line| line.split('\t').collect())
}

pub(crate) fn number(field: &str) -> f64
{
  field.parse().expect("a number of a golden table")
}

/// The largest difference so far, as a part of what is allowed.
#[derive(Default)]
pub(crate) struct Worst(pub(crate) f64);

impl Worst
{
  /// `allowed` is absolute, in the unit of the value.
  pub(crate) fn check(
    &mut self, computed: f64, golden: f64, allowed: f64, context: &str)
  {
    let difference = (computed - golden).abs();
    assert!(
      difference <= allowed,
      "{context}: rust {computed:e}, c++ {golden:e}, allowed {allowed:e}");
    if difference > 0.0
    {
      self.0 = self.0.max(difference / allowed);
    }
  }
}

/// What a table says about one matrix or one vibration problem.
struct Problem<'a>
{
  name: &'a str,
  quantities: BTreeMap<&'a str, Vec<(usize, usize, f64)>>,
}

impl Problem<'_>
{
  /// The entries of a quantity, which can be asked for once.
  fn take(&mut self, quantity: &str) -> Vec<(usize, usize, f64)>
  {
    self.quantities.remove(quantity)
      .unwrap_or_else(|| panic!("{} has no {quantity}", self.name))
  }

  /// Entries that are not listed are zero.
  fn take_square_matrix(&mut self, quantity: &str) -> DenseMatrix<f64>
  {
    let entries = self.take(quantity);
    let size = 1 + entries.iter().map(|&(row, _, _)| row).max().unwrap();
    let mut matrix = DenseMatrix::zeros(size, size);
    for (row, column, value) in entries
    {
      matrix.set(row, column, value);
    }
    matrix
  }

  fn take_vector(&mut self, quantity: &str) -> Vec<f64>
  {
    self.take(quantity).iter().map(|&(_, _, value)| value).collect()
  }

  fn take_number(&mut self, quantity: &str) -> f64
  {
    let values = self.take_vector(quantity);
    assert_eq!(values.len(), 1, "{} {quantity}", self.name);
    values[0]
  }

  fn assert_that_nothing_is_left(&self)
  {
    assert!(
      self.quantities.is_empty(),
      "{}: {:?}", self.name, self.quantities.keys());
  }
}

fn problems(table: &str) -> Vec<Problem<'_>>
{
  let mut problems: Vec<Problem> = Vec::new();
  for row in rows(table)
  {
    let [name, quantity, i, j, value] = row[..]
    else
    {
      panic!("a row of {} fields", row.len())
    };
    if problems.last().is_none_or(|problem| problem.name != name)
    {
      problems.push(Problem { name, quantities: BTreeMap::new() });
    }
    problems.last_mut().unwrap().quantities.entry(quantity).or_default()
      .push((i.parse().unwrap(), j.parse().unwrap(), number(value)));
  }
  problems
}

fn largest(values: &[f64]) -> f64
{
  values.iter().fold(0.0, |largest, value| value.abs().max(largest))
}

/// Compare vectors with a tolerance relative to the largest entry.
fn check_vector(
  worst: &mut Worst, computed: &[f64], golden: &[f64], relative: f64,
  context: &str)
{
  assert_eq!(computed.len(), golden.len(), "{context}");
  for (i, (&x, &y)) in computed.iter().zip(golden).enumerate()
  {
    worst.check(
      x, y, relative * largest(golden), &format!("{context} component {i}"));
  }
}

/// The same for matrices.
fn check_matrix(
  worst: &mut Worst, computed: &DenseMatrix<f64>, golden: &DenseMatrix<f64>,
  relative: f64, context: &str)
{
  let allowed = relative * golden.maximum_absolute_entry();
  for i in 0..golden.rows()
  {
    for j in 0..golden.columns()
    {
      worst.check(
        computed.get(i, j), golden.get(i, j), allowed,
        &format!("{context} entry ({i}, {j})"));
    }
  }
}

/// The right-hand side `(1, 2, ...)` of the tables.
fn counting(size: usize) -> Vec<f64>
{
  (1..=size).map(|i| i as f64).collect()
}

/// `4 n kappa eps`.
fn tolerance_of_a_solution(name: &str, size: usize) -> f64
{
  // Exact, from the inverses in rational arithmetic.
  let condition_number = match name
  {
    "three_by_three" => 6.0,
    "beam_element_mass" => 1295.0,
    "zero_first" => 4.0,
    "ties" => 7.0,
    "hilbert" => 29_070_279.0,
    _ => panic!("{name} is not a matrix of the table"),
  };
  4.0 * size as f64 * condition_number * f64::EPSILON
}

fn check_cholesky<const N: usize>(problem: &mut Problem, worst: &mut Worst)
{
  let name = problem.name;
  let given = problem.take_square_matrix("a");
  let a: [[f64; N]; N] =
    std::array::from_fn(|i| std::array::from_fn(|j| given.get(i, j)));
  let b: [f64; N] = std::array::from_fn(|i| (i + 1) as f64);
  let tolerance = tolerance_of_a_solution(name, N);

  let factorization = CholeskyFactorization::factorize(&a).unwrap();
  check_matrix(
    worst, &DenseMatrix::from_rows(factorization.lower()).unwrap(),
    &problem.take_square_matrix("lower"), tolerance, name);
  check_vector(
    worst, &factorization.solve(&b), &problem.take_vector("solution"),
    tolerance, name);
  check_vector(
    worst, &factorization.transform(&b), &problem.take_vector("transformed"),
    tolerance, name);
  // An error of a pivot is absolute in its logarithm.
  let log_determinant = problem.take_number("log_determinant");
  worst.check(
    factorization.log_determinant(), log_determinant,
    tolerance + 4.0 * f64::EPSILON * log_determinant.abs(), name);
}

#[test]
fn cholesky_agrees_with_the_cpp()
{
  let mut worst = Worst::default();
  let mut problems = problems(CHOLESKY);
  assert_eq!(problems.len(), 2);
  check_cholesky::<3>(&mut problems[0], &mut worst);
  check_cholesky::<4>(&mut problems[1], &mut worst);
  problems.iter().for_each(Problem::assert_that_nothing_is_left);
  assert_eq!(rows(CHOLESKY).count(), 57);
  println!("cholesky: 57 rows, {} of the tolerance used", worst.0);
}

#[test]
fn lu_agrees_with_the_cpp()
{
  let mut worst = Worst::default();
  let mut problems = problems(LU);
  assert_eq!(problems.len(), 5);
  for problem in &mut problems
  {
    let name = problem.name;
    let a = problem.take_square_matrix("a");
    let tolerance = tolerance_of_a_solution(name, a.rows());

    let factorization = LuFactorization::factorize(&a).unwrap();
    let permutation: Vec<f64> =
      factorization.permutation().iter().map(|&row| row as f64).collect();
    assert_eq!(permutation, problem.take_vector("permutation"), "{name}");
    check_matrix(
      &mut worst, &factorization.lower(),
      &problem.take_square_matrix("lower"), tolerance, name);
    check_matrix(
      &mut worst, &factorization.upper(),
      &problem.take_square_matrix("upper"), tolerance, name);
    check_vector(
      &mut worst, &factorization.solve(&counting(a.rows())),
      &problem.take_vector("solution"), tolerance, name);
    check_vector(
      &mut worst, &[factorization.determinant()],
      &problem.take_vector("determinant"), tolerance, name);
    problem.assert_that_nothing_is_left();
  }
  assert_eq!(rows(LU).count(), 204);
  println!("lu: 204 rows, {} of the tolerance used", worst.0);
}

/// Runs of ascending values that are equal up to `sqrt(eps)` of the largest.
fn clusters(values: &[f64]) -> Vec<Range<usize>>
{
  let distinct = f64::EPSILON.sqrt() * largest(values);
  let mut clusters = Vec::new();
  let mut start = 0;
  for end in 1..=values.len()
  {
    if end == values.len() || values[end] - values[end - 1] > distinct
    {
      clusters.push(start..end);
      start = end;
    }
  }
  clusters
}

/// `sum phi phi^T` over the modes of a cluster.
fn projector(vectors: &DenseMatrix<f64>, modes: &Range<usize>)
  -> DenseMatrix<f64>
{
  let mut sum = DenseMatrix::zeros(vectors.rows(), vectors.rows());
  for mode in modes.clone()
  {
    let shape = vectors.column(mode);
    for i in 0..shape.len()
    {
      for j in 0..shape.len()
      {
        sum.add_to(i, j, shape[i] * shape[j]);
      }
    }
  }
  sum
}

#[test]
fn symmetric_eigen_agrees_with_the_cpp()
{
  let mut worst = Worst::default();
  let mut problems = problems(SYMMETRIC_EIGEN);
  assert_eq!(problems.len(), 8);
  let mut repeated = 0;
  for problem in &mut problems
  {
    let name = problem.name;
    let stiffness = problem.take_square_matrix("stiffness");
    let modes = if problem.quantities.contains_key("mass")
    {
      let mass = problem.take_square_matrix("mass");
      generalized_symmetric_eigen_decomposition(&stiffness, &mass).unwrap()
    }
    else
    {
      symmetric_eigen_decomposition(&stiffness).unwrap()
    };
    let values = problem.take_vector("value");
    let vectors = problem.take_square_matrix("vector");
    assert_eq!(modes.sweeps as f64, problem.take_number("sweeps"), "{name}");
    problem.assert_that_nothing_is_left();

    let tolerance = 4.0 * values.len() as f64 * f64::EPSILON;
    check_vector(&mut worst, &modes.values, &values, tolerance, name);
    for cluster in clusters(&values)
    {
      let below = if cluster.start == 0 { f64::INFINITY }
        else { values[cluster.start] - values[cluster.start - 1] };
      let above = if cluster.end == values.len() { f64::INFINITY }
        else { values[cluster.end] - values[cluster.end - 1] };
      let of_the_vectors = tolerance * largest(&values) / below.min(above);
      let context = format!("{name}, modes {cluster:?}");
      if cluster.len() == 1
      {
        check_vector(
          &mut worst, &modes.vectors.column(cluster.start),
          &vectors.column(cluster.start), of_the_vectors, &context);
      }
      else
      {
        repeated += 1;
        check_matrix(
          &mut worst, &projector(&modes.vectors, &cluster),
          &projector(&vectors, &cluster), 2.0 * of_the_vectors, &context);
      }
    }
  }
  // The two rigid-body modes of either beam, and the matrix with 1, 1, 4.
  assert_eq!(repeated, 3);
  assert_eq!(rows(SYMMETRIC_EIGEN).count(), 935);
  println!("symmetric_eigen: 935 rows, {} of the tolerance used", worst.0);
}
