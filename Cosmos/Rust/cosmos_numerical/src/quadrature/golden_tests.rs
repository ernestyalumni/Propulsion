//! Cross-language golden vectors (story 16). The C++ twin writes
//! `golden/numerics_{gauss_legendre,integral}.tsv` with
//! `tools/emit_numerics_golden.cpp`.
//!
//! The only library function in a rule is the cosine of the first guess, and
//! Newton's method forgets it: errors of up to two units in its last place
//! moved nodes and weights by at most `eps / 2`. Each is good to about `eps`
//! (note 8.3), checked in 50-digit arithmetic. `4 eps` is allowed, and for an
//! integral as much of the sum of its terms' magnitudes.

use crate::linear_algebra::golden_tests::{number, rows, Worst};

use super::gauss_legendre::{integrate, GaussLegendreRule};

const GAUSS_LEGENDRE: &str =
  include_str!("../../../golden/numerics_gauss_legendre.tsv");
const INTEGRAL: &str = include_str!("../../../golden/numerics_integral.tsv");

#[test]
fn rules_agree_with_the_cpp()
{
  let allowed = 4.0 * f64::EPSILON;
  let mut worst = Worst::default();
  let rows: Vec<Vec<&str>> = rows(GAUSS_LEGENDRE).collect();
  let mut counts = Vec::new();
  for golden in rows.chunk_by(|row, next| row[0] == next[0])
  {
    let count: usize = golden[0][0].parse().unwrap();
    let rule: GaussLegendreRule<f64> = GaussLegendreRule::new(count).unwrap();
    assert_eq!(golden.len(), count);
    for (k, row) in golden.iter().enumerate()
    {
      let context = format!("n = {count}, k = {k}");
      assert_eq!(k.to_string(), row[1]);
      worst.check(rule.nodes()[k], number(row[2]), allowed, &context);
      worst.check(rule.weights()[k], number(row[3]), allowed, &context);
    }
    counts.push(count);
  }
  assert_eq!(counts, [1, 2, 3, 5, 16, 33, 64]);
  assert_eq!(rows.len(), 124);
  println!("gauss_legendre: 124 rows, {} of the tolerance used", worst.0);
}

#[test]
fn integrals_agree_with_the_cpp()
{
  let mut worst = Worst::default();
  for row in rows(INTEGRAL)
  {
    let f: fn(f64) -> f64 = match row[0]
    {
      "cubic" => |x| x * x * x - x,
      "reciprocal" => |x| 1.0 / x,
      "exponential" => f64::exp,
      name => panic!("{name} is not an integrand of the table"),
    };
    let (lower, upper) = (number(row[1]), number(row[2]));
    let count = row[3].parse().unwrap();
    let magnitude = integrate(|x| f(x).abs(), lower, upper, count).unwrap();
    worst.check(
      integrate(f, lower, upper, count).unwrap(), number(row[4]),
      4.0 * f64::EPSILON * magnitude.abs(), row[0]);
  }
  assert_eq!(rows(INTEGRAL).count(), 4);
  println!("integral: 4 rows, {} of the tolerance used", worst.0);
}
