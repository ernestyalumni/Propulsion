//! Golden vectors from the C++ twin (story 16), emitted by
//! `tools/emit_guidance_golden.cpp`. Never regenerate the table to make a
//! comparison pass.

use super::attitude_reference::{
  attitude_from_nose, attitude_from_wind_angles, bank_angle,
};

const ATTITUDE_REFERENCE: &str =
  include_str!("../../../golden/guidance_attitude_reference.tsv");

/// Both languages perform the same operations in the same order, so what is left
/// is the last digit or two of sine, cosine and arctangent from two math
/// libraries, on numbers of order one.
const TOLERANCE: f64 = 4.0e-15;

#[test]
fn the_attitudes_match_the_reference()
{
  let mut rows = 0;
  for line in ATTITUDE_REFERENCE.lines().skip(2)
  {
    let cells: Vec<&str> = line.split('\t').collect();
    let x: Vec<f64> = cells[1..].iter().map(|s| s.parse().unwrap()).collect();
    let (a, b) = ([x[0], x[1], x[2]], [x[3], x[4], x[5]]);
    let q = match cells[0]
    {
      "nose" => attitude_from_nose(&a, &b),
      "wind" => attitude_from_wind_angles(&a, &b, x[6], x[7]),
      other => panic!("unknown function {other}"),
    };
    for i in 0..4
    {
      assert!((q[i] - x[8 + i]).abs() <= TOLERANCE, "{line}: {q:?}");
    }
    assert!((bank_angle(&q, &a, &b) - x[12]).abs() <= TOLERANCE, "{line}");
    rows += 1;
  }
  assert_eq!(rows, 195);
}
