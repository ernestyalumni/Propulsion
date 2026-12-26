//! Exact lateral vibration of a beam in uniform pieces, by transfer matrices:
//! the note's equation (16). For the tests. It shares nothing with the finite
//! elements but the differential equation.

use cosmos_numerical::root_finding::bracketed::brent_root;

type Matrix4 = [[f64; 4]; 4];

/// What the state `(v, psi, M, Q)` passes on its way to the nose.
#[derive(Clone, Copy, Debug)]
pub enum Piece
{
  /// Length (m), `EI`, compliance in shear `1/(kappa G A)`, mass and rotary
  /// inertia per length.
  Uniform
  {
    length: f64,
    bending_stiffness: f64,
    shear_compliance: f64,
    mass_per_length: f64,
    rotary_inertia_per_length: f64,
  },
  Point { mass: f64, inertia: f64 },
}

fn identity() -> Matrix4
{
  core::array::from_fn(|i| {
    core::array::from_fn(|j| f64::from(u8::from(i == j)))
  })
}

fn product(a: &Matrix4, b: &Matrix4) -> Matrix4
{
  core::array::from_fn(|i| {
    core::array::from_fn(|j| (0..4).map(|k| a[i][k] * b[k][j]).sum())
  })
}

/// `exp(a)`: the Taylor series of `a / 2^6`, squared six times. Units scale
/// rows against columns and leave the convergence alone: what counts is the
/// wave number times the length of the piece, here below 64.
fn exponential(a: &Matrix4) -> Matrix4
{
  let small = a.map(|row| row.map(|x| x / 64.0));
  let mut sum = identity();
  let mut term = identity();
  for n in 1..=24
  {
    term = product(&term, &small).map(|row| row.map(|x| x / f64::from(n)));
    for i in 0..4
    {
      for j in 0..4
      {
        sum[i][j] += term[i][j];
      }
    }
  }
  for _ in 0..6
  {
    sum = product(&sum, &sum);
  }
  sum
}

fn transfer(piece: &Piece, omega: f64) -> Matrix4
{
  let square = omega * omega;
  match *piece
  {
    Piece::Uniform {
      length,
      bending_stiffness,
      shear_compliance,
      mass_per_length,
      rotary_inertia_per_length,
    } => exponential(&[
      [0.0, length, 0.0, length * shear_compliance],
      [0.0, 0.0, length / bending_stiffness, 0.0],
      [0.0, -length * square * rotary_inertia_per_length, 0.0, -length],
      [-length * square * mass_per_length, 0.0, 0.0, 0.0],
    ]),
    Piece::Point { mass, inertia } =>
    {
      let mut matrix = identity();
      matrix[2][1] = -square * inertia;
      matrix[3][0] = -square * mass;
      matrix
    }
  }
}

fn total(pieces: &[Piece], omega: f64) -> Matrix4
{
  pieces.iter().fold(identity(), |matrix, piece| {
    product(&transfer(piece, omega), &matrix)
  })
}

/// Zero at the frequencies (rad/s) of a beam with both ends free: no moment and
/// no shear force at the nose for some displacement and rotation at the tail.
pub fn free_free(pieces: &[Piece], omega: f64) -> f64
{
  let t = total(pieces, omega);
  t[2][0] * t[3][1] - t[2][1] * t[3][0]
}

/// The same for a beam that is clamped at the tail.
pub fn clamped_free(pieces: &[Piece], omega: f64) -> f64
{
  let t = total(pieces, omega);
  t[2][2] * t[3][3] - t[2][3] * t[3][2]
}

/// The exact frequency just below `estimate`, which Rayleigh-Ritz has bounded
/// from above. `width` is the relative width of the search.
pub fn frequency_below(
  condition: fn(&[Piece], f64) -> f64,
  pieces: &[Piece],
  estimate: f64,
  width: f64) -> f64
{
  brent_root(
    |omega| condition(pieces, omega),
    estimate * (1.0 - width),
    estimate * (1.0 + 1.0e-9),
    1.0e-13 * estimate,
    200)
    .expect("an exact frequency lies just below the estimate")
}
