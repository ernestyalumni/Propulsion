//! Random numbers that are functions of the place where they are used.
//!
//! A counter-based generator has no state. The numbers of a draw follow from
//! its seed, trajectory, step and channel, so a CPU and a GPU agree on them
//! whatever the order in which they work.
//! Derivation: `documents/derivations/WindAndFlightCondition.md`, section 2.
//! C++ twin, host and device: `Numerical/Random/Philox.h`.

pub mod philox;

use crate::field::RealField;
use philox::philox_4x32_10;

/// The width of one of the 2^32 equal cells of (0, 1).
const CELL_WIDTH: f64 = 1.0 / 4_294_967_296.0;

/// The centre of the cell that a random word selects among 2^32 equal cells of
/// (0, 1). Never 0. In single precision it can round to 1.
pub fn uniform_from_word<T: RealField>(word: u32) -> T
{
  T::from_f64((f64::from(word) + 0.5) * CELL_WIDTH)
}

/// Two independent standard normal numbers from two independent uniform ones in
/// (0, 1], after Box and Muller: a radius and an angle.
pub fn standard_normal_pair<T: RealField>(first: T, second: T) -> [T; 2]
{
  let radius = (T::from_f64(-2.0) * first.natural_logarithm()).square_root();
  let angle = T::from_f64(2.0) * T::pi() * second;
  [radius * angle.cosine(), radius * angle.sine()]
}

/// The random numbers of one use in one trajectory of one campaign.
///
/// Give each use its own channel. Two draws that differ in trajectory, channel,
/// step or block never have the same four words under one seed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RandomStream
{
  /// The key of the generator: one number for a whole campaign.
  pub seed: u64,
  pub trajectory: u32,
  /// Which use: turbulence, engine dispersions, a sensor.
  pub channel: u32,
}

impl RandomStream
{
  /// Four random words. `block` counts further groups of four within one step.
  pub fn words(&self, step: u32, block: u32) -> [u32; 4]
  {
    philox_4x32_10(
      [block, self.channel, step, self.trajectory],
      [self.seed as u32, (self.seed >> 32) as u32])
  }

  /// Four independent numbers, uniform in (0, 1).
  pub fn uniforms<T: RealField>(&self, step: u32, block: u32) -> [T; 4]
  {
    self.words(step, block).map(uniform_from_word)
  }

  /// Four independent standard normal numbers, none beyond 6.77 in size.
  pub fn standard_normals<T: RealField>(&self, step: u32, block: u32) -> [T; 4]
  {
    let u = self.uniforms(step, block);
    let [first, second] = standard_normal_pair(u[0], u[1]);
    let [third, fourth] = standard_normal_pair(u[2], u[3]);
    [first, second, third, fourth]
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  const STREAM: RandomStream =
    RandomStream { seed: 0x0123_4567_89AB_CDEF, trajectory: 7, channel: 3 };

  /// How many standard errors a sampled statistic may be off. A sound generator
  /// exceeds it once in 15 787 checks. The seeds are fixed, so a check that
  /// passes once passes always.
  const STANDARD_ERRORS: f64 = 4.0;

  /// Normal numbers of many draws along one of the counter's axes.
  fn normals_along(count: u32, draw: impl Fn(u32) -> [f64; 4]) -> Vec<[f64; 4]>
  {
    (0..count).map(draw).collect()
  }

  #[test]
  fn one_draw_agrees_with_a_separate_implementation()
  {
    // Philox, the layout of its counter and Box-Muller in Python 3, NumPy;
    // table in section 11 of the note.
    assert_eq!(STREAM.words(11, 0),
      [0xFCA5_F771, 0x1C08_5E36, 0x7BA0_0836, 0x39F3_D969]);
    assert_eq!(STREAM.words(11, 1),
      [0xEA87_96E4, 0x68C9_179C, 0x2D8F_A515, 0x4B4E_9595]);
    assert_eq!(STREAM.uniforms::<f64>(11, 0), [
      0.9869074489688501, 0.10950268583837897, 0.4829106457764283,
      0.22637709451373667]);
    let expected = [
      [0.12541678011823182, 0.10309538902802731, 0.17843304623299722,
        1.193318452754647],
      [-0.35243660562027307, 0.22578600982671787, -0.5090355586850801,
        1.7869327255165413],
    ];
    for block in 0..2
    {
      let found = STREAM.standard_normals::<f64>(11, block);
      for (a, b) in found.iter().zip(expected[block as usize])
      {
        assert!((a - b).abs() < 1.0e-14, "{a} {b}");
      }
    }
  }

  #[test]
  fn both_halves_of_the_seed_and_every_word_of_the_counter_matter()
  {
    let reference = STREAM.words(11, 0);
    let others = [
      RandomStream { seed: STREAM.seed ^ 1, ..STREAM }.words(11, 0),
      RandomStream { seed: STREAM.seed ^ (1 << 32), ..STREAM }.words(11, 0),
      RandomStream { trajectory: 3, ..STREAM }.words(11, 0),
      RandomStream { channel: 7, ..STREAM }.words(11, 0),
      RandomStream { channel: 7, trajectory: 3, ..STREAM }.words(11, 0),
      STREAM.words(12, 0),
      STREAM.words(0, 11),
    ];
    for words in others
    {
      assert_ne!(words, reference);
    }
  }

  #[test]
  fn the_uniform_numbers_are_centres_of_cells()
  {
    assert_eq!(uniform_from_word::<f64>(0), 2.0_f64.powi(-33));
    assert_eq!(uniform_from_word::<f64>(u32::MAX), 1.0 - 2.0_f64.powi(-33));
    assert_eq!(uniform_from_word::<f64>(1 << 31), 0.5 + 2.0_f64.powi(-33));
    assert_eq!(
      uniform_from_word::<f64>(12) - uniform_from_word::<f64>(11),
      2.0_f64.powi(-32));
    assert!(uniform_from_word::<f32>(0) > 0.0);
    assert_eq!(uniform_from_word::<f32>(u32::MAX), 1.0);
  }

  #[test]
  fn the_extreme_uniform_numbers_give_finite_normal_numbers()
  {
    let limit = (66.0 * 2.0_f64.ln()).sqrt();
    let [largest, _] = standard_normal_pair(uniform_from_word::<f64>(0), 1.0);
    assert!((largest - limit).abs() < 1.0e-14 && limit < 6.77);
    for word in [0, 1 << 31, u32::MAX]
    {
      let single =
        standard_normal_pair(uniform_from_word::<f32>(0),
          uniform_from_word::<f32>(word));
      assert!(single.iter().all(|x| x.is_finite() && x.abs() < 6.77));
    }
    // A single-precision uniform number may be 1.
    assert_eq!(standard_normal_pair(1.0_f32, 0.3), [0.0, 0.0]);
  }

  #[test]
  fn the_normal_pair_has_its_radius_and_its_angle()
  {
    let [x, y] = standard_normal_pair(0.3_f64, 0.1);
    assert!((0.5 * (x * x + y * y) + 0.3_f64.ln()).abs() < 1.0e-15);
    assert!((y.atan2(x) - 0.2 * core::f64::consts::PI).abs() < 1.0e-15);
  }

  #[test]
  fn the_normal_numbers_have_the_moments_and_tails_of_the_normal_law()
  {
    let draws = normals_along(16_384, |step| STREAM.standard_normals(step, 0));
    let sample: Vec<f64> = draws.iter().flatten().copied().collect();
    let n = sample.len() as f64;
    let moment = |power: i32|
      sample.iter().map(|x| x.powi(power)).sum::<f64>() / n;
    // Mean of x^k and variance of x^k of the normal law, k = 1 to 4.
    for (power, mean, variance) in
      [(1, 0.0, 1.0), (2, 1.0, 2.0), (3, 0.0, 15.0), (4, 3.0, 96.0)]
    {
      let standard_error = f64::sqrt(variance / n);
      let found = moment(power);
      assert!((found - mean).abs() < STANDARD_ERRORS * standard_error,
        "moment {power}: {found}");
    }
    // Two-sided tails: SciPy norm.isf(p / 2).
    for (threshold, p) in
      [(0.6744897501960817, 0.5), (1.959963984540054, 0.05),
        (2.5758293035489004, 0.01), (3.2905267314919255, 0.001)]
    {
      let beyond =
        sample.iter().filter(|x| x.abs() > threshold).count() as f64 / n;
      let standard_error = f64::sqrt(p * (1.0 - p) / n);
      assert!((beyond - p).abs() < STANDARD_ERRORS * standard_error,
        "beyond {threshold}: {beyond}");
    }
  }

  #[test]
  fn neighbouring_draws_are_uncorrelated()
  {
    let count = 20_000;
    let at = |step, block, channel, trajectory|
      RandomStream { channel, trajectory, ..STREAM }
        .standard_normals::<f64>(step, block);
    let reference = normals_along(count, |i| at(i, 0, 0, 0));
    let neighbours = [
      ("the next step", normals_along(count, |i| at(i + 1, 0, 0, 0))),
      ("the next block", normals_along(count, |i| at(i, 1, 0, 0))),
      ("the next channel", normals_along(count, |i| at(i, 0, 1, 0))),
      ("the next trajectory", normals_along(count, |i| at(i, 0, 0, 1))),
    ];
    let bound = STANDARD_ERRORS / f64::from(count).sqrt();
    let correlation = |a: &[[f64; 4]], i: usize, b: &[[f64; 4]], j: usize|
      a.iter().zip(b).map(|(x, y)| x[i] * y[j]).sum::<f64>()
        / f64::from(count);
    for i in 0..4
    {
      for j in 0..4
      {
        if i < j
        {
          let within = correlation(&reference, i, &reference, j);
          assert!(within.abs() < bound, "within a draw {i} {j}: {within}");
        }
        for (name, other) in &neighbours
        {
          let across = correlation(&reference, i, other, j);
          assert!(across.abs() < bound, "{name} {i} {j}: {across}");
        }
      }
    }
  }

  #[test]
  fn single_precision_draws_the_same_numbers()
  {
    for step in 0..2_000
    {
      let double = STREAM.standard_normals::<f64>(step, 0);
      let single = STREAM.standard_normals::<f32>(step, 0);
      for (a, b) in double.iter().zip(single)
      {
        // The logarithm near u = 1 magnifies the rounding of u.
        assert!((a - f64::from(b)).abs() < 3.0e-4, "{a} {b}");
      }
    }
  }
}
