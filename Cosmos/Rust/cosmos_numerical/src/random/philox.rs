//! Philox4x32: four random words from a counter of four words and a key of two.
//!
//! Derivation: `documents/derivations/WindAndFlightCondition.md`, section 2.1.
//! Written from Salmon, Moraes, Dror and Shaw, "Parallel random numbers: as
//! easy as 1, 2, 3", SC 2011, section 4.3. The paper leaves open which
//! multiplier meets which pair of words. The published vectors settle it.
//! C++ twin, host and device: `Numerical/Random/Philox.h`.

/// Multipliers of words 2 and 0 of the counter. Salmon section 4.3.
pub const MULTIPLIERS: [u32; 2] = [0xCD9E_8D57, 0xD251_1F53];
/// What the two words of the key grow by after a round: the leading 32 bits of
/// the golden ratio's and of sqrt(3) - 1's fractional parts. Salmon section 4.2.
pub const KEY_INCREMENTS: [u32; 2] = [0x9E37_79B9, 0xBB67_AE85];

/// The high and the low word of a product.
fn wide_product(a: u32, b: u32) -> (u32, u32)
{
  let product = u64::from(a) * u64::from(b);
  ((product >> 32) as u32, product as u32)
}

fn one_round(x: [u32; 4], key: [u32; 2]) -> [u32; 4]
{
  let (high_2, low_2) = wide_product(x[2], MULTIPLIERS[0]);
  let (high_0, low_0) = wide_product(x[0], MULTIPLIERS[1]);
  [high_2 ^ x[1] ^ key[0], low_2, high_0 ^ x[3] ^ key[1], low_0]
}

fn next_key(key: [u32; 2]) -> [u32; 2]
{
  [
    key[0].wrapping_add(KEY_INCREMENTS[0]),
    key[1].wrapping_add(KEY_INCREMENTS[1]),
  ]
}

/// The generator with a chosen number of rounds. Seven pass the paper's
/// statistical tests.
pub fn philox_4x32<const ROUNDS: usize>(
  counter: [u32; 4],
  key: [u32; 2]) -> [u32; 4]
{
  let mut x = counter;
  let mut round_key = key;
  for round in 0..ROUNDS
  {
    if round > 0
    {
      round_key = next_key(round_key);
    }
    x = one_round(x, round_key);
  }
  x
}

/// The generator with ten rounds, the paper's choice with a margin. Under one
/// key it is a bijection, so two counters never give the same four words.
pub fn philox_4x32_10(counter: [u32; 4], key: [u32; 2]) -> [u32; 4]
{
  philox_4x32::<10>(counter, key)
}

#[cfg(test)]
mod tests
{
  use super::*;

  /// `kat_vectors` of the Random123 repository, lines `philox4x32 7` and
  /// `philox4x32 10`: rounds, counter, key, result.
  #[allow(clippy::type_complexity)]
  const KNOWN_ANSWERS: [(usize, [u32; 4], [u32; 2], [u32; 4]); 6] = [
    (7, [0; 4], [0; 2],
      [0x5f6f_b709, 0x0d89_3f64, 0x4f12_1f81, 0x4f73_0a48]),
    (7, [0xffff_ffff; 4], [0xffff_ffff; 2],
      [0x5207_ddc2, 0x4516_5e59, 0x4d8e_e751, 0x8c52_f662]),
    (7, [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344],
      [0xa409_3822, 0x299f_31d0],
      [0x4dfc_caba, 0x190a_87f0, 0xc473_62ba, 0xb6b5_242a]),
    (10, [0; 4], [0; 2],
      [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]),
    (10, [0xffff_ffff; 4], [0xffff_ffff; 2],
      [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd]),
    (10, [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344],
      [0xa409_3822, 0x299f_31d0],
      [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1]),
  ];

  /// The inverse of an odd number modulo 2^32, by Newton's iteration: each step
  /// doubles the number of correct low bits, and an odd number inverts itself
  /// modulo 8.
  fn inverse(odd: u32) -> u32
  {
    let mut x = odd;
    for _ in 0..4
    {
      x = x.wrapping_mul(2_u32.wrapping_sub(odd.wrapping_mul(x)));
    }
    assert_eq!(odd.wrapping_mul(x), 1);
    x
  }

  /// The counter from the result, round by round backwards.
  fn undone(result: [u32; 4], key: [u32; 2], rounds: usize) -> [u32; 4]
  {
    let keys: Vec<[u32; 2]> =
      std::iter::successors(Some(key), |k| Some(next_key(*k)))
        .take(rounds).collect();
    let mut y = result;
    for key in keys.iter().rev()
    {
      let x2 = y[1].wrapping_mul(inverse(MULTIPLIERS[0]));
      let x0 = y[3].wrapping_mul(inverse(MULTIPLIERS[1]));
      let x1 = y[0] ^ key[0] ^ wide_product(x2, MULTIPLIERS[0]).0;
      let x3 = y[2] ^ key[1] ^ wide_product(x0, MULTIPLIERS[1]).0;
      y = [x0, x1, x2, x3];
    }
    y
  }

  #[test]
  fn the_published_vectors_are_reproduced()
  {
    for (rounds, counter, key, expected) in KNOWN_ANSWERS
    {
      let found = match rounds
      {
        7 => philox_4x32::<7>(counter, key),
        _ => philox_4x32_10(counter, key),
      };
      assert_eq!(found, expected, "{rounds} rounds of {counter:x?}");
    }
  }

  #[test]
  fn no_rounds_leave_the_counter_and_one_round_is_the_definition()
  {
    let counter = [0x8000_0001, 5, 0xffff_fffe, 9];
    let key = [0x1234_5678, 0x9abc_def0];
    assert_eq!(philox_4x32::<0>(counter, key), counter);
    let two_to_32 = 1_u128 << 32;
    let a = 0xffff_fffe_u128 * 0xCD9E_8D57;
    let b = 0x8000_0001_u128 * 0xD251_1F53;
    let expected = [
      (a / two_to_32) as u32 ^ 5 ^ 0x1234_5678,
      (a % two_to_32) as u32,
      (b / two_to_32) as u32 ^ 9 ^ 0x9abc_def0,
      (b % two_to_32) as u32,
    ];
    assert_eq!(philox_4x32::<1>(counter, key), expected);
  }

  #[test]
  fn the_rounds_can_be_undone_so_no_two_counters_collide()
  {
    let mut counter = [3_u32, 1 << 31, u32::MAX, 0];
    let mut key = [u32::MAX, 1];
    for _ in 0..200
    {
      let result = philox_4x32_10(counter, key);
      assert_eq!(undone(result, key, 10), counter);
      // Go on from the result, so that the words are all over the place.
      key = [result[3], result[0]];
      counter = result;
    }
  }

  #[test]
  fn one_flipped_bit_of_counter_or_key_flips_half_the_result()
  {
    // Each of the 128 result bits flips with probability 1/2, so the mean over
    // n flips has a standard error of sqrt(32 / n). Four of them.
    let mut flipped = 0;
    let mut trials = 0;
    for start in 0..8_u32
    {
      let input = [start, 7, 1000 * start, 2, 42, 0];
      let words = |x: [u32; 6]|
        philox_4x32_10([x[0], x[1], x[2], x[3]], [x[4], x[5]]);
      let reference = words(input);
      for bit in 0..192
      {
        let mut changed = input;
        changed[bit / 32] ^= 1 << (bit % 32);
        let result = words(changed);
        flipped += (0..4)
          .map(|i| (reference[i] ^ result[i]).count_ones()).sum::<u32>();
        trials += 1;
      }
    }
    let mean = f64::from(flipped) / f64::from(trials);
    let standard_error = (32.0 / f64::from(trials)).sqrt();
    assert!((mean - 64.0).abs() < 4.0 * standard_error, "{mean}");
  }
}
