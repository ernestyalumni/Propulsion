//! A deterministic generator for the tests of `gimbal` and `attitude_control`,
//! the one of the Cholesky tests of `cosmos_numerical`: Knuth's MMIX linear
//! congruential constants, upper 53 bits.

pub(crate) struct RandomNumbers(u64);

impl RandomNumbers
{
  pub(crate) fn new(seed: u64) -> Self { Self(seed) }

  /// Uniform in `[low, high)`.
  pub(crate) fn between(&mut self, low: f64, high: f64) -> f64
  {
    self.0 = self.0
      .wrapping_mul(6364136223846793005)
      .wrapping_add(1442695040888963407);
    low + (high - low) * ((self.0 >> 11) as f64 / (1u64 << 53) as f64)
  }

  /// `N` numbers uniform in `[-1, 1)`.
  pub(crate) fn signed<const N: usize>(&mut self) -> [f64; N]
  {
    core::array::from_fn(|_| self.between(-1.0, 1.0))
  }
}
