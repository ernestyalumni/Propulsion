//! Bisection on a monotone predicate (note, §9).
//!
//! Private to this module: the library's root finders belong to
//! `cosmos_numerical::root_finding`, which was still empty when this was
//! written. The iterates are part of the note, so that the C++ twin follows
//! them bit for bit.

use cosmos_numerical::field::RealField;

/// Enough halvings to separate any two double-precision numbers in [0, 1] that
/// a root of this module can lie between.
pub(super) const BISECTION_MAXIMUM_ITERATIONS: usize = 200;

/// The point of [`lower`, `upper`] where `is_below_root` turns from true to
/// false. Relies on the predicate being monotone and on nothing else; stops
/// when no representable number is left between the ends.
pub(super) fn bisect<T: RealField, F>(
  mut lower: T,
  mut upper: T,
  is_below_root: F) -> T
where
  F: Fn(T) -> bool,
{
  let two = T::from_f64(2.0);
  for _ in 0..BISECTION_MAXIMUM_ITERATIONS
  {
    let middle = (lower + upper) / two;
    if !(lower < middle && middle < upper)
    {
      break;
    }
    if is_below_root(middle)
    {
      lower = middle;
    }
    else
    {
      upper = middle;
    }
  }
  (lower + upper) / two
}

#[cfg(test)]
mod tests
{
  use super::*;

  #[test]
  fn finds_the_switch_to_the_last_bit()
  {
    let root = bisect(0.0_f64, 2.0, |x| x * x < 2.0);
    assert!((root - 2.0_f64.sqrt()).abs() <= 2.0 * f64::EPSILON);
    let root = bisect(0.0_f32, 2.0, |x| x * x < 2.0);
    assert!((root - 2.0_f32.sqrt()).abs() <= 2.0 * f32::EPSILON);
  }

  #[test]
  fn keeps_relative_accuracy_for_a_root_near_zero()
  {
    let root = bisect(0.0_f64, 1.0, |x| x < 1.0e-30);
    assert!((root / 1.0e-30 - 1.0).abs() < 1.0e-15);
  }

  #[test]
  fn returns_an_end_when_the_predicate_never_switches()
  {
    assert_eq!(bisect(0.25_f64, 1.0, |_| true), 1.0);
    assert!((bisect(0.25_f64, 1.0, |_| false) - 0.25).abs() < 1.0e-16);
  }
}
