//! Comparisons and a quadrature shared by the tests of this module.

/// |actual - expected| <= tolerance |expected|.
pub fn assert_close(actual: f64, expected: f64, relative_tolerance: f64)
{
  assert!(
    (actual - expected).abs() <= relative_tolerance * expected.abs(),
    "{actual:e} against {expected:e}: relative difference {:e}",
    (actual - expected) / expected
  );
}

/// Composite Simpson rule with 2 `half_intervals` panels: the independent
/// integration the tests hold closed forms against.
pub fn simpson<F>(
  integrand: F,
  start: f64,
  end: f64,
  half_intervals: usize) -> f64
where
  F: Fn(f64) -> f64,
{
  let panels = 2 * half_intervals;
  let step = (end - start) / panels as f64;
  let mut sum = integrand(start) + integrand(end);
  for i in 1..panels
  {
    let weight = if i % 2 == 1 { 4.0 } else { 2.0 };
    sum += weight * integrand(start + step * i as f64);
  }
  sum * step / 3.0
}
