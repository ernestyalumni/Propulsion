//! Pressure at a stagnation point and in a vacuum. Note, section 3.
//!
//! C++ twin: `Aerodynamics/CompressibleFlow.h`.

use cosmos_numerical::field::RealField;

/// Below this Mach number `C_s` is summed as a series: the closed form would
/// subtract two nearly equal pressures.
const SERIES_MACH: f64 = 0.1;

/// Pressure coefficient `C_s = (p_s - p) / (q)` where the flow comes to rest,
/// eq. (5), for a perfect gas of the given `c_p / c_v`.
///
/// Isentropic below Mach 1. Above it the flow crosses a normal shock first:
/// Rayleigh's pitot formula, NACA TR 1135, eq. (100).
pub fn stagnation_pressure_coefficient<T: RealField>(
  mach: T,
  heat_capacity_ratio: T,
) -> T
{
  let one = T::one();
  let two = T::from_f64(2.0);
  let gamma = heat_capacity_ratio;
  let mach_squared = mach * mach;
  if mach < T::from_f64(SERIES_MACH)
  {
    let three = T::from_f64(3.0);
    let cubic = (two - gamma) * (three - two * gamma) / T::from_f64(192.0);
    return one + mach_squared * (T::from_f64(0.25)
      + mach_squared * ((two - gamma) / T::from_f64(24.0)
        + mach_squared * cubic));
  }
  let pressure_ratio = if mach < one
  {
    (one + (gamma - one) / two * mach_squared).power(gamma / (gamma - one))
  }
  else
  {
    // the base of the power stays below (gamma + 1) / 2, so nothing overflows
    let strength = (gamma + one) / two * mach_squared;
    let density_ratio = strength * (gamma + one)
      / (two * gamma * mach_squared - gamma + one);
    strength * density_ratio.power(one / (gamma - one))
  };
  (pressure_ratio - one) * two / (gamma * mach_squared)
}

/// `2 / (gamma M^2)`, how far below ambient a perfect vacuum is, in units of
/// the dynamic pressure. Infinite at rest.
pub fn vacuum_pressure_coefficient<T: RealField>(
  mach: T,
  heat_capacity_ratio: T,
) -> T
{
  T::from_f64(2.0) / (heat_capacity_ratio * mach * mach)
}

#[cfg(test)]
mod tests
{
  use super::*;

  #[test]
  fn the_pitot_formula_reaches_its_known_values()
  {
    let c = |mach: f64| stagnation_pressure_coefficient(mach, 1.4);
    assert!((c(1.0e6) - 1.839_371).abs() < 1.0e-6);
    // NACA TR 1135, table II (PDF pp. 23, 24): p1/p_t2 = 0.1773 at Mach 2 and
    // 0.08291 at Mach 3
    assert!((c(2.0) - (1.0 / 0.1773 - 1.0) / 2.8).abs() < 2.0e-4);
    assert!((c(3.0) - (1.0 / 0.08291 - 1.0) / 6.3).abs() < 2.0e-4);
    // sonic: ((1.2)^3.5 - 1) / 0.7
    assert!((c(1.0) - (1.2_f64.powf(3.5) - 1.0) / 0.7).abs() < 1.0e-14);
    assert_eq!(c(0.0), 1.0, "incompressible");
  }

  /// A normal shock and an isentropic compression behind it, step by step, for
  /// a gas that is not air.
  #[test]
  fn the_pitot_formula_is_a_shock_and_a_compression()
  {
    let gamma: f64 = 1.29;
    for mach in [1.0_f64, 1.3, 2.0, 5.0, 20.0]
    {
      let m2 = mach * mach;
      let pressure = 1.0 + 2.0 * gamma / (gamma + 1.0) * (m2 - 1.0);
      let behind = ((1.0 + 0.5 * (gamma - 1.0) * m2)
        / (gamma * m2 - 0.5 * (gamma - 1.0))).sqrt();
      let total = pressure * (1.0 + 0.5 * (gamma - 1.0) * behind * behind)
        .powf(gamma / (gamma - 1.0));
      let expected = (total - 1.0) / (0.5 * gamma * m2);
      let value = stagnation_pressure_coefficient(mach, gamma);
      assert!((value - expected).abs() < 1.0e-13 * expected, "Mach {mach}");
    }
  }

  #[test]
  fn all_three_branches_meet()
  {
    for gamma in [1.2_f64, 1.29, 1.4, 5.0 / 3.0]
    {
      for joint in [SERIES_MACH, 1.0]
      {
        let below = stagnation_pressure_coefficient(joint - 1.0e-12, gamma);
        let above = stagnation_pressure_coefficient(joint, gamma);
        assert!((above - below).abs() < 2.0e-11, "{gamma} {joint}");
      }
    }
  }

  #[test]
  fn low_speed_keeps_its_digits()
  {
    let c = stagnation_pressure_coefficient(1.0e-4_f64, 1.4);
    assert!((c - 1.0 - 2.5e-9).abs() < 1.0e-15);
    let expected = stagnation_pressure_coefficient(0.05_f64, 1.4);
    let single = stagnation_pressure_coefficient(0.05_f32, 1.4_f32) as f64;
    assert!((single - expected).abs() < 2.0e-7);
  }

  /// Mach 300 in a gas with many degrees of freedom: the textbook form passes
  /// 1e55 on the way.
  #[test]
  fn high_speed_does_not_overflow()
  {
    let expected = stagnation_pressure_coefficient(300.0_f64, 1.1);
    let single = stagnation_pressure_coefficient(300.0_f32, 1.1_f32) as f64;
    assert!((single / expected - 1.0).abs() < 2.0e-5, "{single} {expected}");
  }

  #[test]
  fn a_vacuum_has_no_pressure()
  {
    // p - p_inf = -p_inf means C = -2/(gamma M^2)
    let (gamma, mach) = (1.4_f64, 3.0);
    let dynamic_pressure = 0.5 * gamma * mach * mach;
    let c = vacuum_pressure_coefficient(mach, gamma);
    assert!((1.0 - c * dynamic_pressure).abs() < 1.0e-15);
    assert_eq!(vacuum_pressure_coefficient(0.0_f64, 1.4), f64::INFINITY);
  }
}
