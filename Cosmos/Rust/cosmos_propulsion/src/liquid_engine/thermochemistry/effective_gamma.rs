//! One heat capacity ratio for a whole expansion.
//!
//! `flight_engine` treats the gas as calorically perfect: from `p_c`, the area
//! ratio and one constant `gamma` it computes the thrust and the exit pressure.
//! Reacting gas has no such constant. The two matches below reproduce one
//! property of the real expansion exactly and miss the other (derivation note,
//! section 7):
//!
//! - the vacuum thrust coefficient. `F = C_F,vac p_c A_t - p_a A_e` is then
//!   right against every ambient pressure. This is the one for `FlightEngine`.
//! - the exit pressure, for a separation criterion that needs it.
//!
//! C++ twin: `Thermochemistry/EffectiveGamma.h`.

use cosmos_numerical::field::RealField;

use crate::solid_rocket_motor::compressible_flow::{
  static_to_stagnation_pressure_ratio, supersonic_exit_mach};

/// Range searched for the heat capacity ratio. Kinetic theory allows no more
/// than 5/3; the exhaust of a hot reacting gas stays above 1.05.
pub const MINIMUM_HEAT_CAPACITY_RATIO: f64 = 1.01;
/// Upper end of the range searched: a monatomic gas.
pub const MAXIMUM_HEAT_CAPACITY_RATIO: f64 = 5.0 / 3.0;

/// Below this area ratio the vacuum thrust coefficient does not fall with
/// `gamma` over the whole range: it has a minimum there, and rises everywhere
/// at 1.5 and less. So it does not determine `gamma`.
pub const MINIMUM_AREA_RATIO: f64 = 2.0;

const MAXIMUM_ITERATIONS: usize = 100;
/// Relative tolerance on the matched value, in machine epsilons.
const TOLERANCE_IN_EPSILONS: f64 = 64.0;

/// `p_e / p_c` of a calorically perfect gas that fills the area ratio.
pub fn constant_gamma_pressure_ratio<T: RealField>(
  heat_capacity_ratio: T,
  area_ratio: T) -> T
{
  static_to_stagnation_pressure_ratio(
    supersonic_exit_mach(area_ratio, heat_capacity_ratio), heat_capacity_ratio)
}

/// `C_F,vac = (p_e / p_c) (A_e / A_t) (1 + gamma M_e^2)` of a calorically
/// perfect gas: momentum flux plus pressure over the exit plane.
pub fn constant_gamma_vacuum_thrust_coefficient<T: RealField>(
  heat_capacity_ratio: T,
  area_ratio: T) -> T
{
  let mach = supersonic_exit_mach(area_ratio, heat_capacity_ratio);
  static_to_stagnation_pressure_ratio(mach, heat_capacity_ratio) * area_ratio
    * (T::one() + heat_capacity_ratio * mach * mach)
}

/// The `gamma` that gives `vacuum_thrust_coefficient` at `area_ratio`. NaN if
/// the area ratio is below 2 or no `gamma` from 1.01 to 5/3 gives it.
pub fn heat_capacity_ratio_for_thrust<T: RealField>(
  vacuum_thrust_coefficient: T,
  area_ratio: T) -> T
{
  if !(area_ratio >= T::from_f64(MINIMUM_AREA_RATIO))
  {
    return T::zero() / T::zero();
  }
  argument_of_falling(vacuum_thrust_coefficient, |gamma| {
    constant_gamma_vacuum_thrust_coefficient(gamma, area_ratio)
  })
}

/// The `gamma` that gives `pressure_ratio = p_e / p_c` at `area_ratio`. NaN if
/// the area ratio is not above 1 or no `gamma` from 1.01 to 5/3 gives it.
pub fn heat_capacity_ratio_for_exit_pressure<T: RealField>(
  pressure_ratio: T,
  area_ratio: T) -> T
{
  if !(area_ratio > T::one())
  {
    return T::zero() / T::zero();
  }
  argument_of_falling(pressure_ratio, |gamma| {
    constant_gamma_pressure_ratio(gamma, area_ratio)
  })
}

/// Where a falling function of `gamma` takes the value `target`, by false
/// position with the Illinois rule: the value at an end kept twice in a row is
/// halved, so both ends close in.
fn argument_of_falling<T: RealField>(target: T, function: impl Fn(T) -> T) -> T
{
  let zero = T::zero();
  let two = T::from_f64(2.0);
  let tolerance = T::from_f64(TOLERANCE_IN_EPSILONS) * T::machine_epsilon();
  let mut lower = T::from_f64(MINIMUM_HEAT_CAPACITY_RATIO);
  let mut upper = T::from_f64(MAXIMUM_HEAT_CAPACITY_RATIO);
  let mut above = function(lower) - target;
  let mut below = function(upper) - target;
  if !(above >= zero && below <= zero)
  {
    return zero / zero;
  }
  let mut lower_was_kept = false;
  let mut upper_was_kept = false;
  for _ in 0..MAXIMUM_ITERATIONS
  {
    let mut middle = lower + (upper - lower) * above / (above - below);
    if !(middle > lower && middle < upper)
    {
      middle = (lower + upper) / two;
    }
    let excess = function(middle) - target;
    if excess.absolute_value() <= tolerance * target
      || upper - lower <= tolerance
    {
      return middle;
    }
    if excess > zero
    {
      lower = middle;
      above = excess;
      if upper_was_kept { below = below / two; }
      upper_was_kept = true;
      lower_was_kept = false;
    }
    else
    {
      upper = middle;
      below = excess;
      if lower_was_kept { above = above / two; }
      lower_was_kept = true;
      upper_was_kept = false;
    }
  }
  zero / zero
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::solid_rocket_motor::combustion_products::flow_function;

  #[test]
  fn matches_return_the_ratio_that_made_the_value()
  {
    for area_ratio in [2.0_f64, 3.0, 16.0, 40.0, 150.0, 400.0]
    {
      for gamma in [1.05_f64, 1.13, 1.2, 1.3, 1.4, 1.6]
      {
        let thrust =
          constant_gamma_vacuum_thrust_coefficient(gamma, area_ratio);
        let pressure = constant_gamma_pressure_ratio(gamma, area_ratio);
        // At an area ratio of 2 the slope sinks to -0.002 near 5/3, so the last
        // digits of the thrust say little about gamma.
        let tolerance = if area_ratio < 3.0 { 1.0e-10 } else { 1.0e-12 };
        let found = heat_capacity_ratio_for_thrust(thrust, area_ratio);
        assert!((found - gamma).abs() < tolerance, "{area_ratio} {gamma}");
        let found = heat_capacity_ratio_for_exit_pressure(pressure, area_ratio);
        assert!((found - gamma).abs() < 1.0e-12, "{area_ratio} {gamma}");
      }
    }
  }

  #[test]
  fn thrust_coefficient_agrees_with_the_velocity_form()
  {
    // Sutton 9e Eq. 3-30 with p_3 = 0, written with pressures only.
    for (gamma, area_ratio) in [(1.13_f64, 40.0), (1.2, 10.0), (1.4, 2.5)]
    {
      let ratio = constant_gamma_pressure_ratio(gamma, area_ratio);
      let momentum = flow_function(gamma) * (2.0 * gamma / (gamma - 1.0)
        * (1.0 - ratio.powf((gamma - 1.0) / gamma))).sqrt();
      let expected = momentum + ratio * area_ratio;
      let found = constant_gamma_vacuum_thrust_coefficient(gamma, area_ratio);
      assert!((found / expected - 1.0).abs() < 1.0e-12);
    }
  }

  #[test]
  fn the_vacuum_thrust_coefficient_falls_from_area_ratio_two_on()
  {
    // The premise of the match, on a fine grid; and the reason for the limit:
    // at 1.7 the curve has a minimum, near gamma = 1.27.
    let falls = |area_ratio: f64| (0..200).all(|k| {
      let gamma = 1.01 + (5.0 / 3.0 - 1.01) * k as f64 / 200.0;
      constant_gamma_vacuum_thrust_coefficient(gamma + 1.0e-3, area_ratio)
        < constant_gamma_vacuum_thrust_coefficient(gamma, area_ratio)
    });
    for area_ratio in [2.0, 2.5, 5.0, 40.0, 400.0]
    {
      assert!(falls(area_ratio), "{area_ratio}");
    }
    assert!(!falls(1.7));
  }

  #[test]
  fn values_no_gas_can_have_give_nan()
  {
    assert!(heat_capacity_ratio_for_thrust(1.8_f64, 1.5).is_nan());
    assert!(heat_capacity_ratio_for_thrust(5.0_f64, 40.0).is_nan());
    assert!(heat_capacity_ratio_for_thrust(0.5_f64, 40.0).is_nan());
    assert!(heat_capacity_ratio_for_thrust(f64::NAN, 40.0).is_nan());
    assert!(heat_capacity_ratio_for_exit_pressure(0.9_f64, 40.0).is_nan());
    assert!(heat_capacity_ratio_for_exit_pressure(0.1_f64, 1.0).is_nan());
  }
}
