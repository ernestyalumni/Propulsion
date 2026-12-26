//! The smooth change from one law to another. Note, section 1.
//!
//! Every blend of the module is named here, with the reason for its limits.
//! C++ twin: `Aerodynamics/Blending.h`.

use cosmos_numerical::field::RealField;

/// Mach numbers between which slender-body flow gives way to Newtonian flow,
/// eq. (23).
///
/// ESTIMATE: chosen where the drag of a cylinder broadside agrees between the
/// two, 1.17 against 1.32 at Mach 3 and 1.21 against 1.27 at Mach 5.
pub const NEWTONIAN_BLEND_START_MACH: f64 = 3.0;
pub const NEWTONIAN_BLEND_END_MACH: f64 = 5.0;

/// Axial Mach numbers between which the pressure drag of a slope appears,
/// eq. (18).
///
/// ESTIMATE after the drag rise of cones in NACA RM L54A27, Fig. 6 (p. 13).
pub const WAVE_DRAG_START_MACH: f64 = 0.8;
pub const WAVE_DRAG_END_MACH: f64 = 1.2;

/// Crossflow Reynolds numbers between which a cylinder loses its laminar
/// separation, eq. (16): the last at which the body of NASA TM X-3128 still has
/// the subcritical drag, and the first at which Fig. 3 of NASA TR R-474 has
/// supercritical values for every Mach number.
///
/// ESTIMATE for the path between them.
pub const SUBCRITICAL_REYNOLDS_NUMBER: f64 = 5.5e5;
pub const SUPERCRITICAL_REYNOLDS_NUMBER: f64 = 1.0e7;

/// Knudsen numbers on the diameter between which the bridge to free-molecular
/// flow is switched on, eq. (29). Below the first the flow is a continuum and
/// the quadrature over molecules is not evaluated.
pub const CONTINUUM_KNUDSEN_NUMBER: f64 = 1.0e-5;
pub const BRIDGED_KNUDSEN_NUMBER: f64 = 1.0e-4;

/// Zero up to `lower`, one from `upper`, and the cubic `s^2 (3 - 2 s)` between
/// them, with a continuous slope of at most `1.5 / (upper - lower)`. Needs
/// `lower < upper`.
pub fn smooth_step<T: RealField>(x: T, lower: T, upper: T) -> T
{
  let s = ((x - lower) / (upper - lower)).maximum(T::zero()).minimum(T::one());
  s * s * (T::from_f64(3.0) - T::from_f64(2.0) * s)
}

/// `smooth_step` in the logarithm of a positive quantity and its limits. Zero
/// belongs to the lower side and infinity to the upper.
pub fn logarithmic_smooth_step<T: RealField>(x: T, lower: T, upper: T) -> T
{
  if x <= lower
  {
    return T::zero();
  }
  if x >= upper
  {
    return T::one();
  }
  smooth_step(
    x.natural_logarithm(), lower.natural_logarithm(), upper.natural_logarithm())
}

#[cfg(test)]
mod tests
{
  use super::*;

  #[test]
  fn the_step_joins_its_ends_with_level_slopes()
  {
    assert_eq!(smooth_step(2.9_f64, 3.0, 5.0), 0.0);
    assert_eq!(smooth_step(4.0_f64, 3.0, 5.0), 0.5);
    assert_eq!(smooth_step(5.1_f64, 3.0, 5.0), 1.0);
    assert_eq!(smooth_step(f64::NEG_INFINITY, 3.0, 5.0), 0.0);
    assert_eq!(smooth_step(f64::INFINITY, 3.0, 5.0), 1.0);
    // symmetric about the middle, and never steeper than 1.5 / width
    let h = 1.0e-3;
    for i in 0..2400
    {
      let x = 2.8 + h * i as f64;
      let slope = (smooth_step(x + h, 3.0, 5.0) - smooth_step(x, 3.0, 5.0)) / h;
      assert!((0.0..=0.75 + 1.0e-6).contains(&slope), "x = {x}: {slope}");
      let mirrored = 1.0 - smooth_step(8.0 - x, 3.0, 5.0);
      assert!((smooth_step(x, 3.0, 5.0) - mirrored).abs() < 1.0e-14);
    }
  }

  #[test]
  fn the_logarithmic_step_takes_decades_and_the_ends_of_the_scale()
  {
    let step = |x: f64| logarithmic_smooth_step(x, 1.0e-5, 1.0e-4);
    assert_eq!(step(0.0), 0.0);
    assert_eq!(step(f64::INFINITY), 1.0);
    assert!((step(10.0_f64.powf(-4.5)) - 0.5).abs() < 1.0e-13);
    // s = 1/4 of the decade: 1/16 (3 - 1/2) = 0.15625
    assert!((step(10.0_f64.powf(-4.75)) - 0.15625).abs() < 1.0e-13);
  }
}
