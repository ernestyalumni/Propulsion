//! Potential flow in an upright cylinder with a flat bottom: the exact
//! parameters of each lateral mode, and the inertia of the enclosed liquid.
//! Note, section 6.
//!
//! The functions take a root `xi` of J1'(xi) = 0, so they hold for every
//! mode, not only for the tabulated ones.
//! C++ twin: `Dynamics/PropellantSlosh/Cylinder.h`.

use cosmos_numerical::field::RealField;

/// Number of tabulated modes, the most a model can keep.
pub const LATERAL_MODE_COUNT: usize = 8;

/// The first positive roots of J1'(xi) = 0, from mpmath 1.3.0 at 40 digits.
/// NASA SP-106, Table 2.2 (p. 31), has them to three decimals.
pub const LATERAL_MODE_ROOTS: [f64; LATERAL_MODE_COUNT] = [
  1.841183781340659,
  5.331442773525033,
  8.536316366346286,
  11.706004902592064,
  14.863588633909033,
  18.015527862681804,
  21.16436985918879,
  24.311326857210776,
];

/// Sum over the untabulated roots of `1 / (xi^3 (xi^2 - 1))`, from 2000 roots
/// and the integral remainder in mpmath 1.3.0.
pub(super) const INERTIA_TAIL_DEEP: f64 = 1.7515019827478424e-7;

/// Sum over the untabulated roots of `1 / (xi^2 (xi^2 - 1))`: 1/8 minus the
/// tabulated terms, eq. (33).
pub(super) const INERTIA_TAIL_SHALLOW: f64 = 6.0741629272738787e-6;

/// `lambda = omega^2 / a`, 1/m, eq. (29): the natural frequency squared per
/// unit axial acceleration for liquid of the given depth, m.
pub fn frequency_squared_per_acceleration<T: RealField>(root: T, radius: T, depth: T) -> T
{
  root / radius * (root * depth / radius).hyperbolic_tangent()
}

/// Slosh mass over liquid density, m^3, eq. (32), from the mode's lambda.
pub fn slosh_volume<T: RealField>(
  root: T,
  radius: T,
  frequency_squared_per_acceleration: T,
) -> T
{
  let root_squared = root * root;
  let radius_squared = radius * radius;
  T::from_f64(2.0) * T::pi() * radius_squared * radius_squared
    * frequency_squared_per_acceleration
    / (root_squared * (root_squared - T::one()))
}

/// Depth of the slosh mass below the free surface, m, eq. (35).
pub fn slosh_mass_submergence<T: RealField>(root: T, radius: T, depth: T) -> T
{
  let two = T::from_f64(2.0);
  two * radius / root * (root * depth / (two * radius)).hyperbolic_tangent()
}

/// Wave height at the wall per unit displacement of the slosh mass, eq. (37),
/// from the mode's lambda.
pub fn wave_height_per_displacement<T: RealField>(
  root: T,
  radius: T,
  frequency_squared_per_acceleration: T,
) -> T
{
  T::from_f64(2.0) * radius * frequency_squared_per_acceleration / (root * root - T::one())
}

/// Transverse inertia per unit mass, m^2, about its own centre, of inviscid
/// liquid that fills a closed cylinder of the given depth, eqs. (36), (57). A
/// rigid cylinder has `h^2/12 + R^2/4`; the liquid has less because part of it
/// does not turn with the tank. The relative error of the truncated series is
/// at most 5.0e-6.
pub fn contained_liquid_inertia<T: RealField>(radius: T, depth: T) -> T
{
  let relative_half_depth = depth / (T::from_f64(2.0) * radius);
  let tail = T::from_f64(INERTIA_TAIL_DEEP);
  let mut sum = tail
    * (relative_half_depth * T::from_f64(INERTIA_TAIL_SHALLOW) / tail).hyperbolic_tangent();
  for n in (0..LATERAL_MODE_COUNT).rev()
  {
    let root = T::from_f64(LATERAL_MODE_ROOTS[n]);
    let root_squared = root * root;
    sum = sum
      + (root * relative_half_depth).hyperbolic_tangent()
        / (root * root_squared * (root_squared - T::one()));
  }
  let radius_squared = radius * radius;
  depth * depth / T::from_f64(12.0) - T::from_f64(0.75) * radius_squared
    + T::from_f64(16.0) * radius_squared * (radius / depth) * sum
}

/// Factor on lambda for a surface that an upper dome has narrowed, eq. (50).
///
/// `area_ratio` is the area of the surface over that of the barrel. At 1 the
/// factor is 1. At 0 the surface is a small opening in a rigid lid, for which
/// `lambda r = (n - 1/8) pi`. Both ends are derived; **the interpolation
/// between them, linear in the area, is an estimate**, supported by the
/// comparison in the note, section 11.4. `mode` counts from zero.
pub fn constriction_factor<T: RealField>(mode: usize, area_ratio: T) -> T
{
  let root = T::from_f64(LATERAL_MODE_ROOTS[mode]);
  let small_opening = T::from_f64(mode as f64 + 0.875) * T::pi();
  T::one() + (small_opening / root - T::one()) * (T::one() - area_ratio)
}
