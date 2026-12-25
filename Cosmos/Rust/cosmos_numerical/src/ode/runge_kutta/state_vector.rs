//! Classical RK4 on a structured state: any type that forms a vector space
//! under `add_scaled`. A flight state is a pose, velocities and modal
//! amplitudes, so it is a struct rather than `[T; N]`.
//!
//! The tableau is `classical_4::RungeKutta4Tableau`. Twin of
//! `Cosmos/Source/Numerical/ODE/StateVector.h`, which the CUDA kernels share.

use super::classical_4::RungeKutta4Tableau;
use crate::field::RealField;

/// A state whose derivative has the same shape. `add_scaled` is the only
/// vector-space operation a Runge-Kutta step needs.
pub trait StateVector<T: RealField>: Clone
{
  /// `self + factor direction`, component by component.
  fn add_scaled(&self, factor: T, direction: &Self) -> Self;
}

impl<T: RealField, const N: usize> StateVector<T> for [T; N]
{
  fn add_scaled(&self, factor: T, direction: &Self) -> Self
  {
    core::array::from_fn(|i| self[i] + factor * direction[i])
  }
}

/// One step `y(t) -> y(t + h)` of classical RK4 for `y' = f(t, y)`.
///
/// A unit quaternion inside the state leaves SU(2) by `O(h^5)` per step; the
/// caller projects it back after the step.
pub fn runge_kutta_4_step_state<T, S, F>(f: &F, t: T, y: &S, h: T) -> S
where
  T: RealField,
  S: StateVector<T>,
  F: Fn(T, &S) -> S,
{
  let constant = |value: f64| T::from_f64(value);
  let k1 = f(t, y);
  let k2 = f(
    t + constant(RungeKutta4Tableau::C2) * h,
    &y.add_scaled(h * constant(RungeKutta4Tableau::A21), &k1));
  let k3 = f(
    t + constant(RungeKutta4Tableau::C3) * h,
    &y.add_scaled(h * constant(RungeKutta4Tableau::A32), &k2));
  let k4 = f(
    t + constant(RungeKutta4Tableau::C4) * h,
    &y.add_scaled(h * constant(RungeKutta4Tableau::A43), &k3));
  y.add_scaled(h * constant(RungeKutta4Tableau::B1), &k1)
    .add_scaled(h * constant(RungeKutta4Tableau::B2), &k2)
    .add_scaled(h * constant(RungeKutta4Tableau::B3), &k3)
    .add_scaled(h * constant(RungeKutta4Tableau::B4), &k4)
}

#[cfg(test)]
mod tests
{
  use super::*;

  /// The oscillator x'' = -x: the error at a fixed time falls by 2^4 when the
  /// step is halved.
  #[test]
  fn converges_at_fourth_order()
  {
    let f = |_t: f64, y: &[f64; 2]| [y[1], -y[0]];
    let error = |steps: usize| {
      let h = 2.0 / steps as f64;
      let mut y = [1.0, 0.0];
      for n in 0..steps
      {
        y = runge_kutta_4_step_state(&f, n as f64 * h, &y, h);
      }
      (y[0] - 2.0_f64.cos()).hypot(y[1] + 2.0_f64.sin())
    };
    let order = (error(20) / error(40)).log2();
    assert!((order - 4.0).abs() < 0.1, "observed order {order}");
  }

  /// A quartic in t is integrated exactly up to round-off by Simpson weights
  /// only through degree 3.
  #[test]
  fn integrates_cubics_exactly()
  {
    let f = |t: f64, _y: &[f64; 1]| [4.0 * t * t * t - 3.0 * t * t + 2.0];
    let y = runge_kutta_4_step_state(&f, 0.5, &[1.0], 1.5);
    let antiderivative = |t: f64| t.powi(4) - t.powi(3) + 2.0 * t;
    assert!((y[0] - 1.0 - antiderivative(2.0) + antiderivative(0.5)).abs() < 1.0e-13);
  }
}
