//! The bending element (note, section 3.3).
//!
//! Its values are `(v_1, psi_1, v_2, psi_2, s_0, s_1)`: displacement (m) and
//! rotation (rad) of the two nodes, then the constant and the linear part of
//! the shear strain. Without the last two it is the Hermite cubic.

use cosmos_numerical::field::RealField;

/// Values of an element with shear, and of one without.
pub(super) const ELEMENT_VALUES: usize = 6;
pub(super) const NODAL_VALUES: usize = 4;

/// The rows of equation (20) at one point of an element.
pub(super) struct BendingShape<T: RealField>
{
  /// `N_v`.
  pub displacement: [T; ELEMENT_VALUES],
  /// `N_psi`.
  pub rotation: [T; ELEMENT_VALUES],
  /// `N_gamma`.
  pub shear_strain: [T; ELEMENT_VALUES],
  /// `N_psi'`, 1/m.
  pub curvature: [T; ELEMENT_VALUES],
}

impl<T: RealField> BendingShape<T>
{
  /// At `xi` in `[0, 1]` of an element of `length` metres.
  pub fn at(xi: T, length: T) -> Self
  {
    let (zero, one) = (T::zero(), T::one());
    let half = T::from_f64(0.5);
    let two = T::from_f64(2.0);
    let three = T::from_f64(3.0);
    let six = T::from_f64(6.0);

    // d acting on the values is D - s_0.
    let d = [-one / length, -half, one / length, -half, -one, zero];
    let bubble = six * xi * (one - xi);
    let bubble_slope = six * (one - two * xi) / length;
    let bubble_integral = length * xi * xi * (three - two * xi);
    let plus = |own: [T; ELEMENT_VALUES], factor: T| {
      core::array::from_fn(|i| own[i] + factor * d[i])
    };
    let strain = [zero, zero, zero, zero, one, one - two * xi];
    Self
    {
      displacement: plus(
        [
          one,
          length * xi * (one - half * xi),
          zero,
          length * half * xi * xi,
          length * xi,
          length * xi * (one - xi),
        ],
        bubble_integral),
      rotation: plus([zero, one - xi, zero, xi, zero, zero], bubble),
      shear_strain: strain,
      curvature: plus(
        [zero, -one / length, zero, one / length, zero, zero],
        bubble_slope),
    }
  }

  /// `N_v' = N_psi + N_gamma`, slope of the axis.
  pub fn slope(&self) -> [T; ELEMENT_VALUES]
  {
    core::array::from_fn(|i| self.rotation[i] + self.shear_strain[i])
  }
}
