//! Ribs between coolant channels as fins (note, section 7).
//!
//! C++ twin: `Propulsion/LiquidRocketEngine/Cooling/Fin.h`.

use cosmos_numerical::field::RealField;

/// tanh(m H) / (m H) with m = (2 h / (k delta))^(1/2): the heat that a rib of
/// depth H takes from the wall, over what it would take if all of it had the
/// temperature of its root. Both sides are wetted, the tip is insulated.
/// Coefficient in W/(m^2 K), conductivity in W/(m K), thickness and depth in
/// m. One for a rib without depth.
pub fn fin_efficiency<T: RealField>(
  coolant_coefficient: T,
  conductivity: T,
  thickness: T,
  depth: T) -> T
{
  let fin_number = depth
    * (T::from_f64(2.0) * coolant_coefficient / (conductivity * thickness))
      .square_root();
  // Below this 1 - x^2 / 3 is one to rounding, and x may be zero.
  if fin_number * fin_number < T::machine_epsilon()
  {
    return T::one();
  }
  fin_number.hyperbolic_tangent() / fin_number
}

#[cfg(test)]
mod tests
{
  use super::*;

  /// The fin equation k delta theta'' = 2 h theta integrated as an initial
  /// value problem from the insulated tip, with no use of its solution. Heat at
  /// the root over 2 h H theta(root) is the efficiency.
  #[test]
  fn efficiency_solves_the_fin_equation()
  {
    for (h, k, delta, depth) in [
      (5.0e4, 300.0, 1.0e-3, 2.0e-3), (2.0e5, 320.0, 0.7e-3, 5.0e-3),
      (1.0e3, 380.0, 2.0e-3, 1.0e-3), (3.0e5, 20.0, 1.0e-3, 4.0e-3)]
    {
      let steps = 2000;
      let dz = depth / f64::from(steps);
      let factor = 2.0 * h / (k * delta);
      let (mut theta, mut slope): (f64, f64) = (1.0, 0.0);
      for _ in 0..steps
      {
        // Fourth-order Runge-Kutta for theta' = slope, slope' = factor theta.
        let (a1, b1) = (slope, factor * theta);
        let (a2, b2) =
          (slope + 0.5 * dz * b1, factor * (theta + 0.5 * dz * a1));
        let (a3, b3) =
          (slope + 0.5 * dz * b2, factor * (theta + 0.5 * dz * a2));
        let (a4, b4) = (slope + dz * b3, factor * (theta + dz * a3));
        theta += dz * (a1 + 2.0 * a2 + 2.0 * a3 + a4) / 6.0;
        slope += dz * (b1 + 2.0 * b2 + 2.0 * b3 + b4) / 6.0;
      }
      let expected = k * delta * slope / (2.0 * h * depth * theta);
      let found = fin_efficiency(h, k, delta, depth);
      assert!((found / expected - 1.0).abs() < 1.0e-9, "{found} {expected}");
    }
  }

  /// 1 - x^2 / 3 + 2 x^4 / 15 with x = m H for a short rib; (2 h k delta)^(1/2) of heat for a deep
  /// one, whatever its depth.
  #[test]
  fn limits_of_short_and_deep_ribs()
  {
    assert_eq!(fin_efficiency(1.0e5, 300.0, 1.0e-3, 0.0), 1.0);
    let short: f64 = fin_efficiency(1.0e3, 400.0, 1.0e-3, 1.0e-4);
    let square = 2.0 * 1.0e3 / (400.0 * 1.0e-3) * 1.0e-8;
    let series = square / 3.0 - 2.0 / 15.0 * square * square;
    assert!((1.0 - short - series).abs() < 1.0e-8 * square);
    let heat = |depth: f64|
      2.0 * 3.0e5 * depth * fin_efficiency(3.0e5, 300.0, 1.0e-3, depth);
    let limit = f64::sqrt(2.0 * 3.0e5 * 300.0 * 1.0e-3);
    assert!((heat(0.02) / limit - 1.0).abs() < 1.0e-12);
    assert!((heat(0.5) / limit - 1.0).abs() < 1.0e-12);
  }
}
