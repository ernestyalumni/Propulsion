//! The part of the exit momentum that points along the axis.
//!
//! A divergence factor multiplies the momentum term of the thrust and nothing
//! else: the pressure acts on the projected exit area (Sutton 9e p. 75; NASA
//! SP-8039 p. 31; NASA TM-105176). Humble Eqs. 3.150 and 5.11 also put it on
//! the pressure term, which is an approximation. Derived in section 3 of the
//! note. C++ twin: `Propulsion/LiquidRocketEngine/Nozzle/Divergence.h`.

use cosmos_numerical::field::RealField;

/// (1 + cos alpha) / 2, the axial share of the momentum of a source flow that
/// leaves a cone of half-angle alpha, rad, in [0, pi/2). Sutton Eq. 3-34
/// (p. 75), Humble Eq. 3.151 (p. 119).
pub fn conical_divergence_factor<T: RealField>(half_angle: T) -> T
{
  (T::one() + half_angle.cosine()) / T::from_f64(2.0)
}

/// (1 + cos((alpha + theta_e) / 2)) / 2 for a contoured nozzle, with alpha the
/// half-angle of the cone from throat lip to exit lip and theta_e the wall
/// angle at the exit, rad. Empirical: NASA SP-8039 Eq. 31 (p. 32). Within 0.001
/// of Sutton's Table 3-3 for bells of 80 % length, within 0.012 for 60 %.
pub fn contoured_divergence_factor<T: RealField>(
  inscribed_cone_half_angle: T,
  exit_angle: T,
) -> T
{
  let mean_angle = (inscribed_cone_half_angle + exit_angle) / T::from_f64(2.0);
  conical_divergence_factor(mean_angle)
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::liquid_engine::nozzle::performance::NozzleExpansion;

  /// Midpoint rule over the polar angle of the spherical cap.
  fn over_the_cap(half_angle: f64, integrand: impl Fn(f64) -> f64) -> f64
  {
    let rings = 4000;
    let width = half_angle / rings as f64;
    let middle = |ring: i32| (ring as f64 + 0.5) * width;
    (0..rings).map(|ring| integrand(middle(ring)) * width).sum()
  }

  #[test]
  fn factor_is_the_mean_axial_direction_of_a_source_flow()
  {
    for degrees in [1.0_f64, 8.0, 15.0, 30.0, 80.0]
    {
      let alpha = degrees.to_radians();
      let axial = over_the_cap(alpha, |phi| phi.sin() * phi.cos());
      let total = over_the_cap(alpha, f64::sin);
      let factor = conical_divergence_factor(alpha);
      assert!((factor - axial / total).abs() < 1.0e-7);
    }
    assert_eq!(conical_divergence_factor(0.0), 1.0);
    let hemisphere = conical_divergence_factor(core::f64::consts::FRAC_PI_2);
    assert!((hemisphere - 0.5).abs() < 1.0e-15);
  }

  /// Vacuum thrust of the source flow itself, momentum and pressure integrated
  /// over the cap whose area ratio is eps / lambda, against lambda C_m + pi
  /// eps. They differ by Eq. (3.4), of second order in 1 - lambda, then by a
  /// third.
  #[test]
  fn source_flow_thrust_puts_the_factor_on_the_momentum_only()
  {
    for (gamma, area_ratio) in [(1.2_f64, 34.34), (1.2, 10.0), (1.4, 5.0)]
    {
      let plane = NozzleExpansion::new(area_ratio, gamma).unwrap();
      let mach_squared = plane.exit_mach_number().powi(2);
      let mut previous_remainder = f64::INFINITY;
      for degrees in [30.0_f64, 15.0, 7.5]
      {
        let alpha = degrees.to_radians();
        let factor = conical_divergence_factor(alpha);
        let deficit = 1.0 - factor;
        let cap = NozzleExpansion::new(area_ratio / factor, gamma).unwrap();
        let stress = cap.exit_pressure_ratio()
          * (1.0 + gamma * cap.exit_mach_number().powi(2));
        // dS / A_t on the cap: eps_cap sin(phi) dphi / (1 - cos alpha)
        let scale = cap.expansion_ratio() / (1.0 - alpha.cos());
        let source_flow =
          over_the_cap(alpha, |phi| stress * phi.cos() * scale * phi.sin());
        let second_order = -0.5 * plane.exit_pressure_ratio() * area_ratio
          * gamma
          * mach_squared
          / (mach_squared - 1.0)
          * deficit
          * deficit;
        let difference = source_flow - plane.thrust_coefficient(factor, 0.0);
        let remainder = (difference - second_order).abs();
        assert!(remainder < 2.0 * deficit.powi(3) + 2.0e-7);
        assert!(remainder < previous_remainder);
        previous_remainder = remainder;
        // the factor on the whole vacuum thrust is a first-order error
        let whole = factor * plane.vacuum_thrust_coefficient();
        assert!((source_flow - whole).abs() > 5.0 * difference.abs());
      }
    }
  }

  /// Humble Table 3.2 (p. 120) and Sutton's 0.9829 for 15 degrees.
  #[test]
  fn tabulated_factors_of_the_books()
  {
    for (degrees, printed) in [
      (0.0_f64, 1.0),
      (4.0, 0.999),
      (8.0, 0.995),
      (12.0, 0.989),
      (16.0, 0.981),
      (20.0, 0.970),
    ]
    {
      let factor = conical_divergence_factor(degrees.to_radians());
      assert!((factor - printed).abs() < 6.0e-4);
    }
    let factor = conical_divergence_factor(15.0_f64.to_radians());
    assert!((factor - 0.9829).abs() < 1.0e-4);
  }

  /// Sutton Table 3-3 (p. 78): length fraction, exit angle, lambda.
  #[test]
  fn contoured_factor_reduces_to_the_cone_and_follows_the_bell_table()
  {
    for alpha in [0.05_f64, 0.2, 0.3]
    {
      let factor = contoured_divergence_factor(alpha, alpha);
      assert_eq!(factor, conical_divergence_factor(alpha));
    }
    for (length_fraction, exit_degrees, printed, tolerance) in [
      (0.8, 10.0_f64, 0.985, 0.001),
      (0.8, 8.0, 0.987, 0.001),
      (0.8, 7.5, 0.988, 0.001),
      (0.6, 14.0, 0.961, 0.012),
      (0.6, 17.0, 0.968, 0.012),
      (0.6, 18.0, 0.974, 0.012),
    ]
    {
      let inscribed = (15.0_f64.to_radians().tan() / length_fraction).atan();
      let factor =
        contoured_divergence_factor(inscribed, exit_degrees.to_radians());
      assert!((factor - printed).abs() < tolerance);
    }
  }
}
