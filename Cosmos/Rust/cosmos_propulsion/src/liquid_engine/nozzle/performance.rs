//! Thrust coefficient, characteristic velocity and specific impulse of a
//! one-dimensional isentropic nozzle that flows full, and of one whose throat
//! is not choked.
//!
//! Sutton 9e Eqs. 3-24 and 3-25 (p. 59), 3-30 (p. 62), 3-32 (p. 63), Appendix 3
//! (pp. 749-750); Humble Eqs. 3.100 (p. 102), 3.129 (p. 112), 3.132 and 3.133
//! (p. 113). C++ twin: `Propulsion/LiquidRocketEngine/Nozzle/Performance.h`.

use cosmos_numerical::field::RealField;

use super::NozzleError;
use crate::solid_rocket_motor::combustion_products::{
  critical_pressure_ratio, flow_function,
};
use crate::solid_rocket_motor::compressible_flow::{
  area_ratio_at_mach, static_to_stagnation_pressure_ratio, supersonic_exit_mach,
};

/// Standard gravity g_0, m/s^2, the constant that turns an exhaust velocity
/// into a specific impulse. A definition; Sutton Appendix 1 (p. 743).
pub const STANDARD_GRAVITY: f64 = 9.80665;

/// The Mach number at which the static pressure is `pressure_ratio` times the
/// stagnation pressure, Eq. (2.1): the inverse of
/// `static_to_stagnation_pressure_ratio`.
pub fn mach_number_at_pressure_ratio<T: RealField>(
  pressure_ratio: T,
  heat_capacity_ratio: T,
) -> T
{
  let gamma = heat_capacity_ratio;
  let one = T::one();
  let two = T::from_f64(2.0);
  let temperature_excess = pressure_ratio.power((one - gamma) / gamma) - one;
  (two / (gamma - one) * temperature_excess).square_root()
}

/// Ideal axial momentum flux over p_c A_t at Mach number M of a choked nozzle,
/// gamma M^2 pi eps, Eq. (2.3). Equal to the radical of Sutton Eq. 3-30.
pub fn momentum_thrust_coefficient<T: RealField>(
  mach_number: T,
  heat_capacity_ratio: T,
) -> T
{
  heat_capacity_ratio
    * mach_number
    * mach_number
    * static_to_stagnation_pressure_ratio(mach_number, heat_capacity_ratio)
    * area_ratio_at_mach(mach_number, heat_capacity_ratio)
}

/// Ideal vacuum thrust over p_c A_t of a choked nozzle that ends at Mach number
/// M, (1 + gamma M^2) pi eps, Eq. (2.4).
pub fn vacuum_thrust_coefficient<T: RealField>(
  mach_number: T,
  heat_capacity_ratio: T,
) -> T
{
  (T::one() + heat_capacity_ratio * mach_number * mach_number)
    * static_to_stagnation_pressure_ratio(mach_number, heat_capacity_ratio)
    * area_ratio_at_mach(mach_number, heat_capacity_ratio)
}

/// v^2 / (R T_0) of a jet that has expanded to `pressure_ratio` times its
/// stagnation pressure, 2 gamma / (gamma - 1) (1 - r^((gamma - 1) / gamma)),
/// Eq. (2.9). Held at zero, because a power near one may round to above it.
fn squared_jet_velocity<T: RealField>(pressure_ratio: T, gamma: T) -> T
{
  let zero = T::zero();
  let one = T::one();
  let drop = one - pressure_ratio.power((gamma - one) / gamma);
  let drop = if drop < zero { zero } else { drop };
  T::from_f64(2.0) * gamma / (gamma - one) * drop
}

/// Mass flow of an unchoked nozzle over the choked flow p_c A_t / c*, Eq.
/// (2.10), for an ambient over chamber pressure in [pi*, 1].
pub fn unchoked_mass_flow_fraction<T: RealField>(
  ambient_pressure_ratio: T,
  heat_capacity_ratio: T,
) -> T
{
  let gamma = heat_capacity_ratio;
  ambient_pressure_ratio.power(T::one() / gamma)
    * squared_jet_velocity(ambient_pressure_ratio, gamma).square_root()
    / flow_function(gamma)
}

/// Thrust of an unchoked nozzle over p_c A_t, Eq. (2.11), for an ambient over
/// chamber pressure in [pi*, 1]. The jet leaves the wall at the throat.
pub fn unchoked_thrust_coefficient<T: RealField>(
  ambient_pressure_ratio: T,
  heat_capacity_ratio: T,
) -> T
{
  let gamma = heat_capacity_ratio;
  ambient_pressure_ratio.power(T::one() / gamma)
    * squared_jet_velocity(ambient_pressure_ratio, gamma)
}

/// Ideal characteristic velocity c* = sqrt(R T_0) / Gamma, m/s, from the
/// specific gas constant R in J/(kg K) and the stagnation temperature in K.
/// Sutton Eq. 3-32, Humble Eq. 3.132.
pub fn characteristic_velocity<T: RealField>(
  specific_gas_constant: T,
  stagnation_temperature: T,
  heat_capacity_ratio: T,
) -> T
{
  (specific_gas_constant * stagnation_temperature).square_root()
    / flow_function(heat_capacity_ratio)
}

/// Specific impulse C_F c* / g_0, s, from a thrust coefficient and a
/// characteristic velocity in m/s. Sutton Eq. 3-32.
pub fn specific_impulse<T: RealField>(
  thrust_coefficient: T,
  characteristic_velocity: T,
) -> T
{
  thrust_coefficient * characteristic_velocity / T::from_f64(STANDARD_GRAVITY)
}

/// An isentropic expansion from the throat to a given exit area. The exit Mach
/// number is solved once, here.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NozzleExpansion<T: RealField>
{
  expansion_ratio: T,
  heat_capacity_ratio: T,
  exit_mach_number: T,
  exit_pressure_ratio: T,
}

impl<T: RealField> NozzleExpansion<T>
{
  /// From A_e / A_t >= 1. The Mach number is the supersonic root.
  pub fn new(
    expansion_ratio: T,
    heat_capacity_ratio: T,
  ) -> Result<Self, NozzleError>
  {
    if !(heat_capacity_ratio > T::one() && heat_capacity_ratio.is_finite())
    {
      return Err(NozzleError::HeatCapacityRatioNotAboveOne);
    }
    if !(expansion_ratio >= T::one() && expansion_ratio.is_finite())
    {
      return Err(NozzleError::InvalidExpansionRatio);
    }
    let exit_mach_number =
      supersonic_exit_mach(expansion_ratio, heat_capacity_ratio);
    Ok(Self {
      expansion_ratio,
      heat_capacity_ratio,
      exit_mach_number,
      exit_pressure_ratio: static_to_stagnation_pressure_ratio(
        exit_mach_number,
        heat_capacity_ratio,
      ),
    })
  }

  /// The expansion whose exit pressure is the ambient pressure, for an ambient
  /// over chamber pressure in (0, pi*]. Of all area ratios it has the largest
  /// thrust coefficient at that ambient pressure, Eq. (2.8). Closed form.
  pub fn matched_to_ambient(
    ambient_pressure_ratio: T,
    heat_capacity_ratio: T,
  ) -> Result<Self, NozzleError>
  {
    let gamma = heat_capacity_ratio;
    if !(gamma > T::one() && gamma.is_finite())
    {
      return Err(NozzleError::HeatCapacityRatioNotAboveOne);
    }
    if !(ambient_pressure_ratio > T::zero()
      && ambient_pressure_ratio <= critical_pressure_ratio(gamma))
    {
      return Err(NozzleError::PressureRatioNotSupersonic);
    }
    // At r = pi* both are one, and rounding can give a little less.
    let one = T::one();
    let exit_mach_number =
      mach_number_at_pressure_ratio(ambient_pressure_ratio, gamma).maximum(one);
    Ok(Self {
      expansion_ratio: area_ratio_at_mach(exit_mach_number, gamma).maximum(one),
      heat_capacity_ratio,
      exit_mach_number,
      exit_pressure_ratio: ambient_pressure_ratio,
    })
  }

  /// A_e / A_t.
  pub fn expansion_ratio(&self) -> T
  {
    self.expansion_ratio
  }

  pub fn heat_capacity_ratio(&self) -> T
  {
    self.heat_capacity_ratio
  }

  pub fn exit_mach_number(&self) -> T
  {
    self.exit_mach_number
  }

  /// p_e / p_c.
  pub fn exit_pressure_ratio(&self) -> T
  {
    self.exit_pressure_ratio
  }

  /// Ideal axial momentum flux at the exit over p_c A_t, Eq. (2.3).
  pub fn momentum_thrust_coefficient(&self) -> T
  {
    momentum_thrust_coefficient(self.exit_mach_number, self.heat_capacity_ratio)
  }

  /// Ideal thrust in vacuum over p_c A_t, Eq. (2.4).
  pub fn vacuum_thrust_coefficient(&self) -> T
  {
    vacuum_thrust_coefficient(self.exit_mach_number, self.heat_capacity_ratio)
  }

  /// Thrust over p_c A_t of a nozzle that flows full, lambda C_m +
  /// (p_e - p_a) eps / p_c. The momentum factor lambda is delivered over ideal
  /// axial momentum: 1 for Sutton Eq. 3-30, a divergence factor for a cone. It
  /// does not touch the pressure term (Sutton p. 75).
  pub fn thrust_coefficient(
    &self,
    momentum_factor: T,
    ambient_pressure_ratio: T,
  ) -> T
  {
    momentum_factor * self.momentum_thrust_coefficient()
      + (self.exit_pressure_ratio - ambient_pressure_ratio)
        * self.expansion_ratio
  }

  /// Delivered over ideal vacuum thrust coefficient for a momentum factor; what
  /// `FlightEngine` calls `thrust_coefficient_efficiency`.
  pub fn efficiency_from_momentum_factor(&self, momentum_factor: T) -> T
  {
    self.thrust_coefficient(momentum_factor, T::zero())
      / self.vacuum_thrust_coefficient()
  }

  /// The inverse of `efficiency_from_momentum_factor`, Eq. (6.1).
  pub fn momentum_factor_from_efficiency(
    &self,
    thrust_coefficient_efficiency: T,
  ) -> T
  {
    (thrust_coefficient_efficiency * self.vacuum_thrust_coefficient()
      - self.exit_pressure_ratio * self.expansion_ratio)
      / self.momentum_thrust_coefficient()
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::solid_rocket_motor::{
    combustion_products::CombustionProducts,
    compressible_flow::{forward_restriction_mass_flow, ideal_thrust},
  };

  const HEAT_CAPACITY_RATIOS: [f64; 5] = [1.1, 1.135, 1.2, 1.4, 5.0 / 3.0];

  fn assert_relative(computed: f64, expected: f64, tolerance: f64)
  {
    assert!(
      (computed - expected).abs() <= tolerance * expected.abs(),
      "{computed:e} against {expected:e}, relative {:e}",
      (computed / expected - 1.0).abs()
    );
  }

  fn expansion(expansion_ratio: f64, gamma: f64) -> NozzleExpansion<f64>
  {
    NozzleExpansion::new(expansion_ratio, gamma).unwrap()
  }

  fn matched(ambient_pressure_ratio: f64, gamma: f64) -> NozzleExpansion<f64>
  {
    NozzleExpansion::matched_to_ambient(ambient_pressure_ratio, gamma).unwrap()
  }

  /// The books' closed form of A / A_t in the pressure: Sutton Eq. 3-25, again
  /// in Appendix 3 (p. 750).
  fn area_ratio_from_sutton_3_25(pressure_ratio: f64, k: f64) -> f64
  {
    let expansion = 1.0 - pressure_ratio.powf((k - 1.0) / k);
    1.0
      / (((k + 1.0) / 2.0).powf(1.0 / (k - 1.0))
        * pressure_ratio.powf(1.0 / k)
        * ((k + 1.0) / (k - 1.0) * expansion).sqrt())
  }

  /// The first term of Sutton Eq. 3-30, as printed in Eq. 3-29.
  fn momentum_term_of_sutton_3_30(pressure_ratio: f64, k: f64) -> f64
  {
    (2.0 * k * k / (k - 1.0)
      * (2.0 / (k + 1.0)).powf((k + 1.0) / (k - 1.0))
      * (1.0 - pressure_ratio.powf((k - 1.0) / k)))
    .sqrt()
  }

  #[test]
  fn mach_number_and_pressure_ratio_are_inverse()
  {
    for gamma in HEAT_CAPACITY_RATIOS
    {
      for mach in [0.3, 1.0, 1.7, 4.0, 9.0]
      {
        let ratio = static_to_stagnation_pressure_ratio(mach, gamma);
        let inverse = mach_number_at_pressure_ratio(ratio, gamma);
        assert_relative(inverse, mach, 3.0e-14);
      }
    }
  }

  #[test]
  fn area_ratio_and_momentum_match_the_books_closed_forms_in_pressure()
  {
    for gamma in HEAT_CAPACITY_RATIOS
    {
      for ratio in [0.4, 0.05, 1.0e-3, 1.0e-5]
      {
        let mach = mach_number_at_pressure_ratio(ratio, gamma);
        assert_relative(
          area_ratio_at_mach(mach, gamma),
          area_ratio_from_sutton_3_25(ratio, gamma),
          1.0e-12,
        );
        assert_relative(
          momentum_thrust_coefficient(mach, gamma),
          momentum_term_of_sutton_3_30(ratio, gamma),
          1.0e-12,
        );
      }
    }
  }

  /// References: SciPy 1.18.1, brentq on ln eps(M) = ln eps, tolerance 1e-15.
  /// Columns: gamma, eps, exit Mach number, exit pressure ratio, C_m, C_v.
  #[test]
  fn expansion_matches_an_independent_root_finder()
  {
    let reference = [
      (1.2, 3.0, 2.397131871055, 6.560525092051e-2,
        1.357140946500, 1.553956699261),
      (1.2, 34.34, 4.133014197508, 2.534744733843e-3,
        1.784224754896, 1.871267889056),
      (1.2, 80.0, 4.729360050231, 8.697564781663e-4,
        1.867556124119, 1.937136642372),
      (1.4, 80.0, 6.593938938865, 3.523099531325e-4,
        1.715666129912, 1.743850926163),
      (1.15, 34.34, 3.876864717498, 3.067009984455e-3,
        1.820432642300, 1.925753765166),
    ];
    for (gamma, area_ratio, mach, pressure_ratio, momentum, vacuum) in reference
    {
      let nozzle = expansion(area_ratio, gamma);
      assert_relative(nozzle.exit_mach_number(), mach, 1.0e-12);
      assert_relative(nozzle.exit_pressure_ratio(), pressure_ratio, 1.0e-11);
      assert_relative(nozzle.momentum_thrust_coefficient(), momentum, 1.0e-12);
      assert_relative(nozzle.vacuum_thrust_coefficient(), vacuum, 1.0e-12);
    }
  }

  /// Newton's second law on the exit plane, in SI, ring by ring. The midpoint
  /// rule is exact for the area of a ring.
  #[test]
  fn thrust_is_momentum_flux_plus_pressure_force_over_the_exit()
  {
    const PI: f64 = core::f64::consts::PI;
    let gamma = 1.2_f64;
    let gas_constant = 375.0;
    let stagnation_temperature = 3700.0;
    let chamber_pressure = 2.0e7;
    let throat_area = 0.04;
    let gas = CombustionProducts::new(
      stagnation_temperature,
      8.0 / gas_constant,
      gamma,
      8.0,
    )
    .unwrap();
    let velocity_scale =
      characteristic_velocity(gas_constant, stagnation_temperature, gamma);
    assert_relative(velocity_scale, gas.characteristic_velocity(), 1.0e-14);
    for expansion_ratio in [1.0, 3.0, 34.34, 120.0]
    {
      let nozzle = expansion(expansion_ratio, gamma);
      let mach = nozzle.exit_mach_number();
      let pressure = nozzle.exit_pressure_ratio() * chamber_pressure;
      let temperature =
        stagnation_temperature / (1.0 + 0.5 * (gamma - 1.0) * mach * mach);
      let density = pressure / (gas_constant * temperature);
      let velocity = mach * (gamma * gas_constant * temperature).sqrt();
      let exit_radius = (expansion_ratio * throat_area / PI).sqrt();
      for ambient_pressure in [0.0, 2.0e4, 101325.0]
      {
        let stress =
          density * velocity * velocity + pressure - ambient_pressure;
        let rings = 50;
        let width = exit_radius / rings as f64;
        let (mut mass_flow, mut force) = (0.0, 0.0);
        for ring in 0..rings
        {
          let radius = (ring as f64 + 0.5) * width;
          let area = 2.0 * PI * radius * width;
          mass_flow += density * velocity * area;
          force += stress * area;
        }
        let scale = chamber_pressure * throat_area;
        let coefficient =
          nozzle.thrust_coefficient(1.0, ambient_pressure / chamber_pressure);
        assert_relative(coefficient * scale, force, 1.0e-12);
        assert_relative(scale / velocity_scale, mass_flow, 1.0e-12);
        assert_relative(
          forward_restriction_mass_flow(
            &gas,
            throat_area,
            chamber_pressure,
            stagnation_temperature,
            ambient_pressure,
          ),
          mass_flow,
          1.0e-12,
        );
        assert_relative(
          specific_impulse(coefficient, velocity_scale),
          force / (mass_flow * 9.80665),
          1.0e-12,
        );
      }
    }
  }

  /// Eq. (2.7): the thrust a longer nozzle adds is the pressure on its added
  /// wall. Simpson's rule in the Mach number, d ln eps / dM = (M^2 - 1)/(M T).
  #[test]
  fn vacuum_thrust_grows_by_the_wall_pressure_integral()
  {
    for gamma in HEAT_CAPACITY_RATIOS
    {
      let exit = 5.0;
      let integrand = |mach: f64| {
        static_to_stagnation_pressure_ratio(mach, gamma)
          * area_ratio_at_mach(mach, gamma)
          * (mach * mach - 1.0)
          / (mach * (1.0 + 0.5 * (gamma - 1.0) * mach * mach))
      };
      let intervals = 2000;
      let width = (exit - 1.0) / intervals as f64;
      let mut integral = integrand(1.0) + integrand(exit);
      for index in 1..intervals
      {
        let weight = if index % 2 == 1 { 4.0 } else { 2.0 };
        integral += weight * integrand(1.0 + index as f64 * width);
      }
      integral *= width / 3.0;
      let growth = vacuum_thrust_coefficient(exit, gamma)
        - vacuum_thrust_coefficient(1.0, gamma);
      assert_relative(growth, integral, 1.0e-10);
    }
  }

  /// Eq. (2.8) by central differences, away from and at the optimum.
  #[test]
  fn thrust_slope_with_area_is_exit_minus_ambient_pressure()
  {
    let ambient = 3.0e-3;
    for gamma in HEAT_CAPACITY_RATIOS
    {
      for ratio in [4.0, 34.34, 80.0]
      {
        let step = 1.0e-3 * ratio;
        let coefficient = |ratio: f64| {
          expansion(ratio, gamma).thrust_coefficient(1.0, ambient)
        };
        let slope = (coefficient(ratio + step) - coefficient(ratio - step))
          / (2.0 * step);
        let exit = expansion(ratio, gamma).exit_pressure_ratio();
        assert!((slope - (exit - ambient)).abs() < 3.0e-6 * exit);
      }
    }
  }

  #[test]
  fn matched_exit_pressure_is_stationary_and_maximal()
  {
    for gamma in HEAT_CAPACITY_RATIOS
    {
      for ambient in [0.05, 3.3775e-3, 1.0e-4]
      {
        let matched = matched(ambient, gamma);
        let optimum = matched.thrust_coefficient(1.0, ambient);
        let at = |factor: f64| {
          expansion(factor * matched.expansion_ratio(), gamma)
            .thrust_coefficient(1.0, ambient)
        };
        assert_relative(at(1.0), optimum, 1.0e-13);
        let step = 1.0e-3;
        let (above, below) = (at(1.0 + step), at(1.0 - step));
        let slope = (above - below) / (2.0 * step);
        let curvature = (above - 2.0 * at(1.0) + below) / (step * step);
        // stationary: the slope is of second order in the step
        assert!(slope.abs() < 3.0 * step * step * curvature.abs());
        // eps^2 d2C/deps2 = -pi eps gamma M^2/(M^2 - 1), Eqs. (2.2) and (2.8)
        let mach_squared = matched.exit_mach_number().powi(2);
        let expected = -ambient * matched.expansion_ratio() * gamma
          * mach_squared
          / (mach_squared - 1.0);
        assert_relative(curvature, expected, 1.0e-3);
        for factor in [0.6, 0.8, 0.99, 1.01, 1.3, 4.0]
        {
          assert!(at(factor) < optimum);
        }
      }
    }
  }

  /// At the critical pressure ratio the matched nozzle is a bare throat, and
  /// `new` accepts the area ratio it reports.
  #[test]
  fn an_expansion_matched_at_the_critical_ratio_is_a_bare_throat()
  {
    for index in 1..4000
    {
      let gamma = 1.0 + 1.0e-3 * index as f64;
      let throat = matched(critical_pressure_ratio(gamma), gamma);
      let (mach, area_ratio) =
        (throat.exit_mach_number(), throat.expansion_ratio());
      assert!((1.0..1.0 + 1.0e-6).contains(&mach));
      assert!((1.0..1.0 + 1.0e-12).contains(&area_ratio));
      assert!(NozzleExpansion::new(area_ratio, gamma).is_ok());
    }
  }

  fn limit_of_vacuum_thrust(gamma: f64) -> f64
  {
    flow_function(gamma) * (2.0 * gamma / (gamma - 1.0)).sqrt()
  }

  #[test]
  fn limits_of_a_bare_throat_and_of_an_infinite_nozzle()
  {
    for gamma in HEAT_CAPACITY_RATIOS
    {
      let critical = critical_pressure_ratio(gamma);
      let throat = expansion(1.0, gamma);
      assert_eq!(throat.exit_mach_number(), 1.0);
      assert_relative(throat.exit_pressure_ratio(), critical, 1.0e-14);
      assert_relative(
        throat.vacuum_thrust_coefficient(),
        (1.0 + gamma) * critical,
        1.0e-14,
      );
      // c* is the stagnation pressure over the mass flux of the sonic throat
      let gas_constant = 375.0;
      let temperature = 3700.0 * 2.0 / (gamma + 1.0);
      let speed_of_sound = (gamma * gas_constant * temperature).sqrt();
      let mass_flux = critical / (gas_constant * temperature) * speed_of_sound;
      assert_relative(
        characteristic_velocity(gas_constant, 3700.0, gamma) * mass_flux,
        1.0,
        1.0e-14,
      );
      // the velocity falls short of its limit by about 1 / ((gamma - 1) M^2)
      assert_relative(
        vacuum_thrust_coefficient(1.0e6, gamma),
        limit_of_vacuum_thrust(gamma),
        1.0e-9,
      );
    }
    assert!((limit_of_vacuum_thrust(1.2) - 2.24658).abs() < 5.0e-6);
  }

  #[test]
  fn unchoked_flow_meets_choked_flow_and_vanishes_without_overpressure()
  {
    for gamma in HEAT_CAPACITY_RATIOS
    {
      let critical = critical_pressure_ratio(gamma);
      let fraction = unchoked_mass_flow_fraction(critical, gamma);
      assert_relative(fraction, 1.0, 1.0e-14);
      assert_relative(
        unchoked_thrust_coefficient(critical, gamma),
        vacuum_thrust_coefficient(1.0, gamma) - critical,
        1.0e-13,
      );
      assert_eq!(unchoked_mass_flow_fraction(1.0, gamma), 0.0);
      assert_eq!(unchoked_thrust_coefficient(1.0, gamma), 0.0);
      // the incompressible jet, 2 (p_c - p_a) A_t
      let gauge = 1.0e-6;
      let jet = unchoked_thrust_coefficient(1.0 - gauge, gamma);
      assert_relative(jet, 2.0 * gauge, 2.0e-6);
      // a few units in the last place below equal pressures
      for units in 1..200
      {
        let ratio = 1.0 - units as f64 * 0.5 * f64::EPSILON;
        let fraction = unchoked_mass_flow_fraction(ratio, gamma);
        let coefficient = unchoked_thrust_coefficient(ratio, gamma);
        assert!((0.0..1.0e-5).contains(&fraction));
        assert!((0.0..1.0e-12).contains(&coefficient));
      }
    }
  }

  #[test]
  fn unchoked_mass_flow_is_that_of_the_restriction_module()
  {
    let (gamma, temperature, pressure, area) = (1.25, 3000.0, 3.0e5, 0.01);
    let gas =
      CombustionProducts::with_si_gas_constant(temperature, 0.022, gamma)
        .unwrap();
    let scale = pressure * area;
    for ratio in [0.6_f64, 0.75, 0.9, 0.999]
    {
      let expected = forward_restriction_mass_flow(
        &gas,
        area,
        pressure,
        temperature,
        ratio * pressure,
      );
      assert_relative(
        unchoked_mass_flow_fraction(ratio, gamma) * scale
          / gas.characteristic_velocity(),
        expected,
        1.0e-13,
      );
      // thrust is mass flow times the velocity of Sutton Eq. 3-16 at p_a
      let velocity = (2.0 * gamma / (gamma - 1.0)
        * gas.specific_gas_constant()
        * temperature
        * (1.0 - ratio.powf((gamma - 1.0) / gamma)))
      .sqrt();
      assert_relative(
        unchoked_thrust_coefficient(ratio, gamma) * scale,
        expected * velocity,
        1.0e-12,
      );
    }
  }

  /// The solid motor's thrust is this one with a momentum factor of 1, full or
  /// unchoked. It has no separation.
  #[test]
  fn thrust_is_that_of_the_solid_rocket_motor_module()
  {
    let (gamma, temperature, pressure, area) = (1.2, 3000.0, 1.0e7, 0.01);
    let gas =
      CombustionProducts::with_si_gas_constant(temperature, 0.022, gamma)
        .unwrap();
    let thrust = |exit_area: f64, ambient: f64| {
      ideal_thrust(&gas, 1.0, area, exit_area, pressure, temperature, ambient)
    };
    for ratio in [1.0, 6.0, 34.34]
    {
      let nozzle = expansion(ratio, gamma);
      for ambient in [0.0, 0.01, 0.1]
      {
        let coefficient = nozzle.thrust_coefficient(1.0, ambient);
        assert_relative(
          coefficient * pressure * area,
          thrust(ratio * area, ambient * pressure),
          1.0e-12,
        );
      }
    }
    for ambient in [0.6, 0.8, 0.99]
    {
      let coefficient = unchoked_thrust_coefficient(ambient, gamma);
      assert_relative(
        coefficient * pressure * area,
        thrust(6.0 * area, ambient * pressure),
        1.0e-12,
      );
    }
  }

  #[test]
  fn momentum_factor_and_efficiency_are_inverse()
  {
    let nozzle = expansion(80.0, 1.2);
    assert_relative(nozzle.efficiency_from_momentum_factor(1.0), 1.0, 1.0e-15);
    for factor in [0.6, 0.95, 0.983, 1.0]
    {
      let efficiency = nozzle.efficiency_from_momentum_factor(factor);
      assert!(efficiency >= factor);
      let inverse = nozzle.momentum_factor_from_efficiency(efficiency);
      assert_relative(inverse, factor, 1.0e-14);
    }
  }

  /// Sutton Examples 3-3 (pp. 60-61), 3-4 (p. 66), 3-6 (pp. 71-72) and 3-7
  /// (pp. 88-89), to the digits printed.
  #[test]
  fn worked_examples_of_sutton_chapter_3()
  {
    let close = |computed: f64, printed: f64, half_digit: f64| {
      assert!((computed - printed).abs() < half_digit, "{computed} {printed}");
    };
    // 3-3: 5000 N at 25 km, k = 1.2, R = 360, T = 2800 K, 2.039 MPa, 2.549 kPa
    let nozzle = matched(1.0 / 800.0, 1.2);
    close(nozzle.expansion_ratio(), 60.0, 0.5);
    let coefficient = nozzle.thrust_coefficient(1.0, 1.0 / 800.0);
    let velocity = characteristic_velocity(360.0, 2800.0, 1.2) * coefficient;
    close(velocity, 2851.0, 0.5);
    close(5000.0 / velocity, 1.754, 5.0e-4);
    close(5000.0 / (coefficient * 2.039e6) * 1.0e4, 13.32, 5.0e-3);

    // 3-4: eps = 6, k = 1.3, 20 atm, against 1 atm, 0.26151 atm, and vacuum
    let nozzle = expansion(6.0, 1.3);
    let exit = nozzle.exit_pressure_ratio();
    close(exit, 0.0198, 5.0e-5);
    for (ambient, printed) in
      [(1.0 / 20.0, 1.33), (0.26151 / 20.0, 1.56), (exit, 1.52), (0.0, 1.63)]
    {
      close(nozzle.thrust_coefficient(1.0, ambient), printed, 5.0e-3);
    }

    // 3-6: eps = 10, k = 1.2; the table, not the 1.48 of the text
    let nozzle = expansion(10.0, 1.2);
    for (inverse_ratio, printed) in
      [(44.93, 1.52), (42.18, 1.505), (68.03, 1.60), (f64::INFINITY, 1.74)]
    {
      let coefficient = nozzle.thrust_coefficient(1.0, 1.0 / inverse_ratio);
      close(coefficient, printed, 5.0e-3);
    }

    // 3-7: k = 1.23, pressure ratio 20.4, optimum expansion
    let nozzle = matched(1.0 / 20.4, 1.23);
    close(nozzle.thrust_coefficient(1.0, 1.0 / 20.4), 1.405, 5.0e-4);
  }

  /// Humble's helium thruster (pp. 141-145): gamma 1.66, eps 25, lambda 0.98,
  /// c* 1085.608 m/s, 0.02333437 kg/s, thrust 39.6755 N in vacuum. Humble puts
  /// lambda on the pressure term too (Eq. 5.11), and its exit Mach number of
  /// 7.0157 is a rounded root: the root is 7.0252.
  #[test]
  fn worked_thruster_of_humble_chapter_3()
  {
    let nozzle = expansion(25.0, 1.66);
    assert_relative(nozzle.exit_mach_number(), 7.0157, 1.5e-3);
    assert!((nozzle.exit_pressure_ratio() - 7.7e-4).abs() < 5.0e-6);
    let scale = 0.02333437 * 1085.608;
    let as_printed = 0.98 * nozzle.vacuum_thrust_coefficient() * scale;
    assert_relative(as_printed, 39.6755, 1.0e-4);
    let on_momentum_only = nozzle.thrust_coefficient(0.98, 0.0) * scale;
    assert_relative(on_momentum_only, 39.6755, 3.0e-4);
  }

  #[test]
  fn construction_rejects_what_has_no_expansion()
  {
    use NozzleError::*;
    let (infinity, nan) = (f64::INFINITY, f64::NAN);
    for (ratio, gamma, error) in [
      (10.0, 1.0, HeatCapacityRatioNotAboveOne),
      (10.0, nan, HeatCapacityRatioNotAboveOne),
      (10.0, infinity, HeatCapacityRatioNotAboveOne),
      (0.999, 1.2, InvalidExpansionRatio),
      (nan, 1.2, InvalidExpansionRatio),
      (infinity, 1.2, InvalidExpansionRatio),
    ]
    {
      assert_eq!(NozzleExpansion::new(ratio, gamma), Err(error));
    }
    for (ratio, gamma, error) in [
      (0.01, 1.0, HeatCapacityRatioNotAboveOne),
      (0.0, 1.2, PressureRatioNotSupersonic),
      (0.6, 1.2, PressureRatioNotSupersonic),
      (nan, 1.2, PressureRatioNotSupersonic),
    ]
    {
      assert_eq!(NozzleExpansion::matched_to_ambient(ratio, gamma), Err(error));
    }
  }

  #[test]
  fn extreme_but_legal_expansions_stay_consistent()
  {
    for gamma in [1.02, 1.1, 1.4, 3.0]
    {
      for ratio in [1.0 + 1.0e-9, 1.001, 1.0e3, 1.0e5]
      {
        let nozzle = expansion(ratio, gamma);
        let mach = nozzle.exit_mach_number();
        assert!(mach > 1.0);
        assert_relative(area_ratio_at_mach(mach, gamma), ratio, 1.0e-12);
        let vacuum = nozzle.vacuum_thrust_coefficient();
        assert!(vacuum < limit_of_vacuum_thrust(gamma));
      }
    }
    let single = NozzleExpansion::new(34.34_f32, 1.2_f32).unwrap();
    assert!((single.exit_mach_number() - 4.133014).abs() < 1.0e-5);
    assert!((single.vacuum_thrust_coefficient() - 1.871268).abs() < 1.0e-5);
  }
}
