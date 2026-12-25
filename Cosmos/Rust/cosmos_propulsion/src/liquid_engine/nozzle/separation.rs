//! Where an over-expanded stream leaves the wall, and the thrust that is left.
//!
//! A separation law gives the wall pressure at the separation station over the
//! ambient pressure. The sources differ by nearly a factor of two (section 4 of
//! the note), so a law is always an argument, never a default. The laws are for
//! the wall; the pressure used here is the one-dimensional one, which in a bell
//! is below it. So separation comes out early.
//!
//! Sutton 9e pp. 68-69; Humble p. 115; NASA TM-77396; Stark's dissertation. C++
//! twin: `Propulsion/LiquidRocketEngine/Nozzle/Separation.h`.

use cosmos_numerical::field::RealField;

use super::performance::mach_number_at_pressure_ratio;
use super::NozzleError;
use crate::solid_rocket_motor::combustion_products::critical_pressure_ratio;
use crate::solid_rocket_motor::compressible_flow::{
  area_ratio_at_mach, static_to_stagnation_pressure_ratio,
};

/// Summerfield's separation over ambient pressure, NASA TM-77396 Eq. 7 (p. 37),
/// for chamber over ambient pressures of about 15 to 20.
pub const SUMMERFIELD_PRESSURE_RATIO: f64 = 0.4;

/// Schmucker's law (1.88 M - 1)^(-0.64), NASA TM-77396 Eq. 11 (p. 38).
pub const SCHMUCKER_MACH_COEFFICIENT: f64 = 1.88;
pub const SCHMUCKER_EXPONENT: f64 = 0.64;

/// Newton steps for the separation Mach number. Six reach round-off for gamma
/// of 1.1 and above, seven for 1.02: the table in section 4.2 of the note.
pub const SEPARATION_NEWTON_STEPS: usize = 8;

/// The law p_s / p_a = coefficient * M_s^(-mach_exponent), Eq. (4.1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeparationCriterion<T: RealField>
{
  /// Separation over ambient pressure at Mach 1, in (0, 1].
  pub coefficient: T,
  /// In [0, 1]; 0 is a constant pressure ratio.
  pub mach_exponent: T,
}

impl<T: RealField> SeparationCriterion<T>
{
  pub fn new(coefficient: T, mach_exponent: T) -> Result<Self, NozzleError>
  {
    let one = T::one();
    let zero = T::zero();
    if !(coefficient > zero
      && coefficient <= one
      && mach_exponent >= zero
      && mach_exponent <= one)
    {
      return Err(NozzleError::InvalidSeparationCriterion);
    }
    Ok(Self { coefficient, mach_exponent })
  }

  /// p_s / p_a constant, in (0, 1]. Humble's rule is 1 / 2.75 (p. 115).
  pub fn constant_pressure_ratio(pressure_ratio: T) -> Result<Self, NozzleError>
  {
    Self::new(pressure_ratio, T::zero())
  }

  /// p_s / p_a = 0.4.
  pub fn summerfield() -> Self
  {
    Self {
      coefficient: T::from_f64(SUMMERFIELD_PRESSURE_RATIO),
      mach_exponent: T::zero(),
    }
  }

  /// p_s / p_a = 1 / M_s: Stark, DLR dissertation, Eq. 5.1 (p. 111), measured
  /// for turbulent separation in bells above wall Mach 2.5. Below that it is an
  /// extrapolation, and it fails for cones wider than 10 degrees (p. 123).
  pub fn stark() -> Self
  {
    Self { coefficient: T::one(), mach_exponent: T::one() }
  }
}

/// Separation over ambient pressure at a separation Mach number, Eq. (4.1).
pub fn separation_pressure_ratio<T: RealField>(
  criterion: &SeparationCriterion<T>,
  mach_number: T,
) -> T
{
  criterion.coefficient * mach_number.power(-criterion.mach_exponent)
}

/// Schmucker's separation over ambient pressure, drawn through averaged
/// measurements at Mach 2.9 to 4.7. Above 1, so meaningless, below Mach 1.064.
/// For design comparisons; the flight engine does not take it.
pub fn schmucker_pressure_ratio<T: RealField>(mach_number: T) -> T
{
  (T::from_f64(SCHMUCKER_MACH_COEFFICIENT) * mach_number - T::one())
    .power(-T::from_f64(SCHMUCKER_EXPONENT))
}

/// Static pressure behind over ahead of a normal shock at Mach number >= 1,
/// Eq. (4.6): the most a steady stream can be compressed.
pub fn normal_shock_pressure_ratio<T: RealField>(
  mach_number: T,
  heat_capacity_ratio: T,
) -> T
{
  let gamma = heat_capacity_ratio;
  let one = T::one();
  one + T::from_f64(2.0) * gamma / (gamma + one)
    * (mach_number * mach_number - one)
}

/// The Mach number at which the stream meets the law: the root M_s >= 1 of
/// pi(M) = (p_s / p_a)(M) * p_a / p_c, Eq. (4.2), which exists and is unique
/// when coefficient * p_a / p_c <= pi*.
///
/// Newton in ln M on a decreasing concave function, from the closed-form Mach
/// number at coefficient * p_a / p_c: the first step lands at or beyond the
/// root, the rest return to it monotonically. A fixed number of steps.
pub fn separation_mach_number<T: RealField>(
  criterion: &SeparationCriterion<T>,
  ambient_pressure_ratio: T,
  heat_capacity_ratio: T,
) -> T
{
  let gamma = heat_capacity_ratio;
  let one = T::one();
  let two = T::from_f64(2.0);
  let exponent = gamma / (gamma - one);
  let target = criterion.coefficient * ambient_pressure_ratio;
  let logarithm_of_target = target.natural_logarithm();
  let mut logarithm_of_mach =
    mach_number_at_pressure_ratio(target, gamma).natural_logarithm();
  for _ in 0..SEPARATION_NEWTON_STEPS
  {
    let mach_squared = (two * logarithm_of_mach).exponential();
    let temperature_ratio = one + (gamma - one) / two * mach_squared;
    let value = criterion.mach_exponent * logarithm_of_mach
      - exponent * temperature_ratio.natural_logarithm()
      - logarithm_of_target;
    let slope =
      criterion.mach_exponent - gamma * mach_squared / temperature_ratio;
    logarithm_of_mach = logarithm_of_mach - value / slope;
  }
  logarithm_of_mach.exponential()
}

/// The largest ambient over chamber pressure at which a choked nozzle still
/// flows full to its exit Mach number, Eq. (4.3).
pub fn separation_onset_pressure_ratio<T: RealField>(
  criterion: &SeparationCriterion<T>,
  exit_mach_number: T,
  heat_capacity_ratio: T,
) -> T
{
  let exit_pressure_ratio =
    static_to_stagnation_pressure_ratio(exit_mach_number, heat_capacity_ratio);
  (exit_pressure_ratio / separation_pressure_ratio(criterion, exit_mach_number))
    .minimum(critical_pressure_ratio(heat_capacity_ratio))
}

/// Thrust over p_c A_t of a stream that leaves the wall at Mach number M_s,
/// eps_s (pi_s (1 + lambda gamma M_s^2) - p_a / p_c), Eq. (4.4): a nozzle cut
/// at the separation station, with ambient pressure on the wall beyond it. The
/// momentum factor lambda is delivered over ideal axial momentum.
pub fn separated_thrust_coefficient<T: RealField>(
  separation_mach_number: T,
  momentum_factor: T,
  ambient_pressure_ratio: T,
  heat_capacity_ratio: T,
) -> T
{
  let mach = separation_mach_number;
  let gamma = heat_capacity_ratio;
  area_ratio_at_mach(mach, gamma)
    * (static_to_stagnation_pressure_ratio(mach, gamma)
      * (T::one() + momentum_factor * gamma * mach * mach)
      - ambient_pressure_ratio)
}

/// Whether the law asks for no more than a normal shock at every station a
/// choked nozzle can produce, Eq. (4.7). One check at the lowest separation
/// Mach number covers all. Stark's law meets the bound with equality at Mach 1,
/// so the comparison allows the square root of the machine epsilon. The root is
/// no less than one, but near gamma = 1 rounding can put it below.
pub fn admitted_by_normal_shock<T: RealField>(
  criterion: &SeparationCriterion<T>,
  heat_capacity_ratio: T,
) -> bool
{
  let gamma = heat_capacity_ratio;
  let one = T::one();
  let mach =
    separation_mach_number(criterion, critical_pressure_ratio(gamma), gamma)
      .maximum(one);
  separation_pressure_ratio(criterion, mach)
    * normal_shock_pressure_ratio(mach, gamma)
    >= one - T::machine_epsilon().square_root()
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::liquid_engine::nozzle::divergence::conical_divergence_factor;
  use crate::liquid_engine::nozzle::performance::{
    unchoked_thrust_coefficient, vacuum_thrust_coefficient, NozzleExpansion,
  };

  const HEAT_CAPACITY_RATIOS: [f64; 6] = [1.02, 1.1, 1.2, 1.3, 1.4, 5.0 / 3.0];

  fn laws() -> [SeparationCriterion<f64>; 4]
  {
    [
      SeparationCriterion::summerfield(),
      SeparationCriterion::stark(),
      SeparationCriterion::constant_pressure_ratio(1.0 / 2.75).unwrap(),
      SeparationCriterion::new(0.7, 0.5).unwrap(),
    ]
  }

  fn pressure(mach: f64, gamma: f64) -> f64
  {
    static_to_stagnation_pressure_ratio(mach, gamma)
  }

  fn assert_relative(computed: f64, expected: f64, tolerance: f64)
  {
    assert!(
      (computed / expected - 1.0).abs() < tolerance,
      "{computed:e} against {expected:e}"
    );
  }

  #[test]
  fn laws_have_the_published_values()
  {
    let summerfield = SeparationCriterion::<f64>::summerfield();
    let stark = SeparationCriterion::<f64>::stark();
    for mach in [2.5, 3.0, 4.5]
    {
      assert_eq!(separation_pressure_ratio(&summerfield, mach), 0.4);
      let ratio = separation_pressure_ratio(&stark, mach);
      assert!((ratio - 1.0 / mach).abs() < 1.0e-16);
    }
    // evaluated by hand from (1.88 M - 1)^(-0.64)
    assert!((schmucker_pressure_ratio(3.0_f64) - 0.374480).abs() < 1.0e-6);
    assert!((schmucker_pressure_ratio(4.5_f64) - 0.276342).abs() < 1.0e-6);
    let unity = schmucker_pressure_ratio(2.0_f64 / 1.88);
    assert!((unity - 1.0).abs() < 1.0e-14);
    // Sutton's range of 10 to 40 % (p. 68) holds all three at rocket exits
    for mach in [3.0, 4.0, 5.0]
    {
      for ratio in [
        0.4,
        separation_pressure_ratio(&stark, mach),
        schmucker_pressure_ratio(mach),
      ]
      {
        assert!((0.1..=0.4).contains(&ratio));
      }
    }
  }

  #[test]
  fn construction_rejects_laws_outside_their_domain()
  {
    let small = 1.0e-9;
    for (coefficient, exponent) in [
      (0.0, 0.0),
      (-0.4, 0.0),
      (1.0 + small, 0.0),
      (f64::NAN, 0.0),
      (0.4, -small),
      (0.4, 1.0 + small),
      (0.4, f64::NAN),
    ]
    {
      assert_eq!(
        SeparationCriterion::new(coefficient, exponent),
        Err(NozzleError::InvalidSeparationCriterion)
      );
    }
    for (coefficient, exponent) in [(small, 0.0), (1.0, 0.0), (1.0, 1.0)]
    {
      assert!(SeparationCriterion::new(coefficient, exponent).is_ok());
    }
  }

  /// The root of the law by bisection between Mach 1 and a million.
  fn station_by_bisection(
    law: &SeparationCriterion<f64>,
    ambient: f64,
    gamma: f64,
  ) -> f64
  {
    let (mut lower, mut upper) = (1.0_f64, 1.0e6_f64);
    for _ in 0..200
    {
      let middle = (lower * upper).sqrt();
      let target = separation_pressure_ratio(law, middle) * ambient;
      if pressure(middle, gamma).ln() > target.ln()
      {
        lower = middle;
      }
      else
      {
        upper = middle;
      }
    }
    lower
  }

  /// The root satisfies the law, is not below Mach 1, and is the root an
  /// independent bisection finds.
  #[test]
  fn separation_station_solves_the_law()
  {
    for gamma in HEAT_CAPACITY_RATIOS
    {
      let critical = critical_pressure_ratio(gamma);
      let tolerance = if gamma < 1.1 { 5.0e-12 } else { 2.0e-13 };
      for law in laws()
      {
        for index in 0..60
        {
          let ambient = critical * 10.0_f64.powf(-0.15 * index as f64);
          let mach = separation_mach_number(&law, ambient, gamma);
          assert!(mach > 1.0 - tolerance);
          let expected = station_by_bisection(&law, ambient, gamma);
          assert_relative(mach, expected, tolerance);
        }
      }
    }
  }

  /// Just below choking Newton starts farthest from the root of Stark's law, in
  /// steps, and for gamma near one the slope there is small. Six steps leave
  /// 5e-8 for gamma 1.02 and 2e-6 for 1.01. What eight leave is conditioning,
  /// an error of the logarithms over the slope (gamma - 1) / (gamma + 1).
  #[test]
  fn eight_newton_steps_are_enough_just_below_choking()
  {
    let law = SeparationCriterion::stark();
    for (gamma, tolerance) in
      [(1.01, 2.0e-11), (1.02, 5.0e-12), (1.1, 2.0e-13), (1.4, 2.0e-14)]
    {
      let critical = critical_pressure_ratio(gamma);
      for index in 1..60
      {
        let ambient = critical * (1.0 - 10.0_f64.powf(-0.1 * index as f64));
        let mach = separation_mach_number(&law, ambient, gamma);
        let expected = station_by_bisection(&law, ambient, gamma);
        assert_relative(mach, expected, tolerance);
      }
    }
  }

  /// References: SciPy 1.18.1, brentq on Eq. (4.2), gamma 1.2, lambda 0.98.
  /// Columns: law, p_a / p_c, M_s, eps_s, C_F.
  #[test]
  fn separation_station_and_thrust_match_an_independent_root_finder()
  {
    let stark = SeparationCriterion::<f64>::stark();
    let summerfield = SeparationCriterion::<f64>::summerfield();
    for (law, ambient, mach, area_ratio, coefficient) in [
      (stark, 0.01, 4.162295687572, 35.814796475727, 1.480981861379),
      (stark, 0.05, 3.154776045114, 8.382437997917, 1.268680457147),
      (stark, 0.3, 1.896958149626, 1.692287977091, 0.892503816151),
      (summerfield, 0.01, 3.885745027898, 24.042388259664, 1.563374661130),
      (summerfield, 0.3, 2.058805976758, 2.008207890182, 0.839757856203),
    ]
    {
      let computed = separation_mach_number(&law, ambient, 1.2);
      assert_relative(computed, mach, 1.0e-12);
      assert_relative(area_ratio_at_mach(computed, 1.2), area_ratio, 1.0e-11);
      let thrust = separated_thrust_coefficient(computed, 0.98, ambient, 1.2);
      assert_relative(thrust, coefficient, 1.0e-12);
    }
  }

  /// At the onset the station is the exit, so the thrust has no jump.
  #[test]
  fn thrust_is_continuous_where_separation_begins()
  {
    for gamma in HEAT_CAPACITY_RATIOS
    {
      for law in laws()
      {
        for expansion_ratio in [5.0, 34.34, 80.0]
        {
          let nozzle = NozzleExpansion::new(expansion_ratio, gamma).unwrap();
          let exit = nozzle.exit_mach_number();
          let onset = separation_onset_pressure_ratio(&law, exit, gamma);
          assert!(onset < critical_pressure_ratio(gamma));
          let mach = separation_mach_number(&law, onset, gamma);
          assert_relative(mach, exit, 1.0e-11);
          let separated =
            separated_thrust_coefficient(mach, 0.98, onset, gamma);
          let attached = nozzle.thrust_coefficient(0.98, onset);
          assert_relative(separated, attached, 1.0e-11);
          // further over-expansion moves the station upstream
          assert!(separation_mach_number(&law, 1.01 * onset, gamma) < mach);
        }
      }
    }
  }

  /// Stark's law reaches Mach 1 as the throat unchokes; a constant ratio does
  /// not, and leaves the jump stated in section 4.4 of the note.
  #[test]
  fn thrust_at_the_choking_boundary()
  {
    let at_choking = |law: SeparationCriterion<f64>, gamma: f64| {
      let critical = critical_pressure_ratio(gamma);
      let mach = separation_mach_number(&law, critical, gamma);
      (mach, separated_thrust_coefficient(mach, 1.0, critical, gamma))
    };
    for gamma in HEAT_CAPACITY_RATIOS
    {
      let critical = critical_pressure_ratio(gamma);
      let unchoked = unchoked_thrust_coefficient(critical, gamma);
      let (mach, separated) = at_choking(SeparationCriterion::stark(), gamma);
      assert_relative(mach, 1.0, 1.0e-12);
      assert_relative(separated, unchoked, 1.0e-12);
    }
    let (_, separated) = at_choking(SeparationCriterion::summerfield(), 1.2);
    let unchoked =
      unchoked_thrust_coefficient(critical_pressure_ratio(1.2_f64), 1.2);
    assert!((separated - 0.585).abs() < 5.0e-4);
    assert!((unchoked - 0.677).abs() < 5.0e-4);
  }

  /// Eq. (4.5): what separation adds is the ambient pressure minus the wall
  /// pressure, over the wall it frees. Simpson's rule in the Mach number.
  #[test]
  fn separation_adds_the_pressure_deficit_of_the_freed_wall()
  {
    let gamma = 1.2;
    let nozzle = NozzleExpansion::new(80.0, gamma).unwrap();
    let exit = nozzle.exit_mach_number();
    let mut separated = 0;
    for law in laws()
    {
      for ambient in [0.005, 0.02, 0.1]
      {
        let start = separation_mach_number(&law, ambient, gamma);
        if start >= exit
        {
          continue;
        }
        separated += 1;
        let integrand = |mach: f64| {
          (ambient - pressure(mach, gamma))
            * area_ratio_at_mach(mach, gamma)
            * (mach * mach - 1.0)
            / (mach * (1.0 + 0.5 * (gamma - 1.0) * mach * mach))
        };
        let intervals = 2000;
        let width = (exit - start) / intervals as f64;
        let mut integral = integrand(start) + integrand(exit);
        for index in 1..intervals
        {
          let weight = if index % 2 == 1 { 4.0 } else { 2.0 };
          integral += weight * integrand(start + index as f64 * width);
        }
        integral *= width / 3.0;
        let gain = separated_thrust_coefficient(start, 1.0, ambient, gamma)
          - nozzle.thrust_coefficient(1.0, ambient);
        assert!(gain > 0.0);
        assert!((gain - integral).abs() < 1.0e-9);
      }
    }
    assert_eq!(separated, 12);
  }

  /// The normal shock conserves mass, momentum and total temperature.
  #[test]
  fn normal_shock_satisfies_the_jump_conditions()
  {
    for gamma in HEAT_CAPACITY_RATIOS
    {
      assert_eq!(normal_shock_pressure_ratio(1.0, gamma), 1.0);
      let temperature = |mach: f64| 1.0 + 0.5 * (gamma - 1.0) * mach * mach;
      let flux = |mach: f64| mach * temperature(mach).sqrt();
      let impulse = |mach: f64| 1.0 + gamma * mach * mach;
      for ahead in [1.2_f64, 2.0, 4.5, 10.0]
      {
        let behind = (temperature(ahead)
          / (gamma * ahead * ahead - 0.5 * (gamma - 1.0)))
          .sqrt();
        assert!(behind < 1.0);
        let ratio = normal_shock_pressure_ratio(ahead, gamma);
        assert_relative(ratio * flux(behind), flux(ahead), 1.0e-13);
        assert_relative(ratio * impulse(behind), impulse(ahead), 1.0e-13);
      }
    }
  }

  /// The smallest constant ratio a normal shock admits, from SciPy 1.18.1
  /// (brentq on kappa Psi(M(kappa pi*)) = 1).
  #[test]
  fn a_constant_ratio_has_a_smallest_admissible_value()
  {
    for (gamma, smallest) in [
      (1.1, 0.256802),
      (1.2, 0.232241),
      (1.4, 0.191194),
      (5.0 / 3.0, 0.149229),
    ]
    {
      let admitted = |ratio: f64| {
        let law = SeparationCriterion::constant_pressure_ratio(ratio).unwrap();
        admitted_by_normal_shock(&law, gamma)
      };
      assert!(admitted(smallest + 2.0e-6));
      assert!(!admitted(smallest - 2.0e-6));
    }
    let single = SeparationCriterion::<f32>::stark();
    for gamma in [1.001, 1.02, 1.1, 1.2, 1.4, 5.0 / 3.0, 3.0]
    {
      assert!(admitted_by_normal_shock(&SeparationCriterion::stark(), gamma));
      assert!(admitted_by_normal_shock(&single, gamma as f32));
    }
    // the root is nearly double as gamma tends to one, and loses its digits
    assert!(admitted_by_normal_shock(&SeparationCriterion::stark(), 1.0001));
  }

  /// With an admissible law and lambda >= 1/2 the separated thrust stays
  /// positive wherever it is positive at the choking boundary (section 4.5).
  #[test]
  fn separated_thrust_is_positive()
  {
    for gamma in HEAT_CAPACITY_RATIOS
    {
      let critical = critical_pressure_ratio(gamma);
      for law in laws()
      {
        assert!(admitted_by_normal_shock(&law, gamma));
        for index in 0..80
        {
          let ambient = critical * 10.0_f64.powf(-0.1 * index as f64);
          let mach = separation_mach_number(&law, ambient, gamma);
          let thrust = separated_thrust_coefficient(mach, 1.0, ambient, gamma);
          assert!(thrust > 0.0);
          assert!(thrust < vacuum_thrust_coefficient(mach, gamma));
        }
      }
    }
  }

  /// NASA SP-8039 Fig. 14 (p. 32) after Kalt and Badal: gamma 1.18, 15-degree
  /// cone, separation at p_s / p_a = (2/3) (p_a / p_c)^(1/5), its Eq. 32. The
  /// chart, read to about 0.005 in C_F, agrees where separation begins. Far
  /// beyond, a cut nozzle reads 4 to 8 % above it: the chart has the freed wall
  /// 4 to 10 % below ambient.
  #[test]
  fn cut_nozzle_against_a_published_chart()
  {
    let gamma = 1.18;
    let factor = conical_divergence_factor(15.0_f64.to_radians());
    // p_c / p_a, C_F at the onset, then the end of the curve: eps and C_F
    for (over_ambient, at_onset, area_ratio, at_end) in [
      (10.0_f64, 1.180, 20.9, 1.110),
      (14.0, 1.242, 30.1, 1.161),
      (20.0, 1.300, 51.9, 1.208),
      (30.0, 1.364, 89.3, 1.263),
      (50.0, 1.432, 99.2, 1.352),
      (70.0, 1.472, 99.9, 1.397),
      (100.0, 1.513, 99.9, 1.450),
    ]
    {
      let ambient = 1.0 / over_ambient;
      let law =
        SeparationCriterion::constant_pressure_ratio(ambient.powf(0.2) / 1.5)
          .unwrap();
      let mach = separation_mach_number(&law, ambient, gamma);
      let thrust = separated_thrust_coefficient(mach, factor, ambient, gamma);
      assert!((thrust - at_onset).abs() < 6.0e-3);
      let freed = area_ratio - area_ratio_at_mach(mach, gamma);
      let deficit = (thrust - at_end) / (ambient * freed);
      assert!((0.03..0.1).contains(&deficit), "{deficit}");
      assert!((0.04..0.085).contains(&(thrust / at_end - 1.0)));
    }
  }

  /// The Space Shuttle Main Engine: eps 77.5, and separation expected to begin
  /// at p_c / p_a of 148 to 153 (NASA TM-77396 p. 48). The one-dimensional
  /// exit pressure is below the lip pressure of the bell, so the model
  /// separates at a higher chamber pressure: early, never late.
  #[test]
  fn one_dimensional_pressure_separates_a_bell_early()
  {
    for (gamma, chamber_over_ambient) in [(1.2_f64, 234.7), (1.26, 279.3)]
    {
      let nozzle = NozzleExpansion::new(77.5, gamma).unwrap();
      let onset = separation_onset_pressure_ratio(
        &SeparationCriterion::stark(),
        nozzle.exit_mach_number(),
        gamma,
      );
      assert!((1.0 / onset - chamber_over_ambient).abs() < 0.1);
      assert!(1.0 / onset > 153.0);
    }
  }
}
