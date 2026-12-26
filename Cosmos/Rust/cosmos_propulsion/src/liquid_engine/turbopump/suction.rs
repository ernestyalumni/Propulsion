//! Net positive suction head, the speed it allows, and the inducer that sets
//! the limit: section 3 of the note.
//!
//! The liquid must reach the blades above its vapor pressure. On an inducer
//! blade the pressure falls below that of the inlet by `K` times the relative
//! dynamic pressure; head breaks down when the lowest pressure is the vapor
//! pressure. Cooling by vaporization, which helps hydrogen most, is not
//! modeled: add a measured thermodynamic suppression head to the available
//! head.
//! C++ twin: `Turbopump/Suction.h`.

use cosmos_numerical::field::RealField;

use super::similarity::{specific_speed, STANDARD_GRAVITY};
use super::{is_positive, TurbopumpError};

/// Net positive suction head, m, from the total pressure at the pump inlet
/// and the vapor pressure there, both in Pa, and the density in kg/m^3.
/// Sutton Eq. 10-15, Humble Eq. 5.60.
pub fn net_positive_suction_head<T: RealField>(
  inlet_total_pressure: T,
  vapor_pressure: T,
  density: T,
) -> T
{
  (inlet_total_pressure - vapor_pressure)
    / (density * T::from_f64(STANDARD_GRAVITY))
}

/// Dimensionless suction specific speed: the specific speed with the net
/// positive suction head, m, in place of the head. `speed` in rad/s,
/// `volumetric_flow` in m^3/s. Sutton Eq. 10-14.
pub fn suction_specific_speed<T: RealField>(
  speed: T,
  volumetric_flow: T,
  net_positive_suction_head: T,
) -> T
{
  specific_speed(speed, volumetric_flow, net_positive_suction_head)
}

/// Net positive suction head, m, below which an inlet with the capability
/// `suction_specific_speed` loses head at `speed`, rad/s, and
/// `volumetric_flow`, m^3/s.
pub fn required_net_positive_suction_head<T: RealField>(
  speed: T,
  volumetric_flow: T,
  suction_specific_speed: T,
) -> T
{
  let base = speed * volumetric_flow.square_root() / suction_specific_speed;
  base.power(T::from_f64(4.0) / T::from_f64(3.0))
    / T::from_f64(STANDARD_GRAVITY)
}

/// The highest speed, rad/s, without loss of head by cavitation. Zero when
/// the net positive suction head, m, is not positive: the liquid boils at the
/// inlet at any speed. Humble Eq. 5.63 is this with g0 left out.
pub fn cavitation_limited_speed<T: RealField>(
  net_positive_suction_head: T,
  volumetric_flow: T,
  suction_specific_speed: T,
) -> T
{
  if net_positive_suction_head <= T::zero()
  {
    return T::zero();
  }
  let energy = T::from_f64(STANDARD_GRAVITY) * net_positive_suction_head;
  suction_specific_speed * energy.power(T::from_f64(0.75))
    / volumetric_flow.square_root()
}

/// The inlet of an inducer, judged at the blade tip, with no inlet swirl.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inducer<T: RealField>
{
  hub_to_tip_ratio: T,
  blade_cavitation_coefficient: T,
}

impl<T: RealField> Inducer<T>
{
  /// `hub_to_tip_ratio` of the inlet diameters, in [0, 1).
  /// `blade_cavitation_coefficient` K > 0: how far, in units of the relative
  /// dynamic pressure, the pressure on the blade falls below that of the
  /// inlet at breakdown. SP-8052 p. 12 gives K down to 0.006 to 0.01 for very
  /// thin blades.
  pub fn new(
    hub_to_tip_ratio: T,
    blade_cavitation_coefficient: T,
  ) -> Result<Self, TurbopumpError>
  {
    if !(hub_to_tip_ratio >= T::zero() && hub_to_tip_ratio < T::one())
    {
      return Err(TurbopumpError::HubToTipRatioOutOfRange);
    }
    if !is_positive(blade_cavitation_coefficient)
    {
      return Err(TurbopumpError::NonPositiveCavitationCoefficient);
    }
    Ok(Self { hub_to_tip_ratio, blade_cavitation_coefficient })
  }

  pub fn hub_to_tip_ratio(&self) -> T { self.hub_to_tip_ratio }
  pub fn blade_cavitation_coefficient(&self) -> T
  {
    self.blade_cavitation_coefficient
  }

  /// The fraction of the tip circle that is open to the flow.
  fn open_fraction(&self) -> T
  {
    T::one() - self.hub_to_tip_ratio * self.hub_to_tip_ratio
  }

  /// The dimensionless suction specific speed the inducer reaches at a
  /// `flow_coefficient`, axial velocity over tip speed at the inlet. SP-8052
  /// Eqs. 2 to 4 in dimensionless form.
  pub fn suction_specific_speed(&self, flow_coefficient: T) -> T
  {
    let cavitation = self.blade_cavitation_coefficient;
    let two = T::from_f64(2.0);
    let three_quarters = T::from_f64(0.75);
    let head = cavitation
      + flow_coefficient * flow_coefficient * (T::one() + cavitation);
    (T::pi() * self.open_fraction() * flow_coefficient).square_root()
      * (two / head).power(three_quarters)
  }

  /// The flow coefficient with the highest suction specific speed,
  /// `sqrt(K / (2 (1 + K)))`. SP-8052 Eq. 6.
  pub fn best_flow_coefficient(&self) -> T
  {
    let cavitation = self.blade_cavitation_coefficient;
    let two = T::from_f64(2.0);
    (cavitation / (two * (T::one() + cavitation))).square_root()
  }

  /// Tip diameter, m, that passes `volumetric_flow`, m^3/s, at `speed`,
  /// rad/s, and `flow_coefficient`: continuity through the annulus. SP-8052
  /// Eq. 8. Humble Eq. 5.67 has a 4 for the 8.
  pub fn inlet_tip_diameter(
    &self,
    volumetric_flow: T,
    speed: T,
    flow_coefficient: T,
  ) -> T
  {
    let cube = T::from_f64(8.0) * volumetric_flow
      / (T::pi() * flow_coefficient * speed * self.open_fraction());
    cube.power(T::one() / T::from_f64(3.0))
  }
}

#[cfg(test)]
mod tests
{
  use super::super::similarity::{
    us_customary_specific_speed, FOOT, GALLON_PER_MINUTE,
    REVOLUTION_PER_MINUTE,
  };
  use super::*;

  fn relative(value: f64, reference: f64) -> f64
  {
    (value / reference - 1.0).abs()
  }

  #[test]
  fn limiting_speed_and_required_head_invert_each_other()
  {
    let (flow, capability) = (0.1516, 9.4);
    for head in [0.02_f64, 37.0, 900.0]
    {
      let speed = cavitation_limited_speed(head, flow, capability);
      let required =
        required_net_positive_suction_head(speed, flow, capability);
      assert!(relative(required, head) < 1.0e-14);
      let reached = suction_specific_speed(speed, flow, head);
      assert!(relative(reached, capability) < 1.0e-14);
    }
  }

  #[test]
  fn required_head_grows_as_speed_squared_at_a_fixed_flow_coefficient()
  {
    let at = |rate: f64| {
      required_net_positive_suction_head(900.0 * rate, 0.4 * rate, 12.0)
    };
    assert!(relative(at(1.3), 1.3 * 1.3 * at(1.0)) < 1.0e-14);
  }

  #[test]
  fn boiling_liquid_allows_no_speed()
  {
    let head = net_positive_suction_head(1.0e5_f64, 1.2e5, 1141.0);
    assert!(head < 0.0);
    assert_eq!(cavitation_limited_speed(head, 0.1, 10.0), 0.0);
    assert_eq!(cavitation_limited_speed(0.0, 0.1, 10.0), 0.0);
  }

  /// The derivation rebuilt from pressures: choose a speed and a flow, and
  /// lower the inlet pressure until the lowest pressure on the blade is the
  /// vapor pressure. No formula of `suction_specific_speed` is used.
  #[test]
  fn breakdown_is_where_the_blade_reaches_the_vapor_pressure()
  {
    let inducer = Inducer::new(0.3, 0.02).unwrap();
    let (speed, tip_radius, axial, density) = (1200.0_f64, 0.09, 11.0, 1141.0);
    let vapor_pressure = 1.0e5;
    let tip_speed = speed * tip_radius;
    let relative_dynamic =
      0.5 * density * (tip_speed * tip_speed + axial * axial);
    let static_pressure = vapor_pressure + 0.02 * relative_dynamic;
    let total_pressure = static_pressure + 0.5 * density * axial * axial;
    let area =
      core::f64::consts::PI * tip_radius * tip_radius * (1.0 - 0.3 * 0.3);
    let reached = suction_specific_speed(
      speed,
      area * axial,
      net_positive_suction_head(total_pressure, vapor_pressure, density),
    );
    let predicted = inducer.suction_specific_speed(axial / tip_speed);
    assert!(relative(predicted, reached) < 1.0e-13);
  }

  #[test]
  fn best_flow_coefficient_maximizes_the_suction_specific_speed()
  {
    for coefficient in [0.006, 0.02, 0.1, 0.5]
    {
      let inducer = Inducer::new(0.25_f64, coefficient).unwrap();
      let best = inducer.best_flow_coefficient();
      let peak = inducer.suction_specific_speed(best);
      for step in [1.0e-3, 1.0e-2, 0.1, 0.5]
      {
        assert!(inducer.suction_specific_speed(best * (1.0 + step)) < peak);
        assert!(inducer.suction_specific_speed(best * (1.0 - step)) < peak);
      }
    }
  }

  /// SP-8052 prints its constants in US units without deriving them: 8147
  /// (Eq. 3), 5055 (Eq. 7), 3574 (Eq. 63) and 0.37843 (Eq. 8, feet).
  #[test]
  fn constants_of_sp_8052_come_out_of_the_derivation()
  {
    let coefficient = 0.01_f64;
    let inducer = Inducer::new(0.0, coefficient).unwrap();
    let customary = |flow_coefficient: f64| {
      us_customary_specific_speed(
        inducer.suction_specific_speed(flow_coefficient),
      )
    };
    let flow_coefficient = 0.2_f64;
    let tau = coefficient
      + coefficient * flow_coefficient.powi(2)
      + flow_coefficient.powi(2);
    let equation_3 =
      customary(flow_coefficient) * tau.powf(0.75) / flow_coefficient.sqrt();
    assert!(relative(equation_3, 8147.0) < 1.0e-4);

    let best = inducer.best_flow_coefficient();
    let equation_7 = customary(best)
      * (1.0 + coefficient).powf(0.25)
      * coefficient.sqrt();
    assert!(relative(equation_7, 5055.0) < 2.0e-4);
    let equation_63 =
      customary(best) * best / (1.0 - 2.0 * best * best).powf(0.75);
    assert!(relative(equation_63, 3574.0) < 1.0e-4);

    let diameter = inducer.inlet_tip_diameter(
      GALLON_PER_MINUTE,
      REVOLUTION_PER_MINUTE,
      1.0,
    );
    assert!(relative(diameter / FOOT, 0.37843) < 2.0e-4);
  }

  #[test]
  fn inlet_annulus_passes_the_flow()
  {
    let inducer = Inducer::new(0.3_f64, 0.02).unwrap();
    let (flow, speed, coefficient) = (0.35, 1450.0, 0.1);
    let diameter = inducer.inlet_tip_diameter(flow, speed, coefficient);
    let area = 0.25
      * core::f64::consts::PI
      * diameter
      * diameter
      * (1.0 - 0.3 * 0.3);
    let axial = coefficient * speed * diameter / 2.0;
    assert!(relative(area * axial, flow) < 1.0e-14);
  }

  #[test]
  fn rejects_impossible_inducers()
  {
    let hub = Err(TurbopumpError::HubToTipRatioOutOfRange);
    let blade = Err(TurbopumpError::NonPositiveCavitationCoefficient);
    assert_eq!(Inducer::new(1.0, 0.02), hub);
    assert_eq!(Inducer::new(-0.1, 0.02), hub);
    assert_eq!(Inducer::new(f64::NAN, 0.02), hub);
    assert_eq!(Inducer::new(0.3, 0.0), blade);
    assert_eq!(Inducer::new(0.3, f64::INFINITY), blade);
  }
}
