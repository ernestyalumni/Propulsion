//! The centrifugal impeller: Euler's turbomachine equation with slip, section
//! 4 of the note.
//!
//! The moment of the blades equals the flux of angular momentum, so the energy
//! per kilogram is `u2 c_u2 - omega r1 c_u1` for any velocity field. With
//! finitely many blades the flow leaves with less swirl than the blade angle
//! gives; the slip factor carries the deficit.
//! C++ twin: `Turbopump/Impeller.h`.

use cosmos_numerical::field::RealField;

use super::similarity::STANDARD_GRAVITY;
use super::{is_positive, TurbopumpError};

/// Exponent of the blade number in Wiesner's slip correlation, as printed in
/// NASA TN D-7487 Eq. B51.
pub const SLIP_BLADE_EXPONENT: f64 = 0.7;

/// Rate of the limiting diameter ratio in Wiesner's correlation, as printed
/// in NASA TP-2199 Eq. B73, CR-195454 Eq. 7 and TM X-2594 Eq. B63.
pub const SLIP_LIMIT_RATE: f64 = 8.16;

/// Rotor hydraulic efficiency below the switch, a cubic in the specific
/// speed, constant term first: NASA TM-106745 Eq. 24.
pub const ROTOR_EFFICIENCY_CUBIC: [f64; 4] =
  [0.41989, 2.1524, -3.1434, 1.5673];

/// Rotor hydraulic efficiency above the switch, a line in the specific speed,
/// constant term first: NASA TM-106745 Eq. 25.
pub const ROTOR_EFFICIENCY_LINE: [f64; 2] = [1.020, -0.120];

/// The specific speed that separates the two: NASA TM-106745 p. 7.
pub const ROTOR_EFFICIENCY_SWITCH: f64 = 0.8;

/// The specific speeds that NASA TM-106745 Fig. 4 spans.
pub const ROTOR_EFFICIENCY_RANGE: [f64; 2] = [0.1, 3.5];

fn is_exit_blade_angle<T: RealField>(angle: T) -> bool
{
  angle > T::zero() && angle <= T::pi() / T::from_f64(2.0)
}

/// Wiesner's slip factor: one less the deficit of tangential velocity at the
/// exit over the tip speed.
///
/// `exit_blade_angle` is measured from the tangential direction, rad, pi/2 for
/// radial blades. `diameter_ratio` is the mean inlet diameter over the exit
/// diameter; beyond a limit, short blades slip more. The mean is that of hub
/// and tip in NASA TP-2199 and CR-195454, and the root mean square in TM X-2594
/// Eq. B20. With the tip diameter the slip of a pump with a large inlet comes
/// out too strong.
///
/// NASA TN D-7487 Eq. B51, TP-2199 Eqs. B71 to B73, CR-195454 Eqs. 4 to 7. TM
/// X-2594 Eq. B65 has a bracket in another place, which makes the factor jump
/// at the limit.
pub fn slip_factor<T: RealField>(
  blade_count: usize,
  exit_blade_angle: T,
  diameter_ratio: T,
) -> Result<T, TurbopumpError>
{
  let one = T::one();
  if blade_count == 0
  {
    return Err(TurbopumpError::NonPositiveBladeCount);
  }
  if !is_exit_blade_angle(exit_blade_angle)
  {
    return Err(TurbopumpError::BladeAngleOutOfRange);
  }
  if !(diameter_ratio >= T::zero() && diameter_ratio < one)
  {
    return Err(TurbopumpError::DiameterRatioOutOfRange);
  }
  let blades = T::from_f64(blade_count as f64);
  let sine = exit_blade_angle.sine();
  let long_blades =
    one - sine.square_root() / blades.power(T::from_f64(SLIP_BLADE_EXPONENT));
  let limit = (-(T::from_f64(SLIP_LIMIT_RATE) * sine / blades)).exponential();
  let factor = if diameter_ratio > limit
  {
    let excess = (diameter_ratio - limit) / (one - limit);
    long_blades * (one - excess * excess * excess)
  }
  else
  {
    long_blades
  };
  if !(factor > T::zero())
  {
    return Err(TurbopumpError::SlipFactorOutOfRange);
  }
  Ok(factor)
}

/// Total-to-total hydraulic efficiency of a rotor alone at its best point,
/// against the dimensionless specific speed. NASA TM-106745 Eqs. 24 and 25.
///
/// This is not the efficiency of a pump: volute, leakage, disk friction and
/// bearings are missing. On eight rocket pumps it lies 0.09 to 0.21 above the
/// measured overall efficiency.
pub fn rotor_hydraulic_efficiency<T: RealField>(
  specific_speed: T,
) -> Result<T, TurbopumpError>
{
  let [lowest, highest] = ROTOR_EFFICIENCY_RANGE;
  if !(specific_speed >= T::from_f64(lowest)
    && specific_speed <= T::from_f64(highest))
  {
    return Err(TurbopumpError::SpecificSpeedOutOfRange);
  }
  if specific_speed < T::from_f64(ROTOR_EFFICIENCY_SWITCH)
  {
    let [c0, c1, c2, c3] = ROTOR_EFFICIENCY_CUBIC.map(T::from_f64);
    return Ok(
      c0 + specific_speed * (c1 + specific_speed * (c2 + specific_speed * c3)),
    );
  }
  let [c0, c1] = ROTOR_EFFICIENCY_LINE.map(T::from_f64);
  Ok(c0 + c1 * specific_speed)
}

/// The exit of a centrifugal impeller.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Impeller<T: RealField>
{
  exit_radius: T,
  exit_flow_area: T,
  exit_blade_angle: T,
  slip_factor: T,
}

/// Velocities at the impeller exit and what they give the liquid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImpellerFlow<T>
{
  /// Of the blade at the exit, m/s.
  pub tip_speed: T,
  /// Of the liquid at the exit, in the meridional plane, m/s.
  pub meridional_velocity: T,
  /// Of the liquid at the exit, in the fixed frame, m/s.
  pub tangential_velocity: T,
  /// Head without hydraulic losses, m.
  pub euler_head: T,
  /// Of the blades on the liquid, N m.
  pub torque: T,
}

impl<T: RealField> Impeller<T>
{
  /// `exit_radius` in m; `exit_flow_area` in m^2, circumference times width
  /// less the blades; `exit_blade_angle` in rad from the tangential direction;
  /// `slip_factor` in (0, 1], from `slip_factor` or from a test.
  pub fn new(
    exit_radius: T,
    exit_flow_area: T,
    exit_blade_angle: T,
    slip_factor: T,
  ) -> Result<Self, TurbopumpError>
  {
    if !is_positive(exit_radius) || !is_positive(exit_flow_area)
    {
      return Err(TurbopumpError::NonPositiveDimension);
    }
    if !is_exit_blade_angle(exit_blade_angle)
    {
      return Err(TurbopumpError::BladeAngleOutOfRange);
    }
    if !(slip_factor > T::zero() && slip_factor <= T::one())
    {
      return Err(TurbopumpError::SlipFactorOutOfRange);
    }
    Ok(Self { exit_radius, exit_flow_area, exit_blade_angle, slip_factor })
  }

  pub fn exit_radius(&self) -> T { self.exit_radius }
  pub fn exit_flow_area(&self) -> T { self.exit_flow_area }
  pub fn exit_blade_angle(&self) -> T { self.exit_blade_angle }
  pub fn slip_factor(&self) -> T { self.slip_factor }

  /// The exit velocities, Euler's head and the torque at `speed`, rad/s, and
  /// `volumetric_flow`, m^3/s, of a liquid of `density`, kg/m^3.
  /// `inlet_swirl` is radius times tangential velocity at the inlet, m^2/s,
  /// zero for an axial inlet.
  pub fn flow(
    &self,
    speed: T,
    volumetric_flow: T,
    inlet_swirl: T,
    density: T,
  ) -> ImpellerFlow<T>
  {
    let tip_speed = speed * self.exit_radius;
    let meridional_velocity = volumetric_flow / self.exit_flow_area;
    let tangential_velocity = self.slip_factor * tip_speed
      - meridional_velocity * self.exit_blade_angle.cosine()
        / self.exit_blade_angle.sine();
    let euler_head = (tip_speed * tangential_velocity - speed * inlet_swirl)
      / T::from_f64(STANDARD_GRAVITY);
    let torque = density
      * volumetric_flow
      * (self.exit_radius * tangential_velocity - inlet_swirl);
    ImpellerFlow {
      tip_speed,
      meridional_velocity,
      tangential_velocity,
      euler_head,
      torque,
    }
  }
}

#[cfg(test)]
mod tests
{
  use super::super::similarity::{head_coefficient, us_customary_specific_speed};
  use super::*;

  const DEGREE: f64 = core::f64::consts::PI / 180.0;

  fn example() -> Impeller<f64>
  {
    let slip = slip_factor(7, 25.0 * DEGREE, 0.55).unwrap();
    Impeller::new(0.12, 0.011, 25.0 * DEGREE, slip).unwrap()
  }

  #[test]
  fn euler_head_is_torque_times_speed_over_mass_flow()
  {
    let impeller = example();
    for swirl in [0.0, 0.8, -0.5]
    {
      for (speed, flow) in [(1450.0, 0.35), (900.0, 0.05), (300.0, 0.4)]
      {
        let density = 1141.0;
        let result = impeller.flow(speed, flow, swirl, density);
        let work = result.torque * speed / (density * flow);
        let head = STANDARD_GRAVITY * result.euler_head;
        assert!((work - head).abs() < 1.0e-12 * work.abs().max(1.0));
      }
    }
  }

  /// The same work from the energy form of Euler's equation: centrifugal
  /// effect, change of relative and change of absolute kinetic energy. The
  /// inlet radius and inlet velocity cancel; the code never sees them.
  #[test]
  fn euler_head_is_the_sum_of_three_kinetic_energies()
  {
    let impeller = example();
    let (speed, flow) = (1450.0_f64, 0.35_f64);
    let result = impeller.flow(speed, flow, 0.05 * 14.0, 1141.0);
    let (inlet_radius, inlet_tangential, inlet_meridional) =
      (0.05_f64, 14.0_f64, 9.0_f64);
    let square = |x: f64| x * x;
    let inlet_blade = speed * inlet_radius;
    let inlet_absolute = square(inlet_tangential) + square(inlet_meridional);
    let inlet_relative =
      square(inlet_blade - inlet_tangential) + square(inlet_meridional);
    let exit_absolute =
      square(result.tangential_velocity) + square(result.meridional_velocity);
    let exit_relative = square(result.tip_speed - result.tangential_velocity)
      + square(result.meridional_velocity);
    let work = 0.5
      * (square(result.tip_speed) - square(inlet_blade) + inlet_relative
        - exit_relative
        + exit_absolute
        - inlet_absolute);
    let head = STANDARD_GRAVITY * result.euler_head;
    assert!((work / head - 1.0).abs() < 1.0e-13);
  }

  /// By hand: 100 m/s at the rim, 90 of it kept by the slip. A flow of 0.1
  /// m^3/s through 0.01 m^2 leaves at 10 m/s, and along blades at 45 degrees
  /// that costs another 10 m/s. A swirl of 2 m^2/s at 1000 rad/s costs 2000
  /// J/kg of 8000.
  #[test]
  fn exit_velocities_of_a_simple_triangle()
  {
    let impeller = Impeller::new(0.1, 0.01, 45.0 * DEGREE, 0.9).unwrap();
    let result = impeller.flow(1000.0, 0.1, 2.0, 800.0);
    assert!((result.tip_speed - 100.0).abs() < 1.0e-12);
    assert!((result.meridional_velocity - 10.0).abs() < 1.0e-13);
    assert!((result.tangential_velocity - 80.0).abs() < 1.0e-12);
    let work = STANDARD_GRAVITY * result.euler_head;
    assert!((work - 6000.0).abs() < 1.0e-9);
    assert!((result.torque - 800.0 * 0.1 * 6.0).abs() < 1.0e-10);
  }

  #[test]
  fn radial_blades_without_slip_give_the_tip_speed_squared()
  {
    let radial = core::f64::consts::FRAC_PI_2;
    let impeller = Impeller::new(0.1, 0.01, radial, 1.0).unwrap();
    let result = impeller.flow(2000.0, 0.2, 0.0, 70.0);
    let head = STANDARD_GRAVITY * result.euler_head;
    assert!((head - 200.0 * 200.0).abs() < 1.0e-9);
  }

  /// Ten long blades lose 10^-0.7 of the rim speed when they are radial, and
  /// that times the root of one half at 30 degrees.
  #[test]
  fn slip_of_ten_blades()
  {
    let loss = 0.199_526_231_496_888;
    let radial = slip_factor(10, 90.0 * DEGREE, 0.0).unwrap();
    assert!((1.0 - radial - loss).abs() < 1.0e-15);
    let inclined = slip_factor(10, 30.0 * DEGREE, 0.0).unwrap();
    assert!((1.0 - inclined - loss * 0.5_f64.sqrt()).abs() < 1.0e-15);
  }

  #[test]
  fn slip_is_continuous_and_reaches_its_limits()
  {
    let angle = 35.0 * DEGREE;
    let limit = (-8.16 * angle.sin() / 12.0_f64).exp();
    let below = slip_factor(12, angle, limit * (1.0 - 1.0e-9)).unwrap();
    let above = slip_factor(12, angle, limit * (1.0 + 1.0e-9)).unwrap();
    assert!((below - above).abs() < 1.0e-12);
    // Halfway from the limit to the rim the cube leaves seven eighths.
    let halfway = slip_factor(12, angle, 0.5 * (1.0 + limit)).unwrap();
    assert!((halfway / below - 0.875).abs() < 1.0e-14);
    let many = slip_factor(1_000_000, angle, 0.5).unwrap();
    assert!(1.0 - many < 1.0e-4);
    let short = slip_factor(12, angle, 1.0 - 1.0e-9).unwrap();
    assert!(short < 1.0e-7);
    assert!(
      slip_factor(12, angle, 0.5).unwrap()
        > slip_factor(6, angle, 0.5).unwrap()
    );
  }

  /// Geometry and measured head coefficient of six rocket pumps, NASA SP-8109
  /// Fig. 13 (p. 24): flow coefficient, head coefficient, blades, exit angle
  /// in degrees, tip diameter of the inlet over exit diameter. Actual over
  /// Euler head is the hydraulic efficiency, which must be below one; nothing
  /// is fitted. The figure does not give the hub. For hub-to-tip ratios up to
  /// 0.6 the mean diameter is below the limit in all six, so the slip does not
  /// depend on it. With the tip diameter that would not hold for two of them.
  #[test]
  fn hydraulic_efficiency_of_six_rocket_pumps_is_plausible()
  {
    let pumps: [(f64, f64, usize, f64, f64); 6] = [
      (0.0752, 0.703, 24, 90.0, 0.47),
      (0.104, 0.448, 6, 25.0, 0.66),
      (0.125, 0.487, 12, 35.0, 0.81),
      (0.048, 0.613, 10, 25.0, 0.44),
      (0.082, 0.56, 10, 35.0, 0.58),
      (0.094, 0.52, 24, 25.0, 0.66),
    ];
    for (flow_coefficient, measured, blades, angle, tip_ratio) in pumps
    {
      let slip = slip_factor(blades, angle * DEGREE, 0.0).unwrap();
      for hub_to_tip in [0.0_f64, 0.3, 0.6]
      {
        let mean = tip_ratio * (0.5 * (1.0 + hub_to_tip.powi(2))).sqrt();
        assert_eq!(slip_factor(blades, angle * DEGREE, mean), Ok(slip));
      }
      let impeller = Impeller::new(1.0, 1.0, angle * DEGREE, slip).unwrap();
      let result = impeller.flow(1.0, flow_coefficient, 0.0, 1.0);
      let ideal = head_coefficient(result.euler_head, result.tip_speed);
      let efficiency = measured / ideal;
      assert!(efficiency > 0.70 && efficiency < 0.80, "{efficiency}");
    }
  }

  /// Overall efficiency of eight rocket pumps, NASA SP-8109 Fig. 5 (p. 16),
  /// with the US specific speed read from the figure by eye. A rotor alone
  /// must do better.
  #[test]
  fn rotor_efficiency_bounds_the_efficiency_of_eight_rocket_pumps()
  {
    let pumps = [
      (634.0, 0.666),
      (767.0, 0.720),
      (1225.0, 0.785),
      (941.0, 0.700),
      (1113.0, 0.670),
      (1180.0, 0.760),
      (2137.0, 0.745),
      (1594.0, 0.815),
    ];
    for (customary, overall) in pumps
    {
      let specific = customary / us_customary_specific_speed(1.0);
      let rotor: f64 = rotor_hydraulic_efficiency(specific).unwrap();
      let excess = rotor - overall;
      assert!(excess > 0.085 && excess < 0.215, "{excess}");
    }
  }

  #[test]
  fn rotor_efficiency_keeps_to_its_range()
  {
    let error = Err(TurbopumpError::SpecificSpeedOutOfRange);
    assert_eq!(rotor_hydraulic_efficiency(0.099), error);
    assert_eq!(rotor_hydraulic_efficiency(3.51), error);
    assert_eq!(rotor_hydraulic_efficiency(f64::NAN), error);
    let below: f64 = rotor_hydraulic_efficiency(0.8 - 1.0e-12).unwrap();
    let above: f64 = rotor_hydraulic_efficiency(0.8).unwrap();
    assert!((below - above - 0.0085).abs() < 1.0e-4);
    let last: f64 = rotor_hydraulic_efficiency(3.5).unwrap();
    assert!((last - 0.6).abs() < 1.0e-12);
    let first: f64 = rotor_hydraulic_efficiency(0.1).unwrap();
    assert!((first - 0.605_263_3).abs() < 1.0e-12);
  }

  #[test]
  fn rejects_impossible_impellers()
  {
    let angle = 25.0 * DEGREE;
    assert_eq!(
      Impeller::new(0.0, 0.01, angle, 0.9),
      Err(TurbopumpError::NonPositiveDimension)
    );
    for bad in [0.0, -0.4, 1.58, f64::NAN]
    {
      let error = TurbopumpError::BladeAngleOutOfRange;
      assert_eq!(Impeller::new(0.1, 0.01, bad, 0.9), Err(error));
      assert_eq!(slip_factor(8, bad, 0.5), Err(error));
    }
    for bad in [0.0, 1.01, f64::NAN]
    {
      assert_eq!(
        Impeller::new(0.1, 0.01, angle, bad),
        Err(TurbopumpError::SlipFactorOutOfRange)
      );
    }
    assert_eq!(
      slip_factor(0, angle, 0.5),
      Err(TurbopumpError::NonPositiveBladeCount)
    );
    assert_eq!(
      slip_factor(1, core::f64::consts::FRAC_PI_2, 0.0),
      Err(TurbopumpError::SlipFactorOutOfRange)
    );
    assert_eq!(
      slip_factor(8, angle, 1.0),
      Err(TurbopumpError::DiameterRatioOutOfRange)
    );
  }
}
