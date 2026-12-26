//! The pump: shaft power, heating of the liquid, and a head and a torque at
//! every speed and flow. Sections 5 and 6 of the note.
//!
//! Euler's head, passage friction and incidence loss are each homogeneous of
//! degree two in speed and flow, and so is the torque. With `n` and `q` the
//! speed and flow over their values at the best-efficiency point,
//!
//! ```text
//! H / H_d     = a n^2 + b n q + c q^2,
//! tau / tau_d = a_t n^2 + b_t n q + c_t q^2,
//! ```
//!
//! which needs no division by speed: a pump at rest is an orifice.
//! C++ twin: `Turbopump/Pump.h`.

use cosmos_numerical::field::RealField;

use super::similarity::pressure_rise_from_head;
use super::{is_positive, TurbopumpError};

/// Shutoff head ratio, head slope and shutoff torque ratio of a generic
/// centrifugal pump. **Estimate**: a least-squares fit to NASA TM-107318 Fig.
/// 4.1.9, read from the printed figure by eye. The figure is for industrial
/// pumps on water. See `PumpCharacteristic::generic_centrifugal`.
pub const GENERIC_CENTRIFUGAL: [f64; 3] = [1.32, -0.89, 0.49];

/// Power the shaft gives to a pump, W, for a `mass_flow` in kg/s, a rise of
/// total pressure in Pa, a density in kg/m^3 and the overall `efficiency`.
/// Sutton Eq. 10-16, whose density is a weight density, and Humble Eq. 5.26.
pub fn pump_shaft_power<T: RealField>(
  mass_flow: T,
  pressure_rise: T,
  density: T,
  efficiency: T,
) -> T
{
  mass_flow * pressure_rise / (density * efficiency)
}

/// What the heating of a liquid depends on. Take the values at the mean of
/// inlet and outlet when the pressure rise is large.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PumpedLiquid<T>
{
  /// kg/m^3
  pub density: T,
  /// At constant pressure, J/(kg K).
  pub specific_heat: T,
  /// Relative growth of volume per kelvin at constant pressure, 1/K.
  pub thermal_expansion: T,
  /// K
  pub temperature: T,
}

/// Rise of temperature, K, across an adiabatic pump with a rise of total
/// pressure in Pa and the overall `efficiency`:
/// `dp / (rho cp) * (1 / efficiency - 1 + beta T)`.
///
/// The last term is reversible compression. It is about 0.4 for oxygen and
/// methane near their boiling points and 0.37 for hydrogen, larger than the
/// friction term of a good pump, so it must not be left out. For hydrogen
/// above some 5 MPa use an equation of state instead.
pub fn pump_temperature_rise<T: RealField>(
  pressure_rise: T,
  efficiency: T,
  liquid: &PumpedLiquid<T>,
) -> T
{
  let friction = T::one() / efficiency - T::one();
  let compression = liquid.thermal_expansion * liquid.temperature;
  pressure_rise / (liquid.density * liquid.specific_heat)
    * (friction + compression)
}

/// Head and torque of a pump over their design values, as functions of speed
/// and flow over theirs. The design point is the best-efficiency point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PumpCharacteristic<T: RealField>
{
  shutoff_head_ratio: T,
  head_slope: T,
  shutoff_torque_ratio: T,
}

impl<T: RealField> PumpCharacteristic<T>
{
  /// From three facts about the pump at design speed: the head at no flow over
  /// the design head, the slope d(H/H_d)/d(Q/Q_d) at the design point, and the
  /// torque at no flow over the design torque. The value one at the design
  /// point and a stationary efficiency there fix the other coefficients.
  ///
  /// Rejects a head at no flow that is not positive, a negative torque at no
  /// flow, and a pump that would not resist flow at rest (`c >= 0`, that is
  /// `head_slope >= 1 - shutoff_head_ratio`). For every other choice the
  /// design point has the largest efficiency of the whole curve.
  pub fn new(
    shutoff_head_ratio: T,
    head_slope: T,
    shutoff_torque_ratio: T,
  ) -> Result<Self, TurbopumpError>
  {
    let characteristic =
      Self { shutoff_head_ratio, head_slope, shutoff_torque_ratio };
    let [_, _, resistance] = characteristic.head_coefficients();
    let torque_is_possible = shutoff_torque_ratio >= T::zero()
      && shutoff_torque_ratio.is_finite();
    let resists_at_rest =
      resistance < T::zero() && resistance.is_finite();
    if is_positive(shutoff_head_ratio)
      && torque_is_possible
      && resists_at_rest
    {
      Ok(characteristic)
    }
    else
    {
      Err(TurbopumpError::CharacteristicOutOfRange)
    }
  }

  /// `GENERIC_CENTRIFUGAL`, an estimate for a pump without test data. Its
  /// efficiency curve follows that of the H-1 oxygen pump (NASA SP-8109 Fig.
  /// 13) within 0.035, but its head does not: that pump is flatter, and the
  /// generic head is a quarter of the design head too high near shutoff and as
  /// much too low at 1.4 times the design flow. Its resistance at rest is a
  /// third of what NASA TM-107318 uses for the first RL10 fuel stage, which has
  /// an inducer.
  pub fn generic_centrifugal() -> Self
  {
    let [shutoff_head_ratio, head_slope, shutoff_torque_ratio] =
      GENERIC_CENTRIFUGAL.map(T::from_f64);
    Self { shutoff_head_ratio, head_slope, shutoff_torque_ratio }
  }

  pub fn shutoff_head_ratio(&self) -> T { self.shutoff_head_ratio }
  pub fn head_slope(&self) -> T { self.head_slope }
  pub fn shutoff_torque_ratio(&self) -> T { self.shutoff_torque_ratio }

  /// `[a, b, c]` of the head for forward flow.
  pub fn head_coefficients(&self) -> [T; 3]
  {
    let one = T::one();
    let two = T::from_f64(2.0);
    let shutoff = self.shutoff_head_ratio;
    let slope = self.head_slope;
    [shutoff, two * (one - shutoff) - slope, slope - one + shutoff]
  }

  /// `[a_t, b_t, c_t]` of the torque for forward flow.
  pub fn torque_coefficients(&self) -> [T; 3]
  {
    let one = T::one();
    let two = T::from_f64(2.0);
    let shutoff = self.shutoff_torque_ratio;
    let slope = self.head_slope;
    [shutoff, one - two * shutoff - slope, slope + shutoff]
  }

  /// Head over design head. For reversed flow the term in `n q` is dropped,
  /// and the resistance at rest acts against the flow.
  pub fn head_ratio(&self, speed_ratio: T, flow_ratio: T) -> T
  {
    let [a, b, c] = self.head_coefficients();
    if flow_ratio < T::zero()
    {
      return a * speed_ratio * speed_ratio - c * flow_ratio * flow_ratio;
    }
    a * speed_ratio * speed_ratio
      + b * speed_ratio * flow_ratio
      + c * flow_ratio * flow_ratio
  }

  /// Torque over design torque. At rest, forward flow can drive the rotor, so
  /// the torque is negative when `c_t` is. For reversed flow the term in
  /// `n q` is dropped, and the flow turns the rotor backward.
  pub fn torque_ratio(&self, speed_ratio: T, flow_ratio: T) -> T
  {
    let [a, b, c] = self.torque_coefficients();
    if flow_ratio < T::zero()
    {
      return a * speed_ratio * speed_ratio
        + c.absolute_value() * flow_ratio * flow_ratio;
    }
    a * speed_ratio * speed_ratio
      + b * speed_ratio * flow_ratio
      + c * flow_ratio * flow_ratio
  }

  /// The flow ratio over the speed ratio below which head rises with flow, so
  /// that a feed system may surge. Zero when the head falls everywhere.
  pub fn peak_head_flow_ratio(&self) -> T
  {
    let [_, b, c] = self.head_coefficients();
    (-b / (T::from_f64(2.0) * c)).maximum(T::zero())
  }

  /// Shaft less hydraulic power at design speed and a `flow_ratio` >= 0,
  /// over the hydraulic power of the design point: `t / efficiency - h q`.
  ///
  /// The design point is a double root of `h q - t`, which gives the form
  /// below. Its second part is never negative, so round-off cannot make a pump
  /// create energy where its torque is positive.
  fn dissipation(&self, flow_ratio: T, design_efficiency: T) -> T
  {
    let one = T::one();
    let [_, _, c] = self.head_coefficients();
    let away = flow_ratio - one;
    (one / design_efficiency - one) * self.torque_ratio(one, flow_ratio)
      + away * away * (self.shutoff_torque_ratio - c * flow_ratio)
  }

  /// The smallest `dissipation` over all forward flows. A negative value
  /// means that the curves create energy; that can only happen above the
  /// design flow, where the liquid drives the rotor. Reversed flow always
  /// dissipates.
  pub fn minimum_dissipation(&self, design_efficiency: T) -> T
  {
    let at_no_flow = self.dissipation(T::zero(), design_efficiency);
    let [a, b, c] = self.head_coefficients();
    let [_, b_t, c_t] = self.torque_coefficients();
    let slope = b_t / design_efficiency - a;
    let half_curvature = c_t / design_efficiency - b;
    match larger_critical_point(slope, half_curvature, -c)
    {
      Some(flow_ratio) if flow_ratio > T::zero() =>
        at_no_flow.minimum(self.dissipation(flow_ratio, design_efficiency)),
      _ => at_no_flow,
    }
  }
}

/// The larger zero of the derivative of `d0 + d1 x + d2 x^2 + d3 x^3` with
/// `d3 > 0`, the one interior minimum; `None` when the cubic has no turning
/// point.
fn larger_critical_point<T: RealField>(d1: T, d2: T, d3: T) -> Option<T>
{
  let zero = T::zero();
  let three = T::from_f64(3.0);
  let discriminant = d2 * d2 - three * d1 * d3;
  if !(discriminant > zero)
  {
    return None;
  }
  let root = discriminant.square_root();
  // Two forms of the same root; neither cancels.
  Some(if d2 > zero { -d1 / (d2 + root) } else { (root - d2) / (three * d3) })
}

/// The best-efficiency point of a pump.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PumpDesignPoint<T>
{
  /// rad/s
  pub speed: T,
  /// m^3/s
  pub volumetric_flow: T,
  /// Of the whole pump, m.
  pub head: T,
  /// Overall: hydraulic over shaft power.
  pub efficiency: T,
}

/// What a pump does at one speed and flow.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PumpState<T>
{
  /// m^3/s
  pub volumetric_flow: T,
  /// m
  pub head: T,
  /// Of total pressure, Pa.
  pub pressure_rise: T,
  /// Of the shaft on the pump, N m. Negative when the flow drives the rotor.
  pub torque: T,
  /// Given to the liquid, W.
  pub hydraulic_power: T,
  /// Taken from the shaft, W.
  pub shaft_power: T,
}

impl<T: RealField> PumpState<T>
{
  /// Hydraulic over shaft power, when both are positive. At rest, at no flow
  /// and when the flow drives the rotor there is no efficiency.
  pub fn efficiency(&self) -> Option<T>
  {
    if self.hydraulic_power > T::zero() && self.shaft_power > T::zero()
    {
      Some(self.hydraulic_power / self.shaft_power)
    }
    else
    {
      None
    }
  }
}

/// The line from a pump to the chamber: `static_pressure_rise` plus
/// `resistance` times the square of the flow, behind a check valve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DischargeLine<T>
{
  /// Of the liquid in the pump, kg/m^3.
  pub density: T,
  /// The pressure rise needed at no flow, Pa. Negative when the tank alone
  /// drives a flow.
  pub static_pressure_rise: T,
  /// Pa / (m^3/s)^2, not negative. Infinite when a valve in the line is closed.
  pub resistance: T,
}

/// A pump with a design point and the shape of its curves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pump<T: RealField>
{
  design_point: PumpDesignPoint<T>,
  characteristic: PumpCharacteristic<T>,
}

impl<T: RealField> Pump<T>
{
  /// Rejects a design point that is not positive, an efficiency above one, and
  /// curves that would give the liquid more power than the shaft supplies at
  /// some flow.
  pub fn new(
    design_point: PumpDesignPoint<T>,
    characteristic: PumpCharacteristic<T>,
  ) -> Result<Self, TurbopumpError>
  {
    if !is_positive(design_point.speed)
      || !is_positive(design_point.volumetric_flow)
      || !is_positive(design_point.head)
    {
      return Err(TurbopumpError::NonPositiveDesignPoint);
    }
    let efficiency = design_point.efficiency;
    if !(efficiency > T::zero() && efficiency <= T::one())
    {
      return Err(TurbopumpError::EfficiencyOutOfRange);
    }
    if !(characteristic.minimum_dissipation(efficiency) >= T::zero())
    {
      return Err(TurbopumpError::PumpCreatesEnergy);
    }
    Ok(Self { design_point, characteristic })
  }

  pub fn design_point(&self) -> PumpDesignPoint<T> { self.design_point }
  pub fn characteristic(&self) -> PumpCharacteristic<T> { self.characteristic }

  /// Torque at the design point, N m, for a liquid of `density`, kg/m^3.
  pub fn design_torque(&self, density: T) -> T
  {
    let design = &self.design_point;
    pressure_rise_from_head(design.head, density) * design.volumetric_flow
      / (design.efficiency * design.speed)
  }

  /// The state at `speed` >= 0, rad/s, and `volumetric_flow` of either sign,
  /// m^3/s, for a liquid of `density`, kg/m^3.
  pub fn state(
    &self,
    speed: T,
    volumetric_flow: T,
    density: T,
  ) -> PumpState<T>
  {
    let design = &self.design_point;
    let n = speed / design.speed;
    let q = volumetric_flow / design.volumetric_flow;
    let head = design.head * self.characteristic.head_ratio(n, q);
    let pressure_rise = pressure_rise_from_head(head, density);
    let torque =
      self.design_torque(density) * self.characteristic.torque_ratio(n, q);
    PumpState {
      volumetric_flow,
      head,
      pressure_rise,
      torque,
      hydraulic_power: pressure_rise * volumetric_flow,
      shaft_power: torque * speed,
    }
  }

  /// The flow, m^3/s, at which the pump at `speed`, rad/s, meets the `line`.
  /// Zero while the pressure at no flow does not exceed the static pressure,
  /// because the check valve is closed, and through an infinite resistance.
  pub fn flow_through(&self, speed: T, line: &DischargeLine<T>) -> T
  {
    let zero = T::zero();
    let two = T::from_f64(2.0);
    let four = T::from_f64(4.0);
    let design = &self.design_point;
    let design_rise = pressure_rise_from_head(design.head, line.density);
    let n = speed / design.speed;
    let [a, b, c] = self.characteristic.head_coefficients();
    let resistance = line.resistance
      * design.volumetric_flow
      * design.volumetric_flow
      / design_rise;
    let quadratic = resistance - c;
    let linear = b * n;
    let excess = a * n * n - line.static_pressure_rise / design_rise;
    let valve_is_closed =
      line.resistance > zero && !line.resistance.is_finite();
    if excess <= zero || valve_is_closed
    {
      return zero;
    }
    let root = (linear * linear + four * quadratic * excess).square_root();
    let flow_ratio = if linear < zero
    {
      two * excess / (root - linear)
    }
    else
    {
      (linear + root) / (two * quadratic)
    };
    flow_ratio * design.volumetric_flow
  }
}

#[cfg(test)]
mod tests
{
  use super::super::similarity::{
    head_from_pressure_rise, FOOT, GALLON_PER_MINUTE, REVOLUTION_PER_MINUTE,
    STANDARD_GRAVITY,
  };
  use super::*;

  const DENSITY: f64 = 1141.0;

  fn relative(value: f64, reference: f64) -> f64
  {
    (value / reference - 1.0).abs()
  }

  fn design() -> PumpDesignPoint<f64>
  {
    PumpDesignPoint {
      speed: 1450.0,
      volumetric_flow: 0.5,
      head: 3576.0,
      efficiency: 0.76,
    }
  }

  fn example() -> Pump<f64>
  {
    Pump::new(design(), PumpCharacteristic::generic_centrifugal()).unwrap()
  }

  /// The generic shape, one like the H-1 oxygen pump, one like the first RL10
  /// fuel stage, and one whose head rises with flow up to 0.75 of design flow.
  fn shapes() -> [PumpCharacteristic<f64>; 4]
  {
    [
      PumpCharacteristic::generic_centrifugal(),
      PumpCharacteristic::new(1.09, -0.38, 0.55).unwrap(),
      PumpCharacteristic::new(1.2, -0.36, 0.41).unwrap(),
      PumpCharacteristic::new(0.75, -0.25, 0.4).unwrap(),
    ]
  }

  #[test]
  fn affinity_laws_emerge_from_the_characteristic()
  {
    let pump = example();
    for flow in [-0.2, 0.0, 0.15, 0.5, 0.8]
    {
      let reference = pump.state(1450.0, flow, DENSITY);
      for rate in [0.1, 0.5, 1.7]
      {
        let scaled = pump.state(1450.0 * rate, flow * rate, DENSITY);
        let square = rate * rate;
        assert!(relative(scaled.head, square * reference.head) < 1.0e-14);
        assert!(relative(scaled.torque, square * reference.torque) < 1.0e-14);
        assert!(
          relative(scaled.shaft_power, square * rate * reference.shaft_power)
            < 1.0e-14
        );
      }
    }
  }

  #[test]
  fn design_point_is_reproduced()
  {
    let state = example().state(1450.0, 0.5, DENSITY);
    assert!(relative(state.head, 3576.0) < 1.0e-14);
    assert!(relative(state.efficiency().unwrap(), 0.76) < 1.0e-14);
    let expected = pump_shaft_power(
      DENSITY * 0.5,
      DENSITY * STANDARD_GRAVITY * 3576.0,
      DENSITY,
      0.76,
    );
    assert!(relative(state.shaft_power, expected) < 1.0e-14);
  }

  #[test]
  fn efficiency_is_largest_at_the_design_point()
  {
    for shape in shapes()
    {
      let pump = Pump::new(design(), shape).unwrap();
      let at = |flow: f64| {
        pump.state(1450.0, flow, DENSITY).efficiency().unwrap()
      };
      let step = 1.0e-4 * 0.5;
      let slope = (at(0.5 + step) - at(0.5 - step)) / (2.0e-4 * 0.76);
      assert!(slope.abs() < 1.0e-7, "{slope}");
      // Largest on the whole curve, as far as the shaft drives the pump.
      for i in 1..=400
      {
        let flow = 0.5 * 0.05 * f64::from(i);
        let state = pump.state(1450.0, flow, DENSITY);
        if state.torque > 0.0 && flow != 0.5
        {
          assert!(state.hydraulic_power < 0.76 * state.shaft_power, "{flow}");
        }
      }
    }
  }

  #[test]
  fn a_pump_at_rest_is_an_orifice()
  {
    let pump = example();
    let forward = pump.state(0.0, 0.3, DENSITY);
    let backward = pump.state(0.0, -0.3, DENSITY);
    let doubled = pump.state(0.0, 0.6, DENSITY);
    assert!(forward.head < 0.0);
    assert_eq!(forward.head, -backward.head);
    assert!(relative(doubled.head, 4.0 * forward.head) < 1.0e-14);
    // Forward flow drives the rotor forward, reversed flow backward.
    assert!(forward.torque < 0.0 && backward.torque > 0.0);
    assert_eq!(forward.shaft_power, 0.0);
    assert_eq!(forward.efficiency(), None);
    let still = pump.state(0.0, 0.0, DENSITY);
    assert_eq!((still.head, still.torque), (0.0, 0.0));
  }

  #[test]
  fn curves_are_continuous_through_no_flow()
  {
    let pump = example();
    let below = pump.state(1450.0, -1.0e-12, DENSITY);
    let above = pump.state(1450.0, 1.0e-12, DENSITY);
    assert!(relative(below.head, above.head) < 1.0e-11);
    assert!(relative(below.torque, above.torque) < 1.0e-11);
    assert!(relative(above.head, 1.32 * 3576.0) < 1.0e-11);
  }

  #[test]
  fn no_state_creates_energy()
  {
    for shape in shapes()
    {
      let pump = Pump::new(design(), shape).unwrap();
      for i in 0..=60
      {
        for j in -200..=200
        {
          let speed = 1450.0 * 1.5 * f64::from(i) / 60.0;
          let flow = 0.5 * 5.0 * f64::from(j) / 200.0;
          let state = pump.state(speed, flow, DENSITY);
          let lost = state.shaft_power - state.hydraulic_power;
          let size = state.shaft_power.abs() + state.hydraulic_power.abs();
          assert!(lost >= -1.0e-14 * size, "{speed} {flow} {lost}");
        }
      }
    }
  }

  #[test]
  fn smallest_dissipation_agrees_with_a_dense_search()
  {
    for (shutoff, slope, torque) in
      [(1.32, -0.89, 0.49), (1.3, -0.31, 0.1), (0.75, -0.25, 0.4)]
    {
      let shape = PumpCharacteristic::new(shutoff, slope, torque).unwrap();
      for efficiency in [0.12, 0.5, 0.8, 1.0]
      {
        // q = tan(angle) covers every flow: a shape with almost no resistance
        // at rest dissipates least at a hundred times its design flow.
        let count = 400_000;
        let searched = (0..count)
          .map(|i| {
            let angle =
              0.5 * core::f64::consts::PI * f64::from(i) / f64::from(count);
            let q = angle.tan();
            shape.torque_ratio(1.0, q) / efficiency
              - q * shape.head_ratio(1.0, q)
          })
          .fold(f64::INFINITY, f64::min);
        let closed = shape.minimum_dissipation(efficiency);
        let size = closed.abs().max(1.0);
        assert!((closed - searched).abs() < 1.0e-6 * size);
        assert!(closed <= searched + 1.0e-12 * size, "{closed} {searched}");
      }
    }
  }

  #[test]
  fn curves_that_create_energy_are_rejected()
  {
    let shape = PumpCharacteristic::new(1.3, -0.31, 0.1).unwrap();
    let poor = PumpDesignPoint { efficiency: 0.12, ..design() };
    assert!(shape.minimum_dissipation(0.12) < 0.0);
    assert_eq!(
      Pump::new(poor, shape),
      Err(TurbopumpError::PumpCreatesEnergy)
    );
    // A perfect pump dissipates nothing at its design point, and round-off
    // must not turn that into a gain.
    let perfect = PumpDesignPoint { efficiency: 1.0, ..design() };
    assert!(Pump::new(perfect, shape).is_ok());
    for shape in shapes()
    {
      assert!(Pump::new(perfect, shape).is_ok());
    }
  }

  /// Efficiency is useful power over power spent. When the liquid gains
  /// nothing or the shaft spends nothing there is none.
  #[test]
  fn efficiency_is_defined_only_where_the_pump_works()
  {
    let pump = example();
    for (speed, flow) in [
      (1450.0, 0.0),  // shut
      (1450.0, -0.1), // flow in reverse
      (1450.0, 1.2),  // so much flow that the head is negative
      (0.0, 0.3),     // at rest
      (0.0, 0.0),
    ]
    {
      let state = pump.state(speed, flow, DENSITY);
      assert_eq!(state.efficiency(), None, "{speed} {flow}");
    }
    // A pump of a few milliwatts is still a pump.
    let slow = pump.state(1.0, 0.5 / 1450.0, DENSITY);
    assert!(slow.shaft_power < 0.02);
    assert!(relative(slow.efficiency().unwrap(), 0.76) < 1.0e-13);
  }

  #[test]
  fn rejects_curves_of_the_wrong_shape()
  {
    let error = Err(TurbopumpError::CharacteristicOutOfRange);
    assert_eq!(PumpCharacteristic::new(0.0, -0.5, 0.4), error);
    assert_eq!(PumpCharacteristic::new(1.3, -0.5, -0.1), error);
    // Would not resist flow at rest.
    assert_eq!(PumpCharacteristic::new(1.3, -0.3, 0.4), error);
    // Efficiency smallest at the design point.
    assert_eq!(PumpCharacteristic::new(0.4, 0.61, 0.0), error);
    assert_eq!(PumpCharacteristic::new(f64::NAN, -0.5, 0.4), error);
    assert_eq!(PumpCharacteristic::new(1.3, f64::NEG_INFINITY, 0.4), error);
    // Friction of the disks may take no power, in the limit.
    assert!(PumpCharacteristic::new(1.3, -0.5, 0.0).is_ok());
    for still in [
      PumpDesignPoint { speed: 0.0, ..design() },
      PumpDesignPoint { volumetric_flow: 0.0, ..design() },
      PumpDesignPoint { head: 0.0, ..design() },
    ]
    {
      assert_eq!(
        Pump::new(still, shapes()[0]),
        Err(TurbopumpError::NonPositiveDesignPoint)
      );
    }
    for efficiency in [0.0, 1.01, f64::NAN]
    {
      assert_eq!(
        Pump::new(PumpDesignPoint { efficiency, ..design() }, shapes()[0]),
        Err(TurbopumpError::EfficiencyOutOfRange)
      );
    }
  }

  #[test]
  fn flow_through_a_line_balances_the_pressures()
  {
    for shape in shapes()
    {
      let pump = Pump::new(design(), shape).unwrap();
      for speed in [200.0, 800.0, 1450.0, 2000.0]
      {
        for static_pressure_rise in [-3.0e5, 0.0, 2.0e6]
        {
          for resistance in [0.0, 1.0e7, 1.0e9]
          {
            let line = DischargeLine {
              density: DENSITY,
              static_pressure_rise,
              resistance,
            };
            let flow = pump.flow_through(speed, &line);
            let still = pump.state(speed, 0.0, DENSITY).pressure_rise;
            if still <= static_pressure_rise
            {
              assert_eq!(flow, 0.0);
              continue;
            }
            assert!(flow > 0.0);
            let given = pump.state(speed, flow, DENSITY).pressure_rise;
            let needed = static_pressure_rise + resistance * flow * flow;
            let size = still + needed.abs();
            assert!((given - needed).abs() < 1.0e-13 * size);
          }
        }
      }
    }
  }

  /// Just above the static pressure at which the check valve opens, a pump
  /// whose head rises with flow already delivers a finite flow. The other form
  /// of the root would lose six digits there. At that pressure it is shut.
  #[test]
  fn a_check_valve_opens_onto_a_finite_flow()
  {
    let shape = PumpCharacteristic::new(2.0, -3.0, 1.5).unwrap();
    let pump = Pump::new(design(), shape).unwrap();
    let design_rise = pressure_rise_from_head(3576.0, DENSITY);
    let line = |static_pressure_rise: f64| DischargeLine {
      density: DENSITY,
      static_pressure_rise,
      resistance: 0.0,
    };
    assert_eq!(pump.flow_through(1450.0, &line(2.0 * design_rise)), 0.0);
    let nearly = 2.0 * design_rise * (1.0 - 1.0e-10);
    let flow = pump.flow_through(1450.0, &line(nearly));
    // The head is 2 + q - 2 q^2, so it is 2 again at q = 1/2.
    assert!(relative(flow, 0.5 * 0.5) < 1.0e-9);
    let given = pump.state(1450.0, flow, DENSITY).pressure_rise;
    assert!(relative(given, nearly) < 1.0e-14);
  }

  /// Also at rest and for a pump whose head rises with flow, where the form
  /// of the root is infinity over infinity.
  #[test]
  fn a_closed_valve_passes_nothing()
  {
    for shape in shapes()
    {
      let pump = Pump::new(design(), shape).unwrap();
      for speed in [0.0, 800.0, 1450.0]
      {
        let line = |resistance: f64| DischargeLine {
          density: DENSITY,
          static_pressure_rise: -3.0e5,
          resistance,
        };
        assert_eq!(pump.flow_through(speed, &line(f64::INFINITY)), 0.0);
        let nearly = pump.flow_through(speed, &line(1.0e30));
        assert!(nearly > 0.0 && nearly < 1.0e-10);
        assert!(pump.flow_through(speed, &line(f64::NAN)).is_nan());
      }
    }
  }

  #[test]
  fn tank_pressure_drives_liquid_through_a_pump_at_rest()
  {
    let pump = example();
    let line = DischargeLine {
      density: DENSITY,
      static_pressure_rise: -3.0e5,
      resistance: 0.0,
    };
    let flow = pump.flow_through(0.0, &line);
    let loss = -pump.state(0.0, flow, DENSITY).pressure_rise;
    assert!(flow > 0.0 && relative(loss, 3.0e5) < 1.0e-13);
  }

  #[test]
  fn head_peaks_at_the_reported_flow()
  {
    let shape = PumpCharacteristic::<f64>::generic_centrifugal();
    let peak = shape.peak_head_flow_ratio();
    assert!(peak > 0.0);
    let top = shape.head_ratio(1.0, peak);
    assert!(shape.head_ratio(1.0, peak * 1.01) < top);
    assert!(shape.head_ratio(1.0, peak * 0.99) < top);
    let falling = PumpCharacteristic::new(1.2, -0.36, 0.41).unwrap();
    assert_eq!(falling.peak_head_flow_ratio(), 0.0);
  }

  /// Efficiency of the H-1 oxygen pump over its design value against flow
  /// coefficient over its design value, NASA SP-8109 Fig. 13 (p. 24), read by
  /// eye. The curve under test was fitted to other data and is not adjusted.
  #[test]
  fn generic_curve_follows_a_measured_rocket_pump()
  {
    let measured = [
      (0.119, 0.238),
      (0.253, 0.460),
      (0.368, 0.634),
      (0.555, 0.822),
      (0.719, 0.949),
      (0.865, 1.003),
      (1.010, 1.000),
      (1.195, 0.946),
      (1.334, 0.840),
      (1.446, 0.710),
    ];
    let pump = example();
    for (flow_ratio, efficiency_ratio) in measured
    {
      let state = pump.state(1450.0, 0.5 * flow_ratio, DENSITY);
      let predicted = state.efficiency().unwrap() / 0.76;
      assert!((predicted - efficiency_ratio).abs() < 0.035);
    }
  }

  /// Head of the H-1 oxygen pump over its design value against flow
  /// coefficient over its design value, from the same figure, read by eye. An
  /// efficiency that fits says little about the head: the parabola can follow
  /// this pump, but not with the generic numbers.
  #[test]
  fn generic_head_does_not_follow_a_flat_rocket_pump()
  {
    let measured = [
      (0.170, 1.117),
      (0.321, 1.117),
      (0.558, 1.117),
      (0.771, 1.073),
      (0.934, 1.032),
      (1.087, 0.978),
      (1.183, 0.934),
      (1.323, 0.855),
      (1.438, 0.771),
    ];
    let own = PumpCharacteristic::new(1.09, -0.38, 0.55).unwrap();
    for (flow_ratio, head_ratio) in measured
    {
      let error = own.head_ratio(1.0_f64, flow_ratio) - head_ratio;
      assert!(error.abs() < 0.015, "{flow_ratio} {error}");
    }
    let generic = PumpCharacteristic::<f64>::generic_centrifugal();
    let first = generic.head_ratio(1.0, 0.170) - 1.117;
    let last = generic.head_ratio(1.0, 1.438) - 0.771;
    assert!((first - 0.23).abs() < 0.01 && (last + 0.27).abs() < 0.01);
  }

  /// The fit behind `generic_centrifugal`: head and torque over
  /// `n^2 + q^2` against `atan(n / q)`, NASA TM-107318 Fig. 4.1.9 (p. 50),
  /// read by eye, from rest to no flow and into reversed flow.
  #[test]
  fn generic_curve_follows_its_source_from_rest_to_no_flow()
  {
    let shape = PumpCharacteristic::<f64>::generic_centrifugal();
    let head = [
      (0.0, -0.567), (0.175, -0.493), (0.265, -0.387), (0.358, -0.280),
      (0.444, -0.096), (0.619, 0.248), (0.791, 0.522), (0.970, 0.787),
      (1.141, 1.078), (1.313, 1.239), (1.488, 1.364),
    ];
    let torque = [
      (0.0, -0.425), (0.093, -0.260), (0.174, -0.120), (0.267, -0.045),
      (0.441, 0.138), (0.619, 0.345), (0.794, 0.496), (0.972, 0.572),
      (1.135, 0.591), (1.310, 0.578), (1.484, 0.491),
    ];
    for (angle, value) in head
    {
      let (n, q) = f64::sin_cos(angle);
      assert!((shape.head_ratio(n, q) - value).abs() < 0.07);
    }
    for (angle, value) in torque
    {
      let (n, q) = f64::sin_cos(angle);
      assert!((shape.torque_ratio(n, q) - value).abs() < 0.11);
    }
    let reversed = [
      (1.750, 1.370, 0.356),
      (2.097, 1.194, 0.345),
      (2.440, 1.009, 0.605),
      (2.791, 0.868, 0.831),
    ];
    for (angle, head, torque) in reversed
    {
      let (n, q) = f64::sin_cos(angle);
      assert!(relative(shape.head_ratio(n, q), head) < 0.26);
      let ratio = shape.torque_ratio(n, q) / torque;
      assert!(ratio > 0.45 && ratio < 1.4, "{ratio}");
    }
  }

  /// CoolProp 8.1.0 (Helmholtz equations of state). From the inlet state the
  /// isentropic enthalpy rise to the outlet pressure is divided by an
  /// efficiency of 0.75, and the outlet temperature is found from enthalpy and
  /// pressure. Rises of 0.01 MPa test the formula, of 1 MPa its use.
  #[test]
  fn temperature_rise_agrees_with_an_equation_of_state()
  {
    // Inlet: 91 K, 0.4 MPa.
    let oxygen = PumpedLiquid {
      density: 1137.7894491040038,
      specific_heat: 1700.0883509955452,
      thermal_expansion: 0.004393106130399292,
      temperature: 91.0,
    };
    // Inlet: 112 K, 0.4 MPa.
    let methane = PumpedLiquid {
      density: 422.1505177888241,
      specific_heat: 3479.983574153425,
      thermal_expansion: 0.0034685889420446804,
      temperature: 112.0,
    };
    // Inlet: 21 K, 0.25 MPa, parahydrogen.
    let hydrogen = PumpedLiquid {
      density: 70.16199640410967,
      specific_heat: 10108.053307970116,
      thermal_expansion: 0.017493974630864877,
      temperature: 21.0,
    };
    for (liquid, rise, tolerance) in
      [(oxygen, 0.37866, 2.0e-3), (methane, 0.49068, 2.0e-3),
       (hydrogen, 0.97381, 1.6e-2)]
    {
      let predicted = pump_temperature_rise(1.0e6, 0.75, &liquid);
      assert!(relative(predicted, rise) < tolerance);
      let no_expansion = PumpedLiquid { thermal_expansion: 0.0, ..liquid };
      let friction = pump_temperature_rise(1.0e6, 0.75, &no_expansion);
      assert!(friction < 0.49 * rise);
    }
  }

  /// The energy balance without an equation of state: the enthalpy that the
  /// shaft adds, at constant properties, is what the temperature and the
  /// pressure account for.
  #[test]
  fn temperature_rise_closes_the_enthalpy_balance()
  {
    let liquid = PumpedLiquid {
      density: 422.0_f64,
      specific_heat: 3480.0,
      thermal_expansion: 0.0035,
      temperature: 112.0,
    };
    let (rise, efficiency) = (30.0e6_f64, 0.7_f64);
    let heating = pump_temperature_rise(rise, efficiency, &liquid);
    let enthalpy = liquid.specific_heat * heating
      + (1.0 - 0.0035 * 112.0) * rise / liquid.density;
    let work = pump_shaft_power(1.0, rise, liquid.density, efficiency);
    assert!(relative(enthalpy, work) < 1.0e-14);
  }

  /// The three pumps of the RL10A-3-3A in the steady state that the engine
  /// model of NASA TM-107318 predicts, Table 6.1.1 (p. 37): mass flow lb/s,
  /// head ft, flow gal/min, speed rpm, efficiency, torque lbf in. A check of
  /// the bookkeeping against another model, not against a test.
  #[test]
  fn torque_of_three_pumps_of_another_engine_model()
  {
    let pound = 0.45359237;
    let pound_force_inch = pound * STANDARD_GRAVITY * 0.0254;
    let pumps = [
      (6.161, 16858.0, 637.8, 31494.0, 0.5854, 645.5),
      (6.118, 17901.0, 641.0, 31494.0, 0.5686, 700.7),
      (30.76, 1212.0, 199.9, 12598.0, 0.6408, 529.1),
    ];
    for (mass_flow, head, gallons, rpm, efficiency, printed) in pumps
    {
      let point = PumpDesignPoint {
        speed: rpm * REVOLUTION_PER_MINUTE,
        volumetric_flow: gallons * GALLON_PER_MINUTE,
        head: head * FOOT,
        efficiency,
      };
      let density = mass_flow * pound / point.volumetric_flow;
      let shape = PumpCharacteristic::generic_centrifugal();
      let pump = Pump::new(point, shape).unwrap();
      let torque = pump.design_torque(density) / pound_force_inch;
      assert!(relative(torque, printed) < 3.0e-4, "{torque} {printed}");
    }
  }

  /// The hydrogen pump of Humble section 8.7.2 (p. 502), an extra check:
  /// 3.6 kg/s through 4,657,958 Pa at an efficiency of 0.8.
  #[test]
  fn humble_section_8_7_2_pump()
  {
    let head = head_from_pressure_rise(4_657_958.0, 71.0);
    assert!(relative(head, 6688.0) < 5.0e-4);
    let power = pump_shaft_power(3.6, 4_657_958.0, 71.0, 0.8);
    assert!(relative(power, 295_223.0) < 1.0e-5);
  }

  #[test]
  fn single_precision_pump_agrees_with_double()
  {
    let point = PumpDesignPoint {
      speed: 1450.0_f32,
      volumetric_flow: 0.5,
      head: 3576.0,
      efficiency: 0.76,
    };
    let single =
      Pump::new(point, PumpCharacteristic::generic_centrifugal()).unwrap();
    let state = single.state(700.0, 0.1, 1141.0);
    let double = example().state(700.0, 0.1, DENSITY);
    assert!(relative(f64::from(state.head), double.head) < 1.0e-6);
    assert!(relative(f64::from(state.torque), double.torque) < 1.0e-6);
  }
}
