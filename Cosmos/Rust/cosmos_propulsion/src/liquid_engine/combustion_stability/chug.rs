//! Chug: the slow instability in which chamber pressure, injector flow and feed
//! lines swing together (note, §7).
//!
//! The chamber is one volume of gas at one pressure. Propellant that enters now
//! burns one combustion lag later. Characteristic equation: 1 + theta s + K_o
//! e^{-s tau_o}/(1 + T_o s) + K_f e^{-s tau_f}/(1 + T_f s) = 0. With one lag
//! and no inertia it is that of NASA SP-194 §5.5.1; with one lag per propellant
//! that of NASA TN D-3080, Eq. 31. C++ twin: `CombustionStability/Chug.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::root_finding::bracketed::brent_root;

use super::complex_number::ComplexNumber;
use super::delay_characteristic::{DelayCharacteristic, DelayTerm};
use super::delay_integration::{integrate_delay_equation, DelayTrajectory};
use super::{not_negative, positive, CombustionStabilityError};
use crate::liquid_engine::thrust_chamber::orifice::InjectedFluid;

const MAXIMUM_ROOT_ITERATIONS: usize = 200;

/// The feed line and injector of one liquid at its operating point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiquidFeed<T: RealField>
{
  /// kg/s.
  pub mass_flow: T,
  /// Pressure at the injector face, Pa.
  pub face_pressure: T,
  /// Pa.
  pub injector_pressure_drop: T,
  /// Loss of the line, taken to grow with the square of the flow, Pa.
  pub line_pressure_drop: T,
  /// Integral of dl/A from the constant-pressure source to the injector, 1/m.
  pub line_inertance: T,
}

/// How one propellant answers to the chamber pressure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PropellantLoop<T: RealField>
{
  flow_gain: T,
  inertia_time: T,
  combustion_lag: T,
}

impl<T: RealField> PropellantLoop<T>
{
  /// Flow gain g >= 0, the relative loss of flow per relative rise of pressure
  /// in steady state; inertia time T >= 0 of the feed line, s; combustion lag
  /// tau >= 0 from injection to burning, s.
  pub fn new(
    flow_gain: T,
    inertia_time: T,
    combustion_lag: T) -> Result<Self, CombustionStabilityError>
  {
    not_negative(flow_gain, CombustionStabilityError::NegativeFlowGain)?;
    not_negative(
      inertia_time, CombustionStabilityError::NegativeInertiaTime)?;
    not_negative(combustion_lag, CombustionStabilityError::NegativeLag)?;
    Ok(Self { flow_gain, inertia_time, combustion_lag })
  }

  /// A liquid fed through a line with inertia: g = p_f/(2 dp) and T = I mdot /
  /// (2 dp), with dp the drop of injector and line (note, §7.2).
  pub fn liquid(
    feed: &LiquidFeed<T>,
    combustion_lag: T) -> Result<Self, CombustionStabilityError>
  {
    use CombustionStabilityError::*;
    positive(feed.mass_flow, NonPositiveMassFlow)?;
    positive(feed.face_pressure, NonPositivePressure)?;
    positive(feed.injector_pressure_drop, NonPositivePressure)?;
    not_negative(feed.line_pressure_drop, NegativePressureDrop)?;
    not_negative(feed.line_inertance, NegativeInertance)?;
    let twice_drop = T::from_f64(2.0)
      * (feed.injector_pressure_drop + feed.line_pressure_drop);
    Self::new(
      feed.face_pressure / twice_drop,
      feed.line_inertance * feed.mass_flow / twice_drop,
      combustion_lag,
    )
  }

  /// A liquid or gas from a manifold of constant pressure, for an injector of
  /// the given stiffness ratio, pressure drop over face pressure.
  pub fn from_manifold(
    fluid: &InjectedFluid<T>,
    stiffness_ratio: T,
    combustion_lag: T) -> Result<Self, CombustionStabilityError>
  {
    positive(stiffness_ratio, CombustionStabilityError::NonPositiveRatio)?;
    let gain = T::zero() - fluid.flow_sensitivity(stiffness_ratio);
    Self::new(gain, T::zero(), combustion_lag)
  }

  /// g.
  pub fn flow_gain(&self) -> T { self.flow_gain }
  /// T, s.
  pub fn inertia_time(&self) -> T { self.inertia_time }
  /// tau, s.
  pub fn combustion_lag(&self) -> T { self.combustion_lag }
}

/// A combustion lag at which a disturbance neither grows nor decays.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NeutralLag<T: RealField>
{
  /// s.
  pub combustion_lag: T,
  /// rad/s.
  pub angular_frequency: T,
}

/// Chamber, injectors and feed lines for the slow instability.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChugModel<T: RealField>
{
  gas_residence_time: T,
  oxidizer_gain: T,
  fuel_gain: T,
  oxidizer: PropellantLoop<T>,
  fuel: PropellantLoop<T>,
}

impl<T: RealField> ChugModel<T>
{
  /// The gas residence time theta in s is `thrust_chamber`'s `stay_time`. The
  /// mixture ratio is oxidizer over fuel by mass of the injected streams, and
  /// `characteristic_velocity_slope` is d ln c* / d ln(mixture ratio) there:
  /// zero at the best mixture, positive on its fuel-rich side.
  pub fn new(
    gas_residence_time: T,
    mixture_ratio: T,
    characteristic_velocity_slope: T,
    oxidizer: PropellantLoop<T>,
    fuel: PropellantLoop<T>) -> Result<Self, CombustionStabilityError>
  {
    use CombustionStabilityError::*;
    positive(gas_residence_time, NonPositiveResidenceTime)?;
    positive(mixture_ratio, NonPositiveMixtureRatio)?;
    if !characteristic_velocity_slope.is_finite()
    {
      return Err(NonFiniteCharacteristicVelocitySlope);
    }
    let one = T::one();
    let oxidizer_share = mixture_ratio / (one + mixture_ratio);
    let fuel_share = one / (one + mixture_ratio);
    Ok(Self
    {
      gas_residence_time,
      oxidizer_gain: (oxidizer_share + characteristic_velocity_slope)
        * oxidizer.flow_gain,
      fuel_gain: (fuel_share - characteristic_velocity_slope)
        * fuel.flow_gain,
      oxidizer,
      fuel,
    })
  }

  /// theta, s.
  pub fn gas_residence_time(&self) -> T { self.gas_residence_time }
  /// K_o = (r/(1+r) + e) g_o.
  pub fn oxidizer_gain(&self) -> T { self.oxidizer_gain }
  /// K_f = (1/(1+r) - e) g_f.
  pub fn fuel_gain(&self) -> T { self.fuel_gain }
  pub fn oxidizer(&self) -> &PropellantLoop<T> { &self.oxidizer }
  pub fn fuel(&self) -> &PropellantLoop<T> { &self.fuel }

  /// (1 + theta s)(1 + T_o s)(1 + T_f s) + K_o (1 + T_f s) e^{-s tau_o}
  /// + K_f (1 + T_o s) e^{-s tau_f}.
  pub fn characteristic(
    &self) -> Result<DelayCharacteristic<T>, CombustionStabilityError>
  {
    let one = T::one();
    let theta = self.gas_residence_time;
    let first = self.oxidizer.inertia_time;
    let second = self.fuel.inertia_time;
    DelayCharacteristic::new(
      vec![
        one,
        theta + first + second,
        theta * (first + second) + first * second,
        theta * first * second],
      vec![
        DelayTerm
        {
          delay: self.oxidizer.combustion_lag,
          coefficients: vec![self.oxidizer_gain, self.oxidizer_gain * second],
        },
        DelayTerm
        {
          delay: self.fuel.combustion_lag,
          coefficients: vec![self.fuel_gain, self.fuel_gain * first],
        }],
    )
  }

  /// The number of growing disturbances, two for each oscillation. Zero means
  /// that the chamber does not chug. On the neutral curve itself the answer is
  /// [`RootOnLine`](CombustionStabilityError::RootOnLine).
  pub fn unstable_root_count(&self) -> Result<usize, CombustionStabilityError>
  {
    self.characteristic()?.roots_right_of(T::zero())
  }

  /// Growth rate, 1/s, and angular frequency, rad/s, of the disturbance that
  /// grows fastest or decays slowest.
  pub fn dominant_root(
    &self) -> Result<ComplexNumber<T>, CombustionStabilityError>
  {
    self.characteristic()?.dominant_root()
  }

  /// The shortest lag, common to both propellants, at which this chamber begins
  /// to chug; `None` if K_o + K_f <= 1, when no lag can make it chug (note,
  /// §7.5). The lags of the two loops are not used. Below the neutral lag the
  /// chamber is stable, above it unstable.
  pub fn neutral_common_lag(
    &self) -> Result<Option<NeutralLag<T>>, CombustionStabilityError>
  {
    let zero = T::zero();
    let one = T::one();
    if !(self.oxidizer_gain >= zero && self.fuel_gain >= zero)
    {
      return Err(CombustionStabilityError::NegativeLoopGain);
    }
    let total = self.oxidizer_gain + self.fuel_gain;
    if !(total > one)
    {
      return Ok(None);
    }
    let theta = self.gas_residence_time;
    let feed = |omega: T|
    {
      let share = |gain: T, inertia_time: T|
        ComplexNumber::from_real(gain)
          / ComplexNumber::new(one, omega * inertia_time);
      share(self.oxidizer_gain, self.oxidizer.inertia_time)
        + share(self.fuel_gain, self.fuel.inertia_time)
    };
    let highest = (total * total - one).square_root() / theta;
    let excess = |omega: T| ComplexNumber::new(one, omega * theta).modulus()
      - feed(omega).modulus();
    let angular_frequency = if excess(highest) <= zero
    {
      // Without inertia the bound is the root itself, up to rounding.
      highest
    }
    else
    {
      brent_root(excess, zero, highest, zero, MAXIMUM_ROOT_ITERATIONS)
        .map_err(|_| CombustionStabilityError::DominantRootNotFound)?
    };
    let combustion_lag = (T::pi() + feed(angular_frequency).argument()
      - (angular_frequency * theta).arctangent()) / angular_frequency;
    Ok(Some(NeutralLag { combustion_lag, angular_frequency }))
  }

  /// The relative disturbances of chamber pressure, oxidizer flow and fuel flow
  /// at the injector, after the pressure of a steady chamber has jumped by
  /// `initial_pressure` at t = 0. Integrated from the balance laws, without the
  /// characteristic equation. The step, s, must not exceed the lags, the
  /// inertia times, or theta over one plus the gains; zero lags and times are
  /// allowed.
  pub fn simulate(
    &self,
    initial_pressure: T,
    step: T,
    steps: usize)
    -> Result<DelayTrajectory<T, 3>, CombustionStabilityError>
  {
    if !initial_pressure.is_finite()
    {
      return Err(CombustionStabilityError::NonFiniteInitialPressure);
    }
    let zero = T::zero();
    let one = T::one();
    let gains = one + self.oxidizer_gain.absolute_value()
      + self.fuel_gain.absolute_value();
    if !(step <= self.gas_residence_time / gains)
    {
      return Err(CombustionStabilityError::StepOutOfRange);
    }
    for time in [self.oxidizer.inertia_time, self.fuel.inertia_time]
    {
      if time > zero && step > time
      {
        return Err(CombustionStabilityError::StepOutOfRange);
      }
    }
    let loops = [self.oxidizer, self.fuel];
    let shares = [
      ratio_or_zero(self.oxidizer_gain, self.oxidizer.flow_gain),
      ratio_or_zero(self.fuel_gain, self.fuel.flow_gain)];
    // Without inertia the flow follows the pressure at once and is no state.
    let flow = |state: &[T; 3], index: usize|
    {
      if loops[index].inertia_time > zero
      {
        state[index + 1]
      }
      else
      {
        zero - loops[index].flow_gain * state[0]
      }
    };
    let rate = |_: T, state: &[T; 3], earlier: &dyn Fn(T) -> [T; 3]|
    {
      let mut rates = [zero; 3];
      let mut burning = zero;
      for index in 0..2
      {
        let injected = earlier(loops[index].combustion_lag);
        burning = burning + shares[index] * flow(&injected, index);
        if loops[index].inertia_time > zero
        {
          rates[index + 1] =
            (zero - loops[index].flow_gain * state[0] - state[index + 1])
              / loops[index].inertia_time;
        }
      }
      rates[0] = (burning - state[0]) / self.gas_residence_time;
      rates
    };
    let history = |time: T|
    {
      if time < zero { [zero; 3] } else { [initial_pressure, zero, zero] }
    };
    let mut trajectory = integrate_delay_equation(
      &history,
      &rate,
      &[self.oxidizer.combustion_lag, self.fuel.combustion_lag],
      step,
      steps)?;
    for state in &mut trajectory.states
    {
      *state = [state[0], flow(state, 0), flow(state, 1)];
    }
    Ok(trajectory)
  }
}

fn ratio_or_zero<T: RealField>(numerator: T, denominator: T) -> T
{
  if denominator > T::zero() { numerator / denominator } else { T::zero() }
}

/// The longest stable combustion lag over the gas residence time, for liquids
/// with one stiffness ratio, one lag, no inertia and c* at its best mixture:
/// (pi - arctan W)/W with W^2 = 1/(4 s^2) - 1 (note, §7.6). `None` for a
/// stiffness of 1/2 or more, which is stable for every lag.
pub fn neutral_lag_ratio<T: RealField>(
  stiffness_ratio: T) -> Result<Option<T>, CombustionStabilityError>
{
  positive(stiffness_ratio, CombustionStabilityError::NonPositiveRatio)?;
  let one = T::one();
  let gain = one / (T::from_f64(2.0) * stiffness_ratio);
  if !(gain > one)
  {
    return Ok(None);
  }
  let frequency = ((gain - one) * (gain + one)).square_root();
  Ok(Some((T::pi() - frequency.arctangent()) / frequency))
}

/// The least stable stiffness ratio, injector pressure drop over face pressure,
/// for a given combustion lag over gas residence time: the inverse of
/// [`neutral_lag_ratio`]. It tends to lag/(pi theta) for short lags and to 1/2
/// for long ones.
pub fn neutral_stiffness_ratio<T: RealField>(
  lag_ratio: T) -> Result<T, CombustionStabilityError>
{
  let error = CombustionStabilityError::NonPositiveRatio;
  positive(lag_ratio, error)?;
  let one = T::one();
  let two = T::from_f64(2.0);
  let highest = T::pi() / lag_ratio;
  let frequency = brent_root(
    |frequency: T| frequency * lag_ratio + frequency.arctangent() - T::pi(),
    highest / two,
    highest,
    T::zero(),
    MAXIMUM_ROOT_ITERATIONS,
  ).map_err(|_| error)?;
  Ok(one / (two * ComplexNumber::new(one, frequency).modulus()))
}

#[cfg(test)]
mod tests
{
  use super::*;
  use super::super::delay_integration::fit_oscillation;
  use crate::liquid_engine::thrust_chamber::orifice::IncompressibleLiquid;
  use crate::solid_rocket_motor::combustion_products::CombustionProducts;
  use core::f64::consts::PI;

  type Complex = ComplexNumber<f64>;

  /// Both propellants liquid with one stiffness and one lag, c* at its best.
  fn simple(theta: f64, stiffness: f64, lag: f64) -> ChugModel<f64>
  {
    let feed =
      PropellantLoop::new(1.0 / (2.0 * stiffness), 0.0, lag).unwrap();
    ChugModel::new(theta, 3.0, 0.0, feed, feed).unwrap()
  }

  /// An engine with inertia in both lines and a slope of c*.
  fn general(oxidizer_lag: f64, fuel_lag: f64) -> ChugModel<f64>
  {
    ChugModel::new(
      1.4e-3,
      2.6,
      -0.08,
      PropellantLoop::new(3.4, 0.9e-3, oxidizer_lag).unwrap(),
      PropellantLoop::new(2.1, 0.4e-3, fuel_lag).unwrap()).unwrap()
  }

  /// The characteristic function as it stands in the note, §7.3, before it is
  /// multiplied out.
  fn balance(model: &ChugModel<f64>, s: Complex) -> Complex
  {
    let feed = |gain: f64, line: &PropellantLoop<f64>|
      s.scaled(-line.combustion_lag()).exponential().scaled(gain)
        / (Complex::one() + s.scaled(line.inertia_time()));
    Complex::one() + s.scaled(model.gas_residence_time())
      + feed(model.oxidizer_gain(), model.oxidizer())
      + feed(model.fuel_gain(), model.fuel())
  }

  #[test]
  fn dominant_roots_satisfy_the_balance_they_come_from()
  {
    for (oxidizer_lag, fuel_lag) in
      [(1.0e-4, 1.0e-4), (2.0e-3, 0.3e-3), (0.0, 1.0e-3), (8.0e-3, 8.0e-3)]
    {
      let model = general(oxidizer_lag, fuel_lag);
      let root = model.dominant_root().unwrap();
      let residual = balance(&model, root).modulus();
      assert!(residual < 1.0e-11, "{oxidizer_lag} {residual}");
      let unstable = model.unstable_root_count().unwrap() > 0;
      assert_eq!(root.real > 0.0, unstable);
    }
  }

  #[test]
  fn dominant_roots_agree_with_a_discretized_delay_equation()
  {
    // Eigenvalues of the generator of the same three delay equations, on 30 and
    // 60 Chebyshev points of the history, in 1/ms: NumPy 2.5.5. Lags in ms.
    let table = [
      (0.8, 0.8, -0.102827253839, 1.437491287503),
      (3.0, 0.5, 0.019064785419, 0.734935818265),
      (1.0, 0.0, -0.237772240039, 1.308147620943),
      (2.0, 0.3, -0.026056631313, 0.947697716006),
      (8.0, 8.0, 0.097155674383, 0.318337064733)];
    for (oxidizer_lag, fuel_lag, real, imaginary) in table
    {
      let model = general(oxidizer_lag * 1.0e-3, fuel_lag * 1.0e-3);
      let root = model.dominant_root().unwrap().scaled(1.0e-3);
      let error = (root - Complex::new(real, imaginary)).modulus();
      assert!(error < 2.0e-12, "{oxidizer_lag} {fuel_lag} {error}");
    }
  }

  #[test]
  fn without_a_lag_there_is_no_chug()
  {
    for gain in [0.1, 3.0, 300.0]
    {
      for inertia_time in [0.0, 1.0e-4, 1.0]
      {
        let feed = PropellantLoop::new(gain, inertia_time, 0.0).unwrap();
        let other = PropellantLoop::new(gain, 0.3e-3, 0.0).unwrap();
        let model = ChugModel::new(1.0e-3, 2.5, 0.05, feed, other).unwrap();
        assert_eq!(model.unstable_root_count(), Ok(0));
        assert!(model.dominant_root().unwrap().real < 0.0);
      }
    }
  }

  #[test]
  fn the_neutral_lag_is_where_the_first_pair_of_roots_crosses()
  {
    let neutral = general(0.0, 0.0).neutral_common_lag().unwrap().unwrap();
    let (lag, omega) = (neutral.combustion_lag, neutral.angular_frequency);
    let on_axis =
      balance(&general(lag, lag), Complex::new(0.0, omega)).modulus();
    assert!(on_axis < 1.0e-12, "{on_axis}");
    let count = |lag: f64| general(lag, lag).unstable_root_count().unwrap();
    for turn in 0..4
    {
      let crossing = lag + turn as f64 * 2.0 * PI / omega;
      assert_eq!(count(crossing * (1.0 - 1.0e-6)), 2 * turn);
      assert_eq!(count(crossing * (1.0 + 1.0e-6)), 2 * turn + 2);
    }
  }

  #[test]
  fn equal_line_inertias_leave_a_slow_motion_of_the_flows()
  {
    // Flows disturbed so that what burns stays the same return like e^{-t/T},
    // whatever the gains and the lags are.
    let inertia_time = 8.0e-3_f64;
    let model = ChugModel::new(
      1.0e-3, 2.5, 0.05,
      PropellantLoop::new(0.9, inertia_time, 0.4e-3).unwrap(),
      PropellantLoop::new(1.4, inertia_time, 0.9e-3).unwrap()).unwrap();
    let root = model.dominant_root().unwrap();
    assert!((root.real * inertia_time + 1.0).abs() < 1.0e-10, "{root:?}");
    assert_eq!(root.imaginary, 0.0);
  }

  #[test]
  fn a_total_gain_of_one_or_less_is_stable_for_every_lag()
  {
    for lag in [1.0e-5, 1.0e-3, 0.03]
    {
      assert_eq!(simple(1.0e-3, 0.501, lag).unstable_root_count(), Ok(0));
    }
    let limit = simple(1.0e-3, 0.5, 1.0e-3);
    assert_eq!(limit.neutral_common_lag(), Ok(None));
    assert!(simple(1.0e-3, 0.49, 0.0).neutral_common_lag().unwrap().is_some());
    assert_eq!(neutral_lag_ratio(0.5), Ok(None));
  }

  #[test]
  fn the_curve_of_the_rule_of_thumb()
  {
    // Largest stable lag over residence time, SciPy 1.18.1, brentq at 1e-15.
    let table = [
      (0.05_f64, 0.1679_f64), (0.08, 0.2807), (0.10, 0.3617), (0.15, 0.5898),
      (0.20, 0.8652), (0.25, 1.2092), (0.30, 1.6607), (0.40, 3.3308),
      (0.45, 5.5553)];
    for (stiffness, ratio) in table
    {
      let found = neutral_lag_ratio(stiffness).unwrap().unwrap();
      assert!((found - ratio).abs() < 1.0e-4, "{stiffness} {found}");
      let back = neutral_stiffness_ratio(found).unwrap();
      assert!((back / stiffness - 1.0).abs() < 1.0e-13);
      let general = simple(2.0e-3, stiffness, 0.0).neutral_common_lag();
      let lag = general.unwrap().unwrap().combustion_lag;
      assert!((lag / (2.0e-3 * found) - 1.0).abs() < 1.0e-12);
    }
    // Short lags need lag/(pi theta), long ones a half.
    let short: f64 = neutral_stiffness_ratio(1.0e-4).unwrap();
    assert!((short / (1.0e-4 / PI) - 1.0).abs() < 1.0e-4);
    let long: f64 = neutral_stiffness_ratio(1.0e4).unwrap();
    assert!(long < 0.5 && long > 0.4999);
  }

  #[test]
  fn sp_194_example_of_a_chugging_chamber()
  {
    // NASA SP-194 §5.5.1: r = 5.2, c* = 7920 ft/s, dc*/dr = -185 ft/s,
    // residence time 0.7 ms, fuel drop 0.8 of the chamber pressure. The report
    // gives a total gain of 0.894 for an oxidizer drop of 0.5 and 1.372 for
    // 0.3, and in the second case a neutral lag of 1.78 ms.
    let ratio = 5.2;
    let slope = -185.0 * ratio / 7920.0;
    let model = |oxidizer_stiffness: f64|
    {
      let feed = |stiffness: f64|
        PropellantLoop::new(0.5 / stiffness, 0.0, 0.0).unwrap();
      ChugModel::new(
        0.7e-3, ratio, slope, feed(oxidizer_stiffness), feed(0.8)).unwrap()
    };
    let gain = |model: &ChugModel<f64>| model.oxidizer_gain()
      + model.fuel_gain();
    assert!((gain(&model(0.5)) - 0.894).abs() < 5.0e-4);
    assert!((gain(&model(0.3)) - 1.372).abs() < 5.0e-4);
    assert_eq!(model(0.5).neutral_common_lag(), Ok(None));
    let neutral = model(0.3).neutral_common_lag().unwrap().unwrap();
    assert!((neutral.combustion_lag - 1.78e-3).abs() < 5.0e-6);
  }

  #[test]
  fn a_smaller_fuel_drop_can_cure_a_chugging_engine()
  {
    // If the fuel burns at once, F = 1 + K_f + theta s + K_o e^{-s tau}: stable
    // for every oxidizer lag when K_o <= 1 + K_f. More fuel gain, that is less
    // fuel drop, helps. NASA TN D-3080 found this in an engine.
    let model = |fuel_stiffness: f64, lag: f64| ChugModel::new(
      1.0e-3,
      4.0,
      0.0,
      PropellantLoop::new(1.0 / (2.0 * 0.25), 0.0, lag).unwrap(),
      PropellantLoop::new(1.0 / (2.0 * fuel_stiffness), 0.0, 0.0).unwrap())
      .unwrap();
    assert_eq!(model(0.4, 5.0e-3).unstable_root_count(), Ok(2));
    assert!((model(1.0 / 6.0, 1.0).fuel_gain() - 0.6).abs() < 1.0e-15);
    for lag in [1.0e-3, 5.0e-3, 0.05]
    {
      assert_eq!(model(0.99 / 6.0, lag).unstable_root_count(), Ok(0));
    }
    assert!(model(1.01 / 6.0, 0.8).unstable_root_count().unwrap() > 0);
  }

  #[test]
  fn a_chamber_whose_temperature_may_change_chugs_at_a_shorter_lag()
  {
    // Note, §7.7. Ratios of the critical lags computed with SciPy 1.18.1.
    let table = [
      (1.14, 0.1, 0.887), (1.14, 0.2, 0.905), (1.14, 0.3, 0.932),
      (1.25, 0.1, 0.815), (1.25, 0.2, 0.842), (1.25, 0.3, 0.887)];
    for (gamma, stiffness, expected) in table
    {
      let gain = 1.0 / (2.0 * stiffness);
      let uniform = neutral_lag_ratio(stiffness).unwrap().unwrap();
      let stable = |lag: f64| DelayCharacteristic::new(
        vec![2.0, 3.0 + 1.0 / gamma, 2.0 / gamma],
        vec![DelayTerm
          { delay: lag, coefficients: vec![2.0 * gain, 2.0 * gain] }])
        .unwrap().roots_right_of(0.0) == Ok(0);
      let (mut low, mut high) = (0.5 * uniform, uniform);
      assert!(stable(low) && !stable(high));
      for _ in 0..20
      {
        let middle = (low + high) / 2.0;
        if stable(middle) { low = middle } else { high = middle }
      }
      assert!((low / uniform - expected).abs() < 6.0e-4, "{gamma} {low}");
    }
  }

  /// Growth and frequency of the simulated chamber pressure, from the last
  /// third of the record.
  fn simulated(model: &ChugModel<f64>, step: f64, steps: usize) -> Complex
  {
    let record = model.simulate(1.0e-3, step, steps).unwrap().component(0);
    let omega = model.dominant_root().unwrap().imaginary;
    let stride = ((0.3 / (omega * step)) as usize).max(1);
    let late: Vec<f64> =
      record[2 * steps / 3..].iter().step_by(stride).copied().collect();
    fit_oscillation(&late, stride as f64 * step).unwrap()
  }

  #[test]
  fn growth_in_time_equals_the_real_part_of_the_dominant_root()
  {
    let cases = [
      simple(1.0e-3, 0.2, 0.7e-3),
      simple(1.0e-3, 0.2, 1.1e-3),
      general(0.8e-3, 0.8e-3),
      general(3.0e-3, 0.5e-3),
      general(1.0e-3, 0.0)];
    for model in cases
    {
      let root = model.dominant_root().unwrap();
      let found = simulated(&model, 1.0e-5, 6000);
      let error = (found - root).modulus() / root.modulus();
      assert!(error < 1.0e-5, "{root:?} {found:?}");
    }
  }

  #[test]
  fn the_neutral_curve_separates_growing_from_decaying_records()
  {
    for stiffness in [0.1, 0.2, 0.35]
    {
      let neutral = 1.0e-3 * neutral_lag_ratio(stiffness).unwrap().unwrap();
      for (factor, grows) in [(0.98, false), (1.02, true)]
      {
        let model = simple(1.0e-3, stiffness, factor * neutral);
        let growth = simulated(&model, neutral / 100.0, 9000).real;
        assert_eq!(growth > 0.0, grows, "{stiffness} {factor} {growth}");
      }
    }
  }

  #[test]
  fn the_simulated_state_obeys_the_steady_flow_law_of_the_injectors()
  {
    let model = simple(1.0e-3, 0.2, 0.7e-3);
    let trajectory = model.simulate(2.0e-3, 1.0e-5, 100).unwrap();
    assert_eq!(trajectory.states[0], [2.0e-3, -5.0e-3, -5.0e-3]);
    for state in &trajectory.states
    {
      assert!((state[1] + 2.5 * state[0]).abs() < 1.0e-18);
    }
    // Until the first changed propellant burns, the pressure only relaxes.
    let relaxed = 2.0e-3 * (-0.5_f64).exp();
    assert!((trajectory.states[50][0] - relaxed).abs() < 1.0e-12);
  }

  #[test]
  fn gains_come_from_the_operating_point_of_line_and_injector()
  {
    let feed = LiquidFeed
    {
      mass_flow: 100.0,
      face_pressure: 1.0e7,
      injector_pressure_drop: 1.5e6,
      line_pressure_drop: 0.5e6,
      line_inertance: 400.0,
    };
    let line: PropellantLoop<f64> =
      PropellantLoop::liquid(&feed, 1.0e-3).unwrap();
    assert!((line.flow_gain() - 2.5).abs() < 1.0e-15);
    assert!((line.inertia_time() - 0.01).abs() < 1.0e-17);
    // The same from the steady law mdot = c sqrt(p_s - p) by a difference.
    let flow = |face_pressure: f64| 100.0
      * ((1.2e7 - face_pressure) / 2.0e6_f64).sqrt();
    let slope = (flow(1.0e7 + 10.0) - flow(1.0e7 - 10.0)) / 20.0;
    let gain = -slope * 1.0e7 / 100.0;
    assert!((gain / line.flow_gain() - 1.0).abs() < 1.0e-8);

    let liquid =
      InjectedFluid::Liquid(IncompressibleLiquid::new(1100.0).unwrap());
    let decoupled: PropellantLoop<f64> =
      PropellantLoop::from_manifold(&liquid, 0.2, 1.0e-3).unwrap();
    assert!((decoupled.flow_gain() - 2.5).abs() < 1.0e-15);
    assert_eq!(decoupled.inertia_time(), 0.0);
    // A gas injector is softer than a liquid one at equal drop, and a choked
    // one does not feel the chamber.
    let gas = InjectedFluid::Gas(
      CombustionProducts::new(700.0, 0.02, 1.3, 8.314462618).unwrap());
    let soft = PropellantLoop::from_manifold(&gas, 0.2, 0.0).unwrap();
    assert!(soft.flow_gain() > 0.0 && soft.flow_gain() < 2.5);
    let choked = PropellantLoop::from_manifold(&gas, 1.5, 0.0).unwrap();
    assert_eq!(choked.flow_gain(), 0.0);
  }

  #[test]
  fn impossible_feeds_and_chambers_are_refused()
  {
    use CombustionStabilityError::*;
    let new = PropellantLoop::<f64>::new;
    assert_eq!(new(-1.0, 0.0, 0.0), Err(NegativeFlowGain));
    assert_eq!(new(1.0, -1.0, 0.0), Err(NegativeInertiaTime));
    assert_eq!(new(1.0, 0.0, f64::NAN), Err(NegativeLag));
    let good = LiquidFeed
    {
      mass_flow: 1.0,
      face_pressure: 1.0,
      injector_pressure_drop: 1.0,
      line_pressure_drop: 0.0,
      line_inertance: 0.0,
    };
    let liquid = |feed: LiquidFeed<f64>| PropellantLoop::liquid(&feed, 0.0);
    assert!(liquid(good).is_ok());
    assert_eq!(
      liquid(LiquidFeed { mass_flow: 0.0, ..good }), Err(NonPositiveMassFlow));
    assert_eq!(
      liquid(LiquidFeed { face_pressure: 0.0, ..good }),
      Err(NonPositivePressure));
    assert_eq!(
      liquid(LiquidFeed { injector_pressure_drop: 0.0, ..good }),
      Err(NonPositivePressure));
    assert_eq!(
      liquid(LiquidFeed { line_pressure_drop: -1.0, ..good }),
      Err(NegativePressureDrop));
    assert_eq!(
      liquid(LiquidFeed { line_inertance: -1.0, ..good }),
      Err(NegativeInertance));
    let line = new(2.0, 0.0, 1.0e-3).unwrap();
    let chamber = |theta: f64, ratio: f64, slope: f64|
      ChugModel::new(theta, ratio, slope, line, line);
    assert_eq!(chamber(0.0, 3.0, 0.0), Err(NonPositiveResidenceTime));
    assert_eq!(chamber(1.0e-3, 0.0, 0.0), Err(NonPositiveMixtureRatio));
    assert_eq!(
      chamber(1.0e-3, 3.0, f64::NAN),
      Err(NonFiniteCharacteristicVelocitySlope));
    // y_f = 1/4: a steeper c* turns the sign of the fuel loop.
    let steep = chamber(1.0e-3, 3.0, 0.3).unwrap();
    assert_eq!(steep.neutral_common_lag(), Err(NegativeLoopGain));
    assert!(steep.unstable_root_count().is_ok());
    let fine = chamber(1.0e-3, 3.0, 0.0).unwrap();
    assert_eq!(
      fine.simulate(1.0, 0.5e-3, 3).map(|_| ()), Err(StepOutOfRange));
    assert_eq!(
      fine.simulate(f64::INFINITY, 1.0e-5, 3).map(|_| ()),
      Err(NonFiniteInitialPressure));
    for bad in [0.0, -1.0, f64::NAN]
    {
      assert_eq!(neutral_lag_ratio(bad), Err(NonPositiveRatio));
      assert_eq!(neutral_stiffness_ratio(bad), Err(NonPositiveRatio));
    }
  }

  #[test]
  fn single_precision_gives_the_same_answer()
  {
    let feed = PropellantLoop::new(2.5_f32, 2.0e-4, 1.0e-3).unwrap();
    let model = ChugModel::new(1.0e-3_f32, 3.0, 0.0, feed, feed).unwrap();
    let wide = PropellantLoop::new(2.5_f64, 2.0e-4, 1.0e-3).unwrap();
    let reference = ChugModel::new(1.0e-3_f64, 3.0, 0.0, wide, wide).unwrap();
    assert_eq!(model.unstable_root_count(), reference.unstable_root_count());
    let root = model.dominant_root().unwrap();
    let expected = reference.dominant_root().unwrap();
    assert!((root.real as f64 - expected.real).abs()
      < 1.0e-3 * expected.modulus());
  }
}
