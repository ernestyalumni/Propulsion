//! Chug: the slow instability in which chamber pressure, injector flow and feed
//! lines swing together (note, §7).
//!
//! The chamber is one volume of gas at one pressure. Propellant that enters now
//! burns one combustion lag later. Characteristic equation:
//! 1 + theta s + K_o e^{-s tau_o}/(1 + T_o s) + K_f e^{-s tau_f}/(1 + T_f s) = 0.
//! With one lag and no inertia it is that of NASA SP-194 §5.5.1; with one lag
//! per propellant that of NASA TN D-3080, Eq. 31.
//! C++ twin: `CombustionStability/Chug.h`.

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
  /// that the chamber does not chug.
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
  /// characteristic equation. The step, s, must not exceed the lags, the inertia
  /// times, or theta over one plus the gains; zero lags and times are allowed.
  pub fn simulate(
    &self,
    initial_pressure: T,
    step: T,
    steps: usize)
    -> Result<DelayTrajectory<T, 3>, CombustionStabilityError>
  {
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
