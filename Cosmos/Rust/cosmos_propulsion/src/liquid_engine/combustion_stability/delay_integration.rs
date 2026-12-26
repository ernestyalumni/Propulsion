//! Delay equations x'(t) = f(t, x(t), x(t - tau_1), ...) integrated in time by
//! the method of steps, and growth read from a record (note, §9).
//!
//! The step is no longer than the shortest delay, so classical Runge-Kutta sees
//! only delayed values that are already known. Between stored points they come
//! from the cubic Hermite polynomial, whose error keeps the method at order
//! four. C++ twin: `CombustionStability/DelayIntegration.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::ode::runge_kutta::classical_4::runge_kutta_4_step;

use super::complex_number::ComplexNumber;
use super::{positive, CombustionStabilityError};

/// States at t = 0, step, 2 step, ...
#[derive(Clone, Debug, PartialEq)]
pub struct DelayTrajectory<T: RealField, const N: usize>
{
  /// s.
  pub step: T,
  pub states: Vec<[T; N]>,
}

impl<T: RealField, const N: usize> DelayTrajectory<T, N>
{
  /// One component of the state at every time.
  pub fn component(&self, index: usize) -> Vec<T>
  {
    self.states.iter().map(|state| state[index]).collect()
  }
}

/// Integrates over `steps` steps. `history` gives the state for t <= 0. `rate`
/// receives the time, the state and a function that returns the state one delay
/// earlier; it may ask for the `delays` listed, and no others. The step must be
/// positive and no longer than the shortest positive delay; whether it resolves
/// the motion is for the caller to decide.
pub fn integrate_delay_equation<T, const N: usize, History, Rate>(
  history: &History,
  rate: &Rate,
  delays: &[T],
  step: T,
  steps: usize)
  -> Result<DelayTrajectory<T, N>, CombustionStabilityError>
where
  T: RealField,
  History: Fn(T) -> [T; N],
  Rate: Fn(T, &[T; N], &dyn Fn(T) -> [T; N]) -> [T; N],
{
  let zero = T::zero();
  positive(step, CombustionStabilityError::StepOutOfRange)?;
  if delays.iter().any(|&delay| !(delay == zero || delay >= step))
  {
    return Err(CombustionStabilityError::StepOutOfRange);
  }
  let mut states = vec![history(zero)];
  let mut rates: Vec<[T; N]> = Vec::with_capacity(steps + 1);
  for index in 0..steps
  {
    let time = T::from_f64(index as f64) * step;
    let state = states[index];
    let at_start = {
      let earlier = |delay: T|
      {
        if delay == zero
        {
          return state;
        }
        past_state(history, &states, &rates, step, time - delay)
      };
      rate(time, &state, &earlier)
    };
    rates.push(at_start);
    let field = |stage_time: T, stage: &[T; N]| -> [T; N]
    {
      let earlier = |delay: T|
      {
        if delay == zero
        {
          return *stage;
        }
        past_state(history, &states, &rates, step, stage_time - delay)
      };
      rate(stage_time, stage, &earlier)
    };
    let next = runge_kutta_4_step(&field, time, &state, step);
    states.push(next);
  }
  Ok(DelayTrajectory { step, states })
}

/// The state at an earlier time: the history up to zero, then the cubic Hermite
/// polynomial of the interval that holds the time.
fn past_state<T: RealField, const N: usize, History: Fn(T) -> [T; N]>(
  history: &History,
  states: &[[T; N]],
  rates: &[[T; N]],
  step: T,
  time: T) -> [T; N]
{
  let zero = T::zero();
  let one = T::one();
  let two = T::from_f64(2.0);
  let three = T::from_f64(3.0);
  // The last point with a known rate ends the last interval.
  let intervals = rates.len().saturating_sub(1);
  if time < zero || intervals == 0
  {
    return history(time.minimum(zero));
  }
  let position = time / step;
  let index = (position.floor().to_f64() as usize).min(intervals - 1);
  let s = position - T::from_f64(index as f64);
  let r = one - s;
  let value_0 = (one + two * s) * r * r;
  let value_1 = s * s * (three - two * s);
  let slope_0 = s * r * r * step;
  let slope_1 = zero - s * s * r * step;
  let mut result = [zero; N];
  for i in 0..N
  {
    result[i] = value_0 * states[index][i] + value_1 * states[index + 1][i]
      + slope_0 * rates[index][i] + slope_1 * rates[index + 1][i];
  }
  result
}

/// Growth rate, 1/s, and angular frequency, rad/s, of a record that holds one
/// growing or decaying oscillation, sampled every `interval` seconds. Two
/// coefficients of the recurrence of such samples are fitted by least squares.
///
/// The interval must be shorter than half a period. Points of large amplitude
/// weigh most; cut away the start of a decaying record if other motions are
/// still in it.
pub fn fit_oscillation<T: RealField>(
  samples: &[T],
  interval: T) -> Result<ComplexNumber<T>, CombustionStabilityError>
{
  let error = CombustionStabilityError::NotAnOscillation;
  positive(interval, error)?;
  if samples.len() < 4
  {
    return Err(error);
  }
  let scale = samples.iter()
    .fold(T::zero(), |largest, y| largest.maximum(y.absolute_value()));
  if !(scale > T::zero() && scale.is_finite())
  {
    return Err(error);
  }
  let mut middle_middle = T::zero();
  let mut middle_before = T::zero();
  let mut before_before = T::zero();
  let mut after_middle = T::zero();
  let mut after_before = T::zero();
  for triple in samples.windows(3)
  {
    let before = triple[0] / scale;
    let middle = triple[1] / scale;
    let after = triple[2] / scale;
    middle_middle = middle_middle + middle * middle;
    middle_before = middle_before + middle * before;
    before_before = before_before + before * before;
    after_middle = after_middle + after * middle;
    after_before = after_before + after * before;
  }
  // after = first middle - second before.
  let determinant =
    middle_middle * before_before - middle_before * middle_before;
  let first = (after_middle * before_before - after_before * middle_before)
    / determinant;
  let second = (after_middle * middle_before - after_before * middle_middle)
    / determinant;
  let two = T::from_f64(2.0);
  if !(second > T::zero() && second.is_finite())
  {
    return Err(error);
  }
  let cosine = first / (two * second.square_root());
  if !(cosine.absolute_value() < T::one())
  {
    return Err(error);
  }
  Ok(ComplexNumber::new(
    second.natural_logarithm() / (two * interval),
    cosine.arccosine() / interval,
  ))
}

#[cfg(test)]
mod tests
{
  use super::*;
  use core::f64::consts::PI;

  /// x' = -x(t) - gain x(t - delay), started on its own growing or decaying
  /// oscillation e^{st}, so that the exact solution is known.
  fn error_at_the_end(gain: f64, delay: f64, root: ComplexNumber<f64>,
    steps: usize) -> f64
  {
    let exact = |t: f64| [(root.scaled(t)).exponential().real];
    let end = 6.0;
    let trajectory = integrate_delay_equation(
      &exact,
      &|_, x: &[f64; 1], earlier| [-x[0] - gain * earlier(delay)[0]],
      &[delay],
      end / steps as f64,
      steps).unwrap();
    (trajectory.states[steps][0] - exact(end)[0]).abs()
  }

  #[test]
  fn the_method_has_order_four_whether_or_not_the_step_divides_the_delay()
  {
    use super::super::delay_characteristic::{DelayCharacteristic, DelayTerm};
    for (gain, delay) in [(2.0, 1.0), (3.0, 0.7310585786)]
    {
      let root = DelayCharacteristic::new(
        vec![1.0, 1.0],
        vec![DelayTerm { delay, coefficients: vec![gain] }]).unwrap()
        .dominant_root().unwrap();
      let coarse = error_at_the_end(gain, delay, root, 60);
      let fine = error_at_the_end(gain, delay, root, 240);
      let order = (coarse / fine).log(4.0);
      assert!((3.7..4.4).contains(&order), "{delay} {order}");
      assert!(fine < 1.0e-6, "{fine}");
    }
  }

  #[test]
  fn the_method_of_steps_reproduces_the_piecewise_polynomial_solution()
  {
    // x' = -x(t - 1), x = 1 for t <= 0: 1 - t, then 1 - t + (t - 1)^2 / 2, then
    // - (t - 2)^3 / 6 in addition. Up to cubic pieces RK4 is exact.
    let step = 0.05;
    let trajectory = integrate_delay_equation(
      &|_| [1.0_f64],
      &|_, _: &[f64; 1], earlier| [-earlier(1.0)[0]],
      &[1.0],
      step,
      60).unwrap();
    for (index, state) in trajectory.states.iter().enumerate()
    {
      let t = index as f64 * step;
      let mut exact = 1.0 - t;
      if t > 1.0 { exact += (t - 1.0).powi(2) / 2.0; }
      if t > 2.0 { exact -= (t - 2.0).powi(3) / 6.0; }
      assert!((state[0] - exact).abs() < 1.0e-14, "{t}");
    }
  }

  #[test]
  fn a_zero_delay_is_an_ordinary_differential_equation()
  {
    let trajectory = integrate_delay_equation(
      &|_| [1.0_f64, 0.0],
      &|_, x: &[f64; 2], earlier| [x[1], -earlier(0.0)[0]],
      &[0.0],
      0.01,
      628).unwrap();
    let (last, time) = (trajectory.states[628], 6.28_f64);
    assert!((last[0] - time.cos()).abs() < 1.0e-9);
    assert!((last[1] + time.sin()).abs() < 1.0e-9);
  }

  #[test]
  fn growth_and_frequency_are_read_from_samples()
  {
    for (growth, omega) in [(3.0, 50.0), (-7.0, 20.0), (0.0, 1.0)]
    {
      let interval = 0.3 / omega;
      let samples: Vec<f64> = (0..200)
        .map(|k| k as f64 * interval)
        .map(|t| 5.0e6 * (growth * t).exp() * (omega * t + 0.4).cos())
        .collect();
      let found = fit_oscillation(&samples, interval).unwrap();
      assert!((found.real - growth).abs() < 1.0e-10 * omega);
      assert!((found.imaginary / omega - 1.0).abs() < 1.0e-11);
    }
  }

  #[test]
  fn records_without_an_oscillation_and_bad_steps_are_refused()
  {
    let error = Err(CombustionStabilityError::NotAnOscillation);
    let decay: Vec<f64> = (0..20).map(|k| (-0.1 * k as f64).exp()).collect();
    assert_eq!(fit_oscillation(&decay, 1.0), error);
    let doubled: Vec<f64> =
      (0..20).map(|k| 0.9_f64.powi(k) + 0.5_f64.powi(k)).collect();
    assert_eq!(fit_oscillation(&doubled, 1.0), error);
    assert_eq!(fit_oscillation(&[0.0; 9], 1.0), error);
    assert_eq!(fit_oscillation(&[1.0, 0.0, -1.0], 1.0), error);
    let wave: Vec<f64> = (0..9).map(|k| (k as f64).cos()).collect();
    assert_eq!(fit_oscillation(&wave, 0.0), error);
    assert!(fit_oscillation(&wave, 1.0).unwrap().imaginary < PI);

    let run = |delay: f64, step: f64| integrate_delay_equation(
      &|_| [1.0],
      &|_, _: &[f64; 1], earlier| [-earlier(delay)[0]],
      &[delay],
      step,
      3).map(|trajectory| trajectory.states.len());
    let step_error = Err(CombustionStabilityError::StepOutOfRange);
    assert_eq!(run(0.1, 0.2), step_error);
    assert_eq!(run(0.1, 0.0), step_error);
    assert_eq!(run(0.1, f64::NAN), step_error);
    assert_eq!(run(-0.1, 0.01), step_error);
    assert_eq!(run(0.1, 0.1), Ok(4));
  }
}
