//! A two-axis gimbal actuator: a second-order response with an angle and a
//! rate limit on each axis (Zipfel section 10.2.3.1, p. 425).
//!
//! The limits are kept by evaluating the right-hand side on the projection of
//! the state into the admissible set, and by projecting once more after the
//! step. Every value that is read is an output of the projection, so the
//! limits hold exactly, for any step size and any command.
//!
//! Derivation note, section 3. C++ twin: `Dynamics/Gimbal/GimbalActuator.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::ode::runge_kutta::state_vector::{
  runge_kutta_4_step_state, StateVector,
};

use super::{GimbalAngles, GimbalError};

/// The deflections of one engine and their rates. As a derivative it holds
/// rates in the angle fields and angular accelerations in the rate fields.
///
/// Inside a Runge-Kutta stage the numbers may lie outside the limits. Read the
/// deflections through [`GimbalActuator::angles`], never directly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GimbalState<T: RealField>
{
  /// rad.
  pub pitch: T,
  /// rad.
  pub yaw: T,
  /// rad/s.
  pub pitch_rate: T,
  /// rad/s.
  pub yaw_rate: T,
}

impl<T: RealField> GimbalState<T>
{
  /// Centred and at rest.
  pub fn zero() -> Self
  {
    let zero = T::zero();
    Self { pitch: zero, yaw: zero, pitch_rate: zero, yaw_rate: zero }
  }
}

impl<T: RealField> StateVector<T> for GimbalState<T>
{
  fn add_scaled(&self, factor: T, direction: &Self) -> Self
  {
    Self
    {
      pitch: self.pitch + factor * direction.pitch,
      yaw: self.yaw + factor * direction.yaw,
      pitch_rate: self.pitch_rate + factor * direction.pitch_rate,
      yaw_rate: self.yaw_rate + factor * direction.yaw_rate,
    }
  }
}

/// `value` moved into `[-limit, limit]`; exactly the limit when it is outside.
/// NaN stays NaN.
fn clamp<T: RealField>(value: T, limit: T) -> T
{
  value.maximum(-limit).minimum(limit)
}

/// The parameters of an actuator, the same for both axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GimbalActuator<T: RealField>
{
  natural_frequency: T,
  damping_ratio: T,
  angle_limit: T,
  rate_limit: T,
}

impl<T: RealField> GimbalActuator<T>
{
  /// `natural_frequency` in rad/s, `damping_ratio` without unit,
  /// `angle_limit` in rad inside `(0, pi/2)`, `rate_limit` in rad/s.
  pub fn new(
    natural_frequency: T,
    damping_ratio: T,
    angle_limit: T,
    rate_limit: T) -> Result<Self, GimbalError>
  {
    let is_positive = |x: T| x > T::zero() && x.is_finite();
    if !is_positive(natural_frequency)
    {
      return Err(GimbalError::InvalidNaturalFrequency);
    }
    if !is_positive(damping_ratio)
    {
      return Err(GimbalError::InvalidDampingRatio);
    }
    let right_angle = T::pi() / (T::one() + T::one());
    if !(angle_limit > T::zero()) || !(angle_limit < right_angle)
    {
      return Err(GimbalError::AngleLimitOutOfRange);
    }
    if !is_positive(rate_limit)
    {
      return Err(GimbalError::InvalidRateLimit);
    }
    Ok(Self { natural_frequency, damping_ratio, angle_limit, rate_limit })
  }

  /// rad/s.
  pub fn natural_frequency(&self) -> T { self.natural_frequency }
  pub fn damping_ratio(&self) -> T { self.damping_ratio }
  /// rad.
  pub fn angle_limit(&self) -> T { self.angle_limit }
  /// rad/s.
  pub fn rate_limit(&self) -> T { self.rate_limit }

  /// Equation (3.1) of the note for one axis: both limits, and an inelastic
  /// stop that removes a rate pointing out of the angle limit.
  fn project_axis(&self, deflection: T, rate: T) -> (T, T)
  {
    let deflection = clamp(deflection, self.angle_limit);
    let rate = clamp(rate, self.rate_limit);
    if deflection >= self.angle_limit
    {
      (deflection, rate.minimum(T::zero()))
    }
    else if deflection <= -self.angle_limit
    {
      (deflection, rate.maximum(T::zero()))
    }
    else
    {
      (deflection, rate)
    }
  }

  /// Equation (3.2) of the note for one axis: `(deflection', rate')`.
  fn axis_derivative(&self, deflection: T, rate: T, command: T) -> (T, T)
  {
    let two = T::one() + T::one();
    let (deflection, rate) = self.project_axis(deflection, rate);
    let target = clamp(command, self.angle_limit);
    let acceleration =
      self.natural_frequency * self.natural_frequency * (target - deflection)
        - two * self.damping_ratio * self.natural_frequency * rate;
    let runs_past_the_rate_limit =
      (rate >= self.rate_limit && acceleration > T::zero())
        || (rate <= -self.rate_limit && acceleration < T::zero());
    if runs_past_the_rate_limit
    {
      (rate, T::zero())
    }
    else
    {
      (rate, acceleration)
    }
  }

  /// The admissible state that `state` stands for: inside both limits, and
  /// not moving outward at a stop. Idempotent. Apply it after every step of an
  /// integrator that carries a [`GimbalState`].
  pub fn project(&self, state: &GimbalState<T>) -> GimbalState<T>
  {
    let (pitch, pitch_rate) = self.project_axis(state.pitch, state.pitch_rate);
    let (yaw, yaw_rate) = self.project_axis(state.yaw, state.yaw_rate);
    GimbalState { pitch, yaw, pitch_rate, yaw_rate }
  }

  /// The deflections the engine has when an integrator holds `state`: those of
  /// [`Self::project`], so within the angle limit exactly.
  pub fn angles(&self, state: &GimbalState<T>) -> GimbalAngles<T>
  {
    GimbalAngles
    {
      pitch: clamp(state.pitch, self.angle_limit),
      yaw: clamp(state.yaw, self.angle_limit),
    }
  }

  /// The time derivative of `state` under the commanded deflections (rad).
  pub fn derivative(
    &self,
    state: &GimbalState<T>,
    command: &GimbalAngles<T>) -> GimbalState<T>
  {
    let (pitch, pitch_rate) =
      self.axis_derivative(state.pitch, state.pitch_rate, command.pitch);
    let (yaw, yaw_rate) =
      self.axis_derivative(state.yaw, state.yaw_rate, command.yaw);
    GimbalState { pitch, yaw, pitch_rate, yaw_rate }
  }

  /// One RK4 step of `time_step` seconds with the command held, projected.
  pub fn step(
    &self,
    state: &GimbalState<T>,
    command: &GimbalAngles<T>,
    time_step: T) -> GimbalState<T>
  {
    let right_hand_side =
      |_time: T, y: &GimbalState<T>| self.derivative(y, command);
    self.project(&runge_kutta_4_step_state(
      &right_hand_side, T::zero(), state, time_step))
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::attitude_control::random_numbers::RandomNumbers;

  const NATURAL_FREQUENCY: f64 = 30.0;
  const DAMPING_RATIO: f64 = 0.7;

  /// Sutton Table 18-2: the gimbal of the Space Shuttle main engine turns by
  /// 10.5 deg in operation and at most at 20 deg/s. The frequency and damping
  /// are chosen for the test.
  fn shuttle_like() -> GimbalActuator<f64>
  {
    GimbalActuator::new(
      NATURAL_FREQUENCY,
      DAMPING_RATIO,
      10.5_f64.to_radians(),
      20.0_f64.to_radians())
    .unwrap()
  }

  fn pitch_only(pitch: f64) -> GimbalAngles<f64>
  {
    GimbalAngles { pitch, yaw: 0.0 }
  }

  /// Equation (3.3) of the note. The command is so small that no limit acts.
  #[test]
  fn unlimited_step_follows_the_closed_form_at_fourth_order()
  {
    let actuator = shuttle_like();
    let command = 5.0e-3;
    let time = 0.06;
    let decay = DAMPING_RATIO * NATURAL_FREQUENCY;
    let damped = NATURAL_FREQUENCY * (1.0 - DAMPING_RATIO.powi(2)).sqrt();
    let exact = command
      * (1.0
        - (-decay * time).exp()
          * ((damped * time).cos() + decay / damped * (damped * time).sin()));
    let error = |steps: usize| {
      let mut state = GimbalState::zero();
      for _ in 0..steps
      {
        state =
          actuator.step(&state, &pitch_only(command), time / steps as f64);
      }
      assert_eq!(state.yaw, 0.0);
      (state.pitch - exact).abs()
    };
    let order = (error(20) / error(40)).log2();
    assert!((order - 4.0).abs() < 0.15, "observed order {order}");
    assert!(error(200) < 1.0e-12);
  }

  /// P1 and P2 of the note, compared without a tolerance: any command, any
  /// step size, far beyond the stability limit of RK4 too.
  #[test]
  fn limits_hold_exactly_for_any_command_and_step()
  {
    let actuator = shuttle_like();
    let mut state = GimbalState::zero();
    let mut random = RandomNumbers::new(1);
    let (mut touched_angle, mut touched_rate) = (false, false);
    for _ in 0..50_000
    {
      let time_step = 10.0_f64.powf(random.between(-4.0, 1.0));
      let command = GimbalAngles
      {
        pitch: random.between(-2.0, 2.0),
        yaw: random.between(-0.3, 0.3),
      };
      let next = actuator.step(&state, &command, time_step);
      for (angle, rate) in
        [(next.pitch, next.pitch_rate), (next.yaw, next.yaw_rate)]
      {
        assert!(angle.abs() <= actuator.angle_limit());
        assert!(rate.abs() <= actuator.rate_limit());
        touched_angle |= angle.abs() == actuator.angle_limit();
        touched_rate |= rate.abs() == actuator.rate_limit();
      }
      let largest_change =
        (next.pitch - state.pitch).abs().max((next.yaw - state.yaw).abs());
      assert!(
        largest_change
          <= actuator.rate_limit() * time_step + 4.0 * f64::EPSILON);
      assert_eq!(actuator.project(&next), next);
      state = next;
    }
    assert!(touched_angle && touched_rate);
  }

  /// Any numbers, also ones no actuator can reach, are read as admissible
  /// deflections, so a stage of a larger integration cannot leave the limits.
  #[test]
  fn stage_values_are_read_inside_the_limits()
  {
    let actuator = shuttle_like();
    for value in [-1.0e30, -0.5, 0.0, 0.1, 0.5, 1.0e30]
    {
      let stage = GimbalState
      {
        pitch: value,
        yaw: -value,
        pitch_rate: value,
        yaw_rate: value,
      };
      let angles = actuator.angles(&stage);
      let projected = actuator.project(&stage);
      assert_eq!((angles.pitch, angles.yaw), (projected.pitch, projected.yaw));
      assert!(angles.pitch.abs() <= actuator.angle_limit());
      let derivative = actuator.derivative(&stage, &pitch_only(value));
      assert!(derivative.pitch.abs() <= actuator.rate_limit());
      assert!(derivative.yaw.abs() <= actuator.rate_limit());
    }
  }

  /// The inelastic stop: a command beyond the limit brings the deflection to
  /// the limit, where it rests; when the command returns, the actuator moves
  /// in the very next step, because nothing has wound up.
  #[test]
  fn stop_is_reached_held_and_left_without_delay()
  {
    let actuator =
      GimbalActuator::new(NATURAL_FREQUENCY, 0.3, 0.1_f64, 10.0).unwrap();
    let limit = actuator.angle_limit();
    let mut state = GimbalState::zero();
    let mut reached = false;
    for _ in 0..1000
    {
      state = actuator.step(&state, &pitch_only(1.0), 1.0e-3);
      reached |= state.pitch == limit;
      if reached
      {
        // Underdamped, it would swing back from a soft limit; the stop is
        // inelastic and the command holds it there.
        assert_eq!((state.pitch, state.pitch_rate), (limit, 0.0));
      }
    }
    assert!(reached);
    state = actuator.step(&state, &pitch_only(0.0), 1.0e-3);
    assert!(state.pitch < limit && state.pitch_rate < 0.0);
  }

  /// On the rate limit the deflection grows linearly, and the actuator leaves
  /// the limit where `w = 0`, at `u - 2 zeta V / omega` (note, section 3.3).
  #[test]
  fn rate_limit_is_left_where_the_acceleration_changes_sign()
  {
    let actuator = shuttle_like();
    let (command, rate) = (0.15, actuator.rate_limit());
    let release = command - 2.0 * DAMPING_RATIO * rate / NATURAL_FREQUENCY;
    let time_step = 1.0e-4;
    let mut state = GimbalState::zero();
    let mut last_on_the_limit = 0.0;
    for _ in 0..20_000
    {
      state = actuator.step(&state, &pitch_only(command), time_step);
      if state.pitch_rate == rate
      {
        last_on_the_limit = state.pitch;
      }
    }
    assert!((last_on_the_limit - release).abs() <= 2.0 * rate * time_step);
    assert!((state.pitch - command).abs() < 1.0e-12);
  }

  /// P4 of the note: second order through the rate limit, with the derived
  /// constant. Where the limit starts to act inside a step, the deflection is
  /// off by at most `w h^2 / 8`, `w` the acceleration at the switch.
  ///
  /// Reference: SciPy 1.18.1, `solve_ivp`, DOP853, rtol 1e-13, atol 1e-15, with
  /// events, for omega = 30 rad/s, zeta = 0.7, V = 0.35 rad/s, command 0.1 rad
  /// from rest: deflection 0.051778005423 rad at 0.15 s, on the limit, and
  /// 0.101169797356 rad at 0.35 s, after it.
  #[test]
  fn rate_limit_costs_the_derived_second_order_error()
  {
    let rate_limit = 0.35;
    let actuator = GimbalActuator::new(
      NATURAL_FREQUENCY, DAMPING_RATIO, 0.2_f64, rate_limit).unwrap();
    let command = 0.1;
    let error = |time: f64, reference: f64, steps: usize| {
      let mut state = GimbalState::zero();
      for _ in 0..steps
      {
        state =
          actuator.step(&state, &pitch_only(command), time / steps as f64);
      }
      (state.pitch - reference).abs()
    };
    // The deflection at the switch is positive, so this is an upper bound.
    let acceleration = NATURAL_FREQUENCY.powi(2) * command
      - 2.0 * DAMPING_RATIO * NATURAL_FREQUENCY * rate_limit;
    let mut largest: f64 = 0.0;
    for steps in 300..500
    {
      let time_step = 0.15 / steps as f64;
      let bound = acceleration * time_step * time_step / 8.0;
      let share = error(0.15, 0.051_778_005_423, steps) / bound;
      assert!(share < 1.02, "{steps} steps: {share} of the bound");
      largest = largest.max(share);
      // Off the limit again the error has decayed with the motion.
      assert!(error(0.35, 0.101_169_797_356, steps) < 0.1 * bound);
    }
    // The bound is sharp: some step has the switch in its middle.
    assert!(largest > 0.9, "largest share {largest}");
  }

  #[test]
  fn rejects_parameters_outside_their_domain()
  {
    let make = |w: f64, z: f64, a: f64, r: f64| GimbalActuator::new(w, z, a, r);
    assert!(make(30.0, 0.7, 0.2, 0.3).is_ok());
    for w in [0.0, -1.0, f64::NAN, f64::INFINITY]
    {
      assert_eq!(
        make(w, 0.7, 0.2, 0.3), Err(GimbalError::InvalidNaturalFrequency));
      assert_eq!(
        make(30.0, w, 0.2, 0.3), Err(GimbalError::InvalidDampingRatio));
      assert_eq!(make(30.0, 0.7, 0.2, w), Err(GimbalError::InvalidRateLimit));
    }
    // 15 given in degrees instead of radians is caught here.
    for a in [0.0, -0.1, 15.0, std::f64::consts::FRAC_PI_2, f64::NAN]
    {
      assert_eq!(
        make(30.0, 0.7, a, 0.3), Err(GimbalError::AngleLimitOutOfRange));
    }
  }

  /// The same step in single precision.
  #[test]
  fn single_precision_agrees()
  {
    let double = shuttle_like();
    let single = GimbalActuator::new(
      NATURAL_FREQUENCY as f32,
      DAMPING_RATIO as f32,
      double.angle_limit() as f32,
      double.rate_limit() as f32)
    .unwrap();
    let mut a = GimbalState::<f64>::zero();
    let mut b = GimbalState::<f32>::zero();
    for n in 0..500
    {
      let pitch = 0.25 * (0.02 * n as f64).sin();
      a = double.step(&a, &pitch_only(pitch), 0.005);
      b = single.step(
        &b, &GimbalAngles { pitch: pitch as f32, yaw: 0.0 }, 0.005);
      assert!((a.pitch - b.pitch as f64).abs() < 2.0e-5);
      assert!(b.pitch.abs() <= single.angle_limit());
    }
  }
}
