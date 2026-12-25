//! Reaction-control jets, for flight outside the air: a bounded torque with a
//! deadband.
//!
//! [`PulsedJets`] is the mean torque over a control period; [`SchmittTrigger`]
//! is the switching itself, a relay with deadband and hysteresis.
//!
//! Derivation note, section 8.
//! C++ twin: `Dynamics/AttitudeControl/ReactionControl.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::Vector3;

use super::AttitudeControlError;

/// Jets that fire for a fraction of every control period, a pair of couples on
/// each body axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PulsedJets<T: RealField>
{
  maximum_torque: Vector3<T>,
  smallest_fraction: T,
}

impl<T: RealField> PulsedJets<T>
{
  /// `maximum_torque` (N m) of the jets of each axis while they fire,
  /// `minimum_pulse` (s), the shortest time a valve can open, and
  /// `control_period` (s).
  pub fn new(
    maximum_torque: Vector3<T>,
    minimum_pulse: T,
    control_period: T) -> Result<Self, AttitudeControlError>
  {
    if maximum_torque.iter().any(|&x| !(x > T::zero()) || !x.is_finite())
    {
      return Err(AttitudeControlError::InvalidJetTorque);
    }
    if !(control_period > T::zero())
      || !control_period.is_finite()
      || !(minimum_pulse >= T::zero())
      || !(minimum_pulse <= control_period)
    {
      return Err(AttitudeControlError::InvalidPulse);
    }
    Ok(Self
    {
      maximum_torque,
      smallest_fraction: minimum_pulse / control_period,
    })
  }

  /// N m, per axis.
  pub fn maximum_torque(&self) -> &Vector3<T> { &self.maximum_torque }

  /// The mean torque (N m) over a control period in answer to `demand` (N m),
  /// (8.1) of the note: nothing below the shortest pulse, and never more than
  /// the jets have.
  pub fn average_torque(&self, demand: &Vector3<T>) -> Vector3<T>
  {
    core::array::from_fn(|i| {
      let largest = self.maximum_torque[i];
      if demand[i].absolute_value() < self.smallest_fraction * largest
      {
        T::zero()
      }
      else
      {
        demand[i].maximum(-largest).minimum(largest)
      }
    })
  }
}

/// Which jets of an axis fire.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JetFiring
{
  /// Those that make a negative torque.
  Negative,
  Off,
  /// Those that make a positive torque.
  Positive,
}

/// A relay with a deadband and hysteresis (Wie (7.171) and Fig. 7.11, p. 479).
/// The thresholds have the unit of its input.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SchmittTrigger<T: RealField>
{
  on_threshold: T,
  off_threshold: T,
}

impl<T: RealField> SchmittTrigger<T>
{
  /// Jets open when the input reaches `on_threshold` in size, and close when it
  /// falls to `off_threshold`.
  pub fn new(
    on_threshold: T,
    off_threshold: T) -> Result<Self, AttitudeControlError>
  {
    if !(on_threshold > T::zero())
      || !on_threshold.is_finite()
      || !(off_threshold >= T::zero())
      || !(off_threshold <= on_threshold)
    {
      return Err(AttitudeControlError::InvalidSwitchingThreshold);
    }
    Ok(Self { on_threshold, off_threshold })
  }

  pub fn on_threshold(&self) -> T { self.on_threshold }
  pub fn off_threshold(&self) -> T { self.off_threshold }

  /// What fires after `input`, given what fired before it: (8.2) of the note.
  pub fn update(&self, firing: JetFiring, input: T) -> JetFiring
  {
    let holds_positive =
      firing == JetFiring::Positive && input > self.off_threshold;
    let holds_negative =
      firing == JetFiring::Negative && input < -self.off_threshold;
    if input >= self.on_threshold || holds_positive
    {
      JetFiring::Positive
    }
    else if input <= -self.on_threshold || holds_negative
    {
      JetFiring::Negative
    }
    else
    {
      JetFiring::Off
    }
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  /// The torques and times are chosen for the test.
  #[test]
  fn average_torque_is_odd_bounded_and_dead_near_zero()
  {
    let jets = PulsedJets::new([400.0_f64, 900.0, 900.0], 0.02, 0.1).unwrap();
    // The deadband is 0.02 / 0.1 of the full torque: 80 and 180 N m.
    assert_eq!(jets.average_torque(&[79.0, -179.0, 0.0]), [0.0; 3]);
    assert_eq!(
      jets.average_torque(&[81.0, -181.0, 500.0]), [81.0, -181.0, 500.0]);
    assert_eq!(
      jets.average_torque(&[1.0e9, -1.0e9, 901.0]), [400.0, -900.0, 900.0]);
    for size in [0.0, 50.0, 80.0, 250.0, 5000.0]
    {
      let up = jets.average_torque(&[size; 3]);
      let down = jets.average_torque(&[-size; 3]);
      for i in 0..3
      {
        assert_eq!(up[i], -down[i]);
        assert!(up[i].abs() <= jets.maximum_torque()[i]);
      }
    }
    assert!(jets.average_torque(&[f64::NAN; 3])[0].is_nan());
  }

  #[test]
  fn relay_has_a_deadband_and_remembers()
  {
    let relay = SchmittTrigger::new(1.0_f64, 0.4).unwrap();
    use JetFiring::{Negative, Off, Positive};
    for (before, input, after) in [
      (Off, 0.99, Off), (Off, 1.0, Positive), (Positive, 0.41, Positive),
      (Positive, 0.4, Off), (Positive, -0.5, Off), (Positive, -1.0, Negative),
      (Off, -0.99, Off), (Off, -1.0, Negative), (Negative, -0.41, Negative),
      (Negative, -0.4, Off), (Negative, 1.0, Positive), (Off, 0.5, Off),
      (Off, f64::NAN, Off),
    ]
    {
      assert_eq!(relay.update(before, input), after, "{before:?} {input}");
    }
  }

  /// The limit cycle (8.3) of the note, integrated: `J theta'' = T_c u`,
  /// `u` from the relay on `-(theta + tau theta')`. Between switches the motion
  /// is a parabola, so each small step is exact and only the switching time is
  /// known to within a step.
  ///
  /// The numbers are chosen for the test. They make the pulse, 0.8 s, about half
  /// as long as `tau`. The cycle is then reached quickly, by a factor of 0.58 per
  /// pulse (8.4), and the second term of the amplitude is 5 % of it.
  #[test]
  fn limit_cycle_has_the_derived_pulse_amplitude_and_period()
  {
    let (inertia, torque, lead) = (5.0e4_f64, 500.0, 1.5);
    let (on, off) = (0.02, 0.008);
    let relay = SchmittTrigger::new(on, off).unwrap();
    let step = 1.0e-4;
    let (mut angle, mut rate) = (0.03_f64, 0.0_f64);
    let mut firing = JetFiring::Off;
    let mut starts: Vec<f64> = Vec::new();
    let mut pulses: Vec<f64> = Vec::new();
    // The size of the drift rate after each pulse.
    let mut drifts: Vec<f64> = Vec::new();
    let mut amplitude: f64 = 0.0;
    let settled = 400.0;
    for n in 0..5_600_000
    {
      let time = n as f64 * step;
      let next = relay.update(firing, -(angle + lead * rate));
      if next == JetFiring::Positive && firing != JetFiring::Positive
      {
        starts.push(time);
      }
      if next == JetFiring::Off && firing != JetFiring::Off
      {
        drifts.push(rate.abs());
        if firing == JetFiring::Positive
        {
          pulses.push(time - starts[starts.len() - 1]);
        }
      }
      firing = next;
      let sign = match firing
      {
        JetFiring::Positive => 1.0,
        JetFiring::Off => 0.0,
        JetFiring::Negative => -1.0,
      };
      let acceleration = sign * torque / inertia;
      angle += rate * step + 0.5 * acceleration * step * step;
      rate += acceleration * step;
      if time > settled
      {
        amplitude = amplitude.max(angle.abs());
      }
    }
    let gap = on - off;
    let expected_pulse = inertia * gap / (lead * torque);
    let expected_amplitude =
      0.5 * (on + off) + inertia * gap * gap / (8.0 * lead * lead * torque);
    let expected_period = 4.0 * lead
      * ((on + off) / gap + inertia * gap / (2.0 * lead * lead * torque));
    let late: Vec<f64> =
      starts.iter().copied().filter(|&time| time > settled).collect();
    assert!(late.len() >= 10);
    let period = (late[late.len() - 1] - late[0]) / (late.len() - 1) as f64;
    let pulse = pulses[pulses.len() - 1];
    assert!((pulse - expected_pulse).abs() < 2.0 * step, "pulse {pulse}");
    assert!(
      (amplitude / expected_amplitude - 1.0).abs() < 1.0e-3,
      "amplitude {amplitude} against {expected_amplitude}");
    assert!(
      (period / expected_period - 1.0).abs() < 1.0e-3,
      "period {period} against {expected_period}");
    // (8.4): a deviation of the drift rate changes sign and shrinks by this
    // factor from pulse to pulse, once it is small.
    let expected_ratio = -(2.0 * lead - expected_pulse)
      / (2.0 * lead + expected_pulse);
    let drift = gap / (2.0 * lead);
    let deviation = |i: usize| drifts[i] - drift;
    let first_small = (0..drifts.len())
      .find(|&i| deviation(i).abs() < 0.05 * drift).unwrap();
    let ratio = deviation(first_small + 1) / deviation(first_small);
    assert!(
      (ratio - expected_ratio).abs() < 0.03,
      "ratio {ratio} against {expected_ratio}");
  }

  #[test]
  fn rejects_parameters_outside_their_domain()
  {
    for torque in [0.0, -1.0, f64::NAN, f64::INFINITY]
    {
      assert_eq!(
        PulsedJets::new([1.0, torque, 1.0], 0.0, 0.1),
        Err(AttitudeControlError::InvalidJetTorque));
    }
    for (pulse, period) in [
      (0.2, 0.1), (-0.01, 0.1), (f64::NAN, 0.1), (0.0, 0.0), (0.0, f64::NAN),
      (0.0, f64::INFINITY),
    ]
    {
      assert_eq!(
        PulsedJets::new([1.0; 3], pulse, period),
        Err(AttitudeControlError::InvalidPulse));
    }
    for (on, off) in
      [(0.0, 0.0), (1.0, 1.1), (1.0, -0.1), (f64::NAN, 0.0), (1.0, f64::NAN)]
    {
      assert_eq!(
        SchmittTrigger::new(on, off),
        Err(AttitudeControlError::InvalidSwitchingThreshold));
    }
  }
}
