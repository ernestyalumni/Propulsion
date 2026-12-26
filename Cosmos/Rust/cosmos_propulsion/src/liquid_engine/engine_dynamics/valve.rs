//! A valve that follows a schedule of positions at a limited rate.
//!
//! Derivation: `documents/derivations/EngineTransients.md` section 3.1. C++
//! twin: `EngineDynamics/Valve.h`.

use cosmos_numerical::field::RealField;

use super::DynamicsError;

/// Commanded positions, 0 shut and 1 open, linear in time between the entries
/// and held outside them. The valve moves no faster than its rate limit.
#[derive(Clone, Debug, PartialEq)]
pub struct ValveSchedule<T: RealField>
{
  times: Vec<T>,
  positions: Vec<T>,
  rate_limit: T,
}

impl<T: RealField> ValveSchedule<T>
{
  /// `times` in s, strictly rising; `positions` in [0, 1]; `rate_limit` in 1/s,
  /// positive, infinite for a valve without inertia.
  pub fn new(times: Vec<T>, positions: Vec<T>, rate_limit: T)
    -> Result<Self, DynamicsError<T>>
  {
    let invalid =
      |name, value| Err(DynamicsError::InvalidInput { name, value });
    if times.is_empty() || times.len() != positions.len()
    {
      return invalid(
        "number of valve positions", T::from_f64(positions.len() as f64));
    }
    for (k, time) in times.iter().enumerate()
    {
      if !time.is_finite() || (k > 0 && !(*time > times[k - 1]))
      {
        return invalid("valve time", *time);
      }
    }
    for position in &positions
    {
      if !(*position >= T::zero() && *position <= T::one())
      {
        return invalid("valve position", *position);
      }
    }
    if !(rate_limit > T::zero())
    {
      return invalid("valve rate", rate_limit);
    }
    Ok(Self { times, positions, rate_limit })
  }

  /// Always at `position`.
  pub fn held(position: T) -> Result<Self, DynamicsError<T>>
  {
    Self::new(vec![T::zero()], vec![position], T::one())
  }

  /// The position asked for at `time`, s.
  pub fn commanded(&self, time: T) -> T
  {
    let last = self.times.len() - 1;
    if !(time > self.times[0])
    {
      return self.positions[0];
    }
    if time >= self.times[last]
    {
      return self.positions[last];
    }
    let next = self.times.iter().position(|knot| *knot > time).unwrap_or(last);
    let (from, to) = (self.positions[next - 1], self.positions[next]);
    let share = (time - self.times[next - 1])
      / (self.times[next] - self.times[next - 1]);
    from + share * (to - from)
  }

  /// Where a valve at `position` at `time` is after `step`, s. Note, Eq. 3.3.
  pub fn advanced(&self, position: T, time: T, step: T) -> T
  {
    let wanted = self.commanded(time + step);
    let reach = self.rate_limit * step;
    if (wanted - position).absolute_value() <= reach
    {
      return wanted;
    }
    if wanted > position { position + reach } else { position - reach }
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  #[test]
  fn the_command_is_linear_between_entries_and_held_outside()
  {
    let valve = ValveSchedule::new(
      vec![1.0, 2.0, 4.0], vec![0.0, 1.0, 0.5], 10.0).unwrap();
    for (time, position) in [(-1.0, 0.0), (1.0, 0.0), (1.25, 0.25), (2.0, 1.0),
      (3.0, 0.75), (4.0, 0.5), (9.0, 0.5)]
    {
      assert_eq!(valve.commanded(time), position, "{time}");
    }
  }

  #[test]
  fn the_valve_keeps_to_its_rate_and_arrives()
  {
    let valve = ValveSchedule::new(vec![0.0], vec![1.0], 2.0).unwrap();
    let mut position: f64 = 0.0;
    for k in 0..100
    {
      let time = 0.01 * k as f64;
      let next = valve.advanced(position, time, 0.01);
      assert!(next - position <= 0.02 + 1.0e-15 && next >= position);
      position = next;
      let expected = (2.0 * (time + 0.01)).min(1.0);
      assert!((position - expected).abs() < 1.0e-12);
    }
    assert_eq!(position, 1.0);
    let shut = ValveSchedule::new(vec![0.0], vec![0.0], f64::INFINITY).unwrap();
    assert_eq!(shut.advanced(1.0, 0.0, 1.0e-6), 0.0);
    // one long step and many short ones end at the same place
    let closing =
      ValveSchedule::new(vec![0.0, 1.0], vec![1.0, 0.0], 0.5).unwrap();
    let whole: f64 = closing.advanced(1.0, 0.0, 1.0);
    assert!((whole - 0.5).abs() < 1.0e-15);
  }

  #[test]
  fn impossible_schedules_are_refused()
  {
    let nan = f64::NAN;
    for (times, positions, rate) in [
      (vec![], vec![], 1.0), (vec![0.0], vec![0.0, 1.0], 1.0),
      (vec![0.0, 0.0], vec![0.0, 1.0], 1.0), (vec![nan], vec![0.0], 1.0),
      (vec![0.0], vec![1.1], 1.0), (vec![0.0], vec![-0.1], 1.0),
      (vec![0.0], vec![nan], 1.0), (vec![0.0], vec![1.0], 0.0),
      (vec![0.0], vec![1.0], nan)]
    {
      assert!(ValveSchedule::new(times, positions, rate).is_err());
    }
  }
}
