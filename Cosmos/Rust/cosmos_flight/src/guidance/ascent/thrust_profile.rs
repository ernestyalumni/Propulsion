//! Thrust in vacuum from now to the cut-off, with a limit on the acceleration.
//! Derivation note, section 7. C++ twin: `ThrustProfile.h`.

use crate::guidance::engine_capability::EngineCapability;
use cosmos_numerical::field::RealField;

/// Full throttle, held acceleration, least throttle.
pub const THRUST_ARCS: usize = 3;
/// The largest velocity change, in exhaust velocities, for which a duration is
/// given: a mass ratio of e^5 = 148, more than any stage has. It keeps a burn
/// away from the instant at which no mass is left.
pub const LARGEST_VELOCITY_OVER_EXHAUST_VELOCITY: f64 = 5.0;
/// Below this fraction of the depletion time the moments of the thrust come
/// from a series, Eq. (7.4), because the closed forms lose their leading
/// digits.
pub const SERIES_BOUND: f64 = 0.1;
/// Terms of that series. The first one left out is less than 0.1^16 of the
/// first one.
pub const SERIES_TERMS: usize = 16;

/// The acceleration that thrust will give, as a function of time only.
///
/// Full throttle until thrust over mass reaches the limit, then the throttle
/// that holds the limit, then the least throttle, with which the acceleration
/// grows again. Arcs may have no duration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThrustProfile<T: RealField>
{
  /// kg, now.
  pub mass: T,
  /// m/s, the same at every throttle.
  pub exhaust_velocity: T,
  /// m/s^2, held in the second arc.
  pub largest_acceleration: T,
  /// s from now, when each arc starts. The third one has no end.
  pub start: [T; THRUST_ARCS],
  /// s, mass over mass flow at the start of the first arc.
  pub full_throttle_depletion_time: T,
  /// s, mass over mass flow at the start of the third arc.
  pub least_throttle_depletion_time: T,
}

/// Moments of the acceleration a(s) over a burn from s = 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThrustIntegrals<T: RealField>
{
  /// m/s, the integral of a.
  pub velocity_change: T,
  /// m, the integral of a s.
  pub first_moment: T,
  /// m s, the integral of a s^2.
  pub second_moment: T,
}

impl<T: RealField> ThrustIntegrals<T>
{
  /// s, the mean time of the thrust, Eq. (9.2).
  pub fn mean_time(&self) -> T
  {
    self.first_moment / self.velocity_change
  }

  /// m s, the second moment about the mean time, H of Eq. (9.3).
  pub fn spread(&self) -> T
  {
    self.second_moment - self.first_moment * self.mean_time()
  }
}

impl<T: RealField> ThrustProfile<T>
{
  /// For a mass in kg now and the largest thrust over mass in m/s^2. A large
  /// number means no limit.
  pub fn new(
    engines: &EngineCapability<T>,
    mass: T,
    largest_acceleration: T) -> Self
  {
    let zero = T::zero();
    let exhaust_velocity = engines.vacuum_exhaust_velocity();
    let full_flow = engines.maximum_throttle * engines.mass_flow;
    let least_flow = engines.minimum_throttle * engines.mass_flow;
    // kg, at which full thrust and the least thrust give the limit.
    let full_mass =
      engines.maximum_throttle * engines.vacuum_thrust / largest_acceleration;
    let least_mass =
      engines.minimum_throttle * engines.vacuum_thrust / largest_acceleration;

    let first = (mass - full_mass).maximum(zero) / full_flow;
    let second = exhaust_velocity / largest_acceleration
      * (mass.minimum(full_mass) / least_mass)
        .natural_logarithm()
        .maximum(zero);
    Self
    {
      mass,
      exhaust_velocity,
      largest_acceleration,
      start: [zero, first, first + second],
      full_throttle_depletion_time: mass / full_flow,
      least_throttle_depletion_time: mass.minimum(least_mass) / least_flow,
    }
  }

  /// s, how much of an arc lies in a burn of a duration in s.
  pub fn arc_duration(&self, arc: usize, duration: T) -> T
  {
    let end = if arc + 1 < THRUST_ARCS
    {
      duration.minimum(self.start[arc + 1])
    }
    else
    {
      duration
    };
    (end - self.start[arc]).maximum(T::zero())
  }

  /// s, mass over mass flow at the start of an arc of constant thrust.
  fn depletion_time(&self, arc: usize) -> T
  {
    if arc == 0
    {
      self.full_throttle_depletion_time
    }
    else
    {
      self.least_throttle_depletion_time
    }
  }

  /// m/s^2, at a time in s into an arc.
  pub fn arc_acceleration(&self, arc: usize, elapsed: T) -> T
  {
    if arc == 1
    {
      self.largest_acceleration
    }
    else
    {
      self.exhaust_velocity / (self.depletion_time(arc) - elapsed)
    }
  }

  /// m/s^2, at a time in s from now.
  pub fn acceleration(&self, time: T) -> T
  {
    let arc = if time < self.start[1]
    {
      0
    }
    else if time < self.start[2]
    {
      1
    }
    else
    {
      2
    };
    self.arc_acceleration(arc, time - self.start[arc])
  }

  /// Over a burn of a duration in s, Eqs. (7.1) to (7.3).
  pub fn integrals(&self, duration: T) -> ThrustIntegrals<T>
  {
    let half = T::from_f64(0.5);
    let two = T::from_f64(2.0);
    let c = self.exhaust_velocity;
    let mut total = ThrustIntegrals
    {
      velocity_change: T::zero(),
      first_moment: T::zero(),
      second_moment: T::zero(),
    };
    for arc in 0..THRUST_ARCS
    {
      let s = self.arc_duration(arc, duration);
      if !(s > T::zero())
      {
        continue;
      }
      let (velocity, first, second) = if arc == 1
      {
        let a = self.largest_acceleration;
        (a * s, half * a * s * s, a * s * s * s / T::from_f64(3.0))
      }
      else
      {
        let depletion = self.depletion_time(arc);
        let x = s / depletion;
        let third_order = logarithm_beyond_second_order(x);
        let second_order = half * x * x + third_order;
        (
          c * (x + second_order),
          c * depletion * second_order,
          c * depletion * depletion * third_order,
        )
      };
      let start = self.start[arc];
      total.velocity_change = total.velocity_change + velocity;
      total.first_moment = total.first_moment + first + start * velocity;
      total.second_moment = total.second_moment
        + second + two * start * first + start * start * velocity;
    }
    total
  }

  /// s, the longest burn that is considered.
  pub fn longest_duration(&self) -> T
  {
    self.duration_for(
      T::from_f64(LARGEST_VELOCITY_OVER_EXHAUST_VELOCITY)
        * self.exhaust_velocity)
  }

  /// s, the duration of the burn that gives a velocity change in m/s. A change
  /// above [`LARGEST_VELOCITY_OVER_EXHAUST_VELOCITY`] counts as that one.
  pub fn duration_for(&self, velocity_change: T) -> T
  {
    let one = T::one();
    let c = self.exhaust_velocity;
    let mut left = velocity_change
      .minimum(T::from_f64(LARGEST_VELOCITY_OVER_EXHAUST_VELOCITY) * c);
    let full = self.full_throttle_depletion_time;
    if self.start[1] > T::zero()
    {
      let gain = c * (full / (full - self.start[1])).natural_logarithm();
      if left <= gain
      {
        return full * (one - (-left / c).exponential());
      }
      left = left - gain;
    }
    let held = self.start[2] - self.start[1];
    let gain = self.largest_acceleration * held;
    if left <= gain
    {
      return self.start[1] + left / self.largest_acceleration;
    }
    left = left - gain;
    self.start[2]
      + self.least_throttle_depletion_time * (one - (-left / c).exponential())
  }

  /// kg, after a burn of a duration in s.
  pub fn mass_after(&self, duration: T) -> T
  {
    let change = self.integrals(duration).velocity_change;
    self.mass * (-change / self.exhaust_velocity).exponential()
  }
}

/// `-ln(1 - x) - x - x^2 / 2` for 0 <= x < 1, Eq. (7.4).
fn logarithm_beyond_second_order<T: RealField>(x: T) -> T
{
  let one = T::one();
  if x < T::from_f64(SERIES_BOUND)
  {
    let mut sum = T::zero();
    for k in (0..SERIES_TERMS).rev()
    {
      sum = sum * x + one / T::from_f64((k + 3) as f64);
    }
    return sum * x * x * x;
  }
  -(one - x).natural_logarithm() - x - T::from_f64(0.5) * x * x
}
