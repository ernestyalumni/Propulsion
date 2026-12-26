//! The burn in vacuum that ends in a given orbit.
//! Derivation note, sections 8 and 9. C++ twin: `OrbitInsertion.h`.

use super::atmospheric_ascent::shortened;
use super::steering::{attitude_along, LinearTangent};
use super::thrust_profile::{ThrustProfile, THRUST_ARCS};
use super::{positive, unit_vector, AscentGuidanceError};
use crate::guidance::attitude_reference::closest_perpendicular;
use crate::guidance::engine_capability::EngineCapability;
use crate::guidance::navigation_state::NavigationState;
use cosmos_atmosphere::planet::{gravitational_acceleration, Planet};
use cosmos_dynamics::attitude_control::AttitudeCommand;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add_scaled, cross, dot, norm, norm_squared, scale, subtract, zero_vector,
  Vector3,
};
use cosmos_numerical::ode::runge_kutta::state_vector::runge_kutta_4_step_state;

/// Runge-Kutta steps of the prediction in each arc of the thrust profile. Their
/// error falls with the duration of the burn and is gone at its end.
pub const STEPS_PER_ARC: usize = 16;
/// The least square of the downrange component of the thrust direction in the
/// gain of Eq. (9.7), that of a thrust 60 degrees above the horizontal. A bound
/// on the step of an iteration; it does not change where the iteration ends.
pub const LEAST_DOWNRANGE_SHARE: f64 = 0.25;
/// Newton steps for the cut-off time once the direction is frozen, Eq. (9.9).
pub const CUTOFF_NEWTON_STEPS: usize = 2;

/// Where the burn ends. The place along the orbit stays free.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InsertionTarget<T: RealField>
{
  /// m, from the centre of the planet.
  pub radius: T,
  /// m/s, inertial.
  pub speed: T,
  /// rad, of the inertial velocity above the horizontal.
  pub flight_path_angle: T,
  /// The direction of the angular momentum, a unit vector, inertial components.
  /// `LaunchAzimuth::orbit_normal` gives it.
  pub plane_normal: Vector3<T>,
}

impl<T: RealField> InsertionTarget<T>
{
  /// The flight-path angle lies between minus and plus a right angle, both
  /// excluded; the normal may have any length but zero.
  pub fn new(
    radius: T,
    speed: T,
    flight_path_angle: T,
    plane_normal: &Vector3<T>) -> Result<Self, AscentGuidanceError>
  {
    let right_angle = T::from_f64(0.5) * T::pi();
    if !(flight_path_angle.absolute_value() < right_angle)
    {
      return Err(AscentGuidanceError::OutOfRange("flight_path_angle"));
    }
    Ok(Self
    {
      radius: positive(radius, "radius")?,
      speed: positive(speed, "speed")?,
      flight_path_angle,
      plane_normal: unit_vector(plane_normal, "plane_normal")?,
    })
  }

  /// One apsis of an orbit, with the radius of the other one, both in m, Eq.
  /// (9.1). Two equal radii make a circle.
  pub fn at_apsis(
    planet: &Planet<T>,
    radius: T,
    opposite_radius: T,
    plane_normal: &Vector3<T>) -> Result<Self, AscentGuidanceError>
  {
    let opposite = positive(opposite_radius, "opposite_radius")?;
    let radius = positive(radius, "radius")?;
    let two = T::from_f64(2.0);
    let speed = (two * planet.gravitational_parameter * opposite
      / (radius * (radius + opposite))).square_root();
    Self::new(radius, speed, T::zero(), plane_normal)
  }

  /// The local vertical in the plane of the orbit at a position, a unit vector.
  fn vertical(&self, position: &Vector3<T>) -> Vector3<T>
  {
    closest_perpendicular(&self.plane_normal, position)
  }

  /// m/s, the velocity wanted where the vertical is the given one.
  fn velocity(&self, vertical: &Vector3<T>) -> Vector3<T>
  {
    let downrange = cross(&self.plane_normal, vertical);
    add_scaled(
      &scale(vertical, self.speed * self.flight_path_angle.sine()),
      self.speed * self.flight_path_angle.cosine(),
      &downrange)
  }
}

/// How the insertion is flown.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InsertionSettings<T: RealField>
{
  /// m/s^2, of thrust over mass. A large number means no limit.
  pub largest_acceleration: T,
  /// rad/s, the bound on the slope of the steering direction.
  pub largest_turn_rate: T,
  /// s before the cut-off after which only the time of the cut-off is updated.
  pub freeze_time: T,
  /// Passes of the correction in the first call, which has no solution to start
  /// from. 24 were enough from every state the tests start from.
  pub first_iterations: usize,
  /// Passes in every later call.
  pub iterations: usize,
}

impl<T: RealField> InsertionSettings<T>
{
  /// All positive.
  pub fn new(
    largest_acceleration: T,
    largest_turn_rate: T,
    freeze_time: T,
    first_iterations: usize,
    iterations: usize) -> Result<Self, AscentGuidanceError>
  {
    if first_iterations == 0
    {
      return Err(AscentGuidanceError::NotPositive("first_iterations"));
    }
    if iterations == 0
    {
      return Err(AscentGuidanceError::NotPositive("iterations"));
    }
    Ok(Self
    {
      largest_acceleration:
        positive(largest_acceleration, "largest_acceleration")?,
      largest_turn_rate: positive(largest_turn_rate, "largest_turn_rate")?,
      freeze_time: positive(freeze_time, "freeze_time")?,
      first_iterations,
      iterations,
    })
  }
}

/// Where the insertion is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InsertionPhase
{
  /// No solution yet.
  Start,
  /// Direction and time of the cut-off are updated.
  Steering,
  /// Only the time of the cut-off is updated. If thrust is lost and the time to
  /// go grows beyond the freeze time again, the next call steers again.
  Frozen,
  /// The engines are off, and stay off.
  Finished,
}

/// What the law remembers from call to call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InsertionMemory<T: RealField>
{
  pub phase: InsertionPhase,
  /// In mission time.
  pub steering: LinearTangent<T>,
  /// s, mission time.
  pub cutoff_time: T,
}

impl<T: RealField> InsertionMemory<T>
{
  /// Before the first call.
  pub fn start() -> Self
  {
    Self
    {
      phase: InsertionPhase::Start,
      steering: LinearTangent
      {
        vector: [T::zero(), T::zero(), T::one()],
        slope: zero_vector(),
        reference_time: T::zero(),
      },
      cutoff_time: T::zero(),
    }
  }
}

/// What the insertion asks for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InsertionCommand<T: RealField>
{
  pub attitude: AttitudeCommand<T>,
  /// Where the thrust axis points, a unit vector, inertial components.
  pub direction: Vector3<T>,
  /// 1/s, its time derivative. Between two calls the direction may be carried
  /// on with it.
  pub direction_rate: Vector3<T>,
  pub throttle: T,
  pub engine_on: bool,
  /// s, until the cut-off. The engines have to stop at that instant: at the
  /// next call, up to one period later, the speed would be off by the
  /// acceleration times the delay.
  pub time_to_go: T,
  /// kg, predicted at the cut-off. Below the mass without propellant, the orbit
  /// is out of reach.
  pub cutoff_mass: T,
  /// m and m/s, how far the last prediction ended from the target. They fall to
  /// zero when the iteration converges.
  pub position_miss: T,
  pub velocity_miss: T,
}

/// Position in m and velocity in m/s at the end of a burn of a duration in s
/// that starts at a mission time in s, thrusting along `steering` with the
/// acceleration of `profile`, in the full gravity of the planet.
pub fn predicted_cutoff<T: RealField>(
  planet: &Planet<T>,
  profile: &ThrustProfile<T>,
  steering: &LinearTangent<T>,
  time: T,
  position: &Vector3<T>,
  velocity: &Vector3<T>,
  duration: T) -> (Vector3<T>, Vector3<T>)
{
  let mut state = [
    position[0], position[1], position[2],
    velocity[0], velocity[1], velocity[2],
  ];
  // The acceleration has a kink where two arcs meet; steps end there.
  for arc in 0..THRUST_ARCS
  {
    let length = profile.arc_duration(arc, duration);
    if !(length > T::zero())
    {
      continue;
    }
    let start = time + profile.start[arc];
    let rate = |elapsed: T, state: &[T; 6]| -> [T; 6]
    {
      let acceleration = add_scaled(
        &gravitational_acceleration(planet, &[state[0], state[1], state[2]]),
        profile.arc_acceleration(arc, elapsed),
        &steering.direction(start + elapsed));
      [
        state[3], state[4], state[5],
        acceleration[0], acceleration[1], acceleration[2],
      ]
    };
    let step = length / T::from_f64(STEPS_PER_ARC as f64);
    for n in 0..STEPS_PER_ARC
    {
      state = runge_kutta_4_step_state(
        &rate, T::from_f64(n as f64) * step, &state, step);
    }
  }
  ([state[0], state[1], state[2]], [state[3], state[4], state[5]])
}

/// What a prediction misses the target by, and the vertical where it ends.
struct Miss<T: RealField>
{
  vertical: Vector3<T>,
  position: Vector3<T>,
  velocity: Vector3<T>,
}

/// Eq. (9.4).
fn miss<T: RealField>(
  target: &InsertionTarget<T>,
  position: &Vector3<T>,
  velocity: &Vector3<T>) -> Miss<T>
{
  let vertical = target.vertical(position);
  Miss
  {
    vertical,
    position: add_scaled(position, -target.radius, &vertical),
    velocity: subtract(velocity, &target.velocity(&vertical)),
  }
}

/// The direction of thrust, the throttle and the cut-off of an insertion, once
/// per guidance period.
///
/// Uses the time, position, velocity, mass and ambient pressure of
/// `navigation`. Each call predicts the end of the burn and corrects the
/// steering direction, its slope and the time to go, starting from the solution
/// of the last call. A changed thrust, for instance after the loss of an
/// engine, enters through `engines` at the next call. In the last seconds only
/// the time of the cut-off follows, from the orbital energy. The burn is over
/// when the mission time reaches `cutoff_time` of the returned memory; the
/// engines are not lit again.
pub fn orbit_insertion<T: RealField>(
  target: &InsertionTarget<T>,
  settings: &InsertionSettings<T>,
  engines: &EngineCapability<T>,
  planet: &Planet<T>,
  navigation: &NavigationState<T>,
  memory: &InsertionMemory<T>) -> (InsertionCommand<T>, InsertionMemory<T>)
{
  let zero = T::zero();
  let now = navigation.time;
  let (position, velocity) = (&navigation.position, &navigation.velocity);
  let profile = ThrustProfile::new(
    engines, navigation.mass, settings.largest_acceleration);

  let first = memory.phase == InsertionPhase::Start;
  let mut steering = memory.steering;
  let mut iterations = settings.iterations;
  let mut duration = if first
  {
    let wanted = target.velocity(&target.vertical(position));
    steering = LinearTangent
    {
      vector: scale(&wanted, T::one() / target.speed),
      slope: zero_vector(),
      reference_time: now,
    };
    iterations = settings.first_iterations;
    to_be_gained(&profile, &subtract(&wanted, velocity), &mut steering)
  }
  else
  {
    (memory.cutoff_time - now)
      .maximum(zero)
      .minimum(profile.longest_duration())
  };

  let over = memory.phase == InsertionPhase::Finished || !(duration > zero);
  let mut left = Miss
  {
    vertical: zero_vector(),
    position: zero_vector(),
    velocity: zero_vector(),
  };
  let phase = if over
  {
    duration = zero;
    InsertionPhase::Finished
  }
  else if duration > settings.freeze_time
  {
    let mean_time = profile.integrals(duration).mean_time();
    steering = steering.referred_to(now + mean_time);
    for _ in 0..iterations
    {
      let (r, v) = predicted_cutoff(
        planet, &profile, &steering, now, position, velocity, duration);
      left = miss(target, &r, &v);
      duration = correct(
        target, settings, &profile, now, &left, duration, &mut steering);
    }
    InsertionPhase::Steering
  }
  else
  {
    for _ in 0..CUTOFF_NEWTON_STEPS
    {
      let (r, v) = predicted_cutoff(
        planet, &profile, &steering, now, position, velocity, duration);
      left = miss(target, &r, &v);
      let change = energy_time(
        target, planet, &r, &v,
        profile.acceleration(duration)
          * dot(&steering.direction(now + duration), &v));
      duration = (duration + change.minimum(settings.freeze_time))
        .maximum(zero)
        .minimum(profile.longest_duration());
    }
    if duration > zero
    {
      InsertionPhase::Frozen
    }
    else
    {
      InsertionPhase::Finished
    }
  };

  let cutoff_time =
    if over && !first { memory.cutoff_time } else { now + duration };
  let engine_on = phase != InsertionPhase::Finished;
  let (direction, direction_rate) = if engine_on
  {
    steering.direction_and_rate(now)
  }
  else
  {
    (steering.direction(cutoff_time), zero_vector())
  };
  let command = InsertionCommand
  {
    attitude:
      attitude_along(&direction, &direction_rate, &target.plane_normal),
    direction,
    direction_rate,
    throttle: engines.throttle_for_thrust(
      navigation.mass * settings.largest_acceleration,
      navigation.ambient_pressure),
    engine_on,
    time_to_go: duration,
    cutoff_mass: profile.mass_after(duration),
    position_miss: norm(&left.position),
    velocity_miss: norm(&left.velocity),
  };
  (command, InsertionMemory { phase, steering, cutoff_time })
}

/// Points `steering` along the velocity to be gained and returns the duration
/// of the burn that gives its size, Eq. (9.5).
fn to_be_gained<T: RealField>(
  profile: &ThrustProfile<T>,
  gain: &Vector3<T>,
  steering: &mut LinearTangent<T>) -> T
{
  let size = norm(gain);
  if size > T::zero()
  {
    steering.vector = scale(gain, T::one() / size);
  }
  profile.duration_for(size)
}

/// One correction of the steering, Eqs. (9.5) to (9.7). Returns the new
/// duration in s.
fn correct<T: RealField>(
  target: &InsertionTarget<T>,
  settings: &InsertionSettings<T>,
  profile: &ThrustProfile<T>,
  now: T,
  left: &Miss<T>,
  duration: T,
  steering: &mut LinearTangent<T>) -> T
{
  let one = T::one();
  let gain = add_scaled(
    &scale(
      &steering.vector, profile.integrals(duration).velocity_change),
    -one,
    &left.velocity);
  let duration = to_be_gained(profile, &gain, steering)
    .maximum(settings.freeze_time)
    .minimum(profile.longest_duration());

  let integrals = profile.integrals(duration);
  let mean_time = integrals.mean_time();
  let wanted = scale(
    &add_scaled(&left.position, mean_time - duration, &left.velocity),
    one / integrals.spread());

  // Components along the vertical, the normal and the downrange direction.
  let (vertical, normal) = (&left.vertical, &target.plane_normal);
  let downrange = cross(normal, vertical);
  let (up, across) =
    (dot(&steering.vector, vertical), dot(&steering.vector, normal));
  let along = dot(&steering.vector, &downrange);
  let share = (along * along).maximum(T::from_f64(LEAST_DOWNRANGE_SHARE));
  let (wanted_up, wanted_across) =
    (dot(&wanted, vertical), dot(&wanted, normal));
  let change_up = ((one - across * across) * wanted_up
    + up * across * wanted_across) / share;
  let change_across = (up * across * wanted_up
    + (one - up * up) * wanted_across) / share;
  // No component downrange: the place of the cut-off is free, Eq. (8.3).
  let slope = add_scaled(
    &scale(vertical, dot(&steering.slope, vertical) + change_up),
    dot(&steering.slope, normal) + change_across,
    normal);
  steering.slope = shortened(&slope, settings.largest_turn_rate);
  steering.reference_time = now + mean_time;
  duration
}

/// s, how much longer to burn for the orbital energy of the target, Eq. (9.9),
/// when thrust feeds the energy at the rate `power` in m^2/s^3. Zero if it does
/// not feed it.
fn energy_time<T: RealField>(
  target: &InsertionTarget<T>,
  planet: &Planet<T>,
  position: &Vector3<T>,
  velocity: &Vector3<T>,
  power: T) -> T
{
  let half = T::from_f64(0.5);
  let mu = planet.gravitational_parameter;
  let energy = half * norm_squared(velocity) - mu / norm(position);
  let wanted = half * target.speed * target.speed - mu / target.radius;
  if power > T::zero()
  {
    (wanted - energy) / power
  }
  else
  {
    T::zero()
  }
}
