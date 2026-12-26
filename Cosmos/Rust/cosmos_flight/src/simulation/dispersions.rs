//! What differs between the flights of a Monte Carlo campaign. Note, section
//! 11. Whoever runs the campaign draws the numbers; here they are plain data.
//!
//! C++ twin: `Flight/Simulation/FlightDispersions.h`.

use cosmos_dynamics::attitude_control::ENGINE_CAPACITY;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{zero_vector, Vector3};
use cosmos_numerical::random::RandomStream;

/// Most engine failures of one flight.
pub const ENGINE_FAILURE_CAPACITY: usize = 4;

/// An engine that stops at once and for good.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineFailure<T>
{
  /// Index into the engines of the vehicle.
  pub engine: usize,
  /// Mission time, s. It takes effect at the next control period.
  pub time: T,
}

/// Constant errors of navigation, added to the truth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavigationErrors<T>
{
  /// m, inertial components.
  pub position: Vector3<T>,
  /// m/s, inertial components.
  pub velocity: Vector3<T>,
  /// rad, a small rotation about body axes.
  pub attitude: Vector3<T>,
  /// rad/s, body components.
  pub angular_velocity: Vector3<T>,
}

impl<T: RealField> NavigationErrors<T>
{
  pub fn none() -> Self
  {
    Self
    {
      position: zero_vector(),
      velocity: zero_vector(),
      attitude: zero_vector(),
      angular_velocity: zero_vector(),
    }
  }
}

/// Factors on the nominal model, failures, navigation errors and turbulence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlightDispersions<T>
{
  /// On density and pressure of the air. Its temperature stays.
  pub density: T,
  /// On the mean wind and the gust.
  pub wind: T,
  /// On the chamber pressure, so on the thrust in vacuum and on the flow.
  pub thrust: T,
  /// On the thrust per flow, by way of the flow.
  pub specific_impulse: T,
  /// On every mass of the structure, not on its stiffness.
  pub dry_mass: T,
  /// On every aerodynamic force.
  pub aerodynamic_force: T,
  /// On the drag of the body across a slow stream, before the factor above. The
  /// least certain number of the aerodynamics: note, section 6.4.
  pub crossflow_drag: T,
  pub engine_failures: [Option<EngineFailure<T>>; ENGINE_FAILURE_CAPACITY],
  pub navigation_errors: NavigationErrors<T>,
  /// Turbulence blows only with a stream here and a model in the environment.
  pub turbulence: Option<RandomStream>,
}

impl<T: RealField> FlightDispersions<T>
{
  /// The nominal flight.
  pub fn none() -> Self
  {
    let one = T::one();
    Self
    {
      density: one,
      wind: one,
      thrust: one,
      specific_impulse: one,
      dry_mass: one,
      aerodynamic_force: one,
      crossflow_drag: one,
      engine_failures: [None; ENGINE_FAILURE_CAPACITY],
      navigation_errors: NavigationErrors::none(),
      turbulence: None,
    }
  }

  /// Every factor is finite and not negative, those that divide or carry the
  /// mass are positive, and failures name an engine that exists.
  pub fn is_valid(&self, engine_count: usize) -> bool
  {
    let not_negative = [self.density, self.wind, self.thrust,
      self.aerodynamic_force, self.crossflow_drag];
    let positive = [self.specific_impulse, self.dry_mass];
    not_negative.iter().all(|x| *x >= T::zero() && x.is_finite())
      && positive.iter().all(|x| *x > T::zero() && x.is_finite())
      && self.engine_failures.iter().flatten().all(|failure| {
        failure.engine < engine_count && failure.engine < ENGINE_CAPACITY
          && failure.time.is_finite()
      })
  }
}
