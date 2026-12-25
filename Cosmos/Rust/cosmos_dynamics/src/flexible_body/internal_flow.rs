//! What the propellant does to the vehicle on its way out (note §7).
//!
//! The thrust is an external force at the exit and is not in this file. What is
//! left is the Coriolis force of the stream inside a turning, bending vehicle.
//! For a rigid hull it contains the jet damping and the change of inertia.
//!
//! Two models, to be used one instead of the other:
//!
//! - [`InternalFlow`] needs only drain rates and exits. It takes the hull as
//!   rigid and the flow as free of swirl about the axis.
//! - [`FeedLineSegment`] needs the path. It is exact for straight runs in a
//!   vehicle that turns and bends.

use super::generalized_force::GeneralizedForce;
use super::particle::{is_finite_vector, BodyPoint};
use super::shape_integrals::ShapeIntegrals;
use super::state::FlexibleState;
use super::FlexibleBodyError;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add_scaled,
  cross,
  dot,
  matrix_vector_product,
  scale,
  subtract,
  zero_matrix,
  zero_vector,
  Matrix3,
  Vector3,
};

/// Drain and exhaust, summed over tanks and engines: the terms (22).
///
/// With a mass flow that is steady and balanced, the momentum of the stream
/// relative to the vehicle follows from continuity, equation (20), and no path
/// has to be known.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InternalFlow<T>
{
  /// Drain (negative) plus exhaust (positive), kg/s. Zero when every kilogram
  /// that leaves a tank leaves the vehicle; the terms mean nothing otherwise.
  pub net_mass_rate: T,
  /// `q = s'_m + sum mdot p_e`, kg m/s: momentum of the internal flow relative
  /// to the body axes.
  pub relative_momentum: Vector3<T>,
  /// `J'_m + sum mdot (|p_e|^2 1 - p_e p_e^T)`, kg m^2/s.
  pub inertia_rate: Matrix3<T>,
}

impl<T: RealField> InternalFlow<T>
{
  /// Engines off.
  pub fn zero() -> Self
  {
    Self
    {
      net_mass_rate: T::zero(),
      relative_momentum: zero_vector(),
      inertia_rate: zero_matrix(),
    }
  }

  /// Add what the drain does. `rate` holds the rates of change of the shape
  /// integrals, so its masses are in kg/s and negative.
  pub fn add_drain<const N: usize>(
    &self,
    rate: &ShapeIntegrals<T, N>,
    generalized_displacement: &[T; N]) -> Self
  {
    let rate = rate.at(generalized_displacement);
    Self
    {
      net_mass_rate: self.net_mass_rate + rate.mass,
      relative_momentum: add_scaled(
        &self.relative_momentum, T::one(), &rate.first_moment),
      inertia_rate: core::array::from_fn(|i| {
        add_scaled(&self.inertia_rate[i], T::one(), &rate.inertia[i])
      }),
    }
  }

  /// Add one exit through which `mass_flow` (kg/s, not negative) leaves.
  /// `exit_position` is the present position of the exit from O, m. An exit of
  /// radius `r` counts as a ring of exits at `r / sqrt(2)` if its own second
  /// moment matters (note §7.2).
  pub fn add_exhaust(
    &self,
    mass_flow: T,
    exit_position: &Vector3<T>) -> Result<Self, FlexibleBodyError>
  {
    if !mass_flow.is_finite() || !is_finite_vector(exit_position)
    {
      return Err(FlexibleBodyError::NonFiniteInput);
    }
    if mass_flow < T::zero()
    {
      return Err(FlexibleBodyError::NegativeMassFlow);
    }
    let square = dot(exit_position, exit_position);
    Ok(Self
    {
      net_mass_rate: self.net_mass_rate + mass_flow,
      relative_momentum: add_scaled(
        &self.relative_momentum, mass_flow, exit_position),
      inertia_rate: core::array::from_fn(|i| {
        core::array::from_fn(|j| {
          let diagonal = if i == j { square } else { T::zero() };
          self.inertia_rate[i][j]
            + mass_flow * (diagonal - exit_position[i] * exit_position[j])
        })
      }),
    })
  }

  /// Force `-2 omega x q`, torque `-(J'_m + ...) omega`, and no force on the
  /// modes: the flow is taken through a rigid hull.
  pub fn generalized_force<const N: usize>(
    &self,
    state: &FlexibleState<T, N>) -> GeneralizedForce<T, N>
  {
    let two = T::one() + T::one();
    let omega = &state.angular_velocity;
    GeneralizedForce
    {
      force: scale(&cross(omega, &self.relative_momentum), -two),
      torque: scale(
        &matrix_vector_product(&self.inertia_rate, omega), -T::one()),
      generalized: [T::zero(); N],
    }
  }
}

/// A straight run of feed line that carries `mass_flow` from `start` to `end`.
///
/// Whatever the vehicle does, the stream pushes back with the force `-mdot dv`
/// at the start and the same force at the end, where `dv` is the difference of
/// the structure's velocities at the two ends, equation (25). A line with bends
/// is a chain of runs. The chain starts where the mass leaves the inventory,
/// at the free surface of the liquid, and ends at the engine exit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeedLineSegment<T, const N: usize>
{
  /// kg/s, from `start` to `end`.
  pub mass_flow: T,
  pub start: BodyPoint<T, N>,
  pub end: BodyPoint<T, N>,
}

impl<T: RealField, const N: usize> FeedLineSegment<T, N>
{
  pub fn new(
    mass_flow: T,
    start: BodyPoint<T, N>,
    end: BodyPoint<T, N>) -> Result<Self, FlexibleBodyError>
  {
    if !mass_flow.is_finite()
    {
      return Err(FlexibleBodyError::NonFiniteInput);
    }
    if mass_flow < T::zero()
    {
      return Err(FlexibleBodyError::NegativeMassFlow);
    }
    Ok(Self { mass_flow, start, end })
  }

  /// The two point forces.
  pub fn generalized_force(
    &self,
    state: &FlexibleState<T, N>) -> GeneralizedForce<T, N>
  {
    let velocity_difference = subtract(
      &self.end.relative_velocity(state),
      &self.start.relative_velocity(state));
    let force = scale(&velocity_difference, -self.mass_flow);
    GeneralizedForce::point_force(&force, &self.start, state)
      .add(&GeneralizedForce::point_force(&force, &self.end, state))
  }
}
