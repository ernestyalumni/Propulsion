//! The spring that stands for a slosh pendulum (note §6.4).

use super::generalized_force::GeneralizedForce;
use super::state::FlexibleState;
use super::FlexibleBodyError;
use cosmos_numerical::field::RealField;

/// One lateral coordinate of one slosh mass, held by
/// `Q = -m Lambda a eta - 2 zeta m sqrt(Lambda a) eta'`, equation (16).
///
/// `a` is the axial acceleration the liquid feels. A slosh mass that moves in
/// both lateral directions has two of these.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SloshSpring<T, const N: usize>
{
  /// Index of the generalized coordinate.
  pub coordinate: usize,
  /// The slosh mass, kg: the mass of its particle at the present fill level.
  pub mass: T,
  /// `Lambda = omega_s^2 / a`, 1/m: one over the length of the pendulum with
  /// the same frequency. It depends on the tank and on the fill level only.
  pub reciprocal_pendulum_length: T,
  /// `zeta`, relative to critical.
  pub damping_ratio: T,
}

impl<T: RealField, const N: usize> SloshSpring<T, N>
{
  pub fn new(
    coordinate: usize,
    mass: T,
    reciprocal_pendulum_length: T,
    damping_ratio: T) -> Result<Self, FlexibleBodyError>
  {
    if coordinate >= N
    {
      return Err(FlexibleBodyError::CoordinateOutOfRange);
    }
    if !mass.is_finite()
      || !reciprocal_pendulum_length.is_finite()
      || !damping_ratio.is_finite()
    {
      return Err(FlexibleBodyError::NonFiniteInput);
    }
    if mass < T::zero()
    {
      return Err(FlexibleBodyError::NegativeMass);
    }
    if reciprocal_pendulum_length < T::zero()
    {
      return Err(FlexibleBodyError::NegativeReciprocalPendulumLength);
    }
    if damping_ratio < T::zero()
    {
      return Err(FlexibleBodyError::NegativeDamping);
    }
    Ok(Self { coordinate, mass, reciprocal_pendulum_length, damping_ratio })
  }

  /// `sqrt(Lambda a)`, rad/s: the frequency with the tank held on its path.
  /// Zero when `a <= 0`, where nothing presses the liquid on the tank bottom
  /// and the model no longer describes it.
  ///
  /// `axial_acceleration` is what an accelerometer on the axis reads, m/s^2,
  /// positive toward the nose. Gravity is not part of it.
  pub fn frequency(&self, axial_acceleration: T) -> T
  {
    (self.reciprocal_pendulum_length
      * axial_acceleration.maximum(T::zero())).square_root()
  }

  /// The spring and damping force on the coordinate. It is internal: the tank
  /// gets the opposite force, so there is no net force and no torque.
  pub fn generalized_force(
    &self,
    state: &FlexibleState<T, N>,
    axial_acceleration: T) -> GeneralizedForce<T, N>
  {
    let two = T::one() + T::one();
    let i = self.coordinate;
    let frequency = self.frequency(axial_acceleration);
    let mut force = GeneralizedForce::zero();
    force.generalized[i] = -self.mass * frequency
      * (frequency * state.generalized_displacement[i]
        + two * self.damping_ratio * state.generalized_velocity[i]);
    force
  }

  /// `m Lambda a eta^2 / 2`, J. Together with the kinetic energy it is
  /// conserved only while `axial_acceleration` stays constant.
  pub fn potential_energy(
    &self,
    state: &FlexibleState<T, N>,
    axial_acceleration: T) -> T
  {
    let two = T::one() + T::one();
    let speed = self.frequency(axial_acceleration)
      * state.generalized_displacement[self.coordinate];
    self.mass * speed * speed / two
  }
}
