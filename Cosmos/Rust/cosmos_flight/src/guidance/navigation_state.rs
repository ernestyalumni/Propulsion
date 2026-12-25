//! What guidance knows about the vehicle at one instant.

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{Quaternion, Vector3};

/// The output of navigation. The simulation fills it from the true state, with
/// or without navigation errors; a guidance law cannot tell the difference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NavigationState<T: RealField>
{
  /// s, since the start of the mission.
  pub time: T,
  /// m, of the centre of mass, inertial components.
  pub position: Vector3<T>,
  /// m/s, of the centre of mass, inertial components.
  pub velocity: Vector3<T>,
  /// m/s, of the vehicle relative to the air, inertial components.
  pub air_relative_velocity: Vector3<T>,
  /// Body frame to inertial frame.
  pub quaternion: Quaternion<T>,
  /// rad/s, body components.
  pub angular_velocity: Vector3<T>,
  /// kg
  pub mass: T,
  /// m, above the ellipsoid.
  pub altitude: T,
  /// Pa, absolute.
  pub ambient_pressure: T,
  /// Pa
  pub dynamic_pressure: T,
  pub mach: T,
}
