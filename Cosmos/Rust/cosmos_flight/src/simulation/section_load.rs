//! The motion of a cross-section of the flexible vehicle, and a force and a
//! couple on it. Note, section 3.
//!
//! A section moves by `(u, v, w)` and turns by `theta = (torsion, -w', v')`,
//! equation (30) of the flexible-body note. Everything mounted at one station
//! shares both, so the loads of thirty-three engines are added up first and
//! applied once.
//!
//! C++ twin: `Flight/Simulation/SectionLoad.h`.

use cosmos_dynamics::flexible_body::{
  BeamSection, FlexibleState, GeneralizedForce,
};
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, cross, subtract, Vector3,
};

/// Where a section is and how it moves, in body components.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SectionMotion<T>
{
  /// The point of the axis, from O, m.
  pub position: Vector3<T>,
  /// `theta`, the small rotation of the section against the body axes, rad.
  pub rotation: Vector3<T>,
  /// `omega x p + Phi eta'`, m/s: the velocity of the point without that of O.
  pub velocity: Vector3<T>,
  /// `theta'`, rad/s.
  pub rotation_rate: Vector3<T>,
}

impl<T: RealField> SectionMotion<T>
{
  /// Equation (3.1) of the note.
  pub fn new<const N: usize>(
    section: &BeamSection<T, N>,
    state: &FlexibleState<T, N>) -> Self
  {
    let zero = T::zero();
    let eta = &state.generalized_displacement;
    let rate = &state.generalized_velocity;
    let mut position = [section.station, zero, zero];
    let mut rotation = [zero; 3];
    let mut displacement_rate = [zero; 3];
    let mut rotation_rate = [zero; 3];
    for i in 0..N
    {
      let shape =
        [section.axial[i], section.lateral_y[i], section.lateral_z[i]];
      let turn = [section.torsion[i], -section.slope_z[i], section.slope_y[i]];
      for k in 0..3
      {
        position[k] = position[k] + shape[k] * eta[i];
        displacement_rate[k] = displacement_rate[k] + shape[k] * rate[i];
        rotation[k] = rotation[k] + turn[k] * eta[i];
        rotation_rate[k] = rotation_rate[k] + turn[k] * rate[i];
      }
    }
    Self
    {
      position,
      rotation,
      velocity:
        add(&cross(&state.angular_velocity, &position), &displacement_rate),
      rotation_rate,
    }
  }

  /// A vector given in the axes of the section, in body axes. First order in
  /// the rotation, as the shapes are.
  pub fn to_body(&self, vector: &Vector3<T>) -> Vector3<T>
  {
    add(vector, &cross(&self.rotation, vector))
  }

  /// A vector given in body axes, in the axes of the section.
  pub fn to_section(&self, vector: &Vector3<T>) -> Vector3<T>
  {
    subtract(vector, &cross(&self.rotation, vector))
  }
}

/// The force `force` (N) at the axis point of a section together with the
/// couple `couple` (N m) on the section, both in their present direction in body
/// components: equation (3.2) of the note,
/// `F = f, T = p x f + c, Q_i = f . (u_i, v_i, w_i) + c . theta_i`.
///
/// Its power is `f . (velocity of the point) + c . (omega + theta')`.
pub fn section_load<T: RealField, const N: usize>(
  section: &BeamSection<T, N>,
  position: &Vector3<T>,
  force: &Vector3<T>,
  couple: &Vector3<T>) -> GeneralizedForce<T, N>
{
  GeneralizedForce
  {
    force: *force,
    torque: add(&cross(position, force), couple),
    generalized: core::array::from_fn(|i| {
      force[0] * section.axial[i]
        + force[1] * section.lateral_y[i]
        + force[2] * section.lateral_z[i]
        + couple_on_shape(section, couple, i)
    }),
  }
}

/// `c . theta_i`: the work of a couple on shape `i`, per unit `eta_i`.
pub(super) fn couple_on_shape<T: RealField, const N: usize>(
  section: &BeamSection<T, N>,
  couple: &Vector3<T>,
  i: usize) -> T
{
  couple[0] * section.torsion[i] - couple[1] * section.slope_z[i]
    + couple[2] * section.slope_y[i]
}
