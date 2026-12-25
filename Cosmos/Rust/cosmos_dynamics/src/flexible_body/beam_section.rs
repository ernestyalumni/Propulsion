//! Particles and points of a slender vehicle, from the shapes of its axis
//! (note §10).

use super::particle::{is_finite_vector, BodyPoint, MassParticle};
use super::FlexibleBodyError;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::zero_vector;

/// The cross-section at one station, with the value of every shape there.
///
/// A plane section moves by `(u, v, w)` and turns by `(torsion, -w', v')`.
/// Entry `i` of each array belongs to generalized coordinate `i` and is per
/// unit `eta_i`. A bending mode in the pitch plane has only `lateral_z` and
/// `slope_z`, one in the yaw plane only `lateral_y` and `slope_y`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BeamSection<T, const N: usize>
{
  /// `x`, m from O toward the nose.
  pub station: T,
  /// `u_i`, `m/[eta_i]`.
  pub axial: [T; N],
  /// `v_i`, `m/[eta_i]`.
  pub lateral_y: [T; N],
  /// `w_i`, `m/[eta_i]`.
  pub lateral_z: [T; N],
  /// `dv_i/dx`, `1/[eta_i]`.
  pub slope_y: [T; N],
  /// `dw_i/dx`, `1/[eta_i]`.
  pub slope_z: [T; N],
  /// Rotation about `x`, `rad/[eta_i]`.
  pub torsion: [T; N],
}

impl<T: RealField, const N: usize> BeamSection<T, N>
{
  /// A section that no shape moves. Fill in the shapes that do.
  pub fn undeformed(station: T) -> Self
  {
    let zero = [T::zero(); N];
    Self
    {
      station,
      axial: zero,
      lateral_y: zero,
      lateral_z: zero,
      slope_y: zero,
      slope_z: zero,
      torsion: zero,
    }
  }

  /// The point of the section at `(y, z)` from the axis, m. Its shapes are
  /// `(u - y v' - z w', v - z torsion, w + y torsion)`, equation (30).
  pub fn point(&self, y: T, z: T) -> BodyPoint<T, N>
  {
    BodyPoint
    {
      position: [self.station, y, z],
      mode_shapes: core::array::from_fn(|i| {
        [
          self.axial[i] - y * self.slope_y[i] - z * self.slope_z[i],
          self.lateral_y[i] - z * self.torsion[i],
          self.lateral_z[i] + y * self.torsion[i],
        ]
      }),
    }
  }

  /// `COUNT >= 3` equal particles of total mass `mass` (kg) on a circle of
  /// radius `sqrt(2) radius_of_gyration`, the first one on `+y` and the next
  /// ones turning toward `+z`.
  ///
  /// `radius_of_gyration` (m) is that of the section about a transverse axis
  /// through its centre: `r / sqrt(2)` for a thin wall of radius `r`, `r / 2`
  /// for a solid disk. The ring then has every mass integral of the section,
  /// with its rotary inertia and twice that about the axis, equation (31). A
  /// liquid that does not follow the roll of its tank belongs on the axis
  /// instead: use `point(0, 0)`.
  pub fn ring_of_particles<const COUNT: usize>(
    &self,
    mass: T,
    radius_of_gyration: T)
    -> Result<[MassParticle<T, N>; COUNT], FlexibleBodyError>
  {
    if COUNT < 3
    {
      return Err(FlexibleBodyError::TooFewRingParticles);
    }
    if !radius_of_gyration.is_finite()
    {
      return Err(FlexibleBodyError::NonFiniteInput);
    }
    if radius_of_gyration < T::zero()
    {
      return Err(FlexibleBodyError::NegativeRadiusOfGyration);
    }
    let two = T::one() + T::one();
    let count = T::from_f64(COUNT as f64);
    let radius = two.square_root() * radius_of_gyration;
    let mut particles = [
      MassParticle
      {
        mass: T::zero(),
        position: zero_vector(),
        mode_shapes: [zero_vector(); N],
      };
      COUNT];
    for (index, particle) in particles.iter_mut().enumerate()
    {
      let angle = two * T::pi() * T::from_f64(index as f64) / count;
      let point = self.point(radius * angle.cosine(), radius * angle.sine());
      *particle = MassParticle::new(mass / count, &point)?;
    }
    Ok(particles)
  }

  /// The point on the axis that carries a slosh mass. It moves with the section
  /// and, by one metre per unit, along `y` with coordinate `coordinate_y` and
  /// along `z` with coordinate `coordinate_z`. No other shape may use those two
  /// coordinates; their unit is the metre. The mass put there must stay above
  /// zero, or the coordinates move nothing and the mass matrix is singular.
  pub fn slosh_point(
    &self,
    coordinate_y: usize,
    coordinate_z: usize) -> Result<BodyPoint<T, N>, FlexibleBodyError>
  {
    if coordinate_y >= N || coordinate_z >= N
    {
      return Err(FlexibleBodyError::CoordinateOutOfRange);
    }
    if coordinate_y == coordinate_z
    {
      return Err(FlexibleBodyError::RepeatedCoordinate);
    }
    let mut point = self.point(T::zero(), T::zero());
    if !is_finite_vector(&point.position)
    {
      return Err(FlexibleBodyError::NonFiniteInput);
    }
    let shapes = &mut point.mode_shapes;
    shapes[coordinate_y][1] = shapes[coordinate_y][1] + T::one();
    shapes[coordinate_z][2] = shapes[coordinate_z][2] + T::one();
    Ok(point)
  }
}
