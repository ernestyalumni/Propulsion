//! One vehicle becomes two (note §11).
//!
//! The particles of a part keep their positions and velocities. The part has
//! its own origin and shapes, which cannot represent every motion the shapes of
//! the parent could, so its state is fitted: first the configuration, then the
//! velocities. The fit of the velocities keeps the linear and the angular
//! momentum exactly.

use super::equations_of_motion::MassMatrixFactorization;
use super::generalized_force::GeneralizedForce;
use super::particle::MassParticle;
use super::shape_integrals::ShapeIntegrals;
use super::state::FlexibleState;
use super::FlexibleBodyError;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add,
  add_scaled,
  cross,
  dot,
  hamilton_product,
  identity_quaternion,
  matrix_vector_product,
  norm,
  normalized_quaternion,
  quaternion_from_axis_angle,
  rotation_matrix,
  scale,
  subtract,
  transpose_vector_product,
  zero_vector,
  Quaternion,
  Vector3,
};
use cosmos_numerical::ode::runge_kutta::state_vector::StateVector;

/// The shape fit stops when its root-mean-square update is this many machine
/// epsilons of the root-mean-square distance of the particles from the origin
/// of the part. A choice about rounding, not physics.
pub const FIT_TOLERANCE_IN_EPSILONS: f64 = 64.0;

/// Gauss-Newton steps before the shape fit is given up.
pub const MAXIMUM_FIT_ITERATIONS: usize = 50;

/// `sum_k m_k J_k^T f_k` with `J_k = [1, -hat(p_k), Phi_k]`: the right side a
/// field of vectors `f_k` at arms `p_k` puts on the mass matrix.
fn weighted_moments<T: RealField, const N: usize>(
  particles: &[MassParticle<T, N>],
  arm_and_vector: impl Fn(usize) -> (Vector3<T>, Vector3<T>))
  -> GeneralizedForce<T, N>
{
  let mut moments = GeneralizedForce::zero();
  for (index, particle) in particles.iter().enumerate()
  {
    let (arm, vector) = arm_and_vector(index);
    let weighted = scale(&vector, particle.mass);
    moments = moments.add(&GeneralizedForce
    {
      force: weighted,
      torque: cross(&arm, &weighted),
      generalized: core::array::from_fn(|i| {
        dot(&particle.mode_shapes[i], &weighted)
      }),
    });
  }
  moments
}

/// The unit quaternion of a rotation by the vector `rotation`, rad.
fn quaternion_from_rotation_vector<T: RealField>(
  rotation: &Vector3<T>) -> Quaternion<T>
{
  let angle = norm(rotation);
  if angle == T::zero()
  {
    return identity_quaternion();
  }
  quaternion_from_axis_angle(&scale(rotation, T::one() / angle), angle)
}

/// The initial state of one part of a vehicle that has just come apart, without
/// an impulse at the joint. Call it once for each part.
///
/// `parent` is the state of the whole vehicle. `parent_particles` are those of
/// its particles that belong to the part, with the coordinates and shapes of
/// the parent. `part_particles` are the same particles in the same order, with
/// the coordinates (from the part's own O) and shapes of the part. The axes of
/// the two descriptions must be parallel in the undeformed vehicle.
///
/// The part has exactly the linear momentum and the angular momentum its
/// particles had. If its shapes can reproduce their positions, its velocities
/// are the mass-weighted projection of theirs and the kinetic energy does not
/// grow. If they cannot, the part takes the nearest shape, however far that is.
/// Its inertia then differs from the actual one, and the kinetic energy changes
/// up or down at first order in the misfit, which
/// [`super::BodyPoint::inertial_position`] in both descriptions tells.
///
/// # Errors
///
/// `ParticleCountMismatch` and `ParticleMassMismatch` when the lists do not
/// describe the same particles, `SingularMassMatrix` when the part has a shape
/// that repeats a rigid motion or moves no mass, `NonFiniteInput` for a NaN or
/// an infinity, `ConfigurationFitDidNotConverge` when the nearest shape is not
/// found in [`MAXIMUM_FIT_ITERATIONS`].
pub fn separated_state<T: RealField, const N: usize, const M: usize>(
  parent: &FlexibleState<T, N>,
  parent_particles: &[MassParticle<T, N>],
  part_particles: &[MassParticle<T, M>])
  -> Result<FlexibleState<T, M>, FlexibleBodyError>
{
  if parent_particles.is_empty()
    || parent_particles.len() != part_particles.len()
  {
    return Err(FlexibleBodyError::ParticleCountMismatch);
  }
  if !parent.is_finite()
  {
    return Err(FlexibleBodyError::NonFiniteInput);
  }
  // Particles that were not made by their constructor.
  for particle in parent_particles
  {
    MassParticle::new(particle.mass, &particle.point())?;
  }
  for particle in part_particles
  {
    MassParticle::new(particle.mass, &particle.point())?;
  }
  // Only now, since a mass that is not a number differs from itself.
  if parent_particles.iter().zip(part_particles)
    .any(|(before, after)| before.mass != after.mass)
  {
    return Err(FlexibleBodyError::ParticleMassMismatch);
  }

  let integrals = ShapeIntegrals::from_particles(part_particles);
  if integrals.mass <= T::zero()
  {
    return Err(FlexibleBodyError::SingularMassMatrix);
  }
  let parent_rotation = rotation_matrix(&parent.quaternion);
  // Positions from the parent's O, inertial axes. The distance of O from the
  // centre of the planet would cost eight digits.
  let actual_position = |index: usize| {
    let point = parent_particles[index].point();
    matrix_vector_product(
      &parent_rotation,
      &point.displaced_position(&parent.generalized_displacement))
  };

  // Configuration: Gauss-Newton on sum m |r - x - R (sigma + Psi xi)|^2,
  // started from the attitude of the parent, no deformation, and equal centres
  // of mass.
  let mut quaternion = normalized_quaternion(&parent.quaternion);
  let mut displacement = [T::zero(); M];
  let mut origin = zero_vector();
  for (index, particle) in part_particles.iter().enumerate()
  {
    let undeformed = matrix_vector_product(
      &rotation_matrix(&quaternion), &particle.position);
    origin = add_scaled(
      &origin,
      particle.mass / integrals.mass,
      &subtract(&actual_position(index), &undeformed));
  }

  let two = T::one() + T::one();
  let tolerance =
    T::from_f64(FIT_TOLERANCE_IN_EPSILONS) * T::machine_epsilon();
  let mut converged = false;
  for _ in 0..MAXIMUM_FIT_ITERATIONS
  {
    let rotation = rotation_matrix(&quaternion);
    let deformed = integrals.at(&displacement);
    let mass_matrix = MassMatrixFactorization::factorize(&integrals, &deformed)
      .ok_or(FlexibleBodyError::SingularMassMatrix)?;
    let misfit = weighted_moments(part_particles, |index| {
      let model =
        part_particles[index].point().displaced_position(&displacement);
      let actual = transpose_vector_product(
        &rotation, &subtract(&actual_position(index), &origin));
      (model, subtract(&actual, &model))
    });
    let update = mass_matrix.solve(&misfit)
      .ok_or(FlexibleBodyError::SingularMassMatrix)?;

    origin = add(&origin, &matrix_vector_product(&rotation, &update.linear));
    quaternion = normalized_quaternion(&hamilton_product(
      &quaternion, &quaternion_from_rotation_vector(&update.angular)));
    displacement =
      StateVector::add_scaled(&displacement, T::one(), &update.generalized);

    // update^T M update = m (rms update)^2 and tr J = 2 m (rms distance)^2.
    let mut squared_update = dot(&update.linear, &misfit.force)
      + dot(&update.angular, &misfit.torque);
    for i in 0..M
    {
      squared_update =
        squared_update + update.generalized[i] * misfit.generalized[i];
    }
    let trace =
      deformed.inertia[0][0] + deformed.inertia[1][1] + deformed.inertia[2][2];
    if squared_update <= tolerance * tolerance * trace / two
    {
      converged = true;
      break;
    }
  }
  if !converged
  {
    return Err(FlexibleBodyError::ConfigurationFitDidNotConverge);
  }

  // Velocities: (33). The arms are those of the actual particles, not of the
  // fitted ones, which keeps the angular momentum exact. The part can follow
  // the velocity of the parent's O exactly, so only the rest is fitted: at
  // orbital speed the rotation would lose four digits.
  let rotation = rotation_matrix(&quaternion);
  let deformed = integrals.at(&displacement);
  let mass_matrix = MassMatrixFactorization::factorize(&integrals, &deformed)
    .ok_or(FlexibleBodyError::SingularMassMatrix)?;
  let momentum = weighted_moments(part_particles, |index| {
    let arm = transpose_vector_product(
      &rotation, &subtract(&actual_position(index), &origin));
    let velocity = matrix_vector_product(
      &parent_rotation,
      &parent_particles[index].point().relative_velocity(parent));
    (arm, transpose_vector_product(&rotation, &velocity))
  });
  let motion = mass_matrix.solve(&momentum)
    .ok_or(FlexibleBodyError::SingularMassMatrix)?;

  Ok(FlexibleState
  {
    position: add(&parent.position, &origin),
    velocity: add(
      &parent.velocity, &matrix_vector_product(&rotation, &motion.linear)),
    quaternion,
    angular_velocity: motion.angular,
    generalized_displacement: displacement,
    generalized_velocity: motion.generalized,
  })
}
