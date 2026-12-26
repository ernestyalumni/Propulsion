//! The mass integrals of a vehicle that changes shape (note §4).
//!
//! Every integral in the equations of motion is a polynomial in the generalized
//! displacements whose coefficients are sums over particles, linear in the
//! particle masses. The sums are formed once per fill level. Draining a tank is
//! then a blend of two precomputed sets, and it is exact when the liquid keeps
//! its place and only its mass changes.

use super::particle::{combination, MassParticle};
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add,
  add_scaled,
  cross,
  dot,
  scale,
  zero_matrix,
  zero_vector,
  Matrix3,
  Vector3,
};

/// The symmetric bilinear form `(a . b) 1 - (a b^T + b a^T) / 2`. With both
/// arguments `p` it is `|p|^2 1 - p p^T`, the inertia tensor of a unit mass.
///
/// A diagonal entry is the sum of the two products that are left of `a . b`.
/// Subtracting the third would cost a slender vehicle its roll inertia: of a
/// mass 1 cm off the axis and 60 m along it single precision keeps one digit.
pub(super) fn inertia_form<T: RealField>(
  a: &Vector3<T>,
  b: &Vector3<T>) -> Matrix3<T>
{
  let half = T::one() / (T::one() + T::one());
  core::array::from_fn(|i| {
    let (next, last) = ((i + 1) % 3, (i + 2) % 3);
    core::array::from_fn(|j| {
      if i == j
      {
        a[next] * b[next] + a[last] * b[last]
      }
      else
      {
        -half * (a[i] * b[j] + b[i] * a[j])
      }
    })
  })
}

/// `a + factor b`, entry by entry.
fn matrix_add_scaled<T: RealField>(
  a: &Matrix3<T>,
  factor: T,
  b: &Matrix3<T>) -> Matrix3<T>
{
  core::array::from_fn(|i| add_scaled(&a[i], factor, &b[i]))
}

/// Sums over the particles, in the notation of note §4: `rho` is an undeformed
/// position, `Phi_i` a mode shape, `m` a mass. The same type holds rates of
/// change of these sums, with mass rates in place of masses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapeIntegrals<T, const N: usize>
{
  /// `sum m`, kg.
  pub mass: T,
  /// `s0 = sum m rho`, kg m.
  pub first_moment: Vector3<T>,
  /// `J0 = sum m (|rho|^2 1 - rho rho^T)` about O, kg m^2.
  pub inertia: Matrix3<T>,
  /// `J1_i`, the part of the inertia linear in `eta_i`, `kg m^2/[eta_i]`.
  pub inertia_linear: [Matrix3<T>; N],
  /// `J2_ij`, the part quadratic in `eta`, `kg m^2/([eta_i][eta_j])`.
  pub inertia_quadratic: [[Matrix3<T>; N]; N],
  /// `S_i = sum m Phi_i`, `kg m/[eta_i]`.
  pub translation_coupling: [Vector3<T>; N],
  /// `H0_i = sum m rho x Phi_i`, `kg m^2/[eta_i]`.
  pub rotation_coupling: [Vector3<T>; N],
  /// `G_ij = sum m Phi_i x Phi_j = -G_ji`, `kg m^2/([eta_i][eta_j])`.
  pub gyroscopic_coupling: [[Vector3<T>; N]; N],
  /// `M_ij = sum m Phi_i . Phi_j`, `kg m^2/([eta_i][eta_j])`.
  pub modal_mass: [[T; N]; N],
}

impl<T: RealField, const N: usize> ShapeIntegrals<T, N>
{
  /// No particles.
  pub fn zero() -> Self
  {
    Self
    {
      mass: T::zero(),
      first_moment: zero_vector(),
      inertia: zero_matrix(),
      inertia_linear: [zero_matrix(); N],
      inertia_quadratic: [[zero_matrix(); N]; N],
      translation_coupling: [zero_vector(); N],
      rotation_coupling: [zero_vector(); N],
      gyroscopic_coupling: [[zero_vector(); N]; N],
      modal_mass: [[T::zero(); N]; N],
    }
  }

  pub fn from_particles(particles: &[MassParticle<T, N>]) -> Self
  {
    let mut integrals = Self::zero();
    for particle in particles
    {
      integrals.add_particle(particle);
    }
    integrals
  }

  /// Add the terms of one particle to every sum: (5) and (11).
  pub fn add_particle(&mut self, particle: &MassParticle<T, N>)
  {
    let mass = particle.mass;
    let twice_mass = mass + mass;
    let position = &particle.position;
    let shapes = &particle.mode_shapes;

    self.mass = self.mass + mass;
    self.first_moment = add_scaled(&self.first_moment, mass, position);
    self.inertia = matrix_add_scaled(
      &self.inertia, mass, &inertia_form(position, position));
    for i in 0..N
    {
      self.inertia_linear[i] = matrix_add_scaled(
        &self.inertia_linear[i],
        twice_mass,
        &inertia_form(position, &shapes[i]));
      self.translation_coupling[i] =
        add_scaled(&self.translation_coupling[i], mass, &shapes[i]);
      self.rotation_coupling[i] = add_scaled(
        &self.rotation_coupling[i], mass, &cross(position, &shapes[i]));
      for j in 0..N
      {
        self.inertia_quadratic[i][j] = matrix_add_scaled(
          &self.inertia_quadratic[i][j],
          mass,
          &inertia_form(&shapes[i], &shapes[j]));
        self.gyroscopic_coupling[i][j] = add_scaled(
          &self.gyroscopic_coupling[i][j],
          mass,
          &cross(&shapes[i], &shapes[j]));
        self.modal_mass[i][j] =
          self.modal_mass[i][j] + mass * dot(&shapes[i], &shapes[j]);
      }
    }
  }

  /// `operation(self, other)` on every sum. All of them are linear in the
  /// masses, so adding, scaling and blending vehicles work entry by entry.
  fn combine(&self, other: &Self, operation: impl Fn(T, T) -> T) -> Self
  {
    let vector = |a: &Vector3<T>, b: &Vector3<T>| -> Vector3<T> {
      core::array::from_fn(|k| operation(a[k], b[k]))
    };
    let matrix = |a: &Matrix3<T>, b: &Matrix3<T>| -> Matrix3<T> {
      core::array::from_fn(|k| vector(&a[k], &b[k]))
    };
    Self
    {
      mass: operation(self.mass, other.mass),
      first_moment: vector(&self.first_moment, &other.first_moment),
      inertia: matrix(&self.inertia, &other.inertia),
      inertia_linear: core::array::from_fn(|i| {
        matrix(&self.inertia_linear[i], &other.inertia_linear[i])
      }),
      inertia_quadratic: core::array::from_fn(|i| {
        core::array::from_fn(|j| {
          matrix(
            &self.inertia_quadratic[i][j],
            &other.inertia_quadratic[i][j])
        })
      }),
      translation_coupling: core::array::from_fn(|i| {
        vector(&self.translation_coupling[i], &other.translation_coupling[i])
      }),
      rotation_coupling: core::array::from_fn(|i| {
        vector(&self.rotation_coupling[i], &other.rotation_coupling[i])
      }),
      gyroscopic_coupling: core::array::from_fn(|i| {
        core::array::from_fn(|j| {
          vector(
            &self.gyroscopic_coupling[i][j],
            &other.gyroscopic_coupling[i][j])
        })
      }),
      modal_mass: core::array::from_fn(|i| {
        core::array::from_fn(|j| {
          operation(self.modal_mass[i][j], other.modal_mass[i][j])
        })
      }),
    }
  }

  /// The integrals of both sets of particles together. Origin, axes and shapes
  /// must be the same in both.
  pub fn add(&self, other: &Self) -> Self
  {
    self.combine(other, |a, b| a + b)
  }

  /// `self + factor other`. With `factor = -1` this takes one set of particles
  /// out of another: the full vehicle minus the empty one is the liquid. The
  /// liquid scaled by the rate of the fill fraction (1/s) is the drain rate
  /// that [`super::InternalFlow::add_drain`] takes.
  pub fn add_scaled(&self, factor: T, other: &Self) -> Self
  {
    self.combine(other, |a, b| a + factor * b)
  }

  /// Every mass multiplied by `factor`.
  pub fn scale(&self, factor: T) -> Self
  {
    self.combine(self, |a, _| factor * a)
  }

  /// `(1 - fraction) self + fraction other`: the fill level between two
  /// precomputed ones.
  pub fn blend(&self, other: &Self, fraction: T) -> Self
  {
    let rest = T::one() - fraction;
    self.combine(other, |a, b| rest * a + fraction * b)
  }

  /// `s = s0 + sum_i S_i eta_i`, kg m: the first moment of the bent vehicle.
  pub fn first_moment_at(
    &self,
    generalized_displacement: &[T; N]) -> Vector3<T>
  {
    add(
      &self.first_moment,
      &combination(&self.translation_coupling, generalized_displacement))
  }

  /// The integrals of the vehicle bent to `generalized_displacement`.
  pub fn at(&self, generalized_displacement: &[T; N])
    -> DeformedIntegrals<T, N>
  {
    let eta = generalized_displacement;
    let two = T::one() + T::one();
    let mut inertia = self.inertia;
    let mut inertia_derivative = [zero_matrix(); N];
    for i in 0..N
    {
      // A_i = J1_i + sum_j J2_ij eta_j, so that J = J0 + sum_i eta_i A_i and
      // dJ/d eta_i = 2 A_i - J1_i.
      let mut half_way = self.inertia_linear[i];
      for j in 0..N
      {
        half_way = matrix_add_scaled(
          &half_way, eta[j], &self.inertia_quadratic[i][j]);
      }
      inertia = matrix_add_scaled(&inertia, eta[i], &half_way);
      inertia_derivative[i] = core::array::from_fn(|row| {
        core::array::from_fn(|column| {
          two * half_way[row][column] - self.inertia_linear[i][row][column]
        })
      });
    }

    let rotation_coupling = core::array::from_fn(|i| {
      let mut coupling = self.rotation_coupling[i];
      for j in 0..N
      {
        coupling = add_scaled(
          &coupling, eta[j], &self.gyroscopic_coupling[j][i]);
      }
      coupling
    });

    DeformedIntegrals
    {
      mass: self.mass,
      first_moment: self.first_moment_at(eta),
      inertia,
      inertia_derivative,
      rotation_coupling,
    }
  }
}

/// The integrals that depend on the shape, at one shape. The others,
/// `translation_coupling`, `gyroscopic_coupling` and `modal_mass`, are constant
/// and stay in [`ShapeIntegrals`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeformedIntegrals<T, const N: usize>
{
  /// `m`, kg.
  pub mass: T,
  /// `s = sum m p`, kg m.
  pub first_moment: Vector3<T>,
  /// `J` about O, kg m^2.
  pub inertia: Matrix3<T>,
  /// `dJ/d eta_i`, `kg m^2/[eta_i]`.
  pub inertia_derivative: [Matrix3<T>; N],
  /// `H_i = sum m p x Phi_i`, `kg m^2/[eta_i]`.
  pub rotation_coupling: [Vector3<T>; N],
}

impl<T: RealField, const N: usize> DeformedIntegrals<T, N>
{
  /// Centre of mass from O, m. The mass must not be zero.
  pub fn center_of_mass(&self) -> Vector3<T>
  {
    scale(&self.first_moment, T::one() / self.mass)
  }
}
