//! Tests that follow from the derivation note, §15. Test numbers in the
//! section headings are those of that list.

use super::*;
use crate::rigid_body;
use cosmos_numerical::linear_algebra::fixed_size::{
  add,
  add_scaled,
  conjugate,
  cross,
  dot,
  hamilton_product,
  matrix_vector_product,
  norm,
  quaternion_from_axis_angle,
  rotation_matrix,
  scale,
  subtract,
  transpose_vector_product,
  Matrix3,
  Quaternion,
  Vector3,
};
use cosmos_numerical::ode::runge_kutta::state_vector::StateVector;

/// A small deterministic generator (Knuth's MMIX linear congruential
/// constants), so that the random systems are the same in every run.
struct Lcg(u64);

impl Lcg
{
  fn next_u64(&mut self) -> u64
  {
    self.0 = self.0
      .wrapping_mul(6364136223846793005)
      .wrapping_add(1442695040888963407);
    self.0
  }

  /// Uniform on `[low, high)`.
  fn between(&mut self, low: f64, high: f64) -> f64
  {
    let unit = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
    low + (high - low) * unit
  }

  fn vector(&mut self, size: f64) -> Vector3<f64>
  {
    core::array::from_fn(|_| self.between(-size, size))
  }

  fn array<const N: usize>(&mut self, size: f64) -> [f64; N]
  {
    core::array::from_fn(|_| self.between(-size, size))
  }

  fn attitude(&mut self) -> Quaternion<f64>
  {
    let axis = self.vector(1.0);
    let unit = scale(&axis, 1.0 / norm(&axis));
    quaternion_from_axis_angle(&unit, self.between(-3.0, 3.0))
  }

  /// Particles about a metre from O with shapes of order one: far outside the
  /// small-displacement range, which is what the conservation laws need.
  fn particles<const N: usize>(
    &mut self,
    count: usize) -> Vec<MassParticle<f64, N>>
  {
    (0..count).map(|_| MassParticle
    {
      mass: self.between(0.5, 3.0),
      position: self.vector(1.5),
      mode_shapes: core::array::from_fn(|_| self.vector(0.7)),
    }).collect()
  }

  fn state<const N: usize>(&mut self, size: f64) -> FlexibleState<f64, N>
  {
    FlexibleState
    {
      position: self.vector(20.0),
      velocity: self.vector(3.0),
      quaternion: self.attitude(),
      angular_velocity: self.vector(size),
      generalized_displacement: self.array(size),
      generalized_velocity: self.array(size),
    }
  }

  /// `B^T B + shift 1`, symmetric and positive definite.
  fn positive_definite<const N: usize>(
    &mut self,
    size: f64,
    shift: f64) -> [[f64; N]; N]
  {
    let b: [[f64; N]; N] = core::array::from_fn(|_| self.array(size));
    core::array::from_fn(|i| {
      core::array::from_fn(|j| {
        (0..N).map(|k| b[k][i] * b[k][j]).sum::<f64>()
          + if i == j { shift } else { 0.0 }
      })
    })
  }
}

fn assert_close(actual: f64, expected: f64, tolerance: f64, what: &str)
{
  assert!(
    (actual - expected).abs() <= tolerance,
    "{what}: {actual:.17e} is not {expected:.17e} to {tolerance:e}");
}

fn assert_vectors_close(
  actual: &[f64],
  expected: &[f64],
  tolerance: f64,
  what: &str)
{
  assert_eq!(actual.len(), expected.len());
  for (index, (a, e)) in actual.iter().zip(expected).enumerate()
  {
    assert_close(*a, *e, tolerance, &format!("{what}[{index}]"));
  }
}

/// The acceleration (3) of a particle, in body components.
fn particle_acceleration<const N: usize>(
  particle: &MassParticle<f64, N>,
  state: &FlexibleState<f64, N>,
  acceleration: &FlexibleAcceleration<f64, N>) -> Vector3<f64>
{
  let omega = &state.angular_velocity;
  let p = particle.point()
    .displaced_position(&state.generalized_displacement);
  let along = |amplitudes: &[f64; N]| {
    let mut sum = [0.0; 3];
    for i in 0..N
    {
      sum = add_scaled(&sum, amplitudes[i], &particle.mode_shapes[i]);
    }
    sum
  };
  let mut total = acceleration.linear;
  total = add(&total, &cross(&acceleration.angular, &p));
  total = add(&total, &cross(omega, &cross(omega, &p)));
  total = add(
    &total, &scale(&cross(omega, &along(&state.generalized_velocity)), 2.0));
  add(&total, &along(&acceleration.generalized))
}

/// Integrate over `duration` in `steps` steps.
fn propagate<F, const N: usize>(
  acceleration_at: &F,
  start: &FlexibleState<f64, N>,
  duration: f64,
  steps: usize) -> FlexibleState<f64, N>
where
  F: Fn(f64, &FlexibleState<f64, N>) -> Option<FlexibleAcceleration<f64, N>>,
{
  let step = duration / steps as f64;
  let mut state = *start;
  for n in 0..steps
  {
    state = runge_kutta_4_step(acceleration_at, n as f64 * step, &state, step)
      .expect("the mass matrix is positive definite");
  }
  state
}

/// The largest difference between two states in any component. Quaternions of
/// opposite sign are the same attitude.
fn state_distance<const N: usize>(
  a: &FlexibleState<f64, N>,
  b: &FlexibleState<f64, N>) -> f64
{
  let sign: f64 = (0..4)
    .map(|i| a.quaternion[i] * b.quaternion[i]).sum::<f64>().signum();
  let mut largest: f64 = 0.0;
  let mut see = |x: f64, y: f64| largest = largest.max((x - y).abs());
  for i in 0..3
  {
    see(a.position[i], b.position[i]);
    see(a.velocity[i], b.velocity[i]);
    see(a.angular_velocity[i], b.angular_velocity[i]);
  }
  for i in 0..4
  {
    see(a.quaternion[i], sign * b.quaternion[i]);
  }
  for i in 0..N
  {
    see(a.generalized_displacement[i], b.generalized_displacement[i]);
    see(a.generalized_velocity[i], b.generalized_velocity[i]);
  }
  largest
}

// ---------------------------------------------------------------------------
// 1. Newton's law, directly
// ---------------------------------------------------------------------------

/// The solution of (8), put back into particle accelerations, satisfies
/// `sum m a = F`, `sum m p x a = T` and `sum m Phi_i . a = Q_i`. No shape
/// integral enters the check.
#[test]
fn accelerations_satisfy_newtons_law_for_every_particle()
{
  const N: usize = 4;
  let mut lcg = Lcg(11);
  for trial in 0..50
  {
    let particles: Vec<MassParticle<f64, N>> = lcg.particles(9);
    let integrals = ShapeIntegrals::from_particles(&particles);
    let state: FlexibleState<f64, N> = lcg.state(1.5);
    let load = GeneralizedForce
    {
      force: lcg.vector(10.0),
      torque: lcg.vector(10.0),
      generalized: lcg.array(10.0),
    };
    let acceleration = accelerations(&integrals, &state, &load)
      .expect("nine random particles have a regular mass matrix");

    let mut sum = GeneralizedForce::<f64, N>::zero();
    let mut size: f64 = 10.0;
    for particle in &particles
    {
      let a = particle_acceleration(particle, &state, &acceleration);
      let force = scale(&a, particle.mass);
      size = size.max(norm(&force));
      sum = sum.add(&GeneralizedForce::point_force(
        &force, &particle.point(), &state));
    }
    let tolerance = 1.0e-13 * size;
    let what = format!("trial {trial}");
    assert_vectors_close(&sum.force, &load.force, tolerance, &what);
    assert_vectors_close(&sum.torque, &load.torque, tolerance, &what);
    assert_vectors_close(
      &sum.generalized, &load.generalized, tolerance, &what);
  }
}

/// Six particles and three shapes with round numbers, no symmetry.
fn reference_particles() -> Vec<MassParticle<f64, 3>>
{
  let particle = |mass, position, mode_shapes| {
    MassParticle::new(mass, &BodyPoint { position, mode_shapes }).unwrap()
  };
  vec![
    particle(2.0, [1.0, 0.2, -0.3],
      [[0.3, 0.1, -0.2], [0.0, 0.5, 0.2], [-0.4, 0.2, 0.1]]),
    particle(1.0, [-0.5, 1.1, 0.4],
      [[-0.1, 0.6, 0.3], [0.2, -0.3, 0.4], [0.5, 0.1, -0.2]]),
    particle(3.0, [0.3, -0.7, 0.9],
      [[0.2, -0.4, 0.5], [-0.6, 0.1, 0.3], [0.1, 0.3, 0.4]]),
    particle(1.5, [-1.2, -0.4, -0.8],
      [[0.7, 0.2, 0.1], [0.3, 0.4, -0.5], [-0.2, -0.6, 0.3]]),
    particle(2.5, [2.0, 0.5, 0.6],
      [[-0.3, 0.5, -0.1], [0.1, 0.2, 0.6], [0.4, -0.1, 0.2]]),
    particle(0.5, [0.1, 0.9, -1.3],
      [[0.4, -0.2, 0.6], [-0.5, 0.3, 0.1], [0.2, 0.7, -0.3]]),
  ]
}

fn reference_state() -> FlexibleState<f64, 3>
{
  FlexibleState
  {
    position: [10.0, -20.0, 5.0],
    velocity: [1.0, 2.0, -0.5],
    quaternion: [0.2, 0.4, 0.4, 0.8],
    angular_velocity: [0.9, -1.2, 0.6],
    generalized_displacement: [0.3, -0.2, 0.4],
    generalized_velocity: [-0.5, 0.8, 0.2],
  }
}

fn reference_load() -> GeneralizedForce<f64, 3>
{
  GeneralizedForce
  {
    force: [3.0, -2.0, 1.0],
    torque: [-1.0, 0.5, 2.0],
    generalized: [0.7, -0.4, 1.1],
  }
}

fn reference_structure() -> StructuralModel<f64, 3>
{
  StructuralModel::new(
    [[40.0, 5.0, -3.0], [5.0, 30.0, 4.0], [-3.0, 4.0, 50.0]],
    [[0.8, 0.1, 0.0], [0.1, 0.5, 0.2], [0.0, 0.2, 0.6]]).unwrap()
}

/// Numbers from a NumPy 2.5.5 script that knows only the inertial positions
/// `x_O + R (rho + Phi eta)`: it takes their second time derivatives by
/// Cauchy's integral formula and solves d'Alembert's principle (4). Inputs: the
/// particles, state and load above, without the structure.
#[test]
fn accelerations_match_an_external_solution_of_newtons_law()
{
  let integrals = ShapeIntegrals::from_particles(&reference_particles());
  let acceleration =
    accelerations(&integrals, &reference_state(), &reference_load()).unwrap();
  assert_vectors_close(
    &acceleration.linear,
    &[1.7495637646376707, -0.18434833389638086, -0.3127260282913858],
    5.0e-14,
    "a_O");
  assert_vectors_close(
    &acceleration.angular,
    &[-0.8044108677913575, 0.5459193879526638, 0.6285191851804727],
    5.0e-14,
    "omega'");
  assert_vectors_close(
    &acceleration.generalized,
    &[0.49097221285840787, 2.6419608865794615, 2.840237813287598],
    5.0e-14,
    "eta''");
}

/// The same script integrated with SciPy 1.18.1, DOP853, rtol 1e-12, atol
/// 1e-13, over one second, with the structure and the constant body-fixed load.
#[test]
fn trajectory_matches_an_external_integration()
{
  let integrals = ShapeIntegrals::from_particles(&reference_particles());
  let structure = reference_structure();
  let load = reference_load();
  let end = propagate(
    &|_, state: &FlexibleState<f64, 3>| {
      accelerations(
        &integrals, state, &load.add(&structure.generalized_force(state)))
    },
    &reference_state(),
    1.0,
    2000);
  let expected = FlexibleState
  {
    position: [11.346329005935889, -17.496116733876878, 5.187477592848322],
    velocity: [2.013689845472844, 2.3453408248047243, 0.5590495279041242],
    quaternion: [
      0.01920748970666449,
      0.8929720513292201,
      0.24613497580040886,
      0.37636360287862997,
    ],
    angular_velocity: [
      0.48148061907079237,
      -1.6071947592869145,
      0.8717388639935165,
    ],
    generalized_displacement: [
      -0.22529951497994208,
      0.4347352714509094,
      0.28891696496981084,
    ],
    generalized_velocity: [
      0.06172294726899221,
      -1.74978415876582,
      0.5373025786554192,
    ],
  };
  let distance = state_distance(&end, &expected);
  assert!(distance < 2.0e-11, "largest difference {distance:e}");
}

// ---------------------------------------------------------------------------
// 2. Integrals
// ---------------------------------------------------------------------------

/// The largest difference between two sets of integrals in any entry.
fn integrals_distance<const N: usize>(
  a: &ShapeIntegrals<f64, N>,
  b: &ShapeIntegrals<f64, N>) -> f64
{
  let mut largest = (a.mass - b.mass).abs();
  let mut see = |x: f64, y: f64| largest = largest.max((x - y).abs());
  for r in 0..3
  {
    see(a.first_moment[r], b.first_moment[r]);
    for c in 0..3
    {
      see(a.inertia[r][c], b.inertia[r][c]);
    }
  }
  for i in 0..N
  {
    for r in 0..3
    {
      see(a.translation_coupling[i][r], b.translation_coupling[i][r]);
      see(a.rotation_coupling[i][r], b.rotation_coupling[i][r]);
      for c in 0..3
      {
        see(a.inertia_linear[i][r][c], b.inertia_linear[i][r][c]);
      }
    }
    for j in 0..N
    {
      see(a.modal_mass[i][j], b.modal_mass[i][j]);
      for r in 0..3
      {
        see(
          a.gyroscopic_coupling[i][j][r],
          b.gyroscopic_coupling[i][j][r]);
        for c in 0..3
        {
          see(
            a.inertia_quadratic[i][j][r][c],
            b.inertia_quadratic[i][j][r][c]);
        }
      }
    }
  }
  largest
}

/// `s`, `J` and `H` at a large deformation, from the present positions of the
/// particles, against the polynomials (11).
#[test]
fn deformed_integrals_equal_sums_over_the_displaced_particles()
{
  const N: usize = 4;
  let mut lcg = Lcg(21);
  for _ in 0..20
  {
    let particles: Vec<MassParticle<f64, N>> = lcg.particles(7);
    let eta: [f64; N] = lcg.array(2.0);
    let deformed = ShapeIntegrals::from_particles(&particles).at(&eta);

    let mut mass = 0.0;
    let mut first_moment = [0.0; 3];
    let mut inertia = [[0.0; 3]; 3];
    let mut coupling = [[0.0; 3]; N];
    for particle in &particles
    {
      let p = particle.point().displaced_position(&eta);
      mass += particle.mass;
      first_moment = add_scaled(&first_moment, particle.mass, &p);
      for r in 0..3
      {
        for c in 0..3
        {
          let diagonal = if r == c { dot(&p, &p) } else { 0.0 };
          inertia[r][c] += particle.mass * (diagonal - p[r] * p[c]);
        }
      }
      for i in 0..N
      {
        coupling[i] = add_scaled(
          &coupling[i], particle.mass, &cross(&p, &particle.mode_shapes[i]));
      }
    }

    let tolerance = 1.0e-12;
    assert_close(deformed.mass, mass, tolerance, "m");
    assert_vectors_close(&deformed.first_moment, &first_moment, tolerance, "s");
    assert_vectors_close(
      deformed.inertia.as_flattened(), inertia.as_flattened(), tolerance, "J");
    assert_vectors_close(
      deformed.rotation_coupling.as_flattened(),
      coupling.as_flattened(),
      tolerance,
      "H");
    assert_vectors_close(
      &scale(&deformed.center_of_mass(), mass), &first_moment, tolerance, "c");
  }
}

/// `J` is quadratic in `eta`, so its central difference is its derivative for
/// any increment, here 0.5.
#[test]
fn inertia_derivative_equals_the_central_difference()
{
  const N: usize = 3;
  let mut lcg = Lcg(22);
  let integrals = ShapeIntegrals::from_particles(&lcg.particles::<N>(6));
  let eta: [f64; N] = lcg.array(1.0);
  let deformed = integrals.at(&eta);
  for i in 0..N
  {
    let shifted = |increment: f64| {
      let mut moved = eta;
      moved[i] += increment;
      integrals.at(&moved).inertia
    };
    let (above, below) = (shifted(0.5), shifted(-0.5));
    for r in 0..3
    {
      for c in 0..3
      {
        assert_close(
          deformed.inertia_derivative[i][r][c],
          above[r][c] - below[r][c],
          1.0e-12,
          "dJ/d eta");
      }
    }
  }
}

/// Blending, adding, scaling and differencing vehicles is the same as doing so
/// with the masses of their particles.
#[test]
fn integrals_are_linear_in_the_particle_masses()
{
  const N: usize = 3;
  let mut lcg = Lcg(23);
  let full: Vec<MassParticle<f64, N>> = lcg.particles(6);
  let with_masses = |mass: &dyn Fn(usize) -> f64| {
    let particles: Vec<_> = full.iter().enumerate()
      .map(|(k, particle)| MassParticle { mass: mass(k), ..*particle })
      .collect();
    ShapeIntegrals::from_particles(&particles)
  };
  let empty_mass = |k: usize| if k < 3 { full[k].mass } else { 0.0 };

  let of_full = ShapeIntegrals::from_particles(&full);
  let of_empty = with_masses(&empty_mass);
  let fraction = 0.37;
  let blended = of_empty.blend(&of_full, fraction);
  let direct = with_masses(&|k| {
    (1.0 - fraction) * empty_mass(k) + fraction * full[k].mass
  });
  assert!(integrals_distance(&blended, &direct) < 1.0e-14);

  let liquid = of_full.add_scaled(-1.0, &of_empty);
  let of_liquid = with_masses(&|k| full[k].mass - empty_mass(k));
  assert!(integrals_distance(&liquid, &of_liquid) < 1.0e-14);
  assert!(integrals_distance(&of_empty.add(&liquid), &of_full) < 1.0e-14);
  assert!(integrals_distance(
    &of_full.scale(0.25), &with_masses(&|k| 0.25 * full[k].mass)) < 1.0e-14);
  assert_eq!(of_full.add(&ShapeIntegrals::zero()), of_full);
}

/// `G` is antisymmetric, `M`, `J` and `J2` are symmetric.
#[test]
fn integrals_have_the_symmetries_of_the_note()
{
  const N: usize = 3;
  let integrals =
    ShapeIntegrals::from_particles(&Lcg(24).particles::<N>(6));
  for i in 0..N
  {
    for j in 0..N
    {
      assert_eq!(integrals.modal_mass[i][j], integrals.modal_mass[j][i]);
      assert_eq!(
        integrals.inertia_quadratic[i][j], integrals.inertia_quadratic[j][i]);
      assert_eq!(
        integrals.gyroscopic_coupling[i][j],
        scale(&integrals.gyroscopic_coupling[j][i], -1.0));
      for r in 0..3
      {
        for c in 0..3
        {
          let j2 = &integrals.inertia_quadratic[i][j];
          assert_eq!(j2[r][c], j2[c][r]);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Conservation
// ---------------------------------------------------------------------------

/// A free vehicle with an elastic structure, moving far outside the small
/// displacement range.
struct FreeVehicle
{
  integrals: ShapeIntegrals<f64, 3>,
  structure: StructuralModel<f64, 3>,
  start: FlexibleState<f64, 3>,
}

impl FreeVehicle
{
  fn new(seed: u64, damping: f64) -> Self
  {
    let mut lcg = Lcg(seed);
    let integrals = ShapeIntegrals::from_particles(&lcg.particles(8));
    let stiffness = lcg.positive_definite(3.0, 5.0);
    let damping_matrix: [[f64; 3]; 3] = lcg.positive_definite(1.0, 0.5);
    let structure = StructuralModel::new(
      stiffness,
      damping_matrix.map(|row| row.map(|entry| damping * entry))).unwrap();
    Self { integrals, structure, start: lcg.state(1.2) }
  }

  fn acceleration(
    &self,
    state: &FlexibleState<f64, 3>) -> Option<FlexibleAcceleration<f64, 3>>
  {
    accelerations(
      &self.integrals, state, &self.structure.generalized_force(state))
  }

  fn energy(&self, state: &FlexibleState<f64, 3>) -> f64
  {
    kinetic_energy(&self.integrals, state) + self.structure.strain_energy(state)
  }

  /// Relative change of momentum, angular momentum and energy.
  fn drift(&self, end: &FlexibleState<f64, 3>) -> [f64; 3]
  {
    let relative = |before: Vector3<f64>, after: Vector3<f64>| {
      norm(&subtract(&after, &before)) / norm(&before)
    };
    let (e0, e1) = (self.energy(&self.start), self.energy(end));
    [
      relative(
        linear_momentum(&self.integrals, &self.start),
        linear_momentum(&self.integrals, end)),
      relative(
        angular_momentum(&self.integrals, &self.start),
        angular_momentum(&self.integrals, end)),
      ((e1 - e0) / e0).abs(),
    ]
  }
}

/// With no load, no damping and constant masses, `P`, `L` and the energy are
/// constant at any amplitude, so all that is left is the error of RK4, which
/// falls by 2^4 when the step is halved. The largest drift along the way is
/// compared: the drift at one instant can pass through zero.
#[test]
fn free_motion_conserves_momentum_angular_momentum_and_energy()
{
  for seed in [31, 32, 33, 34]
  {
    let vehicle = FreeVehicle::new(seed, 0.0);
    let largest_drift = |steps: usize| {
      let mut state = vehicle.start;
      let mut largest: [f64; 3] = [0.0; 3];
      for _ in 0..20
      {
        state = propagate(
          &|_, y| vehicle.acceleration(y), &state, 0.1, steps / 20);
        let drift = vehicle.drift(&state);
        largest = core::array::from_fn(|i| largest[i].max(drift[i]));
      }
      largest
    };
    let (coarse, fine) = (largest_drift(200), largest_drift(400));
    for (name, (c, f)) in
      ["P", "L", "E"].iter().zip(coarse.iter().zip(fine.iter()))
    {
      let order = (c / f).log2();
      assert!(
        (order - 4.0).abs() < 0.3,
        "seed {seed}: the drift of {name} falls at order {order}");
      assert!(*f < 1.0e-9, "seed {seed}: {name} drifts by {f:e}");
    }
  }
}

/// Damping is internal. It takes energy at the rate `eta'^T C eta'` and leaves
/// `P` and `L` alone.
#[test]
fn damping_dissipates_energy_and_keeps_both_momenta()
{
  let vehicle = FreeVehicle::new(35, 1.0);
  let acceleration = |_: f64, y: &FlexibleState<f64, 3>| {
    vehicle.acceleration(y)
  };
  let step = 1.0e-3;
  let mut state = vehicle.start;
  for _ in 0..10
  {
    state = propagate(&acceleration, &state, 0.2, 200);
    let next = propagate(&acceleration, &state, step, 1);
    let after_next = propagate(&acceleration, &next, step, 1);
    let rate = (vehicle.energy(&after_next) - vehicle.energy(&state))
      / (2.0 * step);
    let power = vehicle.structure.dissipated_power(&next);
    assert!(power > 0.0);
    // The central difference is good to second order in the step.
    assert_close(-rate, power, 1.0e-5 * power, "dissipated power");
  }
  let [momentum, angular_momentum, energy] = vehicle.drift(&state);
  assert!(momentum < 1.0e-12, "P drifts by {momentum:e}");
  assert!(angular_momentum < 1.0e-12, "L drifts by {angular_momentum:e}");
  // Most of the energy is translation of the centre of mass, which stays.
  assert!(energy > 0.02, "the test has to dissipate something: {energy}");
}

/// `F . V + T . omega + Q . eta'` is the rate at which the loads change the
/// kinetic energy, `sum m a . v` over the particles: equation (14).
#[test]
fn power_of_a_load_is_the_rate_of_kinetic_energy()
{
  const N: usize = 3;
  let mut lcg = Lcg(36);
  for _ in 0..20
  {
    let particles: Vec<MassParticle<f64, N>> = lcg.particles(6);
    let integrals = ShapeIntegrals::from_particles(&particles);
    let state: FlexibleState<f64, N> = lcg.state(1.0);
    let point = BodyPoint
    {
      position: lcg.vector(1.0),
      mode_shapes: core::array::from_fn(|_| lcg.vector(0.5)),
    };
    let load = GeneralizedForce::point_force(&lcg.vector(9.0), &point, &state)
      .add(&GeneralizedForce::uniform_gravity(
        &integrals, &state, &lcg.vector(9.8)));
    let acceleration = accelerations(&integrals, &state, &load).unwrap();
    let rotation = rotation_matrix(&state.quaternion);
    let mut rate = 0.0;
    let mut energy = 0.0;
    for particle in &particles
    {
      let velocity = particle.point().inertial_velocity(&state);
      let a = matrix_vector_product(
        &rotation, &particle_acceleration(particle, &state, &acceleration));
      rate += particle.mass * dot(&a, &velocity);
      energy += 0.5 * particle.mass * dot(&velocity, &velocity);
    }
    assert_close(load.power(&state), rate, 1.0e-10, "power");
    assert_close(
      kinetic_energy(&integrals, &state), energy, 1.0e-11, "kinetic energy");

    // The power of a point force is f . v at that point.
    let f = lcg.vector(5.0);
    let at_point = dot(
      &matrix_vector_product(&rotation, &f), &point.inertial_velocity(&state));
    assert_close(
      GeneralizedForce::point_force(&f, &point, &state).power(&state),
      at_point,
      1.0e-12,
      "f . v");
  }
}

/// `P` and `L` of (12) and (13) against sums over the particles in inertial
/// axes.
#[test]
fn momenta_equal_sums_over_the_particles()
{
  const N: usize = 3;
  let mut lcg = Lcg(37);
  for _ in 0..20
  {
    let particles: Vec<MassParticle<f64, N>> = lcg.particles(6);
    let integrals = ShapeIntegrals::from_particles(&particles);
    let state: FlexibleState<f64, N> = lcg.state(1.0);
    let gravity = lcg.vector(9.8);
    let (mut p, mut l, mut u) = ([0.0; 3], [0.0; 3], 0.0);
    for particle in &particles
    {
      let r = particle.point().inertial_position(&state);
      let mv = scale(
        &particle.point().inertial_velocity(&state), particle.mass);
      p = add(&p, &mv);
      l = add(&l, &cross(&r, &mv));
      u -= particle.mass * dot(&gravity, &r);
    }
    assert_vectors_close(
      &linear_momentum(&integrals, &state), &p, 1.0e-12, "P");
    assert_vectors_close(
      &angular_momentum(&integrals, &state), &l, 1.0e-10, "L");
    assert_close(
      gravitational_energy(&integrals, &state, &gravity), u, 1.0e-11, "U");
  }
}

/// In a uniform field the energy with `-m g . x_O - (R^T g) . s` is constant,
/// `P` grows by `m g t`, and `L` by the moment of the weight at the centre of
/// mass, which falls on a parabola.
#[test]
fn free_fall_in_a_uniform_field_keeps_the_total_energy()
{
  let vehicle = FreeVehicle::new(38, 0.0);
  let gravity = [1.0, -9.0, 3.0];
  let duration = 1.5;
  let end = propagate(
    &|_, y: &FlexibleState<f64, 3>| accelerations(
      &vehicle.integrals,
      y,
      &vehicle.structure.generalized_force(y).add(
        &GeneralizedForce::uniform_gravity(&vehicle.integrals, y, &gravity))),
    &vehicle.start,
    duration,
    1000);
  let total = |state| vehicle.energy(state)
    + gravitational_energy(&vehicle.integrals, state, &gravity);
  assert_close(total(&end), total(&vehicle.start), 1.0e-9, "energy");

  let mass = vehicle.integrals.mass;
  let before = linear_momentum(&vehicle.integrals, &vehicle.start);
  let impulse = scale(&gravity, mass * duration);
  assert_vectors_close(
    &linear_momentum(&vehicle.integrals, &end),
    &add(&before, &impulse),
    1.0e-9,
    "P");

  // int x_c dt x m g, with x_c = x_c(0) + v_c t + g t^2 / 2; the last term is
  // parallel to g.
  let s = vehicle.integrals
    .first_moment_at(&vehicle.start.generalized_displacement);
  let center = add(
    &vehicle.start.position,
    &matrix_vector_product(
      &rotation_matrix(&vehicle.start.quaternion), &scale(&s, 1.0 / mass)));
  let arm = add(
    &scale(&center, duration),
    &scale(&before, 0.5 * duration * duration / mass));
  let expected = add(
    &angular_momentum(&vehicle.integrals, &vehicle.start),
    &cross(&arm, &scale(&gravity, mass)));
  assert_vectors_close(
    &angular_momentum(&vehicle.integrals, &end), &expected, 1.0e-8, "L");
}

// ---------------------------------------------------------------------------
// 4. Invariance
// ---------------------------------------------------------------------------

/// The same vehicle and motion described from the body point `d`.
fn moved_origin<const N: usize>(
  particles: &[MassParticle<f64, N>],
  state: &FlexibleState<f64, N>,
  d: &Vector3<f64>) -> (Vec<MassParticle<f64, N>>, FlexibleState<f64, N>)
{
  let moved = particles.iter().map(|particle| MassParticle
  {
    position: subtract(&particle.position, d),
    ..*particle
  }).collect();
  let rotation = rotation_matrix(&state.quaternion);
  let moved_state = FlexibleState
  {
    position: add(&state.position, &matrix_vector_product(&rotation, d)),
    velocity: add(
      &state.velocity,
      &matrix_vector_product(&rotation, &cross(&state.angular_velocity, d))),
    ..*state
  };
  (moved, moved_state)
}

/// The motion does not depend on which body point is called O: `omega'` and
/// `eta''` stay, and `a_O` changes by (10). Loads are point forces and gravity,
/// which know nothing of O. Over a second of motion the two descriptions agree
/// to the error of RK4.
#[test]
fn motion_does_not_depend_on_the_origin()
{
  const N: usize = 3;
  let mut lcg = Lcg(41);
  let particles: Vec<MassParticle<f64, N>> = lcg.particles(7);
  let state: FlexibleState<f64, N> = lcg.state(1.0);
  let structure = StructuralModel::new(
    lcg.positive_definite(3.0, 5.0), [[0.0; N]; N]).unwrap();
  let gravity = lcg.vector(9.0);
  let force = lcg.vector(6.0);
  let engine = BodyPoint
  {
    position: lcg.vector(1.0),
    mode_shapes: core::array::from_fn(|_| lcg.vector(0.4)),
  };
  let d = [0.8, -1.7, 2.4];
  let (moved_particles, moved_state) = moved_origin(&particles, &state, &d);
  let moved_engine =
    BodyPoint { position: subtract(&engine.position, &d), ..engine };

  let motion = |particles: &[MassParticle<f64, N>], engine: BodyPoint<f64, N>| {
    let integrals = ShapeIntegrals::from_particles(particles);
    move |_: f64, y: &FlexibleState<f64, N>| accelerations(
      &integrals,
      y,
      &structure.generalized_force(y)
        .add(&GeneralizedForce::point_force(&force, &engine, y))
        .add(&GeneralizedForce::uniform_gravity(&integrals, y, &gravity)))
  };
  let original = motion(&particles, engine);
  let moved = motion(&moved_particles, moved_engine);

  let a = original(0.0, &state).unwrap();
  let b = moved(0.0, &moved_state).unwrap();
  assert_vectors_close(&b.angular, &a.angular, 1.0e-12, "omega'");
  assert_vectors_close(&b.generalized, &a.generalized, 1.0e-12, "eta''");
  let omega = &state.angular_velocity;
  let shift = add(
    &cross(&a.angular, &d), &cross(omega, &cross(omega, &d)));
  assert_vectors_close(&b.linear, &add(&a.linear, &shift), 1.0e-12, "a_O");

  let end = propagate(&original, &state, 1.0, 1000);
  let moved_end = propagate(&moved, &moved_state, 1.0, 1000);
  let (_, expected) = moved_origin(&particles, &end, &d);
  let distance = state_distance(&moved_end, &expected);
  assert!(distance < 1.0e-12, "the two motions differ by {distance:e}");
}

/// Assumed shapes are a basis. With `eta = Z zeta` the motion is the same.
#[test]
fn motion_does_not_depend_on_the_basis_of_shapes()
{
  const N: usize = 3;
  let mut lcg = Lcg(42);
  let particles: Vec<MassParticle<f64, N>> = lcg.particles(7);
  let state: FlexibleState<f64, N> = lcg.state(1.0);
  let stiffness = lcg.positive_definite::<N>(3.0, 5.0);
  let damping = lcg.positive_definite::<N>(0.5, 0.1);
  for z in [
    [[1.3, -0.4, 0.2], [0.5, 0.9, -0.7], [-0.3, 0.6, 1.1]],
    // The first amplitude in micrometres, the last in megametres.
    [[1.0e-6, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0e6]],
  ]
  {
    let changed_state = FlexibleState
    {
      generalized_displacement: core::array::from_fn(|i| {
        state.generalized_displacement[i] / z[i][i]
      }),
      generalized_velocity: core::array::from_fn(|i| {
        state.generalized_velocity[i] / z[i][i]
      }),
      ..state
    };
    check_change_of_basis(&particles, &changed_state, &z, stiffness, damping);
  }
}

/// Solve for the motion in the coordinates `zeta` of `changed_state` and in
/// `eta = Z zeta`, and compare.
fn check_change_of_basis<const N: usize>(
  particles: &[MassParticle<f64, N>],
  changed_state: &FlexibleState<f64, N>,
  z: &[[f64; N]; N],
  stiffness: [[f64; N]; N],
  damping: [[f64; N]; N])
{
  let times_z = |zeta: &[f64; N]| -> [f64; N] {
    core::array::from_fn(|i| (0..N).map(|j| z[i][j] * zeta[j]).sum())
  };
  // Z^T A Z.
  let congruent = |a: &[[f64; N]; N]| -> [[f64; N]; N] {
    core::array::from_fn(|i| core::array::from_fn(|j| {
      (0..N).map(|k| (0..N).map(|l| z[k][i] * a[k][l] * z[l][j]).sum::<f64>())
        .sum()
    }))
  };
  let changed: Vec<MassParticle<f64, N>> = particles.iter()
    .map(|particle| MassParticle
    {
      mode_shapes: core::array::from_fn(|j| {
        core::array::from_fn(|axis| {
          (0..N).map(|i| particle.mode_shapes[i][axis] * z[i][j]).sum()
        })
      }),
      ..*particle
    }).collect();
  let original_state = FlexibleState
  {
    generalized_displacement: times_z(&changed_state.generalized_displacement),
    generalized_velocity: times_z(&changed_state.generalized_velocity),
    ..*changed_state
  };

  let solve = |particles: &[MassParticle<f64, N>], stiffness, damping, y| {
    let structure = StructuralModel::new(stiffness, damping).unwrap();
    accelerations(
      &ShapeIntegrals::from_particles(particles),
      y,
      &structure.generalized_force(y)).unwrap()
  };
  let a = solve(particles, stiffness, damping, &original_state);
  let b = solve(
    &changed, congruent(&stiffness), congruent(&damping), changed_state);
  assert_vectors_close(&b.linear, &a.linear, 1.0e-12, "a_O");
  assert_vectors_close(&b.angular, &a.angular, 1.0e-12, "omega'");
  assert_vectors_close(
    &times_z(&b.generalized), &a.generalized, 1.0e-12, "eta''");
}

/// Turning the body axes in the vehicle turns the answer, and changing the
/// units of mass, length and time scales it. A dimensional constant hidden in
/// the solver would break the second statement.
#[test]
fn motion_follows_the_body_axes_and_the_units()
{
  const N: usize = 3;
  let mut lcg = Lcg(43);
  let particles: Vec<MassParticle<f64, N>> = lcg.particles(7);
  let state: FlexibleState<f64, N> = lcg.state(1.0);
  let load = GeneralizedForce
  {
    force: lcg.vector(5.0),
    torque: lcg.vector(5.0),
    generalized: lcg.array(5.0),
  };
  let solve = |
    particles: &[MassParticle<f64, N>],
    y: &FlexibleState<f64, N>,
    load: &GeneralizedForce<f64, N>| {
    accelerations(&ShapeIntegrals::from_particles(particles), y, load).unwrap()
  };
  let a = solve(&particles, &state, &load);

  // v_new = Q v, and the attitude follows so that R_new Q = R.
  let turn = lcg.attitude();
  let matrix = rotation_matrix(&turn);
  let turned = |v: &Vector3<f64>| matrix_vector_product(&matrix, v);
  let turned_particles: Vec<_> = particles.iter().map(|particle| MassParticle
  {
    mass: particle.mass,
    position: turned(&particle.position),
    mode_shapes: particle.mode_shapes.map(|shape| turned(&shape)),
  }).collect();
  let turned_state = FlexibleState
  {
    quaternion: hamilton_product(&state.quaternion, &conjugate(&turn)),
    angular_velocity: turned(&state.angular_velocity),
    ..state
  };
  let turned_load = GeneralizedForce
  {
    force: turned(&load.force),
    torque: turned(&load.torque),
    generalized: load.generalized,
  };
  let b = solve(&turned_particles, &turned_state, &turned_load);
  assert_vectors_close(&b.linear, &turned(&a.linear), 1.0e-12, "a_O");
  assert_vectors_close(&b.angular, &turned(&a.angular), 1.0e-12, "omega'");
  assert_vectors_close(&b.generalized, &a.generalized, 1.0e-12, "eta''");

  // New units: one old kilogram, metre and second are `mass`, `length` and
  // `time` new ones. The amplitudes are lengths, the shapes are numbers.
  for (mass, length, time) in [(1.0e3, 1.0e-3, 60.0), (1.0e-6, 1.0e4, 1.0e-3)]
  {
    let scaled_particles: Vec<_> = particles.iter().map(|particle| MassParticle
    {
      mass: mass * particle.mass,
      position: scale(&particle.position, length),
      mode_shapes: particle.mode_shapes,
    }).collect();
    let scaled_state = FlexibleState
    {
      position: scale(&state.position, length),
      velocity: scale(&state.velocity, length / time),
      quaternion: state.quaternion,
      angular_velocity: scale(&state.angular_velocity, 1.0 / time),
      generalized_displacement:
        state.generalized_displacement.map(|eta| length * eta),
      generalized_velocity:
        state.generalized_velocity.map(|rate| length / time * rate),
    };
    let force = mass * length / (time * time);
    let scaled_load = GeneralizedForce
    {
      force: scale(&load.force, force),
      torque: scale(&load.torque, force * length),
      generalized: load.generalized.map(|q| force * q),
    };
    let c = solve(&scaled_particles, &scaled_state, &scaled_load);
    let acceleration = length / (time * time);
    let back = |value: f64| value / acceleration;
    assert_vectors_close(&c.linear.map(back), &a.linear, 1.0e-11, "a_O");
    assert_vectors_close(
      &c.angular.map(|value| value * time * time),
      &a.angular,
      1.0e-11,
      "omega'");
    assert_vectors_close(
      &c.generalized.map(back), &a.generalized, 1.0e-11, "eta''");
  }
}

// ---------------------------------------------------------------------------
// 5. Limits
// ---------------------------------------------------------------------------

/// A coordinate that never moves: two equal particles at one point that go
/// opposite ways. `S`, `H` and `dJ/d eta` vanish at `eta = 0`, so nothing
/// excites it, and with it the body is exactly rigid.
fn with_idle_coordinate(
  rigid_particles: &[(f64, Vector3<f64>)]) -> Vec<MassParticle<f64, 1>>
{
  let mut particles: Vec<MassParticle<f64, 1>> = rigid_particles.iter()
    .map(|(mass, position)| MassParticle
    {
      mass: *mass,
      position: *position,
      mode_shapes: [[0.0; 3]],
    }).collect();
  let (mass, position) = rigid_particles[0];
  particles[0] = MassParticle
  {
    mass: 0.5 * mass,
    position,
    mode_shapes: [[1.0, 0.0, 0.0]],
  };
  particles.push(MassParticle
  {
    mode_shapes: [[-1.0, 0.0, 0.0]],
    ..particles[0]
  });
  particles
}

/// Mass, centre of mass and inertia tensor about the centre of mass, from sums
/// over particles.
fn central_properties(
  particles: &[(f64, Vector3<f64>)]) -> (f64, Vector3<f64>, [[f64; 3]; 3])
{
  let mass: f64 = particles.iter().map(|(m, _)| m).sum();
  let mut center = [0.0; 3];
  for (m, r) in particles
  {
    center = add_scaled(&center, m / mass, r);
  }
  let mut inertia = [[0.0; 3]; 3];
  for (m, r) in particles
  {
    let d = subtract(r, &center);
    for i in 0..3
    {
      for j in 0..3
      {
        let diagonal = if i == j { dot(&d, &d) } else { 0.0 };
        inertia[i][j] += m * (diagonal - d[i] * d[j]);
      }
    }
  }
  (mass, center, inertia)
}

fn random_rigid_particles(
  lcg: &mut Lcg,
  count: usize) -> Vec<(f64, Vector3<f64>)>
{
  (0..count).map(|_| (lcg.between(0.5, 3.0), lcg.vector(1.5))).collect()
}

/// The flexible state that puts a rigid body of `rigid_body::State` (about its
/// centre of mass `center`) at the same place in the same motion.
fn from_central_state<const N: usize>(
  central: &rigid_body::State,
  center: &Vector3<f64>) -> FlexibleState<f64, N>
{
  let rotation = rotation_matrix(&central.quaternion);
  let omega = central.angular_velocity_body;
  FlexibleState::rigid(
    subtract(&central.position, &matrix_vector_product(&rotation, center)),
    subtract(
      &central.velocity,
      &matrix_vector_product(&rotation, &cross(&omega, center))),
    central.quaternion,
    omega)
}

/// With shapes that do not move, a force off the centre of mass and a torque,
/// the trajectory is that of `cosmos_dynamics::rigid_body`, which works about
/// the centre of mass: Grubin's transformation at every step.
#[test]
fn rigid_vehicle_follows_the_rigid_body_module()
{
  let mut lcg = Lcg(51);
  let bodies = random_rigid_particles(&mut lcg, 6);
  let (mass, center, inertia) = central_properties(&bodies);
  let force = lcg.vector(8.0);
  let point = lcg.vector(1.0);

  let model = rigid_body::Model::new(mass, inertia).unwrap();
  let start = rigid_body::State
  {
    position: lcg.vector(5.0),
    velocity: lcg.vector(2.0),
    quaternion: lcg.attitude(),
    angular_velocity_body: lcg.vector(2.0),
  };
  let wrench = rigid_body::Wrench
  {
    force_body: force,
    torque_body: cross(&subtract(&point, &center), &force),
    force_inertial: [0.0; 3],
  };
  let (duration, steps) = (2.0, 2000);
  let expected = model
    .propagate_classical_4(&start, &wrench, duration / steps as f64, steps)
    .unwrap();

  let integrals =
    ShapeIntegrals::from_particles(&with_idle_coordinate(&bodies));
  let engine = BodyPoint { position: point, mode_shapes: [[0.0; 3]] };
  let end = propagate(
    &|_, y: &FlexibleState<f64, 1>| accelerations(
      &integrals, y, &GeneralizedForce::point_force(&force, &engine, y)),
    &from_central_state(&start, &center),
    duration,
    steps);
  assert_eq!(end.generalized_displacement, [0.0]);
  let distance = state_distance(&end, &from_central_state(&expected, &center));
  assert!(distance < 1.0e-12, "the two modules differ by {distance:e}");
}

/// A vehicle without any shape, `N = 0`, is a rigid body: the factorization of
/// order zero has nothing to refuse, and Newton's law holds as it does with
/// shapes.
#[test]
fn vehicle_without_shapes_is_rigid()
{
  let mut lcg = Lcg(120);
  for _ in 0..50
  {
    let particles: Vec<_> = random_rigid_particles(&mut lcg, 6).into_iter()
      .map(|(mass, position)| {
        MassParticle::<f64, 0> { mass, position, mode_shapes: [] }
      })
      .collect();
    let integrals = ShapeIntegrals::from_particles(&particles);
    let state = lcg.state::<0>(1.0);
    let load = GeneralizedForce
    {
      force: lcg.vector(5.0),
      torque: lcg.vector(5.0),
      generalized: [],
    };
    let motion = accelerations(&integrals, &state, &load).unwrap();
    let mut force = [0.0; 3];
    let mut torque = [0.0; 3];
    for particle in &particles
    {
      let inertia = scale(
        &particle_acceleration(particle, &state, &motion), particle.mass);
      force = add(&force, &inertia);
      torque = add(&torque, &cross(&particle.position, &inertia));
    }
    assert_vectors_close(&force, &load.force, 1.0e-12, "sum m a");
    assert_vectors_close(&torque, &load.torque, 1.0e-12, "sum m p x a");
  }
}

/// A stiff vehicle approaches the rigid one, and its distance from it falls as
/// `1 / Omega^2`: the deflection under a given load is `Q / K`.
#[test]
fn stiff_vehicle_approaches_the_rigid_one()
{
  const N: usize = 2;
  let mut lcg = Lcg(52);
  let particles: Vec<MassParticle<f64, N>> = lcg.particles(6);
  let rigid: Vec<_> =
    particles.iter().map(|p| (p.mass, p.position)).collect();
  let (mass, center, inertia) = central_properties(&rigid);
  let start = rigid_body::State
  {
    position: [0.0; 3],
    velocity: [0.0; 3],
    quaternion: lcg.attitude(),
    angular_velocity_body: [1.1, -0.7, 0.9],
  };
  let duration = 1.0;
  let steps = 4000;
  let expected = rigid_body::Model::new(mass, inertia).unwrap()
    .propagate_classical_4(
      &start, &rigid_body::Wrench::default(), duration / steps as f64, steps)
    .unwrap();
  let expected = from_central_state::<N>(&expected, &center);

  let integrals = ShapeIntegrals::from_particles(&particles);
  let distance = |stiffness: f64| {
    let structure = StructuralModel::new(
      [[stiffness, 0.0], [0.0, 1.7 * stiffness]], [[0.0; N]; N]).unwrap();
    let end = propagate(
      &|_, y: &FlexibleState<f64, N>| accelerations(
        &integrals, y, &structure.generalized_force(y)),
      &from_central_state(&start, &center),
      duration,
      steps);
    // The attitude, which the vibration only reaches through the inertia.
    (0..4).map(|i| (end.quaternion[i] - expected.quaternion[i]).abs())
      .fold(0.0, f64::max)
  };
  let distances = [1.0e4, 1.0e5, 1.0e6].map(distance);
  for pair in distances.windows(2)
  {
    let ratio = pair[0] / pair[1];
    assert!(
      (ratio.log10() - 1.0).abs() < 0.1,
      "ten times the stiffness gives 1/{ratio} of the distance");
  }
}

/// Uniform gravity moves every particle alike: it adds `g` to `a_O` and
/// nothing to `omega'` and `eta''`, in any state.
#[test]
fn uniform_gravity_produces_no_relative_motion()
{
  const N: usize = 4;
  let mut lcg = Lcg(53);
  for _ in 0..20
  {
    let integrals = ShapeIntegrals::from_particles(&lcg.particles::<N>(8));
    let state: FlexibleState<f64, N> = lcg.state(1.5);
    let gravity = lcg.vector(9.8);
    let weight =
      GeneralizedForce::uniform_gravity(&integrals, &state, &gravity);
    let with = accelerations(&integrals, &state, &weight).unwrap();
    let without =
      accelerations(&integrals, &state, &GeneralizedForce::zero()).unwrap();
    let in_body = transpose_vector_product(
      &rotation_matrix(&state.quaternion), &gravity);
    assert_vectors_close(
      &subtract(&with.linear, &without.linear), &in_body, 1.0e-12, "a_O");
    assert_vectors_close(&with.angular, &without.angular, 1.0e-12, "omega'");
    assert_vectors_close(
      &with.generalized, &without.generalized, 1.0e-12, "eta''");
  }
}

// ---------------------------------------------------------------------------
// 6. Closed forms
// ---------------------------------------------------------------------------

/// The matrix `W` of `eta'' = -W eta` for small motion about rest, from the
/// solver itself: column `j` is the answer to the elastic force of `eta_j = 1`.
fn free_stiffness<const N: usize>(
  integrals: &ShapeIntegrals<f64, N>,
  stiffness: &[[f64; N]; N]) -> [[f64; N]; N]
{
  let mass_matrix = MassMatrixFactorization::factorize(
    integrals, &integrals.at(&[0.0; N])).expect("a regular mass matrix");
  let columns: [[f64; N]; N] = core::array::from_fn(|j| {
    mass_matrix.solve(&GeneralizedForce
    {
      force: [0.0; 3],
      torque: [0.0; 3],
      generalized: core::array::from_fn(|i| stiffness[i][j]),
    }).expect("a regular mass matrix").generalized
  });
  core::array::from_fn(|i| core::array::from_fn(|j| columns[j][i]))
}

/// The determinant of `matrix - shift 1`, by elimination with row exchanges.
fn shifted_determinant<const N: usize>(
  matrix: &[[f64; N]; N],
  shift: f64) -> f64
{
  let mut a = *matrix;
  for i in 0..N
  {
    a[i][i] -= shift;
  }
  let mut determinant = 1.0;
  for column in 0..N
  {
    let pivot = (column..N)
      .max_by(|&i, &j| a[i][column].abs().total_cmp(&a[j][column].abs()))
      .unwrap();
    if pivot != column
    {
      a.swap(pivot, column);
      determinant = -determinant;
    }
    determinant *= a[column][column];
    for row in (column + 1)..N
    {
      let factor = a[row][column] / a[column][column];
      for k in column..N
      {
        a[row][k] -= factor * a[column][k];
      }
    }
  }
  determinant
}

/// The free frequency between `low` and `high`, rad/s, by bisection.
fn free_frequency_between<const N: usize>(
  integrals: &ShapeIntegrals<f64, N>,
  stiffness: &[[f64; N]; N],
  low: f64,
  high: f64) -> f64
{
  let w = free_stiffness(integrals, stiffness);
  let value = |frequency: f64| {
    shifted_determinant(&w, frequency * frequency)
  };
  let (mut low, mut high) = (low, high);
  let sign = value(low).signum();
  assert!(sign * value(high) < 0.0, "no single frequency in the bracket");
  for _ in 0..200
  {
    let middle = 0.5 * (low + high);
    if sign * value(middle) > 0.0 { low = middle; } else { high = middle; }
  }
  0.5 * (low + high)
}

/// A ring of mass `m1` and a mass `m2` ahead of it, joined by a spring `k`.
fn two_masses(m1: f64, m2: f64) -> ShapeIntegrals<f64, 1>
{
  let ring = BeamSection::<f64, 1>::undeformed(0.0)
    .ring_of_particles::<4>(m1, 0.6).unwrap();
  let mut integrals = ShapeIntegrals::from_particles(&ring);
  integrals.add_particle(&MassParticle
  {
    mass: m2,
    position: [2.0, 0.0, 0.0],
    mode_shapes: [[1.0, 0.0, 0.0]],
  });
  integrals
}

/// `Omega^2 = k (1/m1 + 1/m2)`, and it follows the masses while one of them
/// drains, with the stiffness untouched.
#[test]
fn frequency_of_two_masses_shifts_when_one_drains()
{
  let (m1, full, empty, k) = (3.0, 5.0, 0.4, 70.0);
  let of_full = two_masses(m1, full);
  let of_empty = two_masses(m1, empty);
  for fraction in [0.0, 0.25, 0.5, 1.0]
  {
    let m2 = (1.0 - fraction) * empty + fraction * full;
    let blended = of_empty.blend(&of_full, fraction);
    let square = free_stiffness(&blended, &[[k]])[0][0];
    let expected = k * (1.0 / m1 + 1.0 / m2);
    assert_close(square, expected, 1.0e-12 * expected, "Omega^2");
  }
}

/// The same frequency out of the integration in time: a quarter period after
/// ten whole ones the spring is at its rest length.
#[test]
fn frequency_of_two_masses_emerges_in_time()
{
  let (m1, m2, k) = (3.0, 5.0, 70.0);
  let integrals = two_masses(m1, m2);
  let structure = StructuralModel::new([[k]], [[0.0]]).unwrap();
  let mut start = FlexibleState::<f64, 1>::rigid(
    [0.0; 3], [0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.0; 3]);
  start.generalized_displacement = [0.5];
  let frequency = (k * (1.0 / m1 + 1.0 / m2)).sqrt();
  let period = 2.0 * core::f64::consts::PI / frequency;
  let end = propagate(
    &|_, y: &FlexibleState<f64, 1>| {
      accelerations(&integrals, y, &structure.generalized_force(y))
    },
    &start,
    10.25 * period,
    4000);
  assert_close(end.generalized_displacement[0], 0.0, 1.0e-6, "eta");
  assert_close(end.generalized_velocity[0], -0.5 * frequency, 1.0e-6, "eta'");
}

/// A mode that no rigid motion feels is a damped oscillator with the damping
/// ratio that [`StructuralModel::from_modes`] was given.
#[test]
fn mode_decays_at_its_damping_ratio()
{
  let particles = [
    [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
  ].map(|direction| MassParticle::<f64, 1>
  {
    mass: 0.7,
    position: direction,
    mode_shapes: [direction],
  });
  let integrals = ShapeIntegrals::from_particles(&particles);
  let (frequency, ratio): (f64, f64) = (6.0, 0.05);
  let structure = StructuralModel::from_modes(
    &[integrals.modal_mass[0][0]], &[frequency], &[ratio]).unwrap();
  let mut start = FlexibleState::rigid(
    [0.0; 3], [0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.0; 3]);
  start.generalized_displacement = [0.2];
  let time = 3.0;
  let end = propagate(
    &|_, y: &FlexibleState<f64, 1>| {
      accelerations(&integrals, y, &structure.generalized_force(y))
    },
    &start,
    time,
    3000);
  let root = (1.0 - ratio * ratio).sqrt();
  let (sine, cosine) = (root * frequency * time).sin_cos();
  let expected = 0.2 * (-ratio * frequency * time).exp()
    * (cosine + ratio / root * sine);
  assert_close(
    end.generalized_displacement[0], expected, 1.0e-10, "damped mode");
}

/// Four equal masses on a cross that breathes while it spins. With the angular
/// momentum `4 m r^2 omega` constant, `r'' = r omega^2 - (K/4m)(r - r0)` has
/// the small oscillation `Omega^2 = K/4m + 3 omega^2`. The centrifugal force
/// alone would give `-omega^2`, so this needs the Coriolis term as well.
#[test]
fn spinning_cross_breathes_at_the_closed_form_frequency()
{
  let (m, r0, stiffness, spin) = (0.7, 1.3, 11.0, 1.5);
  let particles = [
    [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
  ].map(|direction| MassParticle::<f64, 1>
  {
    mass: m,
    position: scale(&direction, r0),
    mode_shapes: [direction],
  });
  let integrals = ShapeIntegrals::from_particles(&particles);
  let structure = StructuralModel::new([[stiffness]], [[0.0]]).unwrap();
  let motion = |_: f64, y: &FlexibleState<f64, 1>| {
    accelerations(&integrals, y, &structure.generalized_force(y))
  };

  // Relative equilibrium: (K/4m) (r - r0) = r omega^2.
  let per_mass = stiffness / (4.0 * m);
  let radius = per_mass * r0 / (per_mass - spin * spin);
  let mut start = FlexibleState::rigid(
    [0.0; 3], [0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, spin]);
  start.generalized_displacement = [radius - r0];
  let still = motion(0.0, &start).unwrap();
  assert_close(still.generalized[0], 0.0, 1.0e-13, "equilibrium");

  // A small push outward keeps the angular momentum.
  let amplitude = 1.0e-5;
  let frequency = (per_mass + 3.0 * spin * spin).sqrt();
  start.generalized_velocity = [amplitude * frequency];
  let period = 2.0 * core::f64::consts::PI / frequency;
  let quarter = propagate(&motion, &start, 5.25 * period, 4000);
  assert_close(
    quarter.generalized_displacement[0] - (radius - r0),
    amplitude,
    1.0e-4 * amplitude,
    "largest radius");
  let half = propagate(&motion, &start, 5.5 * period, 4000);
  assert_close(
    half.generalized_displacement[0] - (radius - r0),
    0.0,
    1.0e-4 * amplitude,
    "back at equilibrium");
}

/// Wie's hybrid coordinates: a hub of inertia `J_hub` with two tip masses `m`
/// at `+-l` that bend against each other. The mode has the frequency `sigma`
/// with the hub held and `sigma / sqrt(1 - 2 delta^2 / J)` when it is free,
/// (9.25), with `2 delta^2 = H^2 / M`. Here that is `sigma^2 J / J_hub`.
#[test]
fn hub_with_appendages_has_the_pole_of_wie()
{
  let (hub, tip, l, sigma) = (4.0, 0.3, 5.0, 2.0);
  let particle = |mass, position, shape| {
    MassParticle::<f64, 1> { mass, position, mode_shapes: [shape] }
  };
  let integrals = ShapeIntegrals::from_particles(&[
    particle(hub, [0.0, 0.8, 0.0], [0.0; 3]),
    particle(hub, [0.0, -0.8, 0.0], [0.0; 3]),
    particle(hub, [0.0, 0.0, 0.8], [0.0; 3]),
    particle(hub, [0.0, 0.0, -0.8], [0.0; 3]),
    particle(tip, [l, 0.0, 0.0], [0.0, 0.0, 1.0]),
    particle(tip, [-l, 0.0, 0.0], [0.0, 0.0, -1.0]),
  ]);
  let modal_mass = integrals.modal_mass[0][0];
  let structure =
    StructuralModel::from_modes(&[modal_mass], &[sigma], &[0.0]).unwrap();
  let inertia = integrals.inertia[1][1];
  let coupling = integrals.rotation_coupling[0][1];
  let square = free_stiffness(&integrals, &structure.stiffness)[0][0];
  let pole = sigma * sigma
    / (1.0 - coupling * coupling / (modal_mass * inertia));
  assert_close(square, pole, 1.0e-12 * pole, "Omega^2");
  let hub_inertia = 2.0 * hub * 0.8 * 0.8;
  assert_close(
    square, sigma * sigma * inertia / hub_inertia, 1.0e-12 * pole, "Omega^2");
}

/// A slosh mass on its spring in an accelerating rigid vehicle has the pole
/// (9.3a) that Wie finds for a pendulum, `omega_s^2 (1 + m/m0 + m b (b + l) /
/// J0)` with `omega_s^2 = F / ((m0 + m) l)`, (9.4). `b` is the distance of the
/// pivot behind the centre of mass of the body without the slosh mass, and the
/// mass hangs `l` behind the pivot.
#[test]
fn slosh_spring_has_the_pole_of_wies_pendulum()
{
  let (body_mass, slosh_mass, thrust) = (900.0, 250.0, 2.0e4);
  for (b, l) in [(1.5, 0.8), (-2.0, 0.8), (-0.3, 0.8), (3.0, 2.5)]
  {
    // Two rings; the station of their centre of mass from O is 6 m.
    let mut particles: Vec<MassParticle<f64, 2>> = Vec::new();
    for station in [4.0, 8.0]
    {
      particles.extend(BeamSection::undeformed(station)
        .ring_of_particles::<4>(0.5 * body_mass, 0.7).unwrap());
    }
    let central = body_mass * (0.7 * 0.7 + 2.0 * 2.0);
    let section = BeamSection::undeformed(6.0 - (b + l));
    particles.push(MassParticle::new(
      slosh_mass, &section.slosh_point(0, 1).unwrap()).unwrap());
    let integrals = ShapeIntegrals::from_particles(&particles);

    let axial = thrust / integrals.mass;
    let springs = [0, 1].map(|coordinate| {
      SloshSpring::<f64, 2>::new(coordinate, slosh_mass, 1.0 / l, 0.0).unwrap()
    });
    let engine = BodyPoint { position: [0.0; 3], mode_shapes: [[0.0; 3]; 2] };
    let expected = axial / l
      * (1.0 + slosh_mass / body_mass + slosh_mass * b * (b + l) / central);

    // At rest the answer to a small displacement is -Omega^2 times it.
    for coordinate in [0, 1]
    {
      let displacement = 1.0e-5;
      let mut state = FlexibleState::<f64, 2>::rigid(
        [0.0; 3], [0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.0; 3]);
      state.generalized_displacement[coordinate] = displacement;
      let load = springs.iter().fold(
        GeneralizedForce::point_force(&[thrust, 0.0, 0.0], &engine, &state),
        |sum, spring| sum.add(&spring.generalized_force(&state, axial)));
      let motion = accelerations(&integrals, &state, &load).unwrap();
      assert_close(
        -motion.generalized[coordinate] / displacement,
        expected,
        1.0e-8 * axial / l,
        "slosh pole");
    }
  }
}

/// Nodes and weights of Gauss-Legendre quadrature on `[-1, 1]`, by Newton's
/// method on the Legendre polynomial. Particles placed there integrate every
/// polynomial of degree `2 n - 1` exactly.
fn gauss_legendre(n: usize) -> Vec<(f64, f64)>
{
  (0..n).map(|i| {
    let mut x =
      (core::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
    let mut slope = 0.0;
    for _ in 0..100
    {
      let (mut before, mut value) = (1.0, x);
      for k in 2..=n
      {
        let k = k as f64;
        let next = ((2.0 * k - 1.0) * x * value - (k - 1.0) * before) / k;
        before = value;
        value = next;
      }
      slope = n as f64 * (x * value - before) / (x * x - 1.0);
      x -= value / slope;
    }
    (x, 2.0 / ((1.0 - x * x) * slope * slope))
  }).collect()
}

/// A uniform beam of unit length, mass and bending stiffness on `0 <= x <= 1`,
/// seen from an origin at `x = origin`, that bends along `z` in the powers
/// `(2 x - 1)^2 ... (2 x - 1)^(N + 1)`. Half of each station's mass sits on
/// either side of the axis along `y`, where the bending does not tilt it.
fn uniform_beam<const N: usize>(
  origin: f64) -> (ShapeIntegrals<f64, N>, [[f64; N]; N])
{
  let mut integrals = ShapeIntegrals::zero();
  for (xi, weight) in gauss_legendre(N + 4)
  {
    for side in [-0.1, 0.1]
    {
      integrals.add_particle(&MassParticle
      {
        mass: 0.25 * weight,
        position: [0.5 * (1.0 + xi) - origin, side, 0.0],
        mode_shapes: core::array::from_fn(|i| {
          [0.0, 0.0, xi.powi(i as i32 + 2)]
        }),
      });
    }
  }
  // int w_i'' w_j'' dx with d/dx = 2 d/d xi.
  let stiffness = core::array::from_fn(|i| core::array::from_fn(|j| {
    let (p, q) = (i as f64 + 2.0, j as f64 + 2.0);
    if (i + j) % 2 == 1
    {
      return 0.0;
    }
    16.0 * p * (p - 1.0) * q * (q - 1.0) / (p + q - 3.0)
  }));
  (integrals, stiffness)
}

/// The frequencies of a free-free beam come out of polynomial shapes that are
/// not its modes and are not orthogonal to its rigid motion: Wie (8.37) prints
/// 22.373 and 61.672 in units of `sqrt(EI / (sigma l^4))`. The digits below are
/// the roots of `cos lambda cosh lambda = 1` squared, SciPy 1.18.1 `brentq`.
/// Rayleigh-Ritz approaches them from above; with eight shapes an independent
/// solution (`eigh`, same basis with the two rigid motions) is high by 1.4e-8
/// and 1.1e-6. Where O sits makes no difference.
#[test]
fn free_free_beam_frequencies_emerge_from_polynomial_shapes()
{
  for origin in [0.0, 0.5, 1.4]
  {
    let (integrals, stiffness) = uniform_beam::<8>(origin);
    for (exact, tolerance) in
      [(22.37328544806132, 1.5e-8), (61.67282286792025, 1.2e-6)]
    {
      let found = free_frequency_between(
        &integrals, &stiffness, 0.9 * exact, 1.1 * exact);
      assert!(found > exact * (1.0 - 1.0e-9), "Ritz values are upper bounds");
      assert_close(found, exact, tolerance * exact, "free-free frequency");
    }
  }
}

/// The same beam bent into its first mode and let go. The Taylor series of the
/// mode, `cos(lambda xi / 2) / cos(lambda / 2) + cosh(lambda xi / 2) /
/// cosh(lambda / 2)`, gives the amplitudes of the even shapes; its constant
/// term is a rigid displacement, which nothing feels. After ten and a quarter
/// periods of the exact frequency the beam is straight and at full speed. The
/// series is cut off at a term of 6e-5, which sets the tolerance: over 64
/// radians it holds the frequency to about 1e-6.
#[test]
fn bent_beam_vibrates_at_the_free_free_frequency()
{
  const N: usize = 5;
  let mut integrals = ShapeIntegrals::<f64, N>::zero();
  for (xi, weight) in gauss_legendre(12)
  {
    let section = BeamSection
    {
      lateral_z: core::array::from_fn(|i| xi.powi(2 * i as i32 + 2)),
      ..BeamSection::undeformed(0.5 * xi)
    };
    for side in [-0.1, 0.1]
    {
      integrals.add_particle(
        &MassParticle::new(0.25 * weight, &section.point(side, 0.0)).unwrap());
    }
  }
  let stiffness: [[f64; N]; N] = core::array::from_fn(|i| {
    core::array::from_fn(|j| {
      let (p, q) = (2.0 * i as f64 + 2.0, 2.0 * j as f64 + 2.0);
      16.0 * p * (p - 1.0) * q * (q - 1.0) / (p + q - 3.0)
    })
  });
  let structure = StructuralModel::new(stiffness, [[0.0; N]; N]).unwrap();

  let half_lambda: f64 = 0.5 * 4.730040744862704;
  let square = half_lambda * half_lambda;
  let mut term = 1.0;
  let mut alternating = 1.0;
  let mode: [f64; N] = core::array::from_fn(|i| {
    let k = 2.0 * i as f64;
    term *= square / ((k + 1.0) * (k + 2.0));
    alternating = -alternating;
    term * (alternating / half_lambda.cos() + 1.0 / half_lambda.cosh())
  });

  let frequency = 4.0 * square;
  let period = 2.0 * core::f64::consts::PI / frequency;
  let mut start = FlexibleState::rigid(
    [0.0; 3], [0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.0; 3]);
  start.generalized_displacement = mode;
  let end = propagate(
    &|_, y: &FlexibleState<f64, N>| {
      accelerations(&integrals, y, &structure.generalized_force(y))
    },
    &start,
    10.25 * period,
    8000);
  // Deflection of the tip relative to the middle of the beam.
  let tip = |amplitudes: &[f64; N]| amplitudes.iter().sum::<f64>();
  let full = tip(&mode);
  let deflection = tip(&end.generalized_displacement) / full;
  let speed = tip(&end.generalized_velocity) / (full * frequency);
  assert_close(deflection, 0.0, 1.0e-4, "deflection");
  assert_close(speed, -1.0, 1.0e-3, "speed");
  assert_vectors_close(&end.angular_velocity, &[0.0; 3], 1.0e-9, "omega");
}

// ---------------------------------------------------------------------------
// 9. Beam sections
// ---------------------------------------------------------------------------

/// Every shape a section can have, with values of order one.
fn general_section(lcg: &mut Lcg) -> BeamSection<f64, 3>
{
  BeamSection
  {
    station: lcg.between(-3.0, 3.0),
    axial: lcg.array(1.0),
    lateral_y: lcg.array(1.0),
    lateral_z: lcg.array(1.0),
    slope_y: lcg.array(1.0),
    slope_z: lcg.array(1.0),
    torsion: lcg.array(1.0),
  }
}

/// Three particles are enough. Their integrals are the closed forms (31) of a
/// section with the radius of gyration `k` across and `sqrt(2) k` along the
/// axis, and more particles change nothing.
#[test]
fn ring_has_the_closed_form_integrals_of_a_section()
{
  let mut lcg = Lcg(91);
  for _ in 0..10
  {
    let section = general_section(&mut lcg);
    let (mass, k) = (2.7, 0.8);
    let ring = section.ring_of_particles::<3>(mass, k).unwrap();
    let integrals = ShapeIntegrals::from_particles(&ring);
    let more = ShapeIntegrals::from_particles(
      &section.ring_of_particles::<7>(mass, k).unwrap());
    assert!(integrals_distance(&integrals, &more) < 1.0e-13);

    let x = section.station;
    let gyration = k * k;
    assert_close(integrals.mass, mass, 1.0e-14, "m");
    assert_vectors_close(
      &integrals.first_moment, &[mass * x, 0.0, 0.0], 1.0e-14, "s");
    let across = mass * (x * x + gyration);
    assert_vectors_close(
      integrals.inertia.as_flattened(),
      &[2.0 * mass * gyration, 0.0, 0.0, 0.0, across, 0.0, 0.0, 0.0, across],
      1.0e-13,
      "J");
    for i in 0..3
    {
      let (v, w) = (section.lateral_y[i], section.lateral_z[i]);
      let (v_slope, w_slope) = (section.slope_y[i], section.slope_z[i]);
      let torsion = section.torsion[i];
      assert_vectors_close(
        &integrals.translation_coupling[i],
        &[mass * section.axial[i], mass * v, mass * w],
        1.0e-13,
        "S");
      assert_vectors_close(
        &integrals.rotation_coupling[i],
        &[
          2.0 * mass * gyration * torsion,
          -mass * (x * w + gyration * w_slope),
          mass * (x * v + gyration * v_slope),
        ],
        1.0e-13,
        "H");
      for j in 0..3
      {
        let expected = mass * (section.axial[i] * section.axial[j]
          + v * section.lateral_y[j]
          + w * section.lateral_z[j]
          + gyration * (v_slope * section.slope_y[j]
            + w_slope * section.slope_z[j]
            + 2.0 * torsion * section.torsion[j]));
        assert_close(integrals.modal_mass[i][j], expected, 1.0e-13, "M");
      }
    }
  }
}

/// The first particle stands on +y and the next ones turn toward +z.
#[test]
fn ring_starts_on_y_and_turns_toward_z()
{
  let ring = BeamSection::<f64, 1>::undeformed(2.0)
    .ring_of_particles::<4>(8.0, 0.5_f64.sqrt()).unwrap();
  let places = [
    [2.0, 1.0, 0.0], [2.0, 0.0, 1.0], [2.0, -1.0, 0.0], [2.0, 0.0, -1.0]];
  for (particle, place) in ring.iter().zip(&places)
  {
    assert_eq!(particle.mass, 2.0);
    assert_vectors_close(&particle.position, place, 1.0e-15, "place");
  }
}

/// A slosh mass rides on the axis: it takes the axial and lateral shapes of its
/// section, feels neither slope nor torsion, and adds a metre per metre along
/// `y` and `z` on its own two coordinates.
#[test]
fn slosh_point_follows_the_axis_and_adds_its_own_motion()
{
  let section = BeamSection::<f64, 5>
  {
    station: 7.0,
    axial: [0.1, 0.0, 0.0, 0.2, 0.0],
    lateral_y: [0.3, 0.0, 0.0, 0.4, 0.0],
    lateral_z: [-0.5, 0.0, 0.0, 0.6, 0.0],
    slope_y: [0.7, 0.0, 0.0, 0.8, 0.0],
    slope_z: [0.9, 0.0, 0.0, 1.0, 0.0],
    torsion: [1.1, 0.0, 0.0, 1.2, 0.0],
  };
  let point = section.slosh_point(4, 1).unwrap();
  assert_eq!(point.position, [7.0, 0.0, 0.0]);
  assert_eq!(
    point.mode_shapes,
    [
      [0.1, 0.3, -0.5],
      [0.0, 0.0, 1.0],
      [0.0; 3],
      [0.2, 0.4, 0.6],
      [0.0, 1.0, 0.0],
    ]);
}

/// A free-free beam as thick as a tenth of its length in radius of gyration,
/// made of rings. The references are the first two roots of the frequency
/// equation of `EI W'''' + mu k^2 Omega^2 W'' - mu Omega^2 W = 0` with
/// `W'' = 0` and `EI W''' + mu k^2 Omega^2 W' = 0` at both ends, by NumPy 2.5.5
/// and SciPy 1.18.1 `brentq`, for unit `EI`, mass and length and `k = 0.1`.
/// Without rotary inertia they would be 22.4 and 61.7.
#[test]
fn rings_give_a_beam_its_rotary_inertia()
{
  const N: usize = 8;
  let mut integrals = ShapeIntegrals::<f64, N>::zero();
  for (xi, weight) in gauss_legendre(N + 4)
  {
    let section = BeamSection
    {
      lateral_z: core::array::from_fn(|i| xi.powi(i as i32 + 2)),
      slope_z: core::array::from_fn(|i| {
        2.0 * (i as f64 + 2.0) * xi.powi(i as i32 + 1)
      }),
      ..BeamSection::undeformed(0.5 * xi)
    };
    for particle in
      section.ring_of_particles::<3>(0.5 * weight, 0.1).unwrap()
    {
      integrals.add_particle(&particle);
    }
  }
  let (_, stiffness) = uniform_beam::<N>(0.5);
  for (exact, tolerance) in
    [(18.275705881467534, 1.0e-8), (42.59249714923622, 1.0e-6)]
  {
    let found = free_frequency_between(
      &integrals, &stiffness, 0.9 * exact, 1.1 * exact);
    assert!(found > exact * (1.0 - 1.0e-9), "Ritz values are upper bounds");
    assert_close(found, exact, tolerance * exact, "Rayleigh beam");
  }
}

// ---------------------------------------------------------------------------
// 7. Variable mass
// ---------------------------------------------------------------------------

/// A hull that does not bend, and liquid that drains in place at a constant
/// rate and leaves through point exits, in equal shares.
struct DrainingVehicle
{
  hull: ShapeIntegrals<f64, 1>,
  liquid: ShapeIntegrals<f64, 1>,
  burn_time: f64,
  exits: Vec<Vector3<f64>>,
  /// Whole thrust, body components, shared by the exits like the flow.
  thrust: Vector3<f64>,
}

impl DrainingVehicle
{
  fn integrals(&self, time: f64) -> ShapeIntegrals<f64, 1>
  {
    self.hull.add_scaled(1.0 - time / self.burn_time, &self.liquid)
  }

  fn mass_flow(&self) -> f64
  {
    self.liquid.mass / self.burn_time
  }

  fn flow(&self, eta: &[f64; 1]) -> InternalFlow<f64>
  {
    let drain = self.liquid.scale(-1.0 / self.burn_time);
    let share = self.mass_flow() / self.exits.len() as f64;
    self.exits.iter().fold(
      InternalFlow::zero().add_drain(&drain, eta),
      |flow, exit| flow.add_exhaust(share, exit).unwrap())
  }

  fn thrust_load(&self, state: &FlexibleState<f64, 1>)
    -> GeneralizedForce<f64, 1>
  {
    let share = scale(&self.thrust, 1.0 / self.exits.len() as f64);
    self.exits.iter().fold(GeneralizedForce::zero(), |sum, exit| {
      let point = BodyPoint { position: *exit, mode_shapes: [[0.0; 3]] };
      sum.add(&GeneralizedForce::point_force(&share, &point, state))
    })
  }

  fn acceleration(
    &self,
    time: f64,
    state: &FlexibleState<f64, 1>) -> Option<FlexibleAcceleration<f64, 1>>
  {
    let flow = self.flow(&state.generalized_displacement);
    accelerations(
      &self.integrals(time),
      state,
      &self.thrust_load(state).add(&flow.generalized_force(state)))
  }
}

/// `dv = c ln(m0 / m1) - g t` for a burn straight up: Sutton (4-6), Zipfel
/// (5.21) and (5.22).
#[test]
fn burn_along_the_axis_gives_the_rocket_equation()
{
  let hull = ShapeIntegrals::from_particles(&with_idle_coordinate(&[
    (300.0, [4.0, 1.0, 0.0]),
    (300.0, [4.0, -1.0, 0.0]),
    (200.0, [-4.0, 0.0, 1.0]),
    (200.0, [-4.0, 0.0, -1.0]),
  ]));
  let liquid = ShapeIntegrals::from_particles(&with_idle_coordinate(&[
    (2500.0, [2.0, 0.0, 0.0]),
    (1500.0, [-1.0, 0.0, 0.0]),
  ]));
  let (exhaust_speed, burn_time, gravity) = (3000.0, 80.0, 9.80665);
  let vehicle = DrainingVehicle
  {
    thrust: [liquid.mass / burn_time * exhaust_speed, 0.0, 0.0],
    hull,
    liquid,
    burn_time,
    exits: vec![[-5.0, 0.0, 0.0]],
  };
  // The nose, body x, points to inertial z.
  let quarter = core::f64::consts::FRAC_1_SQRT_2;
  let start = FlexibleState::rigid(
    [0.0; 3], [0.0; 3], [quarter, 0.0, -quarter, 0.0], [0.0; 3]);
  let end = propagate(
    &|t, y: &FlexibleState<f64, 1>| {
      let integrals = vehicle.integrals(t);
      let flow = vehicle.flow(&y.generalized_displacement);
      let load = vehicle.thrust_load(y)
        .add(&flow.generalized_force(y))
        .add(&GeneralizedForce::uniform_gravity(
          &integrals, y, &[0.0, 0.0, -gravity]));
      accelerations(&integrals, y, &load)
    },
    &start,
    burn_time,
    2000);
  let gain = exhaust_speed * 5.0_f64.ln() - gravity * burn_time;
  assert_vectors_close(&end.velocity, &[0.0, 0.0, gain], 1.0e-7, "dv");
  assert_vectors_close(&end.angular_velocity, &[0.0; 3], 1.0e-15, "omega");
}

/// A uniform cylinder of radius `radius` and half-length `half_length` that
/// burns everywhere at once. Two rings have its inertia.
fn burning_cylinder(
  radius: f64,
  half_length: f64,
  exits: Vec<Vector3<f64>>) -> DrainingVehicle
{
  let mut particles: Vec<MassParticle<f64, 1>> = Vec::new();
  for side in [-1.0, 1.0]
  {
    let station = side * half_length / 3.0_f64.sqrt();
    particles.extend(BeamSection::undeformed(station)
      .ring_of_particles::<4>(500.0, 0.5 * radius).unwrap());
  }
  // Two equal particles that share a place and go opposite ways carry the one
  // coordinate, and nothing excites it.
  let half = MassParticle { mass: 0.5 * particles[0].mass, ..particles[0] };
  particles[0] = MassParticle { mode_shapes: [[1.0, 0.0, 0.0]], ..half };
  particles.push(MassParticle { mode_shapes: [[-1.0, 0.0, 0.0]], ..half });
  DrainingVehicle
  {
    hull: ShapeIntegrals::zero(),
    liquid: ShapeIntegrals::from_particles(&particles),
    burn_time: 60.0,
    exits,
    thrust: [0.0; 3],
  }
}

/// Everything shrinks alike, so the rate across the axis follows (23),
/// `(m/m0)^(l^2/k^2 - 1)`, while its direction turns at the constant rate
/// `omega_x (1 - J_x/J_y)` of a symmetric top. With the exit spread over the
/// end disk of the cylinder the spin stays constant: Eke (4.26)-(4.31). With a
/// point exit on the axis nothing carries spin away, and it grows as `m0/m`.
#[test]
fn shrinking_cylinder_shows_jet_damping()
{
  let (radius, half_length) = (1.5, 4.0);
  let across = 0.25 * radius * radius + half_length * half_length / 3.0;
  let along = 0.5 * radius * radius;
  let rim = radius / 2.0_f64.sqrt();
  let end_disk: Vec<Vector3<f64>> = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0),
    (0.0, -1.0)].map(|(y, z)| [-half_length, rim * y, rim * z]).to_vec();
  let square = half_length * half_length + 0.25 * radius * radius;

  for (exits, arm_across, arm_along) in [
    (end_disk, square, along),
    // Close to the centre of mass: the loss of inertia wins.
    (vec![[-0.6, 0.0, 0.0]], 0.36, 0.0),
  ]
  {
    let vehicle = burning_cylinder(radius, half_length, exits);
    let (spin, rate) = (0.4, 0.3);
    let start = FlexibleState::rigid(
      [0.0; 3], [0.0; 3], [1.0, 0.0, 0.0, 0.0], [spin, rate, 0.0]);
    let (duration, left) = (36.0, 0.4);
    let end = propagate(
      &|t, y| vehicle.acceleration(t, y), &start, duration, 4000);

    let size = rate * f64::powf(left, arm_across / across - 1.0);
    assert_close(
      end.angular_velocity[1].hypot(end.angular_velocity[2]),
      size,
      1.0e-10,
      "rate across the axis");
    assert_close(
      end.angular_velocity[0],
      spin * f64::powf(left, arm_along / along - 1.0),
      1.0e-10,
      "spin");
    if arm_along > 0.0
    {
      let angle = -spin * (1.0 - along / across) * duration;
      assert_vectors_close(
        &end.angular_velocity,
        &[spin, size * angle.cos(), size * angle.sin()],
        1.0e-10,
        "omega");
    }
  }
}

/// The liquid drains from where it is now. `s'_m` and `J'_m` are the sums of
/// (22) over the displaced particles, with the mass rates in place of masses,
/// and an exit adds one more term of the same form.
#[test]
fn drain_is_counted_where_the_liquid_is_now()
{
  let mut lcg = Lcg(122);
  let eta: [f64; 3] = lcg.array(0.8);
  let exit = lcg.vector(2.0);
  let rates: Vec<MassParticle<f64, 3>> = (0..7).map(|_| MassParticle
  {
    mass: -lcg.between(0.5, 3.0),
    position: lcg.vector(1.5),
    mode_shapes: core::array::from_fn(|_| lcg.vector(0.7)),
  }).collect();
  let drained: f64 = rates.iter().map(|particle| -particle.mass).sum();
  let flow = InternalFlow::zero()
    .add_drain(&ShapeIntegrals::from_particles(&rates), &eta)
    .add_exhaust(drained, &exit).unwrap();

  let unit = |row: usize| -> Vector3<f64> {
    core::array::from_fn(|i| if i == row { 1.0 } else { 0.0 })
  };
  let mut momentum = scale(&exit, drained);
  let mut inertia: Matrix3<f64> = core::array::from_fn(|row| {
    scale(&cross(&exit, &cross(&unit(row), &exit)), drained)
  });
  for particle in &rates
  {
    let p = particle.point().displaced_position(&eta);
    momentum = add_scaled(&momentum, particle.mass, &p);
    for (row, sum) in inertia.iter_mut().enumerate()
    {
      // Row a of |p|^2 1 - p p^T is p x (e_a x p).
      *sum = add_scaled(sum, particle.mass, &cross(&p, &cross(&unit(row), &p)));
    }
  }
  assert_close(flow.net_mass_rate, 0.0, 1.0e-14, "balance");
  assert_vectors_close(&flow.relative_momentum, &momentum, 1.0e-13, "q");
  for row in 0..3
  {
    assert_vectors_close(
      &flow.inertia_rate[row], &inertia[row], 1.0e-13, "inertia rate");
  }
}

/// A tumbling hull that drains and thrusts, described from two origins on the
/// axis: the variable-mass terms (22) move with O.
#[test]
fn draining_vehicle_does_not_depend_on_the_origin_on_the_axis()
{
  let mut lcg = Lcg(71);
  let hull = with_idle_coordinate(&random_rigid_particles(&mut lcg, 6));
  let liquid = with_idle_coordinate(&[
    (4.0, [1.2, 0.0, 0.0]), (3.0, [-0.4, 0.0, 0.0]), (2.0, [0.5, 0.0, 0.0]),
  ]);
  let exits = [[-2.0, 0.0, 0.0], [-1.6, 0.0, 0.0]];
  let vehicle = |d: &Vector3<f64>| {
    let start = FlexibleState::rigid(
      [0.0; 3], [0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.0; 3]);
    let moved = |particles: &[MassParticle<f64, 1>]| {
      ShapeIntegrals::from_particles(&moved_origin(particles, &start, d).0)
    };
    DrainingVehicle
    {
      hull: moved(&hull),
      liquid: moved(&liquid),
      burn_time: 5.0,
      exits: exits.map(|exit| subtract(&exit, d)).to_vec(),
      thrust: [30.0, 0.4, -0.6],
    }
  };
  let state: FlexibleState<f64, 1> = FlexibleState::rigid(
    lcg.vector(5.0), lcg.vector(2.0), lcg.attitude(), lcg.vector(1.0));
  let d = [-3.7, 0.0, 0.0];
  let (_, moved_state) = moved_origin(&hull, &state, &d);
  let (original, moved) = (vehicle(&[0.0; 3]), vehicle(&d));

  let end = propagate(&|t, y| original.acceleration(t, y), &state, 4.0, 4000);
  let moved_end =
    propagate(&|t, y| moved.acceleration(t, y), &moved_state, 4.0, 4000);
  let (_, expected) = moved_origin(&hull, &end, &d);
  let distance = state_distance(&moved_end, &expected);
  assert!(distance < 1.0e-11, "the two motions differ by {distance:e}");
}

/// A feed line from the tank to the exit loads a rigid hull like (22) and the
/// swirl term `-omega x h` with `h = mdot a x b`, which is zero on a line
/// through O: note §7.3.
#[test]
fn feed_line_of_a_rigid_hull_agrees_with_the_drain_and_exhaust_terms()
{
  let mut lcg = Lcg(72);
  for on_axis in [true, false]
  {
    let mass_flow = 13.0;
    let mut tank = lcg.vector(3.0);
    let mut exit = lcg.vector(3.0);
    if on_axis
    {
      tank = [tank[0], 0.0, 0.0];
      exit = [exit[0], 0.0, 0.0];
    }
    let point = |position| BodyPoint { position, mode_shapes: [[0.0; 3]] };
    let state: FlexibleState<f64, 1> = FlexibleState::rigid(
      lcg.vector(5.0), lcg.vector(2.0), lcg.attitude(), lcg.vector(1.0));
    let line = FeedLineSegment::new(mass_flow, point(tank), point(exit))
      .unwrap().generalized_force(&state);

    let mut drain = ShapeIntegrals::<f64, 1>::zero();
    drain.add_particle(&MassParticle
    {
      mass: -mass_flow,
      position: tank,
      mode_shapes: [[0.0; 3]],
    });
    let flow = InternalFlow::zero()
      .add_drain(&drain, &[0.0])
      .add_exhaust(mass_flow, &exit).unwrap();
    assert_eq!(flow.net_mass_rate, 0.0);
    let terms = flow.generalized_force(&state);
    let swirl = scale(&cross(&tank, &exit), mass_flow);
    let torque = subtract(
      &terms.torque, &cross(&state.angular_velocity, &swirl));
    assert_vectors_close(&line.force, &terms.force, 1.0e-12, "force");
    assert_vectors_close(&line.torque, &torque, 1.0e-12, "torque");
    if on_axis
    {
      assert_vectors_close(&line.torque, &terms.torque, 1.0e-12, "torque");
    }
  }
}

/// (25) against a packet of liquid that is halfway down a run of line in a
/// vehicle that turns and bends. Its position in inertial axes is
/// differentiated twice with a five-point formula, once for each direction of
/// flow; half the difference of the two accelerations is what the flow adds.
/// The force on the liquid is uniform along the run, so one packet in the
/// middle that carries the mass of the run stands for all of it.
#[test]
fn feed_line_of_a_bending_vehicle_agrees_with_moving_packets()
{
  const N: usize = 3;
  let mut lcg = Lcg(73);
  for _ in 0..10
  {
    let mut point = || BodyPoint
    {
      position: lcg.vector(2.0),
      mode_shapes: core::array::from_fn(|_| lcg.vector(0.6)),
    };
    let (start, end) = (point(), point());
    let state: FlexibleState<f64, N> = lcg.state(1.0);
    let mass_flow = 7.0;
    // Runs per second.
    let speed = 0.9;

    let axis_rate = norm(&state.angular_velocity);
    let axis = scale(&state.angular_velocity, 1.0 / axis_rate);
    let position = |time: f64, direction: f64| {
      // Constant rates: the flow terms depend on the rates alone.
      let eta: [f64; N] = core::array::from_fn(|i| {
        state.generalized_displacement[i]
          + time * state.generalized_velocity[i]
      });
      let s = 0.5 + direction * speed * time;
      let p = add(
        &scale(&start.displaced_position(&eta), 1.0 - s),
        &scale(&end.displaced_position(&eta), s));
      matrix_vector_product(
        &rotation_matrix(
          &quaternion_from_axis_angle(&axis, axis_rate * time)), &p)
    };
    let h = 1.0e-2;
    let acceleration = |direction: f64| -> Vector3<f64> {
      let at = |steps: f64| position(steps * h, direction);
      let (a, b, c, d, e) = (at(-2.0), at(-1.0), at(0.0), at(1.0), at(2.0));
      core::array::from_fn(|i| {
        (16.0 * (b[i] + d[i]) - a[i] - e[i] - 30.0 * c[i]) / (12.0 * h * h)
      })
    };
    let flow_part = scale(
      &subtract(&acceleration(1.0), &acceleration(-1.0)), 0.5);
    let middle = BodyPoint
    {
      position: scale(&add(&start.position, &end.position), 0.5),
      mode_shapes: core::array::from_fn(|i| {
        scale(&add(&start.mode_shapes[i], &end.mode_shapes[i]), 0.5)
      }),
    };
    let expected = GeneralizedForce::point_force(
      &scale(&flow_part, -mass_flow / speed), &middle, &state);

    let load = FeedLineSegment::new(mass_flow, start, end)
      .unwrap().generalized_force(&state);
    let tolerance = 2.0e-7;
    assert_vectors_close(&load.force, &expected.force, tolerance, "force");
    assert_vectors_close(&load.torque, &expected.torque, tolerance, "torque");
    assert_vectors_close(
      &load.generalized, &expected.generalized, tolerance, "modes");
  }
}

/// A vehicle that turns, bends, drains a tank through a feed line and thrusts.
/// What is inside the control volume, the stream included, has the momentum
/// `P + R q` and the angular momentum `L + x_O x R q + R h`, where
/// `q = mdot (b - a)` and `h = mdot a x b` for the present ends `a` and `b` of
/// the line. Only the thrust and the matter that leaves with the velocity of
/// the exit may change them, (26a). Nothing is neglected, so (8) with (25) must
/// obey both balances to the error of RK4.
#[test]
fn bending_vehicle_with_a_feed_line_obeys_the_control_volume_balances()
{
  const N: usize = 3;
  let mut lcg = Lcg(74);
  let hull = ShapeIntegrals::from_particles(&lcg.particles::<N>(7));
  let structure = StructuralModel::new(
    lcg.positive_definite(3.0, 5.0), lcg.positive_definite(0.4, 0.1)).unwrap();
  let mut point = || BodyPoint
  {
    position: lcg.vector(2.0),
    mode_shapes: core::array::from_fn(|_| lcg.vector(0.6)),
  };
  let (tank, exit) = (point(), point());
  let thrust = lcg.vector(6.0);
  let start: FlexibleState<f64, N> = lcg.state(0.8);

  let (liquid, mass_flow, duration) = (6.0, 1.5, 3.0);
  let mut full_tank = ShapeIntegrals::zero();
  full_tank.add_particle(&MassParticle::new(liquid, &tank).unwrap());
  let integrals = |time: f64| {
    hull.add_scaled(1.0 - mass_flow * time / liquid, &full_tank)
  };
  let line = FeedLineSegment::new(mass_flow, tank, exit).unwrap();
  let motion = |time: f64, y: &FlexibleState<f64, N>| accelerations(
    &integrals(time),
    y,
    &structure.generalized_force(y)
      .add(&line.generalized_force(y))
      .add(&GeneralizedForce::point_force(&thrust, &exit, y)));

  let inside = |time: f64, y: &FlexibleState<f64, N>| {
    let rotation = rotation_matrix(&y.quaternion);
    let a = tank.displaced_position(&y.generalized_displacement);
    let b = exit.displaced_position(&y.generalized_displacement);
    let stream = matrix_vector_product(
      &rotation, &scale(&subtract(&b, &a), mass_flow));
    let turning = matrix_vector_product(
      &rotation, &scale(&cross(&a, &b), mass_flow));
    let momentum = add(&linear_momentum(&integrals(time), y), &stream);
    let angular = add(
      &angular_momentum(&integrals(time), y),
      &add(&cross(&y.position, &stream), &turning));
    (momentum, angular)
  };
  let supply = |y: &FlexibleState<f64, N>| {
    let force = subtract(
      &matrix_vector_product(&rotation_matrix(&y.quaternion), &thrust),
      &scale(&exit.inertial_velocity(y), mass_flow));
    (force, cross(&exit.inertial_position(y), &force))
  };

  let steps = 6000;
  let step = duration / steps as f64;
  let mut state = start;
  let (mut impulse, mut angular_impulse) = ([0.0; 3], [0.0; 3]);
  for n in 0..=steps
  {
    // Simpson's rule.
    let weight = step / 3.0
      * if n == 0 || n == steps { 1.0 } else { 2.0 + 2.0 * (n % 2) as f64 };
    let (force, torque) = supply(&state);
    impulse = add_scaled(&impulse, weight, &force);
    angular_impulse = add_scaled(&angular_impulse, weight, &torque);
    if n < steps
    {
      state = runge_kutta_4_step(&motion, n as f64 * step, &state, step)
        .unwrap();
    }
  }
  let (before, angular_before) = inside(0.0, &start);
  let (after, angular_after) = inside(duration, &state);
  assert!(norm(&subtract(&after, &before)) > 1.0, "nothing happened");
  assert_vectors_close(
    &after, &add(&before, &impulse), 1.0e-10, "momentum");
  assert_vectors_close(
    &angular_after,
    &add(&angular_before, &angular_impulse),
    1.0e-9,
    "angular momentum");
}

// ---------------------------------------------------------------------------
// 8. Packets of mass
// ---------------------------------------------------------------------------

/// A rocket that throws out packets instead of a stream, flown by
/// `cosmos_dynamics::rigid_body` between the packets. It knows nothing of (8)
/// or (22), only the conservation of momentum and angular momentum.
struct PacketRocket
{
  hull: Vec<(f64, Vector3<f64>)>,
  liquid: f64,
  /// Tank, exit and centre of mass are on the x axis.
  tank: Vector3<f64>,
  exit: Vector3<f64>,
  /// Velocity of the exhaust relative to the exit, body components, m/s.
  exhaust_velocity: Vector3<f64>,
  mass_flow: f64,
}

impl PacketRocket
{
  fn properties(
    &self,
    in_tank: f64,
    at_exit: f64) -> (f64, Vector3<f64>, [[f64; 3]; 3])
  {
    let mut particles = self.hull.clone();
    particles.push((in_tank, self.tank));
    particles.push((at_exit, self.exit));
    central_properties(&particles)
  }

  /// Momentum of the stream relative to the hull, `q = mdot (exit - tank)`.
  fn stream_momentum(&self) -> Vector3<f64>
  {
    scale(&subtract(&self.exit, &self.tank), self.mass_flow)
  }

  /// `start` is the state of the hull and O. The hull that a stream runs
  /// through moves with the velocity it has between packets minus `q/m`: each
  /// hop throws it back a little. So `q/m` is added at the start and taken away
  /// at the end.
  fn fly(
    &self,
    start: &FlexibleState<f64, 1>,
    duration: f64,
    packets: usize) -> FlexibleState<f64, 1>
  {
    let step = duration / packets as f64;
    let packet = self.mass_flow * step;
    let stream = self.stream_momentum();

    let (mass, center, _) = self.properties(self.liquid, 0.0);
    let rotation = rotation_matrix(&start.quaternion);
    let relative = add(
      &cross(&start.angular_velocity, &center), &scale(&stream, 1.0 / mass));
    let mut state = rigid_body::State
    {
      position: add(
        &start.position, &matrix_vector_product(&rotation, &center)),
      velocity: add(
        &start.velocity, &matrix_vector_product(&rotation, &relative)),
      quaternion: start.quaternion,
      angular_velocity_body: start.angular_velocity,
    };
    let solve = |inertia: [[f64; 3]; 3], torque: &Vector3<f64>| {
      rigid_body::Model::new(1.0, inertia).unwrap()
        .solve_inertia(torque).unwrap()
    };

    for n in 0..packets
    {
      let before = self.liquid - n as f64 * packet;
      let after = before - packet;
      let (_, _, inertia_before) = self.properties(before, 0.0);
      let (_, center_hopped, inertia_hopped) = self.properties(after, packet);
      let (mass, center, inertia) = self.properties(after, 0.0);
      let rotation = rotation_matrix(&state.quaternion);

      // The hop, on a line through the centre of mass: the centre of mass, its
      // velocity, the attitude and the angular momentum stay.
      let omega = solve(
        inertia_hopped,
        &matrix_vector_product(&inertia_before, &state.angular_velocity_body));

      // The packet goes, and the rest of the rigid body carries on. Relative to
      // the mean motion of the hull it leaves at the exhaust velocity.
      let shift = subtract(&center, &center_hopped);
      let impulse = scale(
        &subtract(&scale(&stream, 1.0 / mass), &self.exhaust_velocity),
        packet);
      state.position = add(
        &state.position, &matrix_vector_product(&rotation, &shift));
      state.velocity = add(
        &state.velocity,
        &matrix_vector_product(
          &rotation,
          &add(&cross(&omega, &shift), &scale(&impulse, 1.0 / mass))));
      state.angular_velocity_body = add(
        &omega,
        &solve(inertia, &cross(&subtract(&self.exit, &center), &impulse)));

      state = rigid_body::Model::new(mass, inertia).unwrap()
        .propagate_classical_4(
          &state, &rigid_body::Wrench::default(), 0.5 * step, 2)
        .unwrap();
    }

    let left = self.liquid - packets as f64 * packet;
    let (mass, center, _) = self.properties(left, 0.0);
    let mut end = from_central_state::<1>(&state, &center);
    end.velocity = subtract(
      &end.velocity,
      &matrix_vector_product(
        &rotation_matrix(&end.quaternion), &scale(&stream, 1.0 / mass)));
    end
  }
}

/// A tumbling rocket burns 30 % of its mass. The packet simulation approaches
/// the solution of (8) with the terms (22) at first order in the size of the
/// packets, and extrapolating it to packets of no size closes the gap. Without
/// (22) the gap stays.
#[test]
fn packets_of_mass_converge_to_the_variable_mass_terms()
{
  let rocket = PacketRocket
  {
    hull: vec![
      (120.0, [6.0, 1.2, 0.0]),
      (120.0, [6.0, -1.2, 0.0]),
      (100.0, [-3.0, 0.0, 1.5]),
      (100.0, [-3.0, 0.0, -1.5]),
      (80.0, [2.0, 0.8, 0.0]),
      (80.0, [2.0, -0.8, 0.0]),
    ],
    liquid: 400.0,
    tank: [2.5, 0.0, 0.0],
    exit: [-5.0, 0.0, 0.0],
    exhaust_velocity: [-200.0, 1.0, -0.6],
    mass_flow: 10.0,
  };
  let duration = 30.0;
  let start: FlexibleState<f64, 1> = FlexibleState::rigid(
    [5.0, -3.0, 2.0],
    [1.0, 0.5, -2.0],
    [0.5, 0.5, 0.5, 0.5],
    [0.15, -0.2, 0.25]);

  let vehicle = DrainingVehicle
  {
    hull: ShapeIntegrals::from_particles(&with_idle_coordinate(&rocket.hull)),
    liquid: ShapeIntegrals::from_particles(
      &with_idle_coordinate(&[(rocket.liquid, rocket.tank)])),
    burn_time: rocket.liquid / rocket.mass_flow,
    exits: vec![rocket.exit],
    thrust: scale(&rocket.exhaust_velocity, -rocket.mass_flow),
  };
  let stream = propagate(
    &|t, y| vehicle.acceleration(t, y), &start, duration, 3000);
  let without_flow_terms = propagate(
    &|t, y| accelerations(&vehicle.integrals(t), y, &vehicle.thrust_load(y)),
    &start,
    duration,
    3000);

  let flights = [500, 1000, 2000].map(|packets| {
    rocket.fly(&start, duration, packets)
  });
  let gaps = flights.map(|end| state_distance(&end, &stream));
  // Twice the finer minus the coarser takes the first order out.
  let extrapolated =
    flights[2].add_scaled(1.0, &flights[2]).add_scaled(-1.0, &flights[1]);
  let extrapolated_gap = state_distance(&extrapolated, &stream);
  let gap_without = state_distance(&without_flow_terms, &stream);
  for pair in gaps.windows(2)
  {
    assert_close(pair[0] / pair[1], 2.0, 0.01, "first order in the packets");
  }
  assert!(extrapolated_gap < 1.0e-3, "a gap of {extrapolated_gap} stays");
  assert!(gap_without > 50.0, "(22) hardly matters here: {gap_without}");
}

// ---------------------------------------------------------------------------
// 10. Separation
// ---------------------------------------------------------------------------

/// The same particles as a part sees them: from `origin`, with other shapes.
fn seen_by_part<const N: usize, const M: usize>(
  particles: &[MassParticle<f64, N>],
  origin: &Vector3<f64>,
  mut shapes: impl FnMut(&MassParticle<f64, N>) -> [Vector3<f64>; M])
  -> Vec<MassParticle<f64, M>>
{
  particles.iter().map(|particle| MassParticle
  {
    mass: particle.mass,
    position: subtract(&particle.position, origin),
    mode_shapes: shapes(particle),
  }).collect()
}

fn relative_difference(a: &Vector3<f64>, b: &Vector3<f64>) -> f64
{
  norm(&subtract(a, b)) / norm(b)
}

/// Theorem (a) of §11: with shapes that have nothing to do with those of the
/// parent, each part still has the momentum and angular momentum its particles
/// had, so the two parts together have those of the vehicle.
#[test]
fn separated_parts_keep_both_momenta_whatever_their_shapes()
{
  let mut lcg = Lcg(101);
  for trial in 0..20
  {
    let particles: Vec<MassParticle<f64, 4>> = lcg.particles(12);
    let mut parent: FlexibleState<f64, 4> = lcg.state(1.0);
    parent.generalized_displacement = lcg.array(0.4);
    let (front, back) = particles.split_at(7);

    let origin = lcg.vector(2.0);
    let front_part: Vec<MassParticle<f64, 2>> = seen_by_part(
      front, &origin, |_| core::array::from_fn(|_| lcg.vector(0.7)));
    let origin = lcg.vector(2.0);
    let back_part: Vec<MassParticle<f64, 1>> =
      seen_by_part(back, &origin, |_| [lcg.vector(0.7)]);
    let front_state = separated_state(&parent, front, &front_part).unwrap();
    let back_state = separated_state(&parent, back, &back_part).unwrap();

    let front_integrals = ShapeIntegrals::from_particles(&front_part);
    let back_integrals = ShapeIntegrals::from_particles(&back_part);
    // Only the particles of the front half, still in the motion of the parent.
    let front_before = ShapeIntegrals::from_particles(front);
    let what = format!("trial {trial}");
    assert!(relative_difference(
      &linear_momentum(&front_integrals, &front_state),
      &linear_momentum(&front_before, &parent)) < 1.0e-13, "{what}: P");
    assert!(relative_difference(
      &angular_momentum(&front_integrals, &front_state),
      &angular_momentum(&front_before, &parent)) < 1.0e-13, "{what}: L");

    let whole = ShapeIntegrals::from_particles(&particles);
    assert!(relative_difference(
      &add(
        &linear_momentum(&front_integrals, &front_state),
        &linear_momentum(&back_integrals, &back_state)),
      &linear_momentum(&whole, &parent)) < 1.0e-13, "{what}: sum of P");
    assert!(relative_difference(
      &add(
        &angular_momentum(&front_integrals, &front_state),
        &angular_momentum(&back_integrals, &back_state)),
      &angular_momentum(&whole, &parent)) < 1.0e-13, "{what}: sum of L");
  }
}

/// Theorem (c): a part that has the shapes of the parent, in another basis and
/// from another origin, goes on as before, particle by particle.
#[test]
fn separated_part_with_the_shapes_of_the_parent_moves_as_before()
{
  let mut lcg = Lcg(102);
  for _ in 0..10
  {
    let particles: Vec<MassParticle<f64, 2>> = lcg.particles(6);
    let mut parent: FlexibleState<f64, 2> = lcg.state(1.0);
    parent.generalized_displacement = lcg.array(0.3);
    let part = seen_by_part(&particles, &[1.0, -2.0, 0.5], |particle| {
      let [a, b] = particle.mode_shapes;
      [add_scaled(&a, 0.7, &b), add_scaled(&scale(&b, 2.0), -0.4, &a)]
    });
    let state = separated_state(&parent, &particles, &part).unwrap();
    for (before, after) in particles.iter().zip(&part)
    {
      assert_vectors_close(
        &after.point().inertial_position(&state),
        &before.point().inertial_position(&parent),
        1.0e-12,
        "position");
      assert_vectors_close(
        &after.point().inertial_velocity(&state),
        &before.point().inertial_velocity(&parent),
        1.0e-11,
        "velocity");
    }
    let before = kinetic_energy(
      &ShapeIntegrals::from_particles(&particles), &parent);
    let after = kinetic_energy(&ShapeIntegrals::from_particles(&part), &state);
    assert_close(after, before, 1.0e-12 * before, "kinetic energy");
  }
}

/// Theorem (b): the part can take the shape the parent had but not all of its
/// motion. It loses the energy of the motion it cannot take,
/// `sum m |v - v_hat|^2 / 2`, and no change of its state would lose less.
#[test]
fn separation_loses_only_the_motion_the_part_cannot_carry()
{
  let mut lcg = Lcg(103);
  for _ in 0..10
  {
    let particles: Vec<MassParticle<f64, 3>> = lcg.particles(7);
    let mut parent: FlexibleState<f64, 3> = lcg.state(1.0);
    parent.generalized_displacement = [0.2, -0.3, 0.0];
    // The part lacks the third shape, so this is what it cannot carry.
    parent.generalized_velocity[2] = 1.0;
    let part = seen_by_part(&particles, &[0.4, 0.3, -1.0], |particle| {
      [particle.mode_shapes[0], particle.mode_shapes[1]]
    });
    let state = separated_state(&parent, &particles, &part).unwrap();
    let misfit = |state: &FlexibleState<f64, 2>| -> f64 {
      particles.iter().zip(&part).map(|(before, after)| {
        let difference = subtract(
          &before.point().inertial_velocity(&parent),
          &after.point().inertial_velocity(state));
        0.5 * before.mass * dot(&difference, &difference)
      }).sum()
    };
    let before = kinetic_energy(
      &ShapeIntegrals::from_particles(&particles), &parent);
    let after = kinetic_energy(&ShapeIntegrals::from_particles(&part), &state);
    let lost = misfit(&state);
    assert!(lost > 1.0e-3 * before, "the test has to lose something: {lost}");
    assert_close(before - after, lost, 1.0e-11 * before, "energy lost");

    for _ in 0..20
    {
      let mut other = state;
      other.velocity = add(&other.velocity, &lcg.vector(0.01));
      other.angular_velocity = add(&other.angular_velocity, &lcg.vector(0.01));
      other.generalized_velocity[0] += lcg.between(-0.01, 0.01);
      other.generalized_velocity[1] += lcg.between(-0.01, 0.01);
      assert!(misfit(&other) > lost, "the projection is the best fit");
    }
  }
}

/// At the distance of a low orbit from the origin and at orbital speed the part
/// still turns as it should: places and velocities are fitted relative to the
/// parent's O.
#[test]
fn separation_far_from_the_inertial_origin_keeps_its_digits()
{
  let mut lcg = Lcg(104);
  let particles: Vec<MassParticle<f64, 2>> = lcg.particles(6);
  let near: FlexibleState<f64, 2> = lcg.state(0.3);
  let far = FlexibleState
  {
    position: [4.0e6, -5.0e6, 1.5e6],
    velocity: [5.0e3, 4.0e3, 4.5e3],
    ..near
  };
  let part: Vec<MassParticle<f64, 1>> = seen_by_part(
    &particles, &[1.0, 0.0, 0.0], |particle| [particle.mode_shapes[0]]);
  let near_state = separated_state(&near, &particles, &part).unwrap();
  let far_state = separated_state(&far, &particles, &part).unwrap();
  assert_vectors_close(
    &far_state.angular_velocity,
    &near_state.angular_velocity,
    1.0e-14,
    "omega");
  assert_vectors_close(
    &far_state.generalized_velocity,
    &near_state.generalized_velocity,
    1.0e-14,
    "eta'");
  assert_vectors_close(
    &far_state.quaternion, &near_state.quaternion, 1.0e-13, "attitude");
  assert_vectors_close(
    &subtract(&far_state.position, &far.position),
    &subtract(&near_state.position, &near.position),
    2.0e-9,
    "position of the part");
}

#[test]
fn separation_rejects_lists_that_do_not_match()
{
  let mut lcg = Lcg(105);
  let particles: Vec<MassParticle<f64, 1>> = lcg.particles(6);
  let parent: FlexibleState<f64, 1> = lcg.state(0.1);
  let shapes = |particle: &MassParticle<f64, 1>| particle.mode_shapes;
  let part = seen_by_part(&particles, &[0.0; 3], shapes);
  let refusal = |parent, before: &[_], after: &[MassParticle<f64, 1>]| {
    separated_state(parent, before, after).unwrap_err()
  };
  assert_eq!(
    refusal(&parent, &particles, &part[1..]),
    FlexibleBodyError::ParticleCountMismatch);
  assert_eq!(
    refusal(&parent, &[], &[]), FlexibleBodyError::ParticleCountMismatch);

  let mut heavier = part.clone();
  heavier[2].mass *= 1.01;
  assert_eq!(
    refusal(&parent, &particles, &heavier),
    FlexibleBodyError::ParticleMassMismatch);

  // A shape that is a rotation about the z axis.
  let turning = seen_by_part(&particles, &[0.0; 3], |particle| {
    [cross(&[0.0, 0.0, 1.0], &particle.position)]
  });
  assert_eq!(
    refusal(&parent, &particles, &turning),
    FlexibleBodyError::SingularMassMatrix);

  let mut broken = parent;
  broken.angular_velocity[1] = f64::NAN;
  assert_eq!(
    refusal(&broken, &particles, &part), FlexibleBodyError::NonFiniteInput);
  // The position only shifts the answer, so nothing else would notice this one.
  let mut broken = parent;
  broken.position[0] = f64::INFINITY;
  assert_eq!(
    refusal(&broken, &particles, &part), FlexibleBodyError::NonFiniteInput);

  // Particles that did not come from their constructor. A mass that is not a
  // number differs from itself and must not be taken for a mismatch.
  let altered = |change: fn(&mut MassParticle<f64, 1>)| {
    let mut list = particles.clone();
    change(&mut list[3]);
    list
  };
  let nan_shape = altered(|particle| particle.mode_shapes[0][1] = f64::NAN);
  let infinite = altered(|particle| particle.position[2] = f64::INFINITY);
  let nan_mass = altered(|particle| particle.mass = f64::NAN);
  let negative = altered(|particle| particle.mass = -1.0);
  for (before, after, error) in [
    (&nan_shape, &part, FlexibleBodyError::NonFiniteInput),
    (&particles, &infinite, FlexibleBodyError::NonFiniteInput),
    (&nan_mass, &nan_mass, FlexibleBodyError::NonFiniteInput),
    (&negative, &negative, FlexibleBodyError::NegativeMass),
    (&negative, &particles, FlexibleBodyError::NegativeMass),
  ]
  {
    assert_eq!(refusal(&parent, before, after), error);
  }
  let weightless: Vec<_> = particles.iter()
    .map(|particle| MassParticle { mass: 0.0, ..*particle }).collect();
  assert_eq!(
    refusal(&parent, &weightless, &weightless),
    FlexibleBodyError::SingularMassMatrix);
}

// ---------------------------------------------------------------------------
// 11. Refusals, precision and size
// ---------------------------------------------------------------------------

/// The three modelling errors of §8 and a NaN give `None`, not a number.
#[test]
fn singular_mass_matrix_gives_nothing()
{
  let mut lcg = Lcg(111);
  let particles: Vec<MassParticle<f64, 2>> = lcg.particles(6);
  let state: FlexibleState<f64, 2> = lcg.state(0.5);
  let undeformed = FlexibleState
  {
    generalized_displacement: [0.0; 2],
    ..state
  };
  let load = GeneralizedForce { force: [1.0; 3], ..GeneralizedForce::zero() };
  let solve = |particles: &[MassParticle<f64, 2>], state| accelerations(
    &ShapeIntegrals::from_particles(particles), state, &load);
  assert!(solve(&particles, &state).is_some());
  let with_shapes = |
    shapes: &dyn Fn(&MassParticle<f64, 2>) -> [Vector3<f64>; 2]| {
    let changed: Vec<_> = particles.iter().map(|particle| MassParticle
    {
      mode_shapes: shapes(particle),
      ..*particle
    }).collect();
    solve(&changed, &undeformed)
  };

  // A translation, a rotation, and a rotation plus a translation.
  let axis = [0.6, 0.0, 0.8];
  assert_eq!(with_shapes(&|p| [p.mode_shapes[0], axis]), None);
  assert_eq!(
    with_shapes(&|p| [p.mode_shapes[0], cross(&axis, &p.position)]), None);
  assert_eq!(
    with_shapes(&|p| {
      [add(&axis, &cross(&axis, &p.position)), p.mode_shapes[1]]
    }),
    None);
  // The same shape twice, and a coordinate that moves nothing.
  assert_eq!(
    with_shapes(&|p| [p.mode_shapes[0], scale(&p.mode_shapes[0], -3.0)]),
    None);
  assert_eq!(with_shapes(&|p| [p.mode_shapes[0], [0.0; 3]]), None);
  // No mass, and all mass on a line through no particular point.
  assert_eq!(solve(&[], &state), None);
  let on_a_line: Vec<_> = particles.iter().enumerate()
    .map(|(k, particle)| MassParticle
    {
      position: add_scaled(&[0.3, 0.2, -0.1], k as f64, &axis),
      mode_shapes: [axis, scale(&axis, (k * k) as f64)],
      ..*particle
    }).collect();
  assert_eq!(solve(&on_a_line, &undeformed), None);

  // One shape close to a translation is accepted down to the limit (29), about
  // 2e-7 of an angle, and the answer is still a number.
  let nearly = |tilt: f64| with_shapes(&|p| {
    [p.mode_shapes[0], add_scaled(&axis, tilt, &p.mode_shapes[1])]
  });
  assert!(nearly(1.0e-5).unwrap().is_finite());
  assert_eq!(nearly(1.0e-9), None);
}

/// Fewer coordinates of particles than unknowns: always singular, with a null
/// motion that takes part in every unknown. The last pivot is then rounding
/// amplified by all the others and passes (29) once in a few dozen times, so it
/// takes the look at the answer, (29a), to refuse these.
#[test]
fn too_few_particles_give_nothing()
{
  let mut lcg = Lcg(114);
  for _ in 0..2000
  {
    // 9 coordinates for 10 unknowns.
    let integrals = ShapeIntegrals::from_particles(&lcg.particles::<4>(3));
    let state: FlexibleState<f64, 4> = lcg.state(1.0);
    let load = GeneralizedForce
    {
      force: lcg.vector(1.0),
      torque: lcg.vector(1.0),
      generalized: lcg.array(1.0),
    };
    assert_eq!(accelerations(&integrals, &state, &load), None);
    // 12 coordinates for 14 unknowns.
    let integrals = ShapeIntegrals::from_particles(&lcg.particles::<8>(4));
    let state: FlexibleState<f64, 8> = lcg.state(1.0);
    let load = GeneralizedForce
    {
      force: lcg.vector(1.0),
      torque: lcg.vector(1.0),
      generalized: lcg.array(1.0),
    };
    assert_eq!(accelerations(&integrals, &state, &load), None);
  }
}

/// All mass on a line through O: a turn about the line moves nothing, and no
/// other component takes part in it. Near the plane `z = 0` the last pivot is
/// rounding amplified by the others and can pass (29), so (29a) has to look at
/// the rotation as well. The second vehicle has all its mass at O and is
/// carried onto the line by its shape, so its inertia is all in the terms with
/// `eta`.
#[test]
fn mass_on_a_line_through_the_origin_gives_nothing()
{
  use super::equations_of_motion::MassMatrixFactorization;
  let mut lcg = Lcg(118);
  let mut past_the_pivots = [0; 2];
  for _ in 0..2000
  {
    let mut axis = lcg.vector(1.0);
    axis[2] *= 0.05;
    let masses: [f64; 5] = core::array::from_fn(|_| lcg.between(0.5, 3.0));
    let load = GeneralizedForce
    {
      force: lcg.vector(1.0),
      torque: lcg.vector(1.0),
      generalized: lcg.array(1.0),
    };
    let on_the_line = |k: usize| MassParticle::<f64, 1>
    {
      mass: masses[k],
      position: scale(&axis, k as f64 - 1.5),
      mode_shapes: [scale(&axis, (k * k) as f64)],
    };
    let carried_there = |k: usize| MassParticle::<f64, 1>
    {
      mass: masses[k],
      position: [0.0; 3],
      mode_shapes: [scale(&axis, (k as f64 - 1.5) / 0.7)],
    };
    let vehicles: [([MassParticle<f64, 1>; 5], f64); 2] = [
      (core::array::from_fn(on_the_line), 0.0),
      (core::array::from_fn(carried_there), 0.7),
    ];
    for (index, (particles, amplitude)) in vehicles.iter().enumerate()
    {
      let integrals = ShapeIntegrals::from_particles(particles);
      let mut state = FlexibleState::rigid(
        [0.0; 3], [0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.0; 3]);
      state.generalized_displacement = [*amplitude];
      past_the_pivots[index] += usize::from(MassMatrixFactorization::factorize(
        &integrals, &integrals.at(&[*amplitude])).is_some());
      assert_eq!(accelerations(&integrals, &state, &load), None);
    }
  }
  assert!(
    past_the_pivots.iter().all(|&count| count > 0),
    "(29a) had nothing to do: {past_the_pivots:?}");
}

/// A ring whose own shape has drawn it onto the axis: the inertia about the
/// axis was there, and at this amplitude its terms cancel down to rounding. The
/// rounding is measured by the terms, not by what is left of them.
#[test]
fn ring_drawn_onto_its_axis_gives_nothing()
{
  let mut lcg = Lcg(119);
  let mut more_than_zero = 0;
  for _ in 0..200
  {
    let particles: Vec<MassParticle<f64, 1>> = (0..6).map(|k| {
      let from_axis = [0.0, lcg.between(-1.0, 1.0), lcg.between(-1.0, 1.0)];
      MassParticle
      {
        mass: lcg.between(0.5, 3.0),
        position: add(&[k as f64 - 2.0, 0.0, 0.0], &from_axis),
        mode_shapes: [scale(&from_axis, -1.0 / 0.7)],
      }
    }).collect();
    let integrals = ShapeIntegrals::from_particles(&particles);
    let mut state = FlexibleState::rigid(
      [0.0; 3], [0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.0; 3]);
    let mut load = GeneralizedForce::zero();
    load.torque = [1.0; 3];
    assert!(accelerations(&integrals, &state, &load).is_some());
    state.generalized_displacement = [0.7];
    let left = integrals.at(&state.generalized_displacement).inertia[0][0];
    assert!(left.abs() < 1.0e-14, "{left}");
    more_than_zero += usize::from(left > 0.0);
    assert_eq!(accelerations(&integrals, &state, &load), None);
  }
  assert!(more_than_zero > 0, "every sum was zero or less, no test at all");
}

/// Two shapes that differ by little more than a translation. The pivot of the
/// second one is small but sound, that of the translation is rounding amplified
/// by it. In the null motion the two shapes carry nearly all of the energy that
/// its components would have one by one.
#[test]
fn translation_hidden_between_two_shapes_gives_nothing()
{
  use super::equations_of_motion::MassMatrixFactorization;
  let mut lcg = Lcg(121);
  let mut past_the_pivots = 0;
  for _ in 0..2000
  {
    let direction = lcg.vector(1.0);
    let distance = 10.0_f64.powf(lcg.between(-6.0, 0.0));
    let particles: Vec<MassParticle<f64, 2>> = (0..6).map(|_| {
      let shape = lcg.vector(1.0);
      MassParticle
      {
        mass: lcg.between(0.5, 3.0),
        position: lcg.vector(1.0),
        mode_shapes: [shape, add_scaled(&shape, distance, &direction)],
      }
    }).collect();
    let integrals = ShapeIntegrals::from_particles(&particles);
    let state = FlexibleState::rigid(
      [0.0; 3], [0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.0; 3]);
    let load = GeneralizedForce
    {
      force: lcg.vector(1.0),
      torque: lcg.vector(1.0),
      generalized: lcg.array(1.0),
    };
    past_the_pivots += usize::from(MassMatrixFactorization::factorize(
      &integrals, &integrals.at(&[0.0; 2])).is_some());
    assert_eq!(accelerations(&integrals, &state, &load), None);
  }
  assert!(past_the_pivots > 0, "(29a) had nothing to do");
}

/// `factorize` itself refuses a shape that is a translation, whichever sign
/// rounding gives the pivot that should be zero.
#[test]
fn factorization_refuses_a_shape_that_is_a_translation()
{
  use super::equations_of_motion::MassMatrixFactorization;
  let mut lcg = Lcg(117);
  for _ in 0..200
  {
    let mut particles: Vec<MassParticle<f64, 2>> = lcg.particles(6);
    for particle in &mut particles
    {
      particle.mode_shapes[1] = [0.6, 0.0, 0.8];
    }
    let integrals = ShapeIntegrals::from_particles(&particles);
    assert!(MassMatrixFactorization::factorize(
      &integrals, &integrals.at(&[0.0; 2])).is_none());
  }
}

#[test]
fn input_that_is_not_finite_gives_nothing()
{
  let mut lcg = Lcg(112);
  let integrals = ShapeIntegrals::from_particles(&lcg.particles::<2>(6));
  let state: FlexibleState<f64, 2> = lcg.state(0.5);
  let load = GeneralizedForce::zero();
  for bad in [f64::NAN, f64::INFINITY]
  {
    let mut broken = state;
    broken.angular_velocity[2] = bad;
    assert_eq!(accelerations(&integrals, &broken, &load), None);
    let mut broken = state;
    broken.generalized_displacement[1] = bad;
    assert_eq!(accelerations(&integrals, &broken, &load), None);
    let mut broken = state;
    broken.generalized_velocity[0] = bad;
    assert_eq!(accelerations(&integrals, &broken, &load), None);
    let mut broken = load;
    broken.torque[0] = bad;
    assert_eq!(accelerations(&integrals, &state, &broken), None);
    let mut broken = integrals;
    broken.modal_mass[1][1] = bad;
    assert_eq!(accelerations(&broken, &state, &load), None);
    let mut broken = integrals;
    broken.inertia[2][2] = bad;
    assert_eq!(accelerations(&broken, &state, &load), None);

    // The acceleration does not depend on the attitude, so the step itself has
    // to notice, and must not turn a broken attitude into the identity.
    let mut broken = state;
    broken.quaternion[3] = bad;
    let motion = |_: f64, y: &FlexibleState<f64, 2>| {
      accelerations(&integrals, y, &load)
    };
    assert!(runge_kutta_4_step(&motion, 0.0, &state, 1.0e-3).is_some());
    assert_eq!(runge_kutta_4_step(&motion, 0.0, &broken, 1.0e-3), None);
    assert_eq!(runge_kutta_4_step(&motion, 0.0, &state, bad), None);
  }
  // A stage that fails makes the step fail.
  let fails_later = |t: f64, y: &FlexibleState<f64, 2>| {
    if t > 0.0 { None } else { accelerations(&integrals, y, &load) }
  };
  assert_eq!(runge_kutta_4_step(&fails_later, 0.0, &state, 1.0e-3), None);
}

/// RK4 leaves the unit sphere by `O(h^5)` a step, and each step returns to it.
#[test]
fn step_ends_with_a_unit_quaternion()
{
  let mut lcg = Lcg(116);
  let integrals = ShapeIntegrals::from_particles(&lcg.particles::<2>(6));
  let mut state: FlexibleState<f64, 2> = lcg.state(1.0);
  state.quaternion = state.quaternion.map(|component| 1.001 * component);
  let next = runge_kutta_4_step(
    &|_: f64, y: &FlexibleState<f64, 2>| {
      accelerations(&integrals, y, &GeneralizedForce::zero())
    },
    0.0,
    &state,
    0.05).unwrap();
  let square: f64 = next.quaternion.iter().map(|x| x * x).sum();
  assert_close(square, 1.0, 1.0e-15, "|q|^2");
}

#[test]
fn state_with_one_bad_component_is_not_finite()
{
  let state: FlexibleState<f64, 2> = Lcg(115).state(1.0);
  assert!(state.is_finite());
  let changes: [fn(&mut FlexibleState<f64, 2>); 6] = [
    |y| y.position[2] = f64::NAN,
    |y| y.velocity[0] = f64::INFINITY,
    |y| y.quaternion[1] = f64::NAN,
    |y| y.angular_velocity[2] = f64::NEG_INFINITY,
    |y| y.generalized_displacement[1] = f64::NAN,
    |y| y.generalized_velocity[0] = f64::INFINITY,
  ];
  for (index, change) in changes.iter().enumerate()
  {
    let mut broken = state;
    change(&mut broken);
    assert!(!broken.is_finite(), "field {index}");
  }
}

#[test]
fn constructors_reject_input_outside_its_domain()
{
  use FlexibleBodyError::*;
  let point = BodyPoint { position: [0.0; 3], mode_shapes: [[1.0; 3]] };
  let nan = f64::NAN;
  assert_eq!(
    BodyPoint::new([0.0, nan, 0.0], [[0.0; 3]]).unwrap_err(), NonFiniteInput);
  assert_eq!(
    BodyPoint::new([0.0; 3], [[0.0, f64::INFINITY, 0.0]]).unwrap_err(),
    NonFiniteInput);
  assert_eq!(MassParticle::new(-1.0, &point).unwrap_err(), NegativeMass);
  assert_eq!(MassParticle::new(nan, &point).unwrap_err(), NonFiniteInput);
  assert!(MassParticle::new(0.0, &point).is_ok());

  let section = BeamSection::<f64, 2>::undeformed(1.0);
  assert_eq!(
    section.ring_of_particles::<2>(1.0, 1.0).unwrap_err(),
    TooFewRingParticles);
  assert_eq!(
    section.ring_of_particles::<3>(1.0, -1.0).unwrap_err(),
    NegativeRadiusOfGyration);
  assert_eq!(
    section.ring_of_particles::<3>(1.0, nan).unwrap_err(), NonFiniteInput);
  assert_eq!(
    section.ring_of_particles::<3>(-1.0, 1.0).unwrap_err(), NegativeMass);
  assert_eq!(section.slosh_point(0, 2).unwrap_err(), CoordinateOutOfRange);
  assert_eq!(section.slosh_point(1, 1).unwrap_err(), RepeatedCoordinate);

  let k = [[2.0, 1.0], [1.0, 3.0]];
  let zero = [[0.0; 2]; 2];
  assert!(StructuralModel::new(k, zero).is_ok());
  assert_eq!(
    StructuralModel::new([[2.0, 1.0], [1.1, 3.0]], zero).unwrap_err(),
    AsymmetricMatrix);
  // Room for rounding, and for nothing else.
  let nearly = |gap: f64| {
    StructuralModel::new([[2.0, 1.0], [1.0 + gap, 3.0]], zero)
  };
  assert!(nearly(1.0e-15).is_ok());
  assert_eq!(nearly(1.0e-12).unwrap_err(), AsymmetricMatrix);
  assert_eq!(
    StructuralModel::new(k, [[0.1, 0.05], [-0.05, 0.1]]).unwrap_err(),
    AsymmetricMatrix);
  assert_eq!(
    StructuralModel::new(k, [[0.1, 0.0], [0.0, -0.1]]).unwrap_err(),
    NegativeDamping);
  assert_eq!(
    StructuralModel::new([[nan, 0.0], [0.0, 1.0]], zero).unwrap_err(),
    NonFiniteInput);
  assert_eq!(
    StructuralModel::from_modes(&[-1.0], &[1.0], &[0.0]).unwrap_err(),
    NegativeMass);
  assert_eq!(
    StructuralModel::from_modes(&[1.0], &[-1.0], &[0.0]).unwrap_err(),
    NegativeFrequency);
  assert_eq!(
    StructuralModel::from_modes(&[1.0], &[1.0], &[-0.1]).unwrap_err(),
    NegativeDamping);
  assert_eq!(
    StructuralModel::from_modes(&[1.0], &[nan], &[0.1]).unwrap_err(),
    NonFiniteInput);

  let spring = SloshSpring::<f64, 2>::new;
  assert!(spring(1, 1.0, 0.5, 0.01).is_ok());
  assert_eq!(spring(2, 1.0, 0.5, 0.01).unwrap_err(), CoordinateOutOfRange);
  assert_eq!(spring(1, -1.0, 0.5, 0.01).unwrap_err(), NegativeMass);
  assert_eq!(
    spring(1, 1.0, -0.5, 0.01).unwrap_err(), NegativeReciprocalPendulumLength);
  assert_eq!(spring(1, 1.0, 0.5, -0.01).unwrap_err(), NegativeDamping);
  assert_eq!(spring(1, 1.0, nan, 0.01).unwrap_err(), NonFiniteInput);

  let flow = InternalFlow::<f64>::zero();
  assert_eq!(flow.add_exhaust(-1.0, &[0.0; 3]).unwrap_err(), NegativeMassFlow);
  assert_eq!(flow.add_exhaust(1.0, &[nan; 3]).unwrap_err(), NonFiniteInput);
  assert_eq!(
    FeedLineSegment::new(-1.0, point, point).unwrap_err(), NegativeMassFlow);
  assert_eq!(
    FeedLineSegment::new(nan, point, point).unwrap_err(), NonFiniteInput);
}

/// Nothing presses the liquid on the bottom of its tank when the vehicle falls
/// or decelerates.
#[test]
fn slosh_spring_goes_slack_without_axial_acceleration()
{
  let spring = SloshSpring::<f64, 1>::new(0, 40.0, 0.5, 0.02).unwrap();
  let mut state = FlexibleState::<f64, 1>::rigid(
    [0.0; 3], [0.0; 3], [1.0, 0.0, 0.0, 0.0], [0.0; 3]);
  state.generalized_displacement = [0.3];
  state.generalized_velocity = [0.7];
  for a in [0.0, -5.0]
  {
    assert_eq!(spring.frequency(a), 0.0);
    assert_eq!(spring.generalized_force(&state, a).generalized, [0.0]);
    assert_eq!(spring.potential_energy(&state, a), 0.0);
  }
  // An acceleration that is not a number is not taken for zero.
  assert!(spring.frequency(f64::NAN).is_nan());
  assert!(
    spring.generalized_force(&state, f64::NAN).generalized[0].is_nan());
  // -m Lambda a eta - 2 zeta m sqrt(Lambda a) eta' with Lambda a = 4.
  let force = spring.generalized_force(&state, 8.0);
  assert_close(
    force.generalized[0],
    -40.0 * 4.0 * 0.3 - 2.0 * 0.02 * 40.0 * 2.0 * 0.7,
    1.0e-13,
    "slosh force");
  assert_close(
    spring.potential_energy(&state, 8.0), 0.5 * 40.0 * 4.0 * 0.09, 1.0e-13,
    "slosh energy");
}

/// Single precision: the accelerations agree with double precision, and free
/// motion keeps its momentum, to what 24 bits allow.
#[test]
fn single_precision_keeps_its_digits()
{
  let mut lcg = Lcg(113);
  let particles: Vec<MassParticle<f64, 2>> = lcg.particles(8);
  let state: FlexibleState<f64, 2> = lcg.state(0.8);
  let single = |x: f64| x as f32;
  let particles_f32: Vec<MassParticle<f32, 2>> = particles.iter()
    .map(|particle| MassParticle
    {
      mass: single(particle.mass),
      position: particle.position.map(single),
      mode_shapes: particle.mode_shapes.map(|shape| shape.map(single)),
    }).collect();
  let state_f32 = FlexibleState
  {
    position: state.position.map(single),
    velocity: state.velocity.map(single),
    quaternion: state.quaternion.map(single),
    angular_velocity: state.angular_velocity.map(single),
    generalized_displacement: state.generalized_displacement.map(single),
    generalized_velocity: state.generalized_velocity.map(single),
  };
  let integrals = ShapeIntegrals::from_particles(&particles);
  let integrals_f32 = ShapeIntegrals::from_particles(&particles_f32);
  let zero = GeneralizedForce::zero();
  let a = accelerations(&integrals, &state, &zero).unwrap();
  let b = accelerations(
    &integrals_f32, &state_f32, &GeneralizedForce::zero()).unwrap();
  let double = |x: f32| x as f64;
  assert_vectors_close(&b.linear.map(double), &a.linear, 1.0e-5, "a_O");
  assert_vectors_close(&b.angular.map(double), &a.angular, 1.0e-5, "omega'");
  assert_vectors_close(
    &b.generalized.map(double), &a.generalized, 1.0e-5, "eta''");

  let mut moved = state_f32;
  for _ in 0..200
  {
    moved = runge_kutta_4_step(
      &|_: f32, y: &FlexibleState<f32, 2>| {
        accelerations(&integrals_f32, y, &GeneralizedForce::zero())
      },
      0.0,
      &moved,
      0.01).unwrap();
  }
  let before = linear_momentum(&integrals_f32, &state_f32).map(double);
  let after = linear_momentum(&integrals_f32, &moved).map(double);
  assert!(relative_difference(&after, &before) < 1.0e-5);
}

/// Mass a centimetre off the axis and up to 60 m along it, in single precision:
/// the inertia about the axis is formed from the small distances alone. As
/// `m |p|^2 - m x^2` it would be wrong by several percent. The same for the
/// exhaust.
#[test]
fn slender_vehicle_keeps_its_roll_inertia_in_single_precision()
{
  let mut integrals = ShapeIntegrals::<f32, 1>::zero();
  let mut flow = InternalFlow::<f32>::zero();
  let mut expected = 0.0;
  for k in 0..20
  {
    let mass = 1.0 + 0.1 * k as f32;
    let position = [-60.3 + 6.37 * k as f32, 0.0123, -0.0071];
    integrals.add_particle(
      &MassParticle { mass, position, mode_shapes: [[0.0; 3]] });
    flow = flow.add_exhaust(mass, &position).unwrap();
    let [_, y, z] = position.map(|component| component as f64);
    expected += mass as f64 * (y * y + z * z);
  }
  let tolerance = 1.0e-6 * expected;
  assert_close(integrals.inertia[0][0] as f64, expected, tolerance, "J_xx");
  assert_close(
    flow.inertia_rate[0][0] as f64, expected, tolerance, "exit inertia");
}

/// A vehicle the size of a large two-stage launcher: a stiff tube with one
/// bending mode in each plane, and two slosh masses, one of them small. Free
/// motion with the slosh springs at a constant axial acceleration keeps
/// momentum, angular momentum and energy. The numbers are round and describe no
/// real vehicle; what matters is the spread of sizes in the mass matrix.
#[test]
fn full_size_vehicle_conserves_what_it_should()
{
  const N: usize = 6;
  let length = 120.0;
  let mut integrals = ShapeIntegrals::<f64, N>::zero();
  let mut modal = [0.0; N];
  for (xi, weight) in gauss_legendre(16)
  {
    // A parabola that moves no net mass of a uniform tube, one at the ends.
    let shape = 1.5 * xi * xi - 0.5;
    let slope = 6.0 * xi / length;
    let mut section = BeamSection::undeformed(0.5 * length * xi);
    section.lateral_y[0] = shape;
    section.slope_y[0] = slope;
    section.lateral_z[1] = shape;
    section.slope_z[1] = slope;
    // The metal is a thin wall, the liquid sits on the axis.
    for particle in section.ring_of_particles::<4>(
      0.5 * weight * 3.0e5, 4.5 / 2.0_f64.sqrt()).unwrap()
    {
      integrals.add_particle(&particle);
    }
    integrals.add_particle(
      &MassParticle::new(0.5 * weight * 4.0e6, &section.point(0.0, 0.0))
        .unwrap());
  }
  for i in 0..2
  {
    modal[i] = integrals.modal_mass[i][i];
  }
  let slosh = [(-40.0, 2.0e5, 2, 3), (45.0, 800.0, 4, 5)];
  for (station, mass, y, z) in slosh
  {
    let xi = 2.0 * station / length;
    let mut section = BeamSection::undeformed(station);
    let shape = 1.5 * xi * xi - 0.5;
    section.lateral_y[0] = shape;
    section.lateral_z[1] = shape;
    integrals.add_particle(
      &MassParticle::new(mass, &section.slosh_point(y, z).unwrap()).unwrap());
  }
  let one_hertz = 2.0 * core::f64::consts::PI;
  let structure = StructuralModel::from_modes(
    &modal, &[one_hertz, one_hertz, 0.0, 0.0, 0.0, 0.0], &[0.0; N]).unwrap();
  // Pendulums 2.5 m long.
  let springs = slosh.map(|(_, mass, y, z)| [y, z].map(|coordinate| {
    SloshSpring::<f64, N>::new(coordinate, mass, 0.4, 0.0).unwrap()
  }));
  let axial = 15.0;

  let start = FlexibleState::<f64, N>
  {
    position: [6.4e6, 1.0e5, -2.0e4],
    velocity: [1.0e3, 2.5e3, -40.0],
    quaternion: [0.5, -0.5, 0.5, 0.5],
    angular_velocity: [0.02, -0.03, 0.05],
    generalized_displacement: [0.2, -0.1, 0.3, 0.2, -0.4, 0.1],
    generalized_velocity: [0.5, 1.0, -0.2, 0.1, 0.3, 0.6],
  };
  let load = |y: &FlexibleState<f64, N>| {
    springs.iter().flatten().fold(
      structure.generalized_force(y),
      |sum, spring| sum.add(&spring.generalized_force(y, axial)))
  };
  let end = propagate(
    &|_, y| accelerations(&integrals, y, &load(y)), &start, 20.0, 4000);

  // Energy of the motion about the centre of mass. The translation has a
  // million times more and would hide it.
  let momentum = linear_momentum(&integrals, &start);
  let internal = |y: &FlexibleState<f64, N>| {
    let p = linear_momentum(&integrals, y);
    kinetic_energy(&integrals, y) - 0.5 * dot(&p, &p) / integrals.mass
      + structure.strain_energy(y)
      + springs.iter().flatten()
        .map(|spring| spring.potential_energy(y, axial)).sum::<f64>()
  };
  assert!(relative_difference(
    &linear_momentum(&integrals, &end), &momentum) < 1.0e-13);
  assert!(relative_difference(
    &angular_momentum(&integrals, &end),
    &angular_momentum(&integrals, &start)) < 1.0e-12);
  let drift = internal(&end) / internal(&start) - 1.0;
  assert!(drift.abs() < 1.0e-7, "the energy drifts by {drift:e}");
}
