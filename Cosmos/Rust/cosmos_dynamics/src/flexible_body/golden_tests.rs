//! Cross-language golden vectors (story 16). The C++ twin emits
//! `golden/flexible_body_*.tsv` through `tools/emit_flexible_body_golden.cpp`;
//! these tests recompute every result from the inputs in the same table.
//!
//! The C++ side is the emitter. Never regenerate a table to make a comparison
//! pass: a disagreement is a finding.
//!
//! The twins were written from the note independently and add their terms in
//! different orders, so they agree to rounding, not to the bit. The tolerances
//! are relative to the largest entry of each physical quantity: 1e-15 where one
//! value is one or two operations, 1e-14 for sums over particles, and 1e-12
//! behind a solution of the mass matrix, whose condition number magnifies
//! rounding.

use super::*;
use cosmos_numerical::linear_algebra::fixed_size::{Matrix3, Vector3};

const SECTIONS: &str =
  include_str!("../../../golden/flexible_body_sections.tsv");
const INTEGRALS: &str =
  include_str!("../../../golden/flexible_body_integrals.tsv");
const LOADS: &str = include_str!("../../../golden/flexible_body_loads.tsv");
const ACCELERATIONS: &str =
  include_str!("../../../golden/flexible_body_accelerations.tsv");
const TRAJECTORY: &str =
  include_str!("../../../golden/flexible_body_trajectory.tsv");
const SEPARATION: &str =
  include_str!("../../../golden/flexible_body_separation.tsv");

/// One case of a table: its rows in the order they were written.
struct Case
{
  rows: Vec<(String, Vec<f64>)>,
}

impl Case
{
  /// The one row with this name.
  fn row(&self, name: &str) -> &[f64]
  {
    let found = self.all(name);
    assert_eq!(found.len(), 1, "{name}");
    found[0]
  }

  fn all(&self, name: &str) -> Vec<&[f64]>
  {
    self.rows.iter()
      .filter(|(row_name, _)| row_name == name)
      .map(|(_, values)| values.as_slice())
      .collect()
  }

  fn particles<const N: usize>(&self, name: &str)
    -> Vec<MassParticle<f64, N>>
  {
    self.all(name).iter().map(|values| particle(values)).collect()
  }
}

fn read(table: &str) -> Vec<Case>
{
  let mut lines = table.lines();
  assert!(lines.next().unwrap().starts_with("# source: "));
  assert_eq!(lines.next().unwrap(), "case\tname\tvalues");
  let mut cases: Vec<Case> = Vec::new();
  for line in lines
  {
    let mut columns = line.split('\t');
    let index: usize = columns.next().unwrap().parse().unwrap();
    let name = columns.next().unwrap().to_string();
    let values = columns.next().unwrap().split(' ')
      .map(|value| value.parse().unwrap())
      .collect();
    if index == cases.len()
    {
      cases.push(Case { rows: Vec::new() });
    }
    assert_eq!(index + 1, cases.len(), "{line}");
    cases[index].rows.push((name, values));
  }
  cases
}

fn vector(values: &[f64]) -> Vector3<f64>
{
  assert_eq!(values.len(), 3);
  core::array::from_fn(|i| values[i])
}

fn numbers<const N: usize>(values: &[f64]) -> [f64; N]
{
  values.try_into().unwrap()
}

fn square<const N: usize>(values: &[f64]) -> [[f64; N]; N]
{
  assert_eq!(values.len(), N * N);
  core::array::from_fn(|i| core::array::from_fn(|j| values[N * i + j]))
}

fn point<const N: usize>(values: &[f64]) -> BodyPoint<f64, N>
{
  assert_eq!(values.len(), 3 * (N + 1));
  BodyPoint
  {
    position: vector(&values[0..3]),
    mode_shapes: core::array::from_fn(|i|
      vector(&values[3 * (i + 1)..3 * (i + 2)])),
  }
}

fn particle<const N: usize>(values: &[f64]) -> MassParticle<f64, N>
{
  MassParticle::new(values[0], &point(&values[1..])).unwrap()
}

fn state<const N: usize>(values: &[f64]) -> FlexibleState<f64, N>
{
  assert_eq!(values.len(), 13 + 2 * N);
  FlexibleState
  {
    position: vector(&values[0..3]),
    velocity: vector(&values[3..6]),
    quaternion: core::array::from_fn(|i| values[6 + i]),
    angular_velocity: vector(&values[10..13]),
    generalized_displacement: core::array::from_fn(|i| values[13 + i]),
    generalized_velocity: core::array::from_fn(|i| values[13 + N + i]),
  }
}

fn load<const N: usize>(values: &[f64]) -> GeneralizedForce<f64, N>
{
  assert_eq!(values.len(), 6 + N);
  GeneralizedForce
  {
    force: vector(&values[0..3]),
    torque: vector(&values[3..6]),
    generalized: core::array::from_fn(|i| values[6 + i]),
  }
}

fn point_values<const N: usize>(point: &BodyPoint<f64, N>) -> Vec<f64>
{
  let mut values = point.position.to_vec();
  values.extend(point.mode_shapes.iter().flatten());
  values
}

fn particle_values<const N: usize>(particle: &MassParticle<f64, N>) -> Vec<f64>
{
  let mut values = vec![particle.mass];
  values.extend(point_values(&particle.point()));
  values
}

fn matrix_values(matrix: &Matrix3<f64>) -> Vec<f64>
{
  matrix.iter().flatten().copied().collect()
}

fn state_values<const N: usize>(state: &FlexibleState<f64, N>) -> Vec<f64>
{
  let mut values = state.position.to_vec();
  values.extend(state.velocity);
  values.extend(state.quaternion);
  values.extend(state.angular_velocity);
  values.extend(state.generalized_displacement);
  values.extend(state.generalized_velocity);
  values
}

fn load_values<const N: usize>(load: &GeneralizedForce<f64, N>) -> Vec<f64>
{
  let mut values = load.force.to_vec();
  values.extend(load.torque);
  values.extend(load.generalized);
  values
}

/// The largest difference between two lists, as a fraction of the largest entry
/// of the expected one. Infinite if the expected one is zero and the other not.
fn difference(actual: &[f64], expected: &[f64]) -> f64
{
  let size = expected.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
  let largest = actual.iter().zip(expected)
    .fold(0.0_f64, |m, (a, e)| m.max((a - e).abs()));
  assert!(largest.is_finite());
  if largest == 0.0 { 0.0 } else { largest / size }
}

/// Where one row changes from one physical quantity to the next. Each quantity
/// is compared on its own scale: next to a position of 6.6e6 m an error in an
/// angular velocity would not be seen.
fn quantities(name: &str, length: usize) -> Vec<usize>
{
  let coordinates = |fixed: usize| (length - fixed) / 2;
  match name
  {
    "state" | "part_state" | "derivative" =>
      vec![0, 3, 6, 10, 13, 13 + coordinates(13), length],
    "acceleration" => vec![0, 3, 6, length],
    _ if name == "inertial_force" || name.ends_with("_load") =>
      vec![0, 3, 6, length],
    "internal_flow" => vec![0, 1, 4, length],
    _ if name.ends_with("energy") => (0..=length).collect(),
    _ => vec![0, length],
  }
}

/// Collects the worst difference of a table.
struct Comparison
{
  worst: f64,
  place: String,
  rows: usize,
}

impl Comparison
{
  fn new() -> Self
  {
    Self { worst: 0.0, place: String::new(), rows: 0 }
  }

  fn check(&mut self, name: &str, actual: &[f64], expected: &[f64])
  {
    self.rows += 1;
    assert_eq!(actual.len(), expected.len());
    for ends in quantities(name, expected.len()).windows(2)
    {
      let range = ends[0]..ends[1];
      let found = difference(&actual[range.clone()], &expected[range]);
      if found > self.worst
      {
        self.worst = found;
        self.place = format!("{name}[{}..{}]", ends[0], ends[1]);
      }
    }
  }

  fn finish(&self, table: &str, tolerance: f64)
  {
    println!(
      "{table}: {} rows, worst relative difference {:.2e} in {}",
      self.rows, self.worst, self.place);
    assert!(
      self.worst <= tolerance,
      "{table}: {:.3e} > {tolerance:.0e} in {}", self.worst, self.place);
  }
}

#[test]
fn sections_agree_with_the_cpp_twin()
{
  const N: usize = 4;
  let mut comparison = Comparison::new();
  for case in read(SECTIONS)
  {
    let values = case.row("section");
    let shapes = |start: usize| numbers::<N>(&values[start..start + N]);
    let section = BeamSection
    {
      station: values[0],
      axial: shapes(1),
      lateral_y: shapes(1 + N),
      lateral_z: shapes(1 + 2 * N),
      slope_y: shapes(1 + 3 * N),
      slope_z: shapes(1 + 4 * N),
      torsion: shapes(1 + 5 * N),
    };
    let offset = case.row("offset");
    comparison.check(
      "point",
      &point_values(&section.point(offset[0], offset[1])),
      case.row("point"));
    let ring = case.row("ring");
    let particles =
      section.ring_of_particles::<5>(ring[0], ring[1]).unwrap();
    for (particle, expected) in particles.iter().zip(case.all("ring_particle"))
    {
      comparison.check("ring", &particle_values(particle), expected);
    }
    let coordinates = case.row("slosh_coordinates");
    let slosh = section
      .slosh_point(coordinates[0] as usize, coordinates[1] as usize).unwrap();
    comparison.check(
      "slosh_point", &point_values(&slosh), case.row("slosh_point"));
  }
  comparison.finish("sections", 1.0e-15);
}

#[test]
fn integrals_agree_with_the_cpp_twin()
{
  const N: usize = 4;
  let mut comparison = Comparison::new();
  for case in read(INTEGRALS)
  {
    let first =
      ShapeIntegrals::from_particles(&case.particles::<N>("particle"));
    let second =
      ShapeIntegrals::from_particles(&case.particles::<N>("other_particle"));
    let integrals = first.blend(&second, case.row("fraction")[0]);
    let deformed = integrals.at(&numbers(case.row("displacement")));
    let mut check = |name: &str, actual: Vec<f64>|
      comparison.check(name, &actual, case.row(name));
    let vectors = |v: &[Vector3<f64>]| v.iter().flatten().copied().collect();
    let matrices =
      |m: &[Matrix3<f64>]| m.iter().flat_map(matrix_values).collect();
    check("mass", vec![integrals.mass]);
    check("first_moment", integrals.first_moment.to_vec());
    check("inertia", matrix_values(&integrals.inertia));
    check("inertia_linear", matrices(&integrals.inertia_linear));
    check(
      "inertia_quadratic",
      matrices(integrals.inertia_quadratic.as_flattened()));
    check("translation_coupling", vectors(&integrals.translation_coupling));
    check("rotation_coupling", vectors(&integrals.rotation_coupling));
    check(
      "gyroscopic_coupling",
      vectors(integrals.gyroscopic_coupling.as_flattened()));
    check("modal_mass", integrals.modal_mass.as_flattened().to_vec());
    check("deformed_first_moment", deformed.first_moment.to_vec());
    check("deformed_inertia", matrix_values(&deformed.inertia));
    check(
      "deformed_inertia_derivative", matrices(&deformed.inertia_derivative));
    check(
      "deformed_rotation_coupling", vectors(&deformed.rotation_coupling));
    check("center_of_mass", deformed.center_of_mass().to_vec());
  }
  comparison.finish("integrals", 1.0e-14);
}

#[test]
fn loads_agree_with_the_cpp_twin()
{
  const N: usize = 4;
  let mut comparison = Comparison::new();
  for case in read(LOADS)
  {
    let particles = case.particles::<N>("particle");
    let integrals = ShapeIntegrals::from_particles(&particles);
    let state = state::<N>(case.row("state"));
    let mut check = |name: &str, actual: Vec<f64>|
      comparison.check(name, &actual, case.row(name));

    let gravity = vector(case.row("gravity"));
    check("gravity_load", load_values(
      &GeneralizedForce::uniform_gravity(&integrals, &state, &gravity)));

    let point = point::<N>(case.row("point"));
    let thrust = GeneralizedForce::point_force(
      &vector(case.row("force")), &point, &state);
    check("point_load", load_values(&thrust));
    check("power", vec![thrust.power(&state)]);

    let structure = StructuralModel::<f64, N>::new(
      square(case.row("stiffness")), square(case.row("damping"))).unwrap();
    check("structural_load", load_values(&structure.generalized_force(&state)));
    check("structural_energy", vec![
      structure.strain_energy(&state), structure.dissipated_power(&state)]);

    let slosh = case.row("slosh");
    let spring = SloshSpring::<f64, N>::new(
      slosh[0] as usize, slosh[1], slosh[2], slosh[3]).unwrap();
    check(
      "slosh_load",
      load_values(&spring.generalized_force(&state, slosh[4])));
    check("slosh_energy", vec![
      spring.frequency(slosh[4]), spring.potential_energy(&state, slosh[4])]);

    let mass_flow = case.row("mass_flow")[0];
    let mut rate = ShapeIntegrals::<f64, N>::zero();
    for (particle, mass_rate) in particles.iter().zip(case.row("drain"))
    {
      rate.add_particle(&MassParticle { mass: *mass_rate, ..*particle });
    }
    let flow = InternalFlow::zero()
      .add_drain(&rate, &state.generalized_displacement)
      .add_exhaust(
        mass_flow, &point.displaced_position(&state.generalized_displacement))
      .unwrap();
    let mut flow_values = vec![flow.net_mass_rate];
    flow_values.extend(flow.relative_momentum);
    flow_values.extend(matrix_values(&flow.inertia_rate));
    check("internal_flow", flow_values);
    check("internal_flow_load", load_values(&flow.generalized_force(&state)));

    let line =
      FeedLineSegment::new(mass_flow, particles[0].point(), point).unwrap();
    check("feed_line_load", load_values(&line.generalized_force(&state)));

    check("linear_momentum", linear_momentum(&integrals, &state).to_vec());
    check("angular_momentum", angular_momentum(&integrals, &state).to_vec());
    check("energy", vec![
      kinetic_energy(&integrals, &state),
      gravitational_energy(&integrals, &state, &gravity)]);
  }
  comparison.finish("loads", 1.0e-14);
}

#[test]
fn accelerations_agree_with_the_cpp_twin()
{
  const N: usize = 4;
  let mut comparison = Comparison::new();
  let mut refused = 0;
  for case in read(ACCELERATIONS)
  {
    let integrals =
      ShapeIntegrals::from_particles(&case.particles::<N>("particle"));
    let state = state::<N>(case.row("state"));
    let deformed = integrals.at(&state.generalized_displacement);
    comparison.check(
      "inertial_force",
      &load_values(&inertial_force(&integrals, &deformed, &state)),
      case.row("inertial_force"));
    let solution =
      accelerations(&integrals, &state, &load(case.row("applied")));
    assert_eq!(solution.is_some(), case.row("accepted")[0] == 1.0);
    let Some(acceleration) = solution else
    {
      refused += 1;
      continue;
    };
    let mut values = acceleration.linear.to_vec();
    values.extend(acceleration.angular);
    values.extend(acceleration.generalized);
    comparison.check("acceleration", &values, case.row("acceleration"));
    comparison.check(
      "derivative",
      &state_values(&state_derivative(&state, &acceleration)),
      case.row("derivative"));
  }
  assert_eq!(refused, 3);
  comparison.finish("accelerations", 1.0e-12);
}

#[test]
fn trajectories_agree_with_the_cpp_twin()
{
  const N: usize = 6;
  let mut comparison = Comparison::new();
  for case in read(TRAJECTORY)
  {
    let empty =
      ShapeIntegrals::from_particles(&case.particles::<N>("empty_particle"));
    let full =
      ShapeIntegrals::from_particles(&case.particles::<N>("full_particle"));
    let structure = StructuralModel::<f64, N>::new(
      square(case.row("stiffness")), square(case.row("damping"))).unwrap();
    let springs: Vec<SloshSpring<f64, N>> = case.all("slosh").iter()
      .map(|v| SloshSpring::new(v[0] as usize, v[1], v[2], v[3]).unwrap())
      .collect();
    let line_values = case.row("feed_line");
    let point_size = 3 * (N + 1);
    let line = FeedLineSegment::<f64, N>::new(
      line_values[0],
      point(&line_values[1..1 + point_size]),
      point(&line_values[1 + point_size..])).unwrap();
    let thrust = vector(case.row("thrust"));
    let gravity = vector(case.row("gravity"));
    let [burn_time, uses_feed_line, step, steps_per_sample] =
      numbers(case.row("schedule"));

    let acceleration_at = |time: f64, state: &FlexibleState<f64, N>|
    {
      let integrals = empty.blend(&full, 1.0 - time / burn_time);
      let rate = full.add_scaled(-1.0, &empty).scale(-1.0 / burn_time);
      let mut applied = GeneralizedForce::point_force(&thrust, &line.end, state)
        .add(&GeneralizedForce::uniform_gravity(&integrals, state, &gravity))
        .add(&structure.generalized_force(state));
      for spring in &springs
      {
        applied = applied.add(
          &spring.generalized_force(state, thrust[0] / integrals.mass));
      }
      applied = applied.add(&if uses_feed_line == 1.0
      {
        line.generalized_force(state)
      }
      else
      {
        InternalFlow::zero()
          .add_drain(&rate, &state.generalized_displacement)
          .add_exhaust(
            line.mass_flow,
            &line.end.displaced_position(&state.generalized_displacement))
          .ok()?
          .generalized_force(state)
      });
      accelerations(&integrals, state, &applied)
    };

    let samples = case.all("state");
    let mut current = state::<N>(samples[0]);
    let mut n = 0;
    for expected in &samples[1..]
    {
      for _ in 0..steps_per_sample as usize
      {
        current = runge_kutta_4_step(
          &acceleration_at, n as f64 * step, &current, step).unwrap();
        n += 1;
      }
      comparison.check("state", &state_values(&current), expected);
    }
  }
  comparison.finish("trajectory", 1.0e-12);
}

#[test]
fn separations_agree_with_the_cpp_twin()
{
  const N: usize = 4;
  const M: usize = 2;
  let mut comparison = Comparison::new();
  for case in read(SEPARATION)
  {
    let part = separated_state(
      &state::<N>(case.row("parent_state")),
      &case.particles::<N>("parent_particle"),
      &case.particles::<M>("part_particle")).unwrap();
    comparison.check(
      "part_state", &state_values(&part), case.row("part_state"));
  }
  comparison.finish("separation", 1.0e-12);
}
