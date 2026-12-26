//! Tests that follow from the derivation note, section 15.
//!
//! Tolerances are stated where they are used. A number from an oracle names
//! the tool, its version and the inputs. The oracle scripts are not in the
//! repository.

use std::f64::consts::PI;

use super::cylinder::{
  constriction_factor, contained_liquid_inertia, frequency_squared_per_acceleration,
  slosh_mass_submergence, slosh_volume, wave_height_per_displacement, INERTIA_TAIL_DEEP,
  INERTIA_TAIL_SHALLOW,
};
use super::damping::{
  laminar_damping_factor, measured_fundamental_damping_factor, ring_damping,
  vertical_flow_decay, viscous_group,
};
use super::exact_solution::{
  bessel_j, bessel_j1_derivative, bisect, root_of_j1_derivative, ExactCylinder, Load,
};
use super::lateral_slosh::{BOND_NUMBER_LIMIT, BULKHEAD_CLEARANCE_LIMIT, SURFACE_TILT_LIMIT};
use super::*;

const STANDARD_GRAVITY: f64 = 9.80665;

/// Radius of a 9 m tank, m.
const RADIUS: f64 = 4.5;

/// Saturated liquid oxygen at 101325 Pa: kg/m^3, m^2/s, N/m. CoolProp 8.1.0,
/// PropsSI for D, V and I with P = 101325, Q = 0.
const OXYGEN: (f64, f64, f64) = (1141.172, 1.7059e-7, 1.31457e-2);

fn assert_close(actual: f64, expected: f64, tolerance: f64, context: &str)
{
  assert!(
    (actual - expected).abs() <= tolerance,
    "{context}: {actual:e} against {expected:e}, off by {:e}, allowed {tolerance:e}",
    (actual - expected).abs()
  );
}

/// Unit density and no viscosity or surface tension.
fn plain_liquid(volume: f64) -> LiquidState<f64>
{
  LiquidState { density: 1.0, kinematic_viscosity: 0.0, surface_tension: 0.0, mass: volume }
}

/// Upright cylinder of unit radius filled with unit density to `depth`.
fn unit_cylinder<const MODES: usize>(depth: f64) -> LateralSlosh<f64, MODES>
{
  let tank = TankGeometry::upright_cylinder(1.0, 2.0 * depth).unwrap();
  LateralSlosh::evaluate(&tank, &plain_liquid(PI * depth))
}

/// A tank of unit radius with the surface at `level`, unit density.
fn unit_tank<const MODES: usize>(
  lower: f64,
  barrel: f64,
  upper: f64,
  level: f64,
) -> LateralSlosh<f64, MODES>
{
  let tank = TankGeometry::new(1.0, lower, barrel, upper).unwrap();
  let liquid = LiquidState::with_level(&tank, 1.0, 0.0, 0.0, level).unwrap();
  LateralSlosh::evaluate(&tank, &liquid)
}

/// Force and moment about the tank bottom of the equivalent system for a
/// harmonic motion with the given amplitudes, eqs. (18), (25), (26).
fn load<const MODES: usize>(
  slosh: &LateralSlosh<f64, MODES>,
  axial_acceleration: f64,
  frequency_squared: f64,
  lateral_specific_acceleration: f64,
  angular_acceleration: f64,
) -> Load
{
  let a = axial_acceleration;
  let rigid = slosh.rigid_mass
    * (lateral_specific_acceleration + slosh.rigid_mass_station * angular_acceleration);
  let mut force = -rigid;
  let mut moment =
    -slosh.rigid_mass_inertia * angular_acceleration - slosh.rigid_mass_station * rigid;
  for mode in &slosh.modes
  {
    let lambda = mode.frequency_squared_per_acceleration;
    let displacement = -(lateral_specific_acceleration + mode.station * angular_acceleration)
      / (a * lambda - frequency_squared);
    force += mode.mass * a * lambda * displacement;
    moment += mode.mass * a * (lambda * mode.station + 1.0) * displacement;
  }
  Load { force, moment }
}

/// Response to `y_b = cos(omega t)`.
fn lateral_load<const MODES: usize>(
  slosh: &LateralSlosh<f64, MODES>,
  axial_acceleration: f64,
  frequency_squared: f64,
) -> Load
{
  load(slosh, axial_acceleration, frequency_squared, -frequency_squared, 0.0)
}

/// Response to `psi = cos(omega t)`: gravity in body axes adds `-a psi`.
fn rotation_load<const MODES: usize>(
  slosh: &LateralSlosh<f64, MODES>,
  axial_acceleration: f64,
  frequency_squared: f64,
) -> Load
{
  load(slosh, axial_acceleration, frequency_squared, -axial_acceleration, -frequency_squared)
}

/// Deterministic numbers in [0, 1): a linear congruential generator.
struct Uniform(u64);

impl Uniform
{
  fn next(&mut self) -> f64
  {
    self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (self.0 >> 11) as f64 / (1u64 << 53) as f64
  }

  fn between(&mut self, low: f64, high: f64) -> f64
  {
    low + (high - low) * self.next()
  }
}

/// Tanks of unit radius with every kind of end, and how full.
fn random_tank(random: &mut Uniform) -> (TankGeometry<f64>, f64)
{
  loop
  {
    let lower = match (3.0 * random.next()) as usize
    {
      0 => 0.0,
      1 => random.between(0.02, 3.0),
      _ => -random.between(0.02, 1.5),
    };
    let mut barrel = if random.next() < 0.3 { 0.0 } else { 10f64.powf(random.between(-2.0, 1.3)) };
    if lower < 0.0
    {
      barrel = barrel.max(-lower * (1.0 + random.next()));
    }
    let upper = if random.next() < 0.5 { 0.0 } else { random.between(0.02, 3.0) };
    let extreme = 10f64.powf(-8.0 * random.next());
    let fill = match (3.0 * random.next()) as usize
    {
      0 => random.next(),
      1 => extreme,
      _ => 1.0 - extreme,
    };
    if let Ok(tank) = TankGeometry::new(1.0, lower, barrel, upper)
    {
      return (tank, fill);
    }
  }
}

// ---------------------------------------------------------------------------
// The roots
// ---------------------------------------------------------------------------

#[test]
fn tabulated_roots_are_all_the_zeros_of_the_bessel_derivative_below_twenty_five()
{
  for n in 0..LATERAL_MODE_COUNT
  {
    let root = LATERAL_MODE_ROOTS[n];
    // A sign change within 2e-14 of the value on both sides.
    let step = 2.0e-14 * root;
    let (before, after) = (bessel_j1_derivative(root - step), bessel_j1_derivative(root + step));
    assert!(before * after < 0.0, "root {n}: {before:e}, {after:e}");
    assert_close(root_of_j1_derivative(n + 1), root, 2.0e-14 * root, "Newton's method");
  }
  let samples = 2500;
  let mut sign_changes = 0;
  for i in 1..samples
  {
    let x = 25.0 * i as f64 / samples as f64;
    let next = 25.0 * (i + 1) as f64 / samples as f64;
    if bessel_j1_derivative(x) * bessel_j1_derivative(next) < 0.0
    {
      sign_changes += 1;
    }
  }
  assert_eq!(sign_changes, LATERAL_MODE_COUNT);
}

#[test]
fn sums_over_the_roots_have_their_closed_forms()
{
  // Eq. (33), and the two constants of eq. (57). The terms left out beyond
  // root `count` are replaced by the integral with spacing pi.
  let count = 600;
  let roots: Vec<f64> = (1..=count).map(root_of_j1_derivative).collect();
  let last = (count as f64 + 0.25) * PI;
  let first: f64 = roots.iter().map(|x| 2.0 / (x * x - 1.0)).sum::<f64>() + 2.0 / (PI * last);
  let second: f64 = roots.iter().map(|x| 1.0 / (x * x * (x * x - 1.0))).sum();
  assert_close(first, 1.0, 1.0e-9, "sum 2 / (xi^2 - 1)");
  assert_close(second + 1.0 / (3.0 * PI * last.powi(3)), 0.125, 1.0e-13, "Parseval");

  let tail = &roots[LATERAL_MODE_COUNT..];
  let deep: f64 = tail.iter().map(|x| 1.0 / (x.powi(3) * (x * x - 1.0))).sum();
  let shallow: f64 = tail.iter().map(|x| 1.0 / (x * x * (x * x - 1.0))).sum::<f64>()
    + 1.0 / (3.0 * PI * last.powi(3));
  assert_close(INERTIA_TAIL_DEEP, deep, 1.0e-6 * deep, "C_8");
  assert_close(INERTIA_TAIL_SHALLOW, shallow, 1.0e-9 * shallow, "D_8");
}

// ---------------------------------------------------------------------------
// Mass, first moment, inertia
// ---------------------------------------------------------------------------

fn check_mass_and_first_moment<const MODES: usize>(tank: &TankGeometry<f64>, liquid: &LiquidState<f64>)
{
  let slosh = LateralSlosh::<f64, MODES>::evaluate(tank, liquid);
  let mass: f64 = slosh.modes.iter().map(|m| m.mass).sum::<f64>() + slosh.rigid_mass;
  let moment: f64 = slosh.modes.iter().map(|m| m.mass * m.station).sum::<f64>()
    + slosh.rigid_mass * slosh.rigid_mass_station;
  let context = format!("{MODES} modes, {tank:?}, {liquid:?}");
  assert_close(mass, liquid.mass, 4.0e-16 * liquid.mass * MODES as f64, &context);
  // The fixed mass sits up to a few radii away and carries the moment.
  let scale = liquid.mass * (tank.height() + 4.0 * tank.radius);
  assert_close(moment, liquid.mass * slosh.surface.centroid_station, 4.0e-15 * scale, &context);
}

#[test]
fn masses_add_up_to_the_liquid_and_so_do_their_first_moments()
{
  let mut random = Uniform(1);
  for _ in 0..4000
  {
    let (tank, fill) = random_tank(&mut random);
    let liquid = LiquidState { density: 420.0, ..plain_liquid(420.0 * fill * tank.capacity()) };
    check_mass_and_first_moment::<1>(&tank, &liquid);
    check_mass_and_first_moment::<2>(&tank, &liquid);
    check_mass_and_first_moment::<3>(&tank, &liquid);
    check_mass_and_first_moment::<8>(&tank, &liquid);
  }
}

fn total_inertia_about_bottom<const MODES: usize>(slosh: &LateralSlosh<f64, MODES>) -> f64
{
  slosh.rigid_mass_inertia
    + slosh.rigid_mass * slosh.rigid_mass_station.powi(2)
    + slosh.modes.iter().map(|m| m.mass * m.station * m.station).sum::<f64>()
}

#[test]
fn slosh_and_fixed_masses_have_the_inertia_of_the_liquid_in_a_closed_tank()
{
  // Eq. (24) against an expansion in the depth, which uses no root of J1'.
  // The truncated series of the module is within 5.0e-6 of the inertia.
  for depth in [0.05, 0.3, 0.7, 1.0, 1.5, 3.0, 8.0]
  {
    let cylinder =
      ExactCylinder { radius: 1.0, depth, density: 1.0, axial_acceleration: 1.0 };
    let exact = cylinder.contained_inertia_about_bottom();
    let context = format!("depth {depth}");
    assert_close(
      total_inertia_about_bottom(&unit_cylinder::<1>(depth)), exact, 5.0e-6 * exact, &context);
    assert_close(
      total_inertia_about_bottom(&unit_cylinder::<8>(depth)), exact, 5.0e-6 * exact, &context);
  }
}

#[test]
fn signs_of_the_fixed_mass_and_of_its_inertia_hold_in_every_tank()
{
  let mut random = Uniform(2);
  let mut lowest = f64::INFINITY;
  for _ in 0..40000
  {
    let (tank, fill) = random_tank(&mut random);
    let liquid = plain_liquid(fill * tank.capacity());
    let slosh = LateralSlosh::<f64, 8>::evaluate(&tank, &liquid);
    let one = LateralSlosh::<f64, 1>::evaluate(&tank, &liquid);
    for (mass, inertia, radius) in [
      (slosh.rigid_mass, slosh.rigid_mass_inertia, slosh.surface.radius),
      (one.rigid_mass, one.rigid_mass_inertia, one.surface.radius),
    ]
    {
      assert!(mass > 0.0, "{tank:?} fill {fill}: fixed mass {mass}");
      let widest = if slosh.surface.location == SurfaceLocation::LowerDome { radius } else { 1.0 };
      let ratio = inertia / (mass * widest * widest);
      lowest = lowest.min(ratio);
    }
  }
  // Note, section 11.2: 0.067 over 400 000 tanks in the prototype.
  assert!(lowest > 0.06, "smallest inertia ratio {lowest}");
}

#[test]
fn two_particles_carry_the_mass_centre_and_inertia_of_the_fixed_mass()
{
  let slosh = unit_cylinder::<2>(1.3);
  let stations = slosh.rigid_mass_particle_stations();
  let half = 0.5 * slosh.rigid_mass;
  let centre = 0.5 * (stations[0] + stations[1]);
  let inertia: f64 = stations.iter().map(|x| half * (x - centre).powi(2)).sum();
  assert_close(centre, slosh.rigid_mass_station, 1.0e-15, "centre");
  assert_close(inertia, slosh.rigid_mass_inertia, 1.0e-14, "inertia");
}

// ---------------------------------------------------------------------------
// Force and moment against the exact solution
// ---------------------------------------------------------------------------

/// The equivalent system with as many modes as there are roots given, from the
/// functions of the module.
fn many_mode_loads(cylinder: &ExactCylinder, roots: &[f64], frequency_squared: f64) -> [Load; 2]
{
  let ExactCylinder { radius, depth, density, axial_acceleration: a } = *cylinder;
  let mass = density * PI * radius * radius * depth;
  let centre = 0.5 * depth;
  let mut mass_sum = 0.0;
  let mut first = 0.0;
  let mut second = 0.0;
  let modes: Vec<(f64, f64, f64)> = roots
    .iter()
    .map(|&root| {
      let lambda = frequency_squared_per_acceleration(root, radius, depth);
      let slosh_mass = density * slosh_volume(root, radius, lambda);
      let station = depth - slosh_mass_submergence(root, radius, depth);
      mass_sum += slosh_mass;
      first += slosh_mass * (station - centre);
      second += slosh_mass * (station - centre).powi(2);
      (slosh_mass, station, lambda)
    })
    .collect();
  let rigid_mass = mass - mass_sum;
  let offset = -first / rigid_mass;
  let station = centre + offset;
  let inertia = mass * contained_liquid_inertia(radius, depth)
    - second
    - rigid_mass * offset * offset;
  [(-frequency_squared, 0.0), (-a, -frequency_squared)].map(|(lateral, angular)| {
    let rigid = rigid_mass * (lateral + station * angular);
    let mut force = -rigid;
    let mut moment = -inertia * angular - station * rigid;
    for &(m, x, lambda) in &modes
    {
      let displacement = -(lateral + x * angular) / (a * lambda - frequency_squared);
      force += m * a * lambda * displacement;
      moment += m * a * (lambda * x + 1.0) * displacement;
    }
    Load { force, moment }
  })
}

#[test]
fn exact_solution_reproduces_the_independent_oracle()
{
  // The same expansion in mpmath 1.3.0, 30 digits, 480 terms: R = a = rho = 1,
  // omega^2 = q times that of the first mode. Force and moment for unit y_b,
  // then for unit psi. This guards the double-precision oracle itself.
  let cases = [
    (1.0, 0.6, [5.452983266451, 4.160018119592, 7.301610773182, 5.709337693789]),
    (1.0, 1.3, [-6.156078515618, -5.043697056107, -1.902104402514, -1.374142325337]),
    (0.2, 0.6, [0.5401877756267, 0.784234995163, 1.412553525881, 2.077351648778]),
    (4.0, 0.6, [16.26318222402, 36.87156894649, 49.43793956089, 127.3349595761]),
  ];
  for (depth, q, expected) in cases
  {
    let cylinder =
      ExactCylinder { radius: 1.0, depth, density: 1.0, axial_acceleration: 1.0 };
    let frequency_squared =
      q * frequency_squared_per_acceleration(LATERAL_MODE_ROOTS[0], 1.0, depth);
    let lateral = cylinder.unit_lateral_displacement(frequency_squared);
    let rotation = cylinder.unit_rotation(frequency_squared);
    let actual = [lateral.force, lateral.moment, rotation.force, rotation.moment];
    for i in 0..4
    {
      let context = format!("depth {depth}, q {q}, component {i}");
      assert_close(actual[i], expected[i], 1.0e-8 * expected[i].abs(), &context);
    }
  }
}

#[test]
fn equivalent_system_with_many_modes_reproduces_force_and_moment_at_every_frequency()
{
  let roots: Vec<f64> = (1..=300).map(root_of_j1_derivative).collect();
  // A 9 m tank of oxygen at 1.3 g, not in dimensionless form, to test the
  // scaling with every parameter.
  for depth_over_radius in [0.2, 1.0, 4.0]
  {
    let cylinder = ExactCylinder {
      radius: RADIUS,
      depth: depth_over_radius * RADIUS,
      density: OXYGEN.0,
      axial_acceleration: 1.3 * STANDARD_GRAVITY,
    };
    let a = cylinder.axial_acceleration;
    let first = a * frequency_squared_per_acceleration(roots[0], RADIUS, cylinder.depth);
    let mass = cylinder.density * PI * RADIUS * RADIUS * cylinder.depth;
    for q in [0.02, 0.3, 0.6, 0.9, 1.1, 1.3, 1.8, 2.2, 4.0]
    {
      let frequency_squared = q * first;
      let model = many_mode_loads(&cylinder, &roots, frequency_squared);
      let exact = [
        cylinder.unit_lateral_displacement(frequency_squared),
        cylinder.unit_rotation(frequency_squared),
      ];
      // Scales: the load on a rigid liquid, and that load at the lever
      // h + R. Observed: 3.3e-9 in force, 1.8e-8 in moment, the latter from the
      // truncated inertia series.
      let lever = cylinder.depth + RADIUS;
      let force_scales = [mass * frequency_squared, mass * (a + lever * frequency_squared)];
      for i in 0..2
      {
        let context = format!("h/R {depth_over_radius}, q {q}, motion {i}");
        let scale = force_scales[i];
        assert_close(model[i].force, exact[i].force, 1.0e-8 * scale, &context);
        assert_close(model[i].moment, exact[i].moment, 5.0e-8 * scale * lever, &context);
      }
    }
  }
}

#[test]
fn a_truncated_system_errs_by_the_modes_left_out()
{
  // Force error: -sum_{n > N} m_n delta_n'', bounded through the lowest mode
  // left out. Unit cylinder and unit acceleration.
  fn check<const MODES: usize>(depth: f64, q: f64)
  {
    let slosh = unit_cylinder::<MODES>(depth);
    let cylinder =
      ExactCylinder { radius: 1.0, depth, density: 1.0, axial_acceleration: 1.0 };
    let frequency_squared =
      q * frequency_squared_per_acceleration(LATERAL_MODE_ROOTS[0], 1.0, depth);
    let next = frequency_squared_per_acceleration(root_of_j1_derivative(MODES + 1), 1.0, depth);
    let left_out: f64 = (MODES + 1..=600)
      .map(|n| {
        let root = root_of_j1_derivative(n);
        slosh_volume(root, 1.0, frequency_squared_per_acceleration(root, 1.0, depth))
      })
      .sum::<f64>()
      * 1.001;
    let amplification = frequency_squared / (next - frequency_squared);
    let exact = [
      cylinder.unit_lateral_displacement(frequency_squared),
      cylinder.unit_rotation(frequency_squared),
    ];
    let model = [
      lateral_load(&slosh, 1.0, frequency_squared),
      rotation_load(&slosh, 1.0, frequency_squared),
    ];
    let largest_input = [frequency_squared, 1.0 + depth * frequency_squared];
    for i in 0..2
    {
      let bound = left_out * amplification * largest_input[i] + 1.0e-7;
      let error = (model[i].force - exact[i].force).abs();
      assert!(
        error <= bound,
        "{MODES} modes, h/R {depth}, q {q}, motion {i}: {error:e} above {bound:e}"
      );
    }
  }
  for depth in [0.2, 1.0, 4.0]
  {
    for q in [0.05, 0.6, 1.3, 2.2]
    {
      check::<1>(depth, q);
      check::<3>(depth, q);
      check::<8>(depth, q);
    }
  }
}

#[test]
fn one_and_three_modes_are_as_accurate_as_the_note_says()
{
  // Note, section 8, at omega^2 = 0.6 omega_1^2: 0.6 % and 0.05 %.
  for depth in [0.2, 1.0, 4.0]
  {
    let cylinder =
      ExactCylinder { radius: 1.0, depth, density: 1.0, axial_acceleration: 1.0 };
    let frequency_squared =
      0.6 * frequency_squared_per_acceleration(LATERAL_MODE_ROOTS[0], 1.0, depth);
    let (one, three) = (unit_cylinder::<1>(depth), unit_cylinder::<3>(depth));
    let exact = [
      cylinder.unit_lateral_displacement(frequency_squared),
      cylinder.unit_rotation(frequency_squared),
    ];
    let with_one =
      [lateral_load(&one, 1.0, frequency_squared), rotation_load(&one, 1.0, frequency_squared)];
    let with_three = [
      lateral_load(&three, 1.0, frequency_squared),
      rotation_load(&three, 1.0, frequency_squared),
    ];
    for i in 0..2
    {
      let context = format!("h/R {depth}, motion {i}");
      let (force, moment) = (exact[i].force.abs(), exact[i].moment.abs());
      assert_close(with_one[i].force, exact[i].force, 6.1e-3 * force, &context);
      assert_close(with_one[i].moment, exact[i].moment, 6.1e-3 * moment, &context);
      assert_close(with_three[i].force, exact[i].force, 5.0e-4 * force, &context);
      assert_close(with_three[i].moment, exact[i].moment, 5.0e-4 * moment, &context);
    }
  }
}

#[test]
fn mass_felt_in_fast_motion_is_the_liquid_minus_all_slosh_masses()
{
  // Eq. (42) uses no root of J1'. The slosh masses beyond the 600th fall as
  // xi^-3 and are replaced by their integral.
  let roots: Vec<f64> = (1..=600).map(root_of_j1_derivative).collect();
  let last = 600.25 * PI;
  for depth in [0.1, 0.5, 1.0, 3.0]
  {
    let cylinder =
      ExactCylinder { radius: 1.0, depth, density: 1.0, axial_acceleration: 1.0 };
    let slosh: f64 = roots
      .iter()
      .map(|&x| slosh_volume(x, 1.0, frequency_squared_per_acceleration(x, 1.0, depth)))
      .sum::<f64>()
      + 1.0 / (last * last);
    let fixed = cylinder.mass_at_infinite_frequency();
    assert_close(PI * depth - slosh, fixed, 2.0e-9 * fixed, &format!("depth {depth}"));
  }
}

#[test]
fn a_steady_tilt_gives_the_moment_of_the_tilted_surface()
{
  // Under a steady lateral acceleration A the surface is the plane
  // x = h - (A / a) y. Integrate the hydrostatic pressure over the wall and the
  // bottom numerically: no slosh theory at all.
  let (radius, depth, a, lateral) = (2.0, 1.7, 3.0, 0.3);
  let steps = 720;
  let (mut force, mut moment) = (0.0, 0.0);
  for i in 0..steps
  {
    let theta = 2.0 * PI * (i as f64 + 0.5) / steps as f64;
    let level = depth - lateral / a * radius * theta.cos();
    // Pressure a (level - x) on the wall up to the level.
    let column = 0.5 * a * level * level;
    let column_moment = a * level * level * level / 6.0;
    force += column * theta.cos() * radius * 2.0 * PI / steps as f64;
    moment += column_moment * theta.cos() * radius * 2.0 * PI / steps as f64;
  }
  // Bottom pressure a (h - (A/a) r cos) with lever r cos: -A pi R^4 / 4.
  moment += -lateral * PI * radius.powi(4) / 4.0;
  let mass = PI * radius * radius * depth;
  assert_close(force, -mass * lateral, 1.0e-12 * mass, "force");

  let tank = TankGeometry::upright_cylinder(radius, 4.0).unwrap();
  let slosh = LateralSlosh::<f64, 8>::evaluate(&tank, &plain_liquid(mass));
  let model = load(&slosh, a, 0.0, lateral, 0.0);
  assert_close(model.force, force, 1.0e-12 * mass, "force of the model");
  // Beyond linear theory the wall integral has terms of third order in the
  // tilt; eight modes miss a share of 8 D_8 of the surface term.
  let third_order = a * radius.powi(4) * PI * (lateral / a).powi(3);
  let missing = 8.0 * INERTIA_TAIL_SHALLOW * lateral * PI * radius.powi(4) / 4.0;
  assert_close(model.moment, moment, third_order + missing, "moment of the model");
}

// ---------------------------------------------------------------------------
// Limits and published values
// ---------------------------------------------------------------------------

#[test]
fn shallow_and_deep_limits_hold()
{
  let root = LATERAL_MODE_ROOTS[0];
  let h = 1.0e-3;
  let shallow = unit_cylinder::<1>(h);
  let mode = shallow.modes[0];
  let small = 4.0 * h * h;
  assert_close(
    mode.frequency_squared_per_acceleration, root * root * h, small * root * root * h, "lambda");
  assert_close(mode.mass / shallow.liquid_mass, 2.0 / (root * root - 1.0), small, "mass");
  assert_close(mode.station, root * root * h.powi(3) / 12.0, 1.0e-4 * h.powi(3), "station");
  assert_close(
    total_inertia_about_bottom(&shallow) / shallow.liquid_mass, 0.25, 2.0 * h, "inertia");
  let share = 2.0 / (root * root - 1.0);
  assert_close(shallow.rigid_mass_station / h, 0.5 / (1.0 - share), 1.0e-4, "fixed mass");

  let h = 40.0;
  let deep = unit_cylinder::<1>(h);
  let mode = deep.modes[0];
  assert_close(mode.frequency_squared_per_acceleration, root, 1.0e-15 * root, "lambda");
  assert_close(mode.station, h - 2.0 / root, 1.0e-13, "station");
  let volume = 2.0 * PI / (root * (root * root - 1.0));
  assert_close(mode.mass, volume, 1.0e-14 * volume, "mass");
}

#[test]
fn pendulum_hinge_is_where_the_classical_formula_puts_it()
{
  // Eq. (40), Dodge Table 3.2: another closed form of x_n + 1 / lambda_n.
  for depth in [0.1, 0.6, 1.0, 2.5]
  {
    let slosh = unit_cylinder::<4>(depth);
    for (n, mode) in slosh.modes.iter().enumerate()
    {
      let z = LATERAL_MODE_ROOTS[n] * depth;
      let hinge = depth - (z.cosh() - 2.0) / (LATERAL_MODE_ROOTS[n] * z.sinh());
      assert_close(mode.pendulum_hinge_station(), hinge, 1.0e-14 * hinge.abs().max(1.0), "hinge");
    }
  }
}

#[test]
fn a_free_vehicle_with_one_slosh_mass_has_the_pole_of_wie()
{
  // Wie, 2e, Eqs. (9.3a), (9.4), p. 535: pendulum pivoted a distance b aft of
  // the centre of mass of the main body (m_o, J_o) under the thrust F.
  let (thrust, main_mass, main_inertia, pivot) = (2.0e6, 9.0e4, 6.0e6, 1.7);
  let tank = TankGeometry::upright_cylinder(1.6, 8.0).unwrap();
  let slosh = LateralSlosh::<f64, 1>::evaluate(&tank, &plain_liquid(25.0));
  // Scale the slosh mass to a vehicle of this size; lambda is geometric.
  let mode = SloshMode { mass: 2.5e4, ..slosh.modes[0] };
  let length = mode.pendulum_length();
  let a = thrust / (main_mass + mode.mass);
  let lambda = mode.frequency_squared_per_acceleration;
  let station = -(pivot + length);

  // m_o A = k d, J_o psi'' = (k x + m a) d, d'' = -k d / m - (A + x psi'').
  let stiffness = mode.mass * a * lambda;
  let pole = stiffness / mode.mass
    + stiffness / main_mass
    + station * (stiffness * station + mode.mass * a) / main_inertia;
  let slosh_frequency_squared = thrust / ((main_mass + mode.mass) * length);
  let wie = slosh_frequency_squared
    * (1.0
      + mode.mass / main_mass
      + mode.mass * pivot * (pivot + length) / main_inertia);
  assert_close(pole, wie, 1.0e-13 * wie, "pole");
}

#[test]
fn published_values_for_the_cylinder_are_matched()
{
  // NASA SP-106, Table 2.2 (p. 31); two entries are one unit off in the last
  // place, so the tolerance is one unit and a half.
  let printed = [1.841, 5.331, 8.536, 11.706, 14.864, 18.016, 21.164, 24.312];
  for n in 0..LATERAL_MODE_COUNT
  {
    assert_close(LATERAL_MODE_ROOTS[n], printed[n], 1.5e-3, "SP-106 Table 2.2");
  }

  // NASA SP-106, Table 6.4 (p. 211): d is the diameter, h_n is measured from
  // the centre of the liquid.
  let (radius, depth, density, a) = (RADIUS, 6.0, OXYGEN.0, STANDARD_GRAVITY);
  let tank = TankGeometry::upright_cylinder(radius, 20.0).unwrap();
  let mass = density * PI * radius * radius * depth;
  let liquid = LiquidState { density, ..plain_liquid(mass) };
  let slosh = LateralSlosh::<f64, 3>::evaluate(&tank, &liquid);
  let springs = slosh.springs(a, 0.0).unwrap();
  let d = 2.0 * radius;
  for n in 0..3
  {
    let xi = LATERAL_MODE_ROOTS[n];
    let shape = xi * xi - 1.0;
    let tanh = (2.0 * xi * depth / d).tanh();
    let stiffness = mass * 2.0 * a / (depth * shape) * tanh * tanh;
    let slosh_mass = mass * d / (xi * depth * shape) * tanh;
    let height = 0.5 * depth - d / xi * (xi * depth / d).tanh();
    assert_close(springs[n].stiffness, stiffness, 1.0e-13 * stiffness, "K_n");
    assert_close(slosh.modes[n].mass, slosh_mass, 1.0e-13 * slosh_mass, "m_n");
    assert_close(slosh.modes[n].station, 0.5 * depth + height, 1.0e-13 * depth, "h_n");
  }

  // NASA SP-106, Fig. 6.14 (p. 211), read off the graph to 0.02: inertia of the
  // liquid over that of a solid, against depth over diameter.
  for (depth_over_diameter, ratio) in [(1.0, 0.16), (2.0, 0.55), (3.0, 0.76), (5.0, 0.90)]
  {
    let h = 2.0 * depth_over_diameter;
    let solid = h * h / 12.0 + 0.25;
    assert_close(contained_liquid_inertia(1.0, h) / solid, ratio, 0.02, "Fig. 6.14");
  }

  // NASA SP-8009, Table I (p. 12): m_1 = 0.4547 m (R / h) tanh(1.841 h / R).
  let slosh = unit_cylinder::<1>(0.8);
  let printed = 0.4547 / 0.8 * (1.841f64 * 0.8).tanh();
  assert_close(slosh.modes[0].mass / slosh.liquid_mass, printed, 6.0e-4 * printed, "Table I");
}

// ---------------------------------------------------------------------------
// Domes
// ---------------------------------------------------------------------------

/// Radius of the tank at a station, from the shape and nothing else, and the
/// radius of the bulkhead inside it.
fn section(tank: &TankGeometry<f64>, x: f64) -> (f64, f64)
{
  let base = tank.lower_dome_height.max(0.0);
  let top = base + tank.barrel_length;
  let ellipse = |distance: f64, height: f64| {
    tank.radius * (1.0 - (distance / height).powi(2)).max(0.0).sqrt()
  };
  let outer = if x < base
  {
    ellipse(base - x, tank.lower_dome_height)
  }
  else if x > top
  {
    ellipse(x - top, tank.upper_dome_height)
  }
  else
  {
    tank.radius
  };
  let inner = if tank.lower_dome_height < 0.0 && x < -tank.lower_dome_height
  {
    ellipse(x, -tank.lower_dome_height)
  }
  else
  {
    0.0
  };
  (outer, inner)
}

#[test]
fn volume_level_and_centre_of_gravity_match_a_quadrature_of_the_shape()
{
  let mut random = Uniform(3);
  for _ in 0..60
  {
    let (tank, _) = random_tank(&mut random);
    let level = tank.height() * random.between(0.02, 0.98);
    let slices = 40000;
    let (mut volume, mut moment) = (0.0, 0.0);
    for i in 0..slices
    {
      let x = level * (i as f64 + 0.5) / slices as f64;
      let (outer, inner) = section(&tank, x);
      let slice = PI * (outer * outer - inner * inner) * level / slices as f64;
      volume += slice;
      moment += slice * x;
    }
    let context = format!("{tank:?} level {level}");
    // The midpoint rule leaves kinks at the rims: second order in the slice.
    assert_close(tank.volume_below(level), volume, 1.0e-6 * volume, &context);
    let surface = tank.free_surface(tank.volume_below(level));
    assert_close(surface.station, level, 1.0e-9 * tank.height(), &context);
    assert_close(surface.centroid_station, moment / volume, 1.0e-6 * tank.height(), &context);
    if surface.location != SurfaceLocation::Annulus
    {
      let (outer, inner) = section(&tank, level);
      assert_eq!(inner, 0.0);
      assert_close(surface.radius, outer, 1.0e-8, &context);
    }
  }
}

#[test]
fn a_level_outside_the_tank_counts_as_the_nearest_end()
{
  for (lower, barrel, upper) in [(0.0, 2.0, 0.0), (0.7, 2.0, 0.4), (-0.6, 2.0, 0.4)]
  {
    let tank = TankGeometry::new(1.3, lower, barrel, upper).unwrap();
    assert_eq!(tank.volume_below(0.0), 0.0);
    assert_eq!(tank.volume_below(-0.5), 0.0);
    assert_eq!(tank.volume_below(tank.height()), tank.capacity());
    assert_eq!(tank.volume_below(tank.height() + 0.5), tank.capacity());
  }
}

#[test]
fn the_surface_is_a_ring_up_to_the_apex_of_a_bulkhead()
{
  let tank = TankGeometry::new(1.3, -0.6, 2.0, 0.4).unwrap();
  for (level, location) in [
    (0.3, SurfaceLocation::Annulus),
    (0.55, SurfaceLocation::Annulus),
    (0.5999, SurfaceLocation::Annulus),
    (0.6001, SurfaceLocation::Barrel),
  ]
  {
    let surface = tank.free_surface(tank.volume_below(level));
    assert_eq!(surface.location, location, "level {level}");
    assert_close(surface.station, level, 1.0e-14, "level beside a bulkhead");
    assert_eq!(surface.radius, 1.3);
  }
}

#[test]
fn a_full_tank_balances_where_its_shape_does()
{
  // A hemisphere, whose centre is 3/8 of the radius from the rim, below a
  // barrel of two radii.
  let tank = TankGeometry::new(1.0, 1.0, 2.0, 0.0).unwrap();
  let (dome, barrel) = (2.0 / 3.0 * PI, 2.0 * PI);
  let centre = (dome * 5.0 / 8.0 + barrel * 2.0) / (dome + barrel);
  let full = LateralSlosh::<f64, 1>::evaluate(&tank, &plain_liquid(tank.capacity()));
  assert_eq!(full.surface.location, SurfaceLocation::Full);
  assert_close(full.rigid_mass_station, centre, 1.0e-15, "hemisphere and barrel");
  // Any other tank against the last drop of its void.
  for (lower, barrel, upper) in [(0.0, 1.5, 0.6), (-0.6, 1.5, 0.9), (0.3, 0.4, 0.0)]
  {
    let tank = TankGeometry::new(1.0, lower, barrel, upper).unwrap();
    let full = tank.free_surface(tank.capacity());
    let nearly = tank.free_surface(tank.capacity() * (1.0 - 1.0e-9));
    assert_eq!(full.location, SurfaceLocation::Full);
    assert!(nearly.location != SurfaceLocation::Full);
    assert_close(full.centroid_station, nearly.centroid_station, 1.0e-8, "full tank");
  }
}

#[test]
fn an_almost_empty_dome_keeps_its_digits()
{
  // V = pi R^2 b eta^2 (3 - eta) / 3 at depths down to a nanometre in a 9 m
  // tank, where a cosine formula would lose every digit.
  let tank = TankGeometry::new(RADIUS, 3.2, 10.0, 3.2).unwrap();
  for level in [1.0e-9, 1.0e-6, 1.0e-3, 0.1, 3.1999999]
  {
    let surface = tank.free_surface(tank.volume_below(level));
    if surface.location == SurfaceLocation::Empty
    {
      // Below machine epsilon times the capacity.
      assert!(level < 1.0e-6);
      continue;
    }
    assert_close(surface.station, level, 1.0e-14 * level, &format!("level {level}"));
  }
}

#[test]
fn every_output_is_continuous_where_the_surface_crosses_a_rim()
{
  let outputs = |tank: &TankGeometry<f64>, level: f64| {
    let liquid = LiquidState::with_level(tank, 1.0, 1.0e-6, 1.0, level).unwrap();
    let s = LateralSlosh::<f64, 2>::evaluate(tank, &liquid);
    let mut values = vec![
      s.rigid_mass,
      s.rigid_mass_station,
      s.rigid_mass_inertia,
      s.surface.station,
      s.surface.radius,
      s.surface.centroid_station,
      s.equivalent_depth,
      s.viscous_group_coefficient,
      s.minimum_axial_acceleration,
    ];
    for m in s.modes
    {
      values.extend([
        m.mass,
        m.station,
        m.frequency_squared_per_acceleration,
        m.wave_height_per_displacement,
        m.viscous_damping_factor,
      ]);
    }
    values
  };
  let tank = TankGeometry::new(1.0, 0.7, 2.0, 0.6).unwrap();
  for rim in [0.7, 2.7]
  {
    let step = 1.0e-8;
    let (below, above) = (outputs(&tank, rim - step), outputs(&tank, rim + step));
    for i in 0..below.len()
    {
      assert_close(below[i], above[i], 1.0e-6, &format!("rim {rim}, output {i}"));
    }
  }
}

#[test]
fn rigid_body_totals_are_continuous_at_the_apex_of_a_bulkhead()
{
  // The slosh masses appear there, but the regime rules the springs out on
  // both sides, and held masses make up the same rigid body.
  let tank = TankGeometry::new(1.0, -0.6, 3.0, 0.5).unwrap();
  let totals = |level: f64| {
    let liquid = LiquidState::with_level(&tank, 1.0, 0.0, 0.0, level).unwrap();
    let s = LateralSlosh::<f64, 2>::evaluate(&tank, &liquid);
    assert_eq!(s.regime(9.8, 0.0), SloshRegime::BulkheadNearSurface);
    (
      s.modes.iter().map(|m| m.mass).sum::<f64>() + s.rigid_mass,
      s.modes.iter().map(|m| m.mass * m.station).sum::<f64>()
        + s.rigid_mass * s.rigid_mass_station,
      total_inertia_about_bottom(&s),
    )
  };
  let (below, above) = (totals(0.6 - 1.0e-9), totals(0.6 + 1.0e-9));
  assert_close(below.0, above.0, 1.0e-7, "mass");
  assert_close(below.1, above.1, 1.0e-7, "first moment");
  assert_close(below.2, above.2, 1.0e-7, "inertia");
}

#[test]
fn slosh_masses_over_lambda_sum_to_the_moment_of_the_surface_in_domes_too()
{
  // Eq. (27): sum m_n / lambda_n = rho pi r_s^4 / 4, up to the eight modes'
  // share 1 - 8 D_8.
  for (lower, barrel, upper, level) in
    [(1.0, 0.0, 1.0, 0.4), (0.7, 2.0, 0.7, 1.9), (0.7, 2.0, 0.7, 3.1), (-0.5, 2.0, 0.3, 1.4)]
  {
    let slosh = unit_tank::<8>(lower, barrel, upper, level);
    let sum: f64 =
      slosh.modes.iter().map(|m| m.mass / m.frequency_squared_per_acceleration).sum();
    let expected = PI * slosh.surface.radius.powi(4) / 4.0 * (1.0 - 8.0 * INERTIA_TAIL_SHALLOW);
    assert_close(sum, expected, 1.0e-13 * expected, &format!("level {level}"));
  }
}

#[test]
fn domed_tanks_agree_with_the_direct_solution_within_the_stated_error()
{
  // Ritz solution of the boundary-value problem with harmonic polynomials,
  // mpmath 1.3.0, 60 digits, order 30 to 40, checked with spectral elements
  // (NumPy 2.5.5, SciPy 1.18.1; converged to 1e-7), which corrected the last
  // digit or two of 1.2490, 4.0658 and 3.9593. R = rho = 1. Columns: lower dome,
  // barrel, upper dome, level; lambda_1, m_1 / m, x_1; allowed error of
  // lambda_1 (relative), of m_1 / m and of x_1 (absolute). Note, section 11.4.
  let cases = [
    // Half-full sphere.
    (1.0, 0.0, 1.0, 1.0, 1.560157, 0.579693, 0.359039, 0.008, 0.007, 0.05),
    (0.7071067811865476, 4.0, 0.0, 0.7071067811865476, 1.3443, 0.7075, f64::NAN, 0.042, 0.033, 0.0),
    (0.7071067811865476, 4.0, 0.0, 1.2071067811865476, 1.7526, 0.4455, f64::NAN, 0.008, 0.004, 0.0),
    (0.5, 4.0, 0.0, 0.5, 1.0840, 0.8079, f64::NAN, 0.072, 0.063, 0.0),
    (1.0, 4.0, 0.0, 0.5, 1.2077, 0.8137, f64::NAN, 0.067, 0.063, 0.0),
    // Just inside the reported range over an inverted dome.
    (-0.5, 4.0, 1.0, 0.7501, 1.0591, 0.6242, f64::NAN, 0.123, 0.080, 0.0),
    (-1.0, 5.0, 1.0, 1.2501, 1.2490, 0.5253, f64::NAN, 0.167, 0.092, 0.0),
    (-0.7071067811865476, 4.0, 1.0, 1.2071067811865476, 1.5294, 0.5126, f64::NAN, 0.054, 0.029, 0.0),
    // Upper dome: r_s = 0.6 R in a full-size tank, and spheres.
    (0.7071067811865476, 3.0, 0.7071067811865476, 4.272792206135786, 4.0658, 0.0315, f64::NAN, 0.009, 0.002, 0.0),
    (1.0, 0.0, 1.0, 1.6, 2.686391, 0.22222, 0.62775, 0.002, 0.006, 0.11),
    (1.0, 0.0, 1.0, 1.8, 3.9593, 0.0936, f64::NAN, 0.020, 0.007, 0.0),
  ];
  for (lower, barrel, upper, level, lambda, share, station, by_lambda, by_share, by_station) in cases
  {
    let slosh = unit_tank::<1>(lower, barrel, upper, level);
    let mode = slosh.modes[0];
    let context = format!("dome {lower}, barrel {barrel}, upper {upper}, level {level}");
    assert!(slosh.equal_volume_approximation);
    assert_eq!(slosh.regime(1.0, 0.0), SloshRegime::Linear, "{context}");
    assert_close(mode.frequency_squared_per_acceleration, lambda, by_lambda * lambda, &context);
    assert_close(mode.mass / slosh.liquid_mass, share, by_share, &context);
    if station.is_finite()
    {
      assert_close(mode.station, station, by_station, &context);
    }
  }
}

#[test]
fn a_wave_in_a_dome_is_measured_by_the_radius_of_the_surface()
{
  let tank = TankGeometry::new(RADIUS, 3.0, 12.0, 3.0).unwrap();
  let axial = 2.0;
  for (level, relative_radius_squared) in [(1.0, 5.0 / 9.0), (17.2, 104.0 / 225.0)]
  {
    let liquid = LiquidState::with_level(&tank, OXYGEN.0, OXYGEN.1, OXYGEN.2, level).unwrap();
    let slosh = LateralSlosh::<f64, 3>::evaluate(&tank, &liquid);
    let radius = RADIUS * f64::sqrt(relative_radius_squared);
    assert_close(slosh.surface.radius, radius, 1.0e-13, "ellipse");
    let depth_over_radius = slosh.equivalent_depth / radius;
    let damping = slosh.viscous_damping(axial);
    // (nu^2 / (r^3 a))^(1/4), eq. (51).
    let group = (OXYGEN.1 * OXYGEN.1 / (radius.powi(3) * axial)).powf(0.25);
    for (n, mode) in slosh.modes.iter().enumerate()
    {
      // A steady lateral acceleration A moves every mass by -A / (a lambda_n)
      // and tilts the surface by A / a. Mode n has the share 2 / (xi_n^2 - 1)
      // of the height at the wall, eq. (33).
      let root = LATERAL_MODE_ROOTS[n];
      let height = mode.wave_height_per_displacement / mode.frequency_squared_per_acceleration;
      assert_close(
        height, 2.0 * radius / (root * root - 1.0), 1.0e-13, "share of a steady tilt");
      let factor = if n == 0
      {
        measured_fundamental_damping_factor(depth_over_radius)
      }
      else
      {
        laminar_damping_factor(root, depth_over_radius)
      };
      assert_close(damping[n].damping_ratio, group * factor, 1.0e-13 * group, "viscous damping");
    }
    let bond = OXYGEN.0 * slosh.minimum_axial_acceleration * radius * radius / OXYGEN.2;
    assert_close(bond, 100.0, 1.0e-11, "Bond number at the limit");
  }
}

#[test]
fn liquid_in_a_dome_below_counts_with_its_volume()
{
  // Eq. (45): a column as wide as the barrel that holds the same volume. A dome
  // of 3 m counts as 2 m of it, so a level of 6 m makes a column of 5 m.
  let tank = TankGeometry::new(RADIUS, 3.0, 12.0, 0.0).unwrap();
  let liquid = LiquidState::with_level(&tank, OXYGEN.0, OXYGEN.1, OXYGEN.2, 6.0).unwrap();
  let slosh = LateralSlosh::<f64, 1>::evaluate(&tank, &liquid);
  assert_eq!(slosh.liquid_mass, liquid.mass);
  assert_close(slosh.equivalent_depth, 5.0, 1.0e-14, "column");
  let ring = RingBaffle::new(&tank, 4.0, 0.3).unwrap();
  let expected = ring_damping(RADIUS, 5.0, 2.0, 0.3, 0.5);
  let actual = slosh.ring_baffle_damping(&[ring], 0.5);
  assert!(expected.damping_ratio > 0.0);
  assert_close(actual.damping_ratio, expected.damping_ratio, 1.0e-16, "ring 2 m deep");
  let [lower, upper] = slosh.rigid_mass_particle_stations();
  assert!(lower < slosh.rigid_mass_station && slosh.rigid_mass_station < upper);
}

#[test]
fn a_shallow_layer_in_a_bowl_is_fifteen_per_cent_slow()
{
  // Exact: the layer slides as a pendulum as long as the radius of curvature
  // R^2 / b of the apex. The model has xi^2 / 4 of that lambda.
  let dome = 0.6;
  let slosh = unit_tank::<1>(dome, 1.0, 0.0, 1.0e-6);
  let ratio = slosh.modes[0].frequency_squared_per_acceleration / dome;
  assert_close(ratio, LATERAL_MODE_ROOTS[0].powi(2) / 4.0, 1.0e-5, "xi^2 / 4");
  assert!(ratio > 0.847 && ratio < 1.0);
}

#[test]
fn a_narrowed_surface_tends_to_a_small_opening_in_a_lid()
{
  // Roots of the ice-fishing problem for a circular hole, azimuthal order 1:
  // arXiv 2111.10727, Table 2, infinite Bond number.
  for (mode, value) in [(0, 2.7548), (1, 5.8921), (2, 9.0329)]
  {
    let opening = LATERAL_MODE_ROOTS[mode] * constriction_factor(mode, 0.0);
    assert_close(opening, value, 2.3e-3 * value, "small opening");
    assert_eq!(constriction_factor(mode, 1.0), 1.0);
  }
}

#[test]
fn only_an_upright_cylinder_is_marked_exact()
{
  assert!(!unit_cylinder::<1>(1.0).equal_volume_approximation);
  // A flat bottom with the surface in the barrel stays exact under any roof.
  assert!(!unit_tank::<1>(0.0, 2.0, 0.5, 1.0).equal_volume_approximation);
  assert!(unit_tank::<1>(0.0, 2.0, 0.5, 2.2).equal_volume_approximation);
  assert!(unit_tank::<1>(0.5, 2.0, 0.0, 1.5).equal_volume_approximation);
  assert!(unit_tank::<1>(-0.5, 2.0, 0.0, 1.5).equal_volume_approximation);
  assert!(!unit_tank::<1>(0.0, 2.0, 0.0, 2.0).equal_volume_approximation);
  assert!(unit_tank::<1>(0.0, 2.0, 0.5, 2.5).equal_volume_approximation);
}

// ---------------------------------------------------------------------------
// Damping
// ---------------------------------------------------------------------------

#[test]
fn laminar_damping_is_the_dissipation_in_the_stokes_layer()
{
  // Quadrature of (rho / 2) sqrt(nu omega / 2) U^2 over the wetted wall and the
  // bottom for phi = J1(xi r) / J1(xi) cos(theta) cosh(xi x) / cosh(xi h), with
  // R = rho = a = nu = 1, and of the energy on the surface.
  let steps = 2000;
  for n in 0..3
  {
    let xi = LATERAL_MODE_ROOTS[n];
    let edge = bessel_j(1, xi);
    for depth in [0.3, 0.7, 1.6]
    {
      let simpson = |upper: f64, f: &dyn Fn(f64) -> f64| {
        let step = upper / steps as f64;
        let mut sum = f(0.0) + f(upper);
        for i in 1..steps
        {
          sum += f(i as f64 * step) * if i % 2 == 1 { 4.0 } else { 2.0 };
        }
        sum * step / 3.0
      };
      let cosh = (xi * depth).cosh();
      // Wall: phi_theta = -sin cosh, phi_x = xi cos sinh; both average 1/2.
      let wall = PI
        * simpson(depth, &|x| {
          ((xi * x).cosh() / cosh).powi(2) + (xi * (xi * x).sinh() / cosh).powi(2)
        });
      let bottom = PI
        * simpson(1.0, &|r| {
          let slope = xi * bessel_j1_derivative(xi * r) / edge;
          let swirl =
            if r == 0.0 { 0.5 * xi / edge } else { bessel_j(1, xi * r) / (r * edge) };
          (slope * slope + swirl * swirl) * r
        })
        / (cosh * cosh);
      let lambda = xi * (xi * depth).tanh();
      let surface = PI * simpson(1.0, &|r| (bessel_j(1, xi * r) / edge).powi(2) * r);
      let frequency = lambda.sqrt();
      let power = 0.5 * (0.5 * frequency).sqrt() * (wall + bottom);
      let energy = 0.5 * lambda * surface;
      let expected = power / (2.0 * frequency * energy);
      let actual = laminar_damping_factor(xi, depth);
      // Simpson's rule itself is off by 2e-10 here.
      assert_close(actual, expected, 3.0e-10 * expected, &format!("mode {n}, depth {depth}"));
    }
  }
}

#[test]
fn viscous_damping_has_its_published_deep_values()
{
  // NASA SP-106, p. 111: 0.56 in Miles' theory; Eq. (4.8b): 4.98 / (2 pi).
  assert_close(laminar_damping_factor(LATERAL_MODE_ROOTS[0], 30.0), 0.56, 0.005, "theory");
  let deep = 4.98 / (2.0 * PI);
  assert_close(measured_fundamental_damping_factor(30.0), deep, 1.0e-12, "experiment");
  // Eq. (4.8a) at h = R, by hand: 1 + 0.318 / sinh(1.84).
  let factor = deep * (1.0 + 0.318 / 1.84f64.sinh());
  assert_close(measured_fundamental_damping_factor(1.0), factor, 1.0e-15, "h = R");
  // Overflow of the hyperbolic functions must not reach the result.
  assert!(measured_fundamental_damping_factor(1.0e4f64).is_finite());
  assert!(laminar_damping_factor(LATERAL_MODE_ROOTS[7], 1.0e4f64).is_finite());
}

#[test]
fn viscous_damping_over_a_spherical_bottom_is_near_the_measurements()
{
  // NASA SP-106, Fig. 4.5 (p. 111), read off the graph: decrement of a cylinder
  // with a spherical bottom over 4.98 times the viscous group, against the
  // depth above the lowest point. The model is within 22 %.
  let measured = [
    (0.232, 4.50), (0.363, 2.90), (0.474, 2.12), (0.607, 1.51), (0.740, 1.27), (0.861, 1.11),
    (1.006, 1.05), (1.117, 1.03), (1.333, 1.01), (1.534, 1.00), (1.808, 0.99),
  ];
  let tank = TankGeometry::new(1.0, 1.0, 4.0, 0.0).unwrap();
  for (level, factor) in measured
  {
    let liquid = LiquidState::with_level(&tank, 1.0, 1.0e-6, 0.0, level).unwrap();
    let slosh = LateralSlosh::<f64, 1>::evaluate(&tank, &liquid);
    let decrement = 2.0 * PI * slosh.viscous_damping(1.0)[0].damping_ratio;
    let model = decrement / (4.98 * viscous_group(1.0e-6, 1.0, 1.0));
    assert_close(model, factor, 0.225 * factor, &format!("level {level}"));
  }
}

#[test]
fn ring_damping_is_the_power_of_the_drag_over_the_energy()
{
  // Quadrature over a period and the circumference of (rho / 2) C_D |U|^3 on
  // the ring, with C_D = 15 K^(-1/2), against the energy of the slosh mass.
  let (radius, depth, submergence, width, height) = (RADIUS, 6.0, 1.3, 0.35, 0.6);
  let a = 11.0;
  let xi = LATERAL_MODE_ROOTS[0];
  let lambda = frequency_squared_per_acceleration(xi, radius, depth);
  let frequency = (a * lambda).sqrt();
  let decay = (xi * (depth - submergence) / radius).sinh() / (xi * depth / radius).sinh();
  assert_close(vertical_flow_decay(radius, depth, submergence), decay, 1.0e-14, "eq. (54)");
  let velocity = frequency * height * decay;
  let area_fraction = 1.0 - (1.0 - width / radius).powi(2);
  let period_parameter = velocity * (2.0 * PI / frequency) / (area_fraction * radius);
  let drag_coefficient = 15.0 / period_parameter.sqrt();
  let steps = 2000;
  let mean_cube: f64 = (0..steps)
    .map(|i| (2.0 * PI * (i as f64 + 0.5) / steps as f64).cos().abs().powi(3))
    .sum::<f64>()
    / steps as f64;
  let area = area_fraction * PI * radius * radius;
  let power = 0.5 * drag_coefficient * area * velocity.powi(3) * mean_cube * mean_cube;
  let displacement = height / wave_height_per_displacement(xi, radius, lambda);
  let energy =
    0.5 * slosh_volume(xi, radius, lambda) * (frequency * displacement).powi(2);
  let expected = power / (2.0 * frequency * energy);
  let actual = ring_damping(radius, depth, submergence, width, height);
  assert_close(actual.damping_ratio, expected, 1.0e-6 * expected, "eq. (56)");
  assert!(actual.within_tested_range, "K = {period_parameter}, C_1 = {area_fraction}");
}

#[test]
fn ring_damping_reduces_to_the_formula_of_miles_in_deep_liquid()
{
  // NASA SP-106, Eq. (4.16) (p. 123), with its rounded 2.83 and 4.6.
  let (submergence, width, height) = (0.3, 0.1, 0.1);
  let area_fraction = width * (2.0 - width);
  let miles = 2.83
    * (-4.6f64 * submergence).exp()
    * f64::powf(area_fraction, 1.5)
    * f64::sqrt(height);
  let deep = ring_damping(1.0, 10.0, submergence, width, height).damping_ratio;
  assert_close(deep, miles, 7.0e-3 * miles, "deep liquid");
  // Near the bottom the vertical flow dies out and so does the damping.
  let shallow = ring_damping(1.0, 0.5, submergence, width, height).damping_ratio;
  assert!(shallow < 0.6 * deep, "{shallow} against {deep}");
}

#[test]
fn rings_count_only_where_the_theory_applies()
{
  let tank = TankGeometry::new(RADIUS, 3.0, 15.0, 3.0).unwrap();
  let liquid = LiquidState::with_level(&tank, OXYGEN.0, OXYGEN.1, OXYGEN.2, 12.0).unwrap();
  let slosh = LateralSlosh::<f64, 2>::evaluate(&tank, &liquid);
  let ring = |station: f64| RingBaffle::new(&tank, station, 0.3).unwrap();
  let height = 0.5;
  let covered = slosh.ring_baffle_damping(&[ring(11.0)], height);
  assert!(covered.damping_ratio > 0.0 && covered.within_tested_range);
  // At the surface and above it: no credit, and not tested.
  for station in [11.7, 12.0, 13.0]
  {
    let estimate = slosh.ring_baffle_damping(&[ring(station)], height);
    assert_eq!(estimate.damping_ratio, 0.0);
    assert!(!estimate.within_tested_range);
  }
  // Two rings add up.
  let second = slosh.ring_baffle_damping(&[ring(10.0)], height);
  let both = slosh.ring_baffle_damping(&[ring(11.0), ring(10.0)], height);
  assert_close(
    both.damping_ratio, covered.damping_ratio + second.damping_ratio, 1.0e-16, "sum of rings");
  // One ring outside the range is enough to leave it, in either order.
  for rings in [[ring(11.7), ring(11.0)], [ring(11.0), ring(11.7)]]
  {
    let mixed = slosh.ring_baffle_damping(&rings, height);
    assert_eq!(mixed.damping_ratio, covered.damping_ratio);
    assert!(!mixed.within_tested_range);
  }
  // No rings: zero, and nothing is extrapolated.
  let none = slosh.ring_baffle_damping(&[], height);
  assert_eq!(none, DampingEstimate { damping_ratio: 0.0, within_tested_range: true });
  // The surface in a dome.
  let liquid = LiquidState::with_level(&tank, OXYGEN.0, OXYGEN.1, OXYGEN.2, 19.0).unwrap();
  let slosh = LateralSlosh::<f64, 2>::evaluate(&tank, &liquid);
  let estimate = slosh.ring_baffle_damping(&[ring(16.0)], height);
  assert_eq!(estimate, DampingEstimate { damping_ratio: 0.0, within_tested_range: false });
  // Very small waves lie below the tested period parameter, wide rings above
  // the tested area.
  assert!(!ring_damping(RADIUS, 9.0, 1.0, 0.3, 0.01).within_tested_range);
  assert!(!ring_damping(RADIUS, 9.0, 1.0, 0.7, 0.9).within_tested_range);
}

#[test]
fn a_ring_needs_its_width_and_the_wave_height_on_both_sides()
{
  for below_the_surface in [true, false]
  {
    // `gap` is the distance to the surface, or to the bottom.
    let counts = |gap: f64, width: f64, height: f64| {
      let submergence = if below_the_surface { gap } else { 2.0 - gap };
      ring_damping(1.0, 2.0, submergence, width, height).damping_ratio > 0.0
    };
    assert!(counts(0.201, 0.2, 0.1) && !counts(0.199, 0.2, 0.1), "width");
    assert!(counts(0.201, 0.1, 0.2) && !counts(0.199, 0.1, 0.2), "wave height");
  }
}

/// Viscous group 4.0e-4 to 2.1e-2, period parameter 2 to 20, a quarter of the
/// section: note, section 16.
#[test]
fn the_tested_ranges_end_where_the_data_end()
{
  // With R = a = 1 the viscous group is the square root of the viscosity.
  let tank = TankGeometry::upright_cylinder(1.0, 4.0).unwrap();
  let tested = |group: f64| {
    let liquid = LiquidState::with_level(&tank, 1.0, group * group, 0.0, 3.0).unwrap();
    LateralSlosh::<f64, 1>::evaluate(&tank, &liquid).viscous_damping(1.0)[0].within_tested_range
  };
  assert!(!tested(3.9e-4) && tested(4.1e-4) && tested(2.0e-2) && !tested(2.2e-2));

  // K = 2 pi z f / (C_1 R), with f = sinh(xi (h - d)) / sinh(xi h).
  let (depth, submergence) = (3.0, 0.3);
  let root = LATERAL_MODE_ROOTS[0];
  let flow = (root * (depth - submergence)).sinh() / (root * depth).sinh();
  let width = 0.025;
  let area = width * (2.0 - width);
  let at_period = |period: f64| {
    let height = period * area / (2.0 * PI * flow);
    assert!(height < submergence);
    ring_damping(1.0, depth, submergence, width, height).within_tested_range
  };
  assert!(!at_period(1.99) && at_period(2.01) && at_period(19.9) && !at_period(20.1));

  // C_1 = (w / R)(2 - w / R) = 1/4 at w / R = 1 - sqrt(3) / 2.
  let widest = 1.0 - 0.75f64.sqrt();
  let at_width =
    |width: f64| ring_damping(1.0, depth, submergence, width, 0.25).within_tested_range;
  assert!(at_width(0.999 * widest) && !at_width(1.001 * widest));
}

/// The wave height of a running simulation is `sum w_n delta_n`: it changes
/// sign twice per cycle, and it is not a number once a run has diverged.
#[test]
fn ring_damping_is_even_in_the_wave_height_and_always_a_number()
{
  let damping = |height: f64| ring_damping(RADIUS, 9.0, 1.0, 0.3, height);
  assert!(damping(0.5).damping_ratio > 0.0);
  for height in [0.0, 0.01, 0.5, 0.999, 1.001, 7.0]
  {
    assert_eq!(damping(-height), damping(height), "wave height {height}");
  }
  for height in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY]
  {
    assert_eq!(
      damping(height),
      DampingEstimate { damping_ratio: 0.0, within_tested_range: false },
      "wave height {height}");
  }
}

#[test]
fn damping_of_a_nine_metre_oxygen_tank_is_reported_as_an_extrapolation()
{
  let tank = TankGeometry::upright_cylinder(RADIUS, 20.0).unwrap();
  let liquid = LiquidState::with_level(&tank, OXYGEN.0, OXYGEN.1, OXYGEN.2, 10.0).unwrap();
  let slosh = LateralSlosh::<f64, 2>::evaluate(&tank, &liquid);
  let estimates = slosh.viscous_damping(STANDARD_GRAVITY);
  assert!(!estimates[0].within_tested_range && !estimates[1].within_tested_range);
  assert_close(estimates[0].damping_ratio, 6.0e-5, 1.0e-6, "note, section 12.1");
  // Water in a tank of radius 38.1 cm is a point of the data.
  let tank = TankGeometry::upright_cylinder(0.381, 2.0).unwrap();
  let liquid = LiquidState::with_level(&tank, 1000.0, 0.929e-6, 0.072, 1.0).unwrap();
  let slosh = LateralSlosh::<f64, 2>::evaluate(&tank, &liquid);
  let estimates = slosh.viscous_damping(STANDARD_GRAVITY);
  assert!(estimates[0].within_tested_range && !estimates[1].within_tested_range);
}

// ---------------------------------------------------------------------------
// The spring at an instant, and when there is none
// ---------------------------------------------------------------------------

#[test]
fn springs_follow_the_axial_acceleration()
{
  let tank = TankGeometry::upright_cylinder(RADIUS, 20.0).unwrap();
  let liquid = LiquidState::with_level(&tank, OXYGEN.0, OXYGEN.1, OXYGEN.2, 10.0).unwrap();
  let mut slosh = LateralSlosh::<f64, 2>::evaluate(&tank, &liquid);
  slosh.modes[0].baffle_damping_ratio = 0.02;
  let (slow, fast) = (slosh.springs(5.0, 0.0).unwrap(), slosh.springs(20.0, 0.0).unwrap());
  for n in 0..2
  {
    let mode = slosh.modes[n];
    let omega = (5.0 * mode.frequency_squared_per_acceleration).sqrt();
    assert_close(slow[n].natural_frequency, omega, 1.0e-15 * omega, "frequency");
    assert_close(slow[n].stiffness, mode.mass * omega * omega, 1.0e-10, "stiffness");
    assert_close(
      slow[n].damping, 2.0 * slow[n].damping_ratio * mode.mass * omega, 1.0e-10, "damping");
    assert_close(fast[n].stiffness, 4.0 * slow[n].stiffness, 1.0e-9, "proportional to a");
    let viscous = |spring: &SloshSpring<f64>| spring.damping_ratio - mode.baffle_damping_ratio;
    let ratio = viscous(&slow[n]) / viscous(&fast[n]);
    assert_close(ratio, 2f64.sqrt(), 1.0e-11, "viscous part as a^(-1/4)");
  }
  // 0.319 Hz at 1 g: note, section 16.
  let hertz = slosh.springs(STANDARD_GRAVITY, 0.0).unwrap()[0].natural_frequency / (2.0 * PI);
  assert_close(hertz, 0.319, 5.0e-4, "frequency at 1 g");
}

#[test]
fn a_free_oscillation_with_the_reported_spring_has_the_reported_frequency_and_decay()
{
  // m d'' + c d' + k d = 0 with a classical Runge-Kutta step, one period.
  let tank = TankGeometry::upright_cylinder(RADIUS, 20.0).unwrap();
  let liquid = LiquidState::with_level(&tank, OXYGEN.0, OXYGEN.1, OXYGEN.2, 10.0).unwrap();
  let mut slosh = LateralSlosh::<f64, 1>::evaluate(&tank, &liquid);
  slosh.modes[0].baffle_damping_ratio = 0.05;
  let spring = slosh.springs(STANDARD_GRAVITY, 0.0).unwrap()[0];
  let mass = slosh.modes[0].mass;
  let zeta = spring.damping_ratio;
  let period = 2.0 * PI / (spring.natural_frequency * (1.0 - zeta * zeta).sqrt());
  let rate = |[x, v]: [f64; 2]| [v, -(spring.stiffness * x + spring.damping * v) / mass];
  let steps = 2000;
  let step = period / steps as f64;
  let mut state = [1.0, 0.0];
  for _ in 0..steps
  {
    let add = |s: [f64; 2], k: [f64; 2], h: f64| [s[0] + h * k[0], s[1] + h * k[1]];
    let k1 = rate(state);
    let k2 = rate(add(state, k1, 0.5 * step));
    let k3 = rate(add(state, k2, 0.5 * step));
    let k4 = rate(add(state, k3, step));
    for i in 0..2
    {
      state[i] += step / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
  }
  let decrement = 2.0 * PI * zeta / (1.0 - zeta * zeta).sqrt();
  assert_close(state[0], (-decrement).exp(), 1.0e-10, "amplitude after a period");
  assert_close(state[1], 0.0, 1.0e-10, "at rest after a period");
}

#[test]
fn no_spring_is_returned_when_the_liquid_is_not_settled()
{
  let tank = TankGeometry::new(RADIUS, 3.0, 15.0, 3.0).unwrap();
  let liquid = LiquidState::with_level(&tank, OXYGEN.0, OXYGEN.1, OXYGEN.2, 12.0).unwrap();
  let slosh = LateralSlosh::<f64, 2>::evaluate(&tank, &liquid);
  // Coast, reversed acceleration, a number that is none.
  for axial in [0.0, -0.0, -1.0e-9, -9.8, f64::NEG_INFINITY, f64::INFINITY, f64::NAN]
  {
    assert_eq!(slosh.springs(axial, 0.0), Err(SloshRegime::Unsettled), "a = {axial}");
  }
  // Bond number 100: note, section 13.
  let limit = slosh.minimum_axial_acceleration;
  assert_close(limit, 5.7e-5, 0.02e-5, "oxygen in a 9 m tank");
  let bond = OXYGEN.0 * limit * RADIUS * RADIUS / OXYGEN.2;
  assert_close(bond, BOND_NUMBER_LIMIT, 1.0e-12, "Bond number at the limit");
  assert_eq!(slosh.springs(0.999 * limit, 0.0), Err(SloshRegime::CapillaryInfluenced));
  assert!(slosh.springs(1.001 * limit, 0.0).is_ok());
  // Belly flop: the lateral acceleration tilts the surface.
  let axial = 2.0;
  let tilt = SURFACE_TILT_LIMIT * axial;
  for sign in [-1.0, 1.0]
  {
    assert!(slosh.springs(axial, sign * tilt).is_ok());
    assert_eq!(slosh.springs(axial, sign * 1.001 * tilt), Err(SloshRegime::LargeSurfaceTilt));
  }
  assert_eq!(slosh.springs(axial, f64::NAN), Err(SloshRegime::LargeSurfaceTilt));
}

#[test]
fn no_spring_is_returned_without_a_free_surface_or_near_a_bulkhead()
{
  let tank = TankGeometry::new(RADIUS, -2.0, 15.0, 3.0).unwrap();
  let evaluate = |mass: f64| {
    let liquid = LiquidState { density: 422.0, ..plain_liquid(mass) };
    LateralSlosh::<f64, 2>::evaluate(&tank, &liquid)
  };
  let capacity = 422.0 * tank.capacity();
  for mass in [0.0, -1.0, 1.0e-17 * capacity, capacity, 1.5 * capacity]
  {
    let slosh = evaluate(mass);
    assert_eq!(slosh.springs(9.8, 0.0), Err(SloshRegime::NoFreeSurface), "mass {mass}");
    assert!(slosh.modes.iter().all(|m| m.mass == 0.0));
  }
  // A full tank is a rigid body with the inertia of enclosed liquid.
  let full = evaluate(capacity);
  assert_eq!(full.rigid_mass, capacity);
  assert!(full.rigid_mass_inertia > 0.0);

  let clearance = BULKHEAD_CLEARANCE_LIMIT * RADIUS;
  let regime = |level: f64| {
    let liquid = LiquidState::with_level(&tank, 422.0, 0.0, 0.0, level).unwrap();
    LateralSlosh::<f64, 2>::evaluate(&tank, &liquid).regime(9.8, 0.0)
  };
  assert_eq!(regime(1.0), SloshRegime::BulkheadNearSurface);
  assert_eq!(regime(2.0 + 0.999 * clearance), SloshRegime::BulkheadNearSurface);
  assert_eq!(regime(2.0 + 1.001 * clearance), SloshRegime::Linear);
}

/// The limits of the note, section 13, in a 9 m tank and in numbers.
#[test]
fn the_model_ends_at_a_quarter_radius_of_clearance_and_a_slope_of_one_in_four()
{
  let tank = TankGeometry::new(RADIUS, -2.0, 15.0, 0.0).unwrap();
  let at_clearance = |clearance: f64| {
    let liquid = LiquidState::with_level(&tank, 422.0, 0.0, 0.0, 2.0 + clearance).unwrap();
    LateralSlosh::<f64, 2>::evaluate(&tank, &liquid)
  };
  assert_eq!(at_clearance(1.12).regime(10.0, 0.0), SloshRegime::BulkheadNearSurface);
  assert_eq!(at_clearance(1.13).regime(10.0, 0.0), SloshRegime::Linear);
  let slosh = at_clearance(6.0);
  for sign in [-1.0, 1.0]
  {
    assert_eq!(slosh.regime(10.0, 2.49 * sign), SloshRegime::Linear);
    assert_eq!(slosh.regime(10.0, 2.51 * sign), SloshRegime::LargeSurfaceTilt);
  }
}

#[test]
fn a_mass_that_is_not_a_number_never_gives_a_spring()
{
  let tank = TankGeometry::new(RADIUS, 3.0, 15.0, 3.0).unwrap();
  let liquid = LiquidState { surface_tension: 0.013, ..plain_liquid(f64::NAN) };
  let slosh = LateralSlosh::<f64, 1>::evaluate(&tank, &liquid);
  assert!(slosh.springs(9.8, 0.0).is_err());
  let still = LiquidState { surface_tension: 0.0, ..liquid };
  let slosh = LateralSlosh::<f64, 1>::evaluate(&tank, &still);
  assert!(slosh.springs(9.8, 0.0).is_err());
  let unknown_tension = LiquidState { surface_tension: f64::NAN, ..plain_liquid(500.0) };
  let slosh = LateralSlosh::<f64, 1>::evaluate(&tank, &unknown_tension);
  assert_eq!(slosh.regime(9.8, 0.0), SloshRegime::CapillaryInfluenced);
}

// ---------------------------------------------------------------------------
// Extremes, precision, validation
// ---------------------------------------------------------------------------

fn all_finite<T: cosmos_numerical::field::RealField, const MODES: usize>(
  s: &LateralSlosh<T, MODES>,
) -> bool
{
  let stations = s.rigid_mass_particle_stations();
  [
    s.rigid_mass, s.rigid_mass_station, s.rigid_mass_inertia, s.liquid_mass, s.equivalent_depth,
    s.viscous_group_coefficient, s.minimum_axial_acceleration, s.surface.station,
    s.surface.radius, s.surface.centroid_station, stations[0], stations[1],
  ]
  .iter()
  .all(|x| x.is_finite())
    && s.modes.iter().all(|m| {
      m.mass.is_finite()
        && m.station.is_finite()
        && m.frequency_squared_per_acceleration.is_finite()
        && m.wave_height_per_displacement.is_finite()
        && m.viscous_damping_factor.is_finite()
        && m.mass >= T::zero()
        && m.frequency_squared_per_acceleration >= T::zero()
    })
}

#[test]
fn extreme_tanks_and_fills_give_finite_numbers()
{
  let shapes = [
    (1.0e-3, 0.0, 1.0e3, 0.0),
    (1.0e3, 0.0, 1.0e-3, 0.0),
    (4.5, 1.0e-6, 10.0, 1.0e-6),
    (4.5, 450.0, 0.0, 450.0),
    (4.5, -10.0, 10.0, 0.0),
    (4.5, 0.0, 0.0, 1.0e-3),
  ];
  for (radius, lower, barrel, upper) in shapes
  {
    let tank = TankGeometry::new(radius, lower, barrel, upper).unwrap();
    let single =
      TankGeometry::new(radius as f32, lower as f32, barrel as f32, upper as f32).unwrap();
    for fill in [0.0, 1.0e-15, 1.0e-9, 1.0e-3, 0.3, 0.5, 0.999, 1.0 - 1.0e-9, 1.0 - 1.0e-15, 1.0]
    {
      let mass = fill * tank.capacity() * OXYGEN.0;
      let liquid = LiquidState {
        density: OXYGEN.0,
        kinematic_viscosity: OXYGEN.1,
        surface_tension: OXYGEN.2,
        mass,
      };
      let slosh = LateralSlosh::<f64, 8>::evaluate(&tank, &liquid);
      assert!(all_finite(&slosh), "{tank:?}, fill {fill}: {slosh:?}");
      let liquid = LiquidState {
        density: OXYGEN.0 as f32,
        kinematic_viscosity: OXYGEN.1 as f32,
        surface_tension: OXYGEN.2 as f32,
        mass: mass as f32,
      };
      let slosh = LateralSlosh::<f32, 8>::evaluate(&single, &liquid);
      assert!(all_finite(&slosh), "f32: {single:?}, fill {fill}: {slosh:?}");
    }
  }
}

#[test]
fn single_precision_agrees_with_double()
{
  // Relative to the scales mass, height plus radius, and mass times radius
  // squared plus height squared: a few hundred units of f32 round-off.
  let mut random = Uniform(4);
  for _ in 0..2000
  {
    let (tank, _) = random_tank(&mut random);
    let fill = random.between(0.05, 0.95);
    let single = TankGeometry::new(
      tank.radius as f32,
      tank.lower_dome_height as f32,
      tank.barrel_length as f32,
      tank.upper_dome_height as f32,
    );
    // An inverted dome as tall as its barrel can round to taller.
    let Ok(single) = single else { continue };
    let mass = fill * tank.capacity() * OXYGEN.0;
    let (density, viscosity, tension) = OXYGEN;
    let double_liquid = LiquidState::with_mass(&tank, density, viscosity, tension, mass).unwrap();
    let single_liquid = LiquidState::with_mass(
      &single, density as f32, viscosity as f32, tension as f32, mass as f32).unwrap();
    let double = LateralSlosh::<f64, 3>::evaluate(&tank, &double_liquid);
    let float = LateralSlosh::<f32, 3>::evaluate(&single, &single_liquid);
    if double.surface.location != float.surface.location
    {
      continue;
    }
    let context = format!("{tank:?} fill {fill}");
    let length = tank.height() + 4.0;
    assert_close(float.rigid_mass as f64, double.rigid_mass, 3.0e-5 * mass, &context);
    let first = double.rigid_mass * double.rigid_mass_station;
    assert_close(
      float.rigid_mass as f64 * float.rigid_mass_station as f64, first,
      3.0e-5 * mass * length, &context);
    assert_close(
      float.rigid_mass_inertia as f64, double.rigid_mass_inertia,
      6.0e-5 * mass * length * length, &context);
    for n in 0..3
    {
      let (f, d) = (float.modes[n], double.modes[n]);
      assert_close(f.mass as f64, d.mass, 3.0e-5 * mass, &context);
      assert_close(f.station as f64, d.station, 3.0e-5 * length, &context);
      assert_close(
        f.frequency_squared_per_acceleration as f64, d.frequency_squared_per_acceleration,
        2.0e-4 * d.frequency_squared_per_acceleration, &context);
    }
  }
}

#[test]
fn worked_numbers_of_the_note_are_reproduced()
{
  // Python 3.13 prototype in float64, written from the note before this code:
  // R = 4.5 m, density 1141.2 kg/m^3, two modes.
  let density = 1141.2;
  let flat = TankGeometry::upright_cylinder(4.5, 20.0).unwrap();
  let domed = TankGeometry::new(4.5, 3.18, 12.0, 3.18).unwrap();
  let cases = [
    (flat, density * PI * 4.5 * 4.5 * 10.0,
      [148405.218544, 4468.884743, 0.408923420670, 1.184765060662, 5.2725539705, 8.3119257606,
        573125.96781, 4.90360052, 1.796526]),
    (domed, 0.10 * density * domed.capacity(),
      [85510.165172, 4148.586727, 0.247722059465, 1.156344880840, 1.0777373367, 1.4110301422,
        28243.65965, 3.62366305, 3.648697]),
    (domed, 0.95 * density * domed.capacity(),
      [117841.341774, 3303.618177, 0.498947917207, 1.345822095437, 11.7076175217, 14.8899796356,
        998927.94974, 8.38927913, 3.321333]),
  ];
  for (tank, mass, expected) in cases
  {
    let liquid = LiquidState::with_mass(&tank, density, 0.0, 0.0, mass).unwrap();
    let s = LateralSlosh::<f64, 2>::evaluate(&tank, &liquid);
    let actual = [
      s.modes[0].mass,
      s.modes[1].mass,
      s.modes[0].frequency_squared_per_acceleration,
      s.modes[1].frequency_squared_per_acceleration,
      s.modes[0].station,
      s.modes[1].station,
      s.rigid_mass,
      s.rigid_mass_station,
      (s.rigid_mass_inertia / s.rigid_mass).sqrt(),
    ];
    for i in 0..actual.len()
    {
      // The printed digits: seven for the last column, nine or more elsewhere.
      let tolerance = if i == 8 { 2.0e-7 } else { 1.5e-9 };
      assert_close(actual[i], expected[i], tolerance * expected[i], &format!("value {i}"));
    }
  }
}

#[test]
fn input_outside_its_domain_is_rejected()
{
  use PropellantSloshError::*;
  let tank = |r, l, b, u| TankGeometry::<f64>::new(r, l, b, u).map(|_| ());
  for radius in [0.0, -1.0, f64::NAN, f64::INFINITY]
  {
    assert_eq!(tank(radius, 0.0, 1.0, 0.0), Err(NonPositiveRadius));
  }
  for length in [-1.0, f64::NAN, f64::INFINITY]
  {
    assert_eq!(tank(1.0, 0.0, length, 0.0), Err(NegativeLength));
    assert_eq!(tank(1.0, 0.0, 1.0, length), Err(NegativeLength));
  }
  assert_eq!(tank(1.0, f64::NAN, 1.0, 0.0), Err(NegativeLength));
  assert_eq!(tank(1.0, -1.1, 1.0, 0.0), Err(InvertedDomeAboveBarrel));
  assert_eq!(tank(1.0, -1.0, 1.0, 0.0), Ok(()));
  assert_eq!(tank(1.0, 0.0, 0.0, 0.0), Err(NoVolume));

  let good = TankGeometry::upright_cylinder(1.0, 2.0).unwrap();
  let liquid = |d, n, s, m| LiquidState::<f64>::with_mass(&good, d, n, s, m).map(|_| ());
  assert_eq!(liquid(1.0, 0.0, 0.0, 1.0), Ok(()));
  assert_eq!(liquid(0.0, 0.0, 0.0, 1.0), Err(NonPositiveDensity));
  assert_eq!(liquid(f64::NAN, 0.0, 0.0, 1.0), Err(NonPositiveDensity));
  assert_eq!(liquid(1.0, -1.0, 0.0, 1.0), Err(NegativeKinematicViscosity));
  assert_eq!(liquid(1.0, 0.0, -1.0, 1.0), Err(NegativeSurfaceTension));
  for value in [f64::NAN, f64::INFINITY]
  {
    assert_eq!(liquid(value, 0.0, 0.0, 1.0), Err(NonPositiveDensity));
    assert_eq!(liquid(1.0, value, 0.0, 1.0), Err(NegativeKinematicViscosity));
    assert_eq!(liquid(1.0, 0.0, value, 1.0), Err(NegativeSurfaceTension));
  }
  for mass in [-1.0, 2.01 * PI, f64::NAN]
  {
    assert_eq!(liquid(1.0, 0.0, 0.0, mass), Err(MassOutsideTank));
  }
  assert_eq!(liquid(1.0, 0.0, 0.0, good.capacity()), Ok(()));
  for level in [-0.1, 2.1, f64::NAN]
  {
    let state = LiquidState::with_level(&good, 1.0, 0.0, 0.0, level);
    assert_eq!(state.map(|_| ()), Err(LevelOutsideTank));
  }

  let ring = |station, width| RingBaffle::<f64>::new(&good, station, width).map(|_| ());
  assert_eq!(ring(1.0, 0.1), Ok(()));
  for width in [0.0, 1.0, f64::NAN]
  {
    assert_eq!(ring(1.0, width), Err(BaffleWidthOutOfRange));
  }
  for station in [-0.1, 2.1, f64::NAN]
  {
    assert_eq!(ring(station, 0.1), Err(BaffleOutsideBarrel));
  }
  // A dome is not the barrel, but a rim is.
  let domed = TankGeometry::new(1.0, 0.5, 2.0, 0.5).unwrap();
  let ring = |station| RingBaffle::<f64>::new(&domed, station, 0.1).map(|_| ());
  assert_eq!([ring(0.5), ring(2.5)], [Ok(()); 2]);
  assert_eq!([ring(0.49), ring(2.51)], [Err(BaffleOutsideBarrel); 2]);
}

#[test]
fn bisection_of_the_oracle_finds_a_known_root()
{
  assert_close(bisect(|x| x * x - 2.0, 0.0, 2.0), 2f64.sqrt(), 1.0e-15, "square root of two");
}
