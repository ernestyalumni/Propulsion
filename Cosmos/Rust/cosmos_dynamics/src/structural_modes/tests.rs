//! Tests that follow from the derivation note, section 11.
//!
//! A number from an oracle names the tool, its version and the inputs. The
//! oracle scripts are not in the repository.

use std::f64::consts::PI;

use cosmos_numerical::linear_algebra::dense_matrix::DenseMatrix;
use cosmos_numerical::linear_algebra::lu::LuFactorization;
use cosmos_numerical::linear_algebra::symmetric_eigen::
  generalized_symmetric_eigen_decomposition;
use cosmos_numerical::quadrature::gauss_legendre::GaussLegendreRule;
use cosmos_numerical::root_finding::bracketed::brent_root;

use super::bending_modes::BendingSystem;
use super::exact_solution::{clamped_free, free_free, frequency_below, Piece};
use super::*;
use crate::flexible_body::{MassParticle, ShapeIntegrals};
use BeamTheory::{EulerBernoulli, Timoshenko};
use EndCondition::{Clamped, Free, Pinned};

/// Roots of `cosh b cos b = 1`, equation (13).
const FREE_FREE: [f64; 3] =
  [4.730040744862704, 7.853204624095838, 10.995607838001671];
/// Roots of `cosh b cos b = -1`, equation (14).
const CLAMPED_FREE: [f64; 3] =
  [1.875104068711961, 4.694091132974175, 7.854757438237613];

fn assert_close(actual: f64, expected: f64, relative: f64, context: &str)
{
  assert!(
    (actual - expected).abs() <= relative * expected.abs(),
    "{context}: {actual:e} against {expected:e}, off by {:e} of it, allowed \
     {relative:e}",
    (actual / expected - 1.0).abs()
  );
}

/// Both frequencies lie above the exact one, and half the element length leaves
/// a sixteenth of the error. `wave` is wave number times the finer length: the
/// next term of the error is of the relative size of its square.
fn assert_fourth_order(
  coarse: f64,
  fine: f64,
  exact: f64,
  wave: f64,
  context: &str)
{
  assert!(fine > exact, "{context}: {fine} is not above {exact}");
  let ratio = (coarse - exact) / (fine - exact);
  let allowed = 16.0 * (wave * wave + 1.0e-3);
  assert!((ratio - 16.0).abs() < allowed,
    "{context}: ratio {ratio}, allowed {allowed} from 16");
}

/// (22) for a uniform beam without shear, a bar or a shaft: the relative error
/// of a frequency is `(k l)^4 / 1440`.
fn assert_leading_error(omega: f64, exact: f64, wave: f64, context: &str)
{
  assert_close(
    (omega / exact).powi(2) - 1.0, wave.powi(4) / 720.0, 0.2 * wave * wave,
    context);
}

/// All stiffnesses and the mass per length one, no rotary inertia.
fn unit_section() -> SectionProperties<f64>
{
  SectionProperties
  {
    bending_stiffness: 1.0,
    shear_stiffness: 1.0,
    axial_stiffness: 1.0,
    torsional_stiffness: 1.0,
    mass_per_length: 1.0,
    rotary_inertia_per_length: 0.0,
  }
}

fn row(station: f64, section: SectionProperties<f64>) -> BeamStation<f64>
{
  BeamStation { station, section }
}

fn uniform_beam(section: SectionProperties<f64>, length: f64)
  -> VehicleBeam<f64>
{
  VehicleBeam::new(
    vec![row(0.0, section), row(length, section)], Vec::new(), Vec::new())
    .unwrap()
}

fn model(
  theory: BeamTheory,
  aft_end: EndCondition,
  fore_end: EndCondition,
  maximum_element_length: f64) -> BeamModel<f64>
{
  BeamModel { theory, aft_end, fore_end, maximum_element_length }
}

fn point(station: f64, mass: f64, inertia: f64) -> PointMass<f64>
{
  PointMass
  {
    station,
    mass,
    transverse_inertia: inertia,
    axial_inertia: 2.0 * inertia,
  }
}

/// Bending frequencies in rad/s.
fn frequencies(beam: &VehicleBeam<f64>, model: &BeamModel<f64>, count: usize)
  -> Vec<f64>
{
  BendingModes::new(beam, model, count).unwrap().angular_frequencies().to_vec()
}

/// Frequencies of the unit beam cut in `elements`.
fn unit_frequencies(
  aft: EndCondition,
  fore: EndCondition,
  elements: usize,
  count: usize) -> Vec<f64>
{
  frequencies(
    &uniform_beam(unit_section(), 1.0),
    &model(EulerBernoulli, aft, fore, 1.0 / elements as f64),
    count)
}

/// Visits a rule of its own for integrals over the vehicle: station, weight in
/// m, and the section there. Every piece ends at a station of the table, at an
/// end of a column of liquid, and at each of `parts` equal parts of the length,
/// where the nodes of the shapes are.
fn visit_stations<F: FnMut(f64, f64, SectionProperties<f64>)>(
  beam: &VehicleBeam<f64>,
  parts: usize,
  mut visit: F)
{
  let rule = GaussLegendreRule::new(7).unwrap();
  let mut cuts: Vec<f64> =
    beam.stations().iter().map(|row| row.station).collect();
  for column in beam.liquid_columns()
  {
    cuts.extend([column.bottom_station, column.surface_station()]);
  }
  cuts.extend(beam.point_masses().iter().map(|point| point.station));
  cuts.extend((1..parts).map(|k| {
    beam.aft_station() + beam.length() * k as f64 / parts as f64
  }));
  cuts.sort_by(f64::total_cmp);
  for ends in cuts.windows(2)
  {
    let (middle, half) = (0.5 * (ends[0] + ends[1]), 0.5 * (ends[1] - ends[0]));
    let Some(pair) = beam.stations().windows(2)
      .find(|pair| pair[0].station < middle && middle < pair[1].station)
    else
    {
      continue;
    };
    let (a, b) = (pair[0].section, pair[1].section);
    for (node, weight) in rule.nodes().iter().zip(rule.weights())
    {
      let x = middle + half * node;
      let s = (x - pair[0].station) / (pair[1].station - pair[0].station);
      let at = |a: f64, b: f64| a + s * (b - a);
      visit(x, half * weight, SectionProperties
      {
        mass_per_length: at(a.mass_per_length, b.mass_per_length),
        rotary_inertia_per_length:
          at(a.rotary_inertia_per_length, b.rotary_inertia_per_length),
        ..a
      });
    }
  }
}

/// Visits every mass that moves sideways: station, kg, rotary inertia.
fn visit_lateral_masses<F: FnMut(f64, f64, f64)>(
  beam: &VehicleBeam<f64>,
  parts: usize,
  mut visit: F)
{
  visit_stations(beam, parts, |x, weight, section| {
    let liquid: f64 = beam.liquid_columns().iter()
      .filter(|c| c.bottom_station < x && x < c.surface_station())
      .map(|c| c.density * c.area)
      .sum();
    visit(x, weight * (section.mass_per_length + liquid),
      weight * section.rotary_inertia_per_length);
  });
  for p in beam.point_masses()
  {
    visit(p.station, p.mass, p.transverse_inertia);
  }
}

/// A vehicle with everything in it: a jump, a taper, engines, a mass between
/// two stations, two columns of liquid that end inside elements.
fn small_vehicle() -> VehicleBeam<f64>
{
  let aft = SectionProperties
  {
    bending_stiffness: 1.0,
    shear_stiffness: 200.0,
    axial_stiffness: 8.0,
    torsional_stiffness: 0.7,
    mass_per_length: 1.0,
    rotary_inertia_per_length: 0.002,
  };
  let fore = SectionProperties
  {
    bending_stiffness: 0.25,
    shear_stiffness: 80.0,
    axial_stiffness: 5.0,
    torsional_stiffness: 0.3,
    mass_per_length: 0.5,
    rotary_inertia_per_length: 0.001,
  };
  let nose = SectionProperties { mass_per_length: 0.2, ..fore };
  let liquid = |bottom_station: f64, height: f64, density: f64| LiquidColumn
  {
    bottom_station,
    height,
    area: 0.05,
    density,
    effective_bulk_modulus: 40.0,
    wall_poisson_ratio: 0.3,
    bottom_stiffness: 6.0,
  };
  VehicleBeam::new(
    vec![
      row(-0.3, aft), row(0.1, aft), row(0.1, fore), row(0.4, fore),
      row(0.7, nose)],
    vec![point(-0.3, 0.2, 0.001), point(0.28, 0.1, 0.0005)],
    vec![liquid(-0.21, 0.27, 60.0), liquid(0.13, 0.2, 40.0)])
    .unwrap()
}

// T1. Exact roots and fourth order.

#[test]
fn uniform_beams_converge_to_the_exact_frequencies_with_fourth_order()
{
  let pinned = [PI, 2.0 * PI, 3.0 * PI];
  for (aft, fore, roots) in [
    (Free, Free, FREE_FREE),
    (Clamped, Free, CLAMPED_FREE),
    (Free, Clamped, CLAMPED_FREE),
    (Pinned, Pinned, pinned),
    (Clamped, Clamped, FREE_FREE),
  ]
  {
    let coarse = unit_frequencies(aft, fore, 8, 3);
    let fine = unit_frequencies(aft, fore, 16, 3);
    for mode in 0..3
    {
      let context = format!("{aft:?}-{fore:?}, mode {mode}");
      let (exact, wave) = (roots[mode].powi(2), roots[mode] / 16.0);
      assert_leading_error(fine[mode], exact, wave, &context);
      assert_fourth_order(coarse[mode], fine[mode], exact, wave, &context);
    }
  }
}

#[test]
fn a_beam_pinned_at_one_end_only_turns_and_then_bends()
{
  // tan b = tanh b, first positive root 3.926602.
  let root = brent_root(|b: f64| b.tan() - b.tanh(), 3.8, 4.0, 1.0e-14, 100)
    .unwrap();
  for (aft, fore) in [(Pinned, Free), (Free, Pinned)]
  {
    assert_leading_error(
      unit_frequencies(aft, fore, 24, 1)[0], root * root, root / 24.0, "pin");
  }
}

// T2. One element.

#[test]
fn one_free_element_has_the_two_frequencies_of_wies_matrices()
{
  // Wie (8.45), p. 502: 720 and 8400 EI/(m l^4).
  let omega = unit_frequencies(Free, Free, 1, 2);
  assert_close(omega[0] * omega[0], 720.0, 1.0e-12, "first");
  assert_close(omega[1] * omega[1], 8400.0, 1.0e-12, "second");
}

// T3. Orthogonality under an integration that uses only the public shapes.

#[test]
fn modes_are_orthogonal_to_each_other_and_to_rigid_motion()
{
  let beam = small_vehicle();
  for theory in [EulerBernoulli, Timoshenko]
  {
    let modes = BendingModes::new(
      &beam, &model(theory, Free, Free, 0.1), 4).unwrap();
    let mut products = [[0.0; 4]; 4];
    let mut momentum = [0.0; 4];
    let mut angular_momentum = [0.0; 4];
    visit_lateral_masses(&beam, 100, |x, mass, inertia| {
      let v: Vec<f64> =
        (0..4).map(|i| modes.displacement(i, x).unwrap()).collect();
      let psi: Vec<f64> =
        (0..4).map(|i| modes.rotation(i, x).unwrap()).collect();
      for i in 0..4
      {
        momentum[i] += mass * v[i];
        angular_momentum[i] += mass * x * v[i] + inertia * psi[i];
        for j in 0..4
        {
          products[i][j] += mass * v[i] * v[j] + inertia * psi[i] * psi[j];
        }
      }
    });
    for i in 0..4
    {
      assert!(momentum[i].abs() < 1.0e-13, "{theory:?} {i}: {}", momentum[i]);
      assert!(angular_momentum[i].abs() < 1.0e-13, "{theory:?} {i}");
      for j in 0..4
      {
        let expected = if i == j { 1.0 } else { 0.0 };
        assert!((products[i][j] - expected).abs() < 1.0e-12,
          "{theory:?} {i} {j}: {}", products[i][j]);
      }
      assert!(modes.displacement(i, beam.aft_station()).unwrap() > 0.0);
    }
  }
}

#[test]
fn a_mode_starts_positive_at_the_aft_end()
{
  let beam = small_vehicle();
  let aft = beam.aft_station();
  let in_flight = BeamModel::in_flight(0.1);
  let axial = AxialModes::new(&beam, &in_flight, 3).unwrap();
  let torsion = TorsionalModes::new(&beam, &in_flight, 3).unwrap();
  let slender = BendingModes::new(
    &beam, &model(EulerBernoulli, Pinned, Free, 0.1), 3).unwrap();
  let shearing = BendingModes::new(
    &beam, &model(Timoshenko, Pinned, Free, 0.1), 3).unwrap();
  for mode in 0..3
  {
    assert!(axial.displacement(mode, aft).unwrap() > 0.0);
    assert!(torsion.twist(mode, aft).unwrap() > 0.0);
    // Pinned: the displacement is zero there, and the section turns.
    assert!(slender.rotation(mode, aft).unwrap() > 0.0);
    assert!(shearing.rotation(mode, aft).unwrap() > 0.0);
  }
}

// T4. Shear.

#[test]
fn a_displacement_that_is_nearly_zero_does_not_decide_the_sign()
{
  // An engine 10^10 times as heavy as the beam hardly moves, and against the
  // beam. The next value from the aft end is the turn of the section there.
  let beam = VehicleBeam::new(
    vec![row(0.0, unit_section()), row(1.0, unit_section())],
    vec![point(0.0, 1.0e10, 0.0)], Vec::new()).unwrap();
  let modes = BendingModes::new(
    &beam, &model(EulerBernoulli, Free, Free, 0.1), 2).unwrap();
  for mode in 0..2
  {
    let displacement = modes.displacement(mode, 0.0).unwrap();
    assert!(displacement < 0.0 && displacement > -1.0e-9, "{displacement}");
    assert!(modes.rotation(mode, 0.0).unwrap() > 1.0);
  }
}

/// `EI = m = l = 1`, `kappa G A = 100`, `J = 0.005`: a tube with a radius of a
/// tenth of its length.
fn deep_section() -> SectionProperties<f64>
{
  SectionProperties
  {
    shear_stiffness: 100.0,
    rotary_inertia_per_length: 0.005,
    ..unit_section()
  }
}

/// Transfer matrices, mpmath 1.3.0 at 40 digits, inputs of `deep_section`.
const DEEP_FREE: [f64; 3] = [19.263550796182, 44.512686973781, 73.750797919205];
const DEEP_CANTILEVER: [f64; 3] =
  [3.4008702706381, 18.122555287251, 42.874223899843];

#[test]
fn timoshenko_frequencies_match_the_exact_ones_with_fourth_order()
{
  let section = deep_section();
  let beam = uniform_beam(section, 1.0);
  let rule = GaussLegendreRule::new(5).unwrap();
  for (aft, exact) in [(Free, DEEP_FREE), (Clamped, DEEP_CANTILEVER)]
  {
    let modes = |elements: usize| {
      let model = model(Timoshenko, aft, Free, 1.0 / elements as f64);
      BendingModes::new(&beam, &model, 3).unwrap()
    };
    let (coarse, fine) = (modes(8), modes(16));
    for mode in 0..3
    {
      let context = format!("{aft:?}, mode {mode}");
      let omega = fine.angular_frequencies()[mode];
      // A wave number for the size of the next term.
      let wave = omega.sqrt() / 16.0;
      assert_fourth_order(
        coarse.angular_frequencies()[mode], omega, exact[mode], wave,
        &context);

      // (22). By (16) the third derivative of psi is w^2 (m v - J psi') / EI,
      // and the second of gamma is -w^2 m v' / (kappa G A).
      let mut curvatures = 0.0;
      for k in 0..64
      {
        curvatures += rule.integrate(|x| {
          let step = 1.0e-3;
          let (low, high) = ((x - step).max(0.0), (x + step).min(1.0));
          let turn = (fine.rotation(mode, high).unwrap()
            - fine.rotation(mode, low).unwrap()) / (high - low);
          let v = fine.displacement(mode, x).unwrap();
          let slope = fine.slope(mode, x).unwrap();
          let load = v - section.rotary_inertia_per_length * turn;
          load * load + slope * slope / section.shear_stiffness
        }, k as f64 / 64.0, (k + 1) as f64 / 64.0);
      }
      let predicted =
        omega.powi(4) * curvatures * (1.0_f64 / 16.0).powi(4) / 720.0;
      assert_close(
        omega * omega - exact[mode] * exact[mode], predicted, 0.08, &context);
    }
  }
}

#[test]
fn a_pinned_beam_vibrates_as_the_wave_that_fits_it()
{
  // v = sin kx and psi = b cos kx satisfy v = psi' = 0 at both pins for
  // k = n pi: a closed form for shear and rotary inertia together.
  let section = deep_section();
  let beam = uniform_beam(section, 1.0);
  let with = |length: f64| {
    frequencies(&beam, &model(Timoshenko, Pinned, Pinned, length), 3)
  };
  let (coarse, fine) = (with(0.125), with(0.0625));
  for mode in 0..3
  {
    let wave_number = (mode + 1) as f64 * PI;
    let exact = beam_wave(&section, 0.0, wave_number).sqrt();
    assert_fourth_order(
      coarse[mode], fine[mode], exact, wave_number * 0.0625, "pinned");
  }
}

#[test]
fn the_transfer_matrices_of_the_tests_agree_with_the_oracle()
{
  let piece = Piece::Uniform
  {
    length: 1.0,
    bending_stiffness: 1.0,
    shear_compliance: 0.01,
    mass_per_length: 1.0,
    rotary_inertia_per_length: 0.005,
  };
  let omega = frequency_below(free_free, &[piece], 19.3, 0.01);
  assert_close(omega, DEEP_FREE[0], 1.0e-11, "free");
  let omega = frequency_below(clamped_free, &[piece], 3.41, 0.01);
  assert_close(omega, DEEP_CANTILEVER[0], 1.0e-11, "clamped");
}

#[test]
fn shear_and_rotary_inertia_vanish_with_the_square_of_the_slenderness()
{
  let frequency = |radius: f64| {
    let section = SectionProperties
    {
      shear_stiffness: 1.0 / (2.3 * radius * radius),
      rotary_inertia_per_length: 0.5 * radius * radius,
      ..unit_section()
    };
    let model = model(Timoshenko, Free, Free, 1.0 / 12.0);
    frequencies(&uniform_beam(section, 1.0), &model, 1)[0]
  };
  let classical = unit_frequencies(Free, Free, 12, 1)[0];
  let loss = |radius: f64| 1.0 - frequency(radius) / classical;
  assert_close(loss(0.01) / loss(0.005), 4.0, 0.01, "order two");
  assert!(loss(1.0e-4).abs() < 1.0e-6, "{}", loss(1.0e-4));
}

#[test]
fn a_beam_stiff_in_shear_does_not_lock()
{
  // kappa G A l^2 / EI = 1e8. An element that locks would be stiffer than the
  // Hermite cubic by orders of magnitude.
  let section = SectionProperties
  {
    shear_stiffness: 1.0e8,
    rotary_inertia_per_length: 1.0e-8,
    ..unit_section()
  };
  let omega = frequencies(
    &uniform_beam(section, 1.0), &model(Timoshenko, Free, Free, 0.25), 3);
  let hermite = unit_frequencies(Free, Free, 4, 3);
  for mode in 0..3
  {
    assert_close(omega[mode], hermite[mode], 2.0e-5, "locking");
  }
}

// T5. Steps and tapers against transfer matrices.

#[test]
fn a_stepped_beam_with_engines_and_liquid_matches_transfer_matrices()
{
  let section = |ei: f64, kga: f64, m: f64, j: f64| SectionProperties
  {
    bending_stiffness: ei,
    shear_stiffness: kga,
    mass_per_length: m,
    rotary_inertia_per_length: j,
    ..unit_section()
  };
  let (a, b, c) = (
    section(1.0, 200.0, 1.0, 0.002),
    section(0.25, 80.0, 0.5, 0.001),
    section(2.0, 300.0, 3.0, 0.004));
  let stations = vec![
    row(0.0, a), row(0.4, a), row(0.4, b), row(0.75, b), row(0.75, c),
    row(1.0, c)];
  let masses = vec![point(0.0, 0.2, 0.001), point(0.4, 0.1, 0.0005)];
  let beam =
    VehicleBeam::new(stations.clone(), masses.clone(), Vec::new()).unwrap();
  // 5, 4 and 3 elements between the stations, then twice as many.
  let coarse = frequencies(&beam, &BeamModel::in_flight(0.0876), 4);
  let fine = frequencies(&beam, &BeamModel::in_flight(0.0438), 4);
  // Transfer matrices, mpmath 1.3.0 at 40 digits, the inputs above.
  let exact =
    [9.2639175977619, 29.613320522992, 57.81999396162, 90.952987013169];
  for mode in 0..4
  {
    // The wave number in the softest part, (m/EI)^(1/4) = 2^(1/4).
    let wave = 1.19 * fine[mode].sqrt() * 0.0438;
    assert_fourth_order(
      coarse[mode], fine[mode], exact[mode], wave, "stepped");
  }

  // The same with liquid from 0.13 to 0.61: its ends are inside elements, and
  // it crosses the jump.
  let column = LiquidColumn
  {
    bottom_station: 0.13,
    height: 0.48,
    area: 0.02,
    density: 150.0,
    effective_bulk_modulus: 1.0,
    wall_poisson_ratio: 0.3,
    bottom_stiffness: 1.0,
  };
  let beam = VehicleBeam::new(stations, masses, vec![column]).unwrap();
  let piece = |length: f64, s: SectionProperties<f64>, liquid: f64| {
    Piece::Uniform
    {
      length,
      bending_stiffness: s.bending_stiffness,
      shear_compliance: 1.0 / s.shear_stiffness,
      mass_per_length: s.mass_per_length + liquid,
      rotary_inertia_per_length: s.rotary_inertia_per_length,
    }
  };
  let pieces = [
    Piece::Point { mass: 0.2, inertia: 0.001 },
    piece(0.13, a, 0.0),
    piece(0.27, a, 3.0),
    Piece::Point { mass: 0.1, inertia: 0.0005 },
    piece(0.21, b, 3.0),
    piece(0.14, b, 0.0),
    piece(0.25, c, 0.0),
  ];
  for omega in frequencies(&beam, &BeamModel::in_flight(0.05), 3)
  {
    let exact = frequency_below(free_free, &pieces, omega, 1.0e-3);
    // Softest part: (3.5/0.25)^(1/4) = 1.93.
    let wave = 1.93 * omega.sqrt() * 0.05;
    assert_close(omega, exact, 1.3 * wave.powi(4) / 1440.0, "with liquid");
  }
}

/// A beam that shears easily, with stations at 0, 0.5 and 1 m and a mass at
/// `place` (m).
fn beam_with_a_mass_at(place: f64) -> VehicleBeam<f64>
{
  let section = SectionProperties
  {
    shear_stiffness: 100.0,
    rotary_inertia_per_length: 0.001,
    ..unit_section()
  };
  VehicleBeam::new(
    vec![row(0.0, section), row(0.5, section), row(1.0, section)],
    vec![point(place, 0.3, 0.002)], Vec::new()).unwrap()
}

#[test]
fn a_mass_between_stations_keeps_the_fourth_order()
{
  // Intervals of 0.5, 0.24 and 0.26 m in 6, 3 and 3 elements, then in twice as
  // many. Equal parts of 0.5 m would have no node at the mass.
  let beam = beam_with_a_mass_at(0.74);
  let coarse = frequencies(&beam, &BeamModel::in_flight(0.0868), 3);
  let fine = frequencies(&beam, &BeamModel::in_flight(0.0434), 3);
  let pieces = uniform_pieces(&beam, 1);
  for mode in 0..3
  {
    let exact = frequency_below(free_free, &pieces, fine[mode], 1.0e-2);
    assert_fourth_order(
      coarse[mode], fine[mode], exact, 0.0434 * fine[mode].sqrt(), "a mass");
  }
}

#[test]
fn a_mass_too_near_a_station_for_a_node_costs_the_jump_of_the_strain()
{
  // Nearer than 4 epsilon^(1/4) = 4.9e-4 of the beam.
  let (distance, length) = (4.0e-4, 0.05);
  let modes_and_errors = |place: f64| {
    let beam = beam_with_a_mass_at(place);
    let modes =
      BendingModes::new(&beam, &BeamModel::in_flight(length), 3).unwrap();
    let pieces = uniform_pieces(&beam, 1);
    let errors: Vec<f64> = modes.angular_frequencies().iter()
      .map(|&omega| {
        let exact = frequency_below(free_free, &pieces, omega, 1.0e-2);
        omega * omega - exact * exact
      })
      .collect();
    (modes, errors)
  };
  let (_, at_station) = modes_and_errors(0.5);
  let (modes, nearby) = modes_and_errors(0.5 + distance);
  for mode in 0..3
  {
    let omega = modes.angular_frequencies()[mode];
    let force =
      omega * omega * 0.3 * modes.displacement(mode, 0.5 + distance).unwrap();
    let moment =
      omega * omega * 0.002 * modes.rotation(mode, 0.5 + distance).unwrap();
    // (22a) without its last term, which is 1e-8 of the first.
    let part = distance / length * (1.0 - distance / length);
    let predicted = length * part * (1.0 - 3.0 * part)
      * (force * force / 100.0 + moment * moment);
    assert_close(
      nearby[mode] - at_station[mode], predicted, omega * length * length,
      &format!("mode {mode}"));
  }
}

#[test]
fn a_tapered_beam_matches_many_uniform_pieces()
{
  let root = SectionProperties
  {
    shear_stiffness: 150.0,
    rotary_inertia_per_length: 0.003,
    ..unit_section()
  };
  let tip = SectionProperties
  {
    bending_stiffness: 0.1,
    shear_stiffness: 40.0,
    mass_per_length: 0.3,
    rotary_inertia_per_length: 0.0005,
    ..unit_section()
  };
  let beam = VehicleBeam::new(
    vec![row(0.0, root), row(1.0, tip)], Vec::new(), Vec::new()).unwrap();
  let coarse = frequencies(&beam, &BeamModel::in_flight(0.1), 2);
  let fine = frequencies(&beam, &BeamModel::in_flight(0.05), 2);
  let staircase = |count: usize| -> Vec<Piece> {
    (0..count).map(|k| {
      let s = (k as f64 + 0.5) / count as f64;
      let at = |a: f64, b: f64| a + s * (b - a);
      Piece::Uniform
      {
        length: 1.0 / count as f64,
        bending_stiffness: at(root.bending_stiffness, tip.bending_stiffness),
        shear_compliance:
          1.0 / at(root.shear_stiffness, tip.shear_stiffness),
        mass_per_length: at(root.mass_per_length, tip.mass_per_length),
        rotary_inertia_per_length:
          at(root.rotary_inertia_per_length, tip.rotary_inertia_per_length),
      }
    }).collect()
  };
  for mode in 0..2
  {
    // The error of the staircase falls with the square of its steps.
    let with = |count: usize| {
      frequency_below(free_free, &staircase(count), 1.01 * fine[mode], 0.02)
    };
    let (few, many) = (with(60), with(120));
    assert_close(
      fine[mode] + (fine[mode] - coarse[mode]) / 15.0,
      many + (many - few) / 3.0, 1.0e-6, "taper");
  }
}

// T6. Bounds.

#[test]
fn frequencies_fall_when_the_elements_are_halved()
{
  let beam = small_vehicle();
  for theory in [EulerBernoulli, Timoshenko]
  {
    let with = |length: f64| {
      frequencies(&beam, &model(theory, Free, Free, length), 4)
    };
    // Intervals of 0.4, 0.18, 0.12 and 0.3 m, the third behind the mass at
    // 0.28: half the limit halves every element.
    let (coarse, fine) = (with(0.06), with(0.03));
    for mode in 0..4
    {
      assert!(coarse[mode] > fine[mode],
        "{theory:?} {mode}: {} {}", coarse[mode], fine[mode]);
    }
  }
}

// T7. Rotary inertia alone.

#[test]
fn rotary_inertia_lowers_the_frequencies_of_a_beam_without_shear()
{
  // J/m = (l/10)^2: 18.275705881 and 42.592497149, the exact solution in
  // FlexibleBodySixDegreesOfFreedom.md.
  let section = SectionProperties
  {
    rotary_inertia_per_length: 0.01,
    ..unit_section()
  };
  let beam = uniform_beam(section, 1.0);
  let coarse = frequencies(&beam, &model(EulerBernoulli, Free, Free, 0.1), 2);
  let fine = frequencies(&beam, &model(EulerBernoulli, Free, Free, 0.05), 2);
  for (mode, exact) in [18.275705881_f64, 42.592497149].into_iter().enumerate()
  {
    let wave = exact.sqrt() * 0.05;
    assert_fourth_order(
      coarse[mode], fine[mode], exact, wave, "rotary inertia");
  }
}

// T8. A heavy end.

#[test]
fn a_very_heavy_end_acts_as_a_clamp()
{
  let section = unit_section();
  let beam = VehicleBeam::new(
    vec![row(0.0, section), row(1.0, section)],
    vec![point(0.0, 1.0e9, 1.0e9)],
    Vec::new()).unwrap();
  let heavy = frequencies(&beam, &model(EulerBernoulli, Free, Free, 0.05), 2);
  let clamped = unit_frequencies(Clamped, Free, 20, 2);
  for mode in 0..2
  {
    assert_close(heavy[mode], clamped[mode], 1.0e-8, "heavy end");
  }
}

// T9. Torsion, and a bar without liquid.

#[test]
fn shafts_and_bars_have_multiples_of_pi_with_fourth_order()
{
  // sqrt(EA/m) = 3 and sqrt(GJ/(2 J)) = 4 over a length of 2.
  let section = SectionProperties
  {
    axial_stiffness: 9.0,
    torsional_stiffness: 8.0,
    rotary_inertia_per_length: 0.25,
    ..unit_section()
  };
  let beam = uniform_beam(section, 2.0);
  let bar = |aft: EndCondition, length: f64| {
    AxialModes::new(&beam, &model(Timoshenko, aft, Free, length), 3).unwrap()
      .angular_frequencies().to_vec()
  };
  let shaft = |aft: EndCondition, length: f64| {
    TorsionalModes::new(&beam, &model(Timoshenko, aft, Free, length), 3)
      .unwrap().angular_frequencies().to_vec()
  };
  let quarter = PI / 4.0;
  for mode in 0..3
  {
    let half_waves = (2 * mode + 2) as f64 * quarter;
    let quarter_waves = (2 * mode + 1) as f64 * quarter;
    // A pin stops the bar and lets the shaft turn.
    for (aft, bar_wave, shaft_wave) in [
      (Free, half_waves, half_waves),
      (Pinned, quarter_waves, half_waves),
      (Clamped, quarter_waves, quarter_waves),
    ]
    {
      let context = format!("{aft:?}, mode {mode}");
      for (exact, wave, coarse, fine) in [
        (3.0 * bar_wave, bar_wave * 0.125,
          bar(aft, 0.25)[mode], bar(aft, 0.125)[mode]),
        (4.0 * shaft_wave, shaft_wave * 0.125,
          shaft(aft, 0.25)[mode], shaft(aft, 0.125)[mode]),
      ]
      {
        assert_leading_error(fine, exact, wave, &context);
        assert_fourth_order(coarse, fine, exact, wave, &context);
      }
    }
  }
}

#[test]
fn a_shaft_with_heavy_ends_obeys_its_transcendental_equation()
{
  // GJ = 1, J_x = 0.5 over a length of 1, ends with 0.3 and 0.2 kg m^2.
  let section = SectionProperties
  {
    rotary_inertia_per_length: 0.25,
    ..unit_section()
  };
  let end = |station: f64, axial_inertia: f64| PointMass
  {
    station,
    mass: 0.0,
    transverse_inertia: 0.0,
    axial_inertia,
  };
  let beam = VehicleBeam::new(
    vec![row(0.0, section), row(1.0, section)],
    vec![end(0.0, 0.3), end(1.0, 0.2)],
    Vec::new()).unwrap();
  let modes = TorsionalModes::new(
    &beam, &model(Timoshenko, Free, Free, 0.05), 2).unwrap();
  // theta = cos kx - (w^2 C_1 / k) sin kx, and theta' = w^2 C_2 theta at x = 1.
  let condition = |omega: f64| {
    let k = omega * 0.5_f64.sqrt();
    let b = -omega * omega * 0.3 / k;
    let theta = k.cos() + b * k.sin();
    let slope = k * (b * k.cos() - k.sin());
    slope - omega * omega * 0.2 * theta
  };
  for &omega in modes.angular_frequencies()
  {
    let exact = brent_root(
      condition, 0.99 * omega, 1.0001 * omega, 1.0e-13, 100).unwrap();
    assert_leading_error(
      omega, exact, 0.05 * exact * 0.5_f64.sqrt(), "shaft");
  }
}

// T10. Liquid along the axis.

#[test]
fn a_column_on_a_rigid_bottom_has_quarter_waves_and_their_masses()
{
  // The wall is so stiff that only the liquid moves: h = 2, c = 3, m = 5.
  let wall = SectionProperties { axial_stiffness: 1.0e12, ..unit_section() };
  let column = LiquidColumn
  {
    bottom_station: 0.0,
    height: 2.0,
    area: 0.5,
    density: 5.0,
    effective_bulk_modulus: 45.0,
    wall_poisson_ratio: 0.0,
    bottom_stiffness: 1.0e12,
  };
  let beam = VehicleBeam::new(
    vec![row(0.0, wall), row(3.0, wall)], Vec::new(), vec![column]).unwrap();
  let modes = AxialModes::new(
    &beam, &model(Timoshenko, Clamped, Free, 0.1), 3).unwrap();
  let rule = GaussLegendreRule::new(6).unwrap();
  for mode in 0..3
  {
    let quarters = (2 * mode + 1) as f64;
    let wave_number = quarters * PI / 4.0;
    assert_leading_error(
      modes.angular_frequencies()[mode], 3.0 * wave_number, 0.1 * wave_number,
      "quarter waves");
    // (31): 8 m / (pi^2 (2n - 1)^2).
    let momentum: f64 = (0..20).map(|k| {
      rule.integrate(
        |x| 2.5 * modes.liquid_displacement(mode, 0, x).unwrap(),
        0.1 * k as f64, 0.1 * (k + 1) as f64)
    }).sum();
    assert_close(
      momentum * momentum, 8.0 * 5.0 / (PI * quarters).powi(2),
      1.1 * (0.1 * wave_number).powi(4) / 360.0, "carried mass");
  }
}

#[test]
fn liquid_in_a_wall_free_to_stretch_rings_like_a_pipe_with_expansion_joints()
{
  // Without a force in the wall Poisson's ratio drops out of the wave speed:
  // 1/K = 1/K_l + 2R/(E t). Every other combination of (25) and (26) keeps it.
  // Around a core the liquid fills the same opening of the hull from a smaller
  // area, and the second term grows by the ratio of the areas, (25a).
  let (radius, thickness, youngs_modulus) = (4.5_f64, 0.004, 2.0e11);
  let (height, density, bulk_modulus) = (20.0_f64, 1200.0_f64, 1.0e9);
  for (poisson_ratio, core) in
    [(0.0, 0.0), (0.3, 0.0), (0.5, 0.0), (0.0, 0.35), (0.3, 0.35)]
  {
    let ratio = 1.0 / (1.0 - core);
    let compliance = 1.0 / bulk_modulus
      + ratio * 2.0 * radius / (youngs_modulus * thickness);
    let speed = (1.0 / (compliance * density)).sqrt();
    let shell = ThinCircularShell
    {
      radius,
      thickness,
      youngs_modulus,
      poisson_ratio,
      density: 7900.0,
    };
    let section_area = PI * radius * radius;
    let column = LiquidColumn::around_core(
      &shell, core * section_area, 0.0, height, density, bulk_modulus, 1.0e16)
      .unwrap();
    if core == 0.0
    {
      let whole = LiquidColumn::in_shell(
        &shell, 0.0, height, density, bulk_modulus, 1.0e16);
      assert_eq!(whole, Ok(column));
    }
    assert_close(
      column.mass() * ratio, density * section_area * height, 1.0e-14, "mass");
    // A wall of a millionth of its mass: it only transmits force.
    let mut section = shell.section().unwrap();
    section.mass_per_length *= 1.0e-6;
    let beam = VehicleBeam::new(
      vec![row(0.0, section), row(height, section)], Vec::new(), vec![column])
      .unwrap();
    let modes = AxialModes::new(
      &beam, &model(Timoshenko, Clamped, Free, 1.0), 2).unwrap();
    for (mode, quarters) in [1.0, 3.0].into_iter().enumerate()
    {
      let wave_number = quarters * 0.5 * PI / height;
      assert_close(
        modes.angular_frequencies()[mode], wave_number * speed,
        1.0e-7 + 1.1 * wave_number.powi(4) / 1440.0, "expansion joints");
    }
    // A wall that cannot stretch leaves 1 - nu^2 of the hoops' compliance.
    let held = 1.0 / bulk_modulus + ratio * 2.0 * radius
      * (1.0 - poisson_ratio * poisson_ratio) / (youngs_modulus * thickness);
    assert_close(
      column.wave_speed(), (1.0 / (held * density)).sqrt(), 1.0e-14, "held");
  }
}

/// Walls, tanks and masses of the oracle's two examples, order-one numbers.
fn tank_example(second_tank: bool) -> VehicleBeam<f64>
{
  let wall = |axial_stiffness: f64, mass_per_length: f64| SectionProperties
  {
    axial_stiffness,
    mass_per_length,
    ..unit_section()
  };
  let lower = LiquidColumn
  {
    bottom_station: 0.2,
    height: 0.5,
    area: 1.0,
    density: 4.0,
    effective_bulk_modulus: 3.0,
    wall_poisson_ratio: 0.3,
    bottom_stiffness: 6.0,
  };
  let mut stations = vec![
    row(0.0, wall(10.0, 0.5)), row(0.2, wall(10.0, 0.5)),
    row(0.2, wall(8.0, 0.4)), row(1.0, wall(8.0, 0.4))];
  let mut masses = vec![point(0.0, 0.3, 0.0)];
  let mut columns = vec![lower];
  if second_tank
  {
    stations.extend([row(1.0, wall(7.0, 0.35)), row(2.0, wall(7.0, 0.35))]);
    masses.push(point(2.0, 0.2, 0.0));
    columns.push(LiquidColumn
    {
      bottom_station: 1.0,
      height: 0.4,
      density: 1.0,
      effective_bulk_modulus: 2.0,
      bottom_stiffness: 5.0,
      ..lower
    });
  }
  VehicleBeam::new(stations, masses, columns).unwrap()
}

#[test]
fn tanks_between_dry_walls_match_the_exact_axial_frequencies()
{
  // Transfer matrices for (u, F, w, P), equation (32), mpmath 1.3.0 at 40
  // digits, the inputs of tank_example.
  let one =
    [2.7956231797446, 5.5269634774705, 10.080765571152, 10.578737635825];
  let one_held = [1.4030972013499, 5.5070087989907, 7.8042790477287];
  let two = [
    1.9276973507846, 3.4672679272005, 4.4079238241902, 6.0034439582107,
    9.9582117829279, 10.472623250381];
  let check = |second_tank: bool, aft: EndCondition, exact: &[f64]| {
    let beam = tank_example(second_tank);
    let with = |length: f64| {
      AxialModes::new(
        &beam, &model(Timoshenko, aft, Free, length), exact.len()).unwrap()
        .angular_frequencies().to_vec()
    };
    let (coarse, fine) = (with(0.1), with(0.05));
    for mode in 0..exact.len()
    {
      // The slowest wave is that of the lower liquid, sqrt(3/4) m/s.
      let wave = 0.05 * exact[mode] / 0.75_f64.sqrt();
      assert_fourth_order(
        coarse[mode], fine[mode], exact[mode], wave,
        &format!("two tanks: {second_tank}, {aft:?}, mode {mode}"));
    }
  };
  check(false, Free, &one);
  check(false, Clamped, &one_held);
  check(true, Free, &two);
}

// T11. Axial orthogonality.

#[test]
fn axial_modes_are_orthogonal_to_each_other_and_to_uniform_motion()
{
  let beam = small_vehicle();
  let modes = AxialModes::new(&beam, &BeamModel::in_flight(0.06), 5).unwrap();
  let mut products = [[0.0; 5]; 5];
  let mut momentum = [0.0; 5];
  let mut add = |mass: f64, values: [f64; 5]| {
    for i in 0..5
    {
      momentum[i] += mass * values[i];
      for j in 0..5
      {
        products[i][j] += mass * values[i] * values[j];
      }
    }
  };
  let wall_at = |x: f64| {
    core::array::from_fn(|i| modes.displacement(i, x).unwrap())
  };
  // Every node of the elements is at a multiple of a millimetre.
  visit_stations(&beam, 1000, |x, weight, section| {
    add(weight * section.mass_per_length, wall_at(x));
    for (index, column) in beam.liquid_columns().iter().enumerate()
    {
      if x > column.bottom_station && x < column.surface_station()
      {
        add(weight * column.mass_per_length(), core::array::from_fn(|i| {
          modes.liquid_displacement(i, index, x).unwrap()
        }));
      }
    }
  });
  for p in beam.point_masses()
  {
    add(p.mass, wall_at(p.station));
  }
  for i in 0..5
  {
    assert!(momentum[i].abs() < 1.0e-12, "{i}: {}", momentum[i]);
    for j in 0..5
    {
      let expected = if i == j { 1.0 } else { 0.0 };
      assert!((products[i][j] - expected).abs() < 1.0e-11,
        "{i} {j}: {}", products[i][j]);
    }
  }
}

// T12. The axial load.

#[test]
fn the_compression_is_what_the_section_pushes()
{
  let beam = small_vehicle();
  // Wall 0.4 + 0.15 + 0.105, liquid 0.81 + 0.4, points 0.2 + 0.1.
  assert_close(beam.total_mass(), 2.165, 1.0e-12, "mass");
  let load = AxialLoad
  {
    acceleration: 20.0,
    forces: vec![
      AxialForce { station: 0.7, force: -3.0 },
      AxialForce { station: 0.2, force: -1.0 }],
  };
  assert_eq!(load.compression(&beam, 0.7), 0.0);
  // Ahead of 0.3: wall 0.05 + 0.105, liquid 0.03 of 0.2 m.
  let ahead = 0.05 + 0.105 + 0.03 * 2.0;
  assert_close(beam.mass_ahead(0.3), ahead, 1.0e-12, "mass ahead");
  assert_close(load.compression(&beam, 0.3), 20.0 * ahead + 3.0, 1.0e-12, "N");
  let further = ahead + 0.1 + 0.15 * 0.5 + 0.15 * 2.0;
  assert_close(
    load.compression(&beam, 0.15), 20.0 * further + 4.0, 1.0e-12, "both");
  // At the aft end everything is ahead but the engines.
  assert_close(
    load.compression(&beam, -0.3), 20.0 * (2.165 - 0.2) + 4.0, 1.0e-12, "tail");
}

#[test]
fn the_geometric_stiffness_is_the_sum_over_the_masses()
{
  // Equation (41), left against right: the left side integrates N(x), the
  // right side moves each mass by the foreshortening behind it.
  let beam = small_vehicle();
  let modes = BendingModes::new(&beam, &BeamModel::in_flight(0.1), 3).unwrap();
  let forces = vec![
    AxialForce { station: 0.65, force: -3.0 },
    AxialForce { station: -0.1, force: 7.0 }];
  let load = AxialLoad { acceleration: 20.0, forces: forces.clone() };
  let left = modes.geometric_stiffness(&beam, &load).unwrap();
  let mut right = DenseMatrix::<f64>::zeros(3, 3);
  let mut add = |factor: f64, station: f64| {
    let products = modes.slope_products(-0.3, station).unwrap();
    for i in 0..3
    {
      for j in 0..3
      {
        right.add_to(i, j, factor * products.get(i, j));
      }
    }
  };
  visit_lateral_masses(&beam, 100, |x, mass, _| add(20.0 * mass, x));
  forces.iter().for_each(|force| add(-force.force, force.station));
  for i in 0..3
  {
    for j in 0..3
    {
      let scale = (left.get(i, i) * left.get(j, j)).abs().sqrt();
      assert!((left.get(i, j) - right.get(i, j)).abs() < 1.0e-13 * scale,
        "{i} {j}: {} {}", left.get(i, j), right.get(i, j));
    }
  }
  // Linear in the load.
  let doubled = AxialLoad
  {
    acceleration: 40.0,
    forces: forces.iter()
      .map(|f| AxialForce { station: f.station, force: 2.0 * f.force })
      .collect(),
  };
  let twice = modes.geometric_stiffness(&beam, &doubled).unwrap();
  assert_close(twice.get(0, 1), 2.0 * left.get(0, 1), 1.0e-14, "linear");
  // The integral changes sign with its limits.
  let forward = modes.slope_products(-0.1, 0.5).unwrap();
  let backward = modes.slope_products(0.5, -0.1).unwrap();
  assert_eq!(forward.get(0, 0), -backward.get(0, 0));
}

#[test]
fn a_rigid_rotation_feels_the_first_moment_of_the_mass()
{
  // The check that VEHICLE_LIBRARY.md asks for: v = x - x_a must give
  // a sum m_k (x_k - x_a). The rigid motions do no strain work.
  let beam = small_vehicle();
  let mut moment = 0.0;
  visit_lateral_masses(&beam, 1, |x, mass, _| moment += mass * (x + 0.3));
  for theory in [EulerBernoulli, Timoshenko]
  {
    let system =
      BendingSystem::new(
        &beam, &model(theory, Free, Free, 0.1), std::iter::empty()).unwrap();
    let rotation = system.rotation.as_ref().unwrap().values.clone();
    let quadratic = |matrix: &DenseMatrix<f64>| -> f64 {
      matrix.multiply_vector(&rotation).iter().zip(&rotation)
        .map(|(a, b)| a * b).sum()
    };
    let load = system.load_matrix(&beam, &AxialLoad::from_acceleration(20.0));
    assert_close(quadratic(&load), 20.0 * moment, 1.0e-12, "moment");
    assert!(quadratic(&system.stiffness(&beam)).abs() < 1.0e-9);
  }
}

// T13. Buckling.

/// A push of `force` on the nose and nothing else.
fn end_load(station: f64, force: f64) -> AxialLoad<f64>
{
  AxialLoad
  {
    acceleration: 0.0,
    forces: vec![AxialForce { station, force: -force }],
  }
}

/// The load factor lies above the exact one by the error of the element, whose
/// size for a uniform load is `(k l)^4 / 720` with `k^2 = N / EI`.
fn assert_buckles_at(
  critical: f64,
  exact: f64,
  largest_wave: f64,
  context: &str)
{
  assert!(critical > exact, "{context}");
  assert_close(critical, exact, 1.1 * largest_wave.powi(4) / 720.0, context);
}

#[test]
fn columns_buckle_at_eulers_loads()
{
  let beam = uniform_beam(unit_section(), 1.0);
  let critical = |aft, fore, load: &AxialLoad<f64>| {
    critical_load_factor(&beam, &model(EulerBernoulli, aft, fore, 0.05), load)
      .unwrap().unwrap()
  };
  let push = end_load(1.0, 1.0);
  // tan b = b: b = 4.493409458.
  let one_pin =
    brent_root(|b: f64| b.tan() - b, 4.4, 4.6, 1.0e-14, 100).unwrap();
  for (aft, fore, wave_number) in [
    (Pinned, Pinned, PI),
    (Clamped, Free, PI / 2.0),
    (Clamped, Clamped, 2.0 * PI),
    // Free ends under a dead push: theta' = 0 at both, theta = cos(pi x).
    (Free, Free, PI),
    (Clamped, Pinned, one_pin),
    // The rotation about the pin is not counted: theta = cos(pi x) again.
    (Pinned, Free, PI),
  ]
  {
    assert_buckles_at(
      critical(aft, fore, &push), wave_number * wave_number,
      0.05 * wave_number, &format!("{aft:?}-{fore:?}"));
  }
  // Under its own weight, mass 1: (46) and (47).
  let weight = AxialLoad::from_acceleration(1.0);
  for (aft, exact) in [(Clamped, 7.83734744), (Free, 25.6381814)]
  {
    assert_buckles_at(
      critical(aft, Free, &weight), exact, 0.05 * exact.sqrt(), "weight");
  }
}

#[test]
fn shear_lowers_the_buckling_load_as_engesser_says()
{
  let section = SectionProperties { shear_stiffness: 40.0, ..unit_section() };
  let critical = critical_load_factor(
    &uniform_beam(section, 1.0), &model(Timoshenko, Pinned, Pinned, 0.05),
    &end_load(1.0, 1.0)).unwrap().unwrap();
  assert_buckles_at(
    critical, PI * PI / (1.0 + PI * PI / 40.0), 0.05 * PI, "Engesser");
}

#[test]
fn a_column_pushed_below_its_top_buckles_like_the_part_below()
{
  // (45) for a length of 0.43 m in five elements. The rest stays straight.
  let section = SectionProperties { shear_stiffness: 50.0, ..unit_section() };
  let critical = critical_load_factor(
    &uniform_beam(section, 1.0), &model(Timoshenko, Clamped, Free, 0.1),
    &end_load(0.43, 1.0)).unwrap().unwrap();
  let euler = (PI / 0.86).powi(2);
  assert_buckles_at(
    critical, euler / (1.0 + euler / 50.0), PI / 10.0, "below the top");
}

#[test]
fn a_stubby_column_shears_off_at_its_foot()
{
  // Under its own weight, which equals kappa G A and EI / l^2. By (46) it could
  // carry 7.8 times as much, but N = kappa G A at the foot. A strain in the
  // lowest element alone, linear in it, gives 1 / (1 - xi l) with the lower of
  // the two Gauss points xi, and the elements can do no worse.
  let gauss_point = 0.5 * (1.0 - 1.0 / 3.0_f64.sqrt());
  for length in [0.1, 0.05]
  {
    let critical = critical_load_factor(
      &uniform_beam(unit_section(), 1.0),
      &model(Timoshenko, Clamped, Free, length),
      &AxialLoad::from_acceleration(1.0)).unwrap().unwrap();
    let bound = 1.0 / (1.0 - gauss_point * length);
    assert!(critical > 1.0 && critical < bound * (1.0 + 1.0e-12),
      "{critical} is not between 1 and {bound}");
  }
}

#[test]
fn a_stepped_column_buckles_at_the_root_of_its_equation()
{
  // (48) with EI = 1 over 0.6 at the clamp and 0.3 over 0.4.
  let upper = SectionProperties { bending_stiffness: 0.3, ..unit_section() };
  let beam = VehicleBeam::new(
    vec![
      row(0.0, unit_section()), row(0.6, unit_section()), row(0.6, upper),
      row(1.0, upper)],
    Vec::new(), Vec::new()).unwrap();
  let critical = critical_load_factor(
    &beam, &model(EulerBernoulli, Clamped, Free, 0.05), &end_load(1.0, 1.0))
    .unwrap().unwrap();
  let exact = brent_root(|p: f64| {
    let (k1, k2) = (p.sqrt(), (p / 0.3).sqrt());
    (0.6 * k1).tan() * (0.4 * k2).tan() - k2 / k1
  }, 1.0, 2.4, 1.0e-13, 100).unwrap();
  assert_buckles_at(critical, exact, 0.05 * (exact / 0.3).sqrt(), "stepped");
}

#[test]
fn a_beam_that_is_pulled_does_not_buckle()
{
  let beam = uniform_beam(unit_section(), 1.0);
  for (aft, fore) in [(Free, Free), (Clamped, Free), (Pinned, Pinned)]
  {
    let model = model(EulerBernoulli, aft, fore, 0.2);
    let pull = end_load(1.0, -1.0);
    assert_eq!(critical_load_factor(&beam, &model, &pull), Ok(None));
    let nothing = AxialLoad::from_acceleration(0.0);
    assert_eq!(critical_load_factor(&beam, &model, &nothing), Ok(None));
  }
}

#[test]
fn a_free_beam_in_net_tension_buckles_where_it_is_compressed()
{
  // A thrust P at the aft end is held by a force P + T at 0.7, and the nose is
  // pulled by T = 4 P. The integral of N is 0.7 P - 0.3 T < 0. With EI = l = 1 a
  // free end has theta' = 0, so theta = cos kx below and cosh q(1 - x) above,
  // k^2 = f P, q^2 = f T: k tan 0.7 k = q tanh 0.3 q.
  let load = AxialLoad
  {
    acceleration: 0.0,
    forces: vec![
      AxialForce { station: 1.0, force: 4.0 },
      AxialForce { station: 0.7, force: -5.0 }],
  };
  let beam = uniform_beam(unit_section(), 1.0);
  assert_close(load.compression(&beam, 0.3), 1.0, 1.0e-15, "compression");
  assert_close(load.compression(&beam, 0.8), -4.0, 1.0e-15, "tension");
  let k = brent_root(
    |k: f64| (0.7 * k).tan() - 2.0 * (0.6 * k).tanh(), 0.5, 2.0, 1.0e-14, 100)
    .unwrap();
  let factor = critical_load_factor(
    &beam, &model(EulerBernoulli, Free, Free, 0.05), &load).unwrap().unwrap();
  assert!(factor >= k * k * (1.0 - 1.0e-10));
  // (22) with the faster decay q = 2 k of the two.
  assert_close(factor, k * k, (0.05 * 2.0 * k).powi(4) / 720.0, "net tension");
}

// T14. The thrust that turns with the engine mount.

/// `det(1 - D^-1 (K_N + T phi psi^T + lambda))` with `D = diag(omega^2)`: zero
/// where `lambda` is a squared frequency of the stiffness (43). The division by
/// `D` keeps the determinant near one.
fn follower_determinant(
  modes: &BendingModes<f64>,
  load_matrix: &DenseMatrix<f64>,
  thrust: f64,
  mount: f64,
  lambda: f64) -> f64
{
  let count = modes.angular_frequencies().len();
  let mut matrix = DenseMatrix::zeros(count, count);
  for i in 0..count
  {
    let squared = modes.angular_frequencies()[i].powi(2);
    let displacement = modes.displacement(i, mount).unwrap();
    for j in 0..count
    {
      let load = load_matrix.get(i, j)
        + thrust * displacement * modes.rotation(j, mount).unwrap();
      matrix.add_to(i, j, -load / squared);
    }
    matrix.add_to(i, i, 1.0 - lambda / squared);
  }
  LuFactorization::factorize(&matrix).unwrap().determinant()
}

/// Sign changes of `f` between `lower` and `upper` on a grid of `step`, each
/// followed to its root.
fn roots_between<F: Fn(f64) -> f64>(f: F, lower: f64, upper: f64, step: f64)
  -> Vec<f64>
{
  let mut roots = Vec::new();
  let mut start = (lower, f(lower));
  while start.0 < upper
  {
    let end = (start.0 + step, f(start.0 + step));
    if start.1 * end.1 < 0.0
    {
      roots.push(brent_root(&f, start.0, end.0, 1.0e-10, 200).unwrap());
    }
    start = end;
  }
  roots
}

#[test]
fn a_thrust_that_follows_the_structure_gives_the_exact_frequencies()
{
  let beam = uniform_beam(unit_section(), 1.0);
  let modes = BendingModes::new(
    &beam, &model(EulerBernoulli, Free, Free, 0.05), 40).unwrap();
  // The mass is one, so the thrust is the acceleration.
  let unit_load = modes.geometric_stiffness(
    &beam, &AxialLoad::from_acceleration(1.0)).unwrap();

  // One mode at unit end displacement: ThrustVectorControl.md, section 9.3.
  let end = modes.displacement(0, 0.0).unwrap();
  let discretization = (FREE_FREE[0] * 0.05).powi(4) / 360.0;
  assert_close(end * end, 4.0, 1.1 * discretization, "end displacement");
  assert_close(unit_load.get(0, 0) / (end * end), 6.185, 1.0e-4, "softening");
  assert_close(
    -modes.rotation(0, 0.0).unwrap() / end, 4.647, 1.0e-4, "follower");

  let squares = |thrust: f64, step: f64| {
    let mut load = DenseMatrix::zeros(40, 40);
    for i in 0..40
    {
      for j in 0..40
      {
        load.set(i, j, thrust * unit_load.get(i, j));
      }
    }
    roots_between(
      |lambda| follower_determinant(&modes, &load, thrust, 0.0, lambda),
      50.0, 4000.0, step)
  };
  // Power series of the differential equation, mpmath 1.3.0 at 30 digits.
  for (thrust, first, second) in [
    (0.0, 500.563901740, 3803.53708050),
    (25.0, 353.093719592, 3219.72861255),
    (100.0, 194.554351616, 1160.20732957),
  ]
  {
    let roots = squares(thrust, 200.0);
    assert_eq!(roots.len(), 2, "{thrust}");
    // k^4 - T k^2 = w^2 at the aft end, and (22). Two roots that approach each
    // other magnify the error by the inverse of their distance.
    let wave_squared: f64 =
      0.5 * thrust + (0.25 * thrust * thrust + second).sqrt();
    let allowed = (wave_squared * 0.05 * 0.05).powi(2) / 720.0
      * 3803.5 / (second - first);
    assert_close(roots[0], first, allowed, "first");
    assert_close(roots[1], second, allowed, "second");
  }
  // The two meet at 109.689 and leave the real axis: flutter.
  assert_eq!(squares(109.0, 100.0).len(), 2);
  assert_eq!(squares(110.5, 100.0).len(), 0);
}

// T15. The shell as a beam.

#[test]
fn the_shell_helper_matches_the_exact_annulus()
{
  let shell = ThinCircularShell
  {
    radius: 4.5,
    thickness: 0.004,
    youngs_modulus: 2.0e11,
    poisson_ratio: 0.3,
    density: 7900.0,
  };
  // The second one is the largest allowed: a quarter of a percent.
  for thickness in [0.004, 0.45]
  {
    let section = ThinCircularShell { thickness, ..shell }.section().unwrap();
    let (outer, inner) = (4.5 + 0.5 * thickness, 4.5 - 0.5 * thickness);
    let area = PI * (outer * outer - inner * inner);
    let second_moment = PI / 4.0 * (outer.powi(4) - inner.powi(4));
    let error = 1.01 * (thickness / 9.0_f64).powi(2) + 1.0e-12;
    assert_close(section.axial_stiffness, 2.0e11 * area, 1.0e-12, "EA");
    assert_close(section.mass_per_length, 7900.0 * area, 1.0e-12, "m");
    assert_close(
      section.bending_stiffness, 2.0e11 * second_moment, error, "EI");
    assert_close(
      section.rotary_inertia_per_length, 7900.0 * second_moment, error, "J");
    assert_close(
      section.torsional_stiffness, 2.0e11 / 2.6 * 2.0 * second_moment, error,
      "GJ");
  }
}

#[test]
fn a_hemispherical_bottom_gives_by_the_growth_of_a_sphere()
{
  // Equation (29) with the growth of a sphere under pressure: strain
  // p r (1 - nu) / (2 E t) in every direction, half the volume of the sphere.
  let shell = ThinCircularShell
  {
    radius: 4.5_f64,
    thickness: 0.004,
    youngs_modulus: 2.0e11,
    poisson_ratio: 0.3,
    density: 7900.0,
  };
  let pressure = 1.0e5;
  let strain = pressure * 4.5 * 0.7 / (2.0 * 2.0e11 * 0.004);
  let growth = 2.0 / 3.0 * PI * 4.5_f64.powi(3)
    * ((1.0_f64 + strain).powi(3) - 1.0);
  let force = pressure * PI * 20.25;
  assert_close(
    shell.hemispherical_bottom_stiffness().unwrap(),
    force / (growth / (PI * 20.25)), 2.0 * strain, "bottom");
}

/// `omega^2` of the bending wave of wave number `k` in a membrane shell that
/// holds liquid: strain energy (4) for a wave, and the kinetic energy with the
/// apparent mass of the liquid. `liquid` is the liquid's mass over the wall's.
fn shell_wave(shell: &ThinCircularShell<f64>, liquid: f64, k: f64) -> f64
{
  let radius = shell.radius;
  let nu = shell.poisson_ratio;
  let extension =
    shell.youngs_modulus * shell.thickness / (1.0 - nu * nu);
  let shear = shell.youngs_modulus * shell.thickness / (2.0 * (1.0 + nu));
  let wall = shell.density * shell.thickness;
  // I_1(z) / (z I_1'(z)) from the power series of I_1.
  let z = k * radius;
  let (mut value, mut derivative, mut term) = (0.0, 0.0, 0.5 * z);
  for n in 0..30
  {
    value += term;
    derivative += (2 * n + 1) as f64 * term / z;
    term *= 0.25 * z * z / ((n + 1) as f64 * (n + 2) as f64);
  }
  let radial = 2.0 * liquid * wall * value / (z * derivative);
  // Amplitudes (Psi, V, W) of (3): -R psi cos, -V sin, (V + W) cos.
  let stiffness = DenseMatrix::from_rows(&[
    [extension * (radius * k).powi(2) + shear, -shear * k, extension * nu * k],
    [-shear * k, shear * k * k, 0.0],
    [extension * nu * k, 0.0, extension / (radius * radius)],
  ]).unwrap();
  let both = wall + radial;
  let mass = DenseMatrix::from_rows(&[
    [wall * radius * radius, 0.0, 0.0],
    [0.0, wall + both, both],
    [0.0, both, both],
  ]).unwrap();
  generalized_symmetric_eigen_decomposition(&stiffness, &mass).unwrap()
    .values[0]
}

/// The same wave in a beam: the smaller root of (12) for `sin kx`.
fn beam_wave(section: &SectionProperties<f64>, liquid: f64, k: f64) -> f64
{
  let mass = section.mass_per_length * (1.0 + liquid);
  let inertia = section.rotary_inertia_per_length;
  let shear = section.shear_stiffness;
  let bending = section.bending_stiffness * k * k + shear;
  // m J w^4 - (m bending + J shear k^2) w^2 + shear k^2 (bending - shear) = 0.
  let half = 0.5 * (mass * bending + inertia * shear * k * k);
  let last = shear * k * k * section.bending_stiffness * k * k;
  last / (half + (half * half - mass * inertia * last).sqrt())
}

#[test]
fn the_shear_stiffness_is_that_of_a_wave_in_a_membrane_shell()
{
  let shell = ThinCircularShell
  {
    radius: 4.5,
    thickness: 0.004,
    youngs_modulus: 2.0e11,
    poisson_ratio: 0.3,
    density: 7900.0,
  };
  let section = shell.section().unwrap();
  let excess = |section: &SectionProperties<f64>, liquid: f64, z: f64| {
    let k = z / shell.radius;
    (beam_wave(section, liquid, k) / shell_wave(&shell, liquid, k)).sqrt() - 1.0
  };
  // Dry: right to order (kR)^2, so the error falls with the fourth power.
  // 1.000006 and 1.000056 by mpmath 1.3.0 at 60 digits.
  let (near, far) = (excess(&section, 0.0, 0.1), excess(&section, 0.0, 0.2));
  assert!(near > 0.0 && far < 1.0e-4, "{near} {far}");
  assert_close(far / near, 16.0, 0.05, "fourth power");
  // Without the change of shape of the section, kappa = 1/2 for a thin tube,
  // it would fall only with the square.
  let round = SectionProperties
  {
    shear_stiffness: 0.25 * section.axial_stiffness / 1.3,
    ..section
  };
  assert!(excess(&round, 0.0, 0.1) < -5.0e-4);
  // Equation (9) for a full tank: the frequency of the beam is 0.24, 0.70 and
  // 3.0 percent low at these wave numbers.
  for (z, ratio) in [(0.1, 0.9975793), (0.176, 0.9929824), (0.5, 0.9695419)]
  {
    assert_close(1.0 + excess(&section, 10.0, z), ratio, 1.0e-6, "full tank");
  }
  // (9) itself: c_2 = 2.8 dry and 1.845454 with ten times the wall's mass.
  for (liquid, expected) in [(0.0, 2.8), (10.0, 1.845454545)]
  {
    let coefficient = |z: f64| {
      let k = z / shell.radius;
      let thin = section.bending_stiffness * k.powi(4)
        / (section.mass_per_length * (1.0 + liquid));
      (1.0 - shell_wave(&shell, liquid, k) / thin) / (z * z)
    };
    let (coarse, fine) = (coefficient(0.05), coefficient(0.025));
    assert_close(
      fine + (fine - coarse) / 3.0, expected, 5.0e-5, "second order");
  }
}

// T16. The shapes on the particles of flexible_body.

#[test]
fn particles_of_the_reference_loading_have_unit_modal_mass_and_no_coupling()
{
  use AssumedShape::{Axial, BendingY, BendingZ, Torsion, Unassigned};

  let beam = small_vehicle();
  let coordinates = [
    BendingY(0), Unassigned, BendingZ(0), Axial(1), BendingY(1), Torsion(0),
    Axial(0)];
  let basis = ModalBasis::new(
    &beam, &BeamModel::in_flight(0.1), coordinates).unwrap();
  let mut integrals = ShapeIntegrals::<f64, 7>::zero();
  // Every node of the three meshes is at a multiple of 5 mm.
  visit_stations(&beam, 200, |x, weight, section| {
    let gyration =
      (section.rotary_inertia_per_length / section.mass_per_length).sqrt();
    let ring = basis.structure_section(x).unwrap()
      .ring_of_particles::<4>(weight * section.mass_per_length, gyration)
      .unwrap();
    ring.iter().for_each(|particle| integrals.add_particle(particle));
    for (index, column) in beam.liquid_columns().iter().enumerate()
    {
      if x > column.bottom_station && x < column.surface_station()
      {
        let point = basis.liquid_section(index, x).unwrap().point(0.0, 0.0);
        integrals.add_particle(
          &MassParticle::new(weight * column.mass_per_length(), &point)
            .unwrap());
      }
    }
  });
  for p in beam.point_masses()
  {
    let gyration = (p.transverse_inertia / p.mass).sqrt();
    basis.structure_section(p.station).unwrap()
      .ring_of_particles::<4>(p.mass, gyration).unwrap().iter()
      .for_each(|particle| integrals.add_particle(particle));
  }
  assert_close(integrals.mass, beam.total_mass(), 1.0e-12, "mass");
  for i in 0..7
  {
    for axis in 0..3
    {
      assert!(integrals.translation_coupling[i][axis].abs() < 1.0e-12, "S {i}");
      assert!(integrals.rotation_coupling[i][axis].abs() < 1.0e-12, "H {i}");
    }
    for j in 0..7
    {
      let expected = if i == j && i != 1 { 1.0 } else { 0.0 };
      assert!((integrals.modal_mass[i][j] - expected).abs() < 1.0e-11,
        "{i} {j}: {}", integrals.modal_mass[i][j]);
    }
  }

  // Stiffness, damping and load on the same coordinates.
  let omega = basis.angular_frequencies();
  assert_eq!(omega[0], basis.bending().angular_frequencies()[0]);
  assert_eq!(omega[2], omega[0]);
  assert_eq!(omega[3], basis.axial().angular_frequencies()[1]);
  assert_eq!(omega[5], basis.torsion().angular_frequencies()[0]);
  assert_eq!(omega[1], 0.0);
  let structure = basis.structural_model(&[0.01; 7]).unwrap();
  assert_eq!(structure.stiffness[4][4], omega[4] * omega[4]);
  assert_close(structure.damping[4][4], 0.02 * omega[4], 1.0e-15, "damping");
  assert_eq!(structure.stiffness[0][4], 0.0);

  let load = AxialLoad::from_acceleration(20.0);
  let softening = basis.geometric_stiffness(&beam, &load).unwrap();
  let bending = basis.bending().geometric_stiffness(&beam, &load).unwrap();
  let products = basis.slope_products(-0.3, 0.7).unwrap();
  let slopes = basis.bending().slope_products(-0.3, 0.7).unwrap();
  // The bending mode behind each coordinate, by plane.
  let plane =
    [Some((0, 0)), None, Some((1, 0)), None, Some((0, 1)), None, None];
  for i in 0..7
  {
    for j in 0..7
    {
      let (expected, expected_product) = match (plane[i], plane[j])
      {
        (Some((p, a)), Some((q, b))) if p == q =>
          (bending.get(a, b), slopes.get(a, b)),
        _ => (0.0, 0.0),
      };
      assert_eq!(softening[i][j], expected, "{i} {j}");
      assert_eq!(products[i][j], expected_product, "{i} {j}");
    }
  }
}

#[test]
fn another_loading_of_the_same_vehicle_softens_the_same_shapes()
{
  // Drained tanks, a table with one more row, and a payload where the modes have
  // no node: the right side of (41) with the masses of the moment.
  let full = small_vehicle();
  let modes = BendingModes::new(&full, &BeamModel::in_flight(0.1), 3).unwrap();
  let mut columns = full.liquid_columns().to_vec();
  columns[0].height *= 0.37;
  columns.pop();
  let mut stations = full.stations().to_vec();
  let extra = SectionProperties
    { mass_per_length: 1.7, ..stations[0].section };
  stations.insert(1, row(-0.17, extra));
  let mut points = full.point_masses().to_vec();
  points.push(point(0.567, 0.3, 0.0));
  let drained = VehicleBeam::new(stations, points, columns).unwrap();
  let left = modes.geometric_stiffness(
    &drained, &AxialLoad::from_acceleration(20.0)).unwrap();
  let mut right = DenseMatrix::<f64>::zeros(3, 3);
  visit_lateral_masses(&drained, 100, |x, mass, _| {
    let products = modes.slope_products(-0.3, x).unwrap();
    for i in 0..3
    {
      for j in 0..3
      {
        right.add_to(i, j, 20.0 * mass * products.get(i, j));
      }
    }
  });
  for i in 0..3
  {
    for j in 0..3
    {
      let scale = (left.get(i, i) * left.get(j, j)).sqrt();
      assert!((left.get(i, j) - right.get(i, j)).abs() < 1.0e-13 * scale,
        "{i} {j}: {} {}", left.get(i, j), right.get(i, j));
    }
  }
}

// T17. Units.

#[test]
fn frequencies_and_shapes_scale_with_the_units()
{
  // One new metre, kilogram and second in old ones.
  let (metre, kilogram, second) = (0.37, 5.1, 2.3);
  let newton = kilogram * metre / (second * second);
  let beam = small_vehicle();
  let stations = beam.stations().iter().map(|row| BeamStation
  {
    station: row.station / metre,
    section: SectionProperties
    {
      bending_stiffness:
        row.section.bending_stiffness / (newton * metre * metre),
      shear_stiffness: row.section.shear_stiffness / newton,
      axial_stiffness: row.section.axial_stiffness / newton,
      torsional_stiffness:
        row.section.torsional_stiffness / (newton * metre * metre),
      mass_per_length: row.section.mass_per_length * metre / kilogram,
      rotary_inertia_per_length:
        row.section.rotary_inertia_per_length / (kilogram * metre),
    },
  }).collect();
  let inertia = kilogram * metre * metre;
  let points = beam.point_masses().iter().map(|p| PointMass
  {
    station: p.station / metre,
    mass: p.mass / kilogram,
    transverse_inertia: p.transverse_inertia / inertia,
    axial_inertia: p.axial_inertia / inertia,
  }).collect();
  let columns = beam.liquid_columns().iter().map(|c| LiquidColumn
  {
    bottom_station: c.bottom_station / metre,
    height: c.height / metre,
    area: c.area / (metre * metre),
    density: c.density * metre * metre * metre / kilogram,
    effective_bulk_modulus:
      c.effective_bulk_modulus * metre * metre / newton,
    wall_poisson_ratio: c.wall_poisson_ratio,
    bottom_stiffness: c.bottom_stiffness * metre / newton,
  }).collect();
  let scaled = VehicleBeam::new(stations, points, columns).unwrap();
  let coordinates = [
    AssumedShape::BendingY(0), AssumedShape::BendingY(2),
    AssumedShape::Axial(0), AssumedShape::Axial(3), AssumedShape::Torsion(1)];
  let old = ModalBasis::new(
    &beam, &BeamModel::in_flight(0.1), coordinates).unwrap();
  let new = ModalBasis::new(
    &scaled, &BeamModel::in_flight(0.1 / metre), coordinates).unwrap();
  let root = kilogram.sqrt();
  let (here, there) = (0.23, 0.23 / metre);
  let section = old.structure_section(here).unwrap();
  let scaled_section = new.structure_section(there).unwrap();
  for i in 0..5
  {
    assert_close(
      new.angular_frequencies()[i], second * old.angular_frequencies()[i],
      1.0e-10, "frequency");
    let small = 1.0e-10 * root;
    assert!((scaled_section.lateral_y[i] - root * section.lateral_y[i]).abs()
      < small);
    assert!((scaled_section.axial[i] - root * section.axial[i]).abs() < small);
    assert!((scaled_section.slope_y[i] - root * metre * section.slope_y[i])
      .abs() < small);
    assert!((scaled_section.torsion[i] - root * metre * section.torsion[i])
      .abs() < small);
  }
  let load = |acceleration: f64, force: f64| AxialLoad
  {
    acceleration,
    forces: vec![AxialForce { station: here, force }],
  };
  let old_model = BeamModel::in_flight(0.1);
  let old_factor = critical_load_factor(
    &beam, &old_model, &AxialLoad { ..load(20.0, -3.0) }).unwrap().unwrap();
  let mut scaled_load =
    load(20.0 * second * second / metre, -3.0 / newton);
  scaled_load.forces[0].station = there;
  let new_factor = critical_load_factor(
    &scaled, &BeamModel::in_flight(0.1 / metre), &scaled_load)
    .unwrap().unwrap();
  assert_close(new_factor, old_factor, 1.0e-10, "load factor");
}

// T18. Refusals.

#[test]
fn a_shell_that_is_not_thin_or_not_physical_is_refused()
{
  use StructuralModesError::*;

  let shell = ThinCircularShell
  {
    radius: 4.5,
    thickness: 0.004,
    youngs_modulus: 2.0e11,
    poisson_ratio: 0.3,
    density: 7900.0,
  };
  for wrong in [0.0, -1.0, f64::NAN, f64::INFINITY]
  {
    for shell in [
      ThinCircularShell { radius: wrong, ..shell },
      ThinCircularShell { thickness: wrong, ..shell },
      ThinCircularShell { youngs_modulus: wrong, ..shell },
      ThinCircularShell { density: wrong, ..shell },
    ]
    {
      assert_eq!(shell.section(), Err(NonPositiveShellProperty));
      assert_eq!(
        shell.hemispherical_bottom_stiffness(), Err(NonPositiveShellProperty));
      assert_eq!(
        LiquidColumn::in_shell(&shell, 0.0, 1.0, 1.0, 1.0, 1.0),
        Err(NonPositiveShellProperty));
    }
    for (height, density, bulk, bottom) in [
      (wrong, 1.0, 1.0, 1.0), (1.0, wrong, 1.0, 1.0), (1.0, 1.0, wrong, 1.0),
      (1.0, 1.0, 1.0, wrong)]
    {
      assert_eq!(
        LiquidColumn::in_shell(&shell, 0.0, height, density, bulk, bottom),
        Err(NonPositiveLiquidProperty));
    }
  }
  // A core larger than the tank, one of negative size, and one that leaves the
  // liquid less than 2 nu of the section.
  let section = PI * shell.radius * shell.radius;
  let room = 2.0 * shell.poisson_ratio;
  for core in [
    1.1 * section, section, -0.1 * section, (1.001 - room) * section, f64::NAN]
  {
    assert_eq!(
      LiquidColumn::around_core(&shell, core, 0.0, 1.0, 1.0, 1.0, 1.0),
      Err(NonPositiveLiquidProperty));
  }
  assert!(LiquidColumn::around_core(
    &shell, (0.999 - room) * section, 0.0, 1.0, 1.0, 1.0, 1.0).is_ok());
  // Four millimetres given as 4.
  assert_eq!(
    ThinCircularShell { thickness: 4.0, ..shell }.section(),
    Err(ShellNotThin));
  for poisson_ratio in [-0.01, 0.51, f64::NAN]
  {
    assert_eq!(
      ThinCircularShell { poisson_ratio, ..shell }.section(),
      Err(PoissonRatioOutOfRange));
  }
  assert!(ThinCircularShell { poisson_ratio: 0.0, ..shell }.section().is_ok());
  assert!(ThinCircularShell { poisson_ratio: 0.5, ..shell }.section().is_ok());
}

#[test]
fn a_table_that_does_not_describe_a_vehicle_is_refused()
{
  use StructuralModesError::*;

  let section = unit_section();
  let beam = |rows: Vec<BeamStation<f64>>| {
    VehicleBeam::new(rows, Vec::new(), Vec::new()).err()
  };
  assert_eq!(beam(Vec::new()), Some(TooFewStations));
  assert_eq!(beam(vec![row(0.0, section)]), Some(TooFewStations));
  for (stations, index) in [
    (vec![0.0, -1.0], 1), (vec![0.0, 2.0, 1.0], 2), (vec![f64::NAN, 1.0], 0),
    (vec![0.0, f64::NAN], 1), (vec![0.0, f64::INFINITY], 1),
    (vec![0.0, 1.0, 1.0, 1.0, 2.0], 3)]
  {
    let rows = stations.iter().map(|&x| row(x, section)).collect();
    assert_eq!(beam(rows), Some(StationsNotAscending { index }));
  }
  for stations in [vec![0.0, 0.0, 1.0], vec![0.0, 1.0, 1.0], vec![0.0, 0.0]]
  {
    let rows = stations.iter().map(|&x| row(x, section)).collect();
    assert_eq!(beam(rows), Some(JumpAtEnd));
  }
  for wrong in [0.0, -1.0, f64::NAN, f64::INFINITY]
  {
    for section in [
      SectionProperties { bending_stiffness: wrong, ..section },
      SectionProperties { shear_stiffness: wrong, ..section },
      SectionProperties { axial_stiffness: wrong, ..section },
      SectionProperties { torsional_stiffness: wrong, ..section },
      SectionProperties { mass_per_length: wrong, ..section },
    ]
    {
      assert_eq!(
        beam(vec![row(0.0, unit_section()), row(1.0, section)]),
        Some(NonPositiveSectionProperty { index: 1 }));
    }
  }
  for rotary_inertia_per_length in [-1.0, f64::NAN, f64::INFINITY]
  {
    let section = SectionProperties { rotary_inertia_per_length, ..section };
    assert_eq!(
      beam(vec![row(0.0, section), row(1.0, section)]),
      Some(NegativeRotaryInertia { index: 0 }));
  }

  let rows = vec![row(0.0, section), row(1.0, section)];
  let fine = point(0.5, 1.0, 1.0);
  for wrong in [-1.0, f64::NAN, f64::INFINITY]
  {
    for bad in [
      PointMass { mass: wrong, ..fine },
      PointMass { transverse_inertia: wrong, ..fine },
      PointMass { axial_inertia: wrong, ..fine },
    ]
    {
      assert_eq!(
        VehicleBeam::new(rows.clone(), vec![fine, bad], Vec::new()).err(),
        Some(InvalidPointMass { index: 1 }));
    }
  }
  for station in [-0.001, 1.001, f64::NAN]
  {
    assert_eq!(
      VehicleBeam::new(
        rows.clone(), vec![PointMass { station, ..fine }], Vec::new()).err(),
      Some(PointMassOutsideBeam { index: 0 }));
  }

  let column = LiquidColumn
  {
    bottom_station: 0.2,
    height: 0.5,
    area: 1.0,
    density: 1.0,
    effective_bulk_modulus: 1.0,
    wall_poisson_ratio: 0.3,
    bottom_stiffness: 1.0,
  };
  let with = |column: LiquidColumn<f64>| {
    VehicleBeam::new(rows.clone(), Vec::new(), vec![column]).err()
  };
  assert_eq!(with(column), None);
  for wrong in [0.0, -1.0, f64::NAN, f64::INFINITY]
  {
    for bad in [
      LiquidColumn { height: wrong, ..column },
      LiquidColumn { area: wrong, ..column },
      LiquidColumn { density: wrong, ..column },
      LiquidColumn { effective_bulk_modulus: wrong, ..column },
      LiquidColumn { bottom_stiffness: wrong, ..column },
    ]
    {
      assert_eq!(with(bad), Some(InvalidLiquidColumn { index: 0 }));
    }
  }
  for bad in [
    LiquidColumn { wall_poisson_ratio: 0.6, ..column },
    LiquidColumn { wall_poisson_ratio: -0.1, ..column },
    LiquidColumn { bottom_station: f64::NAN, ..column },
  ]
  {
    assert_eq!(with(bad), Some(InvalidLiquidColumn { index: 0 }));
  }
  for (bottom_station, height) in [(-0.1, 0.5), (0.6, 0.5)]
  {
    assert_eq!(
      with(LiquidColumn { bottom_station, height, ..column }),
      Some(LiquidColumnOutsideBeam { index: 0 }));
  }
  // Shorter than sqrt(epsilon) lengths of the beam: both ends are one node.
  let film = VehicleBeam::new(
    rows, Vec::new(), vec![LiquidColumn { height: 1.0e-9, ..column }]).unwrap();
  assert_eq!(
    AxialModes::new(&film, &BeamModel::in_flight(0.2), 1).err(),
    Some(LiquidColumnTooShort { index: 0 }));
  assert!(
    ModalBasis::new(
      &film, &BeamModel::in_flight(0.2), [AssumedShape::BendingY(0)]).is_ok());
}

#[test]
fn a_mesh_or_a_mode_that_cannot_be_trusted_is_refused()
{
  use StructuralModesError::*;

  let beam = uniform_beam(unit_section(), 1.0);
  let hermite =
    |length: f64| model(EulerBernoulli, Free, Free, length);
  for length in [0.0, -1.0, f64::NAN, f64::INFINITY]
  {
    assert_eq!(
      BendingModes::new(&beam, &hermite(length), 1).err(),
      Some(NonPositiveElementLength));
  }
  assert_eq!(
    BendingModes::new(&beam, &hermite(1.0 / 501.0), 1).err(),
    Some(TooManyElements));
  assert_eq!(
    BendingModes::new(&beam, &hermite(1.0e-300), 1).err(),
    Some(TooManyElements));
  // One element has two elastic modes, and a shaft without inertia none.
  assert!(BendingModes::new(&beam, &hermite(1.0), 2).is_ok());
  assert_eq!(
    BendingModes::new(&beam, &hermite(1.0), 3).err(), Some(TooManyModes));
  // Four values of the shear strain have no inertia of their own without J.
  assert_eq!(
    BendingModes::new(&beam, &BeamModel::in_flight(1.0), 5).err(),
    Some(TooManyModes));
  assert_eq!(
    TorsionalModes::new(&beam, &hermite(0.5), 1).err(), Some(TooManyModes));
  // No mode asked for, no question about inertia.
  assert!(TorsionalModes::new(&beam, &hermite(0.5), 0).is_ok());
  assert_eq!(
    ModalBasis::new(&beam, &hermite(0.5), [AssumedShape::BendingY(0)])
      .unwrap().angular_frequencies()[0],
    BendingModes::new(&beam, &hermite(0.5), 1).unwrap()
      .angular_frequencies()[0]);

  // An element of 1e-5 at the far end from the suppressed values, and a part
  // that is 1e14 times stiffer than the rest.
  let sliver = VehicleBeam::new(
    vec![
      row(0.0, unit_section()), row(1.0 - 1.0e-5, unit_section()),
      row(1.0, unit_section())],
    Vec::new(), Vec::new()).unwrap();
  assert_eq!(
    BendingModes::new(&sliver, &hermite(0.25), 1).err(), Some(LostToRoundOff));
  let hard = SectionProperties
  {
    bending_stiffness: 1.0e14,
    ..unit_section()
  };
  let block = VehicleBeam::new(
    vec![
      row(0.0, unit_section()), row(0.5, unit_section()), row(0.5, hard),
      row(1.0, hard)],
    Vec::new(), Vec::new()).unwrap();
  for error in [
    BendingModes::new(&block, &hermite(0.25), 1).err(),
    critical_load_factor(
      &block, &hermite(0.25), &AxialLoad::from_acceleration(1.0)).err()]
  {
    assert!(
      error == Some(LostToRoundOff)
        || error == Some(StiffnessNotPositiveDefinite),
      "{error:?}");
  }
  // An overflow: 12 EI / l^3 is infinite.
  let huge = SectionProperties
  {
    bending_stiffness: 1.0e307,
    ..unit_section()
  };
  assert_eq!(
    BendingModes::new(&uniform_beam(huge, 1.0), &hermite(0.1), 1).err(),
    Some(EigenvaluesNotFound));

  let modes = BendingModes::new(&beam, &hermite(0.25), 2).unwrap();
  assert_eq!(modes.displacement(2, 0.5), Err(ModeOutOfRange));
  for station in [-1.0e-9, 1.0 + 1.0e-9, f64::NAN]
  {
    assert_eq!(modes.displacement(0, station), Err(StationOutsideBeam));
    assert_eq!(modes.rotation(0, station), Err(StationOutsideBeam));
    assert_eq!(modes.slope(0, station), Err(StationOutsideBeam));
    assert_eq!(modes.slope_products(0.0, station), Err(StationOutsideBeam));
    assert_eq!(modes.slope_products(station, 1.0), Err(StationOutsideBeam));
  }
  let vehicle = small_vehicle();
  let axial = AxialModes::new(&vehicle, &BeamModel::in_flight(0.2), 1).unwrap();
  assert_eq!(axial.displacement(1, 0.0), Err(ModeOutOfRange));
  assert_eq!(axial.displacement(0, 0.8), Err(StationOutsideBeam));
  assert_eq!(axial.liquid_displacement(1, 0, 0.0), Err(ModeOutOfRange));
  assert_eq!(axial.liquid_displacement(0, 2, 0.0), Err(LiquidColumnOutOfRange));
  for station in [0.129, 0.331, f64::NAN]
  {
    assert_eq!(
      axial.liquid_displacement(0, 1, station), Err(StationOutsideLiquid));
  }
  let torsion =
    TorsionalModes::new(&vehicle, &BeamModel::in_flight(0.2), 1).unwrap();
  assert_eq!(torsion.twist(1, 0.0), Err(ModeOutOfRange));
  assert_eq!(torsion.twist(0, 0.8), Err(StationOutsideBeam));
  assert_eq!(
    ModalBasis::new(
      &vehicle, &BeamModel::in_flight(0.2),
      [AssumedShape::Axial(0), AssumedShape::Axial(0)]).err(),
    Some(RepeatedShape));
}

#[test]
fn a_slice_of_liquid_that_is_not_there_is_refused_by_every_basis()
{
  use StructuralModesError::{LiquidColumnOutOfRange, StationOutsideLiquid};

  let vehicle = small_vehicle();
  let model = BeamModel::in_flight(0.2);
  // The second column stands from 0.13 to 0.33, whatever the shapes are.
  for shape in [
    AssumedShape::Axial(0), AssumedShape::BendingY(0), AssumedShape::Torsion(0),
    AssumedShape::Unassigned]
  {
    let basis = ModalBasis::new(&vehicle, &model, [shape]).unwrap();
    assert_eq!(
      basis.liquid_section(2, 0.2).err(), Some(LiquidColumnOutOfRange));
    for station in [0.129, 0.331, f64::NAN]
    {
      assert_eq!(
        basis.liquid_section(1, station).err(), Some(StationOutsideLiquid));
    }
    // An inviscid liquid does not turn with its tank.
    let section = basis.liquid_section(1, 0.2).unwrap();
    assert_eq!(section.torsion[0], 0.0);
    let wall = basis.structure_section(0.2).unwrap();
    assert_eq!(section.lateral_y, wall.lateral_y);
    assert_eq!(section.slope_y, wall.slope_y);
  }
}

#[test]
fn liquid_can_be_asked_for_at_both_of_its_ends()
{
  // One surface is a node, the other column begins so little aft of a station
  // that the station is its node.
  let full = small_vehicle();
  let mut columns = full.liquid_columns().to_vec();
  columns[1].bottom_station = 0.1 - 1.0e-9;
  let beam = VehicleBeam::new(
    full.stations().to_vec(), full.point_masses().to_vec(), columns).unwrap();
  let modes = AxialModes::new(&beam, &BeamModel::in_flight(0.05), 2).unwrap();
  for (index, column) in beam.liquid_columns().iter().enumerate()
  {
    for (end, inward) in
      [(column.bottom_station, 1.0e-7), (column.surface_station(), -1.0e-7)]
    {
      for mode in 0..2
      {
        let at_end = modes.liquid_displacement(mode, index, end).unwrap();
        let inside =
          modes.liquid_displacement(mode, index, end + inward).unwrap();
        assert!((at_end - inside).abs() < 1.0e-5, "{at_end} {inside}");
        assert!(at_end.abs() > 1.0e-3);
      }
    }
  }
}

#[test]
fn a_hanging_beam_never_buckles_on_any_mesh()
{
  // In tension everywhere no factor is positive, so what the solver finds above
  // zero is rounding. It must not be taken for a load factor that was lost.
  let section = SectionProperties
  {
    bending_stiffness: 2.0,
    shear_stiffness: 50.0,
    mass_per_length: 3.0,
    ..unit_section()
  };
  let beam = uniform_beam(section, 2.0);
  let hanging = AxialLoad::from_acceleration(-1.0);
  for elements in 1..=24
  {
    for aft in [Free, Pinned, Clamped]
    {
      for fore in [Free, Pinned, Clamped]
      {
        let model = model(Timoshenko, aft, fore, 2.0 / elements as f64);
        assert_eq!(
          critical_load_factor(&beam, &model, &hanging), Ok(None),
          "{elements} elements, {aft:?}, {fore:?}");
      }
    }
  }
}

#[test]
fn a_load_that_does_not_fit_the_beam_is_refused()
{
  use StructuralModesError::*;

  let beam = uniform_beam(unit_section(), 1.0);
  let hermite = model(EulerBernoulli, Free, Free, 0.25);
  let modes = BendingModes::new(&beam, &hermite, 1).unwrap();
  let load = |acceleration: f64, station: f64, force: f64| AxialLoad
  {
    acceleration,
    forces: vec![AxialForce { station, force }],
  };
  for (wrong, error) in [
    (load(f64::NAN, 0.5, 1.0), NonFiniteLoad),
    (load(1.0, 0.5, f64::INFINITY), NonFiniteLoad),
    (load(1.0, 1.1, 1.0), LoadOutsideBeam),
    (load(1.0, f64::NAN, 1.0), LoadOutsideBeam),
  ]
  {
    assert_eq!(modes.geometric_stiffness(&beam, &wrong).err(), Some(error));
    assert_eq!(
      critical_load_factor(&beam, &hermite, &wrong).err(), Some(error));
  }
  for (aft, fore) in [(0.1, 1.0), (0.0, 0.9), (0.0, 1.1)]
  {
    let other = VehicleBeam::new(
      vec![row(aft, unit_section()), row(fore, unit_section())],
      Vec::new(), Vec::new()).unwrap();
    assert_eq!(
      modes.geometric_stiffness(&other, &AxialLoad::from_acceleration(1.0))
        .err(),
      Some(DifferentEnds));
  }
  // Mass 1, and a pull of 1/2 at the nose: the integral of N(x) = 1 - x - 1/2
  // is zero, and nothing says how far the beam turns.
  assert_eq!(
    critical_load_factor(&beam, &hermite, &load(1.0, 1.0, 0.5)).err(),
    Some(LoadWithoutNetCompression));
}

// T19. Limits of the arithmetic.

#[test]
fn single_precision_keeps_the_first_modes()
{
  let section = SectionProperties::<f32>
  {
    bending_stiffness: 1.0,
    shear_stiffness: 1.0,
    axial_stiffness: 1.0,
    torsional_stiffness: 1.0,
    mass_per_length: 1.0,
    rotary_inertia_per_length: 0.5,
  };
  let beam = VehicleBeam::<f32>::new(
    vec![
      BeamStation { station: 0.0, section },
      BeamStation { station: 1.0, section }],
    Vec::new(), Vec::new()).unwrap();
  let model = BeamModel::<f32>
  {
    theory: EulerBernoulli,
    aft_end: Free,
    fore_end: Free,
    maximum_element_length: 0.125,
  };
  let without_inertia = VehicleBeam::<f32>::new(
    beam.stations().iter().map(|row| BeamStation
    {
      station: row.station,
      section: SectionProperties
      {
        rotary_inertia_per_length: 0.0,
        ..row.section
      },
    }).collect(),
    Vec::new(), Vec::new()).unwrap();
  let bending = BendingModes::new(&without_inertia, &model, 2).unwrap();
  let axial = AxialModes::new(&beam, &model, 2).unwrap();
  let torsion = TorsionalModes::new(&beam, &model, 2).unwrap();
  for mode in 0..2
  {
    assert_close(
      bending.angular_frequencies()[mode].into(), FREE_FREE[mode].powi(2),
      1.0e-3, "bending");
    let exact = (mode + 1) as f64 * PI;
    assert_close(
      axial.angular_frequencies()[mode].into(), exact, 1.0e-3, "axial");
    assert_close(
      torsion.angular_frequencies()[mode].into(), exact, 1.0e-3, "torsion");
  }
  // Forty elements are too short for 24 bits.
  let fine = BeamModel { maximum_element_length: 0.025, ..model };
  assert_eq!(
    BendingModes::new(&without_inertia, &fine, 1).err(),
    Some(StructuralModesError::LostToRoundOff));
}

#[test]
fn single_precision_carries_ten_elements_and_not_fifteen()
{
  // The estimate (49) grows with more than the cube of their number: 5.7e-4 for
  // ten, 2.4e-3 for fifteen.
  let section = SectionProperties::<f32>
  {
    bending_stiffness: 1.0,
    shear_stiffness: 1.0,
    axial_stiffness: 1.0,
    torsional_stiffness: 1.0,
    mass_per_length: 1.0,
    rotary_inertia_per_length: 0.0,
  };
  let beam = VehicleBeam::<f32>::new(
    vec![
      BeamStation { station: 0.0, section },
      BeamStation { station: 1.0, section }],
    Vec::new(), Vec::new()).unwrap();
  let with = |elements: f32| {
    let model = BeamModel
    {
      theory: EulerBernoulli,
      aft_end: Free,
      fore_end: Free,
      maximum_element_length: 1.0 / elements,
    };
    BendingModes::new(&beam, &model, 1).err()
  };
  assert_eq!(with(10.0), None);
  assert_eq!(with(15.0), Some(StructuralModesError::LostToRoundOff));
}

#[test]
fn an_interval_of_three_limits_up_to_rounding_has_three_elements()
{
  let end = 0.1 + 0.2;
  assert!(end / 0.1 > 3.0);
  let beam = uniform_beam(unit_section(), end);
  let with = |length: f64| {
    BendingModes::new(&beam, &model(EulerBernoulli, Free, Free, length), 2)
      .unwrap()
  };
  assert_eq!(with(0.1), with(0.11));
  assert_ne!(with(0.1), with(0.0999));
}

#[test]
fn short_elements_and_stiff_parts_keep_the_frequencies()
{
  // An element of a ten-thousandth of the beam: 12 EI / l^3 = 1.2e13 is wrong
  // by 1e-3 in the 16th digit, against lambda = 500.
  let sliver = VehicleBeam::new(
    vec![
      row(0.0, unit_section()), row(0.5, unit_section()),
      row(0.5001, unit_section()), row(1.0, unit_section())],
    Vec::new(), Vec::new()).unwrap();
  let modes =
    frequencies(&sliver, &model(EulerBernoulli, Free, Free, 0.05), 3);
  for mode in 0..3
  {
    assert_close(modes[mode], FREE_FREE[mode].powi(2), 1.0e-4, "sliver");
  }

  // A part that is a million times stiffer, against transfer matrices.
  let hard = SectionProperties
  {
    bending_stiffness: 1.0e6,
    shear_stiffness: 1.0e8,
    ..deep_section()
  };
  let beam = VehicleBeam::new(
    vec![
      row(0.0, deep_section()), row(0.6, deep_section()), row(0.6, hard),
      row(1.0, hard)],
    Vec::new(), Vec::new()).unwrap();
  let piece = |length: f64, section: SectionProperties<f64>| Piece::Uniform
  {
    length,
    bending_stiffness: section.bending_stiffness,
    shear_compliance: 1.0 / section.shear_stiffness,
    mass_per_length: 1.0,
    rotary_inertia_per_length: 0.005,
  };
  let pieces = [piece(0.6, deep_section()), piece(0.4, hard)];
  for omega in frequencies(&beam, &BeamModel::in_flight(0.05), 2)
  {
    let exact = frequency_below(free_free, &pieces, omega, 1.0e-3);
    // Shear adds as much to (22) as bending in so deep a beam.
    assert_close(
      omega, exact, 3.0 * (0.05 * omega.sqrt()).powi(4) / 1440.0, "stiff part");
  }
}

#[test]
fn a_film_of_liquid_leaves_the_axial_frequencies_of_the_dry_vehicle()
{
  let empty = small_vehicle();
  let film = LiquidColumn { height: 1.0e-6, ..empty.liquid_columns()[1] };
  let dry = VehicleBeam::new(
    empty.stations().to_vec(), empty.point_masses().to_vec(), Vec::new())
    .unwrap();
  let wet = VehicleBeam::new(
    empty.stations().to_vec(), empty.point_masses().to_vec(), vec![film])
    .unwrap();
  let with = |beam: &VehicleBeam<f64>| {
    AxialModes::new(beam, &BeamModel::in_flight(0.05), 3).unwrap()
      .angular_frequencies().to_vec()
  };
  for (dry, wet) in with(&dry).into_iter().zip(with(&wet))
  {
    assert_close(wet, dry, 2.0e-5, "film");
  }
}

// T20. A stack like Starship.

/// Station of the skirt of the ship above the gimbal plane of the booster, m.
const SHIP: f64 = 69.85;

/// Both stages full, or the booster with a fraction of its propellant left.
///
/// An estimate throughout: section 13 of the note lists the numbers with their
/// sources. Only propellant, thrust and engine mass are the maker's figures.
fn starship_like_stack(booster_fill: f64, payload: f64) -> VehicleBeam<f64>
{
  let shell = |radius: f64, youngs_modulus: f64, density: f64| {
    ThinCircularShell
    {
      radius,
      thickness: 0.00397,
      youngs_modulus,
      poisson_ratio: 0.3,
      density,
    }
  };
  // 304 steel at 90 K and at 293 K.
  let (cold, warm) = (214.1e9, 199.5e9);
  // Every mass besides engines and propellant is spread over the wall: the
  // factor on the density of steel gives each stage its dry mass.
  let engine = 1720.0;
  let booster_density =
    (319.0e3 - 33.0 * engine) / (2.0 * PI * 4.5 * 0.00397 * SHIP);
  // Barrel 38.4 m, and the nose by the trapezoids of the table below.
  let nose = [
    (0.0, 4.5), (3.425, 4.245), (6.85, 3.461), (10.275, 2.090), (13.0, 0.496)];
  let nose_area: f64 = nose.windows(2)
    .map(|pair| PI * (pair[1].0 - pair[0].0) * (pair[0].1 + pair[1].1))
    .sum();
  let ship_density = (126.0e3 - 6.0 * engine)
    / (0.00397 * (2.0 * PI * 4.5 * 38.4 + nose_area));
  let wall = |radius: f64, youngs_modulus: f64, density: f64| {
    shell(radius, youngs_modulus, density).section().unwrap()
  };
  let mut stations = vec![
    row(0.0, wall(4.5, cold, booster_density)),
    row(65.85, wall(4.5, cold, booster_density)),
    row(65.85, wall(4.5, warm, booster_density)),
    row(SHIP, wall(4.5, warm, booster_density)),
    row(SHIP, wall(4.5, warm, ship_density)),
    row(SHIP + 5.9, wall(4.5, warm, ship_density)),
    row(SHIP + 5.9, wall(4.5, cold, ship_density)),
    row(SHIP + 31.9, wall(4.5, cold, ship_density)),
    row(SHIP + 31.9, wall(4.5, warm, ship_density)),
  ];
  stations.extend(nose.iter().map(|&(station, radius)| {
    row(SHIP + 38.4 + station, wall(radius, warm, ship_density))
  }));
  let bottom =
    shell(4.5, cold, 7900.0).hemispherical_bottom_stiffness().unwrap();
  // Oxygen at 70 K and methane at 95 K, both at 6 bar: CoolProp 8.1.0.
  let oxygen = (1237.8, 1.412e9);
  let methane = (446.1, 1.008e9);
  let column = |bottom_station: f64, mass: f64, (density, bulk): (f64, f64)| {
    LiquidColumn::in_shell(
      &shell(4.5, cold, 7900.0), bottom_station, mass / (density * PI * 20.25),
      density, bulk, bottom).unwrap()
  };
  let ship = 1600.0e3 / 4.6;
  let mut columns = vec![
    column(SHIP + 4.4, 3.6 * ship, oxygen),
    column(SHIP + 20.7, ship, methane)];
  if booster_fill > 0.0
  {
    // The oxygen surrounds a tube of 3 m that holds methane.
    let booster = 3650.0e3 / 4.6 * booster_fill;
    let tube = PI * 2.25;
    let tube_mass = (methane.0 * tube * 42.6).min(booster);
    columns.push(LiquidColumn::around_core(
      &shell(4.5, cold, 7900.0), tube, 0.25,
      3.6 * booster / (oxygen.0 * (PI * 20.25 - tube)), oxygen.0, oxygen.1,
      bottom).unwrap());
    columns.push(LiquidColumn
    {
      area: tube,
      height: tube_mass / (methane.0 * tube),
      wall_poisson_ratio: 0.0,
      ..column(0.25, booster, methane)
    });
    if booster > tube_mass
    {
      columns.push(column(42.85, booster - tube_mass, methane));
    }
  }
  let ring = |station: f64, mass: f64| PointMass
  {
    station,
    mass,
    transverse_inertia: 0.0,
    axial_inertia: 0.0,
  };
  VehicleBeam::new(
    stations,
    vec![
      ring(0.0, 33.0 * engine), ring(SHIP + 3.2, 6.0 * engine),
      ring(SHIP + 35.15, payload)],
    columns).unwrap()
}

/// The beam as uniform pieces for the transfer matrices, with the properties of
/// the middle of each; `parts` more cuts than the table asks for.
fn uniform_pieces(beam: &VehicleBeam<f64>, parts: usize) -> Vec<Piece>
{
  let mut cuts: Vec<f64> =
    beam.stations().iter().map(|row| row.station).collect();
  for column in beam.liquid_columns()
  {
    cuts.extend([column.bottom_station, column.surface_station()]);
  }
  cuts.extend(beam.point_masses().iter().map(|point| point.station));
  cuts.extend((1..parts).map(|k| {
    beam.aft_station() + beam.length() * k as f64 / parts as f64
  }));
  cuts.sort_by(f64::total_cmp);
  cuts.dedup();
  let mut pieces = Vec::new();
  for (k, &cut) in cuts.iter().enumerate()
  {
    pieces.extend(beam.point_masses().iter()
      .filter(|point| point.station == cut)
      .map(|point| Piece::Point
        { mass: point.mass, inertia: point.transverse_inertia }));
    let Some(&next) = cuts.get(k + 1) else { break };
    let middle = 0.5 * (cut + next);
    let pair = beam.stations().windows(2)
      .find(|pair| pair[0].station < middle && middle < pair[1].station)
      .unwrap();
    let section = SectionProperties::blend(
      &pair[0].section, &pair[1].section,
      (middle - pair[0].station) / (pair[1].station - pair[0].station));
    pieces.push(Piece::Uniform
    {
      length: next - cut,
      bending_stiffness: section.bending_stiffness,
      shear_compliance: 1.0 / section.shear_stiffness,
      mass_per_length:
        section.mass_per_length + beam.liquid_mass_per_length(middle),
      rotary_inertia_per_length: section.rotary_inertia_per_length,
    });
  }
  pieces
}

#[test]
fn a_stack_like_starship_bends_at_seven_tenths_of_a_hertz()
{
  let hertz = 2.0 * PI;
  let full = starship_like_stack(1.0, 0.0);
  assert_close(full.total_mass(), 5695.0e3, 1.0e-6, "mass");
  let model = BeamModel::in_flight(10.0);
  let modes = BendingModes::new(&full, &model, 5).unwrap();
  // The numbers of section 13 of the note, estimates.
  for (omega, expected) in
    modes.angular_frequencies().iter().zip([0.7193, 1.786, 3.103])
  {
    assert_close(omega / hertz, expected, 1.0e-3, "bending");
  }
  // The same vehicle by transfer matrices, full, with a payload, and drained
  // until its columns are shorter than an element. The nose tapers, so its
  // pieces are short: the error falls with the square of their length.
  for (fill, payload, expected) in [
    (1.0, 0.0, 0.7193), (1.0, 100.0e3, 0.691), (0.5, 0.0, 0.954),
    (0.05, 0.0, 1.223)]
  {
    let beam = starship_like_stack(fill, payload);
    let pieces = uniform_pieces(&beam, 200);
    let lowest = frequencies(&beam, &model, 2);
    assert_close(lowest[0] / hertz, expected, 1.0e-3, "loading");
    for omega in lowest
    {
      let exact = frequency_below(free_free, &pieces, omega, 0.01);
      // (22) with m = 8.2e4 kg/m of the oxygen, EI = 2.43e11 N m^2, l = 9.4 m.
      let wave = 9.4 * (omega * (8.2e4_f64 / 2.43e11).sqrt()).sqrt();
      assert_close(
        omega, exact, 1.2 * wave.powi(4) / 1440.0, "transfer matrices");
    }
  }
  let slender = BendingModes::new(
    &full, &BeamModel { theory: EulerBernoulli, ..model }, 1).unwrap();
  assert_close(
    slender.angular_frequencies()[0] / hertz, 0.7381, 5.0e-4, "no shear");

  // Lift-off: thrust over the load of static divergence, and the first
  // frequency with the compression alone, with the thrust that turns with its
  // mount alone, and with both. Half of the truth is worse than none.
  let thrust = 80.806796e6;
  let load = AxialLoad::from_acceleration(thrust / full.total_mass());
  let factor = critical_load_factor(&full, &model, &load).unwrap().unwrap();
  assert_close(1.0 / factor, 0.132, 5.0e-3, "thrust over critical");
  let softening = modes.geometric_stiffness(&full, &load).unwrap();
  let nothing = DenseMatrix::zeros(5, 5);
  for (load_matrix, following, expected) in [
    (&softening, 0.0, 0.654), (&nothing, thrust, 0.759),
    (&softening, thrust, 0.7005)]
  {
    let squares = roots_between(
      |lambda| {
        follower_determinant(&modes, load_matrix, following, 0.0, lambda)
      },
      1.0, 50.0, 5.0);
    assert_close(squares[0].sqrt() / hertz, expected, 1.0e-3, "loaded");
  }

  let axial = AxialModes::new(&full, &model, 1).unwrap();
  assert_close(
    axial.angular_frequencies()[0] / hertz, 1.793, 5.0e-4, "axial");
}
