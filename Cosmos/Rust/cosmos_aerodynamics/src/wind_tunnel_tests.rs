//! The strip model against published wind-tunnel data. Note, section 12.
//!
//! All series were read off the plots of the reports, to about 0.1 in the
//! normal-force and 0.01 in the axial-force coefficient. Coefficients are on
//! the cross-section of the cylinder; lengths are in its diameter.

use core::f64::consts::PI;

use cosmos_atmosphere::planetary_atmosphere::AtmosphereState;
use cosmos_numerical::linear_algebra::fixed_size::Vector3;

use crate::axial_force::EngineExhaust;
use crate::body_loads::BodyAerodynamics;
use crate::coefficients::AerodynamicCoefficients;
use crate::environment::AerodynamicEnvironment;
use crate::strip::{
  strips_along_profile, AerodynamicLoad, AerodynamicStrip, EndFace, Facing,
  LocalFlow};

/// Angle of attack in degrees and a coefficient.
type Series = &'static [(f64, f64)];

/// Jorgensen & Nelson, NASA TM X-3128, 1974: body N3C1, a tangent ogive of 5
/// diameters on a cylinder of 7. Normal force, Fig. 27(a), p. 84, and axial
/// force without the base, Fig. 27(c), p. 86, at each Mach number.
const TM_X_3128: [(f64, Series, Series); 5] = [
  (0.598,
    &[(20.0, 1.585), (24.2, 2.07), (28.0, 3.2), (30.0, 3.95), (32.0, 4.88),
      (36.3, 6.07), (40.4, 6.1), (44.6, 7.1), (48.5, 8.35), (52.6, 9.65),
      (57.0, 11.8)],
    &[(0.0, 0.09), (20.0, 0.014), (24.2, -0.054), (28.0, -0.095),
      (30.0, -0.149), (32.0, -0.19), (36.3, -0.289), (40.4, -0.344),
      (44.6, -0.456), (48.5, -0.524), (52.6, -0.614), (57.0, -0.766)]),
  (0.901,
    &[(20.0, 1.58), (24.0, 2.2), (26.0, 2.65), (28.0, 3.5), (30.0, 4.4),
      (32.0, 5.7), (36.0, 7.65), (40.2, 9.6), (44.5, 10.95), (48.5, 10.0),
      (52.6, 12.1), (57.0, 14.1)],
    &[(0.0, 0.09), (20.0, 0.014), (24.0, -0.054), (30.0, -0.118),
      (32.0, -0.177), (36.2, -0.24), (40.4, -0.287), (44.6, -0.342),
      (48.5, -0.357), (52.6, -0.425), (57.0, -0.525)]),
  (1.197,
    &[(20.0, 2.04), (24.0, 3.35), (26.0, 3.9), (28.0, 4.65), (30.0, 5.4),
      (32.0, 6.25), (36.0, 8.1), (40.0, 9.8), (44.5, 10.95), (48.5, 12.2),
      (52.5, 13.65), (56.7, 14.85)],
    &[(0.0, 0.1), (20.0, 0.03), (24.0, 0.012), (28.0, 0.036), (30.0, 0.026),
      (32.0, 0.012), (36.0, -0.012), (40.0, -0.019), (44.0, 0.018),
      (48.5, -0.011), (52.5, -0.018), (56.6, -0.103)]),
  (1.499,
    &[(20.0, 2.6), (24.0, 3.85), (26.0, 4.55), (28.0, 5.35), (30.0, 5.8),
      (32.0, 6.8), (36.0, 8.25), (40.0, 10.0), (44.5, 11.45), (48.5, 13.1),
      (52.5, 14.15), (56.7, 15.15)],
    &[(0.0, 0.11), (20.0, 0.06), (24.0, 0.07), (28.0, 0.098), (30.0, 0.097),
      (32.0, 0.09), (36.0, 0.102), (40.0, 0.099), (44.5, 0.11), (48.5, 0.108),
      (52.5, 0.118), (56.6, 0.116)]),
  (2.002,
    &[(20.0, 2.95), (24.0, 4.15), (26.0, 4.7), (28.0, 5.6), (30.0, 6.1),
      (32.0, 6.8), (36.0, 8.0), (40.0, 9.8), (44.5, 11.0), (48.5, 12.25),
      (52.5, 13.2), (57.0, 14.4)],
    &[(0.0, 0.12), (20.0, 0.098), (24.0, 0.13), (28.0, 0.15), (30.0, 0.162),
      (32.0, 0.174), (36.0, 0.198), (40.0, 0.218), (44.5, 0.246),
      (48.5, 0.265), (52.5, 0.276), (56.6, 0.296)]),
];

/// The same body: distance of the normal force from the base, in diameters.
/// Fig. 27(a), p. 84.
const TM_X_3128_CENTRE: [(f64, Series); 2] = [
  (0.598, &[(6.0, 8.3), (10.0, 7.6), (20.0, 6.95), (30.0, 6.1), (40.0, 6.7),
    (48.5, 6.6), (57.0, 6.3)]),
  (2.002, &[(6.0, 8.95), (10.0, 7.9), (20.0, 6.3), (30.0, 5.85), (40.0, 5.6),
    (48.5, 5.6), (57.0, 5.6)]),
];

/// The same cylinder behind tangent ogives of 2.5, 3, 3.5 and 5 diameters (N7,
/// N1, N2, N3): axial force without the base at zero angle of attack. Figs.
/// 3(c) to 7(c), pp. 16, 19, 22, 25 and 28.
const TM_X_3128_NOSES: [(f64, [f64; 4]); 5] = [
  (0.6, [0.08, 0.08, 0.08, 0.09]),
  (0.9, [0.11, 0.11, 0.09, 0.085]),
  (1.2, [0.225, 0.205, 0.16, 0.105]),
  (1.5, [0.22, 0.18, 0.147, 0.125]),
  (2.0, [0.212, 0.171, 0.142, 0.12]),
];

/// The ogive of 3 diameters with a ring of grit that makes its boundary layer
/// turbulent. Figs. 20(c) to 22(c), pp. 65, 68 and 71.
const TM_X_3128_TRIPPED: [(f64, f64); 3] =
  [(0.6, 0.12), (0.9, 0.123), (1.2, 0.245)];

/// Jernell, NASA TM X-1658, 1968: a tangent ogive of 5 diameters on a cylinder
/// of 6. Normal force, Figs. 5(a) and 5(d), pp. 17 and 20.
const TM_X_1658_OGIVE: [(f64, Series); 2] = [
  (1.50, &[(5.0, 0.3), (10.0, 0.75), (15.0, 1.45), (20.0, 2.55), (25.0, 3.85),
    (30.0, 5.55), (35.0, 7.3), (40.5, 8.8), (45.0, 9.95), (50.0, 10.7),
    (55.0, 11.5), (60.0, 12.5), (65.0, 13.2), (70.0, 13.7), (75.0, 14.0),
    (80.0, 14.15), (85.0, 14.25), (90.0, 14.45), (95.0, 14.4), (100.0, 14.5),
    (105.0, 14.5), (110.0, 13.75), (115.0, 12.75), (120.0, 12.0),
    (125.0, 10.95), (130.0, 9.95), (135.0, 9.1), (139.0, 8.3), (145.0, 6.8),
    (150.0, 5.4), (155.0, 4.2), (160.0, 2.95), (165.0, 1.5), (170.0, 0.5)]),
  (2.86, &[(10.0, 0.8), (15.0, 1.5), (20.0, 2.6), (25.0, 3.9), (30.0, 5.15),
    (35.0, 6.3), (40.5, 7.55), (45.0, 8.75), (50.0, 9.9), (55.0, 11.05),
    (60.0, 12.05), (65.0, 12.9), (70.0, 13.45), (75.0, 14.0), (80.0, 14.27),
    (85.0, 14.45), (90.0, 14.7), (95.0, 14.5), (100.0, 14.3), (105.0, 13.85),
    (110.0, 13.0), (115.0, 12.25), (120.0, 11.25), (125.0, 10.1),
    (130.0, 9.05), (135.0, 7.8), (139.0, 6.9), (145.0, 5.55), (150.0, 4.4),
    (155.0, 3.3), (160.0, 2.2), (165.0, 1.26), (170.0, 0.5)]),
];

/// The same report: a cylinder of 6 diameters with flat ends. Axial and normal
/// force, Fig. 3, pp. 9 and 12.
const TM_X_1658_CYLINDER: [(f64, Series, Series); 2] = [
  (1.50,
    &[(0.0, 1.61), (10.0, 1.70), (20.0, 1.75), (30.0, 1.65), (41.0, 1.43),
      (51.0, 1.23), (60.0, 0.96), (71.0, 0.72), (81.0, 0.37), (90.0, 0.1)],
    &[(10.0, 0.5), (20.0, 2.6), (30.0, 4.7), (40.0, 6.2), (51.0, 7.3),
      (60.0, 8.5), (71.0, 9.9), (81.0, 10.7), (90.0, 10.3)]),
  (2.86,
    &[(0.0, 1.68), (10.0, 1.72), (20.0, 1.70), (30.0, 1.60), (40.0, 1.45),
      (50.0, 1.21), (60.0, 0.86), (70.0, 0.47), (80.0, 0.25), (89.0, 0.09)],
    &[(10.0, 0.6), (20.0, 1.9), (30.0, 3.3), (40.0, 4.9), (50.0, 6.5),
      (60.0, 7.9), (70.0, 9.0), (80.0, 9.8), (90.0, 10.0)]),
];

/// A model of unit diameter with its base at the origin.
struct Model
{
  strips: Vec<AerodynamicStrip<f64>>,
  ends: Vec<EndFace<f64>>,
  body: BodyAerodynamics<f64>,
}

impl Model
{
  fn new(nose: f64, cylinder: f64) -> Self
  {
    let mut stations: Vec<f64> =
      (0..=30).map(|i| cylinder * i as f64 / 30.0).collect();
    let mut radii = vec![0.5; 31];
    let mut ends = vec![EndFace::new(0.0, 0.5, Facing::Aft).unwrap()];
    if nose > 0.0
    {
      // tangent ogive: an arc whose centre lies below the shoulder
      let arc = (0.25 + nose * nose) / (2.0 * 0.5);
      for i in 1..=60
      {
        let along = nose * i as f64 / 60.0;
        stations.push(cylinder + along);
        radii.push((0.5 - arc + (arc * arc - along * along).sqrt()).max(0.0));
      }
    }
    else
    {
      ends.push(EndFace::new(cylinder, 0.5, Facing::Forward).unwrap());
    }
    Self {
      strips: strips_along_profile(&stations, &radii).unwrap(),
      ends,
      body: BodyAerodynamics::new(
        1.0, nose + cylinder, AerodynamicCoefficients::published()).unwrap(),
    }
  }

  /// Normal force, axial force and the distance of the former from the base.
  /// Reynolds number on the diameter.
  fn coefficients(
    &self, mach: f64, degrees: f64, reynolds: f64, with_base: bool)
    -> (f64, f64, f64)
  {
    // The temperature enters the friction only.
    let atmosphere = AtmosphereState {
      temperature: 200.0,
      pressure: 200.0 * 287.0,
      density: 1.0,
      molar_mass: 0.028_964_4,
      heat_capacity_ratio: 1.4,
      speed_of_sound: 283.5,
      dynamic_viscosity: mach * 283.5 / reynolds,
      mean_free_path: 1.0e-9,
    };
    let speed = mach * 283.5;
    let air = AerodynamicEnvironment::with_insulated_wall(atmosphere, speed);
    let (sine, cosine) = degrees.to_radians().sin_cos();
    let velocity: Vector3<f64> = [speed * cosine, 0.0, speed * sine];
    let mut total = AerodynamicLoad::zero();
    for strip in &self.strips
    {
      let load =
        self.body.strip_load(strip, &LocalFlow::uniform(velocity), &air);
      total = total.add(&load.about_origin(strip.station));
    }
    for end in &self.ends
    {
      // reports that leave out the base do so where it trails
      if with_base || end.outward() * cosine > 0.0
      {
        let load = self.body.end_face_load(
          end, &velocity, &EngineExhaust::none(), &air);
        total = total.add(&load.about_origin(end.station));
      }
    }
    let size = 0.5 * speed * speed * PI / 4.0;
    (
      -total.force[2] / size,
      -total.force[0] / size,
      -total.moment[1] / total.force[2],
    )
  }
}

/// Mean, root mean square and largest of the differences model minus data.
fn errors(differences: impl Iterator<Item = f64>) -> (f64, f64, f64)
{
  let (mut count, mut sum, mut squares, mut worst) = (0.0, 0.0, 0.0, 0.0_f64);
  for x in differences
  {
    count += 1.0;
    sum += x;
    squares += x * x;
    worst = worst.max(x.abs());
  }
  (sum / count, (squares / count as f64).sqrt(), worst)
}

fn largest(series: Series) -> f64
{
  series.iter().fold(0.0, |most, point| most.max(point.1))
}

/// The coefficients of the crossflow were taken from this body, so this shows
/// that they were put together rightly, not that they predict.
#[test]
fn ogive_cylinder_to_57_degrees_and_mach_2()
{
  let model = Model::new(5.0, 7.0);
  // mean, rms and worst in percent of the largest normal force; rms of the
  // axial-force coefficient
  let stated = [
    (-2.1, 5.1, 11.1, 0.040), (-2.3, 7.7, 15.3, 0.030), (-2.3, 3.2, 5.6, 0.063),
    (-2.0, 2.5, 5.2, 0.063), (-1.3, 1.8, 2.9, 0.046)];
  for ((mach, normal, axial), expected) in TM_X_3128.iter().zip(stated)
  {
    let reynolds = if *mach < 1.0 { 6.5e5 } else { 3.8e5 };
    let scale = 100.0 / largest(normal);
    let (mean, rms, worst) = errors(normal.iter().map(|(alpha, value)|
      scale * (model.coefficients(*mach, *alpha, reynolds, false).0 - value)));
    println!("TM X-3128 Mach {mach}: C_N {mean:.2} {rms:.2} {worst:.2} %");
    assert!((mean - expected.0).abs() < 0.3, "Mach {mach}: mean {mean} %");
    assert!((rms - expected.1).abs() < 0.3, "Mach {mach}: rms {rms} %");
    assert!((worst - expected.2).abs() < 0.3, "Mach {mach}: worst {worst} %");
    let (_, rms, worst) = errors(axial.iter().map(|(alpha, value)|
      model.coefficients(*mach, *alpha, reynolds, false).1 - value));
    println!("  C_A {rms:.3} {worst:.3}");
    assert!((rms - expected.3).abs() < 0.002, "Mach {mach}: {rms} in C_A");
  }
  for (mach, series) in TM_X_3128_CENTRE
  {
    for (alpha, value) in series
    {
      let reynolds = if mach < 1.0 { 6.5e5 } else { 3.8e5 };
      let error =
        model.coefficients(mach, *alpha, reynolds, false).2 - value;
      println!("  centre at Mach {mach}, {alpha} degrees: {error:.2} d");
      // a positive error is a centre too far forward
      let bound = if mach < 1.0 { 0.95 } else if *alpha < 20.0 { 1.05 }
        else { 0.2 };
      assert!(error.abs() < bound, "Mach {mach}, {alpha}: {error} d");
    }
  }
}

/// Pressure on the nose and friction, with nothing else on the balance.
#[test]
fn axial_force_of_ogives_at_zero_angle_of_attack()
{
  let reynolds = |mach: f64| if mach < 1.0 { 6.5e5 } else { 3.8e5 };
  for (mach, value) in TM_X_3128_TRIPPED
  {
    let model = Model::new(3.0, 7.0);
    let error = model.coefficients(mach, 0.0, reynolds(mach), false).1 - value;
    println!("tripped, Mach {mach}: {error:.3}");
    assert!(error.abs() < 0.012, "Mach {mach}: {error}");
  }
  // without grit part of the boundary layer is laminar, and the model is above
  for (mach, values) in TM_X_3128_NOSES
  {
    for (nose, value) in [2.5, 3.0, 3.5, 5.0].into_iter().zip(values)
    {
      let model = Model::new(nose, 7.0);
      let error =
        model.coefficients(mach, 0.0, reynolds(mach), false).1 - value;
      println!("nose of {nose} d, Mach {mach}: {error:.3}");
      assert!(error > 0.01 && error < 0.08, "{nose} d, Mach {mach}: {error}");
    }
  }
}

/// The independent check: another tunnel, no coefficient taken from it but the
/// share of the stagnation pressure on a blunt face.
#[test]
fn ogive_cylinder_through_180_degrees()
{
  let model = Model::new(5.0, 6.0);
  let stated = [
    [(8.3, 13.2, 23.6), (4.8, 11.6, 21.7)], [(4.4, 5.3, 9.1), (3.5, 4.6, 7.9)]];
  for ((mach, series), expected) in TM_X_1658_OGIVE.iter().zip(stated)
  {
    let scale = 100.0 / largest(series);
    for (tail_first, (mean, rms, worst)) in
      [false, true].into_iter().zip(expected)
    {
      let found = errors(series.iter()
        .filter(|(alpha, _)| (*alpha > 90.0) == tail_first)
        .map(|(alpha, value)| scale
          * (model.coefficients(*mach, *alpha, 1.25e5, true).0 - value)));
      println!("TM X-1658 Mach {mach}, tail first {tail_first}: {found:.2?} %");
      assert!((found.0 - mean).abs() < 0.3, "Mach {mach}: {found:?}");
      assert!((found.1 - rms).abs() < 0.3, "Mach {mach}: {found:?}");
      assert!((found.2 - worst).abs() < 0.3, "Mach {mach}: {found:?}");
    }
  }
}

#[test]
fn flat_faced_cylinder_to_90_degrees()
{
  let model = Model::new(0.0, 6.0);
  for (mach, axial, normal) in TM_X_1658_CYLINDER
  {
    for (alpha, value) in axial
    {
      let error = model.coefficients(mach, *alpha, 1.25e5, true).1 - value;
      println!("cylinder Mach {mach}, {alpha} degrees: C_A {error:.3}");
      let bound = if *alpha < 55.0 { 0.13 } else { 0.21 };
      assert!(error.abs() < bound, "Mach {mach}, {alpha}: {error}");
    }
    for (alpha, value) in normal
    {
      let error = model.coefficients(mach, *alpha, 1.25e5, true).0 - value;
      println!("cylinder Mach {mach}, {alpha} degrees: C_N {error:.2}");
      // the face draws lift from the wall behind it, which the model has not
      assert!(error > -1.2 && error < 1.3, "Mach {mach}, {alpha}: {error}");
    }
  }
}
