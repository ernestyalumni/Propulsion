//! Whole vehicles: the closed forms against triangles, and the symmetries,
//! limits and signs that every load must have. Note, section 16.

use core::f64::consts::PI;

use cosmos_atmosphere::earth::us_standard_atmosphere_1976;
use cosmos_atmosphere::gas::MOLAR_GAS_CONSTANT;
use cosmos_atmosphere::planetary_atmosphere::AtmosphereState;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, add_scaled, cross, dot, norm, scale, subtract, Vector3};

use crate::axial_force::EngineExhaust;
use crate::body_loads::BodyAerodynamics;
use crate::coefficients::AerodynamicCoefficients;
use crate::compressible_flow::stagnation_pressure_coefficient;
use crate::environment::AerodynamicEnvironment;
use crate::flap::FlapSurface;
use crate::grid_fin::GridFin;
use crate::newtonian::newtonian_strip_force;
use crate::newtonian_panels::{
  newtonian_surface_load, triangulate_body_of_revolution, triangulate_plate};
use crate::stagnation_heating::StagnationPoint;
use crate::strip::{
  rigid_body_flow, strips_along_profile, AerodynamicLoad, AerodynamicStrip,
  EndFace, Facing, LocalFlow};

const DENSITY: f64 = 0.02;
const STAGNATION: f64 = 1.8;

fn direction(degrees: f64) -> Vector3<f64>
{
  let (sine, cosine) = degrees.to_radians().sin_cos();
  // a crossflow that is not along an axis
  [cosine, -0.6 * sine, 0.8 * sine]
}

/// Newtonian load of strips and flat ends about the origin.
fn newtonian_body(stations: &[f64], radii: &[f64], velocity: &Vector3<f64>)
  -> AerodynamicLoad<f64>
{
  let mut total = AerodynamicLoad::zero();
  for strip in strips_along_profile(stations, radii).unwrap()
  {
    let force = newtonian_strip_force(&strip, velocity, DENSITY, STAGNATION);
    total =
      total.add(&strip.pressure_load(&force).about_origin(strip.station));
  }
  let last = radii.len() - 1;
  for (radius, outward) in [(radii[0], -1.0), (radii[last], 1.0)]
  {
    let speed = (outward * velocity[0]).max(0.0);
    total.force[0] -= outward * 0.5 * DENSITY * STAGNATION * speed * speed
      * PI * radius * radius;
  }
  total
}

fn largest_difference(a: &AerodynamicLoad<f64>, b: &AerodynamicLoad<f64>)
  -> (f64, f64)
{
  let largest = |x: Vector3<f64>|
    x.iter().fold(0.0_f64, |sum, value| sum.max(value.abs()));
  (
    largest(subtract(&a.force, &b.force)),
    largest(subtract(&a.moment, &b.moment)),
  )
}

/// Slopes from a steep nose to a steep flare, at angles that light all of the
/// wall, a part of it, and none.
#[test]
fn the_closed_forms_agree_with_triangles()
{
  let mut cases = [0; 3];
  for slope in [-3.0, -1.0, -0.4, -0.1, 0.0, 0.2, 1.0, 2.5]
  {
    let stations = [2.0, 3.5];
    let radii = [5.0 - 0.75 * slope, 5.0 + 0.75 * slope];
    for step in 0..=24
    {
      let velocity = scale(&direction(7.5 * step as f64), 2000.0);
      let along: f64 = -slope * velocity[0];
      let across = velocity[1].hypot(velocity[2]);
      let case = if along >= across { 0 } else if along > -across { 1 }
        else { 2 };
      cases[case] += 1;
      let exact = newtonian_body(&stations, &radii, &velocity);
      let error = |sides: usize|
      {
        let surface =
          triangulate_body_of_revolution(&stations, &radii, sides).unwrap();
        largest_difference(&exact,
          &newtonian_surface_load(&surface, &velocity, DENSITY, STAGNATION))
      };
      // on dynamic pressure and the largest cross-section, 200 m^2
      let size = 0.5 * DENSITY * 4.0e6 * 200.0;
      let (coarse, fine) = (error(120), error(480));
      assert!(fine.0 < 2.0e-4 * size, "{slope} {step}: {}", fine.0 / size);
      assert!(fine.1 < 6.0e-4 * size, "{slope} {step}: {}", fine.1 / size);
      // an inscribed polygon errs as 1 / sides^2
      assert!(fine.0 < 0.08 * coarse.0 + 1.0e-9 * size, "{slope} {step}");
      assert!(fine.1 < 0.08 * coarse.1 + 1.0e-9 * size, "{slope} {step}");
    }
  }
  assert!(cases.iter().all(|count| *count > 20), "{cases:?}");
}

#[test]
fn a_newtonian_sphere_has_half_the_stagnation_pressure()
{
  let count = 400;
  let angle = |i: usize| PI * i as f64 / count as f64;
  let stations: Vec<f64> =
    (0..=count).map(|i| 7.0 - 2.0 * angle(i).cos()).collect();
  let mut radii: Vec<f64> =
    (0..=count).map(|i| 2.0 * angle(i).sin()).collect();
  radii[count] = 0.0;
  let surface =
    triangulate_body_of_revolution(&stations, &radii, 400).unwrap();
  for degrees in [0.0, 25.0, 90.0, 140.0]
  {
    let along = direction(degrees);
    let velocity = scale(&along, 3000.0);
    let expected =
      0.5 * STAGNATION * 0.5 * DENSITY * 9.0e6 * PI * 4.0;
    for load in [
      newtonian_body(&stations, &radii, &velocity),
      newtonian_surface_load(&surface, &velocity, DENSITY, STAGNATION)]
    {
      let drag = -dot(&load.force, &along);
      assert!((drag / expected - 1.0).abs() < 2.0e-4, "{degrees}");
      let rest = add_scaled(&load.force, drag, &along);
      assert!(norm(&rest) < 2.0e-4 * expected);
      // through the centre, 7 m ahead of the origin
      let moment = cross(&[7.0, 0.0, 0.0], &load.force);
      assert!(norm(&subtract(&load.moment, &moment)) < 1.0e-3 * expected);
    }
  }
}

/// A cone whose whole wall is lit: with `C_s = 2` the textbook result is
/// `C_N = cos^2(theta) sin(2 alpha)` and
/// `C_A = 2 sin^2(theta) + sin^2(alpha) (1 - 3 sin^2(theta))`.
#[test]
fn a_newtonian_cone_has_its_known_coefficients()
{
  let (sine, cosine) = 20.0_f64.to_radians().sin_cos();
  let base = 10.0 * sine / cosine;
  let cone = AerodynamicStrip::between(0.0, base, 10.0, 0.0).unwrap();
  for degrees in [0.0_f64, 5.0, 12.0, 19.9]
  {
    let alpha = degrees.to_radians();
    let velocity = [2500.0 * alpha.cos(), 0.0, 2500.0 * alpha.sin()];
    let force = newtonian_strip_force(&cone, &velocity, DENSITY, 2.0);
    let size = 0.5 * DENSITY * 2500.0_f64.powi(2) * PI * base * base;
    let normal = cosine * cosine * (2.0 * alpha).sin();
    let axial = 2.0 * sine * sine
      + alpha.sin().powi(2) * (1.0 - 3.0 * sine * sine);
    assert!((-force[2] / size - normal).abs() < 1.0e-14);
    assert!((-force[0] / size - axial).abs() < 1.0e-14);
  }
}

/// An upper stage: 9 m by 50 m, with a nose of 13 m that ends in a parabola.
struct Vehicle<T>
{
  strips: Vec<AerodynamicStrip<T>>,
  base: EndFace<T>,
  body: BodyAerodynamics<T>,
}

fn vehicle<T: RealField>(count: usize) -> Vehicle<T>
{
  let stations: Vec<T> = (0..=count)
    .map(|i| T::from_f64(50.0 * i as f64 / count as f64)).collect();
  let radii: Vec<T> = (0..=count).map(|i|
  {
    let nose = ((50.0 * i as f64 / count as f64 - 37.0) / 13.0).max(0.0);
    T::from_f64(4.5 * (1.0 - nose * nose))
  }).collect();
  Vehicle {
    strips: strips_along_profile(&stations, &radii).unwrap(),
    base: EndFace::new(T::zero(), T::from_f64(4.5), Facing::Aft).unwrap(),
    body: BodyAerodynamics::new(
      T::from_f64(9.0), T::from_f64(50.0),
      AerodynamicCoefficients::published()).unwrap(),
  }
}

impl<T: RealField> Vehicle<T>
{
  /// About the origin, for a rigid vehicle.
  fn load(
    &self,
    velocity: &Vector3<T>,
    angular_velocity: &Vector3<T>,
    environment: &AerodynamicEnvironment<T>,
  ) -> AerodynamicLoad<T>
  {
    let mut total = self.body.end_face_load(
      &self.base, velocity, &EngineExhaust::none(), environment);
    for strip in &self.strips
    {
      let flow = rigid_body_flow(velocity, angular_velocity, strip.station);
      total = total.add(&self.body.strip_load(strip, &flow, environment)
        .about_origin(strip.station));
    }
    total
  }
}

/// Air at 220 K with the given mean free path in m, 6.6e-8 at sea level, and a
/// wall at 400 K.
fn air(mean_free_path: f64) -> AerodynamicEnvironment<f64>
{
  let (temperature, molar_mass) = (220.0, 0.028_964_4);
  let density = 1.2 * 6.6e-8 / mean_free_path;
  let pressure = density * MOLAR_GAS_CONSTANT * temperature / molar_mass;
  let atmosphere = AtmosphereState {
    temperature, pressure, density, molar_mass,
    heat_capacity_ratio: 1.4,
    speed_of_sound: (1.4 * pressure / density).sqrt(),
    dynamic_viscosity: 1.44e-5,
    mean_free_path,
  };
  AerodynamicEnvironment::new(atmosphere, 400.0).unwrap()
}

/// Mach numbers and mean free paths that visit every law and every blend.
const REGIMES: [(f64, f64); 9] = [
  (0.2, 6.6e-8), (0.97, 1.0e-7), (1.6, 1.0e-6), (4.0, 1.0e-6), (8.0, 1.0e-5),
  (12.0, 3.0e-4), (20.0, 0.1), (25.0, 9.0), (25.0, 1.0e4),
];

#[test]
fn turning_the_wind_about_the_axis_turns_the_load()
{
  let vehicle = vehicle::<f64>(20);
  let (sine, cosine) = 1.1_f64.sin_cos();
  let turn = |x: &Vector3<f64>|
    [x[0], cosine * x[1] - sine * x[2], sine * x[1] + cosine * x[2]];
  for (mach, path) in REGIMES
  {
    let air = air(path);
    for degrees in [0.0, 8.0, 40.0, 90.0, 120.0, 180.0]
    {
      let velocity =
        scale(&direction(degrees), mach * air.atmosphere.speed_of_sound);
      let rate = [0.0, 0.03, -0.01];
      let load = vehicle.load(&velocity, &rate, &air);
      let turned = vehicle.load(&turn(&velocity), &turn(&rate), &air);
      let expected = AerodynamicLoad {
        force: turn(&load.force), moment: turn(&load.moment) };
      let (force, moment) = largest_difference(&turned, &expected);
      let size = norm(&load.force) + air.atmosphere.pressure;
      assert!(force < 1.0e-12 * size, "Mach {mach}, {degrees}: {force}");
      assert!(moment < 5.0e-11 * size, "Mach {mach}, {degrees}: {moment}");
    }
  }
}

#[test]
fn the_lateral_load_is_odd_in_the_crossflow_and_the_axial_one_even()
{
  let vehicle = vehicle::<f64>(20);
  for (mach, path) in REGIMES
  {
    let air = air(path);
    for degrees in [3.0, 60.0, 90.0, 150.0]
    {
      let [u, v, w] =
        scale(&direction(degrees), mach * air.atmosphere.speed_of_sound);
      let still = [0.0; 3];
      let load = vehicle.load(&[u, v, w], &still, &air);
      let mirrored = vehicle.load(&[u, -v, -w], &still, &air);
      let size = 1.0e-13 * (norm(&load.force) + air.atmosphere.pressure);
      assert!((load.force[0] - mirrored.force[0]).abs() < size);
      for i in 1..3
      {
        assert!((load.force[i] + mirrored.force[i]).abs() < size);
        assert!((load.moment[i] + mirrored.moment[i]).abs() < 50.0 * size);
      }
      // the push is against the crossflow, and nothing turns the body about x
      assert!(load.force[1] * v < 0.0 && load.force[2] * w < 0.0,
        "Mach {mach}, {degrees}");
      assert_eq!(load.moment[0], 0.0);
    }
    // without crossflow there is no lateral load at all
    let speed = mach * air.atmosphere.speed_of_sound;
    let load = vehicle.load(&[speed, 0.0, 0.0], &[0.0; 3], &air);
    let lateral = load.force[1].hypot(load.force[2]);
    assert!(lateral < 1.0e-14 * load.force[0].abs(), "rounding at most");
    assert!(load.force[0] < 0.0, "drag");
  }
}

/// Loads of a body, a flap and a grid fin, on the sum of dynamic and ambient
/// pressure.
fn coefficients_at(mach: f64, degrees: f64, knudsen: f64) -> [f64; 9]
{
  let vehicle = vehicle::<f64>(4);
  let fin = GridFin::new(12.0, [40.0, 0.0, 6.0], [0.0, 0.0, 1.0]).unwrap();
  let air = air(9.0 * knudsen);
  let speed = mach * air.atmosphere.speed_of_sound;
  let velocity = scale(&direction(degrees), speed);
  let body = vehicle.load(&velocity, &[0.0; 3], &air);
  let lift = vehicle.body.flap_load(&flap(), 0.4, &velocity, &air);
  let lattice = vehicle.body.grid_fin_force(&fin, 0.1, &velocity, &air);
  let size = 1.0 / (64.0 * (air.atmosphere.pressure
    + 0.5 * air.atmosphere.density * speed * speed));
  [
    body.force[0], body.force[1], body.force[2], body.moment[1] / 25.0,
    lift.load.force[1], lift.load.force[2], lift.hinge_moment,
    lattice[0], lattice[1],
  ].map(|x| x * size)
}

/// Every number at which a formula changes, from both sides.
#[test]
fn no_load_jumps_where_a_law_begins_or_ends()
{
  let close = |name: &str, before: [f64; 9], after: [f64; 9]|
  {
    for k in 0..9
    {
      assert!((before[k] - after[k]).abs() < 1.0e-7,
        "{name}, component {k}: {} {}", before[k], after[k]);
    }
  };
  let sides = |x: f64| (x * (1.0 - 1.0e-10), x * (1.0 + 1.0e-10));
  let angles = [0.0, 10.0, 35.0, 80.0, 90.0, 130.0, 180.0];
  for degrees in angles
  {
    for mach in [0.1, 0.8, 0.9, 1.0, 1.2, 1.5, 3.0, 5.0]
    {
      let (below, above) = sides(mach);
      close("Mach number", coefficients_at(below, degrees, 1.0e-8),
        coefficients_at(above, degrees, 1.0e-8));
    }
    let full = [10.0_f64.powf(1.2042), 10.0_f64.powf(1.3849)];
    for knudsen in [1.0e-5, 1.0e-4, full[0], full[1]]
    {
      for mach in [0.3, 2.0, 25.0]
      {
        let (below, above) = sides(knudsen);
        close("Knudsen number", coefficients_at(mach, degrees, below),
          coefficients_at(mach, degrees, above));
      }
    }
  }
  for mach in [0.0, 0.05, 0.7, 1.1, 2.0, 4.0, 9.0]
  {
    for knudsen in [1.0e-8, 1.0e-2]
    {
      // ends change places, and a flat face starts to lose its load
      for degrees in [90.0, (1.0_f64 / 1.15).acos().to_degrees()]
      {
        let (below, above) = sides(degrees);
        close("angle", coefficients_at(mach, below, knudsen),
          coefficients_at(mach, above, knudsen));
      }
    }
  }
}

/// Drag costs energy: with no engine and no wind, the air does work on the
/// vehicle in no attitude and no regime. A lumpy body, open at either end.
#[test]
fn still_air_gives_no_energy()
{
  let coefficients = AerodynamicCoefficients::published();
  let body = BodyAerodynamics::new(9.0, 50.0, coefficients).unwrap();
  let stations = [0.0, 5.0, 12.0, 30.0, 41.0, 50.0];
  for radii in [[4.5, 3.0, 4.5, 2.0, 4.0, 0.0], [0.0, 4.5, 4.5, 3.0, 1.0, 2.5]]
  {
    let strips = strips_along_profile(&stations, &radii).unwrap();
    for (mach, path) in REGIMES
    {
      let air = air(path);
      for step in 0..=36
      {
        let velocity = scale(
          &direction(5.0 * step as f64), mach * air.atmosphere.speed_of_sound);
        let mut force = [0.0; 3];
        for strip in &strips
        {
          let flow = LocalFlow::uniform(velocity);
          force = add(&force, &body.strip_load(strip, &flow, &air).force);
        }
        for (station, radius, facing) in
          [(0.0, radii[0], Facing::Aft), (50.0, radii[5], Facing::Forward)]
        {
          if radius > 0.0
          {
            let face = EndFace::new(station, radius, facing).unwrap();
            force = add(&force, &body.end_face_load(
              &face, &velocity, &EngineExhaust::none(), &air).force);
          }
        }
        assert!(dot(&force, &velocity) < 0.0, "Mach {mach}, {step}");
      }
    }
  }
}

/// A jump keeps its size when the step is halved; a finite slope does not.
#[test]
fn no_load_jumps_between_rest_and_orbit()
{
  let largest_step = |count: usize, at: &dyn Fn(f64) -> [f64; 9]| -> [f64; 9]
  {
    let mut largest = [0.0_f64; 9];
    let mut previous = at(0.0);
    for i in 1..=count
    {
      let next = at(i as f64 / count as f64);
      for k in 0..9
      {
        assert!(next[k].is_finite());
        largest[k] = largest[k].max((next[k] - previous[k]).abs());
      }
      previous = next;
    }
    largest
  };
  let halves = |name: &str, count: usize, at: &dyn Fn(f64) -> [f64; 9]|
  {
    let (coarse, fine) = (largest_step(count, at), largest_step(2 * count, at));
    for k in 0..9
    {
      assert!(fine[k] <= 0.65 * coarse[k] + 1.0e-12,
        "{name}, component {k}: {} {}", coarse[k], fine[k]);
    }
  };
  for degrees in [12.0, 90.0, 165.0]
  {
    halves("Mach", 1500, &|x| coefficients_at(30.0 * x, degrees, 1.0e-8));
    halves("Mach", 200, &|x| coefficients_at(30.0 * x, degrees, 1.0e-2));
  }
  for mach in [0.3, 1.0, 25.0]
  {
    halves("Knudsen number", 150, &|x|
      coefficients_at(mach, 70.0, 10.0_f64.powf(-7.0 + 10.0 * x)));
    for knudsen in [1.0e-8, 1.0e-2, 10.0]
    {
      halves("angle", 200, &|x| coefficients_at(mach, 180.0 * x, knudsen));
    }
  }
}

#[test]
fn halving_the_strips_quarters_the_error()
{
  let rate = [0.0, 0.05, 0.02];
  for (mach, path) in REGIMES
  {
    let air = air(path);
    let velocity =
      scale(&direction(12.0), mach * air.atmosphere.speed_of_sound);
    let load = |count| vehicle::<f64>(count).load(&velocity, &rate, &air);
    // a strip ends at 37 m, where the nose begins
    let exact = load(3200);
    let (coarse, fine) = (
      largest_difference(&load(50), &exact),
      largest_difference(&load(200), &exact));
    assert!(fine.0 < 0.08 * coarse.0, "Mach {mach}: {coarse:?} {fine:?}");
    assert!(fine.1 < 0.08 * coarse.1, "Mach {mach}: {coarse:?} {fine:?}");
    let size = norm(&exact.force);
    assert!(coarse.0 < 4.0e-3 * size && coarse.1 < 0.1 * size,
      "Mach {mach}: {} {}", coarse.0 / size, coarse.1 / size);
  }
}

/// Axial flight with a slow turn about the centre of mass at 20 m.
fn pitching_moment(
  vehicle: &Vehicle<f64>, speed: f64, rate: f64,
  air: &AerodynamicEnvironment<f64>) -> f64
{
  let centre = [20.0, 0.0, 0.0];
  let turning = [0.0, rate, 0.0];
  // the origin moves because the centre of mass does not
  let velocity =
    add_scaled(&[speed, 0.0, 0.0], -1.0, &cross(&turning, &centre));
  vehicle.load(&velocity, &turning, air).about(&scale(&centre, -1.0)).moment[1]
}

#[test]
fn a_turning_body_is_damped()
{
  let vehicle = vehicle::<f64>(100);
  for (mach, path) in REGIMES
  {
    let air = air(path);
    let speed = mach * air.atmosphere.speed_of_sound;
    for rate in [-0.2, -1.0e-3, 1.0e-3, 0.2]
    {
      let moment = pitching_moment(&vehicle, speed, rate, &air);
      assert!(moment * rate < 0.0, "Mach {mach}, {rate} rad/s: {moment}");
    }
  }
}

/// For a slender body the moment is
/// `-rho u omega [(x_b - x_c)^2 S_b + int S (x - x_c) dx]`.
#[test]
fn the_damping_of_a_slender_body_is_the_momentum_of_its_wake()
{
  let count = 400;
  let stations: Vec<f64> =
    (0..=count).map(|i| 50.0 * i as f64 / count as f64).collect();
  let radii: Vec<f64> = stations.iter()
    .map(|x| 0.4 * (1.0 - ((x - 20.0).max(0.0) / 30.0).powi(2))).collect();
  let mut vehicle = Vehicle {
    strips: strips_along_profile(&stations, &radii).unwrap(),
    base: EndFace::new(0.0, 0.4, Facing::Aft).unwrap(),
    body: BodyAerodynamics::new(
      0.8, 50.0, AerodynamicCoefficients::published()).unwrap(),
  };
  // S = pi 0.16 (1 - t^2)^2 with t = (x - 20) / 30 on the nose
  let base = PI * 0.16;
  // int_0^20 (x - 20) dx + 900 int_0^1 (1 - t^2)^2 t dt
  let bracket = base * 400.0 + base * (-200.0 + 900.0 / 6.0);
  let air = air(6.6e-8);
  for speed in [150.0, 250.0]
  {
    let rate = 1.0e-7;
    let moment = pitching_moment(&vehicle, speed, rate, &air);
    let expected = -air.atmosphere.density * speed * rate * bracket;
    assert!((moment / expected - 1.0).abs() < 5.0e-4, "{moment} {expected}");
  }
  // cut in quarters it is still damped
  vehicle.strips = strips_along_profile(
    &[0.0, 20.0, 35.0, 50.0], &[0.4, 0.4, 0.3, 0.0]).unwrap();
  assert!(pitching_moment(&vehicle, 200.0, 1.0e-3, &air) < 0.0);
}

fn flap() -> FlapSurface<f64>
{
  FlapSurface::new(
    30.0, 4.0, 8.0, 2.0, [6.0, 4.5, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    .unwrap()
}

/// At every angle of attack to 90 degrees and every deflection, in each regime.
#[test]
fn a_flap_is_pushed_from_its_windward_side()
{
  let vehicle = vehicle::<f64>(4);
  let flap = flap();
  for (mach, path) in REGIMES
  {
    let air = air(path);
    let speed = mach * air.atmosphere.speed_of_sound;
    for step in 0..=9
    {
      let (sine, cosine) = (10.0 * step as f64).to_radians().sin_cos();
      let velocity = [speed * cosine, 0.0, speed * sine];
      for deflection in [-1.4, -0.7, 0.0, 0.35, 1.2]
      {
        let result =
          vehicle.body.flap_load(&flap, deflection, &velocity, &air);
        let (chord, normal) = flap.axes(deflection);
        let force = result.load.force;
        // power is taken from the vehicle
        assert!(dot(&force, &velocity) <= 0.0);
        assert!(dot(&force, &normal) * dot(&velocity, &normal) <= 0.0);
        // the hinge moment is the moment of the normal force about the hinge
        let push = dot(&force, &normal);
        let size = speed * speed * air.atmosphere.density * 30.0 * 4.0;
        assert!((result.hinge_moment
          - dot(&result.load.moment, &flap.hinge_axis)).abs() < 1.0e-12 * size);
        if push.abs() > 1.0e-9 * size / 4.0
        {
          let distance = result.hinge_moment / push;
          assert!(distance > 0.0 && distance < 4.0, "{distance} m of 4 m");
        }
        // the same plate described by its other face
        let other = FlapSurface::new(30.0, 4.0, 8.0, 2.0, [6.0, 4.5, 0.0],
          [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]).unwrap();
        let mirrored =
          vehicle.body.flap_load(&other, -deflection, &velocity, &air);
        for i in 0..3
        {
          assert!((mirrored.load.force[i] - force[i]).abs() < 1.0e-12 * size);
          assert!((mirrored.load.moment[i] - result.load.moment[i]).abs()
            < 1.0e-12 * size);
        }
        assert!((mirrored.hinge_moment + result.hinge_moment).abs()
          < 1.0e-12 * size);
        assert!(dot(&chord, &normal).abs() < 1.0e-15);
      }
    }
  }
}

/// Far above Mach 8 a flap is a Newtonian plate, and the triangles know its
/// load.
#[test]
fn a_hypersonic_flap_agrees_with_triangles()
{
  let vehicle = vehicle::<f64>(4);
  let flap = FlapSurface::new(
    32.0, 4.0, 8.0, 2.0, [6.0, 4.5, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    .unwrap();
  let air = air(1.0e-7);
  let mach = 400.0;
  let speed = mach * air.atmosphere.speed_of_sound;
  let stagnation = stagnation_pressure_coefficient(mach, 1.4);
  for degrees in [20.0_f64, 60.0, 90.0]
  {
    let (sine, cosine) = degrees.to_radians().sin_cos();
    let velocity = [speed * cosine, 0.0, speed * sine];
    for deflection in [0.0_f64, 0.5]
    {
      let (chord, _) = flap.axes(deflection);
      let plate = triangulate_plate(
        &[2.0, 4.5, 0.0], &[8.0, 0.0, 0.0], &scale(&chord, 4.0), 3, 3).unwrap();
      let expected = newtonian_surface_load(
        &plate, &velocity, air.atmosphere.density, stagnation);
      let load =
        vehicle.body.flap_load(&flap, deflection, &velocity, &air).load;
      for i in 0..3
      {
        // the remainder of the slope 4/M of linear theory is of order 1/M
        assert!((load.force[i] - expected.force[i]).abs()
          < 2.0e-2 * norm(&expected.force), "{degrees} {deflection} {i}");
      }
    }
  }
}

#[test]
fn a_leading_face_is_pushed_and_a_trailing_one_is_pulled()
{
  let body = vehicle::<f64>(4).body;
  let aft = EndFace::new(0.0, 4.5, Facing::Aft).unwrap();
  let forward = EndFace::new(50.0, 4.5, Facing::Forward).unwrap();
  let none = EngineExhaust::none();
  for (mach, path) in REGIMES
  {
    let air = air(path);
    let speed = mach * air.atmosphere.speed_of_sound;
    let velocity = [speed, 0.1 * speed, 0.0];
    let back = [-speed, 0.1 * speed, 0.0];
    let load = |face, velocity| body.end_face_load(face, velocity, &none, &air);
    let (lead, trail) = (load(&forward, &velocity), load(&aft, &velocity));
    assert!(lead.force[0] < 0.0, "Mach {mach}");
    assert!(trail.force[0] <= 0.0, "Mach {mach}: {}", trail.force[0]);
    assert!(lead.force[0].abs() > 3.0 * trail.force[0].abs(),
      "Mach {mach}: {} {}", lead.force[0], trail.force[0]);
    // Newtonian air slides off a flat face, any other pushes it sideways
    assert!(lead.force[1] < 0.0 || (mach == 8.0 && lead.force[1] == 0.0));
    // the same vehicle flown the other way
    let mirrored = load(&aft, &back);
    assert_eq!(mirrored.force[0], -lead.force[0]);
    assert_eq!(mirrored.force[1], lead.force[1]);
    assert_eq!(load(&forward, &back).force[0], -trail.force[0]);
  }
}

#[test]
fn engines_change_the_pressure_on_their_end()
{
  let body = vehicle::<f64>(4).body;
  let aft = EndFace::new(0.0, 4.5, Facing::Aft).unwrap();
  let air = air(1.0e-6);
  let drag = |mach: f64, exhaust: &EngineExhaust<f64>|
  {
    let speed = mach * air.atmosphere.speed_of_sound;
    let load = body.end_face_load(&aft, &[speed, 0.0, 0.0], exhaust, &air);
    load.force[0] / (0.5 * air.atmosphere.density * speed * speed * aft.area())
  };
  let firing = EngineExhaust::new(3.0e7, 0.2 * aft.area()).unwrap();
  let none = EngineExhaust::none();
  // ascent: the tank of the Shuttle at Mach 0.95, and no suction from Mach 2
  assert!((drag(0.95, &none) + 0.156 - 0.0).abs() < 0.05);
  assert!((drag(0.95, &firing) / drag(0.95, &none) - 1.19 * 0.8).abs() < 1e-12);
  assert!(drag(2.5, &none) < -0.1);
  assert_eq!(drag(2.5, &firing), 0.0);
  // landing burn: the face loses its load as the thrust grows
  let mut previous = drag(-2.0, &none);
  assert!(previous > 1.4);
  let speed = 2.0 * air.atmosphere.speed_of_sound;
  let unit = 0.5 * air.atmosphere.density * speed * speed * aft.area();
  for (thrust, share) in [(0.5, 0.40), (1.0, 0.23), (2.0, 0.08), (4.0, 0.0)]
  {
    let exhaust = EngineExhaust::new(thrust * unit, 0.1).unwrap();
    let load = drag(-2.0, &exhaust);
    assert!((load / drag(-2.0, &none) - share).abs() < 1.0e-12);
    assert!(load < previous);
    previous = load;
  }
}

#[test]
fn at_rest_only_a_wall_of_another_temperature_is_felt()
{
  let vehicle = vehicle::<f64>(10);
  let still = [0.0; 3];
  let dense = vehicle.load(&still, &still, &air(6.6e-8));
  assert_eq!(dense, AerodynamicLoad::zero());
  // a warm closed body in rarefied gas pushes itself nowhere
  let thin = air(1.0e3);
  let load = vehicle.load(&still, &still, &thin);
  assert!(norm(&load.force) < 1.0e-12 * thin.atmosphere.pressure * 64.0);
  assert!(norm(&load.moment) < 1.0e-12 * thin.atmosphere.pressure * 64.0);
}

/// A number that went wrong upstream has to reach the caller. Zero load would
/// hide it.
#[test]
fn what_is_not_a_number_shows_in_every_load()
{
  let body = vehicle::<f64>(4).body;
  let strip = AerodynamicStrip::new(3.0, 2.0, 2.0, -0.3).unwrap();
  let none = EngineExhaust::none();
  let shown = |load: &AerodynamicLoad<f64>|
    load.force.iter().any(|x| x.is_nan());
  for (mach, path) in REGIMES
  {
    let good = air(path);
    let speed = mach * good.atmosphere.speed_of_sound;
    for spoiled in 0..6
    {
      let mut velocity = [0.6 * speed, 0.0, 0.8 * speed];
      let mut air = good;
      match spoiled
      {
        0..=2 => velocity[spoiled] = f64::NAN,
        3 => air.atmosphere.density = f64::NAN,
        4 => air.atmosphere.speed_of_sound = f64::NAN,
        _ => air.atmosphere.mean_free_path = f64::NAN,
      }
      // free-molecular flow takes the pressure and does not ask for the density
      let skipped = spoiled == 3 && path > 5.0;
      let flow = LocalFlow::uniform(velocity);
      let strip_shown = shown(&body.strip_load(&strip, &flow, &air));
      let flap_shown =
        shown(&body.flap_load(&flap(), 0.3, &velocity, &air).load);
      assert!(skipped || (strip_shown && flap_shown), "{spoiled} Mach {mach}");
      for facing in [Facing::Aft, Facing::Forward]
      {
        let face = EndFace::new(0.0, 2.0, facing).unwrap();
        let load = body.end_face_load(&face, &velocity, &none, &air);
        assert!(skipped || shown(&load), "{spoiled} Mach {mach} {facing:?}");
      }
    }
  }
  let mut air = air(6.6e-8).atmosphere;
  air.density = f64::NAN;
  let nose = StagnationPoint::new(0.1113, 4.5, 0.85).unwrap();
  assert!(nose.heat_flux(&air, 7000.0, 900.0).is_nan());
  assert!(nose.equilibrium_wall_temperature(&air, 7000.0).is_nan());
}

#[test]
fn a_flap_at_rest_has_its_force_at_the_centroid()
{
  assert_eq!(flap().center_of_pressure(0.0, &[0.0; 3]), [0.0, 2.0, 0.0]);
}

#[test]
fn a_vacuum_has_no_load()
{
  let vehicle = vehicle::<f64>(10);
  let mut space = air(1.0e6);
  space.atmosphere.pressure = 0.0;
  space.atmosphere.density = 0.0;
  space.atmosphere.mean_free_path = f64::INFINITY;
  let velocity = [5000.0, 100.0, 5000.0];
  let load = vehicle.load(&velocity, &[0.1, 0.1, 0.1], &space);
  assert!(norm(&load.force) == 0.0 && norm(&load.moment) == 0.0);
  let result = vehicle.body.flap_load(&flap(), 0.3, &velocity, &space);
  assert!(norm(&result.load.force) == 0.0 && result.hinge_moment == 0.0);
  let fin = GridFin::new(12.0, [40.0, 0.0, 6.0], [0.0, 0.0, 1.0]).unwrap();
  let force = vehicle.body.grid_fin_force(&fin, 0.3, &velocity, &space);
  assert_eq!(norm(&force), 0.0);
}

/// From the ground to 1000 km in the standard atmosphere, in both precisions.
#[test]
fn single_precision_gives_the_same_loads()
{
  let (double, single) = (vehicle::<f64>(20), vehicle::<f32>(20));
  let narrow = |x: &Vector3<f64>| x.map(|value| value as f32);
  for (altitude, speed) in [
    (0.0, 80.0), (1.0e4, 300.0), (3.0e4, 1500.0), (6.0e4, 6000.0),
    (9.0e4, 7500.0), (1.2e5, 7800.0), (3.0e5, 7700.0), (1.0e6, 7300.0)]
  {
    let environment = AerodynamicEnvironment::new(
      us_standard_atmosphere_1976::<f64>().state_at_altitude(altitude), 500.0)
      .unwrap();
    let in_single = AerodynamicEnvironment::new(
      us_standard_atmosphere_1976::<f32>()
        .state_at_altitude(altitude as f32), 500.0).unwrap();
    for degrees in [2.0, 70.0, 175.0]
    {
      let velocity = scale(&direction(degrees), speed);
      let rate = [0.0, 0.01, 0.0];
      let expected = double.load(&velocity, &rate, &environment);
      let load = single.load(&narrow(&velocity), &narrow(&rate), &in_single);
      let size = norm(&expected.force);
      for i in 0..3
      {
        assert!((load.force[i] as f64 - expected.force[i]).abs()
          < 2.0e-4 * size, "{altitude} {degrees}: {} {}", load.force[i],
          expected.force[i]);
        assert!((load.moment[i] as f64 - expected.moment[i]).abs()
          < 1.0e-2 * size, "{altitude} {degrees}: {} {}", load.moment[i],
          expected.moment[i]);
      }
    }
  }
}

/// A strip far out on a bent body is loaded by its own velocity only.
#[test]
fn a_strip_sees_no_other_velocity_than_its_own()
{
  let vehicle = vehicle::<f64>(10);
  let air = air(1.0e-6);
  let speed = 2.0 * air.atmosphere.speed_of_sound;
  let strip = vehicle.strips[8];
  let rigid = rigid_body_flow(
    &[speed, 0.0, 30.0], &[0.0, 0.05, 0.0], strip.station);
  let given = LocalFlow {
    velocity: [speed, 0.0, 30.0 - 0.05 * strip.station],
    velocity_gradient: [0.0, 0.0, -0.05],
  };
  assert_eq!(
    vehicle.body.strip_load(&strip, &rigid, &air),
    vehicle.body.strip_load(&strip, &given, &air));
}

/// Mach number, angle of attack in degrees, mean free path in m, and the loads
/// over the dynamic pressure: force and moment of a strip, force on an aft end
/// with engines, load and hinge moment of a flap, force on a grid fin.
type Reference = (f64, f64, f64, [f64; 6], [f64; 3], [f64; 7], [f64; 3]);

/// The whole model written a second time from the note, in Python, with every
/// integral around the body by quadrature on 40 000 points. NumPy 2.5.5 and
/// SciPy 1.18.1 (`erf`, `leggauss`); inputs as in the test below.
const REFERENCES: [Reference; 14] = [
  (0.25, 5.0, 6.6e-8,
    [1.202921150e-1, 2.699910797, -3.663673692, 0.0,
      -7.518163721, -5.540441948],
    [-9.418060323, 0.0, 0.0],
    [0.0, 1.913377065, -4.525562331, -9.754234080,
      6.341246238, 2.681035908, -9.754234080],
    [-4.527078528, 3.869073091, 0.0]),
  (0.25, 90.0, 6.6e-8,
    [2.499409905e1, 3.318903285, -4.425204380, 0.0, -9.080888156, -6.810666117],
    [0.0, 0.0, 0.0],
    [0.0, 1.330035870e1, -3.145830660e1, -6.480417984e1,
      0.0, 0.0, -6.480417984e1],
    [-8.769571173e-2, 1.026273943, 0.0]),
  (0.7, 40.0, 1.0e-7,
    [9.491542770, 1.605516822e1, -2.142336960e1, 0.0,
      -4.396253971e1, -3.294654311e1],
    [-5.517509983, 0.0, 0.0],
    [0.0, 1.096500611e1, -2.593467830e1, -5.411819580e1,
      2.000110757e1, 8.456332647, -5.411819580e1],
    [-3.646755825, 9.274675599, 0.0]),
  (0.95, 10.0, 1.0e-7,
    [-3.303179017, 5.250968002, -7.017838913, 0.0,
      -1.440119027e1, -1.077542392e1],
    [-1.015963963e1, 0.0, 0.0],
    [0.0, 3.941888506, -9.323443071, -1.996431119e1,
      1.216283070e1, 5.142362339, -1.996431119e1],
    [-7.773481358, 4.888034500, 0.0]),
  (1.1, 170.0, 1.0e-7,
    [5.958004708, -5.050928175, 6.748862565, 0.0, 1.384922839e1, 1.036492553e1],
    [2.456743508e1, 1.300535051e1, -1.734046734e1],
    [0.0, 4.126405356, -9.759866463, -2.089882565e1,
      -1.273216370e1, -5.383072471, -2.089882565e1],
    [8.649632891, 1.021255937, 0.0]),
  (1.6, 25.0, 1.0e-6,
    [-1.271971396e1, 1.354214625e1, -1.806505670e1, 0.0,
      -3.707100178e1, -2.778961262e1],
    [-6.278628174, 0.0, 0.0],
    [0.0, 1.027901809e1, -2.431216404e1, -5.126594296e1,
      2.499860872e1, 1.056924224e1, -5.126594296e1],
    [-5.871864344, 8.106912744, 0.0]),
  (2.5, 120.0, 1.0e-6,
    [-6.162646102, -1.308669707, 1.747668438, 0.0, 3.586361274, 2.685499295],
    [2.072814022e1, 2.862776306e1, -3.817035074e1],
    [0.0, 1.806208737e1, -4.272085399e1, -8.838914536e1,
      -1.930031788e1, -8.160043518, -8.838914536e1],
    [7.252758875e-1, 7.500402775, 0.0]),
  (3.7, 15.0, 1.0e-6,
    [-1.107708430e1, 7.590322974, -1.012340960e1, 0.0,
      -2.077408012e1, -1.557597527e1],
    [-1.917954513, 0.0, 0.0],
    [0.0, 3.654904989, -8.644663223, -1.840421969e1,
      1.046134765e1, 4.422986845, -1.840421969e1],
    [-5.016823968, 6.365047857, 0.0]),
  (4.4, 70.0, 1.0e-6,
    [-1.212081266e1, 1.350284829e1, -1.800401811e1, 0.0,
      -3.694574550e1, -2.770896993e1],
    [-5.054024288e-1, 0.0, 0.0],
    [0.0, 1.894508698e1, -4.480934446e1, -9.248276193e1,
      1.339455425e1, 5.663126707, -9.248276193e1],
    [-8.770684834e-1, 4.804651835, 0.0]),
  (9.0, 40.0, 1.0e-5,
    [-1.264298837e1, 1.130423861e1, -1.507231815e1, 0.0,
      -3.092965286e1, -2.319723965e1],
    [-4.307351941e-1, 0.0, 0.0],
    [0.0, 9.352896611, -2.212168076e1, -4.616156934e1,
      1.706048216e1, 7.213056166, -4.616156934e1],
    [-3.496665804, 9.289734832, 0.0]),
  (9.0, 150.0, 1.0e-5,
    [1.859065305e-2, 1.715741547e-2, -2.287655396e-2, 0.0,
      -4.694459510e-2, -3.520844632e-2],
    [3.195489414e1, 0.0, 0.0],
    [0.0, 6.163878267, -1.457894307e1, -3.062065480e1,
      -1.371255188e1, -5.797573945, -3.062065480e1],
    [3.310464620, 5.804649207, 0.0]),
  (20.0, 45.0, 1.0e-2,
    [-1.395965087e1, 1.215758962e1, -1.621011949e1, 0.0,
      -3.365073974e1, -2.523805481e1],
    [-9.691052200e-2, 0.0, 0.0],
    [-1.287581552, 1.086072044e1, -2.489083468e1, -5.211861677e1,
      1.574549695e1, 9.452955324, -5.211861677e1],
    [-3.056206104, 9.123712572, 0.0]),
  (24.0, 60.0, 3.0e-1,
    [-1.554624490e1, 1.432710217e1, -1.910280289e1, 0.0,
      -3.755905676e1, -2.816929257e1],
    [-8.668681069e-2, 0.0, 0.0],
    [-6.278898048, 1.817616385e1, -3.625736461e1, -7.782671707e1,
      8.872871596, 1.738544477e1, -7.782671707e1],
    [-1.689062578, 7.143152820, 0.0]),
  (26.0, 10.0, 5.0e+01,
    [-4.812960304e1, 5.203376278, -6.937835037, 0.0,
      -2.626010619e1, -1.969507964e1],
    [-1.301971324e-1, 0.0, 0.0],
    [-9.434074004, 1.266694852, -1.966097844, -4.600464440,
      -7.006325706, 1.752300485e1, -4.600464440],
    [-5.119360920, 5.154334804, 0.0]),
];

#[test]
fn every_load_agrees_with_an_independent_model()
{
  let body = vehicle::<f64>(4).body;
  let strip = AerodynamicStrip::between(0.0, 4.5, 2.0, 3.5).unwrap();
  let aft = EndFace::new(0.0, 4.5, Facing::Aft).unwrap();
  let fin = GridFin::new(12.0, [0.0; 3], [0.0, 0.0, 1.0]).unwrap();
  for (mach, degrees, path, on_strip, on_end, on_flap, on_fin) in REFERENCES
  {
    let air = air(path);
    let speed = mach * air.atmosphere.speed_of_sound;
    let velocity = scale(&direction(degrees), speed);
    let pressure = 0.5 * air.atmosphere.density * speed * speed;
    // in m^2 or m^3, on loads between 0.1 and 100
    let agree = |name: &str, found: &[f64], expected: &[f64], tolerance: f64|
    {
      for (a, b) in found.iter().zip(expected)
      {
        assert!((a / pressure - b).abs() <= tolerance,
          "{name}, Mach {mach}, {degrees}: {} {b}", a / pressure);
      }
    };
    let flow =
      LocalFlow { velocity, velocity_gradient: [0.0, 0.02, -0.05] };
    let load = body.strip_load(&strip, &flow, &air);
    // the quadrature over molecules has 24 intervals here
    let tolerance = if path > 1.0e-3 { 5.0e-3 } else { 1.0e-8 };
    agree("strip", &[load.force, load.moment].concat(), &on_strip, tolerance);
    let exhaust =
      EngineExhaust::new(0.6 * pressure * aft.area(), 10.0).unwrap();
    let load = body.end_face_load(&aft, &velocity, &exhaust, &air);
    agree("end", &load.force, &on_end, 1.0e-8);
    let result = body.flap_load(&flap(), 0.4, &velocity, &air);
    let mut numbers = [result.load.force, result.load.moment].concat();
    numbers.push(result.hinge_moment);
    agree("flap", &numbers, &on_flap, 1.0e-7);
    let force = body.grid_fin_force(&fin, 0.1, &velocity, &air);
    agree("grid fin", &force, &on_fin, 1.0e-8);
  }
}
