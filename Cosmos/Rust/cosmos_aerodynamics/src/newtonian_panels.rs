//! Newtonian load on a surface of triangles: the check on the closed forms, by
//! a route that shares nothing with them but the pressure law. Note, section
//! 11.
//!
//! The sum has no state that one triangle shares with the next, so it can run
//! as a kernel. The generators allocate and are for the host.
//! C++ twin: `Aerodynamics/NewtonianPanels.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add, add_scaled, cross, dot, norm_squared, scale, subtract, Vector3};

use crate::strip::{check_profile, AerodynamicLoad};
use crate::AerodynamicsError;

/// Corners in m, counter-clockwise seen from the air.
pub type Triangle<T> = [Vector3<T>; 3];

/// Load on one triangle about the origin, eq. (41). Velocity of the surface
/// relative to the air in m/s, density in kg/m^3.
pub fn newtonian_triangle_load<T: RealField>(
  triangle: &Triangle<T>,
  velocity: &Vector3<T>,
  density: T,
  stagnation_pressure_coefficient: T,
) -> AerodynamicLoad<T>
{
  let [first, second, third] = triangle;
  let half = T::from_f64(0.5);
  let area = scale(
    &cross(&subtract(second, first), &subtract(third, first)), half);
  let swept = dot(velocity, &area);
  if swept <= T::zero()
  {
    // in the lee, or without area
    return AerodynamicLoad::zero();
  }
  let force = scale(&area, -half * density * stagnation_pressure_coefficient
    * swept * swept / norm_squared(&area));
  let centroid =
    scale(&add(&add(first, second), third), T::one() / T::from_f64(3.0));
  AerodynamicLoad { force, moment: cross(&centroid, &force) }
}

/// Load on a surface about the origin: the sum over its triangles.
pub fn newtonian_surface_load<T: RealField>(
  triangles: &[Triangle<T>],
  velocity: &Vector3<T>,
  density: T,
  stagnation_pressure_coefficient: T,
) -> AerodynamicLoad<T>
{
  let mut total = AerodynamicLoad::zero();
  for triangle in triangles
  {
    total = total.add(&newtonian_triangle_load(
      triangle, velocity, density, stagnation_pressure_coefficient));
  }
  total
}

/// The closed surface of a body of revolution about x, inscribed with `sides`
/// flat sides, from a profile of stations and radii in m, stations increasing.
/// An end whose radius is not zero gets a flat face.
pub fn triangulate_body_of_revolution<T: RealField>(
  stations: &[T],
  radii: &[T],
  sides: usize,
) -> Result<Vec<Triangle<T>>, AerodynamicsError>
{
  check_profile(stations, radii)?;
  if radii.iter().any(|r| *r < T::zero() || !r.is_finite())
  {
    return Err(AerodynamicsError::RadiusOutOfRange);
  }
  if sides < 3
  {
    return Err(AerodynamicsError::TooFewDivisions);
  }
  let zero = T::zero();
  let point = |i: usize, k: usize| -> Vector3<T>
  {
    let angle = T::from_f64(2.0) * T::pi() * T::from_f64((k % sides) as f64)
      / T::from_f64(sides as f64);
    [stations[i], radii[i] * angle.cosine(), radii[i] * angle.sine()]
  };
  let last = stations.len() - 1;
  let mut triangles = Vec::new();
  for k in 0..sides
  {
    for i in 0..last
    {
      let (a, b) = (point(i, k), point(i, k + 1));
      let (c, d) = (point(i + 1, k), point(i + 1, k + 1));
      if radii[i] > zero
      {
        triangles.push([a, b, d]);
      }
      if radii[i + 1] > zero
      {
        triangles.push([a, d, c]);
      }
    }
    if radii[0] > zero
    {
      triangles.push([[stations[0], zero, zero], point(0, k + 1), point(0, k)]);
    }
    if radii[last] > zero
    {
      triangles.push(
        [[stations[last], zero, zero], point(last, k), point(last, k + 1)]);
    }
  }
  Ok(triangles)
}

/// Both sides of a parallelogram without thickness, from a corner and the two
/// edges that leave it, m, cut into `2 first_count second_count` triangles on
/// each side.
pub fn triangulate_plate<T: RealField>(
  corner: &Vector3<T>,
  first_edge: &Vector3<T>,
  second_edge: &Vector3<T>,
  first_count: usize,
  second_count: usize,
) -> Result<Vec<Triangle<T>>, AerodynamicsError>
{
  if first_count == 0 || second_count == 0
  {
    return Err(AerodynamicsError::TooFewDivisions);
  }
  let point = |i: usize, k: usize|
  {
    let along = add_scaled(
      corner, T::from_f64(i as f64) / T::from_f64(first_count as f64),
      first_edge);
    add_scaled(
      &along, T::from_f64(k as f64) / T::from_f64(second_count as f64),
      second_edge)
  };
  let mut triangles = Vec::with_capacity(4 * first_count * second_count);
  for i in 0..first_count
  {
    for k in 0..second_count
    {
      let (a, b) = (point(i, k), point(i + 1, k));
      let (c, d) = (point(i, k + 1), point(i + 1, k + 1));
      triangles.extend([[a, b, d], [a, d, c], [a, d, b], [a, c, d]]);
    }
  }
  Ok(triangles)
}

#[cfg(test)]
mod tests
{
  use super::*;
  use core::f64::consts::PI;

  /// Area vectors of a closed surface add up to zero, and the volume follows
  /// from the divergence theorem.
  #[test]
  fn the_surface_is_closed_and_its_normals_point_outward()
  {
    for radii in [[1.0, 2.0, 0.5], [0.0, 2.0, 0.0], [1.5, 1.0, 0.0]]
    {
      let sides = 400;
      let stations = [-1.0, 1.0, 4.0];
      let surface =
        triangulate_body_of_revolution(&stations, &radii, sides).unwrap();
      let (mut sum, mut volume) = ([0.0_f64; 3], 0.0);
      for [a, b, c] in &surface
      {
        let area = scale(&cross(&subtract(b, a), &subtract(c, a)), 0.5);
        sum = add(&sum, &area);
        volume += dot(&area, a) / 3.0;
      }
      assert!(sum.iter().all(|x| x.abs() < 1.0e-12));
      let frustum = |i: usize| PI / 3.0 * (stations[i + 1] - stations[i])
        * (radii[i] * radii[i] + radii[i] * radii[i + 1]
          + radii[i + 1] * radii[i + 1]);
      let exact = frustum(0) + frustum(1);
      assert!((volume / exact - 1.0).abs() < 6.0 / (sides * sides) as f64 * PI,
        "{volume} {exact}");
    }
  }

  #[test]
  fn a_flat_plate_takes_the_square_of_the_sine()
  {
    let plate = triangulate_plate(
      &[1.0, 0.0, 0.0], &[2.0, 0.0, 0.0], &[0.0, 3.0, 0.0], 4, 5).unwrap();
    assert_eq!(plate.len(), 80);
    for degrees in [-50.0_f64, 0.0, 20.0, 90.0]
    {
      let (sine, cosine) = degrees.to_radians().sin_cos();
      let load = newtonian_surface_load(
        &plate, &[200.0 * cosine, 0.0, 200.0 * sine], 1.5, 1.8);
      let expected = -1.8 * 0.5 * 1.5 * 4.0e4 * 6.0 * sine * sine.abs();
      assert!((load.force[2] - expected).abs() < 1.0e-9);
      assert!(load.force[0].abs() < 1.0e-9);
      // through the centre of the plate, (2, 1.5, 0)
      assert!((load.moment[1] + 2.0 * load.force[2]).abs() < 1.0e-8);
      assert!((load.moment[0] - 1.5 * load.force[2]).abs() < 1.0e-8);
    }
  }

  #[test]
  fn bad_surfaces_are_refused()
  {
    use AerodynamicsError::*;
    let body = triangulate_body_of_revolution::<f64>;
    assert_eq!(body(&[0.0, 1.0], &[1.0, 1.0], 2), Err(TooFewDivisions));
    assert_eq!(body(&[1.0, 1.0], &[1.0, 1.0], 8), Err(ProfileOutOfOrder));
    assert_eq!(body(&[0.0, 1.0], &[1.0, -1.0], 8), Err(RadiusOutOfRange));
    assert_eq!(body(&[0.0, 1.0], &[1.0, f64::NAN], 8), Err(RadiusOutOfRange));
    assert_eq!(
      triangulate_plate(&[0.0_f64; 3], &[1.0; 3], &[1.0; 3], 0, 1),
      Err(TooFewDivisions));
    // a triangle without area has no load
    let line = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]];
    assert_eq!(
      newtonian_triangle_load(&line, &[1.0, 2.0, 3.0], 1.0, 2.0),
      AerodynamicLoad::zero());
  }
}
