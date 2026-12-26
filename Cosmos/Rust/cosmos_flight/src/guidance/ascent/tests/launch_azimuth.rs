use super::{assert_near, assert_vector, site, DEGREE};
use crate::guidance::ascent::launch_azimuths;
use cosmos_atmosphere::planet::{surface_frame_velocity, Planet};
use cosmos_numerical::linear_algebra::fixed_size::{
  add, add_scaled, cross, dot, norm, scale, Vector3,
};
use std::f64::consts::PI;

/// m/s, of a circular orbit 200 km above the equatorial radius.
fn orbital_speed(planet: &Planet<f64>) -> f64
{
  (planet.gravitational_parameter / (planet.equatorial_radius + 2.0e5)).sqrt()
}

fn geocentric_latitude(r: &Vector3<f64>) -> f64
{
  (r[2] / norm(r)).asin()
}

/// The unit vectors east and north of the geocentric horizon.
fn horizon(r: &Vector3<f64>) -> (Vector3<f64>, Vector3<f64>)
{
  let axis = [0.0, 0.0, 1.0];
  let east = cross(&axis, r);
  let east = scale(&east, 1.0 / norm(&east));
  (east, cross(&scale(r, 1.0 / norm(r)), &east))
}

/// The properties that define the answer, Eqs. (3.1) to (3.5): the plane holds
/// the site, has the inclination, and ground velocity plus added velocity is
/// the velocity in orbit.
#[test]
fn the_orbit_holds_the_site_and_has_the_inclination()
{
  let planet = Planet::<f64>::earth();
  let speed = orbital_speed(&planet);
  let mut found = 0;
  for latitude in [-51.0, -5.2, 0.0, 26.0, 28.5, 62.9, 89.0]
  {
    let r = site(&planet, latitude, 77.0);
    let up = scale(&r, 1.0 / norm(&r));
    let (east, north) = horizon(&r);
    for inclination in [0.0, 5.3, 28.5, 51.6, 63.4, 90.0, 98.0, 140.0, 180.0]
    {
      let i = inclination * DEGREE;
      let azimuths = launch_azimuths(&planet, &r, speed, i);
      for solution in &azimuths.solutions[..azimuths.count]
      {
        found += 1;
        let n = solution.orbit_normal;
        assert_near(norm(&n), 1.0, 1.0e-15, "length of the normal");
        assert_near(dot(&n, &up), 0.0, 1.0e-15, "site out of the plane");
        assert_near(n[2], i.cos(), 1.0e-15, "inclination");

        let relative = scale(
          &add_scaled(
            &scale(&north, solution.relative_azimuth.cos()),
            solution.relative_azimuth.sin(), &east),
          solution.relative_speed);
        let inertial =
          add(&relative, &surface_frame_velocity(&planet, &r));
        assert_vector(&inertial, &scale(&cross(&n, &up), speed), 1.0e-11,
          "velocity in orbit");
        let direction = add_scaled(
          &scale(&north, solution.inertial_azimuth.cos()),
          solution.inertial_azimuth.sin(), &east);
        assert_vector(&direction, &cross(&n, &up), 1.0e-15,
          "inertial azimuth");
        // (3.5): the speed depends on the inclination only.
        let ground = norm(&surface_frame_velocity(&planet, &r));
        let expected = (speed * speed + ground * ground
          - 2.0 * speed * planet.rotation_rate * norm(&r) * i.cos()).sqrt();
        assert_near(solution.relative_speed, expected, 1.0e-11, "speed");
      }
    }
  }
  // Counted by hand from the geocentric latitudes: 8, 14, 16, 12, 12, 6, 2.
  assert_eq!(found, 70);
}

/// None below the latitude, one at it, two above, the same way for retrograde
/// orbits and in the southern hemisphere. The latitude is the geocentric one.
#[test]
fn the_latitude_decides_how_many_azimuths_there_are()
{
  let planet = Planet::<f64>::earth();
  let speed = orbital_speed(&planet);
  for latitude in [-45.0, 11.0, 28.5, 70.0]
  {
    let r = site(&planet, latitude, -80.0);
    let least = geocentric_latitude(&r).abs();
    let count = |i: f64| launch_azimuths(&planet, &r, speed, i).count;
    for (i, expected) in [
      (least - 1.0e-6, 0), (least, 1), (least + 1.0e-6, 2), (0.5 * PI, 2),
      (PI - least - 1.0e-6, 2), (PI - least, 1), (PI - least + 1.0e-6, 0),
      (0.0, 0), (PI, 0),
    ]
    {
      assert_eq!(count(i), expected, "latitude {latitude}, inclination {i}");
    }
    let east = launch_azimuths(&planet, &r, speed, least).solutions[0];
    assert_near(east.inertial_azimuth, 0.5 * PI, 1.0e-15, "due east");
    assert_near(east.relative_azimuth, 0.5 * PI, 1.0e-15, "due east");
    let west = launch_azimuths(&planet, &r, speed, PI - least).solutions[0];
    assert_near(west.inertial_azimuth, 1.5 * PI, 1.0e-15, "due west");
  }
  // On the equator every inclination works, and i = 0 in one way.
  let r = site(&planet, 0.0, 10.0);
  assert_eq!(launch_azimuths(&planet, &r, speed, 0.0).count, 1);
  assert_eq!(launch_azimuths(&planet, &r, speed, 1.0e-3).count, 2);
  // On the axis there is no east.
  let pole = [0.0, 0.0, planet.polar_radius()];
  assert_eq!(launch_azimuths(&planet, &pole, speed, 0.5 * PI).count, 0);
}

/// NumPy 2, from the formulas of section 3 with a latitude found by its own
/// iteration: site at geodetic latitude 28.5 degrees, circular orbit at 200 km.
/// In degrees and m/s.
#[test]
fn the_numbers_of_the_note()
{
  let planet = Planet::<f64>::earth();
  let r = site(&planet, 28.5, 0.0);
  assert_near(geocentric_latitude(&r) / DEGREE, 28.3389, 5.0e-5, "latitude");
  for (inclination, north, relative_north, south, relative_south, speed) in [
    (28.5, 86.8403, 86.6651, 93.1597, 93.3349, 7375.867),
    (51.6, 44.8882, 42.6740, 135.1118, 137.3260, 7501.185),
    (90.0, 0.0, 356.9920, 180.0, 183.0080, 7795.002),
    (98.0, 350.9020, 347.9562, 189.0980, 192.0438, 7859.328),
  ]
  {
    let azimuths = launch_azimuths(
      &planet, &r, orbital_speed(&planet), inclination * DEGREE);
    assert_eq!(azimuths.count, 2);
    for (solution, inertial, relative) in [
      (azimuths.solutions[0], north, relative_north),
      (azimuths.solutions[1], south, relative_south),
    ]
    {
      assert_near(
        solution.inertial_azimuth / DEGREE, inertial, 6.0e-5, "inertial");
      assert_near(
        solution.relative_azimuth / DEGREE, relative, 6.0e-5, "relative");
      assert_near(solution.relative_speed, speed, 6.0e-4, "speed");
    }
  }
}

/// The ground moves east, so what is added points west of the orbit's azimuth
/// going north and going south. Humble Eq. (2.41a) has it the other way.
#[test]
fn the_rotation_of_the_ground_turns_the_launch_west()
{
  let planet = Planet::<f64>::earth();
  let r = site(&planet, 28.5, 0.0);
  let azimuths =
    launch_azimuths(&planet, &r, orbital_speed(&planet), 60.0 * DEGREE);
  let [north, south] = azimuths.solutions;
  assert!(north.relative_azimuth < north.inertial_azimuth);
  assert!(south.relative_azimuth > south.inertial_azimuth);
}

#[test]
fn single_precision_finds_the_same_azimuths()
{
  let planet = Planet::<f32>::earth();
  let r = [5.6e6_f32, 0.0, 3.0e6];
  let azimuths = launch_azimuths(&planet, &r, 7784.0, 0.9);
  assert_eq!(azimuths.count, 2);
  let least = (r[2]).atan2(r[0]);
  assert_eq!(launch_azimuths(&planet, &r, 7784.0, least).count, 1);
}
