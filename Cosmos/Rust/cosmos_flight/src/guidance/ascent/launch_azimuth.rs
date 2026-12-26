//! From an inclination to the direction of the launch.
//! Derivation note, section 3. C++ twin: `LaunchAzimuth.h`.

use cosmos_atmosphere::planet::{surface_frame_velocity, Planet};
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add_scaled, cross, dot, norm, scale, subtract, zero_vector, Vector3,
};

/// How far the sine of an azimuth may be from one, in machine epsilons, to count
/// as due east or due west. Chosen, not physics: two azimuths that close to 90
/// degrees differ by less than 2e-7 rad in double precision.
pub const AZIMUTH_TOLERANCE_IN_EPSILONS: f64 = 16.0;

/// One way to launch into an orbit of a given inclination.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaunchAzimuth<T: RealField>
{
  /// rad, clockwise from north, 0 to 2 pi: the direction of the inertial
  /// velocity in orbit, Eq. (3.2). Humble Eq. (2.41b), with the geocentric
  /// latitude.
  pub inertial_azimuth: T,
  /// rad, clockwise from north, 0 to 2 pi: the direction of the velocity to add
  /// to that of the ground, Eq. (3.4). The azimuth of the pitch-over.
  pub relative_azimuth: T,
  /// m/s, the size of the velocity to add, Eq. (3.5).
  pub relative_speed: T,
  /// The normal of the orbit, a unit vector along its angular momentum, in the
  /// components of the position, Eq. (3.1).
  pub orbit_normal: Vector3<T>,
}

/// All ways to launch into the orbit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaunchAzimuths<T: RealField>
{
  /// How many entries of `solutions` hold: none when the inclination is below
  /// the geocentric latitude (or above 180 degrees minus it) and on the axis of
  /// the planet, one when they are equal, else two.
  pub count: usize,
  /// The northward launch first, then the southward one. Zeros where there is
  /// no solution.
  pub solutions: [LaunchAzimuth<T>; 2],
}

/// The azimuths that lead from a site into an orbit of the inclination in rad,
/// 0 to pi, whose plane contains the site at the instant of launch.
///
/// `position` is the site, or any position to depart from, in m from the centre
/// of the planet, inertial components. `orbital_speed` is the inertial speed in
/// orbit in m/s; it enters the direction relative to the ground only.
///
/// The orbit plane contains the centre, so it is the geocentric latitude that
/// bounds the inclination.
pub fn launch_azimuths<T: RealField>(
  planet: &Planet<T>,
  position: &Vector3<T>,
  orbital_speed: T,
  inclination: T) -> LaunchAzimuths<T>
{
  let zero = T::zero();
  let one = T::one();
  let none = LaunchAzimuth
  {
    inertial_azimuth: zero,
    relative_azimuth: zero,
    relative_speed: zero,
    orbit_normal: zero_vector(),
  };
  let mut azimuths = LaunchAzimuths { count: 0, solutions: [none; 2] };

  let up = scale(position, one / norm(position));
  let cosine_latitude = (up[0] * up[0] + up[1] * up[1]).square_root();
  if !(cosine_latitude > zero)
  {
    return azimuths;
  }
  let east = [-up[1] / cosine_latitude, up[0] / cosine_latitude, zero];
  let north = cross(&up, &east);

  let sine = inclination.cosine() / cosine_latitude;
  let excess = sine.absolute_value() - one;
  let tolerance =
    T::from_f64(AZIMUTH_TOLERANCE_IN_EPSILONS) * T::machine_epsilon();
  if excess > tolerance
  {
    return azimuths;
  }
  let sine = sine.maximum(-one).minimum(one);
  let cosine = if excess >= -tolerance
  {
    zero
  }
  else
  {
    ((one - sine) * (one + sine)).square_root()
  };

  let ground = surface_frame_velocity(planet, position);
  azimuths.count = if cosine > zero { 2 } else { 1 };
  for k in 0..azimuths.count
  {
    let cosine = if k == 0 { cosine } else { -cosine };
    let direction = add_scaled(&scale(&north, cosine), sine, &east);
    let relative = subtract(&scale(&direction, orbital_speed), &ground);
    azimuths.solutions[k] = LaunchAzimuth
    {
      inertial_azimuth: compass_angle(sine, cosine),
      relative_azimuth:
        compass_angle(dot(&relative, &east), dot(&relative, &north)),
      relative_speed: norm(&relative),
      orbit_normal: add_scaled(&scale(&north, sine), -cosine, &east),
    };
  }
  azimuths
}

/// rad, 0 to 2 pi, clockwise from north.
fn compass_angle<T: RealField>(east: T, north: T) -> T
{
  let angle = east.arctangent_2(north);
  if angle < T::zero()
  {
    angle + T::from_f64(2.0) * T::pi()
  }
  else
  {
    angle
  }
}
