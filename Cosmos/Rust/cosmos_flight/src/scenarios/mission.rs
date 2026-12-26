//! What complete flights share: a vehicle that stands on the rotating planet,
//! the orbit that a position and a velocity belong to, the numbers that differ
//! between the flights of a campaign, and what a campaign says.
//!
//! Derivation: `documents/derivations/EarthAscentFlight.md`, sections 3, 9 and
//! 11. There is no C++ version yet: `Cosmos/handover/earth_ascent.md`.

use cosmos_atmosphere::planet::{
  east_north_up, gravitational_potential, position_from_geodetic,
  surface_frame_velocity, GeodeticPosition, Planet,
};
use cosmos_dynamics::flexible_body::FlexibleState;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  add_scaled, cross, dot, norm, norm_squared, rotation_matrix, scale,
  subtract, transpose_vector_product, Vector3,
};
use cosmos_numerical::random::RandomStream;

use crate::guidance::attitude_reference::attitude_from_nose;
use crate::simulation::{FlightDispersions, NavigationErrors, PhaseStatus};

/// The channel of the random stream from which the factors of a dispersed
/// flight are drawn. A label, not physics.
pub const DISPERSION_CHANNEL: u32 = 1;
/// The channel of the turbulence of a dispersed flight.
pub const TURBULENCE_CHANNEL: u32 = 2;
/// An eccentricity below this many machine epsilons counts as a circle, whose
/// periapsis has no direction. Chosen: the rounding of the eccentricity vector,
/// a difference of two unit vectors.
pub const CIRCULAR_TOLERANCE_IN_EPSILONS: f64 = 64.0;

/// The motion of an undeformed vehicle that stands on the ground, nose up.
///
/// `site` is where its origin O is, with the longitude that the site has at
/// `time` = 0, when the frame of the planet coincides with the inertial one.
/// `shield_azimuth` in rad, clockwise from north, is where body `z` points.
/// The vehicle turns with the planet: its velocity is `Omega x r` and its
/// angular velocity is that of the planet. Note, Eq. (3.1).
pub fn ground_state<T: RealField, const N: usize>(
  planet: &Planet<T>,
  site: &GeodeticPosition<T>,
  time: T,
  shield_azimuth: T) -> FlexibleState<T, N>
{
  let now = GeodeticPosition
  {
    longitude: site.longitude + planet.rotation_rate * time,
    ..*site
  };
  let position = position_from_geodetic(planet, &now);
  let [east, north, up] = east_north_up(&now);
  let shield = add_scaled(
    &scale(&north, shield_azimuth.cosine()), shield_azimuth.sine(), &east);
  let quaternion = attitude_from_nose(&up, &shield);
  let spin = [T::zero(), T::zero(), planet.rotation_rate];
  FlexibleState::rigid(
    position,
    surface_frame_velocity(planet, &position),
    quaternion,
    transpose_vector_product(&rotation_matrix(&quaternion), &spin))
}

/// Energy per mass of a point that moves in the field of the planet, J/kg:
/// kinetic less the potential with J2. Wie Eq. (3.11) with the potential of
/// Eq. (3.122). It is constant on a free path, with J2 too.
pub fn specific_orbital_energy<T: RealField>(
  planet: &Planet<T>,
  position: &Vector3<T>,
  velocity: &Vector3<T>) -> T
{
  T::from_f64(0.5) * norm_squared(velocity)
    - gravitational_potential(planet, position)
}

/// The ellipse that a position and a velocity belong to when only the central
/// term of gravity acts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitalElements<T: RealField>
{
  /// m.
  pub semi_major_axis: T,
  pub eccentricity: T,
  /// rad, 0 to pi, between the angular momentum and the spin axis.
  pub inclination: T,
  /// rad, of the ascending node from inertial X; zero for an orbit in the
  /// equator, which has no node.
  pub right_ascension: T,
  /// rad, from the node to the periapsis; zero for a circle.
  pub argument_of_periapsis: T,
  /// rad, from the periapsis to the position.
  pub true_anomaly: T,
  /// rad.
  pub mean_anomaly: T,
  /// m, from the centre.
  pub periapsis_radius: T,
  pub apoapsis_radius: T,
  /// s.
  pub period: T,
  /// m^2/s, `r x v`.
  pub angular_momentum: Vector3<T>,
}

/// The elements of the orbit through `position` (m) with `velocity` (m/s)
/// about a centre with `gravitational_parameter` (m^3/s^2). Wie Eqs. (3.11),
/// (3.15), (3.19), (3.24) and (3.25).
///
/// None unless the path is an ellipse that goes round: a negative energy and an
/// angular momentum that is not zero.
pub fn orbital_elements<T: RealField>(
  gravitational_parameter: T,
  position: &Vector3<T>,
  velocity: &Vector3<T>) -> Option<OrbitalElements<T>>
{
  let (zero, one, two) = (T::zero(), T::one(), T::from_f64(2.0));
  let mu = gravitational_parameter;
  let radius = norm(position);
  let momentum = cross(position, velocity);
  let momentum_size = norm(&momentum);
  let energy = T::from_f64(0.5) * norm_squared(velocity) - mu / radius;
  if !(mu > zero && radius > zero && momentum_size > zero && energy < zero
    && energy.is_finite() && momentum_size.is_finite())
  {
    return None;
  }
  let semi_major_axis = -mu / (two * energy);
  // e = v x h / mu - r / |r|, toward the periapsis.
  let toward_periapsis = subtract(
    &scale(&cross(velocity, &momentum), one / mu),
    &scale(position, one / radius));
  let eccentricity = norm(&toward_periapsis);
  if !(eccentricity < one)
  {
    return None;
  }
  let is_circle = eccentricity
    <= T::from_f64(CIRCULAR_TOLERANCE_IN_EPSILONS) * T::machine_epsilon();

  let normal = scale(&momentum, one / momentum_size);
  let inclination = normal[2].maximum(-one).minimum(one).arccosine();
  // Z x h lies along the ascending node; its length is sin i.
  let node_size = (normal[0] * normal[0] + normal[1] * normal[1]).square_root();
  let node = if node_size > zero
  {
    [-normal[1] / node_size, normal[0] / node_size, zero]
  }
  else
  {
    [one, zero, zero]
  };
  // In the plane, a quarter turn ahead of the node.
  let ahead = cross(&normal, &node);
  let angle_from_node = |direction: &Vector3<T>| {
    dot(direction, &ahead).arctangent_2(dot(direction, &node))
  };
  let turn = two * T::pi();
  let wrapped = |angle: T| if angle < zero { angle + turn } else { angle };
  let argument_of_latitude = angle_from_node(position);
  let argument_of_periapsis =
    if is_circle { zero } else { wrapped(angle_from_node(&toward_periapsis)) };
  let true_anomaly = wrapped(argument_of_latitude - argument_of_periapsis);
  // tan(E / 2) = sqrt((1 - e) / (1 + e)) tan(nu / 2), in the form that has no
  // pole: E = atan2(sqrt(1 - e^2) sin nu, e + cos nu).
  let eccentric_anomaly = ((one - eccentricity * eccentricity).square_root()
    * true_anomaly.sine())
    .arctangent_2(eccentricity + true_anomaly.cosine());
  let mean_anomaly =
    wrapped(eccentric_anomaly - eccentricity * eccentric_anomaly.sine());
  Some(OrbitalElements
  {
    semi_major_axis,
    eccentricity,
    inclination,
    right_ascension: if node_size > zero
    {
      wrapped(node[1].arctangent_2(node[0]))
    }
    else
    {
      zero
    },
    argument_of_periapsis,
    true_anomaly,
    mean_anomaly,
    periapsis_radius: semi_major_axis * (one - eccentricity),
    apoapsis_radius: semi_major_axis * (one + eccentricity),
    period: turn
      * (semi_major_axis * semi_major_axis * semi_major_axis / mu)
        .square_root(),
    angular_momentum: momentum,
  })
}

/// rad per revolution by which the second zonal harmonic turns the node of an
/// orbit with the semi-latus rectum `p` (m) and the inclination in rad: Wie
/// Eq. (3.134), `-3 pi J2 (a / p)^2 cos i`. Negative, westward, for an orbit
/// that goes with the planet.
pub fn node_regression_per_revolution<T: RealField>(
  planet: &Planet<T>,
  semi_latus_rectum: T,
  inclination: T) -> T
{
  let ratio = planet.equatorial_radius / semi_latus_rectum;
  -T::from_f64(3.0) * T::pi() * planet.second_zonal_harmonic * ratio * ratio
    * inclination.cosine()
}

/// One standard deviation of everything that a dispersed flight draws. Every
/// number is an input: the scenario that uses it says where it comes from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DispersionSpread<T>
{
  /// Of the factors of [`FlightDispersions`], as a share of one.
  pub density: T,
  pub wind: T,
  pub thrust: T,
  pub specific_impulse: T,
  pub dry_mass: T,
  pub aerodynamic_force: T,
  pub crossflow_drag: T,
  /// m, of each inertial component of the navigation error.
  pub navigation_position: T,
  /// m/s.
  pub navigation_velocity: T,
  /// rad, about each body axis.
  pub navigation_attitude: T,
  /// rad/s, about each body axis.
  pub navigation_rate: T,
  /// No draw lies farther from its mean than this many deviations. With a
  /// spread below one over it every factor stays positive.
  pub truncation: T,
}

impl<T: RealField> DispersionSpread<T>
{
  /// Every spread is finite and not negative, the truncation positive, and no
  /// factor can reach zero.
  pub fn is_valid(&self) -> bool
  {
    let zero = T::zero();
    let factors = [
      self.density, self.wind, self.thrust, self.specific_impulse,
      self.dry_mass, self.aerodynamic_force, self.crossflow_drag];
    let errors = [
      self.navigation_position, self.navigation_velocity,
      self.navigation_attitude, self.navigation_rate];
    self.truncation > zero && self.truncation.is_finite()
      && factors.iter()
        .all(|&x| x >= zero && x * self.truncation < T::one())
      && errors.iter().all(|&x| x >= zero && x.is_finite())
  }
}

/// The dispersions of flight number `trajectory` of the campaign `seed`: every
/// factor is one plus its spread times a standard normal number, held within
/// the truncation; every navigation error is its spread times one. The flight
/// has turbulence from its own channel if `with_turbulence`, and no engine
/// failure. Note, section 11.
///
/// The numbers are functions of seed and trajectory alone: flight 7 is the
/// same whether six flights were drawn before it or none.
pub fn sampled_dispersions<T: RealField>(
  spread: &DispersionSpread<T>,
  seed: u64,
  trajectory: u32,
  with_turbulence: bool) -> FlightDispersions<T>
{
  let stream =
    RandomStream { seed, trajectory, channel: DISPERSION_CHANNEL };
  let normal = |index: u32| -> T {
    let four: [T; 4] = stream.standard_normals(0, index / 4);
    four[(index % 4) as usize]
      .maximum(-spread.truncation)
      .minimum(spread.truncation)
  };
  let factor = |index: u32, deviation: T| T::one() + deviation * normal(index);
  let three = |first: u32, deviation: T| -> Vector3<T> {
    core::array::from_fn(|k| deviation * normal(first + k as u32))
  };
  FlightDispersions
  {
    density: factor(0, spread.density),
    wind: factor(1, spread.wind),
    thrust: factor(2, spread.thrust),
    specific_impulse: factor(3, spread.specific_impulse),
    dry_mass: factor(4, spread.dry_mass),
    aerodynamic_force: factor(5, spread.aerodynamic_force),
    crossflow_drag: factor(6, spread.crossflow_drag),
    navigation_errors: NavigationErrors
    {
      position: three(8, spread.navigation_position),
      velocity: three(11, spread.navigation_velocity),
      attitude: three(14, spread.navigation_attitude),
      angular_velocity: three(17, spread.navigation_rate),
    },
    turbulence: with_turbulence.then_some(
      RandomStream { seed, trajectory, channel: TURBULENCE_CHANNEL }),
    ..FlightDispersions::none()
  }
}

/// Whether a phase ended because the motion ran away: the state or the
/// navigation is no longer a number, or the equations of motion have no
/// solution. Such a flight has failed. It is neither a success nor missing.
pub fn ran_away(status: PhaseStatus) -> bool
{
  matches!(
    status,
    PhaseStatus::StateNotFinite | PhaseStatus::NavigationNotFinite
      | PhaseStatus::SingularMassMatrix)
}

/// Count, mean, deviation and range of one result over the flights of a
/// campaign. Zipfel Eq. (10.127), with the sums kept so that flights can be
/// added one by one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleStatistics<T>
{
  pub count: usize,
  sum: T,
  sum_of_squares: T,
  pub least: T,
  pub greatest: T,
}

impl<T: RealField> SampleStatistics<T>
{
  /// Before the first flight.
  pub fn new() -> Self
  {
    Self
    {
      count: 0,
      sum: T::zero(),
      sum_of_squares: T::zero(),
      least: T::zero(),
      greatest: T::zero(),
    }
  }

  /// Takes one value in.
  pub fn add(&mut self, value: T)
  {
    self.least = if self.count == 0 { value } else { self.least.minimum(value) };
    self.greatest =
      if self.count == 0 { value } else { self.greatest.maximum(value) };
    self.count += 1;
    self.sum = self.sum + value;
    self.sum_of_squares = self.sum_of_squares + value * value;
  }

  /// Zero before the first value.
  pub fn mean(&self) -> T
  {
    if self.count == 0
    {
      return T::zero();
    }
    self.sum / T::from_f64(self.count as f64)
  }

  /// With `n - 1` in the denominator; zero for fewer than two values.
  pub fn standard_deviation(&self) -> T
  {
    if self.count < 2
    {
      return T::zero();
    }
    let n = T::from_f64(self.count as f64);
    let mean = self.sum / n;
    ((self.sum_of_squares - n * mean * mean).maximum(T::zero())
      / (n - T::one())).square_root()
  }
}

impl<T: RealField> Default for SampleStatistics<T>
{
  fn default() -> Self { Self::new() }
}

/// How the flights of a campaign ended. Every flight is in exactly one count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CampaignTally
{
  /// Met the criterion that was stated before the campaign.
  pub succeeded: usize,
  /// Flew to its end and missed the criterion.
  pub missed: usize,
  /// Ran away, see [`ran_away`].
  pub ran_away: usize,
  /// Ended some other way: a time limit, a command that is not a number,
  /// settings that were refused.
  pub stopped: usize,
}

impl CampaignTally
{
  pub fn flown(&self) -> usize
  {
    self.succeeded + self.missed + self.ran_away + self.stopped
  }

  /// Flights that did not succeed, whatever the reason.
  pub fn failed(&self) -> usize
  {
    self.flown() - self.succeeded
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use cosmos_atmosphere::planet::{
    geodetic_position, gravitational_acceleration,
  };
  use cosmos_numerical::linear_algebra::fixed_size::{
    add, matrix_vector_product,
  };

  const DEGREE: f64 = core::f64::consts::PI / 180.0;

  fn site() -> GeodeticPosition<f64>
  {
    GeodeticPosition
    {
      latitude: 26.0 * DEGREE, longitude: -97.0 * DEGREE, altitude: 30.0,
    }
  }

  /// The vehicle stands along the vertical, its shield where it was told, and
  /// a little later it is where the ground has carried it.
  #[test]
  fn a_vehicle_on_the_ground_turns_with_the_planet()
  {
    let planet = Planet::<f64>::earth();
    let heading = 100.0 * DEGREE;
    let state: FlexibleState<f64, 2> =
      ground_state(&planet, &site(), 0.0, heading);
    let geodetic = geodetic_position(&planet, &state.position);
    assert!((geodetic.latitude - site().latitude).abs() < 1.0e-12);
    assert!((geodetic.altitude - 30.0).abs() < 1.0e-8);
    let [east, north, up] = east_north_up(&geodetic);
    let rotation = rotation_matrix(&state.quaternion);
    let nose = matrix_vector_product(&rotation, &[1.0, 0.0, 0.0]);
    let shield = matrix_vector_product(&rotation, &[0.0, 0.0, 1.0]);
    assert!(dot(&nose, &up) > 1.0 - 1.0e-14);
    let azimuth = dot(&shield, &east).atan2(dot(&shield, &north));
    assert!((azimuth - heading).abs() < 1.0e-12);

    // Position and attitude a minute later, against those of now carried on
    // with the velocity and the angular velocity of now.
    let step = 60.0;
    let later: FlexibleState<f64, 2> =
      ground_state(&planet, &site(), step, heading);
    let moved = add_scaled(&state.position, step, &state.velocity);
    // A chord against an arc: (Omega t)^2 / 2 of the distance from the axis.
    let sag = 0.5 * (planet.rotation_rate * step).powi(2) * 6.4e6;
    assert!(norm(&subtract(&later.position, &moved)) < 1.01 * sag);
    let spin = matrix_vector_product(&rotation, &state.angular_velocity);
    assert!(norm(&subtract(&spin, &[0.0, 0.0, planet.rotation_rate]))
      < 1.0e-18);
    let later_nose = matrix_vector_product(
      &rotation_matrix(&later.quaternion), &[1.0, 0.0, 0.0]);
    let turned = add_scaled(&nose, step, &cross(&spin, &nose));
    assert!(norm(&subtract(&later_nose, &turned)) < 1.0e-5);
  }

  /// An orbit with all six elements chosen: the elements come back, and so do
  /// apsides and period.
  #[test]
  fn elements_of_a_known_orbit_come_back()
  {
    let mu = Planet::<f64>::earth().gravitational_parameter;
    let (a, e, i, node, argument, nu) =
      (7.0e6, 0.03, 30.5 * DEGREE, 200.0 * DEGREE, 40.0 * DEGREE, 75.0 * DEGREE);
    let p = a * (1.0 - e * e);
    let radius = p / (1.0 + e * nu.cos());
    // Perifocal axes turned by the argument, the inclination and the node.
    let turn_z = |angle: f64, v: &Vector3<f64>| [
      angle.cos() * v[0] - angle.sin() * v[1],
      angle.sin() * v[0] + angle.cos() * v[1], v[2]];
    let turn_x = |angle: f64, v: &Vector3<f64>| [
      v[0], angle.cos() * v[1] - angle.sin() * v[2],
      angle.sin() * v[1] + angle.cos() * v[2]];
    let placed = |v: &Vector3<f64>|
      turn_z(node, &turn_x(i, &turn_z(argument, v)));
    let position = placed(&[radius * nu.cos(), radius * nu.sin(), 0.0]);
    let speed = (mu / p).sqrt();
    let velocity = placed(&[-speed * nu.sin(), speed * (e + nu.cos()), 0.0]);

    let found = orbital_elements(mu, &position, &velocity).unwrap();
    assert!((found.semi_major_axis / a - 1.0).abs() < 1.0e-14);
    assert!((found.eccentricity - e).abs() < 1.0e-14);
    assert!((found.inclination - i).abs() < 1.0e-14);
    assert!((found.right_ascension - node).abs() < 1.0e-13);
    assert!((found.argument_of_periapsis - argument).abs() < 1.0e-12);
    assert!((found.true_anomaly - nu).abs() < 1.0e-12);
    assert!((found.periapsis_radius / (a * (1.0 - e)) - 1.0).abs() < 1.0e-14);
    assert!((found.apoapsis_radius / (a * (1.0 + e)) - 1.0).abs() < 1.0e-14);
    // Kepler's equation, by the eccentric anomaly of the true one.
    let eccentric =
      2.0 * (((1.0 - e) / (1.0 + e)).sqrt() * (0.5 * nu).tan()).atan();
    assert!((found.mean_anomaly - (eccentric - e * eccentric.sin())).abs()
      < 1.0e-13);
    assert!((found.period - 2.0 * core::f64::consts::PI * (a * a * a / mu).sqrt())
      .abs() < 1.0e-9);
  }

  /// A circle, an orbit in the equator, and paths that are no ellipse.
  #[test]
  fn degenerate_orbits_have_elements_or_none()
  {
    let mu = 3.986004415e14_f64;
    let radius = 6.6e6_f64;
    let speed = (mu / radius).sqrt();
    let circle = orbital_elements(
      mu, &[radius, 0.0, 0.0], &[0.0, speed, 0.0]).unwrap();
    assert!(circle.eccentricity < 1.0e-15);
    assert_eq!(circle.argument_of_periapsis, 0.0);
    assert_eq!((circle.inclination, circle.right_ascension), (0.0, 0.0));
    assert!((circle.periapsis_radius / radius - 1.0).abs() < 1.0e-14);
    // Retrograde in the equator.
    let back = orbital_elements(
      mu, &[radius, 0.0, 0.0], &[0.0, -speed, 0.0]).unwrap();
    assert!((back.inclination - core::f64::consts::PI).abs() < 1.0e-15);
    // Escape, a fall along the radius, and numbers that are none.
    let fast = 1.5 * speed;
    assert!(orbital_elements(mu, &[radius, 0.0, 0.0], &[0.0, fast, 0.0])
      .is_none());
    assert!(orbital_elements(mu, &[radius, 0.0, 0.0], &[-100.0, 0.0, 0.0])
      .is_none());
    assert!(orbital_elements(mu, &[f64::NAN, 0.0, 0.0], &[0.0, speed, 0.0])
      .is_none());
    assert!(orbital_elements(0.0, &[radius, 0.0, 0.0], &[0.0, speed, 0.0])
      .is_none());
  }

  /// The energy is the integral of the force that `gravitational_acceleration`
  /// gives: along any short path its change is minus the work of gravity.
  #[test]
  fn the_energy_goes_with_the_gravity_of_the_planet()
  {
    let planet = Planet::<f64>::earth();
    let position = [4.0e6, -3.0e6, 4.5e6];
    let velocity = [3.0e3, 5.0e3, -2.0e3];
    let step = [30.0, -20.0, 50.0];
    let before = specific_orbital_energy(&planet, &position, &velocity);
    let after =
      specific_orbital_energy(&planet, &add(&position, &step), &velocity);
    let middle = add_scaled(&position, 0.5, &step);
    let work = dot(&gravitational_acceleration(&planet, &middle), &step);
    // The midpoint rule is exact to the third order of 60 m in 6700 km.
    assert!((after - before + work).abs() < 1.0e-9 * work.abs());
  }

  /// Wie's numbers: a circular orbit 400 km high and inclined by 51.6 degrees
  /// regresses by about five degrees a day.
  #[test]
  fn the_node_of_a_low_orbit_regresses_by_degrees_a_day()
  {
    let planet = Planet::<f64>::earth();
    let radius = planet.equatorial_radius + 4.0e5;
    let per_turn =
      node_regression_per_revolution(&planet, radius, 51.6 * DEGREE);
    let period = 2.0 * core::f64::consts::PI
      * (radius.powi(3) / planet.gravitational_parameter).sqrt();
    let per_day = per_turn * 86_400.0 / period / DEGREE;
    assert!((per_day + 5.0).abs() < 0.05, "{per_day}");
    // Polar orbits keep their node; retrograde ones advance.
    assert!(node_regression_per_revolution(&planet, radius, 90.0 * DEGREE)
      .abs() < 1.0e-18);
    assert!(node_regression_per_revolution(&planet, radius, 98.0 * DEGREE)
      > 0.0);
  }

  fn spread() -> DispersionSpread<f64>
  {
    DispersionSpread
    {
      density: 0.05, wind: 0.2, thrust: 0.01, specific_impulse: 0.003,
      dry_mass: 0.01, aerodynamic_force: 0.1, crossflow_drag: 0.2,
      navigation_position: 10.0, navigation_velocity: 0.1,
      navigation_attitude: 1.0e-3, navigation_rate: 1.0e-5,
      truncation: 3.0,
    }
  }

  /// A flight is a function of seed and number; flights differ; every draw is
  /// valid; the factors have the mean and the spread they were given.
  #[test]
  fn dispersions_are_reproducible_and_have_their_spread()
  {
    let spread = spread();
    assert!(spread.is_valid());
    let first = sampled_dispersions(&spread, 2026, 7, true);
    assert_eq!(first, sampled_dispersions(&spread, 2026, 7, true));
    assert_ne!(first.thrust, sampled_dispersions(&spread, 2026, 8, true).thrust);
    assert_ne!(first.thrust, sampled_dispersions(&spread, 2027, 7, true).thrust);
    assert_eq!(first.turbulence.unwrap().channel, TURBULENCE_CHANNEL);
    assert!(sampled_dispersions(&spread, 2026, 7, false).turbulence.is_none());
    assert!(first.engine_failures.iter().all(Option::is_none));

    let mut thrust = SampleStatistics::new();
    let mut density = SampleStatistics::new();
    let mut together = 0.0;
    let count = 4000;
    for trajectory in 0..count
    {
      let drawn = sampled_dispersions(&spread, 11, trajectory, false);
      assert!(drawn.is_valid(33));
      thrust.add(drawn.thrust);
      density.add(drawn.density);
      together += (drawn.thrust - 1.0) * (drawn.density - 1.0);
      assert!((drawn.density - 1.0).abs() <= 3.0 * spread.density + 1.0e-15);
    }
    // The mean of n draws is within four deviations of the mean, sigma /
    // sqrt(n); the deviation within four of its own, sigma / sqrt(2 n). A
    // truncation at three deviations takes 1.3 percent off the deviation.
    let n = f64::from(count);
    assert!((thrust.mean() - 1.0).abs() < 4.0 * spread.thrust / n.sqrt());
    assert!((thrust.standard_deviation() / spread.thrust - 0.987).abs()
      < 4.0 / (2.0 * n).sqrt());
    assert!((density.standard_deviation() / spread.density - 0.987).abs()
      < 4.0 / (2.0 * n).sqrt());
    // Two factors of one flight are independent.
    let correlation = together / n / (spread.thrust * spread.density);
    assert!(correlation.abs() < 4.0 / n.sqrt(), "{correlation}");
  }

  /// A spread that could make a factor zero or negative is refused.
  #[test]
  fn a_spread_that_could_reverse_a_factor_is_not_valid()
  {
    assert!(!DispersionSpread { thrust: 0.34, ..spread() }.is_valid());
    assert!(!DispersionSpread { density: -0.01, ..spread() }.is_valid());
    assert!(!DispersionSpread { truncation: 0.0, ..spread() }.is_valid());
    assert!(!DispersionSpread { navigation_rate: f64::NAN, ..spread() }
      .is_valid());
  }

  /// Mean and deviation of a list that can be done by hand, and the counts.
  #[test]
  fn statistics_and_tally_count_every_flight_once()
  {
    let mut statistics = SampleStatistics::<f64>::new();
    assert_eq!((statistics.mean(), statistics.standard_deviation()), (0.0, 0.0));
    for value in [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
    {
      statistics.add(value);
    }
    assert_eq!(statistics.count, 8);
    assert!((statistics.mean() - 5.0).abs() < 1.0e-15);
    // Sum of squares about the mean 32, over n - 1 = 7.
    assert!((statistics.standard_deviation() - (32.0_f64 / 7.0).sqrt()).abs()
      < 1.0e-14);
    assert_eq!((statistics.least, statistics.greatest), (2.0, 9.0));

    let tally =
      CampaignTally { succeeded: 17, missed: 1, ran_away: 2, stopped: 0 };
    assert_eq!((tally.flown(), tally.failed()), (20, 3));
    assert!(ran_away(PhaseStatus::StateNotFinite));
    assert!(ran_away(PhaseStatus::NavigationNotFinite));
    assert!(ran_away(PhaseStatus::SingularMassMatrix));
    assert!(!ran_away(PhaseStatus::Ended));
    assert!(!ran_away(PhaseStatus::TimeLimit));
  }
}
