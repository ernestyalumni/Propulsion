//! What the air is to a vehicle at one instant: the speed through the air, the
//! Mach, Reynolds and Knudsen numbers, and the angles at which the two meet.
//!
//! Derivation: `documents/derivations/WindAndFlightCondition.md`, section 6.
//! The air turns with the planet and moves over it with the wind. Everything
//! here is defined at zero airspeed.
//! C++ twin, host and device: `Atmosphere/FlightCondition.h`.

use crate::planet::{geodetic_position, surface_frame_velocity, Planet};
use crate::planetary_atmosphere::{AtmosphereState, PlanetaryAtmosphere};
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::fixed_size::{
  norm, rotation_matrix, subtract, transpose_vector_product, Quaternion,
  Vector3};

/// A vehicle's motion through the air, and that air.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlightCondition<T: RealField>
{
  /// Height above the ellipsoid, m.
  pub altitude: T,
  /// Velocity of the vehicle minus that of the air, inertial components, m/s.
  pub air_relative_velocity: Vector3<T>,
  /// m/s.
  pub airspeed: T,
  /// Pa.
  pub dynamic_pressure: T,
  pub mach: T,
  /// The air at that altitude.
  pub atmosphere: AtmosphereState<T>,
}

/// v - Omega x r - w, m/s: the velocity of a vehicle relative to the air, from
/// its inertial position in m and velocity in m/s and the wind in inertial
/// components, m/s. Zipfel Eqs. (8.3), (10.142).
pub fn air_relative_velocity<T: RealField>(
  planet: &Planet<T>,
  wind_inertial: &Vector3<T>,
  position: &Vector3<T>,
  velocity: &Vector3<T>) -> Vector3<T>
{
  let over_the_ground =
    subtract(velocity, &surface_frame_velocity(planet, position));
  subtract(&over_the_ground, wind_inertial)
}

/// The flight condition from the inertial position in m and velocity in m/s of
/// a vehicle and the whole wind there, gusts and turbulence included, in
/// inertial components, m/s.
///
/// On Mars the planet has to be `Planet::mars().with_level_flattening()`: the
/// air lies on level surfaces and the IAU ellipsoid is not one.
pub fn flight_condition<T: RealField>(
  planet: &Planet<T>,
  atmosphere: &PlanetaryAtmosphere<T>,
  wind_inertial: &Vector3<T>,
  position: &Vector3<T>,
  velocity: &Vector3<T>) -> FlightCondition<T>
{
  let altitude = geodetic_position(planet, position).altitude;
  flight_condition_at_altitude(
    planet, atmosphere, altitude, wind_inertial, position, velocity)
}

/// `flight_condition` for a caller that has already computed the altitude of
/// the position in m, for the wind there.
pub fn flight_condition_at_altitude<T: RealField>(
  planet: &Planet<T>,
  atmosphere: &PlanetaryAtmosphere<T>,
  altitude: T,
  wind_inertial: &Vector3<T>,
  position: &Vector3<T>,
  velocity: &Vector3<T>) -> FlightCondition<T>
{
  let air = atmosphere.state_at_altitude(altitude);
  let air_relative_velocity =
    air_relative_velocity(planet, wind_inertial, position, velocity);
  let airspeed = norm(&air_relative_velocity);
  FlightCondition {
    altitude,
    air_relative_velocity,
    airspeed,
    dynamic_pressure: T::from_f64(0.5) * air.density * airspeed * airspeed,
    mach: airspeed / air.speed_of_sound,
    atmosphere: air,
  }
}

impl<T: RealField> FlightCondition<T>
{
  /// Density times airspeed times a length in m over the viscosity.
  pub fn reynolds_number(&self, reference_length: T) -> T
  {
    self.atmosphere.density * self.airspeed * reference_length
      / self.atmosphere.dynamic_viscosity
  }

  /// Mean free path over a length in m. Infinite in a vacuum.
  pub fn knudsen_number(&self, reference_length: T) -> T
  {
    self.atmosphere.mean_free_path / reference_length
  }

  /// The velocity relative to the air in body components, m/s, for an attitude
  /// that takes body components to inertial ones.
  pub fn body_air_relative_velocity(
    &self,
    attitude: &Quaternion<T>) -> Vector3<T>
  {
    transpose_vector_product(
      &rotation_matrix(attitude), &self.air_relative_velocity)
  }
}

/// How a vehicle meets the air. Zero for both when it is at rest in the air.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AerodynamicAngles<T: RealField>
{
  /// alpha, rad, in [-pi, pi]. Positive puts the air on the windward side, the
  /// side of +z with the heat shield. Beyond pi / 2 the tail leads.
  pub angle_of_attack: T,
  /// beta, rad, in [-pi / 2, pi / 2]. Positive when the vehicle moves toward
  /// +y.
  pub sideslip: T,
}

/// The angles of the velocity (u, v, w) of a vehicle relative to the air, in
/// body components: x to the nose, z to the windward side.
///
/// alpha = atan2(w, u) and beta = asin(v / V), Zipfel Eqs. (3.20), (3.21), the
/// second as atan2(v, sqrt(u^2 + w^2)), which needs no airspeed.
pub fn aerodynamic_angles<T: RealField>(
  body_velocity: &Vector3<T>) -> AerodynamicAngles<T>
{
  let zero = T::zero();
  let [u, v, w] = *body_velocity;
  let in_symmetry_plane = (u * u + w * w).square_root();
  AerodynamicAngles {
    // atan2(0, -0) is pi.
    angle_of_attack:
      if in_symmetry_plane == zero { zero } else { w.arctangent_2(u) },
    sideslip:
      if in_symmetry_plane == zero && v == zero { zero }
      else { v.arctangent_2(in_symmetry_plane) },
  }
}

/// The velocity relative to the air in body components, m/s, that an airspeed
/// in m/s and two angles stand for: the inverse of `aerodynamic_angles`.
pub fn body_velocity<T: RealField>(
  airspeed: T,
  angles: &AerodynamicAngles<T>) -> Vector3<T>
{
  let in_symmetry_plane = airspeed * angles.sideslip.cosine();
  [
    in_symmetry_plane * angles.angle_of_attack.cosine(),
    airspeed * angles.sideslip.sine(),
    in_symmetry_plane * angles.angle_of_attack.sine(),
  ]
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::earth::us_standard_atmosphere_1976;
  use crate::planet::{
    east_north_up, position_from_geodetic, GeodeticPosition};
  use crate::wind::{
    kennedy_launch_wind, local_to_inertial, turbulence_normals,
    turbulence_velocity, DrydenState, EarthTurbulence, HorizontalWind,
    TurbulenceSeverity, WindPercentile};
  use core::f64::consts::PI;
  use cosmos_numerical::linear_algebra::fixed_size::{
    add, matrix_vector_product, quaternion_from_axis_angle, scale};
  use cosmos_numerical::random::RandomStream;

  const CALM: [f64; 3] = [0.0; 3];

  #[track_caller]
  fn assert_close(found: f64, expected: f64, tolerance: f64)
  {
    assert!((found - expected).abs() <= tolerance, "{found} not {expected}");
  }

  fn ground_position(
    planet: &Planet<f64>,
    latitude: f64,
    longitude: f64) -> [f64; 3]
  {
    position_from_geodetic(
      planet, &GeodeticPosition { latitude, longitude, altitude: 0.0 })
  }

  #[test]
  fn a_vehicle_at_rest_on_the_ground_has_no_airspeed()
  {
    let earth = Planet::<f64>::earth();
    let mars = Planet::<f64>::mars().with_level_flattening();
    let air = us_standard_atmosphere_1976();
    for planet in [earth, mars]
    {
      for (latitude, longitude) in
        [(0.0, 0.0), (0.0, 2.0), (0.5, -1.4), (-1.2, 3.0), (0.5 * PI, 0.0)]
      {
        let position = ground_position(&planet, latitude, longitude);
        let velocity = surface_frame_velocity(&planet, &position);
        let condition =
          flight_condition(&planet, &air, &CALM, &position, &velocity);
        assert_eq!(condition.air_relative_velocity, CALM);
        assert_eq!(condition.airspeed, 0.0);
        assert_eq!(condition.dynamic_pressure, 0.0);
        assert_eq!(condition.mach, 0.0);
        assert_eq!(condition.reynolds_number(9.0), 0.0);
        assert_close(condition.altitude, 0.0, 1.0e-8);
        assert_close(condition.atmosphere.pressure, 101_325.0, 1.0e-3);
      }
    }
  }

  #[test]
  fn at_rest_in_a_wind_the_airspeed_is_the_wind()
  {
    let planet = Planet::<f64>::earth();
    let air = us_standard_atmosphere_1976();
    let place = GeodeticPosition {
      latitude: 0.45, longitude: -1.4, altitude: 100.0 };
    let position = position_from_geodetic(&planet, &place);
    let west_wind = HorizontalWind { speed: 20.0, direction: 1.5 * PI };
    let wind = local_to_inertial(&place, &west_wind.velocity());
    let condition = flight_condition(&planet, &air, &wind, &position,
      &surface_frame_velocity(&planet, &position));
    assert_close(condition.airspeed, 20.0, 1.0e-13);
    assert_close(condition.dynamic_pressure,
      200.0 * condition.atmosphere.density, 1.0e-10);
    // Air that goes east makes the vehicle go west through it.
    let local = matrix_vector_product(
      &east_north_up(&place), &condition.air_relative_velocity);
    for (found, expected) in local.iter().zip([-20.0, 0.0, 0.0])
    {
      assert_close(*found, expected, 1.0e-12);
    }
  }

  #[test]
  fn at_rest_among_the_stars_a_vehicle_meets_the_turning_air()
  {
    // Omega times the equatorial radius: 465.1 m/s.
    let planet = Planet::<f64>::earth();
    let condition = flight_condition(&planet, &us_standard_atmosphere_1976(),
      &CALM, &[6_378_137.0, 0.0, 0.0], &[0.0; 3]);
    assert_close(condition.airspeed, 465.1011, 1.0e-4);
    assert_close(condition.air_relative_velocity[1], -condition.airspeed, 0.0);
  }

  #[test]
  fn a_turn_about_the_spin_axis_changes_no_scalar()
  {
    let planet = Planet::<f64>::earth();
    let air = us_standard_atmosphere_1976();
    let position = [4.1e6, -2.3e6, 4.4e6];
    let velocity = [900.0, 2100.0, -450.0];
    let wind = [12.0, 30.0, -7.0];
    let reference =
      flight_condition(&planet, &air, &wind, &position, &velocity);
    for angle in [0.3, 2.0, -1.1]
    {
      let turn = rotation_matrix(
        &quaternion_from_axis_angle(&[0.0, 0.0, 1.0], angle));
      let turned = |v: &[f64; 3]| matrix_vector_product(&turn, v);
      let condition = flight_condition(&planet, &air, &turned(&wind),
        &turned(&position), &turned(&velocity));
      assert_close(condition.altitude, reference.altitude, 1.0e-8);
      assert_close(condition.airspeed, reference.airspeed, 1.0e-11);
      assert_close(condition.mach, reference.mach, 1.0e-13);
      assert_close(condition.dynamic_pressure / reference.dynamic_pressure,
        1.0, 1.0e-11);
      let expected = turned(&reference.air_relative_velocity);
      for (a, b) in condition.air_relative_velocity.iter().zip(expected)
      {
        assert_close(*a, b, 1.0e-11);
      }
    }
  }

  #[test]
  fn the_numbers_of_the_flow_are_their_definitions()
  {
    // U.S. Standard Atmosphere, 1976, at sea level and at 80 km: density from
    // Table I, kg/m^3; speed of sound and viscosity from Table III, m/s and
    // Pa s; mean free path from Table II, m. Their last digit is worth 3e-5.
    let planet = Planet::<f64>::earth();
    let air = us_standard_atmosphere_1976();
    let diameter = 9.0;
    for (altitude, density, sound, viscosity, path) in [
      (0.0, 1.2250, 340.294, 1.7894e-5, 6.6332e-8),
      (80_000.0, 1.8458e-5, 282.54, 1.3208e-5, 4.4022e-3)]
    {
      let speed = 2.0 * sound;
      let position = [6_378_137.0 + altitude, 0.0, 0.0];
      let velocity = add(
        &surface_frame_velocity(&planet, &position), &[speed, 0.0, 0.0]);
      let condition =
        flight_condition(&planet, &air, &CALM, &position, &velocity);
      for (found, expected) in [
        (condition.mach, 2.0),
        (condition.dynamic_pressure, 0.5 * density * speed * speed),
        (condition.reynolds_number(diameter),
          density * speed * diameter / viscosity),
        (condition.knudsen_number(diameter), path / diameter)]
      {
        assert_close(found / expected, 1.0, 1.0e-4);
      }
    }
  }

  #[test]
  fn knudsen_mach_and_reynolds_numbers_agree()
  {
    // Hard spheres have mu = (5 pi / 32) rho c lambda (Chapman and Enskog) with
    // c = sqrt(8 / (pi gamma)) a their mean speed, so
    // Kn = (16 / 5) sqrt(gamma / (2 pi)) M / Re. Air is softer: its mean free
    // path here is up to a fifth longer than its viscosity asks for.
    let planet = Planet::<f64>::earth();
    let air = us_standard_atmosphere_1976();
    for altitude in [0.0, 20_000.0, 50_000.0, 80_000.0]
    {
      let position = [6_378_137.0 + altitude, 0.0, 0.0];
      let condition =
        flight_condition(&planet, &air, &CALM, &position, &[1.0e3, 0.0, 0.0]);
      let gamma = condition.atmosphere.heat_capacity_ratio;
      let of_hard_spheres = 3.2 * (gamma / (2.0 * PI)).sqrt()
        * condition.mach / condition.reynolds_number(2.0);
      let ratio = condition.knudsen_number(2.0) / of_hard_spheres;
      assert!(ratio > 1.0 && ratio < 1.2, "{altitude} {ratio}");
    }
  }

  #[test]
  fn a_vacuum_has_no_dynamic_pressure()
  {
    let planet = Planet::<f64>::earth();
    let vacuum =
      us_standard_atmosphere_1976().with_density_multiplier(0.0).unwrap();
    let condition = flight_condition(
      &planet, &vacuum, &CALM, &[6.6e6, 0.0, 0.0], &[0.0, 7.7e3, 0.0]);
    assert_eq!(condition.dynamic_pressure, 0.0);
    assert_eq!(condition.reynolds_number(9.0), 0.0);
    assert_eq!(condition.knudsen_number(9.0), f64::INFINITY);
    assert!(condition.mach.is_finite());
  }

  #[test]
  fn the_altitude_of_the_caller_is_used()
  {
    let planet = Planet::<f64>::earth();
    let air = us_standard_atmosphere_1976();
    let position = [3.0e6, 4.0e6, 4.1e6];
    let velocity = [100.0, -50.0, 20.0];
    let altitude = geodetic_position(&planet, &position).altitude;
    let whole = flight_condition(&planet, &air, &CALM, &position, &velocity);
    let given = flight_condition_at_altitude(
      &planet, &air, altitude, &CALM, &position, &velocity);
    assert_eq!(whole, given);
    assert_eq!(whole.altitude, altitude);
  }

  #[test]
  fn angles_and_velocity_are_inverse_over_the_whole_sphere()
  {
    for i in -17..=18
    {
      for j in -8..=8
      {
        let angles = AerodynamicAngles {
          angle_of_attack: PI / 18.0 * f64::from(i),
          sideslip: PI / 18.0 * f64::from(j),
        };
        let velocity = body_velocity(123.0, &angles);
        assert_close(norm(&velocity), 123.0, 1.0e-12);
        let found = aerodynamic_angles(&velocity);
        assert_close(found.angle_of_attack, angles.angle_of_attack, 1.0e-14);
        assert_close(found.sideslip, angles.sideslip, 1.0e-14);
        assert_close(found.sideslip, (velocity[1] / 123.0).asin(), 1.0e-14);
        let back = body_velocity(123.0, &found);
        for axis in 0..3
        {
          assert_close(back[axis], velocity[axis], 1.0e-12);
        }
      }
    }
  }

  #[test]
  fn the_angles_have_the_signs_of_the_contract()
  {
    let degrees = |v: [f64; 3]|
    {
      let angles = aerodynamic_angles(&v);
      (angles.angle_of_attack * 180.0 / PI, angles.sideslip * 180.0 / PI)
    };
    let half = 0.5_f64.sqrt();
    for (velocity, alpha, beta) in [
      // Nose first, belly first, tail first, back first.
      ([1.0, 0.0, 0.0], 0.0, 0.0),
      ([0.0, 0.0, 1.0], 90.0, 0.0),
      ([-1.0, 0.0, 0.0], 180.0, 0.0),
      ([0.0, 0.0, -1.0], -90.0, 0.0),
      // Sideways: nothing in the plane of symmetry.
      ([0.0, 1.0, 0.0], 0.0, 90.0),
      ([0.0, -1.0, 0.0], 0.0, -90.0),
      ([half, 1.0, half], 45.0, 45.0),
    ]
    {
      let (a, b) = degrees(velocity);
      assert_close(a, alpha, 1.0e-13);
      assert_close(b, beta, 1.0e-13);
    }
  }

  #[test]
  fn at_zero_airspeed_the_angles_are_zero()
  {
    for i in 0..8
    {
      let zero = |bit: i32| if i & bit == 0 { 0.0_f64 } else { -0.0 };
      let velocity = [zero(1), zero(2), zero(4)];
      let angles = aerodynamic_angles(&velocity);
      assert_eq!((angles.angle_of_attack, angles.sideslip), (0.0, 0.0));
      let sideways = aerodynamic_angles(&[zero(1), 3.0, zero(4)]);
      assert_eq!(sideways.angle_of_attack, 0.0);
      assert_close(sideways.sideslip, 0.5 * PI, 1.0e-15);
    }
    let lost = aerodynamic_angles(&[f64::NAN, 0.0, 1.0]);
    assert!(lost.angle_of_attack.is_nan() && lost.sideslip.is_nan());
  }

  #[test]
  fn the_sideslip_keeps_its_digits_near_a_right_angle()
  {
    // u = 1e-9 beside v = 1: asin(v / V) would round to 90 degrees. Numbers
    // there are 2.2e-16 apart.
    let angles = aerodynamic_angles(&[1.0e-9_f64, 1.0, 0.0]);
    assert_close(0.5 * PI - angles.sideslip, 1.0e-9, 2.3e-16);
  }

  #[test]
  fn body_components_follow_the_attitude()
  {
    // Nose up, belly to the east: x is up, z is east. Falling straight down is
    // tail first; an east wind blows on the belly.
    let planet = Planet::<f64>::earth();
    let position = [6_378_137.0 + 5.0e3, 0.0, 0.0];
    // At zero latitude and longitude up is x, east y. The turn about the nose
    // that takes z to y is by -90 degrees.
    let attitude = quaternion_from_axis_angle(&[1.0, 0.0, 0.0], -0.5 * PI);
    let ground = surface_frame_velocity(&planet, &position);
    let air = us_standard_atmosphere_1976();
    let angles = |velocity: [f64; 3], wind: [f64; 3]|
      aerodynamic_angles(&flight_condition(&planet, &air, &wind, &position,
        &add(&ground, &velocity)).body_air_relative_velocity(&attitude));
    let falling = angles([-80.0, 0.0, 0.0], CALM);
    assert_close(falling.angle_of_attack.abs(), PI, 1.0e-13);
    let windward = angles([0.0; 3], [0.0, -10.0, 0.0]);
    assert_close(windward.angle_of_attack, 0.5 * PI, 1.0e-13);
    // North is z, on the side of -y of the body.
    let north = angles([0.0, 0.0, 5.0], CALM);
    assert_close(north.sideslip, -0.5 * PI, 1.0e-13);
  }

  #[test]
  fn a_climb_through_wind_and_turbulence_meets_them_as_they_are()
  {
    // The parts together: mean wind and turbulence in local axes, turned into
    // inertial ones. A vehicle that climbs at C through a wind of W has the
    // square of its airspeed at C^2 + W^2 + the sum of the variances on the
    // average. To first order in the turbulence u it scatters by 2 V times the
    // part of u along the path, whose variance is the sum of n_i^2 sigma_i^2.
    let planet = Planet::<f64>::earth();
    let air = us_standard_atmosphere_1976();
    let ground = -29.0;
    let profile = kennedy_launch_wind(
      WindPercentile::NinetyFive, 1.5 * PI, ground).unwrap();
    let turbulence =
      EarthTurbulence::new(TurbulenceSeverity::Severe, 1.0).unwrap();
    let place = GeodeticPosition {
      latitude: 0.499, longitude: -1.406, altitude: 11_000.0 };
    let position = position_from_geodetic(&planet, &place);
    let axes = east_north_up(&place);
    let climb = 500.0;
    let velocity = add(&surface_frame_velocity(&planet, &position),
      &scale(&axes[2], climb));
    let mean = profile.wind_at(place.altitude);
    let parameters = turbulence.parameters_at(place.altitude - ground);
    let relative = matrix_vector_product(&axes, &air_relative_velocity(
      &planet, &local_to_inertial(&place, &mean.velocity()), &position,
      &velocity));
    let flights = 5_000_u32;
    let squares: Vec<f64> = (0..flights).map(|trajectory|
    {
      let stream = RandomStream { seed: 7, trajectory, channel: 0 };
      let state = DrydenState::stationary(&turbulence_normals(&stream, 0));
      let gusts = turbulence_velocity(&mean, &parameters, &state, &relative);
      let wind = local_to_inertial(&place, &add(&mean.velocity(), &gusts));
      flight_condition(&planet, &air, &wind, &position, &velocity)
        .airspeed.powi(2)
    }).collect();
    let n = f64::from(flights);
    let average = squares.iter().sum::<f64>() / n;
    let deviation = (squares.iter()
      .map(|x| (x - average).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    let variances: f64 =
      parameters.standard_deviations.iter().map(|x| x * x).sum();
    // The 95th percentile at 11 km is 73 m/s.
    let expected = climb * climb + 73.0 * 73.0 + variances;
    assert_close(average, expected, 4.0 * deviation / n.sqrt());
    let [horizontal, _, vertical] = parameters.standard_deviations;
    let still_air_speed = (climb * climb + 73.0 * 73.0).sqrt();
    let along_path = ((climb * vertical).powi(2)
      + (73.0 * horizontal).powi(2)).sqrt() / still_air_speed;
    assert_close(deviation / (2.0 * still_air_speed * along_path), 1.0,
      4.0 / (2.0 * n).sqrt());
  }

  #[test]
  fn single_precision_gives_the_same_condition()
  {
    let double = Planet::<f64>::earth();
    let single = Planet::<f32>::earth();
    let position = [4.1e6, -2.3e6, 4.35e6];
    let velocity = [900.0, 2100.0, -450.0];
    let wind = [12.0, 30.0, -7.0];
    let narrow = |v: [f64; 3]| v.map(|x| x as f32);
    let x = flight_condition(
      &double, &us_standard_atmosphere_1976(), &wind, &position, &velocity);
    let y = flight_condition(&single, &us_standard_atmosphere_1976(),
      &narrow(wind), &narrow(position), &narrow(velocity));
    // A position in single precision is good to about half a metre.
    assert_close(f64::from(y.altitude), x.altitude, 3.0);
    assert_close(f64::from(y.airspeed), x.airspeed, 1.0e-3);
    assert_close(f64::from(y.mach) / x.mach, 1.0, 1.0e-4);
    assert_close(
      f64::from(y.dynamic_pressure) / x.dynamic_pressure, 1.0, 1.0e-3);
  }
}
