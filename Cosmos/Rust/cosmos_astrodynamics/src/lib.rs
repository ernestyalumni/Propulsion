//! Satellite models shared with the C++ astrodynamics headers.
//! Positions are in the caller's length unit. Angles are radians.

pub mod covariance;
pub mod ephemeris;
pub mod estimation;
pub mod force;
pub mod frames;
pub mod geopotential;
pub mod iod;
pub mod numerics;
pub mod propagation;
pub mod relative;
pub mod sgp4;

use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vector3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vector3 {
    pub fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    pub fn zero() -> Self {
        Self::new(0.0, 0.0, 0.0)
    }

    pub fn norm(self) -> f64 {
        (self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }

    pub fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    pub fn cross(self, other: Self) -> Self {
        Self::new(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )
    }

    pub fn scale(self, factor: f64) -> Self {
        Self::new(self.x * factor, self.y * factor, self.z * factor)
    }

    pub fn add(self, other: Self) -> Self {
        Self::new(self.x + other.x, self.y + other.y, self.z + other.z)
    }

    pub fn sub(self, other: Self) -> Self {
        Self::new(self.x - other.x, self.y - other.y, self.z - other.z)
    }
}

pub const EARTH_ROTATION_RATE_IERS: f64 = 7.292115146706979e-5;
pub const EARTH_ROTATION_RATE_IAU_1980: f64 = 7.2921158553e-5;
pub const TERRESTRIAL_MINUS_ATOMIC_SECONDS: f64 = 32.184;

pub fn tdb_minus_tt_seconds(mean_anomaly: f64) -> f64 {
    0.001658 * mean_anomaly.sin() + 0.00001385 * (2.0 * mean_anomaly).sin()
}

pub fn greenwich_mean_sidereal_time(julian_centuries_ut1: f64) -> f64 {
    let t = julian_centuries_ut1;
    let seconds = 67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * t
        + 0.093104 * t * t
        - 6.2e-6 * t * t * t;
    let mut wrapped = seconds.rem_euclid(86400.0);
    if wrapped < 0.0 {
        wrapped += 86400.0;
    }
    wrapped / 86400.0 * 2.0 * PI
}

pub fn third_body_acceleration(
    position: Vector3,
    body_position: Vector3,
    gravitational_parameter: f64,
) -> Result<Vector3, &'static str> {
    if !(gravitational_parameter > 0.0) {
        return Err("third body gravitational parameter");
    }
    let separation = body_position.sub(position);
    let separation_norm = separation.norm();
    let body_norm = body_position.norm();
    if !(separation_norm > 0.0) || !(body_norm > 0.0) {
        return Err("third body position is singular");
    }
    let separation_cube = separation_norm * separation_norm * separation_norm;
    let body_cube = body_norm * body_norm * body_norm;
    Ok(separation
        .scale(gravitational_parameter / separation_cube)
        .sub(body_position.scale(gravitational_parameter / body_cube)))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HohmannBurn {
    pub departure_delta_v: f64,
    pub arrival_delta_v: f64,
    pub time_of_flight: f64,
}

pub fn hohmann_transfer(
    gravitational_parameter: f64,
    inner_radius: f64,
    outer_radius: f64,
) -> Result<HohmannBurn, &'static str> {
    if !(gravitational_parameter > 0.0) || !(inner_radius > 0.0) || !(outer_radius > 0.0) {
        return Err("Hohmann radii and mu must be positive");
    }
    let inner_speed = (gravitational_parameter / inner_radius).sqrt();
    let outer_speed = (gravitational_parameter / outer_radius).sqrt();
    let sum = inner_radius + outer_radius;
    Ok(HohmannBurn {
        departure_delta_v: inner_speed * ((2.0 * outer_radius / sum).sqrt() - 1.0),
        arrival_delta_v: outer_speed * (1.0 - (2.0 * inner_radius / sum).sqrt()),
        time_of_flight: PI * (sum * sum * sum / (8.0 * gravitational_parameter)).sqrt(),
    })
}

#[derive(Clone, Copy, Debug)]
pub struct ClassicalElements {
    pub semimajor_axis: f64,
    pub eccentricity: f64,
    pub inclination: f64,
    pub right_ascension: f64,
    pub argument_of_periapsis: f64,
    pub mean_anomaly: f64,
    pub gravitational_parameter: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct EquinoctialElements {
    pub a_f: f64,
    pub a_g: f64,
    pub mean_longitude: f64,
    pub mean_motion: f64,
    pub chi: f64,
    pub psi: f64,
    pub direct_factor: i32,
    pub gravitational_parameter: f64,
}

pub fn direct_factor_for(inclination: f64) -> i32 {
    if inclination <= PI / 2.0 { 1 } else { -1 }
}

pub fn equinoctial_from_classical(orbit: ClassicalElements) -> Result<EquinoctialElements, &'static str> {
    if !(orbit.gravitational_parameter > 0.0)
        || !(orbit.semimajor_axis > 0.0)
        || !(orbit.eccentricity >= 0.0)
        || !(orbit.eccentricity < 1.0)
    {
        return Err("equinoctial elements need an ellipse");
    }
    let direct = direct_factor_for(orbit.inclination);
    let tangent = (0.5 * orbit.inclination).tan();
    if !(tangent > 0.0) && direct < 0 {
        return Err("retrograde equinoctial angle is singular");
    }
    let latitude_factor = if direct > 0 { tangent } else { 1.0 / tangent };
    let periapsis_node = orbit.argument_of_periapsis + (direct as f64) * orbit.right_ascension;
    let a3 = orbit.semimajor_axis.powi(3);
    Ok(EquinoctialElements {
        a_f: orbit.eccentricity * periapsis_node.cos(),
        a_g: orbit.eccentricity * periapsis_node.sin(),
        mean_longitude: periapsis_node + orbit.mean_anomaly,
        mean_motion: (orbit.gravitational_parameter / a3).sqrt(),
        chi: latitude_factor * orbit.right_ascension.sin(),
        psi: latitude_factor * orbit.right_ascension.cos(),
        direct_factor: direct,
        gravitational_parameter: orbit.gravitational_parameter,
    })
}

pub fn classical_from_equinoctial(elements: EquinoctialElements) -> Result<ClassicalElements, &'static str> {
    if !(elements.gravitational_parameter > 0.0)
        || !(elements.mean_motion > 0.0)
        || (elements.direct_factor != 1 && elements.direct_factor != -1)
    {
        return Err("equinoctial state is not an ellipse");
    }
    let direct = elements.direct_factor as f64;
    let semimajor = (elements.gravitational_parameter / elements.mean_motion.powi(2)).cbrt();
    let eccentricity = (elements.a_f * elements.a_f + elements.a_g * elements.a_g).sqrt();
    let node_magnitude = (elements.chi * elements.chi + elements.psi * elements.psi).sqrt();
    let inclination = PI * (1.0 - direct) * 0.5 + 2.0 * direct * node_magnitude.atan();
    let right_ascension = elements.chi.atan2(elements.psi);
    let argument = elements.a_g.atan2(elements.a_f) - direct * right_ascension;
    let mean_anomaly = elements.mean_longitude - direct * right_ascension - argument;
    Ok(ClassicalElements {
        semimajor_axis: semimajor,
        eccentricity,
        inclination,
        right_ascension,
        argument_of_periapsis: argument,
        mean_anomaly,
        gravitational_parameter: elements.gravitational_parameter,
    })
}

pub fn atmosphere_relative_velocity(
    position: Vector3,
    velocity: Vector3,
    angular_velocity: Vector3,
) -> Vector3 {
    velocity.sub(angular_velocity.cross(position))
}

pub fn exponential_density(
    altitude: f64,
    base_altitude: f64,
    base_density: f64,
    scale_height: f64,
) -> Result<f64, &'static str> {
    if !(base_density >= 0.0) || !(scale_height > 0.0) {
        return Err("exponential atmosphere");
    }
    Ok(base_density * (-(altitude - base_altitude) / scale_height).exp())
}

pub fn harris_priester_density(
    night_density: f64,
    day_density: f64,
    cos_bulge: f64,
    cosine_exponent: i32,
) -> Result<f64, &'static str> {
    if !(night_density >= 0.0) || !(day_density >= 0.0) || cosine_exponent < 0 {
        return Err("Harris-Priester density");
    }
    let cos_half_squared = 0.5 * (1.0 + cos_bulge);
    if !(cos_half_squared > 0.0) {
        return Ok(night_density);
    }
    let cos_half = cos_half_squared.sqrt();
    let weight = cos_half_squared * cos_half.powi(cosine_exponent - 2);
    Ok(night_density + (day_density - night_density) * weight)
}

pub fn solar_radiation_acceleration(
    sun_direction: Vector3,
    pressure: f64,
    reflectivity: f64,
    area: f64,
    mass: f64,
) -> Result<Vector3, &'static str> {
    if !(mass > 0.0) || !(pressure >= 0.0) {
        return Err("solar radiation pressure");
    }
    let distance = sun_direction.norm();
    if !(distance > 0.0) {
        return Err("solar direction is singular");
    }
    let magnitude = pressure * reflectivity * area / mass;
    Ok(sun_direction.scale(-magnitude / distance))
}

pub fn inverse_square_pressure(
    pressure_at_reference: f64,
    reference_distance: f64,
    sun_distance: f64,
    lighting_fraction: f64,
) -> Result<f64, &'static str> {
    if !(reference_distance > 0.0) || !(sun_distance > 0.0) {
        return Err("solar distance");
    }
    let ratio = reference_distance / sun_distance;
    Ok(pressure_at_reference * ratio * ratio * lighting_fraction)
}

pub fn solar_lighting_fraction(
    separation: f64,
    earth_radius: f64,
    sun_radius: f64,
) -> Result<f64, &'static str> {
    if !(earth_radius >= 0.0) || !(sun_radius > 0.0) || !(separation >= 0.0) {
        return Err("eclipse angles");
    }
    if separation - earth_radius + sun_radius <= 0.0 {
        return Ok(0.0);
    }
    if !(separation - earth_radius - sun_radius < 0.0) {
        return Ok(1.0);
    }
    let separation_squared = separation * separation;
    let earth_squared = earth_radius * earth_radius;
    let sun_squared = sun_radius * sun_radius;
    let inverse_twice = 1.0 / (2.0 * separation);
    let sun_to_chord = (separation_squared + sun_squared - earth_squared) * inverse_twice;
    let earth_to_chord = (separation_squared + earth_squared - sun_squared) * inverse_twice;
    let sun_segment = sun_squared * (sun_to_chord / sun_radius).acos()
        - sun_to_chord * (sun_squared - sun_to_chord * sun_to_chord).sqrt();
    let earth_segment = earth_squared * (earth_to_chord / earth_radius).acos()
        - earth_to_chord * (earth_squared - earth_to_chord * earth_to_chord).sqrt();
    let covered = (sun_segment + earth_segment) / (PI * sun_squared);
    Ok(1.0 - covered)
}

pub fn gibbs_velocity(
    first: Vector3,
    middle: Vector3,
    third: Vector3,
    gravitational_parameter: f64,
) -> Result<Vector3, &'static str> {
    if !(gravitational_parameter > 0.0) {
        return Err("Gibbs gravitational parameter");
    }
    let first_norm = first.norm();
    let middle_norm = middle.norm();
    let third_norm = third.norm();
    if !(first_norm > 0.0) || !(middle_norm > 0.0) || !(third_norm > 0.0) {
        return Err("Gibbs position is singular");
    }
    let triple = first
        .scale(1.0 / first_norm)
        .dot(middle.scale(1.0 / middle_norm).cross(third.scale(1.0 / third_norm)));
    let clamped = triple.clamp(-1.0, 1.0);
    let out_of_plane = (PI / 2.0 - clamped.acos()).abs();
    if out_of_plane > 5.0 * PI / 180.0 {
        return Err("Gibbs positions are not coplanar");
    }
    let d_vector = first
        .cross(middle)
        .add(middle.cross(third))
        .add(third.cross(first));
    let n_vector = middle
        .cross(third)
        .scale(first_norm)
        .add(third.cross(first).scale(middle_norm))
        .add(first.cross(middle).scale(third_norm));
    let s_vector = first
        .scale(middle_norm - third_norm)
        .add(middle.scale(third_norm - first_norm))
        .add(third.scale(first_norm - middle_norm));
    let scale = (gravitational_parameter / (n_vector.norm() * d_vector.norm())).sqrt();
    Ok(d_vector
        .cross(middle)
        .scale(scale / middle_norm)
        .add(s_vector.scale(scale)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wrap_signed_pi(angle: f64) -> f64 {
        let turn = 2.0 * PI;
        let mut wrapped = (angle + PI).rem_euclid(turn);
        if wrapped < 0.0 {
            wrapped += turn;
        }
        wrapped - PI
    }

    #[test]
    fn third_body_vanishes_at_the_central_body() {
        let acceleration = third_body_acceleration(Vector3::zero(), Vector3::new(4.0, 0.0, 0.0), 8.0).unwrap();
        assert!(acceleration.norm() < 1e-15);
    }

    #[test]
    fn third_body_matches_the_point_mass_difference() {
        let acceleration = third_body_acceleration(
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(4.0, 0.0, 0.0),
            1.0,
        )
        .unwrap();
        assert!((acceleration.x - 7.0 / 144.0).abs() < 1e-15);
        assert!(acceleration.y.abs() < 1e-15);
    }

    #[test]
    fn third_body_rejects_a_coincidence() {
        let position = Vector3::new(1.0, 2.0, 3.0);
        assert!(third_body_acceleration(position, position, 1.0).is_err());
    }

    #[test]
    fn hohmann_between_unit_radii() {
        let burn = hohmann_transfer(1.0, 1.0, 4.0).unwrap();
        assert!((burn.departure_delta_v - 0.2649110640673518).abs() < 1e-15);
        assert!((burn.arrival_delta_v - 0.18377223398316206).abs() < 1e-15);
        assert!((burn.time_of_flight - 12.418235332245125).abs() < 1e-12);
    }

    #[test]
    fn hohmann_to_the_same_radius_is_a_coast() {
        let burn = hohmann_transfer(1.0, 2.0, 2.0).unwrap();
        assert!(burn.departure_delta_v.abs() < 1e-15);
        assert!(burn.arrival_delta_v.abs() < 1e-15);
        assert!((burn.time_of_flight - PI * 8.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn equinoctial_round_trip() {
        let classical = ClassicalElements {
            semimajor_axis: 7000.0e3,
            eccentricity: 0.1,
            inclination: 0.3,
            right_ascension: 0.4,
            argument_of_periapsis: 0.5,
            mean_anomaly: 0.6,
            gravitational_parameter: 3.986004415e14,
        };
        let equinoctial = equinoctial_from_classical(classical).unwrap();
        assert_eq!(equinoctial.direct_factor, 1);
        let recovered = classical_from_equinoctial(equinoctial).unwrap();
        assert!((recovered.semimajor_axis - classical.semimajor_axis).abs() < 1e-6);
        assert!((recovered.eccentricity - 0.1).abs() < 1e-15);
        assert!((recovered.inclination - 0.3).abs() < 1e-15);
        assert!((wrap_signed_pi(recovered.right_ascension) - 0.4).abs() < 1e-12);
        assert!((wrap_signed_pi(recovered.argument_of_periapsis) - 0.5).abs() < 1e-12);
        assert!((wrap_signed_pi(recovered.mean_anomaly) - 0.6).abs() < 1e-12);
    }

    #[test]
    fn retrograde_equinoctial_round_trip() {
        let classical = ClassicalElements {
            semimajor_axis: 8000.0e3,
            eccentricity: 0.2,
            inclination: 2.5,
            right_ascension: -0.7,
            argument_of_periapsis: 1.1,
            mean_anomaly: -0.4,
            gravitational_parameter: 3.986004415e14,
        };
        let equinoctial = equinoctial_from_classical(classical).unwrap();
        assert_eq!(equinoctial.direct_factor, -1);
        let recovered = classical_from_equinoctial(equinoctial).unwrap();
        assert!((recovered.inclination - 2.5).abs() < 1e-12);
        assert!((wrap_signed_pi(recovered.right_ascension) + 0.7).abs() < 1e-12);
        assert!((wrap_signed_pi(recovered.argument_of_periapsis) - 1.1).abs() < 1e-12);
        assert!((wrap_signed_pi(recovered.mean_anomaly) + 0.4).abs() < 1e-12);
    }

    #[test]
    fn equinoctial_rejects_a_parabola() {
        let classical = ClassicalElements {
            semimajor_axis: 7000.0e3,
            eccentricity: 1.0,
            inclination: 0.2,
            right_ascension: 0.0,
            argument_of_periapsis: 0.0,
            mean_anomaly: 0.0,
            gravitational_parameter: 1.0,
        };
        assert!(equinoctial_from_classical(classical).is_err());
    }

    #[test]
    fn terrestrial_time_offset_and_sidereal_cubic_sign() {
        assert_eq!(TERRESTRIAL_MINUS_ATOMIC_SECONDS, 32.184);
        assert!(tdb_minus_tt_seconds(0.0).abs() < 1e-15);
        assert!((tdb_minus_tt_seconds(PI / 2.0) - 0.001658).abs() < 1e-15);
        let at_epoch = greenwich_mean_sidereal_time(0.0);
        assert!((at_epoch - 67310.54841 / 86400.0 * 2.0 * PI).abs() < 1e-12);
        let seconds: f64 = 67310.54841 + (876600.0 * 3600.0 + 8640184.812866) + 0.093104 - 6.2e-6;
        let century = greenwich_mean_sidereal_time(1.0);
        assert!((century - seconds.rem_euclid(86400.0) / 86400.0 * 2.0 * PI).abs() < 1e-9);
    }

    #[test]
    fn atmosphere_relative_velocity_cancels_a_rigid_rotation() {
        let relative = atmosphere_relative_velocity(
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
            Vector3::new(0.0, 0.0, 1.0),
        );
        assert!(relative.norm() < 1e-15);
    }

    #[test]
    fn exponential_and_harris_priester_densities() {
        let density = exponential_density(10.0, 6.0, 2.0, 4.0).unwrap();
        assert!((density - 2.0 / std::f64::consts::E).abs() < 1e-15);
        assert!((harris_priester_density(1.0, 5.0, 1.0, 4).unwrap() - 5.0).abs() < 1e-15);
        assert!((harris_priester_density(1.0, 5.0, -1.0, 4).unwrap() - 1.0).abs() < 1e-15);
        assert!((harris_priester_density(1.0, 5.0, 0.0, 4).unwrap() - 2.0).abs() < 1e-15);
    }

    #[test]
    fn solar_pressure_and_eclipse_fraction() {
        let acceleration = solar_radiation_acceleration(Vector3::new(1.0, 0.0, 0.0), 2.0, 1.0, 1.0, 2.0).unwrap();
        assert!((acceleration.x + 1.0).abs() < 1e-15);
        assert!((inverse_square_pressure(4.0, 1.0, 2.0, 1.0).unwrap() - 1.0).abs() < 1e-15);
        assert_eq!(solar_lighting_fraction(0.05, 0.2, 0.1).unwrap(), 0.0);
        assert_eq!(solar_lighting_fraction(0.5, 0.2, 0.1).unwrap(), 1.0);
        assert!(
            (solar_lighting_fraction(0.25, 0.20, 0.15).unwrap() - 0.7650988090346171).abs() < 1e-12
        );
    }

    #[test]
    fn gibbs_recovers_a_circular_velocity() {
        let velocity = gibbs_velocity(
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
            Vector3::new(-1.0, 0.0, 0.0),
            1.0,
        )
        .unwrap();
        assert!((velocity.x + 1.0).abs() < 1e-12);
        assert!(velocity.y.abs() < 1e-12);
        assert!(velocity.z.abs() < 1e-12);
    }

    #[test]
    fn gibbs_recovers_an_elliptic_velocity() {
        let velocity = gibbs_velocity(
            Vector3::new(1.2754023536392023, -1.0701896445412893, 0.0),
            Vector3::new(1.518773737209166, 0.5527884329293759, 0.0),
            Vector3::new(0.32221412209638883, 1.8273670926693302, 0.0),
            1.0,
        )
        .unwrap();
        assert!((velocity.x + 0.24683177727168654).abs() < 1e-12);
        assert!((velocity.y - 0.8225023017552179).abs() < 1e-12);
        assert!(velocity.z.abs() < 1e-12);
    }

    #[test]
    fn gibbs_rejects_a_noncoplanar_triple() {
        let result = gibbs_velocity(
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
            Vector3::new(0.0, 0.0, 1.0),
            1.0,
        );
        assert!(result.is_err());
    }

    #[test]
    fn rotation_constants_differ_in_the_tenth_digit() {
        assert!((EARTH_ROTATION_RATE_IERS - 7.292115146706979e-5).abs() < 1e-20);
        assert!((EARTH_ROTATION_RATE_IAU_1980 - EARTH_ROTATION_RATE_IERS).abs() > 1e-12);
    }
}
