//! Sum of point-mass gravity, drag, radiation, the Sun, the Moon, and RIC thrust.
//! Positions are kilometers. The acceleration is km/s^2.

use crate::ephemeris::{
    ASTRONOMICAL_UNIT_KM, EARTH_EQUATORIAL_RADIUS_KM, SOLAR_PRESSURE_AT_ONE_AU_N_M2, SUN_RADIUS_KM,
};
use crate::relative::{ric_basis, ric_to_inertial};
use crate::{
    atmosphere_relative_velocity, inverse_square_pressure, solar_lighting_fraction,
    solar_radiation_acceleration, third_body_acceleration, Vector3,
};

#[derive(Clone, Copy, Debug)]
pub struct DragForce {
    pub density_kg_m3: f64,
    pub coefficient: f64,
    pub area_m2: f64,
    pub mass_kg: f64,
    pub angular_velocity: Vector3,
}

impl Default for DragForce {
    fn default() -> Self {
        Self {
            density_kg_m3: 0.0,
            coefficient: 0.0,
            area_m2: 0.0,
            mass_kg: 1.0,
            angular_velocity: Vector3::zero(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RadiationForce {
    pub reflectivity: f64,
    pub area_m2: f64,
    pub mass_kg: f64,
    pub sun_position_km: Vector3,
    pub earth_radius_km: f64,
    pub sun_radius_km: f64,
    pub eclipse: bool,
}

impl Default for RadiationForce {
    fn default() -> Self {
        Self {
            reflectivity: 0.0,
            area_m2: 0.0,
            mass_kg: 1.0,
            sun_position_km: Vector3::zero(),
            earth_radius_km: EARTH_EQUATORIAL_RADIUS_KM,
            sun_radius_km: SUN_RADIUS_KM,
            eclipse: true,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ThirdBody {
    pub gravitational_parameter: f64,
    pub position_km: Vector3,
}

impl Default for ThirdBody {
    fn default() -> Self {
        Self {
            gravitational_parameter: 0.0,
            position_km: Vector3::zero(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RicThrust {
    pub delta_v_km_s: Vector3,
    pub duration_s: f64,
}

impl Default for RicThrust {
    fn default() -> Self {
        Self {
            delta_v_km_s: Vector3::zero(),
            duration_s: 0.0,
        }
    }
}

pub fn point_mass_acceleration(
    position_km: Vector3,
    gravitational_parameter: f64,
) -> Result<Vector3, &'static str> {
    if !(gravitational_parameter > 0.0) {
        return Err("central gravitational parameter");
    }
    let radius = position_km.norm();
    if !(radius > 0.0) {
        return Err("satellite position is singular");
    }
    let scale = -gravitational_parameter / (radius * radius * radius);
    Ok(position_km.scale(scale))
}

pub fn drag_acceleration(
    position_km: Vector3,
    velocity_km_s: Vector3,
    drag: DragForce,
) -> Result<Vector3, &'static str> {
    if !(drag.density_kg_m3 >= 0.0) || !(drag.coefficient >= 0.0) || !(drag.area_m2 >= 0.0) {
        return Err("drag coefficients");
    }
    if !(drag.density_kg_m3 > 0.0) || !(drag.coefficient > 0.0) || !(drag.area_m2 > 0.0) {
        return Ok(Vector3::zero());
    }
    if !(drag.mass_kg > 0.0) {
        return Err("drag mass");
    }
    let relative_km_s =
        atmosphere_relative_velocity(position_km, velocity_km_s, drag.angular_velocity);
    let speed = relative_km_s.scale(1000.0).norm();
    if !(speed > 0.0) {
        return Ok(Vector3::zero());
    }
    let scale = -0.5 * drag.density_kg_m3 * drag.coefficient * drag.area_m2 / drag.mass_kg * speed;
    Ok(relative_km_s.scale(scale))
}

pub fn radiation_acceleration(
    position_km: Vector3,
    radiation: RadiationForce,
) -> Result<Vector3, &'static str> {
    if !(radiation.reflectivity >= 0.0) || !(radiation.area_m2 >= 0.0) {
        return Err("radiation coefficients");
    }
    if !(radiation.reflectivity > 0.0) || !(radiation.area_m2 > 0.0) {
        return Ok(Vector3::zero());
    }
    if !(radiation.mass_kg > 0.0) {
        return Err("radiation mass");
    }
    let toward_sun = radiation.sun_position_km.sub(position_km);
    let distance = toward_sun.norm();
    if !(distance > 0.0) {
        return Err("solar direction is singular");
    }
    let mut lighting = 1.0;
    if radiation.eclipse {
        let radius = position_km.norm();
        if !(radius > radiation.earth_radius_km)
            || !(radiation.sun_radius_km > 0.0)
            || !(radiation.earth_radius_km >= 0.0)
        {
            return Ok(Vector3::zero());
        }
        let earth_angle = (radiation.earth_radius_km / radius).asin();
        let sun_angle = (radiation.sun_radius_km / distance).min(1.0).asin();
        let night = position_km.scale(-1.0);
        let cosine = toward_sun.dot(night) / (distance * radius);
        let separation = cosine.clamp(-1.0, 1.0).acos();
        lighting = solar_lighting_fraction(separation, earth_angle, sun_angle)?;
    }
    let pressure = inverse_square_pressure(
        SOLAR_PRESSURE_AT_ONE_AU_N_M2,
        ASTRONOMICAL_UNIT_KM,
        distance,
        lighting,
    )?;
    let meters = solar_radiation_acceleration(
        toward_sun,
        pressure,
        radiation.reflectivity,
        radiation.area_m2,
        radiation.mass_kg,
    )?;
    Ok(meters.scale(1.0 / 1000.0))
}

pub fn thrust_acceleration(
    position_km: Vector3,
    velocity_km_s: Vector3,
    thrust: RicThrust,
) -> Result<Vector3, &'static str> {
    if !thrust.duration_s.is_finite() || !(thrust.duration_s >= 0.0) {
        return Err("thrust duration");
    }
    if !(thrust.duration_s > 0.0) || !(thrust.delta_v_km_s.norm() > 0.0) {
        return Ok(Vector3::zero());
    }
    let basis = ric_basis(position_km, velocity_km_s)?;
    Ok(ric_to_inertial(
        basis,
        thrust.delta_v_km_s.scale(1.0 / thrust.duration_s),
    ))
}

pub fn apply_impulsive_thrust(
    position_km: Vector3,
    velocity_km_s: Vector3,
    delta_v_km_s: Vector3,
) -> Result<Vector3, &'static str> {
    let basis = ric_basis(position_km, velocity_km_s)?;
    Ok(velocity_km_s.add(ric_to_inertial(basis, delta_v_km_s)))
}

pub fn cowell_acceleration(
    position_km: Vector3,
    velocity_km_s: Vector3,
    central_gravitational_parameter: f64,
    drag: DragForce,
    radiation: RadiationForce,
    sun: ThirdBody,
    moon: ThirdBody,
    thrust: RicThrust,
) -> Result<Vector3, &'static str> {
    let mut acceleration = point_mass_acceleration(position_km, central_gravitational_parameter)?;
    acceleration = acceleration.add(drag_acceleration(position_km, velocity_km_s, drag)?);
    acceleration = acceleration.add(radiation_acceleration(position_km, radiation)?);
    if sun.gravitational_parameter > 0.0 {
        acceleration = acceleration.add(third_body_acceleration(
            position_km,
            sun.position_km,
            sun.gravitational_parameter,
        )?);
    } else if sun.gravitational_parameter != 0.0 {
        return Err("solar gravitational parameter");
    }
    if moon.gravitational_parameter > 0.0 {
        acceleration = acceleration.add(third_body_acceleration(
            position_km,
            moon.position_km,
            moon.gravitational_parameter,
        )?);
    } else if moon.gravitational_parameter != 0.0 {
        return Err("lunar gravitational parameter");
    }
    acceleration = acceleration.add(thrust_acceleration(position_km, velocity_km_s, thrust)?);
    Ok(acceleration)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drag_hand_value_and_the_sum() {
        let position = Vector3::new(7000.0, 0.0, 0.0);
        let velocity = Vector3::new(0.0, 7.5, 0.0);
        let drag = DragForce {
            density_kg_m3: 1.0e-12,
            coefficient: 2.2,
            area_m2: 10.0,
            mass_kg: 1000.0,
            angular_velocity: Vector3::zero(),
        };
        let acceleration = drag_acceleration(position, velocity, drag).unwrap();
        let expected = -0.5 * 1.0e-12 * 2.2 * 10.0 / 1000.0 * 7500.0 * 7.5;
        assert!((acceleration.y - expected).abs() < 1e-18);
        let moon = ThirdBody {
            gravitational_parameter: 4902.799,
            position_km: Vector3::new(0.0, 384400.0, 0.0),
        };
        let thrust = RicThrust {
            delta_v_km_s: Vector3::new(0.1, 0.0, 0.0),
            duration_s: 10.0,
        };
        let total = cowell_acceleration(
            position,
            velocity,
            398600.4415,
            drag,
            RadiationForce::default(),
            ThirdBody::default(),
            moon,
            thrust,
        )
        .unwrap();
        let gravity = point_mass_acceleration(position, 398600.4415).unwrap();
        let moon_only =
            third_body_acceleration(position, moon.position_km, moon.gravitational_parameter)
                .unwrap();
        assert!((total.x - (gravity.x + moon_only.x + 0.01)).abs() < 1e-12);
        assert!((total.y - (gravity.y + acceleration.y + moon_only.y)).abs() < 1e-12);
    }

    #[test]
    fn radiation_points_away_from_the_sun() {
        let position = Vector3::new(7000.0, 0.0, 0.0);
        let mut radiation = RadiationForce::default();
        radiation.reflectivity = 1.2;
        radiation.area_m2 = 10.0;
        radiation.mass_kg = 1000.0;
        radiation.sun_position_km = Vector3::new(ASTRONOMICAL_UNIT_KM, 0.0, 0.0);
        radiation.eclipse = false;
        let total = cowell_acceleration(
            position,
            Vector3::new(0.0, 7.5, 0.0),
            398600.4415,
            DragForce::default(),
            radiation,
            ThirdBody::default(),
            ThirdBody::default(),
            RicThrust::default(),
        )
        .unwrap();
        let gravity = point_mass_acceleration(position, 398600.4415).unwrap();
        assert!(total.x - gravity.x < 0.0);
    }

    #[test]
    fn impulsive_thrust_adds_the_radial_component() {
        let updated = apply_impulsive_thrust(
            Vector3::new(7000.0, 0.0, 0.0),
            Vector3::new(0.0, 7.5, 0.0),
            Vector3::new(0.01, 0.0, 0.0),
        )
        .unwrap();
        assert!((updated.x - 0.01).abs() < 1e-15);
        assert!((updated.y - 7.5).abs() < 1e-15);
        assert!(drag_acceleration(
            Vector3::new(7000.0, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
            DragForce {
                density_kg_m3: -1.0,
                coefficient: 1.0,
                area_m2: 1.0,
                mass_kg: 1.0,
                angular_velocity: Vector3::zero(),
            },
        )
        .is_err());
    }
}
