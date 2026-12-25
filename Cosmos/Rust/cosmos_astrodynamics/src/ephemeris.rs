//! Low-precision Sun and Moon positions, kilometers, from Julian centuries of TT.
//! The Sun is precessed to the J2000 mean equator. The Moon keeps the Dart
//! obliquity rotation and is not precessed.

use crate::frames::{inverse_precession, precession_angles};
use crate::Vector3;

pub const ASTRONOMICAL_UNIT_KM: f64 = 149597870.0;
pub const SUN_GRAVITATIONAL_PARAMETER_KM3_S2: f64 = 1.32712428e11;
pub const SUN_RADIUS_KM: f64 = 695500.0;
pub const MOON_GRAVITATIONAL_PARAMETER_KM3_S2: f64 = 4902.799;
pub const MOON_RADIUS_KM: f64 = 1738.0;
pub const EARTH_EQUATORIAL_RADIUS_KM: f64 = 6378.137;
pub const SOLAR_PRESSURE_AT_ONE_AU_N_M2: f64 = 4.56e-6;

fn degrees(value: f64) -> f64 {
    value.to_radians()
}

pub fn sun_position_km(julian_centuries_tt: f64) -> Result<Vector3, &'static str> {
    if !julian_centuries_tt.is_finite() {
        return Err("Julian centuries of TT");
    }
    let t = julian_centuries_tt;
    let mean_longitude = degrees(280.460 + 36000.771 * t);
    let mean_anomaly = degrees(357.5291092 + 35999.05034 * t);
    let ecliptic_longitude = mean_longitude
        + degrees(1.914666471) * mean_anomaly.sin()
        + degrees(0.019994643) * (2.0 * mean_anomaly).sin();
    let distance_au = 1.000140612
        - 0.016708617 * mean_anomaly.cos()
        - 0.000139589 * (2.0 * mean_anomaly).cos();
    let obliquity = degrees(23.439291 - 0.0130042 * t);
    let scale = distance_au * ASTRONOMICAL_UNIT_KM;
    let ecliptic = Vector3::new(
        scale * ecliptic_longitude.cos(),
        scale * obliquity.cos() * ecliptic_longitude.sin(),
        scale * obliquity.sin() * ecliptic_longitude.sin(),
    );
    Ok(inverse_precession(
        ecliptic,
        precession_angles(julian_centuries_tt),
    ))
}

pub fn moon_position_km(julian_centuries_tt: f64) -> Result<Vector3, &'static str> {
    if !julian_centuries_tt.is_finite() {
        return Err("Julian centuries of TT");
    }
    let t = julian_centuries_tt;
    let longitude = degrees(
        218.32 + 481267.8813 * t
            + 6.29 * degrees(134.9 + 477198.85 * t).sin()
            - 1.27 * degrees(259.2 - 413335.38 * t).sin()
            + 0.66 * degrees(235.7 + 890534.23 * t).sin()
            + 0.21 * degrees(269.9 + 954397.70 * t).sin()
            - 0.19 * degrees(357.5 + 35999.05 * t).sin()
            - 0.11 * degrees(186.6 + 966404.05 * t).sin(),
    );
    let latitude = degrees(
        5.13 * degrees(93.3 + 483202.03 * t).sin()
            + 0.28 * degrees(228.2 + 960400.87 * t).sin()
            - 0.28 * degrees(318.3 + 6003.18 * t).sin()
            - 0.17 * degrees(217.6 - 407332.20 * t).sin(),
    );
    let parallax = degrees(
        0.9508
            + 0.0518 * degrees(134.9 + 477198.85 * t).cos()
            + 0.0095 * degrees(259.2 - 413335.38 * t).cos()
            + 0.0078 * degrees(235.7 + 890534.23 * t).cos()
            + 0.0028 * degrees(269.9 + 954397.7 * t).cos(),
    );
    let sine_parallax = parallax.sin();
    if !(sine_parallax > 0.0) {
        return Err("lunar parallax");
    }
    let radius = 1.0 / sine_parallax;
    let obliquity = degrees(23.439291 - 0.0130042 * t);
    let scale = radius * EARTH_EQUATORIAL_RADIUS_KM;
    let cosine_latitude = latitude.cos();
    let sine_longitude = longitude.sin();
    Ok(Vector3::new(
        scale * cosine_latitude * longitude.cos(),
        scale * (obliquity.cos() * cosine_latitude * sine_longitude
            - obliquity.sin() * latitude.sin()),
        scale * (obliquity.sin() * cosine_latitude * sine_longitude
            + obliquity.cos() * latitude.sin()),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(value: Vector3, expected: Vector3) {
        assert!((value.x - expected.x).abs() < 1e-3, "{}", value.x);
        assert!((value.y - expected.y).abs() < 1e-3, "{}", value.y);
        assert!((value.z - expected.z).abs() < 1e-3, "{}", value.z);
    }

    #[test]
    fn sun_and_moon_match_the_series() {
        near(
            sun_position_km(0.0).unwrap(),
            Vector3::new(26493237.736087766, -132755465.69393678, -57556538.13923584),
        );
        near(
            sun_position_km(0.1).unwrap(),
            Vector3::new(26326989.244013745, -132784763.32792433, -57565719.052258246),
        );
        let moon = moon_position_km(0.0).unwrap();
        near(
            moon,
            Vector3::new(-291746.79226783756, -266658.77882179327, -75833.17849715524),
        );
        assert!((moon.norm() - 402459.64528420015).abs() < 1e-3);
        near(
            moon_position_km(0.1).unwrap(),
            Vector3::new(-81730.31101669706, 319769.62099401816, 143911.02008881565),
        );
        assert!(sun_position_km(f64::NAN).is_err());
    }
}
