//! EGM96 acceleration from fully normalized Stokes coefficients.
//!
//! The position is already in the Earth-fixed frame of the input vector.
//! This module does not rotate between inertial and Earth-fixed coordinates.
//! The acceleration uses the same length unit as the gravitational parameter
//! (length^3/time^2); the reference radius uses that length as well.
//!
//! Degree and order are clamped to 0..=70. Degree 0 or 1 returns only the
//! point-mass acceleration. From degree 2 the aspherical part is Pines'
//! unnormalized direction-cosine recurrence: derived Legendre functions of
//! z/r, with longitude carried by powers of (x + i y)/r. That is the
//! recurrence in pious_squid's Dart `EarthGravity`. Fully normalized
//! coefficients convert by
//! N_nm = sqrt((n+m)! / ((n-m)! k (2n+1))), with k = 1 when m = 0 and
//! k = 2 otherwise, and C_nm = Cbar_nm / N_nm. The same factor converts S.
//! The recurrence never divides by the cylindrical radius, so the polar
//! axis is not singular.

use crate::Vector3;

const DEGREE_LIMIT: i32 = 70;
/// Number of pairs (n, m) with 2 <= n <= 70 and 0 <= m <= n.
const COEFFICIENT_COUNT: usize = 2553;

const ERR_PARAMETER: &str =
    "geopotential mu and reference radius must be finite and the radius non-negative";
const ERR_POSITION: &str = "geopotential position is singular";
const ERR_COEFFICIENT: &str =
    "Stokes coefficient is outside degree and order 2 through 70";
const ERR_NONFINITE: &str = "Stokes coefficient is not finite";
const ERR_PARSE: &str = "EGM96 coefficient table could not be parsed";

/// One fully normalized EGM96 Stokes pair (Cbar_nm, Sbar_nm).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormalizedStokes {
    pub degree: u16,
    pub order: u16,
    pub c_bar: f64,
    pub s_bar: f64,
}

/// Parse `n,m,Cbar,Sbar` rows. Blank lines and `#` comments are ignored.
pub fn parse_normalized_stokes(text: &str) -> Result<Vec<NormalizedStokes>, &'static str> {
    let mut rows = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('n') || line.starts_with('N') {
            continue;
        }
        let mut parts = line.split(',');
        let degree = parts
            .next()
            .ok_or(ERR_PARSE)?
            .trim()
            .parse::<u16>()
            .map_err(|_| ERR_PARSE)?;
        let order = parts
            .next()
            .ok_or(ERR_PARSE)?
            .trim()
            .parse::<u16>()
            .map_err(|_| ERR_PARSE)?;
        let c_bar = parts
            .next()
            .ok_or(ERR_PARSE)?
            .trim()
            .parse::<f64>()
            .map_err(|_| ERR_PARSE)?;
        let s_bar = parts
            .next()
            .ok_or(ERR_PARSE)?
            .trim()
            .parse::<f64>()
            .map_err(|_| ERR_PARSE)?;
        if parts.next().is_some() {
            return Err(ERR_PARSE);
        }
        rows.push(NormalizedStokes {
            degree,
            order,
            c_bar,
            s_bar,
        });
    }
    Ok(rows)
}

/// Earth-fixed gravitational acceleration, point mass plus the Stokes series.
///
/// `degree` and `order` clamp to 0..=70. Degree 0 or 1 is the point mass
/// only. `position_earth_fixed` must already be Earth-fixed.
pub fn geopotential_acceleration(
    gravitational_parameter: f64,
    reference_radius: f64,
    degree: i32,
    order: i32,
    coefficients: &[NormalizedStokes],
    position_earth_fixed: Vector3,
) -> Result<Vector3, &'static str> {
    if !gravitational_parameter.is_finite()
        || !reference_radius.is_finite()
        || reference_radius < 0.0
    {
        return Err(ERR_PARAMETER);
    }
    if !position_earth_fixed.x.is_finite()
        || !position_earth_fixed.y.is_finite()
        || !position_earth_fixed.z.is_finite()
    {
        return Err(ERR_POSITION);
    }
    let radius = position_earth_fixed.norm();
    if !(radius > 0.0) {
        return Err(ERR_POSITION);
    }
    validate_coefficients(coefficients)?;
    let degree = clamp_harmonic(degree);
    let order = clamp_harmonic(order);
    let inverse_radius = 1.0 / radius;
    let x_hat = position_earth_fixed.x * inverse_radius;
    let y_hat = position_earth_fixed.y * inverse_radius;
    let z_hat = position_earth_fixed.z * inverse_radius;
    if degree < 2 {
        let scale = -gravitational_parameter * inverse_radius * inverse_radius * inverse_radius;
        return Ok(position_earth_fixed.scale(scale));
    }

    let (c_un, s_un) = unnormalized_coefficients(coefficients);
    let mut radial_power = reference_radius * inverse_radius;
    let radius_ratio = radial_power;
    let mu_over_r2 = gravitational_parameter * inverse_radius * inverse_radius;
    let mut sum_h = 0.0;
    let mut sum_gm = 0.0;
    let mut sum_j = 0.0;
    let mut sum_k = 0.0;
    let slots = degree.max(order) + 4;
    let mut c_til = vec![0.0; slots];
    let mut s_til = vec![0.0; slots];
    let mut p_n = vec![0.0; slots];
    let mut p_nm1 = vec![0.0; slots];
    let mut p_nm2 = vec![0.0; slots];
    p_nm2[0] = 1.0;
    p_nm1[0] = z_hat;
    p_nm1[1] = 1.0;
    c_til[0] = 1.0;
    c_til[1] = x_hat;
    s_til[1] = y_hat;

    for n in 2..=degree {
        let n_f = n as f64;
        let two_n_minus_1 = 2.0 * n_f - 1.0;
        radial_power *= radius_ratio;
        let c_n0 = c_un[stokes_index(n, 0)];
        p_n[0] = (two_n_minus_1 * z_hat * p_nm1[0] - (n_f - 1.0) * p_nm2[0]) / n_f;
        p_n[1] = p_nm2[1] + two_n_minus_1 * p_nm1[0];
        p_n[2] = p_nm2[2] + two_n_minus_1 * p_nm1[1];
        let mut sum_hn = p_n[1] * c_n0;
        let mut sum_gmn = p_n[0] * c_n0 * (n_f + 1.0);
        if order > 0 {
            let mut sum_jn = 0.0;
            let mut sum_kn = 0.0;
            c_til[n] = c_til[1] * c_til[n - 1] - s_til[1] * s_til[n - 1];
            s_til[n] = s_til[1] * c_til[n - 1] + c_til[1] * s_til[n - 1];
            let lim = n.min(order);
            for m in 1..=lim {
                let m_f = m as f64;
                p_n[m + 1] = p_nm2[m + 1] + two_n_minus_1 * p_nm1[m];
                let c_nm = c_un[stokes_index(n, m)];
                let s_nm = s_un[stokes_index(n, m)];
                let b_nm = c_nm * c_til[m] + s_nm * s_til[m];
                let b_nm_prev = c_nm * c_til[m - 1] + s_nm * s_til[m - 1];
                let a_nm_prev = c_nm * s_til[m - 1] - s_nm * c_til[m - 1];
                sum_hn += p_n[m + 1] * b_nm;
                sum_gmn += (n_f + m_f + 1.0) * p_n[m] * b_nm;
                sum_jn += m_f * p_n[m] * b_nm_prev;
                sum_kn -= m_f * p_n[m] * a_nm_prev;
            }
            sum_j += radial_power * sum_jn;
            sum_k += radial_power * sum_kn;
        }
        sum_h += radial_power * sum_hn;
        sum_gm += radial_power * sum_gmn;
        if n < degree {
            for i in 0..=n {
                p_nm2[i] = p_nm1[i];
                p_nm1[i] = p_n[i];
            }
        }
    }

    // The leading 1 is the point mass. lambda and the sums are aspherical.
    let lambda = sum_gm + z_hat * sum_h;
    let scale = -mu_over_r2;
    Ok(Vector3::new(
        scale * ((1.0 + lambda) * x_hat - sum_j),
        scale * ((1.0 + lambda) * y_hat - sum_k),
        scale * ((1.0 + lambda) * z_hat - sum_h),
    ))
}

fn clamp_harmonic(value: i32) -> usize {
    value.clamp(0, DEGREE_LIMIT) as usize
}

fn stokes_index(degree: usize, order: usize) -> usize {
    (((degree - 2) * (degree + 2) + degree) >> 1) - 1 + order
}

/// N_nm. The product is (n+m)! / (n-m)!, empty when m = 0.
fn normalization_factor(degree: usize, order: usize) -> f64 {
    let k = if order == 0 { 1.0 } else { 2.0 };
    let mut rising = 1.0;
    let mut term = degree - order + 1;
    let end = degree + order;
    while term <= end {
        rising *= term as f64;
        term += 1;
    }
    (rising / (k * (2.0 * degree as f64 + 1.0))).sqrt()
}

fn validate_coefficients(coefficients: &[NormalizedStokes]) -> Result<(), &'static str> {
    for coefficient in coefficients {
        let degree = coefficient.degree as usize;
        let order = coefficient.order as usize;
        if degree < 2 || degree > DEGREE_LIMIT as usize || order > degree {
            return Err(ERR_COEFFICIENT);
        }
        if !coefficient.c_bar.is_finite() || !coefficient.s_bar.is_finite() {
            return Err(ERR_NONFINITE);
        }
    }
    Ok(())
}

fn unnormalized_coefficients(coefficients: &[NormalizedStokes]) -> (Vec<f64>, Vec<f64>) {
    let mut c_un = vec![0.0; COEFFICIENT_COUNT];
    let mut s_un = vec![0.0; COEFFICIENT_COUNT];
    for coefficient in coefficients {
        let degree = coefficient.degree as usize;
        let order = coefficient.order as usize;
        let scale = normalization_factor(degree, order);
        let index = stokes_index(degree, order);
        c_un[index] = coefficient.c_bar / scale;
        s_un[index] = coefficient.s_bar / scale;
    }
    (c_un, s_un)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    const MU_M3_S2: f64 = 3.986004415e14;
    const EGM96_RADIUS_M: f64 = 6378136.3;
    const CBAR_20: f64 = -4.84165371736e-4;

    fn egm96_table() -> Vec<NormalizedStokes> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../Source/Astrodynamics/data/egm96_normalized.csv");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("reading {}: {error}", path.display()));
        parse_normalized_stokes(&text).expect("EGM96 table")
    }

    fn cbar_20_only() -> Vec<NormalizedStokes> {
        vec![NormalizedStokes {
            degree: 2,
            order: 0,
            c_bar: CBAR_20,
            s_bar: 0.0,
        }]
    }

    /// Oracle for `J2Perturbation` in TwoBodyAcceleration.h. Not a second model.
    fn j2_perturbation(position: Vector3, j2: f64) -> Vector3 {
        let radius = position.norm();
        let radius_squared = radius * radius;
        let z_squared_over_r_squared = position.z * position.z / radius_squared;
        let factor = -1.5 * MU_M3_S2 * j2 * EGM96_RADIUS_M * EGM96_RADIUS_M
            / (radius_squared * radius_squared * radius);
        Vector3::new(
            factor * position.x * (1.0 - 5.0 * z_squared_over_r_squared),
            factor * position.y * (1.0 - 5.0 * z_squared_over_r_squared),
            factor * position.z * (3.0 - 5.0 * z_squared_over_r_squared),
        )
    }

    fn assert_relative(got: Vector3, expected: Vector3, tolerance: f64) {
        let difference = got.sub(expected).norm();
        let scale = expected.norm();
        assert!(
            scale > 0.0 && difference <= tolerance * scale,
            "relative {} exceeds {tolerance}; got ({}, {}, {}), expected ({}, {}, {})",
            difference / scale,
            got.x,
            got.y,
            got.z,
            expected.x,
            expected.y,
            expected.z
        );
    }

    fn aspherical(position: Vector3, degree: i32, order: i32, table: &[NormalizedStokes]) -> Vector3 {
        let full = geopotential_acceleration(
            MU_M3_S2,
            EGM96_RADIUS_M,
            degree,
            order,
            table,
            position,
        )
        .unwrap();
        let point = geopotential_acceleration(
            MU_M3_S2,
            EGM96_RADIUS_M,
            0,
            0,
            table,
            position,
        )
        .unwrap();
        full.sub(point)
    }

    #[test]
    fn egm96_table_has_2553_rows_and_the_published_cbar_20() {
        let table = egm96_table();
        assert_eq!(table.len(), 2553);
        assert_eq!(table[0].degree, 2);
        assert_eq!(table[0].order, 0);
        assert!((table[0].c_bar - CBAR_20).abs() <= 1e-18);
        assert_eq!(table[0].s_bar, 0.0);
        assert_eq!(table.last().unwrap().degree, 70);
        assert_eq!(table.last().unwrap().order, 70);
        let j2 = -5.0_f64.sqrt() * table[0].c_bar;
        assert!((j2 - 1.0826266835531513e-3).abs() < 1e-18);
        assert_eq!(stokes_index(70, 70) + 1, COEFFICIENT_COUNT);
    }

    #[test]
    fn degree_0_and_degree_1_return_the_point_mass_acceleration_in_meters() {
        let table = egm96_table();
        let position = Vector3::new(3.0e6, -4.0e6, 5.0e6);
        let radius = position.norm();
        let expected = position.scale(-MU_M3_S2 / (radius * radius * radius));
        for degree in [0, 1, -4] {
            let acceleration = geopotential_acceleration(
                MU_M3_S2,
                EGM96_RADIUS_M,
                degree,
                70,
                &table,
                position,
            )
            .unwrap();
            assert_relative(acceleration, expected, 1e-15);
        }
        assert!(geopotential_acceleration(
            MU_M3_S2,
            EGM96_RADIUS_M,
            2,
            0,
            &table,
            Vector3::zero(),
        )
        .is_err());
    }

    #[test]
    fn degree_2_order_0_matches_j2_to_relative_1e_10_in_meters() {
        // Not on the equator and not on the pole. C20 is not sign-flipped:
        // J2 = -sqrt(5) Cbar_20, and C20 = Cbar_20 / N_20 = -J2.
        let j2 = -5.0_f64.sqrt() * CBAR_20;
        let table = egm96_table();
        let inline = cbar_20_only();
        let position = Vector3::new(3.0e6, -4.0e6, 5.0e6);
        let from_file = aspherical(position, 2, 0, &table);
        let from_c20 = aspherical(position, 2, 0, &inline);
        let expected = j2_perturbation(position, j2);
        assert_relative(from_c20, expected, 1e-10);
        assert_relative(from_file, expected, 1e-10);
        let with_sectoral = aspherical(position, 2, 2, &table);
        let sectoral_gap = with_sectoral.sub(from_file).norm() / expected.norm();
        assert!(sectoral_gap > 1e-6);
    }

    #[test]
    fn equator_and_latitude_45_degrees_match_j2_in_meters() {
        let j2 = -5.0_f64.sqrt() * CBAR_20;
        let table = cbar_20_only();
        let equator = Vector3::new(7.0e6, 0.0, 0.0);
        let equator_xy = Vector3::new(5.0e6, 5.0e6, 0.0);
        let latitude = std::f64::consts::FRAC_PI_4;
        let longitude = 20.0_f64.to_radians();
        let radius = 7.2e6;
        let at_45 = Vector3::new(
            radius * latitude.cos() * longitude.cos(),
            radius * latitude.cos() * longitude.sin(),
            radius * latitude.sin(),
        );
        for position in [equator, equator_xy, at_45] {
            assert_relative(
                aspherical(position, 2, 0, &table),
                j2_perturbation(position, j2),
                1e-10,
            );
        }
    }

    #[test]
    fn computed_polar_axis_degree_2_order_0_matches_j2_in_meters() {
        let j2 = -5.0_f64.sqrt() * CBAR_20;
        let position = Vector3::new(0.0, 0.0, 7.0e6);
        let aspherical = aspherical(position, 2, 0, &cbar_20_only());
        assert_relative(aspherical, j2_perturbation(position, j2), 1e-10);
        assert!(aspherical.x.abs() < 1e-18);
        assert!(aspherical.y.abs() < 1e-18);
        assert!(aspherical.z > 0.0);
    }

    #[test]
    fn degree_4_and_degree_70_match_the_reference_field_in_meters() {
        // Reference accelerations agree with the classical spherical gradient
        // to about 1e-15. They lock the tesseral recurrence and the table.
        let table = egm96_table();
        let equator = Vector3::new(7.0e6, 0.0, 0.0);
        let at_45 = Vector3::new(4784133.775598459, 1741282.291065422, 5091168.824543142);
        let cases = [
            (equator, 4, 4, Vector3::new(-8.1457109542497719, 1.8417318135491953e-5, 6.1393105992607405e-5)),
            (at_45, 4, 4, Vector3::new(-5.0993908181626209, -1.8561295753617504, -5.4405399789343516)),
            (equator, 70, 70, Vector3::new(-8.1457457422285682, -2.1912824196485010e-5, 3.0102346410041047e-5)),
            (at_45, 70, 70, Vector3::new(-5.0993863358457938, -1.8560963429393444, -5.4405222284832417)),
        ];
        for (position, degree, order, expected) in cases {
            let acceleration = geopotential_acceleration(
                MU_M3_S2,
                EGM96_RADIUS_M,
                degree,
                order,
                &table,
                position,
            )
            .unwrap();
            assert_relative(acceleration, expected, 1e-12);
        }
        let clamped = geopotential_acceleration(
            MU_M3_S2,
            EGM96_RADIUS_M,
            90,
            90,
            &table,
            equator,
        )
        .unwrap();
        let capped = geopotential_acceleration(
            MU_M3_S2,
            EGM96_RADIUS_M,
            70,
            70,
            &table,
            equator,
        )
        .unwrap();
        assert_eq!(clamped, capped);
    }
}
