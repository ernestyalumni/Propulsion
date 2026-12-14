//! Lambert, Herrick–Gibbs, and Gooding initial orbit determination.
//!
//! Positions and the gravitational parameter are in one consistent set of
//! units: length, and length³/time². Lambert returns the departure velocity.
//! Herrick–Gibbs returns the middle velocity. Gooding returns the middle
//! state. A singular geometry, or a triple that is not coplanar, is an error.

use crate::gibbs_velocity;
use crate::Vector3;

use std::f64::consts::PI;

const COPLANAR_LIMIT_RADIANS: f64 = 5.0 * PI / 180.0;
const LAMBERT_TOLERANCE: f64 = 1.0e-13;
const LAMBERT_ITERATIONS: i32 = 50;
const GOODING_RANGE_TOLERANCE: f64 = 1.0e-14;
const GOODING_ITERATIONS: i32 = 100;
const GOODING_FINITE_DIFFERENCE: f64 = 1.0e-6;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitState {
    pub position: Vector3,
    pub velocity: Vector3,
}

/// One optical sight: epoch, observer position, and line of sight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineOfSight {
    pub time: f64,
    pub observer: Vector3,
    pub direction: Vector3,
}

fn finite_vector(value: Vector3) -> bool {
    value.x.is_finite() && value.y.is_finite() && value.z.is_finite()
}

fn unit_vector(value: Vector3, error: &'static str) -> Result<Vector3, &'static str> {
    if !finite_vector(value) {
        return Err(error);
    }
    let magnitude = value.norm();
    if !(magnitude > 0.0) {
        return Err(error);
    }
    Ok(value.scale(1.0 / magnitude))
}

fn out_of_plane_angle(
    first: Vector3,
    middle: Vector3,
    third: Vector3,
) -> Result<f64, &'static str> {
    let first_norm = first.norm();
    let middle_norm = middle.norm();
    let third_norm = third.norm();
    if !(first_norm > 0.0) || !(middle_norm > 0.0) || !(third_norm > 0.0) {
        return Err("position is singular");
    }
    let triple = first.scale(1.0 / first_norm).dot(
        middle
            .scale(1.0 / middle_norm)
            .cross(third.scale(1.0 / third_norm)),
    );
    Ok((PI / 2.0 - triple.clamp(-1.0, 1.0).acos()).abs())
}

fn nonnegative_radical(value: f64) -> Result<f64, &'static str> {
    if value >= 0.0 {
        return Ok(value.sqrt());
    }
    if value > -1.0e-12 {
        return Ok(0.0);
    }
    Err("Lambert geometry is singular")
}

/// Lancaster–Blanchard time of flight in the minimum-semimajor-axis variable.
/// `x` is that variable, `long_way` is +1 on the short arc and −1 on the long arc.
fn lambert_time_of_flight(
    x: f64,
    long_way: f64,
    revolutions: i32,
    minimum_semimajor_axis: f64,
    semiperimeter: f64,
    chord: f64,
) -> Result<f64, &'static str> {
    let denominator = 1.0 - x * x;
    if !denominator.is_finite() || denominator.abs() < 1.0e-14 {
        return Err("Lambert geometry is singular");
    }
    let semimajor = minimum_semimajor_axis / denominator;
    let time = if x.abs() < 1.0 {
        let beta_argument = (semiperimeter - chord) / (2.0 * semimajor);
        let beta = long_way * 2.0 * nonnegative_radical(beta_argument)?.asin();
        let alpha = 2.0 * x.clamp(-1.0, 1.0).acos();
        if !(semimajor > 0.0) {
            return Err("Lambert geometry is singular");
        }
        semimajor
            * semimajor.sqrt()
            * (alpha - alpha.sin() - (beta - beta.sin()) + 2.0 * PI * f64::from(revolutions))
    } else if x > 1.0 {
        let alpha = x.acosh();
        if !alpha.is_finite() {
            return Err("Lambert geometry is singular");
        }
        let beta_argument = (semiperimeter - chord) / (-2.0 * semimajor);
        let beta = long_way * 2.0 * nonnegative_radical(beta_argument)?.asinh();
        let full_alpha = 2.0 * alpha;
        if !(-semimajor > 0.0) {
            return Err("Lambert geometry is singular");
        }
        -semimajor
            * (-semimajor).sqrt()
            * ((full_alpha.sinh() - full_alpha) - (beta.sinh() - beta))
    } else {
        return Err("Lambert geometry is singular");
    };
    if !(time > 0.0) || !time.is_finite() {
        return Err("Lambert time of flight is singular");
    }
    Ok(time)
}

/// Radial and tangential departure speeds for μ = 1.
fn lambert_canonical(
    radius_1: f64,
    radius_2: f64,
    transfer_angle: f64,
    time_of_flight: f64,
    revolutions: i32,
) -> Result<(f64, f64), &'static str> {
    let long_way = if transfer_angle > PI { -1.0 } else { 1.0 };
    let left_branch = transfer_angle < PI;
    let chord = (radius_1 * radius_1 + radius_2 * radius_2
        - 2.0 * radius_1 * radius_2 * transfer_angle.cos())
    .sqrt();
    let semiperimeter = 0.5 * (radius_1 + radius_2 + chord);
    if !(semiperimeter > 0.0) || !(chord >= 0.0) {
        return Err("Lambert geometry is singular");
    }
    let minimum_semimajor_axis = 0.5 * semiperimeter;
    let lambda = long_way * nonnegative_radical(1.0 - chord / semiperimeter)?;
    let log_time = time_of_flight.ln();
    if !log_time.is_finite() {
        return Err("Lambert time of flight is singular");
    }

    // Izzo's starter brackets. Multi-revolution uses the tangent variable.
    let (seed_1, seed_2, mut x1, mut x2): (f64, f64, f64, f64) = if revolutions == 0 {
        let seed_1 = -0.6523333;
        let seed_2 = 0.6523333;
        (seed_1, seed_2, (1.0 + seed_1).ln(), (1.0 + seed_2).ln())
    } else if !left_branch {
        let seed_1 = -0.523334;
        let seed_2 = -0.223334;
        let half_pi = 0.5 * PI;
        (seed_1, seed_2, (seed_1 * half_pi).tan(), (seed_2 * half_pi).tan())
    } else {
        let seed_1 = 0.723334;
        let seed_2 = 0.523334;
        let half_pi = 0.5 * PI;
        (seed_1, seed_2, (seed_1 * half_pi).tan(), (seed_2 * half_pi).tan())
    };
    let tof_1 = lambert_time_of_flight(
        seed_1,
        long_way,
        revolutions,
        minimum_semimajor_axis,
        semiperimeter,
        chord,
    )?;
    let tof_2 = lambert_time_of_flight(
        seed_2,
        long_way,
        revolutions,
        minimum_semimajor_axis,
        semiperimeter,
        chord,
    )?;
    let (mut y1, mut y2) = if revolutions == 0 {
        (tof_1.ln() - log_time, tof_2.ln() - log_time)
    } else {
        (tof_1 - time_of_flight, tof_2 - time_of_flight)
    };
    if !y1.is_finite() || !y2.is_finite() {
        return Err("Lambert iteration is singular");
    }

    let mut error = 1.0e20;
    let mut iterations = 0;
    let mut x_new: f64 = 0.0;
    while error > LAMBERT_TOLERANCE && iterations < LAMBERT_ITERATIONS {
        let denominator = y2 - y1;
        if denominator == 0.0 || !denominator.is_finite() {
            return Err("Lambert iteration is singular");
        }
        x_new = (x1 * y2 - y1 * x2) / denominator;
        let x_transfer = if revolutions == 0 {
            x_new.exp() - 1.0
        } else {
            x_new.atan() * 2.0 / PI
        };
        let tof = lambert_time_of_flight(
            x_transfer,
            long_way,
            revolutions,
            minimum_semimajor_axis,
            semiperimeter,
            chord,
        )?;
        let y_new = if revolutions == 0 {
            tof.ln() - log_time
        } else {
            tof - time_of_flight
        };
        if !x_new.is_finite() || !y_new.is_finite() {
            return Err("Lambert iteration is singular");
        }
        x1 = x2;
        x2 = x_new;
        y1 = y2;
        y2 = y_new;
        error = (x1 - x_new).abs();
        iterations += 1;
    }
    if error > LAMBERT_TOLERANCE {
        return Err("Lambert iteration did not converge");
    }

    let x = if revolutions == 0 {
        x_new.exp() - 1.0
    } else {
        x_new.atan() * 2.0 / PI
    };
    let semimajor_denominator = 1.0 - x * x;
    if !x.is_finite() || semimajor_denominator.abs() < 1.0e-14 {
        return Err("Lambert geometry is singular");
    }
    let semimajor = minimum_semimajor_axis / semimajor_denominator;
    let eta = if x.abs() < 1.0 {
        let alpha = 2.0 * x.clamp(-1.0, 1.0).acos();
        let beta_argument = (semiperimeter - chord) / (2.0 * semimajor);
        let beta = long_way * 2.0 * nonnegative_radical(beta_argument)?.asin();
        let psi = 0.5 * (alpha - beta);
        let eta_squared = 2.0 * semimajor * psi.sin() * psi.sin() / semiperimeter;
        nonnegative_radical(eta_squared)?
    } else if x > 1.0 {
        let gamma = 2.0 * x.acosh();
        let delta_argument = (chord - semiperimeter) / (2.0 * semimajor);
        let delta = long_way * 2.0 * nonnegative_radical(delta_argument)?.asinh();
        let psi = 0.5 * (gamma - delta);
        let eta_squared = -2.0 * semimajor * psi.sinh() * psi.sinh() / semiperimeter;
        nonnegative_radical(eta_squared)?
    } else {
        return Err("Lambert geometry is singular");
    };
    if !(eta > 0.0) || !(minimum_semimajor_axis > 0.0) {
        return Err("Lambert geometry is singular");
    }
    let speed = (1.0 / minimum_semimajor_axis).sqrt();
    let radial = speed / eta * (2.0 * lambda * minimum_semimajor_axis / radius_1 - (lambda + x * eta));
    let tangential =
        speed / eta * (radius_2 / radius_1).sqrt() * (0.5 * transfer_angle).sin();
    if !radial.is_finite() || !tangential.is_finite() {
        return Err("Lambert geometry is singular");
    }
    Ok((radial, tangential))
}

/// Departure velocity of a Keplerian arc from `start` to `finish`.
///
/// `short_path` selects the shorter sweep. The Dart solver's posigrade default
/// is the short path, so `short_path` defaults to that choice at the call site
/// by passing `true`. `revolutions` is the extra full turns, and 0 is the
/// single-arc case. Both ends are inertial positions.
pub fn lambert_departure_velocity(
    start: Vector3,
    finish: Vector3,
    time_of_flight: f64,
    gravitational_parameter: f64,
    short_path: bool,
    revolutions: i32,
) -> Result<Vector3, &'static str> {
    if !(gravitational_parameter > 0.0) || !gravitational_parameter.is_finite() {
        return Err("Lambert gravitational parameter");
    }
    if !(time_of_flight > 0.0) || !time_of_flight.is_finite() {
        return Err("Lambert time of flight is not positive");
    }
    if revolutions < 0 {
        return Err("Lambert revolutions are negative");
    }
    if !finite_vector(start) || !finite_vector(finish) {
        return Err("Lambert position is singular");
    }
    let radius_1 = start.norm();
    let radius_2 = finish.norm();
    if !(radius_1 > 0.0) || !(radius_2 > 0.0) {
        return Err("Lambert position is singular");
    }
    if start.sub(finish).norm() <= 1.0e-14 * radius_1.max(radius_2) {
        return Err("Lambert positions are identical");
    }
    let plane = start.cross(finish);
    if plane.norm() <= 1.0e-14 * radius_1 * radius_2 {
        return Err("Lambert transfer plane is singular");
    }
    let separation = plane.norm().atan2(start.dot(finish));
    let transfer_angle = if short_path {
        separation
    } else {
        2.0 * PI - separation
    };
    let radius_scale = radius_1.max(radius_2);
    let speed_scale = (gravitational_parameter / radius_scale).sqrt();
    let time_scale = radius_scale / speed_scale;
    let (radial, tangential) = lambert_canonical(
        radius_1 / radius_scale,
        radius_2 / radius_scale,
        transfer_angle,
        time_of_flight / time_scale,
        revolutions,
    )?;
    let tangential_direction = plane.cross(start);
    let mut tangential_norm = tangential_direction.norm();
    if !short_path {
        tangential_norm = -tangential_norm;
    }
    if tangential_norm == 0.0 || !tangential_norm.is_finite() {
        return Err("Lambert transfer plane is singular");
    }
    let velocity = start
        .scale(speed_scale * radial / radius_1)
        .add(tangential_direction.scale(speed_scale * tangential / tangential_norm));
    if !finite_vector(velocity) {
        return Err("Lambert geometry is singular");
    }
    Ok(velocity)
}

/// Middle velocity from three inertial positions and their epochs.
///
/// The Taylor correction of the Gibbs construction. The gravitational
/// parameter is length³/time². Times must increase, and the positions must
/// lie within five degrees of one plane, the same limit Gibbs uses.
pub fn herrick_gibbs_velocity(
    first: Vector3,
    middle: Vector3,
    third: Vector3,
    time_first: f64,
    time_middle: f64,
    time_third: f64,
    gravitational_parameter: f64,
) -> Result<Vector3, &'static str> {
    if !(gravitational_parameter > 0.0) || !gravitational_parameter.is_finite() {
        return Err("Herrick-Gibbs gravitational parameter");
    }
    if !finite_vector(first) || !finite_vector(middle) || !finite_vector(third) {
        return Err("Herrick-Gibbs position is singular");
    }
    let radius_1 = first.norm();
    let radius_2 = middle.norm();
    let radius_3 = third.norm();
    if !(radius_1 > 0.0) || !(radius_2 > 0.0) || !(radius_3 > 0.0) {
        return Err("Herrick-Gibbs position is singular");
    }
    let out_of_plane = out_of_plane_angle(first, middle, third)?;
    if out_of_plane > COPLANAR_LIMIT_RADIANS {
        return Err("Herrick-Gibbs positions are not coplanar");
    }
    if !time_first.is_finite() || !time_middle.is_finite() || !time_third.is_finite() {
        return Err("Herrick-Gibbs time span is singular");
    }
    let dt21 = time_middle - time_first;
    let dt32 = time_third - time_middle;
    let dt31 = time_third - time_first;
    if !(dt21 > 0.0) || !(dt32 > 0.0) || !(dt31 > 0.0) {
        return Err("Herrick-Gibbs time span is singular");
    }
    let cube = |radius: f64| radius * radius * radius;
    let term = |radius: f64, span: f64| 1.0 / span + gravitational_parameter / (12.0 * cube(radius));
    let velocity = first
        .scale(-dt32 * term(radius_1, dt21 * dt31))
        .add(middle.scale((dt32 - dt21) * term(radius_2, dt21 * dt32)))
        .add(third.scale(dt21 * term(radius_3, dt32 * dt31)));
    if !finite_vector(velocity) {
        return Err("Herrick-Gibbs geometry is singular");
    }
    Ok(velocity)
}

fn geometric_ranges(
    first_observer: Vector3,
    first_direction: Vector3,
    third_observer: Vector3,
    third_direction: Vector3,
) -> Result<(f64, f64), &'static str> {
    let separation = third_observer.sub(first_observer);
    let d1 = separation.dot(first_direction);
    let d3 = separation.dot(third_direction);
    let d2 = first_direction.dot(third_direction);
    let denominator = 1.0 - d2 * d2;
    if !denominator.is_finite() || denominator.abs() < 1.0e-14 {
        return Err("Gooding lines of sight are singular");
    }
    Ok((
        ((d1 - d3 * d2) / denominator).max(0.0),
        ((d1 * d2 - d3) / denominator).max(0.0),
    ))
}

fn solve_6(matrix: &mut [[f64; 6]; 6], right_hand: &mut [f64; 6]) -> Result<[f64; 6], &'static str> {
    let mut scale: f64 = 0.0;
    for row in matrix.iter() {
        for entry in row {
            scale = scale.max(entry.abs());
        }
    }
    if !(scale > 0.0) {
        return Err("Modified Gooding correction is singular");
    }
    for column in 0..6 {
        let mut pivot = column;
        let mut best = matrix[column][column].abs();
        for row in (column + 1)..6 {
            let magnitude = matrix[row][column].abs();
            if magnitude > best {
                best = magnitude;
                pivot = row;
            }
        }
        if best <= 1.0e-14 * scale {
            return Err("Modified Gooding correction is singular");
        }
        if pivot != column {
            matrix.swap(column, pivot);
            right_hand.swap(column, pivot);
        }
        let diagonal = matrix[column][column];
        for row in (column + 1)..6 {
            let factor = matrix[row][column] / diagonal;
            for entry in column..6 {
                matrix[row][entry] -= factor * matrix[column][entry];
            }
            right_hand[row] -= factor * right_hand[column];
        }
    }
    let mut solution = [0.0; 6];
    for row in (0..6).rev() {
        let mut value = right_hand[row];
        for column in (row + 1)..6 {
            value -= matrix[row][column] * solution[column];
        }
        if matrix[row][row] == 0.0 {
            return Err("Modified Gooding correction is singular");
        }
        solution[row] = value / matrix[row][row];
        if !solution[row].is_finite() {
            return Err("Modified Gooding correction is singular");
        }
    }
    Ok(solution)
}

fn state_component(state: OrbitState, index: usize) -> f64 {
    match index {
        0 => state.position.x,
        1 => state.position.y,
        2 => state.position.z,
        3 => state.velocity.x,
        4 => state.velocity.y,
        5 => state.velocity.z,
        _ => 0.0,
    }
}

fn set_state_component(state: &mut OrbitState, index: usize, value: f64) {
    match index {
        0 => state.position.x = value,
        1 => state.position.y = value,
        2 => state.position.z = value,
        3 => state.velocity.x = value,
        4 => state.velocity.y = value,
        5 => state.velocity.z = value,
        _ => {}
    }
}

fn root_mean_square(residual: &[f64]) -> f64 {
    let mut sum = 0.0;
    for value in residual {
        sum += value * value;
    }
    (sum / residual.len() as f64).sqrt()
}

fn perpendicular_basis(direction: Vector3) -> Result<(Vector3, Vector3), &'static str> {
    let auxiliary = if direction.z.abs() < 0.9 {
        Vector3::new(0.0, 0.0, 1.0)
    } else {
        Vector3::new(1.0, 0.0, 0.0)
    };
    let first = direction.cross(auxiliary);
    let magnitude = first.norm();
    if !(magnitude > 0.0) {
        return Err("Gooding line of sight is singular");
    }
    let first = first.scale(1.0 / magnitude);
    Ok((first, direction.cross(first)))
}

/// Solve the two unknown ranges so a Lambert arc meets the middle sight.
///
/// `propagate(position, velocity, dt)` advances a state by a signed time step
/// and must be the same force model as `gravitational_parameter`. The returned
/// state is at the middle epoch. `short_path` defaults, at the call site, to
/// the short arc; `revolutions` defaults to 0.
#[allow(clippy::too_many_arguments)]
pub fn gooding<Propagator>(
    first: LineOfSight,
    middle: LineOfSight,
    third: LineOfSight,
    range_first: f64,
    range_third: f64,
    gravitational_parameter: f64,
    short_path: bool,
    revolutions: i32,
    propagate: Propagator,
) -> Result<OrbitState, &'static str>
where
    Propagator: Fn(Vector3, Vector3, f64) -> Result<OrbitState, &'static str>,
{
    if !(gravitational_parameter > 0.0) || !gravitational_parameter.is_finite() {
        return Err("Gooding gravitational parameter");
    }
    if !range_first.is_finite() || !range_third.is_finite() {
        return Err("Gooding range is singular");
    }
    let first_direction = unit_vector(first.direction, "Gooding line of sight is singular")?;
    let middle_direction = unit_vector(middle.direction, "Gooding line of sight is singular")?;
    let third_direction = unit_vector(third.direction, "Gooding line of sight is singular")?;
    if !finite_vector(first.observer)
        || !finite_vector(middle.observer)
        || !finite_vector(third.observer)
    {
        return Err("Gooding observer is singular");
    }
    let dt12 = middle.time - first.time;
    let dt13 = third.time - first.time;
    if !(dt12 > 0.0) || !(dt13 > dt12) || !dt12.is_finite() || !dt13.is_finite() {
        return Err("Gooding observation times are singular");
    }

    let arrival = |rho1: f64, rho3: f64| -> Result<Vector3, &'static str> {
        let start = first.observer.add(first_direction.scale(rho1));
        let finish = third.observer.add(third_direction.scale(rho3));
        let velocity = lambert_departure_velocity(
            start,
            finish,
            dt13,
            gravitational_parameter,
            short_path,
            revolutions,
        )?;
        Ok(propagate(start, velocity, dt12)?.position)
    };

    let mut rho1 = range_first;
    let mut rho3 = range_third;
    let mut stopping = 10.0 * GOODING_RANGE_TOLERANCE;
    let mut on_line = false;
    let mut iterations = 0;
    while iterations < GOODING_ITERATIONS && stopping.abs() > GOODING_RANGE_TOLERANCE {
        match arrival(rho1, rho3) {
            Ok(predicted) => {
                let relative = predicted.sub(middle.observer);
                let radius = predicted.norm();
                let along = middle_direction.dot(relative);
                let normal = middle_direction.cross(relative);
                if normal.norm() <= 1.0e-14 * relative.norm().max(1.0) {
                    on_line = true;
                    break;
                }
                let plane_direction = normal.cross(middle_direction);
                let plane_norm = plane_direction.norm();
                if !(plane_norm > 0.0) {
                    on_line = true;
                    break;
                }
                let plane_axis = plane_direction.scale(1.0 / plane_norm);
                let transverse = middle_direction.cross(plane_axis);
                let transverse_norm = transverse.norm();
                if !(transverse_norm > 0.0) {
                    on_line = true;
                    break;
                }
                let transverse_axis = transverse.scale(1.0 / transverse_norm);
                let miss = plane_axis.dot(relative);
                let dx = GOODING_FINITE_DIFFERENCE * rho1;
                let dy = GOODING_FINITE_DIFFERENCE * rho3;
                if dx == 0.0 || dy == 0.0 || !dx.is_finite() || !dy.is_finite() {
                    return Err("Gooding range step is singular");
                }
                let components = |range_1: f64, range_3: f64| -> Result<(f64, f64), &'static str> {
                    let place = arrival(range_1, range_3)?;
                    let offset = place.sub(middle.observer);
                    Ok((plane_axis.dot(offset), transverse_axis.dot(offset)))
                };
                let (low_1, low_transverse_1) = components(rho1 - dx, rho3)?;
                let (high_1, high_transverse_1) = components(rho1 + dx, rho3)?;
                let (low_3, low_transverse_3) = components(rho1, rho3 - dy)?;
                let (high_3, high_transverse_3) = components(rho1, rho3 + dy)?;
                let df_dr1 = (high_1 - low_1) / (2.0 * dx);
                let dg_dr1 = (high_transverse_1 - low_transverse_1) / (2.0 * dx);
                let df_dr3 = (high_3 - low_3) / (2.0 * dy);
                let dg_dr3 = (high_transverse_3 - low_transverse_3) / (2.0 * dy);
                let determinant = df_dr1 * dg_dr3 - df_dr3 * dg_dr1;
                if !determinant.is_finite() || determinant == 0.0 {
                    return Err("Gooding range iteration is singular");
                }
                // The transverse residual is zero by construction of the basis.
                // The Newton step that drives the in-plane miss to zero is the
                // Gooding update of the two ranges.
                rho1 += -dg_dr3 * miss / determinant;
                rho3 += dg_dr1 * miss / determinant;
                if !rho1.is_finite() || !rho3.is_finite() {
                    return Err("Gooding range iteration is singular");
                }
                let denominator = along.max(radius);
                if !(denominator > 0.0) || !denominator.is_finite() {
                    return Err("Gooding range iteration is singular");
                }
                stopping = miss / denominator;
                if !stopping.is_finite() {
                    return Err("Gooding range iteration is singular");
                }
            }
            Err(_) => {
                let (reset_1, reset_3) = geometric_ranges(
                    first.observer,
                    first_direction,
                    third.observer,
                    third_direction,
                )?;
                rho1 = reset_1;
                rho3 = reset_3;
                stopping = 1.0;
            }
        }
        iterations += 1;
    }
    if !on_line && stopping.abs() > GOODING_RANGE_TOLERANCE {
        return Err("Gooding range iteration did not converge");
    }

    let predicted = arrival(rho1, rho3)?;
    let rho2 = middle_direction.dot(predicted.sub(middle.observer));
    if !rho2.is_finite() {
        return Err("Gooding range iteration is singular");
    }
    let position_1 = first.observer.add(first_direction.scale(rho1));
    let position_2 = middle.observer.add(middle_direction.scale(rho2));
    let position_3 = third.observer.add(third_direction.scale(rho3));
    let velocity = gibbs_velocity(position_1, position_2, position_3, gravitational_parameter)?;
    if !finite_vector(position_2) || !finite_vector(velocity) {
        return Err("Gooding geometry is singular");
    }
    Ok(OrbitState {
        position: position_2,
        velocity,
    })
}

fn optical_residuals<Propagator>(
    state: OrbitState,
    epoch: f64,
    observations: &[LineOfSight],
    bases: &[(Vector3, Vector3)],
    propagate: &Propagator,
) -> Result<Vec<f64>, &'static str>
where
    Propagator: Fn(Vector3, Vector3, f64) -> Result<OrbitState, &'static str>,
{
    let mut residual = Vec::with_capacity(observations.len() * 2);
    for (index, sight) in observations.iter().enumerate() {
        let dt = sight.time - epoch;
        let arrived = if dt.abs() < 1.0e-14 {
            state
        } else {
            propagate(state.position, state.velocity, dt)?
        };
        let relative = arrived.position.sub(sight.observer);
        let range = relative.norm();
        if !(range > 0.0) || !range.is_finite() {
            return Err("Modified Gooding sight meets the observer");
        }
        residual.push(bases[index].0.dot(relative) / range);
        residual.push(bases[index].1.dot(relative) / range);
    }
    Ok(residual)
}

/// Gooding ranges, then a Gauss–Newton correction of the six-element state.
///
/// `observations` has at least three sights in increasing time. The initial
/// ranges belong to the first and last sights. The propagator is the same
/// callback Gooding uses to place the Lambert arc, and it must accept a
/// negative step. The returned state is at the middle sight.
pub fn modified_gooding<Propagator>(
    observations: &[LineOfSight],
    range_first: f64,
    range_last: f64,
    gravitational_parameter: f64,
    short_path: bool,
    revolutions: i32,
    propagate: Propagator,
) -> Result<OrbitState, &'static str>
where
    Propagator: Fn(Vector3, Vector3, f64) -> Result<OrbitState, &'static str>,
{
    if observations.len() < 3 {
        return Err("Modified Gooding needs three lines of sight");
    }
    let middle_index = observations.len() / 2;
    let initial = gooding(
        observations[0],
        observations[middle_index],
        observations[observations.len() - 1],
        range_first,
        range_last,
        gravitational_parameter,
        short_path,
        revolutions,
        &propagate,
    )?;
    let epoch = observations[middle_index].time;
    let mut bases = Vec::with_capacity(observations.len());
    for sight in observations {
        let direction = unit_vector(sight.direction, "Gooding line of sight is singular")?;
        bases.push(perpendicular_basis(direction)?);
    }
    let mut state = initial;
    for _ in 0..25 {
        let residual = optical_residuals(state, epoch, observations, &bases, &propagate)?;
        let rms = root_mean_square(&residual);
        if !rms.is_finite() {
            return Err("Modified Gooding residual is singular");
        }
        if rms < 1.0e-10 {
            return Ok(state);
        }
        let mut jacobian = vec![[0.0; 6]; residual.len()];
        for column in 0..6 {
            let value = state_component(state, column);
            let step = 1.0e-6 * value.abs().max(1.0);
            let mut perturbed = state;
            set_state_component(&mut perturbed, column, value + step);
            let high = optical_residuals(perturbed, epoch, observations, &bases, &propagate)?;
            for row in 0..residual.len() {
                jacobian[row][column] = (high[row] - residual[row]) / step;
            }
        }
        let mut normal = [[0.0; 6]; 6];
        let mut right_hand = [0.0; 6];
        for (row, residual_value) in residual.iter().enumerate() {
            for i in 0..6 {
                right_hand[i] += jacobian[row][i] * residual_value;
                for k in 0..6 {
                    normal[i][k] += jacobian[row][i] * jacobian[row][k];
                }
            }
        }
        let correction = solve_6(&mut normal, &mut right_hand)?;
        let mut scale = 1.0;
        let mut improved = false;
        for _ in 0..8 {
            let mut trial = state;
            for index in 0..6 {
                let updated = state_component(state, index) - scale * correction[index];
                set_state_component(&mut trial, index, updated);
            }
            if !finite_vector(trial.position) || !finite_vector(trial.velocity) {
                scale *= 0.5;
                continue;
            }
            let trial_residual = optical_residuals(trial, epoch, observations, &bases, &propagate)?;
            if root_mean_square(&trial_residual) <= rms {
                let mut step_norm = 0.0;
                for value in correction {
                    step_norm += value * value;
                }
                state = trial;
                improved = true;
                if step_norm.sqrt() * scale < 1.0e-12 {
                    return Ok(state);
                }
                break;
            }
            scale *= 0.5;
        }
        if !improved {
            return Err("Modified Gooding differential correction did not converge");
        }
    }
    Err("Modified Gooding differential correction did not converge")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stumpff_c(z: f64) -> f64 {
        if z.abs() < 1.0e-4 {
            return 0.5 - z / 24.0 + z * z / 720.0 - z * z * z / 40320.0;
        }
        if z > 0.0 {
            let root = z.sqrt();
            return (1.0 - root.cos()) / z;
        }
        let root = (-z).sqrt();
        (root.cosh() - 1.0) / -z
    }

    fn stumpff_s(z: f64) -> f64 {
        if z.abs() < 1.0e-4 {
            return 1.0 / 6.0 - z / 120.0 + z * z / 5040.0 - z * z * z / 362880.0;
        }
        if z > 0.0 {
            let root = z.sqrt();
            return (root - root.sin()) / (root * z);
        }
        let root = (-z).sqrt();
        (root.sinh() - root) / (root * -z)
    }

    /// Two-body Kepler step in universal variables. Local to these tests.
    fn kepler_propagate(
        position: Vector3,
        velocity: Vector3,
        dt: f64,
        gravitational_parameter: f64,
    ) -> Result<OrbitState, &'static str> {
        if dt.abs() < 1.0e-14 {
            return Ok(OrbitState { position, velocity });
        }
        let radius_0 = position.norm();
        let speed_squared = velocity.dot(velocity);
        let radial_rate = position.dot(velocity);
        let alpha = 2.0 / radius_0 - speed_squared / gravitational_parameter;
        let sqrt_mu = gravitational_parameter.sqrt();
        let mut chi = if alpha > 0.0 {
            sqrt_mu * dt * alpha
        } else {
            sqrt_mu * dt / radius_0
        };
        for _ in 0..60 {
            let z = alpha * chi * chi;
            let c = stumpff_c(z);
            let s = stumpff_s(z);
            let chi_squared = chi * chi;
            let value = radial_rate / sqrt_mu * chi_squared * c
                + (1.0 - alpha * radius_0) * chi_squared * chi * s
                + radius_0 * chi
                - sqrt_mu * dt;
            let derivative = radial_rate / sqrt_mu * chi * (1.0 - alpha * chi_squared * s)
                + (1.0 - alpha * radius_0) * chi_squared * c
                + radius_0;
            if derivative == 0.0 {
                return Err("Kepler iteration is singular");
            }
            let step = value / derivative;
            chi -= step;
            if step.abs() < 1.0e-14 {
                break;
            }
        }
        let z = alpha * chi * chi;
        let c = stumpff_c(z);
        let s = stumpff_s(z);
        let chi_squared = chi * chi;
        let f_lagrange = 1.0 - chi_squared / radius_0 * c;
        let g_lagrange = dt - chi_squared * chi / sqrt_mu * s;
        let new_position = position.scale(f_lagrange).add(velocity.scale(g_lagrange));
        let radius = new_position.norm();
        if !(radius > 0.0) {
            return Err("Kepler position is singular");
        }
        let f_dot = sqrt_mu / (radius * radius_0) * chi * (alpha * chi_squared * s - 1.0);
        let g_dot = 1.0 - chi_squared / radius * c;
        let new_velocity = position.scale(f_dot).add(velocity.scale(g_dot));
        Ok(OrbitState {
            position: new_position,
            velocity: new_velocity,
        })
    }

    fn propagate_mu(
        gravitational_parameter: f64,
    ) -> impl Fn(Vector3, Vector3, f64) -> Result<OrbitState, &'static str> {
        move |position, velocity, dt| {
            kepler_propagate(position, velocity, dt, gravitational_parameter)
        }
    }

    #[test]
    fn lambert_quarter_circle_matches_circular_velocity() {
        // Unit circular orbit in the xy plane, μ = 1, radius 1.
        // Departure (1, 0, 0), arrival (0, 1, 0): a 90° short arc flown in π/2.
        // The circular departure velocity is (0, 1, 0).
        let start = Vector3::new(1.0, 0.0, 0.0);
        let finish = Vector3::new(0.0, 1.0, 0.0);
        let velocity = lambert_departure_velocity(start, finish, PI / 2.0, 1.0, true, 0).unwrap();
        assert!(velocity.x.abs() < 1.0e-8);
        assert!((velocity.y - 1.0).abs() < 1.0e-8);
        assert!(velocity.z.abs() < 1.0e-8);
        let angular_momentum = start.cross(velocity);
        assert!(angular_momentum.z > 0.0);
    }

    #[test]
    fn lambert_long_way_reverses_angular_momentum() {
        // Same two positions. The long arc is 270° and takes 3π/2.
        // Departure velocity is (0, −1, 0), so hz changes sign.
        let start = Vector3::new(1.0, 0.0, 0.0);
        let finish = Vector3::new(0.0, 1.0, 0.0);
        let short = lambert_departure_velocity(start, finish, PI / 2.0, 1.0, true, 0).unwrap();
        let long = lambert_departure_velocity(start, finish, 3.0 * PI / 2.0, 1.0, false, 0).unwrap();
        assert!(long.x.abs() < 1.0e-8);
        assert!((long.y + 1.0).abs() < 1.0e-8);
        assert!(long.z.abs() < 1.0e-8);
        let short_momentum = start.cross(short);
        let long_momentum = start.cross(long);
        assert!(short_momentum.z > 0.0);
        assert!(long_momentum.z < 0.0);
        assert!((short_momentum.z + long_momentum.z).abs() < 1.0e-8);
    }

    #[test]
    fn lambert_elliptic_periapsis_to_eccentric_anomaly() {
        // Ellipse a = 3/2, e = 1/3, μ = 1, periapsis on +x.
        // The second position is the perifocal point at eccentric anomaly 1 rad.
        let semimajor = 1.5;
        let eccentricity = 1.0 / 3.0;
        let anomaly = 1.0_f64;
        let mu = 1.0;
        let finish = Vector3::new(
            semimajor * (anomaly.cos() - eccentricity),
            semimajor * (1.0 - eccentricity * eccentricity).sqrt() * anomaly.sin(),
            0.0,
        );
        let mean = anomaly - eccentricity * anomaly.sin();
        let time = mean / (mu / semimajor.powi(3)).sqrt();
        let start = Vector3::new(semimajor * (1.0 - eccentricity), 0.0, 0.0);
        let velocity = lambert_departure_velocity(start, finish, time, mu, true, 0).unwrap();
        let periapsis_speed = (mu * (1.0 + eccentricity) / (semimajor * (1.0 - eccentricity))).sqrt();
        assert!(velocity.x.abs() < 1.0e-8);
        assert!((velocity.y - periapsis_speed).abs() < 1.0e-8);
        assert!(velocity.z.abs() < 1.0e-8);
    }

    #[test]
    fn lambert_rejects_zero_time_and_identical_positions() {
        let start = Vector3::new(1.0, 0.0, 0.0);
        let finish = Vector3::new(0.0, 1.0, 0.0);
        assert!(lambert_departure_velocity(start, finish, 0.0, 1.0, true, 0).is_err());
        assert!(lambert_departure_velocity(start, start, PI / 2.0, 1.0, true, 0).is_err());
    }

    #[test]
    fn herrick_gibbs_twenty_degree_circular_arc() {
        // Unit circular orbit, μ = 1, r = 1, true anomalies −20°, 0°, +20°.
        // The four-term truncation leaves an O(Δθ⁴) error of about 2.87e-4.
        let angle = 20.0 * PI / 180.0;
        let first = Vector3::new(angle.cos(), -angle.sin(), 0.0);
        let middle = Vector3::new(1.0, 0.0, 0.0);
        let third = Vector3::new(angle.cos(), angle.sin(), 0.0);
        let velocity = herrick_gibbs_velocity(first, middle, third, -angle, 0.0, angle, 1.0).unwrap();
        let error = velocity.sub(Vector3::new(0.0, 1.0, 0.0)).norm();
        assert!(error < 3.0e-4, "middle velocity error {error}");
        assert!(velocity.x.abs() < 1.0e-12);
        assert!(velocity.z.abs() < 1.0e-12);
    }

    #[test]
    fn herrick_gibbs_two_degree_arc_meets_one_e_minus_6() {
        // Same circular orbit, true anomalies −2°, 0°, +2°. The truncation
        // is then small enough that the middle velocity matches to 1e-6.
        let angle = 2.0 * PI / 180.0;
        let first = Vector3::new(angle.cos(), -angle.sin(), 0.0);
        let middle = Vector3::new(1.0, 0.0, 0.0);
        let third = Vector3::new(angle.cos(), angle.sin(), 0.0);
        let velocity = herrick_gibbs_velocity(first, middle, third, -angle, 0.0, angle, 1.0).unwrap();
        let error = velocity.sub(Vector3::new(0.0, 1.0, 0.0)).norm();
        assert!(error < 1.0e-6, "middle velocity error {error}");
    }

    #[test]
    fn herrick_gibbs_rejects_a_noncoplanar_triple() {
        let result = herrick_gibbs_velocity(
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
            Vector3::new(0.0, 0.0, 1.0),
            0.0,
            1.0,
            2.0,
            1.0,
        );
        assert!(result.is_err());
    }

    fn circular_sights() -> (Vec<LineOfSight>, Vec<Vector3>, f64, f64) {
        // Unit circular orbit in the xy plane, μ = 1. Observer is offset from
        // the origin, so each sight is an angles-only direction, not a radius.
        let times: [f64; 3] = [-0.4, 0.15, 0.7];
        let observer = Vector3::new(0.2, -0.15, 0.05);
        let mut sights = Vec::new();
        let mut positions = Vec::new();
        let mut ranges = Vec::new();
        for time in times {
            let position = Vector3::new(time.cos(), time.sin(), 0.0);
            let offset = position.sub(observer);
            let range = offset.norm();
            sights.push(LineOfSight {
                time,
                observer,
                direction: offset.scale(1.0 / range),
            });
            positions.push(position);
            ranges.push(range);
        }
        (sights, positions, ranges[0], ranges[2])
    }

    #[test]
    fn gooding_recovers_the_middle_position() {
        let (sights, positions, range_first, range_last) = circular_sights();
        let propagate = propagate_mu(1.0);
        let solved = gooding(
            sights[0],
            sights[1],
            sights[2],
            range_first * 1.15,
            range_last * 0.85,
            1.0,
            true,
            0,
            propagate,
        )
        .unwrap();
        let error = solved.position.sub(positions[1]).norm();
        assert!(error < 1.0e-8, "middle position error {error}");
    }

    #[test]
    fn modified_gooding_recovers_the_middle_position() {
        let (sights, positions, range_first, range_last) = circular_sights();
        let propagate = propagate_mu(1.0);
        let solved = modified_gooding(
            &sights,
            range_first * 1.15,
            range_last * 0.85,
            1.0,
            true,
            0,
            propagate,
        )
        .unwrap();
        let error = solved.position.sub(positions[1]).norm();
        assert!(error < 1.0e-8, "middle position error {error}");
    }
}
