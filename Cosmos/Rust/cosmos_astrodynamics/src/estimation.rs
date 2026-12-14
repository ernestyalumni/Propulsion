//! Observations and batch orbit determination.
//!
//! Angles are radians. Length and time are the caller's units.
//! The measurement weight is `W = diag(1/σ²)`. It is not a covariance.
//! The covariance of a measurement is `diag(σ²)`, and `W` is its inverse.

use crate::covariance::{self, CovarianceFrame, StateCovariance};
use crate::Vector3;

use std::f64::consts::PI;

/// Geocentric or topocentric right ascension and declination, with rates.
#[derive(Clone, Copy, Debug)]
pub struct Radec {
    pub right_ascension: f64,
    pub declination: f64,
    pub range: f64,
    pub right_ascension_rate: f64,
    pub declination_rate: f64,
    pub range_rate: f64,
}

/// Range, azimuth, and elevation in the south-east-zenith frame.
/// Azimuth increases from north toward east.
#[derive(Clone, Copy, Debug)]
pub struct Razel {
    pub range: f64,
    pub azimuth: f64,
    pub elevation: f64,
    pub range_rate: f64,
    pub azimuth_rate: f64,
    pub elevation_rate: f64,
}

/// One weighted observation. `weight` is the diagonal of `W = diag(1/σ²)`.
#[derive(Clone, Debug)]
pub struct WeightedObservation {
    pub epoch: f64,
    pub observed: Vec<f64>,
    pub weight: Vec<f64>,
    /// Empty means every component is not an angle. Otherwise one flag per component.
    pub angular: Vec<bool>,
}

#[derive(Clone, Copy, Debug)]
pub struct BatchOptions {
    /// Forward-difference step, in the caller's length unit for every state component.
    pub step: f64,
    /// Stop when the relative weighted-RMS change is at most this value.
    pub rms_tolerance: f64,
    pub max_iterations: usize,
}

impl Default for BatchOptions {
    fn default() -> Self {
        Self {
            step: 1.0e-5,
            rms_tolerance: 1.0e-6,
            max_iterations: 250,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BatchEstimate {
    pub state: [f64; 6],
    pub covariance: StateCovariance,
    pub weighted_rms: f64,
    pub iterations: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct GaussNewtonOptions {
    pub step: f64,
    /// Stop when the length of the correction is at most this value.
    pub correction_tolerance: f64,
    pub max_iterations: usize,
}

impl Default for GaussNewtonOptions {
    fn default() -> Self {
        Self {
            step: 1.0e-5,
            correction_tolerance: 1.0e-6,
            max_iterations: 250,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GaussNewtonSolution<const N: usize> {
    pub parameters: [f64; N],
    pub rms: f64,
    pub iterations: usize,
}

/// Parameter 6 is the inverse ballistic coefficient. Parameter 7 is the
/// inverse area-to-mass ratio used for radiation. Batch least squares does
/// not estimate either one.
pub type ForceAugmentedState = [f64; 8];

/// Diagonal entries of the measurement covariance, `σ²`.
pub fn measurement_variance(sigmas: &[f64]) -> Result<Vec<f64>, &'static str> {
    let mut variance = Vec::with_capacity(sigmas.len());
    for sigma in sigmas {
        if !sigma.is_finite() {
            return Err("measurement sigma is not finite");
        }
        variance.push(sigma * sigma);
    }
    Ok(variance)
}

/// Diagonal of the weight `W = diag(1/σ²)`.
pub fn diagonal_weight(sigmas: &[f64]) -> Result<Vec<f64>, &'static str> {
    let mut weight = Vec::with_capacity(sigmas.len());
    for sigma in sigmas {
        if !(sigma.is_finite() && *sigma > 0.0) {
            return Err("measurement sigma must be positive");
        }
        weight.push(1.0 / (sigma * sigma));
    }
    Ok(weight)
}

pub fn geocentric_radec(position: Vector3, velocity: Vector3) -> Result<Radec, &'static str> {
    line_of_sight_radec(position, velocity)
}

/// Topocentric angles of `position - site_position` and `velocity - site_velocity`.
pub fn topocentric_radec(
    position: Vector3,
    velocity: Vector3,
    site_position: Vector3,
    site_velocity: Vector3,
) -> Result<Radec, &'static str> {
    line_of_sight_radec(position.sub(site_position), velocity.sub(site_velocity))
}

/// Earth-fixed satellite-minus-site vector and Earth-fixed velocity, at a
/// geodetic site. Latitude and longitude are radians.
pub fn razel_from_ecef(
    satellite_minus_site: Vector3,
    earth_fixed_velocity: Vector3,
    latitude: f64,
    longitude: f64,
) -> Result<Razel, &'static str> {
    let position = south_east_zenith(satellite_minus_site, latitude, longitude);
    let velocity = south_east_zenith(earth_fixed_velocity, latitude, longitude);
    razel_from_south_east_zenith(
        position.x,
        position.y,
        position.z,
        velocity.x,
        velocity.y,
        velocity.z,
    )
}

/// `south`, `east`, and `zenith` are the south-east-zenith components.
/// Azimuth is `atan2(-east, south) + π`. Elevation is `asin(zenith / range)`.
pub fn razel_from_south_east_zenith(
    south: f64,
    east: f64,
    zenith: f64,
    south_rate: f64,
    east_rate: f64,
    zenith_rate: f64,
) -> Result<Razel, &'static str> {
    let range_squared = south * south + east * east + zenith * zenith;
    let range = range_squared.sqrt();
    if !(range > 0.0) {
        return Err("range is singular");
    }
    let horizontal_squared = south * south + east * east;
    let horizontal = horizontal_squared.sqrt();
    let elevation = (zenith / range).clamp(-1.0, 1.0).asin();
    let range_rate = (south * south_rate + east * east_rate + zenith * zenith_rate) / range;
    let (azimuth, azimuth_rate, elevation_rate) = if horizontal > 0.0 {
        let azimuth = (-east).atan2(south) + PI;
        let azimuth_rate =
            (south_rate * east - east_rate * south) / horizontal_squared;
        let elevation_rate = (zenith_rate - range_rate * elevation.sin()) / horizontal;
        (azimuth, azimuth_rate, elevation_rate)
    } else if south_rate.abs() > 0.0 || east_rate.abs() > 0.0 {
        return Err("azimuth rate is singular");
    } else {
        ((-east_rate).atan2(south_rate) + PI, 0.0, 0.0)
    };
    Ok(Razel {
        range,
        azimuth: wrap_two_pi(azimuth),
        elevation,
        range_rate,
        azimuth_rate,
        elevation_rate,
    })
}

/// Batch least squares for a 6-vector epoch state.
///
/// `propagate(epoch_state, time)` returns the state at `time`.
/// `predict(state_at_time, observation_index)` returns the model measurement.
/// The update is `Aᵀ W A Δx = Aᵀ W b` with `b = observed - predicted`.
/// The Jacobian is a forward difference. There is no drag or reflectivity parameter.
pub fn batch_least_squares<Propagate, Predict>(
    initial_state: [f64; 6],
    observations: &[WeightedObservation],
    propagate: Propagate,
    predict: Predict,
    options: BatchOptions,
) -> Result<BatchEstimate, &'static str>
where
    Propagate: Fn([f64; 6], f64) -> [f64; 6],
    Predict: Fn([f64; 6], usize) -> Vec<f64>,
{
    if observations.is_empty() {
        return Err("no observations");
    }
    if !(options.step > 0.0) || !options.step.is_finite() {
        return Err("difference step must be positive");
    }
    if options.max_iterations == 0 {
        return Err("iteration limit must be positive");
    }
    let mut state = initial_state;
    let mut weighted_rms = f64::INFINITY;
    let mut normal = [0.0; 36];
    let mut iterations = 0;
    for _ in 0..options.max_iterations {
        iterations += 1;
        normal = [0.0; 36];
        let mut information = [0.0; 6];
        let mut weighted_square = 0.0;
        let mut measurement_count = 0usize;
        for (index, observation) in observations.iter().enumerate() {
            let length = observation.observed.len();
            if length == 0 || observation.weight.len() != length {
                return Err("observation weight");
            }
            if !observation.angular.is_empty() && observation.angular.len() != length {
                return Err("observation angle flags");
            }
            let predicted = predict(propagate(state, observation.epoch), index);
            if predicted.len() != length {
                return Err("predicted measurement length");
            }
            let mut residual = vec![0.0; length];
            for component in 0..length {
                if !observation.weight[component].is_finite() || observation.weight[component] < 0.0
                {
                    return Err("observation weight");
                }
                let difference = observation.observed[component] - predicted[component];
                residual[component] = if angle_component(observation, component) {
                    wrap_signed(difference)
                } else {
                    difference
                };
                weighted_square +=
                    observation.weight[component] * residual[component] * residual[component];
            }
            measurement_count += length;
            let mut jacobian = vec![0.0; length * 6];
            for column in 0..6 {
                let mut perturbed = state;
                perturbed[column] += options.step;
                let high = predict(propagate(perturbed, observation.epoch), index);
                if high.len() != length {
                    return Err("predicted measurement length");
                }
                for component in 0..length {
                    let difference = high[component] - predicted[component];
                    let slope = if angle_component(observation, component) {
                        wrap_signed(difference)
                    } else {
                        difference
                    };
                    jacobian[component * 6 + column] = slope / options.step;
                }
            }
            for row in 0..6 {
                for component in 0..length {
                    let weighted_row =
                        jacobian[component * 6 + row] * observation.weight[component];
                    information[row] += weighted_row * residual[component];
                    for column in 0..6 {
                        normal[row * 6 + column] +=
                            weighted_row * jacobian[component * 6 + column];
                    }
                }
            }
        }
        if measurement_count == 0 {
            return Err("no observations");
        }
        let new_weighted_rms = (weighted_square / measurement_count as f64).sqrt();
        let stop = if weighted_rms.is_finite() {
            if weighted_rms > 0.0 {
                ((weighted_rms - new_weighted_rms) / weighted_rms).abs() <= options.rms_tolerance
            } else {
                true
            }
        } else {
            false
        };
        let correction = covariance::solve_linear(&normal, &information, 6)?;
        for index in 0..6 {
            state[index] += correction[index];
            if !state[index].is_finite() {
                return Err("state correction is not finite");
            }
        }
        weighted_rms = new_weighted_rms;
        if stop {
            break;
        }
    }
    Ok(BatchEstimate {
        state,
        covariance: StateCovariance {
            matrix: covariance::symmetric_pseudoinverse(&normal),
            frame: CovarianceFrame::Inertial,
        },
        weighted_rms,
        iterations,
    })
}

/// Gauss-Newton correction of `residual(parameters) = 0`.
/// The Jacobian is a forward difference. The step is `x := x - J⁺ r`.
/// `N = 8` may carry an inverse ballistic coefficient and an inverse
/// area-to-mass ratio in the last two entries. `N = 6` is the state alone.
pub fn gauss_newton<const N: usize, Residual>(
    initial: [f64; N],
    residual: Residual,
    options: GaussNewtonOptions,
) -> Result<GaussNewtonSolution<N>, &'static str>
where
    Residual: Fn(&[f64; N]) -> Vec<f64>,
{
    if N == 0 {
        return Err("no parameters");
    }
    if !(options.step > 0.0) || !options.step.is_finite() {
        return Err("difference step must be positive");
    }
    if options.max_iterations == 0 {
        return Err("iteration limit must be positive");
    }
    let mut parameters = initial;
    let mut previous_rms = f64::INFINITY;
    let mut scale = 1.0;
    let mut iterations = 0;
    let mut halvings = 0;
    while iterations < options.max_iterations {
        let value = residual(&parameters);
        if value.is_empty() {
            return Err("residual is empty");
        }
        let rows = value.len();
        let mut jacobian = vec![0.0; rows * N];
        for column in 0..N {
            let mut perturbed = parameters;
            perturbed[column] += options.step;
            let high = residual(&perturbed);
            if high.len() != rows {
                return Err("residual length changed");
            }
            for row in 0..rows {
                jacobian[row * N + column] = (high[row] - value[row]) / options.step;
            }
        }
        let mut gram = vec![0.0; N * N];
        let mut right_hand = vec![0.0; N];
        for row in 0..rows {
            for left in 0..N {
                let entry = jacobian[row * N + left];
                right_hand[left] += entry * value[row];
                for right in 0..N {
                    gram[left * N + right] += entry * jacobian[row * N + right];
                }
            }
        }
        let step = covariance::solve_linear(&gram, &right_hand, N)?;
        let mut length = 0.0;
        let mut updated = parameters;
        for index in 0..N {
            let change = scale * step[index];
            length += change * change;
            updated[index] -= change;
            if !updated[index].is_finite() {
                return Err("state correction is not finite");
            }
        }
        length = length.sqrt();
        let updated_residual = residual(&updated);
        if updated_residual.len() != rows {
            return Err("residual length changed");
        }
        let rms = root_mean_square(&updated_residual);
        if rms > previous_rms && scale > 1.0e-12 {
            scale *= 0.5;
            halvings += 1;
            if halvings > 40 {
                return Err("line search failed");
            }
            continue;
        }
        iterations += 1;
        parameters = updated;
        previous_rms = rms;
        if length <= options.correction_tolerance {
            return Ok(GaussNewtonSolution {
                parameters,
                rms,
                iterations,
            });
        }
    }
    Ok(GaussNewtonSolution {
        parameters,
        rms: previous_rms,
        iterations,
    })
}

fn line_of_sight_radec(position: Vector3, velocity: Vector3) -> Result<Radec, &'static str> {
    let range = position.norm();
    if !(range > 0.0) {
        return Err("line of sight is singular");
    }
    let horizontal_squared = position.x * position.x + position.y * position.y;
    let horizontal = horizontal_squared.sqrt();
    let declination = (position.z / range).clamp(-1.0, 1.0).asin();
    let range_rate = position.dot(velocity) / range;
    let (right_ascension, right_ascension_rate, declination_rate) = if horizontal > 0.0 {
        let right_ascension = position.y.atan2(position.x);
        let right_ascension_rate =
            (position.x * velocity.y - position.y * velocity.x) / horizontal_squared;
        let declination_rate =
            (velocity.z - range_rate * declination.sin()) / horizontal;
        (right_ascension, right_ascension_rate, declination_rate)
    } else if velocity.x.abs() > 0.0 || velocity.y.abs() > 0.0 {
        return Err("right ascension rate is singular");
    } else {
        let declination_rate_numerator = velocity.z - range_rate * declination.sin();
        if declination_rate_numerator.abs() > 1.0e-12 * (1.0 + velocity.z.abs()) {
            return Err("declination rate is singular");
        }
        (velocity.y.atan2(velocity.x), 0.0, 0.0)
    };
    Ok(Radec {
        right_ascension,
        declination,
        range,
        right_ascension_rate,
        declination_rate,
        range_rate,
    })
}

fn south_east_zenith(earth_fixed: Vector3, latitude: f64, longitude: f64) -> Vector3 {
    let turned = rotate_z(earth_fixed, longitude);
    rotate_y(turned, PI / 2.0 - latitude)
}

fn rotate_z(vector: Vector3, angle: f64) -> Vector3 {
    let (cosine, sine) = (angle.cos(), angle.sin());
    Vector3::new(
        cosine * vector.x + sine * vector.y,
        -sine * vector.x + cosine * vector.y,
        vector.z,
    )
}

fn rotate_y(vector: Vector3, angle: f64) -> Vector3 {
    let (cosine, sine) = (angle.cos(), angle.sin());
    Vector3::new(
        cosine * vector.x - sine * vector.z,
        vector.y,
        sine * vector.x + cosine * vector.z,
    )
}

fn angle_component(observation: &WeightedObservation, component: usize) -> bool {
    observation
        .angular
        .get(component)
        .copied()
        .unwrap_or(false)
}

fn wrap_signed(angle: f64) -> f64 {
    angle.sin().atan2(angle.cos())
}

fn wrap_two_pi(angle: f64) -> f64 {
    angle.rem_euclid(2.0 * PI)
}

fn root_mean_square(residual: &[f64]) -> f64 {
    let mut square = 0.0;
    for value in residual {
        square += value * value;
    }
    (square / residual.len() as f64).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn linear_measurement(state: &[f64; 6]) -> Vec<f64> {
        (0..6)
            .map(|index| 1.5 * state[index] + 0.25 * state[(index + 2) % 6])
            .collect()
    }

    #[test]
    fn weight_is_the_inverse_of_measurement_variance() {
        let variance = measurement_variance(&[2.0]).unwrap();
        let weight = diagonal_weight(&[2.0]).unwrap();
        assert!((variance[0] - 4.0).abs() < 1e-15);
        assert!((weight[0] - 0.25).abs() < 1e-15);
        assert!((variance[0] * weight[0] - 1.0).abs() < 1e-15);
    }

    #[test]
    fn geocentric_angles_of_the_axes() {
        let x_axis = geocentric_radec(Vector3::new(1.0, 0.0, 0.0), Vector3::zero()).unwrap();
        assert!(x_axis.right_ascension.abs() < 1e-15);
        assert!(x_axis.declination.abs() < 1e-15);
        let y_axis = geocentric_radec(Vector3::new(0.0, 1.0, 0.0), Vector3::zero()).unwrap();
        assert!((y_axis.right_ascension - PI / 2.0).abs() < 1e-15);
        assert!(y_axis.declination.abs() < 1e-15);
        let pole = geocentric_radec(Vector3::new(0.0, 0.0, 2.0), Vector3::zero()).unwrap();
        assert!((pole.declination - PI / 2.0).abs() < 1e-15);
    }

    #[test]
    fn geocentric_rate_of_a_unit_circular_motion() {
        let observation =
            geocentric_radec(Vector3::new(1.0, 0.0, 0.0), Vector3::new(0.0, 1.0, 0.0)).unwrap();
        assert!((observation.right_ascension_rate - 1.0).abs() < 1e-15);
        assert!(observation.declination_rate.abs() < 1e-15);
        assert!(observation.range_rate.abs() < 1e-15);
    }

    #[test]
    fn topocentric_angles_subtract_the_site() {
        let site = Vector3::new(1.0, 0.0, 0.0);
        let site_velocity = Vector3::new(0.0, 0.0, 0.4);
        let observation = topocentric_radec(
            Vector3::new(2.0, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.4),
            site,
            site_velocity,
        )
        .unwrap();
        assert!(observation.right_ascension.abs() < 1e-15);
        assert!(observation.declination.abs() < 1e-15);
        assert!((observation.right_ascension_rate - 1.0).abs() < 1e-15);
        assert!(observation.declination_rate.abs() < 1e-15);
    }

    #[test]
    fn razel_overhead_and_due_east() {
        let overhead = razel_from_ecef(Vector3::new(2.0, 0.0, 0.0), Vector3::zero(), 0.0, 0.0)
            .unwrap();
        assert!((overhead.elevation - PI / 2.0).abs() < 1e-15);
        assert!((overhead.range - 2.0).abs() < 1e-15);
        let east = razel_from_ecef(Vector3::new(0.0, 3.0, 0.0), Vector3::zero(), 0.0, 0.0)
            .unwrap();
        assert!((east.azimuth - PI / 2.0).abs() < 1e-15);
        assert!(east.elevation.abs() < 1e-15);
        let sez = razel_from_south_east_zenith(0.0, 3.0, 0.0, 0.0, 0.0, 0.0).unwrap();
        assert!((sez.azimuth - PI / 2.0).abs() < 1e-15);
        assert!(sez.elevation.abs() < 1e-15);
    }

    #[test]
    fn batch_recovers_a_linear_observation_model() {
        let truth = [1.0, -2.0, 0.5, 0.25, -0.5, 0.125];
        let observed = linear_measurement(&truth);
        let observation = WeightedObservation {
            epoch: 0.0,
            observed,
            weight: diagonal_weight(&[1.0, 0.5, 1.0, 2.0, 1.0, 0.5]).unwrap(),
            angular: Vec::new(),
        };
        let estimate = batch_least_squares(
            [0.0; 6],
            &[observation],
            |state, _time| state,
            |state, _index| linear_measurement(&state),
            BatchOptions {
                max_iterations: 25,
                ..BatchOptions::default()
            },
        )
        .unwrap();
        for index in 0..6 {
            assert!(
                (estimate.state[index] - truth[index]).abs() < 1e-8,
                "component {index}: {} vs {}",
                estimate.state[index],
                truth[index]
            );
        }
    }

    #[test]
    fn batch_weight_changes_a_scalar_average() {
        let observations = [
            WeightedObservation {
                epoch: 0.0,
                observed: vec![0.0],
                weight: vec![1.0],
                angular: Vec::new(),
            },
            WeightedObservation {
                epoch: 1.0,
                observed: vec![3.0],
                weight: vec![3.0],
                angular: Vec::new(),
            },
        ];
        let estimate = batch_least_squares(
            [0.0; 6],
            &observations,
            |state, _time| state,
            |state, _index| vec![state[0]],
            BatchOptions {
                max_iterations: 25,
                ..BatchOptions::default()
            },
        )
        .unwrap();
        assert!((estimate.state[0] - 2.25).abs() < 1e-8);
        for value in &estimate.state[1..] {
            assert!(value.abs() < 1e-8);
        }
    }

    #[test]
    fn batch_recovers_a_stationary_position() {
        let position = [4.0, -5.0, 6.0];
        let mut observations = Vec::new();
        for epoch in [0.0, 10.0, 20.0] {
            observations.push(WeightedObservation {
                epoch,
                observed: position.to_vec(),
                weight: vec![1.0, 1.0, 1.0],
                angular: Vec::new(),
            });
        }
        let estimate = batch_least_squares(
            [0.5, -1.0, 2.0, 0.0, 0.0, 0.0],
            &observations,
            |state, _time| state,
            |state, _index| state[0..3].to_vec(),
            BatchOptions {
                max_iterations: 25,
                ..BatchOptions::default()
            },
        )
        .unwrap();
        for index in 0..3 {
            assert!((estimate.state[index] - position[index]).abs() < 1e-8);
        }
        for value in &estimate.state[3..] {
            assert!(value.abs() < 1e-8);
        }
        for index in 0..3 {
            assert!((estimate.covariance.matrix[index * 6 + index] - 1.0 / 3.0).abs() < 1e-8);
        }
    }

    #[test]
    fn gauss_newton_recovers_a_linear_state() {
        let truth = [1.0, -2.0, 0.5, 0.25, -0.75, 1.5];
        let target = linear_measurement(&truth);
        let solved = gauss_newton(
            [0.0; 6],
            |state| {
                linear_measurement(state)
                    .iter()
                    .zip(target.iter())
                    .map(|(predicted, observed)| predicted - observed)
                    .collect()
            },
            GaussNewtonOptions {
                correction_tolerance: 1.0e-12,
                max_iterations: 25,
                ..GaussNewtonOptions::default()
            },
        )
        .unwrap();
        for index in 0..6 {
            assert!((solved.parameters[index] - truth[index]).abs() < 1e-8);
        }
    }

    #[test]
    fn gauss_newton_can_correct_two_force_scalars() {
        let truth_state = [0.5, -0.25, 0.125, 0.0, 0.1, -0.1];
        let inverse_ballistic = 0.3;
        let inverse_area_to_mass = -0.2;
        let target = linear_measurement(&truth_state);
        let initial = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let solved = gauss_newton(
            initial,
            |parameters: &[f64; 8]| {
                let mut state = [0.0; 6];
                state.copy_from_slice(&parameters[..6]);
                let mut residual = linear_measurement(&state);
                for (component, observed) in residual.iter_mut().zip(target.iter()) {
                    *component -= observed;
                }
                residual.push(parameters[6] - inverse_ballistic);
                residual.push(parameters[7] - inverse_area_to_mass);
                residual
            },
            GaussNewtonOptions {
                correction_tolerance: 1.0e-12,
                max_iterations: 25,
                ..GaussNewtonOptions::default()
            },
        )
        .unwrap();
        for index in 0..6 {
            assert!((solved.parameters[index] - truth_state[index]).abs() < 1e-8);
        }
        assert!((solved.parameters[6] - inverse_ballistic).abs() < 1e-8);
        assert!((solved.parameters[7] - inverse_area_to_mass).abs() < 1e-8);
    }
}
