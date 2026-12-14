//! State covariance and sigma-point sampling.
//!
//! A state covariance is 6×6 and row-major. The frame is explicit:
//! inertial, earth-fixed, radial-in-track-cross-track, or equinoctial.
//! An equinoctial matrix stays equinoctial; it is not relabeled earth-fixed.

/// Dimension of a Cartesian state (position, then velocity).
pub const STATE_DIMENSION: usize = 6;

/// Entries in the lower triangle of a 6×6 matrix, including the diagonal.
pub const LOWER_TRIANGLE_LENGTH: usize = 21;

/// Unscented set for n = 6 and κ = 0: plus and minus each scaled column, no center.
pub const SIGMA_POINT_COUNT: usize = 12;

/// Each of the twelve sigma points has weight 1/12.
pub const SIGMA_POINT_WEIGHT: f64 = 1.0 / 12.0;

/// Smallest positive power of one half that does not change 1 when added to it.
/// State-covariance variances are floored at this value.
pub fn machine_epsilon() -> f64 {
    let mut epsilon = 1.0;
    while 1.0 + epsilon != 1.0 {
        epsilon *= 0.5;
    }
    epsilon
}

/// Frame in which a 6×6 state covariance is expressed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CovarianceFrame {
    Inertial,
    EarthFixed,
    Ric,
    Equinoctial,
}

/// 6×6 state covariance, row-major, with the frame it was written in.
#[derive(Clone, Copy, Debug)]
pub struct StateCovariance {
    pub matrix: [f64; 36],
    pub frame: CovarianceFrame,
}

impl StateCovariance {
    pub fn from_sigmas(
        sigmas: [f64; STATE_DIMENSION],
        frame: CovarianceFrame,
    ) -> Result<Self, &'static str> {
        let floor = machine_epsilon();
        let mut matrix = [0.0; 36];
        for (index, sigma) in sigmas.iter().enumerate() {
            if !sigma.is_finite() {
                return Err("covariance sigma is not finite");
            }
            matrix[index * STATE_DIMENSION + index] = (sigma * sigma).max(floor);
        }
        Ok(Self { matrix, frame })
    }

    /// `values` is the lower triangle in row-major order: row `i`, then columns `0..=i`.
    pub fn from_lower_triangle(
        values: [f64; LOWER_TRIANGLE_LENGTH],
        frame: CovarianceFrame,
    ) -> Result<Self, &'static str> {
        let mut matrix = [0.0; 36];
        let mut index = 0;
        for row in 0..STATE_DIMENSION {
            for column in 0..=row {
                let value = values[index];
                if !value.is_finite() {
                    return Err("covariance entry is not finite");
                }
                matrix[row * STATE_DIMENSION + column] = value;
                matrix[column * STATE_DIMENSION + row] = value;
                index += 1;
            }
        }
        Ok(Self { matrix, frame })
    }

    pub fn sigmas(self) -> [f64; STATE_DIMENSION] {
        let mut sigmas = [0.0; STATE_DIMENSION];
        for index in 0..STATE_DIMENSION {
            let variance = self.matrix[index * STATE_DIMENSION + index];
            sigmas[index] = variance.max(0.0).sqrt();
        }
        sigmas
    }

    /// `P' = T P Tᵀ` with `T = diag(R, R)` and `R` a 3×3 row-major rotation.
    /// `frame` is the caller's name for the destination. It is not inferred.
    pub fn rotate(self, rotation: &[f64; 9], frame: CovarianceFrame) -> Self {
        let mut product = [0.0; 36];
        for row in 0..STATE_DIMENSION {
            for column in 0..STATE_DIMENSION {
                let mut sum = 0.0;
                for inner in 0..STATE_DIMENSION {
                    sum += self.matrix[row * STATE_DIMENSION + inner]
                        * block_entry(rotation, column, inner);
                }
                product[row * STATE_DIMENSION + column] = sum;
            }
        }
        let mut matrix = [0.0; 36];
        for row in 0..STATE_DIMENSION {
            for column in 0..STATE_DIMENSION {
                let mut sum = 0.0;
                for inner in 0..STATE_DIMENSION {
                    sum += block_entry(rotation, row, inner)
                        * product[inner * STATE_DIMENSION + column];
                }
                matrix[row * STATE_DIMENSION + column] = sum;
            }
        }
        for row in 0..STATE_DIMENSION {
            for column in (row + 1)..STATE_DIMENSION {
                let average = 0.5
                    * (matrix[row * STATE_DIMENSION + column]
                        + matrix[column * STATE_DIMENSION + row]);
                matrix[row * STATE_DIMENSION + column] = average;
                matrix[column * STATE_DIMENSION + row] = average;
            }
        }
        Self { matrix, frame }
    }

    pub fn cholesky(self) -> Result<[f64; 36], &'static str> {
        let mut lower = [0.0; 36];
        for row in 0..STATE_DIMENSION {
            for column in 0..=row {
                let mut sum = 0.0;
                for inner in 0..column {
                    sum += lower[row * STATE_DIMENSION + inner]
                        * lower[column * STATE_DIMENSION + inner];
                }
                if row == column {
                    let diagonal = self.matrix[row * STATE_DIMENSION + row] - sum;
                    if !(diagonal > 0.0) {
                        return Err("covariance is not positive definite");
                    }
                    lower[row * STATE_DIMENSION + row] = diagonal.sqrt();
                } else {
                    let pivot = lower[column * STATE_DIMENSION + column];
                    if !(pivot > 0.0) {
                        return Err("covariance is not positive definite");
                    }
                    lower[row * STATE_DIMENSION + column] =
                        (self.matrix[row * STATE_DIMENSION + column] - sum) / pivot;
                }
            }
        }
        Ok(lower)
    }

    /// Twelve offsets: `sqrt(6) L` column, then its negative. No center point.
    pub fn sigma_points(self) -> Result<[[f64; STATE_DIMENSION]; SIGMA_POINT_COUNT], &'static str> {
        let lower = self.cholesky()?;
        let scale = (STATE_DIMENSION as f64).sqrt();
        let mut points = [[0.0; STATE_DIMENSION]; SIGMA_POINT_COUNT];
        for column in 0..STATE_DIMENSION {
            for row in 0..STATE_DIMENSION {
                let value = lower[row * STATE_DIMENSION + column] * scale;
                points[2 * column][row] = value;
                points[2 * column + 1][row] = -value;
            }
        }
        Ok(points)
    }
}

/// Rebuild a covariance from twelve samples. Each sample has weight 1/12.
pub fn covariance_from_sigma_points(
    points: &[[f64; STATE_DIMENSION]; SIGMA_POINT_COUNT],
    frame: CovarianceFrame,
) -> StateCovariance {
    let mut mean = [0.0; STATE_DIMENSION];
    for point in points {
        for index in 0..STATE_DIMENSION {
            mean[index] += point[index];
        }
    }
    for value in &mut mean {
        *value *= SIGMA_POINT_WEIGHT;
    }
    let mut matrix = [0.0; 36];
    for point in points {
        for row in 0..STATE_DIMENSION {
            let row_offset = point[row] - mean[row];
            for column in 0..STATE_DIMENSION {
                matrix[row * STATE_DIMENSION + column] +=
                    row_offset * (point[column] - mean[column]);
            }
        }
    }
    for value in &mut matrix {
        *value *= SIGMA_POINT_WEIGHT;
    }
    StateCovariance { matrix, frame }
}

fn block_entry(rotation: &[f64; 9], row: usize, column: usize) -> f64 {
    if row / 3 != column / 3 {
        return 0.0;
    }
    rotation[(row % 3) * 3 + (column % 3)]
}

/// Solve `matrix x = rhs`. A zero pivot with a zero residual fixes that unknown at 0.
pub(crate) fn solve_linear(matrix: &[f64], rhs: &[f64], dimension: usize) -> Result<Vec<f64>, &'static str> {
    if matrix.len() != dimension * dimension || rhs.len() != dimension || dimension == 0 {
        return Err("linear system dimensions");
    }
    let mut coefficients = matrix.to_vec();
    let mut residual = rhs.to_vec();
    let mut scale = 0.0_f64;
    for value in &coefficients {
        scale = scale.max(value.abs());
    }
    let pivot_limit = 1.0e-14 * scale.max(1.0);
    let residual_limit = 1.0e-8 * scale.max(1.0);
    for pivot_index in 0..dimension {
        let mut pivot_row = pivot_index;
        let mut pivot_abs = coefficients[pivot_index * dimension + pivot_index].abs();
        for row in (pivot_index + 1)..dimension {
            let value = coefficients[row * dimension + pivot_index].abs();
            if value > pivot_abs {
                pivot_abs = value;
                pivot_row = row;
            }
        }
        if pivot_abs <= pivot_limit {
            for row in pivot_index..dimension {
                if residual[row].abs() > residual_limit {
                    return Err("normal matrix is singular");
                }
            }
            for row in pivot_index..dimension {
                for column in 0..dimension {
                    coefficients[row * dimension + column] = 0.0;
                }
                coefficients[row * dimension + row] = 1.0;
                residual[row] = 0.0;
            }
            break;
        }
        if pivot_row != pivot_index {
            for column in 0..dimension {
                coefficients.swap(
                    pivot_index * dimension + column,
                    pivot_row * dimension + column,
                );
            }
            residual.swap(pivot_index, pivot_row);
        }
        let pivot = coefficients[pivot_index * dimension + pivot_index];
        for row in (pivot_index + 1)..dimension {
            let factor = coefficients[row * dimension + pivot_index] / pivot;
            for column in pivot_index..dimension {
                coefficients[row * dimension + column] -=
                    factor * coefficients[pivot_index * dimension + column];
            }
            residual[row] -= factor * residual[pivot_index];
        }
    }
    let mut solution = vec![0.0; dimension];
    for row in (0..dimension).rev() {
        let mut sum = residual[row];
        for column in (row + 1)..dimension {
            sum -= coefficients[row * dimension + column] * solution[column];
        }
        let pivot = coefficients[row * dimension + row];
        if pivot.abs() <= pivot_limit {
            if sum.abs() > residual_limit {
                return Err("normal matrix is singular");
            }
            solution[row] = 0.0;
        } else {
            solution[row] = sum / pivot;
        }
    }
    Ok(solution)
}

/// Moore-Penrose inverse of a symmetric 6×6 matrix via a Jacobi rotation.
pub(crate) fn symmetric_pseudoinverse(matrix: &[f64; 36]) -> [f64; 36] {
    const N: usize = STATE_DIMENSION;
    let mut factor = *matrix;
    for row in 0..N {
        for column in (row + 1)..N {
            let average = 0.5 * (factor[row * N + column] + factor[column * N + row]);
            factor[row * N + column] = average;
            factor[column * N + row] = average;
        }
    }
    let mut vectors = [0.0; 36];
    for index in 0..N {
        vectors[index * N + index] = 1.0;
    }
    for _ in 0..48 {
        let mut left = 0;
        let mut right = 1;
        let mut largest = 0.0;
        for row in 0..N {
            for column in (row + 1)..N {
                let value = factor[row * N + column].abs();
                if value > largest {
                    largest = value;
                    left = row;
                    right = column;
                }
            }
        }
        if largest <= 1.0e-15 {
            break;
        }
        let diagonal_left = factor[left * N + left];
        let diagonal_right = factor[right * N + right];
        let off = factor[left * N + right];
        let tau = (diagonal_right - diagonal_left) / (2.0 * off);
        let tangent = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let cosine = 1.0 / (1.0 + tangent * tangent).sqrt();
        let sine = tangent * cosine;
        for row in 0..N {
            if row == left || row == right {
                continue;
            }
            let left_entry = factor[row * N + left];
            let right_entry = factor[row * N + right];
            let new_left = cosine * left_entry - sine * right_entry;
            let new_right = sine * left_entry + cosine * right_entry;
            factor[row * N + left] = new_left;
            factor[left * N + row] = new_left;
            factor[row * N + right] = new_right;
            factor[right * N + row] = new_right;
        }
        factor[left * N + left] = cosine * cosine * diagonal_left
            - 2.0 * sine * cosine * off
            + sine * sine * diagonal_right;
        factor[right * N + right] = sine * sine * diagonal_left
            + 2.0 * sine * cosine * off
            + cosine * cosine * diagonal_right;
        factor[left * N + right] = 0.0;
        factor[right * N + left] = 0.0;
        for row in 0..N {
            let left_vector = vectors[row * N + left];
            let right_vector = vectors[row * N + right];
            vectors[row * N + left] = cosine * left_vector - sine * right_vector;
            vectors[row * N + right] = sine * left_vector + cosine * right_vector;
        }
    }
    let mut largest_eigenvalue = 0.0_f64;
    for index in 0..N {
        largest_eigenvalue = largest_eigenvalue.max(factor[index * N + index].abs());
    }
    let cutoff = 1.0e-12 * largest_eigenvalue.max(1.0);
    let mut inverse_eigenvalue = [0.0; N];
    for index in 0..N {
        let eigenvalue = factor[index * N + index];
        if eigenvalue.abs() > cutoff {
            inverse_eigenvalue[index] = 1.0 / eigenvalue;
        }
    }
    let mut inverse = [0.0; 36];
    for row in 0..N {
        for column in 0..N {
            let mut sum = 0.0;
            for mode in 0..N {
                sum += vectors[row * N + mode] * inverse_eigenvalue[mode] * vectors[column * N + mode];
            }
            inverse[row * N + column] = sum;
        }
    }
    inverse
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmas_round_trip_and_zero_variances_are_floored() {
        let covariance = StateCovariance::from_sigmas(
            [1.0, 2.0, 3.0, 0.0, 0.0, 0.0],
            CovarianceFrame::Inertial,
        )
        .unwrap();
        let recovered = covariance.sigmas();
        assert!((recovered[0] - 1.0).abs() < 1e-15);
        assert!((recovered[1] - 2.0).abs() < 1e-15);
        assert!((recovered[2] - 3.0).abs() < 1e-15);
        assert!((covariance.matrix[0] - 1.0).abs() < 1e-15);
        assert!((covariance.matrix[7] - 4.0).abs() < 1e-15);
        assert!((covariance.matrix[14] - 9.0).abs() < 1e-15);
        let floor = machine_epsilon();
        for index in 3..6 {
            let variance = covariance.matrix[index * 6 + index];
            assert!((variance - floor).abs() <= floor * 1e-12);
            assert!((recovered[index] - floor.sqrt()).abs() <= 1e-12);
        }
        assert_eq!(covariance.frame, CovarianceFrame::Inertial);
    }

    #[test]
    fn lower_triangle_is_symmetrized() {
        let mut values = [0.0; LOWER_TRIANGLE_LENGTH];
        let mut index = 0;
        for row in 0..6 {
            for column in 0..=row {
                values[index] = (row + 1) as f64 * 0.1 + column as f64 * 0.01;
                index += 1;
            }
        }
        let covariance =
            StateCovariance::from_lower_triangle(values, CovarianceFrame::Ric).unwrap();
        assert_eq!(covariance.frame, CovarianceFrame::Ric);
        assert!((covariance.matrix[6] - values[1]).abs() < 1e-15);
        assert!((covariance.matrix[1] - values[1]).abs() < 1e-15);
        assert!((covariance.matrix[14] - values[5]).abs() < 1e-15);
    }

    #[test]
    fn a_quarter_turn_moves_x_variance_onto_y() {
        let covariance = StateCovariance::from_sigmas(
            [2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            CovarianceFrame::Inertial,
        )
        .unwrap();
        let quarter_turn = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let turned = covariance.rotate(&quarter_turn, CovarianceFrame::Ric);
        assert_eq!(turned.frame, CovarianceFrame::Ric);
        assert!((turned.matrix[7] - 4.0).abs() < 1e-12);
        assert!(turned.matrix[0] < 1e-12);
        assert!(turned.matrix[1].abs() < 1e-12);
    }

    #[test]
    fn equinoctial_is_not_relabeled_earth_fixed() {
        let covariance =
            StateCovariance::from_sigmas([1.0; 6], CovarianceFrame::Equinoctial).unwrap();
        assert_eq!(covariance.frame, CovarianceFrame::Equinoctial);
        assert_ne!(covariance.frame, CovarianceFrame::EarthFixed);
        let points = covariance.sigma_points().unwrap();
        assert_eq!(points.len(), 12);
        assert_eq!(covariance.frame, CovarianceFrame::Equinoctial);
    }

    #[test]
    fn diagonal_cholesky_sigma_points_sit_on_the_axes() {
        let covariance = StateCovariance::from_sigmas([2.0; 6], CovarianceFrame::Inertial).unwrap();
        let points = covariance.sigma_points().unwrap();
        let expected = 2.0 * 6.0_f64.sqrt();
        assert!((points[0][0] - expected).abs() < 1e-12);
        for value in &points[0][1..] {
            assert!(value.abs() < 1e-12);
        }
        assert!((points[1][0] + expected).abs() < 1e-12);
        let rebuilt = covariance_from_sigma_points(&points, CovarianceFrame::Inertial);
        for index in 0..6 {
            assert!((rebuilt.matrix[index * 6 + index] - 4.0).abs() < 1e-12);
        }
        assert_eq!(rebuilt.frame, CovarianceFrame::Inertial);
    }

    #[test]
    fn a_non_positive_definite_matrix_is_rejected() {
        let mut values = [0.0; LOWER_TRIANGLE_LENGTH];
        let mut index = 0;
        for row in 0..6 {
            for column in 0..=row {
                if row == column {
                    values[index] = 1.0;
                }
                index += 1;
            }
        }
        values[1] = 2.0;
        let covariance =
            StateCovariance::from_lower_triangle(values, CovarianceFrame::EarthFixed).unwrap();
        assert!(covariance.cholesky().is_err());
        assert!(covariance.sigma_points().is_err());
    }
}
