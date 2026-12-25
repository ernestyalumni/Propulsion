//! Chief radial, in-track, and cross-track frame, and the Clohessy–Wiltshire map.
//! The basis is built from the chief. The map uses the mean motion, not h/r^2.

use crate::Vector3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RicBasis {
    pub radial: Vector3,
    pub intrack: Vector3,
    pub crosstrack: Vector3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RelativeState {
    pub position: Vector3,
    pub velocity: Vector3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CwState {
    pub radial: f64,
    pub intrack: f64,
    pub crosstrack: f64,
    pub radial_rate: f64,
    pub intrack_rate: f64,
    pub crosstrack_rate: f64,
}

pub fn ric_basis(position: Vector3, velocity: Vector3) -> Result<RicBasis, &'static str> {
    let radius = position.norm();
    if !(radius > 0.0) {
        return Err("chief position is singular");
    }
    let angular = position.cross(velocity);
    let angular_norm = angular.norm();
    if !(angular_norm > 0.0) {
        return Err("chief angular momentum is singular");
    }
    let radial = position.scale(1.0 / radius);
    let crosstrack = angular.scale(1.0 / angular_norm);
    Ok(RicBasis {
        radial,
        intrack: crosstrack.cross(radial),
        crosstrack,
    })
}

pub fn inertial_to_ric(basis: RicBasis, inertial: Vector3) -> Vector3 {
    Vector3::new(
        basis.radial.dot(inertial),
        basis.intrack.dot(inertial),
        basis.crosstrack.dot(inertial),
    )
}

pub fn ric_to_inertial(basis: RicBasis, ric: Vector3) -> Vector3 {
    basis
        .radial
        .scale(ric.x)
        .add(basis.intrack.scale(ric.y))
        .add(basis.crosstrack.scale(ric.z))
}

pub fn relative_state(
    chief_position: Vector3,
    chief_velocity: Vector3,
    deputy_position: Vector3,
    deputy_velocity: Vector3,
    cross_track_rate: f64,
) -> Result<RelativeState, &'static str> {
    if !cross_track_rate.is_finite() {
        return Err("chief frame rate");
    }
    let basis = ric_basis(chief_position, chief_velocity)?;
    let offset = inertial_to_ric(basis, deputy_position.sub(chief_position));
    let velocity_offset = inertial_to_ric(basis, deputy_velocity.sub(chief_velocity));
    let transport = Vector3::new(
        -cross_track_rate * offset.y,
        cross_track_rate * offset.x,
        0.0,
    );
    Ok(RelativeState {
        position: offset,
        velocity: velocity_offset.sub(transport),
    })
}

pub fn deputy_position(
    chief_position: Vector3,
    chief_velocity: Vector3,
    relative_position: Vector3,
) -> Result<Vector3, &'static str> {
    let basis = ric_basis(chief_position, chief_velocity)?;
    Ok(chief_position.add(ric_to_inertial(basis, relative_position)))
}

pub fn mean_motion(gravitational_parameter: f64, semimajor_axis: f64) -> Result<f64, &'static str> {
    if !(gravitational_parameter > 0.0) || !(semimajor_axis > 0.0) {
        return Err("mean motion");
    }
    let cube = semimajor_axis * semimajor_axis * semimajor_axis;
    Ok((gravitational_parameter / cube).sqrt())
}

pub fn clohessy_wiltshire(
    initial: CwState,
    mean_motion: f64,
    seconds: f64,
) -> Result<CwState, &'static str> {
    if !(mean_motion > 0.0) || !seconds.is_finite() {
        return Err("Clohessy-Wiltshire");
    }
    let nt = mean_motion * seconds;
    let sine = nt.sin();
    let cosine = nt.cos();
    let inverse_n = 1.0 / mean_motion;
    let x = initial.radial;
    let y = initial.intrack;
    let z = initial.crosstrack;
    let xd = initial.radial_rate;
    let yd = initial.intrack_rate;
    let zd = initial.crosstrack_rate;
    Ok(CwState {
        radial: (4.0 - 3.0 * cosine) * x
            + sine * inverse_n * xd
            + 2.0 * (1.0 - cosine) * inverse_n * yd,
        intrack: 6.0 * (sine - nt) * x
            + y
            + 2.0 * (cosine - 1.0) * inverse_n * xd
            + (4.0 * sine - 3.0 * nt) * inverse_n * yd,
        crosstrack: cosine * z + sine * inverse_n * zd,
        radial_rate: 3.0 * mean_motion * sine * x + cosine * xd + 2.0 * sine * yd,
        intrack_rate: 6.0 * mean_motion * (cosine - 1.0) * x
            - 2.0 * sine * xd
            + (4.0 * cosine - 3.0) * yd,
        crosstrack_rate: -mean_motion * sine * z + cosine * zd,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basis_of_a_circular_chief_is_the_coordinate_axes() {
        let basis = ric_basis(Vector3::new(7000.0, 0.0, 0.0), Vector3::new(0.0, 7.5, 0.0)).unwrap();
        assert!((basis.radial.x - 1.0).abs() < 1e-15);
        assert!((basis.intrack.y - 1.0).abs() < 1e-15);
        assert!((basis.crosstrack.z - 1.0).abs() < 1e-15);
    }

    #[test]
    fn deputy_round_trip() {
        let chief_r = Vector3::new(7000.0, 10.0, -20.0);
        let chief_v = Vector3::new(-0.1, 7.5, 0.2);
        let deputy_r = Vector3::new(7001.0, 12.0, -19.0);
        let deputy_v = Vector3::new(-0.12, 7.4, 0.25);
        let relative = relative_state(chief_r, chief_v, deputy_r, deputy_v, 0.001).unwrap();
        let back = deputy_position(chief_r, chief_v, relative.position).unwrap();
        assert!(back.sub(deputy_r).norm() < 1e-9);
    }

    #[test]
    fn neighboring_circular_rate_is_an_equilibrium() {
        let rate = 0.001;
        let radial = 2.0;
        let initial = CwState {
            radial,
            intrack: 0.0,
            crosstrack: 0.0,
            radial_rate: 0.0,
            intrack_rate: -1.5 * rate * radial,
            crosstrack_rate: 0.0,
        };
        let next = clohessy_wiltshire(initial, rate, 40.0).unwrap();
        assert!((next.radial - radial).abs() < 1e-12);
        assert!(next.radial_rate.abs() < 1e-14);
        assert!((next.intrack - initial.intrack_rate * 40.0).abs() < 1e-12);
    }

    #[test]
    fn sample_state_at_one_hundred_seconds() {
        let initial = CwState {
            radial: 1.0,
            intrack: -2.0,
            crosstrack: 0.5,
            radial_rate: 0.01,
            intrack_rate: -0.02,
            crosstrack_rate: 0.003,
        };
        let next = clohessy_wiltshire(initial, 0.001, 100.0).unwrap();
        assert!((next.radial - 1.813488281755237).abs() < 1e-12);
        assert!((next.intrack - -4.087589526304766).abs() < 1e-12);
        assert!((next.crosstrack - 0.7970023325794974).abs() < 1e-12);
        assert!((next.radial_rate - 0.006256205236847617).abs() < 1e-12);
        assert!((next.intrack_rate - -0.021626976563510474).abs() < 1e-12);
        assert!((next.crosstrack_rate - 0.0029350957875106634).abs() < 1e-12);
    }

    #[test]
    fn mean_motion_of_a_unit_orbit() {
        assert!((mean_motion(1.0, 1.0).unwrap() - 1.0).abs() < 1e-15);
        assert!(mean_motion(0.0, 1.0).is_err());
        assert!(ric_basis(Vector3::zero(), Vector3::new(0.0, 1.0, 0.0)).is_err());
    }
}
