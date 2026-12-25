//! A linear model of a vehicle under thrust-vector control in one plane, with
//! one slosh mass and one bending mode. Host only.
//!
//! It answers two questions before a simulation is run: at which stations a
//! slosh mass makes the attitude loop unstable, and which margins a bending
//! filter leaves.
//!
//! Derivation note, section 9. Without bending it is Wie's vehicle with one
//! pendulum, (9.2)-(9.4), seen from the composite centre of mass.
//! C++ twin: `Dynamics/AttitudeControl/PlanarVehicle.h`.

use cosmos_numerical::field::RealField;

use super::transfer_function::{Polynomial, TransferFunction};
use super::AttitudeControlError;

/// A propellant slosh mass on a spring and a damper, moving sideways.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SloshMass<T: RealField>
{
  /// kg; part of the mass of the vehicle.
  pub mass: T,
  /// m, forward of the centre of mass of the whole vehicle.
  pub station: T,
  /// rad/s, at the present axial acceleration.
  pub natural_frequency: T,
  pub damping_ratio: T,
}

/// A bending mode, orthogonal to rigid motion with the slosh mass frozen.
/// The shapes are lateral displacements and slopes per unit of the generalized
/// coordinate (m), so the displacements have no unit and the slopes are in 1/m.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BendingMode<T: RealField>
{
  /// kg.
  pub generalized_mass: T,
  /// rad/s, without thrust.
  pub natural_frequency: T,
  pub damping_ratio: T,
  /// `K_g` of (9.1), N/m; negative where the vehicle is compressed. Zero for
  /// the particle model of the contract, which has none.
  pub geometric_stiffness: T,
  /// At the gimbal.
  pub gimbal_displacement: T,
  /// At the gimbal, 1/m.
  pub gimbal_slope: T,
  /// At the slosh mass.
  pub slosh_displacement: T,
  /// At the slosh mass, 1/m.
  pub slosh_slope: T,
  /// At the attitude and rate sensor, 1/m.
  pub sensor_slope: T,
}

/// The vehicle at one instant of the ascent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanarVehicle<T: RealField>
{
  mass: T,
  inertia: T,
  thrust: T,
  gimbal_arm: T,
  slosh: Option<SloshMass<T>>,
  bending: Option<BendingMode<T>>,
}

impl<T: RealField> PlanarVehicle<T>
{
  /// `mass` (kg) and `inertia` (kg m^2, about the centre of mass) of the whole
  /// vehicle, the slosh mass included and at rest; `thrust` (N) of the engines
  /// that turn; `gimbal_arm` (m) from the gimbal forward to the centre of mass.
  pub fn new(
    mass: T,
    inertia: T,
    thrust: T,
    gimbal_arm: T,
    slosh: Option<SloshMass<T>>,
    bending: Option<BendingMode<T>>) -> Result<Self, AttitudeControlError>
  {
    let zero = T::zero();
    let is_positive = |x: T| x > zero && x.is_finite();
    let is_damping = |x: T| x >= zero && x.is_finite();
    if ![mass, inertia, thrust, gimbal_arm].into_iter().all(is_positive)
    {
      return Err(AttitudeControlError::InvalidVehicleParameter);
    }
    if let Some(slosh) = &slosh
    {
      if !(slosh.mass >= zero)
        || !(slosh.mass < mass)
        || !slosh.station.is_finite()
      {
        return Err(AttitudeControlError::InvalidVehicleParameter);
      }
      if !is_positive(slosh.natural_frequency)
      {
        return Err(AttitudeControlError::InvalidNaturalFrequency);
      }
      if !is_damping(slosh.damping_ratio)
      {
        return Err(AttitudeControlError::InvalidDampingRatio);
      }
    }
    if let Some(mode) = &bending
    {
      let shapes = [
        mode.geometric_stiffness,
        mode.gimbal_displacement,
        mode.gimbal_slope,
        mode.slosh_displacement,
        mode.slosh_slope,
        mode.sensor_slope,
      ];
      if !is_positive(mode.generalized_mass)
        || shapes.iter().any(|x| !x.is_finite())
      {
        return Err(AttitudeControlError::InvalidVehicleParameter);
      }
      if !is_positive(mode.natural_frequency)
      {
        return Err(AttitudeControlError::InvalidNaturalFrequency);
      }
      if !is_damping(mode.damping_ratio)
      {
        return Err(AttitudeControlError::InvalidDampingRatio);
      }
    }
    if let Some(slosh) = &slosh
    {
      // The leading minors of the mass matrix of (9.2).
      let rigid_minor = T::one() - slosh.mass / mass
        - slosh.mass * slosh.station * slosh.station / inertia;
      let bending_minor = match &bending
      {
        Some(mode) => mode.generalized_mass * rigid_minor
          - slosh.mass * mode.slosh_displacement * mode.slosh_displacement,
        None => T::one(),
      };
      if !(rigid_minor > zero) || !(bending_minor > zero)
      {
        return Err(AttitudeControlError::MassMatrixNotPositiveDefinite);
      }
    }
    Ok(Self { mass, inertia, thrust, gimbal_arm, slosh, bending })
  }

  /// The axial acceleration `a = T/m`, m/s^2.
  pub fn axial_acceleration(&self) -> T { self.thrust / self.mass }

  /// The centre of percussion with respect to the gimbal, `J / (m L)`, m
  /// forward of the centre of mass. A side force at the gimbal does not
  /// accelerate the structure there.
  pub fn center_of_percussion(&self) -> T
  {
    self.inertia / (self.mass * self.gimbal_arm)
  }

  /// `(aft, forward)`: the stations between which an undamped slosh mass of
  /// this size and frequency makes the attitude loop unstable for any positive
  /// gains, (9.9) of the note, in m forward of the centre of mass. `None`
  /// without a slosh mass.
  ///
  /// Bending, filters, actuators and air are not in this result.
  pub fn unstable_slosh_stations(&self) -> Option<(T, T)>
  {
    self.slosh.map(|slosh| {
      let rest = T::one() - slosh.mass / self.mass;
      let aft = -(rest * self.axial_acceleration())
        / (slosh.natural_frequency * slosh.natural_frequency);
      (aft, self.center_of_percussion())
    })
  }

  /// The frequency of the bending mode under thrust, rad/s: `omega_b` of
  /// section 9.5 of the note. `None` without a mode, or if the thrust has taken
  /// all its stiffness.
  pub fn bending_frequency(&self) -> Option<T>
  {
    let mode = self.bending.as_ref()?;
    let stiffness = self.bending_stiffness(mode);
    (stiffness > T::zero())
      .then(|| (stiffness / mode.generalized_mass).square_root())
  }

  /// The gains `(K_p, K_d)` (1 and s) of the law `delta = K_p theta + K_d
  /// theta'` that give the rigid vehicle a natural frequency (rad/s) and a
  /// damping ratio: (9.6) of the note.
  pub fn attitude_gains(&self, natural_frequency: T, damping_ratio: T) -> (T, T)
  {
    let two = T::one() + T::one();
    let effectiveness = self.thrust * self.gimbal_arm / self.inertia;
    (
      natural_frequency * natural_frequency / effectiveness,
      two * damping_ratio * natural_frequency / effectiveness,
    )
  }

  /// `-theta_m / delta`, the attitude at the sensor in answer to the gimbal
  /// deflection with the sign turned for negative feedback: (9.4) of the note.
  ///
  /// The factor `s^2` of rigid rotation is in the denominator. Nothing is
  /// cancelled.
  pub fn sensed_attitude_response(&self) -> TransferFunction<T>
  {
    let zero = T::zero();
    let one = T::one();
    let two = one + one;
    let p = |coefficients: &[T]| Polynomial::new(coefficients);
    let a = self.axial_acceleration();
    // Columns theta, eta, q; without a slosh mass or a mode, its row and column
    // are those of the identity.
    let mut matrix = [
      [p(&[zero, zero, self.inertia]), p(&[]), p(&[])],
      [p(&[]), p(&[one]), p(&[])],
      [p(&[]), p(&[]), p(&[one])],
    ];
    let mut input = [-(self.thrust * self.gimbal_arm), zero, zero];
    let mut sensor_slope = zero;
    if let Some(slosh) = &self.slosh
    {
      let w = slosh.natural_frequency;
      let share = slosh.mass / self.mass;
      matrix[0][1] =
        p(&[-(slosh.mass * a), zero, slosh.mass * slosh.station]);
      matrix[1][0] = p(&[zero, zero, slosh.station]);
      matrix[1][1] = p(&[w * w, two * slosh.damping_ratio * w, one - share]);
      input[1] = -a;
    }
    if let Some(mode) = &self.bending
    {
      let m = mode.generalized_mass;
      matrix[0][2] = p(&[
        self.thrust
          * (mode.gimbal_displacement + self.gimbal_arm * mode.gimbal_slope),
      ]);
      matrix[2][2] = p(&[
        self.bending_stiffness(mode),
        two * mode.damping_ratio * mode.natural_frequency * m,
        m,
      ]);
      input[2] = self.thrust * mode.gimbal_displacement;
      sensor_slope = mode.sensor_slope;
    }
    if let (Some(slosh), Some(mode)) = (&self.slosh, &self.bending)
    {
      matrix[1][2] = p(&[
        a * (mode.gimbal_slope - mode.slosh_slope),
        zero,
        mode.slosh_displacement,
      ]);
      matrix[2][1] = p(&[
        -(slosh.mass * a * mode.slosh_slope),
        zero,
        slosh.mass * mode.slosh_displacement,
      ]);
    }
    let with_input_in_column = |column: usize| {
      let mut replaced = matrix.clone();
      for row in 0..3
      {
        replaced[row][column] = p(&[input[row]]);
      }
      determinant(&replaced)
    };
    let attitude = with_input_in_column(0);
    let bending = with_input_in_column(2);
    TransferFunction
    {
      numerator:
        attitude.sum(&bending.scaled(sensor_slope)).scaled(-one),
      denominator: determinant(&matrix),
    }
  }

  /// `m_q omega_q^2 + K_g - T phi_e phi_e'`, N/m.
  fn bending_stiffness(&self, mode: &BendingMode<T>) -> T
  {
    mode.generalized_mass * mode.natural_frequency * mode.natural_frequency
      + mode.geometric_stiffness
      - self.thrust * mode.gimbal_displacement * mode.gimbal_slope
  }
}

fn determinant<T: RealField>(m: &[[Polynomial<T>; 3]; 3]) -> Polynomial<T>
{
  let minor = |a: usize, b: usize| {
    m[1][a].product(&m[2][b])
      .sum(&m[1][b].product(&m[2][a]).scaled(-T::one()))
  };
  m[0][0].product(&minor(1, 2))
    .sum(&m[0][1].product(&minor(0, 2)).scaled(-T::one()))
    .sum(&m[0][2].product(&minor(0, 1)))
}
