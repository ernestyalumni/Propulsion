//! Small motions of a flight vehicle in its pitch plane under steady thrust,
//! and the margins of its attitude loop. Note, section 10.
//!
//! The matrices are read from the same [`FlightVehicle`] that flies, so shapes,
//! slosh masses and geometric stiffness are those of the simulation.
//!
//! C++ twin: `Flight/Starship/LinearStability.h`.

use cosmos_aerodynamics::axial_force::EngineExhaust;
use cosmos_aerodynamics::environment::AerodynamicEnvironment;
use cosmos_aerodynamics::strip::{AerodynamicLoad, LocalFlow};
use cosmos_dynamics::attitude_control::{
  gain_crossings, phase_crossings, AttitudeControlError, Complex, GainCrossing,
  PhaseCrossing, QuaternionFeedback, SecondOrderFilter};
use cosmos_dynamics::gimbal::GimbalActuator;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::dense_matrix::DenseMatrix;
use cosmos_numerical::linear_algebra::fixed_size::Vector3;
use cosmos_numerical::linear_algebra::symmetric_eigen::
  generalized_symmetric_eigen_decomposition;

use super::aerodynamic_shape::surface_load;
use super::data::{ControlData, UnpublishedData};
use super::StarshipError;
use crate::simulation::vehicle::VehicleAerodynamics;
use crate::simulation::{AttitudeController, FlightVehicle};

/// Change of the angle of attack from which slopes are taken, rad.
const ANGLE_STEP: f64 = 1.0e-3;

/// Points at which a loop gain is sampled between two decades below one rad/s
/// and two above. A mode with half a percent of damping spans ten of them.
const FREQUENCY_SAMPLES: usize = 4000;

/// What the engines do and what is in the tanks at one instant.
#[derive(Clone, Debug, PartialEq)]
pub struct Loading<T>
{
  /// Of each tank of the vehicle, kg. A mass outside the table of a tank counts
  /// as the nearest end.
  pub tank_masses: Vec<T>,
  /// Of all engines, N.
  pub thrust: T,
  /// Of the engines that turn, N.
  pub gimballed_thrust: T,
  /// Drag, N.
  pub drag: T,
}

/// The air at one instant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AirStream<T: RealField>
{
  /// Positive, m/s.
  pub speed: T,
  pub environment: AerodynamicEnvironment<T>,
}

/// The linear equations of the pitch plane: note, equations (10.1) to (10.6).
///
/// Unknowns are the acceleration of O along z that an accelerometer would
/// feel, the pitch angle, and the coordinates that move in the plane.
#[derive(Clone, Debug, PartialEq)]
pub struct PitchPlane<T: RealField>
{
  /// Over O along z, pitch, coordinates; the coordinates' units.
  mass: DenseMatrix<T>,
  damping: DenseMatrix<T>,
  /// Of the coordinates alone, without any acceleration.
  elastic: DenseMatrix<T>,
  /// All that is proportional to pitch or the coordinates, in flight.
  stiffness: DenseMatrix<T>,
  /// Per unit of angle of attack.
  aerodynamic: Vec<T>,
  /// Per rad of gimbal deflection.
  control: Vec<T>,
  /// Slope at the sensor per unit coordinate; zero for the rigid ones.
  sensor: Vec<T>,
  axial_acceleration: T,
  /// None at rest.
  speed: Option<T>,
}

impl<T: RealField> PitchPlane<T>
{
  /// The vehicle at one instant. `air` is None on the pad and in vacuum.
  pub fn new<const N: usize>(
    vehicle: &FlightVehicle<T, N>,
    loading: &Loading<T>,
    air: Option<&AirStream<T>>) -> Result<Self, StarshipError>
  {
    let zero = T::zero();
    if loading.tank_masses.len() != vehicle.tanks.len()
      || !(loading.gimballed_thrust > zero)
      || !(loading.thrust >= loading.gimballed_thrust)
      || air.is_some_and(|air| !(air.speed > zero && air.speed.is_finite()))
    {
      return Err(StarshipError::InvalidLoading);
    }
    let mut integrals = vehicle.structure_integrals;
    let mut geometric = vehicle.structure_geometric_stiffness;
    let mut springs = Vec::new();
    for (tank, &mass) in vehicle.tanks.iter().zip(&loading.tank_masses)
    {
      let (index, fraction) = tank.locate(mass);
      let (lower, upper) = (&tank.knots[index], &tank.knots[index + 1]);
      let blend = |a: T, b: T| a + fraction * (b - a);
      integrals =
        integrals.add(&lower.integrals.blend(&upper.integrals, fraction));
      for i in 0..N
      {
        for j in 0..N
        {
          geometric[i][j] = geometric[i][j] + blend(
            lower.geometric_stiffness[i][j], upper.geometric_stiffness[i][j]);
        }
      }
      if let Some(slosh) = &tank.slosh
      {
        springs.push((
          slosh.z,
          blend(lower.slosh_stiffness_per_acceleration,
            upper.slosh_stiffness_per_acceleration),
          blend(lower.viscous_damping, upper.viscous_damping),
          blend(lower.baffle_damping, upper.baffle_damping)));
      }
    }
    // The coordinates that move something along z: bending in this plane and
    // slosh. The axial mode is left out; the heat shield couples it weakly.
    let bends = |i: usize| vehicle.sensor_section.slope_z[i] != zero;
    let in_plane: Vec<usize> = (0..N).filter(|&i| {
      bends(i) || springs.iter().any(|spring| spring.0 == i)
    }).collect();
    let size = in_plane.len() + 2;
    let acceleration = (loading.thrust - loading.drag) / integrals.mass;
    if !(acceleration > zero)
    {
      return Err(StarshipError::InvalidLoading);
    }

    let mut mass = DenseMatrix::zeros(size, size);
    let mut damping = DenseMatrix::zeros(size, size);
    let mut elastic = DenseMatrix::zeros(size, size);
    let mut stiffness = DenseMatrix::zeros(size, size);
    mass.set(0, 0, integrals.mass);
    mass.set(0, 1, -integrals.first_moment[0]);
    mass.set(1, 0, -integrals.first_moment[0]);
    mass.set(1, 1, integrals.inertia[1][1]);
    for (row, &i) in in_plane.iter().enumerate()
    {
      let row = row + 2;
      for (rigid, coupling) in [
        (0, integrals.translation_coupling[i][2]),
        (1, integrals.rotation_coupling[i][1])]
      {
        mass.set(rigid, row, coupling);
        mass.set(row, rigid, coupling);
      }
      stiffness.set(
        1, row, acceleration * integrals.translation_coupling[i][2]);
      for (column, &j) in in_plane.iter().enumerate()
      {
        let column = column + 2;
        mass.set(row, column, integrals.modal_mass[i][j]);
        damping.set(row, column, vehicle.structural_model.damping[i][j]);
        let structure = vehicle.structural_model.stiffness[i][j];
        elastic.set(row, column, structure);
        stiffness.set(
          row, column, structure - acceleration * geometric[i][j]);
      }
      for (coordinate, spring, viscous, baffle) in &springs
      {
        if *coordinate == i
        {
          let root = acceleration.square_root();
          stiffness.add_to(row, row, *spring * acceleration);
          damping.add_to(
            row, row, *viscous * root.square_root() + *baffle * root);
        }
      }
    }

    // The engines: equations (10.4) and (10.5).
    let mut control = vec![zero; size];
    if let Some(first) = vehicle.engine_sections.first()
    {
      let section = &first.section;
      let displacement: Vec<T> =
        in_plane.iter().map(|&i| section.lateral_z[i]).collect();
      let slope: Vec<T> =
        in_plane.iter().map(|&i| section.slope_z[i]).collect();
      // What a unit of lateral force there does to each equation.
      let lever: Vec<T> = [T::one(), -section.station].into_iter()
        .chain(displacement.iter().copied()).collect();
      for (column, (&shift, &turn)) in
        displacement.iter().zip(&slope).enumerate()
      {
        let column = column + 2;
        stiffness.add_to(1, column, -(loading.thrust * shift));
        for (row, &arm) in lever.iter().enumerate()
        {
          stiffness.add_to(row, column, -(loading.thrust * turn * arm));
        }
        for (row, &i) in in_plane.iter().enumerate()
        {
          let j = in_plane[column - 2];
          stiffness.add_to(
            row + 2, column, loading.thrust * first.slope_products[i][j]);
        }
      }
      for (row, &arm) in lever.iter().enumerate()
      {
        control[row] = -(loading.gimballed_thrust * arm);
      }
    }

    // The air: equation (10.6).
    let mut aerodynamic = vec![zero; size];
    if let (Some(air), Some(shape)) = (air, &vehicle.aerodynamics)
    {
      for element in elements(shape, air)
      {
        let lever: Vec<T> = [T::one(), -element.station].into_iter()
          .chain(in_plane.iter().map(|&i| element.lateral[i])).collect();
        let turn: Vec<T> = [zero, T::one()].into_iter()
          .chain(in_plane.iter().map(|&i| -element.slope[i])).collect();
        for row in 0..size
        {
          let force = element.force_slope * lever[row]
            + element.moment_slope * turn[row];
          aerodynamic[row] = aerodynamic[row] + force;
          for column in 2..size
          {
            stiffness.add_to(row, column, -(force * turn[column]));
          }
        }
      }
    }
    let sensor = [zero, zero].into_iter()
      .chain(in_plane.iter().map(|&i| vehicle.sensor_section.slope_z[i]))
      .collect();
    Ok(Self
    {
      mass,
      damping,
      elastic,
      stiffness,
      aerodynamic,
      control,
      sensor,
      axial_acceleration: acceleration,
      speed: air.map(|air| air.speed),
    })
  }

  /// m/s^2.
  pub fn axial_acceleration(&self) -> T
  {
    self.axial_acceleration
  }

  /// Station of the centre of mass, m.
  pub fn center_of_mass(&self) -> T
  {
    -self.mass.get(0, 1) / self.mass.get(0, 0)
  }

  /// About the centre of mass, kg m^2.
  pub fn inertia(&self) -> T
  {
    let arm = self.center_of_mass();
    self.mass.get(1, 1) - self.mass.get(0, 0) * arm * arm
  }

  /// Side force per rad of angle of attack, N, and the station where it acts,
  /// m: the centre of pressure for small angles.
  pub fn normal_force_slope(&self) -> (T, T)
  {
    let force = -self.aerodynamic[0];
    (force, self.aerodynamic[1] / force)
  }

  /// Pitch acceleration per rad of angle of attack, 1/s^2; positive if the air
  /// turns the vehicle farther.
  pub fn aerodynamic_instability(&self) -> T
  {
    let moment = self.aerodynamic[1]
      + self.center_of_mass() * self.aerodynamic[0];
    moment / self.inertia()
  }

  /// Pitch acceleration per rad of gimbal deflection against it, 1/s^2.
  pub fn control_effectiveness(&self) -> T
  {
    let moment = self.control[1] + self.center_of_mass() * self.control[0];
    -moment / self.inertia()
  }

  /// Angular frequencies of the free vehicle in the assumed shapes, liquid
  /// frozen, no thrust, rad/s, ascending. The first two are those of rigid
  /// motion: zero but for rounding.
  pub fn free_angular_frequencies(&self) -> Result<Vec<T>, StarshipError>
  {
    let elastic: Vec<usize> = (0..self.mass.rows())
      .filter(|&i| i < 2 || self.elastic.get(i, i) > T::zero()).collect();
    let part = |matrix: &DenseMatrix<T>| {
      let mut small = DenseMatrix::zeros(elastic.len(), elastic.len());
      for (row, &i) in elastic.iter().enumerate()
      {
        for (column, &j) in elastic.iter().enumerate()
        {
          small.set(row, column, matrix.get(i, j));
        }
      }
      small
    };
    let modes = generalized_symmetric_eigen_decomposition(
      &part(&self.elastic), &part(&self.mass))
      .map_err(|_| StarshipError::NoModes)?;
    Ok(modes.values.iter()
      .map(|value| value.maximum(T::zero()).square_root()).collect())
  }

  /// The matrix of the equations at `s` with the columns of (10.1).
  fn matrix_at(&self, s: Complex<T>) -> Vec<Vec<Complex<T>>>
  {
    let zero = T::zero();
    let real = |x: T| Complex { real: x, imaginary: zero };
    let size = self.mass.rows();
    (0..size).map(|i| (0..size).map(|j| {
      if j == 0
      {
        // alpha = theta + (a_z - a theta) / (s V)
        let direct = real(self.mass.get(i, 0));
        return match self.speed
        {
          Some(speed) =>
            direct - real(self.aerodynamic[i]) / (real(speed) * s),
          None => direct,
        };
      }
      let mut entry = real(self.mass.get(i, j)) * s * s
        + real(self.damping.get(i, j)) * s
        + real(self.stiffness.get(i, j));
      if let (1, Some(speed)) = (j, self.speed)
      {
        entry = entry - real(self.aerodynamic[i])
          * (real(T::one())
            - real(self.axial_acceleration) / (real(speed) * s));
      }
      entry
    }).collect()).collect()
  }

  /// `-theta_m / delta` at `s`, and the determinant of the equations.
  fn sensed_attitude(&self, s: Complex<T>) -> (Complex<T>, Complex<T>)
  {
    let zero = Complex { real: T::zero(), imaginary: T::zero() };
    let right = self.control.iter()
      .map(|&x| Complex { real: x, imaginary: T::zero() }).collect();
    let (solution, determinant) = solve(self.matrix_at(s), right);
    let measured = (1..solution.len()).fold(zero, |sum, i| {
      let weight = if i == 1 { T::one() } else { -self.sensor[i] };
      sum + Complex { real: weight, imaginary: T::zero() } * solution[i]
    });
    (zero - measured, determinant)
  }

  /// `-theta_m / delta` at an angular frequency in rad/s: the attitude that
  /// the sensor sees per rad of deflection, with the sign of negative feedback.
  pub fn attitude_response(&self, angular_frequency: T) -> Complex<T>
  {
    self.sensed_attitude(
      Complex::from_angular_frequency(angular_frequency)).0
  }
}

/// The highest angular frequency of the free vehicle with these masses in its
/// tanks (kg), rad/s: bending in both planes and along the axis, with all six
/// rigid motions, equation (10.7). Drained tanks give the highest.
///
/// The classical Runge-Kutta method follows it for steps below 2.8 over this
/// number.
pub fn highest_angular_frequency<T: RealField, const N: usize>(
  vehicle: &FlightVehicle<T, N>,
  tank_masses: &[T]) -> Result<T, StarshipError>
{
  if tank_masses.len() != vehicle.tanks.len()
  {
    return Err(StarshipError::InvalidLoading);
  }
  let mut integrals = vehicle.structure_integrals;
  for (tank, &mass) in vehicle.tanks.iter().zip(tank_masses)
  {
    let (index, fraction) = tank.locate(mass);
    integrals = integrals.add(&tank.knots[index].integrals
      .blend(&tank.knots[index + 1].integrals, fraction));
  }
  let elastic: Vec<usize> = (0..N)
    .filter(|&i| vehicle.structural_model.stiffness[i][i] > T::zero())
    .collect();
  let size = 6 + elastic.len();
  let mut mass = DenseMatrix::zeros(size, size);
  let mut stiffness = DenseMatrix::zeros(size, size);
  let moment = &integrals.first_moment;
  for i in 0..3
  {
    mass.set(i, i, integrals.mass);
    for j in 0..3
    {
      mass.set(3 + i, 3 + j, integrals.inertia[i][j]);
    }
    // e_j x s, the velocity that a unit of rotation gives the mass.
    let (next, last) = ((i + 1) % 3, (i + 2) % 3);
    for (row, column, value) in
      [(next, 3 + i, -moment[last]), (last, 3 + i, moment[next])]
    {
      mass.set(row, column, value);
      mass.set(column, row, value);
    }
  }
  for (row, &i) in elastic.iter().enumerate()
  {
    let row = 6 + row;
    for k in 0..3
    {
      for (rigid, value) in [
        (k, integrals.translation_coupling[i][k]),
        (3 + k, integrals.rotation_coupling[i][k])]
      {
        mass.set(row, rigid, value);
        mass.set(rigid, row, value);
      }
    }
    for (column, &j) in elastic.iter().enumerate()
    {
      mass.set(row, 6 + column, integrals.modal_mass[i][j]);
      stiffness.set(
        row, 6 + column, vehicle.structural_model.stiffness[i][j]);
    }
  }
  let modes = generalized_symmetric_eigen_decomposition(&stiffness, &mass)
    .map_err(|_| StarshipError::NoModes)?;
  Ok(modes.values[size - 1].square_root())
}

/// Gauss elimination with partial pivoting; also the determinant.
fn solve<T: RealField>(
  mut matrix: Vec<Vec<Complex<T>>>,
  mut right: Vec<Complex<T>>) -> (Vec<Complex<T>>, Complex<T>)
{
  let size = right.len();
  let zero = Complex { real: T::zero(), imaginary: T::zero() };
  let mut determinant = Complex { real: T::one(), imaginary: T::zero() };
  for k in 0..size
  {
    let mut pivot = k;
    for i in k + 1..size
    {
      if matrix[i][k].magnitude() > matrix[pivot][k].magnitude()
      {
        pivot = i;
      }
    }
    if pivot != k
    {
      matrix.swap(pivot, k);
      right.swap(pivot, k);
      determinant = zero - determinant;
    }
    determinant = determinant * matrix[k][k];
    for i in k + 1..size
    {
      let factor = matrix[i][k] / matrix[k][k];
      for j in k..size
      {
        matrix[i][j] = matrix[i][j] - factor * matrix[k][j];
      }
      right[i] = right[i] - factor * right[k];
    }
  }
  for k in (0..size).rev()
  {
    let sum = (k + 1..size)
      .fold(right[k], |sum, j| sum - matrix[k][j] * right[j]);
    right[k] = sum / matrix[k][k];
  }
  (right, determinant)
}

/// One part of the outer surface: slopes of its load with the angle of attack
/// about the point of the axis at `station`.
struct AerodynamicElement<T, const N: usize>
{
  station: T,
  lateral: [T; N],
  slope: [T; N],
  /// Along z, N/rad.
  force_slope: T,
  /// About y, N m/rad.
  moment_slope: T,
}

/// Every strip, face and surface in the stream along the axis, surfaces
/// undeflected.
fn elements<T: RealField, const N: usize>(
  shape: &VehicleAerodynamics<T, N>,
  air: &AirStream<T>) -> Vec<AerodynamicElement<T, N>>
{
  let body = &shape.body;
  let environment = &air.environment;
  let step = T::from_f64(ANGLE_STEP);
  let two = T::from_f64(2.0);
  // The load of a positive angle of attack less that of a negative one, so
  // terms quadratic in the angle cancel.
  let slopes = |load: &dyn Fn(&[T; 3]) -> AerodynamicLoad<T>| {
    let [plus, minus] = [step, -step].map(|angle| {
      load(&[air.speed * angle.cosine(), T::zero(), air.speed * angle.sine()])
    });
    (
      (plus.force[2] - minus.force[2]) / (two * step),
      (plus.moment[1] - minus.moment[1]) / (two * step))
  };
  let mut all = Vec::new();
  for strip in &shape.strips
  {
    let (force_slope, moment_slope) = slopes(&|velocity| {
      body.strip_load(
        &strip.strip, &LocalFlow::uniform(*velocity), environment)
    });
    all.push(AerodynamicElement
    {
      station: strip.strip.station,
      lateral: strip.section.lateral_z,
      slope: strip.section.slope_z,
      force_slope,
      moment_slope,
    });
  }
  for face in &shape.end_faces
  {
    let (force_slope, moment_slope) = slopes(&|velocity| {
      body.end_face_load(
        &face.face, velocity, &EngineExhaust::none(), environment)
    });
    all.push(AerodynamicElement
    {
      station: face.face.station,
      lateral: face.section.lateral_z,
      slope: face.section.slope_z,
      force_slope,
      moment_slope,
    });
  }
  for surface in &shape.surfaces
  {
    let station = surface.section.station;
    let (force_slope, moment_slope) = slopes(&|velocity| {
      surface_load(
        body, &surface.geometry, T::zero(), velocity, environment)
        .about_origin(-station)
    });
    all.push(AerodynamicElement
    {
      station,
      lateral: surface.section.lateral_z,
      slope: surface.section.slope_z,
      force_slope,
      moment_slope,
    });
  }
  all
}

/// The attitude controller as the linear analysis sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct ControlDesign<T: RealField>
{
  /// Of the rigid vehicle in the closed loop, rad/s.
  pub natural_frequency: T,
  pub damping_ratio: T,
  /// On the commanded deflection.
  pub filters: Vec<SecondOrderFilter<T>>,
  pub actuator: GimbalActuator<T>,
  /// From the measurement to the command, s.
  pub delay: T,
}

impl<T: RealField> ControlDesign<T>
{
  /// The design of one phase with the actuator of the estimates.
  /// `sample_time` is that of the autopilot, s: the command waits one and a
  /// half samples, one for the computation and half for the hold.
  pub fn new(
    data: &ControlData<T>,
    unpublished: &UnpublishedData<T>,
    sample_time: T) -> Result<Self, StarshipError>
  {
    let is_positive = |x: T| x > T::zero() && x.is_finite();
    if !is_positive(data.natural_frequency)
    {
      return Err(StarshipError::Control(
        AttitudeControlError::InvalidNaturalFrequency));
    }
    if !is_positive(data.damping_ratio)
    {
      return Err(StarshipError::Control(
        AttitudeControlError::InvalidDampingRatio));
    }
    Ok(Self
    {
      natural_frequency: data.natural_frequency,
      damping_ratio: data.damping_ratio,
      filters: vec![SecondOrderFilter::low_pass(
        data.low_pass_frequency, data.low_pass_damping, sample_time)
        .map_err(StarshipError::Control)?],
      actuator: GimbalActuator::new(
        unpublished.gimbal_natural_frequency,
        unpublished.gimbal_damping_ratio, unpublished.gimbal_angle_limit,
        unpublished.gimbal_rate_limit).map_err(StarshipError::Gimbal)?,
      delay: T::from_f64(1.5) * sample_time,
    })
  }
}

/// The same design for the simulation, on all three axes. The largest angular
/// velocity (rad/s) and acceleration (rad/s^2) that the error may ask for are
/// limits of the mission, not of the loop.
pub fn attitude_controller<T: RealField>(
  data: &ControlData<T>,
  sample_time: T,
  largest_angular_velocity: Vector3<T>,
  largest_angular_acceleration: Vector3<T>)
  -> Result<AttitudeController<T>, StarshipError>
{
  let mut controller = AttitudeController::without_filters(
    QuaternionFeedback::new(
      [data.natural_frequency; 3], [data.damping_ratio; 3],
      largest_angular_velocity, largest_angular_acceleration)
      .map_err(StarshipError::Control)?);
  let filter = SecondOrderFilter::low_pass(
    data.low_pass_frequency, data.low_pass_damping, sample_time)
    .map_err(StarshipError::Control)?;
  for filters in &mut controller.filters
  {
    filters[0] = Some(filter);
  }
  Ok(controller)
}

/// How far a loop is from instability.
#[derive(Clone, Debug, PartialEq)]
pub struct StabilityMargins<T: RealField>
{
  /// Ascending in frequency.
  pub gain_crossings: Vec<GainCrossing<T>>,
  /// Ascending in frequency.
  pub phase_crossings: Vec<PhaseCrossing<T>>,
  /// Of the closed loop, in the right half of the plane. All poles count if the
  /// loop has a number that is not finite: it is not known to be stable.
  pub unstable_poles: usize,
}

impl<T: RealField> StabilityMargins<T>
{
  /// The smallest phase, either way, that takes the loop to -1, rad.
  pub fn phase_margin(&self) -> Option<T>
  {
    self.gain_crossings.iter()
      .map(|crossing| crossing.phase_margin.absolute_value())
      .fold(None, |least: Option<T>, x| {
        Some(least.map_or(x, |least| least.minimum(x)))
      })
  }

  /// The least factor above one, and the least reduction, by which the gain may
  /// change before the loop reaches -1. None where there is no such factor.
  pub fn gain_margins(&self) -> (Option<T>, Option<T>)
  {
    let one = T::one();
    let nearest = |factors: &mut dyn Iterator<Item = T>| {
      factors.fold(None, |least: Option<T>, x| {
        Some(least.map_or(x, |least| least.minimum(x)))
      })
    };
    let magnitudes = || self.phase_crossings.iter().map(|x| x.magnitude);
    (
      nearest(&mut magnitudes().filter(|&m| m < one).map(|m| one / m)),
      nearest(&mut magnitudes().filter(|&m| m >= one)))
  }
}

/// The loop of vehicle and controller, broken at the gimbal command.
#[derive(Clone, Debug, PartialEq)]
pub struct PitchLoop<T: RealField>
{
  pub plane: PitchPlane<T>,
  pub control: ControlDesign<T>,
}

impl<T: RealField> PitchLoop<T>
{
  /// Deflection commanded per rad of sensed attitude, equation (10.8).
  pub fn controller_response(&self, angular_frequency: T) -> Complex<T>
  {
    let control = &self.control;
    let w = control.natural_frequency;
    let two = T::from_f64(2.0);
    let effectiveness = self.plane.control_effectiveness();
    let mut response = Complex
    {
      real: w * w / effectiveness,
      imaginary:
        two * control.damping_ratio * w * angular_frequency / effectiveness,
    };
    for filter in &control.filters
    {
      response = response * filter.frequency_response(angular_frequency);
    }
    let lag = angular_frequency * control.delay;
    let delay = Complex { real: lag.cosine(), imaginary: -lag.sine() };
    let ratio =
      angular_frequency / control.actuator.natural_frequency();
    let actuator = Complex
    {
      real: T::one() - ratio * ratio,
      imaginary: two * control.actuator.damping_ratio() * ratio,
    };
    response * delay / actuator
  }

  /// The loop gain at an angular frequency in rad/s; -1 is the boundary of
  /// stability.
  pub fn loop_gain(&self, angular_frequency: T) -> Complex<T>
  {
    self.controller_response(angular_frequency)
      * self.plane.attitude_response(angular_frequency)
  }

  /// Margins between 0.01 and 100 rad/s.
  pub fn margins(&self) -> StabilityMargins<T>
  {
    let (lowest, highest) = (T::from_f64(0.01), T::from_f64(100.0));
    StabilityMargins
    {
      gain_crossings: gain_crossings(
        |w| self.loop_gain(w), lowest, highest, FREQUENCY_SAMPLES),
      phase_crossings: phase_crossings(
        |w| self.loop_gain(w), lowest, highest, FREQUENCY_SAMPLES),
      unstable_poles: self.unstable_poles(),
    }
  }

  /// Closed-loop poles with a positive real part, by the argument principle:
  /// equation (10.9).
  fn unstable_poles(&self) -> usize
  {
    let one = T::one();
    let size = self.plane.mass.rows();
    // The characteristic function over a polynomial of its degree with all its
    // roots at -1 rad/s: constant at infinity, no poles on the right.
    let degree = 2 * (size - 1) + usize::from(self.plane.speed.is_some());
    let function = |w: T| {
      let s = Complex::from_angular_frequency(w);
      let (attitude, mut value) = self.plane.sensed_attitude(s);
      value = value
        * (Complex { real: one, imaginary: T::zero() }
          + self.controller_response(w) * attitude);
      if self.plane.speed.is_some()
      {
        value = value * s;
      }
      let divisor = Complex { real: one, imaginary: w };
      for _ in 0..degree
      {
        value = value / divisor;
      }
      value
    };
    // From almost zero to far above everything, in equal steps of the
    // logarithm.
    let (lowest, highest) = (1.0e-5_f64, 1.0e4_f64);
    let samples = 4 * FREQUENCY_SAMPLES;
    let step = (highest / lowest).ln() / samples as f64;
    let mut turned = T::zero();
    let mut last = function(T::from_f64(lowest));
    for i in 1..=samples
    {
      let next = function(T::from_f64(lowest * (step * i as f64).exp()));
      turned = turned + (next / last).argument();
      last = next;
    }
    if !turned.is_finite()
    {
      return degree;
    }
    // Both halves of the axis: 2 turned = -2 pi Z.
    (-turned.to_f64() / core::f64::consts::PI).round().max(0.0) as usize
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use cosmos_dynamics::attitude_control::{
    BendingMode, PlanarVehicle, SloshMass, TransferFunction, Polynomial};

  const MASS: f64 = 3.0e6;
  const INERTIA: f64 = 3.0e9;
  const THRUST: f64 = 5.0e7;
  const ARM: f64 = 45.0;

  /// One slosh mass (8 m forward of the centre of mass, 3e5 kg) and one bending
  /// mode, orthogonal to rigid motion, written into the matrices by hand.
  fn plane(with_parts: bool) -> PitchPlane<f64>
  {
    let a = THRUST / MASS;
    let (m, x, w, z) = (3.0e5, ARM + 8.0, 2.2, 0.02);
    // Generalized mass, frequency, damping, and the shape at the gimbal, the
    // slosh mass and the sensor.
    let (mb, wb, zb) = (2.0e6, 5.0, 0.01);
    let (f0, s0, fs, ss, sensor) = (1.0, -0.03, -0.4, 0.004, 0.02);
    let size = if with_parts { 4 } else { 2 };
    let mut mass = DenseMatrix::zeros(size, size);
    let mut damping = DenseMatrix::zeros(size, size);
    let mut elastic = DenseMatrix::zeros(size, size);
    let mut stiffness = DenseMatrix::zeros(size, size);
    mass.set(0, 0, MASS);
    mass.set(0, 1, -MASS * ARM);
    mass.set(1, 0, -MASS * ARM);
    mass.set(1, 1, INERTIA + MASS * ARM * ARM);
    let mut control = vec![-THRUST, 0.0];
    let mut sensors = vec![0.0, 0.0];
    if with_parts
    {
      for (i, j, value) in [
        (0, 2, m), (1, 2, -m * x), (2, 2, m), (2, 3, m * fs), (3, 3, mb)]
      {
        mass.set(i, j, value);
        mass.set(j, i, value);
      }
      damping.set(2, 2, 2.0 * z * w * m);
      damping.set(3, 3, 2.0 * zb * wb * mb);
      elastic.set(3, 3, mb * wb * wb);
      stiffness.set(3, 3, mb * wb * wb - THRUST * f0 * s0);
      stiffness.set(2, 2, m * w * w);
      stiffness.set(2, 3, -a * m * ss);
      stiffness.set(3, 2, -a * m * ss);
      stiffness.set(1, 2, a * m);
      stiffness.set(0, 3, -THRUST * s0);
      stiffness.set(1, 3, -THRUST * f0);
      control.extend([0.0, -THRUST * f0]);
      sensors.extend([0.0, sensor]);
    }
    PitchPlane
    {
      mass, damping, elastic, stiffness, control, sensor: sensors,
      aerodynamic: vec![0.0; size], axial_acceleration: a, speed: None,
    }
  }

  fn planar_vehicle() -> PlanarVehicle<f64>
  {
    PlanarVehicle::new(
      MASS, INERTIA, THRUST, ARM,
      Some(SloshMass
      {
        mass: 3.0e5, station: 8.0, natural_frequency: 2.2,
        damping_ratio: 0.02,
      }),
      Some(BendingMode
      {
        generalized_mass: 2.0e6, natural_frequency: 5.0, damping_ratio: 0.01,
        geometric_stiffness: 0.0, gimbal_displacement: 1.0,
        gimbal_slope: -0.03, slosh_displacement: -0.4, slosh_slope: 0.004,
        sensor_slope: 0.02,
      })).unwrap()
  }

  /// `attitude_control` derives the vehicle with one slosh mass and one mode
  /// by itself, about the centre of mass instead of O, and as polynomials.
  #[test]
  fn one_tank_and_one_mode_agree_with_the_planar_vehicle()
  {
    let (here, there) =
      (plane(true), planar_vehicle().sensed_attitude_response());
    for i in 0..60
    {
      let w = 0.05 * 1.12_f64.powi(i);
      let (found, expected) =
        (here.attitude_response(w), there.frequency_response(w));
      assert!((found - expected).magnitude() < 1.0e-9 * expected.magnitude(),
        "{w} rad/s: {found:?} {expected:?}");
    }
    assert!((here.center_of_mass() - ARM).abs() < 1.0e-12);
    assert!((here.inertia() / INERTIA - 1.0).abs() < 1.0e-12);
    assert!((here.control_effectiveness() - THRUST * ARM / INERTIA).abs()
      < 1.0e-12);
  }

  /// A rigid vehicle in the air: theta'' = mu theta_air + ... has the closed
  /// form L / (s^2 - mu) once the lift is too small to move the path.
  #[test]
  fn an_unstable_rigid_vehicle()
  {
    let mut rigid = plane(false);
    rigid.speed = Some(1.0e12);
    // A pure couple of the air, 1e9 N m/rad.
    rigid.aerodynamic = vec![0.0, 1.0e9];
    assert!((rigid.aerodynamic_instability() - 1.0 / 3.0).abs() < 1.0e-12);
    for w in [0.1, 1.0, 10.0]
    {
      let expected = -(THRUST * ARM / INERTIA) / (w * w + 1.0 / 3.0);
      let found = rigid.attitude_response(w);
      assert!((found.real / expected - 1.0).abs() < 1.0e-9);
      assert!(found.imaginary.abs() < 1.0e-9 * expected.abs());
    }
  }

  fn design(w: f64, damping: f64) -> ControlDesign<f64>
  {
    ControlDesign
    {
      natural_frequency: w, damping_ratio: damping, filters: vec![],
      actuator: GimbalActuator::new(30.0, 0.7, 0.2, 0.3).unwrap(), delay: 0.0,
    }
  }

  /// The argument principle against Hurwitz's determinants of the closed loop:
  /// some of these loops are stable and some are not.
  #[test]
  fn unstable_poles_are_counted()
  {
    let there = planar_vehicle().sensed_attitude_response();
    let effectiveness = THRUST * ARM / INERTIA;
    let mut stable = 0;
    for w in [0.05, 0.2, 0.5, 1.0, 2.0, 4.0]
    {
      for damping in [0.1, 0.5, 1.0]
      {
        let here =
          PitchLoop { plane: plane(true), control: design(w, damping) };
        let controller = TransferFunction
        {
          numerator: Polynomial::new(
            &[w * w / effectiveness, 2.0 * damping * w / effectiveness]),
          denominator: Polynomial::new(
            &[1.0, 1.4 / 30.0, 1.0 / 900.0]),
        };
        let closed = there.in_series_with(&controller).closed_loop_polynomial();
        let found = here.margins().unstable_poles;
        assert_eq!(found == 0, closed.is_hurwitz(), "{w} {damping}: {found}");
        assert_eq!(found % 2, 0, "complex poles come in pairs");
        stable += usize::from(found == 0);
      }
    }
    assert!(stable > 2 && stable < 16, "{stable} of 18 loops are stable");
  }

  /// A double integrator with rate feedback alone in the way: the crossover
  /// and its phase have closed forms.
  #[test]
  fn margins_of_a_rigid_vehicle()
  {
    let mut control = design(0.5, 0.8);
    control.actuator = GimbalActuator::new(1.0e6, 0.7, 0.2, 0.3).unwrap();
    control.delay = 0.1;
    let margins = PitchLoop { plane: plane(false), control }.margins();
    let (w, z) = (0.5_f64, 0.8_f64);
    // |L| = 1: x^2 = 4 z^2 x + 1 with x = (omega / w)^2.
    let b = 4.0 * z * z;
    let x = 0.5 * (b + (b * b + 4.0).sqrt());
    let crossing = w * x.sqrt();
    assert_eq!(margins.gain_crossings.len(), 1);
    assert!((margins.gain_crossings[0].angular_frequency / crossing - 1.0).abs()
      < 1.0e-5);
    let phase = (2.0 * z * x.sqrt()).atan() - 0.1 * crossing;
    assert!((margins.phase_margin().unwrap() - phase).abs() < 1.0e-5);
    // A delay limits the gain from above only.
    let (up, down) = margins.gain_margins();
    assert!(up.unwrap() > 1.0 && down.is_none());
    assert_eq!(margins.unstable_poles, 0);
  }

  /// At its own frequency the actuator is a quarter turn behind and gives
  /// 1 / (2 zeta); far above it the command arrives reversed.
  #[test]
  fn the_actuator_lags()
  {
    let control = design(0.5, 0.8);
    let pitch = PitchLoop { plane: plane(false), control };
    let effectiveness = THRUST * ARM / INERTIA;
    let response = |w: f64| {
      let command = Complex
      {
        real: 0.25 / effectiveness, imaginary: 0.8 * w / effectiveness,
      };
      pitch.controller_response(w) / command
    };
    let resonance = response(30.0);
    assert!((resonance - Complex { real: 0.0, imaginary: -1.0 / 1.4 })
      .magnitude() < 1.0e-12);
    let above = response(3.0e4);
    assert!((above.real * 1.0e6 + 1.0).abs() < 1.0e-5, "{above:?}");
  }

  /// A loop that cannot be evaluated is not reported as stable.
  #[test]
  fn a_loop_without_numbers_is_not_stable()
  {
    let control = design(f64::NAN, 0.8);
    let margins = PitchLoop { plane: plane(false), control }.margins();
    assert_eq!(margins.unstable_poles, 2);
  }

  /// Residual of a complex system, and the determinant of a triangular one
  /// whose rows were exchanged.
  #[test]
  fn elimination()
  {
    let c = |real: f64, imaginary: f64| Complex { real, imaginary };
    let matrix = vec![
      vec![c(0.0, 0.0), c(2.0, -1.0), c(1.0, 1.0)],
      vec![c(3.0, 1.0), c(1.0, 0.0), c(0.0, 4.0)],
      vec![c(1.0, 0.0), c(0.0, -2.0), c(5.0, 0.0)]];
    let right = vec![c(1.0, 0.0), c(0.0, 2.0), c(-1.0, 1.0)];
    let (x, _) = solve(matrix.clone(), right.clone());
    for (row, &b) in matrix.iter().zip(&right)
    {
      let sum = row.iter().zip(&x)
        .fold(c(0.0, 0.0), |sum, (&a, &x)| sum + a * x);
      assert!((sum - b).magnitude() < 1.0e-14);
    }
    let swapped = vec![
      vec![c(0.0, 0.0), c(3.0, 0.0)], vec![c(0.0, 2.0), c(7.0, 0.0)]];
    let (_, determinant) = solve(swapped, vec![c(1.0, 0.0); 2]);
    assert!((determinant - c(0.0, -6.0)).magnitude() < 1.0e-14);
  }
}
