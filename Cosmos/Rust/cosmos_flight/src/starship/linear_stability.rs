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
  gain_crossings, phase_crossings, Complex, GainCrossing, PhaseCrossing,
  SecondOrderFilter};
use cosmos_dynamics::gimbal::GimbalActuator;
use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::dense_matrix::DenseMatrix;
use cosmos_numerical::linear_algebra::symmetric_eigen::
  generalized_symmetric_eigen_decomposition;

use super::aerodynamic_shape::surface_load;
use super::data::{ControlData, UnpublishedData};
use super::StarshipError;
use crate::simulation::vehicle::VehicleAerodynamics;
use crate::simulation::FlightVehicle;

/// Change of the angle of attack from which slopes are taken, rad.
const ANGLE_STEP: f64 = 1.0e-3;

/// Points at which a loop gain is sampled between two decades below one rad/s
/// and two above. A mode with half a percent of damping spans ten of them.
const FREQUENCY_SAMPLES: usize = 4000;

/// What the engines do and what is in the tanks at one instant.
#[derive(Clone, Debug, PartialEq)]
pub struct Loading<T>
{
  /// Of each tank of the vehicle, kg.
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
  /// m/s.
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

/// How far a loop is from instability.
#[derive(Clone, Debug, PartialEq)]
pub struct StabilityMargins<T: RealField>
{
  /// Ascending in frequency.
  pub gain_crossings: Vec<GainCrossing<T>>,
  /// Ascending in frequency.
  pub phase_crossings: Vec<PhaseCrossing<T>>,
  /// Of the closed loop, in the right half of the plane.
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
    let samples = 10 * FREQUENCY_SAMPLES;
    let step = (highest / lowest).ln() / samples as f64;
    let mut turned = T::zero();
    let mut last = function(T::from_f64(lowest));
    for i in 1..=samples
    {
      let next = function(T::from_f64(lowest * (step * i as f64).exp()));
      turned = turned + (next / last).argument();
      last = next;
    }
    // Both halves of the axis: 2 turned = -2 pi Z.
    (-turned.to_f64() / core::f64::consts::PI).round().max(0.0) as usize
  }
}
