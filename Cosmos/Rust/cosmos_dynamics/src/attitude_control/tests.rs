//! Tests that need several parts of the module at once: the feedback on the
//! rigid body of `crate::rigid_body`, the planar vehicle against Wie and
//! against the contract's particle equations, and whole sampled autopilots.
//!
//! The numbers T1 to T28 are those of section 13 of the derivation note.

use super::random_numbers::RandomNumbers;
use super::*;
use crate::gimbal::{GimbalActuator, GimbalAngles, GimbalState};
use crate::rigid_body::{
  project_quaternion, Model, State, Wrench, ANGULAR_VELOCITY_OFFSET,
  QUATERNION_OFFSET, STATE_DIMENSION,
};
use cosmos_numerical::linear_algebra::fixed_size::{
  cross, matrix_vector_product, norm, normalized_quaternion,
  quaternion_from_axis_angle, scale, Matrix3, Quaternion, Vector3,
};
use cosmos_numerical::ode::runge_kutta::state_vector::{
  runge_kutta_4_step_state, StateVector,
};

type BodyState = [f64; STATE_DIMENSION];

/// Wie, Problem 7.14 (p. 429), kg m^2.
const WIE_INERTIA: Matrix3<f64> =
  [[1200.0, 100.0, -200.0], [100.0, 2200.0, 300.0], [-200.0, 300.0, 3100.0]];

fn body_state(
  quaternion: Quaternion<f64>,
  angular_velocity_body: Vector3<f64>) -> BodyState
{
  State { quaternion, angular_velocity_body, ..State::default() }.to_array()
}

fn attitude_of(y: &BodyState) -> (Quaternion<f64>, Vector3<f64>)
{
  let state = State::from_array(y);
  (state.quaternion, state.angular_velocity_body)
}

/// One RK4 step of the rigid body with the torque recomputed in every stage.
fn closed_loop_step(
  inertia: &Matrix3<f64>,
  torque: impl Fn(&Quaternion<f64>, &Vector3<f64>) -> Vector3<f64>,
  y: &BodyState,
  time_step: f64) -> BodyState
{
  let model = Model::new(1.0, *inertia).unwrap();
  let right_hand_side = |_time: f64, y: &BodyState| {
    let (q, omega) = attitude_of(y);
    let torque_body = torque(&q, &omega);
    model.derivative_array(y, &Wrench { torque_body, ..Wrench::default() })
  };
  let mut next = runge_kutta_4_step_state(&right_hand_side, 0.0, y, time_step);
  project_quaternion(&mut next).unwrap();
  next
}

/// T10. The error energy (5.6) never increases, from tumbling starts far
/// beyond the slew rate, with unequal gains, products of inertia, and both
/// limits active; and the attitude arrives. The body tumbles so fast that the
/// gyroscopic torque exceeds the limited one: without the decoupling the energy
/// would rise.
#[test]
fn error_energy_never_increases_on_the_rigid_body()
{
  let feedback = QuaternionFeedback::new(
    [0.6, 0.25, 0.35], [0.5, 0.8, 1.2], [0.1, 0.03, 0.05],
    [0.02, 0.01, 0.015]).unwrap();
  let target = normalized_quaternion(&[0.3, -0.5, 0.7, 0.1]);
  let command = AttitudeCommand::hold(target);
  let time_step = 0.02;
  let mut acceleration_limit_acted = false;
  let mut random = RandomNumbers::new(4);
  for start in 0..6
  {
    let mut y =
      body_state(normalized_quaternion(&random.signed()), random.signed());
    let energy = |y: &BodyState| {
      let (q, omega) = attitude_of(y);
      feedback.lyapunov_function(&attitude_error(&command, &q, &omega))
    };
    let mut last = energy(&y);
    // 1000 s: up to 100 s to stop the tumbling, then a slow turn.
    for _ in 0..50_000
    {
      let (q, omega) = attitude_of(&y);
      let error = attitude_error(&command, &q, &omega);
      let wanted = feedback.feedback_angular_acceleration(&error);
      acceleration_limit_acted |=
        wanted != feedback.limited_angular_acceleration(&wanted);
      y = closed_loop_step(
        &WIE_INERTIA,
        |q, omega| feedback.commanded_torque(&WIE_INERTIA, &command, q, omega),
        &y,
        time_step);
      let now = energy(&y);
      assert!(now <= last + 1.0e-12, "start {start}: {last} to {now}");
      last = now;
    }
    assert!(last < 1.0e-20, "start {start}: energy {last} left");
  }
  assert!(acceleration_limit_acted);
}

/// T10. The proof of section 5.4 pointwise: with the clamp acting on any
/// subset of the axes, `V'` is not positive.
#[test]
fn error_energy_rate_is_never_positive()
{
  let feedback = QuaternionFeedback::new(
    [0.6, 0.25, 0.35], [0.5, 0.8, 1.2], [0.1, 0.03, 0.05],
    [0.02, 0.01, 0.015]).unwrap();
  let k = feedback.proportional_gain();
  let mut random = RandomNumbers::new(5);
  for _ in 0..200_000
  {
    let size = 10.0_f64.powf(random.between(-3.0, 1.0));
    let error = AttitudeError
    {
      quaternion:
        short_way_quaternion(&normalized_quaternion(&random.signed())),
      angular_velocity: scale(&random.signed::<3>(), size),
    };
    let alpha = feedback.limited_angular_acceleration(
      &feedback.feedback_angular_acceleration(&error));
    let e = [error.quaternion[1], error.quaternion[2], error.quaternion[3]];
    let kappa = (feedback.error_saturation() / norm(&e)).min(1.0);
    let rate: f64 = (0..3)
      .map(|i| error.angular_velocity[i] * (alpha[i] / k[i] + kappa * e[i]))
      .sum();
    assert!(rate <= 1.0e-15 * size, "V' = {rate}");
  }
}

/// T10, T13. Wie's Problem 7.14 with the controller of his Problem 7.16: a
/// rest-to-rest turn of 120 degrees stays on its axis (Theorem 7.1), and its
/// angle obeys `theta'' + c theta' + k sin(theta/2) = 0` (7.100), integrated
/// here on its own.
#[test]
fn equal_gains_turn_about_a_fixed_axis_as_in_wies_theorem()
{
  let (frequency, damping) = (0.03, 0.8);
  let feedback = QuaternionFeedback::new(
    [frequency; 3], [damping; 3], [10.0; 3], [10.0; 3]).unwrap();
  let command = AttitudeCommand::hold([1.0, 0.0, 0.0, 0.0]);
  let start = quaternion_from_scalar_last(&[0.5, 0.5, 0.5, -0.5]);
  let mut y = body_state(start, [0.0; 3]);
  let axis = scale(&[-1.0, -1.0, -1.0], 1.0 / 3.0_f64.sqrt());
  let mut angle = [120.0_f64.to_radians(), 0.0];
  let time_step = 0.1;
  for _ in 0..5000
  {
    y = closed_loop_step(
      &WIE_INERTIA,
      |q, omega| feedback.commanded_torque(&WIE_INERTIA, &command, q, omega),
      &y,
      time_step);
    let scalar = |_t: f64, x: &[f64; 2]| [
      x[1],
      -2.0 * damping * frequency * x[1]
        - 2.0 * frequency * frequency * (0.5 * x[0]).sin(),
    ];
    angle = runge_kutta_4_step_state(&scalar, 0.0, &angle, time_step);
    let (q, omega) = attitude_of(&y);
    let vector = rotation_vector(&q);
    for i in 0..3
    {
      assert!((vector[i] - angle[0] * axis[i]).abs() < 1.0e-9);
      assert!((omega[i] - angle[1] * axis[i]).abs() < 1.0e-10);
    }
  }
  // Within 500 s, as the problem asks.
  assert!(angle[0].abs() < 1.0e-3);
}

/// T7. The closed loop does not see the sign of the quaternion.
#[test]
fn antipodal_quaternions_get_the_same_torque()
{
  let feedback = QuaternionFeedback::new(
    [0.6, 0.25, 0.35], [0.5, 0.8, 1.2], [0.1, 0.03, 0.05],
    [0.02, 0.01, 0.015]).unwrap();
  let negated = |q: &Quaternion<f64>| [-q[0], -q[1], -q[2], -q[3]];
  let command = |quaternion| AttitudeCommand
  {
    quaternion,
    angular_velocity: [0.01, -0.02, 0.0],
    angular_acceleration: [0.0, 0.001, 0.0],
  };
  let target = normalized_quaternion(&[0.3, -0.5, 0.7, 0.1]);
  let omega = [0.05, -0.02, 0.01];
  let mut random = RandomNumbers::new(6);
  for _ in 0..1000
  {
    let q = normalized_quaternion(&random.signed());
    let torque = |target: &Quaternion<f64>, q: &Quaternion<f64>| {
      feedback.commanded_torque(&WIE_INERTIA, &command(*target), q, &omega)
    };
    let reference = torque(&target, &q);
    assert_eq!(torque(&target, &negated(&q)), reference);
    assert_eq!(torque(&negated(&target), &q), reference);
  }
  // Exactly 180 degrees from the target and at rest: a torque, not zero.
  let hold = AttitudeCommand::hold([1.0, 0.0, 0.0, 0.0]);
  let half_turn = [0.0, 0.0, 0.6, 0.8];
  let torque = feedback.commanded_torque(
    &WIE_INERTIA, &hold, &half_turn, &[0.0; 3]);
  assert!(norm(&torque) > 1.0);
  assert_eq!(
    feedback.commanded_torque(
      &WIE_INERTIA, &hold, &negated(&half_turn), &[0.0; 3]),
    torque);
}

/// T11. A long turn from rest reaches the slew rate and never passes it, on any
/// axis.
#[test]
fn slew_rate_is_reached_and_not_exceeded()
{
  let limit = 0.02;
  let feedback = QuaternionFeedback::new(
    [0.3; 3], [0.9; 3], [limit; 3], [0.05; 3]).unwrap();
  let command = AttitudeCommand::hold([1.0, 0.0, 0.0, 0.0]);
  let axis = [0.6, 0.0, 0.8];
  let mut y =
    body_state(quaternion_from_axis_angle(&axis, 2.9), [0.0; 3]);
  let mut fastest: f64 = 0.0;
  for _ in 0..20_000
  {
    y = closed_loop_step(
      &WIE_INERTIA,
      |q, omega| feedback.commanded_torque(&WIE_INERTIA, &command, q, omega),
      &y,
      0.02);
    let (_, omega) = attitude_of(&y);
    assert!(omega.iter().all(|x| x.abs() <= limit));
    fastest = fastest.max(norm(&omega));
  }
  // The rate vector lies along the axis with length c Omega / c = Omega.
  assert!((fastest / limit - 1.0).abs() < 1.0e-6, "{fastest}");
  let (q, _) = attitude_of(&y);
  assert!(norm(&rotation_vector(&q)) < 1.0e-9);
}

/// T12. In the linear limit every axis is the second-order system that was
/// designed: the closed form, for three different designs at once and with
/// products of inertia.
#[test]
fn small_errors_follow_the_designed_second_order_response()
{
  let frequency = [0.9, 0.4, 0.6];
  let damping = [0.2, 0.7, 0.45];
  let feedback =
    QuaternionFeedback::new(frequency, damping, [1.0; 3], [1.0; 3]).unwrap();
  let command = AttitudeCommand::hold([1.0, 0.0, 0.0, 0.0]);
  let start = [1.0e-6, -2.0e-6, 1.5e-6];
  let size = norm(&start);
  let mut y = body_state(
    quaternion_from_axis_angle(&scale(&start, 1.0 / size), size), [0.0; 3]);
  let time_step = 0.01;
  for n in 1..=2500
  {
    y = closed_loop_step(
      &WIE_INERTIA,
      |q, omega| feedback.commanded_torque(&WIE_INERTIA, &command, q, omega),
      &y,
      time_step);
    let t = n as f64 * time_step;
    let angles = rotation_vector(&attitude_of(&y).0);
    for i in 0..3
    {
      let decay = damping[i] * frequency[i];
      let damped = frequency[i] * (1.0 - damping[i] * damping[i]).sqrt();
      let expected = start[i] * (-decay * t).exp()
        * ((damped * t).cos() + decay / damped * (damped * t).sin());
      assert!((angles[i] - expected).abs() < 1.0e-5 * start[i].abs());
    }
  }
}

/// T12. The same from the Jacobian of the closed loop: on each axis its
/// characteristic polynomial is `s^2 + 2 zeta omega_n s + omega_n^2`, and the
/// axes are decoupled.
#[test]
fn closed_loop_jacobian_has_the_designed_polynomial()
{
  let frequency = [0.9, 0.4, 0.6];
  let damping = [0.2, 0.7, 0.45];
  let feedback =
    QuaternionFeedback::new(frequency, damping, [1.0; 3], [1.0; 3]).unwrap();
  let target = normalized_quaternion(&[0.3, -0.5, 0.7, 0.1]);
  let command = AttitudeCommand::hold(target);
  let model = Model::new(1.0, WIE_INERTIA).unwrap();
  let acceleration = |angles: &Vector3<f64>, omega: &Vector3<f64>| {
    // The body turned from the target by small `angles`.
    let size = norm(angles);
    let turn = if size > 0.0
    {
      quaternion_from_axis_angle(&scale(angles, 1.0 / size), size)
    }
    else
    {
      [1.0, 0.0, 0.0, 0.0]
    };
    let q = cosmos_numerical::linear_algebra::fixed_size::hamilton_product(
      &target, &turn);
    let torque_body =
      feedback.commanded_torque(&WIE_INERTIA, &command, &q, omega);
    let rate = model.derivative_array(
      &body_state(q, *omega), &Wrench { torque_body, ..Wrench::default() });
    [
      rate[ANGULAR_VELOCITY_OFFSET],
      rate[ANGULAR_VELOCITY_OFFSET + 1],
      rate[ANGULAR_VELOCITY_OFFSET + 2],
    ]
  };
  let step = 1.0e-5;
  for j in 0..3
  {
    let mut plus = [0.0; 3];
    plus[j] = step;
    let minus = scale(&plus, -1.0);
    let (a, b) = (
      acceleration(&plus, &[0.0; 3]), acceleration(&minus, &[0.0; 3]));
    let (c, d) = (
      acceleration(&[0.0; 3], &plus), acceleration(&[0.0; 3], &minus));
    for i in 0..3
    {
      let is_diagonal = if i == j { 1.0 } else { 0.0 };
      let stiffness = -(a[i] - b[i]) / (2.0 * step);
      let resistance = -(c[i] - d[i]) / (2.0 * step);
      assert!(
        (stiffness - is_diagonal * frequency[i].powi(2)).abs() < 1.0e-9);
      assert!((resistance
        - is_diagonal * 2.0 * damping[i] * frequency[i]).abs() < 1.0e-9);
    }
  }
}

/// Section 5.5: a constant disturbance about a principal axis leaves the error
/// `J k e = T_d`. The inertia is chosen for the test.
#[test]
fn constant_disturbance_leaves_the_predicted_error()
{
  let inertia = [[2000.0, 0.0, 0.0], [0.0, 3000.0, 0.0], [0.0, 0.0, 4000.0]];
  let frequency = 0.5;
  let feedback = QuaternionFeedback::new(
    [frequency; 3], [0.8; 3], [1.0; 3], [1.0; 3]).unwrap();
  let command = AttitudeCommand::hold([1.0, 0.0, 0.0, 0.0]);
  let disturbance = 90.0;
  let mut y = body_state([1.0, 0.0, 0.0, 0.0], [0.0; 3]);
  for _ in 0..8000
  {
    y = closed_loop_step(
      &inertia,
      |q, omega| {
        let mut torque =
          feedback.commanded_torque(&inertia, &command, q, omega);
        torque[1] += disturbance;
        torque
      },
      &y,
      0.01);
  }
  let q = attitude_of(&y).0;
  let expected = disturbance / (inertia[1][1] * 2.0 * frequency * frequency);
  assert!((q[2] - expected).abs() < 1.0e-12);
}

/// T14. Crossover and phase margin (5.9) of the rigid loop (5.8).
#[test]
fn margins_of_the_rigid_loop_are_the_closed_form()
{
  for (frequency, damping) in [(0.8_f64, 0.7_f64), (0.3, 0.3), (2.0, 1.5)]
  {
    let open_loop = TransferFunction
    {
      numerator: Polynomial::new(
        &[frequency * frequency, 2.0 * damping * frequency]),
      denominator: Polynomial::new(&[0.0, 0.0, 1.0]),
    };
    let crossings =
      gain_crossings(|w| open_loop.frequency_response(w), 0.01, 100.0, 2000);
    assert_eq!(crossings.len(), 1);
    let z = damping * damping;
    let crossover =
      frequency * (2.0 * z + (4.0 * z * z + 1.0).sqrt()).sqrt();
    let margin = (2.0 * damping * crossover / frequency).atan();
    assert!((crossings[0].angular_frequency - crossover).abs() < 1.0e-13);
    assert!((crossings[0].phase_margin - margin).abs() < 1.0e-13);
  }
}

/// The transfer function of the law `K_p theta + K_d theta'`.
fn proportional_and_rate(gains: (f64, f64)) -> TransferFunction<f64>
{
  TransferFunction
  {
    numerator: Polynomial::new(&[gains.0, gains.1]),
    denominator: Polynomial::new(&[1.0]),
  }
}

/// T24. Wie (9.2)-(9.4) (p. 537), in his parameters, against the planar model
/// under the map of section 9.4 of the note, at complex frequencies.
#[test]
fn slosh_model_is_wies_pendulum_vehicle()
{
  let mut random = RandomNumbers::new(7);
  for _ in 0..500
  {
    // Wie: main body mass and inertia, pendulum mass and length, pivot `b`
    // behind the main body's centre of mass, gimbal arm.
    let main_mass = random.between(1.0e4, 9.0e5);
    let slosh_mass = main_mass * random.between(0.02, 0.5);
    let main_inertia = main_mass * random.between(20.0, 300.0);
    let length = random.between(0.3, 3.0);
    let pivot = random.between(-15.0, 10.0);
    let main_arm = random.between(15.0, 30.0);
    let thrust = random.between(5.0, 40.0) * (main_mass + slosh_mass);

    let slosh_squared = thrust / ((main_mass + slosh_mass) * length);
    let ratio = slosh_mass / main_mass;
    let coupling = slosh_mass * pivot * (pivot + length) / main_inertia;
    let pole_squared = slosh_squared * (1.0 + ratio + coupling);
    let zero_squared = pole_squared
      - slosh_squared * (ratio * pivot / main_arm + coupling);
    let gain = thrust * main_arm / main_inertia;

    let mass = main_mass + slosh_mass;
    let share = slosh_mass / mass;
    let bob = pivot + length;
    let station = -(1.0 - share) * bob;
    let vehicle = PlanarVehicle::new(
      mass,
      main_inertia + main_mass * (share * bob).powi(2)
        + slosh_mass * station * station,
      thrust,
      main_arm - share * bob,
      Some(SloshMass
      {
        mass: slosh_mass,
        station,
        natural_frequency: slosh_squared.sqrt(),
        damping_ratio: 0.0,
      }),
      None).unwrap();
    let response = vehicle.sensed_attitude_response();
    for s in [
      Complex { real: 0.3, imaginary: 0.7 },
      Complex { real: -1.0, imaginary: 6.0 },
      Complex { real: 2.0, imaginary: 0.0 },
    ]
    {
      let real = |x: f64| Complex { real: x, imaginary: 0.0 };
      let square = s * s;
      let wie = real(gain) * (square + real(zero_squared))
        / (square * (square + real(pole_squared)));
      let distance = (response.value(s) - wie).magnitude();
      assert!(distance < 1.0e-11 * wie.magnitude(), "{distance}");
    }
  }
}

/// T27. The response of the contract's flexible-body equations, slosh and
/// bending together.
///
/// Reference: NumPy 2.5.5. Six particles on a line at 2, 14, 27, 41, 55 and
/// 33 m from the gimbal, of 1.2e5, 0.9e5, 2.0e5, 1.5e5, 0.8e5 and 0.6e5 kg; the
/// last is the slosh mass. The mode is (1, -0.3, -0.7, -0.2, 0.9, -0.55) made
/// orthogonal to rigid motion. The nonlinear particle sums of
/// `Cosmos/VEHICLE_LIBRARY.md` were assembled in three dimensions and
/// linearized by central differences (step 1e-5), with thrust 1.2e7 N along the
/// slope of the mode at the gimbal.
#[test]
fn slosh_and_bending_agree_with_the_contracts_particle_equations()
{
  let vehicle = PlanarVehicle::new(
    7.0e5,
    184_088_714.285_714_27,
    1.2e7,
    27.757_142_857_142_856,
    Some(SloshMass
    {
      mass: 6.0e4,
      station: 5.242_857_142_857_143_8,
      natural_frequency: 2.4,
      damping_ratio: 0.01,
    }),
    Some(BendingMode
    {
      generalized_mass: 304_872.345_127_077_72,
      natural_frequency: 14.0,
      damping_ratio: 0.008,
      geometric_stiffness: 0.0,
      gimbal_displacement: 0.95,
      gimbal_slope: -0.07,
      slosh_displacement: -0.460_905_145_888_511_89,
      slosh_slope: 0.0,
      sensor_slope: 0.02,
    })).unwrap();
  let response = vehicle.sensed_attitude_response();
  for (s, expected) in [
    ((0.0, 1.0), (-1.812_204_220_57, 0.000_101_214_421_661)),
    ((0.0, 2.4), (-0.352_302_341_073, 0.007_386_276_731_29)),
    ((0.0, 14.2), (-0.093_757_808_390_1, 0.042_002_878_735)),
    ((0.5, 3.0), (-0.184_598_841_785, -0.058_462_147_768_6)),
    ((-1.0, 9.0), (-0.026_707_642_692, 0.004_073_688_705_84)),
  ]
  {
    let found = response.value(Complex { real: s.0, imaginary: s.1 });
    let expected = Complex { real: expected.0, imaginary: expected.1 };
    let distance = (found - expected).magnitude();
    assert!(
      distance < 1.0e-7 * expected.magnitude(),
      "{s:?}: {found:?} against {expected:?}");
  }
}

/// The rigid bar of section 9.6 of the note with a slosh mass. Round numbers
/// chosen for the test, not data of a vehicle.
fn bar_with_slosh(
  slosh_mass: f64,
  station: f64,
  slosh_frequency: f64,
  slosh_damping: f64) -> PlanarVehicle<f64>
{
  PlanarVehicle::new(
    1.0e6,
    3.0e8,
    2.0e7,
    30.0,
    Some(SloshMass
    {
      mass: slosh_mass,
      station,
      natural_frequency: slosh_frequency,
      damping_ratio: slosh_damping,
    }),
    None).unwrap()
}

/// T25. Undamped slosh is unstable exactly between
/// `-(1 - mu) a / omega_s^2` and the centre of percussion, for any gains.
#[test]
fn slosh_between_the_two_stations_is_unstable()
{
  for (slosh_mass, slosh_frequency) in
    [(1.0e5, 2.8), (3.0e4, 1.5), (2.5e5, 4.0)]
  {
    for design in [(0.8, 0.7), (0.2, 1.2), (3.0, 0.3)]
    {
      let is_stable = |station: f64| {
        let vehicle =
          bar_with_slosh(slosh_mass, station, slosh_frequency, 0.0);
        proportional_and_rate(vehicle.attitude_gains(design.0, design.1))
          .in_series_with(&vehicle.sensed_attitude_response())
          .closed_loop_polynomial()
          .is_hurwitz()
      };
      let (aft, forward) =
        bar_with_slosh(slosh_mass, 0.0, slosh_frequency, 0.0)
          .unstable_slosh_stations().unwrap();
      // a = 20 m/s^2, J / (m L) = 10 m.
      let expected_aft =
        -(1.0 - slosh_mass / 1.0e6) * 20.0 / slosh_frequency.powi(2);
      assert!((aft - expected_aft).abs() < 1.0e-14);
      assert!((forward - 10.0).abs() < 1.0e-14);
      for i in 0..=100
      {
        let inside = aft + (forward - aft) * (0.0005 + 0.00999 * i as f64);
        assert!(!is_stable(inside), "stable at {inside}");
      }
      for distance in [0.01, 0.5, 3.0, 8.0]
      {
        assert!(is_stable(aft - distance), "unstable at {}", aft - distance);
        assert!(
          is_stable(forward + distance), "unstable at {}", forward + distance);
      }
    }
  }
}

/// T25. The centre of mass itself is inside the unstable interval, and the
/// growing oscillation is where an independent root finder has it.
///
/// Reference: NumPy 2.5.5, `numpy.polynomial.polynomial.polyroots`, slosh mass
/// 1e5 kg at 3 m and 2.8 rad/s.
#[test]
fn unstable_slosh_grows_at_the_rate_of_the_root()
{
  let vehicle = bar_with_slosh(1.0e5, 3.0, 2.8, 0.0);
  let closed = proportional_and_rate(vehicle.attitude_gains(0.8, 0.7))
    .in_series_with(&vehicle.sensed_attitude_response())
    .closed_loop_polynomial();
  let root: Complex<f64> =
    Complex { real: 0.007_669_133_060_01, imaginary: 2.961_695_619_64 };
  let size: f64 = closed.coefficients().iter().enumerate()
    .map(|(i, c)| c.abs() * root.magnitude().powi(i as i32)).sum();
  assert!(closed.value(root).magnitude() < 1.0e-10 * size);
}

/// T25. Section 9.4: for this vehicle a slosh damping of 0.26 % is enough at
/// every station, and 0.24 % is not.
#[test]
fn light_slosh_damping_removes_the_instability()
{
  let is_stable = |station: f64, damping: f64| {
    let vehicle = bar_with_slosh(1.0e5, station, 2.8, damping);
    proportional_and_rate(vehicle.attitude_gains(0.8, 0.7))
      .in_series_with(&vehicle.sensed_attitude_response())
      .closed_loop_polynomial()
      .is_hurwitz()
  };
  for i in 0..=250
  {
    assert!(is_stable(-3.0 + 0.055 * i as f64, 0.0026));
  }
  assert!(!is_stable(3.85, 0.0024));
}

/// Section 9.6 of the note: a uniform free-free bar in its first mode. Round
/// numbers chosen for the test, not data of a vehicle.
struct Bar
{
  vehicle: PlanarVehicle<f64>,
  mode: BendingMode<f64>,
}

const BAR_LENGTH: f64 = 60.0;

fn bending_bar() -> Bar
{
  let (length, mass, thrust) = (BAR_LENGTH, 1.0e6, 2.0e7);
  // The first root of cos(x) cosh(x) = 1.
  let beta = 4.730_040_744_862_704_f64;
  assert!((beta.cos() * beta.cosh() - 1.0).abs() < 1.0e-12);
  let sigma = (beta.cosh() - beta.cos()) / (beta.sinh() - beta.sin());
  let slope = |xi: f64| {
    let x = beta * xi;
    0.5 * beta / length
      * (x.sinh() - x.sin() - sigma * (x.cosh() + x.cos()))
  };
  // K_g = -integral of N phi'^2, N = T (1 - xi), by Simpson's rule.
  let panels = 2000;
  let integral: f64 = (0..=panels)
    .map(|i| {
      let xi = i as f64 / panels as f64;
      let weight = if i == 0 || i == panels { 1.0 }
        else if i % 2 == 1 { 4.0 } else { 2.0 };
      weight * (1.0 - xi) * (slope(xi) * length).powi(2)
    })
    .sum::<f64>() / (3.0 * panels as f64);
  assert!((integral - 6.185_102_834_73).abs() < 1.0e-9);
  let mode = BendingMode
  {
    generalized_mass: mass / 4.0,
    natural_frequency: 20.0,
    damping_ratio: 0.01,
    geometric_stiffness: -integral * thrust / length,
    gimbal_displacement: 1.0,
    gimbal_slope: slope(0.0),
    slosh_displacement: 0.0,
    slosh_slope: 0.0,
    sensor_slope: slope(0.6),
  };
  let vehicle = PlanarVehicle::new(
    mass, mass * length * length / 12.0, thrust, length / 2.0, None,
    Some(mode)).unwrap();
  Bar { vehicle, mode }
}

/// T26. The table of section 9.6 (reference: NumPy 2.5.5, `polyroots` and
/// SciPy 1.18.1, `brentq`), and the two statements behind it: the notch
/// multiplies the loop gain at its centre by `zeta_z / zeta_p`, and it takes
/// the phase (6.3) at the rigid-body crossover.
#[test]
fn notch_gives_the_margins_it_was_designed_for()
{
  let bar = bending_bar();
  let center = bar.vehicle.bending_frequency().unwrap();
  assert!((center - 19.948_673_23).abs() < 1.0e-7);
  let rigid_and_bending =
    proportional_and_rate(bar.vehicle.attitude_gains(0.8, 0.7))
      .in_series_with(&bar.vehicle.sensed_attitude_response());
  let (zero_damping, pole_damping) = (0.1, 0.7);
  let quadratic = |damping: f64| {
    Polynomial::new(&[1.0, 2.0 * damping / center, 1.0 / (center * center)])
  };
  let notch = TransferFunction
  {
    numerator: quadratic(zero_damping),
    denominator: quadratic(pole_damping),
  };
  let with_notch = rigid_and_bending.in_series_with(&notch);

  assert!(!rigid_and_bending.closed_loop_polynomial().is_hurwitz());
  assert!(with_notch.closed_loop_polynomial().is_hurwitz());

  let bare = rigid_and_bending.frequency_response(center).magnitude();
  let notched = with_notch.frequency_response(center).magnitude();
  assert!((bare - 3.200_015_2).abs() < 1.0e-6);
  assert!((notched / bare - zero_damping / pole_damping).abs() < 1.0e-13);

  // Only the rigid-body crossover is left with the notch.
  let crossing = |open_loop: &TransferFunction<f64>, highest: f64| {
    let all = gain_crossings(
      |w| open_loop.frequency_response(w), 0.1, highest, 4000);
    assert_eq!(all.len(), 1);
    all[0]
  };
  let before = crossing(&rigid_and_bending, 10.0);
  let after = crossing(&with_notch, 1000.0);
  assert!((before.angular_frequency - 1.229_481_8).abs() < 1.0e-6);
  assert!((before.phase_margin.to_degrees() - 65.072_642).abs() < 1.0e-5);
  assert!((after.angular_frequency - 1.225_662_9).abs() < 1.0e-6);
  assert!((after.phase_margin.to_degrees() - 60.776_285).abs() < 1.0e-5);

  // (6.3), exact form.
  let x = after.angular_frequency / center;
  let lag = (2.0 * pole_damping * x / (1.0 - x * x)).atan()
    - (2.0 * zero_damping * x / (1.0 - x * x)).atan();
  let without = rigid_and_bending.frequency_response(after.angular_frequency);
  let phase_without = Complex
  {
    real: -without.real,
    imaginary: -without.imaginary,
  }.argument();
  assert!((phase_without - after.phase_margin - lag).abs() < 1.0e-12);
}

/// T28. The same bar in time, with the sampled notch: the gimbal command is
/// computed every 5 ms from the sensor and held. The bending grows without the
/// notch and dies out with it, at the rates of the closed-loop roots.
///
/// Reference: NumPy 2.5.5, `polyroots` of the continuous loop: +0.4397 1/s
/// without and -0.1131 1/s with the notch. The hold adds half a sample of
/// delay, which moves the rates by a few hundredths.
#[test]
fn sampled_notch_stabilizes_the_bending_vehicle()
{
  let bar = bending_bar();
  let mode = bar.mode;
  let (thrust, arm, inertia) = (2.0e7, 30.0, 3.0e8);
  let m = mode.generalized_mass;
  let stiffness = m * mode.natural_frequency.powi(2)
    + mode.geometric_stiffness
    - thrust * mode.gimbal_displacement * mode.gimbal_slope;
  // (9.2) of the note without slosh; the state is (theta, q, theta', q').
  let derivative = |deflection: f64, y: &[f64; 4]| [
    y[2],
    y[3],
    -(thrust * arm * deflection
      + thrust * (mode.gimbal_displacement + arm * mode.gimbal_slope) * y[1])
      / inertia,
    (thrust * mode.gimbal_displacement * deflection - stiffness * y[1])
      / m - 2.0 * mode.damping_ratio * mode.natural_frequency * y[3],
  ];
  let sample_time = 0.005;
  let (attitude_gain, rate_gain) = bar.vehicle.attitude_gains(0.8, 0.7);
  let notch = SecondOrderFilter::notch(
    bar.vehicle.bending_frequency().unwrap(), 0.1, 0.7, sample_time).unwrap();
  // The final attitude, and the mean growth rate of the bending amplitude
  // between 10 s and 30 s.
  let run = |use_notch: bool| {
    let mut y = [0.02, 0.0, 0.0, 0.0];
    let measured = |y: &[f64; 4]| {
      attitude_gain * (y[0] + mode.sensor_slope * y[1])
        + rate_gain * (y[2] + mode.sensor_slope * y[3])
    };
    let mut memory = notch.steady_state(measured(&y));
    let (mut early, mut late): (f64, f64) = (0.0, 0.0);
    for n in 0..6000
    {
      let raw = measured(&y);
      let update = notch.update(&memory, raw);
      memory = update.state;
      let deflection = if use_notch { update.output } else { raw };
      for _ in 0..2
      {
        y = runge_kutta_4_step_state(
          &|_t: f64, y: &[f64; 4]| derivative(deflection, y),
          0.0,
          &y,
          sample_time / 2.0);
      }
      // One second holds three periods of the mode.
      if (1900..2100).contains(&n) { early = early.max(y[1].abs()); }
      if (5800..6000).contains(&n) { late = late.max(y[1].abs()); }
    }
    (y[0].abs(), (late / early).ln() / (3900.0 * sample_time))
  };
  let (attitude, rate) = run(true);
  assert!(attitude < 1.0e-6, "attitude {attitude}");
  assert!((rate + 0.1131).abs() < 0.02, "rate with the notch {rate}");
  let (_, rate) = run(false);
  assert!((rate - 0.4397).abs() < 0.05, "rate without the notch {rate}");
}

/// Super Heavy has 13 gimbaled and 20 fixed engines; everything else about this
/// vehicle is a round number for the test. Not data of a vehicle.
const GIMBALED: usize = 13;
const ENGINES: usize = 33;
const ENGINE_THRUST: f64 = 2.3e6;
const ANGLE_LIMIT: f64 = 0.26;
const RATE_LIMIT: f64 = 0.35;

fn booster_cluster() -> EngineCluster<f64>
{
  let mut mounts = Vec::new();
  for (count, radius, limit) in
    [(3, 1.0, ANGLE_LIMIT), (10, 2.6, ANGLE_LIMIT), (20, 4.1, 0.0)]
  {
    for i in 0..count
    {
      let angle = std::f64::consts::TAU * i as f64 / count as f64;
      let point = [0.0, radius * angle.cos(), radius * angle.sin()];
      mounts.push(if limit > 0.0
      {
        EngineMount::gimbaled(point, limit)
      }
      else
      {
        EngineMount::fixed(point, GimbalAngles::zero())
      });
    }
  }
  EngineCluster::new(&mounts).unwrap()
}

/// The rigid body and its actuators, integrated together.
#[derive(Clone)]
struct FlightState
{
  body: BodyState,
  gimbals: [GimbalState<f64>; GIMBALED],
}

impl StateVector<f64> for FlightState
{
  fn add_scaled(&self, factor: f64, direction: &Self) -> Self
  {
    Self
    {
      body: self.body.add_scaled(factor, &direction.body),
      gimbals: core::array::from_fn(
        |i| self.gimbals[i].add_scaled(factor, &direction.gimbals[i])),
    }
  }
}

/// T28. The whole loop of section 10 at 50 Hz: error, feedback, a notch and a
/// low-pass filter on each axis, acceleration limit, torque, allocation to 33
/// engines, second-order actuators with limits. A gimbaled engine fails after
/// 10 s and an outer one after 15 s, both on the same side. The attitude
/// converges, and no deflection or rate passes its limit.
#[test]
fn sampled_autopilot_flies_through_two_engine_failures()
{
  let inertia = [[3.0e7, 0.0, 0.0], [0.0, 1.2e9, 0.0], [0.0, 0.0, 1.2e9]];
  let model = Model::new(3.0e6, inertia).unwrap();
  let center_of_mass = [28.0, 0.05, -0.1];
  let cluster = booster_cluster();
  let actuator =
    GimbalActuator::new(20.0, 0.7, ANGLE_LIMIT, RATE_LIMIT).unwrap();
  let feedback = QuaternionFeedback::new(
    [0.8, 0.6, 0.6], [0.8; 3], [0.15, 0.1, 0.1], [0.15, 0.06, 0.06]).unwrap();
  let sample_time = 0.02;
  let notch = SecondOrderFilter::notch(15.0, 0.1, 0.6, sample_time).unwrap();
  let low_pass = SecondOrderFilter::low_pass(40.0, 0.7, sample_time).unwrap();
  let command = AttitudeCommand::hold(normalized_quaternion(
    &[0.9, 0.1, 0.4, -0.1]));

  let mut state = FlightState
  {
    body: body_state(
      normalized_quaternion(&[0.9, -0.1, 0.1, 0.1]), [0.02, -0.03, 0.01]),
    gimbals: [GimbalState::zero(); GIMBALED],
  };
  let mut thrusts: [f64; ENGINE_CAPACITY] =
    core::array::from_fn(|i| if i < ENGINES { ENGINE_THRUST } else { 0.0 });
  let filtered_start = feedback.feedback_angular_acceleration(
    &attitude_error(
      &command, &attitude_of(&state.body).0, &attitude_of(&state.body).1));
  let mut notch_memory = filtered_start.map(|x| notch.steady_state(x));
  let mut low_pass_memory = filtered_start.map(|x| low_pass.steady_state(x));

  let mut reached_rate_limit = false;
  let substeps = 4;
  for sample in 0..3000
  {
    if sample == 500 { thrusts[4] = 0.0; }
    if sample == 750 { thrusts[14] = 0.0; }
    let (q, omega) = attitude_of(&state.body);
    let error = attitude_error(&command, &q, &omega);
    let mut wanted = feedback.feedback_angular_acceleration(&error);
    for i in 0..3
    {
      let first = notch.update(&notch_memory[i], wanted[i]);
      let second = low_pass.update(&low_pass_memory[i], first.output);
      notch_memory[i] = first.state;
      low_pass_memory[i] = second.state;
      wanted[i] = second.output;
    }
    let torque = torque_from_angular_acceleration(
      &inertia, &omega, &feedback.limited_angular_acceleration(&wanted));
    let allocation = cluster.allocate(&thrusts, &center_of_mass, &torque);

    let right_hand_side = |_time: f64, y: &FlightState| {
      let mut angles = allocation.angles;
      for i in 0..GIMBALED
      {
        angles[i] = actuator.angles(&y.gimbals[i]);
      }
      let wrench = cluster.wrench(&thrusts, &angles, &center_of_mass);
      FlightState
      {
        body: model.derivative_array(&y.body, &Wrench
        {
          force_body: wrench.force,
          torque_body: wrench.torque,
          ..Wrench::default()
        }),
        gimbals: core::array::from_fn(
          |i| actuator.derivative(&y.gimbals[i], &allocation.angles[i])),
      }
    };
    for _ in 0..substeps
    {
      state = runge_kutta_4_step_state(
        &right_hand_side, 0.0, &state, sample_time / substeps as f64);
      project_quaternion(&mut state.body).unwrap();
      for gimbal in &mut state.gimbals
      {
        *gimbal = actuator.project(gimbal);
        assert!(gimbal.pitch.abs() <= ANGLE_LIMIT);
        assert!(gimbal.yaw.abs() <= ANGLE_LIMIT);
        assert!(gimbal.pitch_rate.abs() <= RATE_LIMIT);
        assert!(gimbal.yaw_rate.abs() <= RATE_LIMIT);
        reached_rate_limit |= gimbal.pitch_rate.abs() == RATE_LIMIT;
      }
    }
  }
  assert!(reached_rate_limit);
  let (q, omega) = attitude_of(&state.body);
  let error = attitude_error(&command, &q, &omega);
  let angle = norm(&rotation_vector(&error.quaternion));
  assert!(angle < 1.0e-5, "off by {angle} rad after 60 s");
  assert!(norm(&error.angular_velocity) < 1.0e-5);
  // The two failures are trimmed by steady deflections.
  assert!(state.gimbals.iter().any(|g| g.pitch.abs() + g.yaw.abs() > 1.0e-3));
}

/// Outside the air: the feedback through pulsed jets turns the coasting stage
/// and brings it to rest where the demand stays inside the deadband of the
/// jets, so that no pulse is left to fire. Inertia and jets are round numbers.
#[test]
fn jets_bring_a_coasting_stage_into_their_deadband()
{
  let inertia =
    [[1.0e7, 0.0, 0.0], [0.0, 3.0e8, 2.0e6], [0.0, 2.0e6, 3.0e8]];
  let maximum_torque = [2.0e5, 1.2e6, 1.2e6];
  let jets = PulsedJets::new(maximum_torque, 0.02, 0.4).unwrap();
  // Half of what the jets can do.
  let acceleration = [0.01, 0.002, 0.002];
  let feedback = QuaternionFeedback::new(
    [0.1; 3], [0.9; 3], [0.02; 3], acceleration).unwrap();
  let command = AttitudeCommand::hold([1.0, 0.0, 0.0, 0.0]);
  let torque = |q: &Quaternion<f64>, omega: &Vector3<f64>| {
    jets.average_torque(
      &feedback.commanded_torque(&inertia, &command, q, omega))
  };
  let mut y = body_state(
    normalized_quaternion(&[0.5, 0.3, -0.7, 0.2]), [0.005, 0.002, -0.004]);
  let mut fired = 0;
  for n in 0..40_000
  {
    y = closed_loop_step(&inertia, torque, &y, 0.1);
    let (q, omega) = attitude_of(&y);
    let made = torque(&q, &omega);
    assert!((0..3).all(|i| made[i].abs() <= maximum_torque[i]));
    // In the last 2000 s, count the steps in which any jet still fires.
    if n >= 20_000 && norm(&made) > 0.0 { fired += 1; }
  }
  let (q, omega) = attitude_of(&y);
  let error = attitude_error(&command, &q, &omega);
  // The deadband 0.05 tau_max = J k e gives the largest error at rest.
  for i in 0..3
  {
    let largest =
      0.05 * maximum_torque[i] / (inertia[i][i] * 2.0 * 0.1 * 0.1);
    assert!(error.quaternion[i + 1].abs() < 1.1 * largest);
  }
  assert_eq!(fired, 0);
}

/// Following a command that turns at a constant rate: with the feed-forward the
/// error goes to zero, without gyroscopic or lag residue.
#[test]
fn turning_command_is_followed_without_a_lag()
{
  let feedback = QuaternionFeedback::new(
    [0.6, 0.5, 0.5], [0.8; 3], [0.5; 3], [0.5; 3]).unwrap();
  let axis = [0.0, 0.6, 0.8];
  let rate = 0.05;
  let command_at = |time: f64| AttitudeCommand
  {
    quaternion: quaternion_from_axis_angle(&axis, rate * time),
    angular_velocity: scale(&axis, rate),
    angular_acceleration: [0.0; 3],
  };
  let model = Model::new(1.0, WIE_INERTIA).unwrap();
  let right_hand_side = |time: f64, y: &BodyState| {
    let (q, omega) = attitude_of(y);
    let torque_body = feedback.commanded_torque(
      &WIE_INERTIA, &command_at(time), &q, &omega);
    model.derivative_array(y, &Wrench { torque_body, ..Wrench::default() })
  };
  let mut y =
    body_state(normalized_quaternion(&[0.9, 0.2, 0.0, -0.1]), [0.0; 3]);
  let time_step = 0.02;
  for n in 0..4000
  {
    y = runge_kutta_4_step_state(
      &right_hand_side, n as f64 * time_step, &y, time_step);
    project_quaternion(&mut y).unwrap();
  }
  let (q, omega) = attitude_of(&y);
  let error =
    attitude_error(&command_at(4000.0 * time_step), &q, &omega);
  assert!(norm(&rotation_vector(&error.quaternion)) < 1.0e-9);
  // The torque that is left is the gyroscopic one of the steady turn.
  let torque = feedback.commanded_torque(
    &WIE_INERTIA, &command_at(4000.0 * time_step), &q, &omega);
  let gyroscopic = cross(&omega, &matrix_vector_product(&WIE_INERTIA, &omega));
  for i in 0..3
  {
    assert!((torque[i] - gyroscopic[i]).abs() < 1.0e-5);
  }
  assert_eq!(QUATERNION_OFFSET + 4, ANGULAR_VELOCITY_OFFSET);
}

/// The flight functions in single precision agree with double precision.
#[test]
fn single_precision_flight_functions_agree()
{
  let double = booster_cluster();
  let mounts: Vec<EngineMount<f32>> = double.mounts().iter()
    .map(|mount| EngineMount
    {
      gimbal_point: mount.gimbal_point.map(|x| x as f32),
      angle_limit: mount.angle_limit as f32,
      fixed_angles: GimbalAngles::zero(),
    })
    .collect();
  let single = EngineCluster::new(&mounts).unwrap();
  let mut thrusts: [f64; ENGINE_CAPACITY] =
    core::array::from_fn(|i| if i < ENGINES { ENGINE_THRUST } else { 0.0 });
  thrusts[2] = 0.0;
  let center = [28.0, 0.15, -0.1];
  let authority = double.torque_authority(&thrusts, &center);
  for fractions in [[0.2, 0.3, -0.4], [0.0, 0.1, 0.0], [5.0, 0.5, 0.5]]
  {
    let demand: Vector3<f64> =
      core::array::from_fn(|i| fractions[i] * authority[i]);
    let a = double.allocate(&thrusts, &center, &demand);
    let b = single.allocate(
      &thrusts.map(|x| x as f32),
      &center.map(|x| x as f32),
      &demand.map(|x| x as f32));
    for i in 0..GIMBALED
    {
      assert!((a.angles[i].pitch - b.angles[i].pitch as f64).abs() < 1.0e-5);
      assert!((a.angles[i].yaw - b.angles[i].yaw as f64).abs() < 1.0e-5);
      assert!(b.angles[i].pitch.abs() <= ANGLE_LIMIT as f32);
    }
  }
  let double = QuaternionFeedback::new(
    [0.6_f64, 0.25, 0.35], [0.5, 0.8, 1.2], [0.1; 3], [0.02; 3]).unwrap();
  let single = QuaternionFeedback::new(
    [0.6_f32, 0.25, 0.35], [0.5, 0.8, 1.2], [0.1; 3], [0.02; 3]).unwrap();
  let q = normalized_quaternion(&[0.2, 0.5, -0.4, 0.3]);
  let a = double.commanded_torque(
    &WIE_INERTIA,
    &AttitudeCommand::hold([1.0, 0.0, 0.0, 0.0]),
    &q,
    &[0.01, -0.02, 0.03]);
  let b = single.commanded_torque(
    &WIE_INERTIA.map(|row| row.map(|x| x as f32)),
    &AttitudeCommand::hold([1.0, 0.0, 0.0, 0.0]),
    &q.map(|x| x as f32),
    &[0.01, -0.02, 0.03]);
  for i in 0..3
  {
    assert!((a[i] - b[i] as f64).abs() < 1.0e-4);
  }
}

/// The planar vehicle rejects what cannot be a vehicle.
#[test]
fn planar_vehicle_rejects_parameters_outside_their_domain()
{
  let slosh = SloshMass
  {
    mass: 1.0e5,
    station: 5.0,
    natural_frequency: 2.0,
    damping_ratio: 0.01,
  };
  let make = |mass, inertia, thrust, arm, slosh| {
    PlanarVehicle::<f64>::new(mass, inertia, thrust, arm, slosh, None)
  };
  assert!(make(1.0e6, 3.0e8, 2.0e7, 30.0, Some(slosh)).is_ok());
  for bad in [0.0, -1.0, f64::NAN, f64::INFINITY]
  {
    let invalid = Err(AttitudeControlError::InvalidVehicleParameter);
    assert_eq!(make(bad, 3.0e8, 2.0e7, 30.0, None), invalid);
    assert_eq!(make(1.0e6, bad, 2.0e7, 30.0, None), invalid);
    assert_eq!(make(1.0e6, 3.0e8, bad, 30.0, None), invalid);
    assert_eq!(make(1.0e6, 3.0e8, 2.0e7, bad, None), invalid);
  }
  // A slosh mass that alone has more inertia than the whole vehicle.
  assert_eq!(
    make(1.0e6, 3.0e8, 2.0e7, 30.0, Some(SloshMass { station: 56.0, ..slosh })),
    Err(AttitudeControlError::MassMatrixNotPositiveDefinite));
  assert_eq!(
    make(1.0e6, 3.0e8, 2.0e7, 30.0, Some(SloshMass { mass: 1.0e6, ..slosh })),
    Err(AttitudeControlError::InvalidVehicleParameter));
  let bar = bending_bar();
  let with_mode = |mode| PlanarVehicle::new(
    1.0e6, 3.0e8, 2.0e7, 30.0, Some(slosh), Some(mode));
  assert!(with_mode(bar.mode).is_ok());
  // 0.25e6 (1 - 0.1 - 0.0083) kg against 1e5 kg times the square of this.
  assert_eq!(
    with_mode(BendingMode { slosh_displacement: 1.6, ..bar.mode }),
    Err(AttitudeControlError::MassMatrixNotPositiveDefinite));
  assert_eq!(
    with_mode(BendingMode { natural_frequency: 0.0, ..bar.mode }),
    Err(AttitudeControlError::InvalidNaturalFrequency));
  assert_eq!(
    with_mode(BendingMode { damping_ratio: -0.01, ..bar.mode }),
    Err(AttitudeControlError::InvalidDampingRatio));
}
