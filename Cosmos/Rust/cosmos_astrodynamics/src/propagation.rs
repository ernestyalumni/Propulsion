//! Kepler propagation and the Runge–Kutta 8(9) pair.
//!
//! The stepper takes a caller-supplied derivative of a 6-vector. It does not
//! assume a gravitational model.

use crate::Vector3;

const KEPLER_TOLERANCE: f64 = 1e-12;
const RK89_STAGES: usize = 16;

/// Elliptic elements. Anomalies are radians. Only `eccentricity < 1` is
/// propagated.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeplerOrbit
{
  pub gravitational_parameter: f64,
  pub semimajor_axis: f64,
  pub eccentricity: f64,
  pub inclination: f64,
  pub right_ascension: f64,
  pub argument_of_periapsis: f64,
  pub mean_anomaly: f64,
}

/// Cartesian position and velocity in the caller's frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CartesianState
{
  pub position: Vector3,
  pub velocity: Vector3,
}

impl KeplerOrbit
{
  fn validate(self) -> Result<(), &'static str>
  {
    if !(self.gravitational_parameter > 0.0)
      || !(self.semimajor_axis > 0.0)
      || !self.inclination.is_finite()
      || !self.right_ascension.is_finite()
      || !self.argument_of_periapsis.is_finite()
      || !self.mean_anomaly.is_finite()
    {
      return Err("Kepler elements are not an ellipse");
    }
    if !(self.eccentricity >= 0.0) || !(self.eccentricity < 1.0)
    {
      return Err("Kepler propagation needs an ellipse");
    }
    Ok(())
  }

  /// Mean motion `n = sqrt(μ / a³)`, radians per time unit.
  pub fn mean_motion(self) -> Result<f64, &'static str>
  {
    self.validate()?;
    let cube = self.semimajor_axis
      * self.semimajor_axis
      * self.semimajor_axis;
    Ok((self.gravitational_parameter / cube).sqrt())
  }
}

fn wrap_two_pi(angle: f64) -> f64
{
  let turn = 2.0 * std::f64::consts::PI;
  let mut wrapped = angle.rem_euclid(turn);
  if wrapped < 0.0
  {
    wrapped += turn;
  }
  wrapped
}

/// Solve `M = E − e sin E` by Newton,
/// `E ← E − (E − e sin E − M) / (1 − e cos E)`.
/// The derivative is the one the notes use. Ellipses only, tolerance 1e-12.
pub fn eccentric_anomaly(
  mean_anomaly: f64,
  eccentricity: f64,
) -> Result<f64, &'static str>
{
  if !mean_anomaly.is_finite()
    || !(eccentricity >= 0.0)
    || !(eccentricity < 1.0)
  {
    return Err("Kepler solver needs an ellipse");
  }
  let mean = wrap_two_pi(mean_anomaly);
  let mut eccentric = if eccentricity < 0.8 { mean } else { std::f64::consts::PI };
  for _ in 0..100
  {
    let sine = eccentric.sin();
    let cosine = eccentric.cos();
    let residual = eccentric - eccentricity * sine - mean;
    let derivative = 1.0 - eccentricity * cosine;
    if !(derivative.abs() > 0.0)
    {
      return Err("Kepler derivative vanished");
    }
    eccentric -= residual / derivative;
    let updated = eccentric - eccentricity * eccentric.sin() - mean;
    if updated.abs() <= KEPLER_TOLERANCE
    {
      return Ok(eccentric);
    }
  }
  Err("Kepler solver did not converge")
}

fn true_anomaly(eccentric_anomaly: f64, eccentricity: f64) -> f64
{
  let cosine = eccentric_anomaly.cos();
  let sine = eccentric_anomaly.sin();
  let denominator = 1.0 - eccentricity * cosine;
  let cos_nu = (cosine - eccentricity) / denominator;
  let sin_nu =
    (1.0 - eccentricity * eccentricity).sqrt() * sine / denominator;
  sin_nu.atan2(cos_nu)
}

/// Position and velocity from elliptic elements.
pub fn kepler_state(orbit: KeplerOrbit) -> Result<CartesianState, &'static str>
{
  orbit.validate()?;
  let eccentric = eccentric_anomaly(orbit.mean_anomaly, orbit.eccentricity)?;
  let nu = true_anomaly(eccentric, orbit.eccentricity);
  let semilatus = orbit.semimajor_axis
    * (1.0 - orbit.eccentricity * orbit.eccentricity);
  let radius = semilatus / (1.0 + orbit.eccentricity * nu.cos());
  let radial_p = radius * nu.cos();
  let radial_q = radius * nu.sin();
  let speed = (orbit.gravitational_parameter / semilatus).sqrt();
  let velocity_p = -speed * nu.sin();
  let velocity_q = speed * (orbit.eccentricity + nu.cos());

  let (node_cos, node_sin) = (
    orbit.right_ascension.cos(),
    orbit.right_ascension.sin(),
  );
  let (inc_cos, inc_sin) = (orbit.inclination.cos(), orbit.inclination.sin());
  let (peri_cos, peri_sin) = (
    orbit.argument_of_periapsis.cos(),
    orbit.argument_of_periapsis.sin(),
  );
  // R3(−Ω) R1(−i) R3(−ω), columns are the perifocal axes.
  let px = node_cos * peri_cos - node_sin * peri_sin * inc_cos;
  let py = node_sin * peri_cos + node_cos * peri_sin * inc_cos;
  let pz = peri_sin * inc_sin;
  let qx = -node_cos * peri_sin - node_sin * peri_cos * inc_cos;
  let qy = -node_sin * peri_sin + node_cos * peri_cos * inc_cos;
  let qz = peri_cos * inc_sin;
  Ok(CartesianState {
    position: Vector3::new(
      px * radial_p + qx * radial_q,
      py * radial_p + qy * radial_q,
      pz * radial_p + qz * radial_q,
    ),
    velocity: Vector3::new(
      px * velocity_p + qx * velocity_q,
      py * velocity_p + qy * velocity_q,
      pz * velocity_p + qz * velocity_q,
    ),
  })
}

/// Advance the mean anomaly by `n Δt` and return the new Cartesian state.
pub fn propagate_kepler(
  mut orbit: KeplerOrbit,
  delta_time: f64,
) -> Result<CartesianState, &'static str>
{
  if !delta_time.is_finite()
  {
    return Err("Kepler time step");
  }
  let mean_motion = orbit.mean_motion()?;
  orbit.mean_anomaly += mean_motion * delta_time;
  kepler_state(orbit)
}

/// Order used in the step-size exponent, matching the Dart pair.
pub const RK89_ORDER: u32 = 8;

/// First abscissa after the zero stage. Copied from the Dart tableau.
pub const RK89_FIRST_NODE: f64 = 0.3462e-1;

/// Abscissae of the 16-stage pair. Entry 1 is 0.03462.
pub const RK89_NODES: [f64; RK89_STAGES] = [
  0.0,
  0.3462e-1,
  0.9702435063878044594828361677100617517633e-1,
  0.1455365259581706689224254251565092627645,
  0.561,
  0.2290079115904850126662751771814700052182,
  0.5449920884095149873337248228185299947818,
  0.645,
  0.4837500000000000000000000000000000000000,
  0.6757e-1,
  0.2500,
  0.6590650618730998549405331618649220295334,
  0.8206,
  0.9012,
  1.0,
  1.0,
];

/// Accepted weights, the Dart `_ch` row.
pub const RK89_WEIGHTS_HIGH: [f64; RK89_STAGES] = [
  0.1996996514886773085518508418098868756464e-1,
  0.0,
  0.0,
  0.0,
  0.0,
  0.0,
  0.0,
  2.191499304949330054530747099310837524864,
  0.8857071848208438030833722031786358862953e-1,
  0.1140560234865965622484956605091432032674,
  0.2533163805345107065564577734569651977347,
  -2.056564386240941011158999594595981300493,
  0.3408096799013119935160094894224543812830,
  0.0,
  0.0,
  0.4834231373823958314376726739772871714902e-1,
];

/// Low-order weights, the Dart `_c` row. Used only for the error.
pub const RK89_WEIGHTS_LOW: [f64; RK89_STAGES] = [
  0.1461197685842315252051541915018784713459e-1,
  0.0,
  0.0,
  0.0,
  0.0,
  0.0,
  0.0,
  -0.3915211862331339089410228267288242030810,
  0.2310932500289506415909675644868993669908,
  0.1274766769992852382560589467488989175618,
  0.2246434176204157731566981937082069688984,
  0.5684352689748512932705226972873692126743,
  0.5825871557215827200814768021863420902155e-1,
  0.1364317403482215641609022744494239843327,
  0.3057013983082797397721005067920369646664e-1,
  0.0,
];

/// Coupling matrix. Row `i` holds the weights of stages `0..i`.
pub const RK89_COUPLING: [[f64; 15]; RK89_STAGES] = [
  [
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  ],
  [
    0.3462e-1,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  ],
  [
    -0.389335438857287327017042687229284478532e-1,
    0.1359578945245091786499878854939346230295,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  ],
  [
    0.3638413148954266723060635628912731569111e-1,
    0.0,
    0.1091523944686280016918190688673819470733,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  ],
  [
    2.025763914393969636805657604282571047511,
    0.0,
    -7.638023836496292020387602153091964592952,
    6.173259922102322383581944548809393545442,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  ],
  [
    0.5112275589406060872792270881648288397197e-1,
    0.0,
    0.0,
    0.1770823794555021537929910813839068684087,
    0.80277624092225014536138698108025283759e-3,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  ],
  [
    0.1316006357975216279279871693164256985334,
    0.0,
    0.0,
    -0.2957276252669636417685183174672273730699,
    0.878137803564295237421124704053886667082e-1,
    0.6213052975225274774321435005639430026100,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  ],
  [
    0.7166666666666666666666666666666666666667e-1,
    0.0,
    0.0,
    0.0,
    0.0,
    0.3305533578915319409260346730051472207728,
    0.2427799754418013924072986603281861125606,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  ],
  [
    0.7180664062500000000000000000000000000000e-1,
    0.0,
    0.0,
    0.0,
    0.0,
    0.3294380283228177160744825466257672816401,
    0.1165190029271822839255174533742327183599,
    -0.3401367187500000000000000000000000000000e-1,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  ],
  [
    0.4836757646340646986611287718844085773549e-1,
    0.0,
    0.0,
    0.0,
    0.0,
    0.3928989925676163974333190042057047002852e-1,
    0.1054740945890344608263649267140088017604,
    -0.2143865284648312665982642293830533996214e-1,
    -0.1041229174627194437759832813847147895623,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  ],
  [
    -0.2664561487201478635337289243849737340534e-1,
    0.0,
    0.0,
    0.0,
    0.0,
    0.3333333333333333333333333333333333333333e-1,
    -0.1631072244872467239162704487554706387141,
    0.3396081684127761199487954930015522928244e-1,
    0.1572319413814626097110769806810024118077,
    0.2152267478031879552303534778794770376960,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  ],
  [
    0.3689009248708622334786359863227633989718e-1,
    0.0,
    0.0,
    0.0,
    0.0,
    -0.1465181576725542928653609891758501156785,
    0.2242577768172024345345469822625833796001,
    0.2294405717066072637090897902753790803034e-1,
    -0.35850052905728761357394424889330334334e-2,
    0.8669223316444385506869203619044453906053e-1,
    0.4383840651968337846196219974168630120572,
    0.0,
    0.0,
    0.0,
    0.0,
  ],
  [
    -0.4866012215113340846662212357570395295088,
    0.0,
    0.0,
    0.0,
    0.0,
    -6.304602650282852990657772792012007122988,
    -0.281245618289472564778284183790118418111,
    -2.679019236219849057687906597489223155566,
    0.518815663924157511565311164615012522024,
    1.365353187603341710683633635235238678626,
    5.885091088503946585721274891680604830712,
    2.802808786272062889819965117517532194812,
    0.0,
    0.0,
    0.0,
  ],
  [
    0.4185367457753471441471025246471931649633,
    0.0,
    0.0,
    0.0,
    0.0,
    6.724547581906459363100870806514855026676,
    -0.425444280164611790606983409697113064616,
    3.343279153001265577811816947557982637749,
    0.617081663117537759528421117507709784737,
    -0.929966123939932833937749523988800852013,
    -6.099948804751010722472962837945508844846,
    -3.002206187889399044804158084895173690015,
    0.2553202529443445472336424602988558373637,
    0.0,
    0.0,
  ],
  [
    -0.779374086122884664644623040843840506343,
    0.0,
    0.0,
    0.0,
    0.0,
    -13.93734253810777678786523664804936051203,
    1.252048853379357320949735183924200895136,
    -14.69150040801686878191527989293072091588,
    -0.494705058533141685655191992136962873577,
    2.242974909146236657906984549543692874755,
    13.36789380382864375813864978592679139881,
    14.39665048665068644512236935340272139005,
    -0.7975813331776800379127866056663258667437,
    0.4409353709534277758753793068298041158235,
    0.0,
  ],
  [
    2.058051337466886442151242368989994043993,
    0.0,
    0.0,
    0.0,
    0.0,
    22.35793772796803295519317565842520212899,
    0.90949810997556332745009198137971890783,
    35.89110098240264104710550686568482456493,
    -3.442515027624453437985000403608480262211,
    -4.865481358036368826566013387928704014496,
    -18.90980381354342625688427480879773032857,
    -34.26354448030451782929251177395134170515,
    1.264756521695642578827783499806516664686,
    0.0,
    0.0,
  ],
];

const fn sum_weights(values: &[f64; RK89_STAGES]) -> f64
{
  let mut total = 0.0;
  let mut index = 0;
  while index < RK89_STAGES
  {
    total += values[index];
    index += 1;
  }
  total
}

const _: () = assert!(RK89_NODES[1] == RK89_FIRST_NODE);
const _: () = assert!(RK89_FIRST_NODE == 0.03462);
const _: () = assert!(sum_weights(&RK89_WEIGHTS_HIGH) == 1.0);
const _: () = assert!(sum_weights(&RK89_WEIGHTS_LOW) == 1.0);

/// One accepted or rejected Runge–Kutta 8(9) step.
///
/// `state` is the high-order update (the `_ch` weights). `error` is the
/// Euclidean norm of that update minus the low-order update. The proposed
/// next step is positive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rk89Step
{
  pub state: [f64; 6],
  pub error: f64,
  pub next_step: f64,
  pub accepted: bool,
}

/// Controls for the adaptive 8(9) integrator. Tolerance defaults to 1e-9.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rk89Settings
{
  pub tolerance: f64,
  pub absolute_floor: f64,
  pub absolute_cap: f64,
  pub initial_step: f64,
  pub max_steps: usize,
}

impl Default for Rk89Settings
{
  fn default() -> Self
  {
    Self {
      tolerance: 1e-9,
      absolute_floor: 1e-5,
      absolute_cap: 1_000.0,
      initial_step: 60.0,
      max_steps: 100_000,
    }
  }
}

fn propose_step(
  step: f64,
  error: f64,
  tolerance: f64,
  absolute_floor: f64,
  absolute_cap: f64,
) -> f64
{
  let previous = step.abs();
  let ratio = if error == 0.0
  {
    f64::INFINITY
  }
  else
  {
    (tolerance / error).powf(1.0 / f64::from(RK89_ORDER))
  };
  let mut proposed = 0.9 * previous * ratio;
  if !proposed.is_finite()
  {
    proposed = 5.0 * previous;
  }
  let lower = 0.2 * previous;
  let upper = 5.0 * previous;
  if upper >= lower
  {
    proposed = proposed.clamp(lower, upper);
  }
  proposed.clamp(absolute_floor, absolute_cap)
}

/// One step of the 16-stage pair. The derivative is `dy/dt` at `(time, y)`.
pub fn rk89_step<Derivative>(
  time: f64,
  state: [f64; 6],
  step: f64,
  tolerance: f64,
  absolute_floor: f64,
  absolute_cap: f64,
  derivative: Derivative,
) -> Result<Rk89Step, &'static str>
where
  Derivative: Fn(f64, &[f64; 6]) -> [f64; 6],
{
  if !time.is_finite() || !step.is_finite() || !tolerance.is_finite()
  {
    return Err("Runge-Kutta 8(9) step");
  }
  if !(absolute_floor.is_finite())
    || !(absolute_cap.is_finite())
    || !(absolute_floor >= 0.0)
    || !(absolute_cap >= absolute_floor)
  {
    return Err("Runge-Kutta 8(9) step bounds");
  }
  let tolerance = tolerance.abs();
  let mut stages = [[0.0; 6]; RK89_STAGES];
  for stage in 0..RK89_STAGES
  {
    let mut argument = [0.0; 6];
    for earlier in 0..stage
    {
      let weight = RK89_COUPLING[stage][earlier];
      if weight == 0.0
      {
        continue;
      }
      for component in 0..6
      {
        argument[component] += weight * stages[earlier][component];
      }
    }
    let mut sample = state;
    for component in 0..6
    {
      sample[component] += argument[component];
    }
    let slope = derivative(time + RK89_NODES[stage] * step, &sample);
    for component in 0..6
    {
      stages[stage][component] = slope[component] * step;
    }
  }
  let mut high = state;
  let mut low = state;
  for stage in 0..RK89_STAGES
  {
    for component in 0..6
    {
      high[component] += RK89_WEIGHTS_HIGH[stage] * stages[stage][component];
      low[component] += RK89_WEIGHTS_LOW[stage] * stages[stage][component];
    }
  }
  let mut error_squared = 0.0;
  for component in 0..6
  {
    let difference = high[component] - low[component];
    error_squared += difference * difference;
  }
  let error = error_squared.sqrt();
  if !error.is_finite()
  {
    return Err("Runge-Kutta 8(9) error is not finite");
  }
  Ok(Rk89Step {
    state: high,
    error,
    next_step: propose_step(
      step,
      error,
      tolerance,
      absolute_floor,
      absolute_cap,
    ),
    accepted: error <= tolerance,
  })
}

/// Advance from `time` to `target`. A step whose error exceeds the tolerance
/// is rejected and retried at the reduced step.
pub fn rk89_propagate<Derivative>(
  mut time: f64,
  mut state: [f64; 6],
  target: f64,
  settings: Rk89Settings,
  derivative: Derivative,
) -> Result<[f64; 6], &'static str>
where
  Derivative: Fn(f64, &[f64; 6]) -> [f64; 6],
{
  if !time.is_finite()
    || !target.is_finite()
    || !settings.initial_step.is_finite()
    || settings.initial_step == 0.0
    || !settings.tolerance.is_finite()
  {
    return Err("Runge-Kutta 8(9) propagation");
  }
  let mut step_size = settings.initial_step.abs();
  let mut attempts = 0usize;
  while time != target
  {
    if attempts >= settings.max_steps
    {
      return Err("Runge-Kutta 8(9) step limit");
    }
    attempts += 1;
    let remaining = target - time;
    let direction = if remaining > 0.0 { 1.0 } else { -1.0 };
    let magnitude = remaining.abs().min(step_size);
    let trial = rk89_step(
      time,
      state,
      direction * magnitude,
      settings.tolerance,
      settings.absolute_floor,
      settings.absolute_cap,
      &derivative,
    )?;
    step_size = trial.next_step;
    if !trial.accepted
    {
      continue;
    }
    state = trial.state;
    if magnitude == remaining.abs()
    {
      time = target;
    }
    else
    {
      time += direction * magnitude;
    }
  }
  Ok(state)
}

#[cfg(test)]
mod tests
{
  use super::*;
  use std::f64::consts::PI;

  fn separation(left: CartesianState, right: CartesianState) -> f64
  {
    let dr = left.position.sub(right.position);
    let dv = left.velocity.sub(right.velocity);
    (dr.norm() * dr.norm() + dv.norm() * dv.norm()).sqrt()
  }

  fn state_norm(state: &[f64; 6]) -> f64
  {
    state.iter().map(|value| value * value).sum::<f64>().sqrt()
  }

  #[test]
  fn circular_orbit_returns_after_one_period()
  {
    let orbit = KeplerOrbit {
      gravitational_parameter: 1.0,
      semimajor_axis: 1.0,
      eccentricity: 0.0,
      inclination: 0.0,
      right_ascension: 0.0,
      argument_of_periapsis: 0.0,
      mean_anomaly: 0.0,
    };
    let start = kepler_state(orbit).unwrap();
    assert!((start.position.x - 1.0).abs() < 1e-15);
    assert!(start.position.y.abs() < 1e-15);
    assert!(start.position.z.abs() < 1e-15);
    assert!(start.velocity.x.abs() < 1e-15);
    assert!((start.velocity.y - 1.0).abs() < 1e-15);
    assert!(start.velocity.z.abs() < 1e-15);
    let end = propagate_kepler(orbit, 2.0 * PI).unwrap();
    let period_error = separation(start, end);
    assert!(
      period_error < 1e-10,
      "period error {period_error:.3e}"
    );
  }

  #[test]
  fn eccentric_anomaly_meets_the_newton_residual()
  {
    let mean_anomaly = 0.5;
    let eccentricity = 0.1;
    let eccentric = eccentric_anomaly(mean_anomaly, eccentricity).unwrap();
    let residual = (eccentric
      - eccentricity * eccentric.sin()
      - mean_anomaly)
      .abs();
    assert!(residual < 1e-12, "residual {residual:.3e}");
  }

  #[test]
  fn rk89_first_node_is_the_dart_abscissa()
  {
    assert_eq!(RK89_NODES[1], RK89_FIRST_NODE);
    assert_eq!(RK89_FIRST_NODE, 0.03462);
  }

  #[test]
  fn harmonic_oscillator_closes_one_period()
  {
    let derivative = |_time: f64, state: &[f64; 6]| {
      [
        state[3], state[4], state[5], -state[0], -state[1], -state[2],
      ]
    };
    let start = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let mut settings = Rk89Settings::default();
    settings.tolerance = 1e-9;
    let end = rk89_propagate(0.0, start, 2.0 * PI, settings, derivative)
      .unwrap();
    let mut difference = [0.0; 6];
    for index in 0..6
    {
      difference[index] = end[index] - start[index];
    }
    let period_error = state_norm(&difference);
    assert!(
      period_error < 1e-6,
      "oscillator error {period_error:.3e}"
    );
  }

  #[test]
  fn one_fixed_step_matches_the_exponential()
  {
    // h = 0.2. A wrong low-order coefficient misses exp(h) by far more
    // than 1e-12; the copied tableau lands near 1.5e-13.
    let step = 0.2;
    let derivative = |_time: f64, state: &[f64; 6]| *state;
    let start = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let trial = rk89_step(
      0.0,
      start,
      step,
      1e-9,
      1e-5,
      1_000.0,
      derivative,
    )
    .unwrap();
    let error = (trial.state[0] - step.exp()).abs();
    assert!(error < 1e-12, "exponential step error {error:.3e}");
    for component in &trial.state[1..]
    {
      assert!(component.abs() < 1e-15);
    }
  }
}
