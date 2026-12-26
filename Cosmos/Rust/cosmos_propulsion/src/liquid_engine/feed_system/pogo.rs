//! Pogo: the loop of the vehicle's axial vibration, the liquid in the feed
//! line, the cavities at the pump inlet and the thrust.
//!
//! Derivation: `documents/derivations/PropellantFeedSystem.md` section 8.
//! C++ twin: `FeedSystem/Pogo.h`.
//!
//! One structural mode and one propellant, with all its lines and engines
//! lumped into one. The structural mode comes from a finite element model with
//! closed tank outlets and empty lines.

use cosmos_numerical::field::RealField;
use cosmos_numerical::linear_algebra::dense_matrix::DenseMatrix;
use cosmos_numerical::root_finding::bracketed::brent_root;
use cosmos_numerical::root_finding::newton_system::{
  solve_system_with_jacobian, NewtonScales, NewtonSettings};

use super::line_dynamics::LiquidLine;
use super::polynomial::{multiply, Polynomial};
use super::{finite, not_negative, positive, FeedSystemError};

/// Steps in which the coupling grows while the structural root is followed.
/// Chosen.
const CONTINUATION_STEPS: usize = 64;

/// Newton steps allowed at each. Chosen: from a near root few are needed.
const MAXIMUM_NEWTON_ITERATIONS: usize = 50;

/// Where the search for the stability boundary begins and ends, over the
/// frequency of the mode. Chosen: far above it, because a high mode of the line
/// can lose its stability to the motion of the structure too.
const LOWEST_FREQUENCY: f64 = 0.1;
const HIGHEST_FREQUENCY: f64 = 1000.0;

/// Points of the search on a logarithmic scale. Chosen: 0.12 percent apart,
/// narrower than a resonance of the line with a damping ratio of 0.001.
const FREQUENCY_STEPS: usize = 8000;

/// Calls that Brent's method may make. Chosen.
const MAXIMUM_ROOT_ITERATIONS: usize = 200;

/// The neutral damping is checked by counting roots at this much more: the
/// first as part of itself, and at least the second times the machine epsilon.
/// Chosen. Closer to the boundary, round-off hides on which side the root is.
const VERIFICATION_MARGIN: f64 = 1.0e-3;
const VERIFICATION_ROUNDING: f64 = 1.0e4;

/// One axial mode of the vehicle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StructuralMode<T>
{
  /// rad/s
  pub angular_frequency: T,
  /// Of critical damping.
  pub damping_ratio: T,
  /// Generalized mass, kg, for the scale of the three displacements.
  pub modal_mass: T,
  /// Displacement forward of the tank outlet per modal displacement.
  pub tank_outlet_displacement: T,
  /// The same of the pump.
  pub pump_displacement: T,
  /// The same of the point where the engine pushes.
  pub thrust_displacement: T,
  /// Pressure at the closed tank outlet per modal acceleration, Pa s^2/m. For
  /// a rigid tank it is density times liquid depth times
  /// `tank_outlet_displacement`.
  pub tank_pressure_gain: T,
}

/// The feed line in the loop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OscillatingLine<T>
{
  pub line: LiquidLine<T>,
  /// Slope of the pressure loss against the mass flow, Pa s/kg: twice the loss
  /// over the flow in turbulent flow. It acts at the end of the line.
  pub resistance: T,
  /// Equal pieces that stand for the line; the lowest frequencies are low by
  /// about `(omega L / a)^2 / (24 segments^2)`. Zero stands for a column that
  /// is not compressible at all.
  ///
  /// Not more than are needed: the constants of `CavitationDynamics` hold at
  /// low frequency only, and with a mass flow gain factor they make the high
  /// modes of a finely divided line unstable (note 8.4).
  pub segments: usize,
}

/// The cavities at the pump inlet, Brennen's quasi-steady constants.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CavitationDynamics<T>
{
  /// Loss of liquid held up in the inlet per fall of pressure, kg/Pa.
  pub compliance: T,
  /// The same per fall of the flow into the pump, s.
  pub mass_flow_gain_factor: T,
}

/// A gas volume that hangs on the line at the pump inlet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Accumulator<T>
{
  /// kg/Pa
  pub compliance: T,
  /// Of the liquid in its neck, 1/m.
  pub inertance: T,
  /// Of its neck, Pa s/kg.
  pub resistance: T,
}

impl<T: RealField> Accumulator<T>
{
  /// From the volume, m^3, and pressure, Pa, of its gas, the exponent of its
  /// compression (1 for slow, the heat capacity ratio for fast vibration) and
  /// the density of the liquid, kg/m^3.
  pub fn of_gas(
    gas_volume: T,
    gas_pressure: T,
    exponent: T,
    liquid_density: T,
    inertance: T,
    resistance: T)
    -> Result<Self, FeedSystemError<T>>
  {
    let compliance = positive("liquid density", liquid_density)?
      * positive("gas volume", gas_volume)?
      / (positive("exponent", exponent)?
        * positive("gas pressure", gas_pressure)?);
    Ok(Self { compliance, inertance, resistance })
  }
}

/// From pump inlet to thrust.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineResponse<T>
{
  /// Change of discharge pressure per change of inlet pressure at constant
  /// flow, `1 + m`. One for a pump that does not cavitate.
  pub pump_gain: T,
  /// Pressure drop per flow from the pump inlet to the chamber, Pa s/kg: the
  /// falling head of the pump and the losses of ducts and injector.
  pub resistance: T,
  /// Of the liquid downstream of the pump, 1/m.
  pub discharge_inertance: T,
  /// Change of chamber pressure per change of this propellant's flow,
  /// Pa s/kg.
  pub chamber_pressure_per_flow: T,
  /// Lag of the chamber pressure, s.
  pub chamber_time_constant: T,
  /// Change of thrust per change of chamber pressure, m^2.
  pub thrust_per_chamber_pressure: T,
}

/// The structural mode in the closed loop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClosedLoopMode<T>
{
  /// Real part of the root, 1/s. Positive when the vibration grows.
  pub growth_rate: T,
  /// Imaginary part, rad/s.
  pub angular_frequency: T,
}

impl<T: RealField> ClosedLoopMode<T>
{
  /// Of critical damping.
  pub fn damping_ratio(&self) -> T
  {
    let square = |value: T| value * value;
    -self.growth_rate / (square(self.growth_rate)
      + square(self.angular_frequency)).square_root()
  }
}

/// The boundary of stability.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NeutralDamping<T>
{
  /// The damping ratio of the structure at which the loop neither grows nor
  /// decays. Every larger one is stable. Negative when the engines damp the
  /// mode.
  pub damping_ratio: T,
  /// Of that neutral vibration, rad/s.
  pub angular_frequency: T,
}

/// A pressure or flow at some height of the line as the sum of two
/// polynomials: one times the pressure and one times the flow at its lower end.
#[derive(Clone, Debug, PartialEq)]
struct Transfer<T>
{
  of_pressure: Polynomial<T>,
  of_flow: Polynomial<T>,
}

impl<T: RealField> Transfer<T>
{
  /// `self + factor other`
  fn plus_product(&self, factor: &Polynomial<T>, other: &Self) -> Self
  {
    Self {
      of_pressure:
        self.of_pressure.plus(&factor.times(&other.of_pressure)),
      of_flow: self.of_flow.plus(&factor.times(&other.of_flow)),
    }
  }

  fn applied(&self, pressure: &Polynomial<T>, flow: &Polynomial<T>)
    -> Polynomial<T>
  {
    self.of_pressure.times(pressure).plus(&self.of_flow.times(flow))
  }
}

/// The closed loop. Its polynomials are in `s / angular_frequency`, the
/// Laplace variable over the frequency of the structure.
#[derive(Clone, Debug, PartialEq)]
pub struct PogoLoop<T>
{
  mode: StructuralMode<T>,
  /// `P` of note (8.8)
  feed: Polynomial<T>,
  /// What multiplies the damping ratio of the structure.
  damping: Polynomial<T>,
  /// Structure and feed line without thrust, coupling and damping.
  uncoupled: Polynomial<T>,
  /// The coupling through the liquid.
  liquid: Polynomial<T>,
  /// The coupling through the thrust.
  thrust: Polynomial<T>,
}

impl<T: RealField> PogoLoop<T>
{
  /// The loop of note (8.5) to (8.8).
  ///
  /// The modal mass must exceed what the liquid can take over when it is free
  /// to leave the tank, `Gamma^2 / (rho I') + 2 A phi Gamma` with `I'` the
  /// inertance of the first half segment, or else the kinetic energy would be
  /// negative. `I'` falls with the number of segments, because the model leaves
  /// out the inertia of the flow inside the tank; too many are an error.
  pub fn new(
    mode: &StructuralMode<T>,
    line: &OscillatingLine<T>,
    inlet: &CavitationDynamics<T>,
    accumulator: Option<&Accumulator<T>>,
    engine: &EngineResponse<T>)
    -> Result<Self, FeedSystemError<T>>
  {
    let frequency = positive("mode frequency", mode.angular_frequency)?;
    not_negative("mode damping ratio", mode.damping_ratio)?;
    let mass = positive("modal mass", mode.modal_mass)?;
    finite("tank outlet displacement", mode.tank_outlet_displacement)?;
    finite("pump displacement", mode.pump_displacement)?;
    finite("thrust displacement", mode.thrust_displacement)?;
    let gain = finite("tank pressure gain", mode.tank_pressure_gain)?;
    not_negative("line resistance", line.resistance)?;
    not_negative("cavitation compliance", inlet.compliance)?;
    not_negative("mass flow gain factor", inlet.mass_flow_gain_factor)?;
    not_negative("pump gain", engine.pump_gain)?;
    positive("engine resistance", engine.resistance)?;
    not_negative("discharge inertance", engine.discharge_inertance)?;
    not_negative("chamber gain", engine.chamber_pressure_per_flow)?;
    not_negative("chamber time constant", engine.chamber_time_constant)?;
    not_negative("thrust gain", engine.thrust_per_chamber_pressure)?;
    let accumulator = match accumulator
    {
      Some(accumulator) =>
      {
        positive("accumulator compliance", accumulator.compliance)?;
        not_negative("accumulator inertance", accumulator.inertance)?;
        not_negative("accumulator resistance", accumulator.resistance)?;
        *accumulator
      }
      None => Accumulator {
        compliance: T::zero(), inertance: T::zero(), resistance: T::zero() },
    };

    let one = T::one();
    let zero = T::zero();
    let two = T::from_f64(2.0);
    let pipe = &line.line;
    let (density, area) = (pipe.density(), pipe.area());
    let segments = T::from_f64(line.segments as f64);
    // of what the liquid passes before it finds the first compliance
    let half_inertance = if line.segments == 0
    {
      pipe.inertance()
    }
    else
    {
      pipe.inertance() / (two * segments)
    };
    let taken_over = gain * gain / (density * half_inertance)
      + two * area * mode.tank_outlet_displacement * gain;
    if !(mass > taken_over)
    {
      return Err(FeedSystemError::InvalidArgument {
        name: "modal mass", value: mass });
    }

    let constant = |value: T| Polynomial::constant(value);
    // `value` times s
    let rate = |value: T| Polynomial::new(vec![zero, value * frequency]);
    let linear = |value: T, slope: T|
      Polynomial::new(vec![value, slope * frequency]);
    let square = |value: T, slope: T, curvature: T| Polynomial::new(
      vec![value, slope * frequency, curvature * frequency * frequency]);

    // the pump inlet, (8.5)
    let neck = square(
      one, accumulator.resistance * accumulator.compliance,
      accumulator.inertance * accumulator.compliance);
    let cavities = linear(one, -inlet.mass_flow_gain_factor);
    let lag = linear(one, engine.chamber_time_constant);
    let load = linear(engine.resistance, engine.discharge_inertance)
      .times(&lag)
      .plus(&constant(engine.chamber_pressure_per_flow));
    let cavities_and_neck = cavities.times(&neck);
    let inlet_pressure = load.times(&cavities_and_neck);
    let into_pump = lag.scaled(engine.pump_gain)
      .plus(&rate(inlet.compliance).times(&load)).times(&neck);
    let inlet_flow = into_pump.plus(
      &rate(accumulator.compliance).times(&load).times(&cavities));
    let line_end = inlet_pressure.plus(&inlet_flow.scaled(line.resistance));
    let thrust = cavities_and_neck.scaled(
      engine.thrust_per_chamber_pressure * engine.chamber_pressure_per_flow
        * engine.pump_gain);

    // up the line, (8.6)
    let unity = constant(one);
    let mut pressure =
      Transfer { of_pressure: unity.clone(), of_flow: Polynomial::zero() };
    let mut flow =
      Transfer { of_pressure: Polynomial::zero(), of_flow: unity };
    let inertance = rate(half_inertance);
    let compliance = rate(if line.segments == 0 { zero }
      else { pipe.compliance() / segments });
    if line.segments == 0
    {
      pressure = pressure.plus_product(&inertance, &flow);
    }
    for _ in 0..line.segments
    {
      pressure = pressure.plus_product(&inertance, &flow);
      flow = flow.plus_product(&compliance, &pressure);
      pressure = pressure.plus_product(&inertance, &flow);
    }

    // (8.8): the high powers that cancel in the determinant (8.7) are left out
    let feed = pressure.applied(&line_end, &inlet_flow);
    let outflow = flow.applied(&line_end, &inlet_flow);
    let tank_area = area * mode.tank_outlet_displacement;
    let pump_area = area * mode.pump_displacement;
    // of the pump's motion, per modal displacement
    let from_pump = pressure.of_flow.times(&rate(density * pump_area));
    let from_tank = square(zero, zero, gain);
    let liquid = from_tank.scaled(two)
      .times(&line_end.scaled(pump_area).minus(&feed.scaled(tank_area)))
      .minus(&from_tank.times(&rate(gain / density)).times(&outflow))
      .plus(&from_pump.times(&line_end).scaled(pump_area));
    let stiffness = mass * frequency * frequency;
    Ok(Self {
      mode: *mode,
      damping: Polynomial::new(vec![zero, two * stiffness]).times(&feed),
      uncoupled: Polynomial::new(vec![stiffness, zero, stiffness])
        .times(&feed),
      liquid,
      thrust: from_pump.plus(&from_tank).times(&thrust)
        .scaled(-mode.thrust_displacement),
      feed,
    })
  }

  pub fn mode(&self) -> &StructuralMode<T> { &self.mode }

  /// Whose roots are those of the feed system in a vehicle that does not
  /// vibrate, in units of the frequency of the structure.
  pub fn feed_polynomial(&self) -> &Polynomial<T> { &self.feed }

  /// Without damping of the structure.
  fn undamped(&self) -> Polynomial<T>
  {
    self.uncoupled.plus(&self.liquid).plus(&self.thrust)
  }

  /// Whose roots are those of the closed loop, in units of the frequency of
  /// the structure.
  pub fn characteristic_polynomial(&self) -> Polynomial<T>
  {
    self.undamped().plus(&self.damping.scaled(self.mode.damping_ratio))
  }

  /// How many roots grow; `None` on the boundary of stability.
  pub fn unstable_root_count(&self) -> Option<usize>
  {
    self.characteristic_polynomial().right_half_plane_roots()
  }

  /// The root of the closed loop that grows out of that of the structure when
  /// the coupling is turned on. When a frequency of the line crosses that of
  /// the structure on the way, structure and liquid vibrate together and
  /// either root may be found; use `unstable_root_count` for stability.
  pub fn structural_root(&self)
    -> Result<ClosedLoopMode<T>, FeedSystemError<T>>
  {
    let failed = |_| FeedSystemError::DidNotConverge;
    let alone = self.uncoupled
      .plus(&self.damping.scaled(self.mode.damping_ratio));
    let coupling = self.liquid.plus(&self.thrust);
    let damping = self.mode.damping_ratio;
    if !(damping < T::one())
    {
      return Err(FeedSystemError::InvalidArgument {
        name: "mode damping ratio", value: damping });
    }
    let mut root =
      vec![-damping, (T::one() - damping * damping).square_root()];
    let settings =
      NewtonSettings::to_working_precision(MAXIMUM_NEWTON_ITERATIONS);
    for step in 1..=CONTINUATION_STEPS
    {
      let share =
        T::from_f64(step as f64 / CONTINUATION_STEPS as f64);
      let polynomial = alone.plus(&coupling.scaled(share));
      let slope = polynomial.derivative();
      let distance = (root[0] * root[0] + root[1] * root[1]).square_root();
      let size = polynomial.magnitude(distance);
      let scales =
        NewtonScales::new(vec![distance; 2], vec![size; 2]).map_err(failed)?;
      root = solve_system_with_jacobian(
        |x| {
          let value = polynomial.evaluate((x[0], x[1]));
          vec![value.0, value.1]
        },
        |x| {
          let (real, imaginary) = slope.evaluate((x[0], x[1]));
          let mut jacobian = DenseMatrix::zeros(2, 2);
          jacobian.set(0, 0, real);
          jacobian.set(0, 1, -imaginary);
          jacobian.set(1, 0, imaginary);
          jacobian.set(1, 1, real);
          jacobian
        },
        &root, &scales, &settings)
        .map_err(|_| FeedSystemError::DidNotConverge)?
        .unknowns;
    }
    let frequency = self.mode.angular_frequency;
    Ok(ClosedLoopMode {
      growth_rate: root[0] * frequency,
      angular_frequency: root[1] * frequency,
    })
  }

  /// Real `x` and frequencies, in units of that of the structure, at which
  /// `fixed + x variable` has a root on the imaginary axis. Note 8.4.
  fn neutral_points(
    &self, fixed: &Polynomial<T>, variable: &Polynomial<T>)
    -> Result<Vec<(T, T)>, FeedSystemError<T>>
  {
    // the imaginary part of fixed times the conjugate of variable, over their
    // magnitudes
    let product = |frequency: T| -> T
    {
      let at = (T::zero(), frequency);
      let (real, imaginary) = variable.evaluate(at);
      let value = multiply(fixed.evaluate(at), (real, -imaginary)).1;
      value / (fixed.magnitude(frequency) * variable.magnitude(frequency))
    };
    let lowest = T::from_f64(LOWEST_FREQUENCY).natural_logarithm();
    let highest = T::from_f64(HIGHEST_FREQUENCY).natural_logarithm();
    let step = (highest - lowest) / T::from_f64(FREQUENCY_STEPS as f64);
    let mut found = Vec::new();
    let mut before = lowest;
    let mut value_before = product(before.exponential());
    for index in 1..=FREQUENCY_STEPS
    {
      let here = lowest + T::from_f64(index as f64) * step;
      let value = product(here.exponential());
      if (value > T::zero()) != (value_before > T::zero())
      {
        let logarithm = brent_root(
          |at| product(at.exponential()), before, here,
          T::machine_epsilon(), MAXIMUM_ROOT_ITERATIONS)
          .map_err(|_| FeedSystemError::DidNotConverge)?;
        let frequency = logarithm.exponential();
        let at = (T::zero(), frequency);
        let (real, imaginary) = variable.evaluate(at);
        let numerator = multiply(fixed.evaluate(at), (real, -imaginary)).0;
        found.push((
          -numerator / (real * real + imaginary * imaginary), frequency));
      }
      (before, value_before) = (here, value);
    }
    Ok(found)
  }

  /// The damping ratio of the structure above which the loop is stable,
  /// whatever the damping of this mode is. Below it the loop is unstable,
  /// except that a very large thrust gain can leave a stable range further
  /// down; ask `unstable_root_count` then. An error if the feed system is
  /// unstable by itself: no damping of the structure helps then.
  ///
  /// The result is checked by counting the roots just above it;
  /// `DidNotConverge` if a boundary was missed because a resonance of the line
  /// is too narrow or too far from the mode.
  pub fn neutral_damping(&self)
    -> Result<NeutralDamping<T>, FeedSystemError<T>>
  {
    if self.feed.right_half_plane_roots() != Some(0)
    {
      return Err(FeedSystemError::FeedSystemUnstable);
    }
    let undamped = self.undamped();
    let mut highest: Option<(T, T)> = None;
    for (damping, frequency) in self.neutral_points(&undamped, &self.damping)?
    {
      if highest.map_or(true, |(largest, _)| damping > largest)
      {
        highest = Some((damping, frequency));
      }
    }
    let (damping, frequency) =
      highest.ok_or(FeedSystemError::DidNotConverge)?;
    let margin = (T::from_f64(VERIFICATION_MARGIN) * damping.absolute_value())
      .maximum(T::from_f64(VERIFICATION_ROUNDING) * T::machine_epsilon());
    let above = damping + margin;
    let check = undamped.plus(&self.damping.scaled(above));
    if check.right_half_plane_roots() != Some(0)
    {
      return Err(FeedSystemError::DidNotConverge);
    }
    Ok(NeutralDamping {
      damping_ratio: damping,
      angular_frequency: frequency * self.mode.angular_frequency,
    })
  }

  /// Margin of the structure's damping over the neutral one in decibels,
  /// NASA SP-8055 Eq. 2, which asks for 6. Infinite if the engines damp the
  /// mode.
  pub fn damping_gain_margin(&self) -> Result<T, FeedSystemError<T>>
  {
    let neutral = self.neutral_damping()?.damping_ratio;
    if !(neutral > T::zero())
    {
      return Ok(T::one() / T::zero());
    }
    Ok(T::from_f64(20.0) * (self.mode.damping_ratio / neutral)
      .natural_logarithm() / T::from_f64(10.0).natural_logarithm())
  }

  /// The factor on the thrust gain up to which the loop is stable: `None` if
  /// no boundary was found, zero if the loop is unstable without any thrust.
  /// An error if the feed system is unstable by itself.
  ///
  /// The roots are counted just below the factor, or at the thrust as it is
  /// for `None`; `DidNotConverge` if a boundary was missed.
  pub fn critical_thrust_factor(&self)
    -> Result<Option<T>, FeedSystemError<T>>
  {
    if self.feed.right_half_plane_roots() != Some(0)
    {
      return Err(FeedSystemError::FeedSystemUnstable);
    }
    let fixed = self.uncoupled.plus(&self.liquid)
      .plus(&self.damping.scaled(self.mode.damping_ratio));
    if fixed.right_half_plane_roots() != Some(0)
    {
      return Ok(Some(T::zero()));
    }
    if self.thrust.degree().is_none()
    {
      return Ok(None);
    }
    let mut smallest = None;
    for (factor, _) in self.neutral_points(&fixed, &self.thrust)?
    {
      if factor > T::zero()
        && smallest.map_or(true, |found: T| factor < found)
      {
        smallest = Some(factor);
      }
    }
    let below = smallest.map_or(
      T::one(), |factor| factor * T::from_f64(1.0 - VERIFICATION_MARGIN));
    let check = fixed.plus(&self.thrust.scaled(below));
    if check.right_half_plane_roots() != Some(0)
    {
      return Err(FeedSystemError::DidNotConverge);
    }
    Ok(smallest)
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  fn relative(value: f64, reference: f64) -> f64
  {
    (value - reference).abs() / reference.abs()
  }

  /// A loop with every constant different from zero. The numbers are invented.
  #[derive(Clone, Copy)]
  struct Case
  {
    mode: StructuralMode<f64>,
    line: OscillatingLine<f64>,
    inlet: CavitationDynamics<f64>,
    accumulator: Option<Accumulator<f64>>,
    engine: EngineResponse<f64>,
  }

  impl Case
  {
    fn build(&self) -> PogoLoop<f64>
    {
      PogoLoop::new(
        &self.mode, &self.line, &self.inlet, self.accumulator.as_ref(),
        &self.engine).unwrap()
    }
  }

  fn case() -> Case
  {
    Case {
      mode: StructuralMode {
        angular_frequency: 60.0,
        damping_ratio: 0.01,
        modal_mass: 1.5e5,
        tank_outlet_displacement: 1.1,
        pump_displacement: 0.8,
        thrust_displacement: 0.9,
        tank_pressure_gain: 1140.0 * 12.0 * 1.1,
      },
      line: OscillatingLine {
        line: LiquidLine::new(20.0, 0.2, 1140.0, 1000.0).unwrap(),
        resistance: 50.0,
        segments: 3,
      },
      inlet: CavitationDynamics {
        compliance: 1.0e-6,
        mass_flow_gain_factor: 2.0e-4,
      },
      accumulator: None,
      engine: EngineResponse {
        pump_gain: 1.3,
        resistance: 5.0e3,
        discharge_inertance: 40.0,
        chamber_pressure_per_flow: 4.0e3,
        chamber_time_constant: 2.0e-3,
        thrust_per_chamber_pressure: 2.4,
      },
    }
  }

  fn accumulator() -> Accumulator<f64>
  {
    Accumulator { compliance: 3.0e-5, inertance: 5.0, resistance: 300.0 }
  }

  /// The state equations of note (8.1) to (8.4) in time. Order: q, q', the
  /// N + 1 flows, the N pressures of the line, the mass missing in the
  /// cavities, pump flow, chamber pressure, accumulator flow and pressure.
  fn state_rates(case: &Case, x: &[f64; 16]) -> [f64; 16]
  {
    const N: usize = 3;
    let (mode, pipe) = (&case.mode, &case.line.line);
    let (density, area) = (pipe.density(), pipe.area());
    let gain = mode.tank_pressure_gain;
    let inertance = pipe.inertance() / (2 * N) as f64;
    let compliance = pipe.compliance() / N as f64;
    let (flow, node) = (2, 3 + N);
    let (hold_up, pump, chamber, neck) =
      (3 + 2 * N, 4 + 2 * N, 5 + 2 * N, 6 + 2 * N);
    let mut d = [0.0; 16];
    let into_inlet =
      x[flow + N] + density * area * mode.pump_displacement * x[1];
    let into_neck = if case.accumulator.is_some() { x[neck] } else { 0.0 };
    let into_pump = into_inlet - into_neck;
    let inlet_pressure = (x[hold_up]
      - case.inlet.mass_flow_gain_factor * into_pump) / case.inlet.compliance;
    let end_pressure = inlet_pressure + case.line.resistance * into_inlet;
    let mass = mode.modal_mass - gain * gain / (density * inertance)
      - 2.0 * area * mode.tank_outlet_displacement * gain;
    let frequency = mode.angular_frequency;
    let acceleration = (
      -2.0 * mode.damping_ratio * frequency * mode.modal_mass * x[1]
      - mode.modal_mass * frequency * frequency * x[0]
      + mode.thrust_displacement * case.engine.thrust_per_chamber_pressure
        * x[chamber]
      - gain * x[node] / (density * inertance)
      - area * mode.pump_displacement * end_pressure) / mass;
    d[0] = x[1];
    d[1] = acceleration;
    d[flow] = (gain * acceleration - x[node]) / inertance;
    for k in 1..N
    {
      d[flow + k] = (x[node + k - 1] - x[node + k]) / (2.0 * inertance);
    }
    d[flow + N] = (x[node + N - 1] - end_pressure) / inertance;
    for k in 0..N
    {
      d[node + k] = (x[flow + k] - x[flow + k + 1]) / compliance;
    }
    d[hold_up] = into_pump - x[pump];
    d[pump] = (case.engine.pump_gain * inlet_pressure
      - case.engine.resistance * x[pump] - x[chamber])
      / case.engine.discharge_inertance;
    d[chamber] = (case.engine.chamber_pressure_per_flow * x[pump]
      - x[chamber]) / case.engine.chamber_time_constant;
    if let Some(accumulator) = &case.accumulator
    {
      d[neck] = (inlet_pressure - x[neck + 1]
        - accumulator.resistance * x[neck]) / accumulator.inertance;
      d[neck + 1] = x[neck] / accumulator.compliance;
    }
    d
  }

  /// Growth rate and frequency of what is left of a vibration after a time in
  /// which everything else has died away. Four samples of a single mode
  /// determine both.
  fn vibration(case: &Case, wait: f64) -> (f64, f64)
  {
    use cosmos_numerical::ode::runge_kutta::state_vector::
      runge_kutta_4_step_state;
    let time_step = 1.0e-4;
    let every = 100;
    let mut x = [0.0; 16];
    x[0] = 1.0e-3;
    let rates = |_: f64, x: &[f64; 16]| state_rates(case, x);
    for _ in 0..(wait / time_step) as usize
    {
      x = runge_kutta_4_step_state(&rates, 0.0, &x, time_step);
    }
    let mut samples = [0.0; 4];
    for sample in &mut samples
    {
      *sample = x[0];
      for _ in 0..every
      {
        x = runge_kutta_4_step_state(&rates, 0.0, &x, time_step);
      }
    }
    // q[k+2] = b q[k+1] - c q[k], b = 2 e^(g t) cos(w t), c = e^(2 g t)
    let [q0, q1, q2, q3] = samples;
    let determinant = q0 * q2 - q1 * q1;
    let c = (q1 * q3 - q2 * q2) / determinant;
    let b = (q0 * q3 - q1 * q2) / determinant;
    let time = every as f64 * time_step;
    ((0.5 * c.ln()) / time, (b / (2.0 * c.sqrt())).acos() / time)
  }

  #[test]
  fn roots_are_those_of_the_system_in_time()
  {
    let mut quiet = case();
    quiet.engine.thrust_per_chamber_pressure = 0.6;
    let mut smooth = case();
    smooth.accumulator = Some(accumulator());
    smooth.mode.damping_ratio = 0.002;
    for (case, wait) in [(case(), 8.0), (quiet, 25.0), (smooth, 25.0)]
    {
      let root = case.build().structural_root().unwrap();
      let (growth, frequency) = vibration(&case, wait);
      assert!((root.growth_rate - growth).abs() < 2.0e-5,
        "{root:?} {growth} {frequency}");
      assert!((root.angular_frequency - frequency).abs() < 2.0e-5,
        "{root:?} {growth} {frequency}");
    }
  }

  /// NumPy 2 eigenvalues (`numpy.linalg.eigvals`) of the state equations,
  /// written a second time in Python, for the constants of `case`; the neutral
  /// damping and thrust by bisection on the largest real part.
  #[test]
  fn boundary_and_roots_agree_with_an_eigenvalue_solver()
  {
    let plain = case();
    let root = plain.build().structural_root().unwrap();
    assert!((root.growth_rate - 5.660772485443).abs() < 1.0e-9);
    assert!((root.angular_frequency - 59.931596083985).abs() < 1.0e-9);
    assert!(relative(
      root.damping_ratio(),
      -5.660772485443 / 5.660772485443_f64.hypot(59.931596083985)) < 1.0e-11);
    assert_eq!(plain.build().unstable_root_count(), Some(2));
    let neutral = plain.build().neutral_damping().unwrap();
    assert!(relative(neutral.damping_ratio, 0.1304563078966269) < 1.0e-10);

    let mut damped = case();
    damped.mode.damping_ratio = 0.1;
    let factor = damped.build().critical_thrust_factor().unwrap().unwrap();
    assert!(relative(factor, 0.8276583014042351) < 1.0e-10);

    let mut smooth = case();
    smooth.accumulator = Some(accumulator());
    let root = smooth.build().structural_root().unwrap();
    assert!((root.growth_rate + 0.442177734291).abs() < 1.0e-9);
    assert!((root.angular_frequency - 61.157847849185).abs() < 1.0e-9);
    assert_eq!(smooth.build().unstable_root_count(), Some(0));
    let calmed = smooth.build().neutral_damping().unwrap();
    assert!(relative(calmed.damping_ratio, 0.002972857052627778) < 1.0e-9);
    // the accumulator does what it is for
    assert!(calmed.damping_ratio < 0.05 * neutral.damping_ratio);
    let margin = smooth.build().damping_gain_margin().unwrap();
    assert!(relative(
      margin, 20.0 * (0.01_f64 / 0.002972857052627778).log10()) < 1.0e-9);
    assert!(margin > 6.0);
    // an engine that pushes backward damps the mode
    smooth.mode.thrust_displacement = -0.9;
    assert!(smooth.build().neutral_damping().unwrap().damping_ratio < 0.0);
    assert_eq!(smooth.build().damping_gain_margin(), Ok(f64::INFINITY));

    // a mass flow gain factor that makes the pump surge
    let mut surging = case();
    surging.inlet.mass_flow_gain_factor = 2.0e-2;
    let surging = surging.build();
    assert_eq!(surging.unstable_root_count(), Some(6));
    assert_eq!(
      surging.neutral_damping(), Err(FeedSystemError::FeedSystemUnstable));
    // no thrust is small enough then
    assert_eq!(
      surging.critical_thrust_factor(),
      Err(FeedSystemError::FeedSystemUnstable));
    // the same quasi-steady constants in a finely divided line
    let mut fine = case();
    fine.line.segments = 12;
    assert_eq!(fine.build().unstable_root_count(), Some(20));
  }

  /// The structure can also drive a high mode of the line. The neutral damping
  /// from NumPy, as above; the frequency is 30 times that of the structure.
  #[test]
  fn a_high_mode_of_the_line_can_set_the_neutral_damping()
  {
    let mut case = case();
    case.mode = StructuralMode {
      angular_frequency: 20.921264638413685,
      damping_ratio: 0.01,
      modal_mass: 132147.63088320932,
      tank_outlet_displacement: -1.408949116847665,
      pump_displacement: -1.131323693384972,
      thrust_displacement: 1.4014447061921032,
      tank_pressure_gain: -38073.86483300883,
    };
    case.line = OscillatingLine {
      line: LiquidLine::new(
        23.262502370908205, 0.1627571584230788, 1188.8911658476743,
        957.7607300385145).unwrap(),
      resistance: 131.32497268489698,
      segments: 5,
    };
    case.inlet = CavitationDynamics {
      compliance: 1.115527332618192e-6,
      mass_flow_gain_factor: 0.00010089552340765447,
    };
    case.engine = EngineResponse {
      pump_gain: 1.8728092085647745,
      resistance: 3283.3410803543175,
      discharge_inertance: 22.786061187943787,
      chamber_pressure_per_flow: 10605.387954224427,
      chamber_time_constant: 0.0014522383798333256,
      thrust_per_chamber_pressure: 0.3453003137735611,
    };
    let neutral = case.build().neutral_damping().unwrap();
    assert!(relative(neutral.damping_ratio, 0.0439255) < 1.0e-5,
      "{neutral:?}");
    assert!(relative(
      neutral.angular_frequency, 29.5752 * 20.9212646) < 1.0e-5);
  }

  #[test]
  fn loop_is_stable_just_above_the_neutral_damping_and_not_below()
  {
    for with_accumulator in [false, true]
    {
      let mut case = case();
      case.accumulator = with_accumulator.then(accumulator);
      let neutral = case.build().neutral_damping().unwrap();
      for (factor, expected) in [(1.0 - 1.0e-6, 2), (1.0 + 1.0e-6, 0)]
      {
        case.mode.damping_ratio = factor * neutral.damping_ratio;
        assert_eq!(case.build().unstable_root_count(), Some(expected));
      }
      case.mode.damping_ratio = neutral.damping_ratio;
      let root = case.build().structural_root().unwrap();
      assert!(root.growth_rate.abs() < 1.0e-9);
      assert!(relative(
        root.angular_frequency, neutral.angular_frequency) < 1.0e-10);
    }
  }

  /// Structure, liquid column and a spring at its end, with nothing that takes
  /// or gives energy: whatever the shape of the mode, all roots lie on the
  /// imaginary axis. One wrong sign in (8.4) or (8.1) ends this.
  #[test]
  fn a_system_without_losses_and_thrust_only_vibrates()
  {
    let mut random = 12345_u64;
    let mut uniform = || {
      random = random.wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
      (random >> 11) as f64 / (1_u64 << 53) as f64
    };
    for segments in [0, 1, 2, 3]
    {
      for _ in 0..8
      {
        let mut case = case();
        case.mode.damping_ratio = 0.0;
        case.mode.tank_outlet_displacement = 3.0 * uniform() - 1.5;
        case.mode.pump_displacement = 3.0 * uniform() - 1.5;
        case.mode.tank_pressure_gain = 4.0e4 * uniform() - 2.0e4;
        // strong coupling
        case.mode.modal_mass = 4.0e4;
        case.line.resistance = 0.0;
        case.line.segments = segments;
        case.inlet.mass_flow_gain_factor = 0.0;
        case.engine.pump_gain = 0.0;
        case.engine.chamber_pressure_per_flow = 0.0;
        case.engine.discharge_inertance = 0.0;
        case.engine.chamber_time_constant = 0.0;
        let polynomial = case.build().characteristic_polynomial();
        let degree = polynomial.degree().unwrap();
        assert_eq!(degree, 2 * segments + 4);
        for power in (1..degree).step_by(2)
        {
          assert_eq!(polynomial.coefficients()[power], 0.0);
        }
        let mut crossings = 0;
        let mut before = polynomial.evaluate((0.0, 0.0)).0;
        for index in 1..40_000
        {
          let value =
            polynomial.evaluate((0.0, f64::from(index) * 5.0e-3)).0;
          crossings += usize::from((value > 0.0) != (before > 0.0));
          before = value;
        }
        assert_eq!(2 * crossings, degree, "{:?}", case.mode);
      }
    }
  }

  #[test]
  fn degree_counts_the_states()
  {
    for segments in [0, 1, 4]
    {
      let mut case = case();
      case.line.segments = segments;
      let degree = |case: &Case| case.build().feed_polynomial().degree();
      assert_eq!(degree(&case), Some(2 * segments + 4));
      case.accumulator = Some(accumulator());
      assert_eq!(degree(&case), Some(2 * segments + 6));
      case.engine.discharge_inertance = 0.0;
      case.engine.chamber_time_constant = 0.0;
      assert_eq!(degree(&case), Some(2 * segments + 4));
      case.accumulator = None;
      case.inlet.mass_flow_gain_factor = 0.0;
      assert_eq!(degree(&case), Some(2 * segments + 2));
    }
  }

  /// NASA SP-8055 Eq. A-3 for a heavy structure at the frequency of the line,
  /// note (8.12).
  #[test]
  fn weak_coupling_gives_the_formula_of_sp_8055()
  {
    let mut case = case();
    let depth = 12.0;
    let pipe = case.line.line;
    case.mode = StructuralMode {
      angular_frequency:
        1.0 / (pipe.inertance() * case.inlet.compliance).sqrt(),
      damping_ratio: 0.0,
      modal_mass: 1.0e11,
      tank_outlet_displacement: 1.0,
      pump_displacement: 1.0,
      thrust_displacement: 1.0,
      tank_pressure_gain: 1140.0 * depth,
    };
    case.line.segments = 0;
    case.line.resistance = 0.0;
    case.inlet.mass_flow_gain_factor = 0.0;
    case.engine.pump_gain = 1.0;
    case.engine.discharge_inertance = 0.0;
    case.engine.chamber_time_constant = 0.0;
    let column = depth + pipe.length();
    let resistance =
      case.engine.resistance + case.engine.chamber_pressure_per_flow;
    let thrust_per_flow = case.engine.chamber_pressure_per_flow
      * case.engine.thrust_per_chamber_pressure;
    let gain = 1140.0 * column * thrust_per_flow / pipe.inertance();
    let cancelled = column / pipe.length() * pipe.area() * resistance
      / thrust_per_flow;
    let expected = gain * (1.0 - cancelled)
      / (2.0 * case.mode.angular_frequency * case.mode.modal_mass);
    let neutral = case.build().neutral_damping().unwrap();
    assert!(relative(neutral.damping_ratio, expected) < 1.0e-4,
      "{neutral:?} {expected}");
    assert!(relative(
      neutral.angular_frequency, case.mode.angular_frequency) < 1.0e-4);
  }

  /// A rigid column on cavities surges by itself when the mass flow gain
  /// factor exceeds `I / R + R_l C_b`, note (8.10).
  #[test]
  fn cavitation_surge_starts_at_its_closed_form()
  {
    let mut case = case();
    case.line.segments = 0;
    case.engine.discharge_inertance = 0.0;
    case.engine.chamber_time_constant = 0.0;
    let resistance = (case.engine.resistance
      + case.engine.chamber_pressure_per_flow) / case.engine.pump_gain;
    let limit = case.line.line.inertance() / resistance
      + case.line.resistance * case.inlet.compliance;
    for (factor, expected) in [(0.999, 0), (1.001, 2)]
    {
      case.inlet.mass_flow_gain_factor = factor * limit;
      assert_eq!(
        case.build().feed_polynomial().right_half_plane_roots(),
        Some(expected));
    }
  }

  /// First zero of a polynomial without losses on the imaginary axis above
  /// `start`, in units of the mode's frequency.
  fn first_zero(polynomial: &Polynomial<f64>, start: f64) -> f64
  {
    let at = |frequency: f64| polynomial.evaluate((0.0, frequency)).0;
    let mut lower = start;
    while (at(lower * 1.01) > 0.0) == (at(lower) > 0.0)
    {
      lower *= 1.01;
    }
    brent_root(at, lower, lower * 1.01, 0.0, 200).unwrap()
  }

  /// A line without losses at a pump that lets nothing through.
  fn closed_line() -> Case
  {
    let mut case = case();
    case.line.resistance = 0.0;
    case.inlet.mass_flow_gain_factor = 0.0;
    case.engine.pump_gain = 0.0;
    case.engine.chamber_pressure_per_flow = 0.0;
    case.engine.discharge_inertance = 0.0;
    case.engine.chamber_time_constant = 0.0;
    case
  }

  #[test]
  fn segments_approach_the_line_at_second_order()
  {
    let mut case = closed_line();
    let pipe = case.line.line;
    let error = |case: &mut Case, segments: usize|
    {
      case.line.segments = segments;
      let found = 60.0 * first_zero(case.build().feed_polynomial(), 0.01);
      let exact = pipe.natural_frequency(1, case.inlet.compliance).unwrap();
      found / exact - 1.0
    };
    let (coarse, fine) = (error(&mut case, 4), error(&mut case, 8));
    assert!((coarse / fine - 4.0).abs() < 0.05, "{coarse} {fine}");
    // closed end: the discrete dispersion relation
    case.inlet.compliance = 0.0;
    let phase = core::f64::consts::FRAC_PI_2;
    assert!(relative(
      -error(&mut case, 8), phase * phase / (24.0 * 64.0)) < 2.0e-3);
  }

  /// NASA SP-8055 Eq. 1: the two frequencies of a line with an accumulator
  /// whose neck is short beside the line.
  #[test]
  fn accumulator_splits_the_frequency_of_the_line()
  {
    let mut case = closed_line();
    case.line.segments = 0;
    let accumulator =
      Accumulator { compliance: 3.0e-5, inertance: 0.05, resistance: 0.0 };
    case.accumulator = Some(accumulator);
    let feed = case.build().feed_polynomial().clone();
    let first = 60.0 * first_zero(&feed, 1.0e-3);
    let second = 60.0 * first_zero(&feed, 1.1 * first / 60.0);
    let inertance = case.line.line.inertance();
    let (neck, own) = (accumulator.compliance, case.inlet.compliance);
    assert!(relative(
      first, 1.0 / (inertance * (neck + own)).sqrt()) < 1.0e-3);
    assert!(relative(
      second,
      1.0 / (accumulator.inertance * neck * own / (neck + own)).sqrt())
      < 1.0e-3);
    // 0.1 m^3 of gas at 3 bar beside liquid oxygen, slowly compressed
    let gas =
      Accumulator::of_gas(0.1_f64, 3.0e5, 1.0, 1140.0, 5.0, 0.0).unwrap();
    assert!(relative(gas.compliance, 3.8e-4) < 1.0e-14);
    assert!(Accumulator::of_gas(0.0_f64, 3.0e5, 1.0, 1140.0, 5.0, 0.0)
      .is_err());
  }

  /// The motion of tank and pump shrinks together. The neutral damping goes to
  /// zero with it, and is zero for a mode that does not move them at all: an
  /// answer, not an error.
  #[test]
  fn a_mode_that_barely_moves_the_feed_system_needs_barely_any_damping()
  {
    let scaled = |share: f64|
    {
      let mut case = case();
      case.mode.tank_outlet_displacement = share;
      case.mode.pump_displacement = share;
      case.mode.tank_pressure_gain = 1140.0 * 12.0 * share;
      case.build().neutral_damping().unwrap()
    };
    let slope = scaled(1.0e-5).damping_ratio / 1.0e-5;
    assert!(slope > 0.1);
    for share in [1.0e-8, 1.0e-10, 1.0e-12]
    {
      let neutral = scaled(share);
      assert!((neutral.damping_ratio / share - slope).abs()
        < 1.0e-4 * slope + 1.0e-15 / share, "{share} {neutral:?}");
    }
    let still = scaled(0.0);
    assert!(still.damping_ratio.abs() < 1.0e-15);
    assert!(relative(still.angular_frequency, 60.0) < 1.0e-14);
  }

  /// In single precision, also where little damping is needed.
  #[test]
  fn single_precision_finds_the_same_boundary()
  {
    for share in [1.0_f32, 0.1, 0.01]
    {
      let mut wide = case();
      wide.mode.tank_outlet_displacement = 1.1 * f64::from(share);
      wide.mode.pump_displacement = 0.8 * f64::from(share);
      wide.mode.tank_pressure_gain =
        1140.0 * 12.0 * 1.1 * f64::from(share);
      let wide = wide.build().neutral_damping().unwrap();
      let narrow = single_precision(share).neutral_damping().unwrap();
      assert!((f64::from(narrow.damping_ratio) - wide.damping_ratio).abs()
        < 2.0e-5, "{share} {narrow:?} {wide:?}");
    }
  }

  fn single_precision(share: f32) -> PogoLoop<f32>
  {
    let line = LiquidLine::new(20.0_f32, 0.2, 1140.0, 1000.0).unwrap();
    let mode = StructuralMode {
      angular_frequency: 60.0_f32,
      damping_ratio: 0.01,
      modal_mass: 1.5e5,
      tank_outlet_displacement: 1.1 * share,
      pump_displacement: 0.8 * share,
      thrust_displacement: 0.9,
      tank_pressure_gain: 1140.0 * 12.0 * 1.1 * share,
    };
    PogoLoop::new(
      &mode,
      &OscillatingLine { line, resistance: 50.0, segments: 3 },
      &CavitationDynamics {
        compliance: 1.0e-6, mass_flow_gain_factor: 2.0e-4 },
      None,
      &EngineResponse {
        pump_gain: 1.3,
        resistance: 5.0e3,
        discharge_inertance: 40.0,
        chamber_pressure_per_flow: 4.0e3,
        chamber_time_constant: 2.0e-3,
        thrust_per_chamber_pressure: 2.4,
      }).unwrap()
  }

  #[test]
  fn impossible_loops_are_refused()
  {
    let refused = |change: &dyn Fn(&mut Case)|
    {
      let mut case = case();
      case.accumulator = Some(accumulator());
      change(&mut case);
      PogoLoop::new(
        &case.mode, &case.line, &case.inlet, case.accumulator.as_ref(),
        &case.engine).is_err()
    };
    assert!(!refused(&|_| {}));
    assert!(refused(&|case| case.mode.angular_frequency = 0.0));
    assert!(refused(&|case| case.mode.modal_mass = -1.0));
    assert!(refused(&|case| case.mode.damping_ratio = -0.1));
    assert!(refused(&|case| case.mode.tank_pressure_gain = f64::NAN));
    assert!(refused(&|case| case.engine.resistance = 0.0));
    assert!(refused(&|case| case.inlet.compliance = -1.0));
    assert!(refused(&|case|
      case.accumulator.as_mut().unwrap().compliance = 0.0));
    // the liquid cannot take over more than the modal mass
    assert!(refused(&|case| case.line.segments = 200));
    // an engine without thrust has no critical thrust
    let mut case = case();
    case.engine.thrust_per_chamber_pressure = 0.0;
    assert_eq!(case.build().critical_thrust_factor(), Ok(None));
  }
}
