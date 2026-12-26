//! Pressure waves in the feed line: wave speed, water hammer and natural
//! frequencies.
//!
//! Derivation: `documents/derivations/PropellantFeedSystem.md` section 7.
//! C++ twin: `FeedSystem/LineDynamics.h`.

use cosmos_numerical::field::RealField;
use cosmos_numerical::root_finding::bracketed::brent_root;

use super::feed_line::{FeedLine, LineLiquid};
use super::{not_negative, positive, FeedSystemError};

/// Calls that Brent's method may make. Chosen: above the 53 bisections that
/// `f64` can need, with room for a root next to zero.
const MAXIMUM_ROOT_ITERATIONS: usize = 200;

/// How the pipe is held along its axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PipeRestraint<T>
{
  /// Bellows or joints leave it free to change its length.
  ExpansionJoints,
  /// It keeps its length.
  Anchored { poisson_ratio: T },
}

/// The elastic wall of a thin pipe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PipeWall<T>
{
  thickness: T,
  elastic_modulus: T,
  restraint: PipeRestraint<T>,
}

impl<T: RealField> PipeWall<T>
{
  /// Thickness in m, Young's modulus in Pa.
  pub fn new(
    thickness: T, elastic_modulus: T, restraint: PipeRestraint<T>)
    -> Result<Self, FeedSystemError<T>>
  {
    if let PipeRestraint::Anchored { poisson_ratio } = restraint
    {
      not_negative("Poisson ratio", poisson_ratio)?;
      if poisson_ratio > T::from_f64(0.5)
      {
        return Err(FeedSystemError::InvalidArgument {
          name: "Poisson ratio", value: poisson_ratio });
      }
    }
    Ok(Self {
      thickness: positive("wall thickness", thickness)?,
      elastic_modulus: positive("elastic modulus", elastic_modulus)?,
      restraint,
    })
  }

  /// m
  pub fn thickness(&self) -> T { self.thickness }
  /// Pa
  pub fn elastic_modulus(&self) -> T { self.elastic_modulus }
  pub fn restraint(&self) -> &PipeRestraint<T> { &self.restraint }

  /// Speed of a pressure wave, m/s, in a pipe of this wall and of `diameter`,
  /// m, full of liquid with `sound_speed`, m/s, and `density`, kg/m^3. Note
  /// (7.1). Gas bubbles in the liquid would lower it much further.
  pub fn wave_speed(&self, sound_speed: T, density: T, diameter: T)
    -> Result<T, FeedSystemError<T>>
  {
    positive("sound speed", sound_speed)?;
    positive("liquid density", density)?;
    positive("line diameter", diameter)?;
    let restraint = match self.restraint
    {
      PipeRestraint::ExpansionJoints => T::one(),
      PipeRestraint::Anchored { poisson_ratio } =>
        T::one() - poisson_ratio * poisson_ratio,
    };
    let softness = density * sound_speed * sound_speed * restraint * diameter
      / (self.elastic_modulus * self.thickness);
    Ok(sound_speed / (T::one() + softness).square_root())
  }
}

/// A line as waves see it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiquidLine<T>
{
  length: T,
  area: T,
  density: T,
  wave_speed: T,
}

impl<T: RealField> LiquidLine<T>
{
  /// Length in m, cross section in m^2, density in kg/m^3, wave speed in m/s.
  pub fn new(length: T, area: T, density: T, wave_speed: T)
    -> Result<Self, FeedSystemError<T>>
  {
    Ok(Self {
      length: positive("line length", length)?,
      area: positive("line area", area)?,
      density: positive("liquid density", density)?,
      wave_speed: positive("wave speed", wave_speed)?,
    })
  }

  /// m
  pub fn length(&self) -> T { self.length }
  /// m^2
  pub fn area(&self) -> T { self.area }
  /// kg/m^3
  pub fn density(&self) -> T { self.density }
  /// m/s
  pub fn wave_speed(&self) -> T { self.wave_speed }

  /// `L / A`, 1/m: pressure difference per rate of the mass flow.
  pub fn inertance(&self) -> T { self.length / self.area }

  /// `A L / a^2`, kg/Pa: mass that the line takes up per rise of pressure.
  pub fn compliance(&self) -> T
  {
    self.area * self.length / (self.wave_speed * self.wave_speed)
  }

  /// `a / A`, Pa s/kg: pressure of a wave over its mass flow.
  pub fn impedance(&self) -> T { self.wave_speed / self.area }

  /// Time of a wave from one end to the other, s.
  pub fn travel_time(&self) -> T { self.length / self.wave_speed }

  /// Rise of pressure, Pa, at a valve that takes `mass_flow_reduction`, kg/s,
  /// away faster than a wave runs to the tank and back: Joukowsky's density
  /// times wave speed times change of velocity.
  pub fn sudden_closure_pressure_rise(&self, mass_flow_reduction: T) -> T
  {
    self.impedance() * mass_flow_reduction
  }

  /// Rise of pressure, Pa, at a valve that takes the flow away linearly in
  /// `closing_time`, s, without friction. It is the sudden one up to a closing
  /// time of two travel times.
  pub fn linear_closure_pressure_rise(
    &self, mass_flow_reduction: T, closing_time: T)
    -> Result<T, FeedSystemError<T>>
  {
    not_negative("closing time", closing_time)?;
    let sudden = self.sudden_closure_pressure_rise(mass_flow_reduction);
    let return_time = T::from_f64(2.0) * self.travel_time();
    if closing_time <= return_time
    {
      return Ok(sudden);
    }
    Ok(sudden * return_time / closing_time)
  }

  /// Angular frequency, rad/s, of mode 1, 2, ... of the line between a tank,
  /// which keeps its pressure, and `end_compliance`, kg/Pa: the cavities of a
  /// pump or an accumulator beside a pump whose flow does not change. Note
  /// (7.6). Zero compliance is a closed end.
  pub fn natural_frequency(&self, mode: usize, end_compliance: T)
    -> Result<T, FeedSystemError<T>>
  {
    not_negative("end compliance", end_compliance)?;
    if mode == 0
    {
      return Err(FeedSystemError::InvalidArgument {
        name: "mode", value: T::zero() });
    }
    let half_pi = T::pi() / T::from_f64(2.0);
    let before = T::from_f64((mode - 1) as f64) * T::pi();
    let frequency = |phase: T| (before + phase) / self.travel_time();
    if end_compliance == T::zero()
    {
      return Ok(frequency(half_pi));
    }
    let ratio = self.compliance() / end_compliance;
    if !ratio.is_finite()
    {
      return Ok(frequency(half_pi));
    }
    // y tan y = ratio with y = before + phase
    let residual = |phase: T|
      (before + phase) * phase.sine() - ratio * phase.cosine();
    let phase = brent_root(
      residual, T::zero(), half_pi, T::zero(), MAXIMUM_ROOT_ITERATIONS)
      .map_err(|_| FeedSystemError::DidNotConverge)?;
    Ok(frequency(phase))
  }
}

/// What the end of the line opens into.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LineOutlet<T>
{
  /// A pump or valve that sets the flow, kg/s.
  MassFlow(T),
  /// An orifice of effective area (area times discharge coefficient), m^2,
  /// into a pressure, Pa. Zero area is a closed valve.
  Orifice { effective_area: T, back_pressure: T },
}

/// Pressure and flow along a line in time by the method of characteristics,
/// note (7.4) and (7.5).
///
/// The losses of the fittings are spread along the pipe. The dynamic pressure
/// is left out: it is `v / a` of a pressure wave.
#[derive(Clone, Debug, PartialEq)]
pub struct LineTransient<T>
{
  pipe: FeedLine<T>,
  liquid: LineLiquid<T>,
  line: LiquidLine<T>,
  pressure: Vec<T>,
  mass_flow: Vec<T>,
}

impl<T: RealField> LineTransient<T>
{
  /// Steady flow, kg/s, in `segments` equal pieces of the pipe, from
  /// `inlet_pressure`, Pa, at the tank, under a constant acceleration, m/s^2.
  /// `wave_speed` in m/s.
  pub fn steady(
    pipe: FeedLine<T>,
    liquid: LineLiquid<T>,
    wave_speed: T,
    segments: usize,
    inlet_pressure: T,
    axial_acceleration: T,
    mass_flow: T)
    -> Result<Self, FeedSystemError<T>>
  {
    if segments == 0
    {
      return Err(FeedSystemError::InvalidArgument {
        name: "segments", value: T::zero() });
    }
    let line = LiquidLine::new(
      pipe.length(), pipe.area(), liquid.density(), wave_speed)?;
    let mut transient = Self {
      pipe,
      liquid,
      line,
      pressure: Vec::new(),
      mass_flow: vec![mass_flow; segments + 1],
    };
    transient.pressure = vec![T::zero(); segments + 1];
    let loss = transient.segment_loss(mass_flow, axial_acceleration)?;
    let pressure = (0..=segments)
      .map(|point| inlet_pressure - T::from_f64(point as f64) * loss)
      .collect();
    transient.pressure = transient.unbroken(pressure)?;
    Ok(transient)
  }

  /// Pressures if the liquid boils nowhere.
  fn unbroken(&self, pressure: Vec<T>) -> Result<Vec<T>, FeedSystemError<T>>
  {
    for (point, &value) in pressure.iter().enumerate()
    {
      // written so that NaN is caught
      if !(value >= self.liquid.vapor_pressure())
      {
        return Err(FeedSystemError::ColumnSeparation {
          point, pressure: value });
      }
    }
    Ok(pressure)
  }

  /// Friction less the weight of the liquid in one piece of the pipe, Pa.
  fn segment_loss(&self, mass_flow: T, axial_acceleration: T)
    -> Result<T, FeedSystemError<T>>
  {
    let column =
      self.liquid.density() * axial_acceleration * self.pipe.drop();
    Ok((self.pipe.pressure_loss(&self.liquid, mass_flow)? - column)
      / T::from_f64((self.mass_flow.len() - 1) as f64))
  }

  pub fn line(&self) -> &LiquidLine<T> { &self.line }

  /// At the ends of the pieces from tank to pump, Pa.
  pub fn pressure(&self) -> &[T] { &self.pressure }

  /// At the same points, kg/s.
  pub fn mass_flow(&self) -> &[T] { &self.mass_flow }

  /// The only step in time, s, at which nothing is interpolated: that in which
  /// a wave crosses one piece.
  pub fn time_step(&self) -> T
  {
    self.line.travel_time() / T::from_f64((self.mass_flow.len() - 1) as f64)
  }

  /// Go one `time_step` ahead. The arguments hold at its end. After an error
  /// the state is what it was.
  pub fn step(
    &mut self,
    inlet_pressure: T,
    axial_acceleration: T,
    outlet: &LineOutlet<T>)
    -> Result<(), FeedSystemError<T>>
  {
    let two = T::from_f64(2.0);
    let impedance = self.line.impedance();
    let last = self.mass_flow.len() - 1;
    // p + Z m that arrives at a point from above, p - Z m from below
    let mut from_above = Vec::with_capacity(last);
    let mut from_below = Vec::with_capacity(last);
    for (&pressure, &flow) in self.pressure.iter().zip(&self.mass_flow)
    {
      let loss = self.segment_loss(flow, axial_acceleration)?;
      from_above.push(pressure + impedance * flow - loss);
      from_below.push(pressure - impedance * flow + loss);
    }
    let mut pressure = self.pressure.clone();
    let mut mass_flow = self.mass_flow.clone();
    pressure[0] = inlet_pressure;
    mass_flow[0] = (inlet_pressure - from_below[1]) / impedance;
    for point in 1..last
    {
      let (above, below) = (from_above[point - 1], from_below[point + 1]);
      pressure[point] = (above + below) / two;
      mass_flow[point] = (above - below) / (two * impedance);
    }
    let arriving = from_above[last - 1];
    mass_flow[last] = match *outlet
    {
      LineOutlet::MassFlow(flow) => flow,
      LineOutlet::Orifice { effective_area, back_pressure } =>
      {
        not_negative("effective area", effective_area)?;
        not_negative("back pressure", back_pressure)?;
        if effective_area == T::zero()
        {
          T::zero()
        }
        else
        {
          let excess = arriving - back_pressure;
          let resistance = two * excess.absolute_value()
            / (self.liquid.density() * effective_area * effective_area);
          two * excess / (impedance
            + (impedance * impedance + resistance).square_root())
        }
      }
    };
    pressure[last] = arriving - impedance * mass_flow[last];
    self.pressure = self.unbroken(pressure)?;
    self.mass_flow = mass_flow;
    Ok(())
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use core::f64::consts::PI;

  fn relative(value: f64, reference: f64) -> f64
  {
    (value - reference).abs() / reference.abs()
  }

  fn smooth_pipe() -> FeedLine<f64>
  {
    FeedLine::new(0.5, 20.0, 0.0, 0.0, 0.0).unwrap()
  }

  const WAVE_SPEED: f64 = 800.0;

  /// Waves are linear in the flow, laminar friction too. At flows of the order
  /// of `CREEP`, kg/s, a liquid can have so little viscosity that the loss is
  /// 1e-11 of a wave and still be laminar.
  const CREEP: f64 = 1.0e-7;

  fn frictionless(segments: usize, pressure: f64, mass_flow: f64)
    -> LineTransient<f64>
  {
    let liquid = LineLiquid::new(1140.0, 1.0e-9, 0.0).unwrap();
    let loss = smooth_pipe().pressure_loss(&liquid, CREEP).unwrap();
    assert!(loss < 1.0e-11 * CREEP * WAVE_SPEED / smooth_pipe().area());
    LineTransient::steady(
      smooth_pipe(), liquid, WAVE_SPEED, segments, pressure, 0.0, mass_flow)
      .unwrap()
  }

  #[test]
  fn wave_speed_falls_with_a_soft_wall()
  {
    // Steel, 200 GPa, water at 1480 m/s in a pipe of 0.5 m and 5 mm
    let free =
      PipeWall::new(5.0e-3, 2.0e11, PipeRestraint::ExpansionJoints).unwrap();
    let speed = free.wave_speed(1480.0, 1000.0, 0.5).unwrap();
    // the two compliances add
    let squared = 1.0 / (1.0 / (1480.0_f64 * 1480.0)
      + 1000.0 * 0.5 / (2.0e11 * 5.0e-3));
    assert!(relative(speed * speed, squared) < 1.0e-14);
    let held = PipeWall::new(
      5.0e-3, 2.0e11, PipeRestraint::Anchored { poisson_ratio: 0.3 }).unwrap();
    let held = held.wave_speed(1480.0, 1000.0, 0.5).unwrap();
    assert!(speed < held && held < 1480.0);
    let rigid =
      PipeWall::new(5.0e-3, 2.0e30, PipeRestraint::ExpansionJoints).unwrap();
    assert_eq!(rigid.wave_speed(1480.0, 1000.0, 0.5), Ok(1480.0));
  }

  #[test]
  fn compliance_inertance_and_impedance_belong_together()
  {
    let line = LiquidLine::new(20.0_f64, 0.2, 1140.0, 800.0).unwrap();
    let product = line.inertance() * line.compliance();
    assert!(relative(product.sqrt(), line.travel_time()) < 1.0e-15);
    let ratio = line.inertance() / line.compliance();
    assert!(relative(ratio.sqrt(), line.impedance()) < 1.0e-15);
  }

  #[test]
  fn frequencies_of_closed_and_soft_ends()
  {
    let line = LiquidLine::new(20.0_f64, 0.2, 1140.0, 800.0).unwrap();
    let base = PI * 800.0 / 40.0;
    for mode in 1..=5
    {
      let odd = (2 * mode - 1) as f64;
      let closed = line.natural_frequency(mode, 0.0).unwrap();
      assert!(relative(closed, odd * base) < 1.0e-14);
      let stiff =
        line.natural_frequency(mode, 1.0e-9 * line.compliance()).unwrap();
      assert!(stiff < closed && relative(stiff, closed) < 1.0e-8);
      for ratio in [1.0e-3, 0.3, 1.0, 40.0, 1.0e6]
      {
        let end = ratio * line.compliance();
        let y = line.natural_frequency(mode, end).unwrap()
          * line.travel_time();
        assert!(y > (mode - 1) as f64 * PI && y < (odd / 2.0) * PI);
        // cos y = omega Z C_e sin y
        assert!((y.cos() - y * ratio * y.sin()).abs()
          < 1.0e-14 * (1.0 + y * ratio));
      }
    }
    // liquid column on a soft spring: 1 / sqrt(I C), the column's own
    // compliance adds a third of itself
    let end = 1.0e4 * line.compliance();
    let lumped = 1.0 / (line.inertance()
      * (end + line.compliance() / 3.0)).sqrt();
    assert!(relative(line.natural_frequency(1, end).unwrap(), lumped)
      < 1.0e-9);
    assert!(line.natural_frequency(0, 0.0).is_err());
    assert!(line.natural_frequency(1, -1.0).is_err());
    let single = LiquidLine::new(20.0_f32, 0.2, 1140.0, 800.0).unwrap();
    let found = single.natural_frequency(1, 1.0e-20).unwrap();
    assert!(relative(f64::from(found), base) < 1.0e-6);
  }

  #[test]
  fn steady_flow_with_friction_stays()
  {
    let pipe = FeedLine::new(0.5, 25.0, 5.0e-5, 1.2, 20.0).unwrap();
    let liquid = LineLiquid::new(1140.0, 1.9e-4, 1.0e5).unwrap();
    let mut transient = LineTransient::steady(
      pipe, liquid, 700.0, 10, 5.0e5, 15.0, 900.0).unwrap();
    let start = transient.clone();
    let loss = pipe.pressure_loss(&liquid, 900.0).unwrap();
    let end = 5.0e5 + 1140.0 * 15.0 * 20.0 - loss;
    assert!(relative(start.pressure()[10], end) < 1.0e-14);
    // an orifice that passes this flow
    let area = 900.0 / (2.0 * 1140.0 * (end - 1.0e5)).sqrt();
    let outlet =
      LineOutlet::Orifice { effective_area: area, back_pressure: 1.0e5 };
    for _ in 0..500
    {
      transient.step(5.0e5, 15.0, &outlet).unwrap();
    }
    for point in 0..=10
    {
      assert!(relative(
        transient.pressure()[point], start.pressure()[point]) < 1.0e-11);
      assert!(relative(transient.mass_flow()[point], 900.0) < 1.0e-11);
    }
  }

  /// Sudden stop without friction: Joukowsky's rise, which returns with the
  /// period 4 L / a.
  #[test]
  fn sudden_stop_rings_with_joukowskys_pressure()
  {
    let segments = 8;
    let mass_flow = CREEP;
    let velocity = mass_flow / (1140.0 * smooth_pipe().area());
    // enough pressure to survive the return wave
    let base = 1.0e-3;
    let mut transient = frictionless(segments, base, mass_flow);
    let line = *transient.line();
    let rise = line.sudden_closure_pressure_rise(mass_flow);
    assert!(relative(rise, 1140.0 * WAVE_SPEED * velocity) < 1.0e-14);
    assert!(rise > 0.3 * base && rise < base);
    let start = transient.clone();
    for step in 1..=8 * segments
    {
      transient.step(base, 0.0, &LineOutlet::MassFlow(0.0)).unwrap();
      let phase = step % (4 * segments);
      let wanted = if phase > 0 && phase < 2 * segments
      {
        base + rise
      }
      else if phase > 2 * segments
      {
        base - rise
      }
      else
      {
        continue;
      };
      assert!(relative(transient.pressure()[segments], wanted) < 1.0e-9);
    }
    // after two periods the flow is what it was before the stop
    for point in 0..segments
    {
      assert!(relative(
        transient.mass_flow()[point], start.mass_flow()[point]) < 1.0e-9);
    }
    assert!(relative(
      8.0 * segments as f64 * transient.time_step(),
      2.0 * 2.0 * PI / line.natural_frequency(1, 0.0).unwrap()) < 1.0e-14);
  }

  #[test]
  fn slow_closure_raises_the_pressure_less()
  {
    let segments = 10;
    let mass_flow = CREEP;
    let line = *frictionless(segments, 2.0e-3, 0.0).line();
    for periods in [1_usize, 2, 3, 5]
    {
      // closing time in units of the return time
      let steps = 2 * segments * periods;
      let mut transient = frictionless(segments, 2.0e-3, mass_flow);
      let time = steps as f64 * transient.time_step();
      let mut highest = 0.0_f64;
      for step in 1..=steps + 10
      {
        let left = (1.0 - step as f64 / steps as f64).max(0.0);
        transient.step(2.0e-3, 0.0, &LineOutlet::MassFlow(left * mass_flow))
          .unwrap();
        highest = highest.max(transient.pressure()[segments] - 2.0e-3);
      }
      let closed =
        line.linear_closure_pressure_rise(mass_flow, time).unwrap();
      assert!(relative(highest, closed) < 1.0e-9, "{highest} {closed}");
      assert!(relative(closed,
        2.0 * line.inertance() * mass_flow / time) < 1.0e-12);
    }
  }

  /// A column that starts to move from rest behaves as a rigid one when the
  /// pressure at its ends changes slowly.
  #[test]
  fn slow_changes_are_those_of_a_rigid_column()
  {
    // a loss of 0.07 dynamic pressures, 1e-3 of the pressure difference
    let liquid = LineLiquid::new(1140.0, 1.0e-12, 1.0e4).unwrap();
    let mut transient = LineTransient::steady(
      smooth_pipe(), liquid, WAVE_SPEED, 10, 1.0e6, 0.0, 0.0).unwrap();
    let inertance = transient.line().inertance();
    let time_step = transient.time_step();
    let outlet =
      LineOutlet::Orifice { effective_area: 0.02, back_pressure: 5.0e5 };
    let mut rigid = 0.0_f64;
    for _ in 0..4000
    {
      transient.step(1.0e6, 0.0, &outlet).unwrap();
      let rate = |flow: f64|
        (5.0e5 - flow * flow / (2.0 * 1140.0 * 4.0e-4)) / inertance;
      let middle = rigid + 0.5 * time_step * rate(rigid);
      rigid += time_step * rate(middle);
    }
    // both have reached the flow of the orifice
    let end = 0.02 * (2.0 * 1140.0 * 5.0e5_f64).sqrt();
    assert!(relative(rigid, end) < 1.0e-6);
    assert!(relative(transient.mass_flow()[10], end) < 1.0e-3);
  }

  #[test]
  fn a_torn_column_is_reported_and_the_state_kept()
  {
    let liquid = LineLiquid::new(1140.0, 1.9e-4, 1.0e5).unwrap();
    let mut transient = LineTransient::steady(
      smooth_pipe(), liquid, WAVE_SPEED, 4, 1.0e6, 0.0, 0.0).unwrap();
    let before = transient.clone();
    // pulling 500 kg/s out at once needs more than the pressure there is
    let error = transient.step(1.0e6, 0.0, &LineOutlet::MassFlow(500.0));
    assert!(matches!(
      error, Err(FeedSystemError::ColumnSeparation { point: 4, .. })));
    assert_eq!(transient, before);
    let shut =
      LineOutlet::Orifice { effective_area: 0.0, back_pressure: 1.0e5 };
    transient.step(1.0e6, 0.0, &shut).unwrap();
    assert_eq!(transient.mass_flow()[4], 0.0);
    let wrong =
      LineOutlet::Orifice { effective_area: -1.0, back_pressure: 1.0e5 };
    assert!(transient.step(1.0e6, 0.0, &wrong).is_err());
    assert!(transient
      .step(1.0e6, 0.0, &LineOutlet::MassFlow(f64::NAN)).is_err());
  }

  #[test]
  fn impossible_lines_are_refused()
  {
    assert!(LiquidLine::new(0.0_f64, 0.2, 1140.0, 800.0).is_err());
    assert!(LiquidLine::new(20.0_f64, 0.2, 1140.0, f64::INFINITY).is_err());
    let joints = PipeRestraint::ExpansionJoints;
    assert!(PipeWall::new(0.0_f64, 2.0e11, joints).is_err());
    assert!(PipeWall::new(
      1.0e-3_f64, 2.0e11, PipeRestraint::Anchored { poisson_ratio: 0.6 })
      .is_err());
    let liquid = LineLiquid::new(1140.0, 1.9e-4, 1.0e5).unwrap();
    assert!(LineTransient::steady(
      smooth_pipe(), liquid, 700.0, 0, 5.0e5, 0.0, 0.0).is_err());
    // below the vapor pressure from the start
    assert!(LineTransient::steady(
      smooth_pipe(), liquid, 700.0, 4, 0.9e5, 0.0, 0.0).is_err());
  }
}
