//! The pipe from tank to pump: friction, pressure at the pump inlet and net
//! positive suction head, as they follow acceleration and liquid level.
//!
//! Derivation: `documents/derivations/PropellantFeedSystem.md` section 5.
//! C++ twin: `FeedSystem/FeedLine.h`.

use cosmos_numerical::field::RealField;

use super::super::propellants::{Phase, Propellant};
use super::super::turbopump::suction::net_positive_suction_head;
use super::{finite, not_negative, positive, FeedSystemError};

/// Below this Reynolds number the friction factor is `64 / Re`. The other
/// terms of Churchill's expression are then under 1e-90 of it.
const LOWEST_CHURCHILL_REYNOLDS_NUMBER: f64 = 1.0;

/// Darcy's friction factor, note (5.2): pressure loss per dynamic pressure and
/// per diameter of length. Churchill's (1977) single expression for laminar,
/// transitional and turbulent flow, from the Reynolds number and the roughness
/// over the diameter. Between Reynolds numbers of 2100 and 4000 it is one
/// smooth guess; pipes differ there.
pub fn darcy_friction_factor<T: RealField>(
  reynolds_number: T, relative_roughness: T)
  -> Result<T, FeedSystemError<T>>
{
  let real = T::from_f64;
  let reynolds = positive("Reynolds number", reynolds_number)?;
  let roughness = not_negative("relative roughness", relative_roughness)?;
  if reynolds < real(LOWEST_CHURCHILL_REYNOLDS_NUMBER)
  {
    return Ok(real(64.0) / reynolds);
  }
  // Everything is divided by (8/Re)^12, which is what is left in laminar flow
  // and keeps the sixteenth powers in the range of `f32`.
  let laminar = real(8.0) / reynolds;
  let logarithm = (T::one()
    / ((real(7.0) / reynolds).power(real(0.9)) + real(0.27) * roughness))
    .natural_logarithm();
  // (A + B)^(-3/2) with A = a^16, B = b^16 as m^-24 (1 + (n/m)^16)^(-3/2)
  let turbulent = (real(2.457) * logarithm).absolute_value();
  let transitional = real(37530.0) / reynolds;
  let larger = turbulent.maximum(transitional);
  let ratio = turbulent.minimum(transitional) / larger;
  let blend = T::one() + ratio.power(real(16.0));
  // the twelfth root of (A + B)^(-3/2)
  let rough = T::one() / (larger * larger * blend.power(real(0.125)));
  let (high, low) = (laminar.maximum(rough), laminar.minimum(rough));
  Ok(real(8.0) * high
    * (T::one() + (low / high).power(real(12.0))).power(real(1.0 / 12.0)))
}

/// What a line has to know of its liquid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineLiquid<T>
{
  density: T,
  viscosity: T,
  vapor_pressure: T,
}

impl<T: RealField> LineLiquid<T>
{
  /// Density in kg/m^3, dynamic viscosity in Pa s, vapor pressure in Pa.
  pub fn new(density: T, viscosity: T, vapor_pressure: T)
    -> Result<Self, FeedSystemError<T>>
  {
    Ok(Self {
      density: positive("liquid density", density)?,
      viscosity: positive("liquid viscosity", viscosity)?,
      vapor_pressure: not_negative("vapor pressure", vapor_pressure)?,
    })
  }

  /// The propellant at a temperature, K, and pressure, Pa, which has to be a
  /// liquid. The line then has these properties everywhere.
  pub fn of<P: Propellant<T>>(propellant: &P, temperature: T, pressure: T)
    -> Result<Self, FeedSystemError<T>>
  {
    let state =
      propellant.state(temperature, pressure)?.require(Phase::Liquid)?;
    Self::new(
      state.density,
      propellant.transport_properties(&state).dynamic_viscosity,
      propellant.vapor_pressure(temperature)?)
  }

  /// kg/m^3
  pub fn density(&self) -> T { self.density }
  /// Pa s
  pub fn viscosity(&self) -> T { self.viscosity }
  /// Pa
  pub fn vapor_pressure(&self) -> T { self.vapor_pressure }
}

/// A round pipe from the tank outlet to the pump.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeedLine<T>
{
  diameter: T,
  length: T,
  roughness: T,
  loss_coefficient: T,
  drop: T,
}

impl<T: RealField> FeedLine<T>
{
  /// Lengths in m. `roughness` is that of sand grains. `loss_coefficient` is
  /// the sum over inlet, bends, bellows and valves, per dynamic pressure in
  /// the pipe. `drop` is the height of the tank outlet above the pump along
  /// the vehicle's axis, at most the length; negative if the pump is higher.
  pub fn new(
    diameter: T, length: T, roughness: T, loss_coefficient: T, drop: T)
    -> Result<Self, FeedSystemError<T>>
  {
    let line = Self {
      diameter: positive("line diameter", diameter)?,
      length: positive("line length", length)?,
      roughness: not_negative("line roughness", roughness)?,
      loss_coefficient: not_negative("loss coefficient", loss_coefficient)?,
      drop: finite("line drop", drop)?,
    };
    if drop.absolute_value() > length
    {
      return Err(FeedSystemError::InvalidArgument {
        name: "line drop", value: drop });
    }
    if !(roughness < diameter)
    {
      return Err(FeedSystemError::InvalidArgument {
        name: "line roughness", value: roughness });
    }
    Ok(line)
  }

  /// m
  pub fn diameter(&self) -> T { self.diameter }
  /// m
  pub fn length(&self) -> T { self.length }
  /// m
  pub fn roughness(&self) -> T { self.roughness }
  pub fn loss_coefficient(&self) -> T { self.loss_coefficient }
  /// m
  pub fn drop(&self) -> T { self.drop }

  /// m^2
  pub fn area(&self) -> T
  {
    T::pi() * self.diameter * self.diameter / T::from_f64(4.0)
  }

  /// `length / area`, 1/m: pressure difference per rate of change of the mass
  /// flow.
  pub fn inertance(&self) -> T { self.length / self.area() }

  /// Loss of total pressure, Pa, with the sign of the mass flow, kg/s.
  pub fn pressure_loss(&self, liquid: &LineLiquid<T>, mass_flow: T)
    -> Result<T, FeedSystemError<T>>
  {
    finite("mass flow", mass_flow)?;
    if mass_flow == T::zero()
    {
      return Ok(T::zero());
    }
    let velocity = mass_flow / (liquid.density * self.area());
    let reynolds = liquid.density * velocity.absolute_value() * self.diameter
      / liquid.viscosity;
    let friction =
      darcy_friction_factor(reynolds, self.roughness / self.diameter)?;
    Ok((friction * self.length / self.diameter + self.loss_coefficient)
      * liquid.density * velocity * velocity.absolute_value()
      / T::from_f64(2.0))
  }

  /// Total pressure at the pump inlet less the pressure of the ullage, Pa,
  /// note (5.1).
  fn pressure_gain(&self, liquid: &LineLiquid<T>, flow: &LineFlow<T>)
    -> Result<T, FeedSystemError<T>>
  {
    not_negative("liquid level", flow.liquid_level)?;
    finite("axial acceleration", flow.axial_acceleration)?;
    finite("rate of the mass flow", flow.mass_flow_rate)?;
    let column = liquid.density * flow.axial_acceleration
      * (flow.liquid_level + self.drop);
    Ok(column - self.pressure_loss(liquid, flow.mass_flow)?
      - self.inertance() * flow.mass_flow_rate)
  }

  /// What the pump finds at its inlet under a given ullage pressure, Pa.
  /// Note (5.1).
  pub fn pump_inlet(
    &self,
    liquid: &LineLiquid<T>,
    ullage_pressure: T,
    flow: &LineFlow<T>)
    -> Result<PumpInletCondition<T>, FeedSystemError<T>>
  {
    not_negative("ullage pressure", ullage_pressure)?;
    let total_pressure = ullage_pressure + self.pressure_gain(liquid, flow)?;
    let velocity = flow.mass_flow / (liquid.density * self.area());
    Ok(PumpInletCondition {
      total_pressure,
      static_pressure: total_pressure
        - liquid.density * velocity * velocity / T::from_f64(2.0),
      velocity,
      net_positive_suction_head: net_positive_suction_head(
        total_pressure, liquid.vapor_pressure, liquid.density),
    })
  }

  /// The ullage pressure, Pa, that gives a total pressure at the end of the
  /// line: the pressure budget of a tank. Zero or less when the liquid column
  /// alone is enough.
  ///
  /// For a pressure-fed engine the end of the line is the injector manifold.
  pub fn required_ullage_pressure(
    &self,
    liquid: &LineLiquid<T>,
    inlet_total_pressure: T,
    flow: &LineFlow<T>)
    -> Result<T, FeedSystemError<T>>
  {
    finite("inlet total pressure", inlet_total_pressure)?;
    Ok(inlet_total_pressure - self.pressure_gain(liquid, flow)?)
  }
}

/// What the vehicle and the engine do to the line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineFlow<T>
{
  /// Height of the free surface above the tank outlet, m.
  pub liquid_level: T,
  /// Specific force along the vehicle's axis, m/s^2, positive when it presses
  /// the liquid toward the engine: standard gravity on the pad, zero in free
  /// fall.
  pub axial_acceleration: T,
  /// Toward the engine, kg/s.
  pub mass_flow: T,
  /// Its rate of change, kg/s^2: positive during the start of the engine.
  pub mass_flow_rate: T,
}

/// At the inlet of the pump.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PumpInletCondition<T>
{
  /// Pa
  pub total_pressure: T,
  /// Pa
  pub static_pressure: T,
  /// m/s
  pub velocity: T,
  /// m. Negative when the liquid boils.
  pub net_positive_suction_head: T,
}

#[cfg(test)]
mod tests
{
  use super::super::super::propellants::substances::{methane, oxygen};
  use super::super::super::propellants::PropellantError;
  use super::*;
  use cosmos_numerical::root_finding::bracketed::brent_root;

  fn relative(value: f64, reference: f64) -> f64
  {
    (value - reference).abs() / reference.abs()
  }

  fn factor(reynolds: f64, roughness: f64) -> f64
  {
    darcy_friction_factor(reynolds, roughness).unwrap()
  }

  /// Colebrook's equation in x = 1 / sqrt(f).
  fn colebrook(reynolds: f64, roughness: f64) -> f64
  {
    let residual = |x: f64|
      x + 2.0 * (roughness / 3.7 + 2.51 * x / reynolds).log10();
    let x = brent_root(residual, 1.0, 100.0, 0.0, 200).unwrap();
    1.0 / (x * x)
  }

  #[test]
  fn friction_is_laminar_below_and_rough_above()
  {
    for reynolds in [1.0e-3, 0.999, 1.0, 1.001, 10.0, 500.0, 1000.0]
    {
      assert!(relative(factor(reynolds, 0.0), 64.0 / reynolds) < 1.0e-8);
    }
    for roughness in [1.0e-5_f64, 1.0e-3, 0.05]
    {
      let rough = 2.457 / 8.0_f64.sqrt() * (1.0 / (0.27 * roughness)).ln();
      let found = factor(1.0e13, roughness);
      assert!(relative(found, 1.0 / (rough * rough)) < 1.0e-5);
      // von Karman's rough law with 3.7
      let karman = 2.0 * (3.7 / roughness).log10();
      assert!(relative(found, 1.0 / (karman * karman)) < 1.0e-3);
    }
  }

  /// The form in the code is Churchill's expression as it is written in the
  /// note.
  #[test]
  fn friction_is_churchills_expression()
  {
    for reynolds in [2.0, 1.5e3, 2.3e3, 3.0e3, 5.0e3, 1.0e5, 1.0e8]
    {
      for roughness in [0.0, 1.0e-4, 1.0e-2]
      {
        let r: f64 = reynolds;
        let a = (2.457
          * (1.0 / ((7.0 / r).powf(0.9) + 0.27 * roughness)).ln()).powi(16);
        let b = (37530.0 / r).powi(16);
        let plain =
          8.0 * ((8.0 / r).powi(12) + (a + b).powf(-1.5)).powf(1.0 / 12.0);
        assert!(relative(factor(r, roughness), plain) < 1.0e-13);
        let single =
          darcy_friction_factor(r as f32, roughness as f32).unwrap();
        assert!(relative(f64::from(single), plain) < 1.0e-5);
      }
    }
  }

  #[test]
  fn friction_is_close_to_colebrook_in_turbulent_flow()
  {
    let (mut lowest, mut highest) = (0.0_f64, 0.0_f64);
    for i in 0..=88
    {
      let reynolds = 4000.0 * 10.0_f64.powf(f64::from(i) / 20.0);
      for roughness in [0.0, 1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2, 0.05]
      {
        let error =
          factor(reynolds, roughness) / colebrook(reynolds, roughness) - 1.0;
        lowest = lowest.min(error);
        highest = highest.max(error);
      }
    }
    println!("Churchill over Colebrook: {lowest} {highest}");
    assert!(lowest > -0.03 && highest < 0.04, "{lowest} {highest}");
  }

  fn line() -> FeedLine<f64>
  {
    FeedLine::new(0.5, 25.0, 5.0e-5, 1.2, 20.0).unwrap()
  }

  fn flow(level: f64, acceleration: f64, mass_flow: f64) -> LineFlow<f64>
  {
    LineFlow {
      liquid_level: level,
      axial_acceleration: acceleration,
      mass_flow,
      mass_flow_rate: 0.0,
    }
  }

  #[test]
  fn loss_is_odd_and_laminar_loss_is_that_of_poiseuille()
  {
    let water = LineLiquid::new(1000.0, 1.0e-3, 2.3e3).unwrap();
    let line = line();
    assert_eq!(line.pressure_loss(&water, 0.0), Ok(0.0));
    let loss = |mass_flow: f64| line.pressure_loss(&water, mass_flow).unwrap();
    assert_eq!(loss(-700.0), -loss(700.0));
    let pipe = FeedLine::new(0.01_f64, 3.0, 0.0, 0.0, 0.0).unwrap();
    let mass_flow = 5.0e-3;
    // 128 mu L Q / (pi D^4)
    let poiseuille = 128.0 * 1.0e-3 * 3.0 * (mass_flow / 1000.0)
      / (core::f64::consts::PI * 1.0e-8);
    assert!(relative(
      pipe.pressure_loss(&water, mass_flow).unwrap(), poiseuille) < 1.0e-9);
    // a rough wall, von Karman and Prandtl: 1 / sqrt(f) = -2 log10(k / 3.7 D)
    let rough = FeedLine::new(0.25_f64, 40.0, 1.0e-3, 0.0, 0.0).unwrap();
    let speed = 5.0;
    let friction = rough.pressure_loss(&water, 1000.0 * rough.area() * speed)
      .unwrap() / (40.0 / 0.25 * 0.5 * 1000.0 * speed * speed);
    let karman = -2.0 * (1.0e-3_f64 / (3.7 * 0.25)).log10();
    assert!((1.0 / friction.sqrt() - karman).abs() < 0.02);
  }

  #[test]
  fn inlet_pressure_follows_acceleration_level_and_start()
  {
    let oxygen = oxygen::<f64>().unwrap();
    let liquid = LineLiquid::of(&oxygen, 90.0, 3.0e5).unwrap();
    // CoolProp 8.1.0 at 90 K and 3e5 Pa
    assert!(relative(liquid.density(), 1142.5502) < 1.0e-4);
    let line = line();
    let at = |flow: &LineFlow<f64>|
      line.pump_inlet(&liquid, 3.0e5, flow).unwrap();
    let rest = at(&flow(10.0, 0.0, 0.0));
    assert_eq!(rest.total_pressure, 3.0e5);
    assert_eq!(rest.static_pressure, 3.0e5);
    let pad = at(&flow(10.0, 9.80665, 0.0));
    let column = liquid.density() * 9.80665 * 30.0;
    assert!(relative(pad.total_pressure, 3.0e5 + column) < 1.0e-14);
    let gained =
      pad.net_positive_suction_head - rest.net_positive_suction_head;
    assert!(relative(gained, 30.0) < 1.0e-12);
    // half more acceleration makes up for a column a third shorter
    let boost = at(&flow(0.0, 14.709975, 0.0));
    assert!(relative(boost.total_pressure, pad.total_pressure) < 1.0e-14);

    let running = at(&flow(10.0, 9.80665, 700.0));
    let section = core::f64::consts::PI * 0.0625;
    assert!(relative(
      running.velocity * section * liquid.density(), 700.0) < 1.0e-14);
    let dynamic =
      0.5 * liquid.density() * running.velocity * running.velocity;
    assert!(relative(
      running.total_pressure - running.static_pressure, dynamic) < 1.0e-9);
    let starting =
      at(&LineFlow { mass_flow_rate: 700.0, ..flow(10.0, 9.80665, 700.0) });
    assert!(relative(
      running.total_pressure - starting.total_pressure,
      25.0 / line.area() * 700.0) < 1.0e-10);
  }

  #[test]
  fn required_ullage_pressure_inverts_the_inlet_pressure()
  {
    let methane = methane::<f64>().unwrap();
    let liquid = LineLiquid::of(&methane, 112.0, 4.0e5).unwrap();
    let flow = LineFlow {
      liquid_level: 7.0,
      axial_acceleration: 20.0,
      mass_flow: 400.0,
      mass_flow_rate: -50.0,
    };
    let line = line();
    let inlet = line.pump_inlet(&liquid, 4.0e5, &flow).unwrap();
    let ullage = line
      .required_ullage_pressure(&liquid, inlet.total_pressure, &flow)
      .unwrap();
    assert!(relative(ullage, 4.0e5) < 1.0e-14);
  }

  /// Humble's example of section 5.5: 700 kPa in the chamber, 140 kPa over the
  /// injector, 50 kPa in the lines and a dynamic pressure at 10 m/s give his
  /// tank pressures, in Pa (p. 285). The line is one with that loss.
  #[test]
  fn tank_pressure_of_humbles_stage()
  {
    for (density, expected) in [(810.0, 930.5e3), (1142.0, 947.1e3)]
    {
      let liquid = LineLiquid::new(density, 1.0e-4, 0.0).unwrap();
      let dynamic = 0.5 * density * 100.0;
      let smooth = FeedLine::new(0.1_f64, 1.0, 0.0, 0.0, 0.0).unwrap();
      let mass_flow = density * smooth.area() * 10.0;
      let friction = smooth.pressure_loss(&liquid, mass_flow).unwrap();
      let coefficient = (50.0e3 - friction) / dynamic;
      let line = FeedLine::new(0.1, 1.0, 0.0, coefficient, 0.0).unwrap();
      let tank = line.required_ullage_pressure(
        &liquid, 840.0e3 + dynamic, &flow(0.0, 0.0, mass_flow)).unwrap();
      assert!(relative(tank, expected) < 1.0e-4, "{tank}");
    }
  }

  #[test]
  fn impossible_lines_and_boiling_liquids_are_refused()
  {
    assert!(FeedLine::new(0.0_f64, 1.0, 0.0, 0.0, 0.0).is_err());
    assert!(FeedLine::new(0.1_f64, 1.0, 0.1, 0.0, 0.0).is_err());
    assert!(FeedLine::new(0.1_f64, 1.0, 0.0, -1.0, 0.0).is_err());
    assert!(FeedLine::new(0.1_f64, 1.0, 0.0, 0.0, -1.1).is_err());
    assert!(FeedLine::new(0.1_f64, 1.0, 0.0, 0.0, f64::NAN).is_err());
    assert!(darcy_friction_factor(0.0_f64, 0.0).is_err());
    assert!(darcy_friction_factor(1.0e5_f64, -1.0).is_err());
    let oxygen = oxygen::<f64>().unwrap();
    assert!(matches!(
      LineLiquid::of(&oxygen, 100.0, 1.0e5),
      Err(FeedSystemError::Propellant(PropellantError::WrongPhase { .. }))));
    // methane freezes at 90.7 K
    assert!(matches!(
      LineLiquid::of(&methane::<f64>().unwrap(), 88.0, 1.0e6),
      Err(FeedSystemError::Propellant(_))));
  }
}
