//! What is assumed about the parts of an engine: efficiencies, pressure losses
//! and the heat taken up in the cooling jacket.
//!
//! Derivation: `documents/derivations/EngineCycles.md` sections 2 and 3. C++
//! twin: `Cycle/Components.h`.

use cosmos_numerical::field::RealField;

use super::{fraction, not_negative, positive, CycleError};

/// Of the parts that do or take work. All in (0, 1]; none has a default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Efficiencies<T>
{
  /// Overall: isentropic work over shaft work, bearings and seals included.
  pub oxidizer_pump: T,
  /// Overall.
  pub fuel_pump: T,
  /// Of the small pump that lifts the minor propellant of a staged combustion
  /// engine from the main pump into the preburner. Overall.
  pub kick_pump: T,
  /// Shaft work over the isentropic drop, for the turbine in the oxidizer-rich
  /// gas.
  pub oxidizer_rich_turbine: T,
  /// The same for the turbine in fuel-rich gas or heated fuel.
  pub fuel_rich_turbine: T,
}

impl<T: RealField> Efficiencies<T>
{
  /// Nothing is lost: the limit that a check can calculate by hand.
  pub fn ideal() -> Self
  {
    let one = T::one();
    Self {
      oxidizer_pump: one,
      fuel_pump: one,
      kick_pump: one,
      oxidizer_rich_turbine: one,
      fuel_rich_turbine: one,
    }
  }

  pub(super) fn check(&self) -> Result<(), CycleError<T>>
  {
    fraction("oxidizer pump efficiency", self.oxidizer_pump)?;
    fraction("fuel pump efficiency", self.fuel_pump)?;
    fraction("kick pump efficiency", self.kick_pump)?;
    fraction("oxidizer-rich turbine efficiency", self.oxidizer_rich_turbine)?;
    fraction("fuel-rich turbine efficiency", self.fuel_rich_turbine)?;
    Ok(())
  }
}

/// The pressure lost in a part, as a share of the pressure behind it plus a
/// constant. Humble gives injectors and jackets the first way (Eqs. 5.19 and
/// 5.20) and feed lines the second (Eq. 5.18).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PressureLoss<T>
{
  /// Loss over the pressure behind the part.
  pub fraction: T,
  /// Pa
  pub constant: T,
}

impl<T: RealField> PressureLoss<T>
{
  pub fn none() -> Self
  {
    Self { fraction: T::zero(), constant: T::zero() }
  }

  /// A share of the pressure behind the part.
  pub fn proportional(fraction: T) -> Self
  {
    Self { fraction, constant: T::zero() }
  }

  /// The pressure that must stand before the part, Pa.
  pub fn inlet_pressure(&self, outlet_pressure: T) -> T
  {
    outlet_pressure + self.fraction * outlet_pressure + self.constant
  }

  /// The outlet pressure that belongs to an inlet pressure, Pa.
  pub(super) fn outlet_pressure(&self, inlet_pressure: T) -> T
  {
    (inlet_pressure - self.constant) / (T::one() + self.fraction)
  }

  fn check(&self, name: &'static str) -> Result<(), CycleError<T>>
  {
    not_negative(name, self.fraction)?;
    not_negative(name, self.constant)?;
    Ok(())
  }
}

/// The pressure losses between pumps and thrust chamber.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PressureLosses<T>
{
  /// Of lines and valves behind each pump.
  pub line: PressureLoss<T>,
  /// Of the cooling jacket, on the side of the fuel.
  pub jacket: PressureLoss<T>,
  /// Of the injector of a preburner or gas generator.
  pub preburner_injector: PressureLoss<T>,
  /// Of the main injector for liquid, or for fuel straight from the jacket.
  pub liquid_injector: PressureLoss<T>,
  /// Of the main injector for turbine exhaust, its ducts included.
  pub gas_injector: PressureLoss<T>,
  /// Static pressure at the injector face over the chamber pressure, which is
  /// the stagnation pressure at the nozzle entrance. About 1.03 for liquids
  /// and 0.98 for two gases (`ThrustChamberAndInjector.md`).
  pub face_pressure_ratio: T,
}

impl<T: RealField> PressureLosses<T>
{
  /// Nothing is lost.
  pub fn none() -> Self
  {
    let none = PressureLoss::none();
    Self {
      line: none,
      jacket: none,
      preburner_injector: none,
      liquid_injector: none,
      gas_injector: none,
      face_pressure_ratio: T::one(),
    }
  }

  pub(super) fn check(&self) -> Result<(), CycleError<T>>
  {
    self.line.check("line loss")?;
    self.jacket.check("jacket loss")?;
    self.preburner_injector.check("preburner injector loss")?;
    self.liquid_injector.check("liquid injector loss")?;
    self.gas_injector.check("gas injector loss")?;
    positive("face pressure ratio", self.face_pressure_ratio)?;
    Ok(())
  }

  /// Before the main injector on its liquid side, Pa.
  pub(super) fn liquid_injector_inlet(&self, chamber_pressure: T) -> T
  {
    self.liquid_injector
      .inlet_pressure(self.face_pressure_ratio * chamber_pressure)
  }

  /// Behind the turbines that feed the main injector, Pa.
  pub(super) fn gas_injector_inlet(&self, chamber_pressure: T) -> T
  {
    self.gas_injector
      .inlet_pressure(self.face_pressure_ratio * chamber_pressure)
  }

  /// Behind the pump that feeds a burner directly, Pa.
  pub(super) fn discharge_to_burner(&self, burner_pressure: T) -> T
  {
    self.line.inlet_pressure(
      self.preburner_injector.inlet_pressure(burner_pressure))
  }

  /// Behind the pump whose propellant passes the jacket to `end`, Pa.
  pub(super) fn discharge_through_jacket(&self, end: T) -> T
  {
    self.line.inlet_pressure(self.jacket.inlet_pressure(end))
  }
}

/// Share of the chamber pressure in the heat that a kilogram of propellant
/// gives to the walls. The heat flux rises as `p_c^0.8` (Bartz, Sutton Eq.
/// 8-22) and the flow through a throat as `p_c`.
pub const JACKET_HEAT_EXPONENT: f64 = -0.2;

/// The heat that the cooling jacket moves from the chamber gas to the fuel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JacketHeat<T>
{
  /// Heat flow over the mass flow of the whole engine, J/kg, at the reference
  /// chamber pressure.
  pub per_propellant: T,
  /// Pa
  pub reference_chamber_pressure: T,
}

impl<T: RealField> JacketHeat<T>
{
  /// Walls that take no heat.
  pub fn none() -> Self
  {
    Self { per_propellant: T::zero(), reference_chamber_pressure: T::one() }
  }

  /// Heat over mass flow of the whole engine, J/kg, with the same throat.
  pub fn at(&self, chamber_pressure: T) -> T
  {
    self.per_propellant
      * (chamber_pressure / self.reference_chamber_pressure)
        .power(T::from_f64(JACKET_HEAT_EXPONENT))
  }

  pub(super) fn check(&self) -> Result<(), CycleError<T>>
  {
    not_negative("jacket heat", self.per_propellant)?;
    positive("reference chamber pressure", self.reference_chamber_pressure)?;
    Ok(())
  }
}

#[cfg(test)]
mod tests
{
  use super::*;

  #[test]
  fn a_loss_is_a_share_of_the_pressure_behind_the_part_and_a_constant()
  {
    let loss = PressureLoss { fraction: 0.25_f64, constant: 3.0e5 };
    assert_eq!(loss.inlet_pressure(4.0e6), 5.3e6);
    // the search for a corner goes the other way
    assert!((loss.outlet_pressure(5.3e6) / 4.0e6 - 1.0).abs() < 1.0e-15);
  }
}
