//! A gaseous film on the wall as a lower adiabatic wall temperature (note,
//! section 12).
//!
//! Hatch and Papell, NASA TN D-130 (1959), Eqs. 10 to 12a: air and helium
//! films, subsonic streams, no reaction. In a rocket this is a rough estimate.
//! C++ twin: `Propulsion/LiquidRocketEngine/Cooling/FilmCooling.h`.

use cosmos_numerical::field::RealField;

use super::{positive, CoolingError};

/// I / (w c_p) up to which the film keeps the wall at its own temperature.
pub const FILM_ONSET: f64 = 0.04;

/// A tangential slot and the film that leaves it, in the state at the slot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FilmSlot<T: RealField>
{
  /// w, mass flow over the length of the slot, which is the circumference of
  /// the chamber there, kg/(s m).
  pub mass_flow_per_width: T,
  /// S, m.
  pub height: T,
  /// T_f, K.
  pub temperature: T,
  /// At constant pressure, J/(kg K).
  pub heat_capacity: T,
  /// kg/m^3.
  pub density: T,
  /// lambda / (rho c_p), m^2/s.
  pub thermal_diffusivity: T,
  /// Of the burnt gas beside the slot, m/s.
  pub gas_velocity: T,
}

impl<T: RealField> FilmSlot<T>
{
  /// This slot, if every number is in its domain.
  pub fn validated(self) -> Result<Self, CoolingError<T>>
  {
    positive("film mass flow per width", self.mass_flow_per_width)?;
    positive("slot height", self.height)?;
    positive("film temperature", self.temperature)?;
    positive("film heat capacity", self.heat_capacity)?;
    positive("film density", self.density)?;
    positive("film thermal diffusivity", self.thermal_diffusivity)?;
    positive("gas velocity at the slot", self.gas_velocity)?;
    Ok(self)
  }

  /// V_f = w / (rho S), m/s.
  pub fn film_velocity(&self) -> T
  {
    self.mass_flow_per_width / (self.density * self.height)
  }

  /// eta_f in (0, 1], after the film has passed the integral of the gas-side
  /// coefficient over the length of the wall, W/(m K): the drop of the
  /// adiabatic wall temperature over the largest possible one.
  pub fn effectiveness(&self, coefficient_integral: T) -> T
  {
    let one = T::one();
    let excess = coefficient_integral
      / (self.mass_flow_per_width * self.heat_capacity)
      - T::from_f64(FILM_ONSET);
    if excess <= T::zero()
    {
      return one;
    }
    let velocity_ratio = self.gas_velocity / self.film_velocity();
    let mixing = if velocity_ratio >= one
    {
      one + T::from_f64(0.4) * (velocity_ratio - one).arctangent()
    }
    else
    {
      velocity_ratio
        .power(T::from_f64(-1.5) * (one / velocity_ratio - one))
    };
    let peclet_number =
      self.height * self.gas_velocity / self.thermal_diffusivity;
    (-excess * peclet_number.power(T::from_f64(0.125)) * mixing).exponential()
  }

  /// T_aw - eta_f (T_aw - T_f), K, from the adiabatic wall temperature without
  /// a film in K and the same integral as `effectiveness`, W/(m K).
  pub fn adiabatic_wall_temperature(
    &self,
    without_film: T,
    coefficient_integral: T) -> T
  {
    without_film - self.effectiveness(coefficient_integral)
      * (without_film - self.temperature)
  }
}

#[cfg(test)]
mod tests
{
  use super::super::test_support::{assert_close, refused};
  use super::*;

  /// The worked example of NASA TN D-130 (p. 8 to 10), first pass, in its own
  /// units of foot, pound, second, Btu and degree Rankine, which the equation
  /// allows: 16.84 lb/s of air at 540 R on a circumference of 6.2832 ft, slot
  /// 0.0208 ft, 1000 ft/s beside gas at 2000 ft/s, h = 0.0306 Btu/(ft^2 s R)
  /// over 2 ft. The wall is to have 800 R under gas of 1472 R.
  fn example() -> FilmSlot<f64>
  {
    let mass_flow_per_width = 16.84 / 6.2832;
    FilmSlot
    {
      mass_flow_per_width,
      height: 0.0208,
      temperature: 540.0,
      heat_capacity: 0.24,
      density: mass_flow_per_width / (0.0208 * 1000.0),
      thermal_diffusivity: 0.24e-3,
      gas_velocity: 2000.0,
    }
  }

  #[test]
  fn worked_example_of_hatch_and_papell()
  {
    let slot = example().validated().unwrap();
    assert_close(slot.film_velocity(), 1000.0, 1.0e-13);
    assert_close(slot.effectiveness(0.0306 * 2.0), 0.722, 2.0e-3);
    let wall = slot.adiabatic_wall_temperature(1472.0, 0.0306 * 2.0);
    assert_close(wall, 800.0, 2.0e-3);
  }

  /// The film protects fully until it has taken up 4 percent of its heat
  /// capacity rate, and then ever less.
  #[test]
  fn effectiveness_falls_from_one_to_zero()
  {
    let slot = example();
    let rate = slot.mass_flow_per_width * slot.heat_capacity;
    assert_eq!(slot.effectiveness(0.0), 1.0);
    assert_eq!(slot.effectiveness(0.0399 * rate), 1.0);
    assert_eq!(slot.adiabatic_wall_temperature(1472.0, 0.0), 540.0);
    let mut before = 1.0;
    for step in 1..200
    {
      let now = slot.effectiveness((0.04 + 0.01 * f64::from(step)) * rate);
      assert!(now < before && now > 0.0);
      before = now;
    }
    assert!(before < 1.0e-5);
  }

  /// Both branches of the function of the velocity ratio give one for equal
  /// velocities, and a mismatch mixes more in either direction.
  #[test]
  fn equal_velocities_mix_least()
  {
    let effectiveness = |gas_velocity: f64|
    {
      // The Peclet number contains the gas velocity too; keep it fixed.
      let slot = FilmSlot
      {
        gas_velocity,
        thermal_diffusivity: 0.24e-3 * gas_velocity / 1000.0,
        ..example()
      };
      slot.effectiveness(0.0612)
    };
    let equal = effectiveness(1000.0);
    assert_close(effectiveness(1000.0 * (1.0 + 1.0e-9)), equal, 1.0e-8);
    assert_close(effectiveness(1000.0 * (1.0 - 1.0e-9)), equal, 1.0e-8);
    assert!(effectiveness(1200.0) < equal);
    assert!(effectiveness(800.0) < equal);
    // y^(-1.5 (1/y - 1)) at y = 1/2 is 2^1.5.
    let exponent = effectiveness(500.0).ln() / equal.ln();
    assert_close(exponent, f64::powf(2.0, 1.5), 1.0e-12);
  }

  #[test]
  fn refuses_what_is_not_a_film()
  {
    let refuse = |slot: FilmSlot<f64>, name| refused(slot.validated(), name);
    assert!(refuse(
      FilmSlot { mass_flow_per_width: 0.0, ..example() },
      "film mass flow per width"));
    assert!(refuse(FilmSlot { height: 0.0, ..example() }, "slot height"));
    assert!(refuse(
      FilmSlot { temperature: -1.0, ..example() }, "film temperature"));
    assert!(refuse(
      FilmSlot { heat_capacity: 0.0, ..example() }, "film heat capacity"));
    assert!(refuse(
      FilmSlot { density: f64::NAN, ..example() }, "film density"));
    assert!(refuse(
      FilmSlot { thermal_diffusivity: 0.0, ..example() },
      "film thermal diffusivity"));
    assert!(refuse(
      FilmSlot { gas_velocity: 0.0, ..example() },
      "gas velocity at the slot"));
  }
}
