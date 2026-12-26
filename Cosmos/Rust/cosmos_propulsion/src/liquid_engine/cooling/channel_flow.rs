//! Friction and heat transfer of a coolant in a rough channel (note, sections
//! 8.1 and 8.2).
//!
//! Friction: Churchill's equation as printed in arXiv:1907.11281, Eq. 6. Heat
//! transfer to methane: Denies, MSc thesis, TU Delft (2015), Eqs. 3.13 to 3.15
//! and 3.17 to 3.19. Sutton 9e Eqs. 8-11 (p. 296), 8-24 (p. 318).
//! C++ twin: `Propulsion/LiquidRocketEngine/Cooling/ChannelFlow.h`.

use cosmos_numerical::field::RealField;

use super::{not_negative, positive, CoolingError};
use crate::liquid_engine::propellants::{
  FluidState, Phase, Propellant, PropellantError, TransportProperties};

/// The heat transfer correlations are for turbulent flow only.
pub const LOWEST_TURBULENT_REYNOLDS_NUMBER: f64 = 1.0e4;

/// Rocketdyne's upper limit of the gain from curvature, NASA CR-159790 p. 32.
pub const LARGEST_CURVATURE_FACTOR: f64 = 1.4;

/// Below this difference between wall and bulk, relative to the bulk
/// temperature, the mean heat capacity is that of the bulk. Chosen: the
/// difference of two enthalpies has lost ten digits there.
const SMALLEST_TEMPERATURE_DIFFERENCE: f64 = 1.0e-6;

/// Nusselt number of fully developed turbulent flow, with bulk properties
/// unless said otherwise. Entrance effects are left out, which is hot by a few
/// percent near the inlet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CoolantCorrelation<T: RealField>
{
  /// 0.023 Re^0.8 Pr^0.4. For methane far above its critical point.
  DittusBoelter,
  /// Times (T_b / T_w)^0.57. For methane above the critical pressure and below
  /// the critical temperature.
  Taylor,
  /// 0.0069 Re^0.9 Pr^0.66 (rho_w / rho_b)^0.43 with the mean heat capacity
  /// between bulk and wall. For methane whose wall is above the critical
  /// temperature and whose bulk is below it.
  Bishop,
  /// A coefficient from elsewhere, W/(m^2 K). Roughness does not change it.
  Prescribed(T),
}

/// Darcy's friction factor f, with dp/ds = f rho u^2 / (2 D), from laminar to
/// fully rough flow. `relative_roughness` is sand roughness over hydraulic
/// diameter.
pub fn churchill_friction_factor<T: RealField>(
  reynolds_number: T,
  relative_roughness: T) -> T
{
  let one = T::one();
  let eight = T::from_f64(8.0);
  let sixteen = T::from_f64(16.0);
  let inner = (T::from_f64(7.0) / reynolds_number).power(T::from_f64(0.9))
    + T::from_f64(0.27) * relative_roughness;
  let turbulent = (T::from_f64(2.457) * (one / inner).natural_logarithm())
    .absolute_value().power(sixteen);
  let transition = (T::from_f64(37530.0) / reynolds_number).power(sixteen);
  eight * ((eight / reynolds_number).power(T::from_f64(12.0))
    + (turbulent + transition).power(T::from_f64(-1.5)))
    .power(one / T::from_f64(12.0))
}

/// Gain of heat transfer by roughness from the ratio of friction factors, rough
/// over smooth. It is less than that ratio, because roughness does not thin the
/// viscous sublayer.
pub fn roughness_factor<T: RealField>(
  friction_ratio: T,
  reynolds_number: T,
  prandtl_number: T) -> T
{
  let one = T::one();
  let sublayer = T::from_f64(1.5)
    * prandtl_number.power(-one / T::from_f64(6.0))
    * reynolds_number.power(T::from_f64(-0.125));
  friction_ratio * (one + sublayer * (prandtl_number - one))
    / (one + sublayer * (prandtl_number * friction_ratio - one))
}

/// Gain of heat transfer on the outer wall of a bend, [Re (D / 2 R)^2]^(1/20)
/// between one and `LARGEST_CURVATURE_FACTOR`. Hydraulic diameter and radius of
/// the bend in m.
pub fn curvature_factor<T: RealField>(
  reynolds_number: T,
  hydraulic_diameter: T,
  bend_radius: T) -> T
{
  let slenderness = hydraulic_diameter / (T::from_f64(2.0) * bend_radius);
  (reynolds_number * slenderness * slenderness).power(T::from_f64(0.05))
    .minimum(T::from_f64(LARGEST_CURVATURE_FACTOR))
    .maximum(T::one())
}

/// The coolant in one section of a channel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChannelFlow<T: RealField>
{
  /// Mean over the section.
  pub bulk: FluidState<T>,
  /// Of the bulk.
  pub transport: TransportProperties<T>,
  /// G, kg/(m^2 s).
  pub mass_flux: T,
  /// Four sections over the wetted perimeter, m.
  pub hydraulic_diameter: T,
  /// Of the bulk.
  pub reynolds_number: T,
  /// Of the bulk.
  pub prandtl_number: T,
  /// Darcy's, of the rough channel.
  pub friction_factor: T,
  /// Gain of heat transfer by roughness.
  pub roughness_factor: T,
}

impl<T: RealField> ChannelFlow<T>
{
  /// Mass flux in kg/(m^2 s), hydraulic diameter and sand roughness in m.
  /// Refused if the flow is not turbulent.
  pub fn new<P: Propellant<T>>(
    coolant: &P,
    bulk: FluidState<T>,
    mass_flux: T,
    hydraulic_diameter: T,
    roughness: T) -> Result<Self, CoolingError<T>>
  {
    positive("coolant mass flux", mass_flux)?;
    positive("hydraulic diameter", hydraulic_diameter)?;
    not_negative("roughness", roughness)?;
    let transport = coolant.transport_properties(&bulk);
    let reynolds_number =
      mass_flux * hydraulic_diameter / transport.dynamic_viscosity;
    if !(reynolds_number >= T::from_f64(LOWEST_TURBULENT_REYNOLDS_NUMBER))
    {
      return Err(CoolingError::CoolantNotTurbulent { reynolds_number });
    }
    let prandtl_number =
      transport.prandtl_number(bulk.isobaric_heat_capacity);
    let friction_factor = churchill_friction_factor(
      reynolds_number, roughness / hydraulic_diameter);
    let smooth = churchill_friction_factor(reynolds_number, T::zero());
    Ok(Self
    {
      bulk,
      transport,
      mass_flux,
      hydraulic_diameter,
      reynolds_number,
      prandtl_number,
      friction_factor,
      roughness_factor: roughness_factor(
        friction_factor / smooth, reynolds_number, prandtl_number),
    })
  }

  /// G / rho, m/s.
  pub fn velocity(&self) -> T
  {
    self.mass_flux / self.bulk.density
  }

  /// f G^2 / (2 rho D), the pressure gradient of friction, Pa/m.
  pub fn friction_gradient(&self) -> T
  {
    self.friction_factor * self.mass_flux * self.velocity()
      / (T::from_f64(2.0) * self.hydraulic_diameter)
  }

  /// h_c, W/(m^2 K), at a wall temperature in K, for a straight channel.
  ///
  /// `Bishop` needs the density and the enthalpy of the coolant at the wall. A
  /// wall hotter than the data of the coolant counts as having their highest
  /// temperature, which only a search for the solution may use.
  pub fn coefficient<P: Propellant<T>>(
    &self,
    coolant: &P,
    correlation: CoolantCorrelation<T>,
    wall_temperature: T) -> Result<T, CoolingError<T>>
  {
    let power = |base: T, exponent: f64| base.power(T::from_f64(exponent));
    let pipe_flow = || T::from_f64(0.023) * power(self.reynolds_number, 0.8)
      * power(self.prandtl_number, 0.4);
    let nusselt_number = match correlation
    {
      CoolantCorrelation::Prescribed(coefficient) => return Ok(coefficient),
      CoolantCorrelation::DittusBoelter => pipe_flow(),
      CoolantCorrelation::Taylor => pipe_flow()
        * power(self.bulk.temperature / wall_temperature, 0.57),
      CoolantCorrelation::Bishop =>
      {
        let wall =
          state_at_wall(coolant, wall_temperature, self.bulk.pressure)?;
        let difference = wall.temperature - self.bulk.temperature;
        let smallest = T::from_f64(SMALLEST_TEMPERATURE_DIFFERENCE)
          * self.bulk.temperature;
        let mean_heat_capacity = if difference.absolute_value() <= smallest
        {
          self.bulk.isobaric_heat_capacity
        }
        else
        {
          (wall.specific_enthalpy - self.bulk.specific_enthalpy) / difference
        };
        T::from_f64(0.0069) * power(self.reynolds_number, 0.9)
          * power(self.transport.prandtl_number(mean_heat_capacity), 0.66)
          * power(wall.density / self.bulk.density, 0.43)
      }
    };
    Ok(nusselt_number * self.roughness_factor
      * self.transport.thermal_conductivity / self.hydraulic_diameter)
  }
}

/// The coolant at the pressure of the bulk and the temperature of the wall, or
/// at the highest temperature of its data if the wall is hotter.
fn state_at_wall<T: RealField, P: Propellant<T>>(
  coolant: &P,
  wall_temperature: T,
  pressure: T) -> Result<FluidState<T>, PropellantError<T>>
{
  match coolant.state(wall_temperature, pressure)
  {
    Err(PropellantError::TemperatureOutOfRange { highest, .. })
      if wall_temperature > highest => coolant.state(highest, pressure),
    other => other,
  }
}

/// Whether liquid coolant touches a wall, temperature in K, that is hotter
/// than its boiling point. The correlations are not made for that. Beyond the
/// last vapor pressure that the propellant knows, for most fluids just below
/// the critical one, that value counts.
pub fn wall_may_boil<T: RealField, P: Propellant<T>>(
  coolant: &P,
  bulk: &FluidState<T>,
  wall_temperature: T) -> bool
{
  let vapor_pressure = match coolant.vapor_pressure(wall_temperature)
  {
    Err(PropellantError::TemperatureOutOfRange { highest, .. })
      if wall_temperature > highest => coolant.vapor_pressure(highest),
    other => other,
  };
  bulk.phase == Phase::Liquid
    && matches!(vapor_pressure, Ok(value) if value > bulk.pressure)
}

#[cfg(test)]
mod tests
{
  use super::super::test_support::{assert_close, refused, ConstantLiquid};
  use super::*;
  use crate::liquid_engine::propellants::substances::methane;

  /// Colebrook's implicit equation, solved by repetition.
  fn colebrook(reynolds_number: f64, relative_roughness: f64) -> f64
  {
    let mut inverse_root = 7.0;
    for _ in 0..60
    {
      inverse_root = -2.0 * f64::log10(
        relative_roughness / 3.7 + 2.51 * inverse_root / reynolds_number);
    }
    1.0 / (inverse_root * inverse_root)
  }

  #[test]
  fn friction_is_poiseuilles_and_colebrooks()
  {
    for reynolds_number in [10.0, 500.0, 1500.0]
    {
      assert_close(
        churchill_friction_factor(reynolds_number, 0.0),
        64.0 / reynolds_number, 1.0e-3);
    }
    for relative_roughness in [0.0, 1.0e-4, 1.0e-3, 1.0e-2, 5.0e-2]
    {
      for reynolds_number in [1.0e4, 1.0e5, 1.0e6, 1.0e7]
      {
        assert_close(
          churchill_friction_factor(reynolds_number, relative_roughness),
          colebrook(reynolds_number, relative_roughness), 0.035);
      }
    }
  }

  /// Between laminar and turbulent flow, where both limits are wrong, by hand
  /// from the equation in 30 digits.
  #[test]
  fn friction_in_the_transition()
  {
    assert_close(
      churchill_friction_factor(2300.0, 0.0), 0.030_840_098_400_410_9, 1.0e-12);
    assert_close(
      churchill_friction_factor(3000.0, 0.0), 0.042_974_656_317_745_8, 1.0e-12);
  }

  /// The sublayer of a fluid with Pr = 1 carries (1 + c (xi - 1)) / xi of the
  /// friction ratio; a smooth channel gains nothing.
  #[test]
  fn roughness_gains_less_heat_than_friction()
  {
    assert_eq!(roughness_factor(1.0, 1.0e6, 2.0), 1.0);
    let c = 1.5 * f64::powf(1.0e6, -0.125);
    assert_close(
      roughness_factor(2.0, 1.0e6, 1.0), 2.0 / (1.0 + c), 1.0e-14);
    let mut before = 1.0;
    for ratio in [1.2, 1.6, 2.4, 4.0]
    {
      let gain = roughness_factor(ratio, 1.0e6, 1.4);
      assert!(gain > before && gain < ratio);
      before = gain;
    }
  }

  #[test]
  fn curvature_is_bounded()
  {
    // Re (D / 2R)^2 = 1e6 (0.01)^2 = 100.
    assert_close(
      curvature_factor(1.0e6, 2.0e-3, 0.1), f64::powf(100.0, 0.05), 1.0e-13);
    assert_eq!(curvature_factor(1.0e4, 1.0e-3, 10.0), 1.0);
    assert_eq!(curvature_factor(1.0e9, 1.0e-2, 0.01), 1.4);
  }

  #[test]
  fn constant_liquid_by_hand()
  {
    let liquid = ConstantLiquid {
      density: 800.0, heat_capacity: 2000.0, dynamic_viscosity: 1.0e-3,
      thermal_conductivity: 1.0 };
    let bulk = liquid.state(300.0, 1.0e7).unwrap();
    // Re = 2.4e4 kg/(m^2 s) * 2 mm / 1e-3 Pa s = 4.8e4, Pr = 2.
    let flow = ChannelFlow::new(&liquid, bulk, 2.4e4, 2.0e-3, 0.0).unwrap();
    assert_close(flow.reynolds_number, 4.8e4, 1.0e-14);
    assert_close(flow.prandtl_number, 2.0, 1.0e-14);
    assert_close(flow.velocity(), 30.0, 1.0e-14);
    // f rho u^2 / (2 D) = f 1.8e8 Pa/m.
    assert_close(
      flow.friction_gradient(), flow.friction_factor * 1.8e8, 1.0e-14);
    let coefficient = |correlation, wall: f64|
      flow.coefficient(&liquid, correlation, wall).unwrap();
    // Nu = 0.023 * 48000^0.8 * 2^0.4 = 0.023 * 5559.0 * 1.319508.
    let base = 0.023 * 5559.0 * 1.319508 / 2.0e-3;
    assert_close(
      coefficient(CoolantCorrelation::DittusBoelter, 500.0), base, 1.0e-4);
    assert_close(
      coefficient(CoolantCorrelation::Taylor, 600.0),
      base * f64::powf(0.5, 0.57), 1.0e-4);
    // Constant properties: the averaged heat capacity is that of the bulk.
    // Nu = 0.0069 * 48000^0.9 * 2^0.66 = 0.0069 * 16334.9 * 1.580083.
    for wall in [300.0, 300.0 + 1.0e-7, 301.0, 700.0]
    {
      assert_close(
        coefficient(CoolantCorrelation::Bishop, wall),
        0.0069 * 16334.9 * 1.580083 / 2.0e-3, 1.0e-4);
    }
    assert_eq!(coefficient(CoolantCorrelation::Prescribed(5.0), 500.0), 5.0);
    // Roughness helps the correlations and not the prescribed number.
    let rough = ChannelFlow::new(&liquid, bulk, 2.4e4, 2.0e-3, 2.0e-5).unwrap();
    assert!(rough.roughness_factor > 1.2);
    assert_close(
      rough.coefficient(&liquid, CoolantCorrelation::DittusBoelter, 500.0)
        .unwrap(),
      coefficient(CoolantCorrelation::DittusBoelter, 500.0)
        * rough.roughness_factor, 1.0e-14);
    assert_eq!(
      rough.coefficient(&liquid, CoolantCorrelation::Prescribed(5.0), 500.0),
      Ok(5.0));
  }

  /// Methane at 150 K under 500 bar and a wall at 600 K: the averaged heat
  /// capacity is the step of enthalpy over that of temperature.
  #[test]
  fn bishop_uses_the_mean_heat_capacity()
  {
    let methane = methane::<f64>().unwrap();
    let bulk = methane.state(150.0, 5.0e7).unwrap();
    let wall = methane.state(600.0, 5.0e7).unwrap();
    let flow = ChannelFlow::new(&methane, bulk, 5.0e4, 2.0e-3, 0.0).unwrap();
    let mean = (wall.specific_enthalpy - bulk.specific_enthalpy) / 450.0;
    let expected = 0.0069 * flow.reynolds_number.powf(0.9)
      * (flow.prandtl_number * mean / bulk.isobaric_heat_capacity).powf(0.66)
      * (wall.density / bulk.density).powf(0.43)
      * flow.transport.thermal_conductivity / 2.0e-3;
    let found =
      flow.coefficient(&methane, CoolantCorrelation::Bishop, 600.0).unwrap();
    assert_close(found, expected, 1.0e-12);
    // Beyond the data at 1000 K the search sees the state at 1000 K.
    let last =
      flow.coefficient(&methane, CoolantCorrelation::Bishop, 1000.0).unwrap();
    assert_eq!(
      flow.coefficient(&methane, CoolantCorrelation::Bishop, 3000.0),
      Ok(last));
  }

  /// Methane of 120 K at 30 bar boils at 172 K; at 60 bar, above the critical
  /// pressure of 46 bar, it never does.
  #[test]
  fn boiling_is_reported_below_the_critical_pressure_only()
  {
    let methane = methane::<f64>().unwrap();
    let cold = methane.state(120.0, 3.0e6).unwrap();
    for (wall, boils) in
      [(165.0, false), (180.0, true), (400.0, true), (2000.0, true)]
    {
      assert_eq!(wall_may_boil(&methane, &cold, wall), boils, "{wall}");
    }
    let dense = methane.state(120.0, 6.0e6).unwrap();
    assert!(!wall_may_boil(&methane, &dense, 180.0));
    assert!(!wall_may_boil(&methane, &dense, 600.0));
    let gas = methane.state(300.0, 3.0e6).unwrap();
    assert!(!wall_may_boil(&methane, &gas, 600.0));
  }

  #[test]
  fn refuses_what_is_not_a_turbulent_channel()
  {
    let liquid = ConstantLiquid {
      density: 800.0, heat_capacity: 2000.0, dynamic_viscosity: 1.0e-3,
      thermal_conductivity: 1.0 };
    let bulk = liquid.state(300.0, 1.0e7).unwrap();
    let flow = |mass_flux: f64, diameter: f64, roughness: f64|
      ChannelFlow::new(&liquid, bulk, mass_flux, diameter, roughness);
    assert!(refused(flow(0.0, 1.0e-3, 0.0), "coolant mass flux"));
    assert!(refused(flow(1.0e4, -1.0e-3, 0.0), "hydraulic diameter"));
    assert!(refused(flow(1.0e4, 1.0e-3, -1.0e-6), "roughness"));
    assert!(flow(1.0e4, 1.0e-3, 0.0).is_ok());
    assert_eq!(
      flow(9.0e3, 1.0e-3, 0.0),
      Err(CoolingError::CoolantNotTurbulent {
        reynolds_number: 9.0e3 * 1.0e-3 / 1.0e-3 }));
  }
}
