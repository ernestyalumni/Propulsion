//! Injector orifices for a liquid or a gas: the flow through a hole, the
//! manifold pressure a flow needs, the speed of the jet, the stiffness of the
//! injector, and the number and size of the holes (note, §5).
//!
//! Liquid: Sutton 9e Eqs. 8-2 (p. 280) and 8-5 (p. 282); loss coefficient:
//! Humble Eqs. 5.45-5.47 (p. 232). Gas: the isentropic restriction of
//! `solid_rocket_motor::compressible_flow`, inverted in closed form.
//! C++ twin: `Propulsion/LiquidRocketEngine/ThrustChamber/Orifice.h`.

use cosmos_numerical::field::RealField;

use super::{positive, ThrustChamberError};
use crate::solid_rocket_motor::combustion_products::{
  critical_pressure_ratio, flow_function, CombustionProducts,
};
use crate::solid_rocket_motor::compressible_flow::forward_restriction_mass_flow;

/// The most holes one propellant may have. An estimate whose only purpose is
/// to catch a diameter in the wrong unit: the F-1 injector had about 700
/// doublets per propellant (NASA SP-8089, Table I), three decades below this.
pub const MAXIMUM_ORIFICE_COUNT: usize = 1_000_000;

/// K = 1 / C_d^2, the loss coefficient of Humble Eq. 5.45, referred to the
/// speed in the hole.
pub fn loss_coefficient<T: RealField>(discharge_coefficient: T) -> T
{
  T::one() / (discharge_coefficient * discharge_coefficient)
}

/// C_d = 1 / sqrt(K).
pub fn discharge_coefficient_from_loss<T: RealField>(loss_coefficient: T) -> T
{
  T::one() / loss_coefficient.square_root()
}

/// s = (p_manifold - p_face) / p_face, from the pressure drop and the pressure
/// at the injector face, both in Pa.
pub fn stiffness_ratio<T: RealField>(pressure_drop: T, face_pressure: T) -> T
{
  pressure_drop / face_pressure
}

/// A liquid of constant density that does not cavitate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IncompressibleLiquid<T: RealField>
{
  density: T,
}

impl<T: RealField> IncompressibleLiquid<T>
{
  /// Density in kg/m^3, at the injector.
  pub fn new(density: T) -> Result<Self, ThrustChamberError>
  {
    let density = positive(density, ThrustChamberError::NonPositiveDensity)?;
    Ok(Self { density })
  }

  /// kg/m^3.
  pub fn density(&self) -> T { self.density }
}

/// What a manifold holds at rest: a liquid, or a perfect gas whose stagnation
/// temperature is the manifold temperature (a turbine exhaust, or gasified
/// propellant).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InjectedFluid<T: RealField>
{
  /// A liquid of constant density.
  Liquid(IncompressibleLiquid<T>),
  /// A perfect gas at rest at its stagnation temperature.
  Gas(CombustionProducts<T>),
}

impl<T: RealField> InjectedFluid<T>
{
  /// Mass flow per unit hole area, kg/(m^2 s), from the manifold to the face.
  /// Zero without a forward pressure difference: reverse flow is not modeled.
  /// A NaN pressure gives a NaN.
  pub fn mass_flux(
    &self,
    discharge_coefficient: T,
    manifold_pressure: T,
    face_pressure: T) -> T
  {
    let drop = manifold_pressure - face_pressure;
    if !(drop > T::zero())
    {
      // `maximum` returns `self` if that is a NaN.
      return drop.maximum(T::zero());
    }
    match self
    {
      Self::Liquid(liquid) => discharge_coefficient
        * (T::from_f64(2.0) * liquid.density * drop).square_root(),
      Self::Gas(gas) => forward_restriction_mass_flow(
        gas,
        discharge_coefficient,
        manifold_pressure,
        gas.stagnation_temperature(),
        face_pressure,
      ),
    }
  }

  /// The manifold pressure, Pa, that drives `mass_flux` >= 0, kg/(m^2 s),
  /// against `face_pressure`: the inverse of [`InjectedFluid::mass_flux`].
  pub fn manifold_pressure(
    &self,
    discharge_coefficient: T,
    mass_flux: T,
    face_pressure: T) -> T
  {
    let one = T::one();
    let two = T::from_f64(2.0);
    let ideal_flux = mass_flux / discharge_coefficient;
    match self
    {
      Self::Liquid(liquid) =>
      {
        face_pressure + ideal_flux * ideal_flux / (two * liquid.density)
      }
      Self::Gas(gas) =>
      {
        let gamma = gas.heat_capacity_ratio();
        let thermal =
          gas.specific_gas_constant() * gas.stagnation_temperature();
        let choked_pressure =
          ideal_flux * thermal.square_root() / flow_function(gamma);
        if face_pressure <= choked_pressure * critical_pressure_ratio(gamma)
        {
          return choked_pressure;
        }
        let relative_flux = ideal_flux / face_pressure;
        let excess = (gamma - one) / (two * gamma)
          * thermal * relative_flux * relative_flux;
        let temperature_ratio =
          (one + (one + T::from_f64(4.0) * excess).square_root()) / two;
        face_pressure * temperature_ratio.power(gamma / (gamma - one))
      }
    }
  }

  /// Speed of a jet that fills its hole at the face pressure, m/s. For a gas it
  /// follows from continuity and the adiabatic energy equation, so it holds
  /// with friction; a choked hole is refused.
  pub fn jet_velocity(
    &self,
    discharge_coefficient: T,
    manifold_pressure: T,
    face_pressure: T) -> Result<T, ThrustChamberError>
  {
    let mass_flux =
      self.mass_flux(discharge_coefficient, manifold_pressure, face_pressure);
    match self
    {
      Self::Liquid(liquid) => Ok(mass_flux / liquid.density),
      Self::Gas(gas) =>
      {
        let gamma = gas.heat_capacity_ratio();
        // Also refuses a NaN.
        if !(face_pressure > manifold_pressure * critical_pressure_ratio(gamma))
        {
          return Err(ThrustChamberError::ChokedOrifice);
        }
        let one = T::one();
        let two = T::from_f64(2.0);
        let thermal =
          gas.specific_gas_constant() * gas.stagnation_temperature();
        let kinetic =
          two * (gamma - one) / gamma * thermal * mass_flux * mass_flux;
        Ok(
          two * mass_flux * thermal
            / (face_pressure
              + (face_pressure * face_pressure + kinetic).square_root()),
        )
      }
    }
  }

  /// d ln(mass flow) / d ln(face pressure) at a fixed manifold pressure, for an
  /// injector of the given stiffness ratio: -1 / (2 s) for a liquid, less in
  /// magnitude for a gas, zero when choked.
  pub fn flow_sensitivity(&self, stiffness_ratio: T) -> T
  {
    let one = T::one();
    let two = T::from_f64(2.0);
    match self
    {
      Self::Liquid(_) => -one / (two * stiffness_ratio),
      Self::Gas(gas) =>
      {
        let gamma = gas.heat_capacity_ratio();
        let choked = (gamma + one) / two;
        let temperature_ratio =
          (one + stiffness_ratio).power((gamma - one) / gamma);
        if temperature_ratio >= choked
        {
          return T::zero();
        }
        -(choked - temperature_ratio) / (gamma * (temperature_ratio - one))
      }
    }
  }
}

/// The kind of hole to drill and how the holes are grouped.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrificePattern<T: RealField>
{
  discharge_coefficient: T,
  target_diameter: T,
  orifices_per_element: usize,
}

impl<T: RealField> OrificePattern<T>
{
  /// Discharge coefficient in (0, 1] (measured, or Sutton Table 8-2, p. 279),
  /// the diameter wanted in m, and the holes of one propellant per element: 1
  /// for a showerhead, 2 for a like doublet.
  pub fn new(
    discharge_coefficient: T,
    target_diameter: T,
    orifices_per_element: usize) -> Result<Self, ThrustChamberError>
  {
    validate_discharge_coefficient(discharge_coefficient)?;
    positive(target_diameter, ThrustChamberError::NonPositiveLength)?;
    if orifices_per_element == 0 || orifices_per_element > MAXIMUM_ORIFICE_COUNT
    {
      return Err(ThrustChamberError::OrificeCountOutOfRange);
    }
    Ok(Self { discharge_coefficient, target_diameter, orifices_per_element })
  }

  /// In (0, 1].
  pub fn discharge_coefficient(&self) -> T { self.discharge_coefficient }
  /// The diameter wanted, m.
  pub fn target_diameter(&self) -> T { self.target_diameter }
  /// Holes of this propellant in one element.
  pub fn orifices_per_element(&self) -> usize { self.orifices_per_element }
}

/// Equal round holes in parallel between one manifold and the face.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrificeGroup<T: RealField>
{
  count: usize,
  diameter: T,
  discharge_coefficient: T,
}

impl<T: RealField> OrificeGroup<T>
{
  /// Number of holes, their diameter in m, and discharge coefficient.
  pub fn new(
    count: usize,
    diameter: T,
    discharge_coefficient: T) -> Result<Self, ThrustChamberError>
  {
    if count == 0 || count > MAXIMUM_ORIFICE_COUNT
    {
      return Err(ThrustChamberError::OrificeCountOutOfRange);
    }
    positive(diameter, ThrustChamberError::NonPositiveLength)?;
    validate_discharge_coefficient(discharge_coefficient)?;
    Ok(Self { count, diameter, discharge_coefficient })
  }

  /// The whole number of elements whose holes come closest to the wanted
  /// diameter, with the diameter then adjusted so that the holes add up to
  /// `total_area`, m^2.
  pub fn for_area(
    total_area: T,
    pattern: &OrificePattern<T>) -> Result<Self, ThrustChamberError>
  {
    positive(total_area, ThrustChamberError::NonPositiveArea)?;
    let four = T::from_f64(4.0);
    let per_element = T::from_f64(pattern.orifices_per_element as f64);
    let element_area = per_element * T::pi()
      * pattern.target_diameter * pattern.target_diameter / four;
    let elements = (total_area / element_area + T::from_f64(0.5)).floor();
    let holes = elements * per_element;
    if !(elements >= T::one()
      && holes <= T::from_f64(MAXIMUM_ORIFICE_COUNT as f64))
    {
      return Err(ThrustChamberError::OrificeCountOutOfRange);
    }
    Self::new(
      holes.to_f64() as usize,
      (four * total_area / (T::pi() * holes)).square_root(),
      pattern.discharge_coefficient,
    )
  }

  /// Number of holes, not of elements.
  pub fn count(&self) -> usize { self.count }
  /// Of each hole, m.
  pub fn diameter(&self) -> T { self.diameter }
  /// In (0, 1].
  pub fn discharge_coefficient(&self) -> T { self.discharge_coefficient }

  /// Geometric area of all holes, m^2.
  pub fn total_area(&self) -> T
  {
    T::from_f64(self.count as f64) * T::pi() * self.diameter * self.diameter
      / T::from_f64(4.0)
  }

  /// Mass flow of `fluid`, kg/s, from the manifold to the face.
  pub fn mass_flow(
    &self,
    fluid: &InjectedFluid<T>,
    manifold_pressure: T,
    face_pressure: T) -> T
  {
    self.total_area() * fluid.mass_flux(
      self.discharge_coefficient, manifold_pressure, face_pressure)
  }

  /// Manifold pressure, Pa, that passes `mass_flow`, kg/s.
  pub fn manifold_pressure(
    &self,
    fluid: &InjectedFluid<T>,
    mass_flow: T,
    face_pressure: T) -> T
  {
    fluid.manifold_pressure(
      self.discharge_coefficient,
      mass_flow / self.total_area(),
      face_pressure,
    )
  }
}

/// 0 < C_d <= 1: a hole cannot pass more than the loss-free flow through its
/// own area (K >= 1).
fn validate_discharge_coefficient<T: RealField>(
  discharge_coefficient: T) -> Result<(), ThrustChamberError>
{
  if discharge_coefficient > T::zero() && discharge_coefficient <= T::one()
  {
    Ok(())
  }
  else
  {
    Err(ThrustChamberError::DischargeCoefficientOutOfRange)
  }
}

#[cfg(test)]
mod tests
{
  use super::super::test_support::assert_close;
  use super::*;

  fn liquid(density: f64) -> InjectedFluid<f64>
  {
    InjectedFluid::Liquid(IncompressibleLiquid::new(density).unwrap())
  }

  fn gas(temperature: f64, molar_mass: f64, gamma: f64) -> InjectedFluid<f64>
  {
    let products =
      CombustionProducts::with_si_gas_constant(temperature, molar_mass, gamma);
    InjectedFluid::Gas(products.unwrap())
  }

  /// Liquid methane, an oxygen-rich and a fuel-rich turbine exhaust, in round
  /// numbers.
  fn fluids() -> [InjectedFluid<f64>; 3]
  {
    [liquid(424.0), gas(750.0, 0.032, 1.33), gas(850.0, 0.018, 1.2)]
  }

  /// Mechanical energy: the drop is K times the dynamic pressure of a jet that
  /// fills the hole, and 1 - 1/K of it is dissipated.
  #[test]
  fn liquid_drop_is_the_loss_coefficient_times_the_dynamic_pressure()
  {
    for coefficient in [0.61, 0.767, 0.88, 1.0]
    {
      for drop in [1.0, 9.65e5, 4.0e7]
      {
        let oxygen = liquid(1141.0);
        let manifold = 5.0e6 + drop;
        let speed = oxygen.jet_velocity(coefficient, manifold, 5.0e6).unwrap();
        let dynamic = 0.5 * 1141.0 * speed * speed;
        // 5e6 + drop - 5e6 carries the rounding of the pressures, 1e-9 Pa.
        let error = loss_coefficient(coefficient) * dynamic - drop;
        assert!(error.abs() < 1.0e-13 * drop + 1.0e-8);
        assert_close(
          oxygen.mass_flux(coefficient, manifold, 5.0e6),
          1141.0 * speed,
          1.0e-15,
        );
      }
    }
    assert_close(
      discharge_coefficient_from_loss(1.7), 0.766_964_988_847, 1.0e-12);
    assert_close(
      discharge_coefficient_from_loss(loss_coefficient(0.61)), 0.61, 1.0e-15);
  }

  #[test]
  fn manifold_pressure_inverts_the_flow_on_both_sides_of_choking()
  {
    let face = 3.0e7;
    for fluid in fluids()
    {
      for coefficient in [0.6, 0.85, 1.0]
      {
        for ratio in [1.0001, 1.02, 1.2, 1.7, 1.75, 1.85, 1.95, 3.0, 10.0]
        {
          let flux = fluid.mass_flux(coefficient, face * ratio, face);
          let manifold = fluid.manifold_pressure(coefficient, flux, face);
          assert_close(manifold, face * ratio, 1.0e-12);
        }
        assert_eq!(fluid.manifold_pressure(coefficient, 0.0, face), face);
      }
    }
  }

  /// A gas into vacuum is choked: p_m = g sqrt(R T) / (C_d Gamma).
  #[test]
  fn a_gas_injected_into_vacuum_is_choked()
  {
    let methane = gas(300.0, 0.01604, 1.3);
    let flux = methane.mass_flux(0.8, 2.0e6, 0.0);
    assert_close(methane.manifold_pressure(0.8, flux, 0.0), 2.0e6, 1.0e-14);
    assert_eq!(methane.manifold_pressure(0.8, 0.0, 0.0), 0.0);
    assert_eq!(
      methane.jet_velocity(0.8, 2.0e6, 0.0),
      Err(ThrustChamberError::ChokedOrifice)
    );
  }

  /// Weak expansion: gas flow / liquid flow = 1 - 3 delta / (4 gamma), with a
  /// remainder of second order in delta = drop / manifold pressure.
  #[test]
  fn a_gas_flows_like_a_liquid_when_the_drop_is_small()
  {
    let (temperature, gamma, manifold) = (850.0, 1.2, 3.0e7);
    let turbine_exhaust = gas(temperature, 0.018, gamma);
    let density = manifold * 0.018 / (8.314462618 * temperature);
    let remainder = |delta: f64|
    {
      let face = manifold * (1.0 - delta);
      let ratio = turbine_exhaust.mass_flux(0.85, manifold, face)
        / liquid(density).mass_flux(0.85, manifold, face);
      ratio - (1.0 - 3.0 * delta / (4.0 * gamma))
    };
    let (coarse, fine) = (remainder(0.04), remainder(0.02));
    assert!(coarse.abs() < 0.04 * 0.04);
    let order = (coarse / fine).log2();
    assert!((order - 2.0).abs() < 0.05, "observed order {order}");
  }

  /// The jet leaves at the face pressure, so its state follows from the speed
  /// alone; it must carry the flux and the manifold's enthalpy.
  #[test]
  fn a_gas_jet_conserves_mass_and_energy()
  {
    let (temperature, molar_mass, gamma) = (750.0_f64, 0.032, 1.33);
    let gas_constant = 8.314462618 / molar_mass;
    let heat = gamma * gas_constant / (gamma - 1.0);
    let exhaust = gas(temperature, molar_mass, gamma);
    let face = 3.0e7;
    for coefficient in [0.5, 0.85, 1.0]
    {
      for ratio in [1.001, 1.05, 1.15, 1.5, 1.8]
      {
        let manifold = face * ratio;
        let speed = exhaust.jet_velocity(coefficient, manifold, face).unwrap();
        let jet_temperature = temperature - speed * speed / (2.0 * heat);
        let flux = face / (gas_constant * jet_temperature) * speed;
        assert_close(
          flux, exhaust.mass_flux(coefficient, manifold, face), 1.0e-11);
        let isentropic = (2.0 * heat * temperature
          * (1.0 - (1.0 / ratio).powf((gamma - 1.0) / gamma))).sqrt();
        if coefficient == 1.0
        {
          assert_close(speed, isentropic, 1.0e-11);
        }
        else
        {
          assert!(speed < isentropic);
        }
      }
    }
  }

  /// At a fixed pressure ratio the speed does not depend on the pressure, and a
  /// liquid jet's grows with its square root. The face-pressure balance of the
  /// design relies on both.
  #[test]
  fn jet_speeds_scale_with_the_face_pressure_as_the_design_assumes()
  {
    let exhaust = gas(850.0, 0.018, 1.2);
    let methane = liquid(424.0);
    for scale in [0.2, 3.0]
    {
      let speed = |fluid: &InjectedFluid<f64>, face: f64|
        fluid.jet_velocity(0.8, 1.2 * face, face).unwrap();
      assert_close(
        speed(&exhaust, 3.0e7 * scale), speed(&exhaust, 3.0e7), 1.0e-13);
      assert_close(
        speed(&methane, 3.0e7 * scale),
        speed(&methane, 3.0e7) * scale.sqrt(),
        1.0e-13,
      );
    }
  }

  #[test]
  fn sensitivity_is_the_logarithmic_derivative_of_the_flow()
  {
    let face = 3.0e7_f64;
    for fluid in fluids()
    {
      for stiffness in [0.05, 0.15, 0.2, 0.6]
      {
        let manifold = face * (1.0 + stiffness);
        let step = 1.0e-5 * stiffness;
        let logarithm = |shift: f64|
          fluid.mass_flux(0.8, manifold, face * shift.exp()).ln();
        let difference = (logarithm(step) - logarithm(-step)) / (2.0 * step);
        assert_close(fluid.flow_sensitivity(stiffness), difference, 1.0e-7);
      }
    }
    assert_eq!(gas(750.0, 0.032, 1.33).flow_sensitivity(1.0), 0.0);
    // The gas tends to the liquid for a soft injector.
    let soft = gas(850.0, 0.018, 1.2).flow_sensitivity(1.0e-6);
    assert_close(soft, -5.0e5, 2.0e-6);
  }

  /// Throttling with fixed holes and a face pressure that follows the flow: a
  /// liquid injector loses stiffness in proportion, a gas injector keeps it.
  #[test]
  fn throttling_softens_a_liquid_injector_but_not_a_gas_injector()
  {
    let (full_flow, full_pressure) = (400.0, 3.0e7);
    let stiffness_at = |fluid: &InjectedFluid<f64>, throttle: f64|
    {
      let holes = OrificeGroup::new(260, 8.0e-3, 0.85).unwrap();
      let face = full_pressure * throttle;
      let manifold = holes.manifold_pressure(fluid, full_flow * throttle, face);
      stiffness_ratio(manifold - face, face)
    };
    let oxygen = liquid(1141.0);
    let exhaust = gas(750.0, 0.032, 1.33);
    assert_close(
      stiffness_at(&oxygen, 0.5), 0.5 * stiffness_at(&oxygen, 1.0), 1.0e-12);
    assert_close(
      stiffness_at(&exhaust, 0.5), stiffness_at(&exhaust, 1.0), 1.0e-12);
  }

  #[test]
  fn the_holes_add_up_to_the_area()
  {
    for (area, diameter, per_element) in
    [
      (2.8559e-4, 2.0e-3, 2),
      (1.4731e-4, 1.5e-3, 2),
      (1.3e-2, 8.0e-3, 1),
      (6.0e-6, 2.0e-3, 3),
    ]
    {
      let pattern = OrificePattern::new(0.8, diameter, per_element).unwrap();
      let holes = OrificeGroup::for_area(area, &pattern).unwrap();
      assert_close(holes.total_area(), area, 1.0e-14);
      assert_eq!(holes.count() % per_element, 0);
      let ratio = holes.diameter() / diameter;
      assert!((0.5_f64.sqrt()..1.5_f64.sqrt()).contains(&ratio), "{ratio}");
      let fluid = liquid(810.0);
      let flow = holes.mass_flow(&fluid, 5.8e6, 4.8e6);
      assert_close(flow, area * fluid.mass_flux(0.8, 5.8e6, 4.8e6), 1.0e-14);
      assert_close(
        holes.manifold_pressure(&fluid, flow, 4.8e6), 5.8e6, 1.0e-14);
    }
  }

  #[test]
  fn refuses_what_no_injector_can_be()
  {
    use ThrustChamberError::*;
    for density in [0.0, -1141.0, f64::INFINITY, f64::NAN]
    {
      assert_eq!(IncompressibleLiquid::new(density), Err(NonPositiveDensity));
    }
    for (coefficient, diameter, holes, error) in
    [
      (1.01, 1.0e-3, 2, DischargeCoefficientOutOfRange),
      (0.0, 1.0e-3, 2, DischargeCoefficientOutOfRange),
      (f64::NAN, 1.0e-3, 2, DischargeCoefficientOutOfRange),
      (0.8, -1.0e-3, 2, NonPositiveLength),
      (0.8, 1.0e-3, 0, OrificeCountOutOfRange),
      (0.8, 1.0e-3, MAXIMUM_ORIFICE_COUNT + 1, OrificeCountOutOfRange),
    ]
    {
      assert_eq!(OrificePattern::new(coefficient, diameter, holes), Err(error));
      assert_eq!(OrificeGroup::new(holes, diameter, coefficient), Err(error));
    }

    let for_area = OrificeGroup::<f64>::for_area;
    // 1.5 given in millimetres: one hole would be a thousand times too wide.
    let millimetres = OrificePattern::new(0.8, 1.5, 2).unwrap();
    assert_eq!(for_area(1.5e-4, &millimetres), Err(OrificeCountOutOfRange));
    // An area in mm^2 with a diameter in m.
    let metres = OrificePattern::new(0.8, 1.5e-3, 2).unwrap();
    assert_eq!(for_area(147.0, &metres), Err(OrificeCountOutOfRange));
    assert_eq!(for_area(0.0, &metres), Err(NonPositiveArea));
    assert_eq!(for_area(f64::NAN, &metres), Err(NonPositiveArea));

    // The largest number of holes is still allowed.
    let most = OrificeGroup::new(MAXIMUM_ORIFICE_COUNT, 1.0e-3, 0.8).unwrap();
    assert_eq!(most.count(), MAXIMUM_ORIFICE_COUNT);
    let one_element =
      OrificePattern::new(0.8, 1.0e-3, MAXIMUM_ORIFICE_COUNT).unwrap();
    assert_eq!(for_area(most.total_area(), &one_element), Ok(most));

    let exhaust = gas(750.0, 0.032, 1.33);
    for (manifold, face) in [(f64::NAN, 1.0e6), (1.0e6, f64::NAN)]
    {
      assert_eq!(
        exhaust.jet_velocity(0.8, manifold, face), Err(ChokedOrifice));
    }
  }

  #[test]
  fn there_is_no_reverse_flow()
  {
    for fluid in [liquid(1141.0), gas(750.0, 0.032, 1.33)]
    {
      assert_eq!(fluid.mass_flux(0.8, 1.0e6, 1.0e6), 0.0);
      assert_eq!(fluid.mass_flux(0.8, 1.0e6, 2.0e6), 0.0);
      assert_eq!(fluid.jet_velocity(0.8, 1.0e6, 2.0e6), Ok(0.0));
    }
  }

  /// A simulation that has gone wrong must not look like a closed valve.
  #[test]
  fn a_nan_is_not_taken_for_rest()
  {
    for fluid in [liquid(1141.0), gas(750.0, 0.032, 1.33)]
    {
      assert!(fluid.mass_flux(0.8, f64::NAN, 1.0e6).is_nan());
      assert!(fluid.mass_flux(0.8, 1.0e6, f64::NAN).is_nan());
      assert!(fluid.flow_sensitivity(f64::NAN).is_nan());
    }
  }

  /// Sutton 9e §8.9, as a check only: 90 % of 4.387 kg/s of kerosene through
  /// 1.5 mm holes and 10.749 kg/s of oxygen through 2.0 mm holes, C_d = 0.80,
  /// 0.965 MPa, densities 810 and 1140 kg/m^3. Eq. 8-2 gives 1.387 and
  /// 2.865 cm^2; the book prints 1.98 and 4.098. Its hole counts follow from
  /// the areas it prints.
  #[test]
  fn sutton_sample_injector_areas_are_too_large_by_the_square_root_of_two()
  {
    let (manifold, face) = (4.826e6 + 0.965e6, 4.826e6);
    let area = |flow: f64, density: f64|
      1.0e4 * flow / liquid(density).mass_flux(0.80, manifold, face);
    let (fuel, oxidizer) = (area(4.387, 810.0), area(10.749, 1140.0));
    assert_close(fuel, 1.387, 5.0e-4);
    assert_close(oxidizer, 2.865, 5.0e-4);
    assert_close(1.98 / fuel, 2.0_f64.sqrt(), 1.5e-2);
    assert_close(4.098 / oxidizer, 2.0_f64.sqrt(), 1.5e-2);

    let doublets = |area: f64, diameter: f64|
    {
      let pattern = OrificePattern::new(0.8, diameter, 2).unwrap();
      OrificeGroup::for_area(area, &pattern).unwrap().count() / 2
    };
    assert_eq!(doublets(0.9 * 1.98e-4, 1.5e-3), 50);
    assert_eq!(doublets(4.098e-4, 2.0e-3), 65);
  }
}
