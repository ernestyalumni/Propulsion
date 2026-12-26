//! The march of a coolant through the channels of a thrust chamber (note,
//! sections 8 to 10).
//!
//! Trapezoidal rule for the total enthalpy and the pressure of the coolant,
//! with the balance of the wall solved at each station. The heat load is the
//! same sum that raises the enthalpy, so energy is kept to rounding on any
//! mesh.
//! C++ twin: `Propulsion/LiquidRocketEngine/Cooling/CoolingJacket.h`.

use cosmos_numerical::field::RealField;

use super::channel_flow::{wall_may_boil, ChannelFlow, CoolantCorrelation};
use super::fin::fin_efficiency;
use super::gas_side::GasSide;
use super::wall_balance::solve_wall_balance;
use super::wall_conduction::WallConductivity;
use super::wall_profile::WallProfile;
use super::{not_negative, positive, CoolingError};
use crate::liquid_engine::propellants::{FluidState, Propellant};
use crate::liquid_engine::thrust_chamber::wall_stress::ChannelWallLoad;

/// Relative change of temperature and pressure at which a step is solved.
const STEP_TOLERANCE: f64 = 1.0e-10;

/// The same in rounding errors, for types with fewer digits than `f64`.
const STEP_TOLERANCE_IN_ROUNDING_ERRORS: f64 = 256.0;

/// Repetitions of a step. Chosen: enough for a coolant at Mach 0.98, where each
/// removes 4 percent of the error.
const MAXIMUM_STEP_ITERATIONS: usize = 1000;

/// One rectangular channel and the wall under it at one station.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChannelSection<T: RealField>
{
  /// a, along the circumference, m.
  pub width: T,
  /// H, away from the gas, m.
  pub depth: T,
  /// t, between gas and coolant, m.
  pub liner_thickness: T,
  /// Factor on the coolant-side coefficient, for example `curvature_factor` in
  /// a bend; one for the correlation as it is.
  pub coolant_enhancement: T,
}

/// Coolant at the first section of the channels that it reaches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoolantSupply<T: RealField>
{
  /// Of all channels together, kg/s.
  pub mass_flow: T,
  /// Static, K.
  pub temperature: T,
  /// Static, Pa.
  pub pressure: T,
}

/// Of the coolant, seen from the gas.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FlowDirection
{
  /// From the first station of the profile to the last, as the gas flows.
  CoFlow,
  /// From the last station to the first.
  Counterflow,
}

/// Channels milled into the wall of a chamber, all alike and separated by ribs
/// of the material of the liner. The closeout behind them takes no heat.
#[derive(Clone, Debug, PartialEq)]
pub struct CoolingJacket<T: RealField>
{
  profile: WallProfile<T>,
  sections: Vec<ChannelSection<T>>,
  channel_count: T,
  roughness: T,
  conductivity: WallConductivity<T>,
  correlation: CoolantCorrelation<T>,
}

/// Everything at one station.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JacketStation<T: RealField>
{
  /// From the throat along the axis, m.
  pub axial_position: T,
  /// Of the gas-side wall, m.
  pub radius: T,
  /// Convection and radiation into the gas-side surface, W/m^2.
  pub heat_flux: T,
  /// h_g, W/(m^2 K).
  pub gas_side_coefficient: T,
  /// T_aw, K.
  pub adiabatic_wall_temperature: T,
  /// Static, Pa.
  pub gas_pressure: T,
  /// T_wg, K.
  pub gas_side_wall_temperature: T,
  /// T_wc at the floor of the channel, K.
  pub coolant_side_wall_temperature: T,
  /// Bulk state of the coolant, with its flow.
  pub coolant: ChannelFlow<T>,
  /// h_c on the wetted surface, with roughness and enhancement, W/(m^2 K).
  pub coolant_side_coefficient: T,
  /// eta of the ribs.
  pub fin_efficiency: T,
  /// h + u^2 / 2 of the coolant, J/kg.
  pub total_enthalpy: T,
  /// Heat into the coolant per length of the wall, all channels, W/m.
  pub heat_per_length: T,
  /// Liquid coolant below its critical pressure touches a wall above its
  /// boiling point; the correlation does not hold there.
  pub wall_may_boil: bool,
}

impl<T: RealField> JacketStation<T>
{
  /// u over the speed of sound.
  pub fn coolant_mach_number(&self) -> T
  {
    self.coolant.velocity() / self.coolant.bulk.speed_of_sound
  }

  /// Pressures and temperatures on the liner for the stress calculation, or
  /// `None` if the numbers are not admitted there.
  pub fn wall_load(&self) -> Option<ChannelWallLoad<T>>
  {
    ChannelWallLoad::new(
      self.coolant.bulk.pressure,
      self.gas_pressure,
      self.gas_side_wall_temperature,
      self.coolant_side_wall_temperature).ok()
  }
}

/// What the march found.
#[derive(Clone, Debug, PartialEq)]
pub struct JacketSolution<T: RealField>
{
  /// In the order of the profile, whatever the direction of the coolant.
  pub stations: Vec<JacketStation<T>>,
  /// Of the coolant.
  pub direction: FlowDirection,
  /// Integral of the heat flux over the gas-side surface, W.
  pub heat_load: T,
}

impl<T: RealField> JacketSolution<T>
{
  /// Where the coolant enters.
  pub fn inlet(&self) -> &JacketStation<T>
  {
    match self.direction
    {
      FlowDirection::CoFlow => &self.stations[0],
      FlowDirection::Counterflow => &self.stations[self.stations.len() - 1],
    }
  }

  /// Where the coolant leaves.
  pub fn outlet(&self) -> &JacketStation<T>
  {
    match self.direction
    {
      FlowDirection::CoFlow => &self.stations[self.stations.len() - 1],
      FlowDirection::Counterflow => &self.stations[0],
    }
  }

  /// Static pressure at the inlet less that at the outlet, Pa.
  pub fn pressure_drop(&self) -> T
  {
    self.inlet().coolant.bulk.pressure - self.outlet().coolant.bulk.pressure
  }

  /// The station whose gas-side wall is the hottest.
  pub fn hottest_station(&self) -> &JacketStation<T>
  {
    self.stations.iter().fold(&self.stations[0], |hottest, station|
      if station.gas_side_wall_temperature > hottest.gas_side_wall_temperature
      {
        station
      }
      else
      {
        hottest
      })
  }
}

/// Where the march stopped, and why.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JacketError<T>
{
  /// In the order of the profile; `None` if an input was refused before.
  pub station: Option<usize>,
  pub cause: CoolingError<T>,
}

impl<T> From<CoolingError<T>> for JacketError<T>
{
  fn from(cause: CoolingError<T>) -> Self
  {
    Self { station: None, cause }
  }
}

impl<T: RealField> CoolingJacket<T>
{
  /// One section for each point of the profile. `roughness` is the sand
  /// roughness of the channels in m, zero allowed. Refused if the channels
  /// leave no rib between them.
  pub fn new(
    profile: WallProfile<T>,
    sections: Vec<ChannelSection<T>>,
    channel_count: usize,
    roughness: T,
    conductivity: WallConductivity<T>,
    correlation: CoolantCorrelation<T>) -> Result<Self, CoolingError<T>>
  {
    profile.check_count(sections.len())?;
    not_negative("roughness", roughness)?;
    if let CoolantCorrelation::Prescribed(coefficient) = correlation
    {
      positive("coolant-side coefficient", coefficient)?;
    }
    let jacket = Self
    {
      profile,
      sections,
      channel_count: positive(
        "number of channels", T::from_f64(channel_count as f64))?,
      roughness,
      conductivity,
      correlation,
    };
    for (i, section) in jacket.sections.iter().enumerate()
    {
      positive("channel width", section.width)?;
      positive("channel depth", section.depth)?;
      positive("liner thickness", section.liner_thickness)?;
      positive("coolant enhancement", section.coolant_enhancement)?;
      positive("rib thickness", jacket.rib_thickness(i))?;
    }
    Ok(jacket)
  }

  /// The wall that is cooled.
  pub fn profile(&self) -> &WallProfile<T> { &self.profile }

  /// The channels, in the order of the profile.
  pub fn sections(&self) -> &[ChannelSection<T>] { &self.sections }

  /// What the circumference at the floor of the channels leaves for each rib,
  /// m.
  pub fn rib_thickness(&self, station: usize) -> T
  {
    let section = &self.sections[station];
    T::from_f64(2.0) * T::pi()
      * (self.profile.radii()[station] + section.liner_thickness)
      / self.channel_count - section.width
  }

  /// Marches the coolant from its inlet to its outlet.
  pub fn solve<G: GasSide<T>, P: Propellant<T>>(
    &self,
    gas_side: &G,
    coolant: &P,
    supply: CoolantSupply<T>,
    direction: FlowDirection) -> Result<JacketSolution<T>, JacketError<T>>
  {
    let count = self.profile.len();
    self.profile.check_count(gas_side.station_count())?;
    positive("coolant mass flow", supply.mass_flow)?;
    let order: Vec<usize> = match direction
    {
      FlowDirection::CoFlow => (0..count).collect(),
      FlowDirection::Counterflow => (0..count).rev().collect(),
    };
    let failed_at = |i: usize|
      move |cause| JacketError { station: Some(i), cause };

    let inlet = order[0];
    let bulk = coolant.state(supply.temperature, supply.pressure)
      .map_err(|cause| failed_at(inlet)(cause.into()))?;
    let first = self.station(inlet, gas_side, coolant, supply.mass_flow, bulk)
      .map_err(failed_at(inlet))?;
    let mut stations = Vec::with_capacity(count);
    stations.push(first);
    let mut heat_load = T::zero();
    let arc_lengths = self.profile.arc_lengths();
    for pair in order.windows(2)
    {
      let i = pair[1];
      let step = (arc_lengths[i] - arc_lengths[pair[0]]).absolute_value();
      let (station, heat) = self
        .advance(
          i, step, &stations[stations.len() - 1], gas_side, coolant,
          supply.mass_flow)
        .map_err(failed_at(i))?;
      heat_load = heat_load + heat;
      stations.push(station);
    }
    if direction == FlowDirection::Counterflow
    {
      stations.reverse();
    }
    Ok(JacketSolution { stations, direction, heat_load })
  }

  /// The station `i` that follows `before` in the direction of the coolant
  /// after `step` m of wall, and the heat in W that the coolant takes up
  /// between them.
  fn advance<G: GasSide<T>, P: Propellant<T>>(
    &self,
    i: usize,
    step: T,
    before: &JacketStation<T>,
    gas_side: &G,
    coolant: &P,
    mass_flow: T) -> Result<(JacketStation<T>, T), CoolingError<T>>
  {
    let half = T::from_f64(0.5);
    let tolerance = T::from_f64(STEP_TOLERANCE).maximum(
      T::from_f64(STEP_TOLERANCE_IN_ROUNDING_ERRORS) * T::machine_epsilon());
    let start = &before.coolant;
    let mut bulk = start.bulk;
    for _ in 0..MAXIMUM_STEP_ITERATIONS
    {
      let mut station = self.station(i, gas_side, coolant, mass_flow, bulk)?;
      let flow = &station.coolant;
      let heat =
        half * step * (before.heat_per_length + station.heat_per_length);
      let total_enthalpy = before.total_enthalpy + heat / mass_flow;
      let acceleration = half * (start.mass_flux + flow.mass_flux)
        * (flow.velocity() - start.velocity());
      let friction =
        half * step * (start.friction_gradient() + flow.friction_gradient());
      let pressure = start.bulk.pressure - acceleration - friction;
      if !(pressure > T::zero())
      {
        return Err(CoolingError::PressureExhausted { pressure });
      }
      let kinetic = half * flow.velocity() * flow.velocity();
      let next = coolant
        .state_at_enthalpy(total_enthalpy - kinetic, pressure)?
        .single_phase()?;
      let settled = |new: T, old: T|
        (new - old).absolute_value() <= tolerance * new;
      if settled(next.temperature, bulk.temperature)
        && settled(next.pressure, bulk.pressure)
      {
        station.total_enthalpy = total_enthalpy;
        return Ok((station, heat));
      }
      bulk = next;
    }
    Err(CoolingError::DidNotConverge)
  }

  /// Everything at station `i` for a given bulk state.
  fn station<G: GasSide<T>, P: Propellant<T>>(
    &self,
    i: usize,
    gas_side: &G,
    coolant: &P,
    mass_flow: T,
    bulk: FluidState<T>) -> Result<JacketStation<T>, CoolingError<T>>
  {
    let two = T::from_f64(2.0);
    let section = &self.sections[i];
    let area = section.width * section.depth;
    let flow = ChannelFlow::new(
      coolant,
      bulk,
      mass_flow / (self.channel_count * area),
      two * area / (section.width + section.depth),
      self.roughness)?;
    let mach_number = flow.velocity() / bulk.speed_of_sound;
    if !(mach_number < T::one())
    {
      return Err(CoolingError::CoolantChoked { mach_number });
    }
    let radius = self.profile.radii()[i];
    let circumference = two * T::pi() * radius;
    let rib_thickness = self.rib_thickness(i);

    // Coefficient on the wetted surface and efficiency of the ribs.
    let wetted = |floor: T|
    {
      let coefficient = section.coolant_enhancement
        * flow.coefficient(coolant, self.correlation, floor)?;
      let efficiency = fin_efficiency(
        coefficient, self.conductivity.at(floor), rib_thickness, section.depth);
      Ok::<[T; 2], CoolingError<T>>([coefficient, efficiency])
    };
    let balance = solve_wall_balance(
      |surface| gas_side.heat_flux(i, surface),
      gas_side.adiabatic_wall_temperature(i),
      &self.conductivity,
      section.liner_thickness,
      |floor|
      {
        let [coefficient, efficiency] = wetted(floor)?;
        Ok(coefficient * (section.width + two * efficiency * section.depth)
          * (floor - bulk.temperature) * self.channel_count / circumference)
      },
      bulk.temperature)?;
    let floor = balance.coolant_side_temperature;
    if self.correlation == CoolantCorrelation::Bishop
    {
      // The search may have used a cooler wall than this; the answer may not.
      coolant.state(floor, bulk.pressure)?;
    }
    let [coolant_side_coefficient, efficiency] = wetted(floor)?;
    Ok(JacketStation
    {
      axial_position: self.profile.axial_positions()[i],
      radius,
      heat_flux: balance.heat_flux,
      gas_side_coefficient:
        gas_side.coefficient(i, balance.gas_side_temperature),
      adiabatic_wall_temperature: gas_side.adiabatic_wall_temperature(i),
      gas_pressure: gas_side.static_pressure(i),
      gas_side_wall_temperature: balance.gas_side_temperature,
      coolant_side_wall_temperature: floor,
      coolant: flow,
      coolant_side_coefficient,
      fin_efficiency: efficiency,
      total_enthalpy: bulk.specific_enthalpy
        + flow.velocity() * flow.velocity() / two,
      heat_per_length: balance.heat_flux * circumference,
      wall_may_boil: wall_may_boil(coolant, &bulk, floor),
    })
  }
}

#[cfg(test)]
mod tests
{
  use super::super::bartz::{BartzCorrelation, NozzleGas};
  use super::super::gas_side::{
    BartzGasSide, PrescribedGasSide, PrescribedGasStation};
  use super::super::test_support::{
    assert_close, chamber_and_nozzle, refused, ConstantLiquid};
  use super::super::wall_conduction::grcop_84;
  use super::*;
  use crate::liquid_engine::propellants::substances::{
    methane, parahydrogen, rocket_propellant_1};
  use crate::liquid_engine::propellants::PropellantError;

  const LIQUID: ConstantLiquid = ConstantLiquid {
    density: 700.0, heat_capacity: 2500.0, dynamic_viscosity: 3.0e-4,
    thermal_conductivity: 0.12 };

  fn section(width: f64, depth: f64) -> ChannelSection<f64>
  {
    ChannelSection {
      width, depth, liner_thickness: 1.0e-3, coolant_enhancement: 1.0 }
  }

  fn metal() -> WallConductivity<f64>
  {
    WallConductivity::new(&[[50.0, 300.0], [4000.0, 300.0]]).unwrap()
  }

  /// A tube of radius 60 mm and length 0.4 m in gas that is the same
  /// everywhere.
  fn tube(panels: usize) -> (CoolingJacket<f64>, PrescribedGasSide<f64>)
  {
    let points: Vec<[f64; 2]> = (0..=panels)
      .map(|i| [0.4 * i as f64 / panels as f64 - 0.5, 0.06]).collect();
    let jacket = CoolingJacket::new(
      WallProfile::new(&points).unwrap(),
      vec![section(1.5e-3, 3.0e-3); panels + 1], 100, 5.0e-6, metal(),
      CoolantCorrelation::Prescribed(4.0e4)).unwrap();
    let gas = PrescribedGasStation {
      coefficient: 8.0e3, adiabatic_wall_temperature: 3300.0,
      radiative_heat_flux: 0.0, static_pressure: 8.0e6 };
    (jacket, PrescribedGasSide::new(vec![gas; panels + 1]).unwrap())
  }

  const SUPPLY: CoolantSupply<f64> = CoolantSupply {
    mass_flow: 6.0, temperature: 300.0, pressure: 1.5e7 };

  /// With constant coefficients and properties the temperature obeys
  /// T' = alpha (T_aw - T) + beta: heat through three resistances, and the
  /// pressure drop turned into heat. The solution is an exponential. The march
  /// approaches it with the square of the step, and the pressure is exact.
  #[test]
  fn constant_coefficients_give_the_exponential()
  {
    use std::f64::consts::PI;
    let area = 1.5e-3 * 3.0e-3;
    let rib = 2.0 * PI * 0.061 / 100.0 - 1.5e-3;
    let m = f64::sqrt(2.0 * 4.0e4 / (300.0 * rib));
    let efficiency = f64::tanh(m * 3.0e-3) / (m * 3.0e-3);
    let effective = 4.0e4 * (1.5e-3 + 2.0 * efficiency * 3.0e-3) * 100.0
      / (2.0 * PI * 0.06);
    let conductance =
      1.0 / (1.0 / 8.0e3 + 1.0e-3 / 300.0 + 1.0 / effective);
    let alpha = 2.0 * PI * 0.06 * conductance / (6.0 * 2500.0);
    let mass_flux = 6.0 / (100.0 * area);
    let diameter = 2.0 * area / 4.5e-3;
    let friction = super::super::channel_flow::churchill_friction_factor(
      mass_flux * diameter / 3.0e-4, 5.0e-6 / diameter);
    let gradient = friction * mass_flux * mass_flux / (2.0 * 700.0 * diameter);
    let beta = gradient / (700.0 * 2500.0);
    let last = 3300.0 + beta / alpha;
    let exact = last - (last - 300.0) * f64::exp(-alpha * 0.4);

    let mut errors = Vec::new();
    for panels in [10, 20, 40]
    {
      let (jacket, gas) = tube(panels);
      for direction in [FlowDirection::CoFlow, FlowDirection::Counterflow]
      {
        let solution =
          jacket.solve(&gas, &LIQUID, SUPPLY, direction).unwrap();
        let outlet = solution.outlet();
        errors.push(outlet.coolant.bulk.temperature - exact);
        assert_close(solution.pressure_drop(), gradient * 0.4, 1.0e-9);
        assert_close(outlet.fin_efficiency, efficiency, 1.0e-13);
        assert_close(
          outlet.heat_flux,
          conductance * (3300.0 - outlet.coolant.bulk.temperature), 1.0e-9);
      }
    }
    // Both directions are the same problem.
    assert_close(errors[0], errors[1], 1.0e-6);
    assert!(errors[0].abs() < 0.05, "{errors:?}");
    assert!((errors[0] / errors[2] - 4.0).abs() < 0.05, "{errors:?}");
    assert!((errors[2] / errors[4] - 4.0).abs() < 0.05, "{errors:?}");
  }

  /// In a liquid of constant density the acceleration in a narrowing channel is
  /// Bernoulli's law, whatever the mesh.
  #[test]
  fn narrowing_channel_keeps_bernoullis_law()
  {
    let points = [[-0.3, 0.06], [-0.2, 0.06], [-0.05, 0.06]];
    let jacket = CoolingJacket::new(
      WallProfile::new(&points).unwrap(),
      vec![
        section(1.5e-3, 3.0e-3), section(1.2e-3, 2.0e-3),
        section(1.0e-3, 1.5e-3)],
      100, 0.0, metal(), CoolantCorrelation::Prescribed(4.0e4)).unwrap();
    let (_, gas) = tube(2);
    let solution =
      jacket.solve(&gas, &LIQUID, SUPPLY, FlowDirection::CoFlow).unwrap();
    let flows = [0, 1, 2].map(|i| solution.stations[i].coolant);
    let loss = 0.5 * 0.1
        * (flows[0].friction_gradient() + flows[1].friction_gradient())
      + 0.5 * 0.15
        * (flows[1].friction_gradient() + flows[2].friction_gradient());
    let dynamic = |i: usize| 350.0 * flows[i].velocity().powi(2);
    assert_close(
      solution.pressure_drop(), loss + dynamic(2) - dynamic(0), 1.0e-10);
    assert!(dynamic(2) - dynamic(0) > 0.1 * loss);
  }

  /// An oxygen/methane chamber of 100 bar and 50 mm throat radius.
  fn methane_case(panels: usize)
    -> (CoolingJacket<f64>, BartzGasSide<f64>, CoolantSupply<f64>)
  {
    let (chamber, nozzle) = chamber_and_nozzle(0.05);
    let profile =
      WallProfile::from_chamber(&chamber, &nozzle, 0.2, panels).unwrap();
    let gas = NozzleGas
    {
      stagnation_temperature: 3600.0,
      stagnation_pressure: 1.0e7,
      characteristic_velocity: 1800.0,
      heat_capacity_ratio: 1.15,
      dynamic_viscosity: 1.05e-4,
      frozen_heat_capacity: 2300.0,
      prandtl_number: 0.63,
      viscosity_exponent: 0.66,
    };
    let correlation = BartzCorrelation::new(gas, 0.05, 0.047, 1.0).unwrap();
    let gas_side = BartzGasSide::new(&profile, correlation).unwrap();
    // Channels that follow the radius smoothly.
    let sections = profile.radii().iter()
      .map(|radius| section(1.0e-3, 0.03 * radius + 1.0e-3)).collect();
    let jacket = CoolingJacket::new(
      profile, sections, 160, 5.0e-6, grcop_84(), CoolantCorrelation::Taylor)
      .unwrap();
    let supply = CoolantSupply {
      mass_flow: 9.5, temperature: 120.0, pressure: 2.5e7 };
    (jacket, gas_side, supply)
  }

  /// The heat that the wall lets through is the heat that the coolant has, on
  /// every mesh, in both directions, with every correlation.
  #[test]
  fn enthalpy_rise_is_the_heat_load()
  {
    let methane = methane::<f64>().unwrap();
    for panels in [2, 5]
    {
      let (jacket, gas, supply) = methane_case(panels);
      for correlation in [
        CoolantCorrelation::Taylor, CoolantCorrelation::DittusBoelter,
        CoolantCorrelation::Bishop]
      {
        let jacket = CoolingJacket { correlation, ..jacket.clone() };
        for direction in [FlowDirection::CoFlow, FlowDirection::Counterflow]
        {
          let solution =
            jacket.solve(&gas, &methane, supply, direction).unwrap();
          let rise = solution.outlet().total_enthalpy
            - solution.inlet().total_enthalpy;
          assert_close(supply.mass_flow * rise, solution.heat_load, 1.0e-12);
          // The same integral from the reported stations.
          let arc_lengths = jacket.profile().arc_lengths();
          let integral: f64 = (1..solution.stations.len()).map(|i|
          {
            let ends = [i - 1, i].map(|j| 2.0 * std::f64::consts::PI
              * solution.stations[j].radius * solution.stations[j].heat_flux);
            0.5 * (ends[0] + ends[1]) * (arc_lengths[i] - arc_lengths[i - 1])
          }).sum();
          assert_close(integral, solution.heat_load, 1.0e-12);
          for station in &solution.stations
          {
            let velocity = station.coolant.velocity();
            assert_close(
              station.total_enthalpy,
              station.coolant.bulk.specific_enthalpy
                + 0.5 * velocity * velocity, 1.0e-9);
          }
        }
      }
    }
  }

  /// Heat load, pressure drop and wall temperature at the throat converge with
  /// the square of the step for the real fluid, because every corner is a
  /// station; and they converge to the solution of the differential equations.
  ///
  /// Reference: SciPy 1.18.1 `solve_ivp`, RK45 at 1e-8 on the smooth contour,
  /// with CoolProp 8.1.0 methane (its own viscosity and conductivity), the
  /// closed integral of the GRCop-84 fit instead of a table, and the balance
  /// solved for the gas-side temperature. The conductivity table and the
  /// transport equations account for the last digits.
  #[test]
  fn march_converges_in_second_order_to_an_independent_solution()
  {
    let methane = methane::<f64>().unwrap();
    let results: Vec<[f64; 4]> = [8, 16, 32].iter().map(|panels|
    {
      let (jacket, gas, supply) = methane_case(*panels);
      let solution = jacket
        .solve(&gas, &methane, supply, FlowDirection::Counterflow).unwrap();
      let throat = &solution.stations[3 * panels];
      [
        solution.heat_load, solution.pressure_drop(),
        throat.gas_side_wall_temperature,
        solution.outlet().coolant.bulk.temperature]
    }).collect();
    let reference = [7_115_430.7, 6_492_447.9, 921.2681, 317.9521];
    for (quantity, reference) in reference.into_iter().enumerate()
    {
      let value = |i: usize| results[i][quantity];
      let ratio = (value(0) - value(1)) / (value(1) - value(2));
      assert!((ratio - 4.0).abs() < 0.4, "{quantity}: {ratio}");
      let limit = value(2) + (value(2) - value(1)) / 3.0;
      assert_close(limit, reference, 3.0e-5);
    }
  }

  #[test]
  fn refuses_channels_that_cannot_be_milled()
  {
    let points = [[-0.2, 0.06], [-0.1, 0.06]];
    let profile = || WallProfile::new(&points).unwrap();
    let build = |section: ChannelSection<f64>, count: usize, roughness: f64|
      CoolingJacket::new(
        profile(), vec![section; 2], count, roughness, metal(),
        CoolantCorrelation::Prescribed(4.0e4));
    let good = section(1.5e-3, 3.0e-3);
    assert!(build(good, 100, 0.0).is_ok());
    // 2 pi 61 mm / 100 = 3.83 mm of pitch.
    let jacket = build(good, 100, 0.0).unwrap();
    assert_close(
      jacket.rib_thickness(0),
      2.0 * std::f64::consts::PI * 0.061 / 100.0 - 1.5e-3, 1.0e-14);
    assert!(refused(build(section(3.84e-3, 1.0e-3), 100, 0.0),
      "rib thickness"));
    assert!(refused(build(good, 0, 0.0), "number of channels"));
    assert!(refused(build(good, 100, -1.0e-6), "roughness"));
    assert!(refused(build(section(0.0, 1.0e-3), 100, 0.0), "channel width"));
    assert!(refused(build(section(1.0e-3, 0.0), 100, 0.0), "channel depth"));
    assert!(refused(
      build(ChannelSection { liner_thickness: 0.0, ..good }, 100, 0.0),
      "liner thickness"));
    assert!(refused(
      build(ChannelSection { coolant_enhancement: 0.0, ..good }, 100, 0.0),
      "coolant enhancement"));
    assert_eq!(
      CoolingJacket::new(
        profile(), vec![good; 3], 100, 0.0, metal(),
        CoolantCorrelation::Taylor).err(),
      Some(CoolingError::StationCountMismatch { expected: 2, found: 3 }));
    assert!(refused(
      CoolingJacket::new(
        profile(), vec![good; 2], 100, 0.0, metal(),
        CoolantCorrelation::Prescribed(-1.0)),
      "coolant-side coefficient"));
  }

  /// The march stops where the physics ends, names the reason and the station,
  /// and never replaces a state by a number.
  #[test]
  fn names_where_and_why_the_coolant_fails()
  {
    let methane = methane::<f64>().unwrap();
    let (jacket, gas, supply) = methane_case(2);
    let last = jacket.profile().len() - 1;
    let solve = |supply: CoolantSupply<f64>|
      jacket.solve(&gas, &methane, supply, FlowDirection::Counterflow);
    let cause = |supply: CoolantSupply<f64>| solve(supply).unwrap_err();

    // Methane at 95 K and 800 bar is ice.
    let solid =
      cause(CoolantSupply { temperature: 95.0, pressure: 8.0e7, ..supply });
    assert_eq!(solid.station, Some(last));
    assert!(matches!(
      solid.cause, CoolingError::Propellant(PropellantError::Solid { .. })));
    // At 40 bar it boils in the channel, if the wall stands it so far.
    let refractory = CoolingJacket { conductivity: metal(), ..jacket.clone() };
    let low = CoolantSupply { mass_flow: 2.0, pressure: 4.0e6, ..supply };
    let boiling = refractory
      .solve(&gas, &methane, low, FlowDirection::Counterflow).unwrap_err();
    assert!(boiling.station.is_some_and(|station| station < last));
    assert!(matches!(
      boiling.cause,
      CoolingError::Propellant(PropellantError::TwoPhase { .. })),
      "{boiling:?}");
    // Three times the flow has nine times the loss.
    let spent = cause(CoolantSupply { mass_flow: 30.0, ..supply });
    assert!(matches!(
      spent.cause, CoolingError::PressureExhausted { .. }), "{spent:?}");
    let slow = cause(CoolantSupply { mass_flow: 0.02, ..supply });
    assert_eq!(slow.station, Some(last));
    assert!(matches!(slow.cause, CoolingError::CoolantNotTurbulent { .. }));
    // Little coolant: the wall leaves the data of the alloy.
    let molten = cause(CoolantSupply { mass_flow: 3.0, ..supply });
    assert!(matches!(
      molten.cause, CoolingError::WallTemperatureOutsideData { .. }),
      "{molten:?}");
    assert_eq!(
      cause(CoolantSupply { mass_flow: f64::NAN, ..supply }).station, None);
    let (_, other, _) = methane_case(3);
    assert_eq!(
      jacket.solve(&other, &methane, supply, FlowDirection::CoFlow)
        .unwrap_err(),
      JacketError { station: None, cause: CoolingError::StationCountMismatch {
        expected: 11, found: 16 } });
  }

  /// Methane of 47 bar, just above its critical pressure, expands in the hot
  /// jacket until it flows at the speed of sound. That happens at one place,
  /// whatever the mesh, and has that name: with too few repetitions of a step
  /// it used to end as `DidNotConverge` on some meshes.
  #[test]
  fn coolant_chokes_at_one_place_on_every_mesh()
  {
    let methane = methane::<f64>().unwrap();
    for (panels, tolerance) in [(3, 0.013), (12, 0.004), (24, 0.002)]
    {
      let (jacket, gas, supply) = methane_case(panels);
      let jacket = CoolingJacket {
        conductivity: metal(), correlation: CoolantCorrelation::DittusBoelter,
        ..jacket };
      let supply = CoolantSupply {
        mass_flow: 2.0, temperature: 160.0, pressure: 4.7e6, ..supply };
      let error = jacket
        .solve(&gas, &methane, supply, FlowDirection::CoFlow).unwrap_err();
      let CoolingError::CoolantChoked { mach_number } = error.cause
      else { panic!("{panels}: {error:?}") };
      assert!(mach_number >= 1.0 && mach_number < 1.2, "{mach_number}");
      let position =
        jacket.profile().axial_positions()[error.station.unwrap()];
      assert!((position + 0.037).abs() < tolerance, "{panels}: {position}");
    }
  }

  /// Near the speed of sound a step has to be repeated often: more than 100
  /// times in the longer of these, where the coolant reaches Mach 0.86.
  #[test]
  fn long_steps_settle()
  {
    let methane = methane::<f64>().unwrap();
    let loads = [3, 12].map(|panels|
    {
      let (jacket, gas, supply) = methane_case(panels);
      let jacket = CoolingJacket { conductivity: metal(), ..jacket };
      let supply = CoolantSupply {
        mass_flow: 2.0, temperature: 195.0, pressure: 8.0e6, ..supply };
      let solution = jacket
        .solve(&gas, &methane, supply, FlowDirection::Counterflow).unwrap();
      let rise = solution.outlet().total_enthalpy
        - solution.inlet().total_enthalpy;
      assert_close(2.0 * rise, solution.heat_load, 1.0e-12);
      assert!(solution.outlet().coolant_mach_number() < 1.0);
      solution.heat_load
    });
    assert_close(loads[0], loads[1], 3.0e-3);
  }

  /// Bishop's form at 20 bar: at the boiling point density and enthalpy of the
  /// coolant at the wall jump, and with them its heat flux. Stronger and
  /// stronger gas either has a balance, in which the coolant takes what the gas
  /// gives, or is refused by the name of the jump, at the boiling point.
  #[test]
  fn boiling_point_at_the_wall_is_no_balance()
  {
    let methane = methane::<f64>().unwrap();
    let jacket = CoolingJacket::new(
      WallProfile::new(&[[-0.2, 0.06], [-0.199, 0.06]]).unwrap(),
      vec![section(1.5e-3, 3.0e-3); 2], 100, 5.0e-6, metal(),
      CoolantCorrelation::Bishop).unwrap();
    let supply = CoolantSupply {
      mass_flow: 6.0, temperature: 150.0, pressure: 2.0e6 };
    let (mut balances, mut jumps) = (0, 0);
    for step in 0..40
    {
      let gas = PrescribedGasStation {
        coefficient: 100.0 * f64::from(step + 1),
        adiabatic_wall_temperature: 3300.0,
        radiative_heat_flux: 0.0, static_pressure: 8.0e6 };
      let gas = PrescribedGasSide::new(vec![gas; 2]).unwrap();
      match jacket.solve(&gas, &methane, supply, FlowDirection::CoFlow)
      {
        Ok(solution) =>
        {
          balances += 1;
          let section = section(1.5e-3, 3.0e-3);
          for station in &solution.stations
          {
            let taken = station.coolant_side_coefficient
              * (section.width + 2.0 * station.fin_efficiency * section.depth)
              * (station.coolant_side_wall_temperature
                - station.coolant.bulk.temperature)
              * 100.0 / (2.0 * std::f64::consts::PI * 0.06);
            assert_close(taken, station.heat_flux, 1.0e-10);
          }
        }
        Err(JacketError {
          station: Some(station),
          cause: CoolingError::HeatFluxJumps { wall_temperature } }) =>
        {
          jumps += 1;
          // The pressure falls a little to the second station.
          assert_close(
            methane.vapor_pressure(wall_temperature).unwrap(), 2.0e6,
            if station == 0 { 1.0e-9 } else { 1.0e-2 });
        }
        Err(other) => panic!("{step}: {other:?}"),
      }
    }
    assert!(balances > 20 && jumps > 0, "{balances} {jumps}");
  }

  /// Bishop's form needs the coolant at the temperature of the wall. A wall
  /// that stands more than the 1000 K where the data of methane end gives the
  /// error of the fluid and no number.
  #[test]
  fn wall_beyond_the_data_of_the_coolant_is_refused()
  {
    let methane = methane::<f64>().unwrap();
    let (jacket, gas, supply) = methane_case(2);
    let hot_metal =
      WallConductivity::new(&[[50.0, 100.0], [4000.0, 100.0]]).unwrap();
    let supply = CoolantSupply { mass_flow: 2.5, ..supply };
    let solve = |correlation: CoolantCorrelation<f64>|
      CoolingJacket {
        correlation, conductivity: hot_metal.clone(), ..jacket.clone() }
        .solve(&gas, &methane, supply, FlowDirection::Counterflow);
    let error = solve(CoolantCorrelation::Bishop).unwrap_err();
    assert!(matches!(
      error.cause,
      CoolingError::Propellant(PropellantError::TemperatureOutOfRange { .. })),
      "{error:?}");
    // The other forms do not look at the wall state.
    let solution = solve(CoolantCorrelation::Taylor).unwrap();
    assert!(
      solution.hottest_station().coolant_side_wall_temperature > 1000.0);
  }

  /// Kerosene and hydrogen go through the same march. Kerosene ends at 490 K:
  /// a hot wall is no obstacle, a hot bulk is.
  #[test]
  fn other_coolants_march_too()
  {
    let (jacket, gas, supply) = methane_case(2);
    let direction = FlowDirection::Counterflow;
    let energy = |solution: &JacketSolution<f64>, mass_flow: f64|
    {
      let rise = solution.outlet().total_enthalpy
        - solution.inlet().total_enthalpy;
      assert_close(mass_flow * rise, solution.heat_load, 1.0e-12);
    };
    let plain = CoolingJacket {
      correlation: CoolantCorrelation::DittusBoelter, ..jacket };
    let hydrogen = parahydrogen::<f64>().unwrap();
    let cold = CoolantSupply {
      mass_flow: 4.0, temperature: 40.0, pressure: 2.5e7 };
    energy(&plain.solve(&gas, &hydrogen, cold, direction).unwrap(), 4.0);

    let kerosene = rocket_propellant_1::<f64>().unwrap();
    let weak = PrescribedGasStation {
      coefficient: 1.5e3, adiabatic_wall_temperature: 3300.0,
      radiative_heat_flux: 0.0, static_pressure: 1.0e6 };
    let weak = PrescribedGasSide::new(vec![weak; 11]).unwrap();
    let warm =
      CoolantSupply { mass_flow: 15.0, temperature: 300.0, ..supply };
    let solution = plain.solve(&weak, &kerosene, warm, direction).unwrap();
    energy(&solution, warm.mass_flow);
    let error = plain.solve(
      &weak, &kerosene, CoolantSupply { temperature: 475.0, ..warm }, direction)
      .unwrap_err();
    assert!(matches!(
      error.cause, CoolingError::Propellant(PropellantError::OutOfReach { .. })
        | CoolingError::Propellant(
          PropellantError::TemperatureOutOfRange { .. })), "{error:?}");
  }

  /// Gas no warmer than the coolant heats nothing.
  #[test]
  fn cold_gas_is_refused()
  {
    let (jacket, _) = tube(2);
    let gas = PrescribedGasStation {
      coefficient: 8.0e3, adiabatic_wall_temperature: 290.0,
      radiative_heat_flux: 0.0, static_pressure: 8.0e6 };
    let gas = PrescribedGasSide::new(vec![gas; 3]).unwrap();
    assert_eq!(
      jacket.solve(&gas, &LIQUID, SUPPLY, FlowDirection::Counterflow),
      Err(JacketError {
        station: Some(2),
        cause: CoolingError::WallNotHeated {
          adiabatic_wall_temperature: 290.0, bulk_temperature: 300.0 } }));
  }

  /// A factor on the coolant-side coefficient acts where it is given.
  #[test]
  fn enhancement_cools_its_own_station()
  {
    let (jacket, gas) = tube(4);
    let mut bent = jacket.clone();
    bent.sections[2].coolant_enhancement = 1.4;
    let solve = |jacket: &CoolingJacket<f64>|
      jacket.solve(&gas, &LIQUID, SUPPLY, FlowDirection::CoFlow).unwrap();
    let (straight, bent) = (solve(&jacket), solve(&bent));
    assert_eq!(straight.stations[1], bent.stations[1]);
    assert_close(
      bent.stations[2].coolant_side_coefficient, 1.4 * 4.0e4, 1.0e-14);
    assert!(bent.stations[2].gas_side_wall_temperature
      < straight.stations[2].gas_side_wall_temperature - 20.0);
    assert!(bent.heat_load > straight.heat_load);
  }

  /// The march in single precision keeps the balance to its rounding.
  #[test]
  fn single_precision_marches_too()
  {
    let (chamber, nozzle) = chamber_and_nozzle(0.05);
    let profile =
      WallProfile::from_chamber(&chamber, &nozzle, 0.2, 2).unwrap();
    let points: Vec<[f32; 2]> = profile.axial_positions().iter()
      .zip(profile.radii()).map(|(x, r)| [*x as f32, *r as f32]).collect();
    let profile = WallProfile::new(&points).unwrap();
    let gas = PrescribedGasStation::<f32> {
      coefficient: 1.0e4, adiabatic_wall_temperature: 3300.0,
      radiative_heat_flux: 0.0, static_pressure: 1.0e6 };
    let gas = PrescribedGasSide::new(vec![gas; points.len()]).unwrap();
    let section = ChannelSection::<f32> {
      width: 1.0e-3, depth: 3.0e-3, liner_thickness: 1.0e-3,
      coolant_enhancement: 1.0 };
    let jacket = CoolingJacket::new(
      profile, vec![section; points.len()], 160, 5.0e-6, grcop_84(),
      CoolantCorrelation::Taylor).unwrap();
    let supply = CoolantSupply {
      mass_flow: 9.5, temperature: 120.0, pressure: 2.5e7 };
    let solution = jacket.solve(
      &gas, &methane::<f32>().unwrap(), supply, FlowDirection::Counterflow)
      .unwrap();
    let rise = f64::from(solution.outlet().total_enthalpy)
      - f64::from(solution.inlet().total_enthalpy);
    assert_close(9.5 * rise, f64::from(solution.heat_load), 1.0e-5);
  }
}
