//! The march of a coolant through the channels of a thrust chamber (note,
//! sections 8 to 10).
//!
//! Trapezoidal rule for the total enthalpy and the pressure of the coolant,
//! with the balance of the wall solved at each station. The heat load is the
//! same sum that raises the enthalpy, so energy is kept to rounding on any mesh.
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

/// Repetitions of a step. Chosen: enough for a coolant at Mach 0.9, where each
/// removes a fifth of the error.
const MAXIMUM_STEP_ITERATIONS: usize = 100;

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

  /// The station `i` that follows `before` in the direction of the coolant after
  /// `step` m of wall, and the heat in W that the coolant takes up between them.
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
  use crate::liquid_engine::propellants::substances::methane;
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

  /// Heat load, pressure drop and hottest wall converge with the square of the
  /// step for the real fluid, because every corner is a station.
  #[test]
  fn march_is_of_second_order()
  {
    let methane = methane::<f64>().unwrap();
    let results: Vec<[f64; 3]> = [8, 16, 32].iter().map(|panels|
    {
      let (jacket, gas, supply) = methane_case(*panels);
      let solution = jacket
        .solve(&gas, &methane, supply, FlowDirection::Counterflow).unwrap();
      [
        solution.heat_load, solution.pressure_drop(),
        solution.stations[3 * panels].gas_side_wall_temperature]
    }).collect();
    for quantity in 0..3
    {
      let difference = |i: usize|
        results[i][quantity] - results[i + 1][quantity];
      let ratio = difference(0) / difference(1);
      assert!((ratio - 4.0).abs() < 0.4, "{quantity}: {ratio}");
    }
  }
}
