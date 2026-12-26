//! Raptor as a flight engine: from thrust, specific impulse, chamber pressure
//! and exit diameter to the throat, the efficiency and one heat capacity ratio.
//! Note, section 3.
//!
//! C++ twin: `Flight/Starship/Raptor.h`.

use cosmos_numerical::field::RealField;
use cosmos_propulsion::liquid_engine::flight_engine::{
  FlightEngine, FlightEngineParameters};
use cosmos_propulsion::liquid_engine::nozzle::separation::SeparationCriterion;
use cosmos_propulsion::liquid_engine::thermochemistry::effective_gamma::
  heat_capacity_ratio_for_thrust;

use super::data::{RaptorData, STANDARD_GRAVITY};
use super::StarshipError;

/// What the published numbers of an engine imply together.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RaptorClosure<T>
{
  /// At full throttle, kg/s.
  pub mass_flow: T,
  /// Delivered, m/s.
  pub characteristic_velocity: T,
  /// m^2.
  pub throat_area: T,
  /// m^2.
  pub exit_area: T,
  /// Delivered over ideal thrust coefficient in vacuum, equation (3.4).
  pub thrust_coefficient_efficiency: T,
  /// Of the calorically perfect gas with the ideal thrust coefficient of the
  /// reacting one.
  pub heat_capacity_ratio: T,
}

impl<T: RealField> RaptorClosure<T>
{
  /// Equations (3.1) to (3.5). Fails when a number is not positive, when the
  /// exit is smaller than twice the throat, or when the engine would be better
  /// than ideal.
  pub fn new(data: &RaptorData<T>) -> Result<Self, StarshipError>
  {
    let positive = [
      data.vacuum_thrust, data.vacuum_specific_impulse, data.exit_diameter,
      data.chamber_pressure, data.ideal_characteristic_velocity,
      data.characteristic_velocity_efficiency,
      data.ideal_vacuum_thrust_coefficient];
    if positive.iter().any(|&x| !(x > T::zero()) || !x.is_finite())
    {
      return Err(StarshipError::NonPositiveEngineData);
    }
    let mass_flow = data.vacuum_thrust
      / (T::from_f64(STANDARD_GRAVITY) * data.vacuum_specific_impulse);
    let characteristic_velocity = data.characteristic_velocity_efficiency
      * data.ideal_characteristic_velocity;
    let throat_area =
      mass_flow * characteristic_velocity / data.chamber_pressure;
    let exit_area = T::from_f64(0.25) * T::pi()
      * data.exit_diameter * data.exit_diameter;
    let thrust_coefficient_efficiency = data.vacuum_thrust
      / (data.chamber_pressure * throat_area
        * data.ideal_vacuum_thrust_coefficient);
    if data.characteristic_velocity_efficiency > T::one()
      || thrust_coefficient_efficiency > T::one()
    {
      return Err(StarshipError::EngineBetterThanIdeal);
    }
    let heat_capacity_ratio = heat_capacity_ratio_for_thrust(
      data.ideal_vacuum_thrust_coefficient, exit_area / throat_area);
    if !heat_capacity_ratio.is_finite()
    {
      return Err(StarshipError::NoHeatCapacityRatio);
    }
    Ok(Self
    {
      mass_flow,
      characteristic_velocity,
      throat_area,
      exit_area,
      thrust_coefficient_efficiency,
      heat_capacity_ratio,
    })
  }
}

/// The engine for flight. `throttle_time_constant` in s; the separation law is
/// Stark's, made for thrust-optimized and truncated ideal nozzles like these.
pub fn raptor_flight_engine<T: RealField>(
  data: &RaptorData<T>,
  throttle_time_constant: T) -> Result<FlightEngine<T>, StarshipError>
{
  let closure = RaptorClosure::new(data)?;
  FlightEngine::new(FlightEngineParameters
  {
    design_chamber_pressure: data.chamber_pressure,
    throat_area: closure.throat_area,
    exit_area: closure.exit_area,
    characteristic_velocity: closure.characteristic_velocity,
    heat_capacity_ratio: closure.heat_capacity_ratio,
    thrust_coefficient_efficiency: closure.thrust_coefficient_efficiency,
    mixture_ratio: data.mixture_ratio,
    minimum_throttle: data.minimum_throttle,
    maximum_throttle: T::one(),
    throttle_time_constant,
    separation_criterion: SeparationCriterion::stark(),
  })
  .map_err(StarshipError::Engine)
}

#[cfg(test)]
mod tests
{
  use super::*;
  use super::super::data::{SEA_LEVEL_PRESSURE, TONNE_FORCE};
  use cosmos_propulsion::liquid_engine::flight_engine::engine_output;
  use cosmos_propulsion::liquid_engine::thermochemistry::equilibrium::
    CarbonPhase;
  use cosmos_propulsion::liquid_engine::thermochemistry::reactants::
    PropellantStream;
  use cosmos_propulsion::liquid_engine::thermochemistry::rocket_performance::{
    rocket_performance, ExpansionChemistry, NozzleExit};
  use cosmos_propulsion::liquid_engine::thermochemistry::species::
    ThermodynamicTable;

  /// Enthalpy of oxygen at 70 K and 6 bar and of methane at 95 K and 6 bar less
  /// that of the liquids at their normal boiling points, J/kg: CoolProp 8.1.0.
  /// All power of the pumps comes from the same propellants, and the heat of
  /// the cooling jacket returns to the chamber, so nothing else is added.
  const TANK_ENTHALPIES: [f64; 2] = [-33_695.0, -56_344.0];

  /// The ideal c*, vacuum thrust coefficient and vacuum specific impulse.
  fn thermochemistry(data: &RaptorData<f64>, area_ratio: f64) -> [f64; 3]
  {
    let propellants = PropellantStream::mixed(
      &PropellantStream::liquid_oxygen()
        .with_added_enthalpy(TANK_ENTHALPIES[0]),
      &PropellantStream::liquid_methane()
        .with_added_enthalpy(TANK_ENTHALPIES[1]),
      data.mixture_ratio).unwrap();
    let ideal = rocket_performance(
      &ThermodynamicTable::new(), &propellants, data.chamber_pressure,
      NozzleExit::AreaRatio(area_ratio), ExpansionChemistry::Shifting,
      CarbonPhase::GasOnly);
    [
      ideal.characteristic_velocity,
      ideal.vacuum_thrust_coefficient(),
      ideal.vacuum_specific_impulse(),
    ]
  }

  fn engines() -> [RaptorData<f64>; 2]
  {
    [RaptorData::sea_level(), RaptorData::vacuum()]
  }

  /// The data hold two numbers from `thermochemistry`, rounded to five figures.
  #[test]
  fn the_engine_constants_are_those_of_thermochemistry()
  {
    for data in engines()
    {
      let closure = RaptorClosure::new(&data).unwrap();
      let [velocity, coefficient, impulse] =
        thermochemistry(&data, closure.exit_area / closure.throat_area);
      assert!((velocity - data.ideal_characteristic_velocity).abs() < 0.06);
      assert!(
        (coefficient - data.ideal_vacuum_thrust_coefficient).abs() < 6.0e-5);
      // The two efficiencies multiply to that of the specific impulse.
      let efficiency = data.characteristic_velocity_efficiency
        * closure.thrust_coefficient_efficiency;
      assert!((data.vacuum_specific_impulse / impulse / efficiency - 1.0).abs()
        < 1.0e-4);
    }
  }

  #[test]
  fn the_flight_engine_gives_back_the_published_thrusts()
  {
    let [sea_level, vacuum] = engines();
    for (data, pressure, tonnes_force) in [
      (sea_level, SEA_LEVEL_PRESSURE, 250.0), (vacuum, 0.0, 275.0)]
    {
      let engine = raptor_flight_engine(&data, 0.2).unwrap();
      let output = engine_output(&engine, data.chamber_pressure, pressure);
      assert!(!output.separated);
      assert!((output.thrust / (tonnes_force * TONNE_FORCE) - 1.0).abs()
        < 1.0e-8);
      let in_vacuum = engine_output(&engine, data.chamber_pressure, 0.0);
      assert!((in_vacuum.thrust / in_vacuum.mass_flow / STANDARD_GRAVITY
        - data.vacuum_specific_impulse).abs() < 1.0e-9);
    }
  }

  /// 350 bar with 269 tf at sea level, the only published pair: with the throat
  /// of the closure, equation (3.6). The delivered C_F changes with chamber
  /// pressure by less than 0.1 % through chemistry, which is ignored.
  #[test]
  fn the_chamber_pressure_agrees_with_the_test_at_350_bar()
  {
    let [data, _] = engines();
    let engine = raptor_flight_engine(&data, 0.2).unwrap();
    let thrust = engine_output(&engine, 350.0e5, SEA_LEVEL_PRESSURE).thrust;
    assert!((thrust / TONNE_FORCE - 269.0).abs() < 0.05, "{thrust}");
  }

  /// 40 % of the thrust at sea level, and in vacuum.
  #[test]
  fn the_least_throttle_is_that_of_2020()
  {
    let [sea_level, vacuum] = engines();
    for (data, pressure, full) in [
      (sea_level, SEA_LEVEL_PRESSURE, 250.0), (vacuum, 0.0, 275.0)]
    {
      let engine = raptor_flight_engine(&data, 0.2).unwrap();
      let output = engine_output(
        &engine, data.minimum_throttle * data.chamber_pressure, pressure);
      assert!(!output.separated);
      assert!((output.thrust / TONNE_FORCE / full - 0.4).abs() < 3.0e-4);
    }
  }

  /// The vacuum engine is assumed to have the throat of the other.
  #[test]
  fn both_engines_have_one_throat()
  {
    let [a, b] =
      engines().map(|data| RaptorClosure::new(&data).unwrap().throat_area);
    assert!((a / b - 1.0).abs() < 5.0e-4, "{a} {b}");
  }

  /// With the efficiency of the sea-level engine the vacuum engine would reach
  /// 369.6 s, not the 375 s of the data and still less the 380 s of 2021: the
  /// checks of the research with Cantera 3.2.0 gave the same number.
  #[test]
  fn the_vacuum_engine_is_taken_to_be_the_better_one()
  {
    let [sea_level, vacuum] = engines();
    let closure = RaptorClosure::new(&sea_level).unwrap();
    let area = 0.25 * core::f64::consts::PI * vacuum.exit_diameter.powi(2);
    let [_, _, impulse] =
      thermochemistry(&vacuum, area / closure.throat_area);
    let same_efficiency = impulse * closure.thrust_coefficient_efficiency
      * sea_level.characteristic_velocity_efficiency;
    assert!((same_efficiency - 369.6).abs() < 0.3, "{same_efficiency}");
  }

  #[test]
  fn numbers_that_contradict_each_other_are_refused()
  {
    let data = RaptorData::<f64>::sea_level();
    // 380 s at sea level conditions of the throat: better than equilibrium.
    let too_good = RaptorData { vacuum_specific_impulse: 380.0, ..data };
    assert_eq!(
      RaptorClosure::new(&too_good), Err(StarshipError::EngineBetterThanIdeal));
    let in_bar = RaptorData { chamber_pressure: f64::NAN, ..data };
    assert_eq!(
      RaptorClosure::new(&in_bar), Err(StarshipError::NonPositiveEngineData));
    let no_expansion = RaptorData { exit_diameter: 0.3, ..data };
    assert_eq!(
      RaptorClosure::new(&no_expansion),
      Err(StarshipError::NoHeatCapacityRatio));
  }
}
