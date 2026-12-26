//! Performance over mixture ratio and chamber pressure.
//!
//! One point is a pure function of its arguments with fixed-size state, so a
//! CUDA kernel calls it once per thread. The map is the loop around it.
//! C++ twin: `Thermochemistry/PerformanceMap.h`.

use cosmos_numerical::field::RealField;

use super::effective_gamma::heat_capacity_ratio_for_thrust;
use super::equilibrium::CarbonPhase;
use super::reactants::PropellantStream;
use super::rocket_performance::{
  rocket_performance, ExpansionChemistry, NozzleExit};
use super::species::ThermodynamicTable;
use super::{SolutionStatus, ThermochemistryError};

/// What stays the same over a map.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineConcept<T: RealField>
{
  /// As it enters the chamber, pump work and preheating included.
  pub oxidizer: PropellantStream<T>,
  /// As it enters the chamber.
  pub fuel: PropellantStream<T>,
  /// Area ratio or exit pressure, the same at every point.
  pub nozzle_exit: NozzleExit<T>,
  /// Where reactions stop.
  pub chemistry: ExpansionChemistry,
  /// Whether soot may form.
  pub carbon_phase: CarbonPhase,
}

/// Ideal performance at one mixture ratio and chamber pressure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PerformancePoint<T: RealField>
{
  /// `Converged`, or why the results are NaN. The two arguments are kept.
  pub status: SolutionStatus,
  /// Oxidizer over fuel by mass.
  pub mixture_ratio: T,
  /// Pa.
  pub chamber_pressure: T,
  /// K.
  pub chamber_temperature: T,
  /// Gas in the chamber, kg/mol.
  pub chamber_molar_mass: T,
  /// m/s.
  pub characteristic_velocity: T,
  /// Thrust in vacuum over mass flow, m/s.
  pub vacuum_exhaust_velocity: T,
  /// Exit area over throat area.
  pub area_ratio: T,
  /// Pa.
  pub exit_pressure: T,
  /// The constant ratio that gives the same vacuum thrust coefficient, for
  /// `FlightEngine`. NaN where there is none: below an area ratio of 2, and for
  /// flow frozen from the throat sometimes up to 2.5.
  pub effective_heat_capacity_ratio: T,
}

impl<T: RealField> PerformancePoint<T>
{
  fn failed(
    status: SolutionStatus,
    mixture_ratio: T,
    chamber_pressure: T) -> Self
  {
    let none = T::zero() / T::zero();
    Self
    {
      status,
      mixture_ratio,
      chamber_pressure,
      chamber_temperature: none,
      chamber_molar_mass: none,
      characteristic_velocity: none,
      vacuum_exhaust_velocity: none,
      area_ratio: none,
      exit_pressure: none,
      effective_heat_capacity_ratio: none,
    }
  }
}

/// One point of a map: the body of a kernel.
pub fn performance_point<T: RealField>(
  table: &ThermodynamicTable<T>,
  concept: &EngineConcept<T>,
  mixture_ratio: T,
  chamber_pressure: T) -> PerformancePoint<T>
{
  let Ok(propellants) = PropellantStream::mixed(
    &concept.oxidizer, &concept.fuel, mixture_ratio) else
  {
    return PerformancePoint::failed(
      SolutionStatus::InvalidInput, mixture_ratio, chamber_pressure);
  };
  let performance = rocket_performance(
    table,
    &propellants,
    chamber_pressure,
    concept.nozzle_exit,
    concept.chemistry,
    concept.carbon_phase);
  if performance.status != SolutionStatus::Converged
  {
    return PerformancePoint::failed(
      performance.status, mixture_ratio, chamber_pressure);
  }
  PerformancePoint
  {
    status: performance.status,
    mixture_ratio,
    chamber_pressure,
    chamber_temperature: performance.chamber.temperature,
    chamber_molar_mass: performance.chamber.molar_mass,
    characteristic_velocity: performance.characteristic_velocity,
    vacuum_exhaust_velocity: performance.vacuum_exhaust_velocity,
    area_ratio: performance.exit.area_ratio,
    exit_pressure: performance.exit.state.pressure,
    effective_heat_capacity_ratio: heat_capacity_ratio_for_thrust(
      performance.vacuum_thrust_coefficient(), performance.exit.area_ratio),
  }
}

/// Fills `points` with every mixture ratio at the first chamber pressure, then
/// at the second, and so on. Its length must be the product of the two.
pub fn performance_map<T: RealField>(
  table: &ThermodynamicTable<T>,
  concept: &EngineConcept<T>,
  mixture_ratios: &[T],
  chamber_pressures: &[T],
  points: &mut [PerformancePoint<T>]) -> Result<(), ThermochemistryError>
{
  if points.len() != mixture_ratios.len() * chamber_pressures.len()
  {
    return Err(ThermochemistryError::MapSizeMismatch);
  }
  for (index, point) in points.iter_mut().enumerate()
  {
    *point = performance_point(
      table,
      concept,
      mixture_ratios[index % mixture_ratios.len()],
      chamber_pressures[index / mixture_ratios.len()]);
  }
  Ok(())
}

#[cfg(test)]
mod tests
{
  use super::*;
  use crate::liquid_engine::flight_engine::{
    engine_output, FlightEngine, FlightEngineParameters};
  use crate::liquid_engine::nozzle::separation::SeparationCriterion;

  fn methane_engine() -> EngineConcept<f64>
  {
    EngineConcept
    {
      oxidizer: PropellantStream::liquid_oxygen(),
      fuel: PropellantStream::liquid_methane(),
      nozzle_exit: NozzleExit::AreaRatio(40.0),
      chemistry: ExpansionChemistry::Shifting,
      carbon_phase: CarbonPhase::GasOnly,
    }
  }

  #[test]
  fn a_map_is_its_points_in_order()
  {
    let table = ThermodynamicTable::<f64>::new();
    let concept = methane_engine();
    let ratios = [2.8, 3.2, 3.6];
    let pressures = [1.0e7, 3.0e7];
    let blank = performance_point(&table, &concept, -1.0, 1.0e7);
    assert_eq!(blank.status, SolutionStatus::InvalidInput);
    let mut points = [blank; 6];
    performance_map(&table, &concept, &ratios, &pressures, &mut points)
      .unwrap();
    for (k, point) in points.iter().enumerate()
    {
      assert_eq!(point.mixture_ratio, ratios[k % 3]);
      assert_eq!(point.chamber_pressure, pressures[k / 3]);
      assert_eq!(*point, performance_point(
        &table, &concept, ratios[k % 3], pressures[k / 3]));
      assert_eq!(point.status, SolutionStatus::Converged);
      assert!((point.area_ratio / 40.0 - 1.0).abs() < 1.0e-11);
    }
    assert_eq!(
      performance_map(&table, &concept, &ratios, &pressures, &mut points[..5]),
      Err(ThermochemistryError::MapSizeMismatch));
    assert_eq!(performance_map(&table, &concept, &[], &pressures, &mut []),
      Ok(()));
  }

  #[test]
  fn the_optimum_lies_on_the_fuel_rich_side_of_the_hottest_gas()
  {
    // Light molecules are worth more than the last degrees: c* peaks first,
    // then the impulse, then the temperature, then stoichiometry at 3.99.
    let table = ThermodynamicTable::<f64>::new();
    let ratios: [f64; 41] = core::array::from_fn(|k| 2.4 + 0.05 * k as f64);
    let best = |value: fn(&PerformancePoint<f64>) -> f64| {
      let points = ratios.map(
        |ratio| performance_point(&table, &methane_engine(), ratio, 3.0e7));
      let mut index = 0;
      for k in 1..points.len()
      {
        if value(&points[k]) > value(&points[index]) { index = k; }
      }
      ratios[index]
    };
    let velocity = best(|point| point.characteristic_velocity);
    let impulse = best(|point| point.vacuum_exhaust_velocity);
    let temperature = best(|point| point.chamber_temperature);
    assert!((velocity - 2.95).abs() < 0.06, "{velocity}");
    assert!((impulse - 3.5).abs() < 0.06, "{impulse}");
    assert!((temperature - 3.8).abs() < 0.06, "{temperature}");
  }

  #[test]
  fn a_flight_engine_built_from_a_point_has_its_thrust_and_flow()
  {
    let table = ThermodynamicTable::<f64>::new();
    let point = performance_point(&table, &methane_engine(), 3.6, 3.0e7);
    let throat_area = 0.04;
    let engine = FlightEngine::new(FlightEngineParameters
    {
      design_chamber_pressure: point.chamber_pressure,
      throat_area,
      exit_area: throat_area * point.area_ratio,
      characteristic_velocity: point.characteristic_velocity,
      heat_capacity_ratio: point.effective_heat_capacity_ratio,
      thrust_coefficient_efficiency: 1.0,
      mixture_ratio: point.mixture_ratio,
      minimum_throttle: 0.4,
      maximum_throttle: 1.0,
      throttle_time_constant: 0.1,
      separation_criterion: SeparationCriterion::new(1.0, 1.0).unwrap(),
    }).unwrap();
    for ambient_pressure in [0.0, 101325.0]
    {
      let output =
        engine_output(&engine, point.chamber_pressure, ambient_pressure);
      let thrust = output.mass_flow * point.vacuum_exhaust_velocity
        - ambient_pressure * throat_area * point.area_ratio;
      assert!((output.thrust / thrust - 1.0).abs() < 1.0e-12);
      // What this constant ratio misses: the exit pressure, 5 % too high.
      let excess = output.exit_pressure / point.exit_pressure - 1.0;
      assert!((excess - 0.051).abs() < 1.0e-3, "{excess}");
      assert!(!output.separated);
    }
  }

  #[test]
  fn points_without_an_answer_say_why()
  {
    let table = ThermodynamicTable::<f64>::new();
    let concept = methane_engine();
    // Too lean to warm the liquid oxygen to the 300 K where the data begin.
    let lean = performance_point(&table, &concept, 1.0e3, 1.0e7);
    assert_eq!(lean.status, SolutionStatus::TemperatureBelowRange);
    assert!(lean.characteristic_velocity.is_nan());
    assert_eq!(lean.mixture_ratio, 1.0e3);
    let backwards = performance_point(&table, &concept, 3.6, -1.0);
    assert_eq!(backwards.status, SolutionStatus::InvalidInput);
  }

  #[test]
  fn an_expansion_without_a_constant_ratio_keeps_the_rest_of_its_point()
  {
    // Freezing at the throat takes thrust from the nozzle and not from c*, so
    // a short nozzle has a smaller thrust coefficient than gamma = 5/3 gives.
    let table = ThermodynamicTable::<f64>::new();
    let (shifting, frozen) =
      (ExpansionChemistry::Shifting, ExpansionChemistry::FrozenFromThroat);
    for (chemistry, area_ratio, has_a_ratio) in [
      (shifting, 1.9, false), (shifting, 2.0, true),
      (frozen, 2.0, false), (frozen, 3.0, true)]
    {
      let mut concept = methane_engine();
      concept.chemistry = chemistry;
      concept.nozzle_exit = NozzleExit::AreaRatio(area_ratio);
      let point = performance_point(&table, &concept, 2.6, 1.0e5);
      assert_eq!(point.status, SolutionStatus::Converged);
      assert!(point.vacuum_exhaust_velocity > 1.4 * 1.7e3);
      assert_eq!(
        point.effective_heat_capacity_ratio.is_finite(), has_a_ratio);
    }
  }
}
