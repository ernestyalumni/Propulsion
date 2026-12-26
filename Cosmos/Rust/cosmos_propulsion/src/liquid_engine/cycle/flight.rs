//! A balanced engine as a flight simulation needs it.
//!
//! The flight engine has one gas of constant properties. Its characteristic
//! velocity is the delivered one, and its heat capacity ratio is the one that
//! gives the vacuum thrust coefficient of the shifting expansion, so thrust
//! and mass flow in vacuum are those of the balance. Derivation:
//! `documents/derivations/EngineCycles.md` section 10. C++ twin:
//! `Cycle/Flight.h`.

use cosmos_numerical::field::RealField;

use super::super::flight_engine::{FlightEngine, FlightEngineParameters};
use super::super::nozzle::separation::SeparationCriterion;
use super::super::thermochemistry::effective_gamma::{
  constant_gamma_vacuum_thrust_coefficient, heat_capacity_ratio_for_thrust};
use super::engine::{EngineState, Performance};
use super::CycleError;

/// What a steady balance cannot tell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThrottleBehavior<T: RealField>
{
  /// Smallest and largest chamber pressure over that of the balance. A range
  /// quoted in thrust at sea level is another one:
  /// [`Performance::throttle_at_thrust_fraction`].
  pub minimum_throttle: T,
  pub maximum_throttle: T,
  /// First-order lag of the chamber pressure, s.
  pub time_constant: T,
  pub separation_criterion: SeparationCriterion<T>,
}

/// The flight engine of a balance, sized as `performance` is.
///
/// A gas generator engine is given its whole flow and whole vacuum thrust; the
/// back pressure on the small exhaust nozzle is left out, so its thrust at sea
/// level is `p_a A_exhaust` too large.
///
/// `NoConstantHeatCapacityRatio` if no constant ratio gives the thrust; the
/// main nozzle needs an area ratio of 2 or more.
pub fn flight_engine<T: RealField>(
  state: &EngineState<T>,
  performance: &Performance<T>,
  throttle: &ThrottleBehavior<T>)
  -> Result<FlightEngine<T>, CycleError<T>>
{
  let area_ratio = performance.exit_area / performance.throat_area;
  let coefficient = performance.ideal_vacuum_thrust_coefficient;
  let gamma = heat_capacity_ratio_for_thrust(coefficient, area_ratio);
  if !gamma.is_finite()
  {
    return Err(CycleError::NoConstantHeatCapacityRatio {
      vacuum_thrust_coefficient: coefficient, area_ratio });
  }
  let chamber_pressure = state.point.chamber_pressure;
  let force = chamber_pressure * performance.throat_area;
  let efficiency = performance.vacuum_thrust / force
    / constant_gamma_vacuum_thrust_coefficient(gamma, area_ratio);
  Ok(FlightEngine::new(FlightEngineParameters {
    design_chamber_pressure: chamber_pressure,
    throat_area: performance.throat_area,
    exit_area: performance.exit_area,
    characteristic_velocity: force / performance.mass_flow,
    heat_capacity_ratio: gamma,
    thrust_coefficient_efficiency: efficiency,
    mixture_ratio: state.point.mixture_ratio,
    minimum_throttle: throttle.minimum_throttle,
    maximum_throttle: throttle.maximum_throttle,
    throttle_time_constant: throttle.time_constant,
    separation_criterion: throttle.separation_criterion,
  })?)
}

#[cfg(test)]
mod tests
{
  use super::*;
  use super::super::super::flight_engine::engine_output;
  use super::super::design_balance::{design_balance, sized_for_thrust};
  use super::super::test_support::{
    engine, full_flow, gas_generator, Materials};

  fn throttle() -> ThrottleBehavior<f64>
  {
    ThrottleBehavior {
      minimum_throttle: 0.4,
      maximum_throttle: 1.0,
      time_constant: 0.2,
      separation_criterion: SeparationCriterion::stark(),
    }
  }

  #[test]
  fn the_flight_engine_has_the_thrust_and_flow_of_the_balance()
  {
    let materials = Materials::new();
    for cycle in [full_flow(), gas_generator()]
    {
      let engine = engine(materials.methane_engine(cycle));
      let unit = design_balance(&engine, 1.0e7).unwrap();
      let (state, performance) =
        sized_for_thrust(&engine, &unit, 1.0e6, 0.0).unwrap();
      let flight = flight_engine(&state, &performance, &throttle()).unwrap();
      let vacuum = engine_output(&flight, 1.0e7, 0.0);
      assert!((vacuum.thrust / 1.0e6 - 1.0).abs() < 1.0e-9);
      assert!((vacuum.mass_flow / performance.mass_flow - 1.0).abs() < 1.0e-12);
      // The ambient pressure acts on the main exit alone in flight.
      let ambient = 2.0e4;
      let low = engine_output(&flight, 1.0e7, ambient);
      assert!(!low.separated);
      let exhaust =
        performance.turbine_exhaust.map_or(0.0, |exhaust| exhaust.exit_area);
      let difference = low.thrust - performance.thrust(ambient);
      assert!((difference - ambient * exhaust).abs() < 1.0e-3);
      assert_eq!(flight.mixture_ratio, 3.6);
    }
  }

  #[test]
  fn a_share_of_the_thrust_is_a_larger_share_of_the_chamber_pressure()
  {
    let materials = Materials::new();
    let engine = engine(materials.methane_engine(full_flow()));
    let unit = design_balance(&engine, 1.0e7).unwrap();
    let (state, performance) =
      sized_for_thrust(&engine, &unit, 1.0e6, 0.0).unwrap();
    let flight = flight_engine(&state, &performance, &throttle()).unwrap();
    let ambient = 1.0e4;
    let full = engine_output(&flight, 1.0e7, ambient).thrust;
    for fraction in [0.4, 0.7, 1.0]
    {
      let throttle =
        performance.throttle_at_thrust_fraction(fraction, ambient);
      let part = engine_output(&flight, throttle * 1.0e7, ambient);
      assert!(!part.separated);
      assert!((part.thrust / full / fraction - 1.0).abs() < 1.0e-9);
      assert!(throttle >= fraction * (1.0 - 1.0e-15));
      // in vacuum the two shares are one
      let same = performance.throttle_at_thrust_fraction(fraction, 0.0);
      assert!((same - fraction).abs() < 1.0e-15);
    }
  }

  #[test]
  fn a_nozzle_without_a_constant_ratio_is_named()
  {
    let materials = Materials::new();
    let mut given = materials.methane_engine(full_flow());
    given.nozzle.area_ratio = 1.5;
    let engine = engine(given);
    let state = design_balance(&engine, 5.0e6).unwrap();
    let performance = engine.performance(&state).unwrap();
    assert!(matches!(
      flight_engine(&state, &performance, &throttle()),
      Err(CycleError::NoConstantHeatCapacityRatio { .. })));
    let mut slow = throttle();
    slow.time_constant = 0.0;
    given.nozzle.area_ratio = 20.0;
    let engine = super::super::test_support::engine(given);
    let performance = engine.performance(&state).unwrap();
    assert!(matches!(
      flight_engine(&state, &performance, &slow),
      Err(CycleError::FlightEngine(_))));
  }
}
