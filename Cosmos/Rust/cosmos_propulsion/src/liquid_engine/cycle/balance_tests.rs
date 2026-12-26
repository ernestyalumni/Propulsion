//! The balance as a whole: conservation, limits, trends and refusals.
//!
//! The numbers of the tests are those of `test_support`; the list of
//! properties is section 11 of `documents/derivations/EngineCycles.md`.

use super::super::propellants::substances::parahydrogen;
use super::super::propellants::PropellantError;
use super::super::thermochemistry::equilibrium::CarbonPhase;
use super::super::thermochemistry::reactants::PropellantStream;
use super::super::thermochemistry::rocket_performance::{
  rocket_performance, ExpansionChemistry, NozzleExit};
use super::super::thermochemistry::species::Species;
use super::components::{
  Efficiencies, JacketHeat, PressureLoss, PressureLosses};
use super::design_balance::{
  design_balance, required_tank_pressures, sized_for_thrust, DesignEquations};
use super::engine::{
  Cycle, Engine, EngineSpecification, EngineState, MainNozzle};
use super::highest_pressure::{highest_chamber_pressure, Bound};
use super::network::{network, ComponentName, StationName};
use super::propellant_feed::{PropellantFeed, PumpDuty};
use super::shaft_limit::ClosedShaft;
use super::test_support::{
  engine, expander, full_flow, gas_generator, pumped_cycles, Materials};
use super::{CycleError, Drive};

/// Every pumped cycle with a jacket heat that suits it: an expander lives on
/// it.
fn specifications(materials: &Materials) -> Vec<EngineSpecification<'_, f64>>
{
  pumped_cycles().into_iter().map(|cycle|
  {
    let mut specification = materials.methane_engine(cycle);
    if matches!(cycle, Cycle::Expander { .. })
    {
      specification.jacket_heat.per_propellant = 2.6e5;
    }
    specification
  }).collect()
}

fn is_closed(engine: &Engine<'_, f64>) -> bool
{
  !matches!(engine.specification().cycle, Cycle::GasGenerator { .. })
}

/// Enthalpy of a kilogram of both propellants in their tanks.
fn tank_enthalpy(engine: &Engine<'_, f64>) -> f64
{
  let given = engine.specification();
  let ratio = given.mixture_ratio;
  (ratio * given.oxidizer.tank_enthalpy() + given.fuel.tank_enthalpy())
    / (1.0 + ratio)
}

fn near(a: f64, b: f64, tolerance: f64)
{
  assert!((a - b).abs() <= tolerance * b.abs(), "{a} is not {b}");
}

#[test]
fn mass_energy_and_oxidizer_are_conserved_in_every_component()
{
  let materials = Materials::new();
  for specification in specifications(&materials)
  {
    let engine = engine(specification);
    let state = design_balance(&engine, 9.0e6).unwrap();
    let parts = network(&engine, &state);
    let station = |name| *parts.station(name).unwrap();
    // the size of the terms: all power on the shafts of 1 kg/s
    let scale = state.pump_power() + state.jacket_heat_flow;
    for part in &parts.components
    {
      let outlet = station(part.outlet);
      let (mut mass, mut energy, mut oxidizer) =
        (0.0, part.shaft_power + part.heat_flow, 0.0);
      for &(from, flow) in &part.inflows
      {
        let from = station(from);
        assert!(flow > 0.0 && flow <= from.mass_flow * (1.0 + 1.0e-14));
        mass += flow;
        energy += flow * from.specific_enthalpy;
        oxidizer += flow * from.oxidizer_fraction;
        // only pumps raise the pressure; the main chamber is a stagnation
        // pressure, 1.0 of that at the face here
        let is_pump = matches!(part.name, ComponentName::OxidizerPump
          | ComponentName::FuelPump | ComponentName::KickPump);
        assert!(is_pump || from.pressure > outlet.pressure, "{part:?}");
      }
      let out = outlet.mass_flow * outlet.specific_enthalpy;
      assert!((mass - outlet.mass_flow).abs() < 1.0e-14, "{part:?}");
      assert!((energy - out).abs() < 1.0e-9 * scale, "{part:?}");
      let out = outlet.mass_flow * outlet.oxidizer_fraction;
      assert!((oxidizer - out).abs() < 1.0e-14, "{part:?}");
    }
    // the shafts: powers of all components add to nothing
    let shafts: f64 =
      parts.components.iter().map(|part| part.shaft_power).sum();
    assert!(shafts.abs() < 1.0e-9 * scale, "{shafts}");
    // what leaves the tanks leaves through nozzles, and with its energy
    let exhaust = parts.station(StationName::TurbineOutlet(
      Drive::GasGenerator)).map_or((0.0, 0.0), |exhaust|
        (exhaust.mass_flow, exhaust.mass_flow * exhaust.specific_enthalpy));
    let chamber = station(StationName::ThrustChamber);
    near(chamber.mass_flow + exhaust.0, 1.0, 1.0e-14);
    near(
      chamber.mass_flow * chamber.specific_enthalpy + exhaust.1,
      tank_enthalpy(&engine), 1.0e-10);
  }
}

#[test]
fn the_fuel_leaves_the_jacket_with_what_its_pump_gave_less_the_losses()
{
  // In every one of these engines the way through the jacket sets the pressure
  // behind the fuel pump: jacket 12 %, line 2 % and 0.5 bar.
  let materials = Materials::new();
  for specification in specifications(&materials)
  {
    let engine = engine(specification);
    let state = design_balance(&engine, 9.0e6).unwrap();
    let behind_jacket = network(&engine, &state)
      .station(StationName::JacketOutlet).unwrap().pressure;
    near(
      1.02 * 1.12 * behind_jacket + 5.0e4,
      state.point.fuel_discharge_pressure, 1.0e-12);
  }
}

#[test]
fn turbine_temperatures_are_met_and_every_shaft_is_in_balance()
{
  let materials = Materials::new();
  for specification in specifications(&materials)
  {
    let engine = engine(specification);
    let state = design_balance(&engine, 9.0e6).unwrap();
    for turbine in state.turbines()
    {
      assert!(turbine.surplus().abs() < 1.0e-9, "{turbine:?}");
      let expected = match (engine.specification().cycle, turbine.drive)
      {
        (Cycle::Expander { .. }, _) => turbine.inlet.temperature,
        (Cycle::GasGenerator { .. }, _) => 900.0,
        (_, Drive::OxidizerRich) => 750.0,
        _ => 850.0,
      };
      near(turbine.inlet.temperature, expected, 1.0e-9);
      assert!(turbine.outlet.specific_entropy
        > turbine.inlet.specific_entropy);
    }
  }
}

#[test]
fn a_closed_cycle_has_the_specific_impulse_of_its_chamber_alone()
{
  // Pump work and jacket heat go around inside the engine, so the nozzle sees
  // the enthalpy of the tanks, whatever the cycle.
  let materials = Materials::new();
  let mut impulses = Vec::new();
  for specification in specifications(&materials)
  {
    let engine = engine(specification);
    if !is_closed(&engine)
    {
      continue;
    }
    let state = design_balance(&engine, 9.0e6).unwrap();
    let performance = engine.performance(&state).unwrap();
    impulses.push(performance.specific_impulse(0.0));
    near(
      performance.specific_impulse(0.0),
      performance.chamber_vacuum_specific_impulse(), 1.0e-14);
  }
  // The chamber alone, from tank liquids, calculated without the engine.
  let given = materials.methane_engine(full_flow());
  let mixture = PropellantStream::mixed(
    &given.oxidizer.stream_at(given.oxidizer.tank_enthalpy()),
    &given.fuel.stream_at(given.fuel.tank_enthalpy()), 3.6).unwrap();
  let alone = rocket_performance(
    &materials.table, &mixture, 9.0e6, NozzleExit::AreaRatio(40.0),
    ExpansionChemistry::Shifting, CarbonPhase::GasOnly);
  let expected = alone.vacuum_specific_impulse() * 0.98 * 0.98;
  assert_eq!(impulses.len(), 4);
  for impulse in impulses
  {
    near(impulse, expected, 1.0e-9);
  }
}

#[test]
fn a_gas_generator_loses_what_its_exhaust_does_not_give()
{
  let materials = Materials::new();
  let engine = engine(materials.methane_engine(gas_generator()));
  let mut last = 0.0_f64;
  for pressure in [5.0e6, 1.0e7, 2.0e7]
  {
    let state = design_balance(&engine, pressure).unwrap();
    let performance = engine.performance(&state).unwrap();
    let exhaust = performance.turbine_exhaust.unwrap();
    let share = state.point.generator_fraction;
    let chamber = performance.chamber_vacuum_exhaust_velocity;
    // mean over the two streams
    let mean =
      (1.0 - share) * chamber + share * exhaust.vacuum_exhaust_velocity;
    near(performance.vacuum_thrust / performance.mass_flow, mean, 1.0e-13);
    // the exhaust nozzle has an efficiency of its own
    let Cycle::GasGenerator {
      gas_temperature, turbine_pressure_ratio, generator_pressure_ratio,
      exhaust_area_ratio, exhaust_efficiency } = engine.specification().cycle
    else
    {
      unreachable!()
    };
    let perfect = self::engine(materials.methane_engine(Cycle::GasGenerator {
      gas_temperature, turbine_pressure_ratio, generator_pressure_ratio,
      exhaust_area_ratio, exhaust_efficiency: 1.0 }));
    let ideal = perfect.performance(&state).unwrap().turbine_exhaust.unwrap();
    near(
      exhaust.vacuum_exhaust_velocity / ideal.vacuum_exhaust_velocity,
      exhaust_efficiency, 1.0e-14);
    near(exhaust.exit_area / exhaust.throat_area, exhaust_area_ratio, 1.0e-14);
    near(
      performance.vacuum_thrust - performance.thrust(2.0e4),
      2.0e4 * (performance.exit_area + exhaust.exit_area), 1.0e-9);

    // The share by hand: incompressible pumps, constant heat capacity.
    let turbine = state.fuel_rich.unwrap();
    let work = |feed: &PropellantFeed<'_, f64>, to: f64, efficiency: f64|
      (to - 4.0e5) / (feed.tank().density * efficiency);
    let given = engine.specification();
    let pumps = (3.6 * work(
      &given.oxidizer, state.point.oxidizer_discharge_pressure, 0.78)
      + work(&given.fuel, state.point.fuel_discharge_pressure, 0.76)) / 4.6;
    let gamma = 0.5 * (turbine.inlet.isentropic_exponent
      + turbine.outlet.isentropic_exponent);
    let kappa = (gamma - 1.0) / gamma;
    let constant = turbine.outlet.pressure
      / (turbine.outlet.density * turbine.outlet.temperature);
    let gas = 0.79 * constant / kappa * 900.0 * (1.0 - 15.0_f64.powf(-kappa));
    near(share, pumps / gas, 0.08);

    // Sutton Table 6-6 and section 6.6: 1 to 7 % of the flow, and a chamber
    // 0.5 to 4 % above its engine. Without the jacket the chamber would have
    // the enthalpy of the tanks; the pumps of another gas have given it more.
    let loss = 1.0 - mean / chamber;
    assert!(share > last && share < 0.07);
    assert!(loss > 0.0 && loss < 0.04);
    assert!(state.chamber.mixture_ratio > 3.6);
    last = share;
  }
}

#[test]
fn each_machine_has_its_own_efficiency()
{
  // Ideal work over real work of every pump, and real over ideal of every
  // turbine, at a state where all five differ.
  let materials = Materials::new();
  for mut given in specifications(&materials)
  {
    given.efficiencies = Efficiencies {
      oxidizer_pump: 0.81,
      fuel_pump: 0.72,
      kick_pump: 0.63,
      oxidizer_rich_turbine: 0.84,
      fuel_rich_turbine: 0.75,
    };
    let state = design_balance(&engine(given), 6.0e6).unwrap();
    let share = |pump: &PumpDuty<f64>|
      pump.isentropic_work / pump.specific_work;
    near(share(&state.oxidizer_pump), 0.81, 1.0e-14);
    near(share(&state.fuel_pump), 0.72, 1.0e-14);
    if let Some(kick) = &state.kick_pump
    {
      near(share(kick), 0.63, 1.0e-14);
    }
    let perfect = Efficiencies::ideal();
    let mut same = given;
    same.efficiencies.oxidizer_rich_turbine = perfect.oxidizer_rich_turbine;
    same.efficiencies.fuel_rich_turbine = perfect.fuel_rich_turbine;
    let ideal = engine(same).evaluate(&state.point).unwrap();
    for (turbine, ideal) in state.turbines().zip(ideal.turbines())
    {
      let expected =
        if turbine.drive == Drive::OxidizerRich { 0.84 } else { 0.75 };
      near(turbine.specific_work() / ideal.specific_work(), expected, 1.0e-9);
    }
  }
}

#[test]
fn a_lossless_engine_needs_the_least_pressure()
{
  let materials = Materials::new();
  let real = engine(materials.methane_engine(full_flow()));
  let mut specification = materials.methane_engine(full_flow());
  specification.efficiencies = Efficiencies::ideal();
  specification.pressure_losses = PressureLosses::none();
  specification.jacket_heat = JacketHeat::none();
  let ideal = engine(specification);
  let state = design_balance(&ideal, 2.0e7).unwrap();
  let (rich, lean) = (state.oxidizer_rich.unwrap(), state.fuel_rich.unwrap());
  let highest = rich.inlet.pressure.max(lean.inlet.pressure);
  // nothing lies between a pump and the higher of the two burners
  near(state.point.oxidizer_discharge_pressure, highest, 1.0e-15);
  near(state.point.fuel_discharge_pressure, highest, 1.0e-15);
  near(rich.outlet.pressure, 2.0e7, 1.0e-15);
  for turbine in state.turbines()
  {
    near(
      turbine.outlet.specific_entropy, turbine.inlet.specific_entropy, 1.0e-9);
  }
  let lossy = design_balance(&real, 2.0e7).unwrap();
  assert!(lossy.point.fuel_discharge_pressure
    > 1.3 * state.point.fuel_discharge_pressure);
}

#[test]
fn without_a_load_the_pressure_ratio_goes_to_one()
{
  // For a small chamber pressure the loading of the shaft A vanishes and with
  // it ln(pi) = (A - b)/kappa: the full model must meet the closed form that
  // has constant properties.
  let materials = Materials::new();
  let mut specification = materials.methane_engine(full_flow());
  specification.pressure_losses = PressureLosses::none();
  specification.jacket_heat = JacketHeat::none();
  let engine = engine(specification);
  let mut last = f64::INFINITY;
  for pressure in [2.0e7, 4.0e6, 1.0e6]
  {
    let state = design_balance(&engine, pressure).unwrap();
    let turbine = state.oxidizer_rich.unwrap();
    let gas = &turbine.inlet;
    let kappa = 1.0 - 1.0 / gas.isentropic_exponent;
    let constant = gas.pressure / (gas.density * gas.temperature);
    let largest = 0.8 * constant / kappa * gas.temperature;
    // The pump works against the higher burner pressure of the other side.
    let lift = state.point.oxidizer_discharge_pressure / gas.pressure;
    let per_gas = state.flows.oxidizer
      / (turbine.mass_flow * state.oxidizer_pump.mean_density() * 0.78);
    let shaft = ClosedShaft::new(
      kappa, per_gas * 4.0e5 / largest).unwrap();
    let ratio = shaft
      .pressure_ratio(per_gas * pressure * lift / largest).unwrap().unwrap();
    let error = (ratio.ln() / turbine.pressure_ratio().ln() - 1.0).abs();
    assert!(error < last, "{error}");
    last = error;
  }
  assert!(last < 2.0e-3, "{last}");
}

#[test]
fn flows_and_powers_are_proportional_to_thrust()
{
  let materials = Materials::new();
  for cycle in [gas_generator(), full_flow()]
  {
    let engine = engine(materials.methane_engine(cycle));
    let unit = design_balance(&engine, 1.0e7).unwrap();
    let (state, performance) =
      sized_for_thrust(&engine, &unit, 2.0e6, 1.0e5).unwrap();
    near(performance.thrust(1.0e5), 2.0e6, 1.0e-12);
    let factor = state.point.mass_flow;
    near(state.pump_power(), factor * unit.pump_power(), 1.0e-12);
    near(
      state.chamber.specific_enthalpy, unit.chamber.specific_enthalpy, 1.0e-12);
    // p_c A_t = m c*
    near(
      1.0e7 * performance.throat_area,
      state.chamber.mass_flow * performance.characteristic_velocity, 1.0e-14);
    assert!(sized_for_thrust(&engine, &unit, -1.0, 0.0).is_err());
    // an ambient pressure that takes more than all thrust
    assert!(sized_for_thrust(&engine, &unit, 2.0e6, 1.0e8).is_err());
  }
}

#[test]
fn the_estimate_starts_near_every_solution()
{
  // From a hand calculation to the balance without a detour, over a factor of
  // ten in chamber pressure up to nine tenths of the limit of the cycle.
  let materials = Materials::new();
  let highest = [3.0e7, 1.1e7, 3.4e7, 2.4e7, 3.6e7];
  for (specification, highest) in
    specifications(&materials).into_iter().zip(highest)
  {
    let engine = engine(specification);
    let equations = DesignEquations::new(&engine);
    for share in [0.1, 0.3, 0.7, 1.0]
    {
      let pressure = share * highest;
      let start = equations.start(pressure).unwrap();
      let (solution, _) = equations.solve_at(pressure, &start).unwrap();
      for (estimate, found) in start.iter().zip(&solution.unknowns)
      {
        let error = (estimate - found).abs();
        assert!(error < 0.6, "{} {pressure}: {error}", start.len());
      }
      assert!(solution.iterations < 20);
    }
  }
}

fn balance_error(engine: &Engine<'_, f64>, pressure: f64) -> CycleError<f64>
{
  design_balance(engine, pressure).unwrap_err()
}

#[test]
fn above_the_highest_chamber_pressure_the_reason_is_named()
{
  let materials = Materials::new();
  let engine = engine(materials.methane_engine(
    Cycle::FuelRichStaged { gas_temperature: 850.0 }));
  let limit = highest_chamber_pressure(&engine, None).unwrap();
  assert_eq!(limit.bound, Bound::TurbinePower(Drive::FuelRich));
  let highest = limit.chamber_pressure;
  // a little below there is a balance, with nearly the same pressure ratio
  let below = design_balance(&engine, highest * (1.0 - 1.0e-4)).unwrap();
  let ratio = |state: &EngineState<f64>|
    state.fuel_rich.unwrap().pressure_ratio();
  assert!(ratio(&below) < ratio(&limit.state));
  assert!(ratio(&below) > 0.9 * ratio(&limit.state));
  match balance_error(&engine, highest * 1.001)
  {
    CycleError::PowerLimit { highest: found, drive, .. } =>
    {
      near(found, highest, 1.0e-6);
      assert_eq!(drive, Drive::FuelRich);
    }
    other => panic!("{other:?}"),
  }
}

#[test]
fn past_the_limit_more_turbine_pressure_lowers_the_chamber_pressure()
{
  // Independent of the search: at the state of the limit the surplus of the
  // shaft falls with chamber pressure, and at the same chamber pressure it is
  // stationary in the turbine inlet pressure.
  let materials = Materials::new();
  let engine = engine(materials.methane_engine(
    Cycle::FuelRichStaged { gas_temperature: 850.0 }));
  let limit = highest_chamber_pressure(&engine, None).unwrap();
  let equations = DesignEquations::new(&engine);
  let turbine = limit.state.fuel_rich.unwrap();
  let surplus = |chamber: f64, inlet: f64|
  {
    // the mixture ratio that keeps the temperature, by secant steps
    let mut ratio = turbine.mixture_ratio;
    let at = |ratio: f64| engine.evaluate(&equations.point(
      chamber, &[ratio.ln(), (turbine.inlet.pressure * inlet).ln()]))
      .unwrap().fuel_rich.unwrap();
    for _ in 0..6
    {
      let error = at(ratio).inlet.temperature - 850.0;
      let slope = (at(ratio * 1.0001).inlet.temperature - 850.0 - error)
        / (ratio * 0.0001);
      ratio -= error / slope;
    }
    at(ratio).surplus()
  };
  let top = limit.chamber_pressure;
  let center = surplus(top, 1.0);
  assert!(center.abs() < 1.0e-8, "{center}");
  let (less, more) = (surplus(top, 0.98), surplus(top, 1.02));
  assert!(less < -2.0e-6 && more < -2.0e-6, "{less} {more}");
  assert!((less - more).abs() < 0.2 * (less + more).abs());
  assert!(surplus(1.001 * top, 1.0) < -5.0e-4);
}

#[test]
fn full_flow_reaches_the_highest_pressure_with_the_same_pumps()
{
  let materials = Materials::new();
  let highest = |cycle: Cycle<f64>|
  {
    let engine = engine(materials.methane_engine(cycle));
    let limit = highest_chamber_pressure(&engine, Some(8.0e7)).unwrap();
    assert_eq!(limit.bound, Bound::PumpDischarge);
    let point = &limit.state.point;
    near(
      point.oxidizer_discharge_pressure.max(point.fuel_discharge_pressure)
        .max(point.kick_discharge_pressure), 8.0e7, 1.0e-8);
    limit.chamber_pressure
  };
  let full = highest(full_flow());
  let hotter = highest(Cycle::FullFlow {
    oxidizer_rich_temperature: 800.0, fuel_rich_temperature: 900.0 });
  let oxidizer_rich =
    highest(Cycle::OxidizerRichStaged { gas_temperature: 750.0 });
  let fuel_rich = highest(Cycle::FuelRichStaged { gas_temperature: 850.0 });
  assert!(hotter > full * 1.01);
  assert!(full > oxidizer_rich * 1.02);
  assert!(oxidizer_rich > fuel_rich * 1.2);
}

#[test]
fn better_parts_and_hotter_gas_lower_the_pump_pressure()
{
  let materials = Materials::new();
  let discharge = |change: fn(&mut EngineSpecification<'_, f64>)|
  {
    let mut specification = materials.methane_engine(full_flow());
    change(&mut specification);
    let state = design_balance(&engine(specification), 2.0e7).unwrap();
    state.point.fuel_discharge_pressure
  };
  let base = discharge(|_| {});
  let changes: [fn(&mut EngineSpecification<'_, f64>); 5] = [
    |given| given.efficiencies.fuel_pump = 0.8,
    |given| given.efficiencies.fuel_rich_turbine = 0.85,
    |given| given.pressure_losses.gas_injector.fraction = 0.05,
    |given| given.pressure_losses.jacket.fraction = 0.05,
    |given| given.cycle = Cycle::FullFlow {
      oxidizer_rich_temperature: 750.0, fuel_rich_temperature: 950.0 },
  ];
  for (k, change) in changes.into_iter().enumerate()
  {
    let better = discharge(change);
    assert!(better < base * 0.998, "{k}: {better} {base}");
  }
}

#[test]
fn the_ideal_gas_asks_for_more_pressure_than_the_real_one()
{
  // At 200 bar the ideal gas gives some 6 % less turbine work.
  let materials = Materials::new();
  let cycle = Cycle::OxidizerRichStaged { gas_temperature: 750.0 };
  let real = engine(materials.methane_engine(cycle));
  let mut specification = materials.methane_engine(cycle);
  specification.oxidizer_rich_gas.main_component = None;
  let ideal = engine(specification);
  let ratio = |engine: &Engine<'_, f64>| design_balance(engine, 2.0e7)
    .unwrap().oxidizer_rich.unwrap().pressure_ratio();
  let excess = (ratio(&ideal) - 1.0) / (ratio(&real) - 1.0) - 1.0;
  assert!(excess > 0.08 && excess < 0.30, "{excess}");
}

#[test]
fn a_hydrogen_expander_runs_on_its_jacket()
{
  let materials = Materials::new();
  let fluid = parahydrogen::<f64>().unwrap();
  let mut specification = materials.methane_engine(expander());
  specification.fuel = PropellantFeed::of_species(
    &fluid, Species::Hydrogen, 21.0, 2.0e5).unwrap();
  specification.fuel_rich_gas = materials.gas(&fluid);
  specification.mixture_ratio = 5.0;
  specification.jacket_heat = JacketHeat {
    per_propellant: 5.0e5, reference_chamber_pressure: 4.0e6 };
  let warm = engine(specification);
  let state = design_balance(&warm, 4.0e6).unwrap();
  let turbine = state.fuel_rich.unwrap();
  // Humble p. 213: the heated fuel has 225 to 650 K
  assert!(turbine.inlet.temperature > 180.0
    && turbine.inlet.temperature < 320.0, "{turbine:?}");
  assert!(turbine.pressure_ratio() > 1.1 && turbine.pressure_ratio() < 2.5);

  specification.cycle =
    Cycle::Expander { highest_temperature: 150.0, bypass_fraction: 0.1 };
  assert!(matches!(
    balance_error(&engine(specification), 4.0e6),
    CycleError::TurbineTemperatureLimit { limit: 150.0, .. }));

  // too little heat is no engine
  specification.cycle = expander();
  specification.jacket_heat.per_propellant = 2.0e4;
  let cold = engine(specification);
  assert!(design_balance(&cold, 4.0e6).is_err());
}

#[test]
fn a_pressure_fed_engine_needs_its_tank_pressure()
{
  let materials = Materials::new();
  let mut specification = materials.methane_engine(Cycle::PressureFed);
  let feed = |fluid, species, temperature, pressure|
    PropellantFeed::of_species(fluid, species, temperature, pressure).unwrap();
  let engine_at = |pressure: f64| engine(EngineSpecification {
    oxidizer: feed(&materials.oxygen, Species::Oxygen, 90.0, pressure),
    fuel: feed(&materials.methane, Species::Methane, 111.0, pressure),
    ..specification
  });
  let (oxidizer, fuel) = required_tank_pressures(&engine_at(4.0e5), 1.0e6);
  // face, injector, then jacket, then line: 1.2 and 1.2 * 1.12
  near(oxidizer, 1.2e6 * 1.02 + 5.0e4, 1.0e-14);
  near(fuel, 1.2e6 * 1.12 * 1.02 + 5.0e4, 1.0e-14);
  assert!(matches!(
    balance_error(&engine_at(1.3e6), 1.0e6),
    CycleError::InvalidInput { name: "pressure in the fuel tank", .. }));
  let engine = engine_at(1.45e6);
  let state = design_balance(&engine, 1.0e6).unwrap();
  assert_eq!(state.pump_power(), 0.0);
  assert_eq!(state.turbines().count(), 0);
  near(state.chamber.specific_enthalpy, tank_enthalpy(&engine), 1.0e-12);
  assert!(highest_chamber_pressure(&engine, None).is_err());
  specification.mixture_ratio = -1.0;
  assert!(Engine::new(specification).is_err());
}

#[test]
fn a_part_that_cannot_work_is_named()
{
  let materials = Materials::new();
  // gas hotter than any turbine is calculated for
  let hot = engine(materials.methane_engine(
    Cycle::OxidizerRichStaged { gas_temperature: 1700.0 }));
  assert!(matches!(
    balance_error(&hot, 1.0e7), CycleError::TurbineGasTemperature { .. }));
  // the oxygen data end at 80 MPa unless more is declared
  let mut specification = materials.methane_engine(
    Cycle::OxidizerRichStaged { gas_temperature: 750.0 });
  specification.oxidizer = PropellantFeed::of_species(
    &materials.oxygen, Species::Oxygen, 90.0, 4.0e5).unwrap();
  assert!(matches!(
    balance_error(&engine(specification), 3.5e7),
    CycleError::Propellant {
      error: PropellantError::PressureOutOfRange { .. }, .. }));
  // a tank of frozen methane
  assert!(matches!(
    PropellantFeed::of_species(
      &materials.methane, Species::Methane, 85.0, 4.0e5),
    Err(CycleError::Propellant { place: "tank", .. })));
  // less oxidizer in the engine than its own preburner needs
  let mut specification = materials.methane_engine(
    Cycle::FuelRichStaged { gas_temperature: 850.0 });
  specification.mixture_ratio = 0.1;
  assert!(design_balance(&engine(specification), 5.0e6).is_err());
  for pressure in [0.0, -1.0, f64::NAN, f64::INFINITY]
  {
    assert!(matches!(
      balance_error(&engine(specification), pressure),
      CycleError::InvalidInput { name: "chamber pressure", .. }));
  }
}

#[test]
fn engines_outside_their_domain_are_refused()
{
  let materials = Materials::new();
  let good = materials.methane_engine(full_flow());
  let changes: [fn(&mut EngineSpecification<'_, f64>); 12] = [
    |given| given.mixture_ratio = f64::NAN,
    |given| given.efficiencies.oxidizer_pump = 1.01,
    |given| given.efficiencies.fuel_pump = 0.0,
    |given| given.efficiencies.kick_pump = -0.5,
    |given| given.efficiencies.fuel_rich_turbine = f64::NAN,
    |given| given.pressure_losses.jacket.fraction = -0.1,
    |given| given.pressure_losses.face_pressure_ratio = 0.0,
    |given| given.jacket_heat.per_propellant = -1.0,
    |given| given.nozzle.area_ratio = 0.9,
    |given| given.nozzle.characteristic_velocity_efficiency = 1.2,
    |given| given.cycle = Cycle::FullFlow {
      oxidizer_rich_temperature: 750.0, fuel_rich_temperature: -1.0 },
    |given| given.cycle = Cycle::Expander {
      highest_temperature: 500.0, bypass_fraction: 1.0 },
  ];
  assert!(Engine::new(good).is_ok());
  for (k, change) in changes.into_iter().enumerate()
  {
    let mut specification = good;
    change(&mut specification);
    assert!(Engine::new(specification).is_err(), "{k}");
  }
  let mut specification = good;
  specification.nozzle = MainNozzle {
    area_ratio: 1.0,
    characteristic_velocity_efficiency: 1.0,
    thrust_coefficient_efficiency: 1.0,
  };
  assert!(Engine::new(specification).is_ok());
}

#[test]
fn every_pump_reaches_every_place_it_feeds()
{
  // Losses by hand: burner injector 12 %, line 2 % and 0.5 bar, jacket 12 %.
  let materials = Materials::new();
  let line = |p: f64| 1.02 * p + 5.0e4;
  for mut cycle in pumped_cycles()
  {
    // a generator above the chamber sets the pressure behind both pumps
    if let Cycle::GasGenerator { generator_pressure_ratio, .. } = &mut cycle
    {
      *generator_pressure_ratio = 1.6;
    }
    if matches!(cycle, Cycle::Expander { .. })
    {
      continue;
    }
    let engine = engine(materials.methane_engine(cycle));
    let state = design_balance(&engine, 9.0e6).unwrap();
    let highest = state.turbines()
      .fold(0.0_f64, |p, turbine| p.max(turbine.inlet.pressure));
    let to_burner = line(1.12 * highest);
    let point = &state.point;
    match cycle
    {
      Cycle::GasGenerator { .. } =>
      {
        near(highest, 1.6 * 9.0e6, 1.0e-14);
        near(point.oxidizer_discharge_pressure, to_burner, 1.0e-13);
        near(point.fuel_discharge_pressure, to_burner, 1.0e-13);
      }
      Cycle::FullFlow { .. } =>
      {
        near(point.oxidizer_discharge_pressure, to_burner, 1.0e-13);
      }
      _ => near(point.kick_discharge_pressure, to_burner, 1.0e-13),
    }
  }
}

#[test]
fn the_oxidizer_rich_burner_can_set_the_pressure_behind_the_fuel_pump()
{
  // Cool oxidizer-rich gas needs a pressure so high that the fuel reaches that
  // burner only if its pump gives more than the way through the jacket asks.
  let materials = Materials::new();
  let mut given = materials.methane_engine(Cycle::FullFlow {
    oxidizer_rich_temperature: 550.0, fuel_rich_temperature: 1000.0 });
  given.efficiencies.oxidizer_rich_turbine = 0.6;
  let state = design_balance(&engine(given), 1.5e7).unwrap();
  let (rich, lean) = (
    state.oxidizer_rich.unwrap().inlet.pressure,
    state.fuel_rich.unwrap().inlet.pressure);
  assert!(rich > 1.13 * lean, "{rich} {lean}");
  near(
    state.point.fuel_discharge_pressure, 1.02 * 1.12 * rich + 5.0e4, 1.0e-13);
}

#[test]
fn a_limit_beside_a_corner_is_found()
{
  // The oxidizer-rich turbine gives out here at nearly the pressure from which
  // on it sets the one behind the fuel pump. The path turns back in `s` at
  // that corner, and a search across it met values of `s` without a solution.
  let materials = Materials::new();
  for (efficiency, temperatures) in [
    (0.5, [816.0, 817.0, 818.0, 819.0]), (0.4, [829.0, 830.0, 831.0, 832.0])]
  {
    let mut last = 0.0_f64;
    for temperature in temperatures
    {
      let mut given = materials.methane_engine(Cycle::FullFlow {
        oxidizer_rich_temperature: temperature,
        fuel_rich_temperature: 1000.0 });
      given.efficiencies = Efficiencies {
        oxidizer_pump: efficiency,
        fuel_pump: efficiency,
        kick_pump: efficiency,
        oxidizer_rich_turbine: efficiency,
        fuel_rich_turbine: efficiency,
      };
      let engine = engine(given);
      let limit = highest_chamber_pressure(&engine, None).unwrap();
      assert_eq!(limit.bound, Bound::TurbinePower(Drive::OxidizerRich));
      // a kelvin gives 0.14 to 0.18 % throughout, without a jump
      let highest = limit.chamber_pressure;
      let growth = highest / last - 1.0;
      assert!(last == 0.0 || (growth > 1.3e-3 && growth < 1.9e-3), "{growth}");
      last = highest;
      assert!(design_balance(&engine, highest * (1.0 - 1.0e-4)).is_ok());
      assert!(matches!(
        balance_error(&engine, highest * (1.0 + 1.0e-4)),
        CycleError::PowerLimit { .. }));
    }
  }
}

#[test]
fn a_balance_between_a_corner_and_the_limit_is_found()
{
  // From a random search: 1e-4 below the limit the way to the chamber pressure
  // led across the corner, where `s` turns back.
  let materials = Materials::new();
  let mut given = materials.methane_engine(Cycle::FullFlow {
    oxidizer_rich_temperature: 872.9,
    fuel_rich_temperature: 1036.288_745_226_106_8 });
  given.mixture_ratio = 2.672_894_703_258_108_1;
  given.efficiencies = Efficiencies {
    oxidizer_pump: 0.552_460_402_942_214_88,
    fuel_pump: 0.496_553_682_067_521_65,
    kick_pump: 0.522,
    oxidizer_rich_turbine: 0.430_954_270_606_891_51,
    fuel_rich_turbine: 0.426_547_248_929_907_75,
  };
  given.pressure_losses.jacket =
    PressureLoss::proportional(0.064_006_136_892_690_441);
  given.pressure_losses.preburner_injector =
    PressureLoss::proportional(0.236_692_287_531_180_1);
  for temperature in [872.8, 872.9, 873.0, 873.1]
  {
    given.cycle = Cycle::FullFlow {
      oxidizer_rich_temperature: temperature,
      fuel_rich_temperature: 1036.288_745_226_106_8 };
    let engine = engine(given);
    let highest =
      highest_chamber_pressure(&engine, None).unwrap().chamber_pressure;
    let mut last = 0.0_f64;
    for share in [0.99, 0.999, 0.9999, 0.99999]
    {
      let state = design_balance(&engine, share * highest).unwrap();
      let sum: f64 =
        state.turbines().map(|turbine| turbine.pressure_ratio().ln()).sum();
      assert!(sum > last, "{temperature} {share}");
      assert!(
        state.turbines().all(|turbine| turbine.surplus().abs() < 1.0e-8));
      last = sum;
    }
  }
}

#[test]
fn a_bound_on_the_pumps_just_below_the_maximum_is_kept()
{
  // Behind the maximum the discharge pressure can fall while `s` still rises.
  // The bound must be compared with the maximum, not with the end of the walk.
  let materials = Materials::new();
  for (temperature, fuel_rich, efficiency, ratio) in [
    (699.0, 850.0, 0.5, 2.0), (700.0, 850.0, 0.5, 2.0),
    (650.0, 850.0, 0.3, 3.6), (818.0, 1000.0, 0.5, 3.6),
    (833.0, 1000.0, 0.4, 3.6)]
  {
    let mut given = materials.methane_engine(Cycle::FullFlow {
      oxidizer_rich_temperature: temperature,
      fuel_rich_temperature: fuel_rich });
    given.mixture_ratio = ratio;
    given.efficiencies = Efficiencies {
      oxidizer_pump: efficiency,
      fuel_pump: efficiency,
      kick_pump: efficiency,
      oxidizer_rich_turbine: efficiency,
      fuel_rich_turbine: efficiency,
    };
    let engine = engine(given);
    let free = highest_chamber_pressure(&engine, None).unwrap();
    let highest_discharge = |state: &EngineState<f64>|
      state.point.oxidizer_discharge_pressure
        .max(state.point.fuel_discharge_pressure);
    let mut last = free.chamber_pressure;
    for share in [0.998, 0.99, 0.95]
    {
      let allowed = share * highest_discharge(&free.state);
      let bound = highest_chamber_pressure(&engine, Some(allowed)).unwrap();
      assert_eq!(bound.bound, Bound::PumpDischarge, "{temperature} {share}");
      near(highest_discharge(&bound.state), allowed, 1.0e-9);
      assert!(bound.chamber_pressure < last, "{temperature} {share}");
      last = bound.chamber_pressure;
    }
    let above = 1.001 * highest_discharge(&free.state);
    let same = highest_chamber_pressure(&engine, Some(above)).unwrap();
    assert_eq!(same.bound, free.bound);
    near(same.chamber_pressure, free.chamber_pressure, 1.0e-10);
  }
}

#[test]
fn the_balance_is_the_one_of_the_lower_pressures()
{
  // Close to the limit of poor machines Newton's method goes from the estimate
  // to the other solution, with a higher burner pressure for the same chamber.
  let materials = Materials::new();
  let mut given = materials.methane_engine(
    Cycle::OxidizerRichStaged { gas_temperature: 750.0 });
  given.mixture_ratio = 2.5;
  given.efficiencies = Efficiencies {
    oxidizer_pump: 0.3,
    fuel_pump: 0.3,
    kick_pump: 0.3,
    oxidizer_rich_turbine: 0.3,
    fuel_rich_turbine: 0.3,
  };
  let engine = engine(given);
  let limit = highest_chamber_pressure(&engine, None).unwrap();
  let burner = |state: &EngineState<f64>|
    state.oxidizer_rich.unwrap().inlet.pressure;
  let mut last = 0.0_f64;
  for share in [0.9, 0.98, 0.99, 0.995, 0.999]
  {
    let state = design_balance(&engine, share * limit.chamber_pressure)
      .unwrap();
    assert!(burner(&state) > last, "{share}");
    last = burner(&state);
  }
  assert!(burner(&limit.state) > last);
}

#[test]
fn a_full_flow_engine_can_have_its_limit_where_the_burners_are_equal()
{
  // Hotter oxidizer-rich gas helps until the fuel-rich turbine gives out. In
  // between, for a range of about 1 K here, the highest chamber pressure is
  // where both burners have the same pressure: a maximum with a corner (note,
  // section 7).
  let materials = Materials::new();
  let mut last = 0.0_f64;
  for (temperature, drive) in [
    (699.0, Drive::OxidizerRich), (700.0, Drive::OxidizerRich),
    (704.0, Drive::FuelRich)]
  {
    let mut given = materials.methane_engine(Cycle::FullFlow {
      oxidizer_rich_temperature: temperature, fuel_rich_temperature: 850.0 });
    given.mixture_ratio = 2.0;
    given.efficiencies = Efficiencies {
      oxidizer_pump: 0.5,
      fuel_pump: 0.5,
      kick_pump: 0.5,
      oxidizer_rich_turbine: 0.5,
      fuel_rich_turbine: 0.5,
    };
    let engine = engine(given);
    let limit = highest_chamber_pressure(&engine, None).unwrap();
    assert_eq!(limit.bound, Bound::TurbinePower(drive), "{temperature}");
    let burners = |state: &EngineState<f64>|
      state.oxidizer_rich.unwrap().inlet.pressure
        / state.fuel_rich.unwrap().inlet.pressure - 1.0;
    let excess = burners(&limit.state);
    match temperature
    {
      699.0 => assert!(excess > 0.01, "{temperature} {excess}"),
      704.0 => assert!(excess < -0.003, "{temperature} {excess}"),
      _ => assert!(excess.abs() < 1.0e-9, "{temperature} {excess}"),
    }
    let highest = limit.chamber_pressure;
    if drive == Drive::OxidizerRich
    {
      assert!(highest > last);
    }
    last = highest;
    // there is a balance close below and none close above
    let state = design_balance(&engine, highest * (1.0 - 1.0e-4)).unwrap();
    near(state.point.chamber_pressure, highest * (1.0 - 1.0e-4), 1.0e-12);
    match balance_error(&engine, highest * (1.0 + 1.0e-4))
    {
      CycleError::PowerLimit { highest: found, drive: named, .. } =>
      {
        near(found, highest, 1.0e-6);
        assert_eq!(named, drive);
      }
      other => panic!("{other:?}"),
    }
  }
}

#[test]
fn no_point_of_the_path_lies_above_its_maximum()
{
  // Balances at the reported limit less 1e-4 exist and at 1e-4 more do not,
  // where the search has something to stumble over. The first engine has a
  // corner of another branch of solutions at the same `s`; the path of the
  // second turns back in `s` at a corner; the walk to the third goes past the
  // maximum; the last carries nothing at 30 bar.
  let materials = Materials::new();
  for (rich, lean, efficiency, ratio) in [
    (450.0, 600.0, 0.5, 3.6), (701.25, 850.0, 0.5, 2.0),
    (650.0, 850.0, 0.3, 3.6), (570.0, 600.0, 0.3, 3.6)]
  {
    let mut given = materials.methane_engine(Cycle::FullFlow {
      oxidizer_rich_temperature: rich, fuel_rich_temperature: lean });
    given.mixture_ratio = ratio;
    given.efficiencies = Efficiencies {
      oxidizer_pump: efficiency,
      fuel_pump: efficiency,
      kick_pump: efficiency,
      oxidizer_rich_turbine: efficiency,
      fuel_rich_turbine: efficiency,
    };
    let engine = engine(given);
    let highest =
      highest_chamber_pressure(&engine, None).unwrap().chamber_pressure;
    design_balance(&engine, highest * (1.0 - 1.0e-4)).unwrap();
    assert!(matches!(
      balance_error(&engine, highest * (1.0 + 1.0e-4)),
      CycleError::PowerLimit { .. }), "{rich} {lean} {efficiency}");
  }
}

#[test]
fn a_gas_generator_engine_names_what_it_lacks()
{
  let materials = Materials::new();
  let mut given = materials.methane_engine(gas_generator());
  // a chamber below the tank pressure needs no pumps
  assert!(matches!(balance_error(&engine(given), 1.0e5),
    CycleError::InvalidInput { name: "pump outlet pressure", .. }));
  // poor machines and a small pressure ratio burn up all the fuel
  given.mixture_ratio = 5.0;
  given.efficiencies = Efficiencies {
    oxidizer_pump: 0.3,
    fuel_pump: 0.3,
    kick_pump: 0.3,
    oxidizer_rich_turbine: 0.3,
    fuel_rich_turbine: 0.3,
  };
  assert!(matches!(balance_error(&engine(given), 5.0e7),
    CycleError::BurnerTakesTooMuch { fuel_left, .. } if fuel_left < 0.0));
}

#[test]
fn a_low_bound_on_the_pumps_is_kept()
{
  // Valves and injectors of a small engine can take several times the pressure
  // behind them, so the pumps are at their bound at a low chamber pressure.
  let materials = Materials::new();
  let oxidizer_rich = Cycle::OxidizerRichStaged { gas_temperature: 750.0 };
  for (cycle, share, allowed) in [
    (full_flow(), 2.0, 2.0e6), (full_flow(), 2.0, 1.0e7),
    (full_flow(), 6.0, 5.0e6), (oxidizer_rich, 6.0, 1.0e7),
    (expander(), 2.0, 2.0e6)]
  {
    let mut given = materials.methane_engine(cycle);
    given.pressure_losses.gas_injector = PressureLoss::proportional(share);
    let limit =
      highest_chamber_pressure(&engine(given), Some(allowed)).unwrap();
    let point = &limit.state.point;
    near(
      point.oxidizer_discharge_pressure
        .max(point.fuel_discharge_pressure)
        .max(point.kick_discharge_pressure),
      allowed, 1.0e-8);
    assert_eq!(limit.bound, Bound::PumpDischarge);
    assert!(limit.chamber_pressure * (1.0 + share) < allowed);
  }
  // no pump discharges below its tank
  let whole = engine(materials.methane_engine(full_flow()));
  assert!(matches!(
    highest_chamber_pressure(&whole, Some(3.0e5)),
    Err(CycleError::InvalidInput { .. })));
}

#[test]
fn a_kerosene_gas_generator_starts_where_its_gas_has_a_temperature()
{
  // The hand calculation gives a ratio near 0.17, where the equilibrium is
  // colder than the data. Sutton (section 10.6) has 0.33 as typical.
  let materials = Materials::new();
  let mut last = 0.0_f64;
  for gas_temperature in [800.0, 900.0, 1000.0, 1100.0]
  {
    let cycle = Cycle::GasGenerator {
      gas_temperature, turbine_pressure_ratio: 15.0,
      generator_pressure_ratio: 0.8, exhaust_area_ratio: 4.0,
      exhaust_efficiency: 0.95 };
    let state =
      design_balance(&engine(materials.kerosene_engine(cycle)), 7.0e6).unwrap();
    let turbine = state.fuel_rich.unwrap();
    near(turbine.inlet.temperature, gas_temperature, 1.0e-8);
    assert!(turbine.surplus().abs() < 1.0e-8);
    assert!(turbine.mixture_ratio > last.max(0.3));
    assert!(turbine.mixture_ratio < 0.55, "{}", turbine.mixture_ratio);
    last = turbine.mixture_ratio;
  }
  let staged = Cycle::FuelRichStaged { gas_temperature: 900.0 };
  let state =
    design_balance(&engine(materials.kerosene_engine(staged)), 7.0e6).unwrap();
  let ratio = state.fuel_rich.unwrap().mixture_ratio;
  assert!((0.3..0.45).contains(&ratio), "{ratio}");
}
