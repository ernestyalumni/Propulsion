//! Engines whose data are printed in the books. These are extra checks, not
//! the ground the module stands on: the data are rounded, their definitions
//! are not always given, and the differences are explained in section 9 of
//! `documents/derivations/EngineCycles.md`.

use super::super::thermochemistry::effective_gamma::constant_gamma_vacuum_thrust_coefficient;
use super::super::thermochemistry::equilibrium::CarbonPhase;
use super::super::thermochemistry::reactants::PropellantStream;
use super::super::thermochemistry::rocket_performance::{
  rocket_performance, ExpansionChemistry, NozzleExit, STANDARD_GRAVITY};
use super::super::thermochemistry::species::Species;
use super::components::{
  Efficiencies, JacketHeat, PressureLoss, PressureLosses};
use super::design_balance::{design_balance, required_tank_pressures};
use super::engine::{
  Cycle, EngineSpecification, MainNozzle, OperatingPoint, TurbinePoint};
use super::propellant_feed::PropellantFeed;
use super::test_support::{engine, Materials};

/// Sutton's Table 11-3 is in kg/cm^2 and metric horsepower.
const KILOGRAM_FORCE_PER_SQUARE_CENTIMETER: f64 = 98_066.5;
const METRIC_HORSEPOWER: f64 = 735.498_75;

/// Rows of Sutton Table 11-3, pressures in kg/cm^2, powers in horsepower.
struct PublishedEngine
{
  chamber_pressure: f64,
  mixture_ratio: f64,
  flows: [f64; 2],
  discharge_pressures: [f64; 2],
  pump_efficiencies: [f64; 2],
  pump_powers: [f64; 2],
  turbine_inlet_pressure: f64,
  turbine_pressure_ratio: f64,
  turbine_temperature: f64,
  turbine_efficiency: f64,
  turbine_power: f64,
  preburner_mixture_ratio: f64,
}

const RD_170: PublishedEngine = PublishedEngine {
  chamber_pressure: 250.0,
  mixture_ratio: 2.63,
  flows: [1792.0, 732.0],
  discharge_pressures: [614.0, 516.0],
  pump_efficiencies: [0.74, 0.74],
  pump_powers: [175_600.0, 77_760.0],
  turbine_inlet_pressure: 519.0,
  turbine_pressure_ratio: 1.94,
  turbine_temperature: 772.0,
  turbine_efficiency: 0.79,
  turbine_power: 257_360.0,
  preburner_mixture_ratio: 54.3,
};

const RD_120: PublishedEngine = PublishedEngine {
  chamber_pressure: 166.0,
  mixture_ratio: 2.6,
  flows: [173.0, 73.0],
  discharge_pressures: [347.0, 358.0],
  pump_efficiencies: [0.66, 0.65],
  pump_powers: [11_210.0, 6_145.0],
  turbine_inlet_pressure: 324.0,
  turbine_pressure_ratio: 1.76,
  turbine_temperature: 735.0,
  turbine_efficiency: 0.72,
  turbine_power: 17_588.0,
  preburner_mixture_ratio: 53.8,
};

fn specification<'a>(materials: &'a Materials, published: &PublishedEngine)
  -> EngineSpecification<'a, f64>
{
  let mut given = materials.kerosene_engine(Cycle::OxidizerRichStaged {
    gas_temperature: published.turbine_temperature });
  given.mixture_ratio = published.mixture_ratio;
  given.efficiencies = Efficiencies {
    oxidizer_pump: published.pump_efficiencies[0],
    fuel_pump: published.pump_efficiencies[1],
    kick_pump: published.pump_efficiencies[1],
    oxidizer_rich_turbine: published.turbine_efficiency,
    fuel_rich_turbine: published.turbine_efficiency,
  };
  given
}

#[test]
fn two_published_oxidizer_rich_engines_are_nearly_in_balance()
{
  let materials = Materials::new();
  let unit = KILOGRAM_FORCE_PER_SQUARE_CENTIMETER;
  // surplus of turbine power over pump power that this model finds
  for (published, surplus) in [(RD_170, 0.034), (RD_120, 0.106)]
  {
    let engine = engine(specification(&materials, &published));
    let [oxidizer, fuel] = published.flows;
    let inlet = published.turbine_inlet_pressure * unit;
    let state = engine.evaluate(&OperatingPoint {
      mass_flow: oxidizer + fuel,
      chamber_pressure: published.chamber_pressure * unit,
      mixture_ratio: oxidizer / fuel,
      oxidizer_rich: Some(TurbinePoint {
        mixture_ratio: published.preburner_mixture_ratio,
        inlet_pressure: inlet,
        outlet_pressure: inlet / published.turbine_pressure_ratio,
      }),
      fuel_rich: None,
      generator_fraction: 0.0,
      oxidizer_discharge_pressure: published.discharge_pressures[0] * unit,
      fuel_discharge_pressure: published.discharge_pressures[1] * unit,
      kick_discharge_pressure: published.discharge_pressures[0] * unit,
    }).unwrap();
    let turbine = state.oxidizer_rich.unwrap();
    let close = |found: f64, printed: f64, tolerance: f64|
      assert!((found / printed - 1.0).abs() < tolerance, "{found} {printed}");
    // The flows of the RD-170 pumps, 2524 kg/s, are more than its 2393 kg/s:
    // some liquid returns to the pumps, for example from the boost turbines.
    close(turbine.inlet.temperature, published.turbine_temperature, 0.04);
    close(turbine.power() / METRIC_HORSEPOWER, published.turbine_power, 0.06);
    let power = |k: usize| published.pump_powers[k] * METRIC_HORSEPOWER;
    close(state.oxidizer_pump.power(), power(0), 0.09);
    close(state.fuel_pump.power(), power(1), 0.07);
    assert!((turbine.surplus() - surplus).abs() < 0.01, "{turbine:?}");
  }
}

#[test]
fn the_balance_finds_the_turbine_of_the_rd_170()
{
  // Losses from the printed pressures: pump to turbine inlet 614/519, turbine
  // outlet to chamber 519/1.94/250.
  let materials = Materials::new();
  let mut given = specification(&materials, &RD_170);
  let outlet =
    RD_170.turbine_inlet_pressure / RD_170.turbine_pressure_ratio;
  let share = |from: f64, to: f64| PressureLoss::proportional(from / to - 1.0);
  given.pressure_losses = PressureLosses {
    line: PressureLoss::none(),
    jacket: share(RD_170.discharge_pressures[1], outlet),
    preburner_injector:
      share(RD_170.discharge_pressures[0], RD_170.turbine_inlet_pressure),
    liquid_injector: share(outlet, RD_170.chamber_pressure),
    gas_injector: share(outlet, RD_170.chamber_pressure),
    face_pressure_ratio: 1.0,
  };
  let state = design_balance(
    &engine(given), 250.0 * KILOGRAM_FORCE_PER_SQUARE_CENTIMETER).unwrap();
  let turbine = state.oxidizer_rich.unwrap();
  // Printed: 1.94 and 54.3. The model needs a tenth less pressure, because its
  // turbine gives 3 % more power and pressure feeds back on the pump.
  assert!((turbine.pressure_ratio() - 1.75).abs() < 0.01, "{turbine:?}");
  assert!((turbine.mixture_ratio - 51.8).abs() < 0.3, "{turbine:?}");
}

/// Sutton Table 11-2 and Fig. 6-9a: the RS-68, a gas generator engine with
/// hydrogen.
#[test]
fn the_exhaust_of_the_rs_68_explains_its_loss()
{
  let materials = Materials::new();
  let mut given = materials.methane_engine(Cycle::GasGenerator {
    gas_temperature: 900.0,
    turbine_pressure_ratio: 20.0, // Humble p. 212
    generator_pressure_ratio: 0.8,
    exhaust_area_ratio: 4.0,
    exhaust_efficiency: 0.95,
  });
  given.fuel = PropellantFeed::of_species(
    &materials.hydrogen, Species::Hydrogen, 20.3, 3.0e5).unwrap();
  given.fuel_rich_gas.main_component = None;
  given.mixture_ratio = 6.0;
  given.jacket_heat = JacketHeat::none();
  given.nozzle.area_ratio = 21.5;
  let engine = engine(given);
  let state = design_balance(&engine, 9.72e6).unwrap();
  let performance = engine.performance(&state).unwrap();
  let gas_ratio = state.fuel_rich.unwrap().mixture_ratio;
  // The chamber has 6.74 where the engine has 6.0, so the share of the
  // generator follows from the fuel: 1/7 = (1 - x)/7.74 + x/(1 + r_g).
  let share =
    (1.0 / 7.0 - 1.0 / 7.74) / (1.0 / (1.0 + gas_ratio) - 1.0 / 7.74);
  assert!(share > 0.03 && share < 0.04, "{share}");
  // printed: 415 s in the chamber, 409 s for the engine
  let exhaust = performance.turbine_exhaust.unwrap().vacuum_exhaust_velocity
    / STANDARD_GRAVITY;
  let impulse = (1.0 - share) * 415.0 + share * exhaust;
  assert!((impulse - 409.0).abs() < 0.5, "{impulse}");
  // With efficiencies as good as those here half of that share is enough.
  let needed = state.point.generator_fraction;
  assert!(needed > 0.35 * share && needed < 0.7 * share, "{needed}");
}

/// Humble section 5.5: a pressure-fed stage with kerosene.
#[test]
fn humbles_pressure_fed_stage_comes_out()
{
  let materials = Materials::new();
  let mut given = materials.kerosene_engine(Cycle::PressureFed);
  given.mixture_ratio = 2.3;
  given.pressure_losses = PressureLosses {
    line: PressureLoss { fraction: 0.0, constant: 5.0e4 },
    liquid_injector: PressureLoss::proportional(0.2),
    ..PressureLosses::none()
  };
  // Humble adds the dynamic pressure in the lines to the tanks, 40.5 and 57.1
  // kPa, and gets 930.5 and 947.1 kPa.
  given.fuel = PropellantFeed::new(
    &materials.kerosene, PropellantStream::rp_1(), None, 293.15, 9.305e5)
    .unwrap();
  given.oxidizer = PropellantFeed::of_species(
    &materials.oxygen, Species::Oxygen, 90.0, 9.471e5).unwrap();
  given.nozzle = MainNozzle {
    area_ratio: 100.0,
    characteristic_velocity_efficiency: 1.0,
    thrust_coefficient_efficiency: 1.0,
  };
  let engine = engine(given);
  let (oxidizer, fuel) = required_tank_pressures(&engine, 7.0e5);
  assert!((oxidizer + 5.71e4 - 9.471e5).abs() < 1.0e-6);
  assert!((fuel + 4.05e4 - 9.305e5).abs() < 1.0e-6);
  let state = design_balance(&engine, 7.0e5).unwrap();
  let performance = engine.performance(&state).unwrap();
  // printed: c* 1759 m/s, throat 0.02684 m^2 for 10.683 kg/s
  assert!((performance.characteristic_velocity / 1759.0 - 1.0).abs() < 0.01);
  assert!((performance.throat_area * 10.683 / 0.02684 - 1.0).abs() < 0.01);
  // Printed: 337 s for a nozzle efficiency of 0.98 and "frozen flow", which in
  // the book means a constant heat capacity ratio, that of the chamber. The
  // shifting expansion of this module gives 7 % more; the way of the book
  // agrees.
  let shifting = performance.specific_impulse(0.0);
  assert!(shifting > 1.06 * 337.0 && shifting < 1.09 * 337.0, "{shifting}");
  let chamber = rocket_performance(
    &materials.table, &engine.chamber_stream(&state).unwrap(), 7.0e5,
    NozzleExit::AreaRatio(100.0), ExpansionChemistry::Shifting,
    CarbonPhase::GasOnly).chamber;
  let gamma = chamber.frozen_heat_capacity_ratio();
  let book = 0.98 * 1759.0 / STANDARD_GRAVITY
    * constant_gamma_vacuum_thrust_coefficient(gamma, 100.0);
  assert!((book / 337.0 - 1.0).abs() < 0.01, "{book} {gamma}");
}
