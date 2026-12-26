//! A full-flow methane engine of the size of Raptor, from public numbers.
//!
//! Thrust, exit diameter, mixture ratio and specific impulse are published;
//! the chamber pressure in flight is not. Nothing is published about pumps,
//! turbines, preburners, pressure losses or cooling. What is assumed about
//! them is in [`Assumptions`], each value with its source or marked as an
//! estimate, so the balance shows what an engine of this kind must do and not
//! what is inside a Raptor. Derivation: `documents/derivations/EngineCycles.md`
//! section 9. C++ twin: `Cycle/RaptorClass.h`.

use cosmos_numerical::field::RealField;

use super::super::propellants::substances::{methane, oxygen, ReferenceFluid};
use super::super::thermochemistry::rocket_performance::STANDARD_GRAVITY;
use super::super::thermochemistry::species::{Species, ThermodynamicTable};
use super::components::{
  Efficiencies, JacketHeat, PressureLoss, PressureLosses};
use super::design_balance::{design_balance, sized_for_thrust};
use super::engine::{
  Cycle, Engine, EngineSpecification, EngineState, MainNozzle, Performance};
use super::propellant_feed::PropellantFeed;
use super::turbine_gas::{BurnerChemistry, GasModel, MainComponent};
use super::CycleError;

/// Newtons in a tonne-force.
pub const TONNE_FORCE: f64 = 9806.65;

/// Pressure of the standard atmosphere at sea level, Pa.
pub const SEA_LEVEL_PRESSURE: f64 = 101_325.0;

/// What is public about an engine. All accessed 2026-12-25.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PublicEngine
{
  /// N, against `ambient_pressure`.
  pub thrust: f64,
  /// Pa
  pub ambient_pressure: f64,
  /// Pa
  pub chamber_pressure: f64,
  /// Oxidizer over fuel, by mass.
  pub mixture_ratio: f64,
  /// Nozzle exit over throat area.
  pub area_ratio: f64,
  /// m, for comparison: the balance calculates it.
  pub exit_diameter: f64,
  /// s
  pub vacuum_specific_impulse: f64,
}

/// The sea-level engine of 2026: 250 tf and 1.3 m
/// (<https://www.spacex.com/updates#starship-v3>), 350 s, read as vacuum
/// (<https://x.com/SpaceX/status/1819772716339339664>), mixture ratio 3.6
/// (FAA, Programmatic Environmental Assessment 2022, p. 24 of the PDF).
///
/// **Estimates**: the chamber pressure, 326.5 bar, is scaled with the vacuum
/// thrust from the test at 350 bar and 269 tf
/// (<https://x.com/elonmusk/status/1657249739925258240>); the area ratio, 31.5,
/// is the exit over the throat that closes thrust and specific impulse.
pub const RAPTOR_3: PublicEngine = PublicEngine {
  thrust: 250.0 * TONNE_FORCE,
  ambient_pressure: SEA_LEVEL_PRESSURE,
  chamber_pressure: 3.265e7,
  mixture_ratio: 3.6,
  area_ratio: 31.5,
  exit_diameter: 1.30,
  vacuum_specific_impulse: 350.0,
};

/// The vacuum engine of 2026: 275 tf and 2.3 m (same page).
///
/// **Estimates**: throat and chamber pressure as [`RAPTOR_3`], hence an area
/// ratio of 98.7, and 375 s, inside a range of 365 to 380 s.
pub const RAPTOR_3_VACUUM: PublicEngine = PublicEngine {
  thrust: 275.0 * TONNE_FORCE,
  ambient_pressure: 0.0,
  chamber_pressure: 3.265e7,
  mixture_ratio: 3.6,
  area_ratio: 98.7,
  exit_diameter: 2.30,
  vacuum_specific_impulse: 375.0,
};

/// The engine of 2022: 230 tf (<https://www.spacex.com/updates#starship-v3>),
/// exit 1.3065 m (FAA, Programmatic Environmental Assessment 2022, Appendix
/// G), 300 bar and 347 s (reported, not official).
///
/// **Estimate**: the area ratio, as for [`RAPTOR_3`].
pub const RAPTOR_2: PublicEngine = PublicEngine {
  thrust: 230.0 * TONNE_FORCE,
  ambient_pressure: SEA_LEVEL_PRESSURE,
  chamber_pressure: 3.0e7,
  mixture_ratio: 3.6,
  area_ratio: 31.4,
  exit_diameter: 1.3065,
  vacuum_specific_impulse: 347.0,
};

/// Lowest demonstrated thrust over full thrust, both at sea level: 90 tf of 225
/// tf, Raptor 1 (<https://x.com/elonmusk/status/1295553672454311941>). A
/// throttle of `FlightEngine` is a share of the chamber pressure: use
/// [`Performance::throttle_at_thrust_fraction`], which gives 0.43 here.
pub const LOWEST_THRUST_FRACTION: f64 = 0.4;

/// Everything about the inside of the engine that is not public.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Assumptions<T>
{
  /// Of both main pumps.
  pub pump_efficiency: T,
  /// Of both turbines.
  pub turbine_efficiency: T,
  /// K
  pub oxidizer_rich_temperature: T,
  /// K
  pub fuel_rich_temperature: T,
  pub fuel_rich_chemistry: BurnerChemistry<T>,
  pub pressure_losses: PressureLosses<T>,
  pub jacket_heat: JacketHeat<T>,
  /// K
  pub oxygen_temperature: T,
  /// K
  pub methane_temperature: T,
  /// Of both tanks, at the pump inlet, Pa.
  pub tank_pressure: T,
  pub characteristic_velocity_efficiency: T,
  /// Pa. Pumps and turbine gas may go up to here; oxygen data end at 80 MPa.
  pub highest_pressure: T,
}

impl<T: RealField> Assumptions<T>
{
  /// The values and where they come from.
  ///
  /// | Value | Source |
  /// |---|---|
  /// | pumps 0.74, turbines 0.79 | RD-170, the published engine nearest in cycle and pressure (Sutton Table 11-3) |
  /// | oxidizer-rich gas 772 K | RD-170 (same table) |
  /// | fuel-rich gas 900 K | lower end of what Sutton calls usual without cooled blades, section 10.6 |
  /// | jacket 0.15, preburner injectors 0.20 | Humble Eqs. 5.19 and 5.20, here as shares of the pressure behind the part (note, section 9) |
  /// | lines 50 kPa | Humble Eq. 5.18, the upper value; valves are not in it |
  /// | main injector 0.15, face 0.98 | gas-gas injector of `ThrustChamberAndInjector.md`, case B |
  /// | jacket heat 60 kJ/kg | **estimate**: 0.8 % of the heat release |
  /// | 70 K, 95 K | **estimate**: densities that fit the public propellant loads and tank volumes |
  /// | tanks 4 bar | **estimate** |
  /// | c* efficiency 0.986 | NASA environmental assessment of 2019, plume model of the 2019 engine |
  /// | up to 200 MPa | declared extrapolation of the oxygen data (note, sections 3 and 4) |
  pub fn sourced(fuel_rich_chemistry: BurnerChemistry<T>) -> Self
  {
    let number = T::from_f64;
    Self {
      pump_efficiency: number(0.74),
      turbine_efficiency: number(0.79),
      oxidizer_rich_temperature: number(772.0),
      fuel_rich_temperature: number(900.0),
      fuel_rich_chemistry,
      pressure_losses: PressureLosses {
        line: PressureLoss { fraction: T::zero(), constant: number(5.0e4) },
        jacket: PressureLoss::proportional(number(0.15)),
        preburner_injector: PressureLoss::proportional(number(0.20)),
        liquid_injector: PressureLoss::proportional(number(0.20)),
        gas_injector: PressureLoss::proportional(number(0.15)),
        face_pressure_ratio: number(0.98),
      },
      jacket_heat: JacketHeat {
        per_propellant: number(6.0e4),
        reference_chamber_pressure: number(RAPTOR_3.chamber_pressure),
      },
      oxygen_temperature: number(70.0),
      methane_temperature: number(95.0),
      tank_pressure: number(4.0e5),
      characteristic_velocity_efficiency: number(0.986),
      highest_pressure: number(2.0e8),
    }
  }
}

/// The propellants and the table of gases that a Raptor-class engine needs.
pub struct MethaneAndOxygen<T: RealField>
{
  table: ThermodynamicTable<T>,
  oxygen: ReferenceFluid<T>,
  methane: ReferenceFluid<T>,
}

/// A balanced engine with its size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BalancedEngine<T>
{
  pub state: EngineState<T>,
  pub performance: Performance<T>,
  /// Delivered over ideal vacuum thrust coefficient that the public specific
  /// impulse asks for.
  pub thrust_coefficient_efficiency: T,
}

impl<T: RealField> MethaneAndOxygen<T>
{
  pub fn new() -> Result<Self, CycleError<T>>
  {
    let failed = |error| CycleError::Propellant { place: "constants", error };
    Ok(Self {
      table: ThermodynamicTable::new(),
      oxygen: oxygen().map_err(failed)?,
      methane: methane().map_err(failed)?,
    })
  }

  /// The engine of `public` with the parts of `assumed`. `cycle` lets the same
  /// parts be tried in another cycle; `None` is full flow.
  pub fn specification(
    &self,
    public: &PublicEngine,
    assumed: &Assumptions<T>,
    cycle: Option<Cycle<T>>)
    -> Result<EngineSpecification<'_, T>, CycleError<T>>
  {
    let number = T::from_f64;
    let oxidizer = PropellantFeed::of_species(
      &self.oxygen, Species::Oxygen, assumed.oxygen_temperature,
      assumed.tank_pressure)?.continued_to(assumed.highest_pressure)?;
    let fuel = PropellantFeed::of_species(
      &self.methane, Species::Methane, assumed.methane_temperature,
      assumed.tank_pressure)?.continued_to(assumed.highest_pressure)?;
    let turbine = assumed.turbine_efficiency;
    Ok(EngineSpecification {
      table: &self.table,
      oxidizer,
      fuel,
      mixture_ratio: number(public.mixture_ratio),
      cycle: cycle.unwrap_or(Cycle::FullFlow {
        oxidizer_rich_temperature: assumed.oxidizer_rich_temperature,
        fuel_rich_temperature: assumed.fuel_rich_temperature,
      }),
      efficiencies: Efficiencies {
        oxidizer_pump: assumed.pump_efficiency,
        fuel_pump: assumed.pump_efficiency,
        kick_pump: assumed.pump_efficiency,
        oxidizer_rich_turbine: turbine,
        fuel_rich_turbine: turbine,
      },
      pressure_losses: assumed.pressure_losses,
      jacket_heat: assumed.jacket_heat,
      oxidizer_rich_gas: GasModel {
        chemistry: BurnerChemistry::Equilibrium,
        main_component: Some(MainComponent::new(
          self.oxygen.residual(), assumed.highest_pressure)?),
      },
      fuel_rich_gas: GasModel {
        chemistry: assumed.fuel_rich_chemistry,
        main_component: Some(MainComponent::new(
          self.methane.residual(), assumed.highest_pressure)?),
      },
      nozzle: MainNozzle {
        area_ratio: number(public.area_ratio),
        characteristic_velocity_efficiency:
          assumed.characteristic_velocity_efficiency,
        thrust_coefficient_efficiency: T::one(),
      },
    })
  }

  /// The balance at the public chamber pressure, sized for the public thrust.
  /// The nozzle loses what makes the specific impulse the public one.
  pub fn balance(&self, public: &PublicEngine, assumed: &Assumptions<T>)
    -> Result<BalancedEngine<T>, CycleError<T>>
  {
    let number = T::from_f64;
    let mut specification = self.specification(public, assumed, None)?;
    let lossless = Engine::new(specification)?;
    let state = design_balance(&lossless, number(public.chamber_pressure))?;
    let efficiency = number(public.vacuum_specific_impulse * STANDARD_GRAVITY)
      / lossless.performance(&state)?.chamber_vacuum_exhaust_velocity;
    specification.nozzle.thrust_coefficient_efficiency = efficiency;
    let (state, performance) = sized_for_thrust(
      &Engine::new(specification)?, &state, number(public.thrust),
      number(public.ambient_pressure))?;
    Ok(BalancedEngine {
      state, performance, thrust_coefficient_efficiency: efficiency })
  }
}

#[cfg(test)]
mod tests
{
  use super::*;
  use super::super::highest_pressure::highest_chamber_pressure;

  const CORE: BurnerChemistry<f64> =
    BurnerChemistry::DilutedCore { mixture_ratio: 1.9 };

  fn near(found: f64, expected: f64, tolerance: f64)
  {
    assert!(
      (found / expected - 1.0).abs() < tolerance, "{found} {expected}");
  }

  #[test]
  fn an_independent_program_finds_the_same_balance()
  {
    // CoolProp 8.1.0 (HEOS::Oxygen, HEOS::Methane, limits switched off),
    // Cantera 3.2.0 (equilibrium of the nasa_gas.yaml species) and SciPy's
    // fsolve, with the inputs of `Assumptions::sourced` at 326.5 bar and a
    // mixture ratio of 3.6. Pressures in bar, pump powers in kW for 1 kg/s:
    // r_o, r_f, p_o, p_f, pump outlets, pump powers, turbine outlets in K.
    let materials = MethaneAndOxygen::new().unwrap();
    for (chemistry, expected) in [
      (BurnerChemistry::Equilibrium,
        [57.49826, 0.22116, 615.9627, 679.18284, 815.51941, 937.77232,
          67.60106, 59.23387, 699.54736, 842.5113]),
      (CORE,
        [56.68182, 0.33631, 579.49648, 567.85737, 695.89578, 784.14317,
          57.8333, 49.75166, 707.69178, 852.80338])]
    {
      let given = materials.specification(
        &RAPTOR_3, &Assumptions::sourced(chemistry), None).unwrap();
      let state =
        design_balance(&Engine::new(given).unwrap(), 3.265e7).unwrap();
      let (rich, lean) =
        (state.oxidizer_rich.unwrap(), state.fuel_rich.unwrap());
      let found = [
        rich.mixture_ratio, lean.mixture_ratio, rich.inlet.pressure / 1.0e5,
        lean.inlet.pressure / 1.0e5,
        state.point.oxidizer_discharge_pressure / 1.0e5,
        state.point.fuel_discharge_pressure / 1.0e5,
        state.oxidizer_pump.power() / 1.0e3, state.fuel_pump.power() / 1.0e3,
        rich.outlet.temperature, lean.outlet.temperature];
      for (found, expected) in found.into_iter().zip(expected)
      {
        near(found, expected, 4.0e-4);
      }
    }
  }

  #[test]
  fn the_size_follows_from_thrust_and_specific_impulse()
  {
    let materials = MethaneAndOxygen::new().unwrap();
    let assumed = Assumptions::sourced(BurnerChemistry::Equilibrium);
    let diameter = |engine: &BalancedEngine<f64>|
      (4.0 / core::f64::consts::PI * engine.performance.exit_area).sqrt();
    // published exit diameters; the area ratio of the sea-level engine was
    // estimated from the first, so this closes a circle for that engine
    let engine = materials.balance(&RAPTOR_3, &assumed).unwrap();
    near(diameter(&engine), RAPTOR_3.exit_diameter, 2.0e-3);
    near(engine.performance.thrust(SEA_LEVEL_PRESSURE), 2.451_662_5e6, 1.0e-9);
    near(engine.performance.specific_impulse(0.0), 350.0, 1.0e-9);
    // The flow the FAA's carbon dioxide rate asks for is 750 kg/s (Final EIS
    // LC-39A, Appendix C.2: 447.4 kg/s CO2 an engine).
    near(engine.performance.mass_flow, 447.4 / 44.0095 * 16.0425 * 4.6, 6.0e-3);
    // 40 % of the thrust at sea level is more than 40 % of the chamber
    // pressure: (0.4 * 250 + 13.7) / 263.7, with 13.7 tf of air on the exit.
    near(
      engine.performance.throttle_at_thrust_fraction(
        LOWEST_THRUST_FRACTION, SEA_LEVEL_PRESSURE),
      0.4312, 1.0e-3);
    let old = materials.balance(&RAPTOR_2, &assumed).unwrap();
    near(diameter(&old), RAPTOR_2.exit_diameter, 2.0e-3);
    // The vacuum engine: published diameter 2.30 m. Its specific impulse is an
    // estimate, and 375 s with 275 tf leaves 2.27 m.
    let vacuum = materials.balance(&RAPTOR_3_VACUUM, &assumed).unwrap();
    near(diameter(&vacuum), RAPTOR_3_VACUUM.exit_diameter, 0.015);
    for engine in [engine, old, vacuum]
    {
      assert!(engine.thrust_coefficient_efficiency > 0.96);
      assert!(engine.thrust_coefficient_efficiency < 0.99);
    }
  }

  #[test]
  fn the_pumps_reach_what_was_said_in_public()
  {
    let materials = MethaneAndOxygen::new().unwrap();
    let highest = |chamber_pressure: f64, chemistry|
    {
      let public = PublicEngine { chamber_pressure, ..RAPTOR_3 };
      let state = materials
        .balance(&public, &Assumptions::sourced(chemistry)).unwrap().state;
      (state.point.oxidizer_discharge_pressure,
        state.point.fuel_discharge_pressure)
    };
    // "About 800 atmosphere" on the oxygen side, 2018
    // (https://x.com/elonmusk/status/1008385171744174080).
    let (rich, _) = highest(3.265e7, BurnerChemistry::Equilibrium);
    let (core, _) = highest(3.265e7, CORE);
    assert!(rich > 0.95 * 8.106e7 && rich < 1.05 * 8.106e7, "{rich}");
    assert!(core > 0.80 * 8.106e7 && core < 0.90 * 8.106e7, "{core}");
    // 1000 bar or more behind the pumps at 350 bar: DLR,
    // doi 10.1007/s12567-025-00625-8.
    let (oxygen, methane) = highest(3.5e7, BurnerChemistry::Equilibrium);
    assert!(oxygen > 0.9e8 && methane > 1.0e8, "{oxygen} {methane}");
  }

  #[test]
  fn full_flow_is_compared_with_the_same_parts_on_one_shaft()
  {
    // Pumps up to 800 bar and the turbine temperatures of the assumptions.
    let materials = MethaneAndOxygen::new().unwrap();
    let highest = |chemistry, cycle|
    {
      let given = materials.specification(
        &RAPTOR_3, &Assumptions::sourced(chemistry), cycle).unwrap();
      highest_chamber_pressure(&Engine::new(given).unwrap(), Some(8.0e7))
        .unwrap().chamber_pressure
    };
    let equilibrium = BurnerChemistry::Equilibrium;
    let oxidizer_rich = highest(
      equilibrium, Some(Cycle::OxidizerRichStaged { gas_temperature: 772.0 }));
    near(oxidizer_rich, 2.976e7, 2.0e-3);
    for (chemistry, full, fuel_rich) in
      [(equilibrium, 3.021e7, 2.369e7), (CORE, 3.306e7, 2.620e7)]
    {
      near(highest(chemistry, None), full, 2.0e-3);
      near(
        highest(
          chemistry, Some(Cycle::FuelRichStaged { gas_temperature: 900.0 })),
        fuel_rich, 2.0e-3);
    }
  }

  #[test]
  fn a_bound_just_below_the_end_of_the_data_is_found()
  {
    // The pumps are declared up to 2000 bar and a full step of the path jumps
    // from below 1500 to above 2000 bar.
    let materials = MethaneAndOxygen::<f64>::new().unwrap();
    let given = materials.specification(
      &RAPTOR_3, &Assumptions::sourced(BurnerChemistry::Equilibrium), None)
      .unwrap();
    let engine = Engine::new(given).unwrap();
    let mut last = 0.0_f64;
    for allowed in [1.0e8_f64, 1.5e8, 1.9e8]
    {
      let limit = highest_chamber_pressure(&engine, Some(allowed)).unwrap();
      let point = &limit.state.point;
      near(
        point.oxidizer_discharge_pressure.max(point.fuel_discharge_pressure),
        allowed, 1.0e-8);
      assert!(limit.chamber_pressure > last);
      last = limit.chamber_pressure;
    }
    // without a bound the data end first, and the error says how far they go
    match highest_chamber_pressure(&engine, None).unwrap_err()
    {
      CycleError::DataEndBelowLimit { chamber_pressure, .. } =>
        assert!(chamber_pressure > last, "{chamber_pressure} {last}"),
      other => panic!("{other:?}"),
    }
  }
}
