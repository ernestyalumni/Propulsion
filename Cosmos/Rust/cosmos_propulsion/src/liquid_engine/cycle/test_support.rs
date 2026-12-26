//! Engines for the tests: one set of plausible parts for every cycle.

use super::super::propellants::compressed_liquid::CompressedLiquid;
use super::super::propellants::substances::{
  methane, oxygen, parahydrogen, rocket_propellant_1, ReferenceFluid};
use super::super::thermochemistry::reactants::PropellantStream;
use super::super::thermochemistry::species::{Species, ThermodynamicTable};
use super::components::{
  Efficiencies, JacketHeat, PressureLoss, PressureLosses};
use super::engine::{Cycle, Engine, EngineSpecification, MainNozzle};
use super::propellant_feed::PropellantFeed;
use super::turbine_gas::{BurnerChemistry, GasModel, MainComponent};

/// Far above any pump that was built, so that the limit of a cycle is seen and
/// not the end of the data.
pub const DECLARED_PRESSURE: f64 = 4.0e8;

pub struct Materials
{
  pub table: ThermodynamicTable<f64>,
  pub oxygen: ReferenceFluid<f64>,
  pub methane: ReferenceFluid<f64>,
  pub hydrogen: ReferenceFluid<f64>,
  pub kerosene: CompressedLiquid<f64>,
}

impl Materials
{
  pub fn new() -> Self
  {
    Self {
      table: ThermodynamicTable::new(),
      oxygen: oxygen().unwrap(),
      methane: methane().unwrap(),
      hydrogen: parahydrogen().unwrap(),
      kerosene: rocket_propellant_1().unwrap(),
    }
  }

  pub fn gas<'a>(&'a self, fluid: &'a ReferenceFluid<f64>)
    -> GasModel<'a, f64>
  {
    GasModel {
      chemistry: BurnerChemistry::Equilibrium,
      main_component: Some(
        MainComponent::new(fluid.residual(), DECLARED_PRESSURE).unwrap()),
    }
  }

  /// Oxygen and methane at their boiling points under 4 bar.
  pub fn methane_engine(&self, cycle: Cycle<f64>)
    -> EngineSpecification<'_, f64>
  {
    EngineSpecification {
      table: &self.table,
      oxidizer: PropellantFeed::of_species(
        &self.oxygen, Species::Oxygen, 90.0, 4.0e5).unwrap()
        .continued_to(DECLARED_PRESSURE).unwrap(),
      fuel: PropellantFeed::of_species(
        &self.methane, Species::Methane, 111.0, 4.0e5).unwrap()
        .continued_to(DECLARED_PRESSURE).unwrap(),
      mixture_ratio: 3.6,
      cycle,
      efficiencies: Efficiencies {
        oxidizer_pump: 0.78,
        fuel_pump: 0.76,
        kick_pump: 0.6,
        oxidizer_rich_turbine: 0.8,
        fuel_rich_turbine: 0.79,
      },
      pressure_losses: PressureLosses {
        line: PressureLoss { fraction: 0.02, constant: 5.0e4 },
        jacket: PressureLoss::proportional(0.12),
        preburner_injector: PressureLoss::proportional(0.12),
        liquid_injector: PressureLoss::proportional(0.2),
        gas_injector: PressureLoss::proportional(0.1),
        face_pressure_ratio: 1.0,
      },
      jacket_heat: JacketHeat {
        per_propellant: 6.0e4, reference_chamber_pressure: 3.0e7 },
      oxidizer_rich_gas: self.gas(&self.oxygen),
      fuel_rich_gas: self.gas(&self.methane),
      nozzle: MainNozzle {
        area_ratio: 40.0,
        characteristic_velocity_efficiency: 0.98,
        thrust_coefficient_efficiency: 0.98,
      },
    }
  }

  pub fn kerosene_engine(&self, cycle: Cycle<f64>)
    -> EngineSpecification<'_, f64>
  {
    let mut engine = self.methane_engine(cycle);
    engine.fuel = PropellantFeed::new(
      &self.kerosene, PropellantStream::rp_1(), None, 293.15, 4.0e5).unwrap()
      .continued_to(DECLARED_PRESSURE).unwrap();
    engine.mixture_ratio = 2.6;
    engine.jacket_heat = JacketHeat::none();
    engine.fuel_rich_gas.main_component = None;
    engine
  }
}

pub fn full_flow() -> Cycle<f64>
{
  Cycle::FullFlow {
    oxidizer_rich_temperature: 750.0, fuel_rich_temperature: 850.0 }
}

pub fn gas_generator() -> Cycle<f64>
{
  Cycle::GasGenerator {
    gas_temperature: 900.0,
    turbine_pressure_ratio: 15.0,
    generator_pressure_ratio: 0.8,
    exhaust_area_ratio: 4.0,
    exhaust_efficiency: 0.95,
  }
}

pub fn expander() -> Cycle<f64>
{
  Cycle::Expander { highest_temperature: 900.0, bypass_fraction: 0.1 }
}

/// The cycles with turbines.
pub fn pumped_cycles() -> [Cycle<f64>; 5]
{
  [
    gas_generator(),
    expander(),
    Cycle::OxidizerRichStaged { gas_temperature: 750.0 },
    Cycle::FuelRichStaged { gas_temperature: 850.0 },
    full_flow(),
  ]
}

pub fn engine(specification: EngineSpecification<'_, f64>)
  -> Engine<'_, f64>
{
  Engine::new(specification).unwrap()
}
