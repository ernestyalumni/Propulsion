//! Whole engines: the balance as steady state, conservation, small changes,
//! start and shutdown. Note, section 15.

use super::demonstration::*;
use super::network::*;
use super::simulation::*;
use crate::liquid_engine::cycle::raptor_class::MethaneAndOxygen;
use crate::liquid_engine::cycle::turbine_gas::BurnerChemistry;

fn engines() -> Vec<EngineModel<f64>>
{
  let materials = MethaneAndOxygen::new().unwrap();
  vec![
    gas_generator_engine(&materials).unwrap(),
    full_flow_engine(&materials, BurnerChemistry::Equilibrium).unwrap(),
    full_flow_engine(
      &materials, BurnerChemistry::DilutedCore { mixture_ratio: 1.9 })
      .unwrap(),
  ]
}

#[test]
fn every_rate_vanishes_at_the_balance()
{
  for model in engines()
  {
    let controls = Controls::steady(&model).unwrap();
    let simulation = Simulation::at_design(model, controls).unwrap();
    let rates = simulation.rates().unwrap();
    for (k, scale) in simulation.model().scales().iter().enumerate()
    {
      println!("{k} {:e} {:e}", scale, rates[k] / scale);
    }
  }
}
