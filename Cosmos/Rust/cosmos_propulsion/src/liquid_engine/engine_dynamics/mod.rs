//! Start, throttle and shutdown transients of a pump-fed engine.

#[cfg(test)]
mod timing_probe
{
  use std::time::Instant;
  use crate::liquid_engine::cycle::design_balance::design_balance;
  use crate::liquid_engine::cycle::engine::{Cycle, Engine};
  use crate::liquid_engine::cycle::raptor_class::{
    Assumptions, MethaneAndOxygen, RAPTOR_3};
  use crate::liquid_engine::cycle::turbine_gas::{burn, BurnerChemistry};
  use crate::liquid_engine::thermochemistry::equilibrium::{
    equilibrium, CarbonPhase, StartingPoint};
  use crate::liquid_engine::thermochemistry::gas_state::AssignedState;
  use crate::liquid_engine::thermochemistry::reactants::PropellantStream;

  #[test]
  fn probe()
  {
    let materials = MethaneAndOxygen::<f64>::new().unwrap();
    for chemistry in [BurnerChemistry::Equilibrium,
      BurnerChemistry::DilutedCore { mixture_ratio: 1.9 }]
    {
      let given = materials.specification(
        &RAPTOR_3, &Assumptions::sourced(chemistry), None).unwrap();
      let engine = Engine::new(given).unwrap();
      let t0 = Instant::now();
      let state = design_balance(&engine, 3.265e7).unwrap();
      println!("design balance {:?}", t0.elapsed());
      let rich = state.oxidizer_rich.unwrap();
      let lean = state.fuel_rich.unwrap();
      println!("rich r {} T {} p {} rho {} n {} out T {} rho {}",
        rich.mixture_ratio, rich.inlet.temperature, rich.inlet.pressure,
        rich.inlet.density, rich.inlet.isentropic_exponent,
        rich.outlet.temperature, rich.outlet.density);
      println!("lean r {} T {} p {} rho {} n {} out T {} rho {}",
        lean.mixture_ratio, lean.inlet.temperature, lean.inlet.pressure,
        lean.inlet.density, lean.inlet.isentropic_exponent,
        lean.outlet.temperature, lean.outlet.density);
      let ox_h = given.oxidizer.tank_enthalpy()
        + state.oxidizer_pump.specific_work;
      let fu_h = given.fuel.tank_enthalpy() + state.fuel_pump.specific_work;
      let ox = given.oxidizer.stream_at(ox_h);
      let fu = given.fuel.stream_at(fu_h);
      let fj = given.fuel.stream_at(state.jacket_outlet_enthalpy);
      for r in [20.0, 30.0, 40.0, 57.5, 80.0, 150.0, 300.0, 1000.0]
      {
        let t0 = Instant::now();
        let burnt = burn(given.table, &given.oxidizer_rich_gas, &ox, &fu,
          &given.fuel, r, rich.inlet.pressure, "probe");
        match burnt
        {
          Ok(b) =>
          {
            let t1 = Instant::now();
            let out = b.gas.expand(&b.state, rich.outlet.pressure, 1.0);
            println!("ox-rich r {r} T {} rho {} n {} burn {:?} expand {:?} {:?}",
              b.state.temperature, b.state.density,
              b.state.isentropic_exponent, t1 - t0, t1.elapsed(),
              out.map(|o| b.state.specific_enthalpy - o.specific_enthalpy));
          }
          Err(e) => println!("ox-rich r {r} failed {e:?} {:?}", t0.elapsed()),
        }
      }
      for r in [0.02, 0.05, 0.1, 0.15, 0.22, 0.3, 0.4, 0.5, 0.7, 1.0]
      {
        let t0 = Instant::now();
        let burnt = burn(given.table, &given.fuel_rich_gas, &ox, &fj,
          &given.fuel, r, lean.inlet.pressure, "probe");
        match burnt
        {
          Ok(b) => println!("fuel-rich r {r} T {} rho {} n {} burn {:?}",
              b.state.temperature, b.state.density,
              b.state.isentropic_exponent, t0.elapsed()),
          Err(e) => println!("fuel-rich r {r} failed {e:?} {:?}", t0.elapsed()),
        }
      }
      // chamber
      let chamber = engine.chamber_stream(&state).unwrap();
      for r in [0.2, 0.5, 1.0, 2.0, 3.6, 6.0, 20.0, 60.0]
      {
        let mixture = PropellantStream::mixed(
          given.oxidizer.datum(), given.fuel.datum(), r).unwrap();
        let stream = mixture.with_added_enthalpy(
          chamber.specific_enthalpy() - mixture.specific_enthalpy());
        let t0 = Instant::now();
        let gas = equilibrium(given.table, stream.element_amounts(),
          AssignedState::SpecificEnthalpy(stream.specific_enthalpy()),
          3.265e7, CarbonPhase::GasOnly, &StartingPoint::cold());
        println!("chamber r {r} {:?} T {} M {} gamma_f {} {:?}",
          gas.status, gas.temperature, gas.molar_mass,
          gas.frozen_heat_capacity_ratio(), t0.elapsed());
      }
      if let Cycle::FullFlow { .. } = given.cycle {}
    }
  }
}
