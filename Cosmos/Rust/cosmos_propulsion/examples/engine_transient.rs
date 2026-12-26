use cosmos_propulsion::liquid_engine::cycle::raptor_class::MethaneAndOxygen;
use cosmos_propulsion::liquid_engine::cycle::turbine_gas::BurnerChemistry;
use cosmos_propulsion::liquid_engine::engine_dynamics::demonstration::*;
use cosmos_propulsion::liquid_engine::engine_dynamics::simulation::*;
use cosmos_propulsion::liquid_engine::engine_dynamics::throttling::*;
use cosmos_propulsion::liquid_engine::engine_dynamics::valve::ValveSchedule;

fn main()
{
  let a: Vec<f64> = std::env::args().skip(1).map(|x| x.parse().unwrap()).collect();
  let m = MethaneAndOxygen::new().unwrap();
  for ff in [a[9] > 0.5]
  {
    let model = if ff { full_flow_engine(&m, BurnerChemistry::Equilibrium) } else { gas_generator_engine(&m) }.unwrap();
    println!("shaft times {:?}", shaft_times(&model));
    for v in &model.volumes { println!("X {:.4} {:.4} T {:.1} p {:.3e} n {}  [{:.4} {:.4}] T {:.0} {:.0}", v.design_state.oxidizer_fraction, v.design_state.expansion_ratio, v.design_state.temperature, v.design_state.pressure, v.table.nodes().len(), v.table.lowest(), v.table.highest(), v.table.nodes()[0].temperature, v.table.nodes().last().unwrap().temperature); }
    println!("turb {:?}", model.turbines.iter().map(|t| (t.effective_nozzle_area, t.mean_radius, t.shaft_work_fraction)).collect::<Vec<_>>());
    println!("lines {:?}", model.lines.iter().map(|t| (t.design_flow, t.resistance*t.design_flow*t.design_flow/model.pumps[t.pump].density)).collect::<Vec<_>>());
    let sim = Simulation::at_design(model.clone(), Controls::steady(&model).unwrap()).unwrap();
    match engine_modes(&sim) { Ok(modes) => for k in modes { println!("mode {} {} res {:e} dir {:.2?}", k.real, k.imaginary, k.residual, k.direction); }, Err(e) => println!("{e:?}") }
    let mut sim2 = sim.clone();
    println!("steady run {:?}", sim2.run(0.5, 1.0e-3, |_| Ok(())));
    println!("pc {} speeds {:?}", sim2.chamber_pressure_ratio()-1.0, sim2.watch().speed_ratio);
    // start
    let model = if ff { model.with_supply(0, a[0], a[1], 293.15).unwrap().with_supply(1, a[2], a[1], 293.15).unwrap() } else { model.with_supply(0, a[3], a[1], 293.15).unwrap() };
    let open = |t: f64| ValveSchedule::new(vec![0.0, t, t + 0.2], vec![0.0, 0.0, 1.0], 100.0).unwrap();
    let spin = ValveSchedule::new(vec![0.0, 0.05, a[4], a[4]+0.1], vec![0.0, 1.0, 1.0, 0.0], 100.0).unwrap();
    let controls = Controls { line_valves: if ff { vec![open(a[5]), open(a[6]), open(a[7]), open(a[8])]} else {vec![open(a[5]), open(a[6]), open(a[7]), open(a[8])]},
      supply_valves: vec![spin; model.supplies.len()],
      igniters: vec![Igniter { on_time: 0.0, off_time: 2.0, minimum_pressure: 1.0e5 }; model.volumes.len()] };
    let mut sim = Simulation::at_rest(model, controls, 293.15).unwrap();
    let mut n = 0;
    let r = sim.run(3.0, 5.0e-4, |s| { n += 1; if a.len() > 10 && n % 100 == 0 { let i = s.instant()?; println!("{:.3} pc {:.4} n {:.3?} T {:.0?} p {:.1?} mdot {:.1?} {}{}", s.time(), s.chamber_pressure_ratio(),
      i.speeds, i.volumes.iter().map(|v| v.temperature).collect::<Vec<_>>(), i.volumes.iter().map(|v| v.pressure/1e5).collect::<Vec<_>>(), i.lines.iter().map(|v| v.flow).collect::<Vec<_>>(), s.flags().lit.iter().map(|&b| if b {'L'} else {'-'}).collect::<String>(), s.flags().primed.iter().map(|&b| if b {'P'} else {'-'}).collect::<String>()); } Ok(()) });
    println!("{r:?} {} {:?}", sim.time(), sim.watch());
    let w = sim.watch(); println!("SUM {:.3} {:.4} {:?} {:.0?} {:.0?} unb {:.1?}", sim.time(), sim.chamber_pressure_ratio(), w.flameouts, w.turbine_temperature.iter().map(|x| x.value).collect::<Vec<_>>(), w.cavitation_margin.iter().map(|x| x.value).collect::<Vec<_>>(), sim.unburnt());
  }
}
