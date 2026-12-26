//! Start a pump-fed engine from rest, let it settle, shut it down, and print
//! the history as TSV and the main results as comments.
//!
//!   cargo run --release -p cosmos_propulsion \
//!     --example engine_transient -- full_flow
//!
//! Engines: full_flow, gas_generator. Their inertias, volumes, lines and valve
//! times are invented (`engine_dynamics::demonstration`): the output shows
//! what the equations do and not how a real engine starts.

use cosmos_propulsion::liquid_engine::cycle::raptor_class::MethaneAndOxygen;
use cosmos_propulsion::liquid_engine::cycle::turbine_gas::BurnerChemistry;
use cosmos_propulsion::liquid_engine::engine_dynamics::demonstration::{
  full_flow_run, gas_generator_run, CUTOFF_TIME};
use cosmos_propulsion::liquid_engine::engine_dynamics::simulation::{
  Controls, Simulation};
use cosmos_propulsion::liquid_engine::engine_dynamics::throttling::{
  engine_modes, shaft_times, throttle_step};
use cosmos_propulsion::liquid_engine::engine_dynamics::DynamicsError;

const STEP: f64 = 5.0e-4;
const END: f64 = CUTOFF_TIME + 1.0;
const STEPS_PER_ROW: usize = 100;

/// Combustion lag for the chug margin, s. An assumption: no source gives one
/// at these pressures.
const COMBUSTION_LAG: f64 = 2.0e-4;

fn main() -> Result<(), DynamicsError<f64>>
{
  let name = std::env::args().nth(1).unwrap_or("full_flow".to_string());
  let materials = MethaneAndOxygen::new()?;
  // the lines whose valves set the power, and how long a change takes, s
  let (mut run, throttled, settling_time) = match name.as_str()
  {
    "full_flow" => (
      full_flow_run(&materials, BurnerChemistry::Equilibrium)?, [1, 2], 0.8),
    "gas_generator" => (gas_generator_run(&materials)?, [2, 3], 5.0),
    _ =>
    {
      eprintln!("engines: full_flow, gas_generator");
      std::process::exit(2);
    }
  };
  print!("time\tchamber_pressure_ratio\tmixture_ratio\tvacuum_thrust");
  (0..run.model().shafts.len()).for_each(|k| print!("\tspeed_{k}"));
  (0..run.model().volumes.len()).for_each(|k| print!("\ttemperature_{k}"));
  (0..run.model().volumes.len()).for_each(|k| print!("\tpressure_{k}"));
  println!();
  let print_row = |run: &Simulation<f64>| -> Result<(), DynamicsError<f64>>
  {
    let now = run.instant()?;
    print!("{:.4}\t{:.5}\t{:.4}\t{:.4e}", run.time(),
      run.chamber_pressure_ratio(), run.mixture_ratio(), now.vacuum_thrust);
    now.speeds.iter().for_each(|speed| print!("\t{speed:.1}"));
    now.volumes.iter().for_each(|gas| print!("\t{:.1}", gas.temperature));
    now.volumes.iter().for_each(|gas| print!("\t{:.4e}", gas.pressure));
    println!();
    Ok(())
  };
  print_row(&run)?;
  let mut count = 0;
  let mut at_ninety = None;
  let mut row = |run: &Simulation<f64>|
  {
    count += 1;
    if at_ninety.is_none() && run.chamber_pressure_ratio() >= 0.9
    {
      at_ninety = Some(run.time());
    }
    if count % STEPS_PER_ROW == 0 { print_row(run) } else { Ok(()) }
  };
  run.run(CUTOFF_TIME, STEP, &mut row)?;
  let settled = run.chamber_pressure_ratio();
  let thrust = run.instant()?.vacuum_thrust;
  let (before, unburnt) = (run.impulse(), run.unburnt());
  run.run(END, STEP, &mut row)?;

  let watch = run.watch();
  println!("# start: 90 % of the chamber pressure at {at_ninety:?} s, \
    {settled:.6} of it at cut-off");
  println!("# start: unburnt oxidizer {:.2} kg, fuel {:.2} kg",
    unburnt.0, unburnt.1);
  let impulse = run.impulse() - before;
  println!("# shutdown: vacuum impulse {impulse:.4e} N s, {:.4} s of full \
    thrust; at the end {:.5} of the chamber pressure",
    impulse / thrust, run.chamber_pressure_ratio());
  println!("# shutdown: left in the domes {:.3?} kg", run.dome_masses());
  println!("# hottest gas before the turbines {:?}", watch.turbine_temperature);
  println!("# least cavitation margin, m {:?}", watch.cavitation_margin);
  println!("# flameouts by volume {:?}", watch.flameouts);

  // the bottles stay shut, so they do not matter for what follows
  let model = run.model().clone();
  println!("# J omega^2 / P of the shafts {:?} s", shaft_times(&model));
  let steady =
    Simulation::at_design(model.clone(), Controls::steady(&model)?)?;
  for mode in engine_modes(&steady)?
  {
    println!("# mode {:.4} + {:.4} i 1/s, residual {:.1e}",
      mode.real, mode.imaginary, mode.residual);
  }
  println!("# position\tchamber_pressure_ratio\tmixture_ratio\ttime_constant\
    \tleast_stiffness\tchug_margin");
  for position in [0.99, 0.6, 0.4, 0.3, 0.2, 0.15, 0.1]
  {
    let mut positions = vec![1.0; model.lines.len()];
    throttled.iter().for_each(|&line| positions[line] = position);
    match throttle_step(&model, &positions, settling_time, STEP, COMBUSTION_LAG)
    {
      Ok(point) => println!("# {position}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}",
        point.chamber_pressure_ratio, point.mixture_ratio,
        point.time_constant, point.least_stiffness, point.chug_margin),
      Err(error) => println!("# {position}\t{error:?}"),
    }
  }
  Ok(())
}
