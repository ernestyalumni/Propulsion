//! Whole engines: the balance as steady state, conservation, small changes,
//! start and shutdown. Note, section 15.

use super::demonstration::*;
use super::network::*;
use super::simulation::*;
use super::stiff::rosenbrock_step;
use super::throttling::*;
use super::valve::ValveSchedule;
use super::DynamicsError;
use crate::liquid_engine::cycle::raptor_class::MethaneAndOxygen;
use crate::liquid_engine::cycle::turbine_gas::BurnerChemistry;

fn gas_generator() -> EngineModel<f64>
{
  gas_generator_engine(&MethaneAndOxygen::new().unwrap()).unwrap()
}

fn full_flow(chemistry: BurnerChemistry<f64>) -> EngineModel<f64>
{
  full_flow_engine(&MethaneAndOxygen::new().unwrap(), chemistry).unwrap()
}

fn at_design(model: &EngineModel<f64>) -> Simulation<f64>
{
  let controls = Controls::steady(model).unwrap();
  Simulation::at_design(model.clone(), controls).unwrap()
}

/// From open to `position` for the `lines`, evenly within `duration`, s.
fn moving_valves(
  model: &EngineModel<f64>, lines: &[usize], position: f64, duration: f64)
  -> Controls<f64>
{
  let mut controls = Controls::steady(model).unwrap();
  for &line in lines
  {
    controls.line_valves[line] = ValveSchedule::new(
      vec![0.0, duration], vec![1.0, position], f64::INFINITY).unwrap();
  }
  controls
}

fn close(found: f64, expected: f64, relative: f64)
{
  assert!((found / expected - 1.0).abs() < relative, "{found} {expected}");
}

#[test]
fn every_rate_vanishes_at_the_balance_of_the_cycle()
{
  for model in [
    gas_generator(), full_flow(BurnerChemistry::Equilibrium),
    full_flow(BurnerChemistry::DilutedCore { mixture_ratio: 1.9 })]
  {
    let mut simulation = at_design(&model);
    let scales = model.scales();
    // the balance itself leaves 1e-10 of the power of a turbine
    for (k, rate) in simulation.rates().unwrap()[..scales.len()].iter()
      .enumerate()
    {
      assert!((rate / scales[k]).abs() < 1.0e-9, "{k} {}", rate / scales[k]);
    }
    simulation.run(0.02, 1.0e-3, |_| Ok(())).unwrap();
    assert!((simulation.chamber_pressure_ratio() - 1.0).abs() < 1.0e-10);
  }
}

#[test]
fn a_run_from_rest_to_shutdown_keeps_mass_and_energy()
{
  let materials = MethaneAndOxygen::new().unwrap();
  let mut run = gas_generator_run(&materials).unwrap();
  let start = run.ledger();
  let mut pumped_before = 0.0;
  run.run(CUTOFF_TIME, 1.0e-3, |_| Ok(())).unwrap();
  // the start ends at the balance the model was frozen from
  close(run.chamber_pressure_ratio(), 1.0, 1.0e-3);
  close(run.mixture_ratio(), 3.2, 1.0e-3);
  let thrust = run.instant().unwrap().vacuum_thrust;
  let impulse = run.impulse();
  for tank in [Accumulator::PumpedOxidizer, Accumulator::PumpedFuel]
  {
    pumped_before += run.accumulated(tank);
  }
  run.run(CUTOFF_TIME + 0.5, 1.0e-3, |_| Ok(())).unwrap();

  let end = run.ledger();
  let pumped = run.accumulated(Accumulator::PumpedOxidizer)
    + run.accumulated(Accumulator::PumpedFuel);
  assert!((end.mass - start.mass).abs() < 1.0e-9 * pumped,
    "{:e}", (end.mass - start.mass) / pumped);
  let energy = run.accumulated(Accumulator::InjectedEnthalpy).abs();
  assert!((end.gas_energy - start.gas_energy).abs() < 1.0e-9 * energy,
    "{:e}", (end.gas_energy - start.gas_energy) / energy);
  let work = run.state()[run.model().shaft_accumulator(0)];
  // the rotor is kept to the error of the integration only
  assert!((end.rotor_energy[0] - start.rotor_energy[0]).abs() < 2.0e-3 * work,
    "{:e}", (end.rotor_energy[0] - start.rotor_energy[0]) / work);

  // what was injected before ignition is counted
  let (oxidizer, fuel) = run.unburnt();
  assert!(oxidizer > 0.1 && fuel > 0.1, "{oxidizer} {fuel}");
  // shut: no flow, full domes, pressure of the ambient
  let now = run.instant().unwrap();
  assert!(now.lines.iter().all(|line| line.flow == 0.0));
  for ((line, mass), found) in
    run.model().lines.iter().zip(run.dome_masses()).zip(&now.lines)
  {
    let full = line.priming_mass(
      run.model().pumps[line.pump].density, found.back_pressure);
    // The spring of a dome is stiffer than a step resolves: when its valve
    // seats, the dome drains 0.4 % too far at this step, half that at half.
    close(*mass, full, 5.0e-3);
    assert!(*mass < full * (1.0 + 1.0e-4), "{mass} {full}");
  }
  close(now.volumes[2].pressure, 101_325.0, 0.02);
  // thrust ends within the closing time and the blow-down
  let shutdown = (run.impulse() - impulse) / thrust;
  assert!(shutdown > 0.05 && shutdown < 0.4, "{shutdown}");
  assert!(run.accumulated(Accumulator::NozzleMass) < pumped);
  assert!(pumped > pumped_before);

  // hottest gas, highest speed and suction were watched
  let watch = run.watch();
  assert!(watch.turbine_temperature[0].value > 899.0);
  close(watch.speed_ratio[0].value, 1.0, 0.05);
  assert!(watch.cavitation_margin[0].value < 0.0);
}

#[test]
fn the_full_flow_engine_starts_from_rest_and_reaches_the_balance()
{
  let materials = MethaneAndOxygen::new().unwrap();
  let start = ||
  {
    let mut run =
      full_flow_run(&materials, BurnerChemistry::Equilibrium).unwrap();
    run.run(0.05, 1.0e-3, |_| Ok(())).unwrap();
    run
  };
  let (mut run, again) = (start(), start());
  assert_eq!(run.state(), again.state());
  run.run(1.2, 1.0e-3, |_| Ok(())).unwrap();
  close(run.chamber_pressure_ratio(), 1.0, 1.0e-4);
  close(run.mixture_ratio(), 3.6, 1.0e-4);
  let now = run.instant().unwrap();
  close(now.speeds[0], 1500.0, 1.0e-4);
  close(now.speeds[1], 3000.0, 1.0e-4);
}

#[test]
fn without_an_igniter_everything_leaves_unburnt()
{
  let materials = MethaneAndOxygen::new().unwrap();
  let mut controls = Controls::steady(&gas_generator()).unwrap();
  for igniter in &mut controls.igniters
  {
    igniter.off_time = 0.0;
  }
  let mut run = Simulation::at_rest(
    gas_generator_engine(&materials).unwrap(), controls, 293.15).unwrap();
  run.run(0.3, 1.0e-3, |now|
  {
    // nothing is injected before the volume of a dome is full
    let found = now.instant()?;
    for (k, line) in now.model().lines.iter().enumerate()
    {
      let filled = now.dome_masses()[k]
        / (now.model().pumps[line.pump].density * line.dome_volume);
      assert_eq!(now.flags().primed[k], filled > 1.0 - 1.0e-5, "{k} {filled}");
      assert!(filled > 1.0 - 1.0e-5 || found.lines[k].injected_flow == 0.0);
    }
    Ok(())
  }).unwrap();
  assert!(run.flags().primed[0] && run.flags().primed[1]);
  let (oxidizer, fuel) = run.unburnt();
  assert!(oxidizer > 1.0 && fuel > 1.0, "{oxidizer} {fuel}");
  assert_eq!(run.accumulated(Accumulator::InjectedEnthalpy), 0.0);
  close(run.instant().unwrap().volumes[2].pressure, 101_325.0, 1.0e-6);
  // the tank head turns the pumps a little, and no gas the turbine
  assert!(run.watch().speed_ratio[0].value < 0.1);
}

#[test]
fn a_step_converges_with_the_second_order_and_so_does_the_rotor_energy()
{
  let model = gas_generator();
  let end = 0.02;
  let run = |step: f64|
  {
    let mut run = Simulation::at_design(
      model.clone(), moving_valves(&model, &[0, 1, 2, 3], 0.4, end)).unwrap();
    let before = run.ledger().rotor_energy[0];
    run.run(end, step, |_| Ok(())).unwrap();
    (run.chamber_pressure_ratio(), run.ledger().rotor_energy[0] - before)
  };
  // At four times these steps the fast parts are not resolved and the ratio
  // is 3.1.
  let [(p1, e1), (p2, e2), (p4, _)] =
    [run(5.0e-5), run(2.5e-5), run(1.25e-5)];
  let ratio = (p1 - p2) / (p2 - p4);
  assert!((ratio - 4.0).abs() < 0.2, "{ratio}");
  assert!((e1 / e2 - 4.0).abs() < 0.1, "{e1:e} {e2:e}");
}

/// The same equations by the classical Runge-Kutta method at a step far below
/// their fastest time.
#[test]
fn an_explicit_method_agrees()
{
  let model = gas_generator();
  let end = 0.02;
  let controls = moving_valves(&model, &[0, 1, 2, 3], 0.5, end);
  let mut run =
    Simulation::at_design(model.clone(), controls.clone()).unwrap();
  let flags = run.flags().clone();
  let mut state = run.state().to_vec();
  let rate = |time: f64, state: &[f64]| model.rates(&flags, &Openings {
    lines: controls.line_valves.iter()
      .map(|valve| valve.commanded(time)).collect(),
    supplies: Vec::new(),
  }, state).unwrap();
  let step = 2.0e-6;
  let moved = |state: &[f64], slope: &[f64], by: f64| -> Vec<f64>
  {
    state.iter().zip(slope).map(|(y, k)| y + by * k).collect()
  };
  for k in 0..10_000
  {
    let time = k as f64 * step;
    let k1 = rate(time, &state);
    let k2 = rate(time + step / 2.0, &moved(&state, &k1, step / 2.0));
    let k3 = rate(time + step / 2.0, &moved(&state, &k2, step / 2.0));
    let k4 = rate(time + step, &moved(&state, &k3, step));
    for j in 0..state.len()
    {
      state[j] += step / 6.0 * (k1[j] + 2.0 * (k2[j] + k3[j]) + k4[j]);
    }
  }
  run.run(end, 5.0e-5, |_| Ok(())).unwrap();
  for (k, scale) in model.scales().iter().enumerate()
  {
    let off = (run.state()[k] - state[k]) / scale;
    assert!(off.abs() < 1.0e-3, "{k} {off:e}");
  }
}

#[test]
fn the_slowest_mode_is_the_decay_of_a_record()
{
  for model in [gas_generator(), full_flow(BurnerChemistry::Equilibrium)]
  {
    let steady = at_design(&model);
    let [slow, _] = engine_modes(&steady).unwrap();
    assert!(slow.residual < 1.0e-7 && slow.imaginary == 0.0);
    // NumPy 2.5.5, linalg.eigvals of the same matrix of the full-flow engine
    if model.shafts.len() == 2
    {
      close(slow.real, -25.6963421, 1.0e-6);
    }
    let scales = model.scales();
    let rate = |_: f64, state: &[f64]|
      model.rates(steady.flags(), steady.openings(), state).unwrap();
    let away = |state: &[f64]|
      (state[0] - steady.state()[0]) / scales[0];
    // e-foldings in one time constant after a deviation of this size
    let decay = |size: f64|
    {
      let mut state = steady.state().to_vec();
      for (k, scale) in scales.iter().enumerate()
      {
        state[k] += size * slow.direction[k] * scale;
      }
      let before = away(&state);
      let step = 0.01 * slow.time_constant();
      for k in 0..100
      {
        state = rosenbrock_step(
          &rate, k as f64 * step, &state, step, &scales, scales.len())
          .unwrap();
      }
      -(away(&state) / before).ln()
    };
    // The gas tables have a corner at the design point, so that the decay is
    // not the same on both sides; the central difference is between them.
    let (above, below) = (decay(1.0e-4), decay(-1.0e-4));
    assert!((above - 1.0).abs() < 0.01 && (below - 1.0).abs() < 0.01,
      "{above} {below}");
    assert!((0.5 * (above + below) - 1.0).abs() < 1.0e-3, "{above} {below}");
  }
}

#[test]
fn a_small_step_of_the_valves_takes_the_time_of_the_slowest_mode()
{
  let model = full_flow(BurnerChemistry::Equilibrium);
  let [slow, _] = engine_modes(&at_design(&model)).unwrap();
  let shut = |duration: f64, position: f64| throttle_step(
    &model, &[1.0, position, position, 1.0], duration, 1.0e-3, 2.0e-4).unwrap();
  let point = shut(0.4, 0.99);
  close(point.time_constant, slow.time_constant(), 0.05);
  close(shut(0.8, 0.99).time_constant, point.time_constant, 2.0e-3);
  assert!(point.chamber_pressure_ratio < 1.0);
  // The natural unit is the time of the shafts.
  let shafts = shaft_times(&model);
  let ratio = point.time_constant / shafts[0].max(shafts[1]);
  assert!(ratio > 0.3 && ratio < 1.5, "{ratio}");
  // a liquid injector loses its stiffness with the flow
  let deep = shut(0.4, 0.3);
  assert!(deep.chamber_pressure_ratio < 0.85);
  assert!(deep.least_stiffness < 0.6 * point.least_stiffness);
  assert!(deep.chug_margin < point.chug_margin);
}

/// Note, Eq. 13.1: a constant torque alone, and against a pump at no flow.
#[test]
fn a_shaft_alone_follows_its_closed_forms()
{
  let model = gas_generator();
  let (shaft, unit) = (&model.shafts[0], &model.pumps[0]);
  let inertia = shaft.rotor.moment_of_inertia();
  let torque = 5000.0;
  let load = unit.pump.state(shaft.design_speed, 0.0, unit.density).torque
    / (shaft.design_speed * shaft.design_speed);
  let (end, count) = (0.4, 400);
  for load in [0.0, load]
  {
    let rate = |_: f64, y: &[f64]|
    {
      let pump = if load > 0.0
      {
        unit.pump.state(y[0], 0.0, unit.density).torque
      }
      else { 0.0 };
      vec![shaft.rotor.angular_acceleration(y[0], torque, pump)]
    };
    let mut speed = vec![0.0];
    for k in 0..count
    {
      let step = end / count as f64;
      speed = rosenbrock_step(
        &rate, k as f64 * step, &speed, step, &[shaft.design_speed], 1)
        .unwrap();
    }
    let expected = if load > 0.0
    {
      (torque / load).sqrt() * (end * (load * torque).sqrt() / inertia).tanh()
    }
    else { torque * end / inertia };
    close(speed[0], expected, 1.0e-5);
  }
}

/// Note, section 3: a dome that has just been filled has the pressure behind
/// its injector, so that nothing jumps when injection begins.
#[test]
fn a_dome_begins_to_inject_at_the_pressure_behind_it()
{
  let model = gas_generator();
  let steady = at_design(&model);
  let before = steady.instant().unwrap();
  let mut state = steady.state().to_vec();
  let first = model.shafts.len() + model.lines.len();
  for (k, line) in model.lines.iter().enumerate()
  {
    state[first + k] = line.priming_mass(
      model.pumps[line.pump].density, before.lines[k].back_pressure);
  }
  let now = model.evaluate(steady.flags(), steady.openings(), &state).unwrap();
  for line in &now.lines
  {
    close(line.dome_pressure, line.back_pressure, 1.0e-9);
    assert!(line.injected_flow < 1.0e-3 * line.flow_rate);
  }
}

#[test]
fn a_supply_needs_a_place_and_a_program_a_valve_for_each_line()
{
  let model = gas_generator();
  assert!(model.clone().with_supply(3, 1.0e-4, 1.0e7, 293.0).is_err());
  for (area, pressure, temperature) in [
    (0.0, 1.0e7, 293.0), (1.0e-4, f64::NAN, 293.0), (1.0e-4, 1.0e7, -1.0)]
  {
    assert!(
      model.clone().with_supply(0, area, pressure, temperature).is_err());
  }
  let mut controls = Controls::steady(&model).unwrap();
  controls.line_valves.pop();
  assert!(matches!(
    Simulation::at_design(model.clone(), controls),
    Err(DynamicsError::InvalidInput { name: "number of line valves", .. })));
  let mut run = at_design(&model);
  assert!(run.advance(0.0).is_err() && run.advance(f64::NAN).is_err());
}
