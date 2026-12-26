# Handover: engine_dynamics (start, throttling and shutdown of an engine)

## What this is

A transient model of pump-fed liquid rocket engines. Gas volumes hold mass and
energy, liquid lines have inertia, domes behind the valves fill before anything
is injected, shafts are turned by turbines and held back by pumps. The steady
state is the balance of the `cycle` module. Two engines are built: full-flow
staged combustion (two shafts, two preburners) and a gas generator engine (one
shaft).

The derivation is `documents/derivations/EngineTransients.md`. Its section 14
lists what is not modeled, section 16 the interface, section 17 the constants.
There is a Rust version and no C++ version.

**All inertias, speeds, volumes, line sizes, valve times and start sequences in
the module `demonstration` are invented**, because none are public. The results
test the equations and predict no real engine.

## State

Works. 36 tests pass, the example runs both engines from rest through a start, a
steady run and a shutdown. From `Cosmos/Rust`:

```
cargo test -p cosmos_propulsion engine_dynamics
cargo run --release -p cosmos_propulsion --example engine_transient -- full_flow
cargo run --release -p cosmos_propulsion --example engine_transient -- gas_generator
```

What the example printed (lines that begin with `#`; steps of 0.5 ms):

| | full_flow | gas_generator |
|---|---|---|
| 90 % of the chamber pressure at | 0.444 s | 1.130 s |
| chamber pressure at cut-off (3 s) over its design value | 1.000000 | 0.999534 |
| propellant that left unburnt during the start, O2 and CH4 | 18.2 and 8.8 kg | 5.5 and 0.7 kg |
| vacuum impulse after cut-off | 2.373e5 N s, 0.092 s of full thrust | 2.100e5 N s, 0.191 s |
| J omega^2 / P of the shafts | 0.0442, 0.0605 s | 0.457 s |
| slowest mode | -25.70 1/s | -2.93 1/s |
| time constant of a 1 % step of the power valves | 0.0393 s | 0.356 s |
| least cavitation margin of the O2 and CH4 pump | -34 m, -8 m (0.09 s after cut-off) | +6 m, +51 m |

A margin below zero means that the pump would cavitate. The model reports it and
does not lower the head.

Checks behind these numbers:

- Every rate at the design point is below 1.3e-10 of its scale (full flow) and
  3e-11 (gas generator), for both descriptions of the fuel-rich gas.
- Mass and gas energy are kept to 1e-9 of what flowed through a start and stop.
- The method converges with order 2; an explicit Runge-Kutta run at 2
  microseconds agrees to 1e-3 of the scales.
- Fourteen signs and factors were changed one at a time (list below), and a
  test failed for each.

Mutations that a test caught: sign of the enthalpy a turbine takes out; tank
pressure counted twice; sign of the suction inertance; half the pump
dissipation; wall temperature left out of the jacket heat flow; 0.1 % of the
injected flow lost from a dome; valve loss as 1/opening instead of its square;
sign of the datum of the inert gas; 10 % on the turbine radius; one power of the
sound speed in the dome compliance; the time term of the integrator; 1.2 for
the exponent 0.8 of the heat flux; twice the area under a response; the priming
mass without the back pressure.

One change is **not** caught: leaving the back pressure out only in
`Simulation::until_full`, which finds the instant a dome is full. It moves that
instant by about 1e-4 of the filling time and nothing else.

## How to run and test

As above. The tests take 5 to 16 s in a debug build, the example about 25 s of
processor time in release. After the comment lines are removed, the output of the
example is a TSV table of the history.

Citations: `python3 Cosmos/Rust/tools/check_citations.py --corpus-root <folder
with the parsed books> --only engine_dynamics`. The parsed books are not in the
repository.

## Files and main functions

In `Cosmos/Rust/cosmos_propulsion/src/liquid_engine/engine_dynamics/`:

| file | content |
|---|---|
| `mod.rs` | errors (`DynamicsError`), checks of inputs |
| `stiff.rs` | `rosenbrock_step`: one step of the L-stable method; `difference_jacobian` |
| `slow_modes.rs` | `slowest_modes` of a matrix, `lag_time_constant` of a record |
| `valve.rs` | `ValveSchedule`: commanded opening and rate limit |
| `gas.rs` | gas tables over the mixing line (`ReactingGas`), state of a volume (`gas_state`), nozzle flow |
| `network.rs` | `EngineModel` and `rates`: all equations of motion are here |
| `from_cycle.rs` | `full_flow_model`, `gas_generator_model`: freezes areas, resistances and tables at a balance |
| `simulation.rs` | `Simulation`: start at rest or at design, ignition, priming, steps, ledger, extremes |
| `throttling.rs` | `engine_modes`, `shaft_times`, `throttle_step` |
| `demonstration.rs` | the two invented engines and their start and stop programs |
| `engine_tests.rs` | tests of whole engines; the other files hold their own |

Example: `Cosmos/Rust/cosmos_propulsion/examples/engine_transient.rs`.

For a flight model, the number `FlightEngine.throttle_time_constant` is what
`throttle_step(...)?.time_constant` returns. Scale it with the shaft: it was 0.65
(full flow) and 0.78 (gas generator) of J omega^2 / P of the slowest shaft.

## Decisions and why

- **Gas from tables along the mixing line, not from an equilibrium solution per
  step.** The enthalpy is exact there, the temperature within 0.3 K (oxygen-rich)
  and 1.1 K (fuel-rich) between nodes.
- **An L-stable Rosenbrock method (ROS2) with gamma = 1 + 1/sqrt(2).** The library
  has only explicit methods. This root keeps decaying masses positive; the
  other has a smaller error but alternates in sign.
- **The time derivative is part of the step.** Without it, fast parts that follow a
  valve lag by gamma times the step.
- **The Jacobian is taken at the end of the step with line flows raised to 1 % of
  design.** A valve just off its seat otherwise makes every step fail. The order
  does not depend on the Jacobian.
- **Integrals of flows are states.** Then mass and energy are kept to round-off,
  and any lost term shows up at once.
- **Ignition is a condition** (both propellants present, minimum pressure, mixture
  inside the gas table, igniter on), not chemistry.
- **Every line has a check valve.** Spin gas would otherwise drive liquid back.
- The rotor always starts from rest. The steady speed of the turbopump module is
  never assumed, because a shaft can have two.

## What was tried and failed

- Weak spin gas (a fifteenth of the present areas) on the full-flow engine: it
  windmills and never lights. The present sequence was found by trying random
  ones. Many others reach the balance, but with hundreds of flameouts.
- The integrator without the time derivative: water hammer 5 % too high.
- Counting all halvings of one step together: starts failed at some step sizes,
  finer ones included. The count now starts again after each success.
- A convergence test at steps of 0.1 to 0.4 ms: the ratio is about 3 and not 4,
  because the fast parts are not resolved. At 12.5 to 50 microseconds it is 4.
- Comparing the slowest mode with a decay on one side only: 0.7 % off, on
  either side with opposite sign. The gas tables have a corner at the design
  point. The mean of both sides agrees to 1e-4.

## Known problems and estimates without a source

1. **The highest turbine temperature during the full-flow start does not converge
   with the step**: 772 to 923 K and 917 to 1086 K for steps of 2 to 0.0625 ms.
   Around 0.31 s a preburner crosses the edge of its gas table, goes out and
   lights again. Impulse and settling do converge (0.3 %). Do not use the peak.
2. The gas tables end at gas temperatures of 300 K and 1600 K. The limits of
   ignition are those edges and not measured flame limits.
3. With only the two power valves, the full-flow engine cannot be throttled below
   0.585 of its pressure: at an opening of 0.134 the oxygen-rich preburner passes
   300 K. Raptor has been shown at 40 % (`documents/derivations/EngineCycles.md`). Moving the main valves too was not tried.
4. After a shutdown the gas gets as cold as 80 K. Condensation and heat from the
   walls are not modeled; those temperatures mean nothing.
5. Priming is a fill volume. Two-phase flow, chill-down and the vapor in front of
   the liquid are left out, so the start is optimistic.
6. A cavitating pump keeps its head. The violation is reported with its time.
7. What is left in the domes after cut-off is reported in kg; its boil-off adds an
   impulse that is not computed.
8. No start transient of a real engine was compared. No throttle response time of
   Raptor is public, so the time constant could not be checked.
9. Estimates: everything in `demonstration.rs`; the combustion lag of 0.2 ms in
   the example (used for the chug margin only). Numerical choices are listed in
   section 17 of the note.

## Next steps

1. **Throttle all four valves together.** Start in `examples/engine_transient.rs`
   (list `throttled`) and use `throttle_step`. Done when the full-flow engine
   holds 0.4 of its chamber pressure without a flameout.
2. **Compare with a published start**, for example NASA reports on the RL10 or the
   RS-25 with inertias and valve times. Start in `demonstration.rs` with a third
   engine. Done when the measured and computed pressure histories are in the note
   and their differences explained.
3. **Make relighting independent of the step** (problem 1). Start in
   `simulation.rs`, where the flags change; a burner that went out could need a
   margin inside the table before it lights again. Done when the peak temperature
   changes by less than 1 % for half the step.
4. **C++ version**, below.
5. Let head fall with the cavitation margin: `network.rs`, where the pump state is
   computed. Needs a sourced curve.

## What the C++ version needs

Write to `Cosmos/Source/Propulsion/LiquidRocketEngine/EngineDynamics/`, tests in
`Cosmos/Source/UnitTests/Propulsion/LiquidRocketEngine/EngineDynamics_tests.cpp`
(already named in CMake), golden emitter
`Cosmos/Rust/tools/emit_engine_dynamics_golden.cpp`, tables
`Cosmos/Rust/golden/engine_dynamics_<table>.tsv`. None of these is written.

Order of work: `stiff`, `valve`, `slow_modes` (they need nothing else), `gas`,
`network`, `from_cycle`, `simulation`, `throttling`. The C++ versions of cycle,
turbopump and combustion_stability must exist before `network`.

Tricky numerics:

- Take the exact root formula (4.8) near zero, and treat an opening up to 1e-6 as
  shut. Round-off in a schedule otherwise gives a loss of 1e30.
- A line held by its check valve is taken out of the suction sums, and the sums
  are repeated (note, section 3).
- Only the proper states are factorized; the integrals follow from (10.5). Leaving
  out the rows G loses the conservation.
- A dome that fills ends the step at that instant (section 10, rule 2).
- The number of states depends on the engine. The Rust uses vectors; device code
  needs a fixed upper size.

Tables to compare, with suggested tolerances (not tested, since there is no C++):

| table | content | tolerance |
|---|---|---|
| gas | states of volumes, nozzle function, exponent | 1e-12 relative |
| rates | all rates at the design point, at half flow and at rest | 1e-10 of the scales |
| stiff | ten steps of a stiff linear and of the Robertson problem | 1e-12 |
| throttle | pressure after 0.1 s of a step to 0.6 opening, both engines | 1e-8 relative |
| start | speeds and pressures every 0.1 s of the gas generator start | 1e-4 relative; the instants of relighting depend on round-off |
