# Handover: liquid engines, atmospheres and flexible Starship flight

For whoever continues this work: a person, or any AI coding tool. You need only
this repository. Written 2026-12-26 on branch
`feat/liquid-engine-flexible-starship`. Nothing here has been merged to `master`.

## Start here

1. Read `Cosmos/VEHICLE_LIBRARY.md`. It is the contract: frames, units, signs,
   shared types and nine rules. It binds every module.
2. Read `documents/stories/15-*.md` and `16-*.md` for how numerical modules are
   written here, and `docs/PRODUCT_INTENT.md` for what was asked.
3. Find the module below. Its derivation note, listed in the contract, explains
   the physics. A module with a file in this directory has its own handover note.
4. Run the tests before you change anything, and compare with "Known failures".

## State

| Group | Modules | Rust | C++ and golden tables |
|---|---|---|---|
| Finished | numerics; planet and Earth atmosphere; Mars atmosphere; wind; propellants; thermochemistry; nozzle and flight engine; injector and chamber; cooling; turbopump; engine cycles; feed system; combustion stability; structural modes; slosh; flexible 6-DOF; gimbal and attitude control; aerodynamics; ascent guidance; entry and landing guidance; flight simulation; Starship and Super Heavy | done | done |
| Rust only | engine start-up and shutdown; five flights: Earth ascent, booster flip and landing, ship entry, Mars entry, Mars ascent | done, see below | not started, by decision |
| Not started | three large GPU workloads; independent audit | | |

"Done" in both languages means: derived, tested, written a second time in C++ by a
second reader, and compared through golden tables. The Rust-only modules had one
author, their own tests and a small mutation check, and **no second reader**.

### How good each flight is

Every flight runs from start to end and its tests pass. That is not the same as a
vehicle that lands. Run them from `Cosmos/Rust` with
`cargo run --release -p cosmos_flight --example <name>`.

| Flight | Nominal | With random variations | Verdict |
|---|---|---|---|
| `earth_ascent` | orbit, 0.9 m and -644 m at the apsides | 20 of 20 | solid |
| `mars_ascent` | orbit, 1.9 m in radius | 20 of 20, twice | solid; payload depends on the ship's mass |
| `booster_return` | flip settles; landing ends 0.9 m off | flip 20 of 20, landing 18 of 20, in calm air | good in calm air; 10 to 20 m off in steady wind |
| `mars_entry` | touchdown inside generous limits | 63 of 100; median miss 15 km | first version; a single flight is not converged in the step |
| `ship_entry` | lands 6 m off, after an aim correction measured on that same flight | 2 of 20 and 1 of 20, with wind | first version; the landing is not robust |

Each has its own note here with causes, failed attempts and next steps. The engine
start-up example is `cargo run --release -p cosmos_propulsion --example
engine_transient -- full_flow`. Its hardware data are invented, and its peak turbine
temperature is not converged: do not use that number.

The module notes here were written before the last merges. Since then the C++
Starship (`Cosmos/Source/Flight/Starship`) and `scenarios/mission.rs` are in the tree,
and all five flights were run again with the corrected vehicle: their tests pass.
C++ files that a note names under `Flight/Scenarios` or `EngineDynamics` do not exist
yet; they are the work to do.

## Build and test

```bash
# Rust, from Cosmos/Rust
cargo test --no-fail-fast

# C++, from the repository root (needs CMake, a C++20 compiler, network once)
cmake -S Cosmos/Source -B Cosmos/BuildGcc -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build Cosmos/BuildGcc --target CheckVehicle
Cosmos/BuildGcc/CheckVehicle

# Golden tables: compare, never overwrite to make a test pass
Cosmos/Rust/tools/emit_vehicle_golden.sh <module> --check

# Citations
python3 Cosmos/Rust/tools/check_citations.py
```

Run `emit_vehicle_golden.sh numerics --check` whenever the numerics change: some
C++ errors alter only an evaluation count, which no other test sees.

### Known failures, older than this work

- Rust: `hairer_reference_tests::dop853_takes_the_steps_of_the_reference_code`
  and the `dopri5` test of the same name fail on Apple silicon, by 2.5e-9 and
  1.0e-8 against a limit of 1e-9.
- C++: the old target `Check` does not build on macOS. Use `CheckVehicle`.

## CUDA

- The physics lives in C++ headers marked `COSMOS_HOST_DEVICE`; `.cu` files in
  `Cosmos/SourceCUDA` only launch it. Keep it that way: the CPU tests then check
  the same code the GPU runs.
- **Nothing has run on a GPU, and nvcc has never compiled it.** Kernels were
  compiled to PTX with clang only. Do not quote a GPU time or speedup.
- First step on a machine with an NVIDIA card: `Cosmos/SourceCUDA/check_on_gpu.sh`.
- Without a GPU: `Cosmos/SourceCUDA/compile_check/`. `setup/setup.sh <directory>`
  downloads about 1 GB of compilers and headers. Copy `check_cuda.sh`, `setup/` and
  `tests/` into that directory and run the check from there. Keep it outside git:
  its licences forbid redistribution. `CUDA-NOTES.md` there has the language rules, memory and
  cost figures for an RTX 3060.

### The three GPU workloads that were planned

Each is a work object in `Cosmos/Source` with `operator()(int index)`, tested on
the CPU, plus a thin `.cu` launcher and a section in
`documents/derivations/CudaBatchKernels.md`.

1. **Engine map.** Equilibrium LOX/methane performance over mixture ratio,
   chamber pressure and area ratio. Bound the iteration count and report points
   that did not converge.
2. **Panels.** Newtonian and free-molecular loads on a triangulated vehicle over
   a grid of attitudes. Compare with the strip model and with closed forms for a
   sphere, cone and cylinder.
3. **Dispersed flights.** Many flights with random winds, densities and engines,
   each drawn from (seed, trajectory). Put the vehicle in device memory once.
   Needs the flights in C++ first. Thermochemistry and flights need double
   precision; decide the rest by measurement.

## Rules that are easy to break

- **Boostback is out of scope.** Do not add a prediction of where an unpowered
  vehicle comes down, or steering that moves that point, in any form. The booster
  flight is two separate segments for that reason.
- **Marked FAA pages.** Do not open or use PDF pages 74 to 95 of FAA-EA2024 or
  36 to 55 of FAA-WR2023A: they carry export-control and proprietary footers. Do
  not use the cutaway drawing on page 101 of FAA-EA2024 either.
- **Books are copyrighted.** Cite them; never copy passages into the repository
  or send their text to an outside service. Do not open Numerical Recipes code.
  Huzel & Huang, Hill & Peterson, Turns and Williams were cited only through this
  repository's own roadmaps and notes.
- **No invented numbers.** A value without a source is a required input or is
  marked as an estimate where it is defined.
- **A golden table is evidence.** If Rust and C++ disagree, find out from the
  mathematics which is wrong.
- **Do not run `cargo fmt`.** It cannot keep the brace style.
- `pdd` commands that generate code can cost money. Ask the owner first.

## Facts that took effort to find

- The model ship is about 100 t lighter at cut-off than the webcasts imply. Much of
  that is probably propellant left in the main tanks: a public FAA document has about
  70 t there at landing. Do not tune it away; see `StarshipConfiguration.md`, 9.3.
- During entry the air pushes loose propellant toward the nose, not to the tank
  bottoms, where the simulation keeps it. That moves the ship's trim by 16 degrees
  with 14 t and about 90 degrees with 70 t. `ship_entry` does not include this yet.
- The stack's first bending mode is 0.67 to 1.03 Hz and the first axial mode is
  1.79 Hz. Attitude gains must stay below the first.
- The ship needs at least two Runge-Kutta steps per 20 ms control period.
- The strip model gives a crossflow drag coefficient of 0.33 at a condition where
  data give 0.50 to 0.76.
- The flight simulation costs 35 to 74 microseconds per step on one CPU core.
- Sutton 9e Eq. 5-13 is right; Eq. 5-23 as printed is wrong. The notes say so
  wherever a book was corrected.
- The Raptor-class pump pressures agree with public remarks of about 800 atm, but that
  is no evidence for the model: the reading of two loss factors moves them by 11 to
  26 %. See `EngineCycles.md`.
- "Chamber pressure" means nozzle stagnation pressure wherever modules meet. In a
  full-flow engine the injector sees the mixture ratios of two gas streams, not
  the engine's overall ratio.
- Thrust-chamber wall margin leaves out the hoop force shared with the jacket.

## Loose ends for an audit

Ordered by how much they could affect a result.

1. NaN handling: every public function should pass a NaN on or refuse it. One known
   case: `solid_rocket_motor::forward_restriction_mass_flow` returns zero flow for
   a NaN downstream pressure, in both languages.
2. Chamber-pressure meaning at each hand-over between engine modules.
   Also the slosh model outside its range: the entries hold the residual liquid at
   the wall for nearly the whole flight, so flip loads are not to be trusted.
3. The Starship thrust-structure coefficient, 2.55e-4 kg/N, has no opened source.
   Find one or mark it as an estimate without one.
4. Interpolation tables hold their end values. Check callers for which that is
   wrong, enthalpy tables above all.
5. The aerodynamics note cites Humble Eq. (2.20) and section 2.2.3; a second
   reader could not find that text. Several NACA and NASA reports there were read
   once only.
6. The critical follower thrust is T L²/(EI) = 109.689; look for 109.73, a
   discretized value, in the simulation's test and note.
7. Feed system: a Runge-Kutta step above two regulator time constants must be
   refused in both languages; pogo uses note Eq. (8.8), not (8.7).
8. Duplicates: two types named `SloshSpring`; `TankShape` beside `TankGeometry`;
   private bisections in turbopump and thrust chamber; density-dispersion types
   that live in the Mars files but are not specific to Mars.
9. `cargo clippy` stops in `propellant_slosh/damping.rs` and three places of
   `liquid_engine`.
10. Confirm once more that nothing in the library does boostback.

## Suggested order of work

1. `mars_entry`: find what amplifies small differences after 100 s, then steer the
   final fall. `ship_entry`: give the glide the measured wind and place the loose
   propellant forward. Both notes say how to tell that each step is done.
2. A second reader for the six Rust-only modules: write the C++ version from the
   derivation note before reading the Rust closely. That is how the earlier modules
   found real errors. The C++ landing law first needs `least_sideways_time`
   (equation 8.20a) and `FallingBody` (equations 6.10 to 6.13).
3. `check_on_gpu.sh` on an NVIDIA machine, then the GPU workloads.
4. The audit list above.

## Measured on 2026-12-26 at commit `8e3212d`, Apple silicon

| Check | Result |
|---|---|
| `cargo test --release --workspace --no-fail-fast -- --include-ignored` | 2,102 pass, 2 fail (both under "Known failures") |
| C++ `CheckVehicle` | 819 of 819 |
| Golden tables, `--check`, 23 modules | all the same |
| Citations, 42 sidecars, with the books' text | 0 failed |
| CUDA | the one kernel in the tree compiles with clang; never built with nvcc, never run |
