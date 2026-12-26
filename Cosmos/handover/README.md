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
| Finished | numerics; planet and Earth atmosphere; Mars atmosphere; wind; propellants; thermochemistry; nozzle and flight engine; injector and chamber; cooling; turbopump; feed system; structural modes; slosh; flexible 6-DOF; gimbal and attitude control; aerodynamics; ascent guidance; entry and landing guidance; flight simulation | done | done |
| C++ being checked | Starship configuration; engine cycles; combustion stability | done | see "Side branches" |
| Rust only | engine start-up and shutdown; five flights: Earth ascent, booster flip and landing, ship entry, Mars entry, Mars ascent | see "Side branches" and each note here | not started, by decision |
| Not started | three large GPU workloads; independent audit | | |

"Done" means: derived, tested, written a second time in C++ by a separate reader
of the derivation note, and compared through golden tables.

### Side branches

Each unfinished module is on a local branch `swarm/<module>`, for example
`swarm/mars_entry`. A commit named "wip" there is unreviewed. When a module is
finished it is merged into the feature branch; `git branch --no-merged
feat/liquid-engine-flexible-starship` lists what is still open. These branches
exist only on the machine where the work was done unless someone pushed them.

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

- Public Starship masses do not close: about 100 t is missing at ship cut-off. Do
  not tune it away; `StarshipConfiguration.md` explains.
- The stack's first bending mode is 0.67 to 1.03 Hz and the first axial mode is
  1.79 Hz. Attitude gains must stay below the first.
- The ship needs at least two Runge-Kutta steps per 20 ms control period.
- The strip model gives a crossflow drag coefficient of 0.33 at a condition where
  data give 0.50 to 0.76.
- The flight simulation costs 35 to 74 microseconds per step on one CPU core.
- Sutton 9e Eq. 5-13 is right; Eq. 5-23 as printed is wrong. The notes say so
  wherever a book was corrected.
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

1. Merge any side branch whose module meets its finish line.
2. C++ versions of the five flights and of the engine transients, each from its
   derivation note. Write the C++ before reading the Rust closely: that is how the
   earlier modules found real errors.
3. `check_on_gpu.sh` on an NVIDIA machine, then the GPU workloads.
4. The audit list above.

## Measured on 2026-12-26 at commit `60e032b`, Apple silicon

Rust: all pass except the two tests under "Known failures". C++ `CheckVehicle`:
720 of 720. Golden tables: all the same.
