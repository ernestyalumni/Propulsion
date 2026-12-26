# Earth ascent: handover

For a person or any coding tool with this repository and nothing else. Paths are
relative to the repository.

## What this is

The launch of the full Starship version 3 stack from Starbase to a low orbit:
hold-down, vertical rise, roll, pitch-over, ascent through the air with a throttle
bucket and an angle-of-attack limit, hot staging, the ship's burn to cut-off, and
one revolution of the reached orbit in the satellite library. It is flown with the
flexible six-degree-of-freedom simulation (bending, slosh, gimbals, 33 engines).

It adds no physics. It is a start state, a sequence of `fly_phase` calls, and
checks. The equations are in `documents/derivations/EarthAscentFlight.md`, which
points to the notes of the parts. The rules of the library (frames, units, style)
are in `Cosmos/VEHICLE_LIBRARY.md`. Read those two first.

## State

Rust: complete and tested. C++ and CUDA: **not started**. No golden tables.

Nominal flight, calm air (2026-12-26, Apple M5, `f64`):

    cd Cosmos/Rust
    cargo run --release -p cosmos_flight --example earth_ascent

| | |
|---|---|
| lift-off, booster cut-off, separation, ship cut-off | 0.26, 137.18, 139.18, 485.66 s |
| target 200 by 270 km, 30.5°; error | periapsis +0.9 m, apoapsis −644 m, plane 0.0005° |
| usable propellant left in the ship | 29.3 t of 300.0 t |
| greatest dynamic pressure | 32.5 kPa at 59.8 s, Mach 1.3 |
| axial load, stack and ship | 25.0 and 37.1 m/s² |
| peak bending moment, stack; ship | 23.3 MN m at 30.0 s; 1.6 MN m |
| bending at max q; before separation | 5.7; 1.1 MN m |
| slosh, peak; at max q; before separation | 0.242; 0.041; 0.242 m |
| gimbal, stack; ship | 2.7° and 3.9°/s; 1.1° and 13.8°/s |
| heat flux at the tip of the nose | 12.9 kW/m² |
| time a flight takes to compute | 2 to 4 s of one core |

Checks, all passing:

| Check | Result |
|---|---|
| 20 dispersed flights, median west wind, moderate turbulence, seed 2026 | 20 of 20. Apoapsis −1364 to +1890 m, propellant left 25.3 to 38.2 t, bending up to 36.7 MN m |
| 95 % wind from west, east, north | orbit reached, bending up to 38.2 MN m, 18.5 t left in the worst |
| booster engine 5 lost at 30 s | orbit, 27.8 t left |
| ship: vacuum engine or sea-level engine lost at 200 s; vacuum engine that never starts | orbit, 16.8, 23.9, 10.1 t left |
| propellant against the integral of the flow | 8e-7 of the propellant (stack), 1e-7 (ship) |
| energy and angular momentum | 4e-6 of the change (stack), 5e-7 (ship) |
| velocity budget; rocket equation of the ship | closes to under 2 m/s; 6410.8 against 6410.8 m/s |
| half the step over 5 s | differences fall by 4.0 (position), 8.8 (velocity): order 2.0 and 3.1 |
| half the step over the whole flight | cut-off one control period later, apoapsis −737 for −644 m |
| paused every 777 periods | the same bits |
| seven signs and factors changed on purpose, one at a time | a test failed for each |

Twenty successes of twenty say that the reliability is above 86 % with 95 %
confidence, for the spreads assumed. They are not a proof of a design.

## How to run and test

    cd Cosmos/Rust
    cargo test -p cosmos_flight scenarios                      # parts, 10 s
    cargo test --release -p cosmos_flight --lib scenarios -- --include-ignored --nocapture
                                                               # whole flights, 1 min on 10 cores
    cargo run --release -p cosmos_flight --example earth_ascent -- --history ascent.tsv
    cargo run --release -p cosmos_flight --example earth_ascent -- --wind 95 270
    cargo run --release -p cosmos_flight --example earth_ascent -- --flight 7
    cargo run --release -p cosmos_flight --example earth_ascent -- --ship-out 4 200

Always `--release` for whole flights. The warning about `wildrider` in the build
comes from another crate.

## Files and main functions

- `Cosmos/Rust/cosmos_flight/src/scenarios/earth_ascent.rs`
  - `AscentVehicles::from_starship`: stack, ship, and which particles of the stack
    are the ship.
  - `starbase_configuration`, `starship_plan`: the worked example. Every number of
    the mission is in `EarthAscentConfiguration` and `AscentPlan`.
  - `EarthAscent::new`: checks the configuration, derives azimuth, controllers,
    steps. Plain data afterwards.
  - `AscentFlight`: all that lasts. `advance(…, maximum_periods)` flies and pauses;
    `separate` takes the stages apart (host only); `fly_to_the_end` does both.
  - `stack_command`, `ship_command`: guidance for one control period.
  - `pitch_table_of_gravity_turn`: the pitch program that flights through wind use.
  - `AscentHistory`: time history. `LegMonitor`: peaks of gimbal, slosh, bending.
- `Cosmos/Rust/cosmos_flight/src/scenarios/earth_ascent/tests.rs`: the tests.
- `Cosmos/Rust/cosmos_flight/src/scenarios/mission.rs`: helpers for every scenario:
  `ground_state`, `orbital_elements`, `specific_orbital_energy`,
  `sampled_dispersions`, `ran_away`, `SampleStatistics`, `CampaignTally`.
- `Cosmos/Rust/cosmos_flight/examples/earth_ascent.rs`: the example.
- `*.citations.json` beside the sources; checked by
  `Cosmos/Rust/tools/check_citations.py` (needs the text of the books, which is not
  in the repository).

## Decisions and why

- **A pitch table instead of the gravity turn.** A gravity turn steers along the
  velocity through the air, so every wind bends the path. The turn is flown once in
  calm air and its angle stored against airspeed.
- **Clamps by a rule**: hold until the axial specific force exceeds gravity, putting
  the rigid motion back after each control period. There is no ground contact in the
  simulation.
- **No wind-torque compensation on the clamps.** With almost no thrust the gimbals
  went to their rate limit at t = 0.
- **The ship's start on the booster is put in by hand** (equation 6.3): one vehicle
  has one set of engines.
- **The cut-off leads by the lag of the engine** and goes to the nearest control
  period.
- **Success of a flight** was defined in the test before the set was flown: apsides
  within 5 km, plane within 0.05°, propellant left, no peak beyond its limit. Six of
  the twenty had been looked at before. The seed was never changed.

## What was tried and failed

- Gravity turn flown directly in 95 % wind: the path depends on the wind direction.
  Replaced by the table.
- An order test over 60 s: events fall on control periods, and rounding in the clock
  can move one by a period. That hid the error of the method (1e-4 m, then 1.6e-2 m
  at a smaller step). The test now runs 5 s without an event.
- Energy and angular momentum first missed by 1.2e-4 and 3.0e-4. Cause: the recorded
  `specific_force` is engines and air only, while the simulation also has the reaction
  of the draining liquid, and the centre of mass moves through the body. Equations
  (9.2) to (9.4) account for it.
- Bending moments from before the liquid's part was corrected in the simulation were
  too high (58 MN m for a 12° kick, now 24.8). Do not quote old numbers.

## Known problems and estimates without a source

- **Cut-off falls on a control period.** ±10 ms, ±1.3 km at the apoapsis. This is
  nearly all of the insertion error.
- **The path is steeper than the real one.** At T+58 s 9.1 km instead of 7.5 to 7.8;
  greatest dynamic pressure 32.5 instead of 37.8 to 40.2 kPa; cut-off at 59.6 instead
  of 52 to 56 km. Speeds and times agree within 1 to 3 %. The kick was chosen for
  propellant left, and the ship goes to 200 km directly. Left as it is on purpose:
  the flight data are a check and not a target.
- **Peak bending in calm air is made by the pitch program**: a corner in the table
  where the kick ends (176 m/s, 30 s).
- **ESTIMATES**, marked in the code: limits on dynamic pressure and acceleration (read
  from webcasts), load-angle bound 2500 Pa rad, all dispersion spreads, nose radius
  and emissivity, wind of Kennedy in place of Starbase, roughness of the ground.
  ASSUMPTIONS: tower height 150 m, altitude of the pad 25 m, azimuth of the heat
  shield on the pad.
- **The bending limit is not a strength check.** 51.8 MN m is yield in bending alone
  of a 3.97 mm wall. Tank pressure (not public) and axial load are left out.
- **Engines start with a 0.2 s lag**; the real start takes seconds. Mission time runs
  from ignition.
- Not modelled: pad contact, drift past the tower, plume between the stages, impulse
  of separation, thrust of the ship on the booster (some 5 m/s), jet propellant.
- The masses of the vehicle do not close with the webcasts:
  `documents/derivations/StarshipConfiguration.md`, section 1.4.

## Next steps, in order

1. **C++ version** (below). Done when the C++ tests reproduce the golden tables.
2. **End a phase inside a control period.** Start in
   `Cosmos/Rust/cosmos_flight/src/simulation/phase.rs`: a last period of given length.
   Then use it in `ship_command`. Done when the nominal apoapsis error falls below
   300 m (what equation 7.5 leaves) and the test of (7.6) is changed to that.
3. **Round the corner of the pitch table**, `pitch_table_of_gravity_turn`. Done when
   the peak bending in calm air falls below 23 MN m and the propellant left stays
   above 29 t.
4. **A lower first target**, about 160 km, and an orbit-raising burn as the real
   flights do. Start in `starbase_configuration`. The path and the greatest dynamic
   pressure should come nearer to the webcasts; do not tune to them.
5. **A real hull check**: axial load and tank pressure with the bending moment.
   Start in `Cosmos/Rust/cosmos_flight/src/simulation/bending_moment.rs`.
6. **Thousands of dispersed flights on a GPU**, after step 1.

## What the C++ version needs

Before it: the C++ version of `cosmos_flight::starship`. In this tree
`Cosmos/Source/Flight` has only `Guidance` and `Simulation`. If a merge has brought
`Cosmos/Source/Flight/Starship`, start.

Files: `Cosmos/Source/Flight/Scenarios/Mission.h`, then `EarthAscent.h`; a test under
`Cosmos/Source/UnitTests/Flight/` (see `Cosmos/Source/UnitTests/CMakeLists.txt` for
the names that are registered); golden writer
`Cosmos/Rust/tools/emit_earth_ascent_golden.cpp`, after the pattern of
`Cosmos/Rust/tools/emit_simulation_golden.cpp`.

Order of work:

1. `Mission.h`: elements, energy, node, pad state, dispersions, statistics.
2. `limited_to_load_angle`, `turned_toward`, `knots_of_a_curve`.
3. `EarthAscent` (configuration to mission), `stack_command`, `ship_command`.
4. `advance` as a host/device function; `separate` on the host only.
5. The CUDA kernel: one `AscentFlight` per trajectory, `advance` with a fixed number of
   periods per launch. When it returns `AtSeparation`, copy the state to the host, call
   `separate`, copy it back. `EarthAscent` and the vehicles are shared and constant.

Tricky points:

- 64-bit numbers. The structure cannot be built in single precision.
- The ship needs **two** Runge-Kutta steps per 20 ms period. With one it diverges.
- Switch the methane feed **before** the upper tank is dry, or all engines stop.
- The pad rule uses the sample at the *start* of the period just flown.
- `separated_state` compares masses exactly: copy the masses from the stack's
  particles to the ship's.
- Before the roll ends, reset the memory of the ascent law every period; otherwise the
  pitch-over starts early.
- Hold the acos/atan2 arguments as in the Rust; angles come from atan2 of cross and dot.
- `periods_to_next_call` is counted down after the call, not before.
- The clock is a sum of steps; do not replace it by period times count, or events move.

Tables to compare, with tolerances to start from (loosen only with a reason):

| Table | Rows | Relative tolerance |
|---|---|---|
| elements and energy of 20 states | from `mission.rs` | 1e-12; angles 1e-10 rad |
| dispersions of seed 2026, flights 1 to 20 | all factors | 1e-13 |
| load cone and bounded turn | 20 cases | 1e-14 |
| mission constants: azimuth, `pad_gravity`, `feed_switch_mass`, steps | 1 | 1e-12 |
| ship after `separate` from a stack that turns and bends | 1 | 1e-10 |
| stack at 5, 20, 45, 60, 100, 137 s | position, velocity, attitude, propellant | 1e-9 while no event has moved by a period |
| insertion | time, apsides, propellant left | the same control period; apsides 1 m |

If an event falls one control period apart in the two languages, compare up to it and
compare the end with the tolerance of a period: 2.5 km at the apoapsis, 62 kg.
