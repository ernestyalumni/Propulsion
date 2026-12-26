# Mars ascent: handover

For a person or any AI coding tool that has this repository and nothing else.

## What this is

The Starship ship alone, refilled, from the surface of Mars into a low orbit, and the
velocity it has left there for the injection toward the Earth. It is a scenario on top of
`cosmos_flight::{simulation, starship, guidance}`: a starting state, three calls of
`fly_phase` with their laws and end conditions, and sums that show what the flight did. It
adds no physics.

Derivation with every equation, constant and source:
`documents/derivations/MarsAscentFlight.md`. The rules for all modules:
`Cosmos/VEHICLE_LIBRARY.md`.

## State

Rust is complete: module, example, 21 tests, note, citation sidecar. There is no C++.

    cd Cosmos/Rust
    cargo run --release -p cosmos_flight --example mars_ascent -- --dispersed 20

prints, for 50 t of payload (5 s for the nominal flight on a busy laptop):

| | |
|---|---|
| release; insertion begins; cut-off; engines out | 0.108 s; 57.55 s; 272.21 s; 273.63 s |
| orbit | 100.00 x 249.68 km, inclination 39.504 deg |
| error of radius, speed, angle | 1.9 m, -0.077 m/s, 0.0059 deg |
| mass in orbit; propellant used; usable propellant left | 561.8 t; 1,214.2 t; 333.1 t |
| velocity left; needed for the injection; margin | 3,192 m/s; 2,078 m/s; 1,115 m/s |
| dynamic pressure; axial load; bending moment | 734 Pa; 28.2 m/s^2; 1.10 MN m |
| gimbal angle; gimbal rate; slosh | 1.32 deg; 5.7 deg/s; 0.060 m |
| dispersed flights, seed 2026 | 20 of 20 in orbit and able to inject, margin 893 to 1,367 m/s |

The payload with no margin left is about 154 t (`--payload 150` leaves 36 m/s).

## How to run and test

    cd Cosmos/Rust
    # quick tests, any build (14)
    cargo test -p cosmos_flight mars_ascent
    # and those that fly whole missions (7 more), about 20 s
    cargo test --release -p cosmos_flight mars_ascent -- --include-ignored
    # sources; add --corpus-root DIR if you have the books' text
    python3 tools/check_citations.py --only mars_ascent

Options of the example: `--payload TONNES`, `--history FILE.tsv` (every tenth sample),
`--dispersed COUNT`, `--seed N`. Never fly whole missions in a debug build: minutes each.

## Files and main functions

- `Cosmos/Rust/cosmos_flight/src/scenarios/mars_ascent.rs`
  - `mars_ascent_ship(payload)`, `nominal_configuration`: the vehicle and the numbers.
  - `plan_mars_ascent`: checks everything, finds the release from the pad, the plane, the
    target and the cut-off lead. Returns plain data.
  - `mars_ascent_on_the_pad`: trimmed engines and the static shape at release.
  - `fly_mars_ascent`: the phase machine. Pauses after a number of control periods and goes
    on with the same bits.
  - `ascent_law`, `insertion_law`, `cutoff_is_due`: the laws and the end of the burn.
  - `add_to_record`: peaks and budgets. `mars_ascent_result`: orbit, propellant, margin.
  - `MarsAscentUncertainty`, `dispersed_configuration`: the random draws.
- `Cosmos/Rust/cosmos_flight/src/scenarios/mars_ascent/tests.rs`: tests.
- `Cosmos/Rust/cosmos_flight/src/scenarios/mars_ascent.citations.json`: sources.
- `Cosmos/Rust/cosmos_flight/examples/mars_ascent.rs`: the example.
- `Cosmos/Rust/cosmos_flight/src/scenarios/mission.rs`: shared helpers (state on the ground,
  orbit elements, statistics). It belongs to the Earth ascent; change it there.

## Decisions and why

- **Orbit 100 x 250 km**, burn ends at the periapsis: the orbit of NASA's Mars ascent vehicle
  of 2016. **Site** Arcadia Planitia AP-1, launch due east.
- **Release when thrust exceeds weight**, in closed form. The ship starts trimmed and in its
  static shape, because an unstrained start makes the axial mode ring.
- **Pitch-over early (30 m/s) and far (30 deg)**: the air is thin, dynamic pressure stays below
  1 kPa. A small kick leaves a hard first turn for the insertion.
- **Freeze time 20 s**, not the 10 s the guidance note proposes: the attitude loop of the ship is
  slow (0.3 rad/s, forced by slosh). See the next section.
- **Two integration steps per 20 ms period**: one is unstable for the drained ship. The plan
  refuses a step that is too long.
- **Header tanks stay full**; they are for the landing on the Earth.
- **Success** is defined in `SuccessCriteria`, before any flight: 2 km, 5 m/s, 0.1 deg, 0.1 deg,
  periapsis above 90 km, margin not negative.

## What was tried and failed

- Freeze time of 10 s: the guidance turned the command faster than the ship can follow when the
  thrust was off. 7 of 20 flights of seed 2026 missed the orbit, six by the flight-path angle (up
  to 0.161 deg against 0.1), one by the plane. With 20 s all 20 arrive, and so do 20 of seed
  90125, which had no part in the choice.
- An undeformed ship at release: the axial mode swung to twice its static value.
- Kick of 10 deg: attitude error of 24 deg and gimbals at the 15 deg stop at hand-over.
- Budgets without the drain: they miss by 25 millionths. The cause is the internal flow and the
  shift of the centre of mass; with those terms they close to 2 millionths (note, 9.3).

## Known problems and estimates without a source

- **The masses are light.** Webcasts imply 295 to 325 t at the ship's cut-off on the Earth, the
  model has 207 t. If that is real inert mass, the payload with no margin falls from 154 t to 35
  to 65 t. Nothing was tuned to hide it.
- Specific impulse of the vacuum engine (375 s, -10/+5) is an estimate of the configuration.
- All standard deviations but the engine failures and the crossflow drag are estimates (note,
  section 11). Navigation errors are constant during a flight.
- Nose radius 1 m and emissivity 0.85, so the heat flux; the limits for bending moment, slosh
  and heat flux: estimates (note, section 12).
- The injection is one impulse in the plane of the parking orbit, planets on circles. No launch
  date, no asymptote, no gravity loss of that burn.
- No turbulence: no values are published for Mars. No plume on the ground.
- The autopilot uses the true masses, so an error of the centre of mass is not tested.
- With 200 t of payload and more the attitude error at hand-over grows (6.7 deg at 200 t, 10.7
  at 300 t). The orbit is still reached. The shape was chosen for 50 t.
- What is left of the budgets (2 millionths) is put down to trapezoids over 20 ms; not proven.
- 20 of 20 means a success rate above 86 % at 95 % confidence, no more.

## Next steps

1. C++ version, `Cosmos/Source/Flight/Scenarios/MarsAscent.h` with
   `Cosmos/Source/UnitTests/Flight/MarsAscent_tests.cpp` (already named in CMake). Done when it
   agrees with the Rust as below.
2. Golden table from C++, `Cosmos/Rust/tools/emit_mars_ascent_golden.cpp` into
   `Cosmos/Rust/golden/mars_ascent_*.tsv`, read by a Rust test.
3. A CUDA kernel that flies dispersed copies: `fly_mars_ascent` with a bounded number of periods
   per call. Done when the device and the host give the same tally for one seed.
4. Dispersions of the centre of mass, in `Cosmos/Rust/cosmos_flight/src/simulation/dispersions.rs`.
   Done when a flight with an offset the autopilot does not know still meets the criteria, or
   when the failure is written down.
5. The injection as a flown burn, a fourth phase in `mars_ascent.rs`. Done when its loss against
   the impulse is known.

## What the C++ version needs

Order: configuration structs and `plan`; pad; laws; `fly`; record and result; dispersions.
`scenarios/mission.rs` must exist in C++ first (`ground_state`, `orbital_elements`).

Tricky places:

- `pad_state` must use the exponential of the double argument in the same way; the root is
  bisected 64 times, so host results agree to rounding, not to bits, with another `exp`.
- `pad_equilibrium`: the unknowns are only those with a diagonal stiffness above zero. The first
  pass uses a difference of 1, the second 1e-4 of the largest coordinate.
- `insertion_law` counts periods down from `solution_periods` and solves at once at the start,
  when an engine is lost and in the phase Frozen. Between solutions it reads the stored steering.
- `cutoff_is_due` looks at time plus half a period. It is asked before the law of a period.
- The tail-off uses other effector settings: engines out of the attitude loop.
- The number of periods left is counted from `VehicleState::control_periods` across phases.
- `add_to_record` needs the previous sample; it lives in the record so that a pause does not lose
  a trapezoid.
- Use 64-bit numbers. In host/device code the memory is about one `VehicleState` and two dozen
  scalars per flight.

Compare, for the nominal flight with 50 t: release (time, thrust, mass) to 1e-12 relative; the
shape at release to 1e-10; the state after 150 periods to 1e-9 relative; the final radius to 1 mm,
speed to 1e-6 m/s, mass to 1 g. These tolerances are proposals, not measured: a closed loop over
13,676 periods amplifies rounding, so find the actual spread first, for example by changing the
last bit of one input. For dispersed flights compare the configuration drawn (equal to rounding)
and the tally.
