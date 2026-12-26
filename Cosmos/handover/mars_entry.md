# Handover: Starship entry and landing on Mars (`mars_entry`)

For a person or any coding tool that has only this repository.

## What this is

One scenario of the crate `cosmos_flight`: Starship version 3, alone and without payload, enters the air of Mars at
125 km and 7.5 km/s, steers with its four flaps, falls with the belly to the wind, turns, and lands on three engines and then one
at the site AP-1 in Arcadia Planitia (39.8° N, 202.1° E, 3.9 km below the areoid). It adds no physics: it puts together the flight simulation,
the Starship data, the entry and landing guidance and the Mars atmosphere, all in this repository. The whole mission is a function
that can pause and resume on plain data, so that a GPU can later fly many scattered copies.

## State

Rust: finished in a smallest complete version. C++ and CUDA: **not written**. Golden tables: none.

Commands from `Cosmos/Rust`; numbers seen on an Apple M-series Mac, release build:

| What | Command | Result seen |
|---|---|---|
| nominal flight | `cargo run --release -p cosmos_flight --example mars_entry` | touchdown at 450.8 s, 4.98 m/s down, 4.95 m/s sideways, 10.4° lean, 2134 m from the site, 33.7 t of propellant, about 2.4 s of computing |
| 20 scattered flights | same, then `-- --dispersed 20` | 13 of 20 within the limits (6 m/s, 6 m/s, 12°), fixed before they were flown |
| 100 scattered flights | `-- --dispersed 100` | 63 of 100; median miss 15 km; 18 faster than 10 m/s downward; one left the air again |
| other elevations, thin air | `-- --sites` | 4 of 7 within the limits; drag carries the weight at Mach 1.3 to 2.0 |
| other dust | `-- --dust` | 5 of 7 within the limits |
| time history | `-- --history FILE` | tab-separated, one line for each 0.1 s |

Peaks of the nominal flight: 14.3 kPa, 3.7 g across, 675 kW/m², 10.2 MN m, gimbal and gimbal rate at their stops.

**Read this before using a number of a single flight.** The end of a flight is not converged in the integration step. With 2, 4, 8 and 16
steps in a control period the nominal flight lands 2.1, 1.0, 1.3 and 6.2 km from the site, and with 4 it leans 12.04°, just outside the limit.
Only statistics of many flights are meaningful.

## How to run and test

```text
cd Cosmos/Rust
cargo test -p cosmos_flight mars_entry                                  # 11 quick tests
cargo test --release -p cosmos_flight mars_entry -- --include-ignored   # all 18, about 10 s
python3 tools/check_citations.py --only mars_entry                      # shape of the sidecar
```

Whole flights are `#[ignore]`: they take a few seconds in release and minutes in a debug build. Do not run `cargo fmt` in this repository.

## Files and main functions

- `Cosmos/Rust/cosmos_flight/src/scenarios/mars_entry.rs`: everything, constants first, tests last.
  - `MarsEntryConfiguration::nominal()`: planet, season, dust, loading, target, interface, scatter, seed, steps.
  - `MarsEntryDraw::sample(seed, number)`: the random numbers of one flight.
  - `MarsEntryMission::{nominal, dispersed, new, start}`: vehicle and plan; host only.
  - `fly_mars_entry(vehicle, plan, flight, recorder, maximum_periods)`: the mission. Phases Coast, Entry, Fall, Landing, Done.
  - `MarsEntryPlan::aerodynamic_law`, `watch_for_ignition`, `landing_law`: what is commanded in the phases.
  - `MarsEntryPlan::{touchdown, entry_corridor, terminal_fall}`, `MarsTouchdown::is_success`.
  - `trimmed_lift_and_drag`, `neutral_flaps`, `flap_authority`: tables computed from the strip aerodynamics.
- `Cosmos/Rust/cosmos_flight/src/scenarios/mars_entry.citations.json`: sources.
- `Cosmos/Rust/cosmos_flight/examples/mars_entry.rs`: the program above.
- `documents/derivations/MarsEntryFlight.md`: derivation, every constant with its source, results, open points.
- Rests on `documents/derivations/{SixDegreeOfFreedomFlight,StarshipConfiguration,EntryAndLandingGuidance,MarsAtmosphere}.md`.

## Decisions and why

- **Turn rate 0.1875 rad/s, not a free number.** The attitude loop turns at `a_max/(2 ζ ω₀)` for a large error, whatever rate limit is given beside
  it. The ignition must predict the turn with this rate. This was the cause of the crashes of the first versions.
- **Tilt cone 0.1 rad/s.** The attitude follows a ramp 1.6 s late; a cone of 0.2 rad/s left 10 to 30° of lean at touchdown.
- **Ignition when the predicted stop is 400 m above the ground.** 100 m crashed at full thrust; 600 m let one engine, which cannot hover, stop too high.
- **Engines may light only in the fall, below 900 m/s.** The ideal velocity on board is 1.06 km/s; one flight lit at Mach 12 and crashed.
- **20 t in the main tanks besides full headers.** Half of the scattered flights need more than the 30.65 t of the headers.
- **The bank command is shaped with feed-forward.** Yaw is the weak axis of the flaps, 1/40 of roll, and a bank turn at 60° angle of attack is
  mostly yaw. Steps in the bank angle made the ship tumble.
- **Landing on the natural point when the site is out of reach** (more than 150 m from it): a soft landing beside the site beats a crash on it.
- **The distance from the site is reported, not part of a success**, because nothing in this version controls it.

## What was tried and failed

- Entry guidance steering down to 600 or 450 m/s instead of 900: dives, ignition too fast. Not a cure for the miss.
- Cross-range corridor at one half and one quarter: more reversals, dives with the lift down, ignition at Mach 8.
- Ignition from the demand of the landing law after a free fall of the turn time: far too early, because three engines at least throttle slow
  the ship by more than 100 m/s during the turn.
- Attitude loop at 1.5 and 2 rad/s, greater turning acceleration: more lean at touchdown; one engine has not the torque.
- Switch to one engine at 50 m/s instead of 30; `T_m` of 5.5 to 7 s: worse.
- `LandingGuidance::with_least_sideways_time(7 s)`: 63 of 100 land with `T_m` = 4 s and 65 with 2.5 s, against 63 without it. The lean falls
  (median 5.1° instead of 9.4° with 2.5 s), the sideways speed rises (5.3 instead of 2.5 m/s). No gain beyond chance (about ±5), so not used.
- The other landing comparisons used four entries each (interface range and hand-over range 1500/46, 1600/43, 1600/49, 1700/40 km). In view of the sensitivity
  to the last digits, only differences seen in all four count.

## Known problems, and estimates without a source

1. Single flights are not converged after about 100 s (see State). The amplifier has not been found. Candidates: the bank solution every
   10 s, the limits taking hold, slosh masses meeting the wall (held for 428 of 451 s).
2. The miss, median 15 km. The fall is not steered, and the turn to lift-up takes as long as the fall. Note, section 9.3.
3. Of 100 flights 20 light above Mach 3 and only 5 of them land: they reach 900 m/s too low or too steep. Not traced further.
4. Touchdown at up to 6 m/s with up to 12° of lean is called a success. These limits are ESTIMATES, and 5 m/s sideways is not a good landing.
5. The aerodynamics is that of the ship with engines off, also in the supersonic burn.
6. No reaction jets: nothing steers for the first 27 s.
7. ESTIMATES, marked in the code: angle of attack 60°, limits on dynamic pressure (20 kPa) and heat flux (1 MW/m²), flap gains, 20 Pa for the flaps,
   turning acceleration on the engines, touchdown speed, all standard deviations of the scatter but density and wind, the limits of a success, and
   the bending moment of 39 MN m (skin of 3 mm at 205 MPa) in a test. Choices, also marked: entry angle, range, approach direction, throttles.
8. 100 t of payload was not flown: the Starship note finds that the flaps cannot hold 60° with it.

## Next steps, in order

1. **Find the amplifier.** Start in `mars_entry.rs`, test `half_the_step_changes_the_entry_by_the_order_of_the_method`; compare flights with 2 and 4 steps
   period by period from 80 s on and note the first decision that differs. Done when the cause is named and the landing point moves by less than 100 m from
   2 to 4 steps, or it is shown that it cannot.
2. **Steer the fall.** Start in `aerodynamic_law`, phase `Fall`. Predict fall and burn (`predict_entry` with a table at 80°, then `predict_landing_burn`), choose the
   bank so that the natural point meets the site, and begin the turn before 900 m/s. A law belongs in `src/guidance/descent/` with its own tests. Done when the
   median miss of `--dispersed 100` is below 1 km and no fewer flights land.
3. **Failures above Mach 3.** Start with `--dispersed 20`, flights 1 and 6. Done when the entry reaches 900 m/s above 6 km over the site in all of them, or the
   reason why it cannot is in the note.
4. **C++ twin**, below.
5. Trends with elevation and dust, 100 scattered flights at each point, on the GPU.
6. Use the ensemble statistics of `src/scenarios/mission.rs` in the campaign of the example, instead of its count alone.

## What the C++ version needs

Nothing here needs the Rust to be understood: the note has all formulas and constants. Write `Cosmos/Source/Flight/Scenarios/MarsEntry.h` and
its tests. `Cosmos/Source/UnitTests/CMakeLists.txt` lists `Flight/Scenarios_tests.cpp` for the scenarios; a file of its own
(`Flight/MarsEntry_tests.cpp`) must be added to that list first.

Order of work:
1. Constants, `Configuration`, `Draw` (random stream: channel 0 density, channel 1 factors, blocks 0 to 2; see `MarsEntryDraw::sample`).
2. Host only: `Trim`, lift and drag table, `flap_authority`, then the plan. Compare tables before flying anything.
3. `HOST_DEVICE`: the laws, `fly_mars_entry`, `touchdown`. Plan and flight are plain data; the vehicle is passed as the simulation passes it.
4. A kernel that flies one draw per thread, some hundred control periods per call; the bits must not depend on how a flight is cut.

Tricky numerics:
- 64-bit numbers. Two RK4 steps in a control period of 20 ms: step times highest frequency below 2.8.
- The density factor is held for 10 control periods, counted from the start of the flight and not of the call. Otherwise a pause changes the result.
- The commanded bank is wrapped to ±π; the shortest way round is taken.
- The bisection of the trim needs a change of sign over ±40° or must return an error.
- The turn time of the predicted burn must be greater than zero: it is held to at least one control period.

Tables to compare (`Cosmos/Rust/tools/emit_mars_entry_golden.cpp` would write `Cosmos/Rust/golden/mars_entry_<table>.tsv`), with proposed tolerances:

| Table | Tolerance |
|---|---|
| interface position and velocity for some targets and draws | 1e-12 relative |
| lift, drag at the eight Mach numbers; neutral flaps; flap authority | 1e-9 relative |
| state after 2500 control periods (50 s) | 1e-5 m, 1e-8 rad/s |
| terminal fall at eight elevations | 1e-10 relative |
| whole flights | **do not compare ends.** Compare the share of successes of 100 flights (63) and the medians in section 9.1 of the note |
