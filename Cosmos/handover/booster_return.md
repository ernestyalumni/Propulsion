# Handover: booster return

For a reader who has only this repository. All paths are relative to its root.

## What this is

Super Heavy after staging, in two separate segments, each from a stated starting state:

1. **Flip.** From staging at 56.3 km, 147 degrees about the pitch axis on three gimballed engines, while
   the liquid sloshes and the hull bends, to rest in the new attitude.
2. **Landing.** From 4 km above the pad, 380 m/s straight down: fall on grid fins, then the burn on thirteen
   and then three engines to zero velocity at the height of the catch arms.

The flight between them is not modelled. Boostback is out of scope by decision of the library: no
prediction of where an unpowered vehicle comes down, no steering that moves that point. Do not add it.

The physics is in other modules (`cosmos_flight::{simulation, guidance, starship}` and what they rest on).
This one holds starting states, phases, end conditions, dispersions and the judgement of the result.

## State

The Rust is complete; the C++ and CUDA are not begun. Numbers from

    cd Cosmos/Rust && cargo run --release -p cosmos_flight --example booster_return -- --dispersed 20

- Flip: done after 33.24 s, attitude error 0.032 deg, rate 0.004 deg/s, gimbal at most 3.62 of 15 deg, gimbal
  rate at its limit of 20 deg/s for moments, slosh at most 0.544 m (the linear model holds to 0.831 m),
  bending moment 2.79 MN m, propellant 75.1 t.
- Landing: ignition at 4.62 s, 2304 m, 354 m/s; three engines from 15.72 s; ends at 25.84 s, miss 0.90 m, sideways
  0.32 m/s, vertical 0.03 m/s, tilt 0.34 deg, 6.3 t of usable propellant left, bending moment 4.0 MN m.
- Dispersed, seed 20261226: 20 of 20 flips and 18 of 20 landings meet the criterion that was set before.
  Copies 11 and 17 miss it by the sideways speed alone (0.525 and 0.516 against 0.5 m/s).

## How to run and test

    cd Cosmos/Rust
    cargo test --release -p cosmos_flight booster_return     # the whole suite of the module
    cargo test --release -p cosmos_flight descent            # the landing law it changed
    cargo run --release -p cosmos_flight --example booster_return -- --history /some/directory
    python3 Cosmos/Rust/tools/check_citations.py --only booster_return     # from the root

Use release: a flight that takes a fraction of a second there takes ten seconds in a debug build, and eight
of the 22 tests are ignored in debug. The whole of `cosmos_flight` took 12 s in release. `--history` writes `booster_flip.tsv` and
`booster_landing.tsv`, one line per control period.

## Files and main functions

| File | What |
|---|---|
| `documents/derivations/BoosterReturnFlight.md` | derivation, sources, constants, results, limits |
| `Cosmos/Rust/cosmos_flight/src/scenarios/booster_return.rs` | the module and its tests |
| `Cosmos/Rust/cosmos_flight/src/scenarios/booster_return.citations.json` | sources, machine readable |
| `Cosmos/Rust/cosmos_flight/examples/booster_return.rs` | the example |
| `Cosmos/Rust/cosmos_flight/src/guidance/descent/landing_guidance.rs` | landing law; `with_least_sideways_time` is new |

`super_heavy_return` makes the configuration of the worked example, `BoosterReturn::new` checks it.
`start_flip`, `fly_flip`, `flip_result`, and the same three for the landing, fly one copy. A flight is plain
data and can pause after any number of control periods with the same bits. Constants: `mod super_heavy`.

## Decisions and why

- **Success is judged from the true state**, not from navigation, and any status but `Ended` is a failure.
- **The turn plans 15 percent of the gimbal range.** With 25 percent the liquid came to 0.81 m, almost the end
  of the linear slosh model.
- **The landing law has a second time for its horizontal gains** (`least_sideways_time`). One time for both
  parts either made the horizontal loop oscillate with the attitude loop or the vertical part too slow. It is
  zero unless asked for: then the law gives the bits of before, which the golden table of the C++ checks.
- **The attitude loop of the landing is faster (0.8 rad/s) than that of the flip (0.6).** At 0.8 the flip
  would keep only 36 degrees of phase.
- **The landing ends when the vehicle on three engines no longer descends.** The law
  aims to arrive with 0.5 m/s; a small error stops it some centimetres higher, still braking, and it would
  rise again.
- **The bound on the miss of the arms and all dispersions are estimates.** Nothing is public.

## What was tried and failed

- One time to go of 2, 10 or 15 s in the landing law: oscillation, or arrival with 30 m/s and dry tanks.
- Feeding the rate of the commanded thrust direction forward to the attitude loop: a larger miss (4.4 m).
- A start from 6 km and 600 m/s at half thrust: the burn begins at once and the tanks run dry. At nine
  tenths of thrust it lands, 0.508 m/s sideways.
- A median wind: the vehicle comes to rest upright 10 to 20 m from the arms.

## Known problems and estimates without a source

- The two failed copies. Cause: the horizontal loop needs 21.7 s, as long as the burn, so an offset of 10 m
  is not closed on arrival. Shown by flying the copies again without their offset: both then succeed.
- The nominal landing drifts up to 1 m/s sideways because three grid fins at 0, 90 and 270 degrees do not
  balance their drag.
- No steady wind and no turbulence in the campaign.
- One integration step per control period is accurate to a millimetre, but step halving shows the order of the
  method after ignition only from four steps on: the start of the engines is a corner.
- The flip takes 33 s; the real booster lights the next burn a few seconds after staging.
- The burn's thrust, about 16.5 MN, is above the 15.6 MN of an FAA noise model of the landing.
- Estimates, marked ESTIMATE in the code: height of the arms (60 m), staging altitude and angle, start of the
  fall, landing propellant, all dispersions, all tolerances, bending and heat limits.
- Dispersion sampling lives in this file. If a shared `scenarios/mission.rs` exists by the time you read
  this, compare the two and keep one.

## Next steps, in order

1. **C++ landing law.** Add `least_sideways_time` to `Cosmos/Source/Flight/Guidance/Descent/LandingGuidance.h`:
   equation (8.20a) of `documents/derivations/EntryAndLandingGuidance.md`. Done when the present golden table
   is reproduced with the field at zero, and a new one with it set.
2. **C++ scenario**, `Cosmos/Source/Flight/Scenarios/BoosterReturn.h`; see below.
3. **The horizontal loop.** Start in section 4.3 of the note: a faster attitude loop, or an earlier and longer
   burn. Done when copies 11 and 17 succeed with the seed and the tolerances untouched.
4. **Wind.** An estimate of the steady sideways force in `landing_guidance.rs`. Done when
   `a_median_wind_carries_the_landing_off_the_arms` has to be rewritten because the vehicle hits the arms.
5. **A turn with bounded jerk** in `Cosmos/Rust/cosmos_flight/src/guidance/ascent/eigenaxis_slew.rs`. Done when
   the flip leaves some of the gimbal rate unused.

## What the C++ version needs

Order: step 1 above; the plain structs; `starting_state` (note, section 2); `StartDraw::sample` (section 5);
the flip; the landing; the two result functions; `super_heavy_return`. The test file
`Cosmos/Source/UnitTests/Flight/BoosterReturn_tests.cpp` is already registered in CMake.

Tricky:

- `fly_phase` returns `Ended` before flying a period when the end condition already holds, and `Paused` when the
  number of periods is used up. The loop over phases must subtract the periods already flown in this call.
- The state is that of the origin O, the start that of the centre of mass (2.4).
- The draw: element `k mod 4` of block `k/4`, order as in section 5, cut off at three; the landing adds 2^20 to
  the trajectory.
- Time is a sum of steps. Compare event times with a tolerance, not for equality.
- `EigenaxisSlew::about` with +y, not the shortest way.

Golden tables, written by `Cosmos/Rust/tools/emit_booster_return_golden.cpp` (not written) to
`Cosmos/Rust/golden/booster_return_<table>.tsv`, and the tolerances to begin with:

| Table | Content | Relative tolerance |
|---|---|---|
| `draw` | 24 numbers of trajectories 0 to 19 for both segments | 1e-13 |
| `start` | state of both segments, nominal and two copies | 1e-12 |
| `flip` | state every 100 control periods, and the result | 1e-8 |
| `landing` | the same | 1e-7 up to ignition, 1e-6 after |

The last two are proposals: rounding grows along a closed loop, so measure it before fixing them. Use 64-bit
numbers; in 32 bits an inertial position on Earth is known to half a metre.
