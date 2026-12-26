# Handover: booster return (first version, corrected at the end of the work)

## What this is

Super Heavy after staging in two separate segments: the flip on gimballed
engines, and the fall with the landing burn to the catch arms. The flight
between them is not modelled, and nothing here predicts or steers where an
unpowered vehicle comes down.

## State

Rust module `Cosmos/Rust/cosmos_flight/src/scenarios/booster_return.rs` with 20
tests; 18 pass, 2 fail (`the_nose_ends_level_and_against_the_ground_track`,
`halving_the_step_changes_the_result_by_the_order_of_the_method`). The example
`Cosmos/Rust/cosmos_flight/examples/booster_return.rs` does not compile: it reads
the monitor field `angle_of_attack`, now `pressure_angle`.

## How to run and test

    cd Cosmos/Rust
    cargo test --release -p cosmos_flight booster_return
    cargo run --release -p cosmos_flight --example booster_return -- --dispersed 20

## Next steps

1. Repair the two tests and the example.
2. Write `documents/derivations/BoosterReturnFlight.md` and the sidecar
   `booster_return.citations.json` beside the module.
3. A test for `least_sideways_time` in the landing law, and its line in
   `documents/derivations/EntryAndLandingGuidance.md`, section 8.8.
4. C++ version `Cosmos/Source/Flight/Scenarios/BoosterReturn.h`: not begun.
