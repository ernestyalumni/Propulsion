# Earth ascent: handover

First version, written before the work was finished. See the end of the file
for what is open.

## What this is

Launch of Starship version 3 with Super Heavy from Starbase into a low orbit:
pad, roll, pitch-over, throttle bucket, hot staging, ship burn to cut-off.
A scenario on top of `cosmos_flight::{simulation, starship, guidance}`.

## State

Rust flies from the pad to the target orbit in calm air. No note, no tests of
the scenario file and no C++ yet.

## How to run

    cd Cosmos/Rust
    cargo run --release -p cosmos_flight --example earth_ascent

## Files

- `Cosmos/Rust/cosmos_flight/src/scenarios/earth_ascent.rs`: the mission.
- `Cosmos/Rust/cosmos_flight/src/scenarios/mission.rs`: helpers shared by
  scenarios: pad state, orbit elements, dispersions, statistics.
- `Cosmos/Rust/cosmos_flight/examples/earth_ascent.rs`: the example.

## Next steps

1. Tests, derivation note `documents/derivations/EarthAscentFlight.md`,
   citation sidecar.
2. Dispersed flights, engine loss, one orbit in `cosmos_astrodynamics`.
3. The C++ version.
