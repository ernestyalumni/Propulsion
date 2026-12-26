# Mars ascent: handover

First version, written before the work was finished.

## What this is

The Starship ship alone, refilled, from the surface of Mars into a low orbit,
and the velocity left there for the injection toward the Earth. A scenario on
top of `cosmos_flight::{simulation, starship, guidance}`; it adds no physics.

## State

Rust: the nominal flight with 50 t of payload reaches 100 x 250 km with 1,115
m/s left beyond the injection; 20 of 20 dispersed flights of seed 2026 reach
the orbit. No tests, note or citation sidecar yet. No C++.

    cd Cosmos/Rust
    cargo run --release -p cosmos_flight --example mars_ascent -- --dispersed 20

## Files

- `Cosmos/Rust/cosmos_flight/src/scenarios/mars_ascent.rs`: the mission.
- `Cosmos/Rust/cosmos_flight/src/scenarios/mission.rs`: helpers shared by
  scenarios.
- `Cosmos/Rust/cosmos_flight/examples/mars_ascent.rs`: the example.

## Next steps

1. Tests, `documents/derivations/MarsAscentFlight.md`, citation sidecar.
2. The C++ version.
