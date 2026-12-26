# Handover: Starship entry and landing on Mars (`mars_entry`)

First version, written before the work was finished. See the last commit that
touches this file for the final state.

## What this is
A scenario of the flight crate: the ship enters the air of Mars at 125 km and
7.5 km/s, holds its lift down and then up, reverses its bank, falls with the
belly to the wind and lands on its engines at a site of stated elevation.

## State
- `Cosmos/Rust/cosmos_flight/src/scenarios/mars_entry.rs` builds and flies from
  the interface to the ground in about 2.4 s in release.
- The constants in the file crash the ship (40 m/s, upside down, 12 km from the
  site). An earlier set touched down at about 2 m/s, 11 km from the site.
- There are temporary overrides through environment variables (`tune`) and a
  temporary example `mars_probe.rs`. Both must go.
- No tests, no derivation note, no citation sidecar yet.

## How to run and test
From `Cosmos/Rust`:
`cargo run --release -p cosmos_flight --example mars_entry`

## Next steps, in order
1. Make the burn land and find the cause of the miss.
2. Tests, then `documents/derivations/MarsEntryFlight.md` and the sidecar.
3. The C++ twin (`Cosmos/Source/Flight/Scenarios/MarsEntry.h`).
