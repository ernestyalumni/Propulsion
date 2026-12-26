# Handover: Starship entry, belly-flop, flip and landing burn

FIRST VERSION, written before the module was finished.

## What this is

A scenario on top of `cosmos_flight`: the ship of version 3 without payload flies
from 120 km to Starbase in four phases (coast, entry, glide on its belly, landing
burn). It adds no physics of flight; it sets a starting state, laws, end
conditions and checks.

## State

- `cargo run --release -p cosmos_flight --example ship_entry` flies to the ground
  in about 13 s of processor time.
- Coast and entry work: the ship is handed over at 700 m/s and 30.3 km.
- Glide and landing do NOT work: ground contact at 98.6 m/s, 831 m from the site,
  82 degrees of tilt, header tanks empty.

## Files

- `Cosmos/Rust/cosmos_flight/src/scenarios/ship_entry.rs`: the module.
- `Cosmos/Rust/cosmos_flight/examples/ship_entry.rs`: the example.
- `Cosmos/Rust/cosmos_flight/src/guidance/descent/belly_flop.rs`:
  `falling_body_guidance`, added for this scenario.

## Next steps

1. Find why the attitude is lost in the glide.
2. Tests, derivation note, citation sidecar.
