# Handover: engine_dynamics (start, throttling and shutdown of an engine)

First version, written before the module was complete. It is corrected at the
end of the work; if you still read this line, the work was cut off here.

## What this is

A transient model of pump-fed liquid rocket engines whose steady state is the
balance of the `cycle` module. Derivation: `documents/derivations/EngineTransients.md`.
Rust: `Cosmos/Rust/cosmos_propulsion/src/liquid_engine/engine_dynamics/`.

## State

- Derivation note: complete, sections 0 to 17, section 16 is the interface.
- `stiff.rs`, `slow_modes.rs`, `valve.rs`: written, each with tests.
- `gas.rs`: written, no tests yet.
- `mod.rs` declares `network`, `from_cycle`, `simulation`, `throttling`,
  `engine_tests` and `test_support`, which are not written. Until they are, the
  crate does not compile.
- No C++, no golden tables, no citation sidecar.

## Next steps

1. `network.rs` (note, sections 3 to 8), `from_cycle.rs` (sections 4.2 and 8),
   `simulation.rs` (sections 7, 9, 10, 12), `throttling.rs` (sections 11, 12).
2. `engine_tests.rs`: section 15 of the note, first "every rate vanishes at the
   balance".
3. An example with one start and one shutdown.
4. `citations.json`.
