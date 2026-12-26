# Instructions for AI coding tools

Working on liquid rocket engines, atmospheres, Starship or flexible flight
(`Cosmos/`)? Read `Cosmos/handover/README.md` first, then
`Cosmos/VEHICLE_LIBRARY.md`.

- Work on a branch, never on `master`. Push or open a pull request only when asked.
- Numerical modules follow `documents/stories/15-*.md` and `16-*.md`: derivation
  note first, then Rust with tests, then C++; golden tables come from C++.
- Never edit or regenerate a golden table to make a test pass.
- Never copy text from the copyrighted books into the repository.
- Do not run `cargo fmt`.
- Report only what you ran, and say what you did not.
