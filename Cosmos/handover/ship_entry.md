# Handover: Starship entry, belly-flop, flip and landing burn

## What this is

A scenario on top of `cosmos_flight`: the ship of version 3, empty of payload, flies from the entry
interface at 120 km to Starbase in four phases: coast, entry at 60 degrees of angle of attack, glide
on its belly, landing burn with the flip. It adds no physics of flight. It sets a starting state, the
laws and end conditions of each phase, and judges the result. The derivation, all constants with
their sources and all results are in `documents/derivations/ShipEntryFlight.md`. Rust only; no C++
and no golden table exist.

## State

Numbers from 2026-12-26, release build. Nominal flight in still air
(`cargo run --release -p cosmos_flight --example ship_entry`, from `Cosmos/Rust`, about 8 s):

- Lands at 1403.1 s, 6.2 m from the site, 1.82 m/s down, 0.42 m/s sideways, 4.7 degrees of tilt,
  1.35 degrees/s, 14.6 t of usable propellant left. It meets all landing criteria.
- Peaks: 8.72 kPa, 1.95 g across, 2.15 g along, 142 kW/m^2 (wall 1311 K), 4.88 MN m (limit 9.63).
  The gimbal reaches its stop (15 degrees) and its rate limit (20 degrees/s) in the flip.
- One limit is exceeded: the slosh model holds up to 1.125 m, the liquid is at 4.22 m.
- Energy and angular momentum of the unpowered flight close to 1.5e-8 and 1.1e-8.

**Dispersed flights do not land well enough.** With `--flights 20` (seed 2027, with wind) all 20 reach
the ground and 2 meet the criteria; with `--seed 2026 --flights 20` it is 1 of 20. In still air it was 4 of 20
for either seed. Four of the 40 hit the ground at more than 14 m/s.

## How to run and test

From `Cosmos/Rust`:

```bash
# events, peaks, criteria; optional history and dispersed flights (45 s on 10 cores)
cargo run --release -p cosmos_flight --example ship_entry -- \
  --history flight.tsv --every 25 --flights 20 --seed 2027
# trim and authority of the flaps against Mach number, centre of mass moved by 0.5 m
cargo run --release -p cosmos_flight --example ship_entry -- --trim 0.5
# 16 quick tests
cargo test -p cosmos_flight ship_entry
# with the two that fly the mission (use release)
cargo test --release -p cosmos_flight ship_entry -- --include-ignored
# from the repository root; the numbers of equations need the book texts
python3 Cosmos/Rust/tools/check_citations.py --only ship_entry
```

Seen: 18 passed with the ignored ones. Eleven wrong signs or factors were put into the module one at
a time (sweep loss, lift, planet rotation, measured density, lean of the glide, aim beyond the site,
buckling knockdown, heat load, orbit speed, moment arm, authority axis). Each made a test fail.

## Files and main functions

| File | What |
|---|---|
| `Cosmos/Rust/cosmos_flight/src/scenarios/ship_entry.rs` | the module |
| `Cosmos/Rust/cosmos_flight/src/scenarios/ship_entry_tests.rs` | its tests |
| `Cosmos/Rust/cosmos_flight/src/scenarios/ship_entry.citations.json` | sources |
| `Cosmos/Rust/cosmos_flight/examples/ship_entry.rs` | the example |
| `Cosmos/Rust/cosmos_flight/src/guidance/descent/belly_flop.rs` | `falling_body_guidance`, `glide_fall_miss`: the glide of a body that cannot fall straight, made for this scenario; note `EntryAndLandingGuidance.md`, section 6.5 |

- `ShipEntryConfiguration::starbase()`: all inputs as plain data. `ShipEntryDesign::nominal()`: all choices.
- `ShipEntryMission::starship(&configuration)`: builds vehicle, tables, laws, settings; checks them.
- `fly_ship_entry(...)`: flies some control periods and can be called again. `fly_to_the_end(...)`: all.
- `ShipEntryMission::dispersed_flight(site, azimuth, index)`; `still_air()` is the nominal flight.
- `ShipEntryOutcome::landing_shortfalls`, `exceeded_limits`: the judgement.
- `trimmed_ship`, `flap_authority`, `swept_cylinder_heat_flux`: usable alone.

## Decisions and why

- **Glide, not a vertical fall.** The flaps cannot trim the model flat between Mach 0.7 and 1.1, and at
  90 degrees it still has lift at Mach 0.3. The law treats the ship as a body with a leaning force.
- **Two engines end the burn**, not one as published: one lacks the torque.
- **The laws scale the density** with the measured dynamic pressure; the entry law predicts every 5 s.
- **The glide aims 140 m beyond the site** (`burn_shortfall`), measured on the nominal flight.
- **Criteria are fixed**: 20 m, 3 m/s, 1 m/s, 5 degrees, 5 degrees/s. Do not loosen them to raise the count.
- **Seed 2027.** The design was settled with ten flights of seed 2026 in view. If you change the design
  after looking at 2027, take a new seed for the final count and say so.

## What was tried and failed

- Response of the glide of 6 s at all speeds: the ship turned faster than its flaps can, heading errors
  to 94 degrees. Now 15 s above Mach 1 and 5 s below; 10 s above Mach 1 was worse for some flights.
- Attitude loop on the flaps at 1.5 to 2.5 rad/s: saturation. It stays at 0.5.
- Angular acceleration limit of 0.25 rad/s^2 on the engines: turns at 0.16 rad/s and falls over. The
  rate a limit allows is `a/(2 zeta omega)`.
- One engine at the end: gimbal at its stop. Tilt rate 0.08 or least time to go 3.5 s: more tilt left at touchdown.
- Entry range of 7.4e6 m or more: beyond what the entry can reach with its load limit (7.7e6: 130 to 300 km short).
- Entry prediction every 20 s with the nominal density: end of the entry scattered by 26 km.

## Known problems and estimates without a source

1. **Misses with wind.** Of ten flights that were looked at, those that miss by about 1 km flew over
   the site, turned round, and lit the engines with the nose pointing away; the turn then moves the
   ship 600 m further. They are too near already at 11.6 km. Likely cause: tail wind that no prediction
   knows, and a lift that cannot be switched off. Not solved.
2. **Sideways speed at touchdown** is over 1 m/s in most dispersed flights, also in still air and
   without navigation errors (median 1.5 m/s). Cause not found.
3. **Slosh.** 14 t of residuals lie against the wall for 1390 of 1403 s, held by a chosen spring, and
   leave the range of the slosh model in the flip. The gimbal activity and loads in the flip depend on it.
4. **Trim.** The drag at low speed is likely too low and the suction on the nose too high: the model flips
   at 115 m/s, webcasts show 87 to 101 m/s.
5. No public number: jet torque (assumed 0.03/0.3/0.3 MN m; propellant for about 1.7 t of impulse
   not counted), emissivity 0.85, limit of 12 kPa, landing criteria, all dispersions, gimbal rate, wind at
   Starbase (Kennedy Space Center stands in). All are marked ESTIMATE or ASSUMPTION in the code.
6. The heat flux is laminar, cold wall, on a plain cylinder. Nose and flap edges are hotter.
7. No ground contact, no arms, no forces of landing.
8. `descent_from_orbit` and `DispersionSpread` are private twins of what `scenarios/mission.rs` of the
   Earth ascent offers; that file was not in this branch.

## Next steps, in order

1. **Wind in the glide.** `glide_command` in `scenarios/ship_entry.rs`: use the wind that navigation
   measures (air-relative against ground velocity) in `glide_fall_miss`, whose code is in
   `guidance/descent/belly_flop.rs`. Done when the flights with wind miss like those without: at most
   one of 20 beyond 105 m, with a new seed.
2. **A bound on the heading at ignition**, or an aim point that keeps the ship short of the site until
   the burn; same files. Done when no flight lights its engines with the nose more than 45 degrees off.
3. **Sideways speed.** `guidance/descent/landing_guidance.rs`: fly the dispersed flights with one
   dispersion at a time. Done when the cause is named with numbers.
4. **Liquid in large motion** for 14 t of residuals, in `cosmos_dynamics` with its own note. Done when
   "slosh" is gone from the exceeded limits of the whole-flight test, which asserts it today.
5. Replace the private helpers by `scenarios/mission.rs` when it is merged. Done when the tests pass unchanged.
6. The C++ version.

## What the C++ version needs

Nothing of it exists. The class `FallingBody` with `falling_body_guidance` and `glide_fall_miss` is
missing in C++ as well (`Cosmos/Source/Flight/Guidance/Descent/`); start there.

Order: heating, buckling and orbit functions; `trimmed_ship`, `flap_authority`; `flight_from`;
`starship` (host only: it searches the trims); `fly_ship_entry` as host and device function without
allocation; judgement; `Cosmos/Source/UnitTests/Flight/ShipEntry_tests.cpp`, to be added to
`Cosmos/Source/UnitTests/CMakeLists.txt` beside `Flight/Starship_tests.cpp`.

Tricky:

- 64 bits. The step: 2 per 20 ms in the air, 3 on the engines. One step makes the stiff modes grow.
- Peaks, heat load and memory have to go on across calls: a paused flight must keep its bits.
- Phase ends are tested before guidance in the same period; a phase changes without a period between.
- The bisection of the trim needs the sign test first; "no trim" is a value, not an error.
- The measured density divides by the nominal one, which is zero above the atmosphere's model.
- Random numbers: block and slot of every dispersion are in section 10 of the note.

Tables to compare (`Cosmos/Rust/tools/emit_ship_entry_golden.cpp`, to
`Cosmos/Rust/golden/ship_entry_<table>.tsv`), with suggested tolerances:

| Table | Tolerance, relative |
|---|---|
| heating and buckling over radius, density, speed, angle | 1e-13 |
| trim and authority over Mach number and angle | 1e-9 (bisection) |
| starting states: nominal and dispersed flights 0 to 9 | 1e-12 |
| glide tables | 1e-9 |
| nominal state after 1, 10, 100 s | 1e-9 |
| state at each change of phase | 1e-6; the landing is sensitive: 50 m at ignition are 50 m on the ground |

The suggestions have not been tried.
