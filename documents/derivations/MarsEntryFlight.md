# Starship enters the air of Mars and lands: a scenario

Module `cosmos_flight::scenarios::mars_entry`, example `mars_entry`. C++ twin (not written yet):
`Cosmos/Source/Flight/Scenarios/MarsEntry.h`.

A scenario adds no physics. It is a starting state, a sequence of `fly_phase` calls with their laws and
end conditions, and the checks that show whether the result makes sense. The physics is in
`SixDegreeOfFreedomFlight.md`, `StarshipConfiguration.md`, `EntryAndLandingGuidance.md` and
`MarsAtmosphere.md`; this note derives only what the scenario adds: the starting vectors, the trim, the
authority of the flaps, the command shaping, the moment of ignition, and how to read the outcome.

**The result in one paragraph.** From 125 km and 7.5 km/s the ship flies to the ground; the air takes 99.5 % of
the energy. At the site the speed at which the drag carries the weight is Mach 1.5, so the engines must light
supersonic, at Mach 1.8 to 3.8. The landing takes 27 to 45 t, median 31 t, against 30.65 t in full header
tanks. Of 100 scattered flights 63 touch down within the limits of section 9, 18 crash with more than 10 m/s.
The median distance from the site is 15 km: nothing steers the ship in the last 40 s before the burn. **The end
of a single flight is not converged in the step** (section 9.2). Only statistics of many flights mean anything.

## 0. What the sources contribute

- **Sutton** ch. 4 names entry and landing as phases of a mission and gives the ideal velocity (4-6) that
  bounds the landing burn. **Wie** sec. 4.5, (4.74), gives the soft landing without air: the whole speed at the
  surface is a velocity change of the engines. **Zipfel** has the banked lift, (8.21), (8.22), and the ensemble mean and
  deviation, (10.126), (10.127). **Humble** ch. 2 sizes missions by velocity budgets. None treats a lifting
  entry at Mars with retropropulsion.
- They do not disagree. Without air, energy from 7.5 km/s at 125 km gives 7.56 km/s at the ground, which (4.74) has
  the engines remove. The air reduces that to the 0.5 to 0.9 km/s at which the burn begins (section 7).
- Public statements (accessed 2026-12-25): 7.5 km/s at entry [SX-MARS]; more than 99 % of the energy taken by the
  atmosphere, about 5 g, then supersonic retropropulsion [SX-MARS2017, p. 30, design of 2017]; a landing burn
  of about 40 s [SX-MARS2017T]; the header tanks hold the landing propellant [SX-MARS2017, p. 14]; candidate
  site AP-1 [LPSC-2021]. SpaceX has published no entry angle, attitude, bank, or landing propellant for Mars.

## 1. Frames, symbols, units

As in `Cosmos/VEHICLE_LIBRARY.md`: SI, radians, inertial axes that coincide with the planet-fixed ones at t = 0,
body x to the nose, z to the heat shield. Altitudes in the configuration are above the areoid; the simulation counts
from the level ellipsoid of `Planet::mars().with_level_flattening()`, and `altitude_above_level_ellipsoid` converts.

α angle of attack, σ bank angle (0 = lift up, positive to the right), γ angle of the velocity above the
horizontal, q dynamic pressure, ρ density, V speed relative to the air, l and d lift and drag per dynamic
pressure and mass (m²/kg), m mass, δ deflection of a flap, J inertia about the centre of mass.

## 2. The starting state

The site is given; the interface follows from it, so that a change of site moves the whole flight. With ŝ the
direction of the site at t = 0, f̂ the horizontal direction of the ground track where it reaches the
site (80° from north to east), ê = f̂ × ŝ the direction to its right, R the distance of the site from the centre, D the
range and X the cross range:

```text
aim      â = cos(X/R) ŝ − sin(X/R) ê          the site lies X to the right of the track      (2.1)
outward  ô = cos(D/R) â − sin(D/R) f̂'         f̂' = f̂ made perpendicular to â               (2.2)
velocity v = V₀ (cos γ₀ ĥ + sin γ₀ r̂)          ĥ forward and horizontal at the interface       (2.3)
```

The interface lies 125 km above the areoid on the normal of the ellipsoid at ô. The normal differs from the
radius by up to f sin 2φ, which moves it by at most 0.7 km. *Check:* by Napier's rule the arc to the site is
arccos(cos(D/R) cos(X/R)).

The site is where the *centre of mass* is when the drained ship stands on its skirt. The planet turns under the flight:
the guidance follows the site as it moves. The ship starts without rotation, in the attitude the entry guidance
first asks for, its bank solved for six times beforehand, as it would be during the approach.

**Assumption A1.** Until q reaches 20 Pa (27 s) nothing steers. The ship has no reaction jets in the model, because no
thrust is public. In the nominal flight the attitude then differs from the command by 0.01 rad. A real ship needs jets here.

## 3. Trim, lift and drag

The entry is flown at α = 60°, where the flaps trim in the middle of their travel. ESTIMATE: SpaceX has stated
no angle for Mars. The forward pair folds to 40° − s, the aft pair to 40° + s, and s is the root of the
pitching moment about the centre of mass at α, by bisection over ±40°; the moment must change its sign there, or the
constructor returns `NoTrim`. Then with the force F of the strip aerodynamics in calm air

```text
d = −F·v̂ / (q m),      l = (F_x sin α − F_z cos α) / (q m)                                    (3.1)
```

at eight Mach numbers from 1.2 to 40 in the air at 40 km. Below Mach 1.2 the table holds its end value. Result with
190.65 t: d = 2.24e-3 m²/kg and l/d = 0.48 above Mach 6. *Check:* the moment vanishes at 60° and restores.

## 4. The corridor

The predictor of the entry guidance flies the interface state with the greatest bank angle, 2.6 rad: angles that leave
the air again are too shallow. With the least, 0.2 rad: angles that pass a limit of section 5 are too steep.
Halving the interval gives −11.12° and −13.14°. The nominal angle is −0.2129 rad = −12.20°. It is a choice; the
corridor is 2.0° wide, ten standard deviations of the angle in section 9.

## 5. Limits and heating

| Limit in the guidance | Value | Source |
|---|---|---|
| load | 5 g₀ | about 5 g, SX-MARS2017 |
| dynamic pressure | 20 kPa | ESTIMATE |
| heat flux | 1 MW/m² | ESTIMATE |

The heat flux is a measure, not a prediction for a tile: the cold-wall convective flux at the stagnation point of a
sphere with the radius of the hull, `q̇ = k √(ρ/R_n) V³`, R_n = 4.5 m, k from Sutton and Graves for CO₂
(note on entry guidance, section 4.2). The ship meets the air broadside. The stagnation line of a cylinder with the
same radius gets about 1/√2 of it by the usual rule of thumb (ESTIMATE); edges of the flaps get more. Radiation
of the shock layer is NOT included and its size was not estimated.

## 6. Steering with the flaps

**Authority.** With g_j the angular acceleration per radian and Pa that flap j gives, from a central difference
about the trim, the front pair moved against one another gives A = g₂ − g₁, the aft pair B = g₄ − g₃. For
roll without yaw (and the reverse) the two pairs move by x and y with A_o x + B_o y = 0 for the other axis, the
larger motion being the travel of 15° that is counted on:

```text
a_w = travel · |A_w − B_w A_o/B_o|     if |B_o| ≥ |A_o|, otherwise with A and B exchanged       (6.1)
```

Pitch uses the sum of the sizes. Result: 1.1e-4, 1.3e-5 and 2.7e-6 rad/s² per Pa about roll, pitch, yaw. **Yaw is the
weak axis**, 1/40 of roll. Half of (6.1) is given to the attitude loop, half to the turn of the bank angle.

**A turn of the bank angle is a rotation about the velocity.** In body axes v̂ = (cos α, 0, sin α), so

```text
ω = (σ̇ cos α, α̇, σ̇ sin α),   and the same for the accelerations,                             (6.2)
σ̈_max = ½ q min(a_roll/cos α, a_yaw/sin α), at most 0.05 rad/s² .                             (6.3)
```

At α = 60° almost all of it is yaw: 4.7e-3 rad/s² at 3 kPa. A turn by 80° then takes 35 s.

**Command shaping.** The guidance asks for steps in σ. The command moves toward the wanted angle e away with

```text
rate wanted = min( √(2 σ̈_max |e|), |e|/2 s, 0.15 rad/s ),                                     (6.4)
```

which can always still stop, by an acceleration of at most σ̈_max, and goes to the attitude loop as feed-forward (6.2).
Without it (a step into the feedback) the ship tumbled in the first flights.

**Phases.** *Coast* to 20 Pa. *Entry*: `entry_guidance` at α = 60°, a new solution every 10 s, down to 900 m/s. *Fall*:
α = 80°, bank 0, until the burn is due. *Landing*.

## 7. The landing burn

**Why 900 m/s.** With 50.65 t on board the ideal velocity is `350 g₀ ln(190.65/140.0)` = 1.06 km/s. Gravity takes about
0.1 km/s of it in 30 s. Above 0.9 km/s the propellant cannot stop the ship, so the question of ignition is not asked
there. (Before this rule a flight lit its engines at Mach 12 in a dive and crashed with empty tanks.)

**When.** In the fall, once the drag is less than the thrust of three engines at 70 %, `predict_landing_burn` flies the
burn from the present state in every control period: the turn, three engines, one engine. The burn begins when the
predicted stop is less than 400 m above the ground.

**The turn takes as long as the attitude loop needs.** For a large error the quaternion feedback saturates and the body
turns at a constant rate. In that state the error term equals the rate term, k κ = c ω, and κ is limited by k κ ≤ a_max:

```text
ω_turn = a_max / (2 ζ ω₀) = 0.3 / (2 · 0.8 · 1.0) = 0.1875 rad/s ,                              (7.1)
```

whatever rate limit is given beside it. The turn time in the prediction is the angle between the nose and −v̂ over ω_turn;
flown turns took 6 to 10 s. (An earlier version set a rate limit of 0.5 rad/s, which (7.1) does not let act, assumed a
turn of 6 s, and hit the ground at 20 to 100 m/s.) The engines burn at their least throttle in the turn and take over
100 m/s out of the descent, which is why a rule that assumes free fall in the turn lights them far too early.

**The tilt cone.** The landing law closes its tilt limit at a rate Θ̇. A second-order loop follows a ramp late by 2ζ/ω₀ = 1.6 s,
so the ship touches down leaning by 0.03 + 1.6 Θ̇ or so. With Θ̇ = 0.2 rad/s that is 20°, with the 0.1 rad/s in use 11°.
A faster attitude loop did not help: one engine at 65 % has only about 0.2 rad/s² at full gimbal (ESTIMATE from thrust, lever and inertia).

**Margin** (tried with a cone of 0.2 rad/s, four entries each). 100 m asked for more than full thrust for 20 s and crashed. 600 m left one engine, whose least thrust is
twice the weight, to stop the ship high above the ground; it is then cut off and falls. 400 m lies between.

**Where.** The law is given the site if the burn's natural point lies within 150 m of it, else the natural point.

| Landing constant | Value | Kind |
|---|---|---|
| engines first, then | 3, 1 | choice; official count of gimballed engines is 3 |
| reference throttle | 0.70, 0.55 | choice, section 8.11 of the guidance note |
| switch speed, touchdown speed | 30, 2 m/s | choice, ESTIMATE |
| a_max of the attitude loop | 0.3 rad/s² | ESTIMATE: three engines at least throttle |
| greatest tilt, tilt at touchdown, cone, T_m, alignment | 1.4 rad, 0.03 rad, 0.1 rad/s, 4 s, 0.5 rad | tried in flights |
| propellant in the main tanks above residuals | 20 t | choice, section 8 |
| reserve at which the feed changes to the headers | 1 t each | choice |

## 8. The thin air

`example --sites` and `--dust`. Density at the site, and the speed at which the drag alone carries the weight,
V = √(2g/(ρ d)):

| elevation, m | −7000 | −5000 | −3900 (AP-1) | −3000 | −2000 | −1000 | 0 | 2000 |
|---|---|---|---|---|---|---|---|---|
| ρ, kg/m³ | 0.0268 | 0.0223 | 0.0202 | 0.0186 | 0.0170 | 0.0155 | 0.0142 | 0.0118 |
| V, m/s | 307 | 336 | 353 | 367 | 385 | 405 | 425 | 470 |
| Mach | 1.31 | 1.43 | 1.51 | 1.57 | 1.64 | 1.73 | 1.82 | 2.01 |

With the same d the ship would fall at 85 m/s in the air of Earth at sea level. On Mars the engines have to do four to five times that, wherever it lands, and
the ship is not even at this speed when they light: 496 m/s, Mach 2.1, in the nominal flight.

**Propellant.** Nominal 33.7 t, burn 31 s. In 100 scattered flights 10 % took less than 27.1 t, half less than 30.7 t, 10 %
more than 44.3 t; 52 took more than the 30.65 t of the full header tanks, which SpaceX named as the landing propellant in 2017.
So this model needs propellant in the main tanks. Causes to look at first: the wide dispersion of the ignition speed, the tilt
of 60 to 75° in which the burn begins, and the dry mass, which is an estimate.
SpaceX's burn of 40 s (2017) and 5 g compare with 29 to 47 s and 3.5 to 4.4 g here.

**The flown differences between sites or dust days are NOT a trend.** With other elevations the flights used 31 to 45 t and with
other dust 30 to 45 t, in no order, and three of seven sites and two of seven dust cases failed. A change of site or dust also
changes the last bank reversals, and that outweighs the density (section 9.2). A trend needs many scattered flights at each
elevation, which is what the GPU version is for. Both failures with dust are among the three flights in which the
guidance expected another dust than there was; three flights are too few to conclude from.

## 9. How good it is

**A success** is a touchdown with at most 6 m/s down, 6 m/s sideways, and 12° of lean. These limits were fixed before
the scattered flights. ESTIMATES: no limit is public. A drained ship on the edge of its skirt tips over at
atan(4.5 m/h) with h the height of its centre of mass; a test holds 12° below it. There is no ground contact in the
model, and 5 m/s sideways would need legs that nobody has described. The distance from the site is not part of it and is
reported beside it.

**Scatter**, one standard deviation: density by `mars_density_uncertainty`; the InSight design wind; 0.2° in γ₀, 5 km in
the place of the interface, 5 % aerodynamic force, 15 % crossflow drag, 2 % thrust, 0.5 % specific impulse, 1 % dry mass
(all ESTIMATES). No turbulence: none is published for Mars.

### 9.1 Results (release, 2 steps per period)

| | nominal | 100 flights: 10 %, half, 90 % below |
|---|---|---|
| lights at Mach | 2.12 | 1.81, 2.08, 3.84 |
| propellant, t | 33.7 | 27.1, 30.7, 44.3 |
| down, m/s | 4.98 | 2.4, 3.5, 46 |
| sideways, m/s | 4.95 | 0.6, 2.5, 38 |
| lean, deg | 10.4 | 5.3, 9.4, 26 |
| miss, km | 2.1 | 4.6, 15.3, 41 |
| q, kPa | 14.3 | 13.2, 14.8, 17.0 |
| load, g₀ | 3.7 (4.5 along the axis in the burn) | 3.5, 3.8, 4.4 |

Other peaks of the nominal flight: heat flux 675 kW/m², heat load 75 MJ/m², bending moment 10.2 MN m, gimbal at both stops of both
axes (15° each) and both rate limits (20°/s each), slosh amplitude 4.5 m, which is the wall. The slosh mass is held at
the wall for 428 of 451 s, because the nearly empty main tanks are outside the slosh model.

The first 20 flights of the seed: 13 successes (14 with 4 steps). Failures and why: 1 and 6 had to light at once when the fall
began, at Mach 3.8, and ran out of propellant (41 and 105 m/s; why they were so low and steep there was not traced); 2 stopped too high on one engine and fell (18 m/s); 0, 4 and 10
were too fast sideways (6.2, 8.3, 8.8 m/s); 18 leaned 14°.

### 9.2 The step, and what is not converged

The highest frequency of the drained ship asks for 2 RK4 steps in the control period of 20 ms (step below 2.8/ω). In the first
50 s, with 2, 4 and 8 steps, the angular velocity differs by 3.1e-9, then 2.7e-10 rad/s: a factor 11 for half the step, between the third
order of the frozen mass and actuators and the fourth of RK4.

After about 100 s this ends. Differences of 1e-7 m at 80 s are 8e-3 m at 100 s, 100 m at 300 s, and kilometres at the ground:

| steps per period | miss, m | down | sideways | lean |
|---|---|---|---|---|
| 2 | 2134 | 4.98 | 4.95 | 10.40° |
| 4 | 1038 | 4.12 | 2.64 | 12.04° (over the limit) |
| 8 | 1349 | 4.28 | 2.54 | 9.26° |
| 16 | 6171 | 2.60 | 0.20 | 9.17° |

It is not an instability of the integration: each run is stable, and the budgets below close. It is a closed loop with switches (a new bank
solution every 10 s, limits that take hold, bank reversals, slosh masses that meet the wall). Which switch amplifies has not been found.
**Consequences.** A landing point is known to some kilometres only. Settings that were compared by single flights are distinguished only
where four different entries agreed. Another compiler or the GPU will land elsewhere; compare statistics, not ends.

### 9.3 Why it misses the site

1. *Hardly the entry law.* At 900 m/s it delivered the ship within 5 km of its range (four of six within 1.6 km) for interface ranges of
   1400 to 1700 km, and 1 to 8 km beside the track, about the width its cross-range corridor allows between reversals.
2. *The fall.* The entry ends in whatever bank it had. By (6.3) the turn to lift-up takes as long as the fall itself, 30 to 100 s, and
   the lift, about 3 m/s², meanwhile points sideways or down. From the same height and speed the fall covered 35 km with the
   lift down and 60 km with it up. Nothing steers that out. Sideways, 3 m/s² for 40 s is 2.4 km.
3. *The hand-over range* of 43 km is the value of the nominal flight, not a law.

Tried: letting the entry guidance steer down to 600 or 450 m/s made it dive early; narrower cross-range limits brought more
reversals and dives into ignition at Mach 8. What is missing is a law for the fall that predicts fall and burn and steers with the
bank angle, begun before the lift has to be turned.

## 10. Budgets and tests

With f the force of engines and air per mass that an accelerometer reads, turned into inertial axes, and U the potential with J2:

```text
Δ(½v² − U) = ∫ f·v dt,        Δ(r × v)_z = ∫ (r × f)_z dt ,                                    (10.1)
```

the second because gravity with J2 is the same all around the axis of the planet. Trapezoids over the control periods close both to better than 1e-4 of the
change, 2.7e7 J/kg. The integral of the flow equals the propellant used to 2e-3.

Ordinary suite: starting state by spherical trigonometry; draws; refused configurations; trim and its stability; command shaping
against the trapezoidal profile; (7.1); terminal speed; corridor; the limits of a success; tipping angle; a paused flight has the bits of
one in a piece. Whole flights (`#[ignore]`, 10 s in release): nominal landing, peaks, heat flux, propellant, budgets, order of
the step, 20 scattered flights.

## 11. Not modelled, and what it means here

- **Aerodynamics with engines on.** The jets of a supersonic burn shield the ship from the wind and may remove most of its drag. The
  aerodynamics here is that of the ship without engines. Real burns could be longer.
- Reaction jets (A1), ground contact, legs, plume and ground effects, propellant settling after 7 minutes of side load.
- Slosh in header tanks and with large amplitude. One engine cannot control roll; the flaps have no air at the end.
- Turbulence, engine failures (the configuration of the simulation allows them; not flown here), a payload (100 t: the flaps cannot
  trim 60° with it, see the Starship note).
- Radiative and turbulent heating; wall temperature; ablation.

## References on the web (accessed 2026-12-25)

SX-MARS spacex.com/humanspaceflight/mars · SX-MARS2017, SX-MARS2017T slides and transcript of 2017 (web.archive.org) · LPSC-2021 abstract
2420, Golombek et al. Full addresses in `mars_entry.citations.json`.
