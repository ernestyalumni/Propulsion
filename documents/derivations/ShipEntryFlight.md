# Entry, belly-flop, flip and landing burn of Starship

Rust `cosmos_flight::scenarios::ship_entry`. A C++ twin does not exist yet; its place is
`Cosmos/Source/Flight/Scenarios/ShipEntry.h`. Frames, units and signs are those of
`Cosmos/VEHICLE_LIBRARY.md`. The scenario joins finished modules; it adds a starting state,
a sequence of phases and checks. Notes it builds on:

| Name | Note | What is taken from it |
|---|---|---|
| SF | `SixDegreeOfFreedomFlight.md` | `fly_phase`, state, dispersions, summary |
| SC | `StarshipConfiguration.md` | the ship of version 3, its shape, flaps, engines, gains |
| EG | `EntryAndLandingGuidance.md` | entry law (5), fall (6), ignition (7), landing law (8), heating of a sphere |
| SA | `StripAerodynamics.md` | loads on hull and flaps |
| PS | `PropellantSlosh.md` | the slosh model and where it ends |

An **ESTIMATE** is ours; an **ASSUMPTION** stands where no public number exists.

## 0. What the books contribute

- **Wie sec. 3.3** (pp. 233-234) gives the energy and the angular momentum of an ellipse,
  (3.39) and (3.42). They make the state at the interface, section 3.
- **Sutton sec. 4.3** has the same speed as (4-29). The sentence after it calls `a` the major
  axis; by dimension and by the limit `R = a` it has to be the semi-major axis. **Sec. 4.5**
  (pp. 127-131) says of re-entry, without formulas, that a landing at a chosen place needs a
  given velocity vector at a given altitude and distance. That is what the entry law makes.
- **Zipfel**'s equations of flight over a rotating planet are used through SF and EG.
- None of them has the heating of a cylinder broadside to the flow, flaps that fold, or a
  vehicle that turns over before it lands.

## 1. The flight

| Phase | Begins | Law | Effectors |
|---|---|---|---|
| Coast | 120 km | entry law | assumed jets |
| Entry | q ≥ 200 Pa | entry law: α = 60°, range by the size of the bank angle, cross-range by its sign | flaps and jets |
| Glide | airspeed ≤ 700 m/s | falling body with a leaning force, EG 6.5 | flaps |
| Landing | the predicted burn would end 150 m above the site | landing law, EG 8 | engines; three, then two |
| Landed | the centre of mass is down at its height on the standing ship | | |

A phase ends in the period in which its condition is first true. The end condition only
reads. `fly_ship_entry` flies at most a given number of control periods and can be called
again: everything that lasts is in `ShipEntryFlight`, plain data without pointers, so one
flight is one element of an array on a GPU.

**Assumptions.** A1. The ship is empty of payload and enters with the residuals of its main
tanks (10 t oxygen, 4 t methane) and full header tanks (30.65 t). A2. The coast is flown by
jets whose torque nobody has published: `[0.03, 0.3, 0.3]` MN m. Their propellant is not
counted. A3. Heating is that of a cold wall and never acts back on the flight. A4. No contact
with the ground or the tower: the flight ends when the centre of mass arrives.

## 2. Heating of the windward side

The ship meets the air broadside, so the hottest line on the hull is the stagnation line of a
swept cylinder of radius `R = 4.5 m`. For a sphere, EG has `q̇_s = K √(ρ/R) V³` with `K` from
Sutton and Graves. Tauber (NASA TP-2914, (40), (41), pp. 6-7) gives for a cylinder whose axis
is swept by `Λ` from the normal of the flow, against the same formula for the sphere,

```text
q̇_c/q̇_s = (1.29/1.83)(1 − 0.18 sin²Λ) cos Λ .                               (2.1)
```

The ratio 0.705 is near 1/√2, which follows from the velocity gradients: that of a sphere
enters twice, for two directions of spreading. With the angle of attack `α` between axis and
wind, `Λ = 90° − α`:

```text
q̇ = (1.29/1.83) K √(ρ/R) V³ (1 − 0.18 cos²α) |sin α|      W/m²              (2.2)
```

`K` is the library's, not Tauber's 1.83e-4, so that one constant heats all vehicles. The entry
law limits the heating of a *sphere*. It gets the radius that makes both equal, from
`√(1/R_n) = f √(1/R)`, `f` the factor of (2.2) without `K √(ρ/R) V³`:

```text
R_n = R/f² ,      13.2 m at α = 60°                                         (2.3)
q̇ = ε σ T⁴ ,      σ = 5.670374419e-8 W/(m² K⁴)                              (2.4)
```

(2.4) turns a wall temperature into a flux and back. Nose, flap edges and hinge gaps are
hotter; nothing here describes them. (2.2) is laminar: at the greatest dynamic pressure the
flow will be turbulent, and then the number is too low.

## 3. The state at the interface

A circular orbit at 270 km (reported for Flights 14 to 16: 262-276 km) is lowered to a perigee
of 50 km, a **choice**; that costs 65 m/s. With the geocentric radii `r_a`, `r_p`, `r`:

```text
v² = μ (2/r − 1/a),   a = (r_a + r_p)/2                                     (3.1)
h² = 2μ r_a r_p/(r_a + r_p),   cos γ = h/(r v),   γ < 0                      (3.2)
```

(3.2) follows from equal energies at the two ends: `v_a²/2 − μ/r_a = v_p²/2 − μ/r_p` with
`h = r_a v_a = r_p v_p`. At 120 km: 7856.0 m/s inertial and −0.898°. (Flight 4, not from an
orbit, was fitted with −1.05° at 111 km.)

**Place.** On the sphere of the equatorial radius `a_e`, with `û` the vertical and `t̂` the
direction of flight at the site and `r̂ = t̂ × û`: go back by `β = range/a_e` and to the left by
`λ = cross-range/a_e`,

```text
û₀ = cos β û − sin β t̂ ,   ŝ = cos β t̂ + sin β û ,
û₁ = cos λ û₀ − sin λ r̂ ,                                                    (3.3)
```

take latitude and longitude of `û₁` as geodetic ones and set the altitude. The ellipsoid moves
the range by up to 0.3 percent, which nothing needs to know.

**Velocity.** The inertial speed and angle are given; the ground track is to lie along `ŝ` made
level. Let `c⃗` be the level part of `Ω⃗ × r⃗`. The level part of the inertial velocity is
`c⃗ + s ŝ` with `|c⃗ + s ŝ| = v cos γ`, so

```text
s = −c⃗·ŝ + √((c⃗·ŝ)² − c² + v² cos²γ) ,   v⃗ = c⃗ + s ŝ + v sin γ û .            (3.4)
```

**Attitude.** The one that the entry law asks for first (`attitude_from_wind_angles` of EG),
at rest. The state holds the origin O at the gimbal plane, the interface is where the centre of
mass is: `r⃗_O = r⃗ − R c⃗_b`.                                                     (3.5)

## 4. Trim and authority of the flaps against Mach number

At angle of attack `α` the wind on the rigid ship is `V (cos α, 0, sin α)` in body axes. The
forward pair is folded by `δ_f`, the aft pair by `δ_a`; zero is extended. With
`δ_f + δ_a = Σ` fixed at 80°, trim is one equation:

```text
M_c(δ_f) = M_O − (c⃗ × F⃗) = 0  about the pitch axis, δ_a = Σ − δ_f .         (4.1)
```

Folding a forward flap takes force off the nose: the moment falls with `δ_f`, so a change of
sign between 0 and Σ is one root and 40 bisections find it. Without the change of sign there is
no trim, and the function says so. Then

```text
L = F_x sin α − F_z cos α ,   D = −(F_x cos α + F_z sin α) .                 (4.2)
```

**Authority.** All 16 settings with every flap at 0 or 80° are tried. For an axis `i`

```text
a_i = min over both signs of max_settings (± (M_i − M_i,trim)) / I_ii .      (4.3)
```

It is the acceleration that the flaps can add to the trimmed ship about one axis when the
others are ignored, an upper bound of what an allocator reaches. Pitch is given for both signs.

**The flaps against Mach number**, along the nominal flight, `Σ = 80°`; mass 170.65 t, centre of
mass 22.553 m from the gimbal plane and 0.087 m to windward, inertias (2.21, 52.9, 53.1)e6
kg m². `δ_f` in degrees with L/D behind it; accelerations at 60° in rad/s²; the last two columns
are `δ_f` at 60° with the centre of mass half a metre further aft and forward.

| Mach | q, Pa | δ_f at 60° | at 75° | at 90° | nose up | down | yaw | roll | aft | fwd |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.3 | 5009 | 39.3 (0.82) | 24.8 (0.53) | 10.8 (0.30) | 0.124 | 0.078 | 0.031 | 0.76 | 42.5 | 36.2 |
| 0.5 | 4637 | 37.0 (0.78) | 20.2 (0.43) | 3.6 (0.16) | 0.112 | 0.083 | 0.030 | 0.73 | 40.6 | 33.6 |
| 0.7 | 4860 | 29.2 (0.67) | 12.3 (0.36) | none | 0.093 | 0.122 | 0.032 | 0.81 | 35.1 | 23.4 |
| 0.9 | 5018 | 25.9 (0.64) | 9.6 (0.33) | none | 0.087 | 0.150 | 0.035 | 0.89 | 32.5 | 19.2 |
| 1.1 | 5065 | 25.2 (0.59) | 10.6 (0.29) | none | 0.094 | 0.173 | 0.037 | 1.01 | 31.4 | 18.9 |
| 1.5 | 5460 | 24.6 (0.54) | 13.7 (0.24) | 1.7 (-0.02) | 0.117 | 0.238 | 0.046 | 1.34 | 29.8 | 19.3 |
| 2.5 | 7071 | 27.6 (0.49) | 16.1 (0.21) | 3.7 (-0.05) | 0.155 | 0.277 | 0.047 | 1.65 | 32.6 | 22.5 |
| 4 | 6435 | 24.7 (0.48) | 14.3 (0.20) | 3.2 (-0.05) | 0.109 | 0.264 | 0.034 | 1.43 | 29.4 | 19.7 |
| 8 | 6680 | 19.9 (0.47) | 10.6 (0.20) | 0.1 (-0.05) | 0.074 | 0.289 | 0.028 | 1.40 | 25.0 | 14.1 |
| 20 | 3060 | 20.4 (0.47) | 10.9 (0.20) | 0.1 (-0.05) | 0.033 | 0.131 | 0.011 | 0.63 | 25.6 | 14.5 |
| 26 | 694 | 20.0 (0.45) | 10.5 (0.19) | none | 0.007 | 0.030 | 0.002 | 0.14 | 25.3 | 13.9 |

`cargo run --release -p cosmos_flight --example ship_entry -- --trim 0.5` prints it.

What the tables say:

- At 60° the forward flaps move from 39° at Mach 0.3 to 25° at Mach 1.1 and 20° at Mach 8 and
  above. The trim of the entry settles the neutral of the flaps for hypersonic flight; the
  attitude loop finds the rest.
- **The ship cannot fall flat.** Below sonic speed the suction on the nose raises it, and the
  flaps run out before 90° between Mach 0.7 and 1.1. At Mach 0.3 the ship can be held at 90°, but
  then still has L/D = 0.30. So the fall is a glide with a lift that cannot be switched off,
  section 6.
- Yaw is the weakest axis everywhere: 0.03 to 0.05 rad/s² below Mach 4, less above. At the start
  of the entry (q ≈ 700 Pa) no axis but roll has more than 0.03, and the assumed jets do the work.
- **The centre of mass** moves the forward flaps by 3 to 7° for half a metre. SC gives the same
  as an angle: with the flaps fixed at 20/60 one metre moves the trim to 46° or 80°. The propellant that is used on the way down is burnt after the flaps
  have done their work, so it does not move during the entry; an error of the header tanks'
  place does.

## 5. What the laws know of the air

Navigation gives dynamic pressure and airspeed. The laws multiply the nominal density at all
altitudes by

```text
k = (2q/V²)/ρ_nominal(h) ,   when q ≥ 200 Pa, else 1 .                       (5.1)
```

The wind stays unknown to the prediction. The entry law predicts every 5 s. With 20 s and
the nominal density the 20 flights of one trial (without wind) came to the end of the entry 22 to
48 km from the site; with (5.1), 5 s and other settings of range and load, 34 to 40 km.

## 6. The glide

The lean of EG (6.10), `ε = arctan(L/D) − (90° − α)`, is tabulated against Mach number from
the trims at the least angle flown (60°) and at the greatest at which the forward flaps are
still folded by 15°:

```text
ε = ½ (ε(α_min) + ε(α_max)) ,                                                (6.1)
δ_min = 90° + ε − α_max ,   δ_max = 90° + ε − α_min .                        (6.2)
```

`δ` is the tilt of the force from the wind. The reference tilt, from which the miss of the
glide is counted, is 0.46 rad moved into that range. The miss `M` (EG (6.12)) counts the fall
from here at the reference tilt and the burn that follows. The flown burn ends short of the
predicted one: with the predicted end on the site, the nominal ship comes down about 140 m
before it. The law therefore aims beyond the site, `ê` the horizontal unit vector to it:

```text
M ← M + 140 m · ê .                                                          (6.3)
```

This is a correction measured on the nominal flight, not a derived one. It is
right for that flight only. The response time is 15 s above the speed of sound and 5 s below. Shorter ones above
Mach 1 make the law turn the ship faster than the flaps can.

## 7. Landing

The laws are EG 7 and 8. What this flight adds is their settings, and three facts:

- **Two engines, not one, end the burn.** SpaceX goes from three to two to one. In the model
  one engine turns the ship with 0.21 rad/s² at a gimbal of 15° and saturates. Two are kept;
  the last step of the published sequence is left out.
- **The turn takes 8 s, not 6.** The rate that the attitude loop can hold is
  `ω = a_max/(2 ζ ω_n)`: its error is limited so that it asks for `a_max` at most, and in steady
  turning the damping term balances it. With `a_max = 0.8 rad/s²`, `ζ = 0.8`, `ω_n = 1` the
  limit of 0.5 rad/s is reached; with 0.25 the ship turned at 0.16 rad/s and fell over.
- The aft flaps are folded and the forward ones extended in the burn, a **choice**.

## 8. Method and step

The integration is SF's: Runge-Kutta of order four with commands held over a control period of
20 ms and the mass at mid-step. The scenario refuses a step `h` for which

```text
ω_max h ≥ 2.8 ,                                                              (8.1)
```

`ω_max` (267 rad/s) being the highest frequency of the drained ship; the method is stable on
the imaginary axis up to 2√2. Two steps per period in the air, three on the engines. On the
smooth coast halving the step divides the error by 15.1 (16 expected) from 8 steps per period
on; with 2 the stiffest mode is stable but not resolved. In the first 3 s of the burn halving
the step moves the ship by 0.2 mm and the next halving by 0.5 mm: no order, because gimbals sit
at their rate limit and the slosh model switches, but also no effect on the flight.

**Tricky:** the state has 9 generalized coordinates; use 64 bits. The heat load is a trapezoid
over control periods; the first sample of a flight starts it and it goes on across phases and
pauses.

## 9. Choices of the design

| Value | Meaning, reason |
|---|---|
| α = 60°, Σ = 80° | the flaps stand in the middle of their travel, section 4 |
| bank 0.2 to 2.6 rad, first 0.8 | the law keeps lift for corrections |
| end speed 700 m/s | above it the entry law's point mass is good; below, flat fall begins |
| q 12 kPa, 2.0 g, 1533 K at ε = 0.85 | limits of the entry law. 2 g: payload guide. 1260 °C: tiles of the Shuttle's kind. q and ε ESTIMATES |
| corridor 1 km + 8 m per m/s | three reversals of bank |
| range 7.1e6 m | the middle of what the entry law reaches with these limits |
| final range 31.5 km | where the glide has room on both sides |
| jets as in A2 | ASSUMPTION |
| loop of the flaps: 0.5 rad/s, 0.8, filter 12 rad/s | faster loops ran into the stops. Never compared with anything public |
| entry 0.2 rad/s, 0.1 rad/s²; glide 0.05 rad/s, (0.1, 0.03, 0.03) rad/s² | the authority of section 4 |
| burn: 60 % on 3 engines, 45 % while turning, 60 % on 2 below 30 m/s | what comes down with 14.5 t left |
| least tilt rate, time to go: 0.065 rad/s, 3 s | slower than the loop follows |
| margin 150 m | the burn that is flown is less regular than the predicted one |

All the numbers are fields of `ShipEntryDesign::nominal()`.

## 10. Limits, criteria, dispersions

**Bending.** With NASA/SP-8007-2020/REV 2, (8), (14), (15), the bare skin of a cylinder of
radius `r` and wall `t` buckles at

```text
M = π r² t σ ,  σ = 0.605 γ E t/r ,  γ = 1 − 0.731 (1 − e^{−φ}) ,  φ = √(r/t)/16 .   (10.1)
```

4.5 m, 3.97 mm and 199.5 GPa make 9.63 MN m. Pressure and stringers help and are left out;
the axial load hurts and is left out too.

| Peak | Limit | Source |
|---|---|---|
| dynamic pressure | 12 kPa | ESTIMATE |
| load across, along the axis | 2 g, 3.5 g | payload guide of 2020, figure 5 |
| heat flux | 266 kW/m² | (2.4) at 1533 K |
| bending moment | 9.63 MN m | (10.1) |
| gimbal | 15°, 20°/s | reported; ESTIMATE. The model cannot exceed them |
| slosh while the model holds | R/4 = 1.125 m | PS |

**A landing counts** with a miss ≤ 20 m, ≤ 3 m/s down, ≤ 1 m/s sideways, ≤ 5° of tilt, ≤ 5°/s
and propellant left. ESTIMATES, fixed before the first dispersed flight and not changed since.

**One standard deviation**, all ESTIMATES: density 5 %, thrust 1 %, specific impulse 0.3 %, dry
mass 0.5 %, force of the air 3 %, crossflow drag 10 %, factor on the mean wind 0.5 ± 0.25,
navigation 5 m, 0.05 m/s, 1e-3 rad, 1e-5 rad/s per axis, interface 5 m/s, 0.02°, 30 km along,
20 km across. The wind is NASA's envelope over Kennedy Space Center that is not exceeded half of
the time in the windiest month, from the west (ASSUMPTION: Starbase has no statistics here), with
light turbulence. The nominal flight is `still_air()`: the factor on the wind is 0. Factors stop at three deviations. The draws are Gaussian numbers
of the counter-based generator with (seed, flight, channel 0x5e17), blocks 0 to 5:

| Block | Its four numbers |
|---|---|
| 0 | density, thrust, specific impulse, dry mass |
| 1 | force of the air, crossflow drag, wind, interface speed |
| 2 | navigation position (3), interface angle |
| 3 | navigation velocity (3), interface range |
| 4 | navigation attitude (3), interface cross-range |
| 5 | navigation rate (3) |

## 11. Tests

| Test | Compared with |
|---|---|
| swept cylinder, equivalent sphere, radiating wall | Tauber's formula with his constant; σ T⁴ at 1000 K |
| buckling | (10.1) by hand at r/t = 1024 |
| the interface lies on the orbit | the two-body problem integrated from the apogee |
| a flight begins where the interface says | altitude, speed, angle, range, side, attitude of the built state |
| trim | the moment about the centre of mass written out; 20/60 at 60° above Mach 5 (SC) |
| authority, end of the trim | signs, order, no trim at 100° |
| glide tables | L/D of the trimmed ship in the middle of the range, 3° |
| measured density | a flight with 1.07 of the density |
| refusals; run-away flight; judgement | each names its cause |
| dispersed flight | same seed, same flight; mean and deviation of 2000 draws; wind and turbulence are there |
| pause | same bits in 1 and in 4 calls |
| order of the method in the coast | ratio 12 to 20 |
| *whole flight* | criteria, limits, order of phases; energy, angular momentum, mass, heat load |
| *halved step in the burn* | 5 mm, 1e-4 rad/s |

The two in italics fly the mission and are ignored in the ordinary suite. Budgets of the whole
flight, by the trapezoidal rule over the control periods: the energy per mass
`v²/2 − U(r⃗)` of the unpowered flight changes by the work of the force that an accelerometer
feels to 1.5e-8 of the change, the angular momentum about the axis of the planet by its torque
to 1.1e-8 (J2 has no torque about that axis). The propellant used is the change of mass to
1e-9, and the integral of the flow to 18 kg of 15 t, which is the jump at ignition.

## 12. Results

**Nominal flight**, still air:

| Phase | from, s | altitude | airspeed | Mach | q, Pa | α |
|---|---|---|---|---|---|---|
| coast | 0 | 120.0 km | 7445 m/s | 18.6 | 0.6 | 60° |
| entry | 308.4 | 85.8 km | 7459 | 27.2 | 200 | 60° |
| glide | 1194.2 | 30.3 km | 700 | 2.32 | 4292 | 61° |
| landing | 1386.9 | 857 m | 115.6 | 0.34 | 7533 | 78° |
| ground | 1403.1 | miss 6.2 m, 1.82 m/s down, 0.42 m/s sideways, 4.7°, 1.35°/s | | | | |

It meets every criterion, the tilt by 0.3° only. 15.0 t of propellant are used, 14.6 t are left
that the engines could burn.

| Peak | Value | at, s | Limit |
|---|---|---|---|
| dynamic pressure | 8.72 kPa in the turn; 7.10 in the entry at 42.8 km, Mach 7.2 | 1388.7 | 12 |
| load across, along | 1.95 g, 2.15 g | 1064, 1389 | 2, 3.5 |
| heat flux, wall, heat load | 142 kW/m², 1311 K, 87.8 MJ/m² | 820 | 266, 1533 |
| bending moment | 4.88 MN m at 24.5 m | 1061 | 9.63 |
| gimbal | 15.0°, 20.0°/s: at the stops of the model | 1387 | 15, 20 |
| slosh, model holds | **4.22 m** | 1391 | **1.125: exceeded** |
| slosh, liquid held | 4.66 m, for 1390 of 1403 s | | none |
| sideslip | 12.4° | 511 | none |

The attitude is up to 61° behind the command in the bank reversals, 70° behind in the glide and
122° in the flip, where the law asks for the end of the turn at once.

**Dispersed flights.** 20 of seed 2027: all reach the ground in a finite state, **2 meet the
criteria**. 20 of seed 2026: all reach the ground, **1 meets them**. The design was settled on
the nominal flight with ten flights of seed 2026 in view, before the wind was in them; 2027 was
not flown before that. Misses go from 3 m to 11 km. Of the 40, four hit the ground at more than
14 m/s, three of them at 76 to 90° of tilt, which is a lost ship. The rest come down with at most 8.1 m/s;
the sideways speed is the criterion missed most often. Without wind 4 of 20 meet the criteria
for either seed.

**Why they miss.** Ten flights of seed 2027 were looked at. The ship always moves forward by
about 50 m/s on its belly. Those that land well are 1.3 to 1.6 km before the site at a height of
2.6 km; those that miss by 650 to 1240 m are 0.1 to 0.8 km before it there. They fly over it,
turn round, and light the engines with the nose 110 to 160° away from the site; the turn then
carries them some 600 m further. Most of them were already nearer than the others at 11.6 km. In still air
one flight of the twenty misses by more than 105 m. The likely cause is therefore the wind from
behind (it blows from the west, the ship flies to 73°): neither prediction knows it, and a lift that
cannot be switched off cannot give range back. Three flights miss by 5 to 11 km. Two of them went
above 2 g and ended the entry only 20 and 31 km from the site. This is not solved. Not tried: an entry that ends further out, a wind measured
on the way down and used in (6.3), turns that lose range, a bound on the heading at ignition.

**Against the webcasts** of Flights 3 to 16 (a check, nothing was tuned to it):

| | here | webcasts | likely cause of the difference |
|---|---|---|---|
| speed over ground at entry | 7445 m/s at 120 km | 7405 to 7430 at 80 to 108 km | they came from other orbits |
| peak q in entry | 7.1 kPa, Mach 7.2, 42.8 km | 7.3 to 9.6, Mach 7 to 9, 42 to 45 km | |
| level part | falls slowly, 74 km near 7000 m/s | level at 68 km, 6800 to 6300 m/s | 60° here; a fit to Flight 4 gives 70° and then 55°; other mass |
| angle of attack in the fall | 57 to 90°, 78° at ignition | about 90° | the shape has too much suction on the nose, or the real flaps trim it |
| speed at the flip | 115 m/s at 0.86 km | 87 to 101 at ≤ 1 km | crossflow drag of the strips is low (0.33 at this speed; data give 0.50 to 0.76), and the glide |
| burn | 16.1 s, three engines then two | 18 to 20 s, 3, 2, 1 | the last engine set is left out |

**What the omissions mean.** *No ground contact:* legs or arms and their forces are not judged. *Jets
burn nothing:* 19.5 MN m s of impulse go uncounted. With an arm of 20 m and 60 s of
specific impulse (ESTIMATES) that is 1.7 t. *Slosh:* the residuals of the main tanks lie against the
windward wall for the whole fall, outside the slosh model, and a chosen spring holds them. In the
flip the model is switched on with the liquid 4 m off the axis, far outside its range: the forces of
the liquid in the flip and the gimbal activity that answers them are not to be trusted. A model of
14 t of liquid that moves in large waves is missing. *Header tanks* have no slosh at all.
*Bending moment:* up to 3 % is left over at the tail with much liquid (SF).

