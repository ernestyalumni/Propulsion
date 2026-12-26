# Super Heavy after staging: the flip, and the landing at the catch arms

Rust `cosmos_flight::scenarios::booster_return`, C++ (not written yet)
`Cosmos/Source/Flight/Scenarios/BoosterReturn.h`. Frames, units and signs are those of
`Cosmos/VEHICLE_LIBRARY.md`. The module adds no physics: it is two starting states, a sequence of
`fly_phase` calls with their laws and end conditions, and numbers that judge the result.

**Two separate segments; the flight between them is not modelled.** The first begins at staging and
ends at rest in a new attitude. The second begins 4 km above the pad, moving straight down, and ends
at the height of the catch arms. No function predicts where an unpowered vehicle comes down or steers
to move that point; the fall only holds the angle of attack at zero.

Notes used here: SD = `SixDegreeOfFreedomFlight.md`, AG = `AscentGuidance.md`,
EL = `EntryAndLandingGuidance.md`, SC = `StarshipConfiguration.md`, PS = `PropellantSlosh.md`.

## 0. What each source contributes

| Source | What this module takes from it |
|---|---|
| **Wie**, section 7.3, (7.73), (7.100) | rotation about the eigenaxis with rate and torque limited, and feedback on the quaternion error. Wie lets a saturated feedback make the three phases; here the turn is commanded in time (AG section 10) and the feedback follows it |
| **Wie**, section 9.1.3, (9.1)–(9.4) | one slosh pendulum under thrust: the liquid moves when the gimbal does. Wie treats small motion about steady thrust; the flip turns by 147° |
| **Sutton**, section 4.2 | the forces on a vehicle in air. The book has no powered landing |
| **Zipfel**, section 10.3.1, (10.126), (10.127) | repeated flights with random starts, and what their number says. Twenty flights show faults; they do not measure a probability |
| **Humble**, ch. 2 | has no booster landing |

No book here treats a landing burn; its law is derived in EL sections 7 and 8.

## 1. Symbols

| Symbol | Unit | Meaning |
|---|---|---|
| O, c | | origin of the body frame (gimbal plane); centre of mass |
| m, J | kg, kg m² | mass; moment of inertia about c, across the axis |
| l | m | station of c, the arm of the gimballed thrust |
| F, δ | N, rad | thrust; gimbal deflection, at most δ_max on each axis |
| μ_c | 1/s² | control effectiveness, `F l / J` per rad |
| θ_f, W, A | rad, rad/s, rad/s² | commanded turn, its greatest rate and acceleration |
| ω_n, ζ | rad/s | natural frequency and damping ratio of the attitude loop |
| T, T_s | s | time to go; the time in the horizontal gains |
| q, α | Pa, rad | dynamic pressure; angle between body axis and air |

## 2. A starting state

Given: an origin on the ellipsoid (geodetic latitude, longitude, altitude), a position p and a
velocity v of the **centre of mass** in east, north, up there (v relative to the ground), an attitude
quaternion, the tank masses, and a draw (section 5). The rows of E are east, north, up in planet-fixed
axes, which coincide with the inertial ones at t = 0. With primes for the drawn deviations,

```text
r_c = r(origin) + Eᵀ(p + p′),      V_c = Eᵀ(v + v′) + Ω × r_c                  (2.1)
q = normalized( q_0 ⊗ (1, θ′/2) ),   ω = ω′                                    (2.2)
m_k = min( m_k,least + f_p (m_k − m_k,least), m_k,greatest )                   (2.3)
```

`ω′` is the rate relative to inertial axes. The state of the simulation is that of O. With all
velocities of the coordinates zero, `center_of_mass` of the same state gives `(r_c*, V_c*)` for a
state whose O sits at `(r_c, V_c)`; then

```text
r_O = r_c − (r_c* − r_c),     V_O = V_c − (V_c* − V_c) .                       (2.4)
```

This is exact, because both offsets depend on q, ω and η only. Slosh coordinates take the drawn
displacements, tank by tank in the order of the vehicle, y then z, at most four.

## 3. The flip

### 3.1 The turn

The nose begins along the velocity over the ground: elevation γ above the horizon, azimuth χ from
north. Body z points as far down as the nose allows, so a turn about +y lifts the nose. After

```text
θ_f = π − γ                                                                    (3.1)
```

the nose is level with the horizon *of the start* and points against the ground track. The target is
fixed in inertial axes. The vertical where the vehicle has arrived is turned by the distance flown
over the radius and by the rotation of the planet, `s/(R + h) + Ω t cos φ sin χ` = 0.0085 rad, and the
nose is that much below its horizon at the end.

The command is `EigenaxisSlew::about` (AG (10.1), (10.2)): with θ_f ≥ W²/A it lasts
`θ_f/W + W/A`. The law gives the attitude, rate and acceleration of the slew and a constant throttle on
the first `engine_count` engines, all of which must turn. Phase 1 ends at the first control period with
`t ≥ θ_f/W + W/A`, phase 2 a settling time later. The settling time is `4/(ζω_n)`, in which `e^(−ζω_n t)`
falls to 2 percent.

### 3.2 How much of the gimbals the turn may plan to use

A deflection δ of the engines turns the rigid vehicle with `ω′ = μ_c δ`, `μ_c = F l/J`. The turn plans a
share k of the range:

```text
A = k μ_c δ_max ,      J = J_O − m l² .                                         (3.2)
```

At the start of the flip m = 686 t, l = 15.53 m, J = 2.856·10⁸ kg m², F = 7.758 MN (three engines in
vacuum), so μ_c = 0.422 s⁻². With δ_max = 15° and k = 0.15, A = 0.01657 rad/s², and with W = 0.2 rad/s
the command lasts 12.83 + 12.07 = 24.90 s.

The rest of the range is for what the rigid body does not know: the liquid, which first lags and then
pushes back, the air, and errors. k was chosen after a first flight with k = 0.25 took the liquid to
0.81 m, against the limit (3.3) of 0.83 m.

### 3.3 The liquid

The linear slosh model holds up to a surface slope of 1/4 (PS section 13). A slosh mass at rest under
the axial acceleration a and the lateral one b sits at `b/(aΛ)`, Λ = κ/m₁ the spring per acceleration, so

```text
|η_s| ≤ 1/(4 max Λ)                                                            (3.3)
```

is the range of the model; it is 0.831 m for the tanks of the flip.

## 4. The fall and the burn

### 4.1 Laws and end conditions

*Fall.* Engines off, fins on. The commanded nose is opposite to the air-relative velocity, the roll as at
the start. It ends when `landing_ignition` (EL (7.4)) says that a burn begun now, predicted with
`predict_landing_burn`, ends no higher than the ignition margin above the site.

*Burn.* `landing_guidance` with a new memory (EL section 8). The first set of engines (13), then the
second (3), throttles as commanded; fins stay on. It ends at the first control period in which

- the law has cut the engines off, or
- the centre of mass is not above the site, or
- the second engines burn and the vehicle no longer descends.

The third is the catch. The law aims to arrive at height zero with the arrival speed; a small error in the
thrust stops the vehicle some centimetres above, still braking (13.4 m/s² of thrust in the nominal flight
against 9.8 of weight), and it would rise again. At rest there is what the arms wait for. What they do is
not modelled.

### 4.2 Drag areas

The law needs a drag coefficient times area. It is read from the aerodynamic model of the vehicle, at
300 m/s in the air of 1500 m: tail first with engines off 92.0 m², tail first with thirteen engines at the
reference throttle 33.9 m² (the jets fill the base), across the axis 972 m². For the second the thrust
and exit area of the whole set go into every engine section; the booster has one.

### 4.3 The horizontal loop

The landing law asks for the horizontal acceleration `P_h = 12x/T_s² − 6u/T_s`, x to the site, u the
velocity (EL (8.20a)). The thrust turns with the body, and the body follows with
`G(s) = ω_n²/(s² + 2ζω_n s + ω_n²)`. So the loop gain is

```text
L(s) = (6 s/T_s + 12/T_s²)/s² · G(s) .                                          (4.1)
```

Without G: `|L| = 1` at `y = ωT_s` with `y⁴ = 36y² + 144`, y = 6.30, and the phase margin is
`atan(y/2)` = 72°. G takes `atan(2ζr/(1 − r²))`, r = ω/ω_n, and lowers the gain a little. The choice is

```text
T_s = 6/(0.345 ω_n) = 21.7 s   for ω_n = 0.8 rad/s .                            (4.2)
```

Evaluated numerically (NumPy, `L` on 400 000 frequencies): crossover at y = 6.08, r = 0.350, phase margin
39.5°, gain margin 11.2 dB with the low-pass filter of the attitude loop. A shorter T_s, tried first at 2
and 10 s, made tilt and position oscillate against each other in flight.

**The price.** The burn lasts 21 s, about one T_s. By EL (8.21) an offset decays with `e^(−3t/T_s)`, to 5
percent at the end, and the speed belonging to it is still there. This one number explains the misses of
section 8.

### 4.4 The attitude gains of the landing

The design for the booster alone has ω_n = 0.6 rad/s. The horizontal loop wants a faster one. With
`starship::linear_stability` (SC section 10: slosh, bending, gimbal, filter, delay of one and a half
periods), ζ = 0.8 and the same low-pass at 12 rad/s:

| | flip, 3 at 1 | 13 at 0.5 | 13 at 1 | 3 at 0.75 | 3 at 0.6, end |
|---|---|---|---|---|---|
| ω_n = 0.6: phase, gain up | 42.8°, 14.2 dB | 56.1°, 15.6 | 53.2°, 15.2 | 57.4°, 16.4 | 56.9°, 16.6 |
| ω_n = 0.8: phase, gain up | 36.2°, 11.5 dB | 41.0°, 13.0 | 41.4°, 12.6 | 48.9°, 13.8 | 51.4°, 13.9 |

So 0.8 rad/s for the landing and 0.6 for the flip: both keep 40° and 6 dB, where NASA SP-8036 begins
(SC section 10).

### 4.5 When the segment has succeeded

Flip: flown to the end, attitude within 0.0175 rad and rate within 0.0087 rad/s of the target at the end
of the settling time.

Landing: flown to the end with status `Ended`, engines not cut off above the site, no tank dry, and at the
end, from the true state and not from navigation: horizontal miss ≤ 3 m, vertical speed ≤ 1.5 m/s either
way, sideways speed ≤ 0.5 m/s, tilt ≤ 0.035 rad, rate ≤ 0.0175 rad/s, height ≤ 3 m. All are ESTIMATES set
before the dispersed flights; nothing about the arms is public. Any other status of `fly_phase` is a
failure.

## 5. Dispersions

Number k of a copy is element `k mod 4` of `standard_normals(step 0, block k/4)` of
`RandomStream { seed, trajectory, channel 0x0B00 }`, cut off at ±3. Turbulence, if any, draws from channel
0x0B01. The landing uses trajectory + 2²⁰, so the segments of one copy do not share numbers.

| k | what | flip, 1σ | landing, 1σ |
|---|---|---|---|
| 0–2 | position east, north, up, m | 0, 0, 1000 | 5, 5, 50 |
| 3–5 | velocity east, north, up, m/s | 20, 20, 20 | 0.5, 0.5, 10 |
| 6–8 | attitude about each body axis, rad | 0.035 | 0.0175 |
| 9–11 | angular velocity, rad/s | 0.0087 | 0.0087 |
| 12–15 | slosh coordinates, m | 0.1 | 0.05 |
| 16 | factor on density | 0.1 | 0.03 |
| 17 | factor on the wind | 0 | 0 |
| 18 | factor on thrust | 0.02 | 0.01 |
| 19 | factor on specific impulse | 0.005 | 0.003 |
| 20 | factor on dry mass | 0.03 | 0.01 |
| 21 | factor on aerodynamic force | 0.1 | 0.1 |
| 22 | factor on crossflow drag | 0.2 | 0.2 |
| 23 | factor on usable propellant | 0.05 | 0.02 |

Every deviation is an ESTIMATE. The seed is 20261226, a date.

## 6. Pausing

`FlipFlight` and `LandingFlight` are plain data: phase, state, dispersions, memory of the law, summary.
`fly_flip` and `fly_landing` take the greatest number of control periods of one call and return `Paused`
when it is used up; the loop over phases hands the rest of the number to the next phase. A flight cut
into pieces gives the same bits. This is what lets a GPU fly many copies in short kernels.

## 7. Budgets that a flight must close

The contents of the vehicle have the momentum `P = mV + p`, with `V = V_O + ω × c` and p the momentum of
the liquid that streams through it. Mass conservation gives p from what enters and leaves: with s = mc the
first moment and exits at x_e,

```text
p = ṡ + Σ ṁ_e x_e ,        ṡ = Σ_k (−ṁ_k) ∂s/∂m_k .                            (7.1)
```

The exhaust leaves with the velocity `V_O + ω × x_e` of the exit besides the one that the thrust counts, so

```text
d(mV + p)/dt = F + mg − Σ ṁ_e (V_O + ω × x_e) ,     dm/dt = −Σ ṁ_e .          (7.2)
```

With p slowly varying in body axes, `dp/dt = ω × p`, and in inertial components

```text
dV/dt = R[ f − ω × (p + Σ ṁ_e (x_e − c))/m ] + g ,                             (7.3)
```

f the recorded specific force (thrust and air). Energy per mass of the centre of mass:

```text
½V²(end) − ½V²(start) = ∫ V · (dV/dt) dt .                                     (7.4)
```

For the angular momentum H about c, with slosh and bending in it, and no air,

```text
dH/dt = R[ Σ (x_g − c) × F_e − Σ ṁ_e (x_e − c) × (ω × (x_e − c)) ] ,           (7.5)
```

x_g the gimbal points, moved and turned by the bent structure. The flip in vacuum closes (7.5) to 0.2
percent of the greatest H (5.6·10⁷ kg m²/s); without the last sum, the jet damping, it misses by more than
1 percent. (7.3) closes to 2·10⁻⁵ of the change of velocity in the flip and 2·10⁻⁴ in the landing.

## 8. The nominal flights, and what is public

| Flip | | Landing | |
|---|---|---|---|
| duration | 33.24 s | ignition | 4.62 s, 2304 m, 354.2 m/s, Mach 1.07, 431 t |
| attitude error, rate at the end | 0.032°, 0.004°/s | 13 to 3 engines | 15.72 s, 187 m, 40.9 m/s, 378.8 t |
| greatest gimbal angle | 3.62° of 15° | end | 25.84 s, 0.06 m above, rising with 0.03 m/s |
| greatest gimbal rate | 20°/s, the limit | miss; sideways speed | 0.90 m; 0.32 m/s |
| slosh, greatest; at the end | 0.544 m; 0.054 m | tilt, rate | 0.34°, 0.03°/s |
| forward end bends by | 4.0 mm | propellant used; usable left | 68.7 t; 6.3 t |
| dynamic pressure | 635 Pa | dynamic pressure | 60.9 kPa |
| bending moment | 2.79 MN m, 17.2 m | bending moment | 4.0 MN m, 47.0 m |
| axial, lateral specific force | 12.7, 0.91 m/s² | axial, lateral | 43.4, 0.30 m/s² |
| propellant; change of velocity | 75.1 t; 229 m/s | gimbal; fins; slosh | 0.29°; 1.9°; 0.27 m |

*The gimbal rate* has no margin: the commanded acceleration jumps where a ramp begins or ends, so the
actuator runs at its limit for a moment. A command with bounded jerk would avoid it.

*Why the nominal landing misses at all.* The three grid fins stand at 0, 90 and 270°. Their drag is
not symmetric, so the fall trims with two fins at 1.8° and a small tilt, and drifts to 1 m/s by the time
the engines answer. A flight without the rotation of the planet ends within 4 cm and 0.01 m/s of the
nominal one, so that is not the cause.

**Dispersed flights, seed 20261226.** 20 of 20 flips succeed: greatest gimbal angle 7.2°, slosh 0.76 m,
error 0.037°. 18 of 20 landings succeed. Copies 11 and 17 fail, by the sideways speed alone: 0.525 and
0.516 m/s against 0.5. Both start 10.4 and 9.3 m north of the site. Without their offset in position they
end with 0.37 m/s and succeed; without the planet's rotation or the drawn velocity they still fail. It is
the slow horizontal loop of section 4.3. The remedy is a faster attitude loop or an earlier burn, not a
wider tolerance; it is left open.

**What this landing cannot do.**

- *A fast start.* From 600 m/s at 6 km, the burn planned at half thrust begins at once and runs dry. Planned
  at nine tenths it stops at the arms with 3.6 t left and misses only the sideways tolerance (0.508 m/s).
- *Wind.* In the median wind of Kennedy Space Center from the west the vehicle arrives upright and at rest
  but 10 to 20 m from the arms: the law has no term for a steady force and no integral.

**Against public flight data** (a check, not a target; readings by third parties from the webcasts):

| | here | flown | likely cause |
|---|---|---|---|
| landing burn begins | 354 m/s at 2.3 km | 333 to 385 m/s at 1 to 2 km (Flights 4 to 6) | altitude read in whole km; a burn at half thrust begins higher |
| burn on 13 engines | 11.1 s | 12 s (Flight 15) | |
| whole burn | 21.2 s | 25 to 26 s planned (V3) | the real vehicle hovers and moves to the arms; here it stops as it arrives |
| landing thrust | about 16.5 MN (18.5 with the drag) | 15.6 MN, highest total in an FAA noise model of the V3 landing | the reference throttle of 0.5 is a choice; the least of thirteen is 0.43 |
| dynamic pressure of the descent | 60.9 kPa | 103 to 196 kPa at 9 to 11 km | the segment begins below that |
| flip | 33 s, three engines | the next burn begins 1 to 6 s after staging | the real booster lights more engines and turns while they burn; how fast it turns is not published |

## 9. Constants of the worked example

`super_heavy_return` makes the configuration from the vehicle and these. "Webcast" is WEBCAST-FR below.

| Name | Value | Source |
|---|---|---|
| pad | 25.9967° N, 97.1581° W | reported, Wikipedia map data, 20 m |
| height of the centre of mass at the catch | 60 m above the ellipsoid | ESTIMATE: nozzles 33 m up |
| staging: altitude, speed | 56.3 km; 5817 km/h over the ground | ESTIMATE from 54.6 km at cut-off, 1 km; webcast, Flight 16 |
| flight-path angle, azimuth | 33°, 97° | ESTIMATE from the climb in the webcast, 3°; assumed by its author |
| propellant at staging | 280.3 t O₂, 85.7 t CH₄, of it 1 t above the dome | SC, `return_propellant` |
| usable propellant for the landing | 75 t at the mixture ratio of the engine, over the residuals 22 and 14 t | ESTIMATE, 60 to 75 t from the rocket equation |
| flip: engines, throttle, share k, rate W | 3, 1, 0.15, 0.2 rad/s | choices |
| start of the fall | 4000 m, 380 m/s down | ESTIMATE between two webcast readings |
| landing engines | 13, then 3 | official, SpaceX flight pages |
| switch speed; throttles; arrival speed | 40 m/s; 0.5, 0.75; 0.5 m/s | choices, EL section 8.11 |
| ignition margin | 80 m | fall in one period and one lag of the engines, 66 m, rounded up |
| tilt: greatest, on arrival, rate | 0.35, 0.03 rad, 0.1 rad/s | choices |
| least time to go; alignment angle | 2 s; 0.5 rad | choices |
| control period, steps in it | 0.02 s, 1 | section 10 |
| limits of the attitude loop | 1 rad/s, 1 rad/s² | choices, never reached |
| longest landing | 120 s | choice |

Limits against which the tests hold the peaks: dynamic pressure 196.4 kPa (webcast, Flight 12, computed);
6 g and 2 g (payload guide of 2020, for a payload: an ESTIMATE for the booster); gimbal 15° and 20°/s and
fins 45° (ESTIMATES of SC); bending moment `(pπR² − N)R/2`, where the wall of a tank at p = 6 bar loses its
tension under an axial force N (ESTIMATE); heat flux σT⁴ at 1200 K. The heat flux recorded is the cold-wall
value of EL (4.2) at a sphere of the hull's radius, an upper bound for a flat base: 7.7 kW/m² in the flip.

## 10. Numerical method

`fly_phase` integrates with the classical Runge–Kutta method. Its stability asks for `h ω < 2.8`; the
highest mode is 63.6 rad/s at the flip, 76.3 at the start of the landing and 88.2 with drained tanks, so
h = 0.02 s gives at most 1.76. The mass frozen at mid-step leaves an error of second order (SD (7.6)).

Halving the step (centre of mass, m, m/s, rad): in the flip and in the fall the differences drop by 3 or
more each time. Ignition is a corner in the thrust; after it the differences of 1 to 2 and 2 to 4 steps per
period are of one size, 0.2 to 0.8 mm, and only from 4 to 8 do they drop, by more than ten in position. So
one step per period is accurate to a millimetre here and its error estimate is not. The origin O shakes with
the stiffest modes and shows larger differences than the centre of mass.

Use 64-bit numbers. Cost in release on one core of the M5: 0.5 s for the flip, 0.15 s for the landing.

## 11. Tests

1. Flip: at rest within a tenth of the tolerances, at the time (AG (10.2)) plus settling; nose against the
   track and below the horizon by the angle of section 3.1.
2. Slosh inside (3.3), never held, less than a fifth of its peak at the end.
3. Landing: margins to every tolerance; ignition and switch where section 8 says.
4. The fall against an independent integration: SciPy 1.18.1 DOP853, one dimension, the 1976 standard
   atmosphere in closed form, normal gravity of 1980, the drag area as a table over Mach: 2363.94 m after
   4.6199 s at 354.217 m/s. The simulation: 354.2 m/s at 4.62 s.
5. Peaks inside the limits of section 9.
6. Propellant used = tanks before − after = ∫ flow dt.
7. (7.3), (7.4), (7.5).
8. A paused flight has the same bits; a finished one does not change.
9. The order of section 10.
10. Twenty copies of each segment, with the failures by number.
11. The fast start and the wind of section 8.
12. The draw repeats, is bounded, and the start is that of the centre of mass, turned by the drawn angle.
    The heat flux is that of the closed form with the density of the standard atmosphere.
13. Every constructor check refuses.
14. The landing gains keep 40° and a factor of four along the recorded burn.

## 12. Not modelled

- The flight between the segments, separation and its impulse, the ship's plume on the booster.
- The arms: contact, their motion, and what they tolerate.
- A steady wind in the horizontal law, wind in the campaign, turbulence (the interface has it; not flown).
- Propellant that the turn leaves off the outlets: the feed takes what the tank holds.
- Slosh beyond (3.3). None of the twenty flips passes it; the largest comes to 0.76 of 0.83 m.
- Header or landing tank of the booster: its volume is not public.
- Integral action: a torque that stays leaves an attitude error, 0.03° at the end of the flip.

## 13. Interface

```text
BoosterReturn::new(&vehicle, environment, configuration) -> Result<Self, BoosterReturnError>
  .start_flip(Option<trajectory>) -> FlipFlight          None: the nominal copy
  .fly_flip(&mut flight, &mut recorder, maximum_periods) -> PhaseStatus
  .flip_result(&flight) -> FlipResult
  .start_landing / .fly_landing / .landing_result        the same for the second segment
super_heavy_return(vehicle, return_propellant, residual_masses, mixture_ratio, hull_radius,
                   reference_air, flip_control, landing_control) -> Result<configuration>
tail_first_drag_area(vehicle, air, speed, thrust, exit_area), broadside_drag_area(vehicle, air, speed)
```

The attitude at the start of the landing has the nose against the velocity over the ground and body z
towards north. The settings of all phases: feed `Landing`, no jets, neutral fins at zero, aerodynamic
torque compensated; engines and fins on or off as sections 3 and 4 say.

Values that the simulation's summary does not keep are taken once per control period from what the law
sees: per-axis gimbal angle and rate, slosh, deflection of the forward end, fins, attitude error, rate, q α,
heat flux.

## 14. Doubts and errors found

- The azimuth of 97° is an assumption of the author of the readings, and does not fit the inclination of
  every flight.
- The landing law had one time for both its horizontal and vertical gains. It has two now (EL section 8.8).

## References on the web (accessed 2026-12-25)

- WEBCAST-FR: Flight Replay, telemetry read from the webcasts, Flights 11 to 16, E. Hill,
  https://github.com/egnaro9/flight-replay
- WEBCAST-SB: Starship Telemetry Extractor, Flights 4 to 6, https://github.com/SofieBrink/StarshipTelemetryExtractor
- SpaceX flight pages, https://www.spacex.com/launches/starship-flight-15 and `-16`
- FAA, Final EIS LC-39A, Appendix C.1, 2026,
  https://www.faa.gov/space/stakeholder_engagement/spacex_starship_ksc/SpaceX-SSH-LC-39A-Final-EIS-Volume-II-AppC1-Noise-Report-Part1.pdf
- Wikipedia, SpaceX Starbase, https://en.wikipedia.org/wiki/SpaceX_Starbase
