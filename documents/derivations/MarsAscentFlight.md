# The ship alone from Mars into orbit, and what is left for the way home

Rust `cosmos_flight::scenarios::mars_ascent`, C++ `Cosmos/Source/Flight/Scenarios/MarsAscent.h`
(not written yet). Frames, units and signs are those of `Cosmos/VEHICLE_LIBRARY.md`.

A scenario adds no physics. It is a starting state, three calls of `fly_phase`, their laws
and end conditions, and sums that show what the flight did. This note derives those four.
What it rests on, with the short names used below:

| Name | Note | What is taken from it |
|---|---|---|
| SF | `SixDegreeOfFreedomFlight.md` | the flight of one flexible vehicle, `fly_phase` |
| AG | `AscentGuidance.md` | gravity turn, linear tangent insertion, launch azimuth, throttle limits |
| SC | `StarshipConfiguration.md` | masses, engines, tanks, structure, gains of the ship |
| MA | `MarsAtmosphere.md` | air, design wind, level ellipsoid of Mars |
| EA | `EarthAscentFlight.md` | `scenarios::mission`: state on the ground, orbit elements, statistics |

## 0. What the books contribute, and where they differ

- **Humble sec. 2.6.2** splits the ideal velocity of an ascent into the speed reached and the
  losses by gravity, drag and steering, (2.53) to (2.55). He assumes a planet that does not
  turn. Section 8 does the same in the frame that turns, where gravity is less the
  centrifugal acceleration and the Coriolis force does no work.
- **Sutton ch. 4** has the same balance along and across the path, (4-15) and (4-16), and the
  rocket equation (4-6). His form keeps gravity constant.
- **Wie sec. 4.3** gives the interplanetary transfer by patched conics: the excess speed at
  the inner planet (4.59) and at the outer (4.69), and the injection from a circular orbit
  (4.64). Section 10 starts from the periapsis of an ellipse instead.
- **Zipfel sec. 10.3** gives mean and deviation of an ensemble, (10.126), (10.127), used by
  `scenarios::mission`.

None of them disagrees with another here; they differ in what they leave out.

## 1. System, assumptions, symbols

The ship of SC with a payload m_p, main tanks full, three sea-level engines that turn and
three vacuum engines that do not. N = 9 coordinates: two bending modes in two planes (0 to
3), one axial (4), slosh of oxygen (5, 6) and methane (7, 8).

- **A1.** The ground holds the ship until its thrust exceeds its weight, and lets go at once.
  Nothing on the ground is modelled: no plume on the soil, no legs, no umbilicals.
- **A2.** The ship stands upright and unstrained by anything but its weight when released.
- **A3.** Both planets move on circles in one plane, at their semi-major axes. No date is
  chosen, so neither the direction of the asymptote nor the time to wait in orbit is known.
- **A4.** The injection is one impulse at the periapsis. Its gravity loss and the steering are
  left out.
- **A5.** The header tanks stay full: they are for the landing on the Earth.
- **A6.** Air: the reference atmosphere of MA. Wind: the mean of the InSight design set. No
  turbulence, because none is published for Mars.
- **A7.** No engine fails and nothing is off in the nominal flight.

| Symbol | Meaning | Unit |
|---|---|---|
| t | time since the engines were started; the planet frame equals the inertial frame at 0 | s |
| P, P_c; τ | chamber pressure, commanded; lag of the throttle | Pa; s |
| F, ṁ, m | thrust, flow, mass | N, kg/s, kg |
| r, v | centre of mass, inertial | m, m/s |
| Ω; v_g = v − Ω × r | spin of the planet; velocity relative to the ground | rad/s; m/s |
| μ, R_e, U | gravitational parameter, equatorial radius, potential (positive) | m³/s², m, m²/s² |
| r_p, r_a | radii of the target orbit | m |
| η, D, K | generalized coordinates, their damping and stiffness | SF |
| c; v_∞ | exhaust velocity in vacuum; excess speed | m/s |

## 2. Sequence

| Phase | Law | Ends when |
|---|---|---|
| pad | closed form, section 3 | thrust = weight |
| Ascent | `atmospheric_ascent`: vertical rise, pitch-over, gravity turn | altitude over the site ≥ hand-over |
| Insertion | `orbit_insertion`: linear tangent | control period nearest to the cut-off time less the lead (6.3) |
| Tail-off | throttle 0, attitude held, engines out of the attitude loop | every chamber pressure is 0 |

Each phase also ends when the ship is below the ground of its site, no engine can run, or
the latest time has come. A state or command that is not finite, or a singular mass matrix,
ends the flight as `Simulation(status)`: a failed flight.

## 3. The pad

### 3.1 Thrust and propellant during the hold

All engines get full throttle at t = 0. SF (5.1) with a constant command gives

    P(t) = P_c (1 − e^{−t/τ}).                                                 (3.1)

The flow of a choked throat goes with P, so the propellant used is

    ∫₀ᵗ ṁ dt = ṁ_c [t − τ(1 − e^{−t/τ})],   ṁ_c = f_F P_c A_t/(c* f_I),        (3.2)

f_F and f_I the factors on thrust and specific impulse of a dispersed flight. It leaves the
main tanks in the mixture ratio of each engine.

### 3.2 The release

With ĝ the gravity at the centre of mass less Ω × (Ω × r), and û the vertical,

    F(t) − m(t) |ĝ·û| = 0.                                                     (3.3)

F grows and m falls, so there is one root or none. It is found by 64 halvings of [0, 40τ],
which reach the rounding. No root: `ThrustBelowWeight`. A nozzle below its separation
pressure gives less thrust; the engine model has that, and here it ends early in the hold.
For 50 t of payload: 0.1083 s, 6.62 MN, 1,775.9 t, 3.7256 m/s².

### 3.3 The state at the release

Position and velocity: `scenarios::mission::ground_state`, nose up, heat shield (body z)
downrange, turning with the planet; the longitude of the site is taken at time t.

*Trim.* The payload and the heat shield put the centre of mass off the axis. The gimbal
angles are those that `ThrustVectorControl` allocates for zero torque about it. With the
engines straight the ship would start to turn.

*Shape.* The thrust squeezes the ship. A ship that starts unstrained rings: the axial mode
(61 rad/s) swings to twice its static value, which the first version of this scenario did.
Let a(η) be the generalized accelerations of the coordinates E that have a structural
spring, with the loads of the release and everything at rest. The static shape solves

    a_E(η_E) = 0,  by Newton:  [∂a_E/∂η_E] δ = −a_E.                           (3.5)

a is linear in η but for terms of second order, so two passes do, with one-sided
differences: 1 in the first, 10⁻⁴ of the largest coordinate in the second. Elimination with
row exchanges solves the system. The slosh coordinates have no such spring and start at 0.

## 4. The orbit

The target is the periapsis of the ellipse with radii r_p = R_e + 100 km and
r_a = R_e + 250 km. NASA's ascent vehicle of 2016 flies its powered ascent into the same
orbit [MAV]. AG (9.1) gives the speed there, 3,536.56 m/s, level flight.

**Due east.** The plane through the site with the normal

    n = r̂ × ê_east,   inclination = geocentric latitude of the site,           (4.1)

is the one that takes the most from the turning planet. The geocentric latitude at 39.8°
geodetic is 39.504°. An inclined plane comes from `launch_azimuths`, AG section 3; there are
none below the latitude.

## 5. The shape of the ascent

Four inputs: speed at which the pitch-over begins (30 m/s), kick angle (30° from the
vertical), greatest turning rate (2°/s), altitude over the site at which the insertion takes
over (8 km). Mars allows what the Earth does not: the dynamic pressure stays below 1 kPa, 2 %
of what the ship has flown through, so the ship may turn early and far. They were chosen
from a sweep of kick angles 10 to 60°, hand-over at 3 to 20 km and pitch-over at 15 to 60
m/s. A kick of 10° costs 25 to 45 m/s more of gravity loss and leaves the insertion a first
turn of 24° that takes the gimbals to 15°. The optimum is flat: no attempt was made to find
it to the last metre per second.

## 6. The end of the burn

### 6.1 How often guidance solves

A solution of the insertion costs far more than a control period. It is renewed every 25
periods (0.5 s), at once when an engine is lost, and every period once the steering is
frozen. Between solutions the stored steering `û(t)` and its rate are read at the time now,
AG (8.2), and the throttle holds the acceleration limit with the mass now.

### 6.2 The freeze time

AG proposes 10 s, for a vehicle that follows its command at once. The ship does not: its
attitude loop has 0.3 rad/s because of the two slosh waves (SC 10.4), a lag of about
2ζ/ω_n = 4.7 s. With 10 s, a thrust that is 3 % high made the solution turn the command
faster and faster in the last 20 s (1.9°/s, near the limit), and the ship fell behind by 5°.
Of 20 flights of seed 2026 seven missed the orbit: six the flight-path angle, by 0.105 to
0.161° against the 0.1° allowed, one the plane, by 0.1015°.
Position can then not be corrected in the time the loop needs, so the steering must freeze
earlier. **20 s**, four lags, is the choice. The same 20 flights then all arrive, and so do 20
of a seed that had no part in the choice, section 11.

### 6.3 The lead of the cut-off

After the command the pressure falls as e^{−t/τ}, so the thrust left has the impulse

    ∫₀^∞ Σ F_i e^{−t/τ_i} dt = Σ F_i τ_i = F t_ℓ,   t_ℓ = Σ F_i τ_i/Σ F_i.      (6.3)

F is taken in vacuum, where it is proportional to P. The burn of guidance ends at once at
t_c, so the command goes t_ℓ = 0.2 s earlier. It comes at the control period nearest to that;
the error is at most half a period of thrust, a Δ/2 = 0.28 m/s at 28 m/s². The simulation sets
a pressure to zero below 10⁻³ of its design value. What that drops is 0.0002 s of thrust.

## 7. Propellant

    m_loaded − m(t) = ∫₀ᵗ ṁ dt',                                               (7.1)

the hold on the pad included. Nothing else leaves the ship.

## 8. Where the velocity goes

In the frame of the ground, v̇_g = f + g − Ω × (Ω × r) − 2Ω × v_g, f = (F + A)/m with the
force A of the air. Multiply by the unit vector ŝ along v_g; the Coriolis term is
perpendicular to it:

    d|v_g|/dt = F·ŝ/m + A·ŝ/m + ĝ·ŝ.                                           (8.1)

With F·ŝ = |F| − (|F| − F·ŝ) and the integral over the flight:

    |v_g| = ∫|F|/m dt − ∫(|F| − F·ŝ)/m dt − ∫(−A·ŝ)/m dt − ∫(−ĝ·ŝ) dt          (8.2)
            thrust      steering loss       drag loss       gravity loss

This is Humble's (2.54). At rest ŝ is taken along the axis. The integrals are trapezoids over
the control periods, on the host and on the device.

## 9. Two invariants

### 9.1 Energy

`d(v²/2)/dt = v·(f + g)` and `dU/dt = v·g` for a field that is symmetric about the axis and does
not depend on the longitude, so

    v²/2 − U |₀ᵗ = ∫ v·f dt.                                                   (9.1)

### 9.2 Angular momentum about the axis of the planet

The same symmetry gives (r × g)_z = 0:

    (r × v)_z |₀ᵗ = ∫ (r × f)_z dt.                                            (9.2)

### 9.3 What the drain adds

The simulation reports f as external force over mass. Two effects of the drain are not in
it, and both are part of SF:

- the propellant that flows through the turning ship exerts −2ω × q, q its momentum relative
  to the ship, SF 4.4;
- the centre of mass moves in the ship at the rate ċ_d = (ds/dt − c dm/dt)/m, s the first
  moment. The velocity that is reported is that of the material at the centre of mass, so it
  changes by ω × ċ_d per second, and the position moves by ċ_d on top of its integral.

With b = R(−2ω × q/m + ω × ċ_d) the budgets gain

    energy: ∫ (v·b − g·ċ_d) dt,  momentum: ∫ [r × b + ċ_d × v]_z dt,  speed: ∫ ŝ·b dt.   (9.3)

The record of the scenario leaves them out; the test adds them. The nominal flight:

| Budget | gain | integral | (9.3) | left, relative |
|---|---|---|---|---|
| energy, J/kg | 6,638,636.7 | 6,638,804.1 | −154.4 | 2.0·10⁻⁶ |
| angular momentum, m²/s | 9.0564938·10⁹ | 9.0563069·10⁹ | 1.969·10⁵ | 1.1·10⁻⁶ |
| ground speed, m/s | 3,345.3194 | 3,345.3969 | −0.0747 | 0.8·10⁻⁶ |

Integration steps of half the length do not change what is left. It is put down to the trapezoids
over 20 ms; that was not tested with a shorter control period.

## 10. The way home

At the aphelion of Hohmann's ellipse between circles of radii r_1 (Mars) and r_2 (Earth) the
speed follows from the vis-viva equation, and the ship is slower than Mars by

    v_∞ = |√(2μ_S/r_1 − 2μ_S/(r_1 + r_2)) − √(μ_S/r_1)| = 2,649.0 m/s.          (10.1)

Leaving on a hyperbola with v_∞ from the periapsis of the parking orbit, energy gives

    v_h² = v_∞² + 2μ/r_p,                                                      (10.2)
    Δv = √(v_∞² + 2μ/r_p) − h/r_p,                                             (10.3)

h/r_p the speed there. That is Wie's (4.64) with the speed of the ellipse in place of the
circular one. The propellant m_u that the engines can still use gives

    Δv_left = c ln[m/(m − m_u)],                                               (10.4)

m_u limited by the liquid that runs out first at the mixture ratio of the engines that are
left. Margin = (10.4) − (10.3).

**What it can lift.** (10.4) solved for the payload, with the propellant M of ascent and
injection and the mass m_i of the ship without payload and that propellant:

    m_p = M/(e^{Δv/c} − 1) − m_i.                                              (10.5)

With Δv = thrust integral of (8.2) + (10.3) of one flight this predicts the payload that has
no margin. Flights show how well:

| payload, t | margin, m/s | mass in orbit, t | usable propellant, t | gravity loss, m/s | (10.5), t |
|---|---|---|---|---|---|
| 0 | 1,880 | 544.5 | 365.7 | 509 | 151.3 |
| 50 | 1,115 | 561.8 | 333.1 | 515 | 152.5 |
| 100 | 520 | 579.0 | 300.2 | 520 | 153.4 |
| 150 | 36 | 596.0 | 267.2 | 525 | 154.2 |
| 200 | −368 | 612.8 | 234.0 | 529 | 154.8 |
| 300 | −1,015 | 645.6 | 166.9 | 536 | 155.4 |

So the ship of SC lifts **about 154 t** from Arcadia Planitia and has just enough for the
Hohmann transfer. It reaches the orbit with far more. This is a property of the masses of SC,
which are light: webcasts imply 295 to 325 t at the ship's cut-off on the Earth, the model has
207 t (SC). If those 90 to 120 t are structure or propellant that cannot be used, they come off
the payload one for one, and 35 to 65 t remain.

## 11. Dispersed flights

Standard deviations of independent normal numbers, unless said otherwise:

| What | Value | Source |
|---|---|---|
| ln of the density, one factor for the flight | 0.12 | ESTIMATE; MA section 8 has 5 to 15 % low in the air and more above, where the ship feels nothing |
| thrust | 1 % | ESTIMATE; Sutton sec. 11.5 calls more than a few percent a failed mission |
| specific impulse | 0.5 % | ESTIMATE |
| mass without propellant, payload included | 4 % | ESTIMATE |
| aerodynamic force | 10 % | ESTIMATE |
| propellant in the main tanks (not above full) | 0.25 % | ESTIMATE |
| crossflow drag factor, uniform | 1 to 2.3 | SF 6.4: 0.33 in the model, 0.50 to 0.76 measured |
| an engine fails, each | 2/30 | two vacuum engines lost in the ascents of Flights 12 to 16, six engines each [WEBCAST] |
| when, uniform | first 250 s | ESTIMATE |
| wind, east and north | 1 | MA section 6, the InSight set |
| navigation: position, velocity, attitude, rate, per axis | 100 m, 0.5 m/s, 1 mrad, 10⁻⁵ rad/s | ESTIMATE; constant during a flight |

Random numbers: stream (seed, trajectory, channel "MARS"). `standard_normals(0)` density,
thrust, impulse, dry mass; `(1)` aerodynamic force, wind east, wind north, loading;
`uniforms(2)` crossflow; normals 3, 4, 5 twelve navigation errors in the order of the table;
`uniforms(6, i/2)` chance and time of engine i, two engines to a block. Four failures at most.

Loading is dispersed about full tanks, and a tank cannot be more than full, so half of the
draws do nothing.

**Success**, stated before the flights: engines out after the cut-off; radius within 2 km,
speed within 5 m/s, angle and plane within 0.1°, periapsis above 90 km, margin not negative.
And of 20 flights at least 18 succeed and none runs away.

| Seed | success | margin, m/s | remark |
|---|---|---|---|
| 2026 | 20 of 20 | 893 to 1,367, mean 1,093, deviation 140 | 13 of 20 with a freeze time of 10 s; that led to 6.2 |
| 90125 | 20 of 20 | 830 to 1,323 | flown once, after all choices |

The largest errors of seed 90125 are 211 m, 1.3 m/s and 0.058°. With 20 successes of 20 the
success rate is above 86 % at 95 % confidence (0.05^{1/20}), no more. Radius errors are the
navigation errors. Gimbals reach 12° when two engines fail.

## 12. Peaks of the nominal flight, 50 t

| Peak | value | at s | limit | source of the limit |
|---|---|---|---|---|
| dynamic pressure | 734 Pa | 81 | 40 kPa | flown on the Earth [WEBCAST] |
| axial load | 28.2 m/s² | 272 | 35 m/s² | ship in ascent, DLR's reading; payload guide 6 g |
| lateral load | 0.112 m/s² | 21 | 0.5 g | payload guide |
| bending moment | 1.10 MN m | 21 | 5 MN m | ESTIMATE: 20 MPa in 3.97 mm of wall |
| gimbal angle | 1.32° | 21 | 15° | SC |
| gimbal rate | 5.7°/s | 6.2 | 20°/s | SC, ESTIMATE there |
| slosh amplitude | 0.060 m | 22 | 0.45 m | ESTIMATE: a tenth of the radius for linear waves |
| attitude error | 3.4° | 25 | – | the lag of 6.2 |
| heat flux on the nose | 3.6 kW/m² | 146 | 5 kW/m² | ESTIMATE; steel stays below 600 K |
| slosh held | 0.02 s | – | – | one control period |

The heat flux is that of `cosmos_aerodynamics::stagnation_heating` for a nose radius of 1 m,
ESTIMATE; no drawing is public. The bending moment comes from the pitch-over, not from the air.

**Against flights on the Earth.** Not comparable point by point: no ship has flown from Mars.
What can be compared is the ship. Its 15.8 MN lift 1,776 t at 2.4 times the Martian weight. On
the Earth the webcasts show 36 to 38 m/s² at cut-off, near empty; here the burn ends at 562 t
and 28 m/s², so that part of the mass is not reached.

**Against a point mass.** From the state at the hand-over a planar point mass without air that
steers with tan θ = a + bt, solved with SciPy 1.18.1, burns for 214.82 s and arrives with
562,041 kg. The flight takes 214.86 s and arrives with 561,841 kg. The 200 kg are the price of
attitude lag, 1 m/s of drag and the frozen steering.

**Step.** Two steps per control period of 20 ms: 10 ms × 233 rad/s = 2.3, below 2.83. The plan
refuses more than 2.6. Over the first 40 s:

| steps per period | change of position | of velocity |
|---|---|---|
| 2 → 4 | 6.4·10⁻⁶ m | 1.9·10⁻⁶ m/s |
| 4 → 8 | 1.8·10⁻⁶ m | 2.3·10⁻⁷ m/s |

The position falls by 3.6, the second order of the mass frozen at mid-step, SF (7.6).

## 13. Tests

In the ordinary suite: (10.1) against the angular momentum of the ellipse; energy at infinity;
(10.5) inverts (10.4); (3.3), and (3.2) by Simpson's rule; too little thrust; nothing rings at
the release; elimination; the plane and the speed of the target; inclined planes; (6.3) against
the integral of the thrust; refused inputs, degrees for radians among them; pieces of a flight
have the bits of the whole; the vertical rise against the rocket equation; repeatability and
spread of the dispersions.

Marked `#[ignore]`, for a release build: the nominal flight and its events; the peaks; (7.1);
(8.2), (9.1), (9.2) with (9.3); the point mass; halved steps; twenty dispersed flights.

## 14. What the simulation leaves out, and what it means here

- *Ground.* A1. Plume on loose soil close to six engines is a real hazard and is not here.
- *Slosh of large amplitude.* 6 cm in the nominal flight. Harmless.
- *Slosh of the header tanks.* They are 98.5 % full.
- *Integral action in the attitude loop.* Trim comes from the allocation with the mass of the
  model. The same mass is used in the simulation, so the flight does not test an error of the
  centre of mass.
- *Change of air along the ship, jets, separation.* Not needed.
- *Gains.* One design for the whole ascent (SC: ship in ascent). It was flown from full tanks to
  a third of the propellant and stayed stable, engines lost or not.
- *Boil-off, dust, engine start transients, minimum pressure of the tanks.* Not modelled.
- *The rest of the way.* No time in orbit, no plane of the asymptote, no gravity loss of the
  injection: at 28 m/s² and more it lasts about 75 s, a small part of an orbit.

## 15. Constants and choices

| Value | What | Source |
|---|---|---|
| 1.32712440041279419e20 m³/s² | GM of the Sun | [JPL-A], DE440 |
| 149,597,870,700 m | astronomical unit | IAU 2012 B2, exact; [JPL-A] |
| 1.00000261; 1.52371034 au | orbits of the Earth-Moon barycentre and of Mars | [JPL-P], table 1 |
| 39.8° N, 202.1° E, −3.9 km (areoid) | site AP-1, Arcadia Planitia | [LPSC] |
| 100 × 250 km | parking orbit | [MAV] |
| 40 kPa; 35 m/s² | limits held by the throttle, never reached here | [WEBCAST]; [DLR] |
| 5 kPa; 0.05 | widths of the throttle limits | choices, AG section 6 |
| 30 m/s, 30°, 2°/s, 8 km | shape of the ascent | choices, section 5 |
| 20 s; 24 and 2 passes; 25 periods | insertion | choices, section 6 |
| 20 ms, 2 steps; 2.6 | control period and step | SC 10.5; choice |
| 0.2 rad/s; 0.2 rad/s² | largest rate and angular acceleration that an attitude error may ask for | choices |
| 1 m; 0.85 | nose radius; emissivity | ESTIMATES |
| 40τ, 64, 2, 10⁻⁴ | numerics of the pad | choices, section 3 |
| 1,500 s | latest time | choice |

## References on the web (accessed 2026-12-25)

- [JPL-A] JPL Solar System Dynamics, *Astrodynamic Parameters*, https://ssd.jpl.nasa.gov/astro_par.html
- [JPL-P] JPL Solar System Dynamics, *Approximate Positions of the Planets*,
  https://ssd.jpl.nasa.gov/planets/approx_pos.html
- [LPSC] M. Golombek et al., *SpaceX Starship Landing Sites on Mars*, 52nd LPSC, abstract 2420,
  2021, https://www.hou.usra.edu/meetings/lpsc2021/pdf/2420.pdf
- [MAV] T. Polsgrove et al., *Mars Ascent Vehicle Design for Human Exploration*, NASA Marshall,
  https://ntrs.nasa.gov/citations/20160006401
- [WEBCAST] E. Hill, *Flight Replay*, telemetry read from the webcasts of Flights 11 to 16,
  https://github.com/egnaro9/flight-replay
- [DLR] M. Herberhold et al., *Comparison of SpaceX's Starship with winged heavy-lift launcher
  options for Europe*, CEAS Space Journal, 2025, https://elib.dlr.de/214509/1/s12567-025-00625-8.pdf
- [SX-UG] SpaceX, *Starship Users Guide*, revision 1.0, 2020,
  https://web.archive.org/web/20200402122214if_/https://www.spacex.com/sites/spacex/files/starship_users_guide_v1.pdf
