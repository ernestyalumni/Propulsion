# From the pad to orbit: the launch of Starship and Super Heavy as a scenario

Rust `cosmos_flight::scenarios::{earth_ascent, mission}`. The C++ version is
not written; this note is meant to be enough for it. Notes used here: **SF** =
`SixDegreeOfFreedomFlight.md`, **SC** = `StarshipConfiguration.md`, **AG** =
`AscentGuidance.md`, **FB** = `FlexibleBodySixDegreesOfFreedom.md`, **WF** =
`WindAndFlightCondition.md`.

A scenario adds no physics. The equations of motion are those of SF, the laws
of guidance those of AG, the vehicle that of SC. This note holds the order of
the flight, the rules for what the simulation leaves out, and the checks.

## 0. What the books contribute

- **Humble**, sections 2.6.2 and 2.6.3: velocity budget with its losses (2.53)
  to (2.60), the gravity turn, and the load measured by dynamic pressure times
  angle of attack.
- **Sutton**, section 4.3 and following: the planar equations with thrust, drag
  and gravity (4-13), (4-14), and the rocket equation (4-5), (4-7).
- **Wie**, chapter 3: elements from a state (3.11) to (3.25), J2 (3.122), the
  node (3.134).
- **Zipfel**, section 10.3: mean and deviation of a set of runs, (10.126),
  (10.127).

They agree on the budget. They differ in one point that matters here: Humble
uses the speed in orbit and counts the turning of the Earth separately. Here the
budget is made along the velocity relative to the ground (section 9.3), because
that is what the webcasts show; the centrifugal acceleration then belongs to
gravity. None of the books treats hot staging, the pad, or the hand-over between
attitude designs.

## 1. System, assumptions, symbols

Frames, units and signs of `Cosmos/VEHICLE_LIBRARY.md`: inertial axes with Z
along the spin axis, which coincide with the planet's at mission time 0; body x
toward the nose, body z toward the heat shield; O in the gimbal plane.

| Symbol | Meaning | Unit |
|---|---|---|
| t, T_c | mission time; control period | s |
| r, v | position and velocity of the centre of mass, inertial | m, m/s |
| v_a, q | velocity relative to the air; dynamic pressure | m/s, Pa |
| Ω | angular velocity of the planet | rad/s |
| F, m, ṁ | thrust of all engines, mass, flow of propellant | N, kg, kg/s |
| p, p_c, τ | chamber pressure, its command, lag of the engine | Pa, Pa, s |
| f | acceleration by engines and air, what an accelerometer reads | m/s² |
| x_B | unit vector along the body axis | – |
| c | station of the centre of mass from O | m |
| u, û′ | commanded thrust direction, its rate | –, 1/s |

## 2. The sequence

| Stage | Ends when | Vehicle, design, feed |
|---|---|---|
| OnThePad | thrust exceeds weight (3.2) | stack, lift-off, main |
| StackAscent | booster propellant down to its reserve (5.3) | stack; design by (6.1); feed by (5.2) |
| HotStaging | staging duration after the cut-off | stack on the three centre engines at half throttle |
| Separation | at once, host only | (6.2), (6.3) |
| ShipAscent | cut-off by the law (7.4) and no pressure in any chamber, or tanks empty | ship, its ascent design, main |
| Ended | – | insertion state |

Each stage is one or more calls of `fly_phase`. A call ends early when the
design or the feed has to change; the next call goes on from the same state.
Everything that lasts is in one plain structure, so a flight can stop after any
control period and go on with the same bits. Only the separation needs lists of
particles and therefore the host: a device kernel returns `AtSeparation`, the
host separates, and the kernel is started again.

## 3. The pad

A vehicle that stands on the ground at the site r_s turns with the planet:

    r = r_s(t),   v = Ω × r,   ω_B = Rᵀ Ω                                      (3.1)

with the longitude of the site advanced by |Ω|t, the nose along the ellipsoid
normal and body z toward a given azimuth.

**Rule for release.** On the ground an accelerometer would read the support
force. With gravity g(r) including J2, and the centripetal acceleration of the
ground,

    g_pad = | g(r_s) − Ω × (Ω × r_s) |                                         (3.2)

The clamps hold as long as the axial specific force f_x of engines and air is
less than g_pad. While they hold, the engines run and use propellant for one
control period at a time, and after it the rigid motion is put back to (3.1).
Bending and slosh coordinates go on, which is harmless in calm air and lets the
wind load the hull. The gimbals do not work against the wind torque: with almost
no thrust they would swing to their stops at their greatest rate (seen, before
this was changed: 20°/s at t = 0).

**Check by hand.** The engines follow their command with a first-order lag,
p = p_c(1 − e^{−t/τ}), and thrust is linear in p. Thrust equals weight at

    t_r = −τ ln(1 − (m g_pad − F(0))/(F(p_c) − F(0)))                          (3.3)

0.25 s; the simulation releases at 0.26 s, the first period after it. The real
engines need seconds to start. The lag here is a stand-in, so *the time from
ignition to lift-off means nothing*, and mission time runs from ignition, not
from lift-off.

Not modelled: contact, springs of the clamps, the tower, plume and ground.

## 4. The stack in the air

### 4.1 Roll, then pitch

The vehicle rises with the attitude of the pad until it is h_r above it, then
rolls about the vertical to bring the heat shield into the launch plane, by the
eigenaxis slew of AG section 10 (rate-limited, trapezoidal). The law of AG
section 5 is held in its vertical rise until the roll is over:

    command = (up, n_pad)  →  slew  →  (up, n_launch)  →  AG (5.4)             (4.1)

n = up × d is the normal of the launch plane, d the horizontal direction of the
ground-relative azimuth of AG section 3.

### 4.2 Why a table and not the gravity turn itself

A gravity turn steers along v_a, so every wind bends the path: a head wind at
the kick flattens the whole ascent and a tail wind steepens it. Therefore the
gravity turn is flown once, in calm air without dispersions, and the angle of
its command from the vertical,

    θ(|v_a|) = atan2(u·d, u·up)                                                 (4.2)

is stored against the airspeed. The flights use the table. Its 16 knots are
chosen one at a time where the table so far is worst (greedy). The first knot is
the pitch-over speed, the last the end of the booster's burn.

### 4.3 The load angle

A table holds the attitude and leaves the wind to make an angle of attack. The
command is therefore held in a cone about v_a: with w = v_a/|v_a|,

    α_max = min(α_0, C/q),
    u ← cos α_max w + sin α_max e  if ∠(u, w) > α_max,                          (4.3)

e the unit vector perpendicular to w nearest to u. The rate loses its part along
the new direction. Bending and the turning moment of the air go with qα
(Humble, section 2.6.3), hence C/q. *The bound is on the command*: attitude
error and gusts come on top, which is why peaks of qα lie above C.

### 4.4 Throttle

AG section 6: the least of full throttle, the throttle that falls over a fade
below q_max (the bucket), and the throttle that holds F/m at a_max,

    x = min(x_max, x_q(q), x_a(m, p_a))                                         (4.4)

with a smooth change over between the limits.

## 5. The booster's propellant

**Feed switch.** The upper methane tank runs dry first; behind it the methane
tube still holds the rest. An engine without methane stops, so the feed goes
over to the tube a few periods early:

    m_upper ≤ m_least + 4 T_c ṁ_max/(1 + MR)                                    (5.2)

MR is oxygen over methane, m_least what the tank cannot give.

**Cut-off.** The outer engines stop when *either* propellant is down to what the
booster keeps for its return and its residuals,

    m_O ≤ m_O,keep  or  (m_upper − m_least) + m_tube ≤ m_CH4,keep               (5.3)

The return itself is not part of this library.

## 6. Designs, staging, separation

**6.1 Hand-over.** SC section 10.4 has three attitude designs for the stack. The
dynamic pressure chooses:

    lift-off → max q  when q ≥ q_1 (rising),
    max q → burnout   when q ≤ q_2 < q_1 (falling)                              (6.1)

The gains jump, the memory of the filters goes on. q_1 = 20 kPa and q_2 = 8 kPa
are choices. The nominal flight does not mind: q_1 of 13, 16, 20 and 25 kPa (at 32
to 45 s) give peak bending of 23.5, 23.3, 23.3 and 23.3 MN m and the same peak
attitude error of 2.2 degrees. So a schedule of three designs is enough for this
trajectory; nothing says that for another one.

**6.2 Separation.** The three centre engines run at half throttle for 2 s, the
ship's engines start 1 s before the end. The ship leaves with the linear and
angular momentum that its particles had in the stack: over the particles of the
ship (structure, payload, headers and its liquid),

    Σ m_i v_i |ship = Σ m_i v_i |stack,   Σ m_i r_i × v_i likewise               (6.2)

and the coordinates that fit the particle velocities best (FB, separation). No
impulse, no plume on the booster, no contact.

**6.3 The start on the booster.** The simulation has one set of engines per
vehicle, so the ship's engines are not flown while the stages are joined. What
they would have done is put in by hand: after the lead ℓ, with the lag τ,

    p = p_c (1 − e^{−ℓ/τ}),
    Δm = ∫₀^ℓ ṁ(1 − e^{−s/τ}) ds = ṁ (ℓ − τ(1 − e^{−ℓ/τ}))                      (6.3)

per engine, split by the mixture ratio. Flow is proportional to p. The error:
their thrust on the stack for one second is missing, up to 1.4e7 N on 2.4e6 kg,
some 5 m/s, on the safe side.

## 7. The ship

The target is the periapsis of the orbit. With r_p, r_a from the centre,

    v_p = √( 2μ r_a / (r_p (r_p + r_a)) )                                       (7.1)

horizontal, in the plane that contains the site at time 0 and has the wanted
inclination. AG section 9 gives the direction by the linear tangent law, called
every 25 control periods; between calls the direction moves along

    û(t) = (λ + λ′(t − t_λ))/|λ + λ′(t − t_λ)|                                  (7.2)

**Turn from the gravity turn.** At separation the nose is some degrees from û.
The command starts at the nose and goes toward û by at most ω_m Δt per call, with
the rate ω_m along the way, until it arrives:

    u ← u turned toward û by min(∠(u, û), ω_m Δt)                               (7.3)

**Cut-off.** After the command the pressure dies as e^{−t/τ}; the velocity still
gained is a τ, as much as τ seconds of full thrust. The command leads by τ and
goes to the nearest control period:

    command when t_c − t ≤ τ + T_c/2                                            (7.4)

### What error remains

1. The command falls on a control period: |δt| ≤ T_c/2 = 10 ms.
2. In the arc of held acceleration the throttle command falls like the mass.
   The pressure follows τ behind, so the ship has

        a − a_max ≈ a_max τ ṁ/m                                                 (7.5)

   more than the law counts on: 37.08 against 37.00 m/s². The law measures the
   velocity at every call, so this counts only from the last call to the end, for
   Δ + τ, Δ < 0.5 s.

With d r_a/d v = 4a²v_p/μ (from the vis-viva equation at the periapsis),

    δr_a = (4a²v_p/μ) (a δt + (a − a_max)(Δ + τ))                               (7.6)

3.4 km for 1 m/s, so ±1.3 km from the first alone. For the nominal flight (7.6)
is compared with the flown error in section 13. The periapsis hardly moves,
because the burn ends there. *A cut-off within a period would remove the first
error*; the simulation has no such event yet.

## 8. Step

SF section 7: Runge-Kutta 4 with the mass frozen at mid-step, stable for
ωh < 2.8. The number of steps in a period is ⌈ω_max T_c/2.8⌉ with the highest
frequency of the drained vehicle: one for the stack, two for the ship. The
frozen mass and the kink of a gimbal at its rate limit make the order two.
Events are looked for once per period; that, not the step, sets the error of the
whole flight.

## 9. Balances

**9.1 Propellant.** ∫ṁ dt = m(0) − m(t).

**9.2 Energy and angular momentum.** With the potential U including J2, matter
that stays together obeys

    d/dt(v²/2 − U) = f·v,   d/dt(r × v) = r × (f + g)                           (9.1)

A vehicle that drains does not stay together. Three things are added, all in the
simulation and none in the recorded f, which is engines and air only:

- the reaction of the liquid that flows inside, SF section 4.4 and FB (22):
  −2ω × q with q = ds/dt + ṁ x_e x_B, s = m c x_B the first moment, x_e the
  station of the exits. With ds/dt = (m ċ − ṁ c) x_B it is, per mass,
  −2ω × x_B (ċ − (ṁ/m)(c − x_e));
- the matter that is left has another velocity than the whole had. At fixed
  motion of O, v = v_O + ω × c x_B changes by ω × x_B ċ;
- the centre of mass moves through the body, so ṙ = v + ċ x_B.

With ω × x_B = dx_B/dt the first two make the acceleration

    k dx_B/dt,   k = 2(ṁ/m)(c − x_e) − ċ                                        (9.2)

and the balances become

    d/dt(v²/2 − U) = f·v + k v·dx_B/dt − ċ g·x_B                                 (9.3)
    d/dt(r × v) = r × (f + g + k dx_B/dt) + ċ x_B × v                            (9.4)

The test takes dx_B/dt from the direction of the thrust in two samples; k is
smooth, so the swing of the gimbals averages out. Of the change over the leg,
missing without and with the terms:

| | energy | angular momentum |
|---|---|---|
| stack | 1.2e-4 → 4e-6 | 3.0e-4 → 4e-6 |
| ship | 9e-7 → 5e-7 | 6e-6 → 4e-7 |

This checks the drain terms of the simulation on a whole flight, by a way that
does not use them.

**9.3 Velocity budget.** Along the ground-relative velocity, with ŝ = v_g/|v_g|,
aerodynamic force A and g_e = g − Ω × (Ω × r),

    ∫F/m dt = Δ|v_g| + ∫−g_e·ŝ dt + ∫−A·ŝ/m dt + ∫(F − **F**·ŝ)/m dt             (9.5)
     ideal      gained     gravity       drag          steering

It is Humble (2.54), (2.55) in three dimensions. (Coriolis acceleration is
perpendicular to v_g and drops out.) For the ship in vacuum the left side must
also be the rocket equation, (ΣF/Σṁ) ln(m_0/m_1), whatever the throttle does.

## 10. After the cut-off

The insertion state goes to `cosmos_astrodynamics`: its Kepler elements must give
the state back, and its Runge-Kutta 8(9) integrator flies one revolution with J2.
The node must move by Wie (3.134),

    ΔΩ = −3π J₂ (R/p)² cos i                                                    (10.1)

per revolution, first-order theory: agreement to O(J₂) and O(e), about 1 %.

## 11. Dispersed flights

Factor k is 1 + σ_k ξ_k, a navigation error σξ, ξ standard normal and held within
±3. The numbers come from a counter-based stream of (seed, flight), so flight 7
does not depend on how many were flown before it.

One σ, all **ESTIMATES** of the size used for launch vehicles, none a datum of
this one: density 3 %, wind 20 %, thrust 1 %, specific impulse 0.3 %, dry mass
1 %, aerodynamic force 10 %, crossflow drag 20 %, navigation 10 m, 0.1 m/s, 1
mrad, 1e-5 rad/s. Wind: the median envelope over Kennedy (WF) from the west with
moderate turbulence. *Assumption*: no statistics of Starbase are in this library.

**Success** (written down before the set was flown; six of the twenty had been
seen by then, and the seed was not changed): cut-off by the law, apsides within
5 km, plane within 0.05°, propellant left, no peak beyond its limit of section
13. The 5 km follow from (7.6): 0.37 m/s from the period, 0.3 m/s from 3σ of
navigation, 0.2 m/s from 3σ of thrust over the lag make 3.0 km, the rest is
height error.

## 12. The worked example

Site Starbase Pad 2 (reported position), 25.9967° N, 97.1581° W, O at 25 m
(ASSUMPTION). Target 200 by 270 km at 30.5°, southward: the inclination is that
of Flights 14 to 16, the altitudes are a choice near them.

| Quantity | Value | Where from |
|---|---|---|
| control period | 0.02 s | SC section 10.4 |
| roll start; rate; acceleration | 150 m; 5°/s; 2°/s² | ASSUMPTION (tower height); choices |
| pitch-over speed; kick; greatest turn | 80 m/s; 10°; 1°/s | choices |
| q bucket; fade | 40 kPa; 10 kPa | ESTIMATE from the webcast of Flight 16 |
| a_max stack; ship | 25; 37 m/s² | ESTIMATE from the webcasts, ±2 |
| C; α_0 | 2500 Pa rad; 10° | ESTIMATE, 3000 lbf/ft² degrees; Humble 2.6.3 |
| staging; ship lead; throttle | 2 s; 1 s; 0.5 | published timelines, 2 to 3 s; choices |
| ω_m of the ship; freeze | 2°/s; 10 s | AG tests |
| shield azimuth on the pad | 90° | ASSUMPTION |
| nose radius; emissivity | 0.5 m; 0.8 | ESTIMATES, for the heat flux only |

*Kick.* Calm air, the gravity turn itself:

| kick | usable propellant left | peak bending | greatest q |
|---|---|---|---|
| 7° | 22.0 t | 23.2 MN m | 32.0 kPa |
| 8° | 26.2 t | 23.8 MN m | 32.2 kPa |
| **10°** | 29.8 t | 24.4 MN m | 32.5 kPa |
| 12° | 28.3 t | 24.8 MN m | 32.9 kPa |

*Against the webcasts of Flights 13 to 16* (a check, not a target):

| | simulated | webcasts |
|---|---|---|
| ground speed at T+58 s | 375 m/s at 9.1 km | 370 to 377 m/s at 7.5 to 7.8 km |
| greatest q | 32.5 kPa at 60 s | 37.8 to 40.2 kPa at 62 to 69 s, computed |
| booster cut-off | 137.2 s, 1655 m/s, 59.6 km | 138 to 140 s, 1601 to 1667 m/s, 52 to 56 km |
| gravity loss; drag loss to there | 1120; 17 m/s | 1049 to 1071; 19 to 20 m/s, estimated |
| ship cut-off | 485.7 s, 7393 m/s, 203 km | 485 to 489 s, 7316 to 7366 m/s, 148 to 162 km |

The simulated path is steeper. That explains the lower q, the greater height and
the greater gravity loss together. Likely causes: the kick was chosen for the
propellant left and not to fit, and the ship is sent to 200 km directly while the
real one cuts off near 160 km and raises its orbit later. The masses of SC do not
close with the webcasts either (SC section 1.4): the ship arrives with 300 t here,
of it 29 t usable, 100 t payload, and 295 to 325 t are read from the webcasts.
Mission time here starts at ignition, 0.26 s before lift-off.

## 13. Tests

Limits of the peaks: q 42.2 kPa (webcast plus 5 %); axial 27 and 39 m/s²
(webcast plus 2); lateral 0.5 g (Starship Users Guide 2020, Figure 5); bending
M = σπr²t = 51.8 MN m for σ = 205 MPa, r = 4.5 m, t = 3.97 mm (ESTIMATE, annealed
304 steel; *tank pressure and axial load are not in it*, so it is no proof of
strength); heat flux 45 kW/m² (radiation of steel at 1000 K, ESTIMATE); gimbal
10° of 15°; slosh 0.9 m, a fifth of the radius (ESTIMATE of where linear slosh
ends); qα 3750 Pa rad (1.5 times the bound on the command, ESTIMATE).

Results of the runs are in `Cosmos/handover/earth_ascent.md`.

| Test | From |
|---|---|
| inputs out of range are refused | – |
| steps and azimuth; gravity at the pad against Somigliana's formula | (3.2), section 8 |
| load cone; bounded turn; knots of a curve | (4.3), (7.3), 4.2 |
| on the pad the state is (3.1); release at (3.3) | section 3 |
| a flight in pieces has the bits of one in one piece | section 2 |
| the ship keeps mass, momentum, angular momentum of its particles; the start uses the integral of the flow | (6.2), (6.3) |
| a dead ship engine does not start | (6.3) |
| *whole flights, ignored by default:* orbit, order of events, peaks | sections 2, 11 |
| apoapsis error against (7.6) | (7.6) |
| propellant, energy, angular momentum | (9.2) to (9.4) |
| velocity budget; rocket equation of the ship | (9.5) |
| order of the method from one state; half the step over the whole flight | section 8 |
| one revolution in `cosmos_astrodynamics` | (10.1) |
| 20 dispersed flights; 95 % wind from three sides; engines lost | section 11 |

## 14. What the omissions mean here

- **Pad.** No drift on the way past the tower can be read from this.
- **Reaction jets and the propellant they use**: not needed, thrust steers from
  lift-off to cut-off. After the cut-off nothing holds the ship.
- **Large slosh.** Greatest seen 0.49 m in 20 flights, below the 0.9 m above. The
  liquid that the slosh model does not hold is pressed against the wall by a
  chosen spring; reported as time held, at most 0.5 s here.
- **Stage interaction**: no plume pressure between the stages. The attitude just
  after separation is therefore too quiet.
- **No integral action** in the attitude loop: a steady torque leaves a steady
  error. The torque of the air is taken off by the nominal model, so its errors
  (10 and 20 % here) are what is left.
- **Bending moment** at the tail has a remainder of up to 3 % (SF section 9).
- **An engine that fails** stops at once and hurts nothing else.
- **Heating** is of a sphere at the tip of the nose.

## 15. Errors and doubts found

- Humble (2.63) must not be added to (2.62) as printed: AG section 15.
- Peak bending in calm air falls at 30 s, not at max q: the table has a corner
  where the kick ends (176 m/s), and the command turns at once. It is a matter of
  the pitch program and not of the air. Rounding the corner would lower it.
