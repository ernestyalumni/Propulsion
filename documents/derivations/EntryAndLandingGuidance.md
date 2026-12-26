# Entry and landing guidance: high angle of attack, belly-flop and powered landing, from first principles

**Serves:** the way down of a vehicle like Starship or Super Heavy, on Earth and
on Mars: an entry steered by bank angle, a fall with the belly to the wind, and
a landing on the engines.
**Contract:** `Cosmos/VEHICLE_LIBRARY.md` (frames, units, signs, rules).
**Builds on:** the shared guidance types of `cosmos_flight::guidance`
(`NavigationState`, `EngineCapability`, the attitude constructions), `Planet`,
gravity with J2 and `PlanetaryAtmosphere` of `cosmos_atmosphere`, the
fixed-size algebra, `FixedTable` and the RK4 step of `cosmos_numerical`.
**Modules:** Rust `Cosmos/Rust/cosmos_flight/src/guidance/descent/`,
C++ `Cosmos/Source/Flight/Guidance/Descent/`, golden vectors
`Cosmos/Rust/golden/descent_guidance_*.tsv`.

Every law is a pure function. Its memory goes in and comes out, its data has a
fixed size and its loops a fixed greatest length, so a CUDA kernel can run it.
A law steers the centre of mass and returns an attitude and a throttle; the
attitude controller turns the body.

Page numbers are printed folios. Wie is the second edition of *Space Vehicle
Dynamics and Control*, Sutton the ninth edition of *Rocket Propulsion Elements*,
Zipfel the 2000 edition of *Modeling and Simulation of Aerospace Vehicle
Dynamics*. Reports are listed at the end.

## 0. What each source contributes, and where they differ

| Source | What this module takes from it |
|---|---|
| **Zipfel** | Guidance as the loop around the autopilot, which sees a point mass (§9.2.4, pp. 316–325); the point mass over a rotating planet, (8.1)–(8.9) (pp. 260–264); lift turned by a bank angle, (8.22) (pp. 271–272); a law derived as an optimal control, (10.106)–(10.115) (§10.2.5, pp. 438–447). |
| **Wie** | Vertical flight, (4.3) (pp. 278–279); speed and height under constant thrust, (4.9), (4.10) (pp. 279–280), which run backwards give the cheapest vertical landing; the gravity turn, (4.21a,b) (pp. 281–282). |
| **Sutton** | Lift and drag, (4-10), (4-11), and planar flight with thrust, (4-13)–(4-16) (pp. 104–108). |
| **Allen and Eggers**, NACA TR 1381 | Ballistic entry in exponential air: speed (13), height, speed and size of the greatest deceleration (15)–(17) (p. 4). |
| **Eggers, Allen and Neice**, NACA TR 1382 | Equilibrium glide and its range, (31), (33) (p. 7). |
| **Sutton and Graves**, NASA TR R-376 | Stagnation-point heating of a blunt body in air and in carbon dioxide (Table II, p. 39). |
| **Jorgensen**, NASA TR R-474 | The normal force of a body in crossflow, (2.9), (2.10) (p. 9). |
| **Klumpp**, MIT R-695 | The Apollo lunar-descent law (7), its transport-delay form (11), its time to go (12) (pp. 14–18). |
| **NASA JSC-16516** | Shuttle entry: a preselected angle of attack, range by the size of the bank angle, cross-range by its sign. |
| **Johnson, Lu and Stachowiak**, NTRS 20160014029 | A numerical predictor-corrector for entry, and thresholds for bank reversals. |
| **NASA human Mars landers**, NTRS 20190001192, 20200000240, 20200002904 | Powered descent that starts supersonic, the family of laws around Apollo's, the drag that is left while the engines fire. |

Where they differ, and what is done here:

1. **Frames.** Wie and Sutton fly over a flat planet at rest, NACA TR 1382 over
   a sphere at rest. Zipfel's polar form has the Coriolis and centrifugal
   terms. Here positions and velocities are inertial vectors, which need no
   special terms, no small angles, and have no singular direction.
2. **Angles.** Wie's `ψ` counts from the vertical, Zipfel's flight-path angle
   from the horizontal, positive upward, and `θ_E` of NACA TR 1381 positive
   *below* the horizontal. This note uses Zipfel's `γ` and says so where a
   source had another sign.
3. **Guidance as an optimum.** Zipfel minimizes `∫u²` and meets a position
   only: his gains are `3/T²` and `3/T`. A landing must also meet a velocity,
   and a tall vehicle must stand upright, so the terminal acceleration is given
   too. That changes the gains to `12/T²` and `6/T` (section 8.1). Klumpp gets
   the same numbers from a quartic path. Apollo writes them with `T` as the
   *negative* time to go.
4. **Time to go.** Klumpp solves for the time that gives a chosen downrange
   jerk. The NASA studies solve a quartic with a weight chosen by the user, or
   sweep the time to go and the ignition point; NTRS 20190001192 and
   20200000240 say that there is no intuitive or optimal way to choose them.
   Here the time to go follows from one demand: the thrust should be as level
   as possible over the burn (section 8.2). Rocket engines have a narrow
   throttle range, and at constant acceleration the landing is close to the
   cheapest one.
5. **Bank reversals.** The Shuttle switches on the error in azimuth, the Apollo
   capsule on the cross-range, with corridors that narrow with speed. The
   cross-range is used here, because the corridor is then a distance that can be
   compared with what the later phases can remove.
6. **Heating constant.** TR R-376 gives its constant with the pressure in
   atmospheres. Section 4.2 converts it once, with the assumptions of the
   conversion.
7. **Drag while the engines fire.** Early NASA studies set it to zero. NTRS
   20200000240 finds that with nozzles at the rim of the body it can reach the
   thrust of one engine once the flight is transonic. Here it is an argument.
   Zero is the safe choice for the moment of ignition.

Section 15 lists errors and doubts found in the sources.

## 1. Frames and symbols

The inertial frame I has its origin at the planet's centre and `Z` along the
spin axis; the planet-fixed frame coincides with it at `t = 0`. Body axes, angle
of attack, bank angle and quaternion are those of the contract: `x` to the nose,
`z` to the heat shield, `α = atan2(w, u)`; bank turns the lift about the
air-relative velocity toward the right of an observer who looks along it.

| Symbol | Meaning | Unit |
|---|---|---|
| r, v | inertial position and velocity of the centre of mass | m, m/s |
| r_s | inertial position of the landing site | m |
| Ω, Ω | angular velocity of the planet, and its size | rad/s |
| ρ⃗, u | position and velocity relative to the site, axes not rotating | m, m/s |
| e, h, w | unit normal at the site, height above it, speed of descent `−u·e` | –, m, m/s |
| g(r), g_s | gravitation, and gravitation less the acceleration of the site | m/s² |
| V⃗, V, v̂ | velocity relative to the air, its size and direction | m/s, m/s, – |
| ρ, p_a, q | density, ambient pressure, dynamic pressure `½ρV²` | kg/m³, Pa, Pa |
| l, d | lift and drag per dynamic pressure and mass, `C_L S/m`, `C_D S/m` | m²/kg |
| σ, x | bank angle, vertical fraction of the lift `x = cos σ` | rad, – |
| γ | flight-path angle, positive upward | rad |
| λ_L | vertical lift-to-drag ratio `(l/d) cos σ` | – |
| y | speed over circular speed, `V/√(g r)` | – |
| K, k | heating constant of TR R-376, and in `q̇ = k√(ρ/R_n)V³` | kg s⁻¹ m^(−3/2) atm^(−1/2), kg^(1/2)/m |
| R_n | nose radius | m |
| A_n, A_a | drag areas across and along the body axis | m² |
| A_b | drag area while the engines fire | m² |
| δ, θ, φ | tilt of the body to the wind `90° − α`, to the horizontal, of the wind to the vertical | rad |
| m, F, ṁ | mass, thrust, mass flow | kg, N, kg/s |
| T, s | time to go of a law; `s = T − t` | s |
| P | acceleration that thrust (and drag) must give, `u̇ − g_s` | m/s² |
| c | the thrust level of the landing burn | m/s² |
| w_T | speed of descent at touchdown | m/s |

## 2. Motion relative to a site on a rotating planet

### 2.1 Axes that do not rotate

The site turns with the planet: `r_s(t) = R_z(Ωt) r_s(0)`, `ṙ_s = Ω × r_s`,
`r̈_s = Ω × (Ω × r_s)`. With `f` the thrust and aerodynamic force per mass,

```text
ρ⃗ = r − r_s,   u = v − Ω × r_s                                        (2.1)
ρ̈ = f + g_s,   g_s = g(r) − Ω × (Ω × r_s)                              (2.2)
```

There is no Coriolis term, because the axes do not rotate: only their origin
moves. `−Ω × (Ω × r_s) = Ω² (x_s, y_s, 0)` is the centrifugal relief of the
site, 0.034 m/s² on the equator of the Earth.

The site's vertical `e` does turn, by 0.25° in a minute on Earth and on Mars. A
law that plans with `e` fixed is wrong by that much for the direction of a
touchdown a minute away, and the error goes to zero with the time to go,
because the law plans again at every call.

### 2.2 Axes fixed in the planet

In axes that rotate with the planet, `u_p = v − Ω × r`, and

```text
u̇_p = f + g(r) − Ω × (Ω × r) − 2 Ω × u_p .                              (2.3)
```

Here the site, its vertical and air without wind all stand still, so this is the
form for predictions over a longer time (section 7). The axes are chosen to
coincide with the inertial ones at the present moment; components need no
conversion. The two velocities differ by `Ω × ρ⃗` and agree at the site.

### 2.3 Height above the site

The tangent plane is too low far from the site: at 10 km on Mars the ground has
fallen away by 15 m. The height above the sphere that touches the horizontal
plane of the site, with radius `R = |r_s|`, `z = e·ρ⃗` and `b² = |ρ⃗|² − z²`, is

```text
h = √((R + z)² + b²) − R = (2 R z + |ρ⃗|²) / (√((R + z)² + b²) + R) .     (2.4)
```

The second form does not subtract two numbers of the size of the planet. The
ellipsoid differs from this sphere by the difference of their curvatures, a
fraction of the order of the flattening of the 15 m: centimetres.

## 3. Entry: a point mass with lift and drag

**System.** A mass `m` that does not change, in the gravitation of an oblate
planet, in air that turns with the planet. The attitude is taken as reached, so
the forces follow from speed, Mach number and bank angle. `l` and `d` are given
against Mach number along the angle-of-attack schedule of section 5.6: a vehicle
that flies `α(V)` has one trimmed `C_L` and one `C_D` at each Mach number.

With `n̂` the unit vector perpendicular to `v̂` closest to the vertical, and
`ŝ = v̂ × n̂`, which points to the right,

```text
V⃗ = v − Ω × r
r̈ = g(r) + ½ρV² [ −d v̂ + l (cos σ n̂ + sin σ ŝ) ] .                       (3.1)
```

At `V = 0` there is no direction and no force; the bracket is left out.

**Zipfel's polar form.** Over a sphere at rest and in one plane, projecting
(3.1) on `v̂` and `n̂` gives

```text
V̇ = −½ρV² d − g sin γ,    V γ̇ = ½ρV² l cos σ − (g − V²/r) cos γ,          (3.2)
```

which are the terms of (8.9) without rotation, with the lift of (8.22). Section 4
uses them; the predictor uses (3.1).

**Energy.** Take the scalar product of (2.3) with `u_p = V⃗`. Coriolis
acceleration and lift are perpendicular to `V⃗`. Gravitation and centrifugal
acceleration have the potential `U(r) − ½|Ω × r|²`, with `g = −∇U`. So

```text
E = ½V² + U(r) − ½|Ω × r|²,     dE/dt = −½ρV³ d .                          (3.3)
```

This holds with J2, with rotation and at any bank angle. The energy that is lost
is the work of the drag and nothing else, which tests the equation, the
integrator and the tables at once.

## 4. Closed forms for entry

### 4.1 The corridor

At a given speed each limit is a greatest density, so the limits can be compared
with one number:

```text
dynamic pressure   ρ ≤ 2 q_max / V²                                       (4.1)
load factor        ρ ≤ 2 n_max g_0 / (V² √(l² + d²))                       (4.2)
heat flux          ρ ≤ R_n (q̇_max / (k V³))²                              (4.3)
```

The load factor counts the whole aerodynamic force, which is what a structure
and a passenger feel.

### 4.2 The heat flux

TR R-376 defines its constant by `q̇ √(R_n/p_s) = K (h_s − h_w)`, with the
stagnation pressure `p_s` in atmospheres, and finds `K = 0.1113` for air and
`0.1210` for carbon dioxide, in kg s⁻¹ m^(−3/2) atm^(−1/2). For `(4.3)`:

- the stagnation pressure behind a strong normal shock is `p_s = ρV²(1 − ε/2)`,
  with `ε` the density ratio across it. `ε/2`, 3 to 5 percent, is dropped, which
  overestimates the flux by about 2 percent;
- `h_s = ½V² + h_∞`; `h_∞`, about 0.2 MJ/kg against 25 MJ/kg at 7 km/s, is
  dropped;
- `h_w`, 1 to 2 MJ/kg for a glowing tile, is dropped: a *cold-wall* flux, on the
  safe side.

```text
q̇ = k √(ρ/R_n) V³,     k = K / (2 √(101325 Pa/atm)) .                     (4.4)
```

`k = 1.748·10⁻⁴` for air and `1.901·10⁻⁴` for carbon dioxide, in kg^(1/2)/m. The
air of Mars has 3.5 percent of its mass in nitrogen and argon, which changes `K`
by 0.2 percent by equation (44) of the report. The formula is for the stagnation
point of a blunt axisymmetric nose, for convection only. It is used as a measure
of severity: a flank flown at 60° to 70° has its own heating.

### 4.3 Equilibrium glide

**Assumptions.** Sphere at rest; `γ` so small that `cos γ = 1`, and `γ̇ = 0`; `l`
and `d` constant. Then (3.2) balances weight, centrifugal relief and lift:

```text
½ρV² l cos σ = g − V²/r                                                   (4.5)
```

which is (31) of TR 1382. It gives the density at which a vehicle glides at a
speed. A vehicle that must not go deeper than a density `ρ_max` must keep

```text
cos σ ≥ (g − V²/r) / (½ρ_max V² l) .                                      (4.6)
```

Above circular speed the right side is negative: there the lift may point down,
and on an entry to Mars from an interplanetary path it has to, or the vehicle
leaves again.

**Range, time, heat.** With (4.5) the drag is
`½ρV² d = (g − V²/r)/λ_L`, `λ_L = (l/d) cos σ`, and `V̇` is minus that (the part of
gravity along the path is of the order `γ g`, dropped). With `y = V/√(g r)`,

```text
range    ∫V dt = λ_L ∫ V dV/(g − V²/r) = ½ λ_L r ln[(1 − y₁²)/(1 − y₀²)]      (4.7)
time     λ_L √(r/g) (artanh y₀ − artanh y₁)                                (4.8)
```

from `y₀` down to `y₁`; (4.7) with `y₁ = 0` is (33) of TR 1382. For the heat per
area insert `ρ = 2(g − V²/r)/(V² l cos σ)` in (4.4):

```text
Q = ∫q̇ dt = k λ_L √(2/(l cos σ R_n)) ∫ V² dV/√(g − V²/r)
  = k λ_L √(2/(l cos σ R_n g)) (g r)^(3/2) · ½[arcsin y − y√(1 − y²)] from y₁ to y₀ . (4.9)
```

The integral is `∫ y² dy/√(1 − y²)`, by `y = sin β`.

**When it holds.** (4.5) makes the density a function of the speed,
`ρ ∝ 1/y² − 1`, so in air with scale height `H` the height changes by
`dh = −H d(ln ρ) = 2H dy/(y(1 − y²))`, while the range changes by
`−λ_L r y dy/(1 − y²)`. The slope of the glide is

```text
γ = −2H / (λ_L r y²) .                                                    (4.10)
```

With `H = 7 km` and `λ_L = 0.4` on Earth that is −0.4° at 90 percent of circular
speed, −8° at 20 percent. The closed forms are for the first half of an entry;
the predictor is for all of it. (4.10) also says how to start an integration on
the glide.

Two things follow for the guidance: the range is *proportional to* `cos σ`, so
`cos σ` and not `σ` is the unknown to solve for; and the range left is
`½λ_L r y²` for small `y`, so the bank angle loses its power over the range as the
square of the speed.

### 4.4 Ballistic entry

**Assumptions.** No lift, no gravity, a straight path at the angle `θ_E` below the
horizontal, air whose density falls by `e` in every `H`. Then
`dV/dt = −½ρV² d` and `dh/dt = −V sin θ_E` give `d(ln V)/dh = ½ρd/sin θ_E`, and

```text
V = V_E exp(−ρ(h) H d/(2 sin θ_E)) .                                      (4.11)
```

The deceleration `½ρV²d` is greatest where `ρ H d = sin θ_E`; there
`V = V_E e^(−1/2)` and the deceleration is `V_E² sin θ_E/(2 e H)`, whatever the
vehicle. These are (13) and (15)–(17) of TR 1381, with `β = 1/H`.

## 5. Entry guidance

Three quantities are commanded: the angle of attack, from a table against speed;
the size of the bank angle, which sets the range; its sign, which sets the
cross-range. This is the division of the Shuttle (JSC-16516). The angle of attack
is not used to steer, because the heat shield and the trim decide it.

### 5.1 The predictor

The predictor integrates (3.1) in inertial vectors from the present state with
classical RK4 and with `sin σ = 0`: the vertical part `l cos σ` of the lift is
kept, the lateral part, whose sign alternates, is left out. Its unknown is
`x = cos σ`, held for the rest of the entry. A seventh component integrates the
heat flux (4.4).

The step is chosen from the drag, so that each step loses the same fraction of
the speed, and is limited where there is no drag:

```text
Δt = min(Δt_c, ε V/(½ρV² d)),    ε = ln(V_now/V_end)/N_V .                 (5.1)
```

`N_V` steps would bring the speed down to `V_end` if drag were alone; the rest of
the `N` steps is for the coast. The constants are in section 11. Steps of
constant time, by contrast, spend most of their number where nothing happens
(NTRS 20160014029).

The flight ends in one of four ways:

- the speed reaches `V_end`: the last step is cut by linear interpolation in the
  speed;
- the altitude falls below a floor first. This is a flight that is too short; its
  range is taken where it ends, by which the range stays a continuous function of
  `x`;
- it climbs through a ceiling: it has skipped out;
- the steps are used up: it is too long.

The last two have no range. They count as *too long*, whatever ground they
covered.

**The property the corrector relies on:** the range is an increasing function of
`x` for every flight that ends by the first two ways, and flights that skip lie
above all of those. For the glide this is (4.7). In general it is an observation
from integrations over the whole interval, which the tests repeat for Earth and
for Mars.

### 5.2 The range that is left

Let `p̂` be directions from the planet's centre: `p̂_0` of the vehicle now, `p̂_e` of
the predicted end after a time `t_e`, `p̂_s` of the site now. The ground under the
vehicle moves during the flight to `R_z(Ωt_e) p̂_0`. With
`∠(a, b) = atan2(|a × b|, a·b)`, which is exact for small and large angles,

```text
range error = ∠(R_z(Ωt_e) p̂_0, p̂_e) − [∠(p̂_0, p̂_s) − s_f/|r_s|]              (5.2)
```

in radians. `s_f` is the distance before the site at which the entry is to end,
which the fall and the landing burn then cover. It is an argument.

### 5.3 The corrector

A root of an increasing function in `[x_lo, x_hi] = [cos σ_max, cos σ_min]`, by a
fixed number `N_c` of evaluations, starting from the solution and the slope of the
last call:

```text
lower, upper = x_lo, x_hi;  x = memory.x;  slope = memory.slope
repeat N_c times:
  f = range error of x                    (none when the flight has no range)
  too long:   upper = x        too short:  lower = x
  if f and the previous f exist and x moved:
    slope = Δf/Δx when that is positive
  if f exists and slope > 0:   next = x − f/slope
  else:                        next = the middle of lower and upper
  if next is outside [lower, upper]: next = the middle of lower and upper,
    or the end of the interval itself if it is still x_lo or x_hi
  x = next
```

When there is no slope yet, the first step goes 0.1 in the direction that shortens
the error. After the last evaluation `x` still moves once, so with a good slope from
memory even one evaluation is a Newton step. The interval guards the secant: a
target out of reach drives `x` to its limit and leaves it there.

A solution is wanted at every update, not at the first: the state changes little
between updates, so the iteration goes on where it stopped, as in all published
predictor-correctors.

### 5.4 The limits

The command must satisfy (4.6) with `ρ_max` the least of (4.1)–(4.3) at the present
speed. The bound applies to the command, after the corrector. It is a statement
about a glide, so it does not promise anything about the first dive, whose peaks
the predictor reports: greatest flux, load factor and dynamic pressure, and heat
per area.

### 5.5 The sign of the bank angle

The ground track runs along the great circle through `p̂_0` in the direction of
`V⃗`; its unit normal `V⃗ × p̂_0/|V⃗ × p̂_0|` points to the right. The site lies to the
right of the track by the angle

```text
χ = arcsin(p̂_s · (V⃗ × p̂_0)/|V⃗ × p̂_0|) .                                   (5.3)
```

With a corridor of half-width `b(V)` in metres,

```text
|r_s| χ > b(V):  bank to the right     |r_s| χ < −b(V):  bank to the left
otherwise:       keep the sign                                             (5.4)
```

The sign is the memory of the law. The corridor is the hysteresis: after a
reversal the site has to move across the corridor before the next one.

**How many reversals.** The lift turns the heading at `½ρV l sin σ`, and
`dV = −½ρV²d dt`, so `dψ = (l/d) sin σ dV/V`. A heading change `dψ` moves the site
sideways by `s dψ` at a range `s` to go. With (4.7) down to `y₁ = 0`,
`s = ½λ_L r ln[1/(1 − y²)]`, the whole cross-range that the lift can make is

```text
C(y₀) = (l/d) sin σ ∫ s dV/V = ⅛ (l/d)² sin 2σ · r · Li₂(y₀²),
Li₂(z) = Σ z^n/n² ,                                                        (5.5)
```

because `∫₀ ln[1/(1 − y²)] dy/y = ½ Li₂(y²)`. For entry at circular speed
`Li₂(1) = π²/6` gives `(π²/48)(l/d)² sin 2σ · r`. Between two reversals the site crosses the corridor, so `n`
reversals need

```text
Σ (b_i + b_{i+1}) ≤ C ,    n ≤ 1 + C/(2 b_min) .                           (5.6)
```

(5.6) is also the way to choose the corridor: a few reversals mean a corridor that
stays a sizable part of `C`.

### 5.6 The command

The attitude is `attitude_from_wind_angles` with the angle of attack from the table
at the present airspeed, the bank angle `sign · arccos x`, and the direction from
the planet's centre as the vertical. The size of the bank angle is computed again
only after an update period, since the prediction is the expensive part; the sign
is tested at every call. Below a hold speed neither changes any more: by (4.7) the
range that is left to correct falls with the square of the speed, and the corrector
would swing between its limits. At zero airspeed the present attitude is kept,
because wind angles have no meaning there.

## 6. The fall with the belly to the wind

### 6.1 Forces across and along a body

**Assumptions.** A slender body of revolution; the flow across the body separates,
and the two components of the wind act independently: each makes a force opposite
to itself and proportional to its own square,

```text
F = −½ρ (A_n |V_n| V_n + A_a |V_a| V_a),   V_a = (V⃗·x̂) x̂,  V_n = V⃗ − V_a .    (6.1)
```

At an angle of attack `α` that is a normal force `q A_n sin²α` and an axial force
`q A_a cos²α`. The first is the crossflow term of (2.9) in TR R-474, integrated over
the length. The other term there, `S_base sin 2α cos(α/2)`, comes from the flow that
stays attached and is left out. It vanishes at 90°. For a cylinder of 9 m by 50 m
with a crossflow coefficient of 1.2 it is 5 percent of the crossflow term at 75°. The
axial term with the square of the axial wind is the same principle applied to the
other component. `A_n` and `A_a` hold all of the vehicle, flaps included, and are
arguments. One expression covers the fall on the belly, the turn, and a booster that
falls engines first.

### 6.2 Terminal speed

At 90° in vertical fall `m ẇ = m g − ½ρA_n w²`, so

```text
w_t = √(2 m g/(ρ A_n)),     w² − w_t² ∝ exp(−ρ A_n z/m)                     (6.2)
```

over a height `z` lost: from `d(w²)/dz = 2g(1 − w²/w_t²)`. A vehicle forgets the speed
with which it arrived within `m/(ρA_n)`, a few hundred metres near the ground.

### 6.3 What a small tilt does

Neglect the axial force. The force is then normal to the body axis, and it lies in
the plane of axis and wind: a body of revolution cannot push itself sideways out of
that plane, whatever its roll angle. Let the nose be lowered by `θ` from the
horizontal, and let the wind come from ahead of the vertical by `φ`,
`tan φ = u/w`, with `u` the speed toward the nose. The tilt relative to the wind is

```text
δ = 90° − α = θ + φ .                                                      (6.3)
```

Vertical balance `N cos θ = m g` leaves a horizontal force `m g tan θ`, toward the
nose: *lower the nose to move that way, raise it to move backward.* Hence

```text
u̇ = g tan θ = g tan(δ − φ) ≈ g (δ − u/w) .                                 (6.4)
```

Two ways to hold the body give two motions. A fixed attitude `θ` accelerates
without end, as long as the axial force is left out. A fixed angle of attack is a
first-order lag with the time constant `τ = w/g`:

```text
u = w δ (1 − e^(−t/τ)),    x = w δ [t − τ(1 − e^(−t/τ))] .                   (6.5)
```

In the steady glide `θ = 0`: the body is horizontal and the path is tilted by `δ`,
for any `δ`. There `½ρA_n V² cos²δ = m g`, so `V cos δ`, which is the speed of descent,
is again `w_t`. The glide costs no speed of descent, and covers `tan δ` metres per metre
of height.

### 6.4 A law that removes the miss

Let `M` be the horizontal vector from the point where the vehicle would come down
to the site; the caller takes the displacement predicted for the turn and the burn
(section 7) into account. With one response time `τ_c`,

```text
u_d = M/(4τ_c), no longer than w tan δ_max                                 (6.6)
A   = (u_d − u)/τ_c .                                                      (6.7)
```

For an offset `X = −M` this is `Ẍ + Ẋ/τ_c + X/(4τ_c²) = 0`, a double pole at
`−1/(2τ_c)`: the fastest return without overshoot for this inner time constant. The
limit on `u_d` is the steady glide of 6.3, so the law never asks for a speed that the
tilt cannot hold.

**From the acceleration to the attitude.** Let `ĥ` be the horizontal direction of the
nose as it is now.

```text
θ = arctan(A·ĥ/g)
φ = atan2(V⃗·ĥ, −V⃗·e)       (0 when the vehicle does not fall through the air)
δ = θ + φ, held within ±δ_max;   θ' = δ − φ
nose = cos θ' ĥ_c − sin θ' e,    shield toward the wind                     (6.8)
```

`ĥ_c` is the heading that is asked for. The force can only point along `±ĥ`, so the body
is turned about the vertical until the demand lies in its plane:
`ĥ_c = ±A/|A|`, with the sign that is closer to the present heading, so no turn exceeds
90°. The demand passes through zero, where its direction means nothing; below a tilt
`θ_h` of `arctan(|A|/g)` the heading in memory is kept. The tilt uses the *present*
heading: while the body still turns, the force has the right sign and no more than the
right size.

At zero airspeed the law still works: `φ = 0`, and the shield goes down.

## 7. The landing burn: the last moment to light the engines

### 7.1 What is predicted

Three stages, in the planet-fixed axes of (2.3), without wind:

1. **The turn**, of a given duration `t_t`, from the present direction `n_0` of the nose
   to `n_1`, opposite to the velocity. A ship that falls on its belly turns by 90°, a
   booster that falls engines first by almost nothing.
2. **The first engines** at a reference throttle, thrust opposite to the velocity, down
   to a switch speed `V_s`.
3. **The second engines**, a smaller set, at their reference throttle, down to the
   touchdown speed `w_T`. Without a switch, `V_s ≤ w_T` and this stage is empty or the only
   one.

Gravity is that of the planet with J2; pressure and density come from the atmosphere at
the altitude of the stage point; the mass falls with the flow of the engines in use:
`ṁ = x ṁ_design`, `F = x F_vac − p_a A_e`, at throttle `x`.

### 7.2 The turn

With `Φ = atan2(|n_0 × n_1|, n_0·n_1)` and `p` the unit vector perpendicular to `n_0`
closest to `n_1`, the nose passes through

```text
n(t) = cos(Φ s) n_0 + sin(Φ s) p,   s = 3τ² − 2τ³,  τ = t/t_t .               (7.1)
```

The cubic is the motion from rest to rest with the least `∫Φ̈² dt`, whose
Euler–Lagrange equation is `Φ'''' = 0`: a fair model of a controlled turn. The force is
(6.1) along the way, and the thrust at a turn throttle along `n`, or none: a ship that
turns by gimbaling has to have its engines lit, and they push it sideways. RK4 with
`N_t` equal steps.

### 7.3 The burn, with the speed as the clock

The burn ends at a known speed but at an unknown time. So the speed is taken as the
independent variable. With `û = u/V`, `G = g(r) − Ω × (Ω × r)` and drag area `A_b`,

```text
a_d = −dV/dt = (F + q A_b)/m − û·G                                          (7.2)
d(ρ⃗, u, m, t)/dς = (u, u̇, −ṁ, 1)/a_d,    ς = V_0 − V .                        (7.3)
```

The Coriolis term is in `u̇` and not in `a_d`: it is perpendicular to `u`. The stage from
`V_0` to `V_s` and the stage from `V_s` to `w_T` each take `N_b` equal RK4 steps, so the
switch lies on the edge of a step and the order of the method is kept; no search for the
end is needed. If `a_d ≤ 0` anywhere, these engines cannot slow the vehicle down at that
speed, and the prediction says so.

If the vehicle is already slower than `w_T`, the height it would stop at is the height
where it is.

### 7.4 The rule

```text
ignite when   h_stop ≤ h_margin   or the burn does not stop the vehicle,
              while descending                                             (7.4)
```

Two margins are named. `h_margin` covers what the prediction does not know in height: the
control period (`w Δt`), a turn that differs from (7.1), a wind. The *reference throttle*
below the greatest one covers what is unknown in thrust: section 8.4 gives the factor by
which a weak engine makes the demand grow. The reference must also lie above the least
throttle by the mass that is burned: at constant acceleration the throttle falls with the
mass.

The rule looks at the height alone. The horizontal distance that the burn covers is an
output: the phase before the burn aims with it (`s_f` in section 5.2, `M` in section 6.4).

## 8. The landing law

### 8.1 Position, velocity and an upright thrust

**System.** (2.2), with `g_s` taken as uniform and `e` as fixed until touchdown. Both are
evaluated again at every call. The target of the law is a point on the vertical of the
site; `ρ⃗` counts from it in this section, and `u_f = −w_f e` is the velocity there.

**The demand.** Among all accelerations that bring `ρ⃗` to zero and `u` to `u_f` after `T`,
take the one with the least

```text
∫₀ᵀ |u̇ − a_f|² / s dt,    s = T − t .                                       (8.1)
```

Deviations from the terminal acceleration `a_f` cost more the closer the ground is, and at
the ground they are ruled out. The two end conditions fix `∫ u̇ dt` and `∫ s u̇ dt`, which are
linear in `u̇`, so the minimum has `(u̇ − a_f)/s = j + ½ q s` with constant vectors `j`, `q`:

```text
u̇ = a_f + j s + ½ q s²                                                      (8.2)
u  = u_f − a_f s − ½ j s² − q s³/6
ρ⃗  = −u_f s + ½ a_f s² + j s³/6 + q s⁴/24 .
```

The path is of fourth degree. With the weight 1 instead of `1/s`, and no `a_f`, the
acceleration would be linear in `s`; that is the problem of Zipfel's (10.106)–(10.115)
extended to the velocity, and it leaves the final thrust direction to chance.

At `s = T` the left sides are the present state. With `J = jT`, `Q = qT²`,

```text
J/6 + Q/24 = A₁ = ρ⃗/T² + u_f/T − ½a_f
J/2 + Q/6  = B₁ = (u_f − u)/T − a_f
J = 24A₁ − 6B₁,   Q = 24B₁ − 72A₁
u̇ = a_f + J + ½Q = a_f − 12A₁ + 6B₁ = a_f − 12ρ⃗/T² − 6(u + u_f)/T .             (8.3)
```

These are the gains of Klumpp's (7), whose `T` is negative.

**An upright vehicle at touchdown** means that thrust alone acts along `e` there:
`a_f = c e + g_s`, with `c > 0` the thrust per mass. What thrust must give now is
`P = u̇ − g_s`:

```text
P = c e − 12ρ⃗/T² − 6(u + u_f)/T .                                            (8.4)
```

Gravity has dropped out. It returns through `c` and `T`, the two numbers that are still
free.

### 8.2 The time to go: level thrust

A rocket engine has a narrow range of thrust, and a landing is cheapest at the greatest
thrust it can use (section 10). So the two free numbers are used to make `|P|` the same at
the beginning, in the middle and at the end of the burn.

`P` is a quadratic in time, and Simpson's rule is exact up to the third degree. Applied to
`P` and to `(T − t)P`,

```text
ā = (1/T)  ∫P dt        = (P_0 + 4P_m + c e)/6 = (u_f − u)/T − g_s
b = (1/T²) ∫(T − t)P dt = (P_0 + 2P_m)/6       = −(ρ⃗ + uT)/T² − ½g_s          (8.5)
```

where the right sides are the end conditions. Hence

```text
P_m = k − ½c e,   k = 3(ā − b),       P_0 = 12b − 6ā + c e                    (8.6)
```

and `P_0` is (8.4) again. `|P_m| = c` is `¾c² + (k·e)c − |k|² = 0`, whose positive root is

```text
c(T) = ⅔ [√((k·e)² + 3|k|²) − k·e] ,    ⅔|k| ≤ c ≤ 2|k| .                    (8.7)
```

The last condition, `|P_0(T)| = c(T)`, is one equation for `T`.

**In a vertical descent** it has the solution

```text
T = 2h/(w + w_f),    c = g + (w² − w_f²)/(2h),    P = c e at all times,          (8.8)
```

since then `b = ½ā` and `P_0 = c e`. The law is a stop at constant deceleration, the one that
the height allows.

**Which root.** For long `T`, `P_0 − c e → −6(u + u_f)/T`, whose vertical part is positive
in a descent: `|P_0| > c`. For short `T`, `|P_0| → 12|ρ⃗|/T²` while `c ≤ 2|k| → 6|ρ⃗|/T²`:
again `|P_0| > c`. Between them `|P_0| < c` in some range of `T`, or nowhere.

- If there is such a range, its long end is taken. In vertical flight its short end is the
  time at which `P_0 = −c e`: a thrust downward.
- If there is none, the site is so far that the thrust now must be the greatest. `T` is then
  where `|P_0|/c` is least. As the flight goes on the ratio falls to one and the first rule
  takes over. At the change both rules give the same `T`.

**How it is solved.** The mean speed suggests `T_0 = 2|ρ⃗|/(|u| + |u_f|)`, which is exact in
vertical flight. `1/T` goes from `1/(4T_0)` to `4/T_0` in `N_s` steps of equal ratio; the
first step with `|P_0| ≤ c` is halved `N_r` times; without one, a golden-section search of
`N_r` steps runs in the two intervals next to the least ratio. If the first point already
has `|P_0| ≤ c`, which needs a vehicle that rises, `T = 4T_0`.

### 8.3 In the loop

`T` is computed again at every call. In vertical flight (8.8) counts down with the clock.
With `s` the time to go, an error `ε` of the path obeys `ε̈ = −12ε/s² − 6ε̇/s`, or, with
`ε̇ = −dε/ds`,

```text
ε_ss − 6ε_s/s + 12ε/s² = D,     ε = C₃ s³ + C₄ s⁴ + ½D s² ,                    (8.9)
```

with a constant disturbance `D`. Position and velocity errors vanish even with the
disturbance: the exponents are the roots of `n² − 7n + 12`. The demand made by the
`C₃`, `C₄` terms goes to zero like `s`, and that of the `D` term is zero throughout, so the
thrust is upright at the end in all cases.

### 8.4 An engine that is weaker or stronger than thought

Let the thrust be `(1 + η)` times the demand, in vertical flight with `w_f = 0`. With
`P = g + w²/(2h)` from (8.8), `w² = 2h(P − g)` and
`d(w²)/dh = 2(1 + η)P − 2g`, so `h dP/dh = ηP`:

```text
P = P_start (h/h_start)^η .                                                  (8.10)
```

A thrust that is 3 percent low makes the demand grow by 15 percent until the height has
fallen to one hundredth, by 6 percent until it has fallen to a seventh. The law corrects the
error in time, but it pays at the end. That sets the reserve between the reference throttle
of section 7 and the greatest throttle. The growth stops where section 8.7 takes over.

### 8.5 The share of the drag

Drag helps at the start of the burn and not at the end. If the law leaves it out, the
thrust falls through the burn; if it subtracts the present drag from the demand, the thrust
starts too low and has to rise. The right share follows from the vertical stop with
constant density and *constant* thrust `P_T` per mass, with `κ = ρA_b/(2m)`:

```text
d(w²)/dh = 2(P_T − g) + 2κw²,  w(0) = 0   →   P_T = g + κw²/(e^X − 1),  X = 2κh  (8.11)
```

Without drag the level is `c = g + w²/(2h) = g + κw²/X`. The difference is a share of the
present drag deceleration `κw²`:

```text
c − P_T = λ(X) κw²,     λ(X) = 1/X − 1/(e^X − 1) = ½ − X/12 + X³/720 − …         (8.12)
```

`λ` falls from ½ to `1/X`. So the thrust to ask for is

```text
P_T = P − λ(X) a_D,    a_D = −(q A_b/m) v̂,   X = ρA_b L/m = 2q A_b L/(m V²)        (8.13)
```

with `L = |ρ⃗|` for the distance to go. In vertical flight with constant density it gives
constant thrust exactly; elsewhere it is an estimate that the next call corrects.
Below `X = 0.01` the series is used, because the two terms cancel.

### 8.6 Two sets of engines: the gate

The first engines stop the vehicle down to the switch speed `V_s`; the second set takes it to
the ground. At its reference throttle that set gives a thrust `P₂` per mass, and stops from
`V_s` within

```text
h_g = (V_s² − w_T²)/(2(P₂ − g)) .                                             (8.14)
```

While the first engines burn, the target of the law is the *gate*: the height `h_g`, the
speed of descent `w_f = V_s`, no horizontal speed. Afterwards it is the site, with
`w_f = w_T`. `h_g` uses the present mass; the mass at the switch is smaller and `P₂` larger, so
the gate comes down as the flight goes on and is on the safe side until then. The switch
comes when the speed has fallen to `V_s` or the gate is reached; it is made once and kept in
memory. It also comes early, when the demand is below the least thrust of the first set and the
second set can stop from here: `h ≥ (w² − w_T²)/(2(P₂ − g))`. If `P₂ ≤ g` the second set cannot
stop anything, and there is no gate and no switch.

### 8.7 The last seconds

The gains `12/T²` and `6/T` grow without bound. The attitude of a tall vehicle cannot follow,
so below a time to go `T_m` the law changes, once per target, and keeps in memory the
deceleration at the change:

```text
a_r = (w² − w_f²)/(2(h − h_f)),  not below 0
w_r(h) = √(w_f² + 2a_r (h − h_f))
P·e  = −g_s·e + a_r + (3/T_m)(w − w_r)                                        (8.15)
P_h  = −g_s,h − 12ρ⃗_h/T_m² − 6u_h/T_m .                                       (8.16)
```

The vertical part follows the parabola on which (8.8) was flying, so nothing jumps. Unlike
(8.4) with `T` held, it does not come to rest above the ground: that has an equilibrium at
`h = ½w_T T_m`, where it would hover. The horizontal part is (8.4) with `T = T_m`, a damped
oscillator with

```text
ω = √12/T_m,   ζ = √3/2,   poles (−3 ± i√3)/T_m .                             (8.17)
```

The phase lasts `T_m`, since a constant deceleration takes `2h/(w + w_f)`. In that time an
offset `X` and a speed `U` become

```text
X' = e⁻³[(cos√3 + √3 sin√3) X + (sin√3/√3) U T_m] = 0.0771 X + 0.0284 U T_m
U' = −e⁻³[4√3 sin√3 X/T_m + (√3 sin√3 − cos√3) U] = −0.340 X/T_m − 0.0931 U .     (8.18)
```

The gain on the speed error in (8.15) has the same rate `3/T_m`. So `T_m` is the one number to
choose, from the attitude loop: `√12/T_m` must stay well below its bandwidth. A thrust that is
short by `ηP` leaves a speed error of `ηP T_m/3` at the ground.

### 8.8 The limits

**Tilt.** The angle between thrust and vertical may not exceed

```text
Θ = min(Θ_max, Θ_T + Θ̇ T_g)                                                 (8.19)
```

with `T_g` the time to touchdown: that to the gate plus `2h_g/(V_s + w_T)` before the switch.
The cone closes at a rate that the attitude can follow and leaves `Θ_T` at touchdown.

**Thrust.** The engines give between `a_min` and `a_max`, from `F = x F_vac − p_a A_e` at the
least and greatest throttle. The vertical part comes first, because a landing beside the site
is better than a crash on it:

```text
P_z' = P·e, held within [a_min cos Θ, a_max]
P_h' = P_h, no longer than min(P_z' tan Θ, √(a_max² − P_z'²))
if |P'| < a_min:  P_z' = √(a_min² − |P_h'|²)                                   (8.20)
```

The last line is the excess thrust that cannot be avoided. It goes into the vertical, where
it stops the vehicle too early, rather than into the horizontal, where it would push it away.

**When the demand is below the least thrust,** and no smaller set can take over, the engines
stay at the least throttle. If `a_min > g` the vehicle comes to rest at the height

```text
h_s = h − w²/(2(a_min − g))                                                   (8.21)
```

and would rise. Thrust against the motion takes energy out as long as the vehicle falls, so
the engines are cut off at `w = 0`, not before. From there it falls and meets the ground with
`√(2 g h_s)`. The command says that the demand was below the least thrust, so that the caller
sees it long before. If `a_min < g` the vehicle goes on down and nothing is lost.

**When the demand is above the greatest thrust,** the engines give what they can, and the
command says so.

### 8.9 Attitude and throttle

The nose turns to the direction of `P'` by the shortest way, which does not roll the vehicle:

```text
q_c = normalized(1 + x̂·n, x̂ × n) ⊗ q ,                                       (8.22)
```

with `x̂` the present direction of the nose and `n = P'/|P'|`. For `n = −x̂` the turn is made
about the body's `y` axis. From the belly-flop the nose goes up and the shield ends facing the
way the nose pointed.

While the angle between the nose and `n` exceeds an alignment angle `ψ_a`, the body is still
turning, and thrust along the axis does not do what the law wants. The throttle is then the
one that section 7.2 assumed for the turn, zero for engines that are lit after it. Otherwise
it is `throttle_for_thrust(m|P'|, p_a)`. A throttle of zero means that the engines are off.

At or below the height of the site, and after a cut-off, the engines are off and the command
is the upright attitude.

## 9. How far the site may lie from the predicted point

Section 7 predicts where a burn against the velocity comes down. Let the site lie a
horizontal distance `D` from that point in the direction `d̂`. The law of section 8 then flies
(8.9) with `ε(T) = D`, `ε̇(T) = 0`:

```text
ε = D (4s³/T³ − 3s⁴/T⁴),    ε̈ = (D/T²)(24 s/T − 36 s²/T²) .                    (9.1)
```

The greatest demand is the first, `12D/T²` toward the site; at a third of the time there is a
second one of `4D/T²` the other way. Let `P_n` be the thrust per mass of the predicted burn at
its beginning. The horizontal acceleration `A` that can be added to it in the direction `d̂` is
limited by the engines and by the tilt,

```text
|P_n + A d̂| ≤ a_max            A = −P_n·d̂ + √((P_n·d̂)² + a_max² − |P_n|²)
|P_n,h + A d̂| ≤ (P_n·e) tan Θ   A = −P_n·d̂ + √((P_n·d̂)² + (P_n·e)² tan²Θ − |P_n,h|²)   (9.2)
```

and the smaller one counts; it is zero when `P_n` itself is beyond a limit. So

```text
D_law = A T²/12     reached without touching a limit                           (9.3)
D_max = A T²/4      reached by no law in this time                             (9.4)
```

The second is the greatest displacement from rest to rest: `∫₀ᵀ ε̈ dt = 0` lets
`D = ∫(T − t) ε̈ dt = ∫(½T − t) ε̈ dt ≤ A ∫|½T − t| dt = ¼AT²`, reached by full acceleration one
way and then the other. `a_max` is taken at the mass at ignition. It grows as the mass falls,
so (9.3) is on the safe side. (9.4) holds for the predicted burn time; a flight that takes
longer goes further, if it has the height for it.

## 10. The cheapest vertical landing

A bound for the tests. Vertical flight in vacuum, uniform `g`, exhaust velocity `v_e`, thrust
anywhere between zero and `F = ṁ v_e`, from height `h_0` and speed of descent `w_0` to rest on
the ground at `t_f`. Integrating `ẇ = g − ṁ v_e/m`,

```text
v_e ln(m_0/m_f) = w_0 + g t_f .                                               (10.1)
```

The propellant depends on the flight time alone: the cheapest landing is the fastest. That is
free fall as long as possible, then full thrust. With the burn time `t_b = (m_0 − m_f)/ṁ` and
the state `h_1`, `w_1` at ignition,

```text
w_1 = v_e ln(m_0/m_f) − g t_b
h_1 = w_1 t_b + ½g t_b² − (v_e/ṁ)[(m_0 − m_f) − m_f ln(m_0/m_f)]
w_1² = w_0² + 2g(h_0 − h_1)                                                   (10.2)
```

The first two are Wie's (4.9) and (4.10) read from the ground upward; the last bracket is
`∫(t_b − t) ṁ/(m_0 − ṁt) dt` times `ṁ`. `h_1` and `w_1` grow with `m_0 − m_f`, so (10.2) has one
root, found by bisection. No throttle history can burn less. Guidance at a lower reference
throttle must burn more, and approaches the bound as the reference approaches the greatest
throttle.

## 11. Named constants

| Name | Value | Where | Why |
|---|---|---|---|
| `AIR_HEAT_TRANSFER_COEFFICIENT` | 0.1113 kg s⁻¹ m^(−3/2) atm^(−1/2) | 4.2 | TR R-376, Table II |
| `CARBON_DIOXIDE_HEAT_TRANSFER_COEFFICIENT` | 0.1210, same unit | 4.2 | TR R-376, Table II |
| `STANDARD_ATMOSPHERE` | 101 325 Pa | 4.2 | the atm of TR R-376 (p. 3) |
| `PREDICTION_STEPS` `N` | 200 | 5.1 | numerical choice; tested against a finer integration |
| `SPEED_STEPS` `N_V` | 120 | 5.1 | numerical choice, leaves 80 steps for the coast |
| `LONGEST_STEP` `Δt_c` | 10 s | 5.1 | a quarter of the time in which the density grows by `e` at the start of a shallow entry |
| `CORRECTIONS` `N_c` | 3 | 5.3 | numerical choice |
| `FIRST_CORRECTION` | 0.1 | 5.3 | first step of `cos σ` without a slope |
| `TURN_STEPS`, `BURN_STEPS` | 16, 16 | 7.2, 7.3 | numerical choice; tested by order of convergence |
| `SCAN_INTERVALS` `N_s` | 48 | 8.2 | steps of 6 percent in `1/T` |
| `SCAN_RANGE` | 4 | 8.2 | `T` between `T_0/4` and `4T_0` |
| `REFINEMENTS` `N_r` | 40 | 8.2 | 6 percent halved 40 times is below rounding |
| `SERIES_LIMIT` | 0.01 | 8.5 | below it the series of `λ` is exact to rounding |

## 12. Interface

`T: RealField` in Rust, `std::floating_point Field` in C++. `N` is the capacity of a table.

```rust
// lift_and_drag, landing_site, crossflow_drag
LiftAndDrag<T, N>::new(mach, lift, drag)          // m^2/kg against Mach number
LandingSite<T> { position, up }                    // planet-fixed; ::new(planet, geodetic)
site_motion(planet, site, time) -> SiteMotion<T>   // position, velocity, up, inertial
relative_state(planet, site, navigation) -> RelativeState<T>
CrossflowDrag<T> { broadside_area, axial_area }    // force(density, axis, air_velocity), (6.1)

// entry_corridor: section 4
// entry_prediction: sections 3 and 5.1
// entry_guidance: section 5
// belly_flop: section 6
// landing_burn: section 7
// landing_guidance: section 8
// divert_reach: section 9
```

## 13. Tests that follow from the mathematics

1. **Relative motion.** (2.4) against the distance to the sphere computed in the plane; the
   relative acceleration (2.2) against differences of an integrated inertial path.
2. **Entry equation.** (3.3) along a banked flight over a rotating, oblate planet: the energy
   lost equals the work of the drag. Lift perpendicular to the velocity; bank to the right.
3. **Closed forms against integration.** Range, time and heat load of a glide, (4.7)–(4.9);
   ballistic entry, (4.11), with the greatest deceleration and where it is.
4. **Limits.** At each density of (4.1)–(4.3) the quantity it bounds has its limit value.
5. **Predictor.** Order of convergence; range increases with `cos σ`, on Earth and on Mars;
   a finer integration gives the same range.
6. **Entry guidance.** Range and cross-range at the end of closed-loop flights with wrong
   density, lift and drag; the number of reversals below (5.6); hysteresis.
7. **Belly-flop.** (6.2), (6.5) and the steady glide against integration of (6.1); the double
   pole of (6.7); the site reached from a grid of offsets and winds.
8. **Burn prediction.** Against (10.2) in vacuum; against (8.11) with drag; order of
   convergence, with the switch of engines and with the turn.
9. **Landing law.** (8.4) reaches position, velocity and an upright thrust; (8.7) by
   evaluating the path; (8.8); the exponents of (8.9); the power law (8.10); (8.12); (8.18).
10. **Propellant.** No landing burns less than (10.2); the excess shrinks as the reference
    throttle approaches the greatest one.
11. **Reach.** Sites at (9.3) are reached without a limit; sites beyond (9.4) are missed.
12. **Whole landings**, over grids of initial states, thrust errors, winds and velocity
    errors, on Earth and on Mars, supersonic ignition included: speed and miss at touchdown,
    with the worst case stated.
13. **Symmetry.** Turning the inertial frame about the spin axis, with the clock moved
    accordingly, turns every command and changes nothing else. The laws that do not know the
    planet allow any rotation.
14. **Degenerate inputs.** At the site, rising, at zero airspeed, unable to stop, above and
    below the throttle range.

## 14. Not modeled

- Wind in the predictions of sections 5 and 7. The laws see the real air-relative velocity.
- The potential-flow part of the normal force (6.1), and lift of the body during the burn.
- Start-up of the engines. A delay can be put into the turn time.
- An estimate of density or thrust errors from accelerometers. The laws correct such errors
  through position and velocity only; section 8.4 shows the price.
- Obstacles, a slope of the ground, a glide-slope constraint. The law may approach low when
  it starts low.
- Single precision for the landing: an inertial position has a resolution of 0.5 m in 32 bits.

## 15. Errors and doubts found in the sources

- **Zipfel (10.110)**, in our scan: the first entry of `Φ₁₂` reads `t²/(6r)`. By dimensions
  and by integration it is `t³/(6r)`. The last two rows, `[0 0 I 0]` and `[0 0 −It I]`, are
  printed as one row `[0 0 I I]`. The results (10.114), (10.115) are right: they follow from the
  corrected matrix.
- **Zipfel (10.115)** meets a position only. Used for a landing, it arrives with whatever
  speed is left. The text does not claim otherwise.
- **TR R-376** prints the unit of `K` as kg/(s m^(3/2) atm^(1/2)). A constant quoted for
  `q̇ = k√(ρ/R_n)V³` in SI differs from it by the factor `1/(2√101325)`; the two are easily
  confused.
- **NTRS 20190001192** and **20200000240** state that a time to go has no intuitive or optimal
  choice. For their law, which leaves the terminal thrust to the user, that is so. Section 8.2
  fixes it by a property of the thrust history instead.

## References on the web (accessed 2026-12-25)

- H. J. Allen, A. J. Eggers, *A Study of the Motion and Aerodynamic Heating of Ballistic
  Missiles Entering the Earth's Atmosphere at High Supersonic Speeds*, NACA TR 1381,
  https://ntrs.nasa.gov/citations/19930091020
- A. J. Eggers, H. J. Allen, S. E. Neice, *A Comparative Analysis of the Performance of
  Long-Range Hypervelocity Vehicles*, NACA TR 1382,
  https://ntrs.nasa.gov/citations/19930092363
- K. Sutton, R. A. Graves, *A General Stagnation-Point Convective-Heating Equation for
  Arbitrary Gas Mixtures*, NASA TR R-376, https://ntrs.nasa.gov/citations/19720003329
- L. H. Jorgensen, *Prediction of Static Aerodynamic Characteristics for Slender Bodies Alone
  and With Lifting Surfaces to Very High Angles of Attack*, NASA TR R-474,
  https://ntrs.nasa.gov/citations/19770026166
- A. R. Klumpp, *Apollo Lunar-Descent Guidance*, MIT Charles Stark Draper Laboratory R-695,
  1971, https://www.ibiblio.org/apollo/Documents/Apollo%20Lunar%20Descent%20Guidance.pdf
- *MCC Level C Formulation Requirements: Entry Guidance and Entry Autopilot*, NASA
  JSC-16516 (80-FM-24), 1980, https://ntrs.nasa.gov/citations/19800016873
- W. R. Johnson, P. Lu, S. J. Stachowiak, *Automated Re-entry System using FNPEG*,
  https://ntrs.nasa.gov/citations/20160014029
- B. Johnson, P. Lu, C. Cerimele, *Mid-Lift-to-Drag Ratio Rigid Vehicle 6-DoF EDL
  Performance Using Tunable Apollo Powered Guidance*,
  https://ntrs.nasa.gov/citations/20190001192
- B. J. Johnson, R. R. Sostaric, P. Lu, *Mid Lift-to-Drag Ratio Rigid Vehicle 6-DoF
  Performance for Human Mars Entry, Descent, and Landing: A Fractional Polynomial Powered
  Descent Guidance Approach*, https://ntrs.nasa.gov/citations/20200000240
- R. A. Lugo, R. W. Powell and others, *Overview of a Generalized Numerical
  Predictor-Corrector Targeting Guidance with Application to Human-Scale Mars Entry, Descent,
  and Landing*, https://ntrs.nasa.gov/citations/20200002904
- *Mars Fact Sheet*, NASA, https://nssdc.gsfc.nasa.gov/planetary/factsheet/marsfact.html
  (surface pressure, temperature, scale height and composition for the tests)
