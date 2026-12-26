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
   Here the time to go follows from one demand: the vertical thrust shall be
   constant to the end (section 8.2). Rocket engines have a narrow throttle
   range, and at constant deceleration the landing is close to the cheapest
   one.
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
| c | vertical thrust per mass at touchdown, and during the whole burn | m/s² |
| w_T, w_f | speed of descent at touchdown, and at the target of the law | m/s |
| x, u | horizontal vector from the vehicle to the point aimed at, horizontal velocity (section 8) | m, m/s |
| Θ, Θ̇ | greatest tilt of the thrust from the vertical, and the rate at which it may change | rad, rad/s |
| j | rate at which a tilting vehicle changes its thrust per mass | m/s³ |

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

**Which velocity the laws use.** The position (2.1) and the velocity `u_p`, the one over the ground
under the vehicle. Only this one has the rate of the height (2.4) as its vertical part, and only this
one is what the legs feel at touchdown. For a site `d` away the other is wrong by `Ωd`, 1.4 m/s at
20 km, and a law whose speed of descent is not the rate of its height hovers above the ground or
drops onto it. The price is the term `Ω × u_p` in the acceleration, 0.05 m/s² at 640 m/s, which the
laws of sections 6 and 8 leave to the feedback; it goes to zero with the speed.

### 2.3 Height above the site

The tangent plane is too low far from the site: at 10 km on Mars the ground has
fallen away by 15 m. The height above the sphere that touches the horizontal
plane of the site, with radius `R = |r_s|`, `z = e·ρ⃗` and `b² = |ρ⃗|² − z²`, is

```text
h = √((R + z)² + b²) − R = (2 R z + |ρ⃗|²) / (√((R + z)² + b²) + R) .     (2.4)
```

The second form does not subtract two numbers of the size of the planet. The
ellipsoid differs from this sphere by the difference of their curvatures, a
fraction of the order of twice the flattening of the 15 m: up to 0.2 m at 10 km on
Mars, and 0.002 m at 1 km.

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
integrator and the tables at once. (`gravitational_potential` of the library is
`−U`: positive, and largest near the planet.)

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
and a passenger feel, in units of `g_0 = 9.80665 m/s²` on every planet.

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
`x = cos σ`, held for the rest of the entry except where the limits of section 5.4
ask for more lift: at the beginning of every step the predictor takes the greater of
`x` and `x_l` of (5.3) for that step. A seventh component integrates the heat flux (4.4).

The step is chosen from the drag, so that each step loses the same fraction of
the speed, and is limited where there is no drag:

```text
Δt = min(Δt_c, Δh_c/|ḣ|, ε V/(½ρV² d)),    ε = ln(V_now/V_end)/N_V .         (5.1)
```

`N_V` steps would bring the speed down to `V_end` if drag were alone; the rest of
the `N` steps is for the coast. The bound on the change of altitude matters in
steep entries: the drag at the beginning of a step says nothing about its end when
the density grows tenfold in between. Without it a body that enters at 7 km/s and
40° had lost 0.5 percent too much speed at 15 km, by (4.11); with it the two agree to
0.05 percent. The constants are in section 11. Steps of constant time spend most
of their number where nothing happens (NTRS 20160014029).

The flight ends in one of four ways:

- the speed reaches `V_end`: the last step is cut by linear interpolation in the
  speed;
- the altitude falls below a floor first, by linear interpolation in the altitude.
  This is a flight that is too short; its range is taken where it ends, by which the
  range stays a continuous function of `x`;
- it is above a ceiling and climbs: it has skipped out;
- the steps are used up: it is too long.

If both of the first two happen in one step, the earlier one counts. The last two
have no range. They count as *too long*, whatever ground they covered.

**The property the corrector relies on:** the range is an increasing function of
`x` for every flight that ends by the first two ways, and flights that skip lie
above all of those. For the glide this is (4.7). In general it is an observation
from integrations over the whole interval, which the tests repeat for Earth and
for Mars, with the rule of section 5.4 and without it.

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
fixed number `N_c` of predictions, starting from the solution and the slope of the
last update:

```text
lower, upper = x_lo, x_hi;   x = memory.x, held within them;   slope = memory.slope
for i = 1 … N_c:
  f = range error of x                    (none when the flight has no range)
  f > 0:  upper = x, skips = false
  f ≤ 0:  lower = x
  none:   upper = x, skips = true
  if f and an earlier f exist, |x − x_earlier| > δ/2 and Δf/Δx > 0:   slope = Δf/Δx
  if f exists:  size = |f|/slope, or 0.1 while the slope is unknown (zero)
                size = max(size, δ) unless i = N_c
                next = x − size if f > 0, otherwise x + size
  else:         next = ½(lower + upper)
  x = lower              if next ≤ lower
      next               if lower < next < upper
      ½(lower + upper)   if next ≥ upper and skips
      upper              if next ≥ upper otherwise
memory.x = x,  memory.slope = slope
```

After the last prediction `x` still moves once, so three predictions make three
corrections. The interval guards the secant: a target out of reach drives `x` to its
limit and leaves it there. The middle is taken only against a flight without a range,
which gives no number to interpolate with.

`δ` is the least distance between two predictions of an update. The slope of the range
falls by a factor of a hundred during an entry, as `y²` in (4.7). A corrector that has
converged would predict the same `x` again and again, never see the slope change, and
near the end divide by one that is much too steep. The price of `δ` is that the
solution carries the error of a secant over `δ`, about `10⁻⁴` in `x`.

A solution is wanted at every update, not at the first: the state changes little
between updates, so the iteration goes on where it stopped, as in all published
predictor-correctors.

### 5.4 The limits and the floor

(4.6) is a statement about a glide. A vehicle on its way down needs time to stop
sinking, so a law that waits for the limit comes too late, and one that applies (4.6) in
thin air asks for full lift all the time, because no lift balances the weight there. What is
wanted is that the altitude *approaches* the lowest one that is allowed and does not pass it.

Let `y` be the height above that altitude. In air with the local scale height
`H = p_a/(ρ g)` the altitude at which the density would be `ρ_max(V)`, the least of
(4.1)–(4.3), lies `y = H ln(ρ_max(V)/ρ)` below the vehicle. Let `y` obey at least the
equation of a critically damped oscillator with a time constant `τ_l`,

```text
ÿ ≥ −(2ẏ + y/τ_l)/τ_l .
```

With equality, `y = [y_0 + (ẏ_0 + y_0/τ_l) t] e^(−t/τ_l)`, which never becomes negative when
`−ẏ_0 ≤ y_0/τ_l`. The altitude changes at `ḣ = n̂·v⃗`, with `n̂` the normal of the ellipsoid;
the ground moves at right angles to it, so the inertial velocity will do. (The direction from the
planet's centre will not: at 7.5 km/s it is wrong by up to 25 m/s on Earth and 44 m/s on Mars.) The
vertical part of (3.1), with `v_h` the horizontal part of the inertial velocity, `L = ½ρV² l` and
`D = ½ρV² d`, is

```text
ḧ = L x cos γ − D sin γ − g + v_h²/r .
```

While the vehicle sinks, what the inclination adds to the level case is
`D sin|γ| − L x (1 − cos γ)`, which is upward as long as `d/l > x tan(|γ|/2)`: always for
`l/d = 0.4`. It is gone when the path levels out, which is where the limit is met. So the rule
does not count on it, and what it adds makes `ÿ` greater than required, as the inequality
allows. (A rule that counted on it let a dive on Mars go 1.2 km deeper.) The command has to satisfy

```text
x ≥ x_l = [g − v_h²/r − (2ẏ + y/τ_l)/τ_l] / (½ρV² l) .                       (5.3)
```

High above the limit the term in `y` makes the bound negative and it does nothing. At rest
at the limit, `y = ẏ = 0`, it is (4.6).

**The limits move.** `ρ_max ∝ V^(−n)` with `n = 2` for (4.1), (4.2) and `n = 6` for (4.3), and
the speed falls, `V̇ = −a_V` with `a_V = D + g sin γ`. So `ẏ = ḣ + n H a_V/V`: the altitude that is
allowed sinks, by 270 m/s for 3 g at 1500 m/s and `H = 7 km`. A law that takes it as fixed
holds the vehicle up too early and makes the flight too long. The term need not be split by
`n`. Since `ln ρ_max(V e^(−a)) = ln ρ_max(V) + n a`,

```text
2ẏ + y/τ_l = 2ḣ + y'/τ_l,   y' = H ln[ρ_max(V e^(−2τ_l a_V/V))/ρ] :          (5.4)
```

the limits are evaluated at the speed that is left after two time constants, and the climb
rate `ḣ` stands for `ẏ`. The derivative of `a_V/V` itself is dropped. While the density grows faster than
the speed falls, `a_V/V` grows and the allowed altitude runs away faster still: that error is on the safe side.

**The floor.** The altitude `h_min` below which the predictor counts a flight as fallen short is
a limit too, one that does not move: `y'` in (5.4) is the smaller of itself and `h − h_min`.

The command is `x`, or `x_l` when that is greater, but no more than `cos σ_min`. The memory
keeps `x`.

**The predictor flies by the same rule.** Otherwise it promises dives that the law will not fly. With a
predictor that did not know the rule, the entries at 7 km/s to Mars of section 13 ended up to 19 km too far; with
one that does, 2 km. The bound is held over a step, so this part of a prediction is of first order in the step: with an
eighth of the steps the end of a full dive moves by 0.7 to 3.7 km. The corrections of the following
updates remove that.

**What the rule cannot do.** It begins to act at `y = 2|ẏ|τ_l`. From there
`y = |ẏ_0| τ_l (2 + s) e^(−s)` with `s = t/τ_l`, and the acceleration it asks for has its
maximum at `s = 1`:

```text
greatest ÿ = |ẏ_0|/(e τ_l),   so   τ_l ≥ |ẏ_0|/(e a_l) ,
```

with `a_l` the net upward acceleration that the lift can give. The body has to roll the lift
upward before that, so `τ_l` should not be shorter than the roll takes: a body that needed 24 s passed a limit
on the heat flux by 5 percent with `τ_l = 15 s` and kept it with 20 s. A longer `τ_l` acts earlier and keeps a
greater distance, 3.0 g instead of 3.6 g under a limit of 4 g with 35 s instead of 20 s. In the thin air of
Mars `a_l` is small: a dive at 370 m/s that
is stopped with 5 m/s² needs `τ_l ≥ 27 s`, or a floor that lies well above the ground. And a
limit that is tighter than a glide allows cannot be kept: at low speed the lift must carry the
weight, so `n_max ≥ (g/g_0) √(1 + d²/l²)/cos σ_min`, 2.9 for `l/d = 0.38` and
`σ_min = 0.2`.

### 5.5 The sign of the bank angle

The ground track runs along the great circle through `p̂_0` in the direction of
`V⃗`; its unit normal `V⃗ × p̂_0/|V⃗ × p̂_0|` points to the right. The site lies to the
right of the track by the angle

```text
χ = arcsin(p̂_s · (V⃗ × p̂_0)/|V⃗ × p̂_0|) .                                   (5.5)
```

A path within `10⁻⁶` rad of the vertical has no track, and `χ = 0`: the cross product is
rounding error there. With a corridor of half-width `b(V)` in metres,

```text
|r_s| χ > b(V):  bank to the right     |r_s| χ < −b(V):  bank to the left
otherwise:       keep the sign                                             (5.6)
```

The sign is the memory of the law. Before the first call there is none, and the side of
the site is taken. The corridor is the hysteresis: after a reversal the site has to move
across the corridor before the next one.

**How many reversals.** The lift turns the heading at `½ρV l sin σ`, and
`dV = −½ρV²d dt`, so `dψ = (l/d) sin σ dV/V`. A heading change `dψ` moves the site
sideways by `s dψ` at a range `s` to go. With (4.7) down to `y₁ = 0`,
`s = ½λ_L r ln[1/(1 − y²)]`, the whole cross-range that the lift can make is

```text
C(y₀) = (l/d) sin σ ∫ s dV/V = ⅛ (l/d)² sin 2σ · r · Li₂(y₀²),
Li₂(z) = Σ z^n/n² ,                                                        (5.7)
```

because `∫₀ ln[1/(1 − y²)] dy/y = ½ Li₂(y²)`. For entry at circular speed
`Li₂(1) = π²/6` gives `(π²/48)(l/d)² sin 2σ · r`. Integration of the turning great circle
(SciPy, outside the repository) gives the same to 0.03 percent for `l/d = 0.05` and 1 to 3
percent less for `l/d = 0.4`, where the turn is no longer small. Between two reversals the site
crosses the corridor, so `n` reversals need `Σ (b_i + b_{i+1}) ≤ C`, and

```text
n ≤ 1 + C/(2 b_min),                                                       (5.8)
n ≈ 1 + ½ ∫ dC/b(V) .                                                      (5.9)
```

(5.9) counts each crossing at the width of its own speed and is the way to choose the
corridor. A corridor that is a fixed part `β` of what is left, `b = β C(V)`, gives
`1 + ln(C_0/C_end)/(2β)` reversals and leaves a miss of the order of `β C_end`. The corridor of
the tests, 60 km at 8 km/s down to 1 km at 0.7 km/s, gives 4.5 by (5.9) on Earth and 6.5 on
Mars at `σ = 45°`; the flights make 2 to 6 and 3 to 7.

**What a reversal costs.** A body that rolls at `ω_r` from `−σ` to `σ` over the top takes `2σ/ω_r`, and
its lift points upward by `sin σ/σ` on the average instead of `cos σ`: by 0.64 instead of 0 for
`σ = 90°`. The predictor does not know this. The corrector makes up for it afterwards as long as there is
range left, but near circular speed the range is so sensitive that it may not be able to. Of 200 entries at
7 km/s to Mars with `ω_r = 0.1 rad/s`, two were lifted from 36 to 43 km by one reversal and ended 157 and
176 km too far. With 0.15 rad/s the worst of the 200 was 4 km. The roll rate is a requirement
on the vehicle, not a detail.

### 5.6 The command

The attitude is `attitude_from_wind_angles` with the angle of attack from the table
at the present airspeed, the bank angle `sign · arccos x`, and the direction from
the planet's centre as the vertical. The size of the bank angle is computed again
only after an update period, since the prediction is the expensive part; the sign and the
limits are tested at every call. At or below the end speed the entry is over: the command says
so, and neither size nor sign changes any more. At zero airspeed the present attitude is kept,
because wind angles have no meaning there.

**What it does not know.** The law learns of a wrong lift or drag only from where the vehicle
is, and then has little range left to correct: section 13 gives the price. A vehicle that measures
its lift and drag should scale the table with them before the call; the density of the air can be
scaled in the same way with `with_density_multiplier`.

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

**With a wind from the side.** Let `ĥ` be the horizontal direction of the nose, `V_h` the
horizontal part of the air-relative velocity and `w` its downward part. For small angles
the part of `V⃗` normal to the axis is `−w e + V_h − (V_h·ĥ)ĥ − wθ ĥ`. The force is opposite
to it, and its vertical part carries the weight, so the horizontal acceleration is

```text
A = g θ ĥ − (g/w) [V_h − (V_h·ĥ) ĥ] ,      or, with δ = θ + V_h·ĥ/w,
A + (g/w) V_h = g δ ĥ .                                                     (6.4b)
```

The left side is the whole demand on the lift: the acceleration that is wanted, and what it
takes to hold the vehicle in a wind that pushes it. It has to lie along the axis, so its
direction is the heading, and its size is the tilt relative to the wind times `g`. A
vehicle that wants to stay where it is, `A = 0`, points into or away from the wind and lies
level.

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

Let `M` be the horizontal vector from the point where the vehicle would come down, if it
fell straight from here, to the site. With one response time `τ_c`,

```text
u_d = M/(4τ_c), no longer than w tan δ_max                                 (6.6)
A   = (u_d − u)/τ_c .                                                      (6.7)
```

For an offset `X = −M` this is `Ẍ + Ẋ/τ_c + X/(4τ_c²) = 0`, a double pole at
`−1/(2τ_c)`: the fastest return without overshoot for this inner time constant. The
limit on `u_d` is the steady glide of 6.3, so the law never asks for a speed that the
tilt cannot hold.

**The miss counts from a straight fall.** With the prediction of section 7,

```text
M = −(ρ⃗ + Δ)_h ,                                                           (6.9)
```

where `Δ` is the displacement predicted for the present state *without its horizontal speed*
(relative to the site), turn and burn included. It is not zero: the lift during the turn
carries the vehicle along. If the engines cannot stop the vehicle from here, `Δ = 0`. Leaving
the speed in looks more accurate and is worse: a burn of duration `T_b` carries a drift `u` on by
about `u T_b`, the law then answers to `X + u T_b`, and
`Ẍ + Ẋ(1/τ_c + T_b/(4τ_c²)) + X/(4τ_c²) = 0` has a slow root. For `τ_c = 3 s` and `T_b = 8 s`
it needs 18 s where the straight fall needs 6 s, because the law treats as an error a drift that
it is about to remove itself.

**From the acceleration to the attitude.** Let `ĥ` be the horizontal direction of the
nose as it is now, and `u` and `V_h` the speeds of (6.7) and (6.4b).

```text
θ = arctan(A·ĥ/g)
φ = atan2(V⃗·ĥ, −V⃗·e)       (0 when the vehicle does not fall through the air)
δ = θ + φ, held within ±δ_max;   θ' = δ − φ
nose = cos θ' ĥ_c − sin θ' e,    shield toward the wind                     (6.8)
```

`ĥ_c` is the heading that is asked for: by (6.4b) `±(A + (g/w)V_h)/|A + (g/w)V_h|`, with the
sign that is closer to the present heading, so no turn exceeds 90°. The vector passes through
zero, where its direction means nothing; while it is shorter than `g tan θ_h` the heading in
memory is kept. Before the first call the memory holds the heading of the vehicle. The tilt
uses the *present* heading: while the body still turns, the force has the right sign and no
more than the right size. A law that turns the body to `A` alone, without the term of the wind,
drifts with a wind from the side.

At zero airspeed the law still works: `φ = 0`, the term of the wind is left out, and the shield
goes down.

### 6.5 A body whose force leans, and that cannot fall straight

Sections 6.1 to 6.4 take the force of the air normal to the axis. On a ship with a tapered nose
the potential flow sucks the nose forward, and the force leans from the normal toward the nose by
an angle `ε`. With `D` and `L` along and across the wind and `α` the angle of attack,

```text
arctan(L/D) = 90° − α + ε = δ .                                             (6.10)
```

`δ` is again the tilt of the *force* against the wind, and (6.4), (6.4b) hold with it, because
they only speak of the force. The axis lies behind the force by `ε`: the nose is lowered by
`θ' = δ − φ − ε` instead of `δ − φ`. The surfaces hold `α` only up to some greatest value; with
(6.10) that is a *least* `δ`. When it is above zero, no attitude gives a fall straight down, and
the law of 6.4 stays at its limit and flies past the site.

**The reference is a glide.** Choose a tilt `δ_r` inside the range `[δ_min, δ_max]` and let `t̂`
be the horizontal direction from the vehicle to the site. The law then asks for

```text
u_d = w tan δ_r t̂ + M/(4τ_c), no longer than w tan δ_max                    (6.11)
M   = −(ρ⃗ + Δ_r + h_s tan δ_r t̂)_h                                          (6.12)
```

`Δ_r` is the displacement predicted by section 7 for the present state with the horizontal speed
`w tan δ_r t̂` in place of the one the vehicle has, and `h_s ≥ 0` is the height at which that burn
would stop: it is left to glide through, at `tan δ_r` metres per metre (section 6.3). With
`δ_r = 0` both are (6.6) and (6.9). The offset `X = −M` obeys the same double pole as in 6.4 as long
as the tilt stays inside its range.

**Heading.** The two signs of (6.4b) need a force to both sides. With `δ_min > 0` only one is
left, so the part of the demand along `t̂` is raised to what the body cannot avoid,

```text
B = A + (g/w)V_h;   B ← B + [max(B·t̂, g tan δ_min) − B·t̂] t̂,   ĥ_c = B/|B| .    (6.13)
```

The vehicle turns toward a sideways demand and never around. Where the vehicle is over the site,
`t̂` does not exist and its own heading is taken; a flight that gets there early has failed to
use up its height, and `t̂` turns around under it.

Limits: `δ_min > 0` means the ground speed cannot go below `w tan δ_min`; an overshoot larger
than `(tan δ_r − tan δ_min) h` over the remaining height `h` cannot be removed.

## 7. The landing burn: the last moment to light the engines

### 7.1 What is predicted

Three stages, in the planet-fixed axes of (2.3), without wind:

1. **The turn**, of a given duration `t_t`, from the present direction `n_0` of the nose
   to `n_1`, opposite to the velocity. A ship that falls on its belly turns by 90°, a
   booster that falls engines first by almost nothing.
2. **The first engines** at a reference throttle, thrust opposite to the velocity, down
   to a switch speed `V_s`.
3. **The second engines**, a smaller set, at their reference throttle, down to the
   touchdown speed `w_T`. When `V_s ≤ w_T` there is no switch: the first engines do it all.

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
`N_t` equal steps, which is stable while the drag changes the speed at a rate `ρA_n V/m` below
`2.8 N_t/t_t`. At the terminal speed the rate is `2g/w_t`, 0.3 per second against a limit of 11 for a turn of
4 s. A light body far above its terminal speed can break the integration; the prediction then has no finite
height and counts as one that does not stop.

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
below the greatest one covers what is unknown in thrust: section 8.5 gives the factor by
which a weak engine makes the demand grow. The reference must also lie above the least
throttle by the mass that is burned: at constant acceleration the throttle falls with the
mass.

The rule looks at the height alone. The horizontal distance that the burn covers is an
output: the phase before the burn aims with it (`s_f` in section 5.2, `M` in section 6.4).
Whether the tanks hold the propellant that the prediction burns is for the caller to check.

**A turn on lit engines** pushes the vehicle sideways, 30 m/s for a turn of 4 s with 40 percent
of three engines that give 5 g at full thrust. The prediction carries that speed on into the
burn, against the motion, at whatever tilt that takes; the law of section 8 has a tilt limit. If
that is less than the prediction needs, the vehicle comes down beside the site. A larger limit or a
larger margin avoids it.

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

### 8.2 The time to go: constant vertical thrust

A rocket engine has a narrow range of thrust, and a landing is cheapest at the greatest
thrust it can use (section 10). So the two free numbers are used to keep the vertical part of the
thrust the same from now to the end. With `h` the height above the target and `w` the speed of
descent, the stop at constant deceleration takes

```text
T = 2h/(w + w_f),    a = (w² − w_f²)/(2h),    c = g + a ,                     (8.5)
```

with `g = −g_s·e`. Then the vertical part of (8.4) is
`c − 12h/T² + 6(w + w_f)/T = c`: now and, because the law plans again from a state on the same
parabola, at all times. `a` is negative when the vehicle is slower than `w_f`: it is let go. A vehicle
that rises is taken as one at rest, `w = 0`, which gives a finite `T` for every state above the
target. At or below the target `T = a = 0`.

The horizontal part follows with this `T`. Let `x` be the horizontal vector from the vehicle to the
point it aims at and `u` its horizontal velocity:

```text
P_h = 12x/T² − 6u/T .                                                       (8.6)
```

*An alternative that was tried and dropped:* `T` and `c` such that the *size* of the thrust is the
same at the beginning, in the middle and at the end. It gives a flatter thrust when nothing limits
it. But it plans to stop with less than `c` in the vertical while the thrust leans, and to make up
for it later. When the tilt limit cuts the horizontal part, the vertical part stays short, and the
vehicle arrives too fast.

### 8.3 The shape of the horizontal thrust

With `σ = s/T` from 1 now to 0 at the end, (8.2) and (8.3) give the horizontal thrust that is
still to come:

```text
P_h(σ) = σ [(6u/T − 24x/T²) + σ (36x/T² − 12u/T)]                             (8.7)
now       12x/T² − 6u/T        halfway   −3x/T²        end   0
its rate now, in time          18u/T² − 48x/T³ .
```

A vehicle that brakes a horizontal speed `u` covers ground doing so. The point that asks least of
the engines lies ahead of it, at `x = βuT`. There `P_h = (u/T) σ [(6 − 24β) + σ(36β − 12)]`, which
has a greatest value of `¾(4β − 1)²/(3β − 1)` in units of `u/T`, least at `β = 5/12` with `4/3`.
The law uses

```text
x_n = 0.4 u T :     P_h = −1.2 u/T now and halfway,  −1.35 u/T at a quarter of the burn, (8.8)
```

which is within 1.3 percent of the least and starts at the value it has in the middle. `x_n` is the
*natural point* of a landing: where the flight before the burn should put the site, and from where
section 9 counts. `natural_displacement` returns it, with the `T` to the present target of section 8.7.

### 8.4 A site that is too far

(8.6) aimed at a site out of reach asks for more than the limits allow, leans at the limit to the
end, and hits the ground at an angle and with sideways speed. A landing beside the site is better. So the
law aims at a point `x_a` on the way to the site, which it can reach standing upright. Two rules give
it, from two properties of (8.7).

**The thrust may turn no faster than the tilt rate.** The vehicle and the closing cone of (8.23)
allow a rate `Θ̇`. The rate of `P_h` now is `48|x − 0.375uT|/T³`, and the direction of `P` turns
by no more than that over `|P|`. With `|P|² = c² + (1.2u/T)²`,

```text
|x_a − 0.375 u T| ≤ Θ̇ √(c² + (1.2u/T)²) T³/48 .                             (8.9)
```

A site farther out is replaced by the point at this distance from `0.375uT` toward it.

**The braking to come stays within thrust and tilt.** Let the vehicle move toward the point at the
distance `x`, with `r = uT/x` between 0, at rest, and 2.5, where the point is the natural one. With
`τ = 1 − σ` the elapsed share of the time, (8.7) brakes with

```text
−P_h T²/x = (1 − τ) [12(3τ − 1) + 6r(1 − 2τ)] .
```

At any `τ` this is linear in `r`, so its maximum over `τ` is a convex function of `r` and largest at one
of the ends: 4 at `r = 0` (at `τ = 2/3`), 3.375 at `r = 2.5` (at `τ = 1/4`). So the braking never exceeds
`4x/T²`, and it stays within the authority `A = min(c tan Θ(T/2), √(a_max² − c²))`, with the tilt limit
(8.23) at half the time to the target, when

```text
|x_a| ≤ A T²/4 .                                                            (8.10)
```

The value halfway, `3x/T²` for every `r`, is not enough: with `AT²/3` the law asked for up to a third more
than `A` later on. In flights to Mars with sites 1 to 20 km ahead it carried its speed too far, fell
behind its own path, and hit the ground with up to 26 m/s sideways or 50 m/s downward.

A vehicle for which even the natural point is outside (8.10), `0.4u > AT/4`, is aimed short of it and
brakes harder than (8.8) at once. That is right: later it could not.

This rule is applied last, and shortens the vector itself. In both, `c` is held between zero and the
greatest thrust per mass `a_max`. The point is chosen again at every call, so that a site comes back
into reach when things go better than expected; it is frozen for the last seconds (section 8.8).
With `T = 0` it is the site. The
command reports `x_a − x` as `aim_offset`: zero for a site within reach, otherwise by how much the
landing is going to miss. The caller knows it from the first call on.

### 8.5 In the loop

`T` is computed again at every call. In vertical flight it counts down with the clock.
With `s` the time to go, an error `ε` of the path obeys `ε̈ = −12ε/s² − 6ε̇/s`, or, with
`ε̇ = −dε/ds`,

```text
ε_ss − 6ε_s/s + 12ε/s² = D,     ε = C₃ s³ + C₄ s⁴ + ½D s² ,                   (8.11)
```

with a constant disturbance `D`. Position and velocity errors vanish even with the
disturbance: the exponents are the roots of `n² − 7n + 12`. The demand made by the
`C₃`, `C₄` terms goes to zero like `s`, and that of the `D` term is zero throughout, so the
thrust is upright at the end in all cases.

**How far the aim rules let it come.** From rest, toward a site without end, with `c` constant and
only (8.10) at work: the aim is at `As²/4`, so `u̇ = 3A − 6u/s`, held at `A` while that is more. It
is, until `u = As/3`, at `s = 3T/4`. Afterwards `du/ds = 6u/s − 3A` has the solution
`u = ⅗As − (4/15) A s_0 (s/s_0)⁶` with `s_0 = 3T/4`. The two parts cover `AT²/32` and `33AT²/224`:

```text
reach of (8.10)   5/28 A T²       reach of (8.9)   j T³/30,  j = Θ̇ c .             (8.12)
```

The second follows in the same way from `x_a = 0.375us + js³/48`, `du/ds = 1.5u/s − js/4`,
`u = ½j(√T s^(3/2) − s²)`. No law can do more than `¼AT²` (section 9); this one comes to 71 percent
of it, and stops. At the end it brakes with `⅗A`, which leaves two fifths for errors and for the tilt
limit that closes.

**An engine that is weaker or stronger than thought.** Let the thrust be `(1 + η)` times the demand,
in vertical flight with `w_f = 0`. With `P = g + w²/(2h)` from (8.5), `w² = 2h(P − g)` and
`d(w²)/dh = 2(1 + η)P − 2g`, so `h dP/dh = ηP`:

```text
P = P_start (h/h_start)^η .                                                  (8.13)
```

A thrust that is 3 percent low makes the demand grow by 15 percent until the height has
fallen to one hundredth, by 6 percent until it has fallen to a seventh. The law corrects the
error in time, but it pays at the end. That sets the reserve between the reference throttle
of section 7 and the greatest throttle. The growth stops where section 8.8 takes over.

### 8.6 The share of the drag

Drag helps at the start of the burn and not at the end. If the law leaves it out, the
thrust falls through the burn; if it subtracts the present drag from the demand, the thrust
starts too low and has to rise. The right share follows from the vertical stop with
constant density and *constant* thrust `P_T` per mass, with `κ = ρA_b/(2m)`:

```text
d(w²)/dh = 2(P_T − g) + 2κw²,  w(0) = 0   →   P_T = g + κw²/(e^X − 1),  X = 2κh  (8.14)
```

Without drag the level is `c = g + w²/(2h) = g + κw²/X`. The difference is a share of the
present drag deceleration `κw²`:

```text
c − P_T = λ(X) κw²,     λ(X) = 1/X − 1/(e^X − 1) = ½ − X/12 + X³/720 − …         (8.15)
```

`λ` falls from ½ to `1/X`. So the thrust to ask for is

```text
P_T = P − λ(X) a_D,    a_D = −(q A_b/m) v̂,   X = ρA_b L/m = 2q A_b L/(m V²)        (8.16)
```

with `L` the straight distance to the point aimed at. In vertical flight with constant density it
gives constant thrust exactly; elsewhere it is an estimate that the next call corrects.
Below `X = 0.01` the series is used, because the two terms cancel.

### 8.7 Two sets of engines: the gate

The first engines stop the vehicle down to the switch speed `V_s`; the second set takes it to
the ground. At its reference throttle that set gives a thrust `P₂` per mass at the present mass and
pressure, and stops from `V_s` within

```text
h_g = (V_s² − w_T²)/(2(P₂ − g)) ,    in the time  2h_g/(V_s + w_T) .            (8.17)
```

While the first engines burn above `h_g`, the target of the law is the *gate*: the height `h_g`, the
speed of descent `w_f = V_s`. Its horizontal part is the same as for the ground: over the point aimed
at, without horizontal speed. Below `h_g`, or without a gate, the target is the ground, `h_f = 0`,
`w_f = w_T`. There is no gate when `V_s ≤ w_T` (the first engines then do it all) or `P₂ ≤ g` (the
second set can stop nothing). The mass at the switch is smaller and `P₂` larger, so the gate comes
down as the flight goes on and is on the safe side until then.

**When to switch.** The question is whether the second set can finish from here. It has to stop the
descent and the horizontal speed `u`, wherever the vehicle comes down. By (8.5) and (8.8), with
`c_g` and `T_g` for the ground,

```text
can finish with a thrust a per mass:   max(c_g, 0)² + (1.35 u/T_g)² ≤ a² .      (8.18)
```

A vehicle that is slower than `w_T` has `c_g < g`, and close to the ground a large negative one. It
takes no thrust to fall, so that counts as zero.

The switch is made when the second set can finish at its reference throttle; at or below the height of
the gate, where the first engines have done their part, its greatest throttle is enough. It is made
once and kept in memory. Two things follow. The switch may come early, when the first engines were
stronger than thought. And it waits, at the gate, while the second set cannot finish: the first engines
then go on toward the ground.

The test is made only after the nose has come round to the thrust (section 8.10). A vehicle that is
still turning falls on, and what the second set could do now says nothing about what it can do then:
in a trial with a turn of 6 s an early switch led to a crash at 37 m/s.

### 8.8 The last seconds

The gains `12/T²` and `6/T` grow without bound. The attitude of a tall vehicle cannot follow,
so when the time to go to the present target falls to `T_m` the law changes and keeps in memory the
deceleration `a_r` of that moment, not below zero, and the point aimed at:

```text
w_r(h) = √(w_f² + 2a_r (h − h_f))
P·e  = g + a_r + (3/T_m)(w − w_r)                                               (8.19)
P_h  = 12x_a/T_m² − 6u/T_m .                                                     (8.20)
```

The vertical part follows the parabola on which (8.5) was flying, so nothing jumps. Unlike
(8.4) with `T` held, it does not come to rest above the ground: that has an equilibrium at
`h = ½w_T T_m`, where it would hover. The horizontal part is (8.6) with `T = T_m`, a damped
oscillator with

```text
ω = √12/T_m,   ζ = √3/2,   poles (−3 ± i√3)/T_m .                             (8.21)
```

The phase lasts `T_m`, since a constant deceleration takes `2h/(w + w_f)`. In that time an
offset `X` and a speed `U` become

```text
X' = e⁻³[(cos√3 + √3 sin√3) X + (sin√3/√3) U T_m] = 0.0771 X + 0.0284 U T_m
U' = −e⁻³[4√3 sin√3 X/T_m + (√3 sin√3 − cos√3) U] = −0.340 X/T_m − 0.0931 U .     (8.22)
```

The gain on the speed error in (8.19) has the same rate `3/T_m`. So `T_m` is the one number to
choose, from the attitude loop: `√12/T_m` must stay well below its bandwidth. A thrust that is
short by `ηP` leaves a speed error of `ηP T_m/3` at the ground.

**A slower horizontal part.** The throttle answers in a few tenths of a second, a body of 70 m turns in
several. One `T_m` for both makes the vertical part as slow as the horizontal one. A law made with
`with_least_sideways_time(T_h)`, `T_h ≥ T_m`, uses in the horizontal part of every phase

```text
P_h = 12x_a/T_s² − 6u/T_s ,     T_s = max(T, T_h),   T = T_m in the last seconds , (8.20a)
```

and the same `T_s` in the aim rule (8.10), which asks what this law can do. The vertical part keeps `T`.
Without it `T_h = 0`, and `T_s = T`. The price is an offset that is still closing when the vehicle
arrives: with (8.21) and `T_h` for `T_m`, `e^(−3t/T_h)` of it is left after `t` seconds. The reach of
section 9 is that of the law without `T_h`. In C++ this option does not exist yet.

The phase begins anew for every target: a change of engines, or from the gate to the ground, clears
the memory of it. The gate is passed in this phase too, and is then a point on the way.

### 8.9 The limits

**Tilt.** The angle between thrust and vertical may not exceed

```text
Θ(t_g) = min(Θ_max, Θ_T + Θ̇ t_g)                                               (8.23)
```

with `t_g` the time to touchdown: that to the target, and from the gate the time of (8.17) besides.
The cone closes at a rate that the attitude can follow and leaves `Θ_T` at touchdown.

**Thrust.** The engines give between `a_min` and `a_max`, from `F = x F_vac − p_a A_e` at the
least and greatest throttle, not below zero. The vertical part comes first, because a landing beside
the site is better than a crash on it:

```text
P_z' = P·e, held within [a_min cos Θ, a_max]
P_h' = P_h, no longer than min(P_z' tan Θ, √(a_max² − P_z'²))
if |P'| < a_min:  P_z' = √(a_min² − |P_h'|²)                                   (8.24)
```

The last line is the excess thrust that cannot be avoided. It goes into the vertical, where
it stops the vehicle too early, rather than into the horizontal, where it would push it away.

**When the demand is below the least thrust,** and the second set cannot take over, the engines
stay at the least throttle. If `a_min > g` the vehicle comes to rest at the height

```text
h_s = h − w²/(2(a_min − g))                                                   (8.25)
```

and would rise. Thrust against the motion takes energy out as long as the vehicle falls, so
the engines are cut off, for good, when it no longer descends and the demand is still below the
least thrust; not before, and not while it turns. From there it falls and meets the ground with
`√(2 g h_s)`. The command says that the demand was below the least thrust, so that the caller
sees it long before. If `a_min < g` the vehicle goes on down and nothing is lost.

**When the demand is above the greatest thrust,** the engines give what they can, and the
command says so. A burn that starts too low ends upright, at the greatest thrust, and too fast.

### 8.10 Attitude and throttle

The nose turns to the direction `n = P'/|P'|` by the shortest way, which does not roll the vehicle:

```text
q_c = normalized(1 + x̂·n, x̂ × n) ⊗ q ,                                       (8.26)
```

with `x̂` the present direction of the nose. For `n = −x̂` the turn is made
about the body's `y` axis. From the belly-flop the nose goes up and the shield ends facing the
way the nose pointed. If `P' = 0`, `n = e`.

The nose counts as *turned* from the first call at which the angle between nose and `n` is no more
than an alignment angle `ψ_a`, and stays so. Before that, thrust along the axis does not do what the
law wants, and the throttle is the one that section 7.2 assumed for the turn, zero for engines that
are lit after it. Afterwards it is `throttle_for_thrust(m|P'|, p_a)` of the engines in use. A throttle
of zero means that the engines are off.

At or below the height of the site, and after a cut-off, the engines are off for good and the command
is the upright attitude, `n = e`.

**One call, in order.** Off, if cut off or `h ≤ 0`. Then: the second set, if the nose has turned and it
can finish; the target, gate or ground; a new target or new engines end the last seconds; `T`, `a`,
`c`; the point aimed at, unless in the last seconds; whether the last seconds begin, `T ≤ T_m`; `P` by
(8.5), (8.6) or (8.19), (8.20); the share of the drag; the cut-off; tilt and thrust limits; the
attitude; whether the nose has turned; the throttle.

### 8.11 Choosing the parameters

These follow from the formulas, and the trial flights of section 13 agree.

- **Reserve of thrust.** The reference throttle of the first engines should leave 25 to 30 percent
  below the greatest thrust when the burn starts at a shallow angle: (8.8) adds a horizontal
  `1.35u/T` to `c`, and (8.13) a few percent for each percent of error.
- **Switch speed.** Low enough that the second set stops from it within a few seconds, high enough that
  `h_g` is a multiple of what the first engines may miss it by.
- **Tilt rate** `Θ̇`: not above the rate at which the body turns. A lower one lands as softly but gives up
  more ground: on Mars, from 640 m/s at 20°, the natural point itself is missed by 10 m with 0.2 rad/s
  and by 145 m with 0.15 rad/s.
- **Greatest tilt**: at least the lean of (8.8) at ignition, `arctan(1.2u/(cT))`. On Mars, coming in at
  12° below the horizontal, that is more than 1 rad.
- **Least time to go** `T_m`: by (8.21) from the bandwidth of the attitude loop, 1 to 1.5 s here.

## 9. How far the site may lie from the predicted point

The site lies best at the natural point (8.8). Let it lie a horizontal distance `D` from there in the
direction `d̂`. By (8.7) that adds to the thrust of the landing

```text
ΔP(σ) = (D/T²) σ (36σ − 24) d̂ :   12D/T² now, −4D/T² when a third of the time is left, (9.1)
```

and to the rate at which the thrust changes now, `48D/T³`. Let `P_n` be the thrust per mass of the
burn at its beginning, for a site at the natural point. The horizontal acceleration `A` that can be
added to it in the direction `d̂` is limited by the engines and by the tilt,

```text
|P_n + A d̂| ≤ a_max            A = −P_n·d̂ + √((P_n·d̂)² + a_max² − |P_n|²)
|P_n,h + A d̂| ≤ (P_n·e) tan Θ   A = −P_n·d̂ + √((P_n·d̂)² + (P_n·e)² tan²Θ − |P_n,h|²)   (9.2)
```

and the smaller one counts; it is zero when `P_n` itself is beyond a limit. The two times are not the
same when the burn has a gate (section 8.7): `T` is the time to the present target, which (8.7) to
(8.10) use, and `T_all` the time to touchdown, which the tilt limit uses.

**The law aims at the site itself** from the beginning when three things hold: the thrust now is
within `Θ(T_all)`; the site is within (8.10), and the distance to it is `0.4uT + D d̂`; and the turn
(8.9) is slow enough, where `x − 0.375uT = 0.025uT + D d̂`. With `p = P_n,h = −1.2u/T`:

```text
D_within = min(D_1, D_2, D_3),    D_1 = A T²/12 ,
|0.4uT + D_2 d̂| = A_10 T²/4 ,     |−p + (48 D_3/T²) d̂| = Θ̇ |P_n| T .           (9.3)
```

`A` is that of (9.2) with `Θ(T_all)`, and `A_10` the authority of (8.10). Each of the last two is the
positive root of a quadratic, and zero when the vector without `D` is too long already: then the law
gives up part of the natural point too. For a vehicle at rest `D_2 = A_10 T²/4` and `D_3 = Θ̇ c T³/48`. It
matters how the vehicle moves. A site ahead takes away braking now and adds it later; a site
behind does the reverse.

**How far any law could reach.** Along `d̂`, let the acceleration `a` of the burn stay within `±A`, change
no faster than `j`, begin with `a_0 = p·d̂`, since the body has turned to the thrust of the natural
point, and end with zero, since the vehicle stands upright. It has to bring the speed `v = u·d̂` to rest,
and goes as far as it can:

```text
maximize  X = ∫₀^T_all (v + ∫ a) dt     with   v + ∫₀^T_all a dt = 0 .           (9.4)
```

Accelerating early and braking late is best, since a change of `a` earlier counts more. So `a` rises with
the slope `j` to a peak, returns through zero at a time `t_c`, falls to a trough and rises to zero at the
end; the peak is `min(A, ½(a_0 + j t_c))` and the trough `min(A, ½j(T_all − t_c))`, with a level piece
where `A` counts. The speed at the end grows with `t_c`, so halving the interval `[a_0/j, T_all]` finds
it. When the speed has the same sign at both ends, no motion within the limits comes to rest. Then

```text
D_max = X − 0.4 (u·d̂) T .                                                    (9.5)
```

Two closed forms check it. From rest with `a_0 = 0`, `X = A' (T/2) (T/2 − A'/j)` with `A' = min(A, jT/4)`; without
a bound on the rate, `X = ½vT + ¼AT² − v²/(4A)`.

`A` is the greatest horizontal acceleration at the constant vertical thrust `c`, and `j` is `Θ̇` times the
thrust. With two sets of engines the larger value of each counts for the whole burn, which can only make
`D_max` larger.

Between `D_within` and `D_max` the law of section 8.4 chooses a nearer point at first and comes closer
while it flies; by (8.12) it gets to 71 percent of `¼AT²` at most from rest. The caller compares the
distance of the site from `natural_displacement` with these two numbers before the burn.

**What the numbers leave out.** The turn before the burn: while the vehicle turns without thrust it falls
on, `T` becomes shorter, and with a horizontal speed the point where it comes down moves. In the flights
to Mars of section 13 the site at the natural point was missed by up to 145 m, although `D_within` was
positive in some of them; the caller who can choose places the site behind that point, not ahead of it.
The engines count with the thrust per mass at ignition. That is on the safe side for `D_within`. For
`D_max` it is not: a vehicle that burns a large part of its mass brakes harder at the end and can go
further. And the time is that of the predicted burn; a flight that takes longer goes further, if it has
the height for it.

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
| `GREATEST_CLIMB` `Δh_c` | 2000 m | 5.1 | a quarter of a scale height of the Earth, a fifth of one of Mars |
| `CORRECTIONS` `N_c` | 3 | 5.3 | numerical choice |
| `FIRST_CORRECTION` | 0.1 | 5.3 | first step of `cos σ` without a slope |
| `LEAST_CORRECTION` `δ` | 0.02 | 5.3 | far enough apart to measure the slope, close enough for a straight line |
| `LEAST_TRACK_ANGLE` | 10⁻⁶ rad | 5.5 | a path closer to the vertical has no ground track; above the rounding of 32 bits |
| `TURN_STEPS`, `BURN_STEPS` | 16, 16 | 7.2, 7.3 | numerical choice; tested by order of convergence |
| `NATURAL_RANGE` | 0.4 | 8.3 | makes the horizontal thrust now and halfway the same |
| `NATURAL_START`, `NATURAL_PEAK` | 1.2, 1.35 | 8.3 | follow from it by (8.7) |
| `AIM_PEAK` | 4 | 8.4 | the greatest braking on the way to a point, times `T²/x`; follows from (8.7) |
| `SERIES_LIMIT` | 0.01 | 8.6 | below it the series of `λ` is exact to rounding |
| `REACH_BISECTIONS` | 50 | 9 | the interval of `t_c` shrinks to 10⁻¹⁵ of itself |

The parameters of the laws have no defaults: they belong to a vehicle, and the caller gives them.

**Fused multiplications.** A GPU, and some compilers, compute `a·a − b·b` with one rounding less. For two
equal numbers the result is then the rounding error of a square, which can be negative, and its root is
not a number. In (8.10) this happens whenever `c` is held at `a_max`. The code takes no less than zero there.

## 12. Interface

`T: RealField` in Rust, `std::floating_point Field` in C++; `N` is the capacity of a table. All
types are plain data. Constructors check their arguments and return a `DescentError` with the name of
the one that is wrong (`Guidance(NotPositive | …)`, `Table(…)`, `OutOfRange(name)`); the laws check
nothing. Vectors are in inertial components unless it says otherwise.

```rust
// lift_and_drag: C_L S/m and C_D S/m in m^2/kg against Mach number, held beyond the ends
LiftAndDrag::<T, N>::new(mach, lift /*>= 0*/, drag /*> 0*/)      .lift(mach)  .drag(mach)
// crossflow_drag: (6.1), areas in m^2, >= 0
CrossflowDrag::new(broadside_area, axial_area)
  .force(density, axis, air_velocity) -> Vector3               // N
// landing_site: section 2
LandingSite { position, up }                                   // planet-fixed; ::new(planet, geodetic)
turned_about_spin_axis(vector, angle) -> Vector3
site_motion(planet, site, time) -> SiteMotion { position, velocity, acceleration, up }
height_above_site(position /*from the site*/, up, radius) -> T // (2.4)
relative_state(planet, site, navigation) -> RelativeState { position, velocity, up, gravity, height }

// entry_corridor: section 4
heat_flux_coefficient(heat_transfer_coefficient) -> T          // k of (4.4)
stagnation_point_heat_flux(coefficient, nose_radius, density, speed) -> T
EntryLimits::new(dynamic_pressure, load_factor, heat_flux, nose_radius, heat_flux_coefficient)
  .greatest_density(speed, lift, drag) -> T                    // least of (4.1) to (4.3)
glide_lift_fraction(density, speed, radius, gravity, lift) -> T                 // (4.6)
equilibrium_glide_density(speed, radius, gravity, vertical_lift) -> T           // (4.5)
EquilibriumGlide { radius, gravity, vertical_lift, drag }
  .circular_speed()  .range(from_speed, to_speed)  .duration(from_speed, to_speed)
  .heat_load(from_speed, to_speed, coefficient, nose_radius)  .flight_path_angle(speed, scale_height)
ballistic_entry_speed(entry_speed, entry_angle, density, scale_height, drag) -> T   // (4.11)

// entry_prediction: sections 3, 5.1 and 5.4
EntryVehicle::<T, N>::new(lift_and_drag, nose_radius, heat_flux_coefficient)
entry_motion(planet, atmosphere, vehicle, position, velocity, bank_cosine, bank_sine)
  -> EntryMotion { acceleration, air_speed, altitude, density, ambient_pressure, dynamic_pressure,
       lift, drag }                                            // the last two in m/s^2
EntryBounds::new(end_speed, floor_altitude, ceiling_altitude)
EntryProtection { limits, floor_altitude, limit_time, greatest_lift_fraction }
  .least_lift_fraction(planet, position, velocity, altitude, air_speed, ambient_pressure,
    dynamic_pressure, lift /*m^2/kg*/, drag /*m^2/kg*/) -> T   // x_l of (5.3), <= the greatest
predict_entry(planet, atmosphere, vehicle, bounds, protection, position, velocity, lift_fraction)
  -> EntryPrediction { end: SpeedReached | FellShort | SkippedOut | StepsUsedUp, duration, position,
       velocity, heat_load, peak_heat_flux, peak_dynamic_pressure, peak_load_factor }
planet_relative_energy(planet, position, velocity) -> T        // E of (3.3)

// entry_guidance: section 5
EntryGuidance::<T, N>::new(angle_of_attack /*rad against m/s*/, cross_range_corridor /*m against m/s*/,
  least_bank_angle, greatest_bank_angle, bounds, limits, limit_time, final_range, update_period)
EntryMemory::new(bank_angle, time)     { lift_fraction, range_slope, bank_sign, next_update }
cross_range(position, planet_relative_velocity, site_position) -> T                 // (5.5), m
range_error(planet, position, site_position, final_range, prediction) -> Option<T>  // (5.2), rad
entry_guidance(guidance, planet, atmosphere, vehicle, site, navigation, memory)
  -> (EntryCommand { quaternion, angle_of_attack, bank_angle, cross_range, held_by_limits, ended },
      EntryMemory)

// belly_flop: section 6
terminal_speed(mass, gravity, density, broadside_area) -> T                         // (6.2)
tilt_displacement(tilt, descent_speed, gravity, time) -> T                          // (6.5)
straight_fall_miss(burn, planet, atmosphere, site, navigation) -> Vector3           // (6.9)
BellyFlopGuidance::new(greatest_tilt, response_time, heading_threshold)
BellyFlopMemory::new(navigation, up)   { heading }
belly_flop_guidance(guidance, relative, navigation, miss, memory)
  -> (BellyFlopCommand { quaternion, angle_of_attack, acceleration, at_greatest_tilt }, BellyFlopMemory)

// landing_burn: section 7
LandingBurn::new(first_engines, second_engines, switch_speed, first_throttle, second_throttle,
  turn_time, turn_throttle, falling_drag, burning_drag_area, touchdown_speed)   .has_switch()
predict_landing_burn(burn, planet, atmosphere, site, navigation)
  -> BurnPrediction { stops, stop_height, displacement /*planet-fixed*/, duration, propellant }
landing_ignition(prediction, descent_speed, altitude_margin) -> bool                // (7.4)

// landing_guidance: section 8
vertical_stop(distance, descent_speed, final_speed) -> VerticalStop { time, deceleration }   // (8.5)
sideways_demand(to_aim, velocity, time_to_go) -> Vector3                            // (8.6)
can_finish(height, descent_speed, sideways_speed, touchdown_speed, weight, thrust) -> bool   // (8.18)
drag_share(argument) -> T                                                           // (8.15)
attitude_by_shortest_turn(quaternion, nose) -> Quaternion                           // (8.26)
natural_displacement(burn, relative, navigation) -> Vector3                         // (8.8)
LandingGuidance::new(greatest_tilt, touchdown_tilt, tilt_rate, least_time_to_go, alignment_angle)
LandingGuidance::with_least_sideways_time(self, time) -> Result<Self>               // (8.20a), Rust only
  .tilt_limit(time) -> T                                                            // (8.23)
  .reachable_aim(to_site, velocity, level, greatest, time_to_go) -> Vector3         // (8.9), (8.10)
LandingMemory::new()   { turned, second_engines, toward_gate, tracking, deceleration, aim_offset, cut_off }
landing_guidance(guidance, burn, relative, navigation, memory)
  -> (LandingCommand { quaternion, thrust_direction, throttle, second_engines, time_to_touchdown, demand,
        aim_offset, below_least_thrust, above_greatest_thrust, beyond_tilt }, LandingMemory)

// divert_reach: section 9
horizontal_authority(thrust, up, direction, greatest_thrust, greatest_tilt) -> T    // (9.2)
divert_reach(guidance, burn, relative, navigation, direction)
  -> DivertReach { within_limits, greatest }                                        // (9.3), (9.5)
```

**How the caller strings them together.** Entry until `ended`. Then, at every control period,
`straight_fall_miss` and `belly_flop_guidance`, or for a booster nothing; `predict_landing_burn` and
`landing_ignition`. From the first `true` on, `landing_guidance` with a new memory. The final range of
the entry should end it over the point from which the fall comes down on the site.

`beyond_tilt` says that the demand leans further than (8.23) allows, or points down. `demand` is the
size of `P` after the share of the drag, before the limits.

## 13. Tests that follow from the mathematics

The test vehicles are invented, with round numbers; they are not data of a real one. The truth of the
flights is a point mass over a rotating planet with J2, taken from the derivatives of the potential and
not from the library's gravity; drag with constant coefficients in the standard atmosphere of the Earth, or
in an isothermal one with the surface pressure, mean temperature and molar mass of the NASA fact sheet
for Mars; a body that turns no faster than a given rate; a throttle with a lag. Forces follow from where
the body points, not from what was commanded.

1. **Relative motion.** (2.4) against the distance to the sphere computed in the plane; the velocity and
   acceleration of the site against differences; (2.2) against an integrated inertial path.
2. **Entry equation.** (3.3) along a banked flight over a rotating, oblate planet: the energy
   lost equals the work of the drag. Bank to the right.
3. **Closed forms against integration.** Range, time and heat load of a glide, (4.7)–(4.9), against
   quadrature to 10⁻⁹ and against the predictor to 3 percent; the slope (4.10); ballistic entry, (4.11), to
   0.05 percent.
4. **Limits.** At each density of (4.1)–(4.3) the quantity it bounds has its limit value.
5. **Predictor.** Range increases with `cos σ`, on Earth and on Mars, with the rule of section 5.4 and without
   it, and flights that skip lie above; steps an eighth as long move the end by less than 30 m and the peaks by
   less than one percent. The vertical acceleration under the bound (5.3) is, by integration, the one of the
   damped oscillator plus what the rule leaves out, for each limit and the floor. Full dives that reach 10 to
   31 g without the rule stay within every limit and use nine tenths of it.
6. **Entry guidance, call by call.** (5.2) and (5.5) against spherical trigonometry; the corrector on
   functions that bend, saturate and have no value; hysteresis; the attitude has the commanded wind angles.
7. **Whole entries,** with the density up to 15 percent off, known to the guidance as from air data, lift and
   drag up to 10 percent off. The body turns at 0.15 rad/s, the update period is 20 s, `τ_l = 20 s`. The miss is
   that of a point 20 km before the site, along and across the track. The table is the worst of 200 flights a
   line, in brackets what nine of ten stay within; the tests fly eight of each.

   | From | Lift and drag | Beyond | Short | (90 %) | Aside | (90 %) | Reversals |
   |---|---|---|---|---|---|---|---|
   | Earth, 7.5 km/s, to 700 m/s | known | 4.1 km | 0.9 km | (2.3) | 4.7 km | (3.1) | 3 to 6 |
   | | up to 10 percent wrong | 47 km | 112 km | (26) | 11.5 km | (3.2) | 2 to 5 |
   | Mars, 4.7 km/s, to 900 m/s | known | 1.7 km | 4.9 km | (2.1) | 5.5 km | (3.6) | 5 to 6 |
   | | up to 10 percent wrong | 7.5 km | 23 km | (4.8) | 5.8 km | (2.2) | 3 to 7 |
   | Mars, 7.0 km/s, to 900 m/s | known | 2.3 km | 4.0 km | (2.3) | 4.5 km | (2.2) | 4 to 6 |
   | | up to 10 percent wrong | 9.7 km | 7.7 km | (6.0) | 7.5 km | (2.3) | 4 to 6 |

   The load stays below 3.6 g under a limit of 4 g. The floor of 5 km on Mars is passed once, by 0.4 km, with a
   wrong table. The roll rate is an assumption: the reports cited here give none for a vehicle of this size.
8. **Limits in flight.** A site nearer than the vehicle can come down within its limits: the range alone dives
   at 8.0 g, 19 kPa and 435 kW/m². With limits of 4 g, 9 kPa or 300 kW/m² the peaks are 3.6 g, 8.2 kPa and
   290 kW/m². On Mars a dive levels out at 7.7 km above a floor of 5 km, and without the rule it ends underground.
9. **Belly-flop.** (6.2), (6.5) and the steady glide against integration of (6.1); the double
   pole of (6.7); (6.4b): a body at rest in a wind turns its nose along it.
10. **Burn prediction.** Against the rocket equation in vacuum, against (8.14) with drag and ambient pressure,
    against a fall for the turn; against an independent integration in inertial axes with events (SciPy
    1.18.1, DOP853, tolerance 10⁻¹²): 0.05 m in 5.5 km with 16 steps, 0.01 m with 128; fourth order, switch and
    turn included. In C++ a burn of 18 s on Mars is flown backward in inertial axes and then predicted: 0.22 m
    and 0.09 s with 16 steps, below 0.001 with 128.
11. **Landing law.** (8.6) flies the path (8.7) and arrives at rest; the natural point (8.8) asks for the
    least; both aim rules; the reaches (8.12); (8.13); (8.15) keeps the thrust constant; (8.22) by integration.
12. **Propellant.** No landing burns less than (10.2). The excess is 15.2, 7.5, 3.5 and 1.3 percent at
    reference throttles of 0.5, 0.65, 0.8 and 0.92.
13. **Reach.** Over random states with sideways speed the law aims at the site just inside (9.3), and just outside
    lets go of it or meets a limit. (9.4) against a linear programme over all accelerations (SciPy 1.18.1, `linprog`)
    and against random ones; its closed forms. In a burn of 6.9 s from rest, (9.3) gives 53 m and (9.5) 79 m: a
    site at 50 m is reached, one at 95 m missed by 28 m, one at 100 km changes nothing about the landing.
14. **Whole landings,** thrust up to 3 percent off, the wind from any side:

    | Flight | Start | Worst miss | Less what was announced | Descent | Sideways | Tilt |
    |---|---|---|---|---|---|---|
    | Booster, 300 t, 13 then 3 engines, wind 15 m/s | 1.9 km, 345 m/s, within 40 m | 0.1 m (6 m in a longer trial) | – | 2.8 m/s | 0.03 m/s | 0.03 |
    | | within 150 m | 152 m | 0.1 m | 2.9 m/s | 0.13 m/s | 0.04 |
    | Ship, 130 t, 3 then 1 engines, a turn of 4 s, wind 8 m/s | 700 m, 66 m/s, within 10 m | 20 m | 0.03 m | 1.8 m/s | 0.06 m/s | 0.02 |
    | The same with the fall before it | 3.5 km, within 200 m, any heading | 0.02 m | 0.02 m | 1.8 m/s | 0.01 m/s | 0.02 |
    | Mars, 200 t, 3 then 1 engines, wind 20 m/s, Mach 2.1 to 2.8 at ignition | 500 m/s at 15° and 25°, 640 m/s at 12° and 20°, within 150 m | 158, 66, 73 and 27 m | 0.1 m | 2.5 m/s | 0.09 m/s | 0.03 |
    | | 520 m/s at 70°, within 150 m | 0.002 m | – | 2.5 m/s | – | – |
    | Mars, exact thrust, no wind, sites 0 to 20 km ahead, behind and across | the same ignitions | the distance less what the burn covers | 0.5 m | 2.1 m/s | 0.5 m/s | 0.05 |

    The touchdown speeds asked for are 2.0 m/s for the booster and on Mars, 1.5 m/s for the ship. The misses of
    tens of metres and more are sites that the burn does not reach. The law gives them up early and says so.
15. **Symmetry.** Turning the inertial frame about the spin axis, with the clock moved
    accordingly, turns every command and changes nothing else. The laws that do not know the
    planet allow any rotation.
16. **Degenerate inputs.** At the site, below it, rising, at zero airspeed, unable to stop, above and
    below the throttle range. A burn that begins 60 percent too low hits the ground upright and at the
    greatest thrust, at 125 m/s. Random states from below the ground to 140 km and from rest to 12 km/s, over
    the poles, with a site on the other side of the planet and memories that fit nothing: every command is
    finite, within throttle and tilt.
17. **Single precision.** One call of every law in 32 bits agrees with 64 bits: 10⁻³ rad of bank angle, 0.5 m of
    stopping height, 0.3 percent of the demand at 90 m.

## 14. Not modeled

- Wind in the predictions of sections 5 and 7. The laws see the real air-relative velocity.
- The potential-flow part of the normal force (6.1), and lift of the body during the burn.
- Start-up of the engines. A delay can be put into the turn time.
- An estimate of density, lift, drag or thrust errors from accelerometers. The laws correct such errors
  through position and velocity only; sections 8.5 and 13 show the price.
- The time that a reversal of the bank angle takes, in the prediction of the entry (section 5.5).
- Obstacles, a slope of the ground, a glide-slope constraint. The law may approach low when
  it starts low.
- Single precision for the last metres: an inertial position has a resolution of 0.5 m in 32 bits.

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
  fixes it by a property of the thrust instead: its vertical part stays constant.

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
