# Ascent guidance: launch azimuth, gravity turn, linear tangent law and eigenaxis slew, from first principles

**Serves:** steering a launch vehicle from the pad to orbit, and turning it from
one attitude to another.
**Contract:** `Cosmos/VEHICLE_LIBRARY.md` (frames, units, signs, rules).
**Builds on:** `PlanetaryAtmospheres.md` (planet, gravity with J2, geodetic
position), `ThrustVectorControl.md` (`AttitudeCommand`, the controller that
follows it), the fixed-size algebra, the RK4 step and `FixedTable` of
`cosmos_numerical`, and the shared files `navigation_state`,
`engine_capability` and `attitude_reference` of `cosmos_flight::guidance`.
**Modules:** Rust `Cosmos/Rust/cosmos_flight/src/guidance/ascent/`, C++
`Cosmos/Source/Flight/Guidance/Ascent/`, golden vectors
`Cosmos/Rust/golden/ascent_guidance_*.tsv`.

Every law is a pure function. Memory goes in and comes out, data has a fixed
size, and loops have a fixed number of passes. A law steers the centre of mass:
it says where the thrust axis `+x` of the body should point. The attitude
controller turns the body.

Page numbers are printed folios. Wie is the second edition of *Space Vehicle
Dynamics and Control*, Sutton the ninth edition of *Rocket Propulsion Elements*,
Zipfel the 2000 edition of *Modeling and Simulation of Aerospace Vehicle
Dynamics*, Humble the first edition of *Space Propulsion Analysis and Design*.

## 0. What each source contributes, and where they differ

| Source | What this module takes from it |
|---|---|
| **Wie** §4.1, pp. 280–284 | Vertical ascent in closed form (4.9), (4.10); the gravity turn (4.21); the linear tangent law in one special case (4.19). §7.3.4, p. 435: a slew about the eigenaxis with a limited rate. |
| **Sutton** §4.3, pp. 107–110 | The planar equations of ascent (4-15), (4-16). The acceleration is greatest just before cut-off (4-23), which is why there is a limiter. |
| **Humble** §2.4, p. 57, and §2.6, pp. 69–74 | Launch azimuth (2.41); turning rate of a gravity turn (2.61)–(2.63); linear tangent steering (2.64), and the advice to stop steering near cut-off. |
| **Zipfel** §8.3, pp. 279–284 | Thrust with throttle and ambient pressure (8.32); a throttle loop on dynamic pressure (8.28)–(8.31). §10.2.5, pp. 442–446: guidance from optimal control (10.104)–(10.115). |
| **NASA CR-134149** (1973), *Unified powered flight guidance* | The predictor-corrector of the Space Shuttle: thrust integrals, the direction referred to the mean time of the thrust, the time after which the steering is no longer computed. |
| **NASA/MSFC, AAS 18-136** (2018), *Powered explicit guidance modifications* for the Space Launch System | The same law for burns of up to 50° of arc, with its assumptions named; phases of constant thrust and of constant acceleration. |
| **NASA CR-1007** (1968), Townsend, Abbott and Palmer, volume VIII, *Boost guidance equations* | The bilinear law, and its reduction to the linear one when the downrange position is free. |

Where they differ, and what is done here:

1. **Angles.** Wie measures `ψ` from the vertical, Sutton and Humble measure
   `θ` or `γ` from the horizontal. Here an angle of ascent is measured from the
   vertical, except in section 8, where the tangent law wants the horizontal.
2. **The law of the turning rate.** The Shuttle's guidance takes `λ' ⊥ λ`. The
   2018 paper calls that an assumption and says that, with the downrange
   position free, `λ'` has no downrange component. The calculus of variations
   gives the second form (section 8), and it needs no division by a component
   that can vanish. It is used here.
3. **What the tangent is measured against.** Humble's (2.64) uses the local
   horizontal, which turns with the vehicle. The derivation gives a direction
   that is fixed in inertial space, the horizontal at cut-off.
4. **Gravity turn.** Humble adds the rate at which the local horizontal turns to
   a rate that already is inertial. Section 5.2 derives it (see section 15).
5. **Launch azimuth.** The signs in Humble's (2.41a) are reversed (section 3).
6. **Zipfel's laws** steer a missile to an intercept. The plant is linear, the
   cost quadratic, the control a lateral acceleration. An ascent has a thrust of
   given size and seeks the least time, so they are not used. They share one
   feature with section 9: a gain on position that grows as `1/t_go²` or faster
   and must not be used to the last second.

Section 15 lists errors found in the sources.

## 1. Symbols

Frames, units and signs are those of the contract.

| Symbol | Meaning | Unit |
|---|---|---|
| r, v, m | position and velocity in frame I, mass | m, m/s, kg |
| Ω | rotation of the planet, `Ω ẑ` | rad/s |
| g(r) | gravity, central plus J2 | m/s² |
| μ | gravitational parameter | m³/s² |
| E, N, U | east, north, geodetic up at the vehicle, in components of I | – |
| E, N′, r̂ | east, geocentric north, geocentric up | – |
| φ′ | geocentric latitude, `sin φ′ = r̂·ẑ` | rad |
| i, β, β_r | inclination, inertial and ground-relative launch azimuth | rad |
| v_a | velocity relative to the air | m/s |
| ψ | angle of the velocity from the vertical | rad |
| û, û′ | commanded thrust direction and its inertial rate | –, 1/s |
| n | normal of the orbit or launch plane, up × downrange | – |
| τ | throttle | – |
| F_v, ṁ, c | vacuum thrust and mass flow at throttle 1, `c = F_v/ṁ` | N, kg/s, m/s |
| p_a, A_e | ambient pressure, exit area | Pa, m² |
| q | dynamic pressure `ρ v_a²/2` | Pa |
| a(s) | thrust acceleration at the time s from now | m/s² |
| a_m | greatest acceleration allowed | m/s² |
| T | time to go | s |
| L, J, P | `∫a ds`, `∫a s ds`, `∫a s² ds` from 0 to T | m/s, m, m s |
| s̄, H | `J/L`, `P − J²/L` | s, m s |
| λ, λ′ | steering direction at the time s̄, its slope | –, 1/s |
| Δr, Δv | predicted minus wanted state at cut-off | m, m/s |

## 2. The shared attitude reference

`guidance/attitude_reference` belongs to every guidance law. Its header states
the result; this is the derivation.

**Wind angles.** Without sideslip the air-relative velocity lies in the plane of
symmetry of `x` and `z`. The contract defines `α = atan2(w, u)`, so

  v̂ = cos α x + sin α z.                                          (2.1)

The lift is perpendicular to v̂ in that plane, hence `±(sin α x − cos α z)`. It
points away from the windward side, so its `z` component is negative for a small
angle of attack:

  L = sin α x − cos α z.                                          (2.2)

The matrix `[[cos α, sin α], [sin α, −cos α]]` that takes `(x, z)` to `(v̂, L)`
is symmetric and its square is one. It is its own inverse:

  x = cos α v̂ + sin α L,  z = sin α v̂ − cos α L.                 (2.3)

With `y = z × x` and (2.3), `y = (sin²α + cos²α) v̂ × L = v̂ × L`.

**Bank.** Let up be the local vertical. Of all unit vectors perpendicular to v̂
the one closest to up is, by the Cauchy–Schwarz inequality, the normalized
projection

  L₀ = (up − (up·v̂) v̂)/|up − (up·v̂) v̂|.                        (2.4)

An observer who looks along v̂ with L₀ upward has `v̂ × L₀` to the right. (Look
along inertial x with z up: `x × z = −y`, and y is to the left.) Bank turns the
lift from L₀ toward the right, which is the right-handed rotation about v̂:

  L = cos μ L₀ + sin μ v̂ × L₀.                                    (2.5)

(2.5) in (2.3) gives the attitude from v̂, up, α and μ. Backward, with the body
components `(u, v, w)` of v_a, (2.2) says that L is along `(w, 0, −u)`, and
`μ = atan2(L·(v̂ × L₀), L·L₀)`.

**Nose and shield.** For a given nose direction x and a wanted direction s of
the heat shield, z is the unit vector perpendicular to x closest to s: (2.4)
with x for v̂ and s for up. The columns of the rotation matrix are x,
`y = z × x`, z.

**Where it is singular.** When up is parallel to v̂, or s to x, every
perpendicular is as good as another. `closest_perpendicular` then takes the
coordinate axis with the smallest component along the axis, so that the result
is always an attitude. The bank angle of vertical flight has no other meaning.

## 3. Launch azimuth

**System.** A site at r on a rotating planet, and an orbit of inclination i
whose plane contains the centre of the planet and the site at the instant of
launch.

The orbit plane contains the centre, so the angle that matters is the
*geocentric* latitude, not the geodetic one that maps use. On the Earth the two
differ by up to 0.19°. Close to the least inclination this is not a detail: from
geodetic latitude 28.5° an orbit of i = 28.5° seems to have one azimuth, 90°. It
has two, 86.84° and 93.16°, because the site lies at 28.34° geocentric.

Let `E = ẑ × r̂/cos φ′` and `N′ = r̂ × E`. A horizontal direction at the azimuth
β, clockwise from north, is `d = sin β E + cos β N′`. With `r̂ × E = N′` and
`r̂ × N′ = −E` the normal of the orbit is

  n = r̂ × d = sin β N′ − cos β E.                                 (3.1)

`E·ẑ = 0` and `N′·ẑ = cos φ′`, so

  cos i = n·ẑ = sin β cos φ′,  sin β = cos i/cos φ′.              (3.2)

**How many.** (3.2) has no solution when `|cos i| > cos φ′`: no plane through
the centre and the site is inclined less than the latitude (or more than 180°
minus the latitude). It has one when they are equal, due east or due west.
Otherwise it has two, `β₁ = arcsin(cos i/cos φ′)` northward and `β₂ = π − β₁`
southward.

Near equality rounding decides. If `sin β` is one up to δ, the two azimuths are
`2√(2δ)` apart. The code counts one solution when `| |sin β| − 1 |` is at most
16 machine epsilons: the two would then be less than 2·10⁻⁷ rad apart in double
precision.

**Relative to the ground.** The vehicle on the pad already has the velocity
`Ω × r`, eastward, of size `Ω|r| cos φ′`. If the vehicle is to have the inertial
velocity `v_o d` after the launch, the velocity it has to add is

  v_rel = v_o d − Ω × r,                                           (3.3)
  tan β_r = (v_o sin β − Ω|r| cos φ′)/(v_o cos β),                 (3.4)
  |v_rel|² = v_o² + (Ω|r| cos φ′)² − 2 v_o Ω|r| cos i,            (3.5)

the last by (3.2). The speed to add depends on the inclination only, not on
which of the two azimuths is flown.

*Assumption.* All thrust acts at the site and in one direction. A real ascent
lasts minutes. The ground gives the vehicle a velocity across the orbit plane,
of the size `Ω|r| cos φ′ |cos β|`, and the thrust cancels it only little by
little. In the test flight of section 13 (from 26° north to i = 30°) it is 114
m/s, and at staging, 133 s after lift-off, the vehicle is 14 km beside the
plane. β_r is the azimuth of the pitch-over, not the promise of a plane. The
insertion of section 9 flies back into the plane. If the node of the orbit does
not matter, compute the plane anew at staging: the function takes any position
to depart from. In the test flight that saves 0.4 t (northward) and 0.6 t
(southward) of 1200 t of propellant.

**Comparison with Humble.** From (3.4), `sin(β − β_r) ∝ Ω|r| cos φ′ cos β` and
`cos(β − β_r) ∝ v_o − Ω|r| cos i`. So `β_r = β − γ` with his own (2.41c) for γ,
and γ takes the sign of cos β: minus for the northward launch, plus `|γ|` for
the southward one. His (2.41a) has it the other way round. The check needs no
algebra: for a polar orbit from 28.5° the vehicle has to cancel the eastward
velocity of the ground, so it must head west of north, 356.99°. Humble's rule
gives 3.01°.

**Horizon.** The angles are measured in the plane perpendicular to r̂. The
geodetic horizon is tilted against it by at most 0.0034 rad, which changes an
azimuth by the square of that, 10⁻⁵ rad.

**At a pole** east is not defined and only i = 90° exists. The function returns
no solution there.

## 4. From a thrust direction to an attitude command

A law gives the direction û of the body axis x, its rate û′ in frame I, and the
normal n of the plane of flight, `n = up × downrange`. The roll angle is free.
It is fixed by asking that the heat shield face the ground when the vehicle
flies horizontally:

  x = û,  z = n × û/|n × û|,  y = z × x.                           (4.1)

For û in the plane, `y = −n`: the plane of symmetry is the plane of flight.
On the pad, û = up, the shield faces downrange. (4.1) is regular through the
whole ascent, vertical flight included, because the reference is the plane and
not the vertical. `|n × û|` is small only if the thrust is across the plane.

**Angular velocity.** In commanded-frame components
`x′ = ω × x = (0, ω_z, −ω_y)`, so

  ω_y = −û′·z,  ω_z = û′·y.                                        (4.2)

(4.1) keeps z perpendicular to n for all time. With n fixed, the derivative of
`z·n = 0` is `(ω × z)·n = ω_y (x·n) − ω_x (y·n) = 0`, hence

  ω_x = ω_y (x·n)/(y·n).                                           (4.3)

`y·n = −√(1 − (x·n)²)`. If the thrust points along n, y·n is zero and the plane
no longer tells the roll angle; the code sets `ω_x = 0` when `(y·n)²` is not
above one machine epsilon. The angular acceleration of the command is set to
zero. Where û′ is continuous, `û″` is of the order of `(g/v)²`, at most about
10⁻³ rad/s² early in a gravity turn, small against what a controller has at
hand. Where the turn starts or stops, the rate jumps, and no vehicle can follow
a jump: the controller's own limits take over.

## 5. Ascent through the atmosphere

### 5.1 Equation of motion

A point mass with thrust along û and drag against the air-relative velocity:

  v′ = (τF_v − p_a A_e)/m û − (D/m) v_a/|v_a| + g(r),
  v_a = v − Ω × r − w,  m′ = −τṁ.                                  (5.1)

w is the wind. In the air a launcher cannot fly at an angle of attack worth
mentioning, so the steering has to be such that gravity alone does the turning:
the **gravity turn**, `û = v_a/|v_a|`.

### 5.2 The rate of the direction

The command is an inertial attitude, so its rate is the rate of the inertial
components of v̂_a. From (5.1) with a steady, uniform wind,

  v_a′ = T/m û − D/m û + g − Ω × v,  Ω × v = Ω × (v_a + Ω × r)     (5.2)

(the wind's part `Ω × w`, below 0.01 m/s², is left out). Thrust and drag are
along û. With the projector `𝒫 = 1 − ûûᵀ`

  û′ = 𝒫[g − Ω × (v_a + Ω × r)]/|v_a|.                             (5.3)

There is *one* `Ω × v_a` here, not the two of the Coriolis acceleration. In the
rotating frame the rate has two; seen from the inertial frame the turning of the
frame itself gives one back.

On a planet that is flat and does not rotate, (5.3) has the size

  ψ′ = (g/v) sin ψ,                                                (5.4)

Wie's (4.21b). On a sphere ψ is measured from a vertical that itself turns by
`v sin ψ/r`, so the angle from the local vertical obeys
`ψ′ = (g/v − v/r) sin ψ`, and in a circular orbit it does not change.

### 5.3 Three closed forms

They assume constant g, no drag, no rotation.

**(a) Vertical flight**, constant thrust and mass flow. `v′ = c ṁ/m − g` gives

  v = c ln(m₀/m) − g t,
  y = c t [1 − ln(m₀/m)/(m₀/m − 1)] − g t²/2,                       (5.5)

with `m = m₀ − ṁt`: the integral of `ln(m₀/m)` over time is
`t − (m/ṁ) ln(m₀/m)`, and `m/(ṁt) = 1/(m₀/m − 1)`. This is Wie (4.9), (4.10).

**(b) Gravity turn with constant `n = T/(mg)`.** `v′ = g(n − cos ψ)` and (5.4).
Let `z = tan(ψ/2)`, so `sin ψ = 2z/(1 + z²)`, `cos ψ = (1 − z²)/(1 + z²)`,
`dψ = 2dz/(1 + z²)`. Then

  dv/v = (n − cos ψ)/sin ψ dψ = [(n − 1)/z + 2z/(1 + z²)] dz,
  v = C z^{n−1} (1 + z²),                                           (5.6)

and `dt = v dψ/(g sin ψ) = v dz/(g z)`:

  t = (C/g) [z^{n−1}/(n − 1) + z^{n+1}/(n + 1)],                   (5.7)

between two values of z, for n ≠ 1. `dy = v cos ψ dt`, `dx = v sin ψ dt` give

  y = (C²/g) [z^{2n−2}/(2n − 2) − z^{2n+2}/(2n + 2)],
  x = (2C²/g) [z^{2n−1}/(2n − 1) + z^{2n+1}/(2n + 1)].             (5.8)

Wie mentions that such results exist and refers to another book for them. They
are usually credited to Culler and Fried (1957), which was not read here.

**(c) The pitch-over.** A vertically rising vehicle of speed v₀ tilts its thrust
at once to the angle κ from the vertical and holds it. Let e be the unit vector
in the plane of flight perpendicular to the thrust, on the side away from the
vertical. Neither thrust nor (nearly) drag has a part along e, gravity has
`g sin κ`, and the velocity starts with `−v₀ sin κ`. The velocity therefore
lines up with the thrust when

  −v₀ sin κ + g t sin κ = 0,  t = v₀/g,                            (5.9)

whatever the thrust, its history, or κ. Drag along the velocity shortens it. For
v₀ = 100 m/s this is 10.2 s, with an angle of attack that falls from κ to zero.
The launcher passes through small angles at a low speed, which is why the kick
belongs early in the flight.

*In wind* the law compares the thrust with v_a, not with v. A uniform horizontal
wind w_d toward downrange changes the condition to
`−v₀ sin κ + g t sin κ − w_d cos κ = 0`, so t grows by `w_d/(g tan κ)`: 12 s for
10 m/s and κ = 5°. A head wind takes as much off. A small kick angle is at the
mercy of the wind; a pitch table is not.

### 5.4 The law

Inputs of the program: the ground-relative azimuth β_r of the launch plane, the
speed v₀ at which the pitch-over begins, the greatest turning rate ω_m of the
command, and either the kick angle κ or a table of the angle from the vertical
against `|v_a|`. `0 < κ < π/2`, table angles in `[0, π]`, at most 16 knots.

Geometry of a call. E, N, U are the rows of `east_north_up` at the inertial
position (the planet is a figure of revolution, so the "longitude" of the
inertial position does). `d = sin β_r E + cos β_r N`, `n = U × d`.

Phases, tested once per call in this order:

1. *Vertical rise* until `|v_a| ≥ v₀`. Then *pitch-over*, or *pitch table* if
   the program has one.
2. *Pitch-over* until the velocity has turned to the kick angle,
   `atan2(v_a·d, v_a·U) ≥ κ`. Then *gravity turn*.

Target direction ĉ:

- vertical rise: U. The vehicle stands on the pad in this direction, so the
  command takes it at once, and its rate is `Ω × U`.
- pitch-over: `cos κ U + sin κ d`; pitch table: the same with the angle from the
  table.
- gravity turn: `v_a/|v_a|`; if `|v_a| = 0`, the direction of the last call,
  with the rate zero.

Outside the vertical rise the command follows the target at no more than ω_m.
Let ê be the last direction, Δt ≥ 0 the time since then,
`δ = atan2(|ê × ĉ|, ê·ĉ)` the angle left, and `ŵ` the unit vector perpendicular
to ê closest to ĉ:

  χ = min(δ, ω_m Δt),  û = cos χ ê + sin χ ŵ,  (û = ĉ if χ = δ).  (5.10)

If ê and ĉ are opposite, no ŵ is closest, and the substitute of
`closest_perpendicular` applies.

The rate û′ tells the controller how the command goes on until the next call,
and whoever holds the command between two calls may carry it on with û′. Let
`t̂ = cos χ ŵ − sin χ ê`, the unit vector along the turn at û.

- The limit acts (χ < δ):

    û′ = min(ω_m, (δ − χ)/Δt) t̂,  and 0 if Δt = 0.                 (5.11)

  In the last stretch the rate falls, so that the command does not run past the
  target within a period as long as this one.
- Pitch-over, target reached: `û′ = Ω × û`. The target is fixed to the ground.
- Gravity turn, target reached: (5.3), shortened to ω_m if it is longer.
- Pitch table, target reached: `û′ = (χ/Δt) t̂`, 0 if Δt = 0. This is a backward
  difference. It lags by half a call and carries the noise of the measured
  speed, divided by Δt; the exact rate would need the drag.

"Reached" is `δ ≤ ω_m Δt` plus 8 machine epsilons for the rounding of an angle
between unit vectors. Without that a target that is met but for rounding would
count as missed when Δt = 0.

Why follow, and not jump: the same few lines limit the pitch-over, take gusts
out of the direction of the gravity turn, and join the phases.

*Error of the period.* Carried on with û′ between calls, the command is off by
the second order in Δt. Over a gravity turn of 110 s with drag, J2 and rotation
the position differs from an independent integration (SciPy 1.18.1, DOP853) by
4 cm at Δt = 0.1 s, 1 cm at 0.05 s and 0.7 mm at 0.0125 s, the velocity by
1 mm/s at 0.1 s.

The attitude follows from û, û′ and n by section 4, the throttle by section 6.
The memory is the phase, û and the time.

*Assumption.* The azimuth of the plane is held against the local north. Along a
great circle the azimuth changes; over the 100 km of a first stage by less than
a degree. It only enters the pitch-over, a pitch table and the roll angle.

## 6. Throttle limits

`EngineCapability` gives the thrust `τF_v − p_a A_e` for a throttle τ between
τ_min and τ_max.

**Dynamic pressure.** With the largest value q_m and a fade Δq,
`x = (q − q_m + Δq)/Δq` held in [0, 1],

  τ_q = τ_max − (τ_max − τ_min)(3x² − 2x³).                        (6.1)

The polynomial has zero slope at both ends, so τ_q is once continuously
differentiable. At q_m the engines run at their least throttle.

Does that keep q below q_m? With the scale height `H_ρ = −ρ/(dρ/dh)`,

  q′ = q [2v′/v − h′/H_ρ],                                         (6.2)

so q stops growing if `v′ ≤ v h′/(2H_ρ)`. If that holds with the least throttle
at q = q_m, then `q ≤ q_m` is a set that the motion cannot leave. In numbers of
a large booster: v = 400 m/s upward and H_ρ = 7 km allow 11 m/s² of acceleration
on top of the 9.8 m/s² that gravity takes. If a vehicle cannot throttle that far
down, no limiter can hold q.

*Speed of this loop.* A small change of the throttle changes v′ by `F_v/m`, and
`∂q/∂v = ρv = 2q/v`. So q approaches its equilibrium at the rate

  ω_q = (2q/v)(F_v/m)(τ_max − τ_min) S′/Δq,  S′ ≤ 3/2.             (6.3)

The engine follows with a lag, and `ω_q` times the lag must stay well below one.
For q = 30 kPa, v = 400 m/s, F_v/m = 20 m/s², a throttle range of 0.6 and
Δq = 5 kPa, ω_q is at most 0.54 rad/s. (6.3) is Zipfel's autothrottle
with the gain `(τ_max − τ_min)S′/Δq`; his time constant (8.30) is twice `1/ω_q`
(section 15).

**Axial acceleration.** The structure feels thrust minus drag over mass, which
is at most thrust over mass. The throttle that gives thrust over mass a_m is

  τ_a = (m a_m + p_a A_e)/F_v.                                      (6.4)

**Both.** The lesser of the two holds both limits. To avoid a kink in the
throttle use

  smin(a, b; w) = min(a, b) − max(w − |a − b|, 0)²/(4w).          (6.5)

It is never above the minimum, equals it once a and b differ by w, lies below it
by at most w/4, and has continuous first derivatives: for a ≤ b its slope in a
is `1 − max(w − (b − a), 0)/(2w)`, which is 1/2 at a = b from either side and 1
at b − a = w. The throttle is

  τ = max(smin(τ_q, τ_a; w), τ_min).                                (6.6)

τ_a must enter (6.5) *before* it is cut at τ_max. Cut first, it would equal τ_q
at full throttle and cost w/4 all the way up. If `τ_a < τ_min` no throttle holds
the acceleration limit; engines have to be shut down. The function reports that.

*Assumption.* The limits act on the commanded throttle. The lag of the engines
adds an overshoot of about the lag times the rate of change of q or m. Between
two calls the throttle is held while the mass falls, so thrust over mass grows
above a_m by the fraction `a_m Δt/c`: 0.8 percent per second for a_m = 30 m/s²
and c = 3560 m/s.

## 7. Thrust in vacuum: three arcs

`p_a = 0` from here on. (At 60 km it is 22 Pa: 0.6 kN on 30 m², of 10 MN.)
Thrust is `τF_v`, the exhaust velocity c does not depend on the throttle. Full
throttle holds until thrust over mass reaches a_m, then the throttle holds a_m,
then the least throttle is reached and the acceleration grows again:

| Arc | from mass | to mass | acceleration at time s into the arc | duration |
|---|---|---|---|---|
| 1 | m | `m₁ = τ_max F_v/a_m` | `c/(T₁ − s)`, `T₁ = m/(τ_max ṁ)` | `max(m − m₁, 0)/(τ_max ṁ)` |
| 2 | `min(m, m₁)` | `m₂ = τ_min F_v/a_m` | a_m | `(c/a_m) ln(min(m, m₁)/m₂)` if positive, else 0 |
| 3 | `m₃ = min(m, m₂)` | 0 | `c/(T₃ − s)`, `T₃ = m₃/(τ_min ṁ)` | until cut-off |

In arc 2, `m′ = −a_m m/c`. "No limit" is a large a_m: arc 1 then lasts to the
end.

**Integrals.** For one arc, from its own start to s, with `x = s/T₁`:

  constant thrust: l = c ln(T₁/(T₁ − s)), j = T₁ l − c s,
      p = T₁ j − c s²/2;                                            (7.1)
  constant acceleration: l = a_m s, j = a_m s²/2, p = a_m s³/3.    (7.2)

(7.1) follows from `s/(T₁ − s) = −1 + T₁/(T₁ − s)`, used once for j and twice
for p. An arc that starts at the time t₀ adds

  L += l,  J += j + t₀ l,  P += p + 2t₀ j + t₀² l.                 (7.3)

Taken literally, (7.1) subtracts nearly equal numbers when the arc is short: p
is of third order in x, and what it is made from is of first order. At x = 0.03,
ten seconds of a burn that could last 330 s, single precision keeps three digits
of p. Let R be the logarithm without its first two terms:

  R = −ln(1 − x) − x − x²/2 = x³ Σ_{k≥0} x^k/(k + 3),               (7.4)
  l = c(x + x²/2 + R),  j = cT₁(x²/2 + R),  p = cT₁²R,

which is (7.1) again. The series is used for x < 0.1, with 16 terms; the first
one left out is less than 10⁻¹⁶ of the first.

**Duration for a velocity change** Δ: spend it arc by arc. In arc 1
`s = T₁(1 − e^{−Δ/c})`, in arc 2 `s = Δ/a_m`, in arc 3 as in arc 1 with T₃. A Δ
above 5c counts as 5c. It would leave less than `e^{−5}`, 1/148, of the mass,
less than any stage weighs empty, and the acceleration has no bound where the
mass ends. The duration for 5c is the longest that anything below uses.

**Mass** after any of it: `m e^{−L/c}`, for every throttle history.

## 8. The best direction of thrust

**Problem.** `r′ = v`, `v′ = g(r) + a(t) û`, with a(t) given. Choose û(t) to
reach a radius, a speed, a flight-path angle and a plane in the least time.
Since mass flows out all the time, least time is least propellant.

**Conditions** (Pontryagin). With the costates p_r, p_v,
`ℋ = p_r·v + p_v·(g + a û) + const` is greatest for `û = p_v/|p_v|`, and

  p_v′ = −p_r,  p_r′ = −(∂g/∂r) p_v.                               (8.1)

*Assumption 1: gravity is uniform.* Then p_r is constant and p_v is linear in
time. Scaled to a unit vector λ at some time t_λ,

  û(t) = w/|w|,  w = λ + λ′(t − t_λ),  λ′ ∝ −p_r.                  (8.2)

(Should w pass through zero, it has no direction at that instant; the code then
takes λ.)

*Assumption 2: the place along the orbit is free.* A free component of the final
position has a zero costate (transversality). Let θ̂ be the downrange horizontal
at cut-off, r̂ the vertical there:

  λ′·θ̂ = 0.                                                        (8.3)

The tangent of the angle of the thrust above that horizontal is
`(λ_r + λ′_r(t − t_λ))/λ_θ`, linear in time: the **linear tangent law**. Out of
the plane the same holds with n for r̂. If the downrange position were
prescribed, the denominator would be linear too (the bilinear law); with no
condition on the position at all, λ′ = 0 and the direction is fixed.

(4.19) of Wie, `tan φ = (1 − t/t_f) tan φ₀`, is the case in which also the final
vertical velocity is free: then `p_v·r̂ = 0` at t_f, and the thrust ends
horizontal. An insertion prescribes that velocity, and the thrust in general
ends below or above the horizontal.

**What uniform gravity costs.** With a gradient, `p_v″ = (∂g/∂r) p_v`, of the
size `μ/r³`. Over a burn of T = 300 s, `μT²/r³ = 0.13`: the line bends by a few
percent. The time is stationary at the optimum, so the loss is of the order of
the square of that. Compared with a numerical optimum (Pontryagin's equations
with central gravity, solved by shooting with SciPy 1.18.1) for four states like
those after staging:

| Start: altitude, speed, angle above the horizontal | mass, thrust, c | optimum | this law |
|---|---|---|---|
| 65 km, 1800 m/s, 28° | 1450 t, 14.70 MN, 3560 m/s | 294.921 s | 294.925 s |
| 60 km, 1600 m/s, 22° | 1450 t, 14.70 MN, 3560 m/s | 300.744 s | 300.756 s |
| 65 km, 1800 m/s, 28° | 1450 t, 12.25 MN, 3560 m/s | 356.030 s | 356.041 s |
| 80 km, 2400 m/s, 20° | 1000 t, 14.70 MN, 3700 m/s | 198.734 s | 198.735 s |

The most it costs is 0.012 s, 48 kg of 1240 t of propellant. With `λ′ ⊥ λ` in
place of (8.3) the second case takes 300.787 s. The exact condition on a sphere,
`n·(v × p_v + r × p_r) = 0`, gives the optimum to the millisecond, but it
couples λ′ to λ and slows the iteration of section 9 down. The numbers are round
values chosen for the test, near public readings of Starship flights; they are
not data of the vehicle.

## 9. Orbit insertion by prediction and correction

**Target.** Radius r_f, speed v_f, flight-path angle γ_f above the horizontal,
and the plane with normal n; the flight goes along `n × r̂`. At one apsis of an
orbit with the radius r_f here and r_a at the other apsis, `γ_f = 0` and

  v_f² = 2μ r_a/(r_f(r_f + r_a)).                                  (9.1)

**Unknowns.** λ (2), λ′ in the span of r̂ and n (2), T (1): five, for five
conditions. T enters through the *velocity to be gained* `v_go = L(T) λ`.

### 9.1 Reference time

Expand (8.2) for small turns. With `s` from now and `λ′_⊥ = (1 − λλᵀ)λ′`,
`û = λ + λ′_⊥(s − t_λ) + …`. The thrust adds the velocity
`∫a û ds = Lλ + (J − t_λ L)λ′_⊥`. Choose

  t_λ = s̄ = J/L,                                                   (9.2)

the mean time weighted with the acceleration. To first order the turning then
does not change the velocity, and velocity and position separate. The position
gains `∫(T − s)a û ds`, and since `∫a(s − s̄)ds = 0`,

  ∫(T − s)a û ds = (T − s̄)L λ − H λ′_⊥,
  H = ∫a(s − s̄)² ds = P − J²/L.                                   (9.3)

The minus sign is right: thrust given early raises the final position more than
thrust given late.

### 9.2 Prediction

RK4 with 16 steps in each arc of section 7 that has a duration, on
`(r′, v′) = (v, g(r) + a(s)û(s))` with the full gravity of the planet and û from
(8.2) without expansion. Steps end where arcs end, because the acceleration has
a kink there. This gives r_p, v_p. The number of steps is fixed, so the error
falls at least with T⁵ and vanishes as the burn ends: 3 m and 0.05 m/s for a
burn of 290 s from the first state of section 8, 5 mm and 0.02 mm/s for half
that duration.

### 9.3 Correction

Wanted state at the predicted place: r̂ is the unit vector in the plane closest
to r_p, `θ̂ = n × r̂`,

  r_d = r_f r̂,  v_d = v_f(sin γ_f r̂ + cos γ_f θ̂),
  Δr = r_p − r_d,  Δv = v_p − v_d.                                  (9.4)

Δr·θ̂ = 0 by construction: the downrange position is free.

First-order corrections, from (9.3) with the change of gravity left out:

  v_go ← Lλ − Δv,  λ ← v_go/|v_go|,  T ← duration for |v_go|,      (9.5)
  δλ′_⊥ = b,  b = [Δr − (T − s̄)Δv]/H,                              (9.6)

with s̄ and H for the new T. If v_go is zero, λ stays.

(9.6) wants the radial and the normal component of `λ′_⊥`, while (8.3) gives λ′
itself two components, x along r̂ and y along n. With `λ_r, λ_n, λ_θ` the
components of λ, `(1 − λλᵀ)(x r̂ + y n)` has the components
`(1 − λ_r²)x − λ_rλ_n y` and `−λ_rλ_n x + (1 − λ_n²)y`. The determinant is
`1 − λ_r² − λ_n² = λ_θ²`, so

  x = [(1 − λ_n²)b_r + λ_rλ_n b_n]/λ_θ²,
  y = [λ_rλ_n b_r + (1 − λ_r²)b_n]/λ_θ²,                            (9.7)
  λ′ ← (λ′·r̂ + x) r̂ + (λ′·n + y) n.

Three guards keep the numbers finite while an iteration is far off. None changes
where it converges.

- λ_θ² in (9.7) is not taken below 1/4. Thrust straight up cannot be turned
  toward up; near there the first-order gain means nothing.
- T is not taken below the freeze time of section 9.4,
- nor above the duration for 5c of section 7.

And one that can: `|λ′| ≤ ω_m`. At the time t_λ the direction turns at the rate
`|λ′_⊥|`, and never faster when λ′ ⊥ λ, so ω_m is about the greatest turning
rate that the vehicle can follow. If this bound acts at the solution, the radius
gives way and the velocity is still met: by 11 km from a state 79 s before the
cut-off that is 50 km too low and climbs with 2° only.

**Convergence.** The iteration is Newton's method with an approximate
derivative, so the miss falls by a constant factor per pass. What the derivative
leaves out is the bending of (8.2) at large turns, the turning of r̂ with the
downrange position, and the gradient of gravity. The factor grows with the turn
`|λ′|T`: 0.28 at 1.1 rad, 0.43 at 1.6 rad, 0.65 at 2.2 rad. From the staging
states of section 8 the first solution takes 12 to 20 passes to a miss of
centimetres. Afterwards the last solution is a very good start and two passes
per call are enough.

*Where it works.* 1000 random starts at 55 to 110 km, 1000 to 4000 m/s, 0 to 50°
above the horizontal and up to 2° out of the plane, with a thrust over weight of
0.7 to 2, an acceleration limit of 25 to 60 m/s² and circular orbits at 150 to
400 km: 995 ended within 24 m, 0.5 m/s and 0.01° of the target, with 24 passes
in the first call, two in later ones and one call per second. The other five
start fast and flat (above 2700 m/s, below 8°) for orbits above 340 km. Their
`|λ′|T` is above 6 rad; two of them still ended within 36 m. A second thousand,
drawn anew and flown in C++, also left five outside: 2800 to 3900 m/s, below 8°,
orbits above 300 km, `|λ′|T` above 5.8 rad, four of them within 84 m and one 39
km low. The law fails where a coast is due, which it does not have: near orbital speed far below the orbit.
A start with too little thrust, which falls back into the air, fails too. In
every case the reported miss shows it.

**First guess.** λ along `v_d − v` with r̂ from the present position, or along
v_d if nothing is missing; λ′ = 0; t_λ = t.

**From call to call.** The pair (λ, λ′) and the time to which λ refers describe
the direction for all t. A new call has another s̄. The same directions referred
to the new time t + s̄ are

  w = λ + λ′(t + s̄ − t_λ),  λ ← w/|w|,  λ′ ← λ′/|w|,               (9.8)

exactly, since (8.2) does not change when w is scaled. With a perfect model the
stored solution stays a solution and the miss stays zero.

### 9.4 The last seconds

(9.5) divides by `L ≈ aT`, (9.6) by `H ≈ aT³/12`. An error of 10 m in the
position asks for a turn of the thrust by `δλ′ T = 120/(aT²)`. With 60 m/s² that
is 0.02 rad for T = 10 s and 2 rad for T = 1 s. No position can be corrected in
the last seconds, and trying makes the thrust swing. So:

- For `T ≤ T_f` (the **freeze time**, an input; about 10 s) λ and λ′ stay as
  they are. The direction keeps turning along (8.2).
- Only the cut-off time is updated, from the orbital energy
  `ℰ = v²/2 − μ/r`, which sets the semi-major axis. The predictor gives
  (r_p, v_p) for the present T, and thrust changes the energy at the rate
  `a û·v`. Two Newton steps,

    T ← T + (ℰ_f − ℰ_p)/(a(T) û(T)·v_p),  ℰ_f = v_f²/2 − μ/r_f,    (9.9)

  none of which adds more than T_f. T stays between 0 and the duration for 5c.
  A step is left out if the denominator is not positive (thrust against the
  flight).
- If thrust is lost and T grows beyond T_f again, the next call steers again.

J2 is left out of ℰ. It changes the energy by the same amount at the target and
at a point some metres away from it.

### 9.5 One call

The memory is a phase, the steering (λ, λ′, t_λ) and the time of the cut-off
t_c. At the time t:

1. *Start* (first call): the first guess, T from `|v_go|`. Otherwise
   `T = t_c − t`, held between 0 and the duration for 5c.
2. T = 0, or the phase is *Finished*: the engines are off. The phase is
   *Finished* from now on, t_c stays (t_c = t in the first call), and the
   direction is û(t_c) at rest. The engines are not lit again, whatever the
   state.
3. T > T_f: refer the steering to t + s̄ (9.8), then N times predict (9.2) and
   correct (9.3), N = `first_iterations` in the first call and `iterations`
   later. The phase is *Steering*.
4. T ≤ T_f: the two steps of (9.9). The phase is *Frozen*, or *Finished* if they
   end at T = 0.

Then `t_c = t + T`, the direction and its rate are û(t) and û′(t) of (8.2), the
throttle is `(m a_m + p_a A_e)/F_v` held in the throttle range, and the attitude
follows by section 4 with the n of the target. The reported miss is that of the
last prediction. *The engines have to stop at t_c*, not at the next call: a
delay of δ adds the speed aδ.

### 9.6 What error remains

The model that matters is the thrust. If it is off by the fraction ε,

- the speed is off by at most `ε a δ`, where δ is the time from the last call to
  the cut-off: 0.03 · 60 · 1 = 1.8 m/s for calls once per second. Calling more
  often near the end shrinks it in proportion;
- the radius is off by at most about `ε a T_f²/2` times the radial share of the
  thrust. Before the freeze every call starts from the measured state and the
  error does not add up;
- the energy, and with it the semi-major axis, is right to the first of these
  two. A radius error Δr therefore comes with the speed error `−(μ/r²)Δr/v`.

An engine that fails changes `EngineCapability` at the next call. Nothing else
is needed. If it fails when the direction is frozen, the burn takes ΔT longer,
and gravity less the centrifugal acceleration, `g − v²/r`, has that much more
time.

In the arc of held acceleration guidance counts on a_m, but the throttle is held
over a period while the mass falls. The speed is then off by up to
`a_m² δ²/(2c)`, 0.17 m/s for 35 m/s² and one second.

Flights from the first state of section 8 with J2, T_f = 10 s, one call per
second, no acceleration limit unless stated, as measured in the tests:

| Flight | radius | speed | angle |
|---|---|---|---|
| exact model | −1 mm | −10⁻⁶ m/s | −2·10⁻⁶ ° |
| thrust and mass flow +3 % | −8.3 m | +0.37 m/s | +0.005° |
| thrust +3 %, mass flow right | −6.7 m | +1.30 m/s | +0.003° |
| thrust and mass flow −3 % | +7.2 m | −0.56 m/s | −0.002° |
| thrust −3 %, mass flow right | +8.1 m | −0.44 m/s | −0.003° |
| one of six engines lost after 0, 60, 150 or 270 s | < 1 mm | < 10⁻⁶ m/s | < 10⁻⁶ ° |
| one of six lost after 290 s, 5 s before the end | +13 m | −0.015 m/s | −0.006° |
| four of six lost after 286 s, 9 s before the end | +1 mm | −10⁻⁵ m/s | +3·10⁻⁶ ° |
| ±10 m of noise in each coordinate, thrust and flow −3 % | +11 m | | |
| 1250 t, acceleration limit 30 m/s², three arcs | −0.8 m | +0.001 m/s | 2·10⁻⁴ ° |

With T_f = 1 s in place of 10 s the noise swings the thrust at the full 2°/s
that it was allowed.

## 10. Slew about the eigenaxis

Two attitudes q₀ and q₁ at rest differ by one rotation about one axis (Euler),
`q_e = q₀* ⊗ q₁ = (cos(θ_f/2), ê sin(θ_f/2))`. The axis ê has the same
components in both frames. `q_e` and `−q_e` are the same rotation, about ê by
θ_f and about −ê by `2π − θ_f`. Taking the one with a scalar part that is not
negative gives the short way, `θ_f = 2 atan2(|e|, q_e0) ≤ π`. Near a half turn
both ways are equally long and rounding would choose. A flip after staging has
to go the intended way round, so a second constructor takes an axis a in body
components and picks the sign with `e·a > 0`, even if that is the long way. If
`e·a = 0`, the axis a does not tell, and it takes the short way. Equal attitudes
leave `e = 0`: the axis is then x, and every duration is zero. Attitudes that
differ only by rounding leave an e of a few machine epsilons with an arbitrary
direction. The sign of `e·a` would then send the vehicle once around in half of
all cases, so for `|e| ≤ 8ε` the short way is taken as well.

The command turns about ê by an angle θ(t) that rises from 0 to θ_f:

  q = q₀ ⊗ (cos(θ/2), ê sin(θ/2)),  ω = θ′ê,  α = θ″ê,            (10.1)

in commanded-frame components. For `|θ″| ≤ A` and `|θ′| ≤ W` the quickest θ
speeds up with A, coasts at W, and slows down with −A (a double integrator with
bounded acceleration and speed). With `t_r` the duration of each ramp and t_f
that of the whole,

  θ_f ≥ W²/A:  t_r = W/A,        t_f = θ_f/W + W/A,
  θ_f < W²/A:  t_r = √(θ_f/A),   t_f = 2t_r.                        (10.2)

The two agree at `θ_f = W²/A`. The peak rate is `A t_r`. For t up to t_r,
`θ = At²/2`; then `θ = A t_r(t − t_r/2)`; in the last ramp
`θ = θ_f − A(t_f − t)²/2`. Before the start the command holds q₀, after the end
q₁.

Wie (§7.3.4) lets a saturated feedback produce the same three phases. Here the
command is given in time, and the feedback of `attitude_control` follows it with
ω and α fed forward.

*Assumptions.* The limits A and W are those of the vehicle about the axis ê: A
is torque over inertia, W for example what propellant or crew tolerate. The
torque is `Jα + ω × Jω`; about an axis that is not a principal axis it has a
part across ê. This path is not the quickest a rigid body can do (Wie, Problem
7.11), but its whole course is known beforehand. Both attitudes are at rest; a
vehicle that still turns when the slew begins leaves an error to the feedback.

## 11. Named constants and choices

None of these is physics. The program and target values are inputs without
defaults.

| Constant | Value | Why |
|---|---|---|
| `PITCH_TABLE_CAPACITY` | 16 knots | storage |
| `AZIMUTH_TOLERANCE_IN_EPSILONS` | 16 | section 3 |
| `ARRIVAL_TOLERANCE_IN_EPSILONS` | 8 | section 5.4 |
| `STEPS_PER_ARC` | 16 | section 9.2 |
| `LEAST_DOWNRANGE_SHARE` | 1/4 | the least λ_θ² in (9.7): thrust 60° above the horizontal |
| `CUTOFF_NEWTON_STEPS` | 2 | (9.9): quadratic convergence from an error of a few percent |
| `LARGEST_VELOCITY_OVER_EXHAUST_VELOCITY` | 5 | section 7: a mass ratio of 148 |
| `SERIES_BOUND`, `SERIES_TERMS` | 0.1, 16 | (7.4) |
| `EQUAL_ATTITUDE_TOLERANCE_IN_EPSILONS` | 8 | section 10: rounding of the product of two quaternions |

## 12. Interface

Rust names; C++ has the same in `Flight::Guidance::Ascent`, with these
differences. A constructor `new` is `create` and throws `std::invalid_argument`.
A pair is a struct: `AscentUpdate` and `InsertionUpdate { command, memory }`,
`DirectionAndRate { direction, rate }`, `PointMassState { position, velocity }`.
`PitchProgram` is made by `gravity_turn(kick_angle)` or `from_table(table)`.

```text
launch_azimuths(planet, position [m], orbital_speed [m/s], inclination [rad])
  -> LaunchAzimuths { count, solutions[2] }        northward first, the
                                                   entries beyond count zero
     LaunchAzimuth { inertial_azimuth, relative_azimuth [rad, 0..2 pi),
                     relative_speed [m/s], orbit_normal }
attitude_along(direction, direction_rate [1/s], plane_normal) -> AttitudeCommand
LinearTangent { vector, slope [1/s], reference_time [s] }            Eq. (8.2)
  .direction(t), .direction_and_rate(t), .referred_to(t)             Eq. (9.8)

LoadLimits::new(largest_dynamic_pressure [Pa], dynamic_pressure_fade [Pa],
                largest_acceleration [m/s^2], throttle_fade [-])
smooth_minimum(a, b, width)                                          Eq. (6.5)
limited_throttle(limits, engines, mass, ambient_pressure, dynamic_pressure)
  -> ThrottleCommand { throttle, acceleration_limit_holds }

AscentProgram::new(downrange_azimuth [rad], pitch_over_speed [m/s],
                   largest_turn_rate [rad/s], pitch, limits)
  pitch: GravityTurn { kick_angle [rad] } or Table(angle [rad] over speed [m/s])
AscentMemory::on_the_pad(time) ; fields phase, direction, time
atmospheric_ascent(program, engines, planet, navigation, memory)
  -> (AscentCommand { attitude, direction, direction_rate,
                      throttle: ThrottleCommand }, memory)

ThrustProfile::new(engines, mass, largest_acceleration)
  .integrals(T) -> ThrustIntegrals { velocity_change L, first_moment J,
                                     second_moment P; .mean_time(), .spread() }
  .duration_for(velocity_change), .longest_duration(), .mass_after(T),
  .acceleration(t), .arc_duration(arc, T), .arc_acceleration(arc, s)
InsertionTarget::new(radius, speed, flight_path_angle, plane_normal)
InsertionTarget::at_apsis(planet, radius, opposite_radius, plane_normal)
InsertionSettings::new(largest_acceleration, largest_turn_rate, freeze_time,
                       first_iterations, iterations)
InsertionMemory::start() ; fields phase, steering, cutoff_time. In the phase
                           Start the others are not read.
predicted_cutoff(planet, profile, steering, t, position, velocity, T)
  -> (position, velocity)
orbit_insertion(target, settings, engines, planet, navigation, memory)
  -> (InsertionCommand { attitude, direction, direction_rate, throttle,
        engine_on, time_to_go, cutoff_mass, position_miss, velocity_miss },
      memory)

EigenaxisSlew::new(start_time, from, to, largest_rate, largest_acceleration)
EigenaxisSlew::about(start_time, from, to, body_axis, largest_rate,
                     largest_acceleration)
  fields axis, angle, ramp_duration, duration, ... ; .command(time)
  -> AttitudeCommand
```

Constructors reject what is not finite, not positive, or out of range. The laws
themselves do not fail. *Navigation has to be finite, and the caller checks it.*
The laws do not, and the output need not show a bad number, because `min` and
`max` drop it: the command can be finite and wrong, down to engines switched
off. A law is a pure function, so a call can simply be left out. The last
command stands, its direction carried on with its rate, the memory stays, and
the burn still ends at the stored cut-off time. The insertion of section 9.6
with one call in ten seconds instead of ten ends 9 cm off with an exact model.

## 13. Tests

*Launch azimuth.* `n·ẑ = cos i`, `n·r = 0`, and `v_rel + Ω × r` has the inertial
azimuth β; the count is 0, 1, 2 below, at and above the latitude, also for
retrograde orbits and the southern hemisphere; both solutions have the speed
(3.5); the numbers of section 3.

*Attitude along a direction.* The nose is û; y is −n; the shield faces downrange
on the pad and the ground in level flight; ω equals the finite difference of the
quaternion, also for a direction out of the plane; vertical flight is regular.

*Atmospheric ascent.* Vertical flight against (5.5); the turn against
(5.6)–(5.8) on a planet so large that it is flat; the time v₀/g of (5.9) for
several thrusts and kicks, in wind too; the turning rate within ω_m always;
(5.3) against the finite difference of the direction along a flight over the
rotating Earth, and with 2Ω × v_a in its place a visible error; a whole turn
with J2, rotation, drag and mass flow against an independent integration (SciPy,
DOP853), and its error of second order in the period; no angle of attack in the
gravity turn; a pitch table followed; zero velocity on the pad; vertical flight;
a turned inertial frame turns the command and nothing else.

*Throttle.* q stays below q_m in flight; thrust over mass stays below a_m; (6.5)
is below the minimum, meets it at w, and has a continuous slope; full throttle
well below both limits; the report when a_m needs less than the least throttle.

*Arcs.* The integrals against numerical quadrature across all three arcs; for
x = 10⁻³ to 10⁻¹² against the first two terms of their expansions, and in single
precision against double; duration and velocity change are inverse; no burn is
longer than that for 5c; acceleration is continuous where arcs meet.

*Insertion.* The converged solution meets the five conditions and λ′ has no
downrange component; (9.8) keeps the direction; the prediction against a fine
integration; flights to 200 km from the states of section 8 end at the target,
with orbital elements that `cosmos_astrodynamics` turns back into the state;
every row of the table in section 9.6, with the bounds derived there; a plane
error; an elliptic orbit and a flight-path angle that is not zero; 40 random
starts; burn time against the optimum of section 8: never below it, at most 0.02
s above; the commanded rate stays small to the end; a bound on `|λ′|` costs
height and not velocity; no burn after the end; nine calls of ten left out; a
turned frame turns the result. One pass of (9.6) and (9.7) restores a spoiled
slope over a flat planet to first order, with the thrust far out of the
horizontal and out of the plane; one pass per call keeps the solution; the
cut-off (9.9) against a bisection of the energy.

*The whole flight.* From a pad at 26° north through staging to a circular orbit
at 200 km and 30°, on both azimuths, into the plane of the launch and into the
one through the staging point: the limits hold on the way, the orbit is reached,
and the second plane costs less propellant.

*Slew.* q₀ and q₁ at the ends, at rest; rate and acceleration within the limits;
θ′ and θ″ are the derivatives of θ; angles from 10⁻⁹ to π; both ways round a
half turn; no slew when the attitudes are equal, differ in sign only, or differ
by rounding.

*Extremes.* Random input over many orders of magnitude (thrust over mass 0.01 to
1000 m/s², c from 300 m/s to 50 km/s, from half a planet's radius to 20, the
pad, vacuum, times that repeat or run backward), in both precisions: every
output is finite, every direction and quaternion has length one, every throttle
lies in the range of the engines.

*By another route, in C++.* The plane of the launch as a great circle; ω
integrated to the attitude; the turn seen from the rotating frame, with
centrifugal and Coriolis terms; the thrust moments as the end of a flight in
free space; the end of a burn flown on without thrust to its other apsis. The
strongest check of section 8 is a climb over a flat planet with a held
acceleration, where the optimum has a closed form. The tangent is linear in
time, the end conditions are integrals of `(1, tan θ)/√(1 + tan² θ)`, which are
square roots and inverse hyperbolic sines, and three equations are left for the
two constants of the tangent and T. The insertion finds the same burn time to
10⁻³ s and the same tangent to 2·10⁻⁵. Steering bent away from it costs time.

*Golden vectors.* `emit_ascent_guidance_golden.cpp` writes seven tables from the
C++, and the Rust recomputes them: `launch_azimuth`, `steering`, `throttle`,
`atmospheric`, `thrust_profile`, `insertion`, `slew`. Both languages do the same
operations in the same order, so they agree to the last digit except where the
compiler replaces a sine and a cosine of one angle by one call. The tolerances
are for other mathematical libraries. They follow from moving the result of
every library function by one unit in the last place.

## 14. Not covered

- The return of a booster to its launch site is not part of this library.
- Shaping the first stage for the least propellant: the kick angle or the pitch
  table is an input.
- Load relief in wind, bending, slosh: the attitude controller's part.
- A coast between two burns, and insertion with a prescribed downrange position.
- A start that is in the orbit already, but for noise. The thrust points along
  the missing velocity, whatever its size, so the noise chooses the direction.
  The caller should not start an insertion for less than a burn worth having.
- A start near orbital speed far below the orbit. The thrust then has to stand
  steeply and its angle passes far beyond 1 rad in one burn, outside the range
  of the linearization in section 9.3. The burn ends at the right energy and
  tens of kilometres low, and `position_miss` says so from the first call.
- Engine transients at start and shut-down. The thrust that remains after the
  cut-off command adds velocity which the caller can take off v_f.

## 15. Errors and doubts found in the sources

- **Humble (2.41a), p. 57.** The sign of the correction is reversed; section 3.
  The page as transcribed is all there is on this machine, so a slip of the
  transcription cannot be excluded. The text around it gives the same signs in
  words.
- **Humble (2.42), p. 57**, `sin β_I = cos β/sin i`. The spherical triangle of
  site, node and equator gives `cos δ = cos β/sin i` for the angle δ in the
  equator between node and site. By (2.41b) the left side is already
  `cos i/cos L`. Not used here.
- **Humble (2.61)–(2.63), p. 70.** He takes (2.62), `−g cos γ/v`, for the rate
  relative to the local horizontal and adds the rate (2.63) of the horizontal,
  `−v cos γ/r`, to get the inertial rate. But (2.62) already is the inertial
  rate at which gravity turns the velocity. Relative to the local horizontal the
  rate is `−(g/v − v/r) cos γ`. The sum counts the turning of the horizontal
  twice: in a circular orbit, where `g = v²/r`, it gives `−2v/r`, and the
  velocity turns at `−v/r`.
- **Wie p. 283** calls γ₀ in (4.19) the initial flight-path angle. It is the
  initial angle of the thrust, φ(0) by the equation itself. The law is the
  special case described in section 8.
- **Wie p. 283** concludes from a zero angle of attack that `N = D = 0`. The
  drag at zero angle of attack is not zero; (4.21a) leaves it out. (4.21b) is
  right with drag, because drag is along the path.
- **Zipfel (8.30), (8.31), p. 280.** The time constant of the throttle loop is
  `m/(ρV G_q G_F)`, not `2m/(ρV G_q G_F)`: the change of `ρV²/2` with V is ρV,
  not ρV/2. His loop is twice as fast as designed.
- **Zipfel (10.110), p. 444.** The transition matrix is garbled in the scan. Not
  used here.

## References on the web (accessed 2026-12-25)

- T. J. Brand, D. W. Brown, J. P. Higgins, *Unified powered flight guidance*,
  NASA-CR-134149, 1973,
  https://ntrs.nasa.gov/citations/19740004402
- P. Von der Porten, N. Ahmad, M. Hawkins, T. Fill, *Powered Explicit Guidance
  Modifications & Enhancements for Space Launch System Block-1 and Block-1B
  Vehicles*, AAS 18-136, https://ntrs.nasa.gov/citations/20180002035
- G. E. Townsend, A. S. Abbott, R. R. Palmer, *Guidance, flight mechanics and
  trajectory optimization, volume VIII: boost guidance equations*,
  NASA-CR-1007, 1968, https://ntrs.nasa.gov/citations/19680010980
