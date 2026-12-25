# Thrust-vector control: gimbal actuators, attitude feedback, bending filters and control allocation, from first principles

**Serves:** powered and coasting flight of a vehicle that is steered by turning
its engines, and by reaction-control jets outside the air: Starship, Super
Heavy, or any launch vehicle with a cluster of engines.
**Contract:** `Cosmos/VEHICLE_LIBRARY.md` (frames, units, signs, rules).
**Builds on:** `LaTeXandpdfs/SO3_SU2_Quaternions.tex` (SO(3), SU(2), the double
cover, `q' = ½ q ⊗ (0, ω)`), the fixed-size algebra and the struct-state RK4
step of `cosmos_numerical`, and the rigid body of `cosmos_dynamics`.
**Modules:** Rust `Cosmos/Rust/cosmos_dynamics/src/{gimbal,attitude_control}/`,
C++ `Cosmos/Source/Dynamics/{Gimbal,AttitudeControl}/`, golden vectors
`Cosmos/Rust/golden/attitude_control_*.tsv`.

Sections 2–8 are flight code: fixed-size data, no allocation, no failure path.
Section 9 is analysis and runs on the host only.

Page numbers are printed folios. Wie is the second edition of *Space Vehicle
Dynamics and Control*, Sutton the ninth edition of *Rocket Propulsion Elements*,
Zipfel the 2000 edition of *Modeling and Simulation of Aerospace Vehicle
Dynamics*.

## 0. What each source contributes, and where they differ

| Source | What this module takes from it |
|---|---|
| **Wie** | Quaternion feedback with gyroscopic decoupling, (7.74) (pp. 430–431), its gains `k = 2ω_n²`, `c = 2ζω_n` and Lyapunov function, (7.98)–(7.100) (pp. 438–439); the generalized second-order filter (2.30) and the notch depth (2.33) (pp. 137–139); the prewarped bilinear map (2.60) (p. 157); the relay with deadband and hysteresis, (7.171)–(7.172) (p. 479); the planar launch vehicle with one slosh pendulum, (9.1)–(9.4) (pp. 536–537). |
| **Zipfel** | The second-order actuator with a deflection and a rate limiter (§10.2.3.1, p. 425); the thrust force and moment of a gimbaled nozzle (§10.2.3.2, p. 426); gains by pole placement (10.74) (p. 415). |
| **Sutton** | Ranges of real gimbals (Table 18–1, p. 674; Table 18–2, pp. 679–680); roll control needs at least two vectorable nozzles (§18.2, p. 683). |
| **Pei; Ottander, Hall and Powers** (NASA, public) | The slosh-mass stations that attitude control destabilizes, with axial acceleration. An independent check of section 9. |
| **NASA SP-8036** (public) | Margins with which to begin a design, 6 dB and 40° (p. 27). |

Where they differ, and what is done here:

1. **Order of quaternion components.** Wie puts the scalar last; this library
   puts it first. The conversion is a named adapter (section 4.4).
2. **The short way round.** Wie's controller 3 multiplies the error by
   `sgn(q_4)` with `sgn(0) = 0` (7.72c, 7.78), so at exactly 180° it makes no
   torque. Here a canonical sign is used instead (section 4.3).
3. **Gains per axis.** Without gyroscopic decoupling Wie's Lyapunov function
   restricts the gains (7.72d, Problem 7.13). With it, any positive gains
   work (section 5.4). This agrees with his remark below (7.73): the matrices
   are `K = J diag(k_i)` and `C = J diag(c_i)`, and `K⁻¹C = diag(c_i/k_i)` is
   positive definite.
4. **Limits.** Wie scales the whole torque to keep the axis of rotation (7.79).
   Here the angular acceleration is clamped axis by axis, because then the
   Lyapunov argument survives the clamp (section 5.4).
5. **Actuator.** Wie models the engine servo as a lag in series with a
   hydraulic resonance (9.6); Zipfel as one second-order system with limits.
   Zipfel's is used, since its limits matter more than the extra lag. A lag, if
   it matters, can be put in series.
6. **Slosh.** Wie writes the equations about the centre of mass of the body
   without the pendulum; the contract writes them about the body-fixed origin O,
   with the lateral displacement of the slosh mass as a coordinate. Sections 9.3
   and 9.4 show they are the same system.

Section 15 lists errors found in the sources.

## 1. Frames and symbols

Body frame B, inertial frame I and the attitude quaternion are those of the
contract: `x` forward, `z` to the windward side, `y = z × x`; quaternions are
scalar-first, Hamilton, active, body to inertial.

| Symbol | Meaning | Unit |
|---|---|---|
| p, y | gimbal deflections, pitch about +y, then yaw about +z | rad |
| Δ, V | limits of a deflection and of its rate | rad, rad/s |
| T, d | thrust, unit thrust direction | N, – |
| r_g, r_c | gimbal point, reference point (usually the centre of mass) | m |
| q, q_c, q_e | attitude, commanded attitude, error `q_c* ⊗ q` | – |
| e_0, e | scalar and vector part of the error taken the short way | – |
| θ, ê | error angle in [0, π] and its axis, `e_0 = cos(θ/2)`, `e = ê sin(θ/2)` | rad, – |
| ω, ω_c, ω_e | angular velocity, commanded one (commanded frame), error (body) | rad/s |
| J | inertia about the centre of mass, body components | kg m² |
| ω_n,i, ζ_i | design natural frequency and damping ratio of axis i | rad/s, – |
| k_i, c_i | `2 ω_n,i²`, `2 ζ_i ω_n,i` | 1/s², 1/s |
| Ω_i, A_i | limits of angular velocity and angular acceleration, axis i | rad/s, rad/s² |
| α, τ | angular acceleration, torque about the centre of mass | rad/s², N m |
| T_s | sample time | s |

## 2. The wrench of a gimbaled engine

**Direction.** The engine points along `+x` at zero deflection. Turn it by `p`
about `+y`, then by `y` about `+z`, both right-handed and about the fixed body
axes:

  R_y(p) x̂ = (cos p, 0, −sin p),
  d(p, y) = R_z(y) R_y(p) x̂ = (cos p cos y, cos p sin y, −sin p).

This is the contract's direction, and the column of Zipfel's transformation
matrix (p. 426) with his η = p and ζ = y. `|d|² = cos²p + sin²p = 1`. As a
quaternion rotation it is `q_z(y) ⊗ q_y(p)`; that is a test.

**Wrench.** The thrust acts at the gimbal point. About a reference point,

  F = T d,  τ = (r_g − r_c) × F.

With `r_g − r_c = (−ℓ, 0, 0)` this gives `τ = Tℓ(0, −sin p, −cos p sin y)`,
Zipfel's moment. *Positive pitch and yaw deflections of a tail engine make
negative pitch and yaw torques.*

**Small angles.** `d = (1, y, −p) + O(p² + y²)`. With `r = r_g − r_c`,

  τ_x = T(−r_y p − r_z y),
  τ_y = T(r_z + r_x p),                                        (2.1)
  τ_z = T(r_x y − r_y).

**On a flexible vehicle** the engine turns with the structure at its mount. To
first order add the local rotation `(θ_y, θ_z)` of the structure to `(p, y)`.
`thrust_direction` takes the total. The contract does not say which module forms
the sum, so whoever couples this module to `flexible_body` has to.

**Not modeled:** the inertia of the swinging engine ("tail wags dog"), as in Wie
(p. 536). An engine of mass m_e whose centre of mass lies ℓ_e behind the gimbal
adds the side force `m_e ℓ_e δ''` to `Tδ`, which cancel at `√(T/(m_e ℓ_e))`. The
model needs an actuator bandwidth well below that frequency; the user must check
it.

## 3. The actuator

### 3.1 Equation

Each axis is the second-order system of Zipfel (p. 425) between the commanded
deflection δ_c and the deflection δ,

  δ'' + 2 ζ_a ω_a δ' + ω_a² δ = ω_a² δ_c,

with `|δ| ≤ Δ` and `|δ'| ≤ V`. State per axis: `(δ, v)`, `v = δ'`.

Published values: SSME gimbal ±10.5° in operation, 10 to 20 °/s, 30 rad/s²
(Sutton Table 18–2); missiles 10° and 100 °/s (Zipfel p. 427). They are test
inputs here, not defaults.

**Assumptions.** The limits form a box per axis, not a cone. The command passes
through the same angle limit before it is used, so the actuator is never asked
to go through its stop. The stop is inelastic: the actuator arrives and stays
until the command brings it back. The acceleration limit (30 rad/s² for the
SSME) is not enforced.

### 3.2 Limits as a projection

Clamping only the derivative does not keep a Runge–Kutta step inside the limits:
the stages and the sum overshoot, and the stored rate winds up. Instead let Π
map any pair of numbers into the admissible set:

  δ̂ = min(max(δ, −Δ), Δ),  v̂ = min(max(v, −V), V),
  if δ̂ = Δ:  v̂ ← min(v̂, 0);  if δ̂ = −Δ:  v̂ ← max(v̂, 0).      (3.1)

The last line is the inelastic stop. Compute the clamp as "if −Δ > δ then −Δ;
then if Δ < δ then Δ": the comparisons are false for NaN, so NaN stays NaN and is
not hidden as a limit. The right-hand side is evaluated on
`(δ̂, v̂) = Π(δ, v)`, never on `(δ, v)`, with `û = min(max(δ_c, −Δ), Δ)`:

  δ' = v̂,
  v' = w,  w = ω_a²(û − δ̂) − 2 ζ_a ω_a v̂,
  except v' = 0 when (v̂ = V and w > 0) or (v̂ = −V and w < 0).       (3.2)

At a stop no exception is needed: with `δ̂ = Δ`, `v̂ = 0` the acceleration is
`ω_a²(û − Δ) ≤ 0`.

**Step.** Classical RK4 on (3.2) with the command held, then Π once more. In the
flight simulation the actuators are part of a larger state. There the same
right-hand side is used, the thrust direction in every stage is taken from
`Π(state)`, and Π is applied after the step, next to the projection of the
quaternion.

### 3.3 What this guarantees

- **P1. The limits hold exactly.** Every deflection the physics sees and every
  stored state is an output of Π, and Π returns either the limit itself or a
  number that compared inside it. This is true in floating point, for any step
  size (even an unstable one) and any command.
- **P2. The mean rate over a step obeys the rate limit.** The RK4 weights
  `b = (1/6, 1/3, 1/3, 1/6)` are nonnegative and sum to one, and each stage rate
  is in `[−V, V]`. So `|δ_{n+1} − δ_n| = h |Σ b_j v̂_j| ≤ V h` before the final Π,
  and the clamp of δ only shortens it.
- **P3. Fourth order where no limit acts.** There Π is the identity in every
  stage and the step is plain RK4.
- **P4. Second order through the rate limit.** Let the rate reach V at the
  fraction x of a step, with acceleration w. The exact deflection gained in the
  step is `Vh − ½wx²h²`. For `x ≤ ½` the stage rates are
  `V − wxh, V, V − wxh, V` (the second stage is clipped, so its acceleration is
  zero and the third starts from the old rate), which gives `Vh − ½wxh²`. The
  error is

    −½ x(1 − x) w h²,  at most w h²/8 in size,                            (3.3)

  and for `x > ½` it is smaller. The next stored rate is V exactly (for
  `x ≤ 5/6`), so nothing accumulates. The size depends on where in the step the
  switch falls, so halving the step does not divide the error by four each time;
  the bound does shrink fourfold. Leaving the limit is smoother, because w
  passes through zero there.
- **P5. No wind-up.** v never exceeds V in the stored state, so the actuator
  leaves the rate limit in the step in which (3.2) says so.

Accuracy needs `ω_a h` well below one; the linear step is stable for
`ω_a h < 2.78` when `ζ_a = 1`, the real-axis limit of RK4.

**Closed form for tests.** From rest, for a command u small enough that no limit
acts and `ζ_a < 1`, with `ω_d = ω_a √(1 − ζ_a²)`,

  δ(t) = u [1 − e^{−ζ_a ω_a t}(cos ω_d t + (ζ_a ω_a/ω_d) sin ω_d t)].   (3.4)

On the rate limit the deflection grows linearly, and the actuator leaves it when
`w = 0`, that is at `δ = u − 2 ζ_a V/ω_a`.

## 4. Attitude error on SO(3)

### 4.1 Definition

Let R = R(q) and R_c = R(q_c) take body and commanded-frame components to
inertial components. The error is the rotation from body to commanded-frame
components,

  R_e = R_cᵀ R,  q_e = q_c* ⊗ q.                                   (4.1)

The commanded frame moves with angular velocity ω_c, given in commanded-frame
components. The error angular velocity in body components is

  ω_e = ω − R_eᵀ ω_c.                                               (4.2)

### 4.2 Kinematics

From `q' = ½ q ⊗ (0, ω)` and `(q_c*)' = −½ (0, ω_c) ⊗ q_c*` (conjugation
reverses products),

  q_e' = (q_c*)' ⊗ q + q_c* ⊗ q'
     = −½ (0, ω_c) ⊗ q_e + ½ q_e ⊗ (0, ω)
     = ½ q_e ⊗ [(0, ω) − q_e* ⊗ (0, ω_c) ⊗ q_e]
     = ½ q_e ⊗ (0, ω_e),

because `q_e* ⊗ (0, ω_c) ⊗ q_e = (0, R_eᵀ ω_c)`. In parts,

  e_0' = −½ e · ω_e,  e' = ½ (e_0 ω_e + e × ω_e),                    (4.3)

which is Wie (7.67) with his `ω × q = −q × ω`. Put `e_0 = cos(θ/2)`,
`e = ê sin(θ/2)` in the first equation: `−½ sin(θ/2) θ' = −½ sin(θ/2) ê · ω_e`,
so

  θ' = ê · ω_e.                                                       (4.4)

### 4.3 The short way

q_e and −q_e are the same rotation. Of the two, one has `e_0 ≥ 0` and turns
through `θ ≤ π`. Take the **canonical sign**: the first nonzero component of
`(e_0, e_1, e_2, e_3)` is positive. Then

- the error, and every torque made from it, is the same for `q` and `−q`, and
  for `q_c` and `−q_c`. In floating point it is the same number, because
  negating one factor negates every product and every rounded sum;
- at exactly 180° the sign is still defined and the torque is not zero. Either
  way round is equally short, and one is chosen.

No continuous rule can do this on all of SO(3): a continuous choice would be a
section of the double cover SU(2) → SO(3), and there is none. The jump sits at
θ = π. On both sides of it the torque turns the body away from θ = π, so the
closed loop leaves it. Noise larger than the angular velocity at θ ≈ π could
make the choice flicker; hysteresis is not implemented.

**Rotation vector.** `θ ê = 2 atan2(|e|, e_0) e/|e|`, and `2 e/e_0` in the limit
`e → 0`. It is the logarithm of R_e and is used for reporting and for jets.

### 4.4 Wie's component order

Wie writes `(q_1, q_2, q_3, q_4) = (ê sin(θ/2), cos(θ/2))` and uses the matrix
that takes inertial components to body components. That matrix is the transpose
of ours, for the same axis and angle, so the numbers are the same and only their
order changes:

  (w, x, y, z) = (q_4, q_1, q_2, q_3).

Expanding (4.1) in his order gives his (7.69) entry by entry, for example
`q_1e = q_4c q_1 + q_3c q_2 − q_2c q_3 − q_1c q_4`. That is a test.

## 5. Attitude feedback

### 5.1 The law

The rigid body obeys `J ω' = τ − ω × J ω`. Choose the torque

  τ = J α + ω × J ω.                                                   (5.1)

Then `ω' = α`, whatever J is: the gyroscopic term is cancelled ("decoupling")
and α is the angular acceleration the vehicle gets. The feedback part is

  α_fb,i = −k_i κ e_i − c_i ω_e,i,   κ = min(1, q_s/|e|),             (5.2)

with `k_i, c_i > 0`. `κ e` is the error vector with its length limited to `q_s`;
its direction, the axis of the turn, is kept.

For `κ = 1` and equal gains on all axes this is Wie (7.74). Each axis has its own
gains here because a launch vehicle's roll inertia and roll authority are much
smaller than in pitch and yaw.

### 5.2 Gains

For a small error `e ≈ ½ θ ê`. Then on each axis
`θ'' + c θ' + (k/2) θ = 0`, and matching
`θ'' + 2ζω_n θ' + ω_n² θ = 0` gives

  k_i = 2 ω_n,i²,  c_i = 2 ζ_i ω_n,i                                   (5.3)

(Wie, below (7.100)). In torque units the gains are `J k` and `J c`: they come
from the inertia, the natural frequency and the damping ratio. By "bandwidth"
this module means ω_n. The frequency at which `θ/θ_c = ω_n²/(s² + 2ζω_n s + ω_n²)`
has dropped by 3 dB is `ω_n √(1 − 2ζ² + √((1 − 2ζ²)² + 1))`.

At a large angle, for rest-to-rest turns with equal gains, `|e| = sin(θ/2)` and
`θ'' + c θ' + k sin(θ/2) = 0` (Wie (7.100)). The restoring term is weaker than
the linear one, so large turns are slower, not less damped.

### 5.3 Limits

**Angular velocity.** While `|e| > q_s`, the error term in (5.2) has the constant
length q_s, and ω_i tends to `−k_i q_s ê_i/c_i`. This is a turn at constant
rate. Let Ω_i be the largest angular velocity allowed on axis i and A_i the
largest angular acceleration. Define

  q_s = min(1, min_i min(c_i Ω_i, A_i)/k_i).                           (5.4)

*The box `|ω_e,i| ≤ Ω_i` is invariant.* On its face `ω_e,i = Ω_i`,
`α_fb,i ≤ k_i q_s − c_i Ω_i ≤ 0` by (5.4).

**Angular acceleration.** The command is clamped axis by axis,

  α_i = clamp(α_fb,i + α_ff,i, −A_i, A_i),                             (5.5)

with the feed-forward of section 5.6. Because `k_i q_s ≤ A_i`, the error term
alone can never fill the clamp. The next section needs exactly that.

**Torque.** `clamp_components` also serves as a torque limit, axis by axis. For
engines the torque limit is made by the allocation (section 7), for jets by
section 8. A_i should come from the available torque,
`A_i ≲ (torque available on axis i)/J_ii`, so that those limits are not reached
in normal flight.

### 5.4 Theorem: the error energy never increases

Take a fixed command (`ω_c = 0`), the law (5.1)–(5.5) and any gains
`k_i, c_i > 0` and limits `Ω_i, A_i > 0`. Let

  V = ½ Σ ω_e,i²/k_i + U(θ),  U(θ) = ∫₀^θ min(sin(s/2), q_s) ds.       (5.6)

Then `V' ≤ 0` along every motion, and the attitude tends to the commanded one.

*Proof.* `ω_e = ω` and `ω' = α` by (5.1). By (4.4),
`U' = min(sin(θ/2), q_s) ê · ω = κ e · ω`, because `κ e = min(|e|, q_s) ê`. So

  V' = Σ ω_i (α_i/k_i + κ e_i).

Write `a_i = −k_i κ e_i` and `b_i = −c_i ω_i`. Then `κ e_i = −a_i/k_i`, and

  V' = Σ (ω_i/k_i) [clamp(a_i + b_i) − a_i].

By (5.4), `|a_i| ≤ k_i q_s ≤ A_i`, so `a_i = clamp(a_i)`. The clamp is a
nondecreasing function, so `clamp(a_i + b_i) − clamp(a_i)` is zero or has the
sign of `b_i`, which is the sign of `−ω_i`. Every term is `≤ 0`. Where the clamp
does not act the sum is `−Σ (c_i/k_i) ω_i²`.

*Convergence.* V is bounded below and grows with |ω|, and the attitude lives on
a compact set, so motions stay bounded. By LaSalle's principle they tend to the
largest invariant set with `V' = 0`. There, if `ω_i ≠ 0` on some axis, the clamp
is full with the sign of `b_i`, so `ω_i' = ±A_i ≠ 0` drives ω_i through zero, and
beyond it `V' < 0`: not invariant. So `ω ≡ 0`, hence `α = 0`, hence `e = 0`,
hence `θ = 0` since `θ ∈ [0, π]`. ∎

At `θ = π` the sign of e jumps, but θ does not, so V is continuous there. The
jump repels: on both sides the error term drives θ down, so a motion can cross
`θ = π` but cannot slide along it, and it is an ordinary solution before and
after.

For `θ ≤ θ_s = 2 arcsin q_s`, `U = 2(1 − cos(θ/2)) = 2(1 − e_0)`. This is Wie's
`V_q` (7.98), since `|e|² + (1 − e_0)² = 2(1 − e_0)`. Beyond it
`U = 2(1 − cos(θ_s/2)) + q_s(θ − θ_s)`. V is dimensionless.

Three remarks.

- The proof uses `ω' = α`, which needs the decoupling term of (5.1) but no
  condition that ties the gains to J. Without it `ω_i (ω × Jω)_i/k_i` would
  remain, and it cancels in the sum only for special gains (Wie Problem 7.13).
- It uses the clamp axis by axis. If one factor `s < 1` scaled the whole vector
  α, then `V' = −s Σ (c_i/k_i) ω_i² + (1 − s) κ e · ω`, which can be positive.
  That is the price of Wie's direction-preserving saturation (7.79).
- With equal gains and no acceleration clamp, a turn that starts at rest stays on
  the axis ê(0) (Wie Theorem 7.1). With unequal gains it does not.

### 5.5 What the theorem does not cover

The theorem is about a rigid body that receives the torque it asks for. Filters
(section 6), actuators, sampling, torque limits that bite, slosh and bending are
outside it. They are handled by the linear analysis of sections 5.7 and 9, and
by simulation.

The law has no integral term. Under a constant disturbance torque T_d on axis i
of a principal-axis body it settles where `J_i k_i e_i = T_d`, a pointing error
`≈ T_d/(J_i ω_n,i²)` for small angles. Wie leaves the integral to the outer
guidance loop (p. 538).

### 5.6 A moving command

By (4.2), with `ω_d = R_eᵀ ω_c` and `(R_eᵀ)' = −hat(ω_e) R_eᵀ`,

  ω_d' = R_eᵀ ω_c' − ω_e × ω_d,  ω_e' = ω' − ω_d'.

So the closed loop has `ω_e' = α_fb`, and the theorem holds for ω_e, when

  α_ff = R_eᵀ ω_c' − ω_e × ω_d                                        (5.7)

is added, as long as `|a_i + α_ff,i| ≤ A_i` (the same monotone-clamp argument).

### 5.7 The loop in the linear limit

Let the actuator deflection be the loop variable, as the bending and slosh
analysis needs. The rigid body is `θ'' = −α`, the law `α = c θ' + (k/2) θ`, and
the loop gain broken at the actuator is

  L(s) = (2ζω_n s + ω_n²)/s².                                          (5.8)

`|L(jω)| = 1` reads `ω⁴ − 4ζ²ω_n² ω² − ω_n⁴ = 0`, so

  ω_x² = ω_n² (2ζ² + √(4ζ⁴ + 1)),  phase margin = atan(2ζ ω_x/ω_n).    (5.9)

For `ζ = 0.7`: `ω_x = 1.543 ω_n` and the margin is 65.2°. The gain margin of
(5.8) is infinite. Everything added to the loop (filters, actuator, sampling)
takes phase away at ω_x (section 10).

## 6. Second-order filters

### 6.1 Why

A gyro on a flexible vehicle measures the slope of the bending mode, and the
gimbal excites the same mode. With lightly damped modes the loop gain at the
bending frequency can exceed one (section 9.5). *Gain stabilization* lowers it
below one with a notch or a low-pass filter; it then holds for any phase (Wie
pp. 136–139). The same filter pair shapes the phase at a slosh frequency.

### 6.2 The prototype

Wie (2.30):

          s²/ω_z² + 2ζ_z s/ω_z + 1
  H(s) = --------------------------- ,                                 (6.1)
          s²/ω_p² + 2ζ_p s/ω_p + 1

with `H(0) = 1`.

- **Notch:** `ω_z = ω_p = ω_0`. At ω_0 the squares cancel the ones and
  `H = ζ_z/ζ_p`, real and positive: gain `ζ_z/ζ_p` (Wie (2.33)), phase zero.
- **Low-pass:** numerator 1. At ω_p, `H = 1/(2jζ_p)`: gain `1/(2ζ_p)`, phase
  −90°. `ζ_p = 1/√2` gives the flattest gain (Butterworth).
- Other choices give lead and lag; `ζ_z < 0` is allowed (Wie's nonminimum-phase
  filters), `ζ_p > 0` is required.

**Design formulas for the notch.** Let `x = ω/ω_0` and `u = (1 − x²)/x`. Then
`|H|² = (u² + 4ζ_z²)/(u² + 4ζ_p²)`. Near the centre `u ≈ −2ε` for a relative
detuning ε, so

  gain at detuning ε:  √((ε² + ζ_z²)/(ε² + ζ_p²)),                     (6.2)
  phase lag at x < 1:  atan(2ζ_p x/(1 − x²)) − atan(2ζ_z x/(1 − x²))
               ≈ 2(ζ_p − ζ_z) x  for x ≪ 1.                            (6.3)

A notch costs the rigid-body loop as much phase as a delay of
`2(ζ_p − ζ_z)/ω_0`. A low-pass filter costs a delay of `2ζ_p/ω_p`. A wide notch
tolerates an uncertain bending frequency and costs more phase.

### 6.3 Continuous state

Let `S = s/ω_p` and split (6.1) into the high-, band- and low-pass outputs of one
state-variable filter with input x:

  h = S²X,  b = S X,  l = X,  X = x/(S² + 2ζ_p S + 1),

that is `h = x − 2ζ_p b − l`, `b = h/S`, `l = b/S`. Because `s/ω_z = S ω_p/ω_z`,

  output = r² h + 2ζ_z r b + l,  r = ω_p/ω_z.                          (6.4)

### 6.4 Discretization

The filter runs at a fixed sample time T_s. Integrate b and l with the
trapezoidal rule. The rule for `b' = ω_p h` is
`b_n = b_{n−1} + ½ω_p T_s (h_n + h_{n−1})`. Replace `½ω_p T_s` by a constant g to
be chosen, and collect everything known before sample n:

  b_n = g h_n + m_1,  m_1 ← b_n + g h_n,                               (6.5)
  l_n = g b_n + m_2,  m_2 ← l_n + g b_n.                               (6.6)

`(m_1, m_2)` is the whole state. The three relations for h, b, l at sample n are
implicit but linear. Substitute (6.5) and (6.6) into `h = x − 2ζ_p b − l`:

  h (1 + 2ζ_p g + g²) = x − (2ζ_p + g) m_1 − m_2.                      (6.7)

**Algorithm.** Constants, once:

  g = tan(ω_p T_s/2),  r = g/tan(ω_z T_s/2)  (r = 1 for a notch),
  w_h = r²,  w_b = 2ζ_z r  (w_h = w_b = 0 for a low-pass filter),
  f = 2ζ_p + g,  D = 1/(1 + 2ζ_p g + g²).

Each sample, with input x and state (m_1, m_2):

  h = (x − f m_1 − m_2) D
  b = g h + m_1
  l = g b + m_2
  m_1 ← b + g h,  m_2 ← l + g b
  output = w_h h + w_b b + l.                                           (6.8)

### 6.5 What the discrete filter is: frequency warping

(6.5) says `(z − 1) b = g (z + 1) h`, so `1/S` has become `g (z + 1)/(z − 1)`:
the bilinear map, Wie (2.59)–(2.60). (6.8) is therefore *exactly* the discrete
transfer function H with

  S → (1/g)(z − 1)/(z + 1).

There is no further discretization error. On the unit circle `z = e^{jωT_s}`,
`(z − 1)/(z + 1) = j tan(ωT_s/2)`, so the discrete filter at the real frequency ω
does what the prototype does at `S = j tan(ωT_s/2)/g`:

  H_d(ω) = (1 − r²t² + 2jζ_z r t)/(1 − t² + 2jζ_p t),
  t = tan(ωT_s/2)/tan(ω_p T_s/2).                                       (6.9)

The frequency axis is stretched (warped) but nothing else changes. With
`g = tan(ω_p T_s/2)`, `t = 1` at `ω = ω_p`: the pole frequency is exact. With r
as above, `r t = 1` at `ω = ω_z`: the zero frequency is exact too. So

- a notch has exactly the gain ζ_z/ζ_p and exactly zero phase at its centre, at
  any sample time;
- a low-pass filter has exactly the gain 1/(2ζ_p) and −90° at its corner;
- H_d(0) = 1 exactly, and `|H_d| → r²` (or 0 for a low-pass filter) at the
  Nyquist frequency `π/T_s`.

Without prewarping (g = ω_p T_s/2) the centre would move to
`(2/T_s) atan(ω_p T_s/2) ≈ ω_p (1 − (ω_p T_s)²/12)`.

**Stability.** The map takes the open left half of the s plane onto the open unit
disk. So (6.8) is stable for every `ζ_p > 0` and `0 < ω_p T_s < π`. The
constructor rejects frequencies at or above the Nyquist frequency, where the
tangent changes sign.

**Steady state.** For a constant input x_0: `h = b = 0`, `l = x_0`, so
`m_1 = 0`, `m_2 = x_0`. Starting there avoids the start-up transient.

**Why this form.** The usual biquad `y_n = Σ B_j x_{n−j} − Σ A_j y_{n−j}` is the
same transfer function; for a notch, with `t_0 = tan(ω_0T_s/2)`,

  B = (1 + 2ζ_z t_0 + t_0², 2(t_0² − 1), 1 − 2ζ_z t_0 + t_0²)/A_0,
  A = (1, 2(t_0² − 1)/A_0, (1 − 2ζ_p t_0 + t_0²)/A_0),
  A_0 = 1 + 2ζ_p t_0 + t_0².                                            (6.10)

But its poles sit in the small number `1 + A_1 + A_2 = 4t_0²/A_0`, formed from
coefficients near −2 and 1. At `ω_0T_s = 10⁻³` that number is 1.0 × 10⁻⁶, and
single-precision numbers near 2 are 2.4 × 10⁻⁷ apart. In (6.8) the small number g
is itself a coefficient. For the test signal of T17 the single-precision biquad is
wrong by up to 0.023, (6.8) by 2 × 10⁻⁶. Pole–zero mapping (Wie p. 158) needs a
separate gain correction and does not keep the centre gain.

## 7. Control allocation for a cluster

### 7.1 The problem

Engines `i = 0 … N−1`, `N ≤ 40`, have gimbal points P_i and thrusts `T_i ≥ 0`.
An engine is

- **gimbaled**: deflections `(p_i, y_i)` with `|p_i|, |y_i| ≤ Λ_i`, `Λ_i > 0`;
- **fixed**: constant deflections, `Λ_i = 0` (outer ring, a canted engine, or a
  stuck actuator);
- **failed**: `T_i = 0`, or any value that is not greater than zero.

Given the centre of mass r_c and a demanded torque τ_d about it, find the
deflections. The capacity 40 covers the 33 engines of Super Heavy with room
(20 outer ones, and 13 with gimbal actuators in the middle and centre rings;
reference below).

### 7.2 Least squares in the small-angle limit

Let `r_i = P_i − r_c`, and let τ_0 be the exact torque of all running engines
with the gimbaled ones at zero deflection. By (2.1) the demand on the
deflections is `Δτ = τ_d − τ_0` with

  Δτ_x = −Σ T_i (r_y,i p_i + r_z,i y_i),
  Δτ_y =  Σ T_i r_x,i p_i,                                              (7.1)
  Δτ_z =  Σ T_i r_x,i y_i,

three equations for 2N unknowns. Choose the solution that minimizes

  E = ½ Σ (T_i/Λ_i)(p_i² + y_i²).                                       (7.2)

The weight has two reasons. An engine loses the axial thrust
`T(1 − cos p cos y) ≈ ½T(p² + y²)`, so with equal limits E is the axial thrust
lost to steering, divided by Λ. And with unequal limits the deflections come out
in proportion to the limits, so all engines reach them together.

Lagrange multipliers `(λ_x, λ_y, λ_z)` for (7.1) give

  p_i = Λ_i (r_x,i λ_y − r_y,i λ_x),  y_i = Λ_i (r_x,i λ_z − r_z,i λ_x).

The thrust T_i has dropped out: *the deflection of an engine does not depend on
its own thrust.* An engine that fails keeps moving with its neighbours, and the
nozzles keep their distance.

Insert these into (7.1). With `c_i = T_i Λ_i` and sums over the running gimbaled
engines,

  g_L = Σ c r_x²,  g_1 = −Σ c r_x r_y,  g_2 = −Σ c r_x r_z,
  g_L λ_y + g_1 λ_x = Δτ_y,  g_L λ_z + g_2 λ_x = Δτ_z,
  g_1 λ_y + g_2 λ_z + Σ c (r_y² + r_z²) λ_x = Δτ_x.                     (7.3)

Eliminate λ_y and λ_z. With the arms measured from the weighted centroid of the
cluster,

  ŷ_i = r_y,i + r_x,i g_1/g_L,  ẑ_i = r_z,i + r_x,i g_2/g_L,           (7.4)
  S_y = Σ c ŷ²,  S_z = Σ c ẑ²,

(`Σ c ŷ² = Σ c r_y² + 2g_1(Σ c r_x r_y)/g_L + g_1²/g_L = Σ c r_y² − g_1²/g_L`),
the solution is the sum of two parts:

  lateral:  p_i = Λ_i r_x,i μ_y,  y_i = Λ_i r_x,i μ_z,
         μ_y = Δτ_y/g_L,  μ_z = Δτ_z/g_L;                               (7.5)
  roll:   p_i = −Λ_i κ ŷ_i,  y_i = −Λ_i κ ẑ_i,
         κ = [Δτ_x − (g_1 μ_y + g_2 μ_z)]/(S_y + S_z).                  (7.6)

The roll part makes no pitch or yaw torque:
`Σ T_i r_x,i Λ_i ŷ_i = Σ c r_x r_y + g_1 = 0`, and the same for ẑ. For a ring of
equal engines the lateral part turns all nozzles in parallel, and the roll part
turns them tangentially. This is Sutton's description of two gimbaled nozzles
(p. 683).

Roll needs `S_y + S_z > 0`: at least two running gimbaled engines whose arms
differ. One engine alone has `ŷ = ẑ = 0`.

### 7.3 Limits: pitch and yaw before roll

In units of the limit, `u_i = p_i/Λ_i` and `v_i = y_i/Λ_i` must lie in [−1, 1].

1. **Lateral first.** Let `X = max |r_x,i|` over running gimbaled engines. Clamp
   μ_y and μ_z to `[−1/X, 1/X]`, each by itself. Pitch and yaw use different
   deflections, so neither can take authority from the other.
2. **Roll with what is left.** Let `R = |Δτ_x − (g_1 μ_y + g_2 μ_z)|`, with the
   clamped μ, and σ its sign. The roll part may use different factors in p and y,

     u_i = r_x,i μ_y − σ κ_y ŷ_i,  v_i = r_x,i μ_z − σ κ_z ẑ_i,         (7.7)

   and gives the roll torque `σ(κ_y S_y + κ_z S_z)`. It still makes no pitch or
   yaw torque. The room is

     κ_y^max = min_i [1 + s_i r_x,i μ_y]/|ŷ_i|,  s_i = sign(σ ŷ_i),      (7.8)

   and likewise κ_z^max. (Moving u_i by `−σκŷ_i` runs into −1 if `σŷ_i > 0` and
   into +1 otherwise.) An engine with `ŷ_i² ≤ ε|r_i|²`, ε the machine epsilon,
   sets no room: its arm is round-off, and step 3 is enough for it. Then share R.
   With `κ_0 = R/(S_y + S_z)`, the least-squares factor:

     if κ_0 ≤ κ_y^max and κ_0 ≤ κ_z^max:  κ_y = κ_z = κ_0;
     else if κ_y^max < κ_0:  κ_y = κ_y^max,
         κ_z = min((R − κ_y S_y)/S_z, κ_z^max);                          (7.9)
     else:  κ_z = κ_z^max,  κ_y = min((R − κ_z S_z)/S_y, κ_y^max).

   If one direction runs out of room, the other takes over the shortfall as far
   as it can. A direction with `S = 0` gets the factor zero and is not compared.
3. **Clamp** `u_i, v_i` to [−1, 1] and multiply by Λ_i. For running engines the
   clamp only removes round-off. For a failed engine it is needed, since it was
   not counted in X or in (7.8).

So the pitch and yaw torque never depend on the roll demand, and roll is the
first to go. The roll torque found is not the largest possible: (7.7) turns the
engines in fixed proportion, and stops when the first one reaches its limit.

**Limited axes.** Pitch or yaw is *limited* if μ was clamped or `g_L = 0`. Roll is
limited if (7.9) makes less than R, or if `S_y + S_z = 0`. The next section needs
these flags.

**Degenerate clusters.** With `Σ_r = Σ c |r|²`, take `g_L`, `S_y` and `S_z` as zero
when they are `≤ ε Σ_r`. A roll arm computed from numbers of size |r| has a
round-off of about ε|r|, so S has a round-off of about ε² Σ_r; the threshold lies
between that and any arm that matters (√ε |r|, 0.5 µm at 30 m in double
precision, 1 cm in single). When a sum is zero, all its arms are set to zero. When
g_L is zero, so are μ_y, μ_z, and the ratios in (7.4).

### 7.4 The exact torque

The exact torque of the answer is

  τ(p, y) = Σ T_i (P_i − r_c) × d(p_i, y_i)                              (7.10)

over all running engines. It differs from (7.1) by second-order terms. Correct
the demand and solve again:

  target ← target + (τ_d − τ(angles(target))),  target_0 = τ_d.          (7.11)

This is a chord iteration. The error shrinks per sweep by about the relative
error of the small-angle Jacobian, `O(δ²) + O(δ r_⊥/r_x)`. For the 33-engine
cluster of the tests, with deflections up to 15°, every sweep gains more than a
factor of ten (T21). At most four sweeps are made.

*Which sweeps are kept.* A sweep is judged by the axes that are limited neither
before nor after it: it is kept if the sum of their squared residuals does not
grow, otherwise the iteration stops with the last answer. This protects a cluster
beside the centre of mass, where the iteration might not contract. Limited axes
must not take part. If they did, a large shortfall in roll could outweigh the
small gain in pitch and yaw and block it, and pitch and yaw would depend on the
roll demand again: judging by all three residuals makes T19 fail. When an axis is
limited its target grows from sweep to sweep, but the clamp holds the deflections.

`Allocation` returns the deflections and the exact torque (7.10). The caller
compares it with the demand.

**Authority.** In the small-angle limit the largest pitch or yaw torque beyond
τ_0 is `g_L/X`, and the largest roll torque at zero pitch and yaw is
`S_y/max|ŷ| + S_z/max|ẑ|`. `torque_authority` returns `(roll, pitch, yaw)`.

### 7.5 Engine out

A failed gimbaled engine changes the sums; a failed fixed engine changes τ_0.
Both need no special case. The offset of the remaining thrust makes a bias τ_0
that the lateral part trims.

## 8. Reaction-control jets

A jet is on or off. Two models are given.

**Average torque of pulsed jets.** In a control period T_s the jets of an axis
fire for a time t_on, so their mean torque is `τ_max t_on/T_s`. A valve cannot
open for less than t_min. A demand below `τ_max t_min/T_s` makes no pulse, and a
demand above τ_max fires for the whole period (Wie §7.7.5, p. 482):

  τ_i = 0           if |τ_d,i| < d_min τ_max,i,  d_min = t_min/T_s,
  τ_i = clamp(τ_d,i, −τ_max,i, τ_max,i)  otherwise.                       (8.1)

It is a bounded torque with a deadband. The mean over the period is exact; the
ripple inside it is not modeled.

**Relay with deadband and hysteresis** (Schmitt trigger, Wie Fig. 7.11). Its
state is −1, 0 or +1. With an input s and thresholds `U_on ≥ U_off ≥ 0`:

  +1 if s ≥ U_on, or if it was +1 and s > U_off;
  −1 if s ≤ −U_on, or if it was −1 and s < −U_off;
  0 otherwise.                                                              (8.2)

**Its limit cycle.** Drive one axis, `Jθ'' = T_c u`, with `s = −(θ + τ_r θ')`.
Without disturbance the axis drifts between firings. Let it drift at rate `w > 0`.
The jet fires when `θ_1 + τ_r w = U_on`. A symmetric cycle reverses the rate, so
the pulse lasts `Δ = 2wJ/T_c` and the angle is θ_1 again at its end, where
`θ_1 − τ_r w = U_off`. Subtract and add, with `H = U_on − U_off`:

  w = H/(2τ_r),  θ_1 = ½(U_on + U_off),
  pulse   Δ = J H/(τ_r T_c),
  amplitude = θ_1 + w²J/(2T_c) = ½(U_on + U_off) + J H²/(8 τ_r² T_c),     (8.3)
  period   = 4θ_1/w + 2Δ = 4τ_r [(U_on + U_off)/H + J H/(2 τ_r² T_c)].

The pulse agrees with Wie (7.172a). His (7.172b) and (7.172c) do not have the
units of an angle and of a time (section 15).

*Is the cycle reached?* Let a pulse begin at drift rate w_n and end at −w_{n+1},
and let `a = T_c/J`. The same two switching conditions, with
`θ_off − θ_on = (w_n² − w_{n+1}²)/(2a)`, give

  τ_r (w_n + w_{n+1}) = H + (w_n² − w_{n+1}²)/(2a).

Put `w_n = w + ε_n` and keep first order: `τ_r(ε_n + ε_{n+1}) = (w/a)(ε_n − ε_{n+1})`.
With `w/a = Δ/2`,

  ε_{n+1} = −[(2τ_r − Δ)/(2τ_r + Δ)] ε_n.                                  (8.4)

The factor is below one in size, so the cycle attracts, but slowly when the pulse
is short against τ_r. The test integrates the relay and finds (8.3) and (8.4).

## 9. A planar vehicle with one slosh mass and one bending mode

### 9.1 Set-up

Motion in one plane: the axis x and a lateral direction n̂. θ turns x̂ towards n̂.
δ turns the thrust towards n̂. (In the yaw plane `n̂ = +y`, `δ = y`. In the pitch
plane `n̂ = −z`, `δ = p`.) Constants over the time of interest: mass m (all of
it), inertia J about the centre of mass with the slosh mass at rest in the body,
thrust T, and L, the distance from the gimbal forward to the centre of mass.
`a = T/m` is the axial acceleration. Gravity acts equally on all parts and drops
out. No aerodynamics.

Measure x from the centre of mass, forward. The lateral position of a particle
is

  Z(x) = z + xθ + φ(x) q  (structure),
  Z_s = z + x_s θ + φ_s q + η  (slosh mass m_s at x_s),

with η the displacement of the slosh mass in the body and q the bending
coordinate. The slosh mass rides on a spring `m_s ω_s²` and a damper
`2ζ_s ω_s m_s`. Write `μ = m_s/m`.

**Assumption (orthogonal shape).** The bending shape φ is orthogonal to rigid
motion with the slosh mass frozen: `∫φ dm = 0`, `∫xφ dm = 0`, both including
m_s. Its generalized mass is `m_q = ∫φ² dm`, its frequency ω_q, its damping
ratio ζ_q. At the gimbal its value and slope are φ_e, φ_e'; at the slosh mass
φ_s, φ_s'; at the attitude sensor its slope is φ_m'.

### 9.2 Energies and forces

Lateral kinetic energy, using the orthogonality and that the centre of mass is
at x = 0:

  E_k = ½m z'² + ½J θ'² + ½m_q q'² + ½m_s η'² + m_s η'(z' + x_s θ' + φ_s q').

In the frame that accelerates with a along x every particle feels `−a` along x.
Its potential energy is `a Σ m_k X_k`, with X_k the axial position to second
order. A particle moved sideways by `φq + η` in a body turned by θ moves back by
`(φq + η)θ`; the slosh mass, which moves normal to the local axis, also by
`φ_s' q η`; and bending shortens the axis ahead of the gimbal, which moves
material at x back by `½q²∫φ'² dx`. The sums with θ² and with θq vanish because
of the centre of mass and the orthogonality. What is left is

  E_p = −m_s a η (θ + φ_s' q) + ½ K_g q² + ½ m_s ω_s² η² + ½ m_q ω_q² q²,
  K_g = −∫ N(x) φ'(x)² dx.                                                 (9.1)

`N(x)` is the axial compression, a times the mass ahead of x. K_g is the
geometric stiffness, negative in compression.

The thrust follows the engine. Its lateral component is `T(θ + φ_e' q + δ)` at
`Z_e = z − Lθ + φ_e q`, its axial component T at
`X_e = −L + ½Lθ² − φ_e qθ`. The generalized forces are

  z:  T(θ + φ_e' q + δ),
  θ:  T(Lθ − φ_e q) − LT(θ + φ_e' q + δ) = −T(φ_e + Lφ_e') q − TLδ,
  q:  −Tφ_e θ + Tφ_e(θ + φ_e' q + δ) = Tφ_e φ_e' q + Tφ_e δ.

### 9.3 Equations

Lagrange's equations, with z eliminated through its own equation
`z'' = a(θ + φ_e' q + δ) − μη''`:

  Jθ'' + m_s x_s η'' − m_s a η + T(φ_e + Lφ_e') q = −TL δ,

  x_s θ'' + (1 − μ)η'' + 2ζ_s ω_s η' + ω_s² η + φ_s q''
      + a(φ_e' − φ_s') q = −a δ,                                           (9.2)

  m_s φ_s η'' − m_s a φ_s' η + m_q(q'' + 2ζ_q ω_q q')
      + (m_q ω_q² + K_g − Tφ_e φ_e') q = Tφ_e δ.

The sensor reads `θ_m = θ + φ_m' q`.

**The contract's particle model** (`flexible_body`) displaces each particle by a
linear function of the coordinates in body axes. So the slosh mass moves normal
to the undeformed axis and bending does not shorten it: `φ_s' = 0` and
`K_g = 0`. The contract takes the thrust as an external load and does not fix its
direction. With the follower thrust of section 9.2 as that load, (9.2) is the
linearization of the contract's equations. This was checked numerically (section
13, T27).

**On K_g.** The follower term alone gives the wrong sign for the effect of
thrust on the bending frequency. For a uniform free–free bar of length ℓ whose
first mode has unit displacement at the ends, `−Tφ_eφ_e' = +4.647 T/ℓ`, but
`K_g = −6.185 T/ℓ` (`N = T(1 − x/ℓ)`, x from the tail), so the bar gets softer,
not stiffer: the sum is `−1.538 T/ℓ`.

**Laplace transform.** Put s for the derivative. Then

  M(s) (θ, η, q)ᵀ = b δ,  b = (−TL, −a, Tφ_e)ᵀ,

       ⎡ J s²      m_s(x_s s² − a)               T(φ_e + Lφ_e')        ⎤
  M = ⎢ x_s s²    (1−μ)s² + 2ζ_sω_s s + ω_s²      φ_s s² + a(φ_e'−φ_s')  ⎥   (9.3)
       ⎣ 0        m_s(φ_s s² − aφ_s')    m_q(s²+2ζ_qω_q s+ω_q²)+K_g−Tφ_eφ_e' ⎦

`det M` is a polynomial of degree 6 with a factor s². By Cramer's rule the
response of the sensor is a ratio of polynomials,

  G(s) = −θ_m/δ = −[det M_θ + φ_m' det M_q]/det M,                          (9.4)

where M_θ and M_q have b in the first and in the third column. The sign makes G
positive at low frequency: `G → (TL/J)/s²` times a slosh factor.

With `δ = C(s) θ_m` the loop gain is `C G`, and the closed loop is stable exactly
when all roots of

  den(C) den(G) + num(C) num(G) = 0                                         (9.5)

have negative real parts. The Routh array decides that without finding roots.

A missing slosh mass (or mode) replaces its row and column by those of the
identity matrix and its entry of b by zero.

**The attitude law in the plane.** The torque `τ = −TLδ` of a small deflection
realizes `τ = −J(ω_n² θ + 2ζω_n θ')` when

  δ = K_p θ_m + K_d θ_m',  K_p = Jω_n²/(TL),  K_d = 2ζω_n J/(TL).           (9.6)

### 9.4 Slosh alone: which stations are unstable

Drop bending. The determinant and Cramer's rule give

  θ/δ = −(TL/J) N(s)/(s² D(s)),                                             (9.7)
  N = N_2 s² + 2ζ_sω_s s + N_0,  D = D_2 s² + 2ζ_sω_s s + D_0,
  N_2 = 1 − μ − μx_s/L,   N_0 = ω_s² + μa/L,
  D_2 = 1 − μ − m_s x_s²/J,  D_0 = ω_s² + m_s a x_s/J.

**This is Wie's (9.2)–(9.4).** His pendulum of length ℓ hangs from a pivot b
behind the centre of mass of the *main body* (mass m_0, inertia J_0, gimbal arm
ℓ_0). The two descriptions are related by

  ω_s² = a/ℓ,  x_s = −(1 − μ)(b + ℓ),  L = ℓ_0 − μ(b + ℓ),
  m = m_0 + m_s,  J = J_0 + m_0 μ²(b + ℓ)² + m_s x_s².

A pendulum in the acceleration a is a particle at its bob on a spring
`m_s a/ℓ`; the bob is `ℓ = a/ω_s²` behind the pivot. With these, `D_0/D_2 = ω_p²`
(9.3a), `N_0/N_2 = ω_z²` (9.3b) and `(TL/J) N_2/D_2 = Tℓ_0/J_0`. Checked with
NumPy for 2000 random vehicles: the largest relative difference was 2.6 × 10⁻¹⁴,
and 2.3 × 10⁻¹⁰ against a numerical linearization of his nonlinear equations
(9.1).

**Closed loop with the law (9.6) and no slosh damping.** The characteristic
polynomial is, with `A = TL/J`,

  D_2 s⁴ + A K_d N_2 s³ + (D_0 + A K_p N_2) s² + A K_d N_0 s + A K_p N_0.

All coefficients are positive for a real vehicle: `D_2 = (1 − μ)J_0/J`, and
`N_2 = (1 − μ)ℓ_0/L` is positive when the main body's centre of mass is ahead of
the gimbal. For a quartic with positive coefficients Routh's condition is
`a_3a_2a_1 > a_4a_1² + a_3²a_0`. Here

  a_3a_2a_1 − a_4a_1² − a_3²a_0
    = A²K_d²N_0 [N_2(D_0 + AK_pN_2) − D_2N_0 − AK_pN_2²]
    = A²K_d²N_0 [N_2D_0 − D_2N_0].

The gains cancel. *The closed loop is stable if and only if
`D_0/D_2 > N_0/N_2`*, the slosh pole above the slosh zero, for any positive K_p
and K_d.

Insert the coefficients. With `c = J/(mL)`, `m_s/J = μ/(cL)`,

  N_0D_2 − D_0N_2
   = ω_s²(μx_s/L − μx_s²/(cL)) + (1 − μ)a(μ/L − μx_s/(cL))
     − (μa/L)(μx_s²/(cL)) + (μax_s/(cL))(μx_s/L)
   = (μ/L)(1 − x_s/c)[ω_s² x_s + (1 − μ)a].                                 (9.8)

(The last two terms of the middle line cancel.) So the loop is **unstable
exactly for**

  −(1 − μ) a/ω_s² < x_s < c = J/(mL).                                       (9.9)

- **The forward end is the centre of percussion** of the vehicle with respect to
  the gimbal. A side force at the gimbal gives the point x the lateral
  acceleration `F/m − xFL/J`, zero at `x = J/(mL)`. A slosh mass there is not
  excited.
- **The aft end** is not the centre of mass. It lies `(1 − μ)a/ω_s²` behind it.
  In pendulum terms the bob is there when the *pivot* is at
  `x_s + a/ω_s² = μa/ω_s²`, which is the centre of mass of the main body,
  `−μx_s/(1 − μ)`.
- The usual statement, "unstable between the centre of percussion and the centre
  of mass", is the limit `a/ω_s² → 0`.

NASA papers give the same interval: Ottander, Hall and Powers, (22)–(23), and
Pei, (38)–(39).

**With slosh damping** the interval shrinks. For a light slosh mass a small
damping ratio is enough. For the example of section 9.6 with `μ = 0.1` and
`ω_s = 2.8 rad/s` the largest need is `ζ_s = 0.25 %`, near the middle of the
interval. That is what baffles are for.

### 9.5 Bending alone: why a filter is needed

Drop slosh. Near the bending frequency `ω_b² = (m_qω_q² + K_g − Tφ_eφ_e')/m_q`
the mode dominates and the loop gain is about

  |C G|(ω_b) ≈ T φ_e |φ_m'| |K_p + jω_bK_d|/(2ζ_q ω_q ω_b m_q).             (9.10)

With the gimbal at a free end (φ_e = 1) a sensor where `φ_m' < 0`, as at the tail
itself, sees the mode with the sign of the rigid motion; the rate term then damps
it. Where `φ_m' > 0`, ahead of the middle for the first mode, the rate term
feeds it, and (9.10) must be below one. The notch multiplies (9.10) by exactly
`ζ_z/ζ_p` at its centre and takes the phase (6.3) at the crossover of the rigid
body.

### 9.6 Example

A uniform bar, `ℓ = 60 m`, `m = 1.0 × 10⁶ kg`, `J = mℓ²/12`, `T = 2.0 × 10⁷ N`,
gimbal at the tail, first free–free mode at `ω_q = 20 rad/s` with `ζ_q = 1 %`,
sensor at 0.6 ℓ from the tail, law (9.6) with `ω_n = 0.8 rad/s`, `ζ = 0.7`. These
are round numbers for a test, not data of a vehicle.

The free–free shape, with ξ = x/ℓ from the tail and unit displacement at both
ends, is

  φ = ½[cosh βξ + cos βξ − σ(sinh βξ + sin βξ)],
  cos β cosh β = 1,  β = 4.730041,  σ = (cosh β − cos β)/(sinh β − sin β) = 0.982502,

so `φ'(0) = −σβ/ℓ`, `φ'(ℓ) = +σβ/ℓ`, `m_q = m/4`.

| | no filter | notch, ζ_z = 0.1, ζ_p = 0.7, at ω_b |
|---|---|---|
| ω_b, rad/s | 19.949 | 19.949 |
| closed loop | unstable | stable |
| slowest or growing root, 1/s | +0.440 | −0.113 |
| loop gain at ω_b | 3.200 | 0.457 (6.8 dB margin) |
| rigid crossover, rad/s | 1.229 | 1.226 |
| phase margin | 65.1° | 60.8° |

## 10. The autopilot as a whole

Once per sample time T_s:

1. read `q`, `ω` (from the navigation, with bending in them on a real vehicle);
2. error (4.1)–(4.3), `ω_e` (4.2);
3. feedback (5.2);
4. pass each axis through its filters (6.8);
5. add the feed-forward (5.7) and clamp (5.5);
6. torque (5.1);
7. allocate (section 7) to the engines, or fire jets (section 8);
8. hold the commands until the next sample; the actuators (section 3) follow them.

The filters act on the angular-acceleration command because it is one signal per
axis that contains both the attitude and the rate measurement. The clamp comes
after the filters so that a limited signal is what reaches the vehicle. Start
each filter in its steady state for the first command.

**Phase budget** at the rigid-body crossover ω_x of (5.9). Subtract from the
margin:

| Element | Phase lag at ω_x |
|---|---|
| notch | (6.3) |
| low-pass | `atan(2ζ_p x/(1 − x²))`, `x = ω_x/ω_p` |
| actuator | `atan(2ζ_a x/(1 − x²))`, `x = ω_x/ω_a` |
| sample and hold | `ω_x T_s/2` |
| computing delay T_d | `ω_x T_d` |

The sampled sine is held over T_s, so on average it is `T_s/2` late (Wie
(2.53)–(2.54)). NASA SP-8036 suggests margins of 6 dB and 40° to begin with.

## 11. Named constants

| Name | Value | Where |
|---|---|---|
| `ENGINE_CAPACITY` | 40 | 7.1 |
| `CORRECTION_SWEEPS` | 4 | (7.11); for the cluster of T21 the error is then below 10⁻⁴ of the first |
| rank threshold | machine epsilon ε of the scalar type | 7.3 |
| `CROSSING_BISECTIONS` | 60 | host analysis: halvings of a bracket around a gain or phase crossing |

All other numbers in the formulas (½, 2, 4) come from the derivations. There are
no default gains, limits or frequencies: they are inputs.

## 12. Interface

Names are the same in Rust and C++. "→ error" means that the construction can
fail. C++ namespaces are `Dynamics::Gimbal` and `Dynamics::AttitudeControl`. `T`
is the scalar type.

```text
gimbal/mod.rs                                              (host and device)
  GimbalAngles     { pitch, yaw }                          rad
  GimbalState      { pitch, yaw, pitch_rate, yaw_rate }    rad, rad/s; StateVector
  ThrustWrench     { force, torque }                       N, N m, body components
  thrust_direction(angles) = d(p, y)
  thrust_wrench(thrust, angles, gimbal_point, reference)
  GimbalActuator(natural_frequency, damping_ratio, angle_limit, rate_limit) → error
    project(state) = Π      angles(state) = deflections of Π(state)
    derivative(state, command)          (3.2) for both axes
    step(state, command, time_step)     RK4, then Π

attitude_control/attitude_error.rs                         (host and device)
  AttitudeCommand  { quaternion, angular_velocity, angular_acceleration }
  AttitudeError    { quaternion, angular_velocity }        q_e the short way, ω_e
  short_way_quaternion(q)
  attitude_error(command, quaternion, angular_velocity)
  rotation_vector(q)
  feed_forward_angular_acceleration(command, error)        (5.7)
  quaternion_from_scalar_last(q), scalar_last_from_quaternion(q)

attitude_control/quaternion_feedback.rs                    (host and device)
  QuaternionFeedback(natural_frequency[3], damping_ratio[3],
    maximum_angular_velocity[3], maximum_angular_acceleration[3]) → error
    proportional_gain() = k, rate_gain() = c, error_saturation() = q_s
    feedback_angular_acceleration(error)                   (5.2)
    limited_angular_acceleration(α)                        (5.5)
    lyapunov_function(error)                               (5.6)
    commanded_torque(inertia, command, quaternion, angular_velocity)
  torque_from_angular_acceleration(inertia, angular_velocity, α)     (5.1)
  clamp_components(value, limit)

attitude_control/second_order_filter.rs                    (update: host and device)
  SecondOrderFilterState { band_memory, low_memory }       m_1, m_2
  FilterUpdate           { output, state }
  SecondOrderFilter
    new(zero_frequency, zero_damping, pole_frequency, pole_damping, sample_time) → error
    notch(center_frequency, zero_damping, pole_damping, sample_time) → error
    low_pass(corner_frequency, damping_ratio, sample_time) → error
    steady_state(input)      update(state, input)
    frequency_response(angular_frequency)                  (6.9), host only

attitude_control/allocation.rs                             (host and device)
  EngineMount   { gimbal_point, angle_limit, fixed_angles }
    gimbaled(gimbal_point, angle_limit), fixed(gimbal_point, fixed_angles)
    is_gimbaled() = angle_limit > 0
  EngineCluster(mounts) → error
    with_engine(index, mount) → error                      a changed copy
    engine_count(), mounts()
    wrench(thrusts, angles, reference) = ThrustWrench      (7.10) and the force
    allocate(thrusts, center_of_mass, demanded_torque) = Allocation
    torque_authority(thrusts, center_of_mass)              (roll, pitch, yaw)
  Allocation    { angles[ENGINE_CAPACITY], torque }
  thrusts and angles are arrays of ENGINE_CAPACITY; entries past the last engine
  are ignored, and returned as zero.

attitude_control/reaction_control.rs                       (host and device)
  PulsedJets(maximum_torque[3], minimum_pulse, control_period) → error
    average_torque(demand)                                 (8.1)
  JetFiring     negative | off | positive
  SchmittTrigger(on_threshold, off_threshold) → error
    update(firing, input)                                  (8.2)

attitude_control/transfer_function.rs                      (host only)
  Complex       { real, imaginary }: + − × ÷, magnitude(), argument()
  Polynomial    ascending powers: sum, scaled, product, value(s), degree
    is_hurwitz()                                           Routh array
  TransferFunction { numerator, denominator }
    value(s), frequency_response(ω), in_series_with(next)
    closed_loop_polynomial() = denominator + numerator     (9.5), none cancelled
  gain_crossings(loop, lowest, highest, samples)  → { angular_frequency, phase_margin }
  phase_crossings(loop, lowest, highest, samples) → { angular_frequency, magnitude }

attitude_control/planar_vehicle.rs                         (host only)
  SloshMass     { mass, station, natural_frequency, damping_ratio }
  BendingMode   { generalized_mass, natural_frequency, damping_ratio,
                  geometric_stiffness, gimbal_displacement, gimbal_slope,
                  slosh_displacement, slosh_slope, sensor_slope }
  PlanarVehicle(mass, inertia, thrust, gimbal_arm, slosh?, bending?) → error
    sensed_attitude_response()                             (9.4)
    attitude_gains(natural_frequency, damping_ratio)       (9.6)
    center_of_percussion(), unstable_slosh_stations()      (9.9)
    bending_frequency()                                    ω_b of 9.5
```

**What is rejected.** Any number that is not finite. Actuator: `ω_a ≤ 0`,
`ζ_a ≤ 0`, Δ outside (0, π/2), `V ≤ 0`. Feedback: any `ω_n, ζ, Ω, A ≤ 0`.
Filter: `ζ_p ≤ 0`, `T_s ≤ 0`, any frequency outside `(0, π/T_s)`; for a notch
also `ζ_z < 0`. Cluster: no engine, more than 40, `Λ` outside [0, π/2), fixed
angles outside (−π/2, π/2). Jets: `τ_max ≤ 0`, `t_min` outside `[0, T_s]`,
`T_s ≤ 0`. Relay: not `0 ≤ U_off ≤ U_on`, or `U_on = 0`. Planar vehicle:
`m, J, T, L ≤ 0`, `m_s` outside `[0, m)`, frequencies `≤ 0`, damping `< 0`,
`m_q ≤ 0`, or a mass matrix of (9.2) that is not positive definite (J too small
for the slosh mass at x_s, or m_q for φ_s).

**What flight functions do with bad input.** They do not fail. A thrust that is
not greater than zero, or is NaN, counts as a failed engine. NaN in an attitude, a
command or a demand reaches the output, because every clamp is written as in
section 3.2. An infinite demand is a direction: the engines go to their limits.

## 13. Tests

Each follows from a statement above.

| # | Statement | Test |
|---|---|---|
| T1 | 2 | d(p, y) equals the quaternion rotation, has unit length, and gives Zipfel's moment on the axis |
| T2 | (2.1) | the error of the small-angle torque falls by 4 when the angles are halved |
| T3 | (3.4), P3 | the unlimited step response matches the closed form at fourth order |
| T4 | P1, P2 | random commands and step sizes from 10⁻⁴ to 10 s: the limits hold with `<=`, no tolerance |
| T5 | P4, (3.3) | a rate-limited step against an event-located reference (SciPy): for 200 step sizes the error is below `w h²/8`, and comes within 10 % of it |
| T6 | 3.2 | the stop is reached, held, and left in the first step after the command reverses; the rate limit is left at `u − 2ζ_aV/ω_a` |
| T7 | 4.3 | `q` and `−q`, `q_c` and `−q_c` give equal torque, compared with `==`, also at 180°, where it is not zero |
| T8 | 4.4 | Wie's (7.69), written out in his order, through the adapter |
| T9 | (4.3), (5.7) | q_e' and ω_e' by finite difference along a rotation with a moving command; a turning command is followed without lag |
| T10 | 5.4 | V never increases on `rigid_body`, from random starts that tumble at 1 rad/s, with unequal gains, a full inertia tensor and both limits active; `V' ≤ 0` at 200 000 random states; U against quadrature |
| T11 | (5.4) | a long turn reaches the angular-velocity limit and never passes it on any axis |
| T12 | (5.3), 5.5 | small errors follow the second-order closed form with ω_n and ζ; the finite-difference Jacobian of the closed loop has `s² + 2ζω_n s + ω_n²` on each axis; a constant torque leaves the predicted error |
| T13 | 5.2, 5.4 | Wie's Problems 7.14 and 7.16: equal gains from rest, the axis stays fixed and the angle obeys (7.100) |
| T14 | (5.9) | crossover and margin of (5.8) found numerically |
| T15 | (6.9) | the measured response to a sampled sine equals (6.9), at the centre of a notch, at the corner of a low-pass filter, for zeros in either half plane, and up to 95 % of the Nyquist frequency; Wie's (2.34) for the largest phase of a notch |
| T16 | 6.5 | output equals `scipy.signal.lfilter` with `bilinear` coefficients |
| T17 | 6.4 | a constant passes unchanged, the impulse response decays, single precision at `ω_0T_s = 10⁻³` |
| T18 | (7.1)–(7.6) | the demanded torque is met; NumPy's weighted pseudo-inverse agrees; 2000 random clusters (engines behind, beside and ahead of the centre of mass, some fixed, some failed) satisfy (7.1) |
| T19 | 7.3 | the pitch and yaw torque do not change with the roll demand; deflections stay within limits exactly; roll goes first; roll by yaw deflections when pitch is full |
| T20 | 7.5 | failed gimbaled, failed fixed, stuck, one engine left (no roll), none left, cluster beside the centre of mass |
| T21 | (7.11) | every sweep shrinks the error of the exact torque at least tenfold |
| T22 | (8.1) | odd, bounded, zero in the deadband; in closed loop the jets bring a coasting stage into the deadband and fall silent |
| T23 | (8.3), (8.4) | integrated limit cycle: pulse, amplitude, period, and how fast it is reached |
| T24 | (9.7) | equals Wie's (9.2)–(9.4) under the map of section 9.4, at complex s, for 500 random vehicles |
| T25 | (9.9) | scan of x_s: Routh's test agrees with the interval, for nine combinations of slosh mass, slosh frequency and gains; an unstable root from NumPy is a root; 0.26 % slosh damping is enough and 0.24 % is not |
| T26 | 9.5, 9.6 | the table of section 9.6; the notch changes the margins by ζ_z/ζ_p and (6.3) |
| T27 | (9.2) | response at complex s equals the linearized flexible-body equations of the contract with a follower thrust as the load (computed with NumPy from the particle sums) |
| T28 | 10 | a sampled autopilot with 33 engines, actuators and two engines that fail in flight: the attitude converges, the limits hold; the bar of section 9.6 in time, with the sampled notch, decays and without it grows, at the rates of the roots |

**Golden vectors** (emitted by the C++ side): the actuator under a sequence of
commands that reaches both limits; error quaternion, torque and V for a list of
attitudes, including 180° and `−q`; the filters' outputs for a fixed input
sequence; the allocation for a full cluster, an engine out, and a saturated
demand.

## 14. Not modeled

- Engine inertia (tail wags dog), gimbal friction and compliance, hydraulic
  flow coupling between actuators, the acceleration limit.
- A cone-shaped gimbal limit, and limits that keep neighbouring nozzles apart
  when some engines are fixed.
- Differential throttling (Sutton Fig. 18–12) as a control input.
- Integral action, gain scheduling, state estimation, sensor noise.
- Aerodynamic moments in the planar model. They move the forward end of (9.9)
  (Pei, (37)).
- Jet selection for coupled jets; pulse-width pulse-frequency modulation.

## 15. Errors and doubts found in the sources

- **Wie (7.172b) and (7.172c), p. 479.** Printed as amplitude
  `T_c(U_on + U_off)/2 + J²h²/(8τ)` and period `4τ[(U_on + U_off)/h + Jh/(2τ²)]`,
  in both OCR readings. The amplitude mixes N m rad with (kg m²)² rad²/s, and the
  second term of the period lacks 1/T_c. The derivation of section 8 gives (8.3).
  The period agrees with Wie's for `T_c = 1`; the amplitude does not.
- **Wie p. 537**, "pivoted below the composite centre of mass" is sufficient for
  stability, not necessary. His own (9.3b) puts the boundary at the *main body's*
  centre of mass, and he does not mention the second stable range ahead of the
  centre of percussion. Pei makes the same remark.
- **Wie Table 9.2, p. 534.** For the first apogee firing the gain factors of pitch
  and yaw are interchanged with respect to the inertias: `Fℓ/J` with 3750 lbf and
  0.5 m gives 3.1 s⁻² for the pitch inertia 2676 kg m² and 5.3 s⁻² for the yaw
  inertia 1576 kg m², the table says 5.3 and 3.1. For the maximum mission the yaw
  inertia 500 kg m² does not fit its gain factor either. Not used here.
- **Wie p. 539**, the scan reads `D = √(1 − ζ_1²/ζ_1)`. It should be
  `√(1 − ζ_1²)/ζ_1`. **Wie p. 158**, the scan of the pole–zero mapping example has
  lost minus signs in `e^{−ζω_nT}` and the T in `cos ω_dT`. Neither is used.
- **The contract's flexible-body equations** have a constant stiffness matrix and
  no geometric stiffness K_g, which is proportional to the thrust. This is a limit
  of the model, not an error in its algebra. If the caller lets the thrust follow
  the structure, as a gimbaled engine does, the follower term acts alone: it
  raises the first bending frequency, where a real beam under thrust gets softer.
  For the uniform bar the relative shift is `+9.3 a/(ℓω_q²)` instead of
  `−3.1 a/(ℓω_q²)`: +0.8 % instead of −0.3 % in the example of section 9.6, and
  more for a softer vehicle.

## References on the web (accessed 2026-12-25)

- J. Pei, *Analytical Investigation of Propellant Slosh Stability Boundary on a
  Space Vehicle*, NASA Langley, https://ntrs.nasa.gov/citations/20205010340
- J. A. Ottander, R. A. Hall, J. F. Powers, *Practical Methodology for the
  Inclusion of Nonlinear Slosh Damping in the Stability Analysis of
  Liquid-Propelled Space Vehicles*, https://ntrs.nasa.gov/citations/20180001141
- *Effects of Structural Flexibility on Launch Vehicle Control Systems*, NASA
  SP-8036, 1970, https://ntrs.nasa.gov/citations/19700030458
- J. O. Smith, *Digital State-Variable Filters*,
  https://ccrma.stanford.edu/~jos/svf/svf.html (the state-variable form of
  section 6.3 and its trapezoidal digitization)
- *SpaceX Super Heavy*, Wikipedia,
  https://en.wikipedia.org/wiki/SpaceX_Super_Heavy (33 engines, of which the
  thirteen in the middle and centre rings have gimbal actuators; diameter 9 m).
  Used only for the capacity and the engine count of the tests.
