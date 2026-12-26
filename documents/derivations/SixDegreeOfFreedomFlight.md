# Flight of one flexible vehicle: loads, control and phases

Rust `cosmos_flight::simulation`, C++ `Cosmos/Source/Flight/Simulation/`. Frames, units
and signs are those of `Cosmos/VEHICLE_LIBRARY.md`. This module joins others. It derives
only what appears when they are joined: loads on a bent section, the geometric stiffness of
a loaded vehicle, tables over the propellant, the order of a step, the control loop around
it, and the bending moment. Notes it builds on, with the short names used below:

| Name | Note | What is taken from it |
|---|---|---|
| FB | `FlexibleBodySixDegreesOfFreedom.md` | equations of motion (8), slosh spring (16), drain and exhaust (22), sections (30), separation |
| PS | `PropellantSlosh.md` | masses, stations, frequency and damping of slosh, and where the model holds |
| FM | `FreeFreeBeamModes.md` | shapes, stiffness, work of compression (39)–(43), critical thrust |
| TV | `ThrustVectorControl.md` | gimbal, allocation to engines, attitude feedback, filters, jets |
| SA | `StripAerodynamics.md` | loads on strips, faces, flaps, fins |
| WF | `WindAndFlightCondition.md` | wind, turbulence, flight condition |
| NP | `NozzlePerformance.md` | thrust and flow of an engine |

## 0. What the books contribute

- **Zipfel ch. 10** organizes a six-degree-of-freedom simulation: environment, then
  aerodynamics, propulsion, forces, equations of motion, and beside them navigation,
  guidance and control (10.1, 10.2). His vehicle is rigid and has one mass, one inertia and
  one centre of mass. He starts an ensemble of runs from x₀ = √P₀ g, (10.99), and forms
  mean and deviation with (10.127). A run here takes one plain set of factors; who draws
  them is the caller.
- **Wie ch. 9** gives slosh in powered flight: pole (9.3a), zero (9.3b), slosh frequency
  (9.4). Test T9 uses the pole.
- **Sutton ch. 4** gives the vertical ascent with constant thrust in vacuum, (4-20), test T2.
- **Beal** (Stanford SUDAER 161, 1963, NTRS 19660023496; AIAA Journal 3(3), 1965) treats
  the uniform free beam under a turning end thrust. The numbers used here are recomputed
  (section 13, T8).

Disagreements and errors found are in section 14.

## 1. System, assumptions, symbols

One vehicle: a structure of particles with assumed shapes (FB), tanks with liquid,
engines, an outer surface, jets, one sensor. O is the point of the undeformed axis in the
gimbal plane, x points to the nose, z to the heat shield.

| Symbol | Unit | Meaning |
|---|---|---|
| r, v | m, m/s | position and velocity of O, inertial components |
| q | – | attitude, body to inertial, scalar first |
| ω | rad/s | angular velocity, body components |
| η, η̇ | [η], [η]/s | N generalized coordinates: shapes of the structure, and per slosh mass its displacement along y and z in m |
| m_k, p_k | kg, m | particles and their present positions from O |
| m, s, c | kg, kg m, m | Σm_k, Σm_k p_k, s/m |
| u_i, v_i, w_i | m/[η] | displacement of the axis by shape i |
| v_i′, w_i′, ϑ_i | rad/[η] | slopes and torsion of the section |
| S_ij(x) | m/[η]² | ∫₀ˣ (v_i′v_j′ + w_i′w_j′) dx, negative for x < 0 |
| G | kg m/[η]² | Σ_k m_k S(x_k) with slosh coupling, (4.5) |
| K, C | J/[η]², J s/[η]² | stiffness and damping of the structure |
| f, C | N, N m | force and couple on a section |
| F, T, Q | N, N m, J/[η] | right sides of FB (8), F and T in body components about O |
| a | m/s² | F_x,ext/m, the axial reading of an accelerometer |
| μ_k | kg | propellant in tank k |
| ṁ_i, P_i, T_i | kg/s, Pa, N | flow, chamber pressure, thrust of engine i |
| h, Δ | s | integration step, control period Δ = n h |

Assumptions, each used where it is named:

- A1. Shapes are small: rotations θ of a section count to first order. Products of θ with
  itself are dropped. (3.1), (3.2), (6.5)
- A2. The axis keeps its length when it bends. (6.8)
- A3. Tanks drain through a rigid hull; the liquid does not swirl. (4.6), FB section 7.
- A4. Within one step the distribution of mass is that of its middle. (7.4)
- A5. Commands are held during a control period. (section 5)
- A6. The whole vehicle meets air of one state and one velocity, that at the centre of
  mass. The velocity of the vehicle through it differs from section to section. (6.2)
- A7. Gravity is uniform over the vehicle. For a length ℓ the neglected torque is of the
  order 3μ/(2r³) J: 2·10⁻⁶ rad/s² near the Earth.
- A8. Liquid outside the range of PS is held by a critically damped spring. (6.12)

## 2. Equations of motion

FB (8), solved for (a_O, ω̇, η̈) by `accelerations(integrals, state, load)`. This module
forms `integrals` (section 4) and `load = (F, T, Q)` (section 6). FB (8) has K and C on its
right side; they are part of Q here.

## 3. One section

FB (30) displaces the point (y, z) of a section by (u − yv′ − zw′, v − zϑ, w + yϑ), a
translation (u, v, w) and the small rotation θ = (ϑ, −w′, v′). With sums over the shapes
the axis point and its motion are

- (3.1) p = (x + u, v, w), θ = Σθ_iη_i, V_p = ω × p + Σ(u_i, v_i, w_i)η̇_i, θ̇ = Σθ_iη̇_i,
  θ_i = (ϑ_i, −w_i′, v_i′).

V_p leaves out the velocity of O. The power of forces f_n at the points d_n of the section
is Σf_n·(V_O + V_p + (ω + θ̇) × d_n) (A1) = f·(V_O + V_p) + C·(ω + θ̇), with f = Σf_n and
C = Σd_n × f_n. The coefficients of V_O, ω and η̇_i are the generalized forces:

- (3.2) F = f, T = p × f + C, Q_i = f·(u_i, v_i, w_i) + C·θ_i.

So the loads at one station are added first and mapped once. A vector known in the axes of
the section, g_s, is g = g_s + θ × g_s in body axes; the inverse is g_s = g − θ × g (A1).

## 4. The vehicle as tables

### 4.1 Blending

All integrals of FB section 4 and G are linear in the particle masses. A tank is tabulated
at up to 12 masses μ⁰ < μ¹ < …, each knot a set of particles. Between two knots

- (4.1) φ = (μ − μʲ)/(μʲ⁺¹ − μʲ), I(μ) = (1 − φ)Iʲ + φIʲ⁺¹,

which is the integral of the particles of both knots with masses (1 − φ)m_k and φm_k: a
possible distribution of mass. Hence the mass matrix is positive definite wherever it is at
both knots, and the builder checks it once with all tanks at the first knot and once at the
last. μ outside the table counts as the nearest end. The first knot is what the engines
cannot use.

### 4.2 The particles of one knot

PS gives for the liquid of mass μ: slosh mass m₁ at height x₁ (first mode), Λ = ω²/a, the
rest m₀ at x₀ with transverse inertia J₀ about its own centre, and the centroid x̄ of all.
Higher modes stay with the rest. The liquid at rest has the inertia
J_l = J₀ + m₀(x₀ − x̄)² + m₁(x₁ − x̄)² about x̄. With m_s the slosh mass that is used and x_s
its height, the fixed part keeps mass, first and second moment of all liquid:

- (4.2) m_f = μ − m_s, x_f = (μx̄ − m_sx_s)/m_f,
  J_f = J_l − m_s(x_s − x̄)² − m_f(x_f − x̄)².

With m_s = m₁ this is m₀, x₀, J₀; for the token mass below, and for a tank without slosh
coordinates (m_s = 0), it differs. Two particles m_f/2 at x_f ± √(J_f/m_f) on the axis have m_f, x_f and J_f. They have no
inertia about x: liquid does not follow the roll of its tank. The slosh mass is
`slosh_point` of FB: it moves with the section at x₁ and by its two coordinates.

A particle can stand outside the tank (PS). Then it rides on a rigid lever: with the
nearest point x_c of the tank and e = x − x_c

- (4.3) v_i(x) = v_i(x_c) + e v_i′(x_c), w_i the same, slopes, u and ϑ those at x_c.

**Token mass.** Where nothing sloshes (full, empty, or the annulus around an inverted
dome) m₁ = 0 and its coordinates would move no mass. The builder then takes
m_s = 10⁻⁶ μ from the fixed part, at x̄, with Λ = ξ₁/R, ξ₁ = 1.8412 the first root of J₁′,
the value of a deep tank. 10⁻⁶ is a choice: far above rounding, far below any effect.

### 4.3 G

- (4.4) G_ij = Σ_k m_k S_ij(x_k) over structure and liquid, each liquid particle at its
  own station (FM 7.2, the contract). With the slosh coordinate s of a mass m₁, along y:
- (4.5) G_is = G_si = m₁ v_i′(x₁), and with w_i′ for the coordinate along z.

(4.5): the axial force m₁a that carries the slosh mass acts along the tilted tank axis, so
on the mass it has the lateral part m₁a v′; that is Q_s = +a m₁v_i′η_i. The virtual work of
the reaction gives the symmetric entry. S comes from the shapes; the default quadrature is
composite Gauss–Legendre, 32 panels of 8 nodes from 0 to x.

### 4.4 Drain

With flow ṁ_k out of tank k (> 0), (4.1) gives the rates of s and J exactly:

- (4.6) ds/dt = −Σ_k ṁ_k (sʲ⁺¹ − sʲ)/(μʲ⁺¹ − μʲ), the same with J, at η = 0 (A3).

With exhaust ṁ_i at the exit (x_e − ℓ_e, y, z), ℓ_e from gimbal point to exit, FB (22) gives
the force −2ω × (ds/dt + Σṁ_i r_i) and the torque −(dJ/dt + Σṁ_i(|r_i|²1 − r_ir_iᵀ))ω.
All that leaves a tank leaves an exit, as FB (22) needs. It uses `InternalFlow` and no
feed lines.

### 4.5 Slosh parameters

Stored per knot, blended with (4.1): m₁, m₁x₁, κ = m₁Λ, and the damping. PS has
ζ = ζ_v0 a^(−1/4) + ζ_b with ζ_v0 = (viscous factor)(viscous group at a = 1). The damping
coefficient 2ζm₁√(Λa) is then

- (4.7) κ_h = m₁ max(Λ, 1/R), for liquid that is held, (6.12),
- (4.8) c = d_v a^(1/4) + d_b a^(1/2), d_v = 2m₁√Λ ζ_v0, d_b = 2m₁√Λ ζ_b.

Blending κ, d and m₁ and not Λ and ζ keeps force laws of the blended particle set.

## 5. Effectors under a held command

### 5.1 Chamber pressure

First-order lag (NP), command P_c from the throttle, zero for engines that are off:

- (5.1) P(t + τ) = P_c + (P(t) − P_c) e^(−τ/τ_e).

At the start of a control period, after the law has given its throttle, an engine without
throttle whose pressure is below 10⁻³ of the design value is set to zero, so that it ends (a
choice).

Two things stop an engine at once, P = 0, a hard cut:

- *Failure.* Its failure time has come: it is lost for good.
- *A dry tank.* A tank that some engine draws from would end the step below its first knot.
  The tank is marked dry at the start of that step and stays so. An engine runs only if it is
  not lost and neither tank of its present feed is dry, so an engine that starved on the main
  tanks can run again on the landing tanks. Stopping engines spares the other tank, so the
  flows are computed again with the new mark, until no further tank is found dry: at most one
  pass more than there are tanks. What stays in the tank is less than the step would have
  used. The mark is tested with the mass at the end of the step, ≥ the first knot, and only
  for a tank with flow.

### 5.2 Flow and propellant

ṁ_i(τ) is the flow of NP at P(τ), at the ambient pressure at the start of the control
period; that pressure matters only below choking. Oxidizer and fuel are ṁr/(1 + r) and
ṁ/(1 + r), r the mixture ratio. The tanks of the phase (main or landing) are drained.
With the flows of a tank f₀, f_½, f₁ at the start, middle and end of a step, the parabola
through them has the integrals

- (5.2) μ(h/2) = μ − (h/24)(5f₀ + 8f_½ − f₁), μ(h) = μ − (h/6)(f₀ + 4f_½ + f₁).

Error per step O(h⁴) and O(h⁵): the flow is an exponential.

### 5.3 Angles

*Gimbal.* The actuator of TV is a second-order lag with limits on angle and rate. It has no
closed form once the rate limit acts, so its own step (RK4, then the projection on the
limits) is taken twice over h/2. That gives the state at h/2 and at h, with an error of
order h⁵ per step.

*Surface.* First-order lag with a rate limit V and stops. With the target u (command moved
between the stops), e = u − δ, and N = Vτ_s:

- (5.3) δ̇ = clamp(e/τ_s, −V, V),
- (5.4) |e| ≤ N: δ(τ) = u − e e^(−τ/τ_s). |e| > N: δ = δ₀ + V sgn(e) τ up to
  τ₁ = (|e| − N)/V, then δ = u − N sgn(e) e^(−(τ − τ₁)/τ_s).

δ̇ is continuous at τ₁. The solution is a flow: two calls over τ/2 are one over τ.

## 6. Loads at one instant

Input: state, time inside the step (0, h/2 or h, which selects the effectors), turbulence.

### 6.1 Centre of mass and air

- (6.1) c = s(η)/m, ċ = ω × c + Σ_i S_iη̇_i/m, r_c = r + Rc, v_c = v + Rċ,

S_i the translation coupling of FB. The mean wind of WF at the altitude of r_c, a gust and
the turbulence add up to the wind; WF then gives the state of the air and the velocity
v_rel of the centre of mass through it. The velocity of the air itself is v_c − v_rel
everywhere (A6), so a point of a section moves through the air with

- (6.2) V = Rᵀ(v − v_c + v_rel) + V_p = Rᵀv_rel − ċ + V_p, body components.

**Dispersed density.** With a factor f_ρ: density, pressure and dynamic pressure times f_ρ,
mean free path over f_ρ (WF). Temperature and speed of sound stay.

The skin has the recovery temperature of SA, at most a given maximum. Without dynamic
pressure no aerodynamic load is computed.

### 6.2 Gravity

(m g, s × g, S_i·g) of FB with g = Rᵀg(r_c) (A7).

### 6.3 Engines

Thrust T_i = T(f_T P_i, p_a) of NP, along d_i = (cos p cos y, cos p sin y, −sin p) in the
axes of its section, at the gimbal point (0, y_i, z_i) of the section. The pressure at a
gimbal section is that at the centre of mass plus the weight of the air between:

- (6.3) p_a = p + ρ |g| e_up·(r_c − r_e), e_up = −g/|g|, r_e the section on the
  undeformed axis.

With f = ΣT_id_i, C = Σ(0, y_i, z_i) × T_id_i in section axes, turned by θ_e, (3.2) gives
the load of all engines of the section. The exit pressure force is inside T_i.

Factors: the chamber pressure counts with the factor f_T, for thrust and flow; the flow is
divided by f_I. So thrust changes by f_T (exactly in vacuum) and specific impulse by f_I.

### 6.4 Strips, faces, surfaces

- (6.4) In section axes, V_s = V − θ × V, and its gradient along the axis
  dV_s/dx = ω × e_x + Σ(0, v_i′, w_i′)η̇_i − (0, V_x v″, V_x w″).

The last term is −θ′ × V with θ′ = (ϑ′, −w″, v″) and only V_x kept, the large component
when the slender-body term matters. Products of ω and θ are dropped as well: they are
ω_xθ against Vv″ ≈ Vθ/ℓ, and ω_xℓ/V is below 10⁻² for a tenth of a radian per second.
v″ is the mean over the strip, from the slopes at its ends. SA returns force and moment in section axes; both are turned by θ, then (3.2).

A flap or a fin is rigid and moves with the section at its attachment. The velocity of its
centroid d (from the axis point of that section, undeformed section axes) is
V_s + (ω + θ̇) × d. SA returns the load about the hinge or at the centre of the fin; it is
moved to the axis point with d × f.

Aerodynamic loads are multiplied by f_A. The **crossflow drag** of a body broadside to a
slow stream is the least certain number of SA: the model has 0.33 where cylinders at a
Reynolds number of 10⁷ have 0.50 to 0.76. It has its own factor f_C. SA adds the crossflow
force f_n to the slender-body force with the weight 1 − s_N (s_N: share of Newtonian flow,
a smooth step of the Mach number from 3 to 5) and (1 − b_n) (b_n: share of free-molecular
flow normal to the wall), so

- (6.5) strip force += (f_C − 1)(1 − s_N)(1 − b_n) f_n(V_s),

f_n of SA with the section drag at the crossflow Mach and Reynolds number and the end
factor of the body. It acts through SA's lever for pressures. At f_C = 1 nothing changes.

### 6.5 The axial load bends

This is what small shapes leave out: when the axis bends, a point at x comes nearer to O by
½ηᵀS(x)η (A2). A force f_x at x does the work −½f_xηᵀSη, and a mass m_k in the apparent
gravity a does +½m_ka ηᵀSη. So (FM (39))

- (6.6) Q_i = a Σ_jG_ijη_j − Σ_d f_x,dΣ_jS_ij(x_d)η_j,
- (6.7) a = F_x/m, F the sum of engines and aerodynamics.

The first term gives K − aG. The second belongs to every external axial force away from O:

- engines at a section x_e: −f_xS(x_e)η, S stored with the section;
- aerodynamic forces. S(x_d) is a sum over the strips behind d. Exchange the sums: with
  P_k the axial force ahead of the middle of strip k (half of its own, all of the strips,
  faces and surfaces ahead of it) and L_k the length of axis from the end of the previous
  strip, or from O, to the end of this one,
- (6.8) Q_i = −Σ_k P_kL_k(v_i′v′ + w_i′w′)_k: the couple (0, P_kL_kw′, −P_kL_kv′) in (3.2),
  on the shapes only. It is a pair of internal forces and adds nothing to F or T.

L_k = 0 for a strip behind O: its load, small because it is near O, does not count in (6.6).

(6.6) is right to first order in η, like the shapes. Centrifugal stiffening is not in it.

### 6.6 Structure

Q = −Kη − Cη̇.

### 6.7 Slosh

The liquid of tank k feels, at the station x₁ of its slosh mass, the specific acceleration
of the rigid vehicle there, F/m + α × ξe_x + ω × (ω × ξe_x). With ξ = x₁ − c_x,
T_c = T − c × F of engines and aerodynamics, J_c the inertia about c without products, and
α from Euler's equations:

- (6.9) a_s = F_x/m − (ω_y² + ω_z²)ξ,
- (6.10) b_y = F_y/m + (α_z + ω_xω_y)ξ, b_z = F_z/m − (α_y − ω_xω_z)ξ,
  α_y = [T_c,y + (J_zz − J_xx)ω_xω_z]/J_yy, α_z = [T_c,z + (J_xx − J_yy)ω_xω_y]/J_zz.

The products of rates in α must not be left out. With J_yy = J_zz they add up to
(J_xx/J_yy)ω_xω_yξ in b_y: a slender vehicle that spins and cones without torque hardly
accelerates its axis sideways. (ω_xω_yξ alone is 0.46 m/s² for the test vehicle at 0.4 and
0.3 rad/s, the true value 0.02 m/s².)

The model holds (PS section 13) if

- (6.11) a_s > 0, a_s ≥ a_min (Bond number 100), (b_y² + b_z²)^½ ≤ ¼a_s, and neither knot of
  the blend *that has a share* has its surface near an inverted dome. a_min is the larger of
  the values of the knots with a share.

Then, for both coordinates of the tank, Q_s = −κa_sη_s − c(a_s)η̇_s, FB (16) with (4.8).
The coupling with bending and the tilt of the liquid are in G.

Otherwise the liquid lies against some wall, or floats, and no linear model describes it.
It is then held:

- (6.12) Q_s = −k_hη_s − 2√(k_hm₁)η̇_s, k_h = κ_h max(A, a_h), A = (a_s² + b_y² + b_z²)^½.

Sideways with A = b_y the mass comes to rest at 1/max(Λ, 1/R) off the axis, about half the
radius for deep liquid and never beyond the wall. a_h = 1 m/s² is an ESTIMATE: a floor for
coast, where the true liquid drifts freely. Critical damping is a choice; it lets the
liquid settle without ringing. The summary counts the time.

(6.11) is decided at the first stage of a step and kept for its other three, so that the
force is smooth inside a step.

### 6.8 Jets, drain and exhaust

The jets put a pure couple on their section, held for a control period. Drain and exhaust:
section 4.4, with the flows of the middle of the step.

## 7. One step

- (7.1) effectors at 0, h/2, h (section 5), once per engine and surface;
- (7.2) propellant at h/2 and h, (5.2);
- (7.3) mass properties, G, slosh parameters and InternalFlow at μ(h/2), once;
- (7.4) RK4 of FB section 9 on (r, v, q, ω, η, η̇) with the loads of section 6 at each
  stage, then the projection of q;
- (7.5) turbulence advanced along Vh with the next numbers of the random stream, V and the
  altitude (for the parameters) those of the first stage. Number 0 of the stream makes the
  stationary start, when a phase begins and none has been drawn; then one number per step.
  The gust that acts in a step is that of its start, the same at all four stages.

**Order.** Commands, turbulence and the mass distribution are constant inside the step, the
effectors are read at the exact stage times, and all loads are smooth. So the step has
order four, up to A4. For A4 take a constant force F and a flow ṁ. The step uses 1/m(h/2),
the true gain in velocity is ∫1/m dt. The expansion about the middle leaves

- (7.6) ∫₀ʰ dt/m − h/m_½ = (h³/24)(1/m)″ = (h/m_½)(ṁh/m)²/12.

A relative error of (ṁh/m)²/12: 5·10⁻⁹ for ṁ/m = 5·10⁻³ 1/s and h = 0.05 s. In position the
acceleration a(t) = a_½ + a′(t − h/2) gives −a′h³/12 per step that the step does not see, so
the path is too long by h²/12 times the change of the acceleration, less the integral of
the lost speed: 2 mm for a change of 10 m/s² at h = 0.05 s. Formally the order is two, with
these coefficients. Tables of the atmosphere and of coefficients are piecewise: at a knot
the order drops for one step. So it does when a gimbal meets its rate limit, a kink in the
motion of the actuator: seen as an error of second order, 10⁻⁶ m/s for three engines of 1 MN
that turn a vehicle of 160 t at h = 3 ms.

**With control.** The command of period k uses the state at its start. Refining h at fixed Δ
converges with order four to the sampled system. Refining Δ converges to the continuous
loop with order one, because a held command is late by Δ/2 on average.

**Stability.** RK4 is stable on the imaginary axis up to 2√2, so h < 2.83/Ω_max for the
highest free frequency kept.

## 8. Control, once per period

### 8.1 What is measured

The sensor sits at x_m and turns with its section:

- (8.1) q_m = q ⊗ [1, θ_m/2]/|·|, ω_m = (ω + θ̇_m) − θ_m × (ω + θ̇_m).

Navigation adds constant errors: position, velocity, a small rotation δ of the attitude
(q ⊗ [1, δ/2]/|·|) and a rate bias. Position and velocity are those of the centre of mass,
(6.1). If any of these numbers is not finite the flight ends (NavigationNotFinite) before
guidance is called: guidance does not check.

### 8.2 Demand

TV section 10, in this order: attitude error, feedback angular acceleration, filters per
axis, plus feed-forward, limit, then

- (8.2) τ = J_cα + ω_m × J_cω_m, J_c = J − m(|c|²1 − ccᵀ) at η = 0.

Filters begin in the steady state of their first input. Their sample time must be Δ. The
steady state of the filter of TV is its input, whatever its coefficients. A place in the
chain without a filter therefore remembers its signal, so that a filter that a later phase
puts there begins without a jump.

If the settings ask for it, the aerodynamic torque about the centre of mass at the present
deflections is subtracted from τ. It is computed for the undeformed vehicle, turning with
ω_m, in the true air of the instant (density factor, wind and turbulence included: an
autopilot measures its air), without engine exhaust and with f_A = f_C = 1: the coefficients
it can only take from its model.

### 8.3 Engines

The allocation of TV with the nominal thrust (factor one) at the middle of the period, from
(5.1), at the present ambient pressure, zero if negative. Engines that cannot run have none. What the engines give at the allocated angles is subtracted.

### 8.4 Surfaces

The rest R is asked of the n surfaces. Effectiveness by central differences of the torque
about the centre of mass, undeformed vehicle, δ_j ± 0.05 rad:

- (8.3) B_aj = [τ_a(δ_j + ε) − τ_a(δ_j − ε)]/(2ε).

The loads of SA on one surface do not depend on the others, so a column costs two loads.
Unknown x = δ − δ_neutral. Let x₀ = δ_present − δ_neutral if aerodynamics is compensated
(its torque then contains that of the present deflections), else x₀ = 0. Rows are divided
by the inertias, so all count as angular accelerations: A = J_c,aa⁻¹B, ρ = J_c,aa⁻¹(R + Bx₀)_a.

- (8.4) minimize |Ax − ρ|² + λ²|x|², λ² = ε_s² tr(AᵀA)/n, ε_s = 0.03,
  (AᵀA + λ²1)x = Aᵀρ.

λ is needed because three equations do not fix n surfaces and two flaps do not span three
torques. It returns surfaces that are not needed to neutral and costs about ε_s² of the
torque where B is well conditioned. ε = 0.05 rad and ε_s are choices.

Stops: solve; surfaces beyond a stop are fixed at it and moved to the right side; solve for
the others; at most n times. That is the usual redistribution, not the exact constrained
minimum. Without dynamic pressure the surfaces go to neutral.

### 8.5 Jets

What is left goes to `average_torque` of TV, with its smallest pulse and its limits. TV
keeps the smallest pulse as a fraction of the control period it was made for, so nothing
here can notice jets that were made for another Δ than that of the phase.

## 9. Bending moment

Free body of everything ahead of station x_s, about the axis point p_s:

- (9.1) masses at load stations: a mass m at x between stations x_j and x_j+1, with the
  inertia i about its own centre across the axis, is split into shares 1 − φ and φ,
  φ = (x − x_j)/(x_j+1 − x_j), of m and of the rotary inertia i − m(x − x_j)(x_j+1 − x). Then
  mass, first moment and moment of inertia of the two shares are those of the mass, since
  (1 − φ)x_j² + φx_j+1² = x² + (x − x_j)(x_j+1 − x). The rotary inertia may be negative.
  A particle of the structure has i = ½m(y² + z²), the mean of the two axes. The liquid of
  each knot is taken in 64 slices of its depth, and only its masses m_j are kept: they say
  where it pushes, not how hard.
- (9.2) a mass m of the structure at a station, at its displaced position p, has the apparent
  weight w = m(g − a_O − ω̇ × p − ω × (ω × p) − 2ω × ṗ − p̈), ṗ, p̈ = Σ(u_i, v_i, w_i)η̇_i, η̈_i,
  and the couple −[J_jα_j + ω × (J_jω)] on y and z, α_j = ω̇ + Σ_i(0, −w_i′, v_i′)η̈_i,
  J_j = diag(I_x,j, I_j, I_j), I_j its rotary inertia. I_x,j is the inertia about the axis,
  m(y² + z²) of the particles, shared like their mass. In components,
  −I_jα_j,y − (I_x,j − I_j)ω_xω_z and −I_jα_j,z + (I_x,j − I_j)ω_xω_y.
- (9.3) M(x_s) = Σ_ahead [(p − p_s) × (f + w) + C] = M_O − p_s × F_ahead, with M_O and
  F_ahead the sums about O of all loads and weights at stations greater than x_s.
- (9.4) the liquid pushes as the three particles of (4.2) do, for those are what the equations
  of motion know. The apparent weights w₁, w₂ of the pair that is fixed to the tank, at x₁, x₂,
  become station forces that grow linearly along the depth:
  f_j = (m_j/m)[W + (x_j − x̄)D], W = w₁ + w₂, D = [(x₁ − x̄)w₁ + (x₂ − x̄)w₂]/s²,
  m = Σm_j, mx̄ = Σm_jx_j, ms² = Σm_j(x_j − x̄)². Then Σf_j = W, Σ(x_j − x̄)f_j is the first
  moment of the pair, and what the displaced positions leave of the moment about O,
  Σp_k × w_k − Σp_j × f_j, is shared like m_j. The slosh mass is an item of its own at its
  displaced position. Both knots around the fill count with their shares.

The sums run once from the nose to the tail. What is recorded is (M_y² + M_z²)^½. The
accelerations are those of FB (8) for the same loads, so the sum over the whole vehicle
vanishes, but for

- the shapes of the structure, taken at the stations instead of at its particles: an error of
  second order in the distance of the stations (T12). In the flights of the tests it is
  0.4 percent of the greatest moment at the tail, for a vehicle that vibrates violently in
  empty space 3 percent with 31 stations;
- the forces of drain and exhaust, InternalFlow, which are not put on stations: 2 percent of
  the greatest moment for a rigid test vehicle that turns in a vacuum with 930 kg/s, less in
  the air, where the moments are larger;
- half the rotary inertia of one interval h of the stations, which sits at the station itself:
  Fh³/(2ℓ²) for the beam of T12.

Why not evaluate (9.2) along the depth of the liquid: the first version did. With the
curvature of a bending mode the mean acceleration of the column differs from that of the three
particles, by little for the column but by much against the light structure that must carry
the difference. In the vibrating vehicle above a moment of the size of the greatest one was
left at the free tail, and could be recorded as the greatest.

## 10. Phases

`fly_phase` repeats for each control period, in this order:

1. engines whose failure time has come are lost.
2. mass properties, flight condition, measurement, navigation; not finite: NavigationNotFinite.
3. the end condition: Ended. t ≥ latest time: TimeLimit. The number of periods allowed in this
   call is flown: Paused. In this order.
4. guidance: attitude command and throttle of every engine; not finite, or an attitude
   quaternion without length: CommandNotFinite. Then extinction, section 5.1.
5. demand and allocation, section 8.
6. sample: loads and accelerations at this instant with the effectors as they stand and the
   new jet couple, bending moment, peaks, recorder.
7. n steps, section 7, with the ambient pressure of 2 for the flows. The state is that of the
   last good step if one fails.

Before the first period the input is checked: a positive finite period, at least one step,
filters whose sample time equals the period exactly, finite neutral deflections; factors
finite, those of density, wind, thrust, aerodynamic force and crossflow drag not negative,
those of specific impulse and dry mass positive; failures of engines that exist, at a finite
time; a latest time that is a number (it may be infinite); every tank between its first and
last knot. Otherwise InvalidSettings, and nothing is changed. Errors of navigation that are not
finite show as NavigationNotFinite.

Everything that lasts is in the vehicle state (motion, propellant, pressures, angles, lost
engines, filters, turbulence, counters), the memory of guidance and the summary. A paused
flight goes on with the same bits, since 1 and 2 are computed again from the same numbers and
nothing else is done before a pause. A law whose end condition or memory changes when asked
would break this: the end condition may only read.

**Summary.** At the start of every period, with the time: the greatest dynamic pressure, Mach
number, altitude, |f_x|/m and (f_y² + f_z²)^½/m of the external force f (engines, air, no
gravity), stagnation heat flux at the equilibrium wall temperature, bending moment with its
station, and the envelope of the bending moment per station. The heat load is the trapezoid
sum of the flux between periods. The impulse of the jets is Σ|couple|Δ. The propellant used is
Σ(μ − μ(h)) over tanks and steps. The time with held liquid counts a step if any tank was
held at its first stage. The time in an extrapolated atmosphere counts a period if the altitude
at its start is above the last node of the atmosphere and there is still air.

End of a phase: Ended, TimeLimit, Paused, InvalidSettings, NavigationNotFinite,
CommandNotFinite, SingularMassMatrix (finite loads, but FB finds no accelerations: since the
builder has checked the mass matrix, only displacements that ran away), StateNotFinite.

**Not here.** No law, no end condition and no helper of this module predicts where an
unpowered vehicle comes down.

## 11. Dispersions

Factors, one each: density, wind (mean wind and gust), thrust, specific impulse, dry mass,
aerodynamic force, crossflow drag. The dry mass multiplies all integrals of the structure
and its G, not its stiffness. Up to four engines with the times of their failure. Constant
navigation errors. A random stream for turbulence. With all factors one, no failure, no
error and no stream the flight is nominal.

## 12. Separation

FB section 11 fits the state of a part to the motion of its particles in the parent. It
needs the same particles in the same order with the same masses. Here the lists are: a
range of the particles of the structure, times the dry-mass factor, then for each tank the
particles of the two knots around its mass, with shares (1 − φ) and φ. The tanks of the
part must have the same knots as those of the parent. Chamber pressures, gimbal states,
deflections and propellant go along by index; filters start anew; time, turbulence and
counters are copied. The impulse of the separation itself is not modelled.

## 13. Tests

| | Test | Follows from |
|---|---|---|
| T1 | No load: linear and angular momentum and, without slosh damping, energy through `fly_phase` | FB (8) |
| T2 | Vertical ascent in vacuum with constant flow: Δv = c ln(m₀/m₁) − gt, height; error coefficient (7.6) | Sutton (4-20), (7.6) |
| T3 | Stiff vehicle against `rigid_body` with the same torque | limit K → ∞ |
| T4 | Order four at held commands; order one in Δ | section 7 |
| T5 | A rigid rotation as a shape: configuration A (body turned by θ, η = 0) and B (body not turned, η = θ) are one vehicle. The accelerations of A, written in the coordinates of B, satisfy B's equations to O(θ²), with thrust, gravity, air, slosh | (3.1)–(6.8) |
| T6 | Loads in a steady wind equal loads in a moving frame, and so does the flight | (6.2) |
| T7 | Free uniform beam under thrust: ω₁², ω₂² of the exact beam at Tℓ²/EI = 0, 25, 50, 100 | (6.6) |
| T8 | They merge at 109.69; in flight, bounded below and growing above | (6.6) |
| T9 | Slosh pole of Wie (9.3a), and its motion in flight | (4.5), (6.7) |
| T10 | Attitude loop with bending and slosh: stable and unstable on the two sides of the gain that `PlanarVehicle` gives | section 8 |
| T11 | Propellant used equals the integral of (5.1) | (5.2) |
| T12 | Bending moment of a uniform free beam pushed sideways at one end: Fx(1 − x/ℓ)², greatest 4Fℓ/27 at ℓ/3; none left at the tail of a vehicle with all its loads; a free tube that spins and cones, (13.1) | (9.3) |
| T13 | Allocation: demand met inside the limits, neutral without demand, stops respected; the torque of flaps, engines and jets at their commands, from the loads of section 6, is the demanded one | (8.2)–(8.4) |
| T14 | Pausing after any period gives the same bits; so does repeating | section 10 |
| T15 | Separation keeps momentum | section 12 |
| T16 | Every named status occurs for the input that causes it; any legal start ends with a status | section 10 |
| T17 | Crossflow drag, density and force factors scale their loads; an engine failure, a dry tank, held liquid, jets with a dead zone | (6.5), 5.1, (6.12), 8.5 |

T7, T8: the lateral motion of the beam in body axes, with the thrust T turning with the end
at x = 0 and a = T/(m̄ℓ), is EIv⁗ + T[(1 − x/ℓ)v′]′ + m̄v̈ = (rigid terms), free ends. FM solves
it by power series; the table there is used here. Checked again with a Chebyshev tau method of
30 terms (NumPy 2.5.5, SciPy 1.18.1): the same to eight digits, merge at 109.689192. Twelve
Legendre shapes in the vehicle give the frequencies to 2·10⁻⁵ of ω².

T12: free uniform beam, mass M, force F at x = 0. The centre has F/M, the angular
acceleration is F(ℓ/2)/(Mℓ²/12), so the lateral acceleration is (F/M)(4 − 6x/ℓ), and the
moment of what lies ahead of x is Fx(1 − x/ℓ)² in magnitude; zero slope at x = ℓ/3.

T12, tumbling: free uniform tube, mass μ per length, k the radius of gyration of a section
across its axis, so I_x = 2μk²ℓ and I_t = μℓ(ℓ²/12 + k²); s is the distance from the middle,
λ = I_x/I_t. Euler gives ω̇_z = (λ − 1)ω_xω_y. A length feels the force −μλω_xω_ys along y and
the couple −μk²[(λ − 1) + (1 − 2)]ω_xω_y = −μk²(λ − 2)ω_xω_y about z. Their moment ahead of
s, with H = ℓ/2, is

- (13.1) M_z = −μω_xω_y{λ[(H³ − s³)/3 − s(H² − s²)/2] + k²(λ − 2)(H − s)},

zero at both ends because λ(ℓ²/12 + k²) = 2k².

The C++ twin has tests of its own that take other routes: the actuator against small steps;
free precession in closed form, in both precisions; the slosh period of two bodies from
Newton's laws; the merge of T8 by determinants, where the shapes converge from above (eight
per plane give 109.7270, nine 109.6903, twelve 109.68919); the bending moment against a sum
over all particles ahead; the couples (6.8) against the integral of the slopes; the angular
acceleration that the gimbals make against the demanded one; the same bits on threads.

Golden vectors go from C++ to Rust, `simulation_<table>.tsv`: structure (1 row), tanks (12),
mass (24), effectors (36), loads with accelerations and bending moments (60), control (48),
steps (40) and whole flights of 200 steps (4). Both languages build the vehicle themselves.
The worst relative difference is 1.2·10⁻¹², in the allocation to surfaces.

Signs, factors and terms of the Rust module were changed one at a time, 80 in all, to see
whether a test notices. All are noticed now. In Rust seven of them only by the golden vectors:
the present deflection and the rates of the vehicle in (8.4), the factor on the wind, the
start of the filters, the flow of the engines in the sampled loads, the distance flown
through the turbulence, and the decision (6.11) kept over a step.

## 14. Disagreements and errors found

- **Critical thrust of the uniform beam.** The number handed to this module, 109.73, comes
  from a search that calls two frequencies equal while their imaginary part is below a
  thousandth of them. With an exact criterion the same equations give 109.69 (FM:
  109.689192). At 109.727 the pair already has an imaginary part of 30 in ω². According to
  FM, Beal prints 109.9; the scan could not be rendered here and was not read again.
- **Five errors of the first version of this module**, found when it was built a second time:
  (6.10) kept ω_xω_yξ and left out the products of rates in α, which nearly cancel it; the
  couple of (9.2) had no ω × (Jω), which left 5 kN m at the free tail of a vehicle that spins
  and cones; the rotary inertia of an empty tank was 0/0, and with it every bending moment
  between the first two knots; a filter that a later phase brought in began from zero; the
  bending moment gave the liquid another acceleration than the equations of motion, (9.4).
- **Zipfel** keeps one centre of mass and one inertia and takes moments about it. With
  drain and slosh that point is not fixed in the body, so FB takes O. Same physics.

## 15. Constants and choices

| Value | Meaning | Source |
|---|---|---|
| 0.25, Bond 100 | range of the slosh model | PS |
| 1 m/s² | least acceleration that holds liquid outside the range | ESTIMATE, (6.12) |
| 10⁻⁶ | token slosh mass over liquid | choice, 4.2 |
| 10⁻³ | extinction pressure over design pressure | choice, 5.1 |
| 32 × 8 | default quadrature of S | choice, 4.3 |
| 64 | slices of liquid for the bending moment | choice, (9.1) |
| 0.05 rad, 0.03 | difference and damping of surface allocation | choices, 8.4 |
| 3, 5 | Mach numbers of the Newtonian blend | SA |
| 40, 6, 12, 48, 4, 8, 32, 4, 4, 3 | capacities: engines (TV), tanks, knots, strips, faces, surfaces, load stations, engine sections, failures, filters per axis | choices |

## 16. Not modelled

The particles that stand for liquid can lie outside the tank (4.2), and S (4.3) is taken
there: shapes must be defined that far, or the builder refuses the vehicle.

Ground contact and release; jet propellant; inertia of nozzles and flaps ("tail wags dog",
TV section 9) and the loads of moving them; higher slosh modes as motion; sloshing of large
amplitude; change of the air along the vehicle; torque of a gravity gradient; centrifugal
stiffening; plume loads other than on end faces; integral action in the attitude loop;
delay between sensor and command.
