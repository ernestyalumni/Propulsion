# Lateral propellant slosh as an equivalent mechanical system

**Serves:** the liquid in the tanks of a launch vehicle, as the flight dynamics
sees it. For each lateral mode the liquid is replaced by one mass on a spring,
and the rest of the liquid by one fixed mass. The replacement puts the same
force and the same moment on the tank as the potential flow does, for every
small motion of the tank.
**Used by:** `cosmos_dynamics::flexible_body`. Each slosh mass is a particle
with two lateral displacements as generalized coordinates and the stiffness
m_n λ_n a, where a is the axial acceleration of the moment.
**Modules:** Rust `Cosmos/Rust/cosmos_dynamics/src/propellant_slosh/`, C++
`Cosmos/Source/Dynamics/PropellantSlosh/`.
**Frames and units:** `Cosmos/VEHICLE_LIBRARY.md`. SI throughout.

Page numbers are printed folios. All web sources were read on 2026-12-25.

## 0. Sources, and where they disagree

| Source | Used for |
|---|---|
| Wie, *Space Vehicle Dynamics and Control*, 2e, §9.1 (pp. 531–541) | One slosh pendulum on a thrusting body, Eqs. (9.1)–(9.4). He takes the slosh parameters as given. |
| Sutton & Biblarz, 9e, ch. 6 (pp. 197–199) | Qualitative only: an uncovered outlet, a moving centre of gravity, baffles. |
| NASA SP-106, Abramson (ed.), 1966, NTRS 19670006555 | Linear theory (ch. 2), damping (ch. 4), mechanical models (ch. 6), low gravity (ch. 11). |
| NASA SP-8009, 1968, NTRS 19690005221 | Model parameters for the cylinder and the 45° cone (Table I, p. 12), equal-volume rule (p. 3), Bond number (§2.3), wave breaking (p. 9). |
| Dodge, *The New "Dynamic Behavior of Liquids in Moving Containers"*, SwRI, 2000 | Model tables (ch. 3), ring baffles (§2.3), low gravity (§4.5). |
| NESC Technical Bulletin 22-06, NTRS 20220011709; VanZwieten et al., 2022, NTRS 20220013819 | Present practice: spring, mass and damper with parameters scheduled on level and acceleration. Tests of nonlinear damping. |
| Willis et al., *High spots for the ice-fishing problem with surface tension*, arXiv 2111.10727, Table 2 | Frequencies under a rigid lid with a small opening. |

NASA SP-8031, *Slosh Suppression*, was not found on NTRS and was not read.
Humble and Zipfel do not treat slosh.

The derivation below is independent of all of them. Compared with it:

- **D1. SP-106 Table 6.1 (p. 204) is wrong.** It puts the spring-mass at
  (d/3.68) tanh(3.68 h/d) below the surface, which is 0.543 R in deep liquid.
  SP-106's own Eq. (6.28) and Table 6.4, SP-8009 Table I, and eq. (35) here give
  (2R/ξ₁) tanh(ξ₁h/2R), which is 1.086 R. The value 0.543 R results when the
  weight moment m_n a δ_n of eq. (26) is left out. The table also fails the
  relation in its own heading: that relation needs l₁ = −(d/1.84) csch(7.36 h/d)
  for the pendulum, and the table prints d/7.36. Use Table 6.4.
- **D2. The half-full sphere.** Wie (p. 534) gives a slosh mass of about 35 % of
  the propellant. A direct solution (§11.4) gives 58.0 % of the liquid present;
  Dodge's Fig. 3.4 (p. 49) reads about 0.58. The curve "m₁/M_T" of SP-106 Fig. 6.7
  (p. 206) reads 0.335 at half full, and it falls to zero in an empty tank. There
  the whole liquid slides and m₁/m → 1, so the curve is not a ratio to the liquid
  present. It is near the ratio to a *full* tank, for which the direct solution
  gives 0.290. The pendulum length agrees: Wie "about 60 %" of the radius, here
  0.641 R, hinged at the centre.
- **D3. Rounded roots.** Dodge's Table 3.2 lists ξ₂ = 5.329 and ξ₃ = 8.531. The
  zeros are 5.33144 and 8.53632, as SP-106 Table 2.2 (p. 31) has them. The 0.4547
  of SP-8009 Table I is 0.45451 with an unrounded ξ₁.
- **D4. Two misprints in Dodge §4.5 (p. 90).** Eq. (4.46a) needs σ/(ρR₀³), not
  σ/(ρR₀²), to have the unit s⁻². Eq. (4.46b) carries a factor n² that does not
  belong there: ∇²η = −(ξ_n/R)²η already gives the whole capillary term.
- **D5. Capillary shift.** For a wetting liquid at Bond numbers above 10,
  SP-8009 §2.3 says that the frequency is *lower* than without surface tension.
  Dodge's Fig. 4.19 gives about 12 % *higher* ω² at Bo = 10. The sources do not
  settle even the sign, so the module returns no frequency there (§13).
- **D6. Baffles.** SP-106 (p. 124) finds most data within ±30 % of Miles'
  formula. The NESC tests found that it over-predicts the damping of a rigid ring
  at every level and amplitude tested (VanZwieten, slide 8).
- **D7. SP-106 Eq. (4.10a) (p. 110)** prints a factor tanh(1.84 h/R) to the first
  power. Damping by a Stokes layer varies as ω^{−1/2}, so the power must be −1/4,
  as in (52). Its bracket agrees with (52): 2ξ(ξ² − 1)/(ξ² + 1) = 2.005 against
  the printed 2.
- Wie's (9.3a) and (9.3b), and SP-106 Table 6.3 for the cone, follow from this
  model without change (§9, §11.4).

## 1. Physical system and symbols

A rigid tank, axisymmetric about x, holds a liquid of density ρ. The tank flies
with the axial *specific* acceleration a: thrust and aerodynamic force per unit
mass, without gravity, positive toward the nose. Gravity acts equally on tank
and liquid and drops out. Tank axes: origin at the lowest point of the tank on
the axis, x toward the free surface and the nose, y lateral, (r, θ) with
y = r cos θ. The origin moves laterally by y_b(t), and the tank turns by ψ(t)
about +z. By symmetry the x–z plane has the same parameters.

| Symbol | Meaning | Unit |
|---|---|---|
| a | axial specific acceleration at the tank | m/s² |
| R, r_s | tank radius; radius of the free surface | m |
| H, h | station of the free surface; depth of the equivalent cylinder | m |
| V, m, x_c | volume, mass and centre-of-gravity station of the liquid | m³, kg, m |
| Φ, φ_n, Ω | velocity potential; shape of mode n; potential of the closed tank | m²/s, 1, m² |
| ζ, p | elevation of the free surface; pressure | m, Pa |
| ξ_n | n-th positive root of J₁′(ξ) = 0 | 1 |
| λ_n | ω_n²/a, natural frequency squared per unit axial acceleration | 1/m |
| m_n, x_n, δ_n | slosh mass, its station, its displacement relative to the tank | kg, m, m |
| m₀, x₀, I₀ | fixed mass, its station, its transverse inertia about its own centre | kg, m, kg m² |
| I_c | transverse inertia of the liquid in the closed tank, about the origin | kg m² |
| A | ÿ_b − aψ, lateral specific acceleration at the origin, body axes | m/s² |
| F, M | force along body y and moment about z at the origin, on the tank | N, N m |
| ζ_n | damping ratio of mode n | 1 |
| ν, σ, Bo | kinematic viscosity, surface tension, Bond number ρa r_s²/σ | m²/s, N/m, 1 |

## 2. The boundary-value problem

**A1.** The tank is rigid. **A2.** The liquid is incompressible and inviscid and
starts from rest, so its velocity is ∇Φ. Viscosity returns in §12 as a small
damping. **A3.** Displacements are small against R: conditions are applied on
the undisturbed surfaces and products of small quantities are dropped. **A4.**
Undisturbed, the free surface is a plane normal to the axis. This needs a > 0 and
Bo ≫ 1 (§13). **A5.** The level changes little in one slosh period.

Nothing below assumes that a is constant. It may vary in time.

In axes that follow the nominal flight and do not turn, the liquid feels the body
force −a per unit mass along x. A wall point at (x, y) moves with the velocity
(−yψ̇, ẏ_b + xψ̇). With n the normal out of the liquid, W the wetted wall and S
the free surface x = H:

- (1) ∇²Φ = 0 in the liquid;
- (2) ∂Φ/∂n = ẏ_b n_y + ψ̇ (x n_y − y n_x) on W;
- (3) ∂Φ/∂x = ∂ζ/∂t on S, which moves with the liquid;
- (4) ∂Φ/∂t + aζ = 0 on S, where the pressure is constant;
- (5) p = −ρ[∂Φ/∂t + a(X − H)], with X measured along the fixed axis.

A point fixed in the tank has X = x − yψ, so at that point

- (6) p = ρa(H − x) − ρ[∂Φ/∂t − aψy].

## 3. Free modes

Write ⟨f, g⟩ = ∫_S f g dS. A mode φ_n satisfies

- (7) ∇²φ_n = 0, ∂φ_n/∂n = 0 on W, ∂φ_n/∂x = λ_n φ_n on S.

Green's identity for two modes gives (λ_n − λ_m)⟨φ_m, φ_n⟩ = 0, so

- (8) modes with different λ are orthogonal on S.

The map from the value on S to the normal derivative on S is self-adjoint with a
compact inverse, so the modes are complete on S. Only modes that vary as cos θ
have ⟨y, φ_n⟩ ≠ 0, and only they push the tank sideways. In particular

- (9) y = Σ (⟨y, φ_n⟩/⟨φ_n, φ_n⟩) φ_n on S.

With the tank at rest take Φ = q̇φ_n. Then (3) gives ζ = q λ_nφ_n, and (4) gives
q̈ + aλ_n q = 0:

- (10) **ω_n² = a λ_n.** λ_n depends on geometry only.

## 4. Forced motion

Let Ω be the potential of the liquid when a lid fixed to the tank closes S and the
tank turns at unit rate about the origin (Stokes–Joukowski potential):

- (11) ∇²Ω = 0, ∂Ω/∂n = x n_y − y n_x on W and on S. On S this is ∂Ω/∂x = −y.

The potential

- (12) Φ = ẏ_b y + ψ̇Ω + Σ q̇_nφ_n

satisfies (1) and (2) term by term. From (3),

- (13) ζ = −ψy + Σ q_nλ_nφ_n.

The first term is the lid; the sum is the wave height relative to the tank.
Insert (12) and (13) in (4) and project on φ_n:

- (14) q̈_n + aλ_n q_n = −[(ÿ_b − aψ)⟨y, φ_n⟩ + ψ̈⟨Ω, φ_n⟩]/⟨φ_n, φ_n⟩.

Define

- (15) A = ÿ_b − aψ. An accelerometer at the origin reads A along body y.
- (16) δ_n = q_n⟨φ_n, φ_n⟩/⟨y, φ_n⟩,
- (17) x_n = ⟨Ω, φ_n⟩/⟨y, φ_n⟩.

Then (14) is the equation of a mass on a spring at station x_n:

- (18) **δ̈_n + aλ_nδ_n = −(A + x_nψ̈).**

The right side is minus the lateral specific acceleration of the tank at x_n, in
body axes. That statement has no sign convention in it, so it serves for both
lateral axes.

## 5. The equivalent system

The list y_b, ψ, δ₁, δ₂, … fixes the state of the liquid. Potential flow driven by
its boundary has a kinetic energy T that is quadratic in the rates, and
Lagrange's equations hold for it. The generalized forces of y_b and ψ are the
force and the moment that move the tank. So a mechanical system with the same T
and the same potential energy U in the same coordinates loads the tank
identically, in every motion.

**Kinetic energy.** For harmonic f and g, ∫∇f·∇g dV = ∮ f ∂g/∂n dS. Hence

- ∫∇y·∇Ω dV = ∮ y(x n_y − y n_x) dS = ∫[∂(xy)/∂y − ∂(y²)/∂x] dV = ∫x dV = V x_c,
- ∫∇y·∇φ_n dV = λ_n⟨y, φ_n⟩, ∫∇Ω·∇φ_n dV = λ_n⟨Ω, φ_n⟩, ∫|∇φ_n|² dV = λ_n⟨φ_n, φ_n⟩,
- (19) I_c = ρ∫|∇Ω|² dV = ρ∮Ω ∂Ω/∂n dS over W and the lid.

Put (12) into T = ½ρ∫|∇Φ|² dV, replace q_n by (16), and define

- (20) **m_n = ρλ_n⟨y, φ_n⟩²/⟨φ_n, φ_n⟩.**

The result is

- (21) T = ½mẏ_b² + m x_c ẏ_bψ̇ + ½I_cψ̇² + Σ m_n[δ̇_n(ẏ_b + x_nψ̇) + ½δ̇_n²].

**Potential energy.** Per unit mass, in tank coordinates, it is a(x − yψ − xψ²/2)
to second order. The liquid below the lid gives −½m a x_cψ². The wave
w = Σ q_nλ_nφ_n above the lid adds ρ∫_S(½a w² − aψ y w) dS. With (8), (16), (20):

- (22) U = −½m a x_cψ² + Σ[½m_naλ_nδ_n² − m_n aψδ_n].

**The mechanical system.** Completing the squares in (21):

- (23) T = ½m₀(ẏ_b + x₀ψ̇)² + ½I₀ψ̇² + Σ½m_n(ẏ_b + x_nψ̇ + δ̇_n)²,
- (24) **m₀ = m − Σm_n, m₀x₀ = m x_c − Σm_nx_n, I₀ = I_c − m₀x₀² − Σm_nx_n².**

This is the kinetic energy of a body (m₀, I₀) fixed at x₀ and of masses m_n at
tank coordinates (x_n, δ_n). Such a mass sits at X = x_n cos ψ − δ_n sin ψ, so its
weight and a spring k_n = m_naλ_n give exactly its part of (22). ∎

This holds for **every** rigid axisymmetric tank with its own λ_n, φ_n and Ω.

**Force and moment on the tank**, in body axes, from the free-body diagram:

- (25) F = −m₀(A + x₀ψ̈) + Σ m_naλ_nδ_n,
- (26) M = −I₀ψ̈ − m₀x₀(A + x₀ψ̈) + Σ m_na(λ_nx_n + 1)δ_n.

The last term m_naδ_n is the weight of a displaced mass: the tank carries it
axially with the lever δ_n. A particle code produces this term by itself. A code
that only adds spring forces to a rigid body must add it; D1 shows the error
that comes from leaving it out.

**Sum rule.** Parseval's identity for (9), with (20), for every such tank:

- (27) Σ m_n/λ_n = ρ⟨y, y⟩ = ρπr_s⁴/4.

It is the moment of the tilted static surface, −AρπR⁴/4 for a cylinder.

**Signs.** T is an integral of a square, so (23) cannot be negative. With ẏ_b = 1,
ψ̇ = 0, δ̇_n = −1 it is ½m₀, and it is positive because the wall moves. With
ψ̇ = 1, ẏ_b = −x₀, δ̇_n = x₀ − x_n it is ½I₀. So **m₀ > 0 and I₀ ≥ 0.** Fixing the
masses of some modes to the tank (§8) only adds to m₀, and to I₀ by the
parallel-axis theorem.

## 6. Upright cylinder with a flat bottom

**Modes.** Separate variables in (7) with k_n = ξ_n/R:

- (28) φ_n = f_n(r) cos θ cosh(k_nx)/cosh(k_nh), f_n = J₁(k_nr)/J₁(ξ_n), J₁′(ξ_n) = 0,
- (29) **λ_n = (ξ_n/R) tanh(ξ_nh/R).**

**Integrals**, with s = r/R. From (s²J₂(ξs))′ = ξs²J₁(ξs), and from
J₁′ = J₁/ξ − J₂ = 0 at ξ_n:

- (30) ∫₀¹ s²f_n ds = J₂(ξ_n)/(ξ_nJ₁(ξ_n)) = 1/ξ_n².

Multiply Bessel's equation s(sf′)′ + (ξ²s² − 1)f = 0 by 2f′. It becomes
[(sf′)² + (ξ²s² − 1)f²]′ = 2ξ²s f², so with f_n(1) = 1 and f_n′(1) = 0

- (31) ∫₀¹ s f_n² ds = (ξ_n² − 1)/(2ξ_n²).

So ⟨y, φ_n⟩ = πR³/ξ_n² and ⟨φ_n, φ_n⟩ = πR²(ξ_n² − 1)/(2ξ_n²). Their ratio is
2R/(ξ_n² − 1), and (20) gives

- (32) **m_n = 2πρR⁴λ_n/[ξ_n²(ξ_n² − 1)] = m · 2 tanh z_n/[z_n(ξ_n² − 1)],** z_n = ξ_nh/R.

**Identities of the roots.** Expansion (9) reads r = R Σ 2f_n/(ξ_n² − 1). At the
wall, and by Parseval (∫s³ds = ¼):

- (33) Σ 2/(ξ_n² − 1) = 1 and Σ 1/[ξ_n²(ξ_n² − 1)] = 1/8.

**Closed tank.** x r cos θ meets the wall condition of (11), and its axial
derivative is +r cos θ where −r cos θ is needed at both ends. The missing
−2r cos θ is expanded with (9) and carried by functions odd about mid-depth:

- (34) Ω = [x r − Σ (4R²/(ξ_n(ξ_n² − 1))) f_n(r) sinh(k_n(x − h/2))/cosh(k_nh/2)] cos θ.

On x = h the coefficient of f_n cos θ is (2R/(ξ_n² − 1))[h − (2R/ξ_n) tanh(z_n/2)].
Divide by the coefficient 2R/(ξ_n² − 1) of y, as (17) asks:

- (35) **x_n = h − (2R/ξ_n) tanh(ξ_nh/2R).**

**Inertia.** Put (34) into (19). On the wall, with t_n = tanh(z_n/2),

∫₀ʰ x sinh(k_n(x − h/2)) dx = (h/k_n) cosh(z_n/2) − (2/k_n²) sinh(z_n/2),

so the wall gives πR[Rh³/3 − 4R³h Σ1/(ξ²(ξ² − 1)) + 8R⁴ Σt_n/(ξ³(ξ² − 1))], and by
(33) the middle term is −R³h/2. The lid gives −π[hR⁴/4 − 4R⁵Σt_n/(ξ³(ξ² − 1))] and
the bottom +4πR⁵Σt_n/(ξ³(ξ² − 1)). Together

- (36) **I_c/m = h²/3 − ¾R² + 16(R³/h) Σ tanh(ξ_nh/2R)/[ξ_n³(ξ_n² − 1)].**

About the centre of the liquid, replace h²/3 by h²/12. This is SP-106 Eq. (6.32).

**Wave height at the wall** (θ = 0) per unit δ_n, from (13) and (16):

- (37) w_n = 2Rλ_n/(ξ_n² − 1).

## 7. Check: integrate the pressure

(25) and (26) must also follow from (6). With p₁ = −ρ(∂Φ/∂t − aψy) the hydrostatic
part ρa(h − x) has no lateral resultant, and

F = ∫_wall p₁ cos θ dA, M = ∫_wall x p₁ cos θ dA + ∫_bottom r cos θ p₁ dA.

The bottom term belongs in M: pressure pushes the bottom toward −x with the lever
y. Using ∫₀ʰcosh(kx)dx = sinh(kh)/k and (30) to (34):

- (38) F = −m(A + ½hψ̈) − Σm_nδ̈_n,
- (39) M = −A(½mh + ρπR⁴/4) − ψ̈ρπ[R²h³/3 − R⁴h/2 + 12R⁵Σt_n/(ξ³(ξ² − 1))]
  − Σm_nδ̈_n[h − (R/ξ_n)(cosh z_n − 2)/sinh z_n].

Now eliminate aλ_nδ_n from (25) and (26) with (18). (25) becomes (38). In (26) the
bracket λ_nx_n + 1 over λ_n is the station of the pendulum hinge,

- (40) x_n + 1/λ_n = h − (R/ξ_n)(cosh z_n − 2)/sinh z_n,

because 2tanh(z/2) − coth z = (cosh z − 2)/sinh z. The coefficient of A is
m₀x₀ + Σm_n(x_n + 1/λ_n) = ½mh + ρπR⁴/4 by (24) and (27). The coefficient of ψ̈ is
I_c + Σm_nx_n/λ_n, and Σm_nx_n/λ_n = ρπ[R⁴h/4 − 4R⁵Σt_n/(ξ³(ξ² − 1))]. The sum is
the bracket in (39). ∎ Two independent routes give the same system.

## 8. Keeping N modes

Keep modes 1 … N, and use (24) with sums over those N and the full I_c. The
masses of the other modes are then fixed to the tank. Consequences:

- Mass, first moment and I_c stay exact for every N.
- The force error is −Σ_{n>N}m_nδ̈_n, of relative order (ω/ω_{N+1})².
- The static moment −A Σ_{n>N}m_n/λ_n is lost. For N = 1 this is 1.26 % of
  −AρπR⁴/4, since 8/[ξ₁²(ξ₁² − 1)] = 0.98743.

Largest relative error of F and M over lateral and pitching motion, against the
exact solution of §15 (oracle in mpmath 1.3.0, 30 digits, 480 terms):

| h/R | ω²/ω₁² | N = 1 | N = 3 | N = 400 |
|---|---|---|---|---|
| 0.2 | 0.6 | 5.4e-3 | 3.2e-4 | 2e-10 |
| 1 | 0.6 | 6.0e-3 | 4.2e-4 | 3e-10 |
| 1 | 1.3 | 7.4e-2 | 4.6e-3 | 3e-9 |
| 4 | 0.6 | 2.4e-3 | 1.4e-4 | 3e-10 |

Between resonances F and M pass through zero, which inflates relative errors.

## 9. Pendulum, particles, and the flexible body

**Pendulum.** A pendulum of length L_n = 1/λ_n, hinged at x_n + L_n, with its bob at
x_n, has the same linear equation, force and moment. Its length does not depend
on a. (40) is the hinge in Dodge's Table 3.2.

**Wie's body with one pendulum.** Take a free body (m_o, J_o) under thrust F_t, so
a = F_t/(m_o + m), with the pivot a distance b aft of its centre of mass. Then
x₁ = −(b + L). Lateral and pitch equations with (18), (25), (26) give

ω_p² = aλ[1 + m/m_o + m b(b + L)/J_o],

which is Wie's (9.3a) with his ω_s² = aλ (9.4). His zero (9.3b) follows the same
way. For b > 0, a pivot aft of the centre of mass, the zero lies below the pole.

**Particles.** The contract wants rotary inertia from particles, not from an added
tensor. Two particles of mass m₀/2 on the axis at

- (41) x₀ ± √(I₀/m₀)

have the mass, centre and transverse inertia of the fixed mass, and no roll
inertia. No roll inertia is right for an inviscid liquid in a smooth axisymmetric
tank. The stations can lie outside the tank: they are levers of a rigid tank.

**In the flexible body** each slosh mass is a particle at the tank's station plus
x_n, with two coordinates δ along body y and z. Its stiffness is m_nλ_na and its
damping 2ζ_nm_n√(λ_na), where a is the axial specific acceleration at the tank,
what an accelerometer there reads. Two points follow from (18) and (22):

- The tank moves with the beam, so ÿ_b + x_nψ̈ is the acceleration of the beam at the
  slosh station, and ψ is the slope of the beam at the tank.
- The term −m_n aψδ_n of (22) comes out of the particle equations for the rigid
  rotation of the vehicle. For the *bending* slope Σ v_j′η_j it does not, if the
  assumed shapes are lateral only: then it is the symmetric stiffness entry
  −m_n a v_j′ between δ_n and η_j.

If a mode is held (§13), hold its coordinate; a slosh mass set to zero makes the
mass matrix singular.

## 10. Limits of the cylinder

- **Shallow, h ≪ R:** λ_n → ξ_n²h/R² (shallow-water waves), m₁/m → 2/(ξ₁² − 1) =
  0.83683, x_n → ξ_n²h³/(12R²), I_c → mR²/4. With N = 1, x₀ → 3.06 h: above the
  surface. That is no error. The fixed mass is a bookkeeping device.
- **Deep, h ≫ R:** λ_n → ξ_n/R, x_n → h − 2R/ξ_n (1.0863 R below the surface for
  n = 1), m₁ → 0.45451 mR/h, which no longer grows with h.
- **Fast motion, ω → ∞:** the surface is at zero pressure and the tank feels
  m − Σ_{all n}m_n. A closed form for it, from an expansion in cos((j − ½)πx/h) with
  κ_j = (j − ½)π/h, uses no root of J₁′:
  - (42) m_∞ = (2πρR/h) Σ_j I₁(κ_jR)/[κ_j³ I₁′(κ_jR)].

## 11. Domes: the equal-volume approximation

**This section is an approximation.** The struct says so in the field
`equal_volume_approximation`. It is false only when the liquid is an upright
cylinder: a flat bottom with the surface in the barrel, or a full tank with two
flat ends.

### 11.1 Geometry, exact

The tank is a lower dome, a barrel of length L and an upper dome. Domes are half
ellipsoids of radius R and height b. The lower height is *signed*: b > 0 bulges
outward and its apex is the origin; b = 0 is a flat bottom; b < 0 is a common
bulkhead that bulges up into this tank, and the origin is on its rim plane. b = R
is a hemisphere. An inverted dome needs |b| ≤ L. Let B = πR² and let η be the depth
in a dome over its height, measured from the apex. Then

- (43) r_s² = R²η(2 − η), volume V = B b η²(3 − η)/3,
  centre of volume at bη(8 − 3η)/[4(3 − η)] from the apex.

**Level from volume.** With v = V/(Bb), η²(3 − η) = 3v. Set u = 1 − η = 2 sin α. Then
u³ − 3u + 2 − 3v = 0 becomes sin 3α = 1 − 3v/2. That form loses all digits near an
empty dome, so write 3α = π/2 − β. Then cos β = 1 − 3v/2, hence sin(β/2) = ½√(3v),
and with χ = β/3, u = 2 sin(π/6 − χ) = cos χ − √3 sin χ:

- (44) χ = ⅔ arcsin(½√(3v)), η = 2 sin²(χ/2) + √3 sin χ, 0 ≤ v ≤ ⅔.

Every term is positive, so there is no cancellation.

| Surface in | Condition | H | First moment of volume about the origin |
|---|---|---|---|
| lower dome | b > 0, V ≤ ⅔Bb | bη | V · bη(8 − 3η)/[4(3 − η)] |
| annulus | b < 0, V < ⅓B\|b\| | (3Vb²/B)^{1/3} | V · ¾H |
| barrel | otherwise | V/B + b/3 for b ≥ 0, V/B + ⅔\|b\| for b < 0 | B[5b²/12 + (H² − b²)/2] for b ≥ 0, B[H²/2 − b²/4] for b < 0 |
| upper dome | b_u > 0, void V_t − V < ⅔Bb_u | H_t − b_uη | (moment of the full tank) − (moment of the void) |

V_t is the capacity and H_t the height of the tank; η in the last row belongs to
the void, whose centre is bη(8 − 3η)/[4(3 − η)] below the top. The upper dome alone
has volume ⅔Bb_u and its centre ⅜b_u above its rim. The centre of gravity x_c is
therefore exact in every tank.

### 11.2 The equivalent cylinder

SP-8009 (p. 3) replaces another tank by a cylinder with the radius of the free
surface and the same volume. With the surface in an upper dome that rule makes a
tall thin column, and its stations are wrong by several radii. So the module uses
r_s where the wave is and the widest wetted radius elsewhere:

- (45) r = r_s if the surface is in the lower dome, else r = R; h = V/(πr²);
- (46) λ_n = χ_n (ξ_n/r_s) tanh(ξ_nh/r_s);
- (47) m_n = 2πρr_s⁴λ_n/[ξ_n²(ξ_n² − 1)], w_n = 2r_sλ_n/(ξ_n² − 1);
- (48) x_n = H − (2r/ξ_n) tanh(ξ_nh/2r);
- (49) m₀, x₀, I₀ from (24), with the true x_c, and with I_c = m x_c² + the inertia
  of the closed cylinder (r, h) about its own centre.

For a flat bottom these are the exact results of §6. (47) keeps the exact sum
rule (27). **m₀ > 0 always:** tanh z ≤ z gives m_n ≤ m χ_n(r_s/R)²·2/(ξ_n² − 1),
χ_n(r_s/R)² ≤ 1 by (50), and then (33). **I₀ > 0** is not proved here, because x_c is
not the centre of the equivalent cylinder. It was checked on 400 000 random tanks
and fills, b/R from −1.5 to 3, L/R from 0 to 20, fills from 10⁻⁸ to 1 − 10⁻⁸, N from
1 to 8: I₀ ≥ 0.067 m₀r² in all of them.

### 11.3 Constriction by an upper dome

An upper dome covers part of the surface like a lid. In the limit r_s → 0 the
surface is a small opening in a rigid lid over deep liquid (the "ice-fishing
problem"). On the unit disc φ = λ∫φ(r′)/(2π|r − r′|)dA′. Expand the flux in the
polynomials r P_j^{(0,1)}(2r² − 1), whose Hankel transforms are J_{2j+2}(k)/k; the
matrix elements are ∫₀^∞J_{2i+2}J_{2j+2}k⁻²dk in closed form. The result is
λr_s = 2.75475, 5.89215, 9.03285, 12.17412, and arXiv 2111.10727, Table 2, has the
same first three. They are (n − ⅛)π within 0.22 %. An open surface has ξ_n. The
module interpolates in the covered share of the area:

- (50) χ_n = 1 + [(n − ⅛)π/ξ_n − 1](1 − r_s²/R²) with the surface in the upper dome,
  χ_n = 1 elsewhere.

The two end values are derived. **The interpolation between them is an estimate**,
supported by §11.4. Since 1 < (n − ⅛)π/ξ_n < 3/2, the product χ_ns² with s = r_s/R
increases on [0, 1] and ends at 1.

### 11.4 Error of the approximation

The oracle solves (7) and (11) for the true tank by the Ritz method with harmonic
polynomials in 60-digit arithmetic. It reproduces the cylinder, and for the 45°
cone the values of SP-106 Table 6.3 and SP-8009 Table I to all digits printed: λh = 1,
m₁/m = 3/4, 0.4h below the surface. Errors are model minus exact, N = 1. The error
in ω is half of that in λ.

| Tank and level | exact λ₁R | error | exact m₁/m | error | error of x₁/R | of x₀/R |
|---|---|---|---|---|---|---|
| hemisphere, H = 0.1 b | 1.0347 | −13.6 % | 0.9659 | −0.142 | +0.02 | −0.85 |
| hemisphere, H = 0.5 b | 1.2077 | −6.6 % | 0.8137 | −0.062 | +0.06 | −0.38 |
| hemisphere, H = b (half-full sphere) | 1.5602 | −0.7 % | 0.5797 | −0.006 | +0.05 | −0.07 |
| b = 0.7071 R, H = 0.5 b | 0.9355 | −10.3 % | 0.8919 | −0.101 | +0.05 | −0.70 |
| b = 0.7071 R, H = b | 1.3443 | −4.1 % | 0.7075 | −0.032 | +0.05 | −0.19 |
| b = 0.7071 R, 0.5 R above the rim | 1.7526 | −0.7 % | 0.4455 | −0.003 | +0.02 | −0.02 |
| b = 0.5 R, H = b | 1.0840 | −7.1 % | 0.8079 | −0.062 | +0.05 | −0.37 |
| b = 0.5 R, 0.5 R above the rim | 1.6966 | −1.1 % | 0.5027 | −0.006 | +0.02 | −0.03 |
| b = −0.7071 R, 0.05 R above the apex | 0.6163 | +44.1 % | 0.5154 | +0.252 | +0.03 | +0.17 |
| b = −0.7071 R, 0.25 R above the apex | 1.1457 | +14.7 % | 0.5789 | +0.089 | −0.02 | +0.14 |
| b = −R, 0.25 R above the apex | 1.2491 | +16.6 % | 0.5253 | +0.091 | −0.02 | +0.12 |
| b = −0.7071 R, 0.5 R above the apex | 1.5294 | +5.3 % | 0.5126 | +0.028 | −0.03 | +0.06 |
| b = −0.7071 R, 1 R above the apex | 1.7880 | +0.8 % | 0.3572 | +0.003 | −0.02 | +0.01 |
| upper b = 0.7071 R, L = 3R, r_s = 0.9 R | 2.2907 | −2.3 % | 0.0971 | −0.001 | +0.05 | −0.01 |
| upper b = 0.7071 R, L = 3R, r_s = 0.6 R | 4.0680 | −0.8 % | 0.0315 | +0.002 | +0.14 | −0.01 |
| sphere, r_s = 0.6 R (90 % of the height) | 3.9598 | +1.9 % | 0.0936 | +0.006 | +0.15 | −0.02 |

- **Barrel, more than R/2 above an outward dome:** near 1 %.
- **Lower dome:** the worst case has a closed form. A shallow layer in a bowl slides
  as a pendulum whose length is the radius of curvature R²/b of the apex, so
  λ₁ → b/R² and m₁ → m. The model has ξ₁²b/4R² = 0.847 b/R² there: **15.3 % low**.
- **Above an inverted dome** the error of λ₁ is 12 to 17 % at a clearance of R/4 for
  |b| from 0.5R to 1.5R, 40 to 46 % at R/20, and 55 to 59 % at R/50. That is a wrong
  frequency, so the module reports a clearance below R/4 as out of range (§13).
- **Upper dome**, tanks with L ≥ 0.2R, and the sphere: within 3.5 %. Without (50) λ₁
  would be 25 % low at r_s = 0.6R and 33 % low as r_s → 0. In a pancake-shaped tank
  (height below 0.4R) with a large upper dome the error reaches 19 %.
- **Higher modes** were compared in the half-full sphere only: λ₂ +0.9 %, λ₃ +0.4 %,
  m₂/m 0.0205 against 0.0146, x₂ 0.16R too low.
- **I₀** is up to 0.18 mR² too large in and just above outward domes, and up to
  0.09 mR² too small above inverted ones. A flat-bottomed cylinder has corners that
  push liquid when it pitches, and a sphere has none: the exact I₀ of a half-full
  sphere is 0.0006 mR², the model has 0.108 mR². Against the parallel-axis term of a
  tank tens of metres from the vehicle's centre this is small, but it is an error.

## 12. Damping

### 12.1 Viscous boundary layer

**Derivation.** Let the inviscid flow slide along the wall with amplitude U(s)
at frequency ω. The Stokes layer dissipates ½ρ√(νω/2) U² per unit area on average.
For mode n at unit amplitude, with R = 1 and z = ξh, the wall and the bottom give

∫U²dA = π[(1 + ξ²) sinh 2z/(4ξ) − (ξ² − 1)h/2]/cosh²z on the wall,
π(ξ² − 1)/(2cosh²z) on the bottom,

and twice the energy is ρ∫|∇φ|²dV = ρλ_n⟨φ_n, φ_n⟩. With ζ = power/(2ω · energy):

- (51) ζ_n = c_n β, β = ν^{1/2}R^{−3/4}a^{−1/4} (dimensionless),
- (52) c_n(q) = [2√(ξ tanh ξq)]^{−1/2} · {(ξ² + 1)/[2(ξ² − 1)] + ξ(1 − q)/sinh(2ξq)}, q = h/R.

c₁(∞) = 0.55751; SP-106 (p. 111) quotes 0.56 for Miles' theory. c₂(∞) = 0.24964.
Quadrature of the dissipation at h = 0.7R reproduces (52) to 12 digits.

**Experiment.** Mikishev and Dorozhkin, SP-106 Eq. (4.8a) (p. 109), gives the
logarithmic decrement 2πζ₁ of the fundamental mode:

- (53) c₁ = (4.98/2π){1 + (0.318/sinh 1.84q)[1 + (1 − q)/cosh 1.84q]}.

Its deep value is 0.793, which is 42 % above (52); a real layer dissipates more than
the ideal one. Stephens et al. have 5.23 in place of 4.98 (Eq. 4.10b). The module
uses (53) for n = 1 and (52) for n ≥ 2. For n ≥ 2 there is no reliable measurement
(Dodge p. 50, who infers that the second mode is damped less than the first).
Below h ≈ 0.25R, (53) falls below (52), so it is not supported there; it is kept
because less damping is the cautious choice. Draining the tank had no significant
effect on the damping (SP-106 p. 111).

**Range.** The data of SP-106 Fig. 4.6 span 4.0·10⁻⁴ ≤ β ≤ 2.1·10⁻², and the damping
did not depend on the wave height up to 0.1R (p. 110). Oxygen in a 9 m tank at 1 g has
β = 7.6·10⁻⁵, five times below that range, and ζ₁ = 6.0·10⁻⁵. This is an
**extrapolation** and the code reports it as one. At a wave height of 0.1R the
Stokes-layer Reynolds number is about 2200; no source read here shows that the
layer is still laminar.

**Domes.** Use r_s for R and h/r_s for q. Against the measurements in a cylinder with a
spherical bottom (SP-106 Fig. 4.5, p. 111, read off the graph) this is 20 % low at
H = 0.23R, right at 0.47R, 22 % high at 0.86R, and 5 % high at 1.8R.

### 12.2 Ring baffle (Miles)

A flat ring of width w at depth d below the surface covers the share
C₁ = (w/R)(2 − w/R) of the cross-section. The flow across it is vertical with the
amplitude ω z f |cos θ|, where z is the wave height at the wall and, with
T_d = tanh(ξ(h − d)/R) and T_h = tanh(ξh/R),

- (54) f = sinh(ξ(h − d)/R)/sinh(ξh/R) = e^{−ξd/R} · T_d(1 + T_h)/[T_h(1 + T_d)].

The second form neither overflows nor cancels. **Assumptions** (SP-106, p. 122):
fundamental mode; the ring does not disturb the mode; the flow at the ring does not
feel the surface or the bottom; the drag coefficient is uniform around the ring. The
drag ½ρC_DU|U| per unit area gives, averaged over time and circumference (each average
of |cos³| is 4/3π), the power P = ½ρC_DC₁πR²(ωzf)³(4/3π)². The energy is
E = ½m₁ω²(z/w₁)², with w₁ the wave height per displacement of (37). The drag
coefficient of an oscillating plate (Keulegan and Carpenter, as quoted by Miles) is

- (55) C_D = 15 K^{−1/2}, K = U_mT/D = 2πzf/(C₁R), 2 < K < 20.

Here U_m is the velocity at the wall and D = C₁R ≈ 2w. Dodge (p. 31) has the same K from
half that velocity and D = w. With ζ = P/(2ωE):

- (56) **ζ₁ = 15 (4/3π)² (8π)^{−1/2} [2ξ³/(ξ² − 1)] tanh(ξh/R) C₁^{3/2}(z/R)^{1/2}f^{5/2}.**

The factors before C₁ are 2.8150 in deep liquid. Then f = e^{−1.84d/R} and (56) is
Miles' formula 2.83 e^{−4.6d/R}C₁^{3/2}(z/R)^{1/2}, SP-106 Eq. (4.16), within 0.6 %. (56)
also holds in finite depth, where Miles' form is too high for a ring near the
bottom.

**Range reported as tested:** 2 ≤ K ≤ 20; C₁ ≤ 0.25 (O'Neill, SP-106 p. 124); and d
and h − d both at least max(w, z), which is what the third assumption needs.

**Several rings are added.** That is common practice and is not rigorously verified
(SP-8009 §4.5). A ring that fails the last condition counts as zero. The sources
differ about it: O'Neill accepts (56) for any d > 0 (SP-106 p. 124), data near the
surface lie above (56) and at the surface below it (SP-106 Fig. 4.3, Dodge p. 32), and
Dodge (p. 33) proposes a linear ramp. Zero is the cautious choice, also in view of D6.

(56) is for the fundamental mode with the surface in the barrel, so higher modes and
dome levels get no ring damping. Over a dome, d and h − d are taken in the equivalent
cylinder, whose bottom is at H − h.

The damping grows with amplitude. A linear model needs a chosen wave height, and
that is an input. Dodge (p. 33) advises at most 0.2R.

## 13. When the model is out of range

Checked in this order; the first that applies is reported.

| Report | Condition | Reason |
|---|---|---|
| `NoFreeSurface` | empty or full to round-off; m not a number | nothing can slosh |
| `BulkheadNearSurface` | inverted dome, H − \|b\| < R/4 | §11.4: λ₁ is wrong by more than about 15 % |
| `Unsettled` | a ≤ 0, or not a number | see below |
| `CapillaryInfluenced` | Bo = ρa r_s²/σ < 100 | SP-8009 §2.3: some effect near 100, essential near 10 |
| `LargeSurfaceTilt` | \|a_lateral\| > 0.25 a | below |
| `Linear` | otherwise | the model holds |

Only `Linear` returns a spring. The others return their name and no number.

**Coast and reversal.** As a → 0⁺ the spring goes to zero as a and the frequency as
√a. The slosh masses become free particles that drift through the wall, while the real
liquid leaves the bottom and wets the whole tank. For a < 0, (10) gives a growing
solution e^{√(λ|a|)t}. That is the true first moment of the liquid's fall
(Rayleigh–Taylor), and it is meaningless once the displacement is not small. After
√(2L/|a|) the liquid is at the other end. No spring describes this. Surface tension
holds a flat surface with a 90° contact angle only for −ξ₁² < Bo < 0, which in a 9 m
tank is |a| below 2·10⁻⁶ m/s² for oxygen and 5·10⁻⁶ m/s² for methane. The fields m_n, x_n,
m₀ then no longer describe where the liquid is.

**Belly flop.** Under a large lateral and a small axial acceleration the liquid lies
along the side of the tank. In a quasi-steady turn the surface tilts by
a_lateral/a, so the wave height is z/R = a_lateral/a. NESC tests found the frequency
down by more than 5 % when z reached about 0.25R (VanZwieten, slide 11); hence the limit
0.25. The caller can watch the dynamic wave height Σw_nδ_n against the same 0.25 r_s.
Waves break at z = 1/λ₁, 0.54R in deep liquid, where the surface acceleration
reaches a (SP-8009 p. 9).

**What a simulation can do** in these phases is the caller's choice, and each
choice is a stated guess: hold the displacements, or lump the liquid at an assumed
place. The module takes no such decision.

**Capillarity.** For a contact angle of 90° the surface stays flat and the pressure
jump σ∇²ζ changes (10) to ω_n² = aλ_n(1 + ξ_n²/Bo). At Bo = 100 that is +3.4 % for n = 1.
Real cryogens wet the wall and D5 applies. In a 9 m tank Bo = 100 at a = 5.7·10⁻⁵ m/s²
for oxygen and 1.5·10⁻⁴ m/s² for methane.

## 14. Numerical method

**Roots.** ξ₁ … ξ₈ are constants, computed as zeros of J₀(x) − J₁(x)/x with mpmath
1.3.0 at 40 digits. 1 ≤ N ≤ 8 is checked at compile time.

**The inertia series** S(q) = Σ tanh(ξ_nq)/[ξ_n³(ξ_n² − 1)], q = h/2r, is summed over
eight roots. The rest is

- (57) Σ_{n>8} ≈ C₈ tanh(qD₈/C₈), C₈ = Σ_{n>8}1/[ξ³(ξ² − 1)], D₈ = Σ_{n>8}1/[ξ²(ξ² − 1)].

This is exact as q → 0 and as q → ∞. tanh is concave on q > 0, so by Jensen's inequality
(57) is an upper bound. The relative error of the inertia is at most 5.0·10⁻⁶, at
h/R = 0.047. By (33), D₈ = 1/8 − Σ_{n≤8}; C₈ has no closed form. Sum from the smallest
term: (57) first, then n = 8 down to 1.

**Cancellation.** I₀ is formed from distances to x_c, never from squares of stations.
(35) loses relative accuracy as h → 0, but its absolute error stays of order
ε h. Quarter powers are taken as two square roots, which are correctly rounded on
every target.

**Order of evaluation** for the twins. Input: tank, ρ, ν, σ, liquid mass m.

1. V = m/ρ. The tank is *empty* if V ≤ ε V_t and *full* if V_t − V ≤ ε V_t, with ε the
   machine epsilon. A full tank includes any mass above capacity; the validating
   constructor of the liquid state rejects such a mass, but lets V reach V_t(1 + 2ε),
   which is the round-off of ρV_t/ρ.
2. The surface: place, H, r_s, x_c from §11.1. Empty: every output is zero. Full:
   H = H_t, r_s = 0. Annulus: r_s = R.
3. r, h from (45). J = h²/12 − ¾r² + 16(r³/h)·S(h/2r), with (57).
4. Annulus or full: all modes zero; fixed mass m at x_c with inertia mJ. In the
   annulus J is a rough value. Held slosh masses have the same rigid-body totals, so
   nothing jumps for a caller that holds them where the report is not `Linear`.
5. For n = 1 … N: λ_n (46), (50); m_n and w_n (47); x_n (48); c_n (53) or (52) at
   q = h/r_s. Accumulate Σm_n, Σm_nd_n, Σm_nd_n² with d_n = x_n − x_c.
6. m₀ = m − Σm_n, d₀ = −Σm_nd_n/m₀, x₀ = x_c + d₀, I₀ = mJ − Σm_nd_n² − m₀d₀².
7. Also stored: ν^{1/2}r_s^{−3/4}, so that β = that · a^{−1/4}; and the axial
   acceleration 100σ/(ρr_s²) at which Bo = 100.

**The spring at an instant**, only in the regime `Linear`: ω² = λ_na,
k = m_nω², ζ = c_nβ + ζ_ring, c = 2ζm_nω. As a → 0, c varies as a^{1/4}.

**Names** (one spelling in both languages; all numbers SI):

| Type | Fields |
|---|---|
| `TankGeometry` | `radius`, `lower_dome_height` (signed), `barrel_length`, `upper_dome_height` |
| `FreeSurface` | `location`, `station` H, `radius` r_s, `centroid_station` x_c |
| `LiquidState` | `density`, `kinematic_viscosity`, `surface_tension`, `mass` |
| `SloshMode` | `mass`, `station`, `frequency_squared_per_acceleration` λ_n, `wave_height_per_displacement` w_n, `viscous_damping_factor` c_n, `baffle_damping_ratio` (zero until the caller sets it) |
| `LateralSlosh<N>` | `modes[N]`, `rigid_mass`, `rigid_mass_station`, `rigid_mass_inertia`, `liquid_mass`, `surface`, `equivalent_depth` h, `viscous_group_coefficient`, `minimum_axial_acceleration`, `bulkhead_near_surface`, `equal_volume_approximation` |
| `SloshSpring` | `natural_frequency` rad/s, `damping_ratio`, `stiffness` N/m, `damping` N s/m |
| `RingBaffle` | `station`, `width` |
| `DampingEstimate` | `damping_ratio`, `within_tested_range` |

`SurfaceLocation` is `Empty`, `Annulus`, `LowerDome`, `Barrel`, `UpperDome`, `Full`.
`springs(axial, lateral)` returns the N springs or the `SloshRegime` that forbids them.
On the device, where a function cannot throw, return the regime and fill the springs
only when it is `Linear`.

| Function | Value |
|---|---|
| `TankGeometry`: `barrel_base_station()`, `barrel_top_station()`, `height()`, `capacity()` | max(b, 0); that + L; H_t; V_t = B(⅔b + L + ⅔b_u), b signed |
| `TankGeometry`: `volume_below(level)`, `free_surface(volume)` | V(H), the inverse of the table in §11.1; the surface. Outside the tank: the nearest end |
| `SloshMode`: `pendulum_length()`, `pendulum_hinge_station()` | 1/λ_n; x_n + 1/λ_n |
| `LateralSlosh`: `evaluate(tank, liquid)` | the steps above |
| `LateralSlosh`: `regime(axial, lateral)`, `springs(axial, lateral)` | §13; the spring at an instant |
| `LateralSlosh`: `viscous_damping(axial)` | c_nβ for each mode; tested only for n = 1 with β in range |
| `LateralSlosh`: `ring_baffle_damping(rings, wave_height)` | sum of (56) over the rings with d = H − station, h, and R = r_s. Surface not in the barrel: zero, untested. No ring: zero, tested |
| `LateralSlosh`: `rigid_mass_particle_stations()` | (41), lower one first; both x₀ if m₀ is zero |
| `frequency_squared_per_acceleration(root, radius, depth)` | (29) |
| `slosh_volume(root, radius, lambda)` | (32) over ρ, m³ |
| `slosh_mass_submergence(root, radius, depth)` | h − x_n of (35) |
| `wave_height_per_displacement(root, radius, lambda)` | (37) |
| `contained_liquid_inertia(radius, depth)` | J of step 3, m²: per unit mass, about the centre |
| `constriction_factor(mode, area_ratio)` | (50); `mode` counts from zero, `area_ratio` = r_s²/R² |
| `viscous_group(kinematic_viscosity, radius, axial_acceleration)` | β of (51) |
| `measured_fundamental_damping_factor(q)`, `laminar_damping_factor(root, q)` | (53); (52) |
| `vertical_flow_decay(radius, depth, submergence)` | (54) for n = 1 |
| `ring_damping(radius, depth, submergence, width, wave_height)` | (56) with its range |

A function that takes `root` holds for every ξ_n, not only for the eight tabulated. The
tests use this to sum hundreds of modes.

**Validation**, host only, in this order. Every test also rejects NaN and infinity.

| Constructor | Rejects | Error |
|---|---|---|
| `TankGeometry::new(radius, lower_dome_height, barrel_length, upper_dome_height)`, `upright_cylinder(radius, length)` | R ≤ 0 | `NonPositiveRadius` |
| | L < 0 or b_u < 0 | `NegativeLength` |
| | L + b < 0 | `InvertedDomeAboveBarrel` |
| | V_t = 0 | `NoVolume` |
| `LiquidState::with_mass(tank, density, kinematic_viscosity, surface_tension, mass)` | ρ ≤ 0 | `NonPositiveDensity` |
| | ν < 0; σ < 0 | `NegativeKinematicViscosity`; `NegativeSurfaceTension` |
| | m < 0 or m/ρ > V_t(1 + 2ε) | `MassOutsideTank` |
| `LiquidState::with_level(…, level)` | level outside [0, H_t]; then as above with m = ρV(level) | `LevelOutsideTank` |
| `RingBaffle::new(tank, station, width)` | w outside (0, R) | `BaffleWidthOutOfRange` |
| | station outside the barrel | `BaffleOutsideBarrel` |

## 15. Tests

Each follows from the numbered result.

1. ξ_n are zeros of J₁′, computed from Bessel's integral; J₁′ changes sign eight times
   on (0, 25), so no root is missing. The identities (33), and C₈, D₈.
2. Σm = m and Σmx = m x_c, for all N, levels and tanks (24).
3. **Exact force and moment.** Expand in x instead of r. With y_b = Ye^{iωt} the
   functions Z₀ = cosh κ₀x, aκ₀ tanh κ₀h = ω², and Z_j = cos κ_jx, aκ_j tan κ_jh = −ω²,
   are complete on [0, h] and meet the bottom and surface conditions. The wall condition
   fixes the coefficients: Φ = iωY cos θ Σ (S_j/N_j)G_j(r)Z_j(x), S = ∫Z, N = ∫Z²,
   G₀ = J₁(κ₀r)/[κ₀J₁′(κ₀R)], G_j = I₁(κ_jr)/[κ_jI₁′(κ_jR)]. For pitching about the
   origin take Φ = ψ̇[−xr + (h − a/ω²)r + Ψ]cos θ with ∂Ψ/∂r = 2x − h + a/ω² at the
   wall, and expand Ψ in the same way. No root of J₁′ appears. F and M from (6) must
   match (25), (26) over a sweep of ω, to the tail of the modes left out.
4. (42) against m − Σm_n. I_c against (36) from Ω = [−xr + Ψ]cos θ, where ∂Ψ/∂x = 0 at
   both ends and ∂Ψ/∂r = 2x at the wall, so Ψ is a series in cos(jπx/h).
5. The limits of §10.
6. The hinge (40). Wie's (9.3a) from (25), (26).
7. Published values: SP-106 Table 2.2, Table 6.4 and Fig. 6.14; SP-8009 Table I.
8. Level and volume are inverse; dV/dH = πr_s²; x_c against quadrature.
9. Every output is continuous at the rims, except that slosh masses appear at the apex
   of an inverted dome, where the rigid-body totals are continuous. m₀ > 0 and
   I₀ > 0 over many tanks. The sum rule (27) in domes.
10. The Ritz values of §11.4, within the stated errors, and the shallow bowl.
11. (52) against quadrature of the dissipation. (53) in a dome against SP-106 Fig. 4.5.
    (56) against quadrature of the drag power and against 2.83 of Miles.
12. Each report of §13 at its boundary, with a = 0, a < 0 and NaN.
13. `f32` against `f64`. Invalid input is rejected.

## 16. Constants

| Value | Meaning | Source |
|---|---|---|
| 1.841183781340659, 5.331442773525033, 8.536316366346286, 11.706004902592064, 14.863588633909033, 18.015527862681804, 21.16436985918879, 24.311326857210776 | ξ₁ … ξ₈ | zeros of J₁′, §14; SP-106 Table 2.2 has three decimals |
| 1.7515019827478424·10⁻⁷, 6.074162927273879·10⁻⁶ | C₈, D₈ | sums over 2000 roots plus the integral remainder, §14 |
| 4.98, 0.318, 1.84 | viscous damping | SP-106 Eq. (4.8a), p. 109 |
| 4.0·10⁻⁴, 2.1·10⁻² | tested range of β | the last and the first data point of SP-106 Fig. 4.6, p. 111: ν = 0.00929 St, R = 152.5 cm; ν = 0.836 St, R = 15.2 cm |
| 15; 2, 20 | plate drag and its range | SP-106, p. 122 |
| 0.25 | largest tested C₁ | SP-106, p. 124 |
| 100 | smallest Bond number | SP-8009 §2.3 |
| 0.25 | largest surface tilt | VanZwieten et al., slide 11. The step from wave height to tilt is ours |
| 0.25 | smallest clearance over an inverted dome, in R | our choice from §11.4: the error there equals that in a lower dome |
| (n − ⅛)π | small opening | §11.3 |

**Worked numbers** from the Python prototype (float64), written before the Rust
code. R = 4.5 m, ρ = 1141.2 kg/m³, N = 2.

| Tank | m₁, m₂ [t] | λ₁, λ₂ [1/m] | x₁, x₂ [m] | m₀ [t] | x₀ [m] | √(I₀/m₀) [m] |
|---|---|---|---|---|---|---|
| flat, h = 10 m | 148.405219, 4.468885 | 0.408923421, 1.184765061 | 5.27255397, 8.31192576 | 573.125968 | 4.90360052 | 1.796526 |
| b = b_u = 3.18 m, L = 12 m, 10 % full | 85.510165, 4.148587 | 0.247722059, 1.156344881 | 1.07773734, 1.41103014 | 28.243660 | 3.62366305 | 3.648697 |
| the same, 95 % full | 117.841342, 3.303618 | 0.498947917, 1.345822095 | 11.70761752, 14.88997964 | 998.927950 | 8.38927913 | 3.321333 |

At 1 g the fundamental of the first tank is 0.319 Hz. Liquid at its normal boiling
point, CoolProp 8.1.0: oxygen ρ = 1141.2 kg/m³, ν = 1.706·10⁻⁷ m²/s, σ = 0.01315 N/m;
methane 422.4, 2.765·10⁻⁷, 0.01292. These are examples, not defaults of the module.

## 17. Not modelled

Rotary slosh and other nonlinear waves. The drop of frequency with amplitude. The
curvature Ω²R/a that a steady turn rate Ω gives the surface. Tank elasticity.
Compartments, stringers and annular surfaces. Roll torque. Vertical slosh and dome
impact. Suction and vortex at the outlet. The change of frequency by a ring close to
the surface, up to +15 % or −10 % (Dodge pp. 33–34).
