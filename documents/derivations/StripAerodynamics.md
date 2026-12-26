# Aerodynamic loads along a vehicle, strip by strip

**Serves:** the air loads of a launch and entry vehicle such as Starship on Super
Heavy, from lift-off through free-molecular flow, tail first and broadside
included. A body of revolution is cut into strips. Each strip returns a force and
a moment from the velocity of its own piece of the axis, so rotation and bending
change the loads and the loads act where they arise.
**Used by:** `cosmos_flight::simulation`, which gives every strip and surface its
local velocity and turns the result into a generalized force.
**Modules:** Rust `Cosmos/Rust/cosmos_aerodynamics/`, C++
`Cosmos/Source/Aerodynamics/`.
**Frames and units:** `Cosmos/VEHICLE_LIBRARY.md`. SI throughout.

Page numbers are printed folios unless marked PDF. All web sources were read on
2026-12-25, the NIST page a day later. NTRS numbers open as
`https://ntrs.nasa.gov/citations/<number>`.

No aerodynamic table of Starship is public. What follows is geometry, theory, and
wind-tunnel data for generic bodies. Section 12 says how far it is from
measurement, and section 14 lists every number that is an estimate.

## 0. Sources, and where they disagree

| Source | Used for |
|---|---|
| Sutton & Biblarz 9e, §4.2 (pp. 104–107), ch. 20 (p. 716) | Definitions of lift and drag, (4-10), (4-11). The exhaust changes the pressure on the base. |
| Wie 2e, §4.1.3 (pp. 280–281) | Normal force through a centre of pressure, (4.11)–(4.14). |
| Humble, Henry & Larson, §2.2.3 (p. 44), §2.4 (pp. 67–68) | C_D ≈ 2.2 in orbit, (2.20). Launch drag as one curve against Mach number, Fig. 2.13. |
| Zipfel 2000, §10.2.1 (pp. 405–407) | Tabulated derivatives with damping terms, (10.65), (10.66). |
| Jorgensen, NASA TR R-474, 1977, NTRS 19770026166 | Slender-body and crossflow forces (pp. 6–10), C_dn and η (pp. 14–18, Figs. 1–6 on pp. 75–78). |
| Jorgensen, NASA TN D-6996, 1973, NTRS 19730006261 | Axial force: cone pressure (10), p. 9; base pressure, Fig. 8, p. 11; components of the axial velocity (12)–(19), p. 12. |
| Allen & Perkins, NACA TR 1048, 1951, NTRS 19930090962 | Origin of the crossflow method. |
| NACA TR 1135, 1953, NTRS 19930091059 | Rayleigh pitot formula (100). |
| Sommer & Short, NACA TN 3391, 1955, NTRS 19930084096 | Reference temperature (2), p. 17; compressible skin friction (C1)–(C6), pp. 28–29. |
| Hopkins, NASA TN D-6945, 1972, NTRS 19730001588 | Turbulent recovery factor 0.88. |
| Hart, NACA RM L52E06, 1952, NTRS 19930087048 | Base pressure through Mach 1. |
| Polhamus, NACA RM L57F25, 1957, NTRS 19930089886 | Axial force of a flat face at Mach 0.3–0.92. |
| Jernell, NASA TM X-1658, 1968, NTRS 19680026721 | Tunnel data to 180° at Mach 1.5 and 2.86. |
| Jorgensen & Nelson, NASA TM X-3128, 1974, NTRS 19750004825 | Tunnel data to 58° at Mach 0.6–2. |
| Boyle & Conine, NASA CR-150889, 1978, NTRS 19790007884 | Base pressure with engines on and off, Fig. 8-2, p. 8-8. |
| Mehta & Steva, *Base Aerodynamics Post-Flight Reconstruction for Artemis I*, 2024, NTRS 20240000053 | Base suction ends in flight; no numbers on the axes. |
| Nelson & Scott, NACA RM L58A27, 1958, NTRS 19930090053 | A jet deepens the base suction near Mach 1. |
| Jarvinen & Adams, NASA CR-124720, 1970, NTRS 19720005324 | Forebody drag left with a retrorocket, Figs. 32, 33, 53–55. |
| Blanchard, Larman & Moats, NASA TM-107698, 1993, NTRS 19930010787 | Bridging functions in Knudsen number, PDF p. 9. |
| Stallings & Lamb, NASA TP-1889, 1981, NTRS 19810021549 | Plates at Mach 1.6–4.6 and 0–60°, Fig. 14, pp. 173–185. |
| Viterna & Janetzke, NASA TM-82944, 1982, NTRS 19820025954 | Largest plate coefficient at low speed, (12). |
| Winter, NACA TM 798, 1936, NTRS 19930094619 | Short plates at low speed. |
| Pruzan et al., *Grid Fin Stabilization of the Orion Launch Abort Vehicle*, 2011, NTRS 20110013520 | Grid fins at Mach 0.5–2.5. |
| Sutton & Graves, NASA TR R-376, 1971, NTRS 19720003329 | Stagnation-point heating (41)–(43), p. 15; Table II, p. 39. |

The four books define coefficients and expand them. None says how to compute one,
and Humble (p. 68) says so outright. Where the sources conflict:

- **D1. Axial force and drag.** Wie's (4.11) and (4.12) resolve D with the *pitch*
  angle, so his "drag" acts along the body axis and is the axial force A. Sutton
  and Humble take drag along the velocity. With N normal to the axis the two
  differ by D = A cos α + N sin α. This note returns body components only.
- **D2. Flight tail first.** TR R-474 (2.12) and (2.14) give a body with a flat
  base and a pointed nose the potential force A_b sin 2α′ also for α > 90°, as if
  the blunt end were at the rear. Momentum (eq. 12) gives none, since the lee end
  closes to a point. For the ogive-cylinder of TM X-1658 the rms error in C_N
  over 90–135° and 135–180° is 0.93 and 0.25 with (12) against 1.48 and 0.93 with
  (2.12) at Mach 2.86, and 2.20 and 0.94 against 2.70 and 0.63 at Mach 1.5. Three
  of four cases favour momentum, which is used here.
- **D3. Two tunnels.** For nearly the same body at Mach 1.5 and 48–57° the C_N of
  TM X-3128, per planform area, is about 14 % above that of TM X-1658, which
  reports interference from its support. η C_dn of TR R-474 was reduced from
  TM X-3128, so only TM X-1658 is an independent check.
- **D4. Drag crisis.** Smooth cylinders broadside lose most of their drag above
  Re_n ≈ 2·10⁵ (TR R-474, p. 15 and Fig. 2). The inclined body of TM X-3128 at Mach
  0.6 does not: up to Re_n = 5.5·10⁵ it follows the subcritical curve. The crisis is
  therefore placed between 5.5·10⁵ and 10⁷, where Fig. 3 has the supercritical
  values. A vehicle of 9 m passes this range only below 17 m/s at sea level, and is
  at 5·10⁷ when it falls at 80 m/s.
- **D5. Misprints.** TM-82944 (12) prints 1.11 + 0.18 AR. At its own limit AR = 50
  that is 10, while 1.11 + 0.018 AR gives 2.0, about the value of an endless plate.
  The scan of TN D-6996 (10) reads 8/3 sin θ for 8β sin θ, which its Fig. 6
  requires. NASA TM-101600 (p. 5, NTRS 19890015753) prints the exponent ½ of the
  free-molecular shear on the exponential instead of on π; section 7 derives it.
  Its pressure agrees with (25).

## 1. Physical system and symbols

A body of revolution about x, with flat ends where its radius is not zero, plus
hinged plates and grid fins. The air is a perfect gas at rest far away, or in
uniform motion: only the relative velocity enters.

The velocity of a point of the vehicle relative to the air is (u, v, w) in body
axes. The air comes from where the vehicle goes, so a surface with outward normal
n is hit when V·n > 0.

| Symbol | Meaning | Unit |
|---|---|---|
| V; W = (0, v, w); W | velocity of the axis point; its crossflow part; ‖W‖ | m/s |
| e_ψ, e_m | W/W; e_x × e_ψ | 1 |
| W′ | ∂W/∂x, from rotation and bending | 1/s |
| x_m, L, r_m, r′ | station of the middle of a strip, length, radius there, dr/dx | m, m, m, 1 |
| τ² | 1 + r′² | 1 |
| D, ℓ, S | reference diameter, length of the body, πD²/4 | m, m, m² |
| ρ, p_∞, T, a, γ, μ, λ | density, pressure, temperature, speed of sound, heat-capacity ratio, viscosity, mean free path | SI |
| T_w | wall temperature | K |
| M, M_n, M_a | V/a, W/a, \|u\|/a | 1 |
| q, q_n, q_a | ½ρV², ½ρW², ½ρu² | Pa |
| Re_n, Re_a | ρWD/μ, ρ\|u\|ℓ/μ | 1 |
| Kn | λ/D | 1 |
| s | sine of the angle between velocity and surface | 1 |

`step(x; a, b)` is the cubic s²(3 − 2s) of s = (x − a)/(b − a) held to [0, 1]. It
is 0 below a and 1 above b, and its slope is at most 1.5/(b − a).

**A1.** The flow is quasi-steady: the load depends on the velocity of the moment.
**A2.** Every strip is loaded as if its neighbours had the same axis and velocity,
except in (12), which knows W′. **A3.** The velocity of the axis stands for the
whole circumference: r ω is small against V. **A4.** Body, flaps and fins do not
disturb one another.

For a rigid vehicle with velocity V_O of the origin and angular velocity ω,

- (1) V(x) = V_O + ω × x e_x = (u, v + ω_z x, w − ω_y x), W′ = (0, ω_z, −ω_y).

If the axis is bent, the caller resolves V in the axes of the strip and turns the
load back. Section 13 gives the size of what A1–A4 leave out.

## 2. A strip and where its force acts

A strip is a conical frustum: r(x) = r_m + r′ξ with ξ = x − x_m, |ξ| ≤ L/2. **A nose
has r′ < 0**, because x points forward. With φ around the axis,

- (2) n dA = (−r′, cos φ, sin φ) r dφ dx.

Let a pressure depend on φ only. Its force dF = −p n dA has the lateral part
G r dξ with G = −∫p e_r dφ, and the moment about the axis point x_m is

dM = (ξe_x + r e_r) × dF = −p r dφ dξ (ξ + r r′) e_x × e_r.

The term r r′ is the axial push on a sloping wall at the lever r. With
∫r dξ = r_mL and ∫(ξ + r r′) r dξ = r′[L³/12 + r_m²L + r′²L³/12],

- (3) **M = δ e_x × F_⊥, δ = r′[r_m + (1 + r′²)L²/(12 r_m)]**, so
  M_y = −δF_z and M_z = δF_y.

The lateral force acts at x_m + δ, behind the middle of a nose strip. The result
is exact for one strip of any length. Check: a cone of length ℓ and half-angle θ
as one strip (r_m = ℓ tan θ/2, r′ = −tan θ) has its force at (2/3)ℓ/cos²θ behind
the apex, the known centre of pressure of a cone in conical flow.

A strip needs L > 0, r_m > 0 and |r′|L ≤ 2r_m, the last with a slack of 8 roundings
of r_m so that a pointed end is allowed.

Axial forces that are even about the axis have no moment about it. Loads are
returned as (F, M) about the axis point x_m. About O: M_O = M + x_m e_x × F.

## 3. Hypersonic continuum: modified Newtonian flow

**A5.** The gas loses the momentum normal to the wall and slides off along it;
where it does not hit, the pressure is ambient. The level is set to be exact at
the stagnation point:

- (4) p − p_∞ = ½ρC_s (V·n)² where V·n > 0, and 0 elsewhere.

C_s is the pressure coefficient of the stagnation point. Behind a normal shock
(TR 1135, eq. 100) for M ≥ 1, and isentropic for M < 1:

- (5) C_s = (P − 1)/(½γM²), with
  P = m[(γ+1)m/(2γM² − γ + 1)]^{1/(γ−1)}, m = ½(γ+1)M², for M ≥ 1,
  P = [1 + ½(γ−1)M²]^{γ/(γ−1)} for M < 1.

The first is the usual product of two powers, written so that the base of the power
stays between ½(γ+1) and (γ+1)²/4γ and nothing overflows in single precision. Both
give the same P at M = 1. For M < 0.1 the difference P − 1 loses digits, so
there C_s = 1 + M²/4 + (2−γ)M⁴/24 + (2−γ)(3−2γ)M⁶/192, whose next term is below
10⁻¹⁰. For γ = 1.4, C_s runs from 1 over 1.2756 at M = 1 to 1.83937 at M → ∞.

**The strip.** Measure θ from e_ψ. With (2), V·n = (c + b cos θ)/τ, where

- (6) c = −u r′, b = W.

The wall is hit for |θ| < θ₀:

- (7) θ₀ = π if c ≥ b (all around), 0 if c ≤ −b (nowhere), else arccos(−c/b).

The two integrals over the lit arc, I₀ = ∫(c + b cos θ)² dθ and
I₁ = ∫(c + b cos θ)² cos θ dθ, are

- I₀ = (2c² + b²)θ₀ + 4bc sin θ₀ + b² sin θ₀ cos θ₀,
- I₁ = 2bcθ₀ + 2c² sin θ₀ + 2bc sin θ₀ cos θ₀ + 2b² sin θ₀ − ⅔b² sin³θ₀.

In partial shadow b cos θ₀ = −c removes the products, with σ = sin θ₀ = √((b−c)(b+c))/b:

- (8) **I₀ = (2c² + b²)θ₀ + 3bcσ, I₁ = 2bcθ₀ + ⅔σ(2b² + c²)**,
- (9) lit all around: **I₀ = π(2c² + b²), I₁ = 2πbc**; in the dark both are 0.

(8) and (9) join with a continuous slope. Integrating (2) and (4) over the strip,

- (10) **F_x = ½ρC_s (r′/τ²) r_mL I₀, F_⊥ = −½ρC_s (r_mL/τ²) I₁ e_ψ**, moment by (3).

Nothing is divided by V or by an angle, so (10) holds at α = 0, at 90° and at rest.
A flat end with V·n > 0 has F_x = ∓½ρu²C_sS_end, and an end in the lee none.

Checks: a sphere has C_D = C_s/2. A cylinder broadside (c = 0) has I₁ = 4b²/3, so
its drag on the diameter is ⅔C_s. A cone at α = 0 has C_A = C_s sin²θ.

## 4. Subsonic to supersonic: the lateral force

**Potential part.** Stand in a plane fixed in the air, normal to the body. The body
slides through it and shows it a circle of area S(x) = πr² that moves sideways with
W(x). The air in the plane then carries the momentum ρSW per unit length: the
apparent mass of a circle is the mass of air it displaces. The station seen by the
plane changes at the rate −u, so the force on the body, the opposite of the rate of
change of that momentum, is per unit length

- (11) f = −ρ∂(SW)/∂t + ρu ∂(SW)/∂x.

This needs a slender body and attached flow in each cross-section. The first term
is the inertia of the displaced air, 3.9 t at sea level for a body of 9 m × 50 m.
It is left out (section 13). The second integrates exactly over a strip
with W = W_m + W′ξ:

- (12) **F_⊥ = ρuκ[S₂W₂ − S₁W₁] = ρuκ[2πr_mr′L W_m + π(r_m² + ¼r′²L²)L W′].**

Over a body the ends of neighbouring strips cancel, so the sum does not depend on
the number of strips: a pointed body with base area S_b gets −ρuκS_bW_b, which is
the slope dC_N/dα = 2 on its base. The moment is taken from (3), exact for the
first term and of second order in L for the second.

κ is Ward's factor in TR R-474 (p. 7), 1 to first order in α:

- (13) κ = cos(α/2) = √(½(1 + |u|/V)).

*Axial part.* Per unit time the wake grows by the length u, with the kinetic energy
½ρS_bW² per unit length. The body supplies that power: −F·V = ½ρuS_bW². With (12)
this gives F_x = +½ρW²S_b, that is ΔC_A = −sin²α: a suction that pulls the nose
forward. The same follows from the mean over a circle of the potential pressure,
1 − 4sin²θ, which is −1. The resultant leans forward by atan(½ tan α) ≈ α/2, which
is Ward's result. (17) contains this part.

*Ends.* A blunt end that leads makes a wake section S_end at once. The jump of
(12) is

- (14) F_⊥ = −ρ|u|κS_endW at the leading end, nothing at the trailing end.

It is carried by the side wall just behind the edge and is lumped at the edge.

**Crossflow part.** Behind the body the flow separates. Allen's concept treats each
section as a piece of a long cylinder in the stream W (TR R-474, eqs. 2.2, 2.6):

- (15) **F_⊥ = −η C_dn r_mL ρW W**, moment by (3).

C_dn(M_n, Re_n) is the drag coefficient of a long cylinder and η the loss from
the ends of a short one:

- (16) C_dn = C_sub + (C_super − C_sub) step(log₁₀Re_n; log₁₀ 5.5·10⁵, 7),
  η = 1 − (1 − η₀(ℓ/D)) h(M_n).

| M_n | 0 | .2 | .3 | .4 | .5 | .6 | .7 | .8 | .87 | .9 | .95 | 1.0 | 1.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C_sub | 1.20 | 1.20 | 1.22 | 1.27 | 1.35 | 1.48 | 1.55 | 1.51 | 1.57 | 1.55 | 1.52 | 1.53 | 1.62 |

| M_n | 1.2 | 1.25 | 1.4 | 1.5 | 1.6 | 1.8 | 2.0 | 2.4 | 2.8 | 3.2 | 3.6 | 5 | 6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C_sub | 1.61 | 1.57 | 1.51 | 1.485 | 1.455 | 1.42 | 1.41 | 1.36 | 1.33 | 1.31 | 1.30 | 1.265 | 1.25 |

| M_n | 0 | .25 | .30 | .35 | .40 | .45 | .50 | .60 |
|---|---|---|---|---|---|---|---|---|
| C_super | .53 | .53 | .54 | .57 | .61 | .76 | 1.10 | 1.48, then C_sub |

| ℓ/D | 1 | 2 | 3 | 5 | 10 | 20 | 40 |
|---|---|---|---|---|---|---|---|
| η₀ | .53 | .57 | .61 | .62 | .68 | .76 | .82 |

| M_n | 0 | .4 | .5 | .6 | .7 | .8 |
|---|---|---|---|---|---|---|
| h | 1 | .90 | .76 | .58 | .32 | 0 |

Tables are linear between knots and constant beyond them; η₀ is linear in ln(ℓ/D).
C_sub is Fig. 1 of TR R-474 to M_n = 0.8 and above 1.6, and Fig. 5 between: the
peak of 2.1 that Fig. 1 has at M_n = 1 does not appear on bodies, and η is 1 there.
C_super is Fig. 3, η₀ is Fig. 4, h reproduces Fig. 6. η₀ was measured at
Re_n = 88 000, and nothing is known of it above the crisis. For M_n > 5 the values stay
near ⅔C_s = 1.23 of section 3, so the two regimes agree broadside.

## 5. Subsonic to supersonic: the axial force

Forces along x scale with the axial velocity (TN D-6996, eqs. 12–19): u, M_a, Re_a.
A strip has three parts:

- (17) **F_x = q_aC_p 2πr_mr′L + q_nP̄(M) r_mr′L − sign(u) q_aC_F 2πr_mL.**

**Windward slope** (u r′ < 0), with s = |r′|/τ and β² = max(M_a, 1.5)² − 1:

- (18) C_p = step(M_a; 0.8, 1.2) · min[4s²(2.5 + 8βs)/(1 + 16βs), C_s(M_a)].

The bracket is the pressure on a cone of the local slope (TN D-6996, eq. 10), held
to the stagnation pressure. Against exact conical flow (Taylor and Maccoll, solved
with SciPy 1.18.1 for γ = 1.4) it is off by −6 to +3 % for half-angles of 5–20° and
Mach 1.5–5, and by −16 % at 30° and Mach 1.5. Below Mach 1 a closed forebody has
almost no pressure drag; cones of 15° and 20° climb to their supersonic value
between Mach 0.9 and 1.25 (Piland & Putland, NACA RM L54A27, Fig. 6, p. 13,
NTRS 19930089303). From there to Mach 2 the pressure drag of the ogives of TM X-3128 is nearly constant,
while the formula would keep rising toward Mach 1; hence the 1.5 in β. On a blunt
tip the formula is too high: a hemisphere gets C_A = 1.09 at Mach 2, against
½C_s = 0.83 in Newtonian flow.

**Leeward slope** (u r′ > 0): the flow has separated, C_p = C_b(M_a) of (20).

**Crossflow pressure.** P̄ is the integral over the circle of the pressure
coefficient made by W, referred to q_n. Its low-speed limit is the −2π of section
4, its high-speed limit (π/2)C_s by (9). Between them it was reduced for this note
from the axial force of body N₃C₁ in TM X-3128 (Figs. 27(a), 27(c)):
P̄ = 2π[C_A − C_A(0)cos²α]/sin²α. The scatter is ±1, or ±0.16 in C_A at 90°.

| M | 0 | .6 | .9 | 1.2 | 1.5 | 2.0 | 3.0 | 5.0 |
|---|---|---|---|---|---|---|---|---|
| P̄ | −2π | −6.2 | −4.9 | −1.0 | 0.7 | 2.3 | 2.76 | 2.84 |

**Skin friction** (TN 3391, eqs. 2, C1–C6). Incompressible laws hold with the gas
taken at a reference temperature T*:

- (19) T*/T = 1 + 0.035M_a² + 0.45(T_w/T − 1),
  μ*/μ = (T*/T)^{3/2}(1 + 120/T)/(T*/T + 120/T) with T in K,
  R* = Re_a/[(T*/T)(μ*/μ)],
  C_F = (T/T*) · max[0.46/(log₁₀R*)^{2.6}, 1.328229/√R*], with the second alone
  for R* ≤ 1000, and C_F = 0 for Re_a = 0.

The first law is turbulent (Prandtl and Schlichting), the second laminar (Blasius);
the larger is taken, so the boundary layer is turbulent above R* = 1.3·10⁴. It is a
mean over the length ℓ, applied evenly. The 120 K of Sutherland's formula is for air and
is used for all gases: for CO₂ at 200 K it changes C_F by 3 %. A wall in balance
with a turbulent layer has T_w = T[1 + 0.88 · ½(γ−1)M²] (TN D-6945).

**Pressure in the lee**, on a trailing end or a leeward slope:

- (20) C_b = −min[B(M_a), 2/(γM_a²)]; the second is a perfect vacuum.

| M | ≤.9 | .93 | 1.0 | 1.05 | 1.1 | 1.25 | 1.5 | 2 | 2.5 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B | .156 | .16 | .215 | .24 | .226 | .224 | .17 | .148 | .12 | .098 | .068 | .048 | .036 | .028 | .022 |

To Mach 1.25 from Hart's body without fins, above from Fig. 8 of TN D-6996.

**Trailing end**, area S_e: F = −q_aC_bS_e along its outward normal, a suction, at all
Mach numbers.

**Leading end**, area S_e, force against its outward normal, together with (14):

- (21) F = k(M) C_s(M) q min(1, 1.15|u|/V) S_e, k = 0.75 + 0.15 step(M; 0.9, 1.5).

Pressure falls toward the edge, so the mean is below the stagnation value. 0.75 is
from RM L57F25 (Mach 0.3–0.92), 0.90 and the slope 1.15 fit the cylinder of
TM X-1658 (Fig. 3) at Mach 1.5 and 2.86. The axial force of a blunt cylinder stays
at its value for α = 0 up to 30°, unlike cos²α.

### Engines

The thrust given to this module is that of the engines on that end, with the
ambient pressure p_∞ on their exits already counted. C_T = thrust/(qS_e).

**Exhaust leaves with the stream** (trailing end). The jets entrain the air of the
base below Mach 1, and push it back up when the plumes grow and meet:

- (22) F = −q_aC_b[(1 − m)S_e + m R(M)(S_e − A_exit)] along the outward normal,
  m = min(1, C_T).

| M | .6 | .8 | .9 | .95 | 1.0 | 1.1 | 1.15 | 1.25 | 1.4 | 2.0 |
|---|---|---|---|---|---|---|---|---|---|---|
| R | 1.10 | 1.065 | 1.08 | 1.19 | 1.06 | .89 | .88 | .82 | .785 | 0 |

R is the ratio of base pressure with and without engines on the Shuttle's external
tank (CR-150889, Fig. 8-2). It ends at Mach 1.4. The zero at Mach 2 is an estimate:
in flight that base reaches ambient pressure at 14–15 km (STS-4), that of Artemis I
at 5.5 km, and both then rise above it (NTRS 20240000053, slides 12 and 13; the
pressure axes there carry no numbers). A cluster that pushes on its own base adds
thrust, which (22) does not. m switches the effect on smoothly; it is not a
measurement.

**Exhaust leaves against the stream** (leading end, supersonic retropropulsion). The
jet pushes the shock away and shields the face. (21) and the Newtonian face force
are multiplied by

| C_T | 0 | 0.5 | 1 | 2 | ≥4 |
|---|---|---|---|---|---|
| f | 1 | .40 | .23 | .08 | 0 |

from Jarvinen & Adams, one nozzle in the centre of a 60° cone, the mean over
Mach 0.6–2 with a scatter of ±0.3. Three nozzles near the rim keep more: 0.91 at
C_T = 1.05, 0.35 at 1.66 and 0 at 2.9, at Mach 2. Between these arrangements the
forebody drag at C_T ≈ 1 is known only to be between a fifth and nine tenths. A
landing burn has C_T far above 4, where all agree on nothing left. The flow over
the side wall and the fins behind the jet is not changed.

## 6. From Mach 3 to 5

- (23) F = (1 − w)F_slender + wF_Newton, w = step(M; 3, 5), for each strip and each
  leading end. The friction of (17) is added to both, and the trailing end keeps (20).

The change-over is where the two agree: broadside ⅔C_s = 1.17 against C_dn = 1.32
at Mach 3, and 1.21 against 1.27 at Mach 5. Below Mach 3 one set of laws covers
subsonic, transonic and supersonic flight, so it needs no other blend than the rise
of the wave drag, step(M_a; 0.8, 1.2), and the tables.

## 7. Free-molecular flow and the bridge to it

**A6.** Above some altitude molecules hit the wall without having met others that
left it, stay long enough to forget their direction, and leave with a Maxwellian of
the wall temperature (diffuse reflection, full accommodation).

Let S = V/√(2RT) = (V/a)√(γ/2), S_n = S·n, S_t = S − S_nn, and

- (24) χ(S) = e^{−S²} + √π S(1 + erf S).

In the frame of the wall the gas is a Maxwellian drifting with −V. Half-space
moments over the molecules that move toward the wall give the number flux
n√(RT/2π)χ(S_n), the normal momentum flux
p_∞[(S_n/√π)e^{−S_n²} + (½ + S_n²)(1 + erf S_n)], and the tangential momentum flux
p_∞χ(S_n)S_t/√π, which pulls against S_t. The same number leaves with zero mean
velocity; its normal momentum flux is ½p_∞√(T_w/T) χ(S_n). The traction, relative to
the ambient pressure, is

- (25) **t = −p_∞{P(S_n) n + (1/√π)χ(S_n)S_t}**,
  P(S) = (S/√π)e^{−S²} + (½ + S²)(1 + erf S) + ½√(T_w/T) χ(S) − 1.

**The strip.** On the wall S_n = (−S_xr′ + S_ψ cos θ)/τ and n = (−r′, cos θ)/τ in
(e_x, e_ψ). Define per unit of r dx, and for the moment per unit of r² dx,

- (26) F̂ = ∮ t τ dθ, M̂ = −∮ cos θ t_xτ dθ,

and integrate along the frustum as in section 2:

- (27) F = r_mL F̂, M = [M̂(r_m²L + r′²L³/12) + F̂_ψr′L³/12] e_m.

(26) has no closed form for r′ ≠ 0. The integrand is smooth, even and periodic in θ,
for which the trapezoidal rule converges faster than any power. It is applied on
[0, π] with **24 intervals** and doubled. At large S the integrand turns at the
shadow boundary within an angle 1/S and tends to a kink, so the error stays below
h²/12 times the jump of slope: measured, 2.3·10⁻³ of ½ρV²r_mL or less for S ≤ 35, 0.1 %
of the load.

A flat end is one element: F = t S_e. For V = 0 and T_w ≠ T each strip has an axial
force that cancels over the closed body.

Checks, with s the speed ratio. Sphere:
C_D = e^{−s²}(2s²+1)/(√πs³) + erf(s)(4s⁴+4s²−1)/(2s⁴) + (2√π/3s)√(T_w/T). Cylinder
broadside, y = s²/2: C_D = (√π/s)e^{−y}[(s²+3/2)I₀(y) + (s²+½)I₁(y)] +
(π^{3/2}/4s)√(T_w/T). The sphere at s = 6 to 10, T_w/T = 0.3 gives 2.16 to 2.08,
near the constant 2.2 that Humble uses in orbit.

**Bridge.** Between the two limits, TM-107698 fits the Shuttle's flight data with

- (28) B_N = exp[−0.2998(1.3849 − log₁₀Kn)^{1.7128}],
  B_A = exp[−0.2262(1.2042 − log₁₀Kn)^{1.8410}], and 1 where the bracket is negative,
- (29) F = (1 − B)F_continuum + B F_free molecular, with B_A for the axial force and
  B_N for the lateral force and the moment.

Both are multiplied by step(log₁₀Kn; −5, −4), which takes at most 0.2 % of the
difference and spares the quadrature in dense air. Without it, a coefficient that
grows as 1/S would enter near the ground at low speed. The Shuttle's Kn was formed
with 12.058 m, its mean chord, at 40°; here the diameter takes that place. The fit
is for one winged shape at one attitude.

## 8. Hinged plates

A flap is a flat plate of area A, chord c and span b. It turns about the line
through r_h with the unit axis h. At zero deflection the unit vector d₀ ⟂ h points
from the hinge to the free edge. For a deflection δ, right-handed about h,

- (30) d = cos δ d₀ + sin δ h × d₀, n = h × d, centroid r_h + ed.

h and d₀ are normalized. If then |h·d₀| > 10⁻³ the flap is refused; a smaller
remainder is taken out of d₀. Let V be the velocity of the centroid and s = |V·n|/V.

**Shape of the curve at low speed.** Kirchhoff's flow past a plate leaves the edges
along free streamlines of constant pressure. Let the speed there be 1, ν = dw/dz,
J = ½(ν + 1/ν). J maps the flow to a half-plane with the stagnation point at
infinity, and √w has its only pole at the undisturbed stream ν = e^{−iα}, so
w = K/(J − cos α)². On the plate ν is real; with J = 1/t, −1 < t < 1, and
R = √(1 − t²), ν = (1 − R)/t:

dz = dw/ν = 2K(1 + R)/(1 − t cos α)³ dt, 1 − ν² = 2R/(1 + R).

With ∫dt/(1 − t cos α)³ = 2/sin⁴α and ∫R dt/(1 − t cos α)³ = π/(2 sin³α) the chord is
(K/sin⁴α)(4 + π sin α) and the force ½ρ · 2πK/sin³α. So C_N = 2πs/(4 + πs). The
moment of the same integrand puts the force ¾ cos α/(4 + πs) chords ahead of the
centre. Normalized to 1 at 90°,

- (31) g(s) = (4 + π)s/(4 + πs).

**Shape at high speed.** s², from (4).

**The law.**

- (32) **C_N = min{F(M)C_s(M)[(1 − w)g(s) + ws²], C_s + 2/(γM²)}**,
  1 − w = (1 + κ_pB²)^{−1/2}, B² = M⁴/(1 + M²), κ_p = 0.67404.

κ_p is not fitted. At large M the slope at s = 0 must be the 4/M of linear theory:
C_s(1 − w)(4 + π)/4 = 4/M gives κ_p = [(4 + π)1.839371/16]². That is C_s of air; in
CO₂, γ = 1.29, the slope comes out 2 % above 4/M. B² falls as M⁴ below Mach
1, so the subsonic law is g(s). The bound is stagnation pressure on one side and
vacuum on the other. F sets the level at 90°:

| M | 0 | 1.0 | 1.6 | 2.16 | 2.86 | 3.5 | 4.6 | 8 |
|---|---|---|---|---|---|---|---|---|
| F | 1.14 | 1.14 | 1.32 | 1.16 | 1.09 | 1.08 | 1.035 | 1 |

At low speed from TM-82944 for an aspect ratio of 1 to 2; from Mach 1.6 to 4.6 a fit
to TP-1889. Between Mach 0 and 1.6 there are no data for large angles: estimate. At
Mach 1.6 and above FC_s is within 3 % of the bound: the lee side is nearly empty.

- (33) F = −½ρV²A C_N sign(V·n) n, acting at
  r_p = r_h + ed + ¾/(4 + πs) · [c(V·d)d + b(V·h)h]/V.

At rest there is no force, and r_p is the centroid. The offset moves the force toward
the edge that leads. It is Kirchhoff's result, and within 0.025 chords of the plates
of TP-1889 with aspect ratio 1 at 5° to 60°, whose centre of pressure hardly depends
on Mach number.

In free-molecular flow both sides count. Adding (25) for n and −n, with
E = erf S_n:

- (34) F = −p_∞A{[2S_ne^{−S_n²}/√π + 2(½ + S_n²)E + √(πT_w/T)S_n]n
  + [2e^{−S_n²}/√π + 2S_nE]S_t},

at the centroid. The bridge (29) takes B_N for the part along n and B_A for the rest.

- (35) Hinge moment, right-handed about h: H = h·[(r_p − r_h) × F] = (distance of the
  point of action from the hinge line along d) · (F·n).

because h·(d × n) = 1 and a force in the plane of the plate has no moment about a
line in that plane. It is the moment of the air on the flap; the actuator holds −H.

## 9. Grid fins

A lattice of thin walls turns the flow through each cell. Let A be the frontal area
of the fin, e_s its span axis, normal to e_x in the sense of section 8, and δ its
deflection about e_s. The
axis of the cells and the direction across them are

- (36) g = cos δ e_x + sin δ e_s × e_x, k = e_s × g.

With V_g = V·g and V_k = V·k,

- (37) **F = −½ρA|V_g|[C_Nα V_k k + C_A(M) V_g g]**, at the position of the fin.

For small angles this is a normal force of slope C_Nα and an axial force C_A; for
large ones V_kV_g saturates at 45° and vanishes when the cells are closed to the
flow. From Pruzan et al., referred to 0.9 · width · height of one fin (p. 4: 3030 in²
for each of four fins, and a reference area of 30 800 in²; 30 800/12 120 = 2.541):

- C_Nα = 2.4 per rad: fins 2 and 4 of Fig. 23, ±0.060 at ±14.7° and Mach 0.9, times
  30 800/3030. Fig. 12 shows no change from Mach 0.5 to 2.5.
- C_A from the unswept fins of Fig. 18:

| M | .5 | .7 | .9 | 1.1 | 1.3 | 1.6 | 1.8 | 2.0 | 2.5 |
|---|---|---|---|---|---|---|---|---|---|
| C_A | .353 | .43 | .61 | .74 | .546 | .546 | .475 | .437 | .406 |

These are the fins of another vehicle, tested to 15°. Super Heavy's have other cells.
The bound on the choked range near Mach 1 is only that of the test. The hinge moment
of a grid fin is small, since its chord is short (Pruzan, p. 2), and is not returned.
The fin has no free-molecular branch.

## 10. Heating of the stagnation point

Sutton and Graves (TR R-376, eq. 41) correlate boundary-layer solutions for
2.3–116 MJ/kg and 0.001–100 atm:

- (38) q̇ = K√(p_s/r_n)(h_s − h_w), with K in kg/(s m^{3/2} atm^{1/2}):
  air 0.1113, CO₂ 0.1210, N₂ 0.1112 (Table II). In SI K is divided by √101325.

Here p_s = p_∞ + qC_s, r_n is the radius of curvature of a *spherical* nose, and for
constant c_p = γR/(γ − 1)

- (39) h_s − h_w = ½V² + c_p(T − T_w).

The mean and largest errors against the solutions are 3.3 % and 9.8 % for air, 3.4 %
and 8.4 % for CO₂. A fully catalytic wall in equilibrium is assumed; radiation of the
shock layer is not included. h_w grows faster than c_pT_w, which for a wall of 1700 K
at 7.5 km/s is an error below 1 %.

**Wall temperature.** A wall that stores and conducts nothing radiates what it gets:

- (40) εσT_w⁴ + aT_w = b, a = K√(p_s/r_n)c_p, b = K√(p_s/r_n)(½V² + c_pT),
  σ = 2π⁵k⁴/(15h³c²) = 5.670374419·10⁻⁸ W/(m² K⁴) (NIST CODATA, exact).

The left side f increases and is convex. At T₀ = min[b/a, (b/εσ)^{1/4}] each term is
at most b, one of them is b, so f(T₀) ≥ b and f(T₀/2) < b: the root lies in
(T₀/2, T₀]. **Newton's method from the right of the root of a convex increasing
function decreases monotonically to it.** From within a factor of 2 it is at
rounding error in 6 steps; the iteration stops when it no longer decreases, or after
12. Sunlight and the radiation of the planet are left out.

## 11. The same body as triangles

Independent of all closed forms: a surface of flat triangles with corners p₁, p₂, p₃,
counter-clockwise seen from outside. With the area vector A = ½(p₂−p₁) × (p₃−p₁),

- (41) F = −½ρC_s(V·A)²A/|A|² if V·A > 0, else 0; M = (p₁+p₂+p₃)/3 × F.

The moment is exact, since the pressure is uniform on a triangle. The load of the
surface is the sum: a loop over one function without shared state, ready for a GPU.
Triangles do not shade each other, which is right for a convex body.

A profile (x_i, r_i), i = 0…n, turned about x with N sides gives 2N triangles for
each segment, N where one radius is zero, and N for each flat end. A plate is a
parallelogram cut into 2n_1n_2 triangles, once for each side. The polygon is inscribed,
so its error is of order 1/N².

## 12. Distance from measurement

Model minus data, all from the closed forms above with the Reynolds number of the
test. C_N in percent of the largest C_N of the series.

| Body | Mach | α | mean | rms | worst |
|---|---|---|---|---|---|
| TM X-3128, ogive 5d + cylinder 7d | 0.6 | 20–57° | −2 % | 5 % | 11 % |
| | 0.9 | | −2 % | 8 % | 15 % |
| | 1.2 | | −2 % | 3 % | 6 % |
| | 1.5 | | −2 % | 3 % | 5 % |
| | 2.0 | | −1 % | 2 % | 3 % |
| TM X-1658, ogive 5d + cylinder 6d | 1.5 | 5–90° | +8 % | 13 % | 24 % |
| | 1.5 | 95–170° | +5 % | 12 % | 22 % |
| | 2.86 | 10–90° | +4 % | 5 % | 9 % |
| | 2.86 | 95–170° | +4 % | 5 % | 8 % |

The first body gave TR R-474 its coefficients for M_n between 0.4 and 1.6 (D3). The
second is independent. Its largest error, at Mach 1.5 near 90°, is of the size of the
disagreement between the tunnels.

- Axial force of the first body from 0 to 57°: rms 0.03–0.06 in C_A.
- Axial force at α = 0 without the base (TM X-3128, Figs. 20–22, grit ring around an
  ogive of 3 d, so that the boundary layer is turbulent as in the model): 0.120, 0.123
  and 0.245 at Mach 0.6, 0.9 and 1.2, the model 0.110, 0.127 and 0.242. Without grit
  (Figs. 3–7) ogives of 2.5 to 5 d have 0.02 to 0.08 less than the model.
- Centre of pressure of the first body: within 0.9 d at Mach 0.6; at Mach 2 within
  0.15 d above 20°, 0.5 d at 10° and 1 d at 6°. The model is too far aft at small
  angles, where the flow has not yet separated along the whole body as (15) assumes.
- Flat-faced cylinder of 6 d (TM X-1658, Fig. 3): C_A within 0.13 up to 50° and
  within 0.2 to 90° at both Mach numbers. C_N at 90°: 10.1 against 10.0 (Mach 2.86),
  11.3 against 10.3 (Mach 1.5). At Mach 1.5 and 20–30° it is 1.1 low (2.6 and 4.7
  measured): the lift that a blunt face induces on the wall behind it is missing.
- Plates of TP-1889: rms 0.025–0.044 in C_N for aspect ratio 1, 0.04–0.07 for 2,
  0.08–0.12 for 0.5.
- Short plates at low speed (TM 798) reach up to 1.8 times (31) between 15° and 40°,
  from the vortices of their side edges.
- **A vehicle that falls broadside at low speed is where the model is least
  certain.** At Re_n = 10⁷ the cylinders in Fig. 2 of TR R-474 lie between 0.50 and
  0.76, and the table has 0.53. η₀ takes off another 38 % for ℓ/D = 5, without any
  measurement above the crisis. Together ηC_dn is 0.33 in the model and may be
  anything from there to 0.76, before the roughness of a heat shield is counted.

## 13. What is left out, and its size

- Side force from asymmetric vortices of a slender nose: at low speed and α > 25° up
  to 40 % of C_N, with a sign that is not predictable (TR R-474, pp. 53 and 57).
- Lift that a nose or a blunt face induces on the cylinder behind it: 1.1 in C_N for
  the flat face of section 12.
- Inertia of the displaced air, ρS ∂W/∂t: at sea level 3.9 t for a body of 9 m × 50 m.
- Variation of the velocity around the circumference, of relative size rω/V.
- Pressure of the crossflow on a flat end: of order ±½q_nS_e axially. The moment of
  the uneven pressure on a blunt face at an angle of attack.
- Flow around flaps and fins from the body, and shadow of one on the other. In
  Newtonian flow a flap in the lee of the body would carry nothing.
- Roughness of heat-shield tiles, which raises the supercritical C_dn.
- Roll moment: a body of revolution has none from pressure, and skin friction in roll
  is neglected.
- Centre of pressure of plates above Mach 4.6: (33) keeps the shift of the data,
  Newtonian theory has none. The two differ by 0.06 c at 60°.
- Side walls and fins behind a retro plume. An end in free-molecular flow does not
  know its engines. High-temperature chemistry, except in (38). Interaction of two
  stages.

## 14. Numbers without a firm source

Each is marked as an estimate where the code defines it.

| Number | Why |
|---|---|
| R = 0 at Mach 2 and above, (22) | The Shuttle report ends at Mach 1.4; flight reports show the crossing but no scale. |
| m = min(1, C_T), (22) | A smooth switch. |
| f(C_T) on a flat base, (21) | Measured on 60° cones; scatter ±0.3. |
| F(M) between Mach 0 and 1.6, (32) | No data above 25° there. |
| C_Nα and C_A of grid fins beyond 15°, Mach 0.5–2.5, and for other cells, (37) | One tested design. |
| P̄(M), (17) | Reduced here from one body; scatter ±1. |
| D in Kn, (28) | The source used the mean chord of a winged body. |
| η₀ and C_super together, (16) | Never measured together; section 12. |
| Mach 3 to 5, (23), and 0.8 to 1.2, (18) | Chosen where the laws meet, and from the drag rise of cones. |
| 5.5·10⁵ to 10⁷, (16) | The ends come from two bodies; the path between them is a choice. |
| Air data for B, C_dn, F, P̄ and R in CO₂ | No data in CO₂. |

All tables are fields of one coefficient set, so that better data can replace them.

## 15. Numerical method, summarized

- Closed forms (8)–(10) and (12) are exact for a frustum with uniform velocity. The
  error of the strip sum comes only from the shape of the body and the change of W
  within a strip, both of order L².
- (12) telescopes: the potential lift of a body is independent of the cutting.
- No law divides by V, W or sin α without a guard. All branches meet, so the load is a
  continuous function of velocity and state. Its slope is bounded. It jumps at the
  knots of the tables, where a min or max changes sides, and at u = 0, where windward
  and leeward ends change places.
- Guards: V = 0 returns zero in the continuum; W = 0 leaves e_ψ arbitrary because its
  coefficient is zero; Re_a = 0 gives C_F = 0; thrust = 0 means C_T = 0 even if q = 0.
- A velocity, density, speed of sound or mean free path that is not a number gives a
  load that is not a number. A guard that returned zero would hide an error made
  elsewhere, so none is written as `x > 0` alone.
- erf x = (2/√π)e^{−x²}Σ_{n≥0} 2ⁿx^{2n+1}/(2n+1)!!, whose terms are all positive, for
  |x| < 3; 1 − erf by its continued fraction for 3 ≤ |x| < 6; ±1 beyond. C++ may call
  `std::erf`.
- The device evaluates strips without allocation: tables have a fixed capacity.

## 16. Tests that follow

1. (8)–(10) against (41) for slopes −3 … 3 and angles 0–180°, all three shadow cases,
   with the error falling as 1/N².
2. Sphere C_s/2, cone C_s sin²θ and its centre of pressure, cylinder ⅔C_s.
3. (5): 1.839371 for M → ∞, 1 for M → 0, both forms equal at M = 1.
4. Lift slope 2 on the base, for any number of strips; no lift for a body that closes.
5. Turning the crossflow about x turns the force; changing its sign changes the sign
   of the lateral force and leaves the axial one.
6. Second-order convergence with the number of strips, for a body that rotates.
7. A body turning about its centre of mass in axial flight has a moment against the
   rotation, equal to −ρuω_y[(x_b − x_c)²S_b + ∫S(x − x_c)dx] for a slender one.
8. (25)–(27): sphere and cylinder against their closed forms; a plate against (34);
   S → ∞ against Newtonian flow with C_s = 2 plus the diffuse part.
9. Loads along Mach 0–30, Kn 10⁻⁷–10³ and α have no jump: the two sides of every
   number at which a formula changes agree, and halving the step of a sweep halves
   the largest difference.
10. Plates: slope 4/M at large M, g at small, (33) against the integrals of section 8;
    hinge moment equal to the moment of the force; both faces give the same size.
11. Tunnel data of section 12 with the errors given there.
12. (38) with p_s = ρV², h_s = ½V²: 1.748·10⁻⁴√(ρ/r_n)V³. (40): balance to rounding.
13. The same in single precision, and with thin air, zero density and rest.
14. Without engines or wind the air takes energy from the vehicle: F·V < 0 for a body
    of any profile, at any angle and in every regime.

The C++ twin was written from this note before its author read the Rust code. It is
tested by other routes to the same results:

15. (5) from conservation of mass, momentum and energy across the shock and an
    integral of the isentropic relation; (8)–(10) from ∂I₀/∂b = ∂I₁/∂c, homogeneity
    of degree 2, and an integral of −p n dA and r × dF over the wall.
16. (18) against an integration of the equation of Taylor and Maccoll, (19) against
    one of the equation of Blasius.
17. (27) by test particles drawn from a drifting Maxwellian; (34) as the sum of (25)
    over two sides.
18. The mirror x → −x turns every load into its image. A vehicle k times as large in
    air k times as thin has k times the force and k² times the moment.
19. A rectangular plate has the same load when it is hinged on the edge next to the
    first, which exchanges c and b in (33).
20. The lateral force of a body in potential flow is the momentum of its wake,
    whatever the shape of its nose: (12) with (14).

Both languages are compared on golden vectors, relative to the size of each load.

## 17. Names in the code

| Name | What it computes |
|---|---|
| `AerodynamicStrip`, `EndFace`, `LocalFlow`, `AerodynamicLoad` | section 2; `pressure_arm` is δ of (3) |
| `rigid_body_flow` | (1) |
| `stagnation_pressure_coefficient`, `vacuum_pressure_coefficient` | C_s of (5); 2/(γM²) |
| `circumference_integrals`, `newtonian_strip_force` | (8), (9) as I₀ and I₁/b; (10) |
| `ward_factor`, `potential_strip_force`, `leading_end_force`, `crossflow_strip_force` | (13), (12), (14), (15) |
| `AerodynamicCoefficients` | the tables; `crossflow_drag` and `end_factor` are (16) |
| `windward_slope_pressure_coefficient`, `skin_friction_coefficient`, `leading_face_pressure_coefficient` | (18), (19), (21) per q |
| `EngineExhaust` | thrust and exit area of the engines on one end |
| `MolecularStream`: `traction`, `strip_load`, `plate_traction` | (25), (27), (34) |
| `bridging_weights` | (28) with its switch |
| `FlapSurface`, `plate_normal_force_coefficient` | (30), (33); (32) |
| `GridFin` | (36), (37) |
| `BodyAerodynamics`: `strip_load`, `end_face_load`, `flap_load`, `grid_fin_force` | (23) and (29) over the laws above |
| `StagnationPoint`: `heat_flux`, `equilibrium_wall_temperature` | (38), (40) |
| `newtonian_triangle_load`, `newtonian_surface_load` | (41) |

A strip returns its load about the axis at its station, an end about its centre, a
flap about its hinge position, a grid fin at its position.
