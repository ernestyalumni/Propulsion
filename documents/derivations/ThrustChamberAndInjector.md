# Injectors, combustion-chamber sizing and wall stress from conservation laws

**Serves:** the sizing of a liquid-propellant thrust chamber from the injector
manifolds to the throat. Given thrust, chamber pressure, mixture ratio, c\*, γ
and the state of each propellant, it returns throat, flows, chamber length,
injector holes, injector-face and manifold pressures, stay time and shell
thickness, and it gives the elastic stresses and the yield margin of a cooled
wall.
**Builds on:** `SolidRocketMotorGasGenerator.md` §1 and §4 (perfect-gas
products, Γ(γ), choked and subsonic flow through a restriction). Those
functions are reused, not repeated: `CombustionProducts`, `flow_function` (Γ),
`critical_pressure_ratio`, `forward_restriction_mass_flow`,
`area_ratio_at_mach` and `static_to_stagnation_pressure_ratio`, which exist
under these names in both languages.
**Used by:** cycle (manifold pressures), cooling (contour and wall loads),
combustion stability (stiffness, stay time), flight engine (throat area).
**Modules:** Rust
`Cosmos/Rust/cosmos_propulsion/src/liquid_engine/thrust_chamber/`, C++
`Cosmos/Source/Propulsion/LiquidRocketEngine/ThrustChamber/`, golden vectors in
`Cosmos/Rust/golden/thrust_chamber_*.tsv`.

SI units, absolute pressures, angles in radians. Sutton = *Rocket Propulsion
Elements*, 9e; Humble = *Space Propulsion Analysis and Design*. Page numbers are
printed folios. Web sources [W1]–[W9] are listed in §14, all read 2026-12-25.

## 0. What each source contributes

| Source | What this model takes from it |
|---|---|
| **Sutton** | Orifice law 8-1, 8-2, 8-5 (pp. 280–282) and discharge coefficients, Table 8-2 (p. 279); jet momentum balance 8-6, 8-7 (p. 283); chamber volume 8-8, L\* 8-9, stay time 8-10 (pp. 285–287); load factors and thermal stress 8-12 (pp. 296–299); finite-contraction losses, Table 3-2 (p. 73); F = C_F A_t p_c 3-31, c\* 3-32 (pp. 62–64); sample design §8.9 (pp. 328 ff.). |
| **Humble** | Loss-coefficient form of the orifice law 5.45–5.47 (p. 232) and values of K (p. 233); injector Δp 5.20, 5.21 (p. 209); throat 5.33 (p. 218); L\* 5.35 and Table 5.6 (pp. 219–220); contraction ratio from a chosen Mach number 5.37 (p. 221); hoop stress and burst thickness 5.42–5.44 (pp. 227–229); heated constant-area duct 3.169–3.175 (pp. 124–125). |
| **Huzel & Huang** | Not on this machine. The roadmap records that §§4.1–4.5 cover the same subjects: performance, volume and shape, cooling, injector. No equation of it is used or cited. |
| **NASA reports** | Finite-area combustor [W1, W2]; injector practice and C_d against L/d [W3]; structural criteria for cooled walls [W4]; hot-wall ligament as a clamped beam with thermal bending [W5]; strength data for one copper alloy [W8]. |
| **Papers** | Inviscid swirl element [W6, W7]; thermal stress of a clamped disk [W9]. |

**Where the books disagree or are wrong.** Each entry is derived in the section
named; the numbers were recomputed. "Printed" is what the scanned text says. No
page image was at hand, so an entry may be a scanning error instead.

| Where | Printed | Correct | Section |
|---|---|---|---|
| Sutton 8-8 | cone volume A₁L_c(1 + √(A_t/A₁) + A_t/A₁) | one third of that | 3 |
| Sutton 8-12 | s = 2λEΔT/(1 − ν) | s = λEΔT/(2(1 − ν)), four times smaller | 8.2 |
| Sutton §8.9, injector design | injector areas 1.98 and 4.098 cm² | 1.39 and 2.86 cm² by Sutton's own 8-2 | 12 |
| Sutton ch. 8, problem 8 | holes of 0.0197 and 0.0214 in | 0.0618 and 0.0674 in; its angles are right | 12 |
| Sutton, text above 8-6 | "axial momentum" gives 8-6 | it takes both components | 6 |
| Humble 5.36 | V_c = A_c/L_c | V_c = A_c L_c | 3 |
| Humble 3.175 | denominator (1 + γM²) | (1 + γM²)² | 4 |
| Humble p. 126 | stagnation pressure without the exponent γ/(γ − 1) | with it; the printed numbers use it | 4 |
| Sutton Table 8-2, Humble p. 233 | sharp-edged hole: C_d = 0.61 against K = 1.7, C_d = 0.77 | both: a square-edged hole flowing full goes from 0.61 at L/d = 0 to 0.82 at L/d = 3 [W3, Fig. 15] | 5 |

For Sutton 8-8 and 8-12 two independent scans (Marker and Nougat) read the same,
so those two are probably in the book. Either way, nothing here uses the printed
form.

## 1. The system

```text
 manifold m      f                         2         t
 p_m,o  o ====> |                         |  \
                | injector face, area A_c |    \____
 p_m,f  f ====> |  cylinder, length l_cyl | cone    )  throat A_t
                |                         |    /‾‾‾‾
                |                         |  /
```

Stations: *m* propellant manifold, *f* injector face, *2* end of the cylinder
(nozzle entrance), *t* throat. Subscripts *o* and *f* on a flow mean oxidizer
and fuel. The symbols used throughout:

| Symbol | Meaning | Unit |
|---|---|---|
| F, C_F | thrust, thrust coefficient at the ambient pressure of F | N, – |
| p_c | **stagnation pressure at the nozzle entrance** | Pa |
| c\*, γ | delivered characteristic velocity, ratio of specific heats | m/s, – |
| Γ | √γ (2/(γ+1))^{(γ+1)/(2(γ−1))} | – |
| ṁ, r | total flow, mixture ratio ṁ_o/ṁ_f | kg/s, – |
| A_t, A_c, ε_c | throat area, cylinder area, A_c/A_t ≥ 1 | m², m², – |
| r_t, r_c, θ | throat and cylinder radius, cone half-angle | m, m, rad |
| ℓ_cyl, ℓ_cone, L\* | cylinder length, cone length, V_c/A_t | m |
| M | Mach number at station 2 | – |
| p_f, p_m | injector-face pressure, manifold pressure | Pa |
| Δp, s | p_m − p_f, stiffness ratio Δp/p_f | Pa, – |
| C_d, K | discharge coefficient, loss coefficient | – |
| v, β | jet velocity, jet inclination to the chamber axis | m/s, rad |

**What "chamber pressure" means.** The books write p_c or p₁ for the pressure at
the face, for the nozzle stagnation pressure and for their common value when
the chamber is wide. Here p_c is the nozzle stagnation pressure, because that is
the one for which ṁ = p_c A_t/c\* is exact, and it is the
`design_chamber_pressure` of `FlightEngine`. The face pressure p_f is a result
(§4), and the injector drop is measured from it.

## 2. Throat, flows and stay time

F = C_F p_c A_t defines C_F (Sutton 3-31), and c\* = p_c A_t/ṁ defines c\*
(Sutton 3-32, Humble 5.33). So

  A_t = F/(C_F p_c),  ṁ = p_c A_t/c\*,  ṁ_o = ṁ r/(1 + r),  ṁ_f = ṁ/(1 + r).

C_F is a required input. It belongs to the nozzle and to an ambient pressure,
and the chamber cannot supply either.

**Assumption A1:** the burnt gas is a perfect gas with constant γ, and the flow
from station 2 to the throat is isentropic. Then c\* = √(R T_c)/Γ, so the gas
enters only through **R T_c = (Γc\*)²**. No molar mass is needed. When c\* is a
delivered value, R T_c is the effective one that passes the delivered flow.

**Stay time.** Sutton 8-10 is the gas in the chamber over the flow through it,
t_s = ρ_c V_c/ṁ. **Assumption A2:** the chamber is full of burnt gas at the
stagnation density ρ_c = p_c/(R T_c). With V_c = L\*A_t and ṁ = p_c A_t/c\*,

  t_s = (p_c/(R T_c)) L\*A_t c\*/(p_c A_t) = L\*c\*/(Γc\*)² = **L\*/(Γ²c\*)**.

So L\* is a stay time in disguise, and pressure drops out. A2 neglects the fall
of static density with speed: 1 − (1 + (γ−1)M²/2)^{−1/(γ−1)} ≈ M²/2, 4.4 % at
M = 0.3. It also neglects the denser liquid near the face.

The same time is the pressure lag of the chamber. With T_c fixed,
d(ρ_cV_c)/dt = ṁ_in − pA_t/c\* and ρ_c = p/(RT_c) give
dp/dt = (ṁ_in c\*/A_t − p)/τ with τ = V_c c\*/(RT_c A_t) = L\*/(Γ²c\*) = t_s.
The test uses this: a chamber that blows down through its throat at constant
temperature must lose the factor e in t_s.

L\* itself is a required input. It stands for atomization, vaporization and
mixing, and neither book gives a value for oxygen and methane: Humble's Table
5.6 has 1.02–1.27 m for LOX/RP-1 and 0.56–0.71 m for LOX/gaseous hydrogen,
Sutton quotes 0.8–3.0 m overall and stay times of 1–40 ms.

## 3. Geometry from L\*

The volume runs from the injector face to the throat (Sutton p. 285). A
cylinder of radius r_c = r_t√ε_c meets a straight cone of half-angle θ that
ends at the throat radius r_t = √(A_t/π).

**Assumption A3:** sharp corners. Rounding the throat approach with 1.5 r_t and
the shoulder with 0.5–1.0 r_t adds 1.7–3.5 % to a chamber of L\* = 20 r_t for θ
from 25° to 45°, and moves the throat plane by 1.5 r_t tan(θ/2). (Computed by
quadrature for this note.)

With r(x) = r_c − x tan θ over ℓ_cone = (r_c − r_t)/tan θ,

  V_cone = π∫₀^ℓ r² dx = π(r_c³ − r_t³)/(3 tan θ)
      = (πℓ_cone/3)(r_c² + r_c r_t + r_t²)
      = (ℓ_cone/3)(A_c + √(A_cA_t) + A_t).

The last step divides r_c³ − r_t³ by r_c − r_t = ℓ_cone tan θ. This is Sutton
8-8 **with the factor 1/3** that the book omits. Check: r_t → r_c must give
A_cℓ_cone, and 8-8 gives three times that. Section 8.9 of the same book needs
the 1/3 as well (§12). Then

  ℓ_cyl = (L\*A_t − V_cone)/A_c.

If L\*A_t < V_cone there is no such chamber: the cone alone is too big. That is
an error, not a clamp.

**Wall area** wetted by hot gas, up to the throat. For a cone ds = dr/sin θ, so

  S = 2πr_cℓ_cyl + π(r_c² − r_t²)/sin θ,

and the injector face adds A_c. Contour, for the cooling module and for the
quadrature tests: r(x) = r_c for x ≤ ℓ_cyl, then r_c − (x − ℓ_cyl)tan θ.

## 4. The finite contraction

### 4.1 Mach number at the end of the cylinder

Continuity between station 2 and the choked throat gives the area ratio
(Sutton 3-14, Humble 5.37; `area_ratio_at_mach`)

  ε(M) = (1/M)[(2/(γ+1))(1 + (γ−1)M²/2)]^{(γ+1)/(2(γ−1))}.

The chamber needs the **subsonic** root of ε(M) = ε_c. Differentiating,

  d ln ε/dM = (M² − 1)/(M(1 + (γ−1)M²/2)) < 0 on (0, 1),

so ε falls strictly from ∞ to 1 and the root is unique. Since the bracket is at
least 1 in its M-dependent factor, ε(M) ≥ K₀/M with
K₀ = (2/(γ+1))^{(γ+1)/(2(γ−1))} = Γ/√γ. Hence M ≥ K₀/ε_c, and [K₀/ε_c, 1] always
brackets the root. Bisection uses only the monotonicity (§9).

Conditioning: near M = 1, ε − 1 ≈ (2/(γ+1))(1 − M)², so M is known only to the
square root of the rounding error there. That is harmless, as §4.3 shows.

### 4.2 Momentum from the face to station 2

**Assumption A4:** steady flow; constant area; uniform pressure p_f over the
face; no wall friction; at station 2 the propellant is burnt, mixed and
uniform. The control volume is the cylinder. Propellant i enters with flow ṁ_i,
speed v_i and inclination β_i, so its axial momentum is ṁ_i v_i cos β_i:

  p_f A_c + Σṁ_i v_i cos β_i = p₂A_c + ṁv₂.

With ρ₂v₂² = γp₂M² and I ≡ p₂ + ρ₂v₂² = p₂(1 + γM²),

  **p_f = I − (1/A_c)Σṁ_i v_i cos β_i**,  p₂ = p_c(1 + (γ−1)M²/2)^{−γ/(γ−1)}.

This is the momentum equation of NASA's finite-area combustor [W2, Eqs.
6.26–6.28]. The heat release does not appear. It fixes T_c, but p_f/p_c depends
only on M and the injected momentum, wherever along the chamber the heat is
released.

**A bound on the static pressure.** The same balance between any section of the
cylinder and station 2 reads p(x) + (1/A_c)∫ρu_x² dA = I. The integral is never
negative, not even where the gas recirculates, so **p(x) ≤ I everywhere** and I
is the pressure to size the shell for. In a gas–gas chamber p_f alone would be
too low: once the jets have mixed and slowed down, the wall sees more than p_f.

Neglected friction: the wall takes 2f(ℓ/D)·γM²p₂. With a Fanning factor
f ≈ 0.003 (an estimate for a smooth wall at high Reynolds number) and ℓ/D = 1.5
that is about 1 % of the momentum term: less than 10⁻³ of p_c for ε_c ≥ 2, but
6·10⁻³ without a contraction.

### 4.3 Injection at rest: the stagnation-pressure loss

For v_i ≪ v₂,

  **p_c/p_f = (1 + (γ−1)M²/2)^{γ/(γ−1)}/(1 + γM²)**.

- *Small M.* ln(p_c/p_f) = −γM²/2 + γ(3γ+1)M⁴/8 + O(M⁶). The loss is γM²/2.
- *Monotone.* d ln(p_c/p_f)/dM = −γM(1 − M²)/[(1 + (γ−1)M²/2)(1 + γM²)] < 0 on
  (0, 1), and zero at M = 1. The derivative is
  γM/(1 + (γ−1)M²/2) − 2γM/(1 + γM²) over a common denominator.
- *No contraction.* ε_c = 1 gives the largest loss,
  p_c/p_f = ((γ+1)/2)^{γ/(γ−1)}/(1 + γ): 19.5 % for γ = 1.2.

Because the ratio is stationary at M = 1, the poor conditioning of M near 1
enters it only squared.

If the gas already moves at M₁ at the face, the same two balances give the
Rayleigh-line ratio p₀₂/p₀₁ =
[(1+γM₁²)/(1+γM₂²)]·[(1+(γ−1)M₂²/2)/(1+(γ−1)M₁²/2)]^{γ/(γ−1)}, which tends to
the formula above as M₁ → 0. The energy balance gives T₀₂/T₀₁ = g(M₂)/g(M₁) with
g = M²(1+(γ−1)M²/2)/(1+γM²)². Humble 3.175 prints g without the square.

*How good is constant γ?* An equilibrium calculation (Cantera 3.2.0, ideal gas,
gri30 species, throat by maximum mass flux) gives p_f/p_c = 1.05168 for
CH₄/O₂ at O/F 3.6, 30 MPa and ε_c = 2. The formula with the equilibrium
isentropic exponent γ = 1.136 gives 1.05175. Over ε_c from 1.5 to 3.5 the
difference stays below 1.4·10⁻⁴.

### 4.4 Injection with momentum

The injected momentum is not always small. In the liquid–liquid case A of §11
the jets carry 17 % of ṁv₂. In the gas–gas case B they carry 80 %: with Δp/p_f
of 0.15 and 0.20 the streams leave at about 200 and 320 m/s against v₂ = 300
m/s. Then p_f/p_c = 0.980, where §4.3 would say 1.033. Neglecting it puts the
face pressure 5 % too high. The design function therefore keeps the term. It
needs no iteration:

- A **liquid** jet has v_i = C_d√(2s_i p_f/ρ_i) ∝ √p_f.
- A **gas** jet has a speed that depends on p_m/p_f = 1 + s_i, not on p_f
  (§5.2).

So with G = (1/A_c)Σ_gas ṁ_i v_i cos β_i [Pa] and
B√p_f = (1/A_c)Σ_liquid ṁ_i v_i cos β_i [B in √Pa], the balance is
p_f + B√p_f = I − G. For I − G > 0 its positive root is

  √p_f = 2(I − G)/(B + √(B² + 4(I − G))),

written so that nothing cancels. I − G ≤ 0 would mean that the injected momentum
exceeds the whole impulse at station 2. That is an error.

## 5. Orifices

### 5.1 Liquid

**Assumption O1:** constant density, no cavitation. Along a streamline from the
manifold, where the liquid is at rest, Bernoulli gives the ideal speed
√(2Δp/ρ). Inlet contraction and friction reduce the flow. The discharge
coefficient is the ratio ṁ/(ρA√(2Δp/ρ)), so

  ṁ = C_d A√(2ρΔp)  (Sutton 8-2).

**Assumption O2:** the hole runs full at its outlet, so the jet has the area of
the hole and v = ṁ/(ρA) = C_d√(2Δp/ρ) (Sutton 8-5, Humble 5.46). A thin
sharp-edged hole separates instead: its jet is narrower and faster, up to
√(2Δp/ρ). Hydraulic flip, the jump between the two states, is avoided by the
choice of L/d [W3, p. 84].

Humble writes Δp = Kρv²/2 with the same v. Comparing, **K = 1/C_d²**: his K =
1.2 (radiused) and 1.7 (sharp) are C_d = 0.913 and 0.767. Since ½ρv² of Δp
leaves with the jet and (K − 1)½ρv² is dissipated, K ≥ 1 and 0 < C_d ≤ 1. C_d is
a required input.

### 5.2 Gas

A full-flow engine injects both propellants as gas. **Assumption O3:** the gas
in the manifold is a perfect gas at rest at (p_m, T_m), the flow is adiabatic,
and C_d multiplies the isentropic flux. This is `forward_restriction_mass_flow`
with effective area C_dA. It is choked for p_f/p_m ≤ (2/(γ+1))^{γ/(γ−1)}.

*Limit.* With δ = Δp/p_m, x^{2/γ} − x^{(γ+1)/γ} at x = 1 − δ is
((γ−1)/γ)δ(1 − 3δ/(2γ) + O(δ²)), so
ṁ = C_dA√(2ρ_mΔp)(1 − 3δ/(4γ) + O(δ²)): the liquid law, then a first-order
expansibility correction.

*Inverse in closed form.* Put y = (p_m/p_f)^{(γ−1)/γ}. In the subsonic branch
the mass flux through the geometric area is g = C_dp_f√(2γ/((γ−1)RT_m))·√(y² −
y). So

  y² − y = B_g,  B_g = (γ−1)RT_m g²/(2γC_d²p_f²),  y = (1 + √(1 + 4B_g))/2,
  p_m = p_f y^{γ/(γ−1)}.

This holds while y ≤ (γ+1)/2, the choking value. Beyond it p_m = p\* with
p\* = g√(RT_m)/(C_dΓ), independent of p_f. The two agree at y = (γ+1)/2.
Which branch applies can be told without y: the hole is choked exactly when
p_f ≤ p\*(2/(γ+1))^{γ/(γ−1)}. (A subsonic hole needs p_m > p\* for the same flux
and has p_f/p_m above the critical ratio.) That test also covers p_f = 0.

*Jet velocity.* The hole runs full (O2) at p_f, below choking. Continuity and
the adiabatic energy equation c_pT + v²/2 = c_pT_m hold whatever the friction:

  g = p_fv/(R(T_m − v²/(2c_p)))
  ⇒ v = 2gRT_m/(p_f + √(p_f² + 2g²R²T_m/c_p)).

For C_d = 1 this is the isentropic exit speed; for Δp → 0 it is g/ρ. Because
g ∝ p_f at a fixed ratio p_m/p_f, v depends on the ratio and T_m only, as §4.4
needs. A choked hole leaves an under-expanded jet whose speed at p_f this does
not give, so the function refuses it.

### 5.3 Stiffness

s = Δp/p_f. It matters because the holes couple the feed to the chamber. The
**flow sensitivity** is σ_ṁ = ∂ln ṁ/∂ln p_f at a fixed manifold pressure. For a
liquid ṁ ∝ √(p_m − p_f), so

  σ_ṁ = −p_f/(2Δp) = **−1/(2s)**.

For a gas ṁ ∝ √(x^{2/γ} − x^{(γ+1)/γ}) with x = p_f/p_m. Differentiating the
logarithm and dividing by x^{(γ+1)/γ}, with y = (1 + s)^{(γ−1)/γ} as above,

  σ_ṁ = **−((γ+1)/2 − y)/(γ(y − 1))** for y < (γ+1)/2,  0 when choked.

It tends to −1/(2s) for small s (y − 1 → (γ−1)s/γ) and is smaller than a
liquid's at the same s: −1.87 against −2.5 for γ = 1.2, s = 0.2. A choked hole
does not answer to the chamber at all.

A stiff injector (large s) hardly answers. Practice: Sutton uses 15–25 % (§8.9),
Humble 0.2 unthrottled and 0.3 throttled (5.20, 5.21), 10–15 % for unlike and
15–25 % for like impinging elements, and records 5 % as a lower bound for
concentric tubes (p. 232). Humble's larger value for a throttled engine follows
from the laws. With fixed holes a liquid has Δp ∝ ṁ² while p_f ∝ ṁ, so
**s falls in proportion to the throttle**. A gas injector does not lose its
stiffness: at constant T_m both p_m and p_f scale with ṁ.

### 5.4 Number and size of the holes

The required area is A = ṁ_i/g(C_d, p_m, p_f). For a wanted diameter d₀ and h
holes per element (1 showerhead, 2 like doublet, …),

  n = ⌊A/(hπd₀²/4) + ½⌋ elements,  N = nh,  d = √(4A/(πN)).

The diameter is recomputed so that Nπd²/4 = A exactly; rounding only changes
which drill is used. For n ≥ 1, d/d₀ lies in [√(1/2), √(3/2)). n = 0 means one
element of that size is already more than twice too big. N > 10⁶ means that the
diameter is in the wrong unit: the F-1 has 714 oxidizer and 702 fuel doublets
[W3, Table I]. The bound 10⁶ is an estimate, three decades above that. Both are
errors.

## 6. Impinging jets

**Assumption J1:** two coplanar jets on opposite sides of the axis meet at a
point. The pressure around them is uniform, so their joint momentum is conserved
in both components:

  P_x = ṁ_ov_o cos β_o + ṁ_fv_f cos β_f,  P_y = ṁ_ov_o sin β_o − ṁ_fv_f sin β_f,
  tan δ = P_y/P_x  (Sutton 8-6).

δ > 0 leans the way the oxidizer jet was heading. |P|/(ṁ_o + ṁ_f) is the
mass-averaged velocity of the spray. Its kinetic power is below that of the jets
by ½(ṁ_oṁ_f/(ṁ_o + ṁ_f))|**v**_o − **v**_f|² ≥ 0, the power available to break
up and mix the liquid. (Expand both squares; the cross terms combine.)

*Axial resultant.* P_y = 0 with a given included angle Θ = β_o + β_f. Let P_o
and P_f be the momentum flows ṁ_ov_o and ṁ_fv_f. Then

  P_o sin β_o = P_f sin(Θ − β_o) = P_f(sin Θ cos β_o − cos Θ sin β_o),

and the same with the names exchanged, so

  β_o = atan2(P_f sin Θ, P_o + P_f cos Θ),
  β_f = atan2(P_o sin Θ, P_f + P_o cos Θ).

For 0 < Θ < π both lie in (0, Θ). With Θ > 90° one of them can pass 90°, which
is a jet that points back at the face: refused. [W3, p. 78] recommends 60° for
unlike elements.

## 7. Elements

### 7.1 Coaxial

A post of inner radius a carries one propellant, the annulus between the post's
outer radius b and the sleeve's radius c carries the other: areas πa² and
π(c² − b²). From an annulus area A, c = √(b² + A/π) and the gap is

  c − b = (A/π)/(c + b),

which keeps its digits when the gap is thin. The gap, not c, is the stored
dimension, for the same reason: the area is π(c − b)(2b + (c − b)). The
momentum-flux ratio is J = ρ_av_a²/(ρ_pv_p²). For liquids at the same face
pressure ρv² = 2C_d²Δp, so J = (C_d²Δp)_a/(C_d²Δp)_p does not depend on the
densities; that is a test. Sutton gives 330 m/s and below 33 m/s as typical
hydrogen and oxygen speeds (p. 280).

### 7.2 Swirl

Liquid enters a round chamber through tangential holes of total area A_in whose
axes pass the centre at the distance R_in (the swirl arm). It leaves through a
nozzle of radius r_n as a hollow film around a gas core of radius r_a.

**Assumptions S1–S3:** steady, inviscid and incompressible; uniform inlet speed
Q/A_in; no radial velocity in the cylindrical nozzle, surface tension neglected.

*Angular momentum* is conserved, so u_θr = C = QR_in/A_in everywhere: a free
vortex. The axis cannot be wetted, hence the core.
*Radial equilibrium* dp/dr = ρC²/r³ with p(r_a) = p_f gives
p = p_f + ½ρC²(1/r_a² − 1/r²).
*Bernoulli* p + ½ρ(u_x² + u_θ²) = p_f + Δp then makes u_x uniform:
u_x² + C²/r_a² = V², V = √(2Δp/ρ).

Let φ = 1 − r_a²/r_n² be the filled fraction of the nozzle, μ = Q/(πr_n²V) its
discharge coefficient and **A_g = πr_nR_in/A_in** the geometric characteristic.
Then u_x/V = μ/φ, C/(r_aV) = μA_g/√(1−φ), and Bernoulli reads

  1/μ² = 1/φ² + A_g²/(1 − φ).

One equation, two unknowns. **What closes it.** Along a nozzle of slowly varying
wall radius r_w(x), with a = π(r_w² − r_a²), continuity a·u_x = Q and
u_x²/2 + C²/(2r_a²) = V²/2 differentiate to

  (u_x² − c²) d(r_a²) = u_x² d(r_w²),  c² = C²(r_n² − r_a²)/(2r_a⁴).

c is the speed of long centrifugal waves on the film [W7, Eq. 31]. It plays the
part of the speed of sound in a nozzle. The film comes from a slow chamber
(u_x < c) and falls away freely at the outlet (u_x > c), so it is critical where
the wall is narrowest: **u_x = c in the nozzle**. **Assumption S4** is that
transition. It is the same as taking the φ that passes the most flow
(∂μ/∂φ = 0, Abramovich's principle [W6, Eqs. 9–13; W7, Eqs. 6, 7, 32]):
2/φ³ = A_g²/(1−φ)², or

  **A_g = √2(1 − φ)/φ^{3/2},  μ = √(φ³/(2 − φ))**.

A_g(φ) falls strictly from ∞ to 0 on (0, 1), so each geometry has one φ, found
by bisection on A_gφ^{3/2} < √2(1 − φ). Two exact points: A_g = 2 ⇔ φ = ½, μ =
1/(2√3); A_g = ½ ⇔ φ = 3 − √5.

*Spray angle.* Beyond the lip the film is at p_f on both sides, moves at V
everywhere, and its swirl dies as 1/r, so far away it runs along a cone. Axial
momentum is conserved from the nozzle section on, because the cylindrical wall
and the uniform outside pressure exert no axial force:

  ρQV cos α = ∫(p − p_f + ρu_x²)dA
        = ρQu_x + πρC²[(r_n² − r_a²)/(2r_a²) − ln(r_n/r_a)].

In terms of φ, using A_g above,

  **cos α = √(φ/(2−φ))·{1 + (1−φ)[φ + (1−φ)ln(1−φ)]/φ²}**.

α → 0 without swirl (φ → 1), and α → 90° as φ → 0, where the brace tends to 3/2:
φ + (1−φ)ln(1−φ) = Σ_{k≥2} φ^k/(k(k−1)). *Evaluation.* That bracket is of second
order in φ, so the rounding error ε of 1 − φ would enter as ε/φ² and ruin the
angle of a thin film. With u the rounded 1 − φ, use ln(1−φ) = ln(u)·φ/(1 − u)
(and −φ if u = 1). A `log1p` does the same. What remains is the rounding of φ
itself in the bracket, about ε/φ relative to cos α. In the angle that is less
than ε/√φ: 10⁻¹³ rad at φ = 10⁻⁶, 10⁻⁸ rad at φ = 10⁻¹⁶. At φ = 1 the product
(1−φ)ln(1−φ) is 0·∞ on a computer; its limit is 0 and α = 0. The papers use
tan α = u_θ/u_x at the mean film radius instead [W6, Eq. 14]. That is an
estimate; the momentum integral is exact within S1–S4.

With φ known, the film is u_x = V√(φ/(2−φ)), its surface swirls at
V√(1 − φ/(2−φ)) = V√(2(1−φ)/(2−φ)), the core radius is r_n√(1−φ) and the film
thickness r_n − r_a = r_nφ/(1 + √(1−φ)).

*How good is it?* [W6, Tables 1, 2] measured two elements with water. The flow
was 7 % and 16 % above the inviscid value, because friction weakens the vortex.
The full cone angles were 75° and 128°, against 94° and 145° from the formula
above at the inviscid μ. So for these two elements μ is 6 and 13 % low and the
half-angle 9° too wide. Use the element's formula for proportions, and a
measured C_d for the flow.

*Sizing.* For a chosen A_g, r_n = √(ṁ/(πμ√(2ρΔp))).

## 8. Walls

Tension is positive.

### 8.1 Hoop stress

Cut a cylinder of inner radius r and thickness t along a diameter. Per unit
length the net pressure pushes with 2rp and two walls pull with 2tσ̄, so

  σ̄ = pr/t  (Humble 5.42).

This is exact for the *mean* hoop stress at any thickness. The peak is at the
inner surface. Equilibrium d(rσ_r)/dr = σ_θ with compatibility
σ_r + σ_θ = const gives Lamé's
σ_θ(r) = p(b² + r²)/(b² − r²) for b = r + t, that is σ̄(1 + t/(2r) + O(t²/r²)).
For an allowable stress σ_a the shell thickness is t = pr/σ_a (Humble 5.44, with
the burst factor inside σ_a). The chamber shell takes p = I, the bound of §4.2,
against no pressure outside.

### 8.2 Thermal stress across a heated wall

**Conduction.** One-dimensional, steady, constant k: q = −k dT/dy, so T is
linear and the hot side is hotter by ΔT = qt/k.

**Assumption T1:** linear elasticity with constant E, α, ν. The wall cannot bend
(a closed shell, or a strip held by ribs), but it is free to expand as a whole.
Then both in-plane strains are one constant e through the thickness. Hooke's law
for equal in-plane strains is σ = E(e − αT)/(1 − ν). No net force:
∫σdy = 0 ⇒ e = αT̄. So

  σ(y) = Eα(T̄ − T(y))/(1 − ν),  surfaces: **∓EαΔT/(2(1 − ν))**,

compression on the hot side, tension on the cold side, in both in-plane
directions. [W5, Eq. 25] and [W9, Eq. 9] have the same. Sutton 8-12 is four
times this. It cannot be right for any elastic restraint: a wall held rigidly at
its cold length (e = αT_cold) sees only EαΔT/(1 − ν), half of 8-12. In a
cylinder the inner-surface value differs by the factor 1 + t/(3r) + O(t²/r²).

**Restraint of the mean expansion.** If the hot liner is bonded to a stiff cold
jacket, e = αT_j, and a uniform −Eα(T̄ − T_j)/(1 − ν) adds to it. This is usually
the largest stress of all. With E = 110 GPa, α = 17·10⁻⁶ K⁻¹, ν = 0.33 (round
numbers for a copper alloy) and T̄ − T_j = 300 K it is 840 MPa, several times
the yield strength. Real liners yield in every firing [W5, §3.6], and that sets
their life, not their burst strength. The function reports this stress; the
margin of §8.5 does not include it.

### 8.3 Pressure on a coolant-channel wall

A channel of width w is closed on the gas side by a wall of thickness t. The net
pressure Δp_w = p_coolant − p_gas bends the wall toward the gas between two
ribs. **Assumption B1:** a strip in cylindrical bending, plane sections. Take
the ribs as supports, x from the rib face. With root moment M_r and M″ = −Δp_w
(M > 0 when the gas side is in tension),

  M(x) = M_r + Δp_w(wx − x²)/2,  M(w/2) − M_r = Δp_ww²/8.

The difference is statics. The split depends on how firmly the ribs hold the
edge. For clamped edges, zero slope at both ends means ∫M dx = 0, so M_r =
−Δp_ww²/12 and M(w/2) = +Δp_ww²/24 [W5, Eq. 19]. In general write

  **M_r = −κΔp_ww²/12,  M(w/2) = (3 − 2κ)Δp_ww²/24**,  0 ≤ κ ≤ 1,

with the *rib restraint* κ = 1 clamped and κ = 0 hinged. A rib that turns like a
spring of stiffness k_θ [N m/rad per m of channel] covers all cases between. Let
u be the deflection toward the gas, D = Et³/(12(1−ν²)) and u″ = −M/D. The root
slope u′₀ gives M_r = −k_θu′₀, and symmetry gives u′(w/2) = 0, so
Du′₀ = ∫₀^{w/2} M dx = M_rw/2 + Δp_ww³/24. Eliminate u′₀:

  κ = 1/(1 + 2D/(k_θw)).

Real ribs are as thick as the wall and not rigid, and they yield to shear and to
the load of the closeout as well. Plane-strain finite elements (nine-node
elements, SciPy 1.18.1, ν = 0.33, channel height 2.5w, symmetry planes at
mid-rib and mid-channel; computed for this note, two meshes extrapolated) give
κ:

| t/w | rib/w = 0.25 | 0.5 | 1.0 | 1.5 |
|---|---|---|---|---|
| 1.00 | 0.88 | 0.78 | 0.65 | 0.61 |
| 0.70 | 0.85 | 0.72 | 0.57 | 0.53 |
| 0.50 | 0.83 | 0.70 | 0.58 | 0.56 |
| 0.35 | 0.82 | 0.71 | 0.64 | 0.63 |
| 0.25 | 0.83 | 0.75 | 0.71 | 0.71 |
| 0.15 | 0.85 | 0.82 | 0.82 | 0.82 |

(κ → 1 as t/w → 0: 0.94 at t/w = 0.05, rib/w = 1.) A second computation with
spectral elements, written separately, agrees with eight of these entries to
0.01. The usual clamped formula is thus safe at the rib, but at mid-channel it
can be low by a factor of 1.9. κ is a required input; no default is hidden.

**The hoop force is not in the strip.** The table holds the planes of symmetry
still, so that the mean hoop strain is zero. The wall then carries a uniform
hoop stress of at most ¼Δp_w for t/w ≥ 0.35, and of about Δp_w at t/w = 0.15.
A real chamber stretches. Cut it along a diameter through the middle of a
channel, with nothing outside: per unit length the hot wall and the jacket
together pull with

  N_wall + N_jacket = p_gas r_i + p_coolant h,

h the channel height. They share it in proportion to their stiffnesses Et, on
top of any thermal restraint (§8.2). A cell that is free to stretch under the
channel pressure alone (closeout as thick as the channel is wide, h = 2.5w)
already has N/t from 1.2 to 3.1Δp_w in the hot wall, more than the bending
stress at the rib for t/w ≥ 0.5, and its κ rises to between 0.73 and 1.05. The
gas term is usually the larger one. Neither is a property of the channel, so
neither is in `ChannelWall`. The caller who knows the jacket adds the uniform
stress to `hoop` and `axial` at each point before asking for `effective()`.

A section modulus t²/6 per unit length turns moments into surface stresses:

  rib root σ_r = κΔp_ww²/(2t²),  mid-channel σ_m = (3 − 2κ)Δp_ww²/(4t²).

The strip cannot contract along the channel, so bending adds an axial stress νσ.
At the rib root the shear force Δp_ww/2 gives a parabolic shear stress whose
peak, in the middle of the thickness, is τ = 3Δp_ww/(4t). √3τ exceeds σ_r for
w/t < 2.6 at κ = 1, so the middle must be looked at too. Without heat (ν = 0.33)
it has the largest effective stress for these w/t:

| p_gas/p_coolant | κ = 1 | κ = 0.8 | κ = 0.6 |
|---|---|---|---|
| 0 | 0.94–2.09 | 0.84–2.93 | 0.78–3.29 |
| 0.1 | 1.10–1.91 | 0.93–2.82 | 0.85–3.24 |
| 0.2 | never | 1.07–2.66 | 0.94–3.17 |
| 0.5 | never | never | 1.56–2.81 |

So with a realistic restraint it governs for most thick walls. For still
narrower channels the coolant pressure on the surface itself does.

### 8.4 Combined state

Let σ_T = EαΔT/(2(1−ν)). At a wetted surface the wall-normal stress is minus the
pressure there, exactly. The five points checked, with
(hoop, axial, normal, shear):

| Point | hoop | axial | normal | shear | T |
|---|---|---|---|---|---|
| rib root, gas side | −σ_r − σ_T | −νσ_r − σ_T | −p_gas | 0 | gas side |
| rib root, coolant side | +σ_r + σ_T | +νσ_r + σ_T | −p_coolant | 0 | coolant side |
| rib root, middle | 0 | 0 | −(p_gas + p_coolant)/2 | τ | mean |
| mid-channel, gas side | +σ_m − σ_T | +νσ_m − σ_T | −p_gas | 0 | gas side |
| mid-channel, coolant side | −σ_m + σ_T | −νσ_m + σ_T | −p_coolant | 0 | coolant side |

Pressure pushes the wall toward the gas, so at the rib the coolant side is
stretched, as it is by the heat. There the two add. At mid-channel they oppose.
The uniform stress of the chamber as a whole (§8.3) is not in the table.

The effective stress is von Mises' [W4, p. 72, for primary stresses]:

  σ_e = √(½[(h − a)² + (a − n)² + (n − h)²] + 3τ²).

### 8.5 Margin

Yield strength is data: points (T_j, S_j) with T_j increasing, linear in
between. Outside the table there is no value, and asking for one is an error,
because an extrapolated strength at a high wall temperature is exactly the
number that must not be made up. An example with a source is GRCop-84, HIPed and
brazed: 156.2, 146.2, 121.7, 83.3 and 31.0 MPa at 298, 473, 673, 873 and 1073 K,
the regression 148.7 + 0.077T − 1.74·10⁻⁴T² MPa of [W8, Eq. 6b] at its test
temperatures (the mean; the report's 95 % lower limit is about 19 MPa less). The
tests use it. The margin of safety is

  MS = S(T)/σ_e − 1,

and the wall's margin is the least over the five points, each with its own
temperature. It is the margin of one channel under its own pressure and heat
flux, not yet of the chamber: the hoop force of §8.3 comes on top. Load factors
are applied by the caller to the pressures: Sutton uses 1.20 for the limit load
and 1.10 more for yield (p. 297), and [W4, p. 71] puts no factor on thermal
loads but adds 28 K to the wall temperature. A negative margin from the thermal
part means the surface yields once and shakes down, a fatigue question [W4, pp.
72–74]. A negative margin at ΔT = 0 means the pressure alone yields the wall.

## 9. Numerical methods

**Bisection**, for M (§4.1) and φ (§7.2). It relies on monotonicity and a proven
bracket and on nothing else. The root finders of `cosmos_numerical` have no C++
twin, so the module brings its own, private one. The iterates are identical in
both languages:

```text
repeat at most 200 times:
  middle = (lower + upper) / 2
  if not (lower < middle and middle < upper): stop
  if is_below_root(middle): lower = middle else: upper = middle
return (lower + upper) / 2
```

It stops when no number lies between the ends, after about 60 steps in double
precision. For M the predicate is ε(M) > ε_c on [K₀/ε_c, 1]; ε_c ≤ 1 returns 1.
For φ it is A_gφ√φ < √2(1 − φ) on [0, 1].

**Everything else is in closed form**, including the inverse of the gas flow,
the jet speed and the face pressure. Each is written so that no difference of
nearly equal numbers appears in the working range, but for the bracket of cos α
(§7.2).

**Strength table:** piecewise-linear interpolation. It relies only on increasing
temperatures and never leaves the range of the data.

## 10. Interface

One name in both languages; Rust module `orifice` is C++ `Orifice.h`, and so on.
Rust returns `Err(ThrustChamberError)` where C++ throws `std::invalid_argument`
(marked **!**). "Positive" also means finite. Arguments in this order. C++ has
two more headers, `Validation.h` and `Bisection.h`; in Rust the same helpers are
private to the module.

A NaN is refused where arguments are checked and passed on where they are not.
No function takes it for "no flow", "no swirl" or "no contraction".

`orifice`
- `loss_coefficient(discharge_coefficient)` = 1/C_d²;
  `discharge_coefficient_from_loss(loss_coefficient)` = 1/√K
- `stiffness_ratio(pressure_drop, face_pressure)`
- `IncompressibleLiquid(density)` **!** positive
- `InjectedFluid`: either an `IncompressibleLiquid` or `CombustionProducts` at
  the manifold's stagnation temperature. Methods
  `mass_flux(discharge_coefficient, manifold_pressure, face_pressure)` [kg/(m²
  s)], zero without a forward pressure difference;
  `manifold_pressure(discharge_coefficient, mass_flux, face_pressure)` [Pa];
  `jet_velocity(discharge_coefficient, manifold_pressure, face_pressure)` **!**
  if a gas chokes; `flow_sensitivity(stiffness_ratio)` = σ_ṁ, §5.3
- `OrificePattern(discharge_coefficient, target_diameter, orifices_per_element)`
  **!** 0 < C_d ≤ 1, positive diameter, 1 to 10⁶ holes
- `OrificeGroup(count, diameter, discharge_coefficient)` **!** as above, count
  from 1 to 10⁶ (`MAXIMUM_ORIFICE_COUNT`); `OrificeGroup::for_area(total_area,
  pattern)` **!** §5.4; `total_area()`; `mass_flow(fluid, manifold_pressure,
  face_pressure)`; `manifold_pressure(fluid, mass_flow, face_pressure)`

`impinging_jets`
- `Jet(mass_flow, velocity, inclination)` **!** positive, positive, [0, π/2)
- `impinge(oxidizer, fuel)` → `JetResultant { axial_momentum,
  transverse_momentum, deflection, mean_velocity, kinetic_power_lost }`
- `axial_impingement_angles(oxidizer_momentum, fuel_momentum, included_angle)`
  → (β_o, β_f) **!** positive momenta, Θ in (0, π), both angles below π/2

`coaxial_element`
- `CoaxialElement(post_inner_radius, post_outer_radius, annulus_gap)` **!**
  0 < a < b, positive gap; `CoaxialElement::from_areas(post_area,
  post_wall_thickness, annulus_area)` **!** positive; `post_area()`,
  `annulus_area()`
- `momentum_flux_ratio(annulus_density, annulus_velocity, post_density,
  post_velocity)`

`swirl_element`
- functions of φ in (0, 1]: `geometric_characteristic`,
  `swirl_discharge_coefficient`, `spray_half_angle` [rad]; and
  `filling_coefficient(geometric_characteristic)`, NaN unless A_g ≥ 0
- `SwirlElement(nozzle_radius, swirl_arm, inlet_area)` **!** positive;
  `geometric_characteristic()`; `flow(liquid, pressure_drop)` → `SwirlFlow {
  mass_flow, filling_coefficient, discharge_coefficient, gas_core_radius,
  film_thickness, axial_velocity, core_swirl_velocity, spray_half_angle }`, at
  rest unless the drop is positive
- `swirl_nozzle_radius(mass_flow, liquid, pressure_drop,
  geometric_characteristic)` **!** positive

`chamber_geometry`
- `throat_area_for_thrust(thrust, thrust_coefficient, chamber_pressure)` **!**
- `stay_time(characteristic_length, characteristic_velocity,
  heat_capacity_ratio)`
- `ChamberGeometry(throat_area, contraction_ratio, convergent_half_angle,
  cylinder_length)` **!** positive, ≥ 1, (0, π/2), ≥ 0;
  `ChamberGeometry::from_characteristic_length(throat_area, contraction_ratio,
  convergent_half_angle, characteristic_length)` **!** also if L\* is too short;
  `throat_radius chamber_radius throat_area chamber_area contraction_ratio
  convergent_half_angle cylinder_length convergent_length cylinder_volume
  convergent_volume volume characteristic_length length wall_area`, all without
  arguments; `radius_at(distance_from_face)`, outside the chamber the radius of
  its nearer end

`finite_contraction`
- `subsonic_mach_at_area_ratio(area_ratio, heat_capacity_ratio)`
- `rayleigh_stagnation_pressure_ratio(mach, heat_capacity_ratio)` = p_c/p_f,
  §4.3
- `nozzle_entrance_state(chamber_pressure, characteristic_velocity,
  heat_capacity_ratio, contraction_ratio)` → `NozzleEntranceState { mach,
  pressure, velocity, impulse }`; v₂ = M√(γ/(1 + (γ−1)M²/2))·Γc\*
- `injector_face_pressure(impulse, gas_momentum_flux,
  liquid_momentum_coefficient)` = p_f from (I, G, B) **!** if I − G ≤ 0

`wall_stress`
- `mean_hoop_stress(pressure_difference, inner_radius, thickness)`;
  `inner_surface_hoop_stress(pressure_difference, inner_radius, thickness)`;
  `shell_thickness(pressure_difference, inner_radius, allowable_stress)`
- `WallMaterial(elastic_modulus, thermal_expansion_coefficient, poisson_ratio,
  thermal_conductivity)` **!** positive, ≥ 0, (−1, ½), positive;
  `temperature_drop(heat_flux, thickness)`;
  `thermal_bending_stress(temperature_drop)` = σ_T;
  `restrained_membrane_stress(mean_temperature_excess)`
- `WallStress { hoop, axial, normal, shear }`, `effective()`
- `ChannelWallLoad(coolant_pressure, gas_pressure, gas_side_temperature,
  coolant_side_temperature)` **!** all positive; `net_pressure()`
- `ChannelWall(channel_width, thickness, rib_restraint)` **!** positive,
  positive, [0, 1]; `rib_root_bending_stress(net_pressure)`,
  `mid_channel_bending_stress(net_pressure)`,
  `rib_root_shear_stress(net_pressure)`; `stress(material, load)` →
  `ChannelWallStress { rib_root_gas_side, rib_root_coolant_side,
  rib_root_middle, mid_channel_gas_side, mid_channel_coolant_side }`;
  `minimum_margin(material, load, strength)` **!** if one of the three
  temperatures is outside the table; it leaves out the hoop force of the chamber
  (§8.3)

`material_strength`
- `margin_of_safety(strength, effective_stress)`
- `TemperatureDependentStrength(points)` of `StrengthPoint { temperature,
  strength }` **!** at least two, positive, increasing; `at(temperature)` **!**
  outside; `margin(temperature, effective_stress)` **!** outside

## 11. The design function

`design_thrust_chamber(requirements)` **!** takes a `ThrustChamberRequirements {
thrust, chamber_pressure, thrust_coefficient, characteristic_velocity,
heat_capacity_ratio, mixture_ratio, characteristic_length, contraction_ratio,
convergent_half_angle, allowable_hoop_stress, oxidizer, fuel }`, the last two
`InjectorRequirement { fluid, stiffness_ratio, pattern, jet_inclination }`. All
are required and all are validated. In order:

1. A_t, ṁ, ṁ_o, ṁ_f (§2) and the geometry (§3).
2. Station 2 (§4.1, §4.2): M, p₂, v₂, I.
3. Each jet's speed at the reference face pressure p_c, that is between
   p_c(1 + s) and p_c. A liquid adds ṁv cos β/(A_c√p_c) to B; a gas adds
   ṁv cos β/A_c to G. Then p_f (§4.4).
4. Per propellant: p_m = p_f(1 + s), g, A = ṁ/g, the holes (§5.4), and the jet
   speed between p_m and p_f.
5. Refuse holes that take more room than the face: A_o + A_f ≥ A_c.
6. t_s (§2) and the shell thickness Ir_c/σ_a (§8.1).

It returns `ThrustChamberDesign { mass_flow, geometry, nozzle_entrance,
injector_face_pressure, stay_time, shell_thickness, oxidizer, fuel }`, the last
two `InjectorSide { mass_flow, manifold_pressure, pressure_drop, jet_velocity,
orifices }`, `orifices` an `OrificeGroup`. All flow enters through the face;
film coolant bled in through the wall is not covered.

*Full-flow engine:* the two "propellants" are then the two turbine exhausts,
each carrying some of the other propellant. `mixture_ratio` is the ratio of the
**streams** through the main injector, not the engine's O/F.

*Two worked cases*, solved independently by generic root finding on the balance
laws (SciPy 1.18.1) and used as references in the tests. The inputs of case B
are round numbers of the size of a full-flow engine, not the data of one.

| | A: liquid–liquid | B: gas–gas |
|---|---|---|
| F, p_c, C_F, c\* | 50 kN, 4.826 MPa, 1.90, 50000/(1.90·15.446) m/s | 2 MN, 30 MPa, 1.85, 1800 m/s |
| γ, r, ε_c, θ, L\*, σ_a | 1.24, 2.30, 4, 35.88°, 1.1 m, 200 MPa | 1.14, 2.0, 2.5, 30°, 1.0 m, 400 MPa |
| oxidizer | 1140 kg/m³, s 0.2, C_d 0.8, 2.0 mm, h 2, β 25° | 0.032 kg/mol, γ 1.33, 750 K, s 0.15, C_d 0.85, 8 mm, h 1, β 0 |
| fuel | 810 kg/m³, s 0.2, C_d 0.8, 1.5 mm, h 2, β 25° | 0.018 kg/mol, γ 1.20, 850 K, s 0.20, C_d 0.85, 8 mm, h 1, β 0 |
| A_t, ṁ | 5.452919493097·10⁻³ m², 15.446 kg/s | 3.603603603604·10⁻² m², 600.6006006006 kg/s |
| M, p₂, v₂ | 0.14916257543, 4.759971478 MPa, 185.44658008 m/s | 0.2463514104, 28.98208595 MPa, 300.7709286 m/s |
| p_f, I | 4.868875726829, 4.891295985464 MPa | 29.38984784934, 30.9872254742 MPa |
| ℓ_cone, ℓ_cyl | 0.0575960448515, 0.24140230717 m | 0.1078038055556, 0.3269645196747 m |
| S, t_s, shell | 0.1542953521789 m², 1.499473651123 ms, 2.037809349697 mm | 0.4559998106718 m², 1.370801824812 ms, 13.11856329898 mm |
| oxidizer A, v, N, d | 2.855901163887 cm², 33.06601830772 m/s, 90, 2.010043199568 mm | 130.3873197098 cm², 198.5059465942 m/s, 259, 8.00613402834 mm |
| fuel A, v, N, d | 1.473076338497 cm², 39.22760721718 m/s, 84, 1.494266441542 mm | 81.28277622942 cm², 321.808038 m/s, 162, 7.992760806465 mm |

## 12. The books' examples, as extra checks

- **Sutton §8.9**, 50 kN, LOX/RP-1. A_t = 54.53 cm² reproduces; D_t is 8.332 cm
  (printed 8.326). With D_c = 2D_t and L\* = 1.1 m the total length printed is
  29.9 cm. A cylinder alone would need V_c/A_c = 27.50 cm. A cone of length ℓ
  holds as much as 7/12 of that length of cylinder, so it adds 5ℓ/12 to the
  total. The printed length therefore implies a cone of 5.76 cm at 35.9°. With
  8-8 as printed a cone would hold 7/4 of its length and the total would come
  out *shorter* than 27.5 cm, so the book's own number contains the 1/3.
- **Sutton §8.9, injector.** The chamber's flows ṁ_f = 4.387 and ṁ_o = 10.749
  kg/s (the engine's less the gas generator's), C_d = 0.80, Δp = 0.965 MPa, and
  the densities 810 and 1140 kg/m³ that the book's tank volumes imply give 1.387
  and 2.865 cm². The printed 1.98 and 4.098 cm² are larger by 1.43. Dropping the
  2 under the root gives 1.961 and 4.051 cm², within 1.2 % of the printed
  values, so that is the likely slip. The printed hole counts (100 at 1.5 mm for
  90 % of the fuel, 130 at 2.0 mm) follow from the printed areas by §5.4 with h
  = 2.
- **Sutton §8.9, reinforcing band.** The band that holds 3 in of the 6.87 in
  chamber at 700 psi, with 50 % surge and a factor of 1.3 on 120 000 psi steel,
  has a printed section of 0.117 in². t = pr/σ_a times 3 in gives 0.1172 in².
- **Sutton problem 8.** The angles 32.3° and 27.7° reproduce (§6). The holes
  come out at 0.0674 in (oxidizer) and 0.0618 in (fuel), √10 times the printed
  pair.
- **Finite contraction.** NASA's program gives, for O₂/H₂ at ε_c = 1.58,
  p_inj/p_inf = 1.0848, p_inj/p₂ = 1.1955 and M = 0.413 [W1, Table III]. With
  its γ = 1.1449 at station 2 the formulas give 1.08476, 1.19533 and 0.41305.
  Sutton's Table 3-2 (γ = 1.2; ε_c = 3.5, 2, 1) lists thrust reductions of 1.5,
  5.0 and 19.5 %; 1 − p_c/p_f is 1.70, 5.11 and 19.47 %.
- **Humble's heated hydrogen duct** (pp. 125–127) conserves p(1 + γM²) between
  its two stations to 6·10⁻⁶ with the printed numbers.
- **NASA's ligament** [W5, Appendix A]: Δp = 547 psi, w = 0.0664 in, t = 0.035
  in, S = 9000 psi. The root moment over the yield moment St²/4 is 0.0729 (§8.3
  with κ = 1). The thermal stress for E = 17·10⁶ psi, α = 9.5·10⁻⁶ /°F, ΔT = 200
  °F, ν = 0.3 gives the report's plastic strain σ_T²/(3ES) = 0.00116.

## 13. Tests

Derived from the mathematics. The two languages were tested by different routes,
so that an error in the common derivation has two chances to show.

**Rust**, tolerance in brackets (double precision, relative):

1. *Orifice.* Δp = K½ρv² for the jet [1e-13]; flow and manifold pressure invert
   each other for liquid and gas, on both sides of choking [1e-12]; gas flow
   over liquid flow is 1 − 3δ/(4γ) with an O(δ²) remainder; the gas jet
   satisfies continuity and energy separately and is isentropic at C_d = 1
   [1e-11]; σ_ṁ of both fluids against a central difference of the flow; halving
   the flow halves a liquid's stiffness and leaves a gas's; the hole count
   preserves the area.
2. *Jets.* Vector momentum conserved; power lost equals the reduced-mass formula
   and is never negative; the inverse angles give δ = 0; exchanging the jets
   changes the sign of δ.
3. *Coaxial.* Areas and gap round-trip; J equals the ratio of C_d²Δp.
4. *Swirl.* The two exact points; round trip A_g(φ(A_g)) over seven decades; u_x
   equals the wave speed c, which the code never uses; no other core radius
   passes more flow; ∫ρu_x dA and ∫(p − p_f + ρu_x²)dA by quadrature give ṁ and
   cos α; the limits φ → 0, 1; the angle against the series down to φ = 5·10⁻²⁰.
5. *Geometry.* Volume and wall area against quadrature of r(x); L\* round trip;
   ε_c = 1 is a cylinder; too short an L\* is refused; t_s is the inventory over
   the flow, and the e-folding time of an isothermal blow-down integrated with
   RK4.
6. *Finite contraction.* ε(M(ε)) = ε; p_c/p_f against a numerical solution of
   mass, momentum, energy and state for several heat releases; against RK4
   integration of the Rayleigh-flow equations with two different heat-release
   distributions; the closed derivative, the series and the ε_c = 1 limit;
   momentum balance with injected momentum; p(x) ≤ I along the Rayleigh line.
7. *Wall.* Mean of Lamé's stress equals pr/t; finite-volume conduction plus zero
   net force gives ∓σ_T; the strip equation integrated by RK4 shooting with a
   rotational spring at the rib gives κ and both moments; no net hoop force
   and M(w/2) − M_r = Δp_ww²/8 from the stress field; no axial strain from
   bending; σ_e is unchanged by a hydrostatic pressure, equals |σ| in uniaxial
   tension and √3|τ| in shear; with clamped ribs (κ = 1) and heat and pressure
   acting together no surface point is worse than the rib root; the least margin
   where each of the five points governs in turn.
8. *Strength.* Exact at the points, linear between, refused outside, margin 0
   when σ_e = S.
9. *Design.* The holes pass exactly the flows; the throat passes their sum
   (computed by the choked-flow function with c\* and γ); momentum balances
   across the cylinder; volume is L\*A_t; both cases of §11 to 1e-10; scaling
   the thrust by λ scales A_t, ṁ and hole count by λ and leaves pressures,
   speeds and t_s; single precision agrees to 1e-4; extreme but legal
   requirements balance; every invalid input is refused, including degrees for
   radians, millimetres for metres and megapascals for pascals.

**C++**, where the route differs:

1. *Orifice.* Euler's equation dp = −ρu du integrated along the isentrope
   [1e-10]; a liquid is the gas of γ → ∞, with a remainder that falls like 1/γ;
   the flow work of a liquid is the kinetic energy of its jet plus the loss; the
   inverse is continuous where the hole chokes.
2. *Jets.* Momenta as complex numbers; an observer who moves along the axis sees
   the same loss; a straight spray is a triangle of momenta.
3. *Swirl.* In a section wider than the nozzle one flow allows two films, a slow
   and a fast one, and in the nozzle these have become one; Bernoulli's equation
   at the core, continuity and angular momentum for the finished element.
4. *Geometry.* Volume by the divergence theorem about the apex of the cone, wall
   area by Pappus.
5. *Finite contraction.* The end of the cylinder, taken as an orifice of area
   A_c against its own static pressure, passes the flow of the throat; IA_c less
   the push of the cone is the impulse of the sonic throat; the loss is the
   integral of d ln p₀ = −(γM²/2) d ln T₀ at constant I.
6. *Wall.* Lamé's stress from the equation for the displacement in finite
   differences; σ_T from the strain of least elastic energy and from the moment
   that keeps a plate flat; the strip and its ribs as the shape of least
   potential energy; σ_e from the stress tensor in rotated axes; both sides of
   the hot wall stay equally long.
7. *Design.* The finished hardware is run: from its geometry and its two
   manifold pressures the test finds the face pressure at which the throat
   passes what the holes inject, and it is the design point. Similar engines
   have the same shape. Both cases of §11 against a solution with 40 digits
   (mpmath 1.3.0).

Both languages refuse impossible input, accept the ends of the allowed ranges
and pass a NaN on.

**Golden tables**, `Cosmos/Rust/golden/thrust_chamber_<table>.tsv`, written by
the C++ and read by `golden_tests.rs`, 17 digits, inputs drawn at random and the
cases of §11:

| table | rows | what | relative tolerance |
|---|---|---|---|
| `orifice` | 128 | flux, its inverse, jet speed, σ_ṁ of both fluids, choked too | 1e-12; 5e-11 for p_f/p_m = 0.999 |
| `holes` | 60 | the holes of an area, 16 refused | 1e-13, counts exact |
| `elements` | 40 | two jets and a coaxial element | 1e-12 |
| `swirl` | 30 | a swirl element and its flow | 1e-12, α to 1e-10 rad |
| `finite_contraction` | 70 | station 2, p_c/p_f, p_f | 1e-12; 1e-11 for M, p₂, v₂ at ε_c = 1 + 10⁻⁷ |
| `geometry` | 40 | a chamber from thrust and L\* | 1e-13 |
| `strength` | 16 | between and at the points of a table | 1e-13 |
| `wall` | 60 | the five points and the least margin | 1e-13 |
| `design` | 123 | 76 designs, 47 refused ones | 1e-12, counts exact |

σ_ṁ is compared on the scale 1 + |σ_ṁ|. The tolerances are not fitted to the
differences between the languages, which are below 1e-14. They follow from an
experiment in which every call of the mathematical library was wrong by up to 2
units in the last place, as two platforms may differ: no result moved by more
than a fifth of its tolerance.

**Beyond the repository** (2026-12-26; scripts not kept here). 600 random
designs over far wider ranges than any engine agree with a 40-digit solution of
the balance laws to 4e-13, and in 1200 refused ones that solution finds no
chamber either. 350 500 calls with NaN, infinities, zeros and extreme numbers
have the same outcome in both languages, but for infinite sizes and for overflow
and underflow beyond 10^±150; so have 131 250 designs with one or two such
inputs. Of 990 versions of the Rust and 735 of the C++ with one sign, function,
constant, comparison or variable changed, the tests catch all but 18 and 27.
Those differ only at an exact tie, in a check that a later one repeats, or in
nothing.

## 14. Web sources

All accessed 2026-12-25.

- [W1] S. Gordon and B. J. McBride, *Finite Area Combustor Theoretical Rocket
  Performance*, NASA TM-100785, 1988.
  https://ntrs.nasa.gov/citations/19880011868
- [W2] S. Gordon and B. J. McBride, *Computer Program for Calculation of Complex
  Chemical Equilibrium Compositions and Applications, I. Analysis*, NASA
  RP-1311, 1994, §6.4.
  https://www.shepherd.caltech.edu/EDL/PublicResources/sdt/refs/NASA-RP-1311-1.pdf
- [W3] *Liquid Rocket Engine Injectors*, NASA SP-8089, 1976.
  https://ntrs.nasa.gov/citations/19760023196
- [W4] *Liquid Rocket Engine Fluid-Cooled Combustion Chambers*, NASA SP-8087
  (1972). https://ntrs.nasa.gov/citations/19730022965
- [W5] J. S. Porowski et al., *Development of a Simplified Procedure for Thrust
  Chamber Life Prediction*, NASA CR-165585, 1981.
  https://ntrs.nasa.gov/citations/19820013379
- [W6] B. B. Vasques, W. M. C. Dourado and M. T. de Mendonça, *Study of Swirl
  Atomizers for Liquid Propellant Rocket Engines Using an Open Source CFD Code*,
  ENCIT 2010. https://www.abcm.org.br/anais/encit/2010/PDF/ENC10-0560.pdf
- [W7] X. Chen and V. Yang, *Effect of ambient pressure on liquid swirl injector
  flow dynamics*, Physics of Fluids 26, 102104 (2014).
  https://www.yang.gatech.edu/publications/Journal/PoF%20(2014,%20Chen).pdf
- [W8] D. L. Ellis, W. S. Loewenthal and H. M. Yun, *Tensile Properties of
  GRCop-84*, NASA/TM-2012-217108. https://ntrs.nasa.gov/citations/20120008551
- [W9] D. Fabricant et al., *A Detailed Thermal Analysis of the Binospec
  Spectrograph*, quoting Roark & Young. https://arxiv.org/pdf/astro-ph/0210605

## 15. What is not modeled

- Atomization, vaporization, mixing and combustion efficiency. They enter
  through L\* and c\*, which are inputs.
- Which element and which diameter ratio mix best. [W3, Eq. 1] has a
  correlation; it is empirical and was not implemented.
- Cavitation, hydraulic flip, manifold losses and maldistribution, compressible
  liquids, real-gas effects in the gas orifices.
- Choked gas injection beyond the flow rate.
- Friction in the swirl element (§7.2 says how much it matters).
- Rounded corners (§3), tapered or annular chambers, the divergent nozzle.
- Plasticity, creep, fatigue, temperature-dependent E, α and k, two-dimensional
  temperature fields in ribs, stress concentration at the channel corners. §8
  finds where a wall leaves the elastic range, not its life.
- The share of the chamber's hoop force and of the jacket's restraint that the
  hot wall carries (§8.2, §8.3). It needs the jacket, which is not described
  here, and the margin of §8.5 leaves it out.
- Buckling of the liner or jacket under external pressure.
