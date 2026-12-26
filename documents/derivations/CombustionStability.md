# Chamber acoustics and combustion instability, from the wave equation and the delay equation

**Serves:** the question whether a liquid-propellant thrust chamber burns
smoothly. It gives the acoustic modes of the chamber, the growth rate of each
mode under a combustion response with a time lag, the damping by the nozzle and
by absorbers, and the stability of the slow coupling between the injectors, the
feed lines and the chamber pressure (chug).
**Builds on:** `ThrustChamberAndInjector.md` (stay time §2, geometry §3, Mach
number at the nozzle entrance §4, injector stiffness and flow sensitivity §5.3),
`ChemicalEquilibrium.md` (speed of sound, density, γ of the gas),
`NumericalFoundations.md` (Brent's root finder §5), and the classical
Runge–Kutta step of `cosmos_numerical`.
**Does not cover:** pogo and wave motion in feed lines, which belong to
`PropellantFeedSystem.md`.
**Modules:** Rust
`Cosmos/Rust/cosmos_propulsion/src/liquid_engine/combustion_stability/`, C++
`Cosmos/Source/Propulsion/LiquidRocketEngine/CombustionStability/`, golden
vectors in `Cosmos/Rust/golden/combustion_stability_*.tsv`.

SI units, absolute pressures, angles in radians, time dependence e^{st} with
s = growth rate + i·(angular frequency). Sutton = *Rocket Propulsion Elements*,
9e. Page numbers are printed folios; those within Sutton's §9.3 are inferred from
the positions of its figures, to about one page. Web sources [W1]–[W3] are listed
in §14, all read 2026-12-26.

## 0. What each source contributes

| Source | What this model takes from it |
|---|---|
| **Sutton** | Types of instability and their frequencies, Table 9-2 (p. 349); frequency = a/wavelength, 9-1 (p. 354); mode naming (L, T, R) and the Vulcain frequencies, Table 9-3 (p. 355); Helmholtz resonator 9-2 (pp. 359–360); remedies. It has no growth rate and no stability limit. |
| **Humble** | Nothing on instability beyond one remark on cavitation (ch. 4). Its injector pressure drops, 20 % and 30 % of chamber pressure (5.20, 5.21, p. 209), are a rule of practice that §7.6 explains. |
| **Huzel & Huang, Hill & Peterson, Williams** | Not on this machine. The roadmaps record that Huzel 4.8 and 10.2, Hill & Peterson 12.8 and Williams ch. 9 treat the subject. No equation of theirs is used or cited. |
| **NASA SP-194** [W1] | The sensitive time lag and its interaction index, 4.2.1-1 to 4.2.1-4; the loss terms of longitudinal and transverse modes, 4.2.2-23 and 4.2.2-29; the chug equation with one lag, §5.5.1, and its worked example; measured lags and indices, §§6.2.2 and 6.3.3. |
| **NASA TN D-3080** [W2] | One combustion lag per propellant, and the sensitivity of c\* to the mixture ratio. |
| **NASA SP-8113** [W3] | Impedance of Helmholtz and quarter-wave absorbers, appendix A. |

The text of [W1] is a poor scan. Every equation used here is derived below, and
the reports serve as a check on the result.

**Where the sources disagree or need care.**

| Where | Statement | What is found here | Section |
|---|---|---|---|
| Sutton p. 354 with Table 9-3 | one speed of sound and one diameter would explain all transverse modes | a/(πD) from seven of the eight modes agrees within 1 %, but the first tangential is 4.8 % too high; the chamber is conical | 12 |
| Sutton p. 359: the nozzle "acts as a main damper for longitudinal" modes | true, but the usual compact-nozzle value is far too small at screech frequency | the real part of the admittance grows from 0.015 to more than 1 between ωℓ_n/a = 0 and 2.4 (contraction 4) | 3.2 |
| [W1] §3.6: nozzle with a linear velocity | simple, and classical | it holds much less gas than a cone: its reactance is 1.2 to 6 times too small | 3.2 |
| [W1] §5.5, [W2] | chamber gas at constant temperature | a stirred chamber has a critical lag 7–18 % shorter | 7.7 |
| Practice: Δp ≥ 15–20 % of p_c prevents chug | holds only while the lag is below 0.6–0.9 of the gas residence time | 50 % is needed for safety at every lag | 7.6 |
| Practice: more pressure drop is always safer | true with one lag for both propellants | with two lags a *smaller* fuel drop can cure the engine | 7.6 |

## 1. The system

```text
 feed line I_o ──[injector]──►┌──────────────────────┐
                              │ burning zone │  gas   \
                              │ 0 ≤ x ≤ ℓ_b  │  M,a,γ  \___ throat
 feed line I_f ──[injector]──►│              │         /‾‾‾
                              └──────────────────────┘
                              x = 0          x = L  nozzle, length ℓ_n
```

| Symbol | Meaning | Unit |
|---|---|---|
| R, L, S = πR² | chamber radius, acoustic length, cross-section | m, m, m² |
| a, ρ, γ | speed of sound, density, isentropic exponent of the gas | m/s, kg/m³, – |
| M | Mach number at the nozzle entrance | – |
| ū(x), W̄(x) | mean axial velocity; mass added by combustion per volume | m/s, kg/(m³ s) |
| P = p′/(γp̄) | dimensionless pressure disturbance | – |
| (q, m, n) | half-waves along x, nodal diameters, nodal circles | – |
| α | root of J_m′ | – |
| k_x, k_r, ω₀ | qπ/L, α/R, a√(k_x² + k_r²) | 1/m, rad/s |
| Y | specific admittance ρa u′·n/p′ of a boundary | – |
| D, G | damping and driving rate of a mode (§4) | 1/s |
| 𝒏, τ | interaction index and sensitive time lag of the combustion | –, s |
| θ | gas residence time, ρ_cV_c/ṁ = L\*/(Γ²c\*) | s |
| g_i, T_i, τ_i | flow gain, inertia time, combustion lag of propellant i | –, s, s |
| y_o, y_f, e | r/(1+r), 1/(1+r), d ln c\*/d ln r | – |
| K_o, K_f | loop gains, §7.3 | – |

The interaction index is written 𝒏 where it could be confused with the count n
of nodal circles.

Two different clocks separate the two instabilities. In chug the whole chamber
rises and falls together, which needs ωL/a ≪ 1. In screech a sound wave stands
in the chamber, ωL/a ≈ π or more, and the feed lines do not follow. Table 9-2
of Sutton puts the limits at 400 Hz and 1000 Hz for chambers of ordinary size.

## 2. Acoustic modes of a closed cylinder

### 2.1 The wave equation

**A1:** the gas is uniform, inviscid and at rest, disturbances are small and
isentropic. Linearized continuity, momentum and p′ = a²ρ′ give, with P,

  ∂P/∂t + ∇·u′ = 0,  ∂u′/∂t + a²∇P = 0,

and after eliminating u′ the wave equation ∂²P/∂t² = a²∇²P. **A2:** the walls,
the injector face and, for now, the nozzle entrance are rigid: ∂P/∂n = 0.

Separation in cylindrical coordinates gives

  P = J_m(αr/R) cos(mφ) cos(qπx/L) e^{iωt},  **J_m′(α) = 0**,
  **ω² = a²[(α/R)² + (qπ/L)²]**,

because J_m solves the radial equation and is regular on the axis, and because
a rigid wall at r = R needs J_m′(α) = 0. The frequency is ω/2π. In Sutton's
form a/λ (9-1), λ = 2L/q for a longitudinal mode and λ = πD/α for a transverse
one: 1.706 D for the first tangential mode.

**Names.** A mode is (q, m, n) = (L, T, R) as in Sutton's Table 9-3. n counts
nodal circles. So α_{m,n} is the (n+1)-th positive root of J_m′ for m ≥ 1. For
m = 0, α_{0,0} = 0 (the pressure is uniform over the cross-section) and
α_{0,n} is the n-th positive root. (0, 0, 0) is not a sound wave: it is the
uniform rise and fall that §7 treats.

A standing tangential mode has the factor cos mφ. Its twin has sin mφ, and
their sum with a quarter period of delay is a wave e^{i(ωt − mφ)} that spins.
All have the same frequency and, for walls and combustion that do not depend on
φ, the same growth rate.

### 2.2 The Bessel function

No library provides J_m for a generic field, so it is computed from Bessel's
integral J_m(x) = (1/2π)∫₀^{2π} cos(mϑ − x sin ϑ)dϑ. The integrand is periodic
and analytic, and the trapezoidal rule with N points gives exactly

  (1/N)Σ_j cos(mϑ_j − x sin ϑ_j) = Σ_{k∈ℤ} J_{m+kN}(x),  ϑ_j = 2πj/N,

because e^{ix sin ϑ} = ΣJ_ν(x)e^{iνϑ} and the sum over j keeps only the orders
that differ from m by a multiple of N. The error is therefore of the size of
J_{N−m}(x). With |J_ν(x)| ≤ (x/2)^ν/ν! and

  **N = m + ⌈1.5 x⌉ + 30**,

it is below 10⁻¹⁹ for every x: with ν = 1.5x + 30 the bound is (ex/2ν)^ν up to a
factor below one, and its largest value, near x = 45, is e^{−45}. Rounding
remains, a few ε in absolute terms. The derivative is the same sum over
sin ϑ_j · sin(mϑ_j − x sin ϑ_j). To keep the angle exact, m·j is reduced modulo
N as an integer. The work grows with x. Beyond **|x| = 10⁶** the functions return
a NaN; that bound is an estimate, far above the largest root that §2.3 admits,
461.1 for m = n = 100.

### 2.3 The roots of J_m′, none missed

Bessel's equation reads x²J″ + xJ′ + (x² − m²)J = 0.

*First root.* For m ≥ 1, J_m rises from zero. At its first maximum J″ ≤ 0, so
the equation gives x ≥ m there. Hence J_m′ > 0 on (0, m], and the first root
lies above m. For m = 0, J₀′ = −J₁ < 0 from 0 to the first root 3.83.

*Spacing.* Write J = ϱ sin ϕ, J′ = ϱ cos ϕ. Bessel's equation gives

  ϕ′ = cos²ϕ + (1 − m²/x²) sin²ϕ + (sin ϕ cos ϕ)/x ≤ 1 + 1/(2x) for x ≥ m.

Roots of J′ are at ϕ = π/2 + jπ, and ϕ′ = 1 − m²/x² > 0 there, so ϕ passes each
of these values once and gains π between roots. With d the distance to the next
root, d + ½ ln(1 + d/x) ≥ π. The smallest root of all is 1.84, so **d > 2.69**.

A scan with step 1, from x = m (from x = 1 for m = 0), can therefore not step
over two roots. Each sign change is a bracket for Brent's method, whose
tolerance is set to zero: full precision. Orders above 100 are refused. That
bound is an estimate whose purpose is to catch a wrong argument.

### 2.4 Two averages

For a root α of J_m′, multiply the radial equation by 2x²J′ and integrate:

  ⟨J²⟩ ≡ (2/R²)∫₀^R J_m²(αr/R) r dr = **J_m²(α)(1 − m²/α²)**  (1 for α = 0).

The mean square of the pressure along the side wall, over its mean square over
the cross-section, is then the **wall weight**

  **w = 1/(1 − m²/α²)** ≥ 1, and w = 1 for m = 0.

For the first tangential mode w = 1.4185. A device at the wall acts on more than
the mean pressure.

### 2.5 Which speed of sound

Reactions follow a slow oscillation and miss a fast one, so a lies between the
equilibrium and the frozen value. `thermochemistry` returns the first as
`speed_of_sound` and the second through `frozen_heat_capacity_ratio`. They
differ by a few percent (§11). The gas near the injector is colder and carries
liquid. SP-194 §6.3.2 uses the theoretical value times a combustion efficiency
and calls it difficult to state with precision. It is a required input.

## 3. The nozzle as an end condition

Sound that enters the nozzle is partly returned by the accelerating flow. The
chamber sees the nozzle entrance as a boundary with the specific admittance
Y = u′/(aP) at x = L, u′ positive into the nozzle.

### 3.1 Compact nozzle

If ωℓ_n/a → 0 the nozzle flow is a sequence of steady states. A choked nozzle
of fixed area ratio keeps the entrance Mach number fixed, so u′/ū = a′/a. For an
isentropic disturbance a′/a = ((γ−1)/2)P. With ū = Ma,

  **Y₀ = (γ − 1)M/2**.

### 3.2 A nozzle of finite length

**A3:** one-dimensional isentropic flow in the converging part, plane waves.
With ν = u′/ū the linearized equations are

  ∂P/∂t + ū ∂P/∂x + ū ∂ν/∂x = 0,
  ∂ν/∂t + ū ∂ν/∂x + (c²/ū)∂P/∂x + [2ν − (γ−1)P] dū/dx = 0,

where c(x) is the local speed of sound. The first is continuity, in which the
area drops out because ρ̄ūA is constant. The second uses ρ′/ρ̄ = P, p′ = γp̄P and
(1/ρ̄)dp̄/dx = −ū dū/dx.

Measure speeds in units of a, the speed of sound at the entrance: U = ū/a, C =
c/a. Insert e^{iωt}, write Ω̂ = ω/a [1/m], G = dU/dx [1/m] and ′ = d/dx.
Continuity gives Uν′ = −iΩ̂P − UP′. In the momentum equation this leaves

  (C²/U − U)P′ = −iΩ̂(ν − P) − [2ν − (γ−1)P]G.

For ζ = ν/P, with Q = P′/P,

  **dζ/dx = −iΩ̂/U − (1 + ζ)Q**,
  **Q = −U[iΩ̂(ζ − 1) + (2ζ − γ + 1)G]/(C² − U²)**.

*Throat.* C² − U² = 0 there. A finite solution needs the bracket to vanish:

  ζ_t = [iΩ̂ + (γ−1)G_t]/[iΩ̂ + 2G_t].

Nothing comes back from the supersonic side, so this regular solution is the
right one. At the entrance **Y = Mζ**.

*Shape.* **A4:** the converging part is a cone of half-angle β from the chamber
radius R to a circular arc of radius R_c, which ends it at the throat radius R_t.
With z the distance upstream of the throat,

  arc, 0 ≤ z ≤ ℓ_a = R_c sin β:  r = R_t + z²/(R_c + √(R_c² − z²)),
   dr/dz = z/√(R_c² − z²);
  cone, ℓ_a ≤ z ≤ ℓ_n:  r = r_a + (z − ℓ_a)tan β,  r_a = R_t + R_c(1 − cos β),
  ℓ_n = ℓ_a + (R − r_a)/tan β.

It needs r_a ≤ R. The cone of `thrust_chamber` has a sharp throat, at which
quasi-one-dimensional flow is singular, so R_c is a further input. The rounding
lengthens the cone by R_c tan(β/2).

*Why not a linear velocity.* The classical choice ([W1] §3.6) is dū/dx = const,
which makes the equations simple. Such a nozzle narrows at once behind its
entrance and holds much less gas than a cone. The difference is not small
(SciPy 1.18.1, γ = 1.1355, contraction 2.5, β = 30°, R_c = 1.5R_t):

| ωℓ_n/a | cone and arc | linear velocity, same length |
|---|---|---|
| 0.33 | 0.036 + 0.189i | 0.044 + 0.154i |
| 1.22 | 0.342 + 0.663i | 0.280 + 0.411i |
| 2.44 | 1.047 + 0.548i | 0.567 + 0.458i |

At a contraction of 29 the reactive part differs by a factor of four to six.

**Transverse modes.** A wave that varies across the nozzle does not obey A3.
[W1] §3.6.2 reports from two-dimensional calculations that for purely transverse
modes near ω = ak_r the real part is small and *negative*: the nozzle feeds
them slightly. So the admittance is an input of the stability model. For
transverse and mixed modes take zero unless a calculation or a measurement
exists. Do not use 3.1 or 3.2 for them.

### 3.3 Integration

*Mean flow.* With T = 1 + ((γ−1)/2)𝓜² at the local Mach number 𝓜 and T₀ the same
at the entrance: C² = T₀/T, U = 𝓜C. The area relation gives, for μ = 1 − 𝓜,

  **dμ/dz = [𝓜T/(μ(2 − μ))]·(2/r)dr/dz**,  G = (C/T)dμ/dz,  C² − U² = C²μ(2 − μ).

μ rather than 𝓜 is integrated, because near the throat 1 − 𝓜² = μ(2 − μ) then
loses no digits. At the throat both sides vanish, and
μ = 𝓜_t′z with **𝓜_t′ = √((γ+1)/(2R_tR_c))**, from the second-order terms of area
and Mach number. So G_t = √(2T₀/(γ+1))·(2/(γ+1))·𝓜_t′.

*Direction.* A deviation of ζ from the regular solution behaves near the throat
like z^{−p}, p = (1 + ζ_t)(iΩ̂ + 2G_t)/((γ+1)G_t) = 1 + 2iΩ̂/((γ+1)G_t), and one
of μ like z^{−1}. Both die out in the upstream direction, so the integration
runs from the throat to the entrance. With the variable η = ln(z/ℓ_a) the
equations are smooth: dζ/dη = z[iΩ̂/U + (1 + ζ)Q], dμ/dη = z dμ/dz. Start at **z
= 10⁻⁵ℓ_a** with ζ_t and 𝓜_t′z. The error of the start is of the order of 10⁻⁵
and shrinks by another factor of 10⁻⁵ on the way.

*Steps.* Classical Runge–Kutta, first over the arc, −ln 10⁵ ≤ η ≤ 0, then over
the cone, 0 ≤ η ≤ ln(ℓ_n/ℓ_a), so that no step crosses the jump of the
curvature. The solution turns by up to Ω̂ℓ_n/M radians per unit of η at the
entrance and by about 2Ω̂/((γ+1)G_t) near the throat. With **φ_s = Ω̂·max(ℓ_n/M,
1/G_t)** the step in η is ln(10⁵)/(400·max(1, φ_s)), or a little less to fit
each part. φ_s above 10³ is refused: either ω is in the wrong unit or the wave
is far too short for A3. At the entrance ζ is multiplied by the M of the area
relation and not by 1 − μ, whose integration error of up to 3·10⁻⁸ would be
visible in the limit ω = 0, which is exact otherwise.

*Phase of the echo.* A wave returns from the nozzle with the factor
(1 − Y)/(1 + Y) = e^{−2(𝔯 + iφ)}, so

  **𝔯 + iφ = artanh Y = ½ ln[(1 + Y)/(1 − Y)]**.

One Y gives φ only up to half turns: φ = ½ arg[1 − |Y|² + 2i Im Y] ∈ (−π/2, π/2].
The true φ exceeds π/2 for short waves (at γ = 1.2 and a contraction of 4 between
ωℓ_n/a = 2.4 and 3.2). The half turns that matter are those counted **in the
frequency**, from φ = 0 at ω = 0, because then φ(ω) is continuous wherever an echo
returns. Counting them along the nozzle at a fixed ω is not the same: where the
echo vanishes at some place *inside* the nozzle, Y = 1 there, that count changes
by one as ω passes, although the echo at the entrance is strong. With γ = 1.21,
a contraction of 3.6, β = 56° and R_c = 0.06R_t this happens at ωℓ_n/a = 4.1 with
𝔯 = 0.83.

*Limits, used as tests.* Ω̂ → 0: ζ_t = (γ−1)/2 and dζ/dx = 0, so Y → Y₀. Ω̂ → ∞:
a wave leaves without echo, Y → 1. Low frequency: the nozzle is a spring that
takes in V_np′/(ρa²), V_n its volume, so **φ ≈ Im Y ≈ ωV_n/(aS)**. That is exact
for M → 0; the library gives 1 % less at a contraction of 25 and 6 % less at 4.
For φ it remains within 6 % as long as 𝔯 < 1 at a contraction of 4; at 2.5 it is
up to 16 % too high.

| γ | R/R_t | β | R_c/R_t | ωR_t/a | Re Y | Im Y |
|---|---|---|---|---|---|---|
| 1.2 | 2 | 30° | 1 | 0.5 | 0.12355890840 | 0.57935847092 |
| 1.2 | 2 | 30° | 1 | 1.5 | 1.11997908535 | −0.01721388525 |
| 1.1355 | 1.5811388 | 30° | 1.5 | 0.3 | 0.04941174258 | 0.24486600691 |
| 1.1355 | 1.5811388 | 30° | 1.5 | 0.7 | 0.21885331824 | 0.55793031712 |
| 1.25 | 5.4 | 45° | 2 | 0.3 | 0.03712006921 | 0.66858502170 |
| 1.4 | 1.2 | 20° | 0.5 | 0.8 | 0.22331071882 | 0.44797553174 |

These were computed with SciPy 1.18.1, not with the library: DOP853 at a relative
tolerance of 10⁻¹⁰ on the two linear equations for ν and P, with 𝓜 from the local
area by root finding. The library agrees to 3·10⁻⁹. The compact value of the
first line is 0.015. So it understates the damping of a longitudinal mode by up
to an order of magnitude and more, and lengthening the converging part is
stabilizing, as [W1] §4.2.2.3 says.

### 3.4 The acoustic length

For plane waves in a chamber with a rigid face P = cos kx and u′/a = −i sin kx, so
Y = −i tan kL, with a complex k = ω/a when the wave decays. Hence
ikL = iqπ − artanh Y, and with §3.3

  **ωL_cyl/a + φ(ω) = qπ**,  decay rate = **𝔯(ω)a/L_cyl**.

For a small Y these are Im Y for φ and Re Y for 𝔯. The chamber sounds like a
closed one of length **L_a = qπa/ω = L_cyl + aφ/ω**, which is nearly
V_c/S = L\*/ε_c, the length of the cylinder that has the volume of the chamber.

φ is followed from rest in steps of ω that turn a wave by **0.25 rad** over
L_cyl + ℓ_n, each value taken with the half turns that bring it next to the one
before. The first step that reaches qπ brackets the root for Brent's method. A
mode with 𝔯 ≤ 1 has |1 − Y²| ≥ 0.42, so φ changes by much less than π/2 in a step.
The nozzle holds at least a third of the gas of a cylinder of its length, so the
search ends without a mode at ω(L_cyl + ℓ_n)/a = 4qπ. If 𝔯 > 1 at the root, the
wave returns with less than e^{−2} of its amplitude. It is then said that no
longitudinal mode of this order exists, which is a convention.

The stability model of §4 uses the length L_a, and 𝔯 in place of Re Y. The
length L_a in the denominator of the decay rate, instead of L_cyl, counts the
sound energy in the nozzle. How good that is follows from §4.5.

## 4. Growth rate of a mode

### 4.1 Disturbances of a flow with combustion

**A5:** M ≪ 1, and terms of order M² are dropped. ρ̄, p̄, a are then uniform.
**A6:** combustion adds burnt gas at the chamber temperature: hot gas of
stagnation enthalpy c_pT̄. The mean flow is axial with dū/dx = W̄/ρ̄, ū(0) = 0 and
ū(L) = Ma. **A7:** drops do not follow the oscillation, so new gas starts
without a transverse or oscillating velocity.

*Energy.* For a perfect gas the total-energy balance with the source is, up to
O(M²), (1/(γ−1))∂p/∂t + ∇·(γpu/(γ−1)) − u·∇p = Wc_pT̄. Linearize, divide by
γp̄/(γ−1) and use (γ−1)c_pT̄ = a² = γp̄/ρ̄:

  sP + ū ∂P/∂x + γ(dū/dx)P + ∇·u′ = W′/ρ̄.

*Momentum.* ρ(∂u/∂t + u·∇u) = −∇p − W(u − u_drop). The last term is the force
that brings new gas to speed. With W̄ = ρ̄ dū/dx,

  su′ + ū ∂u′/∂x + (dū/dx)u′ + (dū/dx)u_x′ e_x = −a²∇P.

The two terms with dū/dx come from the new gas and from u′·∇ū.

### 4.2 First-order change of the frequency

At order M⁰ the mode is that of §2: P₀ real, u₀ = −a²∇P₀/(iω₀). Multiply the
energy equation by P₀ and the momentum equation by −u₀/a², add and integrate
over the chamber. By parts, the order-zero operators cancel and leave surface
terms. With s = iω₀ + s₁,

  s₁∫(P₀² − u₀²/a²)dV + ∮P₀u′·n dA = ∫P₀W′/ρ̄ − [the mean-flow terms].

Let q₀² ≡ −u₀²/a² = (a²/ω₀²)|∇P₀|² ≥ 0 and q_x² its axial part. Since
∫|∇P₀|² = (ω₀²/a²)∫P₀², the left integral is 2∫P₀²dV. Integrating the
convective terms by parts,

  **2s₁∫P₀²dV = ∫P₀W′/ρ̄ dV − ∮P₀u′·n dA − ½Ma∫_S(P₀² + q₀²)_{x=L}dA
    − ∫(dū/dx)[(γ − ½)P₀² + ½q₀² + q_x²]dV.**

The first term is Rayleigh's criterion: burning more where and when the pressure
is high feeds the wave. The others are what it has to overcome: flow through the
boundaries, sound energy carried out with the gas, and the work on new gas.

### 4.3 Closed form

**A8:** combustion is uniform over the cross-section and over 0 ≤ x ≤ ℓ_b, so
dū/dx = Ma/ℓ_b there and zero beyond. ℓ_b = 0 means a thin zone at the face.
Define

  σ = k_x²/(k_x² + k_r²)  (1 longitudinal, 0 transverse),
  ε = ½ for q ≥ 1, 1 for q = 0  (mean of cos²k_xx over the length),
  c = mean of cos²k_xx over the burning zone
   = ½[1 + sin(2k_xℓ_b)/(2k_xℓ_b)] for q ≥ 1 (1 for ℓ_b = 0), and 1 for q = 0.

Then ∫P₀² = ε⟨J²⟩SL up to the factor of cos²mφ, which every term shares, and
over the burning zone the means are: of P₀², c; of q₀², (1−σ)c + σ(1−c); of q_x²,
σ(1−c). At x = L: P₀² + q₀² → 2 − σ. Collecting, with the relative response
𝓡 of the burning rate, W′/W̄ = 𝓡 p′/p̄ = γ𝓡P, and with Y at the nozzle,

  **s₁ = (Ma/(2εL)){γc𝓡 − [1 + σ + (γ − 2σ)c] − Y/M}**.

So the driving rate and the damping rate of a mode are

  **G = γcMa/(2εL)**,  **D = (Ma/(2εL))[1 + σ + (γ − 2σ)c + Re Y/M]**,

and Im Y shifts the angular frequency by −a·Im Y/(2εL). Special cases:

- *Transverse* (q = 0): D = (a/2L)[(γ+1)M + Re Y], wherever along the axis the
  gas is released. The γM is the pressure work of new gas, the M is the
  transverse momentum it needs. [W1] 4.2.2-29 has the same two terms and names
  them so.
- *Longitudinal, thin zone at the face:* D = (a/L)(γM + Re Y). This follows also
  from wave reflection. At x = 0⁺ steady mass release at constant temperature
  gives u′ = −ūp′/p̄, a boundary of admittance γM. The waves return as
  (1 − γM)/(1 + γM) and (1 − Y)/(1 + Y), and the logarithm of the product over
  the round trip 2L/a is −2(γM + Y) to first order.
- *Longitudinal, burning zone over the whole length:* c = ½ and the bracket is
  1 + γ/2 + Y/M.

### 4.4 Where a mode is felt

L in ε, σ, c and in 1/L is the acoustic length. For longitudinal modes it is L_a
of §3.4. Transverse modes die out in the narrowing nozzle, where the local
frequency aα/r is higher than theirs, so L is the cylinder length. L sets how
fast such a mode grows. It cancels in D/G, so it does not decide whether.

### 4.5 How accurate is first order in M

The equations of §4.1 were discretized with Chebyshev polynomials (NumPy, 24 to
60 points per zone; burning zone and rest matched) and solved as an eigenvalue
problem, for (q, α) = (1, 0), (2, 0), (0, 1.8412), (1, 1.8412), (2, 3.0542),
several ℓ_b/L, 𝓡 = 0 and 0.6 + 0.3i, Y = 0 and 0.1M. As M → 0 the growth rate
converges to the closed form: at M = 0.01 they differ by less than 0.2 %, and
where the frequency has the larger error, that error is proportional to M². So
the algebra above is right. The frequency shift −Im is second order in M: sound
runs with and against the flow, and [W1] §4.2.2.3 gives the factor 1 − M²
for a uniform one.

*With a nozzle.* The same discretized chamber was joined to the nozzle of §3.2,
whose admittance was evaluated at the complex frequency of the mode, with 20
points a zone. In units of a, without a combustion response, ℓ_b = 0.1 m, γ = 1.2
(1.1355 in the last line), β = 30° (45° in the first line):

| R, R_t, R_c, L_cyl [m] | M | q | exact s/a [1/m] | §3.4: L_a, 𝔯 | with Re Y for 𝔯 | rigid end, compact Y₀ |
|---|---|---|---|---|---|---|
| 0.135, 0.025, 0.05, 0.5 | 0.020 | 1 | −0.0585 + 5.751i | −0.0587 + 5.753i | −0.0595 | −0.0567 + 6.283i |
| 0.2, 0.1, 0.1, 1.5 | 0.150 | 1 | −0.1270 + 1.919i | −0.1292 + 1.958i | −0.1299 | −0.1310 + 2.094i |
| 0.2, 0.1, 0.1, 1.5 | 0.150 | 3 | −0.1910 + 5.746i | −0.1980 + 5.866i | −0.2372 | −0.1396 + 6.283i |
| 0.2, 0.1, 0.1, 0.4 | 0.150 | 1 | −0.6303 + 6.058i | −0.6594 + 6.198i | −0.8195 | −0.5414 + 7.854i |
| 0.183, 0.116, 0.174, 0.29 | 0.246 | 1 | −1.583 + 7.893i | −1.650 + 8.470i | −2.072 | −1.250 + 10.83i |

So the method is 5 % high in damping for contractions of 2.5 and more, and high
in frequency by M² or a little more. (For a contraction of 1.6, M = 0.40, it is
12 % and 15 %.) A rigid end with the compact value is 9 % high in frequency for
the long chambers and 30 to 37 % for the short ones, and its damping is 14 to 27
% low in the last three lines. **With a combustion response the net growth rate
is a difference, and its relative error is larger:** for 𝓡 = 1 it is 0.5 to 9 %
in the lines above.

## 5. The sensitive time lag

### 5.1 The response

[W1] 4.2.1-1 to 4.2.1-4. A parcel of propellant turns into gas when its
preparation is complete. **A9:** during the last part τ of its wait the rate of
preparation follows the pressure as 1 + 𝒏p′/p̄, and before that not at all. The
parcel burns when ∫_{t−τ(t)}^{t}(1 + 𝒏p′/p̄)dt₁ = τ̄. For small p′, τ(t) = τ̄ −
𝒏∫_{t−τ̄}^{t}(p′/p̄)dt₁, so dτ/dt = −𝒏[p′(t) − p′(t−τ̄)]/p̄. **A10:** the
injection rate is constant at these frequencies. What enters during d(t − τ)
burns during dt, so W = W̄(1 − dτ/dt) and

  **W′/W̄ = 𝒏[p′(t) − p′(t − τ)]/p̄,  𝓡 = 𝒏(1 − e^{−sτ})**.

Without a lag there is no response, whatever 𝒏 is.

### 5.2 One mode as an oscillator

Put 𝓡 into s₁. To first order the root of
**s² + 2Ds + ω₀² = 2G𝒏s(1 − e^{−sτ})** is s = iω₀ + G𝒏(1 − e^{−iω₀τ}) − D, the
same as §4.3. This equation has real coefficients, so it is the Laplace form of
a real delay equation for the amplitude P(t) of the mode,

  P̈ + 2DṖ + ω₀²P = 2G𝒏[Ṗ(t) − Ṗ(t − τ)],

which can be integrated in time (§9). It says no more than first-order theory
does, but it says it for all 𝒏 and τ at once, and its stability can be decided
without approximation. ω₀ here includes the shift by Im Y.

*The lag as inertia.* A growth rate λ changes the driving term: near s = iω₀ and
τ = π/ω₀ it is G𝒏(1 + e^{−λτ}) ≈ 2G𝒏 − G𝒏τλ. So the mode behaves as if it were
heavier by the factor **m = 1 + G𝒏τ**, and its growth rate is (2G𝒏 − D)/m, not
2G𝒏 − D. In the example of §11 m = 1.19. The equation above contains this; the
closed form of §4.3 with 𝓡(iω₀) does not.

### 5.3 The neutral curve

Set s = iω and separate, with φ = ωτ and A = (ω² − ω₀²)/(2ω):

  D = G𝒏(1 − cos φ),  A = G𝒏 sin φ.

Since (1 − cos φ)/sin φ = tan(φ/2) and 1 − cos φ = 2 sin²(φ/2),

  **𝒏(ω) = (D² + A²)/(2GD)**,  **τ(ω) = [2 arctan2(D, A) + 2πj]/ω**, j = 0, 1, …

with arctan2(D, A) ∈ (0, π). The least index is at A = 0:

  **𝒏_min = D/(2G) = [1 + σ + (γ − 2σ)c + Re Y/M]/(2γc)**,
  **at ω = ω₀ and τ = π/ω₀ = 1/(2f)**.

Half a period of lag is the worst, because then the burning rate is high exactly
when the pressure is. The value 1/(2f) is [W1] 6.3.2-3.

- 𝒏 < 𝒏_min is stable for every lag. Below that line only the index matters.
- For 𝒏 > 𝒏_min the unstable lags at small G/ω₀ are those with
  1 − cos ω₀τ > 2𝒏_min/𝒏.
- For j ≥ 1 the curve repeats at longer lags. [W1] §4.2.1.1 says that a more
  careful model of the response has only the first branch, as do nearly all
  experiments.
- *Transverse, Y = 0:* 𝒏_min = (γ + 1)/(2γ), 0.917 at γ = 1.2.
- *Longitudinal, thin zone, compact nozzle:* (3γ − 1)/(4γ), 0.542. A real nozzle
  raises this a good deal in a short chamber, §11: whether the longitudinal or
  the transverse modes are easier to excite depends on the nozzle.

**What the model leaves out** decides real engines. [W1] §6.3.3 reports 𝒏 ≈ 0.5
for coaxial injectors and, in its worked example, 0.6 to 0.8 for storable
propellants: below the 0.917 of a transverse mode. Yet transverse modes
predominate in large chambers (Sutton p. 352). They are driven also by the
velocity along the drops, which this response does not contain. So a transverse
mode that passes the test 𝒏 < 𝒏_min is not proven stable; one that fails it is
suspect.

## 6. Absorbers

### 6.1 Impedance

An absorber is an opening in the wall that leads to a cavity. Its specific
impedance is z = p′/u′ in Pa s/m, u′ into the opening.

*Helmholtz.* The gas in the opening, of area A and effective length ℓ_e, is a
mass; the cavity of volume V is a spring; the opening resists with r [Pa s/m]:

  **z = r + iωρ_aℓ_e + ρ_aa_a²A/(iωV)**,  **ω_r = a_a√(A/(Vℓ_e))**.

ρ_a, a_a belong to the gas in the absorber, which is colder than the chamber's.
ω_r/2π is Sutton 9-2 with ℓ_e = L + ΔL. Both ends of the opening carry some gas
along: for a round hole in a wide wall 8/(3π) ≈ 0.85 diameters in all, less when
the holes are close. [W1] §8.3.2 uses
**ℓ_e = ℓ + 0.85d(1 − 0.7√(open area ratio))**. It is an empirical formula.

*Quarter wave.* A slot of depth d, closed at the bottom, is a closed tube:

  **z = r − iρ_aa_a cot(ωd/a_a)**,  ω_r = πa_a/(2d),

from the plane wave of §3.4 seen from its open end. Near ω_r it acts as a
Helmholtz resonator: equal resonance and equal slope dz/dω = iρ_ad there need
**ℓ_e = d/2 and V = 8Ad/π²**.

*Resistance.* At the amplitudes that matter the gas leaves the opening as a jet
in both directions (Sutton p. 359), and the pressure drop is ½𝒦ρ_a|u|u. Take its
first harmonic: u = û sin ϑ, and the mean of |sin ϑ|sin²ϑ·2 is 8/(3π), so

  **r = 4𝒦ρ_aû/(3π)**.

At resonance û = p̂/r, hence **r = √(4𝒦ρ_ap̂/(3π))**. It is not a constant: it
grows with the square root of the pressure amplitude p̂. 𝒦 is an input. For an
ideal sharp-edged opening the jet dissipates ½ρ(u/C_c)² less the recovered part;
𝒦 = 1/C_d² is a reasonable estimate.

*Bandwidth*, between the frequencies at which |Im z| = r: Helmholtz ω₂ − ω₁ =
**r/(ρ_aℓ_e)** exactly (the reactance equation ρ_aℓ_e(ω² − ω_r²) = ±rω has
positive roots that differ by this). Quarter wave
**(2a_a/d)arctan(r/(ρ_aa_a))**. A short opening makes a broad absorber, which is
why [W3] §2.2.4.4 prefers Helmholtz cavities for bandwidth.

### 6.2 Absorbers on a mode

N openings of area A on the side wall next to the injector face, or in the
corner between them, evenly around the circumference, add −∮P₀u′·n dA to §4.2.
The mean of cos²(mφ_j − ψ) over them is ½, as that of the whole circumference,
because Σ_j e^{2imφ_j} = 0, and that holds **only if N does not divide 2m**.
Otherwise the sum depends on ψ, and the mode turns until its nodes lie on the
openings: one cavity, or two opposite ones, leave the first tangential mode
undamped. Such an N is refused.
Every longitudinal mode has its pressure maximum at the face, and the wall
weight w of §2.4 applies. With u′ = p′/z, their contribution is

  s₁ = −B·ρa/z(iω₀),  B = awNA/(2εSL)  [1/s].

For Helmholtz resonators the modal equation of §5.2 becomes

  s² + 2Ds + ω₀² + **κ²s²/(s² + δs + ω_r²)** = 2G𝒏s(1 − e^{−sτ}),
  δ = r/(ρ_aℓ_e),  κ² = 2Bρa/(ρ_aℓ_e) = **(w/ε)(NA/(SL))·ρa²/(ρ_aℓ_e)**.

Dividing by ω_r²: κ²/ω_r² = (w/ε)·(NV/(SL))·(ρa²/(ρ_aa_a²)). Since ρa² = γp and
both gases are at the same pressure, the last factor is the ratio of the two γ.
**The coupling is the volume of the cavities over the volume of the chamber.**
Two coupled oscillators have two frequencies, which is the mode splitting that
[W3] §2.2.4.1 shows.

*The best absorber of a given volume.* Let the mode by itself decay at the rate D,
where D < 0 stands for a mode that its combustion makes grow. The product
(s² + 2Ds + ω₀²)(s² + δs + ω_r²) + κ²s² is

  s⁴ + (2D + δ)s³ + (ω₀² + ω_r² + 2Dδ + κ²)s² + (2Dω_r² + δω₀²)s + ω₀²ω_r².

Its slowest root decays fastest when both pairs coincide, (s² + 2ηs + ω₀²)² =
s⁴ + 4ηs³ + (4η² + 2ω₀²)s² + 4ηω₀²s + ω₀⁴. Comparing coefficients gives
ω_r = ω₀, 4η = 2D + δ and 4η² = 2Dδ + κ², hence (δ − 2D)² = 4κ² and

  **ω_r = ω₀,  δ = 2(κ + D),  η = D + κ/2**.

So an absorber can *add* at most **κ/2** to the decay rate, and that is half of ω₀
times the square root of the weighted volume ratio: 1 % of the chamber volume
gives κ/(2ω₀) = 0.06 for the first tangential mode. This bounds a linear absorber
at one amplitude. Consequences:

- A mode that grows faster than κ/2 cannot be held, whatever the resistance.
- A mode that grows needs *less* resistance than a neutral one, 2(κ − growth).
  With more, the cavity is decoupled and the mode still grows.
- Above the best resistance the decay rate falls steeply, like a square root, and
  below it gently: err on the low side. Since r grows with the amplitude (§6.1),
  an absorber that is best for a small oscillation is over-damped for a large one.

With combustion the driving depends on the growth rate, §5.2. Dividing the
equation of the mode by m puts κ/√m in place of κ and the growth rate of the mode
alone, root of the full equation, in place of −D:
δ = 2(κ/√m − growth). §11 shows how much that matters. A scan over δ with the
root finder of §8 is the safe way.

## 7. Chug

### 7.1 The chamber

**A11:** the pressure is uniform over the chamber (ωL/a ≪ 1). **A12:** the gas
that fills it has constant temperature, and the choked nozzle passes pA_t/c\*.
**A13:** propellant i injected at time t burns, all at once, at t + τ_i. The two
lags may differ: a gas is ready at once, a liquid has to vaporize [W2]. With
π = p′/p̄ and μ_i the relative disturbance of the flow of propellant i,

  V_c/(RT_c)·dp/dt = ṁ_burning − pA_t/c\*
  ⇒ θ dπ/dt = y_oμ_o(t−τ_o) + y_fμ_f(t−τ_f) − π + c\*′/c\*.

**A14:** c\* follows the mixture ratio of the propellant that burns,
c\*′/c\* = e[μ_o(t−τ_o) − μ_f(t−τ_f)] with e = d ln c\*/d ln r at the operating
point. This is the model of [W1] §5.5.1 and [W2]. It keeps the change of c\* at
the nozzle and drops that of the stored gas temperature.

*Full-flow engine.* The two streams that enter the chamber are then turbine
exhausts, each with some of the other propellant. r, y_o, y_f are those of the
streams, while thermochemistry gives d ln c\*/d ln Φ for the mixture ratio Φ of
the whole. With X_o, X_f the mass fractions of oxygen in the two streams and X =
y_oX_o + y_fX_f = Φ/(1 + Φ) that of the whole, dX/d ln r = y_oy_f(X_o − X_f) and
d ln Φ = dX/(X(1 − X)), so

  **e = (d ln c\*/d ln Φ)·y_oy_f(X_o − X_f)/(X(1 − X))**,

which is d ln c\*/d ln Φ itself when the streams are pure.

### 7.2 Injector and feed line

From a tank at constant pressure, the liquid passes a line with quasi-steady loss
Δp_ℓ and inertance I = ∫dl/A [1/m], then the injector with loss Δp_i. Both losses
are ∝ ṁ². The pressure at the injector face follows p in proportion. Linearized,

  I dṁ′/dt + 2(Δp_i + Δp_ℓ)ṁ′/ṁ = −p′  ⇒  **T dμ/dt + μ = −gπ**,
  **g = p_f/(2(Δp_i + Δp_ℓ))**,  **T = Iṁ/(2(Δp_i + Δp_ℓ))**.

With T = 0 the feed is decoupled by a large manifold, and g = −σ_ṁ, the flow
sensitivity of `ThrustChamberAndInjector.md` §5.3: 1/(2s) for a liquid with
stiffness s = Δp_i/p_f, less for a gas, and zero for a choked gas injector.
Waves, compliance and pumps in the line belong to the feed-system module.

### 7.3 Characteristic equation

With e^{st}, μ_i = −g_iπ/(1 + T_is), and

  **1 + θs + K_oe^{−sτ_o}/(1 + T_os) + K_fe^{−sτ_f}/(1 + T_fs) = 0**,
  **K_o = (y_o + e)g_o**,  **K_f = (y_f − e)g_f**.

Multiplied by (1 + T_os)(1 + T_fs) it is a quasi-polynomial of degree 3, or less
when a T is zero. The factors add only decaying roots s = −1/T_i: if K_i = 0, and
for any K if T_o = T_f. The second is a true motion of the model: both flows are
disturbed so that what burns does not change, and they return with the time T
while the pressure rests. It can be the slowest motion there is.
K_o = [1 + ((1+r)/c\*)dc\*/dr]·(r/(1+r))·p/(2Δp_o) is the form of [W1].

### 7.4 Without a lag there is no chug

For K_i ≥ 0 and Re s ≥ 0 every 1/(1 + T_is) has a positive real part, so the left
side has real part ≥ 1. No root there. Injector and inertia alone only return
energy or lose it. The lag is what lets the flow push at the wrong moment.

### 7.5 One common lag: exactly one crossing

Let τ_o = τ_f = τ, K_i ≥ 0, H(s) = ΣK_i/(1 + T_is). A root s = iω needs
|1 + iωθ| = |H(iω)|. The left side grows with ω. The right side falls: put
x = ω²; the squares |K_i|²/(1 + T_i²x) fall, and the cross term is proportional
to (1 + T_oT_fx)/((1 + T_o²x)(1 + T_f²x)), whose logarithmic derivative is, with
u = 1/T_o², v = 1/T_f²,
1/(√(uv) + x) − 1/(u + x) − 1/(v + x) < 0, since √(uv) ≥ min(u, v). Hence

- **K_o + K_f ≤ 1: stable for every lag.**
- **K_o + K_f > 1: one crossing frequency ω_c**, in (0, √(K² − 1)/θ], and

  **τ_c = [π + arg H(iω_c) − arctan(ω_cθ)]/ω_c > 0**.

A root pair crosses to the right at τ_c and again at every τ_c + 2πj/ω_c, always
to the right, because |1 + iωθ|² − |H|² increases through zero at ω_c. **The
number of unstable roots is 0 for τ < τ_c and 2(1 + ⌊(τ − τ_c)ω_c/2π⌋) above.**

### 7.6 The rule of thumb

Take one stiffness s for both propellants, e = 0, no inertia: K = 1/(2s). With
Ω = ωθ the neutral curve is

  **s = 1/(2√(1 + Ω²)),  τ/θ = (π − arctan Ω)/Ω**.

The second falls from ∞ to 0 as Ω grows, and π/(2τ/θ) < Ω < π/(τ/θ) brackets its
inverse.

| Δp/p_f | 0.05 | 0.08 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.40 | ≥ 0.5 |
|---|---|---|---|---|---|---|---|---|---|
| largest stable τ/θ | 0.168 | 0.281 | 0.362 | 0.590 | 0.865 | 1.209 | 1.661 | 3.331 | ∞ |

For a short lag Ω ≈ π/(2τ/θ), so the needed stiffness is **s ≈ τ/(πθ)**.

The rule "the injector should drop 15 to 20 percent of the chamber pressure" is
therefore a statement about time: it works because the lag is usually less than
0.6 to 0.9 of the time the gas stays. Its limits:

- A small chamber (small L\*) has a short θ and needs more.
- A liquid engine that throttles with fixed holes loses stiffness in proportion
  to the flow. θ stays, since it depends on L\* and c\* only. At 40 % throttle
  20 % becomes 8 %, and the permitted lag falls threefold, while drops vaporize
  more slowly at lower pressure. Chug appears at low throttle first.
- A gas injector keeps its stiffness when throttled, and a gas has a shorter lag.
- With two different lags, more drop is not always better. Let the fuel burn at
  once, τ_f = 0, no inertia. Then F = (1 + K_f) + θs + K_oe^{−sτ_o}, which is the
  problem with one lag for the gain K_o/(1 + K_f): **stable for every oxidizer lag
  if and only if K_o ≤ 1 + K_f.** The fuel then resists pressure changes at once,
  and a softer fuel injector, larger K_f, helps. [W2] found an engine that was
  cured by *reducing* the fuel drop. The root count of §8 covers all cases.
- Compliance and resonance of the lines are not in this rule.

### 7.7 What constant temperature costs

If the chamber is a stirred volume of perfect gas whose temperature may change,
mass and energy give, with ϑ = T′/T̄ and z = θs,

  z(π − ϑ) = μ − π + ϑ/2,  zπ/γ = μ − π − ϑ/2,

and after eliminating ϑ, π/μ = 2(1 + z)/(2 + (3 + 1/γ)z + 2z²/γ) in place of
1/(1 + z). The chamber answers faster: compression heats the gas, and the hot gas
leaves sooner. The critical lag falls. For s from 0.1 to 0.3 it is 0.89 to 0.93
of the table above at γ = 1.14, and 0.82 to 0.89 at γ = 1.25. A12 is thus **not
conservative**, by 7 to 18 %. It is kept because it is the published model whose
lags were fitted to tests. The library can evaluate the stirred chamber through
the same quasi-polynomial, and a test does.

## 8. Roots of a quasi-polynomial

All characteristic functions above have the form

  F(s) = P₀(s) + Σ_j P_j(s)e^{−sτ_j},  deg P_j < deg P₀ = N,  τ_j ≥ 0,

real coefficients p_{jk} (term j, power k). The degree condition makes the delay
equation *retarded*: to the right of any vertical line there are finitely many
roots.

### 8.1 Counting

*Radius.* For Re s ≥ 0, |e^{−sτ}| ≤ 1, so
|F(s) − p_{0N}s^N| ≤ Σ_{k<N}C_k|s|^k with C_k = Σ_j|p_{jk}|. With
ϱ = max_k(C_k/|p_{0N}|)^{1/(N−k)} and |s| ≥ **ℛ = 2ϱ**, the right side over
|p_{0N}s^N| is at most Σ_{i=1}^{N}2^{−i} < 1. All roots with Re s ≥ 0 lie inside
|s| < ℛ, and on the arc F/(p_{0N}s^N) stays in the disc |z − 1| < 1.

*Argument principle.* The number of roots with Re s > 0 is the change of arg F
around the half disc, over 2π. Along the arc from −iℛ to iℛ it is
Nπ + 2ϵ, where ϵ = arg[F(iℛ)/(p_{0N}(iℛ)^N)] ∈ (−π/2, π/2) by the bound above.
Down the axis it is −2Δ, Δ the change of arg F(iω) from ω = 0 to ℛ, by the
symmetry F(s̄) = F̄(s). So

  **number of roots = N/2 + (ϵ − Δ)/π**.

*Following the argument without losing a turn.* A step h along the axis changes F
by at most |F′(iω)|h + ½C(ω+h)h², where

  C(ω) = Σ_jΣ_k|p_{jk}|[k(k−1)ω^{k−2} + 2τ_jkω^{k−1} + τ_j²ω^k] ≥ |F″|

grows with ω. The step that keeps this at ½|F| for a given C is

  h(C) = |F|/(|F′| + √(|F′|² + C|F|)).

Take h₀ = h(C(ω)), at most ℛ − ω, and then **h = h(C(ω + h₀))** ≤ h₀. The new
value of F lies in a disc of half the radius of its distance from the origin, so
the argument changes by at most 30°, and arctan2 of F(new)·F̄(old) is the true
change. The count is a proof up to rounding, not a sampling. (A bound on |F′|
alone would do, but beside a double root at distance d, |F| ∝ d² while |F′| is
bounded by a constant, and the count would need of order 1/d steps. With the
second derivative it needs of order ln(1/d).) If |F| falls below
64ε·Σ|p_{jk}|ω^k a root lies on the line, and that is reported as such. After
10⁶ steps the count gives up; that happens at some hundred thousand roots right of
the line. Right of 0 no physical case has so many, but a line far to the left has:
their number grows like e^{|σ|τ}, and a line should not lie many 1/τ to the left. A
count that is not within 0.1 of a whole number is refused too.

*Other lines.* Roots with Re s > σ: substitute s = σ + z. The coefficients become
those of P_j(σ + z) (Taylor shift by repeated Horner steps) times e^{−στ_j}.

### 8.2 The dominant root

The real part of the rightmost root is the growth rate. Bracket it: if the count
right of 0 is positive, between 0 and ℛ; otherwise go left from 0 in steps that
start at 10⁻³ℛ, or at 1/max τ_j if that is less, and double until the count is
positive. (Roots that a delay makes lie a few 1/τ from the axis even where ℛ is
large.) If all coefficients but the
leading one are zero, ℛ = 0 and the root is 0. Bisect. In every round start
Newton's method, s ← s − F/F′, from the point on the right-hand line where the
first step h(C(ω)) was shortest. It ends when the steps stop shrinking at rounding
level or after 60 of them, and the best point counts only if |F| there is below
64ε times the sum of the absolute values of its terms. A result is accepted if its
real part lies in the bracket within a margin of 10⁻⁹ℛ, and the count to the right
of it, at a distance of that margin, is zero. Otherwise the bisection goes on. If
a root lies on the dividing line, the line at 0.6 of the bracket is tried. The
conjugate with ω ≥ 0 is returned. The answer thus carries its own certificate that
nothing grows faster.

*Double roots.* Near one, F ∝ d² drowns in rounding at d ≈ √ε, so half the digits
are lost by nature. When the bracket is as narrow as the margin, or both dividing
lines report a root, the test is repeated once with the margin √(10³ε)·ℛ, 5·10⁻⁷ℛ
in double precision. The best absorber of §6.2 has exactly such a root. In single
precision the first margin is 10³εℛ.

## 9. The delay equation in time

x′(t) = f(t, x(t), x(t − τ₁), …). Between t and t + h, h ≤ min τ_j, all delayed
values are known, so classical Runge–Kutta applies (method of steps). A value
between the stored points comes from the cubic Hermite polynomial through x and
x′ at both ends, whose error is O(h⁴); the global order stays four if the history
joins the solution without a jump. A zero lag is evaluated at the current stage.
A jump of a delayed quantity at t = 0 arrives inside or at the end of a step at
t = τ_j, where the last stage already sees it. That costs an error of first order
in h, once per lag. It changes the amplitude of the record, not its growth rate.
The start of the chug model below has this jump if a T_i is zero; in the screech
model Ṗ is delayed, which only has a kink. States:

- chug: (π, μ_o, μ_f); for T_i = 0 the flow is not a state but −g_iπ. The start is
  a steady chamber with an instantaneous disturbance of π;
- screech: (P, Ṗ, w, ẇ). The absorber has w with ẅ = P − δẇ − ω_r²w, so that
  κ²s²P/(s² + δs + ω_r²) is κ²ẅ, and
  P̈ = 2G𝒏[Ṗ(t) − Ṗ(t−τ)] − 2DṖ − ω₀²P − κ²ẅ. The start is P given, all else zero,
  after a history of rest. Without an absorber κ = δ = ω_r = 0.

**Reading growth from a record.** Samples of one growing or decaying oscillation
at intervals Δ obey y_{k+1} = 2e^{ςΔ}cos(ωΔ)y_k − e^{2ςΔ}y_{k−1}. The two
coefficients follow from least squares over the record, and
ς = ln(e^{2ςΔ})/(2Δ), ω = arccos(…)/Δ. This uses neither the characteristic
equation nor its roots, so it is an independent check, and it applies to a
measured pressure as well.

## 10. Interface

Quantities in SI units, angles and phases in radians, angular frequencies in
rad/s. **!** marks what can fail: Rust returns `Err(CombustionStabilityError)`,
C++ throws `std::invalid_argument`. "Positive" includes finite. Each Rust module
becomes a C++ header of the same name in CamelCase.

`complex_number` — `ComplexNumber { real, imaginary }` with + − · /, `conjugate`,
`scaled(real)`, `modulus`, `argument` in (−π, π], `exponential`. C++ uses
`std::complex`.

`bessel`
- `bessel_j(m, x)`, `bessel_j_derivative(m, x)`, NaN for |x| > 10⁶ (§2.2)
- `stationary_point(m, nodal_circles)` **!** either above 100 (§2.3)

`acoustic_modes`
- `AcousticMode { longitudinal q, tangential m, radial n }`, `is_transverse()`
- `CylindricalCavity(radius, length, speed_of_sound)` **!** not positive;
  `of_equal_volume(ChamberGeometry, speed_of_sound)`; `cross_section`, `volume`;
  `mode(AcousticMode)` **!** a number above 100; `modes_up_to(frequency in Hz)`
  **!** if it would need one, all modes with 0 < f ≤ limit, ascending
- `CavityMode`: `transverse_root` α, `axial_wavenumber` k_x,
  `transverse_wavenumber` k_r, `angular_frequency`, `frequency` (Hz),
  `axial_fraction` σ, `axial_mean_square` ε, `radial_mean_square` ⟨J²⟩,
  `wall_weight` w, `pressure_shape(r, φ, x)`

`nozzle_admittance`
- `compact_nozzle_admittance(M, γ)` (§3.1)
- `ConvergentNozzle(γ, entrance radius, throat radius, cone half-angle, radius of
  curvature at the throat)` **!** γ ≤ 1, a length not positive, angle outside
  (0, π/2), r_a > R; `of_chamber(ChamberGeometry, γ, radius of curvature)`;
  `entrance_mach`, `length`
- `end_condition(ω ≥ 0, a)` **!** φ_s outside [0, 1000] → `NozzleEnd {
  admittance Y }`, `attenuation()` 𝔯, `reflection_phase()` φ in (−π/2, π/2] (§3.3)
- `longitudinal_end(L_cyl, a, q ≥ 1)` **!** 𝔯 > 1, q = 0 → `LongitudinalEnd {
  angular_frequency, acoustic_length L_a, attenuation }` (§3.4)

`screech`
- `ChamberFlow { mach, heat_capacity_ratio, burning_length }`,
  `CombustionResponse { interaction_index 𝒏, sensitive_lag τ }`
- `ModalStability(CavityMode, ChamberFlow, complex nozzle admittance)` **!** M
  outside (0, 1), γ ≤ 1, ℓ_b outside [0, L], mode (0, 0, 0), D ≤ 0, ω₀ ≤ 0;
  `longitudinal(L_cyl, a, ℓ_b, ConvergentNozzle, q)` **!** also ℓ_b > L_cyl:
  cavity of the nozzle's entrance radius and length L_a, Re Y = 𝔯, Im Y = 0
- `angular_frequency` ω₀ = a√(k_x²+k_r²) − a Im Y/(2εL), `driving_rate` G,
  `damping_rate` D, `minimum_interaction_index`, `most_sensitive_lag`
- `neutral_response(ω > 0, branch j)` **!** → `NeutralResponse { response,
  angular_frequency }` (§5.3)
- `first_order_change(response)` **!** G𝒏(1 − e^{−iω₀τ}) − D; every method that
  takes a response refuses 𝒏 < 0 and τ < 0
- `characteristic(response, optional ModalAbsorber)`: without an absorber P₀ =
  [ω₀², 2D − b, 1], P₁ = [0, b], b = 2G𝒏, delay τ, ascending powers. With one,
  P₀ = [ω₀²ω_r², ω₀²δ + (2D−b)ω_r², ω₀² + ω_r² + (2D−b)δ + κ², 2D − b + δ, 1]
  and P₁ = [0, bω_r², bδ, b]
- `dominant_root(response, absorber)`;
  `simulate(response, absorber, P(0), step, steps)` **!** step above τ > 0 or with
  step·max(ω₀, 2D + b, δ, ω_r, κ) > 1, P(0) not finite; states (P, Ṗ, w, ẇ) of §9

`absorber`
- `effective_opening_length(ℓ ≥ 0, d, open area ratio in [0, 1))` **!**,
  `jet_resistance(𝒦, ρ_a, û)` **!**, `resonant_jet_resistance(𝒦, ρ_a, p̂)` **!**
- `HelmholtzResonator(A, ℓ_e, V, AbsorberGas { density, speed_of_sound }, r)`
  **!**; `tuned(A, ℓ_e, ω, gas, r)` with V = a_a²A/(ℓ_eω²); `angular_frequency`,
  `bandwidth`, `impedance(ω)`
- `QuarterWaveResonator(A, d, gas, r)` **!**, `tuned(A, ω, gas, r)`, the same
  methods, `equivalent_helmholtz()`
- `ModalAbsorber::around_the_face(resonator, count, CavityMode, chamber
  density)` **!** count·A above S, count a divisor of 2m, mode (0, 0, 0):
  `angular_frequency` ω_r,
  `bandwidth` δ, `coupling` κ, `first_order_change(ω)` = −(κ²/2)·iω/(ω_r² − ω² +
  iδω), `best_bandwidth(D)` = 2(κ + D), nothing if D ≤ −κ/2,
  `greatest_added_damping` κ/2

`chug`
- `LiquidFeed { mass_flow, face_pressure, injector_pressure_drop,
  line_pressure_drop, line_inertance }`
- `PropellantLoop(g ≥ 0, T ≥ 0, τ ≥ 0)` **!**; `liquid(LiquidFeed, τ)` **!**;
  `from_manifold(InjectedFluid, stiffness, τ)` **!**: g = −flow_sensitivity, T = 0
- `ChugModel(θ, r, e, oxidizer, fuel)` **!**; `oxidizer_gain`, `fuel_gain`;
  `characteristic()`: P₀ = (1 + θs)(1 + T_os)(1 + T_fs), K_o(1 + T_fs) with delay
  τ_o, K_f(1 + T_os) with delay τ_f; `unstable_root_count()`; `dominant_root()`
- `neutral_common_lag()` **!** K_o or K_f < 0 → nothing if K ≤ 1, else
  `NeutralLag { combustion_lag, angular_frequency }`, by Brent's method for |1 +
  iωθ| − |H(iω)| on [0, √(K² − 1)/θ]; the upper end itself if the difference is
  not positive there. The lags of the two loops are ignored
- `simulate(π(0), step, steps)` **!** step above θ/(1 + |K_o| + |K_f|), a
  positive T or a positive lag, π(0) not finite; states (π, μ_o, μ_f)
- `neutral_lag_ratio(s)` **!** → τ/θ, nothing for s ≥ ½;
  `neutral_stiffness_ratio(τ/θ)` **!** (§7.6)

`delay_characteristic`
- `DelayTerm { delay, coefficients }`; `DelayCharacteristic(undelayed, delayed)`
  **!** degree of the undelayed polynomial below 1, a delayed degree not below
  it, negative delay, not finite; zeros at the top are dropped first
- `value(s)`, `derivative(s)`, `root_radius()`, `roots_right_of(σ)` **!** a root
  on the line, too many steps; `root_near(s)`; `dominant_root()` **!** (§8)

`delay_integration`
- `integrate_delay_equation(history, rate, delays, step, steps)` **!**:
  `history(t)` gives the state for t ≤ 0; `rate(t, state, earlier)` may call
  `earlier(delay)`
- `fit_oscillation(samples, interval)` **!** → growth rate + i·angular frequency

## 11. A Raptor-class chamber, as an example

`raptor_class_example.rs` runs the modules together. **These are not data of an
engine.** The mixture ratio 3.6 is published. Chamber pressure 326.5 bar and
throat area 0.04211 m² are estimates for the class. The rest is assumed:
contraction 2.5, L\* = 1 m, cone 30°, R_c = 1.5R_t, combustion spread evenly
over the first 0.1 m, injector streams as in case B of
`ThrustChamberAndInjector.md` §11.

| Quantity | Value |
|---|---|
| a, γ, c\* from `thermochemistry` | 1254.1 m/s, 1.1355, 1852.5 m/s |
| a with frozen composition | 2.3 % higher |
| M, 2R, L_cyl | 0.2465, 0.3661 m, 0.3211 m |
| 1L, 1T, 2T, 1R | 1553, 2008, 3330, 4178 Hz |
| D of 1T (nozzle 0), of 1L | 1028, 1769 1/s |
| 𝒏_min of 1T (nozzle 0), of 1L | 0.940, 1.239 |
| most sensitive lag of 1T | 0.249 ms |
| L_a of 1L; V_c/S with the rounded throat | 0.404 m; 0.420 m |

- Within pressure-coupled theory the nozzle makes the longitudinal mode the *more*
  stable one. With the compact nozzle and a rigid end 1L would come out at
  1953 Hz.
- [W1] §6.3.3 correlates the sensitive lag of coaxial injectors; its data reach
  17 MPa. Carried far beyond them, to this chamber, it gives about 0.11 ms and 𝒏
  ≈ 0.5. Both say stable, by §5.3 not a proof.
- *Absorbers.* Let 1T be excited with 1.5𝒏_min at its most sensitive lag: it
  grows at 434.9 1/s. Thirty cavities of 14.04 cm³ each, 1 % of the chamber in
  all, with openings of 41.4 mm² and 15 mm effective length and gas of 900 m/s
  (assumed), can add κ/2 = 838 1/s. With δ = 2(κ − growth) = 2484 rad/s the mode
  decays at 73 1/s only; with the lag counted as inertia, m = 1.192 and δ = 2202
  rad/s, at 331 1/s. A scan over δ finds nothing better within 1 %. At δ = 2800
  rad/s the mode grows again.
- *Chug.* d ln c\*/d ln Φ = −0.1644 at Φ = 3.6, oxygen-rich of the best c\*. For
  streams in the ratio 2, one with Φ = 60, the factor of §7.1 is 0.7876. K_o =
  1.485 and K_f = 0.864 exceed 1, so some lag makes the chamber chug: any above
  1.26 ms, with θ = 1.336 ms. That is a stiffness of 0.15 and 0.20 on gas. Hot
  gas jets mix and burn an order of magnitude faster (an estimate): at 0.1 ms
  every disturbance decays within a third of a millisecond.

## 12. The books' examples, as extra checks

- **[W1] §5.5.1**, r = 5.2, c\* = 7920 ft/s, dc\*/dr = −185 ft/s, θ = 0.7 ms,
  fuel drop 0.8p_c: K = 0.894 at an oxidizer drop of 0.5p_c and 1.372 at 0.3p_c.
  Both are reproduced to the digits printed, and so is the critical lag 1.78 ms.
- **Sutton problem 9-1**: D = 0.27 m, L = 0.5 m, 2800 K, 20 kg/kmol, k = 1.2:
  a = 1181.9 m/s, 1T 2565 Hz, 1R 5339 Hz, 1L 1182 Hz between rigid ends. With its
  45° nozzle and throat of 50 mm, 1L is 1082 Hz.
- **Sutton problem 9-5**: cavity 20 mm × 20 mm, slot 1 mm, L + ΔL = 6 mm,
  a = 1050 m/s: 3411 Hz. The length around the chamber and D cancel.
- **Sutton Table 9-3** (Vulcain): f/α = a/(πD) from seven transverse modes lies
  within 1.1 % of 1256 Hz; from the first tangential mode it is 4.8 % higher.
  The book says that the chamber is conical.
- **[W2]**: a chugging engine cured by a smaller fuel drop. Reproduced in kind by
  the closed form of §7.6, not with its numbers.

## 13. Tests

Each follows from the mathematics above. SciPy means values computed outside the
library, with the version named in the test. The Rust tests:

| Subject | Tests |
|---|---|
| Bessel | SciPy values to 10⁻¹⁵; Bessel's equation and both recurrences; parity; roots to 6·10⁻¹⁵; the sign of J_m alternates from root to root and the spacing exceeds 2.69, so none is missed |
| Modes | organ pipe and drum; frequencies of mixed modes add in squares; the shape satisfies the wave equation by differences; **finite volumes converge to the roots of J_m′ at second order**; averages by quadrature; the list of modes is complete |
| Nozzle | compact limit and its quadratic departure; volume at low frequency; echo at high frequency; SciPy to 3·10⁻⁹; scaling; the standing wave −tanh((𝔯 + iφ) …) meets Y; refused inputs |
| Growth | eigenvalues of the discretized flow equations to 2·10⁻⁴ at M = 0.01, and with the nozzle to the errors of §4.5; reflection coefficients; closed forms of 𝒏_min |
| Time lag | neutral responses put a root on the axis; below 𝒏_min no lag is unstable; no lag, no response; first order is the limit for small M |
| Quasi-polynomials | known polynomials; crossings of 1 + s + ke^{−sτ}; Lambert's W (SciPy) to 10⁻¹²; the count right of the dominant root is zero; change of the time unit; double roots to 10⁻⁶; bound on F″; refusals |
| Time domain | order 4 with and without a step that divides the lag; piecewise polynomial solution to 10⁻¹⁴; **growth from the record equals the real part of the dominant root**, chug to 10⁻⁵, screech to 10⁻⁴D, with an absorber to 10⁻³D; **the neutral curve separates growing from decaying records** |
| Chug | balance satisfied by the root; three delay equations discretized with Chebyshev points (NumPy) to 2·10⁻¹²; no lag, no chug; crossings at τ_c + 2πj/ω_c; K ≤ 1; the table of §7.6; [W1]; K_o ≤ 1 + K_f; the stirred chamber of §7.7; gains from the operating point |
| Absorbers | impedance against the motion of the gas in time; exact bandwidth; slot and equivalent cavity; energy lost by the jet; **no other tuning or resistance damps faster**; coupling as volume ratio; discretized delay equation (NumPy) to 10⁻¹¹ |

The C++ twin was written from this note before its author read the Rust. Its tests
take other routes:

| Subject | Tests |
|---|---|
| Bessel | the power series; ΣJ_m² = 1 up to x = 400; the sum of 1/α² over all roots of J_m′ is (m+2)/(4m(m+1)), or 1/8 for m = 0, which fails if one is missed |
| Modes | Weyl's law for the number of modes, with its surface term; frequencies as Rayleigh quotients of the shapes |
| Nozzle | the conservation laws for mass flow and total enthalpy by the implicit midpoint rule in distance; **every standing wave found by a scan of e^{2ikL}(1 + Y)/(1 − Y), which has no half turns to count** |
| Growth | a power series through the burning zone at complex frequency, without expansion in M: limit M → 0 to 3·10⁻⁶; joined to the nozzle, the table of §4.5 |
| Time lag | the lag that solves its own defining integral; the least index by a search along the neutral curve |
| Absorbers | a slot as a ladder of masses and springs; a duct that ends in resonators; the work of the ring on a turned mode; a scan over the bandwidth |
| Chug | **a chamber that is not linearized**: gas law, orifice law, inertia, c\*(r); the record of a chamber with two long lines balances when integrated over time |
| Quasi-polynomials | all roots from Newton's method on a grid, against the count on three lines and the dominant root; products with a known factor |

**Golden tables**, written by the C++ twin and read by the Rust tests:
`combustion_stability_<table>.tsv`. The tolerance is 10⁻¹² for all, because sine,
exponential and power differ between libraries in the last digit and the nozzle
takes some thousand steps. It is relative, or absolute on the scale of the terms
that are subtracted where a result is a difference. Rows with inputs that must be
refused are kept, and both languages must refuse the same ones.

| Table | Rows | Inputs → results | Largest difference |
|---|---|---|---|
| `modes` | 60 | R, L, a, q, m, n → α, f, σ, w, ⟨J²⟩, a value of the shape | 1.0·10⁻¹³ |
| `nozzle` | 80 | γ, R, R_t, β, R_c, ω, a → M, ℓ_n, Y, φ, 𝔯 | 6.8·10⁻¹³ |
| `longitudinal` | 60 | nozzle, L_cyl, a, ℓ_b, q → ω, L_a, 𝔯, G, D | 1.4·10⁻¹⁴ |
| `absorber` | 40 | A, ℓ_e, V, gas, r, ω → ω_r, bandwidth, z of the cavity and of a slot, resistances | 5·10⁻¹⁶ |
| `screech` | 80 | cavity, mode, flow, Y, 𝒏, τ, absorber → G, D, κ, ω₀, count, dominant root | 1.5·10⁻¹⁵ |
| `chug` | 80 | θ, r, e, both loops → K_o, K_f, count, dominant root, τ_c, ω_c | 3.3·10⁻¹⁵ |
| `delay` | 80 | two polynomials and delays, a line → ℛ, two counts, dominant root | 5·10⁻¹⁶ |

## 14. Web sources

- [W1] D. T. Harrje and F. H. Reardon (eds.), *Liquid Propellant Rocket
  Combustion Instability*, NASA SP-194, 1972.
  https://ntrs.nasa.gov/citations/19720026079 (accessed 2026-12-26)
- [W2] L. M. Wenzel and J. R. Szuch, *Analysis of Chugging in
  Liquid-Bipropellant Rocket Engines Using Propellants with Different
  Vaporization Rates*, NASA TN D-3080, 1965.
  https://ntrs.nasa.gov/citations/19650026240 (accessed 2026-12-26)
- [W3] *Liquid Rocket Engine Combustion Stabilization Devices*, NASA SP-8113,
  1974. https://ntrs.nasa.gov/citations/19750020175 (accessed 2026-12-26)

## 15. What is not modeled

- Velocity- and displacement-sensitive combustion, which drives transverse modes
  (§5.3), and any nonlinear effect: triggering, limit cycles, steep waves.
- Drag of drops, which damps ([W1] 4.2.2-23a and 4.2.2-29, term in k), and
  entropy waves, which matter at intermediate frequency.
- Baffles, and combustion that is not uniform over the face.
- The admittance of the nozzle for transverse and mixed modes (§3.2): an input.
- Two-dimensional flow in the nozzle, a rounded corner between cylinder and cone,
  and a damping by the nozzle beyond first order in M (§4.5).
- A temperature that varies along the chamber.
- Lags from drop size and pressure. [W1] §6.2.2 and §6.3.3 have correlations for
  liquid injection up to 17 MPa.
- Line waves, manifold compliance, pumps and structure: feed-system module.
