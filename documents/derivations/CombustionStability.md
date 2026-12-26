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
9e. Page numbers are printed folios. Web sources [W1]–[W4] are listed in §14,
all read 2026-12-25 or 2026-12-26.

## 0. What each source contributes

| Source | What this model takes from it |
|---|---|
| **Sutton** | Types of instability and their frequencies, Table 9-2 (p. 349); frequency = a/wavelength, 9-1 (p. 355); mode naming (L, T, R) and the Vulcain frequencies, Table 9-3 (p. 356); Helmholtz resonator 9-2 (p. 362); remedies. It has no growth rate and no stability limit. |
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
| Sutton p. 355 with Table 9-3 | one speed of sound and one diameter would explain all transverse modes | a/(πD) from seven of the eight modes agrees within 1 %, but the first tangential is 4.8 % too high; the chamber is conical | 12 |
| Sutton p. 361: the nozzle "acts as a main damper for longitudinal" modes | true, but the usual compact-nozzle value is far too small at screech frequency | the real part of the admittance grows ninefold between ωℓ/a = 0 and 1 | 3.2 |
| [W1] §5.5, [W2] | chamber gas at constant temperature | a stirred chamber has a critical lag 10–18 % shorter | 7.7 |
| Practice: Δp ≥ 15–20 % of p_c prevents chug | holds only while the lag is below 0.6–0.9 of the gas residence time | 50 % is needed for safety at every lag | 7.6 |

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
N as an integer.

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
area drops out because ρ̄ūA is constant. The second uses c²·ρ̄′-terms through
(ρ′/ρ̄) = P and p′ = γp̄P. **A4:** the velocity grows linearly along the nozzle,
the classical choice for this problem ([W1] §3.6). A cone has a sharp throat, at
which quasi-one-dimensional flow is singular.

Scale lengths with ℓ_n and speeds with the entrance speed of sound a. With
ξ = 0 at the entrance and 1 at the throat, Ω = ωℓ_n/a and κ = U_t − M:

  U = M + κξ,  U_t² = (2 + (γ−1)M²)/(γ+1),
  C² − U² = ((γ+1)/2)(U_t − U)(U_t + U),  U_t − U = κ(1 − ξ).

Insert e^{iωt}. Continuity gives Uν′ = −iΩP − UP′. In the momentum equation this
leaves a linear relation for P′:

  (C²/U − U)P′ = −iΩ(ν − P) − [2ν − (γ−1)P]κ.

For ζ = ν/P, with Q = P′/P,

  **dζ/dξ = −iΩ/U − (1 + ζ)Q**,
  **Q = −U[iΩ(ζ − 1) + (2ζ − γ + 1)κ]/(C² − U²)**.

*Throat.* C² − U² = 0 there. A finite solution needs the bracket to vanish:

  ζ_t = [iΩ + (γ−1)κ]/[iΩ + 2κ].

Nothing comes back from the supersonic side, so this regular solution is the
right one. Its slope follows from the first-order terms on both sides. With
y = ξ − 1, C² − U² = −(γ+1)U_tκy and the bracket is (iΩ + 2κ)ζ_t′y, so

  ζ_t′ = −(iΩ/U_t)/[1 + (1 + ζ_t)(iΩ + 2κ)/((γ+1)κ)].

*Integration.* A deviation from the regular solution behaves like
(1 − ξ)^{−p}, p = (1 + ζ_t)(iΩ + 2κ)/((γ+1)κ), Re p > 0. It dies out in the
upstream direction, so the integration runs from the throat to the entrance.
With 1 − ξ = δe^η the equation is smooth: dζ/dη = −(1 − ξ)dζ/dξ, from η = 0 to
ln(1/δ). Start: ζ = ζ_t − ζ_t′δ, δ = 10⁻⁴. Its error is O(δ²) and shrinks by a
further factor of about δ on the way. Method: classical Runge–Kutta with
400·max(1, Ω/M) equal steps, rounded up, because Ω/M is the phase in radians
that the slowest wave gains per unit of η at the entrance. Ω/M above 10³ is refused: either ω is in
the wrong unit or the wave is far too short for A3. Then **Y = Mζ(0)**.

*Limits, used as tests.* Ω → 0: ζ_t = (γ−1)/2 and dζ/dξ = 0, so Y → Y₀. The
imaginary part starts as **Im Y → ωV_n/(aS)**, V_n the volume of the converging
part: at low frequency the gas in the nozzle is a spring that takes in
V_n p′/(ρa²). (This is exact for M → 0 only.) Ω → ∞: a wave leaves without echo,
u′/a = P, Y → 1.

| M = 0.25, γ = 1.2: ωℓ_n/a₀ | Re Y | Im Y |
|---|---|---|
| 0 | 0.0250 | 0 |
| 0.25 | 0.0418 | 0.1209 |
| 0.5 | 0.0879 | 0.2282 |
| 1 | 0.2277 | 0.3757 |
| 2 | 0.4961 | 0.4598 |

(a₀ = a√(1 + (γ−1)M²/2), the stagnation speed of sound. Computed with
SciPy 1.18.1, DOP853 at tolerance 10⁻¹⁰, not with the library.) So the compact
value understates the damping of a longitudinal mode by up to an order of
magnitude, and lengthening the converging part is stabilizing, as [W1] §4.2.2.3
says.

**Transverse modes.** A wave that varies across the nozzle does not obey A3.
[W1] §3.6.2 reports from two-dimensional calculations that for purely transverse
modes near ω = ak_r the real part is small and *negative*: the nozzle feeds
them slightly. So the admittance is an input of the stability model. For
transverse and mixed modes take zero unless a calculation or a measurement
exists. Do not use 3.1 or 3.2 for them.

### 3.3 The acoustic length

For plane waves P = cos kx and u′/a = −i sin kx, so Y = −i tan kL. A reactive
end Y = iB gives tan kL = −B, hence

  **ωL_cyl/a + arctan(Im Y(ω)) = qπ**.

The chamber sounds like a closed one of length L_a = qπa/ω = L_cyl +
(a/ω)arctan(Im Y). The left side is −π/2 + arctan < 0 at ωL_cyl/a = (q − ½)π and
positive at (q + ½)π, which brackets the root for Brent's method. For low
frequency L_a → L_cyl + V_n/S, that is V_c/S = L\*/ε_c, the length of the
cylinder that has the volume of the chamber.

The stability model of §4 then uses the length L_a with the real part of Y. How
good that is follows from §4.5.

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
of §3.3. Transverse modes die out in the narrowing nozzle, where the local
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

With the nozzle of §3.2, a chamber L_cyl = 1, ℓ_n = 0.2, a = 1, ℓ_b = 0.2, no
combustion response, first longitudinal mode:

| M | exact s | §3.3 with Re Y | rigid end, compact Y₀ |
|---|---|---|---|
| 0.1 | −0.167 + 2.970i | −0.162 + 2.994i | −0.140 + 3.142i |
| 0.2 | −0.325 + 2.827i | −0.317 + 2.920i | −0.280 + 3.142i |
| 0.3 | −0.466 + 2.658i | −0.470 + 2.863i | −0.419 + 3.142i |

In a short chamber, L_cyl = 0.27, ℓ_n = 0.13, the last column loses 40 % of the
damping and is 11–26 % high in frequency. The method of §3.3 stays within 6 % in
damping and 4 % in frequency up to M = 0.2, and 5 % and 10 % at M = 0.3. **With
a combustion response the net growth rate is a difference, and its relative
error is larger:** up to 8 % at M = 0.2 and 21 % at M = 0.3 for 𝓡 = 1.

## 5. The sensitive time lag

### 5.1 The response

[W1] 4.2.1-1 to 4.2.1-4. A parcel of propellant turns into gas when its
preparation is complete. **A9:** during the last part τ of its wait the rate of
preparation follows the pressure as 1 + 𝒏p′/p̄, and before that not at all. The
parcel burns when ∫_{t−τ(t)}^{t}(1 + 𝒏p′/p̄)dt₁ = τ̄. For small p′,
τ(t) = τ̄ − 𝒏∫_{t−τ̄}^{t}(p′/p̄)dt₁, so dτ/dt = −𝒏[p′(t) − p′(t−τ̄)]/p̄. **A10:** the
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
- *Longitudinal, thin zone, compact nozzle:* (3γ − 1)/(4γ), 0.542.
  Longitudinal modes are the easier ones to excite in this model.

**What the model leaves out** decides real engines. [W1] §6.3.3 reports 𝒏 ≈ 0.5
for coaxial injectors and up to 1 or more for others. Yet transverse modes are
the destructive ones (Sutton p. 352). They are driven also by the velocity along
the drops, which this response does not contain. So a transverse mode that
passes the test 𝒏 < 𝒏_min is not proven stable; one that fails it is suspect.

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

from the plane wave of §3.3 seen from its open end. Near ω_r it acts as a
Helmholtz resonator: equal resonance and equal slope dz/dω = iρ_ad there need
**ℓ_e = d/2 and V = 8Ad/π²**.

*Resistance.* At the amplitudes that matter the gas leaves the opening as a jet
in both directions (Sutton p. 362), and the pressure drop is ½𝒦ρ_a|u|u. Take its
first harmonic: u = û sin ϑ, and the mean of |sin ϑ|sin²ϑ·2 is 8/(3π), so

  **r = 4𝒦ρ_aû/(3π)**.

At resonance û = p̂/r, hence **r = √(4𝒦ρ_ap̂/(3π))**. It is not a constant: it
grows with the square root of the pressure amplitude p̂. 𝒦 is an input. For an
ideal sharp-edged opening the jet dissipates ½ρ(u/C_c)² less the recovered part;
𝒦 = 1/C_d² is a reasonable estimate.

*Bandwidth*, between the frequencies at which |Im z| = r:
Helmholtz ω₂ − ω₁ = **r/(ρ_aℓ_e)** exactly (the reactance equation ρ_aℓ_e(ω² − ω_r²)
= ±rω has positive roots that differ by this). Quarter wave
**(2a_a/d)arctan(r/(ρ_aa_a))**. A short opening makes a broad absorber, which is
why [W3] §2.2.4.4 prefers Helmholtz cavities for bandwidth.

### 6.2 Absorbers on a mode

N openings of area A on the side wall next to the injector face, or in the
corner between them, evenly around the circumference, add −∮P₀u′·n dA to §4.2.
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

*The best absorber of a given volume.* Leave out D and G. The product
(s² + ω₀²)(s² + δs + ω_r²) + κ²s² is

  s⁴ + δs³ + (ω₀² + ω_r² + κ²)s² + δω₀²s + ω₀²ω_r².

Its slowest root decays fastest when both pairs coincide, (s² + 2ηs + ω₀²)² =
s⁴ + 4ηs³ + (4η² + 2ω₀²)s² + 4ηω₀²s + ω₀⁴. Comparing coefficients,

  **ω_r = ω₀,  δ = 2κ,  η = κ/2**.

The sum of the two decay rates is δ/2 in general. Less resistance lowers it; more
decouples the cavity and one pair is damped less. So the damping rate that an
absorber can give a mode is at most half of ω₀ times the square root of the
weighted volume ratio: 1 % of the chamber volume gives η/ω₀ = 0.06 for the first
tangential mode. This is an upper bound for a linear absorber at one amplitude.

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
when a T is zero. The factors add only decaying roots s = −1/T_i, and those only
if K_i = 0. K_o = [1 + ((1+r)/c\*)dc\*/dr]·(r/(1+r))·p/(2Δp_o) is the form of [W1].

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
- With two different lags, more drop is not always better: the propellant with
  the small lag can work against the other one. [W2] found an engine that was
  cured by *reducing* the fuel drop. The root count of §8 covers that case.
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

*Following the argument without losing a turn.* On the axis
|dF/dω| ≤ Λ(ω) = Σ_jΣ_k|p_{jk}|(kω^{k−1} + τ_jω^k), which grows with ω. From ω
take h₀ = ½|F|/Λ(ω) and then **h = ½|F|/Λ(ω + h₀)**. Since h ≤ h₀, F changes by at
most ½|F| over the step. The new value lies in a disc of half the radius of its
distance from the origin, the argument changes by less than 30°, and arctan2 of
F(new)·F̄(old) is the true change. The count is a proof up to rounding, not a
sampling. If |F| falls below 64ε·Σ|p_{jk}|ω^k a root lies on the line, and that is
reported as such.

*Other lines.* Roots with Re s > σ: substitute s = σ + z. The coefficients become
those of P_j(σ + z) (Taylor shift by repeated Horner steps) times e^{−στ_j}.

### 8.2 The dominant root

The real part of the rightmost root is the growth rate. Bracket it: if the count
right of 0 is positive, between 0 and ℛ; otherwise go left from 0 in steps that
start at 10⁻³ℛ and double until the count is positive. Bisect. After every step
start Newton's method, s ← s − F/F′, from the point on the right-hand line where
|F|/Λ, a lower bound for the distance to a root, was least during the count. A
result is accepted if it converged, its real part lies in the bracket within
10⁻⁹ℛ, and the count to the right of it, at a distance of 10⁻⁹ℛ, is zero. Otherwise
the bisection goes on. The conjugate with ω ≥ 0 is returned. The answer thus
carries its own certificate that nothing grows faster.

## 9. The delay equation in time

x′(t) = f(t, x(t), x(t − τ₁), …). Between t and t + h, h ≤ min τ_j, all delayed
values are known, so classical Runge–Kutta applies (method of steps). A value
between the stored points comes from the cubic Hermite polynomial through x and
x′ at both ends, whose error is O(h⁴); the global order stays four. A zero lag is
evaluated at the current stage. States:

- chug: (π, μ_o, μ_f); for T_i = 0 the flow is not a state but −g_iπ. The start is
  a steady chamber with an instantaneous disturbance of π;
- screech: (P, Ṗ) and with an absorber (P, Ṗ, ∫v, v), v̇ + δv + ω_r²∫v = κ²P̂ …
  written out in §10.

**Reading growth from a record.** Samples of one growing or decaying oscillation
at intervals Δ obey y_{k+1} = 2e^{ςΔ}cos(ωΔ)y_k − e^{2ςΔ}y_{k−1}. The two
coefficients follow from least squares over the record, and
ς = ln(e^{2ςΔ})/(2Δ), ω = arccos(…)/Δ. This uses neither the characteristic
equation nor its roots, so it is an independent check, and it applies to a
measured pressure as well.

## 10. Interface

INTERFACE_PLACEHOLDER

## 11. A Raptor-class chamber, as an example

EXAMPLE_PLACEHOLDER

## 12. The books' examples, as extra checks

CHECKS_PLACEHOLDER

## 13. Tests

TESTS_PLACEHOLDER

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
- A temperature that varies along the chamber.
- Lags from drop size and pressure. [W1] §6.2.2 and §6.3.3 have correlations for
  liquid injection up to 17 MPa.
- Line waves, manifold compliance, pumps and structure: feed-system module.
