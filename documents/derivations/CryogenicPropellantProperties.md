# Propellant properties: oxygen, methane, hydrogen and RP-1, each from one thermodynamic potential

**Serves:** tanks (density, vapor pressure), pumps (enthalpy and density along a
compression to 800 bar), cooling channels (methane from 100 K to 900 K), ullage
(warm vapor), and, through the enthalpy datum, the thermochemistry
(`ChemicalEquilibrium.md`).
**Builds on:** `NumericalFoundations.md` §5 (Brent) and §6 (Newton).
**Modules:** Rust `Cosmos/Rust/cosmos_propulsion/src/liquid_engine/propellants/`,
C++ `Cosmos/Source/Propulsion/LiquidRocketEngine/Propellants/`, golden vectors
`Cosmos/Rust/golden/propellants_*.tsv`.

Section 15 is the interface: every name, argument, unit, branch and iteration
rule, so that a twin can be written from this note alone.

Temperatures are in K, pressures absolute in Pa, molar densities in mol/m³,
unless a table says otherwise.

## 0. What the sources give, and where they disagree

| Source | What is used here |
|---|---|
| **Sutton** ch. 7 | Table 7–1 (single values for O₂, CH₄, H₂, RP-1), Table 7–2 (hydrocarbon fuels), Example 7–1, and the statement in §7.3 that parahydrogen is the stable form of the liquid. The chapter gives points and curves, no equation of state. |
| **Humble** App. B, ch. 5 | Table B.1, p. 696: boiling points, densities and one vapor pressure each. Page 267 warns that liquid hydrogen is compressible and that this changes the pump power, but gives no relation. |
| **Repository** `documents/notes/topics/thermodynamics.tex` | The first law as a one-form and the relation between the two heat capacities. Same content as §2, with temperature in energy units there and in kelvin here. |
| **Setzmann and Wagner 1991** | Equation of state of methane: coefficients (Tables 27, 33–35), melting pressure (Eq. 3.7), uncertainties. |
| **Stewart, Jacobsen and Wagner 1991** | Equation of state of oxygen: ideal gas (Eq. 11), Table 4, uncertainties. |
| **Leachman et al. 2009** | Equation of state of parahydrogen: Tables 4 to 6. |
| **Lemmon and Jacobsen 2004** | Viscosity and conductivity of oxygen, Tables I to V. |
| **Sotiriadou et al. 2025; Friend, Ely and Ingham 1989** | Viscosity and conductivity of methane. |
| **Muzny, Huber and Kazakov 2013 with the erratum of 2022; Assael et al. 2011** | Viscosity and conductivity of hydrogen. |
| **Outcalt et al. 2009; NISTIR 6646 (2007); NBS Misc. Publ. 97 (1929)** | Density and viscosity of RP-1; its conductivity and its viscosity under pressure; heat capacity of petroleum oils. |

The two books agree with each other to the digits they print, except for the
vapor pressure of RP-1 at 344 K (2000 Pa in Sutton, 2275 Pa in Humble) and its
freezing point (225 K in Sutton, 229 to 291 K in Humble). They
cannot serve an engine calculation, because a pump at 800 bar and a channel at
600 K are outside every table they have.

Errors found, each checked against a second source:

1. **Sutton, Example 7–1.** A tank of oxygen at 8 atm is said to be at 133 K with
   specific gravity 0.88. Saturated oxygen at 8 atm is at 116.1 K and 0.9986; at
   133 K the vapor pressure is 20.0 atm. The tank that was 60 percent full ends 68.5
   percent full, not 77.4.
2. **Sutton, Table 7–1, vapor pressure of oxygen.** 0.0052 MPa belongs to 69.0 K. At
   the printed 88.7 K it is 0.0865 MPa.
3. **Sutton, Table 7–1, density of oxygen.** Specific gravity 1.23 belongs to 71.5 K;
   at the printed 77.6 K it is 1.202. The viscosity 0.87 cP is quoted at 53.7 K, below
   the melting point of 54.8 K in the same table.
4. **Sutton, Table 7–1, RP-1 at 422 K.** Specific gravity 0.58; the equation fitted to
   the NIST measurements gives 0.708.
5. **Sutton, Tables 7–1 and 7–2, viscosity of RP-1.** 0.75 cP at 289 K and 0.21 cP at
   366 K; the NIST measurements give 1.90 and 0.62.
6. **Friend et al. 1989, Eq. 16.** The factor δσ* outside the vapor region is printed
   11. It must be 1: with 1 the paper's own Table A3 is reproduced (157.4 against
   157.7 mW/(m K) at 150 K and 20 MPa), with 11 the result is 106.3.
7. **Stewart et al. 1991, Eq. 24** (melting line): the last term lacks "T/". With it
   the equation agrees with an independent one within 0.01 MPa (§8).
8. **Outcalt et al. 2009, Table 7:** the labels of the RP-1 Tait parameters are
   shifted by one row. As printed the equation misses the paper's own Table 2 by 268
   percent; with the labels moved up (first number is C, then the three of B(T)) it
   agrees to 0.061 percent.
9. **Muzny et al. 2013:** the factor N_A is missing in the conversion of the second
   viscosity virial coefficient and the exponents have the wrong sign. The authors'
   erratum corrects both; §12.3 has the corrected form.

Items 1 to 3 were checked with CoolProp 8.1.0.

## 1. What is asked, and what answers

| Need | States | Model |
|---|---|---|
| Tank, feed line | liquid, triple point to about 1.3 T_boil, 1 to 10 bar | reference equation |
| Pump | liquid, to 800 bar | reference equation, melting line |
| Cooling channel | methane 100 to 900 K, 50 to 800 bar, across the critical temperature | reference equation |
| Ullage | vapor to 600 K, 1 to 10 bar | reference equation, or the cubic |
| RP-1 | liquid only | Gibbs energy built from a density equation |

There are two equations of state for oxygen, methane and hydrogen behind one
interface:

- a **cubic**, Peng–Robinson with a volume translation (§4). Three constants per
  fluid, explicit roots, good for gases and for methane above 300 K;
- the published **reference equation** (§5), with 32 to 40 terms, which reproduces
  the measurements within their uncertainty.

§13 gives the measured errors of the cubic. In liquid oxygen at 800 bar its sound
speed is 49 percent high; in methane near the critical point its density is 13
percent and its heat capacity 39 percent wrong; for liquid hydrogen its heat
capacity is up to 81 percent wrong. No volume translation can repair this (§4.3). So the
**reference equations are what an engine calculation should use**, and the cubic is
kept for gases, for first guesses and for fluids without a reference equation.

RP-1 is a mixture without a sharp critical point or a published equation of state
that fits here, and it is used only as a liquid. §11 builds its Gibbs energy from
measured density.

| Symbol | Meaning | Unit |
|---|---|---|
| T, p, ρ, ρ̂ | temperature, pressure, mass density, molar density | K, Pa, kg/m³, mol/m³ |
| v = 1/ρ̂ | molar volume | m³/mol |
| M, R | molar mass, gas constant | kg/mol, J/(mol K) |
| a, u, h, s, g | molar Helmholtz energy, internal energy, enthalpy, entropy, Gibbs energy | J/mol, s in J/(mol K) |
| αʳ | residual Helmholtz energy over RT | 1 |
| T_c, p_c, ρ̂_c | critical constants | K, Pa, mol/m³ |
| δ = ρ̂/ρ̂_c, τ = T_c/T | reduced variables of a reference equation | 1 |
| c_v, c_p, w | heat capacities, speed of sound | J/(mol K), m/s |
| η, λ | viscosity, thermal conductivity | Pa s, W/(m K) |
| ′, ″ | saturated liquid, saturated vapor | |

## 2. One function, all properties

**Assumption F1.** The fluid is pure, homogeneous and in local equilibrium. The
composition does not change: no decomposition of the fuel, and no conversion
between ortho- and parahydrogen (§3.3).

For one mole, da = −s dT − p dv. With v = 1/ρ̂,

  da = −s dT + (p/ρ̂²) dρ̂,  so  s = −(∂a/∂T)_ρ̂  and  p = ρ̂² (∂a/∂ρ̂)_T.

So the single function a(T, ρ̂) carries every equilibrium property. Everything below
is a derivative of that one function, so the Maxwell relation
(∂s/∂v)_T = (∂p/∂T)_v holds by construction, as the equality of two mixed
derivatives. Fitting p, h and s separately would not give that, and a cycle
computed with such fits would create or destroy energy.

Split off the ideal gas, exactly:

  a(T, ρ̂) = a°(T, ρ̂) + R T αʳ(T, ρ̂),  αʳ → 0 as ρ̂ → 0.

**The six numbers.** Define two operators that measure logarithmic slopes,

  D = ρ̂ (∂/∂ρ̂)_T,  Θ = −T (∂/∂T)_ρ̂,

and from them

  A00 = αʳ,  A01 = D αʳ,  A02 = D(D − 1) αʳ,
  A10 = Θ αʳ,  A20 = Θ(Θ − 1) αʳ,  A11 = D Θ αʳ.

In the reduced variables these are αʳ, δαʳ_δ, δ²αʳ_δδ, ταʳ_τ, τ²αʳ_ττ and δταʳ_δτ,
because D = δ∂/∂δ and Θ = τ∂/∂τ for *any* reducing constants. So an equation of
state only has to supply six dimensionless numbers, and the rest of this section is
the same for the cubic and for the reference equations.

**Pressure.** p = ρ̂²(∂a/∂ρ̂)_T, and a° contributes ρ̂RT:

  p = ρ̂ R T (1 + A01).

The compressibility factor is Z = 1 + A01.

**Entropy.** −∂(RTαʳ)/∂T = −Rαʳ − RT ∂αʳ/∂T = R(A10 − A00). With s°(T) the
ideal-gas entropy at the pressure p° (§3),

  s = s°(T) − R ln(ρ̂RT/p°) + R(A10 − A00).

**Energy and enthalpy.** u = a + Ts gives u = h° − RT + RT A10, and h = u + p/ρ̂:

  h = h°(T) + RT (A10 + A01).

**Isochoric heat capacity.** c_v = (∂u/∂T)_ρ̂. Since
∂(T A10)/∂T = −∂(T² ∂αʳ/∂T)/∂T = −(T² ∂²αʳ/∂T² + 2T ∂αʳ/∂T) = −A20,

  c_v = c_p° − R − R A20.

**Slopes of the pressure.**

  (∂p/∂ρ̂)_T = RT (1 + 2A01 + A02),  (∂p/∂T)_ρ̂ = ρ̂R (1 + A01 − A11).

The first: ∂/∂ρ̂[ρ̂(1 + A01)] = 1 + A01 + D A01, and D A01 = D²αʳ = A02 + A01.

**Isobaric heat capacity.** From ds = (c_v/T) dT + (∂p/∂T)_v dv at constant p,

  c_p = c_v + T (∂p/∂T)_ρ̂² / (ρ̂² (∂p/∂ρ̂)_T).

**Speed of sound.** w² = (∂p/∂ρ)_s = (c_p/c_v)(∂p/∂ρ)_T, so with ρ = Mρ̂

  w² = (c_p/c_v) (∂p/∂ρ̂)_T / M.

**Fugacity coefficient.** g = h − Ts, and an ideal gas at the same T and p has
g° = h° − Ts° + RT ln(p/p°). The difference is RT ln φ:

  ln φ = A00 + A01 − ln(1 + A01).

**Departures** from the ideal gas at the same T and p, over R or RT:

  (h − h°)/(RT) = A10 + A01,  (s − s_ideal)/R = (h − h°)/(RT) − ln φ,
  (c_v − c_v°)/R = −A20,  (c_p − c_p°)/R = (1 + A01 − A11)²/(1 + 2A01 + A02) − 1 − A20.

**Expansion.** κ_T = 1/(ρ̂ (∂p/∂ρ̂)_T) and α_p = κ_T (∂p/∂T)_ρ̂.

**Stability.** A homogeneous state exists only where (∂p/∂ρ̂)_T > 0 and c_v > 0. The
first fails between the two spinodals, where the formula for w² gives a negative
number. No state of this module lies there (§7).

The module returns mass-specific values: molar value divided by M.

## 3. The ideal gas and the enthalpy datum

### 3.1 Heat capacity from energy levels

A molecule that has a ladder of equally spaced vibrational levels of spacing kθ has
the partition function 1/(1 − e^{−θ/T}); an excited electronic level at kθ whose
degeneracy is w times that of the ground state gives 1 + w e^{−θ/T}. Both are
(1 + w e^{−x})^m with x = θ/T: the oscillator has m = −1, w = −1. So one term,

  ln q = m ln(1 + w e^{−x}),

covers both. From u/(RT) = T d(ln q)/dT, c/R = d(u/R)/dT and s/R = ln q + u/(RT):

  u/(RT) = m w x e^{−x}/(1 + w e^{−x}),
  c/R = m w x² e^{−x}/(1 + w e^{−x})².

(The second is d(u/R)/dT: with y = w e^{−x}, d/dT[θ y/(1 + y)] = (θ²/T²) y/(1 + y)².)

The sources multiply such terms by fitted weights and add powers of T, so

  c_p°(T)/R = c₀ + Σ_k b_k T^{e_k} + Σ_j m_j w_j x_j² e^{−x_j}/(1 + w_j e^{−x_j})².

Integrate, with T in kelvin:

  H(T) = c₀T + Σ b_k T^{e_k+1}/(e_k + 1) + Σ m_j w_j θ_j e^{−x_j}/(1 + w_j e^{−x_j}),
  S(T) = c₀ ln T + Σ b_k T^{e_k}/e_k
     + Σ m_j [ln(1 + w_j e^{−x_j}) + w_j x_j e^{−x_j}/(1 + w_j e^{−x_j})].

No power may have e_k = 0 or −1; the constructor refuses them.

| Fluid | c₀ | powers (b, e) | levels (m, w, θ/K) |
|---|---|---|---|
| O₂ | 3.50042 | (1.06778, −1.5), (0.166961·10⁻⁷, 2) | (−1.01258, −1, 2242.45), (0.944365, 2/3, 11580.4) |
| CH₄ | 4.0016 | none | (−0.008449, −1, 648), (−4.6942, −1, 1957), (−3.4865, −1, 3895), (−1.6572, −1, 5705), (−1.4115, −1, 15080) |
| p-H₂ | 2.5 | none | (−4.30256, −1, 499), (−13.0289, −1, 826.5), (47.7365, −1, 970.8), (−50.0013, −1, 1166.2), (18.6261, −1, 1341.4), (−0.993973, −1, 5395), (−0.536078, −1, 10185) |

Sources: Stewart Eq. 11 (valid 30 to 3000 K), Setzmann Table 27 (60 to 3000 K),
Leachman Table 4 (0 to 1000 K, uncertainty 0.04 percent). Oxygen's second level is the
¹Δ_g state: degeneracy 2 over 3. For parahydrogen the first five terms are a fit to
the rotational levels, which is why some weights are negative; only their sum
has a meaning.

### 3.2 The datum

  **h° = 0 and s° = 0 for the ideal gas of the same species at T₀ = 298.15 K, p° = 101 325 Pa.**

  h°(T) = R[H(T) − H(T₀)],  s°(T) = R[S(T) − S(T₀)].

The heat of formation Δ_fH°(298.15 K) of a compound is defined for exactly this
state. So the enthalpy of a propellant that a combustion calculation needs is

  **H = Δ_fH°(298.15 K) + h(T, p)**,

with no further constant. Check against the liquid propellants that NASA's CEA
assigns (`thermo.inp`), all at the normal boiling point, in J/mol:

| Liquid | T/K | Δ_fH° | h, this note | sum | CEA |
|---|---|---|---|---|---|
| O₂ | 90.17 | 0 | −12 949 | −12 949 | −12 979 |
| CH₄ | 111.643 | −74 600 | −14 615 | −89 215 | −89 233 |
| p-H₂ | 20.27 | −55 | −8 926 | −8 981 | −9 012 |

They agree within 31 J/mol. The −55 J/mol of parahydrogen is explained next.

RP-1 has no gas state here. Its datum is **the liquid at 298.15 K and 0.083 MPa**
(§11), which is the state for which its heat of formation is quoted: CEA has
−24 717.7 J per mole of CH₁.₉₅, or −1768.6 kJ/kg.

### 3.3 Hydrogen: what quantum mechanics does to it

Three effects, all outside a classical equation of state.

**Two species.** The two protons are fermions. Antisymmetry ties the nuclear spin to
the rotation: spin singlet with even J (para), spin triplet with odd J (ortho), so
the statistical weights are

  q_para = Σ_{J even} (2J+1) e^{−J(J+1)θ_r/T},  q_ortho = 3 Σ_{J odd} (2J+1) e^{−J(J+1)θ_r/T},

with θ_r = 85.4 K. At 298 K the equilibrium mixture is 25.1 percent para ("normal
hydrogen" is 25 percent), at 20.3 K it is 99.8 percent para. The lowest ortho level lies
2θ_r above the para ground state, so normal hydrogen cooled without conversion holds

  0.75 · 2θ_r R = 1065 J/mol = 528 kJ/kg

more than parahydrogen, which exceeds the latent heat of 446 kJ/kg. That is why
hydrogen is converted before storage, and why the liquid in a tank is parahydrogen
(Sutton §7.3 says the same). Conversion without a catalyst is slow compared with the
milliseconds that a coolant spends in a channel. So

**Assumption F2.** Hydrogen stays parahydrogen from the tank to the injector.

At 298.15 K the ideal normal gas is 55 J/mol above the ideal para gas (rigid rotor,
levels J(J+1)θ_r). The element reference of thermochemistry is normal hydrogen, so
Δ_fH° of parahydrogen gas is −55 J/mol, which is −27 kJ/kg.

**Zero-point motion.** The size of quantum effects in the translational motion is
measured by the de Boer parameter Λ* = h_P/(σ√(mε)), Planck's constant over molecular
diameter and well depth. With the σ and ε of §12 it is 1.88 for H₂, 0.25 for CH₄
and 0.21 for O₂. Zero-point energy pushes the molecules of hydrogen apart and lowers
its critical temperature, so it does not follow the corresponding-states behavior
that the cubic assumes. Its acentric factor comes out negative, −0.219. Leachman et al. §3 build on the same parameter.

**Consequence.** For hydrogen use the reference equation. Above 150 K the
cubic is within 3.1 percent in density up to 300 bar (§13).

## 4. Peng–Robinson with a volume translation

### 4.1 The potential

  p = RT/(ṽ − b) − 𝒜(T)/𝒟(ṽ),  𝒟(ṽ) = ṽ² + 2bṽ − b²,  ṽ = v + c.

b is the volume of the molecules, 𝒜 their attraction, c the constant **translation**
that corrects the density. Integrate −p dv from the ideal gas at infinite volume.
𝒟 = (ṽ + (1+√2)b)(ṽ + (1−√2)b), so with

  Λ = ln[(ṽ + (1+√2)b)/(ṽ + (1−√2)b)],  Q = 𝒜/(2√2 bRT),

  **αʳ = −ln((ṽ − b)/v) − QΛ.**

Check: dΛ/dṽ = −2√2 b/𝒟, so −∂(RTαʳ)/∂v = RT/(ṽ − b) − RT/v − 𝒜/𝒟, and the ideal part
adds RT/v: that is p.

Slopes, with k = 1 − T𝒜′/𝒜 (so ΘQ = kQ, because Q ∝ 𝒜/T):

  A01 = v/(ṽ − b) − 1 − 𝒜v/(RT𝒟),
  A02 = v²/(ṽ − b)² − 1 − 2𝒜v²(ṽ + b)/(RT𝒟²) − 2A01,
  A10 = −kQΛ,
  A20 = −QΛ T²𝒜″/𝒜,
  A11 = −k𝒜v/(RT𝒟).

For A20: Θ(Θ − 1)Q = T²Q″ + 2TQ′, and Q = const·𝒜/T gives const·T𝒜″.

The code multiplies numerators and denominators by ρ̂, with W = ṽρ̂ = 1 + cρ̂ and β = bρ̂:
v/(ṽ − b) = 1/(W − β), v/𝒟 = ρ̂/(W² + 2βW − β²), and in A01 v/(ṽ − b) − 1 = (β − cρ̂)/(W − β).
Then nothing is infinite at zero density and nothing cancels in a thin gas.

**Temperature function** (Peng and Robinson 1976):

  𝒜(T) = 𝒜_c [1 + m(1 − √(T/T_c))]²,  m = 0.37464 + 1.54226ω − 0.26992ω²,
  𝒜′ = −𝒜_c m [1 + m(1 − √(T/T_c))]/√(TT_c),  𝒜″ = 𝒜_c m(1 + m)/(2T√(TT_c)),

with ω the **acentric factor**, defined by the vapor pressure at 0.7 T_c:
ω = −log₁₀(p_sat(0.7T_c)/p_c) − 1.

### 4.2 The critical constants, exactly

At the critical point ∂p/∂v = ∂²p/∂v² = 0. In units of b, with x = ṽ_c/b and
𝒟 = x² + 2x − 1, eliminating RT between the two conditions gives

  𝒟(3x + 1) = 4(x + 1)²(x − 1), which is x³ − 3x² − 3x − 3 = 0.

Put x = 1 + y: y³ − 6y − 8 = 0, and y = (4+√8)^{1/3} + (4−√8)^{1/3} solves it, because
the product of the two cube roots is 2. So

  x = 1 + (4 + √8)^{1/3} + (4 − √8)^{1/3} = 3.951 373,
  p_c b/(RT_c) = 1/(x − 1) − 𝒟/(2(x + 1)(x − 1)²) = 0.077 796 07,
  p_c 𝒜_c/(RT_c)² = 𝒟²/(2(x + 1)(x − 1)²) · p_c b/(RT_c) = 0.457 235 5,
  Z_c = x p_c b/(RT_c) = 0.307 401.

The module computes these from x, so the critical point of the equation is exactly
(T_c, p_c). Real fluids have Z_c near 0.29 (O₂ 0.288, CH₄ 0.286) and 0.303 for H₂, so the critical
density cannot be right at the same time.

### 4.3 What the translation does, and what it cannot do

For given T and p the root ṽ does not depend on c, so v = ṽ − c moves every phase by
the same volume. From dg = v dp at constant T, g = g(c=0) − cp. Both phases move
alike, so

- the **vapor pressure does not depend on c** (a test), nor does the latent heat,
  because h = g + Ts moves by −cp in both phases;
- **(∂v/∂p)_T and c_p do not change.** So neither can the errors of the cubic in
  compressibility and heat capacity be removed, and since w = v√(−(∂p/∂v)_s) its error in
  the speed of sound remains too. This is why the cubic is not enough for pump-fed
  oxygen.

The constant comes from one measured density, the saturated liquid at the normal
boiling point: c = ṽ_PR(T_b, p_b) − 1/ρ̂′(T_b).

| | ω | T_b/K | ρ̂′(T_b)/(mol/m³) | m | b/(cm³/mol) | c/(cm³/mol) |
|---|---|---|---|---|---|---|
| O₂ | 0.022 177 687 | 90.187 808 | 35 662.966 207 | 0.4087 | 19.827 | −3.172 |
| CH₄ | 0.011 418 311 | 111.667 205 | 26 326.811 491 | 0.3922 | 26.801 | −4.230 |
| p-H₂ | −0.218 603 652 | 20.271 251 | 35 135.075 118 | 0.0246 | 16.570 | −5.652 |

The first three columns are the inputs, with all digits that the module uses, and
p_b = 101 325 Pa. They follow from the reference equations of §5. The gas constant
of the cubic is that of the library, R = 8.314 462 618 J/(mol K).

### 4.4 The cubic and its roots

With z = pṽ/(RT), A = 𝒜p/(RT)², B = bp/(RT):

  z³ − (1 − B)z² + (A − 3B² − 2B)z − (AB − B² − B³) = 0.

Only roots z > B are states. Substitute z = y + (1 − B)/3 to get y³ + Py + W = 0.

- 4P³ + 27W² > 0: one real root,
  y = ∛(−W/2 + √Δ) + ∛(−W/2 − √Δ), Δ = W²/4 + P³/27. To avoid cancellation compute
  the root of larger magnitude first and the other as −P/3 divided by it.
- otherwise three: y_k = 2√(−P/3) cos((θ + 2πk)/3), cos θ = (3W/(2P))√(−3/P), k = 0, 1, 2.

Each root is improved by five Newton steps on the cubic: the root of a cold liquid is
10⁻⁵, and single precision starts with an error of a tenth of it. The compressibility
factor of the translated fluid is Z = z − cp/(RT). With three roots above B, the smallest
is the liquid, the largest the vapor, and the middle one is unstable, since there ∂p/∂v >
0.

### 4.5 The saturation line by equal fugacity

Below T_c the isotherm has a minimum (liquid spinodal, pressure p₁) and a maximum
(vapor spinodal, p₂). They are bracketed by ṽ_c = xb: at ṽ_c the first term of ∂p/∂v,
−RT/(ṽ−b)², shrinks with falling T while the second, 2𝒜(ṽ+b)/𝒟², grows, and they cancel
at T_c, so ∂p/∂v > 0 there for every T < T_c. At ṽ → b and for
ṽ > 2𝒜/(RT) it is negative. So one spinodal lies in (b(1 + 10⁻⁶), xb) and
the other in (xb, 2𝒜/(RT) + 10b), and Brent finds both.

Let F(p) = ln φ_liquid − ln φ_vapor on the two outer roots. From (∂g/∂p)_T = v,

  RT dF/dp = v′ − v″ < 0,

so F is monotonic and has at most one zero. It has one: just above max(p₁, 0) the vapor
has the lower g, just below p₂ the liquid has. As F is nearly linear in ln p, Brent
runs on ln p, between ln p₂ and a lower limit that starts at ln max(p₁, p₂e⁻¹) and
moves down by 1 until F ≥ 0. Three details of rounding: the limits p₁ and p₂ are moved
inward by 8 machine epsilons; if rounding leaves only one root, F counts as +1 when
that root is a vapor (ṽ > xb) and as −1 when it is a liquid; and
ln φ = A00 + Z − 1 − ln Z is evaluated with the root Z itself, because in a cold liquid
Z is 10⁻⁶ and 1 + A01 would lose it.

**Clausius and Clapeyron.** On the line dg′ = dg″, so −s′dT + v′dp = −s″dT + v″dp and
dp_sat/dT = (h″ − h′)/(T(v″ − v′)). The code never uses this, so it is a test.

## 5. The reference equations

Setzmann and Wagner (methane), Schmidt, Stewart and Wagner (oxygen) and Leachman et
al. (parahydrogen) fit αʳ(δ, τ) to all measured properties at once:

  αʳ = Σ n δ^d τ^t e^{−δ^l} + Σ n δ^d τ^t exp[−η(δ − ε)² − β(τ − γ)²].

In the first sum the exponential is present only where l > 0. The second sum
(methane, hydrogen) shapes the critical region.

**The six numbers, term by term.** For a term f of the first kind let
E = d − lδ^l (E = d if l = 0). Then Df = Ef and Θf = tf, because D δ^d = dδ^d and
D e^{−δ^l} = −lδ^l e^{−δ^l}. Since DE = −l²δ^l,

  D(D − 1)f = [E(E − 1) − l²δ^l] f,  Θ(Θ − 1)f = t(t − 1) f,  DΘf = tE f.

For a term of the second kind let E = d − 2ηδ(δ − ε) and F = t − 2βτ(τ − γ). With
DE = −4ηδ² + 2ηδε and the same for ΘF,

  Df = Ef,  Θf = Ff,  DΘf = EF f,
  D(D − 1)f = [E² − d − 2ηδ²] f,  Θ(Θ − 1)f = [F² − t − 2βτ²] f.

Each term is evaluated as n·exp(d ln δ + t ln τ − δ^l), or with the Gaussian
exponent in place of δ^l: one exponential per term. Three terms of methane have d = 0 and
vanish in the gas only through e^{−40}. So d ln δ counts as 0 where d = 0, and the ideal gas,
δ = 0, is a state like any other.

| | O₂ | CH₄ | p-H₂ |
|---|---|---|---|
| T_c / K | 154.581 | 190.564 | 32.938 |
| p_c / MPa | 5.0430 | 4.5992 | 1.2858 |
| ρ̂_c / (mol/m³) | 13 630 | 10 139.128 | 15 538 |
| M / (kg/mol) | 0.031 998 8 | 0.016 042 8 | 0.002 015 88 |
| R / (J/(mol K)) | 8.314 34 | 8.314 51 | 8.314 472 |
| triple point T_t / K | 54.361 | 90.6941 | 13.8033 |
| range of the source | to 300 K, 80 MPa | to 625 K, 1000 MPa | to 1000 K, 2000 MPa |
| range admitted here | to 1000 K, 80 MPa | to 1000 K, 100 MPa | to 1000 K, 100 MPa |
| uncertainty of ρ | 0.1 % | 0.03 % below 12 MPa and 350 K, else 0.03 to 0.15 % | 0.1 % to 250 K and 40 MPa, 1 % above 450 K |
| uncertainty of c_p | 2 % | 1 % | 1 % |
| uncertainty of w | 1 % | 0.03 to 0.3 % | 0.5 % below 100 MPa |

ρ̂_c of methane is 162.66 kg/m³ divided by M, rounded as in the table; the rounded value is
what the module (and CoolProp) uses, in the viscosity of §12.2 too. **Each equation keeps the gas constant it
was fitted with.** Replacing it by the 2019 value would shift the pressure by up to
1.5·10⁻⁵ for nothing.

**Assumption F3.** Oxygen above 300 K and methane above 625 K are extrapolated. At
these temperatures and up to 80 MPa the fluid is a moderately dense gas (ρ̂ below 1.7ρ̂_c
for O₂ and 1.3ρ̂_c for CH₄), the ideal part is valid to 3000 K, and Peng–Robinson, which
has the right second virial behavior, stays within 2 percent in density of the methane
equation from 300 K to 900 K (§13). Setzmann and Wagner report safe extrapolation
far beyond their data. Decomposition of methane is not modeled.

### Oxygen: 32 terms (Stewart Table 4)

| n | d | t | l | n | d | t | l |
|---|---|---|---|---|---|---|---|
| 0.3983768749 | 1 | 0 | 0 | −0.09067701064 | 2 | 5.5 | 2 |
| −1.846157454 | 1 | 1.5 | 0 | −0.03540084206 | 3 | 3 | 2 |
| 0.4183473197 | 1 | 2.5 | 0 | −0.03623278059 | 3 | 7 | 2 |
| 0.02370620711 | 2 | −0.5 | 0 | 0.0132769929 | 5 | 6 | 2 |
| 0.09771730573 | 2 | 1.5 | 0 | −0.0003254111865 | 6 | 8.5 | 2 |
| 0.03017891294 | 2 | 2 | 0 | −0.008313582932 | 7 | 4 | 2 |
| 0.02273353212 | 3 | 0 | 0 | 0.002124570559 | 8 | 6.5 | 2 |
| 0.01357254086 | 3 | 1 | 0 | −0.0008325206232 | 10 | 5.5 | 2 |
| −0.04052698943 | 3 | 2.5 | 0 | −2.626173276e−05 | 2 | 22 | 4 |
| 0.0005454628515 | 6 | 0 | 0 | 0.002599581482 | 3 | 11 | 4 |
| 0.0005113182277 | 7 | 2 | 0 | 0.009984649663 | 3 | 18 | 4 |
| 2.953466883e−07 | 7 | 5 | 0 | 0.002199923153 | 4 | 11 | 4 |
| −8.687645072e−05 | 8 | 2 | 0 | −0.02591350486 | 4 | 23 | 4 |
| −0.2127082589 | 1 | 5 | 2 | −0.1259630848 | 5 | 17 | 4 |
| 0.08735941958 | 1 | 6 | 2 | 0.1478355637 | 5 | 18 | 4 |
| 0.127550919 | 2 | 3.5 | 2 | −0.01011251078 | 5 | 23 | 4 |

### Methane: 36 terms and 4 Gaussian terms (Setzmann Tables 33 to 35)

| n | d | t | l | n | d | t | l |
|---|---|---|---|---|---|---|---|
| 0.04367901028 | 1 | −0.5 | 0 | −0.0306305483 | 5 | 2 | 1 |
| 0.6709236199 | 1 | 0.5 | 0 | −0.02969906708 | 6 | 2 | 1 |
| −1.765577859 | 1 | 1 | 0 | −0.01932040831 | 1 | 5 | 2 |
| 0.8582330241 | 2 | 0.5 | 0 | −0.1105739959 | 2 | 5 | 2 |
| −1.206513052 | 2 | 1 | 0 | 0.09952548995 | 3 | 5 | 2 |
| 0.512046722 | 2 | 1.5 | 0 | 0.008548437825 | 4 | 2 | 2 |
| −0.0004000010791 | 2 | 4.5 | 0 | −0.06150555662 | 4 | 4 | 2 |
| −0.01247842423 | 3 | 0 | 0 | −0.04291792423 | 3 | 12 | 3 |
| 0.03100269701 | 4 | 1 | 0 | −0.0181320729 | 5 | 8 | 3 |
| 0.001754748522 | 4 | 3 | 0 | 0.0344590476 | 5 | 10 | 3 |
| −3.171921605e−06 | 8 | 1 | 0 | −0.00238591945 | 8 | 10 | 3 |
| −2.24034684e−06 | 9 | 3 | 0 | −0.01159094939 | 2 | 10 | 4 |
| 2.947056156e−07 | 10 | 3 | 0 | 0.06641693602 | 3 | 14 | 4 |
| 0.1830487909 | 1 | 0 | 1 | −0.0237154959 | 4 | 12 | 4 |
| 0.1511883679 | 1 | 1 | 1 | −0.03961624905 | 4 | 18 | 4 |
| −0.4289363877 | 1 | 2 | 1 | −0.01387292044 | 4 | 22 | 4 |
| 0.06894002446 | 2 | 0 | 1 | 0.03389489599 | 5 | 18 | 4 |
| −0.01408313996 | 4 | 0 | 1 | −0.002927378753 | 6 | 14 | 4 |

| n | d | t | η | ε | β | γ |
|---|---|---|---|---|---|---|
| 9.324799946e−05 | 2 | 2 | 20 | 1 | 200 | 1.07 |
| −6.287171518 | 0 | 0 | 40 | 1 | 250 | 1.11 |
| 12.71069467 | 0 | 1 | 40 | 1 | 250 | 1.11 |
| −6.423953466 | 0 | 2 | 40 | 1 | 250 | 1.11 |

### Parahydrogen: 9 terms and 5 Gaussian terms (Leachman Tables 5 and 6)

Leachman writes the Gaussian exponent with plus signs and negative coefficients; here
the signs are in the formula and η, β are positive.

| n | d | t | l | n | d | t | l |
|---|---|---|---|---|---|---|---|
| −7.33375 | 1 | 0.6855 | 0 | −1.47078 | 2 | 1.133 | 0 |
| 0.01 | 4 | 1 | 0 | 0.135801 | 3 | 1.386 | 0 |
| 2.60375 | 1 | 1 | 0 | −1.05327 | 1 | 1.619 | 1 |
| 4.66279 | 1 | 0.489 | 0 | 0.328239 | 3 | 1.162 | 1 |
| 0.68239 | 2 | 0.774 | 0 |  |  |  |  |

| n | d | t | η | ε | β | γ |
|---|---|---|---|---|---|---|
| −0.0577833 | 2 | 3.96 | 1.7437 | 1.5487 | 0.194 | 0.8048 |
| 0.0449743 | 1 | 5.276 | 0.5516 | 0.1785 | 0.2019 | 1.5248 |
| 0.0703464 | 3 | 0.99 | 0.0634 | 1.28 | 0.0301 | 0.6648 |
| −0.0401766 | 1 | 6.791 | 2.1341 | 0.6319 | 0.2383 | 0.6832 |
| 0.11951 | 1 | 3.19 | 1.777 | 1.7104 | 0.3253 | 1.493 |

These numbers were taken from the fluid files of CoolProp 8.1.0 and compared with the
tables of the papers.

## 6. The saturation line of a reference equation

Two phases at the same T are in equilibrium when p and g are equal. Divide by the
common factors:

  J(δ) = δ(1 + A01) = p/(ρ̂_c RT),  K(δ) = A00 + A01 + ln δ = [g − terms in T only]/(RT),

  **J(δ′) = J(δ″),  K(δ′) = K(δ″).**

The slopes follow from §2: dJ/dδ = 1 + 2A01 + A02 and dK/dδ = (1/δ) dJ/dδ. The second
is (∂g/∂p)_T = v written in these variables.

**Why not the bracket of §4.5.** Between the saturated densities a reference
equation has several artificial minima and maxima, so its spinodals are no safe
bracket. Newton's method from a good first guess is. The guesses are

  ρ̂′/ρ̂_c = 1 + Σ m θ^q,  ρ̂″/ρ̂_c = exp((T_c/T) Σ m θ^q),  θ = 1 − T/T_c,

which are within 0.8 percent of the solution up to 0.9999 T_c:

| Fluid | density | (m, q) pairs |
|---|---|---|
| O₂ | liquid | (2.39853423, 0.398), (−0.960248973, 0.86), (4.60852196, 1.704), (−4.45990769, 2.122), (1.47562391, 4.266), (−71.130055, 18.786) |
| O₂ | vapor | (−4.04589824, 0.311), (13.3515804, 0.407), (−13.2573949, 0.472), (−0.583992943, 1.701), (−2.39502381, 4.684), (−4.56106261, 16.677) |
| CH₄ | liquid | (1.04594504, 0.309), (1.13748295, 0.502), (0.252678505, 1.402), (−0.15127346, 3.858), (11.3048431, 10.533), (−1807.59491, 19.547) |
| CH₄ | vapor | (−3.258091, 0.392), (24.2789937, 0.606), (−25.2564024, 0.631), (−0.174940672, 1.024), (0.337520972, 2.03), (−2.30996998, 4.077) |
| p-H₂ | liquid | (2.42209314, 0.44), (−0.810575765, 0.833), (5.29244175, 4.399), (−801.409984, 8.501), (965.415839, 8.893), (−2288.92799, 17.08) |
| p-H₂ | vapor | (−5.10239089, 0.533), (15.4726332, 1.001), (−25.5399381, 1.276), (65.897129, 1.876), (−53.5619227, 1.958), (−9.17829111, 19.379) |

Solve with `solve_system_with_jacobian` of `NumericalFoundations.md` §6: unknowns
(δ′, δ″) scaled by their first guesses, residuals (J′ − J″, K′ − K″) scaled by 1,
Jacobian rows (J′_δ, −J″_δ) and (K′_δ, −K″_δ), working precision, at most 60
iterations; a point with a density that is not positive returns NaN. Then

  p_sat = ρ̂″RT(1 + A01″),

from the **vapor**: in the liquid near the triple point 1 + A01 is 10⁻⁶ and the
rounding error of A01 would take six digits.

**Near the critical point** the two solutions merge and the Jacobian becomes singular.
Besides, the critical point of a fitted equation, where (∂p/∂ρ̂)_T and its slope vanish,
is not exactly the published one:

| | T/T_c − 1 | ρ̂/ρ̂_c − 1 | p/p_c − 1 |
|---|---|---|---|
| O₂ | +1.2·10⁻⁴ (0.018 K) | −0.021 | +7·10⁻⁴ |
| CH₄ | +1·10⁻⁸ | +1·10⁻⁶ | +1·10⁻⁷ |
| p-H₂ | −4·10⁻⁶ | −2·10⁻⁴ | −2·10⁻⁵ |

So the module tells the phases apart up to

  T_s = (1 − g) T_c,  g = max(10⁻⁴, 200 ε^{2/3}),

with ε the machine epsilon. In double precision g = 10⁻⁴, which is 0.003 K for hydrogen
and 0.019 K for methane; the saturation line was found at 280 temperatures between 10⁻⁴T_c
and 0.014T_c below T_c for each fluid with either equation. The second expression matters in single precision only
(g = 4.8·10⁻³): the pressure loop between the phases is as deep as θ^{3/2}, and closer to
T_c rounding hides it. §7 says what happens between T_s and T_c.

## 7. Density from T and p, and the choice of the phase

The rule is explicit. For T_t ≤ T, with T_s of §6:

| Case | Phase | Bracket for p(ρ̂) = p |
|---|---|---|
| T ≥ T_c | supercritical | from the smaller of p/(RT) and ρ̂_low(T_c), multiplied or divided by 1.25 until the pressure is enclosed |
| T < T_c, p ≥ p_c | liquid | lower end ρ̂_low(T), upper end multiplied by 1.1 until p(ρ̂) ≥ p |
| T ≤ T_s, p_sat(T) ≤ p < p_c | liquid | lower end ρ̂′(T), upper end as above |
| T ≤ T_s, p < p_sat(T) | vapor | upper end ρ̂″(T), lower end from the smaller of p/(RT) and ρ̂″, divided by 1.25 until p(ρ̂) ≤ p |
| T_s < T < T_c, p ≤ p_sat(T_s) | vapor | upper end ρ̂″(T_s), lower end as above |
| T_s < T < T_c, p_sat(T_s) < p < p_c | refused | error "near the critical point" |

A state with p = p_sat exactly counts as liquid; both phases together are returned by
the saturation functions. The fifth row holds because p_sat rises with T. The sixth
is a window of 0.02 K and 0.07 percent of p_c.

An upper end that grows never jumps past ρ̂_max, where the pressure becomes infinite:
it moves from ρ̂ to min(1.1ρ̂, (ρ̂ + ρ̂_max)/2), or with 1.25 above T_c. For the cubic
ρ̂_max = 1/(b − c), only 9 percent above the density of oxygen at its triple point; for a
reference equation it is infinite. At most 400 steps are taken.

If the root found has (∂p/∂ρ̂)_T ≤ 0 the error "near the critical point" is returned. By the
table in §6 this can happen for oxygen up to 0.018 K above T_c. There its isotherm still
has a loop, at a pressure between p_c and 1.0007p_c. The loop spans less than 3·10⁻⁵ of
the pressure, but within it the answer can lie on either side, and the two sides differ
by up to 14 percent in density.

*Why each bracket holds exactly one root.* A stable homogeneous phase has
(∂p/∂ρ̂)_T > 0, and p is monotonic from zero density to ρ̂″, and from ρ̂′ upward. Above
T_c it is monotonic everywhere, but for the loop of oxygen just described. ρ̂_low is a
density where the pressure is certainly below p_c, so that the second case needs no
saturation calculation, and which is close to ρ̂_c at T_c:

- cubic: ρ̂_low = 1/(xb − c), the critical volume. (∂p/∂T)_v > 0 there, so for T < T_c the
  pressure is below p_c, and from there to the liquid root the isotherm first falls
  and then rises through p once.
- reference: 0.98 times the first guess of §6 for ρ̂′. That is just inside the
  two-phase region, where the pressure is below p_sat.

Brent's method then finds ρ̂ to four units in the last place. The closed-form roots of
§4.4 are a second route for the cubic, and a test compares the two.

## 8. The melting line: a pump can freeze its propellant

The liquid exists only below the melting pressure p_m(T):

  p_m(T) = P₀ + Σ_k A_k (T/T_r)^{c_k}.

| Fluid | T range / K | P₀/Pa | T_r/K | (A/Pa, c) |
|---|---|---|---|---|
| O₂ | all | −267 226 854.0 | 1 | (227 606.348, 1.769) |
| CH₄ | all | p_t(1 − n₁ − n₂) | 90.6941 | (p_t n₁, 1.85), (p_t n₂, 2.1) |
| p-H₂ | below 22 | −21 281 484.395 | 1 | (125 746.643, 1.955) |
| p-H₂ | from 22 | −26 528 911.5 | 1 | (248 578.596, 1.764 739) |

Methane: Setzmann Eq. 3.7, p_t = 11 696 Pa, n₁ = 24 756.8, n₂ = −7366.02. Oxygen and
hydrogen: Younglove 1982, as quoted in the CoolProp 8.1.0 fluid files. **These files
write p₀ + a[(T/T₀)^c − 1]**, so P₀ here is p₀ − a. (A first version of this module had
overlooked the −1; the comparison with CoolProp's own function showed it.)

Checks. For oxygen Watson's equation, Stewart Eq. 24 with the missing T/ restored,

  ln(p_m/146 Pa) = Σ_{i=1}^{4} N_i (T/T_t − 1)^{i/16},  N = −32.463 539, 142.780 11, −147.023 41, 52.001 290,

agrees within 0.01 MPa from 54.5 to 63 K, which is 0.001 K. For methane the newer
equation that CoolProp uses (Abramson 2011) is 0.5 to 0.7 percent lower in pressure, so
its melting point at 800 bar is 0.12 K higher.

At 800 bar the melting temperatures are 63.0 K, **109.7 K** and 31.0 K. So

- methane at 800 bar freezes on a surface colder than 110 K, and liquid oxygen at
  its boiling point is 90 K;
- a loss-free pump would freeze methane that enters below 97 K: from 95 K and 6 bar the
  isentrope reaches 107.6 K at 800 bar. The losses of a real pump prevent it: at an
  efficiency of 0.75 the discharge is at 125.8 K.

`state` returns an error for p > p_m(T). The isentropic end point of §10 is only a
number in a formula and is computed on the liquid surface continued below the
melting line; the state that leaves the pump is checked.

## 9. States from enthalpy and pressure, or entropy and pressure

A coolant gains enthalpy at a pressure that the momentum equation gives, so h and p
are its natural variables. At constant p

  (∂h/∂T)_p = c_p > 0,  (∂s/∂T)_p = c_p/T > 0,

so both are monotonic in T within a phase, and jump up at T_sat. Let y be h or s.

1. p ≥ p_c, or p ≤ p_sat(T_t): one phase. Solve y(T, p) = y on [T_t, T_max].
2. p_sat(T_s) < p < p_c: the boiling point lies between T_s and T_c and is not known.
   If y ≤ y(T_s, p) it is a liquid in [T_t, T_s]; if y ≥ y(T_c, p) it is supercritical, in
   [T_c, T_max]; between them the error "near the critical point" is returned.
3. otherwise find T_sat(p) by Brent on ln(p_sat(T)/p), T in [T_t, T_s]; p_sat rises with T
   by Clausius and Clapeyron.
   - y < y′: liquid, T in [T_t, T_sat];
   - y > y″: vapor, T in [T_sat, T_max];
   - otherwise two phases at T_sat with vapor quality
     **q = (y − y′)/(y″ − y′)**, by mass.

In a mixture h = (1 − q)h′ + qh″, and the specific volume mixes in the same way:
1/ρ = (1 − q)/ρ′ + q/ρ″ (homogeneous equilibrium). Transport properties, heat
capacity and sound speed of a mixture are not defined here, because they depend on
the flow regime; the mixture returns its two saturated phases instead.

The temperature is found by Brent with an absolute tolerance of 10⁻¹² times the upper end
of its interval, so at most 10⁻⁹ K. In every
evaluation the density is solved anew by §7. Before the search y is compared with
y(T_t, p) and y(T_max, p); outside of them the module returns this interval as an error.
Within a phase bracket the phase is prescribed, not looked up, so that rounding at the
saturation temperature cannot flip it.

**A result is checked.** The critical point of a fitted equation is not quite the
published (T_c, p_c): for oxygen it lies 0.018 K and 3.4 kPa above. On an isobar between the
two, step 1 applies, yet h still jumps, by up to 0.20 RT_c. Brent then ends at the jump, at
a state that does not have the h that was asked for. So after the search |y(T, p) − y| must
be below 10⁻⁴ RT for h and 10⁻⁴ R for s (or 10⁴ machine epsilons, if that is more), else the
error "near the critical point" is returned. The uncertainty of T, 10⁻⁹ K, stays below this
limit up to c_p of about 10⁵ R.

## 10. Pump and coolant heating

**Pump.** Steady adiabatic flow, kinetic energy differences left to the caller: the
shaft work per kilogram is h₂ − h₁. The least work for the same p₂ is on the
isentrope, and the **isentropic efficiency** η_s is defined as their ratio:

  h₂ₛ = h(s₁, p₂),  **h₂ = h₁ + (h₂ₛ − h₁)/η_s**,  state 2 = (h₂, p₂).

The states along the compression are obtained by calling the function with the
intermediate pressures and the same η_s. For an incompressible liquid h₂ₛ − h₁ = Δp/ρ₁.
For the propellants (CoolProp 8.1.0; methane and hydrogen partly from the metastable
liquid) the exact value is lower:

| Compression | h₂ₛ − h₁ | Δp/ρ₁ | T₂ at η_s = 1 | T₂ at η_s = 0.75 |
|---|---|---|---|---|
| O₂, 66.7 K, 6 to 800 bar | 61.9 kJ/kg | 63.4 | 74.7 K | 87.8 K |
| CH₄, 95 K, 6 to 800 bar | 172.2 | 178.0 | 107.6 K | 125.8 K |
| p-H₂, 20.3 K, 3 to 800 bar | 924.9 | 1121.5 | 38.9 K | 69.0 K |

So Δp/ρ₁ overstates the work of a hydrogen pump by 21 percent at 800 bar.

**Heating.** A channel or a heat exchanger that adds the heat q per kilogram and ends
at pressure p₂: h₂ = h₁ + q, state 2 = (h₂, p₂), which may be two-phase if p₂ < p_c.

## 11. RP-1: a Gibbs energy from a measured density

### 11.1 Density

**Assumption R1.** RP-1 is one liquid of fixed composition. Real batches differ: the
three samples in NISTIR 6646 differ by up to 0.3 percent in density and 10 percent in
viscosity.

Outcalt et al. (2009) fit 270 to 470 K and up to 40 MPa within 0.1 percent by

  ρ(T, p) = ρ₀(T)/[1 − C ln((p + B(T))/(p₀ + B(T)))],  p₀ = 0.083 MPa,
  ρ₀(T) = β₄ β₅^{−(1 + (1 − T/β₆)^{β₇})},

  β₄ = 287.671 29 kg/m³, β₅ = 0.533 650 16, β₆ = 574.262 84 K, β₇ = 0.628 866 40,
  C = 0.079 635 78,
  B(T)/MPa = 320.026 84 − 285.519 55 T* + 66.068 79 T*²,  T* = T/273.15 K.

The labels of these numbers are shifted in the paper (§0, item 8).

### 11.2 All other properties

g(T, p) with dg = −s dT + v dp is the potential that fits these variables. Integrate v
from p₀. Write ν(T) = 1/ρ₀(T), P = p + B, P₀ = p₀ + B, Π = p − p₀, ℓ = ln(P/P₀):

  v = ν(1 − Cℓ),  W(T, p) = ∫ v dp = ν I,  I = (1 + C)Π − C P ℓ.

(∫ ln(P/P₀) dp = Pℓ − Π.) So g = g₀(T) + W and

  s = s₀(T) − W_T,  h = h₀(T) + W − T W_T,  c_p = c₀(T) − T W_TT.

B depends on T. With ∂ℓ/∂B = 1/P − 1/P₀ = −Π/(PP₀):

  I_B = −C(ℓ − Π/P₀),  I_BB = −C Π²/(P P₀²),
  W_T = ν′I + ν I_B B′,
  W_TT = ν″I + 2ν′ I_B B′ + ν(I_BB B′² + I_B B″).

The derivatives of ν: let X = 1 − T/β₆ and φ = d ln ν/dT = −(ln β₅)(β₇/β₆) X^{β₇−1} (positive,
because ln β₅ < 0). Then

  φ′ = (ln β₅) β₇(β₇ − 1) X^{β₇−2}/β₆²,  ν′ = νφ,  ν″ = ν(φ² + φ′).

And of B: B′ = (−285.519 55 + 2·66.068 79 T*)/273.15, B″ = 2·66.068 79/273.15², in MPa/K and
MPa/K².

Slopes of the volume: v_p = −νC/P, v_T = ν′(1 − Cℓ) + νCB′Π/(PP₀). Then

  (∂p/∂ρ)_T = −v²/v_p,  (∂p/∂T)_ρ = −v_T/v_p,
  c_v = c_p + T v_T²/v_p,  w² = (c_p/c_v)(∂p/∂ρ)_T,  u = h − pv.

All of this is per kilogram, since ρ₀ is a mass density.

### 11.3 Heat capacity at p₀

NISTIR 6646 states that the heat capacity of RP-1 was measured, but does not print it.
**Estimate:** the equation of the U.S. Bureau of Standards for petroleum oils
(Misc. Publ. 97, Eq. 5; 30 oils, 0 to 204 °C, average error below 2 percent, largest
about 4; 5 percent when extrapolated to 400 °C):

  c = (0.388 + 0.000 45 t)/√d  Btu/(lb °F),

with t in °F and d the specific gravity at 60/60 °F. In SI, with 1 Btu/(lb °F) = 4186.8
J/(kg K) and t = 1.8T − 459.67:

  c₀(T) = k(0.181 148 5 + 0.000 81 T),  k = 4186.8/√d,
  d = ρ₀(288.705 6 K)/999.016 = 0.808 793 4 (999.016 kg/m³: water at 60 °F),
  h₀ = k[0.181 148 5 (T − T₀) + 0.000 405 (T² − T₀²)],
  s₀ = k[0.181 148 5 ln(T/T₀) + 0.000 81 (T − T₀)],  T₀ = 298.15 K.

It gives 1968 J/(kg K) at 298 K. Sutton has 0.48 kcal/(kg K) = 2008, 2.0 percent more. A
better check uses no heat capacity at all: Outcalt et al. measured the speed of
sound within 0.1 percent,

  w = 2797.7044 − 6.154 668 5 T + 3.819 581 7·10⁻³ T² m/s (0.083 MPa, 278 to 343 K),

and w from §11.2, which contains c₀, is lower by 2.4 percent at 278 K and by 0.4 percent at
343 K.

### 11.4 Vapor pressure

**Estimate** from Sutton's two points, 2000 Pa at 344 K and 23 000 Pa at 422 K, joined by
the integral of Clausius and Clapeyron for a constant heat of vaporization and an
ideal vapor:

  p_v = exp(20.814 626 − 4545.521/T) Pa.

Checks: 1 atm is reached at 489 K, inside Sutton's boiling range of 460 to 540 K. The
implied heat of vaporization, 4545.5 R/M with M = 0.165 to 0.175 kg/mol, is 216 to 230
kJ/kg; Sutton prints 246. Humble's 2275 Pa at 344 K is 14 percent higher.

### 11.5 Range

T from 250 K to **490 K**, p from p_v(T) to 100 MPa. The measurements cover 270 to 470 K and
end at 40 MPa. The authors advise against going more than 20 K beyond these temperatures;
to higher pressures the equation of Tait may be extended at the cost of accuracy.
Compared with the densities of the NIST surrogate model in Table 10 of NISTIR 6646 (another
batch) it is within 0.4 percent at 300 K and 0.9 at 450 K.

The limit matters more for the heat capacity than for the density, because
(∂c_p/∂p)_T = −T v_TT, and the second derivative ν″ grows without bound as T → β₆ = 574 K,
at every pressure alike. In a real liquid pressure suppresses it. From 540 K the equation
gives c_v < 0 at 74 MPa, a liquid that cannot exist. (A first version of this module
admitted 550 K and returned such states.) How far the range is sound shows in a comparison
with *n*-dodecane, a similar liquid that has a reference equation (CoolProp 8.1.0). The
table has the change from 1 MPa to p, as the ratio of the property at the two pressures, for
the model and for *n*-dodecane:

| T/K | p/MPa | c_p | c_v | w |
|---|---|---|---|---|
| 300 | 100 | 0.987, 0.995 | 0.997, 1.031 | 1.366, 1.345 |
| 400 | 100 | 0.981, 0.979 | 1.004, 1.021 | 1.608, 1.592 |
| 450 | 30 | 0.978, 0.979 | 0.992, 1.004 | 1.317, 1.329 |
| 450 | 100 | 0.949, 0.970 | 0.958, 1.017 | 1.824, 1.795 |
| 490 | 40 | 0.935, 0.967 | 0.919, 1.005 | 1.553, 1.556 |
| 490 | 100 | 0.845, 0.960 | 0.786, 1.015 | 2.119, 2.031 |

So in a pump, and up to 40 MPa in a cooling channel, c_p follows pressure within 3.4
percent. Above 450 K and 40 MPa it is too low, at the corner of the range by 12 percent. The
constructor refuses constants that give c_v ≤ 0 at one of the four corners
(T_min or T_max, p₀ or p_max).

For RP-1 in a hotter channel no sourced equation was found; it would need the surrogate
mixture of NIST or a corresponding-states model on *n*-dodecane. RP-1 decomposes from about
650 K.

## 12. Transport properties

Viscosity and conductivity are not derivatives of a potential. Each correlation has a
dilute-gas part from kinetic theory and a residual part in density,

  η = η₀(T) + η₁(T)ρ̂ + Δη(T, ρ̂),  λ = λ₀(T) + Δλ(T, ρ̂) + Δλ_c(T, ρ̂),

and Δλ_c, the critical enhancement, which is large in a wide region around the
critical point. The viscosity diverges only in the immediate neighborhood of that
point, which is ignored. All are functions of T and ρ̂, so they are
continuous through the supercritical region where a coolant passes from liquid-like to
gas-like.

**Chapman and Enskog.** For a dilute gas of molar mass M in g/mol with collision
diameter σ in nm,

  η₀ = 0.026 695 8 √(M T)/(σ² Ω(T/ε))  μPa s.

### 12.1 Oxygen (Lemmon and Jacobsen 2004)

σ = 0.3428 nm, ε = 118.5 K, M = 31.9988, constant 0.026 695 8,
ln Ω = Σ b_i (ln(T/ε))^i with b = 0.431, −0.4623, 0.084 06, 0.005 341, −0.003 31.

  Δη = Σ N τ^t δ^d e^{−δ^l} μPa s,
  λ₀ = 1.036 η₀/(μPa s) + 6.283 τ^{−0.9} − 4.262 τ^{−0.6} mW/(m K),
  Δλ = Σ N τ^t δ^d e^{−δ^l} mW/(m K),

again without the exponential where l = 0, with τ and δ of §5.

| Δη: N | t | d | l | Δλ: N | t | d | l |
|---|---|---|---|---|---|---|---|
| 17.67 | 0.05 | 1 | 0 | 15.31 | 0 | 1 | 0 |
| 0.4042 | 0 | 5 | 0 | 8.898 | 0 | 3 | 0 |
| 0.000 107 7 | 2.10 | 12 | 0 | −0.7336 | 0.3 | 4 | 0 |
| 0.3510 | 0 | 8 | 1 | 6.728 | 4.3 | 5 | 2 |
| −13.67 | 0.5 | 1 | 2 | −4.374 | 0.5 | 7 | 2 |
| | | | | −0.4747 | 1.8 | 10 | 2 |

Enhancement: §12.4 with Γ = 0.055, ξ₀ = 0.24 nm, 1/q_D = 0.51 nm, T_ref = 309.162 K.
Uncertainty 5 percent.

### 12.2 Methane

**Viscosity** (Sotiriadou et al. 2025), 90.7 to 625 K and to 1000 MPa:

  η₀ = 11.0631 exp(Σ_{i=1}^{8} a_i L^i) μPa s,  L = ln(T/298.15),
  η₁ρ̂ = η₀ B* N_A σ³ ρ̂,  B* = Σ_{i=0}^{6} b_i T*^{−i/4} + b₇T*^{−2.5} + b₈T*^{−5.5},
  T* = T/112.2 K,  σ = 0.4115 nm,
  Δη = ρ_r^{2/3} T_r^{1/2} [ (0.293 514 ρ_r² + 0.923 ρ_r³)/(2.57 + T_r − ρ_r)
     + (0.513 + T_r^{−1.48})(1.653 650 300 856 ρ_r + 4.218 535 015 2 ρ_r²
       − 2.846 307 84 ρ_r³ + 0.775 32 ρ_r⁴) ] μPa s,

with T_r = T/190.564 K and ρ_r = ρ̂/(10 139.128 mol/m³).

a = 0.873 963, −0.117 213, 3.292 56·10⁻⁴, 0.026 509 1, −0.009 116 59, −0.001 650 50,
0.001 788 860, −3.388 60·10⁻⁴.
b = −19.572 881, 219.739 99, −1015.3226, 2471.012 51, −3375.1717, 2491.6597, −787.260 86,
14.085 455, −0.346 641 58.

The pole at ρ_r = 2.57 + T_r lies in the solid. Uncertainty: 0.8 to 2 percent from 1 to 50
MPa, 4 percent above, 3 percent in the liquid.

*Why not the viscosity of Friend et al. (1989).* It is stated for less than 55 MPa. At the
discharge of a pump, 800 bar and 112 to 125 K, it is 24 to 27 percent above the
2025 correlation.

**Conductivity** (Friend et al. 1989), 91 to 700 K and to 100 MPa. This correlation has
its own critical constants, T_F = 190.551 K and ρ̂_F = 10 139 mol/m³; let τ = T_F/T,
δ = ρ̂/ρ̂_F, t = T/174 K:

  η_F = 10.50 √t Σ_{i=1}^{9} C_i t^{(i−1)/3 − 1} μPa s,
  λ₀ = 0.518 26 η_F [3.75 + f(c_p°/R − 2.5)] mW/(m K),  f = 1.458 850 − 0.437 716 2/t,
  Δλ = 6.296 38 [Σ j δ^r τ^s + 1.555 461 2 δ²/δσ] mW/(m K),
  Δλ_c = (91.855/(η τ²)) (1 + A01 − A11)² χ^{0.4681} F mW/(m K),
  χ = 0.286 31 δτ/(1 + 2A01 + A02),
  F = exp{−[2.646 |1 − 1/τ|^{1/2} + 2.678 (1 − δ)² − 0.637 (1 − δ)]}.

C = −3.032 813 828 1, 16.918 880 086, −37.189 364 917, 41.288 861 858, −24.615 921 140,
8.948 843 095 9, −1.873 924 504 2, 0.209 661 013 90, −0.009 657 043 707 4.
(j, r, s): (2.414 920 7, 1, 0), (0.551 663 31, 3, 0), (−0.528 377 34, 4, 0),
(0.073 809 553, 4, 1), (0.244 655 07, 5, 0), (−0.047 613 626, 5, 1).

- The paper's λ₀ contains −f(τ²φ°_ττ + 1.5); τ²φ°_ττ = −c_v°/R = 1 − c_p°/R gives the form
  above. c_p° is that of §3.
- δσ = ρ̂″(T)/ρ̂_F in the vapor below T_F, i.e. for T < T_F and δ < 1, and 1 elsewhere (§0,
  item 6). The code uses the first guess of §6 for ρ̂″; it is within 0.1 percent.
- η in Δλ_c is the viscosity in μPa s, here the 2025 correlation instead of Friend's own.
  That changes λ by up to 1.4 percent next to the critical point, 0.6 percent at 200 K and
  0.2 percent above 220 K. A01, A02 and A11 are
  those of the equation of state of §5. The paper switches to a scaled equation of
  state for |1 − 1/τ| < 0.03 and |1 − δ| < 0.25, because its own equation was poor
  there. The equation of §5 is better, so there is no switch. A state exactly at the
  critical point has no finite conductivity.

Uncertainty: 2 percent, up to 11 percent near the critical point; 10 percent in the
dilute gas below 130 K.

**Above these ranges**, to 1000 K. The authors of the viscosity show that it extrapolates
well to 1500 K. The conductivity above 700 K is extrapolated here, with two checks:

- at 1 atm it is 1.2, 2.6 and 2.5 percent above the kinetic theory of Cantera 3.2.0
  (transport data of GRI-Mech 3.0) at 700, 900 and 1000 K, after −3.8 percent at 300 K;
- the factor by which pressure raises it, λ(T, p)/λ(T, 0), differs from that of the method of
  Chung et al. at 900 K as it does at 600 K, where measurements support it: by −2.5 against
  −4.3 percent at 300 bar, by −6.1 against −5.6 at 800 bar.

**Estimate** from these: 5 percent at 900 K.

### 12.3 Hydrogen

**Viscosity** (Muzny et al. 2013, corrected in 2022), fitted to normal hydrogen, 13.8 to
1000 K and 200 MPa. **Assumption F4:** at given T and ρ̂ the viscosity of parahydrogen is the same.

  η₀ = 0.021 357 √(M T)/(σ² S(T*)) μPa s,  T* = T/30.41,  σ = 0.297 nm,  M = 2.015 88,
  ln S = 0.209 630 − 0.455 274 y + 0.143 602 y² − 0.033 532 5 y³ + 0.002 769 81 y⁴, y = ln T*,
  η₁ρ̂ = η₀ B* N_A σ³ ρ̂,  B* = Σ_{i=0}^{6} b_i T*^{−i},
  b = −0.1870, 2.4871, 3.7151, −11.0972, 9.0965, −3.8292, 0.5166,
  Δη = 6.434 496 73 ρ_r² exp(0.045 633 406 8 T_r + 0.232 797 868/T_r
     + 0.958 326 120 ρ_r²/(0.127 941 189 + T_r) + 0.363 576 595 ρ_r⁶) μPa s,

T_r = T/33.145 K, ρ_r = ρ/(90.909 090 909 kg/m³). The coefficients of Δη were read in the source
code of CoolProp; with them the three check values of the erratum come out to all
printed digits. Uncertainty 4 percent.

**Conductivity** (Assael et al. 2011, parahydrogen), θ = T/32.938, r = ρ/(31.322 743 44 kg/m³):

  λ₀ = Σ_{i=0}^{7} A_i θ^i / Σ_{i=0}^{6} B_i θ^i W/(m K),  Δλ = Σ_{i=1}^{5} (P_i + S_i θ) r^i W/(m K),

A = −1.245, 310.212, −331.004, 246.016, −65.781, 10.826, −0.519 659, 0.014 397 9;
B = 14 230.4, −19 392.2, 15 837.9, −4818.12, 728.639, −35.7365, 1;
P = 0.026 597 5, −0.001 338 26, 0.013 021 9, −0.005 676 78, −9.2338·10⁻⁵;
S = −0.001 217 27, 0.003 666 63, 0.003 887 15, −0.009 210 55, 0.004 007 23.

Enhancement: §12.4 with Γ = 0.052, ξ₀ = 0.15 nm, 1/q_D = 0.50 nm, T_ref = 49.407 K.
Uncertainty: 4 percent to 300 K and 20 MPa, 6 percent from 400 to 1000 K.

### 12.4 The critical enhancement (Olchowy and Sengers, simplified)

Near the critical point density fluctuations of size ξ carry heat by convection. With
the constants R₀ = 1.01, ν = 0.63, γ = 1.2415, k_B = 1.380 649·10⁻²³ J/K,

  Δλ_c = ρ̂ c_p R₀ k_B T/(6πηξ) · (Ω̄ − Ω̄₀) W/(m K),
  Ω̄ = (2/π)[(1 − c_v/c_p) arctan(y) + (c_v/c_p) y],  y = q_D ξ,
  Ω̄₀ = (2/π){1 − exp[−1/(1/y + (yρ̂_c/ρ̂)²/3)]},
  ξ = ξ₀ [Δχ/Γ]^{ν/γ},  Δχ = χ(T) − (T_ref/T) χ(T_ref),  χ(T) = (p_c ρ̂/ρ̂_c²)/(∂p/∂ρ̂)_T,

χ taken at the same density at both temperatures, c_p and c_v molar, η in Pa s. If
Δχ ≤ 0 the enhancement is zero.

### 12.5 RP-1

**Viscosity.** Outcalt et al. give the kinematic viscosity at 0.083 MPa, 293 to 373 K,
within 1.5 percent:

  ν_k = exp(2.170 38/(T* − 0.424 087) − 2.567 15) mm²/s,  T* = T/273.15 K.

**Fitted here** to the 30 points of Table 12 of NISTIR 6646 (295 to 400 K, to 68 MPa),
each divided by its low-pressure value so that the difference between the two batches
drops out:

  η(T, p) = ν_k(T) ρ₀(T) exp{[0.010 972 − 0.001 196 (T − 300)/100](p − p₀)/MPa},

root mean square 1.3 percent, worst 3.4. At 400 K the first formula is already 27 K beyond
its data; compared with that batch its ratio moves from 0.87 at 297 K to 0.94 at 400 K,
so expect 10 percent there and more above.

**Conductivity. Fitted here** to the 425 points below 610 K of Table 10 of NISTIR 6646 (the
radiation-corrected column), ϑ = T/293.15 K:

  λ = 0.114 65 ϑ^{−0.7066} [1 + 0.002 438 7 (p/MPa) ϑ^{1.531}] W/(m K),

root mean square 1.5 percent, worst 3.8. Against 44 points of an independent laboratory
(Akhmedova-Azizova et al. 2009) the mean deviation is −1.8 percent, the worst −8.5.

### 12.6 Why not a general method

The method of Chung et al. (1988) needs only T_c, ρ_c, ω and M. A trial with it, not part
of the module, gave errors against the correlations above of up to 38 percent for the
viscosity of oxygen at 800 bar (90 K), 12 percent for methane, more than a factor of two for
hydrogen, and 22 percent for the conductivity of oxygen near the critical point. The
dedicated correlations are no more work.

## 13. Measured errors

**The reference equations** are the equations CoolProp contains. The Rust module was
compared with CoolProp 8.1.0 at 3000 random states of each fluid, spread over the whole
admitted range and with a third of them near the critical point. The largest
relative differences:

| | ρ | h/(c_pT), s/c_p, c_v, c_p, w |
|---|---|---|
| O₂ | 1·10⁻¹⁴ | 5·10⁻⁶ |
| CH₄ | 2·10⁻¹⁴ | 5·10⁻¹⁴ |
| p-H₂ | 4·10⁻¹⁴ | 2·10⁻¹³ |

(CoolProp writes the ideal gas of oxygen in other terms than Stewart Eq. 11.) So the error
of the module against nature is the uncertainty stated in §5, not more. T returns from
(h, p) and from (s, p) within 3·10⁻¹⁰ K.

**The cubic against the reference equations.** Range of the error in percent; "worst"
names the state of the largest density error. States beyond the melting line are left
out.

*Saturation line* (1000 temperatures per row, from the triple point):

| Fluid | T/T_c | p_sat | ρ′ | ρ″ | h″ − h′ |
|---|---|---|---|---|---|
| O₂ | below 0.60 | +1.1 to +13.1 | −2.5 to +0.1 | +0.9 to +13.1 | −2.4 to −0.6 |
| | 0.60 to 0.80 | +0.4 to +1.1 | −1.4 to +0.1 | +0.3 to +0.9 | −0.6 to 0.0 |
| | 0.80 to 0.95 | +0.5 to +0.7 | −9.0 to −1.4 | +0.7 to +2.5 | −6.3 to −0.1 |
| | 0.95 to 0.99 | +0.2 to +0.6 | −14.4 to −9.0 | +1.3 to +2.5 | −19.8 to −6.3 |
| CH₄ | below 0.60 | +0.7 to +1.4 | −0.6 to 0.0 | +0.3 to +1.2 | −0.2 to +0.2 |
| | 0.60 to 0.80 | +0.6 to +0.7 | −1.8 to 0.0 | +0.2 to +0.8 | −0.1 to +0.4 |
| | 0.80 to 0.95 | +0.7 to +0.8 | −9.6 to −1.8 | +0.8 to +2.6 | −6.8 to −0.1 |
| | 0.95 to 0.99 | +0.2 to +0.7 | −14.9 to −9.6 | +1.1 to +2.6 | −20.4 to −6.8 |
| p-H₂ | below 0.60 | −16.9 to +0.6 | +0.2 to +2.7 | −17.2 to +0.1 | +4.6 to +11.4 |
| | 0.60 to 0.80 | +0.6 to +3.4 | −4.1 to +0.2 | +0.1 to +4.0 | −2.2 to +4.6 |
| | 0.80 to 0.95 | +1.4 to +3.3 | −11.2 to −4.1 | +3.6 to +4.2 | −12.7 to −2.2 |
| | 0.95 to 0.99 | +0.4 to +1.4 | −14.1 to −11.2 | +0.1 to +3.6 | −24.1 to −12.7 |

*One phase* (40 000 random states per row and a local search around the worst; the
extremes near the critical point are narrow, and a grid misses them):

| Fluid, region | ρ | worst at | c_p | w |
|---|---|---|---|---|
| O₂ tank, 55 to 120 K, to 10 bar | −2.5 to +0.2 | 55 K, 10 bar | −7.9 to +4.4 | −12.8 to +33.5 |
| O₂ pump, 60 to 150 K, 100 to 800 bar | −4.4 to +0.9 | 63 K, 800 bar | −10.6 to +7.2 | −11.6 to +49.2 |
| O₂ near critical, 155 to 200 K, 50.5 to 100 bar | −13.7 to +2.7 | 155 K, 52 bar | −48.5 to +16.1 | −8.4 to +42.5 |
| O₂ warm, 200 to 1000 K, 50 to 800 bar | −3.8 to +1.7 | 200 K, 175 bar | −7.0 to +1.0 | −6.9 to +4.5 |
| O₂ ullage, 90 to 600 K, 1 to 10 bar | −0.2 to +0.7 | 147 K, 10 bar | −11.8 to +0.2 | −0.4 to +0.2 |
| CH₄ tank, 91 to 149 K, to 10 bar | −1.4 to 0.0 | 149 K, 10 bar | −1.3 to +6.3 | −11.9 to +11.2 |
| CH₄ pump, 100 to 180 K, 100 to 800 bar | −2.7 to +0.5 | 180 K, 100 bar | −4.4 to +6.1 | −10.8 to +29.6 |
| CH₄ channel, 180 to 300 K, 50 to 100 bar | −13.0 to +2.6 | 192 K, 50 bar | −39.1 to +19.1 | −10.6 to +31.6 |
| CH₄ channel, 180 to 300 K, 150 to 800 bar | −4.9 to +0.9 | 228 K, 150 bar | −5.9 to +4.0 | −9.9 to +6.7 |
| CH₄ channel, 300 to 900 K, 50 to 800 bar | −2.3 to +1.0 | 300 K, 244 bar | −2.9 to +0.8 | −4.9 to +2.0 |
| CH₄ ullage, 112 to 600 K, 1 to 10 bar | −0.4 to +0.7 | 184 K, 10 bar | −12.0 to +0.2 | −0.5 to +0.1 |
| p-H₂ tank, 14 to 30 K, to 10 bar | −8.9 to +2.6 | 30 K, 8.4 bar | +28.3 to +81.1 | +0.9 to +71.4 |
| p-H₂ pump, 20 to 80 K, 100 to 800 bar | −16.8 to −0.5 | 34 K, 800 bar | −8.2 to +70.1 | +3.7 to +116.8 |
| p-H₂ near critical, 33 to 45 K, 13 to 50 bar | −12.6 to +3.9 | 33 K, 13 bar | −57.1 to +15.0 | −1.4 to +21.1 |
| p-H₂ channel, 40 to 900 K, 50 to 300 bar | −9.6 to +2.2 | 42 K, 300 bar | −11.8 to +14.3 | −0.5 to +38.9 |
| p-H₂ gas, 150 to 900 K, 50 to 800 bar | −11.3 to +1.2 | 150 K, 800 bar | −3.7 to +0.5 | −0.4 to +24.2 |
| p-H₂ ullage, 21 to 600 K, 1 to 10 bar | −0.8 to +2.5 | 35 K, 10 bar | −28.6 to +0.1 | −1.5 to +2.5 |

Read as advice: the cubic is good to 3 percent in density and heat capacity for methane
above 300 K and to 1 percent in density for oxygen and methane vapor in an ullage. The
heat capacity of a vapor close to saturation is up to 12 percent low, for hydrogen 29.
It must not be used for the speed of sound in a liquid, for methane between 180 and
300 K below 150 bar, or for liquid hydrogen.

**Transport.** Against the values printed for checking in the papers: oxygen 12 values,
hydrogen viscosity 3, methane viscosity 3, hydrogen conductivity 7, to the digits printed,
except hydrogen at 35 K and 30 kg/m³ (+1.5 percent, because the paper uses another
viscosity in the enhancement). Methane's conductivity agrees with the rounded values of
Friend's Table A3 within 0.4 percent, and within 0.6 at 200 K and 5 MPa (§12.2).

**RP-1.** Density against the authors' own table: 0.061 percent. Speed of sound against their
measurement at 0.083 MPa: 2.4 percent low at 278 K, 0.4 at 343 K. The change of the heat
capacity with pressure: §11.5. Transport: §12.5.

## 14. What is not modeled

- Conversion between ortho- and parahydrogen; heavier isotopes.
- Pressurant gas dissolved in the liquid, and impurities.
- Decomposition: methane at high temperature, RP-1 from about 650 K.
- Metastable states: subcooled vapor, superheated liquid, supercooled liquid.
- Freezing of RP-1; its range starts at 250 K. RP-1 above 490 K (§11.5).
- Transport and sound speed of a two-phase mixture, surface tension.
- The non-classical behavior in the immediate neighborhood of the critical point.

## 15. Interface

Files (Rust module / C++ header): `ideal_gas` / `IdealGas.h`, `residual_helmholtz` /
`ResidualHelmholtz.h`, `peng_robinson` / `PengRobinson.h`, `melting_line` /
`MeltingLine.h`, `fluid_state` / `FluidState.h`, `helmholtz_fluid` / `HelmholtzFluid.h`,
`compressed_liquid` / `CompressedLiquid.h`, `transport` / `Transport.h`, `substances` /
`Substances.h`, `process` / `Process.h`. The errors and the functions that every propellant
has are in `mod.rs`, and in `PropellantError.h` and `Propellant.h`.

All functions take and return SI units, pressures absolute, energies per kilogram, unless
"molar" is in the name.

**Types**

- `IdealGas { constant, powers: [(factor, exponent)], levels: [(multiplicity, weight,
  temperature)] }` with `heat_capacity(T)`, `enthalpy(T)`, `entropy(T)`: c_p°/R, h°/R in K,
  s°/R, all from §3 with the datum of §3.2. Constructor: constant > 0, exponents not 0 or −1,
  level temperatures > 0, weight ≥ −1.
- `ResidualProducts { value, density, density_density, temperature,
  temperature_temperature, density_temperature }` = A00, A01, A02, A10, A20, A11, with
  `compressibility_factor()`, `pressure_density_slope()` = 1 + 2A01 + A02,
  `pressure_temperature_slope()` = 1 + A01 − A11, `fugacity_coefficient_logarithm()`, and the
  four departures of §2: `enthalpy_departure()`, `entropy_departure()`,
  `isochoric_heat_capacity_departure()`, `isobaric_heat_capacity_departure()`.
- A residual model has `gas_constant()`, `critical_temperature()`, `critical_pressure()`,
  `products(T, ρ̂)`, `pressure(T, ρ̂)`, `saturated_molar_densities(T)` → (liquid, vapor),
  `dense_side_molar_density(T)` = ρ̂_low and `highest_molar_density()` = ρ̂_max of §7.
  `saturation_limit()` = T_s/T_c of §6.
- `MultiparameterResidual`: critical constants, R, terms, first guesses (§5, §6). No density
  exponent may be negative.
- `PengRobinson::new(T_c, p_c, ω, c)`; `PengRobinson::matching_liquid_density(T_c, p_c, ω, T, p,
  ρ̂)` finds c as in §4.3. `compressibility_roots(T, p)` → the real roots z − cp/(RT) above
  B − cp/(RT), ascending; `fugacity_coefficient_logarithm(T, ρ̂)`; `vapor_pressure(T)`.
- `MeltingLine { segments: [(lowest temperature, offset, reference temperature, terms)] }`,
  `pressure(T)`: the last segment that starts at or below T.
- `FluidState { phase, temperature, pressure, density, specific_internal_energy,
  specific_enthalpy, specific_entropy, isochoric_heat_capacity, isobaric_heat_capacity,
  speed_of_sound, pressure_density_derivative, pressure_temperature_derivative }`, the last
  two being (∂p/∂ρ)_T in m²/s² and (∂p/∂T)_ρ in Pa/K. `isothermal_compressibility()`,
  `volume_expansivity()`, `require(phase)`.
- `Phase { Liquid, Vapor, Supercritical }`.
- `Saturation { temperature, pressure, liquid, vapor }`, `latent_heat()`.
- `EquilibriumState { SinglePhase(FluidState), TwoPhase { saturation, vapor_quality } }` with
  `temperature()`, `pressure()`, `density()`, `specific_enthalpy()`, `specific_entropy()`,
  `vapor_quality()`, `single_phase()`.
- `FluidLimits { lowest_temperature, highest_temperature, highest_pressure }`, in K and Pa;
  the lowest temperature is the triple point.
- `HelmholtzFluid::new(residual, ideal_gas, melting_line, transport, molar_mass, limits)`,
  molar mass in kg/mol. It computes and keeps p_sat(T_t) and the saturated vapor at T_s, so
  it fails if the equation has no saturation line there.
- `CompressedLiquid::new(constants)`: §11. The constants are β₄ to β₇, C, the three
  coefficients of B and the two of c₀ in powers of T in kelvin and in SI units, p₀, T₀, the
  two of the vapor pressure, and the limits. B(T) and c₀(T) must be positive over the range,
  ρ and c_v at its four corners (§11.5).
  `state_at_enthalpy` and its companions search between the lowest temperature and the
  smaller of the highest and the boiling temperature 4545.5/(20.8146 − ln p).
- `TransportProperties { dynamic_viscosity, thermal_conductivity }` in Pa s and W/(m K),
  `prandtl_number(isobaric_heat_capacity)`.

**Functions of a propellant** (`HelmholtzFluid` and `CompressedLiquid` alike)

| Name | Arguments | Result |
|---|---|---|
| `state` | T, p | the stable phase, §7; error if solid |
| `state_at_enthalpy` | h, p | §9; error if solid |
| `state_at_entropy` | s, p | §9; error if solid |
| `isentropic_enthalpy` | s, p | h(s, p) without the test against the melting line, §10 |
| `vapor_pressure` | T | p_sat |
| `transport_properties` | a `FluidState` | §12 |

`HelmholtzFluid` also has `saturation_at_temperature(T)`, `saturation_at_pressure(p)` and
`melting_pressure(T)`.

**Processes** (§10): `compress(fluid, inlet, outlet_pressure, isentropic_efficiency)` →
`Compression { outlet, enthalpy_rise, isentropic_enthalpy_rise }`, efficiency in (0, 1],
outlet pressure ≥ inlet pressure; `heat(fluid, inlet, heat, outlet_pressure)`, heat in J/kg.
The inlet of `compress` is a `FluidState`, that of `heat` and both outlets are
`EquilibriumState`.

**Substances**: `oxygen()`, `methane()`, `parahydrogen()`, `cubic_oxygen()`,
`cubic_methane()`, `cubic_parahydrogen()`, `rocket_propellant_1()`.

In double precision, on an Apple M5, a `state` takes 3 to 6 μs and an inversion 20 to
60 μs. In single precision all fluids can be constructed as well; the density agrees within
10⁻⁵ in gas and liquid, heat capacity and boiling temperature within 10⁻⁴.

**Errors**: an invalid constant or argument; temperature or pressure outside the range of
the fluid; solid (with the melting pressure); too close to the critical point; below the
vapor pressure (RP-1); a target of h or s out of reach, with the attainable interval; the
wrong phase (`require`); no convergence. In C++ each is a class nested in
`PropellantError<Field>` with the same fields; those about an impossible number derive from
`std::invalid_argument`, the others from `std::runtime_error`.

## 16. Tests that follow

*From the mathematics of §2*, for every model, at states in all phases:

1. The six numbers against central differences of A00 in ln ρ̂ and ln T.
2. Maxwell: (∂s/∂v)_T = (∂p/∂T)_v from differences of `state`.
3. c_p = (∂h/∂T)_p = T(∂s/∂T)_p, c_v = (∂u/∂T)_v by differences; c_p − c_v = Tα_p²/(ρκ_T).
4. Gibbs and Duhem: (∂g/∂p)_T = v and (∂g/∂T)_p = −s.
5. w² = (∂p/∂ρ)_s by differences along an isentrope.
6. Ideal-gas limit: Z → 1, c_p − c_v → R, w² → γRT/M linearly in ρ.

*Critical point and saturation:*

7. At (T_c, ρ̂_c) of the cubic p = p_c and the first two density derivatives vanish; for the
   reference equations the first is small.
8. Equal p and g of the two saturated phases; Clausius and Clapeyron.
9. The vapor pressure and the latent heat of the cubic do not depend on c; ω returns.
10. The closed-form roots of the cubic against Brent; three roots between the spinodals
    only; density and departures against the Peng–Robinson model of Cantera 3.2.0.
11. p_sat(T_sat(p)) = p; a state just above and just below p_sat has the expected phase.

*Inversion and processes:*

12. (T, p) → (h, p) → (T, p) and (s, p) → (T, p) in all phases; a mixture has the quality
    that built it.
13. Work of a compression: ∫ v dp along the isentrope equals h₂ₛ − h₁.
14. A loss-free pump reports methane from 95 K to 800 bar as solid, a real one does not.

*Against independent numbers:*

15. CoolProp 8.1.0 at tank, pump, channel, ullage and saturation states; the errors of the
    cubic within §13.
16. The liquid enthalpies that CEA assigns (§3.2).
17. The check values of the transport papers; hot dilute methane against the kinetic theory
    of Cantera; for RP-1 the tables of Outcalt et al., the measured speed of sound, and
    points of NISTIR 6646.
18. The change of c_p, c_v and w of RP-1 with pressure against *n*-dodecane (§11.5).

*Attempts to break it:*

19. A grid over the whole admitted range of all seven fluids: every state that is returned
    has positive density, c_v, c_p − c_v, compressibility, speed of sound, viscosity and
    conductivity, and nothing is refused except as solid or below the vapor pressure.
20. Rejection: NaN, zero, negative and out-of-range input to every constructor and function;
    limits for RP-1 at which its heat capacity turns negative.
21. In single precision every fluid can be built and agrees with double precision.
22. h or s inside the jump of oxygen (§9) is refused; next to the critical point of every
    fluid a state is found from its own h and s.
23. 561 changes of one sign, operator or constant in the Rust source, one at a time. All that
    matter are caught; those that are not change a first guess, the limit of a bracket or a
    number by less than its last digits.

*The C++ twin, by other routes:*

24. Heat capacity, enthalpy and entropy of the ideal gas from the rotational, vibrational and
    electronic levels of the molecule: 0.3 percent up to 300 K, 1.2 percent when hot, where
    the harmonic oscillator is too stiff.
25. Maxwell's equal areas: ∫ p dv through the loop equals p_sat(v″ − v′), without a fugacity.
26. Enthalpy and entropy along an isotherm from densities alone, (∂h/∂p)_T = v − T(∂v/∂T)_p.
27. A cycle through the two phases does the work of Carnot, (T₂ − T₁)Δs.
28. The second virial coefficient: b − c − 𝒜/(RT) for the cubic, CoolProp for the others. The
    roots of the cubic obey Vieta; equal ω gives equal states in reduced coordinates.
29. Throttled hydrogen warms at room temperature, oxygen and methane cool; w from two
    densities on an isentrope; losses of a pump against ∫ dh/T.
30. Dilute viscosities from Chapman and Enskog with the molecules of `gri30.yaml`, 5 percent.

**Golden vectors.** The C++ writes `propellants_potentials`, `_states`, `_saturation`,
`_inversions` and `_processes`, 1662 rows; the Rust computes them again and must also end in the
same phase or the same error. Largest differences: potentials 3·10⁻¹⁴, states 5·10⁻¹⁴ and within
2 percent of T_c 4·10⁻¹², saturation 1·10⁻¹⁴ and within 2 percent of T_c 2·10⁻¹⁰, inversions
4·10⁻¹³, processes 1·10⁻¹³. They come from the different brackets of two root finders, not from
the equations. At (T_c, p_c)
itself p is flat to third order and rounding leaves ρ open by 2·10⁻⁵.

## 17. Sources

Accessed 2026-12-25 where an address is given.

- G. P. Sutton, O. Biblarz, *Rocket Propulsion Elements*, 9th ed., ch. 7.
- R. W. Humble, G. N. Henry, W. J. Larson, *Space Propulsion Analysis and Design*, p. 267, App. B.
- U. Setzmann, W. Wagner, J. Phys. Chem. Ref. Data 20, 1061 (1991),
  https://srd.nist.gov/jpcrdreprint/1.555898.pdf
- R. B. Stewart, R. T Jacobsen, W. Wagner, J. Phys. Chem. Ref. Data 20, 917 (1991),
  https://srd.nist.gov/jpcrdreprint/1.555897.pdf
- J. W. Leachman et al., J. Phys. Chem. Ref. Data 38, 721 (2009),
  https://srd.nist.gov/jpcrdreprint/1.3160306.pdf
- E. W. Lemmon, R. T Jacobsen, Int. J. Thermophys. 25, 21 (2004), read in the archived copy of
  the NIST page trc.nist.gov/refprop/FAQ/NAO.PDF at web.archive.org
- S. G. Sotiriadou et al., Int. J. Thermophys. 47 (2025), doi 10.1007/s10765-025-03690-7,
  https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12686087/
- D. G. Friend, J. F. Ely, H. Ingham, J. Phys. Chem. Ref. Data 18, 583 (1989),
  https://srd.nist.gov/jpcrdreprint/1.555828.pdf
- C. D. Muzny, M. L. Huber, A. F. Kazakov, J. Chem. Eng. Data 58, 969 (2013), read through its
  erratum, https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=934278
- M. J. Assael et al., J. Phys. Chem. Ref. Data 40, 033101 (2011),
  https://srd.nist.gov/jpcrdreprint/1.3606499.pdf
- S. Outcalt, A. Laesecke, K. Brumback, J. Propulsion Power 25, 1032 (2009),
  https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=832303
- J. W. Magee et al., NISTIR 6646 (2007), https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nistir6646.pdf
- L. Akhmedova-Azizova et al., Energy Fuels 23, 4522 (2009),
  https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=901440
- C. S. Cragoe, NBS Miscellaneous Publication 97 (1929),
  https://nvlpubs.nist.gov/nistpubs/Legacy/MP/nbsmiscellaneouspub97.pdf
- D.-Y. Peng, D. B. Robinson, Ind. Eng. Chem. Fundam. 15, 59 (1976): not available here. The
  critical constants are derived in §4.2, and m(ω) was read in the source of Cantera
  (`PengRobinson.cpp`, https://github.com/Cantera/cantera), which has the same constants.
- I. H. Bell et al., CoolProp 8.1.0, https://github.com/CoolProp/CoolProp: fluid files (first
  guesses of §6, melting lines quoting B. A. Younglove 1982) and `TransportRoutines.cpp`.
- NASA CEA, `thermo.inp`, https://github.com/nasa/CEA
