# Chemical equilibrium and ideal rocket performance, from first principles

**Serves:** what a liquid-propellant chamber burns to and how hot; what an ideal
nozzle makes of it, which is c*, the vacuum impulse and the one constant γ that
`FlightEngine` wants; the gas that drives a turbine; and a map of all this over
mixture ratio and chamber pressure, one point per GPU thread.
**Builds on:** `documents/notes/topics/thermo-equilibrium.tex`, which derives
Σ_j ν_j μ_j = 0, the law of mass action and the Gibbs–Duhem relation;
`thermo-transport.tex`, whose enthalpy per particle is what a stream carries
into a chamber; `NozzlePerformance.md` §2, the nozzle of constant γ. The exit
Mach number of that nozzle is reused from `solid_rocket_motor`.
**Modules:** Rust `cosmos_propulsion::liquid_engine::thermochemistry`, C++
`Propulsion/LiquidRocketEngine/Thermochemistry/`, golden vectors
`Cosmos/Rust/golden/thermochemistry_<table>.tsv`.

Page numbers are printed folios. Sutton = *Rocket Propulsion Elements*, 9th
edition; Humble = *Space Propulsion Analysis and Design*. Web sources carry a
letter, [A] to [G], and are listed in §13.

## 0. What each source contributes

| Source | What this model takes from it |
|---|---|
| **Gordon and McBride** [A], NASA RP-1311 part I | The reduced Newton iteration in the element potentials, Eqs. 2.24–2.28 (p. 7); its step control, Eqs. 3.1 and 3.2 (p. 14), and its start at 3800 K (p. 13); the derivatives of a reacting mixture, Eqs. 2.50–2.74 (pp. 10–12), a check; the throat iteration, Eq. 6.17 (p. 28); the first guess of the exit pressure, Eqs. 6.21 and 6.22 (p. 29); mixtures of reactants, Eqs. 9.1–9.7 (pp. 41–42) |
| **McBride, Zehe and Gordon** [B], NASA/TP-2002-211556 | The form of the species data, Eqs. 1–3 (p. 2); assigned enthalpies, and that neighbouring intervals agree (p. 3); the cryogenic liquids, Table B3 |
| **NASA `thermo.inp`** [C] | The coefficients of 26 gases, graphite and liquid water; the same four liquids |
| **NASA CEA2 reference output** [D] and **`cea` 3.3.4** [E] | Independent answers for rocket problems |
| **Sutton ch. 5** | Entropy of a gas in a mixture, Eq. 5-17; energy and element balances, Eqs. 5-18 and 5-21 (§5.2, pp. 161–166); frozen and shifting flow (§5.3, pp. 166–171); computed performance, Table 5-5, and gas generators, Table 5-10 (§5.5) |
| **Sutton ch. 11** | Delivered impulse of oxygen/hydrogen engines, Table 11-2 (§11.2) |
| **Humble ch. 4** | Equilibrium constants, Table 4.3 (p. 164); the free-energy method, Eqs. 4.45–4.51 (pp. 166–167); the available-heat method, Eqs. 4.52–4.54 (pp. 168–169); advice on frozen flow (pp. 177–178) |
| **Humble App. B** | What its charts assume, molar mass frozen in the chamber and γ frozen at the throat, and what that costs (p. 695). The charts themselves are pictures that the copy read here lacks, so they are not compared |
| **Bossard et al.** [F], **Hernandez et al.** [G] | Measured gas temperatures and c* of oxygen/methane gas generators and preburners |
| **Cantera 3.2.0, GRI-Mech 3.0, CoolProp 8.1.0** | Oracles, for checks only: equilibrium with the same data, finite-rate chemistry, real gases |

*How they present it.* Humble chooses reactions, looks up an equilibrium
constant for each, and guesses the temperature until the heat available equals
the heat required. Sutton names both that way and the minimization of the Gibbs
energy, and says that the second is the one in use. RP-1311 carries the second
out: minimize over the moles of all species, with one Lagrange multiplier per
element. This note solves the same problem by its dual, a maximization over the
multipliers alone. Four things follow. There are at most five unknowns for any
number of species; no set of independent reactions has to be chosen; a trace can
not turn negative; and the function being maximized tells after every step
whether the step was good. Where the sources disagree is collected in §16.

## 1. System, symbols, assumptions

One kilogram of propellant enters a chamber with known atoms and a known
enthalpy, burns at constant pressure, and expands through a nozzle.

| Symbol | Meaning | Unit |
|---|---|---|
| i, j | element (C, H, O, N); gas species | – |
| a_ij | atoms of element i in a molecule of j | – |
| m_i, M_j = Σ_i a_ij m_i | atomic mass; molar mass of a species | kg/mol |
| b_i | atoms of element i in a kilogram of mixture | mol/kg |
| n_j, n = Σ_j n_j, x_j = n_j/n | moles of a gas; of all gas; mole fraction | mol/kg, – |
| n_s | moles of graphite | mol/kg |
| M̄ = Σ_j x_j M_j | molar mass of the gas | kg/mol |
| R | molar gas constant | J/(mol K) |
| T, p, P = p/p° | temperature; pressure; over the standard pressure | K, Pa, – |
| cp_j, h_j, s_j° | standard-state functions of j at T | J/mol, J/(mol K) |
| φ_j = h_j/(RT) − s_j°/R | standard chemical potential over RT; φ_s of graphite | – |
| μ_j | chemical potential in the mixture | J/mol |
| λ_i, π_i = λ_i/(RT) | Lagrange multiplier, element potential | J/mol, – |
| h, s | enthalpy and entropy of the mixture | J/kg, J/(kg K) |
| cp_f, cp | heat capacity, composition fixed or in equilibrium | J/(kg K) |
| α, κ | (∂ln v/∂ln T)_p and −(∂ln v/∂ln p)_T | – |
| γ_s, a | isentropic exponent (∂ln p/∂ln ρ)_s; speed of sound | –, m/s |
| u, M, ε | velocity; Mach number; area over throat area | m/s, – |
| r, r_c | mixture ratio, oxidizer over fuel by mass; that of a core, §8 | – |
| eps | machine epsilon, 2.2·10⁻¹⁶ in double precision | – |

Assumptions, each used where it is named:

- **E1.** The gas is ideal, pv = nRT. §10 measures what that costs.
- **E2.** One temperature for all species and all internal motions.
- **E3.** Reactions reach equilibrium, or stop at a stated point. §5.4, §6.4
  and §8 give the departures.
- **E4.** Solid carbon is pure graphite. It has the temperature and velocity of
  the gas, and its volume is neglected.
- **E5.** Steady one-dimensional flow without friction or heat loss.
- **E6.** The chamber is so wide that the gas in it is at rest. Then p_c is the
  stagnation pressure at the nozzle entrance, as the contract defines it.
  `ThrustChamberAndInjector.md` §4 has the finite contraction.
- **E7.** The mixture is made of the 26 gases of §2.4. No ions, no metals.
- **E8.** Water does not condense. A state reports the activity of liquid water,
  so a caller sees where this fails.

## 2. Species

### 2.1 The polynomials

NASA gives nine numbers per species and temperature interval [B, Eqs. 1–3],

    cp/R  =  a1/T² + a2/T + a3 + a4 T + a5 T² + a6 T³ + a7 T⁴,           (2.1)
    h/RT  = −a1/T² + a2 ln T/T + a3 + a4 T/2 + a5 T²/3 + a6 T³/4
             + a7 T⁴/5 + b1/T,                                           (2.2)
    s°/R  = −a1/(2T²) − a2/T + a3 ln T + a4 T + a5 T²/2 + a6 T³/3
             + a7 T⁴/4 + b2,                                             (2.3)

at the standard pressure p° = 1 bar. (2.2) is (1/RT)∫cp dT and (2.3) is
∫cp/(RT) dT, term by term; b1 and b2 are the constants of integration. b1 is
chosen so that h(298.15 K) is the heat of formation, with the elements in their
natural state at zero. So enthalpies of different species add, and no heat of
reaction appears anywhere: it is the difference of two sums.

The seven functions of T are the same for every species. A mixture computes
them once.

*Gas constant.* NASA's fits are dimensionless and were made with
R = 8.314510 J/(mol K). This module uses the exact CODATA 2018 value,
8.31446261815324, which is 5.7·10⁻⁶ smaller. The equilibrium at a given (T, p)
does not see the difference; enthalpies in joules do. Hence results agree with
NASA's own codes to 10⁻⁵, not better.

*Atomic masses* are those of the data: 12.0107, 1.00794, 15.9994 and
14.0067 g/mol for C, H, O, N.

### 2.2 Closing the gaps between intervals

All gases change polynomial at 1000 K; graphite at 600 and 2000 K. NASA made
neighbouring fits agree there [B, p. 3], but ten printed digits leave gaps: up
to 4.5·10⁻⁸ in cp/R, 1.5·10⁻⁷ in h/RT (ozone) and 3.5·10⁻⁸ in s/R. The fits of
liquid water sum terms a thousand times their result, and at 373.15 K they miss
each other by 5.2·10⁻⁵ in h/RT and 5.8·10⁻⁶ in s/R. The gaps are harmless in
size and not in kind. If the enthalpy of a mixture jumps up by a
hair at 1000 K, an assigned enthalpy inside the jump belongs to no temperature,
and a solver that must meet it to 10⁻¹² never ends. So the table shifts b1 and
b2 of the upper interval of every gas, of graphite and of liquid water,

    b1' = b1 + T_b [ (h/RT)_low − (h/RT)_high ],
    b2' = b2 + (s/R)_low − (s/R)_high       at the boundary T_b,         (2.4)

which leaves cp alone and makes h and s continuous. The gap in cp stays; it only
puts a corner of 10⁻⁸ into h(T).

### 2.3 Range, and why 3500 K is not enough

The fits of the gases run from 200 or 300 K to 6000 K. All 26 together are valid
from 300 K.

GRI-Mech 3.0, the usual choice for methane, stops at 3500 K for every species of
C, H and O that matters. A rocket chamber is hotter:

| T_c, K | 10 bar | 30 | 60 | 100 | 200 | 300 | 330 | 500 | 1000 |
|---|---|---|---|---|---|---|---|---|---|
| CH4, O/F 3.6 | 3303 | 3449 | 3543 | 3612 | 3707 | 3762 | 3775 | 3831 | 3924 |
| H2, O/F 6 | 3260 | 3389 | 3468 | 3524 | 3595 | 3635 | 3644 | 3681 | 3737 |
| RP-1, O/F 2.7 | 3403 | 3562 | 3664 | 3740 | 3843 | 3904 | 3918 | 3978 | 4078 |

Pressure raises the temperature because it holds back dissociation. Beyond its
range a fit is a polynomial of degree four with nothing to hold it. The heat
capacities of GRI-Mech for H2O, CO, CO2, H2, OH and O2, against NASA's:
0.05 % off at 3500 K, 0.3 to 0.5 % at 3762 K, 0.9 to 1.4 % at 4000 K, 4 to 6 %
at 4500 K and 11 to 16 % at 5000 K. In the chamber at 300 bar the damage is
still small, 3766.1 K for 3762.4 K, and most of that comes from the heat of
formation of OH, which has since been lowered by 0.07 RT (x_OH 0.066 against
0.069). But between 3762 and 4500 K the error grows more than tenfold, it gives
no warning, and a solver that starts from 3800 K passes through it. NASA's fits
end where no chemical rocket goes.

### 2.4 Which species, and where the set is too small

All gases of C, H, O and N in `thermo.inp`, some 160 of them, were put into
adiabatic chambers fed with liquid oxygen and methane, hydrogen or RP-1, at
O/F 0.1 to 100 and 0.01 to 1000 bar, graphite allowed. The largest mole
fractions found (Cantera 3.2.0 with these data):

| | | | |
|---|---|---|---|
| O2 0.955 | H2 0.950 | CH4 0.905 | H2O 0.795 |
| graphite 0.505 | CO 0.501 | CO2 0.285 | H 0.124 |
| OH 0.119 | O 0.078 | HO2 1.6·10⁻³ | C2H6 1.4·10⁻³ |
| C2H4 6.1·10⁻⁴ | H2O2 3.7·10⁻⁴ | HCO 1.8·10⁻⁴ | COOH 1.6·10⁻⁴ |
| HCHO 8.2·10⁻⁵ | C2H2 8.0·10⁻⁵ | *CH2CO 7.2·10⁻⁵* | CH3 5.1·10⁻⁵ |
| HCOOH 5.0·10⁻⁵ | O3 3.1·10⁻⁵ | *C3H6 1.6·10⁻⁵* | *C3H8, CH3OH 1.1·10⁻⁵* |

The ones in italics are left out: everything above 10⁻⁴ is in. For chambers with
2 % of nitrogen the set also has N2, NO, N, NO2, NH3 and HCN; the largest
nitrogen compound left out is HNO2 at 4.1·10⁻⁵. Against all 160 gases the set of
26 errs by at most 2.7·10⁻⁵ of the temperature for methane and hydrogen,
9.6·10⁻⁵ for RP-1, and 2·10⁻⁴ of the moles.

**The set is too small** where the temperature is *assigned* and higher than
those propellants reach. Then a gas that was left out passes 10⁻⁴: for methane
from 2000 K at O/F 0.1 to 0.2, 2500 K at 0.3 to 1, 4500 K at 1.5 to 6 and 5000 K
above 8; for RP-1 from 2000 K below O/F 1.2; for hydrogen from 5000 K. The worst
is atomic carbon, 0.32 for RP-1 at O/F 0.1, 0.01 bar and 6000 K, then C2H and
C3. So a hot, sooty, thin gas needs another set. §4.6 says why C, C2 and C3
cannot simply be added.

| | Name | in `thermo.inp` | C H O N | from, K | h(298.15 K), J/mol |
|---|---|---|---|---|---|
| 0 | `Hydrogen` | H2 | 0 2 0 0 | 200 | 0 |
| 1 | `HydrogenAtom` | H | 0 1 0 0 | 200 | 217998.828 |
| 2 | `Oxygen` | O2 | 0 0 2 0 | 200 | 0 |
| 3 | `OxygenAtom` | O | 0 0 1 0 | 200 | 249175.003 |
| 4 | `Ozone` | O3 | 0 0 3 0 | 300 | 141800 |
| 5 | `Hydroxyl` | OH | 0 1 1 0 | 200 | 37278.206 |
| 6 | `Water` | H2O | 0 2 1 0 | 200 | −241826 |
| 7 | `Hydroperoxyl` | HO2 | 0 1 2 0 | 300 | 12020 |
| 8 | `HydrogenPeroxide` | H2O2 | 0 2 2 0 | 300 | −135880 |
| 9 | `CarbonMonoxide` | CO | 1 0 1 0 | 200 | −110535.196 |
| 10 | `CarbonDioxide` | CO2 | 1 0 2 0 | 200 | −393510 |
| 11 | `Methane` | CH4 | 1 4 0 0 | 200 | −74600 |
| 12 | `Methyl` | CH3 | 1 3 0 0 | 200 | 146658.04 |
| 13 | `Acetylene` | C2H2,acetylene | 2 2 0 0 | 300 | 228200 |
| 14 | `Ethylene` | C2H4 | 2 4 0 0 | 200 | 52500 |
| 15 | `Ethane` | C2H6 | 2 6 0 0 | 300 | −83851.544 |
| 16 | `Formyl` | HCO | 1 1 1 0 | 300 | 42397.85 |
| 17 | `Formaldehyde` | HCHO,formaldehy | 1 2 1 0 | 300 | −108580 |
| 18 | `Carboxyl` | COOH | 1 1 2 0 | 300 | −213000 |
| 19 | `FormicAcid` | HCOOH | 1 2 2 0 | 300 | −378570 |
| 20 | `Nitrogen` | N2 | 0 0 0 2 | 200 | 0 |
| 21 | `NitrogenAtom` | N | 0 0 0 1 | 200 | 472680 |
| 22 | `NitricOxide` | NO | 0 0 1 1 | 200 | 91271.31 |
| 23 | `NitrogenDioxide` | NO2 | 0 0 2 1 | 300 | 34193.019 |
| 24 | `Ammonia` | NH3 | 0 3 0 1 | 200 | −45940 |
| 25 | `HydrogenCyanide` | HCN | 1 1 0 1 | 300 | 133082.46 |

The coefficients are in `species.rs` and in [C] under the names of the third
column: intervals 200 (300) to 1000 K and 1000 to 6000 K. Where `thermo.inp` has
an interval above 6000 K it is not used.

### 2.5 Graphite and liquid water

Graphite is `C(gr)`, three intervals to 600, 2000 and 6000 K. Liquid water is
`H2O(L)`, two intervals to 373.15 and 600 K; it never forms here and only gives
the activity of E8. Its data begin at 273.15 K. Only a table without the gases
that begin at 300 K gets below that; there the first interval is extrapolated
and stands for supercooled water.

## 3. What flows in

Equilibrium does not remember where atoms came from. A stream is therefore no
more than its atoms and its enthalpy per kilogram, on the scale of §2.1. The
enthalpy and not the energy, because a stream also does the work pv of pushing
itself in: `thermo-transport.tex` derives this. For a chamber without losses,

    h_c = Σ_k ṁ_k h_k / Σ_k ṁ_k.                                         (3.1)

The kinetic energy of the streams is left out. A caller who wants it adds u²/2
to h_k.

**Liquids.** A liquid at its boiling point has the enthalpy of the gas at
298.15 K less what cooling and condensing took out. NASA assigns it [B, Table
B3; C]:

| Stream | formula | T, K | h, J/mol | CoolProp 8.1.0, J/mol |
|---|---|---|---|---|
| `liquid_oxygen` | O2 | 90.170 | −12979 | −12948 at 90.188 K |
| `liquid_methane` | CH4 | 111.643 | −89233 | −89214 at 111.667 K |
| `liquid_hydrogen` | H2 | 20.270 | −9012 | −8984 (para), −7925 (normal) |
| `rp_1` | CH1.95 | 298.15 | −24717.7 | – |

The CoolProp column is h_l(T_b) − h_ideal(298.15 K) + Δ_f h. NASA's hydrogen is
parahydrogen, which is what a tank holds after conversion. The element at zero
is normal hydrogen, which lies 58 J/mol above parahydrogen at 298.15 K, so the
−8926 J/mol that CoolProp's parahydrogen gives by itself becomes −8984. Normal hydrogen,
liquid but not converted, lies 1.06 kJ/mol higher, or 0.53 MJ per kilogram of
hydrogen. RP-1 is a blend; its formula and enthalpy are NASA's choice of a
typical one.

**Two streams** at mixture ratio r, from [A, Eqs. 9.1–9.7]:

    b_i = (r b_i,o + b_i,f)/(1 + r),   h = (r h_o + h_f)/(1 + r).        (3.2)

**Any other inlet.** A pump and a cooling jacket add enthalpy. A pump adds
∫v dp/η; without losses that is, from the boiling point (CoolProp, kJ/kg):

| to | 300 bar | 600 bar | 800 bar |
|---|---|---|---|
| oxygen | 25.8 | 51.1 | 67.6 |
| methane | 69.5 | 137.3 | 181.5 |

`with_added_enthalpy` takes the number. `gas` gives a species of the table at a
temperature, and `from_state` turns the result of one chamber into the inlet of
the next. When a turbine or a jacket lies between two chambers, the enthalpy it
takes or gives is added on the way. Over the whole engine these cancel, except
for heat lost to the outside: in a closed cycle the main chamber has the
enthalpy of the propellants in the tanks.

## 4. The equilibrium

### 4.1 Its conditions

By E1 the chemical potential of gas j in the mixture is

    μ_j/(RT) = φ_j(T) + ln P + ln x_j,       φ_j = h_j/(RT) − s_j°/R,    (4.1)

and a kilogram of mixture has the Gibbs energy

    G/(RT) = Σ_j n_j (φ_j + ln P + ln x_j) + n_s φ_s.                    (4.2)

At given T and p equilibrium is the minimum of G over all n_j ≥ 0, n_s ≥ 0 that
hold the atoms:

    Σ_j a_ij n_j + δ_iC n_s = b_i       for every element i.             (4.3)

*Conditions.* Differentiate the mixing term: ∂/∂n_j Σ_k n_k ln(n_k/n) = ln x_j +
1 − Σ_k n_k/n = ln x_j. So ∂G/∂n_j = μ_j, which is the Gibbs–Duhem relation at
work. With a multiplier λ_i for each element,

    μ_j = Σ_i a_ij λ_i,     or     ln x_j = Σ_i a_ij π_i − φ_j − ln P.   (4.4)

No gas vanishes at the minimum, because μ_j falls to −∞ with x_j. For graphite
μ_s = λ_C if n_s > 0, and μ_s ≥ λ_C if n_s = 0.

For a balanced reaction, Σ_j ν_j a_ij = 0 for all i, (4.4) gives Σ_j ν_j μ_j = 0
and with (4.1) the law of mass action of `thermo-equilibrium.tex`,

    Π_j x_j^ν_j = P^(−Σν_j) exp(−Σ_j ν_j φ_j).                           (4.5)

Humble's K_p is the exponential on the right with p° = 1 atm.

*They are sufficient.* Along any change δn_j the second derivative of (4.2) is
Σ_j (δn_j)²/n_j − (Σ_j δn_j)²/n, which the Cauchy–Schwarz inequality makes
nonnegative, and zero only for δn_j ∝ n_j. Such a change adds mass and breaks
(4.3). Graphite cannot make up for it, because every gas of the set also holds
H, O or N. So G is strictly convex on the feasible set and has one minimum. A
state that meets (4.3) and (4.4) is that minimum, whatever path led to it.

### 4.2 The dual problem at given T and p

Take any numbers π_i, and let y_j = exp(Σ_i a_ij π_i − φ_j − ln P) and
S = Σ_j y_j. For every feasible composition, by (4.2) and (4.3),

    G/(RT) − Σ_i b_i π_i = n Σ_j x_j ln(x_j/y_j) + n_s (φ_s − π_C).      (4.6)

Gibbs' inequality, Σ_j x_j ln(x_j/y_j) ≥ −ln S, bounds the first term. So if

    S(π) ≤ 1     and     π_C ≤ φ_s,                                      (4.7)

then G/(RT) ≥ Σ_i b_i π_i for all feasible compositions, with equality exactly
when x_j = y_j, S = 1 and n_s (φ_s − π_C) = 0: the conditions of §4.1. Therefore

    min G/(RT)  =  max D(π),     D = Σ_i b_i π_i     subject to (4.7).   (4.8)

ln S is the logarithm of a sum of exponentials of linear functions, which is
convex. So (4.8) maximizes a linear function over a convex set, with four
unknowns at most.

The maximum has S = 1. If S < 1, raise every π_i by t m_i: D rises by
t Σ_i b_i m_i = t, since the mixture weighs a kilogram.

The solver keeps S = 1 at every step. Each iterate is then a point of the dual
problem with proper mole fractions, only the element balances (4.3) are not met
yet, and D may only rise.

### 4.3 Assigned enthalpy or entropy

**Given h and p** (a chamber) equilibrium has the greatest entropy. With
β = 1/T the dual is

    −s_max/R  =  max D_h(π, β),    D_h = Σ_i b_i π_i − h β/R,            (4.9)

subject to (4.7) at the temperature 1/β. *Proof.* Take a state with composition
n, temperature T', enthalpy h and entropy s, and let f(β) = [hβ − s]/R −
G(n, 1/β)/(RT). Because d(Hβ − S)/dβ = H at fixed n and p, f' = [h − H(n, T)]/R.
H rises with T, so f' < 0 for β < 1/T' and f' > 0 for β > 1/T', and f(1/T') = 0.
Thus f ≥ 0, and with (4.8) −s/R ≥ G/(RT) − hβ/R ≥ D_h(π, β) for every feasible
(π, β). Equality holds at equilibrium with β = 1/T'.

*Concavity.* The exponent z_j = Σ_i a_ij π_i − φ_j(β) − ln P is convex in
(π, β), because

    dφ_j/dβ = h_j/R,      d²φ_j/dβ² = −cp_j T²/R < 0.                    (4.10)

The logarithm of a sum of exponentials is convex and rises with each exponent,
so S ≤ 1 is still a convex set; and −φ_s is convex, so π_C ≤ φ_s is one too.

**Given s and p** (a nozzle) equilibrium has the least enthalpy. The natural
variables are T and Λ_i = T π_i:

    h_min/R  =  max D_s(Λ, T),    D_s = Σ_i b_i Λ_i + T s/R,             (4.11)

by the same argument with the roles of h and s exchanged. The set is convex in
(Λ, T): T z_j = Σ_i a_ij Λ_i − T φ_j − T ln P is convex, since d²(Tφ_j)/dT² =
−cp_j/(RT), and T ln Σ_j exp(T z_j/T) is the perspective of a convex function.

So all three problems maximize a linear function over a convex set in at most
five unknowns, and each is solved by the same iteration.

### 4.4 Newton's equations

Let u_i be the change of π_i, or of Λ_i divided by T when s is assigned, and
θ = δT/T. At first order, before S is restored,

    δz_j = Σ_i a_ij u_i + q_j θ,
    q_j = h_j/(RT)                              (h assigned)
    q_j = h_j/(RT) − Σ_i a_ij π_i = s_j/R       (s assigned),            (4.12)

with s_j/R = s_j°/R − ln x_j − ln P. The first line of q_j is −dφ_j/d ln T; the
second has a further −π_i θ from π_i = Λ_i/T.

Shift the potentials by t m_i to bring S back to 1. Let w_j = Σ_i m_i a_ij and
B = Σ_i m_i b_i, the mass of the elements with an unknown potential in a mole of
j and in a kilogram of mixture. Take as moles of gas the number that has this
mass, and collect what that gas holds:

    n = B/Σ_j x_j w_j,    c_i = n Σ_j a_ij x_j,    Q = n Σ_j x_j q_j.    (4.13)

Then Σ_j x_j (δz_j + w_j t) = 0 gives t = −(Σ_i c_i u_i + Q θ)/B, and

    δ ln x_j = Σ_i d_ij u_i + (q_j − w_j Q/B) θ,
    d_ij = a_ij − w_j c_i/B.                                             (4.14)

*Slope of the dual.* D changes by Σ_i b_i (u_i + t m_i) = Σ_i (b_i − c_i) u_i −
Qθ. The enthalpy term −h/(RT) adds hθ/(RT); the entropy term, after division by
T, adds sθ/R. So the slope is

    r_i = b_i − c_i,      E = h/(RT) − Q   or   E = s/R − Q:             (4.15)

the atoms the gas still lacks, and the enthalpy or entropy.

*Curvature.* On the surface S = 1 the value of D equals D − n ln S. With n from
(4.13) the derivative of this along m vanishes, so its second derivative along
the surface is −n times that of ln S. The latter is the variance of δ ln x_j,
whose mean is zero, plus the mean of the second derivatives of z_j, which by
(4.10) is cp_j θ²/R. With d_θj = q_j − w_j Q/B for the thermal row,

    H_kl = Σ_j n_j d_kj d_lj     (k, l over elements and θ),
    H_θθ  is increased by  cp_f/R = Σ_j n_j cp_j/R.                      (4.16)

The Newton step solves H (u, θ) = (r, E). H is positive semidefinite, so the
step points uphill: (r, E)·(u, θ) = (u, θ)ᵀ H (u, θ) ≥ 0.

*The singular direction.* Σ_i m_i d_ij = w_j − w_j Σ_i m_i c_i/B = 0, because
Σ_i m_i c_i = B. So H has no pivot along the atomic masses m, and the right side
none either: Σ_i m_i r_i = B − B = 0. The step is fixed up to a multiple of m,
and the shift removes that multiple. To make the matrix regular, add

    H_ik ← H_ik + c_i c_k/n        in the element block.                 (4.17)

Multiply the element equations by m_i and sum: the old terms give nothing, the
new one gives B (Σ_k c_k u_k)/n = 0. So the solution of the new system has
Σ_k c_k u_k = 0, the new term vanishes on it, and it solves the old system. The
new matrix is positive definite as long as the present gases span the elements:
vᵀHv = 0 needs Σ c_i v_i = 0 and then Σ_i a_ij v_i = 0 for all j.

*Relation to RP-1311.* Its Eqs. 2.24–2.28 have ln n as one more unknown and the
condition Σ n_j = n as one more equation. On the surface S = 1 those right sides
vanish, and eliminating ln n with the mass balance gives (4.16). The direction
is the same; the iterates are not. RP-1311 carries the n_j as variables and
solves for new multipliers each time. Here the potentials are the variables, the
x_j always satisfy (4.4), and the shift makes them add to one.

### 4.5 Step control

Let τ be the fraction of the step that is tried.

*Growth of a species.* The linear equations ask x_j to change by the factor
1 + d, d = δ ln x_j. The exponential already reaches this factor at ln(1 + d).
For a trace with d = 1000 the full step would overshoot by e^993. So for every
d > 0

    τ d ≤ max( ln(1 + d),  ln(10⁻⁴) − ln x_j ).                          (4.18)

The second entry lets a species go to a mole fraction of 10⁻⁴ in one step, where
it hardly moves the balances; RP-1311 uses the same number in its Eq. 3.2. A
falling species needs no limit. Compute ln(1 + d) as d·ln(y)/(y − 1) with
y = 1 + d rounded, and as d if y = 1. The plain logarithm is zero once d is
below round-off, which would allow no step at all.

*Temperature.* τ |θ| ≤ 0.4, as in RP-1311 Eq. 3.1.

*The step* is taken in the variables in which the problem is concave:

    (h, p):   1/T ← (1 − τθ)/T,     π_i ← π_i + τ u_i,
    (s, p):   T ← T (1 + τθ),       π_i ← (π_i + τ u_i) T_old/T_new.     (4.19)

T is held inside the range of the data. T_new is the temperature that was
allowed.

*The shift.* ln S(t) with S(t) = Σ_j exp(z_j + t w_j) is convex and rises with
slope Σ x_j w_j > 0. So Newton's method, t ← t − ln S/Σ x_j w_j, converges from
any start, from the right after its first step. The largest exponent is taken
out of the sum so that nothing overflows. When |ln S| ≤ 512 eps it takes *one
more* step and ends, after at most 40 in all, and the mole fractions are divided
by the last S. The extra step matters. A remainder of ln S changes ln x_j by
w_j/Σx_k w_k times itself, which is 14 for a trace of N2 in hydrogen. Without
that step the balances of some mixtures went round in circles just above their
tolerance: 105 of some 99 800 random (s, p) solves in the C++ twin.

*The test.* If the dual value has fallen by more than 512 eps times the sum of
the absolute values of its terms, τ is halved, up to 40 times. This asks for no
minimum rise, so it is not a proof of convergence. The evidence is §4.8. The
cuts above do nearly all the work: with this test removed, 319 648 random solves
ended with the same statuses after 0.4 % more iterations.

### 4.6 Graphite

Solve without graphite first. If π_C ≤ φ_s holds, graphite is absent and the
state is the equilibrium. If not, the bound is active at the maximum: were it
not, the maximum would also be one of the problem without the bound, which has
only the one found. So graphite is present and

    π_C = φ_s(T).                                                        (4.20)

No trial and error over phases is needed. Insert (4.20):

    ln x_j = Σ_(i≠C) a_ij π_i − (φ_j − a_Cj φ_s) − ln P,
    D = Σ_(i≠C) b_i π_i + b_C φ_s   (and the terms of h or s).           (4.21)

This is the same problem with carbon struck from the unknowns and each gas
measured against graphite: cp_j, h_j and s_j° are replaced by cp_j − a_Cj cp_s
and so on, and b_C moles of graphite are added to the enthalpy, the entropy and
the heat capacity of the mixture. All of §4.4 holds, with w_j and B the mass of
the remaining elements. At the end

    n_s = b_C − n Σ_j a_Cj x_j,                                          (4.22)

which is not negative, as the multiplier of an active bound.

*Concave in T still?* (4.10) now needs cp_j > a_Cj cp_s: a molecule must have
more heat capacity than its carbon has as graphite. All 26 gases do from 300 to
6000 K, which is tested.

*Why no gas of carbon alone.* C, C2 and C3 have w_j = 0 once carbon is struck.
By (4.21) their mole fractions depend on T and p alone: they are the vapour
pressure of graphite over p. If those add to more than one, no shift can bring S
to 1: graphite cannot exist there. A set with these gases must handle that case.

*A gas that cannot hold the carbon.* Each molecule of the set carries at most
one carbon per hydrogen or oxygen atom, so with b_C > b_H + b_O the balances
(4.3) have no solution without graphite and D has no maximum. The first solve
then ends with `NotConverged`, and the one with graphite begins at the original
start.

### 4.7 Start, range, status

*Cold start:* equal mole fractions 1/26 at 3800 K. *Warm start:* the composition
of a neighbouring state and a guess of the temperature. Both give potentials by
weighted least squares on (4.4),

    minimize Σ_j W_j ( Σ_i a_ij π_i − φ_j − ln P − ln x_j )²,
    W_j = max(x_j, 10⁻⁶),   x_j raised to at least 10⁻²⁵,                (4.23)

followed by the shift. The weights let the major species decide; the floors keep
a start with zeros usable. A NaN in a start counts as the floor, a NaN for its
temperature as the lower end of the range, so a bad guess costs steps and nothing
else.

*Range.* When T stands at an end of the data and E still points outward, the
thermal equation is replaced by θ = 0. That is the condition for a maximum over
the closed range. When the iteration has converged there, the status says
`TemperatureBelowRange` or `TemperatureAboveRange`.

*An algorithm.*

```text
solve(problem, start)
  y = first iterate from (4.23); (D, scale) = dual value of y
  repeat 200 times
    q, n, c, Q, H of y                                     (4.12) - (4.17)
    r = b - c;  residual = sum_i |r_i| / b_i               unknown i only
    if T is assigned:                  theta = 0
    elif E > 0 and T = T_max:          theta = 0, status = above range
    elif E < 0 and T = T_min:          theta = 0, status = below range
    else:                              H_tt += cp_f/R
                                       residual += |E| / (cp_f/R)
    if residual <= 4096 eps:           return y, status
    (u, theta) = solution of H (u, theta) = (r, E)         L D L^T
    tau = min(1, (4.18) over j with d_j > 0, 0.4 / |theta|)
    repeat 40 times
      z = y advanced by tau (4.19), shifted to S = 1
      if D(z) >= D(y) - 512 eps scale(y):  y = z; next iteration
      tau = tau / 2
    return NotConverged
  return NotConverged

equilibrium(b, assigned, p, phase, start)
  check the input
  g = solve(without graphite, start)
  if graphite is allowed and b_C > 0
     and (g failed or pi_C > phi_s + 512 eps (1 + |phi_s|)):
    g = solve(with graphite, start if g failed, else g)
    if n_s < -4096 eps b_C:  NotConverged;   if n_s < 0:  n_s = 0
  return g with the properties of section 5
```

"theta = 0" means that the row and column of θ become those of the unit matrix
with a zero on the right. Elements that are absent, and carbon beside graphite,
are struck in the same way. Gases that need an absent element are left out of
every sum. "Failed" is `NotConverged` only: a solve that ends at the range of T
is followed by the test on π_C like any other. The potential of an absent
element is returned as zero, that of carbon beside graphite as φ_s.

In L D Lᵀ no pivot may fall below 8 eps of its diagonal entry. In pure steam at
300 K every major species has two hydrogens per oxygen and one pivot is zero to
round-off; the floor keeps the direction uphill. For the same reason eps² b_i is
added to each diagonal of the element block, which matters only if all gases of
an element have underflowed.

*The input is refused* (`InvalidInput`), tested in this order, if p is not
positive and finite, if a b_i is negative or not finite, if Σ_i m_i b_i differs
from one kilogram by more than 10⁻⁶, if an element that is there is in no
included gas, or if the assigned value is not finite. An assigned temperature
outside the data gives the range status at once. A state with any status but
`Converged` holds NaN in all numbers.

### 4.8 How well it works

*Tolerance.* The sum of the relative residuals must be below 4096 eps,
9.1·10⁻¹³ in double precision. The potentials reach 200 at 300 K and enter an
exponential, so round-off alone leaves some 10⁻¹⁴. A sum is used and not a
maximum because comparisons with NaN are false: a maximum can lose one, a sum
cannot.

*Scan.* 3 fuels; 0, 10⁻⁹ and 5 % nitrogen; 66 mixture ratios from 0.1 to 100,
the stoichiometric ones exact; 7 pressures from 0.01 to 1000 bar; 23
temperatures from 300 to 6000 K with the interval ends. Each state is found at
(T, p), then again from its h and from its s, with and without graphite, always
from the cold start:

| 6 × 95 634 solves | (T, p) | (h, p) | (s, p) |
|---|---|---|---|
| gas only: most iterations, mean | 40, 14.9 | 50, 18.7 | 49, 17.6 |
| graphite allowed | 52, 17.2 | 72, 21.3 | 64, 20.0 |

None failed. Temperatures came back to 8.5·10⁻¹² and elements to 9.1·10⁻¹³. At
exactly 300 and 6000 K the last digit decides whether an assigned h or s lies in
the range, so about half of those states report the end of the range.

*Random mixtures.* 400 000 random b_i over four decades, 10³ to 10⁸ Pa, any
temperature, and 400 000 more over fourteen decades, 1 to 10¹⁰ Pa, each with and
without graphite, and each found again from its h and its s: no failure where the
elements can be held. The longest took 255 iterations, counting its solve
without graphite and its solve with it.

*Limits.* Three were looked for and found. All end as `NotConverged`.

- An element of less than some 10⁻⁶⁰ mol/kg. Newton's step asks ln x of a gas
  that has to vanish to fall by one, so every decade costs ln 10 = 2.3 steps from
  a cold start, and 200 run out. At 10⁻⁶⁰ none of 3868 random states failed, at
  10⁻⁸⁰ a fifth, at 10⁻¹⁵⁰ nearly all. Give such an element as zero.
- A table of so few gases that they do not span their elements, such as CO2, N2
  and CH3 alone. The direction of π that no gas feels is then left to round-off,
  and 1 % of such cases fail (922 of 115 655 random tables of one to seven
  gases). Tables that span their elements never did (0 of 284 345).
- Single precision at the end of the range. The same scan as above ends with no
  failures at (T, p) and (h, p), and at (s, p) 250 and 166 of 95 634 stop, all at
  exactly 6000 K: the end of the range is active in one step and not in the next,
  and round-off keeps the residual above its tolerance, 1.2 times in the case
  traced. Elements are
  good to 5·10⁻⁴ and temperatures to 0.6 %, the worst near 300 K: there the heat
  of reaction is a hundred times RT, and it goes with the elements.

## 5. Properties of the mixture

### 5.1 Sums

With the composition known, all per kilogram of mixture, graphite included:

    v = 1/ρ = n R T/p,        M̄ = Σ_j x_j M_j,
    h = R T n Σ_j x_j h_j/(RT) + n_s h_s,
    s = R n Σ_j x_j (s_j°/R − ln x_j − ln P) + n_s s_s°,
    cp_f = n Σ_j x_j cp_j + n_s cp_s.                                    (5.1)

Without graphite n = 1/M̄. The entropy of a gas in a mixture is Sutton Eq. 5-17.

The activity of carbon is exp(π_C − φ_s). Above one the gas is supersaturated
and soot would lower G. A state solved without graphite reports it, so nothing
is hidden. It is one where graphite is present, and zero for a mixture without
carbon. The activity of liquid water is exp(2π_H + π_O − φ_l), zero above 600 K,
where the data of the liquid end, and without H or O.

### 5.2 How the composition answers T and p

Let the state move along equilibria with fixed atoms. By (4.4) and (4.10)

    ξ_j = (∂ln x_j/∂ln T)_p = Σ_i a_ij (∂π_i/∂ln T)_p + h_j/(RT),
    η_j = (∂ln x_j/∂ln p)_T = Σ_i a_ij (∂π_i/∂ln p)_T − 1.               (5.2)

The changes of the potentials follow from (4.16) with the energy equation
replaced by θ = 1: solve H u = −H_θ, where the thermal column H_θ is built with
q_j = h_j/(RT) for T, and with q_j = −1 for p, and insert u in (4.14). The
element balances then stay closed.

Two facts turn these into the derivatives of the mixture. Mole fractions add to
one, so Σ_j x_j ξ_j = Σ_j x_j η_j = 0. And atoms do not appear: with ω = ∂ln n
for the same change,

    Σ_j n_j a_ij (ξ_j + ω) = 0     for each unknown element i,           (5.3)

and the same for η. With graphite, count every gas against it: h_j, cp_j and the
rest stand for h_j − a_Cj h_s and so on, as in (4.21).

*Heat capacity.* Differentiate h of (5.1) at constant p:

    cp = cp_f + R Σ_j n_j (ξ_j + ω_T) h_j/(RT).

Replace h_j/(RT) by ξ_j − Σ_i a_ij ∂π_i/∂ln T. The potentials multiply (5.3) and
drop out, and Σ_j n_j ω_T ξ_j = 0. What is left is a sum of squares:

    cp = cp_f + n R Σ_j x_j ξ_j².                                        (5.4)

Reactions can only add to the heat capacity. In a chamber they more than double
it, from 2304 to 6081 J/(kg K) for methane at O/F 3.6 and 300 bar.

*Volume.* v ∝ nT/p, so α = 1 + ω_T and κ = 1 − ω_p. To find ω_T, multiply (5.3)
by (∂π_i/∂ln p)_T and sum over i. By (5.2) Σ_i a_ij ∂π_i/∂ln p = η_j + 1, so

    0 = Σ_j n_j (ξ_j + ω_T)(η_j + 1) = n ( Σ_j x_j ξ_j η_j + ω_T ),

and with η_j for ξ_j the same steps give ω_p = −Σ_j x_j η_j². Hence

    α = (∂ln v/∂ln T)_p  = 1 − Σ_j x_j ξ_j η_j,
    κ = −(∂ln v/∂ln p)_T = 1 + Σ_j x_j η_j² ≥ 1.                         (5.5)

Heating splits molecules and pressure joins them, so in a chamber both exceed
one.

### 5.3 Isentropic exponent and speed of sound

ds = cp d ln T − (∂v/∂T)_p dp = cp d ln T − nRα d ln p. At constant entropy

    (∂ln T/∂ln p)_s = nRα/cp,                                            (5.6)

and d ln v = α d ln T − κ d ln p gives

    γ_s = −(∂ln p/∂ln v)_s = 1/( κ − nRα²/cp ),     a² = γ_s p/ρ.        (5.7)

This is Eq. 2.73 of RP-1311, γ_s = (cp/cv)/κ, with cv = cp − nRα²/κ. For a
reacting gas γ_s is not cp/cv: in the chamber above γ_s = 1.135 and
cp/cv = 1.175.

### 5.4 The frozen gas

If the composition is fixed, ξ_j = η_j = 0: cp = cp_f, α = κ = 1 and

    γ_s = cp_f/(cp_f − nR).                                              (5.8)

At fixed composition and pressure h and s rise with T, so the temperature at an
assigned h or s is a single root. It is found by Newton's method,
δT = −(h(T) − h)/cp_f or −(s(T) − s) T/cp_f, inside a bracket that starts as the
range of the data; a step that leaves the bracket is replaced by its middle. A
Newton step below 4096 eps T is taken and ends the search, because the error it
leaves is of the order of its square. The limit may not be much smaller:
heats of formation cancel in h, and round-off alone moves T by up to 200 eps.
With 64 eps one search in 1500 for an assigned h never ended. In two million
solves of random gases the longest took 21 steps; after 100 the status is
`NotConverged`.

A composition is refused as `InvalidInput` if it is not a kilogram: a fraction
or an amount of graphite that is negative or NaN, a gas the table leaves out,
fractions that add to one, or masses that add to a kilogram, only outside 10⁻⁵.
Single precision needs that much for 26 terms. Then the two ends of the range are
tested and give the range status, or `InvalidInput` if the assigned value is not
finite. A frozen state has no
element potentials: they are returned as zero, and so are the activities of
carbon and water.

## 6. The ideal rocket

### 6.1 Equations

By E5 and E6, everywhere in the nozzle

    s = s_c,      h + u²/2 = h_c,      ρ u A = ṁ.                        (6.1)

So the state at a pressure follows from the (s, p) problem of §4 or from §5.4,
and u = √(2(h_c − h)).

### 6.2 The throat

Along the isentrope dh = dp/ρ and u du = −dh, so du = −dp/(ρu); and dρ = dp/a².
Therefore

    d ln(ρu)/d ln p = (M² − 1)/(γ_s M²).                                 (6.2)

The mass flux ρu grows from zero as the pressure falls, until M = 1. The throat
is where it is largest:

    c* = p_c A_t/ṁ = p_c/(ρ_t u_t).                                      (6.3)

*Iteration* [A, Eq. 6.17]:

    p ← p (1 + γ_s M²)/(1 + γ_s).                                        (6.4)

For constant γ, p/p_c = (1 + (γ−1)M²/2)^(−γ/(γ−1)) gives p_t/p = 1 +
γ(M² − 1)/(γ + 1) + O((M² − 1)²), and (6.4) has the same first term. So it
converges quadratically for constant γ and nearly so for a real gas. The start
is p_c (2/(γ+1))^(γ/(γ−1)) with the exponent of the chamber, the frozen one for
flow frozen there. M > 1 raises the lower end of a bracket that begins as
(0, p_c), M ≤ 1 lowers the upper end, and a step outside is replaced by the
middle. At most 100 steps.

*When to stop.* The flux is stationary at the throat, so an error δ in M² costs
only δ² in c*: |M² − 1| ≤ √eps is enough for full precision.

*Soot at the throat.* Where graphite appears, cp and κ jump, and so does the
speed of sound. If M passes one in the jump, no pressure has M = 1 and the
largest flux sits exactly at the edge of the soot. For methane at 100 bar this
happens near O/F 1.0145. Then the bracket closes on the edge, and is accepted
when it is narrower than 4096 eps of its upper end.

### 6.3 The exit

*Given the pressure,* the state follows at once. A pressure that is not positive
is `InvalidInput`, one that is not below p_t is `NotChoked`.

*Given the area ratio* ε = ρ_t u_t/(ρu), solve for x = ln(p_t/p). By (6.2)

    d ln ε/dx = (M² − 1)/(γ_s M²),                                       (6.5)

zero at the throat, and rising because M rises while γ_s changes little. So
ln ε is convex in x, and Newton's method descends to the root from the right
without crossing it. The start [A, Eqs. 6.21 and 6.22]:

    x₀ = √(3.294 ln²ε + 1.535 ln ε)                       for ε < 2,
    x₀ = γ_s + 1.4 ln ε − ln(p_c/p_t)                     for ε ≥ 2,     (6.6)

with γ_s of the throat. It is an empirical fit; only the speed depends on it. A
bracket guards the steps: an area below the wanted one gives a lower end, one
above it an upper end. A step that leaves the bracket, or starts where M ≤ 1, is
replaced by the middle, or by 2x while there is no upper end. The iteration ends
at 16384 eps, 3.6·10⁻¹², in ln ε, which is four times what the residuals of two
states may leave, or when the bracket is that narrow. At most 200 steps. ε = 1
returns the throat, ε < 1 or not finite is `InvalidInput`.

*Colder than the data.* A state below 300 K counts as an upper end, and that end
is marked as cold until a warmer one replaces it. If the bracket closes while it
is marked, the status is `TemperatureBelowRange`, whichever of the two ends was
computed last.

*Failure* anywhere gives the whole result the status of the state that failed.
The chamber is still returned; throat, exit and velocities are NaN.

*Each solve starts from the last.* The temperature is carried along the
isentrope by (5.6), T' = T (p'/p)^(nRα/cp), and the composition is taken over. A
point of performance takes about three times as long as its chamber alone: 35 µs
on one core of an Apple M5, in double precision.

### 6.4 Which chemistry

| `ExpansionChemistry` | Composition | |
|---|---|---|
| `Shifting` | equilibrium everywhere | upper bound |
| `FrozenFromChamber` | that of the chamber | lower bound |
| `FrozenFromThroat` | equilibrium to the throat, then fixed | between |

With flow frozen from the chamber the throat is sonic with the frozen speed of
sound. Recombination in the nozzle returns heat, so shifting flow has the larger
impulse and also the larger c*. Methane at O/F 3.6, 300 bar and ε = 40:

| | c*, m/s | c_v, m/s | c_v/g_0, s | p_e, bar | T_e, K |
|---|---|---|---|---|---|
| shifting | 1850.94 | 3638.71 | 371.04 | 0.7828 | 1968.5 |
| frozen from the throat | 1850.94 | 3465.67 | 353.40 | 0.6003 | 1354.0 |
| frozen from the chamber | 1817.87 | 3415.98 | 348.33 | 0.5905 | 1274.9 |

*Sudden freezing contradicts itself a little.* The frozen speed of sound is
higher. A gas that is sonic in equilibrium has M = 0.95 to 0.98 once it is
frozen, and its flux would grow by another 0.03 to 0.2 % before it chokes. The
option keeps the equilibrium throat, so its c* is too large by that much.

*Which one is right?* RP-1311 knows only the composition frozen in the chamber
(p. 26). Humble recommends freezing at the throat for concept design, or the
average of frozen and shifting (p. 178), and puts frozen flow 2 % below and
equilibrium 3 % above delivery (p. 695). Sutton's Table 11-2 allows a
test: in closed cycles all propellant passes the throat.

| Engine, vacuum | delivered, s | shifting, s | from the throat, s | delivered/shifting |
|---|---|---|---|---|
| SSME, 196 bar, O/F 6, ε 68.8 | 452.5 | 462.8 | 450.5 | 0.978 |
| LE-7, 122 bar, O/F 6, ε 52 | 445.6 | 457.4 | 443.9 | 0.974 |
| RL10A-3-3A, 32.75 bar, O/F 5, ε 61 | 444.4 | 461.7 | 450.6 | 0.963 |

At high pressure shifting flow with an efficiency of 0.974 to 0.978 describes
the engine, and it is nearer the chemistry: two engines with all their losses
beat ideal flow frozen at the throat. The smaller the engine and the lower its
pressure, the more freezes. The ideal number also lacks friction, divergence and
imperfect mixing, so the efficiency is not the chemistry alone. For chambers of
100 bar and more use `Shifting`.

### 6.5 Thrust

    c_v = u_e + p_e/(ρ_e u_e)            thrust in vacuum over mass flow,
    c = c_v − p_a/(ρ_e u_e)              against an ambient pressure p_a,
    C_F = c/c*,      I_sp = c/g_0,       g_0 = 9.80665 m/s².             (6.7)

A_e/ṁ = 1/(ρ_e u_e) turns the pressure on the exit plane into a velocity. The
nozzle is assumed to flow full; separation belongs to `NozzlePerformance.md` §4.

### 6.6 Where the best mixture lies

| | fuel, p_c, ε | impulse, m/s, at O/F | c*, m/s, at O/F | T_c, K, at O/F |
|---|---|---|---|---|
| shifting | CH4, 300 bar, 40 | 3640.0 at 3.52 | 1884.6 at 2.97 | 3767 at 3.78 |
| frozen | same | 3472.1 at 2.99 | 1859.9 at 2.85 | |
| shifting | H2, 200 bar, 70 | 4555.9 at 5.10 | 2428.3 at 3.36 | 3738 at 7.78 |
| frozen | same | 4491.5 at 4.09 | 2423.4 at 3.20 | |
| shifting | RP-1, 100 bar, 16 | 3325.6 at 2.65 | 1812.6 at 2.30 | 3758 at 3.01 |
| frozen | same | 3153.7 at 2.30 | 1778.2 at 2.22 | |

All lie on the fuel-rich side of the stoichiometric ratio, 3.989 for methane,
7.937 for hydrogen: light molecules are worth more than the last degrees.

## 7. One constant γ for `FlightEngine`

`FlightEngine` treats the gas as calorically perfect. From p_c, ε and one γ it
computes, with the supersonic Mach number M_e(γ, ε) of the constant-γ nozzle,

    π_e(γ, ε) = (1 + (γ−1)M_e²/2)^(−γ/(γ−1))  = p_e/p_c,
    C_v(γ, ε) = (1 + γM_e²) π_e ε             = F_vac/(p_c A_t).         (7.1)

A real gas has no such γ. For methane at O/F 3.6 and 300 bar the isentropic
exponent is 1.135 in the chamber, 1.132 at the throat and 1.185 at ε = 40, and
cp_f/(cp_f − nR) is 1.190. So γ must be chosen for what it is to reproduce. Two
choices:

**By thrust.** Solve C_v(γ, ε) = c_v/c*. Then the thrust is right against every
ambient pressure at once, because the ambient enters both sides alike:
F/(p_c A_t) = c_v/c* − ε p_a/p_c = C_v − ε p_a/p_c. This is
`heat_capacity_ratio_for_thrust`, and the one for `FlightEngine`.

**By exit pressure.** Solve π_e(γ, ε) = p_e/p_c. This is
`heat_capacity_ratio_for_exit_pressure`, for a separation criterion alone.

The two differ, and each spoils the other's quantity:

| Expansion | ε | γ by thrust | its p_e over the real one | γ by p_e | its C_v over the real one |
|---|---|---|---|---|---|
| CH4, O/F 3.6, 300 bar | 40 | 1.1308 | 1.051 | 1.1434 | 0.992 |
| same | 150 | 1.1366 | 1.110 | 1.1572 | 0.982 |
| CH4, O/F 3.4, 100 bar | 40 | 1.1350 | 1.071 | 1.1522 | 0.989 |
| H2, O/F 6, 206 bar | 69 | 1.1785 | 1.111 | 1.2024 | 0.984 |
| RP-1, O/F 2.36, 97 bar | 16 | 1.1684 | 1.050 | 1.1837 | 0.993 |
| CH4, O/F 3.6, 300 bar, frozen | 40 | 1.2049 | 1.040 | 1.2149 | 0.994 |

All are shifting but the last. An exit pressure 5 to 11 % too high delays the
onset of separation by as much: the model nozzle stays full too long. That is
less than the separation laws disagree, 0.22 to 0.40 in p_s/p_a at Mach 4.5
(`NozzlePerformance.md` §4.1). Taking γ = 1.2 for every propellant costs 4 % of
the thrust coefficient of methane at ε = 40.

*Does γ exist, and is it unique?* π_e falls with γ for every ε > 1. C_v falls
with γ over all of 1.01 to 5/3 only from ε ≈ 2 on. At 1.5 and below it rises,
and from 1.6 to 1.95 it has a minimum inside the range. So below an area ratio
of 2 the function returns NaN: such a thrust coefficient does not determine γ.
At ε = 2 the slope is still small, −0.07 to −0.04 for γ from 1.13 to 1.3,
against −1.3 to −0.8 at ε = 40.

Flow frozen from the throat can have no γ even above 2. Freezing takes thrust
from the nozzle and none from c*, so in a short nozzle C_v falls below its value
for γ = 5/3. Of 144 chambers of the three fuels, 0.01 to 1000 bar, 78 had no γ
at ε = 2, 2 at 2.5 and none from 3 on. Shifting flow and flow frozen in the
chamber always had one, from 1.08 to 1.35.

*Root:* false position on [1.01, 5/3] with the Illinois rule, which halves the
value at an end that is kept twice in a row, to 64 eps of the target, at most
100 steps. The bracket exists if the target lies between the values at the ends;
otherwise the result is NaN.

## 8. Fuel-rich methane preburners

A preburner burns with so much fuel that the turbine survives: 700 to 1200 K, at
O/F 0.2 to 0.5. There equilibrium and chemistry part.

### 8.1 What happens to the methane

The oxygen burns in thin hot layers near stoichiometric. The rest of the methane
mixes into them, in milliseconds or less, and cools them. While the mixture is
hotter than some 2300 K methane breaks up fast and is reformed by the steam,

    CH4 + H2O → CO + 3 H2,        which takes up 206 kJ/mol (298.15 K).  (8.1)

Below that temperature the reactions nearly stop. The gas is left with too much
CO and H2 for its temperature. Equilibrium would turn them back into methane and
steam and return the heat; there is no time for it. So the gas is *colder* than
in equilibrium.

What does not happen is cracking of the cold excess methane, CH4 → C + 2 H2, to
which equilibrium with graphite would take it, nor the growth of soot.

### 8.2 Three descriptions

**Complete combustion** (`complete_combustion`): all oxygen goes to CO2 and H2O,
the excess fuel CcHh only takes up heat,

    CcHh + (c + h/4) O2 → c CO2 + (h/2) H2O,
    burnt = min( b_H/h,  b_O/(2c + h/2) )  mol/kg,                       (8.2)

and T follows from the enthalpy (§5.4), searched from 1000 K. With too much
oxygen the oxygen is left. Nitrogen stays N2. The fuel is a gas of the table
made of H, or of C and H, and the b_C of the mixture must be that of b_H/h moles
of it within 10⁻⁶; anything else is `InvalidInput`, and so is RP-1, whose vapour
is not in the table.

*With methane no gas of the same atoms and the same enthalpy is hotter.* Give
each element a price p_i(T) such that CO2, H2O, CH4 and N2 are worth exactly
their enthalpy, h_j = Σ_i a_ij p_i. Four species, four prices. If every other
gas k has h_k > Σ_i a_ik p_i, then any other composition has more enthalpy at
the same T, so at the same enthalpy it is colder. This holds for all gases of
the table from 300 to 3000 K, by at least 7.8 kJ/mol, and fails at 4000 K for
ethane. Graphite is the exception. It costs 5.9 to 7.8 kJ/mol less than the
price of its carbon between 300 and 1500 K, so only soot could heat the gas.
Other fuels have no such bound: ethylene would give heat in turning to methane.

**Equilibrium** (`equilibrium`), of the gas alone or with graphite.

**A diluted core** (`diluted_core`): the oxygen burns with part of the fuel, at
the mixture ratio r_c, to equilibrium. The rest of the fuel dilutes this core
without reacting. A kilogram of the whole at mixture ratio r holds r/(1+r) of
oxidizer and the core holds r_c/(1+r_c) of it, so the mass of the core is

    f = r (1 + r_c)/( r_c (1 + r) ),
    n_j = f n_c x_c,j + (1 − f) δ_jF/M_F,                                (8.3)

with n_c, x_c,j the core's composition per kilogram, F the fuel. The atoms add
up to the b_i of the whole. T follows from the enthalpy of the whole; the core's
own temperature drops out. A core that does not converge passes its status on.
The fuel must hold the atoms of the gas F, again within 10⁻⁶, and r and r_c must
be positive; else `InvalidInput`. If r ≥ r_c everything reacts, r_c being
replaced by r. The state is that of a frozen gas (§5.4) in either case, so its cp
and γ_s are the frozen ones and have no jump at r_c. The one parameter r_c stands for how far the dilution goes before the reactions stop.

### 8.3 Finite-rate chemistry

The oracle is Cantera 3.2.0 with GRI-Mech 3.0. A stoichiometric core in
equilibrium at constant pressure is diluted at a constant rate by liquid methane
over the mixing time and then left alone. No soot is in the mechanism. It was
made for flames of natural gas, not for 300 bar, and no source read here says
how far it holds there. At 300 bar, temperatures in K:

| O/F | complete | equilibrium, gas | mixing 0 ms | 0.1 ms | 1 ms | 5 ms | core, r_c = 1.9 |
|---|---|---|---|---|---|---|---|
| 0.2 | 766 | 753 | 683 | 551 | 531 | 516 | 537 |
| 0.3 | 1020 | 947 | 936 | 749 | 725 | 705 | 737 |
| 0.4 | 1234 | 1066 | 1177 | 910 | 882 | 857 | 901 |
| 0.5 | 1426 | 1151 | 1353 | 1051 | 1019 | 989 | 1044 |

- After mixing nothing changes: 2 ms and 10 ms give the same gas. It is frozen.
- Pressure matters little: at 69 and 900 bar the 1 ms column is 521 to 1002 K
  and 532 to 1015 K.
- Faster mixing leaves the gas hotter, because it leaves less time to reform.
- Each of 36 runs (69, 300 and 900 bar, 0.1, 1 and 5 ms) is the diluted core of
  one r_c between 1.74 and 1.99, whose own temperature is 2140 to 2550 K. At
  equal temperature mole fractions then agree to about 0.01, the molar mass to
  1 % and cp and the turbine's work to 2 %.
- If the methane enters at 500 to 700 K, r_c is 1.69 to 1.89.

`METHANE_CORE_MIXTURE_RATIO` = 1.9 is an **estimate**, chosen inside this range
with an eye on §8.4.

### 8.4 Measured temperatures

Mean and scatter (root mean square about one) of measured over computed
temperature, for two series of tests on gas generators with liquid methane or
natural gas:

| | 21 tests, 52 to 138 bar | 8 tests for staged combustion, 111 to 214 bar |
|---|---|---|
| complete combustion | 0.72, 0.28 | 0.85, 0.16 |
| equilibrium, gas | 0.88, 0.15 | **0.99, 0.06** |
| equilibrium with graphite | 0.88, 0.15 | 0.99, 0.06 |
| core, r_c = 1.9 | **1.00, 0.05** | 1.17, 0.19 |

- The temperatures are read by eye from one printed figure [F, Fig. 17, p. 143],
  good to some 20 K. The second series is there without its pressures; 160 bar
  was used. One test is left out: its 1394 K lies above the range of the
  thermocouples.
- [F] itself finds some 30 % below equilibrium at O/F under 0.3 and within 10 %
  above 0.4 (p. 133). [G] puts its methane tests at 62 to 100 % of equilibrium
  (p. 105).
- No single description fits both series. The reports read here do not describe
  the hardware of the second, so why it came closer to equilibrium stays open.
- One test of the second series is 1 % hotter than complete combustion. No gas
  of that enthalpy can be, so this measures the data.
- c* does not separate the descriptions. Over 10 tests [G, Table XIX, p. 104]
  the measured one is 0.97 of equilibrium, 0.94 of complete combustion and 1.04
  of the core.
- No carbon built up in the methane tests [F, p. 134].

**All 29 temperatures lie between 0.88 of the core and 1.12 of the gas-only
equilibrium.**

### 8.5 Which to use when

At equal turbine inlet temperature the descriptions ask for different mixture
ratios and give different work. 300 bar, isentropic expansion of the frozen gas
to half the pressure:

| T, K | | O/F | M̄, g/mol | cp_f, J/(kg K) | γ | work, kJ/kg |
|---|---|---|---|---|---|---|
| 900 | complete | 0.250 | 17.82 | 3643 | 1.147 | 278 |
| | equilibrium, gas | 0.270 | 17.44 | 3614 | 1.152 | 284 |
| | core 1.9 | 0.400 | 15.80 | 3390 | 1.184 | 311 |
| 1100 | complete | 0.336 | 18.34 | 3879 | 1.132 | 332 |
| | equilibrium, gas | 0.436 | 16.80 | 3682 | 1.155 | 360 |
| | core 1.9 | 0.542 | 15.75 | 3480 | 1.179 | 382 |

- **A cycle balance with fuel-rich methane:** compute both the gas-only
  equilibrium and the core at 1.9. The first was right for the tests for staged
  combustion, the second for the other series and for finite-rate chemistry.
  Their difference is the uncertainty: 6 to 10 % of the work, a quarter to a
  half of the mixture ratio.
- **Complete combustion:** only as the ceiling of the temperature at a given
  mixture ratio, which is what a turbine must survive.
- **Equilibrium with graphite:** not for a preburner. It puts 6 to 13 % of the
  mass into soot. It says where soot is *possible*; `graphite_activity` of a
  gas-only state says the same.
- **Oxygen-rich methane, O/F of 30 and more, and hydrogen-rich gas up to O/F
  1.2:** all descriptions agree to 0.1 K. Use equilibrium. At 500 bar O/F 40, 50
  and 60 give 1042, 842 and 700 K.
- **The main chamber** burns the preburner gas with its enthalpy and atoms. It
  does not matter which description they came from.
- **RP-1 generators:** the table has no kerosene vapour, so only equilibrium can
  be computed. For real ones [G, p. 119] fits its tests at 750 to 1500 psia and
  O/F 0.2 to 0.4 by T = 3350 O/F + 660 in °R, M̄ = 67.5 − 112.5 O/F in g/mol and
  γ = 0.325 O/F + 1.010.

## 9. The performance map

`performance_point(table, concept, r, p_c)` mixes the two streams (3.2), solves
chamber, throat and exit (§6) and matches γ by thrust (§7). It returns ten
numbers and a status, allocates nothing and shares nothing but the constant
table. `performance_map` is a loop over it, the mixture ratio running fastest:

    points[k_p · n_r + k_r] = performance_point(r[k_r], p_c[k_p]).       (9.1)

That loop is what a GPU kernel replaces, one point per thread. Where the thrust
coefficient determines no γ (§7) γ is NaN and the status stays `Converged`. A
cold solve takes about 15 iterations and a warm one 3, much the same for
neighbouring points, so the threads of a warp stay together.

## 10. What the ideal gas costs at 300 bar and above

This is an estimate of an error, not part of the code. A gas with the second
virial coefficient B(T) has

    v = RT/p + B,     h = h_id + (B − T B')p,     s = s_id − B'p,       (10.1)

because dg = v dp at constant T gives g = g_id + Bp, then s = −∂g/∂T and
h = g + Ts. Z = pv/(RT) = 1 + Bp/(RT), and for a mixture B = Σ_jk x_j x_k B_jk.

### 10.1 Main chamber

At 3760 K molecules mostly repel. CoolProp 8.1.0 gives B in cm³/mol: H2O 11.9,
H2 12.5, O2 28.1, CO 31.3, CO2 40.2, CH4 43.9. Its equations of state end at
2000 K (CO 500, CH4 625, H2 1000 K), so these are extrapolations. With
B_jk = ((B_j^(1/3) + B_k^(1/3))/2)³, OH taken as H2O, H and O as H2, and HO2 as
O2, (10.1) replaces the ideal gas in the chamber of §4 and in an expansion of
fixed composition:

| | p_c, bar | Z | T_c | c* | u at p_c/60 |
|---|---|---|---|---|---|
| CH4, O/F 3.6 | 100 | 1.006 | −4 K | +0.09 % | +0.05 % |
| | 300 | 1.018 | −13 K | +0.29 % | +0.15 % |
| | 350 | 1.021 | −15 K | +0.33 % | +0.17 % |
| | 500 | 1.030 | −21 K | +0.47 % | +0.24 % |
| H2, O/F 6 | 206 | 1.008 | −5 K | +0.13 % | +0.07 % |
| RP-1, O/F 2.6 | 257 | 1.018 | −14 K | +0.27 % | +0.14 % |

Most of the effect on c* cancels. At the throat the gas is less dense, and it is
faster, because pB adds to the enthalpy that drives it.

*How sure.* The Peng–Robinson equation, B = b − a(T)/(RT) from critical
constants, gives 18.7 cm³/mol for the methane chamber against 18.8, 17.7 against
12.1 for hydrogen and 18.9 against 21.7 for RP-1. So Z − 1 is uncertain by up to
a half. The shift of the equilibrium by the fugacities is left out. In every
ln K it is of the order of Z − 1.

**The ideal gas is good to 0.3 % of c* at 300 bar and 0.5 % at 500 bar**, on the
low side. The efficiency of a chamber is not known that well.

### 10.2 Preburners

There the gas is cold and the error is not small:

| Z (speed of sound over ideal) | 100 bar | 300 bar | 600 bar | 900 bar |
|---|---|---|---|---|
| O2, 700 K | 1.03 (1.04) | 1.09 (1.12) | 1.20 (1.26) | 1.32 (1.41) |
| CH4, 900 K | 1.03 (1.04) | 1.10 (1.12) | 1.21 (1.25) | 1.33 (1.38) |
| H2, 800 K | 1.02 (1.02) | 1.07 (1.07) | 1.14 (1.14) | 1.21 (1.20) |
| H2O, 900 K | 0.96 (0.98) | 0.87 (0.95) | 0.76 (0.94) | 0.70 (1.02) |

The equations of state behind this table end at 800 bar for oxygen and at 625 K
for methane, so those entries for 900 bar and for 900 K are extrapolations.

The temperature suffers less. At the enthalpy of the ideal gas, the real one is
colder by 0, 6 and 15 K for O2 at 300, 600 and 900 bar, by 0, 5 and 12 K for CH4
and by 17, 35 and 52 K for H2; steam would be hotter, by 81, 137 and 177 K. So
the composition and temperature of oxygen-rich and methane-rich gas may be taken
from here, and hydrogen-rich gas is a few tens of kelvins off. But **density,
speed of sound and the flow a turbine nozzle swallows need a real equation of
state** above some 100 bar.

## 11. Numerical methods and what they rely on

| Method | Property | Where |
|---|---|---|
| Newton in the element potentials | the dual is concave; its curvature is positive definite once the direction m is fixed | §4.2–4.4 |
| shift to S = 1 | ln S is convex and rises along m | §4.5 |
| cut of the step, then halving | the dual may only rise. Convergence is shown by the scans, not proved | §4.5, §4.8 |
| L D Lᵀ with a floor | symmetric, positive semidefinite | §4.4, §4.7 |
| graphite as a bound | a concave problem has one maximum | §4.6 |
| temperature of the frozen gas | h and s rise with T | §5.4 |
| throat | the flux has one maximum and is stationary there | §6.2 |
| exit | ln ε is convex in ln p | §6.3 |
| γ | π_e and, from ε = 2 on, C_v fall with γ | §7 |

## 12. Names, arguments, units

SI throughout, amounts per kilogram of mixture. **(d)** marks what
`performance_point` calls: in C++ it is host/device, with C arrays, and does not
throw or allocate. The C++ headers are named like the Rust files: `Species.h`,
`GasState.h` and so on.

```text
UNIVERSAL_GAS_CONSTANT, NASA_GAS_CONSTANT            J/(mol K)
STANDARD_PRESSURE                                    Pa
MAXIMUM_TEMPERATURE, INTERVAL_BOUNDARY               K
ATOMIC_MASSES[ELEMENT_COUNT]                         kg/mol; C, H, O, N
Species, SPECIES_COUNT, SPECIES_RECORDS              table of section 2.4

nasa_polynomial
  StandardState { heat_capacity, enthalpy, entropy }        cp/R, h/RT, s/R (d)
    chemical_potential()                                    h/RT - s/R      (d)
    relative_to(other, multiple)                                            (d)
  TemperatureBasis::new(temperature)                                        (d)
  NasaPolynomial::from_f64(coefficients)
    standard_state(basis)                                                   (d)
    continued_from(lower, temperature)                      (2.4)
species
  ThermodynamicTable::new(), with_species(list)             host
    minimum_temperature(), maximum_temperature()            K               (d)
    molar_mass(j), atomic_mass(i)                           kg/mol          (d)
    atoms(j), is_included(j)                                                (d)
    standard_state(j, basis), graphite(basis)                               (d)
    liquid_water_potential(basis)            mu/(R T), none above 600 K     (d)
gas_state
  AssignedState { Temperature K, SpecificEnthalpy J/kg,
    SpecificEntropy J/(kg K) }                                              (d)
  Composition { mole_fractions, gas_amount, graphite_amount }  mol/kg       (d)
  GasState { status, iteration_count, temperature, pressure, composition,
    element_amounts, element_potentials, molar_mass, density,
    specific_enthalpy, specific_entropy, frozen_heat_capacity, heat_capacity,
    thermal_expansion, compressibility, isentropic_exponent, speed_of_sound,
    graphite_activity, liquid_water_activity }                              (d)
    frozen_heat_capacity_ratio()                            cp_f/(cp_f - nR)
    isentropic_temperature_exponent()                       (5.6)           (d)
  frozen_state(table, composition, assigned, pressure, first_temperature)   (d)
  element_amounts_of(table, composition)                    mol/kg          (d)
equilibrium
  CarbonPhase { GasOnly, GraphiteAllowed }
  StartingPoint { temperature, mole_fractions }: cold(), near(state, T)     (d)
  equilibrium(table, element_amounts, assigned, pressure, carbon_phase,
              start) -> GasState                                            (d)
reactants
  LIQUID_OXYGEN, LIQUID_METHANE, LIQUID_HYDROGEN, RP_1
  PropellantStream::from_formula(atoms, molar_enthalpy J/mol)
    liquid_oxygen(), liquid_methane(), liquid_hydrogen(), rp_1()
    gas(table, species, temperature)         none if out of range
    from_state(state), with_added_enthalpy(J/kg)
    mixed(oxidizer, fuel, mixture_ratio)                                    (d)
    element_amounts() mol/kg, specific_enthalpy() J/kg                      (d)
rocket_performance
  STANDARD_GRAVITY                                          m/s^2
  NozzleExit { AreaRatio, Pressure Pa }
  ExpansionChemistry { Shifting, FrozenFromChamber, FrozenFromThroat }
  NozzleStation { state, velocity m/s, mach, area_ratio }
  RocketPerformance { status, chamber, throat, exit,
    characteristic_velocity, vacuum_exhaust_velocity }      m/s
    effective_exhaust_velocity(ambient_pressure)            m/s
    thrust_coefficient(ambient_pressure), vacuum_thrust_coefficient()
    specific_impulse(ambient_pressure), vacuum_specific_impulse()   s
  rocket_performance(table, propellants, chamber_pressure, nozzle_exit,
                     chemistry, carbon_phase)                               (d)
effective_gamma
  MINIMUM_HEAT_CAPACITY_RATIO, MAXIMUM_HEAT_CAPACITY_RATIO,
  MINIMUM_AREA_RATIO
  constant_gamma_pressure_ratio(heat_capacity_ratio, area_ratio)    pi_e    (d)
  constant_gamma_vacuum_thrust_coefficient(heat_capacity_ratio,
                                           area_ratio)              C_v     (d)
  heat_capacity_ratio_for_thrust(vacuum_thrust_coefficient, area_ratio)     (d)
  heat_capacity_ratio_for_exit_pressure(pressure_ratio, area_ratio)         (d)
performance_map
  EngineConcept { oxidizer, fuel, nozzle_exit, chemistry, carbon_phase }
  PerformancePoint { status, mixture_ratio, chamber_pressure,
    chamber_temperature, chamber_molar_mass, characteristic_velocity,
    vacuum_exhaust_velocity, area_ratio, exit_pressure,
    effective_heat_capacity_ratio }
  performance_point(table, concept, mixture_ratio, chamber_pressure)        (d)
  performance_map(table, concept, mixture_ratios, chamber_pressures, points)
preburner
  METHANE_CORE_MIXTURE_RATIO                                an estimate
  complete_combustion(table, propellants, fuel, pressure)
  diluted_core(table, oxidizer, fuel, fuel_species, mixture_ratio,
               core_mixture_ratio, pressure)
```

*Status:* `Converged`, `TemperatureBelowRange`, `TemperatureAboveRange`,
`NotConverged`, `InvalidInput`, `NotChoked`. Solvers report by status and never
throw; constructors refuse:

| Error | Condition that must hold |
|---|---|
| `NoSpecies` | `with_species` names at least one |
| `NegativeAtomCount` | every count of atoms ≥ 0 and finite |
| `NoAtoms` | at least one atom |
| `NonFiniteEnthalpy` | the enthalpy of a formula is finite |
| `NonPositiveMixtureRatio` | r > 0 and finite |
| `MapSizeMismatch` | room for n_r · n_p points |

*C++* has these names in the namespace
`Propulsion::LiquidRocketEngine::Thermochemistry`, with these differences:

| Rust | C++ |
|---|---|
| `ThermodynamicTable::new()` | `with_all_species()` |
| `species.index()` | `index(species)` |
| `AssignedState::Temperature(T)`, `NozzleExit::AreaRatio(ε)`, … | `AssignedState::temperature(T)`, `NozzleExit::area_ratio(ε)`, …: a kind and a value |
| `element_amounts_of` gives an array | it gives `ElementAmounts`, which holds one |
| `propellants.element_amounts()` and `specific_enthalpy()` | fields |
| `Option` for a gas out of range; no potential of liquid water | `std::optional`; NaN |
| `Err(ThermochemistryError)` | `std::invalid_argument`, on the host only |

- `PropellantStream::blended` is the arithmetic of (3.2) in a marked function.
  `mixed` tests r, throws, and calls it; `performance_point` tests r itself and
  returns `InvalidInput`. `equilibrium`, `frozen_state`, `rocket_performance`,
  `complete_combustion` and `diluted_core` are marked too.
- `PerformanceMapWork` is the map as a batch for `Utilities/Batch.h`.
  `performance_map` runs it on the host, and `BatchOnDevice.h` can run it on a
  GPU. The coefficients live in the table, which the host builds: 649 numbers and
  26 flags, 5.2 kB in double precision. The work holds a pointer to it, on a
  device to its copy there.
- The kernels of `performance_point` in double and single precision and one of
  the four solvers above compile for the NVPTX target with clang 23 and CUDA 13
  headers and break no rule of nvcc that the check knows. They need 3.1 kB of
  local memory per thread. That shows that they compile. None has run on a GPU.
- Use double precision (§4.8).

## 13. Constants and web sources

| Constant | Value | Source |
|---|---|---|
| molar gas constant | 8.31446261815324 J/(mol K) | exact since 2019: k_B N_A of the SI |
| its value in NASA's fits | 8.314510 J/(mol K) | [B, App. A, p. 7] |
| standard pressure | 10⁵ Pa | [B, p. 2] |
| atomic masses | 12.0107, 1.00794, 15.9994, 14.0067 g/mol | Coplen 1996, as in [B, p. 2] |
| standard gravity | 9.80665 m/s² | 3rd CGPM, 1901; exact |
| start temperature | 3800 K | [A, p. 13] |
| trace mole fraction | 10⁻⁴ | [A, Eq. 3.2, p. 14] |
| largest temperature step | 0.4 in ln T | [A, Eq. 3.1, p. 14] |
| first guess of the exit | 3.294, 1.535, 1.4 | [A, Eqs. 6.21, 6.22, p. 29] |
| core mixture ratio | 1.9 | **estimate**, §8.3 and §8.4 |
| limits of γ | 1.01, 5/3 | below every exhaust gas; kinetic theory |
| least area ratio for γ | 2 | §7 |
| tolerances and floors | in the text | chosen; §4.5, §4.7, §4.8, §5.4, §6 |

All accessed 2026-12-25.

- **[A]** S. Gordon, B. J. McBride, *Computer Program for Calculation of Complex
  Chemical Equilibrium Compositions and Applications, I. Analysis*, NASA
  RP-1311, 1994, https://ntrs.nasa.gov/citations/19950013764; the copy read is
  https://www.shepherd.caltech.edu/EDL/PublicResources/sdt/refs/NASA-RP-1311-1.pdf
- **[B]** B. J. McBride, M. J. Zehe, S. Gordon, *NASA Glenn Coefficients for
  Calculating Thermodynamic Properties of Individual Species*,
  NASA/TP-2002-211556,
  https://ntrs.nasa.gov/api/citations/20020085330/downloads/20020085330.pdf
- **[C]** `thermo.inp` of NASA's CEA (Apache License 2.0), commit 7640d8fc,
  https://raw.githubusercontent.com/nasa/cea/7640d8fc756a503db60090ede94a7079209ce305/data/thermo.inp
- **[D]** Reference output of CEA2 for example 8 of RP-1311, same commit,
  https://raw.githubusercontent.com/nasa/cea/7640d8fc756a503db60090ede94a7079209ce305/test/main_interface/reference_output/example8.out
- **[E]** NASA `cea` 3.3.4, https://pypi.org/project/cea/3.3.4/
- **[F]** J. A. Bossard, W. M. Burkhardt, K. Y. Niiya, F. Braam, *Effect of
  Propellant Flowrate and Purity on Carbon Deposition in LO2/Methane Gas
  Generators*, N90-18468,
  https://ntrs.nasa.gov/api/citations/19900009152/downloads/19900009152.pdf
- **[G]** R. Hernandez, J. I. Ito, K. Y. Niiya, *Carbon Deposition Model for
  Oxygen-Hydrocarbon Combustion*, Volume I, 1987,
  https://ntrs.nasa.gov/api/citations/19880017870/downloads/19880017870.pdf

## 14. Tests that follow

Species

1. The coefficients give back the printed heats of formation at 298.15 K.
2. The printed intervals meet to the gaps of §2.2; the table is continuous at
   every boundary.
3. dh/dT = cp and ds/dT = cp/T, by differences, for every species.
4. Molar masses follow from the atoms. The range of T follows from the species.
5. Steam at 1 atm reaches the activity 1 of liquid water near 373 K.

Frozen gas

6. A state found from its h or its s has the T it was made with.
7. T(p) at constant s from Newton's method equals RK4 on (5.6).
8. States outside the data get their status, and NaN. The search ends within ten
   steps also where heats of formation of 140 RT cancel.

Equilibrium

9. Over the domain of §4.8, from the cold start: status `Converged`, atoms
   conserved to 2·10⁻¹², ln x_j equal to (4.4) for every gas to 10⁻¹²,
   π_C = φ_s where graphite is present, the assigned pressure returned exactly,
   and the same T from h and from s to 10⁻¹⁰.
10. G is not lower at any feasible neighbour. Every gas forms from CO, H2O, H2
    and N2 by one balanced reaction, and these span all feasible changes. G,
    formed from (4.2) itself, rises for a step of 1 to 3 % either way.
11. α, κ, cp, γ_s and (5.6) against differences of neighbouring solves, with
    and without graphite; and (∂h/∂p)_s = v.
12. H2 ⇌ 2H. With y dissociated, y² = K/(K + 4P), and x, n, α, κ and cp follow
    in closed form.
13. A single species: ideal-gas values, α = κ = 1.
14. Graphite forms where the activity had passed one, lowers G there, and
    changes nothing elsewhere. cp_j > a_Cj cp_s for all gases from 300 to
    6000 K. Carbon that no gas can hold needs graphite.
15. 10⁻⁶ to 10⁻¹² of nitrogen by mass changes the other gases in proportion.
16. A warm start finds the same state in less than half the iterations. Single
    precision finds it to 2·10⁻⁴.
17. Everything §4.7 refuses gets its status, and NaN in every number.
18. The mixtures that went round in circles (§4.5) converge. Random tables of one
    to seven gases converge wherever the gases span their elements.
19. Steam in equilibrium: its pressure over the activity of water is the vapour
    pressure. Soot counts in h, s and cp of a frozen gas.

Reactants

20. The four liquids carry their assigned enthalpies. Mixing conserves mass,
    atoms and enthalpy. A gas at 298.15 K has its heat of formation.
21. Streams refuse what is not a kilogram of something.

Rocket

22. Hydrogen atoms that may not recombine follow the formulas of γ = 5/3: at
    ε = 3, M = 3, T_c/4 and p_c/32.
23. ρu is largest at the throat, by trial of neighbouring pressures.
24. s, h + u²/2 and ρuA are conserved. Momentum closes: u du = −dp/ρ, summed by
    Simpson's rule from throat to exit, gives the velocity that the energy gave.
    Thrust equals momentum flux plus pressure on the exit plane.
25. Shifting > frozen from the throat > frozen from the chamber, in impulse.
26. An exit given by the pressure found for an area ratio is the same exit.
27. The kink of §6.2: near O/F 1.0145 the throat sits at the edge of the soot.
28. Refusals: area ratio below one, exit pressure above the throat's.

Effective γ

29. γ → C_v → γ and γ → π_e → γ. C_v equals Sutton Eq. 3-30 with p_a = 0.
30. C_v falls with γ from ε = 2 on, and not at 1.7. Methane at O/F 2.6 and 1 bar
    has a γ at ε = 2 if it shifts, and none if it freezes at the throat.
31. A `FlightEngine` built from c* and γ has the thrust of the expansion in
    vacuum and at sea level, and an exit pressure 5 % too high.

Preburner

32. (8.2) against an enthalpy balance done outside; no gas of the table has less
    enthalpy than its atoms are worth, and graphite has (§8.2).
33. (8.3) against an independent calculation; r ≥ r_c gives equilibrium.
34. The table of §8.4 and its bounds 0.88 and 1.12; the 1 ms column of §8.3.
35. Hydrogen and oxygen-rich methane: all descriptions agree. RP-1 is refused.

From outside

36. NASA CEA2, example 8 [D]: ten properties of chamber and throat, five exits.
37. NASA `cea` 3.3.4 [E]: methane, hydrogen, RP-1; 97 to 300 bar; shifting and
    frozen; ε from 2 to 165. Both within 10⁻⁵, the difference of R; traces
    within 3·10⁻⁵, and exit pressures within 5·10⁻⁵, where CEA stops searching.
38. Cantera 3.2.0 with the same species data: 26 states from 300 to 5900 K and
    0.01 to 1000 bar, and 6 with graphite, within 3·10⁻⁷, the gaps of §2.2.
39. The books: §16.

*The C++ tests go other ways.* O, N and H follow from statistical mechanics,
Sackur–Tetrode and the levels of their electrons. Heats of formation, entropies
and the vapour pressure of water are those of CODATA; steam at its boiling point
has the activity 1/φ of its fugacity coefficient. Printed fits meet to their last
digits. Tables of three gases are solved by bisection of the law of mass action,
the water-gas shift and soot beside CO and CO2 in closed form. In the full table
no reaction among any five gases lowers G; G = Σ b_i λ_i (Euler); the derivatives
obey their definitions and Maxwell's relation. The shifting nozzle is integrated
by RK4 from (T, p) solves alone, a monatomic gas has rational area ratios, and
staged combustion ends where direct combustion does. The numbers of `cea` 3.3.4
are met too.

*Mutations.* 91 changes of a sign, a factor, a rule or a digit were made in the
Rust and 44 in the C++, one at a time. The module's own tests now find all but
three, which reach the same state by another path: a temperature step in T
instead of 1/T, no test of the dual value (§4.5), and a search for the exit that
starts every solve from the throat or the chamber. The golden tables find the
first of these as well. Several tests in both languages exist because a mutation
survived without them.

**Reference values** of this module, double precision, for the second
implementation. Liquid oxygen and methane at O/F 3.6 and 300 bar, shifting,
ε = 40:

| b_C, b_H, b_O, mol/kg | 13.550995567, 54.203982269, 48.914877786 |
|---|---|
| h, J/kg | −1526629.08685 |
| T, K; M̄, kg/mol; ρ, kg/m³ | 3762.40544530; 0.0226289353107; 21.7012922836 |
| s, cp, cp_f, J/(kg K) | 11444.0292634; 6080.70883133; 2304.49971890 |
| α, κ, γ_s | 1.59758357413; 1.03515703433; 1.13515597644 |
| π_C, π_H, π_O | −15.2054175191; −9.39066421940; −14.5179136907 |
| x of H2O, CO, CO2 | 0.510965093195; 0.154440445583; 0.152123059165 |
| x of OH, H2, O2 | 0.0694426343833; 0.0600727063005; 0.0289992334078 |
| activity of carbon | 1.79377660487·10⁻⁵ |
| c*, c_v, m/s | 1850.94378844; 3638.70669942 |
| p_e, Pa; γ by thrust | 78277.8336903; 1.13077265213 |
| frozen from the throat: c_v; p_e; γ | 3465.66859323; 60029.3876888; 1.21134856691 |
| frozen from the chamber: c*; c_v; p_e; γ | 1817.87092236; 3415.97618039; 59051.0440078; 1.20488409504 |

The same liquids at O/F 0.3 and 300 bar:

| | T, K | M̄, kg/mol | cp, J/(kg K) | γ_s | |
|---|---|---|---|---|---|
| equilibrium, gas | 947.340945136 | 0.0173811319401 | 5798.98289323 | 1.13261612587 | activity of carbon 3.644270953 |
| with graphite | 942.883214254 | 0.0155213590741 | 5755.41751595 | 1.14064113639 | n_s 7.6201016117 mol/kg |
| complete combustion | 1019.91396732 | 0.0181285908174 | 3801.61229252 | 1.13719463096 | |
| core, r_c = 1.9 | 737.094795720 | 0.0158486681705 | 3198.54244632 | 1.19619680580 | |

Standard states:

| | T, K | cp/R | h/RT | s/R |
|---|---|---|---|---|
| H2O | 500 | 4.236549619675 | −56.503930714299 | 24.839642106101 |
| H2O | 3500 | 7.006072663709 | −2.933913472190 | 35.584342277959 |
| graphite | 1500 | 2.874151704187 | 1.864322554790 | 4.054556177071 |

NASA's `cea` 3.3.4 gives 3762.40688 K, 1850.950572 and 3638.718367 m/s for the
first case with its larger R.

**The C++ twin** was written from this note and from `thermo.inp`, before its
author had read the Rust. It reproduced every number of the tables above on its
first run. The same inputs then went through both languages: 319 648 random
mixtures, over up to fourteen decades, by (T, p), (h, p) and (s, p), and 30 000
nozzles and preburners. In 108 of the first 159 492 mixtures one converged and
the other did not, always by (h, p) or (s, p), which led to the extra step of
§4.5. Now every status agrees, T, s, cp and γ_s within 1.6·10⁻¹², h within
2.2·10⁻¹² and c* and c_v within 10⁻¹¹.

**This note is enough.** Its author wrote the model a second time from the
equations and the algorithm above and from `thermo.inp`, in Python (3.13.9,
NumPy 2.5.5; not in the repository), and compared it with the Rust module: 1296
equilibria at O/F 0.1 to 100, 0.01 to 1000 bar and 300 to 6000 K, with and
without graphite, and 1620 nozzles at 1 to 300 bar and ε from 1.0001 to 150 with
all three chemistries. Every status agrees. T, M̄, s, cp and γ_s agree within
2·10⁻¹³, c* and c_v within 5·10⁻¹², p_e and T_e within 10⁻¹⁰, the worst at ε =
1.0001: near the throat ln ε grows with the square of x, so its tolerance leaves
p_e least certain there.

## 15. Golden tables

`Cosmos/Rust/tools/emit_thermochemistry_golden.cpp` writes them from the C++,
`golden_tests.rs` computes every row again. The two solvers stop at different
points inside the tolerance of §4.8, so they agree to that and not to the last
digit. All tolerances are relative; h is held to the larger of |h| and p/ρ.

| Table | Rows | Columns | Tolerance | Worst |
|---|---|---|---|---|
| `species` | 301 | T, j; cp/R, h/RT, s/R of 26 gases and graphite, μ/RT of liquid water | 1e−13; water 1e−11 | 2.0e−14; 2.0e−12 |
| `equilibrium` | 126 | what is assigned, p, phase, the b_i; status, the whole state, π_i, x_j | 2e−11; x_j and activities 1e−9 | 8.8e−13; 4.1e−10 |
| `performance` | 63 | fuel, r, p_c, exit, chemistry, phase; status, the point, p_t, T_e, M_e | 1e−10; 5e−9 for p_t, and for the exit at ε = 1.01 | 1.3e−12; 4.7e−13 |
| `preburner` | 22 | description, fuel, r, r_c, p, added enthalpy; status, the state | as `equilibrium` | 2.3e−14; 1.7e−13 |

Mole fractions below 10⁻³⁰ are not compared. The rows hold both sides of the
boundaries of the fits, exact stoichiometry, nitrogen, graphite present, absent
and just formed, the kink of §6.2 and every status.

*Exact stoichiometry in the cold.* There only the traces of dissociation, x_t in
all, say how the oxygen is shared, so a round-off in a balance moves every
potential by eps/x_t. At 310 K x_t is 3·10⁻¹³, itself the round-off of the b_i:
the traces are undetermined, and where eps/x_t exceeds 10⁻¹¹ the fractions are
held to 10⁻¹⁴ absolute instead.

## 16. Findings in the sources

1. **What equilibrium means.** Sutton's Eq. 5–13, dΔG/dn = 0, is the right
   condition: G is stationary against any change of composition. But the sentence
   before it calls the free energies of products and reactants "essentially
   equal", Eq. 5-23 sets their difference to zero, with the propellants as the
   reactants, and Humble says the same before Eq. 4.51 (p. 167), an equation that
   only defines ΔG°. That is not the condition. At the minimum Σ_j ν_j μ_j = 0
   for every balanced reaction among the gases that are there, μ_j being their
   potentials *in the mixture*. ΔG° belongs to K = exp(−ΔG°/RT), and the total G
   of the propellants is far above that of the gas they burn to.
2. **Sutton Table 5-5, oxygen and methane.** The two mixture ratios are
   exchanged. The table gives 3.20 to frozen and 3.00 to shifting flow; every
   other pair has its larger ratio at shifting flow, as §6.6 demands. Exchanged,
   c* and impulse agree with this module within 0.7 %, like hydrogen and RP-1.
3. **Sutton Table 5-10, oxygen and hydrogen.** 900, 1050 and 1200 K at O/F
   0.919, 1.065 and 1.208. An enthalpy balance gives 902, 1037 and 1165 K. The
   gas is steam in hydrogen, so nothing else can differ, and no one enthalpy of
   the reactants fits all three.
4. **Sutton Table 5–2** (scan): the minus sign of the heat of formation of CO at
   298.15 K, 110.527, is missing, and the last column holds the Gibbs energy of
   formation, not the enthalpy its heading names.
5. **Humble Table 4.3** comes from tables of 1952. Its constants for OH and O
   differ from today's by a heat of formation 4.82 kJ/mol higher for OH and 1.65
   lower for O; with that taken out they agree to 1 %. Water is off by up to
   11 %.
6. **Humble Table 4.2** (p. 158) gives liquid H2 −7.03 and liquid O2
   −9.42 kJ/mol; NASA assigns −9.012 and −12.979.
7. **Humble, small things.** Eq. 4.5 has the sign of the work against Eqs. 4.4
   and 4.7. Page 165 prints N_H where the oxygen is meant. Page 171 computes
   with 70.538 where the text has 70.438. Eq. 4.59 (p. 177) defines a third γ.
8. **"Inert methane" is not a safe description of a preburner.** It is right
   that soot and cracking do not happen. But the error of equilibrium has the
   other sign from what that suggests: measured gas is at or below equilibrium,
   and 15 and 28 % below inert methane, the means of the two series of §8.4.

## 17. Not modeled

Finite-rate chemistry as a method; the finite-area combustor, which is in
`ThrustChamberAndInjector.md` §4; real gases (§10); condensation of water in an
exit colder than its dew point, which the activity reports; gases of carbon
alone and hot sooty gas (§2.4, §4.6); vapour of RP-1; helium, argon and metals;
ions; soot that lags behind the gas; layers of different mixture ratio across
the chamber, for which a caller adds the streams of several runs; viscosity and
conductivity of the gas.
