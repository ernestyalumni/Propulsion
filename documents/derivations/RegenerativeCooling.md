# Regenerative, film and radiation cooling of a thrust chamber from energy balances

**Serves:** the thermal design of a liquid-propellant thrust chamber. Given the
contour, the burnt gas, a jacket of rectangular channels and a coolant supply, it
returns wall temperatures, heat flux, coolant temperature and pressure along the
chamber, the heat load and the pressure drop. It also gives the wall temperature
behind a coolant film and that of a radiating nozzle extension.
**Builds on:** `CryogenicPropellantProperties.md` (states and transport
properties of the coolant), `ChemicalEquilibrium.md` (burnt gas),
`NozzlePerformance.md` (contour), `SolidRocketMotorGasGenerator.md` (area-Mach
relation), `ThrustChamberAndInjector.md` (subsonic root, chamber geometry, wall
stress), `NumericalFoundations.md` (Brent's method).
**Used by:** cycle (heat load, outlet state and pressure drop of the coolant),
thrust chamber (wall loads).
**Modules:** Rust
`Cosmos/Rust/cosmos_propulsion/src/liquid_engine/cooling/`, C++
`Cosmos/Source/Propulsion/LiquidRocketEngine/Cooling/`, golden vectors in
`Cosmos/Rust/golden/cooling_*.tsv`.

SI units, absolute pressures. Sutton = *Rocket Propulsion Elements*, 9e; Humble =
*Space Propulsion Analysis and Design*. Page numbers are printed folios. Web
sources [W1]–[W11] are listed in §18, read 2026-12-25.

## 0. What each source contributes

| Source | What this model takes from it |
|---|---|
| **Sutton** | Series resistances 8-14 to 8-18 (pp. 311–312) and the sum over the wall 8-19; pipe-flow forms 8-20, 8-21 and Bartz's form 8-22 (pp. 312–313); friction loss 8-11 (p. 296); Colburn's form for the coolant 8-24 and the equivalent diameter (p. 318); coolant energy balance 8-25 (p. 321); radiation 8-26 (p. 321); share of radiation, 5 to 35 percent (p. 286) and 3 to 40 percent (p. 321); Example 8–1 (pp. 313–315). |
| **Humble** | Recovery factor 3.178 and driving temperature 3.179 (pp. 131–132); series resistances 3.184 (p. 133); film coefficients 3.185, 3.186 (pp. 133–134); control volume of a cooled segment 5.49 (p. 238); radiation-cooled wall 5.51 (p. 240); liquid film 5.52 (p. 241); worked example (pp. 135–136). |
| **Huzel & Huang; Hill & Peterson** | Not on this machine. The roadmaps record that Huzel ch. 4 treats gas-side and coolant-side heat transfer and regenerative, film and ablative cooling, and that Hill ch. 4 treats the boundary layer and Reynolds' analogy and ch. 11 rocket heat transfer. No equation of either is used or cited. |
| **NASA and JPL reports** | Closed form with its property correction and the recovery factor Pr^(1/3) [W1]; mixture rule and transport data of burnt gas [W2, W3]; gaseous film cooling [W4]; practice and its uncertainty [W5]; methane as a coolant, curvature enhancement [W6]; conductivity of a copper alloy [W7]. |
| **Thesis and papers** | Correlations for supercritical methane with their errors, roughness and curvature factors, radiation of the gas [W8]; friction factor for every Reynolds number [W9]; definition of the averaged Prandtl number of Bishop's correlation [W10]. |

**Where the books disagree or are wrong.** "Printed" is what the scanned text
says; no page image was at hand.

| Where | Printed | Here | Section |
|---|---|---|---|
| Sutton 8-22 | density ratio (ρ_am/ρ′) without an exponent | (ρ_am/ρ′)^0.8, which the film-temperature form requires and [W1] has. For a cooled throat 8-22 as printed is 10 percent high | 4.2 |
| Sutton Example 8–1 | liquid film coefficient 205 900 W/(m² K), wall of 0.445 mm | Table 8–4 follows from 20 590 W/(m² K), a tenth, and a wall of 0.73 mm. With the printed data T_wl = 313.0 K where the table has 330.5 K | 16 |
| Sutton Table 8–4, 12.5 percent liquid film | T_wl = 397.8 K beside T_wg = 460.0 K | 457.8 K beside 464.2 K: a wall drop of 62 K does not fit rows with 6 to 7 K | 16 |
| Humble p. 131 | T_aw < T₀ because the hot gas near the wall radiates heat back into the free stream | it is so without any radiation, because heat diffuses faster than momentum when Pr < 1 | 3 |
| Humble p. 132 | "at the throat the recovery factor is one" | r does not depend on the place; at M = 1 the *temperature* T_aw is within 1 percent of T₀, because (γ − 1)/2 is small | 3 |
| Humble 3.181, 3.184 | T₀ as the driving temperature | T_aw, as his own 3.179 has it | 3 |
| Humble 3.185, Sutton 8-20 | constants 0.026 and 0.023 for the same pipe flow, Pr^0.4 | 0.026 belongs to properties at the film temperature, 0.023 to those of the bulk | 4 |
| Sutton 8-24 | St Pr^(2/3) = 0.023 Re^−0.2, that is Nu ∝ Pr^(1/3) | Pr^0.4 for the coolant [W6, W8]; the two differ by Pr^0.067, 5 percent at Pr = 2 | 8.1 |

## 1. The system

```text
      gas  T0, p_c             liner            channel             closeout
   ------------------------->  |  t  |#########################|  (no heat)
   adiabatic wall T_aw         |     |  a wide, H deep, N of    |
                      T_wg     |     | T_wc   coolant T_b, p    |
         q = h_g (T_aw - T_wg) + q_rad     ribs, delta thick
```

Steady state. Heat crosses three resistances in series: the boundary layer of the
gas, the liner, and the boundary layer of the coolant, whose wetted surface is
enlarged by the ribs.

| Symbol | Unit | Meaning |
|---|---|---|
| s | m | length along the wall, zero at the first station (injector end) |
| r, r_t | m | gas-side radius, at the throat |
| M, ε | – | Mach number, area over throat area |
| T₀, p_c, c\* | K, Pa, m/s | stagnation temperature and pressure, characteristic velocity |
| γ | – | ratio of heat capacities, constant over the expansion |
| μ, λ, c_p, Pr | Pa s, W/(m K), J/(kg K), – | transport properties, frozen heat capacity, Prandtl number |
| T_aw | K | adiabatic wall temperature |
| T_wg, T_wc | K | wall temperature on the gas side, on the channel floor |
| T_b, p, ρ, u | K, Pa, kg/m³, m/s | bulk state and mean velocity of the coolant |
| h_g, h_c | W/(m² K) | coefficients of heat transfer |
| q | W/m² | heat flux into the gas-side surface |
| k(T) | W/(m K) | conductivity of the liner and the ribs |
| N, a, H, t, δ | –, m | number of channels, width, depth, liner thickness, rib thickness |
| A, D, G | m², m, kg/(m² s) | section of one channel, hydraulic diameter, mass flux |
| ṁ | kg/s | coolant flow of all channels |
| h, h₀ | J/kg | enthalpy, h + u²/2 |

**Assumptions of the whole model**, each repeated where it enters: steady state;
no conduction along the wall; every channel alike and the same flow in each; one
bulk temperature per section of a channel; the gas outside its boundary layer is
the isentropic one-dimensional flow, unchanged by the heat it loses.

## 2. Transport properties of the burnt gas

**Pure species** [W3]. For the viscosity and the conductivity of species i

```text
ln x_i = A ln T + B/T + C/T^2 + D                                      (2.1)
```

with the viscosity in micropoise (10⁻⁷ Pa s) and the conductivity in µW/(cm K)
(10⁻⁴ W/(m K)). The table `gas_transport.rs` holds the two intervals of `trans.inp`
below 5000 K for the eighteen gases of `Species` that the file has: H₂, H, O₂, O, OH,
H₂O, CO, CO₂, CH₄, C₂H₂, C₂H₄, C₂H₆, N₂, N, NO, NO₂, NH₃, HCN. The file has nothing
for O₃, HO₂, H₂O₂, CH₃, HCO, HCHO, COOH and HCOOH.

Range: 500 to 5000 K. H, O, N and OH have one interval, from 1000 K, which is
continued below; radicals occur there only in a gas that is held frozen. The lower
limit is where this ends: the viscosity fit of H has its minimum at 487 K.

**Mixture** (RP-1311 Eqs. 5.3 to 5.6 [W2]), with x_i the mole fraction among the
species that have data and M_i the molar mass:

```text
mu     = sum_i x_i mu_i     / (x_i + sum_{j/=i} x_j phi_ij)            (2.2)
lambda = sum_i x_i lambda_i / (x_i + sum_{j/=i} x_j psi_ij)            (2.3)
phi_ij = (1/4) [1 + (mu_i/mu_j)^(1/2) (M_j/M_i)^(1/4)]^2 [2 M_j/(M_i + M_j)]^(1/2)
psi_ij = phi_ij [1 + 2.41 (M_i - M_j)(M_i - 0.142 M_j)/(M_i + M_j)^2]
```

Each species is slowed by its own kind and, weighted by φ, by the others; for equal
molecules φ = ψ = 1 and the mixture is the pure gas. CEA replaces φ by measured
interactions for some pairs (its Eq. 5.7). That is left out: for hydrogen burnt in air
at 3000 K the viscosity is 2.8 percent and the conductivity 2 to 3.5 percent below
NASA's reference output. λ is the *frozen* conductivity; the heat carried by recombination is discussed in
§4.4.

The function refuses a gas of which species without data make up more than 1 percent (a
chosen limit; the largest such fraction in burnt oxygen and methane at 300 bar is
3·10⁻⁴).

Pr = μ c_p/λ uses the frozen heat capacity `GasState::frozen_heat_capacity`, because λ
is frozen too. Mixing the equilibrium c_p with the frozen λ is a common mistake: near
3700 K and 300 bar it gives a Prandtl number 2.6 times too large.

## 3. The adiabatic wall temperature

A wall that takes no heat brings the gas to rest, so the kinetic energy turns into
heat; part of that heat diffuses outward before it can warm the wall. The recovery
factor is the part that stays,

```text
r = (T_aw - T)/(T_0 - T).                                              (3.1)
```

For a turbulent boundary layer r = Pr^(1/3) ([W1], text to its Eq. 65; Humble p. 132
gives the constant 0.91 to Mach 4, which is Pr = 0.75). For Pr = 1 heat and momentum
diffuse alike, all kinetic energy is recovered and T_aw = T₀. With Θ = 1 + (γ − 1)M²/2
and T = T₀/Θ,

```text
T_aw = T_0 [1 + r (Theta - 1)]/Theta = T_0 [r + (1 - r)/Theta].        (3.2)
```

The second form shows the limits: T₀ at M = 0, r T₀ for M → ∞.

## 4. The gas-side coefficient

### 4.1 The form

For turbulent flow along a smooth wall the Stanton number depends on Re^(−0.2) and
Pr^(−0.6). Bartz fits the constant to boundary-layer solutions for a nozzle and takes
all properties at the reference temperature T_am = (T_wg + T)/2, halfway between the
wall and the free stream (Eqs. 47 to 49 of [W1]):

```text
h_g D/lambda_am = 0.026 (rho_am v D/mu_am)^0.8 Pr^0.4.                 (4.1)
```

D is the local diameter, v the free-stream velocity. The boundary layer is taken to
have forgotten its beginning, so the *local* mass flux decides.

### 4.2 Referred to stagnation values

Write λ = μ c_p/Pr, and assume that c_p and Pr do not change between T_am and T₀:

```text
h_g = (0.026/D^0.2) (c_p mu_am^0.2/Pr^0.6) (rho_am v)^0.8
    = (0.026/D^0.2) (c_p mu_0^0.2/Pr^0.6) (rho v)^0.8
      (rho_am/rho)^0.8 (mu_am/mu_0)^0.2.                               (4.2)
```

This is Sutton 8-22 with the exponent 0.8 on the density ratio, which his printed
equation lacks. Next, continuity in a choked nozzle: ρ v = (p_c/c\*)(A_t/A), and
D = D_t (A/A_t)^(1/2), so D^(−0.2) = D_t^(−0.2) (A_t/A)^0.1 and the two powers of the
area add to 0.9:

```text
h_g = B (A_t/A)^0.9 sigma,
B = (0.026/D_t^0.2) (mu_0^0.2 c_p,0/Pr_0^0.6) (p_c/c*)^0.8 (D_t/r_c)^0.1.   (4.3)
```

The factor (D_t/r_c)^0.1, with r_c the radius of curvature of the wall at the throat in
an axial plane, is empirical ([W1], text to Eq. 47).

**The property correction σ.** Pressure is constant across a boundary layer, so
ρ_am/ρ = T/T_am. The viscosity follows μ ∝ T^ω. With T = T₀/Θ,

```text
T_am/T = (1/2)(T_wg/T_0) Theta + 1/2 =: Y,
mu_am/mu_0 = (T_am/T_0)^omega = (Y/Theta)^omega,
sigma = Y^(-0.8) (Y/Theta)^(omega/5)
      = 1/[ Y^(0.8 - omega/5) Theta^(omega/5) ].                       (4.4)
```

ω = 0.6 gives the exponents 0.68 and 0.12 that are usually quoted [W8, Eq. 3.8]. Here
ω comes from the gas itself, as the slope of ln μ over ln T between 0.6 T₀ and T₀ at
the composition of the chamber. 0.6 T₀ is chosen, the T_am of a well-cooled throat. For
burnt oxygen and methane at 300 bar ω = 0.73; at a throat with T_wg = 0.24 T₀ that gives
a σ 1.4 percent below that of ω = 0.6. Any ω in [0, 4) is admitted: from 4 on σ would rise
with the wall temperature.

**Reference states, once more.** p_c and T₀: stagnation. c\*: delivered. μ₀, c_p,0,
Pr₀, γ: composition and temperature of the gas at rest in the chamber, c_p and Pr
frozen. D_t: throat diameter. T_wg: gas-side wall temperature, so (4.3) is implicit in
the wall temperature.

### 4.3 The book's units

The constant 0.026 has no unit: (4.1) relates pure numbers, so (4.3) holds in any set
of units in which force does not appear as a separate unit. The usual American form has
p_c in lbf/in², c\* in ft/s, lengths in inches, μ in lbm/(in s), c_p in Btu/(lbm °F) and
h_g in Btu/(in² s °F). There the pressure needs the factor g_c = 32.174 lbm ft/(lbf s²):

```text
p_c g_c/c* : (lbf/in^2)(lbm ft/(lbf s^2))/(ft/s) = lbm/(in^2 s),
D^-0.2 mu^0.2 c_p (rho v)^0.8 :
   in^-0.2 (lbm/(in s))^0.2 (Btu/(lbm F)) (lbm/(in^2 s))^0.8 = Btu/(in^2 s F).
```

1 Btu/(in² s °F) = 1055.05585 J/(0.0254² m² s (5/9) K) = 2.943612·10⁶ W/(m² K). The
test evaluates (4.3) in both systems.

### 4.4 How wrong it is

- Measured flux in an oxygen/methane chamber at 96 bar: the correlation lies about 25
  percent above the measured peak ([W8], p. 23, after Tamura). NASA's monograph calls
  such predictions a rough guide and puts the largest error near the injector [W5].
- Heat is driven by enthalpy, not by temperature, when the gas recombines in the cold
  part of the boundary layer: q = (h_g/c_p)(h_aw − h_w) ([W1], Eq. 79). For O/F 3.6 at 300
  bar, T₀ = 3766 K and T_w = 800 K the enthalpy difference to equilibrium gas at the
  wall is 8.51 MJ/kg, to frozen gas 6.21, and c_p,0 (T₀ − T_w) is 6.85 (Cantera 3.2.0,
  gri30.yaml). So (4.3) with frozen c_p and a temperature difference lies between the
  two: 10 percent above frozen, 20 percent below equilibrium.
- Injector pattern, soot and fuel-rich wall layers change the flux by tens of percent.

All of this can only be calibrated. `BartzCorrelation` therefore has a **multiplier**, a
required input; 1 is the correlation as published. r_c is an input too: where the arcs
before and behind the throat differ, their mean is a common choice (h_g changes by the
tenth power only).

## 5. Radiation of the gas

Steam and carbon dioxide radiate; H₂, O₂ and N₂ do not (Sutton p. 322). The only closed
form found with a stated origin is [W8, Eqs. 3.9, 3.10]:

```text
q_H2O = 5.74 (p_H2O R/10^5)^0.3 (T/100)^3.5,
q_CO2 = 4.00 (p_CO2 R/10^5)^0.3 (T/100)^3.5      W/m^2,                (5.1)
```

partial pressures in Pa, local radius R in m, static gas temperature T. It rests on
small oxygen/kerosene chambers at 80 bar; its authors state no accuracy. The power of
p R would grow without end, but no gas radiates more than a black body:

```text
q_rad = min(q_H2O + q_CO2, sigma T^4),   sigma = 5.670374419e-8 W/(m^2 K^4).  (5.2)
```

The wall is taken as black and its own radiation is left out: at 800 K that is 23
kW/m² against megawatts. So (5.2) errs on the hot side. It is an option of the gas
side; without it q_rad = 0. At 300 bar it is an extrapolation by a factor of four in
pressure, and the black body is the only firm bound.

## 6. Conduction through the liner

One-dimensional steady conduction across a plate of thickness t: q = −k(T) dT/dx is
constant, so integrating over the thickness

```text
q t = int_{T_wc}^{T_wg} k(T) dT = K(T_wg) - K(T_wc).                   (6.1)
```

K is Kirchhoff's transform. It makes the problem linear in K whatever k does, and it is
strictly increasing because k > 0, so T_wg follows uniquely from T_wc and q.

**Plate instead of shell.** For a cylinder the thickness in (6.1) becomes r ln(1 + t/r)
= t (1 − t/(2r) + …): 0.3 percent for 0.7 mm on 110 mm. Left out.

**Data.** `WallConductivity` holds k at increasing temperatures T_j and is linear
between them. Then K is a quadratic in each interval, exactly the trapezoid sum at the
knots. Its inverse: find the interval with K_j ≤ K < K_{j+1}, and with Δ = K − K_j and
slope b = (k_{j+1} − k_j)/(T_{j+1} − T_j) solve k_j τ + b τ²/2 = Δ in the form without
cancellation,

```text
T = T_j + 2 Delta/(k_j + sqrt(k_j^2 + 2 b Delta)).                     (6.2)
```

The root exists: k_j² + 2bΔ is the square of k at the answer. Outside the data k is
continued as a constant *during the search only*; a solution whose wall temperatures lie
outside the data is refused with `WallTemperatureOutsideData`. A conductivity that nobody
measured is an invented number, as is a wall hotter than the last point.

**Copper alloy GRCop-84** (Cr₂Nb-strengthened copper), fit to five powder lots,
[W7, Eq. 17]:

```text
k = 6893 - 3466 L + 599.5 L^2 - 34.18 L^3,   L = ln T,   W/(m K).      (6.3)
```

The data run from about 85 to 1173 K; the scatter S is 6.6 W/(m K). `grcop_84()` tabulates
(6.3) from 90 K in steps of 10 K to 1170 K and at 1173 K; between the points it is less
than 0.6 W/(m K) off. Other materials are inputs.

## 7. Ribs as fins

A rib of thickness δ and depth H stands on the liner, wetted on both sides by coolant at
T_b, and ends on the closeout, which takes no heat. Its temperature is taken as uniform
over the thickness, good while h_c δ/(2k) ≪ 1. For the excess θ(z) = T(z) − T_b, energy
in a slice dz per unit length of chamber:

```text
k delta theta'' = 2 h_c theta,  theta(0) = T_wc - T_b,  theta'(H) = 0,
theta = theta(0) cosh(m (H - z))/cosh(m H),   m = (2 h_c/(k delta))^(1/2).  (7.1)
```

The heat that enters at the base is −kδθ′(0) = kδ m tanh(mH) θ(0). Over the heat that the
2H of wetted surface would take at the base temperature,

```text
eta = k delta m tanh(mH)/(2 h_c H) = tanh(mH)/(mH).                    (7.2)
```

η → 1 − (mH)²/3 for a short or conductive rib; for mH → ∞ the rib takes
(2 h_c k δ)^(1/2) θ(0), however deep it is. One pitch of the jacket has one floor of
width a and one rib with two sides, so per unit length of one channel

```text
q'_c = h_c (a + 2 eta H)(T_wc - T_b).                                  (7.3)
```

k is taken at T_wc, the hottest point of the rib. The closeout would conduct some heat to
the far side of the channel; leaving it out errs on the hot side. The rib is as thick
as the channels leave it at their floor, δ = 2π(r + t)/N − a.

**How good this is.** At the throat of the chamber of §15 h_c δ/(2k) is 0.5, not ≪ 1, and
heat has to converge from the whole pitch onto floor and rib root. Two-dimensional
conduction in half a pitch (finite volumes with SciPy, 80 cells across, k = 310
W/(m K), h_g = 57 000, h_c = 411 646 and 196 515 W/(m² K), a = δ = 0.795 mm, t = 0.6 mm,
H = 6 mm) gives 885.8 and 1068.2 K at the hottest point where the model has 874.1 and
1048.2 K, and a flux 0.3 and 0.5 percent lower. So the model is 12 to 20 K too cold there.

## 8. The coolant

### 8.1 Heat transfer

With bulk properties, Re = G D/μ, Pr = μ c_p/λ, D = 4A/perimeter = 2aH/(a + H)
(Sutton p. 318):

| `CoolantCorrelation` | Nu = h_c D/λ | Where and how good |
|---|---|---|
| `DittusBoelter` | 0.023 Re^0.8 Pr^0.4 | used for methane by Rocketdyne [W6, Eq. 23]; within 3 percent of CFD for methane supercritical in pressure *and* temperature, far downstream [W8, Eq. 3.13] |
| `Taylor` | 0.023 Re^0.8 Pr^0.4 (T_b/T_wc)^0.57 | below 17 percent for methane above the critical pressure and *below* the critical temperature [W8, Eq. 3.14] |
| `Bishop` | 0.0069 Re^0.9 P̄r^0.66 (ρ_w/ρ_b)^0.43 | 23 percent for methane that crosses the critical temperature, rectangular channels heated from one side [W8, Eq. 3.15] |
| `Prescribed(h)` | – | a measured or calculated coefficient |

P̄r uses the mean heat capacity (h(T_wc) − h(T_b))/(T_wc − T_b) at the bulk pressure
[W10], which is what the layer between wall and bulk has to be heated by; [W8] prints the
bulk Prandtl number there. For T_wc → T_b both are the same.

The driving temperature is that of the floor less the static temperature of the bulk. The
kinetic energy of the coolant is left out of it: by section 3 the floor of an unheated channel
would be r u²/(2 c_p) warmer than the bulk, about 4 K for methane at 180 m/s. That makes the floor
too cold by as much, which is not on the safe side.

The printed forms of the last two have an entrance factor in D/x. It is left out (x → ∞):
it raises h_c of Bishop's form by 2.4 D/x, so the first centimeters come out too hot.

**Range.** The correlations are for turbulent flow. Below Re = 10⁴ the march stops with
`CoolantNotTurbulent`. No upper end was found stated with the methane forms. A large engine
works above 10⁶, which is best taken as extrapolated.

**What they miss.**

- *Deterioration.* When the wall is above and the bulk below the pseudo-critical
  temperature, a gas-like layer of low density and conductivity covers the wall, and the
  wall temperature shows a local peak: 805 K in a calculated smooth channel at 53 bar, 1.2
  critical pressures; a sand roughness of 10 µm nearly removes it ([W8], §5.2). None of the
  forms predicts the peak; Bishop's ratios follow the trend. No sourced limit was found from
  which on the phenomenon is absent. The properties vary ever less sharply with pressure, and
  a booster-class jacket works at ten critical pressures and more.
- *Stratification.* A deep channel heated from below has a hot layer at the floor and cold
  coolant at the top. One bulk temperature cannot show that; it makes the predicted floor
  too cold for deep channels.
- *Boiling.* Below the critical pressure the wall may exceed the saturation temperature.
  Nucleate boiling then cools better than any of the forms, until the critical flux
  (Sutton pp. 318–319). The march computes no critical flux. It reports `wall_may_boil` where
  the bulk is liquid and its pressure is below the vapor pressure at T_wc. Above the last
  temperature that the propellant has a vapor pressure for (for methane just below the
  critical one) the last value counts; for RP-1, whose data end at 490 K and 1 bar, that
  misses boiling on hotter walls.
- *Coking and cracking* of the coolant at the wall.

**Roughness and curvature.** Roughness raises heat transfer less than friction [W8,
Eqs. 3.18, 3.19]: with ξ = f_rough/f_smooth ≥ 1 and c = 1.5 Pr^(−1/6) Re^(−1/8),

```text
Psi = xi [1 + c (Pr - 1)]/[1 + c (Pr xi - 1)].                         (8.1)
```

Ψ = 1 at ξ = 1. The bracket is the resistance of the viscous sublayer over that of the
core; roughness thins the core's part only. A bend drives secondary flow; for the wall
on the outside of the bend, as at the throat,

```text
Psi_c = [Re (D/(2 R_c))^2]^(1/20)                                      (8.2)
```

with R_c the radius of the bend [W8, Eq. 3.17]; Rocketdyne cut the factor off at 1.4 [W6,
p. 32]. The function `curvature_factor` returns (8.2) between 1 and 1.4. The march does not
guess where the bends are: each section has a factor `coolant_enhancement`, 1 when nothing
is known.

### 8.2 Friction

Darcy's factor f with sand roughness e, for all Reynolds numbers [W9, Eqs. 6, 7]:

```text
f = 8 [ (8/Re)^12 + (P + Q)^(-3/2) ]^(1/12),
P = [2.457 ln( 1/((7/Re)^0.9 + 0.27 e/D) )]^16,   Q = (37530/Re)^16.   (8.3)
```

All properties in it are those of the bulk; no correction for the hot layer at the wall was
sourced. It returns 64/Re for laminar flow and Colebrook's implicit equation within 3 percent for
turbulent flow (tested to 3.5 percent up to e/D = 0.05).

Momentum of the coolant in a section of varying area A(s), wall shear τ = f ρu²/8 on the
perimeter 4A/D:

```text
A dp + rho u A du = - tau (4A/D) ds
dp/ds = - G du/ds - f G^2/(2 rho D),       G = mdot/(N A).             (8.4)
```

The first term is the acceleration, by heating and by a narrowing channel; the second is
Sutton 8-11. Losses in manifolds and bends are not in it.

### 8.3 Energy

The coolant takes all the heat, and its *total* enthalpy rises:

```text
mdot dh_0/ds = 2 pi r q,      h_0 = h(T_b, p) + u^2/2.                 (8.5)
```

No heat capacity appears: h is that of the real fluid, with its peak of c_p near the
critical point. Humble 5.49 and Sutton 8-25 are the case of constant c_p and small u.

## 9. The balance at one station

Everything about one station follows from T_wc:

```text
Q(T_wc)    = h_c(T_wc) (a + 2 eta(T_wc) H)(T_wc - T_b)      per channel, W/m
q_c        = Q N/(2 pi r)                                    on the gas side
T_wg(T_wc) = K^{-1}( K(T_wc) + q_c t )
R(T_wc)    = h_g(T_wg)(T_aw - T_wg) + q_rad - q_c = 0.                 (9.1)
```

**One root.** At T_wc = T_b, q_c = 0 and T_wg = T_b, so R = h_g(T_aw − T_b) + q_rad > 0 for
a wall that is heated at all (otherwise `WallNotHeated`). As T_wc grows, T_wg grows; the gas
side falls (shown below). The coolant side grows for constant h_c, for Dittus–Boelter, and for
Taylor, where T_wc^(−0.57)(T_wc − T_b) increases. So R falls through zero once. For Bishop's
form Q ∝ (Δh)^0.66 (ΔT)^0.34 ρ_w^0.43, and near the critical point the falling density can
win: then there may be three roots. The bracket starts at the cold end and Brent's method finds
one of them; this is a limit of the form and not a prediction of deterioration.

**No root.** Below the critical pressure Δh and ρ_w of Bishop's form jump at the boiling point,
and Q with them. Methane at 20 bar in a channel of 2 mm with G = 13 333 kg/(m² s) and a bulk
of 150 K takes 1.85 MW/m² just below 165.87 K and 2.26 MW/m² just above; with a bulk of 130 K
the flux falls there instead, from 3.58 to 2.99 MW/m². If the gas gives a flux inside an upward
jump, nothing balances. A search that halves its interval ends at the jump all the same, so the
two fluxes are compared afterwards: if they differ by more than 10⁻³ the answer is
`HeatFluxJumps`.

*The gas side falls.* With b = 0.8 − ω/5 < 1 and Y = (1 + Θ T_wg/T₀)/2, h_g ∝ Y^(−b), and

```text
d/dT_wg [Y^-b (T_aw - T_wg)] = -Y^-b [1 + b (T_aw - T_wg) Y'/Y],   Y'/Y = Theta/(T_0 + Theta T_wg).
```

The bracket exceeds 1 for T_wg < T_aw; for a wall above T_aw, which radiation can bring about,
|T_aw − T_wg| Y'/Y < Θ T_wg/(T₀ + Θ T_wg) < 1, so it stays above 1 − b > 0.

**Bracket.** The upper end starts at T_aw, or at 2T_b if that is higher, and is doubled
until R ≤ 0 (at most 20 times); without radiation T_aw already does it, because there
T_wg ≥ T_aw. Brent's method runs to the last digit (tolerance zero): with a large h_c the
difference T_wc − T_b is small and carries the flux. The flux reported is the gas side's,
h_g(T_aw − T_wg) + q_rad.

**Bishop beyond the fluid's data.** While the search tries a wall hotter than the coolant's
equation of state goes, the wall state is taken at the highest temperature that the
propellant module names. The root is then checked: if T_wc itself lies beyond, the march
returns the propellant's error.

**Closed form for constant coefficients:** q = (T_aw − T_b)/(1/h_g + t/k + 1/h_c) (Sutton
8-15), with h_c the effective value h_c(a + 2ηH)N/(2πr). It is the check of (9.1).

## 10. The march

**Unknowns** at station i: h₀ and p. **Order of the stations:** with counterflow the coolant
enters at the last station and leaves at the first, with co-flow the reverse. The gas is not
changed by the heat it loses, so this is an initial-value problem in both cases.

**Scheme.** Trapezoidal rule, from station i to the next, j, along the coolant, with
F = 2πr q, S = f G²/(2ρD) and Δs > 0 the length of the wall between them:

```text
h_0,j = h_0,i + (ds/(2 mdot)) (F_i + F_j)                             (10.1)
p_j   = p_i - (1/2)(G_i + G_j)(u_j - u_i) - (ds/2)(S_i + S_j)         (10.2)
u = G/rho(h, p),   h = h_0 - u^2/2.                                   (10.3)
```

(10.2) discretizes the acceleration so that for a fluid of constant density it is Bernoulli's
law exactly: ½(G_i + G_j)(u_j − u_i) = ½ρ(u_j² − u_i²). For a channel of constant area it is
G(u_j − u_i), which is the exact integral.

**Solving a step.** F_j, S_j and u_j depend on the unknown state. Start from the state at i and
repeat: state from (h₀,j − u_j²/2, p_j); transport properties; §9; then (10.1) to (10.3). The
map contracts, because Δs F′/(2ṁ) is the share of the temperature difference that one step
takes up, and u²/2 changes with ρ by βu²/c_p ≪ 1. Stop when T and p change by less than
10⁻¹⁰ (relative; 256 machine epsilons if that is more, as in `f32`); more than 1000
repetitions are an error. Near the speed of sound each repetition leaves about M² of the
error, M the coolant's Mach number, and friction adds to it: with M² + small terms = 0.98,
1000 repetitions gain eight digits.

**Steps that are too long.** Two things then go wrong, and both have a name. Where the heat
flux falls steeply with the bulk temperature, Δs F′/(2ṁ) may exceed one: the temperature swings
between two values and the march ends with `DidNotConverge`. And an iterate, not only the
solution, may choke, boil or lose its pressure, which ends the march with that name. A finer
profile tells whether the reason is real. In a sweep of 4800 marches with 5 to 30 steps, methane
of 47 to 80 bar, nine ended with `DidNotConverge`. On the finest mesh one of the nine had a
solution; in the others the coolant choked or left its data.

**Exact energy.** The h₀,j that is kept comes from (10.1) with the very F_j that is reported.
So the sum of the trapezoids equals ṁ(h₀,out − h₀,in) to round-off, whatever the mesh, the
correlation or the fluid. The error of the mesh is in F, not in the balance.

**Order.** The rule is of second order in Δs as long as F and S are smooth between stations.
Kinks of the contour (end of the cylinder, end of an arc) must therefore be stations;
`WallProfile` puts them there. A user who gives coarse points gets the arc length of the chords,
also of second order.

**Named ends.** The march stops with the station and the reason: pressure exhausted (p ≤ 0),
coolant at the speed of sound, not turbulent, wall outside its data, wall not heated, wall at a
boiling point where the flux jumps, coolant boils in the bulk, solid, too near its critical
point, or outside its range.

**Inlet.** Static temperature and pressure at the first section of the channel. A manifold that
feeds it from rest must supply ½ρu²(1 + loss coefficient) more.

## 11. The contour

`WallProfile` is a list of (x, r) from the injector to the end of the jacket, x = 0 at the
throat. It may cover any part of the nozzle, the bell alone for example. Arc length: sum of
chords. `BartzGasSide` takes r_t from the correlation, ε = (r/r_t)², and the Mach number from the
area ratio: the subsonic root for x < 0, one at x = 0, the supersonic root for x > 0. A point
narrower than the throat, or a point at x = 0 of another radius, is refused (10⁻⁹).

`WallProfile::from_chamber(chamber, nozzle, end, panels)` joins `ChamberGeometry` and
`BellContour`: cylinder, cone, arc before the throat, arc behind it, parabola up to the axial
position `end`, each with `panels` equal steps in x, so all kinks are stations. The upstream
arc must turn the wall by the half-angle of the cone. `ChamberGeometry` has a sharp throat; the
arc pushes the cone upstream, and the cylinder keeps its length. x = 0 at the throat.

## 12. Film cooling

A film of gas, mass flow w per unit width of the slot and temperature T_f, lies on the wall and
is heated from outside. If it keeps its identity,

```text
w c_p,f dT/ds = h_g (T_aw - T)
eta_f := (T_aw - T)/(T_aw - T_f) = exp( - I/(w c_p,f) ),   I = int_0^s h_g ds.   (12.1)
```

The adiabatic wall takes the temperature of the film, so η_f is the effectiveness. Mixing makes
it worse. Hatch and Papell [W4, Eqs. 10 to 12a] correlated air and helium films with

```text
ln eta_f = - [ I/(w c_p,f) - 0.04 ] (S V_g/alpha_f)^0.125 phi(V_g/V_f),    I/(w c_p,f) > 0.04,
eta_f = 1 otherwise,
phi(y) = 1 + 0.4 arctan(y - 1)      for y >= 1,
phi(y) = y^(-1.5 (1/y - 1))         for y <= 1,                        (12.2)
```

S slot height, V_g gas and V_f film velocity, α_f thermal diffusivity of the film at the slot.
They write h L x for constant h; replacing it by the integral I follows from (12.1). On a wall of
changing radius the circumference counts too: ṁ_f c dT/ds = 2πr h_g (T_aw − T), so that with w at
the slot I = ∫ h_g (r/r_slot) ds. h_g is taken for a wall at T_f, the reference of their worked
example. They found wall temperatures within 5 percent for η_f between 0.2 and 1; below 0.3 the form is pessimistic.

**Range.** Subsonic stream, tangential slot, no reaction. In a rocket the fuel in the film burns
with oxygen that reaches it, and NASA's monograph calls such predictions rough estimates [W5]. A
*liquid* film first has to evaporate (Humble 5.52); its length is not computed.

**Use.** The heat flux keeps its coefficient and changes its driving temperature,

```text
T_aw,film = T_aw - eta_f (T_aw - T_f),                                 (12.3)
```

which `BartzGasSide::with_film` applies station by station, with the trapezoidal rule for I.

## 13. The radiating extension

A thin uncooled wall has one temperature and gives its heat away by radiation from the outside:

```text
h_g(T_w)(T_aw - T_w) + q_rad = e F sigma (T_w^4 - T_e^4)               (13.1)
```

(Humble 5.51, whose A is the radiating area), emissivity e, view factor F to surroundings at
T_e. The left side falls with T_w and the right side grows, so there is one root. It lies
between T_e and T_aw if T_e < T_aw and q_rad = 0; with q_rad the upper end is doubled as in §9.
The inside of a nozzle sees mostly itself and the exit plane; its radiation out of the exit is
left out, which errs on the hot side. The emissivity has no default: it depends on the coating.

## 14. Interface

```text
gas_transport:   gas_transport_properties(T, mole_fractions) -> GasTransport { dynamic_viscosity,
                 frozen_thermal_conductivity, covered_mole_fraction }
adiabatic_wall:  recovery_factor(Pr), adiabatic_wall_temperature(T0, gamma, M, r)
bartz:           NozzleGas { T0, p_c, c*, gamma, mu0, c_p0, Pr0, omega } from numbers or
                 from_chamber_state(GasState, c*, gamma)
                 BartzCorrelation::new(gas, throat radius, curvature radius, multiplier)
                   .coefficient(M, area ratio, T_wg), .property_correction(M, T_wg)
gas_radiation:   gas_radiative_heat_flux(T, p_H2O, p_CO2, R), black_body_heat_flux(T)
wall_conduction: WallConductivity::new([T, k] points), grcop_84()
                   .at(T), .conducted(T_cold, T_hot), .hot_side_temperature(T_cold, q t)
fin:             fin_efficiency(h, k, thickness, depth)
channel_flow:    ChannelFlow::new(coolant, bulk state, G, D, roughness)
                   .coefficient(coolant, CoolantCorrelation, T_wc), .friction_gradient()
                 churchill_friction_factor(Re, e/D), roughness_factor(xi, Re, Pr),
                 curvature_factor(Re, D, R_c), wall_may_boil(coolant, bulk, T_wc)
wall_profile:    WallProfile::new([x, r] points), ::from_chamber(chamber, nozzle, end, panels)
gas_side:        trait GasSide, by station: coefficient(T_wg), adiabatic_wall_temperature,
                 radiative_heat_flux, static_pressure, heat_flux(T_wg)
                 BartzGasSide::new(profile, correlation).with_radiation(..).with_film(..)
                 PrescribedGasSide::new(one entry per station)
wall_balance:    solve_wall_balance(gas flux, T_aw, conductivity, t, coolant flux, T_b)
cooling_jacket:  CoolingJacket::new(profile, sections, channel count, roughness, conductivity,
                 correlation).solve(gas side, coolant, supply, direction)
                   -> JacketSolution { stations, direction, heat_load }
film_cooling:    FilmSlot { w, S, T_f, c_p, rho, alpha, V_g }.effectiveness(I),
                   .adiabatic_wall_temperature(T_aw, I)
radiation_cooling: RadiatingWall::new(e, F, T_e),
                 radiation_equilibrium_temperature(gas flux, T_aw, wall)
```

**Chosen numbers of the method**, none of which changes a result beyond the digits it names: step
tolerance 10⁻¹⁰, at most 1000 repetitions; at most 200 calls of Brent's method, 20 doublings;
10⁻³ between the two heat fluxes of a balance, far above rounding and far below any correlation;
P̄r from the bulk c_p when |T_wc − T_b| ≤ 10⁻⁶ T_b, where the quotient would lose its digits; η = 1
when (mH)² is below the machine epsilon; 10⁻⁹ for radii and angles that have to agree; species
without data up to 1 percent.

## 15. A Raptor-class chamber (estimate)

Published: throat radius 4.362 in, downstream arc 1.309 in, wall angles 32 and 6 degrees, area
ratio 34.34 [W11]. From the press: 300 bar and a mixture ratio of 3.6. **Assumed**, because no
public document has them: contraction ratio 2.5, L\* = 1 m, convergence 30 degrees with Rao's arc
of 1.5 r_t; jacket from x = 0.4 m to the injector with 440 channels as wide as their ribs, 6 mm deep
at the throat and 0.03 (r − r_t) more elsewhere, 0.6 mm of GRCop-84, 5 µm rough; all fuel, 138
kg/s, entering at 130 K and 750 bar; c\* 98.6 percent of ideal; γ = 1.135; multiplier 1. With the
module's own gas: T₀ = 3762 K, μ₀ = 1.12·10⁻⁴ Pa s, Pr₀ = 0.67, ω = 0.73.

| Coolant correlation | heat load | pressure drop | outlet | throat flux | h_g | T_wg, T_wc at the throat | hottest T_wg |
|---|---|---|---|---|---|---|---|
| Dittus–Boelter | 82.5 MW | 289 bar | 326 K | 168 MW/m² | 57.3 kW/(m² K) | 884, 553 K | 886 K |
| Bishop | 82.2 MW | 289 bar | 325 K | 167 MW/m² | 57.3 kW/(m² K) | 890, 560 K | 893 K |
| Taylor | 77.1 MW | 281 bar | 314 K | 155 MW/m² | 56.0 kW/(m² K) | 1043, 731 K | 1044 K |

- The heat load is 1.2 percent of the heating value of the fuel, inside Sutton's 0.5 to 5 percent
  (p. 286). Radiation gives 4.4 of the 168 MW/m² at the throat.
- The coolant correlation moves the wall by 160 K. Taylor's is the one recommended for methane that is
  above its critical pressure and below its critical temperature, as here; with it the wall is within
  130 K of the end of the alloy's data. With a multiplier of 0.8, the calibration that §4.4 suggests,
  the hottest wall is at 905 K (Taylor) and 776 K (Dittus–Boelter), and the heat load 66 and 70 MW.
- Coolant at the throat: 210 K, 178 m/s, Re = 1.5·10⁶.
  Fin efficiency 0.09: at this coefficient only the first 1 to 1.5 mm of a rib work, and depth serves to
  keep the velocity down.
- A film of 5 percent of the fuel from the injector takes 10 MW off the load, more than half of the
  flux beside the injector and nothing at the throat (T_aw 10 K lower): (12.2) has it mixed up by
  then.

These numbers show that the parts work together and how far apart defensible correlations are. They
do not describe the engine.

## 16. Tests

| Property | Test |
|---|---|
| Mixture rule | a pure gas is its fit (by hand); hydrogen with steam as a pair by hand; N₂ with CO, which share their fits, stays as it is; NASA's CEA2 reference output 3 percent (μ) and 3.6 percent (λ); Cantera 3.2.0 for burnt O₂/CH₄ at 2200 and 3700 K, 5 and 8 percent |
| (3.2) | definition turned around; limits M = 0, M → ∞, r = 1 |
| (4.3), (4.4) | against (4.1) evaluated at T_am with local density, velocity and diameter; against the form in inches, pounds and Btu; exponents 0.68 and 0.12 at ω = 0.6; powers 0.8, −0.2, 0.9 of pressure, size and area; the excess of the printed 8-22; the gas of an O₂/CH₄ chamber, whose viscosity law meets the mixture rule at T₀ and 0.6 T₀ |
| (5.1), (5.2) | constants at 100 K and 1 bar m, bound, a large chamber by hand |
| (6.1), (6.2) | integral against the mean value; inverse over all intervals and beyond both ends; the second fit of the report |
| (7.2) | the fin equation integrated by Runge–Kutta from the tip; series for a short rib, constant heat of a deep one |
| (8.1)–(8.3) | Poiseuille, Colebrook, two values between laminar and turbulent flow in 30 digits; Ψ(1) = 1 and 1 < Ψ < ξ; bounds of the curvature factor; the three forms by hand for constant properties |
| (9.1) | closed form for constant coefficients; no wall: T_wg = T_wc; h_c → ∞: T_wc = T_b and q t = K(T_wg) − K(T_b); equal fluxes for variable coefficients; radiation above T_aw; a jump of the coolant's flux at a boiling point is refused, on either side of it there is a balance |
| Energy | ṁ(h₀,out − h₀,in) = Σ of the trapezoids to 10⁻¹², three correlations, two directions, two meshes; to 10⁻⁵ in `f32` |
| March, closed form | constant properties and coefficients: T′ = α(T_aw − T) + β, α = 2πrU/(ṁc), β = f G²/(2ρ²Dc) (friction heat), so T = T\* − (T\* − T_in) e^(−αs), T\* = T_aw + β/α; error ratio 4 for half the step; exact pressure |
| Momentum | Bernoulli's law in a narrowing channel on any mesh |
| March, independent solution | methane in a 100 bar chamber: SciPy 1.18.1 `solve_ivp` with CoolProp 8.1.0, the smooth contour, dp/ds with the derivatives of ρ(h, p): heat load 7.11543 MW, drop 64.924 bar, throat 921.27 K, outlet 317.95 K; the march, extrapolated from 16 and 32 steps per part, agrees to 1.7·10⁻⁵; error ratio 3.9 to 4.1 |
| Contour | length and area against the closed forms of chamber and nozzle, second order; kinks are stations |
| Gas flow | mass flow the same at every station |
| Film | the worked example of [W4] (0.722 after 2 ft); one up to 0.04; least mixing at equal velocities; the integral on a cylinder and over a cone |
| (13.1) | fourth root without convection; limits h → 0 and h → ∞ |
| Humble p. 135 | 1.4·10⁷ W/m² through steel: 1496 °C |
| Sutton Example 8–1 | all rows of Table 8–4 but one, to 1.1 K (liquid side), 4.2 K (gas side) and 0.7 percent (heat), with 20 590 W/(m² K) and 0.73 mm |
| Ends of the march | choked at one place on every mesh, solid, boiling in the bulk, pressure used up, laminar, molten wall, floor colder than the wall's data, wall beyond the coolant's data, gas colder than the coolant |

**The C++ twin** (`Cosmos/Source/Propulsion/LiquidRocketEngine/Cooling/`) was written from this
note and is tested by other routes:

| Property | Test |
|---|---|
| (2.1) | reference correlations of six pure gases (CoolProp 8.1.0, 1 kPa, 600 and 1000 K), 1 percent (μ) and 7 percent (λ); the two intervals of every fit meet within 1 percent |
| (2.2), (2.3) | the loss by a trace of a second gas gives φ and ψ back |
| (4.3) | the same in feet, slugs, hours and degrees Rankine; a pipe when nothing is special |
| (5.2) | σ from Planck's law with k, h and c |
| (6.1) | Fourier's law integrated through GRCop-84 |
| (7.2) | Riccati's equation for the conductance of a rib |
| (8.3) | Poiseuille, Blasius, von Kármán–Nikuradse |
| (9.1), (13.1) | temperatures chosen first, the coefficients made to fit |
| (10.1)–(10.3) | a perfect gas as coolant: Fanno's line and choking at its L\*; an isentropic nozzle in a narrowing channel; heat and friction together against the differential equation of the Mach number; error ratio 4 in all three |
| Direction | a mirrored chamber gives the mirrored answer |
| Film | (12.1) integrated; the integral on the contour by Simpson's rule |

**Golden vectors** `Cosmos/Rust/golden/cooling_*.tsv`: the closed forms agree to the last digit, the
flow in a channel to 1.1·10⁻¹⁵, five marches with methane, hydrogen and RP-1 to 1.8·10⁻¹⁴ (one
machine, one mathematical library). The tolerances are 10⁻¹³, 10⁻¹⁰ and 10⁻⁸: with another
library a step may end one repetition earlier, which is worth up to the step tolerance of
10⁻¹⁰, carried on from station to station. Beside the tables, 1500 marches with random
coolant, channel, metal, film and supply were run once through both twins: 231 had a solution, the
same to 1.4·10⁻¹⁴; the others ended at the same station with the same error.

## 17. What is not modeled

Conduction along the wall and around the channel (two- and three-dimensional temperature fields);
deterioration, boiling and coking of the coolant; stratification in deep channels; entrance
lengths; soot on the gas side; reaction in a film; liquid films; transpiration and ablation;
transients; the performance lost to the heat and to the film. Tubes instead of milled channels
need another geometry of floor and rib.

## 18. Web sources

- [W1] D. R. Bartz, *Turbulent Boundary-Layer Heat Transfer from Rapidly Accelerating Flow of
  Rocket Combustion Gases and of Heated Air*, NASA CR-62615, 1963.
  <https://ntrs.nasa.gov/citations/19650013685>
- [W2] S. Gordon, B. J. McBride, *Computer Program for Calculation of Complex Chemical
  Equilibrium Compositions and Applications, I. Analysis*, NASA RP-1311, 1994.
  <https://ntrs.nasa.gov/citations/19950013764>
- [W3] `data/trans.inp` of NASA's CEA, commit 7640d8fc, Apache License 2.0.
  <https://github.com/nasa/cea>
- [W4] J. E. Hatch, S. S. Papell, *Use of a Theoretical Flow Model to Correlate Data for Film
  Cooling or Heating an Adiabatic Wall by Tangential Injection of Gases of Different Fluid
  Properties*, NASA TN D-130, 1959. <https://ntrs.nasa.gov/citations/19890068390>
- [W5] *Liquid Rocket Engine Fluid-Cooled Combustion Chambers*, NASA SP-8087, 1972.
  <https://ntrs.nasa.gov/citations/19730022965>
- [W6] R. T. Cook, *Advanced Cooling Techniques for High-Pressure Hydrocarbon-Fueled Engines*,
  NASA CR-159790, 1979. <https://ntrs.nasa.gov/citations/19800008881>
- [W7] D. L. Ellis, D. J. Keller, *Thermophysical Properties of GRCop-84*, NASA CR-2000-210055,
  2000. <https://ntrs.nasa.gov/citations/20000064095>
- [W8] L. Denies, *Regenerative Cooling Analysis of Oxygen/Methane Rocket Engines*, MSc thesis,
  TU Delft, 2015. <https://repository.tudelft.nl/file/File_587559ae-62bc-4a9a-915f-fe3d0d7abee2>
- [W9] G. Waxenegger-Wilfing et al., *Heat Transfer Prediction for Methane in Regenerative
  Cooling Channels with Neural Networks*, arXiv:1907.11281, 2019.
  <https://arxiv.org/abs/1907.11281>
- [W10] Documentation of the Python library `ht`, `ht.conv_supercritical.Nu_Bishop`.
  <https://ht.readthedocs.io/en/latest/ht.conv_supercritical.html>
- [W11] *Exhaust Plume Calculations for SpaceX Raptor Booster Engine*, Analysis Report
  2019-001b, hosted by the FAA (throat radius, downstream arc, wall angles, area ratio).
  <https://www.faa.gov/sites/faa.gov/files/space/stakeholder_engagement/spacex_starship/Appendix_G_Exhaust_Plume_Calculations.pdf>
