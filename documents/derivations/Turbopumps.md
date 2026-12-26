# Turbopumps: pumps, turbines and the shaft, from first principles

**Serves:** the power balance of an engine cycle (`EngineCycles.md`) and engine
start, throttling and shutdown (`EngineTransients.md`). Both need the same
three things: a pump that has a head and a torque at *every* speed and flow,
also at rest; a turbine that has a flow and a torque at every speed; and the
rotor equation that joins them.
**Builds on:** `SolidRocketMotorGasGenerator.md` §1 and §5 for the flow function
Γ(γ) and the critical pressure ratio of a perfect gas.
**Modules:** Rust `Cosmos/Rust/cosmos_propulsion/src/liquid_engine/turbopump/`
(`similarity`, `suction`, `impeller`, `pump`, `turbine_stage`, `turbine`,
`rotor`), C++ `Cosmos/Source/Propulsion/LiquidRocketEngine/Turbopump/` (one header
each, and `SignChange.h` for §12), golden vectors
`Cosmos/Rust/golden/turbopump_*.tsv`.

Section 14 is the interface: every name, argument order, unit, branch and
iteration rule, so that a twin can be written from this note alone.

Pages are printed folios. Sutton = 9e. Humble = *Space Propulsion Analysis and
Design*. NASA reports are public; their addresses are in §16.

## 0. What the sources give, and where they disagree

| Source | What is used here |
|---|---|
| **Sutton** ch. 10 | Speed, torque and power balances of a geared or direct shaft, Eqs. 10-1 to 10-6, and the pressure balance of a line, Eq. 10-7 (§10.4, from p. 376); affinity, specific speed, tip speed, suction specific speed, net positive suction head and pump efficiency, Eqs. 10-8 to 10-16 (§10.5, from p. 378); turbine power and efficiency, Eqs. 10-17 to 10-19 (§10.6, from p. 387); negative head–flow slope for stability; critical speed (§10.7, from p. 390). |
| **Humble** ch. 5 | Head, suction head, stage specific speed, tip speed, speed limit, inducer diameter, spouting velocity, turbine power, Eqs. 5.25, 5.26, 5.58 to 5.69 and 5.71 (§5.4.3), and the worked fuel turbopump of §8.7.2 (p. 502). |
| **Huzel and Huang** ch. 6 | The book is not on this machine. The roadmap records only that ch. 6 (from p. 155) treats inducers and suction head, centrifugal pumps, turbines and rotor dynamics. No equation of it is used. |
| **NASA SP-8052** | The inducer relation between suction specific speed, flow coefficient and blade cavitation coefficient, Eqs. 2 to 8 (p. 12) and 62 to 67 (pp. 50–51). |
| **NASA SP-8109** | Measured head and efficiency curves of seven rocket pumps (Fig. 13, p. 24); size, speed and efficiency of eight (Fig. 5, p. 16); the 20 percent margin on critical speed (p. 10). |
| **NASA SP-8110** | Total-to-static enthalpy drop, Eq. 1b, energy coefficients, Eqs. 2 to 4 (pp. 21–22); incidence data (Fig. 17); velocity ratio of a multistage turbine (p. 15); a worked gas path (Table VII, p. 86). |
| **NASA TM-107318** | The RL10A-3-3A turbopump: generic and RL10 pump maps from rest (Figs. 4.1.9 to 4.1.15), the manufacturer's turbine map (Fig. 4.1.17), inertia, drag torque and gearing (Table 2.2.1), and a complete steady state (Table 6.1.1, p. 37). The operating values in both tables are **predictions of the report's engine model**, not measurements; the report states that its predictions agree with ten ground tests within 10 percent. |
| **NASA TM-106745, TM X-2594, TN D-7487, TP-2199, CR-195454** | Slip and rotor efficiency correlations; incidence loss. |

Errors and disagreements, each checked by dimensions or by derivation:

1. **Sutton, factor 21.2 under Eq. 10–10.** The text says the factor belongs to
   Q in gallons per minute. It is √448.83 = 21.19, the root of the gallons per
   minute in one ft³/s, so it belongs to **Q in ft³/s**. Example 10–1 uses it
   that way.
2. **Sutton, Example 10–1.** Eq. 10-15 gives 56.0 ft of available suction head,
   and the text says so, but the speed is then computed from 0.8 × 100.6 ft, a
   number that still contains the vapor pressure. With 0.8 × 56.0 ft the speed is
   4624 rpm, not 7174. The head rise subtracts 100.6 ft where the inlet head is
   70.8 + 15 = 85.8 ft. The impeller diameter divides 2u/ω by the efficiency,
   which has no place there: 2u/ω at the book's speed is 11.24 in, not 12.77.
3. **Sutton, Eq. 10-16** writes shaft power as ρQH/η. That holds with ρ a weight
   density. In SI it is ρ g₀ Q H/η.
4. **Humble, Eq. 5.66** gives D = u_t/N_r. The diameter is twice that; Humble's
   own Table 5.13 has the 2.
5. **Humble, Eq. 5.67** for the inducer tip diameter has 4Q where continuity
   gives 8Q (§3). SP-8052 Eq. 8 confirms the 8. The printed form makes the inlet
   2^{1/3} = 1.26 times too small.
6. **One letter, two head coefficients.** Humble and SP-8109 use ψ = g₀H/u². Sutton
   Eq. 10-11 uses u = ψ√(2g₀H). So ψ_Humble = 1/(2ψ_Sutton²). This module uses the
   first.
7. **Humble's specific speeds** (Eqs. 5.61 and 5.63) leave out g₀, so they carry
   units. Divide by g₀^{3/4} = 5.5417 to get the dimensionless number.
8. **Slip** is a ratio of tangential velocities in SP-8109 Eq. 16 and a velocity
   deficit over the tip speed in TM-106745 Eq. 17 and here.
9. **SP-8110, Table VII:** the diagram factor 0.446 of the first rotor should be
   0.312 × 1.590 = 0.496. The blading work beside it (207 of 418 Btu/lb) agrees
   with 0.496.
10. **TM X-2594, Eq. B65** has a bracket in the wrong place (§4). TP-2199 Eq. B71
    (p. 16) and CR-195454 Eq. 5 (p. 4) print the same correlation with the bracket
    where it belongs.

## 1. The system, its symbols, and the states it must cover

A gas expands through nozzles onto a bladed wheel. The wheel drives, directly
or through gears, one or more centrifugal pumps. Each pump raises the pressure
of a liquid and pushes it through a line against a static pressure and a
flow resistance.

At steady state one design point describes it. A start does not have one: the
rotor is at rest, tank pressure may already push liquid through the stopped
impeller, and the turbine torque is largest exactly where its efficiency is
zero. So **no quantity in this module is defined by dividing by speed, by flow
or by the enthalpy drop.** Efficiency is an output, never the route to a torque.

| Symbol | Meaning | Unit |
|---|---|---|
| ω | shaft speed, ω ≥ 0 | rad/s |
| Q | volumetric flow of the liquid | m³/s |
| ρ | density of the liquid, the mean across the pump | kg/m³ |
| Δp | rise of total pressure | Pa |
| H = Δp/(ρ g₀) | head | m |
| P, τ | power, torque | W, N m |
| η | efficiency | 1 |
| u₂ = ω r₂ | tip speed of the impeller | m/s |
| c, w | velocity in the fixed and in the rotating frame | m/s |
| c_u, c_m | tangential and meridional parts of c | m/s |
| β | blade angle from the tangential direction | rad |
| σ | slip factor | 1 |
| Ω_s, Σ | specific speed, suction specific speed | 1 |
| n = ω/ω_d, q = Q/Q_d | speed and flow over their design values | 1 |
| h = H/H_d, t = τ/τ_d | head and torque over their design values | 1 |
| Δh_s | isentropic drop of enthalpy, total to static | J/kg |
| C₀ = √(2Δh_s) | spouting velocity | m/s |
| U = ω r_m | blade speed at the mean radius of the turbine | m/s |
| ν = U/C₀ | velocity ratio | 1 |
| R | degree of reaction | 1 |
| J | moment of inertia, referred to the turbine shaft | kg m² |

g₀ = 9.80665 m/s² by definition. It only turns heads into energies.

## 2. Head, power and similarity

**Assumption P1.** The liquid is incompressible, at its mean density. For
hydrogen this is a real approximation: an isentropic rise of 40 MPa makes it 24
percent denser (CoolProp 8.1.0, from 21 K and 0.25 MPa). `density` must then be
Δp divided by the isentropic enthalpy rise.

A mass ṁ = ρQ gains the mechanical energy Δp/ρ = g₀H per kilogram. So the
hydraulic power is P_h = QΔp = ṁ g₀ H, and the shaft power is P = P_h/η, which
defines η (Sutton 10-16, Humble 5.26).

**Assumption P2.** The Reynolds number is so high that viscosity does not
matter, and there is no cavitation. Then for a family of geometrically similar
pumps of diameter D the head energy g₀H can depend only on Q, ω and D. Four
quantities, two dimensions (m, s), so two groups:

  φ = Q/(ωD³),  ψ = g₀H/(ωD)²,  ψ = F(φ),  η = G(φ).

For one pump at a fixed φ this is affinity: Q ∝ ω, H ∝ ω², P ∝ ω³ (Sutton 10-8).
Eliminating D between φ and ψ leaves a number that belongs to the shape alone,

  Ω_s = φ^{1/2}/ψ^{3/4} = ω √Q/(g₀H)^{3/4}  (Sutton 10-9),

taken at the best-efficiency point and per stage. This is the dimensionless
**specific speed** of this module, with ω in rad/s.

**US customary value.** The usual N_s = N√Q/H^{3/4} takes N in rpm, Q in gallons per
minute and H in feet, and drops g₀. Each unit converts exactly: ω = (2π/60)N,
1 gal/min = 231 in³/60 s = 3.785411784·10⁻³/60 m³/s, 1 ft = 0.3048 m. Put them into
Ω_s and solve for N_s:

  N_s = (60/2π) · (3.785411784·10⁻³/60)^{−1/2} · (0.3048 g₀)^{3/4} · Ω_s = **2733.0 Ω_s**.

Humble's value is g₀^{3/4} Ω_s = 5.5417 Ω_s, so N_s is 493.2 times Humble's.

**Size.** A stage of head H with head coefficient ψ = g₀H/u₂² needs the tip speed
u₂ = √(g₀H/ψ) and the diameter D₂ = 2u₂/ω. Humble recommends ψ = 0.60 for hydrogen
and 0.55 for other liquids (Eq. 5.62). SP-8109 Fig. 5 shows 0.448 to 0.703 on eight
pumps. The tip speed is limited by stress, so a stage has a largest head
H_max = ψu_max²/g₀, and a pump needs

  N_stages = ⌈H/H_max⌉.

The code computes the ceiling of x − max(10⁻⁹, 4ε_m x) with x = H/H_max and ε_m the
machine epsilon, so that a head of exactly m stages does not round up to m + 1.
Two roundings, of mH_max and of the quotient, can raise x by ε_m x; in single
precision that is far above 10⁻⁹. Humble p. 255 gives the limits as pressure
rises, 16 MPa per stage for hydrogen and 47 MPa for other liquids.

## 3. Cavitation: suction head and the speed it allows

The liquid enters with total pressure p₀₁ and vapor pressure p_v. The **net
positive suction head** is NPSH = (p₀₁ − p_v)/(ρ g₀) (Sutton 10-15, Humble 5.60).
Sutton builds p₀₁ from tank pressure, liquid column and line loss; on a vehicle
the column is multiplied by the axial acceleration over g₀. That sum belongs to
the feed system, so this module takes p₀₁.

**Similarity.** Replace g₀H by g₀NPSH in Ω_s. The result is the suction specific speed

  Σ = ω√Q/(g₀ NPSH)^{3/4}  (Sutton 10–14),

and an inlet of given shape at a given flow coefficient begins to lose head at
one value of it, its capability Σ_c. Solve for the speed or for the head:

  ω_max = Σ_c (g₀ NPSH)^{3/4}/√Q,  NPSH_required = (ω√Q/Σ_c)^{4/3}/g₀.

At fixed Q/ω the second grows as ω², as a head must. When NPSH ≤ 0 the liquid
boils at the inlet and no speed is free of cavitation: the code returns 0.

**What sets Σ_c for an inducer.** Take the blade tip at the inlet, where the
relative speed w₁ is largest, with no swirl: w₁² = u² + c_m². Static pressure
at the inlet is p₁ = p₀₁ − ½ρc_m². On the blade the pressure falls below p₁ by some
fraction K of the relative dynamic pressure, K = (p₁ − p_min)/(½ρw₁²), the
**blade cavitation coefficient**. Head breaks down when p_min = p_v. So

  2 g₀ NPSH = c_m² + K(u² + c_m²) = u²[φ² + K(1 + φ²)],  φ = c_m/u.

The flow through the annulus between hub and tip, with ratio ν_h of the diameters, is
Q = π r²(1 − ν_h²)c_m, and r = u/ω, so ω²Q = π(1 − ν_h²)φu³. Divide:

  Σ = √(π(1 − ν_h²)φ) · 2^{3/4}/[K + φ²(1 + K)]^{3/4}.

Largest at ∂lnΣ/∂φ = 1/(2φ) − (3/2)φ(1+K)/[K + φ²(1+K)] = 0, that is

  φ* = √(K/(2(1 + K))).

SP-8052 prints the same relations in US units, with constants that are not
explained there. This derivation gives them. Its Eq. 3 is Σ itself: 2733.0·√π·2^{3/4}
= 8146.9 against 8147. At φ*, K + φ*²(1 + K) = 3K/2, so with ν_h = 0

  Σ* = √π(4/3)^{3/4}2^{−1/4}/(√K (1 + K)^{1/4}),   2733.0·√π(4/3)^{3/4}2^{−1/4} = 5054.3

against 5055 (its Eq. 7). Written with φ* instead of K, K = 2φ*²/(1 − 2φ*²) and

  Σ* = √π(2/3)^{3/4}(1 − 2φ*²)^{3/4}/φ*,   2733.0·√π(2/3)^{3/4} = 3573.9

against 3574 (its Eq. 63). SP-8052 p. 12 gives K down to 0.006 to 0.01 for very
thin blades. K is an input.

**Diameter.** Solving the continuity line for the tip diameter D₁ = 2u/ω,

  D₁ = [8Q/(π φ ω (1 − ν_h²))]^{1/3}.

Hydrogen, and to a lesser degree oxygen and methane, cavitate later than this,
because vapor formation cools the liquid. SP-8109 p. 13 calls the gain a
thermodynamic suppression head and says that only tests give it. It is not
modeled; add a measured value to NPSH. Humble's capabilities (Eq. 5.63), divided by
g₀^{3/4}, are Σ_c = 12.6 for storable liquids, 16.2 for cryogenic liquids and 23.5
for hydrogen. With his φ = 0.10 and ν_h = 0.3 and the best K, the equation above
gives 12.3.

## 4. The impeller: Euler's equation with slip

Take the fluid between the inlet and exit surfaces of the impeller. The flow is
steady in the mean, and the walls are surfaces of revolution, so only the
blades exert a moment about the axis. The moment equals the flux of angular
momentum:

  τ = ṁ(r₂c_u2 − r₁c_u1),  P = ωτ = ṁ(u₂c_u2 − ω r₁c_u1).

All of this power goes into the liquid. As energy per kilogram it is g₀ times
the **Euler head**

  g₀H_E = u₂c_u2 − ω(r₁c_u1).

So g₀H_E = τω/ṁ holds for any velocity field. The product r₁c_u1 is the inlet
swirl, zero for an axial inlet. The useful head is H = η_h H_E with a hydraulic
efficiency η_h ≤ 1; leakage and disk friction lower the overall η further.

**Exit velocity.** If the flow left along the blades, the triangle would give
c_u2 = u₂ − c_m2 cot β₂ with c_m2 = Q/A₂, A₂ the exit area less blade blockage.
It does not. In the rotating frame an irrotational flow has the vorticity −2ω:
a slow eddy turns backward in each passage, and at the exit it carries the flow
against the rotation. Stodola's estimate puts a rigid eddy of angular speed ω in
the circle that fits the exit, of diameter (2πr₂/Z) sin β₂ for Z blades, so the exit
velocity falls short by ω times its radius, u₂ π sin β₂/Z. Measured slip is
smaller for radial blades. This module uses Wiesner's correlation as NASA
prints it (TN D-7487 Eq. B51; TP-2199 Eqs. B71 to B73, p. 16; CR-195454 Eqs. 4 to 7,
p. 4; TM X-2594 Eqs. B63 to B65), which measures β from the meridional direction, so
its cos is our sin:

  σ = σ₀ = 1 − √(sin β₂)/Z^{0.7}    for D₁/D₂ ≤ ε,  ε = exp(−8.16 sin β₂/Z),
  σ = σ₀ (1 − x³),  x = (D₁/D₂ − ε)/(1 − ε)  for D₁/D₂ > ε,
  c_u2 = σu₂ − c_m2 cot β₂.

**D₁ is the mean diameter of the blade inlet, not its tip.** TP-2199 and CR-195454
take the mean of hub and tip; TM X-2594 takes the root mean square, Eq. B20,
D₁² = (D_hub² + D_tip²)/2, which is larger by 14 percent at a hub-to-tip ratio of 0.3 and
by 5 percent at 0.5. σ depends on D₁ only beyond ε, and this module leaves the choice
to the caller.

TM X-2594 Eq. B65 prints the second line with a bracket in another place: its first
term is {[1 − (D₁/D₂ − ε)]/(1 − ε)}³, which is not 1 at D₁/D₂ = ε, so the slip would jump.
The two later reports print 1 − x³. That is continuous at ε, and at D₁ = D₂ the
impeller does no work, as it must. **Assumption P3:** the correlation holds for the
impellers here, 6 to 24 blades and β₂ from 25° to 90°.

**Check on six rocket pumps** (geometry from SP-8109 Fig. 13). The figure lists the
*tip* diameter of the inlet. The mean is smaller: for a hub-to-tip ratio up to 0.6
the root mean square is at most 0.825 of the tip, and then all six pumps have
D₁/D₂ < ε, so σ = σ₀ without knowing the hub. The head they delivered over H_E
computed as above gives η_h:

| Pump | φ₂ | ψ | Z | β₂ | D_tip1/D₂ | ε | σ₀ | η_h |
|---|---|---|---|---|---|---|---|---|
| X-8 LH2 | 0.0752 | 0.703 | 24 | 90° | 0.47 | 0.712 | 0.892 | 0.788 |
| J-2 LOX | 0.104 | 0.448 | 6 | 25° | 0.66 | 0.563 | 0.815 | 0.757 |
| F-1 LOX | 0.125 | 0.487 | 12 | 35° | 0.81 | 0.677 | 0.867 | 0.707 |
| H-1 RP-1 | 0.048 | 0.613 | 10 | 25° | 0.44 | 0.708 | 0.870 | 0.799 |
| H-1 LOX | 0.082 | 0.560 | 10 | 35° | 0.58 | 0.626 | 0.849 | 0.765 |
| 350K LH2 | 0.094 | 0.520 | 24 | 25° | 0.66 | 0.866 | 0.930 | 0.714 |

All lie between 0.70 and 0.80, below 1 and close together, over head
coefficients from 0.45 to 0.70. Nothing was fitted. With the tip in place of the mean
diameter the F-1 pump would have σ = 0.807 and η_h = 0.775, a tenth more.

**Rotor efficiency.** TM-106745 Eqs. 24 and 25 (p. 7) fit the total-to-total hydraulic
efficiency of the *rotor alone* at its best point against Ω_s:

  η_r = 0.41989 + 2.1524Ω_s − 3.1434Ω_s² + 1.5673Ω_s³  for Ω_s < 0.8,
  η_r = 1.020 − 0.120Ω_s             for Ω_s ≥ 0.8.

Its Fig. 4 spans Ω_s from 0.1 to 3.5; outside, the code reports an error. The two
pieces differ by 0.0085 at 0.8. This is **not** the efficiency of a pump. On the
eight pumps of SP-8109 Fig. 5 it lies 0.09 to 0.21 above the measured overall
value. No closed-form correlation for overall efficiency was found in a source
that could be read here, and Humble's Fig. 5.35 and Sutton's Fig. 10-7 are not
legible on this machine. **The overall pump efficiency is a required input.**

## 5. The pump characteristic: a head and a torque at every speed and flow

**Form.** Three effects set the head of one pump. Euler's head with constant slip
is e₁ω² − e₂ωQ (§4). Friction in the passages grows as Q² at high Reynolds number.
And where the flow does not meet the blade leading edge along the blade, the
velocity component across the blade is lost; that component is proportional
to ω/ω_m − Q/Q_m for the matched point (ω_m, Q_m), so its energy is a square of
this difference. Every term is homogeneous of degree two in (ω, Q). The
torque is the angular momentum flux ρQ(e₁ω − e₂Q), again of degree two,
plus the drag of the disk and of the recirculation at low flow, which scale
with ρω². So

  h = a n² + b n q + c q²,  t = a_t n² + b_t n q + c_t q²,  for q ≥ 0.

This is affinity (§2) with F restricted to a parabola, but written without a
division by ω. At rest it reads h = c q² with c < 0: a stopped pump is an orifice.

**Reversed flow** (q < 0, still n ≥ 0) keeps the centrifugal term and the
resistance, and drops the term in nq, which came from an exit velocity along the
blades and has no meaning when the flow enters at the exit:

  h = a n² − c q²,  t = a_t n² + |c_t| q².

Head and torque stay continuous at q = 0, with a kink. This is a choice, not a
derivation; what it is worth is measured below.

**What fixes the six coefficients.** Take the best-efficiency point as the
design point (ω_d, Q_d, H_d, η_d), with τ_d = ρg₀Q_dH_d/(η_dω_d). Then

1. h(1,1) = 1 and 2. t(1,1) = 1, by definition;
3. h(1,0) = a, the **shutoff head ratio**, an input;
4. ∂h/∂q(1,1) = s, the **head slope** at the design point, an input;
5. t(1,0) = a_t, the **shutoff torque ratio**, an input;
6. η is stationary at the design point.

Conditions 1, 3, 4: a + b + c = 1 and b + 2c = s give

  c = s − 1 + a,  b = 2(1 − a) − s.

Condition 6: η/η_d = hq/t, so at (1,1) 0 = (ln h)' + 1/q − (ln t)' = s + 1 − t'(1).
Hence t'(1) = b_t + 2c_t = 1 + s, and with a_t + b_t + c_t = 1

  c_t = s + a_t,  b_t = 1 − 2a_t − s.

**The design point is then the best point of the whole curve.** With h(1) = t(1) = 1
and t'(1) = 1 + s, q = 1 is a double root of the cubic hq − t. Its other root is
a_t/c, because the constant term is −a_t, so

  **h q − t = −(q − 1)²(a_t + |c| q)**

(expand both sides to check). With c < 0 and a_t ≥ 0 it is ≤ 0 for all q ≥ 0, so
η = η_d hq/t ≤ η_d wherever the torque is positive. Nothing else has to be asked of
the three inputs.

**Assumption P4:** the design point of the data is the best-efficiency point. It
may not be. The H-1 oxygen pump of SP-8109 Fig. 13 peaks near 0.91 of its design
flow. Then pass the best point, not the operating point.

**A pump cannot create energy.** The shaft power less the hydraulic power is
dissipated, so it must not be negative at any flow. In units of ρg₀Q_dH_d at design
speed and with x = q ≥ 0, by the identity above,

  D(x) = t/η_d − hx = (1/η_d − 1) t(x) + (x − 1)²(a_t + |c|x).

Every other speed is a scaled copy (degree three). The second part is never negative.
The first part is negative only where the liquid drives the rotor, t < 0. That happens
only above the design flow, because t(0) = a_t ≥ 0, t(1) = 1, and the roots of t have the
product a_t/c_t: for c_t < 0 one root is positive, and it lies above 1. For c_t ≥ 0 both
or none are positive, both if √a_t > 1 + √c_t, and then both lie above 1. For reversed
flow, y = −q ≥ 0, D = t/η_d + hy has only non-negative terms, because h and t of the
reversed form have none that are negative.

So the test is D ≥ 0 on [0, ∞). As a cubic D = d₀ + d₁x + d₂x² + d₃x³ with d₀ = a_t/η_d,
d₁ = b_t/η_d − a, d₂ = c_t/η_d − b, d₃ = |c| > 0. It falls from x = 0 only if it has an
interior minimum, which is at the larger root of D' = 0,

  x* = [−d₂ + √(d₂² − 3d₁d₃)]/(3d₃) = −d₁/[d₂ + √(d₂² − 3d₁d₃)],

if that root is real and positive; otherwise the smallest value is D(0) = d₀. The
first form is used for d₂ ≤ 0 and the second for d₂ > 0, so that no digits cancel.
D(x*) is then evaluated in the form of the identity, not as the cubic: for a perfect
pump, η_d = 1, it is a square times a non-negative factor, and round-off cannot make it
negative. The constructor rejects D < 0. The identity also carries the check of §15.

**How good is the parabola?** Three comparisons with data that did not enter
the derivation:

- *Generic centrifugal pump, from rest to shutoff.* TM-107318 Fig. 4.1.9 (after
  Chaudhry) plots h/(n² + q²) and t/(n² + q²) against atan(n/q). Eleven head markers and
  eleven torque markers of the first quadrant, read by eye, are fitted by
  **a = 1.32, s = −0.89, a_t = 0.49** with rms 0.03 in head and 0.06 in torque. Three
  numbers carry both curves over the whole quadrant. The torque at rest is not
  fitted separately: condition 6 predicts c_t = −0.40, and the figure shows −0.42.
- *H-1 oxygen pump.* With those three numbers and no fitting, hq/t follows the
  measured η/η_d of SP-8109 Fig. 13 within 0.035 from 0.12 to 1.45 of design flow. **The
  head does not follow.** The generic head is 0.23 H_d too high at 0.17 of design flow and
  0.27 H_d too low at 1.44, because this pump is flatter: its own a = 1.09 and s = −0.38
  bring the head within 0.013. An efficiency that fits says little about the head.
- *RL10A-3-3A first fuel stage* (Figs. 4.1.10, 4.1.11). The report's map follows pump
  tests at arctan(n/q) above about 0.6 rad and gives a ≈ 1.2, s ≈ −0.36, a_t ≈ 0.41. At
  rest the parabola then gives h = −0.16q² and t = +0.05q². The report extends the map to
  rest with −1.8q² and −0.2q², values it chose to agree with engine start tests. **Near
  rest the parabola can be wrong by a factor of ten**, and in the sign of a small torque,
  for a pump with an inducer.

`PumpCharacteristic::generic_centrifugal()` returns the three numbers. They are an
**estimate**: read from a printed figure, for industrial pumps on water. Data of
the actual pump should replace them. Typical inputs: a from 1.1 to 1.3 and s from
−0.36 to −0.9 on the pumps above.

For reversed flow with forward rotation, against the second quadrant of Fig. 4.1.9, the
head of the form above is 5 to 24 percent low and the torque is 0.5 to 1.4 times the
figure. Keeping the nq term would be worse: 9 to 33 percent low in head, and a torque
between −0.02 and 0.9 times the figure, negative meaning that the reversed flow would
drive the pump forward. There the form is a bounded, dissipative continuation, so that
a transient can pass through, and not a prediction.

**Shape and stability.** ∂h/∂q = 0 at q/n = −b/(2c). When b > 0 the head rises with
flow below that point. Sutton (§10.5) and SP-8109 p. 67 ask for operation on the falling
side. The code reports q/n = max(0, −b/(2c)).

**Pump against a line.** The line needs Δp_s + kQ|Q|, with a static rise Δp_s (chamber
minus tank, plus column) and k in Pa/(m³/s)². With A = ρg₀H_d, κ = kQ_d²/A,
π = Δp_s/A, forward flow satisfies

  (κ − c)q² − b n q − (a n² − π) = 0,  α = κ − c > 0,  g = a n² − π.

A check valve holds until the shutoff pressure exceeds the static pressure:
q = 0 when g ≤ 0. For g > 0 there is exactly one positive root,

  q = [bn + √(b²n² + 4αg)]/(2α)  when b ≥ 0,
  q = 2g/[√(b²n² + 4αg) − bn]    when b < 0,

written so that nothing cancels. A tank above the chamber gives π < 0, and then
flow passes a pump at rest. A closed valve in the line has k = ∞ and passes nothing. The
first form is ∞/∞ there, so the code asks for it before.

## 6. Temperature rise of the liquid

The pump is adiabatic, so the enthalpy rises by the shaft work, Δh = Δp/(ρη). For a
liquid with cubic expansion coefficient β_T = −(1/ρ)(∂ρ/∂T)_p,

  dh = c_p dT + (1 − β_T T)dp/ρ,

because (∂h/∂p)_T = v − T(∂v/∂T)_p. Integrating with constant properties,

  **ΔT = Δp/(ρc_p) · [1/η − 1 + β_T T]**.

The first part is friction. The second is the reversible heating of compression, and it
is usually left out. For cold water β_TT = 0.06 and it hardly matters. For propellants at
their boiling points it does not: β_TT is 0.40 for oxygen at 91 K, 0.39 for methane at
112 K and 0.37 for parahydrogen at 21 K (CoolProp 8.1.0), larger than 1/η − 1 = 0.33 at
η = 0.75. **Leaving it out loses half of the temperature rise.**

Against an isentropic-efficiency calculation with CoolProp 8.1.0 at η = 0.75, using
inlet properties, the error of the formula is 0.1 percent at 1 MPa and 3 to 5
percent at 40 MPa for oxygen and methane. For hydrogen it is 7 percent at 5 MPa and
37 percent at 40 MPa; mean properties bring that to 9 percent. For the RL10 pumps, with
CoolProp properties, the formula gives 5.29, 5.71 and 2.14 K where the engine model of
TM-107318 predicts 5.13, 5.67 and 2.14 K (Tables 2.2.1, 2.3.1). Without β_T T they would be 3.33, 3.54 and 1.18 K.

## 7. The turbine stage: velocity triangles

A stage is a row of nozzles and a row of moving blades at one mean radius. Between
inlet total pressure and outlet static pressure the gas can release the
isentropic drop Δh_s = C₀²/2.

**Assumption P5:** one mean radius, no radial flow, and a leaving velocity that is
lost (total-to-static). **P6:** the reaction R divides the isentropic drop:
(1 − R)Δh_s in the nozzles, RΔh_s in the blades (SP-8110, p. 28). R = 0 is an
impulse stage.

*Nozzle.* With a velocity coefficient φ_n and the angle α₁ from the direction of
motion, c₁ = φ_n√(1 − R)C₀. Write A₁ = φ_n√(1 − R), and all velocities below as
fractions of C₀.

*Into the blades.* In the frame of the blades the velocity is, along the motion and
along the axis,

  w_u = A₁cos α₁ − ν,  w_a = A₁ sin α₁.

**P7:** a blade with the inlet angle β₁ keeps only the component along itself,

  e = max(0, w_u cos β₁ + w_a sin β₁),

and the component across it is lost. This is the incidence loss w₁² sin²i/2 of TN D-7487
Eqs. B43 and B44. It agrees with tests on sharp-edged turbine blades: SP-8110 Fig. 17
gives an energy coefficient of 0.54 at −40° incidence and about 0.63 at +40°, where
cos²i = 0.59. If e would be negative the gas cannot enter, and e = 0.

*Out of the blades.* The gas expands through RΔh_s and leaves at the angle β₂
against the motion, with a velocity coefficient φ_b:

  w₂ = φ_b√(e² + R).

*Work.* By the moment of momentum at one radius, the torque per unit mass flow is
r_m(c_u1 − c_u2), with c_u1 = w_u + ν and c_u2 = ν − w₂cos β₂. So the **torque
coefficient** is

  **λ(ν) = τ/(ṁ r_m C₀) = w_u + w₂cos β₂**,

and the diagram efficiency, blade work over Δh_s, is

  **η(ν) = νλC₀²/(C₀²/2) = 2νλ(ν)**.

λ is finite at ν = 0. That is the starting torque, and no 0/0 occurs.

**The energy ledger.** As fractions of Δh_s, that is of C₀²/2:

  blade work 2νλ;
  nozzle loss (1 − φ_n²)(1 − R);
  incidence loss w_u² + w_a² − e²;
  blade friction (1/φ_b² − 1)w₂²;
  leaving energy (ν − w₂cos β₂)² + (w₂ sin β₂)².

They add to 1 identically. *Proof.* Expand the leaving energy: ν² − 2νw₂cos β₂ + w₂².
Add the work 2ν(w_u + w₂cos β₂): the sum is ν² + 2νw_u + w₂². Add the friction:
ν² + 2νw_u + w₂²/φ_b² = ν² + 2νw_u + e² + R. Add the incidence loss:
(ν + w_u)² + w_a² + R = A₁² + R = φ_n²(1 − R) + R. Add the nozzle loss: 1 − R + R = 1. ∎

**Impulse stage with symmetric blades** (R = 0, β₁ = β₂ = β_b). While e > 0,

  λ = w_u(1 + φ_b cos²β_b) + φ_b w_a sin β_b cos β_b,

which is **linear in ν**: the torque of an impulse stage falls on a straight line from
the starting torque to zero at the runaway ratio

  ν_run = A₁cos α₁ + φ_b w_a sin β_b cos β_b/(1 + φ_b cos²β_b).

So η = 2νλ is a parabola with its peak at ν_run/2.

Blades are cut for one velocity ratio ν_d: no incidence there means
tan β_b = w_a/(A₁cos α₁ − ν_d). At that ratio w_a sin β_b = w_u sin²β_b/cos β_b, so
λ = w_u(1 + φ_b) and

  η_d = 2ν_d(φ_n cos α₁ − ν_d)(1 + φ_b).

Among all such stages the best is ν_d = φ_n cos α₁/2, with
η_d = ½(1 + φ_b)φ_n²cos²α₁. For a loss-free stage

  **ν* = cos α₁/2,  η* = cos²α₁**.

One set of blades cut for ν_d = cos α₁/2 peaks at ν_run/2, slightly above it. At ν_d the
gas leaves without swirl, so a little more speed adds swirl and incidence loss
only to second order, while e, and with it the axial leaving velocity, falls to
first order. With t = tan α₁ and no losses, ν_run = cos α₁(1 + 3t²)/(1 + 2t²), and the
peak of the one set of blades is

  η_max = cos²α₁ (1 + 3t²)²/[(1 + 2t²)(1 + 4t²)] ≥ cos²α₁,

0.9 percent more at α₁ = 20°. So cos²α₁ is the best of the designs without
incidence, not a bound on the stage. The ledger does not check that the annulus
passes the flow at the lower exit velocity (§13).

**Stage of 50 percent reaction** (R = ½, β₂ = α₁). Take β₁ from zero incidence at ν_d. At
ν = A₁cos α₁ the gas enters along the axis (β₁ = 90°). For φ_n = φ_b = 1, A₁² = ½, and there
w₂² = ½sin²α₁ + ½, λ = cos α₁√((1 + sin²α₁)/2), and

  η = cos²α₁ √(1 + sin²α₁)  at  ν = cos α₁/√2.

The slope of η there is 2(λ + νλ') = 2(λ − ν) > 0, so the peak lies a little higher still.
A reaction stage therefore wants about √2 times the velocity ratio of an impulse
stage. SP-8110 Fig. 13 shows the same order: about 0.45 and 0.8.

**Peak and runaway in general.** λ' = −1 − φ_b cos β₂ cos β₁ e/√(e² + R) while e > 0, and −1 after.
Since φ_b cos β₂|cos β₁| < 1, λ falls strictly, so the runaway ratio is unique. The peak is
the root of (νλ)' = λ + νλ' on (0, ν_run); the ends have opposite signs. It is unique for
R = 0 with β₁ ≤ 90°, where νλ is a parabola on that interval. For other stages this was
checked, not proved, on 15 000 random stages in each of three classes, all with one peak:
R = 0 with β₁ ≤ 90°, 0 < R < 0.95 with β₁ ≤ 90°, and 0.2 < R < 0.95 with β₁ ≤ 135°.
The constructor allows β₁ < 180°; an impulse stage with β₁ > 90° can have two.

**Checks.** SP-8110 Table VII (p. 86), an illustrative example, first rotor of a two-row
velocity-compounded stage: c₁ = 7075 ft/s, U = 1424 ft/s, cos α₁ = 0.971, w₂ = 4570 ft/s, cos β₂ = 0.951. The work
U(c₁cos α₁ + w₂cos β₂ − U) is 556.9 Btu/lb; the table has 351 + 207 = 558.
RL10A-3-3A: an impulse stage with φ_n² = 0.94 and φ_b² = 0.70, both from SP-8110 Fig. 16
and Eq. 3, scaled to the efficiency at the one point ν = 0.458, follows the manufacturer's map of
that two-stage, partial-admission impulse turbine (TM-107318 Fig. 4.1.17) within 0.065
from ν = 0.05 to 0.65, for any α₁ from 14° to 22°. Its peak is at 0.50; the map has 0.53.
The report had no data to cross-check the map.

## 8. The turbine: gas, stages, flow, power

**P8:** the gas is calorically perfect with constants R_g and γ, c_p = γR_g/(γ − 1).
For a pressure ratio Π = p₀₁/p₂ ≥ 1 (Sutton 10–18, Humble 5.26, SP-8110 1b)

  Δh_s = c_pT₀₁[1 − Π^{−(γ−1)/γ}],  C₀ = √(2Δh_s).

**Several stages. P9:** N equal stages in series share Δh_s equally, each loses its
leaving energy, and the reheat of later stages by the losses of earlier ones is
neglected. In truth the second of two stages gets the inlet temperature
T₀₁(1 − η_s f/2) and not T₀₁(1 − f/2), with f = Δh_s/(c_pT₀₁) and η_s the efficiency of a
stage. So the work is larger by the fraction ½(1 − η_s)(f/2)/(1 − f/2): 1.2 percent at a
pressure ratio of 2 (γ = 1.3, η_s = 0.7) and 7.4 percent at 20 (γ = 1.35, η_s = 0.6). Each
stage has the spouting velocity C₀/√N, so its velocity ratio is √N·U/C₀, and

  τ = κ N ṁ r_m Δc_u,  Δc_u = (C₀/√N) λ(√N U/C₀),  P = ωτ,  η = 2κν_Nλ(ν_N),  ν_N = √N U/C₀.

This is the convention of SP-8110 p. 15, √(ΣU²)/C₀. TM-107318 uses it too: its two
stages, with U/C₀ = 0.324 from the listed diameter, speed, work and efficiency,
are listed at 0.4581 = √2 × 0.324.

κ is the **shaft work fraction**: the part of the blade work that is left after disk
friction, leakage and partial admission. Humble's efficiency chart leaves these out;
large turbines reach about 95 percent of the chart and small ones about 75 (Fig.
5.39, p. 263). κ is an input. If the efficiency η_d is known at one velocity
ratio, κ = η_d/[2ν_Nλ(ν_N)] there, and a value above 1 means that the triangles and the
stated efficiency contradict each other: the code reports an error.

In the code Δc_u is computed from C₀/√N and U directly, by the same formulas with all
velocities in m/s. With no pressure ratio C₀ = 0, and nothing is divided by it.

**Mass flow.** The first nozzle row takes the share (1 − R)/N of Δh_s. Its exit pressure is

  p_n/p₀₁ = [1 − (1 − R)(1 − Π^{−(γ−1)/γ})/N]^{γ/(γ−1)}.

With the effective area A = C_dA_t of that row (**P10:** the first row controls the flow)

  ṁ = A p₀₁Γ(γ)/√(R_gT₀₁)                    if p_n/p₀₁ ≤ (2/(γ+1))^{γ/(γ−1)},
  ṁ = A p₀₁/√(R_gT₀₁) · √{2γ/(γ−1) [z^{2/γ} − z^{(γ+1)/γ}]},  z = p_n/p₀₁, otherwise.

The second is ρc for an isentropic expansion to z, and both agree at the critical
ratio, where the second is largest. With p₂ ≥ p₀₁ there is no flow and no torque.
For real rows the flow falls as speed rises, by 10 to 20 percent from rest to the design
speed in TM-107318 Fig. 4.1.16. That is not modeled. The area for a
design flow is that flow over the flow per unit area given by these formulas.

**Exit temperature.** The casing is adiabatic and the work that friction takes goes
back into the gas, so the total enthalpy falls by the shaft work:

  T₀₂ = T₀₁ − P/(ṁc_p).

**The other way round.** A cycle asks which pressure ratio delivers a power:

  Π = [1 − P/(ηṁc_pT₀₁)]^{−γ/(γ−1)},

possible only if P < ηṁc_pT₀₁.

## 9. The shaft

Let pump i turn at ω_i = g_iω. With J_i the inertia of each rotor, the kinetic
energy is ½ΣJ_i ω_i² = ½Jω², J = Σg_i²J_i. The power balance dE/dt = ωτ_t − Σω_iτ_i − ωτ_f,
divided by ω, is

  **J dω/dt = τ_t − Σ g_iτ_i − τ_f**.

τ_f is the drag of bearings, seals and gears on the turbine shaft. At steady state
this is the torque balance of Sutton Eqs. 10-1 to 10-6. J has no source for a
new design: it is an input. The RL10 value is 0.0776 lbf in s² = 8.768·10⁻³ kg m², with
a drag of 20 lbf in = 2.260 N m (TM-107318 Table 2.2.1).

*At rest* drag is static friction. It balances any net torque up to τ_f, and it never
drives the rotor. **P11:** nothing turns the rotor backward. So at ω ≤ 0

  dω/dt = max(0, τ_t − Στ − τ_f)/J.

The **power balance error** is (P_t − ΣP_i − P_f)/P_t: zero at steady state, positive when
the rotor accelerates, and undefined when the turbine gives no power. Sutton Table 11-3
lists turbine and pump powers of the RD-120, RD-170 and RD-253. Their pumps absorb 98.1 to
98.7 percent of the turbine power, so 1.3 to 1.9 percent is left for drag and rounding.

**Check on a complete engine.** TM-107318 Table 6.1.1 lists head, flow, speed, efficiency
and torque of the three RL10A-3-3A pumps in a steady state that the report's engine model
predicts. This checks this module's bookkeeping against an independent model, not against
an engine. The formula τ = ṁg₀H/(ηω) gives their torques
to 0.02 percent. With the gear ratio 0.4 of the oxygen pump and the drag above, the
loads add to 1577.85 lbf in; the turbine torque in the same table is 1577.8.

## 10. Steady matching

With the gas supply and the lines given, everything above is a function of ω alone:
each pump finds its flow from §5, so the net torque N(ω) = τ_t − Σg_iτ_i − τ_f is one
function of one variable.

*Existence.* If N(0) > 0 the rotor starts. The turbine torque is zero at the runaway speed
and negative beyond. The load can be negative too, when tank pressure drives the liquid
through a slow pump, but not at high speed: with a fixed line π/n² → 0, so h → κ(q/n)²
≥ 0 in units of n², and the identity of §5, t = hq + (q − 1)²(a_t + |c|q) at n = 1, gives
t ≥ 0. So N < 0 at high speed as soon as there is gas or drag, and N is continuous where
the flows are. A root exists. *Stability.* Near a root ω*,
d(ω − ω*)/dt = N'(ω*)(ω − ω*)/J. With N' < 0 the rotor returns with the time constant

  T = −J/N'(ω*).

λ falls with speed and pump torque normally rises with it, so N' < 0 is the normal case.
The flow of a pump jumps when b > 0 and the valve opens at g = 0 (§5). If N
changes sign in that jump, there is no steady speed, and the bisection returns the
speed of the jump. The caller can see it in the net torque there.

*There can be more than one.* A valve opens at n² = π/a. Against a static pressure alone
the load just before is (a_t/a)π, and at the best point of the pump, n² = π, it is π. So a
pump with a_t > a loads the shaft more with the valve shut than when it delivers. Take
a = 1.5, s = −1.5, a_t = 1.8, the static pressure of the design point and a turbine
torque 0.9(2 − n) in units of the design torque. The shaft is in balance at n = 0.781
with the valve shut, and at n = 0.953 with the valve open; between them, at 0.816, the
load drops from 1.20 to 0.88 as the valve opens. Both are stable. A rotor that starts
from rest hangs at the first and never delivers. `steady_speed` returns one of the speeds
at which N turns from positive to negative, here the second. Which one a start reaches is
a question for the rotor equation.

## 11. Critical speed

The task that opened this module asks for the "critical power balance error". The two
readings are the power balance error of §9 and the critical speed of the shaft. Both
are here.

A disk of mass m on a shaft with lateral stiffness k, its center of mass off the
axis by e, whirls with m r̈ + k r = m e ω² e^{iωt}. The steady amplitude is
r = eω²/(ω_c² − ω²), unbounded at

  ω_c = √(k/m).

k is an input: it contains the bending of the shaft and the bearings in series, and no
source gives it for a general design. SP-8109 p. 10 keeps the operating speed out of
0.8 to 1.2 ω_c. The code offers ω_c and the test |ω/ω_c − 1| ≥ 0.2.

## 12. Numerical method

Everything is closed form except three roots: runaway ratio, best velocity ratio and
steady speed. Each is the sign change of a continuous function that is positive at 0.

1. *Bracket.* lower = 0. While the function at upper is positive, set lower = upper and
   double upper, at most 64 times; if it is still positive, report that there is none.
2. *Bisect* [lower, upper]: take the midpoint (lower + upper)/2; stop if it equals an end;
   move lower there if the function is positive, else upper; at most 200 steps. Return the
   midpoint of the last interval.
3. *A value that is not a number has no sign.* Report that there is no root. Counted as
   "not positive", it would be bracketed like a root, and a NaN in the input would come
   out as a plausible speed.

The property used is only continuity (intermediate value theorem), so kinks, as at the
clamp of e or at the opening of a valve, do no harm. Two neighboring floating-point
numbers remain at the end, so the error is one unit in the last place of the bracket.
The iterates are the same in every language. If the function changes sign more than once,
one of the changes from positive to negative is found, not always the first (§10).

## 13. What is not modeled

- Head loss *during* cavitation. The module says whether NPSH suffices, not how much
  head is lost when it does not. Nor thermodynamic suppression.
- Zero-speed resistance of a pump with an inducer (§5), and torque in reversed flow.
- Reverse rotation, and a turbine fed backward.
- Partial admission, windage, tip clearance and Reynolds number, except through η_d and κ.
- Continuity through the blade rows: the annulus is taken to open as the axial velocity
  needs.
- Dependence of pump efficiency on speed; SP-8109 Fig. 7 shows it for hydrogen.
- Gas other than calorically perfect; velocity-compounded (Curtis) stages.
- Heat soak into cold hardware, and two-phase flow during chilldown.
- Mass, stress and life. Bearing and seal speed limits. Shaft modes beyond one disk.

## 14. Interface

`T` is the field. Every function takes SI and radians, in the argument order given.
"Rejects" means an `Err` in Rust and `std::invalid_argument` in C++. Constructors are
written so that NaN is rejected, `!(x > 0)` instead of `x <= 0`; evaluations let NaN
through, so a branch that clamps tests `x <= 0`. "Positive" includes finite. Functions
that return a plain number do not check their arguments.

**similarity**

- `STANDARD_GRAVITY` = 9.80665, `FOOT` = 0.3048, `GALLON_PER_MINUTE` = 3.785411784·10⁻³/60,
  `REVOLUTION_PER_MINUTE` = π/30, `STAGE_COUNT_SLACK` = 10⁻⁹.
- `head_from_pressure_rise(pressure_rise, density)` = Δp/(ρg₀).
- `pressure_rise_from_head(head, density)` = ρg₀H.
- `specific_speed(speed, volumetric_flow, head)` = ω√Q/(g₀H)^{3/4}.
- `us_customary_specific_speed(specific_speed)`: the argument times
  (`FOOT`·`STANDARD_GRAVITY`)^{3/4}/(`REVOLUTION_PER_MINUTE`·√`GALLON_PER_MINUTE`).
- `head_coefficient(head, tip_speed)` = g₀H/u².
- `impeller_tip_speed(head, head_coefficient)` = √(g₀H/ψ).
- `impeller_diameter(tip_speed, speed)` = 2u/ω.
- `stage_count(head, maximum_stage_head)` = max(1, ⌈x − max(10⁻⁹, 4ε_m x)⌉), x = H/H_max, an
  integer. Rejects unless both are positive, and a count of 2³¹ or more, which does not
  fit in 32 bits.

**suction**

- `net_positive_suction_head(inlet_total_pressure, vapor_pressure, density)` = (p₀₁ − p_v)/(ρg₀).
- `suction_specific_speed(speed, volumetric_flow, net_positive_suction_head)`.
- `required_net_positive_suction_head(speed, volumetric_flow, suction_specific_speed)`
  = (ω√Q/Σ)^{4/3}/g₀.
- `cavitation_limited_speed(net_positive_suction_head, volumetric_flow, suction_specific_speed)`
  = Σ(g₀NPSH)^{3/4}/√Q, and 0 when NPSH ≤ 0.
- `Inducer::new(hub_to_tip_ratio, blade_cavitation_coefficient)`: rejects unless 0 ≤ ν_h < 1
  and K is positive. `suction_specific_speed(flow_coefficient)`, `best_flow_coefficient()`,
  `inlet_tip_diameter(volumetric_flow, speed, flow_coefficient)`, all of §3.

**impeller**

- `slip_factor(blade_count, exit_blade_angle, diameter_ratio)`: blade_count is an integer,
  diameter_ratio is the mean inlet diameter over the exit diameter.
  Rejects unless Z ≥ 1, 0 < β₂ ≤ π/2, 0 ≤ D₁/D₂ < 1, and unless the result is positive.
- `rotor_hydraulic_efficiency(specific_speed)`: rejects outside [0.1, 3.5].
- `Impeller::new(exit_radius, exit_flow_area, exit_blade_angle, slip_factor)`: rejects unless
  r₂ and A₂ are positive, 0 < β₂ ≤ π/2, 0 < σ ≤ 1. `flow(speed, volumetric_flow,
  inlet_swirl, density)` returns `ImpellerFlow { tip_speed, meridional_velocity,
  tangential_velocity, euler_head, torque }`, with inlet_swirl = r₁c_u1 in m²/s and
  torque = ρQ(r₂c_u2 − r₁c_u1).

**pump**

- `pump_shaft_power(mass_flow, pressure_rise, density, efficiency)` = ṁΔp/(ρη).
- `PumpedLiquid { density, specific_heat, thermal_expansion, temperature }` and
  `pump_temperature_rise(pressure_rise, efficiency, liquid)` of §6.
- `PumpCharacteristic::new(shutoff_head_ratio, head_slope, shutoff_torque_ratio)`: a, s, a_t.
  Rejects unless a is positive, a_t ≥ 0 and finite, c < 0 and finite.
  `generic_centrifugal()` is (1.32, −0.89, 0.49).
  `head_coefficients()` = [a, b, c], `torque_coefficients()` = [a_t, b_t, c_t].
  `head_ratio(speed_ratio, flow_ratio)` and `torque_ratio(speed_ratio, flow_ratio)`: h and t of
  (n, q), with the reversed form when q < 0. `peak_head_flow_ratio()` = max(0, −b/(2c)).
  `minimum_dissipation(design_efficiency)`: the smaller of D(0) and D(x*), §5.
- `PumpDesignPoint { speed, volumetric_flow, head, efficiency }`, head of the whole pump.
- `Pump::new(design_point, characteristic)`: rejects unless speed, flow and head are
  positive, 0 < η_d ≤ 1, and minimum_dissipation(η_d) ≥ 0. `design_torque(density)`
  = ρg₀H_dQ_d/(η_dω_d).
  `state(speed, volumetric_flow, density)` for ω ≥ 0 and Q of either sign returns
  `PumpState { volumetric_flow, head, pressure_rise, torque, hydraulic_power, shaft_power }`
  = {Q, H_dh, ρg₀H, τ_dt, QΔp, ωτ}. `PumpState::efficiency()` is hydraulic over shaft power when
  both are positive, and otherwise nothing (`Option`, `std::optional`).
  `flow_through(speed, line)` with `DischargeLine { density, static_pressure_rise, resistance }`
  is the flow of §5, 0 when a n² − π ≤ 0 and when k = ∞.

**turbine_stage**

- `TurbineStage::new(nozzle_angle, blade_inlet_angle, blade_exit_angle, degree_of_reaction,
  nozzle_velocity_coefficient, blade_velocity_coefficient)`: rejects unless 0 < α₁ < π/2,
  0 < β₁ < π, 0 < β₂ < π/2, 0 ≤ R < 1, 0 < φ_n ≤ 1, 0 < φ_b ≤ 1, and unless
  1 − φ_bcos β₂ max(0, −cos β₁) > √ε_m. The last is the slope of λ far beyond runaway for blades
  that face the motion; below √ε_m the runaway ratio is lost in round-off, and only nearly
  flat blades (β₁ → π, β₂ → 0, φ_b → 1) come there. The constructor finds and keeps ν_run.
- `impulse(nozzle_angle, design_velocity_ratio, nozzle_velocity_coefficient,
  blade_velocity_coefficient)`: R = 0, β₁ = β₂ = atan2(w_a, w_u) at ν_d; rejects unless ν_d is
  positive and w_u > 0, that is β₁ < π/2.
- `half_reaction(` same arguments `)`: R = ½, β₂ = α₁, β₁ = atan2(w_a, w_u) at ν_d; rejects unless
  ν_d is positive.
- `tangential_velocity_change(spouting_velocity, blade_speed)` = w_u + w₂cos β₂ in m/s: every
  formula of §7 times C₀, so the root is √(e² + RC₀²).
- `torque_coefficient(velocity_ratio)` is that function at (1, ν). `diagram_efficiency(ν)` = 2νλ.
- `energy(velocity_ratio)` returns `StageEnergy { work, nozzle_loss, incidence_loss, blade_loss,
  leaving_energy }`. The incidence loss is computed as (w_u sin β₁ − w_a cos β₁)², the velocity
  across the blade, when e > 0, and as w_u² + w_a² when e = 0. The blade loss is
  (1 − φ_b²)(e² + R).
- `runaway_velocity_ratio()`: found by §12 on λ in the constructor, first upper bound 1.
- `best_velocity_ratio()`: §12 on λ + νλ' with first upper bound ν_run, with the closed-form λ'
  of §7, where the fraction e/√(e² + R) is 0 when e = 0.

**turbine**

- `WorkingGas::new(specific_gas_constant, heat_capacity_ratio)`: rejects unless R_g is positive
  and γ > 1 and finite. `specific_heat()` = γR_g/(γ − 1),
  `isentropic_enthalpy_drop(inlet_temperature, pressure_ratio)`, 0 for Π ≤ 1, and
  `spouting_velocity(inlet_temperature, pressure_ratio)` = √(2Δh_s).
- `turbine_power(gas, mass_flow, inlet_temperature, pressure_ratio, efficiency)` = ηṁΔh_s.
- `turbine_pressure_ratio(gas, mass_flow, inlet_temperature, power, efficiency)`: rejects
  unless 0 ≤ P/(ηṁc_pT₀₁) < 1.
- `shaft_work_fraction(stage, stage_count, velocity_ratio, efficiency)`: κ of §8. The velocity
  ratio is U/C₀ of the whole turbine, without √N. Rejects N = 0, a ratio that is not positive or
  gives no diagram efficiency, η outside (0, 1], and κ > 1.
- `TurbineSupply { inlet_pressure, inlet_temperature, outlet_pressure }`: total, total, static.
  Its pressure ratio is 1 when the inlet pressure does not exceed the outlet pressure.
- `turbine_nozzle_area(gas, stage, stage_count, mass_flow, supply)`: rejects N = 0, a flow that
  is not positive, and a supply without a pressure ratio.
- `Turbine::new(gas, stage, stage_count, mean_radius, effective_nozzle_area, shaft_work_fraction)`:
  rejects unless N ≥ 1, r_m and A are positive, 0 < κ ≤ 1.
  `mass_flow(supply)`; `runaway_speed(supply)` = ν_runC₀/(√N r_m).
  `state(speed, supply)` returns `TurbineState { mass_flow, spouting_velocity, torque, power,
  exit_temperature, efficiency, choked }`. The specific work is w = κNUΔc_u with U = ωr_m, so
  T₀₂ = T₀₁ − w/c_p and η = w/Δh_s without dividing by ṁ. In the unchoked flow formula
  z^{2/γ} − z^{(γ+1)/γ} is computed as z^{2/γ}f, with f = 1 − z^{(γ−1)/γ} the drop of the first row.
  Without a pressure ratio: zeros, exit_temperature = T₀₁, not choked.

**rotor**

- `Rotor::new(moment_of_inertia, drag_torque)`: rejects unless J is positive, τ_f ≥ 0 and finite.
  `angular_acceleration(speed, turbine_torque, load_torque)`: (τ_t − Σ − τ_f)/J, and 0 in place
  of a negative value when ω ≤ 0.
- `power_balance_error(turbine_power, absorbed_power)`: nothing unless P_t > 0.
- `critical_speed(lateral_stiffness, rotor_mass)` = √(k/m); `CRITICAL_SPEED_MARGIN` = 0.2;
  `is_clear_of_critical_speed(speed, critical_speed)`: |ω − ω_c| ≥ 0.2ω_c.
- `steady_speed(net_torque, first_upper_bound)`: §12 on a function of ω; a first bound that is
  not positive is replaced by 1. Rejects when N(0) is not positive ("does not start") and when
  64 doublings find no change of sign or a value is NaN ("no steady speed").
- `ShaftPump { pump, speed_ratio }`, speed_ratio = g_i, pump over turbine speed.
- `Turbopump<T, PUMPS>::new(turbine, pumps, rotor)` for an array of PUMPS shaft pumps: rejects
  unless each speed_ratio is positive. `state(speed, supply, lines)`, one line per pump, returns
  `TurbopumpState { turbine, pumps, load_torque, net_torque, angular_acceleration }`: each pump
  at g_iω and its flow through its line, load_torque = Σg_iτ_i, net_torque = τ_t − load − τ_f.
  `steady_speed(supply, lines)` uses `runaway_speed(supply)` as the first upper bound.

## 15. Tests that follow

*Similarity and suction.* Conversion 2733.0 from an example in rpm, gal/min and ft. Specific
speed is the same for a scaled pump. Σ and ω_max invert each other. NPSH_required ∝ ω² at
fixed Q/ω. Σ rebuilt from pressures at the blade tip. φ* maximizes Σ. The four constants of
SP-8052. Continuity through the annulus of diameter D₁. A head of exactly m stages gives m.

*Impeller.* g₀H_E = τω/ṁ. The energy form (u₂² − u₁² + w₁² − w₂² + c₂² − c₁²)/2 gives the same
work through velocities the code does not use. Radial blades without slip give u₂². Slip is
continuous at ε, tends to 1 for many blades and to 0 at D₁ = D₂. Six pumps give 0.70 < η_h < 0.81,
for a hub-to-tip ratio from 0 to 0.6. Eight pumps have an overall efficiency 0.085 to 0.215
below the rotor correlation.

*Pump.* Affinity: state(kω, kQ) scales as k², k², k³ to round-off, for both signs of flow.
Design point reproduced, stationary in η, and the largest η of the curve where the torque is
positive. At rest the head is c q² and the torque finite. Head and torque are continuous
through q = 0. Dissipation is non-negative over speeds and flows of both signs; its closed-form
minimum agrees with a search over q = tan θ that uses t/η_d − hq directly; shapes that create
energy are rejected, and a perfect pump is not. `flow_through` satisfies the line, and flow
passes a stopped pump. The generic numbers against Fig. 4.1.9, also reversed, and against the
measured H-1 efficiency within 0.035; the H-1 head needs its own a and s, within 0.015.

*Temperature.* CoolProp enthalpies at 1 MPa. The enthalpy balance at constant properties.

*Stage.* The ledger adds to 1 on 2700 states. λ is linear for impulse. ν* = cos α₁/2 and
η* = cos²α₁ by a search over designs. ν_run/2, ν_run and η_max of §7 for one set of blades. The
reaction peak at about √2 times the impulse one. SP-8110 Table VII. The RL10 map within 0.065.

*Turbine.* P = ωτ = ṁc_p(T₀₁ − T₀₂) = ηṁΔh_s. Δh_s is the integral of dp/ρ. Choked flow is ρa at
sonic conditions. The flow is continuous and largest at the critical ratio. None without a
pressure ratio. N stages in series equal N separate stages with equal drops. Runaway: τ = 0.

*Rotor.* A free turbine runs away. The steady speed is a fixed point of RK4 on the rotor equation,
and is reached from rest and from above; the approach is exponential with T = −J/N', and the
kinetic energy equals the integral of the net power. Static friction holds a rotor and never
drives it. A shaft hangs at the speed where a check valve opens. The shaft of §10 with two
stable speeds: a start from rest reaches the lower. The RL10 steady state predicted in
TM-107318 Table 6.1.1 is a steady state of this model too, its speed within 0.05 percent.

*In C++, by other routes.* A pure number does not change with the units of length and time.
The inlet size at which an inducer turns fastest has the flow coefficient φ*. A rigid
rotation carries u²/2 of kinetic energy and u²/2 of centrifugal work. A column of liquid
settles at the flow of `flow_through`, and a valve that closes throttles it to nothing.
A liquid with v = v₀(1 + β(T − T₀)) has elementary
entropy and enthalpy, and the error of ΔT against it is of second order in Δp. An ideal
impulse blade is a mirror that moves. The first row passes the largest flux of all
pressures down to its own. A small pressure ratio makes a water wheel. Separate stages with
real temperatures give the reheat of §8. A run-up takes ∫J dω/N. A geared pump equals a
direct one of scaled speed, and two half pumps equal one. A NaN in any input stays visible.

*Between the languages.* Six golden tables from C++, read by Rust: every function, and
impellers, pumps, stages, turbines and shafts of two geared pumps with their steady speed,
drawn at random over the legal domain. The tolerance is 2·10⁻¹⁴ of the size of the terms that a
value is the sum of. It allows for another mathematical library: errors of two units in the
last place on every `pow`, `exp` and trigonometric call moved no value by more than 6·10⁻¹⁵.

*Books, as extra checks.* Humble §8.7.2, pump and turbine; Sutton Problem 10-4 and Table 11-3.

## 16. Constants, estimates and public sources

| Constant | Value | Source |
|---|---|---|
| g₀ | 9.80665 m/s² | definition |
| foot, US gallon | 0.3048 m, 3.785411784·10⁻³ m³ | definitions |
| Wiesner slip | 0.7, 8.16 | TN D-7487 Eq. B51; TP-2199 Eqs. B71, B73; CR-195454 Eqs. 4, 7 |
| rotor efficiency | 0.41989, 2.1524, −3.1434, 1.5673; 1.020, −0.120; 0.8 | TM-106745 Eqs. 24, 25 |
| its range | 0.1 to 3.5 | TM-106745 Fig. 4 |
| margin on critical speed | 0.2 | SP-8109 p. 10 |
| generic pump a, s, a_t | 1.32, −0.89, 0.49 | **estimate**, fitted to TM-107318 Fig. 4.1.9 read by eye |
| slack of the stage count | 10⁻⁹, or 4ε_m of the count if more | chosen: four times the round-off of a product and a quotient, and far below any tolerance on head |
| doublings, bisections | 64, 200 | chosen: 2⁶⁴ covers any first bound; 200 exceeds the bits of f64 |
| largest stage count | 2³¹ − 1 | chosen: a 32-bit integer |

Required inputs with no default: overall pump efficiency, blade cavitation coefficient,
suction capability, blade angles, velocity coefficients, κ, J, τ_f, k.

Accessed 2026-12-25, NASA Technical Reports Server:

- SP-8052, *Liquid Rocket Engine Turbopump Inducers*, 1971: https://ntrs.nasa.gov/citations/19710025474
- SP-8109, *Liquid Rocket Engine Centrifugal Flow Turbopumps*, 1973: https://ntrs.nasa.gov/citations/19740020848
- SP-8110, *Liquid Rocket Engine Turbines*, 1974: https://ntrs.nasa.gov/citations/19740026132
- TM-107318, *RL10A-3-3A Rocket Engine Modeling Project*, 1997: https://ntrs.nasa.gov/citations/19970010379
- TM-106745, *Centrifugal and Axial Pump Design and Off-Design Performance Prediction*, 1994: https://ntrs.nasa.gov/citations/19950013379
- TN D-7487, *Fortran Program for Predicting Off-Design Performance of Centrifugal Compressors*, 1973: https://ntrs.nasa.gov/citations/19740001912
- TM X-2594, *Fortran Program for Calculating Total-Efficiency–Specific-Speed Characteristics of Centrifugal Compressors*, 1972: https://ntrs.nasa.gov/citations/19720020344
- TP-2199, *Computer Code for Off-Design Performance Analysis of Radial-Inflow Turbines With Rotor Blade Sweep*, 1983: https://ntrs.nasa.gov/citations/19830024536
- CR-195454, *Enhanced Analysis and Users Manual for Radial-Inflow Turbine Conceptual Design Code RTD*, 1995: https://ntrs.nasa.gov/citations/19950017042
