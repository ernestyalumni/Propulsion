# Propellant feed: tanks, pressurization, lines and pogo, from first principles

**Serves:** the pump inlet state that an engine cycle starts from
(`EngineCycles.md`), the pressurant that a stage must carry or take from its
engines (`StarshipConfiguration.md`), the pressure surge of a closing valve
(`EngineTransients.md`), and the coupling of thrust, propellant and structure
that makes a vehicle oscillate along its axis.
**Builds on:** `CryogenicPropellantProperties.md` for density, enthalpy, vapor
pressure and viscosity, and `Turbopumps.md` §3 for the suction head a pump needs.
**Modules:** Rust `Cosmos/Rust/cosmos_propulsion/src/liquid_engine/feed_system/`
(`tank_shape`, `ullage_gas`, `pressurized_tank`, `stored_gas`, `expulsion`,
`feed_line`, `line_dynamics`, `polynomial`, `pogo`), C++
`Cosmos/Source/Propulsion/LiquidRocketEngine/FeedSystem/`, golden vectors
`Cosmos/Rust/golden/feed_system_*.tsv`.

Section 10 is the interface: every name, argument order, unit, branch and
iteration rule, so that a twin can be written from this note alone.

Pages are printed folios. Sutton = 9e. Humble = *Space Propulsion Analysis and
Design*. NASA reports are public; their addresses are in §12.

## 0. What the sources give, and where they disagree

| Source | What is used here |
|---|---|
| **Sutton** ch. 6 | What a pressurization system must do and what consumes pressurant (§6.5, from p. 212); the mass balance of a stored gas, Eqs. 6-5 to 6-7, and Example 6-2; water hammer and cavitating venturis named but not calculated (§6.9). Ch. 9 describes pogo at 10 to 50 Hz and the accumulator that cures it. |
| **Humble** ch. 5 | Dynamic pressure and line loss, Eqs. 5.16 to 5.18; the pressure budget, Eq. 5.24; line size, Eqs. 5.56 and 5.57; suction head, Eq. 5.60; tank volume and shape, Eqs. 5.72, 5.74, 5.75, 5.78 and 5.79; pressurant mass, Eqs. 3.68, 5.83, 5.86 to 5.88. |
| **Huzel and Huang** ch. 5, 8, 9 | The book is not on this machine. The roadmap records only that ch. 5 (from p. 135) treats pressurant mass, ch. 8 (from p. 285) tanks and ch. 9 (from p. 305) ducts and pump-inlet line vibration. No equation of it is used. |
| **NASA SP-8055** | Pogo: feedline frequencies with an accumulator, Eq. 1 (p. 15); the damping gain margin, Eq. 2, and its approximation, Eq. 3 (pp. 27–28); neutral stability at coincidence, Eqs. A-1 to A-3 (p. 35); 6 dB as the margin that was required (p. 14). |
| **de Quay and Hodge 2010** | The definition of the collapse factor and the range of measured values (pp. 4, 16–17). |
| **Brennen 2012** | Transfer matrix of a cavitating pump, compliance and mass flow gain factor (pp. 1–2). |
| **Churchill 1977, Colebrook 1939** | Pipe friction. Read through a public summary; the constants are checked here against the laminar law, the smooth and the rough law (§5). |

Errors and disagreements, each checked by derivation or by an independent
calculation:

1. **Humble, Eqs. 5.83 and 5.86 to 5.88, and Sutton, Example 6-2 "isentropic",
   put all of the gas at the end of the bottle's isentrope.** The gas that has
   left the bottle did not expand reversibly: it was throttled by the regulator,
   which keeps its enthalpy. With the first law (§4) an adiabatic system
   needs V₀ = γpΔV/(p₀ − p_g). For Humble's stage (helium, 21 MPa, 273 K, 938.8
   kPa, 5.949 m³ with his margin) that is 17.1 kg in 0.462 m³. The book has
   40.4 kg in 1.091 m³, 2.4 times as much. For Sutton's example it is 2.19 kg
   in 0.097 m³ against 3.05 kg and 0.135 m³. An integration of the energy balance
   of bottle and tank reproduces the first-law values to 10⁻⁹ and not the
   books'. The books' numbers err on the safe side: gas over a cryogenic
   liquid is cooled, and then more is needed. That margin belongs in a collapse
   factor with a reason, not in the expansion.
2. **Sutton, Eq. 6-7, isothermal, is the lower bound** and is confirmed: the
   adiabatic need is γ times the isothermal one, no more.
3. **Total against static pressure.** Humble's budget (Eq. 5.24) adds the dynamic
   pressure ½ρv² of the line to the tank pressure, because the injector is
   measured from static pressure. A pump turns inlet *total* pressure into head,
   and NPSH is defined with it (Sutton 10-15). So here ½ρv² is subtracted
   only when a static pressure is asked for. Counting it in both
   places is wrong by 57 kPa for oxygen at 10 m/s.
4. **Humble's line loss** of 35 to 50 kPa (Eq. 5.18) is a target, not a law. It is
   not in the code.
5. **Ullage.** Sutton gives 3 to 10 percent of the tank, Humble 1 to 3
   percent. The ullage is an input.
6. **SP-8055** writes flow as weight per time and compliance as volume per
   pressure. Here flow is mass per time, compliance is **mass per pressure**
   (kg/Pa) and inertance is pressure per rate of mass flow (1/m).

## 1. The system and its symbols

A tank holds liquid under a gas, the *ullage*. The engines take the liquid from
its lowest point through a line to a pump. Pressure at the pump comes from the
gas and from the weight of the liquid column in the accelerating vehicle. Gas must
be supplied to fill the space that the liquid leaves.

| Symbol | Meaning | Unit |
|---|---|---|
| a | axial acceleration that an accelerometer reads, positive forward | m/s² |
| R, L_b | inner radius and length of the tank's barrel | m |
| b_l, b_u | signed heights of the lower and upper dome | m |
| z | height above the lowest point of the tank | m |
| V_t, V_l, V | volume of the tank, of the liquid, of the ullage | m³ |
| A_s, A_w | free surface, tank wall in contact with the gas | m² |
| T, p, ρ | temperature, pressure, density of the ullage | K, Pa, kg/m³ |
| m_g, m_v | mass of foreign pressurant, of propellant vapor in the ullage | kg |
| u, h | specific internal energy, enthalpy | J/kg |
| T_l, ρ_l, h_l | bulk liquid: temperature, density, enthalpy | K, kg/m³, J/kg |
| T_s, T_w | temperature of the liquid's surface, of the dry wall | K |
| α_w, α_g, α_l | heat transfer: gas to wall, gas to surface, surface to bulk liquid | W/(m² K) |
| c_w″ | heat capacity of the wall per area | J/(m² K) |
| ṁ_in, ṁ_out, ṁ_v, ṁ_c | flow of pressurant in, liquid out, gas vented, vapor condensing | kg/s |
| D, L, A, ε | line diameter, length, flow area, absolute roughness | m, m, m², m |
| ṁ, w | mass flow, its perturbation | kg/s |
| c, 𝒶 | sound speed of the liquid, wave speed in the line | m/s |
| Z = 𝒶/A | characteristic impedance | 1/(m s) |
| I = L/A | inertance | 1/m |
| C | compliance, mass stored per pressure | kg/Pa |

*a* is the specific force: thrust minus drag over mass. It is a₀ = g₀ on the
launch pad and zero in free flight, where no liquid column presses on a pump.

## 2. The shape of the tank

**System.** A barrel closed by two domes, each half an ellipsoid of revolution
with semi-axes R, R and |b|. A *positive* dome height bulges out of the tank. A
*negative* one bulges into it: that is the far side of a common bulkhead, whose
other face is a positive dome of the neighboring tank. Zero is a flat plate. This
is the convention of the slosh module (`PropellantSlosh.md` §11), extended to an
upper dome that bulges inward and to the wall area.

Both inward domes must fit: L_b ≥ max(0, −b_l) + max(0, −b_u).

**Outward dome.** At depth y from the apex, x = y/b, the section is πR²(2x − x²). So

  V(y) = πR²b(x² − x³/3) = ⅔πR²b · v,  v = (3x² − x³)/2.      (2.1)

**Exact inverse.** Put 1 − x = 2 sin φ. Then 3(1−x) − (1−x)³ = 6 sin φ − 8 sin³φ = 2 sin 3φ,
and the left side is 2(1 − v). So 1 − v = sin 3φ. With 1 − v = cos 2θ, that is
sin θ = √(v/2), it follows that φ = π/6 − 2θ/3 and

  x = 1 − 2 sin(π/6 − 2θ/3) = 2 sin²(θ/3) + √3 sin(2θ/3),  θ = arcsin√(v/2).   (2.2)

Both terms are positive, so a nearly empty dome keeps its digits. The gas in an
upper outward dome has the same shape upside down.

**Inward dome.** Beside it, at distance y from its rim, the ellipsoid has the
section πR²(1 − y²/b²), so the liquid has the rest:

  A_s = πR² y²/b²,  V = πR² y³/(3b²),  y = (3b²V/(πR²))^{1/3},  0 ≤ y ≤ |b|.   (2.3)

**Barrel.** V = πR²(z − z₀) with z₀ = b_l/3 for b_l ≥ 0 and z₀ = 2|b_l|/3 for b_l < 0, for z between the
lower dome and the upper one. Capacity: πR²(⅔b_l + L_b + ⅔b_u), signs included.

**Wall area.** An ellipsoid r = R√(1 − s²), s = ζ/|b|, has r√(1 + r′²) = R√(1 + e s²) with e = R²/b² − 1.
From the rim to a distance ζ the area is

  𝒵(ζ) = 2πR|b| J(ζ/|b|),  J(s) = ∫₀ˢ√(1 + e u²)du
     = ½[s√(1 + es²) + arsinh(√e s)/√e]  (e > 0), arcsin for e < 0.        (2.4)

For |e|s² < 10⁻² the code uses the series of J in y = es²: s(1 + y/6 − y²/40 + y³/112 −
5y⁴/1152 + 7y⁵/2816). The first term left out is 21y⁶/13312, below 2·10⁻¹⁵. As b → 0 the area goes to
πR², the flat plate, which counts as wetted when any liquid stands on it (lower)
or when the tank is full (upper).

**Assumption T1.** The free surface is flat and normal to the axis: lateral
acceleration is small against a. Lines and baffles inside the tank are not
subtracted.

## 3. The gas in the ullage

**Assumption U1: one temperature.** The ullage is well mixed. Real ullages are
stratified, warm at the top. The gas that touches the liquid is then the coldest, so for the same
coefficient the mixed model gives more heat to the surface than the real ullage does. At the wall the
heat is linear in the local difference of temperature, and in a barrel only its mean counts, so there the
error is smaller. The coefficients of §3.3 are therefore those of a *mixed* model and must come from tests or
from a reduction of them with a mixed model.

### 3.1 Two gases in one volume

Up to two gases share the volume: a foreign pressurant such as helium (mass m_g)
and vapor of the propellant (m_v). In autogenous pressurization there is only
the second.

**Assumption U2.** Each gas acts as if it were alone in the volume V at
temperature T. Then the Helmholtz energies add, F = m_g f_g(T, m_g/V) + m_v f_v(T, m_v/V), and all else
follows by differentiation:

  p = Σp_i(T, ρ_i),  U = Σm_i u_i(T, ρ_i),  ρ_i = m_i/V.              (3.1)

This is exact for either gas alone, with a real equation of state, and exact for
mixed perfect gases. Because it comes from one potential it cannot create energy.
What it leaves out is the attraction between unlike molecules, which matters
little for helium.

**The two gas models.** For propellant vapor the reference equation of
state is used. A warm autogenous gas is nearly perfect, but at 5 bar and
saturation oxygen has a compressibility factor of 0.899 and methane 0.891
(CoolProp 8.1.0). For helium
the *covolume gas* p(1/ρ − β) = R_gT is used. Its energy depends on temperature
only:

  p = ρR_gT/(1 − βρ),  u = c_vT,  h = c_pT + βp,  c_p = c_v + R_g.          (3.2)

β = 0 is the perfect gas. The same β describes two effects of stored helium: at 20 MPa and 293 K
it takes 9.5 percent more room than a perfect gas, and it warms when throttled, ∂T/∂p at constant h
being −β/c_p. The value β = 2.964·10⁻³ m³/kg is the second virial coefficient of helium at 293.15 K over
its molar mass, 11.865 cm³/mol over 4.0026 g/mol (CoolProp 8.1.0). With it Z(20 MPa, 293.15 K) = 1.0974 against
1.0952, Z(20 MPa, 150 K) = 1.1903 against 1.1927, and throttling from 20 to 0.5 MPa warms the gas by 11.1 K
against 12.1 K.

### 3.2 Mass and energy balance

**System.** The gas between the wall, the dome and the moving surface of the
liquid. Through its boundary pass the pressurant, vented gas, and vapor that
condenses. The liquid has constant density, so the ullage grows by

  V̇ = (ṁ_out − ṁ_c)/ρ_l.                                    (3.3)

Energy balance of a volume with a moving boundary, with kinetic energy neglected (gas enters at
a few percent of its sound speed):

  U̇ = ṁ_in h_in − ṁ_v h̄ − ṁ_c h_v(T_s) − q_w − q_g − pV̇,              (3.4)

h̄ = Σm_ih_i/m the enthalpy of the mixed gas that is vented. Vapor that condenses leaves as saturated
vapor at the surface temperature T_s: whatever it lost on its way through the
boundary layer is in q_g, which is the heat conducted *at the surface*. Its flow
work p·(volume) is in h_v; the work of the moving surface is in pV̇.

Masses: ṁ_g and ṁ_v follow from the inflow of each species, the vent in
proportion to mass, and −ṁ_c for the vapor.

**Temperature.** Differentiate (3.1). With C_v = Σm_ic_{v,i}, (∂u/∂ρ)_T = (p − Tp_T)/ρ², p_T = (∂p/∂T)_ρ:

  C_vṪ = U̇ − Σ(h_i − Tp_{T,i}/ρ_i)ṁ_i − (Tp_T − p)V̇.               (3.5)

For perfect gases h_i − R_iT = u_i and Tp_T = p, and this is the familiar balance. Put (3.4) into (3.5): p cancels,

  C_vṪ = E − Σ(h_i − Tp_{T,i}/ρ_i)ṁ_i − Tp_T V̇,                      (3.6)

where E is (3.4) without its last term.

**Pressure rate**, needed by a regulator:

  ṗ = p_TṪ + Σp_{ρ,i}(ṁ_i − ρ_iV̇)/V.                          (3.7)

It is affine in ṁ_in, so the inflow for a wanted ṗ is found from two evaluations
of (3.6) and (3.7), at zero and at one kilogram per second, without iteration:

  ṁ_in = (ṗ_wanted − ṗ(0))/(ṗ(1) − ṗ(0)),  not below zero.            (3.8)

ṗ(1) − ṗ(0) > 0 for every gas here: gas that enters brings enthalpy.

### 3.3 Heat to the wall and to the liquid, and condensation

  q_w = α_wA_w(T − T_w),  q_l = α_lA_s(T_s − T_l),  q_g = α_gA_s(T − T_s) B(φ).       (3.9)

**Assumption U3.** The surface of the liquid is in equilibrium with its
vapor: T_s = T_sat(p_v), p_v the partial pressure of the vapor. The mass that crosses is what the
heat balance of the surface requires,

  q_g + ṁ_ch_v(T_s) = q_l + ṁ_ch_l(T_s)  ⇒  **ṁ_cΛ = q_l − q_g**,  Λ = (h_v − h_l)(T_s).   (3.10)

**The factor B.** α_g is measured, or correlated, at a surface that lets nothing through. Vapor that condenses
flows through the boundary layer and carries its own heat with it. Take the layer as a stagnant
film with the flux j = ṁ_c/A_s of vapor toward the surface, at y = 0. In steady state the total energy flux is the same at every y,

  k dT/dy + j(h(y) − h_v(T_s)) = k dT/dy|₀ = q_g/A_s.

With a mean heat capacity c̄ = (h_v(T, p_v) − h_v(T_s))/(T − T_s) this is a linear equation for T − T_s. Its solution between T_s at y = 0 and T at the edge
of a film with k/δ = α_g gives

  B(φ) = φ/(1 − e^{−φ}),  φ = ṁ_cc̄/(α_gA_s).                       (3.10a)

B(0) = 1. For strong condensation q_g → ṁ_c(h_v(T) − h_v(T_s)): the vapor leaves the *gas* with the enthalpy it had
there, as it must. For strong evaporation B → 0: the vapor that streams away shields the surface.

Without B the model breaks the second law. The gas would lose only cold vapor, and an oxygen ullage fed at 300 K, with α_g = 5 and α_l = 2000 W/(m² K), would warm to 316 K
with no source of heat above 300 K. This was seen in a calculation before the factor was put in.

(3.9) and (3.10) give one equation for φ,

  (Λ/c̄)φ + (T − T_s)B(φ) = q_l/(α_gA_s),                          (3.10b)

whose left side grows with φ as long as T_s − T < Λ/c̄, about 200 K. Because max(0, φ) ≤ B ≤ 1 + max(0, φ), the root lies between the solutions with B
replaced by these two bounds, and Brent's method finds it. With α_g = 0 the limit is explicit: ṁ_c = q_l/(Λ + h_v(T) − h_v(T_s)) for
condensation, ṁ_c = q_l/Λ and q_g = 0 for evaporation.

This is why an autogenous tank loses its pressurant. At 5 bar oxygen condenses at 108.8 K. Under it
the bulk liquid is at 90 K or, subcooled, at 67 K; heat runs from the surface into
the liquid and vapor condenses to supply it. The coefficient α_l stands for
conduction and stirring below the surface. It is small in a calm tank and
grows by orders of magnitude when the liquid sloshes. ṁ_c < 0 is evaporation.

A liquid with no vapor in its ullage at all (m_v = 0, RP-1 under helium) exchanges only
heat: ṁ_c = 0 and q_g = α_gA_s(T − T_l) goes into the liquid.

**The bulk liquid** keeps T_l and ρ_l. Its balance, with h_l = u_l + p/ρ_l, leaves an excess

  Ė_l = q_l + ṁ_c(h_l(T_s) − h_l(T_l)),                             (3.11)

which in reality sits in a warm layer near the surface, the last liquid to
leave the tank. The code accumulates it, so that the energy of the whole tank closes:

  d/dt[U + E_w + E_l + m_l(h_l − p/ρ_l)] = ṁ_inh_in − ṁ_vh̄ − ṁ_out h_l − (m_l/ρ_l)ṗ.   (3.12)

(The last term is the compression of a liquid whose enthalpy, not energy, is held constant.)

**The dry wall** has one temperature. As the liquid falls it uncovers wall at
T_l. Let E_w = c_w″A_w(T_w − T_l) be the *excess* energy of the dry wall. New wall adds area but no
excess, so

  Ė_w = q_w,  T_w = T_l + E_w/(c_w″A_w).                        (3.13)

**Not modeled:** vapor that condenses on wall that the falling liquid has just uncovered. It warms that wall from T_l to T_s and
takes c_w″(T_s − T_l)/Λ per area: for 4 mm of steel (8 kJ/(m² K), estimated from 7900 kg/m³ and 250 J/(kg K) near 100 K) under oxygen at 5 bar, 0.8 kg/m². In a tank of 9 m diameter that is about 5 percent of the
pressurant. The mean T_w of this model cannot see it.

No derivative of the area is needed. If the level rises, warm wall is covered and
its heat goes to the liquid; this model leaves it in the wall that is still
dry. Wall heating from outside is not modeled.

### 3.4 What is reported: pressurant mass and collapse factor

The **collapse factor** is the pressurant that was used over the pressurant that an
adiabatic, well-mixed tank without mass transfer would use (de Quay and Hodge,
p. 4). For a covolume gas that ideal mass has a closed form. With U = m c_vT and p(V − mβ) = mR_gT the adiabatic
balance at constant p, U₂ − U₁ + p ΔV = Δm h_in, gives

  Δm (c_pT_in + βp + βp c_v/R_g) = (c_p/R_g)p ΔV  ⇒  Δm = p ΔV/(R_gT_in + βp) = **ρ(p, h_in) ΔV**,   (3.14)

whatever the temperature of the gas in the tank before. So the ideal mass is the density of the
incoming gas at tank pressure times the volume it displaces, and the module uses

  CF = ∫ṁ_in dt / ∫ρ(p, h_in)(ṁ_out/ρ_l)dt                          (3.15)

for every gas. For a real gas ρ(p, h_in)ΔV is the ideal mass up to the variation of its heat
capacity and compressibility between T_in and the ullage temperature. A test measures it for oxygen at 5 bar.

(3.14) takes the same c_v/R_g and β for the gas that is there and the gas that enters. Helium (c_v/R_g = 3/2) over
oxygen vapor (5/2) at another temperature is different: with κ = c_v/R_g the balance of an adiabatic tank is

  κ_g p_g V₂ + κ_v p_v V₂ − κ_v p V₁ + pΔV = Δm c_p T_in,  T₂ = pV₂/(ΔmR_g + m_vR_v),            (3.14a)

and helium at 300 K let into a tank with 30 percent ullage of vapor at 100 K has CF = 1.135 without any
loss, 1.036 with 5 percent ullage. The reference of (3.15) is a convention there, and CF − 1 is not all loss.

**Upper bound.** If the ullage is cooled to saturation and nothing condenses, it holds ρ_sat(p)
per volume. Of an ullage that begins with ρ₁V₁ that asks for ρ_satV₂ − ρ₁V₁. When it begins saturated this is
ρ_satΔV, so CF ≤ ρ_sat(p)/ρ(p, h_in), the *saturation rule*. A warm ullage that is chilled on the way, or
condensation, can exceed it.

Measured cumulative factors for supercritical tanks are 1.05 to 1.60 at the end of expulsion, and up to 4.1 at its start (de Quay and Hodge, p. 17).

## 4. Gas stored in a bottle

**System.** A rigid bottle of volume V_b with gas at ρ = m/V_b, p₀ at first. Gas leaves at the
state in the bottle and passes a regulator. The regulator does no work and is too
short for heat transfer, so it keeps the enthalpy: h_in = h(T, ρ) of the bottle.
Energy balance, with heat from surroundings at T_e through a conductance G (W/K):

  ṁ_b = −ṁ_in,  m c_vṪ = −ṁ_in(h − u − ρu_ρ) + G(T_e − T) = −ṁ_in T p_T/ρ + G(T_e − T).   (4.1)

(The second form uses u_ρ from §3.2.) With G = 0 the gas that stays expands isentropically, T(1/ρ − β)^{γ−1} = const,
although the process as a whole is irreversible. With G → ∞ it stays at T_e.

**How much gas is needed**, perfect gas, adiabatic. The enthalpy that left the
bottle is its loss of energy, V_b(p₀ − p_g)/(γ − 1). In the tank it raised the energy by p ΔV/(γ − 1) and did the
work pΔV, together γpΔV/(γ − 1). So

  **V_b = n p ΔV/(p₀ − p_g)**,  m₀ = p₀V_b/(R_gT₀),                    (4.2)

with n = γ. When bottle and tank stay at T₀, conservation of mass gives the same with n = 1, Sutton Eq. 6-7. p_g is the
pressure left in the bottle, above p by the drop of the regulator.

The simulation of §6 needs no such formula; (4.2) is the check on it and the first
estimate.

## 5. The feed line

**System.** A pipe of constant section, full of liquid, fixed in the vehicle. In the
accelerating frame the momentum of the liquid column gives between the free
surface (pressure p, velocity ≈ 0) and the pump inlet, at height difference z + H,

  p₀₁ = p + ρa(z + H) − Δp_loss − (L/A) dṁ/dt.                 (5.1)

p₀₁ is the total pressure at the pump inlet, z the height of the surface above the tank's outlet and H the height of
that outlet above the pump. Static pressure is p₀₁ − ½ρv². So the inlet pressure follows the acceleration and
the liquid level with no delay but that of sound. Sutton builds the same sum for Eq. 10-15, with a = g₀.

**Friction.** Dimensional analysis leaves Δp = (f L/D + K)½ρv², f(Re, ε/D), Re = ρvD/μ, K the sum of the loss coefficients
of inlet, bends, bellows and valves. In laminar flow the Navier–Stokes equations give f = 64/Re exactly. In
turbulent flow the logarithmic law of the wall gives 1/√f = −2 log₁₀(ε/(3.7D) + 2.51/(Re√f)) (Colebrook), whose constants
are measured. Churchill joined all regimes in one explicit expression,

  f = 8[(8/Re)¹² + (𝒜 + ℬ)^{−3/2}]^{1/12},
  𝒜 = [2.457 ln(1/((7/Re)^{0.9} + 0.27ε/D))]¹⁶,  ℬ = (37530/Re)¹⁶.            (5.2)

Its rough limit is 1/√f = (2.457/√8) ln(D/(0.27ε)) = 2.000 log₁₀(3.704D/ε), the rough
law. Its laminar limit is 8·8/Re. Between Re = 4000 and 10⁸ and ε/D up to 0.05 it lies between 0.7 percent below and 3.1 percent above
Colebrook (a test measures it). Between 2100 and 4000 real pipes are not
reproducible, and this is one smooth guess.

The twelfth and twenty-fourth powers leave the range of single precision. With α = |2.457 ln(…)|, b = 37530/Re, M = max(α, b), r = min(α, b)/M
and P = M⁻²(1 + r¹⁶)^{−1/8}, which is the twelfth root of (𝒜 + ℬ)^{−3/2}, the code computes f = 8h(1 + (l/h)¹²)^{1/12}, h and l being the larger and the smaller of 8/Re and P.
Below Re = 1 it uses 64/Re, where the other terms of (5.2) are under 10⁻⁹⁰. The loss is odd in the flow and zero at rest.

**Assumption L1.** The flow is quasi-steady for friction and fully developed. **L2.** The liquid is at bulk temperature; heating by friction is
under 0.05 K for a loss of 50 kPa.

**Suction head.** NPSH = (p₀₁ − p_v)/(ρg₀) with p_v the vapor pressure at the liquid's temperature (Sutton 10-15,
Humble 5.60). It is negative when the liquid boils in the line. Density and viscosity are taken at the ullage pressure. Oxygen at 90 K is
0.2 percent denser 1 MPa higher up in pressure, which is the error.

**Pressure budget.** Solved for the ullage pressure, (5.1) gives what a tank must hold for a required inlet pressure. For a pressure-fed engine
the "inlet" is the injector manifold: p_c + Δp_inj + Δp_cool, plus ½ρv² if that is a static pressure. This is Humble's Eq. 5.24 with the
liquid column added.

## 6. Emptying the tank

State: T, m_g, m_v, m_l, E_w, E_l, and for a bottle its gas mass and temperature. The flow of liquid is given. Three supplies:

- **blowdown**: ṁ_in = 0;
- **autogenous**: vapor of the propellant at a given enthalpy, from the engines;
- **stored**: foreign gas at the enthalpy of the bottle.

The last two are controlled by a regulator with a set pressure p_s and a time constant τ_r: ṗ_wanted = (p_s − p)/τ_r in (3.8). When (3.8) is negative the
valve is shut and the pressure is above p_s: heating or evaporation holds it. A bottle whose pressure is not above tank pressure by the drop of the regulator
is exhausted, and the run ends with that error.

The equations are integrated with classical RK4 at a fixed step. Their fastest scales are τ_r and m c_v/(αA). RK4 amplifies a decay faster than 2.785 per step, so a step longer than 2τ_r is refused; m c_v/(αA) is the user's to watch. Everything on the right is smooth except
the valve's closing, which costs one step of reduced order.

## 7. Waves in the line

**Wave speed.** A pressure wave compresses the liquid and widens the pipe. For a thin elastic wall of thickness e and modulus E the hoop stress is
pD/(2e), so the relative growth of area is dA/A = ψ D dp/(E e), and

  1/𝒶² = 1/c² + ρψD/(E e).                                  (7.1)

(dA/A is twice the hoop strain.) ψ = 1 when expansion joints leave the pipe free along its axis. When it is
held, the axial stress ν·(hoop stress) reduces the hoop strain by (1 − ν²), so ψ = 1 − ν².

**Equations.** For v ≪ 𝒶 the convective terms are small of order v/𝒶 (about 1 percent) and

  ∂p/∂t + Z𝒶 ∂ṁ/∂x = 0,  ∂ṁ/∂t + A∂p/∂x = −A φ(ṁ),  φ = f ṁ|ṁ|/(2ρDA²) − ρa sinθ.       (7.2)

Add Z times the second to the first and subtract it. On dx/dt = ±𝒶

  dp ± Z dṁ + φ dx = 0,                                      (7.3)

where dx has the sign of the direction of travel. So p + Zṁ travels down the pipe and p − Zṁ up it: the **method of characteristics**. On a grid with Δx = 𝒶Δt both arrive exactly at grid points and
nothing is interpolated. The losses of the fittings are spread along the pipe like friction, so Δxφ is (Δp_loss(ṁ) − ρaH)/N per piece, and the dynamic pressure, of order v/𝒶 beside a wave, is left out. From the points left (A) and right (B) one step earlier

  p_P + Zṁ_P = C⁺ = p_A + Zṁ_A − Δx φ(ṁ_A),
  p_P − Zṁ_P = C⁻ = p_B − Zṁ_B + Δx φ(ṁ_B).                         (7.4)

Taking φ at the foot keeps a steady flow steady exactly. The error from friction is of first order in Δx; without friction the solution is exact at the
grid points. At the tank p is given, at the outlet either ṁ or an orifice of effective area S against pressure p_b, ṁ = S√(2ρ|p − p_b|)sgn(p − p_b). With C = C⁺ − p_b

  ṁ = 2C/(Z + √(Z² + 2|C|/(ρS²))),                             (7.5)

written so that S → 0 needs no special case except S = 0 itself. **Assumption W1.** The
liquid column does not tear: if a pressure falls to the vapor pressure, (7.2) no longer describes the pipe and the code returns an error.

**Joukowsky.** Stop a flow v suddenly at the outlet. The wave that runs up carries p − Zṁ unchanged from the steady flow ahead, so the pressure rises by
Z Δṁ = **ρ𝒶Δv**. The surge lasts until the reflection returns from the tank, 2L/𝒶. A valve that closes linearly in t_c > 2L/𝒶 reaches only 2LΔṁ/(A t_c) = 2ρLΔv/t_c.

**Frequencies.** Without friction, p = P sin(kx) with ω = 𝒶k satisfies (7.2) and p = 0 at the tank. Then ṁ = i(P/Z)cos(kx). Let the line end in
a compliance C_e, C_eṗ = ṁ: cos(kL) = ωZC_e sin(kL), and with y = kL and the line's own compliance C_L = AL/𝒶²

  **y tan y = C_L/C_e**.                                        (7.6)

Limits: C_e = 0, a closed end, y = (n − ½)π, ω = (2n − 1)π𝒶/(2L). C_e = ∞, an open end, y = nπ with the lowest root going to zero as ω = 1/√(IC_e): the
liquid column on the spring of the cavitation bubble. One root lies in each interval ((n − 1)π, (n − ½)π), and with y = (n − 1)π + x the code finds x as the zero of y sin x − (C_L/C_e)cos x in (0, π/2) with Brent's method. For a soft end the first root is 1/√(I(C_e + C_L/3)).

## 8. Pogo

### 8.1 The loop

The structure vibrates along its axis. The tank and the pump move, the pressure in the liquid changes, the pump delivers more or less, the thrust changes, and
the thrust drives the structure. If it does so with the right phase the vibration grows. Sutton §9 describes it; SP-8055 is the design criterion.

**Assumption G1.** One structural mode, one propellant, all its lines and engines
lumped into one (areas, flows and thrusts added). Small perturbations about steady flow. **G2.** The mode is given: it was calculated with the liquid in the tank,
the outlet *closed*, and without the liquid in the line.

| Symbol | Meaning | Unit |
|---|---|---|
| q, M, ω, ζ | generalized displacement, modal mass, frequency, damping ratio | m, kg, rad/s, 1 |
| φ_t, φ_p, φ_e | displacement (forward) per q of the tank outlet, the pump, the thrust point | 1 |
| Γ | pressure at the tank outlet per q̈ | Pa s²/m |
| w | perturbation of a mass flow, positive toward the engine | kg/s |
| p_t, p_L, p_s | pressure at the tank outlet, at the end of the line, at the pump inlet | Pa |
| R_l | linearized resistance of the line, 2Δp_loss/ṁ | Pa s/kg |
| C_b, M_b | cavitation compliance, mass flow gain factor | kg/Pa, s |
| C_a, I_a, R_a | accumulator: compliance, inertance and resistance of its neck | kg/Pa, 1/m, Pa s/kg |
| 1+m | pump gain ∂p_d/∂p_s | 1 |
| R_e, I_d | resistance from pump to chamber with the slope of the pump's head; inertance of the discharge line | Pa s/kg, 1/m |
| κ, τ | ∂p_c/∂w and the lag of the chamber | Pa s/kg, s |
| Θ | ∂(thrust)/∂p_c | m² |

For a rigid tank Γ = ρhφ_t, h the depth of the liquid.

### 8.2 The equations

**Liquid in the line.** Friction apart, the liquid in a straight pipe does not feel the pipe slide along it. So the flow *relative to the ground*, w°, obeys (7.2)
as if nothing moved. The flow relative to the structure at a place that moves with φq is

  w = w° + ρAφ q̇.                                          (8.1)

At the tank, w_t = w°(0) + ρAφ_tq̇. At the pump, w_in = w°(L) + ρAφ_pq̇. The resistance is put at the pump end, p_s = p_L − R_lw_in.

**Tank.** p_t = Γq̈. The tank itself is so wide that outflow does not change its pressure (its self-inertance is of order 1/R against L/A).

**Pump inlet.** Cavities fill the inlet. Their volume shrinks with inlet pressure and with inlet flow, so, in Brennen's convention with total pressure,

  w_b − w_p = C_bṗ_s + M_bẇ_b,                                (8.2)

w_b the flow into the pump, w_p the flow through it. An accumulator beside the pump
takes w_a = w_in − w_b, with p_s − p_a = I_aẇ_a + R_aw_a and C_aṗ_a = w_a. For a gas volume V_a at pressure p_a and polytropic exponent n, C_a = ρV_a/(n p_a).

**Pump, discharge, chamber, thrust.**

  (1+m)p_s = (R_e + I_ds)w_p + p_c,  (1 + τs)p_c = κw_p,  F = Θp_c.               (8.3)

**Structure.** Three forces act on the mode besides its own stiffness and damping.

1. Thrust at φ_e.
2. Outflow. By G2 the tank pressure is Γq̈ when the outlet is closed. That coupling comes from a term −Γq̇V̇ in the kinetic energy, V̇ = w_t/ρ the outflow, for the momentum
   conjugate to the outflow is what the pressure p_t works on. The same term gives the equation of q the force Γẇ_t/ρ. For a rigid tank it is plain: when liquid
   accelerates out of the tank, the liquid that stays presses less on the bottom, by ρhV̈.
3. Pressure on the ends of the line. The opening of the tank feels no pressure although the mode assumes a closed bottom: +Aφ_tp_t. The pump inlet carries p_L (with the
   friction of the line in it): −Aφ_pp_L.

  M(q̈ + 2ζωq̇ + ω²q) = φ_eF + (Γ/ρ)ẇ_t + A(φ_tp_t − φ_pp_L).                 (8.4)

**These signs are tested, not trusted.** Without thrust, friction and structural damping, and with the pump passing nothing, the system is a structure, a liquid
column and a spring. It has the energy ½Mq̇² − Γq̇V̇ + ½∫ρAu² + ½Mω²q² + ½C_bp_s²/ρ, and Lagrange's equations of that energy are (8.1) to (8.4). So all roots must be imaginary, for any
φ_t, φ_p and Γ. One wrong sign or one missing term destroys this.

### 8.3 The characteristic polynomial

Laplace transform with s. Let D_a = 1 + R_aC_as + I_aC_as², D_b = 1 − M_bs, N_e = (R_e + I_ds)(1 + τs) + κ. From (8.2) and (8.3) everything at the pump is a polynomial times one
unknown σ:

  p_s = N_eD_bD_a σ,  w_p = (1+m)(1+τs)D_bD_a σ,  F = Θκ(1+m)D_bD_a σ,
  w_b = [(1+m)(1+τs) + C_bsN_e]D_a σ,  w_in = w_b + C_asN_eD_b σ,  p_L = p_s + R_lw_in.            (8.5)

At the bottom of the line w° = w_in − ρAφ_psq. The line is cut into N equal sections. In each, half the inertance lies on either side of the compliance. Going up, with I′ = I/(2N), C′ = C_L/N:

  p ← p + I′sw°,  w° ← w° + C′sp,  p ← p + I′sw°.                      (8.6)

N = 0 stands for a column that is not compressible: p ← p + Isw°, and nothing else.
All stay linear in (σ, q) with polynomial coefficients. The section matrix has the eigenvalues e^{±iθ} with cos θ = 1 − ω²IC_L/(2N²), so N sections lower the frequencies of the line by the
fraction (ωL/𝒶)²/(24N²), which decides N. The exact line, p₀ = cosh g p_L + Z sinh g w°_L with g = sL/𝒶, is the limit and is used as a test.

Two equations remain: p at the top equals Γs²q, and (8.4). With p₀ = P_σσ + P_qq, w°₀ = W_σσ + W_qq:

  a₁₁ = P_σ,        a₁₂ = P_q − Γs²,
  a₂₁ = −F_σ − (Γ/ρ)sW_σ + Aφ_pp_{L,σ},
  a₂₂ = M(s² + 2ζωs + ω²) − (Γ/ρ)s(W_q + ρAφ_ts) − Aφ_tΓs²,             (8.7)
  **Δ(s) = a₁₁a₂₂ − a₁₂a₂₁**,

with F_σ standing for φ_eΘκ(1+m)D_bD_a.

**The determinant must not be computed as it stands.** Its products reach powers of s that cancel exactly, and in floating point they leave coefficients of size ε there, which
add roots far out, some of them on the right. This happened. The cancellation is done on paper instead. Let the line from its lower end (p_L, w°_L) to the tank be

  p₀ = 𝒜p_L + ℬw°_L,  w°₀ = 𝒞p_L + 𝒟w°_L,  𝒜𝒟 − ℬ𝒞 = 1,

(the determinant of every step of (8.6) is one) with polynomials in s that have only positive coefficients. Write E = p_{L,σ}, V = w_{in,σ}, P = P_σ = 𝒜E + ℬV, W = W_σ = 𝒞E + 𝒟V. The motion of the pump
enters by w°_L = −ρAφ_ps q, so P_q = −ρAφ_ps ℬ, W_q = −ρAφ_ps 𝒟, and P_σW_q − P_qW_σ = −ρAφ_ps E. With this (8.7) becomes

  **Δ = M(s² + 2ζωs + ω²)P + 2Γs²(Aφ_pE − Aφ_tP) − (Γ²/ρ)s³W + ρA²φ_p²s ℬE − (Γs² + ρAφ_ps ℬ)F_σ.**      (8.8)

The five terms are: structure, pressure on the two ends of the line, outflow, inertia of the liquid that the pump pushes, thrust. The last bracket is −a₁₂.

The roots of P alone are those of the feed system in a vehicle that does not move. Its degree is 2N + 2, plus one if I_d ≠ 0, plus one if τ ≠ 0, plus two with an accumulator whose
neck has inertance. M_b adds no state. Δ has two more. Leading coefficients that are exactly zero are dropped.

**The modal mass has a lower bound.** The kinetic energy of §8.2, ½Mq̇² − Γq̇V̇ + …, is positive only if M > Γ²/(ρI′) + 2Aφ_tΓ, where I′ = I/(2N), or I for N = 0, is the inertance up to the first compliance. This is the
leading coefficient of Δ. A finer line lowers I′ without limit, because the model gives the flow *inside* the tank no inertia. The constructor refuses such a case.

### 8.4 What is asked of it

**Stable or not.** The number of roots of a polynomial f of degree n in the right half plane follows from the turn of its value along the imaginary axis. As Ω runs from 0 to ∞, a factor (s − s_k)
with Re s_k < 0 contributes, together with its conjugate, a quarter turn per root, and one with Re s_k > 0 minus a quarter turn. So

  N₊ = (n − (2/π) Δarg)/2.                                        (8.9)

The half axis is cut at Ω = 1, in units of ω. With the reversed polynomial f̃(z) = zⁿf(1/z) the part from 1 to ∞ turns by as much as f̃ does from 0 to 1. On [0, 1] the code goes in steps h from
Taylor's coefficients t_k of f at iΩ (repeated synthetic division): h = ½ min_k (|f|/(2|t_k|))^{1/k}, not beyond the end. Then Σ_{k≥1}|t_k|h^k ≤ |f|/2, so f turns by less than 30° in a step, and the turn, taken with atan2 from f(end)·f(start)*, is not ambiguous.
If |f| is anywhere below 4(n + 1)ε Σ|c_k|Ω^k, its own round-off, a root lies on the axis as far as the arithmetic can tell, and the answer is "none", not a guess.

The classical Routh array gives the same number with less work and was tried first. Its counts were right in the cases tried, but a running bound of its round-off grew to 10⁻⁷ of the pivots at degree 14 in double precision and exceeded them at degree 30, so near the boundary, in single precision or for many pieces it cannot vouch for its answer. The turn needs only the values of f.

**Closed-loop damping.** The root that belongs to the structure is followed from s = ω(−ζ + i√(1 − ζ²)) while everything in (8.8) but its first term is multiplied by a number that grows from 0 to 1. Newton's
method solves for real and imaginary part at each of 64 steps, from the last root. The Jacobian of an analytic function is [Re Δ′, −Im Δ′; Im Δ′, Re Δ′]. ζ_c = −Re s/|s|.

When a frequency of the line crosses that of the structure on the way, the two share their motion and either root may be found.

**Stability boundary.** ζ enters Δ linearly: Δ = Δ₀ + ζΔ₁, Δ₁ = 2ωMs P. On the boundary s = iΩ, so −Δ₀(iΩ)/Δ₁(iΩ) must be real, and then it *is* the damping at which the loop is neutral. The code
looks for sign changes of Im(−Δ₀Δ₁*) from ω/10 to 1000ω on 8000 equal steps of ln Ω and closes in on each with Brent's method. (The product has no poles, the quotient would have.) The largest value is **ζ_N, the structural damping that the vehicle must have.** For ζ → ∞ the structure stands still and only the
roots of P are left, so with a stable feed system every ζ > ζ_N is stable. This is checked: the roots of Δ are counted at ζ_N + max(10⁻³|ζ_N|, 10⁴ε), and if any is on the right, a resonance was too narrow or too far away for the search, and the result is an error. (Without the second bound the check failed on round-off for ζ_N below 10⁻¹¹, also for a mode that does not touch the feed system, and in single precision already below a few percent.) ζ_N < 0 means that the engines damp the mode.

Below ζ_N the loop need not be unstable everywhere: Im(−Δ₀Δ₁*) can vanish at several frequencies, and between two of the values of ζ found there the loop may be stable again. In 40 random loops this happened only with the thrust gain raised 200 and 1800 times: such a loop was stable at ζ = 0.04, unstable in a range above it, and stable for good from ζ_N = 2.8. A negative margin (SP-8055 Eq. 2) is then no proof of instability; `unstable_root_count` decides.

The upper end of the search is high because the structure can take the stability from a high mode of the line: one of 40 random loops had its boundary at 30ω.

The thrust gain Θ is also linear in Δ. The same search gives the factor on Θ up to which the loop is stable. It is an answer only for a loop that is stable without thrust: with an unstable feed system it is an error, because crossings exist there too but none of them has a stable side, and it is zero if structure and liquid are unstable without thrust. The roots are counted at (1 − 10⁻³) times the factor, so that a missed crossing is an error here as well.

**An unstable feed system** is an error, because no structural damping helps. For a column without compressibility P ∝ (Is + R_l)(C_bs + 1/R) + 1 − M_bs with R = (R_e + κ)/(1+m), which is unstable, *cavitation surge*, when

  M_b > I/R + R_lC_b.                                             (8.10)

**A warning about M_b and a finely divided line.** To a wave of frequency Ω the inlet has the resistance R_l + (1/R − Ω²M_bC_b)/(1/R² + Ω²C_b²). It is negative for high Ω as soon as M_b > R_lC_b, long before (8.10). So with a
quasi-steady M_b the high modes of the line are unstable, and the more pieces, the more of them: the test case with M_b = 0.2 ms has none for N = 3 and nine pairs of them for N = 12. Real cavities do not follow so fast (Brennen, pp. 1–2, gives the
transfer matrix as a function of frequency), so these are roots of a model outside its range. N should be the smallest that gives the line modes near ω, or M_b should be zero.

**Margin.** SP-8055 Eq. 2: 20 log₁₀(ζ/ζ_N) decibels, 6 of which were required of past vehicles. For weak coupling ζ_c ≈ ζ − ζ_N (Eq. 3).

### 8.5 Checks in closed form

Take φ = 1 everywhere, a rigid tank, a lumped line, m = τ = I_d = 0, no accumulator, and the mode at the frequency of the line, Ω² = 1/(IC_b). With R = R_e + κ the pump inlet obeys p_t′ = p_s(1 + IC_bs² + Is/R)
where p_t′ = (Γ + ρL)q̈ is the pressure of the whole column h_t = h + L. At coincidence the first two terms cancel and

  w_p = p_s/R = p_t′/(sI) = ρh_t(sq)/I.                             (8.11)

The flow per velocity does not depend on the resistance, and neither does the phase: the thrust follows the *velocity*, which is negative damping. The outflow term and the pressures on the two ends of the line add h_tsw_in to the force and terms in phase with
the acceleration. In h_tsw_in = h_tsw_p(1 + RC_bs) the second part is in phase with w_p: s² = −Ω² = −1/(IC_b) makes it −(h_tR/I)w_p. With F = Θκw_p the force per velocity is

  F/q̇ = B(1 − D),  B = ρh_tΘκ/I,  D = (h_t/L)·AR/(Θκ),  **2ζ_NωM = B(1 − D)**.                          (8.12)

That is SP-8055 Eq. A-3 with A-1 and A-2 put in. It is printed as an approximation, and it is one here: a test compares it with (8.8) for a heavy structure, where the coupling is weak. D says something about engines. With R ≈ 2p_c/ṁ and A = ṁ/(ρv) it is
of order 2p_c/(ρv c_eff), c_eff the exhaust velocity. This is an estimate, with v = 6 m/s assumed: about 0.5 at 5.5 MPa with a storable oxidizer, about 2.7 at 30 MPa with oxygen. So high chamber pressure works against pogo.

**The accumulator.** It lowers the first frequency of the line to 1/√(I(C_a + C_b)) and adds a second at 1/√(I_a C_aC_b/(C_a + C_b)) (SP-8055 Eq. 1). Below the first frequency the pump follows the tank pressure in phase with
the acceleration, above it the inlet is held by the accumulator. Either way the thrust is out of phase with the velocity and ζ_N falls. Near coincidence with either frequency it is large: an
accumulator that is too small can bring a line that was above the mode down onto it.

## 9. Tests that follow from the mathematics

1. **Tank.** Volume against a numerical integral of A_s; A_s against dV/dz; wall area against a numerical integral; V → z → V to round-off for all six regions and next to empty and full; a pair of tanks that share a bulkhead fills the outer envelope exactly.
2. **Gas.** (∂u/∂ρ)_T = (p − Tp_T)/ρ² for both gases; helium against CoolProp; an ullage denser than saturated vapor is refused.
3. **Ullage.** Mass and energy (3.12) conserved with all flows and heat transfers on, at fourth order in the step; adiabatic blowdown p(V − mβ)^γ = const; isothermal blowdown for a wall with large heat capacity; collapse factor 1 for an adiabatic covolume gas; collapse factor between 1 and the saturation rule for a cold wall; (3.8) returns the wanted ṗ.
4. **Bottle.** Isentropic for G = 0, isothermal for G → ∞, end pressure of (4.2) with n = γ and n = 1; Sutton's Example 6-2 (isothermal).
5. **Line.** f → 64/Re; Colebrook; rough limit; loss odd in the flow; inlet pressure affine in a and z; required ullage pressure inverts it; Humble's tank pressures.
6. **Waves.** Steady flow stays steady with friction; Joukowsky; period 4L/𝒶; the linear closure; (7.6) in both limits and against the exact line; frequencies against the characteristics.
7. **Pogo.** Lossless system: roots on the imaginary axis for random φ and Γ; roots against a time integration of (8.1) to (8.4) written out separately; root count, ζ_N and critical thrust against an eigenvalue solver outside the repository; the count changes at ζ_N; (8.12); SP-8055 Eq. 1; cavitation surge at (8.10); the accumulator moves ζ_N down; ladder against exact line at second order; degree of the polynomials.

## 10. Interface

All quantities SI. Generic over the real type. Constructors and functions that can fail return the error of §10.1. C++ throws it: every kind is an exception `FeedSystemError<Field>::Kind`, and an error of the propellant module passes through as it is. A constructor stores its arguments; each has a getter of the same name. "Positive" means > 0 and finite, "not negative" ≥ 0 and finite; NaN fails both.

### 10.1 Errors, `FeedSystemError`

InvalidArgument{name, value}; DomesDoNotFit{barrel_length, needed_length}; Propellant(PropellantError), an error of the propellant module passed on unchanged; VaporCondenses{temperature, density}; NoVapor; NoUllage; TankEmpty; StoredGasExhausted{pressure}; ColumnSeparation{point, pressure}; FeedSystemUnstable; DidNotConverge.

### 10.2 `TankShape` (§2)

- `new(radius, lower_dome_height, barrel_length, upper_dome_height)`: radius positive, barrel ≥ 0, domes finite and signed; DomesDoNotFit if the inward ones need more than the barrel; a capacity of zero is an error.
- `with_capacity(capacity, radius, lower_dome_height, upper_dome_height)`: solves the capacity for the barrel length.
- `cross_section, barrel_base, barrel_top, height, capacity`: `barrel_base` = max(b_l, 0), `barrel_top` = base + L_b, `height` = top + max(b_u, 0). Levels count from the lowest point.
- `volume_below(level)`, `level_at_volume(volume)`: clamped to the tank; (2.1) to (2.3), the upper dome through the gas above it.
- `level_under_gas(gas_volume)`: height minus the level that the gas would have in the tank turned upside down. It keeps its digits in a nearly full tank.
- `free_surface_area(level)`; `wall_area()`; `wetted_wall_area(level)`.

### 10.3 Gases (§3.1)

`GasState`{temperature, density, pressure, specific_internal_energy, specific_enthalpy, isochoric_heat_capacity, thermal_pressure_coefficient = p_T/ρ, pressure_density_derivative = p_ρ}.

`UllageGas`: `state_at_density(temperature, density)`, `state_at_pressure(temperature, pressure)`, `state_at_enthalpy(specific_enthalpy, pressure)`. `PropellantVapor` adds `saturation(vapor_pressure)`, the propellant module's `Saturation`.

- `CovolumeGas::new(gas_constant, isochoric_heat_capacity, covolume)`, `helium()`, `heat_capacity_ratio()`. Density from 0 to below 1/β, zero included, where p_T/ρ = R_g. `helium()`: R_g = 8.31446261815324/4.002602·10⁻³, c_v = 1.5R_g, β = 11.865·10⁻⁶/4.002602·10⁻³.
- The reference fluid of the propellant module; in C++ wrapped as `FluidVapor(fluid)`, which holds a reference. `state_at_density`: evaluate p(T, ρ); if positive ask the fluid for the state at (T, p) and take it if it is not liquid and its density agrees within 10⁻⁶; else take saturated vapor if ρ ≤ ρ_sat(T)(1 + 10⁻⁶); else VaporCondenses. Density must be positive. A liquid result of the other two is VaporCondenses; two phases are the propellant's error.
- `NoVapor`: every call is the error NoVapor.

### 10.4 `PressurizedTank` (§3.2, 3.3)

- `UllageHeatTransfer::new(gas_to_wall, gas_to_surface, surface_to_liquid, wall_heat_capacity)`: α_w, α_g, α_l not negative, c_w″ positive. `none()`: zeros and one.
- `StoredLiquid::new(temperature, density, specific_enthalpy)`; `of(propellant, temperature, pressure)` requires the liquid phase.
- `PressurizedTank::new(shape, liquid, heat_transfer, pressurant, vapor)`; the two gases by reference.
- `TankState`{gas_temperature, pressurant_mass, vapor_mass, liquid_mass, wall_excess_energy, liquid_excess_energy}.
- `initial_state(liquid_mass, gas_temperature, pressure, vapor_pressure)`: 0 ≤ vapor_pressure ≤ pressure; the foreign gas gets the rest; masses are densities times ullage volume; excesses zero.
- `condition(state)` → `TankCondition`{ullage_volume, liquid_level, free_surface_area, dry_wall_area, pressure, vapor_pressure, wall_temperature, pressurant, vapor}: liquid mass < 0 is TankEmpty; V ≤ 0 is NoUllage; a gas of mass zero is absent; both absent is NoUllage. The level comes from `level_under_gas` when the ullage is less than half of the tank, else from `level_at_volume`. T_w = T_l if no dry wall is left.
- `exchange(state, condition)` → `UllageExchange`{surface_temperature, heat_to_wall, heat_to_surface, heat_to_liquid, condensation, surface_vapor_enthalpy, surface_liquid_enthalpy}. Without vapor, or with α_g = α_l = 0: T_s = T_l, q_g = q_l = α_gA_s(T − T_l), ṁ_c = 0, enthalpies zero. Otherwise (3.9) to (3.10b): c̄ is c_p of saturated vapor if |T − T_s| < 10⁻³T_s. B from its series 1 + φ/2 + φ²/12 − φ⁴/720 for |φ| < 0.01. With W = q_l/(α_gA_s), λ = Λ/c̄, ΔT = T − T_s and b(r) = r/(λ + ΔT) for r > 0, else r/λ, the root lies between b(W) and b(W − ΔT); both ends are moved out by 10⁻⁶(1 + |upper|). Brent to ε, 200 calls.
- `rates(state, condition, exchange, flows)` → `TankRates`{state, pressure_rate}, with `TankFlows`{liquid_outflow, vent_outflow, pressurant: {species, mass_flow, specific_enthalpy}}: (3.3) to (3.7), (3.11), (3.13). A gas that is absent but flows in takes part with its state at zero density. `species` is Foreign or PropellantVapor.
- `pressurant_flow_for(state, condition, exchange, flows, pressure_rate)`: (3.8). The mass flow in `flows` is ignored.
- `energy(state, condition)`: the bracket of (3.12).

### 10.5 Bottle and expulsion (§4, 6)

- `GasBottle::new(volume, heat_conductance, surroundings_temperature)`; `filled(gas, temperature, pressure)` → `BottleState`{mass, temperature}; `gas_state(gas, state)`; `rates(state, gas_state, outflow)`: (4.1).
- `stored_gas_volume(initial_pressure, end_pressure, tank_pressure, displaced_volume, exponent)`: (4.2). Needs p₀ > p_g ≥ p and exponent ≥ 1.
- `Regulator::new(set_pressure, time_constant, pressure_drop)`.
- `PressurantSupply`: None, Autogenous{specific_enthalpy, regulator}, Stored{bottle, regulator}.
- `Expulsion::new(tank, supply)`; `start(tank_state, bottle_state or none)`: the bottle is required for Stored and forbidden otherwise. `ExpulsionState`{tank, bottle, pressurant_supplied, ideal_pressurant}, `collapse_factor()`.
- `rates(state, liquid_outflow, vent_outflow)`: condition, exchange, inflow for (p_s − p)/τ_r, StoredGasExhausted if gas flows and the bottle is below p + drop, then (3.15)'s two integrands.
- `step(state, liquid_outflow, vent_outflow, time_step)`: classical RK4; time_step positive, at most 2τ_r with a regulator, outflows not negative. The first error of any stage is the error of the step.
- `drain(start, liquid_outflow, duration, steps)` → {end, lowest_pressure, highest_pressure}, the pressures at the ends of the steps, start included.

### 10.6 `FeedLine` (§5)

- `darcy_friction_factor(reynolds_number, relative_roughness)`: Re positive.
- `LineLiquid::new(density, viscosity, vapor_pressure)`; `of(propellant, temperature, pressure)`, liquid required, p_v at the temperature.
- `FeedLine::new(diameter, length, roughness, loss_coefficient, drop)`: roughness below the diameter, |drop| ≤ length. `area`, `inertance`, `pressure_loss(liquid, mass_flow)`.
- `LineFlow`{liquid_level, axial_acceleration, mass_flow, mass_flow_rate}: level above the tank outlet, not negative.
- `pump_inlet(liquid, ullage_pressure, flow)` → {total_pressure, static_pressure, velocity, net_positive_suction_head}; `required_ullage_pressure(liquid, inlet_total_pressure, flow)`.

### 10.7 Line dynamics (§7)

- `PipeWall::new(thickness, elastic_modulus, restraint)`, restraint ExpansionJoints or Anchored{poisson_ratio in [0, 0.5]}; `wave_speed(sound_speed, density, diameter)`: (7.1).
- `LiquidLine::new(length, area, density, wave_speed)`: `inertance`, `compliance`, `impedance`, `travel_time`, `sudden_closure_pressure_rise(mass_flow_reduction)`, `linear_closure_pressure_rise(mass_flow_reduction, closing_time)`, `natural_frequency(mode, end_compliance)`: (7.6), mode from 1, C_e = 0 closed.
- `LineOutlet`: MassFlow(value) or Orifice{effective_area, back_pressure}.
- `LineTransient::steady(pipe, liquid, wave_speed, segments, inlet_pressure, axial_acceleration, mass_flow)`; `time_step()`; `step(inlet_pressure, axial_acceleration, outlet)`; `pressure()`, `mass_flow()` at the N + 1 points from the tank. A pressure below the vapor pressure, or NaN, is ColumnSeparation with the index of the point, and the state stays what it was.

### 10.8 Pogo (§8)

- `Polynomial`: ascending coefficients, exact leading zeros dropped; `plus, minus, times, scaled, derivative, evaluate((re, im)), magnitude(distance)` = Σ|c_k|d^k, `right_half_plane_roots()` → count or none: (8.9). None also for a zero constant term, for the zero polynomial, and if the count is further than 0.01 from an integer.
- `StructuralMode`{angular_frequency, damping_ratio, modal_mass, tank_outlet_displacement, pump_displacement, thrust_displacement, tank_pressure_gain}; `OscillatingLine`{line, resistance, segments}; `CavitationDynamics`{compliance, mass_flow_gain_factor}; `Accumulator`{compliance, inertance, resistance}, `of_gas(gas_volume, gas_pressure, exponent, liquid_density, inertance, resistance)`; `EngineResponse`{pump_gain = 1 + m, resistance, discharge_inertance, chamber_pressure_per_flow, chamber_time_constant, thrust_per_chamber_pressure}. Plain records, checked by the loop.
- `PogoLoop::new(mode, line, inlet, accumulator or none, engine)`: ω, M, R_e and an accumulator's compliance positive, the rest not negative, φ's and Γ finite; the bound on M of §8.3 else InvalidArgument "modal mass". All polynomials are in s/ω.
- `feed_polynomial()` = P, `characteristic_polynomial()` = Δ, `unstable_root_count()`.
- `structural_root()` → {growth_rate, angular_frequency}, `damping_ratio()`: 64 steps, up to 50 Newton steps each, scales |s| and Σ|c_k||s|^k; ζ must be below one.
- `neutral_damping()` → {damping_ratio, angular_frequency}; `damping_gain_margin()` in dB, infinite for ζ_N ≤ 0; `critical_thrust_factor()` → factor or none, FeedSystemUnstable like `neutral_damping()`.

## 11. Limits and measured numbers

Each number is from a test or a calculation named here.

| What | Measured |
|---|---|
| Autogenous oxygen at 5 bar and 300 K, 79 m³ expelled in 100 s, tank of 2 m radius. No heat transfer: collapse factor | 0.9988: the ideal mass (3.14) is right to 0.13 percent for the real gas |
| The same with α_w = 5 and 20 W/(m² K) and a wall that hardly warms | 1.029 and 1.113, saturation rule 3.06 |
| α_w = 20, α_g = 5, α_l = 2000 W/(m² K), against a second calculation (CoolProp 8.1.0, SciPy) in density and volume | 1.3537 both, all seven quantities within 2·10⁻⁶ |
| Churchill against Colebrook, Re 4000 to 10⁸, ε/D 0 to 0.05 | −0.64 to +3.05 percent |
| C++ against Rust, seven golden tables | 4·10⁻¹⁵ relative or better, pogo 7·10⁻¹² |
| Pogo roots, ζ_N, critical thrust against NumPy's eigenvalues of the state equations | 10⁻⁹ or better, also for ζ_N and the root count of 40 random loops with 1 to 5 pieces |

The heat transfer coefficients, the loss coefficients, C_b, M_b, the pump's gain, the resistances and the structural mode are **inputs without defaults**. No source at hand gives them for a vehicle like Starship; the values in the tests are invented to exercise the equations and are no estimates of any vehicle.

Regions that are refused, not approximated: supersaturated vapor in an ullage (fast blowdown of a nearly saturated autogenous tank can get there, and fog would form); a line that boils; an empty tank or bottle.

Left out: stratification of ullage and liquid, gas dissolved in the liquid, geysering and chilldown of the line, vapor ingestion at the outlet, slosh, and the energy of the falling liquid.

## 12. Sources

Accessed 2026-12-25 unless a book.

- G. P. Sutton and O. Biblarz, *Rocket Propulsion Elements*, 9th ed., ch. 6, 9, 10.
- R. W. Humble, G. N. Henry and W. J. Larson, *Space Propulsion Analysis and Design*, ch. 3 and 5.
- *Prevention of Coupled Structure-Propulsion Instability (Pogo)*, NASA SP-8055, 1970. https://ntrs.nasa.gov/api/citations/19710016604/downloads/19710016604.pdf
- L. de Quay and B. K. Hodge, *A History of Collapse Factor Modeling and Empirical Data for Cryogenic Propellant Tanks*, 2010. https://ntrs.nasa.gov/api/citations/20100026018/downloads/20100026018.pdf
- C. E. Brennen, *A review of the dynamics of cavitating pumps*, 2012. https://authors.library.caltech.edu/records/qpt20-2xw69/files/1755-1315_15_1_012001.pdf
- *Darcy friction factor formulae*, for the constants of Churchill and Colebrook. https://en.wikipedia.org/wiki/Darcy_friction_factor_formulae
- CoolProp 8.1.0, helium, oxygen and methane, run on this machine.
