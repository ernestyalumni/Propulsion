# Engine transients: start, throttling and shutdown, from first principles

**Serves:** the path of a pump-fed engine between its steady states: how it
starts, how fast its chamber pressure follows a valve, what it delivers after
cut-off, and which limits it meets on the way. The time constant of §11 is what
`FlightEngine.throttle_time_constant` stands for.
**Builds on:** `EngineCycles.md` (the balance that is the steady state, §§5, 6,
8), `Turbopumps.md` (pump characteristic §5, turbine §§7, 8, shaft §§9, 10),
`PropellantFeedSystem.md` (inertance, compliance, waves, §§5, 7),
`ChemicalEquilibrium.md`, `ThrustChamberAndInjector.md` (§5.3, stiffness),
`CombustionStability.md` (§7, chug), `NumericalFoundations.md` (LU).
**Modules:** Rust `Cosmos/Rust/cosmos_propulsion/src/liquid_engine/engine_dynamics/`,
C++ `Cosmos/Source/Propulsion/LiquidRocketEngine/EngineDynamics/`, golden vectors
`Cosmos/Rust/golden/engine_dynamics_*.tsv`.

§16 is the interface: names, argument order, units, rules of iteration and the
order of the states, so that a twin can be written from this note alone. Pages
are printed folios. Sutton = 9e. Humble = *Space Propulsion Analysis and Design*.

## 0. What the sources give, and where they disagree

| Source | What is used here |
|---|---|
| **Sutton** §11.4 (pp. 412–423), Table 11-4, Fig. 11-3 | The steps of a start and a stop; the four ways to start a turbopump (start cartridge, tank head, auxiliary feed, spinner with stored gas); the sequence of the RS-25 with its times; that a start takes 1 to 5 s; that the cut-off impulse depends on the valves and where they sit. No equation. |
| **Sutton** §8.6 (p. 322) | The eight delays of a thrust chamber start, among them the filling of the passages between valve seat and injector face. §8.1: a small manifold volume gives a fast start and little dribble after cut-off. |
| **Sutton** §6.9 (p. 233) | Water hammer when a valve closes and when liquid enters an empty pipe. No equation. |
| **Sutton** §11.5, Eqs. 11-6 to 11-9 | The pressure balance of a feed branch and Δp ∝ ṁ²/ρ for every hydraulic part: the resistances of §3. |
| **Humble** ch. 5 | Nothing on transients. Eqs. 5.18 to 5.21 (pp. 209): the pressure drops that the cycle already uses; 5.21, a throttled injector should drop 30 % and not 20 %; p. 267: a pump for a throttled engine needs a head that falls with flow down to low flows. |
| **Huzel and Huang** ch. 7, 10 | The book is not on this machine. The roadmap records that §10.2 holds the dynamic model of an engine system with start and shutdown transients, and ch. 7 the control laws and valves. Nothing of it is used; nothing here is checked against it. |

So the books describe transients and give no model. The equations below are
derived from the conservation laws; the books supply what is modeled and in
which order things happen.

Where they differ or leave open:

1. **How long a start takes.** Sutton: 3 to 15 ms for a small pressure-fed
   thruster, 1 to 5 s for a large pump-fed engine, 4.4 s for the RS-25, most of
   it deliberate holds. The model has no holds unless the valve schedule has
   them, so its start is as fast as the hardware and the schedule allow.
2. **Injector drop of a throttled engine.** Humble raises it to 30 %; the
   reason is in `ThrustChamberAndInjector.md` §5.3: a liquid injector loses its
   stiffness in proportion to the flow. §12 computes the stiffness along a
   throttle path instead of taking a rule.
3. **"Pump efficiency"** is the overall one in the cycle (`EngineCycles.md` §0),
   so the balance holds without bearing drag. A drag torque here moves the
   steady state below the balance; the first test uses none.

## 1. The system, its parts and its symbols

An engine is a set of **volumes** joined by **paths**.

- A *gas volume* (preburner, gas generator, hot-gas manifold, exhaust duct,
  thrust chamber) holds gas with one pressure, one temperature and one
  composition. State: masses and energy.
- A *dome* is the liquid volume between a valve seat and the holes of an
  injector. State: its mass.
- A *liquid line* joins a pump to a dome through a valve. State: its mass flow.
- A *shaft* carries one turbine and one or more pumps. State: its speed.
- Gas passes from volume to volume through a *turbine* or an *injector*
  (orifice), leaves through a *nozzle*, and may be supplied from a *bottle*.

| Symbol | Meaning | Unit |
|---|---|---|
| ω, J, τ | shaft speed, moment of inertia, torque | rad/s, kg m², N m |
| ṁ, Q | mass flow, volume flow | kg/s, m³/s |
| I = ∫dl/A | inertance of a liquid line | 1/m |
| K | resistance of a path, Δp = K ṁ|ṁ|/ρ | 1/m⁴ |
| C | compliance of a dome, dm = C dp | kg/Pa |
| θ, φ | valve position, its opening (effective area over that fully open) | – |
| V, m, E | volume, mass and energy of a gas volume | m³, kg, J |
| m_o, m_f, m_i | mass that came from the oxidizer, from the fuel, inert gas | kg |
| X = m_o/(m_o + m_f) | oxidizer fraction of the reacting gas | – |
| H, h | enthalpy with heats of formation, J/kg: of a stream, of a volume's gas | J/kg |
| 𝓡 = p/(ρT) | gas constant of a gas, compressibility included | J/(kg K) |
| c_p, c_w | heat capacity for T(H); heat capacity for expansions (§4.2) | J/(kg K) |
| f | static pressure at an injector face over the pressure of the volume | – |
| ρ̄ | mean density of a propellant in its pump (`EngineCycles.md` §3) | kg/m³ |

SI units, absolute pressures. A subscript d marks the value at the design point:
the balanced state of `cycle` that the hardware is frozen from.

## 2. When lumping is allowed

Each lumped element replaces a field by one number. Three conditions, each with
its error.

**L1, a liquid line is short.** A frictionless line of length L, area A, wave
speed 𝒶 and impedance Z = 𝒶/A (`PropellantFeedSystem.md` §7) between a pressure
node and a flow ṁ̂e^{iωt} has the pressure difference p̂ = iZ tan(ωL/𝒶) ṁ̂. The
lumped line has p̂ = iωI ṁ̂ = iZ (ωL/𝒶) ṁ̂. Since tan x = x(1 + x²/3 + …),

```
relative error of the inertance = (ωL/𝒶)²/3.                           (2.1)
```

At ωL/𝒶 = 0.3 it is 3 %. With 𝒶 ≈ 900 m/s and L = 1 m that is 43 Hz: start,
throttling and shutdown are below it, chug at some hundred hertz is not. The
time scale of interest must exceed 2π/0.3 ≈ 21 wave travel times L/𝒶.

**L2, a gas volume has one pressure.** The same estimate with the speed of
sound of the gas and the length of the volume. A preburner of 0.3 m with
c ≈ 600 m/s is uniform within 3 % below 95 Hz.

**L3, a gas volume is stirred.** What leaves has the composition and enthalpy
of the whole. For a step in the inflow the outflow of a stirred volume answers
as 1 − e^{−t/θ}, θ = m/ṁ the residence time; plug flow would answer with a pure
delay θ. Their transfer functions, 1/(1 + θs) and e^{−θs}, agree to first order
in θs, so the choice does not matter for times long against θ, a few
milliseconds here. It does matter for the highest temperature a turbine sees
after a step: stirring rounds it off.

**L4, pumps, turbines, injectors and nozzles are quasi-steady:** their flow
passes in a time short against the time scale, so their steady laws hold at
every instant.

A model that keeps to L1 to L4 describes times from about 10 ms upward. Its
fastest modes (dome on line, some hundred hertz) are in the equations but are
not predictions; the integrator of §10 damps them.

## 3. Liquid: line, valve, dome, pump

### 3.1 Line and valve

Momentum of the liquid column of a line between the pump outlet (pressure
p_out) and the dome (pressure p_dome):

```
I dṁ/dt = p_out − p_dome − K_ℓ(φ) ṁ|ṁ|/ρ̄.                              (3.1)
```

This is Euler's equation integrated along the pipe (`PropellantFeedSystem.md`
Eq. 5.1) with Sutton's Δp ∝ ṁ²/ρ (Eq. 11-9) for the losses of pipe, jacket and
valve. The valve is an orifice whose area is the fraction φ of its open area, so
its loss goes as 1/φ². With s_v the share of the valve in the loss of the line
when it is open,

```
K_ℓ(φ) = K_ℓ,d [(1 − s_v) + s_v/φ²].                                   (3.2)
```

s_v is an input in (0, 1]: no source gives it. φ = θ (**assumption V1:** linear
trim). With φ ≤ 10⁻⁶ the line is shut: ṁ = 0 and stays 0. (10⁻⁶ and not 0,
because round-off can leave a schedule a little above its last value, and the
loss 1/φ² then overflows.)

**V2:** every line has a check valve. A line at rest whose pressure difference
points back stays at rest: dṁ/dt = 0 when ṁ ≤ 0 and (3.1) is not positive. Without
it spin gas would push liquid back through a pump that does not turn yet.

The **valve position** follows a command θ_c(t), piecewise linear in time and
held outside its table, at no more than the rate r:

```
θ(t + h) = θ(t) + clamp(θ_c(t + h) − θ(t), −r h, +r h).                (3.3)
```

Between the ends of a step θ is linear in time. This is exact when the command
does not change direction within the step.

### 3.2 Dome

Mass balance of the liquid between valve seat and injector face:

```
dm_D/dt = ṁ − ṁ_inj.                                                   (3.4)
```

*Not primed* (the dome is not yet full): the liquid collects, nothing is
injected, and the gas in the rest of the dome has the pressure behind the
holes: p_dome = p_back = f p of the volume. *Primed:* the dome is full of
liquid, and one more kilogram raises its pressure by 1/C, C = V_D/𝒶², 𝒶 the
speed of sound of the liquid (**assumption D1:** rigid dome wall, constant 𝒶):

```
p_dome = (m_D − ρ̄V_D)/C,     ṁ_inj = √(ρ̄ (p_dome − p_back)⁺/K_inj).      (3.5)
```

(x)⁺ = max(x, 0): gas does not enter a dome (**D2**). The root is replaced by a
parabola near zero, (4.8). The dome becomes primed
when m_D ≥ ρ̄V_D + C p_back, where (3.5) first exceeds the back pressure, and
stays primed. This is the **priming** of the model: a stated volume that must
be filled, at the flow the line delivers. It is Sutton's delay 2 of §8.6 and the
"prime" of the RS-25 sequence. Left out: the liquid boils on warm metal and
enters as vapor first (Sutton's remark on cryogenic starts); two-phase flow in
line and dome; the fuel-system oscillations of the RS-25 start; chilldown. A
dome that is filled stays filled when the valve shuts: it drains to
m_D = ρ̄V_D + C p_back and that is the **propellant left in the dome** (§12).

### 3.3 Pump and suction

The pump is that of `Turbopumps.md` §5 with the head curve of `cycle`'s fixed
hardware: with n = ω/ω_d and q = Q/Q_d,

```
p_out − p_in = ρ̄ w_s,d (a n² + b n q + c q²),   τ_P = τ_d (a_t n² + b_t n q + c_t q²),
τ_d = ṁ_d w_s,d/(η_p ω_d),                                             (3.6)
```

w_s,d the isentropic work of the balance. ρ̄ w_s,d is the pressure rise of the
balance exactly, because ρ̄ is defined so. At rest the pump is an orifice,
c q² with c < 0, and its torque c_t q² may drive the rotor.

Several lines leave one pump: Q = Σṁ_j/ρ̄. The suction line from the tank has an
inertance I_s and no loss (the tank pressure of the cycle is the pressure at the
pump inlet): p_in = p_tank − I_s Σ dṁ_j/dt. With R_j the right side of (3.1)
taken with p_in = p_tank (lines held by V2 or shut are left out of all sums; the
sums are repeated until no further line is held), (3.1) becomes I_j dṁ_j/dt = R_j − I_s S, S = Σ dṁ_j/dt.
Dividing by I_j and summing over the open lines,

```
S = (Σ R_j/I_j)/(1 + I_s Σ 1/I_j),   dṁ_j/dt = (R_j − I_s S)/I_j,   p_in = p_tank − I_s S.   (3.7)
```

**Cavitation is watched, not modeled.** With p_v the vapor pressure in the tank
and Σ_c the suction specific speed the inlet is capable of (an input),

```
margin = (p_in − p_v)/(ρ̄ g₀) − (ω√Q/Σ_c)^{4/3}/g₀                       (3.8)
```

(`Turbopumps.md` §3). A negative margin is recorded with its time; the head is
not reduced.

**Enthalpy of the delivered liquid.** The shaft power is τ_Pω = Q Δp + D, with
D ≥ 0 the dissipation (`Turbopumps.md` §5 proves the sign). Q Δp raises the
enthalpy of what passes by Δp/ρ̄ at once. D heats the liquid in the pump, a mass
M_P with the excess energy e per kilogram:

```
M_P de/dt = D − ṁ⁺ e,     H_out = H_tank + (p_out − p_in)/ρ̄ + e.         (3.9)
```

In a steady state e = D/ṁ and H_out = H_tank + τ_Pω/ṁ, the cycle's value. A
pump at rest that is forced through has Δp < 0 and D = −QΔp, so H_out = H_tank:
a throttle keeps the enthalpy. M_P is an input; it removes the division by a
flow that may be zero, and it is the thermal lag of the pump. Lines, valves and
injectors are throttles too: H is the same from pump to injector face.
**Assumption P1:** the kinetic energy of the liquid columns, ½Iṁ²/ρ̄ (some
kilojoules), is not in the energy ledger.

## 4. Gas

### 4.1 A stirred volume

Mass of each kind and energy of a rigid adiabatic volume:

```
dm_o/dt = Σ_in ṁ x_o − Σ_out ṁ m_o/m      (and the same for m_f, m_i),
dE/dt   = Σ_in ṁ H − Σ_out ṁ h − Q̇,       h = (E + pV)/m.               (4.1)
```

x_o is the share of oxidizer mass in what enters; Q̇ is heat to a cooled wall
(§6). No kinetic energy is stored (pressures and enthalpies are stagnation
values, as in the cycle). E contains the heats of formation, so burning is not a
source: it is in the equation of state (4.3). This is the first law for an open
system, and with it mass and energy can only be moved, not made.

### 4.2 The gas of a volume

The cycle computes burner gas by an equilibrium and a real-gas correction, about
a millisecond per state. A transient needs some 10⁵ states. So each volume
carries a **table** of what the cycle's gas model gives along one line, and is
exact on that line at the design point.

*The line.* The gas that reacts in a volume is a mixture of two streams, here
called its feeds: the two propellants for a burner, the two turbine exhausts for
the chamber of a full-flow engine. At the design point feed a has (X_a, H_a) and
feed b (X_b, H_b). Mixing conserves enthalpy, so a mixture with oxidizer
fraction X has

```
H_ref(X) = H_a + (H_b − H_a)(X − X_a)/(X_b − X_a) − q,                 (4.2)
```

q the design heat loss per kilogram to the wall (zero but for a cooled chamber).
At each node X_k the cycle's model gives the state of the gas with enthalpy
H_ref(X_k) at the design pressure: temperature T_ad, gas constant 𝓡 = p/(ρT),
heat capacity c_p, and the heat capacity for expansions c_w.

*Equation of state.* Between nodes the five numbers are linear in X. Then

```
h(T, X) = H_ref(X) + c_p(X)(T − T_ad(X)),     p = ρ 𝓡(X) T.              (4.3)
```

**Assumptions G1:** properties are those at the design pressure. **G2:** the
gas is at the cycle's equilibrium for its X at every instant (a burner's gas is
frozen behind it, as in the cycle). **G3:** h is linear in T about the line.
At the design point the state is on the line at a node, so (4.3) returns the
cycle's temperature, density and enthalpy exactly. Off the line the error is
that of c_p being constant; at low pressure it is that of G1: the gas is then
ideal, and the table's 𝓡 is the compressibility factor of the design point too
large, 1.1 to 1.3 (§14).

*Inert gas* (purge and spin gas) is a perfect gas with constants 𝓡_i and γ_i,
c_p,i = γ_i𝓡_i/(γ_i − 1), and enthalpy c_p,i(T − T₀), T₀ = 298.15 K, the datum
of the heats of formation. It mixes ideally with the reacting gas.

*Temperature and pressure from the state.* With m_r = m_o + m_f,

```
p V = (m_r 𝓡 + m_i 𝓡_i) T,
E = m_r [H_ref − c_p T_ad] + m_r (c_p − 𝓡) T + m_i (c_p,i − 𝓡_i) T − m_i c_p,i T₀
⇒ T = (E − m_r [H_ref − c_p T_ad] + m_i c_p,i T₀) / (m_r (c_p − 𝓡) + m_i (c_p,i − 𝓡_i)).   (4.4)
```

No iteration. The mixture has 𝓡_mix = (m_r𝓡 + m_i𝓡_i)/m, c_w,mix likewise, and
γ_w = c_w,mix/(c_w,mix − 𝓡_mix).

*The heat capacity for expansions.* A dense gas does not expand as a perfect gas
with its own c_p. For a gas with p vⁿ constant, dh = v dp integrates to

```
Δh_s = (n/(n − 1)) (p/ρ) [1 − π^{−(n−1)/n}],                            (4.5)
```

the drop of a perfect gas with gas constant 𝓡 = p/(ρT) and heat capacity ratio
n. At each node n̄ is the root of (4.5) = the cycle's isentropic drop over the
design pressure ratio π_d of the turbine (bisection on (1, 3): the left side
grows with n), and c_w = n̄𝓡/(n̄ − 1). For the oxygen-rich gas of §13 n̄ = 1.60
where c_p/(c_p − 𝓡) = 1.42: the two roles need two numbers. c_p is the cycle's
enthalpy difference over 1 K at constant pressure and frozen composition.

*Which tables.*

| Volume | Feeds a, b | Node state from |
|---|---|---|
| preburner, gas generator | oxidizer and fuel as they arrive at the design point | `cycle::turbine_gas::burn` at the design burner pressure |
| volume behind a turbine | the same | that gas after `expand` over π_d with the turbine's efficiency: H_ref is lower by the work; c_w = n_s𝓡/(n_s − 1) with the isentropic exponent there |
| chamber | its feeds (see above) | `thermochemistry::equilibrium` at H_ref and the design chamber pressure, gas only: c_p the equilibrium heat capacity, c_w from the equilibrium isentropic exponent |

*Nodes.* X_k = X_d + kΔX, k = 0, ±1, ±2, …, ΔX = min(X_d, 1 − X_d)/8, in each
direction while 0 < X_k < 1 and the gas model returns a state, at most 64 a
side. The design point is node 0. The chamber of a full-flow engine gets one more
node at each end of the range of its feeds' tables if that lies outside, with
H_ref of the exhaust gas there and not of (4.2): the continued line lies lower by
q and would end below the 200 K where the data of the gases begin. Measured in
the test, halfway between nodes: 0.32 K (oxygen-rich) and 1.04 K (fuel-rich).
T_ad(X) has a **corner at every node, the design point included**; see §11. Outside its nodes a table
continues its last piece linearly, so that derivatives exist; a state whose
reacting gas (more than 10⁻⁶ of the mass) lies outside is refused
(`GasOutsideModel`). The cycle's turbine gas exists from 300 K to 1600 K, so a
burner table ends there.

### 4.3 Paths

*Turbine* from volume a to volume b on a shaft: the turbine of `Turbopumps.md`
§8 with the gas (𝓡_mix, γ_w) of a, inlet (p_a, T_a), outlet pressure p_b and the
shaft speed. It gives the flow ṁ and the torque τ. The casing is adiabatic:

```
a loses ṁ and ṁ h_a;   b gains ṁ and ṁ h_a − τω;   the shaft gains τω.      (4.6)
```

No flow when p_b ≥ p_a. Frozen from the design point: the effective nozzle area
(the flow of the balance), the mean radius r_m = ν_d C₀,d/ω_d from a design
velocity ratio ν_d (input) and C₀,d = √(2Δh_s,d), and the shaft work fraction κ
that gives the cycle's efficiency at ν_d. So the efficiency follows the velocity
ratio off design, and the torque at rest is finite.

*Injector* from a to b, gas: ṁ = √(ρ_a (p_a − f_b p_b)⁺/K), the form in which
`cycle` freezes it. **Assumption I1:** no reverse flow. A reverse pressure
difference is recorded (hot gas would enter the other manifold).

*Roots at zero.* √x has an infinite slope at 0, where every engine at rest is.
With x₀ = 10⁻³ of the design drop of the orifice, gas and liquid injectors use

```
√x for x ≥ x₀,    √x₀ · (x/x₀)(3 − x/x₀)/2 for 0 < x < x₀,    0 for x ≤ 0,     (4.8)
```

which joins in value and slope. The design point is not touched.

*Nozzle* from a to the ambient pressure p_a∞, effective area A_n, z = p_a∞/p:

```
ṁ = A_n p Ψ(γ_w, z)/√(𝓡_mix T),
Ψ = Γ(γ) = √γ (2/(γ+1))^{(γ+1)/(2(γ−1))}          for z ≤ (2/(γ+1))^{γ/(γ−1)},
Ψ = √(2γ/(γ−1) · z^{2/γ} (1 − z^{(γ−1)/γ}))        above, and 0 for z ≥ 1.   (4.7)
```

Energy conservation and an isentrope give the second form as ρu at the exit;
the first is its maximum (Sutton Eqs. 3-20, 3-24). The volume loses ṁ and ṁh.
A_n is the area that passes the flow of the balance, so the c* efficiency of
the cycle is in it. Vacuum thrust is taken proportional to the pressure,
F = (F_d/p_d) p (**N1:** constant thrust coefficient; no separation).

*Supply* of inert gas from a bottle at (p_s, T_s) through a valve of open area
A_s: (4.7) with z = p/p_s, the constants of the inert gas and the area φA_s. The
volume gains ṁ of inert mass and ṁ c_p,i(T_s − T₀). **S1:** the bottle keeps its
state (ground supply).

## 5. Shaft

`Turbopumps.md` §9: J dω/dt = τ_t − Σ g_iτ_i − τ_f, and at rest the rotor does not
turn backward. J and τ_f are inputs. The rotor is integrated from rest; no
steady speed is assumed (`Turbopumps.md` §10: there can be two).

## 6. Jacket heat

The cycle moves Q̇_d from the chamber gas into the fuel that cools the wall. By
Bartz (Sutton Eq. 8-22) the heat transfer coefficient goes as the mass flux to
the power 0.8, and the flux as the temperature difference to the wall:

```
Q̇ = Q̇_d (ṁ_n/ṁ_n,d)^{0.8} (T_c − T_w)⁺/(T_c,d − T_w),                   (6.1)
```

ṁ_n the nozzle flow, T_w the gas-side wall temperature (input). At the design
point it is the cycle's value; along a throttle path at constant temperature it
is the cycle's (2.2), because ṁ_n ∝ p_c. The coolant in the jacket, a mass M_J,
carries the heat on:

```
M_J dΔH_J/dt = Q̇ − ṁ⁺ ΔH_J,   H of the jacket line = H_out + ΔH_J.       (6.2)
```

**J1:** the wall stores no heat. A start on cold metal takes heat that (6.1)
does not count.

## 7. Ignition and flameout

Ignition is a condition, not chemistry.

*A volume fed by liquids* (preburner, gas generator, the chamber of a gas
generator engine) has an igniter that is on from t_on to t_off. With F_o and F_f
the injected flows of the two propellants and X_in = F_o/(F_o + F_f), it

- **lights** when the igniter is on, F_o > 0 and F_f > 0, X_in lies within the
  nodes of its table, and its pressure is at least a stated minimum;
- **stays lit** while F_o > 0, F_f > 0 and X_in lies within the nodes.

While it is not lit, what is injected leaves the engine unburnt and without
effect; its mass is counted (`unburnt`). Sutton §8.6 warns of exactly this
accumulation. The limits in X are those of the gas model, 300 K and 1600 K, and
not flammability limits, which are not known. The flags change between steps.
While the igniter is on, a burner whose X_in moves along a limit goes out and
lights again from step to step. How often depends on the step, and so does the
highest temperature during a start (§13). The count is reported (`flameouts`):
a start with many of them is not to be believed.

*A volume fed by hot gas* (manifold, exhaust duct, the chamber of a full-flow
engine) has no flag: its gas is at equilibrium for its X (G2). For the chamber
of a full-flow engine this says that the two turbine exhausts burn on contact.
That is public for Raptor 2, which has no torch in the main chamber (§17).

## 8. The two engines

**Full flow.** Shafts: 0 with the oxygen pump and the turbine in oxygen-rich
gas, 1 with the fuel pump and the other. Volumes: 0 oxygen-rich preburner,
1 fuel-rich preburner, 2 and 3 the manifolds behind their turbines, 4 chamber.
Lines: 0 oxygen to volume 0, 1 oxygen to volume 1, 2 fuel to volume 0, 3 fuel
through the jacket to volume 1. Turbines 0→2 and 1→3, injectors 2→4 and 3→4,
nozzle from 4.

**Gas generator.** One shaft with both pumps. Volumes: 0 generator, 1 exhaust
duct, 2 chamber. Lines: 0 oxygen to the chamber, 1 fuel through the jacket to
the chamber, 2 oxygen and 3 fuel to the generator. Turbine 0→1, nozzles from 1
and from 2.

**Frozen from the balance** (state and performance of `cycle`):

| Part | Value |
|---|---|
| pump | design point (ω_d, ṁ/ρ̄, w_s/g₀, w_s/w) of `turbopump::Pump`; ω_d is an input |
| dome | K_inj = Δp_inj ρ̄/ṁ², Δp_inj the injector loss of the cycle (2.1) at the face pressure; C = V_D/𝒶² with 𝒶 of the propellant in its tank |
| line | K_ℓ,d = (p_out − p_face − Δp_inj) ρ̄/ṁ², which must be positive |
| gas injector | K = (p_a − f p_c) ρ_a/ṁ² |
| turbine | §4.3 |
| nozzle | A_n from (4.7) and the flow; F_d/p_d from the performance |
| jacket | Q̇_d, ṁ_n,d, T_c,d |

The line resistance holds everything between pump and dome: pipe, valve, jacket
and what the balance throttles away where a pump serves two burners
(`EngineCycles.md` §6). So the hardware is on the branch of the balance by
construction, and has no corners of its own.

**The steady state is the balance.** Set ω = ω_d, the flows of the balance,
m_D = ρ̄V_D + C(p_face + Δp_inj), e = w − w_s, ΔH_J = Q̇_d/ṁ_J, and in each
volume the X, T and p of the balance. Then: (3.1) vanishes by the definition of
K_ℓ; (3.4) by that of K_inj; (3.9) and (6.2) by their steady values; each
volume receives H_ref(X_d) and sits at node 0, where (4.3) gives the cycle's
state, so the flows through turbines, injectors and nozzle are those the areas
and resistances were frozen for; the turbine power is η_t ṁ Δh_s,d because κ and
c_w are defined so, and the pump power is ṁw, so the torques balance where the
cycle's powers do. Every rate is zero to the residual that the balance leaves,
10⁻¹⁰. This is the first test. What is *not* reproduced: nothing, at the design
point; off it the model and `cycle::fixed_hardware` differ, because that one
holds efficiencies constant and this one does not.

## 9. What is conserved

Three sums are followed by integrals that are states of the equations
(**accumulators**), so that each is a linear invariant:

```
mass:    Σ_k (m_o + m_f + m_i) + Σ m_D + ∫nozzles + ∫unburnt − ∫pumps − ∫supplies = const,
energy:  Σ_k E_k + ∫turbine work + ∫ṁh of nozzles + ∫Q̇ − ∫ṁH injected − ∫ṁH supplied = const,
rotor s: ½J ω² + ∫pump work + ∫drag work − ∫turbine work = const.        (9.1)
```

The first two are linear in the states and hold for every state, so the
integrator keeps them to round-off (§10). The third is quadratic; it holds to
the error of the integration, and its defect falls with the square of the step.
The energy ledger is that of the gas. Its sources are the enthalpy that crosses
the injector faces; the liquid side is consistent in a steady state by (3.9).

## 10. Stiff integration

**Why.** A dome on its line swings at some hundred hertz, a gas volume fills in
milliseconds, a shaft answers in a tenth of a second and a start lasts seconds.
An explicit method needs steps of the fastest scale for stability, though the
fast parts only follow the slow ones. `cosmos_numerical` has explicit
Runge–Kutta methods only. So this module has one linearly implicit method, the
smallest that is L-stable and of second order.

**Method.** For y′ = f(t, y), a step h, the Jacobian A ≈ ∂f/∂y, a number γ and
the difference d = γ[f(t_n + h, y_n) − f(t_n, y_n)] ≈ γh ∂f/∂t:

```
(1 − γhA) k₁ = f(t_n, y_n) + d,
(1 − γhA) k₂ = f(t_n + h, y_n + h k₁) − 2 k₁ − d,
y_{n+1} = y_n + (h/2)(3 k₁ + k₂).                                        (10.1)
```

Three right sides, one matrix, two solves, no iteration. It is the two-stage
Rosenbrock method known as ROS2 (§17). It is derived here.

**Order, for any matrix.** Expand in h with f, f′ at (t_n, y_n) and f_t = ∂f/∂t:
k₁ = f + γhAf + γhf_t + O(h²). Then f(t_n + h, y_n + hk₁) = f + h f_t + h f′f + O(h²),
and

```
k₂ = (1 + γhA)(−f + h f_t + h f′f − 2γhAf − 3γhf_t) + O(h²)
   = −f + h(f_t + f′f) − 3γh(Af + f_t) + O(h²),
y_{n+1} = y_n + h f + (h²/2)(f_t + f′f) + (h²/2)[3γ − 3γ](Af + f_t) + O(h³).   (10.2)
```

The terms in A and the added terms in f_t cancel. The rest is the Taylor series of
the solution, y″ = f_t + f′f. So the method is of **second order whatever A is**.
It would be without d too, but not where it matters: a fast part that follows a
moving valve, y′ = −L(y − φ(t)) with hL ≫ 1, then lags by γh. Tested on
φ = cos t, L = 10⁵, h = 0.01: the error is 6.4·10⁻³ without d and below 2·10⁻⁴
with it.

**Stability.** For y′ = λy with A = λ and z = hλ: hk₁ = zy/(1 − γz) and
hk₂ = y[z + (z − 2)z/(1 − γz)]/(1 − γz). Collecting over (1 − γz)²,

```
R(z) = y_{n+1}/y_n = [1 + (1 − 2γ) z + (γ² − 2γ + ½) z²]/(1 − γz)².      (10.3)
```

R(z) = 1 + z + z²/2 + (γ − γ²)z³ + …, so the error of one step is
(γ − γ² − 1/6)z³. As z → −∞, R → (γ² − 2γ + ½)/γ². **L-stability**, R(−∞) = 0,
needs γ² − 2γ + ½ = 0:

```
γ = 1 ± 1/√2.                                                          (10.4)
```

Then R = (1 + (1 − 2γ)z)/(1 − γz)². With γ = 1 − 1/√2 the numerator changes sign
at z = −1/(√2 − 1) = −2.41: a fast mode decays with alternating sign, and a mass
that should fall to zero can come out negative. With **γ = 1 + 1/√2** numerator
and denominator are positive for all z < 0, 0 < R < 1, and R falls steadily:
decay stays decay at any step. On the imaginary axis |R|² ≤ 1 (the numerator
has modulus² 1 + (1 − 2γ)²y², the denominator (1 + γ²y²)², and (1 − 2γ)² ≤ 2γ²
for both roots), and R has its poles at z = 1/γ > 0, so by the maximum principle
the method is A-stable. The price of the larger γ is its error constant,
γ − γ² − 1/6 = −1.37 against +0.04. It is the one used: a start passes through
states where masses vanish. With a step of a hundredth of the time constant of
interest the error of that mode is 1.4·10⁻⁶ a step.

**Jacobian.** Column j is [f(y + δ_j e_j) − f(y)]/δ_j with
δ_j = √ε_m · max(|y_j|, s_j), ε_m the machine epsilon and s_j a scale of the
state (its design value). An engine takes it at t_n + h, and with the flow of
every line that moves or begins to move raised to at least 10⁻² of its design
flow. By (10.2) that is allowed. It is needed because a loss Kṁ² has no slope at
ṁ = 0, while that of a valve just off its seat is huge: with the slope at rest
the first flow overshoots, and halving the step does not help, because φ is then
half as large as well.

**Negative masses.** A method of second order gives a species that arrives through
two volumes a wrong mass of the third order in h: the exact value is abc h³/6 for
rates a, b, c in a chain, and that of (10.1) differs by (γ − γ² − 1/6) abc h³ =
−1.37 abc h³. So the first step after ignition leaves a mass below zero in the
chamber. Rule 1 below cuts the step until it is negligible.

**Accumulators and invariants.** Let c·y be invariant: c·f(t, y) = 0 for all
(t, y). Then c·[f(y + δe_j) − f(y)] = 0, so c·A = 0 for the difference quotient
too, and (10.1) gives c·k₁ = c·f + γh c·A k₁ = 0 and the same for k₂: **every
linear invariant is kept to round-off.** The accumulators a′ = g(t, y) do not
act back, so only the block of the proper states is factorized: with G the rows
of the difference quotient that belong to g,

```
k₁ᵃ = g(t_n, y_n) + γh G k₁,    k₂ᵃ = g(t_n + h, y_n + hk₁) − 2k₁ᵃ + γh G k₂.     (10.5)
```

Dropping G would keep the order and lose the invariants.

**Events.** Valve positions are known functions of time: f at the first stage
uses θ(t_n), at the second θ(t_n + h). Flags (lit, primed, shut) are constant
within a step and change between steps, which costs one step of first order per
event. Three rules:

1. A step whose result is not a state is repeated with half the step: anything
   not finite, a gas mass below −10⁻⁹ of the design mass of its volume, a
   temperature or pressure that is not positive, or X outside its table by more
   than 10⁻³. After 12 halvings **in a row** the run ends with the error. After a
   success the next piece is twice as long, up to the rest of the step. (The count
   must start again after each success: a start needs it more than once a step.)
   At most 200 pieces.
2. A dome that would pass its priming mass by more than 10⁻⁶ of its capacity
   within a step ends the step where a straight line between its old and new
   mass meets the priming mass (at least 10⁻⁶ of the piece); otherwise the stiff
   spring of (3.5) would be entered with the mass of a whole step. A dome within
   10⁻⁶ of its capacity below the priming mass counts as primed.
3. After a step, the flow of a shut line and negative flows, speeds and gas
   masses are set to zero. The mass in a dome is left as it is: an empty one may
   show some 10⁻⁷ kg below zero.

The step is fixed and given by the caller. Rule 1 is a guard, not a step
control: accuracy is the caller's, to be checked by halving the step.

## 11. Small changes: eigenvalues and the time constant

Near a steady state y* the deviation obeys δy′ = A δy, A the Jacobian there
(central differences with the steps of §10 times ∛ε_m/√ε_m, so that their error
is of second order). A mode decays as e^{λt}. The slowest mode, the eigenvalue
with the smallest modulus, bounds how fast the engine follows a valve.

**Slowest modes without a general eigenvalue solver.** Inverse iteration on a
block of two vectors: W ← A⁻¹U by the LU factors, U ← an orthonormal basis of
W (Gram–Schmidt), repeated. The block converges to the invariant subspace of the
two eigenvalues of smallest modulus, a real pair or a complex pair, at the rate
|λ₂/λ₃| a sweep. Their values are the eigenvalues of the 2 × 2 matrix
B = UᵀAU, the roots of λ² − (tr B)λ + det B. If the second and third moduli are
equal (a real slowest mode before a complex pair) only the first converges; the
routine returns both with the residuals |AU v − λ U v|, and the caller reads the
one whose residual is small. 200 sweeps at most, ended when both eigenvalues
change by less than 1.5·10⁻¹⁰ of their modulus.

**The corner of the tables.** The design point is a node of every gas table, where
the slopes of T_ad, 𝓡, c_p and c_w with X differ on the two sides. So the engine
has two linearizations there, and the central difference gives their mean. In
the test a small deviation along the slowest mode decays, in one time constant,
by 1.0069 e-foldings on one side and 0.9932 on the other (full flow; 0.9992 and
1.0007 for the gas generator), and the mean is 1 within 10⁻⁴. The difference
does not depend on the size of the deviation or on the step.

**Time constant from a record.** For a first-order lag y′ = (y_∞ − y)/τ,

```
τ = ∫₀^∞ (y_∞ − y) dt / (y_∞ − y₀).                                     (11.1)
```

For any stable linear response the right side is the sum of its time constants
less those of its zeros (the first moment of the impulse response), so it is the
lag of the first-order model with the same area. It is computed by the
trapezoid rule from a record that has settled, with y_∞ the last sample. This is
the **throttle time constant** of a `FlightEngine`: that of the chamber pressure
after a small step of the valves that set the power.

**The natural unit.** A shaft with kinetic energy ½Jω_d² and pump power P_d has
the time t_J = Jω_d²/P_d. If the turbine torque did not change, (3.6) on a line
with Q ∝ ω gives J dω/dt = τ_d(1 − n²)... near n = 1: δω′ = −(2τ_d/Jω_d) δω, a
time constant t_J/2. The engine differs from that because turbine torque, burner
pressure and mixture ratio move with the speed; §13 gives the measured ratio.
J has no public source for any engine of interest here, so the result is
reported in units of t_J as well.

## 12. Start, throttling, shutdown

**Start.** Two of Sutton's four ways are modeled, by inputs alone.

- *Tank head:* valves open, the tank pressure drives liquid through pumps at
  rest, domes fill, burners light, and the gas turns the turbines. Whether the
  engine then runs up depends on the hardware; the model says, it does not
  assume.
- *Spinner:* a supply (§4.3) feeds inert gas to the burner volumes ahead of the
  turbines before the valves open.

A start cartridge is a supply of hot gas with another table and is not built in;
an auxiliary feed system is not modeled.

**Watched along the way**, each with the time and value of its extreme:
temperature in every volume that feeds a turbine (against a limit of the
caller: worst excess); cavitation margin (3.8) of every pump (most negative);
reverse pressure difference at every gas injector (largest); unburnt mass.

**Throttling.** A valve schedule moves the engine to another steady state.
Chamber pressure and mixture ratio follow from the equations. For each liquid
injector the model reports the stiffness s = Δp_inj/p_back and for each volume
the residence time θ = m/ṁ. With a combustion lag τ_c given by the caller
(`CombustionStability.md`: no source at these pressures), the rule of that
note's §7.6 says the burner chugs when s is below
`neutral_stiffness_ratio(τ_c/θ)`. The **lowest stable throttle** is where the
least stiff liquid injector of a lit burner meets that value. A gas injector
keeps its stiffness when throttled and does not set it.

**Shutdown.** A schedule shuts the valves. Reported: the vacuum impulse
∫F dt from the cut-off command, which is the blow-down of the gas; and the mass
left in each dome. That mass boils off into the chamber and burns badly or not
at all (Sutton §8.1), so its impulse is bounded and not computed: between zero
and m_D F_d/ṁ_d.

## 13. Closed forms and measured numbers

**A shaft alone.** Constant net torque: ω = τt/J. With a pump at shut-off,
torque a_tτ_d(ω/ω_d)², and a constant driving torque τ₀:

```
J ω′ = τ₀ − k ω²,  k = a_tτ_d/ω_d²   ⇒   ω = ω_∞ tanh(t/T),  ω_∞ = √(τ₀/k),  T = J/√(kτ₀).   (13.1)
```

(Insert: ω′ = (ω_∞/T) sech² = (ω_∞/T)(1 − ω²/ω_∞²) = τ₀/J − kω²/J.)

**A valve that shuts.** One line from a constant pressure through a valve to a
constant back pressure, P₀ their difference, all loss in the valve (s_v = 1),
steady flow ṁ₀ = √(ρP₀/K), and φ = 1 − t/t_c. Put ṁ = φg and s = −ln φ. Then
dφ/dt = −1/t_c, dt = t_cφ ds, and (3.1) becomes autonomous:

```
dg/ds = g + (t_c/I)(P₀ − (K/ρ) g²).                                     (13.2)
```

g starts at ṁ₀, where the right side is positive, and rises to the stable rest
point g* = [I/t_c + √((I/t_c)² + 4KP₀/ρ)]/(2K/ρ). The pressure difference over
the valve is (K/ρ)g². As the valve reaches its seat, s → ∞, it tends to
(K/ρ)g*², which with Λ = (I ṁ₀/(P₀ t_c))² is

```
Δp_valve/P₀ → 1 + Λ/2 + √(Λ + Λ²/4).                                   (13.3)
```

The rise above P₀ is the **water hammer of a rigid column**: for slow closure
(Λ ≪ 1) √Λ P₀ = Iṁ₀/t_c = ρLv₀/t_c, which is also the mean rise, since
∫(p_valve − p_source)dt = Iṁ₀ exactly, the momentum of the column. The elastic
line of `PropellantFeedSystem.md` §7 swings between zero and twice this,
2ρLv₀/t_c, about the same mean, and reaches Joukowsky's ρ𝒶v₀ when t_c < 2L/𝒶.
(13.3) is known as the rigid-column formula of uniform gate closure; it is
derived here and tested against the integrator.

**A stirred volume alone.** A volume with constant inflow ṁ of enthalpy H and a
choked nozzle settles at T = (H − H_ref)/c_p + T_ad and the pressure that passes
ṁ. Small deviations of mass and energy decay with two rates near 1/θ and γ/θ;
the test compares the eigenvalues of §11 with the decay of a record.

### Measured on the two engines of `demonstration`

Full flow: thrust and pressure of `cycle::raptor_class` RAPTOR_3 (250 tf, 326.5
bar). Gas generator: 1 MN, 100 bar, turbine efficiency 0.6. **All inertias,
speeds, volumes, lines, valve times and start sequences are invented**, so these
numbers test the equations and predict no engine. Steps of 0.5 ms.

| | full flow | gas generator |
|---|---|---|
| largest rate at the balance over its scale | 1.3·10⁻¹⁰ | 3·10⁻¹¹ |
| t_J = Jω²/P of the shafts | 44 ms (oxygen), 60 ms (fuel) | 457 ms |
| slowest mode −1/λ | 38.9 ms | 342 ms |
| time constant (11.1) of a 1 % step of the power valves | 39.3 ms | 356 ms |
| the same with a diluted core (−1/λ; t_J 52 and 72 ms) | 41.3 ms | – |
| 90 % of the chamber pressure after | 0.44 s | 1.13 s |
| pressure at 3 s over the design value | 1.000000 | 0.99953 |
| vacuum impulse after cut-off, seconds of full thrust | 0.092 | 0.191 |
| pressure at power valves 0.2 open | 0.624 | 0.652 |

The time constant is 0.65 of the larger t_J for full flow and 0.78 for the gas
generator. It grows as the engine is throttled: 50 ms at 0.62 of the pressure
(full flow), 0.51 s at 0.39 (gas generator). When the power valves of the
full-flow engine are closed slowly, the oxygen-rich preburner goes out at an
opening of 0.134 and 0.585 of the pressure: its feed passes X = 0.9915, where the
gas would be colder than the 300 K of its table. After a sudden step it goes out
at 0.15 already. That is the edge of the gas model, not a measured flame limit.
Deeper throttling with only these two valves is therefore not possible in this
model; moving the main valves as well was not tried. The chug margin for a lag of
0.2 ms (assumed) stays positive down to an opening of 0.2.

*Steps.* From 2 ms down to 0.0625 ms every start and shutdown completes. The
impulse to 3 s changes by 0.3 % (full flow) and 0.2 % (gas generator) over
this range, that after cut-off by 0.4 % and 0.6 %. The highest temperature
before the turbines during the full-flow start does **not** converge: 772 to
923 K and 917 to 1086 K, because of the relighting of §7. A dome drains too far
when its valve seats, by 0.4 % at 1 ms and half that at 0.5 ms.

## 14. What is not modeled

- Two-phase flow, boiling and chilldown in lines, domes and jacket; vapor ahead
  of the liquid at priming; the fuel-system oscillations of a tank-head start.
- Heat into and out of metal: a cold start, and soak-back after cut-off.
- Head loss by cavitation; rotation backward; turbines fed backward; the
  zero-speed resistance of a pump with an inducer beyond the parabola of
  `Turbopumps.md` §5 (there wrong by up to ten).
- Reverse flow through injectors; burning inside a manifold.
- Ignition chemistry and delay; flammability limits; the pressure spike of a
  pool that lights late (a hard start). The pool is counted and discarded.
- The dependence of gas properties on pressure (G1). Checked in a test: at
  one bar the table's density is low by the design compressibility factor.
- Waves in lines and volumes (L1, L2), so chug and pogo: those are
  `combustion_stability` and `feed_system`. Elastic dome walls.
- Nozzle separation and unchoked thrust: thrust is proportional to pressure.
- Any controller. Valve schedules are open loop.
- Kick pumps, so the single-shaft staged cycles, and the expander.
- The boil-off of the dome contents after cut-off, and its impulse.
- Condensation. After cut-off the gas of a volume expands to the ambient
  pressure and may end at some 80 K, where water and propellant would be liquid.
  Temperatures after the pressure has fallen are not predictions.

## 15. Tests that follow

*The integrator.* (10.3) from one step on y′ = λy, to round-off; R(−10¹²) < 10⁻¹¹
and 0 < R < 1 on the negative axis; γ² − 2γ + ½ = 0; second order on a nonlinear
problem with a known solution, with the exact Jacobian's difference quotient and
with a wrong matrix (A = 0), ratio of errors 4 for half the step; a stiff
problem at a step 10³ above the fast scale, with the lag γh that dropping d
would leave; a linear invariant with an
accumulator to round-off, and lost when G is dropped.
*Parts.* The valve follows its command no faster than its rate and holds its
ends; (13.1), both forms; (13.3) within the integration error, the impulse
Iṁ₀, and the bounds of the elastic line; the nozzle function is continuous at
the critical ratio and falls to zero at z = 1; (4.4) returns T and p that give
back E; a volume alone against its eigenvalues.
*The table.* Node 0 is the cycle's state; between two nodes the temperature is
within a stated error of `burn`; at 1 bar the density error is the
compressibility factor; c_w returns the cycle's enthalpy drop at π_d.
*The engine.* **Every rate vanishes at the balance**, below 10⁻⁹ of its scale,
for the full-flow engine with both descriptions of the fuel-rich gas and for
the gas generator engine, and a run from there stays; mass and gas energy of
(9.1) below 10⁻⁹ of what was pumped and injected through a start and a shutdown;
the rotor defect falls fourfold for half the step; the chamber pressure under
moving valves converges with order 2 (steps of 50, 25, 12.5 µs; above 0.1 ms
the fast parts are not resolved and the ratio is nearer 3); the classical
Runge–Kutta method at 2 µs gives the same states within 10⁻³ of their scales;
the slowest eigenvalue against the decay of a record on both sides of the corner
(§11); the time constant of (11.1) within 5 % of −1/λ, and the same for twice the
duration; a start from rest reaches the balance, for both engines; the same
start twice gives the same bits; a start without igniter leaves unburnt mass, no
enthalpy and no pressure, and injects nothing before a dome is full; a dome that
has just been filled has the pressure behind its injector; shut valves
pass nothing and leave full domes; refusals of the constructors.
*Outside.* The steady state against `cycle` is the outside check of the
equations; the eigenvalues were compared with NumPy 2.5.5 on the same matrices
(ten digits, one value kept in the test). **Not done:** a comparison with a
published start transient. None was at hand and none was looked for beyond the
Starship sources of §17.

## 16. Interface

Rust names; C++ the same in the namespace
`Propulsion::LiquidRocketEngine::EngineDynamics`. `T` is the scalar. Errors are
`DynamicsError`: `InvalidInput { name, value }`, `Cycle(CycleError)`,
`Turbopump(TurbopumpError)`, `SingularJacobian`, `GasOutsideModel { volume,
time, oxidizer_fraction }`, `StepFailed { time }`, `NotForThisCycle`,
`NoConvergence`. "Positive" includes finite.

`stiff`
- `ROSENBROCK_GAMMA` = 1 + 1/√2. `rosenbrock_stability_function(z)`: (10.3).
- `difference_jacobian(rate, time, state, scales, stiff_count)` → matrix of all
  rows and the first `stiff_count` columns, forward differences of §10.
- `rosenbrock_step(rate, time, state, step, scales, stiff_count)` → new state:
  (10.1) and (10.5). `rate(time, state)` returns a rate for every state; the
  first `stiff_count` are the proper states, the rest accumulators whose rates
  depend on the proper states only. `rosenbrock_step_with(matrix, …)` takes the
  matrix from the caller.

`slow_modes`
- `central_jacobian(rate, state, scales)`; `slowest_modes(matrix)` → two
  `Mode { real, imaginary, residual }`, smallest modulus first: §11.
- `lag_time_constant(times, values)`: (11.1).

`valve`
- `ValveSchedule::new(times, positions, rate_limit)`: times strictly rising,
  positions in [0, 1], rate positive (may be infinite). `commanded(t)`,
  `advanced(position, time, step)` = (3.3). `ValveSchedule::held(position)`.

`gas`
- `GasNode { oxidizer_fraction, reference_enthalpy, temperature, heat_capacity,
  gas_constant, expansion_heat_capacity }`.
- `ReactingGas::new(nodes)`: at least one node, X strictly rising in (0, 1),
  T, 𝓡, c_p − 𝓡 and c_w − 𝓡 positive. `at(X)` → node by linear interpolation
  (exact at both ends) and linear continuation; `lowest()`, `highest()` X of the
  end nodes; `contains(X)`; `nodes()`.
- `InertGas::new(gas_constant, heat_capacity_ratio)`; `specific_enthalpy(T)`.
- `GasContent { oxidizer_mass, fuel_mass, inert_mass, energy }`;
  `gas_state(table, inert, volume, content)` → `VolumeState { temperature,
  pressure, density, specific_enthalpy, gas_constant, expansion_ratio (γ_w),
  oxidizer_fraction, reacting_share }`: (4.4). With a reacting share of 10⁻⁶ or
  less X is moved into the table (0/0 gives the lowest X).
- `reacting_content(table, volume, X, T, p)`, `inert_content(inert, volume, T, p)`.
- `nozzle_flow_function(γ, z)` = Ψ of (4.7).
- `expansion_exponent(enthalpy_drop, pressure_over_density, pressure_ratio)` =
  n̄ of (4.5): 60 bisections on [1 + √ε_m, 3]; refuses a drop outside.

`network`
- `EngineModel { shafts, pumps, lines, volumes, turbines, injectors, nozzles,
  supplies, jacket, inert, ambient_pressure, chamber }`: plain data, vectors of
  `Shaft`, `PumpUnit`, `LiquidLine`, `GasVolume`, `TurbinePath`, `GasInjector`,
  `NozzlePath`, `GasSupply`, an optional `Jacket`; fields and units in the code.
  Parts refer to each other by index.
- `with_supply(to, effective_area, pressure, temperature)`.
- `proper_state_count()`, `state_count()`, `scales()`, `content(volume, state)`,
  `accumulator(Accumulator)`, `shaft_accumulator(shaft)`.
- `Flags { lit: per volume, primed: per line }`, `Openings { lines, supplies }`.
- `evaluate(flags, openings, state)` → `Instant { speeds, lines, pumps, volumes,
  turbines, injectors, nozzles, supplies, jacket_heat_flow, vacuum_thrust }`.
- `rates(flags, openings, state)` → rates of all states: §§3 to 6.
- `LiquidLine::resistance_at(opening)`: (3.2); `priming_mass(density, back)`.

Order of the states: speeds; line flows; dome masses; pump heats e; jacket ΔH_J
(if any); per volume m_o, m_f, m_i, E. Then the accumulators: pumped oxidizer,
pumped fuel, supplied mass, nozzle mass, unburnt oxidizer, unburnt fuel, injected
enthalpy, supplied enthalpy, nozzle enthalpy, jacket heat, vacuum impulse; then per
shaft turbine work, pump work, drag work.

Scales, in the same order: ω_d; design flow of the line; ρ̄V_D; w − w_s of the
pump (at least 10⁻³ w_s); Q̇_d/ṁ_J; for each volume its design mass three times and
m_d 𝓡_d T_d γ_w/(γ_w − 1).

`from_cycle`
- `ShaftHardware { design_speed, moment_of_inertia, drag_torque, turbine_stage,
  turbine_stage_count, design_velocity_ratio }`; `PumpHardware { characteristic,
  liquid_mass, suction_inertance, suction_specific_speed }`; `LineHardware {
  inertance, dome_volume, valve_share }`; `JacketHardware { coolant_mass,
  wall_temperature }`.
- `FullFlowHardware { shafts: [2], pumps: [2], lines: [4], volumes: [5], jacket }`,
  `GasGeneratorHardware { shaft, pumps: [2], lines: [4], volumes: [3], jacket }`,
  in the order of §8.
- `full_flow_model(engine, state, performance, hardware, inert, ambient_pressure)`,
  `gas_generator_model(…)` → `EngineModel`. `NotForThisCycle` for another cycle.
- `burner_tables(engine, gas_model, turbine_duty, oxidizer_enthalpy,
  fuel_enthalpy, turbine_efficiency)` → tables before and behind the turbine.

`simulation`
- `Igniter { on_time, off_time, minimum_pressure }`; `Controls { line_valves,
  supply_valves, igniters }`: one schedule per line and per supply, one igniter per
  volume (not read for a volume fed by gas). `Controls::steady(model)`: lines
  open, supplies shut, no igniter.
- `Simulation::at_design(model, controls)`: the steady state of §8, all flags set.
  `Simulation::at_rest(model, controls, temperature)`: no speed, no flow, empty
  domes, every volume full of inert gas at the ambient pressure, which must be
  positive. Both at time 0.
- `advance(step)`: one step with the rules of §10; `run(end, step, record)`.
- `time()`, `state()`, `flags()`, `openings()`, `instant()`, `rates()`,
  `accumulated(which)`, `impulse()`, `chamber_pressure_ratio()`,
  `mixture_ratio()` (in the pumps), `dome_masses()`, `unburnt()`.
- `ledger()` → `Ledger { mass, gas_energy, rotor_energy: per shaft }`, the left
  sides of (9.1). `watch()` → `Watch { turbine_temperature, cavitation_margin,
  reverse_pressure, speed_ratio: Extreme { time, value } each, flameouts }`.
- `injector_stiffness()` → per line, `None` unless primed and lit;
  `residence_times()`; `chug_margin(combustion_lag)` = the least s −
  `neutral_stiffness_ratio(τ_c/θ)` over the liquid injectors of lit volumes.

`throttling`
- `engine_modes(simulation)` → the two slowest `Mode`s of a steady engine.
- `shaft_times(model)` = t_J of each shaft.
- `throttle_step(model, positions, duration, step, combustion_lag)` →
  `ThrottlePoint { chamber_pressure_ratio, mixture_ratio, time_constant,
  least_stiffness, chug_margin }`: line valves moved from open to `positions`
  within one step. `NoConvergence` if a burner goes out.

`demonstration` (all numbers invented)
- `full_flow_engine(materials, chemistry)`, `gas_generator_engine(materials)`;
  `full_flow_run(…)`, `gas_generator_run(…)`: `Simulation`s from rest with a start
  and a cut-off at `CUTOFF_TIME`; `full_flow_hardware()`,
  `gas_generator_hardware()`.

## 17. Constants, estimates and public sources

| Constant | Value | Source |
|---|---|---|
| γ of the method | 1 + 1/√2 | (10.4) |
| exponent of the mass flux in the heat flow | 0.8 | Bartz, Sutton Eq. 8-22 |
| datum of enthalpy | 298.15 K | that of the heats of formation |
| nodes between pure propellant and design point | 8, at most 64 a side | chosen; the interpolation error is measured in a test |
| reacting share below which X is not checked | 10⁻⁶ | chosen: below it the gas is inert to that accuracy |
| negative mass that is set to zero; that fails a step | 10⁻⁹ of the scale | chosen: round-off of a difference of flows over a step |
| halvings in a row; pieces of a step | 12; 200 | chosen: 1/4096 of the step |
| opening that counts as shut | 10⁻⁶ | chosen: loss 10¹² times that of the open valve |
| x₀ of (4.8) | 10⁻³ of the design drop | chosen: far below a running engine |
| least flow of a line in the Jacobian | 10⁻² of the design flow | chosen; no effect on the order |
| X outside its table that fails a step | 10⁻³ | chosen: stirring keeps X between the inflows, so only the error of a step gets there |
| priming tolerance | 10⁻⁶ of the capacity | chosen: a pressure step of 10⁻⁶ ρ̄𝒶², under 1 kPa |
| difference steps | √ε_m and ∛ε_m of the scale | optimum of first- and second-order quotients |
| sweeps and tolerance of the eigenvalue iteration | 200, 1.5·10⁻¹⁰ (10⁻² √ε_m) | chosen |
| bracket of n̄ | (1, 3] | isentropic exponents of these gases lie between 1.1 and 2.7 |

**No hardware number of a transient is public for Raptor or any engine like
it:** moments of inertia, speeds, volumes, lines, valve rates, sequences. The
tests use values that are stated there as invented, to exercise the equations.
A search of public sources on Starship (2026-12-25) found no start, shutdown or
throttle response time; planned timelines give event times to the second only.
So the time constants of §13 are properties of the invented hardware. What can
be said for a Raptor-class engine is their value in units of t_J.

Lowest demonstrated throttle of Raptor, 40 %: `EngineCycles.md`.

Paper (title, authors, volume and pages checked at crossref.org, 2026-12-26;
the text itself was not read):

- ROS2: J. G. Verwer, E. J. Spee, J. G. Blom, W. Hundsdorfer, *A second-order
  Rosenbrock method applied to photochemical dispersion problems*, SIAM J. Sci.
  Comput. 20 (1999) 1456–1480, doi 10.1137/S1064827597326651. Named as the
  origin of the scheme; order and stability are derived in §10.
