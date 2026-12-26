# Engine cycles: the steady power balance, from first principles

**Serves:** the size, the pump pressures and the specific impulse of a liquid
rocket engine from its chamber pressure and the quality of its parts; the
highest chamber pressure a cycle can reach; the influence of each part; and the
`FlightEngine` of a vehicle simulation.
**Builds on:** `CryogenicPropellantProperties.md` (enthalpy, compression),
`ChemicalEquilibrium.md` (burner gas, nozzle expansion, §8 on fuel-rich gas),
`Turbopumps.md` (head curve, turbine nozzle), `NozzlePerformance.md` and
`ThrustChamberAndInjector.md` (face pressure), `NumericalFoundations.md`
(Newton's method, Brent's method).
**Modules:** Rust `Cosmos/Rust/cosmos_propulsion/src/liquid_engine/cycle/`,
C++ `Cosmos/Source/Propulsion/LiquidRocketEngine/Cycle/`, golden vectors
`Cosmos/Rust/golden/cycle_*.tsv`.

Section 12 is the interface: names, argument order, units, branches and
iteration rules, so that a twin can be written from this note alone. Pages are
printed folios. Sutton = 9e. Humble = *Space Propulsion Analysis and Design*.

## 0. What the sources give, and where they disagree

| Source | What is used here |
|---|---|
| **Sutton** §6.6, ch. 10, ch. 11 | The cycles and their typical numbers, Tables 6-6 and 10-3; speed, power and pressure balance of a shaft, Eqs. 10-1 to 10-7; turbine power, 10-17 to 10-19; engine thrust, flow, mixture ratio and specific impulse from those of the chamber and the gas generator, Eqs. 11-1 to 11-5; pressure balance of a feed system, 11-6 to 11-9; engine data, Tables 11-2 and 11-3. |
| **Humble** §5.3–5.5 | Pressure losses, Eqs. 5.18 to 5.21 (p. 209); tank pressure of a pressure-fed engine, Eq. 5.24 (p. 211); turbine pressure ratio and power balance, Eqs. 5.25 and 5.26 (pp. 211–212); pressure ratios at the power limit (p. 213); a pressure-fed case study (§5.5). |
| **Huzel and Huang** ch. 2, 3, 10 | The book is not on this machine. The roadmap records that ch. 3 has four sample engines, A-1 to A-4, that would be good reference cases. Nothing of it is used. |

Disagreements, and what was decided:

1. **Flow through the turbine of a staged engine.** Sutton's Table 6-6 has 60 to
   80 % of the propellant, Table 10-3 45 to 90 %. The flow is a result here. With
   methane at r = 3.6 it is 26 to 29 % for a fuel-rich and 80 % for an
   oxidizer-rich engine, and all of it for full flow.
2. **Loss of a gas generator engine.** Humble says 2 to 5 % of the specific
   impulse on p. 200, and 1 to 2.5 % on p. 212 (2 to 5 % of the flow at about
   half the specific impulse). Sutton has ½ to 4 %. The second statement of
   Humble is the arithmetic one; §5 derives the loss.
3. **Sutton's Table 11-3, RD-170.** The pump flows (1792 + 732 = 2524 kg/s) are
   more than the engine flow (2393 kg/s), and their ratio is 2.45, not the
   printed 2.63. So some liquid returns to the pumps (the printed pump powers
   include boost pumps). §9 uses the pump flows for the powers and 2.63 for the
   balance.
4. **"Pump efficiency"** is the overall one in Humble and in Sutton's Eq. 10-16;
   Sutton's Eq. 10-3 adds bearing, seal and auxiliary power separately. Here it is
   overall. The heat of the bearings goes into the propellant that cools them, so
   nothing leaves the engine (§3).

## 1. The system and its symbols

Two liquids leave their tanks, are pumped, partly burnt, expanded through
turbines and burnt in the thrust chamber. Heat passes from the chamber through
its wall into the fuel. The engine is steady.

A **station** is a cross-section with a pressure, an enthalpy, a mass flow and an
oxidizer fraction. Kinetic energy between the parts is not
followed on its own: at 100 m/s it is 5 kJ/kg, 2 to 6 % of the pump work of the
engine in §9, and it is recovered or counted as pressure loss. So every pressure and enthalpy is a stagnation value. A **component** joins
stations, and may exchange shaft power and heat.

| Symbol | Meaning | Unit |
|---|---|---|
| ṁ, ṁ_o, ṁ_f | flow of engine, oxidizer, fuel | kg/s |
| r = ṁ_o/ṁ_f | mixture ratio of the engine | – |
| r_o, r_f, r_g, r_c | of oxidizer-rich gas, fuel-rich gas, gas generator, thrust chamber | – |
| p_c | chamber pressure: stagnation pressure at the nozzle entrance | Pa |
| p_d, p_b, p_t | pump discharge, burner = turbine inlet, turbine outlet | Pa |
| π = p_b/p_t | turbine pressure ratio | – |
| H | enthalpy with heats of formation | J/kg |
| w | shaft work per mass | J/kg |
| η_p, η_t | overall pump efficiency, isentropic turbine efficiency | – |
| Q | heat flow through the chamber wall | W |
| φ | flow of the gas generator over ṁ | – |
| c* | characteristic velocity | m/s |

All balances are linear in the mass flow, so they are solved for ṁ = 1 kg/s and
scaled to the thrust at the end.

## 2. Pressure losses and jacket heat

A part with outlet pressure p needs the inlet pressure

```
p_in = p (1 + k) + c.                                                   (2.1)
```

Humble gives injectors and jackets as a share k of the chamber pressure (jacket
0.15, injector 0.20, 0.30 if throttled, Eqs. 5.19 to 5.21) and feed lines as a
constant c = 35 to 50 kPa (Eq. 5.18). For a given hardware Δp ∝ ṁ²/ρ (§8); at a
design point the share is what a designer chooses.

In (2.1) the share is one of the pressure p *behind the part*, not of the chamber
pressure. For the main injector that is nearly the same. For the parts before a preburner
it is not: there p is about twice p_c. An injector has to keep pressure oscillations of the
burner it feeds out of the feed system, so a share of that burner's pressure is the
natural reading for the preburner injector; for the jacket either may be meant. Losses that are
shares of p_c can be given as constants c. §9 shows what the choice changes.

The chain from the chamber upstream is: chamber pressure p_c; static pressure at
the injector face p_c f, with f = 1.03 for liquids injected at rest and 0.98 for
two gases with momentum (`ThrustChamberAndInjector.md`); injector (one loss for
liquid or jacket fuel, one for turbine gas with its ducts); then turbine and
burner, or the jacket; injector of the burner; line with valve; pump.

The jacket takes up Q and passes the fuel. By Bartz (Sutton Eq. 8-22) the
heat flux goes as p_c^0.8 and the flow through a throat as p_c, so for one throat

```
Q/ṁ = q_ref (p_c/p_ref)^(-0.2).                                         (2.2)
```

q_ref is an input. In a closed cycle it only shifts enthalpy between streams.

## 3. Pumps

Steady flow through an adiabatic pump gives, from the first law,

```
w = H_out − H_in = (h_s(s_in, p_d) − h_in)/η_p,                          (3.1)
```

with h_s the enthalpy at the end of the isentrope. h_s comes from the reference
equation, so compression is counted. At 800 bar it lowers the work by 2.5 % for
oxygen of 70 K and by 3.3 % for methane of 95 K, against constant density. The mean density ρ̄ = (p_d − p_in)/(h_s − h_in) turns
w = Δp/(ρ̄ η_p) into an identity. A pump whose outlet pressure equals its inlet
pressure is idle and does no work.

The enthalpy with the heat of formation is H = Δ_f h(298.15 K) + h(T, p), because
`propellants` puts h = 0 at the ideal gas of 298.15 K (RP-1: at the liquid).

**Beyond the data.** The oxygen equation is published to 80 MPa and `propellants`
ends methane at 100 MPa. By default a pump above that is refused. A caller may
declare a higher limit. The isentrope is then continued with a bulk modulus
K = −v dp/dv that is linear in pressure, K = K₀ + K′(p − p₀) (Murnaghan):

```
dv/v = −dp/K   ⇒  v = v₀ (1 + K′(p − p₀)/K₀)^(−1/K′),
h = h₀ + ∫ v dp = h₀ + v₀K₀/(K′ − 1) [ (1 + K′(p − p₀)/K₀)^(1 − 1/K′) − 1 ].   (3.2)
```

On an isentrope dh = v dp, so v₀ = h′, K₀ = −h′/h″ and K′ = h′h‴/h″² − 1, taken
from the cubic through h at p₀, 0.9p₀, 0.8p₀ and 0.7p₀. Continued from 60 MPa, (3.2)
meets the equations with 5·10⁻⁵ of the rise at 80 MPa for oxygen and 2.5·10⁻⁴ at 100
MPa for methane. From 80 to 120 MPa it agrees with CoolProp's equation, limits
switched off, within 2·10⁻⁴ for oxygen.

## 4. Turbine gas

**Composition and temperature.** The burner is adiabatic: a kilogram of gas has
the enthalpy (r H_o + H_f)/(1 + r) of what enters. The composition is that of
equilibrium at this enthalpy and the burner pressure, without soot. For
fuel-rich methane this is one of two descriptions; the other is a core of
mixture ratio 1.9 at equilibrium, diluted by inert methane
(`ChemicalEquilibrium.md` §8). Which one a real preburner follows is not known,
so both are calculated and the difference is the uncertainty. The composition is
then frozen: the gas is below 1200 K, and at hundreds of
m/s it passes a turbine of about 0.1 m in a millisecond or less. This is an
assumption, not a result of chemical kinetics.

**Density.** At 500 bar this gas is not ideal. The departure of every molecule
from the ideal gas is taken as that of the main component (oxygen, methane or
hydrogen) at the same temperature and pressure:

```
h(T,p) = h_ideal mixture(T)      + n R T · [h − h_ig]/(RT) of the pure fluid,
s(T,p) = s_ideal mixture(T,p)    + n R   · [s − s_ig]/R    of the pure fluid,
v(T,p) = n R T Z_pure(T,p)/p,        n = moles per kilogram.             (4.1)
```

These are the derivatives of one Gibbs energy, g = g_ideal mixture + n g_residual,
so T ds = dh − v dp holds exactly and an expansion creates or loses nothing.
With the residual products of the fluid, A = (∂p/∂ρ)_T/(RT) and B = (∂p/∂T)_ρ/(ρR),
c_p = c_p,ideal + nR·[c_p − c_p,ig]/R and the isentropic exponent

```
κ_s = κ_T − T v β²/c_p,   κ_T p = Z/A,   β T = B/A
⇒ n_s = (∂ ln p/∂ ln ρ)_s = ρc²/p = (A/Z)/(1 − n R B²/(A c_p)).          (4.2)
```

**Error.** Isentropic work against CoolProp's mixture model (Kunz-Wagner), with
ideal gases of Cantera's `nasa_gas.yaml`:

| gas | from–to, bar | inlet, K | (4.1) | ideal gas |
|---|---|---|---|---|
| oxygen-rich | 150–100 | 720 | +0.3 % | −3.0 % |
| oxygen-rich | 505–336 | 754 | +0.9 % | −10.8 % |
| methane-rich, equilibrium | 565–336 | 860 | +0.7 % | −12.8 % |
| methane-rich, diluted core | 565–336 | 858 | +1.0 % | −12.5 % |
| oxygen-rich | 1000–430 | 788 | +1.1 % | −17.8 % |
| methane-rich, diluted core | 1000–430 | 883 | +1.7 % | −18.8 % |

The equations are published to 1000 K (oxygen, hydrogen) and 625 K (methane), and to
80 MPa for oxygen. Above that the small departure is extrapolated; pressure needs a
declared limit, temperature ends at 1600 K. Below 1.5 critical temperatures the
gas is refused, so every isotherm that is used has one density. For a kerosene-rich
gas there is no main component; it is ideal, and its equilibrium is a poor model
(soot, unburnt vapor). It gives 900 K at r = 0.37 to 0.38. Sutton (§10.6) calls 0.33
typical of a fuel-rich preburner, without its temperature.

**Turbine.** w_t = η_t (h₁ − h_s(s₁, p_t)), and H₂ = H₁ − w_t. The turbine of an
expander uses the reference equation of the fuel itself.

**Temperature of a state.** Enthalpy and entropy rise with temperature at constant
pressure because c_p > 0, so T(h, p) and T(s, p) are single roots, found by
Brent's method.

## 5. Mass and energy: what each cycle routes where

With ṁ_o = ṁ r/(1 + r) and ṁ_f = ṁ/(1 + r):

| Cycle | burner flows | what goes to the chamber directly |
|---|---|---|
| pressure-fed | – | all |
| gas generator | φṁ at r_g, tapped behind the pumps, leaves the engine | the rest; fuel through the jacket |
| expander | all fuel through the jacket, 1 − bypass through the turbine | all oxidizer |
| oxidizer-rich staged | all oxidizer and ṁ_o/r_o fuel | other fuel through the jacket |
| fuel-rich staged | all fuel through the jacket and r_f ṁ_f oxidizer | other oxidizer |
| full flow | see below | nothing |

**Full flow.** x of the fuel goes to the oxidizer-rich burner, y of the oxidizer to
the fuel-rich one. ṁ_o − y = r_o x and y = r_f (ṁ_f − x) give

```
x = (ṁ_o − r_f ṁ_f)/(r_o − r_f),    ṁ_f − x = (r_o ṁ_f − ṁ_o)/(r_o − r_f).  (5.1)
```

Both are positive only for r_f < r < r_o. Otherwise the state is refused.

**Closed cycles.** Add the energy balances of all components between the tanks and
the nozzle. Each shaft power appears once as given and once as taken, and Q leaves the
chamber and enters the jacket. What remains is

```
ṁ H_nozzle = ṁ_o H_o,tank + ṁ_f H_f,tank.                                (5.2)
```

*A closed cycle has the specific impulse of its thrust chamber fed from the tanks,
whatever happens between.* The pumps only decide which chamber pressure is
possible. This is a check of the whole network and not an equation that is used:
the module adds up the flows that reach the injector and subtracts Q.

**Gas generator.** The exhaust leaves with its own velocity, and the chamber keeps the
pump work, which another gas paid for. With v = vacuum thrust over flow,

```
v = (1 − φ) v_c + φ v_x,      (v_c − v)/v_c = φ (1 − v_x/v_c),           (5.3)
r_c = (ṁ_o − φṁ r_g/(1 + r_g))/(ṁ_f − φṁ/(1 + r_g)).                      (5.4)
```

These are Sutton's Eqs. 11-1 to 11-5. For φ of 3 % and v_x = 0.6 v_c the loss is 1.2 %.
The exhaust expands through its own nozzle as a perfect gas with the density and
isentropic exponent it has behind the turbine. Sutton's Problem 10-5 (40 200 lbf,
210.2 s and a ratio of 3.25 in the chamber; 630 hp from 180 Btu/lbm at 58 % and a
ratio of 0.39 in the gas generator) gives r = 3.067 by hand with (5.4), against the
printed 3.07. Its specific impulse was not checked: that needs an exhaust
temperature, which is not printed.

**Performance.** p_c, r_c and H_nozzle fix the ideal shifting expansion and with it c*
and C_F,vac. Two efficiencies multiply them, and A_t = ṁ_c c*/p_c, A_e = ε A_t.

## 6. The design balance

Given: p_c, r, turbine inlet temperatures, efficiencies, losses, Q. Sought: what is
left open when one has gone through the engine once.

| Cycle | unknowns | equations | number |
|---|---|---|---|
| pressure-fed | – | – | 0 |
| gas generator (π and p_b given) | r_g, φ | T_g = limit; shaft | 2 |
| expander | p_b | shaft | 1 |
| oxidizer-rich staged | r_o, p_b | T = limit; shaft | 2 |
| fuel-rich staged | r_f, p_b | T = limit; shaft | 2 |
| full flow | r_o, r_f, p_bo, p_bf | two temperatures; two shafts | 4 |

Every other quantity is explicit. Let L, J, B, I, G be (2.1) for line, jacket, burner
injector, liquid injector and gas injector, and p_f = f p_c. Then p_t = G(p_f) for
closed cycles, and

| Cycle | oxidizer pump | fuel pump | kick pump |
|---|---|---|---|
| pressure-fed (tanks) | L I(p_f) | L J I(p_f) | – |
| gas generator | max[L I(p_f), L B(p_g)] | max[L J I(p_f), L B(p_g)] | – |
| expander | L I(p_f) | L J(p_b) | – |
| oxidizer-rich | L B(p_b) | L J I(p_f) | L B(p_b), fuel |
| fuel-rich | L I(p_f) | L J B(p_b) | L B(p_b), oxidizer |
| full flow | L B(max[p_bo, p_bf]) | max[L B(p_bo), L J B(p_bf)] | – |

The kick pump of a one-shaft staged engine lifts the minor propellant of the burner
from the main pump outlet; it is on the same shaft. A full-flow engine here has none:
each pump serves both burners at the higher of the two demands, and the surplus is
throttled. That costs the oxygen pump 10 % at a Raptor-like point, where the
fuel-rich burner has the higher pressure.

The shaft equation is Π_t/ΣΠ_p − 1 = 0, the temperature equation T/T_limit − 1 = 0.

**Demands of a full-flow engine.** The larger of two demands gives the equations a corner where
they are equal, and Newton's method can get stuck on it. So three smooth systems are used, by
which burner sets the pressures behind the pumps:

| Name | valid for | oxidizer pump | fuel pump |
|---|---|---|---|
| by fuel-rich | p_bo < p_bf | L B(p_bf) | L J B(p_bf) |
| own | between | L B(p_bo) | L J B(p_bf) |
| by oxidizer-rich | B(p_bo) > J B(p_bf) | L B(p_bo) | L B(p_bo) |

The system that holds at the start is solved first. If its solution lies where another one
holds, that one is solved, from the same start. A demand may be smaller than the other by 10⁻⁸
of itself, the error that the residuals leave. If no system agrees with its own solution, there
is no balance (`NoConsistentDemand`), which happens above the limit of §7.

**Unknowns** are ln r and ln p (ln φ): all are positive, and every value that Newton's
method may try then is. A state that a part refuses (gas too hot, no expansion,
solid propellant) returns NaN, which the solver takes as a wall and shortens its step;
the last refusal is kept as the reason if there is no solution.

**Start by hand.** One kilogram of fuel takes s kg of oxygen to burn to carbon dioxide and
water vapor and releases q = Δ_f h(fuel) − Σ m Δ_f h(product) at 298.15 K. The products need
Δ_P (J per kg of fuel) from there to T, and a kilogram of excess oxygen or fuel gas needs
Δ_o or Δ_f. The liquid in the tank has h̃ = h(tank) − h(298.15 K), which is negative, and
q_jacket is the heat a kilogram of fuel has taken up (zero for a gas generator). The heat
balances with all fuel or all oxygen burnt are linear in r:

```
oxidizer-rich:  r = (q + h̃_f − Δ_P + sΔ_o)/(Δ_o − h̃_o),
fuel-rich:      r = (Δ_f − h̃_f − q_jacket)/((q − Δ_P + Δ_f)/s + h̃_o).    (6.1)
```

The pressure ratio starts from the closed form of §7 with the ideal c_p and R of the
main component and incompressible pumps; if that has no root, from its limit. For the
expander the gas is the heated fuel at a pressure ratio of 1.6. The flow of a gas generator starts from φ = Σw_p/w_t. For methane these are within 10 % of
the solution up to 200 bar, and Newton's method needs three Jacobians. The iteration ends
when all residuals are below 10⁻¹⁰, or after a step below 10⁻⁷.
That needs double precision: with 32-bit numbers the residuals stop near 5·10⁻⁵ and the
answer is a named error of the solver.

**Kerosene.** (6.1) counts unburnt fuel as warm methane. Kerosene breaks up when it is heated,
and that takes much more heat: for 900 K (6.1) gives r = 0.17, where the equilibrium is below
200 K and has no data. While the fuel-rich gas of the start is colder than its data,
its r is multiplied by 1.25, at most up to that of the engine. Newton's method does the rest.

If this fails, or lands on the other of the two solutions of §7, the solution is
followed from a low chamber pressure. That also tells why there is none.

## 7. The highest chamber pressure

**Closed form.** One shaft lifts its own gas. Let the pumps discharge at a p_b, a > 1
from the losses, the gas have constant c_p, κ = (γ − 1)/γ = R/c_p and p_b = π p_t. Per
kilogram of gas, with ψ = ṁ_pumped/ṁ_gas:

```
ψ (a p_t π − p_tank)/(ρ η_p) = η_t c_p T (1 − π^(−κ)).
A = ψ a p_t/(ρ η_p η_t c_p T),   b = ψ p_tank/(ρ η_p η_t c_p T):
A π − b = 1 − π^(−κ).                                                    (7.1)
```

A pump on the shaft whose pressure does not grow with π adds its work to −b, so b may
be negative; it must be above −1. In x = ln π the surplus g = 1 − e^(−κx) − A e^x + b is
concave, so there are two roots, one or none. At the limit g = g′ = 0:

```
A = κ π^(−κ−1)  and (7.1)  ⇒  π^(−κ)(1 + κ) = 1 + b,
π* = [(1 + κ)/(1 + b)]^(1/κ),
A_max = κ [(1 + b)/(1 + κ)]^((1 + κ)/κ).                                 (7.2)
```

For b = 0: π* = 2.54, 2.49, 2.45 for κ = 0.15, 0.20, 0.24, and e for κ → 0. Humble's
"1.5 to 2.0 at the power limit", at times 2.5, lies just below. For b ≥ κ the gas
does nothing useful and A_max = b. Since κ c_p T = RT, the limit is, for small κ,

```
p_t,max ≈ (η_p η_t/e) (ṁ_gas/ṁ_pumped) ρ R T/a.                          (7.3)
```

This is why the flow through the turbine matters: it stands beside the temperature. A
fuel-rich staged engine with methane drives all pumps with a quarter of the
propellant, a full-flow engine each pump with its whole flow.

The smaller root lies between 0 and the summit x = ln(κ/A)/(1 + κ) of g, where Brent's
method finds it.

**The full balance.** Its solutions form a curve on which p_c rises, has a maximum
and falls. At the maximum the Jacobian in the unknowns of §6 is singular. With

```
s = Σ_turbines ln π                                                      (7.4)
```

given and ln p_c added to the unknowns the system stays regular through the maximum, because s
goes on rising there (for the exception see "Where s turns back"). Then p_c(s) is an ordinary
function. Its slope follows from the
implicit function theorem: with F(u, ln p_c) = 0 and (7.4), M y = e with

```
[ ∂F/∂u   ∂F/∂ln p_c ] [du/ds       ]   [0]
[ ∂s/∂u   ∂s/∂ln p_c ] [d ln p_c/ds ] = [1],                             (7.5)
```

and the maximum is the root of d ln p_c/ds, bracketed by the first step on which p_c
falls. The error of p_c is of second order in that of s. A positive slope marks the lower of
the two solutions, the one an engine is designed for.

*Which turbine gives out.* Let the surplus of shaft j be larger by ε_j, so that F_j = −ε_j. The
last row of M⁻¹ gives −d ln p_c/dε_j at fixed s. At the maximum p_c does not depend on s, so this is
the change of the maximum itself: Lagrange's multiplier. The shaft with the largest one is
named. (The turbine whose ln π grows fastest is not the right one: near its own limit the
fuel-rich turbine drives up the load of the other one, which then grows faster.)

*A maximum in a corner.* A full-flow path has a corner where the two demands on a pump become
equal. While the fuel-rich burner sets the pressure behind the oxygen pump, more p_bo costs the
oxygen-rich turbine nothing. Behind the corner it lifts its own gas. With the excess
e = ln p_bo − ln p_bf in place of s in (7.5), once with the system before and once with the one
behind the corner, the corner is a maximum if d ln p_c/de is positive before and negative behind.
The balance has other solutions with corners of their own at the same s. So a corner counts only if the
system before it is the one that holds at the last point of the path. For the fuel pump the
demands are equal at p_bo = B⁻¹(J(B(p_bf))) and e has the other sign.
The corner itself is found from the equations of §6 with p_bo eliminated by that relation.
When the oxygen-rich temperature rises, the limit passes from the
oxygen-rich to the fuel-rich turbine through a range where it sits in the corner. With all
efficiencies 0.5, r = 2 and 850 K in the fuel-rich gas that is from about 699.5 to 700.5 K.

*Where s turns back.* In a range of about 1 K next to it the path turns back in s at the corner, so
that no solution exists for a larger s. The path is then ended in the corner. If p_c rises up to it, the
corner is reported, otherwise the maximum shortly before. Behind the corner p_c can rise a little
above that. The fuel-rich shaft alone then bounds p_c, but for the weak coupling through the mixture
ratios: at 701 K two maxima, before and behind the corner, differ by 5·10⁻⁵ of p_c.

*Beside a corner.* The corner need not be the maximum, but it still divides the search. On
each side of it another smooth system holds: the demands are named once and kept. Continued
past the corner that system is no longer the engine, and its curve can end
there. Both sides to which p_c rises are therefore searched, each between the corner and the points of
the walk on its side with its own system, and the higher maximum counts. Corners that are
reached from the side on which each burner sets its own demand are included. There the oxygen-rich burner can begin
to set the pressure behind the fuel pump: that adds no load to the oxygen-rich turbine, which limits
p_c in this case, so the maximum lies beside such a corner. With efficiencies 0.5, r = 3.6 and 1000 K
in the fuel-rich gas the ratio of the burner pressures at the limit is 1.1229 at 816 K, 1.1215 at 817 K
and 1.109 at 818 K, with the corner near 1.12, while p_c rises evenly, from 171.73 to 171.98 and
172.24 bar.

*A bound on the pumps.* Up to the maximum the highest pressure behind a pump rises with s. Behind it it
can fall while s still rises, because p_bf falls with p_c while p_bo goes on. So the
maximum is found first, and the bound is compared with the pressure there.

The searches for a given p_c and for a bound on the pumps are divided in the same way: a corner
between the two points that enclose the goal becomes a point of its own.

*A given chamber pressure* below the maximum is found with Brent's method in s between the last
point below it and the first above it, or the maximum, then solved again at that p_c.

For a real gas the limit lies at higher pressures than (7.2) says, because Z grows
with pressure: at π of 3 to 4 and discharge pressures near 2000 bar, which no pump has
reached. So the search also takes the highest discharge pressure as a bound.

**Which cycle reaches what.** The parts of §9 (η_p = 0.74, η_t = 0.79; 772 K in
oxygen-rich and 900 K in fuel-rich gas; methane, r = 3.6), chamber pressure in bar:

| pumps up to, bar | 600 | 800 | 1000 | 1500 |
|---|---|---|---|---|
| fuel-rich staged, equilibrium gas | 208 | 237 | 257 | 282 |
| fuel-rich staged, diluted core | 225 | 262 | 289 | 329 |
| oxidizer-rich staged | 257 | 298 | 327 | 366 |
| full flow, equilibrium gas | 256 | 302 | 336 | 383 |
| full flow, diluted core | 274 | 331 | 375 | 451 |

Without a bound on the pumps the maximum (7.5) is 285 bar for the fuel-rich staged
engine with equilibrium gas and 376 bar for the oxidizer-rich one. For the others it
lies above 2000 bar behind the pumps, where the continued data end: above 344 bar
(fuel-rich, diluted core), 395 bar and 467 bar (full flow). Two conclusions:

- Against the fuel-rich staged cycle full flow gains 22 to 37 %.
- Against the oxidizer-rich staged cycle at the same oxygen-rich temperature it gains
  less, 0 to 15 % up to 1000 bar and 5 to 23 % at 1500 bar, because the oxidizer-rich cycle already sends 80 % of the propellant
  through its turbine and need not lift its main fuel flow to the burner pressure. At
  300 bar its pumps take 95 kW for 1 kg/s and those of full flow 107 kW (94 kW with a
  diluted core). What full flow buys there is cooler gas at a lower pressure ratio: at 300
  bar its two turbines may both be about 80 K cooler (at least 100 K with a diluted
  core) before its oxygen pump needs the 814 bar of the oxidizer-rich engine; its fuel pump
  then needs 930 bar. Each gas also
  drives the pump of its own kind, so no seal keeps fuel from oxidizer-rich gas. The model
  does not calculate that advantage.

A gas generator engine has no such limit: its gas expands to a low pressure whatever p_c
is. φ grows with p_c and the loss with it.

## 8. The same hardware with other efficiencies

The design balance fixes temperatures and lets the hardware follow. A real engine is
the reverse. Freeze at the design point:

- the throat area A_t = ṁ_c c*/p_c;
- the resistance K = Δp ρ/ṁ² of each line, with the mean density ρ̄ of the pump before it
  (for the injector of turbine gas the density behind the turbine). For the jacket this
  leaves out that hot fuel is thinner;
- the area of the first nozzle row of each turbine, from `turbine_nozzle_area`. The gas
  flows there as a perfect gas with constants p/(ρT) and γ = n_s, which is exact for a gas
  with p v^n constant, because dh = v dp;
- each pump wheel: h_s − h_in = (design value)·H(N/N_d, ṁ/ṁ_d), H the head curve of
  `Turbopumps.md`. The liquid at the inlet does not change, so flow ratios are volume
  ratios;
- the throat of a turbine exhaust nozzle.

Efficiencies stay as they are given: pumps and turbines are designed near their best
point, where efficiency is stationary, so its change is of second order.

| Cycle | free | conditions |
|---|---|---|
| full flow | ṁ, p_c, r, 2 p_d, 2 (p_b, p_t, r_b), 2 N = 13 | throat, 4 lines, 2 gas injectors, 2 turbine nozzles, 2 pumps, 2 shafts = 13 |
| staged | ṁ, p_c, r, 2 p_d, p_b, p_t, r_b, p_kick, N = 10 | throat, 3 lines, gas injector, turbine nozzle, 3 pumps, shaft = 10 |
| gas generator | ṁ, p_c, r, 2 p_d, p_b, p_t, r_g, φ, N = 10 | throat, 4 lines, turbine nozzle, exhaust throat, 2 pumps, shaft = 10 |
| expander | ṁ, p_c, r, 2 p_d, p_b, p_t, N = 8 | throat, 2 lines, gas injector, turbine nozzle, 2 pumps, shaft = 8 |

Each condition is a ratio to its design value less one, C(x, e) = 0 with x the logarithms
and e the logarithm of an efficiency. For a result R(x, e),

```
dR/de = ∂R/∂e − (∂R/∂x)·(∂C/∂x)^(−1)·∂C/∂e.                              (8.1)
```

All derivatives are central differences with a step of 10⁻⁴ in the logarithm, one matrix
serves all parameters, and a test solves C = 0 again for a finite change. A design at the
limit of §7 is still regular here, since the temperature is free.

For the engine of §9 at 326.5 bar, in % for a change of 1 %:

| | thrust | specific impulse | p_c | r | T oxygen-rich | T fuel-rich |
|---|---|---|---|---|---|---|
| oxygen pump | 0.54 | −0.02 | 0.49 | 0.43 | −0.40 | 0.29 |
| fuel pump | 0.44 | 0.02 | 0.50 | −0.48 | 0.41 | −0.28 |
| oxygen-rich turbine | 0.62 | −0.02 | 0.57 | 0.47 | −0.34 | 0.34 |
| fuel-rich turbine | 0.47 | 0.02 | 0.54 | −0.50 | 0.45 | −0.25 |
| c* | −0.05 | 1.00 | −0.05 | −0.02 | −0.05 | −0.10 |

A better pump on one side of a full-flow engine pulls the mixture to that side: its own gas
gets cooler and the gas of the other side hotter. An engine needs a control for that, here
none is modeled.

## 9. Engines with public data

**RD-170 and RD-120** (Sutton Table 11-3; kerosene, oxidizer-rich, one shaft). With the
printed pressures, flows and efficiencies:

| | RD-170 printed | model | RD-120 printed | model |
|---|---|---|---|---|
| turbine inlet, K | 772 | 744 | 735 | 732 |
| oxygen pumps, metric hp | 175 600 | 167 600 | 11 210 | 10 320 |
| fuel pumps | 77 760 | 82 500 | 6 145 | 6 510 |
| turbine | 257 360 | 259 400 | 17 588 | 18 600 |
| turbine over all pump power | 1.016 | 1.034 | 1.013 | 1.106 |

In the last row the model adds the second stage for the preburner fuel (700 hp for the
RD-170), which the printed fuel pump may include. The ideal gas gives 234 200 hp for the
RD-170, 9 % too little. The printed pump powers include boost pumps, whose split is not
printed. The model's temperature follows from the printed mixture ratio 54.3; 772 K belongs
to 51.8. The data do not say why: warmer propellants at the burner would do it. With the RD-170's losses the
balance needs π = 1.75, against 1.94: near the limit a surplus of 3 % in power is a tenth
in pressure.

**RS-68** (Sutton Fig. 6-9a and Table 11-2; hydrogen, gas generator). The chamber has a ratio
of 6.74 and the engine 6.0. With r_g = 0.90 from 900 K, (5.4) gives φ = 3.4 %. The exhaust
nozzle of the model gives 243 to 254 s, and (5.3) then turns the printed 415 s of the chamber
into 409.1 to 409.5 s; printed are 409 s. The balance itself asks for φ = 1.6 to 1.8 % with η_t = 0.6 to 0.7 and
a pressure ratio of 20; the RS-68 was built to be cheap and simple, and its turbine
efficiency is not printed.

**Humble §5.5** (kerosene, pressure-fed, 7 bar): tank pressures 930.5 and 947.1 kPa with his
dynamic pressures added; c* 1767 against 1759 m/s; throat area within 1 %. His 337 s come
from a constant heat capacity ratio and a nozzle efficiency of 0.98, which this chamber gas
reproduces within 1 %; the shifting expansion gives 362 s.

**An engine of the size of Raptor.** Public (addresses in §13): 250 tf at sea level, exit
1.30 m, r = 3.6, 350 s. Estimated from public numbers: p_c = 326.5 bar, scaled from the test
at 350 bar and 269 tf; ε = 31.5. Nothing is public about its pumps, turbines and burners. The
assumptions:

| Assumption | Value | Source |
|---|---|---|
| pump and turbine efficiency | 0.74, 0.79 | RD-170, the nearest published engine |
| oxygen-rich gas | 772 K | RD-170 |
| fuel-rich gas | 900 K | lower end of Sutton's usual range, §10.6 |
| jacket, burner injectors | 0.15, 0.20 | Humble Eqs. 5.19, 5.20, taken as shares of the pressure behind the part (§2) |
| lines | 50 kPa | Humble Eq. 5.18, valves not in it |
| main injector, face | 0.15, 0.98 | gas–gas case of `ThrustChamberAndInjector.md` |
| jacket heat | 60 kJ/kg of propellant | **estimate** |
| tanks | 70 K, 95 K, 4 bar | **estimates**; densities fit the public loads |
| c* efficiency | 0.986 | NASA environmental assessment of 2019 |
| nozzle efficiency | result: 0.970 | from the public 350 s |

Results at 326.5 bar, for the two descriptions of the fuel-rich gas:

| | equilibrium | diluted core |
|---|---|---|
| r_o, r_f | 57.5, 0.221 | 56.7, 0.336 |
| burners oxygen-rich, fuel-rich, bar | 616, 679 | 580, 568 |
| turbine pressure ratios | 1.67, 1.85 | 1.57, 1.54 |
| pumps oxygen, methane, bar | 816, 938 | 696, 784 |
| pump powers, MW | 51, 45 | 44, 37 |
| flow, kg/s; throat, m²; exit, m | 753; 0.0421; 1.299 | the same |

The chemistry of the fuel-rich preburner alone moves the pump pressures by 15 to 20 %. The
other assumptions, equilibrium gas, oxygen and methane pump in bar (816 and 938):

| change | result | change | result |
|---|---|---|---|
| η_p 0.70 / 0.80 | 901, 1036 / 741, 852 | burner injector 0.10 | 674, 775 |
| η_t 0.74 / 0.84 | 920, 1058 / 754, 867 | jacket 0.10 | 770, 847 |
| fuel-rich gas 850 / 950 K | 936, 1077 / 743, 855 | main injector 0.10 | 743, 854 |
| oxygen-rich gas 700 / 822 K | 808, 929 / 821, 944 | jacket heat 0 / 120 kJ/kg | 801, 921 / 831, 956 |
| boiling propellants | 878, 1010 | | |

**The reading of Humble's shares matters as much as the chemistry.** With 0.15 and 0.20 of the
*chamber* pressure for the jacket and the burner injectors, as his equations are printed, the pumps
reach 648 and 697 bar with equilibrium gas and 616 and 639 bar with a diluted core: 11 to 26 %
less than in the table. The RD-170 has 614 behind its oxygen pump for 546 in its preburner
(kg/cm², Table 11-3), a share of 0.12 of the burner pressure or 0.27 of the chamber pressure, valve
and line included. So neither reading is excluded, and the agreement below is not evidence for
the first one.

What else is public:

- "about 800 atmosphere, hot, oxygen-rich turbopump" (2018), 811 bar: 816 or 696 here.
- 1000 bar or more behind the pumps at 350 bar (DLR): 963 and 1108 here.
- Raptor 2 at 300 bar, an amateur estimate: 696 and 886 bar; burners 611 bar at 760 and
  860 K. Here 687 and 789 bar, burners 524 and 572 bar, at 772 and 900 K. Its oxygen pump
  power of 31 MW leaves no room for losses: 536 kg/s to 696 bar take 29 to 31 MW with an
  ideal pump, for oxygen of 70 to 90 K.
- 750 kg/s from the FAA's carbon dioxide rate: 753 here.

So the balance closes with the parts of the RD-170, and the public remarks fit. That does not
show that a Raptor has these numbers.

**An independent program** (CoolProp 8.1.0 for liquids and residuals, Cantera 3.2.0 for
the equilibrium, SciPy's `fsolve`; no shared code) solves the same equations at 100, 300 and
326.5 bar for both descriptions. All mixture ratios, pressures, powers and temperatures
agree within 7·10⁻⁴; the largest difference is that of r_f at 100 bar. At 326.5 bar, where a test
holds the numbers, it is 3·10⁻⁴.

## 10. The engine of a flight simulation

`FlightEngine` has one gas with constant γ. Thrust and flow in vacuum are kept:

```
c*  = p_c A_t/ṁ,
γ   : C_F,vac(γ, ε) = ideal shifting C_F,vac   (`heat_capacity_ratio_for_thrust`),
η_F = F_vac/(p_c A_t C_F,vac(γ, ε)).                                     (10.1)
```

If no γ exists (ε < 2, for example) that is an error. The exit pressure is then not that of the
real expansion (`NozzlePerformance.md` §6.6). For a gas generator engine F_vac and ṁ are those
of the whole engine, and the force p_a A_x on the exhaust nozzle is missing in flight.
Throttle range, time constant and separation law are inputs: a steady balance does not
know them.

A throttle of `FlightEngine` is a share of the chamber pressure. Vacuum thrust is proportional to
it and the force of the air on the exit is not, so a share f of the thrust against p_a needs

```
p_c/p_c,design = (f F(p_a) + p_a A_e)/F_vac,                              (10.2)
```

with A_e of both nozzles, as long as they flow full. The lowest demonstrated Raptor thrust, 40 %
at sea level, is 43 % of the chamber pressure.

For §9, sea level and vacuum version: γ = 1.131 and 1.136, η_F = 0.970 and 0.984, A_t = 0.0421 and
0.0410 m². The vacuum engine uses the estimate of 375 s; its exit then is 2.27 m, against
the public 2.30 m.

## 11. Tests that follow

*Conservation.* In every component of every cycle: mass and oxidizer to round-off, energy to
10⁻⁹ of the shaft power; all shaft powers add to zero; tanks and nozzles exchange the same
energy. (5.2): all closed cycles have the specific impulse of a chamber calculated alone.
*Turbine gas.* T ds = dh − v dp in three directions; n_s against (ln p/ln ρ) on an isentrope; the
pure component is the fluid; low pressure is ideal; work against the mixture model.
*Limits.* No losses: pump discharge = burner pressure, constant entropy in turbines. Small p_c:
ln π tends to that of (7.1). b ≥ κ. κ → 0: π* → e.
*The limit.* (7.2) against a scan; the surplus at the found maximum is stationary in p_b and
negative on both sides; just above it `PowerLimit`, just below a balance; the same in the corner, where
the burners have equal pressures, and on both sides of its range; a bound just below the end of the data.
*Trends.* Better parts and hotter gas lower the pump pressure; order of the cycles; signs of the
influence coefficients; on one shaft the turbine counts as much as all pumps together, to 8 %.
*Proportionality.* Powers and areas scale with thrust.
*Gas generator.* (5.3), and φ against a hand calculation with constant properties, to 8 %.
*Influence.* (8.1) against new solutions of C = 0.
*Refusals.* Every constructor argument; a gas generator below the tank pressure, or that takes more fuel
than there is; gas too hot; data ended; frozen fuel; two phases; r outside
(r_f, r_o); expander above its temperature.
*Checks from outside.* The independent program; the engines of §9.
*By other routes* (C++). The pump pressures of §6 written down again, and the balance found by
eliminating one unknown after the other; the limit as the sign change of the largest surplus; pump and
turbine work as ∫ v dp; many small ideal pumps or turbines as one, and the reheat of many real
turbines; the exhaust nozzle from the Mach number; Sutton's Problem 10-5 through the mass balance.
*Golden vectors.* `cycle_{shaft, pump, turbine, balance, limit, corner, influence, raptor}.tsv`;
the tolerances and their reasons are in `golden_tests.rs`.

## 12. Interface

Errors carry their values; nothing returns a number in place of a state that a module
refuses. T is the scalar type.

- `components`: `Efficiencies {oxidizer_pump, fuel_pump, kick_pump, oxidizer_rich_turbine,
  fuel_rich_turbine}`, all in (0, 1]; `PressureLoss {fraction, constant}`,
  `inlet_pressure(outlet)` = (2.1); `PressureLosses {line, jacket, preburner_injector,
  liquid_injector, gas_injector, face_pressure_ratio}`; `JacketHeat {per_propellant,
  reference_chamber_pressure}`, `at(p_c)` = (2.2).
- `propellant_feed`: `PropellantFeed::new(fluid, datum stream, species or none, T, p)`,
  `of_species(fluid, species, T, p)`, `continued_to(p)`; `pump(flow, outlet pressure,
  efficiency)`, `second_pump(H, inlet pressure, flow, outlet pressure, efficiency)`, idle if
  the outlet pressure is not above the inlet pressure; `PumpDuty {mass_flow,
  inlet_pressure, outlet_pressure, isentropic_work, specific_work}`.
- `turbine_gas`: `MainComponent::new(equation, highest pressure)`; `GasModel {chemistry,
  main_component}`; `TurbineGas::{at(T, p), at_enthalpy(H, p), at_entropy(s, p),
  expand(inlet, outlet pressure, efficiency)}`; `GasPoint {temperature, pressure, density,
  specific_enthalpy, specific_entropy, isentropic_exponent}`.
  Density: from the ideal value in steps of 1.2, at most 12, until the pressure is
  enclosed, then Brent to 4 ε. Temperature: Brent between max(1.5 T_crit, start of the
  table) and 1600 K, in units of 1600 K, to 4 ε.
- `engine`: `Cycle` (in C++ `EngineCycle`, because the namespace is `Cycle`), `EngineSpecification`, `Engine::new`; `evaluate(OperatingPoint)` goes through
  §3 to §5 once; `performance(state)`; `chamber_stream(state)`. `TurbineDuty::surplus()` is the
  shaft equation.
- `network(engine, state)`: stations and components. The turbine of an expander starts at the
  jacket outlet. A liquid station has a temperature or the reason it has none.
- `design_balance(engine, p_c)`: §6 for 1 kg/s. Order of the unknowns: gas generator (ln r_g,
  ln φ); expander (ln p_b); staged (ln r_b, ln p_b); full flow (ln r_o, ln r_f, ln p_bo, ln p_bf).
  Order of the residuals: temperatures, then shafts, oxidizer-rich first. The solution
  is taken if d ln p_c/ds > 0, else the path of §7 is followed to p_c.
  `required_tank_pressures(engine, p_c)`; `sized_for_thrust(engine, state, thrust, p_a)`.
- `shaft_limit`: `ClosedShaft::new(κ, b)`; `surplus(A, π)`, `pressure_ratio_at_limit()`,
  `largest_loading()`, `pressure_ratio(A)`, none above the limit.
- `highest_chamber_pressure(engine, highest discharge pressure or none)`: enter at 3 MPa (or lower, if
  the goal is), and at a half, a quarter and an eighth of that if there is no solution or a pump
  is already above the bound; a bound below all of these is `InvalidInput`; s grows by 0.6 s,
  at most 0.25 per turbine; each point is predicted on the line through the last two. Where a point is
  refused, a corner is looked for within the step. If it is a maximum the path ends there; if not, the step
  is halved, down to 1/64 of a full one, and stays short; with the shortest step the path ends in the
  corner if there is one. At most 60 steps. Every later solution starts on the straight line
  between the points around it. Differences for (7.5) are central with 10⁻⁵, with the demands of the middle
  point; Brent in s to 10⁻⁵ between the last point and the third last, or on each side of a
  corner between them. If the pumps at the maximum are above the
  bound, or the walk reached it before, Brent in s to 10⁻¹⁰ finds where they meet it. Data that end before are `DataEndBelowLimit`
  with the pressure reached.
- `fixed_hardware`: `FixedHardware::new(engine, state, HardwareModel {turbine_stage,
  turbine_stage_count, pump})`; `influence_coefficients()`; `respond(parameter, factor)`, Newton
  to 10⁻⁹.
- `flight_engine(state, performance, ThrottleBehavior)`;
  `Performance::throttle_at_thrust_fraction(f, p_a)` = (10.2).
- `raptor_class`: `RAPTOR_2`, `RAPTOR_3`, `RAPTOR_3_VACUUM`, `Assumptions::sourced(chemistry)`,
  `MethaneAndOxygen::{new, specification, balance}`.

## 13. Constants, estimates and public sources

| Constant | Value | Source |
|---|---|---|
| exponent of the jacket heat | −0.2 | Bartz, Sutton Eq. 8-22, for one throat |
| lowest gas temperature | 1.5 T_crit | chosen: isotherms without a bend |
| highest gas temperature | 1600 K | chosen: above cooled turbines, Sutton §10.6 |
| points of the continuation | 0.1 p₀ apart | chosen, tested |
| first π for an expander estimate | 1.6 | chosen, inside Humble's 1.5 to 2.0 |
| enrichment of a start that is too cold | 1.25 | chosen, §6 |
| tolerances and path steps | §6, §7, §12 | chosen; reasons at their definitions |

Accessed 2026-12-25:

- *Introducing Starship V3*, SpaceX: https://www.spacex.com/updates#starship-v3 (250 tf, 275 tf, 230 tf; 1.3 m, 2.3 m)
- Raptor 3 (sea level variant), SpaceX, 2024: https://x.com/SpaceX/status/1819772716339339664 (350 s)
- 350 bar with 269 tf, 2023: https://x.com/elonmusk/status/1657249739925258240
- about 800 atmosphere, 2018: https://x.com/elonmusk/status/1008385171744174080
- 225 to 90 tons of thrust, 2020: https://x.com/elonmusk/status/1295553672454311941
- *Final Environmental Assessment for the SpaceX Starship and Super Heavy Launch Vehicle at KSC*, NASA, 2019 (plume analysis with a c* efficiency of 0.986): https://netspublic.grc.nasa.gov/main/20190919_Final_EA_SpaceX_Starship.pdf
- *Final Programmatic Environmental Assessment*, FAA, 2022 (r = 3.6), and its Appendix G (exit of Raptor 2): https://www.faa.gov/sites/faa.gov/files/2022-06/PEA_for_SpaceX_Starship_Super_Heavy_at_Boca_Chica_FINAL.pdf, https://www.faa.gov/sites/faa.gov/files/2022-06/AppendixG_ExhaustPlumeCalculations.pdf
- *Final Environmental Impact Statement, LC-39A*, Appendix C.2, FAA, 2026 (447.4 kg/s of CO₂ an engine): https://www.faa.gov/space/stakeholder_engagement/spacex_starship_ksc/SpaceX-SSH-LC-39A-Final-EIS-Volume-II-AppC2-Air-Quality-Info-Part1.pdf
- Herberhold et al., *Comparison of SpaceX's Starship with winged heavy-lift launcher options for Europe*, CEAS Space Journal, 2025, doi 10.1007/s12567-025-00625-8: https://elib.dlr.de/214509/1/s12567-025-00625-8.pdf
- *Raptor 2 Full Flow Staged Combustion Cycle Estimate* (amateur diagram, CC BY-SA 4.0): https://commons.wikimedia.org/wiki/File:Raptor_2_Full_Flow_Staged_Combustion_Cycle_Estimate.svg
