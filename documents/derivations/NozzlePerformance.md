# Nozzle performance and the flight engine, from first principles

**Serves:** the thrust and mass flow of a liquid rocket engine from sea level
to vacuum, throttled, over-expanded or shut down; and the size and shape of the
bell that produces them. The flight simulation calls one function,
`engine_output`, thousands of times in parallel, so the expensive roots are
solved once, when the engine is built.
**Builds on:** `documents/notes/topics/nozzle.tex`, which derives the static and
stagnation relations, the area–Mach relation, its two branches and the ideal
thrust, and `SolidRocketMotorGasGenerator.md` §4–5. The area–Mach relation, its
supersonic root, the flow function Γ and the critical pressure ratio are reused
from `solid_rocket_motor`, not written again.
**Modules:** Rust `cosmos_propulsion::liquid_engine::{nozzle, flight_engine}`,
C++ `Propulsion/LiquidRocketEngine/Nozzle/` and
`Propulsion/LiquidRocketEngine/FlightEngine.h`, golden vectors
`Cosmos/Rust/golden/nozzle_<table>.tsv`.

Page numbers are printed folios. Sutton = *Rocket Propulsion Elements*, 9th
edition; Humble = *Space Propulsion Analysis and Design*. Web sources carry a
letter, [A] to [H], and are listed in §9.

## 0. What each source contributes

| Source | What this model takes from it |
|---|---|
| **Sutton ch. 3** | Critical pressure ratio Eq. 3-20 (pp. 57–58); choked flow Eq. 3-24 and the area–pressure relation Eq. 3-25 (p. 59); thrust coefficient Eq. 3-30 (p. 62); c* Eq. 3-32 (p. 63); the four expansion regimes and the 10 to 40 % separation range (p. 68); the equivalent smaller nozzle (p. 69); divergence factor Eq. 3-34 (p. 75); bell data, Fig. 3-13 and Table 3-3 (pp. 77–78); correction factors Eq. 3-40 (pp. 85–88) |
| **Sutton ch. 8, App. 3** | A sample bell of 80 % length (§8.9, pp. 328–335); the summary of the ideal equations (pp. 749–750), used as a check list |
| **Humble ch. 3** | The same relations in M, Eqs. 3.95 and 3.100 (pp. 101–102), 3.129 (p. 112), 3.132 and 3.133 (p. 113); maximum thrust at p_e = p_a (p. 113); separated thrust from the pressure at the separation point (p. 115); the divergence integral, Eqs. 3.141–3.151 (pp. 118–119); a worked helium thruster (pp. 141–145) |
| **Humble ch. 5** | Isp with losses, Eq. 5.11 (p. 206); cone length Eq. 5.41, the parabolic bell and its throat radii (p. 224); a case study (pp. 282–287) |
| **Schmucker** [A] | A separation law in the local Mach number, Eq. 11 (p. 38), and what a multidimensional field does to the wall pressure of the Space Shuttle Main Engine (pp. 5–6, 48) |
| **Stark** [B] | The separation law p_s/p_a = 1/M_s, Eq. 5.1 (p. 111), its range (pp. 113, 122–123) and the comparison of all common laws (Table 5.1, p. 119) |
| **Östlund** [C] | An independent statement of the Summerfield, Kalt–Badal and Schmucker laws (p. 42), used to check the scans; the canted parabola and the shock it makes (pp. 11–12) |
| **NASA SP-8120** [D] | Throat radii (pp. 11, 65), percent bell (p. 12), the canted parabola and its loss (pp. 15, 67), the margin on separation (p. 68) |
| **NASA SP-8039** [E] | The source-flow derivation of the divergence factor (pp. 30–31), its extension to a contoured nozzle, Eq. 31 (p. 32), and a chart of separated thrust after Kalt and Badal, Fig. 14 (p. 32) |
| **NASA TM-105176** [F] | An independent statement that the divergence factor belongs to the momentum term alone |
| **Plume report for the FAA** [G] | Public dimensions, chamber pressure and specific impulse of the 2019 Raptor booster engine |

Where the books disagree is collected in §12.

## 1. System, symbols, assumptions

Gas leaves a chamber at stagnation pressure p_c and temperature T_0, passes a
throat of area A_t and leaves a divergent section through an exit of area A_e
into surroundings at static pressure p_a.

| Symbol | Meaning | Unit |
|---|---|---|
| γ | ratio of specific heats, constant through the expansion | – |
| R | specific gas constant | J/(kg K) |
| M, M_e, M_s | Mach number; at the exit; at the separation station | – |
| ε = A/A_t | area ratio; ε_e at the exit, ε_s at separation | – |
| T(M) = 1 + (γ−1)M²/2 | stagnation to static temperature | – |
| π(M) = p/p_c | static to stagnation pressure; π_e, π_s | – |
| π* | critical pressure ratio, π(1) | – |
| r = p_a/p_c | ambient pressure ratio | – |
| Γ | flow function | – |
| c* | characteristic velocity | m/s |
| C_F = F/(p_c A_t) | thrust coefficient | – |
| C_m, C_v | ideal momentum and ideal vacuum thrust coefficients | – |
| λ | momentum factor: delivered over ideal axial momentum flux | – |
| η | delivered over ideal *vacuum* thrust coefficient | – |
| κ, m | separation law p_s/p_a = κ M_s^(−m) | – |
| τ_c | first-order lag of the chamber pressure | s |

Assumptions, each used where it is named:

- **N1.** Quasi-steady. A gas particle crosses the nozzle in about a
  millisecond, which is short against the throttle and the flight.
- **N2.** A calorically perfect gas with one *effective* γ. §6.6 measures what
  this costs for oxygen and methane.
- **N3.** Quasi-one-dimensional: one state per cross-section. §3 replaces it by
  a spherical source flow to find the divergence loss.
- **N4.** Isentropic from the chamber to the exit or to the separation station.
- **N5.** p_c is the stagnation pressure at the nozzle entrance. The pressure at
  the injector face is a different number, above or below p_c: the gas gains
  speed in a chamber of finite width, which costs stagnation pressure (Sutton
  pp. 57–58), and brings momentum of its own through the injector. The contract
  leaves that difference to the thrust chamber.
- **N6.** Beyond a separation station the wall carries the ambient pressure.
- **N7.** When the throat is not choked, the jet leaves the wall at the throat,
  so nothing is recovered in the bell.
- **N8.** c*, γ and λ do not change with p_c. The mixture ratio is fixed.

## 2. One-dimensional expansion

### 2.1 Pressure, Mach number, area

`nozzle.tex` derives, from energy and constant entropy,

    π(M) = T^(−γ/(γ−1)),        ε(M) = (1/M) [2T/(γ+1)]^((γ+1)/(2(γ−1))).

ε has its minimum 1 at M = 1 and one supersonic root for each ε > 1
(Humble Eq. 3.100). π(M) inverts in closed form:

    M(π) = √{ (2/(γ−1)) [π^(−(γ−1)/γ) − 1] }.                            (2.1)

Eliminating M gives the closed form the book prints as Sutton Eq. 3-25,

    1/ε = ((γ+1)/2)^(1/(γ−1)) π^(1/γ) √{ ((γ+1)/(γ−1)) [1 − π^((γ−1)/γ)] }.

So area from pressure needs no root; pressure from area does.

Two logarithmic derivatives are needed later. Euler's equation dp = −ρv dv with
ρv² = γpM² gives d ln p = −γM² d ln v. The area–velocity relation
(Humble Eq. 3.108) gives d ln A = (M² − 1) d ln v. Hence

    d ln π / d ln ε = −γM²/(M² − 1).                                     (2.2)

### 2.2 Mass flow and c*

At a choked throat, with Γ = √γ (2/(γ+1))^((γ+1)/(2(γ−1))),

    ṁ = p_c A_t Γ/√(R T_0) = p_c A_t / c*,      c* = √(R T_0)/Γ

(Sutton Eqs. 3-24, 3-32; Humble Eqs. 3.130–3.133).

### 2.3 Thrust coefficient

Balance axial momentum over the engine's interior and exit plane:
F = ṁ v_e + (p_e − p_a) A_e. For a perfect gas ρv² = γpM², so
ṁ v_e = ρ_e v_e² A_e = γ M_e² p_e A_e. Divide by p_c A_t:

    C_m = γ M_e² π_e ε,                                                  (2.3)
    C_v = C_m + π_e ε = (1 + γM_e²) π_e ε,                               (2.4)
    C_F = C_m + (π_e − r) ε = C_v − r ε.                                 (2.5)

The books print the first term from the exit velocity,
v_e² = (2γ/(γ−1)) R T_0 [1 − π_e^((γ−1)/γ)]. Since ṁ v_e/(p_c A_t) = v_e/c*,

    C_m = Γ √{ (2γ/(γ−1)) [1 − π_e^((γ−1)/γ)] },                         (2.6)

which is the radical of Sutton Eq. 3-30 and Humble Eq. 3.129 because
Γ² = γ (2/(γ+1))^((γ+1)/(γ−1)). The code uses (2.3) and (2.4): they need π and
ε only, which the separated nozzle needs too. The equality of (2.3) and (2.6) is
a test.

### 2.4 The wall pushes: dC_v/dε = π

Lengthen the nozzle by a ring of area dA. In vacuum the added wall feels the
pressure p, whose axial force is p dA. The momentum form agrees:

    d(ρv² A + pA) = ρvA dv + A dp + p dA = p dA,   because dp = −ρv dv.

So

    dC_v/dε = π(ε),     C_v(ε) = C_v(1) + ∫₁^ε π dε',                    (2.7)
    ∂C_F/∂ε |_r = π(ε) − r.                                              (2.8)

C_F is stationary where p_e = p_a. By (2.2) π falls with ε on the supersonic
branch, so the second derivative is negative and the point is a maximum. This is
the optimum expansion of Sutton (pp. 62–63) and Humble (p. 113), and it needs no
root: put π = r in (2.1). At r = π* this is M = 1 and ε = 1, and rounding can
give a little less for either; the code holds both at 1.

### 2.5 Limits

- ε = 1: M = 1, C_v = (1 + γ) π* with π* = (2/(γ+1))^(γ/(γ−1)).
- ε → ∞: π → 0 and (2.6) gives C_v → Γ √(2γ/(γ−1)), which is 2.24658 for
  γ = 1.2.

### 2.6 Specific impulse

    I_sp = F/(ṁ g_0) = C_F c*/g_0,     g_0 = 9.80665 m/s² by definition.

### 2.7 The unchoked nozzle

For r > π* the throat is subsonic. By N7 its static pressure is p_a. Then
ρ_t = ρ_0 r^(1/γ), and with the velocity of Sutton Eq. 3-16,

    X = v_t²/(R T_0) = (2γ/(γ−1)) [1 − r^((γ−1)/γ)],                     (2.9)
    ṁ/(p_c A_t/c*) = r^(1/γ) √X / Γ,                                     (2.10)
    F/(p_c A_t) = ρ_t v_t²/p_c = r^(1/γ) X.                              (2.11)

At r = π*, 1 − r^((γ−1)/γ) = (γ−1)/(γ+1) and r^(1/γ) = π*(γ+1)/2, so (2.10) is 1
and (2.11) is γπ*, the choked value C_v(1) − π*. At r = 1 both vanish. Just
below it X is 2(1 − r) and the jet is Bernoulli's: thrust 2(p_c − p_a)A_t, mass
flow A_t √(2ρ(p_c − p_a)) with ρ = p_c/(Γc*)².

*Keep the factor X.* Multiplied out, (2.10) is the root of
r^(2/γ) − r^((γ+1)/γ), the form in `SolidRocketMotorGasGenerator.md` §4. Near
r = 1 the two powers agree to the last digits, and a power function that is off
by one unit can make their difference negative and its root a NaN. X is one
minus a single power; the code holds it at 0 should it round below.

N7 is an approximation. A gentle diffuser would recover pressure and keep the
throat choked up to the subsonic root of ε, close to r = 1. A bell opens at 25°
to 40°, where a subsonic stream does not follow the wall. The regime matters
only for p_c < p_a/π*, about 1.8 p_a, during start and shutdown.

## 3. Divergence

### 3.1 The cone

Let the exit flow of a cone of half-angle α come from a point source: on the
spherical cap of radius ϱ around the apex the speed v′, density ρ′ and pressure
p′ are uniform and the velocity is radial. With the polar angle φ,
dS = 2πϱ² sin φ dφ, and

    S = 2πϱ²(1 − cos α),     A_e = π(ϱ sin α)²,
    A_e/S = sin²α/(2(1 − cos α)) = (1 + cos α)/2.

The axial momentum through the cap is

    ∫ρ′v′ (v′ cos φ) dS = ρ′v′² 2πϱ² ∫₀^α sin φ cos φ dφ = ρ′v′² π ϱ² sin²α
                        = ρ′v′² A_e = (A_e/S) ṁ v′,

because ṁ = ρ′v′S. With

    λ = (1 + cos α)/2                                                    (3.1)

(Sutton Eq. 3-34, Humble Eq. 3.151) and the pressure force
∫(p′ − p_a) cos φ dS = (p′ − p_a) A_e, exactly,

    F = λ ṁ v′ + (p′ − p_a) A_e.                                         (3.2)

**The factor belongs to the momentum term and to nothing else.** The pressure
acts on the projected area A_e.

### 3.2 What the usual formula neglects

In (3.2) the primed state belongs to the area ratio of the cap, S/A_t = ε/λ, not
to ε. So the vacuum coefficient of the source flow is exactly

    C_v,cone = (1 + γM′²) π′ ε = λ C_v(ε/λ),   M′ = M(ε/λ),              (3.3)

while the usual formula, and this library, take λ C_m(ε) + π_e ε. Expand (3.3)
in δ = 1 − λ with (2.7) and (2.2): the first-order terms agree, and

    C_v,cone − [λ C_m + π_e ε] = −½ π_e ε (γM_e²/(M_e² − 1)) δ² + O(δ³). (3.4)

For γ = 1.2, ε = 34.34, α = 15° this is −1.6e−5, one part in 10⁵. So the planar
exit state may be used, and (3.4) is a test of the whole chain.

### 3.3 The bell

A bell has no source point. SP-8039 Eq. 31 [E, p. 32] averages two angles, α of
the inscribed cone, tan α = (r_e − r_t)/L, and the lip angle θ_e:

    λ = ½ [1 + cos((α + θ_e)/2)].                                        (3.5)

It is empirical. It reduces to (3.1) when θ_e = α. Against the correction
factors Sutton reads from method-of-characteristics charts (Table 3-3, p. 78),
with tan α = tan 15°/L_f:

| length fraction, ε, θ_e | (3.5) | Sutton |
|---|---|---|
| 0.8, 10, 10° | 0.9846 | 0.985 |
| 0.8, 25, 8° | 0.9867 | 0.987 |
| 0.8, 50, 7.5° | 0.9872 | 0.988 |
| 0.6, 10, 14° | 0.9727 | 0.961 |
| 0.6, 25, 17° | 0.9682 | 0.968 |
| 0.6, 50, 18° | 0.9667 | 0.974 |

So (3.5) holds to 0.001 for an 80 % bell and only to 0.012 for a 60 % bell,
where even its trend with ε is wrong. Use it for bells of about 80 %.

### 3.4 Friction

Not modeled. Sutton gives a range (0.5 to 1.5 % of the exhaust velocity, p. 81).
SP-8120 [D, p. 14] gives the viscous loss only as a chart against p_c D_t, which
is not a formula to code. A measured or computed loss enters through λ or η.

## 4. Flow separation

### 4.1 Laws

An over-expanded stream detaches where the wall pressure has fallen far enough
below ambient. Every law here gives p_s/p_a at the separation station:

| Law | p_s/p_a | Basis |
|---|---|---|
| Summerfield | 0.4 | p_c/p_a about 15 to 20 [A, Eq. 7, p. 37]; a range of 0.34 to 0.41 at M 2.8 to 3.4 [B, Table 5.1] |
| Sutton | 0.1 to 0.4 | a range, p. 68 |
| Humble | 1/2.75 = 0.364 | a rule of thumb between 1/2.5 and 1/3, p. 115 |
| Schmucker | (1.88 M_s − 1)^(−0.64) | drawn through averaged data, M 2.9 to 4.7 [A, Eq. 11 and Fig. 25, p. 38] |
| Stark | 1/M_s | turbulent separation in bells above wall Mach 2.5, for every γ tested; older data for bells and for cones up to 10° agree above Mach 3.5; not for wider cones [B, Eq. 5.1, p. 111; pp. 113, 122–123] |

A constant ratio is too high for a high-pressure engine: at M_s = 4.5 Schmucker
gives 0.276 and Stark 0.222. Stark judges Schmucker high because its data came
mostly from cones (p. 123). NASA adds a margin of 20 % on the design [D, p. 68].

The flight engine takes a two-number law,

    p_s/p_a = κ M_s^(−m),   0 < κ ≤ 1,   0 ≤ m ≤ 1,                      (4.1)

which holds Summerfield (0.4, 0), Humble (0.364, 0) and Stark (1, 1).
Schmucker's law is offered as a function for design comparisons but not inside
the engine: it exceeds 1 below M = 1.064 and says nothing useful near the
throat, where a start transient passes.

**The law is a required input of the flight engine.** The sources disagree by a
factor of two, so there is no default.

### 4.2 Where the stream separates

By N4 the pressure at the station is π(M_s) p_c. Set it to κ M_s^(−m) p_a, take
logarithms and write x = ln M:

    f(x) = m x − (γ/(γ−1)) ln(1 + ((γ−1)/2) e^(2x)) − ln(κ r) = 0,       (4.2)
    f′(x) = m − γM²/T(M),        f″(x) = −2γM²/T(M)² < 0.

On M ≥ 1, γM²/T ≥ 2γ/(γ+1) > 1 ≥ m, so f decreases; and
f(0) = ln π* − ln(κr) ≥ 0 when κr ≤ π*. So for κr ≤ π* there is exactly one root
M_s ≥ 1.

f is concave and decreasing. Newton's step from the left of the root lands at or
right of it, and every later step moves monotonically back to it, without
bracketing. The start is the closed form (2.1) at the pressure κr,

    M_0 = M(π = κ r),

which is left of the root because M^(−m) ≤ 1, and is the root itself when m = 0.
Largest relative error in M_s against bisection, for Stark's law over
1e−9 ≤ r < π*:

| steps | γ = 1.02 | 1.1 | 1.2 | 1.4 | 1.67 |
|---|---|---|---|---|---|
| 4 | 4.0e−3 | 8.4e−5 | 4.3e−6 | 8.4e−8 | 2.3e−9 |
| 6 | 4.8e−8 | 3.3e−14 | 1.1e−14 | 3.9e−15 | 1.8e−15 |
| 8 | 6.7e−13 | 3.1e−14 | 1.0e−14 | 3.2e−15 | 1.8e−15 |

The code takes **eight** steps, always. A fixed count is deterministic, needs no
tolerance and lets every lane of a GPU kernel do the same work. The plateau is
conditioning: at the throat f′ = m − 2γ/(γ+1), which for m = 1 is
−(γ−1)/(γ+1) and vanishes as γ → 1. Below the table the error of eight steps for
Stark's law is 3e−12 at γ = 1.01, 8e−12 at 1.005 and 9e−10 at 1.001, against a
60-digit root. No rocket gas is there.

### 4.3 When the nozzle flows full

The stream reaches the exit attached when p_e ≥ κ M_e^(−m) p_a, that is

    r ≤ r_on = min(π*, π_e M_e^m/κ).                                     (4.3)

r_on depends on the nozzle only. The constructor stores it, and `engine_output`
compares one number.

### 4.4 Thrust of a separated nozzle

By N4 and N6 the wall beyond the station pushes with p_a − p_a = 0. What is left
is a nozzle cut at ε_s = ε(M_s), Sutton's equivalent smaller nozzle (p. 69) and
Humble's effective exit area (p. 115), whose exit pressure is p_s, not p_a:

    C_F = ε_s [π_s (1 + λγM_s²) − r].                                    (4.4)

- **Continuity.** At r = r_on < π* the root is M_s = M_e and (4.4) is the
  attached coefficient. The thrust is continuous with a kink, because the model
  lets the wall pressure jump from p_s to p_a.
- **Separation helps.** Let G(ε; r) = ε[π(1 + λγM²) − r], the coefficient of a
  nozzle cut at ε, with λ held fixed. Since G = λC_v + (1−λ)πε − rε, (2.7) and
  (2.2) give

      ∂G/∂ε = π − r − (1−λ) π γM²/(M² − 1),
      C_F,separated − C_F,attached
          = ∫_{ε_s}^{ε_e} [r − π + (1−λ) π γM²/(M² − 1)] dε > 0,         (4.5)

  since π < π_s ≤ r there and λ ≤ 1. The wall beyond the station would have
  pulled backwards; separation removes that part. Both books say so in words.
- **At the choking boundary r = π*.** Stark's law gives π(M_s) M_s = π*, whose
  root is M_s = 1. Then (4.4) is λγπ*, the value of (2.11) times λ, so the
  thrust is continuous there too. A constant ratio puts M_s > 1 there and leaves
  a jump: with κ = 0.4, λ = 1 and γ = 1.2, C_F rises from 0.585 to 0.677 as r
  passes π*. In force that is 0.16 p_a A_t, at p_c = 1.8 p_a: a few parts in 10⁴
  of the design thrust of a high-pressure engine.
- **More chamber pressure, more thrust.** Hold p_a and let p_c rise. In the
  unchoked and the full regime F rises: (2.11) over r is r^(1/γ−1) X, two
  factors that grow as r falls, and dF/dp_c = ηC_v A_t. In the separated one, with
  π_s/r = κM_s^(−m),

      F/(p_a A_t) = ε_s [κ M_s^(−m) (1 + λγM_s²) − 1],

  where M_s rises with p_c. The bracket has the derivative
  κM_s^(−m−1) [λγ(2−m)M_s² − m], positive for every law (4.1) if λγ ≥ 1. So for
  λγ ≥ 1 the thrust can fall only at the choking boundary, by the jump above,
  and with Stark's law never. If λγ < 1, which no real nozzle has, Stark's
  thrust dips a little just after choking.

### 4.5 A law may not ask for more than a normal shock

The strongest steady compression of a stream at Mach M₁ is a normal shock. The
mass flux is ρv = pM √(γT(M)/(R T_0)), and T_0 is the same on both sides, so

    mass       p₁ M₁ √T(M₁) = p₂ M₂ √T(M₂),
    momentum   p₁ (1 + γM₁²) = p₂ (1 + γM₂²).

Divide and square: M₁² T(M₁)/(1 + γM₁²)² = M₂² T(M₂)/(1 + γM₂²)². Besides
M₂ = M₁ this quadratic in M₂² has the root M₂² = T(M₁)/(γM₁² − (γ−1)/2), and the
momentum line then gives

    p₂/p₁ = Ψ(M₁) = 1 + (2γ/(γ+1)) (M₁² − 1).                            (4.6)

A law is admissible if p_a/p_s = M_s^m/κ ≤ Ψ(M_s) at every station it can
produce. g(M) = κ M^(−m) Ψ(M) increases, because
d ln Ψ/d ln M = 4γM²/(2γM² − (γ−1)) ≥ 2 > m. M_s is smallest at the largest r at
which the engine can separate, r = π*. So one check in the constructor covers
every operating point:

    κ M₂^(−m) Ψ(M₂) ≥ 1,    M₂ = root of (4.2) at r = π*.                (4.7)

Stark's law meets it with equality, at M₂ = 1. The code therefore compares with
1 − √(machine epsilon), and holds M₂ at 1 or above, where the root is: near
γ = 1 rounding can put it below. For a constant ratio (4.7) is a lower bound on
κ: 0.285 as γ → 1, 0.232 for γ = 1.2, 0.191 for γ = 1.4, 0.149 for γ = 5/3. Sutton's
lower figure of 0.1 is a value at high Mach number. As a constant at every
pressure ratio it is impossible, and the constructor refuses it.

**The thrust is positive.** Let h(M) = 1 + λγM² − M^m/κ, the sign of (4.4). With
λ ≥ ½ and (4.7),

    M h′ = 2λγM² − m M^m/κ ≥ γM² − Ψ(M) = ((γ−1)/(γ+1)) (γM² + 1) > 0,

so h increases from M₂, and the separated thrust is positive if h(M₂) > 0. The
full nozzle then follows. Its coefficient G(ε_e; r) falls with r, so its least
value is at r_on. If r_on < π* the exit is the station there and G is the
separated value. If r_on = π* then M_e ≤ M₂; since π ≤ π* on the whole branch,
(4.5) has ∂G/∂ε < 0 at r = π*, so G(ε_e; π*) ≥ G(ε(M₂); π*) > 0. The
constructor requires λ ≥ ½ and h(M₂) > 0, hence every engine it accepts gives a
non-negative thrust at every pressure. No real nozzle is near λ = ½.

### 4.6 What the model gets wrong, and which way

- **Wall pressure.** The laws refer to the wall. In a bell the pressure at the
  lip is above the one-dimensional value: 2 to 3 times for the Space Shuttle
  Main Engine at ε = 77.5 [A, pp. 5–6]. So the one-dimensional model separates
  **too early**, at too high a chamber pressure. For that engine Schmucker
  expects separation to begin at p_c/p_a of 148 to 153 [A, p. 48]; Stark's law
  with the one-dimensional pressure gives 235 for γ = 1.2 and 279 for γ = 1.26.
  The model is conservative for a sea-level bell, not accurate. [C, p. 12]
  agrees: that engine's first contour had a wall pressure at the lip of 31 % of
  ambient, and the parabola that flew 24 % more; one dimension gives 18 % for
  γ = 1.2.
- **Recirculation.** Behind the shock the wall pressure is about 0.9 p_a
  [B, p. 113], not p_a, because the jet draws in ambient gas along the wall
  [C, p. 43]. So (4.4) reads high by up to 0.1 r (ε_e − ε_s). A published chart
  shows how much: [E, Fig. 14, p. 32] after Kalt and Badal, for γ = 1.18, a 15°
  cone and their law p_s/p_a = ⅔ (p_a/p_c)^(1/5) [E, Eq. 32, p. 34]. The report
  does not say whether the curves are measured or computed from an empirical
  wall pressure. Read to about 0.005 in C_F:

  | p_c/p_a | C_F at onset: chart, (4.4) | far end ε | C_F there: chart, (4.4) |
  |---|---|---|---|
  | 10 | 1.180, 1.176 | 20.9 | 1.110, 1.176 |
  | 20 | 1.300, 1.303 | 51.9 | 1.208, 1.303 |
  | 50 | 1.432, 1.433 | 99.2 | 1.352, 1.433 |
  | 100 | 1.513, 1.512 | 99.9 | 1.450, 1.512 |

  At the onset they agree. Far beyond it the model is 4 to 8 % above the chart,
  whose freed wall must then be 4 to 10 % below ambient.
- **Low Mach numbers.** Below wall Mach 2.5 Stark's data are laminar and
  scattered [B, p. 113]. Using 1/M there is an extrapolation. It is used for its
  limit, M_s = 1 at choking, and matters below about p_c = 8 p_a, during start
  and shutdown.
- **Not described:** hysteresis between opening and closing, restricted-shock
  separation, side loads, and separation caused by the base flow of a cluster.

## 5. The bell contour

### 5.1 Points

Origin at the throat centre, x downstream, y the radius. All lengths scale with
r_t. The wall is a circle of radius R_u ending at the throat, a circle of radius
R_d from the throat to the point N where the wall angle is θ_n, and a parabola
from N to the lip E, where it is θ_e (Humble p. 224, Sutton p. 77):

    x_N = R_d sin θ_n,              y_N = r_t + R_d (1 − cos θ_n),
    x_E = L = L_f (√ε − 1) r_t/tan 15°,    y_E = √ε r_t.                 (5.1)

L_f is the "percent bell". The reference cone runs from the throat radius to the
exit radius and has no throat arc, in both books (Humble Eq. 5.41; the lengths
of Sutton's Table 3-3 equal (√ε − 1)/tan 15° to the printed digits). With an arc
the cone would be longer by R_d (sec 15° − 1)/tan 15° [C, Eq. 3, p. 8].

### 5.2 The parabola

Two points and two tangents are four conditions. An axis-parallel parabola has
three constants, so it meets them only for one length, found below. A general
parabola has four. Let the two tangents meet at Q:

    x_Q = (y_E − y_N + x_N tan θ_n − x_E tan θ_e)/(tan θ_n − tan θ_e),
    y_Q = y_N + (x_Q − x_N) tan θ_n.                                     (5.2)

The quadratic Bézier curve with control points N, Q, E is

    P(t) = N + 2A t + B t²,   A = Q − N,   B = N − 2Q + E,   0 ≤ t ≤ 1,  (5.3)
    P′(t) = 2(A + B t),   P′(0) = 2(Q − N),   P′(1) = 2(E − Q).

It is a parabola with its axis along B, passes N and E, and is tangent there to
NQ and QE, that is, to θ_n and θ_e. It exists as a wall when Q lies between N
and E, x_N < x_Q < x_E, which by (5.2) is the same as

    tan θ_e < (y_E − y_N)/(x_E − x_N) < tan θ_n:                         (5.4)

the mean slope lies strictly between the end slopes. Then x′(t) > 0, y
increases, and the slope falls steadily from tan θ_n to tan θ_e, since
A × B = (Q − N) × (E − Q) < 0 is constant along the curve.

At N the radius and the slope are continuous and the **curvature jumps**, from
1/R_d to the parabola's. That is where the internal shock of a parabolic nozzle
starts [C, p. 12]. With good angles the parabola costs about a quarter of a
percent of thrust [D, p. 67]; with arbitrary ones much more. One of 80 % length
at ε = 100 beat the 15° cone by only 0.07 % [C, p. 12].

**Special case.** An axis-parallel parabola has dx/dy linear in y, so its length
is (y_E − y_N)(cot θ_n + cot θ_e)/2. With x_E − x_N equal to that, B is parallel
to the x axis. This is a test, and it settles a point in Sutton §8.9: a 34°/7°
wall at ε = 100 and 80 % length is attributed there to a parabola y² = 2ax,
which would need 1.29 times the length of the 15° cone.

### 5.3 Radius and slope at a station

For −R_u sin θ_c ≤ x ≤ 0, with θ_c the angle at which the upstream arc meets the
convergent cone, y = r_t + R_u − √(R_u² − x²) and dy/dx = x/√(R_u² − x²). For
0 < x ≤ x_N the same with R_d. Beyond N solve x = x_N + 2A_x t + B_x t² for the
root that is 0 at N, in the form without cancellation:

    t = (x − x_N)/(A_x + √(A_x² + B_x (x − x_N))),                       (5.5)
    y = y_N + 2A_y t + B_y t²,     dy/dx = (A_y + B_y t)/(A_x + B_x t).

Outside [−R_u sin θ_c, L] there is no wall, and the function returns none.

### 5.4 Arc length, surface, volume

**Arc** of radius R through angle θ, c = r_t + R:

    axial extent  R sin θ             end radius  r_t + R(1 − cos θ)
    length        R θ                 area        2πR [cθ − R sin θ]
    volume        πR [c² sin θ − cR(θ + sin θ cos θ) + R²(sin θ − sin³θ/3)].

**Parabola.** The volume is a polynomial. With a = A_y, b = B_y, y₀ = y_N,
y² = y₀² + 4y₀a t + (4a² + 2y₀b) t² + 4ab t³ + b² t⁴ and x′ = 2(A_x + B_x t):

    V = 2π { A_x [y₀² + 2y₀a + (4a² + 2y₀b)/3 + ab + b²/5]
           + B_x [y₀²/2 + 4y₀a/3 + (4a² + 2y₀b)/4 + 4ab/5 + b²/6] }.     (5.6)

The length ∫|P′|dt and the surface 2π∫y|P′|dt have closed forms, (5.7), but
these lose digits as B → 0, a wall close to a cone. The code integrates
|P′| = 2√((A_x + B_x t)² + (A_y + B_y t)²) with the five-point Gauss–Legendre
rule on 32 equal panels of [0, 1]. Nodes on [−1, 1] are 0 and
±⅓√(5 ∓ 2√(10/7)), weights 128/225 and (322 ± 13√70)/900, the upper sign for the
inner pair: the roots of P₅ = (63x⁵ − 70x³ + 15x)/8.

The integrand is analytic except at the branch points t = −u(0) ± ik of (5.7),
at distance |A|/|B| from t = 0 and |A + B|/|B| from t = 1. A cone puts them far
away. They come close to an end when Q does, a wall that bends sharply there. So
the error is round-off for the bells of Table 3-3, and at most 1e−8 over all
bells that exist with 1.5 ≤ ε ≤ 400, 0.6 ≤ L_f ≤ 1, 15° ≤ θ_n ≤ 50° and
θ_e ≤ 20° (measured against `quad` for 1358 of them; the worst is ε = 1.5,
50°/9°).

The closed forms, for the tests: u(t) = t + A·B/|B|², k² = (A×B)²/|B|⁴,
ρ = √(u² + k²), and between u(0) and u(1)

    length  = |B| [uρ + k² ln(u + ρ)],
    surface = 4π|B| [c₀I₀ + c₁I₁ + c₂I₂],   y = c₀ + c₁u + c₂u²,
    I₀ = ½[uρ + k² ln(u + ρ)],  I₁ = ρ³/3,  I₂ = (uρ³ − k²I₀)/4.         (5.7)

### 5.5 Where the angles and radii come from

- R_u = 1.5 r_t and R_d = 0.382 r_t: Humble p. 224, after Rao. Sutton (p. 77)
  and SP-8120 (p. 11) use 0.4; the Space Shuttle Main Engine has 1.0 and 0.392
  [A, p. 5]; the 2019 Raptor 0.300 [G, Table 1]. All are inputs. Only the pair
  1.5 and 0.382 has names, `RAO_UPSTREAM_ARC_RATIO` and
  `RAO_DOWNSTREAM_ARC_RATIO`.
- θ_n and θ_e come from charts (Sutton Fig. 3-13, Humble Fig. 5.25c, SP-8120
  Fig. 5). They are inputs, never interpolated here from a picture. Sutton's
  Table 3-3 lists six pairs.
- 15° for the reference cone is the convention that defines the percent bell
  (Sutton p. 75, Humble p. 224, SP-8120 p. 12).

## 6. The flight engine

### 6.1 Data

`FlightEngine` holds the fields of the contract, the separation law, and what
the constructor derives from them:

| Derived field | Value |
|---|---|
| `expansion_ratio` | ε = A_e/A_t |
| `exit_mach_number` | M_e, supersonic root of ε(M) = ε |
| `exit_pressure_ratio` | π_e = π(M_e) |
| `vacuum_thrust_coefficient` | η C_v, **delivered** |
| `momentum_factor` | λ, from (6.1) |
| `critical_pressure_ratio` | π* |
| `separation_onset_pressure_ratio` | r_on, from (4.3) |

### 6.2 What the efficiency means

`thrust_coefficient_efficiency` is η = delivered over ideal thrust coefficient
**in vacuum at the design area ratio**. Sutton's ζ_CF (p. 87) is the same ratio
taken at the operating point, which changes with altitude; vacuum fixes it. Then
the vacuum specific impulse is η C_v c*/g_0, so η follows from published
numbers.

All losses are charged to the momentum and none to the exit pressure, as §3
shows for divergence:

    η C_v = λ C_m + π_e ε   ⇒   λ = (η C_v − π_e ε)/C_m.                 (6.1)

With this λ the attached thrust is F = η C_v p_c A_t − p_a A_e. The ambient term
is exact and carries no efficiency. Conversely, a divergence factor λ gives
η = (λ C_m + π_e ε)/C_v.

### 6.3 `engine_output(engine, chamber_pressure, ambient_pressure)`

With r = p_a/p_c and p_a ≥ 0:

1. **Off.** p_c ≤ 0 or p_c ≤ p_a: thrust and mass flow are exactly 0,
   `exit_pressure` is p_a, `separated` is false. There is nothing to push gas
   out. In vacuum this is p_c = 0.
2. **Full**, r ≤ r_on: F = η C_v p_c A_t − p_a A_e, ṁ = p_c A_t/c*,
   `exit_pressure` = π_e p_c, `separated` false. No transcendental function.
3. **Unchoked**, r > π*: F from (2.11) times λ p_c A_t, ṁ from (2.10) times
   p_c A_t/c*, `exit_pressure` = p_a, `separated` = (ε > 1).
4. **Separated**, otherwise: M_s from (4.2), F from (4.4) times p_c A_t,
   ṁ = p_c A_t/c*, `exit_pressure` = p_a, `separated` true.

Test 2 before 3 and let 4 be the final `else`. Then a NaN pressure fails every
comparison and comes out as a NaN thrust instead of a plausible number.

λ stays in branch 3 so that the thrust is continuous at r = π* for Stark's law.
Throttling is p_c: branches 2 to 4 are homogeneous of degree one in (p_c, p_a).

### 6.4 Command and lag

`commanded_chamber_pressure(engine, throttle)`: 0 when throttle ≤ 0, otherwise
the throttle held to [minimum, maximum] times the design chamber pressure. An
engine is off or above its minimum. Hold it with two comparisons, not with a
minimum and a maximum function, which may drop a NaN.

`chamber_pressure_rate(engine, chamber_pressure, commanded_chamber_pressure)`:

    dp_c/dt = (p_cmd − p_c)/τ_c,   p_c(t) = p_cmd + (p_c(0) − p_cmd) e^(−t/τ_c).

*Where it comes from.* The gas in a chamber of volume V obeys
(V/(R T_0)) dp_c/dt = ṁ_in − p_c A_t/c*. With R T_0 = Γ²c*², that is this
equation with τ = L*/(Γ² c*) and L* = V/A_t. For L* = 1 m, c* = 1826 m/s and
γ = 1.135 it is 1.4 ms. The real lag, that of valves and turbopumps, is much
longer, so `throttle_time_constant` is an input that stands for the whole
engine. The `engine_dynamics` module models it properly.

*Shutdown.* In an atmosphere the thrust reaches exactly zero when p_c passes
p_a. In vacuum it decays as an exponential with tail-off impulse F τ_c. A
simulation that wants a hard cut-off sets p_c = 0.

### 6.5 The constructor refuses

p_design, A_t, c*, τ_c not positive and finite; A_e < A_t or not finite; γ ≤ 1
or not finite; η outside (0, 1] or giving λ < ½; mixture ratio negative or not
finite; throttle limits other than 0 ≤ minimum ≤ maximum with maximum > 0 and
finite; a separation law outside 0 < κ ≤ 1, 0 ≤ m ≤ 1, or that fails (4.7), or
with h(M₂) ≤ 0. Rust returns the error, C++ throws `std::invalid_argument`.

### 6.6 An estimate: a Raptor-class engine

No public document gives the area ratio, γ or c* of the current engine. The
following is an **estimate** and is marked so wherever it is used.

- Geometry of the 2019 booster engine [G, Table 1]: throat radius 4.362 in, exit
  diameter 51.226 in, 34.34:1 as stated. A_t = 0.038565 m².
- Chamber pressure 300 bar, reported by the press for the second version [H].
- An equilibrium expansion of oxygen and methane at O/F 3.6 and 300 bar,
  Cantera 3.2.0 with the gri30 species and liquid reactants at −89.233 kJ/mol
  (CH₄) and −12.979 kJ/mol (O₂): T_0 = 3766 K, c* = 1851.5 m/s, C_v = 1.9494 and
  π_e = 3.164e−3 at ε = 34.34, C_v = 2.0317 and π_e = 1.084e−3 at ε = 80.
- **γ = 1.135** reproduces both C_v to 0.3 % and both π_e to 8 %. The customary
  1.2 belongs to a *frozen* expansion: 1.204 fits its C_v (same Cantera state;
  c_p/c_v of the frozen gas in the chamber is 1.189). It reads C_v 4 to 5 % low
  and the exit pressure 20 % low, which moves separation. This is the cost of N2
  and the reason γ is called effective.
- c* = 0.986 × 1851.5 = 1825.6 m/s with the efficiency of [G, p. 4]; then
  η = 0.9662 reproduces its 349.6 s at ε = 34.34.

| | ε = 34.34 | ε = 80 |
|---|---|---|
| vacuum thrust, I_sp | 2.173 MN, 349.6 s (input) | 2.269 MN, 365.1 s |
| sea-level thrust, I_sp | 2.039 MN, 328.0 s | 1.957 MN, 314.8 s |
| exit pressure at 300 bar | 0.962 p_a | 0.346 p_a |
| Stark, onset at sea level | 82 bar, 27 % throttle | 203 bar, 68 % |
| Summerfield | 125 bar, 42 % | 347 bar: always separated |

Two outside numbers were not used above. The press gives 327 s at sea level [H];
the estimate gives 328.0 s. Reported thrusts of 258 and 230 tonnes-force for the
vacuum and sea-level versions have the ratio 1.122; the estimate gives 1.113 for
the same throat.

The thrust itself does not match the current engine: 2.04 MN is 208
tonnes-force. The estimate has the throat of 2019, and both reported thrusts ask
for one about 11 % larger in area at 300 bar. A vehicle model that needs 230
tonnes-force must scale A_t, and say so.

## 7. Numerical methods and what they rely on

| Quantity | Method | Relies on |
|---|---|---|
| M_e from ε | `supersonic_exit_mach`: doubling bracket, bisection to 1e−15 relative | ε(M) increasing on M > 1; constructor only |
| M_s | eight Newton steps in ln M from (2.1) | (4.2) decreasing and concave |
| length, surface | five-point Gauss–Legendre, 32 panels | analytic integrand, branch points off [0, 1] |
| volume, arcs, optimum, unchoked flow | closed forms | – |

Near ε = 1, M − 1 varies as √(ε − 1), so M_e carries half the digits of ε there.
The thrust does not feel it: dC_v/dM = π dε/dM = 0 at M = 1.

## 8. Names, arguments, units

One spelling in both languages. Angles in rad, pressures in Pa absolute, lengths
in m. "Ratio" arguments are dimensionless. Functions marked (d) run inside
`engine_output` and the flight step, so the C++ twin marks them
`COSMOS_HOST_DEVICE`, as it does π(M), ε(M) and Γ(γ) in
`SolidRocketMotor/CompressibleFlow.h` and `CombustionProducts.h`, which they
call. A constructor returns an error in Rust and throws in C++.

```text
nozzle
  NozzleError { HeatCapacityRatioNotAboveOne, InvalidExpansionRatio,
    PressureRatioNotSupersonic, InvalidSeparationCriterion,
    NonPositiveThroatRadius, NonPositiveArcRadius, NonPositiveLengthFraction,
    InvalidWallAngle, MeanSlopeOutsideWallAngles }
nozzle::performance
  STANDARD_GRAVITY
  mach_number_at_pressure_ratio(pressure_ratio, heat_capacity_ratio)      (d)
  momentum_thrust_coefficient(mach_number, heat_capacity_ratio)
  vacuum_thrust_coefficient(mach_number, heat_capacity_ratio)
  unchoked_mass_flow_fraction(ambient_pressure_ratio, heat_capacity_ratio)
                                                                          (d)
  unchoked_thrust_coefficient(ambient_pressure_ratio, heat_capacity_ratio)
                                                                          (d)
  characteristic_velocity(specific_gas_constant, stagnation_temperature,
                          heat_capacity_ratio)                         -> m/s
  specific_impulse(thrust_coefficient, characteristic_velocity)        -> s
  NozzleExpansion::new(expansion_ratio, heat_capacity_ratio)
  NozzleExpansion::matched_to_ambient(ambient_pressure_ratio,
                                      heat_capacity_ratio)       0 < r <= pi*
    expansion_ratio, heat_capacity_ratio, exit_mach_number,
    exit_pressure_ratio, momentum_thrust_coefficient,
    vacuum_thrust_coefficient                                        getters
    thrust_coefficient(momentum_factor, ambient_pressure_ratio)      attached
    efficiency_from_momentum_factor(momentum_factor)                 eta
    momentum_factor_from_efficiency(thrust_coefficient_efficiency)   lambda
nozzle::divergence
  conical_divergence_factor(half_angle)
  contoured_divergence_factor(inscribed_cone_half_angle, exit_angle)
nozzle::separation
  SUMMERFIELD_PRESSURE_RATIO, SCHMUCKER_MACH_COEFFICIENT, SCHMUCKER_EXPONENT,
  SEPARATION_NEWTON_STEPS
  SeparationCriterion { coefficient, mach_exponent }               (d) data
    new(coefficient, mach_exponent), constant_pressure_ratio(pressure_ratio),
    summerfield(), stark()
  separation_pressure_ratio(criterion, mach_number)                p_s/p_a
  schmucker_pressure_ratio(mach_number)                            p_s/p_a
  normal_shock_pressure_ratio(mach_number, heat_capacity_ratio)    p2/p1
  separation_mach_number(criterion, ambient_pressure_ratio,
                         heat_capacity_ratio)                      (d) M_s
  separation_onset_pressure_ratio(criterion, exit_mach_number,
                                  heat_capacity_ratio)             r_on
  separated_thrust_coefficient(separation_mach_number, momentum_factor,
                               ambient_pressure_ratio,
                               heat_capacity_ratio)                (d)
  admitted_by_normal_shock(criterion, heat_capacity_ratio)         bool, (4.7)
nozzle::contour
  RAO_UPSTREAM_ARC_RATIO, RAO_DOWNSTREAM_ARC_RATIO,
  REFERENCE_CONE_HALF_ANGLE_DEGREES, QUADRATURE_PANELS
  reference_cone_length(throat_radius, expansion_ratio)            -> m
  WallPoint { radius, slope }
  ThroatArc::new(throat_radius, radius, angle)
    radius, angle, axial_extent, end_radius, length, surface_area, volume
  BellContourParameters { throat_radius, expansion_ratio, length_fraction,
    inflection_angle, exit_angle, convergence_angle,
    upstream_arc_ratio, downstream_arc_ratio }
  BellContour::new(parameters)
    throat_radius, exit_radius, length, upstream_arc, downstream_arc,
    inflection_point, control_point, exit_point
    wall_point(axial_position)              none, or a WallPoint
    wall_length, surface_area, volume       divergent part, throat to exit
    inscribed_cone_half_angle, divergence_factor
flight_engine
  MINIMUM_MOMENTUM_FACTOR
  FlightEngineError { NonPositiveDesignChamberPressure, NonPositiveThroatArea,
    InvalidExitArea, NonPositiveCharacteristicVelocity,
    HeatCapacityRatioNotAboveOne, InvalidThrustCoefficientEfficiency,
    NegativeMixtureRatio, InvalidThrottleRange,
    NonPositiveThrottleTimeConstant, InvalidSeparationCriterion,
    SeparationCriterionExceedsNormalShock }
  FlightEngineParameters { the contract's ten fields, separation_criterion }
  FlightEngine::new(parameters)                     (C++: make_flight_engine)
  EngineOutput { thrust, mass_flow, exit_pressure, separated }
  engine_output(engine, chamber_pressure, ambient_pressure)               (d)
  commanded_chamber_pressure(engine, throttle)                         (d) Pa
  chamber_pressure_rate(engine, chamber_pressure,
                        commanded_chamber_pressure)                  (d) Pa/s
```

What the design constructors refuse. Each condition is written so that a NaN
fails it. §6.5 has the list for the flight engine.

| Error | Condition that must hold |
|---|---|
| `HeatCapacityRatioNotAboveOne` | γ > 1 and finite |
| `InvalidExpansionRatio` | finite; ε ≥ 1 for `NozzleExpansion`, ε > 1 for `BellContour` |
| `PressureRatioNotSupersonic` | 0 < r ≤ π* in `matched_to_ambient` |
| `InvalidSeparationCriterion` | 0 < κ ≤ 1 and 0 ≤ m ≤ 1 |
| `NonPositiveThroatRadius`, `NonPositiveArcRadius`, `NonPositiveLengthFraction` | positive and finite |
| `InvalidWallAngle` | 0 ≤ θ_e < θ_n < π/2 for a bell; turning angle of any arc in [0, π/2], which holds for θ_c |
| `MeanSlopeOutsideWallAngles` | x_E > x_N and (5.4) |

`BellContour::new` checks them in the order ε, L_f, the bell's angles, the
upstream arc, the downstream arc, (5.4). An arc checks throat radius, arc
radius, angle.

## 9. Constants and web sources

| Constant | Value | Source |
|---|---|---|
| standard gravity | 9.80665 m/s² | a definition; Sutton App. 1 (p. 743) |
| Summerfield ratio | 0.4 | [A, Eq. 7], [B, Table 5.1] |
| Stark law | κ = 1, m = 1 | [B, Eq. 5.1] |
| Schmucker law | 1.88, 0.64 | [A, Eq. 11] |
| Rao throat radii | 1.5, 0.382 | Humble p. 224 |
| reference cone | 15° | Sutton p. 75, Humble p. 224 |
| least momentum factor | ½ | §4.5, from positivity of the thrust |
| Newton steps | 8 | table in §4.2 |
| quadrature panels | 32 | §5.4 |

All accessed 2026-12-25.

- **[A]** R. Schmucker, *Flow Processes in Overexpanded Chemical Rocket Nozzles,
  Part 1: Flow Separation*, NASA TM-77396,
  https://ntrs.nasa.gov/citations/19840011402. The text layer garbles the
  exponent of Eq. 11; the page image shows −0.64, and [C] agrees.
- **[B]** R. Stark, dissertation, DLR (in German),
  https://elib.dlr.de/69234/1/DissertationRalfStark.pdf
- **[C]** J. Östlund, *Supersonic Flow Separation with Application to Rocket
  Engine Nozzles*, KTH, 2004,
  https://www.mech.kth.se/thesis/2004/phd/phd_2004_jan_ostlund.pdf
- **[D]** *Liquid Rocket Engine Nozzles*, NASA SP-8120,
  https://ntrs.nasa.gov/citations/19770009165
- **[E]** *Solid Rocket Motor Performance Analysis and Prediction*, NASA
  SP-8039, https://ntrs.nasa.gov/citations/19720011135
- **[F]** J. Berton, *Divergence Thrust Loss Calculations for
  Convergent-Divergent Nozzles: Extensions to the Classical Case*, NASA
  TM-105176, https://ntrs.nasa.gov/citations/19910019867
- **[G]** *Exhaust Plume Calculations for SpaceX Raptor Booster Engine*,
  Analysis Report 2019-001b, 18 June 2019,
  https://www.faa.gov/sites/faa.gov/files/space/stakeholder_engagement/spacex_starship/Appendix_G_Exhaust_Plume_Calculations.pdf
- **[H]** *SpaceX Raptor Engine Comparison*, Everyday Astronaut,
  https://everydayastronaut.com/spacex-raptor-engine-comparison/ (300 bar,
  230 t, 327 s) and *SpaceX Raptor*, Wikipedia,
  https://en.wikipedia.org/wiki/SpaceX_Raptor (258 and 230 tonnes-force).
  Secondary sources, used only as estimates.

## 10. Tests that follow

Expansion

1. M(π(M)) = M; ε from (2.1) equals Sutton Eq. 3-25; (2.3) equals (2.6).
2. Momentum flux plus pressure force, summed in SI over rings of the exit plane,
   equals C_F p_c A_t; the mass flow of the same rings is p_c A_t/c*.
3. C_v(ε) − C_v(1) equals the wall pressure integral (2.7), by quadrature.
4. ∂C_F/∂ε = π_e − r by differences; zero and a maximum at p_e = p_a.
5. Limits at ε = 1 and M → ∞.
6. Unchoked: fraction 1 and coefficient γπ* at π*, zero at r = 1, slope 2, and
   not negative within a few units in the last place of r = 1. Mass flow equals
   `forward_restriction_mass_flow`; for λ = 1 thrust equals the `ideal_thrust`
   of the solid motor, unchoked and full.

Divergence

7. λ equals the quadrature of cos φ over the cap; 1 at 0, ½ at 90°.
8. The source-flow integral differs from λC_m + π_e ε by (3.4), and the
   remainder falls as δ³.
9. (3.5) equals (3.1) for θ_e = α and Table 3-3 for 80 % bells within 0.001.

Separation

10. The root satisfies the law to round-off, and equals an independent
    bisection, for γ from 1.02 to 5/3 and r up to π*.
11. Thrust continuous at r_on; continuous at π* for Stark; the stated jump for a
    constant ratio; (4.5) by quadrature; the chart of §4.6.
12. The states of (4.6) conserve mass, momentum and energy; the constructor's
    bound on κ equals the numbers of §4.5; thrust > 0 over a sweep of laws, γ, ε
    and η.

Contour

13. Slope 0 on both sides of the throat, tan θ_n on both sides of N, tan θ_e at
    E; `wall_point` agrees with its own difference quotient; radius increases,
    slope decreases.
14. (5.7) against the quadrature; (5.6) against a quadrature of y(x); lengths,
    areas and volumes scale as r_t, r_t², r_t³.
15. θ_n → θ_e gives a cone frustum; the axis-parallel case has B_y = 0.
16. Impossible contours are refused.

Flight engine

17. F(p_a = 0) − F(p_a) = p_a A_e while the nozzle flows full; homogeneity in
    (p_c, p_a); ṁ = p_c A_t/c* when choked.
18. Thrust and flow exactly zero at p_c = 0 and p_c = p_a, Bernoulli's jet one
    pascal above p_a, continuous and rising over a fine sweep of p_c.
19. NaN in, NaN out, except that p_c = 0 is off. Every bad parameter gives its
    own error.
20. RK4 on the lag reproduces the exponential with order four.

Books, as extra checks: Sutton Examples 3-3, 3-4, 3-6, 3-7 and Table 3-3; the
relations of Appendix 3; Humble's helium thruster.

Outside the repository, a second implementation of §2 to §6 in Python (SciPy
`brentq` on the raw conditions, momentum from the exit velocity) was compared
with the Rust `engine_output` at 30 000 random points: γ from 1.01 to 1.67, ε
from 1 to 1000, all kinds of law, p_c/p_a − 1 from 1e−15 to 1e5, and vacuum. The
regime was the same at every point and the thrust agreed within 3e−14 p_c A_t.

**Reference values**, SciPy 1.18.1, `brentq` on the defining equations and
`quad` on y(x). γ = 1.2 and λ = 0.98 throughout.

| ε | M_e | π_e | C_m | C_v |
|---|---|---|---|---|
| 3 | 2.397131871055 | 6.560525092051e−2 | 1.357140946500 | 1.553956699261 |
| 34.34 | 4.133014197508 | 2.534744733843e−3 | 1.784224754896 | 1.871267889056 |
| 80 | 4.729360050231 | 8.697564781663e−4 | 1.867556124119 | 1.937136642372 |

| law | r | M_s | ε_s | C_F, (4.4) |
|---|---|---|---|---|
| Stark | 0.01 | 4.162295687572 | 35.814796475727 | 1.480981861379 |
| Stark | 0.05 | 3.154776045114 | 8.382437997917 | 1.268680457147 |
| Stark | 0.3 | 1.896958149626 | 1.692287977091 | 0.892503816151 |
| 0.4 | 0.01 | 3.885745027898 | 24.042388259664 | 1.563374661130 |
| 0.4 | 0.3 | 2.058805976758 | 2.008207890182 | 0.839757856203 |

Contours with r_t = 1 (divergent part):

| ε, L_f, θ_n/θ_e, R_d | x_Q, y_Q | L | wall length | area | volume |
|---|---|---|---|---|---|
| 25, 0.8, 30°/8°, 0.382 | 5.450152180, 4.087551223 | 11.942562584 | 12.674758092 | 268.118605813 | 487.699109471 |
| 10, 0.8, 25°/10°, 0.4 | 3.673692757, 2.671719899 | 6.455784070 | 6.829099854 | 94.545014389 | 108.175877940 |
| 50, 0.6, 39°/18°, 0.4 | 3.647709588, 3.839153156 | 13.594520118 | 14.958442878 | 409.232880750 | 961.951753544 |

## 11. Golden tables

C++ emits, Rust reads. Suggested tables and relative tolerances; pow, exp and
log of two libraries differ by a few units in the last place.

| Table | Columns | Tolerance |
|---|---|---|
| `performance` | γ, ε, M_e, π_e, C_m, C_v, optimum ε and C_F at one r | 1e−12 |
| `separation` | γ, κ, m, r, M_s, C_F at λ = 0.98, r_on for ε = 80 | 1e−12; 1e−10 for γ < 1.1 |
| `contour` | the eight parameters, x_Q, y_Q, L, length, area, volume, λ, radius and slope at three stations | 1e−12 |
| `flight_engine` | engine index, p_c, p_a, thrust, mass flow, exit pressure, separated | 1e−12, and 1e−12 p_c A_t absolute near a zero of thrust |

## 12. Findings in the sources

1. **Which term λ multiplies.** Sutton (p. 75), SP-8039 (p. 31) and TM-105176
   apply it to the momentum. Humble derives that (Eq. 3.147) and then factors it
   out of the whole bracket (Eqs. 3.149, 3.150, 5.11), pressure and ambient
   terms included. Eq. 3.149 is exact because its area is the curved one; 3.150
   replaces it by the plane one and is then wrong by (1 − λ)(p_e − p_a)A_e. For
   the engines here that is below 0.1 % of the thrust. The exact form costs
   nothing, so it is used.
2. **Separation.** Sutton's 10 to 40 %, Humble's 36 % and Summerfield's 40 % are
   constants; the data fall with Mach number (§4.1).
3. **y² = 2ax** in Sutton §8.9 cannot meet the two angles and the length given
   with it (§5.2).
4. **Table 3-3**, 60 % bell at ε = 25: the length is given as 9.96. It should be
   0.6 × 14.93 = 8.96, like the other five. Two OCR engines read the same
   digits, so the misprint is probably the book's.
5. **Example 3-6**: the text uses C_F = 1.48 at the test condition, the table
   prints 1.52. Eq. 3-30 with ε = 10, k = 1.2 and p_1/p_3 = 44.93 gives 1.520.
6. **Scan errors.** In Eqs. 3-16, 3-23 and 3-30 the parsed radical ends before
   the bracket it should contain; Eq. 3-29, Appendix 3 and the derivation settle
   it. Table 3-1 has an exponent k(k−1) for k/(k−1).
7. **Schmucker's law** is misprinted in the text layer of [A]; see §9.
8. **SP-8039 p. 34** states the separation condition with the inequality the
   wrong way round.
9. **[G]** states 34.34:1, but its dimensions give 34.48. Its two flow figures,
   1.2 % film coolant at 13.89 lb/s and the plume total less the entrained air,
   give 1157.5 and 1148 lb/s. With its throat and pressure those imply c* of
   1858 and 1874 m/s, above the 1848 m/s of a full equilibrium at 253 bar. A
   discharge coefficient or an injector-face pressure would explain it. So c* is
   taken here from the stated efficiency, not from that flow.

## 13. Not modeled

Friction and heat loss as formulas, finite-rate chemistry, two-phase flow, film
cooling, the change of c* and γ with pressure and mixture ratio, throat erosion,
two-position and altitude-compensating nozzles, side loads, hysteresis, the
pressure field behind a cluster of engines, and the flow in the convergent
section. The parabola is a wall for a given pair of angles; nothing here finds
the best pair.
