# Bending, axial and torsional modes of a free vehicle

**Serves:** the elastic motion of a launch vehicle in flight: a thin-walled
cylinder, mostly liquid by mass, with nothing holding its ends. The module turns
stations, stiffnesses and masses into a few shapes, their frequencies, and the
loss of bending stiffness under axial load.
**Used by:** `cosmos_dynamics::flexible_body`, which takes the shapes as assumed
shapes, and `cosmos_flight::simulation`, which knows the axial load.
**Modules:** Rust `Cosmos/Rust/cosmos_dynamics/src/structural_modes/`, C++
`Cosmos/Source/Dynamics/StructuralModes/`.
**Frames and units:** `Cosmos/VEHICLE_LIBRARY.md`. SI throughout. Page numbers
are printed folios. Web sources were read on 2026-12-25.

## 0. Sources, and where they disagree

| Source | Used for |
|---|---|
| Wie, *Space Vehicle Dynamics and Control*, 2e, ch. 8 (pp. 491–517) | Free bar (8.1)–(8.5), lumped and consistent bar matrices (8.19), (8.21), free beam (8.32)–(8.38), one-element beam (8.45), damping (8.57)–(8.64), beam-column (8.85)–(8.88) |
| Wie, §1.3.9 (pp. 111–114) | Modal analysis (1.219)–(1.235) |
| Sutton & Biblarz, 9e, ch. 15 (pp. 557–558) and ch. 9 (pp. 351–353) | Membrane stresses (15-1)–(15-3); pogo, in words |
| `documents/notes/topics/oscillator.tex` | The damped oscillator that each mode is |
| Beal, *Dynamic Stability of a Uniform Free-Free Beam Under a Gimbaled Thrust*, Stanford SUDAER 161, 1963, NTRS 19660023496 | Critical thrust of the uniform beam |
| Staley, NASA CR-936, NTRS 19680000812 | Two-coordinate model of a tank with liquid, eq. (51) |
| Pinson, NASA TN D-2220, 1964, NTRS 19650001031 | Spring constants of a tank with liquid, a worked example |
| Pinson & Leonard, NASA TN D-5159, 1969, NTRS 19690013567 | Measured axial modes of a 1/10-scale Saturn V |

Humble and Zipfel do not treat structural vibration beyond remarks. The
derivation below is independent of all of these. Compared with it:

- **D1. Wie's buckling load.** Eq. (8.88c) and the text at (8.105) print the
  pinned column's critical load as EI/(π²ℓ²). It is π²EI/ℓ², as the middle term of
  (8.88c) itself says. In the scan of (8.87), y″ has lost a prime: (8.91) shows
  that it is y‴.
- **D2. Wie's damping signs.** With all coefficients positive, as the text wants,
  the term D₂ẏ″ of (8.57) feeds energy into the beam. Its sign must be minus.
- **D3. Wie's unit of frequency.** Under (8.4), √(σℓ²/EA) is called the unit of
  frequency. It is the unit of time.
- **D4. Sutton (15-3)** prints ΔD = pD²(1 − ν/2)/(4Ed) for the growth of a closed
  cylinder. From his (15-1) and Hooke's law, ΔD = pD²(1 − ν/2)/(2Ed): the printed
  value is the growth of the radius.
- **D5. Beal's critical loads.** He prints 25.67 EI/ℓ² for (2√T/3) at the first
  zero of J_{2/3}. That zero is 3.375611, which gives 25.638. He prints 109.9 for
  the load at which the first two frequencies meet, from a truncated series; the
  characteristic equation gives 109.689.
- **D6. Which displacement stands for the liquid.** CR-936 and Pinson replace a
  column by one mass. CR-936 uses the mean displacement and Pinson that of the
  middle of the column, so the coefficients 4/3 and 3/2 appear at the same place
  (section 5.4). Here the column stays a continuum and the question does not arise.

## 1. System, assumptions, symbols

The vehicle is a slender axisymmetric body along x, from its aft end x_a to its
fore end x_f = x_a + ℓ. Stations grow from the engines to the nose. The shapes in
the two lateral planes are the same.

- **A1.** Cross-sections stay plane and keep their size: the vehicle is a beam.
  Local modes of the shell are outside the model.
- **A2.** The material is linear, and deflections are small.
- **A3.** The liquid is inviscid and moves sideways with its tank as a rigid slice
  that does not turn with it. The motion of the free surface relative to the tank
  is the subject of `PropellantSlosh.md`.
- **A4.** Properties vary linearly between stations. A repeated station is a jump.

| Symbol | Meaning | Unit |
|---|---|---|
| v, ψ, γ | lateral displacement; rotation of the section; shear strain v′ − ψ | m, 1, 1 |
| u, w, ϑ | axial displacement of the wall, of the liquid; twist | m, m, 1 |
| EI, κGA, EA, GJ | bending, shear, axial and torsional stiffness | N m², N, N, N m² |
| m_w, m_l, m | mass per length of the structure, of the liquid, and their sum | kg/m |
| J | rotary inertia per length about a transverse axis, structure only | kg m |
| M_p, I_p, C_p | point mass, its transverse and axial moment of inertia | kg, kg m², kg m² |
| R, t, E, G, ν, ρ_w | radius and thickness of a shell, moduli, Poisson's ratio, density | m, m, Pa, Pa, 1, kg/m³ |
| A, ρ, h | cross-section, density and height of a column of liquid | m², kg/m³, m |
| K_l, K_e | bulk modulus of the liquid, and that of liquid plus hoop flexibility | Pa |
| k_b | stiffness of a tank bottom, force per mean displacement | N/m |
| N(x) | compression in the vehicle, liquid included; positive when compressed | N |
| a | axial acceleration that an accelerometer reads, positive toward the nose | m/s² |
| l, ξ | length of an element, (x − x_e)/l | m, 1 |
| ω, λ, k | angular frequency, ω², wave number | rad/s, 1/s², 1/m |
| φ_i, η_i | shape and coordinate of mode i | 1/√kg, m √kg |

A prime is d/dx, a dot d/dt.

## 2. The wall as a beam

For a thin circular shell, t ≪ R, the area is 2πRt and ∮ y² t ds = πR³t, so

- (1) EA = 2πRtE, EI = πR³tE, GJ = 2πR³tG, G = E/(2(1 + ν)),
- (2) m_w = 2πRtρ_w, J = πR³tρ_w = m_w R²/2.

GJ follows from Bredt: a uniform shear stress τ at radius R carries the torque
2πR²tτ and the strain Rϑ′.

**Shear.** The shear stiffness needs more care, because the section does not stay
circular: the hoop contracts where the wall is stretched. Take the membrane shell
with

- (3) axial −Rψ cos θ, tangential −V sin θ, radial (V + W) cos θ.

Its strains are ε_x = −Rψ′ cos θ, ε_θ = (W/R) cos θ and γ_xθ = −(V′ − ψ) sin θ. With
C = Et/(1 − ν²), the strain energy per length is

- (4) U = ½πR{C[R²ψ′² + W²/R² − 2νψ′W] + Gt(V′ − ψ)²}.

W follows the bending without inertia of its own at this order: ∂U/∂W = 0 gives
W = νR²ψ′. Then the first bracket becomes EtR²ψ′², which is ½EIψ′² with (1), and the
second is ½(GA_w/2)(V′ − ψ)² with A_w = 2πRt. This is the classical factor ½, but for
the *tangential* displacement V. What the beam calls v is the displacement that
carries the inertia. Half of the wall's inertia goes with V and half with V + W, and
all of the liquid's goes with V + W, so to first order in W

- (5) v = V + cW, c = (m_w/2 + m_l)/m.

Replace V′ by v′ − cνR²ψ″ in (4) and vary ψ. With Q = (GA_w/2)(V′ − ψ) the shear force,

- (6) EIψ″ + Q + cνR²Q″ = 0 (rotary inertia aside), v′ − ψ − cνR²ψ″ = 2Q/(GA_w).

The two corrections are equal: for a wave, Q″ = −k²Q and ψ″ = −k²ψ, and eliminating ψ
to first order in (kR)² gives v′ = Q[1/(EIk²) + 2/(GA_w) − 2cνR²/(EI)]. A Timoshenko
beam has v′ = Q[1/(EIk²) + 1/(κGA_w)]. With R²/(EI) = 2/(EA_w),

- (7) 1/κ = 2 − 2cν/(1 + ν).

A dry shell has c = ½, so κ = (1 + ν)/(2 + ν) and

- (8) κGA_w = πRtE/(2 + ν).

This is what the helper returns. It is exact to order (kR)² for a free wave in a dry
shell. The liquid has one more effect: its apparent mass against a wall that moves as
cos θ cos kx is I₁(kR)/(kR I₁′(kR)) = 1 − (kR)²/4 + … times its mass. Altogether the
exact wave has

- (9) ω² = (EIk⁴/m)[1 − c₂(kR)² + …], c₂ = 2(1 + ν) − ν(1 + m_l/m) + m_w/(2m) − m_l/(4m).

Checked by solving the 3×3 membrane-shell problem with the liquid in 60 digits
(mpmath 1.3.0): c₂ = 2.8 dry and 1.8454545 with m_l = 10 m_w at ν = 0.3, as (9) says.
A beam with (8) and with J of the wall has c₂ = 2 + ν + m_w/(2m), so for a full tank it
is slightly too soft: its frequency is 0.24 % low at kR = 0.1, 0.70 % at 0.176 (the first
mode of a 120 m vehicle of radius 4.5 m) and 3.0 % at 0.5. That error is accepted: the
stiffness of the vehicle must not depend on how full the tanks are, because the contract
keeps K while propellant drains.

Stringers, joints and domes are not in (1). A caller adds them to the station table.

## 3. Bending

### 3.1 Equations

The energies of a beam whose sections turn by ψ are

- (10) U = ½∫[EIψ′² + κGA(v′ − ψ)²]dx,
- (11) T = ½∫[m v̇² + Jψ̇²]dx + ½Σ_p[M_p v̇² + I_pψ̇²] at x_p.

Hamilton's principle gives, with M = EIψ′ and Q = κGA(v′ − ψ),

- (12) Q′ = m v̈, M′ + Q = Jψ̈,

and at a free end M = Q = 0 as natural conditions: they need not be imposed on a
trial shape. With κGA → ∞ the strain vanishes, ψ = v′, and (EIv″)″ + m v̈ − (Jv̈′)′ = 0,
which without J is Wie's (8.32). At a pinned end v = 0, at a clamped end v = ψ = 0.

### 3.2 Exact solutions for tests

Uniform, J = 0, κGA = ∞, with β = kℓ and ω = β²√(EI/mℓ⁴):

- (13) free–free cosh β cos β = 1: β = 4.730040745, 7.853204624, 10.99560784, and
  β = 0 twice;
- (14) clamped–free cosh β cos β = −1: β = 1.875104069, 4.694091133, 7.854757438;
- (15) pinned–pinned: β = nπ.

(13) gives ω = 22.3733 and 61.6728; Wie prints 22.373 and 61.672 below (8.37). At unit modal
mass φ(0)² = 4/(mℓ) for every free–free mode.

For uniform pieces of any beam (10)–(11), harmonic motion makes (12) a linear system
for z = (v, ψ, M, Q):

- (16) v′ = ψ + Q/κGA, ψ′ = M/EI, M′ = −Q − ω²Jψ, Q′ = −ω²m v,

with the jumps ΔM = −ω²I_pψ and ΔQ = −ω²M_p v at a point mass. The product of the matrix
exponentials carries z from end to end. Frequencies are the zeros of the 2×2 minor that
the end conditions select. This transfer matrix shares nothing with the element below
except (10) and (11); the tests use it.

### 3.3 The element

Nodes carry v and ψ. An element of length l has four nodal values and two internal
ones, s₀ and s₁, the constant and linear part of its shear strain. With
D = (v₂ − v₁)/l − (ψ₁ + ψ₂)/2,

- (17) γ = s₀ + (1 − 2ξ)s₁,
- (18) ψ = (1 − ξ)ψ₁ + ξψ₂ + 6ξ(1 − ξ)(D − s₀),
- (19) v = v₁ + l[ξψ₁ + ½ξ²(ψ₂ − ψ₁) + (3ξ² − 2ξ³)(D − s₀) + ξs₀ + ξ(1 − ξ)s₁].

Differentiating (19) returns ψ + γ, so (17) is the strain of (18) and (19) and not a
second assumption. At ξ = 1 the bracket in (19) is (ψ₁ + ψ₂)/2 + D, hence v = v₂.
As rows acting on q = (v₁, ψ₁, v₂, ψ₂, s₀, s₁), with d = (−1/l, −½, 1/l, −½, −1, 0):

- (20) N_ψ = (0, 1 − ξ, 0, ξ, 0, 0) + 6ξ(1 − ξ)d, N_γ = (0, 0, 0, 0, 1, 1 − 2ξ),
  N_v = (1, l(ξ − ξ²/2), 0, lξ²/2, lξ, lξ(1 − ξ)) + l(3ξ² − 2ξ³)d,
  N_ψ′ = [(0, −1, 0, 1, 0, 0) + 6(1 − 2ξ)d]/l, N_v′ = N_ψ + N_γ;
- (21) K_e = ∫(EI N_ψ′ᵀN_ψ′ + κGA N_γᵀN_γ)dx,
  M_e = ∫(m N_vᵀN_v + J N_ψᵀN_ψ)dx + Σ_p(M_p N_vᵀN_v + I_p N_ψᵀN_ψ).

**The option.** Without s₀ and s₁ the strain is zero, ψ = v′, and (19) is the Hermite
cubic. This is the Euler–Bernoulli element, with rotary inertia if J > 0. With them it is
the Timoshenko element. The mode functions of both are read off the same formulas.

What the element has:

- **No locking.** The spaces are ψ ∈ P₂ and v′ − ψ ∈ P₁ independently. As κGA → ∞ the
  internal values go to zero and the Hermite element is left, not a stiffer one.
- **Bounds.** v and ψ are continuous, (21) is exact (section 9.2), so this is
  Rayleigh–Ritz on (10)–(11): every frequency is above the exact one. A bisected mesh
  contains the shapes of the coarse one, so the frequencies fall when it is refined.
- **Fourth order.** For constant coefficients the best approximation on an element has
  exact v and ψ at the nodes, and its ψ′ and γ are the projections of the exact ones on
  P₁. (∫ψ over the element is then exact too, because x ∈ P₁, so v closes.) The error of
  projecting a function g on P₁ is, to leading order, g″l²/12 times the Legendre
  polynomial P₂, whose mean square is 1/5. Hence for unit modal mass
  - (22) λ_h − λ = (l⁴/720)∫[EIψ‴² + κGAγ″²]dx + higher order.

  For a uniform Euler–Bernoulli beam ψ‴ = k⁴v and EIk⁴ = mλ, so λ_h/λ − 1 = (kl)⁴/720.
  The order stays four where the properties are smooth in each element.
- **Jumps inside an element.** At a point mass Q jumps by −λM_pv and M by −λI_pψ, see (16). So γ
  and ψ′ have steps there, and ψ′ has a kink besides. Where the mass per length jumps by Δm, γ
  has a kink. The projection on P₁ of a step s at ξ = a leaves the mean square s²b(1 − 3b) with
  b = a(1 − a); that of a kink, where the derivative changes by s, leaves s²l²b³/3. An element
  with a point mass in it therefore adds to (22)
  - (22a) lb(1 − 3b)[(λM_pv)²/κGA + (λI_pψ)²/EI] + l³(b³/3)(λM_pv)²/EI,

  and one with a step of Δm adds l³(b³/3)(λΔm v)²/κGA. With shear a point mass inside an element
  costs first order. An axial force does the same when (44) is solved, because Q jumps by Fv′
  there. Both get nodes, section 9.1. The end of a column of liquid costs third order and gets
  none.
- **Statics.** For a uniform element, eliminating s₀ from (21) divides the Hermite
  entries by 1 + Φ, Φ = 12EI/(κGA l²), as far as they come from D. With
  k = EI/(l³(1 + Φ)):
  - (23) K = k [[12, 6l, −12, 6l], [6l, (4 + Φ)l², −6l, (2 − Φ)l²],
    [−12, −6l, 12, −6l], [6l, (2 − Φ)l², −6l, (4 + Φ)l²]],

  which is exact for loads at the nodes. The internal values are kept in the eigenproblem
  because their inertia matters: with (23) and its shapes alone the error of the
  frequencies is l²ω²m/(12κGA), only second order.

Without J, the rotation of a shear-flexible beam has no inertia. The method of section 6
allows this.

**One element.** A free uniform beam as one Hermite element gives λ = 720 and 8400 in
units of EI/(mℓ⁴), from Wie's matrices (8.45), against 500.564 and 3803.54.

## 4. Torsion

U = ½∫GJϑ′²dx, T = ½∫J_x ϑ̇²dx + ½ΣC_pϑ̇², and at a free end GJϑ′ = 0. For a thin slice
of a body the moment of inertia about x is the sum of those about y and z, so

- (24) J_x = 2J.

An inviscid liquid does not turn with its tank and does not appear. A uniform shaft has
ω_n = (nπ/ℓ)√(GJ/J_x).

## 5. Axial motion

### 5.1 What holds the liquid

In bending the wall pushes the liquid sideways. Along the axis an inviscid liquid slides
past the wall, and only the tank bottom and the pressure hold it. So the liquid has its
own axial displacement w(x, t), averaged over the section, beside u of the wall. The
coupling runs through the bottom and through the hoop strain of the wall.

- **A5.** The pressure is uniform over a section and its hoop loads act without the
  inertia of the wall's radial motion. The wall is a membrane.
- **A6.** The column is a cylinder of area A = πR² from its bottom x_b to its free
  surface x_b + h, or what a rigid core leaves of it, (25a). A dome's volume is
  counted in an equivalent height.

The stretching of the wall by ε_θ opens the section by 2ε_θ, so p = −K_l(w′ + 2ε_θ).
The wall carries N_θ = C(ε_θ + νu′) = pR, hence ε_θ = pR(1 − ν²)/(Et) − νu′. Eliminating
ε_θ,

- (25) p = −K_e(w′ − 2νu′), 1/K_e = 1/K_l + 2R(1 − ν²)/(Et).

The axial force in the wall is 2πR·C(u′ + νε_θ) = 2πR(Et u′ + νpR), so

- (26) F = EA u′ + 2νAp.

Both follow from one energy, which makes the coupled problem symmetric:

- (27) U = ½∫EA u′²dx + Σ_c{½∫A K_e(w′ − 2νu′)²dx + ½k_b[w(x_b) − u(x_b)]²},
- (28) T = ½∫m_w u̇²dx + ½ΣM_p u̇² + Σ_c ½∫ρA ẇ²dx.

**Round a core.** A feed line through the tank leaves the liquid an area A < πR². With liquid on
both sides of its wall the line hardly gives, and the hull still opens by 2πR²ε_θ. That is the
part 2αε_θ of the liquid's own area, α = πR²/A, so with p = −K_l(w′ + 2αε_θ) the same steps give

- (25a) p = −K_e(w′ − 2ανu′), 1/K_e = 1/K_l + 2αR(1 − ν²)/(Et).

The pull on the wall in (26) is still that of the hoops, 2πR²νp = 2(αν)Ap. So (26) to (32) hold with
αν in place of ν, and that product is what the field `wall_poisson_ratio` takes. The formula (25) in
an annulus misses the part 1 − 1/α of the give of the hoops.

Check: ∂/∂u′ of the density in (27) is EA u′ − 2νAK_e(w′ − 2νu′), which is (26). The natural
conditions are p = 0 at the free surface, pA = k_b[u(x_b) − w(x_b)] at the bottom, and a
wall that takes up the load of the bottom there: F(x_b⁺) = F(x_b⁻) + pA.

For a 9 m tank with a 4 mm steel wall 2R/(Et) is about 1/(9 × 10⁷ Pa), while K_l of
liquid oxygen is about 10⁹ Pa. The wall, not the liquid, sets the wave speed
c = √(K_e/ρ): about 270 m/s.

### 5.2 The tank bottom

- (29) k_b = pA²/ΔV,

with ΔV the volume that the bottom gives under the uniform pressure p: the force is pA and
the mean displacement ΔV/A. For a hemisphere of the cylinder's radius, thickness t_b, as a
membrane: the stress is pR/(2t_b) in both directions, the radius grows by
pR²(1 − ν)/(2Et_b), so ΔV = 2πR² times that and

- (30) k_b = πEt_b/(1 − ν).

The bending of the shell near the joint, where cylinder and dome want to grow by
different amounts, is left out. For other shapes the caller supplies k_b.

### 5.3 Exact solutions for tests

A column on a rigid bottom in a wall that is fixed axially (u = 0): k = (2n − 1)π/(2h),

- (31) ω_n = (2n − 1)(π/2)c/h, and the mass that mode n carries under a uniform
  acceleration of the bottom is 8m/(π²(2n − 1)²).

If instead the wall has no mass and nothing holds its upper end, then F = 0, u′ = −2νP/EA by
(26), and w′ = −P[1/(AK_e) + 4ν²/EA]. With (25) the bracket is [1/K_l + 2R/(Et)]/A: Poisson's
ratio drops out, and (31) holds with this modulus in place of K_e. This is the pressure wave of
a pipe with expansion joints, (25) that of a pipe held along its axis. Round a core the bracket is
[1/K_l + 2αR/(Et)]/A.

In general, for z = (u, F, w, P) with P = pA and harmonic motion,

- (32) u′ = (F − 2νP)/EA, F′ = −ω²m_w u, w′ = 2νu′ − P/(AK_e), P′ = ω²ρA w,

F jumps by −ω²M_p u at a point mass and by P at a bottom, where P = k_b(u − w). P = 0 at
the surface and F = 0 at the ends.

### 5.4 The one-mass models of the reports

Let the liquid's weight in the apparent gravity be L = ρAha and let F pull at the top of
the wall. Then P = L(1 − z/h) at the height z above the bottom. With an incompressible
liquid 1/(AK_e) = 4(1 − ν²)/EA, the ν² of (32) and of K_e cancel, and

- (33) u′ = (F − 2νP)/EA, w(z) − w(0) = [2νFz − 4L(z − z²/(2h))]/EA.

The stretch e of the wall and the mean displacement w̄ of the liquid from a rigid bottom
follow by integration,

- (34) (e, w̄) = (h/EA)[[1, ν], [ν, 4/3]] (F, −L).

This is CR-936's (51) for a flat rigid bottom. At mid-height (33) gives 3/2 instead of 4/3,
and with 3/2 the inverse of the matrix gives Pinson's worked example (E = 10⁷ psi,
t = 0.05 in, R = 60 in, ν = 1/3, h = 45 in): 2.0106, 1.0053 and 3.5186 million lb/in
against his 2.011, 1.005 and 3.519. With F = 0 the shape (33) is a parabola. Relative to w̄ it
has the static stiffness 3AK_e/h and the kinetic mass ∫w²dz/(h w̄²) = 1.2 times the
liquid, the factor that TN D-5159 uses, and so ω = √2.5 c/h = 1.5811 c/h, 0.66 % above
(31).

### 5.5 The element

Both u and w are quadratic between three equally spaced nodes,

- (35) N = ((1 − ξ)(1 − 2ξ), 4ξ(1 − ξ), ξ(2ξ − 1)), N′ = (4ξ − 3, 4 − 8ξ, 4ξ − 1)/l,

and (27), (28) give the matrices; with s = w′ − 2νu′ a row over the six values. The twist
uses the same element with GJ and J_x. The derivation of (22) applies word for word:
λ_h − λ = (l⁴/720)∫EA u‴²dx + …, and λ_h/λ − 1 = (kl)⁴/720 for a uniform bar. The
wall's strain jumps at a tank bottom and at a point mass, and the pressure has a kink at
the free surface, so all three are nodes here.

## 6. Rigid motion and the eigenproblem

Harmonic motion of the assembled values q solves Kq = λMq. K is singular: a free beam
translates and turns without strain, v = 1 and v = x − x_c with ψ = v′, all other values
zero. A bar has u = w = 1, a shaft ϑ = 1. With one pinned end only the rotation about the
pin remains; a clamped end or two pins leave nothing.

A solver that sees these modes returns them as λ = 0 ± ελ_max, and on a fine mesh
ελ_max is not small against λ₁. The rigid modes are known, so they are taken out before.

Let the columns of 𝓡 be the r rigid modes, made orthonormal by Gram–Schmidt with M, so
𝓡ᵀM𝓡 = 1 and K𝓡 = 0. Choose r values whose suppression holds the beam and strains
nothing: v and ψ at the aft node; ψ there if that end is pinned (if only the fore end is, ψ
at that one); u or ϑ at the aft node. Every elastic mode is

- (36) q = q_c + 𝓡α, α = −𝓡ᵀMq_c,

with q_c zero in the suppressed values: the first equation takes away the rigid motion
that those values describe, the second is orthogonality to 𝓡. Then

- (37) qᵀKq = q_cᵀKq_c, qᵀMq = q_cᵀWq_c, W = M − (M𝓡)(M𝓡)ᵀ,

and λ is stationary where, in the remaining values,

- (38) W_c q_c = μK_c q_c, μ = 1/λ.

K_c is positive definite, W_c is symmetric and need not be definite. So the generalized
symmetric solver of `cosmos_numerical` takes W_c as its first matrix and K_c as its
second, returns q_c with q_cᵀK_cq_c = 1, and the largest μ are the lowest frequencies.
What this buys:

- the rigid modes are not in the spectrum; nothing has to be recognized by its size;
- the absolute error of the solver, about εμ_max, is a relative error ε of λ₁ and ελ_i/λ₁
  of λ_i: the modes that are wanted are the accurate ones;
- values without inertia (ψ when J = 0) give μ = 0 and stay out of the way.

Afterwards q = (q_c + 𝓡α)/√μ has unit modal mass. One more projection on the complement of
𝓡 removes the rounding of (36). The first value from the aft end that exceeds √ε times
the largest is made positive: φ(x_a) > 0 at a free aft end.

## 7. Axial load

### 7.1 The work of compression

A bent axis keeps its length, so a point at station x is drawn toward the origin by
½∫₀ˣv′²dx. In axes that accelerate with the vehicle, a mass M_k feels M_k a aft, and an
external axial force F_d (positive toward the nose, as in the contract) acts at x_d. Their
potential energy is

- (39) V = −½Σ_k a M_k∫₀^{x_k}v′²dx + ½Σ_d F_d∫₀^{x_d}v′²dx = −½∫N(x)v′²dx,
- (40) N(x) = a·(mass ahead of x) − Σ(axial forces ahead of x).

(The second form counts from the aft end; it equals the first because the axial forces,
thrust included, add up to a times the mass.) Thrust at the aft end lies ahead of nothing
and drops out. Drag D on the nose has F_d = −D and adds D everywhere. So the stiffness in
any set of shapes is reduced by

- (41) (K_N)_ij = ∫N v_i′v_j′dx = a Σ_k M_k S_ij(x_a, x_k) − Σ_d F_d S_ij(x_a, x_d),
  S_ij(x₁, x₂) = ∫_{x₁}^{x₂}v_i′v_j′dx,

which is linear in the load. The first sum is the contract's G: `K − aG`. The slope is
that of the axis, v′, because the axis is what shortens; the section's rotation ψ differs
from it by the shear strain.

### 7.2 Liquid and pressure

(40) counts the liquid at its own station although the wall does not carry its weight
there. Reason: consider the slice of liquid between x and x + dx in a bent tank. The
pressure on its ends acts along the axis, t = (1, v′), so the liquid pushes the wall with

- (42) f = −(pA t)′ − ρAa e_x, lateral part f_y = −(pAv′)′,

and the axial part −(pA)′ − ρAa is zero in a cylinder. A compression N_w of the wall
itself loads the beam with −(N_wv′)′. The two add, and N_w + pA = N is the total axial force
through the section. At a tank bottom N_w rises by exactly the pA that the liquid
stops carrying, so N has no jump there.

**Ullage pressure does not appear.** A uniform pressure p₀ in a closed tank adds p₀A to pA
and, through the closed ends, the tension p₀A to the wall: N_w changes by −p₀A and N not at
all. The same from energy: a tube whose axis keeps its length encloses the same volume
when it bends, V = ∫A(1 − y_cv″)ds = Aℓ with the centroid y_c of the section on the
axis, so the pressure does no work. A pressurized tank is not stiffer as a beam. What
pressure raises is the *strength*: its axial tension and its hoop stress delay the local
buckling of the wall. This module does not predict local buckling.

### 7.3 The thrust turns with the structure

The thrust T acts along the tangent at the mount, x_e. In body axes it has the lateral part
Tψ(x_e), whose generalized force is Tφ_i(x_e)ψ_j(x_e)η_j. The stiffness of a flying
vehicle in elastic shapes is therefore

- (43) K_total = K − K_N − Tφ_i(x_e)ψ_j(x_e),

and the last matrix is not symmetric. The contract applies both terms in
`cosmos_flight::simulation`. This module supplies K, K_N, φ_i and ψ_i.

Uniform free–free beam, first mode, unit end displacement (modal mass mℓ/4): the terms are
−6.185T/ℓ and +4.647T/ℓ (`ThrustVectorControl.md`, section 9.3). The second alone would raise
the frequency; together they lower it by 1.538T/ℓ. The exact values, from the power
series of v⁗ + T[(1 − x)v′]′ = ω²v with v″(0) = v‴(0) = 0, v″(1) = v‴(1) = 0 in units
of EI, m and ℓ (mpmath 1.3.0, 30 digits), are

| Tℓ²/EI | ω₁² | ω₂² |
|---|---|---|
| 0 | 500.563901740 | 3803.53708050 |
| 5 | 470.019327201 | 3688.12528414 |
| 25 | 353.093719592 | 3219.72861255 |
| 50 | 225.710497718 | 2612.03954697 |
| 100 | 194.554351616 | 1160.20732957 |
| 109.689192 | 532.3786 | 532.3786 |

ω₁ does not reach zero. At the last line the two frequencies meet and the beam flutters.

### 7.4 Buckling

The load factor f at which a shape other than a rigid motion needs no force to stay bent
solves Kq = fK_Nq. The rigid translation is in the null space of both matrices. The rigid
rotation 𝓻 has K𝓻 = 0 and 𝓻ᵀK_N𝓻 = ∫N dx, so it is a solution with f = 0: a dead load tips a
free beam over. Every other solution has 𝓻ᵀK_Nq = 0, and the steps of section 6 apply with
K_N in place of M:

- (44) q = q_c + α𝓻, W = K_N − (K_N𝓻)(K_N𝓻)ᵀ/(𝓻ᵀK_N𝓻), W_cq_c = νK_cq_c, f = 1/ν for the
  largest ν > 0,

with v and ψ suppressed at the aft node, and without the rotation if the ends hold it. If no ν is
positive, the load never buckles the beam. Known cases, in units of EI/ℓ²:

- (45) uniform P: pinned π², clamped–free π²/4; with shear P = P_E/(1 + P_E/κGA) for the
  pinned beam. Proof: with v = sin kx, ψ = b cos kx, (12) without inertia gives
  b = kκGA/(κGA + EIk²) and P = κGA(1 − b/k);
- (46) uniform beam under its own weight, clamped below: θ = v′ obeys Airy's equation, and
  J_{−1/3}(⅔√T) = 0 gives T = mgℓ = 7.83734744;
- (47) free beam pushed at its end by a force of constant direction: θ″ + T(1 − x)θ = 0
  with θ′ = 0 at both ends, so J_{2/3}(⅔√T) = 0 and T = 25.6381814;
- (48) clamped–free beam of two parts, stiffness EI₁ over the length ℓ₁ at the clamp and EI₂
  over ℓ₂, under P at the tip: tan k₁ℓ₁ tan k₂ℓ₂ = k₂/k₁, k_i = √(P/EI_i).

**The limit of shear.** However short a pinned beam is, (45) keeps P below κGA. In general f cannot
pass the smallest κGA/N(x): let v change in a narrow place only and keep ψ = 0, then
qᵀ(K − fK_N)q = ∫(κGA − fN)v′²dx. In a beam so short that this decides (κGAℓ²/EI below about ten),
the shape concentrates at that section and the computed f comes down to the limit with the first
order of l.

Example: the column of (46) with κGA equal to its weight and EI to its weight times ℓ². In units of
the weight and ℓ, N = 1 − x, and with the v′ = ψ/x that makes it smallest,
qᵀ(K − K_N)q = ∫(ψ′² + ψ² − ψ²/x)dx. For ψ(0) = 0, ∫ψ²/x dx ≤ 0.692∫ψ′²dx (the extreme is
√x J₁(2√(μx)) with J₀(2√μ) = 0, 1/μ = 0.692), so this is positive and f = 1 exactly. A strain in the
lowest element alone gives f_h ≤ 1/(1 − 0.2113 l/ℓ). In the stack of section 13 N reaches 12 % of κGA
at the critical load.

The compression in (39) follows the axis, whose slope is v′. If it stayed normal to the section
instead, v′² would become v′² − (v′ − ψ)², and the same calculation for the pinned beam gives
P(1 + P/κGA) = P_E instead of (45). The two differ by the fraction (P/κGA)² of the critical load,
at most 1.4 % for the stack of section 13. The contract's G has v′, and so has this module.

For a rocket, (47) is the number that matters. Silverberg and Beal show that a vehicle whose
gimbal follows its attitude diverges at the same thrust, whatever the gain: the
controlled vehicle at rest is the buckled shape of (47), turned until the gimbal angle
fits. Without control the limit is the flutter of section 7.3, four times higher.

## 8. The modal basis

**Normalization.** Unit modal mass: ∫m φ_iφ_j dx + ∫Jψ_iψ_j dx + points = δ_ij. A bending or
axial shape has the unit 1/√kg, its slope 1/(m√kg), a twist 1/(m√kg), and η_i the unit
m√kg. Stiffness: K = diag(ω_i²). For a coordinate that is the displacement at a station x_r,
divide the shapes by φ_i(x_r); the modal mass is then 1/φ_i(x_r)².

**Sign.** The first value that exceeds √ε of the largest one in magnitude is positive. The values
are counted from the aft end: in bending v and ψ of a node, then s₀ and s₁ of the element ahead of
it; in bars the wall and then the columns of liquid. So a shape is positive at a free aft end, and
at a pinned one the section turns by a positive angle.

**Values at a station.** Displacement (19), rotation (18), and slope of the axis, the sum of
(17) and (18). The strain jumps with κGA and at a point mass. At a node the slope is that of
the element ahead of it, at the fore end that of the last one. Outside the beam the
functions return an error: nothing is extrapolated.

**For `flexible_body`.** Each of the N generalized coordinates is given a bending mode in y
or z, an axial mode, a torsional mode, or nothing (a slosh coordinate). The section at x has

| `BeamSection` | value |
|---|---|
| `lateral_y`, `lateral_z` | φ_i(x) |
| `slope_y`, `slope_z` | ψ_i(x) |
| `axial` | u_i(x) for the structure, w_i(x) for a slice of liquid |
| `torsion` | ϑ_i(x) |

The field `slope` receives ψ and not v′, because `flexible_body` uses it to turn the section
and everything mounted on it: rings of wall, engines, gyroscopes. Without shear the two
are equal. For the axial force that shortens the axis, (41) uses v′.

For the reference loading, the particles built from these sections reproduce M = 1 and no
coupling to translation and rotation. For any other loading `flexible_body` computes the
coupling from its own particles, K stays, and K_N comes from (41) with the masses of the
moment. `slope_products(x₁, x₂)` returns S, so that G = Σ_k M_kS(0, x_k) for any table of
masses. The contract counts from the gimbal plane, x = 0, so the beam should begin there.

**Damping.** Each mode is the damped oscillator η̈ + 2ζωη̇ + ω²η = φᵀF of `oscillator.tex` and
of Wie (1.226). The ratio ζ is an input: neither these equations nor the books give it.
Wie (8.57)–(8.64) shows what a material would do: ζ ∝ ω if the stress has a part
proportional to the strain rate, constant ζ for a stress that lags by a fixed angle. Tests
of joints and tanks decide.

## 9. Numerical method

**9.1 Mesh.** Every interval between distinct stations is cut into equal elements, as few as
keep each at or below the length l_max the caller gives. For an interval L that is
⌈(L/l_max)(1 − √ε)⌉: a difference of stations that is three limits long up to rounding gets
three elements and not four. Point masses are nodes too, and so are axial forces in (44), by
(22a). The ends of liquid columns are nodes in bars only: in bending the frequencies then vary
smoothly while a surface passes through the elements.

A node at the distance d from a station brings a short element. Its rounding error grows like
ε(ℓ/d)³ in bending, section 9.3, and like εℓ/d in bars. To do without the node costs a part d/ℓ,
in bending by (22a) with b ≈ d/l. The two are equal for d of the order ε^¼ℓ and ε^½ℓ. So nothing
nearer than 4ε^¼ℓ (bending, 0.5 mm in a metre) or √ε ℓ (bars) to a station or to another such node
gets a node of its own; of two neighbours the aft one gets it. The factor 4 leaves a margin of 64
in rounding. In bending the mass still acts at its own place inside the element; in bars it acts
at the node, which moves it by less than 2 µm in 100 m.

**9.2 Quadrature.** The integrands are polynomials between the breaks of the integrand: the
degree is 7 for m N_vᵀN_v with linear m, and 6 for N(x)N_v′ᵀN_v′ with quadratic N. Four Gauss
points on each piece are exact to degree 7. Pieces end at nodes, at the ends of liquid
columns, and for N(x) also at point masses, at forces, and at the stations of the table that the
masses come from. The mass ahead of x is summed in closed form: trapezoids of the linear tables,
ρA(x_b + h − x) for liquids, and whole point masses.

**9.3 Round-off.** The entries 12EI/l³ of K hold a relative error ε, and rounding does not know
that a rigid motion strains nothing: the errors act like springs to ground. Short elements and
stiff parts therefore spoil the lowest frequencies first. To first order an error δK of the reduced
stiffness and δW of the reduced mass change μ in (38) by qᵀδWq − μqᵀδKq when qᵀK_cq = 1. With
independent errors of relative size ε in every term that was added,

- (49) δλ/λ ≈ ε {Σ_ij [(q_iK_ijq_j)² + (q_iŴ_ijq_j/μ)²]}^½, Ŵ_ij = |M_ij| + Σ_k|(M𝓡)_ik(M𝓡)_jk|,

over the values that are kept. For (44) the load matrix stands for M, and
|(K_N𝓻)_i(K_N𝓻)_j/(𝓻ᵀK_N𝓻)| for the sum. A mode or a load factor is refused if (49) exceeds 10⁻³.
In double precision that takes an element at the nose shorter than about 10⁻⁴ of the beam, or
stiffnesses 10⁹ apart; in single precision a free uniform beam of 10 elements passes and one of 15
does not. Compared once in single against double precision, 780 frequencies and load factors (bending,
axial, torsion, buckling; 3 to 30 elements, stiffness jumps from 10⁻³ to 10³, slivers of ℓ/50, end
masses of 100mℓ) were wrong by no more than 1.6 times (49) wherever (49) was above 10⁻⁵.

A beam that is pulled has no positive ν in (44), but rounding can put one there, some 10⁻¹⁴ of the
largest |ν| and with a (49) above one. So a positive ν that (49) calls spoiled and that is below √ε
times the largest |ν| counts as zero: the load never buckles the beam. A factor hidden by this rule
would be more than 1/√ε times the one at which the reversed load buckles it.

Below that the solver's own error is left. It is at most nεμ₁/μ for a problem of n values and in
practice far smaller: 6 · 10⁻⁴ where that bound was 0.2. A mode whose bound reaches one cannot be
told from a value without inertia and is refused.

**9.4 Cost.** Dense matrices of order n take n² storage and the cyclic Jacobi method about
10n³ operations. n = 4N_e + 2 in bending. More than 500 elements are refused.

**9.5 How many elements.** (22) with kl ≤ 1 for the highest mode wanted keeps every
frequency within 0.07 %, and kl ≤ ½ within 0.005 %. For mode i, kℓ ≈ (i + ½)π.

## 10. What is refused

- Table: fewer than two stations; stations not ascending, more than two at one place, a jump at an
  end; stiffnesses and mass per length not positive; inertias negative; a point mass or a column
  of liquid outside the beam; anything not finite.
- Shell and liquid: a property that is not positive; a Poisson's ratio outside [0, ½]; a core that
  leaves the liquid less than 2ν of the section, for which αν passes ½; a wall
  thicker than a tenth of the radius. At that limit (1) is a quarter of a percent below the exact
  annulus, whose second moment is πR³t(1 + t²/4R²). A thickness in millimetres is refused by it.
- Mesh and modes: an element length that is not positive; more than 500 elements; a result that
  (49) calls spoiled; more modes than the mesh has with inertia, for example any torsion when J =
  0; a column of liquid so short that both its ends are one node (only when axial modes are
  wanted).
- Load: not finite, or outside the beam; masses of a beam with other ends than that of the modes;
  in (44) a free beam with ∫N dx = 0.
- Use: a station outside the beam or the liquid, a mode or column that does not exist, and the
  same mode on two coordinates (the mass matrix of `flexible_body` would be singular).

## 11. Tests

| | Property | From |
|---|---|---|
| T1 | Uniform free–free, clamped–free, pinned, clamped beams, and one pinned at one end only (tan β = tanh β), against (13)–(15); halving the elements divides the error by 16, and the error is (kl)⁴/720 of λ | (13)–(15), (22) |
| T2 | One free element gives 720 and 8400 | Wie (8.45) |
| T3 | Modes are orthogonal to each other and to v = 1, v = x under an integration over the vehicle that uses only the public shapes; each has the sign of section 8, also when a heavy engine leaves its end nearly at rest | (36) |
| T4 | Timoshenko tends to Euler–Bernoulli at order (R/ℓ)²; no locking at κGAℓ²/EI = 10⁸ with four elements; exact frequencies by (16), with the error that (22) predicts; a pinned beam against the wave that fits it, (κGAk² − mω²)(EIk² + κGA − Jω²) = (κGAk)² with k = nπ/ℓ | 3.3, (12), (22) |
| T5 | A stepped beam with engines, an interior mass, liquid and shear against (16); a mass between stations keeps the fourth order, and one too near a station for a node costs (22a); a tapered beam against (16) in many uniform pieces | (16), (22a) |
| T6 | Frequencies lie above the exact ones and fall on bisection | 3.3 |
| T7 | Rotary inertia alone: 18.275705881 and 42.592497149 for J/m = (ℓ/10)² | flexible-body note |
| T8 | A very heavy mass at one end turns the free beam into a cantilever | (14) |
| T9 | Shaft and bar: nπ, or odd multiples of π/2 with one end held (a pin holds the bar and not the shaft); a shaft with end inertias against its transcendental equation | section 4 |
| T10 | Liquid column on a rigid bottom: (31), frequencies and carried masses; the same in a wall without mass, whose modulus is free of ν, also round a core; tank between dry walls and two tanks against (32); the liquid at both of its ends | (25a), (31), (32) |
| T11 | Axial modes are orthogonal to each other and to u = w = 1 | (36) |
| T12 | K_N equals the sum over masses in (41), integrated independently, also for a drained vehicle whose table has other stations and a payload that the modes have no node for; a rigid rotation gives the first moment of the mass | (41) |
| T13 | Buckling: (45), (46), (47), (48); a clamped beam pushed at a point below its top buckles like the part below; a stubby column shears off at its foot; a hanging beam never buckles, on any mesh; a free beam in net tension buckles where it is compressed, k tan 0.7k = q tanh 0.3q | 7.4, (22a) |
| T14 | Follower thrust: the one-mode terms and the table of section 7.3 from (43) in all elastic modes of 20 elements; the two frequencies meet between 109 and 110.5 | (43) |
| T15 | The shell helper against the exact annulus and the growth of a sphere; (8) and (9) against the waves of the membrane shell with liquid | (1), (8), (9) |
| T16 | The particles of `flexible_body` built from the sections have M = 1 and no coupling to rigid motion | section 8 |
| T17 | Lengths, masses and times scaled by arbitrary factors scale frequencies, shapes and load factor | units |
| T18 | Every refusal of section 10 | section 10 |
| T19 | Single precision, which carries ten elements and not fifteen; an interval of three limits up to rounding has three elements; an element of 10⁻⁴ ℓ; a part 10⁶ times stiffer, against (16); a film of liquid leaves the dry axial frequencies | 9.3 |
| T20 | The numbers of section 13, and the same stack against (16) | section 13 |

## 12. Constants

| Constant | Value | Source |
|---|---|---|
| Quadrature points | 4 | exact to degree 7, section 9.2 |
| Limit on (49) | 10⁻³ | choice: a frequency then keeps three digits |
| Largest number of elements | 500 | choice, section 9.4 |
| Distance below which a mass, a force or an end of liquid gets no node | 4ε^¼ℓ in bending, √ε ℓ in bars | the balance in section 9.1; the factor 4 is a choice |
| Largest thickness of a shell | R/10 | choice: (1) stays within ¼ % |
| Coefficients in (17)–(20), (35) | | derived |

No material property is stored. Stiffnesses, masses and damping ratios are inputs.

## 13. A stack like Starship

**An estimate.** Both stages of block 3, full. The dimensions are measurements by third parties on
photographs, the dry masses one published estimate. The sources were collected on 2026-12-25; the
module `cosmos_flight::starship` is the place for such data, and the table here only records what
the test T20 uses. x counts from the gimbal plane of the booster, taken 2.45 m above the exits of
its outer nozzles; the skirt edge of the ship is at x = 69.85 m.

| Input | Value | Kind and source |
|---|---|---|
| Wall, both stages | R = 4.5 m, t = 3.97 mm | reported [G, W] |
| E of the tank walls at 90 K, elsewhere at 293 K | 214.1 and 199.5 GPa | fit for 304 steel [N] |
| Density, ν of steel | 7900 kg/m³, 0.3 | assumed; the density gives a ring its reported 1622 kg |
| Stringers, doublers, domes | none | their stiffness is not public |
| Tank walls | x = 0 to 65.85 and 75.75 to 101.75 m | measured and estimated [G] |
| Truss between the stages, 65.85 to 69.85 m | as stiff as the wall | assumed |
| Nose | tangent ogive 13.7 m long from x = 108.25 m; radii 4.5, 4.245, 3.461, 2.090, 0.496 m at 0, 3.425, 6.85, 10.275, 13 m, cut there | measured [G] |
| Dry mass of booster and ship | 319 t and 126 t | published estimate [D] |
| Engines | 33 at x = 0 and 6 at 73.05 m, 1720 kg each | official for the sea-level engine with its hardware [X] |
| Rest of the dry mass | on each stage's wall in proportion to its area | assumed |
| Propellant | 3650 t and 1600 t, 3.6 parts oxygen to one of methane | official [S, F] |
| Oxygen at 70 K, methane at 95 K, 6 bar | 1237.8 and 446.1 kg/m³, ρc² = 1.412 and 1.008 GPa | CoolProp 8.1.0; the temperatures are assumed |
| Booster oxygen, round a methane tube of 3 m | x = 0.25 to 41.06 m | estimated from the volumes |
| Booster methane, in the tube and above | 0.25 to 42.85 and 42.85 to 66.08 m | same; the liquid in the tube on hoops as soft as the hull's: assumed |
| Ship oxygen, methane | 74.25 to 90.15 and 90.55 to 102.81 m | same; a bottom lies 1.5 m, the mean depth of a 2:1 dome, below the edge of the dome |
| Tank bottoms | (30) with t_b = t | assumed; axial motion only |
| Thrust at lift-off | 80.81 MN | official [S] |

[G] *Starship and Super Heavy dimensions*, github.com/spacecraft-models/starship. [W] *SpaceX
Starship (spacecraft)*, Wikipedia. [N] NIST, *Material Properties: 304 Stainless*. [D] Herberhold
et al., CEAS Space Journal, 2025, doi 10.1007/s12567-025-00625-8. [S]
spacex.com/vehicles/starship. [X] SpaceX on X, 2024-08-03. [F] FAA, *Final Programmatic
Environmental Assessment*, 2022. Addresses are in `citations.json`.

Free–free bending with elements of at most 10 m. Against transfer matrices the first frequency of
every loading is right to 0.01 %, the others to 0.3 %:

| Loading | f₁, f₂, f₃ in Hz |
|---|---|
| Full, 5695 t | **0.72**, 1.79, 3.10 |
| the same without shear and with rotary inertia | 0.74, 1.94, 3.66 |
| with 100 t of payload at x = 105 m | 0.69, 1.67, 2.99 |
| booster half full | 0.95, 2.24, 3.77 |
| booster with 5 % of its propellant | 1.22, 3.18, 6.05 |

The first mode of the full stack has its nodes at x = 19 and 80 m. For unit displacement of the
engine mount the section there turns by −0.052 rad/m, and the modal mass is 1740 t.

*What moves the first frequency.* A wall 20 % stiffer gives 0.79 Hz; a wall at 293 K throughout
0.69 Hz; a truss half as stiff as the wall 0.59 Hz; the dry masses at +45 t and +15 t and the
common dome 1.5 m higher change it by less than 1 %. So 0.6 to 0.8 Hz is what these data support,
and the truss is the number to look for.

*Axial load at lift-off.* The thrust is 13 % of the thrust at which a steered vehicle diverges,
(44); with the weaker truss 19 %. It moves the first frequency from 0.719 Hz to

- 0.654 Hz with the compression K_N alone,
- 0.759 Hz with the turning thrust of (43) alone,
- 0.701 Hz with both.

Either term alone is a worse description than neither.

*Other modes.* The first axial mode is at 1.79 Hz, and between 1.46 and 1.84 Hz for bottoms from a
tenth to ten times as stiff as (30). It is the oxygen of booster and ship, 54 % and 29 % of the modal
mass, on its own compressibility and that of the hoops. With (25) instead of (25a) for the oxygen
round the tube it would come out at 1.85 Hz. The second axial mode is at 2.6 Hz with the assumed soft
tube and at 3.3 Hz with a rigid one, so it is not known. The first torsional mode is at 7.6 Hz.

## 14. Not modelled

- Local modes of the shell, ovalization, breathing, and the inertia of the radial motion
  of the wall under pressure. The liquid's axial modes are therefore for wavelengths long
  against R.
- The liquid's effect (9) on shear flexibility and its apparent inertia: up to 0.7 % in the
  first bending frequency of a 120 m vehicle, 3 % at kR = 0.5.
- Bending of the shell at joints of domes and walls, stiffness of the gas in the ullage, the give of
  a feed line's wall between two liquids, and the axial liquid motion in feed lines (pogo).
- The change of the axial modes while a tank drains. In bending K stays; in axial motion the
  stiffness of the column depends on its height, so a basis for a full tank fits an empty
  one badly. Compute axial modes for each level that matters.
- Slosh, which has its own coordinates, and the difference between the two lateral planes that
  flaps and raceways make.
- Friction in joints, plasticity, and temperature: the caller chooses E for the wall's
  temperature.
- Local buckling. A critical load of section 7.4 says nothing about wrinkling of the wall,
  which comes first in a thin shell.
