# Six degrees of freedom of a flexible, sloshing, variable-mass vehicle, from first principles

**Serves:** the flight of a launch vehicle that bends, sloshes and burns most
of its own mass: Starship and Super Heavy in `cosmos_flight`. The same
equations carry a spacecraft with flexible appendages and the two halves of a
vehicle after staging.
**Builds on:** `CholeskyFactorization.md` (the factorization and what a failed
pivot means), `notes/topics/rigid-body.tex` (attitude on SU(2)),
`notes/topics/runge-kutta.tex` (classical RK4). The contract
`Cosmos/VEHICLE_LIBRARY.md` states the equations of motion; this note derives
them, checks them, and says where they stop.
**Modules:** Rust `Cosmos/Rust/cosmos_dynamics/src/flexible_body/`, C++
`Cosmos/Source/Dynamics/FlexibleBody/`, golden vectors in
`Cosmos/Rust/golden/flexible_body_*.tsv`.

Page numbers are printed folios. Wie = *Space Vehicle Dynamics and Control* 2e,
Zipfel = *Modeling and Simulation of Aerospace Vehicle Dynamics* (2000),
Sutton = *Rocket Propulsion Elements* 9e, all read from OCR text. A dot is a
time derivative and a prime is d/dx along the axis; the contract, in plain
text, writes primes for time.

## 0. What each source contributes

| Source | What this module takes from it |
|---|---|
| **Wie** | Transport theorem (1.68), p. 28. Momentum and angular momentum of a particle system about a moving point, (1.81)–(1.90), pp. 39–41. Lagrange's form of d'Alembert's principle (1.107)–(1.108), p. 50, and ∂r/∂q = ∂ṙ/∂q̇ (Problem 1.20a, p. 58), which together are Kane's equations. Rigid rotation (6.42), (6.47), pp. 359–361. Free–free beam (8.32)–(8.37), pp. 499–500. Hub with flexible appendages (8.66a)–(8.72), pp. 509–510. Pendulum slosh (9.1a)–(9.4), pp. 536–537. Hybrid coordinates (9.23a)–(9.25), p. 557. |
| **Zipfel** | Newton's and Euler's laws about a point that is not the centre of mass (Grubin's transformation), (5.26)–(5.27), p. 153, and (6.45)–(6.46), p. 188: the rigid limit of this module. Rocket equation (5.20)–(5.22), p. 150. |
| **Sutton** | Rocket equation (4-6), p. 101. Thrust with its pressure term (2-13), pp. 32–33. |
| **Eke**, *Dynamics of Variable Mass Systems*, NASA/CR-1998-208246, ntrs.nasa.gov/citations/19980210404 | The variable-mass terms from Kane's method, (3.6) p. 33, (3.18) p. 37. A cylinder that burns uniformly, (4.10)–(4.31), pp. 43–48. |
| **Meirovitch**, *The General Motion of a Variable-Mass Flexible Rocket with Internal Flow*, NASA CR-1528 (1970), ntrs.nasa.gov/citations/19700010018 | Momentum and angular-momentum balance of a moving control volume, (3)–(6), p. 6. A flexible rocket with internal flow, (32)–(34), p. 15. |

The three books do not reach the variable-mass rotation problem. Wie names
Kane's method only in his references. Zipfel lets m depend on time once the
thrust is on the right side (p. 145), and then holds the inertia tensor
constant (6.41). Sutton's vehicle is a point mass. None of them has jet
damping, so §7 derives it, and the two NASA reports are the check.

## 1. The system

A finite set of particles. Particle k has mass m_k and stands at ρ_k in the
undeformed vehicle. It is displaced from there along N assumed shapes with
amplitudes η_i(t):

  p_k(t) = ρ_k + Σ_i Φ_ki η_i(t).   (1)

**Assumption A1 (linear shapes).** Displacements are linear in η. The equations
below are then exact for the particle system at any amplitude. As a model of a
beam they hold for small slopes, and §12 says what a linear shape leaves out.

| Symbol | Meaning | Unit |
|---|---|---|
| I, B | inertial frame; body frame with origin O | |
| R | rotation matrix, body components to inertial components | 1 |
| x_O, V = Rᵀẋ_O | position of O (inertial); its velocity in body components | m, m/s |
| a_O = Rᵀẍ_O | inertial acceleration of O in body components | m/s² |
| ω | angular velocity of B relative to I, body components | rad/s |
| m_k, ρ_k | mass and undeformed position of particle k | kg, m |
| η_i, i = 1…N | generalized displacements | [η_i] |
| Φ_ki | displacement of particle k per unit η_i | m/[η_i] |
| m, s, J | mass, first moment, inertia tensor about O | kg, kg m, kg m² |
| S_i, H_i | coupling of shape i to translation and to rotation | kg m/[η_i], kg m²/[η_i] |
| M_ij | modal mass matrix | kg m²/([η_i][η_j]) |
| F, T, Q_i | force, torque about O, generalized force, body components | N, N m, J/[η_i] |
| K_ij, C_ij | structural stiffness and damping | J/([η_i][η_j]), J s/([η_i][η_j]) |
| ṁ_e, p_e | mass flow through exit e, present position of the exit | kg/s, m |
| s'_m, J'_m | rates of s and J in body axes caused by drain alone | kg m/s, kg m²/s |
| q, h | momentum, and angular momentum about O, of the internal flow relative to the body | kg m/s, kg m²/s |

[η_i] is whatever unit the caller gives amplitude i. A bending shape scaled to 1
at the nose has η in metres and a dimensionless Φ. The units may differ from one
coordinate to the next, because every formula below is homogeneous in them.

Bending, axial and torsional amplitudes and the two lateral displacements of
each slosh mass are all entries of η. Nothing in the equations tells them apart.

## 2. Kinematics

Particle k is at r_k = x_O + R p_k. With Ṙ = R hat(ω), where hat(a)b = a × b,
and with ṗ_k = Φ_k η̇, its velocity in body components is

  v_k = V + ω × p_k + Φ_k η̇.   (2)

Differentiate R v_k once more (Wie's transport theorem (1.68), applied twice).
In body components:

  a_k = a_O + ω̇ × p_k + ω × (ω × p_k) + 2 ω × (Φ_k η̇) + Φ_k η̈.   (3)

One Coriolis term comes from Ṙ acting on Φ_k η̇, the other from ṗ_k inside
ω × p_k. That is where the 2 comes from.

## 3. The equations of motion

### 3.1 The principle

Newton's law for each particle is m_k a_k = f_k + c_k. The applied force f_k
includes the elastic forces inside the structure. The force c_k keeps the
particles on the shapes.

**Assumption A2 (ideal constraints).** At every instant Σ_k c_k · δv_k = 0 for
every velocity field the constraints admit,
δv_k = δV + δω × p_k + Φ_k δη̇.

Subtract the two statements:

  Σ_k (f_k − m_k a_k) · δv_k = 0  for all δV, δω, δη̇.   (4)

This is Wie's (1.108). He writes ∂r_k/∂q_j where (4) has δv_k; his Problem
1.20(a) shows that this equals ∂ṙ_k/∂q̇_j. The coefficients of the independent
speeds, J_k = [1, −hat(p_k), Φ_k], are Kane's partial velocities. One step goes
past Wie: V and ω are not rates of any coordinates. It needs no new argument,
because (4) speaks of velocity fields at one instant and never of coordinates.

### 3.2 The three rows

Because δV, δω and δη̇ are independent, (4) splits. In the second row use
f · (δω × p) = δω · (p × f). With

  F = Σ f_k,  T = Σ p_k × f_k,  Q_i = Σ Φ_ki · f_k,

the rows are Σ m_k a_k = F, Σ m_k p_k × a_k = T and Σ m_k Φ_ki · a_k = Q_i.
Define

  m = Σ m_k,  s = Σ m_k p_k,  J = Σ m_k (|p_k|² 1 − p_k p_kᵀ),
  S_i = Σ m_k Φ_ki,  H_i = Σ m_k p_k × Φ_ki,  M_ij = Σ m_k Φ_ki · Φ_kj,
  G_ij = Σ m_k Φ_ki × Φ_kj = −G_ji,   (5)

and write S η̇ for Σ_i S_i η̇_i, and likewise for H. Now put (3) into each row.

**Force row.**
m a_O + ω̇ × s + ω × (ω × s) + 2 ω × (S η̇) + S η̈ = F.

**Torque row.** Three facts. First, Σ m p × (ω̇ × p) = J ω̇. Second,
p × (ω × (ω × p)) = −(ω × p)(p · ω) = ω × (p × (ω × p)), so the centrifugal
term sums to ω × (J ω). Third, for any p and r the Jacobi identity gives

  2 p × (ω × r) = [p × (ω × r) + r × (ω × p)] + ω × (p × r).   (6)

With r_k = Φ_k η̇ the bracket sums to the rate of J ω when η moves and ω stands
still. So

  2 Σ m p × (ω × Φ η̇) = J̇_η ω + ω × (H η̇),  J̇_η = Σ_i η̇_i ∂J/∂η_i,   (7)

and the row is
s × a_O + J ω̇ + ω × (J ω) + J̇_η ω + ω × (H η̇) + H η̈ = T.

**Modal row i.** Φ · (ω̇ × p) = ω̇ · (p × Φ) gives H_i · ω̇. The Coriolis term
is 2 Σ_j Σ_k m Φ_ki · (ω × Φ_kj) η̇_j = 2 ω · Σ_j G_ji η̇_j. The centrifugal term
is the subject of the next section.

### 3.3 The centrifugal force on a mode

Claim: Σ_k m_k Φ_ki · (ω × (ω × p_k)) = −½ ωᵀ (∂J/∂η_i) ω.

*Proof.* Left side: Φ_i · (ω × (ω × p)) = (Φ_i · ω)(ω · p) − |ω|² (Φ_i · p).
Right side: J is quadratic in p and ∂p_k/∂η_i = Φ_ki, so

  ∂J/∂η_i = Σ m [2 (p · Φ_i) 1 − Φ_i pᵀ − p Φ_iᵀ],
  ½ ωᵀ (∂J/∂η_i) ω = Σ m [(p · Φ_i)|ω|² − (Φ_i · ω)(p · ω)].

The two are opposite. ∎ In words: at fixed ω a mode is pushed the way that makes
the rotational energy ½ ωᵀ J ω grow.

### 3.4 The equations

  [ m 1     −hat(s)   S ] [ a_O ]   [ F − ω × (ω × s) − 2 ω × (S η̇)            ]
  [ hat(s)   J        H ] [ ω̇   ] = [ T − ω × (J ω) − J̇_η ω − ω × (H η̇)         ]   (8)
  [ Sᵀ       Hᵀ       M ] [ η̈   ]   [ Q_i + ½ ωᵀ(∂J/∂η_i)ω − 2 ω · Σ_j G_ji η̇_j  ]

Here Q includes the structural force −K η − C η̇. These are the contract's
equations. With (7) and (5) they are written in shape integrals alone, so no sum
over particles is left at run time.

**Check by Lagrange's equation.** For the modal row there is a second route,
with no accelerations in it. The kinetic energy is

  𝒯 = ½ m|V|² + V · (ω × s + S η̇) + ½ ωᵀJω + ω · H η̇ + ½ η̇ᵀM η̇.   (9)

Write d/dt(∂𝒯/∂η̇_i) − ∂𝒯/∂η_i = Q_i with V and ω held in the partial
derivative; ∂s/∂η_i = S_i and ∂H_j/∂η_i = G_ij. Then

  d/dt ∂𝒯/∂η̇_i = V̇ · S_i + ω̇ · H_i + ω · Σ_j G_ji η̇_j + Σ_j M_ij η̈_j,
  ∂𝒯/∂η_i = V · (ω × S_i) + ½ ωᵀ(∂J/∂η_i)ω + ω · Σ_j G_ij η̇_j.

V̇ is the rate of body components, V̇ = a_O − ω × V. Since
(ω × V) · S_i = −V · (ω × S_i), the terms in V cancel. G is antisymmetric, so the
two G sums add up to 2 ω · Σ_j G_ji η̇_j. The third row of (8) is back.

**Check by numbers.** A script outside the repository (NumPy 2.5.5) placed
random particles at r_k(t) = x_O(t) + R(t)(ρ_k + Φ_k η(t)), took r̈_k from
Cauchy's integral formula, and solved (4) directly. It uses no transport theorem
and no Coriolis formula. For 20 random systems of 9 particles and 4 shapes at
large amplitude, the matrix, the right side and the accelerations of (8) agree to
1 part in 10¹⁴.

### 3.5 Limits the books know

- **Rigid.** With η̇ = η̈ = 0 the first two rows are Newton's and Euler's laws
  about a point that is not the centre of mass. With s = m c they are Zipfel's
  (5.26) and (6.45)–(6.46). With O at the centre of mass they are Wie's (6.47).
- **Hybrid coordinates.** Small rotation φ about one axis, one shape with M = 1:
  J φ̈ + H η̈ = u and η̈ + σ²η + H φ̈ = 0. These are Wie's (9.23a) and (9.24a)
  with H = √2 δ. Eliminating φ̈ gives the free frequency σ/√(1 − H²/J), the pole
  of (9.25). §8 is the same elimination in general.

### 3.6 The shapes fix the frame

(1) and (8) do not say where the body frame is attached. The basis does. If all
shapes and their slopes vanish at O, the frame rides on the structure at O. If
S_i = 0 and H_i = 0 at η = 0, as for the free–free modes of the present mass
distribution, O and the axes are mean axes, the linearized Tisserand frame of
Wie p. 508, and the metal at O moves relative to them. Both describe the same
motion of the same particles. So a load must be applied at the present position
and with the shapes of the point it acts on (§6.1), never "at O" out of habit.

Moving O to another body point d changes nothing physical: with ρ_k → ρ_k − d,
x_O → x_O + R d and V → V + ω × d, the values of ω̇ and η̈ do not change and

  a_O → a_O + ω̇ × d + ω × (ω × d).   (10)

## 4. Shape integrals

Put (1) into (5). Every integral is a polynomial in η with constant
coefficients:

| Integral | Constant | Linear in η | Quadratic in η |
|---|---|---|---|
| s | s⁰ = Σ m ρ | Σ_i S_i η_i | |
| J | J⁰ = Σ m (\|ρ\|² 1 − ρρᵀ) | Σ_i J¹_i η_i | Σ_ij J²_ij η_i η_j |
| H_i | H⁰_i = Σ m ρ × Φ_i | Σ_j G_ji η_j | |
| S_i, M_ij, G_ij | constant | | |

  J¹_i = Σ m [2 (ρ · Φ_i) 1 − ρ Φ_iᵀ − Φ_i ρᵀ],
  J²_ij = Σ m [(Φ_i · Φ_j) 1 − ½ (Φ_i Φ_jᵀ + Φ_j Φ_iᵀ)] = J²_ji.   (11)

One symmetric bilinear form makes all three inertia terms. With
⟨a, b⟩ = (a · b) 1 − ½ (a bᵀ + b aᵀ),

  J⁰ = Σ m ⟨ρ, ρ⟩,  J¹_i = 2 Σ m ⟨ρ, Φ_i⟩,  J²_ij = Σ m ⟨Φ_i, Φ_j⟩,

because J is the quadratic form ⟨p, p⟩ of p = ρ + Σ_i Φ_i η_i.

**Form the diagonal of ⟨a, b⟩ as a sum,** a_y b_y + a_z b_z for the first entry. As
a · b − a_x b_x it carries the rounding of the product that drops out, and for a
slender vehicle that product is the large one. For mass 1.2 cm off the axis and up to
60 m along it, single precision then loses 11 % of the roll inertia; the sum keeps
seven digits (a script outside the repository, NumPy 2.5.5 with exact fractions). §8
needs the sum as well.

Then ∂J/∂η_i = J¹_i + 2 Σ_j J²_ij η_j. With A_i = J¹_i + Σ_j J²_ij η_j, one pass
over the pairs gives both J = J⁰ + Σ_i η_i A_i and ∂J/∂η_i = 2 A_i − J¹_i.

**The property this exploits: every integral is linear in the masses.** Three
uses follow:

- **Fill level.** If each slice of liquid keeps its place and only its mass
  changes, the integrals of a part-filled slice lie on the straight line between
  those of the empty and the full one. The blend (1 − f) A + f B of two
  precomputed sets is exact, not an interpolation error. Both sets must use the
  same origin, axes and shapes.
- **Drain rate.** The rates s'_m, J'_m are themselves shape integrals, with
  the mass rates (negative for a drain) in place of the masses. For a blend
  between A (empty) and B (full) they are the integrals ḟ (B − A).
- **Assembly.** Stages, tanks and payload add.

**Assumed shapes are a basis, not the modes of the moment.** When the masses
change, M, S and H change, K does not, and (8) moves the frequencies by itself.
The instantaneous free modes solve K u = Ω² (M − Bᵀ A⁻¹ B) u, with A and B from
§8. A linear change of basis η = Z ζ, with Φ → Φ Z, K → Zᵀ K Z and C → Zᵀ C Z,
leaves the motion as it was.

## 5. What is conserved

Multiply the rows of (4) by R or by the actual speeds. In inertial components,

  P = Σ m ṙ = R (m V + ω × s + S η̇),   (12)
  L = Σ m r × ṙ = x_O × P + R (s × V + J ω + H η̇),   (13)
  dP/dt = R F,  dL/dt = x_O × R F + R T,
  d/dt (𝒯 + ½ ηᵀK η) = F · V + T · ω + Q_ext · η̇ − η̇ᵀ C η̇,   (14)

with 𝒯 from (9) and Q_ext the modal force without the structural part.

*Proof.* The first row of (4) is Σ m a = F, and Σ m a in inertial components is
dP/dt. For L use r × r̈ = (x_O + R p) × R a. For the energy take δv_k = v_k in
(4): Σ m a · v = Σ f · v, whose left side is d𝒯/dt and whose right side is
F · V + T · ω + Q · η̇. K is symmetric, so ηᵀKη̇ is the rate of ½ ηᵀKη. ∎

With no load, no damping and constant mass, P, L and 𝒯 + ½ ηᵀKη are constant at
any amplitude. A wrong sign or factor in any term of (8) breaks one of them.
Under a uniform field g_I the energy −m g_I · x_O − (Rᵀ g_I) · s joins the sum.

A damping force acts on η̇ alone, so it is internal. It takes energy and leaves
P and L untouched.

## 6. Loads

### 6.1 A force at a body point

A force f acts at a point with undeformed position ρ and shapes Φ_i. Its power
on (2) is f · V + (p × f) · ω + Σ_i (Φ_i · f) η̇_i, so

  F = f,  T = p × f,  Q_i = Φ_i · f,  p = ρ + Σ_i Φ_i η_i.   (15)

The moment arm is the *present* position p. With ρ instead, a thrust through a
bent vehicle does the wrong work.

A force that turns with the structure, as a thrust does, must be given in its
present direction. For small slopes a beam section turns by (ϑ, −w′, v′), and
the caller adds that rotation to the gimbal rotation.

### 6.2 Uniform gravity

**Assumption A3 (uniform field).** The particles share one g. Over a length ℓ
the field changes by 2 g ℓ/r: for 120 m at the surface of the Earth, 4 parts in
10⁵.

With g = Rᵀ g_I in body components, F = m g, T = s × g and Q_i = S_i · g.
**Claim:** gravity alone gives a_O = g, ω̇ = 0, η̈ = 0 when ω = η̇ = 0. More
generally, adding g changes a_O by g and nothing else. *Proof.* (m g, s × g, Sᵀg)
is the matrix of (8) times (g, 0, 0), and the solution is unique. ∎ This is
Galileo's law for a flexible body, and a sharp test: an error in S, or a gravity
load that forgets the modes, bends the vehicle.

### 6.3 Structure

**Assumption A4 (linear structure).** The strain energy is ½ ηᵀKη and the damping
force is −C η̇. K must be symmetric, or the force has no energy and (14) fails.
C must be symmetric to be a damping: an antisymmetric part does no work and
belongs to a gyroscope.

For modes with frequency Ω_i and damping ratio ζ_i about a fixed frame,
K_ii = M_ii Ω_i² and C_ii = 2 ζ_i M_ii Ω_i.

### 6.4 Slosh

A slosh mass m_s is one particle on the axis at its own station. It shares the
displacement of the structure there and adds two coordinates of its own along
e_y and e_z. A lateral spring holds it:

  Q_i = −m_s Λ a η_i − 2 ζ m_s √(Λ a) η̇_i,  Λ = ω_s²/a.   (16)

a is the axial acceleration the liquid feels (m/s²): what an accelerometer
reads, without gravity, positive toward the nose. Λ has the unit 1/m and depends
only on the tank and the fill level. For a ≤ 0 nothing presses the liquid on the
tank bottom; the spring and the damping are then zero, and the model no longer
describes the liquid.

**Why a spring stands for a pendulum.** A pendulum of length ℓ pivoted ahead of
the mass pulls on its pivot with tension m_s a. For a small displacement η the
lateral pull is m_s a η/ℓ, applied ℓ ahead of the mass, so about the station of
the mass it has the moment m_s a η. The spring with Λ = 1/ℓ pulls with the same
force at the station of the mass, with no moment about it. But the axial force
m_s a that accelerates the mass acts at the displaced position η, and its moment
is m_s a η. The two models load the vehicle alike to first order. In (8) that
moment is the part of s × a_O that comes from the slosh mass, so it needs no term
of its own.

**Check against Wie.** Body mass m₀ and inertia J₀ about its own centre of mass,
slosh mass m_s a distance D ahead of that centre, thrust along the axis. In the
pitch plane (8) becomes, with S = m_s, and x_s the station of the slosh mass
from O,

  m a_z − s_x ω̇ + m_s η̈ = 0,
  J ω̇ − s_x a_z − m_s x_s η̈ + m_s a η = 0,
  a_z − x_s ω̇ + η̈ + Λ a η = 0.

Eliminate a_z and ω̇:

  ω_p² = Λ a [1 + m_s/m₀ + m_s D (D + ℓ)/J₀],  ℓ = 1/Λ.   (17)

Wie pivots the pendulum a distance b behind the centre of mass, so D = −(b + ℓ)
and D + ℓ = −b. Then (17) is his pole (9.3a), and Λ a is his ω_s² of (9.4). He
derived it from the pendulum equations (9.1a)–(9.1d), not from a spring.

## 7. Variable mass

### 7.1 Balances of a moving control volume

The control volume is the hull, moving with the body axes; take it as rigid
first. Inside it, matter of density ρ(p, t) moves at w(p, t) relative to the body
axes. A material element has the acceleration a_p + 2 ω × w + Dw/Dt, where
a_p = a_O + ω̇ × p + ω × (ω × p) is the acceleration of the body point it passes
and Dw/Dt is taken in body axes. Sum over the matter inside at time t. By
Reynolds' transport theorem and continuity,
∫ρ (Dw/Dt) dV = d/dt ∫ρ w dV + ∮ρ w (w · n) dA. So

  ∫ρ a_p dV = F_all − 2 ω × q − dq/dt − ∮ρ w (w · n) dA,  q = ∫ρ w dV,   (18)
  ∫ρ p × a_p dV = T_all − 2 ∫ρ p × (ω × w) dV − dh/dt − ∮ρ (p × w)(w · n) dA,
  h = ∫ρ p × w dV.   (19)

These are Meirovitch's (3) and (6). At an exit, the momentum flux and the excess
pressure together are the thrust, F_e = −∮ρ w (w · n) dA − ∮(p − p_a) n dA, which
for one-dimensional flow is Sutton's (2-13). **Thrust is therefore an external
force at the exit**, and what remains of the flow is 2 ω × q, its moment, and the
two storage terms.

**Assumption A5 (quasi-steady flow).** dq/dt = 0 and dh/dt = 0. For a throttle
change over a time τ along lines of length ℓ, |dq/dt| is ℓ/(c τ) of the change in
thrust, c being the effective exhaust velocity: about 1 % for 35 m, 1 s and
3300 m/s.

**Continuity gives q.** Multiply ∂ρ/∂t + ∇·(ρ w) = 0 by p and integrate over
the hull:

  q = s'_m + Σ_e ṁ_e p_e.   (20)

**The torque term.** For fixed ω let g(p) = p × (ω × p). By (6) with r = w,

  2 p × (ω × w) = (w · ∇) g + ω × (p × w).

Multiply by ρ and integrate, using continuity once more, now with g as the
weight and ∫ρ g dV = J ω:

  2 ∫ρ p × (ω × w) dV = J'_m ω + Σ_e ṁ_e p_e × (ω × p_e) + ω × h.   (21)

(20) and (21) are Eke's (3.6) and (3.18).

### 7.2 The terms the contract asks for

**Assumption A6 (no internal swirl).** h = 0 for O on the axis of the vehicle.

  F_flow = −2 ω × (s'_m + Σ_e ṁ_e p_e),
  T_flow = −(J'_m ω + Σ_e ṁ_e p_e × (ω × p_e)).   (22)

Both are linear in ω, so two sums over tanks and exits are enough:

  q = s'_m + Σ_e ṁ_e p_e  and  J'_m + Σ_e ṁ_e (|p_e|² 1 − p_e p_eᵀ).

Three remarks.

- **The mass has to balance.** Quasi-steady flow means Σ_e ṁ_e plus the drain
  rate (negative) is zero. Move O by d: s'_m gains +d Σṁ_e and Σṁ_e p_e loses it.
  So q does not depend on the origin, but neither term alone is free of it.
- **The exit is a point in (22).** Eke integrates over the exit disk of radius r
  and finds an extra ṁ r²/4 across the axis and ṁ r²/2 along it, (4.10). A ring of
  exits at radius r/√2 gives exactly that. For a cluster of engines, give each
  engine its own p_e.
- **What V_O means.** In the frame of the hull the flow carries momentum q, so
  the hull recoils: the total momentum is R(m V + ω × s + S η̇ + q). At engine
  start O would jump by −q/m. A5 leaves that out: ṁℓ/m is about 0.1 m/s for
  2 × 10⁴ kg/s through 30 m of line in 5 × 10⁶ kg.

### 7.3 Swirl, and the origin again

For a straight run of line from a to b, h = ∫ρ p × w dV = ṁ a × b, twice the
rate at which area is swept about O. It vanishes on any line through O. That is
why A6 names the axis: for a move of O by d off the axis, h changes by −d × q,
and (22) alone would then depend on the origin. For a cluster whose thrust-weighted
centre is off the axis by δ, |h| is about δ/ℓ of the terms kept.

### 7.4 Closed forms

**Uniform shrink.** All masses scale by f(t) = m/m₀, so the centre of mass and
the radius of gyration k stay put. The mass leaves at a distance l from the
centre of mass, across the rotation axis. About the centre of mass (22) gives
m₀k² f ω̇ = −(m₀k² ḟ − m₀ ḟ l²) ω, hence

  ω = ω₀ (m/m₀)^(l²/k² − 1).   (23)

The rate falls when l > k: jet damping wins over the loss of inertia. It grows
when l < k. Eke (pp. 3–4) credits the criterion to Thomson. For his uniform
cylinder of radius R and half-length h, l² = h² + R²/4 with the exit disk and
k² = R²/4 + h²/3, and (23) is the solution of his (4.22), (4.26), (4.31). About
the axis, l² = k² = R²/2 and the spin stays constant, his (4.30). J_x/J_y does
not change either, so the rate across the axis also turns at the constant rate of
a symmetric top: ω_y + i ω_z = |ω_⊥| exp(−i ω_x (1 − J_x/J_y) t). With a point exit
on the axis no spin is carried away and ω_x = ω_x0 m₀/m.

**Rocket equation.** No rotation, thrust ṁc along the axis through the centre of
mass: m a_O = ṁ c, so Δv = c ln(m₀/m₁). Sutton (4-6), Zipfel (5.21).

### 7.5 Flow in a vehicle that flexes: two point forces per run of line

(22) treats the hull as rigid. Now let it flex. Describe the flow by the
undeformed position ξ of the structure it is passing and by its velocity c(ξ)
there, so that w = (∂p/∂ξ) c with ∂p/∂ξ = 1 + Σ_i η_i ∇Φ_i. The structural
velocity (2) is a field Σ_b W_b(ξ) u_b: W_b is e_b for a translation, e_b × p for
a rotation, Φ_i for a shape, and u_b the matching speed. Along the path of an
element,

  d/dt (ω × p + Φ η̇) gains (c · ∇)(ω × p + Φ η̇) = ω × w + (c · ∇Φ) η̇,
  dw/dt gains ω × w from the turning axes and (c · ∇Φ) η̇ from ∂p/∂ξ.

The part of the acceleration that is linear both in the flow and in the motion
is therefore 2 Σ_b u_b (c · ∇) W_b, and the flow loads the structure with

  Q_a = −Σ_b D_ab u_b,  D_ab = 2 ∫ρ W_a · (c · ∇) W_b dV.   (24)

Two consequences.

**The symmetric part needs no path.** D_ab + D_ba = 2 ∫ρ c · ∇(W_a · W_b) dV, and
continuity turns that into 2 [ (rate of the mass matrix by drain)_ab +
Σ_e ṁ_e W_a · W_b at the exit ].

**Along a straight run the whole operator is two point forces.** Let position
and shapes be linear between the ends s and e of a run that carries ṁ. Then
ρ c dV = ṁ dl along it, W_a is linear, dW_b is constant, and

  Σ_b D_ab u_b = ṁ (W_a(s) + W_a(e)) · Δv,
  Δv = [ω × p + Φ η̇]_e − [ω × p + Φ η̇]_s.   (25)

By (15) that is a force −ṁ Δv at the start *and* the same force at the end. (25)
contains everything at once: −2 ω × q, the jet damping, the swirl term ω × h, the
flow's damping of bending and slosh, and its push on the modes when the vehicle
turns. It needs no A6. For a rigid hull and a run on a line through O it reduces
to (22). A bent line is a chain of runs. The chain starts where the mass leaves
the inventory, at the free surface, and ends at the exit.

*Checked by numbers:* packets moving along a random run of a random flexing body,
accelerations by Cauchy's formula, and the part that changes sign with the flow
direction kept. (25) agrees to 1 part in 10¹⁴ in all rows, and (22) with −ω × h
agrees to 1 part in 10¹³ for the rigid body.

**The balances it must obey.** For a straight run from a to b (present positions),
q = ṁ (b − a) and h = ṁ a × b. Everything inside the hull then has the momentum
P_cv = P + R q and the angular momentum L_cv = L + x_O × R q + R h, with P and L of
(12) and (13). Only the loads and the matter that leaves with the velocity ṙ_e of
the exit can change them:

  dP_cv/dt = R F − ṁ ṙ_e,  dL_cv/dt = x_O × R F + R T − ṁ r_e × ṙ_e.   (26a)

Here F and T are the external loads, thrust included. With a constant ṁ nothing is
neglected in (26a), whether the vehicle turns, bends or drains, so (8) with (25) has
to satisfy it exactly. It is a test of the whole variable-mass model at once.

**What (22) leaves out.** The contract has no flow term in the modal row and none
in η̇. (24) shows both exist. Their size, for the first bending mode of a uniform
free–free beam scaled to 1 at the ends (M = m/4), from (25): D = ṁ (Φ_e² − Φ_s²),
which acts as a damping ratio

  ζ_flow = D/(2 M Ω) ≤ 2 (ṁ/m)/Ω.   (26)

Since ṁ/m is the thrust acceleration over c, 15 m/s² and 3300 m/s give
4.5 × 10⁻³ s⁻¹, and at 1 Hz ζ_flow is at most 1.5 × 10⁻³. It adds damping when the
exit moves more than the free surface does. Terms of relative size ṁ/(m Ω) are
small for bending and can be compared with the structural damping the caller
assumes. For slow rigid rotation they are the jet damping, and (22) keeps them.
`FeedLineSegment` implements (25) for a caller who wants all of them. Use it
*instead of* `InternalFlow`, not in addition.

Meirovitch's flexible rocket makes the same omission: the flow in his (32)–(34)
feels ω but not the elastic velocity.

One flow term is left out of (24) because it is independent of u: the centrifugal
force of the stream in a curved line. It is ṁ|w| times the curvature, against a
thrust ṁc, so |w|/c or about 0.3 % for 10 m/s in the line.

### 7.6 Packets instead of a stream

(22) can be reached without a control volume. A rigid hull has its liquid at the
body point a. Every δt a packet δm = ṁ δt hops to the exit e and is let go. Let a, e
and the centre of mass lie on one line through O.

1. **Hop.** It takes no time and no external force acts. So the centre of mass c₁,
   its velocity v and the angular momentum about it stay. The attitude stays as
   well, because the packet sweeps no area about the centre of mass. With J₁ and J₂
   the inertias about the centre of mass before and after, ω₂ = J₂⁻¹ J₁ ω₁. The
   centre of mass is now the body point c₂ = c₁ + δm (e − a)/m.
2. **Release.** What is left keeps its motion. Its centre of mass is the body point
   c₃, which moves with v + ω₂ × (c₃ − c₂).
3. **Flight** for δt as a free rigid body.

*What V_O means.* Between packets O has a velocity V_b. Each hop throws the hull
back by δm (e − a)/m, so on average O moves with

  V = V_b − q/m,  q = ṁ (e − a).   (26b)

This mean velocity is the V of (8). A packet let go at rest relative to the hull
therefore leaves with q/m relative to the mean motion. For the exhaust velocity u of
the stream, the release has to give the hull the impulse δm (q/m − u) at e, and not
−δm u. The missing part, an acceleration ṁq/m², does not vanish with δm.

*Averaging.* To first order in δm one cycle changes ω, apart from the flight, by

  J_c ω̇ = −ṁ [⟨e − c, e − c⟩ − ⟨a − c, a − c⟩] ω
      = −ṁ [⟨e, e⟩ − ⟨a, a⟩] ω + 2 ⟨c, q⟩ ω,

J_c being the inertia about the centre of mass. (22) gives
−(J'_m + ṁ⟨e, e⟩) ω + 2 c × (ω × q), with J'_m = −ṁ⟨a, a⟩, once a_O is eliminated from
(8). The two agree if 2⟨c, q⟩ω = 2 c × (ω × q). The left side is
2(c · q)ω − c (q · ω) − q (c · ω), the right side 2(c · q)ω − 2 q (c · ω), and c ∥ q
makes them equal. For the velocity, that of the centre of mass changes by
ω × (c₃ − c₂) at the release, c₃ − c₂ = δm (c − e)/m, while in the whole cycle c
moves by δm (c − a)/m in the body. V_b is the first less ω × c, so it changes by
the difference, −ω × q/m. The turning of q/m with the hull in (26b) adds the same
again: together −2 ω × q/m, the Coriolis force of (22). The rest of the change of
V_b, −ω̇ × c − ω × (ω × c), is in (8) already.

A script outside the repository (NumPy 2.5.5) confirms that one cycle approaches
(8) with (22) at first order in δm, for ω and for V.

## 8. Solving for the accelerations

The matrix of (8) is 𝓜 = Σ_k m_k J_kᵀ J_k. For u = (V, ω, η̇),

  uᵀ 𝓜 u = Σ_k m_k |v_k|² = 2𝒯 ≥ 0.

**Claim:** 𝓜 is positive definite exactly when no nonzero u leaves every particle
that has mass at rest. It fails in three ways, all modelling errors: a shape, or
a combination, that repeats a rigid motion at the present η; a coordinate that
moves no mass, such as the slosh of an empty tank; and all mass on one straight
line, which has no inertia about that line.

**Method.** With A the 6 × 6 rigid block and B = [S; H] (6 × N),

  M = L Lᵀ,  Y = L⁻¹ Bᵀ (N × 6),  A* = A − Yᵀ Y (6 × 6) = L* L*ᵀ.   (27)

A* is the Schur complement of M, positive definite whenever 𝓜 is
(`CholeskyFactorization.md` §2). For a right side (r_A, r_η):

  y = L⁻¹ r_η,  x = (A*)⁻¹ (r_A − Yᵀ y),  η̈ = L⁻ᵀ (y − Y x).   (28)

Two factorizations, of orders N and 6, so no array of order N + 6 is needed. The
physical reading of A*: the inertia left to the rigid motion when every mode is
free to give way.

**When to refuse.** The pivot of column j is the squared mass-weighted distance
of velocity field j from the span of the fields before it. Divided by the
diagonal entry of 𝓜 it is sin² of an angle, free of units. Rounding in the j
subtractions and in the sums behind the entries is a few times (N + 6) ε of D_j, ε the
machine epsilon and D_j the size of the terms that make up the diagonal entry:

  D = m for a translation, J⁰_aa + J_aa for the rotation about axis a, M_ii for mode i.

m, M_ii and J⁰_aa are sums of positive terms when they are formed as in §4. J_aa is a
polynomial in η, whose terms can cancel, as when a shape draws a ring onto its axis.
With r the distances from axis a in the reference shape and r + d in the present one, as
vectors in the mass-weighted norm, its terms add up to at most

  (|r| + |d|)² ≤ (2 |r| + |r + d|)² ≤ 5 (J⁰_aa + J_aa).

(Two shapes that nearly repeat each other can also cancel each other at large
amplitudes. That loss is not in D.) A pivot below

  16 (N + 6) ε D_j   (29)

cannot be told from zero, and the solver returns nothing instead of a number. The
factor 16 (`ROUNDING_SAFETY_FACTOR`) is a margin over the rounding bound, not
physics. For N = 4 in double precision it refuses fields closer than 2 × 10⁻⁷ rad.
The comparison is written so that a NaN pivot is refused too, and a result that is
not finite is also refused.

**A look at the answer.** (29) compares a pivot with its own diagonal entry only. If
the fields before it are themselves nearly dependent, they amplify the rounding and a
zero pivot can pass. Three random particles with four shapes have 9 coordinates for 10
unknowns, always too few, and 3 % of 2 × 10⁵ such systems passed; of as many systems
with all mass on a line through O, 12 % did. What comes out then
is the null motion n, on which 𝓜 n = 0, times a huge factor: large components that
cancel for every particle. So compare the energy of the solution u with what its
components would have one by one, and refuse unless

  uᵀ r ≥ 16 (N + 6) ε Σ_a D_a u_a²,  uᵀ r = uᵀ 𝓜 u,   (29a)

r being the right side of (8). This works because every entry 𝓜_ab is wrong by at most
a few ε √(D_a D_b), by the Cauchy–Schwarz inequality for the sums behind it. The
computed nᵀ 𝓜 n of a null motion is then at most a few (N + 6) ε Σ D_a n_a². A diagonal
entry with a larger error breaks the argument: with the diagonal of J formed by
subtraction, mass on a line through O close to the y axis passed both tests and got
an angular acceleration of 7 × 10¹⁵ rad/s².

The quotient of the two sums is a Rayleigh quotient of the mass matrix scaled by
1/√(D_a D_b), so it is never below the smallest eigenvalue λ of that matrix. A matrix
with λ above the bound therefore always passes. In the trials above every system that
had passed (29) was refused: the quotient was at most 3.3 × 10⁻¹⁶, against bounds of
2.5 × 10⁻¹⁴ and more. A singular system passes (29a) only if the load does not excite
n, and then the particles move as they should. The relative error of an accepted
solution is about ε/λ, so a badly chosen basis costs digits before it is refused.

## 9. Integrating in time

  ẋ_O = R V,  d(R V)/dt = R a_O,  q̇ = ½ q ⊗ (0, ω),  ω̇ and η̈ from (8).

The state carries x_O and ẋ_O in inertial components, the quaternion, ω in body
components, η and η̇. Classical RK4 acts on it as on any vector space
(`runge_kutta_4_step_state`). The right side is a smooth function also a little
off the unit sphere of q, so the order stays 4. After each step q is divided by
its norm, which moves it by O(h⁵). A state that is not finite is refused before the
division, since a NaN quaternion has no direction to keep.

RK4 does not preserve P, L or the energy; their drift over a fixed time falls as
h⁴. That fall is the test that (8) itself conserves them.

**Step size.** On an oscillation with θ = hΩ, RK4 multiplies the amplitude by
|g(iθ)| with |g|² = 1 − θ⁶/72 + θ⁸/576. It is stable for θ ≤ 2√2, where Ω is the
highest *free* frequency. The free frequency is above the frequency with the
frame held, because M − BᵀA⁻¹B is smaller than M. For small θ the numerical
damping ratio is θ⁵/144: 2 × 10⁻⁵ at θ = 0.3.

## 10. Particles for beams, liquids and engines

**A beam section.** At station x the axis moves by u, v, w along x, y, z and the
section turns by (ϑ, −w′, v′). A point of the section at (y, z) from the axis is
displaced by (u, v, w) + (ϑ, −w′, v′) × (0, y, z):

  Φ = (u − y v′ − z w′, v − z ϑ, w + y ϑ).   (30)

**A ring gives the rotary inertia exactly.** Put n ≥ 3 equal particles, total
mass μ, at equal angles on a circle of radius a = √2 κ about the axis, κ being the
radius of gyration of the section about a transverse axis. Then

  Σ m = μ,  Σ m y = Σ m z = 0,  Σ m y² = Σ m z² = μ κ²,  Σ m y z = 0,   (31)

because Σ_j e^{iα_j} = 0 for n ≥ 2 and Σ_j e^{2iα_j} = 0 for n ≥ 3 at equal angles
α_j. *Claim:* the ring reproduces every shape integral of any thin section with
isotropic second moments. *Proof.* ρ = (x, y, z) and (30) are linear in (1, y, z),
and every integral in (5) is bilinear in ρ and Φ. So it depends on the section
only through the six moments in (31). ∎ The inertia about the axis comes out as
2 μ κ². A thin wall of radius r has κ² = r²/2, so a = r: the ring is the wall. A
solid disk has κ² = r²/4.

**A liquid gets no ring.** An ideal liquid does not follow the roll of an axisymmetric
tank. A ring would give it the roll inertia ½ μ r² against m_wall r² of the wall
around it: liquid of ten times the mass of the metal would add five times the roll
inertia. Put its slices on the axis (κ = 0); the transverse inertia comes from the
spread of the slices along x. Extra transverse inertia I without roll inertia is two
half-masses at x ± √(I/μ). At least one ring or off-axis particle must remain in the
vehicle, or 𝓜 is singular about the axis (§8).

**A slosh mass** is the axis particle (30) with y = z = 0, plus a unit shape e_y
on one coordinate and e_z on another (§6.4).

**Engines, fins, thrusters, sensors** are points (30) at their own (x, y, z).

## 11. One vehicle becomes two

At separation the particles of a part keep their positions and velocities. The
part has its own origin, undeformed positions σ_k, shapes Ψ_k (M of them) and
amplitudes ξ, chosen for its own mass and stiffness. Its shapes will not span
what the restricted shapes of the parent did, so positions and velocities must be
fitted. A particle has the relative position d_k = R p_k and the velocity ṙ_k from
the state of the parent.

**Assumption A7.** The joint opens at one instant and without an impulse. An
impulse from springs or hot staging is a load, applied by the caller to both
parts.

**Configuration.** Choose x_A, R_A, ξ to minimize
½ Σ m_k |r_k − x_A − R_A (σ_k + Ψ_k ξ)|². Let p̂_k = σ_k + Ψ_k ξ be the position
in the part's model and e_k = R_Aᵀ (r_k − x_A) − p̂_k the misfit. Gauss–Newton
solves, with the part's own mass matrix,

  𝓜_A(ξ) (δx, δθ, δξ) = (Σ m e, Σ m p̂ × e, Σ m Ψᵀ e),
  x_A ← x_A + R_A δx,  R_A ← R_A exp(hat(δθ)),  ξ ← ξ + δξ,   (32)

because a small change moves p̂ by δx + δθ × p̂ + Ψ δξ, the same three fields as a
velocity. It starts from R_A = R, ξ = 0 and equal centres of mass, x_A = Σ m (r_k − R
σ_k)/m, so the axes of the part must be those of the parent up to a small rotation. In
quaternions the turn is q_A ← q_A ⊗ q(δθ), with q(δθ) the rotation by |δθ| about δθ,
brought back to unit length. The iteration stops when the root-mean-square update
√(δᵀ𝓜_A δ/m) is at most 64 ε times the root-mean-square distance √(tr J/(2m)) of the
particles from the part's origin, where δᵀ𝓜_A δ is the product of δ with the right
side of (32). It gives up after 50 iterations. Both numbers are choices about rounding
and effort (`FIT_TOLERANCE_IN_EPSILONS`, `MAXIMUM_FIT_ITERATIONS`), not physics. Work
with r_k − x_O, not r_k: at 6.4 × 10⁶ m from the origin the last digit of a double is
10⁻⁹ m.

**Velocity.** With the actual moment arms p_k^A = p̂_k + e_k and v_k in the part's
axes, solve

  𝓜_A(ξ) (V_A, ω_A, ξ̇) = (Σ m v, Σ m p^A × v, Σ m Ψᵀ v).   (33)

Take ẋ_O of the parent out of the v_k first and add it to the V_A that results. A
uniform velocity v₀ is the admissible motion (v₀, 0, 0), and the minimum over x_A
makes Σ m e = 0, so the right side it adds, (m v₀, Σ m p^A × v₀, Σ m Ψᵀ v₀), is
exactly 𝓜_A (v₀, 0, 0). In exact arithmetic nothing changes. In floating point the
rotation is saved: with v₀ left in, ω_A has an error of about ε v₀/ℓ. For
v₀ = 7.8 km/s and ℓ = 10 m that is 10⁻¹³ rad/s in double precision and 5 × 10⁻⁵ rad/s
in single precision.

**Theorem.** (a) The part has exactly the linear momentum and the angular momentum
that its particles had, however bad the fit. (b) If the fit is exact (e = 0), (33)
is the orthogonal projection of the actual velocities on the velocities the part
admits, in the inner product Σ m a · b, and the kinetic energy falls by
½ Σ m |v − v̂|², v̂ being the velocities of the part's model. (c) If the actual
velocities are admissible as well, nothing changes and no energy is lost.

*Proof.* (a) The first row of (33) reads m V_A + ω_A × s_A + S_A ξ̇ = Σ m v, which
by (12) says that the momenta agree. The second row reads
s_A × V_A + J_A ω_A + H_A ξ̇ = Σ m p^A × v. The left side is the bracket of (13).
Rotated to inertial axes, the right side is Σ m (r_k − x_A) × ṙ_k. Add x_A × P on
both sides: the angular momenta about the inertial origin agree. (b) With e = 0
the right side of (33) is Σ m J_kᵀ v_k. These are the normal equations of
min Σ m |v_k − J_k u|². The residual is orthogonal to every admissible field, v̂
among them, and Pythagoras gives the energy. (c) The residual is zero. ∎

Summed over the parts, P and L of the vehicle are conserved.

**The moment arm matters.** With p̂ in place of p^A in (33) the solution is still a
projection, but L is off by Σ m e × v, which is of first order in the misfit when
the vehicle rotates. Then (a) holds only if e = 0. So a projection by itself does
not conserve angular momentum. It does so with the actual arms, or when the part
reproduces the actual shape.

**What a bad fit costs.** With e ≠ 0 the model of the part has the inertia J_A
instead of the actual J, both about the centre of mass. The angular momentum is kept,
so the part turns a little faster or slower, and a rigid part changes its kinetic energy
by −½ ωᵀ(J_A − J)ω to first order in e. That can be a gain. A script outside the
repository (NumPy 2.5.5) confirms the formula. In random parts deformed by 5 % of their
size the energy grew by at most 2 × 10⁻⁴ of itself. In 2.2 × 10⁴ random parts of 10 or
20 particles deformed by up to 5 % the iteration (32) always converged; at 40 % it gave up
in 2 of 1000.

Strain energy is not conserved: the part starts with the strain its own shapes
can represent. What the joint carried is lost or shows up as vibration, as in
flight.

## 12. What is not modeled

- **Foreshortening, and the stiffness that comes from axial load.** A bent beam
  is shorter along x by ½∫(v′² + w′²)dx. A linear shape (1) does not know it, so
  (8) has the centrifugal softening of ∂J/∂η but not the stiffening of a rotating
  beam, nor the softening by axial compression. The virtual work of masses and
  axial forces that move by δ(½∫(v′² + w′²)dx) toward O adds the stiffness

    K_ij → K_ij − ∫ N(x) (v_i′ v_j′ + w_i′ w_j′) dx,
    N(x) = a × (mass ahead of x) − (axial force applied ahead of x),   (34)

  N being the compression at station x and a the axial acceleration without
  gravity. Its relative size is N ℓ²/(π² E I). For a vehicle pushed at O alone this
  is −a G of the contract. Drag D at station x_D adds −D ∫₀^{x_D}, which a G does
  not contain. A slosh mass counts at its own station, and its tank tilts: a
  displacement η across the tilted axis moves the mass by −η v_i′(x_s) along x, so

    K_is → K_is − a m_s v_i′(x_s),   (34a)

  for bending coordinate i and slosh coordinate s in the same plane. The liquid then
  comes to rest where the pendulum hangs, at η = v′/Λ. Both are right for the shape
  v = x, a rigid turn θ about O: the potential a Σ m_k (x_k cos θ − η_k sin θ) of the
  turned vehicle has the second derivatives −a Σ m_k x_k and −a m_s. The caller adds
  them to `stiffness`, which is an ordinary field, when they matter.
- **Fast spin.** For the same reason the model needs |ω|² small against the square
  of the bending frequencies.
- **Start-up of the flow** (A5), and the mass inside the lines, which is counted
  with the tank it came from.
- **Gyroscopic torque of rotors.** Turbopumps with angular momentum h_r add
  −ω × h_r, which a caller can add to the torque.
- **Engine inertia against the gimbal motion** ("tail wags dog"): `gimbal`.
- **Gravity gradient** (A3).
- **Slosh** beyond small amplitude, in free fall, or against the tank dome.

## 13. Disagreements and errors found

1. **The contract.** Its particle equations are right (§3.4). Its variable-mass
   terms are right for a rigid hull with the flow symmetric about the axis. They
   leave out ω × h (§7.3) and every flow term that involves the modes (§7.5).
2. **Eke** keeps both parts of q in (3.6) and then drops the drain part s'_m in
   (3.9), arguing that the flow is steady. That cannot hold for a tank that
   empties: by §7.2 the exit part alone depends on where O is. This module keeps
   both, as Eke's own (3.18) does for the torque.
3. **Wie (8.66a)** gives the kinetic energy of an appendage in a rotating frame
   without σ η² θ̇², while the text allows large rigid rotation. The missing term is
   the centrifugal force of §3.3, first order in η, so (8.67) is for slow
   rotation.
4. **Zipfel** differentiates the angular momentum with constant inertia (6.41).
   Combined with m(t), that loses J'_m and the jet damping.
5. **Meirovitch (34)** prints the unsteadiness force with the opposite sign to his
   (4). (4) is right. The term vanishes in steady flow.
6. **Scan errors in the OCR of Wie,** found by dimensions: (1.98) and (1.92b) have
   lost the dots of the accelerations, and (1.97) prints a position where the
   applied force belongs.

## 14. What the module provides

Names are the same in Rust and C++. Everything takes and returns SI units and body
components unless it says otherwise. N ≥ 1 in C++.

The languages differ where they must. A checked constructor is `new` in Rust and
returns a `Result`; in C++ it is `make`, host only, and throws
`std::invalid_argument`. A function that can fail and runs inside a kernel returns an
`Option` or a `Result` in Rust. In C++ it takes the place for its result as the last
argument, returns `true` or `FlexibleBodyError::None`, and leaves that place alone when
it fails: `factorize`, `solve`, `accelerations`, `runge_kutta_4_step`, `add_exhaust`,
`separated_state`. Lists of particles are a pointer and a count in C++.

**How the pieces fit.** Sum the particles of the empty and of the full vehicle into
two sets of integrals, A and B, with the same origin, axes and shapes. At the fill
fraction f the vehicle is A.blend(B, f), and its drain rate is ḟ (B − A). Add the
loads of §6 and §7, evaluated at the present state, and solve (8). The mass of a
slosh spring has to follow the fill level as well.

**Points and particles**

| Name | Content |
|---|---|
| `BodyPoint<T, N>` | `position` ρ, `mode_shapes` Φ_i. `new(position, mode_shapes)`. `displaced_position(η)` = p. `relative_velocity(state)` = ω × p + Φη̇. `inertial_position(state)` = x_O + R p. `inertial_velocity(state)` = ẋ_O + R(ω × p + Φη̇). |
| `MassParticle<T, N>` | `mass`, `position`, `mode_shapes`. `new(mass, point)`; zero mass is allowed. `point()`. |
| `BeamSection<T, N>` | `station` x and, per coordinate, `axial` u, `lateral_y` v, `lateral_z` w, `slope_y` v′, `slope_z` w′, `torsion` ϑ. `undeformed(station)` has all shapes zero. `point(y, z)` is (30). `ring_of_particles::<COUNT>(mass, radius_of_gyration)` is (31), particle j of mass μ/COUNT at the angle 2πj/COUNT from +y toward +z. `slosh_point(coordinate_y, coordinate_z)` is `point(0, 0)` with e_y added to shape `coordinate_y` and e_z to shape `coordinate_z`. |

**Integrals and state**

| Name | Content |
|---|---|
| `ShapeIntegrals<T, N>` | `mass`, `first_moment` s⁰, `inertia` J⁰, `inertia_linear[i]` J¹_i, `inertia_quadratic[i][j]` J²_ij, `translation_coupling[i]` S_i, `rotation_coupling[i]` H⁰_i, `gyroscopic_coupling[i][j]` G_ij, `modal_mass[i][j]` M_ij. `zero`, `from_particles`, `add_particle`, `add`, `scale(factor)`, `add_scaled(factor, other)` = self + factor · other, `blend(other, fraction)` = (1 − f) self + f other, `first_moment_at(η)` = s, `at(η)`. |
| `DeformedIntegrals<T, N>` | The integrals at one η: `mass`, `first_moment` s, `inertia` J, `inertia_derivative[i]` ∂J/∂η_i, `rotation_coupling[i]` H_i. `center_of_mass()` = s/m. |
| `FlexibleState<T, N>` | The contract's six fields. `rigid(position, velocity, quaternion, angular_velocity)` has η = η̇ = 0. `add_scaled`, `velocity_body()` = Rᵀẋ_O, `with_unit_quaternion()`, `is_finite()`. |

**Loads.** Each returns a `GeneralizedForce<T, N>`: `force`, `torque` about O and
`generalized`. That type has `zero`, `add(other)` and
`power(state)` = F · V + T · ω + Q · η̇.

| Name | Formula |
|---|---|
| `GeneralizedForce::point_force(force, point, state)` | (15) |
| `GeneralizedForce::uniform_gravity(integrals, state, gravity_inertial)` | §6.2 |
| `StructuralModel<T, N>` | Fields `stiffness` K, `damping` C. `new(K, C)`. `from_modes(modal_mass, frequency, damping_ratio)` fills the two diagonals of §6.3. `generalized_force(state)` = −Kη − Cη̇, `strain_energy(state)` = ½ ηᵀKη, `dissipated_power(state)` = η̇ᵀCη̇. |
| `SloshSpring<T, N>` | One lateral coordinate. `new(coordinate, mass, reciprocal_pendulum_length, damping_ratio)`: i, m_s, Λ, ζ. `frequency(a)` = √(Λ max(a, 0)), `generalized_force(state, a)` is (16), `potential_energy(state, a)` = ½ m_s Λ max(a, 0) η_i². |
| `InternalFlow<T>` | (22). Fields `net_mass_rate` (zero when balanced), `relative_momentum` q, `inertia_rate`. `zero`, `add_drain(rate, η)` with a `ShapeIntegrals` of mass rates, `add_exhaust(mass_flow, exit_position)` with the present position of the exit, `generalized_force(state)`. |
| `FeedLineSegment<T, N>` | (25). `new(mass_flow, start, end)` with two `BodyPoint`s, `generalized_force(state)`. |

**Motion**

| Name | Content |
|---|---|
| `FlexibleAcceleration<T, N>` | `linear` a_O, `angular` ω̇, `generalized` η̈, body components. `is_finite()`. |
| `MassMatrixFactorization<T, N>` | (27): `factorize(integrals, deformed)` gives nothing when (29) refuses. `solve(right_side)` is (28) for a right side given as a `GeneralizedForce`; it gives nothing when (29a) refuses or the result is not finite. It keeps the diagonals of A and M for that. |
| `inertial_force(integrals, deformed, state)` | The velocity terms on the right of (8): −ω × (ω × s) − 2 ω × (S η̇), and so on. |
| `accelerations(integrals, state, applied)` | The solution of (8), or nothing: when (29) or (29a) refuses, or when the result is not finite. |
| `state_derivative(state, acceleration)` | §9, as a `FlexibleState`. |
| `runge_kutta_4_step(acceleration_at, t, state, h)` | One step for a function (t, state) → acceleration, then the projection of q. Nothing if any stage has none or the new state is not finite. |
| `linear_momentum`, `angular_momentum`, `kinetic_energy` (integrals, state), `gravitational_energy` (integrals, state, gravity_inertial) | (12), (13), (9), §5. Momenta in inertial components. |
| `separated_state(parent, parent_particles, part_particles)` | §11. The two lists describe the same particles in the same order, the second in the coordinates and shapes of the part. |

**What is refused.** `FlexibleBodyError` names the reason.

| Error | When |
|---|---|
| `NonFiniteInput` | NaN or infinity in a position, shape, mass, matrix, ratio or flow; at separation also in the state of the parent and in the particles |
| `NegativeMass`, `NegativeRadiusOfGyration`, `NegativeFrequency`, `NegativeReciprocalPendulumLength`, `NegativeMassFlow` | below zero |
| `NegativeDamping` | a damping ratio, or a diagonal entry of C, below zero |
| `AsymmetricMatrix` | \|a_ij − a_ji\| > 64 ε √\|a_ii a_jj\| in K or C. The factor 64 (`SYMMETRY_TOLERANCE_IN_EPSILONS`) is room for the rounding of a stiffness formed by quadrature. |
| `TooFewRingParticles` | COUNT < 3 |
| `CoordinateOutOfRange`, `RepeatedCoordinate` | a slosh coordinate ≥ N; the same one twice |
| `ParticleCountMismatch`, `ParticleMassMismatch` | lists of different or zero length; any two masses that differ |
| `SingularMassMatrix` | the part's 𝓜_A is refused by (29) or (29a), or the part has no mass |
| `ConfigurationFitDidNotConverge` | no convergence of (32) in 50 iterations |

A negative stiffness is not refused: a structure under axial load can have one.

## 15. Tests

Each follows from a statement above.

1. **Newton's law, directly.** For random particles, shapes, states and loads, put
   the solution into (3) and sum over particles: Σ m a = F, Σ m p × a = T,
   Σ m Φ_i · a = Q_i (§3.2). The accelerations and one second of motion against
   numbers from the external script of §3.4, which knows neither (3) nor (8).
2. **Integrals.** (11) against direct sums at a large random η; ∂J/∂η against a
   central difference, exact for a quadratic; the linear operations against the
   same operations on the masses; the symmetries of (5).
3. **Conservation** at large amplitude: P, L and energy, with fourth-order fall of
   the drift (§5, §9). With damping, the energy falls at the rate η̇ᵀCη̇ and P and L
   stay. In a uniform field the energy with its potential stays, and P and L grow by
   the impulse of the weight. (14) for the power of a load. (12), (13), (9) against
   sums over particles.
4. **Invariance.** Under a move of O (10), a change of basis that includes
   coordinates in units 10¹² apart, a rotation of the body axes, and a change of the
   units of mass, length and time.
5. **Limits.** A rigid vehicle about a point that is not its centre of mass against
   `rigid_body`, which works about the centre of mass; a stiff one, whose distance
   from it falls as 1/K; uniform gravity (§6.2).
6. **Closed forms.** Two masses on a spring, Ω² = k(1/m₁ + 1/m₂), its shift when one
   of them drains, and the same frequency in time. A mode that decays at its damping
   ratio. Four masses m on a cross that breathes along its arms while it spins, one
   coordinate with stiffness K and modal mass 4m: with 4 m r² ω constant,
   r̈ = r ω² − (K/4m)(r − r₀) linearizes to Ω² = K/4m + 3ω², which needs the
   centrifugal and the Coriolis terms at once. Wie's hybrid pole (9.25) and slosh
   pole (9.3a). The free–free frequencies λ² = 22.373 and 61.673 of
   cos λ cosh λ = 1 out of polynomial shapes that are not modes, and the first one
   again in time.
7. **Variable mass.** Rocket equation against gravity; (23) across the axis and
   about it, with the direction of ω; origin independence for O on the axis; (25)
   against (22) − ω × h, and against a packet halfway down the run of a bending
   vehicle, differentiated numerically for both directions of flow; the balances
   (26a) for a vehicle that turns, bends, drains and thrusts.
8. **Packets** (§7.6), flown by `rigid_body`, for a rocket that tumbles and burns
   30 % of its mass. The distance from (8) with (22) halves with the size of the
   packets: 2.455, 1.227, 0.614 for 500, 1000, 2000 of them, the largest difference
   in any component of the state in SI units. Twice the last result minus the one
   before is within 7 × 10⁻⁴. Without (22) the distance is 89.
9. **Sections.** A ring of 3 or 7 particles against the closed forms of a section,
   and the first two frequencies of a thick free–free beam made of rings against the
   roots of the frequency equation with rotary inertia,

     EI W⁗ + μ κ² Ω² W″ − μ Ω² W = 0,  W″ = 0 and EI W‴ + μ κ² Ω² W′ = 0 at the ends:

   18.275705881 and 42.592497149 in units of √(EI/μℓ⁴) for κ = ℓ/10.
10. **Separation.** (a), (b), (c) of §11, for parts whose shapes do and do not span
    the motion, and the same answer at orbital distance and speed.
11. **Refusals and size.** Each case of §8, systems with fewer particle coordinates
    than unknowns, NaN and infinity in the state, the loads and the integrals, each
    error of §14, single precision, and a vehicle with masses from 800 kg to
    4 × 10⁶ kg at 6.4 × 10⁶ m from the inertial origin.

*Do the tests notice an error?* 53 wrong signs, factors, dropped terms and dropped
checks were put into the Rust code one at a time, in (8), (9), (11), (13), (15), (16),
(22), (25), (28)–(33) and around them. 51 of them failed at least one test. The other
two change no legal result: another starting attitude for the fit (32), and writing the
unit shape of a slosh coordinate instead of adding it, where every other shape is zero.
The upper triangle of A is not read by the factorization, so it has a test of its own.

**Golden vectors.** `Cosmos/Rust/tools/emit_flexible_body_golden.cpp` writes them from
the C++ twin, which was written from this note and not from the Rust. Each table holds
random inputs with the results. Rust recomputes the results and compares every physical
quantity on its own scale.

| Table | Content | Tolerance |
|---|---|---|
| `sections` | `point`, `ring_of_particles`, `slosh_point` | 10⁻¹⁵ |
| `integrals` | `from_particles`, `blend`, `at`: every field | 10⁻¹⁴ |
| `loads` | every load of §6 and §7, the invariants of §5 | 10⁻¹⁴ |
| `accelerations` | `inertial_force`, `accelerations`, `state_derivative`; singular systems, which both refuse | 10⁻¹² |
| `trajectory` | a vehicle that bends, sloshes and burns under every load, with (22) and with (25) | 10⁻¹² |
| `separation` | `separated_state`, near the origin and in orbit | 10⁻¹² |
