# Numerical foundations, from first principles

**Serves:** every module of the vehicle library that solves an equation, finds
vibration modes, reads a table or integrates a function.
**Modules:** `Cosmos/Rust/cosmos_numerical/src/{linear_algebra,root_finding,
interpolation,quadrature}`; C++ twins in `Cosmos/Source/Numerical/`.
**Companion note:** `CholeskyFactorization.md`, which this one builds on.
**Reading program:** *Numerical Recipes* treats the same subjects in §2.3
(printed p. 48), §3.1 (114), §3.3 (120), §3.6 (132), §4.6 (179), §5.7 (229),
§9.3 (454), §9.6 (473), §9.7 (477) and §11.1 (570). Nothing here is taken from
it: the derivations below stand on their own, and its code was not opened.

## 1. What the physics hands us

| Physical question | Mathematical object | Section |
|---|---|---|
| Correction to `n` coupled balances | `J s = -F`, general square matrix | 3 |
| Free vibration of a free vehicle; principal axes | `K φ = λ M φ`, `J e = λ e`, symmetric | 4 |
| One balance with a known sign change | `f(x) = 0` on a bracket | 5 |
| Coupled balances of mass, energy, power | `F(x) = 0`, mixed units | 6 |
| Aerodynamic, enthalpy and property tables | a function known at knots | 7 |
| Enthalpy from heat capacity, loads from pressure | `∫ f dx`, smooth `f` | 8 |

How the books on this machine use these methods, and where they disagree:

- **Humble** needs roots twice and stops them in two different ways. For a
  heated duct (§3.4, printed p. 125) the iteration ends when the *change of the
  iterates* is small. In the available-heat method for the flame temperature
  (§4.4, steps 5 and 6, printed p. 169) it ends when the *residual* `Q − Q'` is
  small. Section 6.5 shows which of the two bounds the error.
- **Wie** states `K φ = ω² M φ` (1.220)–(1.221) with `ΦᵀMΦ = 1`, `ΦᵀKΦ = Ω²`
  (printed p. 111–112) but gives no method; **Zipfel** (App. A.3, printed
  p. 515–516) lists the eigenvalue theorems and the characteristic polynomial.
  The roots of a characteristic polynomial are ill-conditioned functions of its
  coefficients, so neither book's determinant is the way to compute.
- **Zipfel** (App. A.1) inverts by adjoint and determinant. We factor instead.
- **Zipfel** reads aerodynamic coefficients from tables in Mach number and
  angle of attack (§9.2.1, printed p. 301–304). **Humble** Table 4.4 is an
  enthalpy table meant to be read between its knots.
- **Sutton** says only "iterate".

Errors found in the books on the way are in section 11.

## 2. Notation and the arithmetic model

`ε` is `RealField::machine_epsilon`, the gap between 1 and the next number:
2⁻⁵² for `f64`, 2⁻²³ for `f32`. One operation on normal numbers obeys

    fl(a ∘ b) = (a ∘ b)(1 + δ),    |δ| ≤ ε/2.

`max|A|` is the largest absolute entry, `‖x‖∞` the largest absolute component,
`‖·‖₂` the Euclidean norm of a vector and its operator norm.

**Units.** These methods contain no physical constant. Every threshold is a
multiple of `ε` or `√ε`, so it is dimensionless and follows the precision. Where
a threshold is compared with entries of a matrix or components of a vector,
those must share one unit. Sections 4 and 6 say how that is arranged.

**`√ε` as a dividing line.** Round-off is of relative size `ε` and a mistake is
of relative size 1. `√ε` (1.5 × 10⁻⁸, or 3.5 × 10⁻⁴ in `f32`) is the geometric
mean, so it separates them with the widest margin on both sides. It is used
that way for asymmetry (4.5) and for the sign rule (4.6).

**No silent NaN.** `RealField::maximum` returns its first argument when the
second is NaN, so a norm built from it hides a NaN. Every routine tests its
input entry by entry with `is_finite` before it takes a norm.

## 3. LU factorization with partial pivoting

**Input:** a square matrix `A` of finite entries, `n × n`, `n ≥ 1`.
**Property used:** none beyond `det A ≠ 0`.

### 3.1 Derivation

If the first column of `A` is zero then `det A = 0`. Otherwise bring its
largest entry in absolute value to the top with a row exchange `P₁`:

    P₁A = [ a   wᵀ ]  =  [ 1     0 ] [ a   wᵀ ]        S = B − v wᵀ/a.
          [ v   B  ]     [ v/a   1 ] [ 0   S  ],

Multiply out the lower right block to check: `v wᵀ/a + S = B`. By induction the
Schur complement has `P₂S = L₂U₂`, and then

    [ 1  0  ] P₁A = [ 1       0  ] [ a   wᵀ ]
    [ 0  P₂ ]       [ P₂v/a   L₂ ] [ 0   U₂ ].

So `P A = L U` with `L` unit lower triangular and `U` upper triangular. The
block `P₂v/a` shows that later exchanges also permute the multipliers already
stored: whole rows are exchanged, factors included. If at some step the whole
remaining column is zero, then `det S = 0` and `A` is singular.

### 3.2 Algorithm

Work in place on a copy of `A`. For `k = 0 … n−1`:

1. Pivot row: the first `i ≥ k` with the largest `|a_ik|`.
2. If that value is not positive or not finite, fail with pivot index `k`.
3. Exchange rows `k` and `i` completely, and record it.
4. For `i > k`: `a_ik ← a_ik / a_kk`, then `a_ij ← a_ij − a_ik a_kj`, `j > k`.

The strict lower part holds `L`, the rest holds `U`. `permutation[i]` is the row
of `A` that ended in row `i`, so `(PA)_ij = A_{permutation[i], j}`.

`A x = b` becomes `L y = P b`, then `U x = y`:

    y_i = b_{permutation[i]} − Σ_{k<i} l_ik y_k,
    x_i = (y_i − Σ_{k>i} u_ik x_k) / u_ii.

`det P = ±1` by the parity of the exchanges, and `det L = 1`, so
`det A = det P · Π u_kk`.

### 3.3 What pivoting buys, and the bound the test uses

Every `|l_ik| ≤ 1`, so one step at most doubles the largest entry. For the
error, write the computed partial sums of entry `(i, j)` of `PA` as

    ŝ₀ = a_ij,    ŝ_k = ( ŝ_{k−1} − l_ik u_kj (1 + δ_k) ) / (1 + δ'_k),

with `|δ_k|, |δ'_k| ≤ ε/2`. Then
`ŝ_{k−1} − ŝ_k = l_ik u_kj + l_ik u_kj δ_k + ŝ_k δ'_k`. Sum over `k` and finish
with the last term (`u_ij` itself, or the division that gives `l_ij`):

    | PA − LU |_ij ≤ (ε/2) [ Σ_k |l_ik u_kj| + Σ_k |ŝ_k| ].

To first order `ŝ_k` is the part of the sum still to come,
`Σ_{r>k} l_ir u_rj`. So the term `r` is counted at most `r ≤ n` times:

    | PA − LU |  ≤  (n ε/2) |L||U|    entry by entry, to first order in ε.

The test allows `n ε |L||U|`.

**Limits.** The solution has relative error up to about `n ε κ(A)`, with `κ`
the condition number. A matrix that is singular in exact arithmetic usually is
not after rounding, so success does not prove that `A` is well conditioned.
Partial pivoting compares entries of one column, hence of different rows: rows
in different units must be scaled first. Section 6 does that for Newton's
method.

## 4. Symmetric eigenproblems

### 4.1 Physical systems

*Vibration.* Coordinates `x` of a structure about equilibrium have kinetic
energy `T = ½ ẋᵀMẋ` and strain energy `V = ½ xᵀKx`. Lagrange's equations are
`M ẍ + K x = 0`, and `x = φ e^{iωt}` gives

    K φ = λ M φ,    λ = ω².                         (Wie 1.219–1.221)

`M` is symmetric and positive definite, because kinetic energy is positive for
every nonzero velocity. `K` is symmetric because it is a matrix of second
derivatives. In a free structure a rigid displacement costs no strain energy,
so `K` is only semidefinite: a free beam in a plane has a double eigenvalue
`λ = 0`. Nothing here assumes `K ≥ 0`; a compressive load can make it
indefinite, and then a negative `λ` is a buckling instability, not an error.

*Principal axes.* `J e = λ e` for the inertia matrix `J` (Wie 6.31).

### 4.2 Reduction to one symmetric matrix

Factor `M = L Lᵀ` (`CholeskyFactorization.md`) and set `y = Lᵀφ`:

    K φ = λ L Lᵀ φ   ⇒   (L⁻¹ K L⁻ᵀ) y = λ y,    C = L⁻¹ K L⁻ᵀ = Cᵀ.

`C` is symmetric, so its eigenvalues are real and it has orthonormal
eigenvectors `y_i`. Back-transform with `φ = L⁻ᵀ y`:

    φ_iᵀ M φ_j = y_iᵀ L⁻¹ (L Lᵀ) L⁻ᵀ y_j = y_iᵀ y_j = δ_ij,
    φ_iᵀ K φ_j = y_iᵀ C y_j = λ_j δ_ij.

- **Normalization** `ΦᵀMΦ = 1` needs no extra step. `Φ` itself is orthogonal
  only when `M ∝ 1`.
- **Rigid-body modes survive.** `zᵀCz = (L⁻ᵀz)ᵀ K (L⁻ᵀz)`: `C` and `K` are
  congruent, so by Sylvester's law of inertia they have equally many positive,
  negative and zero eigenvalues.
- **Units.** `K` and `M` may mix displacements and rotations, N/m beside N m.
  `C` cannot: every entry has the unit of `λ`, s⁻², and `y` has none. All
  thresholds are therefore applied to `C`. `φ` carries 1/√kg for a
  displacement and 1/(m √kg) for a rotation.

Computation: solve `L W = K` column by column, then `L Cᵀ = Wᵀ`, that is, one
forward substitution per row of `W`.

A massless coordinate makes `M` singular, and the factorization reports it. The
caller has to eliminate such a coordinate statically first.

### 4.3 Jacobi's rotation

For symmetric `A` rotate in the plane of coordinates `p < q`:
`A' = GᵀAG`, with `G_pp = G_qq = c`, `G_pq = s`, `G_qp = −s`, `c² + s² = 1`.
The new off-diagonal entry is

    a'_pq = c s (a_pp − a_qq) + (c² − s²) a_pq.

Set it to zero and divide by `c s a_pq`. With `t = s/c`,

    1/t − t = (a_qq − a_pp)/a_pq = 2θ,    so   t² + 2θt − 1 = 0,
    t = sgn(θ) / ( |θ| + √(θ² + 1) ),     sgn(0) = +1.

This is the root of smaller magnitude: `|t| ≤ 1`, a rotation of at most `π/4`,
and it has no cancellation. Then `c = 1/√(t² + 1)` and `s = t c`.

Form `θ` as `(½a_qq − ½a_pp)/a_pq`: the halves come first, so that the
difference of two representable numbers of opposite sign cannot overflow. Under
the threshold of 4.4 `|θ| ≤ n/ε`, so `θ²` cannot overflow either.

Diagonal entries. From `a_qq − a_pp = (1 − t²)a_pq/t` and `c² = 1/(1 + t²)`,

    a'_pp = c² a_pp − 2cs a_pq + s² a_qq
          = a_pp + a_pq [ s²(1 − t²)/t − 2cs ]
          = a_pp + a_pq t c² [ 1 − t² − 2 ]  =  a_pp − t a_pq,
    a'_qq = a_qq + t a_pq    (the trace is unchanged).

Other entries, `r ≠ p, q`: `a'_rp = c a_rp − s a_rq`, `a'_rq = s a_rp + c a_rq`.
With `τ = s/(1 + c)` we have `1 − c = (1 − c²)/(1 + c) = s τ`, so

    a'_rp = a_rp − s (a_rq + τ a_rp),
    a'_rq = a_rq + s (a_rp − τ a_rq).

This is "old value plus a correction", and it loses nothing when the rotation is
small. The eigenvector matrix `V ← V G` follows the same two formulas on its
columns `p` and `q`.

**Why it converges.** Each pair keeps `a_rp² + a_rq²`, so the sum of squares off
the diagonal, `off²(A) = Σ_{i≠j} a_ij²`, falls by exactly `2 a_pq²`.

### 4.4 Order, threshold and termination

Sweep the pairs row by row: `p = 0 … n−2`, `q = p+1 … n−1`. Forsythe and
Henrici (1960) proved that this cyclic order converges when every angle stays
in a closed interval inside `(−π/2, π/2)`; ours stays in `[−π/4, π/4]`.
Convergence is quadratic once the off-diagonal part is small.

Skip a pair when `|a_pq| ≤ ε max|A|`, with `max|A|` taken once, before the
first rotation. Stop after the first sweep that rotates nothing.

- *It terminates.* Every rotation lowers `off²` by more than `2(ε max|A|)²`,
  so only finitely many happen.
- *It is accurate enough.* What is left off the diagonal is a symmetric `E`
  with `‖E‖₂ ≤ n ε max|A| ≤ n ε ‖A‖₂`. By Weyl's inequality no eigenvalue moves
  by more, which is the size of the rounding error of the sweeps.
- *It does not chase noise.* A pair criterion `ε√|a_pp a_qq|` is finer, but for
  two rigid-body modes both diagonal entries are themselves round-off, and it
  would keep rotating them.

A sweep limit guards against a defect. The classical order, which always
rotates the largest entry, cannot need more than `2 ln(n/ε)` sweeps: the largest
`a_pq²` is at least the mean, so `off²` falls by the factor `1 − 2/(n(n−1))` per
rotation, hence below `e⁻¹` per sweep of `n(n−1)/2`, and `off/‖A‖_F` must fall
from 1 to `ε/n`. In `f64` that is under 100 for `n ≤ 10⁶`, so
`MAXIMUM_SWEEPS = 100`. For the cyclic order this is a guard and not a theorem.
Measured, the last sweep without a rotation included: 5 to 13 sweeps for the
matrix of test 4 with 3 to 200 rows, 4 to 17 for a beam of 1 to 100 elements.

The diagonal entries grow at most to `n max|A|`. If one of them leaves the range
of numbers, the eigenvalue is not representable and the same failure is
reported.

### 4.5 Symmetry of the input

An assembled or rotated matrix is symmetric up to round-off. Accept
`|a_ij − a_ji| ≤ √ε max|A|` and continue with the average `½a_ij + ½a_ji`, the
nearest symmetric matrix. Report anything larger, since it is a mistake in the
caller. For the generalized problem `C` is tested, where units agree. `M` is
tested against `√ε √(m_ii m_jj)`, its own scale in the units of that entry,
because the factorization reads only the lower triangle.

### 4.6 Order and sign of the results

Eigenvalues ascend; the sort is stable. `φ` and `−φ` are both eigenvectors, so
fix the sign:

> The first component with `|φ_i| > √ε max_j|φ_j|` is positive.

For the generalized problem the rule is applied to `φ`, not to `y`. With the
nodes numbered from the engines, every mode then moves the engine end in the
positive direction, which is Wie's choice: `φ_i(0) = 2 > 0` for every mode in
(8.36d), printed p. 500. The more common rule, "largest component positive",
fails here: an antisymmetric mode has two largest components of opposite sign,
equal up to round-off, and two compilers may choose differently.

Three warnings for callers:

- **Repeated eigenvalue.** Only the subspace is determined, not the vectors in
  it. The double zero of a free beam comes back as some M-orthonormal pair.
  Compare projectors `Σ φ_i φ_iᵀ`, never the vectors. A caller that wants
  translation and rotation should write them down; they are known exactly.
- **Handedness.** The sign rule fixes each column by itself, so `det V` may be
  −1. Wie's inertia example (printed p. 358) has axes `(2,0,1)/√5`, `(0,1,0)`,
  `(−1,0,2)/√5`. The rule turns the third into `(1,0,−2)/√5`, and the set
  becomes left-handed. Negate one column before using `V` as a rotation.
- **Mixed units.** The rule compares components as numbers, a deflection in
  metres with a slope in radians. A common unit for all coordinates cancels. If
  only some of them change their unit, another component may decide and the sign
  may turn; with components of comparable size that takes a factor of `1/√ε`.

### 4.7 Accuracy

For the standard problem `|λ̂ − λ| ≤ p(n) ε ‖A‖₂`, with `p` a slowly growing
function of `n`, and the angle error of a vector is that bound divided by the
gap to the next eigenvalue (LAPACK Users' Guide, "Error Bounds for the Symmetric
Eigenproblem"). For the generalized problem

    |λ̂ − λ|  ≲  p(n) ε ( ‖M⁻¹‖₂ ‖K‖₂ + κ₂(M) |λ| )

(same guide, "... Generalized Symmetric Definite Eigenproblem"). There `K` and
`M` may be replaced by `DKD` and `DMD` with `D = diag(m_ii^(−1/2))`, which frees
the bound from the units: a mixture of displacements and rotations does no harm.

**A rigid-body eigenvalue is therefore a number of either sign of order
`ε λ_max`, not zero.** `ω = √λ` of it is NaN or a spurious slow oscillation of
order `√ε ω_max`. Set it to zero, or drop the mode, before taking a root.

**The rigid-body shapes have the same limit.** Let `P` be the projector on the
null space of `C` and `C⁺` its pseudo-inverse. An error `E` of `C` changes `P` to
first order by

    δP = −P E C⁺ − C⁺ E P.

Coordinate `i` of the structure is `φ_i = l_iᵀ y` with `l_i = L⁻¹e_i`, so the
rigid-body response `R_ii = Σ φ_i²`, summed over the rigid modes, is `l_iᵀP l_i`
and is wrong by at most

    |δR_ii| ≤ 2 ‖P l_i‖ ‖E‖ ‖C⁺ l_i‖ ≈ 2 √R_ii ‖E‖ |φ_i3|/λ_3,

`λ_3` the first flexible value, which dominates `‖C⁺l_i‖² = Σ_j φ_ij²/λ_j²`. At
the end of a uniform free beam `√R_ii = |φ_i3| = 2` (test 8), which gives
`8 ε λ_max/λ_3` for `‖E‖ = ε λ_max`. Since `λ_max` grows like the fourth power of
the number of elements, refining the mesh makes the rigid modes *worse*:
`8 ε λ_max/λ_3` is 5 × 10⁻¹¹ for 8 elements and 1.3 × 10⁻⁸ for 32. The measured
error stayed below half of it on 22 meshes of 1 to 80 elements. Where that is
too much, write the rigid modes down; they are known exactly.

## 5. One equation on a bracket: Brent's method

**Input:** `f` continuous on `[lower, upper]` with values of opposite sign at
the ends. Then a root exists (intermediate value theorem). Physics supplies the
bracket: a chamber fills at low pressure and empties at high pressure.

### 5.1 The two ingredients

*Bisection* halves the bracket. From width `w` to `2δ` it needs
`N = ⌈log₂(w/2δ)⌉` evaluations, whatever `f` is.

*Interpolation of the inverse function.* Near a simple root fit `x` as a
polynomial in `f` through the last points and evaluate it at `f = 0`. Let `b` be
the best point, `a` the previous one, `c` the point across the root, and

    s = f_b/f_a,   u = f_a/f_c,   r = f_b/f_c = s u,   m = (c − b)/2.

With three points Lagrange's formula at `f = 0` is

    x = a f_b f_c / ((f_a−f_b)(f_a−f_c)) + b f_a f_c / ((f_b−f_a)(f_b−f_c))
      + c f_a f_b / ((f_c−f_a)(f_c−f_b)).

The three coefficients add up to 1. Subtract `b` and use the ratios:

    x − b = (a − b) s / ((1−s)(u−1)) + (c − b) u r / ((1−u)(1−r)).

Over the common denominator `q = (u−1)(r−1)(s−1)` the first term is
`(b−a) s (r−1)/q`. In the second, `u r (s−1) = s u (r − u)` because `r = s u`,
so it is `−(c−b) s u (u−r)/q`. Together

    x − b = −p/q,   p = s [ 2m u (u − r) − (b − a)(r − 1) ].

With two points (`a = c`, so `b − a = −2m`) the secant step is

    x − b = −f_b (b − a)/(f_b − f_a) = −p/q,   p = 2ms,   q = 1 − s.

### 5.2 Safeguards

Interpolation can leave the bracket or creep. Brent's rules (Computer Journal
14 (1971) 422; the conditions as listed by Wikipedia, "Brent's method"): turn
the sign so that `p ≥ 0` and `d = p/q`, and accept `d` only if

    2p < 3 m q − |δ q|     the new point lies within 3/4 of the way to c,
    2p < |e q|             the step is under half the step before last, e.

Otherwise bisect. By the first rule every evaluation falls inside the bracket.
That is not idle: with 9 in place of 3 the method steps over `c` on the table
`(0, 0.41, 0.6, 1) → (−0.86, −0.36, 0.0015, 0.032)`, which has a sharp bend next
to its root. By the second rule `|d|` halves every two accepted steps, so after
about `2 log₂(w/δ)` interpolations a bisection is forced. The number of
evaluations is then at most of order `N²`, and it cannot fail to converge.

A step shorter than `δ` is replaced by `δ` toward `c`, so that the bracket
closes from the other side.

**What it costs.** At the simple roots of the tests 8 to 13 evaluations reach
10⁻¹², where bisection needs 41 to 43. A multiple root is slow: `x³` on `[−1, 4]`
to 10⁻⁸ takes 86 against `N = 29`, and SciPy 1.18.1's `brentq`, a separate
implementation, takes 89. The largest ratio seen on 200 000 random functions was
3.1. So the statement that the method never takes more than twice as many steps
as bisection (Moler 2015) does not hold, and a caller should allow at least
`4N` iterations. A failure returns the best point found.

### 5.3 Stopping

    δ = 2ε|b| + tolerance/2,     stop when |m| ≤ δ or f_b = 0.

The root is between `b` and `c`, and `|c − b| = 2|m| ≤ 2δ`. Hence

    | b − root | ≤ tolerance + 4ε|b|.

`tolerance` is absolute, in the unit of `x`. Zero asks for full precision; if
the root may be 0, give a positive tolerance, since `ε|b|` then shrinks with
`b`.

### 5.4 Algorithm

    a ← lower;  b ← upper;  evaluate f_a, then f_b
    if f_a = 0 return a;  if f_b = 0 return b
    require opposite signs
    c ← a;  f_c ← f_a;  d ← b − a;  e ← d
    repeat at most maximum_iterations times:
      if |f_c| < |f_b|:  (a, b, c) ← (b, c, b),  and the same for f
      δ ← 2ε|b| + tolerance/2;  m ← ½c − ½b      (cannot overflow)
      if |m| ≤ δ or f_b = 0:  return b
      if |e| < δ or |f_a| ≤ |f_b|:  d ← m;  e ← m
      else:
        p, q from 5.1 (secant when a = c);  if p > 0: q ← −q, else p ← −p
        if 2p < min(3mq − |δq|, |eq|):  e ← d;  d ← p/q
        else:  d ← m;  e ← m
      a ← b;  f_a ← f_b
      b ← b + (d if |d| > δ, else δ with the sign of m)
      f_b ← f(b)
      if f_b and f_c have the same sign:  c ← a;  f_c ← f_a;  d ← b − a;  e ← d

The convergence test runs once more after the last allowed evaluation, so a
root found on that evaluation is returned. A NaN value ends the search with the
abscissa where it occurred. An infinite value has a sign and is allowed.

**What it cannot see.** A sign change through a pole looks like a root: `1/x` on
`[−1, 1.5]` returns a point next to 0. Where that is possible the caller checks
the residual.

## 6. Several equations: damped Newton's method

### 6.1 Scales come first

`n` balances `F_i(x) = 0` in `n` unknowns: Pa, kg/s and W beside each other. A
norm of such a vector has no meaning, and neither has "small". The caller gives

- `X_j > 0`, a typical size of unknown `j`, in its unit;
- `R_i > 0`, the size of the terms that cancel in balance `i`, in its unit.

Work with `ξ_j = x_j/X_j`, `ρ_i = F_i/R_i` and `J̃_ij = (∂F_i/∂x_j) X_j/R_i`,
all dimensionless.

### 6.2 The step

Taylor: `ρ(ξ + σ) = ρ(ξ) + J̃σ + O(σ²)`. Put the linear part to zero:

    J̃ σ = −ρ,    x_j ← x_j + λ X_j σ_j.

In exact arithmetic `σ_j X_j` does not depend on the scales. They enter only
through the pivot choice, the norms, and the difference increment. If a unit
changes by a power of two and its scale with it, every scaled number is the
same bit for bit.

**Quadratic convergence.** Let `x*` be a root with `J` invertible there, and
`e_k = x_k − x*`. Expand `0 = F(x*) = F(x_k) − J e_k + ½F''[e_k, e_k] + …` and
insert `F(x_k) = −J s_k`, with `s_k` the full step:

    e_{k+1} = e_k + s_k = ½ J⁻¹ F''[e_k, e_k] + O(e³).

In one variable `e_{k+1}/e_k² → F''/(2F')`; for `x² − 2` this is `1/(2√2)`.

### 6.3 The Jacobian by differences

`∂F/∂x_j ≈ (F(x + h e_j) − F(x))/h` has truncation error `½h|F''|` and rounding
error `2ε|F|/h`. The sum is least at `h = 2√(ε|F|/|F''|)`. With `|F| ~ R` and
`|F''| ~ R/X²` this is of size `√ε X`, so

    h_j = √ε max(|x_j|, X_j).      (KINSOL, "Mathematical Considerations", 7.6)

Use the increment that was really applied: `x⁺ = x_j + h_j`, `h ← x⁺ − x_j`.
Difference the scaled residuals over the scaled increment, in this order:

    J̃_ij = ( ρ_i(x + h e_j) − ρ_i(x) ) / ( h/X_j ).

The relative error of `J̃` is of order `√ε`, which adds a linear term:
`|e_{k+1}| ≲ C|e_k|² + √ε|e_k|`.

If `F(x + h e_j)` is not finite, the point left the domain of `F`: use `−h_j`.

### 6.4 Damping

Far from the root the full step may overshoot. Measure progress with
`g(λ) = ½‖ρ(ξ + λσ)‖₂²`. Its slope along the Newton direction is

    g'(0) = ρᵀJ̃σ = −ρᵀρ = −2 g(0) < 0,

so a small enough step always helps. Accept `λ` when the decrease is a fraction
`α` of what the slope promises:

    g(λ) ≤ g(0) + αλ g'(0) = (1 − 2αλ) g(0),   α = 10⁻⁴   (KINSOL, 7.2.5).

The right side rounds to `g(0)` for `λ ≤ ε/(8α) = 2.8 × 10⁻¹³`, so `g(λ) < g(0)`
is asked for as well. Without that a residual that never falls is accepted there,
once in every iteration, until the iterations are used up.

Start at `λ = 1`, so that the end game is the pure Newton method. After a
failure fit a parabola to `g(0)`, `g'(0)` and `g(λ)`; its minimum is at

    λ* = g(0) λ² / ( g(λ) − g(0) + 2 g(0) λ ).

Failure means `g(λ) > (1 − 2αλ)g(0)`, so the denominator exceeds
`2(1 − α)g(0)λ` and `λ* < λ/(2(1 − α))`: the trial at least halves by itself. A
lower limit keeps one bad value from collapsing the step:
`λ ← max(λ*, 0.1 λ)`. The 0.1 is a choice; any fraction well below ½ gives the
same solution.

If the trial value or its `g` is not finite there is no parabola: `λ ← λ/2`. A
function may therefore return NaN to forbid a point, such as a negative
temperature. A trial point beyond the largest number is forbidden too, and `F`
is not called there. A table that holds its last value has a finite residual at
infinity, which could be the smaller one, and infinity would be the "solution".

If after shortening `λ‖σ‖∞ ≤ ε`, the next trial would no longer move the
unknowns on their own scale. It is not made; the search stops and says so. That
happens at a local minimum of `‖ρ‖` that is not a root, with a wrong Jacobian, or
when `F` is noisier than the tolerances assume.

### 6.5 When to stop

The two stopping rules of the books are not equivalent.

- *Residual*: `‖ρ‖∞ ≤ residual_tolerance`. It bounds the imbalance. The error
  may be as large as `‖J̃⁻¹‖` times that.
- *Step*: `‖σ‖∞ ≤ step_tolerance` for the **full** step, `λ = 1`. From 6.2,
  `e_k = −σ_k + O(σ_k²)`: the full step *is* the error of the current iterate,
  and after it has been taken the error is of order `σ_k²`.

A *damped* step proves nothing: it is short because the line search failed.
KINSOL tests `λσ` and therefore reports that case separately; here only the full
step counts.

**A short step alone proves nothing either.** `e = −σ` neglects `O(σ²)`, and
that term is as large as `σ` itself where the function is steep and curved. Take
a trace species, `ρ = ln(x/10⁻¹²)`, whose scale was given as `X = 1`. At
`x = 10⁻⁹` the full step is `−6.9 × 10⁻⁹`, below `√ε`, while the answer is a
thousand times too large. For `1/x`, which has no root, the full step at `10⁻⁹`
is `10⁻⁹`. In both cases the residual gives it away. So the step rule also
demands a small residual *after* the step:

    ‖σ‖∞ ≤ step_tolerance   and
    ‖ρ(x + Xσ)‖∞ ≤ max(step_tolerance, residual_tolerance).

Near a root of a problem scaled as in 6.1 the new residual is of order `σ²`, far
below that. If it is not, the iteration goes on.

With `step_tolerance = √ε` the error after the last step is of order `ε`. So
`NewtonSettings::to_working_precision` uses `√ε` for the step and `ε` for the
residual. If `F` is itself computed by iteration with relative error `η`, the
step tolerance must exceed `κ(J̃) η`.

On the step rule the last step is still taken, and of the two points the one
with the smaller finite `‖ρ‖₂` is tested and returned.

The price: a residual whose scale is too small by `1/√ε` or more has round-off
above the tolerance and ends with an error instead of a solution. The remedy is
the right scale.

At a root where `J` is singular the error only halves per iteration and the
step rule leaves an error of the order of the tolerance, not its square.

### 6.6 Algorithm

    evaluate F(x);  fail if any component is not finite
    for iteration = 0, 1, 2, …:
      if ‖ρ‖∞ ≤ residual_tolerance:  return x
      if iteration = maximum_iterations:  fail, with x as best estimate
      J̃ from the supplied Jacobian or by differences;  fail if not finite
      factor J̃;  fail if singular;  solve J̃σ = −ρ
      λ ← 1;  evaluate F(x + Xσ)
      if ‖σ‖∞ ≤ step_tolerance:
        of x and x + Xσ take the one with the smaller finite ‖ρ‖₂
        if its ‖ρ‖∞ ≤ max(step_tolerance, residual_tolerance):  return it
      line search of 6.4 from λ = 1, whose value is known;  fail if it stalls
      x ← x + λXσ

`iterations` counts factorizations and `evaluations` counts calls of `F`,
differences included; `F(x + Xσ)` is evaluated once per iteration. Every failure
after the start carries the best estimate.

## 7. Tables

**Input:** knots `x_0 < x_1 < … ` with values `y_i`, all finite.

**Ends are clamped.** Outside the knots the end value is held. That is an
extrapolation with zero slope, a statement about physics: for a drag coefficient
above the last tabulated Mach number it is reasonable, for an enthalpy it is
wrong. The caller has to know which. A NaN argument gives NaN.

**Interval.** All tables share one search. It returns two knots and a fraction:

    x ≤ x_first:   lower = upper = first,  t = 0
    x ≥ x_last:    lower = upper = last,   t = 0
    x is NaN:      lower = upper = first,  t = NaN
    otherwise:     x_lower ≤ x < x_upper, neighbours, by bisection of the index,
                   t = (x − x_lower)/(x_upper − x_lower)

and every linear interpolation is `y_lower + t (y_upper − y_lower)`, in this
form. A knot belongs to the interval on its right, where `t = 0`. So a tabulated
value comes back exactly, and so does an end value beyond the end.

**Span.** Twice the span of the knots must be a number, and twice the span of the
values. Otherwise a difference may overflow and the table is wrong without a
sign of it: between knots at `∓1.7 × 10³⁰⁸` the fraction at 0 would be
`1.7 × 10³⁰⁸/∞ = 0` instead of ½. The factor 2 covers `2h₀ + h₁` in 7.4.

### 7.1 Piecewise linear

    p = y_i + t (y_{i+1} − y_i),    t from the search above.

The error is `½(x − x_i)(x − x_{i+1}) f''(ξ)`; the product is largest in the
middle, `h²/4`, so `|f − p| ≤ h² max|f''|/8`. One knot is a constant.

`derivative` is the slope of the interval to the right of `x`, at the last knot
the slope from inside, and zero beyond the ends and for a single knot.

### 7.2 Bilinear, for two-dimensional maps

Values `z_ij` at `(x_i, y_j)`; interpolate in `y` along the two rows, then
between the rows in `x`:

    z_i(y) = z_ij + t (z_{i,j+1} − z_ij),    p = z_i + s (z_{i+1} − z_i).

Expanded, `p` is symmetric in the two directions, so their order matters only to
round-off. It is exact for `a + bx + cy + dxy` and continuous across cell edges,
because on an edge it is the linear interpolant of that edge alone.

### 7.3 Fixed capacity

`FixedTable<T, CAPACITY>` holds the same knots in two arrays and a `count`, for
a GPU kernel. It is the same function as 7.1, with the same operations in the
same order, so the two agree bit for bit. The unused places are zero and are
never read. In C++ a zero-initialized aggregate has `count = 0`, which no
validated table has: it returns NaN and reads nothing.

### 7.4 Monotone cubic (after Fritsch and Carlson)

A smooth curve through monotone data must not invent a maximum: an enthalpy
table inverted for temperature would get two roots. On an interval of length `h`
with `Δ = (y_{i+1} − y_i)/h`, slopes `m_i`, `m_{i+1}` at its ends, and
`t = (x − x_i)/h`, the cubic Hermite interpolant and its derivative are

    p  = y_i + (x − x_i) ( m_i + t ( c + t d )),     p' = m_i + t ( 2c + 3 t d ),
    c  = 3Δ − 2m_i − m_{i+1},     d = m_i + m_{i+1} − 2Δ.

All coefficients are slopes, so no power of `h` can underflow. Check at `t = 1`:
`p = y_i + h(m_i + c + d) = y_i + hΔ` and
`p' = m_i + 6Δ − 4m_i − 2m_{i+1} + 3m_i + 3m_{i+1} − 6Δ = m_{i+1}`.
At and beyond the ends the value is that of the end knot. The derivative there is
the slope of the end knot, and zero beyond.

**Condition for monotonicity.** If `Δ = 0` both slopes must vanish. Otherwise
put `a = m_i/Δ`, `b = m_{i+1}/Δ`. Then

    p'(t)/Δ = 6t(1 − t) + a (1 − t)(1 − 3t) + b t (3t − 2).

For fixed `t` this is affine in `(a, b)`, so on the square `[0, 3]²` it is
smallest at a corner, where it equals

    (0,0): 6t(1−t)    (3,0): 3(1−t)²    (0,3): 3t²    (3,3): 3(1−2t)².

None is negative, so **slopes with `0 ≤ a, b ≤ 3` give a monotone cubic.**

**Slopes.** Interior knots, with `h₋, Δ₋` on the left and `h₊, Δ₊` on the right:

    m = (h₊ Δ₋ + h₋ Δ₊)/(h₋ + h₊),     m = 0 if Δ₋Δ₊ ≤ 0.

It is the slope of the parabola through three knots, second-order accurate. The
exception puts the only possible extrema at knots. Test it by comparing signs:
the product of two slopes of 10⁻¹⁷⁰, or 10⁻²³ in `f32`, underflows to 0 and would
flatten a rising curve. End knots, with `h₀, Δ₀` next to the end and `h₁, Δ₁`
beyond:

    m = ((2h₀ + h₁) Δ₀ − h₀ Δ₁)/(h₀ + h₁),   m = 0 if its sign is not that of Δ₀.

With two knots both slopes are `Δ₀`.

**Limiter.** For every interval with `a² + b² > 9` let `f = 3/√(a² + b²)`,
computed from the unlimited slopes. Each knot is then multiplied by the smaller
factor of its two intervals. Afterwards `(a, b)` lies in the disc of radius 3,
which lies in the square, for both intervals: a further reduction of either
coordinate stays inside. The published method applies the factors one interval
after the other, so its result depends on the direction of travel. Taking the
minimum makes the curve of the mirrored table the mirrored curve. An interval
with `Δ = 0` has the factor 1; both its slopes are zero already.

On smooth data with nonzero slope `a, b → 1`, the limiter is idle, and the
three-point slopes make the interpolant third-order accurate. A parabola is
reproduced exactly, on unequal intervals too, because all three slope formulas
are exact for it.

**Too steep.** `Δ`, `c` or `d` of finite data can exceed the largest number, for
example a step of 10³⁰⁰ over a distance of 10⁻¹⁰. The curve would return NaN, so
the constructor refuses such a table and names the interval.

## 8. Gauss–Legendre quadrature

**Input:** `f` smooth on a finite interval, `n ≥ 1` nodes.

### 8.1 Why the zeros of `P_n`

`P_n` is orthogonal on `[−1, 1]` to every polynomial of lower degree. Divide a
polynomial `f` of degree at most `2n − 1` by it: `f = u P_n + r`, with `u` and
`r` of degree at most `n − 1`. Then `∫f = ∫r`, because `∫u P_n = 0`. At the zeros
of `P_n`, `f(x_k) = r(x_k)`, and `n` nodes integrate `r` exactly if the weights
are the integrals of the Lagrange polynomials,

    w_k = ∫ P_n(x) / ( (x − x_k) P_n'(x_k) ) dx.          (DLMF 3.5.18)

So `n` evaluations are exact through degree `2n − 1`. Degree `2n` fails, and by
a known amount: for `f = x^{2n}` the error is

    γ_n = 2^{2n+1} (n!)⁴ / ( (2n + 1) ((2n)!)² ).     (DLMF 3.5.19, 3.5.21)

On `[a, b]` map `x = (a + b)/2 + ((b − a)/2) x_k` and multiply by `(b − a)/2`.

### 8.2 The weights in closed form

Recurrence (DLMF 18.9.1 with Table 18.9.1) and derivative (18.9.17 with
`α = β = 0`):

    (j + 1) P_{j+1} = (2j + 1) x P_j − j P_{j−1},    P_0 = 1,  P_1 = x,
    (1 − x²) P_n' = n (P_{n−1} − x P_n).

Multiply the recurrence at `x` by `P_j(y)`, subtract the same with `x` and `y`
exchanged, and sum over `j = 0 … n−1`. The right-hand sides telescope:

    (x − y) Σ_{j<n} (2j + 1) P_j(x) P_j(y) = n [ P_n(x) P_{n−1}(y) − P_{n−1}(x) P_n(y) ].

Set `y = x_k`, where `P_n(x_k) = 0`, divide by `x − x_k` and integrate over `x`.
On the left only `j = 0` survives and gives 2:

    2 = n P_{n−1}(x_k) ∫ P_n(x)/(x − x_k) dx = n P_{n−1}(x_k) P_n'(x_k) w_k.

At a zero `n P_{n−1}(x_k) = (1 − x_k²)P_n'(x_k) =: D_k`, hence

    w_k = 2 / ( (1 − x_k²) P_n'(x_k)² ) = 2 (1 − x_k²) / D_k².

All weights are positive and add up to 2, so rounding errors in `f` are averaged
and not amplified.

### 8.3 The nodes, by Newton's method

Start for the `k`-th largest zero, `k = 1 … ⌊n/2⌋`, at

    x = cos( π (k − ¼)/(n + ½) ).

DLMF 18.16.5 with `α = 0` says that the zero `cos θ_k` lies to the left of this
point, and 18.16.2 bounds it on the other side by `θ_k ≤ kπ/(n + ½)`. The
largest zero is the hardest case. For large `n` its angle tends to `j₀/(n + ½)`,
with `j₀ = 2.4048` the first zero of the Bessel function `J₀` (value from SciPy
1.18.1, `jn_zeros`). The start has `¾π = 2.3562` in its place, the first term of
McMahon's expansion of that zero (DLMF 10.21.19): 2.0 per cent less, which is
4.0 per cent of the distance `1 − x ≈ θ²/2` to the end of the interval.

Newton's step is `P_n/P_n' = P_n (1 − x²)/D`. Its error constant is
`P_n''/(2P_n')`, and Legendre's equation `(1 − x²)P'' − 2xP' + n(n+1)P = 0`
gives it at a zero: `x/(1 − x²)`. So after a step `Δ` the error relative to the
distance `1 − x²` is below `(Δ/(1 − x²))²`. Therefore stop after the first step
with `|Δ| ≤ √ε (1 − x²)`: what remains is of order `ε`. Also stop when `|Δ| ≤ ε`,
since the node cannot be represented any better. That is the looser condition
only where `1 − x² < √ε`: next to the ends of rules with more than about 130
nodes in `f32`, or 20 000 in `f64`.

Form `1 − x²` as `(1 − x)(1 + x)`, which keeps its relative accuracy near the
ends. Relative errors run 2 × 10⁻², 4 × 10⁻⁴, 2 × 10⁻⁷, 3 × 10⁻¹⁴ at the outermost
zero, so four steps are enough, and four was the most needed for any node of the
rules with `n = 2 … 200`, 500 and 1000. `MAXIMUM_NEWTON_STEPS = 10` guards
against a defect.

**Rules that a precision cannot hold.** The largest zero is about
`1 − ½(j₀/n)² = 1 − 2.9/n²`, and the largest `f32` below 1 is `1 − 6 × 10⁻⁸`. For
`n` of several thousand the search can therefore end on 1 itself, where the
weight is `0/0`, or put two zeros on one number. So demand of each zero that it
is positive and below the one before it, the first one below 1, and report a
failure otherwise. Measured in `f32`, the first rule refused is `n = 7237` and the
last one accepted `n = 9454` (tried up to 10 400). By the same estimate `f64`
has every rule up to about 10⁸ nodes.

Compute the positive half, mirror it, and set the middle node of an odd rule to
exactly 0, with `w = 2/(n P_{n−1}(0))²`. Nodes ascend, and sums run in that
order.

**Accuracy.** From `w ∝ (1 − x²)⁻¹P'⁻²` and Legendre's equation,
`d ln w/dx = −2x/(1 − x²)` at a zero. Next to the ends `1 − x² ≈ (j₀/n)²`. So a
rounding error `ε` in the node is multiplied by about `n²/3` in the *relative*
error of the last weight. Those weights are themselves of order `1/n²`, so the
integral keeps an absolute error of order `ε`. Compared with 60-digit arithmetic
for `n` = 2, 5, 20, 64, 100, 200 and, at ten of its nodes, 1000, every node was
within 0.4 `ε` and every weight within 1.0 `ε` absolutely. The largest relative
error of a weight was 630 `ε` at `n = 100` and 7.7 × 10⁴ `ε` at `n = 1000`, both
below `n²/3`. Building a rule costs `O(n²)`.

## 9. Interfaces

Names are the same in both languages. Rust returns `Result`; C++ throws
`std::invalid_argument` for bad input and `std::runtime_error` when an iteration
fails, except in the two host/device headers. A failed iteration also hands over
its best estimate.

| Item | Input | Output | Fails when |
|---|---|---|---|
| `DenseMatrix` | rows, or a shape | row-major storage | empty or ragged rows; an index or shape mismatch is a programming error |
| `LuFactorization::factorize` | square matrix | `L`, `U`, permutation | not square, empty, not finite, singular (pivot index) |
| `.solve(b)`, `.determinant()` | | `x`; `det A` | |
| `symmetric_eigen_decomposition` | symmetric matrix | ascending `values`, `vectors` in columns, `sweeps` | not square, empty, not finite, not symmetric, no convergence or an eigenvalue out of range |
| `generalized_symmetric_eigen_decomposition` | `K`, `M` | the same, `ΦᵀMΦ = 1` | also: shapes differ, `M` not positive definite (pivot) |
| `brent_root` | `f`, `lower`, `upper`, `tolerance`, `maximum_iterations` | root | interval, tolerance, no sign change (both values), NaN (where), no convergence |
| `solve_system` | `F`, initial, scales, settings | `NewtonSolution` | 6.6 |
| `solve_system_with_jacobian` | also `∂F_i/∂x_j` in physical units | same | same |
| `PiecewiseLinear`, `MonotoneCubic` | knots | `value`, `derivative`; the cubic also `slopes` | lengths differ, not finite, not increasing, under 1 (2) knots; the cubic also: too steep |
| `BilinearTable` | two knot vectors, matrix of values | `value(first, second)` | also: shape mismatch |
| `FixedTable` | knots | `value` | also: more knots than `CAPACITY` |
| `GaussLegendreRule`, `integrate` | `n`; `f, a, b, n` | nodes and weights; integral | `n = 0`; limits not finite; no convergence |

`integrate` accepts `a > b` and changes sign, as the integral does. As a method
of a rule it cannot fail, and limits that are not finite give NaN.

`NewtonScales` holds `X` and `R` of 6.1 and refuses a value that is not positive
and finite. `NewtonSettings` holds the two tolerances and the iteration limit and
refuses a negative one. `NewtonSolution` has `unknowns`, `residuals` (both in
their own units), `residual_norm` `‖ρ‖∞`, `step_norm` `‖σ‖∞` of the last full step
(0 if there was none), `iterations` and `evaluations`.

**Host and device.** Only two headers run in a kernel.

- `CholeskyFactorization.h`: `N × N` in C arrays, the recurrence of
  `CholeskyFactorization.md` §3, column by column, reading only the lower
  triangle. Failure is a return value: the index of the first pivot that is not
  positive or not finite, and that pivot; success is a value no index can have.
  On failure the factor must not be used. `lower`, `solve_lower`, `solve_upper`,
  `solve`, `transform` (`L z`), `log_determinant` and `reconstruct` as in
  `cholesky.rs`. No throw, no allocation.
- `FixedTable.h`: a trivially copyable aggregate as in 7.3. `value` is marked;
  the factory that validates and throws is not.

## 10. Tests that follow from the mathematics

**Linear algebra.**
1. `|PA − LU| ≤ nε|L||U|` entry by entry on random matrices; `|l_ij| ≤ 1`.
2. A solution known in advance; `det` of a triangular matrix and of a
   permutation; `det(AB) = det A det B`.
3. A zero leading entry needs the exchange; an exactly singular matrix is
   reported.
4. `(−1, 2, −1)` tridiagonal: `λ_k = 2 − 2cos(kπ/(n+1))`, vectors
   `sin(jkπ/(n+1))`.
5. `Q diag(λ) Qᵀ` with chosen `λ` and `Q` a product of reflections returns `λ`.
6. `VᵀV = 1`, `AV = VΛ`, trace and determinant. The sign rule at a node: the
   matrix of test 4 with its middle row and column listed first, where every
   second mode has a first component that is zero up to round-off.
7. A free-free bar of `n` equal two-node elements, unit length and unit
   properties. An element of length `h` adds `(1/h)[[1, −1], [−1, 1]]` to `K` and
   `(h/6)[[2, 1], [1, 2]]` to the consistent `M`, or `h/2` to both diagonal
   entries of the lumped one. Shapes `cos(jkπ/n)` diagonalize both matrices, end
   rows included:

       λ_k = 6n² (1 − cos θ)/(2 + cos θ),   θ = kπ/n,   k = 0 … n,

   for the consistent mass matrix, and `2n²(1 − cos θ)` for the lumped one. The
   value at `k = 0` is the rigid-body mode. For `n = 2` these are Wie's (8.21)
   and (8.19).
8. A free-free beam of unit length, mass and bending stiffness. An element has
   the coordinates `(v, v')` at each end and cubic shapes, and adds

       K = 1/h³ [ 12   6h   −12  6h  ]     M = h/420 [ 156   22h   54    −13h ]
                [ 6h   4h²  −6h  2h² ]               [ 22h   4h²   13h   −3h² ]
                [ −12  −6h  12   −6h ]               [ 54    13h   156   −22h ]
                [ 6h   2h²  −6h  4h² ]               [ −13h  −3h²  −22h  4h²  ]

   (the integrals of `N_i''N_j''` and `N_iN_j`, checked in exact arithmetic; Wie
   (8.45) in another order). One element has `λ = 0, 0, 720, 8400`. Otherwise:
   `ΦᵀMΦ = 1`; two rigid-body values below `ε λ_max`; the first bending value
   converges as `h⁴`, from above, to `β⁴`, where `cos β cosh β = 1` is solved by
   `brent_root`. The rigid-body projector is known from mechanics: a unit force
   at one end accelerates that end by `1 + (1/2)²/(1/12) = 4` and the far end by
   `1 − 3 = −2`, to the accuracy of 4.7.

   *The end of every flexible mode moves by 2.* Take `φ'''' = λφ` with
   `φ'' = φ''' = 0` at both ends, multiply by `xφ'` and integrate over `[0, 1]`:

       λ ∫ x φ φ' = λ ( ½φ(1)² − ½∫φ² ),
       ∫ x φ' φ'''' = −∫φ'φ''' − ∫x φ''φ''' = ∫φ''² + ½∫φ''² = (3/2) ∫φ''².

   Multiplying by `φ` instead gives `∫φ''² = λ∫φ²`. Hence `φ(1)² = 4∫φ²`, and
   `∫φ² = 1` for unit mass. Wie has the same two numbers for this beam: the 2 in
   (8.36d) and the rigid-body response `a₀ = 4` in (8.37), printed p. 500.
9. Change of units: `K → DKD`, `M → DMD` leaves `λ` alone and gives `D⁻¹Φ`.
10. Repeated eigenvalues through the projector. Entries near the largest number:
    diagonal `∓10³⁰⁸` with coupling `10³⁰⁷` has `λ = ∓10³⁰⁸ √1.01`.

**Roots.**
11. Error within `tolerance + 4ε|x|` on functions with known roots. Each point
    asked for is the one that follows from the definitions: Lagrange's formula
    of 5.1 and the distances of 5.2. The parabola `x = (1 + y)²` is solved by its
    first three points, and a jump from −1 to 1 by halving down to the bracket
    of 5.3.
12. Functions that defeat secant steps: `x⁹`, the sigmoid
    `tanh(10⁶(x − 0.3)) + 0.9`, and `x e^{−1/x²}`, flat to all orders at its root.
    False position is still far from the root after the evaluations Brent's
    method needs. No evaluation leaves the bracket known so far.
13. Newton: `e_{k+1}/e_k² → 1/(2√2)` for `x² − 2`; one step for an affine
    system; `arctan x` from a point where the undamped method diverges, with the
    second trial at the minimum of the parabola; `x³ − 1` from 0.1, whose first
    trials have the fractions 1, 0.1 and 0.01; a logarithm whose full step
    leaves its domain; an unknown that starts at 0. Equations without a root end
    with an error: `x² + 1`, and `1/x`, whose full step from `10⁻⁹` is short
    (6.5). `ln(x/10⁻¹²)` from `10⁻⁹`, where the step is as short, must still
    reach its root. With `J = −1` and `F = 1` at the start 0 the points asked for
    are the fractions `λ` themselves, so values given one after the other show
    every rule of 6.3 to 6.5: the two sides of the bound for `g`, the vertex of
    the parabola, the limit 0.1, the halving, the end at `ε`.
14. Unit change by `2^k` with the scale: the same scaled iterates, bit for bit.
15. A heated duct against its closed form (below), by differences and with its
    derivatives in physical units.

**Tables.**
16. Knots are returned exactly, ends are held, NaN stays NaN.
17. Linear: second order, and within `h² max|f''|/8`.
18. Monotone cubic: monotone data give a monotone curve for random and for
    step-like data, where the unlimited cubic overshoots; third order on a
    smooth function; a parabola exactly, on unequal intervals; the derivative is
    continuous; mirror symmetry; a table that is too steep is refused. Turns
    and plateaus of random steps are those of the curve, whose slope integrates
    to its values.
19. Bilinear reproduces `a + bx + cy + dxy`; the transposed table agrees.
20. `FixedTable` equals `PiecewiseLinear` bit for bit.

**Quadrature.**
21. Exact through degree `2n − 1`; degree `2n` is wrong by `γ_n`.
22. Closed forms for `n = 1, 2, 3, 5`; `Σw = 2`; the zeros of `P_n` and
    `P_{n+1}` interlace, so none is missing or found twice.

**The heated duct.** A perfect gas flows without friction through a pipe of
constant area and takes up heat `q` per unit mass. Mass, momentum and energy
between stations 1 and 2 are

    G = p₂v₂/(R T₂),   p₂ − p₁ = G(v₁ − v₂),   q = c_p(T₂ − T₁) + ½(v₂² − v₁²)

(Humble 3.169–3.171, printed p. 124, with the sign of `v₁²` corrected). Unknown
are `p₂`, `T₂`, `v₂`, in Pa, K and m/s, so the system needs its scales. It also
has a closed form. Momentum is `p(1 + γM²) = const`. Mass flow is
`p M/√T = const`, so `T ∝ M²/(1 + γM²)²` and

    T₀ ∝ F(M²),   F(m) = m (1 + ½(γ − 1)m) / (1 + γm)²,

    F(M₂²) = (1 + q/(c_p T₀₁)) F(M₁²).               (Humble 3.174)

With `Φ` for the right-hand side this is a quadratic for `m = M₂²`:

    (½(γ − 1) − γ²Φ) m² + (1 − 2γΦ) m − Φ = 0,

and the smaller positive root is the subsonic state. The square in the
denominator of `F` is missing in Humble (3.175). Without it `F` grows without
limit and there would be no thermal choking at `M = 1`.

The test uses hydrogen as a perfect gas with `γ = 1.4`, `R = 8.314462618/0.002016`
J/(kg K), `p₁ = 300` kPa, `T₁ = 500` K, `M₁ = 0.2` and `q = 1.5 × 10⁷` J/kg. The
scales are `(p₁, T₁, v₁)` for the unknowns and `(G, p₁, q)` for the residuals.

**How much the tests see.** Single errors were planted in scratch copies of both
languages, one at a time in every line of code: an operator exchanged, a
comparison turned or made strict, an absolute value or a root dropped, a constant
changed, an assignment deleted. Of the 699 that still compile in the Rust the
tests notice 669, 13 of them through the golden vectors alone. Of the 1130 in the
C++ headers the C++ tests, which do not read the golden vectors, notice 1063. The
other 30 and 67 were read one by one. They

- have no effect: a start value that is overwritten, a sum with a term that is
  zero, a condition that another one repeats, the absolute value of a Newton step
  that is always positive (8.3);
- decide a tie, `<` in place of `≤`;
- or change the number of evaluations of Brent's method in rare cases. Without
  the reset of `d` in the last line of 5.4 the count differed in 4 of 8 million
  random tables. The bound of 5.3 on the error does not depend on it.

### Golden vectors

`Cosmos/Rust/tools/emit_numerics_golden.cpp` prints them with 17 significant
digits, and the `golden_tests.rs` of each Rust directory compute them again. The
tables carry their inputs. Both languages use the same correctly rounded
operations `+ − × ÷ √`; only `sin`, `cos`, `exp`, `ln`, `tanh` and `arctan` come
from a library. With contraction switched off, equal operations in equal order
give equal numbers, and they do: the 1745 rows agree in every bit, although the
C++ was written from this note and not from the Rust. The tolerances are for the
day when one side is rearranged, or runs with another library.

*Counts* of evaluations, iterations and sweeps have to be equal. That is fair
only if they do not hang on the last digits of a library function. With errors of
up to two units in the last place on every library call, 300 times over, no count
in the tables changed. Two cases that failed this test were taken out: Newton's
method for `arctan x` from 10⁶, where the difference in a quotient is 67 units in
the last place of the function, and Brent's method for `e^{x−1} − 1` with
tolerance 0. In the place of the first is `x/√(1 + x²)`. It levels off in the same
way, the undamped method takes `x` to `−x³`, and every machine rounds it alike.

*Numbers.* `κ` is the condition number in the maximum norm, exact in the table
below. The bound for the factors has to contain it: LAPACK, which orders the
elimination differently, gets an `L` of the Hilbert matrix that differs by
1800 `ε`, and `4nε` would be 24 `ε`. LAPACK stays within all the tolerances
given here for the first three tables, and uses at most 26 % of one.

| Table | Rows | Columns | Tolerance |
|---|---|---|---|
| `cholesky` | `[[4,−2,1],[−2,4,−2],[1,−2,4]]` (`κ = 6`); the mass matrix of one beam element (`κ = 1295`) | the matrix, `lower`, the solution for `b = (1, 2, …)`, `Lb`, `log_determinant` | `4nκε` of the largest entry |
| `lu` | the same two; `[[0,1],[1,1]]` (`κ = 4`); `[[2,1,1],[−2,1,0],[2,−1,4]]`, whose candidates for a pivot are of equal size (`κ = 7`); the 6 × 6 Hilbert matrix (`κ = 29070279`) | the matrix, `lower`, `upper`, `permutation`, the solution for `b = (1, 2, …)`, `determinant` | the same; the permutation equal |
| `symmetric_eigen` | tests 4 (`n = 7`), 6 (node, `n = 9`), 7 (`n = 5`, both masses), 8 (1 and 8 elements); Wie's inertia matrix; `[[2,1,1],[1,2,1],[1,1,2]]` with the values 1, 1, 4 | the matrices, values, vectors, sweeps | values `4nε λ_max`; vectors that over the gap; for a repeated value the projector, twice that |
| `brent` | `x³ − 2` on `[0, 2]`, `cos x` on `[0, 3]`, `e^{x−1} − 1` on `[−4, 1.5]`, `(x + 3)(x − 1)²` on `[−4, 4/3]`, the three functions of test 12 on `[−1, 4]`; tolerances 10⁻⁸ and, for four of them, 0. Three tables, linear between the knots: `(0, 6, 9, 15, 21)` with `(−0.1, −60, 0.008, 3, 0.03)` to 10⁻⁸, and to 0.5 `(−3, −2, 1, 8)` with `(−1000, −4, 1, 1000)` and `(−5, 4, 7, 14, 15)` with `(−4, −2, 0.001, 0.001, 4)`. A random search found them: one of the three needs another number of evaluations as soon as a detail of 5.3 or 5.4 is changed | function, interval, tolerance, root, evaluations | a hundredth of the tolerance plus `8ε` of the root |
| `newton` | differences, working precision, unit scales: `x² − 2` from 1, `arctan x` from 1.5 and 10, `x/√(1 + x²)` from 10 and −10³, `x³ − 1` from 0.1, `ln x` from 10, `cos x − x` from 0; the heated duct from the inlet state | case, start, scales, solution, `iterations`, `evaluations` | 10⁻¹⁴ of the value or of its scale |
| `failure` | thirteen inputs without an answer: dependent rows, an indefinite matrix and mass, no change of sign, a gap in the domain, too few steps, a start that is NaN or outside the domain, an infinite derivative, two equations that contradict each other, `x² + 1`, `abs(x) + 1` | problem, kind of error, its fields | kind, place and counts equal; estimates `4√ε` |
| `interpolation` | knots `(0, 1, 1.1, 3, 3.5, 9)`, values `(0, 0.1, 5.1, 5.2, 80, 80.1)`, where the limiter acts and both end slopes are 0; knots `(−0.5, 1, 2.5, 4.5, 8)`, values `(1, 2, 2.5, 1.5, −3)`, where neither happens; the knots, `±10³⁰⁰`, and `x` from −1 to 10 in steps of 0.1 | `x`, linear, its slope, fixed, cubic, its slope | `8ε` of the largest value, `32ε` of the steepest secant |
| `bilinear` | the map `sin 3x + y³` on `(0.1, 0.4, 0.9) × (−0.7, 0.2, 1)`: its nodes and an 11 × 11 grid that reaches beyond them | `x`, `y`, value | `8ε` of the largest value |
| `gauss_legendre` | `n` = 1, 2, 3, 5, 16, 33, 64 | `n`, index, node, weight | `4ε` absolute |
| `integral` | `x³ − x` on `[−1, 3]` with 2 nodes and with 1, `1/x` on `[1, 2]` with 5, `eˣ` from 1 to −2 with 9 | integrand, limits, number of nodes, value | `4ε` of the integral of the magnitude |

## 11. Errors found in the books

Each was checked on the page image, so none is a scanning error.

1. **Humble (3.171)**, printed p. 124: `+½v₁²` must be `−½v₁²`. The bracket
   subtracts the total enthalpy at station 1.
2. **Humble (3.175)**, printed p. 125: the denominator must be `(1 + γM²)²`.
3. **Humble**, same page, example: a pipe of 1 cm diameter has an area of
   7.85 × 10⁻⁵ m², not 0.008 m².
4. **Humble**, printed p. 171: the example uses 70.538 kJ/mol for H₂ at 2500 K;
   Table 4.4 on p. 170 has 70.438. The interval 2500 to 2700 K is called a 220 K
   range. The interpolated 2635 K is right either way.
5. **Wie** after (1.223), printed p. 111: `Φ` "is an orthogonal matrix" holds
   only for `M ∝ 1`. In general `ΦᵀMΦ = 1`.
6. **Wie** after (1.235), printed p. 114: the matrix printed as `Φ` for three
   equal masses has columns `(1,1,1)/3`, `(1,0,−1)/2`, `(1,−2,1)/6`. These are
   not mass-normalized: `ΦᵀΦ = diag(1/3, 1/2, 1/6)`. With `x = Φq` and
   `q̈ + Ω²q = Φᵀu` the rigid-body response would be `1/(9s²)`, but (1.234) on
   the same page gives `1/(3s²)`. The printed matrix is `Ψ⁻ᵀ` for the
   unnormalized shapes `Ψ`. The normalized columns are `(1,1,1)/√3`,
   `(1,0,−1)/√2`, `(1,−2,1)/√6`.
7. **Wie (8.42)**, printed p. 501: the rigid-body term must be `−2/s²`. A force
   at one end of a free beam pushes the other end backwards (test 8). The book's
   own shape `φ₀ = 2 − 3x` (8.36b) says so: `φ₀(0)φ₀(1) = 2·(−1)`. The leading
   `−2` of (8.43) must be `+2` for the same reason.

## 12. Sources

Books, by printed page: Wie, *Space Vehicle Dynamics and Control*, 2nd ed.,
§1.3.9 (111–114), §6.3 (355–358), §8.2–8.3 (494–502). Humble, Henry and Larson,
*Space Propulsion Analysis and Design*, §3.4 (124–125), §4.4 (168–171). Zipfel,
*Modeling and Simulation of Aerospace Vehicle Dynamics*, App. A (513–516),
§9.2.1 (301–304).

Papers: G. E. Forsythe and P. Henrici, "The cyclic Jacobi method for computing
the principal values of a complex matrix", Trans. AMS 94 (1960) 1–23, theorem
for conditions (II) and (IV), p. 3–4. F. N. Fritsch and R. E. Carlson, SIAM J.
Numer. Anal. 17 (1980) 238–246, known here through the Wikipedia article below.
R. P. Brent, Computer Journal 14 (1971) 422–425: abstract only.

Web, all accessed 2026-12-25:

- NIST Digital Library of Mathematical Functions, <https://dlmf.nist.gov/3.5>,
  <https://dlmf.nist.gov/10.21>, <https://dlmf.nist.gov/18.9>,
  <https://dlmf.nist.gov/18.16>.
- LAPACK Users' Guide, <https://www.netlib.org/lapack/lug/node54.html>
  (reduction), `node81.html`, `node90.html` and `node99.html` (error bounds).
- SUNDIALS, KINSOL, "Mathematical Considerations",
  <https://sundials.readthedocs.io/en/latest/kinsol/Mathematics_link.html>.
- <https://en.wikipedia.org/wiki/Brent%27s_method>,
  <https://en.wikipedia.org/wiki/Monotone_cubic_interpolation>.
- NIST, "CODATA Value: molar gas constant" (exact, 2022 adjustment),
  <https://physics.nist.gov/cgi-bin/cuu/Value?r>, for the duct test.
- C. Moler, "Zeroin, Part 2: Brent's Version" (2015),
  <https://blogs.mathworks.com/cleve/2015/10/26/zeroin-part-2-brents-version/>.

Independent computations, run on 2026-12-25 and used only as checks: SciPy 1.18.1
(`eigh`, `brentq`, `jn_zeros`), NumPy 2.5.5 (`solve`, `det`, `leggauss`), and
60-digit decimal arithmetic for the nodes and weights.
