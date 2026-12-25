# Planets and their atmospheres, from first principles

**Serves:** the ground and the air under a vehicle. Given a position, the
gravity there, the geodetic latitude, longitude and altitude, the local axes and
the velocity of a co-rotating atmosphere. Given an altitude, the temperature,
pressure, density, molar mass, heat-capacity ratio, speed of sound, viscosity
and mean free path. Earth is complete here. Mars gives data to the same types
(`MarsAtmosphere.md`).
**Builds on:** `notes/topics/astrodynamics.tex`, which has the zonal harmonics,
the geodetic coordinates and drag in a co-rotating atmosphere. This note adds a
geodetic inverse with no singular latitude, the level surface of the gravity
model, and the atmosphere itself.
**Modules:** Rust
`Cosmos/Rust/cosmos_atmosphere/src/{planet,gas,hydrostatic_layers,planetary_atmosphere,earth}.rs`,
C++
`Cosmos/Source/Atmosphere/{Planet,Gas,HydrostaticLayers,PlanetaryAtmosphere,Earth}.h`,
golden vectors `Cosmos/Rust/golden/planet_atmosphere_*.tsv`.

**The property everything rests on.** A static perfect gas obeys a linear,
homogeneous, first-order equation for its pressure. With a piecewise-linear
temperature that equation has a closed form, the same one for every planet. So
Earth and Mars differ in their constants and not in their code.

Page numbers are printed folios. *USSA76* is the *U.S. Standard Atmosphere,
1976*, NOAA-S/T 76-1562 (NTRS 19770009539), read from its page images because
its text layer is unusable. Everything labelled *measured* was computed with the
Rust module, by its tests or by a program that calls it. A *separate script* is
an independent implementation that shares no code with it.

## 0. Where this started, and what the sources say

pious-squid (David RC Dayton, MIT licence) supplied two ideas: the drag
velocity is `v - Omega x r`, because the air turns with the planet, and density
is a table of 28 exponential shells. Both are kept. What it lacks is added:
altitude above an ellipsoid (it subtracts the equatorial radius from `|r|`, so
it reads 21.4 km too low over a pole), temperature, pressure, speed of sound,
and any planet but Earth.

| Source | What this note uses | Where it differs from the others |
|---|---|---|
| **Wie 2e** | Potential with J2 (3.122), its J2 part (3.123) and the force components (3.127)–(3.129) | Agrees with section 2.1 term by term |
| **Zipfel** | `v_I = v_E + Omega x s` (8.3), (10.45); geodetic angles (10.33)–(10.40); gravity in geographic axes (10.41); a two-layer atmosphere, pp. 265–266 | The north component of (10.41) has the wrong sign. The atmosphere stays isothermal from 11 to 80 km. The geodetic inverse uses the approximations (10.34), (10.35) and takes longitude from an arcsine, which loses the quadrant |
| **Humble** | Zonal potential (2.17), p. 42; mean and maximum density to 35 786 km, Table 2.5, p. 46; one exponential for pressure (3.134), p. 117 | (2.17) as transcribed starts its sum at `j = 1` and has `P_j sin(jL)`; it must be `j >= 2` and `P_j(sin L)` |
| **Sutton 9e** | Appendix 2, p. 747: rows of the standard atmosphere | Rows mix geopotential and geometric altitude (section 8) |
| **USSA76** | Every constant and table of section 6 | Four misprints in its Table 2 (section 8) |

## 1. Symbols

| Symbol | Meaning | Unit | Code name |
|---|---|---|---|
| r = (x, y, z), r | position from the planet's centre, its length; Z is the spin axis | m | `position` |
| mu | gravitational parameter GM | m³/s² | `gravitational_parameter` |
| a, b | equatorial and polar radius of the reference ellipsoid | m | `equatorial_radius`, `polar_radius()` |
| f, e² | flattening (a − b)/a; first eccentricity squared f(2 − f) | – | `flattening`, `first_eccentricity_squared()` |
| J2 | second zonal harmonic, unnormalized, referred to a | – | `second_zonal_harmonic` |
| Omega | rotation rate about +Z | rad/s | `rotation_rate` |
| phi, lambda, h | geodetic latitude, longitude, altitude | rad, rad, m | `latitude`, `longitude`, `altitude` |
| z | in sections 4–6, geometric altitude (the h above) | m | `altitude` |
| H | geopotential altitude | m | `geopotential_altitude` |
| g0, r0 | gravity and effective radius that define H | m/s², m | `standard_gravity`, `effective_radius` |
| p, rho, T | pressure, density, kinetic temperature | Pa, kg/m³, K | same words |
| T_M | molecular-scale temperature T M0/M | K | `molecular_scale_temperature` |
| M, M0 | molar mass; its value in the well-mixed air | kg/mol | `molar_mass` |
| R | molar gas constant | J/(mol K) | `molar_gas_constant` |
| N_A | Avogadro constant | 1/mol | `avogadro_constant` |
| gamma | heat-capacity ratio c_p/c_v | – | `heat_capacity_ratio` |
| L_b | dT_M/dH in layer b, positive when it warms upward | K/m | `lapse_rate` |
| kappa | g0 M0/R | K/m | `gravity_over_gas_constant` |

## 2. The planet

### 2.1 Gravity is the gradient of one potential

**Assumption P1.** The planet is symmetric about its spin axis and its exterior
field is cut after the second zonal harmonic. In normalized coefficients the
largest term left out, (2, 2), is 170 times smaller than C20 on Earth (EGM96)
but only 9 times smaller on Mars (GMM-3), where it changes surface gravity by up
to 6e-4 of itself.

```text
U(r) = (mu / r) [ 1 - J2 (a/r)^2 (3 z^2/r^2 - 1) / 2 ],      g = grad U
```

Write `U = mu r^-1 - (mu J2 a^2 / 2)(3 z^2 r^-5 - r^-3)` and use
`d(r^-n)/dx = -n x r^(-n-2)`:

```text
dU/dx = -mu x r^-3 - (mu J2 a^2/2) (-15 x z^2 r^-7 + 3 x r^-5)
      = -(mu x / r^3) [ 1 + (3/2) J2 (a/r)^2 (1 - 5 z^2/r^2) ]
dU/dy = the same with y
dU/dz = -mu z r^-3 - (mu J2 a^2/2) (6 z r^-5 - 15 z^3 r^-7 + 3 z r^-5)
      = -(mu z / r^3) [ 1 + (3/2) J2 (a/r)^2 (3 - 5 z^2/r^2) ]
```

Nothing divides by `sqrt(x² + y²)`, so the poles are ordinary points. The centre
is not: the exterior field has no value there and the result is not a number.

*Sign check.* For geocentric latitude `phi_c` the northward component is
`(1/r) dU/dphi_c = -3 mu J2 a² sin(phi_c) cos(phi_c) / r^4`. It is negative in
the north: the bulge pulls a satellite toward the equator. This is what exposes
the sign in Zipfel (10.41).

**One reference radius.** Only the product `J2 a²` appears. A harmonic published
for a radius `R_ref` is therefore referred to `a` exactly by

```text
J2 = -sqrt(5) Cbar20 (R_ref / a)^2
```

where `-sqrt(5)` undoes the full normalization of degree 2, order 0. `Planet`
then needs a single radius for its ellipsoid and its harmonic.

### 2.2 The air turns with the planet

**Assumption P2.** With no wind the atmosphere rotates rigidly with the planet.
The velocity of that frame at `r` is

```text
Omega x r = (-Omega y, Omega x, 0)
```

It is 465.10 m/s on Earth's equator and 240.73 m/s on Mars's. Wind is added in
`WindAndFlightCondition.md`.

### 2.3 Geodetic coordinates to position, and the local axes

The outward normal of `(x² + y²)/a² + z²/b² = 1` makes the angle phi with the
equatorial plane. With `N = a / sqrt(1 - e² sin² phi)` the point at altitude h
along the normal is

```text
x = (N + h) cos phi cos lambda
y = (N + h) cos phi sin lambda
z = (N (1 - e^2) + h) sin phi
```

The rows of `east_north_up` are the unit vectors of increasing lambda, phi and
h:

```text
E = (-sin lambda,            cos lambda,           0      )
N = (-sin phi cos lambda,   -sin phi sin lambda,   cos phi)
U = ( cos phi cos lambda,    cos phi sin lambda,   sin phi)
```

Longitude is measured in whatever frame the components are given in. Pass
planet-fixed components for a map longitude. Altitude, latitude and the
atmosphere do not depend on the choice.

### 2.4 Position to geodetic coordinates: the nearest point

Altitude is the distance to the ellipsoid, so find the nearest point. Let
`p = sqrt(x² + y²)`. Stationarity of `|P - Q|²` on the ellipse gives
`P - Q = t (Q_p/a², Q_z/b²)` for a multiplier `t`, hence
`Q_p = p/(1 + t/a²)` and `Q_z = z/(1 + t/b²)`.

Use lengths in units of a, `P = p/a`, `Z = z/a`, `B = b/a = 1 - f`, and the
shifted multiplier `s = B² + t/a²`. Then `Q_p/a = P/(s + e²)` and
`Q_z/b = B Z/s`, and the ellipse equation becomes one scalar equation:

```text
F(s) = ( P/(s + e^2) )^2 + ( B Z/s )^2 - 1 = 0,    s > 0
```

*The root is the global minimum.* For `s >= 0` both `1 + t/a²` and `1 + t/b²`
are non-negative, so the Lagrangian `|P - Q|² + t (Q_p²/a² + Q_z²/b² - 1)` is
convex in Q and its stationary point minimizes over the whole ellipse.

*The root is easy.* On `s > 0` each term of F is decreasing and convex, so F has
one root and Newton's method started to its left climbs to it without passing
it. Two starting values lie to the left:
`F(s) >= (P² + B²Z²)/(s + e²)² - 1` gives `s >= sqrt(P² + B²Z²) - e²`, and the
second term alone gives `s >= B|Z|`. Replacing `s + e²` by s gives the upper
bound `sqrt(P² + B²Z²)`, so the start is within e² of the root. Because
`F'' <= (3/s)|F'|`, the error obeys `E_next <= (3/(2 s)) E²`. For Earth that is
7e-3, 7e-5, 7e-9, 7e-17. Algorithm:

```text
s = max( sqrt(P^2 + (B Z)^2) - e^2,  B |Z| )
repeat, at most 64 times:
    c = P/(s + e^2);  q = B Z/s
    next = s + (c^2 + q^2 - 1) / ( 2 (c^2/(s + e^2) + q^2/s) )
    stop when next is not greater than s
    s = next
```

The sequence only increases, so the first step that does not is round-off, and
the loop needs no tolerance. Away from the centre of the Earth or Mars it takes
at most 7 evaluations of F. The slow points are close to the ring
`Z = 0, P = e²`, 43 km from Earth's centre, the centre of curvature of the
ellipse at its equator. There `(BZ/s)²` dominates F and a step multiplies s by
3/2. It stops dominating once it is below epsilon, that is once s has grown by
`epsilon^(-1/2)`. So the count is at most `log(6.7e7)/log(1.5) = 45` and a few
more in double precision: 47 was the most in two million trials near the ring
(separate script). The cap is never reached.

*Reading off the answer.* The normal at Q is `(Q_p/a², Q_z/b²)`, proportional to
`(c, n)` with `c = P/(s + e²)` and `n = Z/s`. So

```text
phi    = atan2(n, c)
h      = a (s - B^2) sqrt(c^2 + n^2)
lambda = atan2(y, x)
```

The altitude formula is `|t|` times the length of `(Q_p/a², Q_z/b²)` with the
sign of t, negative inside. At a pole `c = 0` and phi is exactly ±pi/2.
The axis has no longitude, and the code returns 0 there. It has to test for the
axis, because `atan2(0, -0)` is pi.

*The one degenerate set.* When `Z = 0` and `P <= e²` the start is not positive.
The nearest points are two, mirror images across the equator. Take the northern
one: `s = 0`, `c = P/e²` (0 for a sphere), `n = sqrt(1 - c²)/B`. The centre gets
altitude −b. The branch must test `s <= 0` and leave everything else to the
iteration. A position that is not a number fails every comparison, ends the loop
at its first step and stays not a number. With the test turned round, x = 7e6 m
with a corrupted z came back as latitude 0 and altitude −1.04e9 m.

*Round-off.* F is evaluated to a few epsilon and `|F'| >= 2/(s + e²)`, so h is
good to a few epsilon times r. *Measured* from −10 km to 10 000 km: 6e-9 m, the
spacing of the coordinates themselves. Single precision gives 1.3 m to 400 km.

### 2.5 The level surface, and why it matters for Mars

Air at rest is stratified on the level surfaces of gravity plus rotation,

```text
W(r) = U(r) + Omega^2 (x^2 + y^2) / 2
```

An ellipsoid is the right zero of altitude for an atmosphere only if it is one
of them. The level surface through the equator at radius a meets the axis at the
radius c with `W(0, 0, c) = W(a, 0, 0)`. With `u = a/c` and `m = Omega² a³/mu`:

```text
u - J2 u^3 = 1 + (J2 + m)/2,        f_level = 1 - 1/u
```

Newton's method from `u = 1 + (3 J2 + m)/2` is stationary after four steps for
Earth and Mars. The code takes a fixed eight. To first order
`f_level = (3 J2 + m)/2`, Clairaut's relation.

| | f of the reference ellipsoid | f_level | polar radii differ by |
|---|---|---|---|
| Earth, WGS 84 | 1/298.257 | 1/298.124 | 9.6 m |
| Mars, IAU 2015 | 1/169.894 | 1/190.994 | **2208 m** |

Earth's 9.6 m is the neglected J4. Mars is different in kind: the IAU spheroid
fits the topography, not a level surface. At latitudes 30°, 45° and 90° the
level surface lies 0.57, 1.13 and 2.21 km above that spheroid. With a scale
height near 11 km, reading an atmosphere at the IAU altitude makes the air 5, 10
and 18 % too thin. `Planet::mars()` keeps the IAU shape, because map coordinates
use it. `with_level_flattening()` returns the same planet with `f = f_level`,
for use when altitude feeds an atmosphere. The Mars Geodetic Reference System,
an independent fit to the areoid, has a = 3 395 428 m and polar radius
3 377 678 m. `f_level` for that a gives 3 377 651 m, 27 m away.

The level surface of the J2 field is not exactly an ellipsoid. It departs from
the ellipsoid with the same two axes by at most 17 m on Earth and 31 m on Mars
(separate script). The real areoid departs from any spheroid by much more: the
neglected (2, 2) harmonic alone raises and lowers it by
`sqrt(15)/2 × 9.78e-5 × a = 0.64 km` around the equator.

### 2.6 Constants

| Earth | Value | Source |
|---|---|---|
| GM | 3.986004415e14 m³/s² | EGM96, ICGEM file header |
| a | 6 378 137.0 m | WGS 84 |
| 1/f | 298.257223563 | WGS 84 |
| Cbar20 | −4.84165371736e-4 at 6 378 136.3 m, tide free | EGM96, ICGEM |
| J2 at a | 1.0826264459e-3 | section 2.1 |
| Omega | 7.292115146706979e-5 rad/s | 2 pi × 1.00273781191135448 / 86 400 s, the value of `cosmos_astrodynamics` |
| g0 | 9.80665 m/s² | USSA76 p. 3 |

| Mars | Value | Source |
|---|---|---|
| GM | 4.2828372854187757e13 m³/s² | GMM-3, PDS file header |
| a, b | 3 396 190 m, 3 376 200 m | IAU 2015, in NAIF `pck00011.tpc` |
| Cbar20 | −8.7502113235452894e-4 at 3 396 000 m | GMM-3 |
| J2 at a | 1.9563878149e-3 | section 2.1 |
| Omega | 350.891982443297°/day = 7.088218070e-5 rad/s | IAU 2015, same file |
| g0, r0 | 3.7187 m/s², 3 380 500 m | derived below |
| mean radius | 3 389 500 m | NASA Mars fact sheet; no formula here uses it |

The gravity and rotation constants of Earth equal those of
`cosmos_astrodynamics`, which uses 6 378 136.3 m and 1/298.257 for its
ellipsoid. `J2 a²` is the same in both, so the accelerations agree; altitudes
differ by 0.7 m.

**Standard gravity of Mars.** Mars has no conventional value, so one is made
here in the way USSA76 made the Earth's: gravity *with rotation*, and
`r0 = -2 g/(dg/dz)`, at one middle latitude of the level surface (assumptions P5
and P6 below). At latitude 45° the field above gives 3.718704 m/s² and
3 380 496 m. The Mars Geodetic Reference System, whose gravity formula is
independent of this field, gives 3.72029 m/s² on its own ellipsoid. That is
0.75 km lower at this latitude, and the gradient makes it 3.71865 at ours. Over
the level surface g runs from 3.7070 at the equator to 3.7301 at the poles, so
one g0 is good to 0.31 %.

The attraction at the mean radius, `GM/R_m² = 3.72787 m/s²`, is not a
substitute. It leaves out the centrifugal part and is 0.25 % too great, which
lowers the pressure of a 200 K column by 0.5 % at 20 km, 1 % at 40 km and 2.8 %
at 120 km.

## 3. The gas

### 3.1 State and mixture

**Assumption P3.** The gas is thermally perfect: `p = rho R T / M`.

For components with mole fractions `x_i`, molar masses `M_i` and heat-capacity
ratios `gamma_i`, moles and energies add, so

```text
M = sum x_i M_i,     c_v/R = sum x_i / (gamma_i - 1),     gamma = 1 + R/c_v
```

`PerfectGas::from_composition` applies this, dividing by the sum of the
fractions. It rejects a sum farther than 1e-3 from 1, which would be a missing
gas or a percentage.

### 3.2 Heat capacity that grows with temperature

Dry air has gamma from 1.4015 at 180 K to 1.4005 at 288 K, so the constant 1.40
of USSA76 is good to 0.11 %. Carbon dioxide is not constant even on Mars: its
bending mode is partly excited at 200 K. An oscillator of characteristic
temperature theta (`h nu / k`) has mean energy `R theta / (exp(theta/T) - 1)`
per mole. The derivative of that with respect to T, over R, is the Einstein
function

```text
E(theta/T) = ( y / sinh y )^2,   y = theta/(2 T);     E -> 1 as T -> infinity
```

written with sinh so that it neither overflows early nor loses digits. With
`gamma_0` the ratio when only translation and rotation store energy, and `w_j`
the mole fraction times the degeneracy of mode j,

```text
c_v/R = 1/(gamma_0 - 1) + sum_j w_j E(theta_j/T),     gamma(T) = 1 + R/c_v
```

**Assumption P4.** Vibration is in equilibrium with translation, which holds
when the flow is slow compared with vibrational relaxation. With no modes,
`gamma` is the constant given. Earth uses none.

### 3.3 Speed of sound

Along an isentrope `c_v dT = -p d(1/rho)`, c_v per unit mass. With
`p = rho R T/M` that is `dp/p = gamma drho/rho`, also when c_v depends on T,
because the statement is differential. Therefore

```text
a = sqrt( (dp/drho)_s ) = sqrt( gamma R T / M ) = sqrt( gamma R T_M / M0 )
```

USSA76 Eq. (50).

### 3.4 Viscosity

A gas of rigid spheres has `mu ~ sqrt(M T)/sigma²`. Weak attraction bends slow
molecules into collisions and enlarges the cross-section by `1 + S/T`
(Sutherland), so

```text
mu(T) = beta T^(3/2) / (T + S)
```

USSA76 Eq. (51). If a reference value `mu_r` at `T_r` is given instead,
`beta = mu_r (T_r + S)/T_r^(3/2)`. With the constants of USSA76 it is 0.2 to
0.3 % below the correlation for air in CoolProp 8.1.0 from 190 to 290 K, 0.8 %
at 400 K and 3 % at 800 K.

### 3.5 Mean free path

A molecule of diameter sigma sweeps a cylinder of cross-section `pi sigma²`. The
relative velocity of two Maxwellian molecules is Maxwellian with half the mass,
so its mean is `sqrt(2)` times the mean speed. The number of collisions per unit
length is `sqrt(2) pi sigma² n`, and with `n = N_A p/(R T)`

```text
lambda = R T / ( sqrt(2) pi N_A sigma^2 p )
```

USSA76 Eq. (47). At zero pressure the result is infinity. For rigid spheres
Chapman and Enskog give `mu = (5 pi/32) rho c lambda` with c the mean speed.
With the sigma, beta and S of USSA76 the two sides agree to 2.3 % at sea level,
which ties the units of N_A and sigma to a measured viscosity.

## 4. Hydrostatic layers

### 4.1 Geopotential altitude

**Assumption P5.** The air is at rest relative to the planet and stratified in
altitude alone. The vertical balance is `dp/dz = -rho g(z)`, where g includes
the centrifugal part.

**Assumption P6.** `g(z) = g0 (r0/(r0 + z))²`. The effective radius r0 is chosen
to match g and its gradient, `r0 = -2 g/(dg/dz)`, so it is not a geometric
radius. USSA76 takes g0 = 9.80665 m/s² and r0 = 6 356 766 m, for latitude
45.5425°. `Planet::earth()` gives 9.80674 m/s² and 6 356 452 m there. Section
2.6 makes the pair of Mars in the same way.

Define `H = (1/g0) * integral of g dz` from 0 to z. Then `g0 dH = g dz` and

```text
H = r0 z / (r0 + z),      z = r0 H / (r0 - H)
```

USSA76 Eqs. (18), (19).

### 4.2 Theorem

With `T_M = T M0/M` the perfect gas gives `rho = p M0/(R T_M)`, and the balance
becomes, in H,

```text
dp/dH = -kappa p / T_M,       kappa = g0 M0 / R
```

g0, M0 and R are constants, so gravity and composition have left the equation.
Let `T_M = T_b + L_b (H - H_b)` on a layer. Separating variables,

```text
ln(p/p_b) = -kappa * integral dH / (T_b + L_b (H - H_b))
p = p_b (T_b/T_M)^(kappa/L_b)            for L_b != 0
p = p_b exp(-kappa (H - H_b)/T_b)        for L_b = 0
```

These are USSA76 Eqs. (33a) and (33b), and nothing in them is about Earth.
Pressure and T_M are continuous across a base, so p_b follows from the layer
below.

### 4.3 One formula for every lapse rate

Two branches hide one function, and the first of them fails near the second.
`(T_b/T_M)^(kappa/L)` raises a number close to 1, already rounded, to a huge
power: a relative error epsilon in the ratio becomes `epsilon kappa/L`.

Put `D = H - H_b` and `X = L D/T_b`. For L not zero the exponent is

```text
-(kappa/L) ln(1 + X) = -(kappa D/T_b) Q(X),      Q(X) = ln(1 + X)/X
```

Q is analytic at 0, `Q = 1 - X/2 + X²/3 - ...`, so with `Q(0) = 1`

```text
p = p_b exp( -(kappa D / T_b) Q(L D / T_b) )
```

holds for every lapse rate, zero included, and is smooth in L. Equivalently the
layer acts as if it were isothermal at the logarithmic mean of its end
temperatures.

*Evaluating Q.* Compute `u = 1 + X` in floating point, and return `1` if u is 1
and `ln(u)/(u - 1)` if it is not. This is exact arithmetic on the wrong
argument: u − 1 is exact for u in [1/2, 2], so the result is Q at `X' = u - 1`
instead of X. The damage is small because Q hardly changes. With
`q(u) = ln u/(u - 1)`,

```text
u q'/q = 1/ln u - u/(u - 1),
```

which runs from 0 at u = 0 through −1/2 at u = 1 to −1 at infinity. A relative
error epsilon/2 in u therefore moves Q by at most epsilon/2. The logarithm and
the division add one epsilon. The idea is Goldberg's Theorem 4 for ln(1 + X);
the bound here also covers negative X. Over 200 000 random X from −0.9 to 1 the
worst error was 1.05 epsilon (separate script).

For an isothermal-looking layer of 9 km at 216.65 K, relative error against
60-digit arithmetic (separate script):

| lapse rate, K/m | power law | formula above |
|---|---|---|
| 6.5e-3 | 1e-16 | 7e-17 |
| 1e-7 | 8e-12 | 1e-16 |
| 1e-11 | 3e-7 | 2e-16 |
| 1e-15 | 3e-3 | 9e-17 |
| 1e-20 | 3.1 | 1e-16 |

The compiler must not simplify `(1 + X) - 1`. Do not build this with
`-ffast-math` or any other value-changing option.

### 4.4 The scaling symmetry

The equation is linear and homogeneous in p. If p solves it for a given T_M, so
does k p. Two operations follow, both exact:

- **Pressure given at any altitude.** Integrate from an arbitrary base pressure,
  read the pressure at the altitude where it is known, and multiply every base
  pressure by the ratio. `with_pressure_at` does this. Mars needs it: its
  surface pressure is quoted at the areoid or at a lander, inside the table and
  not at its base.
- **Dispersions.** Multiplying p and rho by one factor at all altitudes leaves
  an atmosphere in hydrostatic balance with the same T, a and mu; lambda is
  divided by the factor. `with_density_multiplier` does this. Zero is allowed
  and makes a vacuum, for flights whose energy should be conserved.

A factor that varies with altitude would need a different temperature profile to
stay in balance, so the hook takes a constant.

### 4.5 What is stored

The gas, r0, kappa, and at most 16 layers, each with its base H_b, lapse rate
L_b, base temperature T_b and base pressure p_b. The layer of an altitude is the
last one whose base is not above it, found by bisection. Below the first base
the first layer is extended downward. Where an extended layer is colder than
absolute zero its temperature comes back negative and its pressure is not a
number. An altitude that is not a number selects the first layer and gives not a
number.

`HydrostaticLayers::new` takes `(H_b, L_b)` pairs, as USSA76 gives them.
`through_temperatures` takes points `(H_i, T_i)`, computes
`L_i = (T_{i+1} - T_i)/(H_{i+1} - H_i)`, and holds the last temperature above
the last point.

## 5. Above the joint

### 5.1 Why a table

Mixing keeps the composition fixed up to a homopause, about 80 to 100 km on
Earth. Above it each species settles with its own scale height, oxygen
dissociates, and M falls. Pressure no longer has a closed form, so published
values are used.

One small piece of data connects the regions. `MolarMassPoint` gives
`(altitude, M)` below the joint where M has begun to fall, linear between points
and constant outside them. It enters only through `T = T_M M/M0`: p and rho
depend on T_M alone, and so does a when gamma is constant. No points means
M = M0.

### 5.2 Interpolation

The nodes are `(z_i, T_i, M_i, rho_i)`. Node 0 is not data. It is the state the
layers give at the joint altitude, so T, M, p and rho are continuous there by
construction. Between nodes T and M are linear in z and

```text
rho(z) = rho_i exp( -k_i (z - z_i) ),  k_i = ln(rho_i/rho_{i+1})/(z_{i+1} - z_i)
p(z)   = rho(z) R T(z) / M(z)
```

The rate k_i is stored. An altitude below the joint uses the layers, the joint
itself and everything above it the nodes. Interpolating ln rho linearly has
error at most `(Delta z²/8) max|(ln rho)''|`. Where the scale height grows with
altitude, ln rho is convex, the chord lies above it, and the interpolated
density is too large. On Earth that is so above 110 km. From 89.5 to 98 km and
from 107.5 to 110 km ln rho is concave and the chord errs low.

Density must fall from node to node, starting from the joint. From section 4.2,
`d ln rho/dH = -(kappa + L)/T_M`, so a density that rises would need T_M to fall
by more than kappa, 34 K per kilometre on Earth. In a table it means a mistyped
number or a wrong unit.

### 5.3 The tail

Above the last node T and M are held and rho continues with the last k. This is
an **extrapolation, not data**. Pressure and density go to zero smoothly.

At most 48 nodes, the joint included, and 16 points of molar mass. In Rust and
double precision the whole atmosphere is 2856 bytes of plain data.

### 5.4 What the constructors refuse

Rust returns an error, C++ throws `std::invalid_argument`. Every comparison is
written so that a not-a-number fails it.

| Constructor | Refused |
|---|---|
| `Planet::new` | GM, a or g0 not positive; f outside [0, 1); anything not finite |
| `SutherlandViscosity::new`, `from_reference` | beta not positive; S negative; T_r not positive |
| `PerfectGas::new` | R or N_A farther than 0.1 % from today's value (a value per kilomole is 1000 times off); M outside (0, 1) kg/mol (g/mol); gamma not above 1; sigma outside (0, 1e-8) m (nanometres, angstroms) |
| `from_composition` | a negative fraction; a sum farther than 1e-3 from 1; a component's M or gamma as above |
| `with_vibrational_modes` | more than 4 modes; theta or weight not positive |
| `HydrostaticLayers::new`, `through_temperatures` | g0, r0 or p not positive; 0 or more than 16 layers; bases that do not increase; a temperature at a base or point not positive (a lapse rate in K/km); a lapse rate not finite |
| `with_pressure_at` | a pressure not positive and finite; an altitude where the column has none |
| `PlanetaryAtmosphere::new` | 0 or more than 47 nodes; more than 16 points of M; altitudes that do not increase from the joint (kilometres); T not positive; M outside (0, 1); a density not below the one beneath it; a joint where the layers have no positive temperature and density |
| `with_density_multiplier` | negative or not finite |

## 6. The U.S. Standard Atmosphere, 1976

The standard's own constants are used, so that its tables are reproduced. Its
gas constant is not today's: CODATA 2018 has 8.314462618, a relative difference
of 1.7e-5.

| Constant | Value (SI) | As printed | Page |
|---|---|---|---|
| R | 8.31432 J/(mol K) | 8.31432e3 N m/(kmol K) | 3 |
| N_A | 6.022169e23 1/mol | 6.022169e26 1/kmol | 2 |
| M0 | 0.0289644 kg/mol | 28.9644 kg/kmol | 9 |
| g0, r0 | 9.80665 m/s², 6 356 766 m | same, 6356.766 km | 3, 4 |
| T, p at H = 0 | 288.15 K, 101 325 Pa | same | 4, 3 |
| gamma | 1.40 | same | 4, 18 |
| beta, S | 1.458e-6 kg/(s m K^½), 110.4 K | same | 19 |
| sigma | 3.65e-10 m | same | 4 |

M0 is the plain sum of `x_i M_i` over Table 3. The fractions there add to
0.999997, so `from_composition` gives 28.9645 g/mol.

**0 to 86 km**, Table 4, p. 3. The layers and the base states that follow:

| H_b, m | L_b, K/m | T_b, K | p_b, Pa |
|---|---|---|---|
| 0 | −6.5e-3 | 288.15 | 101325 |
| 11 000 | 0 | 216.65 | 22632.064 |
| 20 000 | 1.0e-3 | 216.65 | 5474.8887 |
| 32 000 | 2.8e-3 | 228.65 | 868.01868 |
| 47 000 | 0 | 270.65 | 110.90631 |
| 51 000 | −2.8e-3 | 270.65 | 66.938873 |
| 71 000 | −2.0e-3 | 214.65 | 3.9564204 |

The first layer extended downward is the standard's own rule to −5 km (p. 12).

**80 to 86 km**, Table 8, M/M0 every 500 m from 80 000 m: 1, 0.999996, 0.999989,
0.999971, 0.999941, 0.999909, 0.999870, 0.999829, 0.999786, 0.999741, 0.999694,
0.999641, 0.999579. The standard's main tables leave this correction out below
86 km and tell the reader to apply it (p. 9). It is applied here. So between 80
and 86 km T and lambda are the printed values times M/M0, at most 4.2e-4 lower.
The viscosity follows T and is at most 3.7e-4 lower. p, rho and a are the
printed ones.

*Reading Table I.* Its temperatures and densities are rounded but its pressures
in millibars are truncated: in 26 of 27 rows compared, the exact pressure lies 0
to 0.96 units of the last digit above the print, and in one 0.04 below. From 84
to 85.5 km the printed densities exceed the closed form by 0.8e-5 to 1.6e-5, up
to two and a half roundings, which is the standard's own arithmetic.

**86 to 1000 km.** 44 rows of Tables I and II, pp. 68–73 and 92–97, T in K, M in
g/mol, rho in kg/m³:

| z, km | T | M | rho | | z, km | T | M | rho |
|---|---|---|---|---|---|---|---|---|
| 91 | 186.87 | 28.89 | 2.860e-6 | | 215 | 889.39 | 20.60 | 1.585e-10 |
| 94 | 187.74 | 28.78 | 1.670e-6 | | 230 | 915.78 | 19.95 | 1.029e-10 |
| 97 | 190.40 | 28.62 | 9.685e-7 | | 250 | 941.33 | 19.19 | 6.073e-11 |
| 100 | 195.08 | 28.40 | 5.604e-7 | | 275 | 962.54 | 18.38 | 3.329e-11 |
| 103 | 202.23 | 28.10 | 3.300e-7 | | 300 | 976.01 | 17.73 | 1.916e-11 |
| 106 | 212.89 | 27.77 | 1.954e-7 | | 330 | 985.88 | 17.09 | 1.035e-11 |
| 108 | 223.29 | 27.52 | 1.381e-7 | | 360 | 991.65 | 16.57 | 5.805e-12 |
| 110 | 240.00 | 27.27 | 9.708e-8 | | 400 | 995.83 | 15.98 | 2.803e-12 |
| 112 | 264.00 | 27.02 | 6.838e-8 | | 450 | 998.22 | 15.25 | 1.184e-12 |
| 114 | 288.00 | 26.79 | 4.975e-8 | | 500 | 999.24 | 14.33 | 5.215e-13 |
| 117 | 324.00 | 26.48 | 3.246e-8 | | 540 | 999.61 | 13.37 | 2.780e-13 |
| 120 | 360.00 | 26.20 | 2.222e-8 | | 580 | 999.80 | 12.18 | 1.520e-13 |
| 124 | 406.22 | 25.88 | 1.428e-8 | | 620 | 999.89 | 10.80 | 8.571e-14 |
| 128 | 449.04 | 25.58 | 9.717e-9 | | 660 | 999.94 | 9.36 | 5.015e-14 |
| 133 | 498.20 | 25.22 | 6.374e-9 | | 700 | 999.97 | 8.00 | 3.070e-14 |
| 138 | 542.90 | 24.88 | 4.396e-9 | | 740 | 999.98 | 6.83 | 1.979e-14 |
| 144 | 591.24 | 24.49 | 2.958e-9 | | 780 | 999.99 | 5.91 | 1.348e-14 |
| 150 | 634.39 | 24.10 | 2.076e-9 | | 820 | 1000.00 | 5.23 | 9.697e-15 |
| 157 | 678.93 | 23.67 | 1.431e-9 | | 870 | 1000.00 | 4.65 | 6.873e-15 |
| 165 | 723.13 | 23.19 | 9.750e-10 | | 930 | 1000.00 | 4.22 | 4.912e-15 |
| 175 | 769.81 | 22.62 | 6.339e-10 | | 1000 | 1000.00 | 3.94 | 3.561e-15 |
| 185 | 808.51 | 22.07 | 4.295e-10 | | | | | |
| 200 | 854.56 | 21.30 | 2.541e-10 | | | | | |

The rows were read by eye from page images and then checked twice. Printed p,
rho, T and M satisfy the gas law to 1e-3, the rounding of M. And a separate
script integrates the standard's defining equations for N2, O, O2, Ar, He and H
(its Eqs. (25)–(40)). It reproduces each row to within the rounding of the
print: rho to 3.4e-4, T to 2.3e-5.

The rows were chosen so that interpolation stays under 1 % between them. Against
that script at 1 km steps the extreme errors of the Rust module are +0.90 and
−0.24 % in rho (899 and 109 km), +0.57 % in T (109 km), +0.69 % in M (898 km)
and +0.71 % in p (122 km). Below 86 km the two agree to 5e-15. The weight of the
interpolated air above any height from 86 to 1000 km is its pressure there to
0.6 %, a check the standard's tables have to pass and the module does not
impose.

**Outside the standard.** Above 86 km it prints no speed of sound and no
viscosity, since both lose their meaning as the gas thins. The formulas of
section 3 are simply continued with gamma = 1.4 and should not be used there as
physics. Its mean free path does continue to 1000 km with sigma fixed, as here.
Above 1000 km the tail has a scale height of 218 km. Against Humble's Table 2.5
(mean solar activity) the tail is 2.0 times the mean at 1250 km, 1.3 times at
1500 km and 0.4 times at 2000 km.

## 7. Comparisons

### 7.1 pious-squid's exponential table

Ratio of its density to this model at the same altitude:

| z, km | 0 | 11 | 25 | 50 | 80 | 100 | 120 | 150 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ratio | 1.000 | 0.736 | 0.973 | 1.029 | 1.032 | 0.945 | 1.097 | 0.997 | 1.098 | 1.262 | 1.329 | 1.336 | 1.274 | 1.177 | 1.023 | 0.903 | 0.848 |

Between 100 and 1000 km the ratio runs from **0.848** (at 1000 km) to **1.359**
(at 360 km), with mean 1.17. The table is not a sampling of USSA76; its file
does not name its origin. For satellite drag, where solar activity moves the
density by several times that, either will do. For ascent it will not. One shell
covers 0 to 25 km, and at 11 km, near the greatest dynamic pressure of an
ascent, its density is 26 % too small.

### 7.2 The books' models

- **Zipfel** (pp. 265–266) uses T = 216 K from 11 to 80 km. Its exponent,
  1.5769e-4 per metre, is `kappa/216.65`, so the temperature printed beside it
  is 0.65 K off the one its pressure uses. Holding the stratosphere isothermal
  that far up makes the pressure 0.64 of the standard at 50 km and 0.48 at 80 km
  (geopotential altitude), and the density 0.80 and 0.44. To 25 km both are
  within 2 %. It is not for re-entry.
- **Humble** (3.134) uses `p = p0 exp(-h/7010.4 m)` and says, after Oates, that
  it is within 3500 Pa. Against USSA76 the greatest error is −4426 Pa, at 4.49
  km. It is close in ratio high up: 1.015 at 50 km, 1.07 at 80 km.

## 8. Errors found in the sources

| Where | Printed | Should be | How it was settled |
|---|---|---|---|
| Zipfel (10.41), p. 390 | north component `-3 sqrt(5) Cbar20 (a/r)² sin cos` with Cbar20 < 0 | `+3 sqrt(5) Cbar20 (a/r)² sin cos` | gradient of the potential; page image, so it is the book |
| Zipfel p. 266 | T = 216 K | 216.65 K | its own exponent; page image |
| Humble (2.17), p. 42 | sum from j = 1 of `P_j sin(jL)` | sum from j = 2 of `P_j(sin L)` | Laplace's equation. Transcription only; the page image is not on this machine |
| Humble p. 117 | "within 3500 Pa" | 4430 Pa | section 7.2 |
| Sutton App. 2 | p/p0 = 6.6919e-1 at 3 000 m | 6.9191e-1 | USSA76 p. 54, and its own density |
| Sutton App. 2 | T = 845.56 K at 200 km | 854.56 K | USSA76 p. 69 |
| Sutton App. 2 | rho = 2.137e-13 at 600 km | 1.137e-13 | USSA76 p. 72 |
| Sutton App. 2 | one altitude column | 3 000, 5 000 and 75 000 m are geopotential, the rest geometric | USSA76 Table I |
| USSA76 Table 2, p. 2 | R* = 8.31432e-3; r0 = 6.356766e6 km; S = 110 K (p. 4 too); sigma = 3.65e-1 m | 8.31432e3 N m/(kmol K); m; 110.4 K; 3.65e-10 m | its text, pp. 3, 4, 8, 19; with S = 110 K its viscosity table is 1e-3 off |
| USSA76 Table 8 | M/M0 = 0.999679 at H = 84 500 m | 0.99962 | the Z column of the same table |
| USSA76 Table 10, p. 20 | mean free path 6.6328e-8 m, collision frequency 6.9193e9 1/s at sea level | 6.6332e-8 m, 6.9189e9 1/s | its Table II, p. 77, and Eq. (47) with its own sigma |
| USSA76 Table II, pp. 91–97 | headings `H`, `Z` | `Z`, `H` | the numbers; Table I has them right |

Sutton's three numbers come from one transcription, and his page image is not on
this machine, so they may be errors of the scan.

## 9. Tests that follow from the mathematics

*Planet.*
1. `g` equals the central difference of U, with error falling as step². Its
   divergence and curl vanish.
2. `g` plus rotation on the ellipsoid: published normal gravity, 9.7803253359
   and 9.8321849378 m/s² for WGS 84, 3.708754657884 and 3.731907392737 m/s² for
   the Mars Geodetic Reference System. J2 alone reaches 5e-5.
3. Geodetic round trips from −10 km to 10 000 km, at every latitude including
   the poles, for Earth, Mars, a sphere and f = 1/2. A component that is
   infinite or not a number gives an altitude that is not a number.
4. The altitude is the least distance to the ellipse by brute force.
5. `U` is the gradient of altitude. `(E, N, U)` is a rotation.
6. `Omega x r` is the time derivative of a turning position.
7. W is equal at the equator and the pole of the level ellipsoid.

*Gas.*
8. The composition of USSA76 Table 3 gives its M0, and with the vibrations of N2
   and O2 the values of gamma in section 3.2. Scaling every fraction changes
   nothing.
9. `a²` is the slope of p(rho) on an isentrope, also with a varying gamma.
10. The vibrational heat capacity is the temperature derivative of Planck's
    energy, 1 when hot and 0 when cold. For CO2, c_p/R agrees to 1.2e-3 with
    Cantera 3.2.0 at 200 K (3.88819) and CoolProp 8.1.0 at 250, 300 and 400 K
    (4.190077, 4.477200, 4.971326), from the wavenumbers 667 (twice), 1333 and
    2349 per cm and `theta = 1.438776877 cm K` times each.

*Layers.*
11. A Runge–Kutta integration of dp/dH, and of dp/dz with g(z), tends to the
    closed form at fourth order, for Earth and for a Mars-like planet.
12. Splitting a layer at any altitude changes nothing.
13. The pressure is continuous in the lapse rate through zero, in both signs,
    and keeps its digits there.
14. The weight of the air between two levels is their pressure difference.

*Atmosphere.*
15. Every field is continuous at every base, at every node and at the joint.
16. The published values of USSA76 from −5 to 1000 km. Its temperature formulas
    above 86 km, Eqs. (25) to (31), give the temperatures of the nodes. The
    ratios M/M0 fall and are concave.
17. A density multiplier scales p, rho and 1/lambda and leaves T, a and mu, to
    the last bit for a power of two.
18. The interpolated density errs within the chord bound of section 5.2 and
    upward, for a scale height that grows linearly.
19. The air above 86 km is in hydrostatic balance.
20. Infinite, not-a-number and very low altitudes return without panicking.

Fifty-one changes were injected into a copy of the Rust module, one at a time:
signs, factors, constants, swapped digits in the tables, missing checks. The
tests caught fifty. The other one lets the layers answer at the joint itself,
where they agree with the table.

## 10. What another planet supplies

1. A `PerfectGas`: R, N_A, M0, gamma_0, Sutherland's beta and S, sigma, and
   optionally up to four vibrational modes `(theta_j, w_j)`. A composition gives
   M0 and gamma_0.
2. `HydrostaticLayers`: g0, r0, that gas, and either bases with lapse rates or
   points of temperature, in geopotential altitude. `geopotential_altitude`
   converts. `with_pressure_at` sets the pressure where it is known.
3. A joint altitude, points of molar mass (possibly none), and at least one node
   `(z, T, M, rho)` above the joint.

```text
gas        = PerfectGas::from_composition(R, N_A, components, viscosity, sigma)
                 .with_vibrational_modes(modes)
layers     = HydrostaticLayers::through_temperatures(gas, g0, r0, points, 1.0)
                 .with_pressure_at(geopotential_altitude(r0, z_known), p_known)
atmosphere = PlanetaryAtmosphere::new(layers, molar_mass_points, z_joint, nodes)
```

Layer bases and temperature points are in geopotential altitude, and their
temperatures are molecular-scale ones. Everything else is in geometric altitude,
and node temperatures are kinetic.

## 11. What is not modelled

- Variation with latitude, season, time of day and solar activity. USSA76 is a
  mid-latitude mean for moderate solar activity. In Humble's Table 2.5 the
  greatest density is 2.6 times the mean at 300 km, 5.9 times at 500 km and 14
  times at 800 km.
- Humidity: M0 is dry air.
- Gravity harmonics beyond J2, tides, polar motion. On Mars this is the largest
  error of the planet model: 6e-4 of gravity, and 0.6 km in the zero of
  altitude.
- A latitude-dependent geopotential altitude. H uses one g0 and one r0, so at
  the equator and the poles it is off by up to 0.27 % on Earth and 0.31 % on
  Mars.
- Dissociation in gamma, viscosity and speed of sound above 86 km.
